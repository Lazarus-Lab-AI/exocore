#!/usr/bin/env python3
"""Intelligent Triad Cascade Router (JIT -> Architect Speculative Escalation & Failover).

Production, pure-Python-stdlib router sitting cleanly in front of ExoCore hot-swappable
`jit_agent` (fast local socket), `architect` (Frontier-MoE frontier socket), and optional
`vision_specialist` socket in the ExoCore.

Core capabilities (100% Python stdlib — zero third-party runtime dependencies):
  1. Multi-signal Difficulty & Intent Classifier (`classify_request`):
       - `trivial_chat`            -> direct `jit_agent` fast path
       - `standard_tool_or_code`   -> Speculative Cascade (`jit_agent` first -> verify + DeepConf
                                      DeepConf `G_min` -> escalate to `architect` ONLY on failure)
       - `deep_reasoning_or_proof` -> direct `architect` (`Frontier-MoE`) frontier path
       - `multimodal_vision`       -> `vision_specialist` (if configured & healthy) else `architect`
  2. Owner-Sovereign Header Overrides (Unconditional, case-insensitive):
       - `X-Route-Target: jit | architect | cascade | vision`
       - `X-ExoCore-Mode: raw` (strict byte-faithful payload & response passthrough, zero cascade,
         zero payload rewrite, zero response body injection)
  3. Speculative Cascade Verifiers & DeepConf Confidence Gate:
       - Deterministic pure-stdlib verifiers: Python AST syntax check, optional sandboxed Python
         test execution, JSON schema/structure validation, declared tool-call argument validation,
         safe AST math expression/answer checker, plus arbitrary custom verifier callables.
       - DeepConf group confidence (`arXiv:2508.15260`):
           C_i = -(1 / k) * sum_{j=1..k} log P_i(j),  G_W(t) = (1 / W) * sum C_i,  G_min = min G_W(t)
         Escalates to `architect` with JIT's draft + exact failure/confidence trace whenever
         verification fails OR `G_min < threshold`.
  4. Per-Socket Circuit Breaker & Graceful Failover (`SocketCircuitBreaker`):
       - Full `CLOSED -> OPEN -> HALF_OPEN -> CLOSED` state machine per socket on timeouts,
         connection failures, or HTTP `5xx` responses (while never tripping on `4xx` client auth errors).
       - Fails over seamlessly to the healthy peer socket without dropping user requests.
  5. Thread-Safe Routing Metrics & SHA-256 Sealed Summary Receipt:
       - Tracks `jit_handled_pct`, `escalation_rate`, `avg_latency_saved_sec`, `latency_saved_pct`,
         `verifier_catch_count`, `deepconf_catch_count`, `failover_count`, per-intent counts, and
         emits canonical SHA-256 receipts (`exocore.smart_triad_router_metrics.v1`).
  6. Optional OpenAI-Compatible Loopback HTTP Proxy (`TriadRouterHTTPServer`) for drop-in serving.
"""
from __future__ import annotations

import argparse
import ast
import collections
import copy
import hashlib
import json
import math
import operator
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from enum import Enum
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Constants & Schema Versions
# ---------------------------------------------------------------------------

METRICS_RECEIPT_SCHEMA_VERSION = "exocore.smart_triad_router_metrics.v1"
DEFAULT_DEEPCONF_TOP_K = 20
DEFAULT_DEEPCONF_WINDOW = 16
DEFAULT_DEEPCONF_MIN_LOGPROB = -50.0
DEFAULT_DEEPCONF_G_MIN_THRESHOLD = 1.5

VALID_ROUTE_TARGETS = frozenset({"jit", "jit_agent", "architect", "cascade", "vision", "vision_specialist"})


class IntentClass(str, Enum):
    """Canonical request difficulty & intent classes."""

    TRIVIAL_CHAT = "trivial_chat"
    STANDARD_TOOL_OR_CODE = "standard_tool_or_code"
    DEEP_REASONING_OR_PROOF = "deep_reasoning_or_proof"
    MULTIMODAL_VISION = "multimodal_vision"


class CircuitState(str, Enum):
    """Standard 3-state circuit breaker FSM."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class TriadRouterError(Exception):
    """Base error for the Smart Triad Router."""


class SocketCallError(TriadRouterError):
    """Raised when an upstream socket call fails."""

    def __init__(
        self,
        socket_name: str,
        message: str,
        *,
        status_code: int | None = None,
        timed_out: bool = False,
        transient: bool = True,
        response_body: dict[str, Any] | None = None,
    ):
        super().__init__(f"[{socket_name}] {message}")
        self.socket_name = socket_name
        self.status_code = status_code
        self.timed_out = timed_out
        self.transient = transient
        self.response_body = response_body


class AllSocketsUnavailableError(TriadRouterError):
    """Raised when neither the primary socket nor any failover peer can serve the request."""

    def __init__(self, message: str, errors: Mapping[str, str]):
        super().__init__(message)
        self.errors = dict(errors)


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_sha256_default(doc: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 matching the ExoCore receipt standard."""
    clean = {k: v for k, v in doc.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(clean, sort_keys=True).encode("utf-8")).hexdigest()


def _get_header_ci(headers: Mapping[str, str] | None, name: str) -> str | None:
    """Case-insensitive HTTP header lookup returning stripped value or None."""
    if not headers:
        return None
    target = name.lower()
    for k, v in headers.items():
        if str(k).lower() == target and v is not None:
            return str(v).strip()
    return None


def is_raw_passthrough_mode(headers: Mapping[str, str] | None) -> bool:
    """Return True iff `X-ExoCore-Mode: raw` is set (case-insensitive)."""
    val = _get_header_ci(headers, "X-ExoCore-Mode")
    return val is not None and val.lower() == "raw"


def parse_route_target_override(headers: Mapping[str, str] | None) -> str | None:
    """Parse and validate `X-Route-Target` override header."""
    val = _get_header_ci(headers, "X-Route-Target")
    if not val:
        return None
    norm = val.lower().replace("-", "_")
    if norm not in VALID_ROUTE_TARGETS:
        raise ValueError(
            f"Invalid X-Route-Target header {val!r}. Expected one of: jit, architect, cascade, vision."
        )
    if norm == "jit_agent":
        return "jit"
    if norm == "vision_specialist":
        return "vision"
    return norm


def _extract_message_text(messages: Sequence[Mapping[str, Any]] | None) -> str:
    """Flatten text segments across OpenAI chat messages without mutating them."""
    if not messages:
        return ""
    parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
            for item in content:
                if isinstance(item, Mapping):
                    if item.get("type") in ("text", "input_text") and isinstance(item.get("text"), str):
                        parts.append(item["text"])
                elif isinstance(item, str):
                    parts.append(item)
    return "\n".join(parts)


def _has_multimodal_payload(payload: Mapping[str, Any]) -> list[str]:
    """Detect structured multimodal image blocks in an OpenAI chat completion payload."""
    signals: list[str] = []
    if payload.get("images"):
        signals.append("payload.images")
    messages = payload.get("messages")
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            if msg.get("images"):
                signals.append("message.images")
            content = msg.get("content")
            if isinstance(content, str) and "data:image/" in content.lower():
                signals.append("inline_data_image_uri")
            elif isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
                for part in content:
                    if not isinstance(part, Mapping):
                        continue
                    ptype = str(part.get("type", "")).lower()
                    if ptype in ("image_url", "input_image", "image", "image_file"):
                        signals.append(f"content_part.{ptype}")
                    elif "image_url" in part:
                        signals.append("content_part.image_url_key")
    return signals


def _extract_response_content(response_body: Mapping[str, Any]) -> str:
    """Extract assistant text content from an OpenAI-compatible chat response."""
    choices = response_body.get("choices")
    if isinstance(choices, Sequence) and choices and isinstance(choices[0], Mapping):
        msg = choices[0].get("message")
        if isinstance(msg, Mapping):
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
                return "\n".join(
                    str(p.get("text", "")) for p in content if isinstance(p, Mapping) and p.get("text")
                )
        text = choices[0].get("text")
        if isinstance(text, str):
            return text
    if isinstance(response_body.get("content"), str):
        return str(response_body["content"])
    return ""


def _extract_response_tool_calls(response_body: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract tool_calls from an OpenAI-compatible chat response."""
    choices = response_body.get("choices")
    if isinstance(choices, Sequence) and choices and isinstance(choices[0], Mapping):
        msg = choices[0].get("message")
        if isinstance(msg, Mapping):
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                return [tc for tc in tcs if isinstance(tc, dict)]
    return []


# ---------------------------------------------------------------------------
# Socket Configuration & Transport
# ---------------------------------------------------------------------------


@dataclass
class SocketEndpoint:
    """Hot-swappable workstation model socket endpoint descriptor."""

    name: str
    base_url: str
    model: str
    api_key: str = ""
    family: str = "generic_gguf"
    timeout_sec: float = 180.0
    supports_vision: bool = False
    supports_parallel_tool_calls: bool = True
    baseline_latency_sec: float | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)

    def public_summary(self) -> dict[str, Any]:
        """Return safe non-secret summary (redacting api_key)."""
        return {
            "name": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "family": self.family,
            "timeout_sec": self.timeout_sec,
            "supports_vision": self.supports_vision,
            "supports_parallel_tool_calls": self.supports_parallel_tool_calls,
            "api_key_configured": bool(self.api_key),
        }

    @classmethod
    def from_model_spec(cls, socket_name: str, spec: Any, *, timeout_sec: float = 180.0) -> "SocketEndpoint":
        """Construct a SocketEndpoint from a `model_socket_registry.ModelSpec` or `SocketSlot`."""
        active = getattr(spec, "active_model", spec)
        api_key = ""
        key_file = getattr(active, "api_key_file", None)
        if key_file and Path(str(key_file)).is_file():
            api_key = Path(str(key_file)).read_text(encoding="utf-8").strip()
        url = getattr(active, "base_url", None) or getattr(active, "endpoint_url", "")
        return cls(
            name=socket_name,
            base_url=str(url),
            model=str(getattr(active, "served_model_alias", getattr(active, "model_id", ""))),
            api_key=api_key,
            family=str(getattr(active, "family", "generic_gguf")),
            timeout_sec=timeout_sec,
            supports_vision=bool(getattr(active, "supports_mmproj", False)),
            supports_parallel_tool_calls=bool(getattr(active, "supports_parallel_tool_calls", True)),
        )


@dataclass
class SocketResponse:
    """Normalized response returned by a socket transport call."""

    socket_name: str
    status_code: int
    body: dict[str, Any]
    latency_sec: float
    headers: dict[str, str] = field(default_factory=dict)


TransportCallable = Callable[[SocketEndpoint, dict[str, Any], dict[str, str], float], SocketResponse]


def default_http_transport(
    endpoint: SocketEndpoint,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_sec: float,
) -> SocketResponse:
    """Pure-stdlib HTTP POST `/v1/chat/completions` transport with clean error classification."""
    req_headers = {"Content-Type": "application/json"}
    req_headers.update(endpoint.extra_headers)
    req_headers.update(headers)
    if endpoint.api_key and not _get_header_ci(req_headers, "Authorization"):
        req_headers["Authorization"] = f"Bearer {endpoint.api_key}"

    url = f"{endpoint.base_url.rstrip('/')}/v1/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed = time.perf_counter() - t0
            parsed = json.loads(raw) if raw.strip() else {}
            resp_headers = {k: v for k, v in resp.headers.items()}
            return SocketResponse(
                socket_name=endpoint.name,
                status_code=int(resp.status),
                body=parsed if isinstance(parsed, dict) else {"raw": parsed},
                latency_sec=elapsed,
                headers=resp_headers,
            )
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - t0
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
        try:
            body = json.loads(raw) if raw.strip() else {"error": str(exc)}
        except Exception:
            body = {"error": raw or str(exc)}
        code = int(exc.code)
        # 5xx and 429 are server/availability failures; 400/401/403/404 are client errors
        is_transient = code >= 500 or code == 429 or code == 408
        raise SocketCallError(
            endpoint.name,
            f"HTTP {code} after {elapsed:.2f}s: {body}",
            status_code=code,
            timed_out=(code in (408, 504)),
            transient=is_transient,
            response_body=body if isinstance(body, dict) else {"raw": body},
        ) from exc
    except TimeoutError as exc:
        elapsed = time.perf_counter() - t0
        raise SocketCallError(
            endpoint.name,
            f"Request timed out after {elapsed:.2f}s: {exc}",
            status_code=504,
            timed_out=True,
            transient=True,
        ) from exc
    except urllib.error.URLError as exc:
        elapsed = time.perf_counter() - t0
        reason_s = str(exc.reason)
        is_timeout = isinstance(exc.reason, TimeoutError) or "timed out" in reason_s.lower()
        raise SocketCallError(
            endpoint.name,
            f"Transport error after {elapsed:.2f}s: {reason_s}",
            status_code=504 if is_timeout else 503,
            timed_out=is_timeout,
            transient=True,
        ) from exc
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        msg = str(exc)
        is_timeout = "timed out" in msg.lower() or "timeout" in msg.lower()
        raise SocketCallError(
            endpoint.name,
            f"Unexpected socket error after {elapsed:.2f}s: {msg}",
            status_code=504 if is_timeout else 503,
            timed_out=is_timeout,
            transient=True,
        ) from exc


# ---------------------------------------------------------------------------
# Difficulty & Intent Classifier
# ---------------------------------------------------------------------------

_DEEP_REASONING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("formal_proof", re.compile(r"\b(?:prove|disprove|formal\s+proof|rigorous\s+proof|proof\s+by\s+(?:induction|contradiction)|q\.?e\.?d\.?)\b", re.IGNORECASE)),
    ("theorem_lemma", re.compile(r"\b(?:theorem|lemma|corollary|conjecture|proposition|axiom|bijection|homomorphism|isomorphism)\b", re.IGNORECASE)),
    ("advanced_math", re.compile(r"\b(?:cohomology|sheaf|galois|riemann|adelic|symplectic|hamiltonian|lagrangian|kkt|duality\s+gap|eigenvalue\s+bound|contour\s+integral|asymptotic\s+expansion|pde|partial\s+differential|navier[- ]stokes|stochastic\s+calculus|measure\s+theory)\b", re.IGNORECASE)),
    ("formal_verification", re.compile(r"\b(?:lean\s*4|coq|isabelle|z3\s+smt|sat\s+unsat|model\s+checking|invariant\s+proof|soundness\s+proof|completeness\s+proof|security\s+proof|zero[- ]knowledge\s+proof)\b", re.IGNORECASE)),
    ("deep_synthesis", re.compile(r"\b(?:first[- ]principles\s+derivation|derive\s+(?:the\s+)?closed[- ]form|show\s+that\s+for\s+all|complexity\s+lower\s+bound|np[- ]hard\s+reduction|multi[- ]hop\s+causal|ablation\s+study)\b", re.IGNORECASE)),
)

_MATH_NOTATION_RE = re.compile(r"(?:\\forall|\\exists|\\int|\\sum|\\prod|\\frac|∀|∃|∫|∑|⊢|⊨)")

_STANDARD_CODE_OR_TOOL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("code_fence", re.compile(r"```")),
    ("code_keywords", re.compile(r"\b(?:def\s+\w+|class\s+\w+|import\s+\w+|from\s+\w+\s+import|function\s+\w+|const\s+\w+\s*=|SELECT\s+.+\s+FROM)\b")),
    ("coding_task", re.compile(r"\b(?:write\s+(?:a\s+)?(?:python|bash|shell|sql|js|javascript|typescript|rust|go|c\+\+|script|function|class|regex|query)|implement|refactor|debug|traceback|stack\s*trace|fix\s+(?:this|the)\s+bug|unit\s+test|pytest|dockerfile|kubernetes|yaml|json\s+schema|parse\s+(?:this|the)|algorithm|binary\s+search|sort|cli\s+tool|api\s+endpoint|patch|diff)\b", re.IGNORECASE)),
    ("structured_output", re.compile(r"\b(?:return\s+(?:only\s+)?(?:valid\s+)?json|output\s+json|extract\s+fields|structured\s+json)\b", re.IGNORECASE)),
    ("quantitative_compute", re.compile(r"\b(?:calculate|compute|evaluate|solve\s+for|convert\s+\d+|formula)\b", re.IGNORECASE)),
)

_VISION_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("image_file_ref", re.compile(r"\b[\w./-]+\.(?:png|jpe?g|webp|gif|bmp|tiff)\b", re.IGNORECASE)),
    ("vision_intent", re.compile(r"\b(?:analyze\s+(?:this|the)\s+(?:image|screenshot|diagram|chart|photo)|ocr\s+(?:this|the)|read\s+text\s+from\s+(?:this|the)\s+image|inspect\s+(?:this|the)\s+screenshot)\b", re.IGNORECASE)),
)


@dataclass(frozen=True)
class ClassificationResult:
    """Transparent intent & difficulty classification decision."""

    intent: IntentClass
    recommended_policy: str  # "jit_direct" | "cascade" | "architect_direct" | "vision_direct"
    reasons: tuple[str, ...]
    prompt_chars: int
    has_tools: bool
    has_json_format: bool
    has_multimodal: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent.value,
            "recommended_policy": self.recommended_policy,
            "reasons": list(self.reasons),
            "prompt_chars": self.prompt_chars,
            "has_tools": self.has_tools,
            "has_json_format": self.has_json_format,
            "has_multimodal": self.has_multimodal,
        }


def classify_request(payload: Mapping[str, Any]) -> ClassificationResult:
    """Classify an OpenAI `/v1/chat/completions` payload into one of 4 canonical intents."""
    messages = payload.get("messages")
    prompt_text = _extract_message_text(messages if isinstance(messages, Sequence) else None)
    if not prompt_text and isinstance(payload.get("prompt"), str):
        prompt_text = str(payload["prompt"])

    prompt_chars = len(prompt_text)
    has_tools = bool(payload.get("tools") or payload.get("functions") or payload.get("tool_choice"))
    resp_fmt = payload.get("response_format")
    has_json_format = isinstance(resp_fmt, Mapping) and str(resp_fmt.get("type", "")).lower() in (
        "json_object",
        "json_schema",
    )

    # 1. Multimodal Vision (highest precedence when visual content is attached)
    mm_signals = _has_multimodal_payload(payload)
    if mm_signals:
        return ClassificationResult(
            intent=IntentClass.MULTIMODAL_VISION,
            recommended_policy="vision_direct",
            reasons=tuple(mm_signals),
            prompt_chars=prompt_chars,
            has_tools=has_tools,
            has_json_format=has_json_format,
            has_multimodal=True,
        )

    vision_text_hits = [label for label, pat in _VISION_TEXT_PATTERNS if pat.search(prompt_text)]
    if vision_text_hits and not has_tools:
        return ClassificationResult(
            intent=IntentClass.MULTIMODAL_VISION,
            recommended_policy="vision_direct",
            reasons=tuple(vision_text_hits),
            prompt_chars=prompt_chars,
            has_tools=has_tools,
            has_json_format=has_json_format,
            has_multimodal=True,
        )

    # 2. Deep Reasoning or Proof (explicit reasoning tier or formal/deep reasoning signals)
    deep_reasons: list[str] = []
    reasoning_level = str(payload.get("reasoning_level", "") or "").strip().lower()
    ctk = payload.get("chat_template_kwargs") if isinstance(payload.get("chat_template_kwargs"), Mapping) else {}
    effort = str(ctk.get("reasoning_effort", "") or ctk.get("reasoning_strength", "") or "").strip().lower()
    budget = payload.get("reasoning_budget_tokens")

    if reasoning_level in ("high", "max"):
        deep_reasons.append(f"payload.reasoning_level={reasoning_level}")
    if effort in ("high", "xhigh", "max"):
        deep_reasons.append(f"chat_template_kwargs.reasoning={effort}")
    if isinstance(budget, (int, float)) and not isinstance(budget, bool) and budget >= 2048:
        deep_reasons.append(f"payload.reasoning_budget_tokens={int(budget)}")

    for label, pat in _DEEP_REASONING_PATTERNS:
        if pat.search(prompt_text):
            deep_reasons.append(f"pattern:{label}")

    if _MATH_NOTATION_RE.search(prompt_text) and len(prompt_text) >= 40:
        deep_reasons.append("pattern:formal_math_notation")

    if deep_reasons:
        return ClassificationResult(
            intent=IntentClass.DEEP_REASONING_OR_PROOF,
            recommended_policy="architect_direct",
            reasons=tuple(deep_reasons),
            prompt_chars=prompt_chars,
            has_tools=has_tools,
            has_json_format=has_json_format,
            has_multimodal=False,
        )

    # 3. Standard Tool or Code (speculative cascade candidate!)
    code_tool_reasons: list[str] = []
    if has_tools:
        code_tool_reasons.append("payload.tools")
    if has_json_format:
        code_tool_reasons.append("payload.response_format_json")
    for label, pat in _STANDARD_CODE_OR_TOOL_PATTERNS:
        if pat.search(prompt_text):
            code_tool_reasons.append(f"pattern:{label}")

    if code_tool_reasons:
        return ClassificationResult(
            intent=IntentClass.STANDARD_TOOL_OR_CODE,
            recommended_policy="cascade",
            reasons=tuple(code_tool_reasons),
            prompt_chars=prompt_chars,
            has_tools=has_tools,
            has_json_format=has_json_format,
            has_multimodal=False,
        )

    # 4. Default: Trivial Chat (fast direct JIT path)
    return ClassificationResult(
        intent=IntentClass.TRIVIAL_CHAT,
        recommended_policy="jit_direct",
        reasons=("default:conversational_or_simple_qa",),
        prompt_chars=prompt_chars,
        has_tools=has_tools,
        has_json_format=has_json_format,
        has_multimodal=False,
    )


# ---------------------------------------------------------------------------
# DeepConf Group Confidence Evaluator (Pure Stdlib, Exact Math)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeepConfEvaluation:
    """DeepConf group confidence evaluation for a candidate response."""

    available: bool
    passed: bool
    g_min: float | None
    mean_confidence: float | None
    threshold: float
    token_count: int
    window_size: int
    source: str  # "response_logprobs" | "completion_probabilities" | "precomputed_telemetry" | "unavailable"
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "passed": self.passed,
            "g_min": round(self.g_min, 6) if self.g_min is not None else None,
            "mean_confidence": round(self.mean_confidence, 6) if self.mean_confidence is not None else None,
            "threshold": self.threshold,
            "token_count": self.token_count,
            "window_size": self.window_size,
            "source": self.source,
            "reason": self.reason,
        }


def _clamp_logprob(lp: float, min_logprob: float = DEFAULT_DEEPCONF_MIN_LOGPROB) -> float:
    val = float(lp)
    if math.isnan(val) or val < min_logprob:
        return min_logprob
    if val > 0.0:
        return 0.0
    return val


def _prob_to_logprob(p: float, min_logprob: float = DEFAULT_DEEPCONF_MIN_LOGPROB) -> float:
    val = float(p)
    if math.isnan(val) or val <= 0.0:
        return min_logprob
    if val >= 1.0:
        return 0.0
    floor_p = math.exp(min_logprob)
    if val <= floor_p:
        return min_logprob
    return _clamp_logprob(math.log(val), min_logprob=min_logprob)


def compute_deepconf_token_confidence(
    logprobs: Sequence[float] | None = None,
    *,
    probs: Sequence[float] | None = None,
    top_k: int = DEFAULT_DEEPCONF_TOP_K,
    min_logprob: float = DEFAULT_DEEPCONF_MIN_LOGPROB,
) -> float:
    """Exact DeepConf per-token confidence: C_i = -(1/k) * sum_{j=1..k} log P_i(j)."""
    if logprobs is not None:
        lps = [_clamp_logprob(x, min_logprob=min_logprob) for x in logprobs]
    elif probs is not None:
        lps = [_prob_to_logprob(x, min_logprob=min_logprob) for x in probs]
    else:
        raise ValueError("Provide either `logprobs` or `probs`.")
    if not lps:
        raise ValueError("Empty logprobs/probs sequence.")
    if len(lps) > top_k:
        lps.sort(reverse=True)
        lps = lps[:top_k]
    return -math.fsum(lps) / len(lps)


def _extract_token_confidences_from_response(
    response_body: Mapping[str, Any],
    *,
    top_k: int = DEFAULT_DEEPCONF_TOP_K,
    min_logprob: float = DEFAULT_DEEPCONF_MIN_LOGPROB,
) -> tuple[list[float], str]:
    """Extract per-token DeepConf C_i values from OpenAI or llama-server response payloads."""
    confidences: list[float] = []

    # 1. OpenAI chat completion format: choices[0].logprobs.content[*].top_logprobs
    choices = response_body.get("choices")
    if isinstance(choices, Sequence) and choices and isinstance(choices[0], Mapping):
        lp_block = choices[0].get("logprobs")
        if isinstance(lp_block, Mapping):
            content_entries = lp_block.get("content")
            if isinstance(content_entries, Sequence) and not isinstance(content_entries, (str, bytes)):
                for entry in content_entries:
                    if not isinstance(entry, Mapping):
                        continue
                    top_lps = entry.get("top_logprobs")
                    lps: list[float] = []
                    if isinstance(top_lps, Mapping):
                        lps = [_clamp_logprob(v, min_logprob=min_logprob) for v in top_lps.values() if v is not None]
                    elif isinstance(top_lps, Sequence) and not isinstance(top_lps, (str, bytes)):
                        for item in top_lps:
                            if isinstance(item, Mapping):
                                if item.get("logprob") is not None:
                                    lps.append(_clamp_logprob(item["logprob"], min_logprob=min_logprob))
                                elif item.get("prob") is not None:
                                    lps.append(_prob_to_logprob(item["prob"], min_logprob=min_logprob))
                            elif isinstance(item, (int, float)) and not isinstance(item, bool):
                                lps.append(_clamp_logprob(item, min_logprob=min_logprob))
                    if not lps and entry.get("logprob") is not None:
                        lps = [_clamp_logprob(entry["logprob"], min_logprob=min_logprob)]
                    if lps:
                        confidences.append(
                            compute_deepconf_token_confidence(lps, top_k=top_k, min_logprob=min_logprob)
                        )
                if confidences:
                    return confidences, "response_logprobs"

    # 2. Native llama-server format: completion_probabilities[*].probs / top_logprobs
    comp_probs = response_body.get("completion_probabilities")
    if isinstance(comp_probs, Sequence) and not isinstance(comp_probs, (str, bytes)):
        for entry in comp_probs:
            if not isinstance(entry, Mapping):
                continue
            lps = []
            raw_top = entry.get("top_logprobs") or entry.get("probs") or entry.get("top_probs")
            if isinstance(raw_top, Sequence) and not isinstance(raw_top, (str, bytes)):
                for item in raw_top:
                    if isinstance(item, Mapping):
                        if item.get("logprob") is not None:
                            lps.append(_clamp_logprob(item["logprob"], min_logprob=min_logprob))
                        elif item.get("prob") is not None:
                            lps.append(_prob_to_logprob(item["prob"], min_logprob=min_logprob))
                    elif isinstance(item, (int, float)) and not isinstance(item, bool):
                        lps.append(_prob_to_logprob(item, min_logprob=min_logprob))
            if lps:
                confidences.append(compute_deepconf_token_confidence(lps, top_k=top_k, min_logprob=min_logprob))
        if confidences:
            return confidences, "completion_probabilities"

    return [], "unavailable"


def evaluate_deepconf_response(
    response_body: Mapping[str, Any],
    *,
    threshold: float = DEFAULT_DEEPCONF_G_MIN_THRESHOLD,
    window_size: int = DEFAULT_DEEPCONF_WINDOW,
    top_k: int = DEFAULT_DEEPCONF_TOP_K,
    require_signal: bool = False,
) -> DeepConfEvaluation:
    """Evaluate DeepConf lowest group confidence `G_min >= threshold`."""
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")

    # Check precomputed DeepConf telemetry block first (e.g., emitted by ExoCore proxy / DeepConfGovernor)
    for key in ("deepconf", "deepconf_gate", "deepconf_telemetry"):
        block = response_body.get(key)
        if isinstance(block, Mapping):
            g_min_raw = block.get("g_min")
            if g_min_raw is None:
                g_min_raw = block.get("lowest_group_confidence")
            if isinstance(g_min_raw, (int, float)) and not isinstance(g_min_raw, bool):
                g_min = float(g_min_raw)
                mean_c = block.get("mean_confidence")
                mean_val = float(mean_c) if isinstance(mean_c, (int, float)) and not isinstance(mean_c, bool) else g_min
                tok_n = int(block.get("tokens_generated") or block.get("token_count") or 0)
                ok = g_min >= threshold
                reason = "" if ok else f"DeepConf G_min={g_min:.4f} < threshold={threshold:.4f}"
                return DeepConfEvaluation(
                    available=True,
                    passed=ok,
                    g_min=g_min,
                    mean_confidence=mean_val,
                    threshold=threshold,
                    token_count=tok_n,
                    window_size=window_size,
                    source="precomputed_telemetry",
                    reason=reason,
                )

    # Compute exact sliding-window G_W(t) and G_min from per-token logprobs/probs
    confidences, source = _extract_token_confidences_from_response(response_body, top_k=top_k)
    if not confidences:
        if require_signal:
            return DeepConfEvaluation(
                available=False,
                passed=False,
                g_min=None,
                mean_confidence=None,
                threshold=threshold,
                token_count=0,
                window_size=window_size,
                source="unavailable",
                reason="DeepConf required, but no logprobs or precomputed G_min telemetry returned.",
            )
        return DeepConfEvaluation(
            available=False,
            passed=True,
            g_min=None,
            mean_confidence=None,
            threshold=threshold,
            token_count=0,
            window_size=window_size,
            source="unavailable",
            reason="",
        )

    eff_w = min(window_size, len(confidences))
    win: collections.deque[float] = collections.deque()
    win_sum = 0.0
    g_min = math.inf
    for idx, c_i in enumerate(confidences, start=1):
        if len(win) == eff_w:
            evicted = win.popleft()
            win.append(c_i)
            win_sum += c_i - evicted
        else:
            win.append(c_i)
            win_sum += c_i
        if idx % eff_w == 0:
            win_sum = math.fsum(win)
        if len(win) == eff_w:
            g_w = win_sum / eff_w
            if g_w < g_min:
                g_min = g_w

    mean_conf = math.fsum(confidences) / len(confidences)
    if math.isinf(g_min):
        g_min = mean_conf

    ok = g_min >= threshold
    reason = "" if ok else f"DeepConf G_min={g_min:.4f} < threshold={threshold:.4f} (W={eff_w}, n={len(confidences)})"
    return DeepConfEvaluation(
        available=True,
        passed=ok,
        g_min=g_min,
        mean_confidence=mean_conf,
        threshold=threshold,
        token_count=len(confidences),
        window_size=eff_w,
        source=source,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Deterministic Verifiers (Syntax / Test / JSON / Tool-Call / Safe-Math)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of deterministic verification on a JIT candidate response."""

    passed: bool
    checks_run: tuple[str, ...]
    failure_trace: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks_run": list(self.checks_run),
            "failure_trace": self.failure_trace,
            "details": self.details,
        }


VerifierCallable = Callable[[Mapping[str, Any], str, Mapping[str, Any]], VerificationResult | tuple[bool, str] | bool]

_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```(?:\w*)\s*\n(.*?)```", flags=re.DOTALL)
_FINAL_ANSWER_RE = re.compile(r"FINAL_ANSWER\s*:\s*(.+)", flags=re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)", flags=re.DOTALL | re.IGNORECASE)


def extract_python_blocks(text: str) -> list[str]:
    """Extract fenced Python code blocks cleanly."""
    blocks = [m.group(1) for m in _PYTHON_FENCE_RE.finditer(text or "")]
    return blocks


def verify_python_syntax(text: str, *, require_code_block: bool = False) -> tuple[bool, str]:
    """Verify every fenced Python block in `text` parses with `ast.parse`."""
    blocks = extract_python_blocks(text)
    if not blocks:
        if require_code_block:
            return False, "PythonSyntaxError: No fenced ```python code block found in response."
        return True, ""
    for idx, code in enumerate(blocks, start=1):
        try:
            ast.parse(code)
        except SyntaxError as exc:
            line_info = f"line {exc.lineno}, col {exc.offset}" if exc.lineno else "unknown line"
            return False, f"PythonSyntaxError in block #{idx} ({line_info}): {exc.msg}"
    return True, ""


def verify_python_tests(
    text: str,
    test_code: str,
    *,
    timeout_sec: float = 10.0,
) -> tuple[bool, str]:
    """Execute caller-supplied deterministic test assertions against the last Python block."""
    blocks = extract_python_blocks(text)
    if not blocks:
        return False, "PythonTestError: No fenced ```python code block found to execute tests against."
    code = blocks[-1]
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, f"PythonSyntaxError before test run (line {exc.lineno}): {exc.msg}"

    sentinel = "__TRIAD_VERIFIER_PASS__"
    script = f"{code}\n\n{test_code}\nprint({sentinel!r})\n"
    env = {"PYTHONDONTWRITEBYTECODE": "1", "PATH": os.environ.get("PATH", "")}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return False, f"PythonTestTimeout: Verification test exceeded {timeout_sec:.1f}s limit."

    if proc.returncode == 0 and sentinel in (proc.stdout or ""):
        return True, ""

    combined = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
    return False, f"PythonTestFailure (rc={proc.returncode}): {combined[-800:]}"


def _extract_matched_json_substring(text: str) -> str | None:
    """Depth-aware JSON object/array extractor (never uses naive .split())."""
    s = (text or "").strip()
    if not s:
        return None
    # Strip markdown code fence if wrapped
    fence = _ANY_FENCE_RE.search(s)
    if fence:
        candidate = fence.group(1).strip()
        if candidate.startswith(("{", "[")):
            s = candidate

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = s.find(open_ch)
        if start == -1:
            continue
        depth = 0
        in_str = False
        escaped = False
        for idx in range(start, len(s)):
            ch = s[idx]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return s[start : idx + 1]
    return None


def verify_json_output(
    text: str,
    *,
    required_keys: Sequence[str] | None = None,
) -> tuple[bool, str]:
    """Verify response contains valid JSON and optional required top-level keys."""
    cleaned = _THINK_BLOCK_RE.sub("", text or "").strip()
    candidate = cleaned
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as first_err:
        extracted = _extract_matched_json_substring(cleaned)
        if extracted is None:
            return False, f"JSONDecodeError: {first_err.msg} at pos {first_err.pos}"
        try:
            parsed = json.loads(extracted)
        except json.JSONDecodeError as second_err:
            return False, f"JSONDecodeError: {second_err.msg} at pos {second_err.pos}"

    if required_keys:
        if not isinstance(parsed, dict):
            return False, f"JSONSchemaError: expected object with keys {list(required_keys)}, got {type(parsed).__name__}"
        missing = [k for k in required_keys if k not in parsed]
        if missing:
            return False, f"JSONSchemaError: missing required keys {missing}"
    return True, ""


def verify_tool_calls(payload: Mapping[str, Any], response_body: Mapping[str, Any]) -> tuple[bool, str]:
    """Verify emitted OpenAI tool_calls match declared tools and carry valid JSON arguments."""
    tool_calls = _extract_response_tool_calls(response_body)
    if not tool_calls:
        return True, ""

    declared_names: set[str] = set()
    raw_tools = payload.get("tools") or []
    if isinstance(raw_tools, Sequence):
        for t in raw_tools:
            if isinstance(t, Mapping):
                fn = t.get("function")
                if isinstance(fn, Mapping) and fn.get("name"):
                    declared_names.add(str(fn["name"]))
                elif t.get("name"):
                    declared_names.add(str(t["name"]))

    for idx, tc in enumerate(tool_calls, start=1):
        fn = tc.get("function")
        if not isinstance(fn, Mapping):
            return False, f"ToolCallError #{idx}: missing 'function' object."
        name = str(fn.get("name") or "").strip()
        if not name:
            return False, f"ToolCallError #{idx}: empty tool function name."
        if declared_names and name not in declared_names:
            return False, f"ToolCallError #{idx}: undeclared tool {name!r}; allowed={sorted(declared_names)}."
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                return False, f"ToolCallError #{idx} ({name}): invalid JSON arguments: {exc.msg}"
            if not isinstance(parsed_args, dict):
                return False, f"ToolCallError #{idx} ({name}): tool arguments must be a JSON object."
        elif raw_args is not None and not isinstance(raw_args, dict):
            return False, f"ToolCallError #{idx} ({name}): unsupported arguments type {type(raw_args).__name__}."
    return True, ""


# Safe AST Math Evaluator (zero eval(), pure stdlib!)
_SAFE_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_MATH_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}
_SAFE_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def safe_eval_math_expr(expr: str) -> float:
    """Safely evaluate a pure arithmetic expression via Python AST (never uses eval)."""
    cleaned = expr.strip().replace("^", "**")
    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in _SAFE_MATH_CONSTS:
            return _SAFE_MATH_CONSTS[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
            return _SAFE_UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent magnitude too large for safe math verifier.")
            return _SAFE_BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_MATH_FUNCS:
            args = [_eval(a) for a in node.args]
            return float(_SAFE_MATH_FUNCS[node.func.id](*args))
        raise ValueError(f"Unsupported AST node in math expression: {type(node).__name__}")

    val = _eval(tree)
    if math.isnan(val) or math.isinf(val):
        raise ValueError("Math expression evaluated to NaN/Inf.")
    return val


def _extract_matched_boxed(text: str) -> str | None:
    matches = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text or ""))
    for m in reversed(matches):
        idx = text.find("{", m.start())
        depth = 0
        for pos in range(idx, len(text)):
            ch = text[pos]
            if ch == "{" and (pos == 0 or text[pos - 1] != "\\"):
                depth += 1
            elif ch == "}" and (pos == 0 or text[pos - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    return text[idx + 1 : pos].strip()
    return None


def extract_numeric_answer(text: str) -> float | None:
    """Extract a final numeric answer from \\boxed{...}, FINAL_ANSWER:, or trailing expression."""
    cleaned = _THINK_BLOCK_RE.sub("", text or "").strip()
    candidate = _extract_matched_boxed(cleaned)
    if candidate is None:
        finals = _FINAL_ANSWER_RE.findall(cleaned)
        if finals:
            candidate = finals[-1].strip()
    if candidate is None:
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        candidate = lines[-1] if lines else ""
    candidate = candidate.strip("`*$ .")
    candidate = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", candidate)
    # Try simple fraction or arithmetic expression first
    try:
        return safe_eval_math_expr(candidate)
    except Exception:
        pass
    # Fallback: last number in candidate
    nums = re.findall(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?", candidate)
    if nums:
        try:
            return float(Decimal(nums[-1]))
        except (InvalidOperation, ValueError):
            return None
    return None


def verify_math_answer(
    text: str,
    *,
    expected: float | int | str,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> tuple[bool, str]:
    """Verify numeric answer in `text` matches `expected` within tolerance."""
    exp_val = safe_eval_math_expr(str(expected)) if isinstance(expected, str) else float(expected)
    got_val = extract_numeric_answer(text)
    if got_val is None:
        return False, f"MathVerificationError: Could not extract numeric answer (expected {exp_val})."
    if math.isclose(got_val, exp_val, rel_tol=rel_tol, abs_tol=abs_tol):
        return True, ""
    return False, f"MathVerificationError: got={got_val}, expected={exp_val} (abs_diff={abs(got_val - exp_val):.6g})."


def run_deterministic_verifiers(
    payload: Mapping[str, Any],
    response_body: Mapping[str, Any],
    *,
    verifier: VerifierCallable | None = None,
    verifier_spec: Mapping[str, Any] | None = None,
) -> VerificationResult:
    """Run all applicable deterministic verifiers on a candidate JIT response."""
    content = _extract_response_content(response_body)
    tool_calls = _extract_response_tool_calls(response_body)
    checks_run: list[str] = []
    failures: list[str] = []
    details: dict[str, Any] = {}

    # 1. Non-empty check
    checks_run.append("non_empty")
    if not content.strip() and not tool_calls:
        failures.append("EmptyResponseError: Candidate returned empty content and no tool_calls.")

    # 2. Declared tool-call structure check
    if tool_calls or payload.get("tools"):
        checks_run.append("tool_calls")
        ok_tc, err_tc = verify_tool_calls(payload, response_body)
        details["tool_calls_ok"] = ok_tc
        if not ok_tc:
            failures.append(err_tc)

    # 3. JSON check when response_format requests JSON
    resp_fmt = payload.get("response_format")
    if isinstance(resp_fmt, Mapping) and str(resp_fmt.get("type", "")).lower() in ("json_object", "json_schema"):
        checks_run.append("json_format")
        req_keys: list[str] | None = None
        if isinstance(resp_fmt.get("json_schema"), Mapping):
            schema = resp_fmt["json_schema"].get("schema")
            if isinstance(schema, Mapping) and isinstance(schema.get("required"), list):
                req_keys = [str(k) for k in schema["required"]]
        ok_j, err_j = verify_json_output(content, required_keys=req_keys)
        details["json_format_ok"] = ok_j
        if not ok_j:
            failures.append(err_j)

    # 4. Automatic Python AST syntax check whenever ```python code blocks appear
    if extract_python_blocks(content):
        checks_run.append("python_syntax")
        ok_py, err_py = verify_python_syntax(content)
        details["python_syntax_ok"] = ok_py
        if not ok_py:
            failures.append(err_py)

    # 5. Declarative verifier_spec (optional: python_syntax, python_test, json, math)
    if verifier_spec:
        kind = str(verifier_spec.get("kind", "")).strip().lower()
        if kind == "python_syntax":
            checks_run.append("spec:python_syntax")
            ok_s, err_s = verify_python_syntax(content, require_code_block=bool(verifier_spec.get("require_code_block", True)))
            if not ok_s:
                failures.append(err_s)
        elif kind == "python_test":
            checks_run.append("spec:python_test")
            ok_t, err_t = verify_python_tests(
                content,
                str(verifier_spec.get("test_code", "")),
                timeout_sec=float(verifier_spec.get("timeout_sec", 10.0)),
            )
            if not ok_t:
                failures.append(err_t)
        elif kind == "json":
            checks_run.append("spec:json")
            ok_sj, err_sj = verify_json_output(content, required_keys=verifier_spec.get("required_keys"))
            if not ok_sj:
                failures.append(err_sj)
        elif kind == "math":
            checks_run.append("spec:math")
            ok_m, err_m = verify_math_answer(
                content,
                expected=verifier_spec["expected"],
                rel_tol=float(verifier_spec.get("rel_tol", 1e-6)),
                abs_tol=float(verifier_spec.get("abs_tol", 1e-6)),
            )
            if not ok_m:
                failures.append(err_m)
        elif kind:
            failures.append(f"UnknownVerifierSpecError: unsupported verifier_spec kind {kind!r}")

    # 6. Custom caller-supplied deterministic verifier hook
    if verifier is not None:
        checks_run.append("custom_verifier")
        res = verifier(payload, content, response_body)
        if isinstance(res, VerificationResult):
            if not res.passed:
                failures.append(res.failure_trace or "Custom verifier returned passed=False.")
            details["custom_verifier"] = res.details
        elif isinstance(res, tuple) and len(res) == 2:
            ok_c, err_c = bool(res[0]), str(res[1] or "")
            if not ok_c:
                failures.append(err_c or "Custom verifier failed.")
        else:
            if not bool(res):
                failures.append("Custom verifier returned False.")

    return VerificationResult(
        passed=(len(failures) == 0),
        checks_run=tuple(checks_run),
        failure_trace=" | ".join(failures),
        details=details,
    )


# ---------------------------------------------------------------------------
# Per-Socket Circuit Breaker
# ---------------------------------------------------------------------------


@dataclass
class CircuitBreakerConfig:
    """Configuration for per-socket circuit breaker health tracking."""

    failure_threshold: int = 3
    recovery_timeout_sec: float = 30.0
    half_open_max_calls: int = 1


class SocketCircuitBreaker:
    """Thread-safe per-socket circuit breaker (`CLOSED -> OPEN -> HALF_OPEN -> CLOSED`)."""

    def __init__(
        self,
        socket_name: str,
        config: CircuitBreakerConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.socket_name = socket_name
        self.config = config or CircuitBreakerConfig()
        if self.config.failure_threshold <= 0:
            raise ValueError("failure_threshold must be >= 1")
        if self.config.recovery_timeout_sec < 0:
            raise ValueError("recovery_timeout_sec must be >= 0")
        self._clock = clock
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._total_failures = 0
        self._total_successes = 0
        self._opened_at: float | None = None
        self._half_open_in_flight = 0
        self._last_error: str = ""

    def _refresh_state_locked(self) -> CircuitState:
        if self._state == CircuitState.OPEN and self._opened_at is not None:
            if (self._clock() - self._opened_at) >= self.config.recovery_timeout_sec:
                self._state = CircuitState.HALF_OPEN
                self._half_open_in_flight = 0
        return self._state

    @property
    def state(self) -> CircuitState:
        with self._lock:
            return self._refresh_state_locked()

    def allow_request(self) -> bool:
        """Reserve execution permission for a call if circuit is CLOSED or HALF_OPEN probe slot open."""
        with self._lock:
            st = self._refresh_state_locked()
            if st == CircuitState.CLOSED:
                return True
            if st == CircuitState.HALF_OPEN:
                if self._half_open_in_flight < self.config.half_open_max_calls:
                    self._half_open_in_flight += 1
                    return True
                return False
            return False

    def record_success(self) -> None:
        with self._lock:
            self._total_successes += 1
            self._consecutive_failures = 0
            self._state = CircuitState.CLOSED
            self._opened_at = None
            self._half_open_in_flight = 0
            self._last_error = ""

    def record_failure(self, reason: str, *, transient: bool = True) -> None:
        with self._lock:
            if not transient:
                # Client-side 4xx errors do not reflect backend outage; release half-open slot if held
                if self._state == CircuitState.HALF_OPEN and self._half_open_in_flight > 0:
                    self._half_open_in_flight -= 1
                return
            self._total_failures += 1
            self._consecutive_failures += 1
            self._last_error = reason[:300]
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._half_open_in_flight = 0
            elif self._consecutive_failures >= self.config.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._half_open_in_flight = 0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            st = self._refresh_state_locked()
            retry_after = 0.0
            if st == CircuitState.OPEN and self._opened_at is not None:
                retry_after = max(0.0, self.config.recovery_timeout_sec - (self._clock() - self._opened_at))
            return {
                "socket_name": self.socket_name,
                "state": st.value,
                "consecutive_failures": self._consecutive_failures,
                "total_failures": self._total_failures,
                "total_successes": self._total_successes,
                "failure_threshold": self.config.failure_threshold,
                "recovery_timeout_sec": self.config.recovery_timeout_sec,
                "retry_after_sec": round(retry_after, 3),
                "last_error": self._last_error,
            }


# ---------------------------------------------------------------------------
# Thread-Safe Routing Metrics
# ---------------------------------------------------------------------------


class RoutingMetrics:
    """Thread-safe routing telemetry tracker with SHA-256 summary receipt export."""

    def __init__(self, *, default_architect_baseline_sec: float | None = None):
        self._lock = threading.Lock()
        self._default_architect_baseline_sec = default_architect_baseline_sec
        self.total_requests: int = 0
        self.jit_handled_count: int = 0
        self.architect_direct_count: int = 0
        self.vision_handled_count: int = 0
        self.cascade_attempted_count: int = 0
        self.escalation_count: int = 0
        self.verifier_catch_count: int = 0
        self.deepconf_catch_count: int = 0
        self.failover_count: int = 0
        self.raw_bypass_count: int = 0
        self.override_count: int = 0
        self.intent_counts: dict[str, int] = {ic.value: 0 for ic in IntentClass}
        self._jit_latencies: list[float] = []
        self._jit_handled_latencies: list[float] = []
        self._architect_latencies: list[float] = []

    def _reference_architect_latency_locked(self) -> float | None:
        if self._architect_latencies:
            return math.fsum(self._architect_latencies) / len(self._architect_latencies)
        return self._default_architect_baseline_sec

    def record(
        self,
        *,
        intent: IntentClass,
        final_socket: str,
        cascade_attempted: bool,
        escalated: bool,
        verifier_caught: bool,
        deepconf_caught: bool,
        failover_occurred: bool,
        raw_bypass: bool,
        override_used: bool,
        jit_latency_sec: float | None,
        architect_latency_sec: float | None,
    ) -> float:
        """Record one completed routing event and return computed latency saved (sec)."""
        with self._lock:
            self.total_requests += 1
            self.intent_counts[intent.value] = self.intent_counts.get(intent.value, 0) + 1

            if jit_latency_sec is not None and jit_latency_sec >= 0.0:
                self._jit_latencies.append(float(jit_latency_sec))
            if architect_latency_sec is not None and architect_latency_sec >= 0.0:
                self._architect_latencies.append(float(architect_latency_sec))

            if cascade_attempted:
                self.cascade_attempted_count += 1
            if escalated:
                self.escalation_count += 1
            if verifier_caught:
                self.verifier_catch_count += 1
            if deepconf_caught:
                self.deepconf_catch_count += 1
            if failover_occurred:
                self.failover_count += 1
            if raw_bypass:
                self.raw_bypass_count += 1
            if override_used:
                self.override_count += 1

            saved_sec = 0.0
            if final_socket == "jit_agent" and not escalated:
                self.jit_handled_count += 1
                if jit_latency_sec is not None and jit_latency_sec >= 0.0:
                    self._jit_handled_latencies.append(float(jit_latency_sec))
                    ref_arch = self._reference_architect_latency_locked()
                    if ref_arch is not None:
                        saved_sec = max(0.0, ref_arch - float(jit_latency_sec))
            elif final_socket == "architect" and not escalated:
                self.architect_direct_count += 1
            elif final_socket == "vision_specialist":
                self.vision_handled_count += 1

            return saved_sec

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            total = self.total_requests
            jit_pct = round(100.0 * self.jit_handled_count / total, 2) if total > 0 else 0.0
            esc_rate = (
                round(self.escalation_count / self.cascade_attempted_count, 4)
                if self.cascade_attempted_count > 0
                else 0.0
            )
            overall_esc_rate = round(self.escalation_count / total, 4) if total > 0 else 0.0
            avg_jit = round(math.fsum(self._jit_latencies) / len(self._jit_latencies), 4) if self._jit_latencies else None
            ref_arch_raw = self._reference_architect_latency_locked()
            avg_arch = round(ref_arch_raw, 4) if ref_arch_raw is not None else None
            if ref_arch_raw is not None and self._jit_handled_latencies:
                saved_list = [max(0.0, ref_arch_raw - t) for t in self._jit_handled_latencies]
                total_saved = round(math.fsum(saved_list), 4)
                avg_saved = round(total_saved / len(saved_list), 4)
                avg_saved_all = round(total_saved / total, 4) if total > 0 else 0.0
                saved_pct = round(100.0 * avg_saved / ref_arch_raw, 2) if ref_arch_raw > 0 else 0.0
            else:
                total_saved = 0.0
                avg_saved = 0.0
                avg_saved_all = 0.0
                saved_pct = 0.0
            return {
                "total_requests": total,
                "jit_handled_count": self.jit_handled_count,
                "jit_handled_pct": jit_pct,
                "architect_direct_count": self.architect_direct_count,
                "vision_handled_count": self.vision_handled_count,
                "cascade_attempted_count": self.cascade_attempted_count,
                "escalation_count": self.escalation_count,
                "escalation_rate": esc_rate,
                "overall_escalation_rate": overall_esc_rate,
                "verifier_catch_count": self.verifier_catch_count,
                "deepconf_catch_count": self.deepconf_catch_count,
                "failover_count": self.failover_count,
                "raw_bypass_count": self.raw_bypass_count,
                "override_count": self.override_count,
                "avg_jit_latency_sec": avg_jit,
                "reference_architect_latency_sec": avg_arch,
                "total_latency_saved_sec": total_saved,
                "avg_latency_saved_sec": avg_saved,
                "avg_latency_saved_all_requests_sec": avg_saved_all,
                "latency_saved_pct": saved_pct,
                "intent_counts": dict(self.intent_counts),
            }


# ---------------------------------------------------------------------------
# Smart Triad Cascade Router
# ---------------------------------------------------------------------------


@dataclass
class RouterConfig:
    """Configuration for `SmartTriadRouter`."""

    deepconf_g_min_threshold: float = DEFAULT_DEEPCONF_G_MIN_THRESHOLD
    deepconf_window_size: int = DEFAULT_DEEPCONF_WINDOW
    deepconf_top_k: int = DEFAULT_DEEPCONF_TOP_K
    enable_deepconf: bool = True
    require_deepconf_signal: bool = False
    enable_deterministic_verifiers: bool = True
    circuit_breaker: CircuitBreakerConfig = field(default_factory=CircuitBreakerConfig)
    architect_baseline_latency_sec: float | None = None
    max_draft_chars_in_escalation: int = 3500
    max_trace_chars_in_escalation: int = 1000
    attach_routing_trace: bool = True


@dataclass
class RouteResult:
    """Full structured outcome of routing a single request through `SmartTriadRouter`."""

    response_body: dict[str, Any]
    status_code: int
    classification: ClassificationResult
    final_socket: str
    policy_executed: str
    raw_passthrough: bool
    override_target: str | None
    cascade_attempted: bool
    escalated: bool
    escalation_reasons: tuple[str, ...]
    verification: VerificationResult | None
    deepconf: DeepConfEvaluation | None
    failover_occurred: bool
    failover_from: str | None
    failover_to: str | None
    failover_reason: str
    jit_draft_preview: str
    failure_trace_passed: str
    jit_latency_sec: float | None
    architect_latency_sec: float | None
    total_latency_sec: float
    latency_saved_sec: float
    response_headers: dict[str, str] = field(default_factory=dict)

    def trace_dict(self) -> dict[str, Any]:
        return {
            "intent": self.classification.intent.value,
            "policy_executed": self.policy_executed,
            "final_socket": self.final_socket,
            "override_target": self.override_target,
            "raw_passthrough": self.raw_passthrough,
            "cascade_attempted": self.cascade_attempted,
            "escalated": self.escalated,
            "escalation_reasons": list(self.escalation_reasons),
            "verification": self.verification.to_dict() if self.verification else None,
            "deepconf": self.deepconf.to_dict() if self.deepconf else None,
            "failover_occurred": self.failover_occurred,
            "failover_from": self.failover_from,
            "failover_to": self.failover_to,
            "failover_reason": self.failover_reason,
            "failure_trace_passed": self.failure_trace_passed,
            "jit_latency_sec": round(self.jit_latency_sec, 4) if self.jit_latency_sec is not None else None,
            "architect_latency_sec": round(self.architect_latency_sec, 4) if self.architect_latency_sec is not None else None,
            "total_latency_sec": round(self.total_latency_sec, 4),
            "latency_saved_sec": round(self.latency_saved_sec, 4),
        }


def build_escalation_payload(
    original_payload: Mapping[str, Any],
    *,
    architect_model: str,
    jit_draft: str,
    failure_trace: str,
    max_draft_chars: int = 3500,
    max_trace_chars: int = 1000,
) -> dict[str, Any]:
    """Construct the refinement payload for `architect` carrying JIT's draft + exact failure trace."""
    out = copy.deepcopy(dict(original_payload))
    if architect_model:
        out["model"] = architect_model

    msgs = list(out.get("messages") or [])
    draft_excerpt = (jit_draft or "<empty draft>").strip()[:max_draft_chars]
    trace_excerpt = (failure_trace or "Escalated for frontier verification.").strip()[:max_trace_chars]

    refinement_note = (
        "A fast local JIT agent produced a draft answer that did not pass automated verification "
        "or confidence gating. Inspect the draft and exact failure trace below, diagnose the root "
        "cause, and provide the fully corrected final response.\n\n"
        f"--- JIT DRAFT ---\n{draft_excerpt}\n\n"
        f"--- FAILURE / CONFIDENCE TRACE ---\n{trace_excerpt}\n\n"
        "Provide only the corrected, verified final response."
    )
    msgs.append({"role": "user", "content": refinement_note})
    out["messages"] = msgs
    return out


class SmartTriadRouter:
    """JIT -> Architect Speculative Cascade Router with DeepConf & Circuit Breakers."""

    def __init__(
        self,
        *,
        jit_agent: SocketEndpoint,
        architect: SocketEndpoint,
        vision_specialist: SocketEndpoint | None = None,
        config: RouterConfig | None = None,
        transport: TransportCallable | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config or RouterConfig()
        self._transport: TransportCallable = transport or default_http_transport
        self._clock = clock

        self.sockets: dict[str, SocketEndpoint] = {
            "jit_agent": jit_agent,
            "architect": architect,
        }
        if vision_specialist is not None:
            self.sockets["vision_specialist"] = vision_specialist

        self.breakers: dict[str, SocketCircuitBreaker] = {
            name: SocketCircuitBreaker(name, self.config.circuit_breaker, clock=clock)
            for name in self.sockets
        }

        baseline_arch = self.config.architect_baseline_latency_sec
        if baseline_arch is None and architect.baseline_latency_sec is not None:
            baseline_arch = architect.baseline_latency_sec
        self.metrics = RoutingMetrics(default_architect_baseline_sec=baseline_arch)

    def _prepare_socket_payload(
        self,
        endpoint: SocketEndpoint,
        payload: Mapping[str, Any],
        *,
        raw_mode: bool,
    ) -> dict[str, Any]:
        out = copy.deepcopy(dict(payload))
        if raw_mode:
            # Strict Owner-Sovereign raw passthrough: ZERO payload modification!
            return out
        if endpoint.model:
            out["model"] = endpoint.model
        if not endpoint.supports_parallel_tool_calls and (out.get("tools") or "parallel_tool_calls" in out):
            out["parallel_tool_calls"] = False
        return out

    def _call_socket(
        self,
        socket_name: str,
        payload: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None,
        raw_mode: bool,
    ) -> SocketResponse:
        endpoint = self.sockets[socket_name]
        breaker = self.breakers[socket_name]
        if not breaker.allow_request():
            snap = breaker.snapshot()
            raise SocketCallError(
                socket_name,
                f"Circuit breaker OPEN (retry_after={snap['retry_after_sec']}s, last_error={snap['last_error']})",
                status_code=503,
                timed_out=False,
                transient=True,
            )

        wire_payload = self._prepare_socket_payload(endpoint, payload, raw_mode=raw_mode)
        fwd_headers: dict[str, str] = {}
        if headers:
            for k, v in headers.items():
                kl = str(k).lower()
                if kl in ("x-exocore-mode", "x-request-id", "x-trace-id"):
                    fwd_headers[str(k)] = str(v)

        try:
            resp = self._transport(endpoint, wire_payload, fwd_headers, endpoint.timeout_sec)
        except SocketCallError as exc:
            breaker.record_failure(str(exc), transient=exc.transient)
            raise
        except Exception as exc:
            msg = str(exc)
            is_to = isinstance(exc, TimeoutError) or "timeout" in msg.lower() or "timed out" in msg.lower()
            breaker.record_failure(msg, transient=True)
            raise SocketCallError(
                socket_name,
                msg,
                status_code=504 if is_to else 503,
                timed_out=is_to,
                transient=True,
            ) from exc

        if resp.status_code >= 500 or resp.status_code in (408, 429):
            err = SocketCallError(
                socket_name,
                f"Upstream returned HTTP {resp.status_code}",
                status_code=resp.status_code,
                timed_out=(resp.status_code in (408, 504)),
                transient=True,
                response_body=resp.body,
            )
            breaker.record_failure(str(err), transient=True)
            raise err

        if 400 <= resp.status_code < 500:
            # Client error (e.g. 401 unauthorized / 400 bad request): do not trip server breaker!
            breaker.record_failure(f"HTTP {resp.status_code}", transient=False)
            return resp

        breaker.record_success()
        return resp

    def _failover_peers(self, primary: str) -> list[str]:
        if primary == "jit_agent":
            return ["architect"]
        if primary == "architect":
            return ["jit_agent"]
        if primary == "vision_specialist":
            return ["architect", "jit_agent"]
        return [name for name in ("architect", "jit_agent") if name != primary and name in self.sockets]

    def _call_with_failover(
        self,
        primary: str,
        payload: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None,
        raw_mode: bool,
        allow_failover: bool = True,
    ) -> tuple[SocketResponse, bool, str | None, str | None, str]:
        """Call `primary` socket, failing over cleanly to healthy peers on transient/outage errors."""
        errors: dict[str, str] = {}
        try:
            resp = self._call_socket(primary, payload, headers=headers, raw_mode=raw_mode)
            return resp, False, None, None, ""
        except SocketCallError as exc:
            if not exc.transient or not allow_failover:
                raise
            errors[primary] = str(exc)

        for peer in self._failover_peers(primary):
            if peer not in self.sockets:
                continue
            try:
                resp = self._call_socket(peer, payload, headers=headers, raw_mode=raw_mode)
                return resp, True, primary, peer, errors[primary]
            except SocketCallError as peer_exc:
                errors[peer] = str(peer_exc)

        raise AllSocketsUnavailableError(
            f"Primary socket '{primary}' and all failover peers failed: {errors}",
            errors=errors,
        )

    def route(
        self,
        payload: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
        verifier: VerifierCallable | None = None,
        verifier_spec: Mapping[str, Any] | None = None,
        deepconf_threshold: float | None = None,
    ) -> RouteResult:
        """Route an OpenAI `/v1/chat/completions` request through the Triad Cascade Router."""
        t_start = self._clock()
        classification = classify_request(payload)
        raw_mode = is_raw_passthrough_mode(headers)
        override_target = parse_route_target_override(headers)
        dc_thresh = (
            float(deepconf_threshold)
            if deepconf_threshold is not None
            else self.config.deepconf_g_min_threshold
        )

        # Resolve execution policy: Owner-Sovereign overrides take absolute precedence!
        if raw_mode:
            if override_target == "jit":
                policy = "jit_direct"
            elif override_target == "architect":
                policy = "architect_direct"
            elif override_target == "vision":
                policy = "vision_direct"
            else:
                # Raw mode skips speculative cascade rewriting and forwards verbatim to single target
                if classification.intent == IntentClass.DEEP_REASONING_OR_PROOF:
                    policy = "architect_direct"
                elif classification.intent == IntentClass.MULTIMODAL_VISION:
                    policy = "vision_direct"
                else:
                    policy = "jit_direct"
        elif override_target == "jit":
            policy = "jit_direct"
        elif override_target == "architect":
            policy = "architect_direct"
        elif override_target == "cascade":
            policy = "cascade"
        elif override_target == "vision":
            policy = "vision_direct"
        else:
            policy = classification.recommended_policy

        jit_latency: float | None = None
        arch_latency: float | None = None
        cascade_attempted = False
        escalated = False
        escalation_reasons: list[str] = []
        verification: VerificationResult | None = None
        deepconf: DeepConfEvaluation | None = None
        failover_occurred = False
        failover_from: str | None = None
        failover_to: str | None = None
        failover_reason = ""
        jit_draft_preview = ""
        failure_trace_passed = ""

        # --- Execution Branch 1: Direct Single-Socket Path ---
        if policy in ("jit_direct", "architect_direct", "vision_direct"):
            if policy == "jit_direct":
                primary = "jit_agent"
            elif policy == "architect_direct":
                primary = "architect"
            else:
                primary = "vision_specialist" if "vision_specialist" in self.sockets else "architect"

            resp, failover_occurred, failover_from, failover_to, failover_reason = self._call_with_failover(
                primary,
                payload,
                headers=headers,
                raw_mode=raw_mode,
                allow_failover=True,
            )
            final_socket = resp.socket_name
            if final_socket == "jit_agent":
                jit_latency = resp.latency_sec
            elif final_socket == "architect":
                arch_latency = resp.latency_sec
            final_body = copy.deepcopy(resp.body)
            status_code = resp.status_code

        # --- Execution Branch 2: Speculative Cascade (JIT -> Verifier + DeepConf -> Architect) ---
        else:
            cascade_attempted = True
            jit_resp, jit_failed_over, f_from, f_to, f_reason = self._call_with_failover(
                "jit_agent",
                payload,
                headers=headers,
                raw_mode=False,
                allow_failover=True,
            )

            if jit_failed_over:
                # JIT socket was down/OPEN -> request was already served cleanly by failover architect!
                failover_occurred = True
                failover_from = f_from
                failover_to = f_to
                failover_reason = f_reason
                final_socket = jit_resp.socket_name
                if final_socket == "architect":
                    arch_latency = jit_resp.latency_sec
                final_body = copy.deepcopy(jit_resp.body)
                status_code = jit_resp.status_code
            else:
                jit_latency = jit_resp.latency_sec
                jit_content = _extract_response_content(jit_resp.body)
                jit_draft_preview = jit_content.strip()[:260]

                # 1. Deterministic Verifier Gate
                if self.config.enable_deterministic_verifiers or verifier is not None or verifier_spec is not None:
                    verification = run_deterministic_verifiers(
                        payload,
                        jit_resp.body,
                        verifier=verifier,
                        verifier_spec=verifier_spec,
                    )
                    if not verification.passed:
                        escalation_reasons.append(f"verifier_failed: {verification.failure_trace}")

                # 2. DeepConf Group Confidence Gate (G_min >= threshold)
                if self.config.enable_deepconf:
                    deepconf = evaluate_deepconf_response(
                        jit_resp.body,
                        threshold=dc_thresh,
                        window_size=self.config.deepconf_window_size,
                        top_k=self.config.deepconf_top_k,
                        require_signal=self.config.require_deepconf_signal,
                    )
                    if not deepconf.passed:
                        escalation_reasons.append(f"deepconf_low: {deepconf.reason}")

                if not escalation_reasons:
                    # JIT draft passed all deterministic + DeepConf confidence checks -> ZERO architect calls!
                    final_socket = "jit_agent"
                    final_body = copy.deepcopy(jit_resp.body)
                    status_code = jit_resp.status_code
                else:
                    # Escalate to Architect with JIT's draft + exact failure/confidence trace!
                    escalated = True
                    failure_trace_passed = " ; ".join(escalation_reasons)
                    esc_payload = build_escalation_payload(
                        payload,
                        architect_model=self.sockets["architect"].model,
                        jit_draft=jit_content,
                        failure_trace=failure_trace_passed,
                        max_draft_chars=self.config.max_draft_chars_in_escalation,
                        max_trace_chars=self.config.max_trace_chars_in_escalation,
                    )
                    try:
                        arch_resp = self._call_socket(
                            "architect",
                            esc_payload,
                            headers=headers,
                            raw_mode=False,
                        )
                        arch_latency = arch_resp.latency_sec
                        final_socket = "architect"
                        final_body = copy.deepcopy(arch_resp.body)
                        status_code = arch_resp.status_code
                    except SocketCallError as arch_exc:
                        # Architect is down during escalation -> gracefully degrade to JIT response without dropping user!
                        failover_occurred = True
                        failover_from = "architect"
                        failover_to = "jit_agent"
                        failover_reason = f"escalation_degraded_fallback: {arch_exc}"
                        final_socket = "jit_agent"
                        final_body = copy.deepcopy(jit_resp.body)
                        status_code = jit_resp.status_code

        verifier_caught = bool(verification is not None and not verification.passed)
        deepconf_caught = bool(deepconf is not None and not deepconf.passed)

        saved_sec = self.metrics.record(
            intent=classification.intent,
            final_socket=final_socket,
            cascade_attempted=cascade_attempted,
            escalated=escalated,
            verifier_caught=verifier_caught,
            deepconf_caught=deepconf_caught,
            failover_occurred=failover_occurred,
            raw_bypass=raw_mode,
            override_used=(override_target is not None),
            jit_latency_sec=jit_latency,
            architect_latency_sec=arch_latency,
        )

        total_elapsed = max(
            self._clock() - t_start,
            (jit_latency or 0.0) + (arch_latency or 0.0),
        )

        resp_headers = {
            "X-Triad-Final-Socket": final_socket,
            "X-Triad-Intent": classification.intent.value,
            "X-Triad-Policy": policy,
            "X-Triad-Escalated": "true" if escalated else "false",
            "X-Triad-Failover": "true" if failover_occurred else "false",
            "X-Triad-Raw-Passthrough": "true" if raw_mode else "false",
        }

        result = RouteResult(
            response_body=final_body,
            status_code=status_code,
            classification=classification,
            final_socket=final_socket,
            policy_executed=policy,
            raw_passthrough=raw_mode,
            override_target=override_target,
            cascade_attempted=cascade_attempted,
            escalated=escalated,
            escalation_reasons=tuple(escalation_reasons),
            verification=verification,
            deepconf=deepconf,
            failover_occurred=failover_occurred,
            failover_from=failover_from,
            failover_to=failover_to,
            failover_reason=failover_reason,
            jit_draft_preview=jit_draft_preview,
            failure_trace_passed=failure_trace_passed,
            jit_latency_sec=jit_latency,
            architect_latency_sec=arch_latency,
            total_latency_sec=total_elapsed,
            latency_saved_sec=saved_sec,
            response_headers=resp_headers,
        )

        # NEVER mutate response body on X-ExoCore-Mode: raw!
        if not raw_mode and self.config.attach_routing_trace and isinstance(result.response_body, dict):
            result.response_body["triad_routing_trace"] = result.trace_dict()

        return result

    def health_status(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "router": "smart_triad_router",
            "owner_sovereign_mode": True,
            "organ_53_deepconf_enabled": self.config.enable_deepconf,
            "organ_53_g_min_threshold": self.config.deepconf_g_min_threshold,
            "sockets": {k: v.public_summary() for k, v in self.sockets.items()},
            "circuit_breakers": {k: b.snapshot() for k, b in self.breakers.items()},
            "metrics": self.metrics.snapshot(),
        }

    def export_summary_receipt(self) -> dict[str, Any]:
        """Build a SHA-256 sealed routing metrics summary receipt."""
        doc: dict[str, Any] = {
            "schema_version": METRICS_RECEIPT_SCHEMA_VERSION,
            "timestamp_utc": _utc_now_iso(),
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
            "deepconf_telemetry": {
                "enabled": self.config.enable_deepconf,
                "g_min_threshold": self.config.deepconf_g_min_threshold,
                "window_size": self.config.deepconf_window_size,
                "top_k": self.config.deepconf_top_k,
            },
            "sockets": {k: v.public_summary() for k, v in self.sockets.items()},
            "circuit_breakers": {k: b.snapshot() for k, b in self.breakers.items()},
            "metrics": self.metrics.snapshot(),
        }
        doc["sha256"] = _canonical_sha256_default(doc)
        return doc

    def write_summary_receipt(self, path: str | Path) -> dict[str, Any]:
        receipt = self.export_summary_receipt()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt


# ---------------------------------------------------------------------------
# Pure-Stdlib OpenAI-Compatible HTTP Proxy Server
# ---------------------------------------------------------------------------


def make_triad_http_server(
    router: SmartTriadRouter,
    *,
    host: str = "127.0.0.1",
    port: int = 18800,
    api_key: str = "",
) -> ThreadingHTTPServer:
    """Create a threaded OpenAI-compatible HTTP proxy backed by `SmartTriadRouter`."""

    class _TriadHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover - quiet server logs
            return

        def _send_json(self, code: int, obj: Any, extra_headers: Mapping[str, str] | None = None) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(str(k), str(v))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            auth = self.headers.get("Authorization") or ""
            if auth == f"Bearer {api_key}":
                return True
            self._send_json(401, {"error": {"message": "Unauthorized", "type": "auth_error"}})
            return False

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, router.health_status())
                return
            if self.path == "/metrics":
                if not self._check_auth():
                    return
                self._send_json(200, router.export_summary_receipt())
                return
            if self.path == "/v1/models":
                if not self._check_auth():
                    return
                data = [
                    {"id": ep.model or name, "object": "model", "socket": name}
                    for name, ep in router.sockets.items()
                ]
                self._send_json(200, {"object": "list", "data": data})
                return
            self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})
                return
            if not self._check_auth():
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length).decode("utf-8")
                payload = json.loads(raw) if raw.strip() else {}
                if not isinstance(payload, dict):
                    raise ValueError("JSON request body must be an object.")
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}"}})
                return

            req_headers = {k: v for k, v in self.headers.items()}
            try:
                res = router.route(payload, headers=req_headers)
                self._send_json(res.status_code, res.response_body, extra_headers=res.response_headers)
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc)}})
            except AllSocketsUnavailableError as exc:
                self._send_json(503, {"error": {"message": str(exc), "socket_errors": exc.errors}})
            except Exception as exc:
                self._send_json(502, {"error": {"message": str(exc)}})

    return ThreadingHTTPServer((host, port), _TriadHandler)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Intelligent Triad Cascade Router (JIT -> Architect Speculative Escalation)"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cls = sub.add_parser("classify", help="Classify a prompt into a canonical Triad intent class")
    p_cls.add_argument("--prompt", required=True)
    p_cls.add_argument("--has-tools", action="store_true")
    p_cls.add_argument("--json-format", action="store_true")

    p_srv = sub.add_parser("serve", help="Run the OpenAI-compatible Triad Cascade HTTP proxy")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=18800)
    p_srv.add_argument("--jit-url", required=True)
    p_srv.add_argument("--jit-model", default="jit-agent")
    p_srv.add_argument("--architect-url", required=True)
    p_srv.add_argument("--architect-model", default="frontier-moe-flash")
    p_srv.add_argument("--vision-url", default="")
    p_srv.add_argument("--vision-model", default="vision-specialist")
    p_srv.add_argument("--api-key-file", default="")
    p_srv.add_argument("--g-min-threshold", type=float, default=DEFAULT_DEEPCONF_G_MIN_THRESHOLD)

    args = parser.parse_args(argv)

    if args.cmd == "classify":
        payload: dict[str, Any] = {"messages": [{"role": "user", "content": args.prompt}]}
        if args.has_tools:
            payload["tools"] = [{"type": "function", "function": {"name": "dummy_tool"}}]
        if args.json_format:
            payload["response_format"] = {"type": "json_object"}
        print(json.dumps(classify_request(payload).to_dict(), indent=2))
        return 0

    if args.cmd == "serve":
        api_key = ""
        if args.api_key_file and Path(args.api_key_file).is_file():
            api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
        vision_ep = (
            SocketEndpoint(name="vision_specialist", base_url=args.vision_url, model=args.vision_model, api_key=api_key, supports_vision=True)
            if args.vision_url
            else None
        )
        router = SmartTriadRouter(
            jit_agent=SocketEndpoint(name="jit_agent", base_url=args.jit_url, model=args.jit_model, api_key=api_key),
            architect=SocketEndpoint(name="architect", base_url=args.architect_url, model=args.architect_model, api_key=api_key, supports_vision=True),
            vision_specialist=vision_ep,
            config=RouterConfig(deepconf_g_min_threshold=args.g_min_threshold),
        )
        server = make_triad_http_server(router, host=args.host, port=args.port, api_key=api_key)
        print(f"SmartTriadRouter listening on http://{args.host}:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_smart_triad_router",
        "description": (
            "Intelligent Triad Cascade Router (JIT -> Architect speculative escalation & failover) "
            "with intent classification, circuit breakers, DeepConf gating, and deterministic verifiers."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["classify", "verify_outputs", "cascade_simulate"],
                    "default": "cascade_simulate",
                },
                "params": {"type": "object"},
            },
        },
    },
}


def get_openai_tool_schema() -> dict[str, Any]:
    return json.loads(json.dumps(OPENAI_TOOL_SCHEMA))


_EXOCORE_DISPATCH_UNSET = object()


def _exocore_parse_dispatch_args(
    action: Any,
    params: Any,
    default_action: str,
) -> tuple[str, dict[str, Any]]:
    import json as _json
    from collections.abc import Mapping as _Mapping

    if action is _EXOCORE_DISPATCH_UNSET and params is _EXOCORE_DISPATCH_UNSET:
        return default_action, {}

    if action is None or action is _EXOCORE_DISPATCH_UNSET:
        raise ValueError("Missing or invalid 'action' (got None).")

    if isinstance(action, _Mapping):
        raw = dict(action)
        if "action" in raw:
            raw_act = raw["action"]
        elif "mode" in raw:
            raw_act = raw["mode"]
        else:
            raise ValueError("Missing required 'action' or 'mode' field in payload.")
        if type(raw_act) is not str or not raw_act.strip():
            raise ValueError(f"Invalid 'action'/'mode': {raw_act!r}")
        act = raw_act.strip()
        if "params" in raw:
            nested = raw["params"]
            if nested is None:
                raise ValueError("'params' must be a JSON object, not None.")
            if isinstance(nested, str):
                nested = _json.loads(nested) if nested.strip() else {}
            if not isinstance(nested, _Mapping):
                raise ValueError("'params' must be a JSON object.")
            p_dict = dict(nested)
        else:
            p_dict = {k: v for k, v in raw.items() if k not in ("action", "mode", "params")}
        if params not in (_EXOCORE_DISPATCH_UNSET, None):
            if not isinstance(params, _Mapping):
                raise ValueError(f"Unsupported params type: {type(params).__name__}")
            p_dict.update(dict(params))
        return act, p_dict

    if isinstance(action, str):
        s = action.strip()
        if not s:
            raise ValueError("Action must be a non-empty string.")
        if s.startswith("{") and params in (_EXOCORE_DISPATCH_UNSET, None):
            parsed = _json.loads(s)
            if not isinstance(parsed, _Mapping):
                raise ValueError("JSON payload must decode to an object.")
            return _exocore_parse_dispatch_args(parsed, _EXOCORE_DISPATCH_UNSET, default_action)
        act = s
        if params in (_EXOCORE_DISPATCH_UNSET, None):
            p_dict = {}
        elif isinstance(params, str):
            parsed_p = _json.loads(params) if params.strip() else {}
            if not isinstance(parsed_p, _Mapping):
                raise ValueError("JSON params must decode to an object.")
            p_dict = dict(parsed_p)
        elif isinstance(params, _Mapping):
            p_dict = dict(params)
        else:
            raise ValueError(f"Unsupported params type: {type(params).__name__}")
        return act, p_dict

    raise ValueError(f"Unsupported action type: {type(action).__name__}")


def dispatch(action: Any = _EXOCORE_DISPATCH_UNSET, params: Any = _EXOCORE_DISPATCH_UNSET) -> dict[str, Any]:
    """Unified ExoCore deterministic dispatcher for Smart Triad Cascade Router."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'cascade_simulate')
        if act == "classify":
            prompt = str(p.get("prompt", "Prove that the square root of 2 is irrational."))
            req: dict[str, Any] = {"messages": [{"role": "user", "content": prompt}]}
            if p.get("has_tools"):
                req["tools"] = [{"type": "function", "function": {"name": "calc"}}]
            cls = classify_request(req)
            out: dict[str, Any] = {"ok": True, "engine": "smart_triad_router", "action": act, "classification": cls.to_dict()}
        elif act == "verify_outputs":
            py_v = verify_python_syntax(str(p.get("code", "```python\ndef add(a, b): return a + b\n```")))
            js_v = verify_json_output(str(p.get("json_text", '{"status": "ok", "value": 42}')), required_keys=("status",))
            ma_v = verify_math_answer(str(p.get("math_text", r"Therefore \boxed{42}.")), expected=42.0)
            out = {
                "ok": bool(py_v.passed and js_v.passed and ma_v.passed),
                "engine": "smart_triad_router",
                "action": act,
                "python_syntax": py_v.to_dict(),
                "json_output": js_v.to_dict(),
                "math_answer": ma_v.to_dict(),
            }
        elif act == "cascade_simulate":
            def _mock_transport(ep: SocketEndpoint, body: dict[str, Any], hdrs: dict[str, str], timeout_s: float) -> SocketResponse:
                content = r"Step 1: 6 * 7 = 42. Final: \boxed{42}" if ep.name == "jit_agent" else r"Verified: \boxed{42}"
                return SocketResponse(
                    socket_name=ep.name,
                    status_code=200,
                    body={
                        "id": f"sim-{ep.name}",
                        "model": ep.model,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                        "deepconf": {"g_min": 0.92},
                    },
                    latency_sec=0.0045 if ep.name == "jit_agent" else 0.018,
                    headers={},
                )

            router = SmartTriadRouter(
                jit_agent=SocketEndpoint(name="jit_agent", base_url="http://127.0.0.1:18994", model="fast-jit"),
                architect=SocketEndpoint(name="architect", base_url="http://127.0.0.1:18791", model="frontier-moe", supports_vision=True),
                transport=_mock_transport,
            )
            r_fast = router.route({"messages": [{"role": "user", "content": "What is 6 * 7?"}]})
            r_deep = router.route({"messages": [{"role": "user", "content": "Write a formal Lean 4 proof of the fundamental theorem of arithmetic."}]})
            receipt = router.metrics.snapshot()
            out = {
                "ok": True,
                "engine": "smart_triad_router",
                "action": act,
                "fast_route_target": r_fast.final_socket,
                "deep_route_target": r_deep.final_socket,
                "metrics_receipt": receipt,
            }
        else:
            out = {"ok": False, "engine": "smart_triad_router", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "smart_triad_router", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err
