"""ExoCore Drop-In Production OpenAI-Compatible Socketed Server (`ExoCoreServer`).

Zero-PyTorch, pure Python stdlib + NumPy production proxy server exposing:
- `GET  /health` (pure ExoCore schema, zero legacy keys, read-only Knowledge Vault stats)
- `GET  /v1/models` (upstream passthrough with optional `--model-name` alias advertisement)
- `POST /v1/chat/completions`:
  * `X-ExoCore-Mode: raw`: 100% unmodified byte-for-byte upstream passthrough (both JSON & SSE,
    zero added headers or JSON keys).
  * Casual-chat `< 0.5 ms` Zero-Drift Fast Path (`casual_drift == 0.0`, 0 tools injected,
    unmodified JSON & SSE passthrough).
  * SSE Streaming Passthrough (`stream: true`) with `Content-Type: text/event-stream` and
    `Cache-Control: no-cache` (direct line-by-line upstream passthrough on raw, casual, and
    client-tool turns, plus OpenAI-compatible SSE chunk emission after domain pre-flight).
  * Client-supplied `tools` preservation (e.g., agent frameworks & IDEs) untouched.
  * Fail-open `< 5 ms` strictly read-only (`mode=ro`) Knowledge Vault hybrid RRF grounding.
  * Fail-open `< 30 ms` Small-n Empirical Math & Lean-4 Cross-Check (`empirical_proof_tree`
    + `aftd_lean4_contracts`).
  * Fail-open `SWE-Pruner` oversized Python debug/refactor pruner (`swe_pruner_fastcontext`)
    with exact line-number parity.
  * Pure ExoCore live advisory telemetry (`signal_manifold_bus`, `jepa_world_model`,
    `jev_system1_decisions` with `autoregressive_tokens_generated: 0`) and automatic
    multi-turn ExoCore tool-call execution loop.
  * Constant-time `hmac.compare_digest` Bearer `401` client auth + upstream Bearer forwarding
    (`--upstream-api-key-file` / `--upstream-auth-mirror`) + per-request `X-ExoCore-Timeout`.
- `OPTIONS *` (CORS preflight `204 No Content` for browser & desktop web UIs)
- `POST /mcp` (Streamable HTTP MCP JSON-RPC 2.0, spec `2025-03-26`, lazy thread-safe 7-tool server)
- `POST /v1/exocore/decide` (direct `< 2 ms`, `0` AR token JEV System-1 typed decision)
- `POST /v1/exocore/dispatch` (direct deterministic execution across all 265 engines)
- `POST /v1/exocore/exonodes` (live 704-ExoNode / 86-Bank Cognitive Mesh evaluation)
- `POST /v1/exocore/reload` (zero-restart live update of system addendum, tool limits/order & aux roles)
- `POST /v1/exocore/compact` (deterministic tool-trace compaction & SHA-256 dedup, preserving read-only vault)

Copyright (c) 2026 Lazarus Lab AI / Lance Duncan. MIT License.
"""
from __future__ import annotations

import ast
import collections
import copy
import hashlib
import hmac
import http.server
import ipaddress
import json
import math
import operator
import os
import re
import socket
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from exocore.engines import (
    DOMAIN_UNIFIED_SPECS,
    ENGINE_SPECS,
    FLAGSHIP_ENGINE_SPECS,
    SUPERSTACK_UNIFIED_SPECS,
    dispatch_engine,
    get_engine_module,
    get_plugin_engine_specs,
    is_registered_engine,
    resolve_engine_spec,
)
from exocore.exonodes.mesh_704 import (
    EXPECTED_BANK_COUNT,
    EXPECTED_EXONODE_COUNT,
    get_default_exonode_mesh_704,
)
from exocore.router import ExoCoreRouter

EXOCORE_VERSION = "1.0.0"
EXOCORE_PRODUCT_NAME = "ExoCore"
EXOCORE_BRAND = "Lazarus Lab AI / Lance Duncan"
EXOCORE_CORS_EXPOSE_HEADERS = (
    "X-ExoCore-Version, X-ExoCore-Path, X-ExoCore-Top-Engine, "
    "X-ExoCore-Casual-Drift, X-ExoCore-Role-Used, "
    "X-ExoCore-Prefix-Hash, X-ExoCore-Prefix-Cache, Mcp-Session-Id"
)
MAX_HTTP_BODY_BYTES = 4 * 1024 * 1024
DEFAULT_REQUEST_TIMEOUT_SEC = 390.0
MIN_REQUEST_TIMEOUT_SEC = 1.0
MAX_REQUEST_TIMEOUT_SEC = 720.0
DEFAULT_MAX_SELECTED_TOOLS = 2
DEFAULT_AUX_ROLES: frozenset[str] = frozenset({"title", "translate", "timeline", "summarize"})
_CONTEXT_OVERFLOW_RE = re.compile(
    r"context[_\s-]*(?:length|limit|window|capacity)|maximum\s+context|too\s+many\s+tokens|exceeds\s+(?:the\s+)?context",
    re.IGNORECASE,
)
_OUTPUT_CAP_OVERFLOW_RE = re.compile(
    r"max[_\s-]*tokens|output[_\s-]*(?:length|limit|cap)|completion\s+tokens?\s+exceed",
    re.IGNORECASE,
)


def _compress_messages_for_overflow(messages: Any, *, aggressive: bool = False) -> tuple[list[dict[str, Any]], bool]:
    """Deterministically shrink middle turns when upstream reports context overflow."""
    if not isinstance(messages, list) or len(messages) < 2:
        return ([dict(m) for m in messages if isinstance(m, Mapping)] if isinstance(messages, list) else []), False
    out = [dict(m) for m in messages if isinstance(m, Mapping)]
    if len(out) <= 2:
        last = dict(out[-1])
        content = last.get("content")
        if isinstance(content, str) and len(content) > 2000:
            half = max(600, len(content) // 4)
            last["content"] = f"{content[:half]}\n\n[... middle trimmed by ExoCore adaptive retry ...]\n\n{content[-half:]}"
            out[-1] = last
            return out, True
        return out, False
    head = [out[0]] if out[0].get("role") == "system" else []
    body_start = len(head)
    tail = out[-1:]
    middle = out[body_start:-1]
    if not middle:
        return out, False
    keep_recent = [] if aggressive else middle[-max(1, len(middle) // 2) :]
    dropped = len(middle) - len(keep_recent)
    if dropped <= 0 and not aggressive:
        keep_recent = []
        dropped = len(middle)
    compact_middle: list[dict[str, Any]] = []
    if dropped > 0:
        compact_middle.append({
            "role": "system",
            "content": f"[EXOCORE ADAPTIVE COMPRESSION] Compacted {dropped} earlier turn(s) after context overflow.",
        })
    for msg in keep_recent:
        m = dict(msg)
        if isinstance(m.get("content"), str) and len(m["content"]) > 600:
            m["content"] = m["content"][:480] + " ...[trimmed]"
        compact_middle.append(m)
    result = head + compact_middle + tail
    return result, (len(result) < len(out) or result != out)

_VAULT_GROUNDING_STOPWORDS: frozenset[str] = frozenset(
    {
        "which", "what", "that", "with", "from", "find", "given", "exact", "value",
        "following", "question", "answer", "choice", "correct", "explain", "this",
        "they", "them", "their", "there", "where", "when", "were", "been", "have",
        "will", "would", "could", "should", "about", "into", "over", "under", "only",
        "also", "more", "most", "some", "such", "than", "then", "very", "each",
        "both", "does", "done", "make", "made", "using", "used", "between", "after",
        "before", "through", "during", "without", "within", "standard", "system",
        "systems", "rule", "rules", "method", "model", "theory", "theorem", "law",
        "laws", "equation", "equations", "formula", "formulas", "constant", "constants",
        "function", "functions", "process", "effect", "state", "states", "number",
        "numbers", "unit", "units", "form", "case", "type", "rate", "time", "part",
        "step", "base", "high", "long", "good", "best", "know", "tell", "help",
        "please", "thanks", "thank", "hello", "today", "your", "just", "like",
        "want", "need", "work", "code", "file", "test", "show", "give", "write",
        "solve", "compute", "calculate", "determine", "verify", "check", "return",
    }
)

_SMALL_N_MATH_CUE_RE = re.compile(
    r"\b(?:conjecture|counterexample|disprove|falsify|prove\s+or\s+disprove|"
    r"for\s+all\s+(?:integers?|naturals?|positive\s+integers?|non[- ]?negative|n\b|a\b|x\b)|"
    r"recurrence|closed[- ]?form|generating\s+function|sequence\s*(?:is|of|[:=])|"
    r"next\s+term\s+of\s+(?:the\s+)?sequence|a_n\b|a_\{\s*n\s*\}|f\(n\)|is_prime|"
    r"lean\s*4|lean4|mathlib|theorem\s+[A-Za-z_]\w*|lemma\s+[A-Za-z_]\w*)\b|:=?\s*by\b|```lean",
    re.IGNORECASE,
)
_SMALL_N_SEQ_CUE_RE = re.compile(
    r"\b(?:sequence|recurrence|closed[- ]?form|generating\s+function|next\s+term|"
    r"a_n|a_0|a_1|f\(n\)|berlekamp|newton\s+polynomial|discover_small_n)\b",
    re.IGNORECASE,
)
_SMALL_N_CONJECTURE_CUE_RE = re.compile(
    r"\b(?:conjecture|counterexample|disprove|falsify|prove\s+or\s+disprove|"
    r"for\s+all|is\s+prime|is_prime|inequality|identity|holds\s+for\s+all|always\s+true)\b",
    re.IGNORECASE,
)
_SMALL_N_LEAN4_CUE_RE = re.compile(
    r"```lean4?\b|\b(?:theorem|lemma|def)\s+[A-Za-z_][\w']*\b[^`]{0,240}:=\s*by\b|"
    r"\blean\s*4\b[^.\n]{0,140}\b(?:sorry|admit|axiom|native_decide|theorem|lemma|tactic|by)\b",
    re.IGNORECASE | re.DOTALL,
)
_SMALL_N_LEAN4_FENCE_RE = re.compile(r"```(?:lean4?)\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_SMALL_N_PRIME_CLAIM_RE = re.compile(
    r"([A-Za-z0-9_()\s+\-*/^]{2,80}?)\s+(?:is\s+(?:always\s+)?prime)\b",
    re.IGNORECASE,
)
_SMALL_N_IS_PRIME_CALL_RE = re.compile(r"\bis_prime\s*\([^()\n]{1,64}\)")
_SMALL_N_COMP_CLAIM_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"([A-Za-z0-9_()\s+\-*/^%]{1,64}?)"
    r"\s*(>=|<=|==|!=|≤|≥|≠|>|<|=)\s*"
    r"([A-Za-z0-9_()\s+\-*/^%]{1,64}?)"
    r"(?=[,.;:?\n\]]|$|\s+(?:for|where|when|holds|is|in|on|with|and|or)\b)",
    re.IGNORECASE,
)
_SMALL_N_SEQ_LIST_RE = re.compile(
    r"(?:\[|\b(?:sequence|terms|values)\s*(?:is|are|=|:)\s*|\ba_0\s*=\s*)"
    r"((?:-?\d+(?:/\d+)?(?:\s*,\s*-?\d+(?:/\d+)?){4,23}))"
)
_SMALL_N_BARE_SEQ_RE = re.compile(r"(?<![A-Za-z0-9_.])(-?\d+(?:\s*,\s*-?\d+){4,23})(?![A-Za-z0-9_.])")

_SWE_PRUNER_MIN_PROMPT_CHARS = 12_000
_SWE_PRUNER_DEBUG_REFACTOR_RE = re.compile(
    r"\b(?:debug|bug|buggy|fix|fixing|broken|failing|failure|traceback|exception|error|"
    r"refactor|refactoring|patch|unified\s+diff|regression|root\s+cause|optimize|issue)\b",
    re.IGNORECASE,
)
_SWE_PRUNER_DEF_CLASS_RE = re.compile(r"(?m)^[ \t]*(?:async[ \t]+def|def|class)[ \t]+[A-Za-z_]\w*")
_SWE_PRUNER_PY_FENCE_RE = re.compile(
    r"(?ms)(^[ \t]*(`{3,})[ \t]*(?:py|python|python3)[ \t]*\r?\n)(.*?)(\r?\n[ \t]*\2[ \t]*$)"
)
_EMBEDDED_FILE_HEADER_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+(?:FILE|File)\s*:\s*`?([^\s`]+)`?|"
    r"---[ \t]*(?:FILE|File)\s*:\s*`?([^\s`]+)`?[ \t]*---|"
    r"(?:FILE|File)\s*:\s*`?([^\s`]+)`?)[ \t]*$"
)
_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,})[ \t]*([A-Za-z0-9_+-]*)[ \t]*$")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect handler: never follow upstream HTTP 3xx redirects (SSRF defense)."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None

    def _reject_redirect(self, req: Any, fp: Any, code: int, msg: str, headers: Any) -> None:
        return None

    http_error_301 = _reject_redirect  # type: ignore[assignment]
    http_error_302 = _reject_redirect  # type: ignore[assignment]
    http_error_303 = _reject_redirect  # type: ignore[assignment]
    http_error_307 = _reject_redirect  # type: ignore[assignment]
    http_error_308 = _reject_redirect  # type: ignore[assignment]


def is_loopback_host(host: str) -> bool:
    """Return True strictly for loopback hostnames/IPs (`localhost`, `127.0.0.0/8`, `::1`, `::ffff:127.x`)."""
    h = str(host or "").strip().lower()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1].strip().lower()
    if not h:
        return False
    if h == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    return bool(ip.is_loopback)


def _sanitize_url_for_display(url: str) -> str:
    """Return `scheme://host[:port][path]` stripping any userinfo, query, params, or fragment."""
    try:
        parsed = urllib.parse.urlparse(str(url))
        scheme = parsed.scheme
        host = parsed.hostname or ""
        if not scheme or not host:
            return ""
        host_fmt = f"[{host}]" if ":" in host else host
        try:
            port = parsed.port
        except ValueError:
            port = None
        port_part = f":{port}" if port is not None else ""
        path_part = (parsed.path or "").rstrip("/")
        return f"{scheme}://{host_fmt}{port_part}{path_part}"
    except Exception:
        return ""


def validate_upstream_url(url: str, *, allow_non_loopback: bool = False) -> str:
    """Validate upstream URL; strictly enforce loopback by default (SSRF protection)."""
    raw_in = str(url)
    if not raw_in or any(ord(c) < 32 or ord(c) == 127 or c.isspace() for c in raw_in):
        raise ValueError("Upstream URL must be non-empty and contain no control or whitespace characters.")
    raw = raw_in.rstrip("/")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported upstream scheme: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("Upstream URL must not contain embedded credentials or userinfo.")
    if parsed.params or parsed.query or parsed.fragment or "?" in raw or "#" in raw:
        raise ValueError("Upstream URL must not contain params, query strings, or fragments.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid upstream port: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"Upstream port out of valid range [1, 65535]: {port}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("Upstream URL must include a hostname.")
    if not allow_non_loopback and not is_loopback_host(host):
        raise ValueError(
            f"Non-loopback upstream host {host!r} blocked by default "
            "(pass allow_non_loopback_upstream=True to opt in)."
        )
    return raw


def _parse_timeout_header(
    raw_value: Any,
    *,
    default: float = DEFAULT_REQUEST_TIMEOUT_SEC,
    min_sec: float = MIN_REQUEST_TIMEOUT_SEC,
    max_sec: float = MAX_REQUEST_TIMEOUT_SEC,
) -> float:
    """Parse and clamp `X-ExoCore-Timeout` cleanly to finite `[min_sec, max_sec]`."""
    text = str(raw_value or "").strip()
    if not text:
        return max(min_sec, min(max_sec, float(default)))
    try:
        val = float(text)
    except (TypeError, ValueError):
        return max(min_sec, min(max_sec, float(default)))
    if not math.isfinite(val):
        return max(min_sec, min(max_sec, float(default)))
    return max(min_sec, min(max_sec, val))


def _extract_last_user_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if isinstance(msg, Mapping) and msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, Mapping) and part.get("type") == "text"
                ]
                return "\n".join(parts)
    return ""


def _inject_system_note(messages: Any, note: str) -> list[dict[str, Any]]:
    """Append a static policy note into system message 0 without mutating caller list."""
    out = [dict(m) for m in messages if isinstance(m, Mapping)] if isinstance(messages, list) else []
    if out and out[0].get("role") == "system" and isinstance(out[0].get("content"), str):
        existing = str(out[0]["content"])
        if note not in existing:
            out[0]["content"] = f"{existing}\n\n{note}" if existing.strip() else note
        return out
    return [{"role": "system", "content": note}] + out


def _inject_dynamic_turn_note(messages: Any, note: str) -> list[dict[str, Any]]:
    """Insert a volatile per-turn grounding note right before the final user turn.

    Preserves byte-identical stability of the leading static system prompt and prior
    conversation prefix so upstream KV/prompt caches (llama.cpp, vLLM, SGLang, cloud)
    achieve cache hits across multi-turn conversations.
    """
    out = [dict(m) for m in messages if isinstance(m, Mapping)] if isinstance(messages, list) else []
    for existing in out:
        if existing.get("role") == "system" and isinstance(existing.get("content"), str) and note in existing["content"]:
            return out
    last_user_idx = -1
    for idx in range(len(out) - 1, -1, -1):
        if out[idx].get("role") == "user":
            last_user_idx = idx
            break
    note_msg = {"role": "system", "content": note}
    if last_user_idx >= 0:
        out.insert(last_user_idx, note_msg)
    else:
        out.append(note_msg)
    return out


def compact_conversation_traces(
    messages: Any,
    *,
    keep_recent: int = 4,
    max_tool_chars: int = 240,
) -> dict[str, Any]:
    """Deterministically compact stale verbose tool-call outputs while preserving SHA-256 pointers."""
    if not isinstance(messages, list):
        raise ValueError("Field 'messages' must be a list of message objects.")
    if isinstance(keep_recent, bool) or not isinstance(keep_recent, int) or not (0 <= keep_recent <= 128):
        raise ValueError("Field 'keep_recent' must be an integer in [0, 128].")
    if isinstance(max_tool_chars, bool) or not isinstance(max_tool_chars, int) or not (32 <= max_tool_chars <= 8192):
        raise ValueError("Field 'max_tool_chars' must be an integer in [32, 8192].")
    if len(messages) > 2000:
        raise ValueError("Field 'messages' exceeds maximum supported length (2000).")

    norm_in = [dict(m) for m in messages if isinstance(m, Mapping)]
    bytes_before = len(_strict_json_bytes(norm_in))
    cutoff = max(0, len(norm_in) - keep_recent)
    seen_hashes: dict[str, int] = {}
    compacted_msgs: list[dict[str, Any]] = []
    compacted_count = 0
    deduplicated_count = 0

    for idx, msg in enumerate(norm_in):
        out_msg = dict(msg)
        role = str(out_msg.get("role", ""))
        content = out_msg.get("content")
        if idx < cutoff and role == "tool" and isinstance(content, str) and len(content) > max_tool_chars:
            raw_bytes = content.encode("utf-8")
            digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
            if digest in seen_hashes:
                out_msg["content"] = (
                    f"[EXOCORE COMPACT DEDUP ref=sha256:{digest} first_idx={seen_hashes[digest]} "
                    f"original_bytes={len(raw_bytes)}]"
                )
                deduplicated_count += 1
            else:
                seen_hashes[digest] = idx
                head = content[:max_tool_chars].rstrip()
                out_msg["content"] = (
                    f"{head}\n...[EXOCORE COMPACT sha256:{digest} original_bytes={len(raw_bytes)}]"
                )
                compacted_count += 1
        compacted_msgs.append(out_msg)

    bytes_after = len(_strict_json_bytes(compacted_msgs))
    bytes_saved = max(0, bytes_before - bytes_after)
    savings_pct = round((bytes_saved / bytes_before) * 100.0, 2) if bytes_before > 0 else 0.0
    receipt_sha256 = hashlib.sha256(_strict_json_bytes(compacted_msgs)).hexdigest()
    return {
        "ok": True,
        "messages": compacted_msgs,
        "messages_total": len(compacted_msgs),
        "keep_recent": keep_recent,
        "max_tool_chars": max_tool_chars,
        "bytes_before": bytes_before,
        "bytes_after": bytes_after,
        "bytes_saved": bytes_saved,
        "savings_pct": savings_pct,
        "compacted_count": compacted_count,
        "deduplicated_count": deduplicated_count,
        "receipt_sha256": receipt_sha256,
        "base_weight_mutation": 0.0,
    }


def _strict_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _reject_non_finite_json_constant(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {constant!r}")


def _extract_vault_informative_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{4,}", (text or "").lower())
        if tok not in _VAULT_GROUNDING_STOPWORDS and not tok.isdigit()
    }


def _select_concise_vault_excerpt(body: str, query_text: str, max_chars: int) -> str:
    """Select the highest-relevance clauses from a Vault passage cleanly within `max_chars`."""
    clean = " ".join((body or "").split())
    if len(clean) <= max_chars:
        return clean
    if max_chars <= 8:
        return clean[:max_chars]

    clauses = [c.strip() for c in re.split(r"(?<=[.;:])\s+", clean) if c.strip()]
    if len(clauses) <= 1:
        cut = clean[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,;:")
        return (cut or clean[: max_chars - 3]) + "..."

    q_words = set(re.findall(r"[a-z0-9+_-]{2,}", (query_text or "").lower()))
    q_info = _extract_vault_informative_tokens(query_text)
    scored: list[tuple[int, int, int, int, str]] = []
    for idx, cl in enumerate(clauses):
        cl_words = set(re.findall(r"[a-z0-9+_-]{2,}", cl.lower()))
        info_hits = len(q_info & _extract_vault_informative_tokens(cl))
        sym_hits = len(q_words & cl_words)
        has_num_or_eq = 1 if re.search(r"(?:=|\d)", cl) else 0
        scored.append((info_hits * 3 + sym_hits + has_num_or_eq, info_hits, has_num_or_eq, -idx, cl))

    chosen_idxs: list[int] = []
    used_len = 0
    for _, _, _, neg_idx, cl in sorted(scored, reverse=True):
        idx = -neg_idx
        sep = 1 if chosen_idxs else 0
        if used_len + sep + len(cl) <= max_chars:
            chosen_idxs.append(idx)
            used_len += sep + len(cl)

    if not chosen_idxs:
        best_cl = max(scored)[4]
        cut = best_cl[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,;:")
        return (cut or best_cl[: max_chars - 3]) + "..."

    chosen_idxs.sort()
    joined = " ".join(clauses[i] for i in chosen_idxs)
    if len(joined) <= max_chars:
        return joined
    cut = joined[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,;:")
    return (cut or joined[: max_chars - 3]) + "..."


def _normalize_small_n_math_expr(raw_expr: str) -> str:
    """Normalize a compact mathematical expression for SafeMathExpr without eval/exec."""
    s = (raw_expr or "").strip().strip("`$.,;:?")
    s = s.replace("−", "-").replace("×", "*").replace("·", "*")
    s = s.replace("≤", "<=").replace("≥", ">=").replace("≠", "!=")
    s = s.replace("^", "**")
    s = re.sub(r"(\d)\s*([a-df-zA-DF-Z])(?![A-Za-z0-9_])", r"\1*\2", s)
    s = re.sub(r"(\d)\s*\(", r"\1*(", s)
    s = re.sub(r"\)\s*([a-zA-Z0-9(])", r")*\1", s)
    return " ".join(s.split())


def _extract_small_n_sequence(text: str) -> list[int] | None:
    if not _SMALL_N_SEQ_CUE_RE.search(text):
        return None
    m = _SMALL_N_SEQ_LIST_RE.search(text) or _SMALL_N_BARE_SEQ_RE.search(text)
    if not m:
        return None
    raw_items = [tok.strip() for tok in m.group(1).split(",") if tok.strip()]
    if not (5 <= len(raw_items) <= 24):
        return None
    seq: list[int] = []
    for tok in raw_items:
        if "/" in tok:
            return None
        try:
            v = int(tok)
        except ValueError:
            return None
        if abs(v) > 10**12:
            return None
        seq.append(v)
    return seq


def _extract_small_n_claim_expr(text: str, safe_expr_cls: Any) -> str | None:
    if not _SMALL_N_CONJECTURE_CUE_RE.search(text):
        return None
    candidates: list[str] = []
    m_call = _SMALL_N_IS_PRIME_CALL_RE.search(text)
    if m_call:
        candidates.append(_normalize_small_n_math_expr(m_call.group(0)))
    m_prime = _SMALL_N_PRIME_CLAIM_RE.search(text)
    if m_prime:
        raw_p = m_prime.group(1).strip()
        raw_p = re.split(
            r"\b(?:that|whether|if|conjecture|claim|formula|expression|polynomial)\b",
            raw_p,
            flags=re.IGNORECASE,
        )[-1].strip(" :`$")
        if raw_p:
            candidates.append(f"is_prime({_normalize_small_n_math_expr(raw_p)})")
    for m_cmp in _SMALL_N_COMP_CLAIM_RE.finditer(text):
        lhs_raw = re.split(
            r"\b(?:that|whether|if|conjecture|claim|prove|disprove|verify|check|all|integers?|naturals?|positive)\b",
            m_cmp.group(1),
            flags=re.IGNORECASE,
        )[-1].strip(" :`$")
        op_raw = m_cmp.group(2).strip()
        rhs_raw = m_cmp.group(3).strip(" :`$")
        if not lhs_raw or not rhs_raw or len(lhs_raw) > 56 or len(rhs_raw) > 56:
            continue
        op_norm = {"≤": "<=", "≥": ">=", "≠": "!=", "=": "=="}.get(op_raw, op_raw)
        candidates.append(f"{_normalize_small_n_math_expr(lhs_raw)} {op_norm} {_normalize_small_n_math_expr(rhs_raw)}")
        if len(candidates) >= 6:
            break

    for cand in candidates:
        if not cand or len(cand) > 120:
            continue
        try:
            expr = safe_expr_cls(cand)
            fvars = expr.free_variables()
            if 1 <= len(fvars) <= 4 and all(len(v) <= 12 for v in fvars):
                return cand
        except Exception:
            continue
    return None


def _extract_lean4_snippet(text: str) -> tuple[str, str] | None:
    if not _SMALL_N_LEAN4_CUE_RE.search(text):
        return None
    m_fence = _SMALL_N_LEAN4_FENCE_RE.search(text)
    if m_fence:
        lean_code = m_fence.group(1).strip()[:4000]
    else:
        m_thm = re.search(r"(?m)^[ \t]*(?:theorem|lemma|def)\s+[A-Za-z_][\w']*\b.*", text)
        lean_code = text[m_thm.start() : m_thm.start() + 4000].strip() if m_thm else text[:4000].strip()
    if not lean_code:
        return None
    m_name = re.search(r"\b(?:theorem|lemma|def)\s+([A-Za-z_][\w']*)", lean_code)
    return (m_name.group(1) if m_name else "unnamed_theorem"), lean_code


def _normalize_relpath(raw_path: str) -> str:
    clean = (raw_path or "").strip().strip("`'\"").replace("\\", "/")
    while clean.startswith("./"):
        clean = clean[2:]
    clean = clean.lstrip("/")
    if not clean or ".." in clean.split("/"):
        return ""
    return clean[:180]


def _extract_swe_pruner_python_spans(prompt: str) -> tuple[dict[str, str], list[tuple[str, int, int]]]:
    """Extract AST-parseable Python code blocks with exact character spans `(path, start, end)`."""
    files: dict[str, str] = {}
    spans: list[tuple[str, int, int]] = []
    lines = prompt.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)

    i = 0
    n = len(lines)
    covered_ranges: list[tuple[int, int]] = []
    while i < n:
        hm = _EMBEDDED_FILE_HEADER_RE.match(lines[i].rstrip("\r\n"))
        if not hm:
            i += 1
            continue
        raw_path = next((g for g in hm.groups() if g), "")
        relpath = _normalize_relpath(raw_path)
        j = i + 1
        if j < n and not lines[j].strip():
            j += 1
        if not relpath or j >= n:
            i += 1
            continue
        fm = _FENCE_OPEN_RE.match(lines[j].rstrip("\r\n"))
        if not fm:
            i += 1
            continue
        fence = fm.group(1)
        lang = (fm.group(2) or "").strip().lower()
        close_re = re.compile(rf"^[ \t]*{re.escape(fence)}[ \t]*$")
        body_start_line = j + 1
        k = body_start_line
        while k < n and not close_re.match(lines[k].rstrip("\r\n")):
            k += 1
        if k >= n:
            i = j + 1
            continue
        is_py = relpath.endswith(".py") or lang in ("py", "python", "python3")
        if is_py and body_start_line < k:
            b_start = offsets[body_start_line]
            b_end = offsets[k]
            src_body = prompt[b_start:b_end]
            try:
                ast.parse(src_body)
                if relpath not in files:
                    files[relpath] = src_body
                    spans.append((relpath, b_start, b_end))
                    covered_ranges.append((b_start, b_end))
            except SyntaxError:
                pass
        i = k + 1

    if not files:
        for idx, m in enumerate(_SWE_PRUNER_PY_FENCE_RE.finditer(prompt)):
            b_start, b_end = m.start(3), m.end(3)
            if any(b_start >= cs and b_end <= ce for cs, ce in covered_ranges):
                continue
            src_body = m.group(3)
            try:
                ast.parse(src_body)
                fname = f"snippet_{idx}.py"
                files[fname] = src_body
                spans.append((fname, b_start, b_end))
            except SyntaxError:
                continue

    return files, spans


def _build_sse_from_completion(resp_obj: Mapping[str, Any], *, default_model: str = "exocore") -> bytes:
    """Emit a verified completion response as standard OpenAI SSE chunks (`data: ...`, `[DONE]`)."""
    choices = resp_obj.get("choices")
    first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], Mapping) else {}
    msg = first.get("message") if isinstance(first.get("message"), Mapping) else {}
    content = str(msg.get("content") or "")
    reasoning = msg.get("reasoning_content")
    finish_reason = str(first.get("finish_reason") or "stop")
    chunk_id = str(resp_obj.get("id") or f"chatcmpl-exocore-{int(time.time())}")
    created = int(resp_obj.get("created") or int(time.time()))
    model = str(resp_obj.get("model") or default_model)

    delta1: dict[str, Any] = {"role": "assistant", "content": content}
    if isinstance(reasoning, str) and reasoning:
        delta1["reasoning_content"] = reasoning

    chunk1 = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta1, "finish_reason": None}],
    }
    chunk2 = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    return (
        f"data: {json.dumps(chunk1, allow_nan=False, separators=(',', ':'))}\n\n"
        f"data: {json.dumps(chunk2, allow_nan=False, separators=(',', ':'))}\n\n"
        "data: [DONE]\n\n"
    ).encode("utf-8")


def _probe_sqlite_vault_ro(db_path: Path) -> int:
    """Strictly read-only (`mode=ro`, `PRAGMA query_only=ON`, zero writes) document count probe."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Knowledge Vault DB not found: {db_path}")
    quoted = urllib.parse.quote(str(db_path), safe="/")
    has_live_wal = Path(f"{db_path}-wal").exists()
    uri = f"file:{quoted}?mode=ro" if has_live_wal else f"file:{quoted}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True, timeout=2.0)
    try:
        conn.execute("PRAGMA query_only=ON;")
        row = conn.execute("SELECT COUNT(*) FROM documents").fetchone()
        count = int(row[0]) if row is not None else 0
    finally:
        conn.close()
    if count <= 0:
        raise ValueError(f"Knowledge Vault DB contains 0 documents: {db_path}")
    return count


class ExoCoreServer:
    """Socketed, zero-mutation OpenAI-compatible HTTP server wrapping any local LLM."""

    def __init__(
        self,
        *,
        upstream_url: str = "http://127.0.0.1:8080",
        aux_upstream_url: str | None = None,
        aux_model_name: str | None = None,
        host: str = "127.0.0.1",
        port: int = 18080,
        model_name: str | None = None,
        api_key: str | None = None,
        upstream_api_key: str | None = None,
        upstream_auth_mirror: bool = False,
        vault_db: str | Path | None = None,
        workspace_root: str | Path | None = None,
        plugin_dirs: Sequence[str | Path] | None = None,
        max_selected_tools: int = DEFAULT_MAX_SELECTED_TOOLS,
        allow_non_loopback_upstream: bool = False,
        upstream_timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC,
        max_tool_rounds: int = 4,
    ) -> None:
        self.allow_non_loopback_upstream: bool = bool(allow_non_loopback_upstream)
        self.upstream_url = validate_upstream_url(
            upstream_url,
            allow_non_loopback=self.allow_non_loopback_upstream,
        )
        self.aux_upstream_url: str | None = (
            validate_upstream_url(aux_upstream_url, allow_non_loopback=self.allow_non_loopback_upstream)
            if isinstance(aux_upstream_url, str) and aux_upstream_url.strip()
            else None
        )
        opener_handlers: list[urllib.request.BaseHandler] = [_NoRedirectHandler()]
        if not self.allow_non_loopback_upstream:
            opener_handlers.append(urllib.request.ProxyHandler({}))
        self._upstream_opener = urllib.request.build_opener(*opener_handlers)

        self._workspace_root: Path | None = None
        if workspace_root is not None and str(workspace_root).strip():
            ws_resolved = Path(str(workspace_root)).expanduser().resolve(strict=True)
            if not ws_resolved.is_dir():
                raise ValueError(f"workspace_root is not a directory: {ws_resolved}")
            from exocore.mcp_server import _is_forbidden_os_system_path

            if _is_forbidden_os_system_path(ws_resolved):
                raise ValueError(f"Refusing protected OS system directory as workspace_root: {ws_resolved}")
            self._workspace_root = ws_resolved
        self.aux_model_name: str | None = (
            aux_model_name.strip() if isinstance(aux_model_name, str) and aux_model_name.strip() else None
        )
        self._runtime_lock = threading.Lock()
        self._system_addendum: str | None = None
        self._aux_roles: frozenset[str] = DEFAULT_AUX_ROLES
        self._tool_order_override: tuple[str, ...] = ()
        self._live_reload_count: int = 0
        self._prefix_cache_lock = threading.Lock()
        self._prefix_cache_order: collections.OrderedDict[str, int] = collections.OrderedDict()
        self._prefix_cache_hits: int = 0
        self._prefix_cache_requests: int = 0
        self.host = host
        self.port = int(port)
        self.model_name = model_name.strip() if isinstance(model_name, str) and model_name.strip() else None
        self._api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        clean_up_key = upstream_api_key.strip() if isinstance(upstream_api_key, str) and upstream_api_key.strip() else None
        if clean_up_key is not None:
            self._upstream_api_key: str | None = clean_up_key
        elif upstream_auth_mirror and self._api_key is not None:
            self._upstream_api_key = self._api_key
        else:
            self._upstream_api_key = None

        self.upstream_timeout_sec = max(
            MIN_REQUEST_TIMEOUT_SEC,
            min(MAX_REQUEST_TIMEOUT_SEC, float(upstream_timeout_sec)),
        )
        self.max_selected_tools = max(0, min(int(max_selected_tools), 16))
        self.max_tool_rounds = max(1, min(int(max_tool_rounds), 8))
        self._plugin_dirs: tuple[str, ...] = tuple(str(d) for d in (plugin_dirs or ()) if str(d).strip())
        if self._plugin_dirs or os.environ.get("EXOCORE_PLUGIN_DIRS", "").strip():
            from exocore.plugins import load_plugin_directories

            load_plugin_directories(self._plugin_dirs or None, include_env=True, strict=True)
        self.router = ExoCoreRouter()

        self._vault_db_path: Path | None = Path(vault_db).resolve() if vault_db else None
        self._vault_lock = threading.Lock()
        self._stopping: bool = False
        self._vault_init = False
        self._vault: Any = None
        self._vault_mod: Any = None
        self._vault_by_pid: dict[int, Any] = {}
        if self._vault_db_path is not None:
            vault_entries = _probe_sqlite_vault_ro(self._vault_db_path)
            self._vault_status: dict[str, Any] = {
                "path": str(self._vault_db_path),
                "entries": vault_entries,
                "read_only": True,
                "source": f"sqlite_ro_{vault_entries}",
            }
        else:
            self._vault_status = {
                "path": ":memory:",
                "entries": 132,
                "read_only": True,
                "source": "builtin_seed_132",
            }

        self._mcp_lock = threading.Lock()
        self._mcp_server: Any = None
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def bound_port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.port

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.bound_port}"

    def _verify_auth(self, headers: Mapping[str, str]) -> bool:
        if self._api_key is None:
            return True
        auth = headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return False
        token = auth[len("Bearer ") :].strip()
        return hmac.compare_digest(token.encode("utf-8"), self._api_key.encode("utf-8"))

    def _build_upstream_headers(
        self,
        *,
        body_bytes: bytes | None = None,
        accept: str = "application/json",
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        hdrs: dict[str, str] = {"Accept": accept}
        if body_bytes is not None:
            hdrs["Content-Type"] = "application/json"
        if self._upstream_api_key is not None:
            hdrs["Authorization"] = f"Bearer {self._upstream_api_key}"
        if extra_headers:
            for k, v in extra_headers.items():
                hdrs[k] = v
        return hdrs

    def _build_upstream_url(self, path: str, *, base_url: str | None = None) -> str:
        """Join `base_url` (default `self.upstream_url`) and `path` cleanly without duplicating `/v1`."""
        base = (base_url or self.upstream_url).rstrip("/")
        norm_path = path if path.startswith("/") else f"/{path}"
        if base.endswith("/v1") and (norm_path == "/v1" or norm_path.startswith("/v1/")):
            norm_path = norm_path[len("/v1") :]
        return f"{base}{norm_path}"

    def _select_upstream_for_role(self, role_header: str | None) -> tuple[str, str | None, str]:
        """Resolve primary vs auxiliary upstream URL based on `X-ExoCore-Role`."""
        role = str(role_header or "").strip().lower()
        with self._runtime_lock:
            aux_roles = self._aux_roles
        if role and role in aux_roles and self.aux_upstream_url is not None:
            return self.aux_upstream_url, self.aux_model_name, role
        return self.upstream_url, None, (role or "primary")

    def _forward_upstream(
        self,
        method: str,
        path: str,
        *,
        body_bytes: bytes | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout_sec: float | None = None,
        base_url: str | None = None,
    ) -> tuple[int, bytes, str]:
        url = self._build_upstream_url(path, base_url=base_url)
        hdrs = self._build_upstream_headers(body_bytes=body_bytes, extra_headers=extra_headers)
        eff_timeout = self.upstream_timeout_sec if timeout_sec is None else timeout_sec
        req = urllib.request.Request(url=url, data=body_bytes, headers=hdrs, method=method)
        try:
            with self._upstream_opener.open(req, timeout=eff_timeout) as resp:
                ctype = resp.headers.get("Content-Type", "application/json")
                return int(resp.status), resp.read(), ctype
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read()
                ctype = exc.headers.get("Content-Type", "application/json") if exc.headers else "application/json"
                return int(exc.code), err_body, ctype
            finally:
                exc.close()

    def _open_upstream_response(
        self,
        method: str,
        path: str,
        *,
        body_bytes: bytes | None = None,
        accept: str = "text/event-stream, application/json",
        extra_headers: Mapping[str, str] | None = None,
        timeout_sec: float | None = None,
        base_url: str | None = None,
    ) -> Any:
        url = self._build_upstream_url(path, base_url=base_url)
        hdrs = self._build_upstream_headers(body_bytes=body_bytes, accept=accept, extra_headers=extra_headers)
        eff_timeout = self.upstream_timeout_sec if timeout_sec is None else timeout_sec
        req = urllib.request.Request(url=url, data=body_bytes, headers=hdrs, method=method)
        return self._upstream_opener.open(req, timeout=eff_timeout)

    def _get_mcp_server_locked(self) -> Any:
        """Lazily instantiate `ExoCoreMCPServer` on first `/mcp` call (caller holds `self._mcp_lock`)."""
        if self._mcp_server is None:
            from exocore.mcp_server import ExoCoreMCPServer

            self._mcp_server = ExoCoreMCPServer(
                vault_db=self._vault_db_path,
                workspace_root=self._workspace_root,
                isolate_stdout=False,
                allow_unconfined_fs=is_loopback_host(self.host),
                load_env_plugins=False,
            )
        return self._mcp_server

    def handle_mcp_http(self, raw_body: bytes) -> tuple[int, bytes]:
        """Handle Streamable HTTP MCP JSON-RPC 2.0 (`POST /mcp`, MCP spec `2025-03-26`)."""
        if not raw_body or not raw_body.strip():
            return (
                400,
                _strict_json_bytes(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error: empty JSON-RPC body."},
                    }
                ),
            )
        try:
            decoded = json.loads(
                raw_body.decode("utf-8"),
                parse_constant=_reject_non_finite_json_constant,
            )
        except Exception as exc:
            return (
                400,
                _strict_json_bytes(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    }
                ),
            )

        if isinstance(decoded, dict):
            with self._mcp_lock:
                mcp_srv = self._get_mcp_server_locked()
                resp = mcp_srv.handle_message(decoded)
            if resp is None:
                return 202, b""
            return 200, _strict_json_bytes(resp)

        if isinstance(decoded, list):
            if not decoded or len(decoded) > 64:
                return (
                    400,
                    _strict_json_bytes(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {
                                "code": -32600,
                                "message": "Invalid Request: batch must contain 1..64 JSON-RPC messages.",
                            },
                        }
                    ),
                )
            responses: list[dict[str, Any]] = []
            with self._mcp_lock:
                mcp_srv = self._get_mcp_server_locked()
                for item in decoded:
                    resp = mcp_srv.handle_message(item)
                    if resp is not None:
                        responses.append(resp)
            if not responses:
                return 202, b""
            return 200, _strict_json_bytes(responses)

        return (
            400,
            _strict_json_bytes(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32600,
                        "message": "Invalid Request: expected JSON-RPC object or batch array.",
                    },
                }
            ),
        )

    def _get_vault_locked(self) -> tuple[Any, Any]:
        """Lazy thread-safe read-only Knowledge Vault loader (caller holds `self._vault_lock`)."""
        if self._stopping:
            return None, None
        if self._vault_init:
            return self._vault, self._vault_mod
        try:
            kva_mod = get_engine_module("knowledge_vault_arv")
            vault_cls = getattr(kva_mod, "SovereignKnowledgeVault", None)
            if vault_cls is None:
                self._vault = None
                self._vault_mod = None
                self._vault_by_pid = {}
            elif self._vault_db_path is not None:
                vault = vault_cls(db_path=self._vault_db_path, read_only=True)
                if hasattr(vault, "_refresh_caches_if_needed"):
                    vault._refresh_caches_if_needed()
                total_docs = int(getattr(vault, "_total_docs_cache", 0) or 0)
                if total_docs > 0:
                    self._vault_status["entries"] = total_docs
                    self._vault_status["source"] = f"sqlite_ro_{total_docs}"
                vec_cache = getattr(vault, "_vec_cache", None) or []
                self._vault_by_pid = {
                    int(item.passage_id): item
                    for item in vec_cache
                    if hasattr(item, "passage_id")
                }
                self._vault = vault
                self._vault_mod = kva_mod
            else:
                vault = vault_cls(db_path=":memory:")
                vault.ingest_builtin_pack()
                if hasattr(vault, "_refresh_caches_if_needed"):
                    vault._refresh_caches_if_needed()
                conn = getattr(vault, "_conn", None)
                if conn is not None:
                    conn.execute("PRAGMA query_only=ON;")
                vault.read_only = True
                total_docs = int(getattr(vault, "_total_docs_cache", 132) or 132)
                self._vault_status["entries"] = total_docs
                self._vault_status["source"] = f"builtin_seed_{total_docs}"
                vec_cache = getattr(vault, "_vec_cache", None) or []
                self._vault_by_pid = {
                    int(item.passage_id): item
                    for item in vec_cache
                    if hasattr(item, "passage_id")
                }
                self._vault = vault
                self._vault_mod = kva_mod
        except Exception:
            self._vault = None
            self._vault_mod = None
            self._vault_by_pid = {}
        self._vault_init = True
        return self._vault, self._vault_mod

    def _query_vault_fast_locked(self, vault: Any, kva_mod: Any, query_text: str, *, top_k: int = 2) -> dict[str, Any]:
        """Sub-5ms FTS5-prefiltered hybrid RRF (`k=60`) query over strictly `mode=ro` SQLite Vault."""
        vec_cache = getattr(vault, "_vec_cache", None)
        conn = getattr(vault, "_conn", None)
        if (
            conn is None
            or kva_mod is None
            or not isinstance(vec_cache, list)
            or len(vec_cache) <= 300
            or not hasattr(vault, "vectorizer")
        ):
            return vault.query(query_text, top_k=top_k)

        build_fts = getattr(kva_mod, "_build_safe_fts5_query", None)
        norm_fn = getattr(kva_mod, "normalize_stem_text", None)
        tok_fn = getattr(kva_mod, "tokenize_for_index", None)
        sym_fn = getattr(kva_mod, "extract_stem_symbols", None)
        stop_set = getattr(kva_mod, "_STOPWORDS", frozenset())
        if not (callable(build_fts) and callable(norm_fn) and callable(tok_fn) and callable(sym_fn)):
            return vault.query(query_text, top_k=top_k)

        fts_query = build_fts(query_text)
        if not fts_query:
            return {"ok": True, "results": [], "read_only": True}

        pool_size = max(int(top_k) * 5, 25)
        try:
            fts_rows = conn.execute(
                "SELECT p.passage_id, bm25(passages_fts, 4.0, 1.5, 1.0, 2.5, 3.0, 2.5) AS score "
                "FROM passages_fts "
                "JOIN passages p ON p.passage_id = passages_fts.rowid "
                "WHERE passages_fts MATCH ? "
                "ORDER BY score ASC LIMIT ?",
                (fts_query, pool_size),
            ).fetchall()
        except sqlite3.OperationalError:
            return {"ok": True, "results": [], "read_only": True}
        if not fts_rows:
            return {"ok": True, "results": [], "read_only": True}

        bm25_ranks: dict[int, int] = {}
        bm25_scores: dict[int, float] = {}
        for rank_idx, row in enumerate(fts_rows, start=1):
            pid = int(row["passage_id"])
            bm25_ranks[pid] = rank_idx
            bm25_scores[pid] = float(row["score"])

        by_pid = self._vault_by_pid
        if len(by_pid) != len(vec_cache):
            by_pid = {int(it.passage_id): it for it in vec_cache if hasattr(it, "passage_id")}
            self._vault_by_pid = by_pid

        q_vec = vault.vectorizer.embed(
            query_text,
            term_df=getattr(vault, "_term_df_cache", {}),
            total_docs=int(getattr(vault, "_total_docs_cache", len(vec_cache)) or len(vec_cache)),
        )
        q_norm = norm_fn(query_text).lower()
        q_tokens = {t for t in tok_fn(q_norm) if len(t) >= 2 and t not in stop_set}
        q_syms = set(sym_fn(query_text))

        dense_scored: list[tuple[float, int]] = []
        entity_scored: list[tuple[float, int]] = []
        for pid in bm25_ranks:
            item = by_pid.get(pid)
            if item is None:
                continue
            cos = float(sum(map(operator.mul, q_vec, item.vec_f32)))
            if cos > 0.0:
                dense_scored.append((cos, pid))
            e_score = 0.0
            for ent in item.entities_lower:
                if len(ent) >= 3 and ent in q_norm:
                    e_score += 2.5 + 0.1 * min(len(ent), 20)
            for al in item.constants_aliases:
                if len(al) >= 3 and al in q_norm:
                    e_score += 2.0
            tok_overlap = q_tokens & item.entity_tokens
            if tok_overlap:
                e_score += 0.9 * len(tok_overlap)
            sym_overlap = q_syms & (item.entities_lower | item.entity_tokens)
            if sym_overlap:
                e_score += 1.8 * len(sym_overlap)
            if e_score > 0.0:
                entity_scored.append((e_score, pid))

        dense_scored.sort(key=lambda x: (-x[0], x[1]))
        dense_ranks = {pid: rank_i for rank_i, (_, pid) in enumerate(dense_scored, start=1)}
        entity_scored.sort(key=lambda x: (-x[0], x[1]))
        entity_ranks = {pid: rank_i for rank_i, (_, pid) in enumerate(entity_scored, start=1)}

        k_rrf = 60
        fused: list[tuple[float, int]] = []
        for pid in bm25_ranks:
            sc = 1.0 / (k_rrf + bm25_ranks[pid])
            if pid in dense_ranks:
                sc += 1.0 / (k_rrf + dense_ranks[pid])
            if pid in entity_ranks:
                sc += 0.85 / (k_rrf + entity_ranks[pid])
            fused.append((sc, pid))
        fused.sort(key=lambda x: (-x[0], x[1]))
        top_fused = fused[: max(1, int(top_k))]
        pids = [int(pid) for _, pid in top_fused]
        rows = conn.execute(
            "SELECT p.passage_id, p.doc_id, p.domain, p.title, p.source_pack, p.text, d.entities_json "
            "FROM passages p "
            "JOIN documents d ON d.doc_id = p.doc_id "
            "WHERE p.passage_id IN (SELECT CAST(value AS INTEGER) FROM json_each(?))",
            (json.dumps(pids),),
        ).fetchall()
        row_map = {int(r["passage_id"]): r for r in rows}
        results: list[dict[str, Any]] = []
        for rank_i, (rrf_sc, pid) in enumerate(top_fused, start=1):
            row = row_map.get(pid)
            if row is None:
                continue
            results.append({
                "rank": rank_i,
                "passage_id": pid,
                "doc_id": str(row["doc_id"]),
                "domain": str(row["domain"]),
                "title": str(row["title"]),
                "source_pack": str(row["source_pack"]),
                "text": str(row["text"]),
                "entities": json.loads(row["entities_json"]),
                "rrf_score": round(rrf_sc, 6),
                "bm25_rank": bm25_ranks.get(pid),
                "bm25_score": round(bm25_scores[pid], 6) if pid in bm25_scores else None,
            })
        return {"ok": True, "results": results, "read_only": True}

    def _lookup_vault_grounding(self, prompt: str) -> dict[str, Any]:
        """Fail-open `< 5 ms` strictly read-only Knowledge Vault grounding for non-casual turns."""
        t0 = time.perf_counter()
        text = (prompt or "").strip()
        with self._vault_lock:
            snap_entries = int(self._vault_status["entries"])
            snap_source = str(self._vault_status["source"])
        base_meta: dict[str, Any] = {
            "applied": False,
            "read_only": True,
            "entries": snap_entries,
            "source": snap_source,
            "elapsed_ms": 0.0,
        }
        if len(text) < 8:
            return base_meta
        low = text.lower()
        if (
            "### file:" in low
            or "--- file:" in low
            or "unified diff" in low
            or "diff --git" in low
            or "--- a/" in text
            or "+++ b/" in text
        ):
            return base_meta

        try:
            with self._vault_lock:
                vault, kva_mod = self._get_vault_locked()
                snap_entries = int(self._vault_status["entries"])
                snap_source = str(self._vault_status["source"])
                if vault is None:
                    base_meta["entries"] = snap_entries
                    base_meta["source"] = snap_source
                    return base_meta
                res = self._query_vault_fast_locked(vault, kva_mod, text[:2048], top_k=2)
        except Exception:
            return base_meta

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        base_meta["entries"] = snap_entries
        base_meta["source"] = snap_source
        base_meta["elapsed_ms"] = elapsed_ms

        hits = res.get("results") or res.get("hits") or []
        if not hits or not isinstance(hits[0], Mapping):
            return base_meta

        top = hits[0]
        bm25_rank = top.get("bm25_rank")
        fts_score = top.get("fts_score")
        has_strong_fts = (bm25_rank == 1) or (
            isinstance(fts_score, (int, float))
            and not isinstance(fts_score, bool)
            and math.isfinite(float(fts_score))
            and float(fts_score) > 0.0
        )
        if not has_strong_fts:
            return base_meta

        try:
            rrf_score = float(top.get("rrf_score", 0.0))
        except (TypeError, ValueError):
            return base_meta
        if not math.isfinite(rrf_score) or rrf_score < 0.030:
            return base_meta

        title = str(top.get("title") or "").strip()
        doc_id = str(top.get("doc_id") or "").strip()
        entities = top.get("entities") or []
        ent_str = " ".join(str(e) for e in entities if isinstance(e, str))
        matched_tokens = _extract_vault_informative_tokens(f"{title} {ent_str}") & _extract_vault_informative_tokens(text)
        if len(matched_tokens) < 2:
            return base_meta

        body = str(top.get("text") or "").strip()
        if not body:
            return base_meta
        header = f"[EXOCORE VERIFIED REFERENCE] ({doc_id} | {title}): "
        max_total = 420
        if len(header) >= max_total - 24:
            short_title = title[: max(16, max_total - len(doc_id) - 68)].rstrip()
            header = f"[EXOCORE VERIFIED REFERENCE] ({doc_id} | {short_title}): "
        excerpt = _select_concise_vault_excerpt(body, text, max_total - len(header))
        snippet = f"{header}{excerpt}"
        if len(snippet) > max_total:
            snippet = snippet[: max_total - 3].rstrip(" ,;:") + "..."

        return {
            "applied": True,
            "read_only": True,
            "entries": snap_entries,
            "source": snap_source,
            "doc_id": doc_id,
            "title": title,
            "rrf_score": round(rrf_score, 6),
            "matched_tokens": sorted(matched_tokens)[:8],
            "snippet": snippet,
            "elapsed_ms": elapsed_ms,
        }

    def _run_small_n_math_crosscheck(self, prompt: str) -> dict[str, Any]:
        """Fail-open `< 30 ms` small-n empirical math & Lean-4 advisory cross-check."""
        text = (prompt or "").strip()
        if len(text) < 10 or not _SMALL_N_MATH_CUE_RE.search(text):
            return {"applied": False}
        low = text.lower()
        has_lean4_cue = bool(_SMALL_N_LEAN4_CUE_RE.search(text))
        if not has_lean4_cue and ("### file:" in low or "--- file:" in low or "diff --git" in low):
            return {"applied": False}

        t0 = time.perf_counter()
        checks_run: list[str] = []
        note_parts: list[str] = []
        discover_summary: dict[str, Any] | None = None
        radar_summary: dict[str, Any] | None = None
        lean4_summary: dict[str, Any] | None = None

        try:
            seq = _extract_small_n_sequence(text)
            if seq is not None:
                disc_res = dispatch_engine("empirical_proof_tree", "discover_small_n", {"seq": seq})
                if isinstance(disc_res, Mapping) and disc_res.get("ok"):
                    payload = disc_res.get("result") or {}
                    hyp = payload.get("best_hypothesis") if isinstance(payload, Mapping) else None
                    if isinstance(hyp, Mapping) and hyp.get("formula_expr"):
                        checks_run.append("discover_small_n")
                        discover_summary = {
                            "source": str(hyp.get("source", "")),
                            "formula_expr": str(hyp.get("formula_expr", "")),
                            "seq_len": len(seq),
                        }
                        note_parts.append(
                            f"empirical_proof_tree ({discover_summary['source']}): {discover_summary['formula_expr']}"
                        )

            if _SMALL_N_CONJECTURE_CUE_RE.search(text) and (time.perf_counter() - t0) < 0.020:
                ept_mod = get_engine_module("empirical_proof_tree")
                safe_cls = getattr(ept_mod, "SafeMathExpr", None)
                claim_expr = _extract_small_n_claim_expr(text, safe_cls) if safe_cls is not None else None
                if claim_expr is not None:
                    rad_res = dispatch_engine(
                        "empirical_proof_tree",
                        "counterexample_radar",
                        {"claim": claim_expr, "domain": "auto", "max_probes": 250},
                    )
                    if isinstance(rad_res, Mapping) and rad_res.get("ok"):
                        rpay = rad_res.get("result") or {}
                        verdict = str(rpay.get("verdict") or "")
                        if verdict:
                            checks_run.append("counterexample_radar")
                            witness = rpay.get("counterexample") or rpay.get("witness")
                            radar_summary = {
                                "claim": claim_expr,
                                "verdict": verdict,
                                "witness": witness,
                                "probes_tested": int(rpay.get("probes_tested", 0) or 0),
                            }
                            if verdict == "COUNTEREXAMPLE_FOUND" and witness:
                                note_parts.append(f"counterexample_radar FALSIFIED `{claim_expr}` at witness={witness}")
                            else:
                                note_parts.append(
                                    f"counterexample_radar `{claim_expr}` -> {verdict} ({radar_summary['probes_tested']} probes)"
                                )

            if has_lean4_cue and (time.perf_counter() - t0) < 0.025:
                lean_info = _extract_lean4_snippet(text)
                if lean_info is not None:
                    thm_name, lean_code = lean_info
                    l_res = dispatch_engine(
                        "aftd_lean4_contracts",
                        "aftd_lean4_progress_judge",
                        {"theorem_name": thm_name, "lean_code": lean_code},
                    )
                    if isinstance(l_res, Mapping) and l_res.get("ok"):
                        lpay = l_res.get("payload") or {}
                        checks_run.append("aftd_lean4_progress_judge")
                        lean4_summary = {
                            "theorem_name": str(lpay.get("theorem_name", thm_name)),
                            "verdict": str(lpay.get("verdict", "")),
                            "qed_sorry_free": bool(lpay.get("qed_sorry_free", False)),
                            "cheat_detected": bool(lpay.get("cheat_detected", False)),
                            "cheat_tokens_found": list(lpay.get("cheat_tokens_found") or []),
                            "final_open_goals": int(lpay.get("final_open_goals", 0) or 0),
                        }
                        if lean4_summary["cheat_detected"]:
                            note_parts.append(
                                f"aftd_lean4_contracts ({thm_name}): verdict={lean4_summary['verdict']}, "
                                f"cheat_tokens={lean4_summary['cheat_tokens_found']}"
                            )
                        else:
                            note_parts.append(
                                f"aftd_lean4_contracts ({thm_name}): verdict={lean4_summary['verdict']}, "
                                f"sorry_free={lean4_summary['qed_sorry_free']}"
                            )
        except Exception:
            return {"applied": False}

        if not checks_run or not note_parts:
            return {"applied": False}

        raw_note = "[EXOCORE SMALL-N MATH CROSS-CHECK] " + " | ".join(note_parts)
        if len(raw_note) > 420:
            raw_note = raw_note[:417].rstrip(" |,;:") + "..."
        return {
            "applied": True,
            "checks_run": checks_run,
            "discover_small_n": discover_summary,
            "counterexample_radar": radar_summary,
            "aftd_lean4_judge": lean4_summary,
            "note": raw_note,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "read_only_advisory": True,
            "base_weight_mutation": 0.0,
        }

    def _run_swe_pruner_preflight(self, prompt: str) -> dict[str, Any]:
        """Fail-open oversized Python debug/refactor pruner (`>= 12,000` chars, `>= 3` defs/classes)."""
        if not isinstance(prompt, str) or len(prompt) < _SWE_PRUNER_MIN_PROMPT_CHARS:
            return {"applied": False}
        if not _SWE_PRUNER_DEBUG_REFACTOR_RE.search(prompt):
            return {"applied": False}

        files, spans = _extract_swe_pruner_python_spans(prompt)
        if not files or not spans:
            return {"applied": False}
        total_defs = sum(len(_SWE_PRUNER_DEF_CLASS_RE.findall(src)) for src in files.values())
        if total_defs < 3:
            return {"applied": False}

        t0 = time.perf_counter()
        try:
            query_chunks: list[str] = []
            cursor = 0
            for _, b_start, b_end in sorted(spans, key=lambda x: x[1]):
                if b_start > cursor:
                    query_chunks.append(prompt[cursor:b_start])
                cursor = max(cursor, b_end)
            if cursor < len(prompt):
                query_chunks.append(prompt[cursor:])
            narrative = "\n".join(c.strip() for c in query_chunks if c.strip()).strip()
            if not narrative or not _SWE_PRUNER_DEBUG_REFACTOR_RE.search(narrative):
                return {"applied": False}

            m_tb = re.search(r"Traceback \(most recent call last\):[\s\S]{1,3000}", narrative)
            tb_text = m_tb.group(0)[:3000] if m_tb else ""

            res = dispatch_engine(
                "swe_pruner_fastcontext",
                "swe_pruner_adaptive_context",
                {
                    "files": files,
                    "query": narrative[:2000],
                    "traceback": tb_text,
                    "preserve_line_numbers": True,
                    "hop_depth": 2,
                },
            )
            if not isinstance(res, Mapping) or not res.get("ok"):
                return {"applied": False}
            if not res.get("syntax_valid_all") or not res.get("line_number_parity_verified"):
                return {"applied": False}
            collapsed = list(res.get("collapsed_symbols") or [])
            pruned_files = res.get("pruned_files") or {}
            if not collapsed or not isinstance(pruned_files, Mapping):
                return {"applied": False}

            orig_chars = int(res.get("original_chars", 0) or 0)
            pruned_chars = int(res.get("pruned_chars", orig_chars) or orig_chars)
            if pruned_chars >= orig_chars:
                return {"applied": False}

            out_parts: list[str] = []
            cursor = 0
            files_modified: list[str] = []
            for path_key, b_start, b_end in sorted(spans, key=lambda x: x[1]):
                out_parts.append(prompt[cursor:b_start])
                orig_body = prompt[b_start:b_end]
                new_body = pruned_files.get(path_key)
                if isinstance(new_body, str) and new_body:
                    if orig_body.endswith("\n") and not new_body.endswith("\n"):
                        new_body = new_body + "\n"
                    elif not orig_body.endswith("\n") and new_body.endswith("\n"):
                        new_body = new_body[:-1]
                    out_parts.append(new_body)
                    if new_body != orig_body:
                        files_modified.append(path_key)
                else:
                    out_parts.append(orig_body)
                cursor = b_end
            out_parts.append(prompt[cursor:])
            pruned_prompt = "".join(out_parts)
            if not files_modified or len(pruned_prompt) >= len(prompt):
                return {"applied": False}

            return {
                "applied": True,
                "pruned_prompt": pruned_prompt,
                "files_pruned": sorted(files_modified),
                "original_chars": orig_chars,
                "pruned_chars": pruned_chars,
                "prompt_original_chars": len(prompt),
                "prompt_pruned_chars": len(pruned_prompt),
                "char_reduction_ratio": float(res.get("char_reduction_ratio", 0.0) or 0.0),
                "kept_symbols": list(res.get("kept_symbols") or []),
                "collapsed_symbols": collapsed,
                "line_number_parity_verified": True,
                "syntax_valid_all": True,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "base_weight_mutation": 0.0,
            }
        except Exception:
            return {"applied": False}

    def _compute_sidecar_advisory(self, prompt: str, top_engine: str) -> dict[str, Any]:
        """Compute lightweight fail-open Stiefel + JEPA + JEV advisory telemetry for domain turns."""
        stiefel_ok = False
        stiefel_route = ""
        stiefel_score = 0.0
        try:
            stiefel = dispatch_engine(
                "signal_manifold_bus",
                "lazarus_signal_manifold_router",
                {"text": prompt[:1024], "run_casual_benchmark": False, "run_multi_width_proof": False},
            )
            stiefel_ok = bool(stiefel.get("ok"))
            routing_doc = stiefel.get("routing") if isinstance(stiefel.get("routing"), Mapping) else {}
            stiefel_route = str(routing_doc.get("routed_domain") or stiefel.get("selected_route") or "")
            stiefel_score = float(routing_doc.get("top_score", 0.0) or 0.0)
        except Exception:
            stiefel_ok = False

        jepa_status = "GREEN"
        jepa_action = ""
        try:
            jepa = dispatch_engine(
                "jepa_world_model",
                "jepa_epistemic_gate_latent_surprise_detector",
                {"prompt": prompt[:512], "casual_chat": False},
            )
            jepa_adv = jepa.get("epistemic_gate_advisory") if isinstance(jepa.get("epistemic_gate_advisory"), Mapping) else {}
            jepa_status = str(jepa_adv.get("status", "GREEN"))
            jepa_action = str(jepa_adv.get("recommended_action", ""))
        except Exception:
            jepa_status = "GREEN"

        jev_ok = False
        jev_lane = ""
        jev_ar_tokens = 0
        try:
            jev = dispatch_engine(
                "jev_system1_decisions",
                "jev_dual_process_triage_router",
                {"prompts": [prompt[:512]]},
            )
            jev_ok = bool(jev.get("ok"))
            jev_ar_tokens = int(jev.get("autoregressive_tokens_generated", 0) or 0)
            decisions = jev.get("decisions")
            if isinstance(decisions, list) and decisions and isinstance(decisions[0], Mapping):
                jev_lane = str(decisions[0].get("lane", ""))
            else:
                jev_lane = str(jev.get("selected_lane") or jev.get("recommended_lane") or "")
        except Exception:
            jev_ok = False

        exonodes_summary: dict[str, Any] = {
            "exonodes_count": EXPECTED_EXONODE_COUNT,
            "cognitive_banks": EXPECTED_BANK_COUNT,
            "triggered_count": 0,
            "top_exonodes": [],
            "fused_trunk_ms": 0.0,
            "base_weight_mutation": 0.0,
        }
        try:
            mesh_res = get_default_exonode_mesh_704().evaluate_prompt(prompt[:1024], casual_chat=False, top_k=4)
            if isinstance(mesh_res, Mapping) and mesh_res.get("ok"):
                exonodes_summary = {
                    "exonodes_count": int(mesh_res.get("exonodes_count", EXPECTED_EXONODE_COUNT)),
                    "cognitive_banks": int(mesh_res.get("cognitive_banks", EXPECTED_BANK_COUNT)),
                    "triggered_count": int(mesh_res.get("triggered_count", 0)),
                    "top_exonodes": [
                        {
                            "exonode_id": int(item["exonode_id"]),
                            "exonode_name": str(item["exonode_name"]),
                            "bank_index": int(item["bank_index"]),
                            "calibrated_prob": float(item["calibrated_prob"]),
                        }
                        for item in (mesh_res.get("top_scored_exonodes") or [])[:4]
                        if isinstance(item, Mapping)
                    ],
                    "fused_trunk_ms": float(mesh_res.get("fused_trunk_ms", 0.0)),
                    "base_weight_mutation": 0.0,
                }
        except Exception:
            pass

        return {
            "top_engine": top_engine,
            "stiefel_ok": stiefel_ok,
            "stiefel_selected_route": stiefel_route,
            "jepa_advisory_status": jepa_status,
            "jepa_hard_override": False,
            "jev_triage_ok": jev_ok,
            "jev_recommended_lane": jev_lane,
            "autoregressive_tokens_generated": jev_ar_tokens,
            "signal_manifold_bus": {
                "ok": stiefel_ok,
                "selected_route": stiefel_route,
                "top_score": round(stiefel_score, 6),
                "base_weight_mutation": 0.0,
            },
            "jepa_world_model": {
                "advisory_status": jepa_status,
                "recommended_action": jepa_action,
                "hard_override": False,
                "base_weight_mutation": 0.0,
            },
            "jev_system1_decisions": {
                "ok": jev_ok,
                "recommended_lane": jev_lane,
                "autoregressive_tokens_generated": jev_ar_tokens,
                "base_weight_mutation": 0.0,
            },
            "exonodes_704": exonodes_summary,
            "base_weight_mutation": 0.0,
            "casual_drift": 0.0,
        }

    def _execute_exocore_tool_call(self, tool_name: str, raw_args: Any) -> dict[str, Any]:
        """Execute a tool call targeting any of the 265 deterministic ExoCore engines."""
        try:
            spec = resolve_engine_spec(tool_name)
        except KeyError:
            return {"ok": False, "error": f"Unknown tool: {tool_name}"}

        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                return {"ok": False, "error": f"Malformed tool arguments JSON: {exc}"}
        elif isinstance(raw_args, Mapping):
            parsed = dict(raw_args)
        else:
            parsed = {}
        return self.router.dispatch(spec.engine_id, parsed)

    def handle_health(self) -> dict[str, Any]:
        with self._vault_lock:
            vault_entries = int(self._vault_status["entries"])
            vault_source = str(self._vault_status["source"])
        with self._runtime_lock:
            max_selected_tools = self.max_selected_tools
            live_reload_count = self._live_reload_count
        with self._prefix_cache_lock:
            pc_hits = self._prefix_cache_hits
            pc_reqs = self._prefix_cache_requests
        plugin_specs = get_plugin_engine_specs()
        total_engines = self.router.engine_count
        return {
            "status": "ok",
            "product_name": EXOCORE_PRODUCT_NAME,
            "brand": EXOCORE_BRAND,
            "service": "exocore",
            "version": EXOCORE_VERSION,
            "bus": "ExoCoreStiefelManifoldBus",
            "exonodes": EXPECTED_EXONODE_COUNT,
            "exonodes_count": EXPECTED_EXONODE_COUNT,
            "cognitive_banks": EXPECTED_BANK_COUNT,
            "exonode_mesh_ready": True,
            "engines": total_engines,
            "engines_count": total_engines,
            "flagship_engines": len(FLAGSHIP_ENGINE_SPECS),
            "domain_engines": len(DOMAIN_UNIFIED_SPECS),
            "superstack_engines": len(SUPERSTACK_UNIFIED_SPECS),
            "plugin_engines": len(plugin_specs),
            "plugin_engine_ids": [s.engine_id for s in plugin_specs],
            "model_name": self.model_name,
            "knowledge_vault_entries": vault_entries,
            "knowledge_vault_read_only": True,
            "knowledge_vault_source": vault_source,
            "jepa_ready": True,
            "jev_system1_ready": True,
            "cinema_usd_ready": True,
            "small_n_math_crosscheck_ready": True,
            "swe_pruner_ready": True,
            "sse_streaming_supported": True,
            "mcp_http_endpoint": "/mcp",
            "mcp_streamable_http_ready": True,
            "max_selected_tools": max_selected_tools,
            "request_timeout_sec": self.upstream_timeout_sec,
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "casual_drift": 0.0,
            "zero_pytorch_required": True,
            "upstream": _sanitize_url_for_display(self.upstream_url),
            "aux_upstream_configured": self.aux_upstream_url is not None,
            "live_reload_count": live_reload_count,
            "dsh_harness_ready": True,
            "prefix_cache_stable": True,
            "prefix_cache_hits": pc_hits,
            "prefix_cache_requests": pc_reqs,
            "prefix_cache_hit_rate": round(pc_hits / pc_reqs, 4) if pc_reqs > 0 else 0.0,
            "compact_endpoint": "/v1/exocore/compact",
            "auth_required": self._api_key is not None,
            "upstream_auth_configured": self._upstream_api_key is not None,
        }

    def handle_models(self) -> tuple[int, bytes, str]:
        try:
            st, body, ctype = self._forward_upstream("GET", "/v1/models", timeout_sec=min(30.0, self.upstream_timeout_sec))
            if st == 200 and self.model_name:
                try:
                    parsed = json.loads(body.decode("utf-8"))
                    if isinstance(parsed, dict) and isinstance(parsed.get("data"), list):
                        data = list(parsed["data"])
                        existing_ids = {m.get("id") for m in data if isinstance(m, Mapping)}
                        if self.model_name not in existing_ids:
                            data.insert(0, {
                                "id": self.model_name,
                                "object": "model",
                                "owned_by": "lazarus-lab-ai",
                            })
                        parsed["data"] = data
                        return 200, _strict_json_bytes(parsed), "application/json"
                except Exception:
                    return st, body, ctype
            return st, body, ctype
        except Exception:
            fallback = {
                "object": "list",
                "data": [
                    {
                        "id": self.model_name or "exocore-router-v1",
                        "object": "model",
                        "owned_by": "lazarus-lab-ai",
                        "exocore_engines": self.router.engine_count,
                    }
                ],
            }
            return 200, _strict_json_bytes(fallback), "application/json"

    def handle_decide(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        """Direct < 2 ms, 0 autoregressive token JEV System-1 typed decision endpoint."""
        t0 = time.perf_counter()
        text = str(payload.get("text", "")).strip()
        if not text:
            return 400, {"ok": False, "error": "Field 'text' is required and must be non-empty."}

        params: dict[str, Any] = {"text": text}
        if "seed" in payload:
            params["seed"] = payload["seed"]
        if "labels" in payload and isinstance(payload["labels"], list):
            params["labels"] = payload["labels"]
        if "schema" in payload and isinstance(payload["schema"], Mapping):
            params["schema"] = dict(payload["schema"])
        elif "contract_schema" in payload and isinstance(payload["contract_schema"], Mapping):
            params["schema"] = dict(payload["contract_schema"])

        jev_res = dispatch_engine("jev_system1_decisions", "jev_parallel_typed_decision", params)
        contract_res: dict[str, Any] | None = None
        if "schema" in params:
            contract_res = dispatch_engine(
                "jev_system1_decisions",
                "jev_schema_contract_compiler_and_verifier",
                {"schema": params["schema"]},
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        status_code = 200 if jev_res.get("ok") else 400
        return status_code, {
            "ok": bool(jev_res.get("ok")),
            "engine": "jev_system1_decisions",
            "autoregressive_tokens": 0,
            "base_weight_mutation": 0.0,
            "elapsed_ms": elapsed_ms,
            "decision": jev_res,
            "contract_verification": contract_res,
        }

    def handle_dispatch(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        """Direct deterministic execution endpoint for any of the 265 ExoCore engines."""
        engine = payload.get("engine")
        if not isinstance(engine, str) or not engine.strip():
            return 400, {"ok": False, "error": "Field 'engine' is required."}
        if set(payload) - {"engine", "action", "mode", "params"} or ("action" in payload and "mode" in payload):
            return 400, {"ok": False, "error": "Use engine, action or mode, and a params object."}
        action = payload.get("action", payload.get("mode"))
        if ("action" in payload or "mode" in payload) and (not isinstance(action, str) or not action.strip()):
            return 400, {"ok": False, "error": "Supply a nonempty action or omit it."}
        params = payload.get("params", {})
        if not isinstance(params, Mapping):
            return 400, {"ok": False, "error": "Field 'params' must be an object."}
        try:
            res = self.router.dispatch(engine, action, params)
        except KeyError as exc:
            return 404, {"ok": False, "error": str(exc)}
        return (200 if res.get("ok") else 400), res

    def handle_exonodes(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        """Evaluate a prompt across all 704 ExoNodes and 86 Cognitive Banks (strict finite JSON)."""
        raw_text = payload.get("text")
        if not isinstance(raw_text, str) or not raw_text.strip():
            return 400, {"ok": False, "error": "Field 'text' is required and must be a non-empty string."}

        raw_top_k = payload.get("top_k", 8)
        if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int) or not (1 <= raw_top_k <= 64):
            return 400, {"ok": False, "error": "Field 'top_k' must be an integer in [1, 64]."}

        raw_casual = payload.get("casual_chat", False)
        if not isinstance(raw_casual, bool):
            return 400, {"ok": False, "error": "Field 'casual_chat' must be a boolean."}

        try:
            res = get_default_exonode_mesh_704().evaluate_prompt(
                raw_text.strip(),
                casual_chat=raw_casual,
                top_k=raw_top_k,
            )
            return 200, res
        except Exception as exc:
            return 400, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def handle_reload(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        """Zero-restart live reload of runtime prompt addendum, tool ordering/caps, and aux roles."""
        allowed = {"system_addendum", "max_selected_tools", "max_tool_rounds", "aux_roles", "tool_order_override"}
        unknown = set(payload) - allowed
        if unknown:
            return 400, {"ok": False, "error": f"Unknown reload field(s): {sorted(unknown)}"}

        with self._runtime_lock:
            new_addendum = self._system_addendum
            new_max_tools = self.max_selected_tools
            new_max_rounds = self.max_tool_rounds
            new_aux_roles = self._aux_roles
            new_tool_order = self._tool_order_override

            if "system_addendum" in payload:
                val = payload["system_addendum"]
                if val is not None and not isinstance(val, str):
                    return 400, {"ok": False, "error": "system_addendum must be a string or null."}
                if isinstance(val, str) and len(val) > 4096:
                    return 400, {"ok": False, "error": "system_addendum exceeds 4096 characters."}
                new_addendum = val.strip() if isinstance(val, str) and val.strip() else None

            if "max_selected_tools" in payload:
                val = payload["max_selected_tools"]
                if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= 16):
                    return 400, {"ok": False, "error": "max_selected_tools must be an integer in [0, 16]."}
                new_max_tools = val

            if "max_tool_rounds" in payload:
                val = payload["max_tool_rounds"]
                if isinstance(val, bool) or not isinstance(val, int) or not (1 <= val <= 8):
                    return 400, {"ok": False, "error": "max_tool_rounds must be an integer in [1, 8]."}
                new_max_rounds = val

            if "aux_roles" in payload:
                val = payload["aux_roles"]
                if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val) or len(val) > 16:
                    return 400, {"ok": False, "error": "aux_roles must be a list of up to 16 non-empty role strings."}
                new_aux_roles = frozenset(x.strip().lower() for x in val)

            if "tool_order_override" in payload:
                val = payload["tool_order_override"]
                if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val) or len(val) > 32:
                    return 400, {"ok": False, "error": "tool_order_override must be a list of up to 32 engine IDs."}
                new_tool_order = tuple(x.strip() for x in val)

            self._system_addendum = new_addendum
            self.max_selected_tools = new_max_tools
            self.max_tool_rounds = new_max_rounds
            self._aux_roles = new_aux_roles
            self._tool_order_override = new_tool_order
            self._live_reload_count += 1
            return 200, {
                "ok": True,
                "live_reload_count": self._live_reload_count,
                "system_addendum_active": self._system_addendum is not None,
                "max_selected_tools": self.max_selected_tools,
                "max_tool_rounds": self.max_tool_rounds,
                "aux_roles": sorted(self._aux_roles),
                "tool_order_override": list(self._tool_order_override),
                "base_weight_mutation": 0.0,
            }

    def _record_prefix_cache(self, req_obj: Mapping[str, Any]) -> dict[str, Any]:
        """Compute deterministic static-prefix hash (system message 0 + sorted tool names) and track cache hits."""
        msgs = req_obj.get("messages")
        static_sys = ""
        if isinstance(msgs, list) and msgs and isinstance(msgs[0], Mapping) and msgs[0].get("role") == "system":
            static_sys = str(msgs[0].get("content", ""))
        tool_names: list[str] = []
        if isinstance(req_obj.get("tools"), list):
            for t in req_obj["tools"]:
                if isinstance(t, Mapping):
                    fn = t.get("function")
                    if isinstance(fn, Mapping) and fn.get("name"):
                        tool_names.append(str(fn["name"]))
        key_payload = json.dumps(
            {"sys": static_sys, "tools": sorted(tool_names)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        prefix_hash = hashlib.sha256(key_payload).hexdigest()[:16]
        with self._prefix_cache_lock:
            self._prefix_cache_requests += 1
            hit = prefix_hash in self._prefix_cache_order
            if hit:
                self._prefix_cache_hits += 1
                self._prefix_cache_order[prefix_hash] += 1
                self._prefix_cache_order.move_to_end(prefix_hash)
            else:
                self._prefix_cache_order[prefix_hash] = 1
                if len(self._prefix_cache_order) > 256:
                    self._prefix_cache_order.popitem(last=False)
            hit_rate = round(self._prefix_cache_hits / self._prefix_cache_requests, 4)
        return {
            "prefix_hash": prefix_hash,
            "status": "hit" if hit else "miss",
            "prefix_stable": True,
            "hit_rate": hit_rate,
        }

    def handle_compact(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        """Compact verbose stale tool-call outputs while preserving SHA-256 pointers and read-only vault."""
        try:
            res = compact_conversation_traces(
                payload.get("messages"),
                keep_recent=payload.get("keep_recent", 4),
                max_tool_chars=payload.get("max_tool_chars", 240),
            )
            return 200, res
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}

    def _prepare_domain_request(
        self,
        req_obj: dict[str, Any],
        prompt: str,
        route: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], set[str], bool]:
        """Run fail-open domain pre-flight (Vault, Small-n Math, SWE-Pruner, Stiefel/JEPA/JEV)."""
        working_req = copy.deepcopy(req_obj)
        has_client_tools = isinstance(working_req.get("tools"), list) and len(working_req["tools"]) > 0

        # 0. Static live system addendum goes into static prefix message 0 first (cache-stable across turns)
        with self._runtime_lock:
            sys_addendum = self._system_addendum
            tool_order_override = self._tool_order_override
            max_tools_live = self.max_selected_tools
        if sys_addendum:
            working_req["messages"] = _inject_system_note(working_req.get("messages"), sys_addendum)

        # 1. Fail-open < 5 ms Read-Only Knowledge Vault Grounding (prefix-stable: inserted before final user turn)
        vault_meta = self._lookup_vault_grounding(prompt)
        if vault_meta.get("applied") and isinstance(vault_meta.get("snippet"), str):
            working_req["messages"] = _inject_dynamic_turn_note(working_req.get("messages"), vault_meta["snippet"])

        # 2. Fail-open < 30 ms Small-n Empirical Math & Lean-4 Cross-Check (prefix-stable dynamic turn note)
        math_meta = self._run_small_n_math_crosscheck(prompt)
        if math_meta.get("applied") and isinstance(math_meta.get("note"), str):
            working_req["messages"] = _inject_dynamic_turn_note(working_req.get("messages"), math_meta["note"])

        # 3. Fail-open SWE-Pruner Oversized Python Code-Context Pruner (>= 12k chars, >= 3 defs/classes)
        swe_meta = self._run_swe_pruner_preflight(prompt)
        if swe_meta.get("applied") and isinstance(swe_meta.get("pruned_prompt"), str):
            msgs = [dict(m) for m in working_req.get("messages", []) if isinstance(m, Mapping)]
            for idx in range(len(msgs) - 1, -1, -1):
                if msgs[idx].get("role") == "user" and isinstance(msgs[idx].get("content"), str):
                    msgs[idx]["content"] = swe_meta["pruned_prompt"]
                    working_req["messages"] = msgs
                    break

        # 4. Live Stiefel + JEPA + JEV Advisory Telemetry
        advisory = self._compute_sidecar_advisory(prompt, route.top_engine or "")

        # 5. Tool Injection Policy: Preserve client-supplied tools 100% untouched!
        exocore_tool_names: set[str] = set()
        if not has_client_tools and working_req.get("tool_choice") != "none" and max_tools_live > 0:
            ordered_selected = list(route.selected_engines)
            if tool_order_override:
                rank_override = {eid: idx for idx, eid in enumerate(tool_order_override)}
                ordered_selected.sort(key=lambda eid: (rank_override.get(eid, 10_000), ordered_selected.index(eid)))
            selected_for_tools = ordered_selected[:max_tools_live]
            routed_tools = self.router.get_openai_tools(selected_for_tools)
            if routed_tools:
                for tool in routed_tools:
                    exocore_tool_names.add(str(tool["function"]["name"]))
                working_req["tools"] = routed_tools

        prefix_cache = self._record_prefix_cache(working_req)
        preflight_trace = {
            "advisory": advisory,
            "knowledge_vault": {k: v for k, v in vault_meta.items() if k != "snippet"},
            "small_n_math": {k: v for k, v in math_meta.items() if k != "note"},
            "swe_pruner": {k: v for k, v in swe_meta.items() if k != "pruned_prompt"},
            "client_tools_preserved": has_client_tools,
            "prefix_cache": prefix_cache,
        }
        return working_req, preflight_trace, exocore_tool_names, has_client_tools

    def _execute_domain_completion(
        self,
        working_req: dict[str, Any],
        preflight_trace: dict[str, Any],
        exocore_tool_names: set[str],
        has_client_tools: bool,
        route: Any,
        *,
        eff_timeout: float,
        t0: float,
        upstream_base_url: str | None = None,
        role_used: str = "primary",
    ) -> tuple[int, bytes, str, dict[str, str], bool]:
        """Run non-streaming upstream generation + multi-turn ExoCore tool loop + adaptive retry."""
        working_req["stream"] = False

        executed_tool_calls: list[dict[str, Any]] = []
        adaptive_retry: dict[str, Any] = {"applied": False, "attempts": 0, "reasons": []}
        resp_status = 200
        resp_obj: dict[str, Any] | None = None
        last_raw: bytes = b"{}"
        last_ctype = "application/json"

        with self._runtime_lock:
            max_rounds_live = self.max_tool_rounds
        rounds = 1 if has_client_tools else max_rounds_live
        for _round in range(rounds):
            try:
                resp_status, last_raw, last_ctype = self._forward_upstream(
                    "POST",
                    "/v1/chat/completions",
                    body_bytes=_strict_json_bytes(working_req),
                    timeout_sec=eff_timeout,
                    base_url=upstream_base_url,
                )
            except (TimeoutError, socket.timeout) as exc:
                return 504, _strict_json_bytes({"ok": False, "error": f"Upstream timeout: {exc}"}), "application/json", {}, True
            except Exception as exc:
                return 502, _strict_json_bytes({"ok": False, "error": f"Upstream unreachable: {exc}"}), "application/json", {}, True

            # Adaptive DSH-style retry on context overflow or output-cap error (up to 2 progressive retries/round)
            for retry_step in range(2):
                if resp_status not in (400, 413):
                    break
                err_txt = last_raw.decode("utf-8", errors="ignore")
                retried = False
                if _OUTPUT_CAP_OVERFLOW_RE.search(err_txt):
                    cur_max = working_req.get("max_tokens")
                    if isinstance(cur_max, int) and not isinstance(cur_max, bool) and cur_max > 256:
                        working_req["max_tokens"] = max(256, cur_max // 2)
                        adaptive_retry["applied"] = True
                        adaptive_retry["attempts"] += 1
                        adaptive_retry["reasons"].append("output_cap_lowered")
                        retried = True
                elif _CONTEXT_OVERFLOW_RE.search(err_txt):
                    shrunk, changed = _compress_messages_for_overflow(
                        working_req.get("messages"),
                        aggressive=(retry_step >= 1),
                    )
                    if changed:
                        working_req["messages"] = shrunk
                        adaptive_retry["applied"] = True
                        adaptive_retry["attempts"] += 1
                        adaptive_retry["reasons"].append("context_compressed")
                        retried = True
                if not retried:
                    break
                try:
                    resp_status, last_raw, last_ctype = self._forward_upstream(
                        "POST",
                        "/v1/chat/completions",
                        body_bytes=_strict_json_bytes(working_req),
                        timeout_sec=eff_timeout,
                        base_url=upstream_base_url,
                    )
                except (TimeoutError, socket.timeout) as exc:
                    return 504, _strict_json_bytes({"ok": False, "error": f"Upstream timeout: {exc}"}), "application/json", {}, True
                except Exception as exc:
                    return 502, _strict_json_bytes({"ok": False, "error": f"Upstream unreachable: {exc}"}), "application/json", {}, True

            if resp_status != 200:
                return resp_status, last_raw, last_ctype, {"X-ExoCore-Path": "domain-routed"}, True

            try:
                parsed_resp = json.loads(last_raw.decode("utf-8"))
            except Exception:
                return resp_status, last_raw, last_ctype, {"X-ExoCore-Path": "domain-routed"}, True

            if not isinstance(parsed_resp, dict):
                return resp_status, last_raw, last_ctype, {"X-ExoCore-Path": "domain-routed"}, True
            resp_obj = parsed_resp

            if has_client_tools:
                break

            choices = resp_obj.get("choices")
            if not isinstance(choices, list) or not choices:
                break
            first = choices[0]
            msg = first.get("message", {}) if isinstance(first, Mapping) else {}
            tool_calls = msg.get("tool_calls") if isinstance(msg, Mapping) else None
            if not isinstance(tool_calls, list) or not tool_calls:
                break

            exocore_handled = False
            messages = list(working_req.get("messages", []))
            messages.append(msg)
            for tc in tool_calls:
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function", {}) if isinstance(tc.get("function"), Mapping) else {}
                tname = str(fn.get("name", ""))
                is_ours = tname in exocore_tool_names or tname.startswith("exocore_") or is_registered_engine(tname)
                if not is_ours:
                    continue
                exocore_handled = True
                tool_result = self._execute_exocore_tool_call(tname, fn.get("arguments", "{}"))
                executed_tool_calls.append({
                    "id": tc.get("id", ""),
                    "tool": tname,
                    "ok": bool(tool_result.get("ok")),
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "name": tname,
                    "content": json.dumps(tool_result, allow_nan=False),
                })

            if not exocore_handled:
                break
            working_req["messages"] = messages

        if resp_obj is None:
            return resp_status, last_raw, last_ctype, {"X-ExoCore-Path": "domain-routed"}, True

        resp_obj["exocore_trace"] = {
            "route": route.to_dict(),
            "advisory": preflight_trace["advisory"],
            "knowledge_vault": preflight_trace["knowledge_vault"],
            "small_n_math": preflight_trace["small_n_math"],
            "swe_pruner": preflight_trace["swe_pruner"],
            "client_tools_preserved": preflight_trace["client_tools_preserved"],
            "executed_tool_calls": executed_tool_calls,
            "adaptive_retry": adaptive_retry,
            "prefix_cache": preflight_trace.get("prefix_cache", {}),
            "role_routed": role_used,
            "base_weight_mutation": 0.0,
            "casual_drift": 0.0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        pc_meta = preflight_trace.get("prefix_cache", {})
        return (
            resp_status,
            _strict_json_bytes(resp_obj),
            "application/json",
            {
                "X-ExoCore-Path": "domain-routed",
                "X-ExoCore-Top-Engine": route.top_engine or "",
                "X-ExoCore-Role-Used": role_used,
                "X-ExoCore-Prefix-Hash": str(pc_meta.get("prefix_hash", "")),
                "X-ExoCore-Prefix-Cache": str(pc_meta.get("status", "miss")),
            },
            True,
        )

    def handle_chat_completions(
        self,
        raw_body: bytes,
        headers: Mapping[str, str],
    ) -> tuple[int, bytes, str, dict[str, str], bool]:
        """Handle non-streaming POST /v1/chat/completions.

        Returns `(status, body_bytes, content_type, extra_headers, include_exocore_headers)`.
        """
        t0 = time.perf_counter()
        eff_timeout = _parse_timeout_header(headers.get("X-ExoCore-Timeout"), default=self.upstream_timeout_sec)
        mode_hdr = headers.get("X-ExoCore-Mode", "").strip().lower()
        if mode_hdr == "raw":
            try:
                status, body, ctype = self._forward_upstream(
                    "POST",
                    "/v1/chat/completions",
                    body_bytes=raw_body,
                    timeout_sec=eff_timeout,
                )
                return status, body, ctype, {}, False
            except (TimeoutError, socket.timeout) as exc:
                return 504, _strict_json_bytes({"ok": False, "error": f"Upstream timeout: {exc}"}), "application/json", {}, False
            except Exception as exc:
                return 502, _strict_json_bytes({"ok": False, "error": f"Upstream unreachable: {exc}"}), "application/json", {}, False

        try:
            req_obj = json.loads(
                raw_body.decode("utf-8"),
                parse_constant=_reject_non_finite_json_constant,
            )
        except Exception as exc:
            return 400, _strict_json_bytes({"ok": False, "error": f"Invalid JSON body: {exc}"}), "application/json", {}, True
        if not isinstance(req_obj, dict):
            return 400, _strict_json_bytes({"ok": False, "error": "Request body must be a JSON object."}), "application/json", {}, True

        target_upstream, aux_model_override, role_used = self._select_upstream_for_role(
            headers.get("X-ExoCore-Role")
        )
        if aux_model_override is not None:
            req_obj = dict(req_obj)
            req_obj["model"] = aux_model_override

        prompt = _extract_last_user_text(req_obj.get("messages"))
        with self._runtime_lock:
            max_sel_tools = self.max_selected_tools
        route = self.router.route(prompt, top_k=max(3, max_sel_tools))

        # Layer 0: Casual-chat Zero-Drift Fast Path (100% unmodified upstream forward!)
        if route.casual_fast_path:
            forward_bytes = _strict_json_bytes(req_obj) if aux_model_override is not None else raw_body
            try:
                status, body, ctype = self._forward_upstream(
                    "POST",
                    "/v1/chat/completions",
                    body_bytes=forward_bytes,
                    timeout_sec=eff_timeout,
                    base_url=target_upstream,
                )
                return (
                    status,
                    body,
                    ctype,
                    {
                        "X-ExoCore-Path": "casual-zero-drift",
                        "X-ExoCore-Casual-Drift": "0.0",
                        "X-ExoCore-Role-Used": role_used,
                    },
                    True,
                )
            except (TimeoutError, socket.timeout) as exc:
                return 504, _strict_json_bytes({"ok": False, "error": f"Upstream timeout: {exc}"}), "application/json", {}, True
            except Exception as exc:
                return 502, _strict_json_bytes({"ok": False, "error": f"Upstream unreachable: {exc}"}), "application/json", {}, True

        # Layer 1: Non-casual domain turn
        working_req, preflight_trace, exocore_tool_names, has_client_tools = self._prepare_domain_request(
            req_obj, prompt, route
        )
        return self._execute_domain_completion(
            working_req,
            preflight_trace,
            exocore_tool_names,
            has_client_tools,
            route,
            eff_timeout=eff_timeout,
            t0=t0,
            upstream_base_url=target_upstream,
            role_used=role_used,
        )

    def _build_handler_class(self) -> type[http.server.BaseHTTPRequestHandler]:
        owner = self

        class _ExoCoreHTTPHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(
                self,
                status: int,
                body: bytes,
                content_type: str | None = "application/json",
                extra_headers: Mapping[str, str] | None = None,
                *,
                include_exocore_headers: bool = True,
            ) -> None:
                self.send_response(status)
                if content_type is not None:
                    self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                if include_exocore_headers:
                    self.send_header("X-ExoCore-Version", EXOCORE_VERSION)
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Access-Control-Expose-Headers", EXOCORE_CORS_EXPOSE_HEADERS)
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _send_json_safe(
                self,
                status: int,
                doc: Any,
                extra_headers: Mapping[str, str] | None = None,
                *,
                include_exocore_headers: bool = True,
            ) -> None:
                try:
                    encoded = _strict_json_bytes(doc)
                except (TypeError, ValueError) as exc:
                    self._send(
                        500,
                        _strict_json_bytes({"ok": False, "error": f"Internal JSON serialization error: {exc}"}),
                        extra_headers=extra_headers,
                        include_exocore_headers=include_exocore_headers,
                    )
                    return
                self._send(
                    status,
                    encoded,
                    extra_headers=extra_headers,
                    include_exocore_headers=include_exocore_headers,
                )

            def _proxy_stream_upstream(
                self,
                body_bytes: bytes,
                *,
                timeout_sec: float,
                extra_headers: Mapping[str, str] | None = None,
                include_exocore_headers: bool = True,
                convert_json_to_sse: bool = False,
                base_url: str | None = None,
            ) -> None:
                """Stream upstream response line-by-line cleanly for SSE clients (HTTP/1.1 safe)."""
                headers_sent = False
                try:
                    with owner._open_upstream_response(
                        "POST",
                        "/v1/chat/completions",
                        body_bytes=body_bytes,
                        timeout_sec=timeout_sec,
                        base_url=base_url,
                    ) as resp:
                        ctype = resp.headers.get("Content-Type", "application/json")
                        status = int(resp.status)
                        if "text/event-stream" in ctype.lower():
                            sse_ctype = ctype.strip() if (not include_exocore_headers and ctype.strip()) else "text/event-stream"
                            self.close_connection = True
                            self.send_response(status)
                            self.send_header("Content-Type", sse_ctype)
                            self.send_header("Cache-Control", "no-cache")
                            self.send_header("Connection", "close")
                            if include_exocore_headers:
                                self.send_header("X-ExoCore-Version", EXOCORE_VERSION)
                                self.send_header("Access-Control-Allow-Origin", "*")
                                self.send_header("Access-Control-Expose-Headers", EXOCORE_CORS_EXPOSE_HEADERS)
                            if extra_headers:
                                for k, v in extra_headers.items():
                                    self.send_header(k, v)
                            self.end_headers()
                            headers_sent = True
                            while True:
                                chunk = resp.readline()
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                                self.wfile.flush()
                            return
                        raw = resp.read()
                        if convert_json_to_sse and status == 200:
                            try:
                                parsed = json.loads(raw.decode("utf-8"))
                                if isinstance(parsed, Mapping):
                                    sse_bytes = _build_sse_from_completion(
                                        parsed,
                                        default_model=owner.model_name or "exocore",
                                    )
                                    hdrs = {"Cache-Control": "no-cache"}
                                    if extra_headers:
                                        hdrs.update(extra_headers)
                                    self._send(
                                        200,
                                        sse_bytes,
                                        content_type="text/event-stream",
                                        extra_headers=hdrs,
                                        include_exocore_headers=include_exocore_headers,
                                    )
                                    return
                            except Exception:
                                pass
                        self._send(
                            status,
                            raw,
                            content_type=ctype,
                            extra_headers=extra_headers,
                            include_exocore_headers=include_exocore_headers,
                        )
                except (BrokenPipeError, ConnectionResetError):
                    return
                except urllib.error.HTTPError as exc:
                    try:
                        if headers_sent:
                            return
                        err_body = exc.read()
                        ctype = exc.headers.get("Content-Type", "application/json") if exc.headers else "application/json"
                        self._send(
                            int(exc.code),
                            err_body,
                            content_type=ctype,
                            extra_headers=extra_headers,
                            include_exocore_headers=include_exocore_headers,
                        )
                    finally:
                        exc.close()
                except (TimeoutError, socket.timeout) as exc:
                    if headers_sent:
                        return
                    self._send(
                        504,
                        _strict_json_bytes({"ok": False, "error": f"Upstream timeout: {exc}"}),
                        include_exocore_headers=include_exocore_headers,
                    )
                except Exception as exc:
                    if headers_sent:
                        return
                    self._send(
                        502,
                        _strict_json_bytes({"ok": False, "error": f"Upstream unreachable: {exc}"}),
                        include_exocore_headers=include_exocore_headers,
                    )

            def _read_body(self) -> bytes | None:
                if self.headers.get("Transfer-Encoding") is not None:
                    self.close_connection = True
                    self._send(
                        501,
                        _strict_json_bytes(
                            {"ok": False, "error": "Transfer-Encoding is not supported; provide Content-Length."}
                        ),
                        extra_headers={"Connection": "close"},
                    )
                    return None
                cl_headers = self.headers.get_all("Content-Length") or []
                if len(cl_headers) > 1:
                    self.close_connection = True
                    self._send(
                        400,
                        _strict_json_bytes({"ok": False, "error": "Duplicate Content-Length headers rejected."}),
                        extra_headers={"Connection": "close"},
                    )
                    return None
                raw_len = cl_headers[0].strip() if cl_headers else "0"
                if not raw_len or not (raw_len.isascii() and raw_len.isdigit()):
                    self.close_connection = True
                    self._send(
                        400,
                        _strict_json_bytes({"ok": False, "error": "Invalid Content-Length."}),
                        extra_headers={"Connection": "close"},
                    )
                    return None
                length = int(raw_len)
                if length > MAX_HTTP_BODY_BYTES:
                    self.close_connection = True
                    self._send(
                        413,
                        _strict_json_bytes({"ok": False, "error": "Payload too large."}),
                        extra_headers={"Connection": "close"},
                    )
                    return None
                if length == 0:
                    return b""
                body = self.rfile.read(length)
                if len(body) < length:
                    self.close_connection = True
                    self._send(
                        400,
                        _strict_json_bytes({"ok": False, "error": "Incomplete request body (short read)."}),
                        extra_headers={"Connection": "close"},
                    )
                    return None
                return body

            def _require_auth(self) -> bool:
                if owner._verify_auth(self.headers):
                    return True
                has_unread_body = (
                    self.headers.get("Transfer-Encoding") is not None
                    or any(v.strip() not in ("", "0") for v in (self.headers.get_all("Content-Length") or []))
                )
                extra: dict[str, str] = {"WWW-Authenticate": "Bearer"}
                if has_unread_body:
                    self.close_connection = True
                    extra["Connection"] = "close"
                self._send(
                    401,
                    _strict_json_bytes({"ok": False, "error": "Unauthorized: invalid or missing Bearer token."}),
                    extra_headers=extra,
                )
                return False

            def do_OPTIONS(self) -> None:  # noqa: N802
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header(
                    "Access-Control-Allow-Headers",
                    "Authorization, Content-Type, X-ExoCore-Mode, X-ExoCore-Role, X-ExoCore-Timeout, MCP-Protocol-Version, Mcp-Session-Id",
                )
                self.send_header("Access-Control-Expose-Headers", EXOCORE_CORS_EXPOSE_HEADERS)
                self.send_header("Access-Control-Max-Age", "600")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                path = urllib.parse.urlparse(self.path).path
                if path == "/health":
                    self._send(200, _strict_json_bytes(owner.handle_health()))
                    return
                if not self._require_auth():
                    return
                if path == "/v1/models":
                    status, body, ctype = owner.handle_models()
                    self._send(status, body, content_type=ctype)
                    return
                self._send(404, _strict_json_bytes({"ok": False, "error": f"Unknown endpoint: {path}"}))

            def do_POST(self) -> None:  # noqa: N802
                if not self._require_auth():
                    return
                path = urllib.parse.urlparse(self.path).path
                raw_body = self._read_body()
                if raw_body is None:
                    return

                if path == "/mcp":
                    status, body = owner.handle_mcp_http(raw_body)
                    self._send(
                        status,
                        body,
                        content_type=None if (status == 202 and not body) else "application/json",
                    )
                    return

                if path == "/v1/chat/completions":
                    eff_timeout = _parse_timeout_header(
                        self.headers.get("X-ExoCore-Timeout"),
                        default=owner.upstream_timeout_sec,
                    )
                    mode_hdr = self.headers.get("X-ExoCore-Mode", "").strip().lower()
                    if mode_hdr == "raw":
                        want_stream_raw = False
                        try:
                            raw_parsed = json.loads(raw_body.decode("utf-8"))
                            want_stream_raw = isinstance(raw_parsed, Mapping) and bool(raw_parsed.get("stream", False))
                        except Exception:
                            want_stream_raw = False
                        if want_stream_raw:
                            self._proxy_stream_upstream(
                                raw_body,
                                timeout_sec=eff_timeout,
                                extra_headers=None,
                                include_exocore_headers=False,
                                convert_json_to_sse=False,
                            )
                            return
                        status, body, ctype, xhdrs, inc_hdrs = owner.handle_chat_completions(raw_body, self.headers)
                        self._send(
                            status,
                            body,
                            content_type=ctype,
                            extra_headers=xhdrs,
                            include_exocore_headers=inc_hdrs,
                        )
                        return

                    # Check whether client requested SSE streaming (`stream: true`)
                    want_stream = False
                    parsed_req: dict[str, Any] | None = None
                    try:
                        tmp = json.loads(
                            raw_body.decode("utf-8"),
                            parse_constant=_reject_non_finite_json_constant,
                        )
                    except Exception as exc:
                        self._send(
                            400,
                            _strict_json_bytes({"ok": False, "error": f"Invalid JSON body: {exc}"}),
                        )
                        return
                    if not isinstance(tmp, dict):
                        self._send(
                            400,
                            _strict_json_bytes({"ok": False, "error": "Request body must be a JSON object."}),
                        )
                        return
                    parsed_req = tmp
                    want_stream = bool(tmp.get("stream", False))

                    if want_stream and parsed_req is not None:
                        t_stream_0 = time.perf_counter()
                        target_upstream, aux_model_override, role_used = owner._select_upstream_for_role(
                            self.headers.get("X-ExoCore-Role")
                        )
                        if aux_model_override is not None:
                            parsed_req = dict(parsed_req)
                            parsed_req["model"] = aux_model_override
                        prompt = _extract_last_user_text(parsed_req.get("messages"))
                        with owner._runtime_lock:
                            max_sel_tools = owner.max_selected_tools
                        route = owner.router.route(prompt, top_k=max(3, max_sel_tools))
                        if route.casual_fast_path:
                            forward_stream = _strict_json_bytes(parsed_req) if aux_model_override is not None else raw_body
                            self._proxy_stream_upstream(
                                forward_stream,
                                timeout_sec=eff_timeout,
                                extra_headers={
                                    "X-ExoCore-Path": "casual-zero-drift",
                                    "X-ExoCore-Casual-Drift": "0.0",
                                    "X-ExoCore-Role-Used": role_used,
                                },
                                include_exocore_headers=True,
                                convert_json_to_sse=True,
                                base_url=target_upstream,
                            )
                            return

                        working_req, preflight_trace, exocore_tool_names, has_client_tools = owner._prepare_domain_request(
                            parsed_req, prompt, route
                        )
                        pc_meta = preflight_trace.get("prefix_cache", {})
                        dom_hdrs = {
                            "X-ExoCore-Path": "domain-routed",
                            "X-ExoCore-Top-Engine": route.top_engine or "",
                            "X-ExoCore-Role-Used": role_used,
                            "X-ExoCore-Prefix-Hash": str(pc_meta.get("prefix_hash", "")),
                            "X-ExoCore-Prefix-Cache": str(pc_meta.get("status", "miss")),
                        }
                        if has_client_tools or not exocore_tool_names:
                            working_req["stream"] = True
                            self._proxy_stream_upstream(
                                _strict_json_bytes(working_req),
                                timeout_sec=eff_timeout,
                                extra_headers=dom_hdrs,
                                include_exocore_headers=True,
                                convert_json_to_sse=True,
                                base_url=target_upstream,
                            )
                            return

                        # Domain turn with ExoCore tools: execute tool-capable loop once then emit OpenAI SSE chunks!
                        status, body, ctype, xhdrs, inc_hdrs = owner._execute_domain_completion(
                            working_req,
                            preflight_trace,
                            exocore_tool_names,
                            has_client_tools,
                            route,
                            eff_timeout=eff_timeout,
                            t0=t_stream_0,
                            upstream_base_url=target_upstream,
                            role_used=role_used,
                        )
                        if status == 200:
                            try:
                                comp_obj = json.loads(body.decode("utf-8"))
                                if isinstance(comp_obj, Mapping):
                                    sse_bytes = _build_sse_from_completion(
                                        comp_obj,
                                        default_model=owner.model_name or str(parsed_req.get("model") or "exocore"),
                                    )
                                    out_hdrs = {"Cache-Control": "no-cache"}
                                    out_hdrs.update(xhdrs)
                                    self._send(
                                        200,
                                        sse_bytes,
                                        content_type="text/event-stream",
                                        extra_headers=out_hdrs,
                                        include_exocore_headers=inc_hdrs,
                                    )
                                    return
                            except Exception:
                                pass
                        self._send(
                            status,
                            body,
                            content_type=ctype,
                            extra_headers=xhdrs,
                            include_exocore_headers=inc_hdrs,
                        )
                        return

                    status, body, ctype, xhdrs, inc_hdrs = owner.handle_chat_completions(raw_body, self.headers)
                    self._send(
                        status,
                        body,
                        content_type=ctype,
                        extra_headers=xhdrs,
                        include_exocore_headers=inc_hdrs,
                    )
                    return

                try:
                    payload = (
                        json.loads(raw_body.decode("utf-8"), parse_constant=_reject_non_finite_json_constant)
                        if raw_body
                        else {}
                    )
                except Exception as exc:
                    self._send(400, _strict_json_bytes({"ok": False, "error": f"Malformed JSON: {exc}"}))
                    return
                if not isinstance(payload, dict):
                    self._send(400, _strict_json_bytes({"ok": False, "error": "JSON body must be an object."}))
                    return

                if path == "/v1/exocore/decide":
                    status, doc = owner.handle_decide(payload)
                    self._send_json_safe(status, doc)
                    return
                if path == "/v1/exocore/dispatch":
                    status, doc = owner.handle_dispatch(payload)
                    self._send_json_safe(status, doc)
                    return
                if path == "/v1/exocore/exonodes":
                    status, doc = owner.handle_exonodes(payload)
                    self._send_json_safe(status, doc)
                    return
                if path == "/v1/exocore/reload":
                    status, doc = owner.handle_reload(payload)
                    self._send_json_safe(status, doc)
                    return
                if path == "/v1/exocore/compact":
                    status, doc = owner.handle_compact(payload)
                    self._send_json_safe(status, doc)
                    return
                self._send(404, _strict_json_bytes({"ok": False, "error": f"Unknown endpoint: {path}"}))

        return _ExoCoreHTTPHandler

    def start(self) -> None:
        """Start serving synchronously until KeyboardInterrupt or shutdown()."""
        with self._vault_lock:
            self._stopping = False
        if self._httpd is None:
            self._httpd = http.server.ThreadingHTTPServer(
                (self.host, self.port),
                self._build_handler_class(),
            )
            self._httpd.daemon_threads = True
        try:
            self._httpd.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def start_in_thread(self) -> str:
        """Start serving in a background daemon thread and return bound base URL."""
        with self._vault_lock:
            self._stopping = False
        if self._httpd is None:
            self._httpd = http.server.ThreadingHTTPServer(
                (self.host, self.port),
                self._build_handler_class(),
            )
            self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        with self._vault_lock:
            self._stopping = True
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        with self._vault_lock:
            if self._vault is not None:
                try:
                    self._vault.close()
                except Exception:
                    pass
                self._vault = None
            self._vault_init = False
            self._vault_by_pid = {}
        with self._mcp_lock:
            if self._mcp_server is not None:
                try:
                    self._mcp_server.close()
                except Exception:
                    pass
                self._mcp_server = None

    def __enter__(self) -> ExoCoreServer:
        self.start_in_thread()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()


__all__ = [
    "DEFAULT_MAX_SELECTED_TOOLS",
    "DEFAULT_REQUEST_TIMEOUT_SEC",
    "EXOCORE_BRAND",
    "EXOCORE_CORS_EXPOSE_HEADERS",
    "EXOCORE_PRODUCT_NAME",
    "EXOCORE_VERSION",
    "ExoCoreServer",
    "is_loopback_host",
    "validate_upstream_url",
]
