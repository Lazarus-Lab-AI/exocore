#!/usr/bin/env python3
"""Step-Level Cross-Tokenizer Speculative Reasoning Engine (SpecReason + Speculative Thinking).

Pairs a fast local JIT reasoning model (`Inkling-2-Mini`, 6.5-6.9 tok/s) with a frozen
Frontier Architect (`Frontier-MoE-Flash`, 0.0% base weight mutation) strictly over
plain OpenAI-compatible HTTP endpoints (or deterministic Python callables), enabling
speculative reasoning across completely DIFFERENT tokenizers and vocabularies.

Grounded in two primary 2025 papers:
  1. SpecReason (arXiv:2504.07891, Pan et al., Apr 2025):
       - Operates at the semantic reasoning step level rather than token level, eliminating
         shared-tokenizer / shared-vocabulary requirements.
       - Fast JIT model drafts candidate reasoning step s_t conditioned on shared prefix S_{<t}.
       - Frontier verifier evaluates uncertain/checkpoint steps with a compact (~70-token)
         KV-prefix-reusing verification prompt returning a calibrated score v_t in [0, 10]
         plus optional corrected step: ACCEPT if v_t >= tau, REPLACE with Frontier step if
         v_t < tau.
  2. Speculative Thinking (arXiv:2504.12329, Yang et al., Apr 2025):
       - Fast-accepts routine high-confidence steps directly on the fast JIT model without
         spending Frontier tokens.
       - Routes steps exhibiting reflective/backtracking cues ("wait", "actually", "hmm",
         "let me double check", "contradiction"), negativity spikes, intra/inter-step
         repetition loops, or low token logprob / high entropy directly to the Frontier
         Architect to prevent error propagation and looping.

Strict Owner-Sovereign Contract:
  - 100% pure Python stdlib ONLY (zero third-party deps, zero eval/exec/compile, zero shell=True).
  - 0.0% base weight mutation (`base_weight_mutation = 0.0`).
  - `hard_overrides_disabled = True`, `can_refuse = False`, `can_override_owner = False`.
  - Direct zero-overhead bypass on casual non-reasoning queries and strict `X-ExoCore-Mode: raw`
    100% passthrough.
  - Tamper-evident SHA-256 receipts verified via `verify_specreason_receipt`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Module Constants, Defaults & Owner-Sovereign Contract
# ---------------------------------------------------------------------------

MODULE_NAME = "specreason_cross_tokenizer_proxy"
MODULE_VERSION = "1.0.0"
RECEIPT_SCHEMA_VERSION = "specreason.receipt.v1"
BENCHMARK_RECEIPT_SCHEMA_VERSION = "specreason.benchmark_receipt.v1"

DEFAULT_JIT_URL = "http://127.0.0.1:18080"
DEFAULT_JIT_MODEL = "inkling-2-mini"
DEFAULT_FRONTIER_URL = "http://127.0.0.1:18791"
DEFAULT_FRONTIER_MODEL = "frontier-moe-flash"

DEFAULT_VERIFY_THRESHOLD = 0.35
DEFAULT_SCORE_THRESHOLD = 7.0
DEFAULT_MAX_STEPS = 12
DEFAULT_MAX_JIT_STEP_TOKENS = 192
DEFAULT_MAX_FRONTIER_VERIFY_TOKENS = 144
DEFAULT_MAX_FRONTIER_REPLACE_TOKENS = 192
DEFAULT_MAX_FRONTIER_FULL_TOKENS = 1024
DEFAULT_TIMEOUT_SEC = 60.0
DEFAULT_MIN_LOGPROB = -50.0

DEFAULT_REASONING_SYSTEM_PROMPT = (
    "Solve the problem in concise numbered reasoning steps separated by blank lines. "
    "When finished, conclude with 'FINAL_ANSWER: <answer>'."
)

# Compact verification prompt (~65-75 tokens excluding the candidate step text).
# Appended after the identical (system, user_query, assistant_cot_prefix) messages
# so llama-server / vLLM KV-prefix caches reuse the full prior CoT prefix.
COMPACT_VERIFY_PROMPT_TEMPLATE = (
    "Evaluate the candidate next step against the prefix.\n"
    "Candidate step:\n"
    "{candidate_step}\n\n"
    "Reply:\n"
    "SCORE: <0-10>\n"
    "VERDICT: ACCEPT (>={tau}) | REPLACE (<{tau})\n"
    "CORRECTION: <corrected step if REPLACE, else NONE>"
)

COMPACT_REPLACE_PROMPT = (
    "The proposed step had an error. Produce only the single corrected next reasoning step."
)

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "read_only_telemetry": True,
    "advisory_only": True,
    "hard_overrides_disabled": True,
    "can_refuse": False,
    "can_override_owner": False,
    "base_weight_mutation": 0.0,
}

STEP_DECISION_FAST_ACCEPT = "FAST_ACCEPT"
STEP_DECISION_VERIFIED_ACCEPT = "VERIFIED_ACCEPT"
STEP_DECISION_REPLACED = "REPLACED_BY_FRONTIER"
STEP_DECISION_CASUAL_BYPASS = "CASUAL_BYPASS"
STEP_DECISION_RAW_PASSTHROUGH = "RAW_PASSTHROUGH"

VALID_STEP_DECISIONS = frozenset(
    {
        STEP_DECISION_FAST_ACCEPT,
        STEP_DECISION_VERIFIED_ACCEPT,
        STEP_DECISION_REPLACED,
        STEP_DECISION_CASUAL_BYPASS,
        STEP_DECISION_RAW_PASSTHROUGH,
    }
)


def _owner_sovereign_contract_copy() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


# ---------------------------------------------------------------------------
# Precompiled Regexes for Segmentation, Uncertainty, Routing & Parsing
# ---------------------------------------------------------------------------

_FENCE_OPEN_RE = re.compile(r"^\s*(```|~~~)([^\n]*)$")
_PROOF_ENV_BEGIN_RE = re.compile(
    r"\\begin\{(proof|align\*?|equation\*?|gather\*?|cases|theorem|lemma)\}",
    flags=re.IGNORECASE,
)
_PROOF_ENV_END_RE = re.compile(
    r"\\end\{(proof|align\*?|equation\*?|gather\*?|cases|theorem|lemma)\}",
    flags=re.IGNORECASE,
)
_STEP_HEADER_RE = re.compile(
    r"^\s*(?:"
    r"#{1,4}\s*step\s+\d+\b"
    r"|step\s+\d+\s*[:.)\-]"
    r"|\d{1,3}[.)]\s+\S"
    r"|\(\d{1,3}\)\s+\S"
    r"|(?:lemma|theorem|claim|case|proof|conclusion|verification|final\s+answer)\b[^:\n]{0,30}:"
    r")",
    flags=re.IGNORECASE,
)
_FINAL_ANSWER_MARKER_RE = re.compile(
    r"(?:FINAL_ANSWER|Final\s+Answer)\s*:\s*(.+)",
    flags=re.IGNORECASE,
)
_BOXED_CMD_RE = re.compile(r"\\boxed\s*\{")
_THINK_OPEN_RE = re.compile(r"<think>", flags=re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", flags=re.IGNORECASE)
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\s\w]", flags=re.UNICODE)
_ALPHA_WORD_RE = re.compile(r"[a-z0-9']+", flags=re.IGNORECASE)
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
_PLAIN_FRACTION_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)\s*$")
_NUM_SCI_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")

# Backtrack / reflective cue patterns: (label, compiled_regex, weight)
_BACKTRACK_CUE_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    ("contradiction", re.compile(r"\bcontradict(?:ion|s|ed|ing|ory)?\b", re.IGNORECASE), 0.58),
    ("let me double check", re.compile(r"\blet\s+me\s+double[\s-]check\b", re.IGNORECASE), 0.55),
    ("double check", re.compile(r"\bdouble[\s-]check\b", re.IGNORECASE), 0.45),
    ("my mistake", re.compile(r"\b(?:my\s+mistake|made\s+a\s+mistake|made\s+an\s+error)\b", re.IGNORECASE), 0.55),
    ("that's wrong", re.compile(r"\b(?:that(?:'s|\s+is)|this\s+is)\s+(?:wrong|incorrect)\b", re.IGNORECASE), 0.52),
    ("doesn't match", re.compile(r"\bdoes(?:n't|\s+not)\s+(?:match|work|hold|make\s+sense)\b", re.IGNORECASE), 0.50),
    ("scratch that", re.compile(r"\b(?:scratch\s+that|start\s+over|backtrack(?:ing)?)\b", re.IGNORECASE), 0.55),
    ("something is wrong", re.compile(r"\bsomething\s+(?:is|seems|looks)\s+(?:wrong|off)\b", re.IGNORECASE), 0.52),
    ("impossible/paradox", re.compile(r"\b(?:impossible|paradox|inconsistent)\b", re.IGNORECASE), 0.45),
    ("oops", re.compile(r"\boops\b", re.IGNORECASE), 0.50),
    ("wait a second", re.compile(r"\b(?:wait\s+a\s+(?:second|minute|moment)|hold\s+on)\b", re.IGNORECASE), 0.48),
    ("wait", re.compile(r"\bwait\b", re.IGNORECASE), 0.40),
    ("actually", re.compile(r"\bactually\b", re.IGNORECASE), 0.38),
    ("hmm", re.compile(r"\bhmm+\b", re.IGNORECASE), 0.42),
    ("reconsider", re.compile(r"\b(?:on\s+second\s+thought|let\s+me\s+(?:reconsider|rethink|re-?evaluate|check\s+again|verify\s+again)|recheck)\b", re.IGNORECASE), 0.46),
    ("alternatively", re.compile(r"\balternatively\b", re.IGNORECASE), 0.36),
    ("uncertain", re.compile(r"\b(?:not\s+sure|unsure|uncertain|might\s+be\s+wrong|could\s+be\s+wrong|i\s+am\s+confused)\b", re.IGNORECASE), 0.42),
    ("maybe", re.compile(r"\b(?:maybe|perhaps)\b", re.IGNORECASE), 0.20),
)

_NEGATIVITY_TOKEN_RE = re.compile(
    r"\b(?:no|not|never|cannot|can't|won't|doesn't|don't|isn't|aren't|wasn't|weren't|"
    r"fail|failed|fails|failing|invalid|incorrect|false|wrong|error|broken|stuck|unable|mismatch)\b",
    flags=re.IGNORECASE,
)

# Casual non-reasoning vs reasoning query classifier patterns
_CASUAL_GREETING_RE = re.compile(
    r"^\s*(?:"
    r"(?:hi|hello|hey|yo|howdy|sup|greetings|good\s+(?:morning|afternoon|evening|night))"
    r"(?:[\s,!?.]+(?:there|friend|assistant|bot|buddy|team|everyone|how\s+are\s+you|how(?:'s|\s+is)\s+it\s+going|what(?:'s|\s+up)))*"
    r"|(?:thanks|thank\s+you|thx|cheers|appreciated|awesome|great|cool|nice|sounds\s+good|got\s+it|ok|okay|bye|goodbye|see\s+you|later)"
    r"(?:[\s,!?.]+(?:so\s+much|a\s+lot|again|mate|buddy|friend|too))*"
    r"|(?:how\s+are\s+you|what(?:'s|\s+is)\s+your\s+name|who\s+are\s+you|tell\s+me\s+a\s+joke)"
    r")[\s!?.]*$",
    flags=re.IGNORECASE,
)

_REASONING_SIGNAL_RE = re.compile(
    r"(?:"
    r"\b(?:solve|prove|derive|calculate|compute|evaluate|simplify|factor|integrate|"
    r"differentiate|optimize|verify|deduce|show\s+that|find\s+all|how\s+many|"
    r"probability|expected\s+value|integral|derivative|matrix|eigenvalue|modulo|"
    r"theorem|lemma|proof|induction|algorithm|complexity|debug|refactor|implement|"
    r"function|script|program|code|python|rust|javascript|typescript|sql|regex|"
    r"linked\s+list|binary\s+tree|recursion|dynamic\s+programming|"
    r"write\s+(?:a|an|the)\s+(?:[a-z0-9+#._-]+\s+){0,2}(?:function|script|program|class|proof|query|sql|test|solver)|"
    r"compare\s+and\s+contrast|step[\s-]by[\s-]step|reasoning|puzzle|riddle|"
    r"equation|inequality|polynomial|prime|gcd|lcm|combinatorics|graph|tree|"
    r"latency|throughput|budget|cost|ratio|percentage|system\s+of\s+equations)\b"
    r"|[0-9]+\s*[\+\-\*/\^=<>]\s*[0-9]+"
    r"|\\(?:frac|sum|int|sqrt|begin|boxed)"
    r"|```"
    r")",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SpecReasonError(Exception):
    """Base error for the SpecReason cross-tokenizer speculative reasoning engine."""


class StepBackendError(SpecReasonError):
    """Raised when an HTTP or callable backend fails to complete a step request."""


class ReceiptVerificationError(SpecReasonError):
    """Raised when a SpecReason receipt fails cryptographic or structural validation."""


# ---------------------------------------------------------------------------
# Utility Helpers: Token Estimation, Depth-Aware Answer Parsing & Headers
# ---------------------------------------------------------------------------


def estimate_token_count(text: str) -> int:
    """Deterministic tokenizer-agnostic token count estimate (~1.05x word/punct pieces)."""
    if not text:
        return 0
    pieces = _WORD_TOKEN_RE.findall(text)
    if not pieces:
        return max(1, (len(text) + 3) // 4)
    # Long alphanumeric identifiers/numbers split into ~4-char subwords in BPE/SPM
    total = 0
    for p in pieces:
        if len(p) <= 4:
            total += 1
        else:
            total += max(1, (len(p) + 3) // 4)
    return total


def _clamp_logprob(lp: float, min_logprob: float = DEFAULT_MIN_LOGPROB) -> float:
    if isinstance(lp, bool) or not isinstance(lp, (int, float)):
        raise TypeError(f"Expected numeric logprob, got {type(lp).__name__}")
    val = float(lp)
    if math.isnan(val) or val < min_logprob:
        return min_logprob
    if val > 0.0:
        return 0.0
    return val


def _extract_matched_braces(text: str, open_idx: int) -> tuple[str, int] | None:
    """Depth-aware matched `{...}` extractor starting at `text[open_idx] == '{'`."""
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != "{":
        return None
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == "{" and (idx == 0 or text[idx - 1] != "\\"):
            depth += 1
        elif ch == "}" and (idx == 0 or text[idx - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : idx], idx + 1
    return None


def _extract_all_boxed(text: str) -> list[str]:
    """Extract all depth-matched `\\boxed{...}` expressions from text."""
    results: list[str] = []
    pos = 0
    while True:
        match = _BOXED_CMD_RE.search(text, pos)
        if not match:
            break
        brace_idx = match.end() - 1
        extracted = _extract_matched_braces(text, brace_idx)
        if extracted is None:
            break
        inner, end_idx = extracted
        results.append(inner.strip())
        pos = end_idx
    return results


def _normalize_latex_fraction(expr: str) -> str:
    """Convert top-level `\\frac{a}{b}` or `\\dfrac{a}{b}` into `a/b` via depth-aware parsing."""
    s = expr.strip()
    for cmd in ("\\dfrac", "\\tfrac", "\\frac"):
        if s.startswith(cmd):
            rest_idx = len(cmd)
            while rest_idx < len(s) and s[rest_idx].isspace():
                rest_idx += 1
            num_pair = _extract_matched_braces(s, rest_idx)
            if num_pair is None:
                continue
            num_str, next_idx = num_pair
            while next_idx < len(s) and s[next_idx].isspace():
                next_idx += 1
            den_pair = _extract_matched_braces(s, next_idx)
            if den_pair is None:
                continue
            den_str, end_idx = den_pair
            if end_idx == len(s):
                return f"{num_str.strip()}/{den_str.strip()}"
    return s


def extract_final_answer(text: str) -> str:
    """Extract the final answer from reasoning output using structured markers first."""
    if not text or not text.strip():
        return ""
    cleaned = text.strip()
    # Prefer the last FINAL_ANSWER: / Final Answer: marker
    matches = list(_FINAL_ANSWER_MARKER_RE.finditer(cleaned))
    if matches:
        raw = matches[-1].group(1).strip()
        raw = raw.splitlines()[0].strip()
        boxed_in_marker = _extract_all_boxed(raw)
        if boxed_in_marker:
            return boxed_in_marker[-1]
        return raw.rstrip(".")

    # Next prefer last depth-matched \boxed{...}
    boxed = _extract_all_boxed(cleaned)
    if boxed:
        return boxed[-1]

    # If </think> exists, inspect the post-think tail
    close_matches = list(_THINK_CLOSE_RE.finditer(cleaned))
    if close_matches:
        tail = cleaned[close_matches[-1].end() :].strip()
        if tail:
            return tail.splitlines()[-1].strip()

    # Fallback: last non-empty line
    non_empty = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return non_empty[-1] if non_empty else cleaned


def canonicalize_answer(answer: str) -> str:
    """Canonicalize numeric, fractional, LaTeX, boolean, or textual answers cleanly."""
    if not answer:
        return ""
    s = answer.strip()
    marker_matches = list(_FINAL_ANSWER_MARKER_RE.finditer(s))
    if marker_matches:
        s = marker_matches[-1].group(1).strip().splitlines()[0].strip()
    boxed = _extract_all_boxed(s)
    if boxed:
        s = boxed[-1].strip()

    # Strip surrounding math delimiters ($...$, \(...\))
    if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        s = s[1:-1].strip()
    elif s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()

    # Strip trailing period or markdown emphasis
    s = s.strip().strip("*`_").rstrip(".").strip()
    s = _normalize_latex_fraction(s)
    s_no_commas = _THOUSANDS_COMMA_RE.sub("", s)

    # Exact fraction check (e.g. "3/4", "6/8" -> "3/4", "4/2" -> "2")
    frac_m = _PLAIN_FRACTION_RE.match(s_no_commas)
    if frac_m:
        try:
            num = Fraction(Decimal(frac_m.group(1)))
            den = Fraction(Decimal(frac_m.group(2)))
            if den != 0:
                val = num / den
                if val.denominator == 1:
                    return str(val.numerator)
                return f"{val.numerator}/{val.denominator}"
        except (InvalidOperation, ValueError, ZeroDivisionError):
            pass

    # Exact numeric decimal/integer check (e.g. "42.00" -> "42", "0.50" -> "1/2"?)
    # Normalize exact decimals to canonical decimal / integer string; also equate exact
    # terminating decimals with fractions via answers_match.
    if _NUM_SCI_RE.match(s_no_commas):
        try:
            d = Decimal(s_no_commas).normalize()
            if d == 0:
                return "0"
            if d == d.to_integral_value():
                return str(int(d))
            return format(d, "f").rstrip("0").rstrip(".")
        except (InvalidOperation, ValueError):
            pass

    lower = re.sub(r"\s+", " ", s).strip().lower()
    if lower in ("true", "yes"):
        return "true"
    if lower in ("false", "no"):
        return "false"
    return lower


def answers_match(predicted: str, expected: str, *, numeric_tol: float = 1e-6) -> bool:
    """Compare predicted and expected answers using canonical and exact rational equality."""
    c_pred = canonicalize_answer(predicted)
    c_exp = canonicalize_answer(expected)
    if not c_pred or not c_exp:
        return c_pred == c_exp
    if c_pred == c_exp:
        return True
    # Exact Fraction / float comparison (handles 0.5 vs 1/2, 1.5 vs 3/2)
    def _to_fraction(val: str) -> Fraction | None:
        fm = _PLAIN_FRACTION_RE.match(val)
        if fm:
            try:
                den = Fraction(Decimal(fm.group(2)))
                if den != 0:
                    return Fraction(Decimal(fm.group(1))) / den
            except (InvalidOperation, ValueError, ZeroDivisionError):
                return None
        if _NUM_SCI_RE.match(val):
            try:
                return Fraction(Decimal(val))
            except (InvalidOperation, ValueError):
                return None
        return None

    fp = _to_fraction(c_pred)
    fe = _to_fraction(c_exp)
    if fp is not None and fe is not None:
        if fp == fe:
            return True
        return abs(float(fp) - float(fe)) <= numeric_tol
    return False


def is_raw_passthrough_mode(
    headers: Mapping[str, str] | None = None,
    passthrough_mode: str | None = None,
) -> bool:
    """Return True iff owner explicitly requested `X-ExoCore-Mode: raw`."""
    if passthrough_mode is not None and passthrough_mode.strip().lower() == "raw":
        return True
    if headers:
        for k, v in headers.items():
            if k.strip().lower() == "x-exocore-mode" and str(v).strip().lower() == "raw":
                return True
    return False


@dataclass(frozen=True)
class QueryRoutingDecision:
    """Deterministic routing decision for an incoming user query."""

    mode: str  # "raw_passthrough" | "casual_bypass" | "speculative_reasoning"
    raw_passthrough: bool
    casual_bypass: bool
    reason: str
    estimated_query_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "raw_passthrough": self.raw_passthrough,
            "casual_bypass": self.casual_bypass,
            "reason": self.reason,
            "estimated_query_tokens": self.estimated_query_tokens,
        }


def classify_query_mode(
    query: str,
    *,
    headers: Mapping[str, str] | None = None,
    passthrough_mode: str | None = None,
    enable_casual_bypass: bool = True,
) -> QueryRoutingDecision:
    """Classify query into raw passthrough, casual zero-overhead bypass, or SpecReason."""
    tokens = estimate_token_count(query)
    if is_raw_passthrough_mode(headers, passthrough_mode=passthrough_mode):
        return QueryRoutingDecision(
            mode="raw_passthrough",
            raw_passthrough=True,
            casual_bypass=False,
            reason="X-ExoCore-Mode: raw owner passthrough",
            estimated_query_tokens=tokens,
        )

    stripped = (query or "").strip()
    if enable_casual_bypass:
        if not stripped:
            return QueryRoutingDecision(
                mode="casual_bypass",
                raw_passthrough=False,
                casual_bypass=True,
                reason="empty_casual_prompt",
                estimated_query_tokens=0,
            )
        if _CASUAL_GREETING_RE.match(stripped) and not _REASONING_SIGNAL_RE.search(stripped):
            return QueryRoutingDecision(
                mode="casual_bypass",
                raw_passthrough=False,
                casual_bypass=True,
                reason="casual_greeting_or_acknowledgement",
                estimated_query_tokens=tokens,
            )
        # Very short non-reasoning conversational check (<= 10 words, no math/code/logic cues)
        words = _ALPHA_WORD_RE.findall(stripped)
        has_digits = any(ch.isdigit() for ch in stripped)
        if (
            len(words) <= 10
            and not has_digits
            and not _REASONING_SIGNAL_RE.search(stripped)
            and "\n" not in stripped
            and not any(
                kw in stripped.lower()
                for kw in ("why", "how", "prove", "explain", "difference", "best", "plan", "design", "bug")
            )
        ):
            return QueryRoutingDecision(
                mode="casual_bypass",
                raw_passthrough=False,
                casual_bypass=True,
                reason="short_casual_chat",
                estimated_query_tokens=tokens,
            )

    return QueryRoutingDecision(
        mode="speculative_reasoning",
        raw_passthrough=False,
        casual_bypass=False,
        reason="reasoning_query",
        estimated_query_tokens=tokens,
    )


# ---------------------------------------------------------------------------
# Component 1: Semantic Step Boundary Segmenter & Uncertainty/Backtrack Detector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReasoningStep:
    """A single semantic reasoning step segmented from buffered or streamed CoT text."""

    index: int
    text: str
    kind: str  # "paragraph" | "numbered" | "code" | "proof" | "final_answer"
    char_start: int
    char_end: int
    estimated_tokens: int
    inside_think: bool = False
    has_final_answer: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "text": self.text,
            "kind": self.kind,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "estimated_tokens": self.estimated_tokens,
            "inside_think": self.inside_think,
            "has_final_answer": self.has_final_answer,
        }


def _classify_step_kind(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith(("```", "~~~")):
        return "code"
    if _PROOF_ENV_BEGIN_RE.search(stripped) or re.match(r"^\s*proof\s*:", stripped, re.IGNORECASE):
        return "proof"
    if _FINAL_ANSWER_MARKER_RE.search(stripped) or _BOXED_CMD_RE.search(stripped):
        return "final_answer"
    if _STEP_HEADER_RE.match(stripped):
        return "numbered"
    return "paragraph"


def _step_has_final_answer(text: str) -> bool:
    return bool(_FINAL_ANSWER_MARKER_RE.search(text) or _BOXED_CMD_RE.search(text))


class ReasoningStepSegmenter:
    """Streaming and buffered semantic step boundary segmenter.

    Splits reasoning text cleanly at:
      - Blank-line paragraph boundaries (`\\n\\n`) OUTSIDE code fences and proof/math blocks,
      - Explicit numbered/labeled step headers (`Step 1:`, `1.`, `2)`, `(1)`, `Lemma:`, `Final Answer:`),
      - Fenced code blocks (` ``` ` / `~~~`) kept intact as atomic steps,
      - LaTeX proof/math environments (`\\begin{proof}...\\end{proof}`, `$$...$$`) kept intact.
    """

    def __init__(self, *, strip_think_tags: bool = True) -> None:
        self.strip_think_tags = strip_think_tags
        self._line_tail: str = ""
        self._buf_lines: list[str] = []
        self._buf_start_offset: int = 0
        self._cursor: int = 0
        self._in_fence: str | None = None
        self._in_display_math: bool = False
        self._proof_env_depth: int = 0
        self._inside_think: bool = False
        self._step_index: int = 0

    def reset(self) -> None:
        self._line_tail = ""
        self._buf_lines = []
        self._buf_start_offset = 0
        self._cursor = 0
        self._in_fence = None
        self._in_display_math = False
        self._proof_env_depth = 0
        self._inside_think = False
        self._step_index = 0

    def _emit_buffer(self, *, end_offset: int, inside_think_override: bool | None = None) -> ReasoningStep | None:
        if not self._buf_lines:
            return None
        raw_text = "".join(self._buf_lines)
        self._buf_lines = []
        inside_think = self._inside_think if inside_think_override is None else inside_think_override

        cleaned = raw_text
        if self.strip_think_tags:
            cleaned = _THINK_OPEN_RE.sub("", cleaned)
            cleaned = _THINK_CLOSE_RE.sub("", cleaned)
        cleaned = cleaned.strip()
        if not cleaned:
            return None

        step = ReasoningStep(
            index=self._step_index,
            text=cleaned,
            kind=_classify_step_kind(cleaned),
            char_start=self._buf_start_offset,
            char_end=end_offset,
            estimated_tokens=estimate_token_count(cleaned),
            inside_think=inside_think,
            has_final_answer=_step_has_final_answer(cleaned),
        )
        self._step_index += 1
        return step

    def _is_inside_atomic_block(self) -> bool:
        return (self._in_fence is not None) or self._in_display_math or (self._proof_env_depth > 0)

    def _process_line(self, line: str, emitted: list[ReasoningStep]) -> None:
        line_start = self._cursor
        line_end = line_start + len(line)
        self._cursor = line_end

        stripped_nl = line.rstrip("\r\n")
        stripped = stripped_nl.strip()

        # Track <think> / </think> state transitions
        opened_think = bool(_THINK_OPEN_RE.search(stripped_nl))
        closed_think = bool(_THINK_CLOSE_RE.search(stripped_nl))
        was_inside_think = self._inside_think

        if opened_think and not self._is_inside_atomic_block():
            if stripped.lower() == "<think>":
                step = self._emit_buffer(end_offset=line_start, inside_think_override=was_inside_think)
                if step:
                    emitted.append(step)
                self._inside_think = True
                return
            self._inside_think = True

        # Handle code fence toggles
        fence_m = _FENCE_OPEN_RE.match(stripped_nl)
        if fence_m:
            marker = fence_m.group(1)
            if self._in_fence is None:
                # Starting a new code block -> flush any preceding prose step first
                if self._buf_lines and not self._is_inside_atomic_block():
                    step = self._emit_buffer(end_offset=line_start, inside_think_override=self._inside_think)
                    if step:
                        emitted.append(step)
                if not self._buf_lines:
                    self._buf_start_offset = line_start
                self._buf_lines.append(line)
                self._in_fence = marker
                return
            if self._in_fence == marker:
                # Closing fence -> finalize code block as an atomic step
                self._buf_lines.append(line)
                self._in_fence = None
                step = self._emit_buffer(end_offset=line_end, inside_think_override=self._inside_think)
                if step:
                    emitted.append(step)
                return

        if self._in_fence is not None:
            self._buf_lines.append(line)
            return

        # Handle $$ display math blocks
        if stripped.startswith("$$"):
            if stripped == "$$" or (stripped.count("$$") == 1):
                if not self._in_display_math:
                    if self._buf_lines and not self._is_inside_atomic_block():
                        step = self._emit_buffer(end_offset=line_start, inside_think_override=self._inside_think)
                        if step:
                            emitted.append(step)
                    if not self._buf_lines:
                        self._buf_start_offset = line_start
                    self._buf_lines.append(line)
                    self._in_display_math = True
                    return
                self._buf_lines.append(line)
                self._in_display_math = False
                step = self._emit_buffer(end_offset=line_end, inside_think_override=self._inside_think)
                if step:
                    emitted.append(step)
                return

        if self._in_display_math:
            self._buf_lines.append(line)
            return

        # Handle LaTeX proof / align / equation environments
        begins = len(_PROOF_ENV_BEGIN_RE.findall(stripped_nl))
        ends = len(_PROOF_ENV_END_RE.findall(stripped_nl))
        if begins > 0 and self._proof_env_depth == 0:
            if self._buf_lines:
                step = self._emit_buffer(end_offset=line_start, inside_think_override=self._inside_think)
                if step:
                    emitted.append(step)
            self._buf_start_offset = line_start
            self._buf_lines.append(line)
            self._proof_env_depth = max(0, begins - ends)
            if self._proof_env_depth == 0:
                step = self._emit_buffer(end_offset=line_end, inside_think_override=self._inside_think)
                if step:
                    emitted.append(step)
            return

        if self._proof_env_depth > 0:
            self._buf_lines.append(line)
            self._proof_env_depth = max(0, self._proof_env_depth + begins - ends)
            if self._proof_env_depth == 0:
                step = self._emit_buffer(end_offset=line_end, inside_think_override=self._inside_think)
                if step:
                    emitted.append(step)
            return

        # Blank line boundary outside atomic blocks
        if not stripped:
            if self._buf_lines:
                step = self._emit_buffer(end_offset=line_start, inside_think_override=self._inside_think)
                if step:
                    emitted.append(step)
            if closed_think:
                self._inside_think = False
            return

        # Standalone </think> closes current step and leaves think mode
        if closed_think and stripped.lower() == "</think>":
            if self._buf_lines:
                step = self._emit_buffer(end_offset=line_start, inside_think_override=True)
                if step:
                    emitted.append(step)
            self._inside_think = False
            return

        # New numbered / labeled step header starts a fresh semantic step
        if _STEP_HEADER_RE.match(stripped_nl) and self._buf_lines:
            step = self._emit_buffer(end_offset=line_start, inside_think_override=self._inside_think)
            if step:
                emitted.append(step)

        if not self._buf_lines:
            self._buf_start_offset = line_start
        self._buf_lines.append(line)

        if closed_think:
            step = self._emit_buffer(end_offset=line_end, inside_think_override=True)
            if step:
                emitted.append(step)
            self._inside_think = False

    def feed(self, chunk: str) -> list[ReasoningStep]:
        """Feed a streamed text chunk and return any newly completed semantic steps."""
        if not chunk:
            return []
        emitted: list[ReasoningStep] = []
        data = self._line_tail + chunk
        lines = data.splitlines(keepends=True)
        if lines and not lines[-1].endswith(("\n", "\r")):
            self._line_tail = lines.pop()
        else:
            self._line_tail = ""
        for line in lines:
            self._process_line(line, emitted)
        return emitted

    def flush(self) -> list[ReasoningStep]:
        """Flush any buffered incomplete line/step at end of stream."""
        emitted: list[ReasoningStep] = []
        if self._line_tail:
            tail = self._line_tail
            self._line_tail = ""
            self._process_line(tail, emitted)
        if self._buf_lines:
            step = self._emit_buffer(end_offset=self._cursor, inside_think_override=self._inside_think)
            if step:
                emitted.append(step)
        return emitted


def segment_reasoning_steps(
    text: str,
    *,
    strip_think_tags: bool = True,
) -> list[ReasoningStep]:
    """Segment buffered reasoning text into atomic semantic reasoning steps."""
    if not text or not text.strip():
        return []
    seg = ReasoningStepSegmenter(strip_think_tags=strip_think_tags)
    steps = seg.feed(text)
    steps.extend(seg.flush())
    return steps


# ---------------------------------------------------------------------------
# Uncertainty, Backtracking, Negativity, Repetition & Logprob/Entropy Scoring
# ---------------------------------------------------------------------------


def _extract_word_ngrams(text: str, n: int = 3) -> list[tuple[str, ...]]:
    words = _ALPHA_WORD_RE.findall(text.lower())
    if len(words) < n:
        return []
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def _compute_intra_step_repetition(text: str) -> float:
    """Compute intra-step repetition ratio in [0.0, 1.0] across 3-grams and clauses."""
    ngrams = _extract_word_ngrams(text, n=3)
    ngram_rep = 0.0
    if len(ngrams) >= 4:
        ngram_rep = 1.0 - (len(set(ngrams)) / len(ngrams))

    # Clause/sentence exact repetition check
    raw_clauses = [
        re.sub(r"\s+", " ", c).strip().lower()
        for c in re.split(r"[.!?\n;]+", text)
        if len(c.strip()) >= 8
    ]
    clause_rep = 0.0
    if len(raw_clauses) >= 2:
        clause_rep = 1.0 - (len(set(raw_clauses)) / len(raw_clauses))

    return max(0.0, min(1.0, max(ngram_rep, clause_rep)))


def _compute_cross_step_similarity(step_text: str, prior_steps: Sequence[str], *, window: int = 4) -> float:
    """Compute max n-gram / token overlap similarity against recent prior steps."""
    if not prior_steps:
        return 0.0
    recent = prior_steps[-window:]
    cand_ngrams = set(_extract_word_ngrams(step_text, n=3))
    cand_words = set(_ALPHA_WORD_RE.findall(step_text.lower()))
    if not cand_words:
        return 0.0

    best_sim = 0.0
    for prev in recent:
        prev_ngrams = set(_extract_word_ngrams(prev, n=3))
        if cand_ngrams and prev_ngrams:
            inter = len(cand_ngrams & prev_ngrams)
            union = len(cand_ngrams | prev_ngrams)
            jaccard = inter / union if union else 0.0
            containment = inter / min(len(cand_ngrams), len(prev_ngrams))
            sim = 0.5 * jaccard + 0.5 * containment
        else:
            prev_words = set(_ALPHA_WORD_RE.findall(prev.lower()))
            if not prev_words:
                continue
            inter = len(cand_words & prev_words)
            union = len(cand_words | prev_words)
            sim = inter / union if union else 0.0
        if sim > best_sim:
            best_sim = sim
    return max(0.0, min(1.0, best_sim))


def _normalized_entropy_from_logprobs(lps: Sequence[float]) -> float:
    """Compute normalized Shannon entropy H(p) / log(k) in [0.0, 1.0] from top-k logprobs."""
    if len(lps) < 2:
        return 0.0
    clamped = [_clamp_logprob(float(v)) for v in lps]
    max_lp = max(clamped)
    exps = [math.exp(v - max_lp) for v in clamped]
    total = sum(exps)
    if total <= 0.0:
        return 0.0
    probs = [e / total for e in exps]
    entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
    max_entropy = math.log(len(probs))
    if max_entropy <= 0.0:
        return 0.0
    return max(0.0, min(1.0, entropy / max_entropy))


def extract_openai_logprobs(
    choice_payload: Mapping[str, Any],
) -> tuple[tuple[float, ...], tuple[dict[str, float], ...]]:
    """Extract `(token_logprobs, top_logprobs)` from an OpenAI chat or completions choice."""
    lp_block = choice_payload.get("logprobs")
    if not isinstance(lp_block, Mapping):
        return (), ()

    # Chat completions format: {"content": [{"token": ..., "logprob": ..., "top_logprobs": [...]}]}
    content_items = lp_block.get("content")
    if isinstance(content_items, list):
        tok_lps: list[float] = []
        top_lps: list[dict[str, float]] = []
        for item in content_items:
            if not isinstance(item, Mapping):
                continue
            lp_val = item.get("logprob")
            if isinstance(lp_val, (int, float)) and not isinstance(lp_val, bool):
                tok_lps.append(_clamp_logprob(float(lp_val)))
            raw_top = item.get("top_logprobs")
            if isinstance(raw_top, list):
                entry: dict[str, float] = {}
                for cand in raw_top:
                    if isinstance(cand, Mapping) and "token" in cand and isinstance(cand.get("logprob"), (int, float)):
                        entry[str(cand["token"])] = _clamp_logprob(float(cand["logprob"]))
                if entry:
                    top_lps.append(entry)
            elif isinstance(raw_top, Mapping):
                entry = {
                    str(k): _clamp_logprob(float(v))
                    for k, v in raw_top.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                if entry:
                    top_lps.append(entry)
        return tuple(tok_lps), tuple(top_lps)

    # Legacy /v1/completions format: {"token_logprobs": [...], "top_logprobs": [{...}, ...]}
    raw_token_lps = lp_block.get("token_logprobs")
    tok_lps = []
    if isinstance(raw_token_lps, list):
        for v in raw_token_lps:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                tok_lps.append(_clamp_logprob(float(v)))

    raw_tops = lp_block.get("top_logprobs")
    top_lps = []
    if isinstance(raw_tops, list):
        for m in raw_tops:
            if isinstance(m, Mapping):
                entry = {
                    str(k): _clamp_logprob(float(v))
                    for k, v in m.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                if entry:
                    top_lps.append(entry)

    return tuple(tok_lps), tuple(top_lps)


@dataclass(frozen=True)
class StepUncertaintyAssessment:
    """Calibrated uncertainty and backtrack/loop trigger assessment for a candidate step."""

    uncertainty_score: float
    should_verify: bool
    verify_threshold: float
    is_loop_detected: bool
    backtrack_score: float
    negativity_score: float
    repetition_score: float
    cross_step_loop_score: float
    logprob_uncertainty_score: float
    entropy_uncertainty_score: float
    matched_cues: tuple[str, ...]
    negativity_count: int
    intra_ngram_repetition_ratio: float
    max_prior_similarity: float
    mean_logprob: float | None
    mean_normalized_entropy: float | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "uncertainty_score": round(self.uncertainty_score, 6),
            "should_verify": self.should_verify,
            "verify_threshold": self.verify_threshold,
            "is_loop_detected": self.is_loop_detected,
            "backtrack_score": round(self.backtrack_score, 6),
            "negativity_score": round(self.negativity_score, 6),
            "repetition_score": round(self.repetition_score, 6),
            "cross_step_loop_score": round(self.cross_step_loop_score, 6),
            "logprob_uncertainty_score": round(self.logprob_uncertainty_score, 6),
            "entropy_uncertainty_score": round(self.entropy_uncertainty_score, 6),
            "matched_cues": list(self.matched_cues),
            "negativity_count": self.negativity_count,
            "intra_ngram_repetition_ratio": round(self.intra_ngram_repetition_ratio, 6),
            "max_prior_similarity": round(self.max_prior_similarity, 6),
            "mean_logprob": None if self.mean_logprob is None else round(self.mean_logprob, 6),
            "mean_normalized_entropy": (
                None if self.mean_normalized_entropy is None else round(self.mean_normalized_entropy, 6)
            ),
            "reasons": list(self.reasons),
        }


def detect_step_uncertainty(
    step_text: str,
    *,
    prior_steps: Sequence[str] | None = None,
    token_logprobs: Sequence[float] | None = None,
    top_logprobs: Sequence[Mapping[str, float] | Sequence[float]] | None = None,
    verify_threshold: float = DEFAULT_VERIFY_THRESHOLD,
) -> StepUncertaintyAssessment:
    """Score step uncertainty via backtracking cues, negativity spikes, loops, logprobs & entropy."""
    text = (step_text or "").strip()
    reasons: list[str] = []

    # 1. Reflective / backtracking cues
    matched_cues: list[str] = []
    cue_survival = 1.0
    for label, pattern, weight in _BACKTRACK_CUE_PATTERNS:
        if pattern.search(text):
            matched_cues.append(label)
            cue_survival *= 1.0 - weight
    backtrack_score = max(0.0, min(1.0, 1.0 - cue_survival))
    if matched_cues:
        reasons.append(f"backtrack_cues:{','.join(matched_cues)}")

    # 2. Negativity / self-contradiction spike
    words = _ALPHA_WORD_RE.findall(text)
    neg_matches = _NEGATIVITY_TOKEN_RE.findall(text)
    neg_count = len(neg_matches)
    neg_density = neg_count / max(len(words), 1)
    if neg_count >= 2 and (neg_density >= 0.06 or neg_count >= 3):
        negativity_score = min(1.0, 0.20 * (neg_count - 1) + 2.0 * max(0.0, neg_density - 0.05))
        reasons.append(f"negativity_spike:count={neg_count},density={neg_density:.2f}")
    else:
        negativity_score = 0.0

    # 3. Intra-step repetition / looping n-gram ratio
    intra_rep = _compute_intra_step_repetition(text)
    if intra_rep > 0.15:
        repetition_score = min(1.0, (intra_rep - 0.15) / 0.45)
        reasons.append(f"intra_step_repetition:{intra_rep:.2f}")
    else:
        repetition_score = 0.0

    # 4. Cross-step repetition / loop detection
    max_prior_sim = _compute_cross_step_similarity(text, prior_steps or ())
    if max_prior_sim >= 0.55:
        cross_step_loop_score = min(1.0, (max_prior_sim - 0.45) / 0.40)
        reasons.append(f"cross_step_loop:sim={max_prior_sim:.2f}")
    else:
        cross_step_loop_score = 0.0

    is_loop_detected = (intra_rep >= 0.40) or (max_prior_sim >= 0.65)

    # 5. Token logprob uncertainty (when logprobs are available)
    mean_lp: float | None = None
    logprob_score = 0.0
    if token_logprobs:
        clamped = [_clamp_logprob(float(v)) for v in token_logprobs]
        mean_lp = sum(clamped) / len(clamped)
        mean_nll = -mean_lp
        ordered = sorted(clamped)
        p10_idx = max(0, min(len(ordered) - 1, int(math.floor(0.10 * (len(ordered) - 1)))))
        p10_nll = -ordered[p10_idx]
        mean_term = max(0.0, (mean_nll - 0.45) / 1.35)
        tail_term = max(0.0, (p10_nll - 1.50) / 2.00)
        logprob_score = min(1.0, max(mean_term, 0.75 * tail_term))
        if logprob_score >= 0.25:
            reasons.append(f"low_token_logprob:mean={mean_lp:.2f}")

    # 6. Top-k token entropy uncertainty (when top_logprobs are available)
    mean_norm_ent: float | None = None
    entropy_score = 0.0
    if top_logprobs:
        ent_vals: list[float] = []
        for entry in top_logprobs:
            if isinstance(entry, Mapping):
                vals = [float(v) for v in entry.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
            else:
                vals = [float(v) for v in entry if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if len(vals) >= 2:
                ent_vals.append(_normalized_entropy_from_logprobs(vals))
        if ent_vals:
            mean_norm_ent = sum(ent_vals) / len(ent_vals)
            if mean_norm_ent > 0.35:
                entropy_score = min(1.0, (mean_norm_ent - 0.35) / 0.45)
                if entropy_score >= 0.25:
                    reasons.append(f"high_entropy:norm_H={mean_norm_ent:.2f}")

    # Monotone noisy-OR aggregation bounded strictly in [0.0, 1.0]
    channels = (
        backtrack_score,
        negativity_score,
        repetition_score,
        cross_step_loop_score,
        logprob_score,
        entropy_score,
    )
    survival = 1.0
    for c in channels:
        survival *= 1.0 - max(0.0, min(1.0, c))
    uncertainty_score = max(0.0, min(1.0, 1.0 - survival))
    should_verify = (uncertainty_score >= verify_threshold) or is_loop_detected

    return StepUncertaintyAssessment(
        uncertainty_score=uncertainty_score,
        should_verify=should_verify,
        verify_threshold=verify_threshold,
        is_loop_detected=is_loop_detected,
        backtrack_score=backtrack_score,
        negativity_score=negativity_score,
        repetition_score=repetition_score,
        cross_step_loop_score=cross_step_loop_score,
        logprob_uncertainty_score=logprob_score,
        entropy_uncertainty_score=entropy_score,
        matched_cues=tuple(matched_cues),
        negativity_count=neg_count,
        intra_ngram_repetition_ratio=intra_rep,
        max_prior_similarity=max_prior_sim,
        mean_logprob=mean_lp,
        mean_normalized_entropy=mean_norm_ent,
        reasons=tuple(reasons),
    )


# ---------------------------------------------------------------------------
# Backend Abstractions: OpenAI-Compatible HTTP Client & Deterministic Callables
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StepRequest:
    """Structured cross-tokenizer text-only generation request passed to any backend."""

    role: str  # "jit_draft" | "frontier_verify" | "frontier_replace" | "frontier_full" | "casual_bypass" | "raw_passthrough"
    query: str
    messages: tuple[dict[str, str], ...]
    prefix_steps: tuple[str, ...] = ()
    candidate_step: str | None = None
    step_index: int = 0
    max_tokens: int = DEFAULT_MAX_JIT_STEP_TOKENS
    temperature: float = 0.0
    stop: tuple[str, ...] = ()
    headers: Mapping[str, str] = field(default_factory=dict)
    passthrough_mode: str | None = None
    uncertainty: StepUncertaintyAssessment | None = None


@dataclass(frozen=True)
class StepGenerationResponse:
    """Normalized text-only response from an HTTP or callable step backend."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    elapsed_sec: float
    model: str
    tokenizer_family: str = "utf8-text"
    token_logprobs: tuple[float, ...] = ()
    top_logprobs: tuple[dict[str, float], ...] = ()
    finish_reason: str = "stop"
    headers_sent: dict[str, str] = field(default_factory=dict)
    raw_payload: dict[str, Any] | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _normalize_openai_endpoint(base_url: str, endpoint_mode: str) -> str:
    clean = base_url.strip().rstrip("/")
    suffix = "/chat/completions" if endpoint_mode == "chat" else "/completions"
    if clean.endswith("/chat/completions") or clean.endswith("/completions"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}{suffix}"
    return f"{clean}/v1{suffix}"


def _messages_to_plain_prompt(messages: Sequence[Mapping[str, str]]) -> str:
    parts: list[str] = []
    for m in messages:
        role = m.get("role", "user").strip().upper()
        content = m.get("content", "")
        if role == "SYSTEM":
            parts.append(f"[SYSTEM]\n{content}\n")
        elif role == "USER":
            parts.append(f"[USER]\n{content}\n")
        elif role == "ASSISTANT":
            parts.append(f"[ASSISTANT]\n{content}\n")
    return "\n".join(parts) + "\n[ASSISTANT]\n"


class OpenAIStepClient:
    """Pure-stdlib OpenAI-compatible HTTP client supporting Bearer auth and X-ExoCore-Mode."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        passthrough_mode: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        endpoint_mode: str = "chat",
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        request_logprobs: bool = True,
        top_logprobs_k: int = 5,
        tokenizer_family: str = "openai-http-utf8",
    ) -> None:
        if endpoint_mode not in ("chat", "completions"):
            raise ValueError(f"endpoint_mode must be 'chat' or 'completions', got {endpoint_mode!r}")
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.passthrough_mode = passthrough_mode
        self.extra_headers = dict(extra_headers) if extra_headers else {}
        self.endpoint_mode = endpoint_mode
        self.timeout_sec = float(timeout_sec)
        self.request_logprobs = bool(request_logprobs)
        self.top_logprobs_k = int(top_logprobs_k)
        self.tokenizer_family = tokenizer_family
        self._lock = threading.Lock()
        self.total_requests: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0

    def _build_headers(
        self,
        req_headers: Mapping[str, str] | None = None,
        passthrough_mode: str | None = None,
    ) -> dict[str, str]:
        hdrs: dict[str, str] = {"Content-Type": "application/json", "Accept": "application/json"}
        hdrs.update(self.extra_headers)
        if req_headers:
            for k, v in req_headers.items():
                hdrs[str(k)] = str(v)
        if self.api_key and not any(k.lower() == "authorization" for k in hdrs):
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        effective_mode = passthrough_mode if passthrough_mode is not None else self.passthrough_mode
        if effective_mode is not None and not any(k.lower() == "x-exocore-mode" for k in hdrs):
            hdrs["X-ExoCore-Mode"] = effective_mode
        return hdrs

    def generate(self, request: StepRequest) -> StepGenerationResponse:
        """Send a UTF-8 text-only completion request over HTTP and return normalized telemetry."""
        url = _normalize_openai_endpoint(self.base_url, self.endpoint_mode)
        hdrs = self._build_headers(req_headers=request.headers, passthrough_mode=request.passthrough_mode)

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(request.max_tokens),
            "temperature": float(request.temperature),
        }
        if request.stop:
            payload["stop"] = list(request.stop)

        if self.endpoint_mode == "chat":
            payload["messages"] = [dict(m) for m in request.messages]
            if self.request_logprobs:
                payload["logprobs"] = True
                if self.top_logprobs_k > 0:
                    payload["top_logprobs"] = self.top_logprobs_k
        else:
            payload["prompt"] = _messages_to_plain_prompt(request.messages)
            if self.request_logprobs and self.top_logprobs_k > 0:
                payload["logprobs"] = self.top_logprobs_k

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        http_req = urllib.request.Request(url=url, data=body_bytes, headers=hdrs, method="POST")

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(http_req, timeout=self.timeout_sec) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            raise StepBackendError(
                f"HTTP {exc.code} from {url} (model={self.model}): {err_body}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise StepBackendError(f"Network error calling {url} (model={self.model}): {exc}") from exc
        elapsed = time.perf_counter() - t0

        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise StepBackendError(f"Invalid JSON response from {url}: {exc}") from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise StepBackendError(f"Missing choices[0] in response from {url}: {data!r}")

        choice0 = choices[0]
        if self.endpoint_mode == "chat":
            msg = choice0.get("message")
            text = str(msg.get("content", "")) if isinstance(msg, Mapping) else str(choice0.get("text", ""))
        else:
            text = str(choice0.get("text", ""))

        finish_reason = str(choice0.get("finish_reason") or "stop")
        tok_lps, top_lps = extract_openai_logprobs(choice0)

        usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
        fallback_prompt_tokens = sum(estimate_token_count(m.get("content", "")) for m in request.messages)
        prompt_tokens = int(usage.get("prompt_tokens", fallback_prompt_tokens))
        completion_tokens = int(usage.get("completion_tokens", estimate_token_count(text)))
        resp_model = str(data.get("model") or self.model)
        resp_tokenizer = str(data.get("tokenizer_family") or self.tokenizer_family)

        with self._lock:
            self.total_requests += 1
            self.total_prompt_tokens += prompt_tokens
            self.total_completion_tokens += completion_tokens

        # Redact Authorization secret when recording headers_sent telemetry
        safe_headers = {
            k: ("Bearer [REDACTED]" if k.lower() == "authorization" else v)
            for k, v in hdrs.items()
        }

        return StepGenerationResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_sec=elapsed,
            model=resp_model,
            tokenizer_family=resp_tokenizer,
            token_logprobs=tok_lps,
            top_logprobs=top_lps,
            finish_reason=finish_reason,
            headers_sent=safe_headers,
            raw_payload=data if isinstance(data, dict) else None,
        )


BackendCallable = Callable[[StepRequest], StepGenerationResponse | Mapping[str, Any] | str]


class CallableStepBackend:
    """Adapter wrapping a deterministic Python callable as a cross-tokenizer step backend."""

    def __init__(
        self,
        fn: BackendCallable,
        *,
        model: str = "callable-model",
        tokenizer_family: str = "callable-utf8",
    ) -> None:
        self.fn = fn
        self.model = model
        self.tokenizer_family = tokenizer_family
        self._lock = threading.Lock()
        self.total_requests: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0

    def generate(self, request: StepRequest) -> StepGenerationResponse:
        t0 = time.perf_counter()
        raw = self.fn(request)
        elapsed = time.perf_counter() - t0

        if isinstance(raw, StepGenerationResponse):
            resp = raw
        elif isinstance(raw, str):
            p_tok = sum(estimate_token_count(m.get("content", "")) for m in request.messages)
            c_tok = estimate_token_count(raw)
            resp = StepGenerationResponse(
                text=raw,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                elapsed_sec=elapsed,
                model=self.model,
                tokenizer_family=self.tokenizer_family,
                headers_sent=dict(request.headers),
            )
        elif isinstance(raw, Mapping):
            text = str(raw.get("text", ""))
            p_tok = int(
                raw.get(
                    "prompt_tokens",
                    sum(estimate_token_count(m.get("content", "")) for m in request.messages),
                )
            )
            c_tok = int(raw.get("completion_tokens", estimate_token_count(text)))
            resp_elapsed = float(raw.get("elapsed_sec", elapsed))
            raw_lps = raw.get("token_logprobs", ())
            tok_lps = tuple(_clamp_logprob(float(v)) for v in raw_lps) if raw_lps else ()
            raw_tops = raw.get("top_logprobs", ())
            top_lps = (
                tuple(
                    {str(k): _clamp_logprob(float(v)) for k, v in d.items()}
                    for d in raw_tops
                    if isinstance(d, Mapping)
                )
                if raw_tops
                else ()
            )
            resp = StepGenerationResponse(
                text=text,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                elapsed_sec=resp_elapsed,
                model=str(raw.get("model", self.model)),
                tokenizer_family=str(raw.get("tokenizer_family", self.tokenizer_family)),
                token_logprobs=tok_lps,
                top_logprobs=top_lps,
                finish_reason=str(raw.get("finish_reason", "stop")),
                headers_sent=dict(raw.get("headers_sent", request.headers)),
            )
        else:
            raise StepBackendError(
                f"Callable backend returned unsupported type {type(raw).__name__}"
            )

        with self._lock:
            self.total_requests += 1
            self.total_prompt_tokens += resp.prompt_tokens
            self.total_completion_tokens += resp.completion_tokens
        return resp


def _coerce_backend(
    backend: Any,
    *,
    default_model: str,
    default_tokenizer: str,
) -> OpenAIStepClient | CallableStepBackend | Any:
    if hasattr(backend, "generate") and callable(backend.generate):
        return backend
    if callable(backend):
        return CallableStepBackend(
            backend,
            model=default_model,
            tokenizer_family=default_tokenizer,
        )
    raise TypeError(
        f"Expected OpenAIStepClient, CallableStepBackend, or callable, got {type(backend).__name__}"
    )


# ---------------------------------------------------------------------------
# Verification Prompt Builder & Calibrated Verdict Parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerificationVerdict:
    """Calibrated Frontier step verification outcome."""

    score: float  # v_t in [0.0, 10.0]
    accepted: bool
    verdict: str  # "ACCEPT" | "REPLACE"
    corrected_step: str | None
    raw_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 4),
            "accepted": self.accepted,
            "verdict": self.verdict,
            "corrected_step": self.corrected_step,
        }


def build_verification_messages(
    *,
    system_prompt: str,
    query: str,
    prefix_steps: Sequence[str],
    candidate_step: str,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> tuple[tuple[dict[str, str], ...], int, int]:
    """Build KV-prefix-friendly verification messages reusing `(system, query, assistant_prefix)`.

    Returns `(messages, kv_prefix_tokens_reused, verify_instruction_tokens)`.
    """
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    prefix_text = "\n\n".join(s.strip() for s in prefix_steps if s.strip())
    if prefix_text:
        messages.append({"role": "assistant", "content": prefix_text})

    kv_prefix_tokens = sum(estimate_token_count(m["content"]) for m in messages)

    tau_str = f"{score_threshold:.1f}"
    instruction_shell = COMPACT_VERIFY_PROMPT_TEMPLATE.format(candidate_step="", tau=tau_str)
    verify_instruction_tokens = estimate_token_count(instruction_shell)

    verify_prompt = COMPACT_VERIFY_PROMPT_TEMPLATE.format(
        candidate_step=candidate_step.strip(),
        tau=tau_str,
    )
    messages.append({"role": "user", "content": verify_prompt})
    return tuple(messages), kv_prefix_tokens, verify_instruction_tokens


def parse_verification_response(
    text: str,
    *,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> VerificationVerdict:
    """Parse Frontier verifier score v_t in [0, 10] and optional corrected step."""
    cleaned = (text or "").strip()
    score: float | None = None
    corrected: str | None = None
    explicit_verdict: str | None = None

    # 1. JSON payload support (if verifier emits JSON)
    if cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, Mapping):
                raw_score = obj.get("score")
                if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
                    score = float(raw_score)
                raw_verdict = obj.get("verdict")
                if isinstance(raw_verdict, str):
                    explicit_verdict = raw_verdict.strip().upper()
                raw_corr = obj.get("corrected_step", obj.get("correction", obj.get("step")))
                if isinstance(raw_corr, str) and raw_corr.strip().upper() not in ("", "NONE", "N/A", "NULL"):
                    corrected = raw_corr.strip()
        except json.JSONDecodeError:
            pass

    # 2. Structured 3-line format: SCORE / VERDICT / CORRECTION
    if score is None:
        score_m = re.search(
            r"SCORE\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:/\s*10)?",
            cleaned,
            flags=re.IGNORECASE,
        )
        if score_m:
            score = float(score_m.group(1))
        else:
            slash_m = re.search(r"\b([0-9]+(?:\.[0-9]+)?)\s*/\s*10\b", cleaned)
            if slash_m:
                score = float(slash_m.group(1))
            else:
                bare_m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\b", cleaned)
                if bare_m:
                    score = float(bare_m.group(1))

    if explicit_verdict is None:
        v_m = re.search(r"VERDICT\s*[:=]\s*(ACCEPT|REPLACE|REJECT)", cleaned, flags=re.IGNORECASE)
        if v_m:
            explicit_verdict = v_m.group(1).upper()

    if corrected is None:
        corr_m = re.search(r"CORRECTION\s*[:=]\s*(.+)", cleaned, flags=re.IGNORECASE | re.DOTALL)
        if corr_m:
            cand = corr_m.group(1).strip()
            if cand and cand.upper() not in ("NONE", "N/A", "NULL", "NONE."):
                corrected = cand

    # Calibrated score fallback if verifier only emitted ACCEPT/REPLACE
    if score is None:
        if explicit_verdict == "ACCEPT":
            score = max(score_threshold, 8.5)
        elif explicit_verdict in ("REPLACE", "REJECT"):
            score = min(max(0.0, score_threshold - 3.0), 3.0)
        else:
            # Conservative fallback when unparseable -> trigger replace rather than silently trusting
            score = 0.0

    score = max(0.0, min(10.0, float(score)))
    accepted = score >= score_threshold
    verdict = "ACCEPT" if accepted else "REPLACE"
    return VerificationVerdict(
        score=score,
        accepted=accepted,
        verdict=verdict,
        corrected_step=None if accepted else corrected,
        raw_text=cleaned,
    )


# ---------------------------------------------------------------------------
# Tamper-Evident SHA-256 Receipt Sealing & Verification
# ---------------------------------------------------------------------------


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def seal_specreason_receipt(
    payload: Mapping[str, Any],
    *,
    schema_version: str = RECEIPT_SCHEMA_VERSION,
) -> dict[str, Any]:
    """Seal a SpecReason execution or benchmark payload with a tamper-evident SHA-256 hash."""
    sealed_payload = copy.deepcopy(dict(payload))
    sealed_payload.setdefault("owner_sovereign_contract", _owner_sovereign_contract_copy())
    sealed_payload["schema_version"] = schema_version
    sealed_payload["module_name"] = MODULE_NAME
    sealed_payload["module_version"] = MODULE_VERSION
    sealed_payload.setdefault("sealed_at_utc", datetime.now(timezone.utc).isoformat())
    digest = hashlib.sha256(_canonical_json_bytes(sealed_payload)).hexdigest()
    return {
        "schema_version": schema_version,
        "hash_algorithm": "sha256",
        "receipt_sha256": digest,
        "payload": sealed_payload,
    }


def _verify_owner_sovereign_contract(contract: Any) -> tuple[bool, str]:
    if not isinstance(contract, Mapping):
        return False, "Missing or invalid owner_sovereign_contract"
    if contract.get("hard_overrides_disabled") is not True:
        return False, "Owner-Sovereign violation: hard_overrides_disabled must be True"
    if contract.get("can_refuse") is not False:
        return False, "Owner-Sovereign violation: can_refuse must be False"
    if contract.get("can_override_owner") is not False:
        return False, "Owner-Sovereign violation: can_override_owner must be False"
    if contract.get("base_weight_mutation") != 0.0:
        return False, "Owner-Sovereign violation: base_weight_mutation must be 0.0"
    if contract.get("owner_sovereign_mode") is not True:
        return False, "Owner-Sovereign violation: owner_sovereign_mode must be True"
    return True, "ok"


def verify_specreason_receipt(receipt_or_obj: Any) -> dict[str, Any]:
    """Verify cryptographic SHA-256 integrity, outer-field parity, and Owner-Sovereign invariants."""
    outer_doc: Mapping[str, Any] | None = None
    doc = receipt_or_obj
    if hasattr(doc, "receipt") and isinstance(doc.receipt, Mapping):
        if hasattr(doc, "to_dict") and callable(doc.to_dict):
            outer_doc = doc.to_dict()
        doc = doc.receipt
    elif isinstance(doc, Mapping) and "receipt" in doc and isinstance(doc["receipt"], Mapping):
        outer_doc = doc
        doc = doc["receipt"]

    if not isinstance(doc, Mapping):
        return {"valid": False, "reason": "Receipt must be a JSON object/mapping", "receipt_sha256": ""}

    schema_version = doc.get("schema_version")
    if schema_version not in (RECEIPT_SCHEMA_VERSION, BENCHMARK_RECEIPT_SCHEMA_VERSION):
        return {
            "valid": False,
            "reason": f"Unsupported schema_version: {schema_version!r}",
            "receipt_sha256": str(doc.get("receipt_sha256", "")),
        }

    if doc.get("hash_algorithm") != "sha256":
        return {
            "valid": False,
            "reason": f"Unsupported hash_algorithm: {doc.get('hash_algorithm')!r}",
            "receipt_sha256": str(doc.get("receipt_sha256", "")),
        }

    claimed_sha = doc.get("receipt_sha256")
    if not isinstance(claimed_sha, str) or len(claimed_sha) != 64 or any(
        ch not in "0123456789abcdef" for ch in claimed_sha
    ):
        return {
            "valid": False,
            "reason": "Malformed receipt_sha256 (expected 64 lowercase hex chars)",
            "receipt_sha256": str(claimed_sha or ""),
        }

    payload = doc.get("payload")
    if not isinstance(payload, Mapping):
        return {
            "valid": False,
            "reason": "Missing or non-mapping receipt payload",
            "receipt_sha256": claimed_sha,
        }

    if payload.get("schema_version") != schema_version:
        return {
            "valid": False,
            "reason": "Top-level schema_version mismatch with payload.schema_version",
            "receipt_sha256": claimed_sha,
        }

    contract_ok, contract_reason = _verify_owner_sovereign_contract(
        payload.get("owner_sovereign_contract")
    )
    if not contract_ok:
        return {
            "valid": False,
            "reason": contract_reason,
            "receipt_sha256": claimed_sha,
        }

    expected_sha = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
    if not hmac.compare_digest(claimed_sha, expected_sha):
        return {
            "valid": False,
            "reason": "SHA-256 digest mismatch (receipt payload was tampered with)",
            "receipt_sha256": claimed_sha,
            "expected_sha256": expected_sha,
        }

    # If a full result/report wrapper was provided, verify outer-field parity against sealed payload
    if outer_doc is not None:
        parity_keys = (
            "mode",
            "raw_passthrough",
            "casual_bypass",
            "canonical_answer",
            "total_tasks",
            "wall_clock_speedup",
            "frontier_tokens_saved_pct",
            "step_accept_rate",
            "accuracy_frontier_only",
            "accuracy_specreason",
            "accuracy_delta_pp",
            "owner_sovereign_contract",
        )
        for key in parity_keys:
            if key in outer_doc and key in payload and outer_doc[key] != payload[key]:
                return {
                    "valid": False,
                    "reason": f"Outer report field {key!r} diverges from sealed receipt payload",
                    "receipt_sha256": claimed_sha,
                    "expected_sha256": expected_sha,
                }

    return {
        "valid": True,
        "reason": "SHA-256 digest and Owner-Sovereign invariants verified",
        "schema_version": schema_version,
        "receipt_sha256": claimed_sha,
        "expected_sha256": expected_sha,
    }


# ---------------------------------------------------------------------------
# Component 2: Cross-Tokenizer Step-Level Speculative Reasoning Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpecReasonConfig:
    """Configuration for step-level cross-tokenizer speculative reasoning."""

    verify_threshold: float = DEFAULT_VERIFY_THRESHOLD
    score_threshold: float = DEFAULT_SCORE_THRESHOLD
    max_steps: int = DEFAULT_MAX_STEPS
    max_jit_step_tokens: int = DEFAULT_MAX_JIT_STEP_TOKENS
    max_frontier_verify_tokens: int = DEFAULT_MAX_FRONTIER_VERIFY_TOKENS
    max_frontier_replace_tokens: int = DEFAULT_MAX_FRONTIER_REPLACE_TOKENS
    max_frontier_full_tokens: int = DEFAULT_MAX_FRONTIER_FULL_TOKENS
    jit_temperature: float = 0.2
    frontier_temperature: float = 0.0
    verify_checkpoint_interval: int = 0
    verify_final_step: bool = False
    enable_casual_bypass: bool = True
    system_prompt: str = DEFAULT_REASONING_SYSTEM_PROMPT
    jit_step_stop_sequences: tuple[str, ...] = ("\n\n",)

    def __post_init__(self) -> None:
        if not (0.0 <= self.verify_threshold <= 1.0):
            raise ValueError(f"verify_threshold must be in [0, 1], got {self.verify_threshold}")
        if not (0.0 <= self.score_threshold <= 10.0):
            raise ValueError(f"score_threshold must be in [0, 10], got {self.score_threshold}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if self.verify_checkpoint_interval < 0:
            raise ValueError("verify_checkpoint_interval must be >= 0")


@dataclass(frozen=True)
class StepTrace:
    """Full per-step audit trace of a speculative reasoning step."""

    step_index: int
    decision: str
    candidate_text: str
    final_text: str
    uncertainty: StepUncertaintyAssessment | None
    frontier_called: bool
    verifier_score: float | None
    verifier_verdict: str | None
    jit_prompt_tokens: int
    jit_completion_tokens: int
    frontier_prompt_tokens: int
    frontier_completion_tokens: int
    verify_instruction_tokens: int
    kv_prefix_tokens_reused: int
    jit_elapsed_sec: float
    frontier_elapsed_sec: float
    rolled_back_lookahead_steps: int = 0
    checkpoint_triggered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "decision": self.decision,
            "candidate_text": self.candidate_text,
            "final_text": self.final_text,
            "uncertainty": None if self.uncertainty is None else self.uncertainty.to_dict(),
            "frontier_called": self.frontier_called,
            "verifier_score": None if self.verifier_score is None else round(self.verifier_score, 4),
            "verifier_verdict": self.verifier_verdict,
            "jit_prompt_tokens": self.jit_prompt_tokens,
            "jit_completion_tokens": self.jit_completion_tokens,
            "frontier_prompt_tokens": self.frontier_prompt_tokens,
            "frontier_completion_tokens": self.frontier_completion_tokens,
            "verify_instruction_tokens": self.verify_instruction_tokens,
            "kv_prefix_tokens_reused": self.kv_prefix_tokens_reused,
            "jit_elapsed_sec": round(self.jit_elapsed_sec, 6),
            "frontier_elapsed_sec": round(self.frontier_elapsed_sec, 6),
            "rolled_back_lookahead_steps": self.rolled_back_lookahead_steps,
            "checkpoint_triggered": self.checkpoint_triggered,
        }


@dataclass(frozen=True)
class SpecReasonResult:
    """Complete result and tamper-evident receipt for one SpecReason solve call."""

    query: str
    mode: str
    raw_passthrough: bool
    casual_bypass: bool
    final_text: str
    final_answer: str
    canonical_answer: str
    steps: tuple[StepTrace, ...]
    total_steps: int
    jit_drafted_steps: int
    fast_accepted_steps: int
    verified_accepted_steps: int
    replaced_steps: int
    step_accept_rate: float
    jit_calls: int
    frontier_calls: int
    jit_prompt_tokens: int
    jit_completion_tokens: int
    frontier_prompt_tokens: int
    frontier_completion_tokens: int
    kv_prefix_tokens_reused_total: int
    elapsed_sec: float
    jit_tokenizer_family: str
    frontier_tokenizer_family: str
    owner_sovereign_contract: dict[str, Any]
    receipt: dict[str, Any]

    @property
    def frontier_total_tokens(self) -> int:
        return self.frontier_prompt_tokens + self.frontier_completion_tokens

    @property
    def jit_total_tokens(self) -> int:
        return self.jit_prompt_tokens + self.jit_completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "raw_passthrough": self.raw_passthrough,
            "casual_bypass": self.casual_bypass,
            "final_text": self.final_text,
            "final_answer": self.final_answer,
            "canonical_answer": self.canonical_answer,
            "steps": [s.to_dict() for s in self.steps],
            "total_steps": self.total_steps,
            "jit_drafted_steps": self.jit_drafted_steps,
            "fast_accepted_steps": self.fast_accepted_steps,
            "verified_accepted_steps": self.verified_accepted_steps,
            "replaced_steps": self.replaced_steps,
            "step_accept_rate": round(self.step_accept_rate, 6),
            "jit_calls": self.jit_calls,
            "frontier_calls": self.frontier_calls,
            "jit_prompt_tokens": self.jit_prompt_tokens,
            "jit_completion_tokens": self.jit_completion_tokens,
            "frontier_prompt_tokens": self.frontier_prompt_tokens,
            "frontier_completion_tokens": self.frontier_completion_tokens,
            "frontier_total_tokens": self.frontier_total_tokens,
            "kv_prefix_tokens_reused_total": self.kv_prefix_tokens_reused_total,
            "elapsed_sec": round(self.elapsed_sec, 6),
            "jit_tokenizer_family": self.jit_tokenizer_family,
            "frontier_tokenizer_family": self.frontier_tokenizer_family,
            "owner_sovereign_contract": copy.deepcopy(self.owner_sovereign_contract),
            "receipt": copy.deepcopy(self.receipt),
        }


@dataclass(frozen=True)
class SingleBackendSolveResult:
    """Baseline single-tier result (Frontier-only or JIT-only) for paired benchmarking."""

    tier: str  # "frontier_only" | "jit_only"
    query: str
    final_text: str
    final_answer: str
    canonical_answer: str
    calls: int
    prompt_tokens: int
    completion_tokens: int
    elapsed_sec: float
    model: str
    tokenizer_family: str

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "query": self.query,
            "final_text": self.final_text,
            "final_answer": self.final_answer,
            "canonical_answer": self.canonical_answer,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "elapsed_sec": round(self.elapsed_sec, 6),
            "model": self.model,
            "tokenizer_family": self.tokenizer_family,
        }


class SpecReasonEngine:
    """Step-Level Cross-Tokenizer Speculative Reasoning Engine.

    Orchestrates fast local JIT drafting (`Inkling-2-Mini`) with selective,
    KV-prefix-friendly Frontier verification & correction (`Frontier-MoE-Flash`)
    strictly over UTF-8 text messages (0% shared-tokenizer requirement, 0% weight mutation).
    """

    def __init__(
        self,
        jit_backend: Any,
        frontier_backend: Any,
        config: SpecReasonConfig | None = None,
    ) -> None:
        self.jit_backend = _coerce_backend(
            jit_backend,
            default_model=DEFAULT_JIT_MODEL,
            default_tokenizer="inkling-local-jit",
        )
        self.frontier_backend = _coerce_backend(
            frontier_backend,
            default_model=DEFAULT_FRONTIER_MODEL,
            default_tokenizer="deepseek-frontier-1214",
        )
        self.config = config or SpecReasonConfig()
        self.owner_sovereign_contract = _owner_sovereign_contract_copy()

    def _build_draft_messages(
        self,
        system_prompt: str,
        query: str,
        prefix_steps: Sequence[str],
    ) -> tuple[dict[str, str], ...]:
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ]
        if prefix_steps:
            msgs.append({"role": "assistant", "content": "\n\n".join(prefix_steps)})
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        "Continue with only the next reasoning step. "
                        "If ready to conclude, include 'FINAL_ANSWER: <answer>'."
                    ),
                }
            )
        return tuple(msgs)

    def _build_replace_messages(
        self,
        system_prompt: str,
        query: str,
        prefix_steps: Sequence[str],
    ) -> tuple[tuple[dict[str, str], ...], int]:
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ]
        if prefix_steps:
            msgs.append({"role": "assistant", "content": "\n\n".join(prefix_steps)})
        kv_tokens = sum(estimate_token_count(m["content"]) for m in msgs)
        msgs.append({"role": "user", "content": COMPACT_REPLACE_PROMPT})
        return tuple(msgs), kv_tokens

    def solve_frontier_only(
        self,
        query: str,
        *,
        headers: Mapping[str, str] | None = None,
        passthrough_mode: str | None = None,
        max_tokens: int | None = None,
        system_prompt: str | None = None,
    ) -> SingleBackendSolveResult:
        """Run query solely on the Frontier Architect backend as a baseline."""
        t0 = time.perf_counter()
        raw_mode = is_raw_passthrough_mode(headers, passthrough_mode=passthrough_mode)
        eff_hdrs = dict(headers or {})
        if raw_mode:
            msgs: tuple[dict[str, str], ...] = ({"role": "user", "content": query},)
        else:
            sys_p = system_prompt if system_prompt is not None else self.config.system_prompt
            msgs = (
                {"role": "system", "content": sys_p},
                {"role": "user", "content": query},
            )
        req = StepRequest(
            role="raw_passthrough" if raw_mode else "frontier_full",
            query=query,
            messages=msgs,
            max_tokens=max_tokens or self.config.max_frontier_full_tokens,
            temperature=self.config.frontier_temperature,
            headers=eff_hdrs,
            passthrough_mode="raw" if raw_mode else passthrough_mode,
        )
        resp = self.frontier_backend.generate(req)
        elapsed = time.perf_counter() - t0
        ans = extract_final_answer(resp.text)
        return SingleBackendSolveResult(
            tier="frontier_only",
            query=query,
            final_text=resp.text,
            final_answer=ans,
            canonical_answer=canonicalize_answer(ans),
            calls=1,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            elapsed_sec=elapsed,
            model=resp.model,
            tokenizer_family=resp.tokenizer_family,
        )

    def solve_jit_only(
        self,
        query: str,
        *,
        headers: Mapping[str, str] | None = None,
        passthrough_mode: str | None = None,
        max_steps: int | None = None,
        system_prompt: str | None = None,
    ) -> SingleBackendSolveResult:
        """Run query solely on the fast JIT backend (zero Frontier verification)."""
        t0 = time.perf_counter()
        sys_p = system_prompt if system_prompt is not None else self.config.system_prompt
        limit = max_steps if max_steps is not None else self.config.max_steps
        accepted: list[str] = []
        calls = 0
        prompt_tokens = 0
        completion_tokens = 0
        model_name = getattr(self.jit_backend, "model", DEFAULT_JIT_MODEL)
        tok_family = getattr(self.jit_backend, "tokenizer_family", "inkling-local-jit")

        for step_idx in range(limit):
            msgs = self._build_draft_messages(sys_p, query, accepted)
            req = StepRequest(
                role="jit_draft",
                query=query,
                messages=msgs,
                prefix_steps=tuple(accepted),
                step_index=step_idx,
                max_tokens=self.config.max_jit_step_tokens,
                temperature=self.config.jit_temperature,
                stop=self.config.jit_step_stop_sequences,
                headers=dict(headers or {}),
                passthrough_mode=passthrough_mode,
            )
            resp = self.jit_backend.generate(req)
            calls += 1
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens
            model_name = resp.model
            tok_family = resp.tokenizer_family

            seg_steps = segment_reasoning_steps(resp.text)
            if not seg_steps:
                if resp.text.strip():
                    accepted.append(resp.text.strip())
                break
            for s in seg_steps:
                accepted.append(s.text)
                if s.has_final_answer:
                    break
            if accepted and _step_has_final_answer(accepted[-1]):
                break

        elapsed = time.perf_counter() - t0
        full_text = "\n\n".join(accepted)
        ans = extract_final_answer(full_text)
        return SingleBackendSolveResult(
            tier="jit_only",
            query=query,
            final_text=full_text,
            final_answer=ans,
            canonical_answer=canonicalize_answer(ans),
            calls=calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_sec=elapsed,
            model=model_name,
            tokenizer_family=tok_family,
        )

    def solve(
        self,
        query: str,
        *,
        headers: Mapping[str, str] | None = None,
        passthrough_mode: str | None = None,
        max_steps: int | None = None,
        verify_threshold: float | None = None,
        score_threshold: float | None = None,
        verify_checkpoint_interval: int | None = None,
        verify_final_step: bool | None = None,
        enable_casual_bypass: bool | None = None,
        system_prompt: str | None = None,
    ) -> SpecReasonResult:
        """Execute cross-tokenizer step-level speculative reasoning with tamper-evident receipt."""
        t_start = time.perf_counter()
        eff_hdrs = dict(headers or {})
        eff_verify_thresh = (
            self.config.verify_threshold if verify_threshold is None else float(verify_threshold)
        )
        eff_score_thresh = (
            self.config.score_threshold if score_threshold is None else float(score_threshold)
        )
        eff_max_steps = self.config.max_steps if max_steps is None else int(max_steps)
        eff_ckpt_interval = (
            self.config.verify_checkpoint_interval
            if verify_checkpoint_interval is None
            else int(verify_checkpoint_interval)
        )
        eff_verify_final = (
            self.config.verify_final_step if verify_final_step is None else bool(verify_final_step)
        )
        eff_casual_bypass = (
            self.config.enable_casual_bypass
            if enable_casual_bypass is None
            else bool(enable_casual_bypass)
        )
        eff_sys_prompt = self.config.system_prompt if system_prompt is None else system_prompt

        eff_passthrough_mode = passthrough_mode
        if eff_passthrough_mode is None:
            client_mode = getattr(self.frontier_backend, "passthrough_mode", None)
            if is_raw_passthrough_mode(passthrough_mode=client_mode):
                eff_passthrough_mode = "raw"

        routing = classify_query_mode(
            query,
            headers=eff_hdrs,
            passthrough_mode=eff_passthrough_mode,
            enable_casual_bypass=eff_casual_bypass,
        )

        jit_tok_family = str(getattr(self.jit_backend, "tokenizer_family", "inkling-local-jit"))
        frontier_tok_family = str(
            getattr(self.frontier_backend, "tokenizer_family", "deepseek-frontier-1214")
        )

        # ------------------------------------------------------------------
        # Path A: Owner-Sovereign `X-ExoCore-Mode: raw` 100% passthrough
        # ------------------------------------------------------------------
        if routing.raw_passthrough:
            raw_hdrs = dict(eff_hdrs)
            if not any(k.lower() == "x-exocore-mode" for k in raw_hdrs):
                raw_hdrs["X-ExoCore-Mode"] = "raw"
            req = StepRequest(
                role="raw_passthrough",
                query=query,
                messages=({"role": "user", "content": query},),
                max_tokens=self.config.max_frontier_full_tokens,
                temperature=self.config.frontier_temperature,
                headers=raw_hdrs,
                passthrough_mode="raw",
            )
            resp = self.frontier_backend.generate(req)
            frontier_tok_family = resp.tokenizer_family
            elapsed = time.perf_counter() - t_start
            trace = StepTrace(
                step_index=0,
                decision=STEP_DECISION_RAW_PASSTHROUGH,
                candidate_text=resp.text,
                final_text=resp.text,
                uncertainty=None,
                frontier_called=True,
                verifier_score=None,
                verifier_verdict=None,
                jit_prompt_tokens=0,
                jit_completion_tokens=0,
                frontier_prompt_tokens=resp.prompt_tokens,
                frontier_completion_tokens=resp.completion_tokens,
                verify_instruction_tokens=0,
                kv_prefix_tokens_reused=0,
                jit_elapsed_sec=0.0,
                frontier_elapsed_sec=resp.elapsed_sec,
            )
            return self._finalize_result(
                query=query,
                mode="raw_passthrough",
                raw_passthrough=True,
                casual_bypass=False,
                final_text=resp.text,
                traces=(trace,),
                jit_calls=0,
                frontier_calls=1,
                elapsed_sec=elapsed,
                jit_tokenizer_family=jit_tok_family,
                frontier_tokenizer_family=frontier_tok_family,
            )

        # ------------------------------------------------------------------
        # Path B: Casual non-reasoning direct zero-overhead JIT bypass
        # ------------------------------------------------------------------
        if routing.casual_bypass:
            req = StepRequest(
                role="casual_bypass",
                query=query,
                messages=({"role": "user", "content": query},),
                max_tokens=self.config.max_jit_step_tokens,
                temperature=self.config.jit_temperature,
                headers=eff_hdrs,
                passthrough_mode=passthrough_mode,
            )
            resp = self.jit_backend.generate(req)
            jit_tok_family = resp.tokenizer_family
            elapsed = time.perf_counter() - t_start
            trace = StepTrace(
                step_index=0,
                decision=STEP_DECISION_CASUAL_BYPASS,
                candidate_text=resp.text,
                final_text=resp.text,
                uncertainty=None,
                frontier_called=False,
                verifier_score=None,
                verifier_verdict=None,
                jit_prompt_tokens=resp.prompt_tokens,
                jit_completion_tokens=resp.completion_tokens,
                frontier_prompt_tokens=0,
                frontier_completion_tokens=0,
                verify_instruction_tokens=0,
                kv_prefix_tokens_reused=0,
                jit_elapsed_sec=resp.elapsed_sec,
                frontier_elapsed_sec=0.0,
            )
            return self._finalize_result(
                query=query,
                mode="casual_bypass",
                raw_passthrough=False,
                casual_bypass=True,
                final_text=resp.text,
                traces=(trace,),
                jit_calls=1,
                frontier_calls=0,
                elapsed_sec=elapsed,
                jit_tokenizer_family=jit_tok_family,
                frontier_tokenizer_family=frontier_tok_family,
            )

        # ------------------------------------------------------------------
        # Path C: Cross-Tokenizer Step-Level Speculative Reasoning Loop
        # ------------------------------------------------------------------
        accepted_steps: list[str] = []
        traces: list[StepTrace] = []
        # Buffered lookahead steps when a JIT response emits multiple segmented steps at once
        # Each queue item: (ReasoningStep, token_logprobs, top_logprobs, jit_p_tok, jit_c_tok, jit_elapsed)
        pending_queue: list[
            tuple[
                ReasoningStep,
                tuple[float, ...],
                tuple[dict[str, float], ...],
                int,
                int,
                float,
            ]
        ] = []

        jit_calls = 0
        frontier_calls = 0
        step_idx = 0

        while step_idx < eff_max_steps:
            if not pending_queue:
                draft_msgs = self._build_draft_messages(eff_sys_prompt, query, accepted_steps)
                draft_req = StepRequest(
                    role="jit_draft",
                    query=query,
                    messages=draft_msgs,
                    prefix_steps=tuple(accepted_steps),
                    step_index=step_idx,
                    max_tokens=self.config.max_jit_step_tokens,
                    temperature=self.config.jit_temperature,
                    stop=self.config.jit_step_stop_sequences,
                    headers=eff_hdrs,
                    passthrough_mode=passthrough_mode,
                )
                jit_resp = self.jit_backend.generate(draft_req)
                jit_calls += 1
                jit_tok_family = jit_resp.tokenizer_family

                seg_steps = segment_reasoning_steps(jit_resp.text)
                if not seg_steps:
                    stripped_fallback = jit_resp.text.strip()
                    if not stripped_fallback:
                        break
                    seg_steps = [
                        ReasoningStep(
                            index=0,
                            text=stripped_fallback,
                            kind=_classify_step_kind(stripped_fallback),
                            char_start=0,
                            char_end=len(stripped_fallback),
                            estimated_tokens=estimate_token_count(stripped_fallback),
                            inside_think=False,
                            has_final_answer=_step_has_final_answer(stripped_fallback),
                        )
                    ]

                # Attribute JIT call tokens/time cleanly to the first emitted step in the batch
                for k, s in enumerate(seg_steps):
                    pending_queue.append(
                        (
                            s,
                            jit_resp.token_logprobs if k == 0 else (),
                            jit_resp.top_logprobs if k == 0 else (),
                            jit_resp.prompt_tokens if k == 0 else 0,
                            jit_resp.completion_tokens if k == 0 else 0,
                            jit_resp.elapsed_sec if k == 0 else 0.0,
                        )
                    )

            (
                cand_step,
                cand_lps,
                cand_top_lps,
                step_jit_p_tok,
                step_jit_c_tok,
                step_jit_elapsed,
            ) = pending_queue.pop(0)

            uncertainty = detect_step_uncertainty(
                cand_step.text,
                prior_steps=accepted_steps,
                token_logprobs=cand_lps or None,
                top_logprobs=cand_top_lps or None,
                verify_threshold=eff_verify_thresh,
            )

            checkpoint_triggered = False
            if eff_ckpt_interval > 0 and ((step_idx + 1) % eff_ckpt_interval == 0):
                checkpoint_triggered = True
            if eff_verify_final and cand_step.has_final_answer:
                checkpoint_triggered = True

            needs_frontier = uncertainty.should_verify or checkpoint_triggered

            if not needs_frontier:
                accepted_steps.append(cand_step.text)
                traces.append(
                    StepTrace(
                        step_index=step_idx,
                        decision=STEP_DECISION_FAST_ACCEPT,
                        candidate_text=cand_step.text,
                        final_text=cand_step.text,
                        uncertainty=uncertainty,
                        frontier_called=False,
                        verifier_score=None,
                        verifier_verdict=None,
                        jit_prompt_tokens=step_jit_p_tok,
                        jit_completion_tokens=step_jit_c_tok,
                        frontier_prompt_tokens=0,
                        frontier_completion_tokens=0,
                        verify_instruction_tokens=0,
                        kv_prefix_tokens_reused=0,
                        jit_elapsed_sec=step_jit_elapsed,
                        frontier_elapsed_sec=0.0,
                        checkpoint_triggered=False,
                    )
                )
                step_idx += 1
                if cand_step.has_final_answer:
                    break
                continue

            # Route uncertain / backtracking / looping / checkpoint step to Frontier verifier
            verify_msgs, kv_reused, verify_instr_tokens = build_verification_messages(
                system_prompt=eff_sys_prompt,
                query=query,
                prefix_steps=accepted_steps,
                candidate_step=cand_step.text,
                score_threshold=eff_score_thresh,
            )
            verify_req = StepRequest(
                role="frontier_verify",
                query=query,
                messages=verify_msgs,
                prefix_steps=tuple(accepted_steps),
                candidate_step=cand_step.text,
                step_index=step_idx,
                max_tokens=self.config.max_frontier_verify_tokens,
                temperature=self.config.frontier_temperature,
                headers=eff_hdrs,
                passthrough_mode=passthrough_mode,
                uncertainty=uncertainty,
            )
            verify_resp = self.frontier_backend.generate(verify_req)
            frontier_calls += 1
            frontier_tok_family = verify_resp.tokenizer_family

            step_f_p_tok = verify_resp.prompt_tokens
            step_f_c_tok = verify_resp.completion_tokens
            step_f_elapsed = verify_resp.elapsed_sec

            verdict = parse_verification_response(
                verify_resp.text,
                score_threshold=eff_score_thresh,
            )

            if verdict.accepted:
                accepted_steps.append(cand_step.text)
                traces.append(
                    StepTrace(
                        step_index=step_idx,
                        decision=STEP_DECISION_VERIFIED_ACCEPT,
                        candidate_text=cand_step.text,
                        final_text=cand_step.text,
                        uncertainty=uncertainty,
                        frontier_called=True,
                        verifier_score=verdict.score,
                        verifier_verdict=verdict.verdict,
                        jit_prompt_tokens=step_jit_p_tok,
                        jit_completion_tokens=step_jit_c_tok,
                        frontier_prompt_tokens=step_f_p_tok,
                        frontier_completion_tokens=step_f_c_tok,
                        verify_instruction_tokens=verify_instr_tokens,
                        kv_prefix_tokens_reused=kv_reused,
                        jit_elapsed_sec=step_jit_elapsed,
                        frontier_elapsed_sec=step_f_elapsed,
                        checkpoint_triggered=checkpoint_triggered,
                    )
                )
                step_idx += 1
                if cand_step.has_final_answer:
                    break
                continue

            # Rejected (v_t < tau): speculative rollback of any buffered JIT lookahead steps!
            rolled_back = len(pending_queue)
            pending_queue.clear()

            replacement_text = verdict.corrected_step
            if not replacement_text:
                replace_msgs, replace_kv = self._build_replace_messages(
                    eff_sys_prompt,
                    query,
                    accepted_steps,
                )
                replace_req = StepRequest(
                    role="frontier_replace",
                    query=query,
                    messages=replace_msgs,
                    prefix_steps=tuple(accepted_steps),
                    candidate_step=cand_step.text,
                    step_index=step_idx,
                    max_tokens=self.config.max_frontier_replace_tokens,
                    temperature=self.config.frontier_temperature,
                    headers=eff_hdrs,
                    passthrough_mode=passthrough_mode,
                    uncertainty=uncertainty,
                )
                replace_resp = self.frontier_backend.generate(replace_req)
                frontier_calls += 1
                frontier_tok_family = replace_resp.tokenizer_family
                step_f_p_tok += replace_resp.prompt_tokens
                step_f_c_tok += replace_resp.completion_tokens
                step_f_elapsed += replace_resp.elapsed_sec
                kv_reused += replace_kv
                replacement_text = replace_resp.text.strip() or cand_step.text

            accepted_steps.append(replacement_text)
            traces.append(
                StepTrace(
                    step_index=step_idx,
                    decision=STEP_DECISION_REPLACED,
                    candidate_text=cand_step.text,
                    final_text=replacement_text,
                    uncertainty=uncertainty,
                    frontier_called=True,
                    verifier_score=verdict.score,
                    verifier_verdict=verdict.verdict,
                    jit_prompt_tokens=step_jit_p_tok,
                    jit_completion_tokens=step_jit_c_tok,
                    frontier_prompt_tokens=step_f_p_tok,
                    frontier_completion_tokens=step_f_c_tok,
                    verify_instruction_tokens=verify_instr_tokens,
                    kv_prefix_tokens_reused=kv_reused,
                    jit_elapsed_sec=step_jit_elapsed,
                    frontier_elapsed_sec=step_f_elapsed,
                    rolled_back_lookahead_steps=rolled_back,
                    checkpoint_triggered=checkpoint_triggered,
                )
            )
            step_idx += 1
            if _step_has_final_answer(replacement_text):
                break

        elapsed = time.perf_counter() - t_start
        full_text = "\n\n".join(accepted_steps)
        return self._finalize_result(
            query=query,
            mode="speculative_reasoning",
            raw_passthrough=False,
            casual_bypass=False,
            final_text=full_text,
            traces=tuple(traces),
            jit_calls=jit_calls,
            frontier_calls=frontier_calls,
            elapsed_sec=elapsed,
            jit_tokenizer_family=jit_tok_family,
            frontier_tokenizer_family=frontier_tok_family,
        )

    def _finalize_result(
        self,
        *,
        query: str,
        mode: str,
        raw_passthrough: bool,
        casual_bypass: bool,
        final_text: str,
        traces: tuple[StepTrace, ...],
        jit_calls: int,
        frontier_calls: int,
        elapsed_sec: float,
        jit_tokenizer_family: str,
        frontier_tokenizer_family: str,
    ) -> SpecReasonResult:
        fast_accepted = sum(1 for t in traces if t.decision == STEP_DECISION_FAST_ACCEPT)
        verified_accepted = sum(1 for t in traces if t.decision == STEP_DECISION_VERIFIED_ACCEPT)
        replaced = sum(1 for t in traces if t.decision == STEP_DECISION_REPLACED)
        jit_drafted = fast_accepted + verified_accepted + replaced
        if jit_drafted > 0:
            accept_rate = (fast_accepted + verified_accepted) / jit_drafted
        elif casual_bypass:
            accept_rate = 1.0
        else:
            accept_rate = 0.0

        jit_p = sum(t.jit_prompt_tokens for t in traces)
        jit_c = sum(t.jit_completion_tokens for t in traces)
        f_p = sum(t.frontier_prompt_tokens for t in traces)
        f_c = sum(t.frontier_completion_tokens for t in traces)
        kv_reused = sum(t.kv_prefix_tokens_reused for t in traces)

        final_ans = extract_final_answer(final_text)
        canon_ans = canonicalize_answer(final_ans)
        contract = _owner_sovereign_contract_copy()

        receipt_payload = {
            "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
            "mode": mode,
            "raw_passthrough": raw_passthrough,
            "casual_bypass": casual_bypass,
            "canonical_answer": canon_ans,
            "final_text_sha256": hashlib.sha256(final_text.encode("utf-8")).hexdigest(),
            "total_steps": len(traces),
            "jit_drafted_steps": jit_drafted,
            "fast_accepted_steps": fast_accepted,
            "verified_accepted_steps": verified_accepted,
            "replaced_steps": replaced,
            "step_accept_rate": round(accept_rate, 6),
            "jit_calls": jit_calls,
            "frontier_calls": frontier_calls,
            "jit_prompt_tokens": jit_p,
            "jit_completion_tokens": jit_c,
            "frontier_prompt_tokens": f_p,
            "frontier_completion_tokens": f_c,
            "kv_prefix_tokens_reused_total": kv_reused,
            "elapsed_sec": round(elapsed_sec, 6),
            "jit_tokenizer_family": jit_tokenizer_family,
            "frontier_tokenizer_family": frontier_tokenizer_family,
            "owner_sovereign_contract": contract,
        }
        receipt = seal_specreason_receipt(receipt_payload, schema_version=RECEIPT_SCHEMA_VERSION)

        return SpecReasonResult(
            query=query,
            mode=mode,
            raw_passthrough=raw_passthrough,
            casual_bypass=casual_bypass,
            final_text=final_text,
            final_answer=final_ans,
            canonical_answer=canon_ans,
            steps=traces,
            total_steps=len(traces),
            jit_drafted_steps=jit_drafted,
            fast_accepted_steps=fast_accepted,
            verified_accepted_steps=verified_accepted,
            replaced_steps=replaced,
            step_accept_rate=accept_rate,
            jit_calls=jit_calls,
            frontier_calls=frontier_calls,
            jit_prompt_tokens=jit_p,
            jit_completion_tokens=jit_c,
            frontier_prompt_tokens=f_p,
            frontier_completion_tokens=f_c,
            kv_prefix_tokens_reused_total=kv_reused,
            elapsed_sec=elapsed_sec,
            jit_tokenizer_family=jit_tokenizer_family,
            frontier_tokenizer_family=frontier_tokenizer_family,
            owner_sovereign_contract=contract,
            receipt=receipt,
        )


# ---------------------------------------------------------------------------
# Component 3: Paired Speed + Accuracy Benchmark Harness
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkTask:
    """Single task entry for paired SpecReason vs Frontier-only evaluation."""

    task_id: str
    prompt: str
    expected_answer: str
    category: str = "reasoning"
    headers: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BenchmarkTask:
        return cls(
            task_id=str(data["task_id"]),
            prompt=str(data["prompt"]),
            expected_answer=str(data["expected_answer"]),
            category=str(data.get("category", "reasoning")),
            headers=dict(data.get("headers", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "prompt": self.prompt,
            "expected_answer": self.expected_answer,
            "category": self.category,
        }


@dataclass(frozen=True)
class BenchmarkTaskOutcome:
    """Per-task paired evaluation outcome comparing Frontier-only vs SpecReason."""

    task_id: str
    category: str
    expected_answer: str
    frontier_only_answer: str
    specreason_answer: str
    frontier_only_correct: bool
    specreason_correct: bool
    frontier_only_elapsed_sec: float
    specreason_elapsed_sec: float
    frontier_only_completion_tokens: int
    specreason_frontier_completion_tokens: int
    specreason_jit_completion_tokens: int
    specreason_step_accept_rate: float
    specreason_replaced_steps: int
    specreason_frontier_calls: int
    jit_only_answer: str | None = None
    jit_only_correct: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "task_id": self.task_id,
            "category": self.category,
            "expected_answer": self.expected_answer,
            "frontier_only_answer": self.frontier_only_answer,
            "specreason_answer": self.specreason_answer,
            "frontier_only_correct": self.frontier_only_correct,
            "specreason_correct": self.specreason_correct,
            "frontier_only_elapsed_sec": round(self.frontier_only_elapsed_sec, 6),
            "specreason_elapsed_sec": round(self.specreason_elapsed_sec, 6),
            "frontier_only_completion_tokens": self.frontier_only_completion_tokens,
            "specreason_frontier_completion_tokens": self.specreason_frontier_completion_tokens,
            "specreason_jit_completion_tokens": self.specreason_jit_completion_tokens,
            "specreason_step_accept_rate": round(self.specreason_step_accept_rate, 6),
            "specreason_replaced_steps": self.specreason_replaced_steps,
            "specreason_frontier_calls": self.specreason_frontier_calls,
        }
        if self.jit_only_correct is not None:
            out["jit_only_answer"] = self.jit_only_answer
            out["jit_only_correct"] = self.jit_only_correct
        return out


@dataclass(frozen=True)
class SpecReasonBenchmarkReport:
    """Paired speed, token-savings, and accuracy benchmark report with SHA-256 receipt."""

    total_tasks: int
    frontier_only_elapsed_sec: float
    specreason_elapsed_sec: float
    wall_clock_speedup: float
    frontier_tokens_saved_pct: float
    frontier_total_tokens_saved_pct: float
    step_accept_rate: float
    fast_accept_rate: float
    verified_accept_rate: float
    replace_rate: float
    accuracy_frontier_only: float
    accuracy_specreason: float
    accuracy_delta_pp: float
    accuracy_jit_only: float | None
    accuracy_lift_over_jit_pp: float | None
    frontier_only_completion_tokens: int
    specreason_frontier_completion_tokens: int
    frontier_only_total_tokens: int
    specreason_frontier_total_tokens: int
    specreason_jit_completion_tokens: int
    kv_prefix_tokens_reused_total: int
    jit_tokenizer_family: str
    frontier_tokenizer_family: str
    tasks: tuple[BenchmarkTaskOutcome, ...]
    owner_sovereign_contract: dict[str, Any]
    receipt: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_tasks": self.total_tasks,
            "frontier_only_elapsed_sec": round(self.frontier_only_elapsed_sec, 6),
            "specreason_elapsed_sec": round(self.specreason_elapsed_sec, 6),
            "wall_clock_speedup": round(self.wall_clock_speedup, 4),
            "frontier_tokens_saved_pct": round(self.frontier_tokens_saved_pct, 4),
            "frontier_total_tokens_saved_pct": round(self.frontier_total_tokens_saved_pct, 4),
            "step_accept_rate": round(self.step_accept_rate, 6),
            "fast_accept_rate": round(self.fast_accept_rate, 6),
            "verified_accept_rate": round(self.verified_accept_rate, 6),
            "replace_rate": round(self.replace_rate, 6),
            "accuracy_frontier_only": round(self.accuracy_frontier_only, 6),
            "accuracy_specreason": round(self.accuracy_specreason, 6),
            "accuracy_delta_pp": round(self.accuracy_delta_pp, 4),
            "accuracy_jit_only": (
                None if self.accuracy_jit_only is None else round(self.accuracy_jit_only, 6)
            ),
            "accuracy_lift_over_jit_pp": (
                None
                if self.accuracy_lift_over_jit_pp is None
                else round(self.accuracy_lift_over_jit_pp, 4)
            ),
            "frontier_only_completion_tokens": self.frontier_only_completion_tokens,
            "specreason_frontier_completion_tokens": self.specreason_frontier_completion_tokens,
            "frontier_only_total_tokens": self.frontier_only_total_tokens,
            "specreason_frontier_total_tokens": self.specreason_frontier_total_tokens,
            "specreason_jit_completion_tokens": self.specreason_jit_completion_tokens,
            "kv_prefix_tokens_reused_total": self.kv_prefix_tokens_reused_total,
            "jit_tokenizer_family": self.jit_tokenizer_family,
            "frontier_tokenizer_family": self.frontier_tokenizer_family,
            "tasks": [t.to_dict() for t in self.tasks],
            "owner_sovereign_contract": copy.deepcopy(self.owner_sovereign_contract),
            "receipt": copy.deepcopy(self.receipt),
        }


AnswerEvaluator = Callable[[str, str], bool]


def benchmark_specreason_vs_frontier(
    tasks: Sequence[BenchmarkTask | Mapping[str, Any]],
    engine: SpecReasonEngine,
    *,
    include_jit_only: bool = False,
    evaluator: AnswerEvaluator | None = None,
    headers: Mapping[str, str] | None = None,
    passthrough_mode: str | None = None,
) -> SpecReasonBenchmarkReport:
    """Run paired Frontier-only vs SpecReason speed, token, and accuracy benchmark."""
    if not tasks:
        raise ValueError("benchmark_specreason_vs_frontier requires at least one task")

    eval_fn: AnswerEvaluator = evaluator or answers_match
    norm_tasks = [
        t if isinstance(t, BenchmarkTask) else BenchmarkTask.from_dict(t) for t in tasks
    ]

    outcomes: list[BenchmarkTaskOutcome] = []
    f_only_elapsed_total = 0.0
    sr_elapsed_total = 0.0
    f_only_comp_tokens = 0
    sr_f_comp_tokens = 0
    f_only_total_tokens = 0
    sr_f_total_tokens = 0
    sr_jit_comp_tokens = 0
    kv_reused_total = 0

    total_jit_drafted = 0
    total_fast_accepted = 0
    total_verified_accepted = 0
    total_replaced = 0

    f_only_correct_cnt = 0
    sr_correct_cnt = 0
    jit_only_correct_cnt = 0

    jit_tok_family = str(getattr(engine.jit_backend, "tokenizer_family", "inkling-local-jit"))
    frontier_tok_family = str(
        getattr(engine.frontier_backend, "tokenizer_family", "deepseek-frontier-1214")
    )

    for task in norm_tasks:
        merged_hdrs = dict(headers or {})
        merged_hdrs.update(task.headers)

        f_res = engine.solve_frontier_only(
            task.prompt,
            headers=merged_hdrs,
            passthrough_mode=passthrough_mode,
        )
        sr_res = engine.solve(
            task.prompt,
            headers=merged_hdrs,
            passthrough_mode=passthrough_mode,
        )

        jit_ans: str | None = None
        jit_ok: bool | None = None
        if include_jit_only:
            j_res = engine.solve_jit_only(
                task.prompt,
                headers=merged_hdrs,
                passthrough_mode=passthrough_mode,
            )
            jit_ans = j_res.final_answer
            jit_ok = bool(eval_fn(j_res.final_answer, task.expected_answer))
            if jit_ok:
                jit_only_correct_cnt += 1

        f_ok = bool(eval_fn(f_res.final_answer, task.expected_answer))
        sr_ok = bool(eval_fn(sr_res.final_answer, task.expected_answer))

        if f_ok:
            f_only_correct_cnt += 1
        if sr_ok:
            sr_correct_cnt += 1

        f_only_elapsed_total += f_res.elapsed_sec
        sr_elapsed_total += sr_res.elapsed_sec
        f_only_comp_tokens += f_res.completion_tokens
        sr_f_comp_tokens += sr_res.frontier_completion_tokens
        f_only_total_tokens += f_res.total_tokens
        sr_f_total_tokens += sr_res.frontier_total_tokens
        sr_jit_comp_tokens += sr_res.jit_completion_tokens
        kv_reused_total += sr_res.kv_prefix_tokens_reused_total

        total_jit_drafted += sr_res.jit_drafted_steps
        total_fast_accepted += sr_res.fast_accepted_steps
        total_verified_accepted += sr_res.verified_accepted_steps
        total_replaced += sr_res.replaced_steps

        jit_tok_family = sr_res.jit_tokenizer_family
        frontier_tok_family = sr_res.frontier_tokenizer_family

        outcomes.append(
            BenchmarkTaskOutcome(
                task_id=task.task_id,
                category=task.category,
                expected_answer=task.expected_answer,
                frontier_only_answer=f_res.final_answer,
                specreason_answer=sr_res.final_answer,
                frontier_only_correct=f_ok,
                specreason_correct=sr_ok,
                frontier_only_elapsed_sec=f_res.elapsed_sec,
                specreason_elapsed_sec=sr_res.elapsed_sec,
                frontier_only_completion_tokens=f_res.completion_tokens,
                specreason_frontier_completion_tokens=sr_res.frontier_completion_tokens,
                specreason_jit_completion_tokens=sr_res.jit_completion_tokens,
                specreason_step_accept_rate=sr_res.step_accept_rate,
                specreason_replaced_steps=sr_res.replaced_steps,
                specreason_frontier_calls=sr_res.frontier_calls,
                jit_only_answer=jit_ans,
                jit_only_correct=jit_ok,
            )
        )

    n = len(norm_tasks)
    speedup = f_only_elapsed_total / sr_elapsed_total if sr_elapsed_total > 0.0 else 0.0
    if f_only_comp_tokens > 0:
        frontier_tokens_saved_pct = 100.0 * (1.0 - (sr_f_comp_tokens / f_only_comp_tokens))
    else:
        frontier_tokens_saved_pct = 0.0

    if f_only_total_tokens > 0:
        frontier_total_tokens_saved_pct = 100.0 * (1.0 - (sr_f_total_tokens / f_only_total_tokens))
    else:
        frontier_total_tokens_saved_pct = 0.0

    if total_jit_drafted > 0:
        step_accept_rate = (total_fast_accepted + total_verified_accepted) / total_jit_drafted
        fast_accept_rate = total_fast_accepted / total_jit_drafted
        verified_accept_rate = total_verified_accepted / total_jit_drafted
        replace_rate = total_replaced / total_jit_drafted
    else:
        step_accept_rate = 1.0
        fast_accept_rate = 1.0
        verified_accept_rate = 0.0
        replace_rate = 0.0

    acc_f = f_only_correct_cnt / n
    acc_sr = sr_correct_cnt / n
    acc_delta_pp = (acc_sr - acc_f) * 100.0
    acc_jit: float | None = (jit_only_correct_cnt / n) if include_jit_only else None
    acc_lift_jit_pp: float | None = (
        (acc_sr - acc_jit) * 100.0 if acc_jit is not None else None
    )

    contract = _owner_sovereign_contract_copy()
    receipt_payload: dict[str, Any] = {
        "total_tasks": n,
        "frontier_only_elapsed_sec": round(f_only_elapsed_total, 6),
        "specreason_elapsed_sec": round(sr_elapsed_total, 6),
        "wall_clock_speedup": round(speedup, 4),
        "frontier_tokens_saved_pct": round(frontier_tokens_saved_pct, 4),
        "frontier_total_tokens_saved_pct": round(frontier_total_tokens_saved_pct, 4),
        "step_accept_rate": round(step_accept_rate, 6),
        "fast_accept_rate": round(fast_accept_rate, 6),
        "verified_accept_rate": round(verified_accept_rate, 6),
        "replace_rate": round(replace_rate, 6),
        "accuracy_frontier_only": round(acc_f, 6),
        "accuracy_specreason": round(acc_sr, 6),
        "accuracy_delta_pp": round(acc_delta_pp, 4),
        "accuracy_jit_only": None if acc_jit is None else round(acc_jit, 6),
        "accuracy_lift_over_jit_pp": (
            None if acc_lift_jit_pp is None else round(acc_lift_jit_pp, 4)
        ),
        "frontier_only_completion_tokens": f_only_comp_tokens,
        "specreason_frontier_completion_tokens": sr_f_comp_tokens,
        "frontier_only_total_tokens": f_only_total_tokens,
        "specreason_frontier_total_tokens": sr_f_total_tokens,
        "specreason_jit_completion_tokens": sr_jit_comp_tokens,
        "kv_prefix_tokens_reused_total": kv_reused_total,
        "jit_tokenizer_family": jit_tok_family,
        "frontier_tokenizer_family": frontier_tok_family,
        "task_digests": [
            {
                "task_id": o.task_id,
                "frontier_only_correct": o.frontier_only_correct,
                "specreason_correct": o.specreason_correct,
                "specreason_replaced_steps": o.specreason_replaced_steps,
            }
            for o in outcomes
        ],
        "owner_sovereign_contract": contract,
    }
    receipt = seal_specreason_receipt(
        receipt_payload,
        schema_version=BENCHMARK_RECEIPT_SCHEMA_VERSION,
    )

    return SpecReasonBenchmarkReport(
        total_tasks=n,
        frontier_only_elapsed_sec=f_only_elapsed_total,
        specreason_elapsed_sec=sr_elapsed_total,
        wall_clock_speedup=speedup,
        frontier_tokens_saved_pct=frontier_tokens_saved_pct,
        frontier_total_tokens_saved_pct=frontier_total_tokens_saved_pct,
        step_accept_rate=step_accept_rate,
        fast_accept_rate=fast_accept_rate,
        verified_accept_rate=verified_accept_rate,
        replace_rate=replace_rate,
        accuracy_frontier_only=acc_f,
        accuracy_specreason=acc_sr,
        accuracy_delta_pp=acc_delta_pp,
        accuracy_jit_only=acc_jit,
        accuracy_lift_over_jit_pp=acc_lift_jit_pp,
        frontier_only_completion_tokens=f_only_comp_tokens,
        specreason_frontier_completion_tokens=sr_f_comp_tokens,
        frontier_only_total_tokens=f_only_total_tokens,
        specreason_frontier_total_tokens=sr_f_total_tokens,
        specreason_jit_completion_tokens=sr_jit_comp_tokens,
        kv_prefix_tokens_reused_total=kv_reused_total,
        jit_tokenizer_family=jit_tok_family,
        frontier_tokenizer_family=frontier_tok_family,
        tasks=tuple(outcomes),
        owner_sovereign_contract=contract,
        receipt=receipt,
    )


# ---------------------------------------------------------------------------
# Offline Deterministic Demo Suite & CLI (`demo`, `run`, `verify-receipt`)
# ---------------------------------------------------------------------------


def build_offline_demo_tasks() -> list[BenchmarkTask]:
    """Build a realistic 4-task reasoning suite showcasing fast-accept + Frontier error catch."""
    return [
        BenchmarkTask(
            task_id="arith_series_01",
            prompt="Calculate the sum of all integers from 1 to 20 step by step.",
            expected_answer="210",
            category="math",
        ),
        BenchmarkTask(
            task_id="modular_pow_02",
            prompt="Compute 3^5 mod 13 step by step and show your final answer.",
            expected_answer="9",
            category="number_theory",
        ),
        BenchmarkTask(
            task_id="quadratic_roots_03",
            prompt="Solve for the positive root of x^2 - 5x - 14 = 0 step by step.",
            expected_answer="7",
            category="algebra",
        ),
        BenchmarkTask(
            task_id="combinatorics_04",
            prompt="How many subsets of size 3 can be chosen from a set of 6 distinct items? Solve step by step.",
            expected_answer="20",
            category="combinatorics",
        ),
    ]


def build_offline_demo_backends(
    *,
    jit_step_delay_sec: float = 0.008,
    frontier_full_delay_sec: float = 0.095,
    frontier_verify_delay_sec: float = 0.018,
) -> tuple[CallableStepBackend, CallableStepBackend]:
    """Create deterministic offline JIT (Inkling-2-Mini) & Frontier (Frontier-MoE) demo backends."""
    # Task scripts:
    # - arith_series_01 & combinatorics_04: JIT solves cleanly on all steps (100% FAST_ACCEPT!)
    # - modular_pow_02 & quadratic_roots_03: JIT hesitates & errs on step 1 -> Frontier catches & replaces!
    jit_scripts: dict[str, list[tuple[str, tuple[float, ...]]]] = {
        "arith_series_01": [
            ("Step 1: Recall the arithmetic series formula S_n = n * (n + 1) / 2 for n = 20.", (-0.06, -0.05, -0.04, -0.07)),
            ("Step 2: Substitute n = 20 to obtain S_20 = 20 * 21 / 2 = 420 / 2.", (-0.05, -0.06, -0.04, -0.05)),
            ("Step 3: Divide 420 by 2 to get 210.\nFINAL_ANSWER: 210", (-0.04, -0.05, -0.03, -0.04)),
        ],
        "modular_pow_02": [
            ("Step 1: Compute 3^2 = 9 and 3^3 = 27 = 2*13 + 1, so 3^3 == 1 (mod 13).", (-0.07, -0.06, -0.08, -0.05)),
            # Intentional JIT error + hesitation cue ("Wait, actually") + low logprobs!
            ("Step 2: Wait, actually 3^5 = 3^3 * 3^2 = 1 * 6 = 6 mod 13? Hmm let me double check.", (-1.65, -1.90, -1.55, -2.10)),
            ("Step 3: Continuing from the established congruence modulo 13.", (-0.06, -0.05, -0.06, -0.05)),
        ],
        "quadratic_roots_03": [
            ("Step 1: Identify coefficients a = 1, b = -5, c = -14 for x^2 - 5x - 14 = 0.", (-0.05, -0.04, -0.06, -0.05)),
            # Intentional JIT discriminant slip + backtrack cue!
            ("Step 2: Wait, actually the discriminant is 25 - 56 = -31, contradiction? Let me double check.", (-1.75, -2.05, -1.60, -1.95)),
            ("Step 3: Read off the positive root from the verified factorization.", (-0.05, -0.04, -0.05, -0.04)),
        ],
        "combinatorics_04": [
            ("Step 1: The number of 3-element subsets from 6 items is C(6, 3) = 6! / (3! * 3!).", (-0.05, -0.06, -0.04, -0.05)),
            ("Step 2: Expand numerator 6 * 5 * 4 = 120 and denominator 3 * 2 * 1 = 6.", (-0.04, -0.05, -0.05, -0.04)),
            ("Step 3: Compute 120 / 6 = 20.\nFINAL_ANSWER: 20", (-0.03, -0.04, -0.04, -0.03)),
        ],
    }

    def _match_task_key(query: str) -> str:
        q = query.lower()
        if "1 to 20" in q:
            return "arith_series_01"
        if "3^5 mod 13" in q:
            return "modular_pow_02"
        if "x^2 - 5x - 14" in q:
            return "quadratic_roots_03"
        if "size 3" in q and "6" in q:
            return "combinatorics_04"
        return "arith_series_01"

    def _jit_fn(req: StepRequest) -> StepGenerationResponse:
        if jit_step_delay_sec > 0:
            time.sleep(jit_step_delay_sec)
        if req.role == "casual_bypass":
            txt = "Hello! Ready to help whenever you need."
            return StepGenerationResponse(
                text=txt,
                prompt_tokens=estimate_token_count(req.query),
                completion_tokens=estimate_token_count(txt),
                elapsed_sec=jit_step_delay_sec,
                model=DEFAULT_JIT_MODEL,
                tokenizer_family="inkling-spm-32k",
            )
        key = _match_task_key(req.query)
        prefix_joined = "\n".join(req.prefix_steps)
        # Condition step 3 on corrected vs uncorrected prefix so JIT-only gets wrong answer
        # while SpecReason (with Frontier correction in prefix) gets exact right answer!
        if key == "modular_pow_02" and req.step_index >= 2:
            if "1 * 9 = 9" in prefix_joined:
                txt = "Step 3: Therefore 3^5 mod 13 = 9.\nFINAL_ANSWER: 9"
            else:
                txt = "Step 3: Therefore 3^5 mod 13 = 6.\nFINAL_ANSWER: 6"
            lps = (-0.04, -0.05, -0.04, -0.04)
        elif key == "quadratic_roots_03" and req.step_index >= 2:
            if "(x - 7)(x + 2)" in prefix_joined or "discriminant = 81" in prefix_joined:
                txt = "Step 3: The roots are x = 7 and x = -2, so the positive root is 7.\nFINAL_ANSWER: 7"
            else:
                txt = "Step 3: No real positive root found.\nFINAL_ANSWER: none"
            lps = (-0.04, -0.05, -0.05, -0.04)
        else:
            steps = jit_scripts[key]
            idx = min(req.step_index, len(steps) - 1)
            txt, lps = steps[idx]

        p_tok = sum(estimate_token_count(m["content"]) for m in req.messages)
        return StepGenerationResponse(
            text=txt,
            prompt_tokens=p_tok,
            completion_tokens=max(24, estimate_token_count(txt)),
            elapsed_sec=jit_step_delay_sec,
            model=DEFAULT_JIT_MODEL,
            tokenizer_family="inkling-spm-32k",
            token_logprobs=lps,
        )

    frontier_full_answers: dict[str, str] = {
        "arith_series_01": (
            "Step 1: Use Gauss's arithmetic progression identity S_n = n(n+1)/2 for n = 20.\n\n"
            "Step 2: Multiply 20 * 21 = 420 and divide by 2 to obtain 210.\n\n"
            "Step 3: Verify via pairing (1+20) + (2+19) + ... + (10+11) = 10 * 21 = 210.\n"
            "FINAL_ANSWER: 210"
        ),
        "modular_pow_02": (
            "Step 1: Compute powers of 3 modulo 13: 3^1 = 3, 3^2 = 9, 3^3 = 27 == 1 (mod 13).\n\n"
            "Step 2: Write 3^5 = 3^3 * 3^2 == 1 * 9 = 9 (mod 13).\n\n"
            "Step 3: Double-check directly: 3^5 = 243 = 18 * 13 + 9, confirming remainder 9.\n"
            "FINAL_ANSWER: 9"
        ),
        "quadratic_roots_03": (
            "Step 1: For x^2 - 5x - 14 = 0, a = 1, b = -5, c = -14.\n\n"
            "Step 2: Compute discriminant = (-5)^2 - 4(1)(-14) = 25 + 56 = 81 = 9^2, giving (x - 7)(x + 2) = 0.\n\n"
            "Step 3: The roots are x = 7 and x = -2, so the positive root is 7.\n"
            "FINAL_ANSWER: 7"
        ),
        "combinatorics_04": (
            "Step 1: Count 3-subsets of a 6-element set using binomial coefficient C(6, 3) = 6! / (3! 3!).\n\n"
            "Step 2: Simplify (6 * 5 * 4) / (3 * 2 * 1) = 120 / 6 = 20.\n\n"
            "Step 3: Confirm via Pascal's triangle row 6: [1, 6, 15, 20, 15, 6, 1].\n"
            "FINAL_ANSWER: 20"
        ),
    }

    def _frontier_fn(req: StepRequest) -> StepGenerationResponse:
        key = _match_task_key(req.query)
        p_tok = sum(estimate_token_count(m["content"]) for m in req.messages)
        if req.role == "frontier_verify":
            if frontier_verify_delay_sec > 0:
                time.sleep(frontier_verify_delay_sec)
            cand = (req.candidate_step or "").lower()
            if key == "modular_pow_02" and ("1 * 6 = 6" in cand or "wait" in cand):
                txt = (
                    "SCORE: 2.0\n"
                    "VERDICT: REPLACE\n"
                    "CORRECTION: Step 2: Since 3^2 = 9 and 3^3 == 1 (mod 13), "
                    "3^5 = 3^3 * 3^2 == 1 * 9 = 9 (mod 13)."
                )
            elif key == "quadratic_roots_03" and ("-31" in cand or "contradiction" in cand):
                txt = (
                    "SCORE: 1.5\n"
                    "VERDICT: REPLACE\n"
                    "CORRECTION: Step 2: Watch the sign of -4ac: discriminant = (-5)^2 - 4(1)(-14) = 25 + 56 = 81, "
                    "factoring as (x - 7)(x + 2) = 0."
                )
            else:
                txt = "SCORE: 9.5\nVERDICT: ACCEPT\nCORRECTION: NONE"
            return StepGenerationResponse(
                text=txt,
                prompt_tokens=p_tok,
                completion_tokens=estimate_token_count(txt),
                elapsed_sec=frontier_verify_delay_sec,
                model=DEFAULT_FRONTIER_MODEL,
                tokenizer_family="deepseek-bpe-128k",
            )

        if frontier_full_delay_sec > 0:
            time.sleep(frontier_full_delay_sec)
        txt = frontier_full_answers[key]
        return StepGenerationResponse(
            text=txt,
            prompt_tokens=p_tok,
            completion_tokens=max(140, estimate_token_count(txt) * 2),
            elapsed_sec=frontier_full_delay_sec,
            model=DEFAULT_FRONTIER_MODEL,
            tokenizer_family="deepseek-bpe-128k",
        )

    return (
        CallableStepBackend(_jit_fn, model=DEFAULT_JIT_MODEL, tokenizer_family="inkling-spm-32k"),
        CallableStepBackend(
            _frontier_fn,
            model=DEFAULT_FRONTIER_MODEL,
            tokenizer_family="deepseek-bpe-128k",
        ),
    )


def run_offline_demo(
    *,
    jit_step_delay_sec: float = 0.008,
    frontier_full_delay_sec: float = 0.095,
    frontier_verify_delay_sec: float = 0.018,
    include_jit_only: bool = True,
) -> SpecReasonBenchmarkReport:
    """Run the self-contained offline SpecReason vs Frontier-only demonstration."""
    jit_be, frontier_be = build_offline_demo_backends(
        jit_step_delay_sec=jit_step_delay_sec,
        frontier_full_delay_sec=frontier_full_delay_sec,
        frontier_verify_delay_sec=frontier_verify_delay_sec,
    )
    engine = SpecReasonEngine(jit_be, frontier_be)
    return benchmark_specreason_vs_frontier(
        build_offline_demo_tasks(),
        engine,
        include_jit_only=include_jit_only,
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "SpecReason Cross-Tokenizer Step-Level Speculative Reasoning Proxy "
            "(Inkling-2-Mini JIT + Frontier-MoE-Flash Frontier — Pure Python Stdlib)"
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run offline paired SpecReason vs Frontier benchmark demo.")
    p_demo.add_argument("--jit-delay-sec", type=float, default=0.008)
    p_demo.add_argument("--frontier-delay-sec", type=float, default=0.095)
    p_demo.add_argument("--verify-delay-sec", type=float, default=0.018)
    p_demo.add_argument("--out-receipt", default=None, help="Optional path to save sealed JSON receipt.")

    p_run = sub.add_parser(
        "run",
        help="Run a prompt or JSON benchmark task file against OpenAI-compatible JIT & Frontier endpoints.",
    )
    p_run.add_argument("--prompt", default=None, help="Single query prompt to solve.")
    p_run.add_argument("--tasks", default=None, help="Path to JSON benchmark tasks file (list or {'tasks': [...]}) .")
    p_run.add_argument("--jit-url", default=DEFAULT_JIT_URL)
    p_run.add_argument("--jit-model", default=DEFAULT_JIT_MODEL)
    p_run.add_argument("--jit-api-key", default=None)
    p_run.add_argument("--frontier-url", default=DEFAULT_FRONTIER_URL)
    p_run.add_argument("--frontier-model", default=DEFAULT_FRONTIER_MODEL)
    p_run.add_argument("--frontier-api-key", default=None)
    p_run.add_argument("--verify-threshold", type=float, default=DEFAULT_VERIFY_THRESHOLD)
    p_run.add_argument("--score-threshold", type=float, default=DEFAULT_SCORE_THRESHOLD)
    p_run.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    p_run.add_argument("--verify-checkpoint-interval", type=int, default=0)
    p_run.add_argument("--raw-passthrough-mode", action="store_true", help="Send X-ExoCore-Mode: raw owner passthrough.")
    p_run.add_argument("--include-jit-only", action="store_true", help="Also score JIT-only baseline in benchmark mode.")
    p_run.add_argument("--out-receipt", default=None, help="Optional path to save sealed JSON receipt.")

    p_ver = sub.add_parser("verify-receipt", help="Verify SHA-256 integrity of a SpecReason receipt JSON file.")
    p_ver.add_argument("receipt_path", help="Path to sealed receipt or report JSON file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        report = run_offline_demo(
            jit_step_delay_sec=float(args.jit_delay_sec),
            frontier_full_delay_sec=float(args.frontier_delay_sec),
            frontier_verify_delay_sec=float(args.verify_delay_sec),
            include_jit_only=True,
        )
        ver = verify_specreason_receipt(report)
        if args.out_receipt:
            Path(args.out_receipt).write_text(
                json.dumps(report.receipt, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        summary = report.to_dict()
        summary["receipt_verification"] = ver
        print(json.dumps(summary, indent=2))
        return 0 if ver["valid"] else 1

    if args.command == "run":
        if not args.prompt and not args.tasks:
            parser.error("`run` requires either --prompt or --tasks")
        jit_key = args.jit_api_key or os.environ.get("JIT_API_KEY") or os.environ.get("OPENAI_API_KEY")
        frontier_key = (
            args.frontier_api_key
            or os.environ.get("FRONTIER_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        passthrough_mode = "raw" if args.raw_passthrough_mode else None
        jit_client = OpenAIStepClient(
            base_url=args.jit_url,
            model=args.jit_model,
            api_key=jit_key,
            passthrough_mode=passthrough_mode,
            tokenizer_family=f"jit:{args.jit_model}",
        )
        frontier_client = OpenAIStepClient(
            base_url=args.frontier_url,
            model=args.frontier_model,
            api_key=frontier_key,
            passthrough_mode=passthrough_mode,
            tokenizer_family=f"frontier:{args.frontier_model}",
        )
        cfg = SpecReasonConfig(
            verify_threshold=float(args.verify_threshold),
            score_threshold=float(args.score_threshold),
            max_steps=int(args.max_steps),
            verify_checkpoint_interval=int(args.verify_checkpoint_interval),
        )
        engine = SpecReasonEngine(jit_client, frontier_client, config=cfg)

        if args.tasks:
            raw_doc = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
            task_list = raw_doc["tasks"] if isinstance(raw_doc, Mapping) else raw_doc
            report = benchmark_specreason_vs_frontier(
                task_list,
                engine,
                include_jit_only=bool(args.include_jit_only),
                passthrough_mode=passthrough_mode,
            )
            if args.out_receipt:
                Path(args.out_receipt).write_text(
                    json.dumps(report.receipt, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            print(json.dumps(report.to_dict(), indent=2))
            return 0

        res = engine.solve(args.prompt, passthrough_mode=passthrough_mode)
        if args.out_receipt:
            Path(args.out_receipt).write_text(
                json.dumps(res.receipt, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.command == "verify-receipt":
        doc = json.loads(Path(args.receipt_path).read_text(encoding="utf-8"))
        ver = verify_specreason_receipt(doc)
        print(json.dumps(ver, indent=2))
        return 0 if ver["valid"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_specreason_cross_tokenizer_proxy",
        "description": (
            "Step-level cross-tokenizer speculative reasoning engine pairing a fast local JIT "
            "reasoning drafter with a frozen frontier verifier via exact uncertainty gating and SHA-256 receipts."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["offline_benchmark", "detect_uncertainty", "verify_receipt"],
                    "default": "offline_benchmark",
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
    """Unified ExoCore deterministic dispatcher for SpecReason cross-tokenizer proxy."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'offline_benchmark')
        if act == "offline_benchmark":
            report = run_offline_demo(
                jit_step_delay_sec=float(p.get("jit_step_delay_sec", 0.0)),
                frontier_full_delay_sec=float(p.get("frontier_full_delay_sec", 0.0)),
                frontier_verify_delay_sec=float(p.get("frontier_verify_delay_sec", 0.0)),
                include_jit_only=bool(p.get("include_jit_only", True)),
            )
            rep_dict = report.to_dict() if hasattr(report, "to_dict") else dict(report)
            ver = verify_specreason_receipt(rep_dict.get("receipt", rep_dict))
            ver_ok = bool(ver[0]) if isinstance(ver, tuple) else bool(ver.get("valid", True))
            out: dict[str, Any] = {
                "ok": ver_ok,
                "engine": "specreason_cross_tokenizer_proxy",
                "action": act,
                "receipt_verified": ver_ok,
                "report": rep_dict,
            }
        elif act == "detect_uncertainty":
            text_step = str(p.get("text", "Wait, let me double-check this step."))
            assess = detect_step_uncertainty(text_step)
            out = {
                "ok": True,
                "engine": "specreason_cross_tokenizer_proxy",
                "action": act,
                "assessment": assess.to_dict() if hasattr(assess, "to_dict") else dataclasses.asdict(assess),
            }
        elif act == "verify_receipt":
            ver = verify_specreason_receipt(p.get("receipt", {}))
            ver_ok = bool(ver[0]) if isinstance(ver, tuple) else bool(ver.get("valid", False))
            out = {"ok": ver_ok, "engine": "specreason_cross_tokenizer_proxy", "action": act, "verification": ver}
        else:
            out = {"ok": False, "engine": "specreason_cross_tokenizer_proxy", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "specreason_cross_tokenizer_proxy", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err
