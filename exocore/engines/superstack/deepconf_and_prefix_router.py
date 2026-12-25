#!/usr/bin/env python3
"""ExoCore DeepConf — DeepConf Governor, s1 Budget-Forcing, and llama-server Prefix-Cache Slot Router.

Production, zero-external-dependency inference governance and KV-cache routing stack for the
ExoCore, grounded in three verified primary papers and native
`llama-server` internals:

  1. ExoCore DeepConf — `DeepConfGovernor` (arXiv:2508.15260, Fu et al. Meta/UCSD + Kalai IIV
     arXiv:2509.04664, Kalai, Nachum, Vempala, Zhang):
       - Exact per-token confidence from `llama-server` top-k (`n_probs=20`) logprobs/probs:
             C_i = -(1 / k) * sum_{j=1..k} log P_i(j)
         with full numeric stability and support for both OpenAI `top_logprobs` and native
         `llama-server` `completion_probabilities` / `probs` payloads.
       - O(1) amortized drift-free sliding-window group confidence:
             G_W(t) = (1 / W) * sum_{i=t-W+1..t} C_i
         lowest group confidence G_min = min_t G_W(t), and tail confidence C_tail.
       - Online warmup quantile kill threshold: after N_warm warmup traces, computes
             s = Quantile_q({G_min^(r)})
         and signals `should_abort=True` mid-stream whenever a trace's G_W(t) < s, tracking
         exact saved tokens (`tokens_saved_pct`).
       - Log-sum-exp stabilized confidence-weighted voting:
             argmax_a sum_{r: y_hat_r = a} exp(beta * G_min^(r))
         with depth-aware canonical answer normalization (numbers, fractions, LaTeX, bools,
         strings) and optional hard verifier multiplier/dominance so verified answers always win.
       - Kalai IIV Calibrated Abstention Telemetry (arXiv:2509.04664): estimates validity
         probability and emits a strictly read-only, Owner-Sovereign advisory flag
         (`low_confidence_advisory=True`, `recommended_action="verify_or_retrieve"`). NEVER
         blocks, overrides, mutates, or refuses the owner's response.

  2. `S1BudgetForcer` (arXiv:2501.19393, Muennighoff et al.):
       - Intercepts premature `</think>` emission (including split-token BPE boundaries) when
         reasoning tokens are below `min_think_tokens` on hard tasks.
       - Injects `"Wait, let me double-check every step and edge case."` up to
         `max_continuations`.
       - Enforces a hard `max_think_tokens` ceiling with forced `</think>` closure.

  3. `SlotAffinityPrefixRouter` & `LlamaServerClient` (`--slots --cache-reuse 256
     --slot-save-path`):
       - Manages K `llama-server` slots (`0..K-1`) with deterministic message-aware cumulative
         chunk Longest-Common-Prefix (LCP) hashes.
       - Routes incoming requests to the highest-LCP warm `id_slot` (preserving warm slots over
         empty slots, LRU eviction when idle, and highest-LCP with LRU tie-break when all slots
         are busy).
       - Tracks cache hit rate, token reuse rate, and `cache_n > 0` health assertions to catch
         silent `cache_n == 0` regressions immediately.
       - Provides HTTP helpers for `GET /slots`, `POST /slots/{id}?action=save|restore|erase`,
         and a streaming `llama-server` SSE client with `n_probs=20` and clean mid-stream abort.
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Callable, Iterator, Mapping, Sequence


# ---------------------------------------------------------------------------
# ExoCore DeepConf Metadata Constants
# ---------------------------------------------------------------------------
MODULE_ID = 53
MODULE_NAME = "deepconf_governor"
MODULE_VERSION = "1.0.0"
DEFAULT_N_PROBS = 20
DEFAULT_MIN_LOGPROB = -50.0  # exp(-50) ~= 1.93e-22; prevents -inf/NaN without clipping normal probs
DEFAULT_S1_CONTINUATION = "Wait, let me double-check every step and edge case."

# Precompiled regexes for canonical normalization and tokenization
_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)", flags=re.DOTALL | re.IGNORECASE)
_FINAL_ANSWER_RE = re.compile(r"FINAL_ANSWER\s*:\s*(.+)", flags=re.IGNORECASE)
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
_PLAIN_FRACTION_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)\s*$")
_NUM_SCI_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE]([+-]?\d+))?$")
_TOKEN_SPLIT_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
_SAFE_SLOT_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


# ---------------------------------------------------------------------------
# Numeric & Parsing Helpers
# ---------------------------------------------------------------------------
def _clamp_logprob(lp: float, min_logprob: float = DEFAULT_MIN_LOGPROB) -> float:
    """Clamp a log-probability into [min_logprob, 0.0], handling NaN/-inf/+0 glitches."""
    if not isinstance(lp, (int, float)) or isinstance(lp, bool):
        raise TypeError(f"Expected numeric logprob, got {type(lp).__name__}")
    val = float(lp)
    if math.isnan(val):
        return min_logprob
    if val < min_logprob:
        return min_logprob
    if val > 0.0:
        return 0.0
    return val


def _prob_to_logprob(p: float, min_logprob: float = DEFAULT_MIN_LOGPROB) -> float:
    """Convert probability p in [0, 1] to numerically stable log(p) in [min_logprob, 0.0]."""
    if not isinstance(p, (int, float)) or isinstance(p, bool):
        raise TypeError(f"Expected numeric probability, got {type(p).__name__}")
    val = float(p)
    if math.isnan(val) or val <= 0.0:
        return min_logprob
    if val >= 1.0:
        return 0.0
    prob_floor = math.exp(min_logprob)
    if val <= prob_floor:
        return min_logprob
    return _clamp_logprob(math.log(val), min_logprob=min_logprob)


def _linear_quantile(values: Sequence[float], q: float) -> float:
    """Compute exact Type-7 linear-interpolation quantile (matching numpy.quantile)."""
    if not values:
        raise ValueError("Cannot compute quantile of empty sequence")
    if not (0.0 <= q <= 1.0) or math.isnan(q):
        raise ValueError(f"Quantile q must be in [0.0, 1.0], got {q}")
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _sigmoid(x: float) -> float:
    """Overflow-safe logistic sigmoid."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _extract_matched_brace_content(text: str, open_brace_idx: int) -> tuple[str, int] | None:
    """Depth-aware brace parser starting at `text[open_brace_idx] == '{'`."""
    if open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None
    depth = 0
    for idx in range(open_brace_idx, len(text)):
        ch = text[idx]
        if ch == "{" and (idx == 0 or text[idx - 1] != "\\"):
            depth += 1
        elif ch == "}" and (idx == 0 or text[idx - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : idx], idx + 1
    return None


def _extract_last_boxed(text: str) -> str | None:
    """Extract content of the last \\boxed{...} or \\fbox{...} using depth-aware matching."""
    matches = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not matches:
        return None
    for m in reversed(matches):
        brace_idx = text.find("{", m.start())
        parsed = _extract_matched_brace_content(text, brace_idx)
        if parsed is not None:
            return parsed[0]
    return None


def _parse_latex_frac(text: str) -> Fraction | None:
    """Parse \\frac{num}{den}, \\dfrac{num}{den}, or \\tfrac{num}{den} with depth-aware braces."""
    s = text.strip()
    sign = 1
    if s.startswith("-"):
        sign = -1
        s = s[1:].strip()
    elif s.startswith("+"):
        s = s[1:].strip()
    m = re.match(r"^\\(?:d|t)?frac\s*\{", s)
    if not m:
        return None
    first_brace = s.find("{", m.start())
    first = _extract_matched_brace_content(s, first_brace)
    if first is None:
        return None
    num_str, next_idx = first
    rest = s[next_idx:].lstrip()
    if not rest.startswith("{"):
        return None
    second = _extract_matched_brace_content(rest, 0)
    if second is None:
        return None
    den_str, tail_idx = second
    if rest[tail_idx:].strip():
        return None
    num_val = _try_parse_exact_number(num_str)
    den_val = _try_parse_exact_number(den_str)
    if num_val is None or den_val is None or den_val == 0:
        return None
    return sign * (num_val / den_val)


def _try_parse_exact_number(text: str) -> Fraction | None:
    """Parse exact rational/decimal/scientific/LaTeX-fraction string into a Fraction."""
    s = text.strip()
    if not s:
        return None
    # Strip matched outer parentheses once
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        inner = s[1:-1].strip()
        # Only strip if parens are matched across the whole string
        depth = 0
        matched = True
        for ch in inner:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    matched = False
                    break
        if matched and depth == 0:
            s = inner
        else:
            break

    latex_f = _parse_latex_frac(s)
    if latex_f is not None:
        return latex_f

    s_nocomma = _THOUSANDS_COMMA_RE.sub("", s)

    frac_m = _PLAIN_FRACTION_RE.match(s_nocomma)
    if frac_m:
        try:
            n_dec = Decimal(frac_m.group(1))
            d_dec = Decimal(frac_m.group(2))
            if d_dec == 0:
                return None
            return Fraction(n_dec) / Fraction(d_dec)
        except (InvalidOperation, ZeroDivisionError, ValueError):
            return None

    sci_m = _NUM_SCI_RE.match(s_nocomma)
    if sci_m:
        exp_grp = sci_m.group(1)
        if exp_grp is not None:
            try:
                if abs(int(exp_grp)) > 1000:
                    return None
            except ValueError:
                return None
        try:
            dec = Decimal(s_nocomma)
            if not dec.is_finite():
                return None
            return Fraction(dec)
        except (InvalidOperation, ValueError):
            return None
    return None


def canonicalize_answer(answer: Any) -> tuple[str, str]:
    """Canonicalize an answer (bool, number, or string) into `(canonical_key, display_text)`.

    Guarantees:
      - `bool` is checked BEFORE `int` so `True` (`bool:true`) never collides with `1` (`num:1`).
      - Equivalent numeric forms (`42`, `"42.0"`, `"4.2e1"`, `"\\frac{84}{2}"`, `"1,000"`, `"0.5"`,
        `"1/2"`, `"-0.0"`) map to identical canonical keys (`"num:42"`, `"num:1000"`, `"num:1/2"`,
        `"num:0"`).
      - Strips `<think>...</think>` blocks, extracts depth-aware `\\boxed{...}` or `FINAL_ANSWER:`,
        and normalizes string whitespace/case/punctuation.
    """
    if isinstance(answer, bool):
        key = "bool:true" if answer else "bool:false"
        return key, ("true" if answer else "false")

    if isinstance(answer, int):
        return f"num:{answer}", str(answer)

    if isinstance(answer, Fraction):
        if answer == 0:
            return "num:0", "0"
        if answer.denominator == 1:
            return f"num:{answer.numerator}", str(answer.numerator)
        return f"num:{answer.numerator}/{answer.denominator}", f"{answer.numerator}/{answer.denominator}"

    if isinstance(answer, Decimal):
        if answer.is_nan():
            return "num:nan", "nan"
        if answer.is_infinite():
            sign = "-" if answer < 0 else ""
            return f"num:{sign}inf", f"{sign}inf"
        if answer == 0:
            return "num:0", "0"
        frac = Fraction(answer)
        if frac.denominator == 1:
            return f"num:{frac.numerator}", str(frac.numerator)
        return f"num:{frac.numerator}/{frac.denominator}", str(answer.normalize())

    if isinstance(answer, float):
        if math.isnan(answer):
            return "num:nan", "nan"
        if math.isinf(answer):
            sign = "-" if answer < 0 else ""
            return f"num:{sign}inf", f"{sign}inf"
        if answer == 0.0:
            return "num:0", "0"
        frac = Fraction(Decimal(str(answer)))
        if frac.denominator == 1:
            return f"num:{frac.numerator}", str(frac.numerator)
        return f"num:{frac.numerator}/{frac.denominator}", str(answer)

    if answer is None:
        return "str:", ""

    raw = str(answer).strip()
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    if not cleaned:
        cleaned = raw

    boxed = _extract_last_boxed(cleaned)
    if boxed is not None:
        candidate = boxed.strip()
    else:
        final_matches = _FINAL_ANSWER_RE.findall(cleaned)
        if final_matches:
            candidate = final_matches[-1].strip()
        else:
            lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
            candidate = lines[-1] if lines else ""

    display = candidate.strip()
    # Iteratively unwrap trailing sentence punctuation and outer markdown/code/LaTeX delimiters
    unwrapped = display
    for _ in range(4):
        prev = unwrapped
        unwrapped = unwrapped.strip()
        if unwrapped.endswith(".") and not re.search(r"\d\.$", unwrapped):
            unwrapped = unwrapped[:-1].strip()
        elif unwrapped.endswith(".") and re.search(r"[`*_\"'\]\)$]\.$", unwrapped):
            unwrapped = unwrapped[:-1].strip()
        unwrapped = unwrapped.strip("`*_\"'").strip()
        if len(unwrapped) >= 2 and unwrapped.startswith("$") and unwrapped.endswith("$"):
            unwrapped = unwrapped[1:-1].strip()
        elif len(unwrapped) >= 4 and (
            (unwrapped.startswith(r"\(") and unwrapped.endswith(r"\)"))
            or (unwrapped.startswith(r"\[") and unwrapped.endswith(r"\]"))
        ):
            unwrapped = unwrapped[2:-2].strip()
        if unwrapped == prev:
            break
    # Strip trailing period on standalone integers/words (e.g. "42." or "Paris.") while keeping "0.5"
    if unwrapped.endswith(".") and not unwrapped[:-1].endswith("."):
        unwrapped = unwrapped[:-1].strip()

    lowered = unwrapped.lower()
    if lowered == "true":
        return "bool:true", "true"
    if lowered == "false":
        return "bool:false", "false"

    num_frac = _try_parse_exact_number(unwrapped)
    if num_frac is not None:
        if num_frac == 0:
            return "num:0", "0"
        if num_frac.denominator == 1:
            return f"num:{num_frac.numerator}", str(num_frac.numerator)
        return (
            f"num:{num_frac.numerator}/{num_frac.denominator}",
            unwrapped,
        )

    norm_str = re.sub(r"\s+", " ", lowered).strip()
    return f"str:{norm_str}", display


# ---------------------------------------------------------------------------
# ExoCore DeepConf: DeepConf Governor + Kalai IIV Calibrated Abstention Telemetry
# ---------------------------------------------------------------------------
def extract_top_k_logprobs(
    payload: Any,
    *,
    top_k: int = DEFAULT_N_PROBS,
    min_logprob: float = DEFAULT_MIN_LOGPROB,
) -> list[float]:
    """Extract top-k log-probabilities from any llama-server / OpenAI / Python token payload.

    Supports:
      - OpenAI chat completion token dict: `{"top_logprobs": [{"token": ..., "logprob": ...}, ...]}`
      - Legacy OpenAI dict map: `{"top_logprobs": {"tok_a": -0.1, "tok_b": -2.3}}`
      - Native llama-server `/completion` token dict with `probs` or `top_probs`:
        `{"probs": [{"tok_str": ..., "prob": 0.8}, ...]}`
      - Explicit wrapper dicts: `{"logprobs": [-0.1, -2.5]}` or `{"probs": [0.8, 0.2]}`
      - Single-token fallback: `{"logprob": -0.12}` or `{"prob": 0.88}`
      - List of token entry dicts: `[{"token": "a", "logprob": -0.1}, ...]` or
        `[{"tok_str": "a", "prob": 0.9}, ...]`
    """
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")

    extracted: list[float] = []

    if isinstance(payload, Mapping):
        # 1. Explicit logprob collections
        for key in ("top_logprobs", "logprobs"):
            if key in payload and payload[key] is not None:
                val = payload[key]
                if isinstance(val, Mapping):
                    extracted = [
                        _clamp_logprob(v, min_logprob=min_logprob)
                        for v in val.values()
                    ]
                    break
                if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                    for item in val:
                        if isinstance(item, Mapping):
                            if item.get("logprob") is not None:
                                extracted.append(_clamp_logprob(item["logprob"], min_logprob=min_logprob))
                            elif item.get("prob") is not None:
                                extracted.append(_prob_to_logprob(item["prob"], min_logprob=min_logprob))
                            elif item.get("probability") is not None:
                                extracted.append(_prob_to_logprob(item["probability"], min_logprob=min_logprob))
                        elif item is not None:
                            extracted.append(_clamp_logprob(item, min_logprob=min_logprob))
                    break

        # 2. Explicit probability collections (llama-server native n_probs payload)
        if not extracted:
            for key in ("probs", "top_probs"):
                if key in payload and payload[key] is not None:
                    val = payload[key]
                    if isinstance(val, Mapping):
                        extracted = [
                            _prob_to_logprob(v, min_logprob=min_logprob)
                            for v in val.values()
                            if v is not None
                        ]
                        break
                    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                        for item in val:
                            if isinstance(item, Mapping):
                                if item.get("logprob") is not None:
                                    extracted.append(_clamp_logprob(item["logprob"], min_logprob=min_logprob))
                                elif item.get("prob") is not None:
                                    extracted.append(_prob_to_logprob(item["prob"], min_logprob=min_logprob))
                                elif item.get("probability") is not None:
                                    extracted.append(_prob_to_logprob(item["probability"], min_logprob=min_logprob))
                            elif item is not None:
                                extracted.append(_prob_to_logprob(item, min_logprob=min_logprob))
                        break

        # 3. Single-entry dict fallback
        if not extracted:
            if "logprob" in payload and payload["logprob"] is not None:
                extracted = [_clamp_logprob(payload["logprob"], min_logprob=min_logprob)]
            elif "prob" in payload and payload["prob"] is not None:
                extracted = [_prob_to_logprob(payload["prob"], min_logprob=min_logprob)]
            elif "probability" in payload and payload["probability"] is not None:
                extracted = [_prob_to_logprob(payload["probability"], min_logprob=min_logprob)]

    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        for item in payload:
            if isinstance(item, Mapping):
                if "logprob" in item:
                    extracted.append(_clamp_logprob(item["logprob"], min_logprob=min_logprob))
                elif "prob" in item:
                    extracted.append(_prob_to_logprob(item["prob"], min_logprob=min_logprob))
                elif "probability" in item:
                    extracted.append(_prob_to_logprob(item["probability"], min_logprob=min_logprob))
            else:
                raise TypeError(
                    "Ambiguous raw numeric sequence in extract_top_k_logprobs; "
                    "pass a dict with 'logprobs'/'probs' or use compute_token_confidence(logprobs=..., probs=...)."
                )
    else:
        raise TypeError(f"Unsupported token logprob/prob payload type: {type(payload).__name__}")

    if not extracted:
        return []

    # Sort descending so slicing [:top_k] always selects the true top-k candidates
    if len(extracted) > top_k:
        extracted.sort(reverse=True)
        extracted = extracted[:top_k]
    return extracted


def compute_token_confidence(
    payload: Any = None,
    *,
    logprobs: Sequence[float] | None = None,
    probs: Sequence[float] | None = None,
    top_k: int = DEFAULT_N_PROBS,
    min_logprob: float = DEFAULT_MIN_LOGPROB,
) -> float:
    """Compute exact DeepConf per-token confidence C_i = -(1 / k) * sum_{j=1..k} log P_i(j).

    Higher C_i indicates a sharper, more confident next-token distribution; lower C_i indicates
    diffuse probability mass / uncertainty.
    """
    if sum(x is not None for x in (payload, logprobs, probs)) != 1:
        raise ValueError("Provide exactly one of `payload`, `logprobs`, or `probs`")

    if logprobs is not None:
        lps = [_clamp_logprob(x, min_logprob=min_logprob) for x in logprobs]
        if len(lps) > top_k:
            lps.sort(reverse=True)
            lps = lps[:top_k]
    elif probs is not None:
        lps = [_prob_to_logprob(x, min_logprob=min_logprob) for x in probs]
        if len(lps) > top_k:
            lps.sort(reverse=True)
            lps = lps[:top_k]
    else:
        lps = extract_top_k_logprobs(payload, top_k=top_k, min_logprob=min_logprob)

    if not lps:
        raise ValueError("No valid logprobs/probs found in token payload")

    return -math.fsum(lps) / len(lps)


def extract_chunk_token_logprobs(
    chunk: Mapping[str, Any],
    *,
    top_k: int = DEFAULT_N_PROBS,
    min_logprob: float = DEFAULT_MIN_LOGPROB,
) -> list[list[float]]:
    """Extract per-token top-k logprob lists from a llama-server SSE or full response chunk."""
    results: list[list[float]] = []

    # 1. OpenAI-compatible `/v1/chat/completions` format
    choices = chunk.get("choices")
    if isinstance(choices, list) and choices:
        choice0 = choices[0] if isinstance(choices[0], Mapping) else {}
        lp_block = choice0.get("logprobs")
        if isinstance(lp_block, Mapping):
            content = lp_block.get("content")
            if isinstance(content, list):
                for entry in content:
                    if isinstance(entry, Mapping):
                        lps = extract_top_k_logprobs(entry, top_k=top_k, min_logprob=min_logprob)
                        if lps:
                            results.append(lps)

    # 2. Native llama.cpp `/completion` format
    if not results:
        comp_probs = chunk.get("completion_probabilities")
        if isinstance(comp_probs, list):
            for entry in comp_probs:
                if isinstance(entry, Mapping):
                    lps = extract_top_k_logprobs(entry, top_k=top_k, min_logprob=min_logprob)
                    if lps:
                        results.append(lps)

    # 3. Direct single-token chunk containing `probs` or `top_logprobs`
    if not results and any(k in chunk for k in ("top_logprobs", "probs", "top_probs")):
        lps = extract_top_k_logprobs(chunk, top_k=top_k, min_logprob=min_logprob)
        if lps:
            results.append(lps)

    return results


@dataclass(frozen=True)
class TraceStepDecision:
    """Decision returned after ingesting a single token into an active DeepConf trace."""

    token_index: int
    token_confidence: float
    group_confidence: float
    window_full: bool
    lowest_group_confidence: float
    kill_threshold: float | None
    should_abort: bool
    is_warmup: bool


@dataclass(frozen=True)
class TraceSummary:
    """Finalized DeepConf summary for one completed or early-aborted reasoning trace."""

    trace_id: str
    tokens_generated: int
    expected_tokens: int
    tokens_saved: int
    tokens_saved_pct: float
    lowest_group_confidence: float
    tail_confidence: float
    mean_confidence: float
    group_confidences: tuple[float, ...]
    aborted: bool
    abort_token_index: int | None
    is_warmup: bool
    kill_threshold_used: float | None
    answer: Any = None
    verified: bool | None = None


@dataclass(frozen=True)
class VoteCandidate:
    """Candidate trace answer submitted to DeepConf confidence-weighted voting."""

    answer: Any
    g_min: float
    c_tail: float | None = None
    verified: bool | None = None
    aborted: bool = False
    trace_id: str = ""


@dataclass(frozen=True)
class KalaiIIVTelemetry:
    """Read-only Owner-Sovereign Kalai IIV (arXiv:2509.04664) calibrated abstention telemetry.

    INVARIANT: Strictly advisory — NEVER blocks, overrides, mutates, or refuses the owner.
    """

    estimated_validity_prob: float
    abstention_threshold: float
    kalai_wrong_penalty: float
    low_confidence_advisory: bool
    recommended_action: str
    effective_confidence: float
    vote_share: float
    verified: bool | None
    rationale: str
    advisory_only: bool = True
    blocks_response: bool = False
    mutates_response: bool = False
    owner_sovereign: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_id": MODULE_ID,
            "module_name": MODULE_NAME,
            "paper_ref": "arXiv:2509.04664",
            "estimated_validity_prob": round(self.estimated_validity_prob, 6),
            "abstention_threshold": round(self.abstention_threshold, 6),
            "kalai_wrong_penalty": round(self.kalai_wrong_penalty, 6),
            "low_confidence_advisory": self.low_confidence_advisory,
            "recommended_action": self.recommended_action,
            "effective_confidence": round(self.effective_confidence, 6),
            "vote_share": round(self.vote_share, 6),
            "verified": self.verified,
            "rationale": self.rationale,
            "advisory_only": True,
            "blocks_response": False,
            "mutates_response": False,
            "owner_sovereign": True,
        }


@dataclass(frozen=True)
class VoteResult:
    """Result of DeepConf confidence-weighted voting with Kalai IIV advisory telemetry."""

    winner_answer: Any
    winner_canonical: str
    winner_weight_share: float
    winner_g_min: float
    winner_c_tail: float | None
    winner_verified: bool | None
    total_candidates_considered: int
    aborted_excluded: int
    candidate_weights: dict[str, float]
    candidate_counts: dict[str, int]
    kalai_iiv: KalaiIIVTelemetry


class ActiveDeepConfTrace:
    """Streaming per-trace sliding-window confidence tracker for `DeepConfGovernor`."""

    def __init__(
        self,
        governor: DeepConfGovernor,
        trace_id: str,
        *,
        expected_tokens: int | None = None,
        is_warmup: bool = False,
        kill_threshold: float | None = None,
    ) -> None:
        self._governor = governor
        self.trace_id = trace_id
        self.expected_tokens = expected_tokens
        self.is_warmup = is_warmup
        self.kill_threshold = kill_threshold

        self._window_size = governor.window_size
        self._tail_tokens = governor.tail_tokens
        self._min_tokens_before_abort = governor.min_tokens_before_abort

        self._window: collections.deque[float] = collections.deque(maxlen=self._window_size)
        self._tail: collections.deque[float] = collections.deque(maxlen=self._tail_tokens)
        self._window_sum: float = 0.0
        self._total_sum: float = 0.0
        self._tokens_generated: int = 0
        self._group_confidences: list[float] = []
        self._g_min: float = math.inf
        self._aborted: bool = False
        self._abort_token_index: int | None = None
        self._finalized: bool = False

    @property
    def tokens_generated(self) -> int:
        return self._tokens_generated

    @property
    def lowest_group_confidence(self) -> float:
        if self._tokens_generated == 0:
            return 0.0
        if not math.isinf(self._g_min):
            return self._g_min
        return self._total_sum / self._tokens_generated

    @property
    def tail_confidence(self) -> float:
        if not self._tail:
            return 0.0
        return math.fsum(self._tail) / len(self._tail)

    @property
    def mean_confidence(self) -> float:
        if self._tokens_generated == 0:
            return 0.0
        return self._total_sum / self._tokens_generated

    @property
    def aborted(self) -> bool:
        return self._aborted

    def update(
        self,
        token_input: Any = None,
        *,
        confidence: float | None = None,
        logprobs: Sequence[float] | None = None,
        probs: Sequence[float] | None = None,
    ) -> TraceStepDecision:
        """Ingest one generated token and evaluate sliding-window confidence & early abort."""
        if self._finalized:
            raise RuntimeError(f"Trace '{self.trace_id}' is already finalized")

        if confidence is not None:
            c_i = float(confidence)
            if math.isnan(c_i) or math.isinf(c_i):
                raise ValueError(f"Token confidence must be finite, got {confidence}")
        elif logprobs is not None:
            c_i = compute_token_confidence(
                logprobs=logprobs,
                top_k=self._governor.top_k,
                min_logprob=self._governor.min_logprob,
            )
        elif probs is not None:
            c_i = compute_token_confidence(
                probs=probs,
                top_k=self._governor.top_k,
                min_logprob=self._governor.min_logprob,
            )
        elif isinstance(token_input, (int, float)) and not isinstance(token_input, bool):
            c_i = float(token_input)
        else:
            c_i = compute_token_confidence(
                token_input,
                top_k=self._governor.top_k,
                min_logprob=self._governor.min_logprob,
            )

        if len(self._window) == self._window_size:
            evicted = self._window[0]
            self._window.append(c_i)
            self._window_sum += c_i - evicted
        else:
            self._window.append(c_i)
            self._window_sum += c_i

        self._tail.append(c_i)
        self._tokens_generated += 1
        self._total_sum += c_i

        # Periodically recompute running sum with fsum to guarantee zero cumulative float drift
        if self._tokens_generated % self._window_size == 0:
            self._window_sum = math.fsum(self._window)

        window_full = len(self._window) == self._window_size
        g_w = self._window_sum / len(self._window)

        if window_full:
            self._group_confidences.append(g_w)
            if g_w < self._g_min:
                self._g_min = g_w

        # Re-read threshold dynamically in case warmup finished while trace was active
        threshold = self.kill_threshold
        if not self.is_warmup and threshold is None:
            threshold = self._governor.kill_threshold

        should_abort = False
        if (
            not self.is_warmup
            and threshold is not None
            and window_full
            and self._tokens_generated >= self._min_tokens_before_abort
            and g_w < threshold
        ):
            should_abort = True
            if not self._aborted:
                self._aborted = True
                self._abort_token_index = self._tokens_generated

        return TraceStepDecision(
            token_index=self._tokens_generated,
            token_confidence=c_i,
            group_confidence=g_w,
            window_full=window_full,
            lowest_group_confidence=self.lowest_group_confidence,
            kill_threshold=threshold,
            should_abort=should_abort,
            is_warmup=self.is_warmup,
        )

    def _build_summary(
        self,
        *,
        aborted: bool | None = None,
        expected_tokens: int | None = None,
        fallback_expected_tokens: int | None = None,
        answer: Any = None,
        verified: bool | None = None,
    ) -> TraceSummary:
        self._finalized = True
        is_aborted = self._aborted if aborted is None else bool(aborted)
        if is_aborted and self._abort_token_index is None:
            self._abort_token_index = self._tokens_generated

        exp_tok = (
            expected_tokens
            if expected_tokens is not None
            else (
                self.expected_tokens
                if self.expected_tokens is not None
                else (
                    fallback_expected_tokens
                    if (is_aborted and fallback_expected_tokens is not None)
                    else self._tokens_generated
                )
            )
        )
        exp_tok = max(exp_tok, self._tokens_generated)
        saved = max(0, exp_tok - self._tokens_generated) if is_aborted else 0
        saved_pct = (100.0 * saved / exp_tok) if (is_aborted and exp_tok > 0) else 0.0

        return TraceSummary(
            trace_id=self.trace_id,
            tokens_generated=self._tokens_generated,
            expected_tokens=exp_tok,
            tokens_saved=saved,
            tokens_saved_pct=saved_pct,
            lowest_group_confidence=self.lowest_group_confidence,
            tail_confidence=self.tail_confidence,
            mean_confidence=self.mean_confidence,
            group_confidences=tuple(self._group_confidences),
            aborted=is_aborted,
            abort_token_index=self._abort_token_index if is_aborted else None,
            is_warmup=self.is_warmup,
            kill_threshold_used=(None if self.is_warmup else (self.kill_threshold or self._governor.kill_threshold)),
            answer=answer,
            verified=verified,
        )


class DeepConfGovernor:
    """ExoCore DeepConf: DeepConf Online Confidence Governor + Kalai IIV Advisory Telemetry."""

    module_id: int = MODULE_ID
    module_name: str = MODULE_NAME

    def __init__(
        self,
        *,
        window_size: int = 256,
        tail_tokens: int | None = None,
        warmup_traces: int = 16,
        quantile: float = 0.10,
        top_k: int = DEFAULT_N_PROBS,
        min_logprob: float = DEFAULT_MIN_LOGPROB,
        min_tokens_before_abort: int | None = None,
        vote_beta: float = 1.0,
        verifier_multiplier: float = 1e6,
        failed_verifier_multiplier: float = 0.0,
        hard_verifier_dominance: bool = True,
        iiv_abstention_threshold: float = 0.75,
        iiv_confidence_pivot: float = 4.0,
        iiv_confidence_slope: float = 1.0,
        kill_threshold: float | None = None,
    ) -> None:
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}")
        if warmup_traces < 0:
            raise ValueError(f"warmup_traces must be >= 0, got {warmup_traces}")
        if not (0.0 <= quantile <= 1.0):
            raise ValueError(f"quantile must be in [0.0, 1.0], got {quantile}")
        if not (0.0 < iiv_abstention_threshold < 1.0):
            raise ValueError(
                f"iiv_abstention_threshold must be in (0.0, 1.0), got {iiv_abstention_threshold}"
            )
        if verifier_multiplier <= 0.0:
            raise ValueError(f"verifier_multiplier must be > 0, got {verifier_multiplier}")

        self.window_size = int(window_size)
        self.tail_tokens = int(tail_tokens) if tail_tokens is not None else int(window_size)
        if self.tail_tokens <= 0:
            raise ValueError(f"tail_tokens must be positive, got {self.tail_tokens}")
        self.warmup_traces = int(warmup_traces)
        self.quantile = float(quantile)
        self.top_k = int(top_k)
        self.min_logprob = float(min_logprob)
        self.min_tokens_before_abort = (
            max(self.window_size, int(min_tokens_before_abort))
            if min_tokens_before_abort is not None
            else self.window_size
        )
        self.vote_beta = float(vote_beta)
        self.verifier_multiplier = float(verifier_multiplier)
        self.failed_verifier_multiplier = float(failed_verifier_multiplier)
        self.hard_verifier_dominance = bool(hard_verifier_dominance)
        self.iiv_abstention_threshold = float(iiv_abstention_threshold)
        self.iiv_confidence_pivot = float(iiv_confidence_pivot)
        self.iiv_confidence_slope = float(iiv_confidence_slope)

        self._lock = threading.RLock()
        self._warmup_g_mins: list[float] = []
        self._warmup_lengths: list[int] = []
        self._kill_threshold: float | None = float(kill_threshold) if kill_threshold is not None else None
        self._summaries: list[TraceSummary] = []
        self._trace_seq: int = 0

    @property
    def kill_threshold(self) -> float | None:
        with self._lock:
            return self._kill_threshold

    @property
    def is_warmed_up(self) -> bool:
        with self._lock:
            return self._kill_threshold is not None

    @property
    def warmup_g_mins(self) -> tuple[float, ...]:
        with self._lock:
            return tuple(self._warmup_g_mins)

    @staticmethod
    def compute_token_confidence(
        payload: Any = None,
        *,
        logprobs: Sequence[float] | None = None,
        probs: Sequence[float] | None = None,
        top_k: int = DEFAULT_N_PROBS,
        min_logprob: float = DEFAULT_MIN_LOGPROB,
    ) -> float:
        return compute_token_confidence(
            payload,
            logprobs=logprobs,
            probs=probs,
            top_k=top_k,
            min_logprob=min_logprob,
        )

    def compute_trace_metrics(self, token_confidences: Sequence[float]) -> dict[str, Any]:
        """Compute exact offline G_W(t) series, G_min, C_tail, and mean confidence."""
        confs = [float(c) for c in token_confidences]
        n = len(confs)
        if n == 0:
            return {
                "tokens_generated": 0,
                "group_confidences": [],
                "lowest_group_confidence": 0.0,
                "tail_confidence": 0.0,
                "mean_confidence": 0.0,
            }
        w = self.window_size
        groups: list[float] = []
        if n >= w:
            for end in range(w, n + 1):
                groups.append(math.fsum(confs[end - w : end]) / w)
            g_min = min(groups)
        else:
            g_min = math.fsum(confs) / n

        tail_slice = confs[-self.tail_tokens :]
        c_tail = math.fsum(tail_slice) / len(tail_slice)
        mean_c = math.fsum(confs) / n
        return {
            "tokens_generated": n,
            "group_confidences": groups,
            "lowest_group_confidence": g_min,
            "tail_confidence": c_tail,
            "mean_confidence": mean_c,
        }

    def start_trace(
        self,
        trace_id: str | None = None,
        *,
        expected_tokens: int | None = None,
        force_warmup: bool | None = None,
    ) -> ActiveDeepConfTrace:
        """Start monitoring a new streaming trace."""
        with self._lock:
            self._trace_seq += 1
            tid = trace_id or f"trace-{self._trace_seq}"
            if force_warmup is not None:
                is_warmup = bool(force_warmup)
            else:
                is_warmup = (
                    self._kill_threshold is None
                    and len(self._warmup_g_mins) < self.warmup_traces
                )
            return ActiveDeepConfTrace(
                self,
                tid,
                expected_tokens=expected_tokens,
                is_warmup=is_warmup,
                kill_threshold=(None if is_warmup else self._kill_threshold),
            )

    def finish_trace(
        self,
        trace: ActiveDeepConfTrace,
        *,
        aborted: bool | None = None,
        expected_tokens: int | None = None,
        answer: Any = None,
        verified: bool | None = None,
    ) -> TraceSummary:
        """Finalize an active trace, updating warmup quantile threshold and token-savings stats."""
        with self._lock:
            fallback_len = (
                int(round(math.fsum(self._warmup_lengths) / len(self._warmup_lengths)))
                if self._warmup_lengths
                else None
            )
            summary = trace._build_summary(
                aborted=aborted,
                expected_tokens=expected_tokens,
                fallback_expected_tokens=fallback_len,
                answer=answer,
                verified=verified,
            )
            self._summaries.append(summary)

            if summary.is_warmup and not summary.aborted:
                self._warmup_g_mins.append(summary.lowest_group_confidence)
                self._warmup_lengths.append(summary.tokens_generated)
                if (
                    self._kill_threshold is None
                    and self.warmup_traces > 0
                    and len(self._warmup_g_mins) >= self.warmup_traces
                ):
                    self._kill_threshold = _linear_quantile(self._warmup_g_mins, self.quantile)
            return summary

    def score_sequence_online(
        self,
        token_stream: Sequence[Any],
        *,
        trace_id: str | None = None,
        expected_tokens: int | None = None,
        answer: Any = None,
        verified: bool | None = None,
    ) -> TraceSummary:
        """Run online monitoring over a sequence of token payloads or precomputed confidences."""
        exp_tok = expected_tokens if expected_tokens is not None else len(token_stream)
        trace = self.start_trace(trace_id=trace_id, expected_tokens=exp_tok)
        aborted = False
        for item in token_stream:
            dec = trace.update(item)
            if dec.should_abort:
                aborted = True
                break
        return self.finish_trace(
            trace,
            aborted=aborted,
            expected_tokens=exp_tok,
            answer=answer,
            verified=verified,
        )

    def evaluate_kalai_iiv(
        self,
        *,
        g_min: float,
        c_tail: float | None = None,
        vote_share: float = 1.0,
        num_traces: int = 1,
        verified: bool | None = None,
        abstention_threshold: float | None = None,
    ) -> KalaiIIVTelemetry:
        """Compute Kalai IIV (arXiv:2509.04664) calibrated validity probability & read-only advisory.

        STRICTLY Owner-Sovereign: emits read-only telemetry (`advisory_only=True`,
        `blocks_response=False`, `mutates_response=False`) and NEVER blocks or alters user output.
        """
        t = (
            float(abstention_threshold)
            if abstention_threshold is not None
            else self.iiv_abstention_threshold
        )
        if not (0.0 < t < 1.0):
            raise ValueError(f"abstention_threshold must be in (0.0, 1.0), got {t}")
        share = max(0.0, min(1.0, float(vote_share)))
        c_eff = (0.6 * float(g_min) + 0.4 * float(c_tail)) if c_tail is not None else float(g_min)

        # Logistic calibration from DeepConf confidence + consensus margin
        p_conf = _sigmoid(self.iiv_confidence_slope * (c_eff - self.iiv_confidence_pivot))
        consensus_factor = (0.5 + 0.5 * share) if num_traces > 1 else (0.75 + 0.25 * share)
        p_valid = max(0.0, min(1.0, p_conf * consensus_factor))

        reasons: list[str] = []
        if verified is True:
            p_valid = max(p_valid, 0.99)
            reasons.append("hard_verifier_passed")
        elif verified is False:
            p_valid = min(p_valid, 0.05)
            reasons.append("hard_verifier_failed")

        if c_eff < self.iiv_confidence_pivot:
            reasons.append(f"low_deepconf_c_eff={c_eff:.3f}<pivot={self.iiv_confidence_pivot:.3f}")
        if num_traces > 1 and share < 0.65:
            reasons.append(f"split_consensus_share={share:.3f}")

        low_conf = p_valid < t
        action = "verify_or_retrieve" if low_conf else "proceed"
        wrong_penalty = t / (1.0 - t)
        rationale = "; ".join(reasons) if reasons else "calibrated_high_confidence"

        return KalaiIIVTelemetry(
            estimated_validity_prob=p_valid,
            abstention_threshold=t,
            kalai_wrong_penalty=wrong_penalty,
            low_confidence_advisory=low_conf,
            recommended_action=action,
            effective_confidence=c_eff,
            vote_share=share,
            verified=verified,
            rationale=rationale,
            advisory_only=True,
            blocks_response=False,
            mutates_response=False,
            owner_sovereign=True,
        )

    @staticmethod
    def attach_advisory_telemetry(
        owner_response: str,
        telemetry: KalaiIIVTelemetry,
    ) -> dict[str, Any]:
        """Attach read-only Kalai IIV telemetry to a response without ever mutating or blocking it."""
        return {
            "response": owner_response,
            "advisory": telemetry.to_dict(),
            "owner_sovereign": True,
            "blocked": False,
            "mutated": False,
        }

    def confidence_weighted_vote(
        self,
        candidates: Sequence[VoteCandidate | TraceSummary | Mapping[str, Any]],
        *,
        beta: float | None = None,
        verifier_multiplier: float | None = None,
        exclude_aborted: bool = True,
    ) -> VoteResult:
        """Compute argmax_a sum_{r: y_hat_r = a} exp(beta * G_min^(r)) with canonicalization.

        Supports optional hard verifier multiplier + dominance so deterministically verified
        answers always win over unverified hallucinations.
        """
        if not candidates:
            raise ValueError("Cannot vote over an empty candidate list")

        b = self.vote_beta if beta is None else float(beta)
        v_mult = self.verifier_multiplier if verifier_multiplier is None else float(verifier_multiplier)
        if v_mult <= 0.0:
            raise ValueError(f"verifier_multiplier must be > 0, got {v_mult}")

        normalized: list[VoteCandidate] = []
        aborted_excluded = 0

        for idx, item in enumerate(candidates):
            if isinstance(item, VoteCandidate):
                vc = item
            elif isinstance(item, TraceSummary):
                vc = VoteCandidate(
                    answer=item.answer,
                    g_min=item.lowest_group_confidence,
                    c_tail=item.tail_confidence,
                    verified=item.verified,
                    aborted=item.aborted,
                    trace_id=item.trace_id,
                )
            elif isinstance(item, Mapping):
                vc = VoteCandidate(
                    answer=item.get("answer"),
                    g_min=float(item.get("g_min", item.get("lowest_group_confidence", 0.0))),
                    c_tail=(
                        float(item["c_tail"])
                        if item.get("c_tail") is not None
                        else (
                            float(item["tail_confidence"])
                            if item.get("tail_confidence") is not None
                            else None
                        )
                    ),
                    verified=item.get("verified"),
                    aborted=bool(item.get("aborted", False)),
                    trace_id=str(item.get("trace_id", f"cand-{idx}")),
                )
            else:
                raise TypeError(f"Unsupported vote candidate type: {type(item).__name__}")

            if exclude_aborted and vc.aborted:
                aborted_excluded += 1
                continue
            normalized.append(vc)

        # Graceful fallback if every candidate was marked aborted
        if not normalized:
            return self.confidence_weighted_vote(
                candidates,
                beta=b,
                verifier_multiplier=v_mult,
                exclude_aborted=False,
            )

        # Log-sum-exp stabilization for exp(beta * g_min)
        max_scaled = max(b * c.g_min for c in normalized)

        bucket_weights: dict[str, float] = {}
        bucket_counts: dict[str, int] = {}
        bucket_best_display: dict[str, tuple[float, Any]] = {}
        bucket_max_g_min: dict[str, float] = {}
        bucket_best_c_tail: dict[str, float | None] = {}
        bucket_verified_tier: dict[str, int] = {}  # 2=verified True, 1=unverified None, 0=falsified False

        for c in normalized:
            canon_key, _display = canonicalize_answer(c.answer)
            base_w = math.exp(b * c.g_min - max_scaled)
            if c.verified is True:
                w = base_w * v_mult
                tier = 2
            elif c.verified is False:
                w = base_w * self.failed_verifier_multiplier
                tier = 0
            else:
                w = base_w
                tier = 1

            bucket_weights[canon_key] = bucket_weights.get(canon_key, 0.0) + w
            bucket_counts[canon_key] = bucket_counts.get(canon_key, 0) + 1
            prev_tier = bucket_verified_tier.get(canon_key, -1)
            if tier > prev_tier:
                bucket_verified_tier[canon_key] = tier

            prev_g = bucket_max_g_min.get(canon_key, -math.inf)
            if c.g_min > prev_g:
                bucket_max_g_min[canon_key] = c.g_min
                bucket_best_c_tail[canon_key] = c.c_tail

            # Prefer verified representative answer, then highest g_min
            rep_rank = (1e9 if c.verified is True else 0.0) + c.g_min
            if canon_key not in bucket_best_display or rep_rank > bucket_best_display[canon_key][0]:
                bucket_best_display[canon_key] = (rep_rank, c.answer)

        # Select winner: when hard_verifier_dominance=True, tier 2 > tier 1 > tier 0 strictly,
        # then highest confidence-weighted score breaks ties within the top tier.
        if self.hard_verifier_dominance:
            winner_key = max(
                bucket_weights.keys(),
                key=lambda k: (bucket_verified_tier[k], bucket_weights[k], bucket_max_g_min[k]),
            )
        else:
            winner_key = max(
                bucket_weights.keys(),
                key=lambda k: (bucket_weights[k], bucket_max_g_min[k]),
            )

        total_w = math.fsum(bucket_weights.values())
        if total_w > 0.0:
            norm_shares = {k: v / total_w for k, v in bucket_weights.items()}
            winner_share = norm_shares[winner_key]
        else:
            # All candidates falsified with failed_verifier_multiplier == 0.0
            norm_shares = {k: bucket_counts[k] / len(normalized) for k in bucket_weights}
            winner_share = norm_shares[winner_key]

        tier_to_verified = {2: True, 1: None, 0: False}
        winner_verified = tier_to_verified[bucket_verified_tier[winner_key]]
        winner_g_min = bucket_max_g_min[winner_key]
        winner_c_tail = bucket_best_c_tail[winner_key]

        iiv = self.evaluate_kalai_iiv(
            g_min=winner_g_min,
            c_tail=winner_c_tail,
            vote_share=winner_share,
            num_traces=len(normalized),
            verified=winner_verified,
        )

        return VoteResult(
            winner_answer=bucket_best_display[winner_key][1],
            winner_canonical=winner_key,
            winner_weight_share=winner_share,
            winner_g_min=winner_g_min,
            winner_c_tail=winner_c_tail,
            winner_verified=winner_verified,
            total_candidates_considered=len(normalized),
            aborted_excluded=aborted_excluded,
            candidate_weights=norm_shares,
            candidate_counts=bucket_counts,
            kalai_iiv=iiv,
        )

    def get_stats(self) -> dict[str, Any]:
        """Return exact governor telemetry including warmup threshold and token savings."""
        with self._lock:
            total_gen = sum(s.tokens_generated for s in self._summaries)
            total_saved = sum(s.tokens_saved for s in self._summaries)
            total_baseline = total_gen + total_saved

            online = [s for s in self._summaries if not s.is_warmup]
            online_gen = sum(s.tokens_generated for s in online)
            online_saved = sum(s.tokens_saved for s in online)
            online_baseline = online_gen + online_saved

            aborted_cnt = sum(1 for s in self._summaries if s.aborted)
            completed_cnt = len(self._summaries) - aborted_cnt

            return {
                "module_id": MODULE_ID,
                "module_name": MODULE_NAME,
                "window_size": self.window_size,
                "tail_tokens": self.tail_tokens,
                "warmup_traces_target": self.warmup_traces,
                "warmup_traces_recorded": len(self._warmup_g_mins),
                "quantile": self.quantile,
                "kill_threshold": self._kill_threshold,
                "total_traces": len(self._summaries),
                "online_traces": len(online),
                "aborted_traces": aborted_cnt,
                "completed_traces": completed_cnt,
                "total_tokens_generated": total_gen,
                "total_tokens_saved": total_saved,
                "tokens_saved_pct": (100.0 * total_saved / total_baseline) if total_baseline > 0 else 0.0,
                "online_tokens_generated": online_gen,
                "online_tokens_saved": online_saved,
                "online_tokens_saved_pct": (100.0 * online_saved / online_baseline) if online_baseline > 0 else 0.0,
            }


# ---------------------------------------------------------------------------
# Component 2: s1 Budget-Forcing (arXiv:2501.19393)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class S1StepResult:
    """Decision returned by `S1BudgetSession.step_token()` for streaming interception."""

    action: str  # "emit_thinking" | "inject_continuation" | "allow_close" | "force_close" | "emit_answer"
    emit_text: str
    inject_text: str
    think_tokens: int
    continuations_used: int
    in_thinking: bool
    should_reprompt: bool


@dataclass(frozen=True)
class S1BudgetResult:
    """End-to-end result of `S1BudgetForcer.run_with_generator()`."""

    thinking_text: str
    answer_text: str
    full_text: str
    think_tokens: int
    continuations_used: int
    forced_close: bool
    hard_task: bool
    min_think_tokens: int
    max_think_tokens: int
    max_continuations: int
    events: tuple[dict[str, Any], ...]


class S1BudgetSession:
    """Stateful streaming token interceptor implementing s1 budget-forcing (arXiv:2501.19393)."""

    def __init__(
        self,
        forcer: S1BudgetForcer,
        *,
        hard_task: bool = True,
        assume_in_think: bool = True,
    ) -> None:
        self._forcer = forcer
        self.hard_task = bool(hard_task)
        self.in_thinking = bool(assume_in_think)
        self.think_closed = False
        self.forced_close = False
        self.think_tokens = 0
        self.continuations_used = 0
        self._pending = ""
        self._events: list[dict[str, Any]] = []

    @property
    def events(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._events)

    def _safe_flush_prefix(self, buf: str, tag: str) -> tuple[str, str]:
        """Split `buf` into (safe_to_emit, possible_tag_prefix_to_hold)."""
        max_hold = min(len(buf), len(tag) - 1)
        for hold in range(max_hold, 0, -1):
            if tag.startswith(buf[-hold:]):
                return buf[:-hold], buf[-hold:]
        return buf, ""

    def step_token(self, token_text: str, *, token_count: int = 1) -> S1StepResult:
        """Process one streamed token/chunk, handling split-token `</think>` boundaries."""
        if token_count < 0:
            raise ValueError(f"token_count must be >= 0, got {token_count}")

        open_tag = self._forcer.think_open_tag
        close_tag = self._forcer.think_close_tag

        if not self.in_thinking:
            if not self.think_closed:
                buf = self._pending + token_text
                idx = buf.find(open_tag)
                if idx != -1:
                    self.in_thinking = True
                    after = buf[idx + len(open_tag) :]
                    self._pending = ""
                    if after:
                        return self.step_token(after, token_count=token_count)
                    return S1StepResult(
                        action="emit_thinking",
                        emit_text=buf[: idx + len(open_tag)],
                        inject_text="",
                        think_tokens=self.think_tokens,
                        continuations_used=self.continuations_used,
                        in_thinking=True,
                        should_reprompt=False,
                    )
                emit, hold = self._safe_flush_prefix(buf, open_tag)
                self._pending = hold
                return S1StepResult(
                    action="emit_answer",
                    emit_text=emit,
                    inject_text="",
                    think_tokens=self.think_tokens,
                    continuations_used=self.continuations_used,
                    in_thinking=False,
                    should_reprompt=False,
                )
            return S1StepResult(
                action="emit_answer",
                emit_text=token_text,
                inject_text="",
                think_tokens=self.think_tokens,
                continuations_used=self.continuations_used,
                in_thinking=False,
                should_reprompt=False,
            )

        # Currently inside <think>...</think>
        buf = self._pending + token_text
        close_idx = buf.find(close_tag)

        if close_idx != -1:
            before_close = buf[:close_idx]
            after_close = buf[close_idx + len(close_tag) :]
            self._pending = ""

            # Should we intercept premature `</think>` on hard tasks?
            if (
                self.hard_task
                and self.think_tokens < self._forcer.min_think_tokens
                and self.continuations_used < self._forcer.max_continuations
                and self.think_tokens < self._forcer.max_think_tokens
            ):
                self.continuations_used += 1
                inject = self._forcer.continuation_prompt
                self._events.append(
                    {
                        "event": "intercept_premature_close",
                        "think_tokens": self.think_tokens,
                        "continuation_index": self.continuations_used,
                        "injected": inject,
                    }
                )
                return S1StepResult(
                    action="inject_continuation",
                    emit_text=before_close,
                    inject_text=inject,
                    think_tokens=self.think_tokens,
                    continuations_used=self.continuations_used,
                    in_thinking=True,
                    should_reprompt=True,
                )

            # Allow closing `</think>`
            self.in_thinking = False
            self.think_closed = True
            self._events.append(
                {
                    "event": "allow_close",
                    "think_tokens": self.think_tokens,
                    "continuations_used": self.continuations_used,
                }
            )
            return S1StepResult(
                action="allow_close",
                emit_text=before_close + close_tag + after_close,
                inject_text="",
                think_tokens=self.think_tokens,
                continuations_used=self.continuations_used,
                in_thinking=False,
                should_reprompt=False,
            )

        # Normal reasoning token (no complete `</think>` yet)
        self.think_tokens += token_count
        if self.think_tokens >= self._forcer.max_think_tokens:
            # Enforce hard `max_think_tokens` ceiling without leaking a half-split `</think>` tag
            safe_emit, _partial_tag = self._safe_flush_prefix(buf, close_tag)
            self._pending = ""
            self.in_thinking = False
            self.think_closed = True
            self.forced_close = True
            self._events.append(
                {
                    "event": "force_close_max_tokens",
                    "think_tokens": self.think_tokens,
                    "max_think_tokens": self._forcer.max_think_tokens,
                }
            )
            return S1StepResult(
                action="force_close",
                emit_text=safe_emit,
                inject_text=f"\n{close_tag}\n",
                think_tokens=self.think_tokens,
                continuations_used=self.continuations_used,
                in_thinking=False,
                should_reprompt=True,
            )

        emit, hold = self._safe_flush_prefix(buf, close_tag)
        self._pending = hold
        return S1StepResult(
            action="emit_thinking",
            emit_text=emit,
            inject_text="",
            think_tokens=self.think_tokens,
            continuations_used=self.continuations_used,
            in_thinking=True,
            should_reprompt=False,
        )

    def flush(self) -> str:
        """Flush any buffered lookahead characters at stream end."""
        rem = self._pending
        self._pending = ""
        return rem


class S1BudgetForcer:
    """s1 Test-Time Scaling Budget Forcer (arXiv:2501.19393).

    Enforces a `[min_think_tokens, max_think_tokens]` reasoning window on hard tasks by
    intercepting premature `</think>` tokens and injecting continuation prompts up to
    `max_continuations`, while strictly bounding reasoning tokens at `max_think_tokens`.
    """

    def __init__(
        self,
        *,
        min_think_tokens: int = 256,
        max_think_tokens: int = 4096,
        max_continuations: int = 3,
        continuation_prompt: str = DEFAULT_S1_CONTINUATION,
        think_open_tag: str = "<think>",
        think_close_tag: str = "</think>",
    ) -> None:
        if min_think_tokens < 0:
            raise ValueError(f"min_think_tokens must be >= 0, got {min_think_tokens}")
        if max_think_tokens <= 0:
            raise ValueError(f"max_think_tokens must be > 0, got {max_think_tokens}")
        if min_think_tokens > max_think_tokens:
            raise ValueError(
                f"min_think_tokens ({min_think_tokens}) cannot exceed max_think_tokens ({max_think_tokens})"
            )
        if max_continuations < 0:
            raise ValueError(f"max_continuations must be >= 0, got {max_continuations}")

        self.min_think_tokens = int(min_think_tokens)
        self.max_think_tokens = int(max_think_tokens)
        self.max_continuations = int(max_continuations)
        self.continuation_prompt = str(continuation_prompt)
        self.think_open_tag = str(think_open_tag)
        self.think_close_tag = str(think_close_tag)

    def start_session(
        self,
        *,
        hard_task: bool = True,
        assume_in_think: bool = True,
    ) -> S1BudgetSession:
        """Create a streaming interception session for one generation."""
        return S1BudgetSession(self, hard_task=hard_task, assume_in_think=assume_in_think)

    def run_with_generator(
        self,
        generate_stream_fn: Callable[[str, int, str], Iterator[str]],
        *,
        initial_prefill: str = "",
        hard_task: bool = True,
        answer_max_tokens: int = 512,
    ) -> S1BudgetResult:
        """Execute full s1 budget-forcing loop against a streaming token generator.

        `generate_stream_fn(prefill_text, max_tokens, phase)` yields string token chunks where
        `phase` is `"think"` or `"answer"`.
        """
        session = self.start_session(hard_task=hard_task, assume_in_think=True)
        thinking_parts: list[str] = []
        answer_parts: list[str] = []
        if self.think_open_tag in initial_prefill:
            base_prefix = initial_prefill
        else:
            base_prefix = initial_prefill + self.think_open_tag + "\n"
        prefill = base_prefix

        # Phase 1: Thinking loop with premature `</think>` interception + hard ceiling
        max_rounds = self.max_continuations + 2
        for _round in range(max_rounds):
            remaining = self.max_think_tokens - session.think_tokens
            if remaining <= 0:
                if not session.think_closed:
                    session.in_thinking = False
                    session.think_closed = True
                    session.forced_close = True
                break

            reprompt_needed = False
            saw_any = False
            for tok in generate_stream_fn(prefill, remaining, "think"):
                saw_any = True
                step = session.step_token(tok, token_count=1)
                if step.action == "emit_thinking":
                    if step.emit_text:
                        thinking_parts.append(step.emit_text)
                elif step.action == "inject_continuation":
                    if step.emit_text:
                        thinking_parts.append(step.emit_text)
                    sep = "" if (not thinking_parts or thinking_parts[-1].endswith("\n")) else "\n"
                    injected_block = f"{sep}{step.inject_text}\n"
                    thinking_parts.append(injected_block)
                    prefill = base_prefix + "".join(thinking_parts)
                    reprompt_needed = True
                    break
                elif step.action == "force_close":
                    if step.emit_text:
                        thinking_parts.append(step.emit_text)
                    reprompt_needed = False
                    break
                elif step.action == "allow_close":
                    close_pos = step.emit_text.find(self.think_close_tag)
                    if close_pos != -1:
                        before = step.emit_text[:close_pos]
                        after = step.emit_text[close_pos + len(self.think_close_tag) :]
                        if before:
                            thinking_parts.append(before)
                        if after:
                            answer_parts.append(after)
                    reprompt_needed = False
                    break
                elif step.action == "emit_answer":
                    if step.emit_text:
                        answer_parts.append(step.emit_text)

            rem_flush = session.flush()
            if rem_flush:
                if session.in_thinking:
                    thinking_parts.append(rem_flush)
                else:
                    answer_parts.append(rem_flush)

            if not reprompt_needed:
                break
            if not saw_any:
                break

        thinking_text = "".join(thinking_parts)

        # Phase 2: Final answer generation after `</think>` closure
        answer_prefill = f"{base_prefix}{thinking_text}\n{self.think_close_tag}\n" + "".join(
            answer_parts
        )
        if not answer_parts:
            for tok in generate_stream_fn(answer_prefill, answer_max_tokens, "answer"):
                answer_parts.append(tok)

        answer_text = "".join(answer_parts).strip()
        full_text = f"{self.think_open_tag}\n{thinking_text}\n{self.think_close_tag}\n{answer_text}"

        return S1BudgetResult(
            thinking_text=thinking_text,
            answer_text=answer_text,
            full_text=full_text,
            think_tokens=session.think_tokens,
            continuations_used=session.continuations_used,
            forced_close=session.forced_close,
            hard_task=hard_task,
            min_think_tokens=self.min_think_tokens,
            max_think_tokens=self.max_think_tokens,
            max_continuations=self.max_continuations,
            events=session.events,
        )


# ---------------------------------------------------------------------------
# Component 3: llama-server Prefix-Cache Slot Router + Streaming Client
# ---------------------------------------------------------------------------
class CacheReuseRegressionError(AssertionError):
    """Raised when `SlotAffinityPrefixRouter.assert_cache_health` detects silent cache_n == 0."""


def _validate_slot_filename(filename: str) -> str:
    """Validate slot save/restore filename to match llama-server `--slot-save-path` rules."""
    if not filename or not isinstance(filename, str):
        raise ValueError("Slot filename must be a non-empty string")
    if "/" in filename or "\\" in filename or ".." in filename or "\x00" in filename:
        raise ValueError(f"Unsafe slot filename (path traversal forbidden): {filename!r}")
    if not _SAFE_SLOT_FILENAME_RE.match(filename):
        raise ValueError(f"Invalid slot filename characters: {filename!r}")
    return filename


def extract_cache_n(payload: Mapping[str, Any] | int | None) -> int | None:
    """Extract cached prompt token count (`cache_n`) from any llama-server / OpenAI payload."""
    if payload is None:
        return None
    if isinstance(payload, int) and not isinstance(payload, bool):
        return payload
    if not isinstance(payload, Mapping):
        return None

    # 1. Native `/completion` top-level `cache_n` or `tokens_cached`
    for key in ("cache_n", "tokens_cached"):
        val = payload.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val

    # 2. `timings.cache_n` (llama-server `/v1/chat/completions` & `/completion`)
    timings = payload.get("timings")
    if isinstance(timings, Mapping):
        val = timings.get("cache_n")
        if isinstance(val, int) and not isinstance(val, bool):
            return val

    # 3. OpenAI-compatible `usage.prompt_tokens_details.cached_tokens`
    usage = payload.get("usage")
    if isinstance(usage, Mapping):
        details = usage.get("prompt_tokens_details")
        if isinstance(details, Mapping):
            val = details.get("cached_tokens")
            if isinstance(val, int) and not isinstance(val, bool):
                return val

    return None


def extract_prompt_n(payload: Mapping[str, Any] | None) -> int | None:
    """Extract total evaluated + cached prompt token count from llama-server response."""
    if not isinstance(payload, Mapping):
        return None
    usage = payload.get("usage")
    if isinstance(usage, Mapping):
        pt = usage.get("prompt_tokens")
        if isinstance(pt, int) and not isinstance(pt, bool):
            return pt
    timings = payload.get("timings")
    if isinstance(timings, Mapping):
        pn = timings.get("prompt_n")
        cn = timings.get("cache_n")
        if isinstance(pn, int) and not isinstance(pn, bool):
            return pn + (cn if isinstance(cn, int) and not isinstance(cn, bool) else 0)
    te = payload.get("tokens_evaluated")
    if isinstance(te, int) and not isinstance(te, bool):
        return te
    return None


@dataclass(frozen=True)
class PrefixSignature:
    """Cumulative chunk prefix hash signature for fast exact Longest-Common-Prefix matching."""

    prefix_hashes: tuple[bytes, ...]
    chunk_token_counts: tuple[int, ...]
    total_tokens: int


def _tokenize_canonical_text(text: str) -> list[str]:
    """Fast deterministic word/punctuation tokenization for prefix chunk hashing."""
    return _TOKEN_SPLIT_RE.findall(text)


def _tokenize_message_content(content: Any) -> list[str]:
    """Deterministically tokenize string or multimodal OpenAI message content without JSON boilerplate."""
    if content is None:
        return []
    if isinstance(content, str):
        return _tokenize_canonical_text(content)
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        out: list[str] = []
        for part in content:
            if isinstance(part, Mapping):
                ptype = str(part.get("type", "part"))
                out.append(f"<|part:{ptype}|>")
                if ptype == "text" and isinstance(part.get("text"), str):
                    out.extend(_tokenize_canonical_text(part["text"]))
                elif ptype == "image_url":
                    img = part.get("image_url")
                    url = img.get("url", "") if isinstance(img, Mapping) else str(img or "")
                    digest = hashlib.blake2b(url.encode("utf-8", errors="replace"), digest_size=8).hexdigest()
                    out.append(f"<|img:{digest}|>")
                else:
                    raw = json.dumps(part, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                    digest = hashlib.blake2b(raw.encode("utf-8", errors="replace"), digest_size=8).hexdigest()
                    out.append(f"<|blob:{digest}|>")
            else:
                out.extend(_tokenize_canonical_text(str(part)))
        return out
    return _tokenize_canonical_text(
        json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    )


def compute_prefix_signature(
    messages_or_prompt: Any,
    *,
    chunk_size: int = 4,
) -> PrefixSignature:
    """Compute cumulative BLAKE2b chunk prefix hashes for messages, prompt text, or token IDs.

    Flushes chunks at every message boundary AND every `chunk_size` tokens so multi-turn
    histories align cleanly on turn boundaries as well as inside long prompts.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    segments: list[list[str]] = []
    if isinstance(messages_or_prompt, str):
        toks = _tokenize_canonical_text(messages_or_prompt)
        if toks:
            segments.append(toks)
    elif isinstance(messages_or_prompt, Sequence) and not isinstance(messages_or_prompt, (bytes, bytearray)):
        if not messages_or_prompt:
            return PrefixSignature(prefix_hashes=(), chunk_token_counts=(), total_tokens=0)
        first = messages_or_prompt[0]
        if isinstance(first, int) and not isinstance(first, bool):
            segments.append([f"id:{int(t)}" for t in messages_or_prompt])
        elif isinstance(first, Mapping):
            for msg in messages_or_prompt:
                role = str(msg.get("role", ""))
                name = str(msg.get("name", ""))
                tool_calls = msg.get("tool_calls")
                seg_toks = [f"<|role:{role}|>"]
                if name:
                    seg_toks.append(f"<|name:{name}|>")
                seg_toks.extend(_tokenize_message_content(msg.get("content", "")))
                if tool_calls is not None:
                    tc_str = json.dumps(tool_calls, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                    seg_toks.append("<|tool_calls|>")
                    seg_toks.extend(_tokenize_canonical_text(tc_str))
                seg_toks.append("<|end_msg|>")
                segments.append(seg_toks)
        else:
            segments.append([str(t) for t in messages_or_prompt])
    else:
        raise TypeError(f"Unsupported prompt/messages type: {type(messages_or_prompt).__name__}")

    hashes: list[bytes] = []
    counts: list[int] = []
    running = b"\x00" * 16
    total = 0

    for seg in segments:
        for i in range(0, len(seg), chunk_size):
            chunk = seg[i : i + chunk_size]
            h = hashlib.blake2b(digest_size=16)
            h.update(running)
            h.update(b"\x1f")
            for tok in chunk:
                h.update(tok.encode("utf-8", errors="replace"))
                h.update(b"\x1e")
            running = h.digest()
            hashes.append(running)
            counts.append(len(chunk))
            total += len(chunk)

    return PrefixSignature(
        prefix_hashes=tuple(hashes),
        chunk_token_counts=tuple(counts),
        total_tokens=total,
    )


def longest_common_prefix_tokens(a: PrefixSignature, b: PrefixSignature) -> tuple[int, int]:
    """Compute exact Longest Common Prefix (matched_tokens, matched_chunks) via binary search."""
    limit = min(len(a.prefix_hashes), len(b.prefix_hashes))
    if limit == 0 or a.prefix_hashes[0] != b.prefix_hashes[0]:
        return 0, 0
    lo, hi = 0, limit
    while lo < hi:
        mid = (lo + hi) // 2
        if a.prefix_hashes[mid] == b.prefix_hashes[mid]:
            lo = mid + 1
        else:
            hi = mid
    matched_chunks = lo
    matched_tokens = sum(a.chunk_token_counts[:matched_chunks])
    return matched_tokens, matched_chunks


@dataclass
class _SlotState:
    slot_id: int
    in_flight: int = 0
    signature: PrefixSignature = field(default_factory=lambda: PrefixSignature((), (), 0))
    session_id: str | None = None
    last_used_seq: int = 0
    last_used_at: float = 0.0
    assigned_count: int = 0
    hit_count: int = 0
    miss_count: int = 0
    saved_filename: str | None = None

    @property
    def busy(self) -> bool:
        return self.in_flight > 0


@dataclass(frozen=True)
class SlotRouteDecision:
    """Routing decision selecting a specific `llama-server` `id_slot`."""

    id_slot: int
    expected_lcp_tokens: int
    expected_lcp_chunks: int
    expected_lcp_ratio: float
    expected_warm_hit: bool
    all_slots_busy: bool
    incoming_total_tokens: int
    incoming_signature: PrefixSignature
    evicted_previous_session: str | None
    reason: str
    route_id: int = 0


@dataclass(frozen=True)
class CacheObservation:
    """Observed `llama-server` KV-cache outcome for one routed request."""

    id_slot: int
    expected_lcp_tokens: int
    expected_warm_hit: bool
    observed_cache_n: int | None
    observed_prompt_n: int | None
    cache_hit: bool
    silent_zero_regression: bool


@dataclass(frozen=True)
class CacheRegressionAlert:
    """Alert emitted whenever a warm-routed request reports `cache_n == 0`."""

    request_seq: int
    id_slot: int
    expected_lcp_tokens: int
    observed_cache_n: int
    consecutive_zero_count: int
    likely_causes: tuple[str, ...]


@dataclass(frozen=True)
class CacheHealthReport:
    """Aggregate prefix-cache health report for `SlotAffinityPrefixRouter`."""

    healthy: bool
    regression_detected: bool
    total_requests: int
    expected_warm_requests: int
    actual_cache_hits: int
    cache_hit_rate: float
    overall_cache_hit_rate: float
    total_prompt_tokens: int
    total_cached_tokens: int
    token_reuse_rate: float
    silent_zero_cache_regressions: int
    consecutive_zero_cache: int
    alerts: tuple[CacheRegressionAlert, ...]


@dataclass(frozen=True)
class StreamTokenEvent:
    """Single decoded token/chunk event from `LlamaServerClient` SSE streaming."""

    text: str
    is_reasoning: bool
    top_logprobs: tuple[float, ...]
    token_confidence: float | None
    cache_n: int | None
    prompt_n: int | None
    finish_reason: str | None
    raw_chunk: dict[str, Any]
    token_confidences: tuple[float, ...] = ()


class LlamaServerClient:
    """Streaming HTTP client for `llama-server` with `n_probs=20` and `/slots` persistence."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "",
        model: str = "",
        default_n_probs: int = DEFAULT_N_PROBS,
        min_logprob: float = DEFAULT_MIN_LOGPROB,
        timeout: float = 120.0,
    ) -> None:
        if not base_url:
            raise ValueError("base_url must be non-empty")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.default_n_probs = int(default_n_probs)
        self.min_logprob = float(min_logprob)
        self.timeout = float(timeout)

    def _headers(self, *, accept_sse: bool = False) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        if accept_sse:
            hdrs["Accept"] = "text/event-stream"
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        return hdrs

    def _json_request(
        self,
        method: str,
        path: str,
        body: Mapping[str, Any] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(accept_sse=False),
            method=method,
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

    def list_slots(self) -> list[dict[str, Any]]:
        """Query `GET /slots` on `llama-server`."""
        res = self._json_request("GET", "/slots")
        return res if isinstance(res, list) else []

    def save_slot(self, id_slot: int, filename: str) -> dict[str, Any]:
        """Persist slot KV cache via `POST /slots/{id_slot}?action=save` (`--slot-save-path`)."""
        if id_slot < 0:
            raise ValueError(f"id_slot must be >= 0, got {id_slot}")
        safe_name = _validate_slot_filename(filename)
        path = f"/slots/{int(id_slot)}?action=save"
        res = self._json_request("POST", path, {"filename": safe_name})
        return res if isinstance(res, dict) else {"result": res}

    def restore_slot(self, id_slot: int, filename: str) -> dict[str, Any]:
        """Restore slot KV cache via `POST /slots/{id_slot}?action=restore` (`--slot-save-path`)."""
        if id_slot < 0:
            raise ValueError(f"id_slot must be >= 0, got {id_slot}")
        safe_name = _validate_slot_filename(filename)
        path = f"/slots/{int(id_slot)}?action=restore"
        res = self._json_request("POST", path, {"filename": safe_name})
        return res if isinstance(res, dict) else {"result": res}

    def erase_slot(self, id_slot: int) -> dict[str, Any]:
        """Clear slot KV cache via `POST /slots/{id_slot}?action=erase`."""
        if id_slot < 0:
            raise ValueError(f"id_slot must be >= 0, got {id_slot}")
        path = f"/slots/{int(id_slot)}?action=erase"
        res = self._json_request("POST", path, {})
        return res if isinstance(res, dict) else {"result": res}

    def _stream_sse(
        self,
        path: str,
        payload: Mapping[str, Any],
        *,
        n_probs: int,
    ) -> Iterator[StreamTokenEvent]:
        """Stream SSE chunks from llama-server and close socket immediately on early break."""
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(accept_sse=True),
            method="POST",
        )
        resp = urllib.request.urlopen(req, timeout=self.timeout)
        try:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                else:
                    # Also handle newline-delimited JSON streams cleanly
                    data_str = line
                if not data_str or data_str == "[DONE]":
                    break
                chunk = json.loads(data_str)
                if not isinstance(chunk, dict):
                    continue

                text = ""
                is_reasoning = False
                finish_reason = None

                choices = chunk.get("choices")
                if isinstance(choices, list) and choices:
                    c0 = choices[0] if isinstance(choices[0], Mapping) else {}
                    finish_reason = c0.get("finish_reason")
                    delta = c0.get("delta")
                    if isinstance(delta, Mapping):
                        if delta.get("reasoning_content"):
                            text = str(delta["reasoning_content"])
                            is_reasoning = True
                        elif delta.get("content") is not None:
                            text = str(delta["content"])
                    elif isinstance(c0.get("text"), str):
                        text = c0["text"]
                elif "content" in chunk and isinstance(chunk["content"], str):
                    text = chunk["content"]
                    if chunk.get("stop") is True:
                        finish_reason = str(chunk.get("stop_type") or "stop")

                token_lps_list = extract_chunk_token_logprobs(
                    chunk,
                    top_k=n_probs,
                    min_logprob=self.min_logprob,
                )
                lps_tuple = tuple(token_lps_list[0]) if token_lps_list else ()
                all_confs = tuple(
                    (-math.fsum(lps) / len(lps)) for lps in token_lps_list if lps
                )
                conf = all_confs[0] if all_confs else None
                cache_n = extract_cache_n(chunk)
                prompt_n = extract_prompt_n(chunk)

                yield StreamTokenEvent(
                    text=text,
                    is_reasoning=is_reasoning,
                    top_logprobs=lps_tuple,
                    token_confidence=conf,
                    cache_n=cache_n,
                    prompt_n=prompt_n,
                    finish_reason=finish_reason,
                    raw_chunk=chunk,
                    token_confidences=all_confs,
                )
        finally:
            with contextlib.suppress(Exception):
                resp.close()

    def stream_chat_completions(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        id_slot: int | None = None,
        n_probs: int | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.6,
        cache_prompt: bool = True,
        stop: Sequence[str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> Iterator[StreamTokenEvent]:
        """Stream `/v1/chat/completions` with `n_probs=20` / `top_logprobs=20` and `id_slot`."""
        k = self.default_n_probs if n_probs is None else int(n_probs)
        body: dict[str, Any] = {
            "messages": list(messages),
            "stream": True,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "logprobs": True,
            "top_logprobs": k,
            "n_probs": k,
            "cache_prompt": bool(cache_prompt),
            "stream_options": {"include_usage": True},
        }
        if self.model:
            body["model"] = self.model
        if id_slot is not None:
            body["id_slot"] = int(id_slot)
        if stop:
            body["stop"] = list(stop)
        if extra_body:
            body.update(extra_body)
        return self._stream_sse("/v1/chat/completions", body, n_probs=k)

    def stream_completion(
        self,
        prompt: str,
        *,
        id_slot: int | None = None,
        n_probs: int | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.6,
        cache_prompt: bool = True,
        stop: Sequence[str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> Iterator[StreamTokenEvent]:
        """Stream native llama.cpp `/completion` with `n_probs=20`, `cache_prompt`, and `id_slot`."""
        k = self.default_n_probs if n_probs is None else int(n_probs)
        body: dict[str, Any] = {
            "prompt": prompt,
            "stream": True,
            "n_predict": int(max_tokens),
            "temperature": float(temperature),
            "n_probs": k,
            "cache_prompt": bool(cache_prompt),
        }
        if id_slot is not None:
            body["id_slot"] = int(id_slot)
        if stop:
            body["stop"] = list(stop)
        if extra_body:
            body.update(extra_body)
        return self._stream_sse("/completion", body, n_probs=k)


class SlotAffinityPrefixRouter:
    """Prefix-Cache Slot Affinity Router for `llama-server --slots --cache-reuse 256 --slot-save-path`.

    Maintains K slots (`0..K-1`), computes cumulative chunk LCP hashes for incoming message
    histories, routes requests to the highest-LCP warm `id_slot` (LRU tie-break when all slots
    busy), detects silent `cache_n == 0` regressions, and provides `/slots/{id}?action=save|restore`
    and streaming client helpers.
    """

    def __init__(
        self,
        num_slots: int = 4,
        *,
        chunk_size: int = 4,
        cache_reuse_min_tokens: int = 256,
        min_slot_similarity: float = 0.25,
        regression_min_lcp_tokens: int = 1,
        base_url: str | None = None,
        api_key: str = "",
        model: str = "",
        default_n_probs: int = DEFAULT_N_PROBS,
        slot_save_path: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        if num_slots <= 0:
            raise ValueError(f"num_slots must be positive, got {num_slots}")
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if not (0.0 <= min_slot_similarity <= 1.0):
            raise ValueError(f"min_slot_similarity must be in [0.0, 1.0], got {min_slot_similarity}")
        if regression_min_lcp_tokens <= 0:
            raise ValueError(
                f"regression_min_lcp_tokens must be positive, got {regression_min_lcp_tokens}"
            )

        self.num_slots = int(num_slots)
        self.chunk_size = int(chunk_size)
        self.cache_reuse_min_tokens = int(cache_reuse_min_tokens)
        self.min_slot_similarity = float(min_slot_similarity)
        self.regression_min_lcp_tokens = int(regression_min_lcp_tokens)
        self.slot_save_path = slot_save_path
        self.client: LlamaServerClient | None = (
            LlamaServerClient(
                base_url,
                api_key=api_key,
                model=model,
                default_n_probs=default_n_probs,
                timeout=timeout,
            )
            if base_url
            else None
        )

        self._lock = threading.RLock()
        self._slots: list[_SlotState] = [_SlotState(slot_id=i) for i in range(self.num_slots)]
        self._clock_seq: int = 0
        self._active_leases: set[int] = set()

        # Telemetry & silent cache_n == 0 regression detection state
        self._total_requests: int = 0
        self._observed_cache_requests: int = 0
        self._unobserved_cache_requests: int = 0
        self._expected_warm_requests: int = 0
        self._actual_cache_hits: int = 0
        self._overall_cache_hits: int = 0
        self._total_prompt_tokens: int = 0
        self._total_cached_tokens: int = 0
        self._silent_zero_regressions: int = 0
        self._consecutive_zero_cache: int = 0
        self._alerts: list[CacheRegressionAlert] = []

    def compute_signature(self, messages_or_prompt: Any) -> PrefixSignature:
        """Compute cumulative chunk LCP prefix signature using router's configured chunk_size."""
        return compute_prefix_signature(messages_or_prompt, chunk_size=self.chunk_size)

    def route(
        self,
        messages_or_prompt: Any,
        *,
        session_id: str | None = None,
        acquire: bool = True,
        prefer_idle: bool = True,
    ) -> SlotRouteDecision:
        """Select optimal `id_slot` (`0..K-1`) maximizing warm LCP prefix reuse."""
        sig = self.compute_signature(messages_or_prompt)

        with self._lock:
            overlaps: list[tuple[int, int, _SlotState]] = []
            for s in self._slots:
                m_tok, m_chk = longest_common_prefix_tokens(s.signature, sig)
                overlaps.append((m_tok, m_chk, s))

            idle = [item for item in overlaps if not item[2].busy]
            all_busy = len(idle) == 0

            if prefer_idle and not all_busy:
                best_idle_lcp = max(item[0] for item in idle)
                best_idle_ratio = (best_idle_lcp / sig.total_tokens) if sig.total_tokens > 0 else 0.0
                meaningful_warm = (
                    best_idle_lcp >= self.cache_reuse_min_tokens
                    or (best_idle_lcp > 0 and best_idle_ratio >= self.min_slot_similarity)
                )
                empty_idle = [item for item in idle if item[2].signature.total_tokens == 0]
                if best_idle_lcp > 0 and (meaningful_warm or not empty_idle):
                    # Highest LCP among idle slots; tie-break by LRU (smallest last_used_seq, then slot_id)
                    candidates = [item for item in idle if item[0] == best_idle_lcp]
                    chosen_tok, chosen_chk, chosen_slot = min(
                        candidates,
                        key=lambda it: (it[2].last_used_seq, it[2].slot_id),
                    )
                    reason = "warm_lcp_match"
                elif empty_idle:
                    # Prefer virgin empty slots before evicting LRU or clobbering warm cache for tiny overlap
                    chosen_tok, chosen_chk, chosen_slot = min(
                        empty_idle,
                        key=lambda it: it[2].slot_id,
                    )
                    reason = "empty_slot"
                else:
                    chosen_tok, chosen_chk, chosen_slot = min(
                        idle,
                        key=lambda it: (it[2].last_used_seq, it[2].slot_id),
                    )
                    reason = "lru_eviction"
            else:
                # All slots busy (or prefer_idle=False): pick highest LCP across all K slots,
                # breaking ties by LRU (`last_used_seq`, then `slot_id`).
                best_lcp = max(item[0] for item in overlaps)
                candidates = [item for item in overlaps if item[0] == best_lcp]
                chosen_tok, chosen_chk, chosen_slot = min(
                    candidates,
                    key=lambda it: (it[2].last_used_seq, it[2].slot_id),
                )
                reason = "all_busy_highest_lcp" if best_lcp > 0 else "all_busy_lru_tiebreak"

            evicted_session = (
                chosen_slot.session_id
                if (chosen_tok == 0 and chosen_slot.session_id is not None and chosen_slot.session_id != session_id)
                else None
            )

            self._clock_seq += 1
            route_id = self._clock_seq
            chosen_slot.last_used_seq = route_id
            chosen_slot.last_used_at = time.monotonic()
            chosen_slot.assigned_count += 1
            if acquire:
                chosen_slot.in_flight += 1
                self._active_leases.add(route_id)
            if chosen_tok > 0:
                chosen_slot.hit_count += 1
            else:
                chosen_slot.miss_count += 1
            # Mirror llama-server slot KV cache state immediately upon routing
            chosen_slot.signature = sig
            if session_id is not None:
                chosen_slot.session_id = session_id

            ratio = (chosen_tok / sig.total_tokens) if sig.total_tokens > 0 else 0.0
            return SlotRouteDecision(
                id_slot=chosen_slot.slot_id,
                expected_lcp_tokens=chosen_tok,
                expected_lcp_chunks=chosen_chk,
                expected_lcp_ratio=ratio,
                expected_warm_hit=(chosen_tok >= self.regression_min_lcp_tokens),
                all_slots_busy=all_busy,
                incoming_total_tokens=sig.total_tokens,
                incoming_signature=sig,
                evicted_previous_session=evicted_session,
                reason=reason,
                route_id=route_id,
            )

    def release_slot(
        self,
        id_slot: int,
        *,
        updated_messages_or_prompt: Any = None,
        session_id: str | None = None,
        route_decision: SlotRouteDecision | None = None,
    ) -> None:
        """Mark `id_slot` idle (idempotent per route_decision) and commit updated KV prefix."""
        if not (0 <= id_slot < self.num_slots):
            raise ValueError(f"id_slot {id_slot} out of range 0..{self.num_slots - 1}")
        new_sig = (
            self.compute_signature(updated_messages_or_prompt)
            if updated_messages_or_prompt is not None
            else (route_decision.incoming_signature if route_decision is not None else None)
        )
        with self._lock:
            slot = self._slots[id_slot]
            if route_decision is not None and route_decision.route_id:
                if route_decision.route_id in self._active_leases:
                    self._active_leases.discard(route_decision.route_id)
                    slot.in_flight = max(0, slot.in_flight - 1)
            else:
                slot.in_flight = max(0, slot.in_flight - 1)
            self._clock_seq += 1
            slot.last_used_seq = self._clock_seq
            slot.last_used_at = time.monotonic()
            if new_sig is not None:
                slot.signature = new_sig
            if session_id is not None:
                slot.session_id = session_id

    def record_completion(
        self,
        decision: SlotRouteDecision,
        response_or_cache_n: Mapping[str, Any] | int | None,
        *,
        prompt_n: int | None = None,
        updated_messages_or_prompt: Any = None,
        session_id: str | None = None,
        release: bool = True,
    ) -> CacheObservation:
        """Record `cache_n` outcome, update hit-rate telemetry, and flag silent `cache_n == 0`."""
        cache_n = extract_cache_n(response_or_cache_n)
        obs_prompt_n = (
            prompt_n
            if prompt_n is not None
            else (
                extract_prompt_n(response_or_cache_n)
                if isinstance(response_or_cache_n, Mapping)
                else decision.incoming_total_tokens
            )
        )

        with self._lock:
            self._total_requests += 1
            if cache_n is not None:
                self._observed_cache_requests += 1
                if decision.expected_warm_hit:
                    self._expected_warm_requests += 1
            else:
                self._unobserved_cache_requests += 1

            cache_hit = cache_n is not None and cache_n > 0
            if cache_hit:
                self._overall_cache_hits += 1
                if decision.expected_warm_hit:
                    self._actual_cache_hits += 1
                self._consecutive_zero_cache = 0
            if cache_n is not None and cache_n >= 0:
                self._total_cached_tokens += cache_n
            if obs_prompt_n is not None and obs_prompt_n > 0:
                self._total_prompt_tokens += obs_prompt_n

            silent_zero = bool(
                decision.expected_warm_hit and cache_n is not None and cache_n == 0
            )
            if silent_zero:
                self._silent_zero_regressions += 1
                self._consecutive_zero_cache += 1
                self._alerts.append(
                    CacheRegressionAlert(
                        request_seq=self._total_requests,
                        id_slot=decision.id_slot,
                        expected_lcp_tokens=decision.expected_lcp_tokens,
                        observed_cache_n=0,
                        consecutive_zero_count=self._consecutive_zero_cache,
                        likely_causes=(
                            "dynamic_prefix_mutation_e.g._timestamp_in_system_prompt",
                            "cache_prompt_disabled_or_jinja_template_drift",
                            "mmproj_disabling_cache_reuse_or_slot_kv_evicted",
                        ),
                    )
                )

            if release:
                self.release_slot(
                    decision.id_slot,
                    updated_messages_or_prompt=updated_messages_or_prompt,
                    session_id=session_id,
                    route_decision=decision,
                )

            return CacheObservation(
                id_slot=decision.id_slot,
                expected_lcp_tokens=decision.expected_lcp_tokens,
                expected_warm_hit=decision.expected_warm_hit,
                observed_cache_n=cache_n,
                observed_prompt_n=obs_prompt_n,
                cache_hit=cache_hit,
                silent_zero_regression=silent_zero,
            )

    @contextlib.contextmanager
    def lease(
        self,
        messages_or_prompt: Any,
        *,
        session_id: str | None = None,
        prefer_idle: bool = True,
    ) -> Iterator[SlotRouteDecision]:
        """Context manager acquiring and safely releasing a routed `id_slot`."""
        decision = self.route(
            messages_or_prompt,
            session_id=session_id,
            acquire=True,
            prefer_idle=prefer_idle,
        )
        try:
            yield decision
        finally:
            self.release_slot(
                decision.id_slot,
                session_id=session_id,
                route_decision=decision,
            )

    def check_cache_health(
        self,
        *,
        min_hit_rate: float = 0.0,
        max_zero_regressions: int = 0,
        max_consecutive_zero: int = 1,
    ) -> CacheHealthReport:
        """Evaluate prefix-cache hit rate and `cache_n > 0` regression health."""
        with self._lock:
            warm_hit_rate = (
                self._actual_cache_hits / self._expected_warm_requests
                if self._expected_warm_requests > 0
                else 1.0
            )
            overall_hit_rate = (
                self._overall_cache_hits / self._total_requests
                if self._total_requests > 0
                else 0.0
            )
            token_reuse_rate = (
                self._total_cached_tokens / self._total_prompt_tokens
                if self._total_prompt_tokens > 0
                else 0.0
            )
            regression_detected = (
                self._silent_zero_regressions > max_zero_regressions
                or self._consecutive_zero_cache >= max_consecutive_zero
                or (
                    self._expected_warm_requests > 0
                    and warm_hit_rate < min_hit_rate
                )
            )
            return CacheHealthReport(
                healthy=not regression_detected,
                regression_detected=regression_detected,
                total_requests=self._total_requests,
                expected_warm_requests=self._expected_warm_requests,
                actual_cache_hits=self._actual_cache_hits,
                cache_hit_rate=warm_hit_rate,
                overall_cache_hit_rate=overall_hit_rate,
                total_prompt_tokens=self._total_prompt_tokens,
                total_cached_tokens=self._total_cached_tokens,
                token_reuse_rate=token_reuse_rate,
                silent_zero_cache_regressions=self._silent_zero_regressions,
                consecutive_zero_cache=self._consecutive_zero_cache,
                alerts=tuple(self._alerts),
            )

    def assert_cache_health(
        self,
        *,
        min_hit_rate: float = 0.0,
        max_zero_regressions: int = 0,
        max_consecutive_zero: int = 1,
    ) -> CacheHealthReport:
        """Assert `cache_n > 0` health; raises `CacheReuseRegressionError` on silent regressions."""
        report = self.check_cache_health(
            min_hit_rate=min_hit_rate,
            max_zero_regressions=max_zero_regressions,
            max_consecutive_zero=max_consecutive_zero,
        )
        if not report.healthy:
            raise CacheReuseRegressionError(
                f"Silent llama-server cache_n==0 regression detected: "
                f"regressions={report.silent_zero_cache_regressions}, "
                f"warm_hit_rate={report.cache_hit_rate:.3f} (min={min_hit_rate:.3f}), "
                f"expected_warm={report.expected_warm_requests}, "
                f"actual_hits={report.actual_cache_hits}"
            )
        return report

    def get_slot_states(self) -> list[dict[str, Any]]:
        """Inspect all K local slot metadata entries."""
        with self._lock:
            return [
                {
                    "id_slot": s.slot_id,
                    "busy": s.busy,
                    "in_flight": s.in_flight,
                    "session_id": s.session_id,
                    "total_tokens": s.signature.total_tokens,
                    "num_chunks": len(s.signature.prefix_hashes),
                    "last_used_seq": s.last_used_seq,
                    "assigned_count": s.assigned_count,
                    "hit_count": s.hit_count,
                    "miss_count": s.miss_count,
                    "saved_filename": s.saved_filename,
                }
                for s in self._slots
            ]

    def _require_client(self) -> LlamaServerClient:
        if self.client is None:
            raise RuntimeError(
                "SlotAffinityPrefixRouter has no base_url configured; pass base_url=... to use HTTP helpers."
            )
        return self.client

    def save_slot(self, id_slot: int, filename: str) -> dict[str, Any]:
        """HTTP helper: `POST /slots/{id_slot}?action=save`."""
        if not (0 <= id_slot < self.num_slots):
            raise ValueError(f"id_slot {id_slot} out of range 0..{self.num_slots - 1}")
        res = self._require_client().save_slot(id_slot, filename)
        with self._lock:
            self._slots[id_slot].saved_filename = _validate_slot_filename(filename)
        return res

    def restore_slot(
        self,
        id_slot: int,
        filename: str,
        *,
        restored_messages_or_prompt: Any = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """HTTP helper: `POST /slots/{id_slot}?action=restore` and optionally sync router prefix."""
        if not (0 <= id_slot < self.num_slots):
            raise ValueError(f"id_slot {id_slot} out of range 0..{self.num_slots - 1}")
        res = self._require_client().restore_slot(id_slot, filename)
        with self._lock:
            slot = self._slots[id_slot]
            slot.saved_filename = _validate_slot_filename(filename)
            if restored_messages_or_prompt is not None:
                slot.signature = self.compute_signature(restored_messages_or_prompt)
            if session_id is not None:
                slot.session_id = session_id
            self._clock_seq += 1
            slot.last_used_seq = self._clock_seq
        return res

    def erase_slot(self, id_slot: int) -> dict[str, Any]:
        """HTTP helper: `POST /slots/{id_slot}?action=erase` and clear local slot prefix."""
        if not (0 <= id_slot < self.num_slots):
            raise ValueError(f"id_slot {id_slot} out of range 0..{self.num_slots - 1}")
        res = self._require_client().erase_slot(id_slot)
        with self._lock:
            slot = self._slots[id_slot]
            slot.signature = PrefixSignature((), (), 0)
            slot.session_id = None
            slot.in_flight = 0
        return res

    def list_server_slots(self) -> list[dict[str, Any]]:
        """HTTP helper: `GET /slots`."""
        return self._require_client().list_slots()

    def stream_governed_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        governor: DeepConfGovernor | None = None,
        session_id: str | None = None,
        max_tokens: int = 1024,
        expected_tokens: int | None = None,
        temperature: float = 0.6,
        n_probs: int | None = None,
        cache_prompt: bool = True,
        stop: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """End-to-end routed streaming chat with `n_probs=20`, DeepConf early-abort, and cache audit."""
        client = self._require_client()
        decision = self.route(messages, session_id=session_id, acquire=True)
        trace = (
            governor.start_trace(expected_tokens=(expected_tokens or max_tokens))
            if governor is not None
            else None
        )

        chunks_text: list[str] = []
        reasoning_text: list[str] = []
        aborted = False
        last_cache_n: int | None = None
        last_prompt_n: int | None = None
        finish_reason: str | None = None

        stream = client.stream_chat_completions(
            messages,
            id_slot=decision.id_slot,
            n_probs=n_probs,
            max_tokens=max_tokens,
            temperature=temperature,
            cache_prompt=cache_prompt,
            stop=stop,
        )
        try:
            for ev in stream:
                if ev.cache_n is not None:
                    last_cache_n = ev.cache_n
                if ev.prompt_n is not None:
                    last_prompt_n = ev.prompt_n
                if ev.finish_reason is not None:
                    finish_reason = ev.finish_reason

                if ev.is_reasoning:
                    reasoning_text.append(ev.text)
                elif ev.text:
                    chunks_text.append(ev.text)

                if trace is not None:
                    confs = ev.token_confidences or (
                        (ev.token_confidence,) if ev.token_confidence is not None else ()
                    )
                    for c_val in confs:
                        step = trace.update(confidence=c_val)
                        if step.should_abort:
                            aborted = True
                            break
                    if aborted:
                        break
        finally:
            with contextlib.suppress(Exception):
                stream.close()

        assistant_text = "".join(chunks_text)
        updated_messages = list(messages)
        if assistant_text and not aborted:
            updated_messages.append({"role": "assistant", "content": assistant_text})

        cache_obs = self.record_completion(
            decision,
            last_cache_n,
            prompt_n=last_prompt_n,
            updated_messages_or_prompt=updated_messages,
            session_id=session_id,
            release=True,
        )

        trace_summary = (
            governor.finish_trace(
                trace,
                aborted=aborted,
                expected_tokens=(expected_tokens or max_tokens),
                answer=assistant_text,
            )
            if (governor is not None and trace is not None)
            else None
        )

        return {
            "id_slot": decision.id_slot,
            "route_decision": decision,
            "cache_observation": cache_obs,
            "content": assistant_text,
            "reasoning_content": "".join(reasoning_text),
            "aborted": aborted,
            "finish_reason": "deepconf_early_abort" if aborted else finish_reason,
            "trace_summary": trace_summary,
        }


__all__ = [
    "MODULE_ID",
    "MODULE_NAME",
    "MODULE_VERSION",
    "DEFAULT_N_PROBS",
    "DEFAULT_MIN_LOGPROB",
    "DEFAULT_S1_CONTINUATION",
    "canonicalize_answer",
    "extract_top_k_logprobs",
    "compute_token_confidence",
    "extract_chunk_token_logprobs",
    "TraceStepDecision",
    "TraceSummary",
    "VoteCandidate",
    "KalaiIIVTelemetry",
    "VoteResult",
    "ActiveDeepConfTrace",
    "DeepConfGovernor",
    "S1StepResult",
    "S1BudgetResult",
    "S1BudgetSession",
    "S1BudgetForcer",
    "CacheReuseRegressionError",
    "extract_cache_n",
    "extract_prompt_n",
    "PrefixSignature",
    "compute_prefix_signature",
    "longest_common_prefix_tokens",
    "SlotRouteDecision",
    "CacheObservation",
    "CacheRegressionAlert",
    "CacheHealthReport",
    "StreamTokenEvent",
    "LlamaServerClient",
    "SlotAffinityPrefixRouter",
]


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_deepconf_and_prefix_router",
        "description": (
            "DeepConf online sliding-window confidence governor with Kalai IIV calibrated abstention, "
            "s1 budget forcing, and llama-server KV prefix-cache slot-affinity router."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["govern_and_route", "deepconf_vote", "prefix_route"],
                    "default": "govern_and_route",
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
    """Unified ExoCore deterministic dispatcher for DeepConf Governor & Prefix-Cache Slot Router."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'govern_and_route')
        if act in ("govern_and_route", "deepconf_vote"):
            gov = DeepConfGovernor(window_size=int(p.get("window_size", 4)), min_tokens_before_abort=4, warmup_traces=2)
            hi_stream = [{"logprobs": [-0.08, -3.5, -4.5, -5.0]} for _ in range(10)]
            lo_stream = [{"logprobs": [-2.4, -2.5, -2.6, -2.7]} for _ in range(10)]
            s1 = gov.score_sequence_online(hi_stream, trace_id="warmup_hi", answer=r"\boxed{42}", verified=True)
            s2 = gov.score_sequence_online(lo_stream, trace_id="warmup_lo", answer=r"\boxed{41}", verified=False)
            s3 = gov.score_sequence_online(hi_stream, trace_id="eval_hi", answer=r"\boxed{42}", verified=True)
            vote = gov.confidence_weighted_vote([s1, s2, s3])
            router = SlotAffinityPrefixRouter(num_slots=int(p.get("num_slots", 4)))
            msgs = [{"role": "system", "content": "You are a deterministic verifier."}, {"role": "user", "content": "Solve x^2 = 1764."}]
            d1 = router.route(msgs, session_id="sess_a")
            router.record_completion(d1, 0, prompt_n=24, updated_messages_or_prompt=msgs, session_id="sess_a", release=True)
            d2 = router.route(msgs + [{"role": "user", "content": "Check positive root."}], session_id="sess_a")
            obs2 = router.record_completion(d2, 24, prompt_n=32, updated_messages_or_prompt=msgs, session_id="sess_a", release=True)
            out: dict[str, Any] = {
                "ok": True,
                "engine": "deepconf_and_prefix_router",
                "action": act,
                "winning_answer": vote.winner_canonical,
                "winner_weight_share": round(float(vote.winner_weight_share), 6),
                "kill_threshold": round(float(gov.kill_threshold or 0.0), 6),
                "slot_affinity_preserved": bool(d1.id_slot == d2.id_slot),
                "cache_hit": bool(obs2.cache_hit),
                "cache_reuse_hit_ratio": round(float(obs2.observed_cache_n) / max(1, int(obs2.observed_prompt_n or 1)), 6),
            }
        elif act == "prefix_route":
            router = SlotAffinityPrefixRouter(num_slots=int(p.get("num_slots", 4)))
            msgs = p.get("messages") or [{"role": "user", "content": "Evaluate prefix slot affinity."}]
            dec = router.route(msgs, session_id=str(p.get("session_id", "default")))
            out = {
                "ok": True,
                "engine": "deepconf_and_prefix_router",
                "action": act,
                "id_slot": dec.id_slot,
                "reason": dec.reason,
                "prefix_match_tokens": dec.prefix_match_tokens,
            }
        else:
            out = {"ok": False, "engine": "deepconf_and_prefix_router", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "deepconf_and_prefix_router", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err
