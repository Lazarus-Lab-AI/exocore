"""ExoCore Wave-109 Pack 12: Runtime Prompt-Cache, Loop-Compute/ConvNeXt, CPU NUMA Roofline & Tool-Trace Compactor.

Clean-room pure Python 3.13+ stdlib + NumPy deterministic engine implementing:
  1. `plan_prefix_cache_and_provider_routing`: Prefix-stable prompt canonicalization
     (immutable system/vault/schema prefix first, volatile tail last), multi-turn KV
     prompt-cache hit economics, and exact multi-provider Pareto cost/latency arbitrage.
  2. `analyze_loop_compute_and_convnext`: Weight-shared Loop Transformer effective-depth,
     active-vs-unique parameter, KV-cache, FLOPs, and diminishing-returns perplexity model,
     plus matched-parameter Looped ConvNeXt vs Looped ViT receptive-field & FLOPs crossover
     analysis (arXiv:2612.37755).
  3. `optimize_cpu_numa_thread_roofline`: Dual/multi-socket NUMA CPU inference roofline
     analyzer modeling physical-core pinning vs SMT contention cliff, cross-socket NUMA
     penalty, SIMD ridge point, and optimal `--threads` / `--threads-batch` settings.
  4. `compact_tool_trace_storage`: Content-addressed SHA-256 tool-call trace compactor
     with blob deduplication, stale-window truncation preserving cryptographic audit
     pointers, exact metadata-loss verification, and SQLite compaction plan.
  5. `self_cert`: Non-vacuous deterministic invariant and adversarial fail-closed
     verification across all 4 actions.

Copyright (c) 2026 Lazarus Lab AI. MIT License.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

import numpy as np

ENGINE_ID = "runtime_promptcache_loop_roofline"
REQUIRES_SCIPY = False

_ACTIONS = (
    "plan_prefix_cache_and_provider_routing",
    "analyze_loop_compute_and_convnext",
    "optimize_cpu_numa_thread_roofline",
    "compact_tool_trace_storage",
    "self_cert",
)

_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SAFE_REL_PATH_RE = re.compile(r"^[A-Za-z0-9._/-]{1,160}$")
_DRIVE_LETTER_RE = re.compile(r"^[A-Za-z]:")

_VOLATILE_PATTERNS = (
    re.compile(r"\b20\d{2}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b"),
    re.compile(r"\b(?:timestamp|unix_ts|epoch_ms|turn_id|turn_counter|request_id|session_nonce|trace_id)\s*[:=]", re.IGNORECASE),
    re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE),
)

_SEGMENT_STABILITY_TIER: dict[str, int] = {
    "system_static": 0,
    "vault_immutable": 0,
    "tool_schema": 0,
    "few_shot_static": 0,
    "conversation_history": 1,
    "volatile_timestamp": 2,
    "turn_counter": 2,
    "per_turn_trace": 2,
    "user_query": 2,
}

_VALID_ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})
_VALID_TRACE_STATUS = frozenset({"ok", "error", "timeout", "cached"})

_SIMD_SPECS: dict[str, dict[str, float]] = {
    "neon": {"fp32_lanes": 4.0, "quant_accel": 1.6, "l1_efficiency": 0.88},
    "avx2": {"fp32_lanes": 8.0, "quant_accel": 1.8, "l1_efficiency": 0.86},
    "sve": {"fp32_lanes": 8.0, "quant_accel": 2.0, "l1_efficiency": 0.90},
    "avx512": {"fp32_lanes": 16.0, "quant_accel": 2.2, "l1_efficiency": 0.91},
    "amx": {"fp32_lanes": 32.0, "quant_accel": 3.5, "l1_efficiency": 0.93},
}

_MAX_PAYLOAD_DEPTH = 16
_MAX_PAYLOAD_NODES = 20_000
_MAX_SEQ_LEN = 2048
_MAX_DICT_KEYS = 256
_MAX_STR_LEN = 262_144


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _digest_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_finite_json(value: Any) -> None:
    """Fail-closed O(N) structural & RFC-8259 finite validator with strict DoS bounds."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    seen = 0
    while stack:
        item, depth = stack.pop()
        seen += 1
        if seen > _MAX_PAYLOAD_NODES or depth > _MAX_PAYLOAD_DEPTH:
            raise ValueError("Payload exceeds maximum structural depth or node budget")
        kind = type(item)
        if kind is float:
            if not math.isfinite(item):
                raise ValueError("Non-finite float (NaN/Inf) rejected")
        elif kind is str:
            if len(item) > _MAX_STR_LEN:
                raise ValueError("String value exceeds maximum allowed byte/char length")
            if "\x00" in item:
                raise ValueError("Null byte in string rejected")
        elif kind in (int, bool, type(None)):
            continue
        elif kind is dict:
            if len(item) > _MAX_DICT_KEYS:
                raise ValueError("JSON object exceeds maximum allowed key count")
            for k, v in item.items():
                if type(k) is not str:
                    raise ValueError("JSON object keys must be strings")
                if len(k) > 256 or "\x00" in k:
                    raise ValueError("JSON object key invalid")
                stack.append((v, depth + 1))
        elif kind in (list, tuple):
            if len(item) > _MAX_SEQ_LEN:
                raise ValueError("JSON array exceeds maximum allowed length")
            for child in item:
                stack.append((child, depth + 1))
        else:
            raise ValueError(f"Unsupported payload value type: {kind.__name__}")


def _sanitize_json(value: Any) -> Any:
    if value is None or type(value) is bool or type(value) is str:
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if type(value) is int or isinstance(value, np.integer):
        return int(value)
    if type(value) is float or isinstance(value, np.floating):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError("Computed non-finite numeric output")
        return fval
    if isinstance(value, np.ndarray):
        return [_sanitize_json(x) for x in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(x) for x in value]
    raise ValueError(f"Non-serializable output type: {type(value).__name__}")


def _check_allowed_keys(params: dict[str, Any], allowed: set[str], scope: str) -> None:
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"Unknown parameter(s) for {scope}: {unknown}")


def _validate_safe_slug(value: Any, field_name: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"Field {field_name!r} must be a non-empty string")
    s = value.strip()
    if ".." in s or "/" in s or "\\" in s or "~" in s or _DRIVE_LETTER_RE.match(s):
        raise ValueError(f"Path traversal or unsafe path characters rejected in {field_name!r}")
    if not _SAFE_SLUG_RE.match(s):
        raise ValueError(f"Field {field_name!r} must match ^[A-Za-z0-9._-]{{1,64}}$")
    return s


def _validate_safe_rel_path(value: Any, field_name: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"Field {field_name!r} must be a non-empty string")
    s = value.strip()
    if (
        s.startswith("/")
        or s.startswith("~")
        or "\\" in s
        or ".." in s.split("/")
        or ".." in s
        or _DRIVE_LETTER_RE.match(s)
        or "/etc/" in s.lower()
    ):
        raise ValueError(f"Path traversal or absolute path rejected in {field_name!r}")
    if not _SAFE_REL_PATH_RE.match(s):
        raise ValueError(f"Field {field_name!r} contains disallowed path characters")
    return s


def _get_bool(params: dict[str, Any], key: str, default: bool) -> bool:
    if key not in params:
        return default
    raw = params[key]
    if type(raw) is not bool:
        raise ValueError(f"Parameter {key!r} must be a boolean")
    return raw


def _get_int(
    params: dict[str, Any],
    key: str,
    default: int,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if key not in params:
        val = default
    else:
        raw = params[key]
        if isinstance(raw, bool) or type(raw) is not int:
            raise ValueError(f"Parameter {key!r} must be an integer (booleans rejected)")
        val = raw
    if min_val is not None and val < min_val:
        raise ValueError(f"Parameter {key!r} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"Parameter {key!r} must be <= {max_val}")
    return val


def _get_float(
    params: dict[str, Any],
    key: str,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if key not in params:
        val = float(default)
    else:
        raw = params[key]
        if isinstance(raw, bool) or type(raw) not in (int, float):
            raise ValueError(f"Parameter {key!r} must be a finite number (booleans rejected)")
        val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Parameter {key!r} must be finite")
    if strictly_positive and val <= 0.0:
        raise ValueError(f"Parameter {key!r} must be > 0")
    if min_val is not None and val < min_val:
        raise ValueError(f"Parameter {key!r} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"Parameter {key!r} must be <= {max_val}")
    return val


def _get_str(
    params: dict[str, Any],
    key: str,
    default: str,
    *,
    allowed: set[str] | frozenset[str] | None = None,
) -> str:
    if key not in params:
        val = default
    else:
        raw = params[key]
        if type(raw) is not str or not raw.strip():
            raise ValueError(f"Parameter {key!r} must be a non-empty string")
        val = raw.strip()
    if allowed is not None and val not in allowed:
        raise ValueError(f"Parameter {key!r} must be one of {sorted(allowed)}")
    return val


def _estimate_tokens(text: str) -> int:
    byte_len = len(text.encode("utf-8"))
    if byte_len == 0:
        return 1
    return max(1, int(math.ceil(byte_len / 3.8)))


def _has_volatile_signature(text: str) -> bool:
    return any(pat.search(text) is not None for pat in _VOLATILE_PATTERNS)


def _default_prefix_messages() -> list[dict[str, Any]]:
    return [
        {
            "segment_id": "hdr_ts",
            "role": "system",
            "segment_type": "volatile_timestamp",
            "volatile": True,
            "content": "Current timestamp: 2026-12-24T14:30:00Z | request_id=9f32b4a1-2e4d-4c8a-81be-7a4f1b20e311",
            "tokens": 36,
        },
        {
            "segment_id": "sys_core",
            "role": "system",
            "segment_type": "system_static",
            "volatile": False,
            "content": (
                "Deterministic coding and verification runtime specification. Follow strict "
                "owner-sovereign policies, cite exact line evidence, preserve invariants, and "
                "emit RFC-8259 JSON receipts for every tool execution."
            ),
            "tokens": 2600,
        },
        {
            "segment_id": "vault_tools",
            "role": "system",
            "segment_type": "tool_schema",
            "volatile": False,
            "content": (
                "Immutable tool schema registry and architecture vault contract covering "
                "static analysis, symbolic diff checks, bounded file slicing, and deterministic "
                "test harness interfaces."
            ),
            "tokens": 9400,
        },
        {
            "segment_id": "turn_meta",
            "role": "system",
            "segment_type": "turn_counter",
            "volatile": True,
            "content": "turn_counter=7 | per_turn_trace=retry_budget_remaining:3",
            "tokens": 28,
        },
        {
            "segment_id": "hist_01",
            "role": "user",
            "segment_type": "conversation_history",
            "volatile": False,
            "content": "Inspect module interfaces and verify strict finite numeric guards across handlers.",
            "tokens": 1800,
        },
        {
            "segment_id": "user_now",
            "role": "user",
            "segment_type": "user_query",
            "volatile": True,
            "content": "Generate the patch plan for the roofline module and report expected speedup.",
            "tokens": 240,
        },
    ]


def _default_providers() -> list[dict[str, Any]]:
    return [
        {
            "provider_id": "direct_frontier_premium",
            "base_input_usd_per_m": 3.00,
            "cached_input_usd_per_m": 0.30,
            "cache_write_usd_per_m": 3.75,
            "output_usd_per_m": 15.00,
            "prefill_tok_per_s": 26000.0,
            "cached_prefill_tok_per_s": 160000.0,
            "decode_tok_per_s": 78.0,
            "reliability": 0.999,
            "supports_prefix_cache": True,
            "ttft_overhead_ms": 140.0,
        },
        {
            "provider_id": "openrouter_tier1_cached",
            "base_input_usd_per_m": 0.80,
            "cached_input_usd_per_m": 0.08,
            "cache_write_usd_per_m": 0.80,
            "output_usd_per_m": 3.20,
            "prefill_tok_per_s": 34000.0,
            "cached_prefill_tok_per_s": 210000.0,
            "decode_tok_per_s": 115.0,
            "reliability": 0.996,
            "supports_prefix_cache": True,
            "ttft_overhead_ms": 110.0,
        },
        {
            "provider_id": "openrouter_value_cached",
            "base_input_usd_per_m": 0.20,
            "cached_input_usd_per_m": 0.02,
            "cache_write_usd_per_m": 0.20,
            "output_usd_per_m": 0.72,
            "prefill_tok_per_s": 28000.0,
            "cached_prefill_tok_per_s": 175000.0,
            "decode_tok_per_s": 92.0,
            "reliability": 0.991,
            "supports_prefix_cache": True,
            "ttft_overhead_ms": 165.0,
        },
        {
            "provider_id": "openrouter_fast_uncached",
            "base_input_usd_per_m": 0.55,
            "cached_input_usd_per_m": 0.55,
            "cache_write_usd_per_m": 0.55,
            "output_usd_per_m": 1.80,
            "prefill_tok_per_s": 55000.0,
            "cached_prefill_tok_per_s": 55000.0,
            "decode_tok_per_s": 165.0,
            "reliability": 0.994,
            "supports_prefix_cache": False,
            "ttft_overhead_ms": 85.0,
        },
        {
            "provider_id": "spot_unreliable_budget",
            "base_input_usd_per_m": 0.14,
            "cached_input_usd_per_m": 0.03,
            "cache_write_usd_per_m": 0.14,
            "output_usd_per_m": 0.45,
            "prefill_tok_per_s": 14000.0,
            "cached_prefill_tok_per_s": 70000.0,
            "decode_tok_per_s": 42.0,
            "reliability": 0.945,
            "supports_prefix_cache": True,
            "ttft_overhead_ms": 380.0,
        },
    ]


def _plan_prefix_cache_and_provider_routing(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "messages",
        "providers",
        "session_turns",
        "avg_new_user_tokens_per_turn",
        "avg_output_tokens_per_turn",
        "cache_ttl_seconds",
        "turn_interval_seconds",
        "max_ttft_ms",
        "min_decode_tok_per_s",
        "min_reliability",
        "cost_weight",
        "latency_weight",
    }
    _check_allowed_keys(params, allowed, "plan_prefix_cache_and_provider_routing")

    session_turns = _get_int(params, "session_turns", 12, min_val=1, max_val=256)
    avg_new_user_tok = _get_int(params, "avg_new_user_tokens_per_turn", 220, min_val=1, max_val=100_000)
    avg_out_tok = _get_int(params, "avg_output_tokens_per_turn", 380, min_val=1, max_val=100_000)
    cache_ttl_s = _get_float(params, "cache_ttl_seconds", 300.0, strictly_positive=True, max_val=86400.0)
    turn_interval_s = _get_float(params, "turn_interval_seconds", 20.0, min_val=0.0, max_val=86400.0)
    max_ttft_ms = _get_float(params, "max_ttft_ms", 900.0, strictly_positive=True, max_val=120_000.0)
    min_decode_tps = _get_float(params, "min_decode_tok_per_s", 60.0, strictly_positive=True, max_val=50_000.0)
    min_reliability = _get_float(params, "min_reliability", 0.99, min_val=0.0, max_val=1.0)
    cost_weight = _get_float(params, "cost_weight", 0.65, min_val=0.0, max_val=1.0)
    latency_weight = _get_float(params, "latency_weight", 0.35, min_val=0.0, max_val=1.0)
    if cost_weight + latency_weight <= 0.0:
        raise ValueError("Sum of 'cost_weight' and 'latency_weight' must be > 0")

    raw_messages = params.get("messages", _default_prefix_messages())
    if not isinstance(raw_messages, list) or len(raw_messages) == 0:
        raise ValueError("Parameter 'messages' must be a non-empty list")
    if len(raw_messages) > 256:
        raise ValueError("Parameter 'messages' exceeds maximum 256 segments")

    parsed_msgs: list[dict[str, Any]] = []
    allowed_msg_keys = {"segment_id", "role", "segment_type", "volatile", "content", "tokens"}
    for idx, raw_m in enumerate(raw_messages):
        if not isinstance(raw_m, dict):
            raise ValueError(f"messages[{idx}] must be an object")
        _check_allowed_keys(raw_m, allowed_msg_keys, f"messages[{idx}]")
        seg_id = _validate_safe_slug(raw_m.get("segment_id", f"seg_{idx:03d}"), f"messages[{idx}].segment_id")
        role = _get_str(raw_m, "role", "user", allowed=_VALID_ROLES)
        content_raw = raw_m.get("content")
        if type(content_raw) is not str or not content_raw.strip():
            raise ValueError(f"messages[{idx}].content must be a non-empty string")
        default_seg_type = "system_static" if role in ("system", "developer") else "user_query"
        seg_type = _get_str(raw_m, "segment_type", default_seg_type, allowed=set(_SEGMENT_STABILITY_TIER))
        explicit_vol = _get_bool(raw_m, "volatile", _SEGMENT_STABILITY_TIER[seg_type] == 2)
        inferred_vol = _has_volatile_signature(content_raw)
        is_volatile = explicit_vol or inferred_vol or (_SEGMENT_STABILITY_TIER[seg_type] == 2)
        tier = 2 if is_volatile else _SEGMENT_STABILITY_TIER[seg_type]
        if "tokens" in raw_m:
            tok_count = _get_int(raw_m, "tokens", 1, min_val=1, max_val=2_000_000)
        else:
            tok_count = _estimate_tokens(content_raw)
        parsed_msgs.append({
            "original_index": idx,
            "segment_id": seg_id,
            "role": role,
            "segment_type": seg_type,
            "stability_tier": tier,
            "is_volatile": is_volatile,
            "volatile_pattern_detected": inferred_vol,
            "tokens": tok_count,
            "content": content_raw,
            "content_sha256": _digest_str(content_raw),
        })

    # Detect original prefix-busting hazards (any volatile segment appearing before a static/history segment)
    first_volatile_idx: int | None = None
    original_contiguous_static_tokens = 0
    original_prefix_items: list[dict[str, Any]] = []
    cache_buster_hazards: list[dict[str, Any]] = []

    for m in parsed_msgs:
        if m["is_volatile"]:
            if first_volatile_idx is None:
                first_volatile_idx = m["original_index"]
        else:
            if first_volatile_idx is None:
                original_contiguous_static_tokens += m["tokens"]
                original_prefix_items.append({
                    "role": m["role"],
                    "segment_type": m["segment_type"],
                    "content": m["content"],
                })
            else:
                cache_buster_hazards.append({
                    "segment_id": m["segment_id"],
                    "original_index": m["original_index"],
                    "blocked_by_volatile_index": first_volatile_idx,
                    "invalidated_static_tokens": m["tokens"],
                    "reason": "static_or_history_segment_placed_after_volatile_content",
                })

    # Canonical stable ordering: Tier 0 (static) -> Tier 1 (append-only history) -> Tier 2 (volatile tail)
    canonical_msgs = sorted(
        parsed_msgs,
        key=lambda m: (m["stability_tier"], m["original_index"]),
    )

    static_prefix_msgs = [m for m in canonical_msgs if m["stability_tier"] == 0]
    history_msgs = [m for m in canonical_msgs if m["stability_tier"] == 1]
    volatile_tail_msgs = [m for m in canonical_msgs if m["stability_tier"] == 2]

    static_prefix_tokens = sum(m["tokens"] for m in static_prefix_msgs)
    history_tokens = sum(m["tokens"] for m in history_msgs)
    volatile_tail_tokens = sum(m["tokens"] for m in volatile_tail_msgs)
    total_turn1_input_tokens = static_prefix_tokens + history_tokens + volatile_tail_tokens

    static_prefix_payload = [
        {"role": m["role"], "segment_type": m["segment_type"], "content": m["content"]}
        for m in static_prefix_msgs
    ]
    full_canonical_payload = [
        {"role": m["role"], "segment_type": m["segment_type"], "content": m["content"]}
        for m in canonical_msgs
    ]
    original_prefix_sha256 = _digest(original_prefix_items)
    canonical_static_prefix_sha256 = _digest(static_prefix_payload)
    canonical_full_prompt_sha256 = _digest(full_canonical_payload)

    # Multi-turn KV-cache accumulation simulation
    cache_stays_warm = turn_interval_s <= cache_ttl_s
    naive_total_cached_tok = 0
    naive_total_uncached_tok = 0
    naive_total_cache_write_tok = 0

    canon_total_cached_tok = 0
    canon_total_uncached_tok = 0
    canon_total_cache_write_tok = 0

    total_output_tok = session_turns * avg_out_tok
    turn_delta_growth = avg_new_user_tok + avg_out_tok

    per_turn_breakdown: list[dict[str, Any]] = []
    prior_canonical_prefix = 0
    prior_naive_prefix = 0

    for t in range(1, session_turns + 1):
        extra_hist = (t - 1) * turn_delta_growth
        turn_total_in = total_turn1_input_tokens + extra_hist

        if t == 1 or not cache_stays_warm:
            canon_cached = 0
            canon_write = static_prefix_tokens + history_tokens + extra_hist
            canon_uncached = volatile_tail_tokens

            naive_cached = 0
            naive_write = original_contiguous_static_tokens
            naive_uncached = turn_total_in - naive_write
        else:
            canon_cached = prior_canonical_prefix
            # Incremental append of last turn's user+assistant becomes newly cacheable prefix
            canon_write = min(turn_delta_growth, max(0, turn_total_in - canon_cached - volatile_tail_tokens))
            canon_uncached = max(0, turn_total_in - canon_cached - canon_write)

            naive_cached = prior_naive_prefix
            naive_write = 0
            naive_uncached = max(0, turn_total_in - naive_cached)

        canon_total_cached_tok += canon_cached
        canon_total_cache_write_tok += canon_write
        canon_total_uncached_tok += canon_uncached

        naive_total_cached_tok += naive_cached
        naive_total_cache_write_tok += naive_write
        naive_total_uncached_tok += naive_uncached

        prior_canonical_prefix = static_prefix_tokens + history_tokens + extra_hist + turn_delta_growth
        prior_naive_prefix = original_contiguous_static_tokens

        per_turn_breakdown.append({
            "turn": t,
            "total_input_tokens": turn_total_in,
            "canonical_cached_tokens": canon_cached,
            "canonical_uncached_tokens": canon_uncached + canon_write,
            "naive_cached_tokens": naive_cached,
            "naive_uncached_tokens": naive_uncached + naive_write,
        })

    total_session_input_tokens = canon_total_cached_tok + canon_total_cache_write_tok + canon_total_uncached_tok
    canonical_cache_hit_ratio = (
        canon_total_cached_tok / float(total_session_input_tokens) if total_session_input_tokens > 0 else 0.0
    )
    naive_cache_hit_ratio = (
        naive_total_cached_tok / float(total_session_input_tokens) if total_session_input_tokens > 0 else 0.0
    )

    # Parse & validate candidate providers
    raw_providers = params.get("providers", _default_providers())
    if not isinstance(raw_providers, list) or len(raw_providers) == 0:
        raise ValueError("Parameter 'providers' must be a non-empty list")
    if len(raw_providers) > 64:
        raise ValueError("Parameter 'providers' exceeds maximum 64 candidates")

    allowed_prov_keys = {
        "provider_id",
        "base_input_usd_per_m",
        "cached_input_usd_per_m",
        "cache_write_usd_per_m",
        "output_usd_per_m",
        "prefill_tok_per_s",
        "cached_prefill_tok_per_s",
        "decode_tok_per_s",
        "reliability",
        "supports_prefix_cache",
        "ttft_overhead_ms",
    }
    seen_prov_ids: set[str] = set()
    evaluated_providers: list[dict[str, Any]] = []

    for idx, rp in enumerate(raw_providers):
        if not isinstance(rp, dict):
            raise ValueError(f"providers[{idx}] must be an object")
        _check_allowed_keys(rp, allowed_prov_keys, f"providers[{idx}]")
        pid = _validate_safe_slug(rp.get("provider_id"), f"providers[{idx}].provider_id")
        if pid in seen_prov_ids:
            raise ValueError(f"Duplicate provider_id {pid!r}")
        seen_prov_ids.add(pid)

        base_in = _get_float(rp, "base_input_usd_per_m", 1.0, strictly_positive=True, max_val=1000.0)
        cached_in = _get_float(rp, "cached_input_usd_per_m", base_in, min_val=0.0, max_val=1000.0)
        write_in = _get_float(rp, "cache_write_usd_per_m", base_in, min_val=0.0, max_val=2000.0)
        out_usd = _get_float(rp, "output_usd_per_m", 3.0, min_val=0.0, max_val=5000.0)
        prefill_tps = _get_float(rp, "prefill_tok_per_s", 25000.0, strictly_positive=True, max_val=10_000_000.0)
        cached_prefill_tps = _get_float(
            rp, "cached_prefill_tok_per_s", prefill_tps * 6.0, strictly_positive=True, max_val=50_000_000.0
        )
        decode_tps = _get_float(rp, "decode_tok_per_s", 80.0, strictly_positive=True, max_val=100_000.0)
        reliability = _get_float(rp, "reliability", 0.995, min_val=0.0, max_val=1.0)
        supports_cache = _get_bool(rp, "supports_prefix_cache", cached_in < base_in)
        ttft_overhead = _get_float(rp, "ttft_overhead_ms", 120.0, min_val=0.0, max_val=30_000.0)

        # Session cost WITHOUT prompt caching at all
        no_cache_in_cost = (total_session_input_tokens / 1e6) * base_in
        out_cost = (total_output_tok / 1e6) * out_usd
        no_cache_total_cost = no_cache_in_cost + out_cost

        # Session cost WITH naive (original) layout
        if supports_cache:
            naive_in_cost = (
                (naive_total_cached_tok / 1e6) * cached_in
                + (naive_total_cache_write_tok / 1e6) * write_in
                + (naive_total_uncached_tok / 1e6) * base_in
            )
            canon_in_cost = (
                (canon_total_cached_tok / 1e6) * cached_in
                + (canon_total_cache_write_tok / 1e6) * write_in
                + (canon_total_uncached_tok / 1e6) * base_in
            )
            eff_cached_tok = canon_total_cached_tok
            eff_uncached_tok = canon_total_cache_write_tok + canon_total_uncached_tok
        else:
            naive_in_cost = no_cache_in_cost
            canon_in_cost = no_cache_in_cost
            eff_cached_tok = 0
            eff_uncached_tok = total_session_input_tokens

        naive_total_cost = naive_in_cost + out_cost
        canon_total_cost = canon_in_cost + out_cost

        input_cache_savings_pct = (
            100.0 * (no_cache_in_cost - canon_in_cost) / no_cache_in_cost if no_cache_in_cost > 0.0 else 0.0
        )
        total_cache_savings_pct = (
            100.0 * (no_cache_total_cost - canon_total_cost) / no_cache_total_cost
            if no_cache_total_cost > 0.0
            else 0.0
        )
        layout_fix_savings_pct = (
            100.0 * (naive_total_cost - canon_total_cost) / naive_total_cost if naive_total_cost > 0.0 else 0.0
        )

        # Mean TTFT and full turn latency (ms)
        mean_cached_per_turn = eff_cached_tok / float(session_turns)
        mean_uncached_per_turn = eff_uncached_tok / float(session_turns)
        mean_all_in_per_turn = total_session_input_tokens / float(session_turns)

        ttft_no_cache_ms = ttft_overhead + 1000.0 * (mean_all_in_per_turn / prefill_tps)
        ttft_canon_ms = (
            ttft_overhead
            + 1000.0 * (mean_uncached_per_turn / prefill_tps)
            + 1000.0 * (mean_cached_per_turn / cached_prefill_tps)
        )
        decode_ms = 1000.0 * (avg_out_tok / decode_tps)
        mean_turn_latency_ms = ttft_canon_ms + decode_ms
        ttft_speedup = ttft_no_cache_ms / max(ttft_canon_ms, 1e-6)

        sla_compliant = (
            ttft_canon_ms <= max_ttft_ms
            and decode_tps >= min_decode_tps
            and reliability >= min_reliability
        )

        evaluated_providers.append({
            "provider_id": pid,
            "supports_prefix_cache": supports_cache,
            "prompt_cache_discount_ratio": round(1.0 - (cached_in / base_in), 6) if supports_cache else 0.0,
            "no_cache_session_cost_usd": round(no_cache_total_cost, 6),
            "naive_layout_session_cost_usd": round(naive_total_cost, 6),
            "canonical_session_cost_usd": round(canon_total_cost, 6),
            "input_cache_savings_pct": round(input_cache_savings_pct, 4),
            "total_cache_savings_pct": round(total_cache_savings_pct, 4),
            "layout_fix_savings_pct": round(layout_fix_savings_pct, 4),
            "ttft_no_cache_ms": round(ttft_no_cache_ms, 3),
            "mean_ttft_ms": round(ttft_canon_ms, 3),
            "ttft_speedup": round(ttft_speedup, 4),
            "decode_tok_per_s": round(decode_tps, 3),
            "mean_turn_latency_ms": round(mean_turn_latency_ms, 3),
            "reliability": round(reliability, 6),
            "sla_compliant": sla_compliant,
        })

    # Exact Pareto frontier over (canonical_session_cost_usd min, mean_turn_latency_ms min, -reliability min)
    sla_pool = [p for p in evaluated_providers if p["sla_compliant"]]
    pareto_pool = sla_pool if sla_pool else evaluated_providers

    pareto_frontier: list[dict[str, Any]] = []
    for cand in pareto_pool:
        dominated = False
        for other in pareto_pool:
            if other["provider_id"] == cand["provider_id"]:
                continue
            no_worse = (
                other["canonical_session_cost_usd"] <= cand["canonical_session_cost_usd"] + 1e-12
                and other["mean_turn_latency_ms"] <= cand["mean_turn_latency_ms"] + 1e-12
                and other["reliability"] >= cand["reliability"] - 1e-12
            )
            strictly_better = (
                other["canonical_session_cost_usd"] < cand["canonical_session_cost_usd"] - 1e-12
                or other["mean_turn_latency_ms"] < cand["mean_turn_latency_ms"] - 1e-12
                or other["reliability"] > cand["reliability"] + 1e-12
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            pareto_frontier.append(cand)

    pareto_frontier.sort(key=lambda p: (p["canonical_session_cost_usd"], p["mean_turn_latency_ms"], p["provider_id"]))

    # Scalarized selection on Pareto frontier using normalized cost & latency weights
    w_sum = cost_weight + latency_weight
    wc = cost_weight / w_sum
    wl = latency_weight / w_sum
    costs = np.array([p["canonical_session_cost_usd"] for p in pareto_frontier], dtype=np.float64)
    lats = np.array([p["mean_turn_latency_ms"] for p in pareto_frontier], dtype=np.float64)
    c_span = float(np.max(costs) - np.min(costs))
    l_span = float(np.max(lats) - np.min(lats))
    best_provider = pareto_frontier[0]
    best_score = float("inf")
    for p in pareto_frontier:
        c_norm = (p["canonical_session_cost_usd"] - float(np.min(costs))) / c_span if c_span > 1e-12 else 0.0
        l_norm = (p["mean_turn_latency_ms"] - float(np.min(lats))) / l_span if l_span > 1e-12 else 0.0
        score = wc * c_norm + wl * l_norm
        if score < best_score - 1e-12 or (abs(score - best_score) <= 1e-12 and p["provider_id"] < best_provider["provider_id"]):
            best_score = score
            best_provider = p

    all_costs = [p["canonical_session_cost_usd"] for p in evaluated_providers]
    sla_costs = [p["canonical_session_cost_usd"] for p in sla_pool] if sla_pool else all_costs
    all_spread_ratio = max(all_costs) / max(min(all_costs), 1e-12)
    sla_spread_ratio = max(sla_costs) / max(min(sla_costs), 1e-12)

    return {
        "prefix_canonicalization": {
            "original_segment_order": [m["segment_id"] for m in parsed_msgs],
            "canonical_segment_order": [m["segment_id"] for m in canonical_msgs],
            "reordered": [m["segment_id"] for m in parsed_msgs] != [m["segment_id"] for m in canonical_msgs],
            "cache_buster_hazard_count": len(cache_buster_hazards),
            "cache_buster_hazards": cache_buster_hazards,
            "original_prefix_sha256": original_prefix_sha256,
            "canonical_static_prefix_sha256": canonical_static_prefix_sha256,
            "canonical_full_prompt_sha256": canonical_full_prompt_sha256,
            "token_split_turn_1": {
                "static_prefix_tokens": static_prefix_tokens,
                "semi_stable_history_tokens": history_tokens,
                "volatile_tail_tokens": volatile_tail_tokens,
                "total_input_tokens": total_turn1_input_tokens,
                "original_contiguous_cacheable_tokens": original_contiguous_static_tokens,
                "canonical_cacheable_tokens": static_prefix_tokens + history_tokens,
            },
        },
        "multi_turn_cache_economics": {
            "session_turns": session_turns,
            "cache_stays_warm": cache_stays_warm,
            "total_session_input_tokens": total_session_input_tokens,
            "total_session_output_tokens": total_output_tok,
            "canonical_cached_tokens": canon_total_cached_tok,
            "canonical_uncached_tokens": canon_total_uncached_tok + canon_total_cache_write_tok,
            "canonical_cache_hit_ratio": round(canonical_cache_hit_ratio, 6),
            "naive_cached_tokens": naive_total_cached_tok,
            "naive_cache_hit_ratio": round(naive_cache_hit_ratio, 6),
            "cache_hit_gain_pp": round(100.0 * (canonical_cache_hit_ratio - naive_cache_hit_ratio), 4),
            "turn_schedule_sample": per_turn_breakdown[:4] + (per_turn_breakdown[-1:] if len(per_turn_breakdown) > 4 else []),
        },
        "provider_pareto_routing": {
            "sla_feasible": len(sla_pool) > 0,
            "sla_compliant_count": len(sla_pool),
            "total_providers_evaluated": len(evaluated_providers),
            "selected_provider_id": best_provider["provider_id"],
            "selected_provider": best_provider,
            "pareto_frontier_ids": [p["provider_id"] for p in pareto_frontier],
            "pareto_frontier": pareto_frontier,
            "all_providers": evaluated_providers,
            "sla_price_spread_arbitrage_ratio": round(sla_spread_ratio, 4),
            "market_price_spread_arbitrage_ratio": round(all_spread_ratio, 4),
            "max_input_cache_savings_pct": round(max(p["input_cache_savings_pct"] for p in evaluated_providers), 4),
        },
    }


def _analyze_loop_compute_and_convnext(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "l_pre",
        "l_loop",
        "l_post",
        "k_values",
        "d_model",
        "d_ff",
        "n_heads",
        "n_kv_heads",
        "head_dim",
        "vocab_size",
        "seq_len",
        "batch_size",
        "dtype_bytes",
        "share_kv_across_loops",
        "base_perplexity",
        "asymptotic_ppl_floor",
        "loop_decay_rate",
        "image_size",
        "patch_size",
        "stem_kernel",
        "stem_stride",
        "pre_loop_strides",
        "conv_kernel_size",
        "conv_blocks_per_loop",
        "conv_channels",
        "vit_num_heads",
        "resolution_sweep",
    }
    _check_allowed_keys(params, allowed, "analyze_loop_compute_and_convnext")

    l_pre = _get_int(params, "l_pre", 4, min_val=0, max_val=64)
    l_loop = _get_int(params, "l_loop", 12, min_val=1, max_val=64)
    l_post = _get_int(params, "l_post", 4, min_val=0, max_val=64)
    d_model = _get_int(params, "d_model", 4096, min_val=64, max_val=32768)
    d_ff = _get_int(params, "d_ff", 11008, min_val=128, max_val=131072)
    n_heads = _get_int(params, "n_heads", 32, min_val=1, max_val=256)
    n_kv_heads = _get_int(params, "n_kv_heads", 8, min_val=1, max_val=n_heads)
    head_dim = _get_int(params, "head_dim", 128, min_val=16, max_val=512)
    vocab_size = _get_int(params, "vocab_size", 151936, min_val=256, max_val=1_000_000)
    seq_len = _get_int(params, "seq_len", 4096, min_val=16, max_val=1_048_576)
    batch_size = _get_int(params, "batch_size", 1, min_val=1, max_val=512)
    dtype_bytes = _get_int(params, "dtype_bytes", 2, min_val=1, max_val=8)
    share_kv = _get_bool(params, "share_kv_across_loops", False)
    base_ppl = _get_float(params, "base_perplexity", 14.8, strictly_positive=True, max_val=10_000.0)
    floor_ppl = _get_float(params, "asymptotic_ppl_floor", 6.4, strictly_positive=True, max_val=base_ppl - 1e-6)
    decay_rate = _get_float(params, "loop_decay_rate", 0.58, strictly_positive=True, max_val=5.0)

    raw_k = params.get("k_values", [1, 2, 3, 4, 5, 6, 7, 8])
    if not isinstance(raw_k, list) or len(raw_k) == 0 or len(raw_k) > 32:
        raise ValueError("Parameter 'k_values' must be a list of 1..32 positive integers")
    k_values: list[int] = []
    for idx, kv in enumerate(raw_k):
        if isinstance(kv, bool) or type(kv) is not int or kv < 1 or kv > 32:
            raise ValueError(f"k_values[{idx}] must be an integer in [1, 32]")
        k_values.append(kv)
    k_values = sorted(set(k_values))

    # Part A: Loop Transformer exact parameter, KV, FLOPs, and perplexity dynamics
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    # GQA (Wq, Wk, Wv, Wo) + SwiGLU FFN (Wgate, Wup, Wdown) + 2x RMSNorm
    params_per_layer = (
        d_model * q_dim
        + 2 * d_model * kv_dim
        + q_dim * d_model
        + 3 * d_model * d_ff
        + 2 * d_model
    )
    emb_and_head_params = 2 * vocab_size * d_model
    physical_layers = l_pre + l_loop + l_post
    unique_params = emb_and_head_params + physical_layers * params_per_layer

    kv_bytes_per_layer = 2 * batch_size * seq_len * n_kv_heads * head_dim * dtype_bytes
    shared_kv_gb = (physical_layers * kv_bytes_per_layer) / (1024.0 ** 3)

    loop_sweep: list[dict[str, Any]] = []
    prev_ppl: float | None = None
    prev_decode_tflops: float | None = None
    best_efficiency_k = k_values[0]
    best_efficiency_score = -1.0

    for k in k_values:
        d_eff = l_pre + k * l_loop + l_post
        active_params = emb_and_head_params + d_eff * params_per_layer
        active_to_unique = active_params / float(unique_params)

        kv_layers = physical_layers if share_kv else d_eff
        kv_gb = (kv_layers * kv_bytes_per_layer) / (1024.0 ** 3)
        full_kv_gb = (d_eff * kv_bytes_per_layer) / (1024.0 ** 3)

        # Prefill FLOPs over full batch * seq_len (causal attention = 2 * S^2 * q_dim per layer)
        prefill_linear_flops = 2.0 * batch_size * seq_len * (d_eff * params_per_layer + vocab_size * d_model)
        prefill_attn_flops = 2.0 * batch_size * d_eff * (seq_len ** 2) * q_dim
        prefill_total_tflops = (prefill_linear_flops + prefill_attn_flops) / 1e12

        # Single decode step FLOPs at context length seq_len
        decode_linear_flops = 2.0 * batch_size * (d_eff * params_per_layer + vocab_size * d_model)
        decode_attn_flops = 4.0 * batch_size * d_eff * seq_len * q_dim
        decode_step_gflops = (decode_linear_flops + decode_attn_flops) / 1e9

        # Contractive diminishing-returns perplexity curve across loop depth K
        ppl = floor_ppl + (base_ppl - floor_ppl) * math.exp(-decay_rate * (k - 1))
        marginal_ppl_drop = (prev_ppl - ppl) if prev_ppl is not None else 0.0
        marginal_gflops = (decode_step_gflops - prev_decode_tflops) if prev_decode_tflops is not None else decode_step_gflops
        ppl_drop_per_100gflops = (
            (100.0 * marginal_ppl_drop / marginal_gflops) if (prev_ppl is not None and marginal_gflops > 0.0) else 0.0
        )

        # Composite knee score balances cumulative perplexity reduction against compute multiple
        total_ppl_gain = base_ppl - ppl
        compute_multiple = d_eff / float(l_pre + l_loop + l_post)
        knee_score = total_ppl_gain / math.sqrt(compute_multiple)
        if knee_score > best_efficiency_score:
            best_efficiency_score = knee_score
            best_efficiency_k = k

        loop_sweep.append({
            "loop_k": k,
            "effective_depth": d_eff,
            "unique_params_b": round(unique_params / 1e9, 6),
            "active_params_b": round(active_params / 1e9, 6),
            "active_to_unique_param_ratio": round(active_to_unique, 6),
            "kv_cache_gb": round(kv_gb, 6),
            "unshared_kv_cache_gb": round(full_kv_gb, 6),
            "kv_saving_if_shared_pct": round(100.0 * (1.0 - shared_kv_gb / full_kv_gb), 4) if full_kv_gb > 0.0 else 0.0,
            "prefill_tflops": round(prefill_total_tflops, 6),
            "decode_step_gflops": round(decode_step_gflops, 6),
            "estimated_perplexity": round(ppl, 6),
            "marginal_ppl_improvement": round(marginal_ppl_drop, 6),
            "marginal_ppl_gain_per_100gflops": round(ppl_drop_per_100gflops, 6),
        })
        prev_ppl = ppl
        prev_decode_tflops = decode_step_gflops

    # Verify strict diminishing marginal returns across sorted K >= 2
    marginal_gains = [row["marginal_ppl_improvement"] for row in loop_sweep[1:]]
    strictly_diminishing = all(
        marginal_gains[i] > marginal_gains[i + 1] > 0.0 for i in range(len(marginal_gains) - 1)
    )

    # Part B: Looped ConvNeXt vs Matched-Parameter Looped ViT (arXiv:2612.37755)
    image_size = _get_int(params, "image_size", 224, min_val=32, max_val=4096)
    patch_size = _get_int(params, "patch_size", 16, min_val=4, max_val=64)
    stem_kernel = _get_int(params, "stem_kernel", 4, min_val=1, max_val=16)
    stem_stride = _get_int(params, "stem_stride", 4, min_val=1, max_val=16)
    conv_kernel = _get_int(params, "conv_kernel_size", 7, min_val=3, max_val=15)
    if conv_kernel % 2 == 0:
        raise ValueError("Parameter 'conv_kernel_size' must be an odd integer")
    conv_blocks_per_loop = _get_int(params, "conv_blocks_per_loop", 2, min_val=1, max_val=16)
    conv_channels = _get_int(params, "conv_channels", 384, min_val=32, max_val=4096)
    vit_num_heads = _get_int(params, "vit_num_heads", 6, min_val=1, max_val=64)

    raw_pre_strides = params.get("pre_loop_strides", [2])
    if not isinstance(raw_pre_strides, list) or len(raw_pre_strides) > 6:
        raise ValueError("Parameter 'pre_loop_strides' must be a list of up to 6 positive integers")
    pre_loop_strides: list[int] = []
    for idx, st in enumerate(raw_pre_strides):
        if isinstance(st, bool) or type(st) is not int or st < 1 or st > 4:
            raise ValueError(f"pre_loop_strides[{idx}] must be an integer in [1, 4]")
        pre_loop_strides.append(st)

    # Exact 2D Receptive Field recursion: RF_i = RF_{i-1} + (k_i - 1) * prod_{j < i} s_j
    rf_pre = 1 + (stem_kernel - 1) * 1
    stride_prod = stem_stride
    for st in pre_loop_strides:
        # Downsampling conv uses kernel = stride = st
        rf_pre += (st - 1) * stride_prod
        stride_prod *= st

    loop_stride = stride_prod
    if image_size < loop_stride or image_size < patch_size:
        raise ValueError("image_size must be >= total downsample stride and patch_size")

    # Matched-parameter block sizing: ConvNeXt block vs ViT block
    # ConvNeXt block: depthwise k*k*C + LN(2C) + pw1(C*4C + 4C) + pw2(4C*C + C) = C*k^2 + 8*C^2 + 7*C
    convnext_block_params = conv_channels * (conv_kernel ** 2) + 8 * (conv_channels ** 2) + 7 * conv_channels
    # ViT block: QKV(3D^2) + Out(D^2) + MLP(8D^2) + LN/bias(13D) ~ 12*D^2 + 13*D
    # Solve 12*D^2 + 13*D = convnext_block_params, snap D to multiple of vit_num_heads
    raw_vit_d = (-13.0 + math.sqrt(169.0 + 48.0 * convnext_block_params)) / 24.0
    vit_dim = max(vit_num_heads * 8, int(round(raw_vit_d / vit_num_heads)) * vit_num_heads)
    vit_block_params = 12 * (vit_dim ** 2) + 13 * vit_dim

    def _convnext_loop_gflops(res: int, k_loops: int) -> float:
        h_f = max(1, res // loop_stride)
        hw = h_f * h_f
        stem_flops = 2.0 * (res // stem_stride) ** 2 * (3 * conv_channels * (stem_kernel ** 2))
        block_flops = 2.0 * hw * (conv_channels * (conv_kernel ** 2) + 8.0 * (conv_channels ** 2))
        return (stem_flops + k_loops * conv_blocks_per_loop * block_flops) / 1e9

    def _vit_loop_gflops(res: int, k_loops: int) -> float:
        n_tok = max(1, (res // patch_size) ** 2)
        patch_flops = 2.0 * n_tok * (3 * (patch_size ** 2) * vit_dim)
        # Linear projections + QK^T & Attn*V quadratic global attention per block
        block_flops = 2.0 * n_tok * (12.0 * (vit_dim ** 2)) + 4.0 * (n_tok ** 2) * vit_dim
        return (patch_flops + k_loops * conv_blocks_per_loop * block_flops) / 1e9

    convnext_k_curve: list[dict[str, Any]] = []
    full_rf_k: int | None = None
    for k in k_values:
        # Each depthwise conv block adds (conv_kernel - 1) * loop_stride to 2D RF
        rf_k = rf_pre + k * conv_blocks_per_loop * (conv_kernel - 1) * loop_stride
        rf_coverage_ratio = min(1.0, rf_k / float(image_size))
        if full_rf_k is None and rf_k >= image_size:
            full_rf_k = k
        cnxt_gf = _convnext_loop_gflops(image_size, k)
        vit_gf = _vit_loop_gflops(image_size, k)
        convnext_k_curve.append({
            "loop_k": k,
            "convnext_receptive_field_px": rf_k,
            "rf_image_coverage_ratio": round(rf_coverage_ratio, 6),
            "reaches_full_image_rf": rf_k >= image_size,
            "convnext_gflops_per_image": round(cnxt_gf, 6),
            "vit_gflops_per_image": round(vit_gf, 6),
            "convnext_to_vit_flops_ratio": round(cnxt_gf / max(vit_gf, 1e-12), 6),
        })

    # Exact local-vs-global attention crossover resolution (where per-block ViT FLOPs overtake ConvNeXt FLOPs)
    # Per block at resolution R:
    #   ConvNeXt: 2 * (R / loop_stride)^2 * (C*k^2 + 8*C^2) = A_c * R^2
    #   ViT:      2 * (R / P)^2 * 12*D^2 + 4 * (R / P)^4 * D = A_v * R^2 + B_v * R^4
    # Crossover R* solves B_v * R^2 = A_c - A_v -> R* = sqrt(max(0, A_c - A_v) / B_v)
    a_c = 2.0 * (conv_channels * (conv_kernel ** 2) + 8.0 * (conv_channels ** 2)) / float(loop_stride ** 2)
    a_v = 2.0 * (12.0 * (vit_dim ** 2)) / float(patch_size ** 2)
    b_v = 4.0 * vit_dim / float(patch_size ** 4)
    if a_c > a_v:
        crossover_res_px = math.sqrt((a_c - a_v) / b_v)
        crossover_tokens = (crossover_res_px / float(patch_size)) ** 2
    else:
        crossover_res_px = 0.0
        crossover_tokens = 0.0

    raw_res_sweep = params.get("resolution_sweep", [224, 384, 512, 1024, 1536])
    if not isinstance(raw_res_sweep, list) or len(raw_res_sweep) == 0 or len(raw_res_sweep) > 16:
        raise ValueError("Parameter 'resolution_sweep' must be a list of 1..16 resolutions")
    res_sweep_out: list[dict[str, Any]] = []
    ref_k = min(4, max(k_values))
    for idx, res in enumerate(raw_res_sweep):
        if isinstance(res, bool) or type(res) is not int or res < max(loop_stride, patch_size) or res > 4096:
            raise ValueError(f"resolution_sweep[{idx}] must be an integer in [{max(loop_stride, patch_size)}, 4096]")
        c_gf = _convnext_loop_gflops(res, ref_k)
        v_gf = _vit_loop_gflops(res, ref_k)
        res_sweep_out.append({
            "resolution_px": res,
            "vit_tokens": (res // patch_size) ** 2,
            "convnext_feature_hw": (res // loop_stride) ** 2,
            "convnext_gflops": round(c_gf, 6),
            "vit_gflops": round(v_gf, 6),
            "winner": "looped_convnext" if c_gf <= v_gf else "looped_vit",
            "convnext_speedup_over_vit": round(v_gf / max(c_gf, 1e-12), 4),
        })

    return {
        "loop_transformer": {
            "architecture": {
                "l_pre": l_pre,
                "l_loop": l_loop,
                "l_post": l_post,
                "physical_layers": physical_layers,
                "d_model": d_model,
                "d_ff": d_ff,
                "n_heads": n_heads,
                "n_kv_heads": n_kv_heads,
                "head_dim": head_dim,
                "unique_params_b": round(unique_params / 1e9, 6),
                "share_kv_across_loops": share_kv,
            },
            "diminishing_returns_verified": strictly_diminishing,
            "recommended_loop_k": best_efficiency_k,
            "loop_sweep": loop_sweep,
        },
        "looped_convnext_vs_vit": {
            "reference_paper": "arXiv:2612.37755",
            "image_size": image_size,
            "patch_size": patch_size,
            "conv_kernel_size": conv_kernel,
            "conv_blocks_per_loop": conv_blocks_per_loop,
            "loop_feature_stride": loop_stride,
            "pre_loop_rf_px": rf_pre,
            "matched_params": {
                "convnext_channels": conv_channels,
                "convnext_block_params": convnext_block_params,
                "vit_hidden_dim": vit_dim,
                "vit_block_params": vit_block_params,
                "param_match_ratio": round(convnext_block_params / float(vit_block_params), 6),
            },
            "min_k_for_full_image_rf": full_rf_k,
            "local_vs_global_crossover_resolution_px": round(crossover_res_px, 3),
            "local_vs_global_crossover_tokens": round(crossover_tokens, 2),
            "k_sweep": convnext_k_curve,
            "resolution_crossover_sweep_at_k": ref_k,
            "resolution_sweep": res_sweep_out,
        },
    }


def _optimize_cpu_numa_thread_roofline(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "sockets",
        "physical_cores_per_socket",
        "smt_threads_per_core",
        "numa_nodes",
        "ddr_bandwidth_gbps_per_node",
        "simd_isa",
        "core_clock_ghz",
        "fma_units_per_core",
        "model_params_billions",
        "quant_bits_per_weight",
        "model_gb",
        "context_len",
        "batch_size",
        "prefill_tokens",
        "numa_policy",
        "cross_socket_interconnect_gbps",
    }
    _check_allowed_keys(params, allowed, "optimize_cpu_numa_thread_roofline")

    sockets = _get_int(params, "sockets", 2, min_val=1, max_val=8)
    cores_per_socket = _get_int(params, "physical_cores_per_socket", 32, min_val=1, max_val=256)
    smt = _get_int(params, "smt_threads_per_core", 2, min_val=1, max_val=4)
    numa_nodes = _get_int(params, "numa_nodes", sockets, min_val=1, max_val=16)
    ddr_bw_per_node = _get_float(params, "ddr_bandwidth_gbps_per_node", 204.8, strictly_positive=True, max_val=4000.0)
    simd_isa = _get_str(params, "simd_isa", "avx512", allowed=set(_SIMD_SPECS))
    clock_ghz = _get_float(params, "core_clock_ghz", 3.2, min_val=0.5, max_val=7.0)
    fma_units = _get_int(params, "fma_units_per_core", 2, min_val=1, max_val=4)
    model_params_b = _get_float(params, "model_params_billions", 32.0, strictly_positive=True, max_val=2000.0)
    quant_bpw = _get_float(params, "quant_bits_per_weight", 4.5, min_val=1.0, max_val=32.0)
    derived_model_gb = model_params_b * quant_bpw / 8.0
    model_gb = _get_float(params, "model_gb", derived_model_gb, strictly_positive=True, max_val=4096.0)
    context_len = _get_int(params, "context_len", 4096, min_val=16, max_val=1_048_576)
    batch_size = _get_int(params, "batch_size", 1, min_val=1, max_val=256)
    prefill_tokens = _get_int(params, "prefill_tokens", 512, min_val=1, max_val=131_072)
    numa_policy = _get_str(
        params,
        "numa_policy",
        "local_interleave",
        allowed={"local_interleave", "single_node_pin", "unpinned_remote_spill"},
    )
    interconnect_gbps = _get_float(
        params, "cross_socket_interconnect_gbps", 64.0, strictly_positive=True, max_val=2000.0
    )

    total_phys_cores = sockets * cores_per_socket
    total_logical_threads = total_phys_cores * smt
    cores_per_node = max(1.0, total_phys_cores / float(numa_nodes))

    isa = _SIMD_SPECS[simd_isa]
    # Per-physical-core effective GFLOP/s for quantized GEMV/GEMM inference
    quant_boost = isa["quant_accel"] if quant_bpw <= 8.5 else 1.0
    core_peak_gflops = 2.0 * fma_units * isa["fp32_lanes"] * clock_ghz * quant_boost * isa["l1_efficiency"]

    # KV-cache traffic per decode token (approximate GQA footprint scaled to model size)
    kv_read_gb_per_token = 0.00018 * (model_params_b / 32.0) * (context_len / 4096.0) * batch_size
    decode_bytes_gb = model_gb + kv_read_gb_per_token
    # 2 * params_B GFLOPs per token for dense matrix-vector / matrix-matrix multiplies
    decode_gflops_per_step = 2.0 * model_params_b * batch_size
    prefill_gflops_total = 2.0 * model_params_b * batch_size * prefill_tokens
    prefill_bytes_gb = model_gb + kv_read_gb_per_token * min(prefill_tokens, 64)

    def _eval_point(n_threads: int, policy: str) -> dict[str, Any]:
        # Active physical cores and SMT oversubscription factor
        active_phys = min(n_threads, total_phys_cores)
        smt_excess = max(0, n_threads - total_phys_cores)
        smt_ratio = smt_excess / float(total_phys_cores)

        # Active NUMA nodes spanned
        if policy == "single_node_pin":
            active_nodes = 1
            eff_phys = min(active_phys, int(math.ceil(cores_per_node)))
        else:
            active_nodes = min(numa_nodes, max(1, int(math.ceil(active_phys / cores_per_node))))
            eff_phys = active_phys

        threads_per_active_node = n_threads / float(active_nodes)
        phys_per_active_node = eff_phys / float(active_nodes)

        # Memory channel saturation curve per NUMA node (realistic ~84% peak STREAM ceiling)
        sat_tau = max(2.0, 0.28 * cores_per_node)
        node_bw_util = 0.84 * (1.0 - math.exp(-phys_per_active_node / sat_tau))
        raw_local_bw = active_nodes * ddr_bw_per_node * node_bw_util

        # NUMA cross-socket penalty
        if active_nodes == 1:
            numa_bw_factor = 1.0
            numa_sync_overhead = 0.0
        elif policy == "local_interleave":
            # Weight-sharded / interleaved with socket-local pinning: high aggregate BW, small all-reduce barrier
            numa_bw_factor = 0.94
            numa_sync_overhead = 0.015 * (active_nodes - 1)
        else:
            # unpinned_remote_spill: ~(1 - 1/active_nodes) traffic crosses UPI/xGMI interconnect
            remote_frac = 1.0 - (1.0 / float(active_nodes))
            local_frac = 1.0 - remote_frac
            remote_cap = min(raw_local_bw * remote_frac, interconnect_gbps * (active_nodes - 1))
            effective_mix_bw = raw_local_bw * local_frac + remote_cap
            # Remote latency stalls further degrade prefetcher throughput
            numa_bw_factor = (effective_mix_bw / max(raw_local_bw, 1e-9)) * 0.78
            numa_sync_overhead = 0.06 * (active_nodes - 1)

        # SMT contention cliff:
        # Beyond physical cores, sibling threads thrash L1/L2 caches, compete for FMA ports,
        # and inflate barrier/spin-wait latency.
        if smt_excess > 0:
            smt_bw_cliff = 1.0 / (1.0 + 0.42 * smt_ratio + 0.35 * (smt_ratio ** 2))
            smt_compute_cliff = 1.0 / (1.0 + 0.38 * smt_ratio + 0.28 * (smt_ratio ** 2))
        else:
            smt_bw_cliff = 1.0
            smt_compute_cliff = 1.0

        # Barrier synchronization overhead across thread count
        barrier_penalty = 1.0 / (1.0 + 0.0022 * max(0, n_threads - 1) + numa_sync_overhead)

        eff_bw_gbps = raw_local_bw * numa_bw_factor * smt_bw_cliff * barrier_penalty
        # All-core turbo droop (~8% from 1 core to full socket)
        turbo_factor = 1.0 - 0.08 * (eff_phys / float(total_phys_cores))
        eff_compute_gflops = eff_phys * core_peak_gflops * turbo_factor * smt_compute_cliff * barrier_penalty

        # Roofline time = max(memory time, compute time) + small dispatch floor
        decode_mem_s = decode_bytes_gb / max(eff_bw_gbps, 1e-9)
        decode_comp_s = decode_gflops_per_step / max(eff_compute_gflops, 1e-9)
        decode_step_s = max(decode_mem_s, decode_comp_s) + 0.00025
        decode_tps = batch_size / decode_step_s

        prefill_mem_s = prefill_bytes_gb / max(eff_bw_gbps, 1e-9)
        prefill_comp_s = prefill_gflops_total / max(eff_compute_gflops, 1e-9)
        prefill_total_s = max(prefill_mem_s, prefill_comp_s) + 0.001
        prefill_tps = (batch_size * prefill_tokens) / prefill_total_s

        ridge_point = eff_compute_gflops / max(eff_bw_gbps, 1e-9)
        decode_ai = decode_gflops_per_step / max(decode_bytes_gb, 1e-9)
        prefill_ai = prefill_gflops_total / max(prefill_bytes_gb, 1e-9)

        return {
            "threads": n_threads,
            "active_physical_cores": eff_phys,
            "smt_oversubscribed": smt_excess > 0,
            "active_numa_nodes": active_nodes,
            "effective_bandwidth_gbps": round(eff_bw_gbps, 3),
            "effective_compute_gflops": round(eff_compute_gflops, 3),
            "ridge_point_flops_per_byte": round(ridge_point, 4),
            "decode_arithmetic_intensity": round(decode_ai, 4),
            "prefill_arithmetic_intensity": round(prefill_ai, 4),
            "decode_regime": "memory_bound" if decode_ai < ridge_point else "compute_bound",
            "prefill_regime": "memory_bound" if prefill_ai < ridge_point else "compute_bound",
            "decode_tok_per_s": round(decode_tps, 4),
            "prefill_tok_per_s": round(prefill_tps, 4),
            "threads_per_active_node": round(threads_per_active_node, 3),
        }

    # Build deterministic thread sweep grid including physical-core boundary & SMT oversubscription
    candidates: set[int] = {1, total_phys_cores, total_logical_threads}
    if cores_per_socket > 1:
        candidates.add(cores_per_socket)
    for frac in (0.25, 0.5, 0.75, 0.875, 1.0):
        candidates.add(max(1, int(round(total_phys_cores * frac))))
    if smt > 1:
        candidates.add(min(total_logical_threads, int(round(total_phys_cores * 1.25))))
        candidates.add(min(total_logical_threads, int(round(total_phys_cores * 1.5))))
    p2 = 2
    while p2 < total_logical_threads:
        candidates.add(p2)
        p2 *= 2
    thread_grid = sorted(t for t in candidates if 1 <= t <= total_logical_threads)

    sweep = [_eval_point(t, numa_policy) for t in thread_grid]

    best_decode = max(sweep, key=lambda r: (r["decode_tok_per_s"], -r["threads"]))
    best_prefill = max(sweep, key=lambda r: (r["prefill_tok_per_s"], -r["threads"]))
    smt_full_point = next(r for r in sweep if r["threads"] == total_logical_threads)

    smt_decode_penalty_pct = (
        100.0 * (best_decode["decode_tok_per_s"] - smt_full_point["decode_tok_per_s"]) / best_decode["decode_tok_per_s"]
        if best_decode["decode_tok_per_s"] > 0.0
        else 0.0
    )
    smt_prefill_penalty_pct = (
        100.0 * (best_prefill["prefill_tok_per_s"] - smt_full_point["prefill_tok_per_s"]) / best_prefill["prefill_tok_per_s"]
        if best_prefill["prefill_tok_per_s"] > 0.0
        else 0.0
    )

    # Compare NUMA-aware vs unpinned cross-socket remote spill at recommended decode thread count
    rec_t = best_decode["threads"]
    numa_local_pt = _eval_point(rec_t, "local_interleave")
    numa_unpinned_pt = _eval_point(rec_t, "unpinned_remote_spill")
    numa_cross_socket_penalty_pct = (
        100.0 * (numa_local_pt["decode_tok_per_s"] - numa_unpinned_pt["decode_tok_per_s"]) / numa_local_pt["decode_tok_per_s"]
        if numa_local_pt["decode_tok_per_s"] > 0.0
        else 0.0
    )

    return {
        "hardware_profile": {
            "sockets": sockets,
            "physical_cores_per_socket": cores_per_socket,
            "total_physical_cores": total_phys_cores,
            "smt_threads_per_core": smt,
            "total_logical_threads": total_logical_threads,
            "numa_nodes": numa_nodes,
            "aggregate_theoretical_ddr_gbps": round(numa_nodes * ddr_bw_per_node, 3),
            "simd_isa": simd_isa,
            "core_clock_ghz": clock_ghz,
            "model_params_billions": model_params_b,
            "quant_bits_per_weight": quant_bpw,
            "model_footprint_gb": round(model_gb, 4),
            "numa_policy": numa_policy,
        },
        "recommendation": {
            "threads": best_decode["threads"],
            "threads_batch": best_prefill["threads"],
            "pin_to_physical_cores_only": best_decode["threads"] <= total_phys_cores and best_prefill["threads"] <= total_phys_cores,
            "recommended_numa_flag": "distribute" if numa_nodes > 1 else "none",
            "cli_flags": (
                f"--threads {best_decode['threads']} --threads-batch {best_prefill['threads']}"
                + (" --numa distribute" if numa_nodes > 1 else "")
            ),
        },
        "roofline_summary": {
            "optimal_decode_tok_per_s": best_decode["decode_tok_per_s"],
            "optimal_prefill_tok_per_s": best_prefill["prefill_tok_per_s"],
            "smt_all_logical_decode_tok_per_s": smt_full_point["decode_tok_per_s"],
            "smt_oversubscription_decode_penalty_pct": round(smt_decode_penalty_pct, 4),
            "smt_oversubscription_prefill_penalty_pct": round(smt_prefill_penalty_pct, 4),
            "numa_cross_socket_penalty_pct": round(numa_cross_socket_penalty_pct, 4),
            "ridge_point_flops_per_byte": best_decode["ridge_point_flops_per_byte"],
            "decode_arithmetic_intensity": best_decode["decode_arithmetic_intensity"],
            "prefill_arithmetic_intensity": best_prefill["prefill_arithmetic_intensity"],
            "decode_regime": best_decode["decode_regime"],
            "prefill_regime": best_prefill["prefill_regime"],
        },
        "thread_sweep": sweep,
    }


def _default_tool_trace_turns() -> list[dict[str, Any]]:
    repeated_test_log = "\n".join(
        f"[2026-12-24T14:{i:02d}:00Z] PASS tests/unit/test_module_{i:02d}.py::test_invariant_bundle "
        f"(elapsed=12.{i:02d}ms, assertions=18, memory_mb=42.5)"
        for i in range(48)
    )
    repeated_file_dump = "\n".join(
        f"{line_no:04d} | def compute_kernel_stage_{line_no:02d}(x: np.ndarray, scale: float) -> np.ndarray: "
        f"return np.clip(x * scale, -1e6, 1e6)"
        for line_no in range(1, 55)
    )
    verbose_grep = "\n".join(
        f"src/engines/module_{k:02d}.py:{100 + k}: matched symbol_ref_table_entry_{k:02d} = "
        f"{{'version': 109, 'verified': True, 'checksum': '{k:08x}'}}"
        for k in range(52)
    )
    return [
        {
            "turn_id": "turn_001",
            "role": "user",
            "timestamp_ms": 1766580001000,
            "content": "Audit the kernel pipeline and check all unit tests before patching.",
            "metadata": {"phase": "discovery"},
        },
        {
            "turn_id": "turn_002",
            "role": "tool",
            "tool_name": "read_source",
            "tool_call_id": "call_001",
            "status": "ok",
            "timestamp_ms": 1766580002000,
            "content": repeated_file_dump,
            "metadata": {"file_ref": "src/engines/kernel.py", "lines": 54},
        },
        {
            "turn_id": "turn_003",
            "role": "tool",
            "tool_name": "run_tests",
            "tool_call_id": "call_002",
            "status": "ok",
            "timestamp_ms": 1766580005000,
            "content": repeated_test_log,
            "metadata": {"suite": "unit", "passed": 48},
        },
        {
            "turn_id": "turn_004",
            "role": "tool",
            "tool_name": "grep_symbols",
            "tool_call_id": "call_003",
            "status": "ok",
            "timestamp_ms": 1766580008000,
            "content": verbose_grep,
            "metadata": {"matches": 52},
        },
        {
            "turn_id": "turn_005",
            "role": "tool",
            "tool_name": "read_source",
            "tool_call_id": "call_004",
            "status": "ok",
            "timestamp_ms": 1766580012000,
            "content": repeated_file_dump,
            "metadata": {"file_ref": "src/engines/kernel.py", "re_read": True},
        },
        {
            "turn_id": "turn_006",
            "role": "tool",
            "tool_name": "run_tests",
            "tool_call_id": "call_005",
            "status": "ok",
            "timestamp_ms": 1766580016000,
            "content": repeated_test_log,
            "metadata": {"suite": "unit", "re_run": True},
        },
        {
            "turn_id": "turn_007",
            "role": "tool",
            "tool_name": "grep_symbols",
            "tool_call_id": "call_006",
            "status": "ok",
            "timestamp_ms": 1766580020000,
            "content": verbose_grep,
            "metadata": {"matches": 52, "re_scan": True},
        },
        {
            "turn_id": "turn_008",
            "role": "tool",
            "tool_name": "read_source",
            "tool_call_id": "call_007",
            "status": "ok",
            "timestamp_ms": 1766580025000,
            "content": repeated_file_dump,
            "metadata": {"file_ref": "src/engines/kernel.py", "verify": True},
        },
        {
            "turn_id": "turn_009",
            "role": "assistant",
            "timestamp_ms": 1766580030000,
            "content": "Applied bounded clip guards and verified zero regressions.",
            "metadata": {"step": "patch"},
        },
        {
            "turn_id": "turn_010",
            "role": "tool",
            "tool_name": "run_tests",
            "tool_call_id": "call_008",
            "status": "ok",
            "timestamp_ms": 1766580034000,
            "content": repeated_test_log,
            "metadata": {"suite": "unit", "final": True},
        },
    ]


def _compact_tool_trace_storage(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "turns",
        "retain_recent_turns",
        "max_inline_bytes_stale",
        "preview_head_chars",
        "preview_tail_chars",
        "deduplicate_blobs",
        "preserve_error_outputs",
    }
    _check_allowed_keys(params, allowed, "compact_tool_trace_storage")

    retain_recent = _get_int(params, "retain_recent_turns", 2, min_val=1, max_val=128)
    max_inline_stale = _get_int(params, "max_inline_bytes_stale", 240, min_val=32, max_val=65536)
    head_chars = _get_int(params, "preview_head_chars", 96, min_val=16, max_val=2048)
    tail_chars = _get_int(params, "preview_tail_chars", 48, min_val=0, max_val=2048)
    deduplicate = _get_bool(params, "deduplicate_blobs", True)
    preserve_errors = _get_bool(params, "preserve_error_outputs", True)

    raw_turns = params.get("turns", _default_tool_trace_turns())
    if not isinstance(raw_turns, list) or len(raw_turns) == 0:
        raise ValueError("Parameter 'turns' must be a non-empty list")
    if len(raw_turns) > 512:
        raise ValueError("Parameter 'turns' exceeds maximum 512 trace turns")

    allowed_turn_keys = {"turn_id", "role", "tool_name", "tool_call_id", "status", "timestamp_ms", "content", "metadata"}
    normalized_turns: list[dict[str, Any]] = []
    for idx, rt in enumerate(raw_turns):
        if not isinstance(rt, dict):
            raise ValueError(f"turns[{idx}] must be an object")
        _check_allowed_keys(rt, allowed_turn_keys, f"turns[{idx}]")
        raw_tid = rt.get("turn_id", f"turn_{idx + 1:03d}")
        if type(raw_tid) is int and not isinstance(raw_tid, bool) and raw_tid >= 0:
            turn_id = f"turn_{raw_tid:03d}"
        else:
            turn_id = _validate_safe_slug(raw_tid, f"turns[{idx}].turn_id")
        role = _get_str(rt, "role", "tool", allowed=_VALID_ROLES)
        tool_name = _validate_safe_slug(rt["tool_name"], f"turns[{idx}].tool_name") if "tool_name" in rt and rt["tool_name"] is not None else None
        tool_call_id = _validate_safe_slug(rt["tool_call_id"], f"turns[{idx}].tool_call_id") if "tool_call_id" in rt and rt["tool_call_id"] is not None else None
        status = _get_str(rt, "status", "ok", allowed=_VALID_TRACE_STATUS)
        timestamp_ms = _get_int(rt, "timestamp_ms", 1766580000000 + idx * 1000, min_val=0, max_val=9_999_999_999_999)
        if "content" not in rt:
            raise ValueError(f"turns[{idx}] missing required 'content'")
        content_val = rt["content"]
        if isinstance(content_val, str):
            content_text = content_val
        elif isinstance(content_val, (dict, list)):
            content_text = _canonical(content_val)
        else:
            raise ValueError(f"turns[{idx}].content must be a string, object, or array")
        metadata = rt.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError(f"turns[{idx}].metadata must be an object")
        if "file_ref" in metadata and metadata["file_ref"] is not None:
            _validate_safe_rel_path(metadata["file_ref"], f"turns[{idx}].metadata.file_ref")

        normalized_turns.append({
            "turn_id": turn_id,
            "role": role,
            "tool_name": tool_name,
            "tool_call_id": tool_call_id,
            "status": status,
            "timestamp_ms": timestamp_ms,
            "content": content_text,
            "metadata": metadata,
        })

    bytes_before = len(_canonical(normalized_turns).encode("utf-8"))
    input_trace_sha256 = _digest(normalized_turns)

    cutoff_idx = max(0, len(normalized_turns) - retain_recent)
    blob_manifest: dict[str, dict[str, Any]] = {}
    retained_blobs: dict[str, str] = {}
    compacted_turns: list[dict[str, Any]] = []

    duplicate_blobs_eliminated = 0
    stale_turns_compacted = 0
    recent_turns_preserved = 0
    expected_digests: list[str] = []

    for idx, turn in enumerate(normalized_turns):
        payload_bytes = turn["content"].encode("utf-8")
        orig_len = len(payload_bytes)
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        expected_digests.append(payload_sha)
        is_recent = idx >= cutoff_idx
        keep_full_error = preserve_errors and turn["status"] == "error" and orig_len <= max_inline_stale * 4

        already_seen = payload_sha in blob_manifest
        if already_seen:
            blob_manifest[payload_sha]["ref_count"] += 1
        else:
            blob_manifest[payload_sha] = {
                "sha256": payload_sha,
                "original_bytes": orig_len,
                "line_count": turn["content"].count("\n") + 1,
                "first_turn_id": turn["turn_id"],
                "ref_count": 1,
            }

        entry: dict[str, Any] = {
            "turn_id": turn["turn_id"],
            "role": turn["role"],
            "tool_name": turn["tool_name"],
            "tool_call_id": turn["tool_call_id"],
            "status": turn["status"],
            "timestamp_ms": turn["timestamp_ms"],
            "metadata": turn["metadata"],
            "audit_sha256": payload_sha,
            "original_bytes": orig_len,
        }

        if is_recent or keep_full_error:
            recent_turns_preserved += 1
            if deduplicate and already_seen and orig_len > max_inline_stale:
                duplicate_blobs_eliminated += 1
                entry["storage_mode"] = "blob_ref"
                entry["blob_ref"] = payload_sha
                if payload_sha not in retained_blobs and is_recent:
                    retained_blobs[payload_sha] = turn["content"]
            else:
                entry["storage_mode"] = "inline_full"
                entry["content"] = turn["content"]
        else:
            if deduplicate and already_seen and orig_len > 96:
                duplicate_blobs_eliminated += 1
                stale_turns_compacted += 1
                entry["storage_mode"] = "stale_dedup_pointer"
                entry["blob_ref"] = payload_sha
            elif orig_len > max_inline_stale:
                stale_turns_compacted += 1
                txt = turn["content"]
                h_part = txt[:head_chars]
                t_part = txt[-tail_chars:] if tail_chars > 0 and len(txt) > head_chars + tail_chars else ""
                omitted = max(0, orig_len - len(h_part.encode("utf-8")) - len(t_part.encode("utf-8")))
                preview = (
                    f"{h_part} ...[compacted {omitted}B sha256:{payload_sha[:12]}]... {t_part}"
                    if t_part
                    else f"{h_part} ...[compacted {omitted}B sha256:{payload_sha[:12]}]"
                )
                entry["storage_mode"] = "stale_compacted_preview"
                entry["preview"] = preview
                entry["blob_ref"] = payload_sha
            else:
                entry["storage_mode"] = "inline_small"
                entry["content"] = turn["content"]

        compacted_turns.append(entry)

    compacted_storage_obj = {
        "compacted_turns": compacted_turns,
        "blob_manifest": [blob_manifest[k] for k in sorted(blob_manifest)],
        "retained_blobs": {k: retained_blobs[k] for k in sorted(retained_blobs)},
    }
    bytes_after = len(_canonical(compacted_storage_obj).encode("utf-8"))
    compacted_trace_sha256 = _digest(compacted_storage_obj)

    # Programmatic zero-metadata-loss & audit-pointer integrity verification
    metadata_fields = ("turn_id", "role", "tool_name", "tool_call_id", "status", "timestamp_ms", "metadata")
    zero_metadata_loss = len(compacted_turns) == len(normalized_turns) and all(
        all(compacted_turns[i][f] == normalized_turns[i][f] for f in metadata_fields)
        for i in range(len(normalized_turns))
    )
    all_audit_pointers_valid = all(
        compacted_turns[i]["audit_sha256"] == expected_digests[i]
        and compacted_turns[i]["audit_sha256"] in blob_manifest
        for i in range(len(normalized_turns))
    )

    bytes_saved = max(0, bytes_before - bytes_after)
    compression_ratio = bytes_saved / float(bytes_before) if bytes_before > 0 else 0.0
    space_factor = bytes_before / float(max(bytes_after, 1))

    return {
        "bytes_before": bytes_before,
        "bytes_after": bytes_after,
        "bytes_saved": bytes_saved,
        "compression_ratio": round(compression_ratio, 6),
        "compression_savings_pct": round(100.0 * compression_ratio, 4),
        "space_factor": round(space_factor, 4),
        "total_turns": len(normalized_turns),
        "recent_turns_preserved": recent_turns_preserved,
        "stale_turns_compacted": stale_turns_compacted,
        "duplicate_blobs_eliminated": duplicate_blobs_eliminated,
        "unique_blobs_tracked": len(blob_manifest),
        "zero_metadata_loss_verified": zero_metadata_loss,
        "all_audit_pointers_valid": all_audit_pointers_valid,
        "input_trace_sha256": input_trace_sha256,
        "compacted_trace_sha256": compacted_trace_sha256,
        "sqlite_compaction_plan": {
            "tables": ["trace_turns(turn_id PRIMARY KEY, role, tool_name, audit_sha256, storage_mode, metadata_json)", "tool_blobs(sha256 PRIMARY KEY, original_bytes, ref_count, preview_text)"],
            "recommended_pragmas": ["PRAGMA journal_mode=WAL;", "PRAGMA auto_vacuum=INCREMENTAL;", "PRAGMA incremental_vacuum;"],
            "estimated_wal_reclaim_bytes": bytes_saved,
        },
        "blob_manifest": compacted_storage_obj["blob_manifest"],
        "compacted_turns": compacted_turns,
    }


def run_self_cert() -> dict[str, Any]:
    # 1. Prefix cache canonicalization + invariance under volatile tail mutation + Pareto arbitrage
    r_prefix_1 = _plan_prefix_cache_and_provider_routing({"session_turns": 12})
    mutated_msgs = _default_prefix_messages()
    mutated_msgs[0]["content"] = "Current timestamp: 2026-12-25T09:15:44Z | request_id=11111111-2222-4333-8444-555555555555"
    mutated_msgs[3]["content"] = "turn_counter=8 | per_turn_trace=retry_budget_remaining:2"
    r_prefix_2 = _plan_prefix_cache_and_provider_routing({"messages": mutated_msgs, "session_turns": 12})

    # 2. Loop Transformer + Looped ConvNeXt vs Looped ViT
    r_loop = _analyze_loop_compute_and_convnext({
        "l_pre": 4,
        "l_loop": 12,
        "l_post": 4,
        "k_values": [1, 2, 3, 4, 5, 6, 7, 8],
        "image_size": 224,
        "conv_kernel_size": 7,
        "conv_blocks_per_loop": 2,
    })

    # 3. CPU NUMA thread roofline
    r_cpu = _optimize_cpu_numa_thread_roofline({
        "sockets": 2,
        "physical_cores_per_socket": 32,
        "smt_threads_per_core": 2,
        "numa_nodes": 2,
        "ddr_bandwidth_gbps_per_node": 204.8,
        "simd_isa": "avx512",
        "model_params_billions": 32.0,
        "quant_bits_per_weight": 4.5,
        "batch_size": 1,
        "prefill_tokens": 512,
    })

    # 4. Tool trace compactor
    r_trace = _compact_tool_trace_storage({"retain_recent_turns": 2})

    # 5. Fail-closed adversarial probes via dispatch()
    adversarial_probes = [
        dispatch({"action": "optimize_cpu_numa_thread_roofline", "params": {"core_clock_ghz": float("nan")}}),
        dispatch({"action": "optimize_cpu_numa_thread_roofline", "params": {"ddr_bandwidth_gbps_per_node": float("inf")}}),
        dispatch({"action": "optimize_cpu_numa_thread_roofline", "params": {"sockets": True}}),
        dispatch({"action": "plan_prefix_cache_and_provider_routing", "params": {"session_turns": 1_000_000}}),
        dispatch({"action": "compact_tool_trace_storage", "params": {"turns": [{"turn_id": "../../etc/passwd", "role": "tool", "content": "x"}]}}),
        dispatch({"action": "unknown_nonexistent_action", "params": {}}),
    ]
    fail_closed_ok = all(resp.get("ok") is False for resp in adversarial_probes)

    loop_rows = r_loop["loop_transformer"]["loop_sweep"]
    cnxt_k = r_loop["looped_convnext_vs_vit"]["k_sweep"]
    res_224 = next(row for row in r_loop["looped_convnext_vs_vit"]["resolution_sweep"] if row["resolution_px"] == 224)
    res_1536 = next(row for row in r_loop["looped_convnext_vs_vit"]["resolution_sweep"] if row["resolution_px"] == 1536)

    checks = {
        "prefix_cache_canonical_invariance_and_pareto_arbitrage": (
            r_prefix_1["prefix_canonicalization"]["reordered"] is True
            and r_prefix_1["prefix_canonicalization"]["cache_buster_hazard_count"] >= 2
            and r_prefix_1["prefix_canonicalization"]["canonical_static_prefix_sha256"]
            == r_prefix_2["prefix_canonicalization"]["canonical_static_prefix_sha256"]
            and r_prefix_1["multi_turn_cache_economics"]["canonical_cache_hit_ratio"] > 0.80
            and r_prefix_1["provider_pareto_routing"]["max_input_cache_savings_pct"] >= 70.0
            and r_prefix_1["provider_pareto_routing"]["sla_price_spread_arbitrage_ratio"] >= 10.0
            and r_prefix_1["provider_pareto_routing"]["sla_feasible"] is True
        ),
        "loop_transformer_depth_and_diminishing_returns": (
            len(loop_rows) == 8
            and loop_rows[0]["effective_depth"] == 20
            and loop_rows[-1]["effective_depth"] == 104
            and loop_rows[-1]["active_to_unique_param_ratio"] > 4.0
            and r_loop["loop_transformer"]["diminishing_returns_verified"] is True
        ),
        "convnext_receptive_field_and_vit_crossover": (
            cnxt_k[0]["convnext_receptive_field_px"] == 104
            and cnxt_k[2]["convnext_receptive_field_px"] == 296
            and r_loop["looped_convnext_vs_vit"]["min_k_for_full_image_rf"] == 3
            and 224.0 < r_loop["looped_convnext_vs_vit"]["local_vs_global_crossover_resolution_px"] < 1536.0
            and res_224["winner"] == "looped_vit"
            and res_1536["winner"] == "looped_convnext"
        ),
        "cpu_numa_roofline_pins_physical_cores_and_flags_cliffs": (
            r_cpu["recommendation"]["pin_to_physical_cores_only"] is True
            and r_cpu["recommendation"]["threads"] <= 64
            and r_cpu["roofline_summary"]["smt_oversubscription_decode_penalty_pct"] > 10.0
            and r_cpu["roofline_summary"]["numa_cross_socket_penalty_pct"] > 15.0
            and r_cpu["roofline_summary"]["decode_regime"] == "memory_bound"
            and r_cpu["roofline_summary"]["prefill_regime"] == "compute_bound"
        ),
        "tool_trace_compaction_over_70pct_and_zero_metadata_loss": (
            r_trace["compression_savings_pct"] >= 70.0
            and r_trace["duplicate_blobs_eliminated"] >= 3
            and r_trace["zero_metadata_loss_verified"] is True
            and r_trace["all_audit_pointers_valid"] is True
        ),
        "fail_closed_adversarial_guards": fail_closed_ok,
    }

    all_passed = all(checks.values())
    cert_body = {
        "passed": all_passed,
        "all_passed": all_passed,
        "checks": checks,
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "evidence": {
            "canonical_cache_hit_ratio": r_prefix_1["multi_turn_cache_economics"]["canonical_cache_hit_ratio"],
            "max_input_cache_savings_pct": r_prefix_1["provider_pareto_routing"]["max_input_cache_savings_pct"],
            "sla_price_spread_arbitrage_ratio": r_prefix_1["provider_pareto_routing"]["sla_price_spread_arbitrage_ratio"],
            "loop_k8_effective_depth": loop_rows[-1]["effective_depth"],
            "convnext_full_rf_k": r_loop["looped_convnext_vs_vit"]["min_k_for_full_image_rf"],
            "convnext_vit_crossover_px": r_loop["looped_convnext_vs_vit"]["local_vs_global_crossover_resolution_px"],
            "cpu_recommended_threads": r_cpu["recommendation"]["threads"],
            "cpu_smt_penalty_pct": r_cpu["roofline_summary"]["smt_oversubscription_decode_penalty_pct"],
            "cpu_numa_penalty_pct": r_cpu["roofline_summary"]["numa_cross_socket_penalty_pct"],
            "trace_compression_savings_pct": r_trace["compression_savings_pct"],
        },
    }
    cert_body["receipt_sha256"] = _digest(cert_body)
    return cert_body


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ENGINE_ID,
        "description": (
            "Prefix-stable prompt cache canonicalizer and multi-provider Pareto router, "
            "Loop Transformer & Looped ConvNeXt vs ViT compute/receptive-field analyzer, "
            "CPU NUMA thread roofline optimizer, and SHA-256 content-addressed tool-trace compactor."
        ),
        "parameters": {
            "type": "object",
            "required": ["action", "params"],
            "additionalProperties": False,
            "properties": {
                "action": {"type": "string", "enum": list(_ACTIONS)},
                "params": {
                    "type": "object",
                    "description": "Action-specific structured JSON parameters (empty object {} for self_cert).",
                },
            },
        },
    },
}


def _execute(action: str, params: dict[str, Any]) -> dict[str, Any]:
    if action not in _ACTIONS:
        raise ValueError(f"Unknown action {action!r}. Valid actions: {list(_ACTIONS)}")
    _validate_finite_json(params)
    if action == "self_cert":
        if params:
            raise ValueError("self_cert takes no parameters")
        return run_self_cert()
    if action == "plan_prefix_cache_and_provider_routing":
        return _plan_prefix_cache_and_provider_routing(params)
    if action == "analyze_loop_compute_and_convnext":
        return _analyze_loop_compute_and_convnext(params)
    if action == "optimize_cpu_numa_thread_roofline":
        return _optimize_cpu_numa_thread_roofline(params)
    return _compact_tool_trace_storage(params)


def dispatch(payload: Any = None, extra_payload: Any = None) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher supporting single payload dict or (action, params)."""
    try:
        if payload is not None:
            _validate_finite_json(payload)
        if extra_payload is not None:
            _validate_finite_json(extra_payload)

        if isinstance(payload, dict) and extra_payload is None:
            action = payload.get("action", "self_cert")
            if "params" in payload:
                if set(payload) - {"action", "params"}:
                    raise ValueError("Do not mix flat arguments with params")
                params = payload["params"]
            else:
                params = {k: v for k, v in payload.items() if k != "action"}
        else:
            action = "self_cert" if payload is None else payload
            params = {} if extra_payload is None else extra_payload

        if type(params) is not dict or type(action) is not str:
            raise ValueError("Expected an action string and JSON object")

        raw_result = _execute(action, params)
        result = _sanitize_json(raw_result)
        digest = _digest(result)
        out: dict[str, Any] = {
            "ok": bool(result.get("all_passed", True)),
            "action": action,
            "engine_id": ENGINE_ID,
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "hard_override_triggered": False,
            "owner_sovereign": True,
            "result": result,
            "result_sha256": digest,
        }
        json.dumps(out, allow_nan=False)
        return out
    except (ValueError, TypeError, OverflowError, RecursionError, ZeroDivisionError) as error:
        return {
            "ok": False,
            "error": str(error),
            "engine_id": ENGINE_ID,
            "base_weight_mutation": 0.0,
            "owner_sovereign": True,
        }


__all__ = [
    "ENGINE_ID",
    "REQUIRES_SCIPY",
    "OPENAI_TOOL_SCHEMA",
    "run_self_cert",
    "dispatch",
]
