"""ExoCore Wave-107 Pack 5: StrideKV + OmegaLoop + BeNice! + WhiteMatter + File Slicing + DSH Multi-Role Scheduler.

Clean-room pure Python 3.13+ stdlib + NumPy deterministic engine implementing:
  1. `schedule_stridekv_batch`: Shared-clock s-step CPU<->GPU KV working-set reuse planner
     and PCIe/HBM/compute roofline throughput model (arXiv:2612.35527).
  2. `simulate_omegaloop_benice`: Pure-NumPy simulation of OmegaLoop cross-loop identity
     residual streams & early-verifier speculative acceptance, BeNice! final-loop KV
     broadcast memory savings, and WhiteMatter (ICLR 2027) cross-depth KV pooling.
  3. `plan_file_slicing_budget`: Token-budgeted multimodal file slicing planner with
     interval clamping, overlap merging, budget enforcement, and deterministic manifests.
  4. `schedule_dsh_multirole`: DSH v0.4.0-alpha.1 multi-role model tier/reasoning scheduler,
     adaptive context-compression retry planner, and hook/watcher-safe Git worktree config.
  5. `self_cert`: Non-vacuous deterministic invariant verification across all 4 actions.

Copyright (c) 2026 Lazarus Lab AI. MIT License.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

import numpy as np

ENGINE_ID = "stridekv_omegaloop_harness"
_ACTIONS = (
    "schedule_stridekv_batch",
    "simulate_omegaloop_benice",
    "plan_file_slicing_budget",
    "schedule_dsh_multirole",
    "self_cert",
)
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

_DOC_UNIT_LABELS: dict[str, str] = {
    "pdf": "page",
    "code": "line",
    "markdown": "line",
    "log": "line",
    "audio": "second",
    "video": "second",
}

_DSH_ROLE_TABLE: dict[str, dict[str, Any]] = {
    "title": {
        "tier": "auxiliary_flash",
        "reasoning_effort": "none",
        "default_max_tokens": 64,
        "temperature": 0.0,
        "relative_cost_weight": 0.10,
    },
    "translate": {
        "tier": "auxiliary_flash",
        "reasoning_effort": "minimal",
        "default_max_tokens": 2048,
        "temperature": 0.1,
        "relative_cost_weight": 0.14,
    },
    "timeline": {
        "tier": "auxiliary_flash",
        "reasoning_effort": "low",
        "default_max_tokens": 1536,
        "temperature": 0.0,
        "relative_cost_weight": 0.15,
    },
    "summarize": {
        "tier": "auxiliary_flash",
        "reasoning_effort": "low",
        "default_max_tokens": 1024,
        "temperature": 0.1,
        "relative_cost_weight": 0.14,
    },
    "commit_message": {
        "tier": "auxiliary_flash",
        "reasoning_effort": "none",
        "default_max_tokens": 128,
        "temperature": 0.0,
        "relative_cost_weight": 0.10,
    },
    "primary_reasoning": {
        "tier": "primary",
        "reasoning_effort": "high",
        "default_max_tokens": 8192,
        "temperature": 0.0,
        "relative_cost_weight": 1.00,
    },
    "auto_review": {
        "tier": "primary",
        "reasoning_effort": "high",
        "default_max_tokens": 4096,
        "temperature": 0.0,
        "relative_cost_weight": 1.00,
    },
    "code_synthesis": {
        "tier": "primary",
        "reasoning_effort": "high",
        "default_max_tokens": 8192,
        "temperature": 0.0,
        "relative_cost_weight": 1.00,
    },
    "security_audit": {
        "tier": "primary",
        "reasoning_effort": "high",
        "default_max_tokens": 4096,
        "temperature": 0.0,
        "relative_cost_weight": 1.00,
    },
}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _validate_finite_json(value: Any, *, max_depth: int = 24, max_nodes: int = 40000) -> None:
    stack: list[tuple[Any, int]] = [(value, 0)]
    seen = 0
    while stack:
        item, depth = stack.pop()
        seen += 1
        if seen > max_nodes or depth > max_depth:
            raise ValueError("Payload exceeds maximum structural depth or node budget")
        kind = type(item)
        if kind is float:
            if not math.isfinite(item):
                raise ValueError("Non-finite float (NaN/Inf) rejected")
        elif kind in (int, str, bool, type(None)):
            continue
        elif kind is dict:
            for k, v in item.items():
                if type(k) is not str:
                    raise ValueError("JSON object keys must be strings")
                stack.append((v, depth + 1))
        elif kind in (list, tuple):
            for child in item:
                stack.append((child, depth + 1))
        else:
            raise ValueError(f"Unsupported payload value type: {kind.__name__}")


def _sanitize_json(value: Any) -> Any:
    if value is None or type(value) is bool or type(value) is str:
        return value
    if isinstance(value, (np.bool_,)):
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


def _check_allowed_keys(params: dict[str, Any], allowed: set[str], action: str) -> None:
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"Unknown parameter(s) for {action}: {unknown}")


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
        if type(raw) is not int:
            raise ValueError(f"Parameter {key!r} must be an integer")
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
        if type(raw) not in (int, float):
            raise ValueError(f"Parameter {key!r} must be a finite number")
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
    allowed: set[str] | None = None,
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


def _stridekv_evaluate_stride(
    *,
    context_len: int,
    batch_size: int,
    stride_s: int,
    working_set_tokens: int,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    dtype_bytes: int,
    pcie_gbps: float,
    hbm_gbps: float,
    sync_overhead_ms: float,
    model_weight_gb: float,
    gpu_compute_tflops: float,
    overlap_efficiency: float,
) -> dict[str, Any]:
    bytes_per_token = 2 * n_layers * n_kv_heads * head_dim * dtype_bytes
    refresh_bytes = batch_size * working_set_tokens * bytes_per_token
    reuse_bytes = batch_size * bytes_per_token
    avg_pcie_bytes_per_step = (refresh_bytes + (stride_s - 1) * reuse_bytes) / float(stride_s)

    pcie_refresh_ms = (refresh_bytes / (pcie_gbps * 1e9)) * 1000.0
    pcie_reuse_ms = (reuse_bytes / (pcie_gbps * 1e9)) * 1000.0

    working_set_vram_bytes = batch_size * (working_set_tokens + stride_s) * bytes_per_token
    hbm_bytes_per_step = model_weight_gb * 1e9 + batch_size * working_set_tokens * bytes_per_token
    hbm_time_ms = (hbm_bytes_per_step / (hbm_gbps * 1e9)) * 1000.0

    # Active weights FLOPs (2 * params * batch) + attention QK^T/AV FLOPs on working set
    active_params = (model_weight_gb * 1e9) / float(dtype_bytes)
    attn_flops = 4.0 * n_layers * batch_size * working_set_tokens * n_kv_heads * head_dim
    total_flops = 2.0 * active_params * batch_size + attn_flops
    compute_time_ms = (total_flops / (gpu_compute_tflops * 1e12)) * 1000.0
    gpu_local_ms = max(hbm_time_ms, compute_time_ms)

    hidden_refresh_ms = min(gpu_local_ms, pcie_refresh_ms) * overlap_efficiency
    refresh_step_ms = gpu_local_ms + pcie_refresh_ms + sync_overhead_ms - hidden_refresh_ms

    reuse_sync_ms = 0.05 * sync_overhead_ms
    reuse_step_ms = gpu_local_ms + pcie_reuse_ms * (1.0 - overlap_efficiency) + reuse_sync_ms

    avg_step_ms = (refresh_step_ms + (stride_s - 1) * reuse_step_ms) / float(stride_s)
    avg_sync_ms = (sync_overhead_ms + (stride_s - 1) * reuse_sync_ms) / float(stride_s)
    tokens_per_sec = (batch_size * 1000.0) / avg_step_ms
    decode_ms_per_token = avg_step_ms / float(batch_size)

    unhidden_pcie_avg = (
        (pcie_refresh_ms - hidden_refresh_ms) + (stride_s - 1) * pcie_reuse_ms * (1.0 - overlap_efficiency)
    ) / float(stride_s)
    if unhidden_pcie_avg > gpu_local_ms * 0.5:
        bottleneck = "pcie_bound"
    elif hbm_time_ms >= compute_time_ms:
        bottleneck = "hbm_bound"
    else:
        bottleneck = "compute_bound"

    return {
        "stride_s": stride_s,
        "bytes_per_token_all_layers": bytes_per_token,
        "refresh_step_pcie_bytes": int(refresh_bytes),
        "reuse_step_pcie_bytes": int(reuse_bytes),
        "avg_pcie_bytes_per_step": round(avg_pcie_bytes_per_step, 2),
        "pcie_refresh_ms": round(pcie_refresh_ms, 6),
        "hbm_time_ms": round(hbm_time_ms, 6),
        "compute_time_ms": round(compute_time_ms, 6),
        "refresh_step_ms": round(refresh_step_ms, 6),
        "reuse_step_ms": round(reuse_step_ms, 6),
        "avg_sync_overhead_ms": round(avg_sync_ms, 6),
        "avg_step_latency_ms": round(avg_step_ms, 6),
        "decode_ms_per_token": round(decode_ms_per_token, 6),
        "tokens_per_sec": round(tokens_per_sec, 4),
        "per_seq_tokens_per_sec": round(1000.0 / avg_step_ms, 4),
        "working_set_vram_gb": round(working_set_vram_bytes / 1e9, 6),
        "bottleneck_regime": bottleneck,
        "context_len": context_len,
    }


def _schedule_stridekv_batch(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "context_len",
        "batch_size",
        "stride_s",
        "working_set_tokens",
        "n_layers",
        "n_kv_heads",
        "head_dim",
        "dtype_bytes",
        "pcie_gbps",
        "hbm_gbps",
        "sync_overhead_ms",
        "model_weight_gb",
        "gpu_compute_tflops",
        "overlap_efficiency",
        "vram_budget_gb",
    }
    _check_allowed_keys(params, allowed, "schedule_stridekv_batch")

    context_len = _get_int(params, "context_len", 131072, min_val=64, max_val=16_000_000)
    batch_size = _get_int(params, "batch_size", 8, min_val=1, max_val=4096)
    stride_s = _get_int(params, "stride_s", 2, min_val=1, max_val=16)
    default_ws = min(4096, context_len)
    working_set_tokens = _get_int(params, "working_set_tokens", default_ws, min_val=1, max_val=context_len)
    n_layers = _get_int(params, "n_layers", 32, min_val=1, max_val=256)
    n_kv_heads = _get_int(params, "n_kv_heads", 8, min_val=1, max_val=256)
    head_dim = _get_int(params, "head_dim", 128, min_val=16, max_val=1024)
    dtype_bytes = _get_int(params, "dtype_bytes", 2, min_val=1, max_val=8)
    pcie_gbps = _get_float(params, "pcie_gbps", 12.5, strictly_positive=True, max_val=1000.0)
    hbm_gbps = _get_float(params, "hbm_gbps", 900.0, strictly_positive=True, max_val=20000.0)
    sync_overhead_ms = _get_float(params, "sync_overhead_ms", 0.35, min_val=0.0, max_val=500.0)
    model_weight_gb = _get_float(params, "model_weight_gb", 14.0, strictly_positive=True, max_val=1024.0)
    gpu_compute_tflops = _get_float(params, "gpu_compute_tflops", 125.0, strictly_positive=True, max_val=50000.0)
    overlap_efficiency = _get_float(params, "overlap_efficiency", 0.65, min_val=0.0, max_val=0.95)
    vram_budget_gb = _get_float(params, "vram_budget_gb", 32.0, strictly_positive=True, max_val=2048.0)

    common = dict(
        context_len=context_len,
        batch_size=batch_size,
        working_set_tokens=working_set_tokens,
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype_bytes=dtype_bytes,
        pcie_gbps=pcie_gbps,
        hbm_gbps=hbm_gbps,
        sync_overhead_ms=sync_overhead_ms,
        model_weight_gb=model_weight_gb,
        gpu_compute_tflops=gpu_compute_tflops,
        overlap_efficiency=overlap_efficiency,
    )

    baseline_s1 = _stridekv_evaluate_stride(stride_s=1, **common)
    selected = _stridekv_evaluate_stride(stride_s=stride_s, **common)

    sweep_strides = sorted({1, 2, 4, stride_s})
    stride_sweep = []
    for s_val in sweep_strides:
        row = _stridekv_evaluate_stride(stride_s=s_val, **common)
        row["speedup_vs_s1"] = round(baseline_s1["avg_step_latency_ms"] / row["avg_step_latency_ms"], 6)
        stride_sweep.append(row)

    bytes_per_token = selected["bytes_per_token_all_layers"]
    host_kv_gb = (batch_size * context_len * bytes_per_token) / 1e9
    total_vram_gb = model_weight_gb + selected["working_set_vram_gb"]
    speedup_vs_s1 = baseline_s1["avg_step_latency_ms"] / selected["avg_step_latency_ms"]
    pcie_reduction = 1.0 - (selected["avg_pcie_bytes_per_step"] / max(baseline_s1["avg_pcie_bytes_per_step"], 1.0))

    clock_schedule = [
        {
            "step_in_window": idx,
            "phase": "REFRESH_DMA" if idx == 0 else "REUSE_RESIDENT",
            "pcie_transfer_bytes": selected["refresh_step_pcie_bytes"] if idx == 0 else selected["reuse_step_pcie_bytes"],
            "expected_step_ms": selected["refresh_step_ms"] if idx == 0 else selected["reuse_step_ms"],
        }
        for idx in range(stride_s)
    ]

    return {
        "stride_s": stride_s,
        "canonical_stride": stride_s in (1, 2, 4),
        "context_len": context_len,
        "batch_size": batch_size,
        "working_set_tokens": working_set_tokens,
        "working_set_ratio": round(working_set_tokens / float(context_len), 6),
        "host_kv_footprint_gb": round(host_kv_gb, 6),
        "working_set_vram_gb": selected["working_set_vram_gb"],
        "total_vram_gb": round(total_vram_gb, 6),
        "vram_budget_gb": round(vram_budget_gb, 6),
        "fits_vram_budget": total_vram_gb <= vram_budget_gb,
        "per_step_pcie_bytes": selected["avg_pcie_bytes_per_step"],
        "refresh_step_pcie_bytes": selected["refresh_step_pcie_bytes"],
        "sync_overhead_ms": selected["avg_sync_overhead_ms"],
        "avg_step_latency_ms": selected["avg_step_latency_ms"],
        "decode_ms_per_token": selected["decode_ms_per_token"],
        "tokens_per_sec": selected["tokens_per_sec"],
        "baseline_s1_tokens_per_sec": baseline_s1["tokens_per_sec"],
        "baseline_s1_decode_ms_per_token": baseline_s1["decode_ms_per_token"],
        "speedup_vs_s1": round(speedup_vs_s1, 6),
        "pcie_bandwidth_reduction_ratio": round(pcie_reduction, 6),
        "bottleneck_regime": selected["bottleneck_regime"],
        "shared_clock_schedule": clock_schedule,
        "stride_sweep": stride_sweep,
    }


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _scaled_dot_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = 1.0 / math.sqrt(float(q.shape[-1]))
    scores = (q @ k.T) * scale
    n = scores.shape[0]
    causal_mask = np.triu(np.full((n, n), -1e9, dtype=np.float64), k=1)
    weights = _softmax_rows(scores + causal_mask)
    return weights @ v, weights


def _simulate_omegaloop_benice(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "n_loops",
        "early_exit_loop",
        "draft_gamma",
        "d_model",
        "seq_len",
        "vocab_size",
        "alpha_residual",
        "n_physical_layers",
        "dtype_bytes",
        "seed",
    }
    _check_allowed_keys(params, allowed, "simulate_omegaloop_benice")

    n_loops = _get_int(params, "n_loops", 6, min_val=2, max_val=32)
    early_exit_loop = _get_int(params, "early_exit_loop", min(2, n_loops - 1), min_val=1, max_val=n_loops - 1)
    draft_gamma = _get_int(params, "draft_gamma", 4, min_val=1, max_val=16)
    d_model = _get_int(params, "d_model", 32, min_val=8, max_val=128)
    seq_len = _get_int(params, "seq_len", 24, min_val=4, max_val=128)
    vocab_size = _get_int(params, "vocab_size", 64, min_val=8, max_val=512)
    alpha_residual = _get_float(params, "alpha_residual", 0.25, strictly_positive=True, max_val=1.0)
    n_physical_layers = _get_int(params, "n_physical_layers", 12, min_val=4, max_val=128)
    if n_physical_layers % 2 != 0:
        raise ValueError("Parameter 'n_physical_layers' must be an even integer for WhiteMatter pairwise pooling")
    dtype_bytes = _get_int(params, "dtype_bytes", 2, min_val=1, max_val=8)
    seed = _get_int(params, "seed", 2026, min_val=0, max_val=2**31 - 1)

    rng = np.random.default_rng(seed)

    # 1. OmegaLoop: cross-loop identity residual stream vs un-residualized contractive recurrence
    raw_w1 = rng.standard_normal((d_model, d_model)) / math.sqrt(float(d_model))
    u_mat, _, vt_mat = np.linalg.svd(raw_w1, full_matrices=False)
    w_loop = 0.62 * (u_mat @ vt_mat)  # Contractive spectral norm 0.62
    b_loop = rng.normal(0.0, 0.05, size=(d_model,))
    w_vocab = rng.standard_normal((d_model, vocab_size)) * (1.8 / math.sqrt(float(d_model)))

    def block_f(h: np.ndarray) -> np.ndarray:
        return np.tanh(h @ w_loop + b_loop)

    h0 = rng.standard_normal((seq_len, d_model))
    h0 = h0 / np.maximum(np.linalg.norm(h0, axis=-1, keepdims=True), 1e-12)

    eps = 1e-4
    delta_dir = rng.standard_normal((seq_len, d_model))
    delta_dir = delta_dir / np.maximum(np.linalg.norm(delta_dir, axis=-1, keepdims=True), 1e-12)

    h_omega = h0.copy()
    h_omega_pert = h0 + eps * delta_dir
    h_plain = h0.copy()
    h_plain_pert = h0 + eps * delta_dir

    omega_norms: list[float] = []
    plain_norms: list[float] = []
    omega_cos_init: list[float] = []
    plain_cos_init: list[float] = []
    omega_states: list[np.ndarray] = []

    for loop_idx in range(1, n_loops + 1):
        h_omega = h_omega + alpha_residual * block_f(h_omega)
        h_omega_pert = h_omega_pert + alpha_residual * block_f(h_omega_pert)
        h_plain = block_f(h_plain)
        h_plain_pert = block_f(h_plain_pert)

        omega_states.append(h_omega.copy())
        omega_norms.append(round(float(np.mean(np.linalg.norm(h_omega, axis=-1))), 6))
        plain_norms.append(round(float(np.mean(np.linalg.norm(h_plain, axis=-1))), 6))

        cos_o = np.sum(h_omega * h0, axis=-1) / np.maximum(
            np.linalg.norm(h_omega, axis=-1) * np.linalg.norm(h0, axis=-1), 1e-12
        )
        cos_p = np.sum(h_plain * h0, axis=-1) / np.maximum(
            np.linalg.norm(h_plain, axis=-1) * np.linalg.norm(h0, axis=-1), 1e-12
        )
        omega_cos_init.append(round(float(np.mean(cos_o)), 6))
        plain_cos_init.append(round(float(np.mean(cos_p)), 6))

    omega_jacobian_sens = float(np.mean(np.linalg.norm(h_omega_pert - h_omega, axis=-1) / eps))
    plain_jacobian_sens = float(np.mean(np.linalg.norm(h_plain_pert - h_plain, axis=-1) / eps))

    # Shallow-loop early-verifier lossless speculative decoding
    h_early = omega_states[early_exit_loop - 1]
    h_final = omega_states[-1]
    logits_early = h_early @ w_vocab
    logits_final = h_final @ w_vocab
    q_probs = _softmax_rows(logits_early)
    p_probs = _softmax_rows(logits_final)
    per_tok_accept = np.sum(np.minimum(p_probs, q_probs), axis=-1)
    mean_accept = float(np.mean(per_tok_accept))

    if abs(1.0 - mean_accept) < 1e-9:
        expected_accepted = float(draft_gamma)
    else:
        expected_accepted = (1.0 - (mean_accept ** (draft_gamma + 1))) / (1.0 - mean_accept) - 1.0
    cost_ratio = early_exit_loop / float(n_loops)
    spec_speedup = (expected_accepted + 1.0) / (draft_gamma * cost_ratio + 1.0)

    # 2. BeNice! final-loop KV-cache broadcast memory savings & residual accuracy
    wq = rng.standard_normal((d_model, d_model)) / math.sqrt(float(d_model))
    wk = rng.standard_normal((d_model, d_model)) / math.sqrt(float(d_model))
    wv = rng.standard_normal((d_model, d_model)) / math.sqrt(float(d_model))

    k_final = h_final @ wk
    v_final = h_final @ wv

    per_loop_cos: list[float] = []
    per_loop_rel_l2: list[float] = []
    for state in omega_states:
        q_l = state @ wq
        k_l = state @ wk
        v_l = state @ wv
        out_exact, _ = _scaled_dot_attention(q_l, k_l, v_l)
        out_broadcast, _ = _scaled_dot_attention(q_l, k_final, v_final)
        num = float(np.sum(out_exact * out_broadcast))
        den = max(float(np.linalg.norm(out_exact) * np.linalg.norm(out_broadcast)), 1e-12)
        per_loop_cos.append(round(num / den, 6))
        rel_err = float(np.linalg.norm(out_exact - out_broadcast) / max(float(np.linalg.norm(out_exact)), 1e-12))
        per_loop_rel_l2.append(round(rel_err, 6))

    base_kv_bytes = 2 * seq_len * d_model * dtype_bytes
    naive_looped_kv_bytes = n_loops * base_kv_bytes
    benice_kv_bytes = base_kv_bytes
    benice_kv_saving_ratio = (n_loops - 1) / float(n_loops)

    # 3. WhiteMatter (ICLR 2027) cross-depth attention KV pooling (exact 50% KV reduction)
    layer_q: list[np.ndarray] = []
    layer_k: list[np.ndarray] = []
    layer_v: list[np.ndarray] = []
    curr = h0.copy()
    for _ in range(n_physical_layers):
        drift = rng.standard_normal((d_model, d_model)) * (0.08 / math.sqrt(float(d_model)))
        curr = curr + 0.15 * np.tanh(curr @ (w_loop + drift))
        layer_q.append(curr @ wq)
        layer_k.append(curr @ wk)
        layer_v.append(curr @ wv)

    entropies_full: list[float] = []
    entropies_pooled: list[float] = []
    js_divs: list[float] = []
    alignments: list[float] = []

    for pair_idx in range(0, n_physical_layers, 2):
        k0, k1 = layer_k[pair_idx], layer_k[pair_idx + 1]
        v0, v1 = layer_v[pair_idx], layer_v[pair_idx + 1]
        # Cross-depth norm-balanced pooling into a single shared KV cache slot per pair
        n0 = max(float(np.linalg.norm(k0)), 1e-12)
        n1 = max(float(np.linalg.norm(k1)), 1e-12)
        w0 = n0 / (n0 + n1)
        w1 = 1.0 - w0
        k_pool = w0 * k0 + w1 * k1
        v_pool = w0 * v0 + w1 * v1

        for offset in (0, 1):
            idx = pair_idx + offset
            out_f, attn_f = _scaled_dot_attention(layer_q[idx], layer_k[idx], layer_v[idx])
            out_p, attn_p = _scaled_dot_attention(layer_q[idx], k_pool, v_pool)
            af = np.clip(attn_f, 1e-12, 1.0)
            ap = np.clip(attn_p, 1e-12, 1.0)
            entropies_full.append(float(-np.mean(np.sum(af * np.log(af), axis=-1))))
            entropies_pooled.append(float(-np.mean(np.sum(ap * np.log(ap), axis=-1))))
            m_dist = 0.5 * (af + ap)
            js = 0.5 * np.sum(af * np.log(af / m_dist), axis=-1) + 0.5 * np.sum(ap * np.log(ap / m_dist), axis=-1)
            js_divs.append(float(np.mean(js)))
            align = float(np.sum(out_f * out_p) / max(float(np.linalg.norm(out_f) * np.linalg.norm(out_p)), 1e-12))
            alignments.append(align)

    wm_full_kv_bytes = n_physical_layers * base_kv_bytes
    wm_pooled_kv_bytes = (n_physical_layers // 2) * base_kv_bytes
    wm_saving_ratio = (wm_full_kv_bytes - wm_pooled_kv_bytes) / float(wm_full_kv_bytes)
    combined_kv_saving_ratio = 1.0 - (1.0 / float(2 * n_loops))

    return {
        "omegaloop": {
            "n_loops": n_loops,
            "early_exit_loop": early_exit_loop,
            "alpha_residual": alpha_residual,
            "omega_loop_norms": omega_norms,
            "unresidualized_norms": plain_norms,
            "omega_cosine_to_init": omega_cos_init,
            "unresidualized_cosine_to_init": plain_cos_init,
            "omega_jacobian_sensitivity": round(omega_jacobian_sens, 6),
            "unresidualized_jacobian_sensitivity": round(plain_jacobian_sens, 6),
            "signal_preservation_gain": round(omega_jacobian_sens / max(plain_jacobian_sens, 1e-12), 6),
            "speculative_accept_rate": round(mean_accept, 6),
            "expected_accepted_tokens": round(expected_accepted, 6),
            "speculative_speedup": round(spec_speedup, 6),
        },
        "benice": {
            "n_loops": n_loops,
            "naive_looped_kv_bytes": naive_looped_kv_bytes,
            "benice_broadcast_kv_bytes": benice_kv_bytes,
            "kv_memory_saving_ratio": round(benice_kv_saving_ratio, 12),
            "exact_formula_ratio": round((n_loops - 1) / float(n_loops), 12),
            "mean_attention_cosine": round(float(np.mean(per_loop_cos)), 6),
            "max_relative_l2_residual": round(float(np.max(per_loop_rel_l2)), 6),
            "per_loop_attention_cosine": per_loop_cos,
            "per_loop_relative_l2": per_loop_rel_l2,
        },
        "whitematter": {
            "n_physical_layers": n_physical_layers,
            "pooled_kv_groups": n_physical_layers // 2,
            "full_kv_bytes": wm_full_kv_bytes,
            "pooled_kv_bytes": wm_pooled_kv_bytes,
            "kv_memory_saving_ratio": round(wm_saving_ratio, 12),
            "mean_entropy_full": round(float(np.mean(entropies_full)), 6),
            "mean_entropy_pooled": round(float(np.mean(entropies_pooled)), 6),
            "mean_entropy_delta": round(abs(float(np.mean(entropies_full) - np.mean(entropies_pooled))), 6),
            "mean_js_divergence": round(float(np.mean(js_divs)), 6),
            "mean_cross_depth_alignment": round(float(np.mean(alignments)), 6),
        },
        "combined_benice_whitematter_kv_saving_ratio": round(combined_kv_saving_ratio, 12),
    }


def _plan_file_slicing_budget(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "document_type",
        "total_units",
        "tokens_per_unit",
        "target_slices",
        "max_token_budget",
        "context_padding_units",
    }
    _check_allowed_keys(params, allowed, "plan_file_slicing_budget")

    doc_type = _get_str(params, "document_type", "pdf", allowed=set(_DOC_UNIT_LABELS)).lower()
    total_units = _get_int(params, "total_units", 200, min_val=1, max_val=10_000_000)
    tokens_per_unit = _get_float(params, "tokens_per_unit", 600.0, strictly_positive=True, max_val=100_000.0)
    max_token_budget = _get_int(params, "max_token_budget", 24000, min_val=1, max_val=100_000_000)
    padding = _get_int(params, "context_padding_units", 0, min_val=0, max_val=1000)

    raw_slices = params.get("target_slices", [[10, 20], [15, 25], [140, 148]])
    if not isinstance(raw_slices, (list, tuple)) or len(raw_slices) == 0:
        raise ValueError("Parameter 'target_slices' must be a non-empty list of [start, end] pairs")
    if len(raw_slices) > 2048:
        raise ValueError("Parameter 'target_slices' exceeds maximum 2048 intervals")

    parsed_intervals: list[tuple[int, int]] = []
    clamped_events: list[dict[str, Any]] = []
    dropped_out_of_bounds = 0

    for idx, sl in enumerate(raw_slices):
        if not isinstance(sl, (list, tuple)) or len(sl) != 2:
            raise ValueError(f"target_slices[{idx}] must be a 2-element [start, end] pair")
        s_raw, e_raw = sl[0], sl[1]
        if type(s_raw) is not int or type(e_raw) is not int:
            raise ValueError(f"target_slices[{idx}] bounds must be integers")
        if s_raw > e_raw:
            raise ValueError(f"target_slices[{idx}] has start ({s_raw}) > end ({e_raw})")
        s_pad = s_raw - padding
        e_pad = e_raw + padding
        if e_pad < 1 or s_pad > total_units:
            dropped_out_of_bounds += 1
            clamped_events.append({
                "raw_index": idx,
                "raw": [s_raw, e_raw],
                "clamped": None,
                "reason": "completely_outside_document_bounds",
            })
            continue
        s_clamped = max(1, min(total_units, s_pad))
        e_clamped = max(1, min(total_units, e_pad))
        if s_clamped != s_raw or e_clamped != e_raw:
            clamped_events.append({
                "raw_index": idx,
                "raw": [s_raw, e_raw],
                "clamped": [s_clamped, e_clamped],
                "reason": "padded_or_clamped_to_document_bounds",
            })
        parsed_intervals.append((s_clamped, e_clamped))

    if not parsed_intervals:
        raise ValueError("No target slices intersect valid document bounds [1, total_units]")

    parsed_intervals.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[list[int]] = []
    for s_val, e_val in parsed_intervals:
        if not merged or s_val > merged[-1][1] + 1:
            merged.append([s_val, e_val])
        else:
            merged[-1][1] = max(merged[-1][1], e_val)

    unit_label = _DOC_UNIT_LABELS[doc_type]
    full_doc_tokens = int(math.ceil(total_units * tokens_per_unit))

    manifest: list[dict[str, Any]] = []
    used_tokens = 0
    used_units = 0
    dropped_units = 0
    budget_truncated = False

    for m_idx, (s_val, e_val) in enumerate(merged):
        unit_count = e_val - s_val + 1
        needed_tokens = int(math.ceil(unit_count * tokens_per_unit))
        remaining_budget = max_token_budget - used_tokens
        if needed_tokens <= remaining_budget:
            alloc_end = e_val
            alloc_units = unit_count
            alloc_tokens = needed_tokens
        else:
            budget_truncated = True
            fit_units = int(math.floor(remaining_budget / tokens_per_unit))
            if fit_units <= 0:
                dropped_units += unit_count
                continue
            alloc_end = s_val + fit_units - 1
            alloc_units = fit_units
            alloc_tokens = int(math.ceil(alloc_units * tokens_per_unit))
            dropped_units += unit_count - alloc_units

        used_tokens += alloc_tokens
        used_units += alloc_units
        anchor = hashlib.sha256(f"{doc_type}:{s_val}:{alloc_end}:{unit_label}".encode("utf-8")).hexdigest()[:16]
        manifest.append({
            "slice_id": f"slice_{m_idx + 1:03d}",
            "start": s_val,
            "end": alloc_end,
            "unit_count": alloc_units,
            "unit_label": unit_label,
            "estimated_tokens": alloc_tokens,
            "truncated_by_budget": alloc_end < e_val,
            "anchor_sha256": anchor,
        })

    tokens_saved = max(0, full_doc_tokens - used_tokens)
    savings_pct = (100.0 * tokens_saved / float(full_doc_tokens)) if full_doc_tokens > 0 else 0.0

    return {
        "document_type": doc_type,
        "unit_label": unit_label,
        "total_units": total_units,
        "tokens_per_unit": round(tokens_per_unit, 4),
        "max_token_budget": max_token_budget,
        "raw_slice_count": len(raw_slices),
        "merged_slice_count": len(merged),
        "emitted_slice_count": len(manifest),
        "dropped_out_of_bounds_slices": dropped_out_of_bounds,
        "clamped_events": clamped_events,
        "full_doc_tokens": full_doc_tokens,
        "sliced_tokens": used_tokens,
        "sliced_units": used_units,
        "dropped_units_by_budget": dropped_units,
        "tokens_saved": tokens_saved,
        "token_savings_pct": round(savings_pct, 4),
        "fits_budget": used_tokens <= max_token_budget,
        "budget_truncated": budget_truncated,
        "budget_utilization_pct": round(100.0 * used_tokens / float(max_token_budget), 4),
        "slice_manifest": manifest,
    }


def _schedule_dsh_multirole(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "roles",
        "primary_model",
        "auxiliary_model",
        "fallback_model",
        "context_tokens",
        "model_context_limit",
        "requested_max_tokens",
        "overflow_event",
        "max_retries",
        "chunk_shrink_factor",
        "max_tokens_decay_factor",
        "repo_slug",
        "snapshot_id",
    }
    _check_allowed_keys(params, allowed, "schedule_dsh_multirole")

    default_roles = ["title", "translate", "timeline", "summarize", "primary_reasoning", "auto_review"]
    raw_roles = params.get("roles", default_roles)
    if not isinstance(raw_roles, (list, tuple)) or len(raw_roles) == 0:
        raise ValueError("Parameter 'roles' must be a non-empty list of valid role names")
    roles: list[str] = []
    for r in raw_roles:
        if type(r) is not str or r not in _DSH_ROLE_TABLE:
            raise ValueError(f"Unsupported DSH role {r!r}. Valid roles: {sorted(_DSH_ROLE_TABLE)}")
        roles.append(r)

    primary_model = _get_str(params, "primary_model", "primary-frontier-reasoning")
    auxiliary_model = _get_str(params, "auxiliary_model", "auxiliary-flash-fast")
    fallback_model = _get_str(params, "fallback_model", "auxiliary-flash-fallback")
    context_tokens = _get_int(params, "context_tokens", 96000, min_val=256, max_val=10_000_000)
    model_context_limit = _get_int(params, "model_context_limit", 128000, min_val=1024, max_val=10_000_000)
    requested_max_tokens = _get_int(params, "requested_max_tokens", 8192, min_val=256, max_val=262144)
    overflow_event = _get_str(
        params,
        "overflow_event",
        "none",
        allowed={"none", "context_overflow", "length_overflow", "both"},
    )
    max_retries = _get_int(params, "max_retries", 5, min_val=1, max_val=12)
    chunk_shrink_factor = _get_float(params, "chunk_shrink_factor", 0.70, min_val=0.25, max_val=0.95)
    max_tokens_decay_factor = _get_float(params, "max_tokens_decay_factor", 0.75, min_val=0.25, max_val=0.95)
    repo_slug = _get_str(params, "repo_slug", "workspace")
    snapshot_id = _get_str(params, "snapshot_id", "snap-001")

    if not _SAFE_SLUG_RE.match(repo_slug) or ".." in repo_slug:
        raise ValueError("Parameter 'repo_slug' must be a safe slug matching ^[A-Za-z0-9._-]{1,64}$ without '..'")
    if not _SAFE_SLUG_RE.match(snapshot_id) or ".." in snapshot_id:
        raise ValueError("Parameter 'snapshot_id' must be a safe slug matching ^[A-Za-z0-9._-]{1,64}$ without '..'")

    role_assignments: dict[str, dict[str, Any]] = {}
    total_routed_weight = 0.0
    total_all_primary_weight = 0.0
    for role in roles:
        spec = _DSH_ROLE_TABLE[role]
        tier = spec["tier"]
        if tier == "auxiliary_flash":
            selected_model = auxiliary_model
            fallback_chain = [auxiliary_model, fallback_model, primary_model]
            max_tok = int(spec["default_max_tokens"])
        else:
            selected_model = primary_model
            fallback_chain = [primary_model, auxiliary_model, fallback_model]
            max_tok = min(requested_max_tokens, int(spec["default_max_tokens"]))
        total_routed_weight += float(spec["relative_cost_weight"])
        total_all_primary_weight += 1.0
        role_assignments[role] = {
            "tier": tier,
            "model": selected_model,
            "reasoning_effort": spec["reasoning_effort"],
            "max_tokens": max_tok,
            "temperature": spec["temperature"],
            "fallback_chain": fallback_chain,
        }

    # Adaptive context-compression retry schedule
    safe_limit = int(math.floor(0.92 * model_context_limit))
    effective_event = overflow_event
    if effective_event == "none" and (context_tokens + requested_max_tokens) > safe_limit:
        effective_event = "context_overflow"

    cur_ctx = context_tokens
    cur_max_tok = min(requested_max_tokens, max(256, safe_limit // 2))
    attempts: list[dict[str, Any]] = []
    converged_attempt: int | None = None

    for attempt_idx in range(0, max_retries + 1):
        fits = (cur_ctx + cur_max_tok) <= safe_limit and (
            attempt_idx > 0 or effective_event == "none"
        )
        action_taken = "initial_dispatch"
        if attempt_idx > 0:
            if effective_event == "context_overflow":
                action_taken = "compress_chunks"
            elif effective_event == "length_overflow":
                action_taken = "cap_output_max_tokens"
            elif effective_event == "both":
                action_taken = "compress_chunks_and_cap_output"
            else:
                action_taken = "noop_already_safe"

        attempts.append({
            "attempt": attempt_idx,
            "action": action_taken,
            "target_context_tokens": cur_ctx,
            "max_tokens_cap": cur_max_tok,
            "projected_total_tokens": cur_ctx + cur_max_tok,
            "safe_limit_tokens": safe_limit,
            "fits_safe_budget": (cur_ctx + cur_max_tok) <= safe_limit,
        })
        if converged_attempt is None and fits:
            converged_attempt = attempt_idx
        if effective_event in ("context_overflow", "both"):
            cur_ctx = max(256, int(math.floor(cur_ctx * chunk_shrink_factor)))
        if effective_event in ("length_overflow", "both"):
            cur_max_tok = max(256, int(math.floor(cur_max_tok * max_tokens_decay_factor)))

    isolated_dir = f".exocore_worktrees/{repo_slug}/{snapshot_id}"
    git_worktree_snapshot = {
        "hooks_disabled": True,
        "watchers_isolated": True,
        "isolated_checkout_dir": isolated_dir,
        "git_config_overrides": {
            "core.hooksPath": "/dev/null",
            "core.fsmonitor": "false",
            "core.untrackedCache": "false",
            "gc.auto": "0",
        },
        "worktree_add_argv": [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.fsmonitor=false",
            "worktree",
            "add",
            "--detach",
            isolated_dir,
            "HEAD",
        ],
        "watcher_ignore_patterns": [
            ".exocore_worktrees/**",
            ".git/worktrees/**",
            "*.lock",
        ],
    }

    cost_savings_pct = 100.0 * (1.0 - total_routed_weight / max(total_all_primary_weight, 1e-12))

    return {
        "scheduler_version": "dsh-v0.4.0-alpha.1",
        "role_assignments": role_assignments,
        "auxiliary_role_count": sum(1 for v in role_assignments.values() if v["tier"] == "auxiliary_flash"),
        "primary_role_count": sum(1 for v in role_assignments.values() if v["tier"] == "primary"),
        "estimated_cost_savings_pct": round(cost_savings_pct, 4),
        "retry_plan": {
            "overflow_event": effective_event,
            "chunk_shrink_factor": chunk_shrink_factor,
            "max_tokens_decay_factor": max_tokens_decay_factor,
            "safe_limit_tokens": safe_limit,
            "converged_attempt": converged_attempt,
            "converged": converged_attempt is not None,
            "attempts": attempts,
        },
        "git_worktree_snapshot": git_worktree_snapshot,
    }


def run_self_cert() -> dict[str, Any]:
    r_s2 = _schedule_stridekv_batch({
        "context_len": 131072,
        "batch_size": 8,
        "stride_s": 2,
        "working_set_tokens": 4096,
        "n_layers": 32,
        "n_kv_heads": 8,
        "head_dim": 128,
        "dtype_bytes": 2,
        "pcie_gbps": 12.5,
        "hbm_gbps": 900.0,
    })
    r_s4 = _schedule_stridekv_batch({
        "context_len": 131072,
        "batch_size": 8,
        "stride_s": 4,
        "working_set_tokens": 4096,
        "pcie_gbps": 12.5,
        "hbm_gbps": 900.0,
    })
    r_omega = _simulate_omegaloop_benice({
        "n_loops": 6,
        "early_exit_loop": 2,
        "draft_gamma": 4,
        "n_physical_layers": 12,
        "seed": 2026,
    })
    r_slice = _plan_file_slicing_budget({
        "document_type": "pdf",
        "total_units": 200,
        "tokens_per_unit": 600,
        "target_slices": [[10, 20], [15, 25], [140, 148]],
        "max_token_budget": 25000,
    })
    r_dsh = _schedule_dsh_multirole({
        "roles": ["title", "translate", "timeline", "summarize", "primary_reasoning", "auto_review"],
        "context_tokens": 140000,
        "model_context_limit": 128000,
        "requested_max_tokens": 8192,
        "overflow_event": "context_overflow",
    })

    checks = {
        "stridekv_s2_beats_s1_128k": (
            r_s2["tokens_per_sec"] > r_s2["baseline_s1_tokens_per_sec"]
            and r_s2["speedup_vs_s1"] > 1.5
            and r_s4["tokens_per_sec"] > r_s2["tokens_per_sec"]
        ),
        "omegaloop_residual_preserves_signal": (
            r_omega["omegaloop"]["omega_jacobian_sensitivity"]
            > r_omega["omegaloop"]["unresidualized_jacobian_sensitivity"] * 5.0
            and r_omega["omegaloop"]["speculative_speedup"] > 1.1
        ),
        "benice_exact_kv_reduction": (
            abs(r_omega["benice"]["kv_memory_saving_ratio"] - (5.0 / 6.0)) < 1e-9
            and r_omega["benice"]["mean_attention_cosine"] > 0.85
        ),
        "whitematter_exact_50pct_kv_reduction": (
            abs(r_omega["whitematter"]["kv_memory_saving_ratio"] - 0.5) < 1e-12
            and r_omega["whitematter"]["mean_cross_depth_alignment"] > 0.90
        ),
        "file_slicing_merges_and_saves_over_70pct": (
            r_slice["merged_slice_count"] == 2
            and r_slice["sliced_units"] == 25
            and r_slice["token_savings_pct"] > 70.0
            and r_slice["fits_budget"] is True
        ),
        "dsh_routes_roles_and_secures_worktree": (
            r_dsh["role_assignments"]["title"]["tier"] == "auxiliary_flash"
            and r_dsh["role_assignments"]["auto_review"]["tier"] == "primary"
            and r_dsh["retry_plan"]["converged"] is True
            and r_dsh["git_worktree_snapshot"]["git_config_overrides"]["core.hooksPath"] == "/dev/null"
        ),
    }

    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "evidence": {
            "stridekv_s2_speedup": r_s2["speedup_vs_s1"],
            "stridekv_s4_speedup": r_s4["speedup_vs_s1"],
            "benice_kv_saving_ratio": r_omega["benice"]["kv_memory_saving_ratio"],
            "whitematter_kv_saving_ratio": r_omega["whitematter"]["kv_memory_saving_ratio"],
            "file_slicing_savings_pct": r_slice["token_savings_pct"],
            "dsh_converged_attempt": r_dsh["retry_plan"]["converged_attempt"],
        },
    }


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ENGINE_ID,
        "description": (
            "StrideKV s-step CPU/GPU KV roofline scheduler, OmegaLoop/BeNice!/WhiteMatter "
            "looped-KV simulator, token-budgeted multimodal file slicer, and DSH multi-role scheduler."
        ),
        "parameters": {
            "type": "object",
            "required": ["action", "params"],
            "additionalProperties": False,
            "properties": {
                "action": {"type": "string", "enum": list(_ACTIONS)},
                "params": {
                    "type": "object",
                    "description": "Action-specific parameter object (empty object {} for self_cert).",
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
    if action == "schedule_stridekv_batch":
        return _schedule_stridekv_batch(params)
    if action == "simulate_omegaloop_benice":
        return _simulate_omegaloop_benice(params)
    if action == "plan_file_slicing_budget":
        return _plan_file_slicing_budget(params)
    return _schedule_dsh_multirole(params)


def dispatch(payload: Any = None, extra_payload: Any = None) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher supporting single payload dict or (action, params)."""
    try:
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

        if not isinstance(params, dict) or not isinstance(action, str):
            raise ValueError("Expected an action string and JSON object")

        raw_result = _execute(action, params)
        result = _sanitize_json(raw_result)
        digest = _digest(result)
        return {
            "ok": bool(result.get("all_passed", True)),
            "action": action,
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "hard_override_triggered": False,
            "result": result,
            "result_sha256": digest,
        }
    except (ValueError, TypeError, OverflowError, RecursionError, ZeroDivisionError) as error:
        return {"ok": False, "error": str(error)}
