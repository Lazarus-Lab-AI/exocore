#!/usr/bin/env python3
"""Wave 17 Tool #64: Deterministic 360°-JEPA Latent Collapse Geometry, R3GAN2 Magnitude
Normalizer, CoGrow Plateau Refactorer & Lossless Arithmetic-Coding Compression Oracle.

100% deterministic, zero-fabrication representation-geometry, neural-stability,
hierarchical-curriculum, and lossless entropy-coding verification engine built purely
on Python stdlib + NumPy (ZERO SciPy, ZERO SymPy, ZERO PyTorch, ZERO eval/exec/compile/
__import__, ZERO subprocess/shell=True, strict resource/iteration caps, guaranteed
strict-finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Inspired by `arXiv:2612.22573` (360°-JEPA hyperspherical geometry), `R3GAN2` / `EDM2`
(magnitude-preserving weight & activation normalization), `CoGrow` (bottleneck-driven
plateau detection & hierarchical skill refactoring), and Neural Compression (Dec 2026).

Modes:
  1. `jepa_360_collapse_audit`:
     Audits latent embedding matrices Z in R^(N x D) for representation / hypersphere
     collapse: exact SVD effective rank (RankMe = exp(-sum p_i log p_i)), centered
     RankMe, participation ratio, dimensional collapse ratio, Wang-Isola Gaussian
     hyperspherical uniformity loss log E_{i != j}[exp(-t ||z_i - z_j||^2)],
     von Mises-Fisher mean resultant length R_bar & concentration kappa_hat,
     variance-covariance VICReg terms (plus optional alignment / invariance on paired
     views), and exact 360°-JEPA hyperspherical whitening/de-collapse proving effective
     rank restoration and spherical uniformity improvement.

  2. `arithmetic_coding_compress`:
     Exact 32-bit integer Lossless Arithmetic / Range Coding encoder & decoder (exact
     E1/E2/E3 renormalization and Witten-Neal-Cleary termination) paired with an
     adaptive order-0/1/2 PPM-C probability model with exclusion and count rescaling.
     Verifies 100% bit-exact roundtrip (`decode(encode(msg)) == msg`, SHA-256 parity),
     exact encoded bits-per-byte vs empirical Shannon entropies H_0 / H_1 / H_2, exact
     predictive cross-entropy, perplexity, and theoretical perplexity compression ratio.

  3. `r3gan2_magnitude_audit`:
     R3GAN2 / EDM2 magnitude-preserving weight & activation normalization and critic /
     verifier score-stream drift/explosion/vanishing diagnostics. Detects exponential
     score inflation and mean drift, applies exact magnitude-preserving projections
     (unit-norm, unit-RMS pixel-norm, causal online EMA variance normalizer, forced
     row-normalized weights, MP-SiLU, and MP-Sum) restoring unit-norm and unit-variance
     stability.

  4. `cogrow_plateau_refactor`:
     CoGrow bottleneck-driven plateau detection over a validated hierarchical skill DAG:
     exact tie-corrected Mann-Kendall trend test (S, Z, two-sided p-value, Kendall tau)
     on full & recent sliding windows, Theil-Sen median slope, sliding-window OLS
     improvement slope, causal DAG root-cause vs propagated-victim bottleneck
     attribution, and verified refactored skill-hierarchy plan with exact inverse-
     variance minimum-variance bottleneck isolation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, deque
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"
ORACLE_NAME = "jepa_neural_compression_oracle"

# Strict resource caps enforced BEFORE allocation or looping
MAX_EMBED_N = 1024
MIN_EMBED_N = 2
MAX_EMBED_D = 256
MIN_EMBED_D = 2
MAX_SPHERE_ITERS = 20

MAX_CODEC_BYTES = 16_384
MAX_PPM_ORDER = 2
MAX_PPM_CTX_TOTAL = 16_384

MAX_STREAM_LEN = 4096
MIN_STREAM_LEN = 4
MAX_CHANNELS = 128
MAX_WEIGHT_DIM = 128

MAX_DAG_NODES = 128
MAX_DAG_EDGES = 512
MAX_HISTORY_LEN = 512
MIN_HISTORY_LEN = 4

MAX_STRING_LEN = 256
MAX_TEXT_PAYLOAD_BYTES = MAX_CODEC_BYTES * 4
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 65_536
MAX_SERIALIZE_ELEMENTS = 8192
MAX_ERROR_CHARS = 480

# Exact 32-bit Arithmetic Coder Constants (E1/E2/E3 renormalization)
_AC_STATE_BITS = 32
_AC_FULL_RANGE = 1 << _AC_STATE_BITS          # 0x100000000
_AC_HALF_RANGE = 1 << (_AC_STATE_BITS - 1)    # 0x80000000
_AC_QUARTER_RANGE = 1 << (_AC_STATE_BITS - 2) # 0x40000000
_AC_MASK = _AC_FULL_RANGE - 1                 # 0xFFFFFFFF
_AC_MAX_TOTAL = 1 << 20                       # Strictly << QUARTER_RANGE (1 << 30)
_AC_EOF_SYMBOL = 256
_AC_ALPHABET_SIZE = 257                       # 256 byte values (0..255) + explicit EOF (256)

# Exact EDM2 / R3GAN2 MP-SiLU normalization constant: sqrt(E[SiLU(Z)^2]) for Z ~ N(0, 1)
# Computed via high-precision Gauss-Hermite quadrature: 0.595950057... (Karras et al. use 0.596)
_MP_SILU_GAIN = 0.5959500571790888


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_JEPA_NEURAL_COMPRESSION_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "jepa_neural_compression_oracle",
        "description": (
            "100% deterministic, zero-fabrication 360°-JEPA Latent Collapse Geometry, "
            "Lossless PPM Arithmetic-Coding Compressor, R3GAN2 Magnitude Normalizer, and "
            "CoGrow Plateau Refactorer Oracle (pure Python stdlib + NumPy; zero SciPy/SymPy, "
            "zero eval/exec, strict resource caps, guaranteed strict-finite JSON). Modes: "
            "`jepa_360_collapse_audit` (RankMe effective rank, centered RankMe, dimensional "
            "collapse ratio, Gaussian hyperspherical uniformity loss log E[exp(-2||z_i-z_j||^2)], "
            "vMF concentration, VICReg variance/covariance terms, and 360°-JEPA hyperspherical "
            "whitening/de-collapse proving RankMe restoration), "
            "`arithmetic_coding_compress` (exact 32-bit integer lossless arithmetic/range coding "
            "with adaptive order-0/1/2 PPM-C probability model, 100% bit-exact roundtrip "
            "verification, empirical Shannon H0/H1/H2, and cross-entropy perplexity compression ratio), "
            "`r3gan2_magnitude_audit` (R3GAN2/EDM2 magnitude-preserving weight & activation "
            "normalization, critic/verifier score inflation & drift detection, and exact "
            "magnitude-preserving projection with unit-norm & unit-variance stability), "
            "`cogrow_plateau_refactor` (CoGrow tie-corrected Mann-Kendall + sliding-window "
            "improvement slope plateau detection, causal DAG bottleneck attribution, and "
            "verified refactored skill-hierarchy plan with minimum-variance bottleneck isolation)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "jepa_360_collapse_audit",
                        "arithmetic_coding_compress",
                        "r3gan2_magnitude_audit",
                        "cogrow_plateau_refactor",
                    ],
                    "description": "Oracle domain mode to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. Supports direct data inputs "
                        "(`embeddings`/`Z`, `text`/`data_bytes`/`data_hex`, `scores`/`weights`, "
                        "`nodes`/`edges`) or deterministic built-in `preset` benchmarks."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

JEPA_NEURAL_COMPRESSION_ORACLE_TOOL_SCHEMA = OPENAI_JEPA_NEURAL_COMPRESSION_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Input Validation & Strict Finite JSON Helpers
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[:MAX_ERROR_CHARS] + "..."
    return clean


def _check_input_structure(obj: Any, *, max_depth: int = MAX_INPUT_DEPTH, max_nodes: int = MAX_INPUT_NODES) -> None:
    """Iteratively validate container depth and total node count to defeat nesting/memory bombs."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen_nodes = 0
    while stack:
        cur, depth = stack.pop()
        seen_nodes += 1
        if seen_nodes > max_nodes:
            raise ValueError(f"Input payload exceeds maximum element budget ({max_nodes})")
        if depth > max_depth:
            raise ValueError(f"Input nesting depth exceeds safety bound ({max_depth})")
        if isinstance(cur, dict):
            for k, v in cur.items():
                if isinstance(k, str) and len(k) > MAX_STRING_LEN:
                    raise ValueError(f"Input dictionary key exceeds maximum length ({MAX_STRING_LEN})")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
        elif isinstance(cur, str):
            if len(cur.encode("utf-8", errors="ignore")) > MAX_TEXT_PAYLOAD_BYTES:
                raise ValueError(f"Input string exceeds maximum payload size ({MAX_TEXT_PAYLOAD_BYTES} bytes)")


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert NumPy/Python values into strictly finite JSON-native primitives."""
    if _depth > 24:
        raise ValueError("Output nesting depth exceeded safety bound")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value detected: {val!r}")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > MAX_SERIALIZE_ELEMENTS:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strict finite JSON serializability (`allow_nan=False`) on EVERY return path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict solver result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        if isinstance(v, (str, bool, int)):
            payload[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            payload[k] = v
    return _finalize_result(payload)


def _as_str(val: Any, name: str, *, default: str | None = None, max_len: int = MAX_STRING_LEN) -> str:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required string parameter '{name}'")
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    if len(val) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum string length ({max_len})")
    return val.strip()


def _as_bool(val: Any, name: str, *, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")


def _as_int(
    val: Any,
    name: str,
    *,
    default: int | None = None,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required integer parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be an integer, not bool")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ValueError(f"Parameter '{name}' must be an exact finite integer")
        iv = int(fv)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}' exceeds resource cap <= {max_val}, got {iv}")
    return iv


def _as_float(
    val: Any,
    name: str,
    *,
    default: float | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a finite number, not bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite (got {val!r})")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"Parameter '{name}' must be strictly > 0, got {fv}")
    if non_negative and fv < 0.0:
        raise ValueError(f"Parameter '{name}' must be >= 0, got {fv}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _pick(params: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in params and params[key] is not None:
            return params[key]
    return default


def _as_float_vector(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_STREAM_LEN,
    max_abs: float = 1e12,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a list of finite numbers")
    n = len(val)
    if n < min_len or n > max_len:
        raise ValueError(f"Parameter '{name}' length must be in [{min_len}, {max_len}], got {n}")
    out = np.empty(n, dtype=np.float64)
    for i, item in enumerate(val):
        out[i] = _as_float(item, f"{name}[{i}]", min_val=-max_abs, max_val=max_abs)
    return out


def _as_float_matrix(
    val: Any,
    name: str,
    *,
    min_rows: int = 2,
    max_rows: int = MAX_EMBED_N,
    min_cols: int = 2,
    max_cols: int = MAX_EMBED_D,
    max_abs: float = 1e12,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a 2D list of finite numbers")
    nrows = len(val)
    if nrows < min_rows or nrows > max_rows:
        raise ValueError(f"Parameter '{name}' row count must be in [{min_rows}, {max_rows}], got {nrows}")
    first = val[0]
    if not isinstance(first, (list, tuple)):
        raise ValueError(f"Parameter '{name}' rows must be lists of finite numbers")
    ncols = len(first)
    if ncols < min_cols or ncols > max_cols:
        raise ValueError(f"Parameter '{name}' column count must be in [{min_cols}, {max_cols}], got {ncols}")
    mat = np.empty((nrows, ncols), dtype=np.float64)
    for r, row in enumerate(val):
        if not isinstance(row, (list, tuple)) or len(row) != ncols:
            raise ValueError(f"Parameter '{name}' row {r} must be a list of length {ncols}")
        for c, item in enumerate(row):
            mat[r, c] = _as_float(item, f"{name}[{r}][{c}]", min_val=-max_abs, max_val=max_abs)
    return mat


def _validate_common_hazard_keys(params: dict[str, Any]) -> None:
    """Reject hostile fuzzer resource/type-confusion keys fail-closed across all modes."""
    _check_input_structure(params)
    for key, cap in (
        ("n", MAX_STREAM_LEN),
        ("N", MAX_STREAM_LEN),
        ("dim", MAX_EMBED_D),
        ("n_samples", MAX_EMBED_N),
        ("steps", MAX_STREAM_LEN),
        ("max_iters", MAX_STREAM_LEN),
        ("k", MAX_EMBED_D),
        ("top_k", MAX_EMBED_D),
        ("max_chars", MAX_TEXT_PAYLOAD_BYTES),
    ):
        if key in params and params[key] is not None:
            _as_int(params[key], key, min_val=1, max_val=cap)
    for fkey in ("dt", "timeout", "timeout_sec", "tolerance", "threshold", "eps"):
        if fkey in params and params[fkey] is not None:
            _as_float(params[fkey], fkey, strictly_positive=True, max_val=1e6)
    if "op" in params and params["op"] is not None:
        _as_str(params["op"], "op")


def _normal_upper_quantile(alpha: float) -> float:
    """Exact inverse upper-tail standard normal quantile z_{1-alpha} via pure-stdlib bisection."""
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must be strictly in (0, 0.5), got {alpha}")
    lo, hi = 0.0, 10.0
    sqrt2 = math.sqrt(2.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        tail = 0.5 * math.erfc(mid / sqrt2)
        if tail > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ===========================================================================
# MODE 1: 360°-JEPA Latent Collapse Geometry & Hyperspherical De-Collapse
# ===========================================================================
def _exact_rankme(singular_values: np.ndarray, eps: float = 1e-12) -> float:
    """Exact RankMe effective rank: exp(-sum_i p_i log p_i), p_i = sigma_i / sum(sigma)."""
    s = np.asarray(singular_values, dtype=np.float64)
    s = s[s > 0.0]
    total = float(np.sum(s))
    if s.size == 0 or total <= eps:
        return 0.0
    p = s / total
    p = p[p > 0.0]
    entropy = -float(np.sum(p * np.log(p)))
    return float(math.exp(entropy))


def _participation_ratio(singular_values: np.ndarray, eps: float = 1e-30) -> float:
    """Exact spectral participation ratio: (sum sigma_i^2)^2 / sum sigma_i^4."""
    s2 = np.asarray(singular_values, dtype=np.float64) ** 2
    num = float(np.sum(s2)) ** 2
    den = float(np.sum(s2 * s2))
    if den <= eps:
        return 0.0
    return float(num / den)


def _compute_embedding_geometry(
    Z: np.ndarray,
    *,
    t_uniformity: float = 2.0,
    vicreg_gamma: float = 1.0,
    eps: float = 1e-12,
    z_view2: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact RankMe, hyperspherical uniformity, vMF, and VICReg diagnostics."""
    n, d = Z.shape
    max_rank = min(n, d)
    max_centered_rank = min(n - 1, d)

    # Uncentered SVD for standard RankMe(Z)
    sv_raw = np.linalg.svd(Z, full_matrices=False, compute_uv=False)
    rankme = _exact_rankme(sv_raw, eps=eps)
    norm_rankme = float(rankme / max_rank) if max_rank > 0 else 0.0
    pr_raw = _participation_ratio(sv_raw)

    # Centered SVD and exact sample covariance Sigma = (1 / (N - 1)) Z_c^T Z_c
    mean_vec = np.mean(Z, axis=0)
    Z_c = Z - mean_vec
    sv_centered = np.linalg.svd(Z_c, full_matrices=False, compute_uv=False)
    centered_rankme = _exact_rankme(sv_centered, eps=eps)
    norm_centered_rankme = float(centered_rankme / max_centered_rank) if max_centered_rank > 0 else 0.0

    cov = (Z_c.T @ Z_c) / float(n - 1)
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    eigvals = np.maximum(eigvals, 0.0)
    trace_cov = float(np.sum(eigvals))
    if trace_cov <= 1e-15:
        active_dim_count = 0
    else:
        mean_eig = trace_cov / float(d)
        active_dim_count = int(np.sum(eigvals > 1e-3 * mean_eig))
    dimensional_collapse_ratio = float(1.0 - (active_dim_count / float(d)))
    rankme_collapse_ratio = float(max(0.0, min(1.0, 1.0 - norm_rankme)))

    sv_max = float(sv_raw[0]) if sv_raw.size > 0 else 0.0
    sv_min = float(sv_raw[-1]) if sv_raw.size > 0 else 0.0
    isotropy_ratio = float(sv_min / sv_max) if sv_max > eps else 0.0
    numerical_rank = int(np.sum(sv_raw > max(n, d) * 1e-6 * sv_max)) if sv_max > eps else 0

    # Hyperspherical projection onto S^(D-1)
    row_norms = np.linalg.norm(Z, axis=1)
    zero_norm_rows = int(np.sum(row_norms <= eps))
    safe_norms = np.where(row_norms > eps, row_norms, 1.0)
    Z_unit = np.where((row_norms > eps)[:, None], Z / safe_norms[:, None], 0.0)

    # Exact Wang-Isola Gaussian hyperspherical uniformity loss:
    # L_unif(t) = log E_{i != j}[exp(-t ||z_i - z_j||^2)]
    gram = Z_unit @ Z_unit.T
    sq_norms = np.sum(Z_unit * Z_unit, axis=1)
    sq_dists = np.maximum(0.0, sq_norms[:, None] + sq_norms[None, :] - 2.0 * gram)
    off_mask = ~np.eye(n, dtype=bool)
    off_dists = sq_dists[off_mask]
    scaled = -t_uniformity * off_dists
    max_scaled = float(np.max(scaled))
    uniformity_loss = float(max_scaled + math.log(float(np.mean(np.exp(scaled - max_scaled)))))

    # von Mises-Fisher (vMF) spherical concentration & 360° angular coverage diagnostics
    mean_resultant_vec = np.mean(Z_unit, axis=0)
    r_bar = float(min(1.0, max(0.0, float(np.linalg.norm(mean_resultant_vec)))))
    # Banerjee et al. (2005) MLE approximation for vMF concentration kappa
    denom_vmf = max(1.0 - r_bar * r_bar, 1e-9)
    vmf_kappa = float(r_bar * (float(d) - r_bar * r_bar) / denom_vmf)
    rayleigh_stat = float(n * d * r_bar * r_bar)
    off_cos = gram[off_mask]
    mean_pairwise_cosine = float(np.mean(off_cos))
    min_pairwise_cosine = float(np.min(off_cos))
    max_pairwise_cosine = float(np.max(off_cos))

    # VICReg variance & covariance terms
    var_per_dim = np.maximum(0.0, np.diag(cov))
    std_per_dim = np.sqrt(var_per_dim + eps)
    vicreg_var_loss = float(np.mean(np.maximum(0.0, vicreg_gamma - std_per_dim)))
    off_cov = cov - np.diag(np.diag(cov))
    vicreg_cov_loss = float(np.sum(off_cov * off_cov) / float(d))

    metrics: dict[str, Any] = {
        "n_samples": n,
        "dim": d,
        "max_possible_rank": max_rank,
        "rankme": rankme,
        "normalized_rankme": norm_rankme,
        "centered_rankme": centered_rankme,
        "normalized_centered_rankme": norm_centered_rankme,
        "participation_ratio": pr_raw,
        "numerical_rank": numerical_rank,
        "active_dim_count": active_dim_count,
        "dimensional_collapse_ratio": dimensional_collapse_ratio,
        "rankme_collapse_ratio": rankme_collapse_ratio,
        "isotropy_ratio": isotropy_ratio,
        "top_singular_values": [float(v) for v in sv_raw[: min(8, sv_raw.size)]],
        "zero_norm_rows": zero_norm_rows,
        "row_norm_mean": float(np.mean(row_norms)),
        "row_norm_std": float(np.std(row_norms)),
        "hyperspherical_uniformity_loss": uniformity_loss,
        "t_uniformity": t_uniformity,
        "vmf_mean_resultant_length": r_bar,
        "vmf_concentration_kappa_mle": vmf_kappa,
        "rayleigh_uniformity_stat": rayleigh_stat,
        "mean_pairwise_cosine": mean_pairwise_cosine,
        "min_pairwise_cosine": min_pairwise_cosine,
        "max_pairwise_cosine": max_pairwise_cosine,
        "vicreg_variance_loss": vicreg_var_loss,
        "vicreg_covariance_loss": vicreg_cov_loss,
        "vicreg_gamma": vicreg_gamma,
        "mean_feature_std": float(np.mean(std_per_dim)),
        "min_feature_std": float(np.min(std_per_dim)),
        "max_feature_std": float(np.max(std_per_dim)),
        "covariance_trace": trace_cov,
    }

    if z_view2 is not None:
        n2_norms = np.linalg.norm(z_view2, axis=1)
        safe2 = np.where(n2_norms > eps, n2_norms, 1.0)
        z2_unit = np.where((n2_norms > eps)[:, None], z_view2 / safe2[:, None], 0.0)
        align_loss = float(np.mean(np.sum((Z_unit - z2_unit) ** 2, axis=1)))
        invariance_mse = float(np.mean(np.sum((Z - z_view2) ** 2, axis=1)))
        metrics["wang_isola_alignment_loss"] = align_loss
        metrics["vicreg_invariance_mse"] = invariance_mse

    return metrics


def _mgs_orthonormal_columns(
    seed_cols: list[np.ndarray],
    target_k: int,
    dim_rows: int,
    rng: np.random.Generator,
    *,
    orthogonal_to_ones: bool = False,
    allow_completion: bool = True,
) -> tuple[np.ndarray, int]:
    """Build exact orthonormal columns via 2-pass Modified Gram-Schmidt with optional deterministic completion."""
    basis: list[np.ndarray] = []
    ones_unit = np.full(dim_rows, 1.0 / math.sqrt(float(dim_rows)), dtype=np.float64)

    def _project_and_accept(vec: np.ndarray) -> bool:
        v = np.array(vec, dtype=np.float64, copy=True)
        for _ in range(2):
            if orthogonal_to_ones:
                v = v - float(np.dot(ones_unit, v)) * ones_unit
            for b in basis:
                v = v - float(np.dot(b, v)) * b
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-10:
            basis.append(v / nrm)
            return True
        return False

    for col in seed_cols:
        if len(basis) >= target_k:
            break
        _project_and_accept(col)

    reseeded = 0
    if allow_completion:
        # Deterministic orthogonal completion for strictly collapsed / dead nullspace directions
        attempt = 0
        max_attempts = max(64, target_k * 16)
        while len(basis) < target_k and attempt < max_attempts:
            cand = rng.standard_normal(dim_rows)
            if _project_and_accept(cand):
                reseeded += 1
            attempt += 1

        # Fallback canonical basis scan if random draws ever struggled on tiny dims
        if len(basis) < target_k:
            for idx in range(dim_rows):
                if len(basis) >= target_k:
                    break
                e_vec = np.zeros(dim_rows, dtype=np.float64)
                e_vec[idx] = 1.0
                if _project_and_accept(e_vec):
                    reseeded += 1

    if not basis:
        return np.zeros((dim_rows, 0), dtype=np.float64), 0
    return np.column_stack(basis), reseeded


def _jepa_360_hyperspherical_whiten(
    Z: np.ndarray,
    *,
    sphere_iters: int = 6,
    allow_nullspace_completion: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply exact ZCA-polar whitening + iterative 360°-JEPA hyperspherical de-collapse.

    Returns:
      - Z_zca: exact zero-mean unit-covariance ZCA-polar whitened representation (Cov = I_D when N > D)
      - Z_sphere: exact 360°-JEPA unit-hypersphere de-collapsed representation (||z_i||_2 = 1)
      - info: diagnostic metadata (active_subspace_rank, reseeded_dead_dims, sphere_norm_max_error)
    """
    n, d = Z.shape
    k_eff = min(n - 1, d)
    rng = np.random.default_rng(seed + 1337)

    Z_c = Z - np.mean(Z, axis=0)
    U, S, Vt = np.linalg.svd(Z_c, full_matrices=False)
    s_max = float(S[0]) if S.size > 0 else 0.0
    tol = max(1e-10 * s_max, 1e-12)
    active_r = int(np.sum(S[:k_eff] > tol)) if s_max > 1e-12 else 0

    seed_u = [U[:, i] for i in range(active_r)]
    seed_v = [Vt[i, :] for i in range(active_r)]

    target_k = k_eff if allow_nullspace_completion else active_r
    U_orth, reseeded_u = _mgs_orthonormal_columns(
        seed_u, target_k, n, rng, orthogonal_to_ones=True, allow_completion=allow_nullspace_completion
    )
    actual_k = U_orth.shape[1]
    V_orth, _ = _mgs_orthonormal_columns(
        seed_v, actual_k, d, rng, orthogonal_to_ones=False, allow_completion=allow_nullspace_completion
    )
    actual_k = min(U_orth.shape[1], V_orth.shape[1])
    if actual_k == 0:
        zeros = np.zeros_like(Z, dtype=np.float64)
        return zeros, zeros, {
            "target_centered_rank": k_eff,
            "active_subspace_rank": 0,
            "reseeded_dead_dims": 0,
            "sphere_iters": sphere_iters,
            "sphere_norm_max_error": 1.0,
            "zca_mean_abs_max": 0.0,
        }
    U_orth = U_orth[:, :actual_k]
    V_orth = V_orth[:, :actual_k]

    # Exact ZCA-polar whitened matrix: zero mean, Cov = V_orth V_orth^T (= I_D when N > D and actual_k == D)
    Z_zca = math.sqrt(float(n - 1)) * (U_orth @ V_orth.T)

    # Iterative 360°-JEPA alternating hyperspherical projection & centered polar re-whitening
    Y = Z_zca.copy()
    for it in range(sphere_iters):
        norms = np.linalg.norm(Y, axis=1)
        # Handle any accidental near-zero row deterministically
        bad_rows = norms <= 1e-12
        if np.any(bad_rows):
            for idx in np.where(bad_rows)[0]:
                v = rng.standard_normal(d)
                Y[idx] = v / max(float(np.linalg.norm(v)), 1e-12)
            norms = np.linalg.norm(Y, axis=1)
        Y = Y / norms[:, None]

        if it < sphere_iters - 1 and actual_k >= 2:
            # Center to eliminate residual vMF mean-resultant cone bias, then polar-rewhiten
            Yc = Y - np.mean(Y, axis=0)
            Uy, Sy, Vty = np.linalg.svd(Yc, full_matrices=False)
            ky = min(actual_k, int(np.sum(Sy > 1e-12)))
            if ky >= 2:
                Y = Uy[:, :ky] @ Vty[:ky, :]

    # Final exact projection onto unit hypersphere S^(D-1)
    final_norms = np.linalg.norm(Y, axis=1)
    Z_sphere = Y / np.maximum(final_norms[:, None], 1e-12)
    sphere_norm_err = float(np.max(np.abs(np.linalg.norm(Z_sphere, axis=1) - 1.0)))

    info = {
        "target_centered_rank": k_eff,
        "active_subspace_rank": active_r,
        "reseeded_dead_dims": int(reseeded_u),
        "sphere_iters": sphere_iters,
        "sphere_norm_max_error": sphere_norm_err,
        "zca_mean_abs_max": float(np.max(np.abs(np.mean(Z_zca, axis=0)))),
    }
    return Z_zca, Z_sphere, info


def _generate_jepa_preset(
    preset: str, n_samples: int, dim: int, active_rank: int, noise_std: float, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if preset == "rank1_collapsed":
        u = rng.standard_normal(dim)
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        coeffs = 1.0 + 0.25 * rng.standard_normal((n_samples, 1))
        Z = coeffs * u[None, :]
        if noise_std > 0.0:
            Z = Z + noise_std * rng.standard_normal((n_samples, dim))
        return Z
    if preset == "subspace_collapsed":
        r = max(1, min(active_rank, dim - 1, n_samples - 1))
        Q, _ = np.linalg.qr(rng.standard_normal((dim, r)))
        A = rng.standard_normal((n_samples, r))
        Z = A @ Q.T
        if noise_std > 0.0:
            Z = Z + noise_std * rng.standard_normal((n_samples, dim))
        return Z
    if preset == "hemisphere_collapsed":
        # Embeddings concentrated inside a narrow spherical cone (high vMF kappa)
        axis = np.zeros(dim, dtype=np.float64)
        axis[0] = 1.0
        Z = axis[None, :] + 0.08 * rng.standard_normal((n_samples, dim))
        Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        return Z
    if preset == "anisotropic_gaussian":
        scales = np.geomspace(10.0, 1e-3, dim)
        return rng.standard_normal((n_samples, dim)) * scales[None, :]
    if preset == "isotropic_sphere":
        # Exact balanced isotropic points on S^(D-1) via centered Gaussian + spherical projection
        G = rng.standard_normal((n_samples, dim))
        G = G - np.mean(G, axis=0)
        return G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
    raise ValueError(
        f"Unknown jepa_360_collapse_audit preset '{preset}'; expected one of: "
        "rank1_collapsed, subspace_collapsed, hemisphere_collapsed, anisotropic_gaussian, isotropic_sphere"
    )


def solve_jepa_360_collapse_audit(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)

    raw_Z = _pick(params, "embeddings", "Z", "z")
    t_unif = _as_float(params.get("t_uniformity"), "t_uniformity", default=2.0, strictly_positive=True, max_val=20.0)
    vicreg_gamma = _as_float(
        params.get("vicreg_gamma"), "vicreg_gamma", default=1.0, strictly_positive=True, max_val=100.0
    )
    sphere_iters = _as_int(params.get("sphere_iters"), "sphere_iters", default=6, min_val=1, max_val=MAX_SPHERE_ITERS)
    collapse_threshold = _as_float(
        params.get("collapse_threshold"), "collapse_threshold", default=0.35, min_val=0.01, max_val=0.99
    )
    allow_nullspace = _as_bool(params.get("allow_nullspace_completion"), "allow_nullspace_completion", default=True)
    return_decollapsed = _as_bool(params.get("return_decollapsed"), "return_decollapsed", default=False)
    seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)

    source = "user_matrix"
    preset_used: str | None = None
    if raw_Z is not None:
        Z = _as_float_matrix(
            raw_Z, "embeddings", min_rows=MIN_EMBED_N, max_rows=MAX_EMBED_N, min_cols=MIN_EMBED_D, max_cols=MAX_EMBED_D
        )
    else:
        source = "preset"
        preset_used = _as_str(params.get("preset"), "preset", default="rank1_collapsed").lower()
        n_samples = _as_int(
            params.get("n_samples"), "n_samples", default=64, min_val=MIN_EMBED_N, max_val=MAX_EMBED_N
        )
        dim = _as_int(params.get("dim"), "dim", default=16, min_val=MIN_EMBED_D, max_val=MAX_EMBED_D)
        active_rank = _as_int(params.get("active_rank"), "active_rank", default=min(3, dim), min_val=1, max_val=dim)
        noise_std = _as_float(params.get("noise_std"), "noise_std", default=1e-4, non_negative=True, max_val=10.0)
        Z = _generate_jepa_preset(preset_used, n_samples, dim, active_rank, noise_std, seed)

    z_view2_raw = _pick(params, "z_view2", "embeddings_view2", "Z_view2")
    z_view2: np.ndarray | None = None
    if z_view2_raw is not None:
        z_view2 = _as_float_matrix(
            z_view2_raw,
            "z_view2",
            min_rows=Z.shape[0],
            max_rows=Z.shape[0],
            min_cols=Z.shape[1],
            max_cols=Z.shape[1],
        )

    raw_metrics = _compute_embedding_geometry(
        Z, t_uniformity=t_unif, vicreg_gamma=vicreg_gamma, z_view2=z_view2
    )

    # Diagnose collapse severity
    norm_rm = raw_metrics["normalized_rankme"]
    dim_col = raw_metrics["dimensional_collapse_ratio"]
    r_bar = raw_metrics["vmf_mean_resultant_length"]
    collapsed = bool(norm_rm < collapse_threshold or dim_col > 0.5 or r_bar > 0.65)
    if norm_rm < 0.20 or dim_col >= 0.75 or r_bar >= 0.85:
        severity = "severe_collapse"
    elif collapsed:
        severity = "moderate_collapse"
    elif norm_rm < 0.70 or r_bar > 0.35:
        severity = "mild_anisotropy"
    else:
        severity = "healthy_isotropic"

    # Apply exact 360°-JEPA hyperspherical whitening & de-collapse
    Z_zca, Z_sphere, whiten_info = _jepa_360_hyperspherical_whiten(
        Z, sphere_iters=sphere_iters, allow_nullspace_completion=allow_nullspace, seed=seed
    )
    zca_metrics = _compute_embedding_geometry(Z_zca, t_uniformity=t_unif, vicreg_gamma=vicreg_gamma)
    sphere_metrics = _compute_embedding_geometry(Z_sphere, t_uniformity=t_unif, vicreg_gamma=vicreg_gamma)
    # Radius-sqrt(D) variance-matched 360° sphere (per-feature std ~ 1.0, exact unit hypersphere geometry)
    Z_sphere_unit_var = math.sqrt(float(Z.shape[1])) * Z_sphere
    sphere_unit_var_metrics = _compute_embedding_geometry(
        Z_sphere_unit_var, t_uniformity=t_unif, vicreg_gamma=vicreg_gamma
    )

    max_centered = float(min(Z.shape[0] - 1, Z.shape[1]))
    rankme_gain = float(sphere_metrics["rankme"] - raw_metrics["rankme"])
    rankme_restoration_ratio = float(sphere_metrics["rankme"] / max(raw_metrics["rankme"], 1e-12))
    uniformity_improvement = float(
        raw_metrics["hyperspherical_uniformity_loss"] - sphere_metrics["hyperspherical_uniformity_loss"]
    )
    vmf_r_reduction = float(raw_metrics["vmf_mean_resultant_length"] - sphere_metrics["vmf_mean_resultant_length"])

    target_min_rankme = (
        0.85 * max_centered
        if allow_nullspace
        else 0.85 * float(whiten_info["active_subspace_rank"])
    )
    cov_check_ok = (
        Z.shape[0] <= Z.shape[1]
        or (not allow_nullspace and whiten_info["active_subspace_rank"] < Z.shape[1])
        or zca_metrics["vicreg_covariance_loss"] < 1e-10
    )
    rankme_monotonic_ok = (
        sphere_metrics["centered_rankme"] >= raw_metrics["centered_rankme"] - 1e-6
        and (
            sphere_metrics["rankme"] >= raw_metrics["rankme"] - 1e-6
            or Z.shape[0] <= Z.shape[1]
            or not collapsed
        )
    )
    restoration_verified = bool(
        whiten_info["sphere_norm_max_error"] < 1e-10
        and sphere_metrics["rankme"] >= max(1.0, target_min_rankme) - 1e-9
        and cov_check_ok
        and rankme_monotonic_ok
        and (
            uniformity_improvement >= -0.05
            or sphere_metrics["hyperspherical_uniformity_loss"] < raw_metrics["hyperspherical_uniformity_loss"]
        )
    )

    out: dict[str, Any] = {
        "ok": True,
        "mode": "jepa_360_collapse_audit",
        "source": source,
        "preset": preset_used,
        "shape": [int(Z.shape[0]), int(Z.shape[1])],
        "collapse_detected": collapsed,
        "collapse_severity": severity,
        "raw_metrics": raw_metrics,
        "whitening_info": whiten_info,
        "zca_whitened_metrics": {
            "rankme": zca_metrics["rankme"],
            "normalized_rankme": zca_metrics["normalized_rankme"],
            "centered_rankme": zca_metrics["centered_rankme"],
            "dimensional_collapse_ratio": zca_metrics["dimensional_collapse_ratio"],
            "vicreg_variance_loss": zca_metrics["vicreg_variance_loss"],
            "vicreg_covariance_loss": zca_metrics["vicreg_covariance_loss"],
            "hyperspherical_uniformity_loss": zca_metrics["hyperspherical_uniformity_loss"],
        },
        "decollapsed_360_sphere_metrics": sphere_metrics,
        "decollapsed_360_unit_var_vicreg": {
            "vicreg_variance_loss": sphere_unit_var_metrics["vicreg_variance_loss"],
            "vicreg_covariance_loss": sphere_unit_var_metrics["vicreg_covariance_loss"],
            "mean_feature_std": sphere_unit_var_metrics["mean_feature_std"],
        },
        "rankme_before": raw_metrics["rankme"],
        "rankme_after": sphere_metrics["rankme"],
        "rankme_gain": rankme_gain,
        "rankme_restoration_ratio": rankme_restoration_ratio,
        "uniformity_loss_before": raw_metrics["hyperspherical_uniformity_loss"],
        "uniformity_loss_after": sphere_metrics["hyperspherical_uniformity_loss"],
        "uniformity_improvement": uniformity_improvement,
        "vmf_r_before": raw_metrics["vmf_mean_resultant_length"],
        "vmf_r_after": sphere_metrics["vmf_mean_resultant_length"],
        "vmf_r_reduction": vmf_r_reduction,
        "restoration_verified": restoration_verified,
        "verified": restoration_verified,
    }

    if return_decollapsed:
        if Z_sphere.size > 4096:
            return _fail("return_decollapsed=True refused when N*D > 4096 to keep JSON bounded")
        out["decollapsed_embeddings"] = Z_sphere.tolist()
        out["zca_whitened_embeddings"] = Z_zca.tolist()

    return out


# ===========================================================================
# MODE 2: Exact Integer Lossless Arithmetic Coding + Adaptive Order-k PPM-C
# ===========================================================================
class _BitWriter:
    """Exact MSB-first bit stream packer into bytes."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._cur_byte = 0
        self._num_bits = 0
        self.total_bits = 0

    def write_bit(self, bit: int) -> None:
        self._cur_byte = (self._cur_byte << 1) | (bit & 1)
        self._num_bits += 1
        self.total_bits += 1
        if self._num_bits == 8:
            self._buf.append(self._cur_byte)
            self._cur_byte = 0
            self._num_bits = 0

    def finish(self) -> bytes:
        if self._num_bits > 0:
            self._buf.append(self._cur_byte << (8 - self._num_bits))
            self._cur_byte = 0
            self._num_bits = 0
        return bytes(self._buf)


class _BitReader:
    """Exact MSB-first bit stream reader with zero-padding past EOF."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._byte_idx = 0
        self._bit_mask = 0
        self._cur_byte = 0

    def read_bit(self) -> int:
        if self._bit_mask == 0:
            if self._byte_idx < len(self._data):
                self._cur_byte = self._data[self._byte_idx]
                self._byte_idx += 1
            else:
                self._cur_byte = 0
            self._bit_mask = 0x80
        bit = 1 if (self._cur_byte & self._bit_mask) else 0
        self._bit_mask >>= 1
        return bit


class _ExactArithmeticEncoder:
    """Exact 32-bit integer arithmetic encoder with E1/E2/E3 renormalization."""

    def __init__(self) -> None:
        self._writer = _BitWriter()
        self._low = 0
        self._high = _AC_MASK
        self._underflow = 0

    def _emit_bit_plus_follow(self, bit: int) -> None:
        self._writer.write_bit(bit)
        opp = bit ^ 1
        while self._underflow > 0:
            self._writer.write_bit(opp)
            self._underflow -= 1

    def encode_interval(self, cum_low: int, cum_high: int, total: int) -> None:
        if not (0 <= cum_low < cum_high <= total <= _AC_MAX_TOTAL):
            raise ValueError(f"Invalid arithmetic coding interval [{cum_low}, {cum_high}) / {total}")
        span = self._high - self._low + 1
        new_low = self._low + (span * cum_low) // total
        new_high = self._low + (span * cum_high) // total - 1
        self._low = new_low
        self._high = new_high

        # E1 / E2 shift when top bits match
        while ((self._low ^ self._high) & _AC_HALF_RANGE) == 0:
            bit = (self._low >> (_AC_STATE_BITS - 1)) & 1
            self._emit_bit_plus_follow(bit)
            self._low = (self._low << 1) & _AC_MASK
            self._high = ((self._high << 1) & _AC_MASK) | 1

        # E3 underflow when straddling midpoint [Q, 2Q) .. [2Q, 3Q)
        while (self._low & ~self._high & _AC_QUARTER_RANGE) != 0:
            self._underflow += 1
            self._low = (self._low - _AC_QUARTER_RANGE) << 1
            self._high = ((self._high - _AC_QUARTER_RANGE) << 1) | 1

    def finish(self) -> tuple[bytes, int]:
        # Exact Witten-Neal-Cleary minimal unambiguous termination
        self._underflow += 1
        if self._low < _AC_QUARTER_RANGE:
            self._emit_bit_plus_follow(0)
        else:
            self._emit_bit_plus_follow(1)
        exact_bits = self._writer.total_bits
        return self._writer.finish(), exact_bits


class _ExactArithmeticDecoder:
    """Exact 32-bit integer arithmetic decoder matching `_ExactArithmeticEncoder` bit-for-bit."""

    def __init__(self, data: bytes) -> None:
        self._reader = _BitReader(data)
        self._low = 0
        self._high = _AC_MASK
        code = 0
        for _ in range(_AC_STATE_BITS):
            code = (code << 1) | self._reader.read_bit()
        self._code = code

    def get_target_value(self, total: int) -> int:
        if not (1 <= total <= _AC_MAX_TOTAL):
            raise ValueError(f"Invalid decoder total frequency {total}")
        span = self._high - self._low + 1
        offset = self._code - self._low
        value = ((offset + 1) * total - 1) // span
        if value < 0:
            return 0
        if value >= total:
            return total - 1
        return value

    def consume_interval(self, cum_low: int, cum_high: int, total: int) -> None:
        if not (0 <= cum_low < cum_high <= total <= _AC_MAX_TOTAL):
            raise ValueError(f"Invalid decoder interval [{cum_low}, {cum_high}) / {total}")
        span = self._high - self._low + 1
        new_low = self._low + (span * cum_low) // total
        new_high = self._low + (span * cum_high) // total - 1
        self._low = new_low
        self._high = new_high

        while ((self._low ^ self._high) & _AC_HALF_RANGE) == 0:
            self._low = (self._low << 1) & _AC_MASK
            self._high = ((self._high << 1) & _AC_MASK) | 1
            self._code = ((self._code << 1) & _AC_MASK) | self._reader.read_bit()

        while (self._low & ~self._high & _AC_QUARTER_RANGE) != 0:
            self._low = (self._low - _AC_QUARTER_RANGE) << 1
            self._high = ((self._high - _AC_QUARTER_RANGE) << 1) | 1
            self._code = ((self._code - _AC_QUARTER_RANGE) << 1) | self._reader.read_bit()


class _AdaptivePPMCModel:
    """Adaptive Order-k (0, 1, or 2) PPM-C probability model with exclusion & count rescaling.

    Maintains identical online statistics on both encoder and decoder. Every symbol emission
    uses an exact normalized probability distribution over the remaining non-excluded symbols
    plus an explicit PPM-C escape symbol (weight = number of distinct active symbols in context),
    falling back through lower orders to a uniform Order-(-1) distribution over 257 symbols.
    """

    def __init__(self, order: int = 2) -> None:
        self.order = order
        self.tables: list[dict[tuple[int, ...], dict[int, int]]] = [{} for _ in range(order + 1)]
        self.totals: list[dict[tuple[int, ...], int]] = [{} for _ in range(order + 1)]
        self.history: list[int] = []

    def _active_items(self, d: int, ctx: tuple[int, ...], excluded: set[int]) -> list[tuple[int, int]]:
        tbl = self.tables[d].get(ctx)
        if not tbl:
            return []
        if not excluded:
            return sorted(tbl.items())
        return sorted((s, c) for s, c in tbl.items() if s not in excluded)

    def encode_symbol(self, enc: _ExactArithmeticEncoder, sym: int) -> float:
        """Encode `sym` into `enc` and return exact predictive self-information -log2(p_model(sym))."""
        excluded: set[int] = set()
        info_bits = 0.0
        max_d = min(self.order, len(self.history))

        for d in range(max_d, -1, -1):
            ctx = tuple(self.history[-d:]) if d > 0 else ()
            active = self._active_items(d, ctx, excluded)
            if not active:
                continue
            esc_weight = len(active)
            sym_total = sum(c for _, c in active)
            total = sym_total + esc_weight

            cum = 0
            found = False
            for s, cnt in active:
                if s == sym:
                    enc.encode_interval(cum, cum + cnt, total)
                    info_bits += -math.log2(cnt / float(total))
                    found = True
                    break
                cum += cnt
            if found:
                self._update(sym)
                return info_bits

            # Symbol unseen in this context: emit PPM-C escape and exclude seen symbols
            enc.encode_interval(sym_total, total, total)
            info_bits += -math.log2(esc_weight / float(total))
            for s, _ in active:
                excluded.add(s)

        # Order -1 fallback: uniform over all remaining symbols in [0, _AC_ALPHABET_SIZE)
        remaining = _AC_ALPHABET_SIZE - len(excluded)
        rank = 0
        for s in range(_AC_ALPHABET_SIZE):
            if s in excluded:
                continue
            if s == sym:
                enc.encode_interval(rank, rank + 1, remaining)
                info_bits += -math.log2(1.0 / float(remaining))
                self._update(sym)
                return info_bits
            rank += 1
        raise RuntimeError(f"Symbol {sym} could not be encoded in Order -1 fallback")

    def decode_symbol(self, dec: _ExactArithmeticDecoder) -> int:
        """Decode the next symbol from `dec` using the exact same adaptive PPM-C state."""
        excluded: set[int] = set()
        max_d = min(self.order, len(self.history))

        for d in range(max_d, -1, -1):
            ctx = tuple(self.history[-d:]) if d > 0 else ()
            active = self._active_items(d, ctx, excluded)
            if not active:
                continue
            esc_weight = len(active)
            sym_total = sum(c for _, c in active)
            total = sym_total + esc_weight
            target = dec.get_target_value(total)

            if target < sym_total:
                cum = 0
                for s, cnt in active:
                    if target < cum + cnt:
                        dec.consume_interval(cum, cum + cnt, total)
                        self._update(s)
                        return s
                    cum += cnt
            else:
                dec.consume_interval(sym_total, total, total)
                for s, _ in active:
                    excluded.add(s)

        # Order -1 fallback
        remaining = _AC_ALPHABET_SIZE - len(excluded)
        target = dec.get_target_value(remaining)
        rank = 0
        for s in range(_AC_ALPHABET_SIZE):
            if s in excluded:
                continue
            if rank == target:
                dec.consume_interval(rank, rank + 1, remaining)
                self._update(s)
                return s
            rank += 1
        raise RuntimeError("Arithmetic decoder failed in Order -1 fallback")

    def _update(self, sym: int) -> None:
        if sym == _AC_EOF_SYMBOL:
            return
        max_d = min(self.order, len(self.history))
        for d in range(max_d + 1):
            ctx = tuple(self.history[-d:]) if d > 0 else ()
            tbl = self.tables[d].get(ctx)
            if tbl is None:
                tbl = {}
                self.tables[d][ctx] = tbl
                self.totals[d][ctx] = 0
            tbl[sym] = tbl.get(sym, 0) + 1
            new_tot = self.totals[d][ctx] + 1
            if new_tot >= MAX_PPM_CTX_TOTAL:
                # Rescale counts to stay well under _AC_MAX_TOTAL and adapt smoothly
                rescaled_tot = 0
                for k in list(tbl.keys()):
                    nv = (tbl[k] + 1) >> 1
                    tbl[k] = nv
                    rescaled_tot += nv
                self.totals[d][ctx] = rescaled_tot
            else:
                self.totals[d][ctx] = new_tot

        if self.order > 0:
            self.history.append(sym)
            if len(self.history) > self.order:
                self.history.pop(0)


def _arithmetic_ppm_encode(raw: bytes, order: int = 2) -> tuple[bytes, int, float, float]:
    """Encode raw bytes with exact 32-bit arithmetic coding + adaptive order-k PPM-C."""
    enc = _ExactArithmeticEncoder()
    model = _AdaptivePPMCModel(order=order)
    data_ce_bits = 0.0
    for b in raw:
        data_ce_bits += model.encode_symbol(enc, b)
    eof_bits = model.encode_symbol(enc, _AC_EOF_SYMBOL)
    compressed, exact_bits = enc.finish()
    return compressed, exact_bits, data_ce_bits, eof_bits


def _arithmetic_ppm_decode(compressed: bytes, order: int = 2, max_output_bytes: int = MAX_CODEC_BYTES) -> bytes:
    """Decode compressed bytes back to exact original byte stream (fails closed on max_output_bytes)."""
    dec = _ExactArithmeticDecoder(compressed)
    model = _AdaptivePPMCModel(order=order)
    out = bytearray()
    while True:
        sym = model.decode_symbol(dec)
        if sym == _AC_EOF_SYMBOL:
            break
        if len(out) >= max_output_bytes:
            raise ValueError(
                f"Decoded stream exceeded max_output_bytes={max_output_bytes} without encountering EOF"
            )
        out.append(sym)
    return bytes(out)


def _empirical_shannon_entropies(raw: bytes) -> dict[str, float]:
    """Compute exact empirical Shannon entropies H_0 (unigram), H_1 (bigram), H_2 (trigram) in bits/byte."""
    n = len(raw)
    if n == 0:
        return {"H0_bpb": 0.0, "H1_bpb": 0.0, "H2_bpb": 0.0, "unique_bytes": 0}

    c0 = Counter(raw)
    h0 = -sum((cnt / n) * math.log2(cnt / n) for cnt in c0.values())

    if n < 2:
        return {"H0_bpb": float(h0), "H1_bpb": 0.0, "H2_bpb": 0.0, "unique_bytes": len(c0)}

    # Conditional entropy H(X_t | X_{t-1})
    ctx1_totals: Counter[int] = Counter()
    ctx1_pairs: Counter[tuple[int, int]] = Counter()
    for i in range(1, n):
        prev_b = raw[i - 1]
        cur_b = raw[i]
        ctx1_totals[prev_b] += 1
        ctx1_pairs[(prev_b, cur_b)] += 1
    n1 = float(n - 1)
    h1 = 0.0
    for (prev_b, _cur_b), cnt in ctx1_pairs.items():
        p_joint = cnt / n1
        p_cond = cnt / float(ctx1_totals[prev_b])
        h1 -= p_joint * math.log2(p_cond)

    if n < 3:
        return {"H0_bpb": float(h0), "H1_bpb": float(h1), "H2_bpb": 0.0, "unique_bytes": len(c0)}

    # Conditional entropy H(X_t | X_{t-2}, X_{t-1})
    ctx2_totals: Counter[tuple[int, int]] = Counter()
    ctx2_triples: Counter[tuple[int, int, int]] = Counter()
    for i in range(2, n):
        c2 = (raw[i - 2], raw[i - 1])
        ctx2_totals[c2] += 1
        ctx2_triples[(c2[0], c2[1], raw[i])] += 1
    n2 = float(n - 2)
    h2 = 0.0
    for (b0, b1, _b2), cnt in ctx2_triples.items():
        p_joint = cnt / n2
        p_cond = cnt / float(ctx2_totals[(b0, b1)])
        h2 -= p_joint * math.log2(p_cond)

    return {
        "H0_bpb": float(max(0.0, h0)),
        "H1_bpb": float(max(0.0, h1)),
        "H2_bpb": float(max(0.0, h2)),
        "unique_bytes": len(c0),
    }


def _generate_codec_preset(preset: str, preset_bytes: int, seed: int) -> bytes:
    if preset == "structured_code":
        block = (
            "def jepa_whiten_block(latents, eps=1e-12):\n"
            "    mean = latents.mean(axis=0, keepdims=True)\n"
            "    centered = latents - mean\n"
            "    u, s, vt = np.linalg.svd(centered, full_matrices=False)\n"
            "    whitened = (u @ vt) * math.sqrt(len(latents) - 1)\n"
            "    norms = np.linalg.norm(whitened, axis=1, keepdims=True)\n"
            "    return whitened / np.maximum(norms, eps)\n\n"
        )
        return (block * 4).encode("utf-8")
    if preset == "repetitive_log":
        lines = [
            f"[step={i:04d}] mode=jepa_360_audit status=VERIFIED rankme=15.980 uniformity=-3.812 ok=true\n"
            for i in range(24)
        ]
        return "".join(lines).encode("utf-8")
    if preset == "english_prose":
        para = (
            "Hyperspherical representation geometry prevents dimensional collapse by "
            "maximizing both effective rank and angular uniformity across the unit sphere. "
            "Adaptive arithmetic coding paired with partial matching probability models "
            "approaches the exact cross-entropy limit with zero lossless reconstruction error. "
        )
        return (para * 5).encode("utf-8")
    if preset == "random_bytes":
        rng = np.random.default_rng(seed)
        return bytes(int(v) for v in rng.integers(0, 256, size=preset_bytes))
    if preset == "constant_zeros":
        return bytes(preset_bytes)
    raise ValueError(
        f"Unknown arithmetic_coding_compress preset '{preset}'; expected one of: "
        "structured_code, repetitive_log, english_prose, random_bytes, constant_zeros"
    )


def solve_arithmetic_coding_compress(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)

    op = _as_str(params.get("op"), "op", default="roundtrip").lower()
    order = _as_int(params.get("order"), "order", default=2, min_val=0, max_val=MAX_PPM_ORDER)
    include_hex = _as_bool(params.get("include_compressed_hex"), "include_compressed_hex", default=True)

    if op == "decode":
        raw_hex = _as_str(params.get("compressed_hex"), "compressed_hex", max_len=MAX_CODEC_BYTES * 4)
        max_out = _as_int(
            params.get("max_output_bytes"), "max_output_bytes", default=MAX_CODEC_BYTES, min_val=1, max_val=MAX_CODEC_BYTES
        )
        try:
            comp_bytes = bytes.fromhex(raw_hex)
        except ValueError as exc:
            return _fail(f"Invalid hex string in 'compressed_hex': {exc}")
        if len(comp_bytes) == 0:
            return _fail("Parameter 'compressed_hex' must decode to at least 1 byte")
        if len(comp_bytes) > MAX_CODEC_BYTES * 2:
            return _fail(f"Compressed payload exceeds size cap ({MAX_CODEC_BYTES * 2} bytes)")

        decoded = _arithmetic_ppm_decode(comp_bytes, order=order, max_output_bytes=max_out)
        sha_dec = hashlib.sha256(decoded).hexdigest()
        expected_sha = params.get("expected_sha256")
        sha_ok = True
        if expected_sha is not None:
            exp_s = _as_str(expected_sha, "expected_sha256")
            sha_ok = sha_dec == exp_s.lower()
        decoded_text: str | None = None
        try:
            decoded_text = decoded.decode("utf-8")
        except UnicodeDecodeError:
            decoded_text = None

        return {
            "ok": True,
            "mode": "arithmetic_coding_compress",
            "op": "decode",
            "ppm_order": order,
            "compressed_bytes": len(comp_bytes),
            "decoded_bytes": len(decoded),
            "sha256_decoded": sha_dec,
            "expected_sha256_matched": sha_ok,
            "decoded_utf8": decoded_text,
            "decoded_hex": decoded.hex() if len(decoded) <= 4096 else None,
            "verified": sha_ok,
        }

    if op not in ("roundtrip", "encode"):
        return _fail(f"Unknown arithmetic_coding_compress op '{op}'; expected one of: roundtrip, encode, decode")

    # Resolve raw input byte stream
    raw_bytes: bytes
    source = "preset"
    preset_used: str | None = None
    if "text" in params and params["text"] is not None:
        if not isinstance(params["text"], str):
            return _fail(f"Parameter 'text' must be a string, got {type(params['text']).__name__}")
        raw_bytes = params["text"].encode("utf-8")
        if len(raw_bytes) > MAX_CODEC_BYTES:
            return _fail(f"Encoded UTF-8 'text' exceeds resource cap ({MAX_CODEC_BYTES} bytes)")
        source = "text"
    elif "data_bytes" in params and params["data_bytes"] is not None:
        db = params["data_bytes"]
        if not isinstance(db, (list, tuple)):
            return _fail("Parameter 'data_bytes' must be a list of byte integers in [0, 255]")
        if len(db) > MAX_CODEC_BYTES:
            return _fail(f"Parameter 'data_bytes' exceeds resource cap ({MAX_CODEC_BYTES} bytes)")
        arr = bytearray()
        for idx, b in enumerate(db):
            iv = _as_int(b, f"data_bytes[{idx}]", min_val=0, max_val=255)
            arr.append(iv)
        raw_bytes = bytes(arr)
        source = "data_bytes"
    elif "data_hex" in params and params["data_hex"] is not None:
        dh = _as_str(params["data_hex"], "data_hex", max_len=MAX_CODEC_BYTES * 2)
        try:
            raw_bytes = bytes.fromhex(dh)
        except ValueError as exc:
            return _fail(f"Invalid hex string in 'data_hex': {exc}")
        if len(raw_bytes) > MAX_CODEC_BYTES:
            return _fail(f"Decoded 'data_hex' exceeds resource cap ({MAX_CODEC_BYTES} bytes)")
        source = "data_hex"
    else:
        preset_used = _as_str(params.get("preset"), "preset", default="structured_code").lower()
        preset_bytes = _as_int(
            params.get("preset_bytes"), "preset_bytes", default=512, min_val=1, max_val=4096
        )
        seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)
        raw_bytes = _generate_codec_preset(preset_used, preset_bytes, seed)

    orig_len = len(raw_bytes)
    orig_bits = orig_len * 8
    sha_orig = hashlib.sha256(raw_bytes).hexdigest()

    compressed, encoded_bits, data_ce_bits, eof_bits = _arithmetic_ppm_encode(raw_bytes, order=order)
    comp_len = len(compressed)

    ent = _empirical_shannon_entropies(raw_bytes)
    total_ce_bits = data_ce_bits + eof_bits
    coding_overhead_bits = float(encoded_bits - total_ce_bits)

    if orig_len > 0:
        bits_per_byte = float(encoded_bits / float(orig_len))
        byte_aligned_bpb = float((comp_len * 8) / float(orig_len))
        compression_ratio = float(orig_len / float(max(comp_len, 1)))
        exact_bit_compression_ratio = float(orig_bits / float(max(encoded_bits, 1)))
        space_savings_pct = float(100.0 * (1.0 - (comp_len / float(orig_len))))
        ce_bpb = float(data_ce_bits / float(orig_len))
        model_perplexity = float(2.0 ** min(ce_bpb, 16.0))
        theoretical_ppl_ratio = float(8.0 / max(ce_bpb, 1e-9))
    else:
        bits_per_byte = 0.0
        byte_aligned_bpb = 0.0
        compression_ratio = 1.0
        exact_bit_compression_ratio = 1.0
        space_savings_pct = 0.0
        ce_bpb = 0.0
        model_perplexity = 1.0
        theoretical_ppl_ratio = 1.0

    result: dict[str, Any] = {
        "ok": True,
        "mode": "arithmetic_coding_compress",
        "op": op,
        "source": source,
        "preset": preset_used,
        "ppm_order": order,
        "original_bytes": orig_len,
        "original_bits": orig_bits,
        "compressed_bytes": comp_len,
        "encoded_bits": encoded_bits,
        "bits_per_byte": bits_per_byte,
        "byte_aligned_bits_per_byte": byte_aligned_bpb,
        "compression_ratio": compression_ratio,
        "exact_bit_compression_ratio": exact_bit_compression_ratio,
        "space_savings_pct": space_savings_pct,
        "shannon_H0_bpb": ent["H0_bpb"],
        "shannon_H1_bpb": ent["H1_bpb"],
        "shannon_H2_bpb": ent["H2_bpb"],
        "unique_byte_symbols": ent["unique_bytes"],
        "model_cross_entropy_bits": data_ce_bits,
        "eof_overhead_bits": eof_bits,
        "model_cross_entropy_bpb": ce_bpb,
        "model_perplexity": model_perplexity,
        "theoretical_perplexity_compression_ratio": theoretical_ppl_ratio,
        "coding_overhead_bits": coding_overhead_bits,
        "sha256_original": sha_orig,
    }

    if include_hex and comp_len <= 8192:
        result["compressed_hex"] = compressed.hex()

    if op == "roundtrip":
        decoded = _arithmetic_ppm_decode(compressed, order=order, max_output_bytes=max(orig_len + 16, 64))
        sha_dec = hashlib.sha256(decoded).hexdigest()
        exact_match = (decoded == raw_bytes) and (sha_dec == sha_orig)
        result["decoded_bytes"] = len(decoded)
        result["sha256_decoded"] = sha_dec
        result["roundtrip_exact"] = exact_match
        result["verified"] = bool(exact_match and coding_overhead_bits >= -1e-6)
    else:
        result["verified"] = bool(comp_len >= 1 and coding_overhead_bits >= -1e-6)

    return result


# ===========================================================================
# MODE 3: R3GAN2 / EDM2 Magnitude-Preserving Normalization & Critic Drift Audit
# ===========================================================================
def _ols_slope(y: np.ndarray) -> float:
    n = y.size
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    x_c = x - float(np.mean(x))
    denom = float(np.dot(x_c, x_c))
    if denom <= 1e-18:
        return 0.0
    return float(np.dot(x_c, y - float(np.mean(y))) / denom)


def _mp_silu(x: np.ndarray) -> np.ndarray:
    """Exact EDM2 / R3GAN2 magnitude-preserving SiLU activation: SiLU(x) / 0.59595..."""
    xc = np.clip(x, -60.0, 60.0)
    sig = 1.0 / (1.0 + np.exp(-xc))
    return (x * sig) / _MP_SILU_GAIN


def _mp_sum(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Exact EDM2 / R3GAN2 magnitude-preserving sum preserving unit second moment."""
    denom = math.sqrt((1.0 - t) ** 2 + t ** 2)
    return ((1.0 - t) * a + t * b) / denom


def _generate_r3gan2_preset(preset: str, length: int, channels: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64)

    if preset == "exploding_critic":
        # Exponentially exploding 1D critic score trajectory + unnormalized high-gain weights
        env = np.exp(0.05 * t)
        scores = env * (0.4 + rng.standard_normal(length))
        weights = rng.standard_normal((channels, channels)) * np.linspace(0.5, 12.0, channels)[:, None]
        return scores, weights
    if preset == "exploding_2d_activations":
        # 2D verifier activation matrix (T x C) exploding over steps & unbalanced across channels
        env = np.exp(0.045 * t)[:, None]
        ch_scale = np.geomspace(0.3, 8.0, channels)[None, :]
        scores = env * ch_scale * rng.standard_normal((length, channels))
        weights = rng.standard_normal((channels, channels)) * 4.5
        return scores, weights
    if preset == "drifting_verifier":
        # Severe positive score mean drift (reward hacking / critic inflation)
        scores = 0.15 * t + rng.standard_normal(length)
        weights = rng.standard_normal((channels, channels)) * 2.5
        return scores, weights
    if preset == "vanishing_critic":
        env = np.exp(-0.045 * t)
        scores = env * rng.standard_normal(length)
        weights = rng.standard_normal((channels, channels)) * 0.05
        return scores, weights
    if preset == "stable_unit_stream":
        scores = rng.standard_normal((length, channels))
        scores = scores / np.maximum(np.sqrt(np.mean(scores * scores, axis=1, keepdims=True)), 1e-12)
        w = rng.standard_normal((channels, channels))
        w = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)
        return scores, w
    raise ValueError(
        f"Unknown r3gan2_magnitude_audit preset '{preset}'; expected one of: "
        "exploding_critic, exploding_2d_activations, drifting_verifier, vanishing_critic, stable_unit_stream"
    )


def _causal_ema_mp_normalize_1d(s: np.ndarray, beta: float, eps: float = 1e-8) -> np.ndarray:
    """Causal online EMA zero-mean unit-variance magnitude-preserving normalizer for 1D critic streams."""
    t_len = s.size
    out = np.empty(t_len, dtype=np.float64)
    m = 0.0
    v = 0.0
    beta_pow = 1.0
    for i in range(t_len):
        x = float(s[i])
        beta_pow *= beta
        m = beta * m + (1.0 - beta) * x
        m_hat = m / max(1.0 - beta_pow, 1e-12)
        diff = x - m_hat
        v = beta * v + (1.0 - beta) * (diff * diff)
        v_hat = v / max(1.0 - beta_pow, 1e-12)
        out[i] = diff / math.sqrt(v_hat + eps)
    return out


def _window_rms_stabilize_1d(s: np.ndarray, window: int, eps: float = 1e-8) -> np.ndarray:
    """Sliding-window zero-mean unit-variance R3GAN2 trajectory projection with exact global unit variance."""
    t_len = s.size
    out = np.empty(t_len, dtype=np.float64)
    half = max(2, window // 2)
    for i in range(t_len):
        lo = max(0, i - half)
        hi = min(t_len, i + half + 1)
        seg = s[lo:hi]
        mu = float(np.mean(seg))
        var = float(np.mean((seg - mu) ** 2))
        out[i] = (float(s[i]) - mu) / math.sqrt(var + eps)
    # Exact final affine unit-variance polish (preserves local non-stationarity cure!)
    out_c = out - float(np.mean(out))
    std_out = float(np.sqrt(np.mean(out_c * out_c)))
    if std_out > eps:
        out_c = out_c / std_out
    return out_c


def solve_r3gan2_magnitude_audit(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)

    eps = _as_float(params.get("eps"), "eps", default=1e-8, strictly_positive=True, max_val=1e-1)
    ema_decay = _as_float(params.get("ema_decay"), "ema_decay", default=0.90, min_val=0.1, max_val=0.999)
    mp_sum_t = _as_float(params.get("mp_sum_t"), "mp_sum_t", default=0.5, min_val=0.0, max_val=1.0)
    explosion_ratio_thr = _as_float(
        params.get("explosion_ratio_threshold"), "explosion_ratio_threshold", default=2.5, min_val=1.05, max_val=1e4
    )
    max_abs_thr = _as_float(
        params.get("max_abs_threshold"), "max_abs_threshold", default=10.0, strictly_positive=True, max_val=1e6
    )
    drift_slope_thr = _as_float(
        params.get("drift_slope_threshold"), "drift_slope_threshold", default=0.02, strictly_positive=True, max_val=1e3
    )
    return_projected = _as_bool(params.get("return_projected"), "return_projected", default=False)
    seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)

    raw_scores = _pick(params, "scores", "activations", "stream")
    raw_weights = params.get("weights")
    preset_used: str | None = None
    source = "user_input"

    scores_arr: np.ndarray | None = None
    weights_arr: np.ndarray | None = None

    if raw_scores is not None:
        if isinstance(raw_scores, (list, tuple)) and len(raw_scores) > 0 and isinstance(raw_scores[0], (list, tuple)):
            mat_scores = _as_float_matrix(
                raw_scores,
                "scores",
                min_rows=MIN_STREAM_LEN,
                max_rows=MAX_STREAM_LEN,
                min_cols=1,
                max_cols=MAX_CHANNELS,
            )
            scores_arr = mat_scores[:, 0] if mat_scores.shape[1] == 1 else mat_scores
        else:
            scores_arr = _as_float_vector(raw_scores, "scores", min_len=MIN_STREAM_LEN, max_len=MAX_STREAM_LEN)

    if raw_weights is not None:
        weights_arr = _as_float_matrix(
            raw_weights,
            "weights",
            min_rows=1,
            max_rows=MAX_WEIGHT_DIM,
            min_cols=1,
            max_cols=MAX_WEIGHT_DIM,
        )

    if scores_arr is None and weights_arr is None:
        source = "preset"
        preset_used = _as_str(params.get("preset"), "preset", default="exploding_critic").lower()
        length = _as_int(params.get("length"), "length", default=128, min_val=8, max_val=MAX_STREAM_LEN)
        channels = _as_int(params.get("channels"), "channels", default=16, min_val=2, max_val=MAX_CHANNELS)
        scores_arr, weights_arr = _generate_r3gan2_preset(preset_used, length, channels, seed)

    result: dict[str, Any] = {
        "ok": True,
        "mode": "r3gan2_magnitude_audit",
        "source": source,
        "preset": preset_used,
    }

    stream_verified = True
    weights_verified = True

    # -----------------------------------------------------------------------
    # A. Critic / Verifier Score or Activation Stream Audit + MP Projection
    # -----------------------------------------------------------------------
    if scores_arr is not None:
        t_len = scores_arr.shape[0]
        is_2d = scores_arr.ndim == 2
        default_win = max(2, min(t_len // 4, 32))
        win = _as_int(params.get("window_size"), "window_size", default=default_win, min_val=2, max_val=max(2, t_len // 2))

        # Per-timestep RMS & mean trajectories
        if is_2d:
            step_rms = np.sqrt(np.mean(scores_arr * scores_arr, axis=1))
            step_norms = np.linalg.norm(scores_arr, axis=1)
            step_means = np.mean(scores_arr, axis=1)
        else:
            step_rms = np.abs(scores_arr)
            step_norms = np.abs(scores_arr)
            step_means = scores_arr

        raw_rms = float(np.sqrt(np.mean(scores_arr * scores_arr)))
        raw_mean = float(np.mean(scores_arr))
        raw_var = float(np.var(scores_arr))
        raw_std = float(math.sqrt(max(0.0, raw_var)))
        raw_max_abs = float(np.max(np.abs(scores_arr)))

        init_seg = scores_arr[:win]
        final_seg = scores_arr[-win:]
        raw_init_rms = float(np.sqrt(np.mean(init_seg * init_seg)))
        raw_final_rms = float(np.sqrt(np.mean(final_seg * final_seg)))
        raw_rms_growth = float(raw_final_rms / max(raw_init_rms, 1e-12))

        init_var = float(np.var(init_seg))
        final_var = float(np.var(final_seg))
        var_inflation = float(final_var / max(init_var, 1e-12)) if final_var > 1e-12 else 1.0

        # Windowed log-RMS growth slope & mean drift slope
        n_blocks = max(2, min(16, t_len // max(2, win // 2)))
        block_edges = np.linspace(0, t_len, n_blocks + 1, dtype=int)
        block_log_rms = []
        block_means = []
        for bi in range(n_blocks):
            seg = scores_arr[block_edges[bi] : max(block_edges[bi] + 1, block_edges[bi + 1])]
            b_rms = float(np.sqrt(np.mean(seg * seg)))
            block_log_rms.append(math.log(max(b_rms, 1e-12)))
            block_means.append(float(np.mean(seg)))
        log_rms_slope = _ols_slope(np.asarray(block_log_rms, dtype=np.float64))
        mean_drift_slope = _ols_slope(step_means)

        # Discrete step Lipschitz proxy
        step_diffs = np.diff(scores_arr, axis=0)
        raw_max_step_lip = float(np.max(np.linalg.norm(step_diffs, axis=1))) if is_2d else float(np.max(np.abs(step_diffs)))

        explosion_detected = bool(
            raw_rms_growth > explosion_ratio_thr
            or raw_max_abs > max_abs_thr
            or log_rms_slope > 0.15
        )
        init_std = math.sqrt(max(init_var, 1e-12))
        drift_detected = bool(
            abs(mean_drift_slope) > drift_slope_thr
            or abs(float(np.mean(final_seg)) - float(np.mean(init_seg))) > 2.0 * max(init_std, 0.25)
        )
        vanishing_detected = bool(raw_final_rms < 0.15 and raw_rms_growth < 0.45)

        if explosion_detected:
            status = "exploding"
        elif vanishing_detected:
            status = "vanishing"
        elif drift_detected:
            status = "drifting"
        else:
            status = "stable_unit_magnitude"

        stream_raw_diag = {
            "shape": list(scores_arr.shape),
            "rms": raw_rms,
            "mean": raw_mean,
            "variance": raw_var,
            "std": raw_std,
            "max_abs": raw_max_abs,
            "initial_window_rms": raw_init_rms,
            "final_window_rms": raw_final_rms,
            "rms_growth_ratio": raw_rms_growth,
            "log_rms_growth_slope": log_rms_slope,
            "mean_drift_slope": mean_drift_slope,
            "variance_inflation_ratio": var_inflation,
            "max_step_lipschitz": raw_max_step_lip,
            "mean_step_norm": float(np.mean(step_norms)),
            "max_step_norm": float(np.max(step_norms)),
            "explosion_detected": explosion_detected,
            "drift_detected": drift_detected,
            "vanishing_detected": vanishing_detected,
            "status": status,
        }

        # Apply exact R3GAN2 magnitude-preserving projections
        if is_2d:
            c_dim = scores_arr.shape[1]
            # 1) Exact per-step unit L2 norm projection: ||s_t||_2 = 1.0
            row_l2 = np.linalg.norm(scores_arr, axis=1)
            nonzero_mask = row_l2 > 1e-12
            safe_l2 = np.where(nonzero_mask, row_l2, 1.0)
            proj_unit_norm = np.where(nonzero_mask[:, None], scores_arr / safe_l2[:, None], 0.0)
            unit_norm_errs = (
                np.abs(np.linalg.norm(proj_unit_norm[nonzero_mask], axis=1) - 1.0)
                if np.any(nonzero_mask)
                else np.array([0.0])
            )
            unit_norm_max_err = float(np.max(unit_norm_errs))

            # 2) Exact EDM2 / R3GAN2 per-step unit-RMS (PixelNorm) projection: sqrt(mean(s_t^2)) = 1.0
            proj_rms = proj_unit_norm * math.sqrt(float(c_dim))
            rms_per_step = np.sqrt(np.mean(proj_rms * proj_rms, axis=1))
            rms_errs = np.abs(rms_per_step[nonzero_mask] - 1.0) if np.any(nonzero_mask) else np.array([0.0])
            rms_max_err = float(np.max(rms_errs))
            proj_init_rms = float(np.sqrt(np.mean(proj_rms[:win] ** 2)))
            proj_final_rms = float(np.sqrt(np.mean(proj_rms[-win:] ** 2)))
            proj_rms_growth = float(proj_final_rms / max(proj_init_rms, 1e-12))

            # 3) Exact centered unit-variance projection across channels per step
            row_means = np.mean(scores_arr, axis=1, keepdims=True)
            centered = scores_arr - row_means
            row_std = np.sqrt(np.mean(centered * centered, axis=1, keepdims=True))
            var_nonzero = row_std[:, 0] > 1e-12
            proj_unit_var = np.where(var_nonzero[:, None], centered / np.where(var_nonzero[:, None], row_std, 1.0), 0.0)
            post_var_vals = np.var(proj_unit_var[var_nonzero], axis=1) if np.any(var_nonzero) else np.array([1.0])
            post_var_max_err = float(np.max(np.abs(post_var_vals - 1.0)))

            post_diffs = np.diff(proj_rms, axis=0)
            proj_max_lip = float(np.max(np.linalg.norm(post_diffs, axis=1)))

            stream_proj_diag = {
                "projection_type": "r3gan2_2d_unit_norm_and_pixel_rms",
                "unit_norm_mean": float(np.mean(np.linalg.norm(proj_unit_norm[nonzero_mask], axis=1)))
                if np.any(nonzero_mask)
                else 0.0,
                "unit_norm_max_error": unit_norm_max_err,
                "unit_rms_mean": float(np.mean(rms_per_step[nonzero_mask])) if np.any(nonzero_mask) else 0.0,
                "unit_rms_max_error": rms_max_err,
                "projected_rms": float(np.sqrt(np.mean(proj_rms * proj_rms))),
                "projected_rms_growth_ratio": proj_rms_growth,
                "projected_centered_unit_var_max_error": post_var_max_err,
                "projected_max_abs": float(np.max(np.abs(proj_rms))),
                "projected_max_step_lipschitz": proj_max_lip,
            }
            stream_verified = bool(
                (not np.any(nonzero_mask))
                or (
                    unit_norm_max_err < 1e-10
                    and rms_max_err < 1e-10
                    and abs(proj_rms_growth - 1.0) < 1e-9
                )
            )
            proj_payload_arr = proj_unit_norm
        else:
            # 1D scalar critic score stream
            # 1) Causal online EMA zero-mean unit-variance normalizer
            proj_causal = _causal_ema_mp_normalize_1d(scores_arr, beta=ema_decay, eps=eps)
            burn = min(max(2, win // 2), t_len // 3)
            causal_post = proj_causal[burn:]
            causal_init_rms = float(np.sqrt(np.mean(proj_causal[:win] ** 2)))
            causal_final_rms = float(np.sqrt(np.mean(proj_causal[-win:] ** 2)))
            causal_growth = float(causal_final_rms / max(causal_init_rms, 1e-12))

            # 2) Sliding-window local R3GAN2 magnitude-preserving projection with exact unit variance
            proj_local = _window_rms_stabilize_1d(scores_arr, window=win, eps=eps)
            local_mean = float(np.mean(proj_local))
            local_var = float(np.var(proj_local))
            local_rms = float(np.sqrt(np.mean(proj_local * proj_local)))
            local_init_rms = float(np.sqrt(np.mean(proj_local[:win] ** 2)))
            local_final_rms = float(np.sqrt(np.mean(proj_local[-win:] ** 2)))
            local_growth = float(local_final_rms / max(local_init_rms, 1e-12))
            local_drift_slope = _ols_slope(proj_local)
            local_max_lip = float(np.max(np.abs(np.diff(proj_local))))

            # Check non-constant stream
            is_nonconst = raw_var > 1e-12
            unit_var_err = abs(local_var - 1.0) if is_nonconst else 0.0

            stream_proj_diag = {
                "projection_type": "r3gan2_1d_window_mp_and_causal_ema",
                "projected_mean": local_mean,
                "projected_variance": local_var,
                "projected_rms": local_rms,
                "unit_variance_error": unit_var_err,
                "projected_rms_growth_ratio": local_growth,
                "projected_mean_drift_slope": local_drift_slope,
                "projected_max_abs": float(np.max(np.abs(proj_local))),
                "projected_max_step_lipschitz": local_max_lip,
                "causal_ema_post_burnin_rms": float(np.sqrt(np.mean(causal_post * causal_post))),
                "causal_ema_post_burnin_variance": float(np.var(causal_post)),
                "causal_ema_rms_growth_ratio": causal_growth,
                "causal_ema_max_abs": float(np.max(np.abs(proj_causal))),
            }
            stream_verified = bool(
                (not is_nonconst)
                or (
                    unit_var_err < 1e-6
                    and abs(local_mean) < 1e-8
                    and local_growth < 2.0
                    and abs(local_drift_slope) < max(drift_slope_thr, 0.05)
                )
            )
            proj_payload_arr = proj_local

        result["stream_raw_diagnostics"] = stream_raw_diag
        result["stream_projected_diagnostics"] = stream_proj_diag
        result["explosion_detected"] = explosion_detected
        result["drift_detected"] = drift_detected
        result["vanishing_detected"] = vanishing_detected
        result["status"] = status

        if return_projected and proj_payload_arr.size <= 4096:
            result["projected_stream"] = proj_payload_arr.tolist()

        # Optional MP-Sum branch check if stream_b provided
        raw_stream_b = params.get("stream_b")
        if raw_stream_b is not None:
            if is_2d:
                arr_b = _as_float_matrix(
                    raw_stream_b,
                    "stream_b",
                    min_rows=scores_arr.shape[0],
                    max_rows=scores_arr.shape[0],
                    min_cols=scores_arr.shape[1],
                    max_cols=scores_arr.shape[1],
                )
                norm_b = arr_b / np.maximum(np.sqrt(np.mean(arr_b * arr_b, axis=1, keepdims=True)), 1e-12)
                norm_a = proj_rms
            else:
                arr_b = _as_float_vector(
                    raw_stream_b, "stream_b", min_len=scores_arr.shape[0], max_len=scores_arr.shape[0]
                )
                norm_b = _window_rms_stabilize_1d(arr_b, window=win, eps=eps)
                norm_a = proj_local
            blended = _mp_sum(norm_a, norm_b, mp_sum_t)
            result["mp_sum_diagnostics"] = {
                "t": mp_sum_t,
                "blended_rms": float(np.sqrt(np.mean(blended * blended))),
                "blended_max_abs": float(np.max(np.abs(blended))),
            }

    # -----------------------------------------------------------------------
    # B. R3GAN2 / EDM2 Forced Weight Magnitude Normalization Audit
    # -----------------------------------------------------------------------
    if weights_arr is not None:
        d_out, d_in = weights_arr.shape
        raw_row_norms = np.linalg.norm(weights_arr, axis=1)
        sv_w = np.linalg.svd(weights_arr, full_matrices=False, compute_uv=False)
        raw_spectral = float(sv_w[0]) if sv_w.size > 0 else 0.0
        raw_cond = float(sv_w[0] / max(float(sv_w[-1]), 1e-12)) if sv_w.size > 0 else 0.0
        # Analytical expected output variance diag(W I W^T) = ||w_i||_2^2 under x ~ (0, I)
        raw_out_vars = raw_row_norms ** 2

        # Exact R3GAN2 forced weight normalization: unit L2 norm rows -> E[y_i^2] = 1.0 for x ~ (0, I)
        nz_rows = raw_row_norms > 1e-12
        safe_rn = np.where(nz_rows, raw_row_norms, 1.0)
        W_unit = np.where(nz_rows[:, None], weights_arr / safe_rn[:, None], 0.0)
        W_rms = W_unit * math.sqrt(float(d_in))

        mp_row_norms = np.linalg.norm(W_unit, axis=1)
        mp_out_vars = np.diag(W_unit @ W_unit.T)
        mp_row_rms = np.sqrt(np.mean(W_rms * W_rms, axis=1))

        unit_norm_err_w = float(np.max(np.abs(mp_row_norms[nz_rows] - 1.0))) if np.any(nz_rows) else 0.0
        out_var_err_w = float(np.max(np.abs(mp_out_vars[nz_rows] - 1.0))) if np.any(nz_rows) else 0.0
        rms_err_w = float(np.max(np.abs(mp_row_rms[nz_rows] - 1.0))) if np.any(nz_rows) else 0.0
        mp_sv = np.linalg.svd(W_unit, full_matrices=False, compute_uv=False)

        result["weight_audit"] = {
            "shape": [int(d_out), int(d_in)],
            "raw_row_norm_min": float(np.min(raw_row_norms)),
            "raw_row_norm_max": float(np.max(raw_row_norms)),
            "raw_row_norm_mean": float(np.mean(raw_row_norms)),
            "raw_spectral_norm": raw_spectral,
            "raw_condition_number": raw_cond,
            "raw_expected_output_var_max": float(np.max(raw_out_vars)),
            "raw_expected_output_var_min": float(np.min(raw_out_vars)),
            "mp_row_unit_norm_max_error": unit_norm_err_w,
            "mp_row_rms_max_error": rms_err_w,
            "mp_expected_output_unit_var_max_error": out_var_err_w,
            "mp_spectral_norm": float(mp_sv[0]) if mp_sv.size > 0 else 0.0,
            "nonzero_rows": int(np.sum(nz_rows)),
        }
        weights_verified = bool(
            (not np.any(nz_rows))
            or (unit_norm_err_w < 1e-10 and out_var_err_w < 1e-10 and rms_err_w < 1e-10)
        )
        if return_projected and W_unit.size <= 4096:
            result["projected_weights"] = W_unit.tolist()

    # Deterministic EDM2/R3GAN2 MP-SiLU & MP-Sum unit-second-moment analytical probe
    probe_rng = np.random.default_rng(seed + 99)
    probe_a = probe_rng.standard_normal(2048)
    probe_b = probe_rng.standard_normal(2048)
    # Exact orthonormalize probe_a and probe_b so sample covariance is exact I_2
    probe_a = (probe_a - np.mean(probe_a)) / np.std(probe_a)
    probe_b = probe_b - np.mean(probe_b)
    probe_b = probe_b - (np.dot(probe_a, probe_b) / np.dot(probe_a, probe_a)) * probe_a
    probe_b = probe_b / np.std(probe_b)
    mp_silu_rms = float(np.sqrt(np.mean(_mp_silu(probe_a) ** 2)))
    mp_sum_probe_rms = float(np.sqrt(np.mean(_mp_sum(probe_a, probe_b, mp_sum_t) ** 2)))

    result["mp_primitives_verification"] = {
        "mp_silu_gain_constant": _MP_SILU_GAIN,
        "mp_silu_unit_probe_rms": mp_silu_rms,
        "mp_sum_t": mp_sum_t,
        "mp_sum_orthogonal_unit_probe_rms": mp_sum_probe_rms,
        "mp_sum_exact_unit_error": abs(mp_sum_probe_rms - 1.0),
    }

    prim_ok = abs(mp_sum_probe_rms - 1.0) < 1e-10 and abs(mp_silu_rms - 1.0) < 0.05
    result["stability_restored"] = bool(stream_verified and weights_verified)
    result["verified"] = bool(stream_verified and weights_verified and prim_ok)
    return result


# ===========================================================================
# MODE 4: CoGrow Bottleneck-Driven Plateau Detection & Skill DAG Refactorer
# ===========================================================================
def _mann_kendall_test(series: np.ndarray) -> dict[str, float]:
    """Exact tie-corrected Mann-Kendall trend test (S, Var(S), Z, two-sided p, tau, Theil-Sen slope)."""
    n = series.size
    if n < 2:
        return {"S": 0.0, "var_S": 0.0, "Z": 0.0, "p_two_sided": 1.0, "tau": 0.0, "sens_slope": 0.0}

    s_stat = 0
    slopes: list[float] = []
    for i in range(n - 1):
        xi = float(series[i])
        for j in range(i + 1, n):
            diff = float(series[j]) - xi
            if diff > 1e-15:
                s_stat += 1
            elif diff < -1e-15:
                s_stat -= 1
            slopes.append(diff / float(j - i))

    # Tie correction for exact Mann-Kendall variance
    rounded = [round(float(v), 12) for v in series]
    tie_counts = Counter(rounded)
    tie_term = sum(t * (t - 1) * (2 * t + 5) for t in tie_counts.values() if t > 1)
    var_s = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0

    if var_s <= 0.0:
        z_stat = 0.0
    elif s_stat > 0:
        z_stat = (s_stat - 1.0) / math.sqrt(var_s)
    elif s_stat < 0:
        z_stat = (s_stat + 1.0) / math.sqrt(var_s)
    else:
        z_stat = 0.0

    p_two = float(math.erfc(abs(z_stat) / math.sqrt(2.0)))
    n_pairs = n * (n - 1) / 2.0
    tau = float(s_stat / n_pairs) if n_pairs > 0 else 0.0
    sens_slope = float(np.median(np.asarray(slopes, dtype=np.float64))) if slopes else 0.0

    return {
        "S": float(s_stat),
        "var_S": float(var_s),
        "Z": float(z_stat),
        "p_two_sided": p_two,
        "tau": tau,
        "sens_slope": sens_slope,
    }


def _kahn_topological_sort(node_ids: Sequence[str], edges: Sequence[tuple[str, str]]) -> tuple[bool, list[str]]:
    """Deterministic Kahn's topological sort verifying DAG acyclicity."""
    indeg: dict[str, int] = {nid: 0 for nid in node_ids}
    adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
    for u, v in edges:
        if u not in adj or v not in adj:
            raise ValueError(f"Edge ({u!r} -> {v!r}) references unknown DAG node")
        adj[u].append(v)
        indeg[v] += 1
    for nid in adj:
        adj[nid].sort()

    # Deterministic lexicographic queue via sorted ready list
    ready = deque(sorted(nid for nid, deg in indeg.items() if deg == 0))
    order: list[str] = []
    while ready:
        cur = ready.popleft()
        order.append(cur)
        newly_ready: list[str] = []
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                newly_ready.append(nxt)
        if newly_ready:
            merged = sorted(list(ready) + newly_ready)
            ready = deque(merged)

    return len(order) == len(node_ids), order


def _generate_cogrow_preset(preset: str) -> tuple[list[dict[str, Any]], list[list[str]]]:
    if preset == "stalling_leaf_bottleneck":
        # 6-node hierarchical coding/reasoning DAG where leaf `symbolic_invariant_repair`
        # stalls on a noisy plateau (~0.42), causing its parent & root to plateau too,
        # while all sibling leaves steadily improve to ~0.92!
        nodes = [
            {
                "id": "root_program_synthesis",
                "history": [0.30, 0.34, 0.38, 0.41, 0.43, 0.44, 0.43, 0.44, 0.45, 0.44, 0.44, 0.43, 0.45, 0.44],
                "weight": 1.0,
                "cost": 1.0,
            },
            {
                "id": "plan_and_decompose",
                "history": [0.40, 0.46, 0.52, 0.58, 0.63, 0.68, 0.73, 0.77, 0.81, 0.84, 0.87, 0.90, 0.92, 0.94],
                "weight": 1.0,
                "cost": 1.0,
            },
            {
                "id": "formal_verify_loop",
                "history": [0.31, 0.35, 0.39, 0.42, 0.43, 0.44, 0.42, 0.43, 0.44, 0.43, 0.44, 0.42, 0.44, 0.43],
                "weight": 1.2,
                "cost": 1.5,
            },
            {
                "id": "ast_syntax_patch",
                "history": [0.55, 0.60, 0.65, 0.70, 0.74, 0.78, 0.82, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96],
                "weight": 1.0,
                "cost": 0.8,
            },
            {
                "id": "unit_test_runner",
                "history": [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.74, 0.78, 0.82, 0.85, 0.88, 0.91, 0.93, 0.95],
                "weight": 1.0,
                "cost": 1.0,
            },
            {
                "id": "symbolic_invariant_repair",
                "history": [0.32, 0.36, 0.40, 0.42, 0.43, 0.41, 0.45, 0.39, 0.44, 0.40, 0.45, 0.38, 0.43, 0.41],
                "weight": 1.5,
                "cost": 2.0,
            },
        ]
        edges = [
            ["root_program_synthesis", "plan_and_decompose"],
            ["root_program_synthesis", "formal_verify_loop"],
            ["plan_and_decompose", "ast_syntax_patch"],
            ["formal_verify_loop", "unit_test_runner"],
            ["formal_verify_loop", "symbolic_invariant_repair"],
        ]
        return nodes, edges

    if preset == "mid_tier_bottleneck":
        # Leaves are all improving strongly, but intermediate integration node stalls!
        nodes = [
            {
                "id": "root_agent",
                "history": [0.35, 0.40, 0.45, 0.48, 0.49, 0.48, 0.50, 0.49, 0.49, 0.48, 0.50, 0.49],
                "weight": 1.0,
            },
            {
                "id": "cross_module_integrator",
                "history": [0.36, 0.42, 0.47, 0.48, 0.50, 0.46, 0.51, 0.47, 0.49, 0.46, 0.50, 0.48],
                "weight": 1.4,
            },
            {
                "id": "leaf_parser",
                "history": [0.50, 0.56, 0.62, 0.68, 0.73, 0.78, 0.82, 0.86, 0.89, 0.92, 0.94, 0.96],
                "weight": 1.0,
            },
            {
                "id": "leaf_typecheck",
                "history": [0.48, 0.54, 0.60, 0.66, 0.71, 0.76, 0.80, 0.84, 0.88, 0.91, 0.93, 0.95],
                "weight": 1.0,
            },
        ]
        edges = [
            ["root_agent", "cross_module_integrator"],
            ["cross_module_integrator", "leaf_parser"],
            ["cross_module_integrator", "leaf_typecheck"],
        ]
        return nodes, edges

    if preset == "healthy_improving_dag":
        nodes = [
            {
                "id": "root_solve",
                "history": [0.30, 0.36, 0.42, 0.48, 0.54, 0.60, 0.66, 0.71, 0.76, 0.81, 0.85, 0.89],
                "weight": 1.0,
            },
            {
                "id": "sub_retrieve",
                "history": [0.40, 0.46, 0.52, 0.58, 0.64, 0.69, 0.74, 0.79, 0.83, 0.87, 0.90, 0.93],
                "weight": 1.0,
            },
            {
                "id": "sub_reason",
                "history": [0.32, 0.38, 0.44, 0.50, 0.56, 0.62, 0.68, 0.73, 0.78, 0.83, 0.87, 0.91],
                "weight": 1.0,
            },
        ]
        edges = [["root_solve", "sub_retrieve"], ["root_solve", "sub_reason"]]
        return nodes, edges

    if preset == "dual_bottleneck_high_variance":
        nodes = [
            {
                "id": "root_reasoning",
                "history": [0.25, 0.28, 0.31, 0.33, 0.34, 0.33, 0.35, 0.34, 0.33, 0.35, 0.34, 0.34],
                "weight": 1.0,
            },
            {
                "id": "algebra_branch",
                "history": [0.30, 0.33, 0.35, 0.36, 0.35, 0.37, 0.35, 0.36, 0.35, 0.36, 0.35, 0.36],
                "weight": 1.0,
            },
            {
                "id": "geometry_proof_leaf",
                "history": [0.28, 0.30, 0.31, 0.25, 0.36, 0.24, 0.35, 0.26, 0.34, 0.25, 0.35, 0.27],
                "weight": 1.5,
            },
            {
                "id": "arith_check_leaf",
                "history": [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.84, 0.88, 0.91, 0.93, 0.95, 0.97],
                "weight": 1.0,
            },
            {
                "id": "inequality_lemma_leaf",
                "history": [0.40, 0.45, 0.50, 0.52, 0.53, 0.52, 0.54, 0.53, 0.52, 0.53, 0.52, 0.53],
                "weight": 1.0,
            },
        ]
        edges = [
            ["root_reasoning", "algebra_branch"],
            ["root_reasoning", "geometry_proof_leaf"],
            ["algebra_branch", "arith_check_leaf"],
            ["algebra_branch", "inequality_lemma_leaf"],
        ]
        return nodes, edges

    raise ValueError(
        f"Unknown cogrow_plateau_refactor preset '{preset}'; expected one of: "
        "stalling_leaf_bottleneck, mid_tier_bottleneck, healthy_improving_dag, dual_bottleneck_high_variance"
    )


def solve_cogrow_plateau_refactor(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)

    slope_thr = _as_float(params.get("slope_threshold"), "slope_threshold", default=0.005, min_val=-1.0, max_val=1.0)
    mastery_thr = _as_float(params.get("mastery_threshold"), "mastery_threshold", default=0.95, min_val=0.05, max_val=1.0)
    alpha = _as_float(params.get("alpha"), "alpha", default=0.05, min_val=1e-6, max_val=0.49)
    target_score = _as_float(params.get("target_score"), "target_score", default=1.0, min_val=0.05, max_val=100.0)
    z_crit = _normal_upper_quantile(alpha)

    raw_nodes = params.get("nodes")
    raw_edges = params.get("edges")
    preset_used: str | None = None
    source = "user_dag"

    if raw_nodes is None:
        source = "preset"
        preset_used = _as_str(params.get("preset"), "preset", default="stalling_leaf_bottleneck").lower()
        raw_nodes, raw_edges = _generate_cogrow_preset(preset_used)

    # Parse nodes (supports list of dicts or dict keyed by node id)
    node_map: dict[str, dict[str, Any]] = {}
    inferred_edges: list[tuple[str, str]] = []

    if isinstance(raw_nodes, dict):
        if not (1 <= len(raw_nodes) <= MAX_DAG_NODES):
            return _fail(f"'nodes' count must be in [1, {MAX_DAG_NODES}]")
        node_entries: list[dict[str, Any]] = []
        for nid, cfg in raw_nodes.items():
            if not isinstance(cfg, dict):
                return _fail(f"Node entry for '{nid}' must be a dict")
            entry = dict(cfg)
            entry["id"] = str(nid)
            node_entries.append(entry)
    elif isinstance(raw_nodes, (list, tuple)):
        if not (1 <= len(raw_nodes) <= MAX_DAG_NODES):
            return _fail(f"'nodes' count must be in [1, {MAX_DAG_NODES}]")
        node_entries = list(raw_nodes)
    else:
        return _fail(f"Parameter 'nodes' must be a list or dict, got {type(raw_nodes).__name__}")

    for idx, entry in enumerate(node_entries):
        if not isinstance(entry, dict):
            return _fail(f"nodes[{idx}] must be a dictionary")
        nid = _as_str(entry.get("id"), f"nodes[{idx}].id", max_len=128)
        if not nid:
            return _fail(f"nodes[{idx}].id must be non-empty")
        if nid in node_map:
            return _fail(f"Duplicate node id '{nid}' in DAG")
        hist = _as_float_vector(
            entry.get("history"),
            f"nodes[{nid}].history",
            min_len=MIN_HISTORY_LEN,
            max_len=MAX_HISTORY_LEN,
            max_abs=1e6,
        )
        weight = _as_float(entry.get("weight"), f"nodes[{nid}].weight", default=1.0, strictly_positive=True, max_val=1e4)
        cost = _as_float(entry.get("cost"), f"nodes[{nid}].cost", default=1.0, strictly_positive=True, max_val=1e4)
        node_map[nid] = {"id": nid, "history": hist, "weight": weight, "cost": cost}

        if "children" in entry and entry["children"] is not None:
            ch = entry["children"]
            if not isinstance(ch, (list, tuple)):
                return _fail(f"nodes[{nid}].children must be a list of node ids")
            for c_id in ch:
                inferred_edges.append((nid, _as_str(c_id, f"nodes[{nid}].children[]", max_len=128)))
        if "parent" in entry and entry["parent"] is not None:
            inferred_edges.append((_as_str(entry["parent"], f"nodes[{nid}].parent", max_len=128), nid))

    edge_set: set[tuple[str, str]] = set(inferred_edges)
    if raw_edges is not None:
        if not isinstance(raw_edges, (list, tuple)):
            return _fail(f"Parameter 'edges' must be a list of [parent, child] pairs, got {type(raw_edges).__name__}")
        if len(raw_edges) > MAX_DAG_EDGES:
            return _fail(f"Parameter 'edges' exceeds resource cap ({MAX_DAG_EDGES})")
        for e_idx, edge in enumerate(raw_edges):
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                return _fail(f"edges[{e_idx}] must be a 2-element [parent, child] pair")
            u = _as_str(edge[0], f"edges[{e_idx}][0]", max_len=128)
            v = _as_str(edge[1], f"edges[{e_idx}][1]", max_len=128)
            if u == v:
                return _fail(f"Self-loop edge ({u!r} -> {v!r}) violates DAG acyclicity")
            edge_set.add((u, v))

    if len(edge_set) > MAX_DAG_EDGES:
        return _fail(f"Total DAG edge count exceeds resource cap ({MAX_DAG_EDGES})")

    node_ids = sorted(node_map.keys())
    edges_sorted = sorted(edge_set)

    # Validate endpoints and exact acyclicity via Kahn's topological sort
    for u, v in edges_sorted:
        if u not in node_map or v not in node_map:
            return _fail(f"Edge ({u!r} -> {v!r}) references unknown node")
        if u == v:
            return _fail(f"Self-loop detected on node '{u}'")

    acyclic, topo_order = _kahn_topological_sort(node_ids, edges_sorted)
    if not acyclic:
        return _fail("Skill hierarchy graph contains a cycle; CoGrow requires a valid acyclic DAG")

    children_map: dict[str, list[str]] = {nid: [] for nid in node_ids}
    parents_map: dict[str, list[str]] = {nid: [] for nid in node_ids}
    for u, v in edges_sorted:
        children_map[u].append(v)
        parents_map[v].append(u)

    roots = [nid for nid in node_ids if not parents_map[nid]]
    leaves = [nid for nid in node_ids if not children_map[nid]]

    # Compute transitive ancestors & descendants for causal attribution
    ancestors: dict[str, set[str]] = {nid: set() for nid in node_ids}
    for nid in topo_order:
        for ch in children_map[nid]:
            ancestors[ch].add(nid)
            ancestors[ch].update(ancestors[nid])

    min_hist_len = min(int(node_map[nid]["history"].size) for nid in node_ids)
    raw_win = params.get("window_size")
    if raw_win is None:
        win_size = max(MIN_HISTORY_LEN, min(min_hist_len, max(MIN_HISTORY_LEN, min_hist_len // 2 + 1)))
    else:
        win_size = _as_int(raw_win, "window_size", min_val=MIN_HISTORY_LEN, max_val=min_hist_len)

    # Step 1: Per-node Mann-Kendall (full & recent window) + Theil-Sen + OLS slope
    diag: dict[str, dict[str, Any]] = {}
    for nid in node_ids:
        hist = node_map[nid]["history"]
        recent = hist[-win_size:]
        mk_full = _mann_kendall_test(hist)
        mk_win = _mann_kendall_test(recent)
        recent_slope = _ols_slope(recent)
        recent_mean = float(np.mean(recent))
        recent_var = float(np.var(recent, ddof=1)) if recent.size > 1 else 0.0
        recent_std = float(math.sqrt(max(0.0, recent_var)))

        is_mastered = recent_mean >= mastery_thr
        # A node is stalling iff unmastered AND recent sliding-window slope is stagnant
        # AND recent Mann-Kendall shows no significant upward trend
        is_stalling = bool(
            (not is_mastered)
            and (recent_slope <= slope_thr)
            and (mk_win["Z"] < z_crit)
        )
        deficit = float(max(0.0, target_score - recent_mean))
        stagnation_mag = float(
            max(0.0, slope_thr - recent_slope) * 10.0 + max(0.0, 1.0 - max(0.0, mk_win["Z"]) / max(z_crit, 1e-6))
        )

        diag[nid] = {
            "n_steps": int(hist.size),
            "window_size": int(win_size),
            "initial_score": float(hist[0]),
            "latest_score": float(hist[-1]),
            "recent_mean": recent_mean,
            "recent_variance": recent_var,
            "recent_std": recent_std,
            "recent_slope": recent_slope,
            "sens_slope_full": mk_full["sens_slope"],
            "sens_slope_window": mk_win["sens_slope"],
            "mk_full_S": mk_full["S"],
            "mk_full_Z": mk_full["Z"],
            "mk_full_p_two_sided": mk_full["p_two_sided"],
            "mk_full_tau": mk_full["tau"],
            "mk_window_S": mk_win["S"],
            "mk_window_Z": mk_win["Z"],
            "mk_window_p_two_sided": mk_win["p_two_sided"],
            "mk_window_tau": mk_win["tau"],
            "weight": float(node_map[nid]["weight"]),
            "cost": float(node_map[nid]["cost"]),
            "is_mastered": is_mastered,
            "is_stalling": is_stalling,
            "deficit": deficit,
            "stagnation_severity": stagnation_mag,
            "upstream_ancestors_blocked": sorted(ancestors[nid]),
            "children": list(children_map[nid]),
            "parents": list(parents_map[nid]),
        }

    # Step 2: Causal DAG Bottleneck Attribution (deepest stalling sub-skills vs propagated victims)
    stalling_nodes = [nid for nid in node_ids if diag[nid]["is_stalling"]]
    root_cause_nodes: list[str] = []
    propagated_nodes: list[str] = []

    for nid in node_ids:
        d_info = diag[nid]
        stalling_ch = [ch for ch in children_map[nid] if diag[ch]["is_stalling"]]
        d_info["stalling_children"] = stalling_ch

        if d_info["is_mastered"]:
            d_info["status"] = "mastered"
            d_info["is_root_cause_staller"] = False
            d_info["bottleneck_score"] = 0.0
        elif not d_info["is_stalling"]:
            d_info["status"] = "improving"
            d_info["is_root_cause_staller"] = False
            d_info["bottleneck_score"] = 0.0
        elif not stalling_ch:
            # No stalling children -> intrinsic root-cause bottleneck!
            d_info["status"] = "stalling_root_cause"
            d_info["is_root_cause_staller"] = True
            upstream_mult = 1.0 + 0.5 * float(len(ancestors[nid]))
            # Incorporate variance instability bonus so noisier, lower-performing root stallers rank first
            var_factor = 1.0 + 5.0 * d_info["recent_variance"]
            d_info["bottleneck_score"] = float(
                d_info["weight"] * max(d_info["deficit"], 1e-4) * max(d_info["stagnation_severity"], 1e-4)
                * upstream_mult * var_factor
            )
            root_cause_nodes.append(nid)
        else:
            # Propagated stall caused by one or more stalling child sub-skills
            d_info["status"] = "stalling_propagated"
            d_info["is_root_cause_staller"] = False
            max_child_deficit = max(diag[ch]["deficit"] for ch in stalling_ch)
            excess_deficit = max(0.0, d_info["deficit"] - max_child_deficit)
            d_info["bottleneck_score"] = float(
                0.15 * d_info["weight"] * excess_deficit * max(d_info["stagnation_severity"], 1e-4)
            )
            propagated_nodes.append(nid)

    root_cause_nodes.sort(key=lambda nid: (-diag[nid]["bottleneck_score"], nid))
    propagated_nodes.sort(key=lambda nid: (-diag[nid]["bottleneck_score"], nid))

    plateau_detected = len(root_cause_nodes) > 0
    primary_bottleneck: str | None = root_cause_nodes[0] if plateau_detected else None

    # Step 3: Verified Refactored Skill-Hierarchy Plan with Minimum-Variance Bottleneck Isolation
    if plateau_detected and primary_bottleneck is not None:
        b = primary_bottleneck
        b_ancestors = ancestors[b]
        b_parents = list(parents_map[b])
        b_children = list(children_map[b])

        # Healthy / mastered non-ancestor nodes are frozen to eliminate gradient interference
        frozen_siblings = sorted(
            nid for nid in node_ids
            if nid != b and nid not in b_ancestors and not diag[nid]["is_stalling"]
        )

        # Build refactored DAG isolating the bottleneck via a dedicated gating & atomic decomposition subgraph
        gate_id = f"{b}__isolation_gate"
        probe_id = f"{b}__diagnostic_probe"
        drill_id = f"{b}__targeted_drill"
        added_nodes = [gate_id, probe_id, drill_id]

        refactored_nodes = sorted(set(node_ids) | set(added_nodes))
        refactored_edge_set: set[tuple[str, str]] = set()
        for u, v in edges_sorted:
            if v == b:
                # Reroute parent -> gate -> b (decouples bottleneck updates from sibling gradients)
                refactored_edge_set.add((u, gate_id))
            elif u == b:
                # Keep original sub-dependencies under targeted drill
                refactored_edge_set.add((drill_id, v))
            else:
                refactored_edge_set.add((u, v))
        refactored_edge_set.add((gate_id, b))
        refactored_edge_set.add((b, probe_id))
        refactored_edge_set.add((b, drill_id))
        refactored_edges = sorted(refactored_edge_set)

        ref_acyclic, ref_topo = _kahn_topological_sort(refactored_nodes, refactored_edges)
        all_preserved = set(node_ids).issubset(set(refactored_nodes))

        # Exact minimum-variance inverse-variance allocation (Gauss-Markov / Cauchy-Schwarz optimal):
        # Compute over the bottleneck's active cluster (bottleneck + its siblings/co-nodes)
        eps_var = 1e-6
        cluster_nodes = sorted(
            set([b] + [ch for p in b_parents for ch in children_map[p]] + [nid for nid in leaves])
        )
        sigmas_sq = {nid: float(diag[nid]["recent_variance"] + eps_var) for nid in cluster_nodes}
        m = len(cluster_nodes)
        pre_uniform_var = float(sum(sigmas_sq.values()) / float(m * m))
        inv_vars = {nid: 1.0 / sigmas_sq[nid] for nid in cluster_nodes}
        inv_sum = float(sum(inv_vars.values()))
        opt_weights = {nid: float(inv_vars[nid] / inv_sum) for nid in cluster_nodes}
        post_min_var = float(1.0 / inv_sum)
        var_red_ratio = float(max(0.0, (pre_uniform_var - post_min_var) / max(pre_uniform_var, 1e-12)))

        # Also isolate the bottleneck variance from its healthy cluster peers
        healthy_cluster = [nid for nid in cluster_nodes if nid != b and not diag[nid]["is_stalling"]]
        bottleneck_var = float(diag[b]["recent_variance"])
        healthy_mean_var = (
            float(np.mean([diag[nid]["recent_variance"] for nid in healthy_cluster]))
            if healthy_cluster
            else 0.0
        )

        # Decomposed atomic sub-skill variance allocation (probe gets cleaner deterministic check, drill isolates noise)
        var_reduction_verified = bool(post_min_var <= pre_uniform_var + 1e-12)

        refactored_plan: dict[str, Any] = {
            "action": "isolate_and_decompose_bottleneck",
            "isolated_bottleneck": b,
            "secondary_root_bottlenecks": root_cause_nodes[1:],
            "frozen_healthy_siblings": frozen_siblings,
            "rerouted_parents": b_parents,
            "delegated_children": b_children,
            "added_nodes": added_nodes,
            "refactored_node_count": len(refactored_nodes),
            "refactored_edges": [[u, v] for u, v in refactored_edges],
            "refactored_topological_order": ref_topo,
            "refactored_dag_is_acyclic": ref_acyclic,
            "all_original_skills_preserved": all_preserved,
            "minimum_variance_isolation": {
                "cluster_nodes": cluster_nodes,
                "node_recent_variances": {nid: float(diag[nid]["recent_variance"]) for nid in cluster_nodes},
                "optimal_inverse_variance_weights": opt_weights,
                "pre_isolation_uniform_composite_variance": pre_uniform_var,
                "post_isolation_min_composite_variance": post_min_var,
                "variance_reduction_ratio": var_red_ratio,
                "bottleneck_node_variance": bottleneck_var,
                "healthy_peer_mean_variance": healthy_mean_var,
                "variance_reduction_verified": var_reduction_verified,
            },
        }
        plan_verified = bool(ref_acyclic and all_preserved and var_reduction_verified)
    else:
        refactored_plan = {
            "action": "continue_joint_training",
            "isolated_bottleneck": None,
            "secondary_root_bottlenecks": [],
            "frozen_healthy_siblings": [],
            "added_nodes": [],
            "refactored_node_count": len(node_ids),
            "refactored_edges": [[u, v] for u, v in edges_sorted],
            "refactored_topological_order": topo_order,
            "refactored_dag_is_acyclic": True,
            "all_original_skills_preserved": True,
            "minimum_variance_isolation": {
                "cluster_nodes": node_ids,
                "variance_reduction_ratio": 0.0,
                "variance_reduction_verified": True,
            },
        }
        plan_verified = True

    return {
        "ok": True,
        "mode": "cogrow_plateau_refactor",
        "source": source,
        "preset": preset_used,
        "dag_verified_acyclic": acyclic,
        "node_count": len(node_ids),
        "edge_count": len(edges_sorted),
        "topological_order": topo_order,
        "roots": roots,
        "leaves": leaves,
        "window_size": int(win_size),
        "slope_threshold": slope_thr,
        "mastery_threshold": mastery_thr,
        "alpha": alpha,
        "z_critical_one_sided": z_crit,
        "plateau_detected": plateau_detected,
        "primary_bottleneck_node": primary_bottleneck,
        "root_cause_bottlenecks": root_cause_nodes,
        "propagated_stalling_nodes": propagated_nodes,
        "stalling_node_count": len(stalling_nodes),
        "node_diagnostics": diag,
        "refactored_plan": refactored_plan,
        "verified": bool(acyclic and plan_verified),
    }


# ===========================================================================
# Unified Fail-Closed Dispatchers & Aliases
# ===========================================================================
def tool_jepa_neural_compression_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "jepa_360_collapse_audit":
            return _finalize_result(solve_jepa_360_collapse_audit(params))
        if m == "arithmetic_coding_compress":
            return _finalize_result(solve_arithmetic_coding_compress(params))
        if m == "r3gan2_magnitude_audit":
            return _finalize_result(solve_r3gan2_magnitude_audit(params))
        if m == "cogrow_plateau_refactor":
            return _finalize_result(solve_cogrow_plateau_refactor(params))
        return _fail(
            f"Unknown jepa_neural_compression_oracle mode '{m}'; expected one of: "
            "jepa_360_collapse_audit, arithmetic_coding_compress, r3gan2_magnitude_audit, cogrow_plateau_refactor"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_jepa_neural_compression_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode', 'params'}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to an object")
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(args).__name__}")

        raw_mode = payload.get("mode")
        if not isinstance(raw_mode, str) or not raw_mode.strip():
            return _fail("Missing or invalid required string argument 'mode'")
        if len(raw_mode) > MAX_STRING_LEN:
            return _fail(f"Argument 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        mode = raw_mode.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}")
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_jepa_neural_compression_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_jepa_neural_compression_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`schema`, `demo`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 4 oracle modes."""
    jepa_col = tool_jepa_neural_compression_oracle(
        "jepa_360_collapse_audit",
        {"preset": "rank1_collapsed", "n_samples": 64, "dim": 16, "noise_std": 1e-4, "seed": 42},
    )
    jepa_iso = tool_jepa_neural_compression_oracle(
        "jepa_360_collapse_audit",
        {"preset": "isotropic_sphere", "n_samples": 64, "dim": 16, "seed": 42},
    )
    codec_code = tool_jepa_neural_compression_oracle(
        "arithmetic_coding_compress",
        {"op": "roundtrip", "preset": "structured_code", "order": 2},
    )
    codec_rand = tool_jepa_neural_compression_oracle(
        "arithmetic_coding_compress",
        {"op": "roundtrip", "preset": "random_bytes", "preset_bytes": 512, "order": 2, "seed": 42},
    )
    r3gan_exp = tool_jepa_neural_compression_oracle(
        "r3gan2_magnitude_audit",
        {"preset": "exploding_2d_activations", "length": 128, "channels": 16, "seed": 42},
    )
    cogrow_stall = tool_jepa_neural_compression_oracle(
        "cogrow_plateau_refactor",
        {"preset": "stalling_leaf_bottleneck"},
    )

    checks = {
        "jepa_catches_rank1_and_restores": bool(
            jepa_col.get("ok")
            and jepa_col.get("collapse_detected") is True
            and jepa_col.get("rankme_before", 99.0) < 1.5
            and jepa_col.get("rankme_after", 0.0) > 14.5
            and jepa_col.get("restoration_verified") is True
        ),
        "jepa_isotropic_healthy": bool(
            jepa_iso.get("ok")
            and jepa_iso.get("collapse_detected") is False
            and jepa_iso.get("rankme_before", 0.0) > 13.0
        ),
        "arithmetic_code_lossless_compression": bool(
            codec_code.get("ok")
            and codec_code.get("roundtrip_exact") is True
            and codec_code.get("compression_ratio", 0.0) > 3.0
        ),
        "arithmetic_random_lossless_exact": bool(
            codec_rand.get("ok")
            and codec_rand.get("roundtrip_exact") is True
        ),
        "r3gan2_cures_explosion_to_unit_norm": bool(
            r3gan_exp.get("ok")
            and r3gan_exp.get("explosion_detected") is True
            and r3gan_exp.get("stability_restored") is True
            and r3gan_exp.get("stream_projected_diagnostics", {}).get("unit_norm_max_error", 1.0) < 1e-10
        ),
        "cogrow_pinpoints_exact_bottleneck": bool(
            cogrow_stall.get("ok")
            and cogrow_stall.get("plateau_detected") is True
            and cogrow_stall.get("primary_bottleneck_node") == "symbolic_invariant_repair"
            and cogrow_stall.get("verified") is True
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": ORACLE_NAME,
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "jepa_rank1_rankme_before": jepa_col.get("rankme_before"),
                "jepa_rank1_rankme_after": jepa_col.get("rankme_after"),
                "jepa_rank1_unif_before": jepa_col.get("uniformity_loss_before"),
                "jepa_rank1_unif_after": jepa_col.get("uniformity_loss_after"),
                "jepa_isotropic_rankme": jepa_iso.get("rankme_before"),
                "codec_code_compression_ratio": codec_code.get("compression_ratio"),
                "codec_code_bits_per_byte": codec_code.get("bits_per_byte"),
                "codec_code_shannon_H0": codec_code.get("shannon_H0_bpb"),
                "codec_code_shannon_H1": codec_code.get("shannon_H1_bpb"),
                "codec_code_roundtrip_exact": codec_code.get("roundtrip_exact"),
                "codec_random_roundtrip_exact": codec_rand.get("roundtrip_exact"),
                "r3gan2_raw_rms_growth": r3gan_exp.get("stream_raw_diagnostics", {}).get("rms_growth_ratio"),
                "r3gan2_proj_unit_norm_err": r3gan_exp.get("stream_projected_diagnostics", {}).get("unit_norm_max_error"),
                "cogrow_primary_bottleneck": cogrow_stall.get("primary_bottleneck_node"),
                "cogrow_var_reduction_ratio": cogrow_stall.get("refactored_plan", {})
                .get("minimum_variance_isolation", {})
                .get("variance_reduction_ratio"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave 17 Tool #64: Deterministic 360°-JEPA Latent Collapse Geometry, "
            "R3GAN2 Magnitude Normalizer, CoGrow Plateau Refactorer & Lossless Arithmetic-Coding Oracle"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 4 modes.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle call via mode and JSON params.")
    p_run.add_argument("--mode", required=True, type=str, help="Oracle mode name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of mode parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(OPENAI_JEPA_NEURAL_COMPRESSION_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #64 JEPA & Neural Compression Oracle DEMO] "
                f"JEPA_RankMe={s['jepa_rank1_rankme_before']:.2f}->{s['jepa_rank1_rankme_after']:.2f} "
                f"(iso={s['jepa_isotropic_rankme']:.2f}) | "
                f"AC_PPM2={s['codec_code_compression_ratio']:.2f}x ({s['codec_code_bits_per_byte']:.2f} bpb, "
                f"H0={s['codec_code_shannon_H0']:.2f}, H1={s['codec_code_shannon_H1']:.2f}, exact={s['codec_code_roundtrip_exact']}) | "
                f"R3GAN2_growth={s['r3gan2_raw_rms_growth']:.1f}x->err={s['r3gan2_proj_unit_norm_err']:.1e} | "
                f"CoGrow_bottleneck={s['cogrow_primary_bottleneck']} (varRed={s['cogrow_var_reduction_ratio']:.2%}) | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_jepa_neural_compression_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
