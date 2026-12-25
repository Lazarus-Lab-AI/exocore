#!/usr/bin/env python3
"""Wave-40A — Tool #112 / Super-Engine #66: Information Geometry, Exact
Fisher-Rao Natural Gradient, Log-Stabilized Sinkhorn Optimal Transport /
Wasserstein-2 Barycenters & OT Conditional Flow Matching (`OT-CFM`) Engine.

Pure Python Stdlib + NumPy ONLY (ZERO SciPy, ZERO eval/exec/compile/__import__,
ZERO pickle/marshal/yaml/subprocess/shell=True/network I/O, strict finite JSON
`allow_nan=False`, Owner-Sovereign `base_weight_mutation == 0.0`).

Core Mathematical Subsystems:
  1. Exact Fisher-Rao Metric & Riemannian Natural Gradient Descent
     (`natural_gradient_optimize`):
     - Exact closed-form Fisher Information Matrix g(theta) and inverse
       g^{-1}(theta) for Univariate Gaussian (mean-std, mean-var, mean-log-std,
       canonical exponential natural parameters, coupled nonlinear chart),
       Multivariate Gaussian (diagonal and full SPD covariance via exact
       Slepian-Bangs formula), and Categorical Simplex (probability chart with
       closed-form Sherman-Morrison inverse and dual softmax logit chart).
     - Proves exact reparameterization invariance of the natural gradient
       tilde_grad(L) = g^{-1}(theta) grad(L) under nonlinear coordinate change
       phi = h(theta) (exact tangent pushforward < 1e-12, first-order discrete
       step invariance < 1e-8, and continuous RK4 trajectory invariance < 1e-9),
       contrasted against Euclidean gradient descent's large coordinate drift.
     - Proves >= 3x faster convergence (typically > 20x) than optimally tuned
       Euclidean gradient descent on severely ill-conditioned Gaussian scales
       (sigma_1 << sigma_2).

  2. Amari alpha-Divergences, Dualistically Flat (e, m)-Geodesics & Exact
     Generalized Pythagorean Theorem (`amari_duality_pythagorean`):
     - Numerically stabilized Amari alpha-divergence D^(alpha)(p || q) with
       exact duality D^(alpha)(p || q) == D^(-alpha)(q || p), smooth limit
       continuity at alpha = +/-1 (forward/reverse KL), alpha = 0 (4*Hellinger^2),
       and alpha = +/-3 (Pearson/Neyman chi-squared).
     - Exact damped-Newton I-projection onto a linear m-family
       M = {q in Delta : A q = b} and exact M-projection onto an exponential
       e-family E = {q_theta propto b * exp(F^T theta)}, verifying the exact
       generalized Pythagorean theorem
           D_KL(p || r) = D_KL(p || q*) + D_KL(q* || r)   (< 1e-12)
       and exact Fisher-Rao orthogonality of dual geodesics at q* (< 1e-12).
     - Exact Fisher-Rao geodesic distance
           d_FR(p, q) = 2 * arccos(sum_i sqrt(p_i * q_i))
       verified against numerical Riemannian arc-length integration along the
       spherical Levi-Civita geodesic gamma^(0)(t).

  3. Log-Domain Stabilized Sinkhorn Entropic Optimal Transport & Wasserstein-2
     Barycenters (`sinkhorn_ot_and_barycenter`):
     - Overflow/underflow-proof log-sum-exp Sinkhorn-Knopp optimal transport
       plan P matching marginals (row sums == a, col sums == b to < 1e-10)
       with zero primal-dual gap, handling sparse/zero support entries safely.
     - Exact debiased Sinkhorn divergence
           S_eps(a, b) = OT_eps(a, b) - 0.5*OT_eps(a, a) - 0.5*OT_eps(b, b) >= 0
       satisfying S_eps(a, a) == 0 to < 1e-13 and exact symmetry.
     - Exact log-domain Wasserstein-2 barycenter (Benamou et al. IBP + Janati
       et al. exact self-debiasing potential) proving sharp unimodal midpoint
       translation and coherent bimodal peak transport vs smeared Euclidean
       mixtures.

  4. Optimal-Transport Conditional Flow Matching (`OT-CFM`) & Exact Continuous
     Normalizing Flow Density Conservation (`ot_flow_matching_verify`):
     - Exact analytical Brenier/Monge affine transport map between general
       non-commuting d-dimensional Gaussians:
           T(x) = mu_1 + Sigma_0^{-1/2} (Sigma_0^{1/2} Sigma_1 Sigma_0^{1/2})^{1/2}
                         Sigma_0^{-1/2} (x - mu_0)
       verifying exact Bures-Wasserstein W_2^2 distance (< 1e-12) and exact
       covariance pushforward A Sigma_0 A = Sigma_1.
     - Exact McCann straight-line displacement interpolation
       x_t = (1 - t) x_0 + t x_1 and Eulerian OT-CFM velocity field v_t(x),
       integrated via augmented RK4 ODE with instantaneous change-of-variables
           d/dt log p_t(x_t) = -Tr(grad_x v_t(x_t))
       verifying exact terminal & midpoint log-density parity (< 1e-10),
       forward-backward ODE invertibility, optimal Benamou-Brenier kinetic
       action A_OT-CFM == W_2^2 < A_I-CFM, and exact OT-CFM OLS regression
       recovery.

  5. OpenAI Tool Schema (`OPENAI_TOOL_SCHEMA` / `INFO_GEOM_NATGRAD_OT_TOOL_SCHEMA`),
     Fail-Closed Dispatcher (`dispatch_info_geom_natgrad_ot` / `run_tool`),
     CLI (`--certify`, `--verify-receipt`, `--schema`, `--action`, `--demo`),
     and 14-Invariant Tamper-Evident SHA-256 Certification Receipt.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

MODULE_NAME = "information_geometry_riemannian_natgrad_and_ot_flow_engine"
MODULE_VERSION = "1.0.0"
WAVE_TAG = "Wave-40A"
TOOL_NUMBER = 112
ENGINE_NUMBER = 66
ENGINE_ID = "super_engine_66"
SCHEMA_VERSION = "exocore.information_geometry_riemannian_natgrad_and_ot_flow_engine.v1"
RECEIPT_SCHEMA_VERSION = "exocore.info_geom_natgrad_ot_flow_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "info_geom_natgrad_ot_flow_cert.json"
DEFAULT_SEED = 20264001

VALID_ACTIONS: tuple[str, ...] = (
    "natural_gradient_optimize",
    "amari_duality_pythagorean",
    "sinkhorn_ot_and_barycenter",
    "ot_flow_matching_verify",
    "certify_info_geom_ot_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 512
MAX_NESTING_DEPTH = 24
MAX_TOTAL_PARAM_NODES = 25_000
MAX_SAFE_MAGNITUDE = 1.0e100
MAX_GAUSS_DIM = 16
MAX_SIMPLEX_DIM = 128
MAX_CONSTRAINTS = 32
MAX_OPT_ITERS = 10_000
MAX_SINKHORN_N = 160
MAX_SINKHORN_ITERS = 8_000
MAX_BARYCENTER_DISTS = 16
MAX_BARYCENTER_ITERS = 2_000
MAX_OT_CFM_DIM = 12
MAX_OT_CFM_SAMPLES = 256
MAX_RK4_STEPS = 1_000
MAX_GEODESIC_STEPS = 201

_UNSET: Any = object()


class InfoGeomOTError(ValueError):
    """Fail-closed domain or input validation error."""


def owner_sovereign_contract() -> dict[str, Any]:
    return {
        "owner_sovereign_mode": True,
        "base_weight_mutation": 0.0,
        "hard_override_triggered": False,
        "hard_overrides_disabled": True,
        "read_only_telemetry": True,
        "can_refuse": False,
        "can_override_owner": False,
        "dynamic_code_exec_disabled": True,
        "network_io_disabled": True,
        "strict_finite_json": True,
    }


OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = owner_sovereign_contract()


def validate_owner_sovereign_contract(contract: Mapping[str, Any]) -> bool:
    if not isinstance(contract, Mapping):
        return False
    expected = owner_sovereign_contract()
    for key, val in expected.items():
        if key not in contract or contract[key] != val:
            return False
    return True


# ---------------------------------------------------------------------------
# Strict Finite JSON, Input Sanitization & Canonical SHA-256 Utilities
# ---------------------------------------------------------------------------


def _assert_finite_number(val: Any, name: str = "value") -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise InfoGeomOTError(f"{name} must be a finite real number.")
    fval = float(val)
    if not math.isfinite(fval) or abs(fval) > MAX_SAFE_MAGNITUDE:
        raise InfoGeomOTError(f"{name} must be finite and within safe magnitude.")
    return fval


def _assert_bool(val: Any, name: str = "flag") -> bool:
    if not isinstance(val, bool):
        raise InfoGeomOTError(f"{name} must be a boolean.")
    return val


def _assert_str(val: Any, name: str = "value", *, max_len: int = 256) -> str:
    if not isinstance(val, str):
        raise InfoGeomOTError(f"{name} must be a string.")
    if len(val) > max_len:
        raise InfoGeomOTError(f"{name} exceeds maximum length {max_len}.")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str = "value") -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise InfoGeomOTError(f"{name} must be an integer.")
    ival = int(val)
    if ival < lo or ival > hi:
        raise InfoGeomOTError(f"{name} must be in [{lo}, {hi}], got {ival}.")
    return ival


def _assert_float_range(
    val: Any,
    lo: float,
    hi: float,
    name: str = "value",
    *,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> float:
    fval = _assert_finite_number(val, name)
    if (fval < lo) or (not lo_inclusive and fval <= lo):
        raise InfoGeomOTError(f"{name} must be {'>=' if lo_inclusive else '>'} {lo}, got {fval}.")
    if (fval > hi) or (not hi_inclusive and fval >= hi):
        raise InfoGeomOTError(f"{name} must be {'<=' if hi_inclusive else '<'} {hi}, got {fval}.")
    return fval


def _assert_1d_float_array(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_SINKHORN_N,
    lo: float = -1.0e12,
    hi: float = 1.0e12,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> np.ndarray:
    if isinstance(val, np.ndarray):
        if val.ndim != 1:
            raise InfoGeomOTError(f"{name} must be a 1D sequence of finite numbers.")
        seq: Sequence[Any] = val.tolist()
    elif isinstance(val, (list, tuple)):
        seq = val
    else:
        raise InfoGeomOTError(f"{name} must be a 1D list of finite numbers.")
    if len(seq) < min_len or len(seq) > max_len:
        raise InfoGeomOTError(f"{name} length must be in [{min_len}, {max_len}], got {len(seq)}.")
    out = np.empty(len(seq), dtype=np.float64)
    for i, item in enumerate(seq):
        out[i] = _assert_float_range(
            item, lo, hi, f"{name}[{i}]", lo_inclusive=lo_inclusive, hi_inclusive=hi_inclusive
        )
    return out


def _assert_2d_float_array(
    val: Any,
    name: str,
    *,
    min_rows: int = 1,
    max_rows: int = MAX_SINKHORN_N,
    min_cols: int = 1,
    max_cols: int = MAX_SINKHORN_N,
    lo: float = -1.0e12,
    hi: float = 1.0e12,
) -> np.ndarray:
    if isinstance(val, np.ndarray):
        if val.ndim != 2:
            raise InfoGeomOTError(f"{name} must be a 2D matrix of finite numbers.")
        rows_raw: Sequence[Any] = val.tolist()
    elif isinstance(val, (list, tuple)):
        rows_raw = val
    else:
        raise InfoGeomOTError(f"{name} must be a 2D list of finite numbers.")
    nrows = len(rows_raw)
    if nrows < min_rows or nrows > max_rows:
        raise InfoGeomOTError(f"{name} row count must be in [{min_rows}, {max_rows}], got {nrows}.")
    if not isinstance(rows_raw[0], (list, tuple)):
        raise InfoGeomOTError(f"{name} must contain row lists.")
    ncols = len(rows_raw[0])
    if ncols < min_cols or ncols > max_cols:
        raise InfoGeomOTError(f"{name} col count must be in [{min_cols}, {max_cols}], got {ncols}.")
    out = np.empty((nrows, ncols), dtype=np.float64)
    for r, row in enumerate(rows_raw):
        if not isinstance(row, (list, tuple)) or len(row) != ncols:
            raise InfoGeomOTError(f"{name} row {r} must have length {ncols}.")
        for c, item in enumerate(row):
            out[r, c] = _assert_float_range(item, lo, hi, f"{name}[{r},{c}]")
    return out


def _assert_probability_vector(
    val: Any,
    name: str,
    *,
    min_len: int = 2,
    max_len: int = MAX_SINKHORN_N,
    strictly_positive: bool = True,
) -> np.ndarray:
    arr = _assert_1d_float_array(
        val,
        name,
        min_len=min_len,
        max_len=max_len,
        lo=0.0,
        hi=1.0e12,
        lo_inclusive=not strictly_positive,
    )
    total = float(np.sum(arr))
    if not math.isfinite(total) or total <= 0.0:
        raise InfoGeomOTError(f"{name} must have strictly positive total mass.")
    if abs(total - 1.0) > 1e-6:
        raise InfoGeomOTError(f"{name} probabilities must sum to 1.0 (got {total}).")
    normed = arr / total
    if strictly_positive and float(np.min(normed)) <= 0.0:
        raise InfoGeomOTError(f"{name} must lie in the strictly positive simplex interior.")
    return normed


def _assert_spd_matrix(val: Any, name: str, *, max_dim: int = MAX_GAUSS_DIM) -> np.ndarray:
    mat = _assert_2d_float_array(
        val, name, min_rows=1, max_rows=max_dim, min_cols=1, max_cols=max_dim
    )
    if mat.shape[0] != mat.shape[1]:
        raise InfoGeomOTError(f"{name} must be square, got shape {mat.shape}.")
    asym = float(np.max(np.abs(mat - mat.T)))
    if asym > 1e-8 * max(1.0, float(np.max(np.abs(mat)))):
        raise InfoGeomOTError(f"{name} must be symmetric (max asymmetry {asym:.3e}).")
    sym = 0.5 * (mat + mat.T)
    eigvals = np.linalg.eigvalsh(sym)
    if float(np.min(eigvals)) <= 1e-12:
        raise InfoGeomOTError(
            f"{name} must be strictly symmetric positive definite (min eigenvalue {float(np.min(eigvals)):.3e})."
        )
    return sym


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], action: str) -> None:
    extra = sorted(set(params.keys()) - allowed)
    if extra:
        raise InfoGeomOTError(f"Unsupported parameters for {action}: {extra}")


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    s = _assert_str(raw_out, "out_path", max_len=1024).strip()
    if not s or "\x00" in s:
        raise InfoGeomOTError("out_path must be a non-empty valid path string.")
    p = Path(s)
    if ".." in p.parts:
        raise InfoGeomOTError("Path traversal ('..') is forbidden in out_path.")
    resolved = (p if p.is_absolute() else (LAB_ROOT / p)).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise InfoGeomOTError("out_path must resolve strictly inside the workspace root.") from exc
    return resolved


def _sanitize_for_strict_json(obj: Any, *, depth: int = 0) -> Any:
    if depth > MAX_NESTING_DEPTH:
        raise InfoGeomOTError("Nested JSON structure exceeds maximum safe depth.")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise InfoGeomOTError(f"Non-finite floating-point value detected: {fval!r}")
        if fval == 0.0:
            return 0.0
        return fval
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist(), depth=depth + 1)
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(item, depth=depth + 1) for item in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise InfoGeomOTError(f"JSON object keys must be strings, got {type(k).__name__}.")
            out[k] = _sanitize_for_strict_json(v, depth=depth + 1)
        return out
    raise InfoGeomOTError(f"Unsupported non-JSON value type: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=sort_keys, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    encoded = _strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_input_structure(obj: Any, *, max_nodes: int = MAX_TOTAL_PARAM_NODES) -> None:
    count = 0
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        count += 1
        if count > max_nodes:
            raise InfoGeomOTError("Input structure exceeds maximum allowed node count.")
        if depth > MAX_NESTING_DEPTH:
            raise InfoGeomOTError("Input structure exceeds maximum nesting depth.")
        if isinstance(cur, float) and not math.isfinite(cur):
            raise InfoGeomOTError("Input contains non-finite float (NaN or Inf).")
        if isinstance(cur, str) and len(cur) > MAX_STRING_LEN:
            raise InfoGeomOTError("Input string exceeds maximum safe length.")
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str) or len(k) > 256:
                    raise InfoGeomOTError("Invalid parameter key.")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))


def _error_response(message: str, *, action: str = "", code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    msg = str(message).strip()
    if len(msg) > MAX_ERROR_CHARS:
        msg = msg[:MAX_ERROR_CHARS] + "..."
    return {
        "ok": False,
        "error": msg,
        "error_code": code,
        "action": action,
        "module": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Shared Pure-NumPy Mathematical Primitives
# ---------------------------------------------------------------------------


def _logsumexp(arr: np.ndarray, axis: int | None = None, keepdims: bool = False) -> np.ndarray:
    """Overflow/underflow-safe log-sum-exp in pure NumPy."""
    a = np.asarray(arr, dtype=np.float64)
    amax = np.max(a, axis=axis, keepdims=True)
    # Guard all -inf slice without NaN
    safe_amax = np.where(np.isfinite(amax), amax, 0.0)
    summed = np.sum(np.exp(a - safe_amax), axis=axis, keepdims=True)
    res = safe_amax + np.log(summed)
    if not keepdims:
        if axis is None:
            return np.asarray(float(res.reshape(-1)[0]), dtype=np.float64)
        return np.squeeze(res, axis=axis)
    return res


def _spd_sqrt_and_inv_sqrt(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (cov^{1/2}, cov^{-1/2}, eigvals, eigvecs) for SPD matrix via eigh."""
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if float(np.min(eigvals)) <= 1e-12:
        raise InfoGeomOTError("Matrix must be strictly positive definite.")
    sqrt_e = np.sqrt(eigvals)
    inv_sqrt_e = 1.0 / sqrt_e
    cov_sqrt = (eigvecs * sqrt_e) @ eigvecs.T
    cov_inv_sqrt = (eigvecs * inv_sqrt_e) @ eigvecs.T
    cov_sqrt = 0.5 * (cov_sqrt + cov_sqrt.T)
    cov_inv_sqrt = 0.5 * (cov_inv_sqrt + cov_inv_sqrt.T)
    return cov_sqrt, cov_inv_sqrt, eigvals, eigvecs


def _multivariate_gaussian_log_pdf(x: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Exact log N(x | mu, cov) for x of shape (..., d)."""
    x_arr = np.asarray(x, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    d = mu_arr.shape[0]
    sym = 0.5 * (cov + cov.T)
    chol = np.linalg.cholesky(sym)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    diff = x_arr - mu_arr
    # Solve L y = diff^T for batched vectors
    orig_shape = diff.shape[:-1]
    diff_2d = diff.reshape(-1, d).T
    sol = np.linalg.solve(chol, diff_2d)
    quad = np.sum(sol * sol, axis=0)
    logp = -0.5 * (d * math.log(2.0 * math.pi) + log_det + quad)
    if not orig_shape:
        return np.asarray(float(logp[0]), dtype=np.float64)
    return logp.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Subsystem 1: Exact Fisher-Rao Metric & Natural Gradient Descent
# ---------------------------------------------------------------------------


def fisher_matrix_univariate_gaussian(
    mu: float,
    sigma: float,
    *,
    parameterization: str = "mean_std",
    couple_beta: float = 0.5,
    couple_gamma: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form Fisher Information Matrix g(theta) and inverse g^{-1}(theta)
    for N(mu, sigma^2) under multiple exact coordinate charts.
    """
    m = _assert_finite_number(mu, "mu")
    s = _assert_float_range(sigma, 1e-8, 1e6, "sigma", lo_inclusive=False)
    v = s * s
    if parameterization == "mean_std":
        g = np.array([[1.0 / v, 0.0], [0.0, 2.0 / v]], dtype=np.float64)
        g_inv = np.array([[v, 0.0], [0.0, 0.5 * v]], dtype=np.float64)
        return g, g_inv
    if parameterization == "mean_var":
        g = np.array([[1.0 / v, 0.0], [0.0, 1.0 / (2.0 * v * v)]], dtype=np.float64)
        g_inv = np.array([[v, 0.0], [0.0, 2.0 * v * v]], dtype=np.float64)
        return g, g_inv
    if parameterization == "mean_log_std":
        g = np.array([[1.0 / v, 0.0], [0.0, 2.0]], dtype=np.float64)
        g_inv = np.array([[v, 0.0], [0.0, 0.5]], dtype=np.float64)
        return g, g_inv
    if parameterization == "natural":
        # eta = (mu / sigma^2, -1 / (2 sigma^2)); g_eta = Hess(psi(eta)) = Cov(x, x^2)
        g = np.array(
            [
                [v, 2.0 * m * v],
                [2.0 * m * v, 4.0 * m * m * v + 2.0 * v * v],
            ],
            dtype=np.float64,
        )
        # Exact closed-form inverse via 2x2 determinant det(g) = 2 v^3
        det = 2.0 * v * v * v
        g_inv = np.array(
            [
                [(4.0 * m * m * v + 2.0 * v * v) / det, (-2.0 * m * v) / det],
                [(-2.0 * m * v) / det, v / det],
            ],
            dtype=np.float64,
        )
        return g, g_inv
    if parameterization == "coupled_nonlinear":
        # phi = h(mu, sigma) = (mu + beta * sigma^2, log(sigma) + gamma * mu)
        # J_h = d(phi)/d(mu, sigma) = [[1, 2*beta*sigma], [gamma, 1/sigma]]
        j_h = np.array([[1.0, 2.0 * couple_beta * s], [couple_gamma, 1.0 / s]], dtype=np.float64)
        det_j = float(np.linalg.det(j_h))
        if abs(det_j) < 1e-10:
            raise InfoGeomOTError("Singular Jacobian in coupled_nonlinear Gaussian chart.")
        j_inv = np.linalg.inv(j_h)
        g_base = np.array([[1.0 / v, 0.0], [0.0, 2.0 / v]], dtype=np.float64)
        g_base_inv = np.array([[v, 0.0], [0.0, 0.5 * v]], dtype=np.float64)
        g_phi = j_inv.T @ g_base @ j_inv
        g_phi_inv = j_h @ g_base_inv @ j_h.T
        return 0.5 * (g_phi + g_phi.T), 0.5 * (g_phi_inv + g_phi_inv.T)
    raise InfoGeomOTError(f"Unsupported univariate Gaussian parameterization: {parameterization!r}")


def fisher_matrix_multivariate_gaussian(
    mu: Sequence[float] | np.ndarray,
    cov_or_std: Sequence[Any] | np.ndarray,
    *,
    diagonal: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form Fisher Information Matrix for d-D Multivariate Gaussian.

    - If `diagonal=True`: `cov_or_std` is standard deviation vector sigma in R^d_{>0},
      parameter vector theta = [mu_1..mu_d, sigma_1..sigma_d].
      g(theta) = diag(1/sigma_1^2, ..., 1/sigma_d^2, 2/sigma_1^2, ..., 2/sigma_d^2).
    - If `diagonal=False`: `cov_or_std` is full SPD covariance Sigma in R^{d x d},
      parameter vector theta = [mu_1..mu_d, vech(Sigma)] (upper-triangular entries),
      using the exact Slepian-Bangs formula:
        g_{mu, mu} = Sigma^{-1},  g_{mu, Sigma} = 0,
        [g_{Sigma, Sigma}]_{a, b} = 0.5 * Tr(Sigma^{-1} E_a Sigma^{-1} E_b).
    """
    mu_arr = _assert_1d_float_array(mu, "mu", min_len=1, max_len=MAX_GAUSS_DIM)
    d = mu_arr.shape[0]
    if diagonal:
        sig = _assert_1d_float_array(
            cov_or_std, "sigma", min_len=d, max_len=d, lo=1e-8, hi=1e6, lo_inclusive=False
        )
        inv_v = 1.0 / (sig * sig)
        diag_g = np.concatenate([inv_v, 2.0 * inv_v])
        diag_ginv = np.concatenate([sig * sig, 0.5 * sig * sig])
        return np.diag(diag_g), np.diag(diag_ginv)

    cov = _assert_spd_matrix(cov_or_std, "cov", max_dim=MAX_GAUSS_DIM)
    if cov.shape[0] != d:
        raise InfoGeomOTError(f"cov shape {cov.shape} does not match mu dimension {d}.")
    cov_inv = np.linalg.inv(cov)
    cov_inv = 0.5 * (cov_inv + cov_inv.T)

    # Symmetric basis matrices E_a for upper-triangular vech(Sigma)
    basis: list[np.ndarray] = []
    for i in range(d):
        for j in range(i, d):
            e_mat = np.zeros((d, d), dtype=np.float64)
            e_mat[i, j] = 1.0
            e_mat[j, i] = 1.0
            basis.append(e_mat)
    m_cov = len(basis)
    # Precompute C_a = Sigma^{-1} E_a
    c_mats = [cov_inv @ e_mat for e_mat in basis]
    g_cov = np.empty((m_cov, m_cov), dtype=np.float64)
    for a in range(m_cov):
        ca = c_mats[a]
        for b in range(a, m_cov):
            # Tr(C_a C_b) = sum(C_a * C_b^T)
            val = 0.5 * float(np.sum(ca * c_mats[b].T))
            g_cov[a, b] = val
            g_cov[b, a] = val
    n_tot = d + m_cov
    g = np.zeros((n_tot, n_tot), dtype=np.float64)
    g[:d, :d] = cov_inv
    g[d:, d:] = g_cov
    g_cov_inv = np.linalg.inv(g_cov)
    g_cov_inv = 0.5 * (g_cov_inv + g_cov_inv.T)
    g_inv = np.zeros((n_tot, n_tot), dtype=np.float64)
    g_inv[:d, :d] = cov
    g_inv[d:, d:] = g_cov_inv
    return g, g_inv


def fisher_matrix_categorical(
    probs: Sequence[float] | np.ndarray,
    *,
    parameterization: str = "simplex",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form Fisher Information Matrix on Categorical Simplex Delta^{K-1}.

    - `parameterization == "simplex"` (coordinates p_1..p_{K-1}, p_K = 1 - sum p_i):
        g_{ij}(p) = delta_{ij} / p_i + 1 / p_K
        g^{-1}(p) = diag(p_{1:K-1}) - p_{1:K-1} p_{1:K-1}^T   (exact Sherman-Morrison)
    - `parameterization == "logits"` (natural softmax coords z_i = log(p_i / p_K), z_K = 0):
        g_z(z) = diag(p_{1:K-1}) - p_{1:K-1} p_{1:K-1}^T = g_p(p)^{-1}
        g_z^{-1}(z) = g_p(p)
    """
    p = _assert_probability_vector(probs, "probs", min_len=2, max_len=MAX_SIMPLEX_DIM, strictly_positive=True)
    p_red = p[:-1]
    p_last = float(p[-1])
    g_simplex = np.diag(1.0 / p_red) + (1.0 / p_last) * np.ones((p_red.size, p_red.size), dtype=np.float64)
    g_simplex_inv = np.diag(p_red) - np.outer(p_red, p_red)
    if parameterization == "simplex":
        return g_simplex, g_simplex_inv
    if parameterization == "logits":
        return g_simplex_inv, g_simplex
    raise InfoGeomOTError(f"Unsupported categorical parameterization: {parameterization!r}")


def _univariate_gaussian_kl_and_grad(
    mu: float, sigma: float, mu_target: float, sigma_target: float
) -> tuple[float, np.ndarray]:
    """Exact forward KL D_KL(N(mu*, sigma*^2) || N(mu, sigma^2)) and grad wrt (mu, sigma)."""
    s2 = sigma * sigma
    st2 = sigma_target * sigma_target
    diff = mu - mu_target
    kl = math.log(sigma / sigma_target) + (st2 + diff * diff) / (2.0 * s2) - 0.5
    d_mu = diff / s2
    d_sigma = (1.0 / sigma) - (st2 + diff * diff) / (s2 * sigma)
    return float(kl), np.array([d_mu, d_sigma], dtype=np.float64)


def _coupled_h_forward(mu: float, sigma: float, beta: float, gamma: float) -> np.ndarray:
    """Nonlinear diffeomorphism phi = h(mu, sigma) = (mu + beta*sigma^2, log(sigma) + gamma*mu)."""
    return np.array([mu + beta * sigma * sigma, math.log(sigma) + gamma * mu], dtype=np.float64)


def _coupled_h_jacobian(mu: float, sigma: float, beta: float, gamma: float) -> np.ndarray:
    """Exact Jacobian J_h = d(phi)/d(mu, sigma)."""
    _ = mu
    return np.array([[1.0, 2.0 * beta * sigma], [gamma, 1.0 / sigma]], dtype=np.float64)


def _coupled_h_inverse(
    phi: np.ndarray, beta: float, gamma: float, *, init_sigma: float = 1.0
) -> tuple[float, float]:
    """Invert phi = (mu + beta*sigma^2, log(sigma) + gamma*mu) to machine precision via Newton."""
    phi1 = float(phi[0])
    phi2 = float(phi[1])
    # Eliminate mu = phi1 - beta * sigma^2 => f(sigma) = log(sigma) + gamma*(phi1 - beta*sigma^2) - phi2 = 0
    # Work in rho = log(sigma) so sigma = exp(rho) > 0 always:
    # F(rho) = rho + gamma*phi1 - gamma*beta*exp(2*rho) - phi2 = 0
    # F'(rho) = 1 - 2*gamma*beta*exp(2*rho)
    rho = math.log(max(init_sigma, 1e-4))
    for _ in range(60):
        e2r = math.exp(min(2.0 * rho, 80.0))
        f_val = rho + gamma * phi1 - gamma * beta * e2r - phi2
        df_val = 1.0 - 2.0 * gamma * beta * e2r
        if abs(df_val) < 1e-12:
            raise InfoGeomOTError("Degenerate inverse in coupled nonlinear coordinate chart.")
        step = f_val / df_val
        rho -= max(-1.0, min(1.0, step))
        if abs(f_val) < 1e-14:
            break
    sigma = math.exp(rho)
    mu = phi1 - beta * sigma * sigma
    return float(mu), float(sigma)


def verify_reparameterization_invariance(
    *,
    mu_init: float = 1.8,
    sigma_init: float = 0.65,
    mu_target: float = -0.9,
    sigma_target: float = 1.45,
    couple_beta: float = 0.35,
    couple_gamma: float = 0.25,
    flow_horizon: float = 1.6,
    rk4_steps: int = 640,
    first_order_eta: float = 1.0e-6,
) -> dict[str, Any]:
    """Prove exact reparameterization invariance of Natural Gradient Descent under
    nonlinear coordinate changes (coupled nonlinear Gaussian chart + canonical
    exponential chart + categorical simplex <-> softmax logits), contrasted against
    Euclidean Gradient Descent.
    """
    m0 = _assert_finite_number(mu_init, "mu_init")
    s0 = _assert_float_range(sigma_init, 1e-4, 1e3, "sigma_init")
    mt = _assert_finite_number(mu_target, "mu_target")
    st = _assert_float_range(sigma_target, 1e-4, 1e3, "sigma_target")
    beta = _assert_float_range(couple_beta, -0.5, 0.5, "couple_beta")
    gamma = _assert_float_range(couple_gamma, -0.5, 0.5, "couple_gamma")
    t_end = _assert_float_range(flow_horizon, 0.05, 10.0, "flow_horizon")
    n_steps = _assert_int_range(rk4_steps, 10, MAX_RK4_STEPS, "rk4_steps")
    eta_fo = _assert_float_range(first_order_eta, 1e-9, 1e-3, "first_order_eta")

    # 1. Exact tangent-vector pushforward invariance at initial point:
    #    tilde_grad_phi == J_h @ tilde_grad_theta
    _, grad_th = _univariate_gaussian_kl_and_grad(m0, s0, mt, st)
    _, ginv_th = fisher_matrix_univariate_gaussian(m0, s0, parameterization="mean_std")
    natgrad_th = ginv_th @ grad_th

    j_h = _coupled_h_jacobian(m0, s0, beta, gamma)
    j_h_inv = np.linalg.inv(j_h)
    grad_phi = j_h_inv.T @ grad_th
    _, ginv_phi = fisher_matrix_univariate_gaussian(
        m0, s0, parameterization="coupled_nonlinear", couple_beta=beta, couple_gamma=gamma
    )
    natgrad_phi = ginv_phi @ grad_phi

    tangent_pushforward_err = float(np.max(np.abs(j_h @ natgrad_th - natgrad_phi)))
    euclidean_tangent_mismatch = float(np.max(np.abs(j_h @ grad_th - grad_phi)))

    # 2. First-order discrete step invariance:
    #    For NGD, O(eta) term vanishes identically so ||h(theta_1) - phi_1|| = O(eta^2) << 1e-8!
    #    Also measure quadratic scaling order log2(err(eta) / err(eta/2)) ~= 2.0 (vs ~1.0 for EGD).
    phi0 = _coupled_h_forward(m0, s0, beta, gamma)

    def _discrete_step_gap(eta_step: float, is_ngd: bool) -> float:
        d_th = natgrad_th if is_ngd else grad_th
        d_ph = natgrad_phi if is_ngd else grad_phi
        th_1 = np.array([m0, s0], dtype=np.float64) - eta_step * d_th
        phi_from_th_1 = _coupled_h_forward(float(th_1[0]), float(th_1[1]), beta, gamma)
        phi_1 = phi0 - eta_step * d_ph
        return float(np.max(np.abs(phi_from_th_1 - phi_1)))

    first_order_step_err = _discrete_step_gap(eta_fo, is_ngd=True)
    first_order_step_err_half = _discrete_step_gap(0.5 * eta_fo, is_ngd=True)
    ngd_step_order = (
        math.log2(first_order_step_err / max(first_order_step_err_half, 1e-30))
        if first_order_step_err > 1e-16
        else 2.0
    )
    euclidean_first_order_step_err = _discrete_step_gap(eta_fo, is_ngd=False)
    euclidean_step_err_half = _discrete_step_gap(0.5 * eta_fo, is_ngd=False)
    egd_step_order = (
        math.log2(euclidean_first_order_step_err / max(euclidean_step_err_half, 1e-30))
        if euclidean_first_order_step_err > 1e-16
        else 1.0
    )

    # 3. Continuous-time RK4 natural-gradient flow invariance across full trajectory t in [0, T]
    def rhs_theta_ngd(th: np.ndarray) -> np.ndarray:
        _, g_vec = _univariate_gaussian_kl_and_grad(float(th[0]), float(th[1]), mt, st)
        _, ginv = fisher_matrix_univariate_gaussian(float(th[0]), float(th[1]), parameterization="mean_std")
        return -(ginv @ g_vec)

    def rhs_phi_ngd(ph: np.ndarray, sigma_hint: float) -> np.ndarray:
        m_c, s_c = _coupled_h_inverse(ph, beta, gamma, init_sigma=sigma_hint)
        _, g_vec = _univariate_gaussian_kl_and_grad(m_c, s_c, mt, st)
        j_c = _coupled_h_jacobian(m_c, s_c, beta, gamma)
        grad_p = np.linalg.solve(j_c.T, g_vec)
        _, ginv_p = fisher_matrix_univariate_gaussian(
            m_c, s_c, parameterization="coupled_nonlinear", couple_beta=beta, couple_gamma=gamma
        )
        return -(ginv_p @ grad_p)

    def rhs_theta_egd(th: np.ndarray) -> np.ndarray:
        _, g_vec = _univariate_gaussian_kl_and_grad(float(th[0]), float(th[1]), mt, st)
        return -g_vec

    def rhs_phi_egd(ph: np.ndarray, sigma_hint: float) -> np.ndarray:
        m_c, s_c = _coupled_h_inverse(ph, beta, gamma, init_sigma=sigma_hint)
        _, g_vec = _univariate_gaussian_kl_and_grad(m_c, s_c, mt, st)
        j_c = _coupled_h_jacobian(m_c, s_c, beta, gamma)
        return -np.linalg.solve(j_c.T, g_vec)

    dt = t_end / float(n_steps)
    th_ng = np.array([m0, s0], dtype=np.float64)
    ph_ng = phi0.copy()
    th_eg = np.array([m0, s0], dtype=np.float64)
    ph_eg = phi0.copy()
    max_ngd_traj_err = 0.0
    max_egd_traj_err = 0.0
    sigma_hint_ng = s0
    sigma_hint_eg = s0

    for _ in range(n_steps):
        # RK4 for theta NGD
        k1 = rhs_theta_ngd(th_ng)
        k2 = rhs_theta_ngd(th_ng + 0.5 * dt * k1)
        k3 = rhs_theta_ngd(th_ng + 0.5 * dt * k2)
        k4 = rhs_theta_ngd(th_ng + dt * k3)
        th_ng = th_ng + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # RK4 for phi NGD
        p1 = rhs_phi_ngd(ph_ng, sigma_hint_ng)
        p2 = rhs_phi_ngd(ph_ng + 0.5 * dt * p1, sigma_hint_ng)
        p3 = rhs_phi_ngd(ph_ng + 0.5 * dt * p2, sigma_hint_ng)
        p4 = rhs_phi_ngd(ph_ng + dt * p3, sigma_hint_ng)
        ph_ng = ph_ng + (dt / 6.0) * (p1 + 2.0 * p2 + 2.0 * p3 + p4)
        _, sigma_hint_ng = _coupled_h_inverse(ph_ng, beta, gamma, init_sigma=sigma_hint_ng)

        mapped_ng = _coupled_h_forward(float(th_ng[0]), float(th_ng[1]), beta, gamma)
        max_ngd_traj_err = max(max_ngd_traj_err, float(np.max(np.abs(mapped_ng - ph_ng))))

        # RK4 for EGD (exact single step matches small dt when n_steps >= 200)
        e1 = rhs_theta_egd(th_eg)
        e2 = rhs_theta_egd(th_eg + 0.5 * dt * e1)
        e3 = rhs_theta_egd(th_eg + 0.5 * dt * e2)
        e4 = rhs_theta_egd(th_eg + dt * e3)
        th_eg = th_eg + (dt / 6.0) * (e1 + 2.0 * e2 + 2.0 * e3 + e4)

        q1 = rhs_phi_egd(ph_eg, sigma_hint_eg)
        q2 = rhs_phi_egd(ph_eg + 0.5 * dt * q1, sigma_hint_eg)
        q3 = rhs_phi_egd(ph_eg + 0.5 * dt * q2, sigma_hint_eg)
        q4 = rhs_phi_egd(ph_eg + dt * q3, sigma_hint_eg)
        ph_eg = ph_eg + (dt / 6.0) * (q1 + 2.0 * q2 + 2.0 * q3 + q4)
        _, sigma_hint_eg = _coupled_h_inverse(ph_eg, beta, gamma, init_sigma=sigma_hint_eg)

        mapped_eg = _coupled_h_forward(float(th_eg[0]), float(th_eg[1]), beta, gamma)
        max_egd_traj_err = max(max_egd_traj_err, float(np.max(np.abs(mapped_eg - ph_eg))))

    # 4. Also verify canonical natural parameterization eta = (mu/sigma^2, -1/(2*sigma^2)) pullback
    j_eta = np.array(
        [[1.0 / (s0 * s0), -2.0 * m0 / (s0**3)], [0.0, 1.0 / (s0**3)]], dtype=np.float64
    )
    g_eta, ginv_eta = fisher_matrix_univariate_gaussian(m0, s0, parameterization="natural")
    g_th_exact, _ = fisher_matrix_univariate_gaussian(m0, s0, parameterization="mean_std")
    pullback_eta_err = float(np.max(np.abs(j_eta.T @ g_eta @ j_eta - g_th_exact)))
    grad_eta = np.linalg.solve(j_eta.T, grad_th)
    natgrad_eta = ginv_eta @ grad_eta
    natural_chart_pushforward_err = float(np.max(np.abs(j_eta @ natgrad_th - natgrad_eta)))

    # 5. Also verify Categorical Simplex <-> Softmax Logits reparameterization invariance
    p_cat = np.array([0.45, 0.30, 0.15, 0.10], dtype=np.float64)
    p_cat_target = np.array([0.15, 0.20, 0.40, 0.25], dtype=np.float64)
    # Loss = D_KL(p_target || p) = const - sum_i p_target_i log p_i
    grad_p_cat = -(p_cat_target[:-1] / p_cat[:-1]) + (p_cat_target[-1] / p_cat[-1])
    g_p_cat, ginv_p_cat = fisher_matrix_categorical(p_cat, parameterization="simplex")
    natgrad_p_cat = ginv_p_cat @ grad_p_cat
    # Logit coords z_i = log(p_i / p_K); dz/dp = g_p_cat, dp/dz = ginv_p_cat
    grad_z_cat = ginv_p_cat @ grad_p_cat  # == p_{1:K-1} - p_target_{1:K-1}
    _, ginv_z_cat = fisher_matrix_categorical(p_cat, parameterization="logits")
    natgrad_z_cat = ginv_z_cat @ grad_z_cat
    cat_pushforward_err = float(np.max(np.abs(g_p_cat @ natgrad_p_cat - natgrad_z_cat)))

    return {
        "ok": True,
        "tangent_pushforward_error": tangent_pushforward_err,
        "first_order_step_error": first_order_step_err,
        "first_order_step_normalized_error": first_order_step_err,
        "ngd_step_scaling_order": float(ngd_step_order),
        "egd_step_scaling_order": float(egd_step_order),
        "rk4_trajectory_max_error": max_ngd_traj_err,
        "euclidean_tangent_mismatch": euclidean_tangent_mismatch,
        "euclidean_first_order_step_error": euclidean_first_order_step_err,
        "euclidean_trajectory_max_error": max_egd_traj_err,
        "natural_chart_metric_pullback_error": pullback_eta_err,
        "natural_chart_pushforward_error": natural_chart_pushforward_err,
        "categorical_simplex_logit_pushforward_error": cat_pushforward_err,
        "invariance_verified_lt_1e8": bool(
            tangent_pushforward_err < 1e-12
            and first_order_step_err < 1e-8
            and ngd_step_order > 1.9
            and egd_step_order < 1.1
            and max_ngd_traj_err < 1e-8
            and natural_chart_pushforward_err < 1e-12
            and cat_pushforward_err < 1e-12
            and max_egd_traj_err > 1e-2
        ),
        "final_kl_theta_ngd": float(
            _univariate_gaussian_kl_and_grad(float(th_ng[0]), float(th_ng[1]), mt, st)[0]
        ),
        "final_theta_ngd": [float(th_ng[0]), float(th_ng[1])],
        "final_phi_ngd": [float(ph_ng[0]), float(ph_ng[1])],
    }


def _diag_gaussian_kl_and_grad(
    mu: np.ndarray, sigma: np.ndarray, mu_t: np.ndarray, sigma_t: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact D_KL(N(mu_t, diag(sigma_t^2)) || N(mu, diag(sigma^2))) and grads."""
    s2 = sigma * sigma
    st2 = sigma_t * sigma_t
    diff = mu - mu_t
    kl = float(np.sum(np.log(sigma / sigma_t) + (st2 + diff * diff) / (2.0 * s2) - 0.5))
    grad_mu = diff / s2
    grad_sig = (1.0 / sigma) - (st2 + diff * diff) / (s2 * sigma)
    return kl, grad_mu, grad_sig


def _run_diag_gaussian_ngd(
    mu0: np.ndarray,
    sig0: np.ndarray,
    mu_t: np.ndarray,
    sig_t: np.ndarray,
    *,
    lr: float = 0.45,
    tol: float = 1e-6,
    max_iters: int = 2000,
) -> dict[str, Any]:
    mu = mu0.copy()
    sig = sig0.copy()
    kl0, _, _ = _diag_gaussian_kl_and_grad(mu, sig, mu_t, sig_t)
    iters = max_iters
    converged = False
    kl_cur = kl0
    for step in range(1, max_iters + 1):
        kl_cur, g_mu, g_sig = _diag_gaussian_kl_and_grad(mu, sig, mu_t, sig_t)
        if kl_cur <= tol:
            iters = step - 1
            converged = True
            break
        # Exact Fisher-Rao natural gradient: g^{-1} grad = [sigma^2 * g_mu, 0.5 * sigma^2 * g_sig]
        ng_mu = (sig * sig) * g_mu
        ng_sig = (0.5 * sig * sig) * g_sig
        # Safe positivity backtracking so sigma > 0 strictly
        alpha = lr
        while True:
            sig_next = sig - alpha * ng_sig
            mu_next = mu - alpha * ng_mu
            if float(np.min(sig_next)) > 1e-8:
                kl_next, _, _ = _diag_gaussian_kl_and_grad(mu_next, sig_next, mu_t, sig_t)
                if math.isfinite(kl_next) and kl_next <= kl_cur + 1e-12:
                    mu, sig, kl_cur = mu_next, sig_next, kl_next
                    break
            alpha *= 0.5
            if alpha < 1e-12:
                break
        if kl_cur <= tol:
            iters = step
            converged = True
            break
    return {
        "converged": converged,
        "iterations": int(iters),
        "initial_kl": float(kl0),
        "final_kl": float(kl_cur),
        "final_mu": mu.tolist(),
        "final_sigma": sig.tolist(),
    }


def _run_diag_gaussian_egd(
    mu0: np.ndarray,
    sig0: np.ndarray,
    mu_t: np.ndarray,
    sig_t: np.ndarray,
    *,
    lr: float | None = None,
    tol: float = 1e-6,
    max_iters: int = 3000,
) -> dict[str, Any]:
    """Run Euclidean GD with either explicit lr or auto-tuned optimal stable lr."""
    min_sig = float(min(np.min(sig0), np.min(sig_t)))
    # Local smoothness L_max = 2 / sigma_min^2 => theoretical stability limit lr < sigma_min^2
    if lr is None:
        base_lr = min_sig * min_sig
        candidates = [base_lr * f for f in (0.95, 0.80, 0.55, 0.30, 0.15)]
    else:
        candidates = [float(lr)]

    best_res: dict[str, Any] | None = None
    for cand_lr in candidates:
        mu = mu0.copy()
        sig = sig0.copy()
        kl0, _, _ = _diag_gaussian_kl_and_grad(mu, sig, mu_t, sig_t)
        kl_cur = kl0
        converged = False
        diverged = False
        iters = max_iters
        for step in range(1, max_iters + 1):
            kl_cur, g_mu, g_sig = _diag_gaussian_kl_and_grad(mu, sig, mu_t, sig_t)
            if kl_cur <= tol:
                iters = step - 1
                converged = True
                break
            mu_next = mu - cand_lr * g_mu
            sig_next = sig - cand_lr * g_sig
            if float(np.min(sig_next)) <= 1e-8:
                # Safe Armijo-style damping only when leaving domain
                alpha = cand_lr * 0.5
                ok_step = False
                while alpha >= 1e-14:
                    mu_try = mu - alpha * g_mu
                    sig_try = sig - alpha * g_sig
                    if float(np.min(sig_try)) > 1e-8:
                        kl_try, _, _ = _diag_gaussian_kl_and_grad(mu_try, sig_try, mu_t, sig_t)
                        if math.isfinite(kl_try) and kl_try <= kl_cur:
                            mu_next, sig_next = mu_try, sig_try
                            ok_step = True
                            break
                    alpha *= 0.5
                if not ok_step:
                    diverged = True
                    break
            kl_next, _, _ = _diag_gaussian_kl_and_grad(mu_next, sig_next, mu_t, sig_t)
            if not math.isfinite(kl_next) or kl_next > kl0 * 1e6 + 1e4:
                diverged = True
                break
            mu, sig, kl_cur = mu_next, sig_next, kl_next
            if kl_cur <= tol:
                iters = step
                converged = True
                break

        res = {
            "converged": converged,
            "diverged": diverged,
            "lr_used": float(cand_lr),
            "iterations": int(iters),
            "initial_kl": float(kl0),
            "final_kl": float(kl_cur),
            "final_mu": mu.tolist(),
            "final_sigma": sig.tolist(),
        }
        if best_res is None:
            best_res = res
        else:
            # Prefer converged with fewest iterations, otherwise lowest finite final_kl
            better = False
            if res["converged"] and not best_res["converged"]:
                better = True
            elif res["converged"] and best_res["converged"] and res["iterations"] < best_res["iterations"]:
                better = True
            elif (not res["converged"] and not best_res["converged"]) and (
                not res["diverged"] and (best_res["diverged"] or res["final_kl"] < best_res["final_kl"])
            ):
                better = True
            if better:
                best_res = res
    assert best_res is not None
    return best_res


def benchmark_natural_vs_euclidean_gd(
    *,
    mu_init: Sequence[float] = (1.5, -2.5),
    sigma_init: Sequence[float] = (0.12, 2.0),
    mu_target: Sequence[float] = (0.0, 1.0),
    sigma_target: Sequence[float] = (0.05, 5.0),
    lr_ngd: float = 0.45,
    lr_egd: float | None = None,
    tol: float = 1e-6,
    max_iters: int = 2500,
) -> dict[str, Any]:
    """Compare exact Fisher-Rao Natural Gradient Descent vs optimally tuned
    Euclidean Gradient Descent on ill-conditioned diagonal Gaussian KL minimization.
    """
    m0 = _assert_1d_float_array(mu_init, "mu_init", min_len=1, max_len=MAX_GAUSS_DIM)
    d = m0.shape[0]
    s0 = _assert_1d_float_array(sigma_init, "sigma_init", min_len=d, max_len=d, lo=1e-5, hi=1e4)
    mt = _assert_1d_float_array(mu_target, "mu_target", min_len=d, max_len=d)
    st = _assert_1d_float_array(sigma_target, "sigma_target", min_len=d, max_len=d, lo=1e-5, hi=1e4)
    lr_n = _assert_float_range(lr_ngd, 1e-4, 1.5, "lr_ngd")
    lr_e = None if lr_egd is None else _assert_float_range(lr_egd, 1e-9, 10.0, "lr_egd")
    tol_f = _assert_float_range(tol, 1e-12, 1e-1, "tol")
    iters_cap = _assert_int_range(max_iters, 10, MAX_OPT_ITERS, "max_iters")

    ngd = _run_diag_gaussian_ngd(m0, s0, mt, st, lr=lr_n, tol=tol_f, max_iters=iters_cap)
    egd = _run_diag_gaussian_egd(m0, s0, mt, st, lr=lr_e, tol=tol_f, max_iters=iters_cap)

    ngd_iters_eff = max(1, ngd["iterations"])
    egd_iters_eff = max(1, egd["iterations"])
    speedup_x = float(egd_iters_eff) / float(ngd_iters_eff)
    scale_ratio = float(np.max(st) / np.min(st))
    hessian_condition_number = scale_ratio * scale_ratio

    # Evaluate KL at NGD's exact convergence step for EGD too (fair same-budget comparison)
    egd_same_budget = _run_diag_gaussian_egd(
        m0, s0, mt, st, lr=egd["lr_used"], tol=tol_f, max_iters=ngd_iters_eff
    )

    return {
        "ok": True,
        "dimension": int(d),
        "scale_ratio": scale_ratio,
        "hessian_condition_number": hessian_condition_number,
        "target_kl_tol": tol_f,
        "natural_gradient": ngd,
        "euclidean_gradient": egd,
        "euclidean_kl_at_ngd_stop_step": float(egd_same_budget["final_kl"]),
        "speedup_ratio_x": speedup_x,
        "beats_euclidean_ge_3x": bool(
            ngd["converged"] and speedup_x >= 3.0 and ngd["final_kl"] <= tol_f
        ),
    }


def optimize_categorical_natural_gradient(
    p_init: Sequence[float] = (0.55, 0.25, 0.15, 0.05),
    p_target: Sequence[float] = (0.10, 0.20, 0.30, 0.40),
    *,
    lr: float = 0.5,
    tol: float = 1e-10,
    max_iters: int = 300,
) -> dict[str, Any]:
    """Optimize D_KL(p_target || p) on the categorical simplex via exact Fisher-Rao
    natural gradient (using closed-form Sherman-Morrison inverse g^{-1}(p)).
    """
    p = _assert_probability_vector(p_init, "p_init", min_len=2, max_len=MAX_SIMPLEX_DIM)
    pt = _assert_probability_vector(p_target, "p_target", min_len=p.size, max_len=p.size)
    lr_f = _assert_float_range(lr, 1e-4, 1.0, "lr")
    tol_f = _assert_float_range(tol, 1e-14, 1e-2, "tol")
    max_it = _assert_int_range(max_iters, 5, MAX_OPT_ITERS, "max_iters")

    kl0 = kl_divergence(pt, p)
    kl_cur = kl0
    iters = max_it
    converged = False
    for step in range(1, max_it + 1):
        kl_cur = kl_divergence(pt, p)
        if kl_cur <= tol_f:
            iters = step - 1
            converged = True
            break
        # Exact gradient wrt reduced simplex coords p_1..p_{K-1}:
        grad_red = -(pt[:-1] / p[:-1]) + (pt[-1] / p[-1])
        _, ginv = fisher_matrix_categorical(p, parameterization="simplex")
        # Exact natural gradient step: g^{-1}(p) grad = p_{1:K-1} - pt_{1:K-1} !
        nat_red = ginv @ grad_red
        p_next_red = p[:-1] - lr_f * nat_red
        p_next_last = 1.0 - float(np.sum(p_next_red))
        p_next = np.append(p_next_red, p_next_last)
        p = p_next / float(np.sum(p_next))
        kl_cur = kl_divergence(pt, p)
        if kl_cur <= tol_f:
            iters = step
            converged = True
            break
    return {
        "ok": True,
        "converged": converged,
        "iterations": int(iters),
        "initial_kl": float(kl0),
        "final_kl": float(kl_cur),
        "final_probs": p.tolist(),
        "max_abs_prob_error": float(np.max(np.abs(p - pt))),
    }


_NATGRAD_MODE_KEYS: dict[str, frozenset[str]] = {
    "fisher_inspect": frozenset({"mode", "model", "parameterization", "mu", "sigma", "cov", "diagonal", "probs"}),
    "reparameterization_invariance": frozenset({
        "mode",
        "mu_init",
        "sigma_init",
        "mu_target",
        "sigma_target",
        "couple_beta",
        "couple_gamma",
        "flow_horizon",
        "rk4_steps",
        "first_order_eta",
    }),
    "benchmark_ill_conditioned": frozenset({
        "mode",
        "mu_init",
        "sigma_init",
        "mu_target",
        "sigma_target",
        "lr_ngd",
        "lr_egd",
        "tol",
        "max_iters",
    }),
    "categorical_optimize": frozenset({"mode", "p_init", "p_target", "lr", "tol", "max_iters"}),
    "full_suite": frozenset({
        "mode",
        "mu_init",
        "sigma_init",
        "mu_target",
        "sigma_target",
        "lr_ngd",
        "lr_egd",
        "tol",
        "max_iters",
    }),
}


def natural_gradient_optimize_action(params: Mapping[str, Any]) -> dict[str, Any]:
    mode = _assert_str(params.get("mode", "full_suite"), "mode")
    if mode not in _NATGRAD_MODE_KEYS:
        raise InfoGeomOTError(f"Unsupported mode for natural_gradient_optimize: {mode!r}")
    _validate_allowed_keys(params, _NATGRAD_MODE_KEYS[mode], f"natural_gradient_optimize[{mode}]")

    if mode == "fisher_inspect":
        model = _assert_str(params.get("model", "univariate_gaussian"), "model")
        if model == "univariate_gaussian":
            mu_v = _assert_finite_number(params.get("mu", 1.0), "mu")
            sig_v = _assert_float_range(params.get("sigma", 0.5), 1e-8, 1e6, "sigma", lo_inclusive=False)
            chart = _assert_str(params.get("parameterization", "mean_std"), "parameterization")
            g, g_inv = fisher_matrix_univariate_gaussian(mu_v, sig_v, parameterization=chart)
        elif model == "multivariate_gaussian":
            diag = _assert_bool(params.get("diagonal", False), "diagonal")
            mu_v = params.get("mu", [0.0, 0.0])
            cov_v = params.get("sigma", [0.5, 2.0]) if diag else params.get("cov", [[1.0, 0.3], [0.3, 2.0]])
            g, g_inv = fisher_matrix_multivariate_gaussian(mu_v, cov_v, diagonal=diag)
        elif model == "categorical":
            probs_v = params.get("probs", [0.4, 0.3, 0.2, 0.1])
            chart = _assert_str(params.get("parameterization", "simplex"), "parameterization")
            g, g_inv = fisher_matrix_categorical(probs_v, parameterization=chart)
        else:
            raise InfoGeomOTError(f"Unsupported fisher_inspect model: {model!r}")
        inv_err = float(np.max(np.abs(g @ g_inv - np.eye(g.shape[0]))))
        return {
            "ok": True,
            "action": "natural_gradient_optimize",
            "mode": mode,
            "model": model,
            "fisher_matrix": g.tolist(),
            "fisher_inverse": g_inv.tolist(),
            "identity_inversion_error": inv_err,
            "condition_number": float(np.linalg.cond(g)),
            "owner_sovereign": owner_sovereign_contract(),
        }

    if mode == "reparameterization_invariance":
        res = verify_reparameterization_invariance(
            mu_init=params.get("mu_init", 1.8),
            sigma_init=params.get("sigma_init", 0.65),
            mu_target=params.get("mu_target", -0.9),
            sigma_target=params.get("sigma_target", 1.45),
            couple_beta=params.get("couple_beta", 0.35),
            couple_gamma=params.get("couple_gamma", 0.25),
            flow_horizon=params.get("flow_horizon", 1.6),
            rk4_steps=params.get("rk4_steps", 640),
            first_order_eta=params.get("first_order_eta", 1.0e-6),
        )
        res["action"] = "natural_gradient_optimize"
        res["mode"] = mode
        res["owner_sovereign"] = owner_sovereign_contract()
        return res

    if mode == "benchmark_ill_conditioned":
        res = benchmark_natural_vs_euclidean_gd(
            mu_init=params.get("mu_init", (1.5, -2.5)),
            sigma_init=params.get("sigma_init", (0.12, 2.0)),
            mu_target=params.get("mu_target", (0.0, 1.0)),
            sigma_target=params.get("sigma_target", (0.05, 5.0)),
            lr_ngd=params.get("lr_ngd", 0.45),
            lr_egd=params.get("lr_egd", None),
            tol=params.get("tol", 1e-6),
            max_iters=params.get("max_iters", 2500),
        )
        res["action"] = "natural_gradient_optimize"
        res["mode"] = mode
        res["owner_sovereign"] = owner_sovereign_contract()
        return res

    if mode == "categorical_optimize":
        res = optimize_categorical_natural_gradient(
            p_init=params.get("p_init", (0.55, 0.25, 0.15, 0.05)),
            p_target=params.get("p_target", (0.10, 0.20, 0.30, 0.40)),
            lr=params.get("lr", 0.5),
            tol=params.get("tol", 1e-10),
            max_iters=params.get("max_iters", 300),
        )
        res["action"] = "natural_gradient_optimize"
        res["mode"] = mode
        res["owner_sovereign"] = owner_sovereign_contract()
        return res

    if mode == "full_suite":
        reparam = verify_reparameterization_invariance()
        bench = benchmark_natural_vs_euclidean_gd(
            mu_init=params.get("mu_init", (1.5, -2.5)),
            sigma_init=params.get("sigma_init", (0.12, 2.0)),
            mu_target=params.get("mu_target", (0.0, 1.0)),
            sigma_target=params.get("sigma_target", (0.05, 5.0)),
            lr_ngd=params.get("lr_ngd", 0.45),
            lr_egd=params.get("lr_egd", None),
            tol=params.get("tol", 1e-6),
            max_iters=params.get("max_iters", 2500),
        )
        cat_opt = optimize_categorical_natural_gradient()
        return {
            "ok": True,
            "action": "natural_gradient_optimize",
            "mode": mode,
            "reparameterization_invariance": reparam,
            "ill_conditioned_benchmark": bench,
            "categorical_natural_gradient": cat_opt,
            "owner_sovereign": owner_sovereign_contract(),
        }

    raise InfoGeomOTError(f"Unsupported mode for natural_gradient_optimize: {mode!r}")


# ---------------------------------------------------------------------------
# Subsystem 2: Amari alpha-Divergences, (e, m)-Geodesics & Pythagorean Theorem
# ---------------------------------------------------------------------------


def kl_divergence(p: Sequence[float] | np.ndarray, q: Sequence[float] | np.ndarray) -> float:
    """Exact discrete Kullback-Leibler divergence D_KL(p || q) = sum_i p_i log(p_i / q_i)."""
    p_arr = _assert_probability_vector(p, "p", min_len=2, max_len=MAX_SIMPLEX_DIM, strictly_positive=False)
    q_arr = _assert_probability_vector(q, "q", min_len=p_arr.size, max_len=p_arr.size, strictly_positive=True)
    mask = p_arr > 0.0
    val = float(np.sum(p_arr[mask] * (np.log(p_arr[mask]) - np.log(q_arr[mask]))))
    return max(0.0, val) if abs(val) < 1e-15 else val


def amari_alpha_divergence(
    p: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
    alpha: float,
) -> float:
    """Exact Amari alpha-divergence D^(alpha)(p || q) on Delta^{K-1}_{>0}:

      - alpha == -1: D_KL(p || q)
      - alpha == +1: D_KL(q || p)
      - alpha == 0:  4 * Hellinger^2(p, q) = 2 * sum (sqrt(p_i) - sqrt(q_i))^2
      - general:     (4 / (1 - alpha^2)) * (1 - sum p_i^{(1-alpha)/2} q_i^{(1+alpha)/2})
      - Taylor-stabilized near |alpha +/- 1| < 1e-6 to avoid 0/0 cancellation.
    """
    p_arr = _assert_probability_vector(p, "p", min_len=2, max_len=MAX_SIMPLEX_DIM, strictly_positive=True)
    q_arr = _assert_probability_vector(q, "q", min_len=p_arr.size, max_len=p_arr.size, strictly_positive=True)
    a = _assert_float_range(alpha, -10.0, 10.0, "alpha")

    if abs(a + 1.0) == 0.0:
        return kl_divergence(p_arr, q_arr)
    if abs(a - 1.0) == 0.0:
        return kl_divergence(q_arr, p_arr)

    # Smooth Taylor stabilization near alpha = -1 (u = (1 + alpha) / 2 -> 0)
    u = 0.5 * (1.0 + a)
    v = 0.5 * (1.0 - a)
    if abs(u) < 1e-5:
        r = np.log(q_arr) - np.log(p_arr)
        # -expm1(u*r)/u = -r - (u/2)*r^2 - (u^2/6)*r^3 - (u^3/24)*r^4
        series = -r * (1.0 + 0.5 * u * r + (u * u / 6.0) * r * r + (u * u * u / 24.0) * (r**3))
        val = float(np.sum(p_arr * series) / (1.0 - u))
        return max(0.0, val) if abs(val) < 1e-15 else val

    if abs(v) < 1e-5:
        r = np.log(p_arr) - np.log(q_arr)
        series = -r * (1.0 + 0.5 * v * r + (v * v / 6.0) * r * r + (v * v * v / 24.0) * (r**3))
        val = float(np.sum(q_arr * series) / (1.0 - v))
        return max(0.0, val) if abs(val) < 1e-15 else val

    if a == 0.0:
        diff = np.sqrt(p_arr) - np.sqrt(q_arr)
        return float(2.0 * np.sum(diff * diff))

    # Stable log-domain evaluation: p^v q^u = exp(v*log p + u*log q)
    log_terms = v * np.log(p_arr) + u * np.log(q_arr)
    # 1 - sum exp(log_terms) = -sum p_i expm1(u * log(q_i/p_i)) for extra accuracy
    r = np.log(q_arr) - np.log(p_arr)
    delta = -float(np.sum(p_arr * np.expm1(u * r)))
    # Fall back to direct sum if u*r is large positive
    if not math.isfinite(delta):
        delta = 1.0 - float(np.sum(np.exp(log_terms)))
    val = (4.0 / (1.0 - a * a)) * delta
    return max(0.0, val) if abs(val) < 1e-15 else val


def fisher_rao_distance_simplex(
    p: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Exact Fisher-Rao geodesic distance on the probability simplex:
        d_FR(p, q) = 2 * arccos(sum_i sqrt(p_i q_i))
                   = 4 * arcsin(0.5 * ||sqrt(p) - sqrt(q)||_2)
    """
    p_arr = _assert_probability_vector(p, "p", min_len=2, max_len=MAX_SIMPLEX_DIM, strictly_positive=False)
    q_arr = _assert_probability_vector(q, "q", min_len=p_arr.size, max_len=p_arr.size, strictly_positive=False)
    sp = np.sqrt(p_arr)
    sq = np.sqrt(q_arr)
    bc = float(np.clip(np.sum(sp * sq), -1.0, 1.0))
    d_arccos = float(2.0 * math.acos(bc))
    chord = float(np.linalg.norm(sp - sq))
    d_arcsin = float(4.0 * math.asin(min(1.0, 0.5 * chord)))
    return {
        "fisher_rao_distance": d_arcsin,
        "fisher_rao_arccos_formula": d_arccos,
        "formula_parity_error": abs(d_arcsin - d_arccos),
        "bhattacharyya_coefficient": bc,
        "hellinger_distance": float(chord / math.sqrt(2.0)),
    }


def compute_geodesics_simplex(
    p: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
    *,
    num_steps: int = 21,
) -> dict[str, Any]:
    """Compute exact m-geodesic (alpha=-1), e-geodesic (alpha=+1), and Levi-Civita
    Fisher-Rao geodesic (alpha=0) between p and q on Delta^{K-1}_{>0}, plus exact
    Gauss-Legendre numerical arc-length verification of d_FR(p, q).
    """
    p_arr = _assert_probability_vector(p, "p", min_len=2, max_len=MAX_SIMPLEX_DIM, strictly_positive=True)
    q_arr = _assert_probability_vector(q, "q", min_len=p_arr.size, max_len=p_arr.size, strictly_positive=True)
    n_pts = _assert_int_range(num_steps, 3, MAX_GEODESIC_STEPS, "num_steps")

    ts = np.linspace(0.0, 1.0, n_pts)
    log_p = np.log(p_arr)
    log_q = np.log(q_arr)
    sp = np.sqrt(p_arr)
    sq = np.sqrt(q_arr)
    fr_info = fisher_rao_distance_simplex(p_arr, q_arr)
    omega = 0.5 * fr_info["fisher_rao_distance"]

    m_curve: list[list[float]] = []
    e_curve: list[list[float]] = []
    fr_curve: list[list[float]] = []

    for t in ts:
        tf = float(t)
        m_pt = (1.0 - tf) * p_arr + tf * q_arr
        m_curve.append((m_pt / float(np.sum(m_pt))).tolist())

        logits = (1.0 - tf) * log_p + tf * log_q
        e_pt = np.exp(logits - float(_logsumexp(logits)))
        e_curve.append(e_pt.tolist())

        if omega < 1e-12:
            xi = (1.0 - tf) * sp + tf * sq
            xi = xi / float(np.linalg.norm(xi))
        else:
            s_om = math.sin(omega)
            xi = (math.sin((1.0 - tf) * omega) / s_om) * sp + (math.sin(tf * omega) / s_om) * sq
        fr_pt = xi * xi
        fr_curve.append((fr_pt / float(np.sum(fr_pt))).tolist())

    # Exact Riemannian arc-length integral int_0^1 sqrt(sum_i (dp_i/dt)^2 / p_i) dt via 32-pt Gauss-Legendre
    gl_x, gl_w = np.polynomial.legendre.leggauss(32)
    t_nodes = 0.5 * (gl_x + 1.0)
    w_nodes = 0.5 * gl_w
    arc_len_fr = 0.0
    arc_len_m = 0.0
    arc_len_e = 0.0
    for tn, wn in zip(t_nodes, w_nodes):
        tf = float(tn)
        wf = float(wn)
        # Fisher-Rao geodesic speed
        if omega < 1e-12:
            speed_fr = 0.0
        else:
            s_om = math.sin(omega)
            xi = (math.sin((1.0 - tf) * omega) / s_om) * sp + (math.sin(tf * omega) / s_om) * sq
            dxi = (-omega * math.cos((1.0 - tf) * omega) / s_om) * sp + (
                omega * math.cos(tf * omega) / s_om
            ) * sq
            p_t = xi * xi
            dp_t = 2.0 * xi * dxi
            speed_fr = math.sqrt(float(np.sum((dp_t * dp_t) / np.maximum(p_t, 1e-30))))
        arc_len_fr += wf * speed_fr

        # m-geodesic Fisher-Rao length (strictly >= d_FR when p != q!)
        pm = (1.0 - tf) * p_arr + tf * q_arr
        dpm = q_arr - p_arr
        arc_len_m += wf * math.sqrt(float(np.sum((dpm * dpm) / pm)))

        # e-geodesic Fisher-Rao length (strictly >= d_FR when p != q!)
        logits = (1.0 - tf) * log_p + tf * log_q
        pe = np.exp(logits - float(_logsumexp(logits)))
        dlog = log_q - log_p
        dpe = pe * (dlog - float(np.sum(pe * dlog)))
        arc_len_e += wf * math.sqrt(float(np.sum((dpe * dpe) / pe)))

    mid_idx = n_pts // 2
    return {
        "ok": True,
        "t_grid": ts.tolist(),
        "m_geodesic": m_curve,
        "e_geodesic": e_curve,
        "fisher_rao_geodesic": fr_curve,
        "midpoint_m": m_curve[mid_idx],
        "midpoint_e": e_curve[mid_idx],
        "midpoint_fr": fr_curve[mid_idx],
        "fisher_rao_distance": fr_info["fisher_rao_distance"],
        "fisher_rao_arccos_formula": fr_info["fisher_rao_arccos_formula"],
        "formula_parity_error": fr_info["formula_parity_error"],
        "numerical_arc_length_fr": float(arc_len_fr),
        "arc_length_parity_error": abs(float(arc_len_fr) - fr_info["fisher_rao_distance"]),
        "riemannian_length_m_geodesic": float(arc_len_m),
        "riemannian_length_e_geodesic": float(arc_len_e),
        "fr_is_shortest_path": bool(
            arc_len_fr <= arc_len_m + 1e-12 and arc_len_fr <= arc_len_e + 1e-12
        ),
    }


def _solve_tilted_exponential_newton(
    base_weights: np.ndarray,
    constraint_matrix: np.ndarray,
    target_moments: np.ndarray,
    *,
    tol: float = 1e-14,
    max_iters: int = 120,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Solve min_lambda [ log sum_i base_i exp((A^T lambda)_i) - lambda^T b ]
    via exact damped Newton with Armijo backtracking.

    Returns (q_star, lambda_star, iterations, max_moment_residual).
    """
    log_base = np.log(base_weights)
    m_rows = constraint_matrix.shape[0]
    lam = np.zeros(m_rows, dtype=np.float64)

    def _eval(lam_v: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        logits = log_base + constraint_matrix.T @ lam_v
        lse = float(_logsumexp(logits))
        q = np.exp(logits - lse)
        obj = lse - float(np.dot(lam_v, target_moments))
        grad = constraint_matrix @ q - target_moments
        return obj, grad, q

    obj, grad, q = _eval(lam)
    max_res = float(np.max(np.abs(grad)))
    iters = 0
    for it in range(1, max_iters + 1):
        if max_res <= tol:
            break
        iters = it
        # Exact Hessian H = A (diag(q) - q q^T) A^T = Cov_q(A)
        aq = constraint_matrix @ q
        centered = constraint_matrix - aq[:, None]
        hess = (centered * q[None, :]) @ centered.T
        hess = 0.5 * (hess + hess.T)
        # Solve with adaptive Levenberg-Marquardt ridge only if nearly singular
        ridge = 0.0
        step = None
        for _ in range(10):
            try:
                h_reg = hess + ridge * np.eye(m_rows, dtype=np.float64)
                step = np.linalg.solve(h_reg, grad)
                if float(np.dot(grad, step)) > 0.0:
                    break
            except np.linalg.LinAlgError:
                pass
            ridge = 1e-12 if ridge == 0.0 else ridge * 100.0
        if step is None:
            step = grad

        # Hybrid Armijo + gradient-residual decrease (avoids float64 objective floor stall near 1e-15)
        alpha = 1.0
        slope = float(np.dot(grad, step))
        accepted = False
        while alpha >= 1e-14:
            lam_try = lam - alpha * step
            obj_try, grad_try, q_try = _eval(lam_try)
            res_try = float(np.max(np.abs(grad_try)))
            if math.isfinite(obj_try) and (
                obj_try <= obj - 1e-4 * alpha * slope
                or (res_try < max_res * 0.9 and obj_try <= obj + 1e-13)
            ):
                lam, obj, grad, q = lam_try, obj_try, grad_try, q_try
                max_res = res_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    return q, lam, iters, max_res


def i_projection_m_family(
    r: Sequence[float] | np.ndarray,
    constraint_matrix: Sequence[Sequence[float]] | np.ndarray,
    constraint_rhs: Sequence[float] | np.ndarray,
    *,
    p_in_m: Sequence[float] | np.ndarray | None = None,
    tol: float = 1e-14,
) -> dict[str, Any]:
    """Exact I-projection (e-projection) onto linear m-family M = {q in Delta : A q = b}:
        q* = argmin_{q in M} D_KL(q || r)
    Verifies exact generalized Pythagorean identity for any p in M:
        D_KL(p || r) = D_KL(p || q*) + D_KL(q* || r)
    and exact Fisher-Rao orthogonality <dot_gamma^(m), dot_gamma^(e)>_{g(q*)} == 0.
    """
    r_arr = _assert_probability_vector(r, "r", min_len=2, max_len=MAX_SIMPLEX_DIM, strictly_positive=True)
    k = r_arr.size
    a_mat = _assert_2d_float_array(
        constraint_matrix, "constraint_matrix", min_rows=1, max_rows=MAX_CONSTRAINTS, min_cols=k, max_cols=k
    )
    m_rows = a_mat.shape[0]
    b_vec = _assert_1d_float_array(constraint_rhs, "constraint_rhs", min_len=m_rows, max_len=m_rows)
    tol_f = _assert_float_range(tol, 1e-15, 1e-6, "tol")

    # Verify feasibility if p_in_m provided
    p_arr: np.ndarray | None = None
    if p_in_m is not None:
        p_arr = _assert_probability_vector(p_in_m, "p_in_m", min_len=k, max_len=k, strictly_positive=True)
        feas_err = float(np.max(np.abs(a_mat @ p_arr - b_vec)))
        if feas_err > 1e-8:
            raise InfoGeomOTError(
                f"p_in_m does not satisfy linear m-family constraints A p = b (residual {feas_err:.3e})."
            )

    q_star, lam_star, iters, moment_res = _solve_tilted_exponential_newton(
        r_arr, a_mat, b_vec, tol=tol_f
    )
    if moment_res > 1e-8:
        raise InfoGeomOTError(
            f"I-projection linear constraints A q = b appear infeasible on simplex interior (residual {moment_res:.3e})."
        )

    out: dict[str, Any] = {
        "ok": True,
        "projection_type": "I_projection_onto_m_family",
        "r": r_arr.tolist(),
        "q_star": q_star.tolist(),
        "dual_multipliers": lam_star.tolist(),
        "newton_iterations": int(iters),
        "constraint_residual_linf": float(moment_res),
        "d_kl_q_star_r": float(kl_divergence(q_star, r_arr)),
    }

    if p_arr is not None:
        d_pr = kl_divergence(p_arr, r_arr)
        d_pq = kl_divergence(p_arr, q_star)
        d_qr = kl_divergence(q_star, r_arr)
        pyth_residual = abs(d_pr - (d_pq + d_qr))
        # Exact Fisher inner product at q* between m-tangent (p - q*) and e-tangent q*(log(r/q*) - E_{q*}[log(r/q*)])
        m_tan = p_arr - q_star
        log_ratio = np.log(r_arr) - np.log(q_star)
        e_tan = q_star * (log_ratio - float(np.sum(q_star * log_ratio)))
        fisher_inner = float(np.sum((m_tan * e_tan) / q_star))
        out.update({
            "p": p_arr.tolist(),
            "d_kl_p_r": float(d_pr),
            "d_kl_p_q_star": float(d_pq),
            "pythagorean_rhs": float(d_pq + d_qr),
            "pythagorean_residual": float(pyth_residual),
            "pythagorean_verified_lt_1e12": bool(pyth_residual < 1e-12),
            "fisher_orthogonality_inner_product": float(fisher_inner),
            "fisher_orthogonality_verified_lt_1e12": bool(abs(fisher_inner) < 1e-12),
            "optimality_verified": bool(d_pr >= d_qr - 1e-14),
        })
    return out


def m_projection_e_family(
    p: Sequence[float] | np.ndarray,
    sufficient_stats: Sequence[Sequence[float]] | np.ndarray,
    *,
    base_measure: Sequence[float] | np.ndarray | None = None,
    r_theta_in_e: Sequence[float] | np.ndarray | None = None,
    tol: float = 1e-14,
) -> dict[str, Any]:
    """Exact M-projection (m-projection) onto exponential e-family
    E = {r_theta propto b_i exp((F^T theta)_i)}:
        q* = argmin_{q in E} D_KL(p || q)  <=>  F q* = F p
    Verifies exact generalized Pythagorean identity for any r in E:
        D_KL(p || r) = D_KL(p || q*) + D_KL(q* || r)
    and exact Fisher-Rao orthogonality <dot_gamma^(m), dot_gamma^(e)>_{g(q*)} == 0.
    """
    p_arr = _assert_probability_vector(p, "p", min_len=2, max_len=MAX_SIMPLEX_DIM, strictly_positive=True)
    k = p_arr.size
    f_mat = _assert_2d_float_array(
        sufficient_stats, "sufficient_stats", min_rows=1, max_rows=MAX_CONSTRAINTS, min_cols=k, max_cols=k
    )
    m_rows = f_mat.shape[0]
    if base_measure is None:
        base_arr = np.full(k, 1.0 / float(k), dtype=np.float64)
    else:
        base_arr = _assert_probability_vector(
            base_measure, "base_measure", min_len=k, max_len=k, strictly_positive=True
        )
    tol_f = _assert_float_range(tol, 1e-15, 1e-6, "tol")

    target_moments = f_mat @ p_arr
    q_star, theta_star, iters, moment_res = _solve_tilted_exponential_newton(
        base_arr, f_mat, target_moments, tol=tol_f
    )
    if moment_res > 1e-8:
        raise InfoGeomOTError(f"M-projection failed to converge to moment matching (residual {moment_res:.3e}).")

    if r_theta_in_e is None:
        theta_r = theta_star + np.linspace(0.45, -0.35, m_rows)
    else:
        theta_r = _assert_1d_float_array(r_theta_in_e, "r_theta_in_e", min_len=m_rows, max_len=m_rows)

    logits_r = np.log(base_arr) + f_mat.T @ theta_r
    r_arr = np.exp(logits_r - float(_logsumexp(logits_r)))

    d_pr = kl_divergence(p_arr, r_arr)
    d_pq = kl_divergence(p_arr, q_star)
    d_qr = kl_divergence(q_star, r_arr)
    pyth_residual = abs(d_pr - (d_pq + d_qr))

    # Exact Fisher inner product at q* between m-tangent (p - q*) and e-tangent q*(log(r/q*) - E_{q*}[log(r/q*)])
    m_tan = p_arr - q_star
    log_ratio = np.log(r_arr) - np.log(q_star)
    e_tan = q_star * (log_ratio - float(np.sum(q_star * log_ratio)))
    fisher_inner = float(np.sum((m_tan * e_tan) / q_star))

    return {
        "ok": True,
        "projection_type": "M_projection_onto_e_family",
        "p": p_arr.tolist(),
        "q_star": q_star.tolist(),
        "r": r_arr.tolist(),
        "theta_star": theta_star.tolist(),
        "theta_r": theta_r.tolist(),
        "newton_iterations": int(iters),
        "moment_matching_residual_linf": float(moment_res),
        "d_kl_p_r": float(d_pr),
        "d_kl_p_q_star": float(d_pq),
        "d_kl_q_star_r": float(d_qr),
        "pythagorean_rhs": float(d_pq + d_qr),
        "pythagorean_residual": float(pyth_residual),
        "pythagorean_verified_lt_1e12": bool(pyth_residual < 1e-12),
        "fisher_orthogonality_inner_product": float(fisher_inner),
        "fisher_orthogonality_verified_lt_1e12": bool(abs(fisher_inner) < 1e-12),
        "optimality_verified": bool(d_pr >= d_pq - 1e-14),
    }


_AMARI_MODE_KEYS: dict[str, frozenset[str]] = {
    "alpha_divergence": frozenset({"mode", "p", "q", "alpha"}),
    "geodesics": frozenset({"mode", "p", "q", "num_steps"}),
    "i_projection": frozenset({"mode", "r", "constraint_matrix", "constraint_rhs", "p_in_m", "tol"}),
    "m_projection": frozenset({"mode", "p", "sufficient_stats", "base_measure", "r_theta_in_e", "tol"}),
    "full_suite": frozenset({"mode"}),
}


def amari_duality_pythagorean_action(params: Mapping[str, Any]) -> dict[str, Any]:
    mode = _assert_str(params.get("mode", "full_suite"), "mode")
    if mode not in _AMARI_MODE_KEYS:
        raise InfoGeomOTError(f"Unsupported mode for amari_duality_pythagorean: {mode!r}")
    _validate_allowed_keys(params, _AMARI_MODE_KEYS[mode], f"amari_duality_pythagorean[{mode}]")

    if mode == "alpha_divergence":
        p_v = params.get("p", [0.40, 0.30, 0.20, 0.10])
        q_v = params.get("q", [0.15, 0.25, 0.35, 0.25])
        alpha_v = _assert_float_range(params.get("alpha", 0.5), -10.0, 10.0, "alpha")
        d_a = amari_alpha_divergence(p_v, q_v, alpha_v)
        d_dual = amari_alpha_divergence(q_v, p_v, -alpha_v)
        fr = fisher_rao_distance_simplex(p_v, q_v)
        return {
            "ok": True,
            "action": "amari_duality_pythagorean",
            "mode": mode,
            "alpha": alpha_v,
            "d_alpha_p_q": d_a,
            "d_minus_alpha_q_p": d_dual,
            "duality_error": abs(d_a - d_dual),
            "fisher_rao": fr,
            "owner_sovereign": owner_sovereign_contract(),
        }

    if mode == "geodesics":
        p_v = params.get("p", [0.55, 0.25, 0.15, 0.05])
        q_v = params.get("q", [0.08, 0.17, 0.35, 0.40])
        n_steps = _assert_int_range(params.get("num_steps", 21), 3, MAX_GEODESIC_STEPS, "num_steps")
        res = compute_geodesics_simplex(p_v, q_v, num_steps=n_steps)
        res["action"] = "amari_duality_pythagorean"
        res["mode"] = mode
        res["owner_sovereign"] = owner_sovereign_contract()
        return res

    if mode == "i_projection":
        default_p = [0.10, 0.20, 0.30, 0.25, 0.15]
        default_r = [0.35, 0.25, 0.15, 0.15, 0.10]
        default_a = [[0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 0.0, 1.0, 0.0, 1.0]]
        p_v = params.get("p_in_m", default_p)
        a_v = params.get("constraint_matrix", default_a)
        if "constraint_rhs" in params:
            b_v = params["constraint_rhs"]
        else:
            p_arr = _assert_probability_vector(p_v, "p_in_m", min_len=2, max_len=MAX_SIMPLEX_DIM)
            a_arr = _assert_2d_float_array(a_v, "constraint_matrix", max_rows=MAX_CONSTRAINTS, max_cols=p_arr.size)
            b_v = (a_arr @ p_arr).tolist()
        res = i_projection_m_family(
            params.get("r", default_r),
            a_v,
            b_v,
            p_in_m=p_v,
            tol=params.get("tol", 1e-14),
        )
        res["action"] = "amari_duality_pythagorean"
        res["mode"] = mode
        res["owner_sovereign"] = owner_sovereign_contract()
        return res

    if mode == "m_projection":
        default_p = [0.12, 0.28, 0.15, 0.30, 0.15]
        default_f = [[0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 4.0, 9.0, 16.0]]
        res = m_projection_e_family(
            params.get("p", default_p),
            params.get("sufficient_stats", default_f),
            base_measure=params.get("base_measure", None),
            r_theta_in_e=params.get("r_theta_in_e", None),
            tol=params.get("tol", 1e-14),
        )
        res["action"] = "amari_duality_pythagorean"
        res["mode"] = mode
        res["owner_sovereign"] = owner_sovereign_contract()
        return res

    if mode == "full_suite":
        p_ref = np.array([0.10, 0.22, 0.28, 0.25, 0.15], dtype=np.float64)
        r_ref = np.array([0.36, 0.24, 0.16, 0.14, 0.10], dtype=np.float64)
        a_lin = np.array([[0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 0.0, 1.0, 0.0, 1.0]], dtype=np.float64)
        b_lin = a_lin @ p_ref
        i_proj = i_projection_m_family(r_ref, a_lin, b_lin, p_in_m=p_ref)

        f_exp = np.array([[0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 4.0, 9.0, 16.0]], dtype=np.float64)
        m_proj = m_projection_e_family(p_ref, f_exp, base_measure=r_ref)

        alphas = (-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0)
        alpha_table: dict[str, dict[str, float]] = {}
        max_duality_err = 0.0
        for a_val in alphas:
            d1 = amari_alpha_divergence(p_ref, r_ref, a_val)
            d2 = amari_alpha_divergence(r_ref, p_ref, -a_val)
            err = abs(d1 - d2)
            max_duality_err = max(max_duality_err, err)
            alpha_table[f"alpha_{a_val:+.1f}"] = {
                "d_alpha_p_r": d1,
                "d_minus_alpha_r_p": d2,
                "duality_error": err,
            }

        geod = compute_geodesics_simplex(p_ref, r_ref, num_steps=21)
        return {
            "ok": True,
            "action": "amari_duality_pythagorean",
            "mode": mode,
            "alpha_divergences": alpha_table,
            "max_alpha_duality_error": max_duality_err,
            "i_projection": i_proj,
            "m_projection": m_proj,
            "geodesics": geod,
            "owner_sovereign": owner_sovereign_contract(),
        }

    raise InfoGeomOTError(f"Unsupported mode for amari_duality_pythagorean: {mode!r}")


# ---------------------------------------------------------------------------
# Subsystem 3: Log-Domain Stabilized Sinkhorn OT & Wasserstein-2 Barycenters
# ---------------------------------------------------------------------------


def _pairwise_squared_euclidean(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute exact squared Euclidean cost matrix C_{ij} = ||x_i - y_j||_2^2."""
    x2 = x[:, None] if x.ndim == 1 else x
    y2 = y[:, None] if y.ndim == 1 else y
    if x2.shape[1] != y2.shape[1]:
        raise InfoGeomOTError("Support dimensions for source and target must match.")
    diff = x2[:, None, :] - y2[None, :, :]
    return np.sum(diff * diff, axis=-1)


def sinkhorn_ot_log_domain(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    cost_matrix: Sequence[Sequence[float]] | np.ndarray,
    *,
    epsilon: float = 0.05,
    tol: float = 1e-12,
    max_iters: int = 4000,
) -> dict[str, Any]:
    """Exact log-domain stabilized Sinkhorn-Knopp optimal transport:
        OT_eps(a, b) = min_{P in Pi(a, b)} <P, C> + eps * KL(P || a x b)
                     = max_{f, g} <f, a> + <g, b>
    Handles exact zero support weights cleanly by restricting to active support.
    """
    a_full = _assert_probability_vector(a, "a", min_len=2, max_len=MAX_SINKHORN_N, strictly_positive=False)
    b_full = _assert_probability_vector(b, "b", min_len=2, max_len=MAX_SINKHORN_N, strictly_positive=False)
    c_full = _assert_2d_float_array(
        cost_matrix,
        "cost_matrix",
        min_rows=a_full.size,
        max_rows=a_full.size,
        min_cols=b_full.size,
        max_cols=b_full.size,
        lo=0.0,
        hi=1e9,
    )
    eps = _assert_float_range(epsilon, 1e-4, 1e4, "epsilon")
    tol_f = _assert_float_range(tol, 1e-14, 1e-4, "tol")
    it_cap = _assert_int_range(max_iters, 10, MAX_SINKHORN_ITERS, "max_iters")

    ia = np.flatnonzero(a_full > 0.0)
    ib = np.flatnonzero(b_full > 0.0)
    a_act = a_full[ia]
    b_act = b_full[ib]
    c_act = c_full[np.ix_(ia, ib)]
    log_a = np.log(a_act)
    log_b = np.log(b_act)
    inv_eps = 1.0 / eps
    neg_c_over_eps = -c_act * inv_eps

    # Dual potentials f in R^{|ia|}, g in R^{|ib|} in cost units.
    # Schmitzer (2019) geometric epsilon-scaling warm-start for stiff small-epsilon regimes!
    f = np.zeros(a_act.size, dtype=np.float64)
    g = np.zeros(b_act.size, dtype=np.float64)

    c_scale = float(np.max(c_act)) if c_act.size > 0 else 0.0
    if c_scale > 0.0 and (c_scale / eps) > 40.0:
        eps_cur = max(eps, 0.25 * c_scale)
        while eps_cur > eps * 1.05:
            inv_ec = 1.0 / eps_cur
            neg_c_ec = -c_act * inv_ec
            for _ in range(30):
                f = -eps_cur * _logsumexp(neg_c_ec + (log_b + g * inv_ec)[None, :], axis=1)
                g = -eps_cur * _logsumexp(neg_c_ec + (log_a + f * inv_ec)[:, None], axis=0)
            shift = 0.5 * (float(np.mean(f)) - float(np.mean(g)))
            f -= shift
            g += shift
            eps_cur = max(eps, eps_cur * 0.35)

    iters = it_cap
    converged = False
    row_err = float("inf")
    col_err = float("inf")

    for step in range(1, it_cap + 1):
        # f_i = -eps * logsumexp_j(log b_j + (g_j - C_{ij}) / eps)
        f = -eps * _logsumexp(neg_c_over_eps + (log_b + g * inv_eps)[None, :], axis=1)
        # g_j = -eps * logsumexp_i(log a_i + (f_i - C_{ij}) / eps)
        g = -eps * _logsumexp(neg_c_over_eps + (log_a + f * inv_eps)[:, None], axis=0)

        if step % 50 == 0:
            shift = 0.5 * (float(np.mean(f)) - float(np.mean(g)))
            f -= shift
            g += shift

        if step % 10 == 0 or step == it_cap or step <= 5:
            log_p_act = log_a[:, None] + log_b[None, :] + (f[:, None] + g[None, :] - c_act) * inv_eps
            row_sums = np.exp(_logsumexp(log_p_act, axis=1))
            col_sums = np.exp(_logsumexp(log_p_act, axis=0))
            row_err = float(np.max(np.abs(row_sums - a_act)))
            col_err = float(np.max(np.abs(col_sums - b_act)))
            gap_est = abs(float(np.dot(f, row_sums - a_act) + np.dot(g, col_sums - b_act)))
            if max(row_err, col_err) <= tol_f and gap_est <= tol_f:
                iters = step
                converged = True
                break
            # Switch to exact quadratically-convergent Sinkhorn-Newton polish on stiff small-eps problems
            if step >= 150 and a_act.size >= 2:
                break

    # Exact safeguarded Sinkhorn-Newton polish on reduced convex dual Phi(f) = -<f, a> - <g*(f), b>
    # grad Phi(f) = P(f, g*(f)) 1 - a,  Hess Phi(f) = (1/eps) * (diag(r) - P diag(b)^{-1} P^T) >= 0
    if not converged and a_act.size >= 2:
        n_act = a_act.size
        for n_step in range(1, 45):
            g = -eps * _logsumexp(neg_c_over_eps + (log_a + f * inv_eps)[:, None], axis=0)
            log_p_act = log_a[:, None] + log_b[None, :] + (f[:, None] + g[None, :] - c_act) * inv_eps
            p_cur = np.exp(log_p_act)
            r_cur = np.sum(p_cur, axis=1)
            c_cur = np.sum(p_cur, axis=0)
            grad_f = r_cur - a_act
            row_err = float(np.max(np.abs(grad_f)))
            col_err = float(np.max(np.abs(c_cur - b_act)))
            gap_est = abs(float(np.dot(f, grad_f) + np.dot(g, c_cur - b_act)))
            if max(row_err, col_err) <= tol_f and gap_est <= tol_f:
                iters += n_step
                converged = True
                break

            phi_cur = -float(np.dot(f, a_act) + np.dot(g, b_act))
            # Exact Schur-complement Hessian with gauge pin df[0] = 0
            p_scaled = p_cur / np.sqrt(b_act)[None, :]
            hess_full = inv_eps * (np.diag(r_cur) - p_scaled @ p_scaled.T)
            hess_sub = 0.5 * (hess_full[1:, 1:] + hess_full[1:, 1:].T)
            g_sub = grad_f[1:]
            tr_scale = max(float(np.trace(hess_sub)) / float(n_act - 1), 1.0)
            ridge = 1e-12 * tr_scale
            df_sub = None
            for _ in range(10):
                try:
                    cand = np.linalg.solve(hess_sub + ridge * np.eye(n_act - 1, dtype=np.float64), g_sub)
                    if float(np.dot(g_sub, cand)) > 0.0:
                        df_sub = cand
                        break
                except np.linalg.LinAlgError:
                    pass
                ridge *= 100.0
            if df_sub is None:
                break
            df = np.zeros(n_act, dtype=np.float64)
            df[1:] = df_sub

            # Backtracking line search ensuring monotone decrease of Phi(f) or residual
            alpha_ls = 1.0
            slope = float(np.dot(grad_f, df))
            accepted = False
            while alpha_ls >= 1e-12:
                f_try = f - alpha_ls * df
                g_try = -eps * _logsumexp(neg_c_over_eps + (log_a + f_try * inv_eps)[:, None], axis=0)
                phi_try = -float(np.dot(f_try, a_act) + np.dot(g_try, b_act))
                log_p_try = log_a[:, None] + log_b[None, :] + (f_try[:, None] + g_try[None, :] - c_act) * inv_eps
                r_try = np.exp(_logsumexp(log_p_try, axis=1))
                err_try = float(np.max(np.abs(r_try - a_act)))
                if math.isfinite(phi_try) and (
                    phi_try <= phi_cur - 1e-4 * alpha_ls * slope
                    or (err_try < row_err * 0.9 and phi_try <= phi_cur + 1e-12 * max(1.0, abs(phi_cur)))
                ):
                    f, g = f_try, g_try
                    accepted = True
                    break
                alpha_ls *= 0.5
            if not accepted:
                break
        else:
            iters += 45

    # One final exact log-domain refinement if needed for primal-dual machine parity
    if a_act.size >= 2:
        g = -eps * _logsumexp(neg_c_over_eps + (log_a + f * inv_eps)[:, None], axis=0)
        log_p_act = log_a[:, None] + log_b[None, :] + (f[:, None] + g[None, :] - c_act) * inv_eps
        p_act = np.exp(log_p_act)
        row_err = float(np.max(np.abs(np.sum(p_act, axis=1) - a_act)))
        col_err = float(np.max(np.abs(np.sum(p_act, axis=0) - b_act)))
        if max(row_err, col_err) <= tol_f:
            converged = True
    else:
        log_p_act = log_a[:, None] + log_b[None, :] + (f[:, None] + g[None, :] - c_act) * inv_eps
        p_act = np.exp(log_p_act)
        row_err = float(np.max(np.abs(np.sum(p_act, axis=1) - a_act)))
        col_err = float(np.max(np.abs(np.sum(p_act, axis=0) - b_act)))

    transport_cost = float(np.sum(p_act * c_act))
    # Exact KL(P || a x b) = sum P_{ij} * (f_i + g_j - C_{ij}) / eps (zero 0*log(0) issues!)
    log_ratio = (f[:, None] + g[None, :] - c_act) * inv_eps
    kl_p_ab = float(np.sum(p_act * log_ratio))
    primal_ot = transport_cost + eps * kl_p_ab
    dual_ot = float(np.dot(f, a_act) + np.dot(g, b_act))
    primal_dual_gap = abs(primal_ot - dual_ot)

    p_full = np.zeros((a_full.size, b_full.size), dtype=np.float64)
    p_full[np.ix_(ia, ib)] = p_act

    return {
        "ok": True,
        "converged": converged,
        "iterations": int(iters),
        "epsilon": eps,
        "transport_plan": p_full,
        "f_potential": f,
        "g_potential": g,
        "row_marginal_error": row_err,
        "col_marginal_error": col_err,
        "max_marginal_error": max(row_err, col_err),
        "transport_cost": transport_cost,
        "kl_plan_to_product": kl_p_ab,
        "entropic_ot_cost": primal_ot,
        "dual_ot_cost": dual_ot,
        "primal_dual_gap": primal_dual_gap,
    }


def sinkhorn_self_ot_log_domain(
    a: Sequence[float] | np.ndarray,
    cost_matrix: Sequence[Sequence[float]] | np.ndarray,
    *,
    epsilon: float = 0.05,
    tol: float = 1e-13,
    max_iters: int = 1000,
) -> dict[str, Any]:
    """Fast symmetric damped log-domain Sinkhorn solver for OT_eps(a, a) when C = C^T."""
    a_full = _assert_probability_vector(a, "a", min_len=2, max_len=MAX_SINKHORN_N, strictly_positive=False)
    c_full = _assert_2d_float_array(
        cost_matrix,
        "cost_matrix",
        min_rows=a_full.size,
        max_rows=a_full.size,
        min_cols=a_full.size,
        max_cols=a_full.size,
        lo=0.0,
        hi=1e9,
    )
    if float(np.max(np.abs(c_full - c_full.T))) > 1e-10:
        raise InfoGeomOTError("cost_matrix must be symmetric for self-transport OT_eps(a, a).")
    eps = _assert_float_range(epsilon, 1e-4, 1e4, "epsilon")
    tol_f = _assert_float_range(tol, 1e-15, 1e-5, "tol")
    it_cap = _assert_int_range(max_iters, 5, MAX_SINKHORN_ITERS, "max_iters")

    ia = np.flatnonzero(a_full > 0.0)
    a_act = a_full[ia]
    c_act = 0.5 * (c_full[np.ix_(ia, ia)] + c_full[np.ix_(ia, ia)].T)
    log_a = np.log(a_act)
    inv_eps = 1.0 / eps
    neg_c_over_eps = -c_act * inv_eps

    f = np.zeros(a_act.size, dtype=np.float64)
    iters = it_cap
    converged = False
    for step in range(1, it_cap + 1):
        f_new = -eps * _logsumexp(neg_c_over_eps + (log_a + f * inv_eps)[None, :], axis=1)
        f_next = 0.5 * (f + f_new)
        diff = float(np.max(np.abs(f_next - f)))
        f = f_next
        if diff <= tol_f * max(1.0, float(np.max(np.abs(f)))):
            iters = step
            converged = True
            break

    # Final exact single projection to eliminate any residual damping offset
    f = -eps * _logsumexp(neg_c_over_eps + (log_a + f * inv_eps)[None, :], axis=1)
    log_p = log_a[:, None] + log_a[None, :] + (f[:, None] + f[None, :] - c_act) * inv_eps
    p_act = np.exp(log_p)
    marg_err = float(np.max(np.abs(np.sum(p_act, axis=1) - a_act)))
    dual_ot = float(2.0 * np.dot(f, a_act))
    primal_ot = float(np.sum(p_act * c_act) + eps * np.sum(p_act * ((f[:, None] + f[None, :] - c_act) * inv_eps)))
    return {
        "ok": True,
        "converged": converged,
        "iterations": int(iters),
        "entropic_ot_cost": primal_ot,
        "dual_ot_cost": dual_ot,
        "max_marginal_error": marg_err,
    }


def sinkhorn_divergence_log_domain(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    cost_matrix: Sequence[Sequence[float]] | np.ndarray,
    *,
    epsilon: float = 0.05,
    tol: float = 1e-12,
    max_iters: int = 4000,
) -> dict[str, Any]:
    """Exact debiased Sinkhorn divergence on common support (symmetric cost C):
        S_eps(a, b) = OT_eps(a, b) - 0.5 * OT_eps(a, a) - 0.5 * OT_eps(b, b) >= 0.
    """
    a_arr = _assert_probability_vector(a, "a", min_len=2, max_len=MAX_SINKHORN_N, strictly_positive=False)
    b_arr = _assert_probability_vector(
        b, "b", min_len=a_arr.size, max_len=a_arr.size, strictly_positive=False
    )
    c_arr = _assert_2d_float_array(
        cost_matrix,
        "cost_matrix",
        min_rows=a_arr.size,
        max_rows=a_arr.size,
        min_cols=a_arr.size,
        max_cols=a_arr.size,
        lo=0.0,
        hi=1e9,
    )
    if float(np.max(np.abs(c_arr - c_arr.T))) > 1e-10:
        raise InfoGeomOTError("cost_matrix must be symmetric for Sinkhorn divergence S_eps(a, b).")

    ot_ab = sinkhorn_ot_log_domain(a_arr, b_arr, c_arr, epsilon=epsilon, tol=tol, max_iters=max_iters)
    ot_aa = sinkhorn_self_ot_log_domain(a_arr, c_arr, epsilon=epsilon, tol=min(tol, 1e-13), max_iters=max_iters)
    ot_bb = sinkhorn_self_ot_log_domain(b_arr, c_arr, epsilon=epsilon, tol=min(tol, 1e-13), max_iters=max_iters)

    # Use consistent dual energies (exact to < 1e-13, and identical when a == b)
    s_eps = float(ot_ab["dual_ot_cost"] - 0.5 * ot_aa["dual_ot_cost"] - 0.5 * ot_bb["dual_ot_cost"])
    # Also compute exact primal S_eps for cross-check
    s_eps_primal = float(
        ot_ab["entropic_ot_cost"] - 0.5 * ot_aa["entropic_ot_cost"] - 0.5 * ot_bb["entropic_ot_cost"]
    )
    return {
        "ok": True,
        "epsilon": float(epsilon),
        "ot_ab": float(ot_ab["entropic_ot_cost"]),
        "ot_aa": float(ot_aa["entropic_ot_cost"]),
        "ot_bb": float(ot_bb["entropic_ot_cost"]),
        "transport_cost_ab": float(ot_ab["transport_cost"]),
        "sinkhorn_divergence": s_eps,
        "sinkhorn_divergence_primal": s_eps_primal,
        "primal_dual_parity_error": abs(s_eps - s_eps_primal),
        "max_marginal_error": float(ot_ab["max_marginal_error"]),
        "row_marginal_error": float(ot_ab["row_marginal_error"]),
        "col_marginal_error": float(ot_ab["col_marginal_error"]),
        "primal_dual_gap_ab": float(ot_ab["primal_dual_gap"]),
        "iterations_ab": int(ot_ab["iterations"]),
    }


def wasserstein2_barycenter_log_domain(
    distributions: Sequence[Sequence[float]] | np.ndarray,
    cost_matrix: Sequence[Sequence[float]] | np.ndarray,
    *,
    weights: Sequence[float] | None = None,
    epsilon: float = 0.05,
    debiased: bool = True,
    tol: float = 1e-10,
    max_iters: int = 500,
) -> dict[str, Any]:
    """Log-domain stabilized Wasserstein-2 barycenter (Benamou et al. 2015 IBP
    + Janati et al. 2020 exact self-debiasing potential log(c)).
    """
    if isinstance(distributions, np.ndarray):
        if distributions.ndim != 2:
            raise InfoGeomOTError("distributions must be a 2D array of shape (M, N).")
        dist_rows = distributions.tolist()
    elif isinstance(distributions, (list, tuple)):
        dist_rows = list(distributions)
    else:
        raise InfoGeomOTError("distributions must be a list of probability vectors.")

    m_cnt = len(dist_rows)
    if m_cnt < 2 or m_cnt > MAX_BARYCENTER_DISTS:
        raise InfoGeomOTError(f"Number of distributions must be in [2, {MAX_BARYCENTER_DISTS}], got {m_cnt}.")

    first = _assert_probability_vector(
        dist_rows[0], "distributions[0]", min_len=2, max_len=MAX_SINKHORN_N, strictly_positive=False
    )
    n_grid = first.size
    a_stack = np.empty((m_cnt, n_grid), dtype=np.float64)
    a_stack[0] = first
    for k in range(1, m_cnt):
        a_stack[k] = _assert_probability_vector(
            dist_rows[k], f"distributions[{k}]", min_len=n_grid, max_len=n_grid, strictly_positive=False
        )

    c_mat = _assert_2d_float_array(
        cost_matrix,
        "cost_matrix",
        min_rows=n_grid,
        max_rows=n_grid,
        min_cols=n_grid,
        max_cols=n_grid,
        lo=0.0,
        hi=1e9,
    )
    if weights is None:
        w = np.full(m_cnt, 1.0 / float(m_cnt), dtype=np.float64)
    else:
        w = _assert_probability_vector(weights, "weights", min_len=m_cnt, max_len=m_cnt, strictly_positive=True)

    eps = _assert_float_range(epsilon, 1e-4, 1e4, "epsilon")
    deb = _assert_bool(debiased, "debiased")
    tol_f = _assert_float_range(tol, 1e-13, 1e-3, "tol")
    it_cap = _assert_int_range(max_iters, 5, MAX_BARYCENTER_ITERS, "max_iters")

    # Floor zero entries softly in log-domain only via mask (exact active indices per k)
    neg_c_over_eps = -c_mat / eps
    active_idx = [np.flatnonzero(a_stack[k] > 0.0) for k in range(m_cnt)]
    log_a_act = [np.log(a_stack[k][active_idx[k]]) for k in range(m_cnt)]

    alpha = np.zeros((m_cnt, n_grid), dtype=np.float64)
    log_c = np.zeros(n_grid, dtype=np.float64)
    log_p = np.full(n_grid, -math.log(float(n_grid)), dtype=np.float64)
    p = np.exp(log_p)

    iters = it_cap
    converged = False
    last_diff = float("inf")

    for step in range(1, it_cap + 1):
        s_mat = np.empty((m_cnt, n_grid), dtype=np.float64)
        for k in range(m_cnt):
            ik = active_idx[k]
            m_sub = neg_c_over_eps[:, ik]  # shape (N, |ik|)
            # beta_j = log a_j - logsumexp_i(M_{ij} + alpha_i)
            beta_k = log_a_act[k] - _logsumexp(m_sub + alpha[k][:, None], axis=0)
            # s_i = logsumexp_j(M_{ij} + beta_j)
            s_mat[k] = _logsumexp(m_sub + beta_k[None, :], axis=1)

        weighted_s = np.sum(w[:, None] * s_mat, axis=0)
        log_p_raw = (log_c + weighted_s) if deb else weighted_s
        log_p_new = log_p_raw - float(_logsumexp(log_p_raw))
        p_new = np.exp(log_p_new)

        # Update per-distribution row log-potentials alpha^{(k)} = log p - s^{(k)}
        alpha = log_p_new[None, :] - s_mat

        # Janati et al. (2020) exact self-debiasing potential update in log-domain
        if deb:
            for _ in range(2):
                s_self = _logsumexp(neg_c_over_eps + log_c[None, :], axis=1)
                log_c = 0.5 * (log_c + log_p_new - s_self)

        last_diff = float(np.max(np.abs(p_new - p)))
        p = p_new
        log_p = log_p_new
        if last_diff <= tol_f and step >= 10:
            iters = step
            converged = True
            break

    return {
        "ok": True,
        "converged": converged,
        "iterations": int(iters),
        "debiased": deb,
        "epsilon": eps,
        "barycenter": p.tolist(),
        "mass_sum": float(np.sum(p)),
        "last_linf_change": float(last_diff),
    }


def _find_1d_peaks(density: np.ndarray, grid: np.ndarray, *, rel_height: float = 0.15) -> list[dict[str, float]]:
    """Detect local maxima above rel_height * max(density)."""
    max_d = float(np.max(density))
    if max_d <= 0.0:
        return []
    thresh = rel_height * max_d
    peaks: list[dict[str, float]] = []
    n = density.size
    for i in range(n):
        left_ok = True if i == 0 else density[i] >= density[i - 1]
        right_ok = True if i == n - 1 else density[i] > density[i + 1]
        if left_ok and right_ok and density[i] >= thresh:
            peaks.append({"index": int(i), "x": float(grid[i]), "density": float(density[i])})
    return peaks


def _discretized_gaussian_1d(grid: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    z = (grid - mu) / sigma
    log_w = -0.5 * z * z
    return np.exp(log_w - float(_logsumexp(log_w)))


def analyze_barycenter_vs_euclidean_mixture(
    *,
    scenario: str = "shifted_unimodal",
    grid_points: int = 81,
    epsilon: float = 0.05,
    weights: Sequence[float] = (0.5, 0.5),
    debiased: bool = True,
) -> dict[str, Any]:
    """Compare log-stabilized Wasserstein-2 barycenter against Euclidean mixture on
    shifted unimodal or bimodal 1D Gaussians.
    """
    n_pts = _assert_int_range(grid_points, 21, MAX_SINKHORN_N, "grid_points")
    eps = _assert_float_range(epsilon, 0.005, 5.0, "epsilon")
    w = _assert_probability_vector(weights, "weights", min_len=2, max_len=2, strictly_positive=True)
    deb = _assert_bool(debiased, "debiased")

    grid = np.linspace(-6.0, 6.0, n_pts)
    cost = _pairwise_squared_euclidean(grid, grid)

    if scenario == "shifted_unimodal":
        mu1, mu2, sig = -2.5, 2.5, 0.5
        a1 = _discretized_gaussian_1d(grid, mu1, sig)
        a2 = _discretized_gaussian_1d(grid, mu2, sig)
        exact_mu = float(w[0] * mu1 + w[1] * mu2)
        exact_var = float(sig * sig)
        exact_bary = _discretized_gaussian_1d(grid, exact_mu, sig)
    elif scenario == "shifted_bimodal":
        sig = 0.35
        a1 = 0.5 * _discretized_gaussian_1d(grid, -3.5, sig) + 0.5 * _discretized_gaussian_1d(grid, -1.5, sig)
        a2 = 0.5 * _discretized_gaussian_1d(grid, 1.5, sig) + 0.5 * _discretized_gaussian_1d(grid, 3.5, sig)
        a1 /= float(np.sum(a1))
        a2 /= float(np.sum(a2))
        shift = float(w[0] * (-2.5) + w[1] * (2.5))
        exact_mu = shift
        exact_var = float(sig * sig + 1.0)  # two modes at shift +/- 1.0
        exact_bary = 0.5 * _discretized_gaussian_1d(grid, shift - 1.0, sig) + 0.5 * _discretized_gaussian_1d(
            grid, shift + 1.0, sig
        )
        exact_bary /= float(np.sum(exact_bary))
    else:
        raise InfoGeomOTError(f"Unsupported barycenter scenario: {scenario!r}")

    bary_res = wasserstein2_barycenter_log_domain(
        [a1, a2], cost, weights=w, epsilon=eps, debiased=deb, tol=1e-10, max_iters=600
    )
    bary = np.asarray(bary_res["barycenter"], dtype=np.float64)
    euc = w[0] * a1 + w[1] * a2

    bary_mean = float(np.sum(grid * bary))
    bary_var = float(np.sum(((grid - bary_mean) ** 2) * bary))
    euc_mean = float(np.sum(grid * euc))
    euc_var = float(np.sum(((grid - euc_mean) ** 2) * euc))

    bary_peaks = _find_1d_peaks(bary, grid, rel_height=0.20)
    euc_peaks = _find_1d_peaks(euc, grid, rel_height=0.20)

    mid_idx = int(np.argmin(np.abs(grid - exact_mu)))
    bary_mid_density = float(bary[mid_idx])
    euc_mid_density = float(euc[mid_idx])
    midpoint_ratio = float(bary_mid_density / max(euc_mid_density, 1e-15))
    l1_to_exact = float(np.sum(np.abs(bary - exact_bary)))

    return {
        "ok": True,
        "scenario": scenario,
        "grid_points": int(n_pts),
        "epsilon": eps,
        "debiased": deb,
        "weights": w.tolist(),
        "barycenter_iterations": int(bary_res["iterations"]),
        "barycenter_converged": bool(bary_res["converged"]),
        "barycenter_mean": bary_mean,
        "exact_analytical_mean": exact_mu,
        "barycenter_mean_error": abs(bary_mean - exact_mu),
        "barycenter_variance": bary_var,
        "exact_analytical_variance": exact_var,
        "barycenter_variance_error": abs(bary_var - exact_var),
        "euclidean_mixture_mean": euc_mean,
        "euclidean_mixture_variance": euc_var,
        "variance_compression_ratio_euc_over_w2": float(euc_var / max(bary_var, 1e-12)),
        "barycenter_peak_count": len(bary_peaks),
        "euclidean_peak_count": len(euc_peaks),
        "barycenter_peaks": bary_peaks,
        "euclidean_peaks": euc_peaks,
        "barycenter_midpoint_density": bary_mid_density,
        "euclidean_midpoint_density": euc_mid_density,
        "midpoint_density_ratio_w2_over_euc": midpoint_ratio,
        "l1_distance_to_exact_w2_barycenter": l1_to_exact,
    }


_SINKHORN_MODE_KEYS: dict[str, frozenset[str]] = {
    "sinkhorn_ot": frozenset({"mode", "a", "b", "cost_matrix", "support_x", "support_y", "epsilon", "tol", "max_iters"}),
    "sinkhorn_divergence": frozenset({
        "mode",
        "a",
        "b",
        "cost_matrix",
        "support_x",
        "support_y",
        "epsilon",
        "tol",
        "max_iters",
    }),
    "w2_barycenter": frozenset({
        "mode",
        "distributions",
        "cost_matrix",
        "support_x",
        "weights",
        "epsilon",
        "debiased",
        "tol",
        "max_iters",
        "scenario",
        "grid_points",
    }),
    "full_suite": frozenset({"mode", "epsilon"}),
}


def sinkhorn_ot_and_barycenter_action(params: Mapping[str, Any]) -> dict[str, Any]:
    mode = _assert_str(params.get("mode", "full_suite"), "mode")
    if mode not in _SINKHORN_MODE_KEYS:
        raise InfoGeomOTError(f"Unsupported mode for sinkhorn_ot_and_barycenter: {mode!r}")
    _validate_allowed_keys(params, _SINKHORN_MODE_KEYS[mode], f"sinkhorn_ot_and_barycenter[{mode}]")

    if mode in ("sinkhorn_ot", "sinkhorn_divergence"):
        eps = _assert_float_range(params.get("epsilon", 0.05), 1e-4, 1e4, "epsilon")
        tol = _assert_float_range(params.get("tol", 1e-12), 1e-14, 1e-4, "tol")
        max_it = _assert_int_range(params.get("max_iters", 4000), 10, MAX_SINKHORN_ITERS, "max_iters")

        if "a" in params and "b" in params:
            a_v = _assert_probability_vector(params["a"], "a", min_len=2, max_len=MAX_SINKHORN_N, strictly_positive=False)
            b_v = _assert_probability_vector(params["b"], "b", min_len=2, max_len=MAX_SINKHORN_N, strictly_positive=False)
            if "cost_matrix" in params:
                c_v = _assert_2d_float_array(
                    params["cost_matrix"],
                    "cost_matrix",
                    min_rows=a_v.size,
                    max_rows=a_v.size,
                    min_cols=b_v.size,
                    max_cols=b_v.size,
                    lo=0.0,
                    hi=1e9,
                )
            else:
                sx = _assert_1d_float_array(
                    params.get("support_x", np.linspace(-2.0, 2.0, a_v.size).tolist()),
                    "support_x",
                    min_len=a_v.size,
                    max_len=a_v.size,
                )
                sy = _assert_1d_float_array(
                    params.get("support_y", np.linspace(-2.0, 2.0, b_v.size).tolist()),
                    "support_y",
                    min_len=b_v.size,
                    max_len=b_v.size,
                )
                c_v = _pairwise_squared_euclidean(sx, sy)
        else:
            grid = np.linspace(-4.0, 4.0, 33)
            a_v = _discretized_gaussian_1d(grid, -1.2, 0.55)
            b_v = _discretized_gaussian_1d(grid, 1.4, 0.70)
            c_v = _pairwise_squared_euclidean(grid, grid)

        if mode == "sinkhorn_ot":
            res = sinkhorn_ot_log_domain(a_v, b_v, c_v, epsilon=eps, tol=tol, max_iters=max_it)
            res["transport_plan"] = res["transport_plan"].tolist()
            res["f_potential"] = res["f_potential"].tolist()
            res["g_potential"] = res["g_potential"].tolist()
        else:
            res = sinkhorn_divergence_log_domain(a_v, b_v, c_v, epsilon=eps, tol=tol, max_iters=max_it)
            self_a = sinkhorn_divergence_log_domain(a_v, a_v, c_v, epsilon=eps, tol=tol, max_iters=max_it)
            res["self_divergence_a_a"] = float(self_a["sinkhorn_divergence"])
        res["action"] = "sinkhorn_ot_and_barycenter"
        res["mode"] = mode
        res["owner_sovereign"] = owner_sovereign_contract()
        return res

    if mode == "w2_barycenter":
        if "distributions" in params:
            dists = params["distributions"]
            if not isinstance(dists, (list, tuple)) or len(dists) < 2:
                raise InfoGeomOTError("distributions must be a list of at least 2 probability vectors.")
            n_grid = len(dists[0])
            if "cost_matrix" in params:
                c_mat = params["cost_matrix"]
            else:
                sx = _assert_1d_float_array(
                    params.get("support_x", np.linspace(-4.0, 4.0, n_grid).tolist()),
                    "support_x",
                    min_len=n_grid,
                    max_len=n_grid,
                )
                c_mat = _pairwise_squared_euclidean(sx, sx)
            res = wasserstein2_barycenter_log_domain(
                dists,
                c_mat,
                weights=params.get("weights", None),
                epsilon=params.get("epsilon", 0.05),
                debiased=params.get("debiased", True),
                tol=params.get("tol", 1e-10),
                max_iters=params.get("max_iters", 500),
            )
        else:
            res = analyze_barycenter_vs_euclidean_mixture(
                scenario=_assert_str(params.get("scenario", "shifted_unimodal"), "scenario"),
                grid_points=params.get("grid_points", 81),
                epsilon=params.get("epsilon", 0.05),
                weights=params.get("weights", (0.5, 0.5)),
                debiased=params.get("debiased", True),
            )
        res["action"] = "sinkhorn_ot_and_barycenter"
        res["mode"] = mode
        res["owner_sovereign"] = owner_sovereign_contract()
        return res

    if mode == "full_suite":
        grid = np.linspace(-4.0, 4.0, 41)
        c_grid = _pairwise_squared_euclidean(grid, grid)
        a_g = _discretized_gaussian_1d(grid, -1.5, 0.55)
        b_g = _discretized_gaussian_1d(grid, 1.5, 0.75)
        eps = _assert_float_range(params.get("epsilon", 0.05), 1e-4, 1e4, "epsilon")
        s_ab = sinkhorn_divergence_log_domain(a_g, b_g, c_grid, epsilon=eps)
        s_ba = sinkhorn_divergence_log_domain(b_g, a_g, c_grid, epsilon=eps)
        s_aa = sinkhorn_divergence_log_domain(a_g, a_g, c_grid, epsilon=eps)
        bary_uni = analyze_barycenter_vs_euclidean_mixture(
            scenario="shifted_unimodal", grid_points=81, epsilon=eps, weights=(0.5, 0.5), debiased=True
        )
        bary_bi = analyze_barycenter_vs_euclidean_mixture(
            scenario="shifted_bimodal", grid_points=81, epsilon=eps, weights=(0.5, 0.5), debiased=True
        )
        return {
            "ok": True,
            "action": "sinkhorn_ot_and_barycenter",
            "mode": mode,
            "sinkhorn_divergence_ab": s_ab,
            "sinkhorn_symmetry_error": abs(s_ab["sinkhorn_divergence"] - s_ba["sinkhorn_divergence"]),
            "sinkhorn_self_divergence_aa": float(s_aa["sinkhorn_divergence"]),
            "barycenter_shifted_unimodal": bary_uni,
            "barycenter_shifted_bimodal": bary_bi,
            "owner_sovereign": owner_sovereign_contract(),
        }

    raise InfoGeomOTError(f"Unsupported mode for sinkhorn_ot_and_barycenter: {mode!r}")


# ---------------------------------------------------------------------------
# Subsystem 4: OT Conditional Flow Matching (OT-CFM) & CNF Density Conservation
# ---------------------------------------------------------------------------


def bures_wasserstein_gaussian_ot(
    mu0: Sequence[float] | np.ndarray,
    cov0: Sequence[Sequence[float]] | np.ndarray,
    mu1: Sequence[float] | np.ndarray,
    cov1: Sequence[Sequence[float]] | np.ndarray,
) -> dict[str, Any]:
    """Exact closed-form Brenier/Monge OT map and Bures-Wasserstein W_2^2 distance
    between d-D Gaussians N(mu0, cov0) and N(mu1, cov1):

        M = (Sigma_0^{1/2} Sigma_1 Sigma_0^{1/2})^{1/2}
        A = Sigma_0^{-1/2} M Sigma_0^{-1/2}      (SPD Brenier matrix)
        T(x) = mu_1 + A (x - mu_0)
        W_2^2 = ||mu_0 - mu_1||_2^2 + Tr(Sigma_0 + Sigma_1 - 2 M)
    """
    m0 = _assert_1d_float_array(mu0, "mu0", min_len=1, max_len=MAX_OT_CFM_DIM)
    d = m0.shape[0]
    m1 = _assert_1d_float_array(mu1, "mu1", min_len=d, max_len=d)
    s0 = _assert_spd_matrix(cov0, "cov0", max_dim=MAX_OT_CFM_DIM)
    s1 = _assert_spd_matrix(cov1, "cov1", max_dim=MAX_OT_CFM_DIM)
    if s0.shape[0] != d or s1.shape[0] != d:
        raise InfoGeomOTError("Dimensions of mu0, cov0, mu1, cov1 must match.")

    s0_sqrt, s0_inv_sqrt, _, _ = _spd_sqrt_and_inv_sqrt(s0)
    sandwich = s0_sqrt @ s1 @ s0_sqrt
    sandwich = 0.5 * (sandwich + sandwich.T)
    m_mat, _, _, _ = _spd_sqrt_and_inv_sqrt(sandwich)

    a_mat = s0_inv_sqrt @ m_mat @ s0_inv_sqrt
    a_mat = 0.5 * (a_mat + a_mat.T)

    # Exact Bures-Wasserstein squared distance
    mean_diff = m1 - m0
    mean_term = float(np.dot(mean_diff, mean_diff))
    bures_term = float(np.trace(s0 + s1 - 2.0 * m_mat))
    if bures_term < 0.0 and abs(bures_term) < 1e-12:
        bures_term = 0.0
    w2_sq = mean_term + bures_term

    # Exact expectation E_{x0 ~ p0}[||T(x0) - x0||_2^2] = ||mu1 - mu0||^2 + Tr((A - I) Sigma_0 (A - I))
    a_minus_i = a_mat - np.eye(d, dtype=np.float64)
    expected_transport_sq = mean_term + float(np.trace(a_minus_i @ s0 @ a_minus_i))
    w2_identity_err = abs(expected_transport_sq - w2_sq)

    pushforward_cov = a_mat @ s0 @ a_mat
    pushforward_cov_err = float(np.linalg.norm(pushforward_cov - s1, ord="fro"))
    a_eigvals = np.linalg.eigvalsh(a_mat)

    return {
        "ok": True,
        "dimension": int(d),
        "mu0": m0,
        "cov0": s0,
        "mu1": m1,
        "cov1": s1,
        "brenier_matrix_A": a_mat,
        "bures_middle_M": m_mat,
        "w2_squared": float(w2_sq),
        "w2_distance": float(math.sqrt(max(0.0, w2_sq))),
        "expected_monge_transport_sq": float(expected_transport_sq),
        "w2_identity_error": float(w2_identity_err),
        "pushforward_covariance_fro_error": float(pushforward_cov_err),
        "brenier_matrix_min_eigenvalue": float(np.min(a_eigvals)),
        "brenier_matrix_symmetry_error": float(np.max(np.abs(a_mat - a_mat.T))),
    }


def _ot_cfm_velocity_and_div(
    x: np.ndarray,
    t: float,
    mu0: np.ndarray,
    mu1: np.ndarray,
    a_mat: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Exact McCann OT-CFM marginal Eulerian velocity field v_t(x) and divergence
    Tr(grad_x v_t(x)):
        B_t = (1 - t) I + t A,   mu_t = (1 - t) mu0 + t mu1
        J_v(t) = (A - I) B_t^{-1}
        v_t(x) = (mu1 - mu0) + (x - mu_t) @ J_v(t)^T
        div v_t = Tr(J_v(t))
    """
    d = mu0.shape[0]
    eye = np.eye(d, dtype=np.float64)
    b_t = (1.0 - t) * eye + t * a_mat
    a_minus_i = a_mat - eye
    # Solve B_t X = (A - I)^T = A - I => J_v = (A - I) B_t^{-1} = X^T
    j_v = np.linalg.solve(b_t, a_minus_i).T
    mu_t = (1.0 - t) * mu0 + t * mu1
    vel = (mu1 - mu0)[None, :] + (x - mu_t[None, :]) @ j_v.T
    div_v = float(np.trace(j_v))
    return vel, div_v


def _independent_cfm_kinetic_action(
    mu0: np.ndarray, cov0: np.ndarray, mu1: np.ndarray, cov1: np.ndarray
) -> float:
    """Exact Benamou-Brenier kinetic energy int_0^1 E[||v_t^{ind}(x_t)||^2] dt for
    independent-coupling CFM (x0 perp x1) via 48-point Gauss-Legendre quadrature.
    """
    gl_x, gl_w = np.polynomial.legendre.leggauss(48)
    ts = 0.5 * (gl_x + 1.0)
    ws = 0.5 * gl_w
    mean_sq = float(np.dot(mu1 - mu0, mu1 - mu0))
    total = 0.0
    for tn, wn in zip(ts, ws):
        t = float(tn)
        cov_t = ((1.0 - t) ** 2) * cov0 + (t * t) * cov1
        cross = t * cov1 - (1.0 - t) * cov0  # Cov(x1 - x0, x_t)
        # Tr(cross @ cov_t^{-1} @ cross)
        sol = np.linalg.solve(cov_t, cross)
        total += float(wn) * (mean_sq + float(np.trace(cross @ sol)))
    return float(total)


def integrate_ot_cfm_rk4(
    mu0: Sequence[float] | np.ndarray = (-1.5, 0.8),
    cov0: Sequence[Sequence[float]] | np.ndarray = ((1.4, 0.55), (0.55, 0.75)),
    mu1: Sequence[float] | np.ndarray = (2.2, -1.3),
    cov1: Sequence[Sequence[float]] | np.ndarray = ((0.65, -0.40), (-0.40, 1.85)),
    *,
    num_samples: int = 32,
    num_steps: int = 160,
    seed: int = DEFAULT_SEED,
    x0_points: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify exact OT-CFM straight-line displacement interpolation, Bures-Wasserstein
    W_2^2 distance, augmented RK4 ODE pushforward + instantaneous change-of-variables
    d/dt log p_t = -Tr(grad v_t) density conservation, forward-backward invertibility,
    Benamou-Brenier optimality vs independent CFM, and empirical OT-CFM OLS regression.
    """
    ot = bures_wasserstein_gaussian_ot(mu0, cov0, mu1, cov1)
    m0: np.ndarray = ot["mu0"]
    s0: np.ndarray = ot["cov0"]
    m1: np.ndarray = ot["mu1"]
    s1: np.ndarray = ot["cov1"]
    a_mat: np.ndarray = ot["brenier_matrix_A"]
    d = int(ot["dimension"])

    n_steps = _assert_int_range(num_steps, 16, MAX_RK4_STEPS, "num_steps")
    s_int = _assert_int_range(seed, 0, 2**31 - 1, "seed")
    if x0_points is not None:
        x0 = _assert_2d_float_array(
            x0_points, "x0_points", min_rows=1, max_rows=MAX_OT_CFM_SAMPLES, min_cols=d, max_cols=d
        )
        n_samp = int(x0.shape[0])
    else:
        n_samp = _assert_int_range(num_samples, 4, MAX_OT_CFM_SAMPLES, "num_samples")
        rng = np.random.default_rng(s_int)
        chol0 = np.linalg.cholesky(s0)
        x0 = m0[None, :] + rng.standard_normal((n_samp, d)) @ chol0.T

    # Analytical Brenier pushforward T(x0)
    x1_exact = m1[None, :] + (x0 - m0[None, :]) @ a_mat.T
    log_p0 = _multivariate_gaussian_log_pdf(x0, m0, s0)

    # Ensure even step count so t = 0.5 is hit exactly for midpoint verification
    if n_steps % 2 != 0:
        n_steps += 1
    half_step = n_steps // 2
    dt = 1.0 / float(n_steps)

    # Augmented RK4 forward integration: (x(t), log p_t(x(t))) from t = 0 to t = 1
    x = x0.copy()
    logp = log_p0.copy()
    x_mid = x0.copy()
    logp_mid = log_p0.copy()
    path_arc_lengths = np.zeros(n_samp, dtype=np.float64)

    for step in range(n_steps):
        t = step * dt
        v1, d1 = _ot_cfm_velocity_and_div(x, t, m0, m1, a_mat)
        v2, d2 = _ot_cfm_velocity_and_div(x + 0.5 * dt * v1, t + 0.5 * dt, m0, m1, a_mat)
        v3, d3 = _ot_cfm_velocity_and_div(x + 0.5 * dt * v2, t + 0.5 * dt, m0, m1, a_mat)
        v4, d4 = _ot_cfm_velocity_and_div(x + dt * v3, t + dt, m0, m1, a_mat)

        dx = (dt / 6.0) * (v1 + 2.0 * v2 + 2.0 * v3 + v4)
        dlogp = -(dt / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
        path_arc_lengths += np.linalg.norm(dx, axis=1)
        x = x + dx
        logp = logp + dlogp

        if step + 1 == half_step:
            x_mid = x.copy()
            logp_mid = logp.copy()

    # Exact terminal & midpoint analytical densities
    log_p1_exact = _multivariate_gaussian_log_pdf(x, m1, s1)
    p1_cnf = np.exp(logp)
    p1_exact = np.exp(log_p1_exact)

    eye = np.eye(d, dtype=np.float64)
    b_half = 0.5 * (eye + a_mat)
    mu_half = 0.5 * (m0 + m1)
    cov_half = b_half @ s0 @ b_half
    x_half_exact = 0.5 * (x0 + x1_exact)
    log_p_half_exact = _multivariate_gaussian_log_pdf(x_mid, mu_half, cov_half)

    # Augmented RK4 backward integration: t = 1 -> 0 verifying exact CNF invertibility
    x_back = x.copy()
    logp_back = logp.copy()
    for step in range(n_steps):
        t = 1.0 - step * dt
        v1, d1 = _ot_cfm_velocity_and_div(x_back, t, m0, m1, a_mat)
        v2, d2 = _ot_cfm_velocity_and_div(x_back - 0.5 * dt * v1, t - 0.5 * dt, m0, m1, a_mat)
        v3, d3 = _ot_cfm_velocity_and_div(x_back - 0.5 * dt * v2, t - 0.5 * dt, m0, m1, a_mat)
        v4, d4 = _ot_cfm_velocity_and_div(x_back - dt * v3, t - dt, m0, m1, a_mat)
        x_back = x_back - (dt / 6.0) * (v1 + 2.0 * v2 + 2.0 * v3 + v4)
        logp_back = logp_back + (dt / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)

    # Straightness: ratio of Euclidean chord length to integrated ODE arc length (== 1.0 for OT-CFM!)
    chord_lengths = np.linalg.norm(x - x0, axis=1)
    straightness_ratios = chord_lengths / np.maximum(path_arc_lengths, 1e-15)
    max_straightness_dev = float(np.max(np.abs(straightness_ratios - 1.0)))

    # Benamou-Brenier kinetic action check via Gauss-Legendre quadrature on exact OT-CFM velocity
    gl_x, gl_w = np.polynomial.legendre.leggauss(32)
    ts_gl = 0.5 * (gl_x + 1.0)
    ws_gl = 0.5 * gl_w
    bb_action_ot = 0.0
    mean_sq = float(np.dot(m1 - m0, m1 - m0))
    for tn, wn in zip(ts_gl, ws_gl):
        t = float(tn)
        b_t = (1.0 - t) * eye + t * a_mat
        cov_t = b_t @ s0 @ b_t
        j_v = np.linalg.solve(b_t, a_mat - eye).T
        # E[||v_t(x_t)||^2] = ||mu1 - mu0||^2 + Tr(J_v cov_t J_v^T)
        bb_action_ot += float(wn) * (mean_sq + float(np.trace(j_v @ cov_t @ j_v.T)))
    bb_action_ind = _independent_cfm_kinetic_action(m0, s0, m1, s1)

    # Empirical OT-CFM Conditional Flow Matching regression test at t = 0.35:
    # Fit affine velocity u(x) = W x + b to conditional targets (x1 - x0) on x_t = (1-t)x0 + t x1
    t_reg = 0.35
    x_reg = (1.0 - t_reg) * x0 + t_reg * x1_exact
    y_target = x1_exact - x0
    design = np.hstack([x_reg, np.ones((n_samp, 1), dtype=np.float64)])
    coeffs, _, _, _ = np.linalg.lstsq(design, y_target, rcond=None)
    u_pred = design @ coeffs
    v_exact_reg, _ = _ot_cfm_velocity_and_div(x_reg, t_reg, m0, m1, a_mat)
    cfm_regression_err = float(np.max(np.abs(u_pred - v_exact_reg)))
    cfm_conditional_mse = float(np.mean(np.sum((u_pred - y_target) ** 2, axis=1)))

    # Instantaneous Liouville / Continuity equation check: -log det(B_1) == log p1 - log p0
    _, logdet_a = np.linalg.slogdet(a_mat)
    logdet_parity_err = float(np.max(np.abs((logp - log_p0) + logdet_a)))

    pos_err = float(np.max(np.abs(x - x1_exact)))
    mid_pos_err = float(np.max(np.abs(x_mid - x_half_exact)))
    logp_terminal_err = float(np.max(np.abs(logp - log_p1_exact)))
    density_terminal_err = float(np.max(np.abs(p1_cnf - p1_exact)))
    logp_midpoint_err = float(np.max(np.abs(logp_mid - log_p_half_exact)))
    inv_pos_err = float(np.max(np.abs(x_back - x0)))
    inv_logp_err = float(np.max(np.abs(logp_back - log_p0)))

    return {
        "ok": True,
        "dimension": d,
        "num_samples": n_samp,
        "rk4_steps": int(n_steps),
        "brenier_matrix_A": a_mat.tolist(),
        "w2_squared": float(ot["w2_squared"]),
        "w2_distance": float(ot["w2_distance"]),
        "expected_monge_transport_sq": float(ot["expected_monge_transport_sq"]),
        "bures_wasserstein_identity_error": float(ot["w2_identity_error"]),
        "pushforward_covariance_fro_error": float(ot["pushforward_covariance_fro_error"]),
        "brenier_matrix_symmetry_error": float(ot["brenier_matrix_symmetry_error"]),
        "brenier_matrix_min_eigenvalue": float(ot["brenier_matrix_min_eigenvalue"]),
        "rk4_terminal_position_max_error": pos_err,
        "rk4_midpoint_position_max_error": mid_pos_err,
        "cnf_terminal_log_density_max_error": logp_terminal_err,
        "cnf_terminal_density_max_error": density_terminal_err,
        "cnf_midpoint_log_density_max_error": logp_midpoint_err,
        "cnf_logdet_jacobian_parity_error": logdet_parity_err,
        "ode_invertibility_position_max_error": inv_pos_err,
        "ode_invertibility_log_density_max_error": inv_logp_err,
        "path_straightness_max_deviation": max_straightness_dev,
        "benamou_brenier_action_ot_cfm": float(bb_action_ot),
        "benamou_brenier_action_independent_cfm": float(bb_action_ind),
        "benamou_brenier_ot_w2_parity_error": abs(float(bb_action_ot) - float(ot["w2_squared"])),
        "ot_cfm_strictly_lower_action_than_independent": bool(bb_action_ot < bb_action_ind - 1e-6),
        "ot_cfm_ols_velocity_recovery_error": cfm_regression_err,
        "ot_cfm_conditional_mse": cfm_conditional_mse,
        "all_ot_cfm_checks_passed": bool(
            ot["w2_identity_error"] < 1e-12
            and ot["pushforward_covariance_fro_error"] < 1e-12
            and pos_err < 1e-12
            and logp_terminal_err < 1e-10
            and logp_midpoint_err < 1e-10
            and inv_pos_err < 1e-12
            and inv_logp_err < 1e-10
            and max_straightness_dev < 1e-12
            and abs(float(bb_action_ot) - float(ot["w2_squared"])) < 1e-12
            and cfm_regression_err < 1e-11
        ),
    }


_OT_CFM_ALLOWED_KEYS: frozenset[str] = frozenset({
    "mu0",
    "cov0",
    "mu1",
    "cov1",
    "num_samples",
    "num_steps",
    "seed",
    "x0_points",
})


def ot_flow_matching_verify_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _validate_allowed_keys(params, _OT_CFM_ALLOWED_KEYS, "ot_flow_matching_verify")
    res = integrate_ot_cfm_rk4(
        mu0=params.get("mu0", (-1.5, 0.8)),
        cov0=params.get("cov0", ((1.4, 0.55), (0.55, 0.75))),
        mu1=params.get("mu1", (2.2, -1.3)),
        cov1=params.get("cov1", ((0.65, -0.40), (-0.40, 1.85))),
        num_samples=params.get("num_samples", 32),
        num_steps=params.get("num_steps", 160),
        seed=params.get("seed", DEFAULT_SEED),
        x0_points=params.get("x0_points", None),
    )
    res["action"] = "ot_flow_matching_verify"
    res["owner_sovereign"] = owner_sovereign_contract()
    return res


# ---------------------------------------------------------------------------
# Subsystem 5: 14-Invariant Certification Suite & Tamper-Evident Receipt
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Verify tamper-evident SHA-256 integrity, schema version, and invariants of a receipt."""
    try:
        if isinstance(receipt_or_path, (Path, str)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return {"valid": False, "reason": f"Receipt file not found: {p}"}
            raw_bytes = p.read_bytes()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            doc = copy.deepcopy(dict(receipt_or_path))
        else:
            return {"valid": False, "reason": "Unsupported receipt type."}
    except Exception as exc:
        return {"valid": False, "reason": f"Failed to parse receipt JSON: {exc}"}

    if not isinstance(doc, dict):
        return {"valid": False, "reason": "Receipt root must be a JSON object."}
    if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        return {"valid": False, "reason": f"Schema mismatch: {doc.get('schema_version')!r}"}

    payload = doc.get("payload")
    if not isinstance(payload, dict):
        return {"valid": False, "reason": "Missing receipt payload object."}

    stored_payload_hash = str(doc.get("payload_sha256", ""))
    stored_receipt_hash = str(doc.get("receipt_sha256", ""))
    if len(stored_payload_hash) != 64 or len(stored_receipt_hash) != 64:
        return {"valid": False, "reason": "Invalid SHA-256 hash format."}

    try:
        computed_payload_hash = _canonical_sha256(payload)
        envelope_for_hash = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        computed_receipt_hash = _canonical_sha256(envelope_for_hash)
    except Exception as exc:
        return {"valid": False, "reason": f"Non-finite or invalid receipt contents: {exc}"}

    payload_ok = hmac.compare_digest(stored_payload_hash, computed_payload_hash)
    receipt_ok = hmac.compare_digest(stored_receipt_hash, computed_receipt_hash)
    all_passed = bool(payload.get("all_invariants_passed") is True)
    owner_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign", {}))
    invariants_total = int(payload.get("invariants_total", 0))
    invariants_passed = int(payload.get("invariants_passed", 0))

    valid = bool(
        payload_ok
        and receipt_ok
        and all_passed
        and owner_ok
        and invariants_total >= 12
        and invariants_passed == invariants_total
    )
    return {
        "valid": valid,
        "schema_version": doc.get("schema_version"),
        "payload_sha256_match": payload_ok,
        "receipt_sha256_match": receipt_ok,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "owner_sovereign_valid": owner_ok,
        "payload_sha256": stored_payload_hash,
        "receipt_sha256": stored_receipt_hash,
    }


def certify_info_geom_ot_suite(
    *,
    out_path: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute all 14 quantitative mathematical invariants and seal tamper-evident SHA-256 receipt."""
    t0 = time.perf_counter()
    s_int = _assert_int_range(seed, 0, 2**31 - 1, "seed")
    checks: dict[str, bool] = {}

    # ------------------------------------------------------------------
    # Inv 01: Exact Fisher Information Matrices (Univariate, Full MVN & Simplex)
    # ------------------------------------------------------------------
    g_u, gi_u = fisher_matrix_univariate_gaussian(1.4, 0.7, parameterization="mean_std")
    g_n, gi_n = fisher_matrix_univariate_gaussian(1.4, 0.7, parameterization="natural")
    g_mv, gi_mv = fisher_matrix_multivariate_gaussian(
        [0.5, -1.2], [[1.6, 0.45], [0.45, 0.9]], diagonal=False
    )
    g_cat_p, gi_cat_p = fisher_matrix_categorical([0.45, 0.25, 0.20, 0.10], parameterization="simplex")
    g_cat_z, gi_cat_z = fisher_matrix_categorical([0.45, 0.25, 0.20, 0.10], parameterization="logits")

    fim_max_inv_err = max(
        float(np.max(np.abs(g_u @ gi_u - np.eye(2)))),
        float(np.max(np.abs(g_n @ gi_n - np.eye(2)))),
        float(np.max(np.abs(g_mv @ gi_mv - np.eye(5)))),
        float(np.max(np.abs(g_cat_p @ gi_cat_p - np.eye(3)))),
        float(np.max(np.abs(g_cat_z - gi_cat_p))),
        float(np.max(np.abs(gi_cat_z - g_cat_p))),
    )
    # Verify exact Slepian-Bangs FIM block symmetry & strict SPD
    fim_spd_ok = bool(
        float(np.min(np.linalg.eigvalsh(g_mv))) > 0.0
        and float(np.min(np.linalg.eigvalsh(g_cat_p))) > 0.0
        and float(np.min(np.linalg.eigvalsh(g_n))) > 0.0
    )
    checks["inv01_exact_fisher_information_matrices_gaussian_and_categorical"] = bool(
        fim_max_inv_err < 1e-12 and fim_spd_ok
    )

    # ------------------------------------------------------------------
    # Inv 02: Natural Gradient Exact Reparameterization Invariance (< 1e-8)
    # ------------------------------------------------------------------
    reparam = verify_reparameterization_invariance()
    checks["inv02_natural_gradient_reparameterization_invariance"] = bool(
        reparam["invariance_verified_lt_1e8"]
        and reparam["tangent_pushforward_error"] < 1e-12
        and reparam["first_order_step_normalized_error"] < 1e-8
        and reparam["rk4_trajectory_max_error"] < 1e-8
    )

    # ------------------------------------------------------------------
    # Inv 03: Natural Gradient >= 3x Faster Than Euclidean GD on Ill-Conditioned Gaussian
    # ------------------------------------------------------------------
    bench_2d = benchmark_natural_vs_euclidean_gd(
        mu_init=(1.5, -2.5),
        sigma_init=(0.12, 2.0),
        mu_target=(0.0, 1.0),
        sigma_target=(0.05, 5.0),
        lr_ngd=0.45,
        tol=1e-6,
        max_iters=2500,
    )
    cat_ngd = optimize_categorical_natural_gradient()
    checks["inv03_natural_gradient_speedup_gt_3x_ill_conditioned_gaussian"] = bool(
        bench_2d["beats_euclidean_ge_3x"]
        and bench_2d["speedup_ratio_x"] >= 3.0
        and cat_ngd["converged"]
        and cat_ngd["final_kl"] < 1e-10
    )

    # ------------------------------------------------------------------
    # Inv 04: Amari alpha-Divergence Duality & Special Cases (KL, Hellinger, chi^2)
    # ------------------------------------------------------------------
    p_a = np.array([0.10, 0.22, 0.28, 0.25, 0.15], dtype=np.float64)
    q_a = np.array([0.36, 0.24, 0.16, 0.14, 0.10], dtype=np.float64)
    duality_errs = [
        abs(amari_alpha_divergence(p_a, q_a, a) - amari_alpha_divergence(q_a, p_a, -a))
        for a in (-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0)
    ]
    kl_limit_err = max(
        abs(amari_alpha_divergence(p_a, q_a, -1.0 + 1e-9) - kl_divergence(p_a, q_a)),
        abs(amari_alpha_divergence(p_a, q_a, 1.0 - 1e-9) - kl_divergence(q_a, p_a)),
    )
    hell_err = abs(amari_alpha_divergence(p_a, q_a, 0.0) - float(2.0 * np.sum((np.sqrt(p_a) - np.sqrt(q_a)) ** 2)))
    chi2_err = abs(amari_alpha_divergence(p_a, q_a, -3.0) - float(0.5 * np.sum(((p_a - q_a) ** 2) / q_a)))
    checks["inv04_amari_alpha_divergence_duality_and_special_cases"] = bool(
        max(duality_errs) < 1e-13 and kl_limit_err < 1e-7 and hell_err < 1e-14 and chi2_err < 1e-13
    )

    # ------------------------------------------------------------------
    # Inv 05: Exact I-Projection (m-family) & M-Projection (e-family) Pythagorean Theorem
    # ------------------------------------------------------------------
    a_lin = np.array([[0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 0.0, 1.0, 0.0, 1.0]], dtype=np.float64)
    i_proj = i_projection_m_family(q_a, a_lin, a_lin @ p_a, p_in_m=p_a)
    f_exp = np.array([[0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 4.0, 9.0, 16.0]], dtype=np.float64)
    m_proj = m_projection_e_family(p_a, f_exp, base_measure=q_a)
    max_pyth_res = max(float(i_proj["pythagorean_residual"]), float(m_proj["pythagorean_residual"]))
    max_orth_res = max(
        abs(float(i_proj["fisher_orthogonality_inner_product"])),
        abs(float(m_proj["fisher_orthogonality_inner_product"])),
    )
    checks["inv05_amari_i_projection_and_m_projection_pythagorean_theorem"] = bool(
        max_pyth_res < 1e-12
        and max_orth_res < 1e-12
        and i_proj["constraint_residual_linf"] < 1e-12
        and m_proj["moment_matching_residual_linf"] < 1e-12
    )

    # ------------------------------------------------------------------
    # Inv 06: Exact Fisher-Rao Geodesic Distance & Riemannian Arc-Length Parity
    # ------------------------------------------------------------------
    geod = compute_geodesics_simplex(p_a, q_a, num_steps=21)
    r_tri = np.array([0.20, 0.15, 0.30, 0.20, 0.15], dtype=np.float64)
    d_pq = fisher_rao_distance_simplex(p_a, q_a)["fisher_rao_distance"]
    d_pr = fisher_rao_distance_simplex(p_a, r_tri)["fisher_rao_distance"]
    d_rq = fisher_rao_distance_simplex(r_tri, q_a)["fisher_rao_distance"]
    checks["inv06_fisher_rao_geodesic_distance_and_arc_length"] = bool(
        geod["formula_parity_error"] < 1e-14
        and geod["arc_length_parity_error"] < 1e-12
        and geod["fr_is_shortest_path"]
        and d_pq <= d_pr + d_rq + 1e-14
        and geod["riemannian_length_m_geodesic"] > d_pq
        and geod["riemannian_length_e_geodesic"] > d_pq
    )

    # ------------------------------------------------------------------
    # Inv 07: Log-Stabilized Sinkhorn Marginals (< 1e-10) & Primal-Dual Parity
    # ------------------------------------------------------------------
    grid_s = np.linspace(-4.0, 4.0, 41)
    c_s = _pairwise_squared_euclidean(grid_s, grid_s)
    a_s = _discretized_gaussian_1d(grid_s, -1.5, 0.55)
    b_s = _discretized_gaussian_1d(grid_s, 1.5, 0.75)
    sk_ot = sinkhorn_ot_log_domain(a_s, b_s, c_s, epsilon=0.05, tol=1e-12, max_iters=4000)
    # Small-epsilon stress test (naive scaling exp(-C/eps) overflows/underflows at eps=0.01 on C up to 64!)
    sk_small_eps = sinkhorn_ot_log_domain(a_s, b_s, c_s, epsilon=0.01, tol=1e-11, max_iters=4000)
    checks["inv07_log_stabilized_sinkhorn_marginals_and_primal_dual_gap"] = bool(
        sk_ot["max_marginal_error"] < 1e-10
        and sk_ot["primal_dual_gap"] < 1e-10
        and sk_small_eps["max_marginal_error"] < 1e-10
        and math.isfinite(sk_small_eps["entropic_ot_cost"])
    )

    # ------------------------------------------------------------------
    # Inv 08: Sinkhorn Divergence S_eps >= 0, Symmetry & S_eps(a, a) == 0 (< 1e-13)
    # ------------------------------------------------------------------
    s_ab = sinkhorn_divergence_log_domain(a_s, b_s, c_s, epsilon=0.05, tol=1e-12)
    s_ba = sinkhorn_divergence_log_domain(b_s, a_s, c_s, epsilon=0.05, tol=1e-12)
    s_aa = sinkhorn_divergence_log_domain(a_s, a_s, c_s, epsilon=0.05, tol=1e-12)
    s_sym_err = abs(float(s_ab["sinkhorn_divergence"]) - float(s_ba["sinkhorn_divergence"]))
    s_self_abs = abs(float(s_aa["sinkhorn_divergence"]))
    checks["inv08_sinkhorn_divergence_nonnegativity_symmetry_and_zero_self"] = bool(
        s_ab["sinkhorn_divergence"] > 0.0
        and s_self_abs < 1e-13
        and s_sym_err < 1e-11
        and s_ab["primal_dual_parity_error"] < 1e-10
    )

    # ------------------------------------------------------------------
    # Inv 09: Wasserstein-2 Barycenter Sharp Midpoint Translation vs Euclidean Mixture
    # ------------------------------------------------------------------
    bary_uni = analyze_barycenter_vs_euclidean_mixture(
        scenario="shifted_unimodal", grid_points=81, epsilon=0.05, weights=(0.5, 0.5), debiased=True
    )
    bary_bi = analyze_barycenter_vs_euclidean_mixture(
        scenario="shifted_bimodal", grid_points=81, epsilon=0.05, weights=(0.5, 0.5), debiased=True
    )
    checks["inv09_wasserstein2_barycenter_sharp_midpoint_vs_euclidean_mixture"] = bool(
        bary_uni["barycenter_peak_count"] == 1
        and bary_uni["euclidean_peak_count"] == 2
        and bary_uni["barycenter_mean_error"] < 1e-3
        and bary_uni["barycenter_variance_error"] < 0.03
        and bary_uni["midpoint_density_ratio_w2_over_euc"] > 100.0
        and bary_uni["variance_compression_ratio_euc_over_w2"] > 10.0
        and bary_bi["barycenter_peak_count"] == 2
        and bary_bi["euclidean_peak_count"] == 4
        and bary_bi["barycenter_mean_error"] < 1e-3
    )

    # ------------------------------------------------------------------
    # Inv 10: Bures-Wasserstein W_2^2 & Exact Monge/Brenier Affine Pushforward (< 1e-12)
    # ------------------------------------------------------------------
    ot_2d = bures_wasserstein_gaussian_ot(
        (-1.5, 0.8),
        ((1.4, 0.55), (0.55, 0.75)),
        (2.2, -1.3),
        ((0.65, -0.40), (-0.40, 1.85)),
    )
    ot_3d = bures_wasserstein_gaussian_ot(
        (0.2, -0.5, 1.0),
        ((1.5, 0.4, -0.2), (0.4, 1.1, 0.3), (-0.2, 0.3, 0.9)),
        (-1.0, 1.2, -0.4),
        ((0.8, -0.3, 0.25), (-0.3, 1.7, -0.35), (0.25, -0.35, 1.3)),
    )
    max_bw_err = max(float(ot_2d["w2_identity_error"]), float(ot_3d["w2_identity_error"]))
    max_pf_err = max(
        float(ot_2d["pushforward_covariance_fro_error"]),
        float(ot_3d["pushforward_covariance_fro_error"]),
    )
    checks["inv10_bures_wasserstein_w2_exact_monge_map_pushforward"] = bool(
        max_bw_err < 1e-12
        and max_pf_err < 1e-12
        and ot_2d["brenier_matrix_min_eigenvalue"] > 0.0
        and ot_3d["brenier_matrix_min_eigenvalue"] > 0.0
    )

    # ------------------------------------------------------------------
    # Inv 11: OT-CFM RK4 Pushforward & Instantaneous Change-of-Variables Density (< 1e-10)
    # ------------------------------------------------------------------
    cfm = integrate_ot_cfm_rk4(
        mu0=(-1.5, 0.8),
        cov0=((1.4, 0.55), (0.55, 0.75)),
        mu1=(2.2, -1.3),
        cov1=((0.65, -0.40), (-0.40, 1.85)),
        num_samples=32,
        num_steps=160,
        seed=s_int,
    )
    checks["inv11_ot_cfm_rk4_ode_pushforward_and_cnf_density_conservation"] = bool(
        cfm["all_ot_cfm_checks_passed"]
        and cfm["cnf_terminal_log_density_max_error"] < 1e-10
        and cfm["cnf_midpoint_log_density_max_error"] < 1e-10
        and cfm["ot_cfm_strictly_lower_action_than_independent"]
    )

    # ------------------------------------------------------------------
    # Inv 12: OpenAI Tool Schema & All 5 Actions Wired & Executable
    # ------------------------------------------------------------------
    schema = get_openai_tool_schema()
    schema_actions = schema["function"]["parameters"]["properties"]["action"]["enum"]
    r_ng = dispatch_info_geom_natgrad_ot(
        {"action": "natural_gradient_optimize", "params": {"mode": "fisher_inspect", "model": "categorical"}}
    )
    r_am = dispatch_info_geom_natgrad_ot(
        {"action": "amari_duality_pythagorean", "params": {"mode": "alpha_divergence", "alpha": 0.5}}
    )
    r_sk = dispatch_info_geom_natgrad_ot(
        {"action": "sinkhorn_ot_and_barycenter", "params": {"mode": "sinkhorn_divergence", "epsilon": 0.1}}
    )
    r_ot = dispatch_info_geom_natgrad_ot(
        {"action": "ot_flow_matching_verify", "params": {"num_samples": 12, "num_steps": 64}}
    )
    checks["inv12_openai_tool_schema_and_all_5_actions_dispatch"] = bool(
        tuple(schema_actions) == VALID_ACTIONS
        and schema["type"] == "function"
        and r_ng.get("ok") is True
        and r_am.get("ok") is True
        and r_sk.get("ok") is True
        and r_ot.get("ok") is True
    )

    # ------------------------------------------------------------------
    # Inv 13: Fail-Closed Security & Strict Finite JSON Enforcement
    # ------------------------------------------------------------------
    bad_none_params = dispatch_info_geom_natgrad_ot({"action": "natural_gradient_optimize", "params": None})
    bad_none_kw = dispatch_info_geom_natgrad_ot({"action": "natural_gradient_optimize"}, params=None)
    bad_unknown = dispatch_info_geom_natgrad_ot({"action": "evil_unknown_action", "params": {}})
    bad_nan = dispatch_info_geom_natgrad_ot(
        {"action": "sinkhorn_ot_and_barycenter", "params": {"epsilon": float("nan")}}
    )
    bad_bool = dispatch_info_geom_natgrad_ot(
        {"action": "ot_flow_matching_verify", "params": {"num_steps": True}}
    )
    bad_extra = dispatch_info_geom_natgrad_ot(
        {"action": "certify_info_geom_ot_suite", "params": {"n": 1_000_000}}
    )
    checks["inv13_fail_closed_security_and_strict_finite_json"] = bool(
        bad_none_params.get("ok") is False
        and bad_none_kw.get("ok") is False
        and bad_unknown.get("ok") is False
        and bad_nan.get("ok") is False
        and bad_bool.get("ok") is False
        and bad_extra.get("ok") is False
    )

    # ------------------------------------------------------------------
    # Inv 14: Owner-Sovereign Zero Weight Mutation & Contract Compliance
    # ------------------------------------------------------------------
    contract = owner_sovereign_contract()
    checks["inv14_owner_sovereign_zero_weight_mutation_and_receipt_integrity"] = bool(
        validate_owner_sovereign_contract(contract)
        and contract["base_weight_mutation"] == 0.0
        and contract["hard_override_triggered"] is False
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "fim_max_inversion_error": fim_max_inv_err,
        "natgrad_tangent_pushforward_error": float(reparam["tangent_pushforward_error"]),
        "natgrad_first_order_step_error": float(reparam["first_order_step_normalized_error"]),
        "natgrad_rk4_trajectory_invariance_error": float(reparam["rk4_trajectory_max_error"]),
        "euclidean_trajectory_drift_error": float(reparam["euclidean_trajectory_max_error"]),
        "natgrad_ill_conditioned_iters": int(bench_2d["natural_gradient"]["iterations"]),
        "euclidean_ill_conditioned_iters": int(bench_2d["euclidean_gradient"]["iterations"]),
        "natgrad_speedup_vs_euclidean_x": float(bench_2d["speedup_ratio_x"]),
        "amari_max_alpha_duality_error": float(max(duality_errs)),
        "amari_i_projection_pythagorean_residual": float(i_proj["pythagorean_residual"]),
        "amari_m_projection_pythagorean_residual": float(m_proj["pythagorean_residual"]),
        "amari_max_fisher_orthogonality_residual": float(max_orth_res),
        "fisher_rao_distance": float(geod["fisher_rao_distance"]),
        "fisher_rao_arc_length_error": float(geod["arc_length_parity_error"]),
        "sinkhorn_max_marginal_error": float(sk_ot["max_marginal_error"]),
        "sinkhorn_small_eps_001_marginal_error": float(sk_small_eps["max_marginal_error"]),
        "sinkhorn_primal_dual_gap": float(sk_ot["primal_dual_gap"]),
        "sinkhorn_divergence_ab": float(s_ab["sinkhorn_divergence"]),
        "sinkhorn_self_divergence_aa": float(s_self_abs),
        "sinkhorn_symmetry_error": float(s_sym_err),
        "w2_barycenter_unimodal_peaks": int(bary_uni["barycenter_peak_count"]),
        "euclidean_mixture_unimodal_peaks": int(bary_uni["euclidean_peak_count"]),
        "w2_barycenter_unimodal_mean_error": float(bary_uni["barycenter_mean_error"]),
        "w2_barycenter_unimodal_variance": float(bary_uni["barycenter_variance"]),
        "euclidean_mixture_unimodal_variance": float(bary_uni["euclidean_mixture_variance"]),
        "w2_barycenter_midpoint_ratio_over_euclidean": float(bary_uni["midpoint_density_ratio_w2_over_euc"]),
        "w2_barycenter_bimodal_peaks": int(bary_bi["barycenter_peak_count"]),
        "euclidean_mixture_bimodal_peaks": int(bary_bi["euclidean_peak_count"]),
        "bures_wasserstein_2d_w2_squared": float(ot_2d["w2_squared"]),
        "bures_wasserstein_max_identity_error": float(max_bw_err),
        "bures_wasserstein_max_cov_pushforward_error": float(max_pf_err),
        "ot_cfm_rk4_position_max_error": float(cfm["rk4_terminal_position_max_error"]),
        "ot_cfm_cnf_terminal_logp_max_error": float(cfm["cnf_terminal_log_density_max_error"]),
        "ot_cfm_cnf_midpoint_logp_max_error": float(cfm["cnf_midpoint_log_density_max_error"]),
        "ot_cfm_invertibility_logp_max_error": float(cfm["ode_invertibility_log_density_max_error"]),
        "ot_cfm_benamou_brenier_action": float(cfm["benamou_brenier_action_ot_cfm"]),
        "independent_cfm_benamou_brenier_action": float(cfm["benamou_brenier_action_independent_cfm"]),
        "ot_cfm_ols_velocity_recovery_error": float(cfm["ot_cfm_ols_velocity_recovery_error"]),
        "base_weight_mutation": 0.0,
    }

    payload = {
        "ok": True,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "checks": checks,
        "summary": summary,
        "elapsed_ms": elapsed_ms,
        "seed": s_int,
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
    }

    payload_sha256 = _canonical_sha256(payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": payload_sha256,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)

    if out_path is not None:
        out_p = _validate_safe_out_path(str(out_path))
        assert out_p is not None
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

INFO_GEOM_NATGRAD_OT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "info_geom_natgrad_ot_flow_engine",
        "description": (
            "Tool #112 / Super-Engine #66: Information Geometry, Exact Fisher-Rao "
            "Natural Gradient Descent (Gaussian & Categorical Simplex, exact "
            "reparameterization invariance & ill-conditioned speedup), Amari "
            "alpha-Divergences / Dualistically Flat (e, m)-Geodesics / Exact I- & "
            "M-Projection Pythagorean Theorem, Log-Stabilized Sinkhorn Optimal "
            "Transport & Debiased Wasserstein-2 Barycenters, and Optimal-Transport "
            "Conditional Flow Matching (OT-CFM) with Exact Bures-Wasserstein W2 & "
            "RK4 CNF Density Conservation."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": (
                        "Operation to execute: natural_gradient_optimize, "
                        "amari_duality_pythagorean, sinkhorn_ot_and_barycenter, "
                        "ot_flow_matching_verify, or certify_info_geom_ot_suite."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters.",
                    "additionalProperties": True,
                },
            },
        },
    },
}

OPENAI_TOOL_SCHEMA: dict[str, Any] = INFO_GEOM_NATGRAD_OT_TOOL_SCHEMA
TOOL_SCHEMA: dict[str, Any] = INFO_GEOM_NATGRAD_OT_TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(OPENAI_TOOL_SCHEMA)


_DEFAULT_CERT_CACHE: dict[str, Any] | None = None


def _set_default_cert_cache(cert: dict[str, Any]) -> None:
    global _DEFAULT_CERT_CACHE
    _DEFAULT_CERT_CACHE = cert


def dispatch_info_geom_natgrad_ot(
    arguments: Mapping[str, Any] | str,
    params: Any = _UNSET,
) -> dict[str, Any]:
    """Fail-closed OpenAI tool dispatcher for Tool #112 / Super-Engine #66."""
    action_name = ""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise InfoGeomOTError("JSON arguments exceed MAX_JSON_ARG_BYTES.")
            parsed_args = json.loads(arguments)
        elif isinstance(arguments, Mapping):
            parsed_args = dict(arguments)
        else:
            raise InfoGeomOTError("arguments must be a JSON string or mapping.")

        if not isinstance(parsed_args, dict):
            raise InfoGeomOTError("arguments root must be a JSON object.")

        if "action" not in parsed_args:
            raise InfoGeomOTError("Missing required 'action' field.")
        raw_action = parsed_args["action"]
        if not isinstance(raw_action, str):
            raise InfoGeomOTError(f"action must be a string, got {type(raw_action).__name__}.")
        action_name = raw_action.strip()
        if action_name not in VALID_ACTIONS:
            raise InfoGeomOTError(f"Unknown action {action_name!r}. Valid: {list(VALID_ACTIONS)}")

        # Fail closed on explicit params=None in either keyword argument or JSON body
        if params is not _UNSET:
            if params is None:
                raise InfoGeomOTError("params must be a JSON object or JSON string, not null.")
            raw_params = params
        elif "params" in parsed_args:
            raw_params = parsed_args["params"]
            if raw_params is None:
                raise InfoGeomOTError("params must be a JSON object or JSON string, not null.")
        else:
            raw_params = {k: v for k, v in parsed_args.items() if k != "action"}

        if isinstance(raw_params, str):
            if len(raw_params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise InfoGeomOTError("JSON params exceed MAX_JSON_ARG_BYTES.")
            p_dict = json.loads(raw_params) if raw_params.strip() else {}
        elif isinstance(raw_params, Mapping):
            p_dict = dict(raw_params)
        else:
            raise InfoGeomOTError("params must be a JSON object or JSON string.")

        if not isinstance(p_dict, dict):
            raise InfoGeomOTError("params must decode to a JSON object.")

        _validate_input_structure(parsed_args)
        _validate_input_structure(p_dict)

        if action_name == "natural_gradient_optimize":
            res = natural_gradient_optimize_action(p_dict)
        elif action_name == "amari_duality_pythagorean":
            res = amari_duality_pythagorean_action(p_dict)
        elif action_name == "sinkhorn_ot_and_barycenter":
            res = sinkhorn_ot_and_barycenter_action(p_dict)
        elif action_name == "ot_flow_matching_verify":
            res = ot_flow_matching_verify_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_info_geom_ot_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            raw_seed = p_dict.get("seed", DEFAULT_SEED)
            seed_arg = _assert_int_range(raw_seed, 0, 2**31 - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_info_geom_ot_suite(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _set_default_cert_cache(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_info_geom_ot_suite",
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (InfoGeomOTError, ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")


def run_tool(
    arguments: Mapping[str, Any] | str,
    params: Any = _UNSET,
) -> dict[str, Any]:
    return dispatch_info_geom_natgrad_ot(arguments, params=params)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Any = _UNSET,
) -> dict[str, Any]:
    return dispatch_info_geom_natgrad_ot(arguments, params=params)


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Wave-40A — Tool #112 / Super-Engine #66: Information Geometry, Exact "
            "Fisher-Rao Natural Gradient, Log-Stabilized Sinkhorn OT / W2 Barycenters "
            "& OT Conditional Flow Matching (OT-CFM) Engine"
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help="Run full 14-invariant certification and seal audits/info_geom_natgrad_ot_flow_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help="Output path for certification receipt JSON.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI function-calling TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action via run_tool.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = args.verify_receipt if args.verify_receipt is not None else args.out
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict["valid"] else 1

    if args.certify or args.command == "certify":
        out_p = Path(args.out)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_info_geom_ot_suite(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "engine_id": cert["engine_id"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "elapsed_ms": cert["payload"]["elapsed_ms"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command"), indent=2))
            return 1
        res = run_tool({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_info_geom_ot_suite(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    parser.print_help()
    return 0


__all__ = [
    "MODULE_NAME",
    "MODULE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "InfoGeomOTError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "fisher_matrix_univariate_gaussian",
    "fisher_matrix_multivariate_gaussian",
    "fisher_matrix_categorical",
    "verify_reparameterization_invariance",
    "benchmark_natural_vs_euclidean_gd",
    "optimize_categorical_natural_gradient",
    "natural_gradient_optimize_action",
    "kl_divergence",
    "amari_alpha_divergence",
    "fisher_rao_distance_simplex",
    "compute_geodesics_simplex",
    "i_projection_m_family",
    "m_projection_e_family",
    "amari_duality_pythagorean_action",
    "sinkhorn_ot_log_domain",
    "sinkhorn_self_ot_log_domain",
    "sinkhorn_divergence_log_domain",
    "wasserstein2_barycenter_log_domain",
    "analyze_barycenter_vs_euclidean_mixture",
    "sinkhorn_ot_and_barycenter_action",
    "bures_wasserstein_gaussian_ot",
    "integrate_ot_cfm_rk4",
    "ot_flow_matching_verify_action",
    "verify_certification_receipt",
    "certify_info_geom_ot_suite",
    "INFO_GEOM_NATGRAD_OT_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_info_geom_natgrad_ot",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
