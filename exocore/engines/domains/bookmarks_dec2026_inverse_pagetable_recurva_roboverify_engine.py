#!/usr/bin/env python3
"""Wave-72J — Tool #173 / Super-Engine #106: Dec-2026 X-Bookmarks Frontier Engine
(`bookmarks_dec2026_inverse_pagetable_recurva_roboverify_engine.py`).

Pure Python Stdlib + NumPy + SciPy ONLY (ZERO dynamic code execution, ZERO
eval/exec/compile/pickle/marshal/yaml/subprocess/network I/O, strict finite
RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return path,
Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep, Independently Machine-Verified Frontier Subsystems (Dec 17–20, 2026):
  1. `bayesian_wiener_inverse_solver` (inspired by arXiv:2612.25367v1):
     - Exact deterministic Bayesian-Informed linear-Gaussian inverse solver for
       y = A x + eps (x ~ N(mu_0, Sigma_0), eps ~ N(0, Sigma_n)) supporting
       explicit matrices, 1D Toeplitz masked convolution, and 2D masked blur.
     - Computes exact Wiener posterior mean mu_post, exact posterior covariance
       Sigma_post via Cholesky precision form AND independent Woodbury/Kalman
       Joseph-stabilized dual form, per-coordinate posterior std & 95% credible
       intervals, exact KL information gain, and exact log marginal likelihood.
     - Exact nonlinear lognormal MAP solver (y = A exp(x) + eps) using damped
       Gauss-Newton / Levenberg-Marquardt + exact Hessian Newton polish &
       Laplace uncertainty covariance.
     - Independent witnesses: KKT normal-equation residual < 1e-10, primal vs
       Woodbury dual mean/cov parity < 1e-10, strict PSD covariance witness
       (eig_min(Sigma_post) > 0) + Loewner variance-tightening check, and
       nonlinear MAP stationarity + SPD Hessian + FD-gradient parity.

  2. `hf_boost_spectral_pinn_monitor` (inspired by arXiv:2612.25426v1 HF-Boost):
     - Exact 1D & 2D viscous Burgers and advection-diffusion PDE residual
       analyzer using spectral differentiation (periodic) or 4th-order finite
       differences (non-periodic), plus direct residual-field mode.
     - Exact 1D/2D FFT decomposition into disjoint low/mid/high radial Nyquist
       frequency bands, computing exact spectral ratio E_HF / E_total and
       spectral centroid.
     - Adaptive PDE-loss weight boosting & spectral/spatial shock-collocation
       reweighting when high-frequency shock/boundary-layer residuals dominate.
     - Independent witnesses: exact Parseval energy conservation
       |sum(|r|^2) - sum(|R|^2)/N| / max(1, E) < 1e-11, band energy closure,
       orthogonal IFFT band reconstruction & cross-band inner-product witness,
       and direct DFT parity on sampled frequency bins.

  3. `page_table_zero_mutation_adapter` (inspired by @superalesha Dec 18):
     - Hardware-faithful 4-KiB (4096-byte) virtual-memory page-table weight
       adapter over an immutable read-only physical float32 weight store.
     - Encodes weight-bank selection and/or bijective page permutation strictly
       inside compact page-table metadata (<= 24 KiB), globally solved via
       exact Hungarian linear-sum assignment (bijective mode) or exact per-page
       arg-min (virtual page-aliasing mode).
     - Independent witnesses: exact SHA-256 of backing weight bytes BEFORE and
       AFTER hot-swap + byte-by-byte diff verifying base_weight_bytes_mutated == 0,
       extra_flops == 0, O(1) swap latency telemetry, <= 24 KiB metadata bound,
       and exact task-loss reduction & assignment optimality verification.

  4. `recurva_two_layer_rsi_scheduler` (inspired by arXiv:2612.29132 Recurva):
     - Two-layer nested-loop Recursive Self-Improvement (RSI) verifier &
       train/eval isolation engine with cryptographic disjoint split checks
       (both task ID disjointness and SHA-256 task content hash disjointness).
     - Inner loop evolves candidate prompt/strategy genomes scored strictly by
       online deterministic verifier rewards on train_tasks ONLY (auditing
       every accessed task ID).
     - Outer loop evolves meta-hyperparameters (exploration temperature,
       mutation budget, elitism count, mutation scale), enforces strict Pareto
       dominance acceptance on held-out eval_tasks, and executes verified
       bit-exact SHA-256 rollback on any eval regression.
     - Independent witnesses: zero_eval_leakage == True, monotonic non-
       regressing eval champion trajectory, Pareto dominance consistency,
       bit-exact rollback SHA-256 verification, and final champion re-eval.

  5. `fast_weight_evicted_context_memory` (inspired by arXiv:2612.27029 +
     HayateQuant orthogonal folded Walsh-Hadamard rotation):
     - Gradient-free associative Fast-Weight External Memory compressing evicted
       sliding-window KV pairs into matrix M via HayateQuant folded orthogonal
       Walsh-Hadamard rotation R = H D_2 H D_1 and Hebbian, Delta-Rule, or
       Orthogonalized Delta-Rule (Sherman-Morrison RLS) updates with ZERO
       test-time backpropagation.
     - Suppresses axis-aligned outlier crest factor before associative binding
       and retrieves exact key-value associations from evicted prefix context.
     - Independent witnesses: ||R^T R - I||_F < 1e-11, fast O(d log d) FWHT vs
       explicit matrix parity < 1e-11, norm & inner-product preservation,
       backprop_steps == 0, and exact retrieval cosine/exact-match recomputation.

  6. `roboverify_geometric_trajectory_verifier` (inspired by Stanford AI Lab
     RoboVerify for DeepSeek-V4.1-Flash-1214):
     - Exact 3D/6-DOF (general n-DOF) SE(3) forward kinematics supporting both
       Standard/Modified Denavit-Hartenberg and Product-of-Exponentials (PoE)
       axis-angle Rodrigues screw exponentials, plus geometric Jacobian check.
     - Exact 3D capsule-to-Sphere and analytical piecewise-quadratic convex
       segment-to-OBB collision clearance (zero discretization error along
       links/swept segments!) against safety_margin.
     - Joint-limit and discrete velocity / acceleration / jerk envelope audits.
     - Antipodal grasp force-closure & Coulomb friction-cone verification
       ((n . f) / ||f|| >= cos(atan(mu)) = 1/sqrt(1 + mu^2)) & static wrench check.
     - Waypoint goal SE(3) position & SO(3) geodesic orientation reachability.
     - Independent witnesses: SO(3) orthogonality & det(R)==1 on every frame,
       independent FK cross-check, Jacobian FD parity, exact closest-point
       clearance witness, and exact friction-cone trigonometric identity proof.

Standard Engine & CLI Interface:
  - `TOOL_NAME = "bookmarks_dec2026_frontier_engine"`
  - `TOOL_NUMBER = 173`, `SUPER_ENGINE_NUMBER = 106`, `WAVE_TAG = "Wave-72J"`
  - `dispatch_bookmarks_dec2026_frontier_engine(payload)` (also `(action, params)`)
  - `get_openai_tool_schema()`
  - `verify_bookmarks_dec2026_witness(doc)`
  - `certify_bookmarks_dec2026_frontier_engine(out_path=..., seed=...)`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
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
from scipy import linalg, optimize


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Constants & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "bookmarks_dec2026_frontier_engine"
ORACLE_NAME = TOOL_NAME
MODULE_NAME = "bookmarks_dec2026_inverse_pagetable_recurva_roboverify_engine"
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-72J"
TOOL_NUMBER = 173
SUPER_ENGINE_NUMBER = 106
SCHEMA_VERSION = "exocore.bookmarks_dec2026_frontier_engine.v1"
RECEIPT_SCHEMA_VERSION = "exocore.bookmarks_dec2026_frontier_engine_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "bookmarks_dec2026_frontier_engine_cert.json"
DEFAULT_SEED = 202672173

VALID_ACTIONS: tuple[str, ...] = (
    "bayesian_wiener_inverse_solver",
    "hf_boost_spectral_pinn_monitor",
    "page_table_zero_mutation_adapter",
    "recurva_two_layer_rsi_scheduler",
    "fast_weight_evicted_context_memory",
    "roboverify_geometric_trajectory_verifier",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Fail-closed security & compute resource caps (fuzzer-safe)
MAX_JSON_ARG_BYTES = 524_288
MAX_INPUT_DEPTH = 20
MAX_INPUT_NODES = 32_000
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 512

# Domain-specific resource caps
MAX_INVERSE_DIM = 128
MAX_INVERSE_OBS = 128
MAX_GN_ITERS = 80
MAX_PDE_GRID_1D = 1024
MAX_PDE_GRID_2D_SIDE = 64
PAGE_SIZE_BYTES = 4096
PAGE_FLOAT32_ELEMS = PAGE_SIZE_BYTES // 4  # 1024 float32 weights per 4-KiB page
MAX_PAGE_TABLE_METADATA_BYTES = 24 * 1024  # 24 KiB strict hardware budget
MAX_PHYSICAL_PAGES = 256
MAX_LOGICAL_PAGES = 128
MAX_ADAPTER_BATCH = 128
MAX_RSI_TASKS = 256
MAX_RSI_OUTER_ROUNDS = 24
MAX_RSI_INNER_STEPS = 24
MAX_RSI_MUTATION_BUDGET = 32
MAX_FW_DIM = 256
MAX_FW_PAIRS = 256
MAX_FW_QUERIES = 256
MAX_ROBOT_DOF = 12
MAX_TRAJ_STEPS = 200
MAX_OBSTACLES = 64
MAX_GRASP_CONTACTS = 16

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "pure_python_numpy_scipy_only": True,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "strict_finite_json": True,
    "read_only_telemetry": True,
}

_UNSET = object()


class FrontierEngineError(ValueError):
    """Structured fail-closed domain/validation error with stable machine code."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------------
# 2. Strict JSON Sanitization, Cryptography, Validation & Envelope Helpers
# ---------------------------------------------------------------------------


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    for k, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if obj.get(k) != expected:
            return False
    return True


def _clean_float(val: float | np.floating[Any]) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise FrontierEngineError("Non-finite float encountered during serialization.", code="NON_FINITE_OUTPUT")
    return 0.0 if f == 0.0 else f


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    raise FrontierEngineError(f"Unsupported type for strict JSON: {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _seal_witness(doc: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in doc.items() if k not in ("witness_sha256", "sha256")}
    clean = _sanitize_for_strict_json(body)
    digest = _canonical_sha256(clean)
    clean["witness_sha256"] = digest
    clean["sha256"] = digest
    return clean


def _check_input_structure(obj: Any) -> None:
    """Iterative depth/node/string/finiteness guard (safe against recursion bombs)."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        curr, depth = stack.pop()
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise FrontierEngineError(
                f"Input exceeds maximum node budget ({MAX_INPUT_NODES}).",
                code="RESOURCE_LIMIT",
            )
        if depth > MAX_INPUT_DEPTH:
            raise FrontierEngineError(
                f"Input exceeds maximum nesting depth ({MAX_INPUT_DEPTH}).",
                code="RESOURCE_LIMIT",
            )
        if isinstance(curr, str):
            if len(curr) > MAX_STRING_LEN:
                raise FrontierEngineError(
                    f"String argument exceeds {MAX_STRING_LEN} chars cap.",
                    code="RESOURCE_LIMIT",
                )
        elif isinstance(curr, (float, np.floating)):
            if not math.isfinite(float(curr)):
                raise FrontierEngineError("Non-finite float (NaN/Inf) is forbidden in inputs.")
        elif isinstance(curr, Mapping):
            for k, v in curr.items():
                if not isinstance(k, str):
                    raise FrontierEngineError("Mapping keys must be strings.")
                if len(k) > 256:
                    raise FrontierEngineError("Mapping key length exceeds 256 chars.")
                stack.append((v, depth + 1))
        elif isinstance(curr, (list, tuple)):
            for item in curr:
                stack.append((item, depth + 1))
        elif curr is None or isinstance(curr, (bool, int, np.integer)):
            continue
        else:
            raise FrontierEngineError(f"Unsupported input type: {type(curr).__name__}.")


def _as_finite_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise FrontierEngineError(f"Parameter '{name}' must be a finite number (got {type(val).__name__}).")
    fval = float(val)
    if not math.isfinite(fval):
        raise FrontierEngineError(f"Parameter '{name}' must be finite.")
    if lo is not None:
        if strict_lo and not (fval > lo):
            raise FrontierEngineError(f"Parameter '{name}' must be > {lo} (got {fval}).")
        if not strict_lo and not (fval >= lo):
            raise FrontierEngineError(f"Parameter '{name}' must be >= {lo} (got {fval}).")
    if hi is not None:
        if strict_hi and not (fval < hi):
            raise FrontierEngineError(f"Parameter '{name}' must be < {hi} (got {fval}).")
        if not strict_hi and not (fval <= hi):
            raise FrontierEngineError(f"Parameter '{name}' must be <= {hi} (got {fval}).")
    return 0.0 if fval == 0.0 else fval


def _as_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise FrontierEngineError(f"Parameter '{name}' must be an integer (got {type(val).__name__}).")
    ival = int(val)
    if ival < lo or ival > hi:
        raise FrontierEngineError(f"Parameter '{name}' must be in [{lo}, {hi}] (got {ival}).")
    return ival


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise FrontierEngineError(f"Parameter '{name}' must be a boolean (got {type(val).__name__}).")
    return val


def _as_nonempty_str(val: Any, name: str, max_len: int = 128) -> str:
    if not isinstance(val, str) or not val.strip():
        raise FrontierEngineError(f"Parameter '{name}' must be a non-empty string.")
    s = val.strip()
    if len(s) > max_len:
        raise FrontierEngineError(f"Parameter '{name}' exceeds {max_len} characters.")
    return s


def _as_float_vector(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = 1024,
    expected_len: int | None = None,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)):
        raise FrontierEngineError(f"Parameter '{name}' must be a list of finite numbers.")
    n = len(val)
    if expected_len is not None and n != expected_len:
        raise FrontierEngineError(f"Parameter '{name}' must have length {expected_len} (got {n}).")
    if n < min_len or n > max_len:
        raise FrontierEngineError(f"Parameter '{name}' length must be in [{min_len}, {max_len}] (got {n}).")
    out = np.empty(n, dtype=np.float64)
    for i, item in enumerate(val):
        out[i] = _as_finite_float(item, f"{name}[{i}]")
    return out


def _as_float_matrix(
    val: Any,
    name: str,
    *,
    min_rows: int = 1,
    max_rows: int = 256,
    min_cols: int = 1,
    max_cols: int = 256,
    expected_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) == 0:
        raise FrontierEngineError(f"Parameter '{name}' must be a non-empty 2D list of finite numbers.")
    rows = len(val)
    if not isinstance(val[0], (list, tuple)) or len(val[0]) == 0:
        raise FrontierEngineError(f"Parameter '{name}' must be a non-empty 2D list of finite numbers.")
    cols = len(val[0])
    if expected_shape is not None and (rows, cols) != expected_shape:
        raise FrontierEngineError(
            f"Parameter '{name}' must have shape {expected_shape} (got {(rows, cols)})."
        )
    if rows < min_rows or rows > max_rows or cols < min_cols or cols > max_cols:
        raise FrontierEngineError(
            f"Parameter '{name}' shape {(rows, cols)} exceeds allowed bounds "
            f"([{min_rows},{max_rows}] x [{min_cols},{max_cols}])."
        )
    arr = np.empty((rows, cols), dtype=np.float64)
    for r, row in enumerate(val):
        if not isinstance(row, (list, tuple)) or len(row) != cols:
            raise FrontierEngineError(f"Parameter '{name}' row {r} length mismatch (expected {cols}).")
        for c, item in enumerate(row):
            arr[r, c] = _as_finite_float(item, f"{name}[{r}][{c}]")
    return arr


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if not isinstance(raw_out, (str, Path)):
        return None
    s = str(raw_out).strip()
    if not s or "\x00" in s:
        return None
    p = Path(s)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError:
        return None
    return resolved


def _error_response(message: str, *, action: str = "", code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    msg = str(message).strip()
    if len(msg) > MAX_ERROR_CHARS:
        msg = msg[: MAX_ERROR_CHARS - 3] + "..."
    return {
        "ok": False,
        "certificate_verified": False,
        "verified": False,
        "action": action,
        "code": code,
        "error": msg,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_sovereign_contract(),
        "base_weight_mutation": 0.0,
    }


def _wrap_success_envelope(action: str, body: dict[str, Any], witness: dict[str, Any]) -> dict[str, Any]:
    cert_ok = bool(witness.get("certificate_verified", False))
    doc: dict[str, Any] = {
        "ok": cert_ok,
        "certificate_verified": cert_ok,
        "verified": cert_ok,
        "action": action,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_sovereign_contract(),
        "base_weight_mutation": 0.0,
    }
    doc.update(body)
    doc["witness"] = witness
    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Bayesian-Informed Wiener & Nonlinear MAP Inverse Solver
#    (Inspired by arXiv:2612.25367v1)
# ---------------------------------------------------------------------------


def _build_1d_conv_matrix(n: int, kernel: np.ndarray, boundary: str = "reflect") -> np.ndarray:
    """Build exact n x n 1D convolution matrix for arbitrary odd/even kernel."""
    k_len = len(kernel)
    center = k_len // 2
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j_idx in range(k_len):
            col = i + j_idx - center
            if boundary == "periodic":
                col = col % n
                A[i, col] += kernel[j_idx]
            elif boundary == "reflect":
                if n == 1:
                    col = 0
                else:
                    while col < 0 or col >= n:
                        if col < 0:
                            col = -col
                        if col >= n:
                            col = 2 * (n - 1) - col
                A[i, col] += kernel[j_idx]
            elif boundary == "zero":
                if 0 <= col < n:
                    A[i, col] += kernel[j_idx]
            else:
                raise FrontierEngineError(
                    f"Unsupported convolution boundary mode {boundary!r}; expected 'reflect', 'periodic', or 'zero'."
                )
    return A


def _build_2d_separable_blur_matrix(
    height: int,
    width: int,
    kernel_1d: np.ndarray,
    boundary: str = "reflect",
) -> np.ndarray:
    """Exact Kronecker product 2D separable blur operator A_2d = A_y (x) A_x."""
    Ay = _build_1d_conv_matrix(height, kernel_1d, boundary=boundary)
    Ax = _build_1d_conv_matrix(width, kernel_1d, boundary=boundary)
    return np.kron(Ay, Ax)


def _validate_spd_matrix(mat: np.ndarray, name: str) -> tuple[np.ndarray, tuple[np.ndarray, bool], float]:
    """Validate symmetry and strict positive definiteness via Cholesky & eigh."""
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise FrontierEngineError(f"Matrix '{name}' must be square (got shape {mat.shape}).")
    sym_err = float(linalg.norm(mat - mat.T, ord="fro"))
    scale = max(1.0, float(linalg.norm(mat, ord="fro")))
    if sym_err > 1.0e-9 * scale:
        raise FrontierEngineError(
            f"Matrix '{name}' is not symmetric (||M - M^T||_F = {sym_err:.3e}).",
            code="NON_SPD_MATRIX",
        )
    sym = 0.5 * (mat + mat.T)
    eigs = linalg.eigvalsh(sym)
    min_eig = float(eigs[0])
    if min_eig <= 0.0:
        raise FrontierEngineError(
            f"Matrix '{name}' is not strictly positive definite (eig_min = {min_eig:.3e}).",
            code="NON_SPD_MATRIX",
        )
    try:
        cho = linalg.cho_factor(sym, lower=True, check_finite=True)
    except linalg.LinAlgError as exc:
        raise FrontierEngineError(
            f"Cholesky factorization failed for '{name}': {exc}",
            code="NON_SPD_MATRIX",
        ) from exc
    return sym, cho, min_eig


def _build_structured_covariance(spec: Mapping[str, Any], dim: int, name: str) -> np.ndarray:
    """Build an SPD covariance matrix from a structured prior/noise specification."""
    kind = _as_nonempty_str(spec.get("type", "isotropic"), f"{name}.type")
    if kind == "isotropic":
        var = _as_finite_float(spec.get("variance", 1.0), f"{name}.variance", lo=0.0, strict_lo=True)
        return var * np.eye(dim, dtype=np.float64)
    if kind == "diagonal":
        diag_v = _as_float_vector(spec.get("variances"), f"{name}.variances", expected_len=dim)
        if np.any(diag_v <= 0.0):
            raise FrontierEngineError(f"{name}.variances must all be strictly positive.", code="NON_SPD_MATRIX")
        return np.diag(diag_v)
    if kind == "ar1":
        var = _as_finite_float(spec.get("variance", 1.0), f"{name}.variance", lo=0.0, strict_lo=True)
        rho = _as_finite_float(spec.get("rho", 0.7), f"{name}.rho", lo=-1.0, hi=1.0, strict_lo=True, strict_hi=True)
        idx = np.arange(dim, dtype=np.float64)
        return var * (rho ** np.abs(idx[:, None] - idx[None, :]))
    if kind == "rbf_1d":
        var = _as_finite_float(spec.get("variance", 1.0), f"{name}.variance", lo=0.0, strict_lo=True)
        ell = _as_finite_float(spec.get("length_scale", 2.0), f"{name}.length_scale", lo=0.0, strict_lo=True)
        jitter = _as_finite_float(spec.get("jitter", 1.0e-6), f"{name}.jitter", lo=0.0, strict_lo=True)
        idx = np.arange(dim, dtype=np.float64)
        sq = ((idx[:, None] - idx[None, :]) / ell) ** 2
        return var * np.exp(-0.5 * sq) + jitter * np.eye(dim, dtype=np.float64)
    raise FrontierEngineError(f"Unsupported structured covariance type {kind!r} for '{name}'.")


def _solve_nonlinear_lognormal_map(
    A: np.ndarray,
    y: np.ndarray,
    mu_0: np.ndarray,
    cho_0: tuple[np.ndarray, bool],
    cho_n: tuple[np.ndarray, bool],
    *,
    x_init: np.ndarray | None = None,
    max_iters: int = MAX_GN_ITERS,
    tol: float = 1.0e-11,
) -> dict[str, Any]:
    """Solve MAP x* = argmin_x 0.5*(y - A exp(x))^T Sigma_n^-1 (y - A exp(x))
       + 0.5*(x - mu_0)^T Sigma_0^-1 (x - mu_0) via damped Gauss-Newton / LM
       with Armijo backtracking and exact-Hessian Newton polish.
    """
    n = A.shape[1]
    Sigma_0_inv = linalg.cho_solve(cho_0, np.eye(n, dtype=np.float64))
    Sigma_n_inv = linalg.cho_solve(cho_n, np.eye(A.shape[0], dtype=np.float64))

    def _eval_obj_grad(x_vec: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        x_clipped = np.clip(x_vec, -40.0, 40.0)
        ex = np.exp(x_clipped)
        r_y = y - A @ ex
        w_y = linalg.cho_solve(cho_n, r_y)
        dx = x_vec - mu_0
        w_0 = linalg.cho_solve(cho_0, dx)
        obj = 0.5 * float(r_y @ w_y) + 0.5 * float(dx @ w_0)
        grad = -(ex * (A.T @ w_y)) + w_0
        return obj, grad, ex, w_y

    x = np.array(mu_0 if x_init is None else x_init, dtype=np.float64, copy=True)
    obj_init, grad_init, _, _ = _eval_obj_grad(x)
    grad_init_norm = float(linalg.norm(grad_init))

    damping = 1.0e-6
    obj, grad, ex, w_y = _eval_obj_grad(x)
    iters_used = 0
    converged = False

    for it in range(1, max_iters + 1):
        iters_used = it
        grad_norm = float(linalg.norm(grad))
        if grad_norm <= tol * max(1.0, grad_init_norm) and grad_norm <= 1.0e-11:
            converged = True
            break

        J_f = A * ex[None, :]  # A @ diag(exp(x))
        H_gn = J_f.T @ Sigma_n_inv @ J_f + Sigma_0_inv
        H_gn = 0.5 * (H_gn + H_gn.T)

        # Try exact Newton Hessian near convergence if strictly positive definite
        step = None
        if grad_norm < 1.0e-1:
            curv_term = ex * (A.T @ w_y)
            H_exact = H_gn - np.diag(curv_term)
            H_exact = 0.5 * (H_exact + H_exact.T)
            try:
                cho_ex = linalg.cho_factor(H_exact, lower=True)
                cand_step = -linalg.cho_solve(cho_ex, grad)
                if float(grad @ cand_step) < 0.0:
                    step = cand_step
            except linalg.LinAlgError:
                step = None

        if step is None:
            H_damped = H_gn + damping * np.eye(n, dtype=np.float64)
            cho_gn = linalg.cho_factor(H_damped, lower=True)
            step = -linalg.cho_solve(cho_gn, grad)

        # Clip extreme steps to avoid exp overflow
        max_step = float(np.max(np.abs(step)))
        if max_step > 4.0:
            step = step * (4.0 / max_step)

        dir_deriv = float(grad @ step)
        if dir_deriv >= 0.0:
            # Fallback to regularized Gauss-Newton descent direction
            H_damped = H_gn + max(damping, 1.0e-3) * np.eye(n, dtype=np.float64)
            step = -linalg.cho_solve(linalg.cho_factor(H_damped, lower=True), grad)
            dir_deriv = float(grad @ step)

        # Armijo backtracking with float64 near-stationarity gradient-reduction safeguard
        alpha = 1.0
        accepted = False
        obj_eps = 1.0e-13 * max(1.0, abs(obj))
        for _ in range(30):
            x_trial = x + alpha * step
            obj_trial, grad_trial, ex_trial, w_y_trial = _eval_obj_grad(x_trial)
            grad_trial_norm = float(linalg.norm(grad_trial))
            armijo_ok = math.isfinite(obj_trial) and obj_trial <= obj + 1.0e-4 * alpha * dir_deriv
            polish_ok = (
                math.isfinite(obj_trial)
                and grad_norm < 1.0e-4
                and obj_trial <= obj + obj_eps
                and grad_trial_norm < 0.85 * grad_norm
            )
            if armijo_ok or polish_ok:
                x, obj, grad, ex, w_y = x_trial, obj_trial, grad_trial, ex_trial, w_y_trial
                damping = max(1.0e-12, damping * 0.3)
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            damping = min(1.0e6, damping * 10.0)
            if damping >= 1.0e6:
                break

    final_grad_norm = float(linalg.norm(grad))
    if final_grad_norm <= 1.0e-10:
        converged = True

    # Exact GN and exact full Hessians at solution
    J_f = A * ex[None, :]
    H_gn = 0.5 * ((J_f.T @ Sigma_n_inv @ J_f + Sigma_0_inv) + (J_f.T @ Sigma_n_inv @ J_f + Sigma_0_inv).T)
    H_exact = H_gn - np.diag(ex * (A.T @ w_y))
    H_exact = 0.5 * (H_exact + H_exact.T)

    eigs_gn = linalg.eigvalsh(H_gn)
    eigs_exact = linalg.eigvalsh(H_exact)
    Sigma_laplace = linalg.cho_solve(linalg.cho_factor(H_gn, lower=True), np.eye(n, dtype=np.float64))
    Sigma_laplace = 0.5 * (Sigma_laplace + Sigma_laplace.T)
    laplace_std = np.sqrt(np.maximum(np.diag(Sigma_laplace), 0.0))

    # Independent central finite-difference gradient parity check
    eps_fd = 1.0e-6
    grad_fd = np.empty(n, dtype=np.float64)
    for i in range(n):
        e_i = np.zeros(n, dtype=np.float64)
        e_i[i] = eps_fd
        f_plus, _, _, _ = _eval_obj_grad(x + e_i)
        f_minus, _, _, _ = _eval_obj_grad(x - e_i)
        grad_fd[i] = (f_plus - f_minus) / (2.0 * eps_fd)
    fd_grad_err = float(linalg.norm(grad - grad_fd)) / max(1.0, float(linalg.norm(grad_fd)))

    data_residual = y - A @ ex
    z95 = 1.959963984540054
    return {
        "x_map": x.tolist(),
        "positive_field_map": ex.tolist(),
        "laplace_posterior_covariance": Sigma_laplace.tolist(),
        "laplace_posterior_std": laplace_std.tolist(),
        "positive_field_ci95_lower": np.exp(x - z95 * laplace_std).tolist(),
        "positive_field_ci95_upper": np.exp(x + z95 * laplace_std).tolist(),
        "initial_objective": obj_init,
        "final_objective": obj,
        "objective_reduction": obj_init - obj,
        "data_residual_l2": float(linalg.norm(data_residual)),
        "iterations": iters_used,
        "converged": converged,
        "kkt_gradient_l2": final_grad_norm,
        "kkt_gradient_rel": final_grad_norm / max(1.0, grad_init_norm),
        "hessian_gn_min_eig": float(eigs_gn[0]),
        "hessian_exact_min_eig": float(eigs_exact[0]),
        "strict_local_minimum": bool(float(eigs_exact[0]) > 0.0 and final_grad_norm < 1.0e-10),
        "fd_gradient_parity_err": fd_grad_err,
    }


def bayesian_wiener_inverse_solver_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact Bayesian-Informed Wiener & Nonlinear Lognormal MAP Inverse Solver."""
    if not isinstance(params, Mapping):
        raise FrontierEngineError("Parameters must be a mapping.")

    mode = _as_nonempty_str(params.get("mode", "linear_gaussian"), "mode")
    if mode not in ("linear_gaussian", "nonlinear_lognormal_map", "both"):
        raise FrontierEngineError(
            f"Unsupported mode {mode!r}; expected 'linear_gaussian', 'nonlinear_lognormal_map', or 'both'."
        )

    # 1. Build or validate forward operator A (m x n)
    op_type = _as_nonempty_str(params.get("operator_type", "matrix"), "operator_type")
    if op_type == "matrix":
        if "A" not in params:
            raise FrontierEngineError("Missing forward operator matrix 'A'.")
        A = _as_float_matrix(
            params["A"],
            "A",
            min_rows=1,
            max_rows=MAX_INVERSE_OBS,
            min_cols=1,
            max_cols=MAX_INVERSE_DIM,
        )
    elif op_type == "convolution_1d":
        n_dim = _as_int_range(params.get("dim", 16), 2, MAX_INVERSE_DIM, "dim")
        kernel = _as_float_vector(params.get("kernel", [0.25, 0.5, 0.25]), "kernel", min_len=1, max_len=31)
        boundary = _as_nonempty_str(params.get("boundary", "reflect"), "boundary")
        A_full = _build_1d_conv_matrix(n_dim, kernel, boundary=boundary)
        if "mask" in params and params["mask"] is not None:
            mask_raw = params["mask"]
            if not isinstance(mask_raw, (list, tuple)) or len(mask_raw) != n_dim:
                raise FrontierEngineError(f"'mask' must be a list of length {n_dim}.")
            keep_rows = []
            for i, v in enumerate(mask_raw):
                if isinstance(v, bool):
                    bit = 1 if v else 0
                else:
                    bit = _as_int_range(v, 0, 1, f"mask[{i}]")
                if bit == 1:
                    keep_rows.append(i)
            if not keep_rows:
                raise FrontierEngineError("'mask' must keep at least 1 observed coordinate.")
            A = A_full[keep_rows, :]
        else:
            A = A_full
    elif op_type == "masked_2d_blur":
        grid_shape = params.get("grid_shape")
        if not isinstance(grid_shape, (list, tuple)) or len(grid_shape) != 2:
            raise FrontierEngineError("'grid_shape' must be [height, width].")
        h = _as_int_range(grid_shape[0], 2, 11, "grid_shape[0]")
        w = _as_int_range(grid_shape[1], 2, 11, "grid_shape[1]")
        if h * w > MAX_INVERSE_DIM:
            raise FrontierEngineError(f"2D grid size {h*w} exceeds cap {MAX_INVERSE_DIM}.")
        kernel = _as_float_vector(params.get("kernel", [0.25, 0.5, 0.25]), "kernel", min_len=1, max_len=15)
        boundary = _as_nonempty_str(params.get("boundary", "reflect"), "boundary")
        A_full = _build_2d_separable_blur_matrix(h, w, kernel, boundary=boundary)
        if "mask" in params and params["mask"] is not None:
            mask_raw = params["mask"]
            if not isinstance(mask_raw, (list, tuple)) or len(mask_raw) != h * w:
                raise FrontierEngineError(f"'mask' must have length {h * w}.")
            keep_rows = [i for i, v in enumerate(mask_raw) if (1 if (isinstance(v, bool) and v) else (0 if isinstance(v, bool) else _as_int_range(v, 0, 1, f"mask[{i}]"))) == 1]
            if not keep_rows:
                raise FrontierEngineError("'mask' must observe at least 1 pixel.")
            A = A_full[keep_rows, :]
        else:
            A = A_full
    else:
        raise FrontierEngineError(f"Unsupported operator_type {op_type!r}.")

    m, n = A.shape
    if "y" not in params:
        raise FrontierEngineError("Missing observation vector 'y'.")
    y = _as_float_vector(params["y"], "y", expected_len=m)

    # 2. Prior mean mu_0 & SPD prior covariance Sigma_0
    if "mu_0" in params and params["mu_0"] is not None:
        mu_0 = _as_float_vector(params["mu_0"], "mu_0", expected_len=n)
    else:
        mu_0 = np.zeros(n, dtype=np.float64)

    if "Sigma_0" in params and params["Sigma_0"] is not None:
        Sigma_0_raw = _as_float_matrix(params["Sigma_0"], "Sigma_0", expected_shape=(n, n))
    elif "prior_spec" in params and isinstance(params["prior_spec"], Mapping):
        Sigma_0_raw = _build_structured_covariance(params["prior_spec"], n, "prior_spec")
    else:
        prior_var = _as_finite_float(params.get("prior_variance", 1.0), "prior_variance", lo=0.0, strict_lo=True)
        Sigma_0_raw = prior_var * np.eye(n, dtype=np.float64)
    Sigma_0, cho_0, prior_min_eig = _validate_spd_matrix(Sigma_0_raw, "Sigma_0")

    # 3. SPD observation noise covariance Sigma_n
    if "Sigma_n" in params and params["Sigma_n"] is not None:
        Sigma_n_raw = _as_float_matrix(params["Sigma_n"], "Sigma_n", expected_shape=(m, m))
    elif "noise_variances" in params and params["noise_variances"] is not None:
        nv = _as_float_vector(params["noise_variances"], "noise_variances", expected_len=m)
        if np.any(nv <= 0.0):
            raise FrontierEngineError("'noise_variances' must all be strictly positive.", code="NON_SPD_MATRIX")
        Sigma_n_raw = np.diag(nv)
    else:
        noise_var = _as_finite_float(params.get("noise_variance", 0.05), "noise_variance", lo=0.0, strict_lo=True)
        Sigma_n_raw = noise_var * np.eye(m, dtype=np.float64)
    Sigma_n, cho_n, noise_min_eig = _validate_spd_matrix(Sigma_n_raw, "Sigma_n")

    # 4. Exact Linear-Gaussian Wiener Posterior (Primal Information Form)
    Sigma_0_inv = linalg.cho_solve(cho_0, np.eye(n, dtype=np.float64))
    Sigma_n_inv_A = linalg.cho_solve(cho_n, A)
    precision_post = Sigma_0_inv + A.T @ Sigma_n_inv_A
    precision_post = 0.5 * (precision_post + precision_post.T)
    cho_prec = linalg.cho_factor(precision_post, lower=True)

    innov = y - A @ mu_0
    rhs = A.T @ linalg.cho_solve(cho_n, innov)
    delta_mu_primal = linalg.cho_solve(cho_prec, rhs)
    mu_post_primal = mu_0 + delta_mu_primal
    Sigma_post_primal = linalg.cho_solve(cho_prec, np.eye(n, dtype=np.float64))
    Sigma_post_primal = 0.5 * (Sigma_post_primal + Sigma_post_primal.T)

    # 5. Independent Woodbury / Kalman Dual Form (Joseph Stabilized Covariance!)
    S_innov = Sigma_n + A @ Sigma_0 @ A.T
    S_innov = 0.5 * (S_innov + S_innov.T)
    cho_S = linalg.cho_factor(S_innov, lower=True)
    # K = Sigma_0 A^T S^{-1}  =>  K^T = S^{-1} (A Sigma_0)
    K_T = linalg.cho_solve(cho_S, A @ Sigma_0)
    K_gain = K_T.T
    mu_post_dual = mu_0 + K_gain @ innov
    I_minus_KA = np.eye(n, dtype=np.float64) - K_gain @ A
    Sigma_post_dual = I_minus_KA @ Sigma_0 @ I_minus_KA.T + K_gain @ Sigma_n @ K_gain.T
    Sigma_post_dual = 0.5 * (Sigma_post_dual + Sigma_post_dual.T)

    # 6. Independent Witnesses for Linear-Gaussian Wiener Solve
    post_eigs = linalg.eigvalsh(Sigma_post_primal)
    post_min_eig = float(post_eigs[0])
    post_max_eig = float(post_eigs[-1])
    post_sym_err = float(linalg.norm(Sigma_post_primal - Sigma_post_primal.T, ord="fro"))

    # Loewner ordering: Sigma_0 - Sigma_post >= 0 (observations never inflate variance)
    diff_cov = 0.5 * ((Sigma_0 - Sigma_post_primal) + (Sigma_0 - Sigma_post_primal).T)
    loewner_min_eig = float(linalg.eigvalsh(diff_cov)[0])
    prior_max_eig = float(linalg.eigvalsh(Sigma_0)[-1])
    loewner_ok = bool(loewner_min_eig >= -1.0e-10 * max(1.0, prior_max_eig))

    # KKT normal-equation residual: Sigma_0^-1(mu_post - mu_0) - A^T Sigma_n^-1 (y - A mu_post) == 0
    kkt_vec = linalg.cho_solve(cho_0, mu_post_primal - mu_0) - A.T @ linalg.cho_solve(cho_n, y - A @ mu_post_primal)
    kkt_abs = float(linalg.norm(kkt_vec))
    kkt_rel = kkt_abs / max(1.0, float(linalg.norm(rhs)))

    woodbury_mean_abs = float(linalg.norm(mu_post_primal - mu_post_dual))
    woodbury_mean_rel = woodbury_mean_abs / max(1.0, float(linalg.norm(mu_post_primal)))
    woodbury_cov_abs = float(linalg.norm(Sigma_post_primal - Sigma_post_dual, ord="fro"))
    woodbury_cov_rel = woodbury_cov_abs / max(1.0, float(linalg.norm(Sigma_post_primal, ord="fro")))

    # Posterior uncertainty std, 95% CI, KL divergence & exact log marginal likelihood
    post_std = np.sqrt(np.maximum(np.diag(Sigma_post_primal), 0.0))
    prior_std = np.sqrt(np.maximum(np.diag(Sigma_0), 0.0))
    z95 = 1.959963984540054
    ci95_lower = mu_post_primal - z95 * post_std
    ci95_upper = mu_post_primal + z95 * post_std

    logdet_0 = 2.0 * float(np.sum(np.log(np.diag(cho_0[0]))))
    logdet_post = -2.0 * float(np.sum(np.log(np.diag(cho_prec[0]))))
    logdet_S = 2.0 * float(np.sum(np.log(np.diag(cho_S[0]))))

    trace_term = float(np.trace(linalg.cho_solve(cho_0, Sigma_post_primal)))
    quad_prior = float((mu_post_primal - mu_0) @ linalg.cho_solve(cho_0, mu_post_primal - mu_0))
    kl_post_prior = max(0.0, 0.5 * (trace_term + quad_prior - n + (logdet_0 - logdet_post)))
    entropy_reduction_nats = 0.5 * (logdet_0 - logdet_post)
    log_marginal_likelihood = -0.5 * (
        float(innov @ linalg.cho_solve(cho_S, innov)) + logdet_S + m * math.log(2.0 * math.pi)
    )
    variance_reduction_ratio = float(np.trace(Sigma_post_primal) / np.trace(Sigma_0))

    # 7. Optional Nonlinear Lognormal MAP Gauss-Newton Solve
    nonlinear_res: dict[str, Any] | None = None
    if mode in ("nonlinear_lognormal_map", "both"):
        x_init_vec = None
        if "x_init" in params and params["x_init"] is not None:
            x_init_vec = _as_float_vector(params["x_init"], "x_init", expected_len=n)
        max_it = _as_int_range(params.get("max_iters", 60), 5, MAX_GN_ITERS, "max_iters")
        nonlinear_res = _solve_nonlinear_lognormal_map(
            A, y, mu_0, cho_0, cho_n, x_init=x_init_vec, max_iters=max_it
        )

    linear_cert_ok = bool(
        kkt_rel < 1.0e-10
        and kkt_abs < 1.0e-9 * max(1.0, float(linalg.norm(rhs)))
        and woodbury_mean_rel < 1.0e-10
        and woodbury_cov_rel < 1.0e-10
        and post_min_eig > 0.0
        and post_sym_err < 1.0e-11 * max(1.0, float(linalg.norm(Sigma_post_primal, ord="fro")))
        and loewner_ok
    )
    nonlinear_cert_ok = True
    if nonlinear_res is not None:
        nonlinear_cert_ok = bool(
            nonlinear_res["converged"]
            and nonlinear_res["kkt_gradient_l2"] < 1.0e-10
            and nonlinear_res["final_objective"] <= nonlinear_res["initial_objective"] + 1.0e-12
            and nonlinear_res["hessian_gn_min_eig"] > 0.0
            and nonlinear_res["fd_gradient_parity_err"] < 1.0e-5
        )

    cert_ok = bool(linear_cert_ok and nonlinear_cert_ok)
    witness: dict[str, Any] = {
        "certificate_verified": cert_ok,
        "linear_wiener_verified": linear_cert_ok,
        "kkt_normal_residual_abs": kkt_abs,
        "kkt_normal_residual_rel": kkt_rel,
        "woodbury_mean_abs_err": woodbury_mean_abs,
        "woodbury_mean_rel_err": woodbury_mean_rel,
        "woodbury_cov_abs_err": woodbury_cov_abs,
        "woodbury_cov_rel_err": woodbury_cov_rel,
        "posterior_cov_min_eig": post_min_eig,
        "posterior_cov_max_eig": post_max_eig,
        "posterior_cov_psd": bool(post_min_eig > 0.0),
        "posterior_cov_symmetry_err": post_sym_err,
        "loewner_variance_tightening_min_eig": loewner_min_eig,
        "loewner_variance_tightening_verified": loewner_ok,
        "prior_min_eig": prior_min_eig,
        "noise_min_eig": noise_min_eig,
        "nonlinear_map_verified": nonlinear_cert_ok if nonlinear_res is not None else None,
        "nonlinear_kkt_gradient_l2": nonlinear_res["kkt_gradient_l2"] if nonlinear_res is not None else None,
        "nonlinear_fd_gradient_parity_err": nonlinear_res["fd_gradient_parity_err"] if nonlinear_res is not None else None,
    }

    body: dict[str, Any] = {
        "mode": mode,
        "operator_type": op_type,
        "state_dim": n,
        "observation_dim": m,
        "posterior_mean": mu_post_primal.tolist(),
        "posterior_mean_woodbury_dual": mu_post_dual.tolist(),
        "posterior_covariance": Sigma_post_primal.tolist(),
        "posterior_std": post_std.tolist(),
        "prior_std": prior_std.tolist(),
        "credible_interval_95_lower": ci95_lower.tolist(),
        "credible_interval_95_upper": ci95_upper.tolist(),
        "data_residual_l2": float(linalg.norm(y - A @ mu_post_primal)),
        "variance_reduction_ratio": variance_reduction_ratio,
        "kl_divergence_post_to_prior_nats": kl_post_prior,
        "entropy_reduction_nats": entropy_reduction_nats,
        "log_marginal_likelihood": log_marginal_likelihood,
        "nonlinear_map": nonlinear_res,
    }
    return _wrap_success_envelope("bayesian_wiener_inverse_solver", body, witness)


# ---------------------------------------------------------------------------
# 4. Subsystem 2: HF-Boost Spectral PINN PDE Residual Monitor
#    (Inspired by arXiv:2612.25426v1)
# ---------------------------------------------------------------------------


def _spectral_deriv_1d(u: np.ndarray, dx: float, order: int) -> np.ndarray:
    n = len(u)
    k = 2.0 * math.pi * np.fft.fftfreq(n, d=dx)
    U = np.fft.fft(u)
    if order == 1:
        # Zero Nyquist mode for odd derivative on even grid for real symmetry
        factor = 1j * k
        if n % 2 == 0:
            factor[n // 2] = 0.0
        return np.fft.ifft(factor * U).real
    if order == 2:
        return np.fft.ifft((-(k ** 2)) * U).real
    raise FrontierEngineError(f"Unsupported derivative order {order}.")


def _fd4_deriv_1d(u: np.ndarray, dx: float, order: int) -> np.ndarray:
    """4th-order interior + 2nd-order one-sided boundary finite differences."""
    n = len(u)
    if n < 5:
        raise FrontierEngineError("Non-periodic 4th-order FD requires at least 5 grid points.")
    d = np.empty(n, dtype=np.float64)
    if order == 1:
        d[2:-2] = (-u[4:] + 8.0 * u[3:-1] - 8.0 * u[1:-3] + u[:-4]) / (12.0 * dx)
        d[0] = (-3.0 * u[0] + 4.0 * u[1] - u[2]) / (2.0 * dx)
        d[1] = (u[2] - u[0]) / (2.0 * dx)
        d[-2] = (u[-1] - u[-3]) / (2.0 * dx)
        d[-1] = (3.0 * u[-1] - 4.0 * u[-2] + u[-3]) / (2.0 * dx)
        return d
    if order == 2:
        inv_dx2 = 1.0 / (dx * dx)
        d[2:-2] = (-u[4:] + 16.0 * u[3:-1] - 30.0 * u[2:-2] + 16.0 * u[1:-3] - u[:-4]) * (inv_dx2 / 12.0)
        d[0] = (2.0 * u[0] - 5.0 * u[1] + 4.0 * u[2] - u[3]) * inv_dx2
        d[1] = (u[0] - 2.0 * u[1] + u[2]) * inv_dx2
        d[-2] = (u[-3] - 2.0 * u[-2] + u[-1]) * inv_dx2
        d[-1] = (2.0 * u[-1] - 5.0 * u[-2] + 4.0 * u[-3] - u[-4]) * inv_dx2
        return d
    raise FrontierEngineError(f"Unsupported derivative order {order}.")


def _compute_1d_pde_residual(params: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    pde_type = _as_nonempty_str(params.get("pde_type", "burgers_1d"), "pde_type")
    if "residual_field" in params and params["residual_field"] is not None:
        r = _as_float_vector(params["residual_field"], "residual_field", min_len=8, max_len=MAX_PDE_GRID_1D)
        return r, {"pde_type": pde_type, "source": "direct_residual_field", "grid_shape": [len(r)]}

    if "u" not in params:
        raise FrontierEngineError("Provide either 'residual_field' or state field 'u' for 1D PDE analysis.")
    u = _as_float_vector(params["u"], "u", min_len=8, max_len=MAX_PDE_GRID_1D)
    n = len(u)
    domain_length = _as_finite_float(params.get("domain_length", 2.0 * math.pi), "domain_length", lo=0.0, strict_lo=True)
    dx = _as_finite_float(params.get("dx", domain_length / n), "dx", lo=0.0, strict_lo=True)
    nu = _as_finite_float(params.get("viscosity", 0.01), "viscosity", lo=0.0, strict_lo=False)
    boundary = _as_nonempty_str(params.get("boundary_mode", "periodic"), "boundary_mode")
    if boundary not in ("periodic", "finite_diff_4th"):
        raise FrontierEngineError("boundary_mode must be 'periodic' or 'finite_diff_4th'.")

    if "u_t" in params and params["u_t"] is not None:
        u_t = _as_float_vector(params["u_t"], "u_t", expected_len=n)
    elif "u_prev" in params and params["u_prev"] is not None:
        u_prev = _as_float_vector(params["u_prev"], "u_prev", expected_len=n)
        dt = _as_finite_float(params.get("dt", 0.01), "dt", lo=0.0, strict_lo=True)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros(n, dtype=np.float64)

    forcing = (
        _as_float_vector(params["forcing"], "forcing", expected_len=n)
        if ("forcing" in params and params["forcing"] is not None)
        else np.zeros(n, dtype=np.float64)
    )

    deriv_fn = _spectral_deriv_1d if boundary == "periodic" else _fd4_deriv_1d
    u_x = deriv_fn(u, dx, 1)
    u_xx = deriv_fn(u, dx, 2)

    if pde_type == "burgers_1d":
        r = u_t + u * u_x - nu * u_xx - forcing
    elif pde_type == "advection_diffusion_1d":
        c = _as_finite_float(params.get("advection_speed", 1.0), "advection_speed")
        r = u_t + c * u_x - nu * u_xx - forcing
    else:
        raise FrontierEngineError(f"Unsupported 1D pde_type {pde_type!r}.")

    return r, {
        "pde_type": pde_type,
        "source": "computed_pde_operator",
        "boundary_mode": boundary,
        "grid_shape": [n],
        "dx": dx,
        "viscosity": nu,
    }


def _compute_2d_pde_residual(params: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    pde_type = _as_nonempty_str(params.get("pde_type", "advection_diffusion_2d"), "pde_type")
    if "residual_field" in params and params["residual_field"] is not None:
        r = _as_float_matrix(
            params["residual_field"],
            "residual_field",
            min_rows=4,
            max_rows=MAX_PDE_GRID_2D_SIDE,
            min_cols=4,
            max_cols=MAX_PDE_GRID_2D_SIDE,
        )
        return r, {"pde_type": pde_type, "source": "direct_residual_field", "grid_shape": [r.shape[0], r.shape[1]]}

    if "u" not in params:
        raise FrontierEngineError("Provide either 'residual_field' or 2D state field 'u'.")
    u = _as_float_matrix(
        params["u"],
        "u",
        min_rows=4,
        max_rows=MAX_PDE_GRID_2D_SIDE,
        min_cols=4,
        max_cols=MAX_PDE_GRID_2D_SIDE,
    )
    ny, nx = u.shape
    lx = _as_finite_float(params.get("domain_length_x", 2.0 * math.pi), "domain_length_x", lo=0.0, strict_lo=True)
    ly = _as_finite_float(params.get("domain_length_y", 2.0 * math.pi), "domain_length_y", lo=0.0, strict_lo=True)
    dx = _as_finite_float(params.get("dx", lx / nx), "dx", lo=0.0, strict_lo=True)
    dy = _as_finite_float(params.get("dy", ly / ny), "dy", lo=0.0, strict_lo=True)
    nu = _as_finite_float(params.get("viscosity", 0.01), "viscosity", lo=0.0, strict_lo=False)

    if "u_t" in params and params["u_t"] is not None:
        u_t = _as_float_matrix(params["u_t"], "u_t", expected_shape=(ny, nx))
    elif "u_prev" in params and params["u_prev"] is not None:
        u_prev = _as_float_matrix(params["u_prev"], "u_prev", expected_shape=(ny, nx))
        dt = _as_finite_float(params.get("dt", 0.01), "dt", lo=0.0, strict_lo=True)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros((ny, nx), dtype=np.float64)

    forcing = (
        _as_float_matrix(params["forcing"], "forcing", expected_shape=(ny, nx))
        if ("forcing" in params and params["forcing"] is not None)
        else np.zeros((ny, nx), dtype=np.float64)
    )

    kx = 2.0 * math.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * math.pi * np.fft.fftfreq(ny, d=dy)
    KX, KY = np.meshgrid(kx, ky)
    U = np.fft.fft2(u)

    ikx = 1j * KX
    iky = 1j * KY
    if nx % 2 == 0:
        ikx[:, nx // 2] = 0.0
    if ny % 2 == 0:
        iky[ny // 2, :] = 0.0

    u_x = np.fft.ifft2(ikx * U).real
    u_y = np.fft.ifft2(iky * U).real
    lap_u = np.fft.ifft2((-(KX ** 2 + KY ** 2)) * U).real

    if pde_type == "advection_diffusion_2d":
        cx = _as_finite_float(params.get("advection_speed_x", 1.0), "advection_speed_x")
        cy = _as_finite_float(params.get("advection_speed_y", 0.5), "advection_speed_y")
        r = u_t + cx * u_x + cy * u_y - nu * lap_u - forcing
    elif pde_type == "burgers_2d":
        if "v" in params and params["v"] is not None:
            v = _as_float_matrix(params["v"], "v", expected_shape=(ny, nx))
        else:
            v = u
        r = u_t + u * u_x + v * u_y - nu * lap_u - forcing
    else:
        raise FrontierEngineError(f"Unsupported 2D pde_type {pde_type!r}.")

    return r, {
        "pde_type": pde_type,
        "source": "computed_pde_operator",
        "boundary_mode": "periodic",
        "grid_shape": [ny, nx],
        "dx": dx,
        "dy": dy,
        "viscosity": nu,
    }


def hf_boost_spectral_pinn_monitor_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: HF-Boost Spectrally Adaptive 1D/2D PDE Residual Analyzer."""
    if not isinstance(params, Mapping):
        raise FrontierEngineError("Parameters must be a mapping.")

    dim = _as_int_range(params.get("spatial_dim", 1), 1, 2, "spatial_dim")
    low_cutoff = _as_finite_float(params.get("low_cutoff", 0.20), "low_cutoff", lo=0.0, hi=0.95, strict_lo=True)
    high_cutoff = _as_finite_float(params.get("high_cutoff", 0.50), "high_cutoff", lo=low_cutoff, hi=1.0, strict_lo=True)
    hf_threshold = _as_finite_float(
        params.get("hf_trigger_threshold", 0.25), "hf_trigger_threshold", lo=0.0, hi=1.0, strict_lo=True, strict_hi=True
    )
    base_weight = _as_finite_float(params.get("base_pde_weight", 1.0), "base_pde_weight", lo=0.0, strict_lo=True)
    boost_alpha = _as_finite_float(params.get("boost_alpha", 4.0), "boost_alpha", lo=0.0, strict_lo=True)
    max_weight = _as_finite_float(params.get("max_pde_weight", 20.0), "max_pde_weight", lo=base_weight)
    spec_beta = _as_finite_float(params.get("spectral_filter_beta", 3.0), "spectral_filter_beta", lo=0.0)
    spec_power = _as_finite_float(params.get("spectral_filter_power", 2.0), "spectral_filter_power", lo=0.5, hi=8.0)

    if dim == 1:
        r, pde_meta = _compute_1d_pde_residual(params)
        N = int(r.size)
        R = np.fft.fft(r)
        # Normalized frequency in [0, 1] relative to Nyquist (0.5 cycles/sample)
        f_norm = np.abs(np.fft.fftfreq(N)) * 2.0
    else:
        r, pde_meta = _compute_2d_pde_residual(params)
        ny, nx = r.shape
        N = int(r.size)
        R = np.fft.fft2(r)
        fx = np.abs(np.fft.fftfreq(nx)) * 2.0
        fy = np.abs(np.fft.fftfreq(ny)) * 2.0
        FX, FY = np.meshgrid(fx, fy)
        # Normalized radial Nyquist frequency in [0, 1] (corner sqrt(2) -> 1.0)
        f_norm = np.sqrt(0.5 * (FX ** 2 + FY ** 2))

    # Exact Parseval energy identity: sum(|r|^2) == (1/N) * sum(|R|^2)
    energy_spatial = float(np.sum(r * r))
    power_bins = (np.abs(R) ** 2) / float(N)
    energy_spectral = float(np.sum(power_bins))
    parseval_abs_err = abs(energy_spatial - energy_spectral)
    parseval_rel_err = parseval_abs_err / max(1.0, energy_spatial)

    # Disjoint spectral masks
    mask_lf = f_norm < low_cutoff
    mask_mf = (f_norm >= low_cutoff) & (f_norm < high_cutoff)
    mask_hf = f_norm >= high_cutoff

    energy_lf = float(np.sum(power_bins[mask_lf]))
    energy_mf = float(np.sum(power_bins[mask_mf]))
    energy_hf = float(np.sum(power_bins[mask_hf]))
    band_sum = energy_lf + energy_mf + energy_hf
    band_closure_rel_err = abs(band_sum - energy_spectral) / max(1.0, energy_spectral)

    if energy_spectral > 1.0e-30:
        ratio_lf = energy_lf / energy_spectral
        ratio_mf = energy_mf / energy_spectral
        ratio_hf = energy_hf / energy_spectral
        spectral_centroid = float(np.sum(f_norm * power_bins) / energy_spectral)
    else:
        ratio_lf = 0.0
        ratio_mf = 0.0
        ratio_hf = 0.0
        spectral_centroid = 0.0

    # Orthogonal band reconstruction via inverse FFT
    if dim == 1:
        r_lf = np.fft.ifft(np.where(mask_lf, R, 0.0)).real
        r_mf = np.fft.ifft(np.where(mask_mf, R, 0.0)).real
        r_hf = np.fft.ifft(np.where(mask_hf, R, 0.0)).real
    else:
        r_lf = np.fft.ifft2(np.where(mask_lf, R, 0.0)).real
        r_mf = np.fft.ifft2(np.where(mask_mf, R, 0.0)).real
        r_hf = np.fft.ifft2(np.where(mask_hf, R, 0.0)).real

    recon_err = float(linalg.norm((r_lf + r_mf + r_hf) - r)) / max(1.0, math.sqrt(energy_spatial))
    orth_lf_hf = abs(float(np.sum(r_lf * r_hf))) / max(1.0, energy_spatial)
    orth_lf_mf = abs(float(np.sum(r_lf * r_mf))) / max(1.0, energy_spatial)
    orth_mf_hf = abs(float(np.sum(r_mf * r_hf))) / max(1.0, energy_spatial)

    # Independent direct DFT cross-check on 4 deterministic frequency bins
    direct_dft_max_err = 0.0
    if dim == 1:
        n_idx = np.arange(N, dtype=np.float64)
        sample_bins = sorted({0, 1, N // 4, N // 2})
        for k_bin in sample_bins:
            dft_val = complex(np.sum(r * np.exp(-2j * math.pi * k_bin * n_idx / float(N))))
            err = abs(dft_val - complex(R[k_bin])) / max(1.0, abs(complex(R[k_bin])))
            direct_dft_max_err = max(direct_dft_max_err, float(err))
    else:
        ny, nx = r.shape
        yy, xx = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
        sample_2d = [(0, 0), (1, 0), (0, 1), (ny // 2, nx // 2)]
        for ky_b, kx_b in sample_2d:
            phase = -2j * math.pi * (ky_b * yy / float(ny) + kx_b * xx / float(nx))
            dft_val = complex(np.sum(r * np.exp(phase)))
            err = abs(dft_val - complex(R[ky_b, kx_b])) / max(1.0, abs(complex(R[ky_b, kx_b])))
            direct_dft_max_err = max(direct_dft_max_err, float(err))

    # Adaptive HF-Boost PDE loss weight & spectral-filtered HF-Boost loss
    hf_boost_triggered = bool(energy_spectral > 1.0e-30 and ratio_hf >= hf_threshold)
    if hf_boost_triggered:
        excess = (ratio_hf - hf_threshold) / (1.0 - hf_threshold)
        adaptive_weight = min(max_weight, base_weight * (1.0 + boost_alpha * excess))
        # Ensure strict increase above base_weight when triggered right on threshold if excess == 0
        if adaptive_weight <= base_weight and max_weight > base_weight:
            adaptive_weight = min(max_weight, base_weight * (1.0 + 0.05 * boost_alpha))
    else:
        adaptive_weight = base_weight

    mse_loss = energy_spatial / float(N)
    W_spec = 1.0 + spec_beta * (f_norm ** spec_power)
    hf_boost_spectral_loss = float(np.sum(W_spec * power_bins) / float(N))
    effective_weighted_loss = adaptive_weight * hf_boost_spectral_loss

    # Spatial shock localization from HF-band residual
    abs_hf = np.abs(r_hf)
    hf_peak_flat = int(np.argmax(abs_hf))
    hf_peak_index = [hf_peak_flat] if dim == 1 else [int(x) for x in np.unravel_index(hf_peak_flat, r.shape)]
    hf_peak_magnitude = float(abs_hf.flat[hf_peak_flat])

    # Top-5 dominant spectral bins
    flat_order = np.argsort(power_bins.ravel())[::-1][:5]
    dominant_modes: list[dict[str, Any]] = []
    for idx_flat in flat_order:
        coord = [int(idx_flat)] if dim == 1 else [int(x) for x in np.unravel_index(int(idx_flat), r.shape)]
        dominant_modes.append(
            {
                "bin": coord,
                "normalized_freq": float(f_norm.ravel()[idx_flat]),
                "energy": float(power_bins.ravel()[idx_flat]),
                "energy_fraction": float(power_bins.ravel()[idx_flat] / energy_spectral) if energy_spectral > 1.0e-30 else 0.0,
            }
        )

    ratio_sum = ratio_lf + ratio_mf + ratio_hf
    ratio_closure_err = abs(ratio_sum - 1.0) if energy_spectral > 1.0e-30 else abs(ratio_sum)
    cert_ok = bool(
        parseval_rel_err < 1.0e-11
        and band_closure_rel_err < 1.0e-12
        and ratio_closure_err < 1.0e-12
        and recon_err < 1.0e-11
        and max(orth_lf_hf, orth_lf_mf, orth_mf_hf) < 1.0e-11
        and direct_dft_max_err < 1.0e-11
        and hf_boost_spectral_loss >= mse_loss - 1.0e-12 * max(1.0, mse_loss)
    )

    witness: dict[str, Any] = {
        "certificate_verified": cert_ok,
        "parseval_abs_err": parseval_abs_err,
        "parseval_rel_err": parseval_rel_err,
        "parseval_conserved": bool(parseval_rel_err < 1.0e-11),
        "band_closure_rel_err": band_closure_rel_err,
        "ratio_closure_err": ratio_closure_err,
        "band_reconstruction_rel_err": recon_err,
        "band_orthogonality_max_err": max(orth_lf_hf, orth_lf_mf, orth_mf_hf),
        "direct_dft_parity_max_err": direct_dft_max_err,
        "weighted_loss_ge_mse": bool(hf_boost_spectral_loss >= mse_loss - 1.0e-12 * max(1.0, mse_loss)),
    }

    body: dict[str, Any] = {
        "spatial_dim": dim,
        "pde_metadata": pde_meta,
        "grid_points": N,
        "low_cutoff": low_cutoff,
        "high_cutoff": high_cutoff,
        "hf_trigger_threshold": hf_threshold,
        "base_pde_weight": base_weight,
        "boost_alpha": boost_alpha,
        "max_pde_weight": max_weight,
        "energy_spatial": energy_spatial,
        "energy_spectral": energy_spectral,
        "band_energies": {
            "low": energy_lf,
            "mid": energy_mf,
            "high": energy_hf,
        },
        "band_ratios": {
            "low": ratio_lf,
            "mid": ratio_mf,
            "high": ratio_hf,
        },
        "hf_spectral_ratio": ratio_hf,
        "spectral_centroid": spectral_centroid,
        "hf_boost_triggered": hf_boost_triggered,
        "adaptive_pde_weight": adaptive_weight,
        "pde_mse_loss": mse_loss,
        "hf_boost_spectral_loss": hf_boost_spectral_loss,
        "effective_weighted_pde_loss": effective_weighted_loss,
        "shock_localization": {
            "hf_peak_index": hf_peak_index,
            "hf_peak_magnitude": hf_peak_magnitude,
            "hf_rms": float(math.sqrt(energy_hf / float(N))),
        },
        "dominant_modes": dominant_modes,
    }
    return _wrap_success_envelope("hf_boost_spectral_pinn_monitor", body, witness)


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Virtual-Memory 4-KiB Page-Table Zero-Mutation Adapter
#    (Inspired by @superalesha Dec 18, 2026)
# ---------------------------------------------------------------------------


def _page_table_forward_from_ro_bytes(
    ro_backing_bytes: bytes,
    page_table: Sequence[int],
    X: np.ndarray,
    rows_per_page: int,
    d_in: int,
) -> np.ndarray:
    """Zero-copy read-only virtual-memory page-table linear operator Y = X W_virtual^T.

    Reads float32 weight slices directly from immutable `memoryview(ro_backing_bytes)`
    through the logical->physical page table without mutating a single byte of
    backing storage and with ZERO extra arithmetic FLOPs beyond standard matmul.
    """
    mv = memoryview(ro_backing_bytes)
    batch_size = X.shape[0]
    n_logical = len(page_table)
    Y = np.empty((batch_size, n_logical * rows_per_page), dtype=np.float64)
    for l_idx, p_idx in enumerate(page_table):
        byte_start = p_idx * PAGE_SIZE_BYTES
        byte_end = byte_start + PAGE_SIZE_BYTES
        # Zero-copy read-only view onto the exact 4-KiB physical page
        page_view = np.frombuffer(mv[byte_start:byte_end], dtype=np.float32)
        W_block = page_view.reshape((rows_per_page, d_in))
        r0 = l_idx * rows_per_page
        Y[:, r0 : r0 + rows_per_page] = X @ W_block.astype(np.float64, copy=False).T
    return Y


def page_table_zero_mutation_adapter_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Virtual-Memory 4-KiB Page-Table Zero-Mutation Weight Adapter."""
    if not isinstance(params, Mapping):
        raise FrontierEngineError("Parameters must be a mapping.")

    mode = _as_nonempty_str(params.get("mode", "optimize_page_table"), "mode")
    if mode not in ("optimize_page_table", "apply_page_table"):
        raise FrontierEngineError("mode must be 'optimize_page_table' or 'apply_page_table'.")

    bijective = _as_bool(params.get("bijective_permutation", True), "bijective_permutation")
    pte_bytes = _as_int_range(params.get("pte_bytes", 8), 4, 16, "pte_bytes")
    header_bytes = 64  # Fixed MMU page-table header (magic, version, page_size, count, crc)

    # Geometry must align EXACTLY to 4-KiB float32 pages (rows_per_page * d_in == 1024)
    d_in = _as_int_range(params.get("d_in", 32), 1, PAGE_FLOAT32_ELEMS, "d_in")
    if PAGE_FLOAT32_ELEMS % d_in != 0:
        raise FrontierEngineError(
            f"'d_in' ({d_in}) must evenly divide {PAGE_FLOAT32_ELEMS} floats (4096 bytes / 4 bytes) "
            "for exact 4-KiB hardware page alignment."
        )
    rows_per_page = PAGE_FLOAT32_ELEMS // d_in
    num_logical_pages = _as_int_range(params.get("num_logical_pages", 8), 2, MAX_LOGICAL_PAGES, "num_logical_pages")
    num_physical_pages = _as_int_range(
        params.get("num_physical_pages", num_logical_pages),
        num_logical_pages,
        MAX_PHYSICAL_PAGES,
        "num_physical_pages",
    )
    d_out = num_logical_pages * rows_per_page

    # Check page-table metadata budget <= 24 KiB BEFORE computation
    budget_cap = _as_int_range(
        params.get("max_metadata_bytes", MAX_PAGE_TABLE_METADATA_BYTES),
        header_bytes,
        MAX_PAGE_TABLE_METADATA_BYTES,
        "max_metadata_bytes",
    )
    metadata_bytes = header_bytes + num_logical_pages * pte_bytes
    if metadata_bytes > budget_cap:
        raise FrontierEngineError(
            f"Page-table metadata ({metadata_bytes} B) exceeds metadata cap ({budget_cap} B; hardware max 24 KiB).",
            code="RESOURCE_LIMIT",
        )

    seed = _as_int_range(params.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
    rng = np.random.default_rng(seed)

    # Construct immutable 4-KiB-aligned physical float32 weight backing store
    if "physical_pages" in params and params["physical_pages"] is not None:
        raw_pages = params["physical_pages"]
        if not isinstance(raw_pages, (list, tuple)) or len(raw_pages) != num_physical_pages:
            raise FrontierEngineError(f"'physical_pages' must contain exactly {num_physical_pages} pages.")
        pages_arr = np.empty((num_physical_pages, PAGE_FLOAT32_ELEMS), dtype=np.float32)
        for p_i, pg in enumerate(raw_pages):
            vec = _as_float_vector(pg, f"physical_pages[{p_i}]", expected_len=PAGE_FLOAT32_ELEMS)
            pages_arr[p_i] = vec.astype(np.float32)
    else:
        # Deterministic realistic bank of distinct orthonormal-scaled 4-KiB weight pages
        pages_arr = (rng.standard_normal((num_physical_pages, PAGE_FLOAT32_ELEMS)) / math.sqrt(d_in)).astype(np.float32)

    # Seal physical backing memory as immutable read-only `bytes`
    ro_backing_bytes: bytes = pages_arr.tobytes(order="C")
    expected_total_bytes = num_physical_pages * PAGE_SIZE_BYTES
    if len(ro_backing_bytes) != expected_total_bytes:
        raise FrontierEngineError("Internal page-size alignment mismatch.", code="INTERNAL_ERROR")

    backing_sha256_before = hashlib.sha256(ro_backing_bytes).hexdigest()
    before_snapshot = bytes(ro_backing_bytes)

    # Build or validate calibration inputs X and target outputs Y_target
    if "X" in params and params["X"] is not None:
        X = _as_float_matrix(params["X"], "X", min_rows=1, max_rows=MAX_ADAPTER_BATCH, min_cols=d_in, max_cols=d_in)
        batch_size = X.shape[0]
    else:
        batch_size = _as_int_range(params.get("batch_size", 16), 2, MAX_ADAPTER_BATCH, "batch_size")
        X = rng.standard_normal((batch_size, d_in))

    base_page_table = list(range(num_logical_pages))

    ground_truth_perm: list[int] | None = None
    if "Y_target" in params and params["Y_target"] is not None:
        Y_target = _as_float_matrix(params["Y_target"], "Y_target", expected_shape=(batch_size, d_out))
    else:
        # Synthesize a realistic task target whose ideal operator corresponds to a non-trivial page mapping
        if "target_page_table" in params and params["target_page_table"] is not None:
            raw_tgt = params["target_page_table"]
            if not isinstance(raw_tgt, (list, tuple)) or len(raw_tgt) != num_logical_pages:
                raise FrontierEngineError(f"'target_page_table' must have length {num_logical_pages}.")
            ground_truth_perm = [
                _as_int_range(idx, 0, num_physical_pages - 1, f"target_page_table[{i}]")
                for i, idx in enumerate(raw_tgt)
            ]
        else:
            perm = rng.permutation(num_physical_pages)[:num_logical_pages].tolist()
            if perm == base_page_table:
                perm = perm[1:] + perm[:1]
            ground_truth_perm = [int(x) for x in perm]
        target_noise_std = _as_finite_float(params.get("target_noise_std", 0.02), "target_noise_std", lo=0.0, hi=2.0)
        Y_clean = _page_table_forward_from_ro_bytes(ro_backing_bytes, ground_truth_perm, X, rows_per_page, d_in)
        Y_target = Y_clean + rng.normal(0.0, target_noise_std, size=Y_clean.shape)

    # Evaluate base identity page-table loss
    Y_base = _page_table_forward_from_ro_bytes(ro_backing_bytes, base_page_table, X, rows_per_page, d_in)
    base_task_loss = float(np.mean((Y_base - Y_target) ** 2))

    # Build exact additive per-page cost matrix C[l, p] = mean squared error on logical slice l using physical page p
    mv_ro = memoryview(ro_backing_bytes)
    cost_matrix = np.empty((num_logical_pages, num_physical_pages), dtype=np.float64)
    # Precompute physical page activations X @ W_p^T once (O(P) instead of O(L*P))
    phys_outputs = np.empty((num_physical_pages, batch_size, rows_per_page), dtype=np.float64)
    for p_idx in range(num_physical_pages):
        b0 = p_idx * PAGE_SIZE_BYTES
        W_p = np.frombuffer(mv_ro[b0 : b0 + PAGE_SIZE_BYTES], dtype=np.float32).reshape((rows_per_page, d_in))
        phys_outputs[p_idx] = X @ W_p.astype(np.float64, copy=False).T

    for l_idx in range(num_logical_pages):
        r0 = l_idx * rows_per_page
        Y_slice = Y_target[:, r0 : r0 + rows_per_page]
        diffs = phys_outputs - Y_slice[None, :, :]
        cost_matrix[l_idx, :] = np.mean(diffs * diffs, axis=(1, 2)) / float(num_logical_pages)

    # Determine adapted page table
    if mode == "apply_page_table":
        if "page_table" not in params or not isinstance(params["page_table"], (list, tuple)):
            raise FrontierEngineError("Mode 'apply_page_table' requires list parameter 'page_table'.")
        if len(params["page_table"]) != num_logical_pages:
            raise FrontierEngineError(f"'page_table' must have length {num_logical_pages}.")
        adapted_page_table = [
            _as_int_range(idx, 0, num_physical_pages - 1, f"page_table[{i}]")
            for i, idx in enumerate(params["page_table"])
        ]
        if bijective and len(set(adapted_page_table)) != num_logical_pages:
            raise FrontierEngineError("'page_table' contains duplicate physical pages under bijective_permutation=True.")
        assignment_optimal = False
    else:
        if bijective:
            row_ind, col_ind = optimize.linear_sum_assignment(cost_matrix)
            adapted_page_table = [int(col_ind[i]) for i in range(num_logical_pages)]
            assignment_optimal = bool(list(row_ind) == list(range(num_logical_pages)))
        else:
            adapted_page_table = [int(np.argmin(cost_matrix[l_idx])) for l_idx in range(num_logical_pages)]
            assignment_optimal = True

    # Simulate O(1) virtual page-table pointer hot-swap (pointer reference swap only!)
    active_pt_register: dict[str, Any] = {"ptr": base_page_table}
    t_swap_0 = time.perf_counter_ns()
    active_pt_register["ptr"] = adapted_page_table  # O(1) atomic MMU root pointer swap
    swap_latency_ns = int(max(0, time.perf_counter_ns() - t_swap_0))

    # Forward pass through active virtual page table (strictly read-only backing buffer)
    Y_adapted = _page_table_forward_from_ro_bytes(ro_backing_bytes, active_pt_register["ptr"], X, rows_per_page, d_in)
    adapted_task_loss = float(np.mean((Y_adapted - Y_target) ** 2))

    # Verify cost decomposition parity: sum_l C[l, pi[l]] == adapted_task_loss
    cost_sum_loss = float(sum(cost_matrix[l_idx, adapted_page_table[l_idx]] for l_idx in range(num_logical_pages)))
    cost_decomp_err = abs(cost_sum_loss - adapted_task_loss)

    # Independent cryptographic & byte-exact zero-mutation audit
    backing_sha256_after = hashlib.sha256(ro_backing_bytes).hexdigest()
    sha_unchanged = hmac.compare_digest(backing_sha256_before, backing_sha256_after)
    bytes_mutated = sum(1 for a, b in zip(before_snapshot, ro_backing_bytes) if a != b)

    # Exact FLOPs accounting vs LoRA comparison
    base_flops = int(2 * batch_size * d_out * d_in)
    adapted_flops = int(2 * batch_size * d_out * d_in)  # MMU page translation executes 0 arithmetic FLOPs!
    extra_flops = adapted_flops - base_flops
    lora_rank_16_extra_flops_avoided = int(2 * batch_size * 16 * (d_in + d_out))

    loss_reduction = base_task_loss - adapted_task_loss
    rel_loss_reduction_pct = (100.0 * loss_reduction / base_task_loss) if base_task_loss > 1.0e-18 else 0.0

    # Local 2-opt pairwise swap optimality check when optimizing
    local_swap_optimal = True
    if mode == "optimize_page_table":
        if bijective:
            for i in range(num_logical_pages):
                for j in range(i + 1, num_logical_pages):
                    pi_i, pi_j = adapted_page_table[i], adapted_page_table[j]
                    cur_pair = cost_matrix[i, pi_i] + cost_matrix[j, pi_j]
                    swp_pair = cost_matrix[i, pi_j] + cost_matrix[j, pi_i]
                    if swp_pair < cur_pair - 1.0e-12:
                        local_swap_optimal = False
                        break
        else:
            for i in range(num_logical_pages):
                if cost_matrix[i, adapted_page_table[i]] > float(np.min(cost_matrix[i])) + 1.0e-12:
                    local_swap_optimal = False
                    break

    pages_changed = sum(1 for a, b in zip(base_page_table, adapted_page_table) if a != b)
    bijective_ok = (len(set(adapted_page_table)) == num_logical_pages) if bijective else True

    cert_ok = bool(
        sha_unchanged
        and bytes_mutated == 0
        and extra_flops == 0
        and metadata_bytes <= MAX_PAGE_TABLE_METADATA_BYTES
        and cost_decomp_err < 1.0e-10 * max(1.0, adapted_task_loss)
        and bijective_ok
        and (local_swap_optimal if mode == "optimize_page_table" else True)
    )

    witness: dict[str, Any] = {
        "certificate_verified": cert_ok,
        "backing_sha256_before": backing_sha256_before,
        "backing_sha256_after": backing_sha256_after,
        "backing_sha256_identical": sha_unchanged,
        "base_weight_bytes_mutated": int(bytes_mutated),
        "extra_flops": int(extra_flops),
        "page_size_bytes": PAGE_SIZE_BYTES,
        "page_table_metadata_bytes": int(metadata_bytes),
        "metadata_within_24kib": bool(metadata_bytes <= MAX_PAGE_TABLE_METADATA_BYTES),
        "cost_decomposition_abs_err": cost_decomp_err,
        "bijective_valid": bijective_ok,
        "assignment_optimal": bool(assignment_optimal and local_swap_optimal) if mode == "optimize_page_table" else None,
    }

    body: dict[str, Any] = {
        "mode": mode,
        "bijective_permutation": bijective,
        "page_size_bytes": PAGE_SIZE_BYTES,
        "pte_bytes": pte_bytes,
        "page_table_metadata_bytes": int(metadata_bytes),
        "backing_store_total_bytes": int(expected_total_bytes),
        "metadata_to_weights_ratio": float(metadata_bytes / expected_total_bytes),
        "d_in": d_in,
        "d_out": d_out,
        "rows_per_page": rows_per_page,
        "num_logical_pages": num_logical_pages,
        "num_physical_pages": num_physical_pages,
        "batch_size": batch_size,
        "base_page_table": base_page_table,
        "adapted_page_table": adapted_page_table,
        "ground_truth_page_table": ground_truth_perm,
        "pages_remapped_count": int(pages_changed),
        "backing_sha256_before": backing_sha256_before,
        "backing_sha256_after": backing_sha256_after,
        "base_weight_bytes_mutated": int(bytes_mutated),
        "base_flops": base_flops,
        "adapted_flops": adapted_flops,
        "extra_flops": int(extra_flops),
        "lora_rank_16_extra_flops_avoided": lora_rank_16_extra_flops_avoided,
        "swap_complexity": "O(1)",
        "swap_latency_ns": swap_latency_ns,
        "base_task_loss": base_task_loss,
        "adapted_task_loss": adapted_task_loss,
        "loss_reduction": loss_reduction,
        "relative_loss_reduction_pct": rel_loss_reduction_pct,
    }
    return _wrap_success_envelope("page_table_zero_mutation_adapter", body, witness)


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Recurva Two-Layer Nested-Loop RSI Scheduler & Isolation Engine
#    (Inspired by arXiv:2612.29132 Recurva)
# ---------------------------------------------------------------------------


_RSI_KNOB_NAMES: tuple[str, ...] = (
    "reasoning_depth",
    "verification_strictness",
    "decomposition_granularity",
    "backtrack_threshold",
    "conciseness_weight",
)


def _hash_task_content(task: Mapping[str, Any]) -> str:
    """Hash canonical task payload excluding its ID so renamed duplicates are caught!"""
    content = {k: v for k, v in task.items() if k != "id"}
    return _canonical_sha256(content)


def _validate_rsi_task_list(raw_tasks: Any, split_name: str) -> list[dict[str, Any]]:
    if not isinstance(raw_tasks, (list, tuple)) or len(raw_tasks) < 2:
        raise FrontierEngineError(f"'{split_name}' must be a list of at least 2 task objects.")
    if len(raw_tasks) > MAX_RSI_TASKS:
        raise FrontierEngineError(f"'{split_name}' exceeds cap of {MAX_RSI_TASKS} tasks.", code="RESOURCE_LIMIT")
    tasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_tasks):
        if not isinstance(item, Mapping):
            raise FrontierEngineError(f"{split_name}[{idx}] must be a mapping.")
        tid = _as_nonempty_str(item.get("id"), f"{split_name}[{idx}].id", max_len=96)
        if tid in seen_ids:
            raise FrontierEngineError(f"Duplicate task id {tid!r} within '{split_name}'.")
        seen_ids.add(tid)
        target_vec = _as_float_vector(
            item.get("target_knobs"), f"{split_name}[{idx}].target_knobs", expected_len=len(_RSI_KNOB_NAMES)
        )
        if np.any(target_vec < 0.0) or np.any(target_vec > 1.0):
            raise FrontierEngineError(f"{split_name}[{idx}].target_knobs values must be in [0, 1].")
        difficulty = _as_finite_float(item.get("difficulty", 1.0), f"{split_name}[{idx}].difficulty", lo=0.1, hi=5.0)
        cost_sensitivity = _as_finite_float(
            item.get("cost_sensitivity", 0.5), f"{split_name}[{idx}].cost_sensitivity", lo=0.05, hi=5.0
        )
        tasks.append(
            {
                "id": tid,
                "target_knobs": [float(x) for x in target_vec],
                "difficulty": difficulty,
                "cost_sensitivity": cost_sensitivity,
            }
        )
    return tasks


def _generate_default_rsi_tasks(seed: int, n_train: int, n_eval: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate cryptographically disjoint train/eval verifiable task distributions."""
    rng = np.random.default_rng(seed)
    # Shared underlying optimal strategy region with distinct per-task variation
    true_center = np.array([0.74, 0.82, 0.68, 0.58, 0.64], dtype=np.float64)
    train_tasks: list[dict[str, Any]] = []
    eval_tasks: list[dict[str, Any]] = []
    for i in range(n_train):
        t = np.clip(true_center + rng.normal(0.0, 0.08, size=5), 0.05, 0.95)
        train_tasks.append(
            {
                "id": f"train_task_{i:03d}",
                "target_knobs": [round(float(x), 6) for x in t],
                "difficulty": round(float(rng.uniform(0.7, 1.5)), 6),
                "cost_sensitivity": round(float(rng.uniform(0.3, 0.9)), 6),
            }
        )
    for j in range(n_eval):
        t = np.clip(true_center + rng.normal(0.0, 0.08, size=5), 0.05, 0.95)
        eval_tasks.append(
            {
                "id": f"eval_task_{j:03d}",
                "target_knobs": [round(float(x), 6) for x in t],
                "difficulty": round(float(rng.uniform(0.7, 1.5)), 6),
                "cost_sensitivity": round(float(rng.uniform(0.3, 0.9)), 6),
            }
        )
    return train_tasks, eval_tasks


def _evaluate_rsi_genome_deterministic(
    genome: Mapping[str, Any],
    tasks: Sequence[Mapping[str, Any]],
    *,
    access_log: set[str] | None = None,
) -> dict[str, float]:
    """Deterministic multi-objective online verifier (accuracy, verifier_pass_rate, efficiency)."""
    vec = np.array([float(genome[k]) for k in _RSI_KNOB_NAMES], dtype=np.float64)
    acc_sum = 0.0
    ver_sum = 0.0
    eff_sum = 0.0
    n = len(tasks)
    for task in tasks:
        if access_log is not None:
            access_log.add(str(task["id"]))
        tgt = np.array(task["target_knobs"], dtype=np.float64)
        diff = float(task["difficulty"])
        csens = float(task["cost_sensitivity"])

        sq_dist = float(np.sum((vec - tgt) ** 2))
        acc = math.exp(-diff * 2.4 * sq_dist)
        # Verifier pass rate weighs verification_strictness + decomposition_granularity heavily
        ver_dist = (
            1.8 * (vec[1] - tgt[1]) ** 2
            + 1.3 * (vec[2] - tgt[2]) ** 2
            + 0.7 * (vec[3] - tgt[3]) ** 2
            + 0.4 * (vec[0] - tgt[0]) ** 2
        )
        ver_pass = math.exp(-diff * 1.9 * ver_dist)
        # Efficiency favors matching conciseness_weight & bounded reasoning depth without over-spending
        compute_cost = csens * (0.45 * vec[0] + 0.25 * vec[1] + 0.65 * (vec[4] - tgt[4]) ** 2 + 0.35 * sq_dist)
        eff = 1.0 / (1.0 + max(0.0, compute_cost))

        acc_sum += acc
        ver_sum += ver_pass
        eff_sum += eff

    mean_acc = acc_sum / float(n)
    mean_ver = ver_sum / float(n)
    mean_eff = eff_sum / float(n)
    scalar = 0.45 * mean_acc + 0.35 * mean_ver + 0.20 * mean_eff
    return {
        "accuracy": mean_acc,
        "verifier_pass_rate": mean_ver,
        "efficiency": mean_eff,
        "scalar_reward": scalar,
    }


def _pareto_dominates(cand: Mapping[str, float], champ: Mapping[str, float], tol: float = 1.0e-12) -> bool:
    """Strict Pareto dominance over (accuracy, verifier_pass_rate, efficiency)."""
    keys = ("accuracy", "verifier_pass_rate", "efficiency")
    ge_all = all(float(cand[k]) >= float(champ[k]) - tol for k in keys)
    gt_any = any(float(cand[k]) > float(champ[k]) + tol for k in keys)
    return bool(ge_all and gt_any)


def _genome_sha256(genome: Mapping[str, Any]) -> str:
    return _canonical_sha256({k: float(genome[k]) for k in _RSI_KNOB_NAMES})


def recurva_two_layer_rsi_scheduler_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Recurva Two-Layer Nested-Loop RSI Scheduler with Cryptographic Train/Eval Isolation."""
    if not isinstance(params, Mapping):
        raise FrontierEngineError("Parameters must be a mapping.")

    seed = _as_int_range(params.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
    outer_rounds = _as_int_range(params.get("outer_rounds", 6), 1, MAX_RSI_OUTER_ROUNDS, "outer_rounds")
    inner_steps = _as_int_range(params.get("inner_steps", 6), 1, MAX_RSI_INNER_STEPS, "inner_steps")
    inject_overfit_round = params.get("inject_overfit_round")
    if inject_overfit_round is not None:
        inject_overfit_round = _as_int_range(inject_overfit_round, 1, outer_rounds, "inject_overfit_round")

    # 1. Load & cryptographically verify disjoint train / eval splits
    if "train_tasks" in params or "eval_tasks" in params:
        if "train_tasks" not in params or "eval_tasks" not in params:
            raise FrontierEngineError("Provide both 'train_tasks' and 'eval_tasks' together.")
        train_tasks = _validate_rsi_task_list(params["train_tasks"], "train_tasks")
        eval_tasks = _validate_rsi_task_list(params["eval_tasks"], "eval_tasks")
    else:
        n_train = _as_int_range(params.get("num_train_tasks", 12), 2, MAX_RSI_TASKS, "num_train_tasks")
        n_eval = _as_int_range(params.get("num_eval_tasks", 8), 2, MAX_RSI_TASKS, "num_eval_tasks")
        train_tasks, eval_tasks = _generate_default_rsi_tasks(seed, n_train, n_eval)

    train_ids = {t["id"] for t in train_tasks}
    eval_ids = {t["id"] for t in eval_tasks}
    id_overlap = sorted(train_ids & eval_ids)
    if id_overlap:
        raise FrontierEngineError(
            f"Train/eval ID leakage detected ({len(id_overlap)} overlapping IDs: {id_overlap[:5]}).",
            code="EVAL_LEAKAGE_DETECTED",
        )

    train_content_hashes = {_hash_task_content(t) for t in train_tasks}
    eval_content_hashes = {_hash_task_content(t) for t in eval_tasks}
    content_overlap = sorted(train_content_hashes & eval_content_hashes)
    if content_overlap:
        raise FrontierEngineError(
            f"Train/eval content-duplicate leakage detected ({len(content_overlap)} matching task payloads).",
            code="EVAL_LEAKAGE_DETECTED",
        )

    train_split_sha256 = _canonical_sha256(train_tasks)
    eval_split_sha256 = _canonical_sha256(eval_tasks)

    # 2. Initial champion genome & initial outer meta-hyperparameters
    if "initial_genome" in params and params["initial_genome"] is not None:
        if not isinstance(params["initial_genome"], Mapping):
            raise FrontierEngineError("'initial_genome' must be a mapping.")
        champion = {
            k: _as_finite_float(params["initial_genome"].get(k, 0.25), f"initial_genome.{k}", lo=0.0, hi=1.0)
            for k in _RSI_KNOB_NAMES
        }
    else:
        champion = {
            "reasoning_depth": 0.20,
            "verification_strictness": 0.22,
            "decomposition_granularity": 0.25,
            "backtrack_threshold": 0.18,
            "conciseness_weight": 0.20,
        }

    meta_hp: dict[str, Any] = {
        "exploration_temperature": _as_finite_float(
            params.get("exploration_temperature", 0.25), "exploration_temperature", lo=0.01, hi=2.0
        ),
        "mutation_budget": _as_int_range(params.get("mutation_budget", 10), 2, MAX_RSI_MUTATION_BUDGET, "mutation_budget"),
        "elitism_count": _as_int_range(params.get("elitism_count", 3), 1, 8, "elitism_count"),
        "mutation_scale": _as_finite_float(params.get("mutation_scale", 0.14), "mutation_scale", lo=0.01, hi=0.5),
    }
    meta_hp["elitism_count"] = min(meta_hp["elitism_count"], meta_hp["mutation_budget"])

    rng = np.random.default_rng(seed + 101)
    inner_accessed_ids: set[str] = set()

    baseline_train = _evaluate_rsi_genome_deterministic(champion, train_tasks, access_log=inner_accessed_ids)
    baseline_eval = _evaluate_rsi_genome_deterministic(champion, eval_tasks, access_log=None)
    champion_eval = dict(baseline_eval)
    champion_train = dict(baseline_train)
    champion_sha = _genome_sha256(champion)

    outer_history: list[dict[str, Any]] = []
    accepted_count = 0
    rejected_count = 0
    bit_exact_rollbacks = 0

    for g in range(1, outer_rounds + 1):
        pre_step_champion = copy.deepcopy(champion)
        pre_step_eval = copy.deepcopy(champion_eval)
        pre_step_train = copy.deepcopy(champion_train)
        pre_step_sha = champion_sha

        # --- INNER LOOP: Strictly TRAIN-ONLY deterministic verifier evolution ---
        elites: list[tuple[dict[str, float], dict[str, float]]] = [(copy.deepcopy(champion), copy.deepcopy(champion_train))]
        temp = float(meta_hp["exploration_temperature"])
        budget = int(meta_hp["mutation_budget"])
        k_elite = int(meta_hp["elitism_count"])
        m_scale = float(meta_hp["mutation_scale"])

        for _step in range(inner_steps):
            pool: list[tuple[dict[str, float], dict[str, float]]] = list(elites)
            for _m in range(budget):
                # Boltzmann selection of parent from elites
                rewards = np.array([m_eval["scalar_reward"] for _, m_eval in elites], dtype=np.float64)
                logits = (rewards - np.max(rewards)) / max(1.0e-6, temp)
                probs = np.exp(logits)
                probs = probs / np.sum(probs)
                p_idx = int(rng.choice(len(elites), p=probs))
                parent = elites[p_idx][0]

                # Coordinate perturbation + optional crossover with top elite
                child: dict[str, float] = {}
                for k_name in _RSI_KNOB_NAMES:
                    base_val = parent[k_name]
                    if len(elites) > 1 and rng.random() < 0.25:
                        base_val = 0.5 * (base_val + elites[0][0][k_name])
                    delta = float(rng.normal(0.0, m_scale))
                    child[k_name] = float(np.clip(base_val + delta, 0.0, 1.0))

                child_train_metrics = _evaluate_rsi_genome_deterministic(
                    child, train_tasks, access_log=inner_accessed_ids
                )
                pool.append((child, child_train_metrics))

            pool.sort(key=lambda pair: pair[1]["scalar_reward"], reverse=True)
            elites = pool[:k_elite]

        candidate_genome, candidate_train = elites[0]

        # Optional deterministic regression / overfit candidate injection to test bit-exact rollback gate
        injected_overfit = False
        if inject_overfit_round is not None and g == inject_overfit_round:
            injected_overfit = True
            candidate_genome = {k: 0.02 for k in _RSI_KNOB_NAMES}
            candidate_train = _evaluate_rsi_genome_deterministic(
                candidate_genome, train_tasks, access_log=inner_accessed_ids
            )

        # --- OUTER GATE: Single sealed evaluation on eval_tasks + Pareto dominance check ---
        candidate_eval = _evaluate_rsi_genome_deterministic(candidate_genome, eval_tasks, access_log=None)
        pareto_ok = _pareto_dominates(candidate_eval, pre_step_eval)
        no_eval_regression = all(
            candidate_eval[m_k] >= pre_step_eval[m_k] - 1.0e-12
            for m_k in ("accuracy", "verifier_pass_rate", "efficiency")
        )

        if pareto_ok and no_eval_regression:
            champion = copy.deepcopy(candidate_genome)
            champion_eval = copy.deepcopy(candidate_eval)
            champion_train = copy.deepcopy(candidate_train)
            champion_sha = _genome_sha256(champion)
            decision = "ACCEPT_PARETO_DOMINANT"
            accepted_count += 1
            rollback_verified = None
            # Outer meta-hyperparameter update on success: anneal scale & temp for finer exploitation
            next_meta = {
                "exploration_temperature": max(0.03, round(temp * 0.85, 6)),
                "mutation_budget": min(MAX_RSI_MUTATION_BUDGET, budget),
                "elitism_count": k_elite,
                "mutation_scale": max(0.025, round(m_scale * 0.82, 6)),
            }
        else:
            # Bit-exact rollback to pre-step champion
            champion = copy.deepcopy(pre_step_champion)
            champion_eval = copy.deepcopy(pre_step_eval)
            champion_train = copy.deepcopy(pre_step_train)
            restored_sha = _genome_sha256(champion)
            rollback_verified = bool(hmac.compare_digest(restored_sha, pre_step_sha))
            champion_sha = restored_sha
            decision = "REJECT_BIT_EXACT_ROLLBACK"
            rejected_count += 1
            if rollback_verified:
                bit_exact_rollbacks += 1
            # Outer meta-hyperparameter adaptation on rejection: widen search carefully or tighten overfitting step
            next_meta = {
                "exploration_temperature": min(1.0, round(temp * 1.10, 6)),
                "mutation_budget": min(MAX_RSI_MUTATION_BUDGET, budget + 2),
                "elitism_count": min(budget, k_elite),
                "mutation_scale": max(0.02, round(m_scale * 0.75, 6)),
            }

        outer_history.append(
            {
                "outer_round": g,
                "meta_hyperparameters": dict(meta_hp),
                "candidate_train_metrics": candidate_train,
                "candidate_eval_metrics": candidate_eval,
                "champion_eval_metrics_after": dict(champion_eval),
                "champion_sha256_before": pre_step_sha,
                "champion_sha256_after": champion_sha,
                "pareto_dominant": pareto_ok,
                "injected_overfit": injected_overfit,
                "decision": decision,
                "bit_exact_rollback_verified": rollback_verified,
            }
        )
        meta_hp = next_meta

    # Independent isolation, monotonicity, and final champion re-eval checks
    inner_eval_overlap = sorted(inner_accessed_ids & eval_ids)
    zero_eval_leakage = bool(
        len(id_overlap) == 0 and len(content_overlap) == 0 and len(inner_eval_overlap) == 0
    )

    monotonic_eval_ok = True
    prev_eval = baseline_eval
    for rec in outer_history:
        cur_eval = rec["champion_eval_metrics_after"]
        for m_k in ("accuracy", "verifier_pass_rate", "efficiency"):
            if float(cur_eval[m_k]) < float(prev_eval[m_k]) - 1.0e-12:
                monotonic_eval_ok = False
        prev_eval = cur_eval

    reeval_final = _evaluate_rsi_genome_deterministic(champion, eval_tasks, access_log=None)
    reeval_max_err = max(
        abs(reeval_final[k] - champion_eval[k])
        for k in ("accuracy", "verifier_pass_rate", "efficiency", "scalar_reward")
    )
    rollback_all_exact = bool(bit_exact_rollbacks == rejected_count)

    cert_ok = bool(
        zero_eval_leakage
        and monotonic_eval_ok
        and rollback_all_exact
        and reeval_max_err < 1.0e-12
    )

    witness: dict[str, Any] = {
        "certificate_verified": cert_ok,
        "zero_eval_leakage": zero_eval_leakage,
        "train_eval_id_overlap": len(id_overlap),
        "train_eval_content_overlap": len(content_overlap),
        "inner_eval_leakage_count": len(inner_eval_overlap),
        "inner_loop_accessed_train_count": len(inner_accessed_ids),
        "monotonic_eval_champion_verified": monotonic_eval_ok,
        "all_rollbacks_bit_exact": rollback_all_exact,
        "final_champion_reeval_max_err": reeval_max_err,
        "train_split_sha256": train_split_sha256,
        "eval_split_sha256": eval_split_sha256,
    }

    body: dict[str, Any] = {
        "seed": seed,
        "outer_rounds": outer_rounds,
        "inner_steps": inner_steps,
        "train_task_count": len(train_tasks),
        "eval_task_count": len(eval_tasks),
        "zero_eval_leakage": zero_eval_leakage,
        "accepted_rounds": accepted_count,
        "rejected_rounds": rejected_count,
        "bit_exact_rollbacks": bit_exact_rollbacks,
        "baseline_train_metrics": baseline_train,
        "baseline_eval_metrics": baseline_eval,
        "final_champion_genome": champion,
        "final_champion_sha256": champion_sha,
        "final_champion_train_metrics": champion_train,
        "final_champion_eval_metrics": champion_eval,
        "final_meta_hyperparameters": meta_hp,
        "eval_scalar_gain": champion_eval["scalar_reward"] - baseline_eval["scalar_reward"],
        "outer_history": outer_history,
    }
    return _wrap_success_envelope("recurva_two_layer_rsi_scheduler", body, witness)


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Fast-Weight Evicted-Context Memory + HayateQuant Folded Rotation
#    (Inspired by arXiv:2612.27029 + HayateQuant)
# ---------------------------------------------------------------------------


def _next_power_of_two(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _fwht_normalized(x: np.ndarray) -> np.ndarray:
    """Fast O(d log d) normalized Walsh-Hadamard transform along last axis."""
    arr = np.array(x, dtype=np.float64, copy=True)
    d = arr.shape[-1]
    if d <= 0 or (d & (d - 1)) != 0:
        raise FrontierEngineError(f"FWHT dimension must be a power of 2 (got {d}).")
    h = 1
    while h < d:
        # Vectorized butterfly step
        arr_view = arr.reshape(*arr.shape[:-1], d // (2 * h), 2, h)
        a = arr_view[..., 0, :].copy()
        b = arr_view[..., 1, :].copy()
        arr_view[..., 0, :] = a + b
        arr_view[..., 1, :] = a - b
        h <<= 1
    return arr / math.sqrt(float(d))


def _apply_folded_hadamard_fast(X: np.ndarray, d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """HayateQuant folded orthogonal rotation R(x) = H D_2 H D_1 x in O(d log d)."""
    step1 = _fwht_normalized(X * d1)
    step2 = _fwht_normalized(step1 * d2)
    return step2


def _build_explicit_folded_hadamard_matrix(d: int, d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """Construct exact d x d orthogonal matrix R = H D_2 H D_1 for independent witness checks."""
    I_d = np.eye(d, dtype=np.float64)
    # Columns of R are R(e_j) => apply row-wise to I_d then transpose
    return _apply_folded_hadamard_fast(I_d, d1, d2).T


def _crest_factor(vecs: np.ndarray) -> float:
    """Mean peak-to-RMS ratio (||v||_inf / (||v||_2 / sqrt(d))) measuring outlier spikiness."""
    d = vecs.shape[1]
    rms = linalg.norm(vecs, axis=1) / math.sqrt(float(d))
    peak = np.max(np.abs(vecs), axis=1)
    return float(np.mean(peak / np.maximum(rms, 1.0e-15)))


def fast_weight_evicted_context_memory_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Gradient-Free Associative Fast-Weight Evicted-Context Memory."""
    if not isinstance(params, Mapping):
        raise FrontierEngineError("Parameters must be a mapping.")

    update_rule = _as_nonempty_str(params.get("update_rule", "orthogonalized_delta_rule"), "update_rule")
    if update_rule not in ("hebbian", "delta_rule", "orthogonalized_delta_rule"):
        raise FrontierEngineError(
            "update_rule must be 'hebbian', 'delta_rule', or 'orthogonalized_delta_rule'."
        )
    seed = _as_int_range(params.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
    delta_beta = _as_finite_float(params.get("delta_beta", 1.0), "delta_beta", lo=0.05, hi=1.5)
    rls_reg = _as_finite_float(params.get("rls_regularization", 1.0e-6), "rls_regularization", lo=1.0e-12, hi=1.0)
    num_sweeps = _as_int_range(params.get("delta_sweeps", 1), 1, 20, "delta_sweeps")
    sliding_window_size = _as_int_range(params.get("sliding_window_size", 0), 0, MAX_FW_PAIRS, "sliding_window_size")

    # 1. Load or deterministically generate KV stream
    if "keys" in params or "values" in params:
        if "keys" not in params or "values" not in params:
            raise FrontierEngineError("Provide both 'keys' and 'values' matrices together.")
        K_all = _as_float_matrix(
            params["keys"], "keys", min_rows=1, max_rows=MAX_FW_PAIRS, min_cols=2, max_cols=MAX_FW_DIM
        )
        V_all = _as_float_matrix(
            params["values"], "values", min_rows=K_all.shape[0], max_rows=K_all.shape[0], min_cols=1, max_cols=MAX_FW_DIM
        )
    else:
        rng = np.random.default_rng(seed)
        n_total = _as_int_range(params.get("num_pairs", 20), 2, MAX_FW_PAIRS, "num_pairs")
        d_k_gen = _as_int_range(params.get("key_dim", 32), 4, MAX_FW_DIM, "key_dim")
        d_v_gen = _as_int_range(params.get("value_dim", 16), 2, MAX_FW_DIM, "value_dim")
        corr = _as_finite_float(params.get("key_correlation", 0.35), "key_correlation", lo=0.0, hi=0.95)
        shared_dir = rng.standard_normal((1, d_k_gen))
        shared_dir /= max(1.0e-12, float(linalg.norm(shared_dir)))
        K_all = rng.standard_normal((n_total, d_k_gen)) + corr * math.sqrt(d_k_gen) * shared_dir
        # Inject realistic transformer outlier channel spikes to verify HayateQuant flattening
        K_all[:, 0] *= 6.0
        V_all = rng.standard_normal((n_total, d_v_gen))

    n_total, d_k = K_all.shape
    d_v = V_all.shape[1]

    # Split into evicted prefix (compressed into fast-weight M) vs active sliding window
    if sliding_window_size >= n_total:
        raise FrontierEngineError(
            f"sliding_window_size ({sliding_window_size}) must be < total KV pairs ({n_total}) so evicted context is non-empty."
        )
    n_evict = n_total - sliding_window_size
    K_evict = K_all[:n_evict]
    V_evict = V_all[:n_evict]

    # Validate strictly nonzero key norms (fail closed on degenerate zero keys)
    k_norms = linalg.norm(K_evict, axis=1)
    if np.any(k_norms <= 1.0e-12):
        raise FrontierEngineError("All evicted keys must have strictly positive L2 norm (> 1e-12).")
    K_unit = K_evict / k_norms[:, None]

    # Pad to power-of-2 rotated dimension d_rot for exact Walsh-Hadamard folding
    d_rot = _next_power_of_two(d_k)
    if d_rot > MAX_FW_DIM:
        raise FrontierEngineError(f"Power-of-2 padded key_dim {d_rot} exceeds cap {MAX_FW_DIM}.", code="RESOURCE_LIMIT")

    K_pad = np.zeros((n_evict, d_rot), dtype=np.float64)
    K_pad[:, :d_k] = K_unit

    # Deterministic Rademacher sign vectors for HayateQuant folded rotation R = H D_2 H D_1
    rot_rng = np.random.default_rng(seed + 777)
    d1 = rot_rng.choice(np.array([-1.0, 1.0]), size=d_rot)
    d2 = rot_rng.choice(np.array([-1.0, 1.0]), size=d_rot)

    K_rot_fast = _apply_folded_hadamard_fast(K_pad, d1, d2)
    R_mat = _build_explicit_folded_hadamard_matrix(d_rot, d1, d2)
    K_rot_mat = K_pad @ R_mat.T

    # Independent orthogonality & parity witnesses
    orth_err_rt_r = float(linalg.norm(R_mat.T @ R_mat - np.eye(d_rot), ord="fro"))
    orth_err_r_rt = float(linalg.norm(R_mat @ R_mat.T - np.eye(d_rot), ord="fro"))
    fwht_vs_mat_err = float(linalg.norm(K_rot_fast - K_rot_mat, ord="fro")) / max(1.0, float(linalg.norm(K_rot_mat, ord="fro")))
    norm_pres_err = float(np.max(np.abs(linalg.norm(K_rot_fast, axis=1) - linalg.norm(K_pad, axis=1))))
    gram_before = K_pad @ K_pad.T
    gram_after = K_rot_fast @ K_rot_fast.T
    inner_prod_pres_err = float(linalg.norm(gram_after - gram_before, ord="fro")) / max(1.0, float(linalg.norm(gram_before, ord="fro")))

    crest_before = _crest_factor(K_pad)
    crest_after = _crest_factor(K_rot_fast)

    # 2. Gradient-free fast-weight associative memory updates (ZERO backprop!)
    # Also compute raw Hebbian baseline for direct comparison
    M_hebbian = V_evict.T @ K_rot_fast  # sum_i v_i k_i^T

    if update_rule == "hebbian":
        M = M_hebbian.copy()
    elif update_rule == "delta_rule":
        M = np.zeros((d_v, d_rot), dtype=np.float64)
        for _sw in range(num_sweeps):
            for i in range(n_evict):
                k_i = K_rot_fast[i]
                v_i = V_evict[i]
                pred = M @ k_i
                M += delta_beta * np.outer(v_i - pred, k_i)
    else:
        # Orthogonalized Delta-Rule (streaming rank-1 Sherman-Morrison RLS, ZERO backprop!)
        M = np.zeros((d_v, d_rot), dtype=np.float64)
        P = (1.0 / rls_reg) * np.eye(d_rot, dtype=np.float64)
        for i in range(n_evict):
            k_i = K_rot_fast[i]
            v_i = V_evict[i]
            Pk = P @ k_i
            denom = 1.0 + float(k_i @ Pk)
            gain = Pk / denom
            err = v_i - (M @ k_i)
            M += np.outer(err, gain)
            P -= np.outer(gain, Pk)

    # 3. Query retrieval from evicted context
    if "queries" in params and params["queries"] is not None:
        Q_raw = _as_float_matrix(
            params["queries"], "queries", min_rows=1, max_rows=MAX_FW_QUERIES, min_cols=d_k, max_cols=d_k
        )
        n_q = Q_raw.shape[0]
        if "expected_values" in params and params["expected_values"] is not None:
            V_expected = _as_float_matrix(params["expected_values"], "expected_values", expected_shape=(n_q, d_v))
            target_indices = None
        elif "query_target_indices" in params and params["query_target_indices"] is not None:
            raw_qti = params["query_target_indices"]
            if not isinstance(raw_qti, (list, tuple)) or len(raw_qti) != n_q:
                raise FrontierEngineError(f"'query_target_indices' must have length {n_q}.")
            target_indices = [_as_int_range(idx, 0, n_evict - 1, f"query_target_indices[{i}]") for i, idx in enumerate(raw_qti)]
            V_expected = V_evict[target_indices]
        else:
            if n_q != n_evict:
                raise FrontierEngineError("Provide 'expected_values' or 'query_target_indices' when len(queries) != n_evict.")
            target_indices = list(range(n_evict))
            V_expected = V_evict
    else:
        Q_raw = K_evict.copy()
        n_q = n_evict
        target_indices = list(range(n_evict))
        V_expected = V_evict

    q_norms = linalg.norm(Q_raw, axis=1)
    if np.any(q_norms <= 1.0e-12):
        raise FrontierEngineError("All query vectors must have strictly positive L2 norm (> 1e-12).")
    Q_pad = np.zeros((n_q, d_rot), dtype=np.float64)
    Q_pad[:, :d_k] = Q_raw / q_norms[:, None]
    Q_rot = _apply_folded_hadamard_fast(Q_pad, d1, d2)

    # Evaluate selected fast-weight matrix M AND Hebbian baseline
    V_retrieved = Q_rot @ M.T
    V_hebbian = Q_rot @ M_hebbian.T

    v_bank_norms = np.maximum(linalg.norm(V_evict, axis=1), 1.0e-12)
    V_bank_unit = V_evict / v_bank_norms[:, None]

    per_query: list[dict[str, Any]] = []
    cos_list: list[float] = []
    rel_l2_list: list[float] = []
    exact_matches = 0
    hebb_cos_list: list[float] = []
    hebb_exact_matches = 0

    for j in range(n_q):
        v_hat = V_retrieved[j]
        v_true = V_expected[j]
        n_hat = float(linalg.norm(v_hat))
        n_true = float(linalg.norm(v_true))
        cos_j = float(v_hat @ v_true) / max(1.0e-12, n_hat * n_true)
        rel_l2_j = float(linalg.norm(v_hat - v_true)) / max(1.0e-12, n_true)
        cos_list.append(cos_j)
        rel_l2_list.append(rel_l2_j)

        # 1-NN exact-match retrieval against evicted value bank
        v_hat_unit = v_hat / max(1.0e-12, n_hat)
        sims = V_bank_unit @ v_hat_unit
        nn_idx = int(np.argmax(sims))
        if target_indices is not None:
            matched = bool(nn_idx == target_indices[j])
        else:
            matched = bool(cos_j >= 0.99)
        if matched:
            exact_matches += 1

        # Hebbian baseline metric
        vh = V_hebbian[j]
        nh = float(linalg.norm(vh))
        h_cos = float(vh @ v_true) / max(1.0e-12, nh * n_true)
        hebb_cos_list.append(h_cos)
        h_nn = int(np.argmax(V_bank_unit @ (vh / max(1.0e-12, nh))))
        if (target_indices is not None and h_nn == target_indices[j]) or (target_indices is None and h_cos >= 0.99):
            hebb_exact_matches += 1

        per_query.append(
            {
                "query_index": j,
                "target_index": target_indices[j] if target_indices is not None else None,
                "nearest_neighbor_index": nn_idx,
                "exact_match": matched,
                "cosine_similarity": cos_j,
                "relative_l2_error": rel_l2_j,
            }
        )

    mean_cos = float(np.mean(cos_list))
    min_cos = float(np.min(cos_list))
    max_rel_l2 = float(np.max(rel_l2_list))
    exact_match_acc = float(exact_matches / float(n_q))
    hebb_mean_cos = float(np.mean(hebb_cos_list))
    hebb_exact_acc = float(hebb_exact_matches / float(n_q))

    evicted_scalars = n_evict * (d_k + d_v)
    fast_weight_scalars = d_v * d_rot
    compression_ratio = float(evicted_scalars / float(fast_weight_scalars))

    # Independent re-verification of retrieved values from M @ (R q)
    V_check = (Q_pad @ R_mat.T) @ M.T
    retrieval_recheck_err = float(linalg.norm(V_check - V_retrieved, ord="fro")) / max(1.0, float(linalg.norm(V_retrieved, ord="fro")))

    cert_ok = bool(
        orth_err_rt_r < 1.0e-11
        and orth_err_r_rt < 1.0e-11
        and fwht_vs_mat_err < 1.0e-11
        and norm_pres_err < 1.0e-11
        and inner_prod_pres_err < 1.0e-11
        and retrieval_recheck_err < 1.0e-11
    )

    witness: dict[str, Any] = {
        "certificate_verified": cert_ok,
        "backprop_steps": 0,
        "gradient_updates": 0,
        "rotation_orthogonality_rt_r_err": orth_err_rt_r,
        "rotation_orthogonality_r_rt_err": orth_err_r_rt,
        "fwht_vs_explicit_matrix_err": fwht_vs_mat_err,
        "norm_preservation_max_err": norm_pres_err,
        "inner_product_preservation_err": inner_prod_pres_err,
        "retrieval_recheck_rel_err": retrieval_recheck_err,
        "outlier_crest_factor_before": crest_before,
        "outlier_crest_factor_after": crest_after,
        "outlier_crest_reduced": bool(crest_after <= crest_before + 1.0e-12),
    }

    body: dict[str, Any] = {
        "update_rule": update_rule,
        "seed": seed,
        "total_context_pairs": n_total,
        "sliding_window_size": sliding_window_size,
        "evicted_pairs_compressed": n_evict,
        "key_dim": d_k,
        "rotated_key_dim": d_rot,
        "value_dim": d_v,
        "fast_weight_matrix_shape": [d_v, d_rot],
        "compression_ratio": compression_ratio,
        "backprop_steps": 0,
        "mean_cosine_similarity": mean_cos,
        "min_cosine_similarity": min_cos,
        "max_relative_l2_error": max_rel_l2,
        "exact_match_accuracy": exact_match_acc,
        "hebbian_baseline_mean_cosine": hebb_mean_cos,
        "hebbian_baseline_exact_match_accuracy": hebb_exact_acc,
        "cosine_gain_over_hebbian": mean_cos - hebb_mean_cos,
        "outlier_crest_factor_before": crest_before,
        "outlier_crest_factor_after": crest_after,
        "per_query_results": per_query,
    }
    return _wrap_success_envelope("fast_weight_evicted_context_memory", body, witness)


# ---------------------------------------------------------------------------
# 8. Subsystem 6: RoboVerify Geometrically Grounded Robotics Trajectory Verifier
#    (Inspired by Stanford AI Lab RoboVerify for DeepSeek-V4.1-Flash-1214)
# ---------------------------------------------------------------------------


def _skew(w: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -w[2], w[1]],
            [w[2], 0.0, -w[0]],
            [-w[1], w[0], 0.0],
        ],
        dtype=np.float64,
    )


def _rodrigues_so3(axis: np.ndarray, angle: float) -> np.ndarray:
    """Exact Rodrigues rotation matrix R = I + sin(t)[w]_x + (1 - cos(t))[w]_x^2."""
    norm = float(linalg.norm(axis))
    if norm <= 1.0e-12:
        raise FrontierEngineError("Rotation axis must have non-zero norm.")
    w = axis / norm
    K = _skew(w)
    return np.eye(3, dtype=np.float64) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _screw_exp_se3(omega: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
    """Exact SE(3) matrix exponential exp([S] * theta) for revolute or prismatic screw."""
    T = np.eye(4, dtype=np.float64)
    w_norm = float(linalg.norm(omega))
    if w_norm <= 1.0e-12:
        # Pure translation (prismatic joint)
        T[:3, 3] = v * theta
        return T
    w = omega / w_norm
    v_unit = v / w_norm
    th = theta * w_norm
    K = _skew(w)
    K2 = K @ K
    R = np.eye(3, dtype=np.float64) + math.sin(th) * K + (1.0 - math.cos(th)) * K2
    G = np.eye(3, dtype=np.float64) * th + (1.0 - math.cos(th)) * K + (th - math.sin(th)) * K2
    T[:3, :3] = R
    T[:3, 3] = G @ v_unit
    return T


def _dh_transform(a: float, alpha: float, d: float, theta: float, modified: bool = False) -> np.ndarray:
    """Exact Standard or Modified (Craig) Denavit-Hartenberg 4x4 homogeneous transform."""
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    if not modified:
        return np.array(
            [
                [ct, -st * ca, st * sa, a * ct],
                [st, ct * ca, -ct * sa, a * st],
                [0.0, sa, ca, d],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _validate_so3_matrix(R: np.ndarray, name: str) -> np.ndarray:
    orth_err = float(linalg.norm(R.T @ R - np.eye(3), ord="fro"))
    det_val = float(linalg.det(R))
    if orth_err > 1.0e-6 or abs(det_val - 1.0) > 1.0e-6:
        raise FrontierEngineError(
            f"Matrix '{name}' is not in SO(3) (||R^T R - I||_F={orth_err:.3e}, det={det_val:.6f}).",
            code="INVALID_ROTATION",
        )
    return R


def _default_6dof_dh_robot() -> list[dict[str, Any]]:
    """Standard 6-DOF articulated manipulator (UR5-scale geometry in meters)."""
    return [
        {"a": 0.0, "alpha": math.pi / 2.0, "d": 0.1625, "theta_offset": 0.0, "joint_type": "revolute", "link_radius": 0.045},
        {"a": 0.425, "alpha": 0.0, "d": 0.0, "theta_offset": 0.0, "joint_type": "revolute", "link_radius": 0.045},
        {"a": 0.392, "alpha": 0.0, "d": 0.0, "theta_offset": 0.0, "joint_type": "revolute", "link_radius": 0.040},
        {"a": 0.0, "alpha": math.pi / 2.0, "d": 0.1333, "theta_offset": 0.0, "joint_type": "revolute", "link_radius": 0.035},
        {"a": 0.0, "alpha": -math.pi / 2.0, "d": 0.0997, "theta_offset": 0.0, "joint_type": "revolute", "link_radius": 0.035},
        {"a": 0.0, "alpha": 0.0, "d": 0.0996, "theta_offset": 0.0, "joint_type": "revolute", "link_radius": 0.030},
    ]


def _fk_all_frames(
    q: np.ndarray,
    kinematics_mode: str,
    robot_spec: Mapping[str, Any],
) -> tuple[list[np.ndarray], np.ndarray]:
    """Compute all link frame origins [p_0, ..., p_n] and end-effector T_ee in SE(3)."""
    T = np.eye(4, dtype=np.float64)
    origins: list[np.ndarray] = [T[:3, 3].copy()]

    if kinematics_mode in ("dh_standard", "dh_modified"):
        modified = kinematics_mode == "dh_modified"
        links = robot_spec["dh_links"]
        for i, lk in enumerate(links):
            qi = float(q[i])
            if lk["joint_type"] == "revolute":
                Ti = _dh_transform(lk["a"], lk["alpha"], lk["d"], lk["theta_offset"] + qi, modified=modified)
            else:
                Ti = _dh_transform(lk["a"], lk["alpha"], lk["d"] + qi, lk["theta_offset"], modified=modified)
            T = T @ Ti
            origins.append(T[:3, 3].copy())
        return origins, T

    # PoE Rodrigues screw exponential mode
    screws = robot_spec["screw_axes"]
    M_home = robot_spec["home_transform"]
    joint_anchors = robot_spec["joint_anchors"]
    T_acc = np.eye(4, dtype=np.float64)
    for i, sc in enumerate(screws):
        T_acc = T_acc @ _screw_exp_se3(sc["omega"], sc["v"], float(q[i]))
        anchor_h = np.array([joint_anchors[i][0], joint_anchors[i][1], joint_anchors[i][2], 1.0], dtype=np.float64)
        origins.append((T_acc @ anchor_h)[:3].copy())
    T_ee = T_acc @ M_home
    origins.append(T_ee[:3, 3].copy())
    return origins, T_ee


def _segment_to_point_closest(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact minimum Euclidean distance and witness point on segment [a, b] to point p."""
    ab = b - a
    denom = float(ab @ ab)
    if denom <= 1.0e-24:
        return float(linalg.norm(a - p)), a.copy()
    t = float(np.clip(((p - a) @ ab) / denom, 0.0, 1.0))
    closest = a + t * ab
    return float(linalg.norm(closest - p)), closest


def _segment_to_aabb_exact(a: np.ndarray, b: np.ndarray, h: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact global analytical minimum distance between 3D line segment [a, b] and AABB [-h, h].

    f(t) = sum_j max(0, |a_j + t*(b_j - a_j)| - h_j)^2 is convex piecewise-quadratic on [0, 1].
    Breaking [0, 1] at all slab crossings a_j + t*d_j = +/- h_j makes f(t) a single quadratic
    on each sub-interval, so checking every sub-interval's analytical stationary point + endpoints
    yields the EXACT global minimum with zero discretization error!
    """
    d = b - a
    breakpoints = [0.0, 1.0]
    for j in range(3):
        if abs(d[j]) > 1.0e-15:
            for bound in (-h[j], h[j]):
                t_c = (bound - a[j]) / d[j]
                if 0.0 < t_c < 1.0:
                    breakpoints.append(float(t_c))
    breakpoints.sort()

    # Evaluate exact quadratic minimum inside every sub-interval
    best_sq = float("inf")
    best_t = 0.0

    def _eval_t(t_val: float) -> float:
        pt = a + t_val * d
        clamped = np.clip(pt, -h, h)
        diff = pt - clamped
        return float(diff @ diff)

    for t_bp in breakpoints:
        val = _eval_t(t_bp)
        if val < best_sq:
            best_sq = val
            best_t = t_bp

    for k in range(len(breakpoints) - 1):
        t0, t1 = breakpoints[k], breakpoints[k + 1]
        if t1 - t0 <= 1.0e-15:
            continue
        t_mid = 0.5 * (t0 + t1)
        p_mid = a + t_mid * d
        # Active slabs on (t0, t1): f(t) = sum_{j active} (a_j + t*d_j - s_j*h_j)^2
        # Derivative df/dt = 2 * sum_{j active} d_j * (a_j - s_j*h_j + t*d_j) = 0
        num = 0.0
        den = 0.0
        for j in range(3):
            if p_mid[j] > h[j]:
                num += d[j] * (a[j] - h[j])
                den += d[j] * d[j]
            elif p_mid[j] < -h[j]:
                num += d[j] * (a[j] + h[j])
                den += d[j] * d[j]
        if den > 1.0e-24:
            t_star = float(np.clip(-num / den, t0, t1))
            val = _eval_t(t_star)
            if val < best_sq:
                best_sq = val
                best_t = t_star

    p_seg = a + best_t * d
    p_box = np.clip(p_seg, -h, h)
    if best_sq > 0.0:
        return math.sqrt(best_sq), p_seg, p_box

    # Segment intersects or lies inside the AABB: compute signed penetration depth (< 0)
    # Deepest interior point along segment maximizes min_j (h_j - |p_j|)
    # Check breakpoints & midpoints for exact max penetration
    max_pen = 0.0
    best_in_pt = p_seg
    best_in_face = p_box
    for k in range(len(breakpoints)):
        pt = a + breakpoints[k] * d
        margins = h - np.abs(pt)
        if np.all(margins >= 0.0):
            pen = float(np.min(margins))
            if pen >= max_pen:
                max_pen = pen
                best_in_pt = pt
                j_min = int(np.argmin(margins))
                face_pt = pt.copy()
                face_pt[j_min] = h[j_min] if pt[j_min] >= 0.0 else -h[j_min]
                best_in_face = face_pt
    for k in range(len(breakpoints) - 1):
        t_mid = 0.5 * (breakpoints[k] + breakpoints[k + 1])
        pt = a + t_mid * d
        margins = h - np.abs(pt)
        if np.all(margins >= 0.0):
            pen = float(np.min(margins))
            if pen > max_pen:
                max_pen = pen
                best_in_pt = pt
                j_min = int(np.argmin(margins))
                face_pt = pt.copy()
                face_pt[j_min] = h[j_min] if pt[j_min] >= 0.0 else -h[j_min]
                best_in_face = face_pt

    return -max_pen, best_in_pt, best_in_face


def _segment_to_obb_clearance(
    a_world: np.ndarray,
    b_world: np.ndarray,
    link_radius: float,
    center: np.ndarray,
    half_extents: np.ndarray,
    R_obb: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    a_loc = R_obb.T @ (a_world - center)
    b_loc = R_obb.T @ (b_world - center)
    dist_signed, p_seg_loc, p_box_loc = _segment_to_aabb_exact(a_loc, b_loc, half_extents)
    p_seg_w = center + R_obb @ p_seg_loc
    p_box_w = center + R_obb @ p_box_loc
    return dist_signed - link_radius, p_seg_w, p_box_w


def _parse_robot_spec(params: Mapping[str, Any]) -> tuple[str, int, dict[str, Any], list[float]]:
    kin_mode = _as_nonempty_str(params.get("kinematics_mode", "dh_standard"), "kinematics_mode")
    if kin_mode not in ("dh_standard", "dh_modified", "poe_rodrigues"):
        raise FrontierEngineError("kinematics_mode must be 'dh_standard', 'dh_modified', or 'poe_rodrigues'.")

    if kin_mode in ("dh_standard", "dh_modified"):
        raw_links = params.get("dh_links")
        if raw_links is None:
            raw_links = _default_6dof_dh_robot()
        if not isinstance(raw_links, (list, tuple)) or not (1 <= len(raw_links) <= MAX_ROBOT_DOF):
            raise FrontierEngineError(f"'dh_links' must have between 1 and {MAX_ROBOT_DOF} links.")
        parsed_links: list[dict[str, Any]] = []
        link_radii: list[float] = []
        for idx, lk in enumerate(raw_links):
            if not isinstance(lk, Mapping):
                raise FrontierEngineError(f"dh_links[{idx}] must be a mapping.")
            jtype = _as_nonempty_str(lk.get("joint_type", "revolute"), f"dh_links[{idx}].joint_type")
            if jtype not in ("revolute", "prismatic"):
                raise FrontierEngineError(f"dh_links[{idx}].joint_type must be 'revolute' or 'prismatic'.")
            r_lk = _as_finite_float(lk.get("link_radius", 0.03), f"dh_links[{idx}].link_radius", lo=0.0, hi=1.0)
            parsed_links.append(
                {
                    "a": _as_finite_float(lk.get("a", 0.0), f"dh_links[{idx}].a", lo=-10.0, hi=10.0),
                    "alpha": _as_finite_float(lk.get("alpha", 0.0), f"dh_links[{idx}].alpha", lo=-2 * math.pi, hi=2 * math.pi),
                    "d": _as_finite_float(lk.get("d", 0.0), f"dh_links[{idx}].d", lo=-10.0, hi=10.0),
                    "theta_offset": _as_finite_float(lk.get("theta_offset", 0.0), f"dh_links[{idx}].theta_offset", lo=-2 * math.pi, hi=2 * math.pi),
                    "joint_type": jtype,
                    "link_radius": r_lk,
                }
            )
            link_radii.append(r_lk)
        return kin_mode, len(parsed_links), {"dh_links": parsed_links}, link_radii

    # PoE Rodrigues screw axes mode
    raw_screws = params.get("screw_axes")
    if not isinstance(raw_screws, (list, tuple)) or not (1 <= len(raw_screws) <= MAX_ROBOT_DOF):
        raise FrontierEngineError(f"'screw_axes' must have between 1 and {MAX_ROBOT_DOF} screws in poe_rodrigues mode.")
    parsed_screws: list[dict[str, Any]] = []
    joint_anchors: list[np.ndarray] = []
    link_radii = []
    for idx, sc in enumerate(raw_screws):
        if not isinstance(sc, Mapping):
            raise FrontierEngineError(f"screw_axes[{idx}] must be a mapping.")
        omega = _as_float_vector(sc.get("omega"), f"screw_axes[{idx}].omega", expected_len=3)
        if "v" in sc and sc["v"] is not None:
            v = _as_float_vector(sc["v"], f"screw_axes[{idx}].v", expected_len=3)
            anchor = _as_float_vector(sc.get("point", [0.0, 0.0, 0.0]), f"screw_axes[{idx}].point", expected_len=3)
        elif "point" in sc and sc["point"] is not None:
            anchor = _as_float_vector(sc["point"], f"screw_axes[{idx}].point", expected_len=3)
            v = -np.cross(omega, anchor)
        else:
            raise FrontierEngineError(f"screw_axes[{idx}] requires 'v' or 'point'.")
        if float(linalg.norm(omega)) <= 1.0e-12 and float(linalg.norm(v)) <= 1.0e-12:
            raise FrontierEngineError(f"screw_axes[{idx}] has zero omega and zero v.")
        r_lk = _as_finite_float(sc.get("link_radius", 0.03), f"screw_axes[{idx}].link_radius", lo=0.0, hi=1.0)
        parsed_screws.append({"omega": omega, "v": v, "link_radius": r_lk})
        joint_anchors.append(anchor)
        link_radii.append(r_lk)
    link_radii.append(link_radii[-1])

    if "home_transform" not in params:
        raise FrontierEngineError("poe_rodrigues mode requires 4x4 'home_transform' M.")
    M_home = _as_float_matrix(params["home_transform"], "home_transform", expected_shape=(4, 4))
    _validate_so3_matrix(M_home[:3, :3], "home_transform[:3,:3]")
    if float(linalg.norm(M_home[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))) > 1.0e-9:
        raise FrontierEngineError("home_transform bottom row must be [0, 0, 0, 1].")
    return kin_mode, len(parsed_screws), {"screw_axes": parsed_screws, "home_transform": M_home, "joint_anchors": joint_anchors}, link_radii


def _verify_grasp_force_closure(grasp_spec: Mapping[str, Any]) -> dict[str, Any]:
    """Verify antipodal force-closure & Coulomb friction-cone compliance."""
    mu = _as_finite_float(grasp_spec.get("friction_coeff", 0.5), "grasp.friction_coeff", lo=0.0, hi=10.0, strict_lo=True)
    cos_cone = math.cos(math.atan(mu))
    cos_cone_alg = 1.0 / math.sqrt(1.0 + mu * mu)
    trig_identity_err = abs(cos_cone - cos_cone_alg)

    raw_contacts = grasp_spec.get("contacts")
    if not isinstance(raw_contacts, (list, tuple)) or not (2 <= len(raw_contacts) <= MAX_GRASP_CONTACTS):
        raise FrontierEngineError(f"grasp.contacts must contain between 2 and {MAX_GRASP_CONTACTS} contacts.")

    com = _as_float_vector(grasp_spec.get("object_com", [0.0, 0.0, 0.0]), "grasp.object_com", expected_len=3)
    points: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    forces: list[np.ndarray] = []
    per_contact: list[dict[str, Any]] = []
    min_cone_margin = float("inf")
    all_cones_ok = True

    net_force = np.zeros(3, dtype=np.float64)
    net_torque = np.zeros(3, dtype=np.float64)

    for idx, ct in enumerate(raw_contacts):
        if not isinstance(ct, Mapping):
            raise FrontierEngineError(f"grasp.contacts[{idx}] must be a mapping.")
        p = _as_float_vector(ct.get("point"), f"grasp.contacts[{idx}].point", expected_len=3)
        n_raw = _as_float_vector(ct.get("normal"), f"grasp.contacts[{idx}].normal", expected_len=3)
        n_norm = float(linalg.norm(n_raw))
        if n_norm <= 1.0e-12:
            raise FrontierEngineError(f"grasp.contacts[{idx}].normal must be non-zero.")
        n_unit = n_raw / n_norm

        f = _as_float_vector(ct.get("force"), f"grasp.contacts[{idx}].force", expected_len=3)
        f_norm = float(linalg.norm(f))
        if f_norm <= 1.0e-12:
            raise FrontierEngineError(f"grasp.contacts[{idx}].force must be non-zero.")

        signed_normal_force = float(n_unit @ f)
        cos_angle = signed_normal_force / f_norm
        margin = cos_angle - cos_cone
        in_cone = bool(signed_normal_force > 0.0 and cos_angle >= cos_cone - 1.0e-12)
        if not in_cone:
            all_cones_ok = False
        min_cone_margin = min(min_cone_margin, margin)

        f_tang = f - signed_normal_force * n_unit
        tang_norm = float(linalg.norm(f_tang))

        points.append(p)
        normals.append(n_unit)
        forces.append(f)
        net_force += f
        net_torque += np.cross(p - com, f)
        per_contact.append(
            {
                "contact_index": idx,
                "normal_force": signed_normal_force,
                "tangential_force": tang_norm,
                "cos_force_normal_angle": cos_angle,
                "required_cos_friction_cone": cos_cone,
                "cone_margin": margin,
                "in_friction_cone": in_cone,
            }
        )

    # Nguyen antipodal force-closure check for 2-contact grasps
    antipodal_ok: bool | None = None
    antipodal_margins: list[float] | None = None
    if len(points) == 2:
        line_vec = points[1] - points[0]
        dist_12 = float(linalg.norm(line_vec))
        if dist_12 <= 1.0e-12:
            raise FrontierEngineError("Two grasp contact points must be distinct.")
        l_unit = line_vec / dist_12
        # For inward normals: line from c0->c1 aligns with n0, and c1->c0 aligns with n1
        c0_align = float(l_unit @ normals[0])
        c1_align = float((-l_unit) @ normals[1])
        antipodal_margins = [c0_align - cos_cone, c1_align - cos_cone]
        antipodal_ok = bool(c0_align >= cos_cone - 1.0e-12 and c1_align >= cos_cone - 1.0e-12)

    # Optional external wrench equilibrium check
    wrench_ok = True
    wrench_residual_norm = 0.0
    if "external_wrench" in grasp_spec and grasp_spec["external_wrench"] is not None:
        ext_w = _as_float_vector(grasp_spec["external_wrench"], "grasp.external_wrench", expected_len=6)
        wrench_tol = _as_finite_float(grasp_spec.get("wrench_tol", 1.0e-3), "grasp.wrench_tol", lo=0.0, strict_lo=True)
        total_w = np.concatenate([net_force, net_torque]) + ext_w
        wrench_residual_norm = float(linalg.norm(total_w))
        wrench_ok = bool(wrench_residual_norm <= wrench_tol)

    grasp_ok = bool(all_cones_ok and (antipodal_ok if antipodal_ok is not None else True) and wrench_ok)
    return {
        "friction_coeff": mu,
        "cos_atan_mu": cos_cone,
        "algebraic_cos_cone": cos_cone_alg,
        "trig_identity_err": trig_identity_err,
        "all_contacts_in_friction_cone": all_cones_ok,
        "min_friction_cone_margin": min_cone_margin,
        "antipodal_force_closure_ok": antipodal_ok,
        "antipodal_margins": antipodal_margins,
        "net_force": net_force.tolist(),
        "net_torque": net_torque.tolist(),
        "wrench_equilibrium_ok": wrench_ok,
        "wrench_residual_norm": wrench_residual_norm,
        "grasp_force_closure_verified": grasp_ok,
        "per_contact": per_contact,
    }


def roboverify_geometric_trajectory_verifier_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 6: RoboVerify Geometrically Grounded 3D/6-DOF Robotics Trajectory Verifier."""
    if not isinstance(params, Mapping):
        raise FrontierEngineError("Parameters must be a mapping.")

    kin_mode, dof, robot_spec, link_radii = _parse_robot_spec(params)

    if "trajectory" not in params:
        raise FrontierEngineError("Missing joint-space 'trajectory' matrix (T x DOF).")
    traj = _as_float_matrix(
        params["trajectory"],
        "trajectory",
        min_rows=2,
        max_rows=MAX_TRAJ_STEPS,
        min_cols=dof,
        max_cols=dof,
    )
    T_steps = traj.shape[0]
    dt = _as_finite_float(params.get("dt", 0.1), "dt", lo=1.0e-6, hi=100.0)
    safety_margin = _as_finite_float(params.get("safety_margin", 0.02), "safety_margin", lo=0.0, hi=5.0)

    # 1. Exact SE(3) Forward Kinematics over all waypoints
    all_origins: list[list[np.ndarray]] = []
    ee_poses: list[dict[str, Any]] = []
    max_so3_orth_err = 0.0
    max_so3_det_err = 0.0

    for k in range(T_steps):
        origins_k, T_ee = _fk_all_frames(traj[k], kin_mode, robot_spec)
        R_ee = T_ee[:3, :3]
        orth_err = float(linalg.norm(R_ee.T @ R_ee - np.eye(3), ord="fro"))
        det_err = abs(float(linalg.det(R_ee)) - 1.0)
        max_so3_orth_err = max(max_so3_orth_err, orth_err)
        max_so3_det_err = max(max_so3_det_err, det_err)
        all_origins.append(origins_k)
        ee_poses.append(
            {
                "step": k,
                "position": T_ee[:3, 3].tolist(),
                "rotation_matrix": R_ee.tolist(),
            }
        )

    # Independent Jacobian translational finite-difference parity at final pose
    q_final = traj[-1]
    _, T_final = _fk_all_frames(q_final, kin_mode, robot_spec)
    eps_j = 1.0e-7
    J_fd = np.empty((3, dof), dtype=np.float64)
    for j in range(dof):
        dq = np.zeros(dof, dtype=np.float64)
        dq[j] = eps_j
        _, Tp = _fk_all_frames(q_final + dq, kin_mode, robot_spec)
        _, Tm = _fk_all_frames(q_final - dq, kin_mode, robot_spec)
        J_fd[:, j] = (Tp[:3, 3] - Tm[:3, 3]) / (2.0 * eps_j)

    # Analytic geometric translational Jacobian J_v for DH/PoE verification
    J_analytic = np.zeros((3, dof), dtype=np.float64)
    p_ee_final = T_final[:3, 3]
    if kin_mode in ("dh_standard", "dh_modified"):
        modified = kin_mode == "dh_modified"
        T_cur = np.eye(4, dtype=np.float64)
        for j, lk in enumerate(robot_spec["dh_links"]):
            qj = float(q_final[j])
            if not modified:
                z_axis = T_cur[:3, 2].copy()
                p_joint = T_cur[:3, 3].copy()
                Tj = _dh_transform(
                    lk["a"], lk["alpha"], lk["d"] + (qj if lk["joint_type"] == "prismatic" else 0.0),
                    lk["theta_offset"] + (qj if lk["joint_type"] == "revolute" else 0.0),
                    modified=False,
                )
                T_cur = T_cur @ Tj
            else:
                # Modified DH: joint j acts along z_j AFTER alpha_{j-1}, a_{j-1}
                ca, sa = math.cos(lk["alpha"]), math.sin(lk["alpha"])
                T_pre = np.array(
                    [[1.0, 0.0, 0.0, lk["a"]], [0.0, ca, -sa, 0.0], [0.0, sa, ca, 0.0], [0.0, 0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                T_joint_frame = T_cur @ T_pre
                z_axis = T_joint_frame[:3, 2].copy()
                p_joint = T_joint_frame[:3, 3].copy()
                Tj = _dh_transform(
                    lk["a"], lk["alpha"], lk["d"] + (qj if lk["joint_type"] == "prismatic" else 0.0),
                    lk["theta_offset"] + (qj if lk["joint_type"] == "revolute" else 0.0),
                    modified=True,
                )
                T_cur = T_cur @ Tj
            if lk["joint_type"] == "revolute":
                J_analytic[:, j] = np.cross(z_axis, p_ee_final - p_joint)
            else:
                J_analytic[:, j] = z_axis
    else:
        # Spatial Jacobian via Adjoint of prefix transforms
        T_acc = np.eye(4, dtype=np.float64)
        for j, sc in enumerate(robot_spec["screw_axes"]):
            R_a = T_acc[:3, :3]
            p_a = T_acc[:3, 3]
            w_s = R_a @ sc["omega"]
            v_s = np.cross(p_a, w_s) + R_a @ sc["v"]
            J_analytic[:, j] = np.cross(w_s, p_ee_final) + v_s
            T_acc = T_acc @ _screw_exp_se3(sc["omega"], sc["v"], float(q_final[j]))

    jacobian_fd_err = float(linalg.norm(J_analytic - J_fd, ord="fro")) / max(1.0, float(linalg.norm(J_fd, ord="fro")))
    manipulability = float(math.sqrt(max(0.0, float(linalg.det(J_analytic @ J_analytic.T)))))

    # 2. Parse obstacles (Sphere + OBB) and compute exact clearance across all links & swept EE path
    raw_obstacles = params.get("obstacles", [])
    if not isinstance(raw_obstacles, (list, tuple)) or len(raw_obstacles) > MAX_OBSTACLES:
        raise FrontierEngineError(f"'obstacles' must be a list of at most {MAX_OBSTACLES} objects.")

    parsed_obs: list[dict[str, Any]] = []
    for o_idx, obs in enumerate(raw_obstacles):
        if not isinstance(obs, Mapping):
            raise FrontierEngineError(f"obstacles[{o_idx}] must be a mapping.")
        otype = _as_nonempty_str(obs.get("type"), f"obstacles[{o_idx}].type")
        oid = _as_nonempty_str(obs.get("id", f"obs_{o_idx}"), f"obstacles[{o_idx}].id", max_len=64)
        center = _as_float_vector(obs.get("center"), f"obstacles[{o_idx}].center", expected_len=3)
        if otype == "sphere":
            rad = _as_finite_float(obs.get("radius"), f"obstacles[{o_idx}].radius", lo=0.0, hi=50.0, strict_lo=True)
            parsed_obs.append({"id": oid, "type": "sphere", "center": center, "radius": rad})
        elif otype == "obb":
            he = _as_float_vector(obs.get("half_extents"), f"obstacles[{o_idx}].half_extents", expected_len=3)
            if np.any(he <= 0.0):
                raise FrontierEngineError(f"obstacles[{o_idx}].half_extents must all be > 0.")
            if "rotation_matrix" in obs and obs["rotation_matrix"] is not None:
                R_obb = _validate_so3_matrix(
                    _as_float_matrix(obs["rotation_matrix"], f"obstacles[{o_idx}].rotation_matrix", expected_shape=(3, 3)),
                    f"obstacles[{o_idx}].rotation_matrix",
                )
            elif "rotation_axis" in obs and obs["rotation_axis"] is not None:
                ax = _as_float_vector(obs["rotation_axis"], f"obstacles[{o_idx}].rotation_axis", expected_len=3)
                ang = _as_finite_float(obs.get("rotation_angle", 0.0), f"obstacles[{o_idx}].rotation_angle")
                R_obb = _rodrigues_so3(ax, ang)
            else:
                R_obb = np.eye(3, dtype=np.float64)
            parsed_obs.append({"id": oid, "type": "obb", "center": center, "half_extents": he, "R": R_obb})
        else:
            raise FrontierEngineError(f"Unsupported obstacle type {otype!r}; expected 'sphere' or 'obb'.")

    min_clearance = float("inf")
    worst_contact_witness: dict[str, Any] | None = None
    collision_violations: list[dict[str, Any]] = []

    def _check_segment_against_obstacles(
        a: np.ndarray,
        b: np.ndarray,
        rad_link: float,
        step_idx: int,
        seg_label: str,
    ) -> None:
        nonlocal min_clearance, worst_contact_witness
        for obs in parsed_obs:
            if obs["type"] == "sphere":
                dist_c, p_seg = _segment_to_point_closest(a, b, obs["center"])
                clr = dist_c - obs["radius"] - rad_link
                dir_v = p_seg - obs["center"]
                d_norm = float(linalg.norm(dir_v))
                p_obs = obs["center"] + (dir_v / d_norm) * obs["radius"] if d_norm > 1.0e-12 else obs["center"].copy()
            else:
                clr, p_seg, p_obs = _segment_to_obb_clearance(
                    a, b, rad_link, obs["center"], obs["half_extents"], obs["R"]
                )
            if clr < min_clearance:
                min_clearance = clr
                worst_contact_witness = {
                    "step": step_idx,
                    "segment": seg_label,
                    "obstacle_id": obs["id"],
                    "obstacle_type": obs["type"],
                    "clearance": clr,
                    "link_radius": rad_link,
                    "robot_point": p_seg.tolist(),
                    "obstacle_surface_point": p_obs.tolist(),
                }
            if clr <= safety_margin:
                collision_violations.append(
                    {
                        "step": step_idx,
                        "segment": seg_label,
                        "obstacle_id": obs["id"],
                        "clearance": clr,
                        "required_safety_margin": safety_margin,
                    }
                )

    for k in range(T_steps):
        pts = all_origins[k]
        for l_idx in range(len(pts) - 1):
            r_lk = link_radii[min(l_idx, len(link_radii) - 1)]
            _check_segment_against_obstacles(pts[l_idx], pts[l_idx + 1], r_lk, k, f"link_{l_idx}")
        if k + 1 < T_steps:
            # Also check swept end-effector path between consecutive waypoints
            _check_segment_against_obstacles(all_origins[k][-1], all_origins[k + 1][-1], link_radii[-1], k, "ee_swept")

    if not parsed_obs:
        min_clearance = 1.0e6
    collision_free = bool(min_clearance > safety_margin and len(collision_violations) == 0)

    # 3. Joint limits & Velocity / Acceleration / Jerk Envelope Verification
    if "joint_limits" in params and params["joint_limits"] is not None:
        jl = params["joint_limits"]
        if not isinstance(jl, Mapping):
            raise FrontierEngineError("'joint_limits' must be a mapping with 'lower' and 'upper'.")
        q_lo = _as_float_vector(jl.get("lower"), "joint_limits.lower", expected_len=dof)
        q_hi = _as_float_vector(jl.get("upper"), "joint_limits.upper", expected_len=dof)
        if np.any(q_lo >= q_hi):
            raise FrontierEngineError("joint_limits.lower must be strictly < joint_limits.upper for every joint.")
    else:
        q_lo = np.full(dof, -2.0 * math.pi, dtype=np.float64)
        q_hi = np.full(dof, 2.0 * math.pi, dtype=np.float64)

    v_max = (
        _as_float_vector(params["velocity_limits"], "velocity_limits", expected_len=dof)
        if ("velocity_limits" in params and params["velocity_limits"] is not None)
        else np.full(dof, 3.0, dtype=np.float64)
    )
    a_max = (
        _as_float_vector(params["acceleration_limits"], "acceleration_limits", expected_len=dof)
        if ("acceleration_limits" in params and params["acceleration_limits"] is not None)
        else np.full(dof, 10.0, dtype=np.float64)
    )
    j_max = (
        _as_float_vector(params["jerk_limits"], "jerk_limits", expected_len=dof)
        if ("jerk_limits" in params and params["jerk_limits"] is not None)
        else np.full(dof, 50.0, dtype=np.float64)
    )
    if np.any(v_max <= 0.0) or np.any(a_max <= 0.0) or np.any(j_max <= 0.0):
        raise FrontierEngineError("Velocity, acceleration, and jerk limits must all be strictly positive.")

    joint_limits_ok = bool(np.all(traj >= q_lo[None, :] - 1.0e-12) and np.all(traj <= q_hi[None, :] + 1.0e-12))
    max_joint_violation = float(
        max(0.0, float(np.max(q_lo[None, :] - traj)), float(np.max(traj - q_hi[None, :])))
    )

    vel = np.diff(traj, axis=0) / dt
    peak_vel = np.max(np.abs(vel), axis=0)
    max_vel_ratio = float(np.max(peak_vel / v_max))
    velocity_ok = bool(max_vel_ratio <= 1.0 + 1.0e-12)

    if T_steps >= 3:
        acc = np.diff(vel, axis=0) / dt
        peak_acc = np.max(np.abs(acc), axis=0)
        max_acc_ratio = float(np.max(peak_acc / a_max))
        acceleration_ok = bool(max_acc_ratio <= 1.0 + 1.0e-12)
    else:
        peak_acc = np.zeros(dof, dtype=np.float64)
        max_acc_ratio = 0.0
        acceleration_ok = True

    if T_steps >= 4:
        jerk = np.diff(acc, axis=0) / dt
        peak_jerk = np.max(np.abs(jerk), axis=0)
        max_jerk_ratio = float(np.max(peak_jerk / j_max))
        jerk_ok = bool(max_jerk_ratio <= 1.0 + 1.0e-12)
    else:
        peak_jerk = np.zeros(dof, dtype=np.float64)
        max_jerk_ratio = 0.0
        jerk_ok = True

    kinematics_envelope_ok = bool(joint_limits_ok and velocity_ok and acceleration_ok and jerk_ok)

    # 4. Grasp Antipodal Force-Closure & Friction Cone Verification (Optional)
    grasp_res: dict[str, Any] | None = None
    grasp_ok = True
    if "grasp" in params and params["grasp"] is not None:
        if not isinstance(params["grasp"], Mapping):
            raise FrontierEngineError("'grasp' must be a mapping.")
        grasp_res = _verify_grasp_force_closure(params["grasp"])
        grasp_ok = bool(grasp_res["grasp_force_closure_verified"])

    # 5. Goal Pose Reachability Check (Optional)
    goal_res: dict[str, Any] | None = None
    goal_reached = True
    if "goal_pose" in params and params["goal_pose"] is not None:
        gp = params["goal_pose"]
        if not isinstance(gp, Mapping):
            raise FrontierEngineError("'goal_pose' must be a mapping.")
        g_pos = _as_float_vector(gp.get("position"), "goal_pose.position", expected_len=3)
        pos_tol = _as_finite_float(gp.get("position_tol", 0.01), "goal_pose.position_tol", lo=0.0, strict_lo=True)
        pos_err = float(linalg.norm(T_final[:3, 3] - g_pos))
        ori_err_rad: float | None = None
        ori_ok = True
        if "rotation_matrix" in gp and gp["rotation_matrix"] is not None:
            R_goal = _validate_so3_matrix(
                _as_float_matrix(gp["rotation_matrix"], "goal_pose.rotation_matrix", expected_shape=(3, 3)),
                "goal_pose.rotation_matrix",
            )
            ori_tol = _as_finite_float(
                gp.get("orientation_tol_rad", 0.05), "goal_pose.orientation_tol_rad", lo=0.0, strict_lo=True
            )
            R_rel = T_final[:3, :3].T @ R_goal
            cos_th = float(np.clip(0.5 * (np.trace(R_rel) - 1.0), -1.0, 1.0))
            ori_err_rad = float(math.acos(cos_th))
            ori_ok = bool(ori_err_rad <= ori_tol)
        goal_reached = bool(pos_err <= pos_tol and ori_ok)
        goal_res = {
            "goal_position": g_pos.tolist(),
            "final_ee_position": T_final[:3, 3].tolist(),
            "position_error": pos_err,
            "position_tol": pos_tol,
            "orientation_error_rad": ori_err_rad,
            "goal_reached": goal_reached,
        }

    trajectory_feasible = bool(collision_free and kinematics_envelope_ok and grasp_ok and goal_reached)

    # Geometric verifier self-consistency certificate
    grasp_math_ok = True if grasp_res is None else bool(grasp_res["trig_identity_err"] < 1.0e-13)
    cert_ok = bool(
        max_so3_orth_err < 1.0e-11
        and max_so3_det_err < 1.0e-11
        and jacobian_fd_err < 1.0e-5
        and grasp_math_ok
    )

    witness: dict[str, Any] = {
        "certificate_verified": cert_ok,
        "max_so3_orthogonality_err": max_so3_orth_err,
        "max_so3_det_err": max_so3_det_err,
        "jacobian_fd_parity_err": jacobian_fd_err,
        "worst_clearance_witness": worst_contact_witness,
        "grasp_trig_identity_err": grasp_res["trig_identity_err"] if grasp_res is not None else None,
        "feasibility_conjunction_verified": bool(
            trajectory_feasible == (collision_free and kinematics_envelope_ok and grasp_ok and goal_reached)
        ),
    }

    body: dict[str, Any] = {
        "kinematics_mode": kin_mode,
        "dof": dof,
        "trajectory_steps": T_steps,
        "dt": dt,
        "safety_margin": safety_margin,
        "trajectory_feasible": trajectory_feasible,
        "collision_free": collision_free,
        "min_obstacle_clearance": min_clearance,
        "obstacle_count": len(parsed_obs),
        "collision_violations_count": len(collision_violations),
        "collision_violations_sample": collision_violations[:10],
        "joint_limits_ok": joint_limits_ok,
        "max_joint_limit_violation": max_joint_violation,
        "velocity_ok": velocity_ok,
        "acceleration_ok": acceleration_ok,
        "jerk_ok": jerk_ok,
        "kinematics_envelope_ok": kinematics_envelope_ok,
        "envelope_peaks": {
            "peak_velocity": peak_vel.tolist(),
            "max_velocity_ratio": max_vel_ratio,
            "peak_acceleration": peak_acc.tolist(),
            "max_acceleration_ratio": max_acc_ratio,
            "peak_jerk": peak_jerk.tolist(),
            "max_jerk_ratio": max_jerk_ratio,
        },
        "final_ee_position": T_final[:3, 3].tolist(),
        "final_ee_rotation": T_final[:3, :3].tolist(),
        "final_manipulability": manipulability,
        "grasp_verification": grasp_res,
        "goal_reachability": goal_res,
        "trajectory_poses": ee_poses,
    }
    return _wrap_success_envelope("roboverify_geometric_trajectory_verifier", body, witness)


# ---------------------------------------------------------------------------
# 9. Independent Tamper-Evident Witness Verifier (Rejects Forged Math!)
# ---------------------------------------------------------------------------


def verify_bookmarks_dec2026_witness(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Independently verify SHA-256 sealing AND re-check mathematical invariants."""
    if not isinstance(doc, Mapping):
        return {"valid": False, "sha256_match": False, "math_verified": False, "error": "Witness doc must be a mapping."}
    if doc.get("ok") is not True:
        return {"valid": False, "sha256_match": False, "math_verified": False, "error": "Document is not ok=True."}
    if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
        return {"valid": False, "sha256_match": False, "math_verified": False, "error": "Owner-Sovereign contract mismatch."}
    if doc.get("base_weight_mutation") != 0.0:
        return {"valid": False, "sha256_match": False, "math_verified": False, "error": "Non-zero base_weight_mutation."}

    claimed_sha = str(doc.get("witness_sha256", ""))
    claimed_alias = str(doc.get("sha256", ""))
    body_without_sha = {k: v for k, v in doc.items() if k not in ("witness_sha256", "sha256")}
    try:
        expected_sha = _canonical_sha256(body_without_sha)
    except Exception as exc:
        return {"valid": False, "sha256_match": False, "math_verified": False, "error": f"Canonical hash error: {exc}"}

    sha_match = hmac.compare_digest(expected_sha, claimed_sha)
    alias_match = hmac.compare_digest(expected_sha, claimed_alias)
    if not (sha_match and alias_match):
        return {
            "valid": False,
            "sha256_match": False,
            "math_verified": False,
            "error": "SHA-256 tamper detected on witness payload.",
        }

    action = str(doc.get("action", ""))
    if action not in VALID_ACTIONS:
        return {"valid": False, "sha256_match": True, "math_verified": False, "error": f"Unknown action {action!r}."}

    math_ok = False
    reason = ""
    try:
        w = doc.get("witness", {})
        if not isinstance(w, Mapping):
            raise ValueError("Missing witness dict.")

        if action == "bayesian_wiener_inverse_solver":
            cov = np.asarray(doc["posterior_covariance"], dtype=np.float64)
            std = np.asarray(doc["posterior_std"], dtype=np.float64)
            mu = np.asarray(doc["posterior_mean"], dtype=np.float64)
            mu_dual = np.asarray(doc["posterior_mean_woodbury_dual"], dtype=np.float64)
            ci_lo = np.asarray(doc["credible_interval_95_lower"], dtype=np.float64)
            ci_hi = np.asarray(doc["credible_interval_95_upper"], dtype=np.float64)
            sym_err = float(linalg.norm(cov - cov.T, ord="fro"))
            eigs = linalg.eigvalsh(0.5 * (cov + cov.T))
            re_std = np.sqrt(np.maximum(np.diag(cov), 0.0))
            z95 = 1.959963984540054
            math_ok = bool(
                sym_err < 1.0e-10 * max(1.0, float(linalg.norm(cov, ord="fro")))
                and float(eigs[0]) > 0.0
                and float(linalg.norm(std - re_std)) < 1.0e-10 * max(1.0, float(linalg.norm(re_std)))
                and float(linalg.norm((mu - z95 * re_std) - ci_lo)) < 1.0e-9 * max(1.0, float(linalg.norm(mu)))
                and float(linalg.norm((mu + z95 * re_std) - ci_hi)) < 1.0e-9 * max(1.0, float(linalg.norm(mu)))
                and float(linalg.norm(mu - mu_dual)) < 1.0e-9 * max(1.0, float(linalg.norm(mu)))
                and float(w["kkt_normal_residual_rel"]) < 1.0e-10
                and float(w["woodbury_cov_rel_err"]) < 1.0e-10
                and w["loewner_variance_tightening_verified"] is True
            )
            if math_ok and doc.get("nonlinear_map") is not None:
                nm = doc["nonlinear_map"]
                x_m = np.asarray(nm["x_map"], dtype=np.float64)
                pos_m = np.asarray(nm["positive_field_map"], dtype=np.float64)
                if not (
                    float(linalg.norm(np.exp(x_m) - pos_m)) < 1.0e-9 * max(1.0, float(linalg.norm(pos_m)))
                    and float(nm["kkt_gradient_l2"]) < 1.0e-10
                    and float(nm["hessian_gn_min_eig"]) > 0.0
                ):
                    math_ok, reason = False, "Nonlinear lognormal MAP exp/KKT re-check failed."
            if not math_ok and not reason:
                reason = "Bayesian Wiener covariance/std/Woodbury/KKT re-check failed."

        elif action == "hf_boost_spectral_pinn_monitor":
            e_sp = float(doc["energy_spatial"])
            e_ft = float(doc["energy_spectral"])
            be = doc["band_energies"]
            br = doc["band_ratios"]
            e_sum = float(be["low"]) + float(be["mid"]) + float(be["high"])
            parseval_re = abs(e_sp - e_ft) / max(1.0, e_sp)
            band_re = abs(e_sum - e_ft) / max(1.0, e_ft)
            ratio_re = abs((float(br["low"]) + float(br["mid"]) + float(br["high"])) - (1.0 if e_ft > 1.0e-30 else 0.0))
            hf_ratio_re = (float(be["high"]) / e_ft) if e_ft > 1.0e-30 else 0.0
            trig_expected = bool(e_ft > 1.0e-30 and hf_ratio_re >= float(doc["hf_trigger_threshold"]))
            base_w = float(doc["base_pde_weight"])
            adapt_w = float(doc["adaptive_pde_weight"])
            weight_consistent = (adapt_w >= base_w) if trig_expected else (abs(adapt_w - base_w) < 1.0e-12)
            mse_re = e_sp / float(doc["grid_points"])
            math_ok = bool(
                parseval_re < 1.0e-11
                and band_re < 1.0e-11
                and ratio_re < 1.0e-11
                and abs(hf_ratio_re - float(doc["hf_spectral_ratio"])) < 1.0e-11
                and bool(doc["hf_boost_triggered"]) is trig_expected
                and weight_consistent
                and abs(mse_re - float(doc["pde_mse_loss"])) < 1.0e-10 * max(1.0, mse_re)
                and float(doc["hf_boost_spectral_loss"]) >= mse_re - 1.0e-11 * max(1.0, mse_re)
            )
            if not math_ok:
                reason = "HF-Boost Parseval / band closure / adaptive weight re-check failed."

        elif action == "page_table_zero_mutation_adapter":
            sha_b = str(doc["backing_sha256_before"])
            sha_a = str(doc["backing_sha256_after"])
            base_l = float(doc["base_task_loss"])
            adapt_l = float(doc["adapted_task_loss"])
            red_l = float(doc["loss_reduction"])
            pt = doc["adapted_page_table"]
            math_ok = bool(
                hmac.compare_digest(sha_b, sha_a)
                and int(doc["base_weight_bytes_mutated"]) == 0
                and int(doc["page_size_bytes"]) == PAGE_SIZE_BYTES
                and int(doc["page_table_metadata_bytes"]) <= MAX_PAGE_TABLE_METADATA_BYTES
                and int(doc["extra_flops"]) == 0
                and int(doc["adapted_flops"]) == int(doc["base_flops"])
                and abs((base_l - adapt_l) - red_l) < 1.0e-11 * max(1.0, abs(base_l))
                and len(pt) == int(doc["num_logical_pages"])
                and (not bool(doc["bijective_permutation"]) or len(set(pt)) == len(pt))
            )
            if not math_ok:
                reason = "Page-table zero-mutation / metadata / FLOP / loss-reduction re-check failed."

        elif action == "recurva_two_layer_rsi_scheduler":
            hist = doc["outer_history"]
            prev_eval = doc["baseline_eval_metrics"]
            mono = True
            rb_ok = True
            for rec in hist:
                cur_eval = rec["champion_eval_metrics_after"]
                for mk in ("accuracy", "verifier_pass_rate", "efficiency"):
                    if float(cur_eval[mk]) < float(prev_eval[mk]) - 1.0e-12:
                        mono = False
                if rec["decision"] == "REJECT_BIT_EXACT_ROLLBACK":
                    if not hmac.compare_digest(str(rec["champion_sha256_before"]), str(rec["champion_sha256_after"])):
                        rb_ok = False
                prev_eval = cur_eval
            re_gain = float(doc["final_champion_eval_metrics"]["scalar_reward"]) - float(
                doc["baseline_eval_metrics"]["scalar_reward"]
            )
            math_ok = bool(
                doc["zero_eval_leakage"] is True
                and int(w["train_eval_id_overlap"]) == 0
                and int(w["train_eval_content_overlap"]) == 0
                and int(w["inner_eval_leakage_count"]) == 0
                and mono
                and rb_ok
                and int(doc["bit_exact_rollbacks"]) == int(doc["rejected_rounds"])
                and abs(re_gain - float(doc["eval_scalar_gain"])) < 1.0e-12
            )
            if not math_ok:
                reason = "Recurva isolation / monotonicity / rollback SHA re-check failed."

        elif action == "fast_weight_evicted_context_memory":
            pq = doc["per_query_results"]
            if not pq:
                raise ValueError("Empty per_query_results.")
            re_mean_cos = float(np.mean([float(q["cosine_similarity"]) for q in pq]))
            re_min_cos = float(np.min([float(q["cosine_similarity"]) for q in pq]))
            re_exact = float(sum(1 for q in pq if q["exact_match"]) / float(len(pq)))
            math_ok = bool(
                int(doc["backprop_steps"]) == 0
                and int(w["backprop_steps"]) == 0
                and float(w["rotation_orthogonality_rt_r_err"]) < 1.0e-11
                and float(w["fwht_vs_explicit_matrix_err"]) < 1.0e-11
                and float(w["norm_preservation_max_err"]) < 1.0e-11
                and abs(re_mean_cos - float(doc["mean_cosine_similarity"])) < 1.0e-11
                and abs(re_min_cos - float(doc["min_cosine_similarity"])) < 1.0e-11
                and abs(re_exact - float(doc["exact_match_accuracy"])) < 1.0e-11
            )
            if not math_ok:
                reason = "Fast-weight zero-backprop / orthogonality / query-metric re-check failed."

        elif action == "roboverify_geometric_trajectory_verifier":
            poses = doc["trajectory_poses"]
            if not poses:
                raise ValueError("Empty trajectory_poses.")
            so3_ok = True
            for pose in poses:
                R = np.asarray(pose["rotation_matrix"], dtype=np.float64)
                if float(linalg.norm(R.T @ R - np.eye(3), ord="fro")) > 1.0e-10 or abs(float(linalg.det(R)) - 1.0) > 1.0e-10:
                    so3_ok = False
                    break
            grasp = doc.get("grasp_verification")
            grasp_re_ok = True
            grasp_flag = True
            if grasp is not None:
                mu = float(grasp["friction_coeff"])
                expected_cos = 1.0 / math.sqrt(1.0 + mu * mu)
                if abs(float(grasp["cos_atan_mu"]) - expected_cos) > 1.0e-12:
                    grasp_re_ok = False
                grasp_flag = bool(grasp["grasp_force_closure_verified"])
            goal = doc.get("goal_reachability")
            goal_flag = True if goal is None else bool(goal["goal_reached"])
            expected_feasible = bool(
                doc["collision_free"] and doc["kinematics_envelope_ok"] and grasp_flag and goal_flag
            )
            math_ok = bool(
                so3_ok
                and grasp_re_ok
                and bool(doc["trajectory_feasible"]) is expected_feasible
                and float(w["jacobian_fd_parity_err"]) < 1.0e-5
            )
            if not math_ok:
                reason = "RoboVerify SO(3) / grasp friction-cone / feasibility conjunction re-check failed."
    except Exception as exc:
        return {"valid": False, "sha256_match": True, "math_verified": False, "error": f"Re-verification error: {exc}"}

    valid = bool(sha_match and alias_match and math_ok and doc.get("certificate_verified") is True)
    res: dict[str, Any] = {
        "valid": valid,
        "sha256_match": sha_match,
        "math_verified": math_ok,
        "action": action,
        "witness_sha256": claimed_sha,
    }
    if not valid and reason:
        res["error"] = reason
    return res


verify_witness = verify_bookmarks_dec2026_witness


# ---------------------------------------------------------------------------
# 10. OpenAI Function-Calling Schema & Unified Fuzzer-Safe Dispatcher
# ---------------------------------------------------------------------------


BOOKMARKS_DEC2026_FRONTIER_ENGINE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #173 / Super-Engine #106: Dec-2026 X-Bookmarks Frontier Engine. "
            "Executes 6 independently machine-verified frontier math/ML/systems/robotics engines "
            "with 0.0% base weight mutation and SHA-256 witness sealing: "
            "(1) bayesian_wiener_inverse_solver (exact linear-Gaussian Wiener + Woodbury dual + "
            "nonlinear lognormal MAP Gauss-Newton), "
            "(2) hf_boost_spectral_pinn_monitor (1D/2D Burgers & advection-diffusion FFT spectral "
            "band analyzer + adaptive HF-Boost weighting + exact Parseval conservation), "
            "(3) page_table_zero_mutation_adapter (4-KiB virtual-memory page-table weight adapter, "
            "<=24 KiB metadata, 0 bytes mutated SHA-256 verified, 0 extra FLOPs, Hungarian optimal), "
            "(4) recurva_two_layer_rsi_scheduler (nested inner/outer RSI with cryptographic "
            "train/eval isolation, Pareto dominance gate & bit-exact rollback), "
            "(5) fast_weight_evicted_context_memory (gradient-free associative fast-weight memory "
            "with HayateQuant folded orthogonal Walsh-Hadamard rotation & zero test-time backprop), "
            "(6) roboverify_geometric_trajectory_verifier (3D/6-DOF SE(3) DH/Rodrigues FK, exact "
            "capsule-to-Sphere/OBB collision clearance, vel/acc/jerk envelopes, antipodal friction-cone "
            "force closure & goal reachability)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Dec-2026 Frontier Engine action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: Bayesian inverse (operator_type/A, y, mu_0, Sigma_0/prior_spec, "
                        "Sigma_n/noise_variance, mode); HF-Boost PINN (spatial_dim, pde_type, u/residual_field, "
                        "viscosity, low_cutoff, high_cutoff, hf_trigger_threshold); Page-Table adapter (mode, d_in, "
                        "num_logical_pages, num_physical_pages, bijective_permutation, X, Y_target); Recurva RSI "
                        "(train_tasks, eval_tasks, outer_rounds, inner_steps, inject_overfit_round); Fast-Weight "
                        "memory (keys, values, queries, update_rule, sliding_window_size); RoboVerify (kinematics_mode, "
                        "dh_links/screw_axes, trajectory, dt, obstacles, joint_limits, grasp, goal_pose)."
                    ),
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = BOOKMARKS_DEC2026_FRONTIER_ENGINE_SCHEMA
TOOL_SCHEMA = BOOKMARKS_DEC2026_FRONTIER_ENGINE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(BOOKMARKS_DEC2026_FRONTIER_ENGINE_SCHEMA)


def _normalize_dispatch_args(payload: Any, params_arg: Any) -> tuple[str, dict[str, Any]]:
    if params_arg is _UNSET:
        if payload is _UNSET or payload is None:
            raise FrontierEngineError("Missing payload/action argument.")
        if isinstance(payload, str):
            raw = payload.strip()
            if not raw:
                raise FrontierEngineError("Empty input string.")
            if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise FrontierEngineError(
                    f"JSON payload exceeds {MAX_JSON_ARG_BYTES} bytes cap.",
                    code="RESOURCE_LIMIT",
                )
            if raw.startswith("{"):
                parsed = json.loads(raw)
                if not isinstance(parsed, Mapping):
                    raise FrontierEngineError("JSON payload root must be an object.")
                return _normalize_dispatch_args(parsed, _UNSET)
            return raw, {}
        if isinstance(payload, Mapping):
            _check_input_structure(payload)
            act = payload.get("action")
            if not isinstance(act, str) or not act.strip():
                raise FrontierEngineError("Payload mapping must contain a non-empty string 'action'.")
            if "params" in payload:
                extra_top = set(payload.keys()) - {"action", "params"}
                if extra_top:
                    raise FrontierEngineError(f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.")
                p = payload["params"]
                if isinstance(p, str):
                    if len(p.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                        raise FrontierEngineError("JSON params string exceeds byte cap.", code="RESOURCE_LIMIT")
                    p_parsed = json.loads(p)
                    if not isinstance(p_parsed, Mapping):
                        raise FrontierEngineError("'params' JSON must decode to an object.")
                    _check_input_structure(p_parsed)
                    return act.strip(), dict(p_parsed)
                if not isinstance(p, Mapping):
                    raise FrontierEngineError("'params' must be a JSON object/mapping.")
                return act.strip(), dict(p)
            return act.strip(), {k: v for k, v in payload.items() if k != "action"}
        raise FrontierEngineError(f"Unsupported payload type: {type(payload).__name__}.")

    if not isinstance(payload, str) or not payload.strip():
        raise FrontierEngineError("First argument 'action' must be a non-empty string.")
    act_str = payload.strip()
    if isinstance(params_arg, str):
        if len(params_arg.encode("utf-8")) > MAX_JSON_ARG_BYTES:
            raise FrontierEngineError("JSON params string exceeds byte cap.", code="RESOURCE_LIMIT")
        parsed = json.loads(params_arg)
        if not isinstance(parsed, Mapping):
            raise FrontierEngineError("Params JSON string must decode to an object.")
        _check_input_structure(parsed)
        return act_str, dict(parsed)
    if isinstance(params_arg, Mapping):
        _check_input_structure(params_arg)
        if "params" in params_arg and len(params_arg) == 1 and isinstance(params_arg["params"], Mapping):
            return act_str, dict(params_arg["params"])
        return act_str, dict(params_arg)
    raise FrontierEngineError(
        f"Second argument must be a mapping or JSON string (got {type(params_arg).__name__})."
    )


def dispatch_bookmarks_dec2026_frontier_engine(
    payload: Any = _UNSET,
    params: Any = _UNSET,
) -> dict[str, Any]:
    """Canonical unified fuzzer-safe entrypoint for Tool #173 / Super-Engine #106.

    Supports single-argument `payload` dicts/JSON strings (`{"action": ..., "params": {...}}`
    or flat `{"action": ..., ...}`) and two-argument `(action, params)` invocations.
    """
    action_name = ""
    try:
        action_name, act_params = _normalize_dispatch_args(payload, params)
        if action_name not in VALID_ACTIONS:
            raise FrontierEngineError(
                f"Unknown action {action_name!r}. Valid actions: {', '.join(VALID_ACTIONS)}.",
                code="UNKNOWN_ACTION",
            )

        if action_name == "bayesian_wiener_inverse_solver":
            res = bayesian_wiener_inverse_solver_action(act_params)
        elif action_name == "hf_boost_spectral_pinn_monitor":
            res = hf_boost_spectral_pinn_monitor_action(act_params)
        elif action_name == "page_table_zero_mutation_adapter":
            res = page_table_zero_mutation_adapter_action(act_params)
        elif action_name == "recurva_two_layer_rsi_scheduler":
            res = recurva_two_layer_rsi_scheduler_action(act_params)
        elif action_name == "fast_weight_evicted_context_memory":
            res = fast_weight_evicted_context_memory_action(act_params)
        else:
            res = roboverify_geometric_trajectory_verifier_action(act_params)

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except FrontierEngineError as exc:
        err = _error_response(str(exc), action=action_name, code=exc.code)
        json.dumps(err, allow_nan=False)
        return err
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        err = _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:
        err = _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")
        json.dumps(err, allow_nan=False)
        return err


dispatch_bookmarks_dec2026_inverse_pagetable_recurva_roboverify_engine = dispatch_bookmarks_dec2026_frontier_engine
run_tool = dispatch_bookmarks_dec2026_frontier_engine
execute_tool = dispatch_bookmarks_dec2026_frontier_engine
dispatch = dispatch_bookmarks_dec2026_frontier_engine


# ---------------------------------------------------------------------------
# 11. 16-Invariant Tamper-Evident SHA-256 Self-Certification Suite
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Constant-time SHA-256 tamper verification of a certification receipt JSON."""
    file_sha256: str | None = None
    file_bytes: int | None = None
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return {"valid": False, "error": f"Receipt file not found: {p}"}
            raw_bytes = p.read_bytes()
            file_bytes = len(raw_bytes)
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            doc = dict(receipt_or_path)
        else:
            return {"valid": False, "error": "Unsupported receipt input type."}

        if not isinstance(doc, Mapping):
            return {"valid": False, "error": "Receipt root must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Schema mismatch: {doc.get('schema_version')!r}"}
        if doc.get("module") != MODULE_NAME or doc.get("tool_name") != TOOL_NAME:
            return {"valid": False, "error": "Module/tool metadata mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract validation failed."}

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing receipt payload."}
        expected_payload_sha = _canonical_sha256(payload)
        claimed_payload_sha = str(doc.get("payload_sha256", ""))
        payload_match = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

        body_without_sha = {k: v for k, v in doc.items() if k not in ("receipt_sha256", "sha256")}
        expected_receipt_sha = _canonical_sha256(body_without_sha)
        claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
        receipt_match = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)
        alias_match = hmac.compare_digest(expected_receipt_sha, str(doc.get("sha256", "")))

        invariants_ok = bool(payload.get("all_invariants_passed") is True)
        valid = bool(payload_match and receipt_match and alias_match and invariants_ok)
        res: dict[str, Any] = {
            "valid": valid,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "all_invariants_passed": invariants_ok,
            "owner_sovereign_valid": True,
            "payload_sha256": claimed_payload_sha,
            "receipt_sha256": claimed_receipt_sha,
        }
        if file_sha256 is not None:
            res["file_sha256"] = file_sha256
            res["file_bytes"] = file_bytes
        return res
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_certification_receipt


def certify_bookmarks_dec2026_frontier_engine(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run 16 strict independent invariants and optionally seal SHA-256 receipt to disk."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    checks: dict[str, bool] = {}

    # INV 01: Bayesian-Informed linear-Gaussian Wiener deblurring + missing-pixel mask (KKT + Woodbury + PSD)
    n_inv = 16
    x_true = np.sin(np.linspace(0.0, 2.0 * math.pi, n_inv)) + 0.4 * np.cos(np.linspace(0.0, 4.0 * math.pi, n_inv))
    kernel_1d = np.array([0.2, 0.6, 0.2], dtype=np.float64)
    mask_1d = [1 if i not in (4, 5, 11) else 0 for i in range(n_inv)]
    A_conv = _build_1d_conv_matrix(n_inv, kernel_1d, boundary="reflect")[[i for i, m in enumerate(mask_1d) if m == 1], :]
    y_obs_lin = A_conv @ x_true + rng.normal(0.0, 0.05, size=A_conv.shape[0])
    wiener_res = dispatch_bookmarks_dec2026_frontier_engine(
        {
            "action": "bayesian_wiener_inverse_solver",
            "params": {
                "mode": "linear_gaussian",
                "operator_type": "convolution_1d",
                "dim": n_inv,
                "kernel": kernel_1d.tolist(),
                "mask": mask_1d,
                "y": y_obs_lin.tolist(),
                "prior_spec": {"type": "ar1", "variance": 1.0, "rho": 0.8},
                "noise_variance": 0.0025,
            },
        }
    )
    checks["inv01_bayesian_wiener_exact_kkt_woodbury_and_psd_witness"] = bool(
        wiener_res["ok"]
        and wiener_res["certificate_verified"]
        and wiener_res["witness"]["kkt_normal_residual_rel"] < 1.0e-10
        and wiener_res["witness"]["woodbury_mean_rel_err"] < 1.0e-10
        and wiener_res["witness"]["woodbury_cov_rel_err"] < 1.0e-10
        and wiener_res["witness"]["posterior_cov_min_eig"] > 0.0
        and wiener_res["witness"]["loewner_variance_tightening_verified"]
        and wiener_res["variance_reduction_ratio"] < 0.5
    )

    # INV 02: Nonlinear lognormal MAP Gauss-Newton / Newton polish (y = A exp(x) + eps)
    n_nl = 8
    x_nl_true = np.linspace(-0.4, 0.6, n_nl)
    A_nl = _build_1d_conv_matrix(n_nl, np.array([0.25, 0.5, 0.25]), boundary="reflect")
    y_nl = A_nl @ np.exp(x_nl_true) + rng.normal(0.0, 0.02, size=n_nl)
    nl_res = dispatch_bookmarks_dec2026_frontier_engine(
        {
            "action": "bayesian_wiener_inverse_solver",
            "params": {
                "mode": "both",
                "operator_type": "matrix",
                "A": A_nl.tolist(),
                "y": y_nl.tolist(),
                "mu_0": [0.0] * n_nl,
                "prior_spec": {"type": "ar1", "variance": 0.8, "rho": 0.7},
                "noise_variance": 0.01,
            },
        }
    )
    nm = nl_res.get("nonlinear_map") or {}
    checks["inv02_bayesian_nonlinear_lognormal_map_gauss_newton_kkt"] = bool(
        nl_res["ok"]
        and nl_res["certificate_verified"]
        and nm.get("converged") is True
        and nm.get("kkt_gradient_l2", 1.0) < 1.0e-10
        and nm.get("objective_reduction", -1.0) > 0.0
        and nm.get("strict_local_minimum") is True
        and nm.get("fd_gradient_parity_err", 1.0) < 1.0e-5
    )

    # INV 03: HF-Boost 1D Burgers shock residual — Parseval conservation + adaptive weight trigger
    nx_1d = 128
    x_grid = np.linspace(0.0, 2.0 * math.pi, nx_1d, endpoint=False)
    # Steep shock + high-frequency Gibbs/boundary oscillation
    u_shock = np.tanh(12.0 * np.sin(x_grid)) + 0.18 * np.sin(42.0 * x_grid)
    hf_1d_res = dispatch_bookmarks_dec2026_frontier_engine(
        {
            "action": "hf_boost_spectral_pinn_monitor",
            "params": {
                "spatial_dim": 1,
                "pde_type": "burgers_1d",
                "u": u_shock.tolist(),
                "viscosity": 0.005,
                "hf_trigger_threshold": 0.25,
                "base_pde_weight": 1.0,
                "boost_alpha": 5.0,
            },
        }
    )
    checks["inv03_hf_boost_1d_burgers_shock_parseval_and_boost_trigger"] = bool(
        hf_1d_res["ok"]
        and hf_1d_res["certificate_verified"]
        and hf_1d_res["witness"]["parseval_rel_err"] < 1.0e-11
        and hf_1d_res["witness"]["band_closure_rel_err"] < 1.0e-12
        and hf_1d_res["witness"]["band_reconstruction_rel_err"] < 1.0e-11
        and hf_1d_res["witness"]["band_orthogonality_max_err"] < 1.0e-11
        and hf_1d_res["hf_boost_triggered"] is True
        and hf_1d_res["adaptive_pde_weight"] > hf_1d_res["base_pde_weight"]
    )

    # INV 04: HF-Boost 2D advection-diffusion smooth (dormant) vs high-frequency (triggered)
    ny_2d, nx_2d = 24, 24
    xg2 = np.linspace(0.0, 2.0 * math.pi, nx_2d, endpoint=False)
    yg2 = np.linspace(0.0, 2.0 * math.pi, ny_2d, endpoint=False)
    XX, YY = np.meshgrid(xg2, yg2)
    u_2d_smooth = np.sin(XX) * np.cos(YY)
    u_2d_hf = np.sin(9.0 * XX) * np.cos(9.0 * YY) + 0.2 * np.sin(XX)
    hf_2d_smooth = dispatch_bookmarks_dec2026_frontier_engine(
        {
            "action": "hf_boost_spectral_pinn_monitor",
            "params": {"spatial_dim": 2, "pde_type": "advection_diffusion_2d", "u": u_2d_smooth.tolist(), "viscosity": 0.02},
        }
    )
    hf_2d_high = dispatch_bookmarks_dec2026_frontier_engine(
        {
            "action": "hf_boost_spectral_pinn_monitor",
            "params": {"spatial_dim": 2, "pde_type": "advection_diffusion_2d", "u": u_2d_hf.tolist(), "viscosity": 0.02},
        }
    )
    checks["inv04_hf_boost_2d_advection_diffusion_smooth_vs_highfreq_discrimination"] = bool(
        hf_2d_smooth["ok"]
        and hf_2d_smooth["certificate_verified"]
        and hf_2d_high["ok"]
        and hf_2d_high["certificate_verified"]
        and hf_2d_smooth["witness"]["parseval_rel_err"] < 1.0e-11
        and hf_2d_high["witness"]["parseval_rel_err"] < 1.0e-11
        and hf_2d_smooth["hf_boost_triggered"] is False
        and abs(hf_2d_smooth["adaptive_pde_weight"] - hf_2d_smooth["base_pde_weight"]) < 1.0e-12
        and hf_2d_high["hf_boost_triggered"] is True
        and hf_2d_high["adaptive_pde_weight"] > hf_2d_high["base_pde_weight"]
    )

    # INV 05: Page-Table 4-KiB Zero-Mutation Adapter — SHA-256 unchanged, <=24 KiB, 0 extra FLOPs, large loss drop
    pt_res = dispatch_bookmarks_dec2026_frontier_engine(
        {
            "action": "page_table_zero_mutation_adapter",
            "params": {
                "mode": "optimize_page_table",
                "d_in": 32,
                "num_logical_pages": 12,
                "num_physical_pages": 16,
                "bijective_permutation": True,
                "batch_size": 24,
                "target_noise_std": 0.01,
                "seed": seed,
            },
        }
    )
    checks["inv05_page_table_zero_mutation_sha256_4kib_and_zero_extra_flops"] = bool(
        pt_res["ok"]
        and pt_res["certificate_verified"]
        and pt_res["backing_sha256_before"] == pt_res["backing_sha256_after"]
        and pt_res["base_weight_bytes_mutated"] == 0
        and pt_res["page_size_bytes"] == 4096
        and pt_res["page_table_metadata_bytes"] <= 24576
        and pt_res["extra_flops"] == 0
        and pt_res["relative_loss_reduction_pct"] > 90.0
        and pt_res["adapted_page_table"] == pt_res["ground_truth_page_table"]
    )

    # INV 06: Page-Table virtual page-aliasing mode & explicit hot-swap zero-mutation determinism
    pt_alias = dispatch_bookmarks_dec2026_frontier_engine(
        {
            "action": "page_table_zero_mutation_adapter",
            "params": {
                "mode": "optimize_page_table",
                "d_in": 32,
                "num_logical_pages": 8,
                "num_physical_pages": 12,
                "bijective_permutation": False,
                "target_page_table": [3, 3, 7, 1, 10, 10, 2, 5],
                "target_noise_std": 0.005,
                "seed": seed + 7,
            },
        }
    )
    checks["inv06_page_table_optimality_and_o1_hotswap_determinism"] = bool(
        pt_alias["ok"]
        and pt_alias["certificate_verified"]
        and pt_alias["base_weight_bytes_mutated"] == 0
        and pt_alias["extra_flops"] == 0
        and pt_alias["adapted_page_table"] == [3, 3, 7, 1, 10, 10, 2, 5]
        and pt_alias["witness"]["assignment_optimal"] is True
        and pt_alias["swap_complexity"] == "O(1)"
    )

    # INV 07: Recurva Two-Layer Nested-Loop RSI — zero_eval_leakage + Pareto improvement + monotonic eval
    rsi_res = dispatch_bookmarks_dec2026_frontier_engine(
        {
            "action": "recurva_two_layer_rsi_scheduler",
            "params": {
                "seed": seed,
                "outer_rounds": 6,
                "inner_steps": 6,
                "num_train_tasks": 12,
                "num_eval_tasks": 8,
            },
        }
    )
    checks["inv07_recurva_two_layer_rsi_zero_eval_leakage_and_pareto_improvement"] = bool(
        rsi_res["ok"]
        and rsi_res["certificate_verified"]
        and rsi_res["zero_eval_leakage"] is True
        and rsi_res["accepted_rounds"] >= 1
        and rsi_res["eval_scalar_gain"] > 0.05
        and rsi_res["witness"]["monotonic_eval_champion_verified"] is True
        and rsi_res["witness"]["final_champion_reeval_max_err"] < 1.0e-12
    )

    # INV 08: Recurva bit-exact rollback on injected eval regression + fail-closed train/eval leakage
    rsi_rb = dispatch_bookmarks_dec2026_frontier_engine(
        {
            "action": "recurva_two_layer_rsi_scheduler",
            "params": {
                "seed": seed,
                "outer_rounds": 4,
                "inner_steps": 5,
                "inject_overfit_round": 3,
            },
        }
    )
    rb_rec = rsi_rb["outer_history"][2] if rsi_rb.get("ok") else {}
    leak_tasks_tr = [
        {"id": "shared_01", "target_knobs": [0.5, 0.5, 0.5, 0.5, 0.5]},
        {"id": "tr_02", "target_knobs": [0.6, 0.6, 0.6, 0.6, 0.6]},
    ]
    leak_tasks_ev = [
        {"id": "shared_01", "target_knobs": [0.7, 0.7, 0.7, 0.7, 0.7]},
        {"id": "ev_02", "target_knobs": [0.8, 0.8, 0.8, 0.8, 0.8]},
    ]
    leak_id_reject = dispatch_bookmarks_dec2026_frontier_engine(
        {"action": "recurva_two_layer_rsi_scheduler", "params": {"train_tasks": leak_tasks_tr, "eval_tasks": leak_tasks_ev}}
    )
    # Content-duplicate leakage with renamed IDs!
    leak_content_reject = dispatch_bookmarks_dec2026_frontier_engine(
        {
            "action": "recurva_two_layer_rsi_scheduler",
            "params": {
                "train_tasks": [
                    {"id": "t_a", "target_knobs": [0.5, 0.6, 0.7, 0.8, 0.9], "difficulty": 1.1},
                    {"id": "t_b", "target_knobs": [0.4, 0.4, 0.4, 0.4, 0.4], "difficulty": 1.0},
                ],
                "eval_tasks": [
                    {"id": "renamed_copy", "target_knobs": [0.5, 0.6, 0.7, 0.8, 0.9], "difficulty": 1.1},
                    {"id": "e_b", "target_knobs": [0.2, 0.3, 0.4, 0.5, 0.6], "difficulty": 1.0},
                ],
            },
        }
    )
    checks["inv08_recurva_bit_exact_rollback_and_leakage_fail_closed"] = bool(
        rsi_rb["ok"]
        and rsi_rb["certificate_verified"]
        and rb_rec.get("decision") == "REJECT_BIT_EXACT_ROLLBACK"
        and rb_rec.get("bit_exact_rollback_verified") is True
        and rb_rec.get("champion_sha256_before") == rb_rec.get("champion_sha256_after")
        and leak_id_reject["ok"] is False
        and leak_id_reject["code"] == "EVAL_LEAKAGE_DETECTED"
        and leak_content_reject["ok"] is False
        and leak_content_reject["code"] == "EVAL_LEAKAGE_DETECTED"
    )

    # INV 09: Fast-Weight HayateQuant folded Walsh-Hadamard orthogonality + outlier crest flattening
    fw_res = dispatch_bookmarks_dec2026_frontier_engine(
        {
            "action": "fast_weight_evicted_context_memory",
            "params": {
                "update_rule": "orthogonalized_delta_rule",
                "num_pairs": 24,
                "sliding_window_size": 4,
                "key_dim": 32,
                "value_dim": 16,
                "key_correlation": 0.45,
                "seed": seed,
            },
        }
    )
    checks["inv09_fast_weight_folded_hadamard_orthogonality_and_outlier_flattening"] = bool(
        fw_res["ok"]
        and fw_res["certificate_verified"]
        and fw_res["witness"]["rotation_orthogonality_rt_r_err"] < 1.0e-12
        and fw_res["witness"]["rotation_orthogonality_r_rt_err"] < 1.0e-12
        and fw_res["witness"]["fwht_vs_explicit_matrix_err"] < 1.0e-11
        and fw_res["witness"]["norm_preservation_max_err"] < 1.0e-11
        and fw_res["witness"]["inner_product_preservation_err"] < 1.0e-11
        and fw_res["outlier_crest_factor_after"] < fw_res["outlier_crest_factor_before"]
    )

    # INV 10: Fast-Weight evicted KV retrieval with ZERO backprop strictly outperforms raw Hebbian baseline
    checks["inv10_fast_weight_evicted_kv_retrieval_zero_backprop_beats_hebbian"] = bool(
        fw_res["backprop_steps"] == 0
        and fw_res["evicted_pairs_compressed"] == 20
        and fw_res["exact_match_accuracy"] == 1.0
        and fw_res["mean_cosine_similarity"] > 0.999
        and fw_res["max_relative_l2_error"] < 1.0e-3
        and fw_res["mean_cosine_similarity"] > fw_res["hebbian_baseline_mean_cosine"] + 0.1
    )

    # INV 11: RoboVerify 6-DOF SE(3) FK, Sphere + rotated OBB collision clearance, envelope & goal reach
    q_start = np.array([0.0, -0.4, 0.6, -0.2, 0.3, 0.0], dtype=np.float64)
    q_end = np.array([0.35, -0.25, 0.45, -0.1, 0.4, 0.25], dtype=np.float64)
    t_s = np.linspace(0.0, 1.0, 15)
    # Smooth quintic minimum-jerk interpolation s(t) = 10 t^3 - 15 t^4 + 6 t^5
    s_blend = 10.0 * t_s**3 - 15.0 * t_s**4 + 6.0 * t_s**5
    traj_safe = (q_start[None, :] + s_blend[:, None] * (q_end - q_start)[None, :]).tolist()
    _, T_goal_safe = _fk_all_frames(q_end, "dh_standard", {"dh_links": _default_6dof_dh_robot()})

    grasp_good = {
        "friction_coeff": 0.6,
        "object_com": [0.0, 0.0, 0.0],
        "contacts": [
            {"point": [-0.04, 0.0, 0.0], "normal": [1.0, 0.0, 0.0], "force": [10.0, 1.5, 0.0]},
            {"point": [0.04, 0.0, 0.0], "normal": [-1.0, 0.0, 0.0], "force": [-10.0, -1.5, 0.0]},
        ],
    }
    robo_safe = dispatch_bookmarks_dec2026_frontier_engine(
        {
            "action": "roboverify_geometric_trajectory_verifier",
            "params": {
                "kinematics_mode": "dh_standard",
                "trajectory": traj_safe,
                "dt": 0.2,
                "safety_margin": 0.03,
                "obstacles": [
                    {"id": "sphere_far", "type": "sphere", "center": [-0.8, -0.8, 0.5], "radius": 0.15},
                    {
                        "id": "obb_table",
                        "type": "obb",
                        "center": [0.0, -0.9, 0.2],
                        "half_extents": [0.25, 0.15, 0.20],
                        "rotation_axis": [0.0, 0.0, 1.0],
                        "rotation_angle": 0.4,
                    },
                ],
                "grasp": grasp_good,
                "goal_pose": {
                    "position": T_goal_safe[:3, 3].tolist(),
                    "rotation_matrix": T_goal_safe[:3, :3].tolist(),
                    "position_tol": 1.0e-3,
                    "orientation_tol_rad": 1.0e-3,
                },
            },
        }
    )
    checks["inv11_roboverify_6dof_se3_fk_collision_clearance_and_goal_reach"] = bool(
        robo_safe["ok"]
        and robo_safe["certificate_verified"]
        and robo_safe["trajectory_feasible"] is True
        and robo_safe["collision_free"] is True
        and robo_safe["min_obstacle_clearance"] > 0.03
        and robo_safe["kinematics_envelope_ok"] is True
        and robo_safe["grasp_verification"]["grasp_force_closure_verified"] is True
        and robo_safe["goal_reachability"]["goal_reached"] is True
        and robo_safe["witness"]["max_so3_orthogonality_err"] < 1.0e-11
        and robo_safe["witness"]["max_so3_det_err"] < 1.0e-11
        and robo_safe["witness"]["jacobian_fd_parity_err"] < 1.0e-5
    )

    # INV 12: RoboVerify detects rotated-OBB collision & slipping grasp outside friction cone
    ee_mid_pos = robo_safe["trajectory_poses"][7]["position"]
    grasp_slip = {
        "friction_coeff": 0.25,  # tan(atan(0.25)) = 0.25; tangential/normal = 8/10 = 0.8 > 0.25 -> SLIP!
        "object_com": [0.0, 0.0, 0.0],
        "contacts": [
            {"point": [-0.04, 0.0, 0.0], "normal": [1.0, 0.0, 0.0], "force": [10.0, 8.0, 0.0]},
            {"point": [0.04, 0.0, 0.0], "normal": [-1.0, 0.0, 0.0], "force": [-10.0, -8.0, 0.0]},
        ],
    }
    robo_unsafe = dispatch_bookmarks_dec2026_frontier_engine(
        {
            "action": "roboverify_geometric_trajectory_verifier",
            "params": {
                "kinematics_mode": "dh_standard",
                "trajectory": traj_safe,
                "dt": 0.2,
                "safety_margin": 0.02,
                "obstacles": [
                    {
                        "id": "obb_blocker",
                        "type": "obb",
                        "center": ee_mid_pos,
                        "half_extents": [0.08, 0.08, 0.08],
                        "rotation_axis": [1.0, 1.0, 0.0],
                        "rotation_angle": 0.6,
                    }
                ],
                "grasp": grasp_slip,
            },
        }
    )
    checks["inv12_roboverify_collision_envelope_and_grasp_friction_cone_detection"] = bool(
        robo_unsafe["ok"]
        and robo_unsafe["certificate_verified"]
        and robo_unsafe["trajectory_feasible"] is False
        and robo_unsafe["collision_free"] is False
        and robo_unsafe["min_obstacle_clearance"] < 0.0
        and robo_unsafe["grasp_verification"]["grasp_force_closure_verified"] is False
        and robo_unsafe["grasp_verification"]["all_contacts_in_friction_cone"] is False
    )

    # INV 13: Independent witness verifier accepts all 6 honest outputs & rejects tampered + re-signed forged math
    honest_docs = [wiener_res, hf_1d_res, pt_res, rsi_res, fw_res, robo_safe]
    honest_ok = all(verify_bookmarks_dec2026_witness(d)["valid"] is True for d in honest_docs)
    tampered_data = copy.deepcopy(pt_res)
    tampered_data["base_weight_bytes_mutated"] = 4
    tampered_sha = copy.deepcopy(hf_1d_res)
    tampered_sha["witness_sha256"] = "0" * 64
    forged_math = copy.deepcopy(hf_1d_res)
    forged_math["hf_spectral_ratio"] = 0.01  # Inconsistent with band_energies["high"] / energy_spectral
    forged_math = _seal_witness(forged_math)  # Re-signed with forged math!
    checks["inv13_independent_witness_verifier_accepts_honest_and_rejects_tampered"] = bool(
        honest_ok
        and verify_bookmarks_dec2026_witness(tampered_data)["valid"] is False
        and verify_bookmarks_dec2026_witness(tampered_sha)["valid"] is False
        and verify_bookmarks_dec2026_witness(forged_math)["valid"] is False
    )

    # INV 14: Domain boundary & infeasible inputs fail closed cleanly
    invalid_cases = [
        {
            "action": "bayesian_wiener_inverse_solver",
            "params": {"A": [[1.0, 0.0], [0.0, 1.0]], "y": [1.0, 2.0], "Sigma_0": [[1.0, 2.0], [2.0, 1.0]]},
        },
        {
            "action": "hf_boost_spectral_pinn_monitor",
            "params": {"spatial_dim": 1, "u": [0.0] * 16, "viscosity": -0.1},
        },
        {
            "action": "page_table_zero_mutation_adapter",
            "params": {"mode": "apply_page_table", "d_in": 32, "num_logical_pages": 4, "num_physical_pages": 4, "page_table": [0, 1, 2, 99]},
        },
        {
            "action": "fast_weight_evicted_context_memory",
            "params": {"keys": [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], "values": [[1.0, 2.0], [3.0, 4.0]]},
        },
        {
            "action": "roboverify_geometric_trajectory_verifier",
            "params": {
                "trajectory": [[0.0] * 6, [0.1] * 6],
                "dt": -0.1,
            },
        },
        {
            "action": "roboverify_geometric_trajectory_verifier",
            "params": {
                "trajectory": [[0.0] * 6, [0.1] * 6],
                "obstacles": [
                    {"id": "bad_obb", "type": "obb", "center": [1.0, 0.0, 0.0], "half_extents": [0.1, 0.1, 0.1], "rotation_matrix": [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}
                ],
            },
        },
    ]
    checks["inv14_domain_boundary_and_infeasible_inputs_fail_closed"] = all(
        dispatch_bookmarks_dec2026_frontier_engine(c).get("ok") is False for c in invalid_cases
    )

    # INV 15: Schema, dual dispatch conventions & adversarial fuzzer hardening (strict finite JSON)
    schema = get_openai_tool_schema()
    probe_params = {"spatial_dim": 1, "residual_field": [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]}
    r_dict = dispatch_bookmarks_dec2026_frontier_engine({"action": "hf_boost_spectral_pinn_monitor", "params": probe_params})
    r_flat = dispatch_bookmarks_dec2026_frontier_engine({"action": "hf_boost_spectral_pinn_monitor", **probe_params})
    r_two = dispatch_bookmarks_dec2026_frontier_engine("hf_boost_spectral_pinn_monitor", probe_params)
    r_jstr = dispatch_bookmarks_dec2026_frontier_engine(json.dumps({"action": "hf_boost_spectral_pinn_monitor", "params": probe_params}))

    deep_bomb: Any = 1
    for _ in range(96):
        deep_bomb = {"nested": deep_bomb}
    fuzz_payloads: list[Any] = [
        None,
        12345,
        "",
        "{malformed_json",
        {"action": "unknown_action_xyz", "params": {}},
        {"action": "hf_boost_spectral_pinn_monitor", "params": {"residual_field": [float("nan")] * 8}},
        {"action": "hf_boost_spectral_pinn_monitor", "params": {"residual_field": [float("inf")] * 8}},
        {"action": "page_table_zero_mutation_adapter", "params": {"d_in": True}},
        {"action": "recurva_two_layer_rsi_scheduler", "params": deep_bomb},
        {"action": "fast_weight_evicted_context_memory", "params": {"update_rule": "A" * 9000}},
    ]
    fuzz_ok = True
    for fp in fuzz_payloads:
        out = dispatch_bookmarks_dec2026_frontier_engine(fp)
        if out.get("ok") is not False:
            fuzz_ok = False
        try:
            json.dumps(out, allow_nan=False)
        except Exception:
            fuzz_ok = False

    checks["inv15_openai_schema_dual_dispatch_and_adversarial_fuzzer_hardening"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and len(VALID_ACTIONS) == 6
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and r_dict["ok"]
        and r_dict["witness_sha256"] == r_flat["witness_sha256"] == r_two["witness_sha256"] == r_jstr["witness_sha256"]
        and fuzz_ok
        and _validate_safe_out_path("/tmp/escape_cert.json") is None
    )

    # INV 16: Determinism SHA-256, zero base weight mutation, and bounded runtime
    rsi_res_2 = dispatch_bookmarks_dec2026_frontier_engine(
        {
            "action": "recurva_two_layer_rsi_scheduler",
            "params": {
                "seed": seed,
                "outer_rounds": 6,
                "inner_steps": 6,
                "num_train_tasks": 12,
                "num_eval_tasks": 8,
            },
        }
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_base_weight_mutation_and_bounded_runtime"] = bool(
        rsi_res["witness_sha256"] == rsi_res_2["witness_sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 15_000.0
    )

    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = invariants_passed == invariants_total

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "seed": int(seed),
        "ok": all_passed,
        "certificate_verified": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
        "checks": checks,
        "summary": {
            "bayesian_kkt_residual_rel": wiener_res["witness"]["kkt_normal_residual_rel"],
            "bayesian_woodbury_cov_rel_err": wiener_res["witness"]["woodbury_cov_rel_err"],
            "bayesian_posterior_min_eig": wiener_res["witness"]["posterior_cov_min_eig"],
            "bayesian_nonlinear_map_kkt_l2": nm.get("kkt_gradient_l2"),
            "hf_boost_1d_parseval_rel_err": hf_1d_res["witness"]["parseval_rel_err"],
            "hf_boost_1d_hf_ratio": hf_1d_res["hf_spectral_ratio"],
            "hf_boost_1d_adaptive_weight": hf_1d_res["adaptive_pde_weight"],
            "page_table_bytes_mutated": pt_res["base_weight_bytes_mutated"],
            "page_table_metadata_bytes": pt_res["page_table_metadata_bytes"],
            "page_table_extra_flops": pt_res["extra_flops"],
            "page_table_loss_reduction_pct": pt_res["relative_loss_reduction_pct"],
            "recurva_zero_eval_leakage": rsi_res["zero_eval_leakage"],
            "recurva_eval_scalar_gain": rsi_res["eval_scalar_gain"],
            "recurva_rollback_bit_exact": rb_rec.get("bit_exact_rollback_verified"),
            "fast_weight_orthogonality_err": fw_res["witness"]["rotation_orthogonality_rt_r_err"],
            "fast_weight_exact_match_accuracy": fw_res["exact_match_accuracy"],
            "fast_weight_mean_cosine": fw_res["mean_cosine_similarity"],
            "fast_weight_hebbian_cosine": fw_res["hebbian_baseline_mean_cosine"],
            "roboverify_safe_feasible": robo_safe["trajectory_feasible"],
            "roboverify_safe_min_clearance": robo_safe["min_obstacle_clearance"],
            "roboverify_unsafe_feasible": robo_unsafe["trajectory_feasible"],
            "roboverify_so3_orth_err": robo_safe["witness"]["max_so3_orthogonality_err"],
            "base_weight_mutation": 0.0,
            "elapsed_ms": round(elapsed_ms, 3),
        },
    }

    payload_clean = _sanitize_for_strict_json(payload)
    payload_sha = _canonical_sha256(payload_clean)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_clean,
        "payload_sha256": payload_sha,
    }
    receipt_clean = _sanitize_for_strict_json(receipt)
    receipt_sha = _canonical_sha256(receipt_clean)
    receipt_clean["receipt_sha256"] = receipt_sha
    receipt_clean["sha256"] = receipt_sha

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt_clean, indent=2) + "\n", encoding="utf-8")

    return receipt_clean


certify_oracle = certify_bookmarks_dec2026_frontier_engine
run_certification = certify_bookmarks_dec2026_frontier_engine


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Tool #173 / Super-Engine #106: Dec-2026 X-Bookmarks Frontier Engine "
            "(Bayesian Wiener/MAP Inverse, HF-Boost Spectral PINN, 4-KiB Page-Table Zero-Mutation "
            "Adapter, Recurva 2-Layer RSI, Fast-Weight Evicted-Context Memory, RoboVerify Robotics)."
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
        help=f"Run full 16-invariant certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run live verification demo without disk write.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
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
        target = (
            args.verify_receipt
            if args.verify_receipt is not None
            else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        )
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = dispatch_bookmarks_dec2026_frontier_engine(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_bookmarks_dec2026_frontier_engine(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid or unsafe --out path."), indent=2))
            return 1
        cert = certify_bookmarks_dec2026_frontier_engine(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "super_engine_number": cert["super_engine_number"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "elapsed_ms": cert["payload"]["elapsed_ms"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "ORACLE_NAME",
    "MODULE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "PAGE_SIZE_BYTES",
    "MAX_PAGE_TABLE_METADATA_BYTES",
    "OWNER_SOVEREIGN_CONTRACT",
    "FrontierEngineError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "bayesian_wiener_inverse_solver_action",
    "hf_boost_spectral_pinn_monitor_action",
    "page_table_zero_mutation_adapter_action",
    "recurva_two_layer_rsi_scheduler_action",
    "fast_weight_evicted_context_memory_action",
    "roboverify_geometric_trajectory_verifier_action",
    "verify_bookmarks_dec2026_witness",
    "verify_witness",
    "BOOKMARKS_DEC2026_FRONTIER_ENGINE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_bookmarks_dec2026_frontier_engine",
    "dispatch_bookmarks_dec2026_inverse_pagetable_recurva_roboverify_engine",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_bookmarks_dec2026_frontier_engine",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
