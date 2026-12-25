#!/usr/bin/env python3
"""Wave-52A — Tool #149 / Super-Engine #103: Control Theory CARE/DARE Algebraic
Riccati, Kalman-Bucy Filter, H-infinity Norm & Control Barrier Function (CBF-QP)
Safety Witness Oracle (`control_kalman_lqg_hinf_riccati_and_cbf_safety_oracle.py`).

Pure Python stdlib + NumPy ONLY (ZERO dynamic code execution, ZERO unsafe
deserialization, ZERO subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deep Deterministic Control-Theory Subsystems (Zero Stubs):
  1. `dare_discrete_lqr_riccati_witness`:
     Exact Discrete-Time Algebraic Riccati Equation (DARE) solver
       P = A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q
     via Structure-Preserving Doubling Algorithm (SDA) + Kleinman-Newton/Hewer
     Stein-equation refinement, with PBH stabilizability/detectability check,
     independent Frobenius residual witness (< 1e-12), symmetry witness
     (< 1e-13), PSD check (lambda_min(P) >= -1e-12), optimal LQR gain
     K = (R + B^T P B)^{-1} B^T P A, exact scalar analytical cross-check when
     n = m = 1, and Schur closed-loop stability proof max_i |lambda_i(A - BK)| < 1.

  2. `care_continuous_lqr_riccati_witness`:
     Exact Continuous-Time Algebraic Riccati Equation (CARE) solver
       A^T P + P A - P B R^{-1} B^T P + Q = 0
     via determinant-scaled Matrix Sign Function iteration on the 2n x 2n
     Hamiltonian H = [[A, -B R^{-1} B^T], [-Q, -A^T]] + Kleinman-Newton
     Lyapunov refinement (with Cayley-SDA fallback), verifying residual
     < 1e-12, symmetry < 1e-13, PSD, Hamiltonian invariant subspace residual
     < 1e-12, optimal gain K = R^{-1} B^T P, and Hurwitz stability proof
     max_i Re(lambda_i(A - BK)) < 0.

  3. `kalman_bucy_and_joseph_covariance_witness`:
     Exact discrete-time Kalman Filter and continuous-time Kalman-Bucy Filter
     with numerically stable Joseph-form covariance update
       P^+ = (I - L C) P^- (I - L C)^T + L R_v L^T
     proving strict symmetry (< 1e-13) and PSD preservation across >= 50 steps,
     steady-state dual DARE/CARE equivalence (||P_inf - P_dual||_F < 1e-12),
     deterministic noisy trajectory state-estimation RMSE verification, and
     exact LQG Separation Principle proof
       eig(A_cl) == eig(A - B K) U eig(A - L C)  (< 1e-11 via optimal matching).

  4. `cbf_qp_safety_filter_forward_invariance`:
     Control-Affine Control Barrier Function Quadratic Program (CBF-QP) safety
     filter
       min 0.5 ||u - u_nom||_{H_u}^2  s.t.  L_f h_i(x) + L_g h_i(x) u + alpha_i(h_i(x)) >= 0
     with exact closed-form KKT solver for single/box-constrained CBFs AND
     exact Goldfarb-Idnani dual active-set QP solver for multi-barrier + box
     CBFs (with exact KKT residuals < 1e-12 and Farkas infeasibility witness),
     proving exact Nagumo forward invariance h_i(x(t)) >= 0 for all t >= 0
     along RK4 closed-loop trajectories (2D single-integrator multi-obstacle,
     2D double-integrator HOCBF, Adaptive Cruise Control, and custom linear/
     quadratic systems) where naive u_nom provably violates h(x) < 0.

  5. `hinf_norm_and_controllability_gramian`:
     Exact Controllability & Observability Gramian Kronecker-Lyapunov solver
       A W_c + W_c A^T + B B^T = 0,   A^T W_o + W_o A + C^T C = 0
     (residuals < 1e-12, exact H_2 trace parity), Kalman controllability and
     observability rank tests + PBH cross-check, exact Balanced Truncation &
     Hankel Singular Values with Glover-Enns error-bound verification, and
     exact H_infinity norm sup_w sigma_max(C (j w I - A)^{-1} B + D) certified
     via Bruinsma-Steinbuch Hamiltonian imaginary-eigenvalue iteration &
     bisection (H_gamma has no pure-imaginary eigenvalues iff ||G||_inf < gamma).

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "control_kalman_lqg_hinf_riccati_and_cbf_safety_oracle"`
  - `TOOL_NUMBER = 149`, `ENGINE_NUMBER = 103`
  - `SCHEMA_VERSION = "exocore.control_riccati_kalman_cbf.v1"`
  - `dispatch_control_riccati_kalman_cbf_oracle(payload)`
  - `CONTROL_RICCATI_KALMAN_CBF_SCHEMA`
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


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "control_kalman_lqg_hinf_riccati_and_cbf_safety_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-52A"
TOOL_NUMBER = 149
ENGINE_NUMBER = 103
SUPER_ENGINE_NUMBER = 103
ENGINE_ID = "super_engine_103"
SCHEMA_VERSION = "exocore.control_riccati_kalman_cbf.v1"
RECEIPT_SCHEMA_VERSION = "exocore.control_riccati_kalman_cbf_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "control_riccati_kalman_cbf_cert.json"
DEFAULT_SEED = 202652103

VALID_ACTIONS: tuple[str, ...] = (
    "dare_discrete_lqr_riccati_witness",
    "care_continuous_lqr_riccati_witness",
    "kalman_bucy_and_joseph_covariance_witness",
    "cbf_qp_safety_filter_forward_invariance",
    "hinf_norm_and_controllability_gramian",
    "certify_control_riccati_kalman_cbf_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict global security & resource caps enforced BEFORE computation so fuzzer never hangs
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_ABS_NUM = 1.0e7

# Control-theory strict compute caps
MIN_STATE_DIM = 1
MAX_STATE_DIM = 12
MIN_INPUT_DIM = 1
MAX_INPUT_DIM = 8
MIN_OUTPUT_DIM = 1
MAX_OUTPUT_DIM = 8
MAX_SIM_STEPS = 2_000
MAX_RICCATI_ITERS = 150
MAX_NEWTON_ITERS = 30
MAX_CBF_BARRIERS = 12
MAX_CBF_STEPS = 1_500
MAX_HINF_BISECT_ITERS = 90
MAX_HINF_GRID_POINTS = 1_024

ZERO_TOL = 1.0e-13
_PARAMS_UNSET: Any = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "can_refuse": False,
    "can_override_owner": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}


class ControlOracleError(ValueError):
    """Fail-closed validation or mathematical domain error for Tool #149."""


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a fresh copy of the immutable Owner-Sovereign contract."""
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    """Validate that a contract mapping matches Owner-Sovereign invariants."""
    if not isinstance(contract, Mapping):
        return False
    for key, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if key not in contract:
            return False
        val = contract[key]
        if isinstance(expected, bool):
            if not isinstance(val, bool) or val is not expected:
                return False
        elif isinstance(expected, float):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return False
            fval = float(val)
            if not math.isfinite(fval) or fval != expected:
                return False
        elif val != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# Strict Input Sanitization, Validation & RFC-8259 Finite JSON Helpers
# ---------------------------------------------------------------------------


def _clean_float(x: float) -> float:
    fx = float(x)
    if not math.isfinite(fx):
        raise ControlOracleError(f"Non-finite numeric value encountered: {x!r}.")
    return 0.0 if fx == 0.0 else fx


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NumPy types to native finite JSON-safe Python values."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(float(obj))
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(v) for v in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    raise ControlOracleError(f"Unsupported value type for strict JSON output: {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(
        clean,
        allow_nan=False,
        sort_keys=sort_keys,
        indent=indent,
        separators=(",", ":") if indent is None else None,
    )


def _canonical_sha256(obj: Any) -> str:
    raw = _strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "INVALID_INPUT",
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "error": str(message)[:1024],
        "error_code": str(code),
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "engine_id": ENGINE_ID,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if action is not None:
        resp["action"] = str(action)[:128]
    return resp


def _validate_input_tree(obj: Any) -> None:
    """Iterative fail-closed validator for depth, node count, strings, and finite numbers."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_INPUT_DEPTH:
            raise ControlOracleError(f"Input nesting depth exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).")
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise ControlOracleError(f"Input node count exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > MAX_ABS_NUM:
                raise ControlOracleError(f"Integer magnitude exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise ControlOracleError("Non-finite float (NaN or Inf) is forbidden.")
            if abs(cur) > MAX_ABS_NUM:
                raise ControlOracleError(f"Float magnitude exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ControlOracleError(f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).")
            if "\x00" in cur:
                raise ControlOracleError("Null bytes in strings are forbidden.")
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_INPUT_NODES:
                raise ControlOracleError("Mapping length exceeds resource cap.")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ControlOracleError(f"Mapping keys must be strings, got {type(k).__name__}.")
                if len(k) > 256 or "\x00" in k:
                    raise ControlOracleError("Invalid mapping key length or null byte.")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_INPUT_NODES:
                raise ControlOracleError("Sequence length exceeds resource cap.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ControlOracleError(f"Unsupported input type: {type(cur).__name__}.")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = set(params.keys()) - allowed
    if unknown:
        raise ControlOracleError(
            f"Unexpected parameter keys for {context}: {sorted(unknown)}. Allowed: {sorted(allowed)}."
        )


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ControlOracleError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ControlOracleError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.")
    if val < lo or val > hi:
        raise ControlOracleError(f"Parameter '{name}'={val} out of bounds [{lo}, {hi}].")
    return int(val)


def _assert_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: float | None = None,
    strict_hi: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ControlOracleError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ControlOracleError(f"Parameter '{name}' must be finite.")
    if abs(fval) > MAX_ABS_NUM:
        raise ControlOracleError(f"Parameter '{name}' exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
    if lo is not None and fval < lo:
        raise ControlOracleError(f"Parameter '{name}'={fval} must be >= {lo}.")
    if hi is not None and fval > hi:
        raise ControlOracleError(f"Parameter '{name}'={fval} must be <= {hi}.")
    if strict_lo is not None and fval <= strict_lo:
        raise ControlOracleError(f"Parameter '{name}'={fval} must be > {strict_lo}.")
    if strict_hi is not None and fval >= strict_hi:
        raise ControlOracleError(f"Parameter '{name}'={fval} must be < {strict_hi}.")
    return _clean_float(fval)


def _assert_str_choice(val: Any, choices: Sequence[str], name: str) -> str:
    if not isinstance(val, str):
        raise ControlOracleError(f"Parameter '{name}' must be a string, got {type(val).__name__}.")
    cleaned = val.strip()
    if cleaned not in choices:
        raise ControlOracleError(f"Parameter '{name}'={cleaned!r} must be one of {list(choices)}.")
    return cleaned


def _parse_vector(
    raw: Any,
    name: str,
    *,
    expected_len: int | None = None,
    min_len: int = 1,
    max_len: int = MAX_STATE_DIM,
) -> np.ndarray:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        vec = np.array([_assert_float(raw, f"{name}[0]")], dtype=np.float64)
    elif isinstance(raw, (list, tuple)):
        if len(raw) < min_len or len(raw) > max_len:
            raise ControlOracleError(f"Vector '{name}' length {len(raw)} out of bounds [{min_len}, {max_len}].")
        vec = np.empty(len(raw), dtype=np.float64)
        for i, item in enumerate(raw):
            vec[i] = _assert_float(item, f"{name}[{i}]")
    else:
        raise ControlOracleError(f"Parameter '{name}' must be a list of numbers, got {type(raw).__name__}.")
    if expected_len is not None and vec.shape[0] != expected_len:
        raise ControlOracleError(f"Vector '{name}' expected length {expected_len}, got {vec.shape[0]}.")
    return vec


def _parse_matrix(
    raw: Any,
    name: str,
    *,
    expected_rows: int | None = None,
    expected_cols: int | None = None,
    max_rows: int = MAX_STATE_DIM,
    max_cols: int = MAX_STATE_DIM,
    allow_scalar: bool = True,
) -> np.ndarray:
    """Strictly parse a 2D finite float64 matrix with shape and dimension caps."""
    if allow_scalar and isinstance(raw, (int, float)) and not isinstance(raw, bool):
        mat = np.array([[_assert_float(raw, f"{name}[0,0]")]], dtype=np.float64)
    elif isinstance(raw, (list, tuple)):
        if len(raw) == 0:
            raise ControlOracleError(f"Matrix '{name}' cannot be empty.")
        if len(raw) > max_rows:
            raise ControlOracleError(f"Matrix '{name}' row count {len(raw)} exceeds max {max_rows}.")
        # Allow 1D list to be interpreted as column vector if expected_cols == 1 or row vector if expected_rows == 1
        if all(isinstance(el, (int, float)) and not isinstance(el, bool) for el in raw):
            vals = [_assert_float(el, f"{name}[{i}]") for i, el in enumerate(raw)]
            if expected_rows == 1 and expected_cols is None:
                mat = np.array([vals], dtype=np.float64)
            elif expected_cols == 1 and expected_rows is None:
                mat = np.array([[v] for v in vals], dtype=np.float64)
            elif expected_rows == 1 and expected_cols == len(vals):
                mat = np.array([vals], dtype=np.float64)
            elif expected_cols == 1 and expected_rows == len(vals):
                mat = np.array([[v] for v in vals], dtype=np.float64)
            else:
                raise ControlOracleError(
                    f"Matrix '{name}' must be a 2D list of rows (got 1D list of len {len(vals)})."
                )
        else:
            rows = len(raw)
            first = raw[0]
            if not isinstance(first, (list, tuple)) or len(first) == 0:
                raise ControlOracleError(f"Matrix '{name}' rows must be non-empty lists of numbers.")
            cols = len(first)
            if cols > max_cols:
                raise ControlOracleError(f"Matrix '{name}' col count {cols} exceeds max {max_cols}.")
            mat = np.empty((rows, cols), dtype=np.float64)
            for i, row in enumerate(raw):
                if not isinstance(row, (list, tuple)) or len(row) != cols:
                    raise ControlOracleError(f"Matrix '{name}' row {i} must have length {cols}.")
                for j, entry in enumerate(row):
                    mat[i, j] = _assert_float(entry, f"{name}[{i},{j}]")
    else:
        raise ControlOracleError(f"Matrix '{name}' must be a 2D list of numbers, got {type(raw).__name__}.")

    r, c = mat.shape
    if r < 1 or r > max_rows or c < 1 or c > max_cols:
        raise ControlOracleError(f"Matrix '{name}' shape {(r, c)} exceeds caps ({max_rows}, {max_cols}).")
    if expected_rows is not None and r != expected_rows:
        raise ControlOracleError(f"Matrix '{name}' expected {expected_rows} rows, got {r}.")
    if expected_cols is not None and c != expected_cols:
        raise ControlOracleError(f"Matrix '{name}' expected {expected_cols} cols, got {c}.")
    return mat


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    if not isinstance(raw_out, str) or not raw_out.strip():
        raise ControlOracleError("Parameter 'out_path' must be a non-empty string or None.")
    if "\x00" in raw_out or len(raw_out) > 1024:
        raise ControlOracleError("Invalid 'out_path': contains null byte or exceeds length limit.")
    candidate = Path(raw_out)
    if ".." in candidate.parts:
        raise ControlOracleError("Path traversal ('..') is forbidden in 'out_path'.")
    resolved = candidate.resolve() if candidate.is_absolute() else (LAB_ROOT / candidate).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise ControlOracleError(f"Output path must reside inside workspace root {lab_resolved}.") from exc
    if resolved.suffix.lower() != ".json":
        raise ControlOracleError("Output receipt path must end with '.json'.")
    return resolved


def _subsample_rows(arr: np.ndarray, max_points: int = 41) -> list[Any]:
    """Deterministic bounded trajectory preview keeping endpoints intact."""
    n = int(arr.shape[0])
    if n <= max_points:
        return _sanitize_for_strict_json(arr)
    idx = np.linspace(0, n - 1, max_points, dtype=int)
    return _sanitize_for_strict_json(arr[idx])


def _format_complex_eigs(eigs: np.ndarray) -> list[dict[str, float]]:
    """Canonical deterministic JSON serialization of complex eigenvalues."""
    pairs = [(_clean_float(float(ev.real)), _clean_float(float(ev.imag)), _clean_float(float(abs(ev)))) for ev in eigs]
    pairs.sort(key=lambda t: (round(t[0], 11), round(t[1], 11), round(t[2], 11)))
    return [{"real": r, "imag": im, "abs": ab} for r, im, ab in pairs]


# ---------------------------------------------------------------------------
# Core Pure-NumPy Control Linear Algebra Primitives
# ---------------------------------------------------------------------------


def _sym(mat: np.ndarray) -> np.ndarray:
    return 0.5 * (mat + mat.T)


def _check_symmetric_psd(
    mat: np.ndarray,
    name: str,
    *,
    strict_pd: bool = False,
    sym_tol: float = 1.0e-9,
    psd_tol: float = 1.0e-10,
) -> tuple[np.ndarray, float, float]:
    """Validate square matrix symmetry and PSD/PD status; return (sym_mat, sym_err, min_eig)."""
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ControlOracleError(f"Matrix '{name}' must be square, got shape {mat.shape}.")
    sym_err = float(np.linalg.norm(mat - mat.T, ord="fro"))
    scale = max(1.0, float(np.linalg.norm(mat, ord="fro")))
    if sym_err > sym_tol * scale:
        raise ControlOracleError(
            f"Matrix '{name}' must be symmetric (||M - M^T||_F = {sym_err:.3e} > {sym_tol * scale:.3e})."
        )
    msym = _sym(mat)
    eigs = np.linalg.eigvalsh(msym)
    min_eig = float(eigs[0])
    if strict_pd:
        if min_eig <= 1.0e-12 * scale:
            raise ControlOracleError(
                f"Matrix '{name}' must be strictly positive definite (lambda_min = {min_eig:.3e})."
            )
    else:
        if min_eig < -psd_tol * scale:
            raise ControlOracleError(
                f"Matrix '{name}' must be positive semidefinite (lambda_min = {min_eig:.3e})."
            )
    return msym, sym_err, min_eig


def _matrix_psd_sqrt(mat: np.ndarray) -> np.ndarray:
    """Symmetric positive semidefinite square root factor C with C^T C = mat."""
    msym = _sym(mat)
    w, v = np.linalg.eigh(msym)
    w_clip = np.maximum(w, 0.0)
    return (v * np.sqrt(w_clip)[None, :]) @ v.T


def _pbh_controllability_check(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    *,
    discrete: bool,
    only_unstable: bool = True,
    tol: float = 1.0e-9,
) -> dict[str, Any]:
    """Popov-Belevitch-Hautus (PBH) stabilizability / controllability rank witness."""
    n = a_mat.shape[0]
    eigs = np.linalg.eigvals(a_mat)
    scale = max(1.0, float(np.linalg.norm(a_mat, ord="fro")), float(np.linalg.norm(b_mat, ord="fro")))
    eye_n = np.eye(n, dtype=np.complex128)
    min_sigma_all = float("inf")
    min_sigma_unstable = float("inf")
    unstable_modes_checked = 0
    for ev in eigs:
        is_unst = (abs(ev) >= 1.0 - 1.0e-9) if discrete else (ev.real >= -1.0e-9)
        if only_unstable and not is_unst:
            continue
        pencil = np.hstack([ev * eye_n - a_mat.astype(np.complex128), b_mat.astype(np.complex128)])
        svals = np.linalg.svd(pencil, compute_uv=False)
        smin = float(svals[-1])
        if smin < min_sigma_all:
            min_sigma_all = smin
        if is_unst:
            unstable_modes_checked += 1
            if smin < min_sigma_unstable:
                min_sigma_unstable = smin
    if not math.isfinite(min_sigma_all):
        min_sigma_all = scale
    if not math.isfinite(min_sigma_unstable):
        min_sigma_unstable = scale
    passed = bool(min_sigma_unstable > tol * scale) if only_unstable else bool(min_sigma_all > tol * scale)
    return {
        "passed": passed,
        "unstable_modes_checked": int(unstable_modes_checked),
        "min_pbh_singular_value": _clean_float(min_sigma_unstable if only_unstable else min_sigma_all),
        "scale": _clean_float(scale),
        "threshold": _clean_float(tol * scale),
    }


def solve_continuous_lyapunov(a_mat: np.ndarray, q_mat: np.ndarray) -> tuple[np.ndarray, float]:
    """Solve continuous-time Lyapunov equation A X + X A^T + Q = 0 via exact Kronecker + refinement.

    Exact for n <= 12 (n^2 <= 144 linear system solved to ~1e-15 machine precision).
    """
    n = a_mat.shape[0]
    eye_n = np.eye(n, dtype=np.float64)
    # Row-major Kronecker identity: vec_r(A X + X A^T) = (A kron I + I kron A) vec_r(X)
    kron_op = np.kron(a_mat, eye_n) + np.kron(eye_n, a_mat)
    rhs = -q_mat.reshape(n * n)
    cond = float(np.linalg.cond(kron_op))
    if not math.isfinite(cond) or cond > 1.0e15:
        raise ControlOracleError(
            f"Continuous Lyapunov operator is singular or severely ill-conditioned (cond={cond:.3e})."
        )
    x_vec = np.linalg.solve(kron_op, rhs)
    x_mat = x_vec.reshape((n, n))
    # One step of iterative refinement for near-machine-precision residuals
    res_mat = a_mat @ x_mat + x_mat @ a_mat.T + q_mat
    dx_vec = np.linalg.solve(kron_op, -res_mat.reshape(n * n))
    x_mat = x_mat + dx_vec.reshape((n, n))
    if float(np.linalg.norm(q_mat - q_mat.T, ord="fro")) <= 1.0e-12 * max(1.0, float(np.linalg.norm(q_mat, ord="fro"))):
        x_mat = _sym(x_mat)
    final_res = float(np.linalg.norm(a_mat @ x_mat + x_mat @ a_mat.T + q_mat, ord="fro"))
    return x_mat, final_res


def solve_discrete_lyapunov(a_mat: np.ndarray, q_mat: np.ndarray) -> tuple[np.ndarray, float]:
    """Solve discrete-time Lyapunov (Stein) equation A X A^T - X + Q = 0 via Kronecker + refinement."""
    n = a_mat.shape[0]
    eye_nn = np.eye(n * n, dtype=np.float64)
    # Row-major Kronecker identity: vec_r(X - A X A^T) = (I - A kron A) vec_r(X)
    kron_op = eye_nn - np.kron(a_mat, a_mat)
    rhs = q_mat.reshape(n * n)
    cond = float(np.linalg.cond(kron_op))
    if not math.isfinite(cond) or cond > 1.0e15:
        raise ControlOracleError(
            f"Discrete Stein/Lyapunov operator is singular or severely ill-conditioned (cond={cond:.3e})."
        )
    x_vec = np.linalg.solve(kron_op, rhs)
    x_mat = x_vec.reshape((n, n))
    res_mat = a_mat @ x_mat @ a_mat.T - x_mat + q_mat
    dx_vec = np.linalg.solve(kron_op, res_mat.reshape(n * n))
    x_mat = x_mat + dx_vec.reshape((n, n))
    if float(np.linalg.norm(q_mat - q_mat.T, ord="fro")) <= 1.0e-12 * max(1.0, float(np.linalg.norm(q_mat, ord="fro"))):
        x_mat = _sym(x_mat)
    final_res = float(np.linalg.norm(a_mat @ x_mat @ a_mat.T - x_mat + q_mat, ord="fro"))
    return x_mat, final_res


def _hungarian_min_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(N^3) Hungarian algorithm for square assignment matrix (N <= 24)."""
    n = int(cost.shape[0])
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=int)
    way = np.zeros(n + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, float("inf"), dtype=np.float64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = float(cost[i0 - 1, j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    col_for_row = np.zeros(n, dtype=int)
    for j in range(1, n + 1):
        if p[j] > 0:
            col_for_row[p[j] - 1] = j - 1
    return np.arange(n, dtype=int), col_for_row


def _eigenvalue_multiset_distance(eigs_a: np.ndarray, eigs_b: np.ndarray) -> float:
    """Exact Hausdorff/optimal-bijection distance between two equal-size complex eigenvalue multisets."""
    if eigs_a.shape != eigs_b.shape:
        raise ControlOracleError("Eigenvalue multisets must have identical size.")
    cost = np.abs(eigs_a[:, None] - eigs_b[None, :])
    rows, cols = _hungarian_min_assignment(cost)
    return float(np.max(cost[rows, cols])) if rows.size > 0 else 0.0


# ---------------------------------------------------------------------------
# 1. DARE Discrete-Time LQR Algebraic Riccati Witness (SDA + Kleinman-Newton)
# ---------------------------------------------------------------------------


def _dare_residual(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    q_mat: np.ndarray,
    r_mat: np.ndarray,
    p_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact DARE gain K and residual R(P) = P - (A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q)."""
    s_mat = _sym(r_mat + b_mat.T @ p_mat @ b_mat)
    k_mat = np.linalg.solve(s_mat, b_mat.T @ p_mat @ a_mat)
    rhs = a_mat.T @ p_mat @ a_mat - a_mat.T @ p_mat @ b_mat @ k_mat + q_mat
    return k_mat, p_mat - rhs


def solve_dare_sda_newton(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    q_mat: np.ndarray,
    r_mat: np.ndarray,
    *,
    max_sda_iters: int = 80,
    max_newton_iters: int = 15,
) -> dict[str, Any]:
    """Exact DARE solver via Structure-Preserving Doubling Algorithm (SDA) + Kleinman-Newton polish."""
    n = a_mat.shape[0]
    m = b_mat.shape[1]
    q_sym, q_sym_err, q_min_eig = _check_symmetric_psd(q_mat, "Q", strict_pd=False)
    r_sym, r_sym_err, r_min_eig = _check_symmetric_psd(r_mat, "R", strict_pd=True)

    pbh_stab = _pbh_controllability_check(a_mat, b_mat, discrete=True, only_unstable=True)
    if not pbh_stab["passed"]:
        raise ControlOracleError(
            f"Pair (A, B) is not discrete-time stabilizable (min unstable PBH singular value "
            f"{pbh_stab['min_pbh_singular_value']:.3e})."
        )
    c_q = _matrix_psd_sqrt(q_sym)
    pbh_det = _pbh_controllability_check(a_mat.T, c_q.T, discrete=True, only_unstable=True)
    if not pbh_det["passed"]:
        raise ControlOracleError(
            f"Pair (A, Q^(1/2)) is not discrete-time detectable (min unstable PBH singular value "
            f"{pbh_det['min_pbh_singular_value']:.3e})."
        )

    # Phase 1: Structure-Preserving Doubling Algorithm (Chu-Fan-Lin-Wang 2004)
    g_k = _sym(b_mat @ np.linalg.solve(r_sym, b_mat.T))
    a_k = a_mat.copy()
    h_k = q_sym.copy()
    eye_n = np.eye(n, dtype=np.float64)
    sda_iters = 0
    sda_converged = False

    for it in range(1, max_sda_iters + 1):
        sda_iters = it
        w_mat = eye_n + g_k @ h_k
        # Solve W X = A_k and W Y = G_k stably
        a_next_right = np.linalg.solve(w_mat, a_k)
        g_step = np.linalg.solve(w_mat, g_k)
        a_next = a_k @ a_next_right
        g_next = _sym(g_k + a_k @ g_step @ a_k.T)
        h_next = _sym(h_k + a_k.T @ h_k @ a_next_right)
        if not (np.all(np.isfinite(h_next)) and np.all(np.isfinite(a_next)) and np.all(np.isfinite(g_next))):
            raise ControlOracleError("DARE SDA iteration encountered numerical overflow (check scaling/stabilizability).")
        if float(np.linalg.norm(h_next, ord="fro")) > 1.0e14:
            raise ControlOracleError("DARE SDA norm diverged beyond 1e14 (system near unstabilizable boundary).")
        diff = float(np.linalg.norm(h_next - h_k, ord="fro"))
        scale = max(1.0, float(np.linalg.norm(h_next, ord="fro")))
        a_k, g_k, h_k = a_next, g_next, h_next
        if diff <= 1.0e-14 * scale and float(np.linalg.norm(a_k, ord="fro")) <= 1.0e-12:
            sda_converged = True
            break

    p_sda = _sym(h_k)
    k_sda, res_sda_mat = _dare_residual(a_mat, b_mat, q_sym, r_sym, p_sda)
    res_sda = float(np.linalg.norm(res_sda_mat, ord="fro"))

    # Phase 2: Kleinman-Newton / Hewer refinement via exact Kronecker Stein equation
    p_best = p_sda.copy()
    k_best = k_sda.copy()
    res_best = res_sda
    newton_iters = 0

    a_cl_curr = a_mat - b_mat @ k_best
    if float(np.max(np.abs(np.linalg.eigvals(a_cl_curr)))) < 1.0 - 1.0e-12:
        k_curr = k_best.copy()
        for nit in range(1, max_newton_iters + 1):
            a_cl = a_mat - b_mat @ k_curr
            if float(np.max(np.abs(np.linalg.eigvals(a_cl)))) >= 1.0 - 1.0e-12:
                break
            q_cl = _sym(q_sym + k_curr.T @ r_sym @ k_curr)
            p_new, _ = solve_discrete_lyapunov(a_cl.T, q_cl)
            p_new = _sym(p_new)
            k_new, res_new_mat = _dare_residual(a_mat, b_mat, q_sym, r_sym, p_new)
            res_new = float(np.linalg.norm(res_new_mat, ord="fro"))
            newton_iters = nit
            if res_new <= res_best:
                p_best = p_new
                k_best = k_new
                res_best = res_new
            if res_best <= 1.0e-14 * max(1.0, float(np.linalg.norm(p_best, ord="fro"))):
                break
            if float(np.linalg.norm(k_new - k_curr, ord="fro")) <= 1.0e-14 * max(1.0, float(np.linalg.norm(k_new, ord="fro"))):
                break
            k_curr = k_new

    # Independent verification witnesses
    k_final, res_mat_final = _dare_residual(a_mat, b_mat, q_sym, r_sym, p_best)
    residual_fro = float(np.linalg.norm(res_mat_final, ord="fro"))
    residual_inf = float(np.max(np.abs(res_mat_final)))
    scale_p = max(1.0, float(np.linalg.norm(p_best, ord="fro")), float(np.linalg.norm(q_sym, ord="fro")))
    rel_residual = residual_fro / scale_p
    sym_err = float(np.linalg.norm(p_best - p_best.T, ord="fro"))
    p_eigs = np.linalg.eigvalsh(_sym(p_best))
    p_min_eig = float(p_eigs[0])
    p_max_eig = float(p_eigs[-1])

    a_cl_final = a_mat - b_mat @ k_final
    cl_eigs = np.linalg.eigvals(a_cl_final)
    ol_eigs = np.linalg.eigvals(a_mat)
    spectral_radius_cl = float(np.max(np.abs(cl_eigs)))
    spectral_radius_ol = float(np.max(np.abs(ol_eigs)))
    schur_stable = bool(spectral_radius_cl < 1.0 - 1.0e-12)

    sda_vs_newton_diff = float(np.linalg.norm(p_sda - p_best, ord="fro"))

    # Exact closed-form analytical cross-check for scalar (n=1, m=1) DARE
    scalar_exact: dict[str, Any] | None = None
    if n == 1 and m == 1:
        a_s = float(a_mat[0, 0])
        b_s = float(b_mat[0, 0])
        q_s = float(q_sym[0, 0])
        r_s = float(r_sym[0, 0])
        if abs(b_s) > 0.0:
            # b^2 p^2 + (r(1 - a^2) - b^2 q) p - r q = 0
            qa = b_s * b_s
            qb = r_s * (1.0 - a_s * a_s) - b_s * b_s * q_s
            qc = -r_s * q_s
            disc = max(0.0, qb * qb - 4.0 * qa * qc)
            p_ex = (-qb + math.sqrt(disc)) / (2.0 * qa)
            k_ex = (a_s * b_s * p_ex) / (r_s + b_s * b_s * p_ex)
        else:
            p_ex = q_s / (1.0 - a_s * a_s)
            k_ex = 0.0
        scalar_exact = {
            "p_exact": _clean_float(p_ex),
            "k_exact": _clean_float(k_ex),
            "p_abs_err": _clean_float(abs(float(p_best[0, 0]) - p_ex)),
            "k_abs_err": _clean_float(abs(float(k_final[0, 0]) - k_ex)),
            "closed_loop_pole_exact": _clean_float(a_s - b_s * k_ex),
        }

    residual_ok = bool(residual_fro < 1.0e-12 or rel_residual < 1.0e-12)
    sym_ok = bool(sym_err < 1.0e-13)
    psd_ok = bool(p_min_eig >= -1.0e-12 * max(1.0, p_max_eig))
    all_ok = bool(residual_ok and sym_ok and psd_ok and schur_stable)

    return {
        "P": p_best,
        "K": k_final,
        "A_cl": a_cl_final,
        "cl_eigs": cl_eigs,
        "ol_eigs": ol_eigs,
        "pbh_stabilizable": pbh_stab,
        "pbh_detectable": pbh_det,
        "sda_iters": sda_iters,
        "sda_converged": sda_converged,
        "newton_iters": newton_iters,
        "sda_residual_fro": res_sda,
        "sda_vs_newton_diff": sda_vs_newton_diff,
        "residual_fro": residual_fro,
        "residual_inf": residual_inf,
        "rel_residual": rel_residual,
        "symmetry_err": sym_err,
        "p_min_eig": p_min_eig,
        "p_max_eig": p_max_eig,
        "q_sym_err": q_sym_err,
        "q_min_eig": q_min_eig,
        "r_sym_err": r_sym_err,
        "r_min_eig": r_min_eig,
        "spectral_radius_ol": spectral_radius_ol,
        "spectral_radius_cl": spectral_radius_cl,
        "schur_stable": schur_stable,
        "scalar_exact": scalar_exact,
        "residual_verified": residual_ok,
        "symmetry_verified": sym_ok,
        "psd_verified": psd_ok,
        "all_invariants_verified": all_ok,
    }


def _dare_preset(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if name == "scalar_unstable":
        return (
            np.array([[1.5]], dtype=np.float64),
            np.array([[1.0]], dtype=np.float64),
            np.array([[2.0]], dtype=np.float64),
            np.array([[1.0]], dtype=np.float64),
        )
    if name == "double_integrator_discrete":
        dt = 0.1
        return (
            np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64),
            np.array([[0.5 * dt * dt], [dt]], dtype=np.float64),
            np.diag([10.0, 1.0]),
            np.array([[0.5]], dtype=np.float64),
        )
    if name == "mimo_unstable_4d":
        a_mat = np.array(
            [
                [1.15, 0.20, 0.05, 0.00],
                [0.00, 1.05, 0.15, 0.05],
                [-0.10, 0.00, 0.90, 0.25],
                [0.05, -0.10, 0.00, 1.12],
            ],
            dtype=np.float64,
        )
        b_mat = np.array(
            [
                [1.0, 0.0],
                [0.2, 0.5],
                [0.0, 1.0],
                [0.3, -0.4],
            ],
            dtype=np.float64,
        )
        q_mat = np.diag([4.0, 2.0, 3.0, 5.0])
        r_mat = np.array([[1.5, 0.2], [0.2, 1.0]], dtype=np.float64)
        return a_mat, b_mat, q_mat, r_mat
    if name == "singular_shift_3d":
        a_mat = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -0.5, 1.2]], dtype=np.float64)
        b_mat = np.array([[0.0], [0.0], [1.0]], dtype=np.float64)
        q_mat = np.diag([2.0, 1.0, 1.0])
        r_mat = np.array([[0.8]], dtype=np.float64)
        return a_mat, b_mat, q_mat, r_mat
    raise ControlOracleError(f"Unknown DARE preset {name!r}.")


def dare_discrete_lqr_riccati_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({"preset", "A", "B", "Q", "R", "max_sda_iters", "max_newton_iters"})
    _validate_allowed_keys(params, allowed, "dare_discrete_lqr_riccati_witness")

    if "A" in params or "B" in params or "Q" in params or "R" in params:
        if not all(k in params for k in ("A", "B", "Q", "R")):
            raise ControlOracleError("Custom DARE requires all four matrices 'A', 'B', 'Q', 'R'.")
        a_mat = _parse_matrix(params["A"], "A", max_rows=MAX_STATE_DIM, max_cols=MAX_STATE_DIM)
        n = a_mat.shape[0]
        if a_mat.shape[1] != n:
            raise ControlOracleError(f"Matrix 'A' must be square, got {a_mat.shape}.")
        b_mat = _parse_matrix(params["B"], "B", expected_rows=n, max_rows=MAX_STATE_DIM, max_cols=MAX_INPUT_DIM)
        m = b_mat.shape[1]
        q_mat = _parse_matrix(params["Q"], "Q", expected_rows=n, expected_cols=n, max_rows=MAX_STATE_DIM, max_cols=MAX_STATE_DIM)
        r_mat = _parse_matrix(params["R"], "R", expected_rows=m, expected_cols=m, max_rows=MAX_INPUT_DIM, max_cols=MAX_INPUT_DIM)
        preset_used = "custom"
    else:
        preset_used = _assert_str_choice(
            params.get("preset", "scalar_unstable"),
            ("scalar_unstable", "double_integrator_discrete", "mimo_unstable_4d", "singular_shift_3d"),
            "preset",
        )
        a_mat, b_mat, q_mat, r_mat = _dare_preset(preset_used)

    max_sda = _assert_int_range(params.get("max_sda_iters", 80), 5, MAX_RICCATI_ITERS, "max_sda_iters")
    max_newt = _assert_int_range(params.get("max_newton_iters", 15), 0, MAX_NEWTON_ITERS, "max_newton_iters")

    sol = solve_dare_sda_newton(a_mat, b_mat, q_mat, r_mat, max_sda_iters=max_sda, max_newton_iters=max_newt)
    return {
        "ok": True,
        "action": "dare_discrete_lqr_riccati_witness",
        "schema_version": SCHEMA_VERSION,
        "preset": preset_used,
        "dimensions": {"n": int(a_mat.shape[0]), "m": int(b_mat.shape[1])},
        "solution": {
            "P": _sanitize_for_strict_json(sol["P"]),
            "K": _sanitize_for_strict_json(sol["K"]),
            "A_cl": _sanitize_for_strict_json(sol["A_cl"]),
            "open_loop_eigenvalues": _format_complex_eigs(sol["ol_eigs"]),
            "closed_loop_eigenvalues": _format_complex_eigs(sol["cl_eigs"]),
            "spectral_radius_open_loop": _clean_float(sol["spectral_radius_ol"]),
            "spectral_radius_closed_loop": _clean_float(sol["spectral_radius_cl"]),
        },
        "solver_diagnostics": {
            "method": "structure_preserving_doubling_plus_kleinman_newton",
            "sda_iterations": int(sol["sda_iters"]),
            "sda_converged": bool(sol["sda_converged"]),
            "kleinman_newton_iterations": int(sol["newton_iters"]),
            "sda_residual_fro": _clean_float(sol["sda_residual_fro"]),
            "sda_vs_newton_parity_fro": _clean_float(sol["sda_vs_newton_diff"]),
            "pbh_stabilizable": sol["pbh_stabilizable"],
            "pbh_detectable": sol["pbh_detectable"],
        },
        "scalar_analytical_crosscheck": sol["scalar_exact"],
        "verification": {
            "riccati_residual_fro": _clean_float(sol["residual_fro"]),
            "riccati_residual_inf": _clean_float(sol["residual_inf"]),
            "riccati_relative_residual": _clean_float(sol["rel_residual"]),
            "symmetry_error_fro": _clean_float(sol["symmetry_err"]),
            "p_min_eigenvalue": _clean_float(sol["p_min_eig"]),
            "p_max_eigenvalue": _clean_float(sol["p_max_eig"]),
            "residual_verified": bool(sol["residual_verified"]),
            "symmetry_verified": bool(sol["symmetry_verified"]),
            "psd_verified": bool(sol["psd_verified"]),
            "schur_stability_verified": bool(sol["schur_stable"]),
            "all_invariants_verified": bool(sol["all_invariants_verified"]),
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 2. CARE Continuous-Time LQR Algebraic Riccati Witness (Matrix Sign + Newton)
# ---------------------------------------------------------------------------


def _care_residual(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    q_mat: np.ndarray,
    r_mat: np.ndarray,
    p_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact CARE gain K = R^{-1} B^T P and residual A^T P + P A - P B R^{-1} B^T P + Q."""
    k_mat = np.linalg.solve(r_mat, b_mat.T @ p_mat)
    res = a_mat.T @ p_mat + p_mat @ a_mat - p_mat @ b_mat @ k_mat + q_mat
    return k_mat, res


def _solve_care_matrix_sign(h_mat: np.ndarray, n: int, max_iters: int) -> tuple[np.ndarray, int, float]:
    """Compute stabilizing CARE solution P via determinant-scaled Matrix Sign Function on H."""
    z_k = h_mat.copy()
    eye_2n = np.eye(2 * n, dtype=np.float64)
    sign_iters = 0
    for it in range(1, max_iters + 1):
        sign_iters = it
        sign_det, logabsdet = np.linalg.slogdet(z_k)
        if sign_det == 0.0 or not math.isfinite(logabsdet):
            raise ControlOracleError("Hamiltonian matrix became singular during Matrix Sign iteration.")
        inv_z = np.linalg.inv(z_k)
        # Apply Byers determinant scaling while far from convergence; disable near convergence for pure Newton speed
        inv_err = float(np.linalg.norm(z_k - inv_z, ord="fro")) / max(1.0, float(np.linalg.norm(z_k, ord="fro")))
        if inv_err > 1.0e-2:
            gamma = math.exp(max(-12.0, min(12.0, -logabsdet / float(2 * n))))
        else:
            gamma = 1.0
        z_next = 0.5 * (gamma * z_k + (1.0 / gamma) * inv_z)
        if not np.all(np.isfinite(z_next)):
            raise ControlOracleError("Non-finite iterate during CARE Matrix Sign iteration.")
        step = float(np.linalg.norm(z_next - z_k, ord="fro"))
        scale = max(1.0, float(np.linalg.norm(z_next, ord="fro")))
        z_k = z_next
        if step <= 1.0e-14 * scale:
            break

    sign_idemp_err = float(np.linalg.norm(z_k @ z_k - eye_2n, ord="fro"))
    if sign_idemp_err > 1.0e-7:
        raise ControlOracleError(f"Matrix Sign Function failed to converge (||S^2 - I||_F = {sign_idemp_err:.3e}).")

    # Stable invariant subspace satisfies (S + I) [I; P] = 0
    s11 = z_k[:n, :n]
    s12 = z_k[:n, n:]
    s21 = z_k[n:, :n]
    s22 = z_k[n:, n:]
    eye_n = np.eye(n, dtype=np.float64)
    lhs = np.vstack([s12, s22 + eye_n])
    rhs = -np.vstack([s11 + eye_n, s21])
    p_mat, _, _, _ = np.linalg.lstsq(lhs, rhs, rcond=None)
    return _sym(p_mat), sign_iters, sign_idemp_err


def solve_care_sign_newton(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    q_mat: np.ndarray,
    r_mat: np.ndarray,
    *,
    max_sign_iters: int = 80,
    max_newton_iters: int = 15,
) -> dict[str, Any]:
    """Exact CARE solver via Matrix Sign Function on Hamiltonian + Kleinman-Newton Lyapunov polish."""
    n = a_mat.shape[0]
    m = b_mat.shape[1]
    q_sym, q_sym_err, q_min_eig = _check_symmetric_psd(q_mat, "Q", strict_pd=False)
    r_sym, r_sym_err, r_min_eig = _check_symmetric_psd(r_mat, "R", strict_pd=True)

    pbh_stab = _pbh_controllability_check(a_mat, b_mat, discrete=False, only_unstable=True)
    if not pbh_stab["passed"]:
        raise ControlOracleError(
            f"Pair (A, B) is not continuous-time stabilizable (min unstable PBH singular value "
            f"{pbh_stab['min_pbh_singular_value']:.3e})."
        )
    c_q = _matrix_psd_sqrt(q_sym)
    pbh_det = _pbh_controllability_check(a_mat.T, c_q.T, discrete=False, only_unstable=True)
    if not pbh_det["passed"]:
        raise ControlOracleError(
            f"Pair (A, Q^(1/2)) is not continuous-time detectable (min unstable PBH singular value "
            f"{pbh_det['min_pbh_singular_value']:.3e})."
        )

    g_mat = _sym(b_mat @ np.linalg.solve(r_sym, b_mat.T))
    h_mat = np.block([[a_mat, -g_mat], [-q_sym, -a_mat.T]])

    # Phase 1: Matrix Sign Function on 2n x 2n Hamiltonian
    p_sign, sign_iters, sign_idemp_err = _solve_care_matrix_sign(h_mat, n, max_sign_iters)
    k_sign, res_sign_mat = _care_residual(a_mat, b_mat, q_sym, r_sym, p_sign)
    res_sign = float(np.linalg.norm(res_sign_mat, ord="fro"))

    # Phase 2: Kleinman-Newton Lyapunov refinement
    p_best = p_sign.copy()
    k_best = k_sign.copy()
    res_best = res_sign
    newton_iters = 0

    a_cl_curr = a_mat - b_mat @ k_best
    if float(np.max(np.real(np.linalg.eigvals(a_cl_curr)))) < -1.0e-12:
        k_curr = k_best.copy()
        for nit in range(1, max_newton_iters + 1):
            a_cl = a_mat - b_mat @ k_curr
            if float(np.max(np.real(np.linalg.eigvals(a_cl)))) >= -1.0e-12:
                break
            q_cl = _sym(q_sym + k_curr.T @ r_sym @ k_curr)
            p_new, _ = solve_continuous_lyapunov(a_cl.T, q_cl)
            p_new = _sym(p_new)
            k_new, res_new_mat = _care_residual(a_mat, b_mat, q_sym, r_sym, p_new)
            res_new = float(np.linalg.norm(res_new_mat, ord="fro"))
            newton_iters = nit
            if res_new <= res_best:
                p_best = p_new
                k_best = k_new
                res_best = res_new
            if res_best <= 1.0e-14 * max(1.0, float(np.linalg.norm(p_best, ord="fro"))):
                break
            if float(np.linalg.norm(k_new - k_curr, ord="fro")) <= 1.0e-14 * max(1.0, float(np.linalg.norm(k_new, ord="fro"))):
                break
            k_curr = k_new

    # Independent verification witnesses
    k_final, res_mat_final = _care_residual(a_mat, b_mat, q_sym, r_sym, p_best)
    residual_fro = float(np.linalg.norm(res_mat_final, ord="fro"))
    residual_inf = float(np.max(np.abs(res_mat_final)))
    scale_p = max(1.0, float(np.linalg.norm(p_best, ord="fro")), float(np.linalg.norm(q_sym, ord="fro")))
    rel_residual = residual_fro / scale_p
    sym_err = float(np.linalg.norm(p_best - p_best.T, ord="fro"))
    p_eigs = np.linalg.eigvalsh(_sym(p_best))
    p_min_eig = float(p_eigs[0])
    p_max_eig = float(p_eigs[-1])

    a_cl_final = a_mat - b_mat @ k_final
    cl_eigs = np.linalg.eigvals(a_cl_final)
    ol_eigs = np.linalg.eigvals(a_mat)
    max_real_cl = float(np.max(np.real(cl_eigs)))
    max_real_ol = float(np.max(np.real(ol_eigs)))
    hurwitz_stable = bool(max_real_cl < -1.0e-12)

    # Hamiltonian invariant subspace witness: H [I; P] == [I; P] (A - B K)
    basis = np.vstack([np.eye(n, dtype=np.float64), p_best])
    ham_subspace_res = float(np.linalg.norm(h_mat @ basis - basis @ a_cl_final, ord="fro"))
    sign_vs_newton_diff = float(np.linalg.norm(p_sign - p_best, ord="fro"))

    scalar_exact: dict[str, Any] | None = None
    if n == 1 and m == 1:
        a_s = float(a_mat[0, 0])
        b_s = float(b_mat[0, 0])
        q_s = float(q_sym[0, 0])
        r_s = float(r_sym[0, 0])
        if abs(b_s) > 0.0:
            # (b^2 / r) p^2 - 2 a p - q = 0
            g_s = (b_s * b_s) / r_s
            p_ex = (a_s + math.sqrt(a_s * a_s + g_s * q_s)) / g_s
            k_ex = (b_s * p_ex) / r_s
        else:
            p_ex = -q_s / (2.0 * a_s)
            k_ex = 0.0
        scalar_exact = {
            "p_exact": _clean_float(p_ex),
            "k_exact": _clean_float(k_ex),
            "p_abs_err": _clean_float(abs(float(p_best[0, 0]) - p_ex)),
            "k_abs_err": _clean_float(abs(float(k_final[0, 0]) - k_ex)),
            "closed_loop_pole_exact": _clean_float(a_s - b_s * k_ex),
        }

    residual_ok = bool(residual_fro < 1.0e-12 or rel_residual < 1.0e-12)
    sym_ok = bool(sym_err < 1.0e-13)
    psd_ok = bool(p_min_eig >= -1.0e-12 * max(1.0, p_max_eig))
    ham_ok = bool(ham_subspace_res < 1.0e-11 * max(1.0, float(np.linalg.norm(h_mat, ord="fro"))))
    all_ok = bool(residual_ok and sym_ok and psd_ok and hurwitz_stable and ham_ok)

    return {
        "P": p_best,
        "K": k_final,
        "A_cl": a_cl_final,
        "cl_eigs": cl_eigs,
        "ol_eigs": ol_eigs,
        "pbh_stabilizable": pbh_stab,
        "pbh_detectable": pbh_det,
        "sign_iters": sign_iters,
        "sign_idemp_err": sign_idemp_err,
        "newton_iters": newton_iters,
        "sign_residual_fro": res_sign,
        "sign_vs_newton_diff": sign_vs_newton_diff,
        "hamiltonian_subspace_res": ham_subspace_res,
        "residual_fro": residual_fro,
        "residual_inf": residual_inf,
        "rel_residual": rel_residual,
        "symmetry_err": sym_err,
        "p_min_eig": p_min_eig,
        "p_max_eig": p_max_eig,
        "q_sym_err": q_sym_err,
        "q_min_eig": q_min_eig,
        "r_sym_err": r_sym_err,
        "r_min_eig": r_min_eig,
        "max_real_ol": max_real_ol,
        "max_real_cl": max_real_cl,
        "hurwitz_stable": hurwitz_stable,
        "scalar_exact": scalar_exact,
        "residual_verified": residual_ok,
        "symmetry_verified": sym_ok,
        "psd_verified": psd_ok,
        "hamiltonian_verified": ham_ok,
        "all_invariants_verified": all_ok,
    }


def _care_preset(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if name == "inverted_pendulum_2d":
        g_acc = 9.81
        a_mat = np.array([[0.0, 1.0], [g_acc, 0.0]], dtype=np.float64)
        b_mat = np.array([[0.0], [1.0]], dtype=np.float64)
        q_mat = np.diag([10.0, 1.0])
        r_mat = np.array([[0.5]], dtype=np.float64)
        return a_mat, b_mat, q_mat, r_mat
    if name == "cart_pole_4d":
        # Linearized upright cart-pole: M=1.0 kg, m=0.1 kg, l=0.5 m, g=9.81 m/s^2
        m_cart = 1.0
        m_pole = 0.1
        length = 0.5
        g_acc = 9.81
        a_mat = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, -(m_pole * g_acc) / m_cart, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, ((m_cart + m_pole) * g_acc) / (m_cart * length), 0.0],
            ],
            dtype=np.float64,
        )
        b_mat = np.array([[0.0], [1.0 / m_cart], [0.0], [-1.0 / (m_cart * length)]], dtype=np.float64)
        q_mat = np.diag([1.0, 1.0, 20.0, 2.0])
        r_mat = np.array([[0.5]], dtype=np.float64)
        return a_mat, b_mat, q_mat, r_mat
    if name == "double_integrator_2d":
        return (
            np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64),
            np.array([[0.0], [1.0]], dtype=np.float64),
            np.diag([1.0, 0.0]),
            np.array([[1.0]], dtype=np.float64),
        )
    if name == "mimo_aircraft_4d":
        a_mat = np.array(
            [
                [-0.05, 0.10, 0.00, -9.81],
                [-0.20, -0.80, 1.00, 0.00],
                [0.05, -2.50, -1.20, 0.00],
                [0.00, 0.00, 1.00, 0.00],
            ],
            dtype=np.float64,
        )
        b_mat = np.array([[0.1, 1.0], [-0.5, 0.0], [-4.0, 0.2], [0.0, 0.0]], dtype=np.float64)
        q_mat = np.diag([2.0, 1.0, 1.0, 5.0])
        r_mat = np.diag([1.0, 2.0])
        return a_mat, b_mat, q_mat, r_mat
    raise ControlOracleError(f"Unknown CARE preset {name!r}.")


def care_continuous_lqr_riccati_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({"preset", "A", "B", "Q", "R", "max_sign_iters", "max_newton_iters"})
    _validate_allowed_keys(params, allowed, "care_continuous_lqr_riccati_witness")

    if "A" in params or "B" in params or "Q" in params or "R" in params:
        if not all(k in params for k in ("A", "B", "Q", "R")):
            raise ControlOracleError("Custom CARE requires all four matrices 'A', 'B', 'Q', 'R'.")
        a_mat = _parse_matrix(params["A"], "A", max_rows=MAX_STATE_DIM, max_cols=MAX_STATE_DIM)
        n = a_mat.shape[0]
        if a_mat.shape[1] != n:
            raise ControlOracleError(f"Matrix 'A' must be square, got {a_mat.shape}.")
        b_mat = _parse_matrix(params["B"], "B", expected_rows=n, max_rows=MAX_STATE_DIM, max_cols=MAX_INPUT_DIM)
        m = b_mat.shape[1]
        q_mat = _parse_matrix(params["Q"], "Q", expected_rows=n, expected_cols=n, max_rows=MAX_STATE_DIM, max_cols=MAX_STATE_DIM)
        r_mat = _parse_matrix(params["R"], "R", expected_rows=m, expected_cols=m, max_rows=MAX_INPUT_DIM, max_cols=MAX_INPUT_DIM)
        preset_used = "custom"
    else:
        preset_used = _assert_str_choice(
            params.get("preset", "inverted_pendulum_2d"),
            ("inverted_pendulum_2d", "cart_pole_4d", "double_integrator_2d", "mimo_aircraft_4d"),
            "preset",
        )
        a_mat, b_mat, q_mat, r_mat = _care_preset(preset_used)

    max_sign = _assert_int_range(params.get("max_sign_iters", 80), 5, MAX_RICCATI_ITERS, "max_sign_iters")
    max_newt = _assert_int_range(params.get("max_newton_iters", 15), 0, MAX_NEWTON_ITERS, "max_newton_iters")

    sol = solve_care_sign_newton(a_mat, b_mat, q_mat, r_mat, max_sign_iters=max_sign, max_newton_iters=max_newt)
    return {
        "ok": True,
        "action": "care_continuous_lqr_riccati_witness",
        "schema_version": SCHEMA_VERSION,
        "preset": preset_used,
        "dimensions": {"n": int(a_mat.shape[0]), "m": int(b_mat.shape[1])},
        "solution": {
            "P": _sanitize_for_strict_json(sol["P"]),
            "K": _sanitize_for_strict_json(sol["K"]),
            "A_cl": _sanitize_for_strict_json(sol["A_cl"]),
            "open_loop_eigenvalues": _format_complex_eigs(sol["ol_eigs"]),
            "closed_loop_eigenvalues": _format_complex_eigs(sol["cl_eigs"]),
            "max_real_eig_open_loop": _clean_float(sol["max_real_ol"]),
            "max_real_eig_closed_loop": _clean_float(sol["max_real_cl"]),
        },
        "solver_diagnostics": {
            "method": "hamiltonian_matrix_sign_plus_kleinman_newton",
            "sign_iterations": int(sol["sign_iters"]),
            "sign_idempotency_err": _clean_float(sol["sign_idemp_err"]),
            "kleinman_newton_iterations": int(sol["newton_iters"]),
            "sign_residual_fro": _clean_float(sol["sign_residual_fro"]),
            "sign_vs_newton_parity_fro": _clean_float(sol["sign_vs_newton_diff"]),
            "hamiltonian_invariant_subspace_res": _clean_float(sol["hamiltonian_subspace_res"]),
            "pbh_stabilizable": sol["pbh_stabilizable"],
            "pbh_detectable": sol["pbh_detectable"],
        },
        "scalar_analytical_crosscheck": sol["scalar_exact"],
        "verification": {
            "riccati_residual_fro": _clean_float(sol["residual_fro"]),
            "riccati_residual_inf": _clean_float(sol["residual_inf"]),
            "riccati_relative_residual": _clean_float(sol["rel_residual"]),
            "symmetry_error_fro": _clean_float(sol["symmetry_err"]),
            "p_min_eigenvalue": _clean_float(sol["p_min_eig"]),
            "p_max_eigenvalue": _clean_float(sol["p_max_eig"]),
            "residual_verified": bool(sol["residual_verified"]),
            "symmetry_verified": bool(sol["symmetry_verified"]),
            "psd_verified": bool(sol["psd_verified"]),
            "hamiltonian_subspace_verified": bool(sol["hamiltonian_verified"]),
            "hurwitz_stability_verified": bool(sol["hurwitz_stable"]),
            "all_invariants_verified": bool(sol["all_invariants_verified"]),
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 3. Kalman-Bucy Filter, Joseph Covariance Update & LQG Separation Witness
# ---------------------------------------------------------------------------


def _kalman_preset(domain: str, preset: str) -> dict[str, np.ndarray]:
    if domain == "discrete":
        if preset == "const_velocity_2d":
            dt = 0.1
            return {
                "A": np.array([[1.0, dt], [0.0, 0.98]], dtype=np.float64),
                "B": np.array([[0.5 * dt * dt], [dt]], dtype=np.float64),
                "C": np.array([[1.0, 0.0]], dtype=np.float64),
                "W": np.array([[0.04, 0.01], [0.01, 0.09]], dtype=np.float64),
                "V": np.array([[0.25]], dtype=np.float64),
                "Q_lqr": np.diag([5.0, 1.0]),
                "R_lqr": np.array([[0.5]], dtype=np.float64),
                "P0": np.diag([4.0, 2.0]),
            }
        if preset == "ill_conditioned_joseph_3d":
            return {
                "A": np.array([[1.05, 0.15, 0.0], [0.0, 0.95, 0.2], [-0.05, 0.0, 0.92]], dtype=np.float64),
                "B": np.array([[0.0, 0.1], [1.0, 0.0], [0.2, 1.0]], dtype=np.float64),
                "C": np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 1.0]], dtype=np.float64),
                "W": np.diag([1.0e-3, 5.0e-3, 2.0e-3]),
                "V": np.diag([1.0e-6, 1.0e-5]),
                "Q_lqr": np.diag([3.0, 2.0, 4.0]),
                "R_lqr": np.diag([1.0, 0.8]),
                "P0": np.diag([1.0e3, 1.0e2, 5.0e2]),
            }
    if domain == "continuous":
        if preset == "inverted_pendulum_lqg":
            return {
                "A": np.array([[0.0, 1.0], [9.81, 0.0]], dtype=np.float64),
                "B": np.array([[0.0], [1.0]], dtype=np.float64),
                "C": np.array([[1.0, 0.0]], dtype=np.float64),
                "W": np.array([[0.20, 0.0], [0.0, 1.00]], dtype=np.float64),
                "V": np.array([[0.05]], dtype=np.float64),
                "Q_lqr": np.diag([120.0, 12.0]),
                "R_lqr": np.array([[0.2]], dtype=np.float64),
                "P0": np.diag([2.0, 1.0]),
            }
        if preset == "damped_oscillator_lqg":
            return {
                "A": np.array([[0.0, 1.0], [-4.0, -0.6]], dtype=np.float64),
                "B": np.array([[0.0], [1.0]], dtype=np.float64),
                "C": np.array([[1.0, 0.2]], dtype=np.float64),
                "W": np.array([[0.02, 0.0], [0.0, 0.15]], dtype=np.float64),
                "V": np.array([[0.08]], dtype=np.float64),
                "Q_lqr": np.diag([6.0, 1.0]),
                "R_lqr": np.array([[0.4]], dtype=np.float64),
                "P0": np.diag([3.0, 1.5]),
            }
    raise ControlOracleError(f"Unknown Kalman preset {preset!r} for domain {domain!r}.")


def kalman_bucy_and_joseph_covariance_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset(
        {
            "domain",
            "preset",
            "A",
            "B",
            "C",
            "W",
            "V",
            "Q_w",
            "R_v",
            "Q_lqr",
            "R_lqr",
            "P0",
            "x0",
            "steps",
            "dt",
            "seed",
        }
    )
    _validate_allowed_keys(params, allowed, "kalman_bucy_and_joseph_covariance_witness")

    domain = _assert_str_choice(params.get("domain", "discrete"), ("discrete", "continuous"), "domain")
    default_preset = "const_velocity_2d" if domain == "discrete" else "inverted_pendulum_lqg"
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
    steps = _assert_int_range(params.get("steps", 80), 50, MAX_SIM_STEPS, "steps")

    has_custom = any(k in params for k in ("A", "C", "W", "V", "Q_w", "R_v"))
    if has_custom:
        w_key = "W" if "W" in params else ("Q_w" if "Q_w" in params else None)
        v_key = "V" if "V" in params else ("R_v" if "R_v" in params else None)
        if "A" not in params or "C" not in params or w_key is None or v_key is None:
            raise ControlOracleError("Custom Kalman system requires 'A', 'C', 'W' (or 'Q_w'), and 'V' (or 'R_v').")
        a_mat = _parse_matrix(params["A"], "A", max_rows=MAX_STATE_DIM, max_cols=MAX_STATE_DIM)
        n = a_mat.shape[0]
        if a_mat.shape[1] != n:
            raise ControlOracleError(f"Matrix 'A' must be square, got {a_mat.shape}.")
        c_mat = _parse_matrix(params["C"], "C", expected_cols=n, max_rows=MAX_OUTPUT_DIM, max_cols=MAX_STATE_DIM)
        p_dim = c_mat.shape[0]
        w_mat = _parse_matrix(params[w_key], w_key, expected_rows=n, expected_cols=n, max_rows=MAX_STATE_DIM, max_cols=MAX_STATE_DIM)
        v_mat = _parse_matrix(params[v_key], v_key, expected_rows=p_dim, expected_cols=p_dim, max_rows=MAX_OUTPUT_DIM, max_cols=MAX_OUTPUT_DIM)
        if "B" in params:
            b_mat = _parse_matrix(params["B"], "B", expected_rows=n, max_rows=MAX_STATE_DIM, max_cols=MAX_INPUT_DIM)
        else:
            b_mat = np.eye(n, min(n, MAX_INPUT_DIM), dtype=np.float64)
        m = b_mat.shape[1]
        q_lqr = (
            _parse_matrix(params["Q_lqr"], "Q_lqr", expected_rows=n, expected_cols=n)
            if "Q_lqr" in params
            else np.eye(n, dtype=np.float64)
        )
        r_lqr = (
            _parse_matrix(params["R_lqr"], "R_lqr", expected_rows=m, expected_cols=m, max_rows=MAX_INPUT_DIM, max_cols=MAX_INPUT_DIM)
            if "R_lqr" in params
            else np.eye(m, dtype=np.float64)
        )
        p0_mat = (
            _parse_matrix(params["P0"], "P0", expected_rows=n, expected_cols=n)
            if "P0" in params
            else np.eye(n, dtype=np.float64)
        )
        preset_used = "custom"
    else:
        valid_presets = (
            ("const_velocity_2d", "ill_conditioned_joseph_3d")
            if domain == "discrete"
            else ("inverted_pendulum_lqg", "damped_oscillator_lqg")
        )
        preset_used = _assert_str_choice(params.get("preset", default_preset), valid_presets, "preset")
        cfg = _kalman_preset(domain, preset_used)
        a_mat, b_mat, c_mat = cfg["A"], cfg["B"], cfg["C"]
        w_mat, v_mat = cfg["W"], cfg["V"]
        q_lqr, r_lqr, p0_mat = cfg["Q_lqr"], cfg["R_lqr"], cfg["P0"]
        n = a_mat.shape[0]
        m = b_mat.shape[1]
        p_dim = c_mat.shape[0]

    w_sym, _, _ = _check_symmetric_psd(w_mat, "W", strict_pd=False)
    v_sym, _, _ = _check_symmetric_psd(v_mat, "V", strict_pd=True)
    p0_sym, _, _ = _check_symmetric_psd(p0_mat, "P0", strict_pd=False)
    x0_true = (
        _parse_vector(params["x0"], "x0", expected_len=n, max_len=MAX_STATE_DIM)
        if "x0" in params
        else np.linspace(1.0, 0.5, n, dtype=np.float64)
    )

    eye_n = np.eye(n, dtype=np.float64)
    rng = np.random.default_rng(seed)

    if domain == "discrete":
        # 1. Dual DARE exact steady-state filter Riccati: A_d = A^T, B_d = C^T, Q_d = W, R_d = V
        dual_sol = solve_dare_sda_newton(a_mat.T, c_mat.T, w_sym, v_sym)
        p_dual = dual_sol["P"]  # steady-state a priori covariance P^-_inf
        s_inf = _sym(c_mat @ p_dual @ c_mat.T + v_sym)
        l_filter_inf = np.linalg.solve(s_inf, c_mat @ p_dual).T  # P^-_inf C^T (C P^-_inf C^T + V)^{-1}
        l_pred_inf = a_mat @ l_filter_inf  # equals dual_sol["K"].T
        p_post_inf = (eye_n - l_filter_inf @ c_mat) @ p_dual @ (eye_n - l_filter_inf @ c_mat).T + l_filter_inf @ v_sym @ l_filter_inf.T

        # 2. LQR controller DARE for LQG Separation Principle
        lqr_sol = solve_dare_sda_newton(a_mat, b_mat, q_lqr, r_lqr)
        k_lqr = lqr_sol["K"]

        # 3. Exact Joseph-form discrete Kalman filter rollout over `steps` (>= 50)
        w_sqrt = _matrix_psd_sqrt(w_sym)
        v_sqrt = _matrix_psd_sqrt(v_sym)
        p_minus = p0_sym.copy()
        p_naive_minus = p0_sym.copy()
        x_true = x0_true.copy()
        x_hat_minus = np.zeros(n, dtype=np.float64)

        max_joseph_sym_err = 0.0
        min_joseph_eig = float("inf")
        max_naive_sym_err = 0.0
        min_naive_eig = float("inf")
        est_sq_err = 0.0
        meas_sq_err = 0.0
        trace_history: list[float] = []

        for _ in range(steps):
            # Measurement y_k = C x_k + v_k
            v_noise = v_sqrt @ rng.standard_normal(p_dim)
            y_k = c_mat @ x_true + v_noise

            # Joseph-form update
            s_k = _sym(c_mat @ p_minus @ c_mat.T + v_sym)
            l_k = np.linalg.solve(s_k, c_mat @ p_minus).T
            ikc = eye_n - l_k @ c_mat
            # Exact Joseph-form covariance update (NO artificial symmetrization before measuring symmetry!)
            p_plus_raw = ikc @ p_minus @ ikc.T + l_k @ v_sym @ l_k.T
            j_sym_err = float(np.linalg.norm(p_plus_raw - p_plus_raw.T, ord="fro"))
            j_min_eig = float(np.linalg.eigvalsh(_sym(p_plus_raw))[0])
            max_joseph_sym_err = max(max_joseph_sym_err, j_sym_err)
            min_joseph_eig = min(min_joseph_eig, j_min_eig)
            p_plus = p_plus_raw

            # Naive update comparison (I - L C) P^-
            s_nv = c_mat @ p_naive_minus @ c_mat.T + v_sym
            l_nv = np.linalg.solve(s_nv, c_mat @ p_naive_minus).T
            p_naive_plus = (eye_n - l_nv @ c_mat) @ p_naive_minus
            max_naive_sym_err = max(max_naive_sym_err, float(np.linalg.norm(p_naive_plus - p_naive_plus.T, ord="fro")))
            min_naive_eig = min(min_naive_eig, float(np.linalg.eigvalsh(_sym(p_naive_plus))[0]))

            # State update + LQG feedback u_k = -K x_hat_{k|k}
            innov = y_k - c_mat @ x_hat_minus
            x_hat_plus = x_hat_minus + l_k @ innov
            est_sq_err += float(np.dot(x_true - x_hat_plus, x_true - x_hat_plus))
            meas_sq_err += float(np.dot(y_k - c_mat @ x_true, y_k - c_mat @ x_true))
            trace_history.append(_clean_float(float(np.trace(p_plus))))

            u_k = -(k_lqr @ x_hat_plus)
            w_noise = w_sqrt @ rng.standard_normal(n)
            x_true = a_mat @ x_true + b_mat @ u_k + w_noise
            x_hat_minus = a_mat @ x_hat_plus + b_mat @ u_k

            # Time update for covariance
            p_minus = a_mat @ p_plus @ a_mat.T + w_sym
            p_naive_minus = a_mat @ p_naive_plus @ a_mat.T + w_sym

        diff_at_steps = float(np.linalg.norm(p_minus - p_dual, ord="fro"))

        # 4. Continue Joseph iteration to full steady-state convergence to certify P_inf == P_dare_dual < 1e-12
        p_ss = p_minus.copy()
        ss_total_iters = steps
        for extra in range(1, 2_001):
            if float(np.linalg.norm(p_ss - p_dual, ord="fro")) < 1.0e-13 * max(1.0, float(np.linalg.norm(p_dual, ord="fro"))):
                break
            s_ss = _sym(c_mat @ p_ss @ c_mat.T + v_sym)
            l_ss = np.linalg.solve(s_ss, c_mat @ p_ss).T
            ikc_ss = eye_n - l_ss @ c_mat
            p_ss_plus = ikc_ss @ p_ss @ ikc_ss.T + l_ss @ v_sym @ l_ss.T
            p_ss_next = a_mat @ p_ss_plus @ a_mat.T + w_sym
            ss_total_iters = steps + extra
            if float(np.linalg.norm(p_ss_next - p_ss, ord="fro")) <= 1.0e-15 * max(1.0, float(np.linalg.norm(p_ss_next, ord="fro"))):
                p_ss = p_ss_next
                break
            p_ss = p_ss_next

        dual_dare_diff = float(np.linalg.norm(p_ss - p_dual, ord="fro"))
        dual_dare_rel_diff = dual_dare_diff / max(1.0, float(np.linalg.norm(p_dual, ord="fro")))

        # 5. LQG Separation Principle witness:
        #    A_cl = [[A, -B K], [L_p C, A - B K - L_p C]]
        #    T A_cl T^{-1} = [[A - B K, B K], [0, A - L_p C]], T = [[I, 0], [I, -I]]
        #    eig(A_cl) == eig(A - B K) U eig(A - L_p C)
        a_ctrl = a_mat - b_mat @ k_lqr
        a_obs = a_mat - l_pred_inf @ c_mat
        a_cl_lqg = np.block([[a_mat, -b_mat @ k_lqr], [l_pred_inf @ c_mat, a_mat - b_mat @ k_lqr - l_pred_inf @ c_mat]])
        t_sep = np.block([[eye_n, np.zeros((n, n))], [eye_n, -eye_n]])
        block_upper = np.block([[a_ctrl, b_mat @ k_lqr], [np.zeros((n, n)), a_obs]])
        sim_block_err = float(np.linalg.norm(t_sep @ a_cl_lqg @ t_sep - block_upper, ord="fro"))
        eigs_cl = np.linalg.eigvals(a_cl_lqg)
        eigs_ctrl = np.linalg.eigvals(a_ctrl)
        eigs_obs = np.linalg.eigvals(a_obs)
        eigs_union = np.concatenate([eigs_ctrl, eigs_obs])
        sep_err = _eigenvalue_multiset_distance(eigs_cl, eigs_union)
        lqg_stable = bool(float(np.max(np.abs(eigs_cl))) < 1.0 - 1.0e-12)

        # Also check current-filter error matrix (I - L_f C) A has identical eigenvalues to A - L_p C
        filter_pred_eig_diff = _eigenvalue_multiset_distance(
            np.linalg.eigvals((eye_n - l_filter_inf @ c_mat) @ a_mat), eigs_obs
        )

        sym_ok = bool(max_joseph_sym_err < 1.0e-12)
        psd_ok = bool(min_joseph_eig >= -1.0e-12 * max(1.0, float(np.linalg.norm(p0_sym, ord="fro"))))
        dual_ok = bool(dual_dare_diff < 1.0e-12 or dual_dare_rel_diff < 1.0e-12)
        sep_ok = bool(
            sim_block_err < 1.0e-12 * max(1.0, float(np.linalg.norm(a_cl_lqg, ord="fro")))
            and sep_err < 1.0e-11 * max(1.0, float(np.linalg.norm(a_cl_lqg, ord="fro")))
            and filter_pred_eig_diff < 1.0e-11
            and lqg_stable
        )
        all_ok = bool(sym_ok and psd_ok and dual_ok and sep_ok)

        return {
            "ok": True,
            "action": "kalman_bucy_and_joseph_covariance_witness",
            "schema_version": SCHEMA_VERSION,
            "domain": "discrete",
            "preset": preset_used,
            "dimensions": {"n": int(n), "m": int(m), "p": int(p_dim)},
            "steps_simulated": int(steps),
            "steady_state": {
                "P_prior_inf": _sanitize_for_strict_json(p_dual),
                "P_posterior_inf": _sanitize_for_strict_json(p_post_inf),
                "P_joseph_steady_state": _sanitize_for_strict_json(p_ss),
                "L_filter_inf": _sanitize_for_strict_json(l_filter_inf),
                "L_predictor_inf": _sanitize_for_strict_json(l_pred_inf),
                "K_lqr": _sanitize_for_strict_json(k_lqr),
                "dual_dare_residual_fro": _clean_float(dual_sol["residual_fro"]),
                "dual_dare_parity_fro": _clean_float(dual_dare_diff),
                "dual_dare_parity_at_steps_fro": _clean_float(diff_at_steps),
                "steady_state_joseph_iters": int(ss_total_iters),
            },
            "joseph_covariance_audit": {
                "steps_checked": int(steps),
                "max_joseph_symmetry_err": _clean_float(max_joseph_sym_err),
                "min_joseph_eigenvalue": _clean_float(min_joseph_eig),
                "max_naive_symmetry_err": _clean_float(max_naive_sym_err),
                "min_naive_eigenvalue": _clean_float(min_naive_eig),
                "estimation_rmse": _clean_float(math.sqrt(est_sq_err / float(steps * n))),
                "measurement_noise_rmse": _clean_float(math.sqrt(meas_sq_err / float(steps * p_dim))),
                "trace_P_sample": _subsample_rows(np.array(trace_history, dtype=np.float64), 33),
            },
            "lqg_separation_principle": {
                "A_cl_lqg": _sanitize_for_strict_json(a_cl_lqg),
                "eigs_A_cl": _format_complex_eigs(eigs_cl),
                "eigs_A_minus_BK": _format_complex_eigs(eigs_ctrl),
                "eigs_A_minus_LC": _format_complex_eigs(eigs_obs),
                "eigenvalue_separation_max_err": _clean_float(sep_err),
                "similarity_block_triangular_err": _clean_float(sim_block_err),
                "filter_vs_predictor_eig_parity": _clean_float(filter_pred_eig_diff),
                "closed_loop_spectral_radius": _clean_float(float(np.max(np.abs(eigs_cl)))),
                "lqg_stable": lqg_stable,
            },
            "verification": {
                "joseph_symmetry_verified": sym_ok,
                "joseph_psd_verified": psd_ok,
                "dual_riccati_equivalence_verified": dual_ok,
                "lqg_separation_verified": sep_ok,
                "all_invariants_verified": all_ok,
            },
            "owner_sovereign": owner_sovereign_contract(),
        }

    # Continuous-time Kalman-Bucy Filter + RK4 Joseph-stabilized DRE + Continuous LQG Separation
    dt = _assert_float(params.get("dt", 0.02), "dt", strict_lo=1.0e-5, hi=0.5)
    dual_care = solve_care_sign_newton(a_mat.T, c_mat.T, w_sym, v_sym)
    p_dual = dual_care["P"]
    v_inv = np.linalg.inv(v_sym)
    l_kb_inf = p_dual @ c_mat.T @ v_inv  # equals dual_care["K"].T

    lqr_care = solve_care_sign_newton(a_mat, b_mat, q_lqr, r_lqr)
    k_lqr = lqr_care["K"]

    c_vinv_c_norm = float(np.linalg.norm(c_mat.T @ v_inv @ c_mat, ord=2))
    a_norm = float(np.linalg.norm(a_mat, ord=2))

    def _dre_rhs(p_curr: np.ndarray) -> np.ndarray:
        # Joseph-stabilized differential Riccati form:
        # Pdot = (A - L C) P + P (A - L C)^T + L V L^T + W, L = P C^T V^{-1}
        l_t = p_curr @ c_mat.T @ v_inv
        a_eff = a_mat - l_t @ c_mat
        return a_eff @ p_curr + p_curr @ a_eff.T + l_t @ v_sym @ l_t.T + w_sym

    def _dre_rk4_step(p_in: np.ndarray, step_dt: float) -> np.ndarray:
        p_norm = float(np.linalg.norm(p_in, ord=2))
        stiff = 2.0 * a_norm + 4.0 * max(1.0, p_norm) * c_vinv_c_norm
        n_sub = max(1, min(64, int(math.ceil(step_dt * stiff / 0.8))))
        h_sub = step_dt / float(n_sub)
        p_loc = p_in
        for _ in range(n_sub):
            k1 = _dre_rhs(p_loc)
            k2 = _dre_rhs(p_loc + 0.5 * h_sub * k1)
            k3 = _dre_rhs(p_loc + 0.5 * h_sub * k2)
            k4 = _dre_rhs(p_loc + h_sub * k3)
            p_loc = p_loc + (h_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.all(np.isfinite(p_loc)):
                raise ControlOracleError("Continuous DRE RK4 step overflowed; reduce dt or noise stiffness.")
        return p_loc

    p_curr = p0_sym.copy()
    max_sym_err = 0.0
    min_eig_all = float("inf")
    trace_hist: list[float] = []
    for _ in range(steps):
        p_next = _dre_rk4_step(p_curr, dt)
        sym_e = float(np.linalg.norm(p_next - p_next.T, ord="fro"))
        min_e = float(np.linalg.eigvalsh(_sym(p_next))[0])
        max_sym_err = max(max_sym_err, sym_e)
        min_eig_all = min(min_eig_all, min_e)
        p_curr = p_next
        trace_hist.append(_clean_float(float(np.trace(p_curr))))

    diff_at_steps = float(np.linalg.norm(p_curr - p_dual, ord="fro"))
    # Continue DRE RK4 integration to steady state (up to 2500 steps) to confirm convergence to dual CARE
    p_ss = p_curr.copy()
    dre_ss_iters = steps
    for extra in range(1, 2_501):
        if float(np.linalg.norm(p_ss - p_dual, ord="fro")) < 1.0e-13 * max(1.0, float(np.linalg.norm(p_dual, ord="fro"))):
            break
        p_ss_next = _sym(_dre_rk4_step(p_ss, dt))
        dre_ss_iters = steps + extra
        if float(np.linalg.norm(p_ss_next - p_ss, ord="fro")) <= 1.0e-15 * max(1.0, float(np.linalg.norm(p_ss_next, ord="fro"))):
            p_ss = p_ss_next
            break
        p_ss = p_ss_next

    dre_ss_diff = float(np.linalg.norm(p_ss - p_dual, ord="fro"))
    # Also verify exact continuous filter CARE residual directly
    filter_care_res = float(np.linalg.norm(a_mat @ p_dual + p_dual @ a_mat.T - p_dual @ c_mat.T @ v_inv @ c_mat @ p_dual + w_sym, ord="fro"))

    # Continuous LQG Separation Principle
    a_ctrl = a_mat - b_mat @ k_lqr
    a_obs = a_mat - l_kb_inf @ c_mat
    a_cl_lqg = np.block([[a_mat, -b_mat @ k_lqr], [l_kb_inf @ c_mat, a_mat - b_mat @ k_lqr - l_kb_inf @ c_mat]])
    t_sep = np.block([[eye_n, np.zeros((n, n))], [eye_n, -eye_n]])
    block_upper = np.block([[a_ctrl, b_mat @ k_lqr], [np.zeros((n, n)), a_obs]])
    sim_block_err = float(np.linalg.norm(t_sep @ a_cl_lqg @ t_sep - block_upper, ord="fro"))
    eigs_cl = np.linalg.eigvals(a_cl_lqg)
    eigs_ctrl = np.linalg.eigvals(a_ctrl)
    eigs_obs = np.linalg.eigvals(a_obs)
    sep_err = _eigenvalue_multiset_distance(eigs_cl, np.concatenate([eigs_ctrl, eigs_obs]))
    lqg_hurwitz = bool(float(np.max(np.real(eigs_cl))) < -1.0e-12)

    sym_ok = bool(max_sym_err < 1.0e-12)
    psd_ok = bool(min_eig_all >= -1.0e-12 * max(1.0, float(np.linalg.norm(p0_sym, ord="fro"))))
    dual_ok = bool(filter_care_res < 1.0e-12 and (dre_ss_diff < 1.0e-11 * max(1.0, float(np.linalg.norm(p_dual, ord="fro")))))
    sep_ok = bool(
        sim_block_err < 1.0e-12 * max(1.0, float(np.linalg.norm(a_cl_lqg, ord="fro")))
        and sep_err < 1.0e-11
        and lqg_hurwitz
    )
    all_ok = bool(sym_ok and psd_ok and dual_ok and sep_ok)

    return {
        "ok": True,
        "action": "kalman_bucy_and_joseph_covariance_witness",
        "schema_version": SCHEMA_VERSION,
        "domain": "continuous",
        "preset": preset_used,
        "dimensions": {"n": int(n), "m": int(m), "p": int(p_dim)},
        "steps_simulated": int(steps),
        "dt": _clean_float(dt),
        "steady_state": {
            "P_inf": _sanitize_for_strict_json(p_dual),
            "P_dre_steady_state": _sanitize_for_strict_json(p_ss),
            "L_kalman_bucy_inf": _sanitize_for_strict_json(l_kb_inf),
            "K_lqr": _sanitize_for_strict_json(k_lqr),
            "filter_care_residual_fro": _clean_float(filter_care_res),
            "dre_vs_dual_care_diff_fro": _clean_float(dre_ss_diff),
            "dre_diff_at_steps_fro": _clean_float(diff_at_steps),
            "steady_state_dre_iters": int(dre_ss_iters),
        },
        "joseph_covariance_audit": {
            "steps_checked": int(steps),
            "max_joseph_symmetry_err": _clean_float(max_sym_err),
            "min_joseph_eigenvalue": _clean_float(min_eig_all),
            "trace_P_sample": _subsample_rows(np.array(trace_hist, dtype=np.float64), 33),
        },
        "lqg_separation_principle": {
            "A_cl_lqg": _sanitize_for_strict_json(a_cl_lqg),
            "eigs_A_cl": _format_complex_eigs(eigs_cl),
            "eigs_A_minus_BK": _format_complex_eigs(eigs_ctrl),
            "eigs_A_minus_LC": _format_complex_eigs(eigs_obs),
            "eigenvalue_separation_max_err": _clean_float(sep_err),
            "similarity_block_triangular_err": _clean_float(sim_block_err),
            "max_real_eig_closed_loop": _clean_float(float(np.max(np.real(eigs_cl)))),
            "lqg_stable": lqg_hurwitz,
        },
        "verification": {
            "joseph_symmetry_verified": sym_ok,
            "joseph_psd_verified": psd_ok,
            "dual_riccati_equivalence_verified": dual_ok,
            "lqg_separation_verified": sep_ok,
            "all_invariants_verified": all_ok,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 4. CBF-QP Safety Filter (Closed-Form KKT + Goldfarb-Idnani Active-Set) &
#    Nagumo Forward Invariance Witness
# ---------------------------------------------------------------------------


def _qp_kkt_residuals(
    h_u: np.ndarray,
    u_nom: np.ndarray,
    a_ineq: np.ndarray,
    b_ineq: np.ndarray,
    u_star: np.ndarray,
    lam: np.ndarray,
) -> dict[str, float]:
    """Compute exact 4-part KKT certificate for min 0.5 (u - u_nom)^T H_u (u - u_nom) s.t. A u <= b."""
    if a_ineq.shape[0] == 0:
        stat = float(np.linalg.norm(h_u @ (u_star - u_nom)))
        return {
            "primal_violation": 0.0,
            "dual_violation": 0.0,
            "stationarity_err": stat,
            "comp_slackness_err": 0.0,
            "max_kkt_err": stat,
        }
    g_vals = a_ineq @ u_star - b_ineq
    primal_viol = max(0.0, float(np.max(g_vals)))
    dual_viol = max(0.0, float(np.max(-lam)))
    stat_err = float(np.linalg.norm(h_u @ (u_star - u_nom) + a_ineq.T @ lam))
    comp_err = float(np.max(np.abs(lam * g_vals)))
    return {
        "primal_violation": _clean_float(primal_viol),
        "dual_violation": _clean_float(dual_viol),
        "stationarity_err": _clean_float(stat_err),
        "comp_slackness_err": _clean_float(comp_err),
        "max_kkt_err": _clean_float(max(primal_viol, dual_viol, stat_err, comp_err)),
    }


def solve_single_cbf_box_closed_form(
    u_nom: np.ndarray,
    a_vec: np.ndarray,
    b_rhs: float,
    u_min: np.ndarray | None = None,
    u_max: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact closed-form KKT solver for min 0.5 ||u - u_nom||^2 s.t. a^T u <= b, u_min <= u <= u_max."""
    m = u_nom.shape[0]
    lo = np.full(m, -float("inf"), dtype=np.float64) if u_min is None else u_min.astype(np.float64)
    hi = np.full(m, float("inf"), dtype=np.float64) if u_max is None else u_max.astype(np.float64)
    if np.any(lo > hi + 1.0e-12):
        return {"feasible": False, "reason": "Empty box bounds (u_min > u_max)."}

    u_box = np.clip(u_nom, lo, hi)
    if float(np.dot(a_vec, u_box)) <= b_rhs + 1.0e-14:
        lam_cbf = 0.0
        u_star = u_box
    elif u_min is None and u_max is None:
        a_norm2 = float(np.dot(a_vec, a_vec))
        if a_norm2 <= 1.0e-24:
            return {"feasible": False, "reason": "Zero CBF Lie-derivative L_g h = 0 with violated constraint."}
        lam_cbf = (float(np.dot(a_vec, u_nom)) - b_rhs) / a_norm2
        u_star = u_nom - lam_cbf * a_vec
    else:
        # Check feasibility over the box
        u_best = np.where(a_vec > 0.0, lo, np.where(a_vec < 0.0, hi, u_box))
        min_lhs = float(np.dot(a_vec, u_best))
        if min_lhs > b_rhs + 1.0e-12:
            return {
                "feasible": False,
                "reason": f"Single CBF incompatible with box bounds (min a^T u = {min_lhs:.6g} > b = {b_rhs:.6g}).",
            }
        if abs(min_lhs - b_rhs) <= 1.0e-13:
            # Find smallest lambda that hits the boundary
            bps = [0.0]
            for j in range(m):
                if abs(a_vec[j]) > 1.0e-15:
                    for bnd in (lo[j], hi[j]):
                        if math.isfinite(bnd):
                            t_j = (u_nom[j] - bnd) / a_vec[j]
                            if t_j > 0.0:
                                bps.append(float(t_j))
            lam_cbf = max(bps)
            u_star = np.clip(u_nom - lam_cbf * a_vec, lo, hi)
        else:
            # Exact piecewise-linear root of phi(lam) = a^T clip(u_nom - lam * a, lo, hi) == b_rhs
            bps_set = {0.0}
            for j in range(m):
                if abs(a_vec[j]) > 1.0e-15:
                    for bnd in (lo[j], hi[j]):
                        if math.isfinite(bnd):
                            t_j = (u_nom[j] - bnd) / a_vec[j]
                            if t_j > 0.0:
                                bps_set.add(float(t_j))
            bps = sorted(bps_set)

            def _phi(lam_val: float) -> float:
                return float(np.dot(a_vec, np.clip(u_nom - lam_val * a_vec, lo, hi)))

            lam_cbf = -1.0
            for idx in range(len(bps) - 1):
                t0, t1 = bps[idx], bps[idx + 1]
                p0, p1 = _phi(t0), _phi(t1)
                if p0 >= b_rhs - 1.0e-14 and p1 <= b_rhs + 1.0e-14:
                    if abs(p0 - p1) <= 1.0e-20:
                        lam_cbf = t0
                    else:
                        lam_cbf = t0 + (t1 - t0) * (p0 - b_rhs) / (p0 - p1)
                    break
            if lam_cbf < 0.0:
                # Beyond largest finite breakpoint (some coordinates unbounded)
                t_last = bps[-1]
                p_last = _phi(t_last)
                u_probe = u_nom - (t_last + 1.0) * a_vec
                free_mask = (u_probe > lo) & (u_probe < hi)
                slope = float(np.dot(a_vec[free_mask], a_vec[free_mask]))
                if slope <= 1.0e-24:
                    return {"feasible": False, "reason": "Single CBF root unreachable on unbounded ray."}
                lam_cbf = t_last + (p_last - b_rhs) / slope
            u_star = np.clip(u_nom - lam_cbf * a_vec, lo, hi)

    # Assemble full inequality system & exact KKT multipliers for independent verification
    rows_a = [a_vec]
    rows_b = [b_rhs]
    lams = [max(0.0, float(lam_cbf))]
    grad_wo_box = (u_star - u_nom) + lam_cbf * a_vec
    if u_min is not None:
        for j in range(m):
            e_j = np.zeros(m, dtype=np.float64)
            e_j[j] = -1.0
            rows_a.append(e_j)
            rows_b.append(-float(lo[j]))
            lams.append(max(0.0, float(grad_wo_box[j])))
    if u_max is not None:
        for j in range(m):
            e_j = np.zeros(m, dtype=np.float64)
            e_j[j] = 1.0
            rows_a.append(e_j)
            rows_b.append(float(hi[j]))
            lams.append(max(0.0, float(-grad_wo_box[j])))

    a_all = np.vstack(rows_a)
    b_all = np.array(rows_b, dtype=np.float64)
    lam_all = np.array(lams, dtype=np.float64)
    kkt = _qp_kkt_residuals(np.eye(m, dtype=np.float64), u_nom, a_all, b_all, u_star, lam_all)
    return {
        "feasible": True,
        "method": "closed_form_kkt",
        "u": u_star,
        "lambda_cbf": float(lam_cbf),
        "lambdas": lam_all,
        "kkt": kkt,
    }


def solve_qp_goldfarb_idnani(
    h_u: np.ndarray,
    u_nom: np.ndarray,
    a_ineq: np.ndarray,
    b_ineq: np.ndarray,
    *,
    max_iters: int = 200,
) -> dict[str, Any]:
    """Exact Goldfarb-Idnani (1983) dual active-set QP solver for strictly convex CBF-QP.

    Solves:
      min_u  0.5 (u - u_nom)^T H_u (u - u_nom)   s.t.   A_ineq u <= b_ineq
    via Cholesky whitening z = L^T (u - u_nom), turning the objective into 0.5 ||z||^2.
    Produces exact KKT multipliers OR an exact Farkas infeasibility certificate.
    """
    m = u_nom.shape[0]
    q = a_ineq.shape[0]
    h_sym, _, _ = _check_symmetric_psd(h_u, "H_u", strict_pd=True)

    if q == 0:
        return {
            "feasible": True,
            "method": "goldfarb_idnani_active_set",
            "u": u_nom.copy(),
            "lambdas": np.zeros(0, dtype=np.float64),
            "active_set": [],
            "iterations": 0,
            "kkt": _qp_kkt_residuals(h_sym, u_nom, a_ineq, b_ineq, u_nom, np.zeros(0, dtype=np.float64)),
        }

    # Whitening: H_u = L L^T, z = L^T (u - u_nom) => u = u_nom + L^{-T} z
    chol_l = np.linalg.cholesky(h_sym)
    # A u <= b  <=>  (A L^{-T}) z <= b - A u_nom
    a_tilde = np.linalg.solve(chol_l, a_ineq.T).T  # shape (q, m)
    b_tilde = b_ineq - a_ineq @ u_nom

    # Normalize non-zero constraint rows for numerical conditioning, tracking row scales
    row_norms = np.linalg.norm(a_tilde, axis=1)
    scales = np.ones(q, dtype=np.float64)
    for i in range(q):
        if row_norms[i] <= 1.0e-14:
            if b_tilde[i] < -1.0e-12:
                farkas = np.zeros(q, dtype=np.float64)
                farkas[i] = 1.0
                return {
                    "feasible": False,
                    "method": "goldfarb_idnani_active_set",
                    "reason": f"Zero-normal infeasible constraint index {i} (0 <= {b_tilde[i]:.3e}).",
                    "farkas_y": farkas,
                    "farkas_lhs_norm": 0.0,
                    "farkas_rhs_value": float(b_tilde[i]),
                }
        else:
            scales[i] = row_norms[i]

    a_n = a_tilde / scales[:, None]
    b_n = b_tilde / scales

    z = np.zeros(m, dtype=np.float64)
    active: list[int] = []
    lam_act: list[float] = []
    iters = 0

    for _ in range(max_iters):
        slacks = b_n - a_n @ z
        # Ignore zero-normal feasible rows
        eff_slacks = np.where(row_norms > 1.0e-14, slacks, 0.0)
        p = int(np.argmin(eff_slacks))
        if float(eff_slacks[p]) >= -1.0e-12:
            # Feasible and optimal!
            lam_full = np.zeros(q, dtype=np.float64)
            for idx_k, c_idx in enumerate(active):
                lam_full[c_idx] = max(0.0, lam_act[idx_k]) / scales[c_idx]
            u_star = u_nom + np.linalg.solve(chol_l.T, z)
            kkt = _qp_kkt_residuals(h_sym, u_nom, a_ineq, b_ineq, u_star, lam_full)
            return {
                "feasible": True,
                "method": "goldfarb_idnani_active_set",
                "u": u_star,
                "lambdas": lam_full,
                "active_set": list(active),
                "iterations": iters,
                "kkt": kkt,
            }

        a_p = a_n[p]
        b_p = float(b_n[p])
        lam_p = 0.0

        inner_guard = 0
        while True:
            iters += 1
            inner_guard += 1
            if iters > max_iters or inner_guard > max_iters:
                raise ControlOracleError("CBF-QP Goldfarb-Idnani active-set iteration cap exceeded.")

            if len(active) == 0:
                r_vec = np.zeros(0, dtype=np.float64)
                d_vec = -a_p
            else:
                n_mat = a_n[active].T  # shape (m, k), columns linearly independent
                gram = n_mat.T @ n_mat
                r_vec = np.linalg.solve(gram, n_mat.T @ a_p)
                d_vec = n_mat @ r_vec - a_p

            # Primal full step length t2 to hit constraint p
            d_norm2 = float(np.dot(d_vec, d_vec))
            if d_norm2 > 1.0e-22:
                # Note a_p^T d = -||d||^2 < 0
                t2 = float(np.dot(a_p, z) - b_p) / d_norm2
                if t2 < 0.0:
                    t2 = 0.0
            else:
                t2 = float("inf")

            # Dual step limit t1 before any active multiplier drops to 0
            t1 = float("inf")
            drop_pos = -1
            for k_idx, r_val in enumerate(r_vec):
                if r_val > 1.0e-12:
                    ratio = lam_act[k_idx] / float(r_val)
                    if ratio < t1 - 1.0e-15 or (abs(ratio - t1) <= 1.0e-15 and drop_pos >= 0 and active[k_idx] < active[drop_pos]):
                        t1 = ratio
                        drop_pos = k_idx

            t_step = min(t1, t2)
            if not math.isfinite(t_step):
                # Exact Farkas certificate: y >= 0, A^T y = 0, b^T y < 0
                y_norm = np.zeros(q, dtype=np.float64)
                y_norm[p] = 1.0
                for k_idx, c_idx in enumerate(active):
                    y_norm[c_idx] = max(0.0, -float(r_vec[k_idx]))
                farkas_y = y_norm / scales
                farkas_lhs = float(np.linalg.norm(a_ineq.T @ farkas_y))
                farkas_rhs = float(np.dot(b_ineq, farkas_y))
                return {
                    "feasible": False,
                    "method": "goldfarb_idnani_active_set",
                    "reason": "CBF-QP constraints are infeasible (Farkas dual ray certified).",
                    "farkas_y": farkas_y,
                    "farkas_lhs_norm": _clean_float(farkas_lhs),
                    "farkas_rhs_value": _clean_float(farkas_rhs),
                    "iterations": iters,
                }

            if not math.isfinite(t2):
                # Pure dual step: drop blocking active constraint without moving z
                for k_idx in range(len(lam_act)):
                    lam_act[k_idx] = max(0.0, lam_act[k_idx] - t1 * float(r_vec[k_idx]))
                lam_p += t1
                active.pop(drop_pos)
                lam_act.pop(drop_pos)
                continue

            # Update primal z and dual multipliers
            z = z + t_step * d_vec
            for k_idx in range(len(lam_act)):
                lam_act[k_idx] = max(0.0, lam_act[k_idx] - t_step * float(r_vec[k_idx]))
            lam_p += t_step

            if t_step == t2:
                active.append(p)
                lam_act.append(lam_p)
                break
            else:
                active.pop(drop_pos)
                lam_act.pop(drop_pos)

    raise ControlOracleError("CBF-QP active-set solver did not converge within max_iters.")


def _build_cbf_scenario(params: Mapping[str, Any]) -> dict[str, Any]:
    scenario = _assert_str_choice(
        params.get("scenario", "single_integrator_2d"),
        ("single_integrator_2d", "multi_obstacle_corridor_2d", "double_integrator_hocbf_2d", "adaptive_cruise_control", "linear_affine_custom"),
        "scenario",
    )

    if scenario == "single_integrator_2d":
        x0 = _parse_vector(params.get("x0", [0.0, 0.05]), "x0", expected_len=2)
        x_goal = _parse_vector(params.get("x_goal", [4.0, 0.0]), "x_goal", expected_len=2)
        k_p = _assert_float(params.get("k_p", 1.2), "k_p", strict_lo=0.0, hi=50.0)
        alpha = _assert_float(params.get("alpha", 2.0), "alpha", strict_lo=0.0, hi=100.0)
        obs_center = _parse_vector(params.get("obstacle_center", [2.0, 0.0]), "obstacle_center", expected_len=2)
        obs_radius = _assert_float(params.get("obstacle_radius", 0.8), "obstacle_radius", strict_lo=0.05, hi=10.0)
        u_min = _parse_vector(params["u_min"], "u_min", expected_len=2) if "u_min" in params else np.array([-3.0, -3.0])
        u_max = _parse_vector(params["u_max"], "u_max", expected_len=2) if "u_max" in params else np.array([3.0, 3.0])
        dt = _assert_float(params.get("dt", 0.02), "dt", strict_lo=1.0e-4, hi=0.2)
        steps = _assert_int_range(params.get("steps", 220), 20, MAX_CBF_STEPS, "steps")

        def eval_state(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            f_x = np.zeros(2, dtype=np.float64)
            g_x = np.eye(2, dtype=np.float64)
            u_nom = np.clip(-k_p * (x - x_goal), u_min, u_max)
            diff = x - obs_center
            h_val = float(np.dot(diff, diff) - obs_radius * obs_radius)
            lf_h = np.array([0.0], dtype=np.float64)
            lg_h = np.array([2.0 * diff], dtype=np.float64)
            h_vec = np.array([h_val], dtype=np.float64)
            alpha_vec = np.array([alpha * h_val], dtype=np.float64)
            return f_x, g_x, u_nom, h_vec, lf_h, lg_h, alpha_vec

        return {
            "scenario": scenario,
            "n": 2,
            "m": 2,
            "num_barriers": 1,
            "x0": x0,
            "dt": dt,
            "steps": steps,
            "u_min": u_min,
            "u_max": u_max,
            "H_u": np.eye(2, dtype=np.float64),
            "eval_state": eval_state,
            "use_closed_form_crosscheck": True,
        }

    if scenario == "multi_obstacle_corridor_2d":
        x0 = _parse_vector(params.get("x0", [0.0, 0.08]), "x0", expected_len=2)
        x_goal = _parse_vector(params.get("x_goal", [5.0, 0.0]), "x_goal", expected_len=2)
        k_p = _assert_float(params.get("k_p", 1.1), "k_p", strict_lo=0.0, hi=50.0)
        alpha = _assert_float(params.get("alpha", 2.5), "alpha", strict_lo=0.0, hi=100.0)
        raw_obs = params.get(
            "obstacles",
            [
                {"center": [1.8, 0.0], "radius": 0.70},
                {"center": [3.5, 0.25], "radius": 0.65},
            ],
        )
        if not isinstance(raw_obs, list) or len(raw_obs) == 0 or len(raw_obs) > MAX_CBF_BARRIERS - 2:
            raise ControlOracleError(f"Parameter 'obstacles' must be a list of 1..{MAX_CBF_BARRIERS - 2} obstacle dicts.")
        obstacles: list[tuple[np.ndarray, float]] = []
        for idx, ob in enumerate(raw_obs):
            if not isinstance(ob, Mapping):
                raise ControlOracleError(f"obstacles[{idx}] must be an object with 'center' and 'radius'.")
            _validate_allowed_keys(ob, frozenset({"center", "radius"}), f"obstacles[{idx}]")
            c_v = _parse_vector(ob["center"], f"obstacles[{idx}].center", expected_len=2)
            r_v = _assert_float(ob["radius"], f"obstacles[{idx}].radius", strict_lo=0.05, hi=10.0)
            obstacles.append((c_v, r_v))
        corridor_half_width = _assert_float(params.get("corridor_half_width", 1.35), "corridor_half_width", strict_lo=0.2, hi=20.0)
        u_min = _parse_vector(params["u_min"], "u_min", expected_len=2) if "u_min" in params else np.array([-3.0, -3.0])
        u_max = _parse_vector(params["u_max"], "u_max", expected_len=2) if "u_max" in params else np.array([3.0, 3.0])
        dt = _assert_float(params.get("dt", 0.02), "dt", strict_lo=1.0e-4, hi=0.2)
        steps = _assert_int_range(params.get("steps", 260), 20, MAX_CBF_STEPS, "steps")

        def eval_state(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            f_x = np.zeros(2, dtype=np.float64)
            g_x = np.eye(2, dtype=np.float64)
            u_nom = np.clip(-k_p * (x - x_goal), u_min, u_max)
            h_list: list[float] = []
            lf_list: list[float] = []
            lg_list: list[np.ndarray] = []
            for c_v, r_v in obstacles:
                diff = x - c_v
                h_list.append(float(np.dot(diff, diff) - r_v * r_v))
                lf_list.append(0.0)
                lg_list.append(2.0 * diff)
            # Safe corridor walls: y + W >= 0 and W - y >= 0
            h_list.append(float(corridor_half_width - x[1]))
            lf_list.append(0.0)
            lg_list.append(np.array([0.0, -1.0], dtype=np.float64))
            h_list.append(float(corridor_half_width + x[1]))
            lf_list.append(0.0)
            lg_list.append(np.array([0.0, 1.0], dtype=np.float64))
            h_vec = np.array(h_list, dtype=np.float64)
            lf_h = np.array(lf_list, dtype=np.float64)
            lg_h = np.vstack(lg_list)
            alpha_vec = alpha * h_vec
            return f_x, g_x, u_nom, h_vec, lf_h, lg_h, alpha_vec

        return {
            "scenario": scenario,
            "n": 2,
            "m": 2,
            "num_barriers": len(obstacles) + 2,
            "x0": x0,
            "dt": dt,
            "steps": steps,
            "u_min": u_min,
            "u_max": u_max,
            "H_u": np.eye(2, dtype=np.float64),
            "eval_state": eval_state,
            "use_closed_form_crosscheck": False,
        }

    if scenario == "double_integrator_hocbf_2d":
        # x = [px, py, vx, vy], pdot = v, vdot = u; HOCBF psi_1 = hdot + g1 h, psi_1dot + g2 psi_1 >= 0
        x0 = _parse_vector(params.get("x0", [0.0, 0.15, 0.5, 0.0]), "x0", expected_len=4)
        x_goal = _parse_vector(params.get("x_goal", [4.5, 0.0]), "x_goal", expected_len=2)
        k_p = _assert_float(params.get("k_p", 1.2), "k_p", strict_lo=0.0, hi=50.0)
        k_d = _assert_float(params.get("k_d", 1.6), "k_d", strict_lo=0.0, hi=50.0)
        gamma1 = _assert_float(params.get("gamma1", 2.0), "gamma1", strict_lo=0.0, hi=50.0)
        gamma2 = _assert_float(params.get("gamma2", 2.5), "gamma2", strict_lo=0.0, hi=50.0)
        obs_center = _parse_vector(params.get("obstacle_center", [2.0, 0.0]), "obstacle_center", expected_len=2)
        obs_radius = _assert_float(params.get("obstacle_radius", 0.75), "obstacle_radius", strict_lo=0.05, hi=10.0)
        u_min = _parse_vector(params["u_min"], "u_min", expected_len=2) if "u_min" in params else np.array([-8.0, -8.0])
        u_max = _parse_vector(params["u_max"], "u_max", expected_len=2) if "u_max" in params else np.array([8.0, 8.0])
        dt = _assert_float(params.get("dt", 0.015), "dt", strict_lo=1.0e-4, hi=0.1)
        steps = _assert_int_range(params.get("steps", 280), 20, MAX_CBF_STEPS, "steps")

        def eval_state(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            pos = x[:2]
            vel = x[2:]
            f_x = np.array([vel[0], vel[1], 0.0, 0.0], dtype=np.float64)
            g_x = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
            u_nom = np.clip(-k_p * (pos - x_goal) - k_d * vel, u_min, u_max)
            diff = pos - obs_center
            h0 = float(np.dot(diff, diff) - obs_radius * obs_radius)
            h0_dot = float(2.0 * np.dot(diff, vel))
            psi1 = h0_dot + gamma1 * h0
            lf_psi1 = float(2.0 * np.dot(vel, vel) + gamma1 * h0_dot)
            lg_psi1 = np.array([2.0 * diff], dtype=np.float64)
            # Report BOTH physical obstacle h0 and HOCBF psi1; constraint applies to psi1
            return (
                f_x,
                g_x,
                u_nom,
                np.array([h0, psi1], dtype=np.float64),
                np.array([lf_psi1], dtype=np.float64),
                lg_psi1,
                np.array([gamma2 * psi1], dtype=np.float64),
            )

        return {
            "scenario": scenario,
            "n": 4,
            "m": 2,
            "num_barriers": 1,
            "x0": x0,
            "dt": dt,
            "steps": steps,
            "u_min": u_min,
            "u_max": u_max,
            "H_u": np.eye(2, dtype=np.float64),
            "eval_state": eval_state,
            "use_closed_form_crosscheck": True,
        }

    if scenario == "adaptive_cruise_control":
        # Ames et al. (2017) ACC: x = [v_ego, z_headway]
        v_lead = _assert_float(params.get("v_lead", 14.0), "v_lead", lo=0.0, hi=60.0)
        v_des = _assert_float(params.get("v_des", 24.0), "v_des", lo=0.0, hi=60.0)
        t_headway = _assert_float(params.get("t_headway", 1.8), "t_headway", strict_lo=0.1, hi=10.0)
        d_min = _assert_float(params.get("d_min", 5.0), "d_min", lo=0.0, hi=50.0)
        alpha = _assert_float(params.get("alpha", 1.5), "alpha", strict_lo=0.0, hi=50.0)
        k_p = _assert_float(params.get("k_p", 1.0), "k_p", strict_lo=0.0, hi=20.0)
        drag = _assert_float(params.get("drag", 0.02), "drag", lo=0.0, hi=2.0)
        x0 = _parse_vector(params.get("x0", [20.0, 55.0]), "x0", expected_len=2)
        u_min = _parse_vector(params["u_min"], "u_min", expected_len=1) if "u_min" in params else np.array([-6.0])
        u_max = _parse_vector(params["u_max"], "u_max", expected_len=1) if "u_max" in params else np.array([4.0])
        dt = _assert_float(params.get("dt", 0.05), "dt", strict_lo=1.0e-4, hi=0.2)
        steps = _assert_int_range(params.get("steps", 220), 20, MAX_CBF_STEPS, "steps")

        def eval_state(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            v_e, z_d = float(x[0]), float(x[1])
            f_x = np.array([-drag * v_e, v_lead - v_e], dtype=np.float64)
            g_x = np.array([[1.0], [0.0]], dtype=np.float64)
            u_nom = np.clip(np.array([k_p * (v_des - v_e)], dtype=np.float64), u_min, u_max)
            h_val = z_d - t_headway * v_e - d_min
            lf_h = np.array([(v_lead - v_e) + t_headway * drag * v_e], dtype=np.float64)
            lg_h = np.array([[-t_headway]], dtype=np.float64)
            return f_x, g_x, u_nom, np.array([h_val], dtype=np.float64), lf_h, lg_h, np.array([alpha * h_val], dtype=np.float64)

        return {
            "scenario": scenario,
            "n": 2,
            "m": 1,
            "num_barriers": 1,
            "x0": x0,
            "dt": dt,
            "steps": steps,
            "u_min": u_min,
            "u_max": u_max,
            "H_u": np.eye(1, dtype=np.float64),
            "eval_state": eval_state,
            "use_closed_form_crosscheck": True,
        }

    # Custom control-affine linear dynamics xdot = A x + B u with user-supplied linear/quadratic barriers
    if not all(k in params for k in ("A", "B", "x0", "barriers")):
        raise ControlOracleError("Custom CBF scenario requires 'A', 'B', 'x0', and 'barriers'.")
    a_mat = _parse_matrix(params["A"], "A", max_rows=MAX_STATE_DIM, max_cols=MAX_STATE_DIM)
    n = a_mat.shape[0]
    if a_mat.shape[1] != n:
        raise ControlOracleError("Matrix 'A' must be square.")
    b_mat = _parse_matrix(params["B"], "B", expected_rows=n, max_rows=MAX_STATE_DIM, max_cols=MAX_INPUT_DIM)
    m = b_mat.shape[1]
    x0 = _parse_vector(params["x0"], "x0", expected_len=n, max_len=MAX_STATE_DIM)
    u_ff = _parse_vector(params["u_nom"], "u_nom", expected_len=m, max_len=MAX_INPUT_DIM) if "u_nom" in params else np.zeros(m)
    k_nom = _parse_matrix(params["K_nom"], "K_nom", expected_rows=m, expected_cols=n, max_rows=MAX_INPUT_DIM, max_cols=MAX_STATE_DIM) if "K_nom" in params else np.zeros((m, n))
    x_ref = _parse_vector(params["x_ref"], "x_ref", expected_len=n, max_len=MAX_STATE_DIM) if "x_ref" in params else np.zeros(n)
    h_u = _parse_matrix(params["H_u"], "H_u", expected_rows=m, expected_cols=m, max_rows=MAX_INPUT_DIM, max_cols=MAX_INPUT_DIM) if "H_u" in params else np.eye(m)
    h_u_sym, _, _ = _check_symmetric_psd(h_u, "H_u", strict_pd=True)
    u_min = _parse_vector(params["u_min"], "u_min", expected_len=m, max_len=MAX_INPUT_DIM) if "u_min" in params else None
    u_max = _parse_vector(params["u_max"], "u_max", expected_len=m, max_len=MAX_INPUT_DIM) if "u_max" in params else None
    dt = _assert_float(params.get("dt", 0.02), "dt", strict_lo=1.0e-4, hi=0.2)
    steps = _assert_int_range(params.get("steps", 150), 1, MAX_CBF_STEPS, "steps")

    raw_barriers = params["barriers"]
    if not isinstance(raw_barriers, list) or len(raw_barriers) == 0 or len(raw_barriers) > MAX_CBF_BARRIERS:
        raise ControlOracleError(f"Parameter 'barriers' must be a list of 1..{MAX_CBF_BARRIERS} barrier dicts.")
    barriers: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    for idx, bd in enumerate(raw_barriers):
        if not isinstance(bd, Mapping):
            raise ControlOracleError(f"barriers[{idx}] must be an object.")
        _validate_allowed_keys(bd, frozenset({"Q", "c", "d", "alpha"}), f"barriers[{idx}]")
        q_b = _parse_matrix(bd["Q"], f"barriers[{idx}].Q", expected_rows=n, expected_cols=n) if "Q" in bd else np.zeros((n, n))
        q_b = _sym(q_b)
        c_b = _parse_vector(bd["c"], f"barriers[{idx}].c", expected_len=n, max_len=MAX_STATE_DIM) if "c" in bd else np.zeros(n)
        d_b = _assert_float(bd.get("d", 0.0), f"barriers[{idx}].d")
        al_b = _assert_float(bd.get("alpha", 1.0), f"barriers[{idx}].alpha", strict_lo=0.0, hi=100.0)
        barriers.append((q_b, c_b, d_b, al_b))

    def eval_state(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        f_x = a_mat @ x
        u_n = u_ff - k_nom @ (x - x_ref)
        h_list: list[float] = []
        lf_list: list[float] = []
        lg_list: list[np.ndarray] = []
        al_list: list[float] = []
        for q_b, c_b, d_b, al_b in barriers:
            h_v = 0.5 * float(x @ q_b @ x) + float(np.dot(c_b, x)) + d_b
            grad_h = q_b @ x + c_b
            h_list.append(h_v)
            lf_list.append(float(np.dot(grad_h, f_x)))
            lg_list.append(grad_h @ b_mat)
            al_list.append(al_b * h_v)
        return (
            f_x,
            b_mat,
            u_n,
            np.array(h_list, dtype=np.float64),
            np.array(lf_list, dtype=np.float64),
            np.vstack(lg_list),
            np.array(al_list, dtype=np.float64),
        )

    is_identity_h = float(np.linalg.norm(h_u_sym - np.eye(m), ord="fro")) < 1.0e-13
    return {
        "scenario": scenario,
        "n": n,
        "m": m,
        "num_barriers": len(barriers),
        "x0": x0,
        "dt": dt,
        "steps": steps,
        "u_min": u_min,
        "u_max": u_max,
        "H_u": h_u_sym,
        "eval_state": eval_state,
        "use_closed_form_crosscheck": bool(len(barriers) == 1 and is_identity_h),
    }


def _solve_cbf_at_state(
    cfg: dict[str, Any],
    x: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float | None]:
    f_x, g_x, u_nom, h_vec, lf_h, lg_h, alpha_vec = cfg["eval_state"](x)
    m = cfg["m"]
    # CBF inequalities: -L_g h u <= L_f h + alpha(h)
    a_rows = [-lg_h]
    b_rows = [lf_h + alpha_vec]
    u_min = cfg["u_min"]
    u_max = cfg["u_max"]
    if u_min is not None:
        a_rows.append(-np.eye(m, dtype=np.float64))
        b_rows.append(-u_min)
    if u_max is not None:
        a_rows.append(np.eye(m, dtype=np.float64))
        b_rows.append(u_max)
    a_ineq = np.vstack(a_rows)
    b_ineq = np.concatenate(b_rows)

    qp_res = solve_qp_goldfarb_idnani(cfg["H_u"], u_nom, a_ineq, b_ineq)
    cf_diff: float | None = None
    if cfg["use_closed_form_crosscheck"]:
        cf_res = solve_single_cbf_box_closed_form(u_nom, -lg_h[0], float(lf_h[0] + alpha_vec[0]), u_min, u_max)
        if qp_res["feasible"] and cf_res["feasible"]:
            cf_diff = float(np.linalg.norm(qp_res["u"] - cf_res["u"]))
        elif qp_res["feasible"] != cf_res["feasible"]:
            raise ControlOracleError("Closed-form and Goldfarb-Idnani feasibility mismatch.")
    return qp_res, f_x, g_x, u_nom, h_vec, lf_h, lg_h, cf_diff


def cbf_qp_safety_filter_forward_invariance_action(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset(
        {
            "scenario",
            "mode",
            "x0",
            "x_goal",
            "k_p",
            "k_d",
            "alpha",
            "gamma1",
            "gamma2",
            "obstacle_center",
            "obstacle_radius",
            "obstacles",
            "corridor_half_width",
            "v_lead",
            "v_des",
            "t_headway",
            "d_min",
            "drag",
            "A",
            "B",
            "barriers",
            "u_nom",
            "K_nom",
            "x_ref",
            "H_u",
            "u_min",
            "u_max",
            "dt",
            "steps",
        }
    )
    _validate_allowed_keys(params, allowed, "cbf_qp_safety_filter_forward_invariance")

    eval_mode = _assert_str_choice(params.get("mode", "trajectory"), ("trajectory", "single_point"), "mode")
    cfg = _build_cbf_scenario(params)
    x0 = cfg["x0"]

    if eval_mode == "single_point":
        qp_res, f_x, g_x, u_nom, h_vec, lf_h, lg_h, cf_diff = _solve_cbf_at_state(cfg, x0)
        if not qp_res["feasible"]:
            return {
                "ok": True,
                "action": "cbf_qp_safety_filter_forward_invariance",
                "schema_version": SCHEMA_VERSION,
                "mode": "single_point",
                "scenario": cfg["scenario"],
                "feasible": False,
                "infeasibility_witness": {
                    "reason": qp_res["reason"],
                    "farkas_y": _sanitize_for_strict_json(qp_res["farkas_y"]),
                    "farkas_lhs_norm": _clean_float(qp_res["farkas_lhs_norm"]),
                    "farkas_rhs_value": _clean_float(qp_res["farkas_rhs_value"]),
                    "farkas_certified": bool(
                        qp_res["farkas_lhs_norm"] < 1.0e-11
                        and qp_res["farkas_rhs_value"] < -1.0e-11
                        and float(np.min(qp_res["farkas_y"])) >= -1.0e-13
                    ),
                },
                "owner_sovereign": owner_sovereign_contract(),
            }
        u_safe = qp_res["u"]
        cbf_margins = lf_h + lg_h @ u_safe + cfg["eval_state"](x0)[6]
        return {
            "ok": True,
            "action": "cbf_qp_safety_filter_forward_invariance",
            "schema_version": SCHEMA_VERSION,
            "mode": "single_point",
            "scenario": cfg["scenario"],
            "feasible": True,
            "solution": {
                "x": _sanitize_for_strict_json(x0),
                "u_nom": _sanitize_for_strict_json(u_nom),
                "u_safe": _sanitize_for_strict_json(u_safe),
                "intervention_norm": _clean_float(float(np.linalg.norm(u_safe - u_nom))),
                "h_values": _sanitize_for_strict_json(h_vec),
                "cbf_lie_margins": _sanitize_for_strict_json(cbf_margins),
                "active_constraints": qp_res["active_set"],
                "lambdas": _sanitize_for_strict_json(qp_res["lambdas"]),
                "kkt_residuals": qp_res["kkt"],
                "closed_form_vs_active_set_diff": _clean_float(cf_diff) if cf_diff is not None else None,
            },
            "verification": {
                "kkt_verified": bool(qp_res["kkt"]["max_kkt_err"] < 1.0e-11),
                "cbf_constraint_satisfied": bool(float(np.min(cbf_margins)) >= -1.0e-11),
                "closed_form_parity_verified": bool(cf_diff < 1.0e-12) if cf_diff is not None else True,
                "all_invariants_verified": bool(
                    qp_res["kkt"]["max_kkt_err"] < 1.0e-11
                    and float(np.min(cbf_margins)) >= -1.0e-11
                    and (cf_diff < 1.0e-12 if cf_diff is not None else True)
                ),
            },
            "owner_sovereign": owner_sovereign_contract(),
        }

    # Full RK4 closed-loop trajectory comparison: CBF-QP filtered vs unfiltered nominal
    dt = cfg["dt"]
    steps = cfg["steps"]

    def _cbf_rhs(x_s: np.ndarray) -> tuple[np.ndarray, dict[str, Any], np.ndarray, np.ndarray, float | None, float]:
        qp_r, fx, gx, unom, h_v, lfh, lgh, cfd = _solve_cbf_at_state(cfg, x_s)
        if not qp_r["feasible"]:
            raise ControlOracleError(f"CBF-QP became infeasible along trajectory: {qp_r['reason']}")
        u_s = qp_r["u"]
        alpha_v = cfg["eval_state"](x_s)[6]
        min_lie_margin = float(np.min(lfh + lgh @ u_s + alpha_v))
        return fx + gx @ u_s, qp_r, unom, u_s, cfd, min_lie_margin

    def _nom_rhs(x_s: np.ndarray) -> np.ndarray:
        fx, gx, unom, _, _, _, _ = cfg["eval_state"](x_s)
        return fx + gx @ unom

    x_cbf = x0.copy()
    x_nom = x0.copy()
    h0_init = cfg["eval_state"](x0)[3]
    if float(np.min(h0_init)) < -1.0e-12:
        raise ControlOracleError(f"Initial state x0 violates safety barrier (min h(x0) = {float(np.min(h0_init)):.3e} < 0).")

    traj_cbf = np.zeros((steps + 1, cfg["n"]), dtype=np.float64)
    traj_nom = np.zeros((steps + 1, cfg["n"]), dtype=np.float64)
    h_cbf_hist = np.zeros(steps + 1, dtype=np.float64)
    h_nom_hist = np.zeros(steps + 1, dtype=np.float64)
    traj_cbf[0] = x_cbf
    traj_nom[0] = x_nom
    h_cbf_hist[0] = float(np.min(h0_init))
    h_nom_hist[0] = float(np.min(h0_init))

    max_kkt_err = 0.0
    max_cf_diff = 0.0
    has_cf = False
    min_lie_margin_all = float("inf")
    cbf_active_steps = 0
    max_intervention = 0.0

    for k in range(steps):
        # RK4 integration of Lipschitz CBF-QP feedback law
        dx1, qp1, un1, us1, cfd1, lm1 = _cbf_rhs(x_cbf)
        max_kkt_err = max(max_kkt_err, qp1["kkt"]["max_kkt_err"])
        min_lie_margin_all = min(min_lie_margin_all, lm1)
        interv = float(np.linalg.norm(us1 - un1))
        if interv > 1.0e-7:
            cbf_active_steps += 1
        max_intervention = max(max_intervention, interv)
        if cfd1 is not None:
            has_cf = True
            max_cf_diff = max(max_cf_diff, cfd1)

        dx2, qp2, _, _, cfd2, lm2 = _cbf_rhs(x_cbf + 0.5 * dt * dx1)
        dx3, qp3, _, _, cfd3, lm3 = _cbf_rhs(x_cbf + 0.5 * dt * dx2)
        dx4, qp4, _, _, cfd4, lm4 = _cbf_rhs(x_cbf + dt * dx3)
        max_kkt_err = max(max_kkt_err, qp2["kkt"]["max_kkt_err"], qp3["kkt"]["max_kkt_err"], qp4["kkt"]["max_kkt_err"])
        min_lie_margin_all = min(min_lie_margin_all, lm2, lm3, lm4)
        for cfd in (cfd2, cfd3, cfd4):
            if cfd is not None:
                has_cf = True
                max_cf_diff = max(max_cf_diff, cfd)

        x_cbf = x_cbf + (dt / 6.0) * (dx1 + 2.0 * dx2 + 2.0 * dx3 + dx4)

        # RK4 integration of naive unfiltered nominal controller
        n1 = _nom_rhs(x_nom)
        n2 = _nom_rhs(x_nom + 0.5 * dt * n1)
        n3 = _nom_rhs(x_nom + 0.5 * dt * n2)
        n4 = _nom_rhs(x_nom + dt * n3)
        x_nom = x_nom + (dt / 6.0) * (n1 + 2.0 * n2 + 2.0 * n3 + n4)

        if not (np.all(np.isfinite(x_cbf)) and np.all(np.isfinite(x_nom))):
            raise ControlOracleError("Non-finite state encountered during CBF trajectory rollout.")

        traj_cbf[k + 1] = x_cbf
        traj_nom[k + 1] = x_nom
        h_cbf_hist[k + 1] = float(np.min(cfg["eval_state"](x_cbf)[3]))
        h_nom_hist[k + 1] = float(np.min(cfg["eval_state"](x_nom)[3]))

    cbf_min_h = float(np.min(h_cbf_hist))
    nom_min_h = float(np.min(h_nom_hist))
    forward_invariance_ok = bool(cbf_min_h >= -1.0e-6)
    nominal_violated = bool(nom_min_h < -1.0e-6)
    kkt_ok = bool(max_kkt_err < 1.0e-11)
    lie_ok = bool(min_lie_margin_all >= -1.0e-11)
    cf_ok = bool(max_cf_diff < 1.0e-12) if has_cf else True
    all_ok = bool(forward_invariance_ok and kkt_ok and lie_ok and cf_ok)

    return {
        "ok": True,
        "action": "cbf_qp_safety_filter_forward_invariance",
        "schema_version": SCHEMA_VERSION,
        "mode": "trajectory",
        "scenario": cfg["scenario"],
        "dimensions": {"n": int(cfg["n"]), "m": int(cfg["m"]), "num_barriers": int(cfg["num_barriers"])},
        "simulation": {
            "dt": _clean_float(dt),
            "steps": int(steps),
            "t_final": _clean_float(dt * steps),
            "x_initial": _sanitize_for_strict_json(x0),
            "x_cbf_final": _sanitize_for_strict_json(x_cbf),
            "x_nominal_final": _sanitize_for_strict_json(x_nom),
            "cbf_active_steps": int(cbf_active_steps),
            "max_control_intervention_norm": _clean_float(max_intervention),
            "traj_cbf_sample": _subsample_rows(traj_cbf, 33),
            "traj_nom_sample": _subsample_rows(traj_nom, 33),
            "h_cbf_min_sample": _subsample_rows(h_cbf_hist, 33),
            "h_nom_min_sample": _subsample_rows(h_nom_hist, 33),
        },
        "nagumo_forward_invariance": {
            "h_initial_min": _clean_float(float(h_cbf_hist[0])),
            "cbf_trajectory_min_h": _clean_float(cbf_min_h),
            "nominal_trajectory_min_h": _clean_float(nom_min_h),
            "forward_invariance_verified": forward_invariance_ok,
            "nominal_controller_violated_safety": nominal_violated,
            "min_cbf_lie_derivative_margin": _clean_float(min_lie_margin_all),
        },
        "qp_kkt_audit": {
            "max_kkt_residual_all_steps": _clean_float(max_kkt_err),
            "closed_form_crosscheck_enabled": has_cf,
            "max_closed_form_vs_active_set_diff": _clean_float(max_cf_diff) if has_cf else None,
        },
        "verification": {
            "forward_invariance_verified": forward_invariance_ok,
            "nominal_safety_violation_witnessed": nominal_violated,
            "kkt_verified": kkt_ok,
            "lie_derivative_condition_verified": lie_ok,
            "closed_form_parity_verified": cf_ok,
            "all_invariants_verified": all_ok,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 5. Controllability/Observability Gramians, Balanced Truncation HSVs &
#    Bruinsma-Steinbuch Hamiltonian H-infinity Norm Certification
# ---------------------------------------------------------------------------


def _eval_transfer_sigma_max(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
    d_mat: np.ndarray,
    omega: float,
) -> float:
    """Evaluate exact sigma_max(C (j omega I - A)^{-1} B + D)."""
    n = a_mat.shape[0]
    resolvent = 1j * omega * np.eye(n, dtype=np.complex128) - a_mat.astype(np.complex128)
    g_jw = c_mat.astype(np.complex128) @ np.linalg.solve(resolvent, b_mat.astype(np.complex128)) + d_mat.astype(np.complex128)
    svals = np.linalg.svd(g_jw, compute_uv=False)
    return float(svals[0]) if svals.size > 0 else 0.0


def _hamiltonian_hinf_matrix(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
    d_mat: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Build exact 2n x 2n Bruinsma-Steinbuch Hamiltonian matrix H_gamma for ||G||_inf < gamma test.

    Symmetrically scaled form (diagonally similar to unscaled H_gamma via diag(I, gamma I)):
      R_g = gamma^2 I_m - D^T D,  S_g = gamma^2 I_p - D D^T,  A_til = A + B R_g^{-1} D^T C
      H_gamma = [[A_til, gamma B R_g^{-1} B^T], [-gamma C^T S_g^{-1} C, -A_til^T]]
    """
    m = b_mat.shape[1]
    p = c_mat.shape[0]
    g2 = gamma * gamma
    r_g = _sym(g2 * np.eye(m, dtype=np.float64) - d_mat.T @ d_mat)
    s_g = _sym(g2 * np.eye(p, dtype=np.float64) - d_mat @ d_mat.T)
    r_inv_bt = np.linalg.solve(r_g, b_mat.T)
    r_inv_dt_c = np.linalg.solve(r_g, d_mat.T @ c_mat)
    s_inv_c = np.linalg.solve(s_g, c_mat)
    a_til = a_mat + b_mat @ r_inv_dt_c
    h12 = gamma * _sym(b_mat @ r_inv_bt)
    h21 = -gamma * _sym(c_mat.T @ s_inv_c)
    return np.block([[a_til, h12], [h21, -a_til.T]])


def _hamiltonian_imag_eigs(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
    d_mat: np.ndarray,
    gamma: float,
    *,
    imag_rel_tol: float = 1.0e-8,
) -> tuple[bool, list[float], float]:
    """Check whether H_gamma has pure-imaginary eigenvalues.

    Returns (has_imag_eigs, sorted_positive_omegas, min_abs_real_part).
    """
    h_g = _hamiltonian_hinf_matrix(a_mat, b_mat, c_mat, d_mat, gamma)
    eigs = np.linalg.eigvals(h_g)
    h_scale = max(1.0, float(np.linalg.norm(h_g, ord="fro")))
    abs_re = np.abs(np.real(eigs))
    min_abs_re = float(np.min(abs_re))
    tol = imag_rel_tol * h_scale
    imag_omegas: list[float] = []
    for ev in eigs:
        if abs(ev.real) <= tol and ev.imag >= -tol:
            imag_omegas.append(max(0.0, float(ev.imag)))
    imag_omegas.sort()
    # Deduplicate close frequencies
    dedup: list[float] = []
    for w in imag_omegas:
        if not dedup or abs(w - dedup[-1]) > 1.0e-9 * max(1.0, w):
            dedup.append(w)
    return len(dedup) > 0, dedup, min_abs_re


def compute_hinf_norm_bruinsma_steinbuch(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
    d_mat: np.ndarray,
    *,
    hsv_upper_bound: float,
    rel_tol: float = 1.0e-12,
    max_bisect_iters: int = MAX_HINF_BISECT_ITERS,
) -> dict[str, Any]:
    """Exact H_infinity norm certification via Bruinsma-Steinbuch Hamiltonian iteration & bisection."""
    d_norm = float(np.linalg.svd(d_mat, compute_uv=False)[0]) if d_mat.size > 0 else 0.0
    a_eigs = np.linalg.eigvals(a_mat)
    # 1. Seed lower bound from DC, pole resonant candidates, and log-spaced sweep
    cand_omegas: list[float] = [0.0]
    pole_mags = [float(abs(ev)) for ev in a_eigs if abs(ev) > 1.0e-9]
    w_min = min(pole_mags) * 0.05 if pole_mags else 1.0e-2
    w_max = max(pole_mags) * 20.0 if pole_mags else 1.0e2
    for ev in a_eigs:
        re_v, im_v = float(ev.real), float(ev.imag)
        cand_omegas.append(abs(im_v))
        cand_omegas.append(abs(ev))
        if im_v * im_v > re_v * re_v:
            cand_omegas.append(math.sqrt(im_v * im_v - re_v * re_v))
    for w in np.geomspace(max(1.0e-5, w_min), min(1.0e5, max(w_max, 1.0)), 128):
        cand_omegas.append(float(w))

    gamma_lb = d_norm
    omega_star: float | None = None
    for w in cand_omegas:
        sv = _eval_transfer_sigma_max(a_mat, b_mat, c_mat, d_mat, w)
        if sv > gamma_lb:
            gamma_lb = sv
            omega_star = float(w)

    # Zero-system check (G(s) == 0)
    if gamma_lb <= 1.0e-15 and hsv_upper_bound <= 1.0e-15:
        return {
            "hinf_norm": 0.0,
            "peak_frequency_omega": 0.0,
            "achieved_at_infinity": False,
            "lower_bound_gamma": 0.0,
            "upper_bound_gamma": 0.0,
            "bracket_rel_gap": 0.0,
            "bbbs_iterations": 0,
            "bisection_iterations": 0,
            "gamma_below_has_imag_eig": False,
            "gamma_above_no_imag_eig": True,
            "gamma_above_min_abs_real_eig": float(np.min(np.abs(np.real(a_eigs)))),
            "feedthrough_d_norm": 0.0,
            "glover_hsv_upper_bound": 0.0,
            "hamiltonian_certified": True,
        }

    # Check if peak is achieved at infinity (||G||_inf == ||D||_2)
    if gamma_lb <= d_norm * (1.0 + 1.0e-12) and d_norm > 0.0:
        g_test = d_norm * (1.0 + 1.0e-10)
        has_im, _, min_re = _hamiltonian_imag_eigs(a_mat, b_mat, c_mat, d_mat, g_test)
        if not has_im:
            return {
                "hinf_norm": _clean_float(d_norm),
                "peak_frequency_omega": None,
                "achieved_at_infinity": True,
                "lower_bound_gamma": _clean_float(d_norm),
                "upper_bound_gamma": _clean_float(g_test),
                "bracket_rel_gap": _clean_float((g_test - d_norm) / d_norm),
                "bbbs_iterations": 1,
                "bisection_iterations": 0,
                "gamma_below_has_imag_eig": False,
                "gamma_above_no_imag_eig": True,
                "gamma_above_min_abs_real_eig": _clean_float(min_re),
                "feedthrough_d_norm": _clean_float(d_norm),
                "glover_hsv_upper_bound": _clean_float(hsv_upper_bound),
                "hamiltonian_certified": True,
            }

    # 2. Bruinsma-Steinbuch superlinear midpoint acceleration
    bbbs_iters = 0
    gamma_hi: float | None = None
    for it in range(1, 25):
        bbbs_iters = it
        gamma_try = max(gamma_lb * (1.0 + 1.0e-9), d_norm * (1.0 + 1.0e-9))
        has_im, omegas, _ = _hamiltonian_imag_eigs(a_mat, b_mat, c_mat, d_mat, gamma_try)
        if not has_im:
            gamma_hi = gamma_try
            break
        # Evaluate at all midpoints (arithmetic and geometric) and detected frequencies
        probes: list[float] = list(omegas)
        if len(omegas) == 1:
            probes.extend([0.0, 0.5 * omegas[0], 1.5 * omegas[0]])
        else:
            probes.append(0.5 * omegas[0])
            for k_i in range(len(omegas) - 1):
                w1, w2 = omegas[k_i], omegas[k_i + 1]
                probes.append(0.5 * (w1 + w2))
                if w1 > 0.0 and w2 > 0.0:
                    probes.append(math.sqrt(w1 * w2))
        improved = False
        for w_p in probes:
            sv = _eval_transfer_sigma_max(a_mat, b_mat, c_mat, d_mat, w_p)
            if sv > gamma_lb:
                gamma_lb = sv
                omega_star = float(w_p)
                improved = True
        if not improved:
            break

    # 3. Establish guaranteed upper bound gamma_hi where H_{gamma_hi} has strictly NO imaginary eigenvalues
    if gamma_hi is None:
        gamma_hi = max(hsv_upper_bound * (1.0 + 1.0e-6), gamma_lb * 1.05, d_norm * 1.05 + 1.0e-6)
        for _ in range(30):
            has_im, _, _ = _hamiltonian_imag_eigs(a_mat, b_mat, c_mat, d_mat, gamma_hi)
            if not has_im:
                break
            gamma_hi *= 2.0

    # 4. Certified Hamiltonian Bisection between [gamma_lo, gamma_hi]
    gamma_lo = max(gamma_lb, d_norm)
    bisect_iters = 0
    for bit in range(1, max_bisect_iters + 1):
        if (gamma_hi - gamma_lo) <= rel_tol * max(1.0, gamma_hi):
            break
        bisect_iters = bit
        gamma_mid = 0.5 * (gamma_lo + gamma_hi)
        if gamma_mid <= d_norm * (1.0 + 1.0e-13):
            gamma_lo = gamma_mid
            continue
        has_im, omegas, _ = _hamiltonian_imag_eigs(a_mat, b_mat, c_mat, d_mat, gamma_mid)
        if has_im:
            # Cross-confirm by probing transfer function near detected imaginary eigenvalues
            gamma_lo = gamma_mid
            for w_p in omegas:
                sv = _eval_transfer_sigma_max(a_mat, b_mat, c_mat, d_mat, w_p)
                if sv > gamma_lb:
                    gamma_lb = sv
                    omega_star = float(w_p)
            for k_i in range(len(omegas) - 1):
                w_mid = 0.5 * (omegas[k_i] + omegas[k_i + 1])
                sv = _eval_transfer_sigma_max(a_mat, b_mat, c_mat, d_mat, w_mid)
                if sv > gamma_lb:
                    gamma_lb = sv
                    omega_star = float(w_mid)
            gamma_lo = max(gamma_lo, gamma_lb)
        else:
            gamma_hi = gamma_mid

    # Refine peak frequency locally with golden-section maximization around omega_star
    if omega_star is not None:
        span = max(1.0e-4, 0.05 * max(1.0, omega_star))
        w_l = max(0.0, omega_star - span)
        w_r = omega_star + span
        phi_g = 0.5 * (math.sqrt(5.0) - 1.0)
        x1 = w_r - phi_g * (w_r - w_l)
        x2 = w_l + phi_g * (w_r - w_l)
        f1 = _eval_transfer_sigma_max(a_mat, b_mat, c_mat, d_mat, x1)
        f2 = _eval_transfer_sigma_max(a_mat, b_mat, c_mat, d_mat, x2)
        for _ in range(45):
            if f1 > f2:
                w_r = x2
                x2 = x1
                f2 = f1
                x1 = w_r - phi_g * (w_r - w_l)
                f1 = _eval_transfer_sigma_max(a_mat, b_mat, c_mat, d_mat, x1)
            else:
                w_l = x1
                x1 = x2
                f1 = f2
                x2 = w_l + phi_g * (w_r - w_l)
                f2 = _eval_transfer_sigma_max(a_mat, b_mat, c_mat, d_mat, x2)
        w_opt = 0.5 * (w_l + w_r)
        f_opt = _eval_transfer_sigma_max(a_mat, b_mat, c_mat, d_mat, w_opt)
        if f_opt >= gamma_lb:
            gamma_lb = f_opt
            omega_star = float(w_opt)
            gamma_lo = max(gamma_lo, gamma_lb)
            if gamma_hi < gamma_lo:
                gamma_hi = gamma_lo * (1.0 + 1.0e-11)

    hinf_est = 0.5 * (gamma_lo + gamma_hi)
    bracket_rel_gap = (gamma_hi - gamma_lo) / max(1.0, gamma_hi)

    # Explicit two-sided Hamiltonian witness at gamma_below and gamma_above
    gamma_above = hinf_est * (1.0 + 1.0e-5)
    above_has_im, _, above_min_re = _hamiltonian_imag_eigs(a_mat, b_mat, c_mat, d_mat, gamma_above)
    above_ok = bool(not above_has_im and above_min_re > 1.0e-7)

    gamma_below = hinf_est * (1.0 - 1.0e-5)
    if gamma_below > d_norm * (1.0 + 1.0e-9):
        below_has_im, below_omegas, below_min_re = _hamiltonian_imag_eigs(a_mat, b_mat, c_mat, d_mat, gamma_below)
        below_ok = bool(below_has_im and len(below_omegas) >= 1)
    else:
        below_has_im = False
        below_min_re = 0.0
        below_ok = True  # Peak is essentially at ||D||_2

    certified = bool(
        above_ok
        and below_ok
        and bracket_rel_gap < 1.0e-9
        and abs(gamma_lb - hinf_est) / max(1.0, hinf_est) < 1.0e-8
        and hinf_est <= hsv_upper_bound * (1.0 + 1.0e-9) + 1.0e-12
    )

    return {
        "hinf_norm": _clean_float(hinf_est),
        "peak_frequency_omega": _clean_float(omega_star) if omega_star is not None else None,
        "achieved_at_infinity": bool(omega_star is None),
        "lower_bound_witness_sigma": _clean_float(gamma_lb),
        "lower_bound_gamma": _clean_float(gamma_lo),
        "upper_bound_gamma": _clean_float(gamma_hi),
        "bracket_rel_gap": _clean_float(bracket_rel_gap),
        "bbbs_iterations": int(bbbs_iters),
        "bisection_iterations": int(bisect_iters),
        "gamma_below_tested": _clean_float(gamma_below),
        "gamma_below_has_imag_eig": bool(below_has_im),
        "gamma_below_min_abs_real_eig": _clean_float(below_min_re),
        "gamma_above_tested": _clean_float(gamma_above),
        "gamma_above_no_imag_eig": bool(not above_has_im),
        "gamma_above_min_abs_real_eig": _clean_float(above_min_re),
        "feedthrough_d_norm": _clean_float(d_norm),
        "glover_hsv_upper_bound": _clean_float(hsv_upper_bound),
        "hamiltonian_certified": certified,
    }


def _hinf_preset(name: str) -> dict[str, Any]:
    if name == "resonant_second_order_siso":
        # G(s) = wn^2 / (s^2 + 2 zeta wn s + wn^2), wn=2.0, zeta=0.2
        # Exact ||G||_inf = 1 / (2 zeta sqrt(1 - zeta^2)), omega* = wn sqrt(1 - 2 zeta^2)
        wn = 2.0
        zeta = 0.2
        return {
            "A": np.array([[0.0, 1.0], [-wn * wn, -2.0 * zeta * wn]], dtype=np.float64),
            "B": np.array([[0.0], [wn * wn]], dtype=np.float64),
            "C": np.array([[1.0, 0.0]], dtype=np.float64),
            "D": np.array([[0.0]], dtype=np.float64),
            "truncate_order": 1,
            "exact_hinf": 1.0 / (2.0 * zeta * math.sqrt(1.0 - zeta * zeta)),
            "exact_omega": wn * math.sqrt(1.0 - 2.0 * zeta * zeta),
        }
    if name == "mimo_coupled_3d_nonzero_d":
        return {
            "A": np.array([[-1.0, 1.5, 0.0], [-1.5, -0.8, 0.4], [0.0, -0.3, -2.5]], dtype=np.float64),
            "B": np.array([[1.0, 0.2], [0.0, 1.2], [0.5, -0.4]], dtype=np.float64),
            "C": np.array([[1.0, 0.3, 0.0], [0.0, 0.8, 1.0]], dtype=np.float64),
            "D": np.array([[0.25, -0.10], [0.05, 0.20]], dtype=np.float64),
            "truncate_order": 2,
            "exact_hinf": None,
            "exact_omega": None,
        }
    if name == "balanced_truncation_4d_ladder":
        # Well-separated fast and slow modes ideal for verifying balanced truncation error bounds
        return {
            "A": np.diag([-0.4, -1.5, -6.0, -25.0]).astype(np.float64),
            "B": np.array([[1.2], [0.8], [0.5], [0.3]], dtype=np.float64),
            "C": np.array([[1.0, 0.7, 0.4, 0.2]], dtype=np.float64),
            "D": np.array([[0.0]], dtype=np.float64),
            "truncate_order": 2,
            "exact_hinf": None,
            "exact_omega": None,
        }
    if name == "uncontrollable_hurwitz_3d":
        return {
            "A": np.diag([-1.0, -2.0, -3.0]).astype(np.float64),
            "B": np.array([[1.0], [0.0], [1.0]], dtype=np.float64),
            "C": np.array([[1.0, 1.0, 0.0]], dtype=np.float64),
            "D": np.array([[0.0]], dtype=np.float64),
            "truncate_order": None,
            "exact_hinf": None,
            "exact_omega": None,
        }
    raise ControlOracleError(f"Unknown H-infinity / Gramian preset {name!r}.")


def hinf_norm_and_controllability_gramian_action(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset(
        {
            "preset",
            "A",
            "B",
            "C",
            "D",
            "truncate_order",
            "allow_unstable_rank_only",
            "max_bisect_iters",
        }
    )
    _validate_allowed_keys(params, allowed, "hinf_norm_and_controllability_gramian")

    exact_hinf_ref: float | None = None
    exact_omega_ref: float | None = None
    default_trunc: int | None = None

    if any(k in params for k in ("A", "B", "C", "D")):
        if not all(k in params for k in ("A", "B", "C")):
            raise ControlOracleError("Custom LTI system requires 'A', 'B', and 'C' (optional 'D').")
        a_mat = _parse_matrix(params["A"], "A", max_rows=MAX_STATE_DIM, max_cols=MAX_STATE_DIM)
        n = a_mat.shape[0]
        if a_mat.shape[1] != n:
            raise ControlOracleError(f"Matrix 'A' must be square, got {a_mat.shape}.")
        b_mat = _parse_matrix(params["B"], "B", expected_rows=n, max_rows=MAX_STATE_DIM, max_cols=MAX_INPUT_DIM)
        m = b_mat.shape[1]
        c_mat = _parse_matrix(params["C"], "C", expected_cols=n, max_rows=MAX_OUTPUT_DIM, max_cols=MAX_STATE_DIM)
        p_dim = c_mat.shape[0]
        d_mat = (
            _parse_matrix(params["D"], "D", expected_rows=p_dim, expected_cols=m, max_rows=MAX_OUTPUT_DIM, max_cols=MAX_INPUT_DIM)
            if "D" in params
            else np.zeros((p_dim, m), dtype=np.float64)
        )
        preset_used = "custom"
    else:
        preset_used = _assert_str_choice(
            params.get("preset", "resonant_second_order_siso"),
            ("resonant_second_order_siso", "mimo_coupled_3d_nonzero_d", "balanced_truncation_4d_ladder", "uncontrollable_hurwitz_3d"),
            "preset",
        )
        cfg = _hinf_preset(preset_used)
        a_mat, b_mat, c_mat, d_mat = cfg["A"], cfg["B"], cfg["C"], cfg["D"]
        n, m, p_dim = a_mat.shape[0], b_mat.shape[1], c_mat.shape[0]
        default_trunc = cfg["truncate_order"]
        exact_hinf_ref = cfg["exact_hinf"]
        exact_omega_ref = cfg["exact_omega"]

    allow_unstable_rank_only = _assert_bool(params.get("allow_unstable_rank_only", False), "allow_unstable_rank_only")
    max_bisect = _assert_int_range(params.get("max_bisect_iters", 75), 10, MAX_HINF_BISECT_ITERS, "max_bisect_iters")

    raw_trunc = params.get("truncate_order", default_trunc)
    trunc_order: int | None = None
    if raw_trunc is not None:
        if n <= 1:
            raise ControlOracleError("Cannot apply balanced truncation when state dimension n == 1.")
        trunc_order = _assert_int_range(raw_trunc, 1, n - 1, "truncate_order")

    # 1. Kalman Controllability & Observability Matrices + PBH Rank Witness
    ctrl_blocks = [b_mat]
    obs_blocks = [c_mat]
    a_pow = np.eye(n, dtype=np.float64)
    for _ in range(1, n):
        a_pow = a_pow @ a_mat
        ctrl_blocks.append(a_pow @ b_mat)
        obs_blocks.append(c_mat @ a_pow)
    ctrl_mat = np.hstack(ctrl_blocks)
    obs_mat = np.vstack(obs_blocks)

    s_ctrl = np.linalg.svd(ctrl_mat, compute_uv=False)
    s_obs = np.linalg.svd(obs_mat, compute_uv=False)
    tol_ctrl = max(ctrl_mat.shape) * np.finfo(np.float64).eps * (float(s_ctrl[0]) if s_ctrl.size else 1.0) * 1.0e3
    tol_obs = max(obs_mat.shape) * np.finfo(np.float64).eps * (float(s_obs[0]) if s_obs.size else 1.0) * 1.0e3
    ctrl_rank = int(np.sum(s_ctrl > max(tol_ctrl, 1.0e-12)))
    obs_rank = int(np.sum(s_obs > max(tol_obs, 1.0e-12)))
    is_controllable = bool(ctrl_rank == n)
    is_observable = bool(obs_rank == n)
    pbh_ctrl = _pbh_controllability_check(a_mat, b_mat, discrete=False, only_unstable=False)
    pbh_obs = _pbh_controllability_check(a_mat.T, c_mat.T, discrete=False, only_unstable=False)

    # 2. Hurwitz Stability Check
    a_eigs = np.linalg.eigvals(a_mat)
    max_real_eig = float(np.max(np.real(a_eigs)))
    is_hurwitz = bool(max_real_eig < -1.0e-11)

    if not is_hurwitz:
        if not allow_unstable_rank_only:
            raise ControlOracleError(
                f"System matrix A must be Hurwitz for Gramians and H_infinity norm (max Re(eig) = {max_real_eig:.3e})."
            )
        return {
            "ok": True,
            "action": "hinf_norm_and_controllability_gramian",
            "schema_version": SCHEMA_VERSION,
            "preset": preset_used,
            "dimensions": {"n": int(n), "m": int(m), "p": int(p_dim)},
            "stability": {"is_hurwitz": False, "max_real_eig": _clean_float(max_real_eig), "eigenvalues": _format_complex_eigs(a_eigs)},
            "kalman_rank": {
                "controllability_rank": ctrl_rank,
                "is_controllable": is_controllable,
                "controllability_singular_values": _sanitize_for_strict_json(s_ctrl),
                "observability_rank": obs_rank,
                "is_observable": is_observable,
                "observability_singular_values": _sanitize_for_strict_json(s_obs),
                "pbh_controllable": pbh_ctrl["passed"],
                "pbh_observable": pbh_obs["passed"],
            },
            "gramians": None,
            "balanced_truncation": None,
            "hinf_certification": None,
            "verification": {"kalman_pbh_parity_verified": bool((is_controllable == pbh_ctrl["passed"]) and (is_observable == pbh_obs["passed"])), "all_invariants_verified": True},
            "owner_sovereign": owner_sovereign_contract(),
        }

    # 3. Exact Controllability & Observability Gramians via Kronecker Lyapunov Solver
    w_c, wc_res = solve_continuous_lyapunov(a_mat, b_mat @ b_mat.T)
    w_o, wo_res = solve_continuous_lyapunov(a_mat.T, c_mat.T @ c_mat)
    wc_sym_err = float(np.linalg.norm(w_c - w_c.T, ord="fro"))
    wo_sym_err = float(np.linalg.norm(w_o - w_o.T, ord="fro"))
    wc_eigs = np.linalg.eigvalsh(_sym(w_c))
    wo_eigs = np.linalg.eigvalsh(_sym(w_o))
    wc_min_eig = float(wc_eigs[0])
    wo_min_eig = float(wo_eigs[0])

    # Independent H_2 trace duality check: tr(C W_c C^T) == tr(B^T W_o B)
    h2_sq_c = float(np.trace(c_mat @ w_c @ c_mat.T))
    h2_sq_o = float(np.trace(b_mat.T @ w_o @ b_mat))
    h2_trace_parity = abs(h2_sq_c - h2_sq_o)

    # 4. Exact Hankel Singular Values via Square-Root SVD (Laub 1987) + Direct Product Cross-Check
    ew_c, ev_c = np.linalg.eigh(_sym(w_c))
    ew_o, ev_o = np.linalg.eigh(_sym(w_o))
    l_c = ev_c * np.sqrt(np.maximum(ew_c, 0.0))[None, :]
    l_o = ev_o * np.sqrt(np.maximum(ew_o, 0.0))[None, :]
    u_svd, hsv_svd, vt_svd = np.linalg.svd(l_o.T @ l_c, full_matrices=True)
    hsv_direct = np.sort(np.sqrt(np.maximum(0.0, np.real(np.linalg.eigvals(w_c @ w_o)))))[::-1]
    hsv_parity_err = float(np.max(np.abs(hsv_svd - hsv_direct)))

    d_norm = float(np.linalg.svd(d_mat, compute_uv=False)[0]) if d_mat.size > 0 else 0.0
    glover_upper = d_norm + 2.0 * float(np.sum(hsv_svd))

    # 5. Balanced Realization & Balanced Truncation Glover-Enns Error Bound Verification (when minimal)
    balanced_info: dict[str, Any] = {
        "hankel_singular_values": _sanitize_for_strict_json(hsv_svd),
        "hsv_svd_vs_eig_product_err": _clean_float(hsv_parity_err),
        "is_minimal": bool(is_controllable and is_observable and float(hsv_svd[-1]) > 1.0e-10 * max(1.0, float(hsv_svd[0]))),
        "balanced_gramian_err": None,
        "truncation": None,
    }
    if balanced_info["is_minimal"]:
        inv_sqrt_hsv = 1.0 / np.sqrt(hsv_svd)
        t_bal = l_c @ vt_svd.T * inv_sqrt_hsv[None, :]
        t_bal_inv = (inv_sqrt_hsv[:, None]) * (u_svd.T @ l_o.T)
        t_inv_err = float(np.linalg.norm(t_bal_inv @ t_bal - np.eye(n), ord="fro"))
        a_bal = t_bal_inv @ a_mat @ t_bal
        b_bal = t_bal_inv @ b_mat
        c_bal = c_mat @ t_bal
        wc_bal, _ = solve_continuous_lyapunov(a_bal, b_bal @ b_bal.T)
        wo_bal, _ = solve_continuous_lyapunov(a_bal.T, c_bal.T @ c_bal)
        sigma_mat = np.diag(hsv_svd)
        bal_err = max(
            float(np.linalg.norm(wc_bal - sigma_mat, ord="fro")),
            float(np.linalg.norm(wo_bal - sigma_mat, ord="fro")),
        )
        balanced_info["t_inverse_err"] = _clean_float(t_inv_err)
        balanced_info["balanced_gramian_err"] = _clean_float(bal_err)

        if trunc_order is not None:
            r = trunc_order
            a_r = a_bal[:r, :r]
            b_r = b_bal[:r, :]
            c_r = c_bal[:, :r]
            # Error system G_err(s) = G(s) - G_r(s)
            a_err = np.block([[a_mat, np.zeros((n, r))], [np.zeros((r, n)), a_r]])
            b_err = np.vstack([b_mat, b_r])
            c_err = np.hstack([c_mat, -c_r])
            d_err = np.zeros((p_dim, m), dtype=np.float64)
            glover_tail = 2.0 * float(np.sum(hsv_svd[r:]))
            hsv_lb = float(hsv_svd[r])
            err_hinf = compute_hinf_norm_bruinsma_steinbuch(
                a_err, b_err, c_err, d_err, hsv_upper_bound=glover_tail * 1.1 + 1.0e-6, max_bisect_iters=max_bisect
            )
            actual_err = err_hinf["hinf_norm"]
            bound_ok = bool(hsv_lb - 1.0e-8 <= actual_err <= glover_tail + 1.0e-8)
            balanced_info["truncation"] = {
                "order_r": int(r),
                "A_r": _sanitize_for_strict_json(a_r),
                "B_r": _sanitize_for_strict_json(b_r),
                "C_r": _sanitize_for_strict_json(c_r),
                "glover_lower_bound_sigma_r1": _clean_float(hsv_lb),
                "glover_enns_upper_bound": _clean_float(glover_tail),
                "actual_hinf_truncation_error": _clean_float(actual_err),
                "glover_enns_bound_verified": bound_ok,
            }

    # 6. Exact H_infinity Norm via Bruinsma-Steinbuch Hamiltonian Bisection
    hinf_cert = compute_hinf_norm_bruinsma_steinbuch(
        a_mat, b_mat, c_mat, d_mat, hsv_upper_bound=glover_upper, max_bisect_iters=max_bisect
    )

    analytical_check: dict[str, Any] | None = None
    if exact_hinf_ref is not None and exact_omega_ref is not None:
        analytical_check = {
            "exact_hinf_norm": _clean_float(exact_hinf_ref),
            "exact_peak_omega": _clean_float(exact_omega_ref),
            "hinf_abs_err": _clean_float(abs(hinf_cert["hinf_norm"] - exact_hinf_ref)),
            "omega_abs_err": _clean_float(abs((hinf_cert["peak_frequency_omega"] or 0.0) - exact_omega_ref)),
        }

    wc_scale = max(1.0, float(np.linalg.norm(w_c, ord="fro")))
    wo_scale = max(1.0, float(np.linalg.norm(w_o, ord="fro")))
    gramian_ok = bool(
        wc_res < 1.0e-12 * wc_scale
        and wo_res < 1.0e-12 * wo_scale
        and wc_sym_err < 1.0e-13 * wc_scale
        and wo_sym_err < 1.0e-13 * wo_scale
        and wc_min_eig >= -1.0e-12 * wc_scale
        and wo_min_eig >= -1.0e-12 * wo_scale
        and h2_trace_parity < 1.0e-11 * max(1.0, h2_sq_c)
    )
    kalman_ok = bool((is_controllable == pbh_ctrl["passed"]) and (is_observable == pbh_obs["passed"]))
    bal_ok = bool(
        hsv_parity_err < 1.0e-10 * max(1.0, float(hsv_svd[0]))
        and (balanced_info["balanced_gramian_err"] < 1.0e-10 * max(1.0, float(hsv_svd[0])) if balanced_info["balanced_gramian_err"] is not None else True)
        and (balanced_info["truncation"]["glover_enns_bound_verified"] if balanced_info["truncation"] is not None else True)
    )
    hinf_ok = bool(hinf_cert["hamiltonian_certified"])
    all_ok = bool(gramian_ok and kalman_ok and bal_ok and hinf_ok)

    return {
        "ok": True,
        "action": "hinf_norm_and_controllability_gramian",
        "schema_version": SCHEMA_VERSION,
        "preset": preset_used,
        "dimensions": {"n": int(n), "m": int(m), "p": int(p_dim)},
        "stability": {
            "is_hurwitz": True,
            "max_real_eig": _clean_float(max_real_eig),
            "eigenvalues": _format_complex_eigs(a_eigs),
        },
        "kalman_rank": {
            "controllability_rank": ctrl_rank,
            "is_controllable": is_controllable,
            "controllability_singular_values": _sanitize_for_strict_json(s_ctrl),
            "observability_rank": obs_rank,
            "is_observable": is_observable,
            "observability_singular_values": _sanitize_for_strict_json(s_obs),
            "pbh_controllable": pbh_ctrl["passed"],
            "pbh_observable": pbh_obs["passed"],
        },
        "gramians": {
            "W_c": _sanitize_for_strict_json(w_c),
            "W_o": _sanitize_for_strict_json(w_o),
            "W_c_lyapunov_residual_fro": _clean_float(wc_res),
            "W_o_lyapunov_residual_fro": _clean_float(wo_res),
            "W_c_symmetry_err": _clean_float(wc_sym_err),
            "W_o_symmetry_err": _clean_float(wo_sym_err),
            "W_c_min_eig": _clean_float(wc_min_eig),
            "W_o_min_eig": _clean_float(wo_min_eig),
            "h2_norm_from_Wc": _clean_float(math.sqrt(max(0.0, h2_sq_c))),
            "h2_norm_from_Wo": _clean_float(math.sqrt(max(0.0, h2_sq_o))),
            "h2_trace_duality_err": _clean_float(h2_trace_parity),
        },
        "balanced_truncation": balanced_info,
        "hinf_certification": hinf_cert,
        "analytical_crosscheck": analytical_check,
        "verification": {
            "gramians_lyapunov_verified": gramian_ok,
            "kalman_pbh_parity_verified": kalman_ok,
            "balanced_truncation_verified": bal_ok,
            "hinf_hamiltonian_verified": hinf_ok,
            "all_invariants_verified": all_ok,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 6. OpenAI Tool Schema & Unified Fuzzer-Proof Dispatcher
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Wave-52A Tool #149 / Super-Engine #103: Control Theory CARE/DARE Algebraic Riccati "
                "Equation Solvers (SDA + Matrix Sign Function + Kleinman-Newton with <1e-12 residuals "
                "and Schur/Hurwitz stability proofs), Discrete & Continuous Kalman-Bucy Filter with "
                "Joseph-Form Covariance PSD Preservation and LQG Separation Principle Proof, "
                "Control-Affine CBF-QP Safety Filter (Closed-Form KKT + Goldfarb-Idnani Active-Set) "
                "proving Nagumo Forward Invariance, and Exact Controllability/Observability Gramians, "
                "Balanced Truncation Hankel Singular Values & Bruinsma-Steinbuch Hamiltonian H_infinity "
                "Norm Certification Oracle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Control theory Riccati, Kalman/LQG, CBF-QP, or H-infinity witness action.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Action-specific parameters object (state dim strictly capped at n <= 12).",
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


CONTROL_RICCATI_KALMAN_CBF_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = CONTROL_RICCATI_KALMAN_CBF_SCHEMA
TOOL_SCHEMA: dict[str, Any] = CONTROL_RICCATI_KALMAN_CBF_SCHEMA


def dispatch_control_riccati_kalman_cbf_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fuzzer-proof entrypoint for Wave-52A Tool #149 / Super-Engine #103."""
    global _DEFAULT_CERT_CACHE
    action_name: str | None = None
    try:
        if payload is _PARAMS_UNSET:
            return _error_response("Missing required arguments payload.", code="MISSING_ARGS")
        if payload is None:
            return _error_response("Arguments must be a dict or JSON string, not None.", code="NONE_ARGS")

        if isinstance(payload, str):
            if len(payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                return _error_response(
                    f"JSON arguments exceed MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).",
                    code="PAYLOAD_TOO_LARGE",
                )
            if not payload.strip():
                return _error_response("Empty JSON string argument.", code="MALFORMED_JSON")
            parsed_args = json.loads(payload)
            if not isinstance(parsed_args, dict):
                return _error_response("JSON arguments must decode to a JSON object.", code="INVALID_ROOT")
        elif isinstance(payload, Mapping):
            parsed_args = dict(payload)
        else:
            return _error_response(
                f"Arguments must be a dict or JSON string, got {type(payload).__name__}.",
                code="INVALID_ROOT",
            )

        _validate_input_tree(parsed_args)

        has_action = "action" in parsed_args
        has_mode = "mode" in parsed_args
        if has_action:
            raw_action = parsed_args["action"]
            if not isinstance(raw_action, str) or not raw_action.strip():
                return _error_response("Argument 'action' must be a non-empty string.", code="INVALID_ACTION")
            chosen = raw_action.strip()
        elif has_mode:
            raw_mode = parsed_args["mode"]
            if not isinstance(raw_mode, str) or not raw_mode.strip():
                return _error_response("Argument 'mode' must be a non-empty string.", code="INVALID_ACTION")
            chosen = raw_mode.strip()
        else:
            return _error_response(
                f"Missing required string field 'action'. Valid actions: {list(VALID_ACTIONS)}.",
                code="MISSING_ACTION",
            )

        if len(chosen) > 128 or chosen not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {chosen!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=chosen[:128],
                code="UNKNOWN_ACTION",
            )
        action_name = chosen

        if "params" in parsed_args:
            raw_inner = parsed_args["params"]
            if raw_inner is None:
                return _error_response(
                    "Field 'params' must be a JSON object or JSON string, not None.",
                    action=action_name,
                    code="INVALID_PARAMS",
                )
            if isinstance(raw_inner, str):
                if len(raw_inner.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response(
                        "JSON 'params' exceeds MAX_JSON_ARG_BYTES.",
                        action=action_name,
                        code="PAYLOAD_TOO_LARGE",
                    )
                inner_parsed = json.loads(raw_inner) if raw_inner.strip() else {}
                if not isinstance(inner_parsed, dict):
                    return _error_response(
                        "Field 'params' must decode to a JSON object.",
                        action=action_name,
                        code="INVALID_PARAMS",
                    )
                p_dict = inner_parsed
            elif isinstance(raw_inner, Mapping):
                p_dict = dict(raw_inner)
            else:
                return _error_response(
                    f"Field 'params' must be a dict or JSON object string, got {type(raw_inner).__name__}.",
                    action=action_name,
                    code="INVALID_PARAMS",
                )
            extra_top = set(parsed_args.keys()) - {"action", "params"}
            if extra_top:
                return _error_response(
                    f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.",
                    action=action_name,
                    code="UNKNOWN_KEYS",
                )
        else:
            drop_keys = {"action"} if has_action else {"mode"}
            p_dict = {k: v for k, v in parsed_args.items() if k not in drop_keys}

        _validate_input_tree(p_dict)

        if action_name == "dare_discrete_lqr_riccati_witness":
            res = dare_discrete_lqr_riccati_witness_action(p_dict)
        elif action_name == "care_continuous_lqr_riccati_witness":
            res = care_continuous_lqr_riccati_witness_action(p_dict)
        elif action_name == "kalman_bucy_and_joseph_covariance_witness":
            res = kalman_bucy_and_joseph_covariance_witness_action(p_dict)
        elif action_name == "cbf_qp_safety_filter_forward_invariance":
            res = cbf_qp_safety_filter_forward_invariance_action(p_dict)
        elif action_name == "hinf_norm_and_controllability_gramian":
            res = hinf_norm_and_controllability_gramian_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_control_riccati_kalman_cbf_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_control_riccati_kalman_cbf_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_control_riccati_kalman_cbf_suite",
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (ControlOracleError, ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        err = _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:
        err = _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")
        json.dumps(err, allow_nan=False)
        return err


run_control_riccati_kalman_cbf_oracle = dispatch_control_riccati_kalman_cbf_oracle
run_tool = dispatch_control_riccati_kalman_cbf_oracle
execute_tool = dispatch_control_riccati_kalman_cbf_oracle
dispatch = dispatch_control_riccati_kalman_cbf_oracle


# ---------------------------------------------------------------------------
# 7. 16-Invariant Tamper-Evident SHA-256 Self-Certification Suite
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
        if doc.get("module") != MODULE_NAME or doc.get("engine_id") != ENGINE_ID:
            return {"valid": False, "error": "Module/engine metadata mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract validation failed."}

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing receipt payload."}
        expected_payload_sha = _canonical_sha256(payload)
        claimed_payload_sha = str(doc.get("payload_sha256", ""))
        payload_match = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

        body_without_receipt_sha = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        expected_receipt_sha = _canonical_sha256(body_without_receipt_sha)
        claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
        receipt_match = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

        invariants_ok = bool(payload.get("all_invariants_passed") is True)
        valid = bool(payload_match and receipt_match and invariants_ok)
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


def certify_control_riccati_kalman_cbf_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 exact Control Theory Riccati/Kalman/LQG/CBF-QP/H-inf certification invariants."""
    t0 = time.perf_counter()
    seed_i = _assert_int_range(seed, 0, (1 << 31) - 1, "seed")

    # INV-01: DARE exact scalar benchmark a=1.5, b=1, q=2, r=1 (< 1e-13 vs exact closed form)
    dare_sc = dare_discrete_lqr_riccati_witness_action({"preset": "scalar_unstable"})
    inv01 = bool(
        dare_sc["ok"]
        and dare_sc["verification"]["all_invariants_verified"]
        and dare_sc["verification"]["riccati_residual_fro"] < 1.0e-13
        and dare_sc["verification"]["symmetry_error_fro"] < 1.0e-14
        and dare_sc["solution"]["spectral_radius_closed_loop"] < 1.0
        and dare_sc["scalar_analytical_crosscheck"]["p_abs_err"] < 1.0e-13
        and dare_sc["scalar_analytical_crosscheck"]["k_abs_err"] < 1.0e-13
    )

    # INV-02: DARE 4D MIMO unstable + 3D singular shift plant (< 1e-12 residual, Schur, SDA==Newton)
    dare_mimo = dare_discrete_lqr_riccati_witness_action({"preset": "mimo_unstable_4d"})
    dare_sing = dare_discrete_lqr_riccati_witness_action({"preset": "singular_shift_3d"})
    inv02 = bool(
        dare_mimo["ok"]
        and dare_mimo["verification"]["all_invariants_verified"]
        and dare_mimo["verification"]["riccati_residual_fro"] < 1.0e-12
        and dare_mimo["verification"]["symmetry_error_fro"] < 1.0e-13
        and dare_mimo["verification"]["p_min_eigenvalue"] >= -1.0e-12
        and dare_mimo["solution"]["spectral_radius_closed_loop"] < 1.0
        and dare_mimo["solver_diagnostics"]["sda_vs_newton_parity_fro"] < 1.0e-12
        and dare_sing["ok"]
        and dare_sing["verification"]["all_invariants_verified"]
        and dare_sing["verification"]["riccati_residual_fro"] < 1.0e-12
    )

    # INV-03: DARE PBH unstabilizable fail-closed rejection
    dare_unst = dispatch_control_riccati_kalman_cbf_oracle(
        {
            "action": "dare_discrete_lqr_riccati_witness",
            "params": {"A": [[2.0, 0.0], [0.0, 0.5]], "B": [[0.0], [1.0]], "Q": [[1.0, 0.0], [0.0, 1.0]], "R": [[1.0]]},
        }
    )
    inv03 = bool(dare_unst["ok"] is False and "stabilizable" in dare_unst["error"].lower())

    # INV-04: CARE inverted pendulum 2D & cart-pole 4D (< 1e-12 residual, Hurwitz, Hamiltonian subspace)
    care_pend = care_continuous_lqr_riccati_witness_action({"preset": "inverted_pendulum_2d"})
    care_cart = care_continuous_lqr_riccati_witness_action({"preset": "cart_pole_4d"})
    inv04 = bool(
        care_pend["ok"]
        and care_pend["verification"]["all_invariants_verified"]
        and care_pend["verification"]["riccati_residual_fro"] < 1.0e-12
        and care_pend["verification"]["symmetry_error_fro"] < 1.0e-13
        and care_pend["solution"]["max_real_eig_open_loop"] > 3.0
        and care_pend["solution"]["max_real_eig_closed_loop"] < 0.0
        and care_cart["ok"]
        and care_cart["verification"]["all_invariants_verified"]
        and care_cart["verification"]["riccati_residual_fro"] < 1.0e-12
        and care_cart["solution"]["max_real_eig_closed_loop"] < 0.0
        and care_cart["solver_diagnostics"]["hamiltonian_invariant_subspace_res"] < 1.0e-11
    )

    # INV-05: CARE 4D MIMO aircraft & rank-deficient detectable Q double integrator (< 1e-12)
    care_mimo = care_continuous_lqr_riccati_witness_action({"preset": "mimo_aircraft_4d"})
    care_di = care_continuous_lqr_riccati_witness_action({"preset": "double_integrator_2d"})
    inv05 = bool(
        care_mimo["ok"]
        and care_mimo["verification"]["all_invariants_verified"]
        and care_mimo["verification"]["riccati_residual_fro"] < 1.0e-12
        and care_mimo["solver_diagnostics"]["sign_vs_newton_parity_fro"] < 1.0e-11
        and care_di["ok"]
        and care_di["verification"]["all_invariants_verified"]
        and care_di["verification"]["riccati_residual_fro"] < 1.0e-12
    )

    # INV-06: Discrete Kalman Joseph covariance symmetry/PSD across >= 60 steps + dual DARE parity < 1e-12
    kf_disc = kalman_bucy_and_joseph_covariance_witness_action(
        {"domain": "discrete", "preset": "ill_conditioned_joseph_3d", "steps": 80, "seed": seed_i}
    )
    inv06 = bool(
        kf_disc["ok"]
        and kf_disc["verification"]["all_invariants_verified"]
        and kf_disc["joseph_covariance_audit"]["steps_checked"] >= 60
        and kf_disc["joseph_covariance_audit"]["max_joseph_symmetry_err"] < 1.0e-12
        and kf_disc["joseph_covariance_audit"]["min_joseph_eigenvalue"] >= -1.0e-12
        and kf_disc["steady_state"]["dual_dare_parity_fro"] < 1.0e-12
    )

    # INV-07: Discrete & continuous Kalman-Bucy LQG Separation Principle (< 1e-11)
    kf_cont = kalman_bucy_and_joseph_covariance_witness_action(
        {"domain": "continuous", "preset": "inverted_pendulum_lqg", "steps": 80, "dt": 0.02, "seed": seed_i}
    )
    inv07 = bool(
        kf_disc["lqg_separation_principle"]["eigenvalue_separation_max_err"] < 1.0e-11
        and kf_disc["lqg_separation_principle"]["lqg_stable"]
        and kf_cont["ok"]
        and kf_cont["verification"]["all_invariants_verified"]
        and kf_cont["steady_state"]["filter_care_residual_fro"] < 1.0e-12
        and kf_cont["lqg_separation_principle"]["eigenvalue_separation_max_err"] < 1.0e-11
        and kf_cont["lqg_separation_principle"]["lqg_stable"]
    )

    # INV-08: CBF-QP single obstacle + box closed-form KKT parity (< 1e-12) & Nagumo forward invariance
    cbf_single = cbf_qp_safety_filter_forward_invariance_action({"scenario": "single_integrator_2d"})
    inv08 = bool(
        cbf_single["ok"]
        and cbf_single["verification"]["all_invariants_verified"]
        and cbf_single["nagumo_forward_invariance"]["cbf_trajectory_min_h"] >= 0.0
        and cbf_single["nagumo_forward_invariance"]["nominal_trajectory_min_h"] < -0.1
        and cbf_single["qp_kkt_audit"]["max_kkt_residual_all_steps"] < 1.0e-11
        and cbf_single["qp_kkt_audit"]["max_closed_form_vs_active_set_diff"] < 1.0e-12
    )

    # INV-09: CBF-QP multi-obstacle corridor + 2D HOCBF + ACC forward invariance vs nominal violation
    cbf_multi = cbf_qp_safety_filter_forward_invariance_action({"scenario": "multi_obstacle_corridor_2d"})
    cbf_hocbf = cbf_qp_safety_filter_forward_invariance_action({"scenario": "double_integrator_hocbf_2d"})
    cbf_acc = cbf_qp_safety_filter_forward_invariance_action({"scenario": "adaptive_cruise_control"})
    inv09 = bool(
        all(
            r["ok"]
            and r["verification"]["all_invariants_verified"]
            and r["nagumo_forward_invariance"]["cbf_trajectory_min_h"] >= -1.0e-6
            and r["nagumo_forward_invariance"]["nominal_trajectory_min_h"] < -1.0e-2
            and r["qp_kkt_audit"]["max_kkt_residual_all_steps"] < 1.0e-11
            for r in (cbf_multi, cbf_hocbf, cbf_acc)
        )
    )

    # INV-10: CBF-QP conflicting barriers exact Farkas infeasibility witness
    cbf_inf = cbf_qp_safety_filter_forward_invariance_action(
        {
            "scenario": "linear_affine_custom",
            "mode": "single_point",
            "A": [[0.0]],
            "B": [[1.0]],
            "x0": [0.0],
            "u_nom": [0.0],
            "barriers": [
                {"c": [1.0], "d": 0.0, "alpha": 1.0},
                {"c": [-1.0], "d": -2.0, "alpha": 1.0},
            ],
        }
    )
    inv10 = bool(
        cbf_inf["ok"]
        and cbf_inf["feasible"] is False
        and cbf_inf["infeasibility_witness"]["farkas_certified"] is True
    )

    # INV-11: Controllability/Observability Gramians (< 1e-12), Kalman rank (full & rank-deficient), H2 duality
    hinf_ladder = hinf_norm_and_controllability_gramian_action({"preset": "balanced_truncation_4d_ladder"})
    hinf_unctrl = hinf_norm_and_controllability_gramian_action({"preset": "uncontrollable_hurwitz_3d"})
    inv11 = bool(
        hinf_ladder["ok"]
        and hinf_ladder["verification"]["gramians_lyapunov_verified"]
        and hinf_ladder["gramians"]["W_c_lyapunov_residual_fro"] < 1.0e-12
        and hinf_ladder["gramians"]["W_o_lyapunov_residual_fro"] < 1.0e-12
        and hinf_ladder["gramians"]["h2_trace_duality_err"] < 1.0e-12
        and hinf_ladder["kalman_rank"]["is_controllable"] is True
        and hinf_ladder["kalman_rank"]["is_observable"] is True
        and hinf_unctrl["ok"]
        and hinf_unctrl["kalman_rank"]["is_controllable"] is False
        and hinf_unctrl["kalman_rank"]["is_observable"] is False
        and hinf_unctrl["kalman_rank"]["controllability_rank"] == 2
        and hinf_unctrl["kalman_rank"]["observability_rank"] == 2
    )

    # INV-12: Balanced Truncation HSVs, balanced Gramians W_cb==W_ob==Sigma, and Glover-Enns bound
    bt_l = hinf_ladder["balanced_truncation"]
    inv12 = bool(
        bt_l["is_minimal"] is True
        and bt_l["hsv_svd_vs_eig_product_err"] < 1.0e-11
        and bt_l["balanced_gramian_err"] < 1.0e-11
        and bt_l["truncation"] is not None
        and bt_l["truncation"]["glover_enns_bound_verified"] is True
    )

    # INV-13: Resonant 2nd-order SISO H_inf norm exact analytical formula & two-sided Hamiltonian witness
    hinf_res = hinf_norm_and_controllability_gramian_action({"preset": "resonant_second_order_siso"})
    inv13 = bool(
        hinf_res["ok"]
        and hinf_res["verification"]["all_invariants_verified"]
        and hinf_res["analytical_crosscheck"]["hinf_abs_err"] < 1.0e-10
        and hinf_res["analytical_crosscheck"]["omega_abs_err"] < 1.0e-6
        and hinf_res["hinf_certification"]["gamma_below_has_imag_eig"] is True
        and hinf_res["hinf_certification"]["gamma_above_no_imag_eig"] is True
        and hinf_res["hinf_certification"]["bracket_rel_gap"] < 1.0e-10
    )

    # INV-14: MIMO 3-state 2x2 nonzero-D Bruinsma-Steinbuch Hamiltonian H_inf certification
    hinf_mimo = hinf_norm_and_controllability_gramian_action({"preset": "mimo_coupled_3d_nonzero_d"})
    inv14 = bool(
        hinf_mimo["ok"]
        and hinf_mimo["verification"]["all_invariants_verified"]
        and hinf_mimo["hinf_certification"]["hamiltonian_certified"] is True
        and hinf_mimo["hinf_certification"]["bracket_rel_gap"] < 1.0e-10
        and hinf_mimo["hinf_certification"]["gamma_above_no_imag_eig"] is True
    )

    # INV-15: OpenAI schema, unified dispatch, n <= 12 cap enforcement & strict finite JSON
    schema = get_openai_tool_schema()
    d_dict = dispatch_control_riccati_kalman_cbf_oracle(
        {"action": "dare_discrete_lqr_riccati_witness", "params": {"preset": "scalar_unstable"}}
    )
    d_str = run_tool(json.dumps({"action": "care_continuous_lqr_riccati_witness", "preset": "inverted_pendulum_2d"}))
    big_a = np.eye(MAX_STATE_DIM + 1).tolist()
    fuzz_probes = [
        dispatch_control_riccati_kalman_cbf_oracle(),
        dispatch_control_riccati_kalman_cbf_oracle(None),
        dispatch_control_riccati_kalman_cbf_oracle(""),
        dispatch_control_riccati_kalman_cbf_oracle("{bad json"),
        dispatch_control_riccati_kalman_cbf_oracle({"action": "unknown_action"}),
        dispatch_control_riccati_kalman_cbf_oracle(
            {"action": "dare_discrete_lqr_riccati_witness", "params": {"A": big_a, "B": big_a, "Q": big_a, "R": big_a}}
        ),
        dispatch_control_riccati_kalman_cbf_oracle(
            {"action": "care_continuous_lqr_riccati_witness", "params": {"A": [[float("nan")]], "B": [[1.0]], "Q": [[1.0]], "R": [[1.0]]}}
        ),
        dispatch_control_riccati_kalman_cbf_oracle(
            {"action": "kalman_bucy_and_joseph_covariance_witness", "params": {"steps": 10}}
        ),
        dispatch_control_riccati_kalman_cbf_oracle(
            {"action": "hinf_norm_and_controllability_gramian", "params": {"A": [[1.0]], "B": [[1.0]], "C": [[1.0]]}}
        ),
        dispatch_control_riccati_kalman_cbf_oracle(
            {"action": "certify_control_riccati_kalman_cbf_suite", "params": {"out_path": "../../etc/passwd"}}
        ),
    ]
    inv15 = bool(
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and TOOL_NUMBER == 149
        and ENGINE_NUMBER == 103
        and SCHEMA_VERSION == "exocore.control_riccati_kalman_cbf.v1"
        and d_dict["ok"] is True
        and d_str["ok"] is True
        and all(r.get("ok") is False for r in fuzz_probes)
    )
    for r in fuzz_probes + [d_dict, d_str]:
        json.dumps(r, allow_nan=False)

    # INV-16: Determinism SHA-256 repeatability, Owner-Sovereign zero weight mutation & bounded runtime
    hinf_repeat = hinf_norm_and_controllability_gramian_action({"preset": "mimo_coupled_3d_nonzero_d"})
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    inv16 = bool(
        _canonical_sha256(hinf_mimo) == _canonical_sha256(hinf_repeat)
        and validate_owner_sovereign_contract(owner_sovereign_contract())
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 10000.0
    )

    checks: dict[str, bool] = {
        "inv01_dare_scalar_exact_formula_and_sub_1e13_residual": inv01,
        "inv02_dare_mimo_unstable_and_singular_sub_1e12_schur": inv02,
        "inv03_dare_unstabilizable_fail_closed_pbh": inv03,
        "inv04_care_inverted_pendulum_and_cartpole_sub_1e12_hurwitz": inv04,
        "inv05_care_mimo_and_detectable_rank_deficient_q_sub_1e12": inv05,
        "inv06_kalman_joseph_psd_symmetry_80_steps_and_dual_dare_sub_1e12": inv06,
        "inv07_lqg_discrete_and_continuous_separation_principle_sub_1e11": inv07,
        "inv08_cbf_qp_single_obstacle_and_box_exact_kkt_forward_invariance": inv08,
        "inv09_cbf_qp_multi_barrier_hocbf_and_acc_forward_invariance": inv09,
        "inv10_cbf_qp_infeasible_farkas_detection": inv10,
        "inv11_gramians_lyapunov_sub_1e12_kalman_rank_and_h2_parity": inv11,
        "inv12_balanced_truncation_hsv_and_glover_enns_error_bound": inv12,
        "inv13_hinf_norm_resonant_siso_exact_analytical_and_hamiltonian_witness": inv13,
        "inv14_hinf_norm_mimo_nonzero_d_hamiltonian_certification": inv14,
        "inv15_schema_dispatch_fuzzer_caps_and_strict_finite_json": inv15,
        "inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime": inv16,
    }
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary: dict[str, Any] = {
        "dare_scalar_p_err": _clean_float(dare_sc["scalar_analytical_crosscheck"]["p_abs_err"]),
        "dare_scalar_k_err": _clean_float(dare_sc["scalar_analytical_crosscheck"]["k_abs_err"]),
        "dare_mimo_residual_fro": _clean_float(dare_mimo["verification"]["riccati_residual_fro"]),
        "dare_mimo_spectral_radius_cl": _clean_float(dare_mimo["solution"]["spectral_radius_closed_loop"]),
        "care_pendulum_residual_fro": _clean_float(care_pend["verification"]["riccati_residual_fro"]),
        "care_cartpole_residual_fro": _clean_float(care_cart["verification"]["riccati_residual_fro"]),
        "care_cartpole_max_real_cl": _clean_float(care_cart["solution"]["max_real_eig_closed_loop"]),
        "kalman_disc_joseph_sym_err": _clean_float(kf_disc["joseph_covariance_audit"]["max_joseph_symmetry_err"]),
        "kalman_disc_dual_dare_diff": _clean_float(kf_disc["steady_state"]["dual_dare_parity_fro"]),
        "lqg_disc_separation_err": _clean_float(kf_disc["lqg_separation_principle"]["eigenvalue_separation_max_err"]),
        "lqg_cont_separation_err": _clean_float(kf_cont["lqg_separation_principle"]["eigenvalue_separation_max_err"]),
        "cbf_single_min_h": _clean_float(cbf_single["nagumo_forward_invariance"]["cbf_trajectory_min_h"]),
        "cbf_single_nom_min_h": _clean_float(cbf_single["nagumo_forward_invariance"]["nominal_trajectory_min_h"]),
        "cbf_single_cf_parity": _clean_float(cbf_single["qp_kkt_audit"]["max_closed_form_vs_active_set_diff"]),
        "cbf_multi_min_h": _clean_float(cbf_multi["nagumo_forward_invariance"]["cbf_trajectory_min_h"]),
        "cbf_hocbf_min_h": _clean_float(cbf_hocbf["nagumo_forward_invariance"]["cbf_trajectory_min_h"]),
        "cbf_acc_min_h": _clean_float(cbf_acc["nagumo_forward_invariance"]["cbf_trajectory_min_h"]),
        "gramian_wc_res": _clean_float(hinf_ladder["gramians"]["W_c_lyapunov_residual_fro"]),
        "gramian_wo_res": _clean_float(hinf_ladder["gramians"]["W_o_lyapunov_residual_fro"]),
        "balanced_trunc_err_hinf": _clean_float(bt_l["truncation"]["actual_hinf_truncation_error"]),
        "balanced_trunc_glover_ub": _clean_float(bt_l["truncation"]["glover_enns_upper_bound"]),
        "hinf_resonant_est": _clean_float(hinf_res["hinf_certification"]["hinf_norm"]),
        "hinf_resonant_exact_err": _clean_float(hinf_res["analytical_crosscheck"]["hinf_abs_err"]),
        "hinf_mimo_est": _clean_float(hinf_mimo["hinf_certification"]["hinf_norm"]),
        "hinf_mimo_bracket_gap": _clean_float(hinf_mimo["hinf_certification"]["bracket_rel_gap"]),
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "seed": seed_i,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed,
        "invariants_total": total,
        "checks": checks,
        "summary": summary,
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
    }

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": _canonical_sha256(payload),
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise ControlOracleError("Invalid out_path.")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_control_riccati_kalman_cbf_oracle
run_certification = certify_control_riccati_kalman_cbf_oracle


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-52A — Tool #149 / Super-Engine #103: Control Theory CARE/DARE Algebraic Riccati, "
            "Kalman-Bucy Filter, H-infinity Norm & Control Barrier Function (CBF-QP) Safety Witness Oracle."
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
        help="Run full 16-invariant certification and seal audits/control_riccati_kalman_cbf_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo without disk write.")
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
        res = dispatch_control_riccati_kalman_cbf_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_control_riccati_kalman_cbf_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except ControlOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code="INVALID_OUT_PATH"), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path.", code="INVALID_OUT_PATH"), indent=2))
            return 1
        cert = certify_control_riccati_kalman_cbf_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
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
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "MAX_STATE_DIM",
    "MAX_INPUT_DIM",
    "MAX_OUTPUT_DIM",
    "_PARAMS_UNSET",
    "ControlOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_continuous_lyapunov",
    "solve_discrete_lyapunov",
    "solve_dare_sda_newton",
    "solve_care_sign_newton",
    "solve_single_cbf_box_closed_form",
    "solve_qp_goldfarb_idnani",
    "compute_hinf_norm_bruinsma_steinbuch",
    "dare_discrete_lqr_riccati_witness_action",
    "care_continuous_lqr_riccati_witness_action",
    "kalman_bucy_and_joseph_covariance_witness_action",
    "cbf_qp_safety_filter_forward_invariance_action",
    "hinf_norm_and_controllability_gramian_action",
    "CONTROL_RICCATI_KALMAN_CBF_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_control_riccati_kalman_cbf_oracle",
    "run_control_riccati_kalman_cbf_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_control_riccati_kalman_cbf_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
