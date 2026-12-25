#!/usr/bin/env python3
"""Tool #48: Deterministic Optimal Control (LQR/MPC), Kalman/EKF Estimation & Lyapunov/CBF Safety Oracle.

100% deterministic, zero-fabrication control-engineering & state-estimation verification engine
built on Python stdlib + NumPy + SciPy (ZERO eval/exec/compile/__import__, ZERO shell=True,
strict resource/dimension caps, guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)`
on EVERY return path).

Domains / Modes:
  1. `lqr_riccati_and_stability`:
     - Exact Continuous (`CARE`) and Discrete (`DARE`) Algebraic Riccati Equation solver
       (`scipy.linalg.solve_continuous_are` / `solve_discrete_are`) with machine-precision
       Riccati residual norm `||E||_F < 1e-9` verification, symmetric PSD verification of `P`,
       optimal feedback gain `K`, closed-loop eigenvalues & spectral abscissa / radius,
       PBH stabilizability & detectability verification, exact Kalman controllability &
       observability matrix rank (SVD), plus exact finite-horizon & closed-loop/open-loop
       controllability and observability Gramians.

  2. `kalman_and_ekf_filter`:
     - `linear_kalman`: Exact multi-step discrete Kalman filter (`predict` / `update`) using the
       Joseph stabilized covariance update `P = (I - K H) P (I - K H)^T + K R K^T` guaranteeing
       symmetry and PSD preservation even under extreme conditioning, exact steady-state dual-DARE
       Kalman gain `K_inf` & covariance convergence error, and Normalized Innovation Squared (NIS)
       chi-squared consistency check (`scipy.stats.chi2`).
     - `ekf_step`: Nonlinear linearized Extended Kalman Filter (`unicycle_range_bearing`, `pendulum`,
       `range_only_cv`, and `custom_linearized`) with exact analytical Jacobians cross-checked
       against central finite differences, wrapped bearing innovations, Joseph covariance update,
       and NIS consistency check (single-step or multi-step trajectory).

  3. `constrained_mpc_qp`:
     - Real finite-horizon receding-horizon Model Predictive Control condensing `(A, B, Q, R, Q_f)`
       over horizon `N` into a strictly convex QP `min 0.5 U^T H U + g^T U` subject to box input
       bounds `u_min <= u_k <= u_max`, solved via Cholesky unconstrained shortcut + `scipy.optimize`
       `L-BFGS-B` + exact active-set free-subspace Cholesky polish with machine-precision KKT
       optimality residual verification and closed-loop receding-horizon trajectory simulation.

  4. `lyapunov_and_cbf_safety`:
     - `lyapunov`: Exact Continuous (`A^T P + P A = -Q`) and Discrete (`A^T P A - P = -Q`)
       Lyapunov equation solver proving asymptotic stability via Cholesky positive-definiteness
       of `P` and certifying exact generalized-eigenvalue exponential decay / contraction rates.
     - `cbf_qp`: Control Barrier Function quadratic-program safety filter
       `min 0.5 (u - u_nom)^T W (u - u_nom)` subject to `L_f h + L_g h * u + alpha * h(x) >= 0`
       (supporting exact closed-form single-CBF KKT, multi-CBF, control-affine `(f, g, grad_h)`,
       box actuator bounds `u_min <= u <= u_max`, HiGHS feasibility margin verification, and
       optional soft-relaxation slack).

  5. `bode_nyquist_and_routh`:
     - Exact transfer-function `G(s) = N(s) / D(s)` Routh-Hurwitz stability array for both open-loop
       `D(s)` and unity-feedback closed-loop `D(s) + N(s)` (handling Case 1 zero-in-first-column and
       Case 2 auxiliary-polynomial row-of-zeros, with exact RHP / jw-axis / LHP pole counts verified
       against polynomial roots), exact polynomial-root Gain Margin (dB), Phase Margin (deg),
       gain/phase crossover frequencies, exact H_inf peak magnitude (via derivative polynomial roots
       + continuous polish), Nyquist distance to -1 / sensitivity peak `M_s`, and Bode frequency sweep.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Any, Sequence

import numpy as np
from scipy import linalg as sp_linalg
from scipy import optimize as sp_optimize
from scipy import stats as sp_stats


# ---------------------------------------------------------------------------
# Constants & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

MAX_STATE_DIM = 32
MAX_INPUT_DIM = 16
MAX_OUTPUT_DIM = 16
MAX_HORIZON = 60
MAX_SIM_STEPS = 500
MAX_MEASUREMENTS = 500
MAX_BARRIERS = 32
MAX_POLY_DEGREE = 32
MAX_BODE_POINTS = 2001
MAX_STRING_LEN = 256
MAX_JSON_ARG_BYTES = 131_072
MAX_ERROR_CHARS = 480
MAX_SERIALIZE_ARRAY = 16_384


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_OPTIMAL_CONTROL_AND_MPC_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "optimal_control_and_mpc_oracle",
        "description": (
            "100% deterministic, zero-fabrication Optimal Control (LQR/MPC), Kalman/EKF Estimation, "
            "Lyapunov/CBF Safety & Frequency-Domain Control Oracle (NumPy/SciPy, zero eval/exec, "
            "guaranteed strict-finite JSON). Modes: "
            "`lqr_riccati_and_stability` (exact CARE/DARE Riccati solver with residual ||E||_F < 1e-9, "
            "optimal gain K, closed-loop eigenvalues & spectral abscissa/radius, PBH stabilizability/"
            "detectability, Kalman controllability/observability rank & Gramians), "
            "`kalman_and_ekf_filter` (multi-step discrete Kalman filter with Joseph-stabilized PSD "
            "covariance update, steady-state dual-DARE Kalman gain convergence, NIS chi-squared "
            "consistency check, and nonlinear linearized EKF step/trajectory), "
            "`constrained_mpc_qp` (finite-horizon receding-horizon MPC condensed strictly convex QP "
            "min 0.5 U^T H U + g^T U s.t. u_min <= u_k <= u_max with exact KKT residual verification "
            "and closed-loop simulation), "
            "`lyapunov_and_cbf_safety` (continuous/discrete Lyapunov equation solver proving "
            "asymptotic stability via Cholesky PD of P + certified decay rate, and Control Barrier "
            "Function QP safety filter min ||u - u_nom||^2 s.t. L_f h + L_g h * u + alpha * h >= 0), "
            "`bode_nyquist_and_routh` (exact Routh-Hurwitz stability array & RHP pole count, Bode "
            "frequency sweep, exact Gain/Phase Margin & crossover frequencies, Nyquist sensitivity "
            "peak M_s, and exact H_inf peak magnitude)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "lqr_riccati_and_stability",
                        "kalman_and_ekf_filter",
                        "constrained_mpc_qp",
                        "lyapunov_and_cbf_safety",
                        "bode_nyquist_and_routh",
                    ],
                    "description": "Control engineering / estimation / safety verification mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. See each mode for matrices/vectors: "
                        "`lqr_riccati_and_stability` (`domain`: 'continuous'|'discrete', A, B, Q, R, "
                        "optional C, S, x0); `kalman_and_ekf_filter` (`op`: 'linear_kalman'|'ekf_step', "
                        "F/A, H/C, Q, R, x0, P0, measurements or nonlinear model params); "
                        "`constrained_mpc_qp` (A, B, Q, R, optional Q_f, x0, horizon, u_min, u_max, "
                        "sim_steps); `lyapunov_and_cbf_safety` (`op`: 'lyapunov'|'cbf_qp'|'both', "
                        "A, Q, domain, u_nom, h, Lf_h, Lg_h, alpha, optional barriers/u_min/u_max); "
                        "`bode_nyquist_and_routh` (num, den, optional poly, w_min, w_max, num_points)."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

OPTIMAL_CONTROL_AND_MPC_ORACLE_TOOL_SCHEMA = OPENAI_OPTIMAL_CONTROL_AND_MPC_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Serialization & Input Validation Helpers
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[:MAX_ERROR_CHARS] + "..."
    return clean


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert NumPy/Python values into strictly finite JSON-native primitives."""
    if _depth > 24:
        raise ValueError("Output nesting depth exceeded safety bound")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value detected: {val!r}")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, np.ndarray):
        if obj.size > MAX_SERIALIZE_ARRAY:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strictly finite JSON serializability (`json.dumps(..., allow_nan=False)`)."""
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
        if isinstance(v, (str, bool, int, float)) and not (isinstance(v, float) and not math.isfinite(v)):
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


def _as_float(
    val: Any,
    name: str,
    *,
    default: float | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"Parameter '{name}' must be finite, got {out!r}")
    if min_val is not None:
        if strict_min and not (out > min_val):
            raise ValueError(f"Parameter '{name}' must be > {min_val}, got {out}")
        if not strict_min and not (out >= min_val):
            raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {out}")
    if max_val is not None:
        if strict_max and not (out < max_val):
            raise ValueError(f"Parameter '{name}' must be < {max_val}, got {out}")
        if not strict_max and not (out <= max_val):
            raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {out}")
    return out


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
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    out = int(val)
    if min_val is not None and out < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {out}")
    if max_val is not None and out > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {out}")
    return out


def _as_vector(
    val: Any,
    name: str,
    *,
    expected_len: int | None = None,
    max_len: int = MAX_STATE_DIM,
    allow_empty: bool = False,
) -> np.ndarray:
    if val is None:
        raise ValueError(f"Missing required vector parameter '{name}'")
    if isinstance(val, np.ndarray):
        if val.ndim != 1:
            raise ValueError(f"Vector '{name}' must be 1D, got shape {val.shape}")
        seq = val.tolist()
    elif isinstance(val, (list, tuple)):
        seq = list(val)
    else:
        raise ValueError(f"Vector '{name}' must be a list of numbers, got {type(val).__name__}")
    if len(seq) == 0 and not allow_empty:
        raise ValueError(f"Vector '{name}' must be non-empty")
    if len(seq) > max_len:
        raise ValueError(f"Vector '{name}' length {len(seq)} exceeds safety cap {max_len}")
    if expected_len is not None and len(seq) != expected_len:
        raise ValueError(f"Vector '{name}' expected length {expected_len}, got {len(seq)}")
    out = np.empty((len(seq),), dtype=float)
    for idx, elem in enumerate(seq):
        if isinstance(elem, bool) or not isinstance(elem, (int, float, np.integer, np.floating)):
            raise ValueError(f"Vector '{name}[{idx}]' must be numeric, got {type(elem).__name__}")
        fval = float(elem)
        if not math.isfinite(fval):
            raise ValueError(f"Vector '{name}[{idx}]' must be finite, got {fval!r}")
        out[idx] = fval
    return out


def _as_matrix(
    val: Any,
    name: str,
    *,
    expected_shape: tuple[int | None, int | None] | None = None,
    max_rows: int = MAX_STATE_DIM,
    max_cols: int = MAX_STATE_DIM,
) -> np.ndarray:
    if val is None:
        raise ValueError(f"Missing required matrix parameter '{name}'")
    if isinstance(val, np.ndarray):
        if val.ndim != 2:
            raise ValueError(f"Matrix '{name}' must be 2D, got shape {val.shape}")
        rows_raw = val.tolist()
    elif isinstance(val, (list, tuple)):
        rows_raw = list(val)
    else:
        raise ValueError(f"Matrix '{name}' must be a 2D list of numbers, got {type(val).__name__}")
    if len(rows_raw) == 0:
        raise ValueError(f"Matrix '{name}' must have at least 1 row")
    if len(rows_raw) > max_rows:
        raise ValueError(f"Matrix '{name}' row count {len(rows_raw)} exceeds safety cap {max_rows}")
    n_cols: int | None = None
    parsed_rows: list[list[float]] = []
    for r_idx, row in enumerate(rows_raw):
        if isinstance(row, np.ndarray):
            if row.ndim != 1:
                raise ValueError(f"Matrix '{name}' row {r_idx} must be 1D")
            row_list = row.tolist()
        elif isinstance(row, (list, tuple)):
            row_list = list(row)
        else:
            raise ValueError(f"Matrix '{name}' row {r_idx} must be a list, got {type(row).__name__}")
        if len(row_list) == 0:
            raise ValueError(f"Matrix '{name}' row {r_idx} is empty")
        if len(row_list) > max_cols:
            raise ValueError(f"Matrix '{name}' column count {len(row_list)} exceeds safety cap {max_cols}")
        if n_cols is None:
            n_cols = len(row_list)
        elif len(row_list) != n_cols:
            raise ValueError(f"Matrix '{name}' is ragged: row {r_idx} has {len(row_list)} cols, expected {n_cols}")
        clean_row: list[float] = []
        for c_idx, elem in enumerate(row_list):
            if isinstance(elem, bool) or not isinstance(elem, (int, float, np.integer, np.floating)):
                raise ValueError(
                    f"Matrix '{name}[{r_idx}][{c_idx}]' must be numeric, got {type(elem).__name__}"
                )
            fval = float(elem)
            if not math.isfinite(fval):
                raise ValueError(f"Matrix '{name}[{r_idx}][{c_idx}]' must be finite, got {fval!r}")
            clean_row.append(fval)
        parsed_rows.append(clean_row)
    mat = np.asarray(parsed_rows, dtype=float)
    if expected_shape is not None:
        exp_r, exp_c = expected_shape
        if exp_r is not None and mat.shape[0] != exp_r:
            raise ValueError(f"Matrix '{name}' expected {exp_r} rows, got {mat.shape[0]}")
        if exp_c is not None and mat.shape[1] != exp_c:
            raise ValueError(f"Matrix '{name}' expected {exp_c} cols, got {mat.shape[1]}")
    return mat


def _validate_symmetric(
    mat: np.ndarray,
    name: str,
    *,
    require_pd: bool = False,
    require_psd: bool = False,
    sym_tol: float = 1e-8,
) -> tuple[np.ndarray, float, float]:
    """Validate square symmetry and optional PD/PSD; returns (sym_mat, min_eig, max_eig)."""
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Matrix '{name}' must be square, got shape {mat.shape}")
    scale = max(1.0, float(np.max(np.abs(mat))))
    asym = float(np.max(np.abs(mat - mat.T)))
    if asym > sym_tol * scale:
        raise ValueError(f"Matrix '{name}' is not symmetric (max|M - M^T| = {asym:.3e})")
    sym = 0.5 * (mat + mat.T)
    eigs = sp_linalg.eigvalsh(sym)
    min_eig = float(eigs[0])
    max_eig = float(eigs[-1])
    if require_pd:
        if min_eig <= 1e-12 * max(1.0, abs(max_eig)):
            raise ValueError(
                f"Matrix '{name}' must be strictly positive definite (min eigenvalue = {min_eig:.3e})"
            )
        try:
            sp_linalg.cholesky(sym, lower=True)
        except sp_linalg.LinAlgError as exc:
            raise ValueError(f"Matrix '{name}' failed Cholesky PD check: {exc}") from exc
    elif require_psd:
        if min_eig < -1e-9 * max(1.0, abs(max_eig)):
            raise ValueError(
                f"Matrix '{name}' must be positive semidefinite (min eigenvalue = {min_eig:.3e})"
            )
    return sym, min_eig, max_eig


def _format_eigs(eigs: np.ndarray, *, sort_by: str = "real") -> list[dict[str, float]]:
    items = [
        {"real": float(np.real(ev)), "imag": float(np.imag(ev)), "abs": float(np.abs(ev))}
        for ev in eigs
    ]
    if sort_by == "abs":
        items.sort(key=lambda d: (-d["abs"], -d["real"], -abs(d["imag"]), -d["imag"]))
    else:
        items.sort(key=lambda d: (-d["real"], -abs(d["imag"]), -d["imag"]))
    return items


def _matrix_svd_rank(mat: np.ndarray) -> tuple[int, list[float]]:
    svals = sp_linalg.svdvals(mat)
    if svals.size == 0 or svals[0] == 0.0:
        return 0, [float(v) for v in svals]
    tol = max(mat.shape) * np.finfo(float).eps * float(svals[0]) * 100.0
    rank = int(np.sum(svals > tol))
    return rank, [float(v) for v in svals]


def _pbh_stabilizable(A: np.ndarray, B: np.ndarray, domain: str) -> tuple[bool, list[dict[str, float]]]:
    """Popov-Belevitch-Hautus test: rank([lambda*I - A, B]) == n for every unstable/marginal eigenvalue."""
    n = A.shape[0]
    eigs = sp_linalg.eigvals(A)
    uncontrollable_unstable: list[dict[str, float]] = []
    scale = max(1.0, float(sp_linalg.norm(A, "fro")), float(sp_linalg.norm(B, "fro")))
    for ev in eigs:
        is_bad = (np.real(ev) >= -1e-9) if domain == "continuous" else (np.abs(ev) >= 1.0 - 1e-9)
        if not is_bad:
            continue
        pbh_mat = np.hstack([ev * np.eye(n, dtype=complex) - A.astype(complex), B.astype(complex)])
        svals = sp_linalg.svdvals(pbh_mat)
        tol = max(pbh_mat.shape) * 1e-11 * scale
        if int(np.sum(svals > tol)) < n:
            uncontrollable_unstable.append({"real": float(np.real(ev)), "imag": float(np.imag(ev))})
    return (len(uncontrollable_unstable) == 0), uncontrollable_unstable


def _pbh_detectable(A: np.ndarray, C: np.ndarray, domain: str) -> tuple[bool, list[dict[str, float]]]:
    """Popov-Belevitch-Hautus detectability test via duality with (A^T, C^T)."""
    return _pbh_stabilizable(A.T, C.T, domain)


def _psd_sqrt_factor(Q: np.ndarray) -> np.ndarray:
    """Compute symmetric PSD factor C_Q such that C_Q^T C_Q == Q."""
    evals, evecs = sp_linalg.eigh(0.5 * (Q + Q.T))
    evals_clamped = np.maximum(evals, 0.0)
    return (np.sqrt(evals_clamped)[:, None] * evecs.T)


def _as_bound_vector(
    val: Any,
    name: str,
    dim: int,
    *,
    default_scalar: float | None = None,
) -> np.ndarray | None:
    """Parse scalar or length-`dim` vector bound; returns None if val is None and default_scalar is None."""
    if val is None:
        if default_scalar is None:
            return None
        return np.full((dim,), default_scalar, dtype=float)
    if isinstance(val, bool):
        raise ValueError(f"Bound '{name}' cannot be boolean")
    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Bound '{name}' must be finite")
        return np.full((dim,), fval, dtype=float)
    return _as_vector(val, name, expected_len=dim, max_len=max(dim, MAX_INPUT_DIM))


# ===========================================================================
# MODE 1: `lqr_riccati_and_stability`
# ===========================================================================
def solve_lqr_riccati_and_stability(params: dict[str, Any]) -> dict[str, Any]:
    """Exact CARE/DARE solver with Riccati residual, closed-loop spectrum, Kalman rank & Gramians."""
    raw_dom = params.get("domain", params.get("time_domain", params.get("op", "continuous")))
    dom_str = _as_str(raw_dom, "domain").lower()
    if dom_str in ("continuous", "care", "ct", "continuous_time"):
        domain = "continuous"
    elif dom_str in ("discrete", "dare", "dt", "discrete_time"):
        domain = "discrete"
    else:
        return _fail(f"Unknown LQR domain '{dom_str}'; expected 'continuous' (care) or 'discrete' (dare)")

    A = _as_matrix(params.get("A"), "A", max_rows=MAX_STATE_DIM, max_cols=MAX_STATE_DIM)
    if A.shape[0] != A.shape[1]:
        return _fail(f"Matrix 'A' must be square, got shape {A.shape}")
    n = A.shape[0]

    B = _as_matrix(params.get("B"), "B", expected_shape=(n, None), max_rows=n, max_cols=MAX_INPUT_DIM)
    m = B.shape[1]

    Q_raw = _as_matrix(params.get("Q"), "Q", expected_shape=(n, n), max_rows=n, max_cols=n)
    Q, q_min_eig, _ = _validate_symmetric(Q_raw, "Q", require_psd=True)

    R_raw = _as_matrix(params.get("R"), "R", expected_shape=(m, m), max_rows=m, max_cols=m)
    R, r_min_eig, _ = _validate_symmetric(R_raw, "R", require_pd=True)

    S: np.ndarray | None = None
    if params.get("S") is not None or params.get("N") is not None:
        raw_s = params.get("S") if params.get("S") is not None else params.get("N")
        S = _as_matrix(raw_s, "S", expected_shape=(n, m), max_rows=n, max_cols=m)
        schur = 0.5 * ((Q - S @ sp_linalg.solve(R, S.T, assume_a="pos")) + (Q - S @ sp_linalg.solve(R, S.T, assume_a="pos")).T)
        schur_min = float(sp_linalg.eigvalsh(schur)[0])
        if schur_min < -1e-9 * max(1.0, float(np.max(np.abs(Q)))):
            return _fail(
                f"Joint cost matrix [[Q, S], [S^T, R]] is not PSD (Schur complement min eig = {schur_min:.3e})"
            )

    if params.get("C") is not None:
        C = _as_matrix(params.get("C"), "C", expected_shape=(None, n), max_rows=MAX_OUTPUT_DIM, max_cols=n)
        obs_source = "user_C"
    else:
        C = _psd_sqrt_factor(Q)
        obs_source = "Q_sqrt"

    residual_tol = _as_float(params.get("residual_tol"), "residual_tol", default=1e-9, min_val=1e-15, max_val=1e-3)

    x0: np.ndarray | None = None
    if params.get("x0") is not None:
        x0 = _as_vector(params.get("x0"), "x0", expected_len=n, max_len=n)

    # 1. Controllability & observability matrices and PBH tests
    ctrl_blocks = []
    Ap = np.eye(n, dtype=float)
    for _ in range(n):
        ctrl_blocks.append(Ap @ B)
        Ap = Ap @ A
    ctrl_mat = np.hstack(ctrl_blocks)
    ctrl_rank, ctrl_svals = _matrix_svd_rank(ctrl_mat)
    is_controllable = (ctrl_rank == n)
    is_stabilizable, unstab_modes = _pbh_stabilizable(A, B, domain)

    obs_blocks = []
    Ap = np.eye(n, dtype=float)
    for _ in range(n):
        obs_blocks.append(C @ Ap)
        Ap = Ap @ A
    obs_mat = np.vstack(obs_blocks)
    obs_rank, obs_svals = _matrix_svd_rank(obs_mat)
    is_observable = (obs_rank == n)
    is_detectable_C, _ = _pbh_detectable(A, C, domain)

    # Cost detectability (A_eff, Q_eff^{1/2}) required for unique stabilizing Riccati solution
    if S is not None:
        R_inv_ST = sp_linalg.solve(R, S.T, assume_a="pos")
        A_cost = A - B @ R_inv_ST
        Q_cost = 0.5 * ((Q - S @ R_inv_ST) + (Q - S @ R_inv_ST).T)
    else:
        A_cost = A
        Q_cost = Q
    C_cost = _psd_sqrt_factor(Q_cost)
    is_detectable_cost, undet_modes = _pbh_detectable(A_cost, C_cost, domain)

    if not is_stabilizable:
        return _fail(
            f"System (A, B) is NOT stabilizable in {domain} time "
            f"(controllability rank {ctrl_rank}/{n}, uncontrollable unstable modes: {len(unstab_modes)})"
        )
    if not is_detectable_cost:
        return _fail(
            f"Pair (A, Q^(1/2)) is NOT detectable in {domain} time "
            f"(undetectable unstable modes: {len(undet_modes)}); no unique stabilizing Riccati solution"
        )

    # 2. Exact CARE / DARE solve via SciPy
    try:
        if domain == "continuous":
            P_raw = sp_linalg.solve_continuous_are(A, B, Q, R, s=S)
        else:
            P_raw = sp_linalg.solve_discrete_are(A, B, Q, R, s=S)
    except Exception as exc:
        return _fail(f"Riccati solver failed ({domain}): {type(exc).__name__}: {exc}")

    if not np.all(np.isfinite(P_raw)):
        return _fail("Riccati solver returned non-finite solution matrix P")

    p_asym = float(np.max(np.abs(P_raw - P_raw.T)))
    P = 0.5 * (P_raw + P_raw.T)
    p_eigs = sp_linalg.eigvalsh(P)
    p_min_eig = float(p_eigs[0])
    p_max_eig = float(p_eigs[-1])
    p_is_psd = bool(p_min_eig >= -1e-9 * max(1.0, abs(p_max_eig)))

    S_eff = np.zeros((n, m), dtype=float) if S is None else S
    if domain == "continuous":
        rhs_k = B.T @ P + S_eff.T
        K = sp_linalg.solve(R, rhs_k, assume_a="pos")
        riccati_err = A.T @ P + P @ A - rhs_k.T @ K + Q
        denom_scale = max(
            1.0,
            float(sp_linalg.norm(Q, "fro"))
            + float(sp_linalg.norm(A.T @ P, "fro"))
            + float(sp_linalg.norm(P @ A, "fro")),
        )
    else:
        R_eff = 0.5 * ((R + B.T @ P @ B) + (R + B.T @ P @ B).T)
        rhs_k = B.T @ P @ A + S_eff.T
        K = sp_linalg.solve(R_eff, rhs_k, assume_a="pos")
        riccati_err = A.T @ P @ A - P - rhs_k.T @ K + Q
        denom_scale = max(
            1.0,
            float(sp_linalg.norm(Q, "fro"))
            + float(sp_linalg.norm(P, "fro"))
            + float(sp_linalg.norm(A.T @ P @ A, "fro")),
        )

    riccati_res_frob = float(sp_linalg.norm(riccati_err, "fro"))
    riccati_res_rel = float(riccati_res_frob / denom_scale)

    # 3. Open-loop and closed-loop spectra
    A_cl = A - B @ K
    ol_eigs = sp_linalg.eigvals(A)
    cl_eigs = sp_linalg.eigvals(A_cl)
    ol_abscissa = float(np.max(np.real(ol_eigs)))
    ol_radius = float(np.max(np.abs(ol_eigs)))
    cl_abscissa = float(np.max(np.real(cl_eigs)))
    cl_radius = float(np.max(np.abs(cl_eigs)))

    if domain == "continuous":
        open_loop_stable = bool(ol_abscissa < -1e-10)
        closed_loop_stable = bool(cl_abscissa < -1e-10)
        sort_mode = "real"
    else:
        open_loop_stable = bool(ol_radius < 1.0 - 1e-10)
        closed_loop_stable = bool(cl_radius < 1.0 - 1e-10)
        sort_mode = "abs"

    # 4. Exact Gramians (finite-horizon always valid; infinite-horizon on open-loop if stable + closed-loop always)
    gramian_T: float | None = None
    if domain == "continuous":
        a_norm = float(sp_linalg.norm(A, "fro"))
        gramian_T = min(1.0, 2.0 / max(1.0, a_norm))
        # Van Loan block exponential for exact finite-horizon controllability & observability Gramians
        M_c = np.block([[-A, B @ B.T], [np.zeros((n, n)), A.T]]) * gramian_T
        E_c = sp_linalg.expm(M_c)
        W_c_fin = E_c[n:, n:].T @ E_c[:n, n:]
        W_c_fin = 0.5 * (W_c_fin + W_c_fin.T)

        M_o = np.block([[-A.T, C.T @ C], [np.zeros((n, n)), A]]) * gramian_T
        E_o = sp_linalg.expm(M_o)
        W_o_fin = E_o[n:, n:].T @ E_o[:n, n:]
        W_o_fin = 0.5 * (W_o_fin + W_o_fin.T)
    else:
        W_c_fin = 0.5 * (ctrl_mat @ ctrl_mat.T + (ctrl_mat @ ctrl_mat.T).T)
        W_o_fin = 0.5 * (obs_mat.T @ obs_mat + (obs_mat.T @ obs_mat).T)

    wc_fin_eigs = sp_linalg.eigvalsh(W_c_fin)
    wo_fin_eigs = sp_linalg.eigvalsh(W_o_fin)
    wc_fin_pd = bool(float(wc_fin_eigs[0]) > 1e-12 * max(1.0, float(wc_fin_eigs[-1])))
    wo_fin_pd = bool(float(wo_fin_eigs[0]) > 1e-12 * max(1.0, float(wo_fin_eigs[-1])))

    W_c_ol: list[list[float]] | None = None
    W_o_ol: list[list[float]] | None = None
    if open_loop_stable:
        try:
            if domain == "continuous":
                wc_tmp = sp_linalg.solve_continuous_lyapunov(A, -(B @ B.T))
                wo_tmp = sp_linalg.solve_continuous_lyapunov(A.T, -(C.T @ C))
            else:
                wc_tmp = sp_linalg.solve_discrete_lyapunov(A, B @ B.T)
                wo_tmp = sp_linalg.solve_discrete_lyapunov(A.T, C.T @ C)
            W_c_ol = (0.5 * (wc_tmp + wc_tmp.T)).tolist()
            W_o_ol = (0.5 * (wo_tmp + wo_tmp.T)).tolist()
        except Exception:
            W_c_ol = None
            W_o_ol = None

    W_c_cl: list[list[float]] | None = None
    W_o_cl: list[list[float]] | None = None
    if closed_loop_stable:
        try:
            if domain == "continuous":
                wc_cl_tmp = sp_linalg.solve_continuous_lyapunov(A_cl, -(B @ B.T))
                wo_cl_tmp = sp_linalg.solve_continuous_lyapunov(A_cl.T, -(C.T @ C))
            else:
                wc_cl_tmp = sp_linalg.solve_discrete_lyapunov(A_cl, B @ B.T)
                wo_cl_tmp = sp_linalg.solve_discrete_lyapunov(A_cl.T, C.T @ C)
            W_c_cl = (0.5 * (wc_cl_tmp + wc_cl_tmp.T)).tolist()
            W_o_cl = (0.5 * (wo_cl_tmp + wo_cl_tmp.T)).tolist()
        except Exception:
            W_c_cl = None
            W_o_cl = None

    riccati_verified = bool(riccati_res_frob < residual_tol and p_is_psd and closed_loop_stable)

    result: dict[str, Any] = {
        "ok": True,
        "mode": "lqr_riccati_and_stability",
        "domain": domain,
        "equation": "CARE" if domain == "continuous" else "DARE",
        "state_dim": n,
        "input_dim": m,
        "P": P.tolist(),
        "K": K.tolist(),
        "A_cl": A_cl.tolist(),
        "P_min_eigenvalue": p_min_eig,
        "P_max_eigenvalue": p_max_eig,
        "P_asymmetry_error": p_asym,
        "P_is_psd": p_is_psd,
        "Q_min_eigenvalue": q_min_eig,
        "R_min_eigenvalue": r_min_eig,
        "riccati_residual_frobenius": riccati_res_frob,
        "riccati_residual_relative": riccati_res_rel,
        "residual_tol": residual_tol,
        "riccati_verified": riccati_verified,
        "open_loop_eigenvalues": _format_eigs(ol_eigs, sort_by=sort_mode),
        "closed_loop_eigenvalues": _format_eigs(cl_eigs, sort_by=sort_mode),
        "open_loop_spectral_abscissa": ol_abscissa,
        "open_loop_spectral_radius": ol_radius,
        "closed_loop_spectral_abscissa": cl_abscissa,
        "closed_loop_spectral_radius": cl_radius,
        "open_loop_stable": open_loop_stable,
        "closed_loop_stable": closed_loop_stable,
        "controllability": {
            "rank": ctrl_rank,
            "full_rank_dim": n,
            "is_controllable": is_controllable,
            "is_stabilizable": is_stabilizable,
            "singular_values": ctrl_svals,
            "finite_horizon_gramian": W_c_fin.tolist(),
            "finite_horizon_gramian_min_eig": float(wc_fin_eigs[0]),
            "finite_horizon_gramian_is_pd": wc_fin_pd,
            "gramian_horizon_T": gramian_T,
            "open_loop_infinite_gramian": W_c_ol,
            "closed_loop_infinite_gramian": W_c_cl,
        },
        "observability": {
            "output_source": obs_source,
            "rank": obs_rank,
            "full_rank_dim": n,
            "is_observable": is_observable,
            "is_detectable": is_detectable_C,
            "cost_pair_detectable": is_detectable_cost,
            "singular_values": obs_svals,
            "finite_horizon_gramian": W_o_fin.tolist(),
            "finite_horizon_gramian_min_eig": float(wo_fin_eigs[0]),
            "finite_horizon_gramian_is_pd": wo_fin_pd,
            "gramian_horizon_T": gramian_T,
            "open_loop_infinite_gramian": W_o_ol,
            "closed_loop_infinite_gramian": W_o_cl,
        },
        "verified": riccati_verified,
    }
    if x0 is not None:
        j_star = float(x0 @ (P @ x0))
        u0 = -(K @ x0)
        result["x0"] = x0.tolist()
        result["optimal_cost_x0"] = j_star
        result["optimal_u0"] = u0.tolist()
    return result


# ===========================================================================
# MODE 2: `kalman_and_ekf_filter`
# ===========================================================================
def _psd_square_root(M: np.ndarray) -> np.ndarray:
    """Return n x n matrix factor S such that S @ S.T == M for symmetric PSD M."""
    sym = 0.5 * (M + M.T)
    ev, V = sp_linalg.eigh(sym)
    return V * np.sqrt(np.maximum(ev, 0.0))[None, :]


def _qr_compress_sqrt(M: np.ndarray) -> np.ndarray:
    """Compress n x k factor M via QR so returned n x n lower-triangular S satisfies S @ S.T == M @ M.T."""
    n = M.shape[0]
    _, R_u = sp_linalg.qr(M.T, mode="economic")
    S = R_u.T
    if S.shape[1] < n:
        pad = np.zeros((n, n - S.shape[1]), dtype=float)
        S = np.hstack([S, pad])
    return S


def _joseph_sqrt_update(
    x_pred: np.ndarray,
    S_pred: np.ndarray,
    z: np.ndarray,
    h_pred: np.ndarray,
    H: np.ndarray,
    L_R: np.ndarray,
    *,
    angle_indices: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Exact QR-factored square-root Joseph Kalman/EKF update guaranteeing symmetry & PSD."""
    n = x_pred.shape[0]
    nu = z - h_pred
    for idx in angle_indices:
        if 0 <= idx < nu.shape[0]:
            nu[idx] = ((nu[idx] + math.pi) % (2.0 * math.pi)) - math.pi

    HS = H @ S_pred
    # Square-root innovation covariance S_inn = S_inn_sqrt @ S_inn_sqrt.T == H P_pred H^T + R
    S_inn_sqrt = _qr_compress_sqrt(np.hstack([HS, L_R]))
    S_inn = S_inn_sqrt @ S_inn_sqrt.T
    S_inn = 0.5 * (S_inn + S_inn.T)

    # K = P_pred H^T S_inn^{-1} solved without squaring condition number via lower-triangular S_inn_sqrt
    Z1 = sp_linalg.solve_triangular(S_inn_sqrt, HS, lower=True)
    Z2 = sp_linalg.solve_triangular(S_inn_sqrt.T, Z1, lower=False)
    K = S_pred @ Z2.T

    x_post = x_pred + K @ nu
    I_KH = np.eye(n, dtype=float) - K @ H
    # Exact Joseph form in QR square-root factor: S_post S_post^T == (I-KH) P_pred (I-KH)^T + K R K^T
    S_post = _qr_compress_sqrt(np.hstack([I_KH @ S_pred, K @ L_R]))
    P_raw = S_post @ S_post.T
    asym = float(np.max(np.abs(P_raw - P_raw.T)))
    P_post = 0.5 * (P_raw + P_raw.T)
    min_eig = float(sp_linalg.eigvalsh(P_post)[0])

    # Exact NIS = nu^T S_inn^{-1} nu = ||S_inn_sqrt^{-1} nu||_2^2 >= 0
    whitened_nu = sp_linalg.solve_triangular(S_inn_sqrt, nu, lower=True)
    nis = float(whitened_nu @ whitened_nu)
    return x_post, S_post, P_post, K, nu, S_inn, nis, asym, min_eig


def _nis_chi2_summary(nis_values: list[float], meas_dim: int, alpha: float) -> dict[str, Any]:
    count = len(nis_values)
    if count == 0:
        return {
            "count": 0,
            "meas_dim": meas_dim,
            "dof_total": 0,
            "alpha": alpha,
            "nis_sum": 0.0,
            "nis_mean": 0.0,
            "expected_mean": float(meas_dim),
            "chi2_mean_bounds": None,
            "chi2_sum_bounds": None,
            "p_value_two_sided": None,
            "consistent": True,
        }
    dof = count * meas_dim
    nis_sum = float(sum(nis_values))
    nis_mean = nis_sum / count
    lo_sum = float(sp_stats.chi2.ppf(alpha / 2.0, dof))
    hi_sum = float(sp_stats.chi2.ppf(1.0 - alpha / 2.0, dof))
    cdf_val = float(sp_stats.chi2.cdf(nis_sum, dof))
    sf_val = float(sp_stats.chi2.sf(nis_sum, dof))
    p_two = float(min(1.0, max(0.0, 2.0 * min(cdf_val, sf_val))))
    consistent = bool(lo_sum <= nis_sum <= hi_sum)
    return {
        "count": count,
        "meas_dim": meas_dim,
        "dof_total": dof,
        "alpha": alpha,
        "nis_sum": nis_sum,
        "nis_mean": nis_mean,
        "expected_mean": float(meas_dim),
        "chi2_mean_bounds": [lo_sum / count, hi_sum / count],
        "chi2_sum_bounds": [lo_sum, hi_sum],
        "p_value_two_sided": p_two,
        "consistent": consistent,
    }


def _solve_linear_kalman(params: dict[str, Any]) -> dict[str, Any]:
    F_raw = params.get("F") if params.get("F") is not None else params.get("A")
    H_raw = params.get("H") if params.get("H") is not None else params.get("C")
    F = _as_matrix(F_raw, "F", max_rows=MAX_STATE_DIM, max_cols=MAX_STATE_DIM)
    if F.shape[0] != F.shape[1]:
        return _fail(f"State transition matrix 'F' must be square, got shape {F.shape}")
    n = F.shape[0]

    H = _as_matrix(H_raw, "H", expected_shape=(None, n), max_rows=MAX_OUTPUT_DIM, max_cols=n)
    p = H.shape[0]

    Q_raw = _as_matrix(params.get("Q"), "Q", expected_shape=(n, n), max_rows=n, max_cols=n)
    Q, _, _ = _validate_symmetric(Q_raw, "Q", require_psd=True)

    R_raw = _as_matrix(params.get("R"), "R", expected_shape=(p, p), max_rows=p, max_cols=p)
    R, _, _ = _validate_symmetric(R_raw, "R", require_pd=True)

    x0 = _as_vector(params.get("x0"), "x0", expected_len=n, max_len=n)
    P0_raw = _as_matrix(params.get("P0"), "P0", expected_shape=(n, n), max_rows=n, max_cols=n)
    P0, _, _ = _validate_symmetric(P0_raw, "P0", require_psd=True)

    B: np.ndarray | None = None
    m = 0
    if params.get("B") is not None:
        B = _as_matrix(params.get("B"), "B", expected_shape=(n, None), max_rows=n, max_cols=MAX_INPUT_DIM)
        m = B.shape[1]

    raw_meas = params.get("measurements")
    if raw_meas is None:
        return _fail("Missing required parameter 'measurements' (list of measurement vectors or null for missing steps)")
    if not isinstance(raw_meas, (list, tuple)):
        return _fail("'measurements' must be a list")
    T = len(raw_meas)
    if T == 0:
        return _fail("'measurements' must be non-empty")
    if T > MAX_MEASUREMENTS:
        return _fail(f"Number of measurements {T} exceeds safety cap {MAX_MEASUREMENTS}")

    measurements: list[np.ndarray | None] = []
    for k, item in enumerate(raw_meas):
        if item is None:
            measurements.append(None)
        else:
            measurements.append(_as_vector(item, f"measurements[{k}]", expected_len=p, max_len=p))

    controls: list[np.ndarray] | None = None
    if params.get("controls") is not None:
        if B is None:
            return _fail("'controls' provided without input matrix 'B'")
        raw_u = params["controls"]
        if not isinstance(raw_u, (list, tuple)) or len(raw_u) != T:
            return _fail(f"'controls' must be a list of length {T}")
        controls = [_as_vector(raw_u[k], f"controls[{k}]", expected_len=m, max_len=m) for k in range(T)]

    predict_first = _as_bool(params.get("predict_first"), "predict_first", default=True)
    alpha = _as_float(params.get("alpha"), "alpha", default=0.05, min_val=1e-6, max_val=0.5)

    x_cur = x0.copy()
    S_cur = _psd_square_root(P0)
    P_cur = P0.copy()
    L_Q = _psd_square_root(Q)
    L_R = sp_linalg.cholesky(R, lower=True)

    x_estimates: list[list[float]] = []
    P_traces: list[float] = []
    nis_series: list[float] = []
    innovations: list[list[float] | None] = []
    max_asym = 0.0
    min_eig_all = float(sp_linalg.eigvalsh(P_cur)[0])
    last_K: np.ndarray | None = None
    last_P_pred: np.ndarray = P_cur.copy()

    for k in range(T):
        if predict_first:
            u_k = controls[k] if controls is not None else None
            x_pred = F @ x_cur + (B @ u_k if (B is not None and u_k is not None) else 0.0)
            S_pred = _qr_compress_sqrt(np.hstack([F @ S_cur, L_Q]))
            P_pred = S_pred @ S_pred.T
            P_pred = 0.5 * (P_pred + P_pred.T)
        else:
            x_pred = x_cur.copy()
            S_pred = S_cur.copy()
            P_pred = P_cur.copy()
        last_P_pred = P_pred.copy()

        z_k = measurements[k]
        if z_k is not None:
            x_post, S_post, P_post, K_k, nu_k, _, nis_k, asym_k, min_eig_k = _joseph_sqrt_update(
                x_pred, S_pred, z_k, H @ x_pred, H, L_R
            )
            max_asym = max(max_asym, asym_k)
            min_eig_all = min(min_eig_all, min_eig_k)
            last_K = K_k
            nis_series.append(nis_k)
            innovations.append(nu_k.tolist())
            x_cur, S_cur, P_cur = x_post, S_post, P_post
        else:
            min_eig_all = min(min_eig_all, float(sp_linalg.eigvalsh(P_pred)[0]))
            innovations.append(None)
            x_cur, S_cur, P_cur = x_pred, S_pred, P_pred

        x_estimates.append(x_cur.tolist())
        P_traces.append(float(np.trace(P_cur)))

        if not predict_first and k < T - 1:
            u_k = controls[k] if controls is not None else None
            x_cur = F @ x_cur + (B @ u_k if (B is not None and u_k is not None) else 0.0)
            S_cur = _qr_compress_sqrt(np.hstack([F @ S_cur, L_Q]))
            P_cur = 0.5 * ((S_cur @ S_cur.T) + (S_cur @ S_cur.T).T)

    # Steady-state dual-DARE Kalman gain & covariance
    is_det, _ = _pbh_detectable(F, H, "discrete")
    C_q = _psd_sqrt_factor(Q)
    is_stab_dual, _ = _pbh_stabilizable(F, C_q.T, "discrete")
    steady_state: dict[str, Any] = {
        "available": False,
        "detectable": is_det,
        "process_noise_stabilizable": is_stab_dual,
    }
    if is_det and is_stab_dual:
        try:
            P_inf_pred_raw = sp_linalg.solve_discrete_are(F.T, H.T, Q, R)
            P_inf_pred = 0.5 * (P_inf_pred_raw + P_inf_pred_raw.T)
            S_inf = 0.5 * ((H @ P_inf_pred @ H.T + R) + (H @ P_inf_pred @ H.T + R).T)
            c_inf = sp_linalg.cho_factor(S_inf, lower=True)
            K_inf = sp_linalg.cho_solve(c_inf, H @ P_inf_pred).T
            L_inf = F @ K_inf
            I_KinfH = np.eye(n, dtype=float) - K_inf @ H
            P_inf_post = 0.5 * (
                (I_KinfH @ P_inf_pred @ I_KinfH.T + K_inf @ R @ K_inf.T)
                + (I_KinfH @ P_inf_pred @ I_KinfH.T + K_inf @ R @ K_inf.T).T
            )
            dare_err = F @ P_inf_pred @ F.T - P_inf_pred - L_inf @ (H @ P_inf_pred @ F.T) + Q
            dare_res = float(sp_linalg.norm(dare_err, "fro"))
            ss_entry: dict[str, Any] = {
                "available": True,
                "detectable": is_det,
                "process_noise_stabilizable": is_stab_dual,
                "P_inf_prior": P_inf_pred.tolist(),
                "P_inf_posterior": P_inf_post.tolist(),
                "K_inf_update": K_inf.tolist(),
                "L_inf_predictor": L_inf.tolist(),
                "dare_residual_frobenius": dare_res,
                "dare_verified": bool(dare_res < 1e-9),
            }
            if last_K is not None:
                ss_entry["gain_convergence_error_frobenius"] = float(sp_linalg.norm(last_K - K_inf, "fro"))
                ss_entry["posterior_cov_convergence_error_frobenius"] = float(
                    sp_linalg.norm(P_cur - P_inf_post, "fro")
                )
                ss_entry["prior_cov_convergence_error_frobenius"] = float(
                    sp_linalg.norm(last_P_pred - P_inf_pred, "fro")
                )
            steady_state = ss_entry
        except Exception as exc:
            steady_state["reason"] = _truncate_err(f"{type(exc).__name__}: {exc}")

    nis_check = _nis_chi2_summary(nis_series, p, alpha)
    cov_psd_preserved = bool(min_eig_all >= -1e-11)
    cov_sym_preserved = bool(max_asym <= 1e-9)

    return {
        "ok": True,
        "mode": "kalman_and_ekf_filter",
        "op": "linear_kalman",
        "state_dim": n,
        "meas_dim": p,
        "steps": T,
        "x_estimates": x_estimates,
        "x_final": x_cur.tolist(),
        "P_final": P_cur.tolist(),
        "K_final": last_K.tolist() if last_K is not None else None,
        "P_traces": P_traces,
        "innovations": innovations,
        "nis_series": nis_series,
        "nis_consistency": nis_check,
        "joseph_max_asymmetry": max_asym,
        "min_posterior_eigenvalue": min_eig_all,
        "covariances_psd_preserved": cov_psd_preserved,
        "covariances_symmetric": cov_sym_preserved,
        "steady_state": steady_state,
        "verified": bool(cov_psd_preserved and cov_sym_preserved),
    }


def _central_fd_jacobian(func: Any, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    f0 = func(x)
    m = f0.shape[0]
    n = x.shape[0]
    J = np.zeros((m, n), dtype=float)
    for j in range(n):
        dx = np.zeros(n, dtype=float)
        dx[j] = eps
        J[:, j] = (func(x + dx) - func(x - dx)) / (2.0 * eps)
    return J


def _ekf_builtin_step_model(
    model_name: str, params: dict[str, Any]
) -> tuple[int, int, int, tuple[int, ...], Any, Any]:
    """Return (n, m, p, angle_indices, f_and_F, h_and_H) for built-in nonlinear EKF models."""
    if model_name == "unicycle_range_bearing":
        dt = _as_float(params.get("dt"), "dt", default=0.1, min_val=1e-6, max_val=10.0, strict_min=True)
        lm = _as_vector(params.get("landmark", [0.0, 0.0]), "landmark", expected_len=2, max_len=2)
        lx, ly = float(lm[0]), float(lm[1])

        def f_and_F(x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            px, py, th = float(x[0]), float(x[1]), float(x[2])
            v, omega = float(u[0]), float(u[1])
            c, s = math.cos(th), math.sin(th)
            x_next = np.array([px + v * dt * c, py + v * dt * s, th + omega * dt], dtype=float)
            F = np.array(
                [
                    [1.0, 0.0, -v * dt * s],
                    [0.0, 1.0, v * dt * c],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            )
            return x_next, F

        def h_and_H(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dx = float(x[0]) - lx
            dy = float(x[1]) - ly
            r2 = dx * dx + dy * dy
            if r2 < 1e-16:
                raise ValueError("Range-bearing singularity: robot coincides with landmark")
            r = math.sqrt(r2)
            bearing = math.atan2(dy, dx) - float(x[2])
            h_vec = np.array([r, bearing], dtype=float)
            H = np.array(
                [
                    [dx / r, dy / r, 0.0],
                    [-dy / r2, dx / r2, -1.0],
                ],
                dtype=float,
            )
            return h_vec, H

        return 3, 2, 2, (1,), f_and_F, h_and_H

    if model_name == "pendulum":
        dt = _as_float(params.get("dt"), "dt", default=0.05, min_val=1e-6, max_val=2.0, strict_min=True)
        g = _as_float(params.get("g"), "g", default=9.81, min_val=0.0, max_val=100.0)
        length = _as_float(params.get("length", params.get("L")), "length", default=1.0, min_val=1e-4, max_val=100.0)
        damping = _as_float(params.get("damping", params.get("b")), "damping", default=0.1, min_val=0.0, max_val=100.0)
        mass = _as_float(params.get("mass", params.get("m")), "mass", default=1.0, min_val=1e-4, max_val=1000.0)
        mtype = _as_str(params.get("measurement_type"), "measurement_type", default="sin_theta").lower()
        if mtype not in ("sin_theta", "angle", "cartesian"):
            raise ValueError(f"Unknown pendulum measurement_type '{mtype}'")

        def f_and_F(x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            th, om = float(x[0]), float(x[1])
            tau = float(u[0]) if u.size > 0 else 0.0
            th_n = th + dt * om
            om_n = om + dt * (-(g / length) * math.sin(th) - damping * om + tau / (mass * length * length))
            F = np.array(
                [
                    [1.0, dt],
                    [-(g / length) * math.cos(th) * dt, 1.0 - damping * dt],
                ],
                dtype=float,
            )
            return np.array([th_n, om_n], dtype=float), F

        def h_and_H(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            th = float(x[0])
            if mtype == "sin_theta":
                return np.array([math.sin(th)], dtype=float), np.array([[math.cos(th), 0.0]], dtype=float)
            if mtype == "angle":
                return np.array([th], dtype=float), np.array([[1.0, 0.0]], dtype=float)
            return (
                np.array([length * math.sin(th), -length * math.cos(th)], dtype=float),
                np.array([[length * math.cos(th), 0.0], [length * math.sin(th), 0.0]], dtype=float),
            )

        p_dim = 2 if mtype == "cartesian" else 1
        return 2, 1, p_dim, (), f_and_F, h_and_H

    if model_name == "range_only_cv":
        dt = _as_float(params.get("dt"), "dt", default=0.1, min_val=1e-6, max_val=10.0, strict_min=True)
        sensor = _as_vector(params.get("sensor", [0.0, 0.0]), "sensor", expected_len=2, max_len=2)
        sx, sy = float(sensor[0]), float(sensor[1])
        F_cv = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

        def f_and_F(x: np.ndarray, _u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return F_cv @ x, F_cv.copy()

        def h_and_H(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dx = float(x[0]) - sx
            dy = float(x[1]) - sy
            r2 = dx * dx + dy * dy
            if r2 < 1e-16:
                raise ValueError("Radar singularity: target coincides with sensor")
            r = math.sqrt(r2)
            az = math.atan2(dy, dx)
            h_vec = np.array([r, az], dtype=float)
            H = np.array(
                [
                    [dx / r, dy / r, 0.0, 0.0],
                    [-dy / r2, dx / r2, 0.0, 0.0],
                ],
                dtype=float,
            )
            return h_vec, H

        return 4, 0, 2, (1,), f_and_F, h_and_H

    raise ValueError(
        f"Unknown EKF model '{model_name}'; expected 'unicycle_range_bearing', 'pendulum', "
        "'range_only_cv', or 'custom_linearized'"
    )


def _solve_ekf(params: dict[str, Any]) -> dict[str, Any]:
    model_name = _as_str(params.get("model"), "model", default="custom_linearized").lower()
    alpha = _as_float(params.get("alpha"), "alpha", default=0.05, min_val=1e-6, max_val=0.5)

    if model_name == "custom_linearized":
        x_pred = _as_vector(params.get("x_pred"), "x_pred", max_len=MAX_STATE_DIM)
        n = x_pred.shape[0]
        F_jac = _as_matrix(params.get("F_jacobian", params.get("F")), "F_jacobian", expected_shape=(n, n))
        P_prev_raw = _as_matrix(params.get("P_prev", params.get("P0")), "P_prev", expected_shape=(n, n))
        P_prev, _, _ = _validate_symmetric(P_prev_raw, "P_prev", require_psd=True)
        Q_raw = _as_matrix(params.get("Q"), "Q", expected_shape=(n, n))
        Q, _, _ = _validate_symmetric(Q_raw, "Q", require_psd=True)

        h_pred = _as_vector(params.get("h_pred"), "h_pred", max_len=MAX_OUTPUT_DIM)
        p = h_pred.shape[0]
        z = _as_vector(params.get("z"), "z", expected_len=p, max_len=p)
        H_jac = _as_matrix(params.get("H_jacobian", params.get("H")), "H_jacobian", expected_shape=(p, n))
        R_raw = _as_matrix(params.get("R"), "R", expected_shape=(p, p))
        R, _, _ = _validate_symmetric(R_raw, "R", require_pd=True)

        S_prev = _psd_square_root(P_prev)
        L_Q = _psd_square_root(Q)
        L_R = sp_linalg.cholesky(R, lower=True)
        S_pred = _qr_compress_sqrt(np.hstack([F_jac @ S_prev, L_Q]))
        P_pred = 0.5 * ((S_pred @ S_pred.T) + (S_pred @ S_pred.T).T)
        x_post, _, P_post, K, nu, S, nis, asym, min_eig = _joseph_sqrt_update(
            x_pred, S_pred, z, h_pred, H_jac, L_R
        )
        nis_check = _nis_chi2_summary([nis], p, alpha)
        cov_psd = bool(min_eig >= -1e-11)
        cov_sym = bool(asym <= 1e-9)
        return {
            "ok": True,
            "mode": "kalman_and_ekf_filter",
            "op": "ekf_step",
            "model": "custom_linearized",
            "state_dim": n,
            "meas_dim": p,
            "x_pred": x_pred.tolist(),
            "P_pred": P_pred.tolist(),
            "x_post": x_post.tolist(),
            "P_post": P_post.tolist(),
            "K": K.tolist(),
            "innovation": nu.tolist(),
            "innovation_cov": S.tolist(),
            "nis": nis,
            "nis_consistency": nis_check,
            "joseph_asymmetry": asym,
            "min_posterior_eigenvalue": min_eig,
            "covariances_psd_preserved": cov_psd,
            "covariances_symmetric": cov_sym,
            "verified": bool(cov_psd and cov_sym),
        }

    # Built-in nonlinear EKF model (single step or multi-step trajectory)
    n, m, p, angle_indices, f_and_F, h_and_H = _ekf_builtin_step_model(model_name, params)
    x0 = _as_vector(params.get("x0"), "x0", expected_len=n, max_len=n)
    P0_raw = _as_matrix(params.get("P0"), "P0", expected_shape=(n, n))
    P0, _, _ = _validate_symmetric(P0_raw, "P0", require_psd=True)
    Q_raw = _as_matrix(params.get("Q"), "Q", expected_shape=(n, n))
    Q, _, _ = _validate_symmetric(Q_raw, "Q", require_psd=True)
    R_raw = _as_matrix(params.get("R"), "R", expected_shape=(p, p))
    R, _, _ = _validate_symmetric(R_raw, "R", require_pd=True)

    # Normalize single-step vs multi-step inputs
    if params.get("measurements") is not None:
        raw_meas = params["measurements"]
        if not isinstance(raw_meas, (list, tuple)) or len(raw_meas) == 0:
            return _fail("'measurements' must be a non-empty list")
        if len(raw_meas) > MAX_MEASUREMENTS:
            return _fail(f"Number of EKF measurements {len(raw_meas)} exceeds safety cap {MAX_MEASUREMENTS}")
        z_seq = [_as_vector(raw_meas[k], f"measurements[{k}]", expected_len=p, max_len=p) for k in range(len(raw_meas))]
        T = len(z_seq)
        if m > 0:
            if params.get("controls") is not None:
                raw_u = params["controls"]
                if not isinstance(raw_u, (list, tuple)) or len(raw_u) != T:
                    return _fail(f"'controls' must be a list of length {T}")
                u_seq = [_as_vector(raw_u[k], f"controls[{k}]", expected_len=m, max_len=m) for k in range(T)]
            elif params.get("u") is not None:
                u_const = _as_vector(params["u"], "u", expected_len=m, max_len=m)
                u_seq = [u_const.copy() for _ in range(T)]
            else:
                u_seq = [np.zeros(m, dtype=float) for _ in range(T)]
        else:
            u_seq = [np.zeros(0, dtype=float) for _ in range(T)]
    else:
        z_single = _as_vector(params.get("z"), "z", expected_len=p, max_len=p)
        z_seq = [z_single]
        T = 1
        if m > 0:
            u_single = _as_vector(params["u"], "u", expected_len=m, max_len=m) if params.get("u") is not None else np.zeros(m, dtype=float)
            u_seq = [u_single]
        else:
            u_seq = [np.zeros(0, dtype=float)]

    x_cur = x0.copy()
    S_cur = _psd_square_root(P0)
    P_cur = P0.copy()
    L_Q = _psd_square_root(Q)
    L_R = sp_linalg.cholesky(R, lower=True)
    x_estimates: list[list[float]] = []
    nis_series: list[float] = []
    max_asym = 0.0
    min_eig_all = float(sp_linalg.eigvalsh(P_cur)[0])
    max_F_fd_err = 0.0
    max_H_fd_err = 0.0
    last_x_pred = x_cur.copy()
    last_P_pred = P_cur.copy()
    last_K = np.zeros((n, p), dtype=float)
    last_F = np.eye(n, dtype=float)
    last_H = np.zeros((p, n), dtype=float)
    last_nu = np.zeros(p, dtype=float)

    for k in range(T):
        x_pred, F_k = f_and_F(x_cur, u_seq[k])
        # Verify analytical F Jacobian against central finite differences on step 0 (and max over steps <= 20)
        if k < 20:
            F_fd = _central_fd_jacobian(lambda xv, uk=u_seq[k]: f_and_F(xv, uk)[0], x_cur)
            max_F_fd_err = max(max_F_fd_err, float(sp_linalg.norm(F_k - F_fd, "fro")))

        S_pred = _qr_compress_sqrt(np.hstack([F_k @ S_cur, L_Q]))
        P_pred = 0.5 * ((S_pred @ S_pred.T) + (S_pred @ S_pred.T).T)
        h_pred, H_k = h_and_H(x_pred)
        if k < 20:
            H_fd = _central_fd_jacobian(lambda xv: h_and_H(xv)[0], x_pred)
            # Handle atan2 branch cut around +-pi if fd straddles discontinuity
            if not np.any(np.abs(H_k - H_fd) > 10.0):
                max_H_fd_err = max(max_H_fd_err, float(sp_linalg.norm(H_k - H_fd, "fro")))

        x_post, S_post, P_post, K_k, nu_k, _, nis_k, asym_k, min_eig_k = _joseph_sqrt_update(
            x_pred, S_pred, z_seq[k], h_pred, H_k, L_R, angle_indices=angle_indices
        )
        max_asym = max(max_asym, asym_k)
        min_eig_all = min(min_eig_all, min_eig_k)
        nis_series.append(nis_k)
        x_cur, S_cur, P_cur = x_post, S_post, P_post
        x_estimates.append(x_cur.tolist())
        last_x_pred, last_P_pred, last_K, last_F, last_H, last_nu = x_pred, P_pred, K_k, F_k, H_k, nu_k

    nis_check = _nis_chi2_summary(nis_series, p, alpha)
    cov_psd = bool(min_eig_all >= -1e-11)
    cov_sym = bool(max_asym <= 1e-9)
    jac_ok = bool(max_F_fd_err < 1e-5 and max_H_fd_err < 1e-5)
    return {
        "ok": True,
        "mode": "kalman_and_ekf_filter",
        "op": "ekf_step",
        "model": model_name,
        "state_dim": n,
        "meas_dim": p,
        "steps": T,
        "x_estimates": x_estimates,
        "x_pred": last_x_pred.tolist(),
        "P_pred": last_P_pred.tolist(),
        "x_post": x_cur.tolist(),
        "P_post": P_cur.tolist(),
        "F_jacobian": last_F.tolist(),
        "H_jacobian": last_H.tolist(),
        "K": last_K.tolist(),
        "innovation": last_nu.tolist(),
        "nis_series": nis_series,
        "nis_consistency": nis_check,
        "jacobian_F_fd_error": max_F_fd_err,
        "jacobian_H_fd_error": max_H_fd_err,
        "jacobians_fd_verified": jac_ok,
        "joseph_max_asymmetry": max_asym,
        "min_posterior_eigenvalue": min_eig_all,
        "covariances_psd_preserved": cov_psd,
        "covariances_symmetric": cov_sym,
        "verified": bool(cov_psd and cov_sym and jac_ok),
    }


def solve_kalman_and_ekf_filter(params: dict[str, Any]) -> dict[str, Any]:
    raw_op = params.get("op")
    if raw_op is None:
        if any(k in params for k in ("model", "F_jacobian", "H_jacobian", "h_pred", "x_pred")):
            op = "ekf_step"
        else:
            op = "linear_kalman"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("linear_kalman", "kalman", "kf", "discrete_kalman"):
        return _solve_linear_kalman(params)
    if op in ("ekf_step", "ekf", "ekf_trajectory", "nonlinear_ekf"):
        return _solve_ekf(params)
    return _fail(f"Unknown kalman_and_ekf_filter op '{op}'; expected 'linear_kalman' or 'ekf_step'")


# ===========================================================================
# MODE 3: `constrained_mpc_qp`
# ===========================================================================
def _box_qp_kkt_residual(
    U: np.ndarray, H: np.ndarray, g: np.ndarray, lb: np.ndarray, ub: np.ndarray
) -> tuple[float, float, float, int]:
    """Compute exact KKT residual for min 0.5 U^T H U + g^T U s.t. lb <= U <= ub."""
    primal_viol = float(max(0.0, float(np.max(lb - U)), float(np.max(U - ub))))
    grad = H @ U + g
    tol_act = 1e-11
    red_grad = np.zeros_like(grad)
    active_count = 0
    for i in range(U.size):
        if ub[i] - lb[i] <= tol_act:
            active_count += 1
            red_grad[i] = 0.0
        elif U[i] <= lb[i] + tol_act:
            if grad[i] >= 0.0:
                active_count += 1
                red_grad[i] = 0.0
            else:
                red_grad[i] = grad[i]
        elif U[i] >= ub[i] - tol_act:
            if grad[i] <= 0.0:
                active_count += 1
                red_grad[i] = 0.0
            else:
                red_grad[i] = grad[i]
        else:
            red_grad[i] = grad[i]
    dual_stat = float(np.max(np.abs(red_grad))) if red_grad.size > 0 else 0.0

    # Complementary slackness using optimal dual multipliers
    lam_lb = np.maximum(0.0, grad)
    lam_ub = np.maximum(0.0, -grad)
    comp = float(
        max(
            float(np.max(np.abs(lam_lb * np.maximum(0.0, U - lb)))),
            float(np.max(np.abs(lam_ub * np.maximum(0.0, ub - U)))),
        )
    )
    return max(primal_viol, dual_stat, comp), primal_viol, dual_stat, active_count


def _solve_box_qp_exact(
    H: np.ndarray,
    H_cho: tuple[np.ndarray, bool],
    g: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    u_init: np.ndarray | None = None,
) -> tuple[np.ndarray, float, int, np.ndarray]:
    """Solve strictly convex box-constrained QP to machine-level KKT accuracy."""
    dim = g.shape[0]
    U_unc = -sp_linalg.cho_solve(H_cho, g)
    if np.all(U_unc >= lb) and np.all(U_unc <= ub):
        kkt, _, _, act = _box_qp_kkt_residual(U_unc, H, g, lb, ub)
        return U_unc, kkt, act, U_unc

    # Pin any equality-collapsed bounds (lb == ub)
    if np.all(ub - lb <= 1e-14):
        U_pin = 0.5 * (lb + ub)
        kkt, _, _, act = _box_qp_kkt_residual(U_pin, H, g, lb, ub)
        return U_pin, kkt, act, U_unc

    x0 = np.clip(U_unc if u_init is None else u_init, lb, ub)

    def obj_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
        Hu = H @ u
        return float(0.5 * (u @ Hu) + (g @ u)), Hu + g

    bounds_list = [(float(lb[i]), float(ub[i])) for i in range(dim)]
    res = sp_optimize.minimize(
        obj_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds_list,
        options={"ftol": 0.0, "gtol": 1e-14, "maxiter": 2000, "maxls": 50},
    )
    U_best = np.clip(np.asarray(res.x, dtype=float), lb, ub)
    best_kkt, _, _, best_act = _box_qp_kkt_residual(U_best, H, g, lb, ub)

    # Exact Primal-Dual Active-Set (PDAS) subspace Cholesky polish to hit ~1e-14 KKT
    if best_kkt > 1e-12:
        U_cur = U_best.copy()
        for _ in range(30):
            grad = H @ U_cur + g
            act_lo = (U_cur <= lb + 1e-8) & (grad >= -1e-12)
            act_hi = (U_cur >= ub - 1e-8) & (grad <= 1e-12)
            pinned = (ub - lb) <= 1e-14
            act_lo = act_lo | pinned
            act_hi = act_hi & (~act_lo)
            free_mask = ~(act_lo | act_hi)

            U_cand = U_cur.copy()
            U_cand[act_lo] = lb[act_lo]
            U_cand[act_hi] = ub[act_hi]

            free_idx = np.flatnonzero(free_mask)
            act_idx = np.flatnonzero(~free_mask)
            if free_idx.size > 0:
                H_ff = H[np.ix_(free_idx, free_idx)]
                rhs = -g[free_idx]
                if act_idx.size > 0:
                    rhs = rhs - H[np.ix_(free_idx, act_idx)] @ U_cand[act_idx]
                try:
                    U_f = sp_linalg.solve(H_ff, rhs, assume_a="pos")
                except sp_linalg.LinAlgError:
                    break
                U_cand[free_idx] = U_f

            # Check feasibility on free variables; if violated, clip and continue PDAS iteration
            U_feas = np.clip(U_cand, lb, ub)
            kkt_c, _, _, act_c = _box_qp_kkt_residual(U_feas, H, g, lb, ub)
            if kkt_c < best_kkt:
                U_best = U_feas
                best_kkt = kkt_c
                best_act = act_c
            if best_kkt <= 1e-13:
                break
            if np.max(np.abs(U_feas - U_cur)) <= 1e-14:
                break
            U_cur = U_feas

    return U_best, best_kkt, best_act, U_unc


def solve_constrained_mpc_qp(params: dict[str, Any]) -> dict[str, Any]:
    """Condensed finite-horizon receding-horizon MPC QP solver with box bounds & simulation."""
    A = _as_matrix(params.get("A"), "A", max_rows=MAX_STATE_DIM, max_cols=MAX_STATE_DIM)
    if A.shape[0] != A.shape[1]:
        return _fail(f"Matrix 'A' must be square, got shape {A.shape}")
    n = A.shape[0]

    B = _as_matrix(params.get("B"), "B", expected_shape=(n, None), max_rows=n, max_cols=MAX_INPUT_DIM)
    m = B.shape[1]

    Q_raw = _as_matrix(params.get("Q"), "Q", expected_shape=(n, n))
    Q, _, _ = _validate_symmetric(Q_raw, "Q", require_psd=True)

    R_raw = _as_matrix(params.get("R"), "R", expected_shape=(m, m))
    R, _, _ = _validate_symmetric(R_raw, "R", require_pd=True)

    horizon = _as_int(params.get("horizon", params.get("N")), "horizon", default=10, min_val=1, max_val=MAX_HORIZON)
    sim_steps = _as_int(params.get("sim_steps"), "sim_steps", default=25, min_val=0, max_val=MAX_SIM_STEPS)

    x0 = _as_vector(params.get("x0"), "x0", expected_len=n, max_len=n)
    x_ref = (
        _as_vector(params.get("x_ref"), "x_ref", expected_len=n, max_len=n)
        if params.get("x_ref") is not None
        else np.zeros(n, dtype=float)
    )
    u_ref = (
        _as_vector(params.get("u_ref"), "u_ref", expected_len=m, max_len=m)
        if params.get("u_ref") is not None
        else np.zeros(m, dtype=float)
    )

    # Terminal cost Q_f: user-supplied, or auto-DARE stabilizing weight when stabilizable
    use_dare_qf = _as_bool(params.get("use_dare_terminal_cost"), "use_dare_terminal_cost", default=True)
    if params.get("Q_f") is not None or params.get("Qf") is not None:
        raw_qf = params.get("Q_f") if params.get("Q_f") is not None else params.get("Qf")
        Qf_raw = _as_matrix(raw_qf, "Q_f", expected_shape=(n, n))
        Qf, _, _ = _validate_symmetric(Qf_raw, "Q_f", require_psd=True)
        qf_source = "user_Qf"
    elif use_dare_qf:
        is_stab, _ = _pbh_stabilizable(A, B, "discrete")
        is_det, _ = _pbh_detectable(A, _psd_sqrt_factor(Q), "discrete")
        if is_stab and is_det:
            try:
                qf_tmp = sp_linalg.solve_discrete_are(A, B, Q, R)
                Qf = 0.5 * (qf_tmp + qf_tmp.T)
                qf_source = "dare_P"
            except Exception:
                Qf = Q.copy()
                qf_source = "Q_fallback"
        else:
            Qf = Q.copy()
            qf_source = "Q_fallback"
    else:
        Qf = Q.copy()
        qf_source = "Q"

    # Box input bounds u_min <= u_k <= u_max
    u_min = _as_bound_vector(params.get("u_min"), "u_min", m, default_scalar=-1e6)
    u_max = _as_bound_vector(params.get("u_max"), "u_max", m, default_scalar=1e6)
    assert u_min is not None and u_max is not None
    if np.any(u_min > u_max):
        return _fail("Infeasible box bounds: u_min exceeds u_max on at least one channel")

    # Condense dynamics X = S_x x_0 + S_u U over horizon N
    S_x = np.zeros((horizon * n, n), dtype=float)
    S_u = np.zeros((horizon * n, horizon * m), dtype=float)
    A_pows = [np.eye(n, dtype=float)]
    for _ in range(horizon):
        nxt = A_pows[-1] @ A
        if not np.all(np.isfinite(nxt)) or float(np.max(np.abs(nxt))) > 1e150:
            return _fail("MPC horizon condensing overflowed due to extreme open-loop instability A^N")
        A_pows.append(nxt)

    for i in range(horizon):
        S_x[i * n : (i + 1) * n, :] = A_pows[i + 1]
        for j in range(i + 1):
            S_u[i * n : (i + 1) * n, j * m : (j + 1) * m] = A_pows[i - j] @ B

    Q_blocks = [Q for _ in range(horizon - 1)] + [Qf]
    Q_bar = sp_linalg.block_diag(*Q_blocks)
    R_bar = sp_linalg.block_diag(*[R for _ in range(horizon)])

    H_raw = S_u.T @ Q_bar @ S_u + R_bar
    if not np.all(np.isfinite(H_raw)):
        return _fail("Condensed QP Hessian H contains non-finite values")
    H = 0.5 * (H_raw + H_raw.T)

    h_eigs = sp_linalg.eigvalsh(H)
    h_min_eig = float(h_eigs[0])
    h_max_eig = float(h_eigs[-1])
    if h_min_eig <= 1e-13 * max(1.0, abs(h_max_eig)):
        return _fail(f"Condensed MPC Hessian H is not strictly positive definite (min eig = {h_min_eig:.3e})")
    try:
        H_cho = sp_linalg.cho_factor(H, lower=True)
    except sp_linalg.LinAlgError as exc:
        return _fail(f"Condensed MPC Hessian H failed Cholesky factorization: {exc}")
    h_cond = float(h_max_eig / h_min_eig)

    X_ref = np.tile(x_ref, horizon)
    U_ref = np.tile(u_ref, horizon)
    lb_stack = np.tile(u_min, horizon)
    ub_stack = np.tile(u_max, horizon)

    SuT_Qbar = S_u.T @ Q_bar
    Rbar_Uref = R_bar @ U_ref

    def build_g_and_c(xk: np.ndarray) -> tuple[np.ndarray, float]:
        err_free = S_x @ xk - X_ref
        g_vec = SuT_Qbar @ err_free - Rbar_Uref
        dx0 = xk - x_ref
        c_val = float(
            0.5 * (dx0 @ (Q @ dx0))
            + 0.5 * (err_free @ (Q_bar @ err_free))
            + 0.5 * (U_ref @ Rbar_Uref)
        )
        return g_vec, c_val

    # Solve initial horizon QP at x0
    g0, c0 = build_g_and_c(x0)
    U0_opt, kkt0, act0, U0_unc = _solve_box_qp_exact(H, H_cho, g0, lb_stack, ub_stack)
    qp_obj_0 = float(0.5 * (U0_opt @ (H @ U0_opt)) + (g0 @ U0_opt))
    total_cost_0 = float(qp_obj_0 + c0)

    # Closed-loop receding-horizon MPC simulation
    traj_x: list[list[float]] = [x0.tolist()]
    traj_u: list[list[float]] = []
    x_cur = x0.copy()
    U_warm = U0_opt.copy()
    max_kkt = kkt0
    max_viol = float(max(0.0, float(np.max(u_min - U0_opt[:m])), float(np.max(U0_opt[:m] - u_max))))
    total_active_steps = 0

    for step in range(sim_steps):
        if step == 0:
            U_star = U0_opt
            kkt_t = kkt0
            act_t = act0
        else:
            gt, _ = build_g_and_c(x_cur)
            U_shift = np.concatenate([U_warm[m:], U_warm[-m:]]) if horizon > 1 else U_warm.copy()
            U_star, kkt_t, act_t, _ = _solve_box_qp_exact(H, H_cho, gt, lb_stack, ub_stack, u_init=U_shift)
            U_warm = U_star
            max_kkt = max(max_kkt, kkt_t)

        u_t = U_star[:m]
        viol_t = float(max(0.0, float(np.max(u_min - u_t)), float(np.max(u_t - u_max))))
        max_viol = max(max_viol, viol_t)
        if act_t > 0:
            total_active_steps += 1
        x_next = A @ x_cur + B @ u_t
        if not np.all(np.isfinite(x_next)):
            return _fail(f"MPC closed-loop simulation diverged to non-finite state at step {step}")
        traj_u.append(u_t.tolist())
        traj_x.append(x_next.tolist())
        x_cur = x_next

    init_err = float(sp_linalg.norm(x0 - x_ref))
    final_err = float(sp_linalg.norm(x_cur - x_ref))
    err_ratio = float(final_err / init_err) if init_err > 1e-12 else final_err
    bounds_ok = bool(max_viol <= 1e-10)
    kkt_ok = bool(max_kkt < 1e-8)

    return {
        "ok": True,
        "mode": "constrained_mpc_qp",
        "state_dim": n,
        "input_dim": m,
        "horizon": horizon,
        "sim_steps": sim_steps,
        "terminal_weight_source": qf_source,
        "qp_dim": horizon * m,
        "H_min_eigenvalue": h_min_eig,
        "H_max_eigenvalue": h_max_eig,
        "H_condition_number": h_cond,
        "H_is_strictly_pd": True,
        "u0_optimal": U0_opt[:m].tolist(),
        "U_optimal_horizon": U0_opt.reshape(horizon, m).tolist(),
        "U_unconstrained_horizon": U0_unc.reshape(horizon, m).tolist(),
        "initial_qp_objective": qp_obj_0,
        "initial_total_cost": total_cost_0,
        "initial_kkt_residual": kkt0,
        "initial_active_constraints_count": act0,
        "max_kkt_residual": max_kkt,
        "max_input_violation": max_viol,
        "input_bounds_respected": bounds_ok,
        "steps_with_active_constraints": total_active_steps,
        "trajectory_x": traj_x,
        "trajectory_u": traj_u,
        "x_final": x_cur.tolist(),
        "initial_tracking_error_norm": init_err,
        "final_tracking_error_norm": final_err,
        "tracking_error_ratio": err_ratio,
        "converged": bool(final_err < 1e-2 or (init_err > 1e-12 and final_err < 0.25 * init_err)),
        "verified": bool(bounds_ok and kkt_ok),
    }


# ===========================================================================
# MODE 4: `lyapunov_and_cbf_safety`
# ===========================================================================
def _solve_lyapunov_cert(params: dict[str, Any]) -> dict[str, Any]:
    raw_dom = params.get("domain", params.get("time_domain", "continuous"))
    dom_str = _as_str(raw_dom, "domain").lower()
    if dom_str in ("continuous", "ct", "continuous_time"):
        domain = "continuous"
    elif dom_str in ("discrete", "dt", "discrete_time"):
        domain = "discrete"
    else:
        return _fail(f"Unknown Lyapunov domain '{dom_str}'; expected 'continuous' or 'discrete'")

    A = _as_matrix(params.get("A"), "A", max_rows=MAX_STATE_DIM, max_cols=MAX_STATE_DIM)
    if A.shape[0] != A.shape[1]:
        return _fail(f"Matrix 'A' must be square, got shape {A.shape}")
    n = A.shape[0]

    if params.get("Q") is not None:
        Q_raw = _as_matrix(params["Q"], "Q", expected_shape=(n, n))
        Q, q_min_eig, q_max_eig = _validate_symmetric(Q_raw, "Q", require_pd=True)
    else:
        Q = np.eye(n, dtype=float)
        q_min_eig, q_max_eig = 1.0, 1.0

    x0 = _as_vector(params["x0"], "x0", expected_len=n, max_len=n) if params.get("x0") is not None else None

    eigs = sp_linalg.eigvals(A)
    spec_abscissa = float(np.max(np.real(eigs)))
    spec_radius = float(np.max(np.abs(eigs)))
    eig_stable = bool(spec_abscissa < -1e-10) if domain == "continuous" else bool(spec_radius < 1.0 - 1e-10)

    # Pre-check exact Sylvester/Lyapunov operator singularity before calling SciPy (avoids noisy warnings)
    eig_scale = max(1.0, spec_radius)
    is_op_singular = False
    for ei in eigs:
        for ej in eigs:
            if domain == "continuous":
                if abs(ei + ej) <= 1e-10 * eig_scale:
                    is_op_singular = True
                    break
            else:
                if abs(ei * ej - 1.0) <= 1e-10 * eig_scale:
                    is_op_singular = True
                    break
        if is_op_singular:
            break

    # Solve continuous (A^T P + P A = -Q) or discrete (A^T P A - P = -Q) Lyapunov equation
    P: np.ndarray | None = None
    lyap_res = math.inf
    solvable = not is_op_singular
    solve_note = "singular_lyapunov_operator_eigenvalue_resonance" if is_op_singular else "solved"
    if solvable:
        try:
            if domain == "continuous":
                P_raw = sp_linalg.solve_continuous_lyapunov(A.T, -Q)
                if not np.all(np.isfinite(P_raw)):
                    raise ValueError("Non-finite Lyapunov solution")
                P = 0.5 * (P_raw + P_raw.T)
                lyap_err = A.T @ P + P @ A + Q
            else:
                P_raw = sp_linalg.solve_discrete_lyapunov(A.T, Q)
                if not np.all(np.isfinite(P_raw)):
                    raise ValueError("Non-finite Lyapunov solution")
                P = 0.5 * (P_raw + P_raw.T)
                lyap_err = A.T @ P @ A - P + Q
            lyap_res = float(sp_linalg.norm(lyap_err, "fro"))
            denom = max(1.0, float(sp_linalg.norm(Q, "fro")) + float(sp_linalg.norm(P, "fro")))
            if lyap_res > 1e-6 * denom:
                solvable = False
                solve_note = "singular_lyapunov_operator_high_residual"
        except Exception as exc:
            solvable = False
            P = None
            solve_note = _truncate_err(f"singular_or_unsolvable: {type(exc).__name__}: {exc}")

    p_cholesky_verified = False
    p_min_eig: float | None = None
    p_max_eig: float | None = None
    cholesky_L: list[list[float]] | None = None
    cholesky_recon_err: float | None = None
    decay_info: dict[str, Any] = {}

    if solvable and P is not None:
        p_eigs = sp_linalg.eigvalsh(P)
        p_min_eig = float(p_eigs[0])
        p_max_eig = float(p_eigs[-1])
        if p_min_eig > 1e-12 * max(1.0, abs(p_max_eig)):
            try:
                L = sp_linalg.cholesky(P, lower=True)
                recon_err = float(sp_linalg.norm(L @ L.T - P, "fro"))
                cholesky_recon_err = recon_err
                if recon_err < 1e-9 * max(1.0, float(sp_linalg.norm(P, "fro"))):
                    p_cholesky_verified = True
                    cholesky_L = L.tolist()
            except sp_linalg.LinAlgError:
                p_cholesky_verified = False

        if p_cholesky_verified:
            gen_eigs = sp_linalg.eigvalsh(Q, P)
            beta_exact = float(gen_eigs[0])
            beta_cons = float(q_min_eig / p_max_eig)
            overshoot = float(math.sqrt(p_max_eig / p_min_eig))
            if domain == "continuous":
                decay_info = {
                    "lyapunov_energy_decay_rate": beta_exact,
                    "conservative_energy_decay_rate": beta_cons,
                    "state_norm_decay_rate": 0.5 * beta_exact,
                    "overshoot_bound_factor": overshoot,
                    "spectral_bound_consistent": bool(0.5 * beta_exact <= -spec_abscissa + 1e-8),
                }
            else:
                v_contraction = max(0.0, 1.0 - beta_exact)
                state_contraction = math.sqrt(v_contraction)
                decay_info = {
                    "lyapunov_energy_decrement_fraction": beta_exact,
                    "lyapunov_energy_contraction_factor": v_contraction,
                    "conservative_energy_contraction_factor": max(0.0, 1.0 - beta_cons),
                    "state_norm_contraction_rate": state_contraction,
                    "overshoot_bound_factor": overshoot,
                    "spectral_bound_consistent": bool(state_contraction >= spec_radius - 1e-8),
                }

    asymptotically_stable = bool(solvable and p_cholesky_verified and lyap_res < 1e-9 and eig_stable)
    out: dict[str, Any] = {
        "ok": True,
        "mode": "lyapunov_and_cbf_safety",
        "op": "lyapunov",
        "domain": domain,
        "equation": "A^T P + P A = -Q" if domain == "continuous" else "A^T P A - P = -Q",
        "state_dim": n,
        "lyapunov_equation_solvable": solvable,
        "solve_note": solve_note,
        "P": P.tolist() if (solvable and P is not None) else None,
        "cholesky_factor_L": cholesky_L,
        "cholesky_reconstruction_error": cholesky_recon_err,
        "P_min_eigenvalue": p_min_eig,
        "P_max_eigenvalue": p_max_eig,
        "Q_min_eigenvalue": q_min_eig,
        "Q_max_eigenvalue": q_max_eig,
        "p_cholesky_verified": p_cholesky_verified,
        "lyapunov_residual_frobenius": lyap_res if math.isfinite(lyap_res) else None,
        "eigenvalues": _format_eigs(eigs, sort_by="real" if domain == "continuous" else "abs"),
        "spectral_abscissa": spec_abscissa,
        "spectral_radius": spec_radius,
        "eigenvalue_stability_agrees": bool(asymptotically_stable == eig_stable),
        "asymptotically_stable": asymptotically_stable,
        "decay_certificate": decay_info,
        "verified": bool((asymptotically_stable == eig_stable) and (not solvable or lyap_res < 1e-9)),
    }
    if x0 is not None and solvable and P is not None:
        v0 = float(x0 @ (P @ x0))
        dv0 = float(-(x0 @ (Q @ x0)))
        out["x0"] = x0.tolist()
        out["V_x0"] = v0
        out["V_dot_or_delta_x0"] = dv0
    return out


def _parse_cbf_constraints(params: dict[str, Any], m: int) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Parse one or multiple CBF inequalities L_f h + L_g h * u + alpha * h >= 0 into G u >= d."""
    raw_barriers = params.get("barriers")
    barrier_specs: list[dict[str, Any]] = []
    if raw_barriers is not None:
        if not isinstance(raw_barriers, (list, tuple)) or len(raw_barriers) == 0:
            raise ValueError("'barriers' must be a non-empty list of barrier dicts")
        if len(raw_barriers) > MAX_BARRIERS:
            raise ValueError(f"Number of barriers {len(raw_barriers)} exceeds safety cap {MAX_BARRIERS}")
        for idx, b in enumerate(raw_barriers):
            if not isinstance(b, dict):
                raise ValueError(f"barriers[{idx}] must be a dict")
            barrier_specs.append(b)
    else:
        barrier_specs.append(params)

    G_rows: list[np.ndarray] = []
    d_vals: list[float] = []
    meta: list[dict[str, Any]] = []
    for idx, b in enumerate(barrier_specs):
        h_val = _as_float(b.get("h"), f"barrier[{idx}].h")
        alpha_val = _as_float(b.get("alpha"), f"barrier[{idx}].alpha", default=1.0, min_val=0.0)

        if b.get("Lf_h") is not None and b.get("Lg_h") is not None:
            lf_h = _as_float(b["Lf_h"], f"barrier[{idx}].Lf_h")
            lg_raw = b["Lg_h"]
            if isinstance(lg_raw, (int, float, np.integer, np.floating)) and not isinstance(lg_raw, bool) and m == 1:
                lg_h = np.array([float(lg_raw)], dtype=float)
            else:
                lg_h = _as_vector(lg_raw, f"barrier[{idx}].Lg_h", expected_len=m, max_len=m)
        elif b.get("f_x") is not None and b.get("g_x") is not None and b.get("grad_h") is not None:
            f_x = _as_vector(b["f_x"], f"barrier[{idx}].f_x", max_len=MAX_STATE_DIM)
            n_st = f_x.shape[0]
            grad_h = _as_vector(b["grad_h"], f"barrier[{idx}].grad_h", expected_len=n_st, max_len=n_st)
            g_x = _as_matrix(b["g_x"], f"barrier[{idx}].g_x", expected_shape=(n_st, m), max_rows=n_st, max_cols=m)
            lf_h = float(grad_h @ f_x)
            lg_h = grad_h @ g_x
        else:
            raise ValueError(
                f"Barrier[{idx}] requires either (Lf_h, Lg_h) or control-affine (f_x, g_x, grad_h)"
            )

        # Constraint: Lg_h @ u >= -(Lf_h + alpha * h)
        rhs = -(lf_h + alpha_val * h_val)
        G_rows.append(lg_h)
        d_vals.append(rhs)
        meta.append({"h": h_val, "alpha": alpha_val, "Lf_h": lf_h, "Lg_h": lg_h.tolist()})

    return np.vstack(G_rows), np.asarray(d_vals, dtype=float), meta


def _solve_cbf_qp(params: dict[str, Any]) -> dict[str, Any]:
    """Solve CBF-QP safety filter min 0.5 (u - u_nom)^T W (u - u_nom) s.t. CBF + optional box bounds."""
    raw_unom = params.get("u_nom")
    if isinstance(raw_unom, (int, float, np.integer, np.floating)) and not isinstance(raw_unom, bool):
        u_nom = np.array([float(raw_unom)], dtype=float)
    else:
        u_nom = _as_vector(raw_unom, "u_nom", max_len=MAX_INPUT_DIM)
    m = u_nom.shape[0]

    if params.get("W") is not None:
        W_raw = _as_matrix(params["W"], "W", expected_shape=(m, m))
        W, _, _ = _validate_symmetric(W_raw, "W", require_pd=True)
    else:
        W = np.eye(m, dtype=float)
    W_cho = sp_linalg.cho_factor(W, lower=True)
    W_inv = sp_linalg.cho_solve(W_cho, np.eye(m, dtype=float))

    G_cbf, d_cbf, barrier_meta = _parse_cbf_constraints(params, m)
    n_cbf = G_cbf.shape[0]

    u_min = _as_bound_vector(params.get("u_min"), "u_min", m, default_scalar=None)
    u_max = _as_bound_vector(params.get("u_max"), "u_max", m, default_scalar=None)
    has_box = (u_min is not None) or (u_max is not None)
    if u_min is not None and u_max is not None and np.any(u_min > u_max):
        return _fail("Infeasible actuator box bounds: u_min > u_max")

    # Assemble combined linear inequalities C u >= b (barriers + box bounds)
    C_list = [G_cbf]
    b_list = [d_cbf]
    if u_min is not None:
        C_list.append(np.eye(m, dtype=float))
        b_list.append(u_min)
    if u_max is not None:
        C_list.append(-np.eye(m, dtype=float))
        b_list.append(-u_max)
    C_all = np.vstack(C_list)
    b_all = np.concatenate(b_list)
    n_con = C_all.shape[0]

    nom_cbf_margins = (G_cbf @ u_nom - d_cbf).tolist()
    nom_all_margins = C_all @ u_nom - b_all

    # Case 1: Nominal control already satisfies every CBF and box constraint!
    if float(np.min(nom_all_margins)) >= -1e-12:
        u_opt = u_nom.copy()
        lam_opt = np.zeros(n_con, dtype=float)
        solver_used = "nominal_already_safe"
        kkt_res = 0.0
        feasible = True
    # Case 2: Single CBF without box bounds -> exact closed-form KKT projection!
    elif n_cbf == 1 and not has_box:
        a = G_cbf[0]
        psi_nom = float(a @ u_nom - d_cbf[0])
        denom = float(a @ (W_inv @ a))
        if denom <= 1e-18:
            return {
                "ok": True,
                "mode": "lyapunov_and_cbf_safety",
                "op": "cbf_qp",
                "feasible": False,
                "safety_certified": False,
                "reason": "CBF relative-degree singularity: Lg_h == 0 while Lf_h + alpha*h < 0",
                "nominal_cbf_margins": nom_cbf_margins,
                "verified": True,
            }
        lam_star = max(0.0, -psi_nom / denom)
        u_opt = u_nom + lam_star * (W_inv @ a)
        lam_opt = np.array([lam_star], dtype=float)
        primal_v = max(0.0, float(d_cbf[0] - a @ u_opt))
        stat_v = float(sp_linalg.norm(W @ (u_opt - u_nom) - lam_star * a, np.inf))
        comp_v = abs(lam_star * float(a @ u_opt - d_cbf[0]))
        kkt_res = max(primal_v, stat_v, comp_v)
        solver_used = "exact_closed_form_kkt"
        feasible = True
    else:
        # Case 3: Multi-CBF and/or box bounds -> HiGHS feasibility check + exact dual QP / SLSQP
        # Maximize t s.t. G_cbf u - t >= d_cbf, u_min <= u <= u_max (t bounded by [-1e6, 1e6])
        c_lp = np.zeros(m + 1, dtype=float)
        c_lp[-1] = -1.0  # maximize t
        A_ub_lp = np.hstack([-G_cbf, np.ones((n_cbf, 1), dtype=float)])
        b_ub_lp = -d_cbf
        lp_bounds = []
        for i in range(m):
            lo_i = float(u_min[i]) if u_min is not None else None
            hi_i = float(u_max[i]) if u_max is not None else None
            lp_bounds.append((lo_i, hi_i))
        lp_bounds.append((-1e6, 1e6))
        lp_res = sp_optimize.linprog(c_lp, A_ub=A_ub_lp, b_ub=b_ub_lp, bounds=lp_bounds, method="highs")
        if (not lp_res.success) or (lp_res.x is None) or (float(lp_res.x[-1]) < -1e-10):
            max_margin = float(lp_res.x[-1]) if (lp_res.success and lp_res.x is not None) else None
            return {
                "ok": True,
                "mode": "lyapunov_and_cbf_safety",
                "op": "cbf_qp",
                "feasible": False,
                "safety_certified": False,
                "max_achievable_cbf_margin": max_margin,
                "nominal_cbf_margins": nom_cbf_margins,
                "reason": "CBF constraints conflict with actuator bounds or each other (infeasible QP)",
                "verified": True,
            }

        u_feas_init = np.asarray(lp_res.x[:m], dtype=float)
        # Dual formulation: min_{lam >= 0} 0.5 lam^T M lam - b_tilde^T lam, M = C W^{-1} C^T, b_tilde = b - C u_nom
        M_dual = C_all @ W_inv @ C_all.T
        M_dual = 0.5 * (M_dual + M_dual.T)
        b_tilde = b_all - C_all @ u_nom

        def dual_obj_grad(lam: np.ndarray) -> tuple[float, np.ndarray]:
            Ml = M_dual @ lam
            return float(0.5 * (lam @ Ml) - (b_tilde @ lam)), Ml - b_tilde

        dual_res = sp_optimize.minimize(
            dual_obj_grad,
            np.zeros(n_con, dtype=float),
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.0, None)] * n_con,
            options={"ftol": 0.0, "gtol": 1e-14, "maxiter": 4000, "maxls": 50},
        )
        lam_dual = np.maximum(0.0, np.asarray(dual_res.x, dtype=float))
        u_dual = u_nom + W_inv @ (C_all.T @ lam_dual)

        # Also solve primal SLSQP for independent cross-check & active-set polish
        def primal_obj(u: np.ndarray) -> float:
            d = u - u_nom
            return float(0.5 * (d @ (W @ d)))

        def primal_jac(u: np.ndarray) -> np.ndarray:
            return W @ (u - u_nom)

        slsqp_bounds = [
            (float(u_min[i]) if u_min is not None else None, float(u_max[i]) if u_max is not None else None)
            for i in range(m)
        ]
        slsqp_res = sp_optimize.minimize(
            primal_obj,
            u_feas_init,
            method="SLSQP",
            jac=primal_jac,
            bounds=slsqp_bounds,
            constraints=[{"type": "ineq", "fun": lambda u: C_all @ u - b_all, "jac": lambda _u: C_all}],
            options={"ftol": 1e-14, "maxiter": 500},
        )

        # Evaluate candidates and polish via active-set KKT equality solve
        def eval_candidate(u_c: np.ndarray, lam_c: np.ndarray) -> tuple[float, float, float]:
            primal_v = max(0.0, float(np.max(b_all - C_all @ u_c)))
            stat_v = float(sp_linalg.norm(W @ (u_c - u_nom) - C_all.T @ lam_c, np.inf))
            comp_v = float(np.max(np.abs(lam_c * np.maximum(0.0, C_all @ u_c - b_all))))
            return max(primal_v, stat_v, comp_v), primal_v, primal_obj(u_c)

        kkt_d, pv_d, _ = eval_candidate(u_dual, lam_dual)
        u_opt, lam_opt, kkt_res = u_dual, lam_dual, kkt_d
        solver_used = "dual_lbfgsb_kkt"

        # Active-set KKT linear-system polish using active set of best primal candidate
        u_ref_cand = np.asarray(slsqp_res.x, dtype=float) if slsqp_res.success else u_dual
        for cand_u in (u_dual, u_ref_cand):
            slacks = C_all @ cand_u - b_all
            act = np.flatnonzero(slacks <= 1e-7)
            if act.size > 0:
                C_a = C_all[act]
                # Keep linearly independent active rows via QR pivoting
                _, r_qr, piv = sp_linalg.qr(C_a.T, pivoting=True)
                diag_r = np.abs(np.diag(r_qr)) if r_qr.size > 0 else np.array([])
                if diag_r.size > 0 and diag_r[0] > 1e-12:
                    rank_a = int(np.sum(diag_r > 1e-10 * diag_r[0]))
                    indep_idx = act[piv[:rank_a]]
                    C_i = C_all[indep_idx]
                    b_i = b_all[indep_idx]
                    M_i = C_i @ W_inv @ C_i.T
                    try:
                        lam_i = sp_linalg.solve(0.5 * (M_i + M_i.T), b_i - C_i @ u_nom, assume_a="pos")
                        if np.all(lam_i >= -1e-11):
                            lam_i = np.maximum(0.0, lam_i)
                            u_p = u_nom + W_inv @ (C_i.T @ lam_i)
                            lam_full = np.zeros(n_con, dtype=float)
                            lam_full[indep_idx] = lam_i
                            kkt_p, pv_p, _ = eval_candidate(u_p, lam_full)
                            if pv_p <= 1e-10 and kkt_p < kkt_res:
                                u_opt, lam_opt, kkt_res = u_p, lam_full, kkt_p
                                solver_used = "active_set_kkt_polish"
                    except sp_linalg.LinAlgError:
                        pass

        # Fallback if SLSQP achieved smaller primal violation when dual struggled
        if slsqp_res.success:
            u_s = np.asarray(slsqp_res.x, dtype=float)
            pv_s = max(0.0, float(np.max(b_all - C_all @ u_s)))
            pv_cur = max(0.0, float(np.max(b_all - C_all @ u_opt)))
            if pv_s + 1e-9 < pv_cur:
                u_opt = u_s
                solver_used = "primal_slsqp"
                kkt_res = max(pv_s, kkt_res)
        feasible = True

    cbf_margins_opt = (G_cbf @ u_opt - d_cbf).tolist()
    min_cbf_margin = float(min(cbf_margins_opt))
    box_viol = 0.0
    if u_min is not None:
        box_viol = max(box_viol, float(np.max(np.maximum(0.0, u_min - u_opt))))
    if u_max is not None:
        box_viol = max(box_viol, float(np.max(np.maximum(0.0, u_opt - u_max))))

    delta_u = u_opt - u_nom
    intervention_l2 = float(sp_linalg.norm(delta_u))
    qp_obj_val = float(0.5 * (delta_u @ (W @ delta_u)))
    safety_ok = bool(feasible and min_cbf_margin >= -1e-9 and box_viol <= 1e-9)

    return {
        "ok": True,
        "mode": "lyapunov_and_cbf_safety",
        "op": "cbf_qp",
        "input_dim": m,
        "num_barriers": n_cbf,
        "feasible": feasible,
        "solver": solver_used,
        "u_nom": u_nom.tolist(),
        "u_safe": u_opt.tolist(),
        "intervention_delta_u": delta_u.tolist(),
        "intervention_l2_norm": intervention_l2,
        "intervention_active": bool(intervention_l2 > 1e-12),
        "qp_objective": qp_obj_val,
        "sq_deviation_norm": float(delta_u @ delta_u),
        "dual_multipliers": lam_opt.tolist(),
        "nominal_cbf_margins": nom_cbf_margins,
        "safe_cbf_margins": cbf_margins_opt,
        "min_safe_cbf_margin": min_cbf_margin,
        "box_violation": box_viol,
        "kkt_residual": kkt_res,
        "barriers_evaluated": barrier_meta,
        "safety_certified": safety_ok,
        "verified": bool(safety_ok and kkt_res < 1e-7),
    }


def solve_lyapunov_and_cbf_safety(params: dict[str, Any]) -> dict[str, Any]:
    raw_op = params.get("op")
    if raw_op is None:
        has_lyap = "A" in params
        has_cbf = any(k in params for k in ("u_nom", "barriers", "Lf_h", "Lg_h", "h"))
        if has_lyap and has_cbf:
            op = "both"
        elif has_cbf:
            op = "cbf_qp"
        else:
            op = "lyapunov"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("lyapunov", "lyap", "stability"):
        return _solve_lyapunov_cert(params)
    if op in ("cbf_qp", "cbf", "safety_filter"):
        return _solve_cbf_qp(params)
    if op == "both":
        lyap_params = params.get("lyapunov", params)
        cbf_params = params.get("cbf", params)
        if not isinstance(lyap_params, dict) or not isinstance(cbf_params, dict):
            return _fail("Sub-configs 'lyapunov' and 'cbf' must be dicts")
        lyap_res = _solve_lyapunov_cert(lyap_params)
        if not lyap_res.get("ok"):
            return lyap_res
        cbf_res = _solve_cbf_qp(cbf_params)
        if not cbf_res.get("ok"):
            return cbf_res
        return {
            "ok": True,
            "mode": "lyapunov_and_cbf_safety",
            "op": "both",
            "lyapunov": lyap_res,
            "cbf_qp": cbf_res,
            "verified": bool(lyap_res.get("verified") and cbf_res.get("verified")),
        }
    return _fail(f"Unknown lyapunov_and_cbf_safety op '{op}'; expected 'lyapunov', 'cbf_qp', or 'both'")


# ===========================================================================
# MODE 5: `bode_nyquist_and_routh`
# ===========================================================================
def _strip_leading_zeros(poly: np.ndarray, tol: float = 1e-15) -> np.ndarray:
    idx = 0
    while idx < poly.size - 1 and abs(float(poly[idx])) <= tol:
        idx += 1
    return poly[idx:].copy()


def _routh_table_build(coeffs_desc: np.ndarray, eps_val: float | None = None) -> tuple[list[list[float]], list[str], int | None]:
    """Construct Routh array for polynomial with nonzero constant term and leading coeff > 0."""
    deg = coeffs_desc.size - 1
    scale = max(1.0, float(np.max(np.abs(coeffs_desc))))
    tol = 1e-12 * scale
    cols = (deg + 2) // 2
    rows: list[np.ndarray] = [np.zeros(cols, dtype=float) for _ in range(deg + 1)]

    r0 = coeffs_desc[0::2]
    r1 = coeffs_desc[1::2]
    rows[0][: r0.size] = r0
    rows[1][: r1.size] = r1

    special_cases: list[str] = []
    aux_row_idx: int | None = None

    for i in range(1, deg + 1):
        # Handle row i before computing row i+1 (for i <= deg - 1)
        if i <= deg:
            row_cur = rows[i]
            all_zero = bool(np.all(np.abs(row_cur) <= tol))
            if all_zero:
                # Special Case 2: entire row of zeros -> derivative of auxiliary polynomial from row i-1
                aux_deg = deg - (i - 1)
                aux_row = rows[i - 1]
                deriv_row = np.zeros(cols, dtype=float)
                for j in range(cols):
                    power = aux_deg - 2 * j
                    if power > 0:
                        deriv_row[j] = float(aux_row[j]) * float(power)
                rows[i] = deriv_row
                if aux_row_idx is None:
                    aux_row_idx = i - 1
                special_cases.append(f"case2_auxiliary_poly_at_row_{i}_deg_{aux_deg}")
            elif abs(float(row_cur[0])) <= tol:
                # Special Case 1: zero in first column with nonzero remaining entries
                eps = 1e-7 * scale if eps_val is None else eps_val
                rows[i][0] = eps
                special_cases.append(f"case1_zero_first_col_at_row_{i}")

        if i < deg:
            pivot = float(rows[i][0])
            if abs(pivot) <= 1e-30:
                pivot = 1e-9 * scale
                rows[i][0] = pivot
            nxt = np.zeros(cols, dtype=float)
            for j in range(cols - 1):
                nxt[j] = (pivot * float(rows[i - 1][j + 1]) - float(rows[i - 1][0]) * float(rows[i][j + 1])) / pivot
            rows[i + 1] = nxt

    return [r.tolist() for r in rows], special_cases, aux_row_idx


def _count_sign_changes(first_col: list[float], tol: float = 1e-13) -> int:
    signs = [1 if v > tol else (-1 if v < -tol else 0) for v in first_col]
    nz = [s for s in signs if s != 0]
    changes = 0
    for a, b in zip(nz, nz[1:]):
        if a * b < 0:
            changes += 1
    return changes


def _compute_routh_hurwitz(poly_desc: np.ndarray) -> dict[str, Any]:
    """Exact Routh-Hurwitz stability analysis with Case 1 & Case 2 handling and root cross-check."""
    p = _strip_leading_zeros(poly_desc)
    if p.size == 0 or np.all(np.abs(p) <= 1e-15):
        raise ValueError("Polynomial cannot be identically zero")

    normalized_sign = False
    if float(p[0]) < 0.0:
        p = -p
        normalized_sign = True

    deg = p.size - 1
    if deg == 0:
        return {
            "polynomial": p.tolist(),
            "degree": 0,
            "normalized_sign": normalized_sign,
            "routh_array": [[float(p[0])]],
            "first_column": [float(p[0])],
            "rhp_pole_count": 0,
            "jw_axis_pole_count": 0,
            "lhp_pole_count": 0,
            "is_hurwitz_stable": True,
            "special_cases": [],
            "roots": [],
            "routh_matches_roots": True,
        }

    # Exact roots for independent cross-check (backward-error test separates true/repeated jw roots)
    roots = np.roots(p)
    root_scale = max(1.0, float(np.max(np.abs(roots))))
    jw_tol = 1e-8 * root_scale
    abs_p = np.abs(p)
    roots_rhp = 0
    roots_lhp = 0
    roots_jw = 0
    for r in roots:
        re_r = float(np.real(r))
        im_r = float(np.imag(r))
        is_jw = abs(re_r) <= jw_tol
        if not is_jw and abs(re_r) <= 1e-4 * root_scale:
            s_jw = 1j * im_r
            val_jw = abs(complex(np.polyval(p, s_jw)))
            poly_scale = float(np.polyval(abs_p, abs(im_r)))
            if val_jw <= 1e-11 * max(1.0, poly_scale):
                is_jw = True
        if is_jw:
            roots_jw += 1
        elif re_r > 0.0:
            roots_rhp += 1
        else:
            roots_lhp += 1

    # Factor out exact roots at s = 0 (trailing zeros)
    origin_mult = 0
    while origin_mult < deg and abs(float(p[-(origin_mult + 1)])) <= 1e-15 * max(1.0, float(np.max(np.abs(p)))):
        origin_mult += 1
    p_nz = p[: p.size - origin_mult] if origin_mult > 0 else p

    if p_nz.size == 1:
        return {
            "polynomial": p.tolist(),
            "degree": deg,
            "normalized_sign": normalized_sign,
            "routh_array": [[float(p_nz[0])]],
            "first_column": [float(p_nz[0])],
            "rhp_pole_count": 0,
            "jw_axis_pole_count": origin_mult,
            "lhp_pole_count": 0,
            "is_hurwitz_stable": False,
            "special_cases": [f"origin_root_multiplicity_{origin_mult}"],
            "roots": _format_eigs(roots, sort_by="real"),
            "routh_matches_roots": (roots_rhp == 0),
        }

    table, special_cases, aux_idx = _routh_table_build(p_nz)
    if origin_mult > 0:
        special_cases.insert(0, f"origin_root_multiplicity_{origin_mult}")
    first_col = [row[0] for row in table]
    routh_rhp = _count_sign_changes(first_col)

    # If Case 1 occurred, cross-check via reversed polynomial s^d P(1/s) (exact RHP count invariance!)
    has_case1 = any(sc.startswith("case1_") for sc in special_cases)
    if has_case1:
        p_rev = p_nz[::-1].copy()
        if float(p_rev[0]) < 0.0:
            p_rev = -p_rev
        rev_table, rev_cases, rev_aux = _routh_table_build(p_rev)
        rev_has_case1 = any(sc.startswith("case1_") for sc in rev_cases)
        if not rev_has_case1:
            routh_rhp = _count_sign_changes([row[0] for row in rev_table])
            special_cases.append("case1_resolved_via_reversed_polynomial")
            aux_idx = rev_aux
            table = rev_table
            first_col = [row[0] for row in rev_table]
        else:
            # Verify epsilon-limit consistency with two tiny positive epsilons
            t_small, _, _ = _routh_table_build(p_nz, eps_val=1e-9 * max(1.0, float(np.max(np.abs(p_nz)))))
            routh_rhp = _count_sign_changes([row[0] for row in t_small])

    # Determine jw-axis vs LHP counts from auxiliary subtable when Case 2 happened
    if aux_idx is not None:
        aux_deg = (p_nz.size - 1) - aux_idx
        aux_rhp = _count_sign_changes(first_col[aux_idx:])
        # Even polynomial roots are symmetric across jw-axis: aux_rhp in RHP, aux_rhp in LHP, rest on jw-axis
        jw_from_aux = max(0, aux_deg - 2 * aux_rhp)
        jw_count = origin_mult + jw_from_aux
    else:
        jw_count = origin_mult
    lhp_count = max(0, deg - routh_rhp - jw_count)

    is_hurwitz = bool(routh_rhp == 0 and jw_count == 0 and roots_rhp == 0 and roots_jw == 0)
    return {
        "polynomial": p.tolist(),
        "degree": deg,
        "normalized_sign": normalized_sign,
        "routh_array": table,
        "first_column": first_col,
        "rhp_pole_count": int(routh_rhp),
        "jw_axis_pole_count": int(jw_count),
        "lhp_pole_count": int(lhp_count),
        "roots_rhp_count": roots_rhp,
        "roots_jw_axis_count": roots_jw,
        "roots_lhp_count": roots_lhp,
        "is_hurwitz_stable": is_hurwitz,
        "special_cases": special_cases,
        "roots": _format_eigs(roots, sort_by="real"),
        "routh_matches_roots": bool(routh_rhp == roots_rhp),
    }


def _poly_even_odd_u(poly_desc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Given P(s) descending, return (E(u), O(u)) ascending in u = w^2 so P(jw) = E(u) + j*w*O(u)."""
    asc = poly_desc[::-1]
    e_coeffs = [float(asc[2 * r]) * ((-1.0) ** r) for r in range((asc.size + 1) // 2)]
    o_coeffs = [float(asc[2 * r + 1]) * ((-1.0) ** r) for r in range(asc.size // 2)]
    E = np.asarray(e_coeffs if e_coeffs else [0.0], dtype=float)
    O = np.asarray(o_coeffs if o_coeffs else [0.0], dtype=float)
    return E, O


def _poly_add_asc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = max(a.size, b.size)
    out = np.zeros(n, dtype=float)
    out[: a.size] += a
    out[: b.size] += b
    return out


def _poly_mul_asc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.convolve(a, b)


def _poly_deriv_asc(a: np.ndarray) -> np.ndarray:
    if a.size <= 1:
        return np.array([0.0], dtype=float)
    return np.asarray([float(a[k]) * float(k) for k in range(1, a.size)], dtype=float)


def _poly_mod_sq_u(poly_desc: np.ndarray) -> np.ndarray:
    """Return ascending coefficients of |P(jw)|^2 = E(u)^2 + u * O(u)^2 as a polynomial in u = w^2."""
    E, O = _poly_even_odd_u(poly_desc)
    E2 = _poly_mul_asc(E, E)
    uO2 = np.concatenate([[0.0], _poly_mul_asc(O, O)])
    return _poly_add_asc(E2, uO2)


def _positive_real_roots_from_asc(poly_asc: np.ndarray) -> list[float]:
    """Return sorted unique positive real roots of polynomial given in ascending powers."""
    desc = _strip_leading_zeros(poly_asc[::-1])
    if desc.size <= 1:
        return []
    roots = np.roots(desc)
    pos: list[float] = []
    for r in roots:
        if abs(float(np.imag(r))) <= 1e-6 * max(1.0, float(abs(r))) and float(np.real(r)) > 1e-15:
            pos.append(float(np.real(r)))
    pos.sort()
    dedup: list[float] = []
    for v in pos:
        if not dedup or abs(v - dedup[-1]) > 1e-8 * max(1.0, v):
            dedup.append(v)
    return dedup


def _eval_tf_jw(num: np.ndarray, den: np.ndarray, w: float | np.ndarray) -> np.ndarray | complex:
    s = 1j * w
    return np.polyval(num, s) / np.polyval(den, s)


def _low_freq_phase_deg(num: np.ndarray, den: np.ndarray) -> float:
    """Exact analytical phase of G(jw) as w -> 0^+ in degrees."""
    n_asc = num[::-1]
    d_asc = den[::-1]
    kn = 0
    while kn < n_asc.size and abs(float(n_asc[kn])) <= 1e-15:
        kn += 1
    kd = 0
    while kd < d_asc.size and abs(float(d_asc[kd])) <= 1e-15:
        kd += 1
    if kn >= n_asc.size:
        return 0.0
    ratio = float(n_asc[kn]) / float(d_asc[kd])
    base = 0.0 if ratio > 0.0 else -180.0
    return base + 90.0 * float(kn - kd)


def _unwrapped_phase_at_freq(
    num: np.ndarray, den: np.ndarray, w_target: float, w_lo_anchor: float
) -> float:
    """Compute exact unwrapped phase (deg) at w_target anchored at analytical w -> 0^+ limit."""
    w_start = min(w_lo_anchor, max(1e-8, w_target * 1e-4))
    if w_target <= w_start:
        w_start = w_target * 0.1
    grid = np.geomspace(w_start, w_target, 400)
    vals = np.polyval(num, 1j * grid) / np.polyval(den, 1j * grid)
    phases = np.unwrap(np.angle(vals))
    deg_vals = np.degrees(phases)
    anchor_deg = _low_freq_phase_deg(num, den)
    # Shift by exact multiple of 360 so low-freq point matches analytical phase
    shift = round((anchor_deg - float(deg_vals[0])) / 360.0) * 360.0
    return float(deg_vals[-1] + shift)


def solve_bode_nyquist_and_routh(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Routh-Hurwitz stability, Bode sweep, Gain/Phase margins, Nyquist M_s, and H_inf peak."""
    # Allow pure Routh-Hurwitz mode when `poly` is passed without num/den
    if params.get("poly") is not None and params.get("num") is None and params.get("den") is None:
        poly = _as_vector(params["poly"], "poly", max_len=MAX_POLY_DEGREE + 1)
        if np.all(np.abs(poly) <= 1e-15):
            return _fail("Polynomial 'poly' cannot be identically zero")
        routh = _compute_routh_hurwitz(poly)
        return {
            "ok": True,
            "mode": "bode_nyquist_and_routh",
            "op": "routh_only",
            "routh_hurwitz": routh,
            "rhp_pole_count": routh["rhp_pole_count"],
            "is_hurwitz_stable": routh["is_hurwitz_stable"],
            "verified": bool(routh["routh_matches_roots"]),
        }

    num_raw = _as_vector(params.get("num"), "num", max_len=MAX_POLY_DEGREE + 1)
    den_raw = _as_vector(params.get("den"), "den", max_len=MAX_POLY_DEGREE + 1)
    num = _strip_leading_zeros(num_raw)
    den = _strip_leading_zeros(den_raw)
    if np.all(np.abs(den) <= 1e-15):
        return _fail("Denominator polynomial 'den' cannot be identically zero")

    num_is_zero = bool(np.all(np.abs(num) <= 1e-15))
    deg_n = 0 if num_is_zero else (num.size - 1)
    deg_d = den.size - 1
    is_proper = bool(num_is_zero or deg_n <= deg_d)
    is_strictly_proper = bool(num_is_zero or deg_n < deg_d)

    # 1. Exact Routh-Hurwitz on open-loop D(s) and unity-feedback closed-loop D(s) + N(s)
    routh_ol = _compute_routh_hurwitz(den)
    # Closed-loop characteristic polynomial D(s) + N(s)
    max_len = max(den.size, num.size)
    cl_poly = np.zeros(max_len, dtype=float)
    cl_poly[max_len - den.size :] += den
    cl_poly[max_len - num.size :] += num
    if np.all(np.abs(cl_poly) <= 1e-15):
        routh_cl = None
    else:
        routh_cl = _compute_routh_hurwitz(cl_poly)

    # 2. Exact Gain & Phase Crossover Frequencies via polynomial roots in u = w^2
    P_N = _poly_mod_sq_u(num)
    P_D = _poly_mod_sq_u(den)
    E_N, O_N = _poly_even_odd_u(num)
    E_D, O_D = _poly_even_odd_u(den)

    # Characteristic frequency scale from nonzero poles & zeros
    nz_freqs: list[float] = []
    for r in np.roots(den):
        mag = float(abs(r))
        if mag > 1e-9:
            nz_freqs.append(mag)
    if not num_is_zero and deg_n > 0:
        for r in np.roots(num):
            mag = float(abs(r))
            if mag > 1e-9:
                nz_freqs.append(mag)
    w_anchor_lo = min(nz_freqs) * 1e-4 if nz_freqs else 1e-4

    # Gain crossovers: |N(jw)|^2 - |D(jw)|^2 = 0
    gain_crossovers: list[dict[str, float]] = []
    if not num_is_zero:
        Q_gc = _poly_add_asc(P_N, -P_D)
        for u_root in _positive_real_roots_from_asc(Q_gc):
            w_gc = math.sqrt(u_root)
            # Polish w_gc with Newton/Brent on |G(jw)| - 1 if away from pole
            if abs(np.polyval(den, 1j * w_gc)) <= 1e-12:
                continue
            try:
                lo_b = w_gc * (1.0 - 1e-4)
                hi_b = w_gc * (1.0 + 1e-4)
                f_lo = abs(_eval_tf_jw(num, den, lo_b)) - 1.0
                f_hi = abs(_eval_tf_jw(num, den, hi_b)) - 1.0
                if math.isfinite(f_lo) and math.isfinite(f_hi) and f_lo * f_hi < 0.0:
                    w_gc = float(
                        sp_optimize.brentq(
                            lambda w: float(abs(_eval_tf_jw(num, den, w)) - 1.0),
                            lo_b,
                            hi_b,
                            xtol=1e-14,
                            rtol=1e-14,
                        )
                    )
            except Exception:
                pass
            g_val = complex(_eval_tf_jw(num, den, w_gc))
            if abs(abs(g_val) - 1.0) > 1e-5:
                continue
            phase_unwrapped = _unwrapped_phase_at_freq(num, den, w_gc, w_anchor_lo)
            phase_wrapped = float(math.degrees(math.atan2(g_val.imag, g_val.real)))
            # Phase margin relative to -180 deg (using nearest odd multiple -180 for standard systems)
            pm_deg = 180.0 + phase_unwrapped
            gain_crossovers.append(
                {
                    "w_gc_rad_s": w_gc,
                    "mag_linear": abs(g_val),
                    "phase_deg_wrapped": phase_wrapped,
                    "phase_deg_unwrapped": phase_unwrapped,
                    "phase_margin_deg": pm_deg,
                }
            )

    # Phase crossovers: Im(N(jw) D(-jw)) = w * (O_N(u) E_D(u) - E_N(u) O_D(u)) = 0, with Re < 0
    phase_crossovers: list[dict[str, float]] = []
    if not num_is_zero:
        Q_pc = _poly_add_asc(_poly_mul_asc(O_N, E_D), -_poly_mul_asc(E_N, O_D))
        for u_root in _positive_real_roots_from_asc(Q_pc):
            w_pc = math.sqrt(u_root)
            d_val = complex(np.polyval(den, 1j * w_pc))
            if abs(d_val) <= 1e-12:
                continue
            try:
                lo_b = w_pc * (1.0 - 1e-4)
                hi_b = w_pc * (1.0 + 1e-4)
                f_lo = complex(_eval_tf_jw(num, den, lo_b)).imag
                f_hi = complex(_eval_tf_jw(num, den, hi_b)).imag
                if math.isfinite(f_lo) and math.isfinite(f_hi) and f_lo * f_hi < 0.0:
                    w_pc = float(
                        sp_optimize.brentq(
                            lambda w: float(complex(_eval_tf_jw(num, den, w)).imag),
                            lo_b,
                            hi_b,
                            xtol=1e-14,
                            rtol=1e-14,
                        )
                    )
            except Exception:
                pass
            g_val = complex(_eval_tf_jw(num, den, w_pc))
            if g_val.real < -1e-12 and abs(g_val.imag) <= 1e-6 * max(1.0, abs(g_val.real)):
                mag = abs(g_val)
                gm_lin = 1.0 / mag
                gm_db = 20.0 * math.log10(gm_lin)
                phase_crossovers.append(
                    {
                        "w_pc_rad_s": w_pc,
                        "real_crossing": g_val.real,
                        "mag_linear": mag,
                        "gain_margin_linear": gm_lin,
                        "gain_margin_db": gm_db,
                    }
                )

    # Primary margins: pick most restrictive (smallest gain_margin_linear / smallest |phase_margin_deg|)
    if phase_crossovers:
        crit_pc = min(phase_crossovers, key=lambda c: c["gain_margin_linear"])
        gm_inf = False
        gm_lin_out: float | None = crit_pc["gain_margin_linear"]
        gm_db_out: float | None = crit_pc["gain_margin_db"]
        w_pc_out: float | None = crit_pc["w_pc_rad_s"]
    else:
        gm_inf = True
        gm_lin_out = None
        gm_db_out = None
        w_pc_out = None

    if gain_crossovers:
        crit_gc = min(gain_crossovers, key=lambda c: c["phase_margin_deg"])
        pm_inf = False
        pm_deg_out: float | None = crit_gc["phase_margin_deg"]
        w_gc_out: float | None = crit_gc["w_gc_rad_s"]
    else:
        pm_inf = True
        pm_deg_out = None
        w_gc_out = None

    # 3. Exact H_inf / L_inf Peak Magnitude via derivative polynomial P_N'(u) P_D(u) - P_N(u) P_D'(u) = 0
    has_jw_pole = bool(routh_ol["roots_jw_axis_count"] > 0)
    is_rh_inf_stable = bool(is_proper and routh_ol["is_hurwitz_stable"])
    linf_is_infinite = bool((not is_proper) or (has_jw_pole and not num_is_zero))
    linf_peak: float | None = None
    linf_peak_db: float | None = None
    linf_peak_w: float | None = None

    if num_is_zero:
        linf_is_infinite = False
        linf_peak = 0.0
        linf_peak_db = None
        linf_peak_w = 0.0
    elif not linf_is_infinite:
        cand_w: list[float] = [0.0]
        crit_poly = _poly_add_asc(
            _poly_mul_asc(_poly_deriv_asc(P_N), P_D),
            -_poly_mul_asc(P_N, _poly_deriv_asc(P_D)),
        )
        for u_r in _positive_real_roots_from_asc(crit_poly):
            cand_w.append(math.sqrt(u_r))
        best_mag = -1.0
        best_w = 0.0
        for w_c in cand_w:
            d_c = complex(np.polyval(den, 1j * w_c))
            if abs(d_c) <= 1e-13:
                continue
            m_c = float(abs(np.polyval(num, 1j * w_c) / d_c))
            if m_c > best_mag:
                best_mag = m_c
                best_w = w_c
        # Check w -> inf feedthrough if bi-proper (deg_n == deg_d)
        if deg_n == deg_d:
            hf_mag = abs(float(num[0]) / float(den[0]))
            if hf_mag > best_mag:
                best_mag = hf_mag
                best_w = float("inf")
        # Fine polish if finite interior peak
        if math.isfinite(best_w) and best_w > 0.0:
            try:
                opt_p = sp_optimize.minimize_scalar(
                    lambda w: -float(abs(_eval_tf_jw(num, den, w))),
                    bounds=(best_w * 0.99, best_w * 1.01),
                    method="bounded",
                    options={"xatol": 1e-13},
                )
                if opt_p.success and (-float(opt_p.fun)) > best_mag:
                    best_mag = -float(opt_p.fun)
                    best_w = float(opt_p.x)
            except Exception:
                pass
        linf_peak = float(best_mag)
        linf_peak_db = float(20.0 * math.log10(best_mag)) if best_mag > 0.0 else None
        linf_peak_w = best_w if math.isfinite(best_w) else None

    h_inf_norm = linf_peak if (is_rh_inf_stable and not linf_is_infinite) else None
    h_inf_norm_db = linf_peak_db if (is_rh_inf_stable and not linf_is_infinite) else None

    # 4. Bode Frequency Sweep & Nyquist distance to -1 (modulus margin / sensitivity peak M_s)
    key_freqs = list(nz_freqs)
    if w_gc_out is not None:
        key_freqs.append(w_gc_out)
    if w_pc_out is not None:
        key_freqs.append(w_pc_out)
    if linf_peak_w is not None and linf_peak_w > 0.0:
        key_freqs.append(linf_peak_w)

    default_w_min = max(1e-4, min(key_freqs) * 1e-2) if key_freqs else 1e-2
    default_w_max = min(1e6, max(key_freqs) * 1e2) if key_freqs else 1e2
    if default_w_max <= default_w_min * 10.0:
        default_w_max = default_w_min * 100.0

    w_min = _as_float(params.get("w_min"), "w_min", default=default_w_min, min_val=1e-9, max_val=1e9, strict_min=True)
    w_max = _as_float(params.get("w_max"), "w_max", default=default_w_max, min_val=w_min, max_val=1e12, strict_min=True)
    num_points = _as_int(params.get("num_points"), "num_points", default=201, min_val=5, max_val=MAX_BODE_POINTS)

    w_grid = np.geomspace(w_min, w_max, num_points)
    den_jw = np.polyval(den, 1j * w_grid)
    num_jw = np.polyval(num, 1j * w_grid)
    # Guard any grid point landing directly on a jw-axis pole by tiny offset
    pole_mask = np.abs(den_jw) <= 1e-13
    if np.any(pole_mask):
        w_grid_safe = w_grid.copy()
        w_grid_safe[pole_mask] *= 1.0 + 1e-7
        den_jw = np.polyval(den, 1j * w_grid_safe)
        num_jw = np.polyval(num, 1j * w_grid_safe)
    g_jw = num_jw / den_jw

    mag_lin = np.abs(g_jw)
    mag_db = [float(20.0 * math.log10(m)) if m > 1e-300 else -600.0 for m in mag_lin]
    phase_wrapped_arr = np.degrees(np.angle(g_jw))
    phase_unwrapped_arr = np.degrees(np.unwrap(np.angle(g_jw)))
    if not num_is_zero:
        anchor_0 = _unwrapped_phase_at_freq(num, den, float(w_grid[0]), w_anchor_lo)
        shift0 = round((anchor_0 - float(phase_unwrapped_arr[0])) / 360.0) * 360.0
        phase_unwrapped_arr = phase_unwrapped_arr + shift0

    sweep_peak_idx = int(np.argmax(mag_lin))
    sweep_peak_mag = float(mag_lin[sweep_peak_idx])
    sweep_peak_w = float(w_grid[sweep_peak_idx])

    # Nyquist minimum distance to -1 (modulus margin) and Sensitivity peak M_s = 1 / min|1 + G(jw)|
    dist_to_m1 = np.abs(1.0 + g_jw)
    min_dist_m1 = float(np.min(dist_to_m1))
    min_dist_w = float(w_grid[int(np.argmin(dist_to_m1))])
    # Refine modulus margin via exact polynomial critical points of |D+N|^2 / |D|^2
    if routh_cl is not None:
        P_cl = _poly_mod_sq_u(cl_poly)
        crit_s = _poly_add_asc(
            _poly_mul_asc(_poly_deriv_asc(P_cl), P_D),
            -_poly_mul_asc(P_cl, _poly_deriv_asc(P_D)),
        )
        for u_r in [0.0] + _positive_real_roots_from_asc(crit_s):
            w_c = math.sqrt(u_r)
            d_c = complex(np.polyval(den, 1j * w_c))
            if abs(d_c) <= 1e-13:
                continue
            dist_c = float(abs(np.polyval(cl_poly, 1j * w_c) / d_c))
            if dist_c < min_dist_m1:
                min_dist_m1 = dist_c
                min_dist_w = w_c

    sensitivity_peak_ms = float(1.0 / min_dist_m1) if min_dist_m1 > 1e-12 else None
    nyquist_cw_encirclements = (
        int(routh_cl["rhp_pole_count"] - routh_ol["rhp_pole_count"]) if routh_cl is not None else None
    )

    routh_verified = bool(
        routh_ol["routh_matches_roots"] and (routh_cl is None or routh_cl["routh_matches_roots"])
    )

    return {
        "ok": True,
        "mode": "bode_nyquist_and_routh",
        "op": "full_analysis",
        "num": num.tolist(),
        "den": den.tolist(),
        "is_proper": is_proper,
        "is_strictly_proper": is_strictly_proper,
        "open_loop_routh": routh_ol,
        "closed_loop_routh": routh_cl,
        "open_loop_rhp_pole_count": routh_ol["rhp_pole_count"],
        "closed_loop_rhp_pole_count": routh_cl["rhp_pole_count"] if routh_cl is not None else None,
        "open_loop_hurwitz_stable": routh_ol["is_hurwitz_stable"],
        "closed_loop_hurwitz_stable": routh_cl["is_hurwitz_stable"] if routh_cl is not None else False,
        "gain_margin_is_infinite": gm_inf,
        "gain_margin_linear": gm_lin_out,
        "gain_margin_db": gm_db_out,
        "phase_crossover_rad_s": w_pc_out,
        "phase_crossovers": phase_crossovers,
        "phase_margin_is_infinite": pm_inf,
        "phase_margin_deg": pm_deg_out,
        "gain_crossover_rad_s": w_gc_out,
        "gain_crossovers": gain_crossovers,
        "is_rh_inf_stable": is_rh_inf_stable,
        "h_inf_norm_is_infinite": linf_is_infinite,
        "h_inf_norm": h_inf_norm,
        "h_inf_norm_db": h_inf_norm_db,
        "linf_peak_magnitude": linf_peak,
        "linf_peak_magnitude_db": linf_peak_db,
        "linf_peak_freq_rad_s": linf_peak_w,
        "nyquist": {
            "min_distance_to_minus_one": min_dist_m1,
            "min_distance_freq_rad_s": min_dist_w,
            "sensitivity_peak_Ms": sensitivity_peak_ms,
            "cw_encirclements_of_minus_one": nyquist_cw_encirclements,
            "negative_real_axis_crossings": phase_crossovers,
        },
        "bode_sweep": {
            "w_min": w_min,
            "w_max": w_max,
            "num_points": num_points,
            "sweep_peak_magnitude": sweep_peak_mag,
            "sweep_peak_freq_rad_s": sweep_peak_w,
            "w_rad_s": w_grid.tolist(),
            "mag_linear": mag_lin.tolist(),
            "mag_db": mag_db,
            "phase_deg_wrapped": phase_wrapped_arr.tolist(),
            "phase_deg_unwrapped": phase_unwrapped_arr.tolist(),
            "nyquist_real": np.real(g_jw).tolist(),
            "nyquist_imag": np.imag(g_jw).tolist(),
        },
        "verified": routh_verified,
    }


# ===========================================================================
# Unified Fail-Closed Dispatchers & Aliases
# ===========================================================================
def tool_optimal_control_and_mpc_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "lqr_riccati_and_stability":
            return _finalize_result(solve_lqr_riccati_and_stability(params))
        if m == "kalman_and_ekf_filter":
            return _finalize_result(solve_kalman_and_ekf_filter(params))
        if m == "constrained_mpc_qp":
            return _finalize_result(solve_constrained_mpc_qp(params))
        if m == "lyapunov_and_cbf_safety":
            return _finalize_result(solve_lyapunov_and_cbf_safety(params))
        if m == "bode_nyquist_and_routh":
            return _finalize_result(solve_bode_nyquist_and_routh(params))
        return _fail(
            f"Unknown optimal_control_and_mpc_oracle mode '{m}'; expected one of: "
            "lqr_riccati_and_stability, kalman_and_ekf_filter, constrained_mpc_qp, "
            "lyapunov_and_cbf_safety, bode_nyquist_and_routh"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_optimal_control_and_mpc_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_optimal_control_and_mpc_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_optimal_control_and_mpc_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 5 control/estimation modes."""
    care = tool_optimal_control_and_mpc_oracle(
        "lqr_riccati_and_stability",
        {
            "domain": "continuous",
            "A": [[0.0, 1.0], [0.0, 0.0]],
            "B": [[0.0], [1.0]],
            "Q": [[1.0, 0.0], [0.0, 1.0]],
            "R": [[1.0]],
            "x0": [1.0, 0.0],
        },
    )
    dare = tool_optimal_control_and_mpc_oracle(
        "lqr_riccati_and_stability",
        {
            "domain": "discrete",
            "A": [[1.0, 0.1], [0.0, 1.0]],
            "B": [[0.005], [0.1]],
            "Q": [[1.0, 0.0], [0.0, 0.1]],
            "R": [[0.1]],
        },
    )
    kf = tool_optimal_control_and_mpc_oracle(
        "kalman_and_ekf_filter",
        {
            "op": "linear_kalman",
            "F": [[1.0, 0.1], [0.0, 1.0]],
            "H": [[1.0, 0.0]],
            "Q": [[1e-4, 0.0], [0.0, 1e-3]],
            "R": [[0.05]],
            "x0": [0.0, 1.0],
            "P0": [[1.0, 0.0], [0.0, 1.0]],
            "measurements": [[0.1 * k] for k in range(1, 31)],
        },
    )
    mpc = tool_optimal_control_and_mpc_oracle(
        "constrained_mpc_qp",
        {
            "A": [[1.0, 0.1], [0.0, 1.0]],
            "B": [[0.005], [0.1]],
            "Q": [[2.0, 0.0], [0.0, 0.5]],
            "R": [[0.1]],
            "x0": [4.0, 0.0],
            "horizon": 15,
            "u_min": [-1.0],
            "u_max": [1.0],
            "sim_steps": 60,
        },
    )
    lyap_cbf = tool_optimal_control_and_mpc_oracle(
        "lyapunov_and_cbf_safety",
        {
            "op": "both",
            "lyapunov": {"domain": "continuous", "A": [[-2.0, 1.0], [0.0, -3.0]], "Q": [[1.0, 0.0], [0.0, 1.0]]},
            "cbf": {"u_nom": [5.0], "h": 0.2, "Lf_h": -1.0, "Lg_h": [-2.0], "alpha": 1.0},
        },
    )
    bode = tool_optimal_control_and_mpc_oracle(
        "bode_nyquist_and_routh",
        {"num": [2.0], "den": [1.0, 3.0, 2.0, 0.0]},
    )

    checks = {
        "care_riccati_verified": bool(care.get("ok") and care.get("riccati_verified") and care.get("riccati_residual_frobenius", 1.0) < 1e-12),
        "dare_riccati_verified": bool(dare.get("ok") and dare.get("riccati_verified") and dare.get("riccati_residual_frobenius", 1.0) < 1e-12),
        "kalman_joseph_and_ss": bool(kf.get("ok") and kf.get("covariances_psd_preserved") and kf.get("steady_state", {}).get("dare_verified")),
        "mpc_bounds_and_converged": bool(mpc.get("ok") and mpc.get("verified") and mpc.get("converged")),
        "lyapunov_and_cbf_verified": bool(lyap_cbf.get("ok") and lyap_cbf.get("verified")),
        "bode_routh_verified": bool(bode.get("ok") and bode.get("verified") and abs(bode.get("gain_margin_db", 0.0) - 20.0 * math.log10(3.0)) < 1e-9),
    }
    all_ok = all(checks.values())
    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "optimal_control_and_mpc_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "care_residual": care.get("riccati_residual_frobenius"),
                "dare_residual": dare.get("riccati_residual_frobenius"),
                "kf_gain_conv_err": kf.get("steady_state", {}).get("gain_convergence_error_frobenius"),
                "mpc_final_err": mpc.get("final_tracking_error_norm"),
                "mpc_max_kkt": mpc.get("max_kkt_residual"),
                "lyap_residual": lyap_cbf.get("lyapunov", {}).get("lyapunov_residual_frobenius"),
                "cbf_u_safe": lyap_cbf.get("cbf_qp", {}).get("u_safe"),
                "bode_gm_db": bode.get("gain_margin_db"),
                "bode_pm_deg": bode.get("phase_margin_deg"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="optimal_control_and_mpc_oracle",
        description="Tool #48: Optimal Control (LQR/MPC), Kalman/EKF Estimation & Lyapunov/CBF Safety Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 5 modes.")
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
        print(json.dumps(OPENAI_OPTIMAL_CONTROL_AND_MPC_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #48 Optimal Control & MPC Oracle DEMO] "
                f"CARE_res={s['care_residual']:.2e} | DARE_res={s['dare_residual']:.2e} | "
                f"KF_gainErr={s['kf_gain_conv_err']:.2e} | MPC_err={s['mpc_final_err']:.2e} "
                f"(KKT={s['mpc_max_kkt']:.2e}) | Lyap_res={s['lyap_residual']:.2e} | "
                f"CBF_u={s['cbf_u_safe']} | GM={s['bode_gm_db']:.2f}dB PM={s['bode_pm_deg']:.2f}deg | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_optimal_control_and_mpc_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
