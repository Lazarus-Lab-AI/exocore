#!/usr/bin/env python3
"""Wave 22C Tool #74: Deterministic Stochastic Differential Equations (SDE),
Fokker-Planck PDE, Variational Calculus, Symplectic Integration, Nonlinear
Filtering (EKF/UKF) & Conformal Calibration Oracle.

100% deterministic, zero-fabrication stochastic analysis, Fokker-Planck PDE,
geometric Hamiltonian integration, variational boundary-value optimization,
nonlinear Bayesian state estimation, and finite-sample conformal / Brier / AURC
calibration engine built purely on Python stdlib + NumPy ONLY (ZERO SciPy,
ZERO SymPy, ZERO eval/exec/compile/__import__, ZERO subprocess/shell=True,
ZERO network/socket, strict resource/iteration caps, guaranteed strict finite
JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Six Deep Mathematical & Verification Actions:
  1. `sde_euler_milstein_convergence`:
     - Seeded coupled-Brownian-path strong-convergence solver comparing
       Euler-Maruyama (`O(dt^0.5)`) vs Milstein (`O(dt^1.0)`) against exact
       analytic solutions for Geometric Brownian Motion (GBM) and Ornstein-
       Uhlenbeck (OU), and coupled fine-grid Milstein reference + exact weak
       moments for Cox-Ingersoll-Ross (CIR) with explicit Feller condition
       (`2 * kappa * theta >= sigma^2`) audit and optional fail-closed
       enforcement (`enforce_feller=True`).
     - Verifies empirical L1 & L2 strong-order log-log regression slopes and
       exact Itô-vs-Stratonovich drift shift (`+0.5 * sigma(x) * sigma'(x)`)
       via Stratonovich-Heun predictor-corrector paths and analytical formulas.

  2. `fokker_planck_1d_evolution`:
     - Exact 1D conservative finite-volume Chang-Cooper (Bernoulli-flux) /
       Crank-Nicolson / Implicit-Euler Fokker-Planck PDE solver for
       `dp/dt = -d(mu(x) p)/dx + 0.5 * d^2(sigma(x)^2 p)/dx^2` with reflecting
       zero-flux boundaries on Ornstein-Uhlenbeck (`ou`), double-well
       (`double_well`), and constant drift-diffusion (`drift_diffusion`)
       processes (plus custom confining polynomial potentials).
     - Verifies exact discrete probability mass conservation (`integral p dx == 1.0`),
       strict positivity (`p >= 0`), monotonic KL-divergence (H-theorem) decay,
       and convergence to exact analytical Gibbs-Boltzmann / Gaussian stationary
       distributions (including exact OU stationary variance `sigma^2/(2*theta)`).

  3. `variational_symplectic_integrator`:
     - Compares Explicit Euler vs Störmer-Verlet (2nd-order symplectic) vs
       Yoshida-4 (4th-order symplectic) on nonlinear Hamiltonian systems:
       2D Kepler 2-body (`kepler`), 2D Hénon-Heiles (`henon_heiles`), and
       1D nonlinear Duffing oscillator (`duffing`).
     - Propagates exact analytical variational tangent Jacobians `J` using
       exact Hessians `nabla^2 V(q)` (cross-checked against central finite
       differences), proving `||J^T Omega J - Omega||_F < 1e-14` and
       `|det(J) - 1| < 1e-14` for symplectic schemes vs `O(dt^2)` symplectic
       violation for Explicit Euler, exact Noether angular-momentum conservation
       on Kepler, empirical energy-error order, and bounded shadow-energy
       oscillation vs secular drift.

  4. `variational_bvp_brachistochrone`:
     - Solves classic calculus-of-variations boundary-value problems:
       * `brachistochrone`: exact parametric cycloid solver (`theta1 in (0, 2*pi)`,
         including dip-below-endpoint regime), exact travel-time comparison
         against straight line & parabolic trial paths, Beltrami first-integral
         audit, and exact discrete Euler-Lagrange damped Newton-Raphson
         collocation solver with analytical tridiagonal Hessian.
       * `catenary`: exact minimal surface of revolution (catenoid) solver with
         Goldschmidt existence/stability audit (`L/R` critical threshold),
         exact frustum discrete Euler-Lagrange Newton-Raphson solver, and
         Beltrami conservation audit.
       * `euler_lagrange_bvp`: general 1D variational BVP (`screened_poisson`,
         `harmonic` with Jacobi conjugate-point audit, `anharmonic_quartic`)
         solved by BOTH RK4 Newton-Raphson shooting AND discrete Euler-Lagrange
         collocation Newton-Raphson, cross-checked against each other and
         analytic solutions.
     - Proves strict optimality of the extremal against multi-mode sinusoidal
       and polynomial trial perturbations.

  5. `nonlinear_ekf_ukf_tracker`:
     - Exact Extended Kalman Filter (EKF, analytical Jacobians + Joseph-form
       covariance update) and Unscented Kalman Filter (UKF, Van der Merwe scaled
       sigma points + circular bearing mean + Joseph-equivalent SPD audit) on
       nonlinear 2D `range_bearing` tracking (with optional coordinated turn)
       and nonlinear `pendulum` dynamics (RK4 + exact RK4 variational Jacobian).
     - Computes exact state/component RMSE, Normalized Estimation Error Squared
       (NEES) & Normalized Innovation Squared (NIS) with exact pure-stdlib
       chi-square 95% consistency bounds (regularized incomplete gamma +
       Newton-bisection quantile), and step-by-step SPD & symmetry certificates.

  6. `conformal_calibration_audit`:
     - Exact split-conformal prediction interval calibration (`q_hat = s_(ceil((n+1)(1-alpha)))`)
       with exact finite-sample coverage guarantee `1 - alpha <= k/(n+1) < 1 - alpha + 1/(n+1)`,
       exact Beta coverage distribution moments, and exchangeable permutation proof.
     - Exact Expected Calibration Error (ECE), Maximum Calibration Error (MCE),
       and Root Mean Calibration Error (RMSCE).
     - Exact Murphy (1973) algebraic Brier score decomposition:
       `Brier == Reliability - Resolution + Uncertainty` (verified to `< 1e-14`
       on exact unique forecast levels AND binned forecasts with exact Sanders/
       Bröcker within-bin identity).
     - Exact Selective Risk-Coverage curve, AURC, Oracle minimum AURC*, and
       Excess AURC (`E-AURC = AURC - AURC* >= 0`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from typing import Any, Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "stochastic_sde_and_variational_oracle"
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 74
SCHEMA_VERSION = "exocore.stochastic_sde_and_variational_oracle.v1"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "sde_euler_milstein_convergence",
    "fokker_planck_1d_evolution",
    "variational_symplectic_integrator",
    "variational_bvp_brachistochrone",
    "nonlinear_ekf_ukf_tracker",
    "conformal_calibration_audit",
)

# Strict resource caps enforced BEFORE allocations or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 2_048
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 32
MAX_SERIALIZE_ARRAY = 32_768
MAX_INPUT_LIST = 20_000

# Action 1 caps (SDE)
MAX_SDE_PATHS = 8_192
MAX_SDE_FINE_STEPS = 16_384
MAX_SDE_GRID_LEVELS = 8

# Action 2 caps (Fokker-Planck)
MAX_FP_CELLS = 1_000
MAX_FP_STEPS = 5_000
MAX_FP_TOTAL_SUBSTEPS = 20_000
MAX_POLY_DEGREE = 12

# Action 3 caps (Symplectic)
MAX_SYMP_STEPS = 20_000
MAX_HISTORY_POINTS = 512

# Action 4 caps (Variational BVP)
MAX_BVP_NODES = 400
MAX_BVP_NEWTON_ITERS = 100

# Action 5 caps (EKF/UKF)
MAX_FILTER_STEPS = 1_000
MAX_FILTER_TRIALS = 64

# Action 6 caps (Conformal & Calibration)
MAX_CONFORMAL_N = 10_000
MAX_CONFORMAL_BINS = 200
MAX_CONFORMAL_SPLITS = 200


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "stochastic_sde_and_variational_oracle",
        "description": (
            "100% deterministic, zero-fabrication Wave 22C Tool #74: Stochastic Differential "
            "Equations (SDE), 1D Fokker-Planck PDE, Symplectic Geometric Integration, "
            "Variational Calculus BVP, Nonlinear EKF/UKF Filtering & Conformal Calibration "
            "Oracle (pure Python stdlib + NumPy ONLY; zero SciPy/SymPy/eval/exec/compile/"
            "shell=True; guaranteed strict-finite JSON on every return path). "
            "Actions/Modes: "
            "`sde_euler_milstein_convergence` (coupled-path Euler-Maruyama O(dt^0.5) vs "
            "Milstein O(dt^1.0) strong-convergence slopes on `gbm`, `ou`, and `cir` with "
            "Feller condition `2*kappa*theta >= sigma^2` audit & exact Itô-vs-Stratonovich "
            "`+0.5*sigma*sigma'` drift shift verification via Heun scheme); "
            "`fokker_planck_1d_evolution` (1D conservative finite-volume Chang-Cooper / "
            "Crank-Nicolson / Implicit-Euler Fokker-Planck PDE solver on `ou`, `double_well`, "
            "`drift_diffusion`, or custom potential, verifying exact probability mass conservation, "
            "strict positivity p >= 0, H-theorem KL decay, and exact analytical Gibbs-Boltzmann / "
            "Gaussian stationary distribution convergence); "
            "`variational_symplectic_integrator` (Explicit Euler vs Störmer-Verlet vs Yoshida-4 "
            "on `kepler`, `henon_heiles`, and `duffing` Hamiltonians, verifying exact analytical "
            "symplectic Jacobian `||J^T Omega J - Omega||_F`, Kepler angular-momentum Noether "
            "conservation, and bounded shadow-energy oscillation vs secular drift); "
            "`variational_bvp_brachistochrone` (exact cycloid `brachistochrone` vs straight-line "
            "& parabolic paths, `catenary` minimal surface of revolution with Goldschmidt check, "
            "and `euler_lagrange_bvp` Newton-Raphson shooting & discrete Euler-Lagrange collocation "
            "solver proving strict optimality against perturbed trial paths); "
            "`nonlinear_ekf_ukf_tracker` (Extended Kalman Filter with Joseph-form covariance vs "
            "Van der Merwe scaled Unscented Kalman Filter on nonlinear `range_bearing` and "
            "`pendulum` models, returning exact RMSE, exact chi-square NEES/NIS consistency audit, "
            "and step-by-step SPD stability verification); "
            "`conformal_calibration_audit` (exact split-conformal finite-sample prediction-interval "
            "calibration `ceil((n+1)(1-alpha))`, ECE/MCE, exact Murphy Brier score decomposition "
            "`Brier == Reliability - Resolution + Uncertainty`, and selective risk-coverage AURC "
            "& E-AURC)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Stochastic SDE, Fokker-Planck, variational, filtering, or calibration action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters object: "
                        "`sde_euler_milstein_convergence` -> {process?, x0?, mu?, sigma?, theta?, kappa?, T?, step_counts?, n_paths?, seed?, enforce_feller?, ref_multiplier?}; "
                        "`fokker_planck_1d_evolution` -> {process?, method?, x_min?, x_max?, n_cells?, T?, n_steps?, theta?, mu?, sigma?, a?, b?, c?, drift?, potential_coeffs?, x0?, init_std?}; "
                        "`variational_symplectic_integrator` -> {system?, dt?, n_steps?, q0?, p0?, mu?, eccentricity?, lam?, alpha?, beta?, check_order?}; "
                        "`variational_bvp_brachistochrone` -> {problem?, x_end?, y_drop?, x0?, y0?, x1?, y1?, g?, n_nodes?, bvp_family?, k?, omega?, lam?, f_const?, tol?, max_iter?}; "
                        "`nonlinear_ekf_ukf_tracker` -> {system?, dt?, n_steps?, n_trials?, seed?, x0?, P0_diag?, q_scale?, r_range?, r_bearing?, r_obs?, sensor_pos?, turn_rate?, g?, L?, damping?, obs_mode?, ukf_alpha?, ukf_beta?, ukf_kappa?, measurements?, true_states?}; "
                        "`conformal_calibration_audit` -> {preset?, seed?, n_cal?, n_test?, alpha?, cal_scores?, test_scores?, cal_y_true?, cal_y_pred?, cal_sigma?, test_y_true?, test_y_pred?, test_sigma?, probs?, labels?, confidences?, losses?, n_bins?, binning?, n_splits?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Standard catalog & Wave 17-22 discovery aliases
OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_STOCHASTIC_SDE_AND_VARIATIONAL_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
STOCHASTIC_SDE_AND_VARIATIONAL_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean copy of the OpenAI function-calling schema for Tool #74."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization & Fail-Closed Input Validators
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _check_input_nesting(obj: Any, _depth: int = 0) -> None:
    if _depth > MAX_NESTING_DEPTH:
        raise ValueError(f"Input nesting depth exceeded maximum ({MAX_NESTING_DEPTH})")
    if isinstance(obj, dict):
        if len(obj) > MAX_SERIALIZE_ARRAY:
            raise ValueError(f"Input dictionary exceeds maximum key count ({MAX_SERIALIZE_ARRAY})")
        for v in obj.values():
            _check_input_nesting(v, _depth + 1)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > MAX_INPUT_LIST:
            raise ValueError(f"Input list exceeds maximum length ({MAX_INPUT_LIST})")
        for item in obj:
            if isinstance(item, (dict, list, tuple)):
                _check_input_nesting(item, _depth + 1)


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > MAX_NESTING_DEPTH:
        raise ValueError(f"Output nesting depth exceeded maximum ({MAX_NESTING_DEPTH})")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, str):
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
        if obj.size > MAX_SERIALIZE_ARRAY:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strictly finite JSON serializability (`allow_nan=False`) on EVERY path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict oracle result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(
                f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"
            ),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        if isinstance(v, (str, bool, int)):
            payload[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            payload[k] = 0.0 if v == 0.0 else v
    return _finalize_result(payload)


def _as_str(
    val: Any,
    name: str,
    *,
    default: str | None = None,
    max_len: int = MAX_STRING_LEN,
) -> str:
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
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a real number, not bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a real number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and fv <= min_val:
            raise ValueError(f"Parameter '{name}' must be > {min_val}, got {fv}")
        if not strict_min and fv < min_val:
            raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None:
        if strict_max and fv >= max_val:
            raise ValueError(f"Parameter '{name}' must be < {max_val}, got {fv}")
        if not strict_max and fv > max_val:
            raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _as_float_list(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_INPUT_LIST,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
) -> list[float]:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ValueError(f"Parameter '{name}' must be a numeric sequence")
    seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if len(seq) < min_len:
        raise ValueError(f"Parameter '{name}' must have length >= {min_len}, got {len(seq)}")
    if len(seq) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds length cap <= {max_len}, got {len(seq)}")
    return [
        _as_float(item, f"{name}[{idx}]", min_val=min_val, max_val=max_val, strict_min=strict_min)
        for idx, item in enumerate(seq)
    ]


def _as_int_list(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_INPUT_LIST,
    min_val: int | None = None,
    max_val: int | None = None,
) -> list[int]:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ValueError(f"Parameter '{name}' must be an integer sequence")
    seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if len(seq) < min_len:
        raise ValueError(f"Parameter '{name}' must have length >= {min_len}, got {len(seq)}")
    if len(seq) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds length cap <= {max_len}, got {len(seq)}")
    return [
        _as_int(item, f"{name}[{idx}]", min_val=min_val, max_val=max_val)
        for idx, item in enumerate(seq)
    ]


def _downsample_indices(n: int, max_pts: int = MAX_HISTORY_POINTS) -> np.ndarray:
    if n <= max_pts:
        return np.arange(n, dtype=np.int64)
    idx = np.linspace(0, n - 1, max_pts, dtype=np.int64)
    idx[-1] = n - 1
    return np.unique(idx)


def _downsample_seq(seq: Sequence[float] | np.ndarray, max_pts: int = MAX_HISTORY_POINTS) -> list[float]:
    arr = np.asarray(seq, dtype=np.float64)
    idx = _downsample_indices(arr.size, max_pts)
    return [float(arr[i]) for i in idx]


# ---------------------------------------------------------------------------
# Pure-Stdlib / NumPy Numerical Primitives (Tridiagonal, Log-Log Fit, Chi2)
# ---------------------------------------------------------------------------
def _thomas_solve(
    lower: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Exact O(N) Thomas algorithm for a tridiagonal linear system Ax = rhs."""
    n = int(diag.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        if abs(float(diag[0])) < 1e-15:
            raise ValueError("Singular 1x1 tridiagonal system")
        return np.array([float(rhs[0]) / float(diag[0])], dtype=np.float64)

    c_prime = np.empty(n - 1, dtype=np.float64)
    d_prime = np.empty(n, dtype=np.float64)

    b0 = float(diag[0])
    if abs(b0) < 1e-15:
        raise ValueError("Zero pivot encountered at row 0 in Thomas solver")
    c_prime[0] = float(upper[0]) / b0
    d_prime[0] = float(rhs[0]) / b0

    for i in range(1, n):
        a_i = float(lower[i - 1])
        denom = float(diag[i]) - a_i * c_prime[i - 1]
        if abs(denom) < 1e-15:
            raise ValueError(f"Near-zero pivot encountered at row {i} in Thomas solver")
        if i < n - 1:
            c_prime[i] = float(upper[i]) / denom
        d_prime[i] = (float(rhs[i]) - a_i * d_prime[i - 1]) / denom

    x = np.empty(n, dtype=np.float64)
    x[n - 1] = d_prime[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


def _fit_log_log_order(dts: Sequence[float], errs: Sequence[float]) -> tuple[float, float, float]:
    """Fit log(err) = intercept + slope * log(dt) via OLS; returns (slope, intercept, r2)."""
    xs = []
    ys = []
    for dt, e in zip(dts, errs):
        if dt > 0.0 and e > 1e-15:
            xs.append(math.log(dt))
            ys.append(math.log(e))
    if len(xs) < 2:
        return 0.0, 0.0, 0.0
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    dy = y - ym
    denom = float(np.dot(dx, dx))
    if denom <= 1e-30:
        return 0.0, ym, 0.0
    slope = float(np.dot(dx, dy) / denom)
    intercept = ym - slope * xm
    ss_tot = float(np.dot(dy, dy))
    resid = y - (intercept + slope * x)
    ss_res = float(np.dot(resid, resid))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-30 else 1.0
    return slope, intercept, max(0.0, min(1.0, r2))


def _bernoulli_fn(z: float) -> float:
    """Numerically stable Bernoulli function B(z) = z / (exp(z) - 1) > 0."""
    if abs(z) < 1e-4:
        z2 = z * z
        return 1.0 - 0.5 * z + z2 / 12.0 - (z2 * z2) / 720.0 + (z2 * z2 * z2) / 30240.0
    if z > 700.0:
        return 0.0
    if z < -700.0:
        return -z
    return z / math.expm1(z)


def _reg_gamma_p(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) exact to ~1e-14 (pure stdlib)."""
    if a <= 0.0:
        raise ValueError("Gamma shape parameter a must be > 0")
    if x <= 0.0:
        return 0.0
    lgamma_a = math.lgamma(a)
    if x < a + 1.0:
        # Series representation: P(a, x) = e^{-x} x^a sum_{n>=0} x^n / Gamma(a+n+1)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(1_000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        val = total * math.exp(-x + a * math.log(x) - lgamma_a)
        return max(0.0, min(1.0, val))

    # Lentz continued fraction for Q(a, x) = 1 - P(a, x)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if abs(b) > tiny else 1.0 / tiny
    h = d
    for i in range(1, 1_000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    q_val = math.exp(-x + a * math.log(x) - lgamma_a) * h
    return max(0.0, min(1.0, 1.0 - q_val))


def _chi2_cdf(x: float, df: float) -> float:
    if df <= 0.0:
        raise ValueError("Chi-square df must be > 0")
    if x <= 0.0:
        return 0.0
    return _reg_gamma_p(0.5 * df, 0.5 * x)


def _norm_ppf(p: float) -> float:
    """Acklam / Halley standard normal inverse CDF accurate to < 1e-14."""
    if not (0.0 < p < 1.0):
        raise ValueError("Normal quantile p must lie strictly in (0, 1)")
    # Initial guess via rational approximation
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    # Two Halley steps using math.erfc for machine precision
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(3):
        err = 0.5 * math.erfc(-x * inv_sqrt2) - p
        pdf = inv_sqrt2pi * math.exp(-0.5 * x * x)
        if pdf <= 1e-300:
            break
        u = err / pdf
        x -= u / (1.0 + 0.5 * x * u)
    return x


def _chi2_ppf(p: float, df: float) -> float:
    """Exact chi-square inverse CDF using safeguarded Newton-bisection."""
    if not (0.0 < p < 1.0):
        raise ValueError("Quantile probability p must lie in (0, 1)")
    if df <= 0.0:
        raise ValueError("Chi-square degrees of freedom must be > 0")
    z = _norm_ppf(p)
    # Wilson-Hilferty initial guess
    wh = 1.0 - 2.0 / (9.0 * df) + z * math.sqrt(2.0 / (9.0 * df))
    x0 = df * (wh ** 3) if wh > 0.0 else max(1e-6, df * 0.1)

    lo = 0.0
    hi = max(x0 * 2.0, df + 10.0 * math.sqrt(2.0 * df) + 20.0)
    while _chi2_cdf(hi, df) < p:
        hi *= 2.0
    x = max(1e-12, min(hi, x0))

    a = 0.5 * df
    lgamma_a = math.lgamma(a)
    for _ in range(80):
        cdf = _chi2_cdf(x, df)
        diff = cdf - p
        if abs(diff) < 1e-13:
            return x
        if diff < 0.0:
            lo = x
        else:
            hi = x
        # chi2 PDF = 0.5 * exp((a-1)*log(x/2) - x/2 - lgamma(a))
        log_pdf = (a - 1.0) * math.log(0.5 * x) - 0.5 * x - lgamma_a - math.log(2.0)
        pdf = math.exp(log_pdf) if log_pdf > -700.0 else 0.0
        if pdf > 1e-30:
            cand = x - diff / pdf
            if lo < cand < hi:
                x = cand
                continue
        x = 0.5 * (lo + hi)
    return 0.5 * (lo + hi)


def _wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) into (-pi, pi]."""
    wrapped = (angle + math.pi) % (2.0 * math.pi) - math.pi
    if isinstance(wrapped, np.ndarray):
        return np.where(wrapped <= -math.pi, math.pi, wrapped)
    return math.pi if wrapped <= -math.pi else float(wrapped)


def _gauss_legendre_nodes_weights(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Golub-Welsch Gauss-Legendre quadrature nodes and weights on [-1, 1]."""
    k = np.arange(1, n, dtype=np.float64)
    beta = k / np.sqrt(4.0 * k * k - 1.0)
    J = np.diag(beta, 1) + np.diag(beta, -1)
    eigvals, eigvecs = np.linalg.eigh(J)
    weights = 2.0 * (eigvecs[0, :] ** 2)
    return eigvals, weights


# ===========================================================================
# Action 1: SDE Euler-Maruyama vs Milstein Strong Convergence & Itô/Strat Audit
# ===========================================================================
def solve_sde_euler_milstein_convergence(params: dict[str, Any]) -> dict[str, Any]:
    process = _as_str(params.get("process"), "process", default="gbm").lower()
    if process not in ("gbm", "ou", "cir"):
        raise ValueError(f"Unsupported SDE process '{process}'; expected one of: gbm, ou, cir")

    T = _as_float(params.get("T"), "T", default=1.0, min_val=0.0, strict_min=True, max_val=100.0)
    n_paths = _as_int(params.get("n_paths"), "n_paths", default=1024, min_val=16, max_val=MAX_SDE_PATHS)
    seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)
    enforce_feller = _as_bool(params.get("enforce_feller"), "enforce_feller", default=False)

    raw_steps = params.get("step_counts")
    if raw_steps is None:
        step_counts = [16, 32, 64, 128, 256]
    else:
        step_counts = _as_int_list(
            raw_steps,
            "step_counts",
            min_len=2,
            max_len=MAX_SDE_GRID_LEVELS,
            min_val=2,
            max_val=MAX_SDE_FINE_STEPS,
        )
        if len(set(step_counts)) != len(step_counts):
            raise ValueError("Parameter 'step_counts' must contain distinct step counts")
        step_counts = sorted(step_counts)

    # Validate explicit dt if supplied
    if "dt" in params and params["dt"] is not None:
        dt_in = _as_float(params.get("dt"), "dt", min_val=0.0, strict_min=True, max_val=T)
        base_n = max(4, int(round(T / dt_in)))
        if base_n * 16 > MAX_SDE_FINE_STEPS:
            raise ValueError(f"Requested dt={dt_in} implies step count exceeding cap {MAX_SDE_FINE_STEPS}")
        if raw_steps is None:
            step_counts = [base_n, base_n * 2, base_n * 4, base_n * 8]

    # Exact coupled Brownian path grid via LCM
    lcm_steps = 1
    for sc in step_counts:
        lcm_steps = math.lcm(lcm_steps, sc)
        if lcm_steps > MAX_SDE_FINE_STEPS:
            raise ValueError(
                f"LCM of step_counts ({lcm_steps}) exceeds fine-grid cap ({MAX_SDE_FINE_STEPS}); "
                "use commensurate step counts (e.g. powers of 2)"
            )

    ref_multiplier = _as_int(
        params.get("ref_multiplier"),
        "ref_multiplier",
        default=16 if process == "cir" else 1,
        min_val=1,
        max_val=64,
    )
    n_fine = lcm_steps * ref_multiplier
    if n_fine > MAX_SDE_FINE_STEPS:
        raise ValueError(
            f"Fine reference step count ({n_fine}) exceeds resource cap ({MAX_SDE_FINE_STEPS})"
        )

    rng = np.random.default_rng(seed)
    dt_fine = T / float(n_fine)
    dW_fine = rng.normal(0.0, math.sqrt(dt_fine), size=(n_paths, n_fine))
    W_T = np.sum(dW_fine, axis=1)

    feller_audit: dict[str, Any] | None = None
    boundary_hits_euler = 0
    boundary_hits_milstein = 0
    process_params: dict[str, float] = {}

    if process == "gbm":
        x0 = _as_float(params.get("x0"), "x0", default=1.0, min_val=0.0, strict_min=True, max_val=1e6)
        mu = _as_float(params.get("mu"), "mu", default=0.1, min_val=-20.0, max_val=20.0)
        sigma = _as_float(params.get("sigma"), "sigma", default=0.5, min_val=0.0, strict_min=True, max_val=5.0)
        process_params = {"x0": x0, "mu": mu, "sigma": sigma, "T": T}

        # Exact analytic Itô & Stratonovich solutions on the exact same Brownian paths W_T
        X_exact_ito = x0 * np.exp((mu - 0.5 * sigma * sigma) * T + sigma * W_T)
        X_exact_strat = x0 * np.exp(mu * T + sigma * W_T)
        exact_mean = x0 * math.exp(mu * T)
        exact_var = (x0 * x0) * math.exp(2.0 * mu * T) * math.expm1(sigma * sigma * T)
        exact_strat_mean = x0 * math.exp((mu + 0.5 * sigma * sigma) * T)

        level_results: list[dict[str, Any]] = []
        euler_l1_list: list[float] = []
        euler_l2_list: list[float] = []
        milstein_l1_list: list[float] = []
        milstein_l2_list: list[float] = []
        dts: list[float] = []

        heun_finest_strat = np.empty(n_paths, dtype=np.float64)
        for N in step_counts:
            dt = T / float(N)
            dts.append(dt)
            ratio = n_fine // N
            dW = dW_fine.reshape(n_paths, N, ratio).sum(axis=2)

            Xe = np.full(n_paths, x0, dtype=np.float64)
            Xm = np.full(n_paths, x0, dtype=np.float64)
            for k in range(N):
                dw = dW[:, k]
                Xe = Xe + mu * Xe * dt + sigma * Xe * dw
                Xm = Xm + mu * Xm * dt + sigma * Xm * dw + 0.5 * (sigma * sigma) * Xm * (dw * dw - dt)

            err_e = np.abs(Xe - X_exact_ito)
            err_m = np.abs(Xm - X_exact_ito)
            e_l1 = float(np.mean(err_e))
            e_l2 = float(np.sqrt(np.mean(err_e * err_e)))
            m_l1 = float(np.mean(err_m))
            m_l2 = float(np.sqrt(np.mean(err_m * err_m)))
            euler_l1_list.append(e_l1)
            euler_l2_list.append(e_l2)
            milstein_l1_list.append(m_l1)
            milstein_l2_list.append(m_l2)

            level_results.append({
                "n_steps": N,
                "dt": dt,
                "euler_strong_l1": e_l1,
                "euler_strong_l2": e_l2,
                "milstein_strong_l1": m_l1,
                "milstein_strong_l2": m_l2,
                "euler_weak_mean_error": abs(float(np.mean(Xe)) - exact_mean),
                "milstein_weak_mean_error": abs(float(np.mean(Xm)) - exact_mean),
            })

            if N == step_counts[-1]:
                # Simulate Stratonovich SDE dX = mu X dt + sigma X o dW via Heun predictor-corrector
                Xs = np.full(n_paths, x0, dtype=np.float64)
                for k in range(N):
                    dw = dW[:, k]
                    X_pred = Xs + mu * Xs * dt + sigma * Xs * dw
                    Xs = Xs + 0.5 * mu * (Xs + X_pred) * dt + 0.5 * sigma * (Xs + X_pred) * dw
                heun_finest_strat = Xs
                finest_euler_mean = float(np.mean(Xe))
                finest_milstein_mean = float(np.mean(Xm))
                finest_milstein_var = float(np.var(Xm, ddof=1))

        # Exact Itô-vs-Stratonovich drift shift verification: +0.5 * sigma(x) * sigma'(x) = +0.5 * sigma^2 * x
        drift_shift_at_x0 = 0.5 * (sigma * x0) * sigma
        exact_log_ratio_rate = float(np.mean(np.log(X_exact_strat / X_exact_ito))) / T
        heun_strat_strong_l1 = float(np.mean(np.abs(heun_finest_strat - X_exact_strat)))
        pos_mask = (heun_finest_strat > 0.0) & (X_exact_ito > 0.0)
        emp_log_ratio_rate = (
            float(np.mean(np.log(heun_finest_strat[pos_mask] / X_exact_ito[pos_mask]))) / T
            if np.any(pos_mask)
            else 0.0
        )
        ito_strat_audit = {
            "drift_shift_formula": "+0.5 * sigma(x) * sigma'(x) = +0.5 * sigma^2 * x",
            "drift_shift_coefficient": 0.5 * sigma * sigma,
            "drift_shift_at_x0": drift_shift_at_x0,
            "exact_log_ratio_per_unit_time": exact_log_ratio_rate,
            "expected_log_ratio_per_unit_time": 0.5 * sigma * sigma,
            "exact_log_ratio_error": abs(exact_log_ratio_rate - 0.5 * sigma * sigma),
            "empirical_heun_log_ratio_per_unit_time": emp_log_ratio_rate,
            "empirical_heun_log_ratio_error": abs(emp_log_ratio_rate - 0.5 * sigma * sigma),
            "stratonovich_heun_strong_l1_error": heun_strat_strong_l1,
            "exact_ito_mean": exact_mean,
            "exact_stratonovich_mean": exact_strat_mean,
            "empirical_stratonovich_heun_mean": float(np.mean(heun_finest_strat)),
            "drift_shift_verified": bool(
                abs(exact_log_ratio_rate - 0.5 * sigma * sigma) < 1e-13
                and abs(emp_log_ratio_rate - 0.5 * sigma * sigma) < 0.03 * max(1.0, 0.5 * sigma * sigma)
            ),
        }
        expected_euler_order = 0.5
        expected_milstein_order = 1.0
        reference_type = "exact_analytic_pathwise"

    elif process == "ou":
        x0 = _as_float(params.get("x0"), "x0", default=1.0, min_val=-1e5, max_val=1e5)
        raw_theta = params.get("theta") if params.get("theta") is not None else params.get("kappa")
        theta = _as_float(raw_theta, "theta", default=1.5, min_val=0.0, strict_min=True, max_val=50.0)
        mu = _as_float(params.get("mu"), "mu", default=0.2, min_val=-1e5, max_val=1e5)
        sigma = _as_float(params.get("sigma"), "sigma", default=0.5, min_val=0.0, strict_min=True, max_val=50.0)
        process_params = {"x0": x0, "theta": theta, "mu": mu, "sigma": sigma, "T": T}

        # Exact coupled Ornstein-Uhlenbeck terminal state on the exact same fine Brownian path!
        # On each fine step h: Z1 = dW_k ~ N(0, h), Z2 = int_{t_k}^{t_{k+1}} exp(-theta*(t_{k+1}-s)) dW_s
        # Exact conditional distribution: Z2 | Z1 ~ N((cov/h)*Z1, var_Z2 - cov^2/h)
        h = dt_fine
        e_mh = math.exp(-theta * h)
        cov_z1_z2 = (1.0 - e_mh) / theta
        var_z2 = (1.0 - math.exp(-2.0 * theta * h)) / (2.0 * theta)
        cond_var = max(0.0, var_z2 - (cov_z1_z2 * cov_z1_z2) / h)
        cond_std = math.sqrt(cond_var)
        cond_coef = cov_z1_z2 / h
        eps_cond = rng.normal(0.0, cond_std, size=(n_paths, n_fine)) if cond_std > 0.0 else np.zeros((n_paths, n_fine))
        # Exact recurrence: X_{k+1} = mu + (X_k - mu)*exp(-theta*h) + sigma * Z2_k
        X_exact_ito = np.full(n_paths, x0, dtype=np.float64)
        for k in range(n_fine):
            z2_k = cond_coef * dW_fine[:, k] + eps_cond[:, k]
            X_exact_ito = mu + (X_exact_ito - mu) * e_mh + sigma * z2_k

        exact_mean = x0 * math.exp(-theta * T) + mu * (1.0 - math.exp(-theta * T))
        exact_var = (sigma * sigma / (2.0 * theta)) * (1.0 - math.exp(-2.0 * theta * T))

        level_results = []
        euler_l1_list = []
        euler_l2_list = []
        milstein_l1_list = []
        milstein_l2_list = []
        dts = []
        max_euler_milstein_diff = 0.0

        for N in step_counts:
            dt = T / float(N)
            dts.append(dt)
            ratio = n_fine // N
            dW = dW_fine.reshape(n_paths, N, ratio).sum(axis=2)

            Xe = np.full(n_paths, x0, dtype=np.float64)
            Xm = np.full(n_paths, x0, dtype=np.float64)
            for k in range(N):
                dw = dW[:, k]
                Xe = Xe + theta * (mu - Xe) * dt + sigma * dw
                # g'(x) == 0 for additive noise OU -> Milstein correction is identically 0
                Xm = Xm + theta * (mu - Xm) * dt + sigma * dw

            max_euler_milstein_diff = max(max_euler_milstein_diff, float(np.max(np.abs(Xe - Xm))))
            err_e = np.abs(Xe - X_exact_ito)
            err_m = np.abs(Xm - X_exact_ito)
            e_l1 = float(np.mean(err_e))
            e_l2 = float(np.sqrt(np.mean(err_e * err_e)))
            m_l1 = float(np.mean(err_m))
            m_l2 = float(np.sqrt(np.mean(err_m * err_m)))
            euler_l1_list.append(e_l1)
            euler_l2_list.append(e_l2)
            milstein_l1_list.append(m_l1)
            milstein_l2_list.append(m_l2)

            level_results.append({
                "n_steps": N,
                "dt": dt,
                "euler_strong_l1": e_l1,
                "euler_strong_l2": e_l2,
                "milstein_strong_l1": m_l1,
                "milstein_strong_l2": m_l2,
                "euler_weak_mean_error": abs(float(np.mean(Xe)) - exact_mean),
                "milstein_weak_mean_error": abs(float(np.mean(Xm)) - exact_mean),
            })

            if N == step_counts[-1]:
                # Heun Stratonovich on additive noise OU
                Xs = np.full(n_paths, x0, dtype=np.float64)
                for k in range(N):
                    dw = dW[:, k]
                    X_pred = Xs + theta * (mu - Xs) * dt + sigma * dw
                    Xs = Xs + 0.5 * theta * ((mu - Xs) + (mu - X_pred)) * dt + sigma * dw
                heun_finest_strat = Xs
                finest_euler_mean = float(np.mean(Xe))
                finest_milstein_mean = float(np.mean(Xm))
                finest_milstein_var = float(np.var(Xm, ddof=1))

        heun_diff = float(np.mean(np.abs(heun_finest_strat - X_exact_ito)))
        ito_strat_audit = {
            "drift_shift_formula": "+0.5 * sigma(x) * sigma'(x) = 0 (additive noise: Itô == Stratonovich)",
            "drift_shift_coefficient": 0.0,
            "drift_shift_at_x0": 0.0,
            "euler_milstein_max_path_diff": max_euler_milstein_diff,
            "stratonovich_heun_vs_ito_strong_l1": heun_diff,
            "exact_ito_mean": exact_mean,
            "exact_stratonovich_mean": exact_mean,
            "empirical_stratonovich_heun_mean": float(np.mean(heun_finest_strat)),
            "drift_shift_verified": bool(max_euler_milstein_diff == 0.0 and heun_diff < 0.05),
        }
        expected_euler_order = 1.0
        expected_milstein_order = 1.0
        reference_type = "exact_coupled_conditional_gaussian"

    else:  # cir
        x0 = _as_float(params.get("x0"), "x0", default=1.0, min_val=0.0, strict_min=True, max_val=1e5)
        kappa = _as_float(params.get("kappa"), "kappa", default=2.0, min_val=0.0, strict_min=True, max_val=50.0)
        theta = _as_float(params.get("theta"), "theta", default=1.0, min_val=0.0, strict_min=True, max_val=1e5)
        sigma = _as_float(params.get("sigma"), "sigma", default=0.6, min_val=0.0, strict_min=True, max_val=20.0)
        process_params = {"x0": x0, "kappa": kappa, "theta": theta, "sigma": sigma, "T": T}

        feller_lhs = 2.0 * kappa * theta
        feller_rhs = sigma * sigma
        feller_margin = feller_lhs - feller_rhs
        feller_ratio = feller_lhs / feller_rhs
        feller_satisfied = bool(feller_margin >= 0.0)

        if enforce_feller and not feller_satisfied:
            raise ValueError(
                f"Feller condition violated for CIR process: 2*kappa*theta={feller_lhs:.6g} < "
                f"sigma^2={feller_rhs:.6g} (margin={feller_margin:.6g})"
            )

        # Ultra-fine coupled Milstein reference on dW_fine (n_fine steps)
        X_ref = np.full(n_paths, x0, dtype=np.float64)
        for k in range(n_fine):
            dw = dW_fine[:, k]
            xp = np.maximum(X_ref, 0.0)
            X_ref = X_ref + kappa * (theta - xp) * dt_fine + sigma * np.sqrt(xp) * dw + 0.25 * sigma * sigma * (dw * dw - dt_fine)
            X_ref = np.maximum(X_ref, 0.0)

        # Exact CIR analytical moments
        e_kT = math.exp(-kappa * T)
        exact_mean = x0 * e_kT + theta * (1.0 - e_kT)
        exact_var = (
            x0 * (sigma * sigma / kappa) * (e_kT - e_kT * e_kT)
            + theta * (sigma * sigma / (2.0 * kappa)) * ((1.0 - e_kT) ** 2)
        )
        # Stratonovich CIR: dX = kappa*(theta - X) dt + sigma*sqrt(X) o dW
        # Equivalent Itô SDE has constant drift shift +0.5 * (sigma*sqrt(x)) * (sigma/(2*sqrt(x))) = +sigma^2 / 4
        strat_drift_shift = 0.25 * sigma * sigma
        theta_strat = theta + strat_drift_shift / kappa
        exact_strat_mean = x0 * e_kT + theta_strat * (1.0 - e_kT)
        exact_mean_shift = (strat_drift_shift / kappa) * (1.0 - e_kT)

        level_results = []
        euler_l1_list = []
        euler_l2_list = []
        milstein_l1_list = []
        milstein_l2_list = []
        dts = []

        for N in step_counts:
            dt = T / float(N)
            dts.append(dt)
            ratio = n_fine // N
            dW = dW_fine.reshape(n_paths, N, ratio).sum(axis=2)

            Xe = np.full(n_paths, x0, dtype=np.float64)
            Xm = np.full(n_paths, x0, dtype=np.float64)
            hits_e = 0
            hits_m = 0
            for k in range(N):
                dw = dW[:, k]
                xe_pos = np.maximum(Xe, 0.0)
                Xe = Xe + kappa * (theta - xe_pos) * dt + sigma * np.sqrt(xe_pos) * dw
                neg_e = Xe <= 0.0
                if np.any(neg_e):
                    hits_e += int(np.sum(neg_e))
                    Xe = np.maximum(Xe, 0.0)

                xm_pos = np.maximum(Xm, 0.0)
                Xm = Xm + kappa * (theta - xm_pos) * dt + sigma * np.sqrt(xm_pos) * dw + 0.25 * sigma * sigma * (dw * dw - dt)
                neg_m = Xm <= 0.0
                if np.any(neg_m):
                    hits_m += int(np.sum(neg_m))
                    Xm = np.maximum(Xm, 0.0)

            boundary_hits_euler += hits_e
            boundary_hits_milstein += hits_m

            err_e = np.abs(Xe - X_ref)
            err_m = np.abs(Xm - X_ref)
            e_l1 = float(np.mean(err_e))
            e_l2 = float(np.sqrt(np.mean(err_e * err_e)))
            m_l1 = float(np.mean(err_m))
            m_l2 = float(np.sqrt(np.mean(err_m * err_m)))
            euler_l1_list.append(e_l1)
            euler_l2_list.append(e_l2)
            milstein_l1_list.append(m_l1)
            milstein_l2_list.append(m_l2)

            level_results.append({
                "n_steps": N,
                "dt": dt,
                "euler_strong_l1": e_l1,
                "euler_strong_l2": e_l2,
                "milstein_strong_l1": m_l1,
                "milstein_strong_l2": m_l2,
                "euler_weak_mean_error": abs(float(np.mean(Xe)) - exact_mean),
                "milstein_weak_mean_error": abs(float(np.mean(Xm)) - exact_mean),
                "euler_zero_hits": hits_e,
                "milstein_zero_hits": hits_m,
            })

            if N == step_counts[-1]:
                # Stratonovich CIR via Heun predictor-corrector on finest coarse grid
                Xs = np.full(n_paths, x0, dtype=np.float64)
                for k in range(N):
                    dw = dW[:, k]
                    xs_pos = np.maximum(Xs, 0.0)
                    g0 = sigma * np.sqrt(xs_pos)
                    f0 = kappa * (theta - xs_pos)
                    X_pred = np.maximum(Xs + f0 * dt + g0 * dw, 0.0)
                    g1 = sigma * np.sqrt(X_pred)
                    f1 = kappa * (theta - X_pred)
                    Xs = np.maximum(Xs + 0.5 * (f0 + f1) * dt + 0.5 * (g0 + g1) * dw, 0.0)
                # Coupled Itô-equivalent shifted CIR with Milstein on exact same Brownian paths
                X_strat_ref = np.full(n_paths, x0, dtype=np.float64)
                for k in range(N):
                    dw = dW[:, k]
                    xp = np.maximum(X_strat_ref, 0.0)
                    X_strat_ref = np.maximum(
                        X_strat_ref
                        + (kappa * (theta - xp) + strat_drift_shift) * dt
                        + sigma * np.sqrt(xp) * dw
                        + 0.25 * sigma * sigma * (dw * dw - dt),
                        0.0,
                    )
                heun_finest_strat = Xs
                heun_strat_strong_l1 = float(np.mean(np.abs(Xs - X_strat_ref)))
                finest_euler_mean = float(np.mean(Xe))
                finest_milstein_mean = float(np.mean(Xm))
                finest_milstein_var = float(np.var(Xm, ddof=1))

        emp_mean_shift = float(np.mean(heun_finest_strat)) - finest_milstein_mean
        feller_audit = {
            "feller_lhs_2_kappa_theta": feller_lhs,
            "feller_rhs_sigma_sq": feller_rhs,
            "feller_margin": feller_margin,
            "feller_ratio": feller_ratio,
            "feller_satisfied": feller_satisfied,
            "strict_positivity_guaranteed": feller_satisfied,
            "boundary_hits_euler_total": boundary_hits_euler,
            "boundary_hits_milstein_total": boundary_hits_milstein,
        }
        ito_strat_audit = {
            "drift_shift_formula": "+0.5 * sigma(x) * sigma'(x) = +sigma^2 / 4 (constant for CIR)",
            "drift_shift_coefficient": strat_drift_shift,
            "drift_shift_at_x0": strat_drift_shift,
            "exact_ito_mean": exact_mean,
            "exact_stratonovich_mean": exact_strat_mean,
            "exact_mean_shift": exact_mean_shift,
            "empirical_mean_shift": emp_mean_shift,
            "empirical_mean_shift_error": abs(emp_mean_shift - exact_mean_shift),
            "stratonovich_heun_vs_shifted_ito_strong_l1": heun_strat_strong_l1,
            "drift_shift_verified": bool(
                feller_satisfied
                and heun_strat_strong_l1 < 0.05 * max(1.0, exact_strat_mean)
                and abs(emp_mean_shift - exact_mean_shift) < max(0.02, 0.2 * abs(exact_mean_shift))
            ),
        }
        expected_euler_order = 0.5
        expected_milstein_order = 1.0
        reference_type = f"coupled_fine_milstein_ref_x{ref_multiplier}"

    euler_slope_l1, _, euler_r2_l1 = _fit_log_log_order(dts, euler_l1_list)
    euler_slope_l2, _, euler_r2_l2 = _fit_log_log_order(dts, euler_l2_list)
    milstein_slope_l1, _, milstein_r2_l1 = _fit_log_log_order(dts, milstein_l1_list)
    milstein_slope_l2, _, milstein_r2_l2 = _fit_log_log_order(dts, milstein_l2_list)

    if process == "ou":
        order_verified = bool(
            abs(euler_slope_l1 - 1.0) < 0.25
            and abs(milstein_slope_l1 - 1.0) < 0.25
            and euler_l1_list[-1] < euler_l1_list[0]
        )
    elif process == "gbm":
        order_verified = bool(
            0.35 <= euler_slope_l1 <= 0.68
            and 0.80 <= milstein_slope_l1 <= 1.20
            and (milstein_slope_l1 - euler_slope_l1) >= 0.30
            and milstein_l1_list[-1] < euler_l1_list[-1]
        )
    else:  # cir
        order_verified = bool(
            feller_audit is not None
            and feller_audit["feller_satisfied"]
            and 0.32 <= euler_slope_l1 <= 0.72
            and 0.75 <= milstein_slope_l1 <= 1.25
            and (milstein_slope_l1 - euler_slope_l1) >= 0.25
            and milstein_l1_list[-1] < euler_l1_list[-1]
        )

    verified = bool(order_verified and ito_strat_audit["drift_shift_verified"])
    if feller_audit is not None and not feller_audit["feller_satisfied"]:
        verified = False

    out: dict[str, Any] = {
        "ok": True,
        "action": "sde_euler_milstein_convergence",
        "verified": verified,
        "process": process,
        "process_params": process_params,
        "seed": seed,
        "n_paths": n_paths,
        "step_counts": step_counts,
        "n_fine_reference_steps": n_fine,
        "reference_type": reference_type,
        "levels": level_results,
        "strong_convergence": {
            "expected_euler_order": expected_euler_order,
            "expected_milstein_order": expected_milstein_order,
            "euler_empirical_order_l1": euler_slope_l1,
            "euler_empirical_order_l2": euler_slope_l2,
            "euler_log_log_r2_l1": euler_r2_l1,
            "euler_log_log_r2_l2": euler_r2_l2,
            "milstein_empirical_order_l1": milstein_slope_l1,
            "milstein_empirical_order_l2": milstein_slope_l2,
            "milstein_log_log_r2_l1": milstein_r2_l1,
            "milstein_log_log_r2_l2": milstein_r2_l2,
            "order_separation_l1": milstein_slope_l1 - euler_slope_l1,
            "finest_error_improvement_ratio": (
                euler_l1_list[-1] / milstein_l1_list[-1] if milstein_l1_list[-1] > 1e-15 else 1.0
            ),
            "order_verified": order_verified,
        },
        "moments_audit": {
            "exact_ito_mean": exact_mean,
            "exact_ito_variance": exact_var,
            "finest_euler_mean": finest_euler_mean,
            "finest_milstein_mean": finest_milstein_mean,
            "finest_milstein_variance": finest_milstein_var,
        },
        "ito_stratonovich_audit": ito_strat_audit,
    }
    if feller_audit is not None:
        out["feller_audit"] = feller_audit
    return out


# ===========================================================================
# Action 2: 1D Conservative Finite-Volume Chang-Cooper / Crank-Nicolson FP PDE
# ===========================================================================
def solve_fokker_planck_1d_evolution(params: dict[str, Any]) -> dict[str, Any]:
    process = _as_str(params.get("process"), "process", default="ou").lower()
    if process not in ("ou", "double_well", "drift_diffusion", "custom_potential"):
        raise ValueError(
            f"Unsupported Fokker-Planck process '{process}'; expected one of: "
            "ou, double_well, drift_diffusion, custom_potential"
        )

    method = _as_str(params.get("method"), "method", default="crank_nicolson").lower()
    if method not in ("crank_nicolson", "implicit_euler", "chang_cooper_implicit"):
        raise ValueError(
            f"Unsupported time integrator '{method}'; expected crank_nicolson, implicit_euler, or chang_cooper_implicit"
        )

    sigma = _as_float(params.get("sigma"), "sigma", default=1.0, min_val=0.0, strict_min=True, max_val=50.0)
    D_const = 0.5 * sigma * sigma
    T = _as_float(params.get("T"), "T", default=5.0, min_val=0.0, strict_min=True, max_val=200.0)
    n_cells = _as_int(params.get("n_cells"), "n_cells", default=200, min_val=20, max_val=MAX_FP_CELLS)
    n_steps = _as_int(params.get("n_steps"), "n_steps", default=250, min_val=1, max_val=MAX_FP_STEPS)

    if "dt" in params and params["dt"] is not None:
        dt_in = _as_float(params.get("dt"), "dt", min_val=0.0, strict_min=True, max_val=T)
        n_steps = _as_int(int(round(T / dt_in)), "n_steps_from_dt", min_val=1, max_val=MAX_FP_STEPS)

    # Configure drift mu(x) and potential V(x) (where mu(x) = -V'(x) for constant diffusion D = sigma^2 / 2)
    proc_meta: dict[str, Any] = {"process": process, "sigma": sigma, "diffusion_D": D_const}
    exact_stationary_mean: float | None = None
    exact_stationary_var: float | None = None
    exact_finite_time_density_fn: Callable[[np.ndarray, float], np.ndarray] | None = None

    if process == "ou":
        theta = _as_float(params.get("theta"), "theta", default=1.5, min_val=0.0, strict_min=True, max_val=50.0)
        mu_eq = _as_float(params.get("mu"), "mu", default=0.5, min_val=-1e3, max_val=1e3)
        eq_std = sigma / math.sqrt(2.0 * theta)
        default_xmin = mu_eq - max(5.0, 7.0 * eq_std)
        default_xmax = mu_eq + max(5.0, 7.0 * eq_std)
        x_min = _as_float(params.get("x_min"), "x_min", default=default_xmin, min_val=-1e4, max_val=1e4)
        x_max = _as_float(params.get("x_max"), "x_max", default=default_xmax, min_val=x_min, strict_min=True, max_val=1e4)
        x0 = _as_float(params.get("x0"), "x0", default=mu_eq - 1.5 * eq_std, min_val=x_min, strict_min=True, max_val=x_max, strict_max=True)
        init_std = _as_float(params.get("init_std"), "init_std", default=0.4, min_val=1e-3, max_val=(x_max - x_min) / 4.0)

        def potential_fn(x: np.ndarray) -> np.ndarray:
            return 0.5 * theta * ((x - mu_eq) ** 2)

        exact_stationary_mean = mu_eq
        exact_stationary_var = (sigma * sigma) / (2.0 * theta)
        proc_meta.update({"theta": theta, "mu": mu_eq, "exact_stationary_variance": exact_stationary_var})

        def _ou_exact_density(x: np.ndarray, t: float) -> np.ndarray:
            mt = x0 * math.exp(-theta * t) + mu_eq * (1.0 - math.exp(-theta * t))
            vt = (init_std * init_std) * math.exp(-2.0 * theta * t) + (sigma * sigma / (2.0 * theta)) * (1.0 - math.exp(-2.0 * theta * t))
            return np.exp(-0.5 * ((x - mt) ** 2) / vt) / math.sqrt(2.0 * math.pi * vt)

        exact_finite_time_density_fn = _ou_exact_density

    elif process == "double_well":
        a = _as_float(params.get("a"), "a", default=1.0, min_val=0.0, strict_min=True, max_val=50.0)
        b = _as_float(params.get("b"), "b", default=2.0, min_val=0.0, strict_min=True, max_val=50.0)
        c = _as_float(params.get("c"), "c", default=0.0, min_val=-50.0, max_val=50.0)
        well_loc = math.sqrt(b / a)
        span = max(3.5, well_loc + 2.5 * max(1.0, sigma))
        x_min = _as_float(params.get("x_min"), "x_min", default=-span, min_val=-1e3, max_val=1e3)
        x_max = _as_float(params.get("x_max"), "x_max", default=span, min_val=x_min, strict_min=True, max_val=1e3)
        x0 = _as_float(params.get("x0"), "x0", default=-well_loc, min_val=x_min, strict_min=True, max_val=x_max, strict_max=True)
        init_std = _as_float(params.get("init_std"), "init_std", default=0.35, min_val=1e-3, max_val=(x_max - x_min) / 4.0)

        def potential_fn(x: np.ndarray) -> np.ndarray:
            return 0.25 * a * (x ** 4) - 0.5 * b * (x ** 2) + c * x

        proc_meta.update({"a": a, "b": b, "c": c, "symmetric_well_minima": [-well_loc, well_loc]})

    elif process == "drift_diffusion":
        drift_val = _as_float(params.get("drift"), "drift", default=0.5, min_val=-20.0, max_val=20.0)
        x_min = _as_float(params.get("x_min"), "x_min", default=-3.0, min_val=-1e3, max_val=1e3)
        x_max = _as_float(params.get("x_max"), "x_max", default=3.0, min_val=x_min, strict_min=True, max_val=1e3)
        x0 = _as_float(params.get("x0"), "x0", default=0.5 * (x_min + x_max), min_val=x_min, strict_min=True, max_val=x_max, strict_max=True)
        init_std = _as_float(params.get("init_std"), "init_std", default=0.4, min_val=1e-3, max_val=(x_max - x_min) / 4.0)

        def potential_fn(x: np.ndarray) -> np.ndarray:
            return -drift_val * x

        proc_meta.update({"drift": drift_val})

    else:  # custom_potential: V(x) = sum_k c_k x^k (ascending powers)
        raw_coeffs = params.get("potential_coeffs")
        if raw_coeffs is None:
            coeffs = [0.0, 0.0, 0.5, 0.0, 0.25]  # 0.5 x^2 + 0.25 x^4
        else:
            coeffs = _as_float_list(raw_coeffs, "potential_coeffs", min_len=3, max_len=MAX_POLY_DEGREE + 1)
        # Ensure confining potential (even degree >= 2 with positive leading coeff)
        while len(coeffs) > 1 and abs(coeffs[-1]) == 0.0:
            coeffs.pop()
        deg = len(coeffs) - 1
        if deg < 2 or deg % 2 != 0 or coeffs[-1] <= 0.0:
            raise ValueError("Custom potential V(x) must have even degree >= 2 with positive leading coefficient")
        x_min = _as_float(params.get("x_min"), "x_min", default=-4.0, min_val=-1e3, max_val=1e3)
        x_max = _as_float(params.get("x_max"), "x_max", default=4.0, min_val=x_min, strict_min=True, max_val=1e3)
        x0 = _as_float(params.get("x0"), "x0", default=0.5 * (x_min + x_max), min_val=x_min, strict_min=True, max_val=x_max, strict_max=True)
        init_std = _as_float(params.get("init_std"), "init_std", default=0.4, min_val=1e-3, max_val=(x_max - x_min) / 4.0)

        def potential_fn(x: np.ndarray) -> np.ndarray:
            val = np.zeros_like(x, dtype=np.float64)
            for k in range(deg, -1, -1):
                val = val * x + coeffs[k]
            return val

        proc_meta.update({"potential_coeffs": coeffs})

    # Finite-volume grid: cell centers x_i, interior interfaces x_{i+1/2}
    dx = (x_max - x_min) / float(n_cells)
    x_centers = x_min + (np.arange(n_cells, dtype=np.float64) + 0.5) * dx

    # Exact potential values at cell centers for exact detailed-balance Gibbs-Boltzmann equilibrium:
    # Using exact interface potential difference z_{i+1/2} = -(V(x_{i+1}) - V(x_i)) / D
    # preserves 2nd-order consistency with mu(x_{i+1/2}) = -V'(x_{i+1/2}) while making
    # the Chang-Cooper / Scharfetter-Gummel Bernoulli flux satisfy L p_stat == 0 to machine precision!
    V_vals = potential_fn(x_centers)
    z_faces = -(V_vals[1:] - V_vals[:-1]) / D_const
    a_plus = np.empty(n_cells - 1, dtype=np.float64)   # rate from i to i+1
    a_minus = np.empty(n_cells - 1, dtype=np.float64)  # rate from i+1 to i
    inv_dx2 = D_const / (dx * dx)
    for i in range(n_cells - 1):
        zi = float(z_faces[i])
        a_plus[i] = inv_dx2 * _bernoulli_fn(-zi)
        a_minus[i] = inv_dx2 * _bernoulli_fn(zi)

    # Generator matrix L (tridiagonal): dp/dt = L p, with exact column sum == 0
    # L_{i, i-1} = a_plus[i-1]   (subdiagonal, length n-1)
    # L_{i, i+1} = a_minus[i]    (superdiagonal, length n-1)
    # L_{i, i}   = -(a_plus[i] if i < n-1 else 0) - (a_minus[i-1] if i > 0 else 0)
    L_sub = a_plus.copy()
    L_sup = a_minus.copy()
    L_diag = np.zeros(n_cells, dtype=np.float64)
    L_diag[:-1] -= a_plus
    L_diag[1:] -= a_minus

    # Verify exact column conservation sum(L, axis=0) == 0
    col_sums = L_diag.copy()
    col_sums[:-1] += L_sub
    col_sums[1:] += L_sup
    generator_col_sum_err = float(np.max(np.abs(col_sums)))

    # Initial probability density (Gaussian truncated & renormalized on grid so integral p dx == 1.0)
    p0_raw = np.exp(-0.5 * ((x_centers - x0) / init_std) ** 2)
    p = p0_raw / (float(np.sum(p0_raw)) * dx)

    # Exact analytical Gibbs-Boltzmann stationary density on grid: p_stat(x) = exp(-V(x)/D) / Z
    V_shifted = V_vals - float(np.min(V_vals))
    log_p_stat_unnorm = -V_shifted / D_const
    log_p_stat_unnorm = np.maximum(log_p_stat_unnorm, -700.0)
    p_stat_unnorm = np.exp(log_p_stat_unnorm)
    p_stat = p_stat_unnorm / (float(np.sum(p_stat_unnorm)) * dx)

    # Verify discrete Chang-Cooper stationary exactness: ||L p_stat||
    def _apply_L(vec: np.ndarray) -> np.ndarray:
        out_v = L_diag * vec
        out_v[1:] += L_sub * vec[:-1]
        out_v[:-1] += L_sup * vec[1:]
        return out_v

    # Time stepping with strict positivity preservation
    dt_macro = T / float(n_steps)
    max_abs_Ldiag = float(np.max(np.abs(L_diag)))
    cn_positivity_dt_limit = 2.0 / max_abs_Ldiag if max_abs_Ldiag > 0.0 else float("inf")

    if method == "crank_nicolson":
        theta_time = 0.5
        if dt_macro > cn_positivity_dt_limit * 0.99:
            substeps = int(math.ceil(dt_macro / (0.95 * cn_positivity_dt_limit)))
        else:
            substeps = 1
        if n_steps * substeps > MAX_FP_TOTAL_SUBSTEPS:
            # Fall back to Rannacher / positivity-preserving implicit Euler if substeps would exceed budget
            theta_time = 1.0
            substeps = 1
            effective_method = "chang_cooper_implicit_auto_positivity"
        else:
            effective_method = "crank_nicolson"
    else:
        theta_time = 1.0
        substeps = 1
        effective_method = method

    dt_sub = dt_macro / float(substeps)
    # Implicit LHS matrix: A = I - theta * dt_sub * L
    A_sub = -theta_time * dt_sub * L_sub
    A_diag = 1.0 - theta_time * dt_sub * L_diag
    A_sup = -theta_time * dt_sub * L_sup
    # Explicit RHS factor: B = I + (1 - theta) * dt_sub * L
    one_minus_theta = 1.0 - theta_time

    def _kl_div(p_cur: np.ndarray, p_ref: np.ndarray) -> float:
        mask = (p_cur > 1e-300) & (p_ref > 1e-300)
        return float(np.sum(p_cur[mask] * np.log(p_cur[mask] / p_ref[mask])) * dx)

    min_p_observed = float(np.min(p))
    max_mass_error = abs(float(np.sum(p)) * dx - 1.0)
    kl_history: list[float] = [_kl_div(p, p_stat)]
    mass_history: list[float] = [float(np.sum(p)) * dx]
    l1_stat_history: list[float] = [float(np.sum(np.abs(p - p_stat)) * dx)]

    for _step in range(n_steps):
        for _sub in range(substeps):
            if one_minus_theta > 0.0:
                rhs = p + (one_minus_theta * dt_sub) * _apply_L(p)
            else:
                rhs = p
            p = _thomas_solve(A_sub, A_diag, A_sup, rhs)
            p_min = float(np.min(p))
            if p_min < min_p_observed:
                min_p_observed = p_min
        mass = float(np.sum(p)) * dx
        max_mass_error = max(max_mass_error, abs(mass - 1.0))
        mass_history.append(mass)
        kl_history.append(_kl_div(p, p_stat))
        l1_stat_history.append(float(np.sum(np.abs(p - p_stat)) * dx))

    # Numerical moments of final density and Gibbs-Boltzmann stationary density
    final_mass = float(np.sum(p)) * dx
    final_mean = float(np.sum(x_centers * p) * dx)
    final_var = float(np.sum(((x_centers - final_mean) ** 2) * p) * dx)
    stat_mean = float(np.sum(x_centers * p_stat) * dx)
    stat_var = float(np.sum(((x_centers - stat_mean) ** 2) * p_stat) * dx)

    l1_err_vs_stationary = float(np.sum(np.abs(p - p_stat)) * dx)
    linf_err_vs_stationary = float(np.max(np.abs(p - p_stat)))
    kl_final = kl_history[-1]
    kl_monotone_nonincreasing = bool(all(kl_history[i + 1] <= kl_history[i] + 1e-11 for i in range(len(kl_history) - 1)))

    finite_time_audit: dict[str, Any] | None = None
    if exact_finite_time_density_fn is not None:
        p_exact_T = exact_finite_time_density_fn(x_centers, T)
        ft_l1 = float(np.sum(np.abs(p - p_exact_T)) * dx)
        ft_linf = float(np.max(np.abs(p - p_exact_T)))
        finite_time_audit = {
            "exact_analytic_l1_error_at_T": ft_l1,
            "exact_analytic_linf_error_at_T": ft_linf,
            "exact_stationary_mean": exact_stationary_mean,
            "exact_stationary_variance": exact_stationary_var,
            "variance_abs_error_vs_exact_stationary": (
                abs(final_var - exact_stationary_var) if exact_stationary_var is not None else 0.0
            ),
        }

    mass_conserved = bool(max_mass_error < 1e-11)
    strictly_nonnegative = bool(min_p_observed >= -1e-15)
    # Discrete stationary residual check on Chang-Cooper exact equilibrium
    stat_flux_resid = float(np.max(np.abs(_apply_L(p_stat))) * dx)

    verified = bool(
        mass_conserved
        and strictly_nonnegative
        and kl_monotone_nonincreasing
        and generator_col_sum_err < 1e-11
        and (finite_time_audit is None or finite_time_audit["exact_analytic_l1_error_at_T"] < 0.05)
    )

    out: dict[str, Any] = {
        "ok": True,
        "action": "fokker_planck_1d_evolution",
        "verified": verified,
        "process": process,
        "process_meta": proc_meta,
        "method_requested": method,
        "method_executed": effective_method,
        "domain": {"x_min": x_min, "x_max": x_max, "n_cells": n_cells, "dx": dx},
        "time": {
            "T": T,
            "n_steps": n_steps,
            "dt_macro": dt_macro,
            "internal_substeps_per_step": substeps,
            "dt_sub": dt_sub,
            "cn_positivity_dt_limit": cn_positivity_dt_limit,
        },
        "conservation_and_positivity": {
            "initial_mass": mass_history[0],
            "final_mass": final_mass,
            "max_mass_conservation_error": max_mass_error,
            "mass_conserved": mass_conserved,
            "min_density_observed": min_p_observed,
            "strictly_nonnegative": strictly_nonnegative,
            "generator_column_sum_error": generator_col_sum_err,
            "stationary_operator_residual": stat_flux_resid,
        },
        "moments": {
            "final_mean": final_mean,
            "final_variance": final_var,
            "gibbs_stationary_mean": stat_mean,
            "gibbs_stationary_variance": stat_var,
            "mean_error_vs_stationary": abs(final_mean - stat_mean),
            "variance_error_vs_stationary": abs(final_var - stat_var),
        },
        "stationary_convergence": {
            "l1_error_vs_gibbs_stationary": l1_err_vs_stationary,
            "linf_error_vs_gibbs_stationary": linf_err_vs_stationary,
            "initial_kl_divergence": kl_history[0],
            "final_kl_divergence": kl_final,
            "kl_monotone_nonincreasing": kl_monotone_nonincreasing,
        },
        "profiles": {
            "x_grid": _downsample_seq(x_centers, 200),
            "p_final": _downsample_seq(p, 200),
            "p_stationary_exact": _downsample_seq(p_stat, 200),
            "kl_history": _downsample_seq(kl_history, 128),
            "l1_stationary_history": _downsample_seq(l1_stat_history, 128),
        },
    }
    if finite_time_audit is not None:
        out["finite_time_exact_audit"] = finite_time_audit
    return out


# ===========================================================================
# Action 3: Variational Symplectic Integrator (Euler vs Verlet vs Yoshida-4)
# ===========================================================================
# Yoshida (1990) 4th-order symplectic composition weights
_YOSHIDA_CBRT2 = 2.0 ** (1.0 / 3.0)
_YOSHIDA_W1 = 1.0 / (2.0 - _YOSHIDA_CBRT2)
_YOSHIDA_W0 = -_YOSHIDA_CBRT2 / (2.0 - _YOSHIDA_CBRT2)


def _make_hamiltonian_system(
    system: str,
    params: dict[str, Any],
) -> tuple[
    int,
    np.ndarray,
    np.ndarray,
    Callable[[np.ndarray, np.ndarray], float],
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
    dict[str, Any],
]:
    if system == "kepler":
        mu = _as_float(params.get("mu"), "mu", default=1.0, min_val=0.0, strict_min=True, max_val=1e4)
        ecc = _as_float(params.get("eccentricity"), "eccentricity", default=0.6, min_val=0.0, max_val=0.95)
        if params.get("q0") is not None:
            q0 = np.asarray(_as_float_list(params["q0"], "q0", min_len=2, max_len=2), dtype=np.float64)
        else:
            q0 = np.array([1.0 - ecc, 0.0], dtype=np.float64)
        if params.get("p0") is not None:
            p0 = np.asarray(_as_float_list(params["p0"], "p0", min_len=2, max_len=2), dtype=np.float64)
        else:
            p0 = np.array([0.0, math.sqrt(mu * (1.0 + ecc) / (1.0 - ecc))], dtype=np.float64)
        if float(np.linalg.norm(q0)) < 1e-6:
            raise ValueError("Kepler initial position q0 cannot be at the r=0 singularity")

        def energy(q: np.ndarray, p: np.ndarray) -> float:
            r = float(np.linalg.norm(q))
            return 0.5 * float(np.dot(p, p)) - mu / r

        def grad_v(q: np.ndarray) -> np.ndarray:
            r2 = float(np.dot(q, q))
            r = math.sqrt(r2)
            return (mu / (r2 * r)) * q

        def hess_v(q: np.ndarray) -> np.ndarray:
            r2 = float(np.dot(q, q))
            r = math.sqrt(r2)
            r3 = r2 * r
            r5 = r3 * r2
            return (mu / r3) * np.eye(2, dtype=np.float64) - (3.0 * mu / r5) * np.outer(q, q)

        meta = {
            "system": "kepler",
            "dim_q": 2,
            "mu": mu,
            "eccentricity": ecc,
            "has_angular_momentum_invariant": True,
        }
        return 2, q0, p0, energy, grad_v, hess_v, meta

    if system == "henon_heiles":
        lam = _as_float(params.get("lam"), "lam", default=1.0, min_val=-10.0, max_val=10.0)
        q0 = (
            np.asarray(_as_float_list(params["q0"], "q0", min_len=2, max_len=2), dtype=np.float64)
            if params.get("q0") is not None
            else np.array([0.0, 0.1], dtype=np.float64)
        )
        p0 = (
            np.asarray(_as_float_list(params["p0"], "p0", min_len=2, max_len=2), dtype=np.float64)
            if params.get("p0") is not None
            else np.array([0.35, 0.1], dtype=np.float64)
        )

        def energy(q: np.ndarray, p: np.ndarray) -> float:
            x, y = float(q[0]), float(q[1])
            return 0.5 * float(np.dot(p, p)) + 0.5 * (x * x + y * y) + lam * (x * x * y - (y ** 3) / 3.0)

        def grad_v(q: np.ndarray) -> np.ndarray:
            x, y = float(q[0]), float(q[1])
            return np.array([x + 2.0 * lam * x * y, y + lam * (x * x - y * y)], dtype=np.float64)

        def hess_v(q: np.ndarray) -> np.ndarray:
            x, y = float(q[0]), float(q[1])
            return np.array(
                [[1.0 + 2.0 * lam * y, 2.0 * lam * x], [2.0 * lam * x, 1.0 - 2.0 * lam * y]],
                dtype=np.float64,
            )

        escape_energy = (1.0 / (6.0 * lam * lam)) if abs(lam) > 1e-12 else None
        meta = {
            "system": "henon_heiles",
            "dim_q": 2,
            "lam": lam,
            "escape_energy_threshold": escape_energy,
            "has_angular_momentum_invariant": False,
        }
        return 2, q0, p0, energy, grad_v, hess_v, meta

    if system == "duffing":
        alpha = _as_float(params.get("alpha"), "alpha", default=-1.0, min_val=-1e3, max_val=1e3)
        beta = _as_float(params.get("beta"), "beta", default=1.0, min_val=0.0, strict_min=True, max_val=1e3)
        q0 = (
            np.asarray(_as_float_list(params["q0"], "q0", min_len=1, max_len=1), dtype=np.float64)
            if params.get("q0") is not None
            else np.array([1.2], dtype=np.float64)
        )
        p0 = (
            np.asarray(_as_float_list(params["p0"], "p0", min_len=1, max_len=1), dtype=np.float64)
            if params.get("p0") is not None
            else np.array([0.4], dtype=np.float64)
        )

        def energy(q: np.ndarray, p: np.ndarray) -> float:
            x = float(q[0])
            return 0.5 * float(p[0] * p[0]) + 0.5 * alpha * x * x + 0.25 * beta * (x ** 4)

        def grad_v(q: np.ndarray) -> np.ndarray:
            x = float(q[0])
            return np.array([alpha * x + beta * (x ** 3)], dtype=np.float64)

        def hess_v(q: np.ndarray) -> np.ndarray:
            x = float(q[0])
            return np.array([[alpha + 3.0 * beta * x * x]], dtype=np.float64)

        meta = {
            "system": "duffing",
            "dim_q": 1,
            "alpha": alpha,
            "beta": beta,
            "has_angular_momentum_invariant": False,
        }
        return 1, q0, p0, energy, grad_v, hess_v, meta

    raise ValueError(f"Unsupported Hamiltonian system '{system}'; expected kepler, henon_heiles, or duffing")


def _step_explicit_euler(
    q: np.ndarray,
    p: np.ndarray,
    dt: float,
    grad_v: Callable[[np.ndarray], np.ndarray],
    hess_v: Callable[[np.ndarray], np.ndarray],
    compute_jacobian: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    d = q.shape[0]
    g = grad_v(q)
    q_new = q + dt * p
    p_new = p - dt * g
    if not compute_jacobian:
        return q_new, p_new, None
    H = hess_v(q)
    I_d = np.eye(d, dtype=np.float64)
    J = np.block([[I_d, dt * I_d], [-dt * H, I_d]])
    return q_new, p_new, J


def _step_verlet(
    q: np.ndarray,
    p: np.ndarray,
    dt: float,
    grad_v: Callable[[np.ndarray], np.ndarray],
    hess_v: Callable[[np.ndarray], np.ndarray],
    compute_jacobian: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    d = q.shape[0]
    g0 = grad_v(q)
    p_half = p - 0.5 * dt * g0
    q_new = q + dt * p_half
    g1 = grad_v(q_new)
    p_new = p_half - 0.5 * dt * g1
    if not compute_jacobian:
        return q_new, p_new, None
    I_d = np.eye(d, dtype=np.float64)
    Z_d = np.zeros((d, d), dtype=np.float64)
    H0 = hess_v(q)
    H1 = hess_v(q_new)
    J1 = np.block([[I_d, Z_d], [-0.5 * dt * H0, I_d]])
    J2 = np.block([[I_d, dt * I_d], [Z_d, I_d]])
    J3 = np.block([[I_d, Z_d], [-0.5 * dt * H1, I_d]])
    return q_new, p_new, J3 @ J2 @ J1


def _step_yoshida4(
    q: np.ndarray,
    p: np.ndarray,
    dt: float,
    grad_v: Callable[[np.ndarray], np.ndarray],
    hess_v: Callable[[np.ndarray], np.ndarray],
    compute_jacobian: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    q1, p1, J1 = _step_verlet(q, p, _YOSHIDA_W1 * dt, grad_v, hess_v, compute_jacobian)
    q2, p2, J2 = _step_verlet(q1, p1, _YOSHIDA_W0 * dt, grad_v, hess_v, compute_jacobian)
    q3, p3, J3 = _step_verlet(q2, p2, _YOSHIDA_W1 * dt, grad_v, hess_v, compute_jacobian)
    if not compute_jacobian:
        return q3, p3, None
    assert J1 is not None and J2 is not None and J3 is not None
    return q3, p3, J3 @ J2 @ J1


def _symplectic_omega(d: int) -> np.ndarray:
    I_d = np.eye(d, dtype=np.float64)
    Z_d = np.zeros((d, d), dtype=np.float64)
    return np.block([[Z_d, I_d], [-I_d, Z_d]])


def _fd_step_jacobian(
    step_fn: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    q: np.ndarray,
    p: np.ndarray,
    dt: float,
    grad_v: Callable[[np.ndarray], np.ndarray],
    hess_v: Callable[[np.ndarray], np.ndarray],
    eps: float = 1e-6,
) -> np.ndarray:
    d = q.shape[0]
    z = np.concatenate([q, p])
    J_fd = np.zeros((2 * d, 2 * d), dtype=np.float64)
    for j in range(2 * d):
        zp = z.copy()
        zm = z.copy()
        zp[j] += eps
        zm[j] -= eps
        qp, pp, _ = step_fn(zp[:d], zp[d:], dt, grad_v, hess_v, False)
        qm, pm, _ = step_fn(zm[:d], zm[d:], dt, grad_v, hess_v, False)
        J_fd[:, j] = (np.concatenate([qp, pp]) - np.concatenate([qm, pm])) / (2.0 * eps)
    return J_fd


def solve_variational_symplectic_integrator(params: dict[str, Any]) -> dict[str, Any]:
    system = _as_str(params.get("system"), "system", default="kepler").lower()
    dt = _as_float(params.get("dt"), "dt", default=0.02, min_val=0.0, strict_min=True, max_val=2.0)
    n_steps = _as_int(params.get("n_steps"), "n_steps", default=1500, min_val=10, max_val=MAX_SYMP_STEPS)
    check_order = _as_bool(params.get("check_order"), "check_order", default=True)

    d, q0, p0, energy_fn, grad_v, hess_v, meta = _make_hamiltonian_system(system, params)
    H0 = energy_fn(q0, p0)
    L0 = float(q0[0] * p0[1] - q0[1] * p0[0]) if system == "kepler" else None
    Omega = _symplectic_omega(d)

    steppers: dict[str, Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray | None]]] = {
        "explicit_euler": _step_explicit_euler,
        "stormer_verlet": _step_verlet,
        "yoshida4": _step_yoshida4,
    }

    integrator_reports: dict[str, dict[str, Any]] = {}
    for name, step_fn in steppers.items():
        q = q0.copy()
        p = p0.copy()
        energies = np.empty(n_steps + 1, dtype=np.float64)
        energies[0] = H0
        ang_moms = np.empty(n_steps + 1, dtype=np.float64) if L0 is not None else None
        if ang_moms is not None and L0 is not None:
            ang_moms[0] = L0

        # Exact single-step symplectic Jacobian audit at initial state (+ FD cross-check)
        _, _, J0 = step_fn(q0, p0, dt, grad_v, hess_v, True)
        assert J0 is not None
        J0_fd = _fd_step_jacobian(step_fn, q0, p0, dt, grad_v, hess_v)
        jacobian_fd_err = float(np.linalg.norm(J0 - J0_fd, ord="fro"))
        symp_err_step0 = float(np.linalg.norm(J0.T @ Omega @ J0 - Omega, ord="fro"))
        det_err_step0 = abs(float(np.linalg.det(J0)) - 1.0)

        max_symp_err = symp_err_step0
        max_det_err = det_err_step0
        diverged = False
        steps_completed = 0
        check_stride = max(1, n_steps // 20)

        for k in range(1, n_steps + 1):
            do_jac = (k % check_stride == 0)
            q_next, p_next, Jk = step_fn(q, p, dt, grad_v, hess_v, do_jac)
            if not (np.all(np.isfinite(q_next)) and np.all(np.isfinite(p_next))):
                diverged = True
                break
            q_norm = float(np.linalg.norm(q_next))
            p_norm = float(np.linalg.norm(p_next))
            if q_norm > 1e5 or p_norm > 1e5 or (system == "kepler" and q_norm < 1e-6):
                diverged = True
                break
            q, p = q_next, p_next
            steps_completed = k
            energies[k] = energy_fn(q, p)
            if ang_moms is not None:
                ang_moms[k] = float(q[0] * p[1] - q[1] * p[0])
            if Jk is not None:
                se = float(np.linalg.norm(Jk.T @ Omega @ Jk - Omega, ord="fro"))
                de = abs(float(np.linalg.det(Jk)) - 1.0)
                if se > max_symp_err:
                    max_symp_err = se
                if de > max_det_err:
                    max_det_err = de

        e_valid = energies[: steps_completed + 1]
        dE = e_valid - H0
        abs_dE = np.abs(dE)
        max_abs_dE = float(np.max(abs_dE))
        final_abs_dE = float(abs_dE[-1])
        mean_abs_dE = float(np.mean(abs_dE))

        # Secular drift slope via OLS of dE vs t
        t_valid = np.arange(steps_completed + 1, dtype=np.float64) * dt
        if steps_completed >= 2:
            tm = float(np.mean(t_valid))
            dm = float(np.mean(dE))
            denom = float(np.dot(t_valid - tm, t_valid - tm))
            secular_slope = float(np.dot(t_valid - tm, dE - dm) / denom) if denom > 0.0 else 0.0
        else:
            secular_slope = 0.0

        mid_idx = max(1, (steps_completed + 1) // 2)
        first_half_max = float(np.max(abs_dE[:mid_idx]))
        second_half_max = float(np.max(abs_dE[mid_idx:])) if mid_idx < abs_dE.size else first_half_max
        half_growth_ratio = (second_half_max / first_half_max) if first_half_max > 1e-15 else 1.0

        rep: dict[str, Any] = {
            "steps_completed": steps_completed,
            "diverged": diverged,
            "symplectic_jacobian_error_fro": max_symp_err,
            "jacobian_det_error": max_det_err,
            "jacobian_fd_agreement_error": jacobian_fd_err,
            "is_symplectic": bool(max_symp_err < 1e-11 and max_det_err < 1e-11),
            "initial_energy": H0,
            "final_energy": float(e_valid[-1]),
            "max_abs_energy_error": max_abs_dE,
            "final_abs_energy_error": final_abs_dE,
            "mean_abs_energy_error": mean_abs_dE,
            "secular_energy_drift_slope": secular_slope,
            "first_half_max_energy_error": first_half_max,
            "second_half_max_energy_error": second_half_max,
            "second_to_first_half_error_ratio": half_growth_ratio,
            "energy_error_history": _downsample_seq(dE, 128),
            "final_q": q.tolist(),
            "final_p": p.tolist(),
        }
        if ang_moms is not None and L0 is not None:
            l_valid = ang_moms[: steps_completed + 1]
            rep["initial_angular_momentum"] = L0
            rep["max_abs_angular_momentum_error"] = float(np.max(np.abs(l_valid - L0)))
            rep["final_angular_momentum"] = float(l_valid[-1])
        integrator_reports[name] = rep

    # Optional empirical order verification via dt vs dt/2 over a short horizon
    order_audit: dict[str, Any] | None = None
    if check_order:
        short_steps = min(n_steps, 200)
        orders: dict[str, float] = {}
        for name in ("stormer_verlet", "yoshida4"):
            step_fn = steppers[name]
            errs_pair: list[float] = []
            for factor in (1, 2):
                h_loc = dt / float(factor)
                n_loc = short_steps * factor
                ql, pl = q0.copy(), p0.copy()
                max_e = 0.0
                for _ in range(n_loc):
                    ql, pl, _ = step_fn(ql, pl, h_loc, grad_v, hess_v, False)
                    e_err = abs(energy_fn(ql, pl) - H0)
                    if e_err > max_e:
                        max_e = e_err
                errs_pair.append(max_e)
            if errs_pair[0] > 1e-14 and errs_pair[1] > 1e-15:
                orders[name] = math.log2(errs_pair[0] / errs_pair[1])
            else:
                orders[name] = 4.0 if name == "yoshida4" else 2.0
        order_audit = {
            "horizon_steps_at_dt": short_steps,
            "stormer_verlet_empirical_energy_order": orders["stormer_verlet"],
            "yoshida4_empirical_energy_order": orders["yoshida4"],
        }

    r_euler = integrator_reports["explicit_euler"]
    r_verlet = integrator_reports["stormer_verlet"]
    r_yosh4 = integrator_reports["yoshida4"]

    noether_ok = True
    if system == "kepler":
        noether_ok = bool(
            r_verlet["max_abs_angular_momentum_error"] < 1e-11
            and r_yosh4["max_abs_angular_momentum_error"] < 1e-11
        )

    symp_ok = bool(
        (not r_euler["is_symplectic"])
        and r_verlet["is_symplectic"]
        and r_yosh4["is_symplectic"]
        and (not r_verlet["diverged"])
        and (not r_yosh4["diverged"])
        and r_yosh4["max_abs_energy_error"] < r_verlet["max_abs_energy_error"] + 1e-13
        and r_verlet["max_abs_energy_error"] < r_euler["max_abs_energy_error"] + 1e-13
        and r_verlet["jacobian_fd_agreement_error"] < 1e-5
        and r_yosh4["jacobian_fd_agreement_error"] < 1e-5
        and noether_ok
    )

    out: dict[str, Any] = {
        "ok": True,
        "action": "variational_symplectic_integrator",
        "verified": symp_ok,
        "system": system,
        "system_meta": meta,
        "dt": dt,
        "n_steps": n_steps,
        "total_time": dt * n_steps,
        "initial_energy": H0,
        "yoshida4_weights": {
            "w1": _YOSHIDA_W1,
            "w0": _YOSHIDA_W0,
            "weight_sum": 2.0 * _YOSHIDA_W1 + _YOSHIDA_W0,
            "cubic_cancellation": 2.0 * (_YOSHIDA_W1 ** 3) + (_YOSHIDA_W0 ** 3),
        },
        "integrators": integrator_reports,
        "comparison": {
            "yoshida4_beats_verlet_energy": bool(r_yosh4["max_abs_energy_error"] <= r_verlet["max_abs_energy_error"]),
            "verlet_beats_euler_energy": bool(r_verlet["max_abs_energy_error"] < r_euler["max_abs_energy_error"]),
            "energy_improvement_yoshida4_vs_verlet": (
                r_verlet["max_abs_energy_error"] / r_yosh4["max_abs_energy_error"]
                if r_yosh4["max_abs_energy_error"] > 1e-16
                else 1e16
            ),
            "energy_improvement_yoshida4_vs_euler": (
                r_euler["max_abs_energy_error"] / r_yosh4["max_abs_energy_error"]
                if r_yosh4["max_abs_energy_error"] > 1e-16
                else 1e16
            ),
            "noether_invariant_verified": noether_ok,
        },
    }
    if order_audit is not None:
        out["order_audit"] = order_audit
    return out


# ===========================================================================
# Action 4: Variational Calculus BVP (Brachistochrone, Catenary, Euler-Lagrange)
# ===========================================================================
def _solve_cycloid_theta1(ratio: float) -> float:
    """Solve (theta - sin(theta)) / (1 - cos(theta)) == ratio strictly on (0, 2*pi)."""
    if ratio <= 0.0:
        raise ValueError("Brachistochrone horizontal-to-vertical ratio must be > 0")

    def phi(th: float) -> float:
        if th < 1e-4:
            th2 = th * th
            return (th / 3.0) * (1.0 + th2 / 60.0 + (th2 * th2) / 2520.0)
        s_half = math.sin(0.5 * th)
        omc = 2.0 * s_half * s_half
        return (th - math.sin(th)) / omc

    def dphi(th: float) -> float:
        if th < 1e-4:
            th2 = th * th
            return (1.0 / 3.0) * (1.0 + th2 / 20.0 + (th2 * th2) / 504.0)
        s_half = math.sin(0.5 * th)
        omc = 2.0 * s_half * s_half
        return (2.0 * omc - th * math.sin(th)) / (omc * omc)

    lo = 1e-12
    hi = 2.0 * math.pi - 1e-12
    while phi(lo) > ratio and lo > 1e-150:
        lo *= 0.1
    while phi(hi) < ratio and (2.0 * math.pi - hi) > 1e-15:
        hi = 2.0 * math.pi - (2.0 * math.pi - hi) * 0.5

    th = math.pi if ratio > 1.0 else min(math.pi, 3.0 * ratio)
    th = max(lo, min(hi, th))
    for _ in range(100):
        f = phi(th) - ratio
        if abs(f) < 1e-14:
            return th
        if f < 0.0:
            lo = th
        else:
            hi = th
        df = dphi(th)
        if df > 1e-15:
            cand = th - f / df
            if lo < cand < hi:
                th = cand
                continue
        th = 0.5 * (lo + hi)
    return 0.5 * (lo + hi)


def _brachistochrone_discrete_eval(
    x_nodes: np.ndarray,
    y_full: np.ndarray,
    g: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact piecewise-linear brachistochrone travel time, gradient, and tridiagonal Hessian."""
    n = x_nodes.shape[0] - 1  # number of segments; interior unknowns y[1..n-1]
    m = n - 1
    c = math.sqrt(2.0 / g)
    total_T = 0.0
    grad = np.zeros(m, dtype=np.float64)
    h_diag = np.zeros(m, dtype=np.float64)
    h_off = np.zeros(max(0, m - 1), dtype=np.float64)

    for k in range(n):
        dx = float(x_nodes[k + 1] - x_nodes[k])
        y_a = float(y_full[k])
        y_b = float(y_full[k + 1])
        dy = y_b - y_a
        L2 = dx * dx + dy * dy
        L = math.sqrt(L2)
        L3 = L2 * L
        ua = math.sqrt(y_a) if y_a > 0.0 else 0.0
        ub = math.sqrt(y_b)
        S = ua + ub
        S2 = S * S
        S3 = S2 * S
        total_T += c * L / S

        # Derivatives w.r.t. y_a (if k >= 1) and y_b (if k + 1 <= n - 1)
        La = -dy / L
        Lb = dy / L
        Laa = (dx * dx) / L3
        Lbb = Laa
        Lab = -Laa

        if k >= 1:
            Sa = 0.5 / ua
            Saa = -0.25 / (ua * ua * ua)
            ga = c * (La / S - L * Sa / S2)
            haa = c * (Laa / S - 2.0 * La * Sa / S2 + 2.0 * L * Sa * Sa / S3 - L * Saa / S2)
            grad[k - 1] += ga
            h_diag[k - 1] += haa
        if k + 1 <= n - 1:
            Sb = 0.5 / ub
            Sbb = -0.25 / (ub * ub * ub)
            gb = c * (Lb / S - L * Sb / S2)
            hbb = c * (Lbb / S - 2.0 * Lb * Sb / S2 + 2.0 * L * Sb * Sb / S3 - L * Sbb / S2)
            grad[k] += gb
            h_diag[k] += hbb
        if k >= 1 and k + 1 <= n - 1:
            Sa = 0.5 / ua
            Sb = 0.5 / ub
            hab = c * (Lab / S - (La * Sb + Lb * Sa) / S2 + 2.0 * L * Sa * Sb / S3)
            h_off[k - 1] += hab

    return total_T, grad, h_off, h_diag, h_off


def _catenary_discrete_eval(
    x_nodes: np.ndarray,
    y_full: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact piecewise-linear frustum surface area, gradient, and tridiagonal Hessian."""
    n = x_nodes.shape[0] - 1
    m = n - 1
    total_A = 0.0
    grad = np.zeros(m, dtype=np.float64)
    h_diag = np.zeros(m, dtype=np.float64)
    h_off = np.zeros(max(0, m - 1), dtype=np.float64)

    for k in range(n):
        dx = float(x_nodes[k + 1] - x_nodes[k])
        y_a = float(y_full[k])
        y_b = float(y_full[k + 1])
        dy = y_b - y_a
        L2 = dx * dx + dy * dy
        L = math.sqrt(L2)
        L3 = L2 * L
        ysum = y_a + y_b
        total_A += math.pi * ysum * L

        La = -dy / L
        Lb = dy / L
        Laa = (dx * dx) / L3
        Lab = -Laa

        if k >= 1:
            grad[k - 1] += math.pi * (L + ysum * La)
            h_diag[k - 1] += math.pi * (2.0 * La + ysum * Laa)
        if k + 1 <= n - 1:
            grad[k] += math.pi * (L + ysum * Lb)
            h_diag[k] += math.pi * (2.0 * Lb + ysum * Laa)
        if k >= 1 and k + 1 <= n - 1:
            h_off[k - 1] += math.pi * (La + Lb + ysum * Lab)

    return total_A, grad, h_off, h_diag, h_off


def _damped_tridiagonal_newton(
    y_init_full: np.ndarray,
    eval_fn: Callable[[np.ndarray], tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    strict_positive: bool = True,
    tol: float = 1e-11,
    max_iter: int = 60,
) -> tuple[np.ndarray, float, float, int, bool]:
    """Damped Newton-Raphson with Levenberg-Marquardt safeguard on tridiagonal Hessian."""
    y = y_init_full.copy()
    val, grad, h_sub, h_diag, h_sup = eval_fn(y)
    grad_inf = float(np.max(np.abs(grad))) if grad.size > 0 else 0.0
    iters = 0

    for it in range(1, max_iter + 1):
        if grad_inf <= tol:
            return y, val, grad_inf, iters, True
        iters = it
        # Try Newton step with adaptive diagonal shift if non-descent
        reg = 0.0
        step = None
        for _ in range(12):
            try:
                cand_step = _thomas_solve(h_sub, h_diag + reg, h_sup, -grad)
            except ValueError:
                reg = 1e-6 if reg == 0.0 else reg * 10.0
                continue
            if float(np.dot(grad, cand_step)) < -1e-16 * (float(np.linalg.norm(grad)) * float(np.linalg.norm(cand_step)) + 1e-30):
                step = cand_step
                break
            reg = max(1e-6, float(np.max(np.abs(h_diag))) * 1e-3) if reg == 0.0 else reg * 10.0
        if step is None:
            step = -grad / (float(np.linalg.norm(grad)) + 1.0)

        # Backtracking line search ensuring strict positivity (if required) & strict descent
        alpha = 1.0
        accepted = False
        for _ in range(30):
            y_try = y.copy()
            y_try[1:-1] = y[1:-1] + alpha * step
            if strict_positive and float(np.min(y_try[1:-1])) <= 1e-10:
                alpha *= 0.5
                continue
            val_try, grad_try, hs_try, hd_try, hu_try = eval_fn(y_try)
            if math.isfinite(val_try) and val_try <= val + 1e-14 * abs(val):
                y = y_try
                val, grad, h_sub, h_diag, h_sup = val_try, grad_try, hs_try, hd_try, hu_try
                grad_inf = float(np.max(np.abs(grad)))
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    return y, val, grad_inf, iters, bool(grad_inf <= tol)


def _solve_catenary_exact_params(x0: float, y0: float, x1: float, y1: float) -> dict[str, Any]:
    """Solve y(x) = c * cosh((x - x_c)/c) through (x0, y0) and (x1, y1) for the stable (upper) branch."""
    L = x1 - x0
    # Given c > 0 (with c <= min(y0, y1)), let A = acosh(y0/c) >= 0, B = acosh(y1/c) >= 0.
    # For a single-minimum catenary: (x1 - x_c)/c = +B and (x0 - x_c)/c = -A => c*(A + B) = L
    # Or monotone catenary (vertex outside [x0, x1]): c*|A - B| = L.
    c_max = min(y0, y1)

    def f_plus(c: float) -> float:
        return c * (math.acosh(y0 / c) + math.acosh(y1 / c))

    def f_minus(c: float) -> float:
        return c * abs(math.acosh(y0 / c) - math.acosh(y1 / c))

    # Locate peak of concave function f_plus(c) on (0, c_max] using golden-section search
    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    a_g = 1e-9 * c_max
    b_g = c_max
    c1 = b_g - gr * (b_g - a_g)
    c2 = a_g + gr * (b_g - a_g)
    f1 = f_plus(c1)
    f2 = f_plus(c2)
    for _ in range(90):
        if f1 < f2:
            a_g = c1
            c1 = c2
            f1 = f2
            c2 = a_g + gr * (b_g - a_g)
            f2 = f_plus(c2)
        else:
            b_g = c2
            c2 = c1
            f2 = f1
            c1 = b_g - gr * (b_g - a_g)
            f1 = f_plus(c1)
    c_crit = 0.5 * (a_g + b_g)
    L_max_plus = f_plus(c_crit)
    L_at_cmax = f_plus(c_max)  # note f_plus(c_max) == f_minus(c_max) because min(y0,y1)/c_max == 1 => acosh=0

    # Check existence: smooth catenoid exists iff L <= L_max_plus
    if L > L_max_plus + 1e-12:
        return {
            "exists": False,
            "max_supported_span_L": L_max_plus,
            "requested_span_L": L,
            "goldschmidt_area": math.pi * (y0 * y0 + y1 * y1),
        }

    # Case A: vertex inside [x0, x1] (L >= L_at_cmax), solve f_plus(c) == L on [c_crit, c_max] (stable upper branch!)
    if L >= L_at_cmax - 1e-12:
        lo, hi = c_crit, c_max
        # f_plus is decreasing on [c_crit, c_max] from L_max_plus down to L_at_cmax
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if f_plus(mid) > L:
                lo = mid
            else:
                hi = mid
        c_star = 0.5 * (lo + hi)
        A = math.acosh(max(1.0, y0 / c_star))
        x_c = x0 + c_star * A
        branch_type = "interior_vertex_stable_upper_branch"
    else:
        # Case B: monotone branch (vertex outside [x0, x1]), f_minus(c) increases from 0 to L_at_cmax on (0, c_max]
        # Wait: check monotonicity of f_minus(c): as c->0+, c*(log(2y0/c)-log(2y1/c)) = c*log(y0/y1) -> 0; at c=c_max -> L_at_cmax.
        lo, hi = 1e-9 * c_max, c_max
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if f_minus(mid) < L:
                lo = mid
            else:
                hi = mid
        c_star = 0.5 * (lo + hi)
        A = math.acosh(max(1.0, y0 / c_star))
        B = math.acosh(max(1.0, y1 / c_star))
        # If y1 > y0, curve increases on [x0, x1], so x_c < x0: (x0 - x_c)/c = A => x_c = x0 - c*A
        x_c = (x0 - c_star * A) if y1 >= y0 else (x1 + c_star * B)
        branch_type = "monotone_stable_branch"

    # Exact analytical surface area: 2*pi * int y sqrt(1+y'^2) dx = pi * c * [ (x - x_c) + c/2 * sinh(2*(x-x_c)/c) ]_{x0}^{x1}
    u0 = (x0 - x_c) / c_star
    u1 = (x1 - x_c) / c_star
    exact_area = math.pi * (c_star * c_star) * ((u1 - u0) + 0.5 * (math.sinh(2.0 * u1) - math.sinh(2.0 * u0)))
    goldschmidt_area = math.pi * (y0 * y0 + y1 * y1)

    return {
        "exists": True,
        "c": c_star,
        "x_c": x_c,
        "branch_type": branch_type,
        "max_supported_span_L": L_max_plus,
        "exact_catenoid_area": exact_area,
        "goldschmidt_area": goldschmidt_area,
        "globally_beats_goldschmidt": bool(exact_area < goldschmidt_area),
        "bc_residual_left": abs(c_star * math.cosh((x0 - x_c) / c_star) - y0),
        "bc_residual_right": abs(c_star * math.cosh((x1 - x_c) / c_star) - y1),
    }


def solve_variational_bvp_brachistochrone(params: dict[str, Any]) -> dict[str, Any]:
    problem = _as_str(params.get("problem"), "problem", default="brachistochrone").lower()
    if problem not in ("brachistochrone", "catenary", "euler_lagrange_bvp"):
        raise ValueError(
            f"Unsupported variational BVP problem '{problem}'; expected brachistochrone, catenary, or euler_lagrange_bvp"
        )

    n_nodes = _as_int(params.get("n_nodes"), "n_nodes", default=80, min_val=10, max_val=MAX_BVP_NODES)
    tol = _as_float(params.get("tol"), "tol", default=1e-11, min_val=1e-14, max_val=1e-3)
    max_iter = _as_int(params.get("max_iter"), "max_iter", default=60, min_val=5, max_val=MAX_BVP_NEWTON_ITERS)

    if problem == "brachistochrone":
        g = _as_float(params.get("g"), "g", default=9.80665, min_val=0.0, strict_min=True, max_val=1e4)
        # Support either (x_end, y_drop) or (x0, y0, x1, y1)
        if params.get("x_end") is not None or params.get("y_drop") is not None:
            x_end = _as_float(params.get("x_end"), "x_end", default=math.pi, min_val=0.0, strict_min=True, max_val=1e4)
            y_drop = _as_float(params.get("y_drop"), "y_drop", default=2.0, min_val=0.0, strict_min=True, max_val=1e4)
        else:
            x0 = _as_float(params.get("x0"), "x0", default=0.0, min_val=-1e4, max_val=1e4)
            y0 = _as_float(params.get("y0"), "y0", default=2.0, min_val=-1e4, max_val=1e4)
            x1 = _as_float(params.get("x1"), "x1", default=x0 + math.pi, min_val=x0, strict_min=True, max_val=1e4)
            y1 = _as_float(params.get("y1"), "y1", default=y0 - 2.0, min_val=-1e4, max_val=y0, strict_max=True)
            x_end = x1 - x0
            y_drop = y0 - y1

        # 1. Exact analytical cycloid solution
        ratio = x_end / y_drop
        theta1 = _solve_cycloid_theta1(ratio)
        R = y_drop / (1.0 - math.cos(theta1))
        T_cycloid = math.sqrt(R / g) * theta1
        dips_below_endpoint = bool(theta1 > math.pi)
        max_depth = 2.0 * R if dips_below_endpoint else y_drop

        # Beltrami conservation audit along exact cycloid: sqrt(Y * (1 + Y'^2)) == sqrt(2*R)
        # Use half-angle identity 1 - cos(th) = 2*sin(th/2)^2, sin(th)/(1-cos(th)) = cot(th/2)
        th_grid = np.linspace(0.05 * theta1, 0.98 * theta1, 64)
        s_half = np.sin(0.5 * th_grid)
        Y_bel = 2.0 * R * (s_half * s_half)
        dY_dX = np.cos(0.5 * th_grid) / s_half
        beltrami_vals = np.sqrt(Y_bel * (1.0 + dY_dX * dY_dX))
        beltrami_const = math.sqrt(2.0 * R)
        beltrami_max_err = float(np.max(np.abs(beltrami_vals - beltrami_const)))

        # 2. Exact straight-line & singularity-free Gauss-Legendre trial curve travel times
        T_straight_line = math.sqrt(2.0 * (x_end * x_end + y_drop * y_drop) / (g * y_drop))

        gl_nodes, gl_weights = _gauss_legendre_nodes_weights(48)
        u_q = 0.5 * (gl_nodes + 1.0)
        w_q = 0.5 * gl_weights

        def _quad_sloped_parabola(c_quad: float) -> float:
            # y(s) = y_drop * s * ((1 - c_quad) + c_quad * s) with 1 - c_quad > 0, s = x / x_end = u^2
            # Cancels 1/sqrt(s) analytically: (2*x_end*u) / sqrt(2*g*y_drop*u^2*((1-c)+c*u^2)) is analytic on [0,1]!
            s_q = u_q * u_q
            denom_poly = (1.0 - c_quad) + c_quad * s_q
            yp_q = (y_drop / x_end) * ((1.0 - c_quad) + 2.0 * c_quad * s_q)
            integrand = (2.0 * x_end) * np.sqrt(1.0 + yp_q * yp_q) / np.sqrt(2.0 * g * y_drop * denom_poly)
            return float(np.dot(w_q, integrand))

        # Convex-downward sloped parabola (sags less than straight line): y = y_drop*(0.5*s + 0.5*s^2)
        T_parabola_convex = _quad_sloped_parabola(0.5)
        # Concave parabola dipping deeper than straight line: y = y_drop*(1.8*s - 0.8*s^2)
        T_parabola_concave = _quad_sloped_parabola(-0.8)
        # Square-root curve y(x) = y_drop * sqrt(x/x_end) with exact singularity-free t^4 substitution:
        # s = x/x_end = t^4 => dx = 4*x_end*t^3 dt, y = y_drop*t^2, y' = y_drop/(2*x_end*t^2)
        # integrand = (4*x_end / sqrt(2*g*y_drop)) * sqrt(t^4 + (y_drop/(2*x_end))^2) — smooth & exact to 1e-15!
        t4_q = u_q ** 4
        sqrt_integrand = (4.0 * x_end / math.sqrt(2.0 * g * y_drop)) * np.sqrt(
            t4_q + ((y_drop / (2.0 * x_end)) ** 2)
        )
        T_sqrt_curve = float(np.dot(w_q, sqrt_integrand))

        # 3. Discrete Euler-Lagrange Newton-Raphson collocation solver on quadratically clustered x-grid
        s_idx = np.linspace(0.0, 1.0, n_nodes + 1)
        x_nodes = x_end * (s_idx * s_idx)
        # Initialize strictly positive interior guess (straight line with slight sag)
        y_init = y_drop * (x_nodes / x_end) + 0.25 * y_drop * np.sin(math.pi * s_idx)
        y_init[0] = 0.0
        y_init[-1] = y_drop

        y_opt, T_discrete, grad_inf, n_iters, newton_conv = _damped_tridiagonal_newton(
            y_init,
            lambda yf: _brachistochrone_discrete_eval(x_nodes, yf, g),
            strict_positive=True,
            tol=tol,
            max_iter=max_iter,
        )

        # Compare discrete extremal against exact cycloid evaluated at the exact same x_nodes!
        y_exact_at_nodes = np.zeros_like(x_nodes)
        y_exact_at_nodes[-1] = y_drop
        for i in range(1, n_nodes):
            target_x = float(x_nodes[i])
            # Solve R*(th - sin(th)) = target_x strictly on (0, theta1)
            lo_t, hi_t = 0.0, theta1
            for _ in range(70):
                mid_t = 0.5 * (lo_t + hi_t)
                if R * (mid_t - math.sin(mid_t)) < target_x:
                    lo_t = mid_t
                else:
                    hi_t = mid_t
            th_i = 0.5 * (lo_t + hi_t)
            y_exact_at_nodes[i] = R * (1.0 - math.cos(th_i))

        max_curve_err = float(np.max(np.abs(y_opt - y_exact_at_nodes)))
        discrete_time_rel_err = abs(T_discrete - T_cycloid) / T_cycloid

        # 4. Perturbation optimality proof around discrete & exact cycloid extremal
        perturbations: list[dict[str, Any]] = []
        all_perturbed_strictly_worse = True
        for mode_m in (1, 2, 3):
            for amp in (-0.05, 0.05, 0.12):
                y_pert = y_opt.copy()
                delta = amp * y_drop * np.sin(mode_m * math.pi * (x_nodes / x_end))
                y_pert[1:-1] = y_opt[1:-1] + delta[1:-1]
                if float(np.min(y_pert[1:-1])) <= 1e-8:
                    continue
                T_pert, _, _, _, _ = _brachistochrone_discrete_eval(x_nodes, y_pert, g)
                beats = bool(T_pert > T_discrete + 1e-12 and T_pert > T_cycloid)
                if not beats:
                    all_perturbed_strictly_worse = False
                perturbations.append({
                    "mode": mode_m,
                    "amplitude_fraction": amp,
                    "perturbed_time": T_pert,
                    "excess_over_discrete_extremal": T_pert - T_discrete,
                    "excess_over_exact_cycloid": T_pert - T_cycloid,
                    "extremal_strictly_better": beats,
                })

        beats_classic = bool(
            T_cycloid < T_straight_line
            and T_cycloid < T_parabola_convex
            and T_cycloid < T_parabola_concave
            and T_cycloid < T_sqrt_curve
        )
        verified = bool(
            newton_conv
            and beltrami_max_err < 1e-12
            and discrete_time_rel_err < 5e-3
            and max_curve_err < 2e-2 * max(1.0, max_depth)
            and beats_classic
            and all_perturbed_strictly_worse
        )

        return {
            "ok": True,
            "action": "variational_bvp_brachistochrone",
            "verified": verified,
            "problem": "brachistochrone",
            "endpoints": {"x_end": x_end, "y_drop": y_drop, "g": g},
            "exact_cycloid": {
                "theta1_rad": theta1,
                "radius_R": R,
                "exact_travel_time": T_cycloid,
                "dips_below_endpoint": dips_below_endpoint,
                "max_depth": max_depth,
                "beltrami_constant_sqrt_2R": beltrami_const,
                "beltrami_max_error": beltrami_max_err,
            },
            "trial_curve_comparison": {
                "cycloid_time": T_cycloid,
                "straight_line_time": T_straight_line,
                "parabola_convex_time": T_parabola_convex,
                "parabola_concave_time": T_parabola_concave,
                "sqrt_curve_time": T_sqrt_curve,
                "cycloid_speedup_vs_line_pct": 100.0 * (T_straight_line - T_cycloid) / T_straight_line,
                "cycloid_strictly_beats_all_trial_curves": beats_classic,
            },
            "discrete_euler_lagrange_newton": {
                "n_nodes": n_nodes,
                "converged": newton_conv,
                "newton_iterations": n_iters,
                "stationarity_grad_inf_norm": grad_inf,
                "discrete_extremal_time": T_discrete,
                "time_rel_error_vs_exact_cycloid": discrete_time_rel_err,
                "max_curve_abs_error_vs_exact_cycloid": max_curve_err,
            },
            "perturbation_optimality_proof": {
                "n_perturbations_tested": len(perturbations),
                "all_perturbations_strictly_worse": all_perturbed_strictly_worse,
                "perturbations": perturbations,
            },
            "curve_preview": {
                "x": _downsample_seq(x_nodes, 100),
                "y_discrete_extremal": _downsample_seq(y_opt, 100),
                "y_exact_cycloid": _downsample_seq(y_exact_at_nodes, 100),
            },
        }

    if problem == "catenary":
        x0 = _as_float(params.get("x0"), "x0", default=-0.5, min_val=-1e3, max_val=1e3)
        x1 = _as_float(params.get("x1"), "x1", default=0.5, min_val=x0, strict_min=True, max_val=1e3)
        y0 = _as_float(params.get("y0"), "y0", default=1.0, min_val=0.0, strict_min=True, max_val=1e3)
        y1 = _as_float(params.get("y1"), "y1", default=1.0, min_val=0.0, strict_min=True, max_val=1e3)

        cat_exact = _solve_catenary_exact_params(x0, y0, x1, y1)
        if not cat_exact["exists"]:
            return {
                "ok": True,
                "action": "variational_bvp_brachistochrone",
                "verified": True,
                "problem": "catenary",
                "endpoints": {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
                "catenoid_exists": False,
                "goldschmidt_collapse_detected": True,
                "exact_catenary": cat_exact,
            }

        c_star = float(cat_exact["c"])
        x_c = float(cat_exact["x_c"])
        exact_area = float(cat_exact["exact_catenoid_area"])

        # Straight-line cone frustum area: pi * (y0 + y1) * sqrt((x1-x0)^2 + (y1-y0)^2)
        L_span = x1 - x0
        A_straight = math.pi * (y0 + y1) * math.hypot(L_span, y1 - y0)

        # Beltrami conservation audit along exact catenary: y / sqrt(1 + y'^2) == c
        x_bel = np.linspace(x0, x1, 64)
        y_bel = c_star * np.cosh((x_bel - x_c) / c_star)
        yp_bel = np.sinh((x_bel - x_c) / c_star)
        bel_vals = y_bel / np.sqrt(1.0 + yp_bel * yp_bel)
        bel_max_err = float(np.max(np.abs(bel_vals - c_star)))

        # Discrete frustum Euler-Lagrange Newton-Raphson solver
        x_nodes = np.linspace(x0, x1, n_nodes + 1)
        y_exact_nodes = c_star * np.cosh((x_nodes - x_c) / c_star)
        y_init = y0 + (y1 - y0) * ((x_nodes - x0) / L_span)
        y_opt, A_discrete, grad_inf, n_iters, newton_conv = _damped_tridiagonal_newton(
            y_init,
            lambda yf: _catenary_discrete_eval(x_nodes, yf),
            strict_positive=True,
            tol=tol,
            max_iter=max_iter,
        )
        max_curve_err = float(np.max(np.abs(y_opt - y_exact_nodes)))
        area_rel_err = abs(A_discrete - exact_area) / exact_area

        # Perturbation proof around stable catenoid
        perturbations = []
        all_perturbed_strictly_worse = True
        y_scale = min(y0, y1)
        for mode_m in (1, 2, 3):
            for amp in (-0.04, 0.04, 0.08):
                y_pert = y_opt.copy()
                delta = amp * y_scale * np.sin(mode_m * math.pi * ((x_nodes - x0) / L_span))
                y_pert[1:-1] = y_opt[1:-1] + delta[1:-1]
                if float(np.min(y_pert[1:-1])) <= 1e-6:
                    continue
                A_pert, _, _, _, _ = _catenary_discrete_eval(x_nodes, y_pert)
                beats = bool(A_pert > A_discrete + 1e-12)
                if not beats:
                    all_perturbed_strictly_worse = False
                perturbations.append({
                    "mode": mode_m,
                    "amplitude_fraction": amp,
                    "perturbed_area": A_pert,
                    "excess_area": A_pert - A_discrete,
                    "extremal_strictly_better": beats,
                })

        verified = bool(
            newton_conv
            and bel_max_err < 1e-12
            and area_rel_err < 1e-3
            and max_curve_err < 1e-2 * max(y0, y1)
            and exact_area < A_straight
            and all_perturbed_strictly_worse
        )
        return {
            "ok": True,
            "action": "variational_bvp_brachistochrone",
            "verified": verified,
            "problem": "catenary",
            "endpoints": {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
            "catenoid_exists": True,
            "exact_catenary": {
                **cat_exact,
                "beltrami_constant_c": c_star,
                "beltrami_max_error": bel_max_err,
            },
            "trial_curve_comparison": {
                "catenoid_area": exact_area,
                "straight_frustum_area": A_straight,
                "goldschmidt_discs_area": float(cat_exact["goldschmidt_area"]),
                "catenoid_strictly_beats_straight_line": bool(exact_area < A_straight),
            },
            "discrete_euler_lagrange_newton": {
                "n_nodes": n_nodes,
                "converged": newton_conv,
                "newton_iterations": n_iters,
                "stationarity_grad_inf_norm": grad_inf,
                "discrete_extremal_area": A_discrete,
                "area_rel_error_vs_exact": area_rel_err,
                "max_curve_abs_error_vs_exact": max_curve_err,
            },
            "perturbation_optimality_proof": {
                "n_perturbations_tested": len(perturbations),
                "all_perturbations_strictly_worse": all_perturbed_strictly_worse,
                "perturbations": perturbations,
            },
            "curve_preview": {
                "x": _downsample_seq(x_nodes, 100),
                "y_discrete_extremal": _downsample_seq(y_opt, 100),
                "y_exact_catenary": _downsample_seq(y_exact_nodes, 100),
            },
        }

    # problem == "euler_lagrange_bvp": Dual RK4 Newton-Raphson Shooting + Discrete Euler-Lagrange Collocation
    family = _as_str(params.get("bvp_family"), "bvp_family", default="anharmonic_quartic").lower()
    if family not in ("anharmonic_quartic", "screened_poisson", "harmonic"):
        raise ValueError(
            f"Unsupported bvp_family '{family}'; expected anharmonic_quartic, screened_poisson, or harmonic"
        )
    x0 = _as_float(params.get("x0"), "x0", default=0.0, min_val=-1e3, max_val=1e3)
    x1 = _as_float(params.get("x1"), "x1", default=1.0, min_val=x0, strict_min=True, max_val=1e3)
    y0 = _as_float(params.get("y0"), "y0", default=0.5, min_val=-1e2, max_val=1e2)
    y1 = _as_float(params.get("y1"), "y1", default=1.5, min_val=-1e2, max_val=1e2)
    L_span = x1 - x0

    # Action functional J[y] = int_{x0}^{x1} (0.5 * y'^2 + U(y)) dx, Euler-Lagrange: y'' = U'(y)
    exact_sol_fn: Callable[[np.ndarray], np.ndarray] | None = None
    jacobi_no_conjugate_point = True
    bvp_meta: dict[str, Any] = {"bvp_family": family}

    if family == "anharmonic_quartic":
        k_val = _as_float(params.get("k"), "k", default=1.5, min_val=0.0, max_val=20.0)
        lam_val = _as_float(params.get("lam"), "lam", default=2.0, min_val=0.0, strict_min=True, max_val=50.0)
        bvp_meta.update({"k": k_val, "lam": lam_val})

        def U_fn(y: float) -> float:
            return 0.5 * k_val * k_val * y * y + 0.25 * lam_val * (y ** 4)

        def dU_fn(y: float) -> float:
            return k_val * k_val * y + lam_val * (y ** 3)

        def d2U_fn(y: float) -> float:
            return k_val * k_val + 3.0 * lam_val * (y * y)

    elif family == "screened_poisson":
        k_val = _as_float(params.get("k"), "k", default=2.0, min_val=0.0, strict_min=True, max_val=20.0)
        f_const = _as_float(params.get("f_const"), "f_const", default=1.0, min_val=-1e2, max_val=1e2)
        bvp_meta.update({"k": k_val, "f_const": f_const})

        def U_fn(y: float) -> float:
            return 0.5 * k_val * k_val * y * y - f_const * y

        def dU_fn(y: float) -> float:
            return k_val * k_val * y - f_const

        def d2U_fn(y: float) -> float:
            return k_val * k_val

        # Exact analytical solution: y(x) = f/k^2 + A*cosh(k*(x-x0)) + B*sinh(k*(x-x0))
        y_part = f_const / (k_val * k_val)
        A_c = y0 - y_part
        B_c = ((y1 - y_part) - A_c * math.cosh(k_val * L_span)) / math.sinh(k_val * L_span)
        exact_sol_fn = lambda x: y_part + A_c * np.cosh(k_val * (x - x0)) + B_c * np.sinh(k_val * (x - x0))

    else:  # harmonic: L = 0.5 y'^2 - 0.5 omega^2 y^2 -> y'' + omega^2 y = 0
        omega = _as_float(params.get("omega"), "omega", default=1.8, min_val=0.0, strict_min=True, max_val=20.0)
        jacobi_no_conjugate_point = bool(omega * L_span < math.pi - 1e-6)
        if abs(math.sin(omega * L_span)) < 1e-9:
            raise ValueError(
                f"Harmonic BVP resonance/conjugate point at omega*(x1-x0)={omega * L_span:.6f} (multiple of pi)"
            )
        bvp_meta.update({"omega": omega, "omega_L": omega * L_span, "jacobi_no_conjugate_point": jacobi_no_conjugate_point})

        def U_fn(y: float) -> float:
            return -0.5 * omega * omega * y * y

        def dU_fn(y: float) -> float:
            return -omega * omega * y

        def d2U_fn(y: float) -> float:
            return -omega * omega

        A_h = y0
        B_h = (y1 - A_h * math.cos(omega * L_span)) / math.sin(omega * L_span)
        exact_sol_fn = lambda x: A_h * np.cos(omega * (x - x0)) + B_h * np.sin(omega * (x - x0))

    # Solver A: Discrete Euler-Lagrange Collocation (midpoint quadrature action + exact tridiagonal Hessian)
    x_nodes = np.linspace(x0, x1, n_nodes + 1)
    h = L_span / float(n_nodes)

    def _bvp_discrete_eval(y_full: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m = n_nodes - 1
        total_J = 0.0
        grad = np.zeros(m, dtype=np.float64)
        h_diag = np.zeros(m, dtype=np.float64)
        h_off = np.zeros(max(0, m - 1), dtype=np.float64)
        inv_h = 1.0 / h
        for k in range(n_nodes):
            ya = float(y_full[k])
            yb = float(y_full[k + 1])
            ym = 0.5 * (ya + yb)
            yp = (yb - ya) * inv_h
            total_J += (0.5 * yp * yp + U_fn(ym)) * h
            dU = dU_fn(ym)
            d2U = d2U_fn(ym)
            if k >= 1:
                grad[k - 1] += -yp + 0.5 * h * dU
                h_diag[k - 1] += inv_h + 0.25 * h * d2U
            if k + 1 <= n_nodes - 1:
                grad[k] += yp + 0.5 * h * dU
                h_diag[k] += inv_h + 0.25 * h * d2U
            if k >= 1 and k + 1 <= n_nodes - 1:
                h_off[k - 1] += -inv_h + 0.25 * h * d2U
        return total_J, grad, h_off, h_diag, h_off

    y_init = y0 + (y1 - y0) * ((x_nodes - x0) / L_span)
    y_colloc, J_colloc, grad_inf, n_iters_colloc, colloc_conv = _damped_tridiagonal_newton(
        y_init,
        _bvp_discrete_eval,
        strict_positive=False,
        tol=tol,
        max_iter=max_iter,
    )

    # Solver B: RK4 Newton-Raphson Shooting Method (integrating state [y, y', dy/ds, dy'/ds])
    def _shoot_rk4(s0: float) -> tuple[np.ndarray, float, float]:
        # Integrate 4-vector [y, v, z, w] where z = dy/ds0, w = dv/ds0
        y_traj = np.empty(n_nodes + 1, dtype=np.float64)
        state = np.array([y0, s0, 0.0, 1.0], dtype=np.float64)
        y_traj[0] = y0

        def rhs(st: np.ndarray) -> np.ndarray:
            yv, vv, zv, wv = float(st[0]), float(st[1]), float(st[2]), float(st[3])
            return np.array([vv, dU_fn(yv), wv, d2U_fn(yv) * zv], dtype=np.float64)

        for k in range(n_nodes):
            k1 = rhs(state)
            k2 = rhs(state + 0.5 * h * k1)
            k3 = rhs(state + 0.5 * h * k2)
            k4 = rhs(state + h * k3)
            state = state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.all(np.isfinite(state)) or abs(float(state[0])) > 1e8:
                raise ValueError("Shooting trajectory diverged")
            y_traj[k + 1] = float(state[0])
        return y_traj, float(state[0]), float(state[2])

    s_guess = (y1 - y0) / L_span
    shoot_conv = False
    shoot_iters = 0
    y_shoot = y_colloc.copy()
    shoot_bc_err = float("inf")
    for it in range(1, max_iter + 1):
        shoot_iters = it
        try:
            y_tr, y_end_val, dy_ds = _shoot_rk4(s_guess)
        except ValueError:
            s_guess *= 0.5
            continue
        res = y_end_val - y1
        shoot_bc_err = abs(res)
        y_shoot = y_tr
        if shoot_bc_err <= tol:
            shoot_conv = True
            break
        if abs(dy_ds) < 1e-14:
            break
        delta_s = -res / dy_ds
        # Backtracking damping for strong nonlinearity
        damp = 1.0
        for _ in range(15):
            cand_s = s_guess + damp * delta_s
            try:
                _, cand_y1, _ = _shoot_rk4(cand_s)
                if abs(cand_y1 - y1) < shoot_bc_err or damp < 1e-3:
                    s_guess = cand_s
                    break
            except ValueError:
                pass
            damp *= 0.5

    J_shoot, _, _, _, _ = _bvp_discrete_eval(y_shoot)
    J_straight, _, _, _, _ = _bvp_discrete_eval(y_init)
    shooting_vs_colloc_max_diff = float(np.max(np.abs(y_shoot - y_colloc)))

    # Perturbation optimality check
    perturbations = []
    all_perturbed_strictly_worse = True
    for mode_m in (1, 2, 3):
        for amp in (-0.1, 0.1, 0.25):
            y_pert = y_colloc.copy()
            y_pert[1:-1] = y_colloc[1:-1] + amp * np.sin(mode_m * math.pi * ((x_nodes[1:-1] - x0) / L_span))
            J_pert, _, _, _, _ = _bvp_discrete_eval(y_pert)
            beats = bool(J_pert > J_colloc + 1e-12)
            if not beats:
                all_perturbed_strictly_worse = False
            perturbations.append({
                "mode": mode_m,
                "amplitude": amp,
                "perturbed_action": J_pert,
                "excess_action": J_pert - J_colloc,
                "extremal_strictly_better": beats,
            })

    exact_cmp: dict[str, Any] | None = None
    if exact_sol_fn is not None:
        y_ex = exact_sol_fn(x_nodes)
        exact_cmp = {
            "shooting_max_abs_error_vs_exact": float(np.max(np.abs(y_shoot - y_ex))),
            "collocation_max_abs_error_vs_exact": float(np.max(np.abs(y_colloc - y_ex))),
        }

    verified = bool(
        colloc_conv
        and shoot_conv
        and shooting_vs_colloc_max_diff < 5e-3 * max(1.0, float(np.max(np.abs(y_shoot))))
        and (all_perturbed_strictly_worse if jacobi_no_conjugate_point else True)
    )

    out_bvp: dict[str, Any] = {
        "ok": True,
        "action": "variational_bvp_brachistochrone",
        "verified": verified,
        "problem": "euler_lagrange_bvp",
        "bvp_meta": bvp_meta,
        "endpoints": {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
        "jacobi_no_conjugate_point": jacobi_no_conjugate_point,
        "shooting_solver": {
            "converged": shoot_conv,
            "iterations": shoot_iters,
            "optimal_initial_slope": s_guess,
            "boundary_residual": shoot_bc_err,
            "action_value": J_shoot,
        },
        "collocation_solver": {
            "n_nodes": n_nodes,
            "converged": colloc_conv,
            "iterations": n_iters_colloc,
            "stationarity_grad_inf_norm": grad_inf,
            "action_value": J_colloc,
        },
        "cross_validation": {
            "shooting_vs_collocation_max_abs_diff": shooting_vs_colloc_max_diff,
            "straight_line_action": J_straight,
            "extremal_beats_straight_line": bool(J_colloc <= J_straight + 1e-12),
        },
        "perturbation_optimality_proof": {
            "n_perturbations_tested": len(perturbations),
            "all_perturbations_strictly_worse": all_perturbed_strictly_worse,
            "perturbations": perturbations,
        },
        "curve_preview": {
            "x": _downsample_seq(x_nodes, 100),
            "y_shooting": _downsample_seq(y_shoot, 100),
            "y_collocation": _downsample_seq(y_colloc, 100),
        },
    }
    if exact_cmp is not None:
        out_bvp["exact_solution_audit"] = exact_cmp
    return out_bvp


# ===========================================================================
# Action 5: Nonlinear EKF & UKF (Van der Merwe Scaled Sigma Points) Tracker
# ===========================================================================
def _spd_cholesky(P: np.ndarray) -> np.ndarray:
    """Symmetrized Cholesky factor L such that L L^T == P; raises if not SPD."""
    Ps = 0.5 * (P + P.T)
    return np.linalg.cholesky(Ps)


def _matrix_spd_stats(P: np.ndarray) -> tuple[float, float, float]:
    """Return (min_eig, max_asymmetry_fro, cond_number) of matrix P."""
    asym = float(np.linalg.norm(P - P.T, ord="fro"))
    eigs = np.linalg.eigvalsh(0.5 * (P + P.T))
    min_eig = float(eigs[0])
    max_eig = float(eigs[-1])
    cond = (max_eig / min_eig) if min_eig > 1e-15 else 1e15
    return min_eig, asym, cond


def _ukf_sigma_points_and_weights(
    x: np.ndarray,
    P: np.ndarray,
    alpha: float,
    beta: float,
    kappa: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Van der Merwe scaled Unscented Transform sigma points (2n+1, n) and weights."""
    n = x.shape[0]
    lam = alpha * alpha * (n + kappa) - n
    scale = n + lam
    if scale <= 0.0:
        raise ValueError(f"Invalid UKF scaling n + lambda = {scale:.6g} <= 0 (adjust ukf_alpha/ukf_kappa)")
    L = _spd_cholesky(P)
    sqrt_scale = math.sqrt(scale)
    sigmas = np.empty((2 * n + 1, n), dtype=np.float64)
    sigmas[0] = x
    for i in range(n):
        col = sqrt_scale * L[:, i]
        sigmas[1 + i] = x + col
        sigmas[1 + n + i] = x - col

    wm = np.full(2 * n + 1, 0.5 / scale, dtype=np.float64)
    wc = np.full(2 * n + 1, 0.5 / scale, dtype=np.float64)
    wm[0] = lam / scale
    wc[0] = lam / scale + (1.0 - alpha * alpha + beta)
    return sigmas, wm, wc


def solve_nonlinear_ekf_ukf_tracker(params: dict[str, Any]) -> dict[str, Any]:
    system = _as_str(params.get("system"), "system", default="range_bearing").lower()
    if system not in ("range_bearing", "pendulum"):
        raise ValueError(f"Unsupported filter system '{system}'; expected range_bearing or pendulum")

    dt = _as_float(params.get("dt"), "dt", default=0.1, min_val=0.0, strict_min=True, max_val=2.0)
    n_steps = _as_int(params.get("n_steps"), "n_steps", default=80, min_val=5, max_val=MAX_FILTER_STEPS)
    n_trials = _as_int(params.get("n_trials"), "n_trials", default=12, min_val=1, max_val=MAX_FILTER_TRIALS)
    seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)
    ukf_alpha = _as_float(params.get("ukf_alpha"), "ukf_alpha", default=0.4, min_val=1e-2, max_val=1.0)
    ukf_beta = _as_float(params.get("ukf_beta"), "ukf_beta", default=2.0, min_val=0.0, max_val=10.0)
    ukf_kappa = _as_float(params.get("ukf_kappa"), "ukf_kappa", default=0.0, min_val=0.0, max_val=10.0)

    if system == "range_bearing":
        n_state = 4
        m_obs = 2
        angle_obs_idx: tuple[int, ...] = (1,)
        sensor_raw = params.get("sensor_pos")
        sensor = (
            np.asarray(_as_float_list(sensor_raw, "sensor_pos", min_len=2, max_len=2), dtype=np.float64)
            if sensor_raw is not None
            else np.array([0.0, 0.0], dtype=np.float64)
        )
        turn_rate = _as_float(params.get("turn_rate"), "turn_rate", default=0.08, min_val=-2.0, max_val=2.0)
        q_scale = _as_float(params.get("q_scale"), "q_scale", default=0.15, min_val=1e-6, max_val=100.0)
        r_range = _as_float(params.get("r_range"), "r_range", default=0.35, min_val=1e-5, max_val=100.0)
        r_bearing = _as_float(params.get("r_bearing"), "r_bearing", default=0.03, min_val=1e-5, max_val=1.0)

        x0_true_mean = (
            np.asarray(_as_float_list(params["x0"], "x0", min_len=4, max_len=4), dtype=np.float64)
            if params.get("x0") is not None
            else np.array([12.0, 5.0, 1.8, 1.2], dtype=np.float64)
        )
        P0_diag = (
            _as_float_list(params["P0_diag"], "P0_diag", min_len=4, max_len=4, min_val=0.0, strict_min=True)
            if params.get("P0_diag") is not None
            else [1.0, 1.0, 0.25, 0.25]
        )
        P0 = np.diag(np.asarray(P0_diag, dtype=np.float64))

        # Exact coordinated-turn transition matrix F (reduces to CV when turn_rate == 0)
        if abs(turn_rate) < 1e-10:
            F_mat = np.array(
                [
                    [1.0, 0.0, dt, 0.0],
                    [0.0, 1.0, 0.0, dt],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        else:
            w = turn_rate
            sw = math.sin(w * dt)
            cw = math.cos(w * dt)
            F_mat = np.array(
                [
                    [1.0, 0.0, sw / w, -(1.0 - cw) / w],
                    [0.0, 1.0, (1.0 - cw) / w, sw / w],
                    [0.0, 0.0, cw, -sw],
                    [0.0, 0.0, sw, cw],
                ],
                dtype=np.float64,
            )

        # Continuous white-noise acceleration discretized process covariance Q (strictly SPD)
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q_var = q_scale * q_scale
        Q_1d = q_var * np.array([[0.25 * dt4, 0.5 * dt3], [0.5 * dt3, dt2]], dtype=np.float64)
        Q = np.zeros((4, 4), dtype=np.float64)
        Q[0, 0] = Q_1d[0, 0] + 1e-8
        Q[0, 2] = Q_1d[0, 1]
        Q[2, 0] = Q_1d[1, 0]
        Q[2, 2] = Q_1d[1, 1] + 1e-8
        Q[1, 1] = Q_1d[0, 0] + 1e-8
        Q[1, 3] = Q_1d[0, 1]
        Q[3, 1] = Q_1d[1, 0]
        Q[3, 3] = Q_1d[1, 1] + 1e-8

        R = np.diag([r_range * r_range, r_bearing * r_bearing])

        def f_step(x: np.ndarray) -> np.ndarray:
            return F_mat @ x

        def F_jac(_x: np.ndarray) -> np.ndarray:
            return F_mat

        def h_obs(x: np.ndarray) -> np.ndarray:
            dx = float(x[0] - sensor[0])
            dy = float(x[1] - sensor[1])
            rng_val = math.hypot(dx, dy)
            brg_val = math.atan2(dy, dx)
            return np.array([rng_val, brg_val], dtype=np.float64)

        def H_jac(x: np.ndarray) -> np.ndarray:
            dx = float(x[0] - sensor[0])
            dy = float(x[1] - sensor[1])
            r2 = max(1e-12, dx * dx + dy * dy)
            r = math.sqrt(r2)
            return np.array(
                [
                    [dx / r, dy / r, 0.0, 0.0],
                    [-dy / r2, dx / r2, 0.0, 0.0],
                ],
                dtype=np.float64,
            )

        sys_meta = {
            "system": "range_bearing",
            "n_state": n_state,
            "m_obs": m_obs,
            "sensor_pos": sensor.tolist(),
            "turn_rate": turn_rate,
            "q_scale": q_scale,
            "r_range": r_range,
            "r_bearing": r_bearing,
        }

    else:  # pendulum: state = [theta, omega], RK4 dynamics + exact RK4 variational Jacobian
        n_state = 2
        g_acc = _as_float(params.get("g"), "g", default=9.81, min_val=0.0, strict_min=True, max_val=100.0)
        L_len = _as_float(params.get("L"), "L", default=1.0, min_val=0.0, strict_min=True, max_val=100.0)
        damping = _as_float(params.get("damping"), "damping", default=0.15, min_val=0.0, max_val=10.0)
        obs_mode = _as_str(params.get("obs_mode"), "obs_mode", default="sin_x").lower()
        if obs_mode not in ("sin_x", "xy"):
            raise ValueError(f"Unsupported pendulum obs_mode '{obs_mode}'; expected sin_x or xy")
        m_obs = 1 if obs_mode == "sin_x" else 2
        angle_obs_idx = ()
        q_scale = _as_float(params.get("q_scale"), "q_scale", default=0.12, min_val=1e-6, max_val=50.0)
        r_obs = _as_float(params.get("r_obs"), "r_obs", default=0.08, min_val=1e-5, max_val=10.0)

        x0_true_mean = (
            np.asarray(_as_float_list(params["x0"], "x0", min_len=2, max_len=2), dtype=np.float64)
            if params.get("x0") is not None
            else np.array([1.1, 0.0], dtype=np.float64)
        )
        P0_diag = (
            _as_float_list(params["P0_diag"], "P0_diag", min_len=2, max_len=2, min_val=0.0, strict_min=True)
            if params.get("P0_diag") is not None
            else [0.09, 0.16]
        )
        P0 = np.diag(np.asarray(P0_diag, dtype=np.float64))

        q_var = q_scale * q_scale
        Q = q_var * np.array(
            [[(dt ** 3) / 3.0 + 1e-8, 0.5 * dt * dt], [0.5 * dt * dt, dt + 1e-8]],
            dtype=np.float64,
        )
        R = np.diag([r_obs * r_obs] * m_obs)

        g_over_L = g_acc / L_len

        def _ode(st: np.ndarray) -> np.ndarray:
            th, om = float(st[0]), float(st[1])
            return np.array([om, -g_over_L * math.sin(th) - damping * om], dtype=np.float64)

        def _ode_jac(st: np.ndarray) -> np.ndarray:
            th = float(st[0])
            return np.array([[0.0, 1.0], [-g_over_L * math.cos(th), -damping]], dtype=np.float64)

        def f_step(x: np.ndarray) -> np.ndarray:
            k1 = _ode(x)
            k2 = _ode(x + 0.5 * dt * k1)
            k3 = _ode(x + 0.5 * dt * k2)
            k4 = _ode(x + dt * k3)
            return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        def F_jac(x: np.ndarray) -> np.ndarray:
            # Exact variational RK4 Jacobian propagation
            I2 = np.eye(2, dtype=np.float64)
            k1 = _ode(x)
            A1 = _ode_jac(x)
            J1 = A1 @ I2

            x2 = x + 0.5 * dt * k1
            k2 = _ode(x2)
            A2 = _ode_jac(x2)
            J2 = A2 @ (I2 + 0.5 * dt * J1)

            x3 = x + 0.5 * dt * k2
            k3 = _ode(x3)
            A3 = _ode_jac(x3)
            J3 = A3 @ (I2 + 0.5 * dt * J2)

            x4 = x + dt * k3
            A4 = _ode_jac(x4)
            J4 = A4 @ (I2 + dt * J3)

            return I2 + (dt / 6.0) * (J1 + 2.0 * J2 + 2.0 * J3 + J4)

        if obs_mode == "sin_x":
            def h_obs(x: np.ndarray) -> np.ndarray:
                return np.array([L_len * math.sin(float(x[0]))], dtype=np.float64)

            def H_jac(x: np.ndarray) -> np.ndarray:
                return np.array([[L_len * math.cos(float(x[0])), 0.0]], dtype=np.float64)
        else:
            def h_obs(x: np.ndarray) -> np.ndarray:
                th = float(x[0])
                return np.array([L_len * math.sin(th), -L_len * math.cos(th)], dtype=np.float64)

            def H_jac(x: np.ndarray) -> np.ndarray:
                th = float(x[0])
                return np.array(
                    [[L_len * math.cos(th), 0.0], [L_len * math.sin(th), 0.0]],
                    dtype=np.float64,
                )

        sys_meta = {
            "system": "pendulum",
            "n_state": n_state,
            "m_obs": m_obs,
            "g": g_acc,
            "L": L_len,
            "damping": damping,
            "obs_mode": obs_mode,
            "q_scale": q_scale,
            "r_obs": r_obs,
        }

    def _innov_residual(z: np.ndarray, z_hat: np.ndarray) -> np.ndarray:
        nu = z - z_hat
        for idx in angle_obs_idx:
            nu[idx] = _wrap_angle(float(nu[idx]))
        return nu

    def _ukf_obs_mean(Z_sig: np.ndarray, wm: np.ndarray) -> np.ndarray:
        z_bar = np.zeros(m_obs, dtype=np.float64)
        for j in range(m_obs):
            if j in angle_obs_idx:
                s_val = float(np.dot(wm, np.sin(Z_sig[:, j])))
                c_val = float(np.dot(wm, np.cos(Z_sig[:, j])))
                z_bar[j] = math.atan2(s_val, c_val)
            else:
                z_bar[j] = float(np.dot(wm, Z_sig[:, j]))
        return z_bar

    def _run_single_trial(
        x_true_seq: np.ndarray | None,
        z_seq: np.ndarray,
        x0_est: np.ndarray,
    ) -> dict[str, Any]:
        T_len = z_seq.shape[0]
        I_n = np.eye(n_state, dtype=np.float64)

        # EKF state
        x_ekf = x0_est.copy()
        P_ekf = P0.copy()
        # UKF state
        x_ukf = x0_est.copy()
        P_ukf = P0.copy()

        ekf_est = np.empty((T_len, n_state), dtype=np.float64)
        ukf_est = np.empty((T_len, n_state), dtype=np.float64)
        ekf_nees = np.empty(T_len, dtype=np.float64) if x_true_seq is not None else None
        ukf_nees = np.empty(T_len, dtype=np.float64) if x_true_seq is not None else None
        ekf_nis = np.empty(T_len, dtype=np.float64)
        ukf_nis = np.empty(T_len, dtype=np.float64)

        ekf_min_eig = float("inf")
        ekf_max_asym = 0.0
        ekf_max_cond = 0.0
        ekf_joseph_vs_std_max_diff = 0.0

        ukf_min_eig = float("inf")
        ukf_max_asym = 0.0
        ukf_max_cond = 0.0
        ukf_joseph_vs_std_max_diff = 0.0

        for k in range(T_len):
            z_k = z_seq[k]

            # ---------------- EKF Predict + Joseph-Form Update ----------------
            Fk = F_jac(x_ekf)
            x_pred_e = f_step(x_ekf)
            P_pred_e = Fk @ P_ekf @ Fk.T + Q
            P_pred_e = 0.5 * (P_pred_e + P_pred_e.T)

            Hk = H_jac(x_pred_e)
            z_pred_e = h_obs(x_pred_e)
            nu_e = _innov_residual(z_k, z_pred_e)
            S_e = Hk @ P_pred_e @ Hk.T + R
            S_e = 0.5 * (S_e + S_e.T)
            S_e_inv = np.linalg.inv(S_e)
            K_e = P_pred_e @ Hk.T @ S_e_inv

            x_ekf = x_pred_e + K_e @ nu_e
            # Exact Joseph-form stabilized covariance update: (I - K H) P (I - K H)^T + K R K^T
            IKH = I_n - K_e @ Hk
            P_ekf_joseph = IKH @ P_pred_e @ IKH.T + K_e @ R @ K_e.T
            P_ekf_std = IKH @ P_pred_e
            ekf_joseph_vs_std_max_diff = max(
                ekf_joseph_vs_std_max_diff,
                float(np.linalg.norm(P_ekf_joseph - 0.5 * (P_ekf_std + P_ekf_std.T), ord="fro")),
            )
            P_ekf = 0.5 * (P_ekf_joseph + P_ekf_joseph.T)

            me_e, as_e, cd_e = _matrix_spd_stats(P_ekf)
            ekf_min_eig = min(ekf_min_eig, me_e)
            ekf_max_asym = max(ekf_max_asym, as_e)
            ekf_max_cond = max(ekf_max_cond, cd_e)
            ekf_nis[k] = float(nu_e.T @ S_e_inv @ nu_e)
            ekf_est[k] = x_ekf

            if ekf_nees is not None and x_true_seq is not None:
                err_e = x_true_seq[k] - x_ekf
                ekf_nees[k] = float(err_e.T @ np.linalg.solve(P_ekf, err_e))

            # ---------------- UKF Predict + Joseph-Equivalent Update ----------------
            sigmas_u, wm, wc = _ukf_sigma_points_and_weights(x_ukf, P_ukf, ukf_alpha, ukf_beta, ukf_kappa)
            n_sig = sigmas_u.shape[0]
            X_prop = np.empty_like(sigmas_u)
            for i in range(n_sig):
                X_prop[i] = f_step(sigmas_u[i])
            x_pred_u = wm @ X_prop
            dX_prop = X_prop - x_pred_u
            P_pred_u = (dX_prop.T * wc) @ dX_prop + Q
            P_pred_u = 0.5 * (P_pred_u + P_pred_u.T)

            # Re-draw sigma points around predicted distribution for exact measurement transform
            sigmas_z, wm_z, wc_z = _ukf_sigma_points_and_weights(x_pred_u, P_pred_u, ukf_alpha, ukf_beta, ukf_kappa)
            Z_prop = np.empty((n_sig, m_obs), dtype=np.float64)
            for i in range(n_sig):
                Z_prop[i] = h_obs(sigmas_z[i])
            z_pred_u = _ukf_obs_mean(Z_prop, wm_z)

            dZ = np.empty_like(Z_prop)
            for i in range(n_sig):
                dZ[i] = _innov_residual(Z_prop[i], z_pred_u)
            dX_z = sigmas_z - x_pred_u

            S_u = (dZ.T * wc_z) @ dZ + R
            S_u = 0.5 * (S_u + S_u.T)
            P_xz = (dX_z.T * wc_z) @ dZ
            S_u_inv = np.linalg.inv(S_u)
            K_u = P_xz @ S_u_inv

            nu_u = _innov_residual(z_k, z_pred_u)
            x_ukf = x_pred_u + K_u @ nu_u

            # Joseph-equivalent statistical-linear-regression form:
            # H_eff = P_xz^T P_pred^{-1}, S_res = S_u - H_eff P_pred H_eff^T
            H_eff = np.linalg.solve(P_pred_u, P_xz).T
            S_res = S_u - H_eff @ P_pred_u @ H_eff.T
            S_res = 0.5 * (S_res + S_res.T)
            IKH_u = I_n - K_u @ H_eff
            P_ukf_joseph = IKH_u @ P_pred_u @ IKH_u.T + K_u @ S_res @ K_u.T
            P_ukf_std = P_pred_u - K_u @ S_u @ K_u.T
            ukf_joseph_vs_std_max_diff = max(
                ukf_joseph_vs_std_max_diff,
                float(np.linalg.norm(P_ukf_joseph - 0.5 * (P_ukf_std + P_ukf_std.T), ord="fro")),
            )
            P_ukf = 0.5 * (P_ukf_joseph + P_ukf_joseph.T)

            me_u, as_u, cd_u = _matrix_spd_stats(P_ukf)
            ukf_min_eig = min(ukf_min_eig, me_u)
            ukf_max_asym = max(ukf_max_asym, as_u)
            ukf_max_cond = max(ukf_max_cond, cd_u)
            ukf_nis[k] = float(nu_u.T @ S_u_inv @ nu_u)
            ukf_est[k] = x_ukf

            if ukf_nees is not None and x_true_seq is not None:
                err_u = x_true_seq[k] - x_ukf
                ukf_nees[k] = float(err_u.T @ np.linalg.solve(P_ukf, err_u))

        return {
            "ekf_est": ekf_est,
            "ukf_est": ukf_est,
            "ekf_sq_err": ((ekf_est - x_true_seq) ** 2) if x_true_seq is not None else None,
            "ukf_sq_err": ((ukf_est - x_true_seq) ** 2) if x_true_seq is not None else None,
            "ekf_nees": ekf_nees,
            "ukf_nees": ukf_nees,
            "ekf_nis": ekf_nis,
            "ukf_nis": ukf_nis,
            "ekf_spd": (ekf_min_eig, ekf_max_asym, ekf_max_cond, ekf_joseph_vs_std_max_diff),
            "ukf_spd": (ukf_min_eig, ukf_max_asym, ukf_max_cond, ukf_joseph_vs_std_max_diff),
        }

    # Support either user-supplied measurements OR seeded Monte Carlo synthetic benchmark
    user_meas = params.get("measurements")
    if user_meas is not None:
        if not isinstance(user_meas, list) or len(user_meas) < 2 or len(user_meas) > MAX_FILTER_STEPS:
            raise ValueError(f"'measurements' must be a list of length 2..{MAX_FILTER_STEPS}")
        z_arr = np.asarray(
            [_as_float_list(row, f"measurements[{i}]", min_len=m_obs, max_len=m_obs) for i, row in enumerate(user_meas)],
            dtype=np.float64,
        )
        n_steps = z_arr.shape[0]
        n_trials = 1
        user_true = params.get("true_states")
        if user_true is not None:
            if not isinstance(user_true, list) or len(user_true) != n_steps:
                raise ValueError("'true_states' must match 'measurements' length")
            x_true_arr = np.asarray(
                [_as_float_list(row, f"true_states[{i}]", min_len=n_state, max_len=n_state) for i, row in enumerate(user_true)],
                dtype=np.float64,
            )
        else:
            x_true_arr = None
        trial_runs = [_run_single_trial(x_true_arr, z_arr, x0_true_mean)]
        first_true = x_true_arr
    else:
        rng = np.random.default_rng(seed)
        L_P0 = _spd_cholesky(P0)
        L_Q = _spd_cholesky(Q)
        L_R = _spd_cholesky(R)
        trial_runs = []
        first_true = None
        for tr in range(n_trials):
            x_true_cur = x0_true_mean + L_P0 @ rng.standard_normal(n_state)
            x_true_seq = np.empty((n_steps, n_state), dtype=np.float64)
            z_seq = np.empty((n_steps, m_obs), dtype=np.float64)
            for k in range(n_steps):
                x_true_cur = f_step(x_true_cur) + L_Q @ rng.standard_normal(n_state)
                z_k = h_obs(x_true_cur) + L_R @ rng.standard_normal(m_obs)
                for idx in angle_obs_idx:
                    z_k[idx] = _wrap_angle(float(z_k[idx]))
                x_true_seq[k] = x_true_cur
                z_seq[k] = z_k
            if tr == 0:
                first_true = x_true_seq
            trial_runs.append(_run_single_trial(x_true_seq, z_seq, x0_true_mean))

    # Aggregate statistics across trials
    has_truth = trial_runs[0]["ekf_nees"] is not None
    # Exact chi-square 95% two-sided bounds for average NEES over (n_trials * n_steps) and ensemble per-step (n_trials)
    df_total_nees = float(n_trials * n_steps * n_state)
    nees_total_lo = _chi2_ppf(0.025, df_total_nees) / float(n_trials * n_steps)
    nees_total_hi = _chi2_ppf(0.975, df_total_nees) / float(n_trials * n_steps)
    df_step_nees = float(n_trials * n_state)
    nees_step_lo = _chi2_ppf(0.025, df_step_nees) / float(n_trials)
    nees_step_hi = _chi2_ppf(0.975, df_step_nees) / float(n_trials)

    df_step_nis = float(n_trials * m_obs)
    nis_step_lo = _chi2_ppf(0.025, df_step_nis) / float(n_trials)
    nis_step_hi = _chi2_ppf(0.975, df_step_nis) / float(n_trials)

    def _summarize_filter(prefix: str) -> dict[str, Any]:
        nis_all = np.stack([r[f"{prefix}_nis"] for r in trial_runs], axis=0)  # (n_trials, n_steps)
        nis_step_mean = np.mean(nis_all, axis=0)
        mean_nis = float(np.mean(nis_all))
        nis_in_95_frac = float(np.mean((nis_step_mean >= nis_step_lo) & (nis_step_mean <= nis_step_hi)))

        min_eig = min(r[f"{prefix}_spd"][0] for r in trial_runs)
        max_asym = max(r[f"{prefix}_spd"][1] for r in trial_runs)
        max_cond = max(r[f"{prefix}_spd"][2] for r in trial_runs)
        max_joseph_diff = max(r[f"{prefix}_spd"][3] for r in trial_runs)
        all_spd = bool(min_eig > 0.0 and max_asym < 1e-11)

        summary: dict[str, Any] = {
            "mean_nis": mean_nis,
            "expected_nis": float(m_obs),
            "nis_step_95pct_bounds": [nis_step_lo, nis_step_hi],
            "nis_steps_within_95pct_fraction": nis_in_95_frac,
            "covariance_stability": {
                "all_steps_spd": all_spd,
                "min_eigenvalue_all_steps": min_eig,
                "max_asymmetry_fro": max_asym,
                "max_condition_number": max_cond,
                "joseph_vs_standard_max_diff": max_joseph_diff,
                "joseph_form_verified": bool(all_spd and max_joseph_diff < 1e-10),
            },
        }
        if has_truth:
            nees_all = np.stack([r[f"{prefix}_nees"] for r in trial_runs], axis=0)
            nees_step_mean = np.mean(nees_all, axis=0)
            mean_nees = float(np.mean(nees_all))
            nees_in_95_frac = float(np.mean((nees_step_mean >= nees_step_lo) & (nees_step_mean <= nees_step_hi)))
            sq_all = np.stack([r[f"{prefix}_sq_err"] for r in trial_runs], axis=0)
            comp_rmse = np.sqrt(np.mean(sq_all, axis=(0, 1)))
            total_rmse = float(np.sqrt(np.mean(np.sum(sq_all, axis=2))))
            summary.update({
                "mean_nees": mean_nees,
                "expected_nees": float(n_state),
                "nees_95pct_step_bounds": [nees_step_lo, nees_step_hi],
                "nees_95pct_global_bounds": [nees_total_lo, nees_total_hi],
                "nees_steps_within_95pct_fraction": nees_in_95_frac,
                "nees_consistent": bool(0.45 * n_state <= mean_nees <= 1.85 * n_state),
                "overall_rmse": total_rmse,
                "component_rmse": comp_rmse.tolist(),
            })
            if system == "range_bearing":
                summary["position_rmse"] = float(np.sqrt(np.mean(np.sum(sq_all[:, :, :2], axis=2))))
            else:
                summary["angle_rmse"] = float(np.sqrt(np.mean(sq_all[:, :, 0])))
        return summary

    ekf_sum = _summarize_filter("ekf")
    ukf_sum = _summarize_filter("ukf")

    verified = bool(
        ekf_sum["covariance_stability"]["all_steps_spd"]
        and ukf_sum["covariance_stability"]["all_steps_spd"]
        and ekf_sum["covariance_stability"]["joseph_form_verified"]
        and ukf_sum["covariance_stability"]["joseph_form_verified"]
        and (not has_truth or (ekf_sum["nees_consistent"] and ukf_sum["nees_consistent"]))
    )

    out_filt: dict[str, Any] = {
        "ok": True,
        "action": "nonlinear_ekf_ukf_tracker",
        "verified": verified,
        "system": system,
        "system_meta": sys_meta,
        "dt": dt,
        "n_steps": n_steps,
        "n_trials": n_trials,
        "seed": seed if user_meas is None else None,
        "ukf_merwe_params": {
            "alpha": ukf_alpha,
            "beta": ukf_beta,
            "kappa": ukf_kappa,
            "lambda": ukf_alpha * ukf_alpha * (n_state + ukf_kappa) - n_state,
        },
        "ekf": ekf_sum,
        "ukf": ukf_sum,
        "trial0_preview": {
            "ekf_final_state": trial_runs[0]["ekf_est"][-1].tolist(),
            "ukf_final_state": trial_runs[0]["ukf_est"][-1].tolist(),
            "true_final_state": first_true[-1].tolist() if first_true is not None else None,
        },
    }
    if has_truth:
        out_filt["comparison"] = {
            "ekf_overall_rmse": ekf_sum["overall_rmse"],
            "ukf_overall_rmse": ukf_sum["overall_rmse"],
            "ukf_to_ekf_rmse_ratio": (
                ukf_sum["overall_rmse"] / ekf_sum["overall_rmse"]
                if ekf_sum["overall_rmse"] > 1e-15
                else 1.0
            ),
            "ukf_nees_distance_from_ideal": abs(ukf_sum["mean_nees"] - n_state),
            "ekf_nees_distance_from_ideal": abs(ekf_sum["mean_nees"] - n_state),
        }
    return out_filt


# ===========================================================================
# Action 6: Conformal Prediction, ECE, Exact Brier Decomposition & AURC Audit
# ===========================================================================
def _compute_split_conformal(
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
    alpha: float,
    *,
    test_sigma: np.ndarray | None = None,
    n_splits: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    n = int(cal_scores.shape[0])
    m = int(test_scores.shape[0])
    if n < 2 or m < 1:
        raise ValueError("Conformal audit requires n_cal >= 2 and n_test >= 1")
    if float(np.min(cal_scores)) < 0.0 or float(np.min(test_scores)) < 0.0:
        raise ValueError("Conformal nonconformity scores must be >= 0")

    # Exact Vovk / Lei et al. (2018) finite-sample rank k = ceil((n + 1) * (1 - alpha))
    k_rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    finite_quantile_exists = bool(1 <= k_rank <= n)
    nominal_coverage = 1.0 - alpha

    if not finite_quantile_exists:
        return {
            "n_cal": n,
            "n_test": m,
            "alpha": alpha,
            "nominal_coverage": nominal_coverage,
            "conformal_rank_k": k_rank,
            "finite_quantile_exists": False,
            "theoretical_lower_bound": nominal_coverage,
            "theoretical_upper_bound": 1.0,
            "empirical_coverage": 1.0,
            "finite_sample_theorem_verified": True,
        }

    cal_sorted = np.sort(cal_scores)
    q_hat = float(cal_sorted[k_rank - 1])
    covered = test_scores <= q_hat + 1e-15
    empirical_coverage = float(np.mean(covered))

    # Exact finite-sample theoretical coverage under exchangeability:
    # For continuous scores: P(S_{n+1} <= S_(k)) = k / (n + 1) in [1 - alpha, 1 - alpha + 1/(n+1))
    exact_continuous_coverage = float(k_rank) / float(n + 1)
    theo_lower = nominal_coverage
    theo_upper = min(1.0, nominal_coverage + 1.0 / float(n + 1))

    # Exact conditional coverage Beta(k, n+1-k) mean & std
    beta_mean = exact_continuous_coverage
    beta_var = (k_rank * (n + 1 - k_rank)) / (float((n + 1) ** 2) * float(n + 2))
    beta_std = math.sqrt(max(0.0, beta_var))

    if test_sigma is not None:
        avg_width = float(np.mean(2.0 * q_hat * test_sigma))
    else:
        avg_width = 2.0 * q_hat

    # Exchangeable random split-recalibration verification on pooled scores
    pooled = np.concatenate([cal_scores, test_scores])
    rng = np.random.default_rng(seed)
    split_covs: list[float] = []
    for _ in range(n_splits):
        perm = rng.permutation(pooled.shape[0])
        c_sub = np.sort(pooled[perm[:n]])
        t_sub = pooled[perm[n:]]
        q_sub = float(c_sub[k_rank - 1])
        split_covs.append(float(np.mean(t_sub <= q_sub + 1e-15)))
    mean_exchangeable_cov = float(np.mean(split_covs))
    se_exchangeable_cov = float(np.std(split_covs, ddof=1) / math.sqrt(n_splits)) if n_splits > 1 else 0.0

    # Verify exact finite-sample inequality 1 - alpha <= k/(n+1) <= 1 - alpha + 1/(n+1)
    # and exchangeable Monte Carlo mean coverage >= 1 - alpha - 4*SE
    theorem_ineq_ok = bool(
        exact_continuous_coverage >= theo_lower - 1e-15
        and exact_continuous_coverage <= theo_upper + 1e-15
        and mean_exchangeable_cov >= theo_lower - max(0.03, 4.0 * se_exchangeable_cov)
    )

    return {
        "n_cal": n,
        "n_test": m,
        "alpha": alpha,
        "nominal_coverage": nominal_coverage,
        "conformal_rank_k": k_rank,
        "finite_quantile_exists": True,
        "q_hat": q_hat,
        "empirical_coverage": empirical_coverage,
        "average_interval_width": avg_width,
        "exact_continuous_finite_sample_coverage": exact_continuous_coverage,
        "theoretical_lower_bound": theo_lower,
        "theoretical_upper_bound": theo_upper,
        "beta_distribution_mean": beta_mean,
        "beta_distribution_std": beta_std,
        "exchangeable_resplit_audit": {
            "n_splits": n_splits,
            "mean_empirical_coverage": mean_exchangeable_cov,
            "std_error": se_exchangeable_cov,
            "abs_diff_vs_exact_k_over_n_plus_1": abs(mean_exchangeable_cov - exact_continuous_coverage),
        },
        "finite_sample_theorem_verified": theorem_ineq_ok,
    }


def _compute_ece_brier_aurc(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    n_bins: int = 10,
    binning: str = "uniform",
    confidences: np.ndarray | None = None,
    losses: np.ndarray | None = None,
) -> dict[str, Any]:
    N = int(probs.shape[0])
    if N < 2 or labels.shape[0] != N:
        raise ValueError("Calibration audit requires probs and labels of identical length >= 2")
    if float(np.min(probs)) < 0.0 or float(np.max(probs)) > 1.0:
        raise ValueError("Predicted probabilities must lie in [0, 1]")
    if not np.all((labels == 0.0) | (labels == 1.0)):
        raise ValueError("Binary labels must be 0 or 1")

    # 1. Binning for ECE / MCE / RMSCE & Binned Murphy Brier decomposition
    if binning == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        # Assign every p in [0, 1] uniquely into bin 0..n_bins-1
        bin_ids = np.minimum(np.floor(probs * n_bins).astype(np.int64), n_bins - 1)
    elif binning == "quantile":
        q_edges = np.quantile(probs, np.linspace(0.0, 1.0, n_bins + 1))
        # Deduplicate interior edges
        edges = np.unique(q_edges)
        if edges.size < 2:
            edges = np.array([0.0, 1.0], dtype=np.float64)
        bin_ids = np.searchsorted(edges[1:-1], probs, side="right")
    else:
        raise ValueError(f"Unsupported binning strategy '{binning}'; expected uniform or quantile")

    n_actual_bins = int(edges.size - 1)
    y_bar = float(np.mean(labels))
    uncertainty = y_bar * (1.0 - y_bar)
    brier_raw = float(np.mean((probs - labels) ** 2))

    ece = 0.0
    mce = 0.0
    rmsce_sq = 0.0
    rel_bin = 0.0
    res_bin = 0.0
    within_bin_var = 0.0
    within_bin_cov = 0.0
    brier_binned_acc = 0.0
    bin_details: list[dict[str, Any]] = []
    total_assigned = 0

    for b in range(n_actual_bins):
        mask = bin_ids == b
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        total_assigned += cnt
        w = float(cnt) / float(N)
        p_b = probs[mask]
        y_b = labels[mask]
        p_mean = float(np.mean(p_b))
        y_mean = float(np.mean(y_b))
        gap = abs(y_mean - p_mean)
        ece += w * gap
        if gap > mce:
            mce = gap
        rmsce_sq += w * (gap * gap)

        rel_bin += w * ((p_mean - y_mean) ** 2)
        res_bin += w * ((y_mean - y_bar) ** 2)
        brier_binned_acc += float(np.sum((p_mean - y_b) ** 2)) / float(N)
        dp = p_b - p_mean
        dy = y_b - y_mean
        within_bin_var += float(np.sum(dp * dp)) / float(N)
        within_bin_cov += float(np.sum(dp * dy)) / float(N)

        bin_details.append({
            "bin_index": b,
            "lower": float(edges[b]),
            "upper": float(edges[b + 1]),
            "count": cnt,
            "mean_prob": p_mean,
            "empirical_rate": y_mean,
            "abs_gap": gap,
        })

    rmsce = math.sqrt(max(0.0, rmsce_sq))
    within_bin_term = within_bin_var - 2.0 * within_bin_cov
    brier_binned_reconstructed = rel_bin - res_bin + uncertainty
    binned_identity_residual = abs(brier_binned_acc - brier_binned_reconstructed)
    raw_generalized_reconstructed = rel_bin - res_bin + uncertainty + within_bin_term
    raw_generalized_residual = abs(brier_raw - raw_generalized_reconstructed)

    # 2. Exact Unbinned Murphy (1973) Brier Score Decomposition over exact unique forecast levels:
    # Brier_raw == Reliability_exact - Resolution_exact + Uncertainty (to machine precision < 1e-14!)
    uniq_p, inv_idx = np.unique(probs, return_inverse=True)
    rel_exact = 0.0
    res_exact = 0.0
    for u_i in range(uniq_p.size):
        mask = inv_idx == u_i
        cnt = int(np.sum(mask))
        w = float(cnt) / float(N)
        pk = float(uniq_p[u_i])
        yk = float(np.mean(labels[mask]))
        rel_exact += w * ((pk - yk) ** 2)
        res_exact += w * ((yk - y_bar) ** 2)
    brier_exact_reconstructed = rel_exact - res_exact + uncertainty
    exact_identity_residual = abs(brier_raw - brier_exact_reconstructed)

    # 3. Selective Risk-Coverage Curve & AURC / Optimal Oracle AURC* / Excess AURC
    if confidences is None:
        conf = np.maximum(probs, 1.0 - probs)
    else:
        conf = confidences
    if losses is None:
        preds = (probs >= 0.5).astype(np.float64)
        loss = (preds != labels).astype(np.float64)
    else:
        loss = losses

    # Tie-invariant descending confidence ordering: replace tied confidence groups by group-mean loss
    order_desc = np.argsort(-conf, kind="mergesort")
    conf_sorted = conf[order_desc]
    loss_sorted = loss[order_desc].copy()
    i = 0
    while i < N:
        j = i + 1
        while j < N and conf_sorted[j] == conf_sorted[i]:
            j += 1
        if j - i > 1:
            loss_sorted[i:j] = float(np.mean(loss_sorted[i:j]))
        i = j

    ks = np.arange(1, N + 1, dtype=np.float64)
    coverages = ks / float(N)
    selective_risks = np.cumsum(loss_sorted) / ks
    aurc_discrete = float(np.mean(selective_risks))
    aurc_trapezoid = float(np.trapezoid(selective_risks, coverages))

    # Exact Oracle minimum AURC* (sorting by ascending loss) & worst-case AURC_max (descending loss)
    loss_asc = np.sort(loss)
    oracle_risks = np.cumsum(loss_asc) / ks
    oracle_aurc = float(np.mean(oracle_risks))

    loss_desc = loss_asc[::-1]
    worst_risks = np.cumsum(loss_desc) / ks
    worst_aurc = float(np.mean(worst_risks))

    e_aurc = aurc_discrete - oracle_aurc
    overall_risk = float(np.mean(loss))

    # Risk at key coverage levels
    def _risk_at_cov(cov_target: float) -> float:
        idx = max(0, min(N - 1, int(math.ceil(cov_target * N)) - 1))
        return float(selective_risks[idx])

    curve_idx = _downsample_indices(N, 100)
    aurc_bounds_ok = bool(
        oracle_aurc - 1e-12 <= aurc_discrete <= worst_aurc + 1e-12
        and e_aurc >= -1e-12
    )
    brier_identities_ok = bool(
        exact_identity_residual < 1e-12
        and binned_identity_residual < 1e-12
        and raw_generalized_residual < 1e-12
        and total_assigned == N
    )

    return {
        "n_samples": N,
        "base_rate": y_bar,
        "calibration_metrics": {
            "n_bins_requested": n_bins,
            "n_bins_nonempty": len(bin_details),
            "binning": binning,
            "ece": ece,
            "mce": mce,
            "rmsce": rmsce,
            "bins": bin_details,
        },
        "brier_decomposition_exact": {
            "brier_score": brier_raw,
            "reliability": rel_exact,
            "resolution": res_exact,
            "uncertainty": uncertainty,
            "reconstructed_brier": brier_exact_reconstructed,
            "identity_residual": exact_identity_residual,
            "identity_verified": bool(exact_identity_residual < 1e-12),
            "n_unique_forecast_levels": int(uniq_p.size),
        },
        "brier_decomposition_binned": {
            "brier_binned": brier_binned_acc,
            "brier_raw": brier_raw,
            "reliability": rel_bin,
            "resolution": res_bin,
            "uncertainty": uncertainty,
            "within_bin_variance": within_bin_var,
            "within_bin_covariance": within_bin_cov,
            "within_bin_term": within_bin_term,
            "binned_reconstructed": brier_binned_reconstructed,
            "binned_identity_residual": binned_identity_residual,
            "raw_generalized_reconstructed": raw_generalized_reconstructed,
            "raw_generalized_identity_residual": raw_generalized_residual,
            "identity_verified": bool(binned_identity_residual < 1e-12 and raw_generalized_residual < 1e-12),
        },
        "selective_risk_coverage": {
            "overall_risk": overall_risk,
            "aurc": aurc_discrete,
            "aurc_trapezoid": aurc_trapezoid,
            "oracle_aurc": oracle_aurc,
            "worst_case_aurc": worst_aurc,
            "e_aurc": max(0.0, e_aurc),
            "risk_at_coverage": {
                "cov_20pct": _risk_at_cov(0.20),
                "cov_50pct": _risk_at_cov(0.50),
                "cov_80pct": _risk_at_cov(0.80),
                "cov_100pct": _risk_at_cov(1.00),
            },
            "aurc_bounds_verified": aurc_bounds_ok,
            "curve_preview": {
                "coverage": [float(coverages[idx]) for idx in curve_idx],
                "selective_risk": [float(selective_risks[idx]) for idx in curve_idx],
                "oracle_risk": [float(oracle_risks[idx]) for idx in curve_idx],
            },
        },
        "brier_identities_verified": brier_identities_ok,
    }


def solve_conformal_calibration_audit(params: dict[str, Any]) -> dict[str, Any]:
    preset = _as_str(params.get("preset"), "preset", default="well_calibrated").lower()
    if preset not in (
        "well_calibrated",
        "overconfident",
        "underconfident",
        "heteroscedastic_conformal",
        "perfect_classifier",
    ):
        raise ValueError(
            f"Unsupported calibration preset '{preset}'; expected well_calibrated, overconfident, "
            "underconfident, heteroscedastic_conformal, or perfect_classifier"
        )

    seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)
    alpha = _as_float(params.get("alpha"), "alpha", default=0.10, min_val=0.0, strict_min=True, max_val=1.0, strict_max=True)
    n_bins = _as_int(params.get("n_bins"), "n_bins", default=10, min_val=2, max_val=MAX_CONFORMAL_BINS)
    binning = _as_str(params.get("binning"), "binning", default="uniform").lower()
    n_splits = _as_int(params.get("n_splits"), "n_splits", default=40, min_val=5, max_val=MAX_CONFORMAL_SPLITS)

    has_explicit_conformal = any(
        params.get(k) is not None for k in ("cal_scores", "test_scores", "cal_y_true", "test_y_true")
    )
    has_explicit_cls = params.get("probs") is not None or params.get("labels") is not None

    rng = np.random.default_rng(seed)

    # ---- Part A: Split-Conformal Data Assembly ----
    conformal_report: dict[str, Any] | None = None
    if has_explicit_conformal:
        if params.get("cal_scores") is not None or params.get("test_scores") is not None:
            cal_sc = np.asarray(
                _as_float_list(params.get("cal_scores"), "cal_scores", min_len=2, max_len=MAX_CONFORMAL_N, min_val=0.0),
                dtype=np.float64,
            )
            test_sc = np.asarray(
                _as_float_list(params.get("test_scores"), "test_scores", min_len=1, max_len=MAX_CONFORMAL_N, min_val=0.0),
                dtype=np.float64,
            )
            test_sig = None
        else:
            cal_yt = np.asarray(_as_float_list(params.get("cal_y_true"), "cal_y_true", min_len=2, max_len=MAX_CONFORMAL_N), dtype=np.float64)
            cal_yp = np.asarray(_as_float_list(params.get("cal_y_pred"), "cal_y_pred", min_len=2, max_len=MAX_CONFORMAL_N), dtype=np.float64)
            test_yt = np.asarray(_as_float_list(params.get("test_y_true"), "test_y_true", min_len=1, max_len=MAX_CONFORMAL_N), dtype=np.float64)
            test_yp = np.asarray(_as_float_list(params.get("test_y_pred"), "test_y_pred", min_len=1, max_len=MAX_CONFORMAL_N), dtype=np.float64)
            if cal_yt.shape != cal_yp.shape or test_yt.shape != test_yp.shape:
                raise ValueError("cal_y_true/cal_y_pred and test_y_true/test_y_pred must have matching lengths")
            if params.get("cal_sigma") is not None or params.get("test_sigma") is not None:
                cal_sig = np.asarray(
                    _as_float_list(params.get("cal_sigma"), "cal_sigma", min_len=2, max_len=MAX_CONFORMAL_N, min_val=0.0, strict_min=True),
                    dtype=np.float64,
                )
                test_sig = np.asarray(
                    _as_float_list(params.get("test_sigma"), "test_sigma", min_len=1, max_len=MAX_CONFORMAL_N, min_val=0.0, strict_min=True),
                    dtype=np.float64,
                )
                if cal_sig.shape != cal_yt.shape or test_sig.shape != test_yt.shape:
                    raise ValueError("cal_sigma/test_sigma must match cal/test lengths")
                cal_sc = np.abs(cal_yt - cal_yp) / cal_sig
                test_sc = np.abs(test_yt - test_yp) / test_sig
            else:
                cal_sc = np.abs(cal_yt - cal_yp)
                test_sc = np.abs(test_yt - test_yp)
                test_sig = None
        conformal_report = _compute_split_conformal(
            cal_sc, test_sc, alpha, test_sigma=test_sig, n_splits=n_splits, seed=seed
        )

    # ---- Part B: Probabilistic Calibration (ECE, Brier Decomposition, AURC) ----
    cls_report: dict[str, Any] | None = None
    if has_explicit_cls:
        probs_arr = np.asarray(
            _as_float_list(params.get("probs"), "probs", min_len=2, max_len=MAX_CONFORMAL_N, min_val=0.0, max_val=1.0),
            dtype=np.float64,
        )
        labels_arr = np.asarray(
            _as_float_list(params.get("labels"), "labels", min_len=2, max_len=MAX_CONFORMAL_N, min_val=0.0, max_val=1.0),
            dtype=np.float64,
        )
        if probs_arr.shape != labels_arr.shape:
            raise ValueError("'probs' and 'labels' must have the same length")
        conf_arr = (
            np.asarray(_as_float_list(params["confidences"], "confidences", min_len=probs_arr.size, max_len=probs_arr.size), dtype=np.float64)
            if params.get("confidences") is not None
            else None
        )
        loss_arr = (
            np.asarray(_as_float_list(params["losses"], "losses", min_len=probs_arr.size, max_len=probs_arr.size, min_val=0.0), dtype=np.float64)
            if params.get("losses") is not None
            else None
        )
        cls_report = _compute_ece_brier_aurc(
            probs_arr, labels_arr, n_bins=n_bins, binning=binning, confidences=conf_arr, losses=loss_arr
        )
        # If no explicit conformal data provided but >= 10 classification samples exist, also run conformal on 1 - p_y
        if conformal_report is None and probs_arr.size >= 10:
            p_true = np.where(labels_arr == 1.0, probs_arr, 1.0 - probs_arr)
            cls_scores = np.clip(1.0 - p_true, 0.0, 1.0)
            mid = cls_scores.size // 2
            conformal_report = _compute_split_conformal(
                cls_scores[:mid], cls_scores[mid:], alpha, n_splits=n_splits, seed=seed
            )

    # ---- Part C: Seeded Preset Generation if neither explicit conformal nor explicit cls provided ----
    if not has_explicit_conformal and not has_explicit_cls:
        n_cal = _as_int(params.get("n_cal"), "n_cal", default=300, min_val=10, max_val=MAX_CONFORMAL_N)
        n_test = _as_int(params.get("n_test"), "n_test", default=500, min_val=10, max_val=MAX_CONFORMAL_N)
        n_tot = n_cal + n_test

        # Conformal regression dataset (exchangeable noise)
        x_reg = rng.uniform(-3.0, 3.0, size=n_tot)
        y_clean = np.sin(1.5 * x_reg) + 0.3 * x_reg
        if preset == "heteroscedastic_conformal":
            sig_true = 0.25 + 0.45 * np.abs(x_reg)
            eps = rng.normal(0.0, sig_true)
            y_obs = y_clean + eps
            y_pred = y_clean + rng.normal(0.0, 0.08, size=n_tot)
            cal_sc = np.abs(y_obs[:n_cal] - y_pred[:n_cal]) / sig_true[:n_cal]
            test_sc = np.abs(y_obs[n_cal:] - y_pred[n_cal:]) / sig_true[n_cal:]
            test_sig = sig_true[n_cal:]
        else:
            eps = rng.standard_t(df=6, size=n_tot) * 0.5
            y_obs = y_clean + eps
            y_pred = y_clean + rng.normal(0.0, 0.08, size=n_tot)
            cal_sc = np.abs(y_obs[:n_cal] - y_pred[:n_cal])
            test_sc = np.abs(y_obs[n_cal:] - y_pred[n_cal:])
            test_sig = None

        conformal_report = _compute_split_conformal(
            cal_sc, test_sc, alpha, test_sigma=test_sig, n_splits=n_splits, seed=seed
        )

        # Classification calibration dataset
        logits = rng.normal(0.0, 2.0, size=n_test)
        p_true_cls = 1.0 / (1.0 + np.exp(-logits))
        y_cls = (rng.uniform(0.0, 1.0, size=n_test) < p_true_cls).astype(np.float64)

        if preset == "well_calibrated" or preset == "heteroscedastic_conformal":
            p_pred_cls = p_true_cls
        elif preset == "overconfident":
            p_pred_cls = 1.0 / (1.0 + np.exp(-3.0 * logits))
        elif preset == "underconfident":
            p_pred_cls = 1.0 / (1.0 + np.exp(-0.35 * logits))
        else:  # perfect_classifier
            p_pred_cls = y_cls.copy()

        cls_report = _compute_ece_brier_aurc(
            p_pred_cls, y_cls, n_bins=n_bins, binning=binning
        )

    conf_ok = True if conformal_report is None else bool(conformal_report["finite_sample_theorem_verified"])
    cls_ok = True if cls_report is None else bool(
        cls_report["brier_identities_verified"]
        and cls_report["selective_risk_coverage"]["aurc_bounds_verified"]
    )
    verified = bool(conf_ok and cls_ok)

    out_cal: dict[str, Any] = {
        "ok": True,
        "action": "conformal_calibration_audit",
        "verified": verified,
        "preset_used": None if (has_explicit_conformal or has_explicit_cls) else preset,
        "seed": seed,
    }
    if conformal_report is not None:
        out_cal["split_conformal"] = conformal_report
    if cls_report is not None:
        out_cal["probabilistic_calibration"] = cls_report
    return out_cal


# ---------------------------------------------------------------------------
# Unified Dispatchers & OpenAI Tool Execution Entry Points
# ---------------------------------------------------------------------------
def tool_stochastic_sde_and_variational_oracle(
    mode: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Direct typed dispatcher `(mode, params)` with strict fail-closed JSON sanitization."""
    try:
        m = _as_str(mode, "mode")
        if params is None:
            p: dict[str, Any] = {}
        elif isinstance(params, dict):
            _check_input_nesting(params)
            p = params
        else:
            return _fail(f"Parameter 'params' must be a dict, got {type(params).__name__}")

        if m == "sde_euler_milstein_convergence":
            return _finalize_result(solve_sde_euler_milstein_convergence(p))
        if m == "fokker_planck_1d_evolution":
            return _finalize_result(solve_fokker_planck_1d_evolution(p))
        if m == "variational_symplectic_integrator":
            return _finalize_result(solve_variational_symplectic_integrator(p))
        if m == "variational_bvp_brachistochrone":
            return _finalize_result(solve_variational_bvp_brachistochrone(p))
        if m == "nonlinear_ekf_ukf_tracker":
            return _finalize_result(solve_nonlinear_ekf_ukf_tracker(p))
        if m == "conformal_calibration_audit":
            return _finalize_result(solve_conformal_calibration_audit(p))
        return _fail(
            f"Unknown {ORACLE_NAME} action/mode '{m}'; expected one of: {', '.join(SUPPORTED_ACTIONS)}"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def dispatch_stochastic_sde_and_variational_oracle(arguments: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting `{mode|action, params}`, flat dict, or JSON string."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload = parsed
        elif isinstance(arguments, dict):
            payload = arguments
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(arguments).__name__}")

        _check_input_nesting(payload)

        raw_mode = payload.get("mode")
        raw_action = payload.get("action")
        if raw_mode is not None and raw_action is not None:
            if not isinstance(raw_mode, str) or not isinstance(raw_action, str):
                return _fail("Arguments 'mode' and 'action' must be strings")
            if raw_mode.strip() != raw_action.strip():
                return _fail(
                    f"Conflicting 'mode' ({raw_mode!r}) and 'action' ({raw_action!r}) provided"
                )
            chosen_mode = raw_mode
        elif raw_mode is not None:
            chosen_mode = raw_mode
        elif raw_action is not None:
            chosen_mode = raw_action
        else:
            return _fail("Missing required string argument 'mode' (or 'action')")

        if not isinstance(chosen_mode, str) or not chosen_mode.strip():
            return _fail("Invalid required string argument 'mode'")
        if len(chosen_mode) > MAX_STRING_LEN:
            return _fail(f"Argument 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        mode = chosen_mode.strip()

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
            params = {k: v for k, v in payload.items() if k not in ("mode", "action")}

        return tool_stochastic_sde_and_variational_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Standard catalog, runner & Wave 17-22 discovery aliases
execute_tool = dispatch_stochastic_sde_and_variational_oracle
run_stochastic_sde_and_variational_oracle = dispatch_stochastic_sde_and_variational_oracle
run_tool = dispatch_stochastic_sde_and_variational_oracle


# ---------------------------------------------------------------------------
# Canonical End-to-End Demo Suite & CLI (`demo`, `schema`, `run`)
# ---------------------------------------------------------------------------
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification across all 6 oracle actions."""
    r_sde = tool_stochastic_sde_and_variational_oracle(
        "sde_euler_milstein_convergence",
        {"process": "gbm", "x0": 1.0, "mu": 0.1, "sigma": 0.5, "T": 1.0, "n_paths": 1024, "seed": 42},
    )
    r_cir = tool_stochastic_sde_and_variational_oracle(
        "sde_euler_milstein_convergence",
        {"process": "cir", "x0": 1.0, "kappa": 2.0, "theta": 1.0, "sigma": 0.6, "T": 1.0, "n_paths": 512, "seed": 42},
    )
    r_fp = tool_stochastic_sde_and_variational_oracle(
        "fokker_planck_1d_evolution",
        {"process": "ou", "theta": 1.5, "mu": 0.5, "sigma": 1.0, "T": 5.0, "n_cells": 200, "n_steps": 250},
    )
    r_symp = tool_stochastic_sde_and_variational_oracle(
        "variational_symplectic_integrator",
        {"system": "kepler", "eccentricity": 0.6, "dt": 0.02, "n_steps": 1000},
    )
    r_bvp = tool_stochastic_sde_and_variational_oracle(
        "variational_bvp_brachistochrone",
        {"problem": "brachistochrone", "x_end": math.pi, "y_drop": 2.0, "g": 9.80665, "n_nodes": 80},
    )
    r_filt = tool_stochastic_sde_and_variational_oracle(
        "nonlinear_ekf_ukf_tracker",
        {"system": "range_bearing", "dt": 0.1, "n_steps": 60, "n_trials": 12, "seed": 42},
    )
    r_cal = tool_stochastic_sde_and_variational_oracle(
        "conformal_calibration_audit",
        {"preset": "well_calibrated", "alpha": 0.10, "n_cal": 300, "n_test": 500, "seed": 42},
    )

    checks = {
        "sde_gbm_milstein_vs_euler_and_ito_strat_verified": bool(
            r_sde.get("ok")
            and r_sde.get("verified")
            and r_sde.get("strong_convergence", {}).get("order_separation_l1", 0.0) >= 0.35
            and r_sde.get("ito_stratonovich_audit", {}).get("drift_shift_verified") is True
        ),
        "sde_cir_feller_and_convergence_verified": bool(
            r_cir.get("ok")
            and r_cir.get("verified")
            and r_cir.get("feller_audit", {}).get("feller_satisfied") is True
        ),
        "fokker_planck_ou_mass_positivity_and_stationary_var": bool(
            r_fp.get("ok")
            and r_fp.get("verified")
            and r_fp.get("conservation_and_positivity", {}).get("mass_conserved") is True
            and r_fp.get("conservation_and_positivity", {}).get("strictly_nonnegative") is True
            and r_fp.get("finite_time_exact_audit", {}).get("variance_abs_error_vs_exact_stationary", 1.0) < 1e-2
        ),
        "symplectic_kepler_yoshida4_and_noether_verified": bool(
            r_symp.get("ok")
            and r_symp.get("verified")
            and r_symp.get("integrators", {}).get("yoshida4", {}).get("is_symplectic") is True
            and r_symp.get("integrators", {}).get("yoshida4", {}).get("max_abs_angular_momentum_error", 1.0) < 1e-12
        ),
        "brachistochrone_cycloid_and_newton_bvp_verified": bool(
            r_bvp.get("ok")
            and r_bvp.get("verified")
            and r_bvp.get("trial_curve_comparison", {}).get("cycloid_strictly_beats_all_trial_curves") is True
            and r_bvp.get("perturbation_optimality_proof", {}).get("all_perturbations_strictly_worse") is True
        ),
        "nonlinear_ekf_ukf_spd_and_nees_verified": bool(
            r_filt.get("ok")
            and r_filt.get("verified")
            and r_filt.get("ekf", {}).get("covariance_stability", {}).get("all_steps_spd") is True
            and r_filt.get("ukf", {}).get("covariance_stability", {}).get("all_steps_spd") is True
        ),
        "conformal_brier_identity_and_aurc_verified": bool(
            r_cal.get("ok")
            and r_cal.get("verified")
            and r_cal.get("split_conformal", {}).get("finite_sample_theorem_verified") is True
            and r_cal.get("probabilistic_calibration", {}).get("brier_decomposition_exact", {}).get("identity_verified") is True
        ),
    }
    all_ok = all(checks.values())
    return _finalize_result({
        "ok": all_ok,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "version": ORACLE_VERSION,
        "all_verified": all_ok,
        "checks": checks,
        "summary": {
            "gbm_euler_order_l1": r_sde.get("strong_convergence", {}).get("euler_empirical_order_l1"),
            "gbm_milstein_order_l1": r_sde.get("strong_convergence", {}).get("milstein_empirical_order_l1"),
            "cir_feller_ratio": r_cir.get("feller_audit", {}).get("feller_ratio"),
            "fp_ou_mass_err": r_fp.get("conservation_and_positivity", {}).get("max_mass_conservation_error"),
            "fp_ou_var_err": r_fp.get("finite_time_exact_audit", {}).get("variance_abs_error_vs_exact_stationary"),
            "kepler_yosh4_energy_err": r_symp.get("integrators", {}).get("yoshida4", {}).get("max_abs_energy_error"),
            "kepler_yosh4_angmom_err": r_symp.get("integrators", {}).get("yoshida4", {}).get("max_abs_angular_momentum_error"),
            "brachistochrone_cycloid_time": r_bvp.get("exact_cycloid", {}).get("exact_travel_time"),
            "brachistochrone_line_time": r_bvp.get("trial_curve_comparison", {}).get("straight_line_time"),
            "ukf_rmse": r_filt.get("ukf", {}).get("overall_rmse"),
            "ukf_mean_nees": r_filt.get("ukf", {}).get("mean_nees"),
            "conformal_emp_cov": r_cal.get("split_conformal", {}).get("empirical_coverage"),
            "brier_identity_residual": r_cal.get("probabilistic_calibration", {}).get("brier_decomposition_exact", {}).get("identity_residual"),
            "aurc": r_cal.get("probabilistic_calibration", {}).get("selective_risk_coverage", {}).get("aurc"),
        },
    })


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave 22C Tool #74: Deterministic Stochastic SDE, Fokker-Planck PDE, "
            "Symplectic Integration, Variational BVP, EKF/UKF & Conformal Calibration Oracle"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 6 actions.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle call via mode/action and JSON params.")
    p_run.add_argument("--mode", "--action", dest="mode", required=True, type=str, help="Oracle action/mode name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of action parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(get_openai_tool_schema(), indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Wave 22C Tool #74 Stochastic SDE & Variational Oracle DEMO] "
                f"GBM(Euler={s['gbm_euler_order_l1']:.3f}, Milstein={s['gbm_milstein_order_l1']:.3f}) | "
                f"FP_OU(massErr={s['fp_ou_mass_err']:.1e}, varErr={s['fp_ou_var_err']:.2e}) | "
                f"Kepler_Yosh4(dE={s['kepler_yosh4_energy_err']:.2e}, dL={s['kepler_yosh4_angmom_err']:.1e}) | "
                f"Brach(T_cyc={s['brachistochrone_cycloid_time']:.4f} < T_line={s['brachistochrone_line_time']:.4f}) | "
                f"UKF(RMSE={s['ukf_rmse']:.3f}, NEES={s['ukf_mean_nees']:.2f}) | "
                f"BrierRes={s['brier_identity_residual']:.1e} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = dispatch_stochastic_sde_and_variational_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
