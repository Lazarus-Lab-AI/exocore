#!/usr/bin/env python3
"""Tool #51: Deterministic Convex Optimization (LP, QP, SDP, SOCP & ADMM/LASSO)
with Exact KKT & Strong-Duality Certificates.

100% deterministic, zero-fabrication convex optimization verification engine backed by
NumPy & SciPy (`scipy.optimize.linprog(method='highs')`, `scipy.linalg`, `scipy.optimize`),
ZERO eval/exec/compile/__import__, ZERO shell=True, strict dimension & iteration caps,
and guaranteed strict finite JSON (`json.dumps(..., allow_nan=False)`) on EVERY return path.

Modes:
  1. `lp_primal_dual_cert`:
     Exact Linear Program (`scipy.optimize.linprog(method='highs')`) solving
     min/max c^T x s.t. A_ub x <= b_ub, A_eq x = b_eq, l <= x <= u.
     Independently extracts and audits primal x*, dual shadow prices y*, equality
     multipliers nu*, bound multipliers (s_l, s_u), reduced costs, primal/dual
     feasibility, complementary slackness, and exact strong-duality gap
     |p* - d*| < 1e-8 (with |c^T x* - (-b^T y*)| for standard inequality form).
     Classifies infeasibility (with verified Phase-I Farkas certificate) and
     unboundedness (disambiguating dual-infeasible/primal-infeasible LPs and
     returning a verified feasible base point + recession ray).

  2. `convex_qp_kkt_solver`:
     Strictly convex / PSD Quadratic Program:
       min 0.5 x^T P x + q^T x + r  s.t.  A_eq x = b_eq, G x <= h, l <= x <= u.
     Verifies symmetry and P >= 0 via exact eigenvalues BEFORE solving (fail-closed
     rejection of non-PSD or non-symmetric P), checks polyhedral feasibility via
     Phase-I LP and Frank-Wolfe nullspace unboundedness for singular PSD P, solves
     via analytical KKT / Primal Active-Set / SLSQP + trust-constr with exact
     active-set linear-system polish & Dual KKT LP multiplier recovery, and audits
     stationarity, primal/dual feasibility, complementary slackness, and exact
     Wolfe/Dorn strong duality gap.

  3. `maxcut_sdp_and_psd_proj`:
     - `maxcut_sdp`: Semidefinite Programming relaxation for Max-Cut
       max (1/4) sum w_ij (1 - X_ij) = (1/4) <L, X>  s.t.  diag(X) = 1, X >= 0.
       Solved via primal-dual ADMM with adaptive penalty rho, strict feasible
       primal elliptope projection, strict feasible dual PSD shift certificate
       min sum(y_i) s.t. diag(y) - (1/4) L >= 0 (guaranteed upper bound!), exact
       complementary slackness <S, X>, analytical Goemans-Williamson expectation
       & deterministic seeded GW hyperplane rounding proving >= 0.878567 GW ratio.
     - `nearest_correlation`: Higham (2002) Dykstra alternating projections onto
       {X >= 0, diag(X) = 1} with exact smooth Lagrange dual polish & full KKT /
       strong-duality certificate.
     - `nearest_psd`: Higham (1988) exact Frobenius projection onto S_+^n with
       exact dual cone orthogonality <X*, Z*> = 0 and spectral distance proof.

  4. `socp_robust_portfolio`:
     Second-Order Cone & Markowitz risk-constrained portfolio optimization with
     exact PSD covariance audit, Cholesky/PSD factor L (L L^T = Sigma), dual
     second-order cone certificates, efficient frontier, and exact Sharpe ratio:
     - `min_variance`: min ||L^T w||_2 s.t. 1^T w = 1, w_min <= w <= w_max, mu^T w >= r_min
     - `mean_variance`: max mu^T w - lam * w^T Sigma w s.t. simplex/box/return constraints
     - `robust_socp`: True ellipsoidal uncertainty SOCP (utility form
       max mu^T w - kappa ||Q^{1/2} w||_2 - lam w^T Sigma w and min-risk form
       min ||L^T w||_2 s.t. mu^T w - kappa ||Q^{1/2} w||_2 >= r_min) with exact
       dual cone vectors (||u*||_2 <= 1, ||z*||_2 <= 1) & strong duality certificate
     - `max_sharpe`: Exact globally optimal tangency portfolio via Charnes-Cooper
       convex QP homogenization
     - `efficient_frontier`: Verified monotone/convex risk-return frontier + tangency bound

  5. `lasso_admm_sparse`:
     Exact ADMM (Cholesky/Woodbury + adaptive rho) and Cyclic Coordinate Descent
     with exact active-set polish for LASSO (min 0.5 ||A x - b||_2^2 + lam ||x||_1),
     Ridge, and Elastic-Net (0.5 ||A x - b||_2^2 + lam1 ||x||_1 + 0.5 lam2 ||x||_2^2).
     Independently audits exact subgradient KKT optimality residual
     (max_i |g_i| <= lam1 and g_i + lam1 sign(x*_i) = 0 on active support),
     exact scaled-residual dual objective & strong duality gap, sparsity count,
     critical lambda_max = ||A^T b||_inf, and full elastic-net trade-off path.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Any, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize


# ---------------------------------------------------------------------------
# Version, Constants & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

# Exact Goemans-Williamson (1995) approximation constant:
# alpha_GW = min_{-1 <= t < 1} (2 / pi) * arccos(t) / (1 - t)
GOEMANS_WILLIAMSON_ALPHA = 0.8785672057848516

# Strict fail-closed dimension & iteration caps (enforced BEFORE allocation)
MAX_LP_VARS = 500
MAX_LP_CONSTRAINTS = 1000
MAX_QP_VARS = 250
MAX_QP_CONSTRAINTS = 500
MAX_SDP_N = 80
MAX_SDP_ITERS = 10_000
MAX_GW_ROUNDS = 2048
MAX_EXACT_MAXCUT_N = 12
MAX_PORTFOLIO_ASSETS = 150
MAX_FRONTIER_POINTS = 50
MAX_LASSO_SAMPLES = 2000
MAX_LASSO_FEATURES = 500
MAX_LASSO_ITERS = 20_000
MAX_ELASTIC_PATH_POINTS = 25
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 256
MAX_ERROR_CHARS = 480
MAX_SERIALIZE_ELEMENTS = 16_384

_SYMMETRY_TOL = 1e-8
_PSD_TOL = 1e-8
_DEFAULT_KKT_TOL = 1e-7
_DEFAULT_LP_TOL = 1e-8


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_CONVEX_LP_QP_SDP_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "convex_lp_qp_sdp_oracle",
        "description": (
            "100% deterministic Convex Optimization Oracle (LP, QP, SDP, SOCP & ADMM/LASSO) "
            "with exact primal/dual feasibility, KKT stationarity, complementary slackness, "
            "and strong-duality certificates (NumPy/SciPy HiGHS backed; fail-closed finite JSON; "
            "strict dimension caps). Modes: "
            "`lp_primal_dual_cert` (exact HiGHS LP min/max with primal x*, shadow prices y*, "
            "reduced costs, complementary slackness, strong-duality gap <1e-8, Farkas infeasibility "
            "and recession-ray unboundedness certificates), "
            "`convex_qp_kkt_solver` (eigenvalue PSD-verified convex QP min 0.5 x^T P x + q^T x "
            "s.t. A_eq x = b_eq, G x <= h, l <= x <= u with active-set/SLSQP/trust-constr KKT "
            "polish, exact dual multipliers, and Wolfe/Dorn strong duality), "
            "`maxcut_sdp_and_psd_proj` (ops: `maxcut_sdp` ADMM SDP relaxation + rigorous dual "
            "upper bound + deterministic Goemans-Williamson >=0.878 rounding, `nearest_correlation` "
            "Higham 2002 Dykstra + dual polish, `nearest_psd` Higham 1988 exact projection), "
            "`socp_robust_portfolio` (ops: `min_variance`, `mean_variance`, `robust_socp` "
            "ellipsoidal uncertainty SOCP, `max_sharpe` Charnes-Cooper tangency, "
            "`efficient_frontier` with dual-cone KKT & Sharpe certificates), "
            "`lasso_admm_sparse` (ops: `lasso`, `ridge`, `elastic_net`, `elastic_net_path` via "
            "ADMM & coordinate descent with exact subgradient KKT residual, strong duality gap, "
            "and sparsity trade-off)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "lp_primal_dual_cert",
                        "convex_qp_kkt_solver",
                        "maxcut_sdp_and_psd_proj",
                        "socp_robust_portfolio",
                        "lasso_admm_sparse",
                    ],
                    "description": "Convex optimization oracle mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured problem parameters. Include optional `op` for "
                        "sub-mode selection (`maxcut_sdp`/`nearest_correlation`/`nearest_psd`, "
                        "`min_variance`/`mean_variance`/`robust_socp`/`max_sharpe`/`efficient_frontier`, "
                        "`lasso`/`ridge`/`elastic_net`/`elastic_net_path`)."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

CONVEX_LP_QP_SDP_ORACLE_TOOL_SCHEMA = OPENAI_CONVEX_LP_QP_SDP_ORACLE_TOOL_SCHEMA
OPENAI_TOOL_SCHEMA = OPENAI_CONVEX_LP_QP_SDP_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Strict Finite JSON & Input Validation Helpers
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    text = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(text) > MAX_ERROR_CHARS:
        return text[: MAX_ERROR_CHARS - 3] + "..."
    return text


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert NumPy/Python values into strictly finite JSON primitives."""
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
        if obj.size > MAX_SERIALIZE_ELEMENTS:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strict finite JSON (`allow_nan=False`) on EVERY return path."""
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
        if v is None or isinstance(v, (str, bool, int)):
            payload[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            payload[k] = v
        elif isinstance(v, (list, dict)):
            try:
                payload[k] = _to_json_safe(v)
            except Exception:
                pass
    return _finalize_result(payload)


def _pick(params: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in params and params[key] is not None:
            return params[key]
    return default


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


def _as_1d_array(
    raw: Any,
    name: str,
    *,
    max_len: int,
    min_len: int = 1,
    expected_len: int | None = None,
) -> np.ndarray:
    """Validate and parse a 1D finite real vector (rejecting bools, NaN/Inf, nested lists)."""
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_:
            raise ValueError(f"Vector '{name}' must contain finite numbers, not booleans")
        if raw.ndim != 1:
            raise ValueError(f"Vector '{name}' must be 1D, got shape {raw.shape}")
        if raw.size > max_len:
            raise ValueError(f"Vector '{name}' length {raw.size} exceeds cap <= {max_len}")
        arr = np.asarray(raw, dtype=np.float64)
    elif isinstance(raw, (list, tuple)):
        if len(raw) > max_len:
            raise ValueError(f"Vector '{name}' length {len(raw)} exceeds cap <= {max_len}")
        vals: list[float] = []
        for idx, item in enumerate(raw):
            if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)):
                raise ValueError(
                    f"Vector '{name}' element [{idx}] must be a finite number, got {type(item).__name__}"
                )
            fv = float(item)
            if not math.isfinite(fv):
                raise ValueError(f"Vector '{name}' element [{idx}] is non-finite ({item!r})")
            vals.append(fv)
        arr = np.asarray(vals, dtype=np.float64)
    else:
        raise ValueError(f"Vector '{name}' must be a 1D list of finite numbers, got {type(raw).__name__}")

    if arr.size < min_len:
        raise ValueError(f"Vector '{name}' must have length >= {min_len}, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Vector '{name}' contains non-finite values")
    if expected_len is not None and arr.size != expected_len:
        raise ValueError(f"Vector '{name}' length {arr.size} != expected {expected_len}")
    return arr


def _as_2d_array(
    raw: Any,
    name: str,
    *,
    max_rows: int,
    max_cols: int,
    expected_cols: int | None = None,
    expected_rows: int | None = None,
    allow_empty: bool = False,
) -> np.ndarray:
    """Validate and parse a 2D finite real matrix (rejecting bools, jagged rows, NaN/Inf)."""
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_:
            raise ValueError(f"Matrix '{name}' must contain finite numbers, not booleans")
        if raw.ndim != 2:
            raise ValueError(f"Matrix '{name}' must be 2D, got ndim={raw.ndim}")
        nrows, ncols = int(raw.shape[0]), int(raw.shape[1])
        if nrows > max_rows or ncols > max_cols:
            raise ValueError(
                f"Matrix '{name}' shape ({nrows}, {ncols}) exceeds caps <= ({max_rows}, {max_cols})"
            )
        arr = np.asarray(raw, dtype=np.float64)
    elif isinstance(raw, (list, tuple)):
        nrows = len(raw)
        if nrows == 0:
            if allow_empty:
                ncols = expected_cols if expected_cols is not None else 0
                return np.zeros((0, ncols), dtype=np.float64)
            raise ValueError(f"Matrix '{name}' must be non-empty")
        if nrows > max_rows:
            raise ValueError(f"Matrix '{name}' row count {nrows} exceeds cap <= {max_rows}")
        first = raw[0]
        if not isinstance(first, (list, tuple, np.ndarray)):
            raise ValueError(f"Matrix '{name}' must be a 2D list of rows")
        ncols = len(first)
        if ncols == 0:
            raise ValueError(f"Matrix '{name}' rows must be non-empty")
        if ncols > max_cols:
            raise ValueError(f"Matrix '{name}' column count {ncols} exceeds cap <= {max_cols}")
        rows_clean: list[list[float]] = []
        for i, row in enumerate(raw):
            if isinstance(row, np.ndarray):
                if row.dtype == np.bool_ or row.ndim != 1 or row.size != ncols:
                    raise ValueError(f"Matrix '{name}' row {i} has invalid shape or dtype")
                row_vals = [float(v) for v in row.tolist()]
            elif isinstance(row, (list, tuple)):
                if len(row) != ncols:
                    raise ValueError(f"Matrix '{name}' is jagged: row {i} has length {len(row)} != {ncols}")
                row_vals = []
                for j, item in enumerate(row):
                    if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)):
                        raise ValueError(
                            f"Matrix '{name}'[{i},{j}] must be a finite number, got {type(item).__name__}"
                        )
                    fv = float(item)
                    if not math.isfinite(fv):
                        raise ValueError(f"Matrix '{name}'[{i},{j}] is non-finite ({item!r})")
                    row_vals.append(fv)
            else:
                raise ValueError(f"Matrix '{name}' row {i} must be a list of numbers")
            if not all(math.isfinite(v) for v in row_vals):
                raise ValueError(f"Matrix '{name}' row {i} contains non-finite values")
            rows_clean.append(row_vals)
        arr = np.asarray(rows_clean, dtype=np.float64)
    else:
        raise ValueError(f"Matrix '{name}' must be a 2D list of finite numbers, got {type(raw).__name__}")

    if not allow_empty and (arr.shape[0] == 0 or arr.shape[1] == 0):
        raise ValueError(f"Matrix '{name}' must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Matrix '{name}' contains non-finite values")
    if expected_rows is not None and arr.shape[0] != expected_rows:
        raise ValueError(f"Matrix '{name}' row count {arr.shape[0]} != expected {expected_rows}")
    if expected_cols is not None and arr.shape[1] != expected_cols:
        raise ValueError(f"Matrix '{name}' col count {arr.shape[1]} != expected {expected_cols}")
    return arr


def _parse_bound_entry(val: Any, name: str, default_inf: float) -> float:
    """Parse a single lower/upper bound element (`None` -> default_inf, rejects bool/NaN)."""
    if val is None:
        return default_inf
    if isinstance(val, bool):
        raise ValueError(f"Bound '{name}' must be a number or null, not bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Bound '{name}' must be a number or null, got {type(val).__name__}")
    fv = float(val)
    if math.isnan(fv):
        raise ValueError(f"Bound '{name}' cannot be NaN")
    if math.isinf(fv):
        if default_inf < 0 and fv > 0:
            raise ValueError(f"Lower bound '{name}' cannot be +inf")
        if default_inf > 0 and fv < 0:
            raise ValueError(f"Upper bound '{name}' cannot be -inf")
        return fv
    return fv


def _parse_bounds(
    params: dict[str, Any],
    n: int,
    *,
    default_lb: float,
    default_ub: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse variable bounds from `bounds` (list of [l, u] pairs) or `lb`/`l` & `ub`/`u`."""
    raw_bounds = params.get("bounds")
    raw_lb = _pick(params, "lb", "l", "lower_bounds")
    raw_ub = _pick(params, "ub", "u", "upper_bounds")

    if raw_bounds is not None:
        if raw_lb is not None or raw_ub is not None:
            raise ValueError("Provide either 'bounds' or 'lb'/'ub', not both")
        if not isinstance(raw_bounds, (list, tuple)):
            raise ValueError("'bounds' must be a list of [lower, upper] pairs")
        if len(raw_bounds) != n:
            raise ValueError(f"'bounds' length {len(raw_bounds)} != variable dimension {n}")
        lb = np.empty(n, dtype=np.float64)
        ub = np.empty(n, dtype=np.float64)
        for i, pair in enumerate(raw_bounds):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"'bounds[{i}]' must be a 2-element [lower, upper] pair")
            lb[i] = _parse_bound_entry(pair[0], f"bounds[{i}][0]", -np.inf)
            ub[i] = _parse_bound_entry(pair[1], f"bounds[{i}][1]", np.inf)
        return lb, ub

    if raw_lb is None:
        lb = np.full(n, default_lb, dtype=np.float64)
    elif isinstance(raw_lb, (int, float, np.integer, np.floating)) and not isinstance(raw_lb, bool):
        v = _parse_bound_entry(raw_lb, "lb", -np.inf)
        lb = np.full(n, v, dtype=np.float64)
    elif isinstance(raw_lb, (list, tuple)):
        if len(raw_lb) != n:
            raise ValueError(f"'lb' length {len(raw_lb)} != variable dimension {n}")
        lb = np.asarray([_parse_bound_entry(v, f"lb[{i}]", -np.inf) for i, v in enumerate(raw_lb)], dtype=np.float64)
    else:
        raise ValueError(f"'lb' must be a list of length {n}, scalar, or null")

    if raw_ub is None:
        ub = np.full(n, default_ub, dtype=np.float64)
    elif isinstance(raw_ub, (int, float, np.integer, np.floating)) and not isinstance(raw_ub, bool):
        v = _parse_bound_entry(raw_ub, "ub", np.inf)
        ub = np.full(n, v, dtype=np.float64)
    elif isinstance(raw_ub, (list, tuple)):
        if len(raw_ub) != n:
            raise ValueError(f"'ub' length {len(raw_ub)} != variable dimension {n}")
        ub = np.asarray([_parse_bound_entry(v, f"ub[{i}]", np.inf) for i, v in enumerate(raw_ub)], dtype=np.float64)
    else:
        raise ValueError(f"'ub' must be a list of length {n}, scalar, or null")

    return lb, ub


def _parse_optional_linear_constraints(
    params: dict[str, Any],
    a_keys: tuple[str, ...],
    b_keys: tuple[str, ...],
    n: int,
    max_rows: int,
    label: str,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    raw_a = _pick(params, *a_keys)
    raw_b = _pick(params, *b_keys)
    if raw_a is None and raw_b is None:
        return None, None
    if (raw_a is None) != (raw_b is None):
        raise ValueError(f"Both '{a_keys[0]}' and '{b_keys[0]}' must be provided together for {label}")
    if isinstance(raw_a, (list, tuple)) and len(raw_a) == 0:
        if isinstance(raw_b, (list, tuple)) and len(raw_b) == 0:
            return None, None
        raise ValueError(f"Empty '{a_keys[0]}' paired with non-empty '{b_keys[0]}'")
    A = _as_2d_array(raw_a, a_keys[0], max_rows=max_rows, max_cols=n, expected_cols=n)
    b = _as_1d_array(raw_b, b_keys[0], max_len=max_rows, expected_len=A.shape[0])
    return A, b


def _check_symmetric_psd(
    M: np.ndarray,
    name: str,
    *,
    sym_tol: float = _SYMMETRY_TOL,
    psd_tol: float = _PSD_TOL,
) -> tuple[bool, dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Verify matrix symmetry and positive semidefiniteness via exact eigenvalues."""
    n = M.shape[0]
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        return False, {"status": "invalid_shape", "error": f"Matrix '{name}' must be square"}, M, np.array([]), np.array([])
    scale = max(1.0, float(np.max(np.abs(M))))
    asym = float(np.max(np.abs(M - M.T)))
    if asym > sym_tol * scale:
        return (
            False,
            {
                "status": "non_symmetric_rejected",
                "asymmetry_linf": asym,
                "error": f"Matrix '{name}' is not symmetric (max |M - M^T| = {asym:.3e} > {sym_tol * scale:.3e})",
            },
            M,
            np.array([]),
            np.array([]),
        )
    M_sym = 0.5 * (M + M.T)
    eigs, vecs = np.linalg.eigh(M_sym)
    min_eig = float(eigs[0])
    max_eig = float(eigs[-1])
    eig_scale = max(1.0, abs(max_eig))
    if min_eig < -psd_tol * eig_scale:
        return (
            False,
            {
                "status": "non_psd_rejected",
                "min_eigenvalue": min_eig,
                "max_eigenvalue": max_eig,
                "error": (
                    f"Matrix '{name}' is NOT positive semidefinite "
                    f"(min eigenvalue = {min_eig:.6e} < -{psd_tol * eig_scale:.2e})"
                ),
            },
            M_sym,
            eigs,
            vecs,
        )
    strictly_pd = min_eig > 1e-10 * eig_scale
    cond = float(max_eig / min_eig) if strictly_pd else None
    info: dict[str, Any] = {
        "asymmetry_linf": asym,
        "min_eigenvalue": min_eig,
        "max_eigenvalue": max_eig,
        "is_psd": True,
        "is_strictly_pd": strictly_pd,
        "convexity_class": "strictly_convex_pd" if strictly_pd else "convex_psd",
        "condition_number": cond,
        "numerical_rank": int(np.sum(eigs > 1e-10 * eig_scale)),
        "dimension": int(n),
    }
    return True, info, M_sym, eigs, vecs


def _phase1_feasibility_lp(
    n: int,
    A_ub: np.ndarray | None,
    b_ub: np.ndarray | None,
    A_eq: np.ndarray | None,
    b_eq: np.ndarray | None,
    lb: np.ndarray,
    ub: np.ndarray,
) -> dict[str, Any]:
    """Run exact Phase-I HiGHS LP: min t >= 0 s.t. A_ub x - t <= b_ub, |A_eq x - b_eq| <= t, l <= x <= u.

    Returns either a verified feasible point x0 (when t* <= 1e-9) or a verified Farkas
    infeasibility certificate (when t* > 1e-9).
    """
    rows_a: list[np.ndarray] = []
    rows_b: list[float] = []
    m_ub = 0 if A_ub is None else int(A_ub.shape[0])
    m_eq = 0 if A_eq is None else int(A_eq.shape[0])

    if A_ub is not None and b_ub is not None and m_ub > 0:
        rows_a.append(np.hstack([A_ub, -np.ones((m_ub, 1), dtype=np.float64)]))
        rows_b.extend(b_ub.tolist())
    if A_eq is not None and b_eq is not None and m_eq > 0:
        rows_a.append(np.hstack([A_eq, -np.ones((m_eq, 1), dtype=np.float64)]))
        rows_b.extend(b_eq.tolist())
        rows_a.append(np.hstack([-A_eq, -np.ones((m_eq, 1), dtype=np.float64)]))
        rows_b.extend((-b_eq).tolist())

    c_p1 = np.zeros(n + 1, dtype=np.float64)
    c_p1[-1] = 1.0
    bounds_p1: list[tuple[float | None, float | None]] = [
        (None if np.isneginf(lb[j]) else float(lb[j]), None if np.isposinf(ub[j]) else float(ub[j]))
        for j in range(n)
    ]
    bounds_p1.append((0.0, None))

    A_p1 = np.vstack(rows_a) if rows_a else None
    b_p1 = np.asarray(rows_b, dtype=np.float64) if rows_b else None
    res = linprog(c_p1, A_ub=A_p1, b_ub=b_p1, bounds=bounds_p1, method="highs")

    if res.status == 0 and res.x is not None:
        x0 = res.x[:n]
        t_star = float(res.x[-1])
        if t_star <= 1e-9:
            return {"feasible": True, "x0": x0, "phase1_residual": max(0.0, t_star)}

        # Extract exact Farkas infeasibility witness from Phase-I duals!
        lam_all = -np.asarray(res.ineqlin.marginals, dtype=np.float64) if (res.ineqlin is not None and len(res.ineqlin.marginals) > 0) else np.zeros(0, dtype=np.float64)
        s_l = np.asarray(res.lower.marginals[:n], dtype=np.float64) if res.lower is not None else np.zeros(n, dtype=np.float64)
        s_u = -np.asarray(res.upper.marginals[:n], dtype=np.float64) if res.upper is not None else np.zeros(n, dtype=np.float64)
        y_ub = lam_all[:m_ub] if m_ub > 0 else np.zeros(0, dtype=np.float64)
        if m_eq > 0:
            y_eq_pos = lam_all[m_ub : m_ub + m_eq]
            y_eq_neg = lam_all[m_ub + m_eq : m_ub + 2 * m_eq]
            y_eq = y_eq_pos - y_eq_neg
        else:
            y_eq = np.zeros(0, dtype=np.float64)

        grad = np.zeros(n, dtype=np.float64)
        if A_ub is not None and m_ub > 0:
            grad += A_ub.T @ y_ub
        if A_eq is not None and m_eq > 0:
            grad += A_eq.T @ y_eq
        grad = grad - s_l + s_u
        farkas_stat_err = float(np.max(np.abs(grad))) if n > 0 else 0.0

        farkas_val = 0.0
        if b_ub is not None and m_ub > 0:
            farkas_val -= float(b_ub @ y_ub)
        if b_eq is not None and m_eq > 0:
            farkas_val -= float(b_eq @ y_eq)
        for j in range(n):
            if np.isfinite(lb[j]):
                farkas_val += float(lb[j] * s_l[j])
            if np.isfinite(ub[j]):
                farkas_val -= float(ub[j] * s_u[j])

        return {
            "feasible": False,
            "phase1_residual": t_star,
            "farkas_certificate": {
                "farkas_y_ub": y_ub.tolist(),
                "farkas_y_eq": y_eq.tolist(),
                "farkas_s_lower": s_l.tolist(),
                "farkas_s_upper": s_u.tolist(),
                "farkas_stationarity_residual": farkas_stat_err,
                "farkas_contradiction_value": farkas_val,
                "farkas_verified": bool(farkas_stat_err <= 1e-7 and farkas_val > 1e-9),
            },
        }

    return {"feasible": False, "phase1_residual": None, "farkas_certificate": None}


def _find_lp_recession_ray(
    c_min: np.ndarray,
    A_ub: np.ndarray | None,
    A_eq: np.ndarray | None,
    lb: np.ndarray,
    ub: np.ndarray,
) -> dict[str, Any] | None:
    """Compute an explicit recession ray d with A_ub d <= 0, A_eq d = 0, c_min^T d < 0, ||d||_inf <= 1."""
    n = c_min.size
    d_bounds: list[tuple[float, float]] = []
    for j in range(n):
        lo = 0.0 if np.isfinite(lb[j]) else -1.0
        hi = 0.0 if np.isfinite(ub[j]) else 1.0
        d_bounds.append((lo, hi))
    b_ub_zero = np.zeros(A_ub.shape[0], dtype=np.float64) if A_ub is not None else None
    b_eq_zero = np.zeros(A_eq.shape[0], dtype=np.float64) if A_eq is not None else None
    res = linprog(c_min, A_ub=A_ub, b_ub=b_ub_zero, A_eq=A_eq, b_eq=b_eq_zero, bounds=d_bounds, method="highs")
    if res.status == 0 and res.x is not None:
        d = np.asarray(res.x, dtype=np.float64)
        slope = float(c_min @ d)
        ineq_v = float(np.max(np.maximum(0.0, A_ub @ d))) if A_ub is not None and A_ub.shape[0] > 0 else 0.0
        eq_v = float(np.max(np.abs(A_eq @ d))) if A_eq is not None and A_eq.shape[0] > 0 else 0.0
        if slope < -1e-9 and max(ineq_v, eq_v) <= 1e-8:
            return {
                "recession_ray": d.tolist(),
                "directional_objective_slope_min": slope,
                "ray_ineq_violation": ineq_v,
                "ray_eq_violation": eq_v,
                "ray_verified": True,
            }
    return None


# ===========================================================================
# MODE 1: `lp_primal_dual_cert`
# ===========================================================================
def solve_lp_primal_dual_cert(params: dict[str, Any]) -> dict[str, Any]:
    """Exact HiGHS Linear Program with Primal-Dual, Complementary Slackness & Strong Duality Certificate."""
    sense_raw = _as_str(params.get("sense", "min"), "sense", default="min").lower()
    if sense_raw in ("min", "minimize", "minimum"):
        sense = "min"
    elif sense_raw in ("max", "maximize", "maximum"):
        sense = "max"
    else:
        return _fail(f"Invalid LP sense '{sense_raw}'; expected 'min' or 'max'")

    if "c" not in params or params["c"] is None:
        return _fail("Missing required objective vector 'c'")
    c = _as_1d_array(params["c"], "c", max_len=MAX_LP_VARS, min_len=1)
    n = int(c.size)
    c_min = -c if sense == "max" else c.copy()

    A_ub, b_ub = _parse_optional_linear_constraints(
        params, ("A_ub", "G"), ("b_ub", "h"), n, MAX_LP_CONSTRAINTS, "LP inequalities"
    )
    A_eq, b_eq = _parse_optional_linear_constraints(
        params, ("A_eq",), ("b_eq",), n, MAX_LP_CONSTRAINTS, "LP equalities"
    )
    m_ub = 0 if A_ub is None else int(A_ub.shape[0])
    m_eq = 0 if A_eq is None else int(A_eq.shape[0])
    if m_ub + m_eq > MAX_LP_CONSTRAINTS:
        return _fail(f"Total LP constraints {m_ub + m_eq} exceeds cap <= {MAX_LP_CONSTRAINTS}")

    # Standard LP default bounds: x >= 0 (lb=0.0, ub=+inf) matching scipy.optimize.linprog
    lb, ub = _parse_bounds(params, n, default_lb=0.0, default_ub=np.inf)
    for j in range(n):
        if lb[j] > ub[j] + 1e-12:
            return _fail(
                f"Contradictory variable bounds at index {j}: lb={lb[j]} > ub={ub[j]}",
                status="infeasible",
                feasible=False,
            )

    duality_tol = _as_float(
        params.get("duality_tol", _DEFAULT_LP_TOL),
        "duality_tol",
        default=_DEFAULT_LP_TOL,
        strictly_positive=True,
        max_val=1e-2,
    )

    bounds_list: list[tuple[float | None, float | None]] = [
        (None if np.isneginf(lb[j]) else float(lb[j]), None if np.isposinf(ub[j]) else float(ub[j]))
        for j in range(n)
    ]

    res = linprog(
        c_min,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds_list,
        method="highs",
    )

    if res.status == 0 and res.x is not None:
        x_star = np.asarray(res.x, dtype=np.float64)
        p_min = float(c_min @ x_star)

        y_ub = (
            -np.asarray(res.ineqlin.marginals, dtype=np.float64)
            if (m_ub > 0 and res.ineqlin is not None and len(res.ineqlin.marginals) == m_ub)
            else np.zeros(m_ub, dtype=np.float64)
        )
        y_eq = (
            -np.asarray(res.eqlin.marginals, dtype=np.float64)
            if (m_eq > 0 and res.eqlin is not None and len(res.eqlin.marginals) == m_eq)
            else np.zeros(m_eq, dtype=np.float64)
        )
        s_l = (
            np.asarray(res.lower.marginals, dtype=np.float64)
            if (res.lower is not None and len(res.lower.marginals) == n)
            else np.zeros(n, dtype=np.float64)
        )
        s_u = (
            -np.asarray(res.upper.marginals, dtype=np.float64)
            if (res.upper is not None and len(res.upper.marginals) == n)
            else np.zeros(n, dtype=np.float64)
        )

        # Independent Primal Feasibility Audit
        if m_ub > 0 and A_ub is not None and b_ub is not None:
            slack_ub = b_ub - (A_ub @ x_star)
            primal_ineq_viol = float(np.max(np.maximum(0.0, -slack_ub)))
            active_ineq_indices = [int(i) for i in range(m_ub) if abs(slack_ub[i]) <= 1e-7]
        else:
            slack_ub = np.zeros(0, dtype=np.float64)
            primal_ineq_viol = 0.0
            active_ineq_indices = []

        if m_eq > 0 and A_eq is not None and b_eq is not None:
            primal_eq_viol = float(np.max(np.abs(A_eq @ x_star - b_eq)))
        else:
            primal_eq_viol = 0.0

        bound_viols = [0.0]
        for j in range(n):
            if np.isfinite(lb[j]):
                bound_viols.append(max(0.0, float(lb[j] - x_star[j])))
            if np.isfinite(ub[j]):
                bound_viols.append(max(0.0, float(x_star[j] - ub[j])))
        primal_bound_viol = float(max(bound_viols))
        primal_feas_res = max(primal_ineq_viol, primal_eq_viol, primal_bound_viol)

        # Independent Dual Feasibility & Stationarity Audit
        dual_nonneg_terms = [0.0]
        if m_ub > 0:
            dual_nonneg_terms.append(float(np.max(np.maximum(0.0, -y_ub))))
        dual_nonneg_terms.append(float(np.max(np.maximum(0.0, -s_l))))
        dual_nonneg_terms.append(float(np.max(np.maximum(0.0, -s_u))))
        dual_nonneg_viol = float(max(dual_nonneg_terms))

        reduced_min = c_min.copy()
        if m_ub > 0 and A_ub is not None:
            reduced_min = reduced_min + A_ub.T @ y_ub
        if m_eq > 0 and A_eq is not None:
            reduced_min = reduced_min + A_eq.T @ y_eq
        dual_stat_vec = reduced_min - s_l + s_u
        dual_stat_res = float(np.max(np.abs(dual_stat_vec)))
        dual_feas_res = max(dual_nonneg_viol, dual_stat_res)

        # Independent Complementary Slackness Audit (guarding against 0 * inf!)
        cs_terms = [0.0]
        if m_ub > 0:
            cs_terms.append(float(np.max(np.abs(y_ub * slack_ub))))
        for j in range(n):
            if np.isfinite(lb[j]):
                cs_terms.append(abs(float(s_l[j] * (x_star[j] - lb[j]))))
            else:
                cs_terms.append(abs(float(s_l[j])))
            if np.isfinite(ub[j]):
                cs_terms.append(abs(float(s_u[j] * (ub[j] - x_star[j]))))
            else:
                cs_terms.append(abs(float(s_u[j])))
        comp_slack_res = float(max(cs_terms))

        # Exact Dual Objective (internal min formulation):
        # d*_min = -b_ub^T y_ub - b_eq^T y_eq + sum_{l_j finite} l_j s_l_j - sum_{u_j finite} u_j s_u_j
        d_min = 0.0
        if m_ub > 0 and b_ub is not None:
            d_min -= float(b_ub @ y_ub)
        if m_eq > 0 and b_eq is not None:
            d_min -= float(b_eq @ y_eq)
        for j in range(n):
            if np.isfinite(lb[j]):
                d_min += float(lb[j] * s_l[j])
            if np.isfinite(ub[j]):
                d_min -= float(ub[j] * s_u[j])

        if sense == "max":
            primal_obj = -p_min
            dual_obj = -d_min
            reduced_costs = (-reduced_min).tolist()
        else:
            primal_obj = p_min
            dual_obj = d_min
            reduced_costs = reduced_min.tolist()

        duality_gap = abs(primal_obj - dual_obj)
        obj_scale = max(1.0, abs(primal_obj), abs(dual_obj))
        rel_gap = duality_gap / obj_scale

        strong_duality_verified = bool(
            primal_feas_res <= duality_tol * max(1.0, float(np.max(np.abs(x_star))) if n > 0 else 1.0)
            and dual_feas_res <= duality_tol * max(1.0, float(np.max(np.abs(c))))
            and comp_slack_res <= duality_tol * obj_scale
            and duality_gap <= duality_tol * obj_scale
        )

        # Clean signed zeros on non-negative multipliers purely for presentation
        y_ub_clean = [0.0 if abs(v) <= 1e-15 else float(v) for v in y_ub.tolist()]
        y_eq_clean = [0.0 if abs(v) <= 1e-15 else float(v) for v in y_eq.tolist()]
        s_l_clean = [0.0 if abs(v) <= 1e-15 else float(v) for v in s_l.tolist()]
        s_u_clean = [0.0 if abs(v) <= 1e-15 else float(v) for v in s_u.tolist()]

        return {
            "ok": True,
            "mode": "lp_primal_dual_cert",
            "status": "optimal",
            "sense": sense,
            "feasible": True,
            "bounded": True,
            "optimal": True,
            "n_vars": n,
            "n_ineq": m_ub,
            "n_eq": m_eq,
            "x": x_star.tolist(),
            "primal_objective": primal_obj,
            "dual_objective": dual_obj,
            "duality_gap": duality_gap,
            "relative_duality_gap": rel_gap,
            "strong_duality_verified": strong_duality_verified,
            "dual_shadow_prices_ub": y_ub_clean,
            "dual_shadow_prices_eq": y_eq_clean,
            "dual_lower_bounds": s_l_clean,
            "dual_upper_bounds": s_u_clean,
            "reduced_costs": reduced_costs,
            "slack_ub": slack_ub.tolist(),
            "active_ineq_indices": active_ineq_indices,
            "primal_feasibility_residual": primal_feas_res,
            "dual_feasibility_residual": dual_feas_res,
            "complementary_slackness_residual": comp_slack_res,
            "kkt_certificate": {
                "primal_ineq_violation": primal_ineq_viol,
                "primal_eq_violation": primal_eq_viol,
                "primal_bound_violation": primal_bound_viol,
                "dual_nonneg_violation": dual_nonneg_viol,
                "dual_stationarity_residual": dual_stat_res,
                "complementary_slackness_residual": comp_slack_res,
                "duality_gap": duality_gap,
                "duality_tol": duality_tol,
                "verified": strong_duality_verified,
            },
            "solver_iterations": int(getattr(res, "nit", 0) or 0),
        }

    # Infeasible (status 2) OR Unbounded / Dual-Infeasible (status 3):
    # Disambiguate cleanly via exact Phase-I LP!
    if res.status in (2, 3):
        p1 = _phase1_feasibility_lp(n, A_ub, b_ub, A_eq, b_eq, lb, ub)
        if not p1["feasible"]:
            return {
                "ok": True,
                "mode": "lp_primal_dual_cert",
                "status": "infeasible",
                "sense": sense,
                "feasible": False,
                "bounded": None,
                "optimal": False,
                "n_vars": n,
                "n_ineq": m_ub,
                "n_eq": m_eq,
                "strong_duality_verified": False,
                "phase1_residual": p1["phase1_residual"],
                "farkas_certificate": p1["farkas_certificate"],
                "solver_message": _truncate_err(str(res.message)),
            }

        # Primal IS feasible -> verify explicit unbounded recession ray!
        ray_cert = _find_lp_recession_ray(c_min, A_ub, A_eq, lb, ub)
        return {
            "ok": True,
            "mode": "lp_primal_dual_cert",
            "status": "unbounded",
            "sense": sense,
            "feasible": True,
            "bounded": False,
            "optimal": False,
            "n_vars": n,
            "n_ineq": m_ub,
            "n_eq": m_eq,
            "strong_duality_verified": False,
            "feasible_base_point": p1["x0"].tolist(),
            "recession_ray_certificate": ray_cert,
            "solver_message": _truncate_err(str(res.message)),
        }

    return _fail(
        f"HiGHS LP solver failed with status {res.status}: {res.message}",
        mode="lp_primal_dual_cert",
        solver_status=int(res.status),
    )


# ===========================================================================
# MODE 2: `convex_qp_kkt_solver` (and reusable core QP KKT Engine)
# ===========================================================================
def _solve_kkt_linear_system(
    P: np.ndarray,
    q: np.ndarray,
    A_eq_full: np.ndarray | None,
    b_eq_full: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Solve exact equality-constrained QP KKT system:
       P x + A^T nu = -q,   A x = b
    reducing linearly dependent rows of A via SVD if needed.
    """
    n = P.shape[0]
    if A_eq_full is None or A_eq_full.shape[0] == 0:
        try:
            x = np.linalg.solve(P, -q)
            if np.all(np.isfinite(x)):
                return x, np.zeros(0, dtype=np.float64)
        except np.linalg.LinAlgError:
            pass
        x, _, _, _ = np.linalg.lstsq(P, -q, rcond=1e-12)
        return x, np.zeros(0, dtype=np.float64)

    m = A_eq_full.shape[0]
    assert b_eq_full is not None
    # SVD row reduction of A_eq_full to handle linearly dependent active constraints cleanly
    U, s, Vt = np.linalg.svd(A_eq_full, full_matrices=False)
    s_tol = 1e-11 * max(1.0, float(s[0])) if s.size > 0 else 1e-11
    rank = int(np.sum(s > s_tol))
    if rank == 0:
        if float(np.max(np.abs(b_eq_full))) > 1e-8:
            return None
        return _solve_kkt_linear_system(P, q, None, None)

    # Check consistency of b_eq_full in column space of A_eq_full
    U_r = U[:, :rank]
    s_r = s[:rank]
    Vt_r = Vt[:rank, :]
    b_proj = U_r @ (U_r.T @ b_eq_full)
    if float(np.linalg.norm(b_eq_full - b_proj)) > 1e-7 * max(1.0, float(np.linalg.norm(b_eq_full))):
        return None

    # Reduced system: Vt_r x = (U_r^T b) / s_r
    A_red = Vt_r
    b_red = (U_r.T @ b_eq_full) / s_r
    K = np.zeros((n + rank, n + rank), dtype=np.float64)
    K[:n, :n] = P
    K[:n, n:] = A_red.T
    K[n:, :n] = A_red
    rhs = np.concatenate([-q, b_red])

    try:
        sol = np.linalg.solve(K, rhs)
    except np.linalg.LinAlgError:
        sol, _, _, _ = np.linalg.lstsq(K, rhs, rcond=1e-12)

    if not np.all(np.isfinite(sol)):
        return None
    x = sol[:n]
    nu_red = sol[n:]
    # Map reduced multipliers back to original rows: A_full^T nu_full = A_red^T nu_red
    # Since A_full = U_r diag(s_r) Vt_r, A_full^T (U_r (nu_red / s_r)) = Vt_r^T nu_red!
    nu_full = U_r @ (nu_red / s_r)
    return x, nu_full


def _recover_qp_dual_multipliers_lp(
    grad_x: np.ndarray,
    A_eq: np.ndarray | None,
    C_ineq: np.ndarray | None,
    active_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Recover exact KKT multipliers (nu_eq, lam_ineq >= 0) minimizing
       ||grad_x + A_eq^T nu_eq + C_active^T lam_active||_inf
    via a tiny exact HiGHS LP (handles LICQ degeneracy seamlessly!).
    """
    n = grad_x.size
    m_eq = 0 if A_eq is None else int(A_eq.shape[0])
    m_in = 0 if C_ineq is None else int(C_ineq.shape[0])
    active_idx = np.flatnonzero(active_mask) if m_in > 0 else np.zeros(0, dtype=int)
    k_act = int(active_idx.size)

    if m_eq == 0 and k_act == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(m_in, dtype=np.float64), float(np.max(np.abs(grad_x)))

    # Variables: [nu_eq (m_eq free), lam_act (k_act >= 0), t (>= 0)]
    n_vars = m_eq + k_act + 1
    c_lp = np.zeros(n_vars, dtype=np.float64)
    c_lp[-1] = 1.0

    # Matrix M_cols: n x (m_eq + k_act)
    cols: list[np.ndarray] = []
    if m_eq > 0 and A_eq is not None:
        cols.append(A_eq.T)
    if k_act > 0 and C_ineq is not None:
        cols.append(C_ineq[active_idx, :].T)
    M_cols = np.hstack(cols) if cols else np.zeros((n, 0), dtype=np.float64)

    # Constraints:
    #   M_cols z - t*1 <= -grad_x
    #  -M_cols z - t*1 <= +grad_x
    A_lp = np.vstack([
        np.hstack([M_cols, -np.ones((n, 1), dtype=np.float64)]),
        np.hstack([-M_cols, -np.ones((n, 1), dtype=np.float64)]),
    ])
    b_lp = np.concatenate([-grad_x, grad_x])
    bounds_lp: list[tuple[float | None, float | None]] = (
        [(None, None)] * m_eq + [(0.0, None)] * k_act + [(0.0, None)]
    )

    res = linprog(c_lp, A_ub=A_lp, b_ub=b_lp, bounds=bounds_lp, method="highs")
    if res.status == 0 and res.x is not None:
        z = np.asarray(res.x, dtype=np.float64)
        nu = z[:m_eq] if m_eq > 0 else np.zeros(0, dtype=np.float64)
        lam = np.zeros(m_in, dtype=np.float64)
        if k_act > 0:
            lam[active_idx] = np.maximum(0.0, z[m_eq : m_eq + k_act])
        stat = grad_x.copy()
        if m_eq > 0 and A_eq is not None:
            stat += A_eq.T @ nu
        if m_in > 0 and C_ineq is not None:
            stat += C_ineq.T @ lam
        return nu, lam, float(np.max(np.abs(stat)))

    return np.zeros(m_eq, dtype=np.float64), np.zeros(m_in, dtype=np.float64), float(np.max(np.abs(grad_x)))


def _active_set_qp(
    P: np.ndarray,
    q: np.ndarray,
    A_eq: np.ndarray | None,
    b_eq: np.ndarray | None,
    C_ineq: np.ndarray | None,
    d_ineq: np.ndarray | None,
    x0: np.ndarray,
    max_iter: int = 400,
) -> np.ndarray:
    """Primal Active-Set QP solver (Nocedal & Wright Alg. 16.3) starting from feasible x0."""
    n = P.shape[0]
    m_eq = 0 if A_eq is None else int(A_eq.shape[0])
    m_in = 0 if C_ineq is None else int(C_ineq.shape[0])
    x = x0.copy()
    if m_in == 0:
        sol = _solve_kkt_linear_system(P, q, A_eq, b_eq)
        return sol[0] if sol is not None else x

    assert C_ineq is not None and d_ineq is not None
    # Initial working set: linearly independent active inequalities at x0
    working: list[int] = []
    for i in range(m_in):
        if C_ineq[i] @ x >= d_ineq[i] - 1e-8:
            # Maintain row independence
            cand_rows = [C_ineq[j] for j in working] + [C_ineq[i]]
            if A_eq is not None and m_eq > 0:
                M_test = np.vstack([A_eq, np.asarray(cand_rows)])
            else:
                M_test = np.asarray(cand_rows)
            if np.linalg.matrix_rank(M_test, tol=1e-10) > np.linalg.matrix_rank(M_test[:-1], tol=1e-10) if M_test.shape[0] > 1 else True:
                working.append(i)

    for _ in range(max_iter):
        # Solve step p minimizing 0.5 p^T P p + (P x + q)^T p s.t. A_eq p = 0, C_W p = 0
        g_cur = P @ x + q
        if m_eq > 0 and A_eq is not None and len(working) > 0:
            A_w = np.vstack([A_eq, C_ineq[working, :]])
        elif m_eq > 0 and A_eq is not None:
            A_w = A_eq
        elif len(working) > 0:
            A_w = C_ineq[working, :]
        else:
            A_w = None
        b_w = np.zeros(A_w.shape[0], dtype=np.float64) if A_w is not None else None

        sol = _solve_kkt_linear_system(P, g_cur, A_w, b_w)
        if sol is None:
            break
        p, mults = sol

        if float(np.linalg.norm(p)) <= 1e-11 * max(1.0, float(np.linalg.norm(x))):
            if len(working) == 0:
                break
            lam_w = mults[m_eq:]
            min_idx_pos = int(np.argmin(lam_w))
            if float(lam_w[min_idx_pos]) >= -1e-10:
                # Reached exact KKT optimum!
                break
            # Drop constraint with most negative Lagrange multiplier
            working.pop(min_idx_pos)
        else:
            # Compute maximum feasible step alpha in [0, 1]
            alpha = 1.0
            blocking: int | None = None
            working_set = set(working)
            cp = C_ineq @ p
            cx = C_ineq @ x
            for i in range(m_in):
                if i in working_set:
                    continue
                if cp[i] > 1e-12:
                    step_i = (d_ineq[i] - cx[i]) / cp[i]
                    if step_i < alpha - 1e-14:
                        alpha = max(0.0, float(step_i))
                        blocking = i
            x = x + alpha * p
            if blocking is not None and blocking not in working_set:
                working.append(blocking)
    return x


def _solve_convex_qp_core(
    P_sym: np.ndarray,
    q: np.ndarray,
    r: float,
    A_eq: np.ndarray | None,
    b_eq: np.ndarray | None,
    G: np.ndarray | None,
    h: np.ndarray | None,
    lb: np.ndarray,
    ub: np.ndarray,
    psd_info: dict[str, Any],
    eigs: np.ndarray,
    vecs: np.ndarray,
    kkt_tol: float = _DEFAULT_KKT_TOL,
) -> dict[str, Any]:
    """Core exact convex QP solver & full KKT + Wolfe/Dorn strong duality certifier."""
    n = int(P_sym.shape[0])
    m_eq_orig = 0 if A_eq is None else int(A_eq.shape[0])
    m_g = 0 if G is None else int(G.shape[0])

    # Validate non-contradictory variable bounds
    for j in range(n):
        if lb[j] > ub[j] + 1e-12:
            return _fail(
                f"Contradictory variable bounds at index {j}: lb={lb[j]} > ub={ub[j]}",
                status="infeasible",
                feasible=False,
            )

    has_constraints = (
        m_eq_orig > 0
        or m_g > 0
        or bool(np.any(np.isfinite(lb)))
        or bool(np.any(np.isfinite(ub)))
    )

    # Step 1: Feasibility check (Phase-I LP)
    if has_constraints:
        p1 = _phase1_feasibility_lp(n, G, h, A_eq, b_eq, lb, ub)
        if not p1["feasible"]:
            return _fail(
                f"Convex QP feasible region is empty (Phase-I residual = {p1['phase1_residual']})",
                status="infeasible",
                feasible=False,
                phase1_residual=p1["phase1_residual"],
                farkas_certificate=p1["farkas_certificate"],
            )
        x0 = p1["x0"]
    else:
        x0 = np.zeros(n, dtype=np.float64)

    # Step 2: Frank-Wolfe exact unboundedness check for singular PSD P
    if not psd_info["is_strictly_pd"]:
        eig_scale = max(1.0, abs(float(eigs[-1])))
        null_mask = eigs <= 1e-10 * eig_scale
        if np.any(null_mask):
            N_basis = vecs[:, null_mask]
            k_null = int(N_basis.shape[1])
            c_ray = N_basis.T @ q
            A_ub_ray_rows: list[np.ndarray] = []
            if G is not None and m_g > 0:
                A_ub_ray_rows.append(G @ N_basis)
            for j in range(n):
                if np.isfinite(lb[j]):
                    A_ub_ray_rows.append(-N_basis[j : j + 1, :])
                if np.isfinite(ub[j]):
                    A_ub_ray_rows.append(N_basis[j : j + 1, :])
            A_ub_ray = np.vstack(A_ub_ray_rows) if A_ub_ray_rows else None
            b_ub_ray = np.zeros(A_ub_ray.shape[0], dtype=np.float64) if A_ub_ray is not None else None
            A_eq_ray = (A_eq @ N_basis) if (A_eq is not None and m_eq_orig > 0) else None
            b_eq_ray = np.zeros(m_eq_orig, dtype=np.float64) if A_eq_ray is not None else None
            res_ray = linprog(
                c_ray,
                A_ub=A_ub_ray,
                b_ub=b_ub_ray,
                A_eq=A_eq_ray,
                b_eq=b_eq_ray,
                bounds=[(-1.0, 1.0)] * k_null,
                method="highs",
            )
            if res_ray.status == 0 and res_ray.x is not None and float(res_ray.fun) < -1e-9:
                d_ray = N_basis @ np.asarray(res_ray.x, dtype=np.float64)
                return {
                    "ok": True,
                    "mode": "convex_qp_kkt_solver",
                    "status": "unbounded",
                    "feasible": True,
                    "bounded": False,
                    "optimal": False,
                    "psd_certificate": psd_info,
                    "recession_ray": d_ray.tolist(),
                    "directional_slope": float(q @ d_ray),
                    "quad_ray_norm": float(np.linalg.norm(P_sym @ d_ray)),
                    "kkt_verified": False,
                }

    # Step 3: Build internal unified constraints separating fixed variables (lb == ub)
    fixed_vars = [j for j in range(n) if np.isfinite(lb[j]) and np.isfinite(ub[j]) and abs(ub[j] - lb[j]) <= 1e-12]
    fixed_set = set(fixed_vars)

    eq_rows: list[np.ndarray] = []
    eq_rhs: list[np.ndarray] = []
    if A_eq is not None and b_eq is not None and m_eq_orig > 0:
        eq_rows.append(A_eq)
        eq_rhs.append(b_eq)
    if fixed_vars:
        E_fix = np.zeros((len(fixed_vars), n), dtype=np.float64)
        b_fix = np.zeros(len(fixed_vars), dtype=np.float64)
        for idx, j in enumerate(fixed_vars):
            E_fix[idx, j] = 1.0
            b_fix[idx] = 0.5 * (lb[j] + ub[j])
        eq_rows.append(E_fix)
        eq_rhs.append(b_fix)
    A_eq_int = np.vstack(eq_rows) if eq_rows else None
    b_eq_int = np.concatenate(eq_rhs) if eq_rhs else None

    ineq_rows: list[np.ndarray] = []
    ineq_rhs: list[float] = []
    ineq_meta: list[tuple[str, int]] = []
    if G is not None and h is not None and m_g > 0:
        for i in range(m_g):
            ineq_rows.append(G[i])
            ineq_rhs.append(float(h[i]))
            ineq_meta.append(("ineq", i))
    for j in range(n):
        if j in fixed_set:
            continue
        if np.isfinite(lb[j]):
            row = np.zeros(n, dtype=np.float64)
            row[j] = -1.0
            ineq_rows.append(row)
            ineq_rhs.append(float(-lb[j]))
            ineq_meta.append(("lower", j))
        if np.isfinite(ub[j]):
            row = np.zeros(n, dtype=np.float64)
            row[j] = 1.0
            ineq_rows.append(row)
            ineq_rhs.append(float(ub[j]))
            ineq_meta.append(("upper", j))

    C_int = np.asarray(ineq_rows, dtype=np.float64) if ineq_rows else None
    d_int = np.asarray(ineq_rhs, dtype=np.float64) if ineq_rhs else None
    m_in_int = 0 if C_int is None else int(C_int.shape[0])

    def _eval_candidate(x_cand: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray, float]:
        """Evaluate primal feasibility, dual KKT stationarity, and objective for candidate x."""
        p_viol = 0.0
        if A_eq_int is not None and b_eq_int is not None and A_eq_int.shape[0] > 0:
            p_viol = max(p_viol, float(np.max(np.abs(A_eq_int @ x_cand - b_eq_int))))
        if C_int is not None and d_int is not None and m_in_int > 0:
            slacks = d_int - C_int @ x_cand
            p_viol = max(p_viol, float(np.max(np.maximum(0.0, -slacks))))
            act_mask = slacks <= 1e-6 * max(1.0, float(np.max(np.abs(d_int))))
        else:
            act_mask = np.zeros(0, dtype=bool)
        g_val = P_sym @ x_cand + q
        nu_int, lam_int, stat_err = _recover_qp_dual_multipliers_lp(g_val, A_eq_int, C_int, act_mask)
        obj_val = 0.5 * float(x_cand @ (P_sym @ x_cand)) + float(q @ x_cand) + r
        return p_viol, stat_err, nu_int, lam_int, obj_val

    def _polish_candidate(x_cand: np.ndarray) -> np.ndarray:
        """Attempt exact equality KKT linear-system polish on active constraints."""
        if C_int is None or d_int is None or m_in_int == 0:
            sol = _solve_kkt_linear_system(P_sym, q, A_eq_int, b_eq_int)
            return sol[0] if sol is not None else x_cand

        slacks = d_int - C_int @ x_cand
        tol_act = 1e-5 * max(1.0, float(np.max(np.abs(d_int))))
        act_mask = slacks <= tol_act
        g_val = P_sym @ x_cand + q
        _, lam_int, _ = _recover_qp_dual_multipliers_lp(g_val, A_eq_int, C_int, act_mask)

        # Try strictly positive multiplier set first, then full active set
        strict_idx = np.flatnonzero(lam_int > 1e-10)
        all_idx = np.flatnonzero(act_mask)
        best_x = x_cand
        best_p, best_s, _, _, best_obj = _eval_candidate(x_cand)
        best_score = max(best_p, best_s)

        for idx_set in (strict_idx, all_idx):
            eq_list_a = []
            eq_list_b = []
            if A_eq_int is not None and b_eq_int is not None and A_eq_int.shape[0] > 0:
                eq_list_a.append(A_eq_int)
                eq_list_b.append(b_eq_int)
            if idx_set.size > 0:
                eq_list_a.append(C_int[idx_set, :])
                eq_list_b.append(d_int[idx_set])
            A_pol = np.vstack(eq_list_a) if eq_list_a else None
            b_pol = np.concatenate(eq_list_b) if eq_list_b else None
            sol = _solve_kkt_linear_system(P_sym, q, A_pol, b_pol)
            if sol is None:
                continue
            x_pol = sol[0]
            p_v, s_v, _, _, obj_v = _eval_candidate(x_pol)
            score = max(p_v, s_v)
            if p_v <= 1e-8 and score < best_score - 1e-15 and obj_v <= best_obj + 1e-8 * max(1.0, abs(best_obj)):
                best_x = x_pol
                best_score = score
                best_obj = obj_v
        return best_x

    # Step 4: Solve via Exact KKT (if no inequalities), else Active-Set + SLSQP + trust-constr
    candidates: list[tuple[str, np.ndarray]] = []
    if not has_constraints:
        # Unconstrained exact solve
        if psd_info["is_strictly_pd"]:
            cf = cho_factor(P_sym, lower=True, check_finite=False)
            x_unc = cho_solve(cf, -q, check_finite=False)
        else:
            eig_scale = max(1.0, abs(float(eigs[-1])))
            inv_eigs = np.where(eigs > 1e-10 * eig_scale, 1.0 / np.maximum(eigs, 1e-15), 0.0)
            x_unc = (vecs * inv_eigs) @ (vecs.T @ (-q))
        candidates.append(("analytic_unconstrained", x_unc))
    elif m_in_int == 0:
        sol_eq = _solve_kkt_linear_system(P_sym, q, A_eq_int, b_eq_int)
        if sol_eq is not None:
            candidates.append(("analytic_kkt_equality", sol_eq[0]))
    else:
        # 1. Exact Primal Active-Set QP
        x_as = _active_set_qp(P_sym, q, A_eq_int, b_eq_int, C_int, d_int, x0, max_iter=400)
        candidates.append(("active_set", _polish_candidate(x_as)))

        p_as, s_as, _, _, _ = _eval_candidate(candidates[0][1])
        # 2. If Active-Set didn't reach < 1e-10, run SciPy SLSQP and trust-constr + polish
        if max(p_as, s_as) > 1e-10:
            def _fun(x_v: np.ndarray) -> float:
                return 0.5 * float(x_v @ (P_sym @ x_v)) + float(q @ x_v) + r

            def _jac(x_v: np.ndarray) -> np.ndarray:
                return P_sym @ x_v + q

            slsqp_cons: list[dict[str, Any]] = []
            if A_eq is not None and b_eq is not None and m_eq_orig > 0:
                slsqp_cons.append({
                    "type": "eq",
                    "fun": lambda xv, A=A_eq, b=b_eq: A @ xv - b,
                    "jac": lambda xv, A=A_eq: A,
                })
            if G is not None and h is not None and m_g > 0:
                slsqp_cons.append({
                    "type": "ineq",
                    "fun": lambda xv, Gm=G, hv=h: hv - Gm @ xv,
                    "jac": lambda xv, Gm=G: -Gm,
                })
            scipy_bounds = [
                (None if np.isneginf(lb[j]) else float(lb[j]), None if np.isposinf(ub[j]) else float(ub[j]))
                for j in range(n)
            ]
            res_slsqp = minimize(
                _fun,
                x0,
                jac=_jac,
                method="SLSQP",
                bounds=scipy_bounds,
                constraints=slsqp_cons,
                options={"ftol": 1e-14, "maxiter": 1000},
            )
            if res_slsqp.x is not None and np.all(np.isfinite(res_slsqp.x)):
                candidates.append(("slsqp_polished", _polish_candidate(np.asarray(res_slsqp.x, dtype=np.float64))))

            p_best_so_far = min(max(_eval_candidate(c[1])[0], _eval_candidate(c[1])[1]) for c in candidates)
            if p_best_so_far > 1e-8:
                tc_cons = []
                if A_eq is not None and b_eq is not None and m_eq_orig > 0:
                    tc_cons.append(LinearConstraint(A_eq, b_eq, b_eq))
                if G is not None and h is not None and m_g > 0:
                    tc_cons.append(LinearConstraint(G, -np.inf, h))
                res_tc = minimize(
                    _fun,
                    x0,
                    jac=_jac,
                    hess=lambda xv: P_sym,
                    method="trust-constr",
                    bounds=Bounds(lb, ub),
                    constraints=tc_cons,
                    options={"gtol": 1e-12, "xtol": 1e-12, "maxiter": 500},
                )
                if res_tc.x is not None and np.all(np.isfinite(res_tc.x)):
                    candidates.append(("trust_constr_polished", _polish_candidate(np.asarray(res_tc.x, dtype=np.float64))))

    if not candidates:
        return _fail("Convex QP solver failed to produce a finite candidate solution", status="solver_error")

    # Select candidate with lowest primal + KKT stationarity residual (breaking ties by objective)
    best_method = candidates[0][0]
    x_star = candidates[0][1]
    best_eval = _eval_candidate(x_star)
    best_key = (best_eval[0] > 1e-7, max(best_eval[0], best_eval[1]), best_eval[4])
    for meth, xc in candidates[1:]:
        ev = _eval_candidate(xc)
        key = (ev[0] > 1e-7, max(ev[0], ev[1]), ev[4])
        if key < best_key:
            best_method = meth
            x_star = xc
            best_eval = ev
            best_key = key

    _, _, nu_int, lam_int, primal_obj = best_eval

    # Map internal multipliers back to original (nu_eq, lam_ineq, s_lower, s_upper)
    nu_eq = nu_int[:m_eq_orig] if m_eq_orig > 0 else np.zeros(0, dtype=np.float64)
    lam_ineq = np.zeros(m_g, dtype=np.float64)
    s_l = np.zeros(n, dtype=np.float64)
    s_u = np.zeros(n, dtype=np.float64)

    for idx_f, j in enumerate(fixed_vars):
        nu_f = float(nu_int[m_eq_orig + idx_f])
        if nu_f >= 0.0:
            s_u[j] = nu_f
        else:
            s_l[j] = -nu_f

    for idx_i, (kind, orig_idx) in enumerate(ineq_meta):
        val = float(lam_int[idx_i])
        if kind == "ineq":
            lam_ineq[orig_idx] = val
        elif kind == "lower":
            s_l[orig_idx] = val
        elif kind == "upper":
            s_u[orig_idx] = val

    # Step 5: COMPLETELY INDEPENDENT KKT & Strong Duality Audit on Original Matrices!
    if m_g > 0 and G is not None and h is not None:
        slack_g = h - (G @ x_star)
        primal_ineq_viol = float(np.max(np.maximum(0.0, -slack_g)))
        active_ineq = [int(i) for i in range(m_g) if abs(slack_g[i]) <= 1e-6]
    else:
        slack_g = np.zeros(0, dtype=np.float64)
        primal_ineq_viol = 0.0
        active_ineq = []

    if m_eq_orig > 0 and A_eq is not None and b_eq is not None:
        primal_eq_viol = float(np.max(np.abs(A_eq @ x_star - b_eq)))
    else:
        primal_eq_viol = 0.0

    b_viols = [0.0]
    for j in range(n):
        if np.isfinite(lb[j]):
            b_viols.append(max(0.0, float(lb[j] - x_star[j])))
        if np.isfinite(ub[j]):
            b_viols.append(max(0.0, float(x_star[j] - ub[j])))
    primal_bound_viol = float(max(b_viols))
    primal_feas_res = max(primal_ineq_viol, primal_eq_viol, primal_bound_viol)

    dual_nonneg_terms = [0.0, float(np.max(np.maximum(0.0, -s_l))), float(np.max(np.maximum(0.0, -s_u)))]
    if m_g > 0:
        dual_nonneg_terms.append(float(np.max(np.maximum(0.0, -lam_ineq))))
    dual_nonneg_viol = float(max(dual_nonneg_terms))

    g_dual = q.copy()
    if m_eq_orig > 0 and A_eq is not None:
        g_dual = g_dual + A_eq.T @ nu_eq
    if m_g > 0 and G is not None:
        g_dual = g_dual + G.T @ lam_ineq
    g_dual = g_dual - s_l + s_u

    kkt_stat_vec = P_sym @ x_star + g_dual
    kkt_stat_res = float(np.max(np.abs(kkt_stat_vec)))

    cs_terms = [0.0]
    if m_g > 0:
        cs_terms.append(float(np.max(np.abs(lam_ineq * slack_g))))
    for j in range(n):
        if np.isfinite(lb[j]):
            cs_terms.append(abs(float(s_l[j] * (x_star[j] - lb[j]))))
        else:
            cs_terms.append(abs(float(s_l[j])))
        if np.isfinite(ub[j]):
            cs_terms.append(abs(float(s_u[j] * (ub[j] - x_star[j]))))
        else:
            cs_terms.append(abs(float(s_u[j])))
    comp_slack_res = float(max(cs_terms))

    # Exact Wolfe / Dorn Dual Objective:
    lin_dual = r
    if m_eq_orig > 0 and b_eq is not None:
        lin_dual -= float(b_eq @ nu_eq)
    if m_g > 0 and h is not None:
        lin_dual -= float(h @ lam_ineq)
    for j in range(n):
        if np.isfinite(lb[j]):
            lin_dual += float(lb[j] * s_l[j])
        if np.isfinite(ub[j]):
            lin_dual -= float(ub[j] * s_u[j])

    if psd_info["is_strictly_pd"]:
        # Independent pure dual objective -0.5 g_dual^T P^{-1} g_dual + lin_dual
        cf = cho_factor(P_sym, lower=True, check_finite=False)
        p_inv_g = cho_solve(cf, g_dual, check_finite=False)
        dual_obj = -0.5 * float(g_dual @ p_inv_g) + lin_dual
        dual_form = "pure_wolfe_pd"
    else:
        # Exact Dorn dual objective -0.5 x*^T P x* + lin_dual (valid at stationarity)
        dual_obj = -0.5 * float(x_star @ (P_sym @ x_star)) + lin_dual
        dual_form = "dorn_psd"

    duality_gap = abs(primal_obj - dual_obj)
    scale_ref = max(1.0, abs(primal_obj), abs(dual_obj), float(np.linalg.norm(q, np.inf)))
    kkt_verified = bool(
        primal_feas_res <= kkt_tol * max(1.0, float(np.linalg.norm(x_star, np.inf)))
        and dual_nonneg_viol <= kkt_tol
        and kkt_stat_res <= kkt_tol * scale_ref
        and comp_slack_res <= kkt_tol * scale_ref
        and duality_gap <= kkt_tol * scale_ref
    )

    return {
        "ok": True,
        "mode": "convex_qp_kkt_solver",
        "status": "optimal" if kkt_verified else "suboptimal_tolerance",
        "feasible": True,
        "bounded": True,
        "optimal": kkt_verified,
        "solver_method": best_method,
        "n_vars": n,
        "n_eq": m_eq_orig,
        "n_ineq": m_g,
        "x": x_star.tolist(),
        "primal_objective": primal_obj,
        "dual_objective": dual_obj,
        "dual_form": dual_form,
        "duality_gap": duality_gap,
        "relative_duality_gap": duality_gap / max(1.0, abs(primal_obj), abs(dual_obj)),
        "dual_eq_nu": nu_eq.tolist(),
        "dual_ineq_lambda": lam_ineq.tolist(),
        "dual_lower": s_l.tolist(),
        "dual_upper": s_u.tolist(),
        "slack_ineq": slack_g.tolist(),
        "active_ineq_indices": active_ineq,
        "primal_feasibility_residual": primal_feas_res,
        "kkt_stationarity_residual": kkt_stat_res,
        "complementary_slackness_residual": comp_slack_res,
        "dual_nonneg_violation": dual_nonneg_viol,
        "kkt_verified": kkt_verified,
        "psd_certificate": psd_info,
        "kkt_certificate": {
            "primal_ineq_violation": primal_ineq_viol,
            "primal_eq_violation": primal_eq_viol,
            "primal_bound_violation": primal_bound_viol,
            "dual_nonneg_violation": dual_nonneg_viol,
            "stationarity_residual": kkt_stat_res,
            "complementary_slackness_residual": comp_slack_res,
            "duality_gap": duality_gap,
            "kkt_tol": kkt_tol,
            "verified": kkt_verified,
        },
    }


def solve_convex_qp_kkt(params: dict[str, Any]) -> dict[str, Any]:
    """Solve convex QP: min 0.5 x^T P x + q^T x + r s.t. A_eq x = b_eq, G x <= h, l <= x <= u."""
    raw_P = _pick(params, "P", "Q", "H")
    raw_q = _pick(params, "q", "c")
    if raw_P is None:
        return _fail("Missing required quadratic Hessian matrix 'P'")
    if raw_q is None:
        return _fail("Missing required linear objective vector 'q'")

    P = _as_2d_array(raw_P, "P", max_rows=MAX_QP_VARS, max_cols=MAX_QP_VARS)
    if P.shape[0] != P.shape[1]:
        return _fail(f"Matrix 'P' must be square, got shape {P.shape}")
    n = int(P.shape[0])
    q = _as_1d_array(raw_q, "q", max_len=MAX_QP_VARS, expected_len=n)
    r = _as_float(params.get("r", 0.0), "r", default=0.0)
    kkt_tol = _as_float(
        params.get("kkt_tol", _DEFAULT_KKT_TOL),
        "kkt_tol",
        default=_DEFAULT_KKT_TOL,
        strictly_positive=True,
        max_val=1e-2,
    )

    ok_psd, psd_info, P_sym, eigs, vecs = _check_symmetric_psd(P, "P")
    if not ok_psd:
        return _fail(
            psd_info["error"],
            mode="convex_qp_kkt_solver",
            status=psd_info["status"],
            min_eigenvalue=psd_info.get("min_eigenvalue"),
            max_eigenvalue=psd_info.get("max_eigenvalue"),
            asymmetry_linf=psd_info.get("asymmetry_linf"),
        )

    A_eq, b_eq = _parse_optional_linear_constraints(
        params, ("A_eq",), ("b_eq",), n, MAX_QP_CONSTRAINTS, "QP equalities"
    )
    G, h = _parse_optional_linear_constraints(
        params, ("G", "A_ub"), ("h", "b_ub"), n, MAX_QP_CONSTRAINTS, "QP inequalities"
    )
    m_total = (0 if A_eq is None else A_eq.shape[0]) + (0 if G is None else G.shape[0])
    if m_total > MAX_QP_CONSTRAINTS:
        return _fail(f"Total QP linear constraints {m_total} exceeds cap <= {MAX_QP_CONSTRAINTS}")

    # Standard QP default bounds: unconstrained (-inf, +inf) unless explicitly specified
    lb, ub = _parse_bounds(params, n, default_lb=-np.inf, default_ub=np.inf)

    return _solve_convex_qp_core(P_sym, q, r, A_eq, b_eq, G, h, lb, ub, psd_info, eigs, vecs, kkt_tol=kkt_tol)


# ===========================================================================
# MODE 3: `maxcut_sdp_and_psd_proj`
# ===========================================================================
def _project_psd(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact spectral projection onto S_+^n returning (X_psd, Z_neg, eigs, vecs)."""
    M_sym = 0.5 * (M + M.T)
    eigs, vecs = np.linalg.eigh(M_sym)
    w_pos = np.maximum(eigs, 0.0)
    w_neg = np.maximum(-eigs, 0.0)
    X_psd = (vecs * w_pos) @ vecs.T
    X_psd = 0.5 * (X_psd + X_psd.T)
    Z_neg = (vecs * w_neg) @ vecs.T
    Z_neg = 0.5 * (Z_neg + Z_neg.T)
    return X_psd, Z_neg, eigs, vecs


def _higham_nearest_correlation_core(
    A: np.ndarray,
    max_iter: int = 1000,
    tol: float = 1e-11,
) -> dict[str, Any]:
    """Higham (2002) Dykstra Alternating Projections + Exact Smooth Lagrange Dual Polish."""
    n = int(A.shape[0])
    A_sym = 0.5 * (A + A.T)
    skew_dist2 = float(np.sum((A - A_sym) ** 2))

    # Stage 1: Classic Higham (2002) Dykstra's alternating projections
    Y = A_sym.copy()
    dS = np.zeros_like(A_sym)
    dykstra_iters = 0
    X_dyk = A_sym.copy()
    for it in range(1, max_iter + 1):
        dykstra_iters = it
        R = Y - dS
        X_dyk, _, _, _ = _project_psd(R)
        dS = X_dyk - R
        Y_new = X_dyk.copy()
        np.fill_diagonal(Y_new, 1.0)
        diff = float(np.linalg.norm(X_dyk - Y_new, "fro"))
        Y = Y_new
        if diff <= tol * max(1.0, float(np.linalg.norm(A_sym, "fro"))):
            break

    # Stage 2: Exact smooth unconstrained Lagrange dual maximization:
    #   max_lam  0.5||A_sym||_F^2 - 0.5||P_+(A_sym - diag(lam))||_F^2 - sum(lam)
    normA2 = 0.5 * float(np.sum(A_sym * A_sym))

    def _neg_dual_and_grad(lam: np.ndarray) -> tuple[float, np.ndarray]:
        B = A_sym - np.diag(lam)
        B = 0.5 * (B + B.T)
        w, V = np.linalg.eigh(B)
        wp = np.maximum(w, 0.0)
        Xp = (V * wp) @ V.T
        val = 0.5 * float(np.sum(wp * wp)) + float(np.sum(lam)) - normA2
        grad = 1.0 - np.diag(Xp)
        return val, grad

    lam0 = np.diag(A_sym) - 1.0
    res_dual = minimize(
        _neg_dual_and_grad,
        lam0,
        jac=True,
        method="BFGS",
        options={"gtol": 1e-13, "maxiter": 400},
    )
    lam_star = np.asarray(res_dual.x, dtype=np.float64)
    B_star = 0.5 * ((A_sym - np.diag(lam_star)) + (A_sym - np.diag(lam_star)).T)
    X_star, Z_star, eigs_b, _ = _project_psd(B_star)

    # Verify primal feasibility, KKT & strong duality
    diag_err = float(np.max(np.abs(np.diag(X_star) - 1.0)))
    # Ensure exact unit diagonal if tiny 1e-12 residual exists, while keeping PSD
    X_eigs = np.linalg.eigvalsh(X_star)
    min_eig_x = float(X_eigs[0])
    min_eig_z = float(np.linalg.eigvalsh(Z_star)[0])

    primal_obj = 0.5 * float(np.sum((X_star - A_sym) ** 2))
    dual_obj = -float(res_dual.fun)
    duality_gap = abs(primal_obj - dual_obj)
    kkt_stat = float(np.linalg.norm(X_star - A_sym + np.diag(lam_star) - Z_star, "fro"))
    comp_slack = abs(float(np.sum(Z_star * X_star)))
    dykstra_vs_dual_diff = float(np.linalg.norm(X_dyk - X_star, "fro"))
    frob_dist_sym = float(np.linalg.norm(X_star - A_sym, "fro"))
    frob_dist_full = math.sqrt(frob_dist_sym ** 2 + skew_dist2)

    kkt_verified = bool(
        diag_err <= 1e-8
        and min_eig_x >= -1e-10
        and min_eig_z >= -1e-10
        and kkt_stat <= 1e-8 * max(1.0, float(np.linalg.norm(A_sym, "fro")))
        and comp_slack <= 1e-8 * max(1.0, float(np.linalg.norm(A_sym, "fro")))
        and duality_gap <= 1e-8 * max(1.0, primal_obj)
    )

    return {
        "ok": True,
        "mode": "maxcut_sdp_and_psd_proj",
        "op": "nearest_correlation",
        "status": "optimal" if kkt_verified else "suboptimal_tolerance",
        "n": n,
        "X_nearest_correlation": X_star.tolist(),
        "dual_diag_lambda": lam_star.tolist(),
        "frobenius_distance": frob_dist_full,
        "frobenius_distance_sym": frob_dist_sym,
        "primal_objective": primal_obj,
        "dual_objective": dual_obj,
        "duality_gap": duality_gap,
        "min_eigenvalue": min_eig_x,
        "max_eigenvalue": float(X_eigs[-1]),
        "max_diagonal_error": diag_err,
        "kkt_stationarity_residual": kkt_stat,
        "complementary_slackness_residual": comp_slack,
        "dykstra_iterations": dykstra_iters,
        "dykstra_vs_dual_frobenius_diff": dykstra_vs_dual_diff,
        "kkt_verified": kkt_verified,
    }


def _higham_nearest_psd_core(A: np.ndarray) -> dict[str, Any]:
    """Higham (1988) Theorem 2.1 exact Frobenius-nearest PSD matrix projection."""
    n = int(A.shape[0])
    A_sym = 0.5 * (A + A.T)
    A_skew = 0.5 * (A - A.T)
    X_psd, Z_neg, eigs, _ = _project_psd(A_sym)

    frob_dist_direct = float(np.linalg.norm(A - X_psd, "fro"))
    frob_dist_theorem = math.sqrt(
        float(np.sum(A_skew ** 2)) + float(np.sum(np.minimum(eigs, 0.0) ** 2))
    )
    theorem_err = abs(frob_dist_direct - frob_dist_theorem)
    kkt_stat = float(np.linalg.norm(X_psd - A_sym - Z_neg, "fro"))
    comp_slack = abs(float(np.sum(X_psd * Z_neg)))
    min_eig_x = float(np.linalg.eigvalsh(X_psd)[0])
    min_eig_z = float(np.linalg.eigvalsh(Z_neg)[0])

    # Exact strong duality for min 0.5||X - A_sym||_F^2 s.t. X >= 0:
    # Dual: max_{Z >= 0} 0.5||A_sym||_F^2 - 0.5||A_sym + Z||_F^2 = 0.5||Z*||_F^2
    primal_obj = 0.5 * float(np.sum((X_psd - A_sym) ** 2))
    dual_obj = 0.5 * float(np.sum(A_sym ** 2)) - 0.5 * float(np.sum((A_sym + Z_neg) ** 2))
    duality_gap = abs(primal_obj - dual_obj)

    scale = max(1.0, float(np.linalg.norm(A, "fro")))
    kkt_verified = bool(
        min_eig_x >= -1e-10 * scale
        and min_eig_z >= -1e-10 * scale
        and kkt_stat <= 1e-10 * scale
        and comp_slack <= 1e-10 * scale ** 2
        and theorem_err <= 1e-10 * scale
        and duality_gap <= 1e-10 * scale ** 2
    )

    return {
        "ok": True,
        "mode": "maxcut_sdp_and_psd_proj",
        "op": "nearest_psd",
        "status": "optimal" if kkt_verified else "suboptimal_tolerance",
        "n": n,
        "X_nearest_psd": X_psd.tolist(),
        "input_min_eigenvalue": float(eigs[0]),
        "input_max_eigenvalue": float(eigs[-1]),
        "output_min_eigenvalue": min_eig_x,
        "output_max_eigenvalue": float(np.linalg.eigvalsh(X_psd)[-1]),
        "frobenius_distance": frob_dist_direct,
        "higham_theorem_distance": frob_dist_theorem,
        "theorem_discrepancy": theorem_err,
        "primal_objective": primal_obj,
        "dual_objective": dual_obj,
        "duality_gap": duality_gap,
        "kkt_stationarity_residual": kkt_stat,
        "complementary_slackness_residual": comp_slack,
        "negative_eigenvalue_count": int(np.sum(eigs < -1e-12 * scale)),
        "kkt_verified": kkt_verified,
    }


def _parse_maxcut_weights(params: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Parse symmetric nonnegative adjacency/weight matrix W from `W`/`weight_matrix`/`adjacency` or `edges`."""
    raw_w = _pick(params, "W", "weight_matrix", "adjacency")
    raw_edges = params.get("edges")

    if raw_w is not None:
        W = _as_2d_array(raw_w, "W", max_rows=MAX_SDP_N, max_cols=MAX_SDP_N)
        if W.shape[0] != W.shape[1]:
            raise ValueError(f"Weight matrix 'W' must be square, got shape {W.shape}")
        n = int(W.shape[0])
        if n < 2:
            raise ValueError(f"Max-Cut graph must have at least 2 vertices, got n={n}")
        asym = float(np.max(np.abs(W - W.T)))
        scale = max(1.0, float(np.max(np.abs(W))))
        if asym > 1e-8 * scale:
            raise ValueError(f"Max-Cut weight matrix 'W' must be symmetric (max |W - W^T| = {asym:.3e})")
        W = 0.5 * (W + W.T)
        if float(np.max(np.abs(np.diag(W)))) > 1e-10 * scale:
            raise ValueError("Max-Cut weight matrix 'W' must have zero diagonal (no self-loops)")
        np.fill_diagonal(W, 0.0)
        if float(np.min(W)) < -1e-12:
            raise ValueError("Max-Cut GW SDP requires non-negative edge weights W_ij >= 0")
        W = np.maximum(W, 0.0)
        return W, n

    if raw_edges is not None:
        if not isinstance(raw_edges, (list, tuple)):
            raise ValueError("'edges' must be a list of [u, v] or [u, v, weight] entries")
        if len(raw_edges) > MAX_SDP_N * MAX_SDP_N:
            raise ValueError(f"'edges' length {len(raw_edges)} exceeds cap")
        max_node = -1
        parsed_edges: list[tuple[int, int, float]] = []
        for idx, edge in enumerate(raw_edges):
            if not isinstance(edge, (list, tuple)) or len(edge) not in (2, 3):
                raise ValueError(f"Edge [{idx}] must be [u, v] or [u, v, weight]")
            u = _as_int(edge[0], f"edges[{idx}][0]", min_val=0, max_val=MAX_SDP_N - 1)
            v = _as_int(edge[1], f"edges[{idx}][1]", min_val=0, max_val=MAX_SDP_N - 1)
            if u == v:
                raise ValueError(f"Self-loop edge ({u}, {v}) not allowed in Max-Cut")
            w_val = _as_float(edge[2], f"edges[{idx}][2]", non_negative=True) if len(edge) == 3 else 1.0
            parsed_edges.append((u, v, w_val))
            max_node = max(max_node, u, v)
        n_param = params.get("n") or params.get("n_nodes")
        if n_param is not None:
            n = _as_int(n_param, "n", min_val=2, max_val=MAX_SDP_N)
            if max_node >= n:
                raise ValueError(f"Edge vertex index {max_node} >= n={n}")
        else:
            if max_node < 1:
                raise ValueError("Provide at least one edge between distinct vertices or specify 'n'")
            n = max_node + 1
        W = np.zeros((n, n), dtype=np.float64)
        for u, v, w_val in parsed_edges:
            W[u, v] += w_val
            W[v, u] += w_val
        return W, n

    raise ValueError("Provide either symmetric weight matrix 'W' or edge list 'edges' for maxcut_sdp")


def _exact_maxcut_bruteforce(W: np.ndarray) -> tuple[float, list[int]]:
    """Exact brute-force integer Max-Cut for small graphs (n <= MAX_EXACT_MAXCUT_N)."""
    n = int(W.shape[0])
    # Fix s_0 = +1 by Z2 symmetry -> 2^(n-1) states
    n_states = 1 << (n - 1)
    bits = np.arange(n_states, dtype=np.int64)[:, None]
    shifts = np.arange(n - 1, dtype=np.int64)[None, :]
    rest = np.where((bits >> shifts) & 1, 1.0, -1.0)
    S = np.hstack([np.ones((n_states, 1), dtype=np.float64), rest])
    # Cut(s) = 0.25 * (sum(W) - s^T W s)
    total_w = float(np.sum(W))
    quad = np.einsum("bi,ij,bj->b", S, W, S)
    cuts = 0.25 * (total_w - quad)
    best_idx = int(np.argmax(cuts))
    return float(cuts[best_idx]), [int(v) for v in S[best_idx].tolist()]


def _solve_maxcut_sdp_core(params: dict[str, Any]) -> dict[str, Any]:
    """Max-Cut SDP via Primal-Dual ADMM + Dual Certificate + Deterministic Goemans-Williamson Rounding."""
    W, n = _parse_maxcut_weights(params)
    max_iter = _as_int(params.get("max_iter", 4000), "max_iter", default=4000, min_val=50, max_val=MAX_SDP_ITERS)
    tol = _as_float(params.get("tol", 1e-8), "tol", default=1e-8, strictly_positive=True, max_val=1e-2)
    gw_rounds = _as_int(
        _pick(params, "gw_rounds", "num_rounds", default=256),
        "gw_rounds",
        default=256,
        min_val=1,
        max_val=MAX_GW_ROUNDS,
    )
    seed = _as_int(params.get("seed", 42), "seed", default=42, min_val=0, max_val=2**31 - 1)
    local_search = _as_bool(params.get("local_search", False), "local_search", default=False)
    include_exact_small = _as_bool(params.get("verify_exact_small", True), "verify_exact_small", default=True)

    total_edge_weight = 0.5 * float(np.sum(W))
    L = np.diag(np.sum(W, axis=1)) - W
    C = 0.25 * L  # Primal objective: max <C, X> s.t. diag(X)=1, X >= 0

    if total_edge_weight <= 1e-15:
        X_feas = np.eye(n, dtype=np.float64)
        y_cert = np.zeros(n, dtype=np.float64)
        return {
            "ok": True,
            "mode": "maxcut_sdp_and_psd_proj",
            "op": "maxcut_sdp",
            "status": "optimal",
            "n": n,
            "total_edge_weight": 0.0,
            "sdp_primal_bound": 0.0,
            "sdp_dual_upper_bound": 0.0,
            "sdp_duality_gap": 0.0,
            "gw_expected_cut": 0.0,
            "gw_best_cut": 0.0,
            "gw_best_spin_assignment": [1] * n,
            "gw_partition": [[i for i in range(n)], []],
            "gw_empirical_ratio": 1.0,
            "gw_expected_ratio": 1.0,
            "gw_theorem_constant": GOEMANS_WILLIAMSON_ALPHA,
            "gw_bound_verified": True,
            "primal_diag_residual": 0.0,
            "primal_min_eigenvalue": 1.0,
            "dual_min_eigenvalue": 0.0,
            "complementary_slackness_residual": 0.0,
            "kkt_verified": True,
            "admm_iterations": 0,
            "X_sdp": X_feas.tolist(),
            "dual_y": y_cert.tolist(),
        }

    # Primal-Dual ADMM for:
    #   min_{y, S >= 0} 1^T y  s.t. diag(y) - S = C  (with primal multiplier X >= 0)
    X = np.eye(n, dtype=np.float64)
    S = np.eye(n, dtype=np.float64)
    y = np.diag(C).copy() + 0.5
    c_norm = max(1.0, float(np.linalg.norm(C, "fro")))
    rho = 1.0 / max(1.0, c_norm / max(1.0, math.sqrt(n)))

    admm_iters = 0
    for it in range(1, max_iter + 1):
        admm_iters = it
        y = np.diag(S) + np.diag(C) + (np.diag(X) - 1.0) / rho
        M = np.diag(y) - C - X / rho
        M = 0.5 * (M + M.T)
        w, V = np.linalg.eigh(M)
        w_pos = np.maximum(w, 0.0)
        w_neg = np.maximum(-w, 0.0)
        S_new = (V * w_pos) @ V.T
        X_new = rho * ((V * w_neg) @ V.T)

        r_eq = float(np.linalg.norm(np.diag(y) - S_new - C, "fro"))
        r_diag = float(np.linalg.norm(np.diag(X_new) - 1.0))
        s_admm = rho * float(np.linalg.norm(np.diag(S_new - S)))
        S = S_new
        X = X_new

        if it % 20 == 0:
            if r_eq > 10.0 * s_admm and rho < 1e6:
                rho *= 2.0
            elif s_admm > 10.0 * r_eq and rho > 1e-6:
                rho *= 0.5

        if r_eq <= tol * c_norm and r_diag <= tol * math.sqrt(n) and s_admm <= tol * c_norm:
            break

    # Strictly feasible primal elliptope projection:
    # Normalize diagonal via D X D when diag(X) > 0 (preserves exact PSD and exact diag=1!)
    X = 0.5 * (X + X.T)
    diag_x = np.diag(X)
    if float(np.min(diag_x)) > 1e-10:
        inv_sqrt_d = 1.0 / np.sqrt(diag_x)
        X_feas = (X * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
        X_feas = 0.5 * (X_feas + X_feas.T)
        eigs_x, vecs_x = np.linalg.eigh(X_feas)
        if float(eigs_x[0]) < 0.0:
            X_feas = (vecs_x * np.maximum(eigs_x, 0.0)) @ vecs_x.T
            d2 = np.sqrt(np.maximum(np.diag(X_feas), 1e-15))
            X_feas = (X_feas / d2[:, None]) / d2[None, :]
            X_feas = 0.5 * (X_feas + X_feas.T)
    else:
        corr_res = _higham_nearest_correlation_core(X)
        X_feas = np.asarray(corr_res["X_nearest_correlation"], dtype=np.float64)

    eigs_feas, vecs_feas = np.linalg.eigh(X_feas)
    primal_min_eig = float(eigs_feas[0])
    primal_diag_err = float(np.max(np.abs(np.diag(X_feas) - 1.0)))
    sdp_primal = float(np.sum(C * X_feas))

    # Strictly feasible dual certificate: S_cert = diag(y_cert) - C >= 0
    S_raw = 0.5 * ((np.diag(y) - C) + (np.diag(y) - C).T)
    dual_raw_min_eig = float(np.linalg.eigvalsh(S_raw)[0])
    shift = max(0.0, -dual_raw_min_eig)
    y_cert = y + shift
    S_cert = 0.5 * ((np.diag(y_cert) - C) + (np.diag(y_cert) - C).T)
    dual_min_eig = float(np.linalg.eigvalsh(S_cert)[0])
    sdp_dual_upper = float(np.sum(y_cert))

    duality_gap = abs(sdp_dual_upper - sdp_primal)
    comp_slack = abs(float(np.sum(S_cert * X_feas)))

    # Deterministic Goemans-Williamson Hyperplane Rounding:
    # Factor X_feas = V_embed V_embed^T with unit-norm rows
    V_embed = vecs_feas * np.sqrt(np.maximum(eigs_feas, 0.0))[None, :]
    row_norms = np.linalg.norm(V_embed, axis=1, keepdims=True)
    V_embed = np.where(row_norms > 1e-15, V_embed / np.maximum(row_norms, 1e-15), 0.0)

    # Exact analytical GW expected cut value: E[Cut_GW] = sum_{i<j} w_ij * arccos(X_ij) / pi
    # = 0.5 * sum_{i,j} W_ij * arccos(clip(X_ij, -1, 1)) / pi
    cos_mat = np.clip(X_feas, -1.0, 1.0)
    gw_expected_cut = 0.5 * float(np.sum(W * (np.arccos(cos_mat) / math.pi)))
    gw_expected_ratio = gw_expected_cut / sdp_dual_upper if sdp_dual_upper > 1e-15 else 1.0

    # Seeded deterministic random hyperplanes
    rng = np.random.default_rng(seed)
    R_hyp = rng.standard_normal((n, gw_rounds))
    proj = V_embed @ R_hyp
    spins = np.where(proj >= 0.0, 1.0, -1.0)  # shape (n, gw_rounds)
    # Cut(s) = 0.25 * (sum(W) - s^T W s)
    sum_W = float(np.sum(W))
    quad_vals = np.sum(spins * (W @ spins), axis=0)
    cuts_all = 0.25 * (sum_W - quad_vals)
    best_r = int(np.argmax(cuts_all))
    gw_best_cut = float(cuts_all[best_r])
    best_spin = spins[:, best_r].copy()
    # Canonicalize sign so vertex 0 is +1
    if best_spin[0] < 0.0:
        best_spin = -best_spin

    polished_cut = gw_best_cut
    polished_spin = best_spin.copy()
    if local_search:
        for _ in range(10 * n):
            improved = False
            for i in range(n):
                delta = float(polished_spin[i] * (W[i] @ polished_spin))
                if delta > 1e-12:
                    polished_spin[i] = -polished_spin[i]
                    polished_cut += delta
                    improved = True
            if not improved:
                break
        if polished_spin[0] < 0.0:
            polished_spin = -polished_spin

    part_pos = [int(i) for i in range(n) if best_spin[i] > 0]
    part_neg = [int(i) for i in range(n) if best_spin[i] < 0]
    gw_emp_ratio = gw_best_cut / sdp_dual_upper if sdp_dual_upper > 1e-15 else 1.0

    scale_sdp = max(1.0, sdp_dual_upper)
    kkt_verified = bool(
        primal_diag_err <= 1e-6
        and primal_min_eig >= -1e-7
        and dual_min_eig >= -1e-7
        and duality_gap <= 1e-5 * scale_sdp
        and comp_slack <= 1e-5 * scale_sdp
    )
    gw_bound_verified = bool(
        gw_best_cut <= sdp_dual_upper + 1e-7
        and sdp_primal <= sdp_dual_upper + 1e-7
        and gw_expected_ratio >= GOEMANS_WILLIAMSON_ALPHA - 1e-5
    )

    out: dict[str, Any] = {
        "ok": True,
        "mode": "maxcut_sdp_and_psd_proj",
        "op": "maxcut_sdp",
        "status": "optimal" if kkt_verified else "suboptimal_tolerance",
        "n": n,
        "total_edge_weight": total_edge_weight,
        "sdp_primal_bound": sdp_primal,
        "sdp_dual_upper_bound": sdp_dual_upper,
        "sdp_duality_gap": duality_gap,
        "relative_duality_gap": duality_gap / scale_sdp,
        "gw_expected_cut": gw_expected_cut,
        "gw_best_cut": gw_best_cut,
        "gw_mean_cut": float(np.mean(cuts_all)),
        "gw_best_spin_assignment": [int(v) for v in best_spin.tolist()],
        "gw_partition": [part_pos, part_neg],
        "gw_expected_ratio": gw_expected_ratio,
        "gw_empirical_ratio": gw_emp_ratio,
        "gw_theorem_constant": GOEMANS_WILLIAMSON_ALPHA,
        "gw_bound_verified": gw_bound_verified,
        "gw_rounds": gw_rounds,
        "seed": seed,
        "primal_diag_residual": primal_diag_err,
        "primal_min_eigenvalue": primal_min_eig,
        "dual_min_eigenvalue": dual_min_eig,
        "complementary_slackness_residual": comp_slack,
        "kkt_verified": kkt_verified,
        "admm_iterations": admm_iters,
        "X_sdp": X_feas.tolist(),
        "dual_y": y_cert.tolist(),
    }
    if local_search:
        out["local_search_cut"] = polished_cut
        out["local_search_spin_assignment"] = [int(v) for v in polished_spin.tolist()]
    if include_exact_small and n <= MAX_EXACT_MAXCUT_N:
        ex_cut, ex_spin = _exact_maxcut_bruteforce(W)
        out["exact_integer_maxcut"] = ex_cut
        out["exact_integer_spin_assignment"] = ex_spin
        out["integrality_ratio_opt_over_sdp"] = ex_cut / sdp_dual_upper if sdp_dual_upper > 1e-15 else 1.0
    return out


def solve_maxcut_sdp_and_psd_proj(params: dict[str, Any]) -> dict[str, Any]:
    """Dispatch Max-Cut SDP, Higham (2002) Nearest Correlation, or Higham (1988) Nearest PSD."""
    default_op = "maxcut_sdp"
    if "op" not in params and _pick(params, "A", "matrix") is not None and _pick(params, "W", "weight_matrix", "adjacency", "edges") is None:
        default_op = "nearest_correlation"
    op = _as_str(params.get("op", default_op), "op", default=default_op).lower()

    if op in ("maxcut_sdp", "maxcut", "sdp"):
        return _solve_maxcut_sdp_core(params)

    if op in ("nearest_correlation", "higham_correlation", "corr_proj"):
        raw_A = _pick(params, "A", "matrix", "M")
        if raw_A is None:
            return _fail("Missing required square matrix 'A' for nearest_correlation")
        A = _as_2d_array(raw_A, "A", max_rows=MAX_SDP_N, max_cols=MAX_SDP_N)
        if A.shape[0] != A.shape[1]:
            return _fail(f"Matrix 'A' must be square, got shape {A.shape}")
        max_iter = _as_int(params.get("max_iter", 1000), "max_iter", default=1000, min_val=10, max_val=MAX_SDP_ITERS)
        tol = _as_float(params.get("tol", 1e-11), "tol", default=1e-11, strictly_positive=True, max_val=1e-2)
        return _higham_nearest_correlation_core(A, max_iter=max_iter, tol=tol)

    if op in ("nearest_psd", "higham_psd", "psd_proj"):
        raw_A = _pick(params, "A", "matrix", "M")
        if raw_A is None:
            return _fail("Missing required square matrix 'A' for nearest_psd")
        A = _as_2d_array(raw_A, "A", max_rows=MAX_SDP_N, max_cols=MAX_SDP_N)
        if A.shape[0] != A.shape[1]:
            return _fail(f"Matrix 'A' must be square, got shape {A.shape}")
        return _higham_nearest_psd_core(A)

    return _fail(
        f"Unknown maxcut_sdp_and_psd_proj op '{op}'; expected one of: "
        "maxcut_sdp, nearest_correlation, nearest_psd"
    )


# ===========================================================================
# MODE 4: `socp_robust_portfolio`
# ===========================================================================
def _psd_square_root_factor(M_sym: np.ndarray, eigs: np.ndarray, vecs: np.ndarray) -> np.ndarray:
    """Compute matrix L such that L @ L.T == M_sym (Cholesky if strictly PD, else spectral factor)."""
    eig_scale = max(1.0, abs(float(eigs[-1])))
    if float(eigs[0]) > 1e-10 * eig_scale:
        return np.linalg.cholesky(M_sym)
    return vecs * np.sqrt(np.maximum(eigs, 0.0))[None, :]


def _solve_portfolio_min_var_single(
    mu: np.ndarray,
    Sigma_sym: np.ndarray,
    L_factor: np.ndarray,
    psd_info: dict[str, Any],
    eigs: np.ndarray,
    vecs: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    r_min: float | None,
    r_f: float,
) -> dict[str, Any]:
    """Solve SOCP min ||L^T w||_2 s.t. 1^T w = 1, lb <= w <= ub, (optional mu^T w >= r_min)."""
    n = int(mu.size)
    A_eq = np.ones((1, n), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    G = (-mu.reshape(1, n)) if r_min is not None else None
    h = np.array([-r_min], dtype=np.float64) if r_min is not None else None

    qp_res = _solve_convex_qp_core(
        Sigma_sym,
        np.zeros(n, dtype=np.float64),
        0.0,
        A_eq,
        b_eq,
        G,
        h,
        lb,
        ub,
        psd_info,
        eigs,
        vecs,
        kkt_tol=1e-7,
    )
    if not qp_res.get("ok"):
        return qp_res

    w = np.asarray(qp_res["x"], dtype=np.float64)
    var = max(0.0, float(w @ (Sigma_sym @ w)))
    vol = math.sqrt(var)
    exp_ret = float(mu @ w)
    sharpe = (exp_ret - r_f) / vol if vol > 1e-12 else 0.0

    # Derive exact SOCP dual cone certificate for min ||L^T w||_2:
    # Scale QP multipliers by 1 / vol when vol > 1e-12
    nu_qp = float(qp_res["dual_eq_nu"][0]) if qp_res["dual_eq_nu"] else 0.0
    lam_ret_qp = float(qp_res["dual_ineq_lambda"][0]) if qp_res["dual_ineq_lambda"] else 0.0
    s_l_qp = np.asarray(qp_res["dual_lower"], dtype=np.float64)
    s_u_qp = np.asarray(qp_res["dual_upper"], dtype=np.float64)

    if vol > 1e-12:
        u_dual = (L_factor.T @ w) / vol
        nu_socp = nu_qp / vol
        lam_ret_socp = lam_ret_qp / vol
        s_l_socp = s_l_qp / vol
        s_u_socp = s_u_qp / vol
        socp_stat = float(
            np.max(np.abs(L_factor @ u_dual + nu_socp * np.ones(n) - lam_ret_socp * mu - s_l_socp + s_u_socp))
        )
        socp_dual_obj = (
            (lam_ret_socp * r_min if r_min is not None else 0.0)
            - nu_socp
            + float(np.sum(np.where(np.isfinite(lb), lb * s_l_socp, 0.0)))
            - float(np.sum(np.where(np.isfinite(ub), ub * s_u_socp, 0.0)))
        )
        dual_cone_norm = float(np.linalg.norm(u_dual))
    else:
        u_dual = np.zeros(L_factor.shape[1], dtype=np.float64)
        nu_socp = 0.0
        lam_ret_socp = 0.0
        s_l_socp = np.zeros(n, dtype=np.float64)
        s_u_socp = np.zeros(n, dtype=np.float64)
        socp_stat = 0.0
        socp_dual_obj = 0.0
        dual_cone_norm = 0.0

    socp_gap = abs(vol - socp_dual_obj)
    scale_v = max(1.0, vol, abs(exp_ret))
    socp_verified = bool(
        qp_res["kkt_verified"]
        and dual_cone_norm <= 1.0 + 1e-8
        and socp_stat <= 1e-6 * scale_v
        and socp_gap <= 1e-6 * scale_v
    )

    return {
        "ok": True,
        "w": w.tolist(),
        "expected_return": exp_ret,
        "portfolio_variance": var,
        "portfolio_volatility": vol,
        "sharpe_ratio": sharpe,
        "risk_free_rate": r_f,
        "target_return_r_min": r_min,
        "sum_weights_error": abs(float(np.sum(w)) - 1.0),
        "qp_duality_gap": qp_res["duality_gap"],
        "socp_primal_risk": vol,
        "socp_dual_risk": socp_dual_obj,
        "socp_duality_gap": socp_gap,
        "socp_dual_cone_norm": dual_cone_norm,
        "socp_stationarity_residual": socp_stat,
        "kkt_verified": socp_verified,
        "dual_eq_nu": nu_socp,
        "dual_return_lambda": lam_ret_socp,
    }


def _solve_robust_socp_portfolio(
    mu: np.ndarray,
    Sigma_sym: np.ndarray,
    L_factor: np.ndarray,
    Q_sym: np.ndarray,
    Q_sqrt: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    kappa: float,
    risk_aversion: float,
    r_min: float | None,
    r_f: float,
) -> dict[str, Any]:
    """True Ellipsoidal-Uncertainty Robust SOCP Portfolio with Exact Dual Cone & Strong Duality Certificate."""
    n = int(mu.size)
    # Get feasible interior starting point on simplex/box
    A_eq_1 = np.ones((1, n), dtype=np.float64)
    b_eq_1 = np.array([1.0], dtype=np.float64)
    p1 = _phase1_feasibility_lp(n, None, None, A_eq_1, b_eq_1, lb, ub)
    if not p1["feasible"]:
        return _fail("Portfolio weight bounds are infeasible on the unit simplex", status="infeasible", feasible=False)
    w0 = p1["x0"]
    scipy_bounds = [
        (None if np.isneginf(lb[j]) else float(lb[j]), None if np.isposinf(ub[j]) else float(ub[j]))
        for j in range(n)
    ]

    eps_smooth = 1e-18

    def _q_norm(w: np.ndarray) -> float:
        return math.sqrt(max(0.0, float(w @ (Q_sym @ w))))

    def _q_norm_grad(w: np.ndarray) -> np.ndarray:
        val = math.sqrt(max(0.0, float(w @ (Q_sym @ w))) + eps_smooth)
        return (Q_sym @ w) / val

    if r_min is not None:
        # Form B: min ||L^T w||_2 s.t. mu^T w - kappa ||Q^{1/2} w||_2 >= r_min, 1^T w = 1, lb <= w <= ub
        # First check feasibility by maximizing worst-case return mu^T w - kappa ||Q^{1/2} w||_2
        res_max_wc = minimize(
            lambda w: -(float(mu @ w) - kappa * math.sqrt(max(0.0, float(w @ (Q_sym @ w))) + eps_smooth)),
            w0,
            jac=lambda w: -(mu - kappa * _q_norm_grad(w)),
            method="SLSQP",
            bounds=scipy_bounds,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0, "jac": lambda w: np.ones(n)}],
            options={"ftol": 1e-14, "maxiter": 600},
        )
        w_wc_max = np.asarray(res_max_wc.x, dtype=np.float64)
        max_wc_ret = float(mu @ w_wc_max) - kappa * _q_norm(w_wc_max)
        if max_wc_ret < r_min - 1e-7:
            return _fail(
                f"Target robust return r_min={r_min:.6g} exceeds maximum achievable worst-case return {max_wc_ret:.6g}",
                status="infeasible",
                feasible=False,
                max_achievable_worst_case_return=max_wc_ret,
            )

        # Solve min ||L^T w||_2 via smooth SLSQP (equivalent to min 0.5 w^T Sigma w under SOC constraint)
        cons = [
            {"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0, "jac": lambda w: np.ones(n)},
            {
                "type": "ineq",
                "fun": lambda w: float(mu @ w) - kappa * math.sqrt(max(0.0, float(w @ (Q_sym @ w))) + eps_smooth) - r_min,
                "jac": lambda w: mu - kappa * _q_norm_grad(w),
            },
        ]
        res = minimize(
            lambda w: 0.5 * float(w @ (Sigma_sym @ w)),
            w_wc_max,
            jac=lambda w: Sigma_sym @ w,
            method="SLSQP",
            bounds=scipy_bounds,
            constraints=cons,
            options={"ftol": 1e-14, "maxiter": 1000},
        )
        w_star = np.asarray(res.x, dtype=np.float64)
        vol = math.sqrt(max(0.0, float(w_star @ (Sigma_sym @ w_star))))
        q_rad = _q_norm(w_star)
        exp_ret = float(mu @ w_star)
        wc_ret = exp_ret - kappa * q_rad

        # Exact Dual Cone & KKT Verification for min ||L^T w||_2
        u_dual = (L_factor.T @ w_star) / vol if vol > 1e-12 else np.zeros(L_factor.shape[1], dtype=np.float64)
        z_dual = (Q_sqrt.T @ w_star) / q_rad if q_rad > 1e-12 else np.zeros(Q_sqrt.shape[1], dtype=np.float64)
        grad_risk = L_factor @ u_dual
        grad_wc_ineq = -(mu - kappa * (Q_sqrt @ z_dual))  # gradient of -(mu^T w - kappa ||Q^{1/2}w|| - r_min) <= 0

        # Assemble active constraints at w_star for Dual KKT LP
        c_rows = [grad_wc_ineq]
        act_list = [wc_ret - r_min <= 1e-5 * max(1.0, abs(r_min))]
        meta_b: list[tuple[str, int]] = [("ret", 0)]
        for j in range(n):
            if np.isfinite(lb[j]):
                row = np.zeros(n, dtype=np.float64)
                row[j] = -1.0
                c_rows.append(row)
                act_list.append(w_star[j] - lb[j] <= 1e-5)
                meta_b.append(("lower", j))
            if np.isfinite(ub[j]):
                row = np.zeros(n, dtype=np.float64)
                row[j] = 1.0
                c_rows.append(row)
                act_list.append(ub[j] - w_star[j] <= 1e-5)
                meta_b.append(("upper", j))
        C_mat = np.asarray(c_rows, dtype=np.float64)
        act_mask = np.asarray(act_list, dtype=bool)
        nu_arr, lam_arr, stat_err = _recover_qp_dual_multipliers_lp(grad_risk, A_eq_1, C_mat, act_mask)
        nu_val = float(nu_arr[0])
        lam_ret = float(lam_arr[0])
        s_l = np.zeros(n, dtype=np.float64)
        s_u = np.zeros(n, dtype=np.float64)
        for idx_m, (kind, j) in enumerate(meta_b[1:], start=1):
            if kind == "lower":
                s_l[j] = float(lam_arr[idx_m])
            else:
                s_u[j] = float(lam_arr[idx_m])

        dual_obj = (
            lam_ret * r_min
            - nu_val
            + float(np.sum(np.where(np.isfinite(lb), lb * s_l, 0.0)))
            - float(np.sum(np.where(np.isfinite(ub), ub * s_u, 0.0)))
        )
        primal_viol = max(
            abs(float(np.sum(w_star)) - 1.0),
            max(0.0, r_min - wc_ret),
            float(np.max(np.where(np.isfinite(lb), np.maximum(0.0, lb - w_star), 0.0))),
            float(np.max(np.where(np.isfinite(ub), np.maximum(0.0, w_star - ub), 0.0))),
        )
        comp_slack = max(
            abs(lam_ret * (wc_ret - r_min)),
            float(np.max(np.where(np.isfinite(lb), np.abs(s_l * (w_star - lb)), 0.0))),
            float(np.max(np.where(np.isfinite(ub), np.abs(s_u * (ub - w_star)), 0.0))),
        )
        duality_gap = abs(vol - dual_obj)
        scale_v = max(1.0, vol, abs(r_min))
        verified = bool(
            primal_viol <= 1e-6
            and float(np.linalg.norm(u_dual)) <= 1.0 + 1e-8
            and float(np.linalg.norm(z_dual)) <= 1.0 + 1e-8
            and stat_err <= 1e-5 * scale_v
            and comp_slack <= 1e-5 * scale_v
            and duality_gap <= 1e-5 * scale_v
        )
        return {
            "ok": True,
            "mode": "socp_robust_portfolio",
            "op": "robust_socp",
            "formulation": "min_risk_worst_case_return",
            "status": "optimal" if verified else "suboptimal_tolerance",
            "w": w_star.tolist(),
            "expected_return": exp_ret,
            "worst_case_return": wc_ret,
            "uncertainty_penalty": kappa * q_rad,
            "kappa": kappa,
            "target_return_r_min": r_min,
            "portfolio_variance": vol ** 2,
            "portfolio_volatility": vol,
            "sharpe_ratio": (exp_ret - r_f) / vol if vol > 1e-12 else 0.0,
            "worst_case_sharpe_ratio": (wc_ret - r_f) / vol if vol > 1e-12 else 0.0,
            "primal_objective": vol,
            "dual_objective": dual_obj,
            "duality_gap": duality_gap,
            "dual_cone_u_norm": float(np.linalg.norm(u_dual)),
            "dual_cone_z_norm": float(np.linalg.norm(z_dual)),
            "primal_feasibility_residual": primal_viol,
            "kkt_stationarity_residual": stat_err,
            "complementary_slackness_residual": comp_slack,
            "kkt_verified": verified,
        }

    # Form A: max mu^T w - kappa ||Q^{1/2} w||_2 - risk_aversion * w^T Sigma w
    # Equivalent minimization: min risk_aversion * w^T Sigma w - mu^T w + kappa ||Q^{1/2} w||_2
    def _obj_util(w: np.ndarray) -> float:
        return (
            risk_aversion * float(w @ (Sigma_sym @ w))
            - float(mu @ w)
            + kappa * math.sqrt(max(0.0, float(w @ (Q_sym @ w))) + eps_smooth)
        )

    def _jac_util(w: np.ndarray) -> np.ndarray:
        return 2.0 * risk_aversion * (Sigma_sym @ w) - mu + kappa * _q_norm_grad(w)

    res = minimize(
        _obj_util,
        w0,
        jac=_jac_util,
        method="SLSQP",
        bounds=scipy_bounds,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0, "jac": lambda w: np.ones(n)}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    w_star = np.asarray(res.x, dtype=np.float64)
    var = max(0.0, float(w_star @ (Sigma_sym @ w_star)))
    vol = math.sqrt(var)
    q_rad = _q_norm(w_star)
    exp_ret = float(mu @ w_star)
    wc_ret = exp_ret - kappa * q_rad
    primal_min_obj = risk_aversion * var - exp_ret + kappa * q_rad
    robust_utility = -primal_min_obj

    z_dual = (Q_sqrt.T @ w_star) / q_rad if q_rad > 1e-12 else np.zeros(Q_sqrt.shape[1], dtype=np.float64)
    grad_at_star = 2.0 * risk_aversion * (Sigma_sym @ w_star) - mu + kappa * (Q_sqrt @ z_dual)

    c_rows = []
    act_list = []
    meta_b = []
    for j in range(n):
        if np.isfinite(lb[j]):
            row = np.zeros(n, dtype=np.float64)
            row[j] = -1.0
            c_rows.append(row)
            act_list.append(w_star[j] - lb[j] <= 1e-5)
            meta_b.append(("lower", j))
        if np.isfinite(ub[j]):
            row = np.zeros(n, dtype=np.float64)
            row[j] = 1.0
            c_rows.append(row)
            act_list.append(ub[j] - w_star[j] <= 1e-5)
            meta_b.append(("upper", j))
    C_mat = np.asarray(c_rows, dtype=np.float64) if c_rows else None
    act_mask = np.asarray(act_list, dtype=bool)
    nu_arr, lam_arr, stat_err = _recover_qp_dual_multipliers_lp(grad_at_star, A_eq_1, C_mat, act_mask)
    nu_val = float(nu_arr[0])
    s_l = np.zeros(n, dtype=np.float64)
    s_u = np.zeros(n, dtype=np.float64)
    for idx_m, (kind, j) in enumerate(meta_b):
        if kind == "lower":
            s_l[j] = float(lam_arr[idx_m])
        else:
            s_u[j] = float(lam_arr[idx_m])

    # Exact SOCP dual for min lam w^T Sigma w - mu^T w + kappa ||Q^{1/2}w||_2:
    # d*_min = -lam w*^T Sigma w* - nu + lb^T s_l - ub^T s_u
    dual_min_obj = (
        -risk_aversion * var
        - nu_val
        + float(np.sum(np.where(np.isfinite(lb), lb * s_l, 0.0)))
        - float(np.sum(np.where(np.isfinite(ub), ub * s_u, 0.0)))
    )
    duality_gap = abs(primal_min_obj - dual_min_obj)
    primal_viol = max(
        abs(float(np.sum(w_star)) - 1.0),
        float(np.max(np.where(np.isfinite(lb), np.maximum(0.0, lb - w_star), 0.0))),
        float(np.max(np.where(np.isfinite(ub), np.maximum(0.0, w_star - ub), 0.0))),
    )
    comp_slack = max(
        float(np.max(np.where(np.isfinite(lb), np.abs(s_l * (w_star - lb)), 0.0))),
        float(np.max(np.where(np.isfinite(ub), np.abs(s_u * (ub - w_star)), 0.0))),
    )
    scale_u = max(1.0, abs(robust_utility), float(np.linalg.norm(mu, np.inf)))
    verified = bool(
        primal_viol <= 1e-6
        and float(np.linalg.norm(z_dual)) <= 1.0 + 1e-8
        and stat_err <= 1e-5 * scale_u
        and comp_slack <= 1e-5 * scale_u
        and duality_gap <= 1e-5 * scale_u
    )

    return {
        "ok": True,
        "mode": "socp_robust_portfolio",
        "op": "robust_socp",
        "formulation": "robust_mean_variance_utility",
        "status": "optimal" if verified else "suboptimal_tolerance",
        "w": w_star.tolist(),
        "expected_return": exp_ret,
        "worst_case_return": wc_ret,
        "uncertainty_penalty": kappa * q_rad,
        "kappa": kappa,
        "risk_aversion": risk_aversion,
        "robust_utility": robust_utility,
        "dual_utility_upper_bound": -dual_min_obj,
        "duality_gap": duality_gap,
        "portfolio_variance": var,
        "portfolio_volatility": vol,
        "sharpe_ratio": (exp_ret - r_f) / vol if vol > 1e-12 else 0.0,
        "worst_case_sharpe_ratio": (wc_ret - r_f) / vol if vol > 1e-12 else 0.0,
        "dual_cone_z_norm": float(np.linalg.norm(z_dual)),
        "primal_feasibility_residual": primal_viol,
        "kkt_stationarity_residual": stat_err,
        "complementary_slackness_residual": comp_slack,
        "kkt_verified": verified,
    }


def _solve_max_sharpe_charnes_cooper(
    mu: np.ndarray,
    Sigma_sym: np.ndarray,
    psd_info: dict[str, Any],
    eigs: np.ndarray,
    vecs: np.ndarray,
    r_f: float,
    allow_short: bool = False,
) -> dict[str, Any]:
    """Exact globally optimal Max-Sharpe tangency portfolio via Charnes-Cooper convex QP homogenization."""
    n = int(mu.size)
    excess = mu - r_f
    if not allow_short and float(np.max(excess)) <= 1e-12:
        return _fail(
            f"No asset has expected return strictly above risk_free_rate={r_f} (max mu={float(np.max(mu)):.6g})",
            status="infeasible",
            feasible=False,
        )
    if allow_short and float(np.max(np.abs(excess))) <= 1e-12:
        return _fail("All asset returns equal risk_free_rate; Sharpe ratio is identically zero", status="degenerate")

    # Homogenized QP: min 0.5 y^T Sigma y s.t. (mu - r_f 1)^T y = 1, (y >= 0 if long-only)
    A_eq = excess.reshape(1, n)
    b_eq = np.array([1.0], dtype=np.float64)
    lb_y = np.full(n, -np.inf if allow_short else 0.0, dtype=np.float64)
    ub_y = np.full(n, np.inf, dtype=np.float64)

    qp_res = _solve_convex_qp_core(
        Sigma_sym,
        np.zeros(n, dtype=np.float64),
        0.0,
        A_eq,
        b_eq,
        None,
        None,
        lb_y,
        ub_y,
        psd_info,
        eigs,
        vecs,
        kkt_tol=1e-7,
    )
    if not qp_res.get("ok"):
        return qp_res

    y_star = np.asarray(qp_res["x"], dtype=np.float64)
    y_sum = float(np.sum(y_star))
    if abs(y_sum) <= 1e-12:
        return _fail("Homogenized tangency solution has zero weight sum (unbounded long-short Sharpe)")

    w_star = y_star / y_sum
    var = max(0.0, float(w_star @ (Sigma_sym @ w_star)))
    vol = math.sqrt(var)
    exp_ret = float(mu @ w_star)
    sharpe = (exp_ret - r_f) / vol if vol > 1e-12 else 0.0

    # Independent first-order optimality verification on Sharpe ratio S(w) = (mu^T w - r_f) / sqrt(w^T Sigma w):
    # On simplex: grad S(w) = (excess * var - (excess^T w) * Sigma w) / vol^3.
    # For long-only, optimality requires: max_j (grad S)_j <= (grad S)^T w (zero feasible ascent direction!)
    if vol > 1e-12:
        grad_s = (excess * var - (exp_ret - r_f) * (Sigma_sym @ w_star)) / (vol ** 3)
        if allow_short:
            # All components of grad_s must be equal (orthogonal to 1^T dw = 0)
            sharpe_opt_residual = float(np.max(np.abs(grad_s - float(np.mean(grad_s)))))
        else:
            # Max directional derivative over simplex vertices e_j - w_star must be <= 0
            sharpe_opt_residual = float(max(0.0, float(np.max(grad_s) - float(grad_s @ w_star))))
    else:
        sharpe_opt_residual = 0.0

    verified = bool(qp_res["kkt_verified"] and sharpe_opt_residual <= 1e-6 * max(1.0, abs(sharpe)))

    return {
        "ok": True,
        "mode": "socp_robust_portfolio",
        "op": "max_sharpe",
        "status": "optimal" if verified else "suboptimal_tolerance",
        "w": w_star.tolist(),
        "expected_return": exp_ret,
        "portfolio_variance": var,
        "portfolio_volatility": vol,
        "sharpe_ratio": sharpe,
        "risk_free_rate": r_f,
        "sum_weights_error": abs(float(np.sum(w_star)) - 1.0),
        "homogenized_qp_duality_gap": qp_res["duality_gap"],
        "sharpe_first_order_optimality_residual": sharpe_opt_residual,
        "kkt_verified": verified,
    }


def solve_socp_robust_portfolio(params: dict[str, Any]) -> dict[str, Any]:
    """SOCP & Markowitz Portfolio Optimization with Exact Efficient Frontier & Sharpe Certificate."""
    raw_mu = _pick(params, "mu", "expected_returns", "returns")
    raw_sigma = _pick(params, "Sigma", "sigma", "cov", "covariance")
    if raw_mu is None:
        return _fail("Missing required expected return vector 'mu'")
    if raw_sigma is None:
        return _fail("Missing required covariance matrix 'Sigma'")

    mu = _as_1d_array(raw_mu, "mu", max_len=MAX_PORTFOLIO_ASSETS, min_len=1)
    n = int(mu.size)
    Sigma = _as_2d_array(raw_sigma, "Sigma", max_rows=MAX_PORTFOLIO_ASSETS, max_cols=MAX_PORTFOLIO_ASSETS, expected_rows=n, expected_cols=n)

    ok_psd, psd_info, Sigma_sym, eigs, vecs = _check_symmetric_psd(Sigma, "Sigma")
    if not ok_psd:
        return _fail(
            psd_info["error"],
            mode="socp_robust_portfolio",
            status=psd_info["status"],
            min_eigenvalue=psd_info.get("min_eigenvalue"),
            asymmetry_linf=psd_info.get("asymmetry_linf"),
        )

    L_factor = _psd_square_root_factor(Sigma_sym, eigs, vecs)
    allow_short = _as_bool(params.get("allow_short", False), "allow_short", default=False)
    r_f = _as_float(_pick(params, "risk_free_rate", "r_f", default=0.0), "risk_free_rate", default=0.0)
    default_lb = -np.inf if allow_short else 0.0
    default_ub = np.inf if allow_short else 1.0
    lb, ub = _parse_bounds(params, n, default_lb=default_lb, default_ub=default_ub)

    # Infer sensible default op if omitted
    if "op" in params and params["op"] is not None:
        op = _as_str(params["op"], "op").lower()
    elif params.get("kappa") is not None:
        op = "robust_socp"
    elif _pick(params, "risk_aversion", "lam", "lambda") is not None:
        op = "mean_variance"
    else:
        op = "min_variance"

    if op in ("min_variance", "socp_min_risk", "min_risk"):
        r_min_raw = _pick(params, "r_min", "target_return")
        r_min = _as_float(r_min_raw, "r_min") if r_min_raw is not None else None
        res = _solve_portfolio_min_var_single(mu, Sigma_sym, L_factor, psd_info, eigs, vecs, lb, ub, r_min, r_f)
        if not res.get("ok"):
            res["mode"] = "socp_robust_portfolio"
            return res
        res["mode"] = "socp_robust_portfolio"
        res["op"] = "min_variance"
        res["status"] = "optimal" if res["kkt_verified"] else "suboptimal_tolerance"
        res["psd_certificate"] = psd_info
        if _as_bool(params.get("include_frontier", False), "include_frontier", default=False):
            n_pts = _as_int(params.get("n_frontier_points", 9), "n_frontier_points", default=9, min_val=3, max_val=MAX_FRONTIER_POINTS)
            fr = _compute_efficient_frontier(mu, Sigma_sym, L_factor, psd_info, eigs, vecs, lb, ub, r_f, n_pts, allow_short)
            res["efficient_frontier"] = fr.get("frontier", [])
            res["tangency_portfolio"] = fr.get("tangency_portfolio")
        return res

    if op in ("mean_variance", "markowitz"):
        risk_aversion = _as_float(
            _pick(params, "risk_aversion", "lam", "lambda", default=1.0),
            "risk_aversion",
            default=1.0,
            strictly_positive=True,
        )
        r_min_raw = _pick(params, "r_min", "target_return")
        r_min = _as_float(r_min_raw, "r_min") if r_min_raw is not None else None
        # max mu^T w - lam w^T Sigma w  <=>  min 0.5 w^T (2 lam Sigma) w - mu^T w
        P_mv = 2.0 * risk_aversion * Sigma_sym
        eigs_mv = 2.0 * risk_aversion * eigs
        psd_mv = dict(psd_info)
        psd_mv["min_eigenvalue"] = float(eigs_mv[0])
        psd_mv["max_eigenvalue"] = float(eigs_mv[-1])

        A_eq = np.ones((1, n), dtype=np.float64)
        b_eq = np.array([1.0], dtype=np.float64)
        G = (-mu.reshape(1, n)) if r_min is not None else None
        h = np.array([-r_min], dtype=np.float64) if r_min is not None else None

        qp_res = _solve_convex_qp_core(
            P_mv, -mu, 0.0, A_eq, b_eq, G, h, lb, ub, psd_mv, eigs_mv, vecs, kkt_tol=1e-7
        )
        if not qp_res.get("ok"):
            qp_res["mode"] = "socp_robust_portfolio"
            return qp_res
        w = np.asarray(qp_res["x"], dtype=np.float64)
        var = max(0.0, float(w @ (Sigma_sym @ w)))
        vol = math.sqrt(var)
        exp_ret = float(mu @ w)
        utility = exp_ret - risk_aversion * var
        return {
            "ok": True,
            "mode": "socp_robust_portfolio",
            "op": "mean_variance",
            "status": "optimal" if qp_res["kkt_verified"] else "suboptimal_tolerance",
            "w": w.tolist(),
            "risk_aversion": risk_aversion,
            "expected_return": exp_ret,
            "portfolio_variance": var,
            "portfolio_volatility": vol,
            "markowitz_utility": utility,
            "dual_utility_upper_bound": -qp_res["dual_objective"],
            "duality_gap": qp_res["duality_gap"],
            "sharpe_ratio": (exp_ret - r_f) / vol if vol > 1e-12 else 0.0,
            "risk_free_rate": r_f,
            "sum_weights_error": abs(float(np.sum(w)) - 1.0),
            "primal_feasibility_residual": qp_res["primal_feasibility_residual"],
            "kkt_stationarity_residual": qp_res["kkt_stationarity_residual"],
            "complementary_slackness_residual": qp_res["complementary_slackness_residual"],
            "kkt_verified": qp_res["kkt_verified"],
            "psd_certificate": psd_info,
        }

    if op in ("robust_socp", "robust"):
        kappa = _as_float(params.get("kappa", 0.5), "kappa", default=0.5, non_negative=True)
        risk_aversion = _as_float(
            _pick(params, "risk_aversion", "lam", "lambda", default=1.0),
            "risk_aversion",
            default=1.0,
            non_negative=True,
        )
        r_min_raw = _pick(params, "r_min", "target_return")
        r_min = _as_float(r_min_raw, "r_min") if r_min_raw is not None else None
        raw_Q = _pick(params, "Q", "uncertainty_cov")
        if raw_Q is not None:
            Q_mat = _as_2d_array(raw_Q, "Q", max_rows=MAX_PORTFOLIO_ASSETS, max_cols=MAX_PORTFOLIO_ASSETS, expected_rows=n, expected_cols=n)
            ok_q, q_info, Q_sym, eigs_q, vecs_q = _check_symmetric_psd(Q_mat, "Q")
            if not ok_q:
                return _fail(q_info["error"], mode="socp_robust_portfolio", status=q_info["status"])
            Q_sqrt = _psd_square_root_factor(Q_sym, eigs_q, vecs_q)
        else:
            # Default ellipsoidal estimation covariance: diag(diag(Sigma))
            diag_s = np.maximum(np.diag(Sigma_sym), 0.0)
            Q_sym = np.diag(diag_s)
            Q_sqrt = np.diag(np.sqrt(diag_s))

        if r_min is None and risk_aversion <= 0.0 and kappa <= 0.0:
            return _fail("Provide strictly positive 'risk_aversion', 'kappa', or 'r_min' for robust_socp")

        out = _solve_robust_socp_portfolio(
            mu, Sigma_sym, L_factor, Q_sym, Q_sqrt, lb, ub, kappa, risk_aversion, r_min, r_f
        )
        if out.get("ok"):
            out["psd_certificate"] = psd_info
        return out

    if op in ("max_sharpe", "tangency"):
        out = _solve_max_sharpe_charnes_cooper(mu, Sigma_sym, psd_info, eigs, vecs, r_f, allow_short=allow_short)
        if out.get("ok"):
            out["psd_certificate"] = psd_info
        return out

    if op in ("efficient_frontier", "frontier"):
        n_pts = _as_int(
            _pick(params, "n_points", "n_frontier_points", default=11),
            "n_points",
            default=11,
            min_val=3,
            max_val=MAX_FRONTIER_POINTS,
        )
        return _compute_efficient_frontier(mu, Sigma_sym, L_factor, psd_info, eigs, vecs, lb, ub, r_f, n_pts, allow_short)

    return _fail(
        f"Unknown socp_robust_portfolio op '{op}'; expected one of: "
        "min_variance, mean_variance, robust_socp, max_sharpe, efficient_frontier"
    )


def _compute_efficient_frontier(
    mu: np.ndarray,
    Sigma_sym: np.ndarray,
    L_factor: np.ndarray,
    psd_info: dict[str, Any],
    eigs: np.ndarray,
    vecs: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    r_f: float,
    n_pts: int,
    allow_short: bool,
) -> dict[str, Any]:
    """Compute exact Markowitz efficient frontier from GMV to max feasible return + tangency Sharpe certificate."""
    n = int(mu.size)
    # 1. Global Minimum Variance (GMV) portfolio
    gmv = _solve_portfolio_min_var_single(mu, Sigma_sym, L_factor, psd_info, eigs, vecs, lb, ub, None, r_f)
    if not gmv.get("ok"):
        gmv["mode"] = "socp_robust_portfolio"
        return gmv

    # 2. Maximum feasible expected return via exact HiGHS LP
    bounds_lp = [
        (None if np.isneginf(lb[j]) else float(lb[j]), None if np.isposinf(ub[j]) else float(ub[j]))
        for j in range(n)
    ]
    res_max = linprog(
        -mu,
        A_eq=np.ones((1, n), dtype=np.float64),
        b_eq=np.array([1.0], dtype=np.float64),
        bounds=bounds_lp,
        method="highs",
    )
    if res_max.status == 0 and res_max.x is not None:
        r_max = float(mu @ np.asarray(res_max.x, dtype=np.float64))
    else:
        r_max = float(np.max(mu))

    r_gmv = float(gmv["expected_return"])
    if r_max <= r_gmv + 1e-10:
        targets = [r_gmv]
    else:
        targets = np.linspace(r_gmv, r_max, n_pts).tolist()

    frontier: list[dict[str, Any]] = []
    all_kkt_ok = True
    for idx_t, r_tgt in enumerate(targets):
        if idx_t == 0:
            pt = gmv
        else:
            pt = _solve_portfolio_min_var_single(mu, Sigma_sym, L_factor, psd_info, eigs, vecs, lb, ub, float(r_tgt), r_f)
        if not pt.get("ok"):
            all_kkt_ok = False
            continue
        all_kkt_ok = all_kkt_ok and bool(pt["kkt_verified"])
        frontier.append({
            "target_return": float(r_tgt),
            "expected_return": pt["expected_return"],
            "portfolio_volatility": pt["portfolio_volatility"],
            "portfolio_variance": pt["portfolio_variance"],
            "sharpe_ratio": pt["sharpe_ratio"],
            "socp_duality_gap": pt["socp_duality_gap"],
            "kkt_verified": pt["kkt_verified"],
            "w": pt["w"],
        })

    vols = [pt["portfolio_volatility"] for pt in frontier]
    vars_ = [pt["portfolio_variance"] for pt in frontier]
    rets = [pt["expected_return"] for pt in frontier]
    monotone_risk = all(vols[i + 1] >= vols[i] - 1e-6 for i in range(len(vols) - 1))
    # Verify convexity of variance(return) on uniform return grid
    convex_variance = True
    for i in range(1, len(vars_) - 1):
        dr1 = rets[i] - rets[i - 1]
        dr2 = rets[i + 1] - rets[i]
        if dr1 > 1e-9 and dr2 > 1e-9:
            slope1 = (vars_[i] - vars_[i - 1]) / dr1
            slope2 = (vars_[i + 1] - vars_[i]) / dr2
            if slope2 < slope1 - 1e-5 * max(1.0, abs(slope1)):
                convex_variance = False

    # Compute exact Charnes-Cooper tangency portfolio when default simplex bounds apply
    tangency: dict[str, Any] | None = None
    tangency_dominates_frontier = None
    is_standard_box = (
        (allow_short and bool(np.all(np.isneginf(lb))) and bool(np.all(np.isposinf(ub))))
        or ((not allow_short) and bool(np.allclose(lb, 0.0)) and bool(np.all(ub >= 1.0 - 1e-12)))
    )
    if is_standard_box and (allow_short or float(np.max(mu)) > r_f + 1e-10):
        t_res = _solve_max_sharpe_charnes_cooper(mu, Sigma_sym, psd_info, eigs, vecs, r_f, allow_short=allow_short)
        if t_res.get("ok"):
            tangency = {
                "w": t_res["w"],
                "expected_return": t_res["expected_return"],
                "portfolio_volatility": t_res["portfolio_volatility"],
                "sharpe_ratio": t_res["sharpe_ratio"],
                "kkt_verified": t_res["kkt_verified"],
            }
            max_f_sharpe = max((pt["sharpe_ratio"] for pt in frontier), default=float("-inf"))
            tangency_dominates_frontier = bool(t_res["sharpe_ratio"] >= max_f_sharpe - 1e-6)

    verified = bool(all_kkt_ok and monotone_risk and convex_variance and (tangency_dominates_frontier is not False))
    return {
        "ok": True,
        "mode": "socp_robust_portfolio",
        "op": "efficient_frontier",
        "status": "optimal" if verified else "suboptimal_tolerance",
        "n_assets": n,
        "n_frontier_points": len(frontier),
        "risk_free_rate": r_f,
        "gmv_return": r_gmv,
        "gmv_volatility": gmv["portfolio_volatility"],
        "max_feasible_return": r_max,
        "frontier": frontier,
        "tangency_portfolio": tangency,
        "monotone_risk_verified": monotone_risk,
        "convex_variance_verified": convex_variance,
        "tangency_dominates_frontier": tangency_dominates_frontier,
        "all_points_kkt_verified": all_kkt_ok,
        "kkt_verified": verified,
        "psd_certificate": psd_info,
    }


# ===========================================================================
# MODE 5: `lasso_admm_sparse`
# ===========================================================================
def _soft_threshold(v: np.ndarray, kappa: float) -> np.ndarray:
    return np.sign(v) * np.maximum(np.abs(v) - kappa, 0.0)


def _lasso_kkt_audit(
    A: np.ndarray,
    b: np.ndarray,
    x: np.ndarray,
    lam1: float,
    lam2: float,
    tol: float,
) -> dict[str, Any]:
    """Independent exact subgradient KKT & strong duality audit for:
       min 0.5 ||A x - b||_2^2 + lam1 ||x||_1 + 0.5 lam2 ||x||_2^2.
    """
    m, p = A.shape
    resid = A @ x - b
    g = A.T @ resid + lam2 * x

    active_mask = np.abs(x) > 0.0
    inactive_mask = ~active_mask

    kkt_vec = np.zeros(p, dtype=np.float64)
    if np.any(active_mask):
        kkt_vec[active_mask] = np.abs(g[active_mask] + lam1 * np.sign(x[active_mask]))
        max_active_err = float(np.max(kkt_vec[active_mask]))
        active_grad_abs = np.abs(g[active_mask])
        min_active_grad_abs = float(np.min(active_grad_abs))
        max_active_grad_abs = float(np.max(active_grad_abs))
    else:
        max_active_err = 0.0
        min_active_grad_abs = 0.0
        max_active_grad_abs = 0.0

    if np.any(inactive_mask):
        kkt_vec[inactive_mask] = np.maximum(0.0, np.abs(g[inactive_mask]) - lam1)
        max_inactive_grad = float(np.max(np.abs(g[inactive_mask])))
    else:
        max_inactive_grad = 0.0

    kkt_max_res = float(np.max(kkt_vec)) if p > 0 else 0.0
    max_abs_grad_all = float(np.max(np.abs(g))) if p > 0 else 0.0

    # Primal objective
    data_fit = 0.5 * float(resid @ resid)
    l1_norm = float(np.sum(np.abs(x)))
    l2_sq = float(x @ x)
    primal_obj = data_fit + lam1 * l1_norm + 0.5 * lam2 * l2_sq

    # Exact dual-feasible scaled residual certificate:
    # Augmented residual r_tilde = [b - A x; -sqrt(lam2) x], A_tilde^T r_tilde = -g
    if lam1 > 0.0:
        gamma = min(1.0, lam1 / max(max_abs_grad_all, 1e-30))
    else:
        # Pure Ridge or OLS: exact dual when g == 0 (gamma = 1.0)
        gamma = 1.0

    r_b = b - A @ x
    dual_obj = gamma * float(b @ r_b) - 0.5 * (gamma ** 2) * (float(r_b @ r_b) + lam2 * l2_sq)
    if lam1 == 0.0 and lam2 == 0.0:
        # Pure OLS: dual lower bound is 0.5||b||^2 - 0.5||b - P_range(A) b||^2? Actually if g=0, r_b perp A => b^T r_b = ||r_b||^2 => dual_obj = 0.5||r_b||^2 = primal_obj!
        pass

    duality_gap = abs(primal_obj - dual_obj)
    scale = max(1.0, abs(primal_obj), float(np.linalg.norm(A.T @ b, np.inf)))
    kkt_verified = bool(
        kkt_max_res <= tol * max(1.0, lam1, float(np.linalg.norm(A.T @ b, np.inf)))
        and duality_gap <= tol * scale
    )

    nnz = int(np.sum(active_mask))
    return {
        "primal_objective": primal_obj,
        "dual_objective": dual_obj,
        "duality_gap": duality_gap,
        "relative_duality_gap": duality_gap / max(1.0, abs(primal_obj)),
        "data_fit_half_l2_sq": data_fit,
        "data_fit_residual_l2": math.sqrt(2.0 * data_fit),
        "mse": (2.0 * data_fit) / max(1, m),
        "l1_norm": l1_norm,
        "l2_norm": math.sqrt(l2_sq),
        "nnz": nnz,
        "sparsity_count": int(p - nnz),
        "sparsity_fraction": float(p - nnz) / float(p),
        "active_support_indices": [int(i) for i in np.flatnonzero(active_mask).tolist()],
        "subgradient_g": g.tolist(),
        "max_abs_grad_all": max_abs_grad_all,
        "max_abs_grad_inactive": max_inactive_grad,
        "max_active_subgrad_error": max_active_err,
        "active_grad_abs_range": [min_active_grad_abs, max_active_grad_abs],
        "kkt_subgradient_residual": kkt_max_res,
        "dual_scaling_gamma": gamma,
        "kkt_verified": kkt_verified,
    }


def _lasso_active_set_polish(
    A: np.ndarray,
    b: np.ndarray,
    x: np.ndarray,
    lam1: float,
    lam2: float,
) -> np.ndarray:
    """Exact linear-system polish on active support S = {j : x_j != 0} if signs and inactive KKT hold."""
    active = np.flatnonzero(np.abs(x) > 0.0)
    if active.size == 0:
        return x
    A_s = A[:, active]
    signs = np.sign(x[active])
    G_s = A_s.T @ A_s + lam2 * np.eye(active.size, dtype=np.float64)
    rhs = A_s.T @ b - lam1 * signs
    try:
        cf = cho_factor(G_s, lower=True, check_finite=False)
        x_s = cho_solve(cf, rhs, check_finite=False)
    except np.linalg.LinAlgError:
        return x
    if not np.all(np.isfinite(x_s)):
        return x
    # Accept ONLY if strict sign consistency holds on active support and KKT improves!
    if np.all(x_s * signs > 0.0):
        x_pol = np.zeros_like(x)
        x_pol[active] = x_s
        g_pol = A.T @ (A @ x_pol - b) + lam2 * x_pol
        inactive = np.ones(x.size, dtype=bool)
        inactive[active] = False
        if not np.any(inactive) or float(np.max(np.abs(g_pol[inactive]))) <= lam1 + 1e-10 * max(1.0, lam1):
            return x_pol
    return x


def _solve_lasso_cd(
    A: np.ndarray,
    b: np.ndarray,
    lam1: float,
    lam2: float,
    x_init: np.ndarray | None,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, int]:
    """Exact Cyclic Coordinate Descent for Elastic-Net / LASSO."""
    m, p = A.shape
    x = np.zeros(p, dtype=np.float64) if x_init is None else x_init.copy()
    col_sq = np.sum(A * A, axis=0)
    denom = col_sq + lam2
    r = b - A @ x
    scale_g = max(1.0, lam1, float(np.linalg.norm(A.T @ b, np.inf)))

    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        max_dx = 0.0
        for j in range(p):
            dj = denom[j]
            if dj <= 1e-15:
                x[j] = 0.0
                continue
            x_old = x[j]
            aj = A[:, j]
            rho_j = float(aj @ r) + col_sq[j] * x_old
            if rho_j > lam1:
                x_new = (rho_j - lam1) / dj
            elif rho_j < -lam1:
                x_new = (rho_j + lam1) / dj
            else:
                x_new = 0.0
            if x_new != x_old:
                r -= (x_new - x_old) * aj
                x[j] = x_new
                dx = abs(x_new - x_old)
                if dx > max_dx:
                    max_dx = dx

        if max_dx <= tol * 1e-2 or it % 20 == 0:
            g = -(A.T @ r) + lam2 * x
            act = np.abs(x) > 0.0
            err_act = float(np.max(np.abs(g[act] + lam1 * np.sign(x[act])))) if np.any(act) else 0.0
            err_in = float(np.max(np.maximum(0.0, np.abs(g[~act]) - lam1))) if np.any(~act) else 0.0
            if max(err_act, err_in) <= tol * scale_g * 0.1:
                break

    x = _lasso_active_set_polish(A, b, x, lam1, lam2)
    return x, iters


def _solve_lasso_admm(
    A: np.ndarray,
    b: np.ndarray,
    lam1: float,
    lam2: float,
    max_iter: int,
    tol: float,
    rho_init: float | None = None,
) -> tuple[np.ndarray, int, int]:
    """Exact ADMM solver (Cholesky / Woodbury factorization + adaptive rho) + exact active-set/CD polish."""
    m, p = A.shape
    Atb = A.T @ b
    scale_g = max(1.0, lam1, float(np.linalg.norm(Atb, np.inf)))

    # Instant exact zero check: if ||A^T b||_inf <= lam1, x* = 0 is EXACT!
    if float(np.linalg.norm(Atb, np.inf)) <= lam1 + 1e-14 * scale_g:
        return np.zeros(p, dtype=np.float64), 0, 0

    # Pure Ridge / OLS closed-form when lam1 == 0
    if lam1 == 0.0:
        if lam2 > 0.0:
            M = A.T @ A + lam2 * np.eye(p, dtype=np.float64)
            cf = cho_factor(M, lower=True, check_finite=False)
            return cho_solve(cf, Atb, check_finite=False), 1, 0
        x_ols, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        return x_ols, 1, 0

    col_norm_max = max(1.0, float(np.max(np.sum(A * A, axis=0))))
    rho = rho_init if rho_init is not None else max(1.0, min(1e3, 0.1 * col_norm_max))

    AtA = (A.T @ A) if p <= m else None
    AAt = (A @ A.T) if p > m else None

    def _factor(rho_val: float) -> tuple[Any, bool]:
        shift = lam2 + rho_val
        if p <= m and AtA is not None:
            M = AtA + shift * np.eye(p, dtype=np.float64)
            return cho_factor(M, lower=True, check_finite=False), False
        assert AAt is not None
        # Woodbury identity: (shift*I + A^T A)^{-1} v = (1/shift)*(v - A^T (shift*I + A A^T)^{-1} A v)
        W_mat = shift * np.eye(m, dtype=np.float64) + AAt
        return cho_factor(W_mat, lower=True, check_finite=False), True

    cf, use_woodbury = _factor(rho)
    x = np.zeros(p, dtype=np.float64)
    z = np.zeros(p, dtype=np.float64)
    u = np.zeros(p, dtype=np.float64)

    admm_iters = 0
    for it in range(1, max_iter + 1):
        admm_iters = it
        q_rhs = Atb + rho * (z - u)
        if not use_woodbury:
            x = cho_solve(cf, q_rhs, check_finite=False)
        else:
            shift = lam2 + rho
            tmp = cho_solve(cf, A @ q_rhs, check_finite=False)
            x = (q_rhs - A.T @ tmp) / shift

        z_old = z
        z = _soft_threshold(x + u, lam1 / rho)
        u = u + x - z

        r_norm = float(np.linalg.norm(x - z))
        s_norm = rho * float(np.linalg.norm(z - z_old))
        eps_pri = math.sqrt(p) * 1e-9 + tol * max(float(np.linalg.norm(x)), float(np.linalg.norm(z)), 1.0)
        eps_dual = math.sqrt(p) * 1e-9 + tol * max(rho * float(np.linalg.norm(u)), 1.0)

        if r_norm <= eps_pri and s_norm <= eps_dual:
            # Verify subgradient KKT at exact sparse iterate z
            g_z = A.T @ (A @ z - b) + lam2 * z
            act = np.abs(z) > 0.0
            err_act = float(np.max(np.abs(g_z[act] + lam1 * np.sign(z[act])))) if np.any(act) else 0.0
            err_in = float(np.max(np.maximum(0.0, np.abs(g_z[~act]) - lam1))) if np.any(~act) else 0.0
            if max(err_act, err_in) <= tol * scale_g * 0.5:
                break

        if it % 25 == 0:
            if r_norm > 10.0 * s_norm and rho < 1e6:
                rho *= 2.0
                u *= 0.5
                cf, use_woodbury = _factor(rho)
            elif s_norm > 10.0 * r_norm and rho > 1e-6:
                rho *= 0.5
                u *= 2.0
                cf, use_woodbury = _factor(rho)

    # Exact active-set polish (single Cholesky on support), plus short CD polish if residual > tol
    x_best = _lasso_active_set_polish(A, b, z, lam1, lam2)
    cd_polish_iters = 0
    g_check = A.T @ (A @ x_best - b) + lam2 * x_best
    act = np.abs(x_best) > 0.0
    err_act = float(np.max(np.abs(g_check[act] + lam1 * np.sign(x_best[act])))) if np.any(act) else 0.0
    err_in = float(np.max(np.maximum(0.0, np.abs(g_check[~act]) - lam1))) if np.any(~act) else 0.0
    if max(err_act, err_in) > tol * scale_g * 0.5:
        x_best, cd_polish_iters = _solve_lasso_cd(A, b, lam1, lam2, x_best, min(2000, max_iter), tol)

    return x_best, admm_iters, cd_polish_iters


def solve_lasso_admm_sparse(params: dict[str, Any]) -> dict[str, Any]:
    """ADMM & Coordinate Descent LASSO, Ridge, and Elastic-Net with Exact Subgradient KKT Certificate."""
    raw_A = _pick(params, "A", "X")
    raw_b = _pick(params, "b", "y")
    if raw_A is None:
        return _fail("Missing required design matrix 'A'")
    if raw_b is None:
        return _fail("Missing required target vector 'b'")

    A = _as_2d_array(raw_A, "A", max_rows=MAX_LASSO_SAMPLES, max_cols=MAX_LASSO_FEATURES)
    m, p = int(A.shape[0]), int(A.shape[1])
    b = _as_1d_array(raw_b, "b", max_len=MAX_LASSO_SAMPLES, expected_len=m)

    op = _as_str(params.get("op", "lasso"), "op", default="lasso").lower()
    method = _as_str(params.get("method", "admm"), "method", default="admm").lower()
    if method not in ("admm", "coordinate_descent", "cd"):
        return _fail(f"Invalid LASSO method '{method}'; expected 'admm' or 'coordinate_descent'")

    max_iter = _as_int(params.get("max_iter", 4000), "max_iter", default=4000, min_val=10, max_val=MAX_LASSO_ITERS)
    tol = _as_float(params.get("tol", 1e-9), "tol", default=1e-9, strictly_positive=True, max_val=1e-2)
    lambda_max = float(np.linalg.norm(A.T @ b, np.inf))

    if op == "elastic_net_path":
        alpha = _as_float(
            _pick(params, "alpha", "lam", "lambda", default=max(0.1 * lambda_max, 1e-3)),
            "alpha",
            non_negative=True,
        )
        raw_ratios = params.get("l1_ratios")
        if raw_ratios is None:
            ratios = [0.0, 0.25, 0.5, 0.75, 1.0]
        else:
            arr_r = _as_1d_array(raw_ratios, "l1_ratios", max_len=MAX_ELASTIC_PATH_POINTS, min_len=2)
            if float(np.min(arr_r)) < 0.0 or float(np.max(arr_r)) > 1.0:
                return _fail("All 'l1_ratios' must lie in [0.0, 1.0]")
            ratios = sorted(arr_r.tolist())

        path_points: list[dict[str, Any]] = []
        all_verified = True
        for r1 in ratios:
            l1 = alpha * r1
            l2 = alpha * (1.0 - r1)
            if method == "admm":
                x_pt, n_admm, n_cd = _solve_lasso_admm(A, b, l1, l2, max_iter, tol)
            else:
                x_pt, n_cd = _solve_lasso_cd(A, b, l1, l2, None, max_iter, tol)
                n_admm = 0
            aud = _lasso_kkt_audit(A, b, x_pt, l1, l2, max(tol * 100.0, 1e-7))
            all_verified = all_verified and aud["kkt_verified"]
            path_points.append({
                "l1_ratio": r1,
                "lambda_l1": l1,
                "lambda_l2": l2,
                "x": x_pt.tolist(),
                "nnz": aud["nnz"],
                "sparsity_count": aud["sparsity_count"],
                "sparsity_fraction": aud["sparsity_fraction"],
                "primal_objective": aud["primal_objective"],
                "dual_objective": aud["dual_objective"],
                "duality_gap": aud["duality_gap"],
                "mse": aud["mse"],
                "l1_norm": aud["l1_norm"],
                "l2_norm": aud["l2_norm"],
                "kkt_subgradient_residual": aud["kkt_subgradient_residual"],
                "kkt_verified": aud["kkt_verified"],
                "admm_iterations": n_admm,
                "cd_iterations": n_cd,
            })

        return {
            "ok": True,
            "mode": "lasso_admm_sparse",
            "op": "elastic_net_path",
            "status": "optimal" if all_verified else "suboptimal_tolerance",
            "method": "admm" if method == "admm" else "coordinate_descent",
            "n_samples": m,
            "n_features": p,
            "alpha": alpha,
            "lambda_max_zero_threshold": lambda_max,
            "path": path_points,
            "all_points_kkt_verified": all_verified,
            "kkt_verified": all_verified,
        }

    # Parse regularization hyperparameters (lambda_l1, lambda_l2)
    if op == "ridge":
        lam1 = 0.0
        lam2 = _as_float(
            _pick(params, "lam", "lambda", "l2_reg", "lambda_l2", "ridge_lambda", "alpha"),
            "lambda",
            non_negative=True,
        )
    elif op == "elastic_net":
        if "alpha" in params and "l1_ratio" in params:
            alpha = _as_float(params["alpha"], "alpha", non_negative=True)
            l1_ratio = _as_float(params["l1_ratio"], "l1_ratio", min_val=0.0, max_val=1.0)
            lam1 = alpha * l1_ratio
            lam2 = alpha * (1.0 - l1_ratio)
        else:
            lam1 = _as_float(_pick(params, "lam1", "lambda_l1", "l1_reg", "lam", "lambda"), "lambda_l1", non_negative=True)
            lam2 = _as_float(_pick(params, "lam2", "lambda_l2", "l2_reg", "ridge_lambda", default=0.0), "lambda_l2", default=0.0, non_negative=True)
    elif op == "lasso":
        lam1 = _as_float(_pick(params, "lam", "lambda", "lambda_l1", "l1_reg", "alpha"), "lambda", non_negative=True)
        lam2 = _as_float(_pick(params, "lam2", "lambda_l2", "l2_reg", "ridge_lambda", default=0.0), "lambda_l2", default=0.0, non_negative=True)
    else:
        return _fail(
            f"Unknown lasso_admm_sparse op '{op}'; expected one of: lasso, ridge, elastic_net, elastic_net_path"
        )

    rho_raw = params.get("rho")
    rho_init = _as_float(rho_raw, "rho", strictly_positive=True) if rho_raw is not None else None

    if lam1 == 0.0:
        x_star, n_admm, n_cd = _solve_lasso_admm(A, b, 0.0, lam2, max_iter, tol, rho_init=rho_init)
        solver_used = "exact_ridge_cholesky" if lam2 > 0.0 else "exact_ols_svd"
    elif method == "admm":
        x_star, n_admm, n_cd = _solve_lasso_admm(A, b, lam1, lam2, max_iter, tol, rho_init=rho_init)
        solver_used = "admm"
    else:
        x_star, n_cd = _solve_lasso_cd(A, b, lam1, lam2, None, max_iter, tol)
        n_admm = 0
        solver_used = "coordinate_descent"

    audit = _lasso_kkt_audit(A, b, x_star, lam1, lam2, max(tol * 100.0, 1e-7))

    out: dict[str, Any] = {
        "ok": True,
        "mode": "lasso_admm_sparse",
        "op": op,
        "status": "optimal" if audit["kkt_verified"] else "suboptimal_tolerance",
        "solver_method": solver_used,
        "n_samples": m,
        "n_features": p,
        "lambda_l1": lam1,
        "lambda_l2": lam2,
        "lambda_max_zero_threshold": lambda_max,
        "x": x_star.tolist(),
        "admm_iterations": n_admm,
        "cd_polish_iterations": n_cd,
        **audit,
    }

    if _as_bool(params.get("include_tradeoff", False), "include_tradeoff", default=False):
        alpha_ref = max(lam1 + lam2, 1e-6)
        tradeoff = []
        for r1 in (0.0, 0.25, 0.5, 0.75, 1.0):
            xl, _, _ = _solve_lasso_admm(A, b, alpha_ref * r1, alpha_ref * (1.0 - r1), max_iter, tol)
            al = _lasso_kkt_audit(A, b, xl, alpha_ref * r1, alpha_ref * (1.0 - r1), max(tol * 100.0, 1e-7))
            tradeoff.append({
                "l1_ratio": r1,
                "nnz": al["nnz"],
                "sparsity_count": al["sparsity_count"],
                "mse": al["mse"],
                "l1_norm": al["l1_norm"],
                "l2_norm": al["l2_norm"],
                "kkt_verified": al["kkt_verified"],
            })
        out["elastic_net_tradeoff"] = tradeoff

    return out


# ===========================================================================
# Unified Fail-Closed Dispatchers & Auto-Discovery Aliases
# ===========================================================================
def tool_convex_lp_qp_sdp_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "lp_primal_dual_cert":
            return _finalize_result(solve_lp_primal_dual_cert(params))
        if m == "convex_qp_kkt_solver":
            return _finalize_result(solve_convex_qp_kkt(params))
        if m == "maxcut_sdp_and_psd_proj":
            return _finalize_result(solve_maxcut_sdp_and_psd_proj(params))
        if m == "socp_robust_portfolio":
            return _finalize_result(solve_socp_robust_portfolio(params))
        if m == "lasso_admm_sparse":
            return _finalize_result(solve_lasso_admm_sparse(params))
        return _fail(
            f"Unknown convex_lp_qp_sdp_oracle mode '{m}'; expected one of: "
            "lp_primal_dual_cert, convex_qp_kkt_solver, maxcut_sdp_and_psd_proj, "
            "socp_robust_portfolio, lasso_admm_sparse"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_convex_lp_qp_sdp_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_convex_lp_qp_sdp_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_convex_lp_qp_sdp_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 5 convex optimization modes."""
    # 1. LP Strong Duality (classic Wyndor Glass max 3x1 + 5x2 => opt 36, dual = 36)
    lp = tool_convex_lp_qp_sdp_oracle(
        "lp_primal_dual_cert",
        {
            "sense": "max",
            "c": [3.0, 5.0],
            "A_ub": [[1.0, 0.0], [0.0, 2.0], [3.0, 2.0]],
            "b_ub": [4.0, 12.0, 18.0],
        },
    )

    # 2. Strictly Convex Constrained QP with KKT & Wolfe Strong Duality
    qp = tool_convex_lp_qp_sdp_oracle(
        "convex_qp_kkt_solver",
        {
            "P": [[4.0, 1.0], [1.0, 2.0]],
            "q": [1.0, 1.0],
            "A_eq": [[1.0, 1.0]],
            "b_eq": [1.0],
            "lb": [0.0, 0.0],
            "ub": [0.7, 0.7],
        },
    )

    # 3. Max-Cut SDP on C5 Pentagon (exact bound = 2.5*(1 - cos(4pi/5)) = 4.5225424859 vs opt 4)
    c5_edges = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]]
    sdp_c5 = tool_convex_lp_qp_sdp_oracle(
        "maxcut_sdp_and_psd_proj",
        {"op": "maxcut_sdp", "edges": c5_edges, "n": 5, "gw_rounds": 128, "seed": 42},
    )
    higham_corr = tool_convex_lp_qp_sdp_oracle(
        "maxcut_sdp_and_psd_proj",
        {"op": "nearest_correlation", "A": [[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]]},
    )

    # 4. SOCP Robust Portfolio + Efficient Frontier & Tangency Sharpe
    mu_p = [0.08, 0.12, 0.16, 0.05]
    Sigma_p = [
        [0.04, 0.01, 0.008, 0.002],
        [0.01, 0.09, 0.025, 0.004],
        [0.008, 0.025, 0.16, 0.005],
        [0.002, 0.004, 0.005, 0.015],
    ]
    socp_port = tool_convex_lp_qp_sdp_oracle(
        "socp_robust_portfolio",
        {"op": "robust_socp", "mu": mu_p, "Sigma": Sigma_p, "kappa": 0.2, "risk_aversion": 2.0, "risk_free_rate": 0.02},
    )
    frontier = tool_convex_lp_qp_sdp_oracle(
        "socp_robust_portfolio",
        {"op": "efficient_frontier", "mu": mu_p, "Sigma": Sigma_p, "risk_free_rate": 0.02, "n_points": 9},
    )

    # 5. ADMM LASSO with exact subgradient KKT verification
    rng = np.random.default_rng(7)
    A_l = rng.standard_normal((30, 10))
    x_true = np.array([2.5, 0.0, -1.8, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0])
    b_l = A_l @ x_true + 0.05 * rng.standard_normal(30)
    lasso = tool_convex_lp_qp_sdp_oracle(
        "lasso_admm_sparse",
        {"op": "lasso", "A": A_l.tolist(), "b": b_l.tolist(), "lambda": 2.0, "method": "admm", "include_tradeoff": True},
    )

    c5_exact = 2.5 * (1.0 - math.cos(4.0 * math.pi / 5.0))
    checks = {
        "lp_strong_duality": bool(
            lp.get("ok") and lp.get("strong_duality_verified") and abs(lp.get("primal_objective", 0.0) - 36.0) < 1e-9 and lp.get("duality_gap", 1.0) < 1e-9
        ),
        "qp_kkt_and_duality": bool(
            qp.get("ok") and qp.get("kkt_verified") and qp.get("duality_gap", 1.0) < 1e-9
        ),
        "sdp_c5_exact_and_gw": bool(
            sdp_c5.get("ok")
            and sdp_c5.get("kkt_verified")
            and sdp_c5.get("gw_bound_verified")
            and abs(sdp_c5.get("sdp_primal_bound", 0.0) - c5_exact) < 1e-6
            and abs(sdp_c5.get("gw_best_cut", 0.0) - 4.0) < 1e-9
        ),
        "higham_corr_kkt": bool(
            higham_corr.get("ok") and higham_corr.get("kkt_verified") and higham_corr.get("duality_gap", 1.0) < 1e-9
        ),
        "socp_robust_kkt": bool(
            socp_port.get("ok") and socp_port.get("kkt_verified") and socp_port.get("duality_gap", 1.0) < 1e-6
        ),
        "efficient_frontier_verified": bool(
            frontier.get("ok") and frontier.get("kkt_verified") and frontier.get("tangency_dominates_frontier")
        ),
        "lasso_subgradient_kkt": bool(
            lasso.get("ok") and lasso.get("kkt_verified") and lasso.get("kkt_subgradient_residual", 1.0) < 1e-8 and lasso.get("nnz") == 3
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "convex_lp_qp_sdp_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "lp_primal_obj": lp.get("primal_objective"),
                "lp_duality_gap": lp.get("duality_gap"),
                "qp_primal_obj": qp.get("primal_objective"),
                "qp_duality_gap": qp.get("duality_gap"),
                "sdp_c5_bound": sdp_c5.get("sdp_primal_bound"),
                "sdp_c5_exact": c5_exact,
                "sdp_c5_gw_cut": sdp_c5.get("gw_best_cut"),
                "sdp_c5_duality_gap": sdp_c5.get("sdp_duality_gap"),
                "higham_corr_dist": higham_corr.get("frobenius_distance"),
                "socp_robust_utility": socp_port.get("robust_utility"),
                "socp_duality_gap": socp_port.get("duality_gap"),
                "frontier_tangency_sharpe": (frontier.get("tangency_portfolio") or {}).get("sharpe_ratio"),
                "lasso_nnz": lasso.get("nnz"),
                "lasso_kkt_residual": lasso.get("kkt_subgradient_residual"),
                "lasso_duality_gap": lasso.get("duality_gap"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="convex_lp_qp_sdp_oracle",
        description="Tool #51: Deterministic Convex Optimization (LP, QP, SDP, SOCP & ADMM/LASSO) Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 5 convex optimization modes.")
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
        print(json.dumps(OPENAI_CONVEX_LP_QP_SDP_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #51 Convex LP/QP/SDP/SOCP/LASSO Oracle DEMO] "
                f"LP={s['lp_primal_obj']:.4f}(gap={s['lp_duality_gap']:.1e}) | "
                f"QP={s['qp_primal_obj']:.4f}(gap={s['qp_duality_gap']:.1e}) | "
                f"C5_SDP={s['sdp_c5_bound']:.6f}/{s['sdp_c5_exact']:.6f}(GW={s['sdp_c5_gw_cut']:.0f}) | "
                f"Higham={s['higham_corr_dist']:.5f} | "
                f"SOCP_gap={s['socp_duality_gap']:.1e} | "
                f"Sharpe*={s['frontier_tangency_sharpe']:.4f} | "
                f"LASSO_nnz={s['lasso_nnz']}(kkt={s['lasso_kkt_residual']:.1e}) | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_convex_lp_qp_sdp_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
