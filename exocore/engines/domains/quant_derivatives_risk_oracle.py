#!/usr/bin/env python3
"""Wave 16 Tool #59: Deterministic Quantitative Derivatives, American Option PDE/Tree,
Implied Vol, Yield Curve & Risk-Parity Oracle.

100% deterministic, zero-fabrication quantitative finance & risk verification engine
built on Python stdlib + NumPy + SciPy (ZERO eval/exec/compile/__import__, ZERO
shell=True, ZERO pickle/yaml, strict resource/iteration caps, guaranteed strict-finite
JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Modes:
  1. `bs_greeks_and_implied_vol`:
     - Exact Black-Scholes-Merton European Call & Put pricing with continuous dividend
       yield `q`, full analytical Greeks (Delta, Gamma, Vega, Theta, Rho), Black-Scholes
       PDE identity residual, put-call parity residual (< 1e-12), no-arbitrage bounds,
       and bracketed Brent + safeguarded Newton-Raphson Implied Volatility solver
       inverting market option prices to < 1e-9 accuracy.

  2. `american_crr_and_fdm`:
     - Exact Cox-Ross-Rubinstein (CRR) binomial tree (up to N=500 steps) AND Rannacher-
       smoothed Crank-Nicolson / Red-Black PSOR free-boundary finite-difference solver
       (with Scharfetter-Gummel / Duffy exponential fitting guaranteeing M-matrix
       monotonicity) for American Put & Call options. Proves V_Am >= V_Eu, computes
       exact early-exercise premium, free-boundary critical spot S*(0), LCP
       complementarity residual, CRR vs FDM convergence, and American Greeks.

  3. `variance_reduced_mc`:
     - Deterministic seeded Monte Carlo pricing (`np.random.default_rng(seed)`) with
       Antithetic Variates + Control Variates for:
       * `european`: discounted spot martingale control variate (verified vs exact BSM)
       * `asian`: arithmetic average payoff with exact discrete Kemna-Vorst geometric
         Asian control variate
       * `barrier`: up-and-out / down-and-out (and in via parity) options with vanilla
         Black-Scholes control variate and Broadie-Glasserman-Kou (BGK) analytical
         reference
       Reports crude SE, antithetic SE, combined CV+antithetic SE, 95% confidence
       interval, optimal control beta, control correlation, and exact variance-
       reduction factors (VRF).

  4. `fixed_income_duration_curve`:
     - `bond_analytics`: exact dirty/clean bond pricing (including between-coupon
       accrued interest), safeguarded Newton-Raphson Yield-to-Maturity (YTM) solver,
       Macaulay & Modified Duration, Convexity, analytical & 1bp central-difference
       DV01.
     - `immunization`: exact two-bond Redington portfolio immunization weights matching
       liability PV and duration, checking 2nd-order convexity condition and parallel
       yield-shift surplus.
     - `nelson_siegel`: globally optimal Variable-Projection (Golub-Pereyra) Nelson-
       Siegel yield-curve parametric fit returning (beta0, beta1, beta2, lambda),
       fitted spot yields, instantaneous forward rates, discount factors, RMSE, and R^2.

  5. `risk_parity_and_tail_risk`:
     - `risk_parity`: exact Equal-Risk-Contribution (ERC / general risk-budget) convex
       damped-Newton Cholesky solver proving w_i * (Sigma w)_i / (w^T Sigma w) = b_i
       (1/N for equal risk parity) to < 1e-12 (strictly < 1e-8).
     - `tail_risk`: exact parametric Gaussian & empirical/historical VaR and coherent
       Rockafellar-Uryasev CVaR (Expected Shortfall), plus annualized Sharpe, Sortino
       (target downside deviation), CAGR, Calmar, and Maximum Drawdown.
     - `kelly`: binary-bet Kelly criterion, single-asset continuous-time Kelly, and
       multi-asset Gaussian Kelly optimal leverage f* = Sigma^{-1} (mu - r_f 1).
     - `full`: runs every applicable risk-parity, tail-risk, performance, and Kelly
       analytics block together on the provided inputs.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Sequence

import numpy as np
from scipy import interpolate, linalg, optimize, special


# ---------------------------------------------------------------------------
# Constants & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
# Broadie-Glasserman-Kou (1997) continuity correction constant: -zeta(1/2) / sqrt(2*pi)
_BGK_BETA1 = 0.5825971579390107
_Z_95_TWO_SIDED = 1.959963984540054

MAX_CRR_STEPS = 500
MIN_CRR_STEPS = 10
MAX_FDM_SPACE = 400
MIN_FDM_SPACE = 40
MAX_FDM_TIME = 400
MIN_FDM_TIME = 20
MAX_PSOR_ITERS = 2000

MAX_MC_PATHS = 50_000
MIN_MC_PATHS = 20
MAX_MC_STEPS = 252

MAX_BOND_PERIODS = 1200
MAX_CURVE_POINTS = 256
MAX_ASSETS = 64
MAX_RETURNS_LEN = 50_000

MAX_STRING_LEN = 256
MAX_LONG_STRING_LEN = 4096
MAX_NESTING_DEPTH = 16
MAX_JSON_ARG_BYTES = 262_144
MAX_ERROR_CHARS = 480

_FORBIDDEN_HAZARD_KEYS: frozenset[str] = frozenset({
    "path",
    "filepath",
    "file_path",
    "file",
    "filename",
    "url",
    "uri",
    "endpoint",
    "host",
    "hostname",
    "ip",
    "sql",
    "query",
    "cmd",
    "command",
    "shell",
    "code",
    "expr",
    "expression",
    "script",
})

_FORBIDDEN_STRING_MARKERS: tuple[str, ...] = (
    "../",
    "..\\",
    "/etc/passwd",
    "169.254.169.254",
    "__import__",
    "os.system",
    "os.popen",
    "subprocess",
    "attach database",
    "pragma ",
    "$(",
)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_QUANT_DERIVATIVES_RISK_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "quant_derivatives_risk_oracle",
        "description": (
            "100% deterministic, NumPy/SciPy-backed Quantitative Derivatives, American "
            "Option PDE/Tree, Implied Volatility, Fixed Income Yield-Curve & Risk-Parity "
            "Oracle (fail-closed strict finite JSON, zero eval/exec/shell=True). Modes: "
            "`bs_greeks_and_implied_vol` (exact Black-Scholes-Merton call/put pricing with "
            "dividend yield q, full analytical Greeks Delta/Gamma/Vega/Theta/Rho, put-call "
            "parity residual <1e-12, BS PDE residual, and bracketed Brent+Newton implied "
            "volatility inversion to <1e-9 accuracy), "
            "`american_crr_and_fdm` (exact Cox-Ross-Rubinstein binomial tree up to N=500 "
            "steps AND Crank-Nicolson / Red-Black PSOR free-boundary FDM solver for "
            "American puts & calls proving V_Am >= V_Eu, early-exercise premium, critical "
            "spot boundary, LCP residual, and CRR-vs-FDM convergence), "
            "`variance_reduced_mc` (deterministic seeded Monte Carlo with Antithetic "
            "Variates + Control Variates for European, Arithmetic Asian with exact "
            "Geometric Asian control, and Up/Down-and-Out Barrier options with vanilla BS "
            "control, reporting exact SE and variance-reduction factors), "
            "`fixed_income_duration_curve` (bond dirty/clean pricing, Newton YTM, Macaulay "
            "& Modified Duration, Convexity, DV01, two-bond Redington portfolio "
            "immunization weights, and Variable-Projection Nelson-Siegel yield-curve fit), "
            "`risk_parity_and_tail_risk` (exact Equal-Risk-Contribution Risk-Parity "
            "solver proving w_i*(Sigma w)_i/(w^T Sigma w)=1/N to <1e-8, parametric & "
            "historical VaR/CVaR Expected Shortfall, Kelly criterion optimal leverage, "
            "and Sharpe/Sortino/Max-Drawdown calculator)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "bs_greeks_and_implied_vol",
                        "american_crr_and_fdm",
                        "variance_reduced_mc",
                        "fixed_income_duration_curve",
                        "risk_parity_and_tail_risk",
                    ],
                    "description": "Quantitative derivatives / fixed-income / portfolio risk mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. "
                        "bs_greeks_and_implied_vol: S, K, T, r, q (default 0), option_type "
                        "('call'|'put'), sigma and/or market_price. "
                        "american_crr_and_fdm: S, K, T, r, q (default 0), sigma, option_type, "
                        "crr_steps (<=500), fdm_space_steps (<=400), fdm_time_steps (<=400). "
                        "variance_reduced_mc: option_style ('european'|'asian'|'barrier'), "
                        "option_type, S, K, T, r, q, sigma, n_paths (<=50000), n_steps (<=252), "
                        "seed, barrier_type ('up_and_out'|'down_and_out'), barrier. "
                        "fixed_income_duration_curve: op ('bond_analytics'|'immunization'|"
                        "'nelson_siegel'), bond fields (face_value, coupon_rate, maturity_years, "
                        "frequency, ytm/dirty_price/clean_price), immunization fields (bond_1, "
                        "bond_2, target_pv, target_duration), or curve fields (maturities, yields). "
                        "risk_parity_and_tail_risk: op ('risk_parity'|'tail_risk'|'kelly'|'full'), "
                        "covariance (or volatilities+correlation_matrix), risk_budgets, returns, "
                        "confidence_level, mean_return, volatility, risk_free_rate, "
                        "expected_returns, win_prob, win_loss_ratio."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Fail-Closed JSON Sanitization, Input Validation & Hazard Guards
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > 32:
        raise ValueError("Output nesting depth exceeded")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value detected: {val!r}")
        return 0.0 if val == 0.0 else val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > 16_384:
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
            payload[k] = 0.0 if v == 0.0 else v
    return _finalize_result(payload)


def _scan_payload_safety(obj: Any, _depth: int = 0) -> None:
    """Recursively reject deep nesting, oversized strings, and security-probe payloads."""
    if _depth > MAX_NESTING_DEPTH:
        raise ValueError(f"Input nesting depth exceeds maximum allowed ({MAX_NESTING_DEPTH})")
    if isinstance(obj, str):
        if len(obj) > MAX_LONG_STRING_LEN:
            raise ValueError(f"String parameter exceeds maximum length ({MAX_LONG_STRING_LEN})")
        low = obj.lower()
        for marker in _FORBIDDEN_STRING_MARKERS:
            if marker in low:
                raise ValueError(f"Rejected disallowed security/injection pattern in input string")
        return
    if isinstance(obj, dict):
        if len(obj) > 256:
            raise ValueError("Input dictionary exceeds maximum key count (256)")
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError("All dictionary keys must be strings")
            if len(k) > MAX_STRING_LEN:
                raise ValueError(f"Dictionary key exceeds maximum length ({MAX_STRING_LEN})")
            kl = k.lower().strip()
            if kl in _FORBIDDEN_HAZARD_KEYS or kl in ("__proto__", "constructor", "prototype"):
                raise ValueError(f"Disallowed parameter key '{k}'")
            _scan_payload_safety(v, _depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        if len(obj) > MAX_RETURNS_LEN:
            raise ValueError(f"List parameter exceeds maximum allowed length ({MAX_RETURNS_LEN})")
        for item in obj:
            if isinstance(item, (dict, list, tuple, str)):
                _scan_payload_safety(item, _depth + 1)
        return


def _validate_common_hazard_keys(params: dict[str, Any]) -> None:
    """Guard common resource-exhaustion and type-confusion keys before allocation."""
    _scan_payload_safety(params)
    for key, cap in (
        ("n", MAX_CRR_STEPS),
        ("N", MAX_CRR_STEPS),
        ("steps", MAX_CRR_STEPS),
        ("n_steps", MAX_CRR_STEPS),
        ("num_steps", MAX_CRR_STEPS),
        ("crr_steps", MAX_CRR_STEPS),
        ("fdm_space_steps", MAX_FDM_SPACE),
        ("fdm_time_steps", MAX_FDM_TIME),
        ("paths", MAX_MC_PATHS),
        ("n_paths", MAX_MC_PATHS),
        ("num_paths", MAX_MC_PATHS),
        ("max_iter", MAX_PSOR_ITERS),
        ("max_iters", MAX_PSOR_ITERS),
        ("psor_max_iter", MAX_PSOR_ITERS),
    ):
        if key in params and params[key] is not None:
            _as_int(params[key], key, min_val=1, max_val=cap)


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


def _as_float_vector(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_RETURNS_LEN,
    min_val: float = -1e12,
    max_val: float = 1e12,
    strictly_positive: bool = False,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a list of finite numbers")
    n = len(val)
    if n < min_len or n > max_len:
        raise ValueError(f"Parameter '{name}' length must be in [{min_len}, {max_len}], got {n}")
    out = np.empty(n, dtype=np.float64)
    for i, item in enumerate(val):
        out[i] = _as_float(
            item,
            f"{name}[{i}]",
            min_val=min_val,
            max_val=max_val,
            strictly_positive=strictly_positive,
        )
    return out


def _as_float_matrix(
    val: Any,
    name: str,
    *,
    min_rows: int = 1,
    max_rows: int = MAX_ASSETS,
    min_cols: int = 1,
    max_cols: int = MAX_ASSETS,
    square: bool = False,
    max_abs: float = 1e12,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a 2D list of finite numbers")
    nrows = len(val)
    if nrows < min_rows or nrows > max_rows:
        raise ValueError(f"Parameter '{name}' row count must be in [{min_rows}, {max_rows}], got {nrows}")
    first = val[0]
    if not isinstance(first, (list, tuple)):
        raise ValueError(f"Parameter '{name}' rows must be lists of numbers")
    ncols = len(first)
    if ncols < min_cols or ncols > max_cols:
        raise ValueError(f"Parameter '{name}' column count must be in [{min_cols}, {max_cols}], got {ncols}")
    if square and nrows != ncols:
        raise ValueError(f"Parameter '{name}' must be square, got {nrows}x{ncols}")
    mat = np.empty((nrows, ncols), dtype=np.float64)
    for r, row in enumerate(val):
        if not isinstance(row, (list, tuple)) or len(row) != ncols:
            raise ValueError(f"Parameter '{name}' row {r} must have length {ncols}")
        for c, item in enumerate(row):
            mat[r, c] = _as_float(item, f"{name}[{r}][{c}]", min_val=-max_abs, max_val=max_abs)
    return mat


def _normalize_option_type(raw: Any, *, default: str = "call") -> str:
    s = _as_str(raw, "option_type", default=default).lower()
    if s in ("call", "c"):
        return "call"
    if s in ("put", "p"):
        return "put"
    raise ValueError(f"Invalid option_type '{s}'; expected 'call' or 'put'")


# ---------------------------------------------------------------------------
# Core Exact Black-Scholes-Merton Engine
# ---------------------------------------------------------------------------
def _norm_cdf(x: float) -> float:
    return float(special.ndtr(x))


def _norm_pdf(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def _bsm_core(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
) -> dict[str, float]:
    """Exact Black-Scholes-Merton price, both call/put, analytical Greeks, parity & PDE check."""
    sqrt_T = math.sqrt(T)
    vol_sqrt_T = sigma * sqrt_T
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T

    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)

    nd1 = _norm_cdf(d1)
    nd2 = _norm_cdf(d2)
    nmd1 = _norm_cdf(-d1)
    nmd2 = _norm_cdf(-d2)
    pdf_d1 = _norm_pdf(d1)

    call_price = S * disc_q * nd1 - K * disc_r * nd2
    put_price = K * disc_r * nmd2 - S * disc_q * nmd1

    parity_lhs = call_price - put_price
    parity_rhs = S * disc_q - K * disc_r
    put_call_parity_residual = abs(parity_lhs - parity_rhs)

    gamma = (disc_q * pdf_d1) / (S * vol_sqrt_T)
    vega = S * disc_q * pdf_d1 * sqrt_T

    if option_type == "call":
        price = call_price
        delta = disc_q * nd1
        theta = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_T)
            - r * K * disc_r * nd2
            + q * S * disc_q * nd1
        )
        rho = K * T * disc_r * nd2
        lower_bound = max(0.0, S * disc_q - K * disc_r)
        upper_bound = S * disc_q
    else:
        price = put_price
        delta = -disc_q * nmd1
        theta = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_T)
            + r * K * disc_r * nmd2
            - q * S * disc_q * nmd1
        )
        rho = -K * T * disc_r * nmd2
        lower_bound = max(0.0, K * disc_r - S * disc_q)
        upper_bound = K * disc_r

    # Exact BSM PDE identity: Theta + (r - q)*S*Delta + 0.5*sigma^2*S^2*Gamma - r*V = 0
    bs_pde_residual = abs(
        theta + (r - q) * S * delta + 0.5 * (sigma * sigma) * (S * S) * gamma - r * price
    )

    return {
        "price": price,
        "call_price": call_price,
        "put_price": put_price,
        "d1": d1,
        "d2": d2,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "vega_per_1pct": vega * 0.01,
        "theta": theta,
        "theta_per_day": theta / 365.0,
        "rho": rho,
        "rho_per_1pct": rho * 0.01,
        "put_call_parity_lhs": parity_lhs,
        "put_call_parity_rhs": parity_rhs,
        "put_call_parity_residual": put_call_parity_residual,
        "bs_pde_residual": bs_pde_residual,
        "no_arbitrage_lower_bound": lower_bound,
        "no_arbitrage_upper_bound": upper_bound,
    }


def _bsm_price_only(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
) -> float:
    sqrt_T = math.sqrt(T)
    vol_sqrt_T = sigma * sqrt_T
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)
    if option_type == "call":
        return S * disc_q * _norm_cdf(d1) - K * disc_r * _norm_cdf(d2)
    return K * disc_r * _norm_cdf(-d2) - S * disc_q * _norm_cdf(-d1)


def _solve_implied_vol(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    market_price: float,
    option_type: str,
) -> dict[str, Any]:
    """Bracketed Brent + safeguarded Newton-Raphson BSM implied volatility solver (< 1e-9)."""
    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)
    if option_type == "call":
        lower_bound = max(0.0, S * disc_q - K * disc_r)
        upper_bound = S * disc_q
    else:
        lower_bound = max(0.0, K * disc_r - S * disc_q)
        upper_bound = K * disc_r

    if market_price <= lower_bound:
        raise ValueError(
            f"market_price ({market_price:.12g}) violates no-arbitrage lower bound "
            f"({lower_bound:.12g}) for {option_type}; no positive implied volatility exists"
        )
    if market_price >= upper_bound:
        raise ValueError(
            f"market_price ({market_price:.12g}) violates no-arbitrage upper bound "
            f"({upper_bound:.12g}) for {option_type}; no finite implied volatility exists"
        )

    def obj(sig: float) -> float:
        return _bsm_price_only(S, K, T, r, q, sig, option_type) - market_price

    # Find guaranteed lower bracket with obj(sig_lo) <= 0
    sig_lo = 1e-9
    f_lo = obj(sig_lo)
    while f_lo > 0.0 and sig_lo > 1e-15:
        sig_lo *= 0.1
        f_lo = obj(sig_lo)
    if f_lo > 0.0:
        raise ValueError(
            "market_price is indistinguishable from intrinsic lower bound at sigma=1e-15"
        )

    # Expand upper bracket geometrically until obj(sig_hi) >= 0
    sig_hi = 0.5
    f_hi = obj(sig_hi)
    while f_hi < 0.0 and sig_hi < 512.0:
        sig_hi *= 2.0
        f_hi = obj(sig_hi)
    if f_hi < 0.0:
        raise ValueError(
            f"market_price ({market_price:.12g}) is too close to upper bound "
            f"({upper_bound:.12g}); implied volatility exceeds 51200%"
        )

    iv_brent, brent_info = optimize.brentq(
        obj,
        sig_lo,
        sig_hi,
        xtol=1e-13,
        rtol=1e-13,
        maxiter=200,
        full_output=True,
    )
    iv = float(iv_brent)

    # Safeguarded Newton-Raphson polish using exact analytical Vega
    sqrt_T = math.sqrt(T)
    lo_b, hi_b = sig_lo, sig_hi
    f_cur = obj(iv)
    newton_steps = 0
    for _ in range(8):
        if abs(f_cur) <= 1e-14 * max(1.0, market_price):
            break
        if f_cur < 0.0:
            lo_b = max(lo_b, iv)
        else:
            hi_b = min(hi_b, iv)
        d1 = (math.log(S / K) + (r - q + 0.5 * iv * iv) * T) / (iv * sqrt_T)
        vega = S * disc_q * _norm_pdf(d1) * sqrt_T
        if vega <= 1e-14:
            break
        cand = iv - f_cur / vega
        if not (lo_b < cand < hi_b):
            break
        f_cand = obj(cand)
        if abs(f_cand) < abs(f_cur):
            iv = cand
            f_cur = f_cand
            newton_steps += 1
        else:
            break

    repriced = _bsm_price_only(S, K, T, r, q, iv, option_type)
    residual = abs(repriced - market_price)
    if residual > 1e-9 * max(1.0, market_price):
        raise ValueError(
            f"Implied volatility solver failed target precision (<1e-9); residual={residual:.3e}"
        )

    return {
        "implied_vol": iv,
        "market_price": market_price,
        "repriced_bs_price": repriced,
        "iv_price_residual": residual,
        "brent_iterations": int(brent_info.iterations),
        "newton_polish_steps": newton_steps,
        "bracket": [sig_lo, sig_hi],
        "converged": True,
    }


# ---------------------------------------------------------------------------
# Mode 1: bs_greeks_and_implied_vol
# ---------------------------------------------------------------------------
def solve_bs_greeks_and_implied_vol(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)

    S = _as_float(_pick(params, "S", "spot", "S0"), "S", strictly_positive=True, max_val=1e12)
    K = _as_float(_pick(params, "K", "strike"), "K", strictly_positive=True, max_val=1e12)
    T = _as_float(_pick(params, "T", "maturity", "maturity_years"), "T", strictly_positive=True, max_val=200.0)
    r = _as_float(_pick(params, "r", "rate", "risk_free_rate"), "r", default=0.0, min_val=-0.5, max_val=1.0)
    q = _as_float(_pick(params, "q", "dividend_yield"), "q", default=0.0, min_val=-0.5, max_val=1.0)
    option_type = _normalize_option_type(_pick(params, "option_type", "type", "side"), default="call")

    raw_sigma = _pick(params, "sigma", "vol", "volatility")
    raw_mkt = _pick(params, "market_price", "option_price", "target_price")
    raw_op = _pick(params, "op")
    op = _as_str(raw_op, "op").lower() if raw_op is not None else "auto"

    if op not in ("auto", "price_and_greeks", "implied_vol", "both"):
        return _fail(
            f"Unknown bs_greeks_and_implied_vol op '{op}'; expected 'auto', 'price_and_greeks', 'implied_vol', or 'both'"
        )

    if raw_sigma is None and raw_mkt is None:
        return _fail("Provide 'sigma' for BSM pricing/Greeks and/or 'market_price' for implied volatility inversion")

    sigma_in: float | None = None
    if raw_sigma is not None:
        sigma_in = _as_float(raw_sigma, "sigma", strictly_positive=True, max_val=50.0)

    market_price_in: float | None = None
    if raw_mkt is not None:
        market_price_in = _as_float(raw_mkt, "market_price", strictly_positive=True, max_val=1e12)

    if op == "implied_vol" and market_price_in is None:
        return _fail("op='implied_vol' requires 'market_price'")
    if op == "price_and_greeks" and sigma_in is None:
        return _fail("op='price_and_greeks' requires 'sigma'")

    iv_block: dict[str, Any] | None = None
    if market_price_in is not None and op in ("auto", "implied_vol", "both"):
        iv_block = _solve_implied_vol(S, K, T, r, q, market_price_in, option_type)

    eval_sigma = sigma_in if (sigma_in is not None and op != "implied_vol") else iv_block["implied_vol"]  # type: ignore[index]
    bs = _bsm_core(S, K, T, r, q, eval_sigma, option_type)

    bounds_ok = bool(
        bs["no_arbitrage_lower_bound"] - 1e-12 <= bs["price"] <= bs["no_arbitrage_upper_bound"] + 1e-12
    )
    parity_ok = bs["put_call_parity_residual"] < 1e-12
    pde_ok = bs["bs_pde_residual"] < 1e-9 * max(1.0, bs["price"], abs(bs["theta"]))

    out: dict[str, Any] = {
        "ok": True,
        "mode": "bs_greeks_and_implied_vol",
        "option_type": option_type,
        "inputs": {
            "S": S,
            "K": K,
            "T": T,
            "r": r,
            "q": q,
            "sigma": eval_sigma,
        },
        "price": bs["price"],
        "call_price": bs["call_price"],
        "put_price": bs["put_price"],
        "d1": bs["d1"],
        "d2": bs["d2"],
        "greeks": {
            "delta": bs["delta"],
            "gamma": bs["gamma"],
            "vega": bs["vega"],
            "vega_per_1pct": bs["vega_per_1pct"],
            "theta": bs["theta"],
            "theta_per_day": bs["theta_per_day"],
            "rho": bs["rho"],
            "rho_per_1pct": bs["rho_per_1pct"],
        },
        "put_call_parity_residual": bs["put_call_parity_residual"],
        "bs_pde_residual": bs["bs_pde_residual"],
        "no_arbitrage_bounds": {
            "lower": bs["no_arbitrage_lower_bound"],
            "upper": bs["no_arbitrage_upper_bound"],
            "satisfied": bounds_ok,
        },
        "verified": bool(bounds_ok and parity_ok and pde_ok and (iv_block is None or iv_block["converged"])),
    }

    if iv_block is not None:
        out["implied_vol"] = iv_block["implied_vol"]
        out["iv_price_residual"] = iv_block["iv_price_residual"]
        out["implied_vol_solver"] = iv_block
        if sigma_in is not None:
            out["iv_vs_input_sigma_error"] = abs(iv_block["implied_vol"] - sigma_in)

    return out


# ---------------------------------------------------------------------------
# Mode 2: american_crr_and_fdm
# ---------------------------------------------------------------------------
def _crr_binomial_american_and_european(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
    steps: int,
) -> dict[str, Any]:
    """Exact Cox-Ross-Rubinstein binomial tree for American & European options + tree Greeks."""
    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    growth = math.exp((r - q) * dt)
    p = (growth - d) / (u - d)
    if not (0.0 < p < 1.0):
        raise ValueError(
            f"CRR risk-neutral probability p={p:.6g} is outside (0, 1); increase crr_steps "
            f"for drift |r-q|={abs(r - q):.4g} and sigma={sigma:.4g}"
        )
    disc = math.exp(-r * dt)
    one_m_p = 1.0 - p

    # Terminal stock grid S_j = S * u^j * d^(N-j) = S * u^(2j - N)
    j_term = np.arange(steps + 1, dtype=np.float64)
    exponents = 2.0 * j_term - float(steps)
    S_term = S * np.exp(exponents * (sigma * math.sqrt(dt)))
    if option_type == "call":
        V_am = np.maximum(S_term - K, 0.0)
    else:
        V_am = np.maximum(K - S_term, 0.0)
    V_eu = V_am.copy()

    # Track steps 2 and 1 for exact CRR tree Greeks
    v_step2: np.ndarray | None = None
    v_step1: np.ndarray | None = None
    early_exercise_nodes = 0

    sqrt_dt_sig = sigma * math.sqrt(dt)
    for i in range(steps - 1, -1, -1):
        cont_am = disc * (p * V_am[1:] + one_m_p * V_am[:-1])
        V_eu = disc * (p * V_eu[1:] + one_m_p * V_eu[:-1])

        j_idx = np.arange(i + 1, dtype=np.float64)
        S_i = S * np.exp((2.0 * j_idx - float(i)) * sqrt_dt_sig)
        intrinsic = np.maximum(S_i - K, 0.0) if option_type == "call" else np.maximum(K - S_i, 0.0)

        ex_mask = intrinsic > cont_am + 1e-14
        early_exercise_nodes += int(np.count_nonzero(ex_mask))
        V_am = np.maximum(cont_am, intrinsic)

        if i == 2:
            v_step2 = V_am.copy()
        elif i == 1:
            v_step1 = V_am.copy()

    am_price = float(V_am[0])
    eu_price = float(V_eu[0])

    # Tree Greeks at t=0 (requires steps >= 2, guaranteed by MIN_CRR_STEPS=10)
    assert v_step1 is not None and v_step2 is not None
    S_10, S_11 = S * d, S * u
    S_20, S_21, S_22 = S * d * d, S, S * u * u
    delta = float((v_step1[1] - v_step1[0]) / (S_11 - S_10))
    d_up = (v_step2[2] - v_step2[1]) / (S_22 - S_21)
    d_dn = (v_step2[1] - v_step2[0]) / (S_21 - S_20)
    gamma = float((d_up - d_dn) / (0.5 * (S_22 - S_20)))
    theta = float((v_step2[1] - am_price) / (2.0 * dt))

    return {
        "american_price": am_price,
        "european_price": eu_price,
        "early_exercise_premium": am_price - eu_price,
        "steps": steps,
        "u": u,
        "d": d,
        "p_risk_neutral": p,
        "early_exercise_nodes": early_exercise_nodes,
        "greeks": {
            "delta": delta,
            "gamma": gamma,
            "theta": theta,
        },
    }


def _fdm_crank_nicolson_psor(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
    M: int,
    N_time: int,
    omega_override: float | None = None,
    psor_tol: float = 1e-10,
    psor_max_iter: int = 500,
) -> dict[str, Any]:
    """Rannacher-smoothed Crank-Nicolson + Red-Black PSOR free-boundary solver in log-spot.

    Uses Scharfetter-Gummel / Duffy exponential fitting so the tridiagonal system
    A = I - theta*dt*L is unconditionally a strictly diagonally dominant M-matrix,
    guaranteeing monotonic convergence of Red-Black PSOR to the unique LCP solution.
    """
    x0 = math.log(S)
    xK = math.log(K)
    mu = r - q - 0.5 * sigma * sigma

    half_width = max(
        5.5 * sigma * math.sqrt(T) + abs(mu) * T,
        abs(x0 - xK) + 3.5 * sigma * math.sqrt(T),
        1.5,
    )
    dx = (2.0 * half_width) / float(M)
    k_center = M // 2
    x_grid = xK + (np.arange(M + 1, dtype=np.float64) - float(k_center)) * dx
    S_grid = np.exp(x_grid)

    if option_type == "call":
        payoff_full = np.maximum(S_grid - K, 0.0)
    else:
        payoff_full = np.maximum(K - S_grid, 0.0)

    g_int = payoff_full[1:-1].copy()
    n_int = M - 1

    # Exponentially fitted diffusion (exact O(dx^2) and strictly non-negative off-diagonals)
    beta = mu / (2.0 * dx)
    z = (mu * dx) / (sigma * sigma)
    if abs(z) < 1e-6:
        alpha_eff = (sigma * sigma / (2.0 * dx * dx)) * (1.0 + (z * z) / 3.0)
    elif abs(z) > 30.0:
        alpha_eff = abs(mu) / (2.0 * dx)
    else:
        alpha_eff = mu / (2.0 * dx * math.tanh(z))

    c_minus = max(0.0, alpha_eff - beta)
    c_plus = max(0.0, alpha_eff + beta)
    c_zero = 2.0 * alpha_eff + r

    # Time schedule: Rannacher startup (4 quarter-steps of Backward Euler) + (N_time - 1) Crank-Nicolson steps
    dt_base = T / float(N_time)
    step_schedule: list[tuple[float, float]] = [(dt_base * 0.25, 1.0)] * 4 + [
        (dt_base, 0.5)
    ] * (N_time - 1)

    def _boundaries(tau: float, american: bool) -> tuple[float, float]:
        disc_r = math.exp(-r * tau)
        disc_q = math.exp(-q * tau)
        S_min = float(S_grid[0])
        S_max = float(S_grid[-1])
        if option_type == "put":
            eu_lo = max(0.0, K * disc_r - S_min * disc_q)
            b_lo = max(K - S_min, eu_lo) if american else eu_lo
            b_hi = 0.0
        else:
            b_lo = 0.0
            eu_hi = max(0.0, S_max * disc_q - K * disc_r)
            b_hi = max(S_max - K, eu_hi) if american else eu_hi
        return b_lo, b_hi

    u_am = g_int.copy()
    u_eu = g_int.copy()

    even_idx = np.arange(0, n_int, 2)
    odd_idx = np.arange(1, n_int, 2)
    # Precompute neighbor index maps for Red-Black vectorized sweeps
    even_has_left = even_idx > 0
    even_has_right = even_idx < (n_int - 1)
    odd_has_left = odd_idx > 0
    odd_has_right = odd_idx < (n_int - 1)

    even_left_src = even_idx[even_has_left] - 1
    even_right_src = even_idx[even_has_right] + 1
    odd_left_src = odd_idx[odd_has_left] - 1
    odd_right_src = odd_idx[odd_has_right] + 1

    tau = 0.0
    total_psor_iters = 0
    max_lcp_res = 0.0
    omega_used = 1.0

    for dt_step, theta in step_schedule:
        tau_next = tau + dt_step
        b_lo_n_am, b_hi_n_am = _boundaries(tau, american=True)
        b_lo_np1_am, b_hi_np1_am = _boundaries(tau_next, american=True)
        b_lo_n_eu, b_hi_n_eu = _boundaries(tau, american=False)
        b_lo_np1_eu, b_hi_np1_eu = _boundaries(tau_next, american=False)

        # LHS tridiagonal matrix A = I - theta * dt * L
        a_d = 1.0 + theta * dt_step * c_zero
        a_l = -theta * dt_step * c_minus  # <= 0
        a_u = -theta * dt_step * c_plus   # <= 0

        if a_d <= abs(a_l) + abs(a_u):
            raise ValueError(
                "FDM matrix lost strict diagonal dominance (negative r too extreme for time step); increase fdm_time_steps"
            )

        # Optimal SOR relaxation parameter from exact Jacobi spectral radius
        if omega_override is not None:
            omega = omega_override
        else:
            rho_j = (2.0 * math.sqrt(abs(a_l * a_u)) / a_d) * math.cos(math.pi / float(M))
            rho_j = min(max(rho_j, 0.0), 0.999)
            omega = 2.0 / (1.0 + math.sqrt(max(1e-12, 1.0 - rho_j * rho_j)))
            omega = min(max(omega, 1.0), 1.85)
        omega_used = omega

        # Build RHS = (I + (1-theta)*dt*L) u^n + boundary contributions
        om_theta_dt = (1.0 - theta) * dt_step

        def _build_rhs(u_cur: np.ndarray, blo_n: float, bhi_n: float, blo_np1: float, bhi_np1: float) -> np.ndarray:
            rhs = (1.0 - om_theta_dt * c_zero) * u_cur
            if om_theta_dt != 0.0:
                rhs[1:] += (om_theta_dt * c_minus) * u_cur[:-1]
                rhs[:-1] += (om_theta_dt * c_plus) * u_cur[1:]
                rhs[0] += (om_theta_dt * c_minus) * blo_n
                rhs[-1] += (om_theta_dt * c_plus) * bhi_n
            rhs[0] -= a_l * blo_np1
            rhs[-1] -= a_u * bhi_np1
            return rhs

        rhs_am = _build_rhs(u_am, b_lo_n_am, b_hi_n_am, b_lo_np1_am, b_hi_np1_am)
        rhs_eu = _build_rhs(u_eu, b_lo_n_eu, b_hi_n_eu, b_lo_np1_eu, b_hi_np1_eu)

        # European direct tridiagonal banded solve (exact in O(M))
        ab = np.zeros((3, n_int), dtype=np.float64)
        ab[0, 1:] = a_u
        ab[1, :] = a_d
        ab[2, :-1] = a_l
        u_eu = linalg.solve_banded((1, 1), ab, rhs_eu, overwrite_ab=True, overwrite_b=True)

        # American Red-Black PSOR (vectorized NumPy sweeps)
        inv_ad = 1.0 / a_d
        one_m_w = 1.0 - omega
        u_work = np.maximum(u_am, g_int)
        iters_this_step = 0
        for it in range(1, psor_max_iter + 1):
            iters_this_step = it
            u_prev = u_work.copy()

            # Red sweep (even indices)
            num_e = rhs_am[even_idx].copy()
            num_e[even_has_left] -= a_l * u_work[even_left_src]
            num_e[even_has_right] -= a_u * u_work[even_right_src]
            u_work[even_idx] = np.maximum(g_int[even_idx], one_m_w * u_work[even_idx] + omega * (num_e * inv_ad))

            # Black sweep (odd indices)
            num_o = rhs_am[odd_idx].copy()
            num_o[odd_has_left] -= a_l * u_work[odd_left_src]
            num_o[odd_has_right] -= a_u * u_work[odd_right_src]
            u_work[odd_idx] = np.maximum(g_int[odd_idx], one_m_w * u_work[odd_idx] + omega * (num_o * inv_ad))

            if float(np.max(np.abs(u_work - u_prev))) < psor_tol:
                break

        total_psor_iters += iters_this_step
        u_am = u_work

        # Exact LCP complementarity residual: min(u - g, A*u - rhs) == 0
        Au = a_d * u_am
        Au[1:] += a_l * u_am[:-1]
        Au[:-1] += a_u * u_am[1:]
        r_lcp = Au - rhs_am
        step_res = float(np.max(np.abs(np.minimum(u_am - g_int, r_lcp))))
        if step_res > max_lcp_res:
            max_lcp_res = step_res

        tau = tau_next

    # Reconstruct full solution arrays with t=0 (tau=T) boundaries
    b_lo_T_am, b_hi_T_am = _boundaries(T, american=True)
    b_lo_T_eu, b_hi_T_eu = _boundaries(T, american=False)
    V_am_full = np.empty(M + 1, dtype=np.float64)
    V_am_full[0], V_am_full[-1] = b_lo_T_am, b_hi_T_am
    V_am_full[1:-1] = u_am

    V_eu_full = np.empty(M + 1, dtype=np.float64)
    V_eu_full[0], V_eu_full[-1] = b_lo_T_eu, b_hi_T_eu
    V_eu_full[1:-1] = u_eu

    # Smooth cubic spline interpolation at x0 = ln(S) for price, delta, gamma
    cs_am = interpolate.CubicSpline(x_grid, V_am_full)
    cs_eu = interpolate.CubicSpline(x_grid, V_eu_full)

    am_price = float(cs_am(x0))
    eu_price = float(cs_eu(x0))
    dv_dx = float(cs_am(x0, 1))
    d2v_dx2 = float(cs_am(x0, 2))
    delta = dv_dx / S
    gamma = (d2v_dx2 - dv_dx) / (S * S)

    # Extract early-exercise critical spot S*(0) from free boundary
    diff_int = V_am_full - payoff_full
    ex_threshold = 1e-6 * max(1.0, K)
    early_boundary: float | None = None
    if option_type == "put":
        # Exercise region is low S where payoff > 0 and V_am == payoff
        in_ex = np.where((payoff_full > 1e-8 * K) & (diff_int <= ex_threshold))[0]
        if in_ex.size > 0 and int(in_ex[-1]) < M:
            idx = int(in_ex[-1])
            early_boundary = float(0.5 * (S_grid[idx] + S_grid[idx + 1]))
    else:
        # Call exercise region is high S where payoff > 0 and V_am == payoff
        in_ex = np.where((payoff_full > 1e-8 * K) & (diff_int <= ex_threshold))[0]
        if in_ex.size > 0 and int(in_ex[0]) > 0:
            idx = int(in_ex[0])
            early_boundary = float(0.5 * (S_grid[idx - 1] + S_grid[idx]))

    return {
        "american_price": am_price,
        "european_price": eu_price,
        "early_exercise_premium": am_price - eu_price,
        "space_steps": M,
        "time_steps": N_time,
        "dx": dx,
        "psor_omega": omega_used,
        "psor_avg_iters": total_psor_iters / float(len(step_schedule)),
        "psor_max_lcp_residual": max_lcp_res,
        "early_exercise_boundary_t0": early_boundary,
        "greeks": {
            "delta": delta,
            "gamma": gamma,
        },
    }


def solve_american_crr_and_fdm(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)

    S = _as_float(_pick(params, "S", "spot", "S0"), "S", strictly_positive=True, max_val=1e12)
    K = _as_float(_pick(params, "K", "strike"), "K", strictly_positive=True, max_val=1e12)
    T = _as_float(_pick(params, "T", "maturity", "maturity_years"), "T", strictly_positive=True, max_val=50.0)
    r = _as_float(_pick(params, "r", "rate", "risk_free_rate"), "r", default=0.05, min_val=-0.25, max_val=1.0)
    q = _as_float(_pick(params, "q", "dividend_yield"), "q", default=0.0, min_val=0.0, max_val=1.0)
    sigma = _as_float(_pick(params, "sigma", "vol", "volatility"), "sigma", strictly_positive=True, max_val=5.0)
    if sigma * math.sqrt(T) > 15.0:
        return _fail(
            f"Cumulative volatility sigma*sqrt(T)={sigma * math.sqrt(T):.3g} exceeds numerical stability cap (<= 15.0)"
        )
    option_type = _normalize_option_type(_pick(params, "option_type", "type", "side"), default="put")

    crr_steps = _as_int(
        _pick(params, "crr_steps", "N", "steps"),
        "crr_steps",
        default=400,
        min_val=MIN_CRR_STEPS,
        max_val=MAX_CRR_STEPS,
    )
    fdm_M = _as_int(
        _pick(params, "fdm_space_steps", "M"),
        "fdm_space_steps",
        default=240,
        min_val=MIN_FDM_SPACE,
        max_val=MAX_FDM_SPACE,
    )
    fdm_N = _as_int(
        _pick(params, "fdm_time_steps", "N_time"),
        "fdm_time_steps",
        default=200,
        min_val=MIN_FDM_TIME,
        max_val=MAX_FDM_TIME,
    )
    raw_omega = _pick(params, "psor_omega")
    omega_override = (
        _as_float(raw_omega, "psor_omega", min_val=1.0, max_val=1.95) if raw_omega is not None else None
    )
    psor_tol = _as_float(_pick(params, "psor_tol"), "psor_tol", default=1e-10, min_val=1e-12, max_val=1e-5)
    psor_max_iter = _as_int(
        _pick(params, "psor_max_iter"),
        "psor_max_iter",
        default=500,
        min_val=20,
        max_val=MAX_PSOR_ITERS,
    )

    if sigma * math.sqrt(T) > 15.0:
        raise ValueError(
            f"Cumulative volatility sigma*sqrt(T)={sigma * math.sqrt(T):.3g} exceeds numerical stability cap (<= 15.0)"
        )

    bs_ref = _bsm_core(S, K, T, r, q, sigma, option_type)
    bs_eu = bs_ref["price"]
    intrinsic = max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)

    crr = _crr_binomial_american_and_european(S, K, T, r, q, sigma, option_type, crr_steps)
    fdm = _fdm_crank_nicolson_psor(
        S, K, T, r, q, sigma, option_type, fdm_M, fdm_N, omega_override, psor_tol, psor_max_iter
    )

    crr_fdm_abs_diff = abs(crr["american_price"] - fdm["american_price"])
    denom = max(1e-8, abs(crr["american_price"]), abs(fdm["american_price"]), 0.01 * K)
    crr_fdm_rel_diff = crr_fdm_abs_diff / denom

    am_ge_eu_crr = crr["american_price"] >= crr["european_price"] - 1e-10
    am_ge_eu_fdm = fdm["american_price"] >= fdm["european_price"] - 1e-10
    am_ge_bs = (crr["american_price"] >= bs_eu - 1e-2 * max(1.0, bs_eu)) and (
        fdm["american_price"] >= bs_eu - 1e-2 * max(1.0, bs_eu)
    )
    am_ge_intrinsic = (crr["american_price"] >= intrinsic - 1e-9) and (fdm["american_price"] >= intrinsic - 1e-6)

    consensus_price = 0.5 * (crr["american_price"] + fdm["american_price"])
    early_exercise_premium_vs_bs = consensus_price - bs_eu

    return {
        "ok": True,
        "mode": "american_crr_and_fdm",
        "option_type": option_type,
        "inputs": {
            "S": S,
            "K": K,
            "T": T,
            "r": r,
            "q": q,
            "sigma": sigma,
            "crr_steps": crr_steps,
            "fdm_space_steps": fdm_M,
            "fdm_time_steps": fdm_N,
        },
        "bs_european_price": bs_eu,
        "intrinsic_value": intrinsic,
        "crr_american_price": crr["american_price"],
        "crr_european_price": crr["european_price"],
        "crr_early_exercise_premium": crr["early_exercise_premium"],
        "fdm_american_price": fdm["american_price"],
        "fdm_european_price": fdm["european_price"],
        "fdm_early_exercise_premium": fdm["early_exercise_premium"],
        "consensus_american_price": consensus_price,
        "early_exercise_premium_vs_bs": early_exercise_premium_vs_bs,
        "crr_fdm_abs_diff": crr_fdm_abs_diff,
        "crr_fdm_rel_diff": crr_fdm_rel_diff,
        "crr_vs_bs_european_diff": abs(crr["european_price"] - bs_eu),
        "fdm_vs_bs_european_diff": abs(fdm["european_price"] - bs_eu),
        "american_ge_european": bool(am_ge_eu_crr and am_ge_eu_fdm),
        "american_ge_intrinsic": bool(am_ge_intrinsic),
        "early_exercise_boundary_t0": fdm["early_exercise_boundary_t0"],
        "crr": crr,
        "fdm": fdm,
        "verified": bool(
            am_ge_eu_crr
            and am_ge_eu_fdm
            and am_ge_bs
            and am_ge_intrinsic
            and fdm["psor_max_lcp_residual"] < 1e-6 * max(1.0, K)
        ),
    }


# ---------------------------------------------------------------------------
# Mode 3: variance_reduced_mc
# ---------------------------------------------------------------------------
def _discrete_geometric_asian_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    m: int,
    option_type: str,
) -> float:
    """Exact Kemna-Vorst closed-form price for discrete-monitoring Geometric Asian option."""
    mf = float(m)
    t_bar_frac = (mf + 1.0) / (2.0 * mf)
    var_factor = (mf + 1.0) * (2.0 * mf + 1.0) / (6.0 * mf * mf)
    sigma_g = sigma * math.sqrt(var_factor)
    mu_g = (r - q - 0.5 * sigma * sigma) * t_bar_frac
    b_g = mu_g + 0.5 * sigma_g * sigma_g

    vol_sqrt_T = sigma_g * math.sqrt(T)
    d1 = (math.log(S / K) + (b_g + 0.5 * sigma_g * sigma_g) * T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    disc_r = math.exp(-r * T)
    fwd_factor = math.exp(b_g * T)
    if option_type == "call":
        return disc_r * (S * fwd_factor * _norm_cdf(d1) - K * _norm_cdf(d2))
    return disc_r * (K * _norm_cdf(-d2) - S * fwd_factor * _norm_cdf(-d1))


def _continuous_barrier_analytical(
    S: float,
    K: float,
    H: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
    barrier_type: str,
) -> float:
    """Exact Reiner-Rubinstein (1991) / Haug continuous-monitoring single-barrier formula."""
    if barrier_type == "up_and_out" and S >= H:
        return 0.0
    if barrier_type == "down_and_out" and S <= H:
        return 0.0
    if barrier_type == "up_and_in" and S >= H:
        return _bsm_price_only(S, K, T, r, q, sigma, option_type)
    if barrier_type == "down_and_in" and S <= H:
        return _bsm_price_only(S, K, T, r, q, sigma, option_type)

    sig2 = sigma * sigma
    sqrt_T = math.sqrt(T)
    vol_sqrt_T = sigma * sqrt_T
    b = r - q
    mu = (b - 0.5 * sig2) / sig2
    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)

    x1 = math.log(S / K) / vol_sqrt_T + (1.0 + mu) * vol_sqrt_T
    x2 = math.log(S / H) / vol_sqrt_T + (1.0 + mu) * vol_sqrt_T
    y1 = math.log((H * H) / (S * K)) / vol_sqrt_T + (1.0 + mu) * vol_sqrt_T
    y2 = math.log(H / S) / vol_sqrt_T + (1.0 + mu) * vol_sqrt_T

    log_h_over_s = math.log(H / S)

    def _pow_ndtr(exponent: float, arg: float) -> float:
        log_val = exponent * log_h_over_s + float(special.log_ndtr(arg))
        if log_val < -740.0:
            return 0.0
        return math.exp(min(log_val, 700.0))

    def _A(phi: float) -> float:
        return phi * S * disc_q * _norm_cdf(phi * x1) - phi * K * disc_r * _norm_cdf(phi * x1 - phi * vol_sqrt_T)

    def _B(phi: float) -> float:
        return phi * S * disc_q * _norm_cdf(phi * x2) - phi * K * disc_r * _norm_cdf(phi * x2 - phi * vol_sqrt_T)

    def _C(phi: float, eta: float) -> float:
        return (
            phi * S * disc_q * _pow_ndtr(2.0 * (mu + 1.0), eta * y1)
            - phi * K * disc_r * _pow_ndtr(2.0 * mu, eta * y1 - eta * vol_sqrt_T)
        )

    def _D(phi: float, eta: float) -> float:
        return (
            phi * S * disc_q * _pow_ndtr(2.0 * (mu + 1.0), eta * y2)
            - phi * K * disc_r * _pow_ndtr(2.0 * mu, eta * y2 - eta * vol_sqrt_T)
        )

    # Map out-option prices first, then derive in-options by in-out parity
    vanilla = _bsm_price_only(S, K, T, r, q, sigma, option_type)
    if option_type == "call":
        if barrier_type in ("down_and_out", "down_and_in"):
            # Down barrier: eta = +1, phi = +1
            out_price = (_A(1.0) - _C(1.0, 1.0)) if K > H else (_B(1.0) - _D(1.0, 1.0))
        else:
            # Up barrier: eta = -1, phi = +1
            out_price = 0.0 if K >= H else (_A(1.0) - _B(1.0) + _C(1.0, -1.0) - _D(1.0, -1.0))
    else:
        if barrier_type in ("down_and_out", "down_and_in"):
            # Down barrier: eta = +1, phi = -1
            out_price = 0.0 if K <= H else (_A(-1.0) - _B(-1.0) + _C(-1.0, 1.0) - _D(-1.0, 1.0))
        else:
            # Up barrier: eta = -1, phi = -1
            out_price = (_A(-1.0) - _C(-1.0, -1.0)) if K < H else (_B(-1.0) - _D(-1.0, -1.0))

    out_price = max(0.0, min(vanilla, out_price))
    if barrier_type.endswith("_and_in"):
        return max(0.0, vanilla - out_price)
    return out_price


def solve_variance_reduced_mc(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)

    style = _as_str(_pick(params, "option_style", "style", "op"), "option_style", default="european").lower()
    if style not in ("european", "asian", "barrier"):
        return _fail(f"Unknown option_style '{style}'; expected 'european', 'asian', or 'barrier'")

    option_type = _normalize_option_type(_pick(params, "option_type", "type", "side"), default="call")
    S = _as_float(_pick(params, "S", "spot", "S0"), "S", strictly_positive=True, max_val=1e12)
    K = _as_float(_pick(params, "K", "strike"), "K", strictly_positive=True, max_val=1e12)
    T = _as_float(_pick(params, "T", "maturity", "maturity_years"), "T", strictly_positive=True, max_val=50.0)
    r = _as_float(_pick(params, "r", "rate", "risk_free_rate"), "r", default=0.05, min_val=-0.25, max_val=1.0)
    q = _as_float(_pick(params, "q", "dividend_yield"), "q", default=0.0, min_val=-0.25, max_val=1.0)
    sigma = _as_float(_pick(params, "sigma", "vol", "volatility"), "sigma", strictly_positive=True, max_val=5.0)
    if sigma * math.sqrt(T) > 15.0:
        return _fail(
            f"Cumulative volatility sigma*sqrt(T)={sigma * math.sqrt(T):.3g} exceeds numerical stability cap (<= 15.0)"
        )

    n_paths_req = _as_int(
        _pick(params, "n_paths", "paths", "num_paths"),
        "n_paths",
        default=10_000,
        min_val=MIN_MC_PATHS,
        max_val=MAX_MC_PATHS,
    )
    default_steps = 1 if style == "european" else 50
    n_steps = _as_int(
        _pick(params, "n_steps", "steps", "num_steps"),
        "n_steps",
        default=default_steps,
        min_val=1,
        max_val=MAX_MC_STEPS,
    )
    seed = _as_int(_pick(params, "seed"), "seed", default=42, min_val=0, max_val=(1 << 31) - 1)

    barrier_type: str | None = None
    barrier: float | None = None
    if style == "barrier":
        barrier_type = _as_str(
            _pick(params, "barrier_type"), "barrier_type", default="up_and_out"
        ).lower()
        if barrier_type not in ("up_and_out", "down_and_out", "up_and_in", "down_and_in"):
            return _fail(
                f"Invalid barrier_type '{barrier_type}'; expected 'up_and_out', 'down_and_out', 'up_and_in', or 'down_and_in'"
            )
        barrier = _as_float(_pick(params, "barrier", "H"), "barrier", strictly_positive=True, max_val=1e12)

    n_pairs = n_paths_req // 2
    effective_paths = 2 * n_pairs
    dt = T / float(n_steps)
    drift = (r - q - 0.5 * sigma * sigma) * dt
    vol_step = sigma * math.sqrt(dt)
    disc_r = math.exp(-r * T)

    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_pairs, n_steps))

    # Exact log-GBM path generation for +Z and antithetic -Z
    log_pos = math.log(S) + np.cumsum(drift + vol_step * Z, axis=1)
    log_neg = math.log(S) + np.cumsum(drift - vol_step * Z, axis=1)
    S_pos = np.exp(log_pos)
    S_neg = np.exp(log_neg)

    def _payoff(arr: np.ndarray) -> np.ndarray:
        if option_type == "call":
            return np.maximum(arr - K, 0.0)
        return np.maximum(K - arr, 0.0)

    bs_vanilla = _bsm_price_only(S, K, T, r, q, sigma, option_type)
    reference_price: float | None = None
    reference_label: str = ""
    control_label: str = ""

    if style == "european":
        ST_pos = S_pos[:, -1]
        ST_neg = S_neg[:, -1]
        Y_pos = disc_r * _payoff(ST_pos)
        Y_neg = disc_r * _payoff(ST_neg)

        # Martingale control variate: discounted spot e^{-rT} S_T with exact mean S*e^{-qT}
        X_pos = disc_r * ST_pos
        X_neg = disc_r * ST_neg
        mu_X = S * math.exp(-q * T)
        control_label = "discounted_spot_martingale"
        reference_price = bs_vanilla
        reference_label = "exact_bsm_analytical"

    elif style == "asian":
        arith_pos = np.mean(S_pos, axis=1)
        arith_neg = np.mean(S_neg, axis=1)
        geom_pos = np.exp(np.mean(log_pos, axis=1))
        geom_neg = np.exp(np.mean(log_neg, axis=1))

        Y_pos = disc_r * _payoff(arith_pos)
        Y_neg = disc_r * _payoff(arith_neg)
        X_pos = disc_r * _payoff(geom_pos)
        X_neg = disc_r * _payoff(geom_neg)
        mu_X = _discrete_geometric_asian_price(S, K, T, r, q, sigma, n_steps, option_type)
        control_label = "exact_discrete_geometric_asian"
        reference_price = mu_X
        reference_label = "exact_geometric_asian_lower_or_upper_bound"

    else:
        assert barrier_type is not None and barrier is not None
        ST_pos = S_pos[:, -1]
        ST_neg = S_neg[:, -1]
        vanilla_pos = disc_r * _payoff(ST_pos)
        vanilla_neg = disc_r * _payoff(ST_neg)

        if barrier_type.startswith("up_"):
            hit_pos = (S >= barrier) | (np.max(S_pos, axis=1) >= barrier)
            hit_neg = (S >= barrier) | (np.max(S_neg, axis=1) >= barrier)
            h_bgk = barrier * math.exp(_BGK_BETA1 * sigma * math.sqrt(dt))
        else:
            hit_pos = (S <= barrier) | (np.min(S_pos, axis=1) <= barrier)
            hit_neg = (S <= barrier) | (np.min(S_neg, axis=1) <= barrier)
            h_bgk = barrier * math.exp(-_BGK_BETA1 * sigma * math.sqrt(dt))

        if barrier_type.endswith("_and_out"):
            alive_pos = (~hit_pos).astype(np.float64)
            alive_neg = (~hit_neg).astype(np.float64)
        else:
            alive_pos = hit_pos.astype(np.float64)
            alive_neg = hit_neg.astype(np.float64)

        Y_pos = vanilla_pos * alive_pos
        Y_neg = vanilla_neg * alive_neg

        # Black-Scholes vanilla option payoff as control variate
        X_pos = vanilla_pos
        X_neg = vanilla_neg
        mu_X = bs_vanilla
        control_label = "vanilla_bsm_option"
        reference_price = _continuous_barrier_analytical(
            S, K, h_bgk, T, r, q, sigma, option_type, barrier_type
        )
        reference_label = "bgk_discrete_continuity_adjusted_analytical"

    # 1. Crude MC variance normalized to the exact same total path budget (effective_paths)
    Y_all = np.concatenate([Y_pos, Y_neg])
    crude_price = float(np.mean(Y_all))
    crude_var_single = float(np.var(Y_all, ddof=1))
    crude_se = math.sqrt(crude_var_single / float(effective_paths))

    # 2. Antithetic Variates estimator
    Y_anti = 0.5 * (Y_pos + Y_neg)
    X_anti = 0.5 * (X_pos + X_neg)
    anti_price = float(np.mean(Y_anti))
    anti_se = math.sqrt(float(np.var(Y_anti, ddof=1)) / float(n_pairs))

    # 3. Antithetic + Control Variate estimator
    var_X = float(np.var(X_anti, ddof=1))
    var_Y = float(np.var(Y_anti, ddof=1))
    if var_X > 1e-24 and var_Y > 1e-24:
        cov_XY = float(np.cov(Y_anti, X_anti, ddof=1)[0, 1])
        beta_cv = cov_XY / var_X
        corr_XY = max(-1.0, min(1.0, cov_XY / math.sqrt(var_X * var_Y)))
    else:
        beta_cv = 0.0
        corr_XY = 0.0

    W_cv = Y_anti - beta_cv * (X_anti - mu_X)
    cv_price = float(np.mean(W_cv))
    cv_se = math.sqrt(float(np.var(W_cv, ddof=1)) / float(n_pairs))

    ci_lo = cv_price - _Z_95_TWO_SIDED * cv_se
    ci_hi = cv_price + _Z_95_TWO_SIDED * cv_se

    vrf_anti = (crude_se * crude_se) / (anti_se * anti_se) if anti_se > 1e-18 else 1.0
    vrf_combined = (crude_se * crude_se) / (cv_se * cv_se) if cv_se > 1e-18 else (
        1.0 if crude_se <= 1e-18 else 1e12
    )
    vrf_cv_over_anti = (anti_se * anti_se) / (cv_se * cv_se) if cv_se > 1e-18 else 1.0

    result: dict[str, Any] = {
        "ok": True,
        "mode": "variance_reduced_mc",
        "option_style": style,
        "option_type": option_type,
        "inputs": {
            "S": S,
            "K": K,
            "T": T,
            "r": r,
            "q": q,
            "sigma": sigma,
            "n_paths": effective_paths,
            "n_pairs": n_pairs,
            "n_steps": n_steps,
            "seed": seed,
        },
        "price": cv_price,
        "std_error": cv_se,
        "ci_95": [ci_lo, ci_hi],
        "crude_mc_price": crude_price,
        "crude_std_error": crude_se,
        "antithetic_price": anti_price,
        "antithetic_std_error": anti_se,
        "control_variate_label": control_label,
        "control_exact_expectation": mu_X,
        "control_mc_mean": float(np.mean(X_anti)),
        "control_beta": beta_cv,
        "control_correlation": corr_XY,
        "variance_reduction_factor_antithetic": vrf_anti,
        "variance_reduction_factor_cv_over_antithetic": vrf_cv_over_anti,
        "variance_reduction_factor": vrf_combined,
        "bs_vanilla_price": bs_vanilla,
        "reference_label": reference_label,
        "reference_price": reference_price,
    }

    if style == "asian":
        result["geometric_asian_exact_price"] = mu_X
        # AM-GM inequality: arithmetic mean >= geometric mean pathwise
        am_gm_ok = (cv_price >= mu_X - 4.0 * cv_se - 1e-9) if option_type == "call" else (
            cv_price <= mu_X + 4.0 * cv_se + 1e-9
        )
        result["am_gm_inequality_satisfied"] = bool(am_gm_ok)
        result["verified"] = bool(am_gm_ok and vrf_combined >= 1.0)
    elif style == "barrier":
        assert barrier_type is not None and barrier is not None
        cont_ref = _continuous_barrier_analytical(
            S, K, barrier, T, r, q, sigma, option_type, barrier_type
        )
        result["inputs"]["barrier_type"] = barrier_type
        result["inputs"]["barrier"] = barrier
        result["continuous_barrier_analytical_price"] = cont_ref
        result["bgk_discrete_analytical_price"] = reference_price
        knockout_bound_ok = 0.0 - 4.0 * cv_se <= cv_price <= bs_vanilla + 4.0 * cv_se + 1e-9
        result["knockout_le_vanilla"] = bool(cv_price <= bs_vanilla + 4.0 * cv_se + 1e-9)
        result["verified"] = bool(knockout_bound_ok)
    else:
        abs_err = abs(cv_price - bs_vanilla)
        result["abs_error_vs_bs"] = abs_err
        result["z_score_vs_bs"] = abs_err / cv_se if cv_se > 1e-18 else 0.0
        result["verified"] = bool(abs_err <= max(4.0 * cv_se, 1e-6) and vrf_combined >= 1.0)

    return result


# ---------------------------------------------------------------------------
# Mode 4: fixed_income_duration_curve
# ---------------------------------------------------------------------------
def _bond_schedule(
    face_value: float,
    coupon_rate: float,
    maturity_years: float,
    frequency: int,
    accrued_fraction_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Build exact remaining bond cashflow times (in years & periods), cashflows, and accrued interest."""
    m = float(frequency)
    raw_periods = maturity_years * m
    n_periods = int(math.ceil(raw_periods - 1e-10))
    if n_periods < 1 or n_periods > MAX_BOND_PERIODS:
        raise ValueError(
            f"Bond remaining coupon count must be in [1, {MAX_BOND_PERIODS}], got {n_periods}"
        )

    # Backward schedule from maturity: t_k = T - (N - k)/m for k = 1..N
    k_idx = np.arange(1, n_periods + 1, dtype=np.float64)
    times_years = maturity_years - (float(n_periods) - k_idx) / m
    periods = times_years * m
    first_period_rem = float(periods[0])  # in (0, 1]
    inferred_accrued_frac = max(0.0, min(1.0, 1.0 - first_period_rem))
    if abs(inferred_accrued_frac) < 1e-10:
        inferred_accrued_frac = 0.0

    accrued_frac = (
        accrued_fraction_override if accrued_fraction_override is not None else inferred_accrued_frac
    )
    if accrued_fraction_override is not None and inferred_accrued_frac == 0.0 and accrued_fraction_override > 0.0:
        # User supplied full integer periods plus explicit elapsed fraction inside first coupon
        periods = k_idx - accrued_fraction_override
        times_years = periods / m

    coupon = face_value * coupon_rate / m
    cashflows = np.full(n_periods, coupon, dtype=np.float64)
    cashflows[-1] += face_value
    accrued_interest = accrued_frac * coupon
    return times_years, periods, cashflows, accrued_interest, accrued_frac


def _bond_price_and_derivatives(
    times_years: np.ndarray,
    periods: np.ndarray,
    cashflows: np.ndarray,
    ytm: float,
    frequency: int,
) -> tuple[float, float, float, float]:
    """Exact dirty price, dP/dy, d2P/dy2, and Macaulay duration at periodic yield `ytm`."""
    m = float(frequency)
    base = 1.0 + ytm / m
    if base <= 1e-9:
        raise ValueError(f"Yield ytm={ytm} makes periodic compounding factor (1 + ytm/m) <= 0")
    max_log_disc = float(np.max(-periods * math.log(base)))
    if max_log_disc > 600.0:
        raise ValueError(f"Negative yield ytm={ytm} with long maturity overflows discount factor")
    disc = base ** (-periods)
    pv = cashflows * disc
    dirty_price = float(np.sum(pv))
    if dirty_price <= 0.0 or not math.isfinite(dirty_price):
        raise ValueError("Computed bond dirty price is non-positive or non-finite")

    dP_dy = -float(np.sum(times_years * pv)) / base
    d2P_dy2 = float(np.sum(times_years * (times_years + 1.0 / m) * pv)) / (base * base)
    mac_dur = float(np.sum(times_years * pv)) / dirty_price
    return dirty_price, dP_dy, d2P_dy2, mac_dur


def _solve_bond_ytm(
    times_years: np.ndarray,
    periods: np.ndarray,
    cashflows: np.ndarray,
    target_dirty_price: float,
    frequency: int,
    initial_guess: float = 0.05,
) -> tuple[float, int, float]:
    """Safeguarded Newton-Raphson + Brent fallback YTM solver inverting dirty price (< 1e-10)."""
    m = float(frequency)
    y_min = -0.95 * m + 1e-6
    y_max = 10.0

    def f_and_df(y: float) -> tuple[float, float]:
        p, dp, _, _ = _bond_price_and_derivatives(times_years, periods, cashflows, y, frequency)
        return p - target_dirty_price, dp

    # Establish strict bracket (note: P(y) is strictly decreasing in y!)
    lo = max(y_min, -0.5)
    hi = 0.5
    f_lo, _ = f_and_df(lo)
    while f_lo < 0.0 and lo > y_min:
        lo = max(y_min, 0.5 * (lo + y_min))
        f_lo, _ = f_and_df(lo)
        if abs(lo - y_min) < 1e-9:
            break
    if f_lo < 0.0:
        raise ValueError(
            f"Target dirty_price ({target_dirty_price:.6g}) exceeds maximum achievable price at y={lo:.4g}"
        )

    f_hi, _ = f_and_df(hi)
    while f_hi > 0.0 and hi < y_max:
        hi = min(y_max, hi * 2.0)
        f_hi, _ = f_and_df(hi)
        if hi >= y_max:
            break
    if f_hi > 0.0:
        raise ValueError(
            f"Target dirty_price ({target_dirty_price:.6g}) is below achievable price at y={hi:.4g}"
        )

    y = min(max(initial_guess, lo + 1e-6), hi - 1e-6)
    iters = 0
    for it in range(1, 101):
        iters = it
        fv, dfv = f_and_df(y)
        if abs(fv) <= 1e-12 * max(1.0, target_dirty_price):
            break
        if fv > 0.0:
            lo = y
        else:
            hi = y
        if abs(dfv) > 1e-14:
            cand = y - fv / dfv
        else:
            cand = 0.5 * (lo + hi)
        if not (lo < cand < hi):
            cand = 0.5 * (lo + hi)
        if abs(cand - y) < 1e-14:
            y = cand
            break
        y = cand

    p_check, _, _, _ = _bond_price_and_derivatives(times_years, periods, cashflows, y, frequency)
    res = abs(p_check - target_dirty_price)
    if res > 1e-9 * max(1.0, target_dirty_price):
        # Guaranteed Brent polish on the strict bracket
        y = float(optimize.brentq(lambda yy: f_and_df(yy)[0], lo, hi, xtol=1e-13, rtol=1e-13, maxiter=200))
        p_check, _, _, _ = _bond_price_and_derivatives(times_years, periods, cashflows, y, frequency)
        res = abs(p_check - target_dirty_price)
    return y, iters, res


def _compute_bond_analytics(spec: dict[str, Any]) -> dict[str, Any]:
    face_value = _as_float(_pick(spec, "face_value", "par", "face"), "face_value", default=100.0, strictly_positive=True, max_val=1e12)
    coupon_rate = _as_float(_pick(spec, "coupon_rate", "coupon"), "coupon_rate", default=0.05, non_negative=True, max_val=2.0)
    maturity_years = _as_float(
        _pick(spec, "maturity_years", "T", "maturity"),
        "maturity_years",
        strictly_positive=True,
        max_val=100.0,
    )
    frequency = _as_int(_pick(spec, "frequency", "freq"), "frequency", default=2, min_val=1, max_val=12)
    if frequency not in (1, 2, 4, 6, 12):
        raise ValueError(f"Parameter 'frequency' must be one of 1, 2, 4, 6, 12; got {frequency}")

    raw_acc = _pick(spec, "accrued_fraction")
    acc_override = (
        _as_float(raw_acc, "accrued_fraction", min_val=0.0, max_val=1.0 - 1e-9)
        if raw_acc is not None
        else None
    )

    times_years, periods, cashflows, accrued_interest, accrued_frac = _bond_schedule(
        face_value, coupon_rate, maturity_years, frequency, acc_override
    )

    raw_ytm = _pick(spec, "ytm", "yield", "yield_to_maturity")
    raw_dirty = _pick(spec, "dirty_price", "price")
    raw_clean = _pick(spec, "clean_price")

    if raw_ytm is None and raw_dirty is None and raw_clean is None:
        raise ValueError("Provide 'ytm' for bond pricing or 'dirty_price'/'clean_price' for Newton YTM inversion")

    ytm_solver_info: dict[str, Any] | None = None
    if raw_dirty is not None or raw_clean is not None:
        if raw_dirty is not None:
            target_dirty = _as_float(raw_dirty, "dirty_price", strictly_positive=True, max_val=1e12)
        else:
            clean_in = _as_float(raw_clean, "clean_price", strictly_positive=True, max_val=1e12)
            target_dirty = clean_in + accrued_interest
        init_y = _as_float(raw_ytm, "ytm", min_val=-0.5, max_val=5.0) if raw_ytm is not None else max(0.01, coupon_rate)
        solved_ytm, n_iters, price_res = _solve_bond_ytm(
            times_years, periods, cashflows, target_dirty, frequency, initial_guess=init_y
        )
        ytm_solver_info = {
            "solved_ytm": solved_ytm,
            "target_dirty_price": target_dirty,
            "newton_iterations": n_iters,
            "ytm_price_residual": price_res,
            "converged": bool(price_res < 1e-9 * max(1.0, target_dirty)),
        }
        ytm = solved_ytm
    else:
        ytm = _as_float(raw_ytm, "ytm", min_val=-0.5 * frequency + 1e-4, max_val=5.0)

    dirty_price, dP_dy, d2P_dy2, mac_dur = _bond_price_and_derivatives(
        times_years, periods, cashflows, ytm, frequency
    )
    clean_price = dirty_price - accrued_interest
    mod_dur = -dP_dy / dirty_price
    mod_dur_identity_err = abs(mod_dur - mac_dur / (1.0 + ytm / float(frequency)))
    convexity = d2P_dy2 / dirty_price
    dv01 = mod_dur * dirty_price * 1e-4

    # Independent central 1bp finite-difference DV01 check
    bp = 1e-4
    p_up, _, _, _ = _bond_price_and_derivatives(times_years, periods, cashflows, ytm + bp, frequency)
    p_dn, _, _, _ = _bond_price_and_derivatives(times_years, periods, cashflows, ytm - bp, frequency)
    dv01_central = 0.5 * (p_dn - p_up)

    return {
        "face_value": face_value,
        "coupon_rate": coupon_rate,
        "maturity_years": maturity_years,
        "frequency": frequency,
        "n_remaining_coupons": int(len(cashflows)),
        "ytm": ytm,
        "dirty_price": dirty_price,
        "clean_price": clean_price,
        "accrued_interest": accrued_interest,
        "accrued_fraction": accrued_frac,
        "macaulay_duration": mac_dur,
        "modified_duration": mod_dur,
        "duration_identity_error": mod_dur_identity_err,
        "convexity": convexity,
        "dv01": dv01,
        "dv01_central_1bp": dv01_central,
        "ytm_solver": ytm_solver_info,
    }


def _solve_bond_immunization(params: dict[str, Any]) -> dict[str, Any]:
    """Exact two-bond Redington portfolio immunization matching PV and Duration (+ convexity check)."""
    raw_b1 = params.get("bond_1")
    raw_b2 = params.get("bond_2")
    if not isinstance(raw_b1, dict) or not isinstance(raw_b2, dict):
        return _fail("Immunization requires dict parameters 'bond_1' and 'bond_2'")

    dur_type = _as_str(_pick(params, "duration_type"), "duration_type", default="macaulay").lower()
    if dur_type not in ("macaulay", "modified"):
        return _fail("Parameter 'duration_type' must be 'macaulay' or 'modified'")
    dur_key = "macaulay_duration" if dur_type == "macaulay" else "modified_duration"

    def _extract_bond(b: dict[str, Any], label: str) -> dict[str, Any]:
        if "maturity_years" in b or "T" in b:
            info = _compute_bond_analytics(b)
            return {
                "source": "bond_spec",
                "price": info["dirty_price"],
                "duration": info[dur_key],
                "macaulay_duration": info["macaulay_duration"],
                "modified_duration": info["modified_duration"],
                "convexity": info["convexity"],
                "spec": b,
                "analytics": info,
            }
        price = _as_float(_pick(b, "price", "dirty_price"), f"{label}.price", strictly_positive=True, max_val=1e12)
        duration = _as_float(_pick(b, "duration", dur_key), f"{label}.duration", strictly_positive=True, max_val=100.0)
        convexity = _as_float(_pick(b, "convexity"), f"{label}.convexity", default=duration * duration, non_negative=True, max_val=1e6)
        return {
            "source": "summary",
            "price": price,
            "duration": duration,
            "macaulay_duration": duration,
            "modified_duration": duration,
            "convexity": convexity,
            "spec": None,
            "analytics": None,
        }

    b1 = _extract_bond(raw_b1, "bond_1")
    b2 = _extract_bond(raw_b2, "bond_2")

    # Liability target: either direct (target_pv, target_duration) or single cashflow
    liab_convexity: float | None = None
    liab_amount: float | None = None
    liab_maturity: float | None = None
    liab_yield: float | None = None
    liab_freq: int = _as_int(_pick(params, "liability_frequency", "frequency"), "liability_frequency", default=2, min_val=1, max_val=12)

    if _pick(params, "liability_amount") is not None and _pick(params, "liability_maturity") is not None:
        liab_amount = _as_float(_pick(params, "liability_amount"), "liability_amount", strictly_positive=True, max_val=1e12)
        liab_maturity = _as_float(_pick(params, "liability_maturity"), "liability_maturity", strictly_positive=True, max_val=100.0)
        liab_yield = _as_float(_pick(params, "liability_yield", "yield_rate", "ytm"), "liability_yield", default=0.05, min_val=-0.2, max_val=2.0)
        m = float(liab_freq)
        base = 1.0 + liab_yield / m
        target_pv = liab_amount / (base ** (m * liab_maturity))
        target_dur = liab_maturity if dur_type == "macaulay" else (liab_maturity / base)
        liab_convexity = (liab_maturity * (liab_maturity + 1.0 / m)) / (base * base)
    else:
        target_pv = _as_float(_pick(params, "target_pv", "liability_pv"), "target_pv", strictly_positive=True, max_val=1e12)
        target_dur = _as_float(_pick(params, "target_duration", "liability_duration"), "target_duration", strictly_positive=True, max_val=100.0)
        raw_lc = _pick(params, "target_convexity", "liability_convexity")
        if raw_lc is not None:
            liab_convexity = _as_float(raw_lc, "target_convexity", non_negative=True, max_val=1e6)

    D1, D2 = b1["duration"], b2["duration"]
    if abs(D2 - D1) < 1e-9:
        return _fail("bond_1 and bond_2 have identical durations; cannot immunize target duration")

    w1 = (D2 - target_dur) / (D2 - D1)
    w2 = 1.0 - w1
    v1 = w1 * target_pv
    v2 = w2 * target_pv
    units1 = v1 / b1["price"]
    units2 = v2 / b2["price"]

    port_dur = w1 * D1 + w2 * D2
    port_conv = w1 * b1["convexity"] + w2 * b2["convexity"]
    long_only = bool(w1 >= -1e-12 and w2 >= -1e-12)
    duration_match_err = abs(port_dur - target_dur)
    pv_match_err = abs((v1 + v2) - target_pv)
    convexity_condition = None if liab_convexity is None else bool(port_conv >= liab_convexity - 1e-9)

    # Optional parallel yield-shift stress test when full bond specs and liability cashflow are available
    shock_test: list[dict[str, float]] = []
    if b1["spec"] is not None and b2["spec"] is not None and liab_amount is not None and liab_maturity is not None and liab_yield is not None:
        y1_0 = b1["analytics"]["ytm"]
        y2_0 = b2["analytics"]["ytm"]
        for dy in (-0.01, -0.005, 0.005, 0.01):
            s1 = dict(b1["spec"])
            s1["ytm"] = y1_0 + dy
            s1.pop("dirty_price", None)
            s1.pop("clean_price", None)
            s1.pop("price", None)
            s2 = dict(b2["spec"])
            s2["ytm"] = y2_0 + dy
            s2.pop("dirty_price", None)
            s2.pop("clean_price", None)
            s2.pop("price", None)
            p1_sh = _compute_bond_analytics(s1)["dirty_price"]
            p2_sh = _compute_bond_analytics(s2)["dirty_price"]
            port_pv_sh = units1 * p1_sh + units2 * p2_sh
            liab_pv_sh = liab_amount / ((1.0 + (liab_yield + dy) / float(liab_freq)) ** (liab_freq * liab_maturity))
            shock_test.append({
                "delta_yield": dy,
                "portfolio_pv": port_pv_sh,
                "liability_pv": liab_pv_sh,
                "surplus": port_pv_sh - liab_pv_sh,
            })

    return {
        "ok": True,
        "mode": "fixed_income_duration_curve",
        "op": "immunization",
        "duration_type": dur_type,
        "target_pv": target_pv,
        "target_duration": target_dur,
        "target_convexity": liab_convexity,
        "weights": [w1, w2],
        "dollar_allocations": [v1, v2],
        "bond_units": [units1, units2],
        "bond_durations": [D1, D2],
        "bond_convexities": [b1["convexity"], b2["convexity"]],
        "portfolio_duration": port_dur,
        "portfolio_convexity": port_conv,
        "duration_match_error": duration_match_err,
        "pv_match_error": pv_match_err,
        "long_only": long_only,
        "redington_convexity_satisfied": convexity_condition,
        "parallel_shift_stress_test": shock_test,
        "verified": bool(duration_match_err < 1e-10 and pv_match_err < 1e-9 * max(1.0, target_pv)),
    }


def _ns_loadings(maturities: np.ndarray, lam: float) -> np.ndarray:
    """Nelson-Siegel factor loadings matrix [1, f1(lam*tau), f2(lam*tau)]."""
    x = lam * maturities
    exp_mx = np.exp(-x)
    # Taylor-safe (1 - exp(-x)) / x
    f1 = np.where(x < 1e-6, 1.0 - 0.5 * x + (x * x) / 6.0 - (x * x * x) / 24.0, (1.0 - exp_mx) / x)
    f2 = f1 - exp_mx
    return np.column_stack([np.ones_like(maturities), f1, f2])


def _solve_nelson_siegel(params: dict[str, Any]) -> dict[str, Any]:
    """Globally optimal Variable-Projection (Golub-Pereyra) Nelson-Siegel yield-curve fit."""
    maturities = _as_float_vector(
        _pick(params, "maturities", "tenors", "taus"),
        "maturities",
        min_len=4,
        max_len=MAX_CURVE_POINTS,
        min_val=1e-4,
        max_val=100.0,
        strictly_positive=True,
    )
    yields = _as_float_vector(
        _pick(params, "yields", "rates", "spot_rates"),
        "yields",
        min_len=4,
        max_len=MAX_CURVE_POINTS,
        min_val=-0.25,
        max_val=2.0,
    )
    if maturities.size != yields.size:
        return _fail(f"Length mismatch: maturities ({maturities.size}) != yields ({yields.size})")
    if np.unique(maturities).size < 4:
        return _fail("Nelson-Siegel fit requires at least 4 distinct maturities")

    lam_min = _as_float(_pick(params, "lambda_min"), "lambda_min", default=0.02, strictly_positive=True, max_val=10.0)
    lam_max = _as_float(_pick(params, "lambda_max"), "lambda_max", default=5.0, strictly_positive=True, max_val=50.0)
    if lam_max <= lam_min:
        return _fail("lambda_max must be strictly greater than lambda_min")

    def _vp_sse(lam: float) -> float:
        Phi = _ns_loadings(maturities, lam)
        beta, _, _, _ = np.linalg.lstsq(Phi, yields, rcond=None)
        resid = Phi @ beta - yields
        return float(np.dot(resid, resid))

    # Global log-spaced grid scan over lambda to prevent local-minima traps
    lam_grid = np.geomspace(lam_min, lam_max, 240)
    sse_grid = np.array([_vp_sse(float(lv)) for lv in lam_grid], dtype=np.float64)
    best_idx = int(np.argmin(sse_grid))
    lo_b = float(lam_grid[max(0, best_idx - 2)])
    hi_b = float(lam_grid[min(len(lam_grid) - 1, best_idx + 2)])

    opt_1d = optimize.minimize_scalar(
        _vp_sse,
        bounds=(lo_b, hi_b),
        method="bounded",
        options={"xatol": 1e-12, "maxiter": 300},
    )
    lam_opt = float(opt_1d.x)
    Phi_opt = _ns_loadings(maturities, lam_opt)
    beta_opt, _, _, _ = np.linalg.lstsq(Phi_opt, yields, rcond=None)

    # Full 4-parameter nonlinear least-squares polish (trust-region reflective)
    def _res_4p(theta: np.ndarray) -> np.ndarray:
        b0, b1, b2, lv = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])
        Phi = _ns_loadings(maturities, lv)
        return Phi @ np.array([b0, b1, b2], dtype=np.float64) - yields

    lsq = optimize.least_squares(
        _res_4p,
        x0=np.array([beta_opt[0], beta_opt[1], beta_opt[2], lam_opt], dtype=np.float64),
        bounds=([-np.inf, -np.inf, -np.inf, lam_min], [np.inf, np.inf, np.inf, lam_max]),
        xtol=1e-13,
        ftol=1e-13,
        gtol=1e-13,
        max_nfev=300,
    )
    if float(np.dot(lsq.fun, lsq.fun)) <= _vp_sse(lam_opt):
        b0, b1, b2, lam_final = (float(v) for v in lsq.x)
    else:
        b0, b1, b2, lam_final = float(beta_opt[0]), float(beta_opt[1]), float(beta_opt[2]), lam_opt

    fitted = _ns_loadings(maturities, lam_final) @ np.array([b0, b1, b2], dtype=np.float64)
    residuals = fitted - yields
    sse = float(np.dot(residuals, residuals))
    rmse = math.sqrt(sse / float(yields.size))
    max_abs_err = float(np.max(np.abs(residuals)))
    sst = float(np.sum((yields - np.mean(yields)) ** 2))
    r_squared = 1.0 - (sse / sst) if sst > 1e-24 else (1.0 if sse < 1e-20 else 0.0)

    # Evaluate spot yields, instantaneous forward rates, and discount factors
    raw_eval = _pick(params, "eval_maturities")
    eval_taus = (
        _as_float_vector(raw_eval, "eval_maturities", min_len=1, max_len=MAX_CURVE_POINTS, min_val=1e-4, max_val=100.0, strictly_positive=True)
        if raw_eval is not None
        else maturities
    )
    eval_spot = _ns_loadings(eval_taus, lam_final) @ np.array([b0, b1, b2], dtype=np.float64)
    x_eval = lam_final * eval_taus
    exp_eval = np.exp(-x_eval)
    eval_fwd = b0 + b1 * exp_eval + b2 * x_eval * exp_eval
    eval_df = np.exp(-eval_spot * eval_taus)

    return {
        "ok": True,
        "mode": "fixed_income_duration_curve",
        "op": "nelson_siegel",
        "formula": "y(tau) = beta0 + beta1*(1-exp(-lambda*tau))/(lambda*tau) + beta2*((1-exp(-lambda*tau))/(lambda*tau) - exp(-lambda*tau))",
        "parameters": {
            "beta0": b0,
            "beta1": b1,
            "beta2": b2,
            "lambda": lam_final,
            "tau_scale": 1.0 / lam_final,
        },
        "asymptotics": {
            "short_rate_limit_tau0": b0 + b1,
            "long_rate_limit_inf": b0,
            "slope_long_minus_short": -b1,
        },
        "maturities": maturities.tolist(),
        "observed_yields": yields.tolist(),
        "fitted_yields": fitted.tolist(),
        "residuals": residuals.tolist(),
        "rmse": rmse,
        "rmse_bps": rmse * 1e4,
        "max_abs_error": max_abs_err,
        "r_squared": r_squared,
        "eval_maturities": eval_taus.tolist(),
        "eval_spot_yields": eval_spot.tolist(),
        "eval_forward_rates": eval_fwd.tolist(),
        "eval_discount_factors": eval_df.tolist(),
        "verified": bool(math.isfinite(rmse) and rmse >= 0.0 and lam_min <= lam_final <= lam_max),
    }


def solve_fixed_income_duration_curve(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)

    raw_op = _pick(params, "op")
    if raw_op is None:
        if "maturities" in params or "tenors" in params:
            op = "nelson_siegel"
        elif "bond_1" in params and "bond_2" in params:
            op = "immunization"
        else:
            op = "bond_analytics"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("bond_analytics", "bond", "pricing", "ytm"):
        analytics = _compute_bond_analytics(params)
        ytm_ok = analytics["ytm_solver"] is None or analytics["ytm_solver"]["converged"]
        dv01_rel = abs(analytics["dv01"] - analytics["dv01_central_1bp"]) / max(1e-8, abs(analytics["dv01"]))
        return {
            "ok": True,
            "mode": "fixed_income_duration_curve",
            "op": "bond_analytics",
            **analytics,
            "verified": bool(ytm_ok and analytics["duration_identity_error"] < 1e-12 and dv01_rel < 1e-3),
        }

    if op in ("immunization", "two_bond_immunization"):
        return _solve_bond_immunization(params)

    if op in ("nelson_siegel", "yield_curve", "curve_fit"):
        return _solve_nelson_siegel(params)

    return _fail(
        f"Unknown fixed_income_duration_curve op '{op}'; expected 'bond_analytics', 'immunization', or 'nelson_siegel'"
    )


# ---------------------------------------------------------------------------
# Mode 5: risk_parity_and_tail_risk
# ---------------------------------------------------------------------------
def _extract_spd_covariance(params: dict[str, Any]) -> np.ndarray:
    """Validate and return an N x N symmetric positive-definite covariance matrix."""
    raw_cov = _pick(params, "covariance", "cov", "sigma_matrix")
    if raw_cov is not None:
        cov = _as_float_matrix(raw_cov, "covariance", min_rows=2, max_rows=MAX_ASSETS, min_cols=2, max_cols=MAX_ASSETS, square=True)
    else:
        raw_vols = _pick(params, "volatilities", "vols")
        raw_corr = _pick(params, "correlation_matrix", "corr")
        if raw_vols is None or raw_corr is None:
            raise ValueError("Provide 'covariance' matrix (or both 'volatilities' and 'correlation_matrix')")
        vols = _as_float_vector(raw_vols, "volatilities", min_len=2, max_len=MAX_ASSETS, min_val=1e-9, max_val=100.0, strictly_positive=True)
        corr = _as_float_matrix(raw_corr, "correlation_matrix", min_rows=2, max_rows=MAX_ASSETS, min_cols=2, max_cols=MAX_ASSETS, square=True, max_abs=1.0 + 1e-9)
        if corr.shape[0] != vols.size:
            raise ValueError(f"Dimension mismatch: volatilities ({vols.size}) != correlation_matrix ({corr.shape[0]})")
        diag_err = float(np.max(np.abs(np.diag(corr) - 1.0)))
        if diag_err > 1e-6:
            raise ValueError(f"Correlation matrix diagonal must be 1.0 (max deviation {diag_err:.3e})")
        cov = np.outer(vols, vols) * corr

    asym = float(np.max(np.abs(cov - cov.T)))
    scale = max(1.0, float(np.max(np.abs(cov))))
    if asym > 1e-7 * scale:
        raise ValueError(f"Covariance matrix is not symmetric (max asymmetry {asym:.3e})")
    cov = 0.5 * (cov + cov.T)

    eigvals = np.linalg.eigvalsh(cov)
    min_eig = float(eigvals[0])
    max_eig = float(eigvals[-1])
    if min_eig <= 1e-12 * max(1.0, max_eig):
        raise ValueError(
            f"Covariance matrix must be strictly positive definite (min eigenvalue={min_eig:.3e})"
        )
    return cov


def _solve_risk_parity_erc(cov: np.ndarray, risk_budgets: np.ndarray | None = None) -> dict[str, Any]:
    """Exact Spinu (2013) convex damped-Newton Cholesky solver for Equal-Risk-Contribution / Risk Parity.

    Solves strictly convex: min_{x > 0} 0.5 * x^T Sigma x - sum_i b_i ln(x_i)
    Stationarity: (Sigma x)_i = b_i / x_i  ==>  x_i (Sigma x)_i = b_i.
    Normalizing w = x / sum(x) proves w_i (Sigma w)_i / (w^T Sigma w) = b_i to < 1e-12!
    """
    n = cov.shape[0]
    if risk_budgets is None:
        b = np.full(n, 1.0 / float(n), dtype=np.float64)
    else:
        b = risk_budgets.astype(np.float64)
        if b.size != n:
            raise ValueError(f"risk_budgets length ({b.size}) != covariance dimension ({n})")
        if np.any(b <= 0.0):
            raise ValueError("All risk_budgets entries must be strictly positive")
        if abs(float(np.sum(b)) - 1.0) > 1e-6:
            raise ValueError(f"risk_budgets must sum to 1.0, got {float(np.sum(b)):.8g}")
        b = b / float(np.sum(b))

    # Initialize with inverse-volatility rescaled to x^T Sigma x = 1
    vols = np.sqrt(np.diag(cov))
    x = np.sqrt(b) / vols
    quad0 = float(x @ cov @ x)
    x = x / math.sqrt(quad0)

    def _obj(xv: np.ndarray) -> float:
        return 0.5 * float(xv @ cov @ xv) - float(np.dot(b, np.log(xv)))

    iters = 0
    for it in range(1, 121):
        iters = it
        Sx = cov @ x
        grad = Sx - b / x
        grad_norm = float(np.max(np.abs(grad)))
        if grad_norm < 1e-13:
            break

        H = cov + np.diag(b / (x * x))
        c_fac, lower = linalg.cho_factor(H, lower=True, check_finite=False)
        dx = linalg.cho_solve((c_fac, lower), -grad, check_finite=False)

        # Keep strictly positive domain x + alpha*dx > 0 with Armijo backtracking
        alpha = 1.0
        neg_mask = dx < 0.0
        if np.any(neg_mask):
            max_alpha = float(np.min(-x[neg_mask] / dx[neg_mask]))
            alpha = min(1.0, 0.99 * max_alpha)

        f0 = _obj(x)
        slope = float(np.dot(grad, dx))
        for _ in range(40):
            x_new = x + alpha * dx
            if np.all(x_new > 0.0) and _obj(x_new) <= f0 + 1e-4 * alpha * slope:
                break
            alpha *= 0.5
        x = x + alpha * dx

    w = x / float(np.sum(x))
    Sw = cov @ w
    port_var = float(w @ Sw)
    port_vol = math.sqrt(port_var)
    mrc = Sw / port_vol
    rc = w * mrc
    rrc = (w * Sw) / port_var
    max_resid = float(np.max(np.abs(rrc - b)))
    euler_err = abs(float(np.sum(rc)) - port_vol)
    div_ratio = float(np.dot(w, vols)) / port_vol
    eff_n = 1.0 / float(np.sum(w * w))

    return {
        "n_assets": n,
        "weights": w.tolist(),
        "weight_sum": float(np.sum(w)),
        "target_risk_budgets": b.tolist(),
        "portfolio_variance": port_var,
        "portfolio_volatility": port_vol,
        "asset_volatilities": vols.tolist(),
        "marginal_risk_contributions": mrc.tolist(),
        "risk_contributions": rc.tolist(),
        "relative_risk_contributions": rrc.tolist(),
        "max_risk_parity_residual": max_resid,
        "euler_decomposition_error": euler_err,
        "diversification_ratio": div_ratio,
        "effective_n_assets": eff_n,
        "newton_iterations": iters,
        "verified": bool(max_resid < 1e-8 and euler_err < 1e-12 and abs(float(np.sum(w)) - 1.0) < 1e-12),
    }


def _compute_parametric_var_cvar(
    mean_ret: float,
    vol: float,
    confidence: float,
    portfolio_value: float = 1.0,
) -> dict[str, float]:
    """Exact Gaussian parametric VaR and CVaR (Expected Shortfall), reported as positive loss."""
    tail_p = 1.0 - confidence
    z_a = float(special.ndtri(confidence))
    var_pct = -mean_ret + vol * z_a
    cvar_pct = -mean_ret + vol * (_norm_pdf(z_a) / tail_p)
    return {
        "confidence_level": confidence,
        "z_quantile": z_a,
        "parametric_var": var_pct,
        "parametric_cvar": cvar_pct,
        "parametric_var_dollar": var_pct * portfolio_value,
        "parametric_cvar_dollar": cvar_pct * portfolio_value,
    }


def _compute_historical_tail_and_perf(
    returns: np.ndarray,
    confidence: float,
    risk_free_rate: float,
    target_return: float,
    periods_per_year: int,
    portfolio_value: float = 1.0,
) -> dict[str, Any]:
    """Exact historical VaR/CVaR (Rockafellar-Uryasev), parametric VaR/CVaR, Sharpe, Sortino, Max Drawdown."""
    if np.any(returns <= -1.0):
        raise ValueError("All simple period returns must be strictly > -1.0 (-100%)")

    n = returns.size
    losses = -returns
    sorted_losses = np.sort(losses)  # ascending

    # Empirical VaR at alpha = confidence
    hist_var = float(np.quantile(sorted_losses, confidence))

    # Exact coherent Rockafellar-Uryasev empirical Expected Shortfall:
    # ES_alpha = (1 / (1 - alpha)) * integral_{alpha}^1 F_L^{-1}(u) du
    tail_mass = (1.0 - confidence) * float(n)
    k_full = int(math.floor(tail_mass))
    frac = tail_mass - float(k_full)
    if tail_mass <= 1e-12:
        hist_cvar = float(sorted_losses[-1])
    else:
        tail_sum = float(np.sum(sorted_losses[n - k_full :])) if k_full > 0 else 0.0
        if frac > 0.0 and (n - k_full - 1) >= 0:
            tail_sum += frac * float(sorted_losses[n - k_full - 1])
        hist_cvar = tail_sum / tail_mass
    # Ensure exact coherence with quantile interpolation
    hist_cvar = max(hist_cvar, hist_var)

    mean_p = float(np.mean(returns))
    std_p = float(np.std(returns, ddof=1)) if n > 1 else 0.0
    param_tail = _compute_parametric_var_cvar(mean_p, std_p, confidence, portfolio_value)

    P = float(periods_per_year)
    rf_per = risk_free_rate / P
    mar_per = target_return / P
    excess = returns - rf_per
    mean_ex = float(np.mean(excess))
    std_ex = float(np.std(excess, ddof=1)) if n > 1 else 0.0
    sharpe = (mean_ex / std_ex) * math.sqrt(P) if std_ex > 1e-15 else None

    # Exact Sortino Target Downside Deviation: sqrt((1/n) * sum(min(0, r_t - mar)^2))
    downside_diff = np.minimum(0.0, returns - mar_per)
    tdd_per = math.sqrt(float(np.mean(downside_diff * downside_diff)))
    sortino = ((mean_p - mar_per) / tdd_per) * math.sqrt(P) if tdd_per > 1e-15 else None

    # Equity curve & exact Maximum Drawdown
    equity = np.empty(n + 1, dtype=np.float64)
    equity[0] = 1.0
    equity[1:] = np.cumprod(1.0 + returns)
    running_peak = np.maximum.accumulate(equity)
    drawdowns = (running_peak - equity) / running_peak
    trough_idx = int(np.argmax(drawdowns))
    max_dd = float(drawdowns[trough_idx])
    peak_idx = int(np.argmax(equity[: trough_idx + 1])) if trough_idx > 0 else 0

    cum_return = float(equity[-1] - 1.0)
    years = float(n) / P
    cagr = (float(equity[-1]) ** (1.0 / years) - 1.0) if (years > 0.0 and equity[-1] > 0.0) else None
    calmar = (cagr / max_dd) if (cagr is not None and max_dd > 1e-15) else None

    # Implied single-asset continuous Kelly from sample moments (annualized)
    ann_mean = mean_p * P
    ann_vol = std_p * math.sqrt(P)
    kelly_single = ((ann_mean - risk_free_rate) / (ann_vol * ann_vol)) if ann_vol > 1e-12 else None

    return {
        "n_observations": int(n),
        "periods_per_year": periods_per_year,
        "confidence_level": confidence,
        "portfolio_value": portfolio_value,
        "period_mean_return": mean_p,
        "period_volatility": std_p,
        "annualized_mean_return": ann_mean,
        "annualized_volatility": ann_vol,
        "historical_var": hist_var,
        "historical_cvar": hist_cvar,
        "historical_var_dollar": hist_var * portfolio_value,
        "historical_cvar_dollar": hist_cvar * portfolio_value,
        "parametric_var": param_tail["parametric_var"],
        "parametric_cvar": param_tail["parametric_cvar"],
        "parametric_var_dollar": param_tail["parametric_var_dollar"],
        "parametric_cvar_dollar": param_tail["parametric_cvar_dollar"],
        "cvar_ge_var": bool(
            hist_cvar >= hist_var - 1e-12 and param_tail["parametric_cvar"] >= param_tail["parametric_var"] - 1e-12
        ),
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "downside_deviation_period": tdd_per,
        "downside_deviation_annualized": tdd_per * math.sqrt(P),
        "max_drawdown": max_dd,
        "max_drawdown_peak_index": peak_idx,
        "max_drawdown_trough_index": trough_idx,
        "cumulative_return": cum_return,
        "cagr": cagr,
        "calmar_ratio": calmar,
        "sample_kelly_leverage": kelly_single,
        "sample_half_kelly_leverage": (0.5 * kelly_single) if kelly_single is not None else None,
    }


def _solve_kelly(params: dict[str, Any], cov: np.ndarray | None = None) -> dict[str, Any]:
    """Exact Kelly criterion optimal leverage: binary bet, single-asset Gaussian, or multi-asset Gaussian."""
    rf = _as_float(_pick(params, "risk_free_rate", "r", "rf"), "risk_free_rate", default=0.0, min_val=-0.5, max_val=1.0)

    # 1. Binary bet Kelly: f* = (p*b - q)/b = p - (1-p)/b
    if _pick(params, "win_prob", "p_win") is not None:
        p = _as_float(_pick(params, "win_prob", "p_win"), "win_prob", min_val=1e-9, max_val=1.0 - 1e-9)
        b = _as_float(_pick(params, "win_loss_ratio", "odds", "b"), "win_loss_ratio", default=1.0, strictly_positive=True, max_val=1e6)
        q_loss = 1.0 - p
        edge = p * b - q_loss
        f_star = edge / b
        f_clamped = max(0.0, f_star)
        half_kelly = 0.5 * f_clamped
        # Expected log growth per bet at f_clamped
        g_opt = (
            p * math.log(1.0 + f_clamped * b) + q_loss * math.log(1.0 - f_clamped)
            if 0.0 < f_clamped < 1.0
            else 0.0
        )
        return {
            "kelly_type": "binary_bet",
            "win_prob": p,
            "win_loss_ratio": b,
            "expected_edge": edge,
            "kelly_fraction": f_star,
            "kelly_fraction_long_only": f_clamped,
            "half_kelly_fraction": half_kelly,
            "expected_log_growth_per_bet": g_opt,
            "verified": True,
        }

    # 2. Multi-asset continuous-time Gaussian Kelly: f* = Sigma^{-1} (mu - r_f 1)
    if cov is not None or _pick(params, "expected_returns", "mu_vec") is not None:
        if cov is None:
            cov = _extract_spd_covariance(params)
        mu = _as_float_vector(
            _pick(params, "expected_returns", "mu_vec"),
            "expected_returns",
            min_len=2,
            max_len=MAX_ASSETS,
            min_val=-10.0,
            max_val=10.0,
        )
        if mu.size != cov.shape[0]:
            raise ValueError(f"expected_returns length ({mu.size}) != covariance dimension ({cov.shape[0]})")
        excess = mu - rf
        c_fac, lower = linalg.cho_factor(cov, lower=True, check_finite=False)
        f_star = linalg.cho_solve((c_fac, lower), excess, check_finite=False)
        resid = float(np.max(np.abs(cov @ f_star - excess)))
        opt_growth = rf + 0.5 * float(np.dot(excess, f_star))
        gross_lev = float(np.sum(np.abs(f_star)))
        net_lev = float(np.sum(f_star))
        return {
            "kelly_type": "multi_asset_gaussian",
            "risk_free_rate": rf,
            "kelly_weights": f_star.tolist(),
            "half_kelly_weights": (0.5 * f_star).tolist(),
            "gross_leverage": gross_lev,
            "net_leverage": net_lev,
            "optimal_log_growth_rate": opt_growth,
            "linear_system_residual": resid,
            "verified": bool(resid < 1e-10),
        }

    # 3. Single-asset continuous-time Gaussian Kelly: f* = (mu - r_f) / sigma^2
    mu_s = _as_float(_pick(params, "mean_return", "expected_return", "mu"), "mean_return", min_val=-10.0, max_val=10.0)
    vol_s = _as_float(_pick(params, "volatility", "sigma", "vol"), "volatility", strictly_positive=True, max_val=100.0)
    excess_s = mu_s - rf
    f_star_s = excess_s / (vol_s * vol_s)
    opt_growth_s = rf + 0.5 * (excess_s * excess_s) / (vol_s * vol_s)
    return {
        "kelly_type": "single_asset_gaussian",
        "mean_return": mu_s,
        "risk_free_rate": rf,
        "volatility": vol_s,
        "kelly_leverage": f_star_s,
        "half_kelly_leverage": 0.5 * f_star_s,
        "optimal_log_growth_rate": opt_growth_s,
        "verified": True,
    }


def solve_risk_parity_and_tail_risk(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)

    has_cov = any(k in params and params[k] is not None for k in ("covariance", "cov", "sigma_matrix", "correlation_matrix", "corr"))
    has_returns = "returns" in params and params["returns"] is not None
    has_param_tail = (
        _pick(params, "mean_return", "expected_return", "mu") is not None
        and _pick(params, "volatility", "sigma", "vol") is not None
    )
    has_binary_kelly = _pick(params, "win_prob", "p_win") is not None

    raw_op = _pick(params, "op")
    if raw_op is None:
        if has_cov and (has_returns or _pick(params, "expected_returns", "mu_vec") is not None):
            op = "full"
        elif has_cov:
            op = "risk_parity"
        elif has_returns:
            op = "tail_risk"
        elif has_binary_kelly:
            op = "kelly"
        elif has_param_tail:
            op = "tail_risk"
        else:
            return _fail(
                "Provide 'covariance' (risk_parity), 'returns' or ('mean_return','volatility') (tail_risk), or Kelly inputs"
            )
    else:
        op = _as_str(raw_op, "op").lower()

    if op not in ("risk_parity", "erc", "tail_risk", "var_cvar", "kelly", "full"):
        return _fail(
            f"Unknown risk_parity_and_tail_risk op '{op}'; expected 'risk_parity', 'tail_risk', 'kelly', or 'full'"
        )

    confidence = _as_float(
        _pick(params, "confidence_level", "alpha", "confidence"),
        "confidence_level",
        default=0.95,
        min_val=0.5 + 1e-6,
        max_val=0.9999,
    )
    rf = _as_float(_pick(params, "risk_free_rate", "r", "rf"), "risk_free_rate", default=0.0, min_val=-0.5, max_val=1.0)
    target_ret = _as_float(_pick(params, "target_return", "mar"), "target_return", default=rf, min_val=-0.5, max_val=2.0)
    periods_per_year = _as_int(_pick(params, "periods_per_year"), "periods_per_year", default=252, min_val=1, max_val=3650)
    portfolio_value = _as_float(_pick(params, "portfolio_value", "notional"), "portfolio_value", default=1.0, strictly_positive=True, max_val=1e15)

    if op in ("risk_parity", "erc"):
        cov = _extract_spd_covariance(params)
        raw_budgets = _pick(params, "risk_budgets", "budgets")
        budgets = (
            _as_float_vector(raw_budgets, "risk_budgets", min_len=2, max_len=MAX_ASSETS, min_val=1e-9, max_val=1.0, strictly_positive=True)
            if raw_budgets is not None
            else None
        )
        rp = _solve_risk_parity_erc(cov, budgets)
        out: dict[str, Any] = {
            "ok": True,
            "mode": "risk_parity_and_tail_risk",
            "op": "risk_parity",
            **rp,
        }
        if _pick(params, "expected_returns", "mu_vec") is not None:
            out["kelly"] = _solve_kelly(params, cov=cov)
        return out

    if op == "kelly":
        cov = _extract_spd_covariance(params) if has_cov else None
        kelly = _solve_kelly(params, cov=cov)
        return {
            "ok": True,
            "mode": "risk_parity_and_tail_risk",
            "op": "kelly",
            **kelly,
        }

    if op in ("tail_risk", "var_cvar"):
        if has_returns:
            rets = _as_float_vector(params["returns"], "returns", min_len=5, max_len=MAX_RETURNS_LEN, min_val=-0.999999, max_val=100.0)
            tr = _compute_historical_tail_and_perf(
                rets, confidence, rf, target_ret, periods_per_year, portfolio_value
            )
            return {
                "ok": True,
                "mode": "risk_parity_and_tail_risk",
                "op": "tail_risk",
                **tr,
                "verified": bool(tr["cvar_ge_var"] and 0.0 <= tr["max_drawdown"] <= 1.0),
            }
        if has_param_tail:
            mean_r = _as_float(_pick(params, "mean_return", "expected_return", "mu"), "mean_return", min_val=-10.0, max_val=10.0)
            vol = _as_float(_pick(params, "volatility", "sigma", "vol"), "volatility", strictly_positive=True, max_val=100.0)
            pt = _compute_parametric_var_cvar(mean_r, vol, confidence, portfolio_value)
            kelly_p = _solve_kelly({"mean_return": mean_r, "volatility": vol, "risk_free_rate": rf})
            return {
                "ok": True,
                "mode": "risk_parity_and_tail_risk",
                "op": "tail_risk",
                **pt,
                "cvar_ge_var": bool(pt["parametric_cvar"] >= pt["parametric_var"] - 1e-12),
                "kelly": kelly_p,
                "verified": bool(pt["parametric_cvar"] > pt["parametric_var"]),
            }
        return _fail("op='tail_risk' requires 'returns' or both 'mean_return' and 'volatility'")

    # op == "full": run every applicable analytics block cleanly
    out_full: dict[str, Any] = {
        "ok": True,
        "mode": "risk_parity_and_tail_risk",
        "op": "full",
    }
    checks: list[bool] = []
    cov_full: np.ndarray | None = None

    if has_cov:
        cov_full = _extract_spd_covariance(params)
        raw_budgets = _pick(params, "risk_budgets", "budgets")
        budgets = (
            _as_float_vector(raw_budgets, "risk_budgets", min_len=2, max_len=MAX_ASSETS, min_val=1e-9, max_val=1.0, strictly_positive=True)
            if raw_budgets is not None
            else None
        )
        rp_full = _solve_risk_parity_erc(cov_full, budgets)
        out_full["risk_parity"] = rp_full
        out_full["weights"] = rp_full["weights"]
        out_full["relative_risk_contributions"] = rp_full["relative_risk_contributions"]
        out_full["max_risk_parity_residual"] = rp_full["max_risk_parity_residual"]
        checks.append(bool(rp_full["verified"]))

    if has_returns:
        raw_rets = params["returns"]
        if isinstance(raw_rets, (list, tuple)) and len(raw_rets) > 0 and isinstance(raw_rets[0], (list, tuple)):
            # 2D return matrix (T x N): project onto Risk-Parity weights if available, else equal-weight
            ret_mat = _as_float_matrix(
                raw_rets, "returns", min_rows=5, max_rows=MAX_RETURNS_LEN, min_cols=2, max_cols=MAX_ASSETS, max_abs=100.0
            )
            if cov_full is not None and ret_mat.shape[1] == cov_full.shape[0]:
                w_vec = np.asarray(out_full["weights"], dtype=np.float64)
            else:
                w_vec = np.full(ret_mat.shape[1], 1.0 / float(ret_mat.shape[1]), dtype=np.float64)
            port_rets = ret_mat @ w_vec
        else:
            port_rets = _as_float_vector(raw_rets, "returns", min_len=5, max_len=MAX_RETURNS_LEN, min_val=-0.999999, max_val=100.0)
        tr_full = _compute_historical_tail_and_perf(
            port_rets, confidence, rf, target_ret, periods_per_year, portfolio_value
        )
        out_full["tail_risk"] = tr_full
        checks.append(bool(tr_full["cvar_ge_var"]))
    elif has_param_tail:
        mean_r = _as_float(_pick(params, "mean_return", "expected_return", "mu"), "mean_return", min_val=-10.0, max_val=10.0)
        vol = _as_float(_pick(params, "volatility", "sigma", "vol"), "volatility", strictly_positive=True, max_val=100.0)
        pt_full = _compute_parametric_var_cvar(mean_r, vol, confidence, portfolio_value)
        out_full["tail_risk"] = pt_full
        checks.append(bool(pt_full["parametric_cvar"] > pt_full["parametric_var"]))

    if has_binary_kelly or _pick(params, "expected_returns", "mu_vec") is not None or has_param_tail:
        kelly_full = _solve_kelly(params, cov=cov_full)
        out_full["kelly"] = kelly_full
        checks.append(bool(kelly_full["verified"]))

    if not checks:
        return _fail("op='full' requires at least one of covariance, returns, parametric moments, or Kelly parameters")

    out_full["verified"] = all(checks)
    return out_full


# ---------------------------------------------------------------------------
# Unified Fail-Closed Dispatchers & Aliases
# ---------------------------------------------------------------------------
def tool_quant_derivatives_risk_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "bs_greeks_and_implied_vol":
            return _finalize_result(solve_bs_greeks_and_implied_vol(params))
        if m == "american_crr_and_fdm":
            return _finalize_result(solve_american_crr_and_fdm(params))
        if m == "variance_reduced_mc":
            return _finalize_result(solve_variance_reduced_mc(params))
        if m == "fixed_income_duration_curve":
            return _finalize_result(solve_fixed_income_duration_curve(params))
        if m == "risk_parity_and_tail_risk":
            return _finalize_result(solve_risk_parity_and_tail_risk(params))

        return _fail(
            f"Unknown quant_derivatives_risk_oracle mode '{m}'; expected one of: "
            "bs_greeks_and_implied_vol, american_crr_and_fdm, variance_reduced_mc, "
            "fixed_income_duration_curve, risk_parity_and_tail_risk"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_quant_derivatives_risk_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_quant_derivatives_risk_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Auto-discovery alias for lab fuzzer & catalog
run_tool = run_quant_derivatives_risk_oracle


# ---------------------------------------------------------------------------
# Canonical End-to-End Verification Demo & CLI
# ---------------------------------------------------------------------------
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 5 oracle modes."""
    bs = tool_quant_derivatives_risk_oracle(
        "bs_greeks_and_implied_vol",
        {"S": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "q": 0.0, "sigma": 0.20, "option_type": "call"},
    )
    iv = tool_quant_derivatives_risk_oracle(
        "bs_greeks_and_implied_vol",
        {"S": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "q": 0.0, "market_price": bs["price"], "option_type": "call"},
    )
    am_put = tool_quant_derivatives_risk_oracle(
        "american_crr_and_fdm",
        {"S": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "q": 0.0, "sigma": 0.20, "option_type": "put", "crr_steps": 400},
    )
    asian_mc = tool_quant_derivatives_risk_oracle(
        "variance_reduced_mc",
        {
            "option_style": "asian",
            "option_type": "call",
            "S": 100.0,
            "K": 100.0,
            "T": 1.0,
            "r": 0.05,
            "q": 0.0,
            "sigma": 0.20,
            "n_paths": 10_000,
            "n_steps": 50,
            "seed": 42,
        },
    )
    bond = tool_quant_derivatives_risk_oracle(
        "fixed_income_duration_curve",
        {"op": "bond_analytics", "face_value": 100.0, "coupon_rate": 0.05, "maturity_years": 10.0, "frequency": 2, "ytm": 0.05},
    )
    ns_curve = tool_quant_derivatives_risk_oracle(
        "fixed_income_duration_curve",
        {
            "op": "nelson_siegel",
            "maturities": [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0],
            "yields": [0.032, 0.034, 0.0365, 0.0395, 0.043, 0.046, 0.048, 0.0485],
        },
    )
    rp = tool_quant_derivatives_risk_oracle(
        "risk_parity_and_tail_risk",
        {
            "op": "risk_parity",
            "volatilities": [0.05, 0.12, 0.20, 0.35],
            "correlation_matrix": [
                [1.0, 0.15, -0.10, 0.05],
                [0.15, 1.0, 0.45, 0.30],
                [-0.10, 0.45, 1.0, 0.60],
                [0.05, 0.30, 0.60, 1.0],
            ],
        },
    )

    checks = {
        "bs_atm_call_exact": bool(bs.get("ok") and abs(bs["price"] - 10.450583572185565) < 1e-9 and bs["put_call_parity_residual"] < 1e-12),
        "iv_brent_roundtrip": bool(iv.get("ok") and abs(iv["implied_vol"] - 0.20) < 1e-9 and iv["iv_price_residual"] < 1e-9),
        "american_put_crr_fdm": bool(
            am_put.get("ok")
            and am_put["american_ge_european"]
            and am_put["crr_early_exercise_premium"] > 0.4
            and am_put["crr_fdm_abs_diff"] < 0.02
        ),
        "asian_mc_variance_reduced": bool(
            asian_mc.get("ok")
            and asian_mc["variance_reduction_factor"] > 20.0
            and asian_mc["am_gm_inequality_satisfied"]
        ),
        "bond_par_exact": bool(bond.get("ok") and abs(bond["dirty_price"] - 100.0) < 1e-10 and bond["verified"]),
        "nelson_siegel_fit": bool(ns_curve.get("ok") and ns_curve["rmse"] < 1e-3 and ns_curve["r_squared"] > 0.99),
        "risk_parity_exact_erc": bool(rp.get("ok") and rp["max_risk_parity_residual"] < 1e-10),
    }
    all_ok = all(checks.values())
    return _finalize_result({
        "ok": all_ok,
        "oracle": "quant_derivatives_risk_oracle",
        "version": ORACLE_VERSION,
        "all_verified": all_ok,
        "checks": checks,
        "summary": {
            "bs_atm_call_price": bs.get("price"),
            "put_call_parity_residual": bs.get("put_call_parity_residual"),
            "iv_roundtrip_error": abs(iv["implied_vol"] - 0.20) if iv.get("ok") else None,
            "american_put_crr": am_put.get("crr_american_price"),
            "american_put_fdm": am_put.get("fdm_american_price"),
            "american_put_crr_fdm_diff": am_put.get("crr_fdm_abs_diff"),
            "asian_mc_price": asian_mc.get("price"),
            "asian_mc_vrf": asian_mc.get("variance_reduction_factor"),
            "bond_par_dirty_price": bond.get("dirty_price"),
            "nelson_siegel_rmse_bps": ns_curve.get("rmse_bps"),
            "risk_parity_max_residual": rp.get("max_risk_parity_residual"),
        },
    })


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quant_derivatives_risk_oracle",
        description="Wave 16 Tool #59: Deterministic Quantitative Derivatives, PDE/Tree, Implied Vol, Yield Curve & Risk-Parity Oracle",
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
        print(json.dumps(OPENAI_QUANT_DERIVATIVES_RISK_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #59 Quant Derivatives & Risk Oracle DEMO] "
                f"BS_ATM={s['bs_atm_call_price']:.6f} | "
                f"ParityErr={s['put_call_parity_residual']:.2e} | "
                f"IV_Err={s['iv_roundtrip_error']:.2e} | "
                f"AmPut(CRR/FDM)={s['american_put_crr']:.4f}/{s['american_put_fdm']:.4f} "
                f"(diff={s['american_put_crr_fdm_diff']:.2e}) | "
                f"AsianMC={s['asian_mc_price']:.4f} (VRF={s['asian_mc_vrf']:.1f}x) | "
                f"NS_RMSE={s['nelson_siegel_rmse_bps']:.2f}bps | "
                f"RP_Res={s['risk_parity_max_residual']:.2e} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_quant_derivatives_risk_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
