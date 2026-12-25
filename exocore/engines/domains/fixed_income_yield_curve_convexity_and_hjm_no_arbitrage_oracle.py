#!/usr/bin/env python3
"""Wave-54A — Tool #161: Fixed Income Yield Curve, Convexity & HJM No-Arbitrage
Oracle (`fixed_income_yield_curve_convexity_and_hjm_no_arbitrage_oracle.py`).

Pure Python stdlib + NumPy ONLY (ZERO dynamic code execution, ZERO unsafe
deserialization, ZERO subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deep Deterministic Fixed-Income & Term-Structure Subsystems (Zero Stubs):
  1. `bootstrap_yield_curve`:
     Exact sequential zero-coupon yield curve bootstrapper from money-market
     deposits, zero-coupon bills, par/coupon bonds, and fixed-for-floating
     interest rate swaps with log-linear discount-factor (piecewise-constant
     forward rate) interpolation and safeguarded Newton-Raphson multi-cashflow
     pillar solves. Verifies exact PV repricing residual < 1e-11 for every
     input instrument, certifies monotone positive discount factors
     0 < P(0, T_2) <= P(0, T_1) (non-negative forward rates, zero static
     arbitrage), OR emits an explicit self-financing arbitrage portfolio
     witness (zero-coupon + cash-storage legs and traded-instrument replication
     weights when cashflows fall on pillar dates) with strictly positive t=0
     risk-free profit and exact zero future net obligations.

  2. `bond_analytics` & `redington_immunization`:
     Exact fixed-coupon bond clean/dirty price, accrued interest, Newton-Raphson
     Yield-to-Maturity (quadratic convergence witness, repricing residual
     < 1e-13), Macaulay duration, modified duration, dollar duration / DV01,
     convexity, dollar convexity, central finite-difference derivative parity,
     and piecewise-linear hat-basis Key-Rate DV01 vector with exact partition-of-
     unity sum check. Exact Redington Immunization Theorem solver & verifier
     (PV_A == PV_L, D_A == D_L, C_A > C_L) with exact surplus evaluation across
     parallel yield shocks delta_y in [-300, +300] bps ensuring net surplus >= 0.

  3. `nelson_siegel_svensson`:
     Parametric Nelson-Siegel (4-param) and Nelson-Siegel-Svensson (6-param)
     spot/forward/discount curve evaluator and damped Gauss-Newton
     (Levenberg-Marquardt with Variable-Projection initialization and exact
     analytical Jacobian) curve fitter, verifying exact analytical integral
     consistency |y(T) - (1/T) int_0^T f(u) du| < 1e-12 via 64-point
     Gauss-Legendre quadrature and exact differential parity
     |f(T) - (y(T) + T y'(T))| < 1e-12.

  4. `affine_vasicek_hull_white`:
     One-factor affine Vasicek & Hull-White term-structure oracle with closed-
     form bond price P(t, T) = A(t, T) exp(-B(t, T) r_t), exact Riccati ODE
     residuals (B_t - kappa B + 1 = 0 and A_t/A - theta(t) B + 0.5 sigma^2 B^2 = 0)
     cross-checked against 4th-order Runge-Kutta backward ODE integration and
     finite-difference PDE residuals, exact Jamshidian zero-coupon bond call/put
     option pricing with exact put-call parity, and full Hull-White (1994)
     two-stage recombinant trinomial short-rate tree calibrated via Arrow-Debreu
     state prices matching initial market discount curve P^M(0, T) to < 1e-11
     and cross-verifying Jamshidian option prices.

  5. `hjm_no_arbitrage_drift`:
     Heath-Jarrow-Morton (HJM) multi-factor no-arbitrage drift verifier for
     Ho-Lee constant volatility, Vasicek/Hull-White exponential volatility, and
     correlated two-factor humped volatility structures. Verifies exact HJM
     drift alpha(t, T) = sum_k sigma_k(t, T) int_t^T sigma_k(t, u) du
     analytically vs 64-point Gauss-Legendre quadrature to < 1e-12 and certifies
     exact discounted bond-price martingale condition E^Q[P(t, T)/B_t] = P(0, T)
     via exact 2D Gauss-Legendre Fubini drift-vs-variance cancellation (rejecting
     non-HJM candidate drifts as dynamic arbitrage).

Independent Machine-Checked Verifier:
  - `verify_fixed_income_witness(witness)` independently recomputes every
    mathematical invariant from raw inputs AND verifies SHA-256 digest parity
    (rejecting tampered witnesses).

Standard Oracle & Fuzzer Interface:
  - `dispatch_fixed_income_yield_curve_convexity_and_hjm_no_arbitrage_oracle(action, payload)`
  - `dispatch_fixed_income_hjm_oracle(action, payload)`
  - `FIXED_INCOME_HJM_ORACLE_SCHEMA`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from fractions import Fraction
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

TOOL_NAME = "fixed_income_yield_curve_convexity_and_hjm_no_arbitrage_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-54A"
TOOL_NUMBER = 161
SCHEMA_VERSION = "exocore.fixed_income_hjm_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.fixed_income_hjm_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "fixed_income_hjm_oracle_cert.json"
DEFAULT_SEED = 202654161

VALID_ACTIONS: tuple[str, ...] = (
    "bootstrap_yield_curve",
    "bond_analytics",
    "redington_immunization",
    "nelson_siegel_svensson",
    "affine_vasicek_hull_white",
    "hjm_no_arbitrage_drift",
    "verify_witness",
    "certify",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "pure_stdlib_numpy_only": True,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}

# Strict resource caps enforced BEFORE computation so adversarial inputs never hang
MAX_JSON_ARG_BYTES = 262_144
MAX_RECURSION_DEPTH = 16
MAX_CONTAINER_ITEMS = 2_048
MAX_INSTRUMENTS = 128
MAX_CASHFLOWS = 1_200
MAX_MATURITIES = 256
MAX_SHOCK_POINTS = 401
MAX_TREE_STEPS = 400
MAX_TREE_JMAX = 405
MAX_MATURITY_YEARS = 100.0
ALLOWED_FREQUENCIES = (1, 2, 4, 12)

# Precomputed Gauss-Legendre nodes/weights on [-1, 1]
_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)
_GL64_X, _GL64_W = np.polynomial.legendre.leggauss(64)


# ---------------------------------------------------------------------------
# Structured Exceptions & Strict JSON / Input Validation Helpers
# ---------------------------------------------------------------------------


class FixedIncomeOracleError(ValueError):
    """Structured fail-closed domain/validation error."""

    def __init__(
        self,
        error_code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = str(error_code)
        self.message = str(message)
        self.details = details or {}


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False, indent=indent)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _attach_witness_digest(doc: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in doc.items() if k != "witness_sha256"}
    out = dict(body)
    out["witness_sha256"] = _canonical_sha256(body)
    return out


def _error_response(
    error_code: str,
    message: str,
    *,
    action: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "verified": False,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "error_code": str(error_code),
        "error": str(message),
    }
    if action is not None:
        resp["action"] = action
    if details:
        resp["details"] = _sanitize_for_json(details)
    return resp


def _sanitize_for_json(val: Any, _depth: int = 0) -> Any:
    if _depth > MAX_RECURSION_DEPTH:
        return "<depth-truncated>"
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            raise FixedIncomeOracleError("NON_FINITE_OUTPUT", f"Non-finite float encountered: {fv!r}")
        return fv
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.ndarray):
        return [_sanitize_for_json(x, _depth + 1) for x in val.tolist()]
    if isinstance(val, Mapping):
        return {str(k): _sanitize_for_json(v, _depth + 1) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_for_json(x, _depth + 1) for x in val]
    return str(val)


def _check_input_structure(obj: Any, _depth: int = 0) -> None:
    if _depth > MAX_RECURSION_DEPTH:
        raise FixedIncomeOracleError("MAX_DEPTH_EXCEEDED", "Input nesting depth exceeds limit.")
    if isinstance(obj, Mapping):
        if len(obj) > MAX_CONTAINER_ITEMS:
            raise FixedIncomeOracleError("INPUT_TOO_LARGE", "Object key count exceeds limit.")
        for k, v in obj.items():
            if not isinstance(k, str):
                raise FixedIncomeOracleError("INVALID_KEY_TYPE", "Object keys must be strings.")
            _check_input_structure(v, _depth + 1)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > MAX_CONTAINER_ITEMS:
            raise FixedIncomeOracleError("INPUT_TOO_LARGE", "List length exceeds limit.")
        for item in obj:
            _check_input_structure(item, _depth + 1)
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise FixedIncomeOracleError("NON_FINITE_INPUT", "Input contains NaN or Inf.")
    elif isinstance(obj, str) and len(obj) > MAX_JSON_ARG_BYTES:
        raise FixedIncomeOracleError("INPUT_TOO_LARGE", "String input exceeds byte limit.")


def _as_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise FixedIncomeOracleError("INVALID_NUMBER", f"Parameter `{name}` must be a finite number.")
    fv = float(val)
    if not math.isfinite(fv):
        raise FixedIncomeOracleError("NON_FINITE_INPUT", f"Parameter `{name}` must be finite (got {val!r}).")
    if min_val is not None:
        if strict_min and not (fv > min_val):
            raise FixedIncomeOracleError("OUT_OF_RANGE", f"Parameter `{name}` must be > {min_val} (got {fv}).")
        if not strict_min and fv < min_val:
            raise FixedIncomeOracleError("OUT_OF_RANGE", f"Parameter `{name}` must be >= {min_val} (got {fv}).")
    if max_val is not None:
        if strict_max and not (fv < max_val):
            raise FixedIncomeOracleError("OUT_OF_RANGE", f"Parameter `{name}` must be < {max_val} (got {fv}).")
        if not strict_max and fv > max_val:
            raise FixedIncomeOracleError("OUT_OF_RANGE", f"Parameter `{name}` must be <= {max_val} (got {fv}).")
    return fv


def _as_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise FixedIncomeOracleError("INVALID_INTEGER", f"Parameter `{name}` must be an integer.")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise FixedIncomeOracleError("OUT_OF_RANGE", f"Parameter `{name}` must be >= {min_val} (got {iv}).")
    if max_val is not None and iv > max_val:
        raise FixedIncomeOracleError("OUT_OF_RANGE", f"Parameter `{name}` must be <= {max_val} (got {iv}).")
    return iv


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise FixedIncomeOracleError("INVALID_BOOLEAN", f"Parameter `{name}` must be a boolean.")
    return bool(val)


def _as_float_list(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_MATURITIES,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    strictly_increasing: bool = False,
) -> list[float]:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise FixedIncomeOracleError("INVALID_ARRAY", f"Parameter `{name}` must be a list of numbers.")
    seq = list(val)
    if len(seq) < min_len or len(seq) > max_len:
        raise FixedIncomeOracleError(
            "INVALID_ARRAY_LENGTH",
            f"Parameter `{name}` length must be in [{min_len}, {max_len}] (got {len(seq)}).",
        )
    out = [
        _as_float(x, f"{name}[{idx}]", min_val=min_val, max_val=max_val, strict_min=strict_min)
        for idx, x in enumerate(seq)
    ]
    if strictly_increasing:
        for i in range(1, len(out)):
            if out[i] <= out[i - 1] + 1e-12:
                raise FixedIncomeOracleError(
                    "NON_MONOTONE_OR_DUPLICATE_TENORS",
                    f"Parameter `{name}` must be strictly increasing with no duplicates: "
                    f"{name}[{i - 1}]={out[i - 1]}, {name}[{i}]={out[i]}.",
                )
    return out


def _norm_cdf(x: float) -> float:
    """Standard normal CDF via stdlib math.erf (full 64-bit precision)."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _validate_safe_out_path(raw_out: str) -> Path:
    if not isinstance(raw_out, str) or not raw_out.strip():
        raise FixedIncomeOracleError("INVALID_OUT_PATH", "Output path must be a non-empty string.")
    if "\x00" in raw_out:
        raise FixedIncomeOracleError("INVALID_OUT_PATH", "Output path contains NUL byte.")
    p = Path(raw_out)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise FixedIncomeOracleError(
            "INVALID_OUT_PATH",
            f"Output path must stay within repository root {lab_resolved}.",
        ) from exc
    return resolved


# ---------------------------------------------------------------------------
# Subsystem 1: Exact Zero-Coupon Yield Curve Bootstrapper & No-Arbitrage Auditor
# ---------------------------------------------------------------------------


def _regular_schedule(maturity: float, frequency: int) -> tuple[list[float], float]:
    """Return regular payment dates t_1 < ... < t_N = maturity and accrued fraction."""
    if frequency not in ALLOWED_FREQUENCIES:
        raise FixedIncomeOracleError(
            "INVALID_FREQUENCY",
            f"Compounding/payment frequency must be in {ALLOWED_FREQUENCIES} (got {frequency}).",
        )
    dt = 1.0 / float(frequency)
    n_float = maturity * float(frequency)
    n_periods = int(math.ceil(n_float - 1e-11))
    if n_periods < 1:
        n_periods = 1
    if n_periods > MAX_CASHFLOWS:
        raise FixedIncomeOracleError(
            "TOO_MANY_CASHFLOWS",
            f"Bond schedule has {n_periods} cashflows exceeding cap {MAX_CASHFLOWS}.",
        )
    times = [maturity - (n_periods - k) * dt for k in range(1, n_periods + 1)]
    # Clean numerical noise near integer grid points
    times = [round(t, 12) if abs(t - round(t, 12)) < 1e-13 else t for t in times]
    if times[0] <= 1e-12:
        times = times[1:]
    if not times:
        times = [maturity]
    times[-1] = maturity
    accrued_time = max(0.0, dt - times[0])
    if accrued_time < 1e-12:
        accrued_time = 0.0
    return times, accrued_time


def _interp_discount_factor(
    t: float,
    pillars_t: Sequence[float],
    pillars_df: Sequence[float],
) -> float:
    """Exact log-linear discount factor interpolation (piecewise-constant forward rate).

    Falls back to linear interpolation only when a pillar DF is non-positive
    (arbitrage curve) so auditing never crashes on log(<=0).
    """
    if t <= 0.0:
        return 1.0
    # Prepend (0.0, 1.0)
    ts = [0.0] + list(pillars_t)
    dfs = [1.0] + list(pillars_df)
    for i in range(len(ts)):
        if abs(t - ts[i]) <= 1e-12:
            return dfs[i]
    if t > ts[-1] + 1e-12:
        # Flat-forward extrapolation from last segment
        if len(ts) >= 2 and dfs[-1] > 0.0 and dfs[-2] > 0.0:
            fwd = -math.log(dfs[-1] / dfs[-2]) / (ts[-1] - ts[-2])
            return dfs[-1] * math.exp(-fwd * (t - ts[-1]))
        return dfs[-1]
    # Binary search segment ts[lo] <= t <= ts[lo + 1]
    lo = 0
    hi = len(ts) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ts[mid] <= t:
            lo = mid
        else:
            hi = mid
    t0, t1 = ts[lo], ts[hi]
    p0, p1 = dfs[lo], dfs[hi]
    w = (t - t0) / (t1 - t0)
    if p0 > 0.0 and p1 > 0.0:
        return math.exp((1.0 - w) * math.log(p0) + w * math.log(p1))
    return (1.0 - w) * p0 + w * p1


def _parse_bootstrap_instrument(raw: Mapping[str, Any], idx: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise FixedIncomeOracleError("INVALID_INSTRUMENT", f"Instrument #{idx} must be an object.")
    inst_type = str(raw.get("type", "")).strip().lower()
    if inst_type not in ("deposit", "zero_bond", "coupon_bond", "par_bond", "swap"):
        raise FixedIncomeOracleError(
            "INVALID_INSTRUMENT_TYPE",
            f"Instrument #{idx} has unsupported type {inst_type!r}. "
            "Supported: deposit, zero_bond, coupon_bond, par_bond, swap.",
        )
    mat_raw = raw.get("maturity", raw.get("T"))
    maturity = _as_float(mat_raw, f"instruments[{idx}].maturity", min_val=0.0, max_val=MAX_MATURITY_YEARS, strict_min=True)
    inst_id = str(raw.get("id", f"{inst_type}_{idx + 1}"))

    if inst_type == "deposit":
        rate = _as_float(raw.get("rate"), f"instruments[{idx}].rate", min_val=-0.95, max_val=5.0)
        comp = str(raw.get("compounding", "simple")).strip().lower()
        if comp not in ("simple", "continuous", "annual"):
            raise FixedIncomeOracleError(
                "INVALID_COMPOUNDING",
                f"Deposit compounding must be simple, continuous, or annual (got {comp!r}).",
            )
        if comp == "simple" and (1.0 + rate * maturity) <= 0.0:
            raise FixedIncomeOracleError(
                "NON_POSITIVE_PRICE",
                f"Deposit #{idx} has 1 + rate*T <= 0.",
            )
        if comp == "annual" and (1.0 + rate) <= 0.0:
            raise FixedIncomeOracleError("NON_POSITIVE_PRICE", f"Deposit #{idx} has 1 + rate <= 0.")
        return {
            "id": inst_id,
            "type": "deposit",
            "maturity": maturity,
            "rate": rate,
            "compounding": comp,
            "times": [maturity],
            "cashflows": [
                1.0 + rate * maturity
                if comp == "simple"
                else (math.exp(rate * maturity) if comp == "continuous" else (1.0 + rate) ** maturity)
            ],
            "market_pv": 1.0,
        }

    if inst_type == "zero_bond":
        face = _as_float(raw.get("face", 100.0), f"instruments[{idx}].face", min_val=0.0, max_val=1e9, strict_min=True)
        price = _as_float(raw.get("price"), f"instruments[{idx}].price", min_val=0.0, max_val=1e10, strict_min=True)
        return {
            "id": inst_id,
            "type": "zero_bond",
            "maturity": maturity,
            "face": face,
            "price": price,
            "times": [maturity],
            "cashflows": [face],
            "market_pv": price,
        }

    if inst_type in ("coupon_bond", "par_bond"):
        face = _as_float(raw.get("face", 100.0), f"instruments[{idx}].face", min_val=0.0, max_val=1e9, strict_min=True)
        if "cashflow_times" in raw and "cashflows" in raw:
            times = _as_float_list(
                raw["cashflow_times"],
                f"instruments[{idx}].cashflow_times",
                min_len=1,
                max_len=MAX_CASHFLOWS,
                min_val=0.0,
                max_val=MAX_MATURITY_YEARS,
                strict_min=True,
                strictly_increasing=True,
            )
            cfs = _as_float_list(
                raw["cashflows"],
                f"instruments[{idx}].cashflows",
                min_len=len(times),
                max_len=len(times),
                min_val=0.0,
                max_val=1e12,
            )
            if abs(times[-1] - maturity) > 1e-9:
                raise FixedIncomeOracleError(
                    "MATURITY_MISMATCH",
                    f"Instrument #{idx} last cashflow time {times[-1]} != maturity {maturity}.",
                )
            if cfs[-1] <= 0.0:
                raise FixedIncomeOracleError("NON_POSITIVE_CASHFLOW", f"Instrument #{idx} final cashflow must be > 0.")
            coupon_rate = _as_float(raw.get("coupon_rate", 0.0), f"instruments[{idx}].coupon_rate", min_val=0.0, max_val=5.0)
            freq = _as_int(raw.get("frequency", 2), f"instruments[{idx}].frequency", min_val=1, max_val=12)
        else:
            coupon_rate = _as_float(raw.get("coupon_rate", raw.get("rate")), f"instruments[{idx}].coupon_rate", min_val=0.0, max_val=5.0)
            freq = _as_int(raw.get("frequency", 2), f"instruments[{idx}].frequency", min_val=1, max_val=12)
            times, _ = _regular_schedule(maturity, freq)
            cpn = face * coupon_rate / float(freq)
            cfs = [cpn] * len(times)
            cfs[-1] += face

        if inst_type == "par_bond":
            price = _as_float(raw.get("price", face), f"instruments[{idx}].price", min_val=0.0, max_val=1e10, strict_min=True)
        else:
            price = _as_float(raw.get("price"), f"instruments[{idx}].price", min_val=0.0, max_val=1e10, strict_min=True)
        return {
            "id": inst_id,
            "type": inst_type,
            "maturity": maturity,
            "face": face,
            "coupon_rate": coupon_rate,
            "frequency": freq,
            "price": price,
            "times": times,
            "cashflows": cfs,
            "market_pv": price,
        }

    # inst_type == "swap"
    swap_rate = _as_float(raw.get("swap_rate", raw.get("rate")), f"instruments[{idx}].swap_rate", min_val=-0.5, max_val=5.0)
    freq = _as_int(raw.get("frequency", 2), f"instruments[{idx}].frequency", min_val=1, max_val=12)
    notional = _as_float(raw.get("notional", 1.0), f"instruments[{idx}].notional", min_val=0.0, max_val=1e12, strict_min=True)
    times, _ = _regular_schedule(maturity, freq)
    accruals: list[float] = []
    prev_t = 0.0
    for t in times:
        accruals.append(t - prev_t)
        prev_t = t
    # Equivalent par-bond cashflow representation: fixed leg + final notional == notional
    cfs = [notional * swap_rate * alpha for alpha in accruals]
    cfs[-1] += notional
    return {
        "id": inst_id,
        "type": "swap",
        "maturity": maturity,
        "swap_rate": swap_rate,
        "frequency": freq,
        "notional": notional,
        "accruals": accruals,
        "times": times,
        "cashflows": cfs,
        "market_pv": notional,
    }


def _solve_segment_forward_rate(
    t_prev: float,
    p_prev: float,
    target_rem: float,
    rem_times: Sequence[float],
    rem_cfs: Sequence[float],
) -> tuple[float, bool]:
    """Solve p_prev * sum_j rem_cfs[j] * exp(-f * (rem_times[j] - t_prev)) == target_rem.

    Returns (forward_rate, feasible_positive_df).
    """
    deltas = [t - t_prev for t in rem_times]
    if target_rem <= 0.0 or p_prev <= 0.0:
        return 0.0, False

    def eval_f_df(f: float) -> tuple[float, float]:
        val = 0.0
        dval = 0.0
        for d, cf in zip(deltas, rem_cfs):
            ex = math.exp(max(-700.0, min(700.0, -f * d)))
            term = p_prev * cf * ex
            val += term
            dval -= d * term
        return val - target_rem, dval

    # Establish strict bracket [lo, hi] with eval(lo) >= 0 >= eval(hi)
    lo = -0.25
    hi = 0.25
    while eval_f_df(lo)[0] < 0.0 and lo > -40.0:
        lo *= 2.0
    while eval_f_df(hi)[0] > 0.0 and hi < 40.0:
        hi *= 2.0
    flo = eval_f_df(lo)[0]
    fhi = eval_f_df(hi)[0]
    if flo < 0.0 or fhi > 0.0:
        return 0.0, False

    f = 0.5 * (lo + hi)
    tol = 1e-15 * max(1.0, abs(target_rem))
    for _ in range(100):
        val, dval = eval_f_df(f)
        if abs(val) <= tol or (hi - lo) <= 1e-15:
            return f, True
        if val > 0.0:
            lo = f
        else:
            hi = f
        if dval < -1e-30:
            cand = f - val / dval
            if lo < cand < hi:
                f = cand
            else:
                f = 0.5 * (lo + hi)
        else:
            f = 0.5 * (lo + hi)
    return f, True


def _reprice_bootstrap_instrument(
    inst: Mapping[str, Any],
    pillars_t: Sequence[float],
    pillars_df: Sequence[float],
) -> tuple[float, float, float]:
    """Return (model_pv, market_pv, abs_residual) for a parsed instrument."""
    times = inst["times"]
    cfs = inst["cashflows"]
    if inst["type"] == "swap":
        notional = inst["notional"]
        swap_rate = inst["swap_rate"]
        accruals = inst["accruals"]
        fixed_pv = sum(notional * swap_rate * a * _interp_discount_factor(t, pillars_t, pillars_df) for a, t in zip(accruals, times))
        float_pv = notional * (1.0 - _interp_discount_factor(inst["maturity"], pillars_t, pillars_df))
        # Net swap PV should be 0.0 (equivalently fixed_pv + P(0, T)*notional == notional)
        net_pv = fixed_pv - float_pv
        return fixed_pv + notional * _interp_discount_factor(inst["maturity"], pillars_t, pillars_df), notional, abs(net_pv)
    model_pv = sum(cf * _interp_discount_factor(t, pillars_t, pillars_df) for cf, t in zip(cfs, times))
    market_pv = float(inst["market_pv"])
    return model_pv, market_pv, abs(model_pv - market_pv)


def _compute_instrument_replication_weights(
    parsed_instruments: Sequence[Mapping[str, Any]],
    pillars_t: Sequence[float],
    target_zero_weights: dict[int, float],
) -> list[dict[str, Any]] | None:
    """If all cashflows lie on pillar dates, solve C^T w = target_zero_weights."""
    n = len(pillars_t)
    if n == 0 or len(parsed_instruments) != n:
        return None
    C = np.zeros((n, n), dtype=float)
    for row, inst in enumerate(parsed_instruments):
        for t, cf in zip(inst["times"], inst["cashflows"]):
            col = -1
            for j, pt in enumerate(pillars_t):
                if abs(t - pt) <= 1e-11:
                    col = j
                    break
            if col < 0:
                return None
            C[row, col] += float(cf)
    rhs = np.zeros(n, dtype=float)
    for idx, coeff in target_zero_weights.items():
        if 0 <= idx < n:
            rhs[idx] += coeff
    try:
        w = np.linalg.solve(C.T, rhs)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(w)):
        return None
    resid = float(np.max(np.abs(C.T @ w - rhs)))
    if resid > 1e-9:
        return None
    legs = []
    for inst, weight in zip(parsed_instruments, w.tolist()):
        if abs(weight) > 1e-12:
            legs.append({
                "instrument_id": inst["id"],
                "instrument_type": inst["type"],
                "maturity": float(inst["maturity"]),
                "position_units": float(weight),
                "market_pv_per_unit": float(inst["market_pv"]),
            })
    return legs


def _audit_curve_no_arbitrage(
    pillars_t: Sequence[float],
    pillars_df: Sequence[float],
    parsed_instruments: Sequence[Mapping[str, Any]] | None = None,
    *,
    tol: float = 1e-12,
) -> tuple[bool, list[dict[str, Any]]]:
    """Certify 0 < P(0, T_2) <= P(0, T_1) <= 1 OR emit explicit arbitrage portfolio witnesses."""
    violations: list[dict[str, Any]] = []

    # Check 1: Strict positivity P(0, T_i) > 0
    for idx, (t_i, p_i) in enumerate(zip(pillars_t, pillars_df)):
        if p_i <= tol:
            # Buy 1 unit of Z(T_i): pay p_i <= 0 at t=0 (receive -p_i >= 0), receive +1.0 at T_i
            arb: dict[str, Any] = {
                "violation_type": "NON_POSITIVE_DISCOUNT_FACTOR",
                "maturity_a": 0.0,
                "maturity_b": float(t_i),
                "df_a": 1.0,
                "df_b": float(p_i),
                "strategy": f"Long 1.0 unit of Z(T={t_i}) at price {p_i:.12g}.",
                "zero_coupon_legs": [
                    {"asset": f"Z({t_i})", "maturity": float(t_i), "units": 1.0, "unit_price": float(p_i)},
                ],
                "initial_arbitrage_profit": float(-p_i),
                "terminal_guaranteed_payoff": 1.0,
                "cashflows_by_time": [
                    {"time": 0.0, "net_cashflow": float(-p_i)},
                    {"time": float(t_i), "net_cashflow": 1.0},
                ],
                "is_strict_arbitrage": bool((-p_i >= -tol) and (1.0 > 0.0)),
            }
            if parsed_instruments is not None:
                rep = _compute_instrument_replication_weights(parsed_instruments, pillars_t, {idx: 1.0})
                if rep is not None:
                    arb["traded_instrument_legs"] = rep
            violations.append(arb)

    # Check 2: Monotonicity P(0, T_i) <= P(0, T_{i-1}) (non-negative forward rates)
    ts_ext = [0.0] + list(pillars_t)
    dfs_ext = [1.0] + list(pillars_df)
    for k in range(1, len(ts_ext)):
        t_a, t_b = ts_ext[k - 1], ts_ext[k]
        p_a, p_b = dfs_ext[k - 1], dfs_ext[k]
        if p_a > tol and p_b > p_a + tol:
            profit = float(p_b - p_a)
            fwd_rate = -math.log(p_b / p_a) / (t_b - t_a)
            legs = [
                {"asset": f"Z({t_b})", "maturity": float(t_b), "units": -1.0, "unit_price": float(p_b)},
            ]
            if t_a > 0.0:
                legs.append({"asset": f"Z({t_a})", "maturity": float(t_a), "units": 1.0, "unit_price": float(p_a)})
                cfs_by_time = [
                    {"time": 0.0, "net_cashflow": profit},
                    {"time": float(t_a), "net_cashflow": 0.0, "detail": "+1.0 from long Z(T_a) placed into 0% cash storage"},
                    {"time": float(t_b), "net_cashflow": 0.0, "detail": "+1.0 from cash storage settles -1.0 short Z(T_b)"},
                ]
                strat = (
                    f"Short 1.0 Z({t_b}) (+{p_b:.10f}), Long 1.0 Z({t_a}) (-{p_a:.10f}), "
                    f"store +1.0 cash from T={t_a} to T={t_b} to settle short Z({t_b})."
                )
                target_map = {k - 2: 1.0, k - 1: -1.0}
            else:
                legs.append({"asset": "CASH_STORAGE", "maturity": float(t_b), "units": 1.0, "unit_price": 1.0})
                cfs_by_time = [
                    {"time": 0.0, "net_cashflow": profit, "detail": f"+{p_b:.10f} from short Z({t_b}) minus 1.0 stored in cash"},
                    {"time": float(t_b), "net_cashflow": 0.0, "detail": "+1.0 from cash storage settles -1.0 short Z(T_b)"},
                ]
                strat = (
                    f"Short 1.0 Z({t_b}) (+{p_b:.10f}), store 1.0 in 0% cash until T={t_b} "
                    f"to settle short Z({t_b}); pocket {profit:.10f} immediately at t=0."
                )
                target_map = {k - 1: -1.0}

            arb = {
                "violation_type": "NEGATIVE_FORWARD_RATE_NON_MONOTONE_DF",
                "maturity_a": float(t_a),
                "maturity_b": float(t_b),
                "df_a": float(p_a),
                "df_b": float(p_b),
                "implied_continuous_forward_rate": float(fwd_rate),
                "strategy": strat,
                "zero_coupon_legs": legs,
                "cash_storage_interval": [float(t_a), float(t_b)],
                "cash_storage_amount": 1.0,
                "initial_arbitrage_profit": profit,
                "cashflows_by_time": cfs_by_time,
                "is_strict_arbitrage": bool(profit > tol),
            }
            if parsed_instruments is not None:
                rep = _compute_instrument_replication_weights(parsed_instruments, pillars_t, target_map)
                if rep is not None:
                    arb["traded_instrument_legs"] = rep
            violations.append(arb)

    return len(violations) == 0, violations


def solve_bootstrap_yield_curve(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Exact sequential zero-coupon yield curve bootstrapper & no-arbitrage auditor."""
    if "instruments" not in payload:
        raise FixedIncomeOracleError("MISSING_PARAMETER", "Payload requires `instruments` list.")
    raw_insts = payload["instruments"]
    if not isinstance(raw_insts, (list, tuple)) or len(raw_insts) == 0:
        raise FixedIncomeOracleError("INVALID_INSTRUMENTS", "`instruments` must be a non-empty list.")
    if len(raw_insts) > MAX_INSTRUMENTS:
        raise FixedIncomeOracleError("TOO_MANY_INSTRUMENTS", f"`instruments` count exceeds cap {MAX_INSTRUMENTS}.")

    parsed = [_parse_bootstrap_instrument(inst, idx) for idx, inst in enumerate(raw_insts)]
    # Sort by maturity; forbid duplicate maturities
    parsed.sort(key=lambda x: x["maturity"])
    for i in range(1, len(parsed)):
        if parsed[i]["maturity"] <= parsed[i - 1]["maturity"] + 1e-10:
            raise FixedIncomeOracleError(
                "DUPLICATE_MATURITY",
                f"Duplicate or non-distinct maturity detected at T={parsed[i]['maturity']}.",
            )

    pillars_t: list[float] = []
    pillars_df: list[float] = []
    bootstrap_methods: list[str] = []

    for inst in parsed:
        T_n = inst["maturity"]
        t_prev = pillars_t[-1] if pillars_t else 0.0
        p_prev = pillars_df[-1] if pillars_df else 1.0

        times = inst["times"]
        cfs = inst["cashflows"]
        market_pv = inst["market_pv"]

        known_pv = 0.0
        rem_times: list[float] = []
        rem_cfs: list[float] = []
        for t, cf in zip(times, cfs):
            if t <= t_prev + 1e-12:
                known_pv += cf * _interp_discount_factor(t, pillars_t, pillars_df)
            else:
                rem_times.append(t)
                rem_cfs.append(cf)

        if not rem_times:
            raise FixedIncomeOracleError(
                "INVALID_SCHEDULE",
                f"Instrument {inst['id']} has no cashflows after prior pillar T={t_prev}.",
            )

        if len(rem_times) == 1:
            # Exact closed-form linear solve for P(0, T_n)
            p_n = (market_pv - known_pv) / rem_cfs[0]
            bootstrap_methods.append("exact_linear_solve")
        else:
            # Multiple unknown intermediate cashflows in (t_prev, T_n]
            target_rem = market_pv - known_pv
            fwd_seg, feasible = _solve_segment_forward_rate(t_prev, p_prev, target_rem, rem_times, rem_cfs)
            if feasible:
                p_n = p_prev * math.exp(-fwd_seg * (T_n - t_prev))
                bootstrap_methods.append("piecewise_constant_forward_newton")
            else:
                # Non-positive DF regime (dominance arbitrage): solve linear DF interpolation on [t_prev, T_n]
                # P(t) = p_prev * (1 - w_j) + p_n * w_j  =>  sum cf_j p_prev (1 - w_j) + p_n sum cf_j w_j = target_rem
                w_num = 0.0
                w_den = 0.0
                for t, cf in zip(rem_times, rem_cfs):
                    wj = (t - t_prev) / (T_n - t_prev)
                    w_num += cf * p_prev * (1.0 - wj)
                    w_den += cf * wj
                p_n = (target_rem - w_num) / w_den
                bootstrap_methods.append("arbitrage_linear_fallback")

        pillars_t.append(float(T_n))
        pillars_df.append(float(p_n))

    # Reprice every input instrument and verify exact repricing residual
    repricing_report: list[dict[str, Any]] = []
    max_repricing_residual = 0.0
    for inst, method in zip(parsed, bootstrap_methods):
        model_pv, market_pv, resid = _reprice_bootstrap_instrument(inst, pillars_t, pillars_df)
        max_repricing_residual = max(max_repricing_residual, resid)
        repricing_report.append({
            "id": inst["id"],
            "type": inst["type"],
            "maturity": float(inst["maturity"]),
            "market_pv": float(market_pv),
            "model_pv": float(model_pv),
            "repricing_residual": float(resid),
            "solve_method": method,
        })

    # Compute continuous/annual/semiannual spot rates and forward rates
    cont_spots: list[float | None] = []
    ann_spots: list[float | None] = []
    semi_spots: list[float | None] = []
    inst_forwards: list[float | None] = []
    simple_forwards: list[float | None] = []

    prev_t = 0.0
    prev_p = 1.0
    for t_i, p_i in zip(pillars_t, pillars_df):
        if p_i > 0.0:
            z_c = -math.log(p_i) / t_i
            z_a = (p_i ** (-1.0 / t_i)) - 1.0
            z_s = 2.0 * ((p_i ** (-1.0 / (2.0 * t_i))) - 1.0)
            cont_spots.append(float(z_c))
            ann_spots.append(float(z_a))
            semi_spots.append(float(z_s))
        else:
            cont_spots.append(None)
            ann_spots.append(None)
            semi_spots.append(None)

        dt = t_i - prev_t
        if prev_p > 0.0 and p_i > 0.0:
            f_c = -math.log(p_i / prev_p) / dt
            f_s = ((prev_p / p_i) - 1.0) / dt
            inst_forwards.append(float(f_c))
            simple_forwards.append(float(f_s))
        else:
            inst_forwards.append(None)
            simple_forwards.append(None)
        prev_t, prev_p = t_i, p_i

    no_arbitrage, arb_witnesses = _audit_curve_no_arbitrage(pillars_t, pillars_df, parsed)

    # Optional query maturities
    query_points: list[dict[str, Any]] = []
    if "query_maturities" in payload and payload["query_maturities"] is not None:
        q_ts = _as_float_list(
            payload["query_maturities"],
            "query_maturities",
            min_len=1,
            max_len=MAX_MATURITIES,
            min_val=0.0,
            max_val=MAX_MATURITY_YEARS,
            strict_min=True,
        )
        for qt in q_ts:
            qdf = _interp_discount_factor(qt, pillars_t, pillars_df)
            qspot = (-math.log(qdf) / qt) if qdf > 0.0 else None
            query_points.append({
                "maturity": float(qt),
                "discount_factor": float(qdf),
                "continuous_spot_rate": float(qspot) if qspot is not None else None,
            })

    repricing_verified = bool(max_repricing_residual < 1e-11)

    res: dict[str, Any] = {
        "ok": True,
        "verified": bool(repricing_verified),
        "witness_type": "bootstrap_yield_curve",
        "action": "bootstrap_yield_curve",
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "inputs": {"instruments": _sanitize_for_json(parsed)},
        "maturities": pillars_t,
        "discount_factors": pillars_df,
        "continuous_spot_rates": cont_spots,
        "annual_spot_rates": ann_spots,
        "semiannual_spot_rates": semi_spots,
        "forward_rates_continuous": inst_forwards,
        "forward_rates_simple": simple_forwards,
        "repricing_report": repricing_report,
        "max_repricing_residual": float(max_repricing_residual),
        "repricing_verified": repricing_verified,
        "no_arbitrage": bool(no_arbitrage),
        "arbitrage_witnesses": arb_witnesses,
        "query_points": query_points,
    }
    return _attach_witness_digest(_sanitize_for_json(res))


# ---------------------------------------------------------------------------
# Subsystem 2A: Bond Pricing, YTM (Newton-Raphson), Duration, Convexity, KR-DV01
# ---------------------------------------------------------------------------


def _bond_pv_and_derivatives(
    times: Sequence[float],
    cashflows: Sequence[float],
    y: float,
    *,
    frequency: int = 2,
    compounding: str = "periodic",
) -> tuple[float, float, float, float]:
    """Return (PV, dPV/dy, d2PV/dy2, sum_t_pv) at yield y with log1p+fsum precision."""
    p_terms: list[float] = []
    dp_terms: list[float] = []
    d2p_terms: list[float] = []
    tp_terms: list[float] = []
    if compounding == "continuous":
        for t, cf in zip(times, cashflows):
            p_i = cf * math.exp(-y * t)
            p_terms.append(p_i)
            tp_terms.append(t * p_i)
            dp_terms.append(-t * p_i)
            d2p_terms.append((t * t) * p_i)
        return math.fsum(p_terms), math.fsum(dp_terms), math.fsum(d2p_terms), math.fsum(tp_terms)

    m = float(frequency)
    ym = y / m
    if 1.0 + ym <= 0.0:
        raise FixedIncomeOracleError("INVALID_YIELD", f"Yield {y} makes 1 + y/m <= 0.")
    # log1p(y/m) avoids losing 5+ significand bits in (1 + y/m) for small yields
    log_base = math.log1p(ym)
    inv_base = 1.0 / (1.0 + ym)
    inv_base2 = inv_base * inv_base
    inv_m = 1.0 / m
    for t, cf in zip(times, cashflows):
        p_i = cf * math.exp(-m * t * log_base)
        p_terms.append(p_i)
        tp_terms.append(t * p_i)
        dp_terms.append(-t * p_i * inv_base)
        d2p_terms.append(t * (t + inv_m) * p_i * inv_base2)
    return math.fsum(p_terms), math.fsum(dp_terms), math.fsum(d2p_terms), math.fsum(tp_terms)


def _solve_ytm_newton(
    times: Sequence[float],
    cashflows: Sequence[float],
    target_dirty_price: float,
    *,
    frequency: int = 2,
    compounding: str = "periodic",
    initial_guess: float | None = None,
) -> tuple[float, list[dict[str, Any]], float]:
    """Safeguarded Newton-Raphson YTM solver returning (ytm, trace, residual)."""
    if target_dirty_price <= 0.0:
        raise FixedIncomeOracleError("NON_POSITIVE_PRICE", "Target dirty bond price must be > 0.")
    total_cf = sum(cashflows)
    if total_cf <= 0.0:
        raise FixedIncomeOracleError("NON_POSITIVE_CASHFLOW", "Sum of bond cashflows must be > 0.")

    min_y = (-float(frequency) + 1e-5) if compounding == "periodic" else -2.0
    max_y = 20.0

    # Establish strict bracket [lo, hi] where P(lo) >= target >= P(hi)
    lo = max(min_y + 1e-4, -0.5)
    hi = 0.5
    while _bond_pv_and_derivatives(times, cashflows, lo, frequency=frequency, compounding=compounding)[0] < target_dirty_price:
        lo = 0.5 * (lo + min_y) if compounding == "periodic" else lo - 0.5
        if lo <= min_y + 1e-9:
            break
    while _bond_pv_and_derivatives(times, cashflows, hi, frequency=frequency, compounding=compounding)[0] > target_dirty_price and hi < max_y:
        hi *= 2.0

    p_lo = _bond_pv_and_derivatives(times, cashflows, lo, frequency=frequency, compounding=compounding)[0]
    p_hi = _bond_pv_and_derivatives(times, cashflows, hi, frequency=frequency, compounding=compounding)[0]
    if p_lo < target_dirty_price or p_hi > target_dirty_price:
        raise FixedIncomeOracleError(
            "YTM_UNBRACKETED",
            f"Could not bracket YTM for target price {target_dirty_price} in [{lo}, {hi}].",
        )

    if initial_guess is not None and lo < initial_guess < hi:
        y = float(initial_guess)
    else:
        # Approximate YTM guess
        t_last = times[-1]
        approx = math.log(total_cf / target_dirty_price) / max(t_last, 1e-3)
        y = min(max(approx, lo + 1e-4), hi - 1e-4)

    trace: list[dict[str, Any]] = []
    tol = 1e-15 * max(1.0, target_dirty_price)
    best_y = y
    best_abs_resid = float("inf")
    for it in range(1, 65):
        pv, dpv, _, _ = _bond_pv_and_derivatives(times, cashflows, y, frequency=frequency, compounding=compounding)
        resid = pv - target_dirty_price
        abs_r = abs(resid)
        if abs_r < best_abs_resid:
            best_abs_resid = abs_r
            best_y = y
        trace.append({"iteration": it, "ytm": float(y), "price_residual": float(resid)})
        if abs_r <= tol:
            return float(y), trace, float(abs_r)
        if resid > 0.0:
            lo = y
        else:
            hi = y
        if dpv < -1e-30:
            y_new = y - resid / dpv
            if lo < y_new < hi:
                y_next = y_new
            else:
                y_next = 0.5 * (lo + hi)
        else:
            y_next = 0.5 * (lo + hi)
        if y_next == y or abs(hi - lo) <= 4.0 * math.ulp(max(abs(y), 1e-6)):
            y = y_next
            break
        y = y_next

    pv_final = _bond_pv_and_derivatives(times, cashflows, y, frequency=frequency, compounding=compounding)[0]
    final_abs = abs(pv_final - target_dirty_price)
    if best_abs_resid < final_abs:
        return float(best_y), trace, float(best_abs_resid)
    return float(y), trace, float(final_abs)


def _hat_basis_weights(t: float, key_tenors: Sequence[float]) -> list[float]:
    """Piecewise-linear tent/hat basis functions summing identically to 1.0."""
    k = len(key_tenors)
    weights = [0.0] * k
    if k == 1:
        weights[0] = 1.0
        return weights
    if t <= key_tenors[0]:
        weights[0] = 1.0
        return weights
    if t >= key_tenors[-1]:
        weights[-1] = 1.0
        return weights
    for i in range(k - 1):
        if key_tenors[i] <= t <= key_tenors[i + 1]:
            span = key_tenors[i + 1] - key_tenors[i]
            w_hi = (t - key_tenors[i]) / span
            weights[i] = 1.0 - w_hi
            weights[i + 1] = w_hi
            return weights
    weights[-1] = 1.0
    return weights


def _compute_key_rate_dv01(
    times: Sequence[float],
    cashflows: Sequence[float],
    base_zero_rates: Sequence[float],
    key_tenors: Sequence[float],
    *,
    bump_bps: float = 1.0,
) -> dict[str, Any]:
    """Compute exact analytical and central-FD key-rate DV01 vector with sum parity."""
    bump = bump_bps * 1e-4

    def price_with_shift(shifts: Sequence[float]) -> float:
        return sum(cf * math.exp(-(z + s) * t) for cf, z, s, t in zip(cashflows, base_zero_rates, shifts, times))

    base_pv = price_with_shift([0.0] * len(times))
    # Parallel bump check
    pv_up_par = price_with_shift([bump] * len(times))
    pv_dn_par = price_with_shift([-bump] * len(times))
    parallel_fd_dv01 = (pv_dn_par - pv_up_par) / (2.0 * bump_bps)
    parallel_exact_dv01 = 1e-4 * sum(t * cf * math.exp(-z * t) for cf, z, t in zip(cashflows, base_zero_rates, times))

    hat_matrix = [_hat_basis_weights(t, key_tenors) for t in times]
    kr_exact: list[float] = []
    kr_fd: list[float] = []
    for j in range(len(key_tenors)):
        exact_j = 1e-4 * sum(
            hat_matrix[i][j] * times[i] * cashflows[i] * math.exp(-base_zero_rates[i] * times[i])
            for i in range(len(times))
        )
        shifts_up = [bump * hat_matrix[i][j] for i in range(len(times))]
        shifts_dn = [-bump * hat_matrix[i][j] for i in range(len(times))]
        fd_j = (price_with_shift(shifts_dn) - price_with_shift(shifts_up)) / (2.0 * bump_bps)
        kr_exact.append(float(exact_j))
        kr_fd.append(float(fd_j))

    sum_exact = float(sum(kr_exact))
    sum_fd = float(sum(kr_fd))
    return {
        "key_tenors": [float(x) for x in key_tenors],
        "base_zero_curve_pv": float(base_pv),
        "key_rate_dv01_exact": kr_exact,
        "key_rate_dv01_fd": kr_fd,
        "sum_key_rate_dv01_exact": sum_exact,
        "parallel_zero_dv01_exact": float(parallel_exact_dv01),
        "sum_exact_vs_parallel_error": float(abs(sum_exact - parallel_exact_dv01)),
        "sum_key_rate_dv01_fd": sum_fd,
        "parallel_zero_dv01_fd": float(parallel_fd_dv01),
        "sum_fd_vs_parallel_error": float(abs(sum_fd - parallel_fd_dv01)),
        "bump_bps": float(bump_bps),
    }


def solve_bond_analytics(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Exact fixed-coupon bond pricing, YTM (Newton-Raphson), duration, convexity & KR-DV01."""
    face = _as_float(payload.get("face", 100.0), "face", min_val=0.0, max_val=1e9, strict_min=True)
    coupon_rate = _as_float(payload.get("coupon_rate", 0.05), "coupon_rate", min_val=0.0, max_val=5.0)
    maturity = _as_float(payload.get("maturity", 5.0), "maturity", min_val=0.0, max_val=MAX_MATURITY_YEARS, strict_min=True)
    frequency = _as_int(payload.get("frequency", 2), "frequency", min_val=1, max_val=12)
    compounding = str(payload.get("compounding", "periodic")).strip().lower()
    if compounding not in ("periodic", "continuous"):
        raise FixedIncomeOracleError("INVALID_COMPOUNDING", "Compounding must be 'periodic' or 'continuous'.")

    times, accrued_time = _regular_schedule(maturity, frequency)
    cpn = face * coupon_rate / float(frequency)
    cashflows = [cpn] * len(times)
    cashflows[-1] += face
    accrued_interest = face * coupon_rate * accrued_time

    has_ytm = payload.get("ytm") is not None
    has_dirty = payload.get("dirty_price") is not None
    has_clean = payload.get("clean_price") is not None
    has_price = payload.get("price") is not None

    if has_ytm and (has_dirty or has_clean or has_price):
        raise FixedIncomeOracleError(
            "AMBIGUOUS_INPUT",
            "Specify either `ytm` OR a price (`dirty_price`/`clean_price`/`price`), not both.",
        )

    if has_ytm:
        y_input = _as_float(payload["ytm"], "ytm", min_val=(-float(frequency) + 1e-4) if compounding == "periodic" else -1.5, max_val=10.0)
        dirty_price, _, _, _ = _bond_pv_and_derivatives(times, cashflows, y_input, frequency=frequency, compounding=compounding)
        # Independently verify YTM recovery from dirty price using an offset guess
        guess = y_input + (0.025 if y_input < 5.0 else -0.025)
        ytm, nr_trace, ytm_resid = _solve_ytm_newton(
            times, cashflows, dirty_price, frequency=frequency, compounding=compounding, initial_guess=guess
        )
        ytm_roundtrip_err = abs(ytm - y_input)
        ytm = y_input
    else:
        if has_dirty:
            dirty_price = _as_float(payload["dirty_price"], "dirty_price", min_val=0.0, max_val=1e11, strict_min=True)
        elif has_clean:
            clean_in = _as_float(payload["clean_price"], "clean_price", min_val=0.0, max_val=1e11, strict_min=True)
            dirty_price = clean_in + accrued_interest
        elif has_price:
            dirty_price = _as_float(payload["price"], "price", min_val=0.0, max_val=1e11, strict_min=True)
        else:
            raise FixedIncomeOracleError("MISSING_PARAMETER", "Provide `ytm`, `dirty_price`, `clean_price`, or `price`.")
        ytm, nr_trace, ytm_resid = _solve_ytm_newton(
            times, cashflows, dirty_price, frequency=frequency, compounding=compounding
        )
        ytm_roundtrip_err = 0.0

    pv, dpv, d2pv, sum_t_pv = _bond_pv_and_derivatives(times, cashflows, ytm, frequency=frequency, compounding=compounding)
    clean_price = pv - accrued_interest
    macaulay_duration = sum_t_pv / pv
    modified_duration = -dpv / pv
    dollar_duration = -dpv
    dv01_exact = dollar_duration * 1e-4
    convexity = d2pv / pv
    dollar_convexity = d2pv

    # 4th-order central finite-difference cross-check on exact derivatives (maturity-scaled step)
    h1 = min(2e-4, 2e-3 / max(1.0, maturity))
    h2 = min(1e-3, 5e-3 / max(1.0, maturity))
    if compounding == "periodic":
        margin = ytm + float(frequency)
        h1 = min(h1, 0.2 * margin)
        h2 = min(h2, 0.2 * margin)
    p1_p2 = _bond_pv_and_derivatives(times, cashflows, ytm + 2.0 * h1, frequency=frequency, compounding=compounding)[0]
    p1_p1 = _bond_pv_and_derivatives(times, cashflows, ytm + h1, frequency=frequency, compounding=compounding)[0]
    p1_m1 = _bond_pv_and_derivatives(times, cashflows, ytm - h1, frequency=frequency, compounding=compounding)[0]
    p1_m2 = _bond_pv_and_derivatives(times, cashflows, ytm - 2.0 * h1, frequency=frequency, compounding=compounding)[0]
    fd_dpv = (-p1_p2 + 8.0 * p1_p1 - 8.0 * p1_m1 + p1_m2) / (12.0 * h1)

    p2_p2 = _bond_pv_and_derivatives(times, cashflows, ytm + 2.0 * h2, frequency=frequency, compounding=compounding)[0]
    p2_p1 = _bond_pv_and_derivatives(times, cashflows, ytm + h2, frequency=frequency, compounding=compounding)[0]
    p2_m1 = _bond_pv_and_derivatives(times, cashflows, ytm - h2, frequency=frequency, compounding=compounding)[0]
    p2_m2 = _bond_pv_and_derivatives(times, cashflows, ytm - 2.0 * h2, frequency=frequency, compounding=compounding)[0]
    fd_d2pv = (-p2_p2 + 16.0 * p2_p1 - 30.0 * pv + 16.0 * p2_m1 - p2_m2) / (12.0 * h2 * h2)
    fd_mod_dur_err = abs((-fd_dpv / pv) - modified_duration)
    fd_conv_err = abs((fd_d2pv / pv) - convexity)

    # Check quadratic convergence witness on Newton tail
    nr_errors = [abs(step["ytm"] - ytm) for step in nr_trace]
    quadratic_ratios: list[float] = []
    for k in range(len(nr_errors) - 1):
        ek, ek1 = nr_errors[k], nr_errors[k + 1]
        if ek > 1e-7 and ek1 > 1e-15:
            quadratic_ratios.append(float(ek1 / (ek * ek)))

    # Key-Rate DV01 vector
    default_tenors = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0]
    if payload.get("key_tenors") is not None:
        key_tenors = _as_float_list(
            payload["key_tenors"],
            "key_tenors",
            min_len=1,
            max_len=64,
            min_val=0.0,
            max_val=MAX_MATURITY_YEARS,
            strict_min=True,
            strictly_increasing=True,
        )
    else:
        key_tenors = [kt for kt in default_tenors if kt <= max(maturity * 1.5, 2.0)]
        if not key_tenors or key_tenors[-1] < maturity:
            key_tenors.append(float(maturity))
            key_tenors = sorted(set(key_tenors))

    if payload.get("zero_curve") is not None:
        zc = payload["zero_curve"]
        if not isinstance(zc, Mapping):
            raise FixedIncomeOracleError("INVALID_ZERO_CURVE", "`zero_curve` must be an object with `maturities` and `rates`.")
        zc_t = _as_float_list(zc.get("maturities"), "zero_curve.maturities", min_len=1, max_len=MAX_MATURITIES, min_val=0.0, strict_min=True, strictly_increasing=True)
        zc_r = _as_float_list(zc.get("rates"), "zero_curve.rates", min_len=len(zc_t), max_len=len(zc_t), min_val=-0.5, max_val=5.0)
        base_zeros = [float(np.interp(t, zc_t, zc_r)) for t in times]
    else:
        # Equivalent continuous flat zero rate from YTM
        z_flat = float(frequency) * math.log(1.0 + ytm / float(frequency)) if compounding == "periodic" else ytm
        base_zeros = [z_flat] * len(times)

    kr_report = _compute_key_rate_dv01(times, cashflows, base_zeros, key_tenors)

    ytm_rel_resid = ytm_resid / max(1.0, pv)
    verified = bool(
        ytm_rel_resid < 1e-13
        and fd_mod_dur_err < 1e-8
        and fd_conv_err < 1e-6
        and kr_report["sum_exact_vs_parallel_error"] < 1e-12
    )

    res: dict[str, Any] = {
        "ok": True,
        "verified": verified,
        "witness_type": "bond_analytics",
        "action": "bond_analytics",
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "inputs": {
            "face": float(face),
            "coupon_rate": float(coupon_rate),
            "maturity": float(maturity),
            "frequency": int(frequency),
            "compounding": compounding,
            "cashflow_times": times,
            "cashflows": cashflows,
            "base_zero_rates": base_zeros,
            "key_tenors": key_tenors,
        },
        "dirty_price": float(pv),
        "clean_price": float(clean_price),
        "accrued_interest": float(accrued_interest),
        "accrued_time_years": float(accrued_time),
        "ytm": float(ytm),
        "ytm_repricing_residual": float(ytm_resid),
        "ytm_roundtrip_error": float(ytm_roundtrip_err),
        "newton_iterations": len(nr_trace),
        "newton_trace": nr_trace,
        "quadratic_convergence_ratios": quadratic_ratios,
        "macaulay_duration": float(macaulay_duration),
        "modified_duration": float(modified_duration),
        "dollar_duration": float(dollar_duration),
        "dv01": float(dv01_exact),
        "convexity": float(convexity),
        "dollar_convexity": float(dollar_convexity),
        "fd_modified_duration_error": float(fd_mod_dur_err),
        "fd_convexity_error": float(fd_conv_err),
        "key_rate_dv01": kr_report,
    }
    return _attach_witness_digest(_sanitize_for_json(res))


# ---------------------------------------------------------------------------
# Subsystem 2B: Exact Redington Immunization Theorem Solver & Verifier
# ---------------------------------------------------------------------------


def _parse_cashflow_stream(raw_list: Any, name: str) -> tuple[list[float], list[float]]:
    if not isinstance(raw_list, (list, tuple)) or len(raw_list) == 0:
        raise FixedIncomeOracleError("INVALID_CASHFLOWS", f"`{name}` must be a non-empty list of cashflow dicts.")
    if len(raw_list) > MAX_CASHFLOWS:
        raise FixedIncomeOracleError("TOO_MANY_CASHFLOWS", f"`{name}` exceeds cap {MAX_CASHFLOWS}.")
    times: list[float] = []
    amounts: list[float] = []
    for idx, item in enumerate(raw_list):
        if not isinstance(item, Mapping):
            raise FixedIncomeOracleError("INVALID_CASHFLOWS", f"{name}[{idx}] must be an object with `time` and `amount`.")
        t = _as_float(item.get("time", item.get("maturity")), f"{name}[{idx}].time", min_val=0.0, max_val=MAX_MATURITY_YEARS, strict_min=True)
        amt = _as_float(item.get("amount", item.get("cashflow")), f"{name}[{idx}].amount", min_val=0.0, max_val=1e12, strict_min=True)
        times.append(t)
        amounts.append(amt)
    return times, amounts


def _bond_spec_to_cashflows(spec: Mapping[str, Any], idx: int) -> tuple[str, list[float], list[float]]:
    if not isinstance(spec, Mapping):
        raise FixedIncomeOracleError("INVALID_ASSET_BOND", f"asset_bonds[{idx}] must be an object.")
    bid = str(spec.get("id", f"asset_bond_{idx + 1}"))
    if "cashflows" in spec and isinstance(spec["cashflows"], (list, tuple)):
        ts, amts = _parse_cashflow_stream(spec["cashflows"], f"asset_bonds[{idx}].cashflows")
        return bid, ts, amts
    face = _as_float(spec.get("face", 100.0), f"asset_bonds[{idx}].face", min_val=0.0, max_val=1e9, strict_min=True)
    coupon_rate = _as_float(spec.get("coupon_rate", 0.0), f"asset_bonds[{idx}].coupon_rate", min_val=0.0, max_val=5.0)
    maturity = _as_float(spec.get("maturity"), f"asset_bonds[{idx}].maturity", min_val=0.0, max_val=MAX_MATURITY_YEARS, strict_min=True)
    freq = _as_int(spec.get("frequency", 2), f"asset_bonds[{idx}].frequency", min_val=1, max_val=12)
    if coupon_rate == 0.0:
        return bid, [maturity], [face]
    times, _ = _regular_schedule(maturity, freq)
    cpn = face * coupon_rate / float(freq)
    cfs = [cpn] * len(times)
    cfs[-1] += face
    return bid, times, cfs


def solve_redington_immunization(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Solve and/or verify Redington Immunization across parallel shocks in [-300, +300] bps."""
    y0 = _as_float(payload.get("base_yield", 0.05), "base_yield", min_val=-0.25, max_val=2.0)
    frequency = _as_int(payload.get("frequency", 2), "frequency", min_val=1, max_val=12)
    compounding = str(payload.get("compounding", "continuous")).strip().lower()
    if compounding not in ("continuous", "periodic"):
        raise FixedIncomeOracleError("INVALID_COMPOUNDING", "Compounding must be 'continuous' or 'periodic'.")
    if compounding == "periodic" and (1.0 + y0 / float(frequency)) <= 0.0:
        raise FixedIncomeOracleError("INVALID_YIELD", "base_yield makes 1 + y/m <= 0.")

    liab_t, liab_cf = _parse_cashflow_stream(payload.get("liabilities"), "liabilities")
    pv_l, dpv_l, d2pv_l, sum_t_l = _bond_pv_and_derivatives(liab_t, liab_cf, y0, frequency=frequency, compounding=compounding)
    mac_l = sum_t_l / pv_l
    mod_l = -dpv_l / pv_l
    conv_l = d2pv_l / pv_l

    solved_weights: list[dict[str, Any]] = []
    if payload.get("asset_cashflows") is not None:
        asset_t, asset_cf = _parse_cashflow_stream(payload["asset_cashflows"], "asset_cashflows")
    elif payload.get("asset_bonds") is not None:
        raw_bonds = payload["asset_bonds"]
        if not isinstance(raw_bonds, (list, tuple)) or len(raw_bonds) == 0:
            raise FixedIncomeOracleError("INVALID_ASSET_BOND", "`asset_bonds` must be a non-empty list.")
        if len(raw_bonds) > 32:
            raise FixedIncomeOracleError("TOO_MANY_BONDS", "`asset_bonds` exceeds cap 32.")

        parsed_bonds = [_bond_spec_to_cashflows(b, i) for i, b in enumerate(raw_bonds)]
        bond_metrics = []
        for bid, b_t, b_cf in parsed_bonds:
            bpv, bdpv, bd2pv, bsumt = _bond_pv_and_derivatives(b_t, b_cf, y0, frequency=frequency, compounding=compounding)
            bond_metrics.append({
                "id": bid,
                "times": b_t,
                "cashflows": b_cf,
                "pv": bpv,
                "mod_dur": -bdpv / bpv,
                "mac_dur": bsumt / bpv,
                "convexity": bd2pv / bpv,
            })

        weights_given = payload.get("weights")
        if weights_given is not None:
            weights = _as_float_list(weights_given, "weights", min_len=len(parsed_bonds), max_len=len(parsed_bonds), min_val=-1e9, max_val=1e9)
        else:
            if len(parsed_bonds) != 2:
                raise FixedIncomeOracleError(
                    "MISSING_WEIGHTS",
                    "Automatic Redington weight solver requires exactly 2 `asset_bonds` (or provide explicit `weights`).",
                )
            d1, d2 = bond_metrics[0]["mod_dur"], bond_metrics[1]["mod_dur"]
            if abs(d2 - d1) <= 1e-12:
                raise FixedIncomeOracleError(
                    "SINGULAR_DURATION_SYSTEM",
                    "The two asset bonds have identical modified duration; cannot solve duration-matching system.",
                )
            # Solve: w1 * PV1 + w2 * PV2 = PV_L,  w1 * PV1 * D1 + w2 * PV2 * D2 = PV_L * D_L
            mat = np.array(
                [
                    [bond_metrics[0]["pv"], bond_metrics[1]["pv"]],
                    [bond_metrics[0]["pv"] * d1, bond_metrics[1]["pv"] * d2],
                ],
                dtype=float,
            )
            rhs = np.array([pv_l, pv_l * mod_l], dtype=float)
            sol = np.linalg.solve(mat, rhs)
            weights = [float(sol[0]), float(sol[1])]

        # Aggregate weighted asset cashflows by time
        agg: dict[float, float] = {}
        for bm, w in zip(bond_metrics, weights):
            solved_weights.append({
                "id": bm["id"],
                "units": float(w),
                "unit_pv": float(bm["pv"]),
                "position_pv": float(w * bm["pv"]),
                "modified_duration": float(bm["mod_dur"]),
                "convexity": float(bm["convexity"]),
            })
            for t, cf in zip(bm["times"], bm["cashflows"]):
                key = round(t, 12)
                agg[key] = agg.get(key, 0.0) + w * cf
        asset_t = sorted(agg.keys())
        asset_cf = [agg[t] for t in asset_t]
    else:
        raise FixedIncomeOracleError("MISSING_PARAMETER", "Provide `asset_bonds` or `asset_cashflows`.")

    pv_a, dpv_a, d2pv_a, sum_t_a = _bond_pv_and_derivatives(asset_t, asset_cf, y0, frequency=frequency, compounding=compounding)
    if pv_a <= 0.0:
        raise FixedIncomeOracleError("NON_POSITIVE_ASSET_PV", "Asset portfolio present value must be > 0.")
    mac_a = sum_t_a / pv_a
    mod_a = -dpv_a / pv_a
    conv_a = d2pv_a / pv_a

    # Redington conditions
    pv_diff = abs(pv_a - pv_l)
    dur_diff = abs(mod_a - mod_l)
    conv_advantage = conv_a - conv_l
    pv_matched = bool(pv_diff <= 1e-10 * max(1.0, pv_l))
    duration_matched = bool(dur_diff <= 1e-10)
    convexity_greater = bool(conv_advantage > 1e-10)
    redington_local_conditions = bool(pv_matched and duration_matched and convexity_greater)

    # Parallel yield shock sweep across [-300, +300] bps
    if payload.get("shock_bps_grid") is not None:
        shock_bps_list = _as_float_list(
            payload["shock_bps_grid"],
            "shock_bps_grid",
            min_len=3,
            max_len=MAX_SHOCK_POINTS,
            min_val=-1000.0,
            max_val=1000.0,
        )
    else:
        shock_bps_list = [float(b) for b in range(-300, 301, 10)]

    shock_results: list[dict[str, Any]] = []
    min_surplus = float("inf")
    worst_shock_bps = 0.0
    for bps in shock_bps_list:
        dy = bps * 1e-4
        y_s = y0 + dy
        if compounding == "periodic" and (1.0 + y_s / float(frequency)) <= 1e-9:
            continue
        pva_s = _bond_pv_and_derivatives(asset_t, asset_cf, y_s, frequency=frequency, compounding=compounding)[0]
        pvl_s = _bond_pv_and_derivatives(liab_t, liab_cf, y_s, frequency=frequency, compounding=compounding)[0]
        surplus = pva_s - pvl_s
        if surplus < min_surplus:
            min_surplus = surplus
            worst_shock_bps = bps
        shock_results.append({
            "shock_bps": float(bps),
            "shocked_yield": float(y_s),
            "asset_pv": float(pva_s),
            "liability_pv": float(pvl_s),
            "net_surplus": float(surplus),
        })

    surplus_non_negative = bool(min_surplus >= -1e-10 * max(1.0, pv_l))
    all_long_only = all(item["units"] >= -1e-12 for item in solved_weights) if solved_weights else all(c >= -1e-12 for c in asset_cf)
    immunized = bool(redington_local_conditions and surplus_non_negative)

    res: dict[str, Any] = {
        "ok": True,
        "verified": True,
        "witness_type": "redington_immunization",
        "action": "redington_immunization",
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "inputs": {
            "base_yield": float(y0),
            "frequency": int(frequency),
            "compounding": compounding,
            "liabilities": [{"time": float(t), "amount": float(c)} for t, c in zip(liab_t, liab_cf)],
            "asset_cashflows": [{"time": float(t), "amount": float(c)} for t, c in zip(asset_t, asset_cf)],
            "shock_bps_grid": [float(b) for b in shock_bps_list],
        },
        "solved_bond_weights": solved_weights,
        "all_long_only": bool(all_long_only),
        "liability_metrics": {
            "pv": float(pv_l),
            "macaulay_duration": float(mac_l),
            "modified_duration": float(mod_l),
            "convexity": float(conv_l),
            "dollar_convexity": float(d2pv_l),
        },
        "asset_metrics": {
            "pv": float(pv_a),
            "macaulay_duration": float(mac_a),
            "modified_duration": float(mod_a),
            "convexity": float(conv_a),
            "dollar_convexity": float(d2pv_a),
        },
        "redington_checks": {
            "pv_diff": float(pv_diff),
            "duration_diff": float(dur_diff),
            "convexity_advantage": float(conv_advantage),
            "pv_matched": pv_matched,
            "duration_matched": duration_matched,
            "convexity_greater": convexity_greater,
            "redington_local_conditions": redington_local_conditions,
            "min_surplus_over_shocks": float(min_surplus),
            "worst_shock_bps": float(worst_shock_bps),
            "surplus_non_negative_across_shocks": surplus_non_negative,
        },
        "immunized": immunized,
        "shock_profile": shock_results,
    }
    return _attach_witness_digest(_sanitize_for_json(res))


# ---------------------------------------------------------------------------
# Subsystem 3: Nelson-Siegel & Nelson-Siegel-Svensson (NSS) Fitting & Parity
# ---------------------------------------------------------------------------


def _ns_loadings(t: float, tau: float) -> tuple[float, float, float, float]:
    """Numerically stable NS/NSS spot & forward basis loadings for x = t / tau.

    Returns (L1_spot, L2_spot, F1_fwd, F2_fwd) where:
      L1(x) = (1 - exp(-x)) / x
      L2(x) = L1(x) - exp(-x)
      F1(x) = exp(-x)
      F2(x) = x * exp(-x)
    """
    x = t / tau
    if x < 1e-5:
        ex = math.exp(-x)
        # Taylor expansions avoiding 0/0 cancellation
        l1 = 1.0 - x / 2.0 + (x * x) / 6.0 - (x ** 3) / 24.0 + (x ** 4) / 120.0 - (x ** 5) / 720.0
        l2 = x / 2.0 - (x * x) / 3.0 + (x ** 3) / 8.0 - (x ** 4) / 30.0 + (x ** 5) / 144.0
        return l1, l2, ex, x * ex
    ex = math.exp(-x)
    l1 = (1.0 - ex) / x
    l2 = l1 - ex
    return l1, l2, ex, x * ex


def _nss_eval_point(
    t: float,
    beta0: float,
    beta1: float,
    beta2: float,
    tau1: float,
    beta3: float = 0.0,
    tau2: float = 1.0,
    *,
    is_nss: bool = True,
) -> tuple[float, float, float]:
    """Return (spot_yield y(t), inst_forward f(t), dy/dt) analytically."""
    l1_1, l2_1, f1_1, f2_1 = _ns_loadings(t, tau1)
    y = beta0 + beta1 * l1_1 + beta2 * l2_1
    f = beta0 + beta1 * f1_1 + beta2 * f2_1
    # Exact analytical derivative: t * y'(t) = f(t) - y(t)
    # Compute y'(t) explicitly from basis derivatives to independently check f(t) == y(t) + t*y'(t):
    # d/dt L1(t/tau) = -L2(t/tau) / t,  d/dt L2(t/tau) = (f2(t/tau) - L2(t/tau)) / t
    # Using exact small-x Taylor for dL1/dx and dL2/dx:
    x1 = t / tau1
    if x1 < 1e-5:
        dl1_dx1 = -0.5 + x1 / 3.0 - (x1 * x1) / 8.0 + (x1 ** 3) / 30.0
        dl2_dx1 = 0.5 - (2.0 / 3.0) * x1 + (3.0 / 8.0) * (x1 * x1) - (4.0 / 30.0) * (x1 ** 3)
    else:
        dl1_dx1 = -l2_1 / x1
        dl2_dx1 = (f2_1 - l2_1) / x1
    dy_dt = (beta1 * dl1_dx1 + beta2 * dl2_dx1) / tau1

    if is_nss:
        _, l2_2, _, f2_2 = _ns_loadings(t, tau2)
        y += beta3 * l2_2
        f += beta3 * f2_2
        x2 = t / tau2
        if x2 < 1e-5:
            dl2_dx2 = 0.5 - (2.0 / 3.0) * x2 + (3.0 / 8.0) * (x2 * x2) - (4.0 / 30.0) * (x2 ** 3)
        else:
            dl2_dx2 = (f2_2 - l2_2) / x2
        dy_dt += (beta3 * dl2_dx2) / tau2

    return y, f, dy_dt


def _nss_quadrature_spot(
    t: float,
    beta0: float,
    beta1: float,
    beta2: float,
    tau1: float,
    beta3: float = 0.0,
    tau2: float = 1.0,
    *,
    is_nss: bool = True,
) -> float:
    """Compute (1/T) * int_0^T f(u) du via 64-point Gauss-Legendre quadrature."""
    u = 0.5 * t * (_GL64_X + 1.0)
    w = 0.5 * _GL64_W  # already divided by T since (T/2)/T = 0.5
    x1 = u / tau1
    f_vals = beta0 + beta1 * np.exp(-x1) + beta2 * x1 * np.exp(-x1)
    if is_nss:
        x2 = u / tau2
        f_vals = f_vals + beta3 * x2 * np.exp(-x2)
    return float(np.dot(w, f_vals))


def _nss_design_matrix(maturities: np.ndarray, tau1: float, tau2: float | None) -> np.ndarray:
    n = len(maturities)
    cols = 4 if tau2 is not None else 3
    X = np.ones((n, cols), dtype=float)
    for i, t in enumerate(maturities):
        l1_1, l2_1, _, _ = _ns_loadings(float(t), tau1)
        X[i, 1] = l1_1
        X[i, 2] = l2_1
        if tau2 is not None:
            _, l2_2, _, _ = _ns_loadings(float(t), tau2)
            X[i, 3] = l2_2
    return X


def _nss_lm_fit(
    maturities: np.ndarray,
    yields: np.ndarray,
    weights: np.ndarray,
    *,
    is_nss: bool,
    initial_params: Mapping[str, Any] | None = None,
) -> tuple[dict[str, float], int, float]:
    """Variable-Projection grid initialization + Damped Gauss-Newton (LM) with exact Jacobian."""
    sqrt_w = np.sqrt(weights)
    t_min = float(np.min(maturities))
    t_max = float(np.max(maturities))

    def solve_betas(tau1: float, tau2: float | None) -> tuple[np.ndarray, float]:
        X = _nss_design_matrix(maturities, tau1, tau2)
        Xw = X * sqrt_w[:, None]
        yw = yields * sqrt_w
        beta, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
        resid = (X @ beta - yields) * sqrt_w
        return beta, float(np.dot(resid, resid))

    def resid_and_jac(th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(maturities)
        if is_nss:
            b0, b1, b2, b3, lt1, lt2 = th
            tau1 = math.exp(max(-8.0, min(4.5, float(lt1))))
            tau2 = math.exp(max(-8.0, min(4.5, float(lt2))))
            J = np.zeros((n, 6), dtype=float)
            r = np.zeros(n, dtype=float)
            for i, t in enumerate(maturities):
                tf = float(t)
                l1_1, l2_1, _, f2_1 = _ns_loadings(tf, tau1)
                _, l2_2, _, f2_2 = _ns_loadings(tf, tau2)
                pred = b0 + b1 * l1_1 + b2 * l2_1 + b3 * l2_2
                sw = float(sqrt_w[i])
                r[i] = (pred - float(yields[i])) * sw
                J[i, 0] = 1.0 * sw
                J[i, 1] = l1_1 * sw
                J[i, 2] = l2_1 * sw
                J[i, 3] = l2_2 * sw
                J[i, 4] = (b1 * l2_1 + b2 * (l2_1 - f2_1)) * sw
                J[i, 5] = (b3 * (l2_2 - f2_2)) * sw
            return r, J
        b0, b1, b2, lt1 = th
        tau1 = math.exp(max(-8.0, min(4.5, float(lt1))))
        J = np.zeros((n, 4), dtype=float)
        r = np.zeros(n, dtype=float)
        for i, t in enumerate(maturities):
            tf = float(t)
            l1_1, l2_1, _, f2_1 = _ns_loadings(tf, tau1)
            pred = b0 + b1 * l1_1 + b2 * l2_1
            sw = float(sqrt_w[i])
            r[i] = (pred - float(yields[i])) * sw
            J[i, 0] = 1.0 * sw
            J[i, 1] = l1_1 * sw
            J[i, 2] = l2_1 * sw
            J[i, 3] = (b1 * l2_1 + b2 * (l2_1 - f2_1)) * sw
        return r, J

    def run_lm(start_theta: np.ndarray) -> tuple[np.ndarray, int, float, np.ndarray]:
        th = start_theta.copy()
        lam = 1e-3
        r, J = resid_and_jac(th)
        cost = 0.5 * float(np.dot(r, r))
        iters = 0
        for it in range(1, 251):
            iters = it
            g = J.T @ r
            if float(np.max(np.abs(g))) < 1e-16 or cost < 1e-32:
                break
            H = J.T @ J
            diag_scale = np.maximum(np.diag(H), 1e-8)
            accepted = False
            converged_step = False
            for _ in range(30):
                A = H + lam * np.diag(diag_scale)
                try:
                    step = -np.linalg.solve(A, g)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                # Trust-region cap on log-tau step to prevent jumping into tau -> inf ridge
                if is_nss:
                    step[4] = max(-0.75, min(0.75, float(step[4])))
                    step[5] = max(-0.75, min(0.75, float(step[5])))
                else:
                    step[3] = max(-0.75, min(0.75, float(step[3])))
                cand = th + step
                if is_nss:
                    cand[4] = max(-6.0, min(4.2, float(cand[4])))
                    cand[5] = max(-6.0, min(4.2, float(cand[5])))
                else:
                    cand[3] = max(-6.0, min(4.2, float(cand[3])))
                r_cand, J_cand = resid_and_jac(cand)
                cost_cand = 0.5 * float(np.dot(r_cand, r_cand))
                if cost_cand < cost:
                    rel_imp = (cost - cost_cand) / max(cost, 1e-32)
                    th = cand
                    r, J = r_cand, J_cand
                    cost = cost_cand
                    lam = max(lam * 0.25, 1e-15)
                    accepted = True
                    if float(np.linalg.norm(step)) < 1e-14 and rel_imp < 1e-15:
                        converged_step = True
                    break
                lam = min(lam * 5.0, 1e14)
            if not accepted or converged_step:
                break
        return th, iters, cost, r

    starts: list[np.ndarray] = []
    if initial_params is not None:
        tau1_init = _as_float(initial_params.get("tau1", 1.5), "initial_params.tau1", min_val=1e-4, max_val=100.0, strict_min=True)
        tau2_init = _as_float(initial_params.get("tau2", 5.0), "initial_params.tau2", min_val=1e-4, max_val=100.0, strict_min=True) if is_nss else None
        if all(k in initial_params for k in ("beta0", "beta1", "beta2")) and (not is_nss or "beta3" in initial_params):
            b0 = _as_float(initial_params["beta0"], "initial_params.beta0", min_val=-5.0, max_val=5.0)
            b1 = _as_float(initial_params["beta1"], "initial_params.beta1", min_val=-5.0, max_val=5.0)
            b2 = _as_float(initial_params["beta2"], "initial_params.beta2", min_val=-5.0, max_val=5.0)
            if is_nss:
                b3 = _as_float(initial_params["beta3"], "initial_params.beta3", min_val=-5.0, max_val=5.0)
                starts.append(np.array([b0, b1, b2, b3, math.log(tau1_init), math.log(tau2_init)], dtype=float))
            else:
                starts.append(np.array([b0, b1, b2, math.log(tau1_init)], dtype=float))
        else:
            b_init, _ = solve_betas(tau1_init, tau2_init)
            if is_nss:
                starts.append(np.array([b_init[0], b_init[1], b_init[2], b_init[3], math.log(tau1_init), math.log(tau2_init)], dtype=float))
            else:
                starts.append(np.array([b_init[0], b_init[1], b_init[2], math.log(tau1_init)], dtype=float))
    else:
        # Multi-start Variable-Projection grid to escape NSS multi-modality (tau2 -> inf ridge)
        tau_grid = np.geomspace(max(0.15, 0.25 * t_min), min(25.0, max(1.5 * t_max, 12.0)), 24 if not is_nss else 14)
        grid_cands: list[tuple[float, np.ndarray]] = []
        if not is_nss:
            for t1 in tau_grid:
                beta, sse = solve_betas(float(t1), None)
                grid_cands.append((sse, np.array([beta[0], beta[1], beta[2], math.log(float(t1))], dtype=float)))
        else:
            for i, t1 in enumerate(tau_grid):
                for j in range(i + 1, len(tau_grid)):
                    t2 = float(tau_grid[j])
                    beta, sse = solve_betas(float(t1), t2)
                    grid_cands.append((sse, np.array([beta[0], beta[1], beta[2], beta[3], math.log(float(t1)), math.log(t2)], dtype=float)))
        grid_cands.sort(key=lambda pair: pair[0])
        # Pick top diverse starts separated in log-tau space
        for _, cand_th in grid_cands:
            if len(starts) >= (3 if not is_nss else 6):
                break
            lt_new = cand_th[4:] if is_nss else cand_th[3:]
            if all(float(np.linalg.norm(lt_new - (s[4:] if is_nss else s[3:]))) > 0.35 for s in starts):
                starts.append(cand_th)
        if not starts:
            starts.append(grid_cands[0][1])

    best_cost = float("inf")
    theta = starts[0]
    iters = 0
    r = np.zeros_like(yields)
    for st in starts:
        th_c, it_c, cost_c, r_c = run_lm(st)
        if cost_c < best_cost:
            best_cost = cost_c
            theta, iters, r = th_c, it_c, r_c
            if best_cost < 1e-26:
                break

    if is_nss:
        out_params = {
            "beta0": float(theta[0]),
            "beta1": float(theta[1]),
            "beta2": float(theta[2]),
            "beta3": float(theta[3]),
            "tau1": float(math.exp(float(theta[4]))),
            "tau2": float(math.exp(float(theta[5]))),
        }
    else:
        out_params = {
            "beta0": float(theta[0]),
            "beta1": float(theta[1]),
            "beta2": float(theta[2]),
            "tau1": float(math.exp(float(theta[3]))),
        }
    rmse = math.sqrt(float(np.mean((r / sqrt_w) ** 2)))
    return out_params, iters, float(rmse)


def solve_nelson_siegel_svensson(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Nelson-Siegel / NSS curve evaluator & damped Gauss-Newton fitter with integral verification."""
    model = str(payload.get("model", "nss")).strip().lower()
    if model not in ("ns", "nelson_siegel", "nss", "nelson_siegel_svensson"):
        raise FixedIncomeOracleError("INVALID_MODEL", f"Unsupported model {model!r}; use 'ns' or 'nss'.")
    is_nss = model in ("nss", "nelson_siegel_svensson")
    mode = str(payload.get("mode", "fit" if "observed_yields" in payload else "evaluate")).strip().lower()
    if mode not in ("evaluate", "fit"):
        raise FixedIncomeOracleError("INVALID_MODE", f"Mode must be 'evaluate' or 'fit' (got {mode!r}).")

    maturities = _as_float_list(
        payload.get("maturities"),
        "maturities",
        min_len=1 if mode == "evaluate" else (6 if is_nss else 4),
        max_len=MAX_MATURITIES,
        min_val=0.0,
        max_val=MAX_MATURITY_YEARS,
        strict_min=True,
        strictly_increasing=True,
    )

    fit_info: dict[str, Any] | None = None
    if mode == "fit":
        obs_yields = _as_float_list(
            payload.get("observed_yields"),
            "observed_yields",
            min_len=len(maturities),
            max_len=len(maturities),
            min_val=-0.5,
            max_val=5.0,
        )
        if payload.get("weights") is not None:
            weights = _as_float_list(
                payload["weights"],
                "weights",
                min_len=len(maturities),
                max_len=len(maturities),
                min_val=0.0,
                max_val=1e9,
                strict_min=True,
            )
        else:
            weights = [1.0] * len(maturities)
        init_p = payload.get("initial_params")
        if init_p is not None and not isinstance(init_p, Mapping):
            raise FixedIncomeOracleError("INVALID_PARAMS", "`initial_params` must be an object.")
        params, lm_iters, rmse = _nss_lm_fit(
            np.array(maturities, dtype=float),
            np.array(obs_yields, dtype=float),
            np.array(weights, dtype=float),
            is_nss=is_nss,
            initial_params=init_p,
        )
        fit_info = {
            "observed_yields": obs_yields,
            "lm_iterations": int(lm_iters),
            "rmse": float(rmse),
            "max_abs_fit_error": 0.0,  # filled below
        }
    else:
        raw_p = payload.get("params")
        if not isinstance(raw_p, Mapping):
            raise FixedIncomeOracleError("MISSING_PARAMETER", "`params` dict is required in evaluate mode.")
        params = {
            "beta0": _as_float(raw_p.get("beta0"), "params.beta0", min_val=-5.0, max_val=5.0),
            "beta1": _as_float(raw_p.get("beta1"), "params.beta1", min_val=-5.0, max_val=5.0),
            "beta2": _as_float(raw_p.get("beta2"), "params.beta2", min_val=-5.0, max_val=5.0),
            "tau1": _as_float(raw_p.get("tau1"), "params.tau1", min_val=0.0, max_val=200.0, strict_min=True),
        }
        if is_nss:
            params["beta3"] = _as_float(raw_p.get("beta3"), "params.beta3", min_val=-5.0, max_val=5.0)
            params["tau2"] = _as_float(raw_p.get("tau2"), "params.tau2", min_val=0.0, max_val=200.0, strict_min=True)

    b0 = params["beta0"]
    b1 = params["beta1"]
    b2 = params["beta2"]
    t1 = params["tau1"]
    b3 = params.get("beta3", 0.0)
    t2 = params.get("tau2", 1.0)

    spot_yields: list[float] = []
    forward_rates: list[float] = []
    discount_factors: list[float] = []
    quad_spot_yields: list[float] = []
    integral_errors: list[float] = []
    differential_errors: list[float] = []

    for T in maturities:
        y, f, dy_dt = _nss_eval_point(T, b0, b1, b2, t1, b3, t2, is_nss=is_nss)
        y_quad = _nss_quadrature_spot(T, b0, b1, b2, t1, b3, t2, is_nss=is_nss)
        int_err = abs(y - y_quad)
        diff_err = abs(f - (y + T * dy_dt))
        spot_yields.append(float(y))
        forward_rates.append(float(f))
        discount_factors.append(float(math.exp(-y * T)))
        quad_spot_yields.append(float(y_quad))
        integral_errors.append(float(int_err))
        differential_errors.append(float(diff_err))

    max_int_err = float(max(integral_errors))
    max_diff_err = float(max(differential_errors))
    if fit_info is not None:
        obs = fit_info["observed_yields"]
        fit_info["max_abs_fit_error"] = float(max(abs(y - o) for y, o in zip(spot_yields, obs)))

    integral_verified = bool(max_int_err < 1e-12 and max_diff_err < 1e-12)

    res: dict[str, Any] = {
        "ok": True,
        "verified": integral_verified,
        "witness_type": "nelson_siegel_svensson",
        "action": "nelson_siegel_svensson",
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "model": "nss" if is_nss else "ns",
        "mode": mode,
        "maturities": maturities,
        "params": params,
        "spot_yields": spot_yields,
        "forward_rates": forward_rates,
        "discount_factors": discount_factors,
        "quadrature_spot_yields": quad_spot_yields,
        "max_spot_forward_integral_error": max_int_err,
        "max_differential_identity_error": max_diff_err,
        "short_rate_limit_y0": float(b0 + b1),
        "long_rate_limit_y_inf": float(b0),
        "fit_report": fit_info,
    }
    return _attach_witness_digest(_sanitize_for_json(res))


# ---------------------------------------------------------------------------
# Subsystem 4: Vasicek & Hull-White One-Factor Affine Term-Structure Oracle
# ---------------------------------------------------------------------------


def _vasicek_AB(
    t: float,
    T: float,
    kappa: float,
    theta: float,
    sigma: float,
) -> tuple[float, float, float, float]:
    """Closed-form Vasicek (A, B, ln_A, dB_dt, dlnA_dt) -> returns (A, B, B_t, lnA_t)."""
    tau = T - t
    if tau < 0.0:
        raise FixedIncomeOracleError("INVERTED_MATURITY", f"T={T} must be >= t={t}.")
    if tau == 0.0:
        return 1.0, 0.0, -1.0, 0.0
    kt = kappa * tau
    ex = math.exp(-kt)
    if kt < 1e-3:
        # Cancellation-free power series for B(tau), ln A(tau), and d(ln A)/dtau as kappa*tau -> 0
        # B(tau) = tau * sum_{m=0}^8 (-kt)^m / (m+1)!
        b_series = 0.0
        ib_series = 0.0
        ib2_series = 0.0
        fact = 1.0
        pow_kt = 1.0
        for m in range(9):
            sign = 1.0 if (m % 2 == 0) else -1.0
            fact_m1 = fact * (m + 1)
            fact_m2 = fact_m1 * (m + 2)
            b_series += sign * pow_kt / fact_m1
            ib_series += sign * pow_kt / fact_m2
            # ((1 - e^{-u})/u)^2 = sum_{m>=0} (-1)^m (2^{m+2} - 2) / (m+2)! u^m
            ib2_series += sign * ((2 ** (m + 2)) - 2.0) * pow_kt / (fact_m2 * (m + 3))
            fact = fact_m1
            pow_kt *= kt
        B = tau * b_series
        ln_A = -kappa * theta * (tau * tau) * ib_series + 0.5 * (sigma * sigma) * (tau ** 3) * ib2_series
        B_t = -ex
        dlnA_dtau = -kappa * theta * B + 0.5 * (sigma * sigma) * (B * B)
        lnA_t = -dlnA_dtau
        return float(math.exp(ln_A)), float(B), float(B_t), float(lnA_t)

    B = (1.0 - ex) / kappa
    ln_A = (theta - (sigma * sigma) / (2.0 * kappa * kappa)) * (B - tau) - (sigma * sigma) / (4.0 * kappa) * (B * B)
    A = math.exp(ln_A)
    # Exact time derivatives (d/dt = -d/dtau):
    B_t = -ex  # = kappa * B - 1
    # d(ln A)/dtau = (theta - sigma^2/(2 kappa^2)) * (ex - 1) - (sigma^2/(2 kappa)) * B * ex
    dlnA_dtau = (theta - (sigma * sigma) / (2.0 * kappa * kappa)) * (ex - 1.0) - (sigma * sigma) / (2.0 * kappa) * B * ex
    lnA_t = -dlnA_dtau
    return float(A), float(B), float(B_t), float(lnA_t)


def _vasicek_riccati_rk4(
    t: float,
    T: float,
    kappa: float,
    theta: float,
    sigma: float,
    n_steps: int = 200,
) -> tuple[float, float]:
    """Independently integrate Vasicek Riccati ODE backward from s=T to s=t via RK4.

    ODEs in tau = T - s from tau=0 to tau=T-t:
      dB/dtau = 1 - kappa * B,                 B(0) = 0
      d(ln A)/dtau = -kappa*theta*B + 0.5*sigma^2*B^2,  ln A(0) = 0
    """
    tau_total = T - t
    if tau_total <= 0.0:
        return 1.0, 0.0
    h = tau_total / float(n_steps)
    B = 0.0
    lnA = 0.0

    def rhs(b_val: float) -> tuple[float, float]:
        return 1.0 - kappa * b_val, -kappa * theta * b_val + 0.5 * sigma * sigma * b_val * b_val

    for _ in range(n_steps):
        k1_b, k1_a = rhs(B)
        k2_b, k2_a = rhs(B + 0.5 * h * k1_b)
        k3_b, k3_a = rhs(B + 0.5 * h * k2_b)
        k4_b, k4_a = rhs(B + h * k3_b)
        B += (h / 6.0) * (k1_b + 2.0 * k2_b + 2.0 * k3_b + k4_b)
        lnA += (h / 6.0) * (k1_a + 2.0 * k2_a + 2.0 * k3_a + k4_a)
    return float(math.exp(lnA)), float(B)


def _market_curve_eval(curve_spec: Mapping[str, Any], t: float) -> tuple[float, float, float]:
    """Evaluate market initial curve -> (P^M(0, t), f^M(0, t), df^M/dt(0, t))."""
    ctype = str(curve_spec.get("type", "vasicek")).strip().lower()
    if t <= 0.0:
        if ctype == "flat":
            r = float(curve_spec["rate"])
            return 1.0, r, 0.0
        if ctype == "vasicek":
            r0 = float(curve_spec["r0"])
            kappa = float(curve_spec["kappa"])
            theta = float(curve_spec["theta"])
            return 1.0, r0, kappa * (theta - r0)
        if ctype in ("ns", "nss"):
            b0 = float(curve_spec["beta0"])
            b1 = float(curve_spec["beta1"])
            b2 = float(curve_spec["beta2"])
            t1 = float(curve_spec["tau1"])
            b3 = float(curve_spec.get("beta3", 0.0))
            t2 = float(curve_spec.get("tau2", 1.0))
            df0 = (-b1 + b2) / t1 + (b3 / t2 if ctype == "nss" else 0.0)
            return 1.0, b0 + b1, df0
        raise FixedIncomeOracleError("INVALID_CURVE_TYPE", f"Unsupported initial curve type {ctype!r}.")

    if ctype == "flat":
        r = float(curve_spec["rate"])
        return math.exp(-r * t), r, 0.0
    if ctype == "vasicek":
        r0 = float(curve_spec["r0"])
        kappa = float(curve_spec["kappa"])
        theta = float(curve_spec["theta"])
        sigma = float(curve_spec["sigma"])
        A, B, _, _ = _vasicek_AB(0.0, t, kappa, theta, sigma)
        P = A * math.exp(-B * r0)
        # f^M(0, t) = -d/dt ln P(0, t) = -(dlnA/dt) + (dB/dt)*r0 = theta*(1 - e^{-kt}) + r0*e^{-kt} - sigma^2/(2 k^2)*(1 - e^{-kt})^2
        ex = math.exp(-kappa * t)
        f = theta * (1.0 - ex) + r0 * ex - (sigma * sigma / (2.0 * kappa * kappa)) * ((1.0 - ex) ** 2)
        df = kappa * (theta - r0) * ex - (sigma * sigma / kappa) * (1.0 - ex) * ex
        return float(P), float(f), float(df)
    if ctype in ("ns", "nss"):
        b0 = float(curve_spec["beta0"])
        b1 = float(curve_spec["beta1"])
        b2 = float(curve_spec["beta2"])
        t1 = float(curve_spec["tau1"])
        b3 = float(curve_spec.get("beta3", 0.0))
        t2 = float(curve_spec.get("tau2", 1.0))
        is_nss = ctype == "nss"
        y, f, _ = _nss_eval_point(t, b0, b1, b2, t1, b3, t2, is_nss=is_nss)
        # df/dt analytically
        x1 = t / t1
        df = (-b1 / t1) * math.exp(-x1) + (b2 / t1) * (1.0 - x1) * math.exp(-x1)
        if is_nss:
            x2 = t / t2
            df += (b3 / t2) * (1.0 - x2) * math.exp(-x2)
        return float(math.exp(-y * t)), float(f), float(df)
    raise FixedIncomeOracleError("INVALID_CURVE_TYPE", f"Unsupported initial curve type {ctype!r}.")


def _hull_white_AB(
    t: float,
    T: float,
    a: float,
    sigma: float,
    curve_spec: Mapping[str, Any],
) -> tuple[float, float, float, float, float]:
    """Closed-form Hull-White (A_HW, B, B_t, lnA_t, theta_HW(t))."""
    tau = T - t
    if tau < 0.0:
        raise FixedIncomeOracleError("INVERTED_MATURITY", f"T={T} must be >= t={t}.")
    P0T, _, _ = _market_curve_eval(curve_spec, T)
    P0t, f0t, df0t = _market_curve_eval(curve_spec, t)
    ex_tau = math.exp(-a * tau)
    B = (1.0 - ex_tau) / a if a * tau >= 1e-5 else tau * (1.0 - 0.5 * a * tau + (a * tau) ** 2 / 6.0)
    ex_2at = math.exp(-2.0 * a * t)
    ln_A = math.log(P0T / P0t) + B * f0t - (sigma * sigma / (4.0 * a)) * (1.0 - ex_2at) * (B * B)
    A = math.exp(ln_A)
    B_t = -ex_tau  # = a * B - 1
    theta_t = df0t + a * f0t + (sigma * sigma / (2.0 * a)) * (1.0 - ex_2at)
    # Analytical d(ln A)/dt = theta_t * B - 0.5 * sigma^2 * B^2
    lnA_t = (
        f0t
        + B_t * f0t
        + B * df0t
        - (sigma * sigma / (4.0 * a)) * (2.0 * a * ex_2at * B * B + (1.0 - ex_2at) * 2.0 * B * B_t)
    )
    return float(A), float(B), float(B_t), float(lnA_t), float(theta_t)


def _jamshidian_zcb_option(
    P_t_To: float,
    P_t_Tb: float,
    t: float,
    T_o: float,
    T_b: float,
    strike: float,
    kappa: float,
    sigma: float,
    face: float = 1.0,
) -> dict[str, float]:
    """Exact Jamshidian (1989) European call & put on a zero-coupon bond."""
    tau_o = T_o - t
    tau_b = T_b - T_o
    if tau_o <= 0.0 or tau_b <= 0.0:
        raise FixedIncomeOracleError("INVALID_OPTION_MATURITIES", "Require t < T_o < T_b for ZCB option.")
    if strike <= 0.0 or face <= 0.0:
        raise FixedIncomeOracleError("NON_POSITIVE_STRIKE", "Option strike and face must be > 0.")

    B_ob = (1.0 - math.exp(-kappa * tau_b)) / kappa if kappa * tau_b >= 1e-5 else tau_b * (1.0 - 0.5 * kappa * tau_b)
    v_r = (1.0 - math.exp(-2.0 * kappa * tau_o)) / (2.0 * kappa) if 2.0 * kappa * tau_o >= 1e-5 else tau_o * (1.0 - kappa * tau_o)
    sigma_p = sigma * math.sqrt(max(v_r, 0.0)) * B_ob
    if sigma_p <= 1e-15:
        call = max(face * P_t_Tb - strike * P_t_To, 0.0)
        put = max(strike * P_t_To - face * P_t_Tb, 0.0)
        h = 0.0
    else:
        h = math.log((face * P_t_Tb) / (strike * P_t_To)) / sigma_p + 0.5 * sigma_p
        call = face * P_t_Tb * _norm_cdf(h) - strike * P_t_To * _norm_cdf(h - sigma_p)
        put = strike * P_t_To * _norm_cdf(-h + sigma_p) - face * P_t_Tb * _norm_cdf(-h)
    parity_err = abs((call - put) - (face * P_t_Tb - strike * P_t_To))
    return {
        "call_price": float(call),
        "put_price": float(put),
        "sigma_p": float(sigma_p),
        "h": float(h),
        "put_call_parity_residual": float(parity_err),
    }


def _hull_white_trinomial_tree(
    a: float,
    sigma: float,
    curve_spec: Mapping[str, Any],
    T_o: float,
    T_b: float,
    strike: float,
    face: float,
    n_steps: int,
) -> dict[str, Any]:
    """Hull-White (1994) two-stage recombinant trinomial tree with exact Arrow-Debreu calibration.

    Matches market discount factors P^M(0, t_m) to machine precision (< 1e-13) and
    prices both zero-coupon bonds and European ZCB call/put options via backward induction.
    """
    # Choose exact rational step alignment so both T_o and T_b are exact grid nodes when possible
    ratio = T_o / T_b
    frac = Fraction(ratio).limit_denominator(100)
    exact_grid_alignment = abs(float(frac) - ratio) < 1e-9
    if exact_grid_alignment:
        q = frac.denominator
        mult = max(1, int(round(n_steps / q)))
        n_total = mult * q
        if n_total > MAX_TREE_STEPS:
            n_total = max(q, (MAX_TREE_STEPS // q) * q)
        i_o = (n_total // q) * frac.numerator
        dt = T_b / float(n_total)
    else:
        n_total = max(10, min(n_steps, MAX_TREE_STEPS))
        dt = T_b / float(n_total)
        i_o = max(1, min(n_total - 1, int(round(T_o / dt))))

    # Exact OU single-step mean decay and variance
    phi = math.exp(-a * dt)
    one_minus_phi = 1.0 - phi
    var_step = (sigma * sigma / (2.0 * a)) * (1.0 - phi * phi) if 2.0 * a * dt >= 1e-6 else sigma * sigma * dt * (1.0 - a * dt)
    dr = math.sqrt(3.0 * var_step)

    # Unconditional positive-probability bound: for |j| == j_max, j*(1 - phi) > 0.5
    # guarantees |round(j*phi)| <= j_max - 1 with |eta| <= 0.5 (all probs >= 1/24).
    # When a*dt is very small, j_max = n_total + 1 ensures no node ever hits the boundary.
    j_natural = int(math.floor(0.5 / max(one_minus_phi, 1e-12))) + 1
    j_max = max(2, min(j_natural, n_total + 1, MAX_TREE_JMAX))

    def branch_params(j: int) -> tuple[int, float, float, float]:
        # Center node k = round(j * phi), clamped to keep k-1, k, k+1 in [-j_max, j_max]
        mean_j = j * phi
        k = int(math.floor(mean_j + 0.5))
        if k > j_max - 1:
            k = j_max - 1
        elif k < -(j_max - 1):
            k = -(j_max - 1)
        eta = mean_j - k
        pu = 1.0 / 6.0 + 0.5 * (eta * eta + eta)
        pm = 2.0 / 3.0 - eta * eta
        pd = 1.0 / 6.0 + 0.5 * (eta * eta - eta)
        return k, pu, pm, pd

    # Stage 1 & 2: Forward induction of Arrow-Debreu state prices Q[i] and exact shifts alpha[i]
    Q_layers: list[dict[int, float]] = [{0: 1.0}]
    alphas: list[float] = []
    min_branch_prob = 1.0
    max_prob_sum_err = 0.0
    calibration_errors: list[float] = []

    for i in range(n_total):
        t_next = (i + 1) * dt
        P_mkt_next, _, _ = _market_curve_eval(curve_spec, t_next)
        q_curr = Q_layers[i]
        # sum_j Q_{i, j} * exp(-j * dr * dt)
        denom = sum(q_val * math.exp(-j * dr * dt) for j, q_val in q_curr.items())
        alpha_i = math.log(denom / P_mkt_next) / dt
        alphas.append(float(alpha_i))

        q_next: dict[int, float] = {}
        for j, q_val in q_curr.items():
            k, pu, pm, pd = branch_params(j)
            min_branch_prob = min(min_branch_prob, pu, pm, pd)
            max_prob_sum_err = max(max_prob_sum_err, abs((pu + pm + pd) - 1.0))
            disc = math.exp(-(alpha_i + j * dr) * dt)
            base = q_val * disc
            q_next[k + 1] = q_next.get(k + 1, 0.0) + base * pu
            q_next[k] = q_next.get(k, 0.0) + base * pm
            q_next[k - 1] = q_next.get(k - 1, 0.0) + base * pd

        P_tree_next = sum(q_next.values())
        calibration_errors.append(abs(P_tree_next - P_mkt_next))
        Q_layers.append(q_next)

    # Backward induction for ZCB maturing at T_b (step n_total) back to T_o (step i_o) and to 0
    bond_vals: dict[int, float] = {j: 1.0 for j in Q_layers[n_total].keys()}
    for i in range(n_total - 1, i_o - 1, -1):
        alpha_i = alphas[i]
        new_vals: dict[int, float] = {}
        for j in Q_layers[i].keys():
            k, pu, pm, pd = branch_params(j)
            disc = math.exp(-(alpha_i + j * dr) * dt)
            new_vals[j] = disc * (pu * bond_vals[k + 1] + pm * bond_vals[k] + pd * bond_vals[k - 1])
        bond_vals = new_vals

    # Option payoffs at step i_o
    call_vals = {j: max(face * p_val - strike, 0.0) for j, p_val in bond_vals.items()}
    put_vals = {j: max(strike - face * p_val, 0.0) for j, p_val in bond_vals.items()}
    zcb_to_vals = {j: 1.0 for j in Q_layers[i_o].keys()}
    zcb_tb_vals = dict(bond_vals)

    for i in range(i_o - 1, -1, -1):
        alpha_i = alphas[i]
        n_call: dict[int, float] = {}
        n_put: dict[int, float] = {}
        n_to: dict[int, float] = {}
        n_tb: dict[int, float] = {}
        for j in Q_layers[i].keys():
            k, pu, pm, pd = branch_params(j)
            disc = math.exp(-(alpha_i + j * dr) * dt)
            n_call[j] = disc * (pu * call_vals[k + 1] + pm * call_vals[k] + pd * call_vals[k - 1])
            n_put[j] = disc * (pu * put_vals[k + 1] + pm * put_vals[k] + pd * put_vals[k - 1])
            n_to[j] = disc * (pu * zcb_to_vals[k + 1] + pm * zcb_to_vals[k] + pd * zcb_to_vals[k - 1])
            n_tb[j] = disc * (pu * zcb_tb_vals[k + 1] + pm * zcb_tb_vals[k] + pd * zcb_tb_vals[k - 1])
        call_vals, put_vals, zcb_to_vals, zcb_tb_vals = n_call, n_put, n_to, n_tb

    tree_call = float(call_vals[0])
    tree_put = float(put_vals[0])
    tree_P_To = float(zcb_to_vals[0])
    tree_P_Tb = float(zcb_tb_vals[0])
    P_mkt_To = _market_curve_eval(curve_spec, i_o * dt)[0]
    P_mkt_Tb = _market_curve_eval(curve_spec, T_b)[0]
    tree_parity_err = abs((tree_call - tree_put) - (face * tree_P_Tb - strike * tree_P_To))

    return {
        "n_steps": int(n_total),
        "option_step_index": int(i_o),
        "option_grid_time": float(i_o * dt),
        "exact_grid_alignment": bool(exact_grid_alignment),
        "dt": float(dt),
        "dr": float(dr),
        "j_max": int(j_max),
        "min_branch_probability": float(min_branch_prob),
        "max_branch_prob_sum_error": float(max_prob_sum_err),
        "max_initial_curve_calibration_error": float(max(calibration_errors)),
        "tree_P_0_To": tree_P_To,
        "market_P_0_To": float(P_mkt_To),
        "tree_P_0_Tb": tree_P_Tb,
        "market_P_0_Tb": float(P_mkt_Tb),
        "tree_call_price": tree_call,
        "tree_put_price": tree_put,
        "tree_put_call_parity_residual": float(tree_parity_err),
    }


def solve_affine_vasicek_hull_white(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Vasicek & Hull-White 1-factor affine bond, Riccati ODE, Jamshidian option & trinomial tree oracle."""
    model = str(payload.get("model", "vasicek")).strip().lower()
    if model not in ("vasicek", "hull_white"):
        raise FixedIncomeOracleError("INVALID_MODEL", f"Model must be 'vasicek' or 'hull_white' (got {model!r}).")

    kappa = _as_float(payload.get("kappa", payload.get("a", 0.15)), "kappa", min_val=0.0, max_val=20.0, strict_min=True)
    sigma = _as_float(payload.get("sigma", 0.015), "sigma", min_val=0.0, max_val=5.0, strict_min=True)
    t_eval = _as_float(payload.get("t", 0.0), "t", min_val=0.0, max_val=MAX_MATURITY_YEARS - 1e-3)

    if model == "vasicek":
        theta = _as_float(payload.get("theta", 0.05), "theta", min_val=-0.5, max_val=2.0)
        r_t = _as_float(payload.get("r_t", payload.get("r0", 0.04)), "r_t", min_val=-0.5, max_val=2.0)
        curve_spec: dict[str, Any] = {
            "type": "vasicek",
            "r0": r_t,
            "kappa": kappa,
            "theta": theta,
            "sigma": sigma,
        }
    else:
        theta = 0.0
        raw_curve = payload.get("initial_curve")
        if raw_curve is None:
            r0 = _as_float(payload.get("r0", 0.04), "r0", min_val=-0.5, max_val=2.0)
            curve_spec = {"type": "flat", "rate": r0}
        else:
            if not isinstance(raw_curve, Mapping):
                raise FixedIncomeOracleError("INVALID_CURVE", "`initial_curve` must be an object.")
            ctype = str(raw_curve.get("type", "flat")).strip().lower()
            if ctype == "flat":
                curve_spec = {"type": "flat", "rate": _as_float(raw_curve.get("rate"), "initial_curve.rate", min_val=-0.25, max_val=2.0)}
            elif ctype in ("ns", "nss"):
                curve_spec = {
                    "type": ctype,
                    "beta0": _as_float(raw_curve.get("beta0"), "initial_curve.beta0", min_val=-1.0, max_val=2.0),
                    "beta1": _as_float(raw_curve.get("beta1"), "initial_curve.beta1", min_val=-1.0, max_val=2.0),
                    "beta2": _as_float(raw_curve.get("beta2"), "initial_curve.beta2", min_val=-1.0, max_val=2.0),
                    "tau1": _as_float(raw_curve.get("tau1"), "initial_curve.tau1", min_val=0.0, max_val=100.0, strict_min=True),
                }
                if ctype == "nss":
                    curve_spec["beta3"] = _as_float(raw_curve.get("beta3"), "initial_curve.beta3", min_val=-1.0, max_val=2.0)
                    curve_spec["tau2"] = _as_float(raw_curve.get("tau2"), "initial_curve.tau2", min_val=0.0, max_val=100.0, strict_min=True)
            elif ctype == "vasicek":
                curve_spec = {
                    "type": "vasicek",
                    "r0": _as_float(raw_curve.get("r0"), "initial_curve.r0", min_val=-0.5, max_val=2.0),
                    "kappa": _as_float(raw_curve.get("kappa", kappa), "initial_curve.kappa", min_val=0.0, max_val=20.0, strict_min=True),
                    "theta": _as_float(raw_curve.get("theta"), "initial_curve.theta", min_val=-0.5, max_val=2.0),
                    "sigma": _as_float(raw_curve.get("sigma", sigma), "initial_curve.sigma", min_val=0.0, max_val=5.0, strict_min=True),
                }
            else:
                raise FixedIncomeOracleError("INVALID_CURVE_TYPE", f"Unsupported initial_curve type {ctype!r}.")
        r_default = _market_curve_eval(curve_spec, t_eval)[1]
        r_t = _as_float(payload.get("r_t", r_default), "r_t", min_val=-0.5, max_val=2.0)

    raw_mats = payload.get("maturities", [t_eval + 1.0, t_eval + 2.0, t_eval + 5.0, t_eval + 10.0])
    maturities = _as_float_list(
        raw_mats,
        "maturities",
        min_len=1,
        max_len=MAX_MATURITIES,
        min_val=t_eval,
        max_val=MAX_MATURITY_YEARS,
        strict_min=True,
        strictly_increasing=True,
    )

    bonds_out: list[dict[str, Any]] = []
    max_riccati_B_err = 0.0
    max_riccati_A_err = 0.0
    max_rk4_err = 0.0
    max_pde_err = 0.0

    for T in maturities:
        if model == "vasicek":
            A, B, B_t, lnA_t = _vasicek_AB(t_eval, T, kappa, theta, sigma)
            drift_coeff = kappa * theta
            riccati_B = B_t - kappa * B + 1.0
            riccati_A = lnA_t - drift_coeff * B + 0.5 * sigma * sigma * B * B
            A_rk4, B_rk4 = _vasicek_riccati_rk4(t_eval, T, kappa, theta, sigma, n_steps=800)
            rk4_err = max(abs(A - A_rk4), abs(B - B_rk4))
        else:
            A, B, B_t, lnA_t, theta_t = _hull_white_AB(t_eval, T, kappa, sigma, curve_spec)
            drift_coeff = theta_t
            riccati_B = B_t - kappa * B + 1.0
            riccati_A = lnA_t - drift_coeff * B + 0.5 * sigma * sigma * B * B
            # Verify finite-difference time derivative against analytical lnA_t and B_t
            eps = 1e-6
            t_hi = min(T - 1e-7, t_eval + eps)
            t_lo = max(0.0, t_eval - eps)
            dt_span = t_hi - t_lo
            A_hi, B_hi, _, _, _ = _hull_white_AB(t_hi, T, kappa, sigma, curve_spec)
            A_lo, B_lo, _, _, _ = _hull_white_AB(t_lo, T, kappa, sigma, curve_spec)
            fd_Bt = (B_hi - B_lo) / dt_span
            fd_lnAt = (math.log(A_hi) - math.log(A_lo)) / dt_span
            rk4_err = max(abs(fd_Bt - B_t), abs(fd_lnAt - lnA_t))

        P = A * math.exp(-B * r_t)
        # Affine PDE residual: P_t + (drift_coeff - kappa*r_t)*P_r + 0.5*sigma^2*P_rr - r_t*P
        P_t = P * (lnA_t - B_t * r_t)
        P_r = -B * P
        P_rr = (B * B) * P
        pde_resid = abs(P_t + (drift_coeff - kappa * r_t) * P_r + 0.5 * sigma * sigma * P_rr - r_t * P)

        max_riccati_B_err = max(max_riccati_B_err, abs(riccati_B))
        max_riccati_A_err = max(max_riccati_A_err, abs(riccati_A))
        max_rk4_err = max(max_rk4_err, rk4_err)
        max_pde_err = max(max_pde_err, pde_resid)

        tau = T - t_eval
        spot_y = -math.log(P) / tau
        bonds_out.append({
            "maturity": float(T),
            "tau": float(tau),
            "A": float(A),
            "B": float(B),
            "price": float(P),
            "spot_yield": float(spot_y),
            "riccati_B_residual": float(abs(riccati_B)),
            "riccati_A_residual": float(abs(riccati_A)),
            "ode_crosscheck_error": float(rk4_err),
            "pde_residual": float(pde_resid),
        })

    # Jamshidian ZCB Option + Optional Hull-White Trinomial Tree Cross-Verification
    option_report: dict[str, Any] | None = None
    tree_report: dict[str, Any] | None = None
    raw_opt = payload.get("option")
    if raw_opt is not None:
        if not isinstance(raw_opt, Mapping):
            raise FixedIncomeOracleError("INVALID_OPTION", "`option` must be an object.")
        T_o = _as_float(raw_opt.get("T_o", raw_opt.get("expiry")), "option.T_o", min_val=t_eval, max_val=MAX_MATURITY_YEARS - 1e-3, strict_min=True)
        T_b = _as_float(raw_opt.get("T_b", raw_opt.get("bond_maturity")), "option.T_b", min_val=T_o, max_val=MAX_MATURITY_YEARS, strict_min=True)
        face = _as_float(raw_opt.get("face", 1.0), "option.face", min_val=0.0, max_val=1e9, strict_min=True)
        strike = _as_float(raw_opt.get("strike"), "option.strike", min_val=0.0, max_val=1e10, strict_min=True)

        if model == "vasicek":
            Ao, Bo, _, _ = _vasicek_AB(t_eval, T_o, kappa, theta, sigma)
            Ab, Bb, _, _ = _vasicek_AB(t_eval, T_b, kappa, theta, sigma)
            A_ob, B_ob, _, _ = _vasicek_AB(T_o, T_b, kappa, theta, sigma)
            P_o = Ao * math.exp(-Bo * r_t)
            P_b = Ab * math.exp(-Bb * r_t)
        else:
            Ao, Bo, _, _, _ = _hull_white_AB(t_eval, T_o, kappa, sigma, curve_spec)
            Ab, Bb, _, _, _ = _hull_white_AB(t_eval, T_b, kappa, sigma, curve_spec)
            A_ob, B_ob, _, _, _ = _hull_white_AB(T_o, T_b, kappa, sigma, curve_spec)
            P_o = Ao * math.exp(-Bo * r_t)
            P_b = Ab * math.exp(-Bb * r_t)

        opt = _jamshidian_zcb_option(P_o, P_b, t_eval, T_o, T_b, strike, kappa, sigma, face=face)
        r_star = math.log((face * A_ob) / strike) / B_ob
        option_report = {
            "T_o": float(T_o),
            "T_b": float(T_b),
            "strike": float(strike),
            "face": float(face),
            "P_t_To": float(P_o),
            "P_t_Tb": float(P_b),
            "critical_short_rate_r_star": float(r_star),
            **opt,
        }

        run_tree = _as_bool(payload.get("run_trinomial_tree", t_eval == 0.0), "run_trinomial_tree")
        if run_tree:
            if t_eval != 0.0:
                raise FixedIncomeOracleError("TREE_REQUIRES_T0", "Trinomial tree calibration requires t == 0.0.")
            n_steps = _as_int(payload.get("tree_steps", 120), "tree_steps", min_val=10, max_val=MAX_TREE_STEPS)
            tree_report = _hull_white_trinomial_tree(kappa, sigma, curve_spec, T_o, T_b, strike, face, n_steps)
            tree_report["call_diff_vs_jamshidian"] = float(abs(tree_report["tree_call_price"] - opt["call_price"]))
            tree_report["put_diff_vs_jamshidian"] = float(abs(tree_report["tree_put_price"] - opt["put_price"]))
    elif _as_bool(payload.get("run_trinomial_tree", False), "run_trinomial_tree"):
        if t_eval != 0.0:
            raise FixedIncomeOracleError("TREE_REQUIRES_T0", "Trinomial tree calibration requires t == 0.0.")
        n_steps = _as_int(payload.get("tree_steps", 120), "tree_steps", min_val=10, max_val=MAX_TREE_STEPS)
        T_b_def = float(maturities[-1])
        T_o_def = float(maturities[0]) if len(maturities) >= 2 and maturities[0] < T_b_def else 0.5 * T_b_def
        P_o_def = _market_curve_eval(curve_spec, T_o_def)[0]
        P_b_def = _market_curve_eval(curve_spec, T_b_def)[0]
        atm_k = P_b_def / P_o_def
        opt = _jamshidian_zcb_option(P_o_def, P_b_def, 0.0, T_o_def, T_b_def, atm_k, kappa, sigma, face=1.0)
        tree_report = _hull_white_trinomial_tree(kappa, sigma, curve_spec, T_o_def, T_b_def, atm_k, 1.0, n_steps)
        tree_report["call_diff_vs_jamshidian"] = float(abs(tree_report["tree_call_price"] - opt["call_price"]))
        tree_report["put_diff_vs_jamshidian"] = float(abs(tree_report["tree_put_price"] - opt["put_price"]))

    riccati_ok = bool(max_riccati_B_err < 1e-12 and max_riccati_A_err < 1e-12 and max_pde_err < 1e-11)
    option_ok = True if option_report is None else bool(option_report["put_call_parity_residual"] < 1e-12)
    tree_ok = True if tree_report is None else bool(
        tree_report["max_initial_curve_calibration_error"] < 1e-11
        and tree_report["min_branch_probability"] > 0.0
    )

    res: dict[str, Any] = {
        "ok": True,
        "verified": bool(riccati_ok and option_ok and tree_ok),
        "witness_type": "affine_vasicek_hull_white",
        "action": "affine_vasicek_hull_white",
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "model": model,
        "inputs": {
            "kappa": float(kappa),
            "theta": float(theta) if model == "vasicek" else None,
            "sigma": float(sigma),
            "t": float(t_eval),
            "r_t": float(r_t),
            "initial_curve": curve_spec,
            "maturities": maturities,
        },
        "bonds": bonds_out,
        "max_riccati_B_residual": float(max_riccati_B_err),
        "max_riccati_A_residual": float(max_riccati_A_err),
        "max_ode_crosscheck_error": float(max_rk4_err),
        "max_pde_residual": float(max_pde_err),
        "option": option_report,
        "trinomial_tree": tree_report,
    }
    return _attach_witness_digest(_sanitize_for_json(res))


# ---------------------------------------------------------------------------
# Subsystem 5: Heath-Jarrow-Morton (HJM) Multi-Factor No-Arbitrage Verifier
# ---------------------------------------------------------------------------


def _hjm_vol_and_integral(
    vol_model: str,
    params: Mapping[str, float],
    t: float,
    T: float,
) -> tuple[list[float], list[float], float]:
    """Return (sigma_vec(t, T), Sigma_analytic_vec(t, T), rho) for HJM volatility structures."""
    tau = T - t
    if tau < 0.0:
        raise FixedIncomeOracleError("INVERTED_MATURITY", f"T={T} must be >= t={t}.")
    if vol_model == "ho_lee":
        s0 = params["sigma"]
        return [s0], [s0 * tau], 0.0
    if vol_model == "vasicek_hull_white":
        s0 = params["sigma"]
        kap = params["kappa"]
        ex = math.exp(-kap * tau)
        sig = s0 * ex
        integ = s0 * ((1.0 - ex) / kap if kap * tau >= 1e-5 else tau * (1.0 - 0.5 * kap * tau + (kap * tau) ** 2 / 6.0))
        return [sig], [integ], 0.0
    if vol_model == "two_factor_humped":
        s1 = params["sigma1"]
        l1 = params["lambda1"]
        a2 = params["a2"]
        b2 = params["b2"]
        l2 = params["lambda2"]
        rho = params["rho"]

        if l1 <= 1e-12:
            sig1 = s1
            int1 = s1 * tau
        else:
            ex1 = math.exp(-l1 * tau)
            sig1 = s1 * ex1
            int1 = s1 * ((1.0 - ex1) / l1 if l1 * tau >= 1e-5 else tau * (1.0 - 0.5 * l1 * tau + (l1 * tau) ** 2 / 6.0))

        ex2 = math.exp(-l2 * tau)
        sig2 = (a2 + b2 * tau) * ex2
        x2 = l2 * tau
        if x2 < 1e-4:
            # int_0^tau e^{-l2 s} ds = tau * (1 - x/2 + x^2/6 - x^3/24)
            # int_0^tau s e^{-l2 s} ds = tau^2 * (1/2 - x/3 + x^2/8 - x^3/30)
            i_const = tau * (1.0 - 0.5 * x2 + (x2 * x2) / 6.0 - (x2 ** 3) / 24.0 + (x2 ** 4) / 120.0)
            i_lin = (tau * tau) * (0.5 - x2 / 3.0 + (x2 * x2) / 8.0 - (x2 ** 3) / 30.0 + (x2 ** 4) / 144.0)
        else:
            i_const = (1.0 - ex2) / l2
            i_lin = (1.0 - (1.0 + x2) * ex2) / (l2 * l2)
        int2 = a2 * i_const + b2 * i_lin
        return [sig1, sig2], [int1, int2], rho
    raise FixedIncomeOracleError("INVALID_VOL_MODEL", f"Unsupported HJM vol model {vol_model!r}.")


def _hjm_alpha_from_sigma_Sigma(sig: Sequence[float], Sig: Sequence[float], rho: float) -> float:
    if len(sig) == 1:
        return float(sig[0] * Sig[0])
    # Two-factor correlated drift: sigma^T Corr Sigma
    return float(sig[0] * Sig[0] + sig[1] * Sig[1] + rho * (sig[0] * Sig[1] + sig[1] * Sig[0]))


def _hjm_quadrature_Sigma(
    vol_model: str,
    params: Mapping[str, float],
    t: float,
    T: float,
) -> list[float]:
    """Compute int_t^T sigma_k(t, u) du via 64-point Gauss-Legendre quadrature."""
    tau = T - t
    if tau <= 0.0:
        return [0.0] if vol_model != "two_factor_humped" else [0.0, 0.0]
    u = t + 0.5 * tau * (_GL64_X + 1.0)
    w = 0.5 * tau * _GL64_W
    du = u - t
    if vol_model == "ho_lee":
        s0 = params["sigma"]
        return [float(np.dot(w, np.full_like(du, s0)))]
    if vol_model == "vasicek_hull_white":
        s0 = params["sigma"]
        kap = params["kappa"]
        return [float(np.dot(w, s0 * np.exp(-kap * du)))]
    s1 = params["sigma1"]
    l1 = params["lambda1"]
    a2 = params["a2"]
    b2 = params["b2"]
    l2 = params["lambda2"]
    v1 = np.full_like(du, s1) if l1 <= 1e-12 else s1 * np.exp(-l1 * du)
    v2 = (a2 + b2 * du) * np.exp(-l2 * du)
    return [float(np.dot(w, v1)), float(np.dot(w, v2))]


def _hjm_martingale_check(
    vol_model: str,
    params: Mapping[str, float],
    t: float,
    T: float,
    P0T: float,
    *,
    drift_mode: str = "hjm",
    drift_bias: float = 0.0,
) -> dict[str, float]:
    """Certify E^Q[P(t, T) / B_t] = P(0, T) via exact 2D Gauss-Legendre Fubini integration.

    In Gaussian HJM with drift alpha(v, u) and vol sigma(v, u):
      ln(P(t, T) / (B_t * P(0, T))) ~ Normal(-D_drift(t, T), V(t, T))
    where:
      D_drift(t, T) = int_0^t [ int_v^T alpha(v, u) du ] dv
      V(t, T)       = int_0^t ||Sigma(v, T)||_Corr^2 dv
    Therefore:
      E^Q[P(t, T) / B_t] = P(0, T) * exp(0.5 * V(t, T) - D_drift(t, T))
    """
    if t <= 0.0:
        return {
            "t": 0.0,
            "T": float(T),
            "P_0_T": float(P0T),
            "drift_double_integral": 0.0,
            "half_log_bond_variance": 0.0,
            "martingale_exponent_error": 0.0,
            "expected_discounted_bond": float(P0T),
            "martingale_abs_error": 0.0,
        }

    # Outer 32-pt Gauss-Legendre over v in [0, t]
    v_nodes = 0.5 * t * (_GL32_X + 1.0)
    v_weights = 0.5 * t * _GL32_W

    D_drift = 0.0
    V_total = 0.0

    for v, wv in zip(v_nodes.tolist(), v_weights.tolist()):
        # Variance integrand: ||Sigma(v, T)||_Corr^2
        _, Sig_vT, rho = _hjm_vol_and_integral(vol_model, params, v, T)
        if len(Sig_vT) == 1:
            norm2 = Sig_vT[0] * Sig_vT[0]
        else:
            norm2 = Sig_vT[0] * Sig_vT[0] + Sig_vT[1] * Sig_vT[1] + 2.0 * rho * Sig_vT[0] * Sig_vT[1]
        V_total += wv * norm2

        # Inner 32-pt Gauss-Legendre over u in [v, T] of alpha(v, u)
        span = T - v
        u_nodes = v + 0.5 * span * (_GL32_X + 1.0)
        u_weights = 0.5 * span * _GL32_W
        inner = 0.0
        for u, wu in zip(u_nodes.tolist(), u_weights.tolist()):
            if drift_mode == "zero":
                alpha_vu = 0.0
            else:
                sig_vu, Sig_vu, rho_u = _hjm_vol_and_integral(vol_model, params, v, u)
                alpha_vu = _hjm_alpha_from_sigma_Sigma(sig_vu, Sig_vu, rho_u)
                if drift_mode == "perturbed":
                    alpha_vu += drift_bias
            inner += wu * alpha_vu
        D_drift += wv * inner

    half_V = 0.5 * V_total
    exp_err = half_V - D_drift
    expected_disc = P0T * math.exp(max(-700.0, min(700.0, exp_err)))
    abs_err = abs(expected_disc - P0T)
    return {
        "t": float(t),
        "T": float(T),
        "P_0_T": float(P0T),
        "drift_double_integral": float(D_drift),
        "half_log_bond_variance": float(half_V),
        "martingale_exponent_error": float(exp_err),
        "expected_discounted_bond": float(expected_disc),
        "martingale_abs_error": float(abs_err),
    }


def solve_hjm_no_arbitrage_drift(payload: Mapping[str, Any]) -> dict[str, Any]:
    """HJM multi-factor no-arbitrage drift & martingale verifier."""
    vol_model = str(payload.get("vol_model", "vasicek_hull_white")).strip().lower()
    if vol_model not in ("ho_lee", "vasicek_hull_white", "two_factor_humped"):
        raise FixedIncomeOracleError(
            "INVALID_VOL_MODEL",
            f"Unsupported `vol_model` {vol_model!r}. Use 'ho_lee', 'vasicek_hull_white', or 'two_factor_humped'.",
        )

    params: dict[str, float] = {}
    if vol_model == "ho_lee":
        params["sigma"] = _as_float(payload.get("sigma", 0.012), "sigma", min_val=0.0, max_val=2.0, strict_min=True)
    elif vol_model == "vasicek_hull_white":
        params["sigma"] = _as_float(payload.get("sigma", 0.015), "sigma", min_val=0.0, max_val=2.0, strict_min=True)
        params["kappa"] = _as_float(payload.get("kappa", 0.15), "kappa", min_val=0.0, max_val=20.0, strict_min=True)
    else:
        params["sigma1"] = _as_float(payload.get("sigma1", 0.012), "sigma1", min_val=0.0, max_val=2.0, strict_min=True)
        params["lambda1"] = _as_float(payload.get("lambda1", 0.05), "lambda1", min_val=0.0, max_val=20.0)
        params["a2"] = _as_float(payload.get("a2", 0.002), "a2", min_val=-2.0, max_val=2.0)
        params["b2"] = _as_float(payload.get("b2", 0.010), "b2", min_val=-2.0, max_val=2.0)
        params["lambda2"] = _as_float(payload.get("lambda2", 0.45), "lambda2", min_val=0.0, max_val=20.0, strict_min=True)
        params["rho"] = _as_float(payload.get("rho", 0.0), "rho", min_val=-1.0, max_val=1.0)
        if abs(params["a2"]) <= 1e-15 and abs(params["b2"]) <= 1e-15:
            raise FixedIncomeOracleError("DEGENERATE_SECOND_FACTOR", "At least one of `a2` or `b2` must be non-zero.")

    t_eval = _as_float(payload.get("t", 1.0), "t", min_val=0.0, max_val=MAX_MATURITY_YEARS - 1e-3)
    raw_mats = payload.get("maturities", [t_eval + 0.5, t_eval + 1.0, t_eval + 2.0, t_eval + 5.0, t_eval + 10.0])
    maturities = _as_float_list(
        raw_mats,
        "maturities",
        min_len=1,
        max_len=MAX_MATURITIES,
        min_val=t_eval,
        max_val=MAX_MATURITY_YEARS,
        strict_min=True,
        strictly_increasing=True,
    )

    initial_flat_rate = _as_float(payload.get("initial_flat_rate", 0.045), "initial_flat_rate", min_val=-0.2, max_val=2.0)
    drift_mode = str(payload.get("drift_mode", "hjm")).strip().lower()
    if drift_mode not in ("hjm", "zero", "perturbed"):
        raise FixedIncomeOracleError("INVALID_DRIFT_MODE", "`drift_mode` must be 'hjm', 'zero', or 'perturbed'.")
    drift_bias = _as_float(payload.get("drift_bias", 0.0), "drift_bias", min_val=-1.0, max_val=1.0)

    drift_grid: list[dict[str, Any]] = []
    martingale_checks: list[dict[str, Any]] = []
    max_Sigma_quad_err = 0.0
    max_alpha_quad_err = 0.0
    max_candidate_drift_err = 0.0
    max_martingale_err = 0.0

    for T in maturities:
        sig, Sig_an, rho = _hjm_vol_and_integral(vol_model, params, t_eval, T)
        Sig_qd = _hjm_quadrature_Sigma(vol_model, params, t_eval, T)
        alpha_an = _hjm_alpha_from_sigma_Sigma(sig, Sig_an, rho)
        alpha_qd = _hjm_alpha_from_sigma_Sigma(sig, Sig_qd, rho)

        if drift_mode == "zero":
            alpha_cand = 0.0
        elif drift_mode == "perturbed":
            alpha_cand = alpha_an + drift_bias
        else:
            alpha_cand = alpha_an

        sig_err = max(abs(a - q) for a, q in zip(Sig_an, Sig_qd))
        alp_err = abs(alpha_an - alpha_qd)
        cand_err = abs(alpha_cand - alpha_an)

        max_Sigma_quad_err = max(max_Sigma_quad_err, sig_err)
        max_alpha_quad_err = max(max_alpha_quad_err, alp_err)
        max_candidate_drift_err = max(max_candidate_drift_err, cand_err)

        drift_grid.append({
            "t": float(t_eval),
            "T": float(T),
            "tau": float(T - t_eval),
            "sigma_factors": [float(x) for x in sig],
            "Sigma_analytic": [float(x) for x in Sig_an],
            "Sigma_quadrature": [float(x) for x in Sig_qd],
            "Sigma_quad_error": float(sig_err),
            "alpha_hjm_analytic": float(alpha_an),
            "alpha_hjm_quadrature": float(alpha_qd),
            "alpha_quad_error": float(alp_err),
            "alpha_candidate": float(alpha_cand),
            "candidate_vs_hjm_error": float(cand_err),
        })

        P0T = math.exp(-initial_flat_rate * T)
        m_chk = _hjm_martingale_check(
            vol_model,
            params,
            t_eval,
            T,
            P0T,
            drift_mode=drift_mode,
            drift_bias=drift_bias,
        )
        max_martingale_err = max(max_martingale_err, m_chk["martingale_abs_error"])
        martingale_checks.append(m_chk)

    quadrature_parity = bool(max_Sigma_quad_err < 1e-12 and max_alpha_quad_err < 1e-12)
    no_arbitrage_drift_satisfied = bool(max_candidate_drift_err < 1e-12 and max_martingale_err < 1e-12)

    res: dict[str, Any] = {
        "ok": True,
        "verified": bool(quadrature_parity),
        "witness_type": "hjm_no_arbitrage_drift",
        "action": "hjm_no_arbitrage_drift",
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "vol_model": vol_model,
        "drift_mode": drift_mode,
        "drift_bias": float(drift_bias),
        "inputs": {
            "vol_model": vol_model,
            "params": params,
            "t": float(t_eval),
            "maturities": maturities,
            "initial_flat_rate": float(initial_flat_rate),
            "drift_mode": drift_mode,
            "drift_bias": float(drift_bias),
        },
        "drift_grid": drift_grid,
        "martingale_checks": martingale_checks,
        "max_Sigma_quad_error": float(max_Sigma_quad_err),
        "max_alpha_quad_error": float(max_alpha_quad_err),
        "max_candidate_drift_error": float(max_candidate_drift_err),
        "max_martingale_error": float(max_martingale_err),
        "quadrature_parity_verified": quadrature_parity,
        "no_arbitrage_drift_satisfied": no_arbitrage_drift_satisfied,
    }
    return _attach_witness_digest(_sanitize_for_json(res))


# ---------------------------------------------------------------------------
# Independent Machine-Checked Witness Verifier (Rejects Tampering)
# ---------------------------------------------------------------------------


def verify_fixed_income_witness(witness: Any) -> dict[str, Any]:
    """Independently re-check mathematical invariants AND SHA-256 digest of any tool witness."""
    checks: dict[str, bool] = {}
    errors: list[str] = []

    if not isinstance(witness, Mapping):
        return {
            "ok": True,
            "valid": False,
            "digest_valid": False,
            "math_valid": False,
            "errors": ["Witness must be a JSON object/dict."],
            "checks": {},
        }

    try:
        _check_input_structure(witness)
        _strict_dumps(witness)
    except Exception as exc:
        return {
            "ok": True,
            "valid": False,
            "digest_valid": False,
            "math_valid": False,
            "errors": [f"Witness failed structural/finite-JSON check: {exc}"],
            "checks": {},
        }

    claimed_digest = witness.get("witness_sha256")
    if not isinstance(claimed_digest, str) or len(claimed_digest) != 64:
        checks["sha256_present"] = False
        digest_valid = False
        errors.append("Missing or malformed `witness_sha256`.")
    else:
        checks["sha256_present"] = True
        body = {k: v for k, v in witness.items() if k != "witness_sha256"}
        recomputed_digest = _canonical_sha256(body)
        digest_valid = hmac.compare_digest(claimed_digest, recomputed_digest)
        checks["sha256_digest_match"] = digest_valid
        if not digest_valid:
            errors.append("SHA-256 digest mismatch: witness appears tampered.")

    wtype = str(witness.get("witness_type", witness.get("action", ""))).strip()
    math_valid = False

    try:
        if wtype == "bootstrap_yield_curve":
            insts = witness["inputs"]["instruments"]
            mats = [float(x) for x in witness["maturities"]]
            dfs = [float(x) for x in witness["discount_factors"]]
            checks["pillars_non_empty"] = len(mats) > 0 and len(mats) == len(dfs)
            checks["pillars_strictly_increasing"] = all(mats[i] > mats[i - 1] for i in range(1, len(mats)))
            # Independent repricing
            max_res = 0.0
            for inst in insts:
                _, _, r = _reprice_bootstrap_instrument(inst, mats, dfs)
                max_res = max(max_res, r)
            checks["repricing_residual_under_1e11"] = max_res < 1e-11
            checks["reported_max_residual_consistent"] = abs(max_res - float(witness["max_repricing_residual"])) < 1e-10
            # Independent no-arbitrage audit
            na_recomp, arbs_recomp = _audit_curve_no_arbitrage(mats, dfs, insts)
            checks["no_arbitrage_flag_consistent"] = bool(na_recomp) == bool(witness["no_arbitrage"])
            if not na_recomp:
                arbs = witness.get("arbitrage_witnesses", [])
                checks["arbitrage_witness_present"] = isinstance(arbs, list) and len(arbs) >= 1
                arb_valid = True
                for aw in arbs:
                    init_p = float(aw.get("initial_arbitrage_profit", -1.0))
                    cfs = aw.get("cashflows_by_time", [])
                    future_ok = all(float(c["net_cashflow"]) >= -1e-12 for c in cfs if float(c["time"]) > 0.0)
                    term_pay = float(aw.get("terminal_guaranteed_payoff", 0.0))
                    if not ((init_p > 1e-12 or (init_p >= -1e-12 and term_pay > 0.0)) and future_ok):
                        arb_valid = False
                checks["arbitrage_witness_self_financing_valid"] = arb_valid and len(arbs_recomp) >= 1
            math_valid = all(checks.values())

        elif wtype == "bond_analytics":
            inp = witness["inputs"]
            times = [float(x) for x in inp["cashflow_times"]]
            cfs = [float(x) for x in inp["cashflows"]]
            freq = int(inp["frequency"])
            comp = str(inp["compounding"])
            ytm = float(witness["ytm"])
            pv, dpv, d2pv, sum_t = _bond_pv_and_derivatives(times, cfs, ytm, frequency=freq, compounding=comp)
            checks["dirty_price_exact"] = abs(pv - float(witness["dirty_price"])) < 1e-11 * max(1.0, pv)
            checks["clean_price_exact"] = abs((pv - float(witness["accrued_interest"])) - float(witness["clean_price"])) < 1e-11 * max(1.0, pv)
            checks["macaulay_duration_exact"] = abs((sum_t / pv) - float(witness["macaulay_duration"])) < 1e-11
            checks["modified_duration_exact"] = abs((-dpv / pv) - float(witness["modified_duration"])) < 1e-11
            checks["convexity_exact"] = abs((d2pv / pv) - float(witness["convexity"])) < 1e-10
            checks["dollar_convexity_exact"] = abs(d2pv - float(witness["dollar_convexity"])) < 1e-9 * max(1.0, abs(d2pv))
            checks["ytm_residual_under_1e13"] = (float(witness["ytm_repricing_residual"]) / max(1.0, pv)) < 1e-13
            kr = witness["key_rate_dv01"]
            checks["kr_dv01_sum_parity"] = abs(sum(float(x) for x in kr["key_rate_dv01_exact"]) - float(kr["parallel_zero_dv01_exact"])) < 1e-12
            math_valid = all(checks.values())

        elif wtype == "redington_immunization":
            inp = witness["inputs"]
            y0 = float(inp["base_yield"])
            freq = int(inp["frequency"])
            comp = str(inp["compounding"])
            lt = [float(x["time"]) for x in inp["liabilities"]]
            lc = [float(x["amount"]) for x in inp["liabilities"]]
            at = [float(x["time"]) for x in inp["asset_cashflows"]]
            ac = [float(x["amount"]) for x in inp["asset_cashflows"]]
            pvl, dpvl, d2pvl, _ = _bond_pv_and_derivatives(lt, lc, y0, frequency=freq, compounding=comp)
            pva, dpva, d2pva, _ = _bond_pv_and_derivatives(at, ac, y0, frequency=freq, compounding=comp)
            modl, convl = -dpvl / pvl, d2pvl / pvl
            moda, conva = -dpva / pva, d2pva / pva
            checks["liability_pv_exact"] = abs(pvl - float(witness["liability_metrics"]["pv"])) < 1e-10 * max(1.0, pvl)
            checks["asset_pv_exact"] = abs(pva - float(witness["asset_metrics"]["pv"])) < 1e-10 * max(1.0, pva)
            checks["duration_metrics_exact"] = abs(modl - float(witness["liability_metrics"]["modified_duration"])) < 1e-11 and abs(moda - float(witness["asset_metrics"]["modified_duration"])) < 1e-11
            checks["convexity_metrics_exact"] = abs(convl - float(witness["liability_metrics"]["convexity"])) < 1e-10 and abs(conva - float(witness["asset_metrics"]["convexity"])) < 1e-10
            # Independent shock replay
            min_s = float("inf")
            for bps in inp["shock_bps_grid"]:
                y_s = y0 + float(bps) * 1e-4
                if comp == "periodic" and (1.0 + y_s / float(freq)) <= 1e-9:
                    continue
                s_val = (
                    _bond_pv_and_derivatives(at, ac, y_s, frequency=freq, compounding=comp)[0]
                    - _bond_pv_and_derivatives(lt, lc, y_s, frequency=freq, compounding=comp)[0]
                )
                min_s = min(min_s, s_val)
            checks["min_surplus_consistent"] = abs(min_s - float(witness["redington_checks"]["min_surplus_over_shocks"])) < 1e-9 * max(1.0, pvl)
            recomp_imm = (
                abs(pva - pvl) <= 1e-10 * max(1.0, pvl)
                and abs(moda - modl) <= 1e-10
                and (conva - convl) > 1e-10
                and min_s >= -1e-10 * max(1.0, pvl)
            )
            checks["immunized_verdict_consistent"] = bool(recomp_imm) == bool(witness["immunized"])
            math_valid = all(checks.values())

        elif wtype == "nelson_siegel_svensson":
            is_nss = str(witness["model"]) == "nss"
            p = witness["params"]
            b0, b1, b2, t1 = float(p["beta0"]), float(p["beta1"]), float(p["beta2"]), float(p["tau1"])
            b3 = float(p.get("beta3", 0.0))
            t2 = float(p.get("tau2", 1.0))
            mats = [float(x) for x in witness["maturities"]]
            spots = [float(x) for x in witness["spot_yields"]]
            fwds = [float(x) for x in witness["forward_rates"]]
            max_y_err = 0.0
            max_f_err = 0.0
            max_q_err = 0.0
            for T, y_rep, f_rep in zip(mats, spots, fwds):
                y_an, f_an, _ = _nss_eval_point(T, b0, b1, b2, t1, b3, t2, is_nss=is_nss)
                y_qd = _nss_quadrature_spot(T, b0, b1, b2, t1, b3, t2, is_nss=is_nss)
                max_y_err = max(max_y_err, abs(y_an - y_rep))
                max_f_err = max(max_f_err, abs(f_an - f_rep))
                max_q_err = max(max_q_err, abs(y_an - y_qd))
            checks["spot_yields_exact"] = max_y_err < 1e-12
            checks["forward_rates_exact"] = max_f_err < 1e-12
            checks["spot_forward_integral_under_1e12"] = max_q_err < 1e-12
            math_valid = all(checks.values())

        elif wtype == "affine_vasicek_hull_white":
            model = str(witness["model"])
            inp = witness["inputs"]
            kappa = float(inp["kappa"])
            sigma = float(inp["sigma"])
            t_ev = float(inp["t"])
            r_t = float(inp["r_t"])
            curve_spec = inp["initial_curve"]
            max_p_err = 0.0
            max_rb = 0.0
            max_ra = 0.0
            for b in witness["bonds"]:
                T = float(b["maturity"])
                if model == "vasicek":
                    theta = float(inp["theta"])
                    A, B, Bt, lnAt = _vasicek_AB(t_ev, T, kappa, theta, sigma)
                    rb = abs(Bt - kappa * B + 1.0)
                    ra = abs(lnAt - kappa * theta * B + 0.5 * sigma * sigma * B * B)
                else:
                    A, B, Bt, lnAt, theta_t = _hull_white_AB(t_ev, T, kappa, sigma, curve_spec)
                    rb = abs(Bt - kappa * B + 1.0)
                    ra = abs(lnAt - theta_t * B + 0.5 * sigma * sigma * B * B)
                P = A * math.exp(-B * r_t)
                max_p_err = max(max_p_err, abs(P - float(b["price"])))
                max_rb = max(max_rb, rb)
                max_ra = max(max_ra, ra)
            checks["bond_prices_exact"] = max_p_err < 1e-12
            checks["riccati_B_ode_under_1e12"] = max_rb < 1e-12
            checks["riccati_A_ode_under_1e12"] = max_ra < 1e-12
            if witness.get("option") is not None:
                op = witness["option"]
                recomp_opt = _jamshidian_zcb_option(
                    float(op["P_t_To"]),
                    float(op["P_t_Tb"]),
                    t_ev,
                    float(op["T_o"]),
                    float(op["T_b"]),
                    float(op["strike"]),
                    kappa,
                    sigma,
                    face=float(op["face"]),
                )
                checks["jamshidian_call_exact"] = abs(recomp_opt["call_price"] - float(op["call_price"])) < 1e-12
                checks["jamshidian_put_exact"] = abs(recomp_opt["put_price"] - float(op["put_price"])) < 1e-12
                checks["put_call_parity_under_1e12"] = recomp_opt["put_call_parity_residual"] < 1e-12
            if witness.get("trinomial_tree") is not None:
                tr = witness["trinomial_tree"]
                checks["tree_curve_calibration_under_1e11"] = float(tr["max_initial_curve_calibration_error"]) < 1e-11
                checks["tree_positive_probabilities"] = float(tr["min_branch_probability"]) > 0.0
            math_valid = all(checks.values())

        elif wtype == "hjm_no_arbitrage_drift":
            inp = witness["inputs"]
            vm = str(inp["vol_model"])
            params = {k: float(v) for k, v in inp["params"].items()}
            t_ev = float(inp["t"])
            d_mode = str(inp["drift_mode"])
            d_bias = float(inp["drift_bias"])
            r_flat = float(inp["initial_flat_rate"])
            max_a_err = 0.0
            max_q_err = 0.0
            max_m_err = 0.0
            for row in witness["drift_grid"]:
                T = float(row["T"])
                sig, Sig_an, rho = _hjm_vol_and_integral(vm, params, t_ev, T)
                Sig_qd = _hjm_quadrature_Sigma(vm, params, t_ev, T)
                a_an = _hjm_alpha_from_sigma_Sigma(sig, Sig_an, rho)
                a_qd = _hjm_alpha_from_sigma_Sigma(sig, Sig_qd, rho)
                max_a_err = max(max_a_err, abs(a_an - float(row["alpha_hjm_analytic"])))
                max_q_err = max(max_q_err, abs(a_an - a_qd))
                m_chk = _hjm_martingale_check(vm, params, t_ev, T, math.exp(-r_flat * T), drift_mode=d_mode, drift_bias=d_bias)
                max_m_err = max(max_m_err, m_chk["martingale_abs_error"])
            checks["hjm_drift_analytic_exact"] = max_a_err < 1e-12
            checks["hjm_drift_quadrature_under_1e12"] = max_q_err < 1e-12
            checks["martingale_error_consistent"] = abs(max_m_err - float(witness["max_martingale_error"])) < 1e-11
            checks["no_arbitrage_flag_consistent"] = (max_m_err < 1e-12) == bool(witness["no_arbitrage_drift_satisfied"])
            math_valid = all(checks.values())

        else:
            errors.append(f"Unknown witness_type {wtype!r}.")
            math_valid = False
    except Exception as exc:
        errors.append(f"Independent mathematical verification failed: {exc}")
        math_valid = False

    valid = bool(digest_valid and math_valid)
    return _sanitize_for_json({
        "ok": True,
        "valid": valid,
        "witness_type": wtype,
        "digest_valid": bool(digest_valid),
        "math_valid": bool(math_valid),
        "checks": checks,
        "errors": errors,
    })


# ---------------------------------------------------------------------------
# OpenAI-Style Tool Schema & Unified Fuzzer-Safe Dispatcher
# ---------------------------------------------------------------------------

FIXED_INCOME_HJM_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #161: Fixed Income Yield Curve Bootstrapper & No-Arbitrage Auditor, "
            "Bond Pricing/Duration/Convexity/Key-Rate DV01 & Redington Immunization Verifier, "
            "Nelson-Siegel/Svensson Fitter, Vasicek/Hull-White Affine & Trinomial Tree Oracle, "
            "and Multi-Factor HJM No-Arbitrage Drift & Martingale Certifier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Fixed-income & term-structure action to execute.",
                },
                "payload": {
                    "type": "object",
                    "description": "Action-specific parameter payload.",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = FIXED_INCOME_HJM_ORACLE_SCHEMA
TOOL_SCHEMA = FIXED_INCOME_HJM_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return json.loads(_strict_dumps(FIXED_INCOME_HJM_ORACLE_SCHEMA))


_DISPATCH_UNSET: Any = object()


def dispatch_fixed_income_yield_curve_convexity_and_hjm_no_arbitrage_oracle(
    action: Any,
    payload: Any = _DISPATCH_UNSET,
) -> dict[str, Any]:
    """Fuzzer-safe unified dispatcher.

    Supports both:
      - Primary signature: `dispatch_...(action: str, payload: dict) -> dict`
      - Single-dict envelope: `dispatch_...({"action": ..., "payload": ...})` (or `"params"`)
    Never raises uncaught exceptions; always returns strict RFC-8259 finite JSON dict.
    """
    raw_action: Any = action
    raw_payload: Any = payload
    try:
        if payload is _DISPATCH_UNSET:
            if isinstance(action, Mapping):
                _check_input_structure(action)
                raw_action = action.get("action")
                if "payload" in action:
                    raw_payload = action.get("payload")
                elif "params" in action:
                    raw_payload = action.get("params")
                else:
                    raw_payload = {k: v for k, v in action.items() if k != "action"}
            elif isinstance(action, str) and action.lstrip().startswith("{"):
                if len(action.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                    return _error_response("INPUT_TOO_LARGE", "JSON argument exceeds byte limit.")
                parsed = json.loads(action)
                if not isinstance(parsed, Mapping):
                    return _error_response("INVALID_PAYLOAD", "JSON argument must decode to an object.")
                _check_input_structure(parsed)
                raw_action = parsed.get("action")
                if "payload" in parsed:
                    raw_payload = parsed.get("payload")
                elif "params" in parsed:
                    raw_payload = parsed.get("params")
                else:
                    raw_payload = {k: v for k, v in parsed.items() if k != "action"}
            elif isinstance(action, str):
                raw_payload = {}
            else:
                return _error_response("INVALID_ACTION", "Action must be a non-empty string.")

        if not isinstance(raw_action, str) or not raw_action.strip():
            return _error_response("INVALID_ACTION", "Action must be a non-empty string.")
        act = raw_action.strip()

        if isinstance(raw_payload, str):
            if len(raw_payload.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                return _error_response("INPUT_TOO_LARGE", "Payload JSON string exceeds byte limit.", action=act)
            raw_payload = json.loads(raw_payload)

        if not isinstance(raw_payload, Mapping):
            return _error_response("INVALID_PAYLOAD", "Payload must be a dict/object.", action=act)

        _check_input_structure(raw_payload)

        if act == "bootstrap_yield_curve":
            out = solve_bootstrap_yield_curve(raw_payload)
        elif act == "bond_analytics":
            out = solve_bond_analytics(raw_payload)
        elif act == "redington_immunization":
            out = solve_redington_immunization(raw_payload)
        elif act == "nelson_siegel_svensson":
            out = solve_nelson_siegel_svensson(raw_payload)
        elif act == "affine_vasicek_hull_white":
            out = solve_affine_vasicek_hull_white(raw_payload)
        elif act == "hjm_no_arbitrage_drift":
            out = solve_hjm_no_arbitrage_drift(raw_payload)
        elif act == "verify_witness":
            target = raw_payload.get("witness", raw_payload) if isinstance(raw_payload, Mapping) else raw_payload
            out = verify_fixed_income_witness(target)
        elif act == "certify":
            seed_val = _as_int(raw_payload.get("seed", DEFAULT_SEED), "seed", min_val=0, max_val=2**31 - 1)
            cert = certify_fixed_income_hjm_oracle(out_path=None, seed=seed_val)
            out = {"ok": bool(cert["payload"]["all_invariants_passed"]), "certification": cert}
        else:
            return _error_response(
                "UNKNOWN_ACTION",
                f"Unsupported action {act!r}. Valid actions: {', '.join(VALID_ACTIONS)}.",
                action=act,
            )

        # Final RFC-8259 strict finite JSON assertion
        _strict_dumps(out)
        return out
    except FixedIncomeOracleError as exc:
        return _error_response(
            exc.error_code,
            exc.message,
            action=str(raw_action) if isinstance(raw_action, str) else None,
            details=exc.details,
        )
    except json.JSONDecodeError as exc:
        return _error_response("INVALID_JSON", f"Malformed JSON input: {exc.msg}")
    except Exception as exc:
        return _error_response("INTERNAL_ERROR", f"{type(exc).__name__}: {exc}")


# Required concise alias & standard wrappers
dispatch_fixed_income_hjm_oracle = dispatch_fixed_income_yield_curve_convexity_and_hjm_no_arbitrage_oracle
run_tool = dispatch_fixed_income_yield_curve_convexity_and_hjm_no_arbitrage_oracle
execute_tool = dispatch_fixed_income_yield_curve_convexity_and_hjm_no_arbitrage_oracle
dispatch = dispatch_fixed_income_yield_curve_convexity_and_hjm_no_arbitrage_oracle


# ---------------------------------------------------------------------------
# Certification Suite (16 Invariants) & SHA-256 Receipt Verification
# ---------------------------------------------------------------------------


def verify_certification_receipt(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"valid": False, "error": f"Receipt file not found: {p}"}
    raw_bytes = p.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "error": f"Invalid JSON: {exc}"}
    if not isinstance(doc, Mapping):
        return {"valid": False, "error": "Receipt JSON must be an object."}
    payload = doc.get("payload")
    claimed_payload_sha = doc.get("payload_sha256")
    claimed_receipt_sha = doc.get("receipt_sha256")
    if not isinstance(payload, Mapping) or not isinstance(claimed_payload_sha, str) or not isinstance(claimed_receipt_sha, str):
        return {"valid": False, "error": "Receipt missing payload or sha256 fields."}
    recomp_payload_sha = _canonical_sha256(payload)
    body_no_rsha = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    recomp_receipt_sha = _canonical_sha256(body_no_rsha)
    p_ok = hmac.compare_digest(claimed_payload_sha, recomp_payload_sha)
    r_ok = hmac.compare_digest(claimed_receipt_sha, recomp_receipt_sha)
    inv_ok = bool(payload.get("all_invariants_passed") is True)
    return {
        "valid": bool(p_ok and r_ok and inv_ok),
        "payload_sha256_match": p_ok,
        "receipt_sha256_match": r_ok,
        "all_invariants_passed": inv_ok,
        "file_sha256": file_sha,
        "file_bytes": len(raw_bytes),
    }


verify_receipt = verify_certification_receipt


def certify_fixed_income_hjm_oracle(
    *,
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 mathematical & hardening certification invariants and optionally seal receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # INV-01: Multi-instrument sequential bootstrap (deposits + par/coupon bonds + swaps)
    boot_good = dispatch_fixed_income_hjm_oracle(
        "bootstrap_yield_curve",
        {
            "instruments": [
                {"id": "DEP_3M", "type": "deposit", "maturity": 0.25, "rate": 0.042},
                {"id": "DEP_6M", "type": "deposit", "maturity": 0.5, "rate": 0.0435},
                {"id": "BOND_1Y", "type": "par_bond", "maturity": 1.0, "coupon_rate": 0.045, "frequency": 2, "face": 100.0},
                {"id": "BOND_2Y", "type": "coupon_bond", "maturity": 2.0, "coupon_rate": 0.05, "frequency": 2, "face": 100.0, "price": 100.55},
                {"id": "BOND_3Y", "type": "par_bond", "maturity": 3.0, "coupon_rate": 0.048, "frequency": 2, "face": 100.0},
                {"id": "SWAP_5Y", "type": "swap", "maturity": 5.0, "swap_rate": 0.051, "frequency": 2, "notional": 1.0},
                {"id": "SWAP_7Y", "type": "swap", "maturity": 7.0, "swap_rate": 0.0525, "frequency": 2, "notional": 1.0},
                {"id": "SWAP_10Y", "type": "swap", "maturity": 10.0, "swap_rate": 0.054, "frequency": 2, "notional": 1.0},
            ],
            "query_maturities": [1.5, 4.0, 8.5],
        },
    )
    checks["inv01_bootstrap_multi_instrument_exact_repricing"] = bool(
        boot_good["ok"]
        and boot_good["repricing_verified"]
        and boot_good["max_repricing_residual"] < 1e-12
        and boot_good["no_arbitrage"] is True
        and len(boot_good["arbitrage_witnesses"]) == 0
    )

    # INV-02: Arbitrage curve detection (negative forward & negative DF) + portfolio witness
    boot_arb_fwd = dispatch_fixed_income_hjm_oracle(
        "bootstrap_yield_curve",
        {
            "instruments": [
                {"id": "Z_1Y", "type": "zero_bond", "maturity": 1.0, "face": 100.0, "price": 94.0},
                {"id": "Z_2Y", "type": "zero_bond", "maturity": 2.0, "face": 100.0, "price": 96.5},
            ]
        },
    )
    boot_arb_negdf = dispatch_fixed_income_hjm_oracle(
        "bootstrap_yield_curve",
        {
            "instruments": [
                {"id": "DEP_1Y", "type": "deposit", "maturity": 1.0, "rate": 0.05},
                {"id": "BOND_2Y_ARB", "type": "coupon_bond", "maturity": 2.0, "coupon_rate": 0.20, "frequency": 1, "face": 100.0, "price": 15.0},
            ]
        },
    )
    checks["inv02_bootstrap_arbitrage_detection_and_portfolio_witness"] = bool(
        boot_arb_fwd["ok"]
        and boot_arb_fwd["no_arbitrage"] is False
        and len(boot_arb_fwd["arbitrage_witnesses"]) >= 1
        and abs(boot_arb_fwd["arbitrage_witnesses"][0]["initial_arbitrage_profit"] - 0.025) < 1e-12
        and "traded_instrument_legs" in boot_arb_fwd["arbitrage_witnesses"][0]
        and boot_arb_negdf["ok"]
        and boot_arb_negdf["no_arbitrage"] is False
        and any(w["violation_type"] == "NON_POSITIVE_DISCOUNT_FACTOR" for w in boot_arb_negdf["arbitrage_witnesses"])
    )

    # INV-03: Fractional-maturity bond clean/dirty price & YTM quadratic convergence
    bond_res = dispatch_fixed_income_hjm_oracle(
        "bond_analytics",
        {
            "face": 100.0,
            "coupon_rate": 0.06,
            "maturity": 4.75,
            "frequency": 2,
            "clean_price": 102.35,
        },
    )
    checks["inv03_bond_clean_dirty_ytm_quadratic_convergence"] = bool(
        bond_res["ok"]
        and bond_res["verified"]
        and abs(bond_res["accrued_interest"] - 1.5) < 1e-12
        and abs(bond_res["dirty_price"] - 103.85) < 1e-12
        and bond_res["ytm_repricing_residual"] < 1e-13
        and bond_res["newton_iterations"] <= 12
    )

    # INV-04: Bond Macaulay/Modified duration, Convexity FD parity & Key-Rate DV01 sum
    bond_fd = dispatch_fixed_income_hjm_oracle(
        "bond_analytics",
        {
            "face": 1000.0,
            "coupon_rate": 0.055,
            "maturity": 10.0,
            "frequency": 2,
            "ytm": 0.048,
        },
    )
    checks["inv04_bond_duration_convexity_and_fd_derivative_parity"] = bool(
        bond_fd["ok"]
        and bond_fd["verified"]
        and bond_fd["fd_modified_duration_error"] < 1e-8
        and bond_fd["fd_convexity_error"] < 1e-5
        and bond_fd["key_rate_dv01"]["sum_exact_vs_parallel_error"] < 1e-12
        and bond_fd["key_rate_dv01"]["sum_fd_vs_parallel_error"] < 1e-6
    )

    # INV-05: Redington immunization barbell (+300/-300 bps surplus >= 0) & negative-control bullet
    red_barbell = dispatch_fixed_income_hjm_oracle(
        "redington_immunization",
        {
            "base_yield": 0.05,
            "compounding": "continuous",
            "liabilities": [{"time": 5.0, "amount": 1_000_000.0}],
            "asset_bonds": [
                {"id": "ZERO_2Y", "maturity": 2.0, "coupon_rate": 0.0, "face": 100.0},
                {"id": "ZERO_10Y", "maturity": 10.0, "coupon_rate": 0.0, "face": 100.0},
            ],
        },
    )
    red_bullet_fail = dispatch_fixed_income_hjm_oracle(
        "redington_immunization",
        {
            "base_yield": 0.05,
            "compounding": "continuous",
            "liabilities": [
                {"time": 2.0, "amount": 500_000.0},
                {"time": 10.0, "amount": 500_000.0},
            ],
            "asset_bonds": [
                {"id": "BULLET", "maturity": 5.207, "coupon_rate": 0.0, "face": 100.0},
            ],
            "weights": [9962.0],
        },
    )
    checks["inv05_redington_immunization_barbell_surplus_300bps"] = bool(
        red_barbell["ok"]
        and red_barbell["immunized"] is True
        and red_barbell["all_long_only"] is True
        and red_barbell["redington_checks"]["pv_matched"]
        and red_barbell["redington_checks"]["duration_matched"]
        and red_barbell["redington_checks"]["convexity_greater"]
        and red_barbell["redington_checks"]["min_surplus_over_shocks"] >= -1e-9
        and red_bullet_fail["ok"]
        and red_bullet_fail["immunized"] is False
    )

    # INV-06: Nelson-Siegel spot-forward integral & differential parity (including near-zero T)
    ns_eval = dispatch_fixed_income_hjm_oracle(
        "nelson_siegel_svensson",
        {
            "model": "ns",
            "mode": "evaluate",
            "maturities": [1e-7, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
            "params": {"beta0": 0.055, "beta1": -0.022, "beta2": 0.018, "tau1": 1.75},
        },
    )
    checks["inv06_nelson_siegel_spot_forward_integral_consistency"] = bool(
        ns_eval["ok"]
        and ns_eval["verified"]
        and ns_eval["max_spot_forward_integral_error"] < 1e-12
        and ns_eval["max_differential_identity_error"] < 1e-12
        and abs(ns_eval["spot_yields"][0] - (0.055 - 0.022)) < 1e-6
    )

    # INV-07: NSS damped Gauss-Newton fit recovery & spot-forward integral consistency
    nss_true = {"beta0": 0.052, "beta1": -0.018, "beta2": 0.025, "beta3": -0.015, "tau1": 1.2, "tau2": 6.5}
    nss_mats = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]
    nss_obs = [
        _nss_eval_point(T, nss_true["beta0"], nss_true["beta1"], nss_true["beta2"], nss_true["tau1"], nss_true["beta3"], nss_true["tau2"], is_nss=True)[0]
        for T in nss_mats
    ]
    nss_fit = dispatch_fixed_income_hjm_oracle(
        "nelson_siegel_svensson",
        {"model": "nss", "mode": "fit", "maturities": nss_mats, "observed_yields": nss_obs},
    )
    checks["inv07_nss_gauss_newton_exact_parameter_recovery"] = bool(
        nss_fit["ok"]
        and nss_fit["verified"]
        and nss_fit["fit_report"]["rmse"] < 1e-10
        and nss_fit["max_spot_forward_integral_error"] < 1e-12
    )

    # INV-08: Vasicek affine bond price, Riccati ODE residuals & RK4 backward ODE parity
    vas_res = dispatch_fixed_income_hjm_oracle(
        "affine_vasicek_hull_white",
        {
            "model": "vasicek",
            "kappa": 0.18,
            "theta": 0.055,
            "sigma": 0.016,
            "t": 0.5,
            "r_t": 0.038,
            "maturities": [1.0, 2.0, 5.0, 10.0, 20.0],
        },
    )
    checks["inv08_vasicek_affine_riccati_ode_and_rk4_parity"] = bool(
        vas_res["ok"]
        and vas_res["verified"]
        and vas_res["max_riccati_B_residual"] < 1e-13
        and vas_res["max_riccati_A_residual"] < 1e-13
        and vas_res["max_ode_crosscheck_error"] < 1e-10
        and vas_res["max_pde_residual"] < 1e-12
    )

    # INV-09: Jamshidian ZCB option pricing & put-call parity across strikes
    jam_prices = []
    jam_ok = True
    for k_strike in (0.78, 0.82, 0.86):
        jr = dispatch_fixed_income_hjm_oracle(
            "affine_vasicek_hull_white",
            {
                "model": "vasicek",
                "kappa": 0.15,
                "theta": 0.05,
                "sigma": 0.015,
                "t": 0.0,
                "r_t": 0.04,
                "maturities": [1.0, 5.0],
                "option": {"T_o": 1.0, "T_b": 5.0, "strike": k_strike, "face": 1.0},
                "run_trinomial_tree": False,
            },
        )
        if not (jr["ok"] and jr["option"]["put_call_parity_residual"] < 1e-13):
            jam_ok = False
        jam_prices.append((jr["option"]["call_price"], jr["option"]["put_price"]))
    # Call strictly decreasing in strike, Put strictly increasing in strike
    checks["inv09_jamshidian_zcb_option_and_put_call_parity"] = bool(
        jam_ok
        and jam_prices[0][0] > jam_prices[1][0] > jam_prices[2][0] > 0.0
        and 0.0 < jam_prices[0][1] < jam_prices[1][1] < jam_prices[2][1]
    )

    # INV-10: Hull-White (1994) trinomial tree exact curve calibration (< 1e-11) & Jamshidian parity
    hw_tree = dispatch_fixed_income_hjm_oracle(
        "affine_vasicek_hull_white",
        {
            "model": "hull_white",
            "kappa": 0.12,
            "sigma": 0.014,
            "t": 0.0,
            "initial_curve": {"type": "nss", **nss_true},
            "maturities": [1.0, 2.0, 5.0, 10.0],
            "option": {"T_o": 1.0, "T_b": 5.0, "strike": 0.80, "face": 1.0},
            "run_trinomial_tree": True,
            "tree_steps": 150,
        },
    )
    checks["inv10_hull_white_trinomial_tree_calibration_and_option_parity"] = bool(
        hw_tree["ok"]
        and hw_tree["verified"]
        and hw_tree["trinomial_tree"]["max_initial_curve_calibration_error"] < 1e-12
        and hw_tree["trinomial_tree"]["min_branch_probability"] > 0.0
        and hw_tree["trinomial_tree"]["tree_put_call_parity_residual"] < 1e-12
        and hw_tree["trinomial_tree"]["call_diff_vs_jamshidian"] < 5e-4
    )

    # INV-11: HJM Ho-Lee & Vasicek/Hull-White exponential drift + martingale identity
    hjm_hl = dispatch_fixed_income_hjm_oracle(
        "hjm_no_arbitrage_drift",
        {"vol_model": "ho_lee", "sigma": 0.012, "t": 1.5, "maturities": [2.0, 5.0, 10.0]},
    )
    hjm_vhw = dispatch_fixed_income_hjm_oracle(
        "hjm_no_arbitrage_drift",
        {"vol_model": "vasicek_hull_white", "sigma": 0.016, "kappa": 0.18, "t": 1.5, "maturities": [2.0, 5.0, 10.0]},
    )
    checks["inv11_hjm_ho_lee_and_vasicek_drift_quadrature_parity"] = bool(
        hjm_hl["ok"]
        and hjm_hl["quadrature_parity_verified"]
        and hjm_hl["no_arbitrage_drift_satisfied"]
        and hjm_hl["max_alpha_quad_error"] < 1e-12
        and hjm_hl["max_martingale_error"] < 1e-12
        and hjm_vhw["ok"]
        and hjm_vhw["quadrature_parity_verified"]
        and hjm_vhw["no_arbitrage_drift_satisfied"]
        and hjm_vhw["max_alpha_quad_error"] < 1e-12
        and hjm_vhw["max_martingale_error"] < 1e-12
    )

    # INV-12: HJM correlated two-factor humped volatility + zero-drift arbitrage rejection
    hjm_2f = dispatch_fixed_income_hjm_oracle(
        "hjm_no_arbitrage_drift",
        {
            "vol_model": "two_factor_humped",
            "sigma1": 0.011,
            "lambda1": 0.04,
            "a2": 0.003,
            "b2": 0.012,
            "lambda2": 0.5,
            "rho": -0.35,
            "t": 2.0,
            "maturities": [2.5, 4.0, 7.0, 12.0],
        },
    )
    hjm_zero_arb = dispatch_fixed_income_hjm_oracle(
        "hjm_no_arbitrage_drift",
        {
            "vol_model": "two_factor_humped",
            "sigma1": 0.011,
            "lambda1": 0.04,
            "a2": 0.003,
            "b2": 0.012,
            "lambda2": 0.5,
            "rho": -0.35,
            "t": 2.0,
            "maturities": [5.0, 10.0],
            "drift_mode": "zero",
        },
    )
    checks["inv12_hjm_two_factor_humped_correlated_drift_and_martingale"] = bool(
        hjm_2f["ok"]
        and hjm_2f["quadrature_parity_verified"]
        and hjm_2f["no_arbitrage_drift_satisfied"]
        and hjm_2f["max_alpha_quad_error"] < 1e-12
        and hjm_2f["max_martingale_error"] < 1e-12
        and hjm_zero_arb["ok"]
        and hjm_zero_arb["no_arbitrage_drift_satisfied"] is False
        and hjm_zero_arb["max_martingale_error"] > 1e-5
    )

    # INV-13: Cross-model mathematical identity: Vasicek B(t, T)*sigma == HJM exponential Sigma(t, T)
    cross_err = 0.0
    for b_row, h_row in zip(vas_res["bonds"], hjm_vhw["drift_grid"]):
        # Check at matched tau=T-t using exact Vasicek B vs HJM Sigma
        T_v = b_row["maturity"]
        _, B_v, _, _ = _vasicek_AB(0.5, T_v, 0.18, 0.055, 0.016)
        _, Sig_h, _ = _hjm_vol_and_integral("vasicek_hull_white", {"sigma": 0.016, "kappa": 0.18}, 0.5, T_v)
        cross_err = max(cross_err, abs(0.016 * B_v - Sig_h[0]))
    checks["inv13_cross_model_vasicek_vs_hjm_exponential_equivalence"] = bool(cross_err < 1e-14)

    # INV-14: Independent witness verifier & tamper rejection across ALL 6 witnesses
    witnesses = [boot_good, boot_arb_fwd, bond_res, red_barbell, nss_fit, hw_tree, hjm_2f]
    v_all_ok = all(verify_fixed_income_witness(w)["valid"] for w in witnesses)
    # Tamper tests: numeric tamper, flag tamper, digest tamper
    tamper_1 = copy.deepcopy(boot_good)
    tamper_1["discount_factors"][0] += 0.001
    tamper_2 = copy.deepcopy(hjm_2f)
    tamper_2["no_arbitrage_drift_satisfied"] = False
    tamper_3 = copy.deepcopy(red_barbell)
    tamper_3["witness_sha256"] = "0" * 64
    # Re-sign a mathematically forged witness (valid SHA-256, invalid math!)
    tamper_forged_math = copy.deepcopy(nss_fit)
    tamper_forged_math["spot_yields"][0] += 0.01
    tamper_forged_math = _attach_witness_digest(tamper_forged_math)
    checks["inv14_independent_witness_verifier_and_tamper_rejection"] = bool(
        v_all_ok
        and verify_fixed_income_witness(tamper_1)["valid"] is False
        and verify_fixed_income_witness(tamper_2)["valid"] is False
        and verify_fixed_income_witness(tamper_3)["valid"] is False
        and verify_fixed_income_witness(tamper_forged_math)["digest_valid"] is True
        and verify_fixed_income_witness(tamper_forged_math)["math_valid"] is False
        and verify_fixed_income_witness(tamper_forged_math)["valid"] is False
    )

    # INV-15: Adversarial fuzzer hardening (24 probes)
    adversarial_probes: list[tuple[Any, Any]] = [
        ("", {}),
        ("nonexistent_action", {}),
        (None, None),
        (12345, {}),
        ("bootstrap_yield_curve", {}),
        ("bootstrap_yield_curve", {"instruments": []}),
        ("bootstrap_yield_curve", {"instruments": [{"type": "deposit", "maturity": -1.0, "rate": 0.05}]}),
        ("bootstrap_yield_curve", {"instruments": [{"type": "deposit", "maturity": 1.0, "rate": 0.05}, {"type": "deposit", "maturity": 1.0, "rate": 0.06}]}),
        ("bootstrap_yield_curve", {"instruments": [{"type": "zero_bond", "maturity": 1.0, "price": -5.0}]}),
        ("bond_analytics", {"maturity": 0.0, "ytm": 0.05}),
        ("bond_analytics", {"maturity": 5.0, "price": 0.0}),
        ("bond_analytics", {"maturity": 5.0, "ytm": float("nan")}),
        ("bond_analytics", {"maturity": 5.0, "ytm": float("inf")}),
        ("bond_analytics", {"maturity": True, "ytm": 0.05}),
        ("bond_analytics", {"maturity": 5.0, "ytm": 0.05, "frequency": 7}),
        ("redington_immunization", {"liabilities": [], "asset_bonds": []}),
        ("nelson_siegel_svensson", {"model": "nss", "mode": "evaluate", "maturities": [2.0, 1.0], "params": nss_true}),
        ("nelson_siegel_svensson", {"model": "ns", "mode": "evaluate", "maturities": [1.0], "params": {"beta0": 0.05, "beta1": -0.01, "beta2": 0.01, "tau1": -1.0}}),
        ("affine_vasicek_hull_white", {"model": "vasicek", "kappa": -0.1, "sigma": 0.01, "maturities": [1.0]}),
        ("affine_vasicek_hull_white", {"model": "vasicek", "kappa": 0.1, "sigma": 0.0, "maturities": [1.0]}),
        ("affine_vasicek_hull_white", {"model": "vasicek", "t": 2.0, "maturities": [1.0]}),
        ("hjm_no_arbitrage_drift", {"vol_model": "ho_lee", "sigma": -0.01, "t": 1.0, "maturities": [2.0]}),
        ("hjm_no_arbitrage_drift", {"vol_model": "two_factor_humped", "rho": 1.5, "t": 1.0, "maturities": [2.0]}),
        ("hjm_no_arbitrage_drift", {"vol_model": "two_factor_humped", "t": 5.0, "maturities": [2.0]}),
    ]
    adv_rejected = 0
    adv_max_ms = 0.0
    for act, pl in adversarial_probes:
        tp0 = time.perf_counter()
        r_adv = dispatch_fixed_income_hjm_oracle(act, pl)
        adv_max_ms = max(adv_max_ms, (time.perf_counter() - tp0) * 1000.0)
        _strict_dumps(r_adv)
        if isinstance(r_adv, dict) and r_adv.get("ok") is False and isinstance(r_adv.get("error_code"), str):
            adv_rejected += 1
    checks["inv15_adversarial_fuzzer_hardening_and_zero_crash"] = bool(adv_rejected == len(adversarial_probes))

    # INV-16: Schema completeness, determinism, Owner-Sovereign contract
    schema = get_openai_tool_schema()
    hjm_det_1 = dispatch_fixed_income_hjm_oracle(
        "hjm_no_arbitrage_drift",
        {"vol_model": "vasicek_hull_white", "sigma": 0.015, "kappa": 0.2, "t": 1.0, "maturities": [2.0, 5.0]},
    )
    hjm_det_2 = dispatch_fixed_income_hjm_oracle(
        "hjm_no_arbitrage_drift",
        {"vol_model": "vasicek_hull_white", "sigma": 0.015, "kappa": 0.2, "t": 1.0, "maturities": [2.0, 5.0]},
    )
    checks["inv16_schema_determinism_and_owner_sovereign_contract"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and hjm_det_1["witness_sha256"] == hjm_det_2["witness_sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["pure_stdlib_numpy_only"] is True
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    payload_doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "seed": int(seed),
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed,
        "invariants_total": total,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "summary": {
            "status": "PASS" if all_passed else "FAIL",
            "invariants_ratio": f"{passed}/{total}",
            "elapsed_ms": elapsed_ms,
            "bootstrap_max_repricing_residual": boot_good["max_repricing_residual"],
            "bond_ytm_residual": bond_res["ytm_repricing_residual"],
            "redington_min_surplus_300bps": red_barbell["redington_checks"]["min_surplus_over_shocks"],
            "nss_fit_rmse": nss_fit["fit_report"]["rmse"],
            "nss_spot_forward_integral_error": nss_fit["max_spot_forward_integral_error"],
            "vasicek_riccati_max_residual": max(vas_res["max_riccati_B_residual"], vas_res["max_riccati_A_residual"]),
            "hw_tree_curve_calibration_error": hw_tree["trinomial_tree"]["max_initial_curve_calibration_error"],
            "hw_tree_vs_jamshidian_call_diff": hw_tree["trinomial_tree"]["call_diff_vs_jamshidian"],
            "hjm_2f_quad_error": hjm_2f["max_alpha_quad_error"],
            "hjm_2f_martingale_error": hjm_2f["max_martingale_error"],
            "adversarial_probes_rejected": f"{adv_rejected}/{len(adversarial_probes)}",
            "adversarial_max_probe_ms": round(adv_max_ms, 3),
            "base_weight_mutation": 0.0,
        },
    }
    payload_sha = _canonical_sha256(payload_doc)
    cert_body: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
        "payload": payload_doc,
        "payload_sha256": payload_sha,
    }
    cert_body["receipt_sha256"] = _canonical_sha256(cert_body)

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(_strict_dumps(cert_body, indent=2) + "\n", encoding="utf-8")

    return cert_body


certify_oracle = certify_fixed_income_hjm_oracle
run_certification = certify_fixed_income_hjm_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tool #161: Fixed Income Yield Curve, Convexity & HJM No-Arbitrage Oracle."
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["certify", "verify-receipt", "schema", "demo", "run"],
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help="Run full 16-invariant certification and write audits/fixed_income_hjm_oracle_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print FIXED_INCOME_HJM_ORACLE_SCHEMA JSON.")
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
            print(_strict_dumps(_error_response("MISSING_ACTION", "Missing --action for run command."), indent=2))
            return 1
        res = dispatch_fixed_income_hjm_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_fixed_income_hjm_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except FixedIncomeOracleError as exc:
            print(_strict_dumps(_error_response(exc.error_code, exc.message), indent=2))
            return 1
        cert = certify_fixed_income_hjm_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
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
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "FixedIncomeOracleError",
    "solve_bootstrap_yield_curve",
    "solve_bond_analytics",
    "solve_redington_immunization",
    "solve_nelson_siegel_svensson",
    "solve_affine_vasicek_hull_white",
    "solve_hjm_no_arbitrage_drift",
    "verify_fixed_income_witness",
    "FIXED_INCOME_HJM_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_fixed_income_yield_curve_convexity_and_hjm_no_arbitrage_oracle",
    "dispatch_fixed_income_hjm_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_fixed_income_hjm_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
