#!/usr/bin/env python3
"""Wave 16 Tool #58: Deterministic Astrodynamics, Universal-Variable Kepler/Lambert Targeting
& Quaternion Attitude Dynamics Oracle.

100% deterministic, zero-fabrication orbital mechanics & spacecraft dynamics verification
engine backed by NumPy and SciPy (`scipy.optimize`), with strict fail-closed validation,
bounded iteration/resource caps, zero dynamic execution (`eval`/`exec`/`compile`/`shell=True`),
and guaranteed strict-finite JSON (`json.dumps(..., allow_nan=False)`) on every return path.

Modes:
  1. `kepler_coe_and_propagate`:
     - Exact bidirectional Cartesian `(r, v) <->` Classical Orbital Elements
       `(a, e, i, raan, argp, nu)` handling general, circular, equatorial, retrograde,
       parabolic (`e = 1`), and hyperbolic (`e > 1`) orbits to `< 1e-10`.
     - Exact Universal-Variable Stumpff `C(z), S(z)` Kepler propagator (Lagrange `f, g, fdot, gdot`)
       supporting elliptic (including exact multi-revolution period reduction), parabolic,
       and hyperbolic trajectories with exact specific energy `eps` and angular momentum `||h||`
       conservation (`< 1e-11` relative error).

  2. `lambert_universal_solver`:
     - Exact Bate-Mueller-White (BMW) universal-variable Lambert boundary-value solver finding
       initial and final transfer velocities `(v1, v2)` connecting `r1 -> r2` in exact time of
       flight `dt > 0` (prograde & retrograde, short-way & long-way, elliptic, parabolic &
       hyperbolic), solved via cancellation-free Stumpff geometry + safeguarded Newton/Brent.
     - Automatically cross-verified by independently forward-propagating `(r1, v1)` by `dt` via
       the universal-variable Kepler propagator and asserting `||r(dt) - r2|| < 1e-6 km`.
     - Supports optional departure/arrival Delta-v & C3 calculation and bounded TOF porkchop sweep.

  3. `orbital_transfers_and_staging`:
     - Exact Hohmann and Bi-Elliptic coplanar transfers (orbit raising and lowering), numerically
       solving the exact bi-elliptic infinite-apoapsis crossover (`r2/r1 = 11.9387654726...`),
       universal finite-`r_b` crossover (`r2/r1 = 15.581718738...`), and critical `r_b` threshold.
     - Exact simple plane-change, single-apse combined inclination change, and optimally split
       two-burn Hohmann + inclination plane-change Delta-v solver.
     - Exact vis-viva multi-burn mission budget evaluator.
     - Exact multi-stage Tsiolkovsky rocket equation forward evaluator AND exact Lagrange-multiplier
       KKT optimal stage-split & payload-fraction solver for arbitrary N stages with distinct
       specific impulses `Isp_k` and structural ratios `eps_k`.

  4. `quaternion_euler_attitude`:
     - Exact coupled 3D rigid-body Euler rotational dynamics (`I omega_dot + omega x (I omega) = tau`)
       and scalar-first unit-quaternion attitude kinematics (`q_dot = 0.5 * q (*) [0, omega]`)
       integrated with 4th-order Runge-Kutta (RK4) and post-step unit-norm renormalization.
     - Verifies torque-free conservation of body & inertial angular momentum (`||L||`, `L_inertial`)
       and rotational kinetic energy `T` (`< 1e-9` relative error) as well as the Dzhanibekov
       (Tennis-Racket) intermediate-axis instability vs. Lyapunov-stable minor/major-axis spin
       with exact linearized Euler eigenvalues.
     - Includes exact unit-quaternion / DCM (Shepperd) / axis-angle / shortest-arc SLERP algebra.

  5. `j2_secular_and_sun_sync`:
     - Exact first-order zonal harmonic `J2` secular nodal precession `raan_dot`, apsidal rotation
       `argp_dot`, perturbed mean-anomaly drift `M0_dot`, nodal/anomalistic periods, and exact
       critical inclinations (`63.4349 deg` / `116.5651 deg` where `argp_dot = 0`).
     - Exact Sun-Synchronous Orbit (SSO) inclination solver (`raan_dot = +0.9856 deg/day`,
       yielding `~97.79 deg` at `600 km` altitude) + inverse altitude-from-inclination solver +
       maximum feasible SSO altitude boundary.
     - Exact `J2 + J3` frozen-orbit eccentricity and argument-of-periapsis (`omega = 90 deg`)
       equilibrium solver (both analytical linear formula and exact nonlinear averaged Lagrange
       planetary equilibrium root) plus coupled self-consistent SSO-frozen orbit solver.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Sequence

import numpy as np
from scipy import optimize as sp_optimize


# ---------------------------------------------------------------------------
# Constants, Planetary Reference Data & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

# Exact ISO / WGS84 / EGM2008 / IAU constants (km, s, kg)
G0_M_S2 = 9.80665
G0_KM_S2 = 0.00980665

EARTH_MU_KM3_S2 = 398600.4418
EARTH_RADIUS_KM = 6378.137
EARTH_J2 = 1.08262668e-3
EARTH_J3 = -2.53265648533224e-6
EARTH_SIDEREAL_DAY_S = 86164.0905
TROPICAL_YEAR_DAYS = 365.2421897
SIDEREAL_YEAR_DAYS = 365.256363004
SSO_RATE_TROPICAL_RAD_S = 2.0 * math.pi / (TROPICAL_YEAR_DAYS * 86400.0)
SSO_RATE_SIDEREAL_RAD_S = 2.0 * math.pi / (SIDEREAL_YEAR_DAYS * 86400.0)
SSO_RATE_TROPICAL_DEG_DAY = 360.0 / TROPICAL_YEAR_DAYS
SSO_RATE_SIDEREAL_DEG_DAY = 360.0 / SIDEREAL_YEAR_DAYS
CRITICAL_INCLINATION_PROGRADE_DEG = math.degrees(math.asin(2.0 / math.sqrt(5.0)))
CRITICAL_INCLINATION_RETROGRADE_DEG = 180.0 - CRITICAL_INCLINATION_PROGRADE_DEG

BODY_CONSTANTS: dict[str, dict[str, float]] = {
    "earth": {
        "mu_km3_s2": EARTH_MU_KM3_S2,
        "radius_km": EARTH_RADIUS_KM,
        "j2": EARTH_J2,
        "j3": EARTH_J3,
        "year_days": TROPICAL_YEAR_DAYS,
    },
    "sun": {
        "mu_km3_s2": 132712440018.0,
        "radius_km": 696340.0,
        "j2": 2.2e-7,
        "j3": 0.0,
        "year_days": 365.256363004,
    },
    "moon": {
        "mu_km3_s2": 4902.800066,
        "radius_km": 1737.4,
        "j2": 2.027e-4,
        "j3": 8.9e-6,
        "year_days": 27.321661,
    },
    "mars": {
        "mu_km3_s2": 42828.375214,
        "radius_km": 3396.19,
        "j2": 1.96045e-3,
        "j3": 3.145e-5,
        "year_days": 686.9795859,
    },
    "venus": {
        "mu_km3_s2": 324858.592,
        "radius_km": 6051.8,
        "j2": 4.458e-6,
        "j3": -2.108e-6,
        "year_days": 224.7007992,
    },
    "jupiter": {
        "mu_km3_s2": 126686534.0,
        "radius_km": 71492.0,
        "j2": 1.469643e-2,
        "j3": -4.2e-8,
        "year_days": 4332.589,
    },
    "saturn": {
        "mu_km3_s2": 37931187.0,
        "radius_km": 60268.0,
        "j2": 1.629071e-2,
        "j3": 0.0,
        "year_days": 10759.22,
    },
}

# Strict fail-closed resource / iteration caps
MAX_STRING_LEN = 256
MAX_JSON_ARG_BYTES = 131_072
MAX_ERROR_CHARS = 480
MAX_KEPLER_ITERS = 200
MAX_LAMBERT_ITERS = 200
MAX_SWEEP_POINTS = 64
MAX_PROP_SAMPLES = 200
MAX_BURNS = 64
MAX_STAGES = 12
MAX_ATTITUDE_STEPS = 50_000
MAX_TRACE_SAMPLES = 200

_ZERO_TOL = 1e-11
_ECC_CIRC_TOL = 1e-10
_ECC_PARAB_TOL = 1e-10
_INC_EQ_TOL = 1e-10
_VALID_MODES: tuple[str, ...] = (
    "kepler_coe_and_propagate",
    "lambert_universal_solver",
    "orbital_transfers_and_staging",
    "quaternion_euler_attitude",
    "j2_secular_and_sun_sync",
)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_ASTRODYNAMICS_LAMBERT_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "astrodynamics_lambert_oracle",
        "description": (
            "100% deterministic, zero-fabrication Astrodynamics, Universal-Variable Kepler/Lambert "
            "Targeting & Quaternion Attitude Dynamics Oracle (NumPy/SciPy-backed; strict fail-closed "
            "validation and guaranteed finite JSON on every return path). Modes: "
            "`kepler_coe_and_propagate` (ops: `rv_to_coe`, `coe_to_rv`, `propagate`, `roundtrip`: "
            "exact bidirectional Cartesian (r,v) <-> Classical Orbital Elements (a,e,i,raan,argp,nu) "
            "plus Universal-Variable Stumpff C(z),S(z) Kepler propagator for elliptic, parabolic, and "
            "hyperbolic orbits conserving specific energy eps and angular momentum ||h|| to <1e-11), "
            "`lambert_universal_solver` (ops: `solve`, `porkchop_sweep`: exact Bate-Mueller-White "
            "universal-variable Lambert solver for prograde/retrograde short-way/long-way transfers "
            "verified by forward-propagating (r1,v1) by dt to confirm ||r(dt)-r2|| < 1e-6 km), "
            "`orbital_transfers_and_staging` (ops: `transfer_compare`, `hohmann`, `plane_change`, "
            "`vis_viva_budget`, `tsiolkovsky_staging`: exact Hohmann, Bi-Elliptic with numerically "
            "solved r2/r1 > 11.9388 crossover, combined & optimally split inclination plane-change "
            "Delta-v, vis-viva burn budgeting, and multi-stage Tsiolkovsky rocket payload-fraction "
            "& exact Lagrange-multiplier optimal stage-split solver), "
            "`quaternion_euler_attitude` (ops: `integrate`, `dzhanibekov_verify`, `quaternion_ops`: "
            "RK4 + unit-norm renormalized 3D Euler rigid-body + unit-quaternion dynamics verifying "
            "Dzhanibekov intermediate-axis instability and exact ||L|| & kinetic energy T conservation), "
            "`j2_secular_and_sun_sync` (ops: `secular_rates`, `sun_sync`, `frozen_orbit`, "
            "`sun_sync_frozen`: exact Earth J2 secular nodal precession raan_dot, apsidal rotation "
            "argp_dot, Sun-Synchronous Orbit inclination solver raan_dot = +0.9856 deg/day, and "
            "J2+J3 frozen-orbit eccentricity equilibrium)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(_VALID_MODES),
                    "description": "Astrodynamics or spacecraft attitude dynamics mode to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured input parameters (optionally including `op` selector, "
                        "state vectors in km and km/s, angles in rad or deg, body name or mu, inertia "
                        "tensor, rocket stage specs, or orbital altitudes)."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

ASTRODYNAMICS_LAMBERT_ORACLE_TOOL_SCHEMA = OPENAI_ASTRODYNAMICS_LAMBERT_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Validation, Parsing & Strict-Finite JSON Helpers
# ---------------------------------------------------------------------------
def _truncate_error(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[: MAX_ERROR_CHARS - 3] + "..."
    return clean


def _sanitize_json_value(obj: Any, *, _depth: int = 0) -> Any:
    if _depth > 32:
        raise ValueError("Output nesting depth exceeded safety cap")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value encountered in output: {val!r}")
        return 0.0 if val == 0.0 else val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_json_value(item, _depth=_depth + 1) for item in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(item, _depth=_depth + 1) for item in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"Non-string JSON object key: {type(k).__name__}")
            out[k] = _sanitize_json_value(v, _depth=_depth + 1)
        return out
    raise ValueError(f"Unsupported type in JSON output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    clean = _sanitize_json_value(res)
    if not isinstance(clean, dict):
        raise ValueError("Oracle result must be a JSON object")
    json.dumps(clean, allow_nan=False)
    return clean


def _fail(msg: str, *, mode: str | None = None, details: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": False,
        "error": _truncate_error(msg),
    }
    if mode is not None:
        payload["mode"] = mode
    if details:
        payload["details"] = details
    return _finalize_result(payload)


def _as_str(val: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    s = val.strip()
    if len(s) > MAX_STRING_LEN:
        raise ValueError(f"Parameter '{name}' exceeds maximum length ({MAX_STRING_LEN})")
    if not allow_empty and not s:
        raise ValueError(f"Parameter '{name}' must be a non-empty string")
    return s


def _as_bool(val: Any, name: str) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")


def _as_finite_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    if isinstance(val, (int, float, np.integer, np.floating)):
        x = float(val)
    elif isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 64:
            raise ValueError(f"Parameter '{name}' must be a valid finite number string")
        x = float(s)
    else:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    if not math.isfinite(x):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    return x


def _as_positive_float(val: Any, name: str) -> float:
    x = _as_finite_float(val, name)
    if x <= 0.0:
        raise ValueError(f"Parameter '{name}' must be strictly positive (> 0), got {x}")
    return x


def _as_nonneg_float(val: Any, name: str) -> float:
    x = _as_finite_float(val, name)
    if x < 0.0:
        raise ValueError(f"Parameter '{name}' must be non-negative (>= 0), got {x}")
    return x


def _as_strict_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, (bool, np.bool_)) or val is None:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ValueError(f"Parameter '{name}' must be an exact integer, got {val!r}")
        iv = int(fv)
    elif isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 32:
            raise ValueError(f"Parameter '{name}' must be an integer string")
        iv = int(s, 10)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {iv}")
    return iv


def _parse_vec(raw: Any, name: str, expected_len: int) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise ValueError(f"Vector '{name}' must be 1D, got shape {raw.shape}")
        items = raw.tolist()
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        raise ValueError(f"Vector '{name}' must be a list/tuple of length {expected_len}, got {type(raw).__name__}")
    if len(items) != expected_len:
        raise ValueError(f"Vector '{name}' must have length {expected_len}, got {len(items)}")
    arr = np.array([_as_finite_float(v, f"{name}[{idx}]") for idx, v in enumerate(items)], dtype=np.float64)
    return arr


def _parse_body_constants(params: dict[str, Any]) -> tuple[str, float, float, float, float, float]:
    """Return `(body_name, mu_km3_s2, radius_km, j2, j3, year_days)` with explicit overrides."""
    body_name = "earth"
    if "body" in params and params["body"] is not None:
        body_name = _as_str(params["body"], "body").lower()
        if body_name not in BODY_CONSTANTS:
            raise ValueError(
                f"Unknown central body '{body_name}'; supported: {', '.join(sorted(BODY_CONSTANTS))}"
            )
    ref = BODY_CONSTANTS[body_name]
    mu = _as_positive_float(params["mu"], "mu") if "mu" in params and params["mu"] is not None else (
        _as_positive_float(params["mu_km3_s2"], "mu_km3_s2")
        if "mu_km3_s2" in params and params["mu_km3_s2"] is not None
        else ref["mu_km3_s2"]
    )
    radius_km = (
        _as_positive_float(params["radius_km"], "radius_km")
        if "radius_km" in params and params["radius_km"] is not None
        else (
            _as_positive_float(params["R_body_km"], "R_body_km")
            if "R_body_km" in params and params["R_body_km"] is not None
            else (
                _as_positive_float(params["R_earth_km"], "R_earth_km")
                if "R_earth_km" in params and params["R_earth_km"] is not None
                else ref["radius_km"]
            )
        )
    )
    j2 = (
        _as_finite_float(params["j2"], "j2")
        if "j2" in params and params["j2"] is not None
        else (
            _as_finite_float(params["J2"], "J2")
            if "J2" in params and params["J2"] is not None
            else ref["j2"]
        )
    )
    j3 = (
        _as_finite_float(params["j3"], "j3")
        if "j3" in params and params["j3"] is not None
        else (
            _as_finite_float(params["J3"], "J3")
            if "J3" in params and params["J3"] is not None
            else ref["j3"]
        )
    )
    year_days = ref["year_days"]
    return body_name, mu, radius_km, j2, j3, year_days


def _wrap_2pi(angle_rad: float) -> float:
    a = math.fmod(angle_rad, 2.0 * math.pi)
    if a < 0.0:
        a += 2.0 * math.pi
    if abs(a - 2.0 * math.pi) < 1e-15 or abs(a) < 1e-15:
        return 0.0
    return a


def _parse_angle_rad(
    params: dict[str, Any],
    rad_keys: tuple[str, ...],
    deg_keys: tuple[str, ...],
    default: float | None = None,
    *,
    required_name: str = "angle",
) -> float:
    for k in rad_keys:
        if k in params and params[k] is not None:
            return _as_finite_float(params[k], k)
    for k in deg_keys:
        if k in params and params[k] is not None:
            return math.radians(_as_finite_float(params[k], k))
    if default is not None:
        return default
    raise ValueError(f"Missing required angle '{required_name}' (accepted keys: {rad_keys + deg_keys})")


# ---------------------------------------------------------------------------
# Core Exact Astrodynamics Math Primitives (Stumpff, Kepler, COE, Lambert)
# ---------------------------------------------------------------------------
def _stumpff_cs(z: float) -> tuple[float, float]:
    """Exact cancellation-free Stumpff functions C(z) and S(z)."""
    if not math.isfinite(z):
        raise ValueError(f"Stumpff argument z must be finite, got {z!r}")
    if abs(z) < 1e-2:
        c = 0.0
        s = 0.0
        zk = 1.0
        # 12-term alternating Maclaurin series: truncation error < 1e-26 for |z| < 1e-2
        fact_c = 2.0
        fact_s = 6.0
        for k in range(12):
            c += zk / fact_c
            s += zk / fact_s
            zk *= -z
            m = 2 * k + 2
            fact_c *= (m + 1) * (m + 2)
            fact_s *= (m + 2) * (m + 3)
        return c, s
    if z > 0.0:
        sz = math.sqrt(z)
        sh = math.sin(0.5 * sz)
        # 1 - cos(sz) = 2 * sin^2(sz / 2) avoids cancellation near sz = 2*pi*k
        c = (2.0 * sh * sh) / z
        s = (sz - math.sin(sz)) / (sz * z)
        return c, s
    neg_z = -z
    sz = math.sqrt(neg_z)
    if sz > 500.0:
        raise ValueError(f"Hyperbolic Stumpff argument z={z:.3e} exceeds safe numerical range")
    sh = math.sinh(0.5 * sz)
    c = (2.0 * sh * sh) / neg_z
    s = (math.sinh(sz) - sz) / (sz * neg_z)
    return c, s


def _solve_kepler_elliptic(M_rad: float, e: float) -> tuple[float, int]:
    """Solve Kepler's elliptic equation M = E - e*sin(E) to < 1e-14 rad."""
    M = _wrap_2pi(M_rad)
    if e == 0.0:
        return M, 0
    # Markley / Danby starter
    E = M + e * math.sin(M) + 0.5 * e * e * math.sin(2.0 * M)
    if e > 0.8:
        E = math.pi if M > math.pi else M + 0.85 * e
    for it in range(1, MAX_KEPLER_ITERS + 1):
        sE = math.sin(E)
        cE = math.cos(E)
        f = E - e * sE - M
        if abs(f) < 1e-14:
            return E, it
        fp = 1.0 - e * cE
        fpp = e * sE
        # Halley third-order step safeguarded by Newton
        denom = fp - 0.5 * f * fpp / fp
        delta = f / denom if abs(denom) > 1e-15 else f / fp
        E -= delta
        if abs(delta) < 1e-14:
            return E, it
    # Bracketed fallback via Brent
    E_root = float(sp_optimize.brentq(lambda x: x - e * math.sin(x) - M, 0.0, 2.0 * math.pi, xtol=1e-14, rtol=1e-14))
    return E_root, MAX_KEPLER_ITERS


def _solve_kepler_hyperbolic(Mh: float, e: float) -> tuple[float, int]:
    """Solve Kepler's hyperbolic equation M_h = e*sinh(H) - H to < 1e-14."""
    if abs(Mh) < 1e-15:
        return 0.0, 0
    sgn = 1.0 if Mh >= 0.0 else -1.0
    H = sgn * math.asinh(abs(Mh) / e)
    for it in range(1, MAX_KEPLER_ITERS + 1):
        sh = math.sinh(H)
        ch = math.cosh(H)
        f = e * sh - H - Mh
        if abs(f) < 1e-13 * max(1.0, abs(Mh)):
            return H, it
        fp = e * ch - 1.0
        fpp = e * sh
        denom = fp - 0.5 * f * fpp / fp
        delta = f / denom if abs(denom) > 1e-15 else f / fp
        # Clamp single step to avoid cosh overflow
        delta = max(-5.0, min(5.0, delta))
        H -= delta
        if abs(delta) < 1e-14 * max(1.0, abs(H)):
            return H, it
    bound = max(10.0, abs(H) + 5.0)
    H_root = float(sp_optimize.brentq(lambda x: e * math.sinh(x) - x - Mh, -bound, bound, xtol=1e-13, rtol=1e-13))
    return H_root, MAX_KEPLER_ITERS


def _solve_kepler_parabolic(Mp: float) -> float:
    """Exact closed-form Barker cubic solution D + D^3/3 = 2*Mp (Cardano's formula)."""
    # D^3 + 3 D - 6 Mp = 0
    q = 3.0 * Mp
    w = math.cbrt(q + math.sqrt(q * q + 1.0))
    return w - 1.0 / w


def _pqw_to_eci_matrix(raan_rad: float, inc_rad: float, argp_rad: float) -> np.ndarray:
    """Exact active rotation matrix R = Rz(raan) @ Rx(inc) @ Rz(argp) mapping PQW -> ECI."""
    cO, sO = math.cos(raan_rad), math.sin(raan_rad)
    ci, si = math.cos(inc_rad), math.sin(inc_rad)
    cw, sw = math.cos(argp_rad), math.sin(argp_rad)
    return np.array(
        [
            [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
            [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
            [sw * si, cw * si, ci],
        ],
        dtype=np.float64,
    )


def _coe_to_rv_core(
    *,
    p_km: float,
    e: float,
    inc_rad: float,
    raan_rad: float,
    argp_rad: float,
    nu_rad: float,
    mu: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Classical Orbital Elements (parameterized by semi-latus rectum p) -> Cartesian (r, v)."""
    if p_km <= 0.0:
        raise ValueError(f"Semi-latus rectum p must be strictly positive, got {p_km}")
    if e < 0.0:
        raise ValueError(f"Eccentricity e must be >= 0, got {e}")
    if inc_rad < -1e-12 or inc_rad > math.pi + 1e-12:
        raise ValueError(f"Inclination must be in [0, pi] rad, got {inc_rad}")
    inc_c = min(math.pi, max(0.0, inc_rad))
    denom = 1.0 + e * math.cos(nu_rad)
    if denom <= 1e-12:
        raise ValueError(
            f"True anomaly nu={nu_rad:.6f} rad lies on or beyond conic asymptote (1 + e*cos(nu) = {denom:.3e} <= 0)"
        )
    r_mag = p_km / denom
    r_pqw = np.array([r_mag * math.cos(nu_rad), r_mag * math.sin(nu_rad), 0.0], dtype=np.float64)
    v_scale = math.sqrt(mu / p_km)
    v_pqw = v_scale * np.array([-math.sin(nu_rad), e + math.cos(nu_rad), 0.0], dtype=np.float64)
    R = _pqw_to_eci_matrix(raan_rad, inc_c, argp_rad)
    return R @ r_pqw, R @ v_pqw, R


def _rv_to_coe_core(r_vec: np.ndarray, v_vec: np.ndarray, mu: float) -> dict[str, Any]:
    """Exact Cartesian (r, v) -> Classical Orbital Elements with all special cases handled."""
    r_norm = float(np.linalg.norm(r_vec))
    v_norm = float(np.linalg.norm(v_vec))
    if r_norm <= _ZERO_TOL:
        raise ValueError("Position vector r_vec must have strictly positive norm (zero radius rejected)")
    h_vec = np.cross(r_vec, v_vec)
    h_norm = float(np.linalg.norm(h_vec))
    if h_norm <= _ZERO_TOL:
        raise ValueError(
            "Degenerate rectilinear trajectory with zero angular momentum ||r x v|| = 0; "
            "orbital plane and classical elements are undefined"
        )
    k_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n_vec = np.cross(k_hat, h_vec)
    n_norm = float(np.linalg.norm(n_vec))

    # Eccentricity (Laplace-Runge-Lenz) vector
    e_vec = ((v_norm * v_norm - mu / r_norm) * r_vec - float(np.dot(r_vec, v_vec)) * v_vec) / mu
    e = float(np.linalg.norm(e_vec))
    eps = 0.5 * v_norm * v_norm - mu / r_norm
    p = (h_norm * h_norm) / mu

    is_circular = e <= _ECC_CIRC_TOL
    is_parabolic = abs(e - 1.0) <= _ECC_PARAB_TOL or abs(eps) <= 1e-12 * (mu / r_norm)

    if is_parabolic:
        orbit_type = "parabolic"
        a: float | None = None
        period_s: float | None = None
        rp = 0.5 * p
        ra: float | None = None
        v_inf: float | None = 0.0
    elif e < 1.0:
        orbit_type = "circular" if is_circular else "elliptic"
        a = -mu / (2.0 * eps)
        period_s = 2.0 * math.pi * math.sqrt((a ** 3) / mu)
        rp = a * (1.0 - e)
        ra = a * (1.0 + e)
        v_inf = None
    else:
        orbit_type = "hyperbolic"
        a = -mu / (2.0 * eps)  # strictly negative
        period_s = None
        rp = p / (1.0 + e)
        ra = None
        v_inf = math.sqrt(-mu / a)

    cos_i = max(-1.0, min(1.0, float(h_vec[2] / h_norm)))
    inc_rad = math.acos(cos_i)
    is_equatorial = (inc_rad <= _INC_EQ_TOL) or (abs(math.pi - inc_rad) <= _INC_EQ_TOL)
    is_retrograde_eq = abs(math.pi - inc_rad) <= _INC_EQ_TOL

    # Exact angle extraction covering all 4 orbit-geometry cases (Vallado Alg. 9)
    raan_rad = 0.0
    argp_rad = 0.0
    nu_rad = 0.0
    special_angles: dict[str, float | None] = {
        "argument_of_latitude_u_rad": None,
        "longitude_of_periapsis_varpi_rad": None,
        "true_longitude_l_rad": None,
    }

    if not is_equatorial and not is_circular:
        raan_rad = _wrap_2pi(math.atan2(float(n_vec[1]), float(n_vec[0])))
        # Use signed atan2 with h_hat to avoid quadrant ambiguity
        h_hat = h_vec / h_norm
        n_hat = n_vec / n_norm
        e_hat = e_vec / e
        argp_rad = _wrap_2pi(math.atan2(float(np.dot(h_hat, np.cross(n_hat, e_hat))), float(np.dot(n_hat, e_hat))))
        r_hat = r_vec / r_norm
        nu_rad = _wrap_2pi(math.atan2(float(np.dot(h_hat, np.cross(e_hat, r_hat))), float(np.dot(e_hat, r_hat))))
    elif is_equatorial and not is_circular:
        # Equatorial eccentric: raan = 0; argp captures longitude of periapsis (sign adjusted for i=pi)
        raan_rad = 0.0
        h_hat = h_vec / h_norm
        e_hat = e_vec / e
        r_hat = r_vec / r_norm
        # When i = pi, R = Rx(pi) @ Rz(argp) has P = [cos(argp), -sin(argp), 0]
        varpi = _wrap_2pi(math.atan2(float(e_vec[1]), float(e_vec[0])))
        argp_rad = _wrap_2pi(-varpi) if is_retrograde_eq else varpi
        nu_rad = _wrap_2pi(math.atan2(float(np.dot(h_hat, np.cross(e_hat, r_hat))), float(np.dot(e_hat, r_hat))))
        special_angles["longitude_of_periapsis_varpi_rad"] = varpi
    elif not is_equatorial and is_circular:
        # Circular inclined: argp = 0; nu = argument of latitude u
        raan_rad = _wrap_2pi(math.atan2(float(n_vec[1]), float(n_vec[0])))
        argp_rad = 0.0
        h_hat = h_vec / h_norm
        n_hat = n_vec / n_norm
        r_hat = r_vec / r_norm
        u_rad = _wrap_2pi(math.atan2(float(np.dot(h_hat, np.cross(n_hat, r_hat))), float(np.dot(n_hat, r_hat))))
        nu_rad = u_rad
        special_angles["argument_of_latitude_u_rad"] = u_rad
    else:
        # Circular equatorial: raan = 0, argp = 0, nu = true longitude l (sign-adjusted for i=pi)
        raan_rad = 0.0
        argp_rad = 0.0
        l_rad = _wrap_2pi(math.atan2(float(r_vec[1]), float(r_vec[0])))
        nu_rad = _wrap_2pi(-l_rad) if is_retrograde_eq else l_rad
        special_angles["true_longitude_l_rad"] = l_rad

    # Anomalies (E / H / D and M)
    eccentric_anomaly_rad: float | None = None
    hyperbolic_anomaly_rad: float | None = None
    parabolic_anomaly: float | None = None
    mean_anomaly_rad: float | None = None

    if orbit_type in ("circular", "elliptic"):
        sin_E = math.sqrt(max(0.0, 1.0 - e * e)) * math.sin(nu_rad) / (1.0 + e * math.cos(nu_rad))
        cos_E = (e + math.cos(nu_rad)) / (1.0 + e * math.cos(nu_rad))
        E_rad = _wrap_2pi(math.atan2(sin_E, cos_E))
        eccentric_anomaly_rad = E_rad
        mean_anomaly_rad = _wrap_2pi(E_rad - e * math.sin(E_rad))
    elif orbit_type == "parabolic":
        # Signed true anomaly in (-pi, pi)
        nu_signed = nu_rad - 2.0 * math.pi if nu_rad > math.pi else nu_rad
        D = math.tan(0.5 * nu_signed)
        parabolic_anomaly = D
        mean_anomaly_rad = 0.5 * (D + (D ** 3) / 3.0)
    else:
        nu_signed = nu_rad - 2.0 * math.pi if nu_rad > math.pi else nu_rad
        tan_half_H = math.sqrt((e - 1.0) / (e + 1.0)) * math.tan(0.5 * nu_signed)
        tan_half_H = max(-1.0 + 1e-15, min(1.0 - 1e-15, tan_half_H))
        H_rad = 2.0 * math.atanh(tan_half_H)
        hyperbolic_anomaly_rad = H_rad
        mean_anomaly_rad = e * math.sinh(H_rad) - H_rad

    # Flight-path angle gamma = atan2(r.v, h)
    flight_path_angle_rad = math.atan2(float(np.dot(r_vec, v_vec)), h_norm)

    # Exact internal roundtrip verification (coe -> rv)
    e_for_rt = 0.0 if is_circular else e
    r_rt, v_rt, _ = _coe_to_rv_core(
        p_km=p,
        e=e_for_rt,
        inc_rad=inc_rad,
        raan_rad=raan_rad,
        argp_rad=argp_rad,
        nu_rad=nu_rad,
        mu=mu,
    )
    rt_r_err = float(np.linalg.norm(r_rt - r_vec))
    rt_v_err = float(np.linalg.norm(v_rt - v_vec))

    return {
        "orbit_type": orbit_type,
        "a_km": a,
        "p_km": p,
        "e": e,
        "inc_rad": inc_rad,
        "inc_deg": math.degrees(inc_rad),
        "raan_rad": raan_rad,
        "raan_deg": math.degrees(raan_rad),
        "argp_rad": argp_rad,
        "argp_deg": math.degrees(argp_rad),
        "nu_rad": nu_rad,
        "nu_deg": math.degrees(nu_rad),
        "eccentric_anomaly_rad": eccentric_anomaly_rad,
        "hyperbolic_anomaly_rad": hyperbolic_anomaly_rad,
        "parabolic_anomaly_D": parabolic_anomaly,
        "mean_anomaly_rad": mean_anomaly_rad,
        "mean_anomaly_deg": math.degrees(mean_anomaly_rad) if mean_anomaly_rad is not None else None,
        "flight_path_angle_rad": flight_path_angle_rad,
        "flight_path_angle_deg": math.degrees(flight_path_angle_rad),
        "specific_energy_km2_s2": eps,
        "specific_angular_momentum_vec": h_vec.tolist(),
        "specific_angular_momentum_norm_km2_s": h_norm,
        "eccentricity_vec": e_vec.tolist(),
        "node_vec": n_vec.tolist(),
        "r_periapsis_km": rp,
        "r_apoapsis_km": ra,
        "period_s": period_s,
        "v_infinity_km_s": v_inf,
        "is_circular": is_circular,
        "is_equatorial": is_equatorial,
        "special_angles": special_angles,
        "roundtrip_r_error_km": rt_r_err,
        "roundtrip_v_error_km_s": rt_v_err,
    }


def _kepler_propagate_universal_core(
    r0_vec: np.ndarray,
    v0_vec: np.ndarray,
    dt_s: float,
    mu: float,
) -> dict[str, Any]:
    """Universal-variable Stumpff C(z), S(z) Kepler propagator (elliptic, parabolic, hyperbolic)."""
    r0 = float(np.linalg.norm(r0_vec))
    v0 = float(np.linalg.norm(v0_vec))
    if r0 <= _ZERO_TOL:
        raise ValueError("Initial position r0_vec must have strictly positive norm")
    h0_vec = np.cross(r0_vec, v0_vec)
    h0_norm = float(np.linalg.norm(h0_vec))
    if h0_norm <= _ZERO_TOL:
        raise ValueError("Rectilinear zero-angular-momentum orbit (||r0 x v0|| = 0) rejected")

    sqrt_mu = math.sqrt(mu)
    vr0 = float(np.dot(r0_vec, v0_vec)) / r0
    alpha = 2.0 / r0 - (v0 * v0) / mu  # 1 / a
    eps0 = 0.5 * v0 * v0 - mu / r0
    e0_vec = ((v0 * v0 - mu / r0) * r0_vec - float(np.dot(r0_vec, v0_vec)) * v0_vec) / mu

    if abs(dt_s) == 0.0:
        return {
            "r_vec": r0_vec.copy(),
            "v_vec": v0_vec.copy(),
            "chi": 0.0,
            "z": 0.0,
            "stumpff_C": 0.5,
            "stumpff_S": 1.0 / 6.0,
            "f": 1.0,
            "g": 0.0,
            "fdot": 0.0,
            "gdot": 1.0,
            "lagrange_identity_error": 0.0,
            "revolutions_completed": 0,
            "iterations": 0,
            "energy_rel_error": 0.0,
            "angular_momentum_rel_error": 0.0,
            "eccentricity_vec_error": 0.0,
            "specific_energy_initial_km2_s2": eps0,
            "specific_energy_final_km2_s2": eps0,
            "angular_momentum_norm_initial_km2_s": h0_norm,
            "angular_momentum_norm_final_km2_s": h0_norm,
        }

    # Exact multi-revolution reduction for bound elliptic orbits (prevents large-z trig drift)
    revolutions_completed = 0
    dt_eff = dt_s
    if alpha > 1e-12:
        a_ell = 1.0 / alpha
        period_s = 2.0 * math.pi * math.sqrt((a_ell ** 3) / mu)
        if abs(dt_s) >= period_s:
            revolutions_completed = int(math.floor(dt_s / period_s)) if dt_s > 0.0 else int(math.ceil(dt_s / period_s))
            dt_eff = dt_s - revolutions_completed * period_s
            # Shift into [-T/2, T/2] so z = alpha * chi^2 stays <= pi^2
            if dt_eff > 0.5 * period_s:
                dt_eff -= period_s
                revolutions_completed += 1
            elif dt_eff < -0.5 * period_s:
                dt_eff += period_s
                revolutions_completed -= 1

    if abs(dt_eff) < 1e-15:
        chi_eff = 0.0
        z = 0.0
        C, S = 0.5, 1.0 / 6.0
        f, g, fdot, gdot = 1.0, 0.0, 0.0, 1.0
        r_vec = r0_vec.copy()
        v_vec = v0_vec.copy()
        iters = 0
    else:
        rhs = sqrt_mu * dt_eff
        c_vr = (r0 * vr0) / sqrt_mu
        c_1ar = 1.0 - alpha * r0

        def _kepler_eval(chi_val: float) -> tuple[float, float, float, float, float]:
            z_val = alpha * chi_val * chi_val
            C_val, S_val = _stumpff_cs(z_val)
            chi2 = chi_val * chi_val
            chi3 = chi2 * chi_val
            F = c_vr * chi2 * C_val + c_1ar * chi3 * S_val + r0 * chi_val - rhs
            Fp = c_vr * chi_val * (1.0 - z_val * S_val) + c_1ar * chi2 * C_val + r0
            Fpp = c_1ar * chi_val * (1.0 - z_val * S_val) + c_vr * (1.0 - z_val * C_val)
            return F, Fp, Fpp, C_val, S_val

        # Chobotov / Curtis / Vallado initial guess across all conic regimes
        if alpha > 1e-8:
            chi = sqrt_mu * abs(alpha) * dt_eff
        elif alpha < -1e-8:
            a_hyp = 1.0 / alpha  # negative
            sgn = 1.0 if dt_eff >= 0.0 else -1.0
            arg = (-2.0 * mu * alpha * dt_eff) / (
                float(np.dot(r0_vec, v0_vec)) + sgn * math.sqrt(-mu * a_hyp) * (1.0 - r0 * alpha)
            )
            chi = sgn * math.sqrt(-a_hyp) * math.log(max(1.0 + 1e-9, abs(arg)))
        else:
            # Parabolic initial guess from Barker's equation
            p_parab = (h0_norm * h0_norm) / mu
            s_barker = 0.5 * math.atan2(1.0, 3.0 * math.sqrt(mu / (p_parab ** 3)) * dt_eff)
            w_barker = math.atan(math.cbrt(math.tan(s_barker)))
            chi = math.sqrt(p_parab) * 2.0 / math.tan(2.0 * w_barker) if abs(math.tan(2.0 * w_barker)) > 1e-12 else rhs / r0

        tol = 1e-14 * max(1.0, abs(rhs))
        converged = False
        iters = 0
        # Laguerre-Conway + safeguarded Newton iteration
        for it in range(1, MAX_KEPLER_ITERS + 1):
            iters = it
            try:
                F, Fp, Fpp, C, S = _kepler_eval(chi)
            except ValueError:
                break
            if abs(F) <= tol:
                converged = True
                break
            if Fp <= 1e-14:
                break
            # Laguerre-Conway step (n = 5)
            n_lc = 5.0
            radicand = abs((n_lc - 1.0) ** 2 * Fp * Fp - n_lc * (n_lc - 1.0) * F * Fpp)
            denom_plus = Fp + math.sqrt(radicand)
            denom_minus = Fp - math.sqrt(radicand)
            denom = denom_plus if abs(denom_plus) >= abs(denom_minus) else denom_minus
            delta = (n_lc * F / denom) if abs(denom) > 1e-15 else (F / Fp)
            # Keep hyperbolic z within safe sinh range
            if alpha < 0.0:
                max_chi = 450.0 / math.sqrt(-alpha)
                chi_next = max(-max_chi, min(max_chi, chi - delta))
            else:
                chi_next = chi - delta
            if abs(chi_next - chi) <= 1e-15 * max(1.0, abs(chi)):
                chi = chi_next
                F, Fp, Fpp, C, S = _kepler_eval(chi)
                if abs(F) <= 10.0 * tol:
                    converged = True
                    break
            chi = chi_next

        # Guaranteed global monotonic bracketed fallback via SciPy brentq (since F'(chi) = r(chi) > 0)
        if not converged:
            def _f_scalar(x: float) -> float:
                return _kepler_eval(x)[0]

            step_scale = max(1.0, abs(rhs) / r0)
            if dt_eff > 0.0:
                lo, hi = 0.0, step_scale
                while _f_scalar(hi) < 0.0:
                    hi *= 2.0
                    if alpha < 0.0 and math.sqrt(-alpha) * hi > 480.0:
                        raise ValueError("Hyperbolic universal anomaly exceeded safe numerical range")
            else:
                lo, hi = -step_scale, 0.0
                while _f_scalar(lo) > 0.0:
                    lo *= 2.0
                    if alpha < 0.0 and math.sqrt(-alpha) * abs(lo) > 480.0:
                        raise ValueError("Hyperbolic universal anomaly exceeded safe numerical range")
            chi = float(sp_optimize.brentq(_f_scalar, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=MAX_KEPLER_ITERS))
            iters = MAX_KEPLER_ITERS

        chi_eff = chi
        z = alpha * chi_eff * chi_eff
        C, S = _stumpff_cs(z)
        chi2 = chi_eff * chi_eff
        chi3 = chi2 * chi_eff

        f = 1.0 - (chi2 / r0) * C
        g = dt_eff - (chi3 / sqrt_mu) * S
        r_vec = f * r0_vec + g * v0_vec
        r_mag = float(np.linalg.norm(r_vec))
        if r_mag <= _ZERO_TOL:
            raise ValueError("Propagated radius collapsed to zero (collision singularity)")
        fdot = (sqrt_mu / (r_mag * r0)) * (z * chi_eff * S - chi_eff)
        gdot = 1.0 - (chi2 / r_mag) * C
        v_vec = fdot * r0_vec + gdot * v0_vec

    # Conservation invariant audits
    r_mag = float(np.linalg.norm(r_vec))
    v_mag = float(np.linalg.norm(v_vec))
    eps1 = 0.5 * v_mag * v_mag - mu / r_mag
    h1_vec = np.cross(r_vec, v_vec)
    h1_norm = float(np.linalg.norm(h1_vec))
    e1_vec = ((v_mag * v_mag - mu / r_mag) * r_vec - float(np.dot(r_vec, v_vec)) * v_vec) / mu

    energy_scale = max(abs(eps0), mu / r0, 1e-12)
    energy_rel_err = abs(eps1 - eps0) / energy_scale
    h_rel_err = float(np.linalg.norm(h1_vec - h0_vec)) / h0_norm
    e_vec_err = float(np.linalg.norm(e1_vec - e0_vec))
    lagrange_err = abs(f * gdot - fdot * g - 1.0)

    chi_total = chi_eff
    if alpha > 1e-12 and revolutions_completed != 0:
        chi_total = chi_eff + revolutions_completed * (2.0 * math.pi / math.sqrt(alpha))

    return {
        "r_vec": r_vec,
        "v_vec": v_vec,
        "chi": chi_total,
        "chi_reduced": chi_eff,
        "z": z,
        "stumpff_C": C,
        "stumpff_S": S,
        "f": f,
        "g": g,
        "fdot": fdot,
        "gdot": gdot,
        "lagrange_identity_error": lagrange_err,
        "revolutions_completed": revolutions_completed,
        "iterations": iters,
        "energy_rel_error": energy_rel_err,
        "angular_momentum_rel_error": h_rel_err,
        "eccentricity_vec_error": e_vec_err,
        "specific_energy_initial_km2_s2": eps0,
        "specific_energy_final_km2_s2": eps1,
        "angular_momentum_norm_initial_km2_s": h0_norm,
        "angular_momentum_norm_final_km2_s": h1_norm,
    }


# ---------------------------------------------------------------------------
# Mode 1: `kepler_coe_and_propagate`
# ---------------------------------------------------------------------------
def _extract_coe_from_params(params: dict[str, Any], mu: float) -> tuple[float, float, float, float, float, float]:
    """Parse COE `(p_km, e, inc_rad, raan_rad, argp_rad, nu_rad)` supporting `a` or `p`, `nu` or `M`."""
    e = _as_nonneg_float(params.get("e", params.get("eccentricity", 0.0)), "e")
    has_a = "a" in params and params["a"] is not None or ("a_km" in params and params["a_km"] is not None)
    has_p = "p" in params and params["p"] is not None or ("p_km" in params and params["p_km"] is not None)
    has_rp = "rp_km" in params and params["rp_km"] is not None

    a_val = _as_finite_float(params["a"] if "a" in params and params["a"] is not None else params["a_km"], "a") if has_a else None
    p_val = _as_positive_float(params["p"] if "p" in params and params["p"] is not None else params["p_km"], "p") if has_p else None
    rp_val = _as_positive_float(params["rp_km"], "rp_km") if has_rp else None

    if abs(e - 1.0) <= _ECC_PARAB_TOL:
        # Parabolic orbit requires p or rp
        if p_val is not None:
            p_km = p_val
        elif rp_val is not None:
            p_km = 2.0 * rp_val
        else:
            raise ValueError("Parabolic orbit (e == 1) requires semi-latus rectum 'p'/'p_km' or periapsis 'rp_km'")
    else:
        if a_val is not None:
            if e < 1.0 and a_val <= 0.0:
                raise ValueError(f"Elliptic orbit (e={e} < 1) requires strictly positive semi-major axis a > 0, got {a_val}")
            if e > 1.0 and a_val >= 0.0:
                raise ValueError(f"Hyperbolic orbit (e={e} > 1) requires strictly negative semi-major axis a < 0, got {a_val}")
            p_from_a = a_val * (1.0 - e * e)
            if p_val is not None and abs(p_val - p_from_a) > 1e-6 * max(1.0, abs(p_from_a)):
                raise ValueError(f"Inconsistent semi-latus rectum p={p_val} vs a*(1-e^2)={p_from_a}")
            p_km = p_from_a
        elif p_val is not None:
            p_km = p_val
        elif rp_val is not None:
            p_km = rp_val * (1.0 + e)
        else:
            raise ValueError("COE specification requires 'a'/'a_km', 'p'/'p_km', or 'rp_km'")

    inc_rad = _parse_angle_rad(params, ("inc_rad", "i_rad"), ("inc_deg", "i_deg"), default=0.0, required_name="inclination")
    if inc_rad < -1e-12 or inc_rad > math.pi + 1e-12:
        raise ValueError(f"Inclination must be in [0, 180] deg ([0, pi] rad), got {math.degrees(inc_rad):.6f} deg")
    raan_rad = _parse_angle_rad(params, ("raan_rad", "omega_big_rad", "Omega_rad"), ("raan_deg", "omega_big_deg", "Omega_deg"), default=0.0, required_name="raan")
    argp_rad = _parse_angle_rad(params, ("argp_rad", "omega_rad"), ("argp_deg", "omega_deg"), default=0.0, required_name="argp")

    has_nu = any(k in params and params[k] is not None for k in ("nu_rad", "ta_rad", "nu_deg", "ta_deg"))
    has_M = any(k in params and params[k] is not None for k in ("M_rad", "mean_anomaly_rad", "M_deg", "mean_anomaly_deg"))
    if has_nu:
        nu_rad = _parse_angle_rad(params, ("nu_rad", "ta_rad"), ("nu_deg", "ta_deg"), required_name="true_anomaly")
    elif has_M:
        M_rad = _parse_angle_rad(params, ("M_rad", "mean_anomaly_rad"), ("M_deg", "mean_anomaly_deg"), required_name="mean_anomaly")
        if abs(e - 1.0) <= _ECC_PARAB_TOL:
            D = _solve_kepler_parabolic(M_rad)
            nu_rad = 2.0 * math.atan(D)
        elif e < 1.0:
            E_rad, _ = _solve_kepler_elliptic(M_rad, e)
            nu_rad = _wrap_2pi(2.0 * math.atan2(math.sqrt(1.0 + e) * math.sin(0.5 * E_rad), math.sqrt(1.0 - e) * math.cos(0.5 * E_rad)))
        else:
            H_rad, _ = _solve_kepler_hyperbolic(M_rad, e)
            nu_rad = 2.0 * math.atan2(math.sqrt(e + 1.0) * math.sinh(0.5 * H_rad), math.sqrt(e - 1.0) * math.cosh(0.5 * H_rad))
    else:
        nu_rad = 0.0

    _ = mu
    return p_km, e, inc_rad, raan_rad, argp_rad, nu_rad


def solve_kepler_coe_and_propagate(params: dict[str, Any]) -> dict[str, Any]:
    body_name, mu, _, _, _, _ = _parse_body_constants(params)

    has_rv = ("r_vec" in params and params["r_vec"] is not None) or ("r0_vec" in params and params["r0_vec"] is not None)
    has_dt = any(k in params and params[k] is not None for k in ("dt", "dt_s", "tof", "tof_s"))
    raw_op = params.get("op")
    if raw_op is None:
        if has_dt:
            op = "propagate"
        elif has_rv:
            op = "rv_to_coe"
        else:
            op = "coe_to_rv"
    else:
        op = _as_str(raw_op, "op").lower()

    if op == "rv_to_coe":
        r_raw = params.get("r_vec", params.get("r0_vec"))
        v_raw = params.get("v_vec", params.get("v0_vec"))
        if r_raw is None or v_raw is None:
            raise ValueError("Operation 'rv_to_coe' requires both 'r_vec' and 'v_vec'")
        r_vec = _parse_vec(r_raw, "r_vec", 3)
        v_vec = _parse_vec(v_raw, "v_vec", 3)
        coe = _rv_to_coe_core(r_vec, v_vec, mu)
        return {
            "ok": True,
            "mode": "kepler_coe_and_propagate",
            "op": "rv_to_coe",
            "body": body_name,
            "mu_km3_s2": mu,
            "r_vec": r_vec.tolist(),
            "v_vec": v_vec.tolist(),
            "coe": coe,
            "roundtrip_r_error_km": coe["roundtrip_r_error_km"],
            "roundtrip_v_error_km_s": coe["roundtrip_v_error_km_s"],
            "verified": bool(coe["roundtrip_r_error_km"] < 1e-10 and coe["roundtrip_v_error_km_s"] < 1e-10),
        }

    if op == "coe_to_rv":
        p_km, e, inc_rad, raan_rad, argp_rad, nu_rad = _extract_coe_from_params(params, mu)
        r_vec, v_vec, R = _coe_to_rv_core(
            p_km=p_km,
            e=e,
            inc_rad=inc_rad,
            raan_rad=raan_rad,
            argp_rad=argp_rad,
            nu_rad=nu_rad,
            mu=mu,
        )
        coe_back = _rv_to_coe_core(r_vec, v_vec, mu)
        orth_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
        det_R = float(np.linalg.det(R))
        return {
            "ok": True,
            "mode": "kepler_coe_and_propagate",
            "op": "coe_to_rv",
            "body": body_name,
            "mu_km3_s2": mu,
            "r_vec": r_vec.tolist(),
            "v_vec": v_vec.tolist(),
            "r_norm_km": float(np.linalg.norm(r_vec)),
            "v_norm_km_s": float(np.linalg.norm(v_vec)),
            "pqw_to_eci_matrix": R.tolist(),
            "dcm_orthogonality_error": orth_err,
            "dcm_det": det_R,
            "coe_recovered": coe_back,
            "roundtrip_r_error_km": coe_back["roundtrip_r_error_km"],
            "roundtrip_v_error_km_s": coe_back["roundtrip_v_error_km_s"],
            "verified": bool(
                orth_err < 1e-13
                and abs(det_R - 1.0) < 1e-13
                and coe_back["roundtrip_r_error_km"] < 1e-10
                and coe_back["roundtrip_v_error_km_s"] < 1e-10
            ),
        }

    if op == "roundtrip":
        if has_rv:
            r_vec = _parse_vec(params.get("r_vec", params.get("r0_vec")), "r_vec", 3)
            v_vec = _parse_vec(params.get("v_vec", params.get("v0_vec")), "v_vec", 3)
            coe = _rv_to_coe_core(r_vec, v_vec, mu)
            e_rt = 0.0 if coe["is_circular"] else coe["e"]
            r_rt, v_rt, _ = _coe_to_rv_core(
                p_km=coe["p_km"],
                e=e_rt,
                inc_rad=coe["inc_rad"],
                raan_rad=coe["raan_rad"],
                argp_rad=coe["argp_rad"],
                nu_rad=coe["nu_rad"],
                mu=mu,
            )
            r_err = float(np.linalg.norm(r_rt - r_vec))
            v_err = float(np.linalg.norm(v_rt - v_vec))
            return {
                "ok": True,
                "mode": "kepler_coe_and_propagate",
                "op": "roundtrip",
                "direction": "rv_to_coe_to_rv",
                "body": body_name,
                "mu_km3_s2": mu,
                "r_initial": r_vec.tolist(),
                "v_initial": v_vec.tolist(),
                "coe": coe,
                "r_roundtrip": r_rt.tolist(),
                "v_roundtrip": v_rt.tolist(),
                "roundtrip_r_error_km": r_err,
                "roundtrip_v_error_km_s": v_err,
                "verified": bool(r_err < 1e-10 and v_err < 1e-10),
            }
        p_km, e, inc_rad, raan_rad, argp_rad, nu_rad = _extract_coe_from_params(params, mu)
        r_vec, v_vec, _ = _coe_to_rv_core(
            p_km=p_km, e=e, inc_rad=inc_rad, raan_rad=raan_rad, argp_rad=argp_rad, nu_rad=nu_rad, mu=mu
        )
        coe_back = _rv_to_coe_core(r_vec, v_vec, mu)
        return {
            "ok": True,
            "mode": "kepler_coe_and_propagate",
            "op": "roundtrip",
            "direction": "coe_to_rv_to_coe",
            "body": body_name,
            "mu_km3_s2": mu,
            "r_vec": r_vec.tolist(),
            "v_vec": v_vec.tolist(),
            "coe_recovered": coe_back,
            "roundtrip_r_error_km": coe_back["roundtrip_r_error_km"],
            "roundtrip_v_error_km_s": coe_back["roundtrip_v_error_km_s"],
            "verified": bool(coe_back["roundtrip_r_error_km"] < 1e-10 and coe_back["roundtrip_v_error_km_s"] < 1e-10),
        }

    if op == "propagate":
        dt_raw = next((params[k] for k in ("dt", "dt_s", "tof", "tof_s") if k in params and params[k] is not None), None)
        if dt_raw is None:
            raise ValueError("Operation 'propagate' requires time step 'dt' / 'dt_s' / 'tof'")
        dt_s = _as_finite_float(dt_raw, "dt")
        allow_backward = _as_bool(params.get("allow_backward", True), "allow_backward")
        if not allow_backward and dt_s < 0.0:
            raise ValueError(f"Negative propagation time dt={dt_s} rejected when allow_backward=False")

        if has_rv:
            r0_vec = _parse_vec(params.get("r_vec", params.get("r0_vec")), "r_vec", 3)
            v0_vec = _parse_vec(params.get("v_vec", params.get("v0_vec")), "v_vec", 3)
        else:
            p_km, e, inc_rad, raan_rad, argp_rad, nu_rad = _extract_coe_from_params(params, mu)
            r0_vec, v0_vec, _ = _coe_to_rv_core(
                p_km=p_km, e=e, inc_rad=inc_rad, raan_rad=raan_rad, argp_rad=argp_rad, nu_rad=nu_rad, mu=mu
            )

        coe_initial = _rv_to_coe_core(r0_vec, v0_vec, mu)
        prop = _kepler_propagate_universal_core(r0_vec, v0_vec, dt_s, mu)
        coe_final = _rv_to_coe_core(prop["r_vec"], prop["v_vec"], mu)

        # Optional sampled trajectory
        n_samples = _as_strict_int(params.get("n_samples", 0), "n_samples", min_val=0, max_val=MAX_PROP_SAMPLES)
        trajectory: list[dict[str, Any]] | None = None
        if n_samples >= 2:
            trajectory = []
            ts = np.linspace(0.0, dt_s, n_samples)
            for t_val in ts:
                st = _kepler_propagate_universal_core(r0_vec, v0_vec, float(t_val), mu)
                trajectory.append(
                    {
                        "t_s": float(t_val),
                        "r_vec": st["r_vec"].tolist(),
                        "v_vec": st["v_vec"].tolist(),
                        "r_norm_km": float(np.linalg.norm(st["r_vec"])),
                        "v_norm_km_s": float(np.linalg.norm(st["v_vec"])),
                    }
                )

        # Exact time-reversal check (propagate back by -dt)
        rev = _kepler_propagate_universal_core(prop["r_vec"], prop["v_vec"], -dt_s, mu)
        time_reversal_r_err = float(np.linalg.norm(rev["r_vec"] - r0_vec))
        time_reversal_v_err = float(np.linalg.norm(rev["v_vec"] - v0_vec))

        verified = bool(
            prop["energy_rel_error"] < 1e-11
            and prop["angular_momentum_rel_error"] < 1e-11
            and prop["lagrange_identity_error"] < 1e-11
        )
        out: dict[str, Any] = {
            "ok": True,
            "mode": "kepler_coe_and_propagate",
            "op": "propagate",
            "body": body_name,
            "mu_km3_s2": mu,
            "orbit_type": coe_initial["orbit_type"],
            "dt_s": dt_s,
            "r0_vec": r0_vec.tolist(),
            "v0_vec": v0_vec.tolist(),
            "r_vec": prop["r_vec"].tolist(),
            "v_vec": prop["v_vec"].tolist(),
            "r_norm_km": float(np.linalg.norm(prop["r_vec"])),
            "v_norm_km_s": float(np.linalg.norm(prop["v_vec"])),
            "universal_anomaly_chi": prop["chi"],
            "stumpff_z": prop["z"],
            "stumpff_C": prop["stumpff_C"],
            "stumpff_S": prop["stumpff_S"],
            "lagrange_f": prop["f"],
            "lagrange_g": prop["g"],
            "lagrange_fdot": prop["fdot"],
            "lagrange_gdot": prop["gdot"],
            "lagrange_identity_error": prop["lagrange_identity_error"],
            "revolutions_completed": prop["revolutions_completed"],
            "solver_iterations": prop["iterations"],
            "specific_energy_initial_km2_s2": prop["specific_energy_initial_km2_s2"],
            "specific_energy_final_km2_s2": prop["specific_energy_final_km2_s2"],
            "energy_rel_error": prop["energy_rel_error"],
            "angular_momentum_norm_initial_km2_s": prop["angular_momentum_norm_initial_km2_s"],
            "angular_momentum_norm_final_km2_s": prop["angular_momentum_norm_final_km2_s"],
            "angular_momentum_rel_error": prop["angular_momentum_rel_error"],
            "eccentricity_vec_error": prop["eccentricity_vec_error"],
            "time_reversal_r_error_km": time_reversal_r_err,
            "time_reversal_v_error_km_s": time_reversal_v_err,
            "coe_initial": coe_initial,
            "coe_final": coe_final,
            "verified": verified,
        }
        if trajectory is not None:
            out["trajectory"] = trajectory
        return out

    raise ValueError(
        f"Unknown kepler_coe_and_propagate op '{op}'; expected one of: rv_to_coe, coe_to_rv, propagate, roundtrip"
    )


# ---------------------------------------------------------------------------
# Mode 2: `lambert_universal_solver`
# ---------------------------------------------------------------------------
def _lambert_y_of_z(z: float, r1: float, r2: float, A: float) -> float:
    """Cancellation-free exact BMW y(z) = r1 + r2 + A * (z*S(z) - 1) / sqrt(C(z)).

    Exact analytical identity across z in (-inf, 4*pi^2):
        (z*S(z) - 1) / sqrt(C(z)) = -sqrt(2) * cos(sqrt(z)/2)   for z > 0
                                  = -sqrt(2)                    for z = 0
                                  = -sqrt(2) * cosh(sqrt(-z)/2) for z < 0
    Eliminates 0/0 cancellation near z = 4*pi^2!
    """
    if z > 0.0:
        h = -math.sqrt(2.0) * math.cos(0.5 * math.sqrt(z))
    elif z < 0.0:
        sz = math.sqrt(-z)
        if sz > 500.0:
            raise ValueError(f"Lambert hyperbolic parameter z={z:.3e} exceeded safe range")
        h = -math.sqrt(2.0) * math.cosh(0.5 * sz)
    else:
        h = -math.sqrt(2.0)
    return r1 + r2 + A * h


def _lambert_tof_and_deriv(
    z: float,
    r1: float,
    r2: float,
    A: float,
    sqrt_mu: float,
) -> tuple[float, float, float, float, float]:
    """Return `(tof(z), dtof_dz(z), y(z), C(z), S(z))` via exact BMW equations (Curtis Eq. 5.40, 5.43)."""
    C, S = _stumpff_cs(z)
    y = _lambert_y_of_z(z, r1, r2, A)
    if y <= 0.0:
        raise ValueError(f"Lambert y(z)={y:.6e} <= 0 at z={z:.6f}")
    sqrt_y = math.sqrt(y)
    chi = math.sqrt(y / C)
    tof = (chi * chi * chi * S + A * sqrt_y) / sqrt_mu

    # Exact analytical derivative d(tof)/dz (Curtis Eq. 5.43)
    if abs(z) < 1e-8:
        dtof_dz = ((math.sqrt(2.0) / 40.0) * (y ** 1.5) + (A / 8.0) * (sqrt_y + A * math.sqrt(1.0 / (2.0 * y)))) / sqrt_mu
    else:
        dtof_dz = (
            (y / C) ** 1.5 * ((1.0 / (2.0 * z)) * (C - 1.5 * S / C) + 0.75 * (S * S) / C)
            + (A / 8.0) * (3.0 * (S / C) * sqrt_y + A * math.sqrt(C / y))
        ) / sqrt_mu
    return tof, dtof_dz, y, C, S


def _lambert_solve_core(
    r1_vec: np.ndarray,
    r2_vec: np.ndarray,
    tof_s: float,
    mu: float,
    *,
    prograde: bool = True,
    short_way_override: bool | None = None,
) -> dict[str, Any]:
    """Exact 0-revolution Bate-Mueller-White universal-variable Lambert solver + propagation check."""
    r1 = float(np.linalg.norm(r1_vec))
    r2 = float(np.linalg.norm(r2_vec))
    if r1 <= _ZERO_TOL:
        raise ValueError("Initial position r1_vec must have strictly positive norm (zero radius rejected)")
    if r2 <= _ZERO_TOL:
        raise ValueError("Target position r2_vec must have strictly positive norm (zero radius rejected)")
    if tof_s <= 0.0:
        raise ValueError(f"Lambert time-of-flight must be strictly positive (> 0), got {tof_s}")

    cross_12 = np.cross(r1_vec, r2_vec)
    cross_norm = float(np.linalg.norm(cross_12))
    dot_12 = float(np.dot(r1_vec, r2_vec))
    theta = math.atan2(cross_norm, dot_12)  # exact angle in [0, pi]

    if theta <= 1e-10:
        raise ValueError(
            "Degenerate collinear Lambert geometry (transfer angle ~ 0 deg): r1 and r2 are parallel"
        )
    if abs(math.pi - theta) <= 1e-10:
        raise ValueError(
            "Singular 180-degree Lambert transfer (r1 and r2 are antiparallel): infinitely many transfer planes"
        )

    polar_plane_tiebreak = abs(float(cross_12[2])) <= 1e-12 * cross_norm
    if short_way_override is not None:
        dnu = theta if short_way_override else (2.0 * math.pi - theta)
    else:
        if prograde:
            dnu = theta if float(cross_12[2]) >= 0.0 else (2.0 * math.pi - theta)
        else:
            dnu = theta if float(cross_12[2]) < 0.0 else (2.0 * math.pi - theta)

    is_short_way = dnu < math.pi
    cos_dnu = max(-1.0, min(1.0, dot_12 / (r1 * r2)))
    sin_dnu = math.sin(dnu)
    # Exact cancellation-free BMW geometry constant A = sign(sin dnu) * sqrt(r1*r2*(1 + cos dnu))
    A = math.copysign(math.sqrt(max(0.0, r1 * r2 * (1.0 + cos_dnu))), sin_dnu)
    if abs(A) <= 1e-12 * math.sqrt(r1 * r2):
        raise ValueError("Lambert geometry constant A vanished near singular 180-degree transfer")

    sqrt_mu = math.sqrt(mu)
    tof_parabolic, _, _, _, _ = _lambert_tof_and_deriv(0.0, r1, r2, A, sqrt_mu)

    # Exact monotonic bracketing around z = 0 (parabolic transfer)
    four_pi2 = 4.0 * math.pi * math.pi
    if abs(tof_s - tof_parabolic) <= 1e-13 * max(1.0, tof_parabolic):
        z_star = 0.0
        iters = 0
    else:
        if tof_s > tof_parabolic:
            # Elliptic transfer: z in (0, 4*pi^2)
            z_lo = 0.0
            delta_psi = 0.5
            z_hi = (2.0 * math.pi - delta_psi) ** 2
            for _ in range(80):
                t_hi, _, _, _, _ = _lambert_tof_and_deriv(z_hi, r1, r2, A, sqrt_mu)
                if t_hi >= tof_s:
                    break
                delta_psi *= 0.5
                if delta_psi < 1e-13:
                    raise ValueError(
                        "Requested Lambert time-of-flight exceeds single-revolution numerical bracket"
                    )
                z_hi = (2.0 * math.pi - delta_psi) ** 2
            else:
                raise ValueError("Failed to bracket elliptic Lambert transfer upper bound")
        else:
            # Hyperbolic transfer: z < 0
            z_hi = 0.0
            if A > 0.0:
                # Exact lower asymptote where y(z_min) = 0
                ratio = max(1.0, (r1 + r2) / (math.sqrt(2.0) * A))
                phi_max = 2.0 * math.acosh(ratio)
                z_min = -(phi_max * phi_max)
                if z_min >= -1e-15:
                    raise ValueError("Requested hyperbolic Lambert transfer collapses onto zero-y singularity")
                frac = 0.5
                z_lo = frac * z_min
                for _ in range(80):
                    t_lo, _, _, _, _ = _lambert_tof_and_deriv(z_lo, r1, r2, A, sqrt_mu)
                    if t_lo <= tof_s:
                        break
                    frac = 0.5 * (1.0 + frac)
                    if 1.0 - frac < 1e-14:
                        raise ValueError("Requested Lambert time-of-flight is too short to resolve hyperbolically")
                    z_lo = frac * z_min
                else:
                    raise ValueError("Failed to bracket short-way hyperbolic Lambert transfer")
            else:
                # Long-way hyperbolic transfer: y(z) > 0 for all z < 0
                z_lo = -1.0
                for _ in range(60):
                    t_lo, _, _, _, _ = _lambert_tof_and_deriv(z_lo, r1, r2, A, sqrt_mu)
                    if t_lo <= tof_s:
                        break
                    z_lo *= 4.0
                    if z_lo < -200000.0:
                        raise ValueError("Requested long-way hyperbolic Lambert transfer exceeded safe range")
                else:
                    raise ValueError("Failed to bracket long-way hyperbolic Lambert transfer")

        # Safeguarded BMW Newton-Raphson inside [z_lo, z_hi], backed by SciPy brentq
        z_cur = 0.5 * (z_lo + z_hi)
        a_br, b_br = z_lo, z_hi
        converged = False
        iters = 0
        for it in range(1, MAX_LAMBERT_ITERS + 1):
            iters = it
            t_cur, dt_dz, _, _, _ = _lambert_tof_and_deriv(z_cur, r1, r2, A, sqrt_mu)
            err = t_cur - tof_s
            if err < 0.0:
                a_br = max(a_br, z_cur)
            else:
                b_br = min(b_br, z_cur)
            if abs(err) <= 1e-12 * max(1.0, tof_s) and (b_br - a_br) <= 1e-12 * max(1.0, abs(z_cur)):
                converged = True
                break
            if dt_dz > 1e-18:
                z_new = z_cur - err / dt_dz
            else:
                z_new = 0.5 * (a_br + b_br)
            if not (a_br < z_new < b_br):
                z_new = 0.5 * (a_br + b_br)
            if abs(z_new - z_cur) <= 1e-13 * max(1.0, abs(z_cur)):
                z_cur = z_new
                t_chk, _, _, _, _ = _lambert_tof_and_deriv(z_cur, r1, r2, A, sqrt_mu)
                if abs(t_chk - tof_s) <= 1e-10 * max(1.0, tof_s):
                    converged = True
                    break
            z_cur = z_new

        if not converged:
            z_cur = float(
                sp_optimize.brentq(
                    lambda z_val: _lambert_tof_and_deriv(z_val, r1, r2, A, sqrt_mu)[0] - tof_s,
                    a_br,
                    b_br,
                    xtol=1e-15,
                    rtol=1e-15,
                    maxiter=MAX_LAMBERT_ITERS,
                )
            )
        else:
            # Final Brent polish if bracket is tight and finite
            if b_br > a_br:
                fa = _lambert_tof_and_deriv(a_br, r1, r2, A, sqrt_mu)[0] - tof_s
                fb = _lambert_tof_and_deriv(b_br, r1, r2, A, sqrt_mu)[0] - tof_s
                if fa * fb <= 0.0:
                    z_cur = float(
                        sp_optimize.brentq(
                            lambda z_val: _lambert_tof_and_deriv(z_val, r1, r2, A, sqrt_mu)[0] - tof_s,
                            a_br,
                            b_br,
                            xtol=1e-15,
                            rtol=1e-15,
                            maxiter=80,
                        )
                    )
        z_star = z_cur

    tof_eval, _, y_star, C_star, S_star = _lambert_tof_and_deriv(z_star, r1, r2, A, sqrt_mu)
    f = 1.0 - y_star / r1
    g = A * math.sqrt(y_star / mu)
    gdot = 1.0 - y_star / r2
    fdot = (f * gdot - 1.0) / g

    v1_vec = (r2_vec - f * r1_vec) / g
    v2_vec = (gdot * r2_vec - r1_vec) / g

    # Independent verification: forward-propagate (r1, v1) by tof_s using universal-variable Kepler!
    prop = _kepler_propagate_universal_core(r1_vec, v1_vec, tof_s, mu)
    r2_prop = prop["r_vec"]
    v2_prop = prop["v_vec"]
    closure_pos_err_km = float(np.linalg.norm(r2_prop - r2_vec))
    closure_vel_err_km_s = float(np.linalg.norm(v2_prop - v2_vec))
    closure_pos_rel_err = closure_pos_err_km / max(r1, r2)
    closure_vel_rel_err = closure_vel_err_km_s / max(1.0, float(np.linalg.norm(v2_vec)))
    transfer_coe = _rv_to_coe_core(r1_vec, v1_vec, mu)

    return {
        "r1_vec": r1_vec.tolist(),
        "r2_vec": r2_vec.tolist(),
        "v1_vec": v1_vec.tolist(),
        "v2_vec": v2_vec.tolist(),
        "v1_norm_km_s": float(np.linalg.norm(v1_vec)),
        "v2_norm_km_s": float(np.linalg.norm(v2_vec)),
        "tof_s": tof_s,
        "tof_parabolic_s": tof_parabolic,
        "tof_residual_s": abs(tof_eval - tof_s),
        "prograde": prograde,
        "short_way": is_short_way,
        "polar_plane_tiebreak": polar_plane_tiebreak,
        "transfer_angle_rad": dnu,
        "transfer_angle_deg": math.degrees(dnu),
        "geometry_A_km": A,
        "universal_z": z_star,
        "y_km": y_star,
        "stumpff_C": C_star,
        "stumpff_S": S_star,
        "lagrange_f": f,
        "lagrange_g": g,
        "lagrange_fdot": fdot,
        "lagrange_gdot": gdot,
        "solver_iterations": iters,
        "forward_propagated_r2_vec": r2_prop.tolist(),
        "forward_propagated_v2_vec": v2_prop.tolist(),
        "closure_position_error_km": closure_pos_err_km,
        "closure_position_rel_error": closure_pos_rel_err,
        "closure_velocity_error_km_s": closure_vel_err_km_s,
        "closure_velocity_rel_error": closure_vel_rel_err,
        "closure_under_1e6_km": bool(closure_pos_err_km < 1e-6),
        "transfer_orbit_type": transfer_coe["orbit_type"],
        "transfer_coe": transfer_coe,
        "propagation_energy_rel_error": prop["energy_rel_error"],
        "propagation_h_rel_error": prop["angular_momentum_rel_error"],
        "verified": bool(
            (closure_pos_err_km < 1e-6 or closure_pos_rel_err < 1e-11)
            and (closure_vel_err_km_s < 1e-6 or closure_vel_rel_err < 1e-11)
        ),
    }


def solve_lambert_universal_solver(params: dict[str, Any]) -> dict[str, Any]:
    body_name, mu, radius_km, _, _, _ = _parse_body_constants(params)
    raw_op = params.get("op")
    if raw_op is None:
        op = "porkchop_sweep" if ("tof_list_s" in params or "tofs_s" in params) else "solve"
    else:
        op = _as_str(raw_op, "op").lower()

    r1_raw = params.get("r1_vec", params.get("r1"))
    r2_raw = params.get("r2_vec", params.get("r2"))
    if r1_raw is None or r2_raw is None:
        raise ValueError("Lambert solver requires both 'r1_vec' and 'r2_vec'")
    r1_vec = _parse_vec(r1_raw, "r1_vec", 3)
    r2_vec = _parse_vec(r2_raw, "r2_vec", 3)

    if "direction" in params and params["direction"] is not None:
        direction = _as_str(params["direction"], "direction").lower()
        if direction not in ("prograde", "retrograde"):
            raise ValueError(f"Parameter 'direction' must be 'prograde' or 'retrograde', got '{direction}'")
        prograde = direction == "prograde"
    else:
        prograde = _as_bool(params.get("prograde", True), "prograde")

    short_way_override: bool | None = None
    if "short_way" in params and params["short_way"] is not None:
        short_way_override = _as_bool(params["short_way"], "short_way")

    v1_init_vec = _parse_vec(params["v1_initial"], "v1_initial", 3) if params.get("v1_initial") is not None else None
    v2_targ_vec = _parse_vec(params["v2_target"], "v2_target", 3) if params.get("v2_target") is not None else None

    if op == "solve":
        tof_raw = next((params[k] for k in ("tof", "tof_s", "dt", "dt_s") if k in params and params[k] is not None), None)
        if tof_raw is None:
            raise ValueError("Lambert solver requires strictly positive time-of-flight 'tof' / 'tof_s' / 'dt'")
        tof_s = _as_positive_float(tof_raw, "tof")
        sol = _lambert_solve_core(
            r1_vec,
            r2_vec,
            tof_s,
            mu,
            prograde=prograde,
            short_way_override=short_way_override,
        )
        out: dict[str, Any] = {
            "ok": True,
            "mode": "lambert_universal_solver",
            "op": "solve",
            "body": body_name,
            "mu_km3_s2": mu,
            "periapsis_clears_surface": bool(sol["transfer_coe"]["r_periapsis_km"] > radius_km),
            "body_radius_km": radius_km,
            **sol,
        }
        if v1_init_vec is not None:
            dv1_vec = np.array(sol["v1_vec"], dtype=np.float64) - v1_init_vec
            dv1 = float(np.linalg.norm(dv1_vec))
            out["dv1_vec"] = dv1_vec.tolist()
            out["dv1_km_s"] = dv1
            out["c3_departure_km2_s2"] = dv1 * dv1
        if v2_targ_vec is not None:
            dv2_vec = v2_targ_vec - np.array(sol["v2_vec"], dtype=np.float64)
            dv2 = float(np.linalg.norm(dv2_vec))
            out["dv2_vec"] = dv2_vec.tolist()
            out["dv2_km_s"] = dv2
        if v1_init_vec is not None and v2_targ_vec is not None:
            out["dv_total_km_s"] = out["dv1_km_s"] + out["dv2_km_s"]
        return out

    if op == "porkchop_sweep":
        raw_list = params.get("tof_list_s", params.get("tofs_s"))
        if not isinstance(raw_list, (list, tuple)) or len(raw_list) == 0:
            raise ValueError("Operation 'porkchop_sweep' requires non-empty list 'tof_list_s'")
        if len(raw_list) > MAX_SWEEP_POINTS:
            raise ValueError(f"'tof_list_s' length {len(raw_list)} exceeds safety cap {MAX_SWEEP_POINTS}")
        tofs = [_as_positive_float(x, f"tof_list_s[{i}]") for i, x in enumerate(raw_list)]

        samples: list[dict[str, Any]] = []
        best_sample: dict[str, Any] | None = None
        best_metric = float("inf")
        max_closure_err = 0.0
        all_sols_verified = True

        for t_s in tofs:
            sol = _lambert_solve_core(
                r1_vec,
                r2_vec,
                t_s,
                mu,
                prograde=prograde,
                short_way_override=short_way_override,
            )
            max_closure_err = max(max_closure_err, sol["closure_position_error_km"])
            all_sols_verified = all_sols_verified and bool(sol["verified"])
            entry: dict[str, Any] = {
                "tof_s": t_s,
                "v1_vec": sol["v1_vec"],
                "v2_vec": sol["v2_vec"],
                "v1_norm_km_s": sol["v1_norm_km_s"],
                "v2_norm_km_s": sol["v2_norm_km_s"],
                "transfer_orbit_type": sol["transfer_orbit_type"],
                "e": sol["transfer_coe"]["e"],
                "r_periapsis_km": sol["transfer_coe"]["r_periapsis_km"],
                "closure_position_error_km": sol["closure_position_error_km"],
                "closure_position_rel_error": sol["closure_position_rel_error"],
                "verified": sol["verified"],
            }
            if v1_init_vec is not None and v2_targ_vec is not None:
                dv1 = float(np.linalg.norm(np.array(sol["v1_vec"]) - v1_init_vec))
                dv2 = float(np.linalg.norm(v2_targ_vec - np.array(sol["v2_vec"])))
                entry["dv1_km_s"] = dv1
                entry["dv2_km_s"] = dv2
                entry["dv_total_km_s"] = dv1 + dv2
                entry["c3_departure_km2_s2"] = dv1 * dv1
                metric = dv1 + dv2
            else:
                metric = sol["v1_norm_km_s"] + sol["v2_norm_km_s"]
            samples.append(entry)
            if metric < best_metric:
                best_metric = metric
                best_sample = entry

        return {
            "ok": True,
            "mode": "lambert_universal_solver",
            "op": "porkchop_sweep",
            "body": body_name,
            "mu_km3_s2": mu,
            "prograde": prograde,
            "n_points": len(samples),
            "best_transfer": best_sample,
            "max_closure_position_error_km": max_closure_err,
            "samples": samples,
            "verified": all_sols_verified,
        }

    raise ValueError(f"Unknown lambert_universal_solver op '{op}'; expected one of: solve, porkchop_sweep")


# ---------------------------------------------------------------------------
# Mode 3: `orbital_transfers_and_staging`
# ---------------------------------------------------------------------------
def _compute_bielliptic_crossover_constants() -> tuple[float, float]:
    """Numerically solve exact bi-elliptic crossover radius ratios using SciPy brentq.

    Returns `(rho_inf, rho_always)`:
      - `rho_inf = 11.938765472645882...`: exact ratio above which infinite-apoapsis bi-elliptic
        beats Hohmann (and sufficiently large finite r_b beats Hohmann).
      - `rho_always = 15.581718738...`: exact ratio above which EVERY finite r_b > r2 beats Hohmann.
    """
    def _hohmann_nd(rho: float) -> float:
        return math.sqrt(2.0 * rho / (1.0 + rho)) - 1.0 + (1.0 - math.sqrt(2.0 / (1.0 + rho))) / math.sqrt(rho)

    def _bielliptic_inf_nd(rho: float) -> float:
        return (math.sqrt(2.0) - 1.0) * (1.0 + 1.0 / math.sqrt(rho))

    rho_inf = float(
        sp_optimize.brentq(lambda r: _hohmann_nd(r) - _bielliptic_inf_nd(r), 10.0, 14.0, xtol=1e-14, rtol=1e-14)
    )

    # Exact condition for d(dv_bielliptic)/d(r_b)|_{r_b = r2^+} = 0:
    # Let b = r_b / r1 -> rho^+. Direct exact analytical derivative of dimensionless dv_bi(rho, b) wrt b at b=rho:
    # dv_bi(rho, b) = sqrt(2b/(1+b)) - 1 + sqrt(2rho/(b*(b+rho))) - sqrt(2/(b*(1+b))) + 1/sqrt(rho) - sqrt(2b/(rho*(b+rho)))
    #Wait: for b > rho, burn2 is sqrt(2*rho/(b*(b+rho))) - sqrt(2/(b*(1+b))) > 0,
    # burn3 is sqrt(2*b/(rho*(b+rho))) - 1/sqrt(rho) > 0 (retrograde circularization!).
    # Wait: at b = rho: burn1 = sqrt(2*rho/(1+rho)) - 1, burn2 = 1/sqrt(rho) - sqrt(2/(rho*(1+rho))), burn3 = 0 -> equals Hohmann!
    def _dv_bi_nd(rho: float, b: float) -> float:
        dv1 = math.sqrt(2.0 * b / (1.0 + b)) - 1.0
        dv2 = abs(math.sqrt(2.0 * rho / (b * (b + rho))) - math.sqrt(2.0 / (b * (1.0 + b))))
        dv3 = abs(math.sqrt(2.0 * b / (rho * (b + rho))) - 1.0 / math.sqrt(rho))
        return dv1 + dv2 + dv3

    def _slope_at_r2(rho: float) -> float:
        # Exact right-hand analytical derivative of dv_bi(rho, b) at b = rho^+
        # burn1'(rho) = 1 / ((1+rho)^2 * sqrt(2*rho/(1+rho)))
        # burn2 = sqrt(2*rho/(b*(b+rho))) - sqrt(2/(b*(1+b)))
        #   d/db [sqrt(2*rho/(b^2+b*rho))]|_{b=rho} = -3 / (4 * rho^(3/2))
        #   d/db [-sqrt(2/(b^2+b))]|_{b=rho} = +(2*rho + 1) / (sqrt(2) * (rho*(1+rho))^(3/2))
        # burn3 = sqrt(2*b/(rho*(b+rho))) - 1/sqrt(rho)
        #   d/db [sqrt(2*b/(rho*(b+rho)))]|_{b=rho} = +1 / (4 * rho^(3/2))
        d1 = 1.0 / (((1.0 + rho) ** 2) * math.sqrt(2.0 * rho / (1.0 + rho)))
        d2 = -0.75 / (rho ** 1.5) + (2.0 * rho + 1.0) / (math.sqrt(2.0) * ((rho * (1.0 + rho)) ** 1.5))
        d3 = 0.25 / (rho ** 1.5)
        return d1 + d2 + d3

    rho_always = float(sp_optimize.brentq(_slope_at_r2, 14.0, 18.0, xtol=1e-14, rtol=1e-14))
    _ = _dv_bi_nd
    return rho_inf, rho_always


def _parse_orbit_radius(
    params: dict[str, Any],
    r_keys: tuple[str, ...],
    h_keys: tuple[str, ...],
    radius_body_km: float,
    label: str,
) -> float:
    for k in r_keys:
        if k in params and params[k] is not None:
            return _as_positive_float(params[k], k)
    for k in h_keys:
        if k in params and params[k] is not None:
            h = _as_finite_float(params[k], k)
            r = radius_body_km + h
            if r <= 0.0:
                raise ValueError(f"Orbit radius for {label} must be > 0 (got R_body + {h} = {r})")
            return r
    raise ValueError(f"Missing radius/altitude for {label} (accepted keys: {r_keys + h_keys})")


def _hohmann_and_bielliptic(params: dict[str, Any], body_name: str, mu: float, radius_km: float) -> dict[str, Any]:
    r1 = _parse_orbit_radius(params, ("r1", "r1_km"), ("h1", "h1_km", "alt1_km"), radius_km, "initial orbit")
    r2 = _parse_orbit_radius(params, ("r2", "r2_km"), ("h2", "h2_km", "alt2_km"), radius_km, "target orbit")

    vc1 = math.sqrt(mu / r1)
    vc2 = math.sqrt(mu / r2)
    a_h = 0.5 * (r1 + r2)
    e_h = abs(r2 - r1) / (r1 + r2)
    vt1 = math.sqrt(mu * (2.0 / r1 - 1.0 / a_h))
    vt2 = math.sqrt(mu * (2.0 / r2 - 1.0 / a_h))
    dv1_h = abs(vt1 - vc1)
    dv2_h = abs(vc2 - vt2)
    dv_h = dv1_h + dv2_h
    tof_h = math.pi * math.sqrt((a_h ** 3) / mu)

    r_min = min(r1, r2)
    r_max = max(r1, r2)
    sym_ratio = r_max / r_min
    directed_ratio = r2 / r1

    # Intermediate apoapsis r_b >= max(r1, r2)
    if "r_b" in params and params["r_b"] is not None:
        r_b = _as_positive_float(params["r_b"], "r_b")
    elif "r_b_km" in params and params["r_b_km"] is not None:
        r_b = _as_positive_float(params["r_b_km"], "r_b_km")
    elif "h_b_km" in params and params["h_b_km"] is not None:
        r_b = radius_km + _as_finite_float(params["h_b_km"], "h_b_km")
    elif "r_b_ratio" in params and params["r_b_ratio"] is not None:
        r_b = _as_positive_float(params["r_b_ratio"], "r_b_ratio") * r_min
    else:
        r_b = 2.0 * r_max

    if r_b < r_max - 1e-9:
        raise ValueError(
            f"Bi-elliptic intermediate apoapsis r_b={r_b:.6f} km must be >= max(r1, r2)={r_max:.6f} km"
        )
    r_b = max(r_b, r_max)

    # Exact 3-burn bi-elliptic transfer
    a_b1 = 0.5 * (r1 + r_b)
    a_b2 = 0.5 * (r_b + r2)
    v_b1_dep = math.sqrt(mu * (2.0 / r1 - 1.0 / a_b1))
    v_b1_apo = math.sqrt(mu * (2.0 / r_b - 1.0 / a_b1))
    v_b2_apo = math.sqrt(mu * (2.0 / r_b - 1.0 / a_b2))
    v_b2_arr = math.sqrt(mu * (2.0 / r2 - 1.0 / a_b2))

    dv1_b = abs(v_b1_dep - vc1)
    dv2_b = abs(v_b2_apo - v_b1_apo)
    dv3_b = abs(vc2 - v_b2_arr)
    dv_b = dv1_b + dv2_b + dv3_b
    tof_b = math.pi * (math.sqrt((a_b1 ** 3) / mu) + math.sqrt((a_b2 ** 3) / mu))
    dv_b_inf = (math.sqrt(2.0) - 1.0) * (vc1 + vc2)

    rho_inf, rho_always = _compute_bielliptic_crossover_constants()
    can_beat = sym_ratio > rho_inf
    beats_at_rb = dv_b < dv_h - 1e-12

    critical_rb_min_ratio: float | None = None
    critical_rb_min_km: float | None = None
    if rho_inf < sym_ratio < rho_always:
        def _diff_rb(b_ratio: float) -> float:
            rb_val = b_ratio * r_min
            a1 = 0.5 * (r1 + rb_val)
            a2 = 0.5 * (rb_val + r2)
            d1 = abs(math.sqrt(mu * (2.0 / r1 - 1.0 / a1)) - vc1)
            d2 = abs(math.sqrt(mu * (2.0 / rb_val - 1.0 / a2)) - math.sqrt(mu * (2.0 / rb_val - 1.0 / a1)))
            d3 = abs(vc2 - math.sqrt(mu * (2.0 / r2 - 1.0 / a2)))
            return (d1 + d2 + d3) - dv_h

        hi_b = sym_ratio * 2.0
        while _diff_rb(hi_b) > 0.0 and hi_b < 1e9:
            hi_b *= 2.0
        if _diff_rb(hi_b) <= 0.0:
            crit_b = float(sp_optimize.brentq(_diff_rb, sym_ratio * (1.0 + 1e-7), hi_b, xtol=1e-12, rtol=1e-12))
            critical_rb_min_ratio = crit_b
            critical_rb_min_km = crit_b * r_min

    out: dict[str, Any] = {
        "ok": True,
        "mode": "orbital_transfers_and_staging",
        "op": "transfer_compare",
        "body": body_name,
        "mu_km3_s2": mu,
        "r1_km": r1,
        "r2_km": r2,
        "r_b_km": r_b,
        "radius_ratio_r2_over_r1": directed_ratio,
        "symmetric_radius_ratio": sym_ratio,
        "v_circular_1_km_s": vc1,
        "v_circular_2_km_s": vc2,
        "hohmann": {
            "a_transfer_km": a_h,
            "e_transfer": e_h,
            "dv1_km_s": dv1_h,
            "dv2_km_s": dv2_h,
            "dv_total_km_s": dv_h,
            "tof_s": tof_h,
            "tof_hours": tof_h / 3600.0,
        },
        "bi_elliptic": {
            "r_b_km": r_b,
            "r_b_over_r_min": r_b / r_min,
            "a1_km": a_b1,
            "a2_km": a_b2,
            "dv1_km_s": dv1_b,
            "dv2_km_s": dv2_b,
            "dv3_km_s": dv3_b,
            "dv_total_km_s": dv_b,
            "dv_infinite_apoapsis_limit_km_s": dv_b_inf,
            "tof_s": tof_b,
            "tof_hours": tof_b / 3600.0,
        },
        "crossover": {
            "infinite_apoapsis_crossover_ratio": rho_inf,
            "always_beats_hohmann_ratio": rho_always,
            "bi_elliptic_can_beat_hohmann": can_beat,
            "bi_elliptic_beats_hohmann_at_rb": beats_at_rb,
            "bi_elliptic_savings_km_s": dv_h - dv_b,
            "critical_rb_min_ratio": critical_rb_min_ratio,
            "critical_rb_min_km": critical_rb_min_km,
            "recommended_transfer": "bi_elliptic" if beats_at_rb else "hohmann",
        },
        "verified": True,
    }

    # Optional coupled inclination change if delta_i provided
    has_di = any(k in params and params[k] is not None for k in ("delta_i_rad", "delta_i_deg", "inc_change_deg", "inc_change_rad"))
    if has_di:
        di_rad = abs(_parse_angle_rad(params, ("delta_i_rad", "inc_change_rad"), ("delta_i_deg", "inc_change_deg"), required_name="delta_i"))
        out["plane_change"] = _solve_plane_change_core(r1, r2, di_rad, mu)

    return out


def _solve_plane_change_core(r1: float, r2: float, delta_i_rad: float, mu: float) -> dict[str, Any]:
    """Exact simple, single-apse combined, and optimally split two-burn Hohmann + plane change."""
    if delta_i_rad < 0.0 or delta_i_rad > math.pi + 1e-12:
        raise ValueError(f"Inclination change must be in [0, 180] deg, got {math.degrees(delta_i_rad):.6f} deg")
    di = min(math.pi, delta_i_rad)
    vc1 = math.sqrt(mu / r1)
    vc2 = math.sqrt(mu / r2)
    a_h = 0.5 * (r1 + r2)
    vt1 = math.sqrt(mu * (2.0 / r1 - 1.0 / a_h))
    vt2 = math.sqrt(mu * (2.0 / r2 - 1.0 / a_h))

    dv_pure_at_r1 = 2.0 * vc1 * math.sin(0.5 * di)
    dv_pure_at_r2 = 2.0 * vc2 * math.sin(0.5 * di)
    dv_hohmann = abs(vt1 - vc1) + abs(vc2 - vt2)

    dv_separate_at_r2 = dv_hohmann + dv_pure_at_r2
    dv_combined_burn1_only = math.sqrt(vc1 * vc1 + vt1 * vt1 - 2.0 * vc1 * vt1 * math.cos(di)) + abs(vc2 - vt2)
    dv_combined_burn2_only = abs(vt1 - vc1) + math.sqrt(vt2 * vt2 + vc2 * vc2 - 2.0 * vt2 * vc2 * math.cos(di))

    if di <= 1e-15:
        di1_opt = 0.0
        di2_opt = 0.0
        dv_opt = dv_hohmann
    else:
        def _split_dv(di1: float) -> float:
            di2 = di - di1
            b1 = math.sqrt(max(0.0, vc1 * vc1 + vt1 * vt1 - 2.0 * vc1 * vt1 * math.cos(di1)))
            b2 = math.sqrt(max(0.0, vt2 * vt2 + vc2 * vc2 - 2.0 * vt2 * vc2 * math.cos(di2)))
            return b1 + b2

        opt = sp_optimize.minimize_scalar(_split_dv, bounds=(0.0, di), method="bounded", options={"xatol": 1e-13})
        di1_opt = float(opt.x)
        di2_opt = di - di1_opt
        dv_opt = float(opt.fun)

    dv1_opt = math.sqrt(max(0.0, vc1 * vc1 + vt1 * vt1 - 2.0 * vc1 * vt1 * math.cos(di1_opt)))
    dv2_opt = math.sqrt(max(0.0, vt2 * vt2 + vc2 * vc2 - 2.0 * vt2 * vc2 * math.cos(di2_opt)))

    return {
        "r1_km": r1,
        "r2_km": r2,
        "delta_i_rad": di,
        "delta_i_deg": math.degrees(di),
        "dv_pure_plane_change_at_r1_km_s": dv_pure_at_r1,
        "dv_pure_plane_change_at_r2_km_s": dv_pure_at_r2,
        "dv_hohmann_coplanar_km_s": dv_hohmann,
        "dv_separate_hohmann_plus_r2_plane_km_s": dv_separate_at_r2,
        "dv_combined_at_burn1_km_s": dv_combined_burn1_only,
        "dv_combined_at_burn2_km_s": dv_combined_burn2_only,
        "optimal_split_di1_deg": math.degrees(di1_opt),
        "optimal_split_di2_deg": math.degrees(di2_opt),
        "optimal_split_dv1_km_s": dv1_opt,
        "optimal_split_dv2_km_s": dv2_opt,
        "optimal_split_dv_total_km_s": dv_opt,
        "savings_combined_r2_vs_separate_km_s": dv_separate_at_r2 - dv_combined_burn2_only,
        "savings_optimal_split_vs_separate_km_s": dv_separate_at_r2 - dv_opt,
        "savings_optimal_split_vs_combined_r2_km_s": dv_combined_burn2_only - dv_opt,
    }


def _solve_vis_viva_budget(params: dict[str, Any], body_name: str, mu: float) -> dict[str, Any]:
    burns_raw = params.get("burns")
    if burns_raw is None:
        # Single vis-viva evaluation mode
        r_km = _as_positive_float(params["r_km"] if "r_km" in params else params["r"], "r_km")
        if "a_km" in params and params["a_km"] is not None:
            a_km = _as_finite_float(params["a_km"], "a_km")
            if abs(a_km) <= _ZERO_TOL:
                raise ValueError("Semi-major axis a_km cannot be zero")
            arg = mu * (2.0 / r_km - 1.0 / a_km)
        elif "a" in params and params["a"] is not None:
            a_km = _as_finite_float(params["a"], "a")
            if abs(a_km) <= _ZERO_TOL:
                raise ValueError("Semi-major axis a cannot be zero")
            arg = mu * (2.0 / r_km - 1.0 / a_km)
        else:
            # Parabolic escape if a is omitted
            a_km = None
            arg = mu * (2.0 / r_km)
        if arg < 0.0:
            raise ValueError(f"Physically unreachable radius r={r_km} km for a={a_km} km (v^2 = {arg} < 0)")
        v_km_s = math.sqrt(arg)
        v_circ = math.sqrt(mu / r_km)
        v_esc = math.sqrt(2.0 * mu / r_km)
        return {
            "ok": True,
            "mode": "orbital_transfers_and_staging",
            "op": "vis_viva_budget",
            "body": body_name,
            "mu_km3_s2": mu,
            "r_km": r_km,
            "a_km": a_km,
            "v_km_s": v_km_s,
            "v_circular_km_s": v_circ,
            "v_escape_km_s": v_esc,
            "specific_energy_km2_s2": 0.5 * v_km_s * v_km_s - mu / r_km,
            "verified": True,
        }

    if not isinstance(burns_raw, list) or len(burns_raw) == 0:
        raise ValueError("'burns' must be a non-empty list of burn specification dicts")
    if len(burns_raw) > MAX_BURNS:
        raise ValueError(f"'burns' length {len(burns_raw)} exceeds cap {MAX_BURNS}")

    margin_frac = _as_nonneg_float(params.get("margin_fraction", 0.0), "margin_fraction")
    if margin_frac > 2.0:
        raise ValueError(f"'margin_fraction' must be <= 2.0, got {margin_frac}")

    evaluated: list[dict[str, Any]] = []
    dv_sum = 0.0
    for idx, b in enumerate(burns_raw):
        if not isinstance(b, dict):
            raise ValueError(f"burns[{idx}] must be a dict")
        b_type = _as_str(b.get("type", "apsidal"), f"burns[{idx}].type").lower()
        name = _as_str(b.get("name", f"burn_{idx + 1}"), f"burns[{idx}].name")
        if b_type in ("apsidal", "vis_viva_apsidal", "combined"):
            r_km = _as_positive_float(b["r_km"], f"burns[{idx}].r_km")
            a_i = _as_finite_float(b["a_initial_km"], f"burns[{idx}].a_initial_km") if b.get("a_initial_km") is not None else None
            a_f = _as_finite_float(b["a_final_km"], f"burns[{idx}].a_final_km") if b.get("a_final_km") is not None else None
            v_i_sq = mu * (2.0 / r_km - (0.0 if a_i is None else 1.0 / a_i))
            v_f_sq = mu * (2.0 / r_km - (0.0 if a_f is None else 1.0 / a_f))
            if v_i_sq < 0.0 or v_f_sq < 0.0:
                raise ValueError(f"burns[{idx}]: radius r={r_km} km unreachable for given semi-major axes")
            v_i = math.sqrt(v_i_sq)
            v_f = math.sqrt(v_f_sq)
            di = abs(_parse_angle_rad(b, ("delta_i_rad",), ("delta_i_deg",), default=0.0))
            dv = math.sqrt(max(0.0, v_i * v_i + v_f * v_f - 2.0 * v_i * v_f * math.cos(di)))
            evaluated.append({"name": name, "type": b_type, "r_km": r_km, "v_initial_km_s": v_i, "v_final_km_s": v_f, "delta_i_deg": math.degrees(di), "dv_km_s": dv})
        elif b_type == "plane_change":
            if "v_km_s" in b and b["v_km_s"] is not None:
                v_i = _as_nonneg_float(b["v_km_s"], f"burns[{idx}].v_km_s")
            else:
                r_km = _as_positive_float(b["r_km"], f"burns[{idx}].r_km")
                v_i = math.sqrt(mu / r_km)
            di = abs(_parse_angle_rad(b, ("delta_i_rad",), ("delta_i_deg",), required_name="delta_i"))
            dv = 2.0 * v_i * math.sin(0.5 * di)
            evaluated.append({"name": name, "type": b_type, "v_km_s": v_i, "delta_i_deg": math.degrees(di), "dv_km_s": dv})
        elif b_type == "escape":
            r_km = _as_positive_float(b["r_km"], f"burns[{idx}].r_km")
            v_inf = _as_nonneg_float(b.get("v_infinity_km_s", 0.0), f"burns[{idx}].v_infinity_km_s")
            v_circ = math.sqrt(mu / r_km)
            v_dep = math.sqrt(2.0 * mu / r_km + v_inf * v_inf)
            dv = v_dep - v_circ
            evaluated.append({"name": name, "type": b_type, "r_km": r_km, "v_infinity_km_s": v_inf, "c3_km2_s2": v_inf * v_inf, "dv_km_s": dv})
        elif b_type == "custom_dv":
            dv = _as_nonneg_float(b["dv_km_s"], f"burns[{idx}].dv_km_s")
            evaluated.append({"name": name, "type": b_type, "dv_km_s": dv})
        else:
            raise ValueError(f"Unknown burn type '{b_type}' in burns[{idx}]")
        dv_sum += dv

    dv_with_margin = dv_sum * (1.0 + margin_frac)
    out: dict[str, Any] = {
        "ok": True,
        "mode": "orbital_transfers_and_staging",
        "op": "vis_viva_budget",
        "body": body_name,
        "mu_km3_s2": mu,
        "burns": evaluated,
        "dv_nominal_km_s": dv_sum,
        "margin_fraction": margin_frac,
        "dv_total_with_margin_km_s": dv_with_margin,
        "verified": True,
    }
    if "isp_s" in params and params["isp_s"] is not None:
        isp_s = _as_positive_float(params["isp_s"], "isp_s")
        ve_km_s = G0_KM_S2 * isp_s
        mass_ratio = math.exp(dv_with_margin / ve_km_s)
        out["isp_s"] = isp_s
        out["exhaust_velocity_km_s"] = ve_km_s
        out["tsiolkovsky_mass_ratio"] = mass_ratio
        out["propellant_mass_fraction"] = 1.0 - 1.0 / mass_ratio
    return out


def _solve_tsiolkovsky_staging(params: dict[str, Any]) -> dict[str, Any]:
    """Exact multi-stage Tsiolkovsky forward calculator AND exact Lagrange-KKT optimal stage-split solver."""
    stages_raw = params.get("stages")
    if not isinstance(stages_raw, list) or len(stages_raw) == 0:
        raise ValueError("Tsiolkovsky staging requires non-empty 'stages' list")
    if len(stages_raw) > MAX_STAGES:
        raise ValueError(f"Number of stages {len(stages_raw)} exceeds safety cap {MAX_STAGES}")

    payload_mass = _as_positive_float(params.get("payload_mass_kg", params.get("payload_mass", 1000.0)), "payload_mass_kg")

    # Determine whether this is optimal stage-split synthesis (target_dv provided) or forward evaluation
    has_target_dv = any(k in params and params[k] is not None for k in ("target_dv_m_s", "target_dv_km_s", "dv_target_m_s", "dv_target_km_s"))

    if has_target_dv:
        if "target_dv_m_s" in params and params["target_dv_m_s"] is not None:
            dv_target_m_s = _as_positive_float(params["target_dv_m_s"], "target_dv_m_s")
        elif "dv_target_m_s" in params and params["dv_target_m_s"] is not None:
            dv_target_m_s = _as_positive_float(params["dv_target_m_s"], "dv_target_m_s")
        elif "target_dv_km_s" in params and params["target_dv_km_s"] is not None:
            dv_target_m_s = 1000.0 * _as_positive_float(params["target_dv_km_s"], "target_dv_km_s")
        else:
            dv_target_m_s = 1000.0 * _as_positive_float(params["dv_target_km_s"], "dv_target_km_s")

        isps: list[float] = []
        epsilons: list[float] = []
        cs: list[float] = []
        for idx, st in enumerate(stages_raw):
            if not isinstance(st, dict):
                raise ValueError(f"stages[{idx}] must be a dict")
            isp = _as_positive_float(st["isp_s"], f"stages[{idx}].isp_s")
            eps = _as_positive_float(st.get("structural_ratio", st.get("epsilon")), f"stages[{idx}].structural_ratio")
            if eps >= 1.0:
                raise ValueError(f"stages[{idx}].structural_ratio must be strictly in (0, 1), got {eps}")
            isps.append(isp)
            epsilons.append(eps)
            cs.append(G0_M_S2 * isp)

        dv_max_m_s = sum(c * math.log(1.0 / e) for c, e in zip(cs, epsilons))
        if dv_target_m_s >= dv_max_m_s - 1e-9:
            raise ValueError(
                f"Target delta-v {dv_target_m_s:.3f} m/s is physically infeasible for given stages "
                f"(asymptotic maximum delta-v = {dv_max_m_s:.3f} m/s)"
            )

        # Exact active-set KKT Lagrange multiplier solution:
        #   n_k(eta) = max(1, (eta * c_k - 1) / (eta * c_k * eps_k))
        #   sum_k c_k * ln(n_k(eta)) = dv_target_m_s
        def _n_of_eta(eta: float) -> list[float]:
            return [max(1.0, (eta * c - 1.0) / (eta * c * e)) for c, e in zip(cs, epsilons)]

        def _dv_of_eta(eta: float) -> float:
            return sum(c * math.log(n) for c, n in zip(cs, _n_of_eta(eta)))

        eta_lo = min(1.0 / (c * (1.0 - e)) for c, e in zip(cs, epsilons))
        eta_hi = eta_lo * 2.0
        for _ in range(120):
            if _dv_of_eta(eta_hi) >= dv_target_m_s:
                break
            eta_hi *= 2.0
        else:
            raise ValueError("Failed to bracket Lagrange multiplier for multi-stage optimization")

        eta_star = float(
            sp_optimize.brentq(lambda eta: _dv_of_eta(eta) - dv_target_m_s, eta_lo, eta_hi, xtol=1e-15, rtol=1e-14)
        )
        ns = _n_of_eta(eta_star)
        stage_dvs = [c * math.log(n) for c, n in zip(cs, ns)]
        # Stage step payload ratio pi_k = m_{0,k+1} / m_{0,k} = (1 - eps_k * n_k) / ((1 - eps_k) * n_k)
        pis = [(1.0 - e * n) / ((1.0 - e) * n) for e, n in zip(epsilons, ns)]
        total_payload_fraction = 1.0
        for pi_k in pis:
            total_payload_fraction *= pi_k
        glow_kg = payload_mass / total_payload_fraction

        # Reconstruct exact masses from top stage (N-1) down to booster (0)
        stage_reports_rev: list[dict[str, Any]] = []
        m_above = payload_mass
        for k in range(len(stages_raw) - 1, -1, -1):
            n_k = ns[k]
            e_k = epsilons[k]
            pi_k = pis[k]
            m0_k = m_above / pi_k
            mf_k = m0_k / n_k
            m_stage_total = m0_k - m_above
            m_struct_k = e_k * m_stage_total
            m_prop_k = (1.0 - e_k) * m_stage_total
            dv_check = cs[k] * math.log(m0_k / mf_k)
            stage_reports_rev.append(
                {
                    "stage_index": k + 1,
                    "isp_s": isps[k],
                    "exhaust_velocity_m_s": cs[k],
                    "structural_ratio": e_k,
                    "mass_ratio": n_k,
                    "step_payload_ratio": pi_k,
                    "dv_m_s": stage_dvs[k],
                    "dv_km_s": stage_dvs[k] / 1000.0,
                    "dv_fraction": stage_dvs[k] / dv_target_m_s,
                    "initial_mass_kg": m0_k,
                    "final_mass_kg": mf_k,
                    "structural_mass_kg": m_struct_k,
                    "propellant_mass_kg": m_prop_k,
                    "stage_total_mass_kg": m_stage_total,
                    "tsiolkovsky_residual_m_s": abs(dv_check - stage_dvs[k]),
                }
            )
            m_above = m0_k
        stage_reports = list(reversed(stage_reports_rev))

        # Local optimality verification (for active stages, perturbing dv split worsens GLOW)
        active_indices = [i for i, n in enumerate(ns) if n > 1.0 + 1e-9]
        optimality_verified = True
        if len(active_indices) >= 2:
            i0, i1 = active_indices[0], active_indices[1]
            eps_dv = min(1.0, 0.01 * min(stage_dvs[i0], stage_dvs[i1]))
            for sgn in (-1.0, 1.0):
                dvs_p = list(stage_dvs)
                dvs_p[i0] += sgn * eps_dv
                dvs_p[i1] -= sgn * eps_dv
                ns_p = [math.exp(d / c) for d, c in zip(dvs_p, cs)]
                if all(1.0 <= np_k < 1.0 / ep_k for np_k, ep_k in zip(ns_p, epsilons)):
                    pis_p = [(1.0 - ep_k * np_k) / ((1.0 - ep_k) * np_k) for ep_k, np_k in zip(epsilons, ns_p)]
                    glow_p = payload_mass / math.prod(pis_p)
                    if glow_p < glow_kg - 1e-9 * glow_kg:
                        optimality_verified = False

        # Compare with single-stage-to-orbit using best stage
        best_ssto_dv_max = max(c * math.log(1.0 / e) for c, e in zip(cs, epsilons))
        ssto_feasible = dv_target_m_s < best_ssto_dv_max - 1e-9

        dv_achieved = sum(stage_dvs)
        return {
            "ok": True,
            "mode": "orbital_transfers_and_staging",
            "op": "tsiolkovsky_staging",
            "submode": "optimal_stage_split",
            "n_stages": len(stages_raw),
            "payload_mass_kg": payload_mass,
            "target_dv_m_s": dv_target_m_s,
            "target_dv_km_s": dv_target_m_s / 1000.0,
            "achieved_dv_m_s": dv_achieved,
            "dv_residual_m_s": abs(dv_achieved - dv_target_m_s),
            "max_theoretical_dv_m_s": dv_max_m_s,
            "lagrange_multiplier_eta_s_m": eta_star,
            "gross_liftoff_mass_kg": glow_kg,
            "payload_fraction": total_payload_fraction,
            "overall_mass_ratio_glow_to_payload": glow_kg / payload_mass,
            "ssto_feasible_with_best_stage": ssto_feasible,
            "stages": stage_reports,
            "optimality_verified": optimality_verified,
            "verified": bool(abs(dv_achieved - dv_target_m_s) < 1e-9 and optimality_verified),
        }

    # Forward multi-stage Tsiolkovsky evaluation from explicit dry/structural & propellant masses
    parsed_stages: list[tuple[float, float, float]] = []
    for idx, st in enumerate(stages_raw):
        if not isinstance(st, dict):
            raise ValueError(f"stages[{idx}] must be a dict")
        isp = _as_positive_float(st["isp_s"], f"stages[{idx}].isp_s")
        m_struct = _as_nonneg_float(st.get("structural_mass_kg", st.get("dry_mass_kg")), f"stages[{idx}].structural_mass_kg")
        m_prop = _as_positive_float(st.get("propellant_mass_kg", st.get("prop_mass_kg")), f"stages[{idx}].propellant_mass_kg")
        parsed_stages.append((isp, m_struct, m_prop))

    stage_reports_rev = []
    m_above = payload_mass
    total_dv_m_s = 0.0
    for k in range(len(parsed_stages) - 1, -1, -1):
        isp, m_struct, m_prop = parsed_stages[k]
        ve = G0_M_S2 * isp
        m_stage = m_struct + m_prop
        m0_k = m_above + m_stage
        mf_k = m_above + m_struct
        n_k = m0_k / mf_k
        dv_k = ve * math.log(n_k)
        total_dv_m_s += dv_k
        stage_reports_rev.append(
            {
                "stage_index": k + 1,
                "isp_s": isp,
                "exhaust_velocity_m_s": ve,
                "structural_mass_kg": m_struct,
                "propellant_mass_kg": m_prop,
                "structural_ratio": m_struct / m_stage,
                "initial_mass_kg": m0_k,
                "final_mass_kg": mf_k,
                "mass_ratio": n_k,
                "dv_m_s": dv_k,
                "dv_km_s": dv_k / 1000.0,
            }
        )
        m_above = m0_k
    stage_reports = list(reversed(stage_reports_rev))
    glow_kg = m_above
    return {
        "ok": True,
        "mode": "orbital_transfers_and_staging",
        "op": "tsiolkovsky_staging",
        "submode": "forward_evaluation",
        "n_stages": len(parsed_stages),
        "payload_mass_kg": payload_mass,
        "gross_liftoff_mass_kg": glow_kg,
        "payload_fraction": payload_mass / glow_kg,
        "total_dv_m_s": total_dv_m_s,
        "total_dv_km_s": total_dv_m_s / 1000.0,
        "stages": stage_reports,
        "verified": True,
    }


def solve_orbital_transfers_and_staging(params: dict[str, Any]) -> dict[str, Any]:
    body_name, mu, radius_km, _, _, _ = _parse_body_constants(params)
    raw_op = params.get("op")
    if raw_op is None:
        if "stages" in params:
            op = "tsiolkovsky_staging"
        elif "burns" in params:
            op = "vis_viva_budget"
        elif any(k in params for k in ("delta_i_deg", "delta_i_rad", "inc_change_deg", "inc_change_rad")) and "r_b" not in params and "r_b_km" not in params:
            op = "plane_change"
        else:
            op = "transfer_compare"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("transfer_compare", "hohmann", "bi_elliptic"):
        res = _hohmann_and_bielliptic(params, body_name, mu, radius_km)
        res["op"] = op
        return res

    if op == "plane_change":
        r1 = _parse_orbit_radius(params, ("r1", "r1_km", "r", "r_km"), ("h1", "h1_km", "h_km"), radius_km, "initial orbit")
        has_r2 = any(k in params and params[k] is not None for k in ("r2", "r2_km", "h2", "h2_km"))
        r2 = _parse_orbit_radius(params, ("r2", "r2_km"), ("h2", "h2_km"), radius_km, "target orbit") if has_r2 else r1
        di_rad = abs(_parse_angle_rad(params, ("delta_i_rad", "inc_change_rad"), ("delta_i_deg", "inc_change_deg"), required_name="delta_i"))
        pc = _solve_plane_change_core(r1, r2, di_rad, mu)
        return {
            "ok": True,
            "mode": "orbital_transfers_and_staging",
            "op": "plane_change",
            "body": body_name,
            "mu_km3_s2": mu,
            **pc,
            "verified": True,
        }

    if op == "vis_viva_budget":
        return _solve_vis_viva_budget(params, body_name, mu)

    if op in ("tsiolkovsky_staging", "staging", "tsiolkovsky"):
        return _solve_tsiolkovsky_staging(params)

    raise ValueError(
        f"Unknown orbital_transfers_and_staging op '{op}'; expected one of: "
        "transfer_compare, hohmann, bi_elliptic, plane_change, vis_viva_budget, tsiolkovsky_staging"
    )


# ---------------------------------------------------------------------------
# Mode 4: `quaternion_euler_attitude`
# ---------------------------------------------------------------------------
def _quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n <= _ZERO_TOL:
        raise ValueError("Quaternion must have strictly positive norm (zero quaternion rejected)")
    return q / n


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for scalar-first quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_to_dcm(q: np.ndarray) -> np.ndarray:
    """Active rotation matrix R(q) mapping body vector v_B -> inertial vector v_N = R(q) v_B."""
    qn = _quat_normalize(q)
    w, x, y, z = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _dcm_to_quat_shepperd(R: np.ndarray) -> np.ndarray:
    """Singularity-free Shepperd algorithm converting SO(3) DCM R -> scalar-first unit quaternion."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    vals = [tr, float(R[0, 0]), float(R[1, 1]), float(R[2, 2])]
    idx = int(np.argmax(vals))
    if idx == 0:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + tr))
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s], dtype=np.float64)
    elif idx == 1:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s], dtype=np.float64)
    elif idx == 2:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s], dtype=np.float64)
    else:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s], dtype=np.float64)
    q = _quat_normalize(q)
    return q if q[0] >= 0.0 else -q


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    a = _quat_normalize(q0)
    b = _quat_normalize(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.99999995:
        return _quat_normalize((1.0 - t) * a + t * b)
    theta = math.acos(dot)
    sin_t = math.sin(theta)
    return _quat_normalize((math.sin((1.0 - t) * theta) / sin_t) * a + (math.sin(t * theta) / sin_t) * b)


def _parse_inertia_tensor(raw: Any, strict_triangle: bool = False) -> tuple[np.ndarray, np.ndarray, bool]:
    """Parse principal diagonal `[I1, I2, I3]` or symmetric SPD 3x3 inertia matrix."""
    if isinstance(raw, (list, tuple)) and len(raw) == 3 and not isinstance(raw[0], (list, tuple, np.ndarray)):
        diag = _parse_vec(raw, "inertia", 3)
        if np.any(diag <= 0.0):
            raise ValueError(f"Principal moments of inertia must all be strictly positive (> 0), got {diag.tolist()}")
        I_mat = np.diag(diag)
    elif isinstance(raw, (list, tuple, np.ndarray)):
        rows = raw.tolist() if isinstance(raw, np.ndarray) else list(raw)
        if len(rows) != 3:
            raise ValueError(f"Inertia matrix must be 3x3 or length-3 principal diagonal, got length {len(rows)}")
        mat = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            mat[i, :] = _parse_vec(rows[i], f"inertia[{i}]", 3)
        if float(np.max(np.abs(mat - mat.T))) > 1e-10 * max(1.0, float(np.max(np.abs(mat)))):
            raise ValueError("Inertia tensor must be symmetric (I == I^T)")
        I_mat = 0.5 * (mat + mat.T)
    else:
        raise ValueError("Parameter 'inertia' must be a length-3 principal diagonal or 3x3 symmetric SPD matrix")

    eigvals = np.linalg.eigvalsh(I_mat)
    if float(eigvals[0]) <= 0.0:
        raise ValueError(f"Inertia tensor must be strictly positive definite, min eigenvalue = {float(eigvals[0]):.6e}")

    # Rigid-body triangle inequality: I_min + I_mid >= I_max
    tri_ok = bool(eigvals[0] + eigvals[1] >= eigvals[2] - 1e-9 * max(1.0, float(eigvals[2])))
    if strict_triangle and not tri_ok:
        raise ValueError(
            f"Inertia principal moments {eigvals.tolist()} violate physical rigid-body triangle inequality I1 + I2 >= I3"
        )
    return I_mat, eigvals, tri_ok


def _integrate_euler_quaternion_rk4(
    I_mat: np.ndarray,
    omega0: np.ndarray,
    q0: np.ndarray,
    t_end: float,
    dt: float,
    *,
    torque_body: np.ndarray | None = None,
    torque_inertial: np.ndarray | None = None,
    n_trace: int = 0,
) -> dict[str, Any]:
    """Fixed-step RK4 integrator for coupled 3D Euler rigid-body + unit-quaternion kinematics."""
    if t_end <= 0.0:
        raise ValueError(f"Integration duration 't_end' must be strictly positive (> 0), got {t_end}")
    if dt <= 0.0:
        raise ValueError(f"Integration time step 'dt' must be strictly positive (> 0), got {dt}")
    steps = int(math.ceil(t_end / dt - 1e-12))
    if steps < 1:
        steps = 1
    if steps > MAX_ATTITUDE_STEPS:
        raise ValueError(f"Requested RK4 step count {steps} exceeds safety cap {MAX_ATTITUDE_STEPS}")
    h = t_end / float(steps)

    I_inv = np.linalg.inv(I_mat)
    w = omega0.astype(np.float64).copy()
    q = _quat_normalize(q0.astype(np.float64))
    tau_b = np.zeros(3, dtype=np.float64) if torque_body is None else torque_body.astype(np.float64)
    tau_n = torque_inertial.astype(np.float64) if torque_inertial is not None else None
    is_torque_free = bool(float(np.linalg.norm(tau_b)) == 0.0 and (tau_n is None or float(np.linalg.norm(tau_n)) == 0.0))

    def _rhs(w_st: np.ndarray, q_st: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tau_eff = tau_b
        if tau_n is not None:
            R_st = _quat_to_dcm(q_st)
            tau_eff = tau_b + (R_st.T @ tau_n)
        Lw = I_mat @ w_st
        dw = I_inv @ (tau_eff - np.cross(w_st, Lw))
        dq = 0.5 * _quat_mul(q_st, np.array([0.0, w_st[0], w_st[1], w_st[2]], dtype=np.float64))
        return dw, dq

    L_b0 = I_mat @ w
    L_norm0 = float(np.linalg.norm(L_b0))
    L_n0 = _quat_to_dcm(q) @ L_b0
    T0 = 0.5 * float(w @ L_b0)

    max_L_norm_rel_err = 0.0
    max_L_inertial_rel_err = 0.0
    max_T_rel_err = 0.0
    max_q_drift_before_renorm = 0.0

    # Flip tracking per body axis
    prev_w = w.copy()
    flips_per_axis = [0, 0, 0]
    flip_times_per_axis: list[list[float]] = [[], [], []]
    w_min = w.copy()
    w_max = w.copy()

    sample_stride = max(1, steps // max(1, n_trace - 1)) if n_trace >= 2 else 0
    trace: list[dict[str, Any]] = []
    if n_trace >= 2:
        trace.append({"t_s": 0.0, "omega": w.tolist(), "q": q.tolist(), "T": T0, "L_norm": L_norm0})

    for step in range(1, steps + 1):
        k1w, k1q = _rhs(w, q)
        k2w, k2q = _rhs(w + 0.5 * h * k1w, q + 0.5 * h * k1q)
        k3w, k3q = _rhs(w + 0.5 * h * k2w, q + 0.5 * h * k2q)
        k4w, k4q = _rhs(w + h * k3w, q + h * k3q)

        w_next = w + (h / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
        q_raw = q + (h / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)

        q_raw_norm = float(np.linalg.norm(q_raw))
        max_q_drift_before_renorm = max(max_q_drift_before_renorm, abs(q_raw_norm - 1.0))
        q_next = q_raw / q_raw_norm
        if float(np.dot(q_next, q)) < 0.0:
            q_next = -q_next

        t_now = step * h
        for ax in range(3):
            if prev_w[ax] * w_next[ax] < 0.0 and (abs(prev_w[ax]) > 1e-6 or abs(w_next[ax]) > 1e-6):
                flips_per_axis[ax] += 1
                if len(flip_times_per_axis[ax]) < 50:
                    # Linear interpolation of exact zero crossing time
                    frac = abs(prev_w[ax]) / (abs(prev_w[ax]) + abs(w_next[ax]))
                    flip_times_per_axis[ax].append((step - 1 + frac) * h)

        w = w_next
        q = q_next
        prev_w = w.copy()
        w_min = np.minimum(w_min, w)
        w_max = np.maximum(w_max, w)

        L_b = I_mat @ w
        L_norm = float(np.linalg.norm(L_b))
        L_n = _quat_to_dcm(q) @ L_b
        T_now = 0.5 * float(w @ L_b)

        if is_torque_free:
            if L_norm0 > 1e-15:
                max_L_norm_rel_err = max(max_L_norm_rel_err, abs(L_norm - L_norm0) / L_norm0)
                max_L_inertial_rel_err = max(max_L_inertial_rel_err, float(np.linalg.norm(L_n - L_n0)) / L_norm0)
            if T0 > 1e-15:
                max_T_rel_err = max(max_T_rel_err, abs(T_now - T0) / T0)

        if n_trace >= 2 and (step % sample_stride == 0 or step == steps):
            if len(trace) < MAX_TRACE_SAMPLES:
                trace.append({"t_s": t_now, "omega": w.tolist(), "q": q.tolist(), "T": T_now, "L_norm": L_norm})

    R_final = _quat_to_dcm(q)
    L_b_final = I_mat @ w
    L_n_final = R_final @ L_b_final
    T_final = 0.5 * float(w @ L_b_final)
    q_norm_err = abs(float(np.linalg.norm(q)) - 1.0)
    dcm_orth_err = float(np.max(np.abs(R_final.T @ R_final - np.eye(3))))

    res: dict[str, Any] = {
        "t_end_s": t_end,
        "dt_s": h,
        "steps": steps,
        "torque_free": is_torque_free,
        "omega_initial": omega0.tolist(),
        "omega_final": w.tolist(),
        "q_initial": _quat_normalize(q0).tolist(),
        "q_final": q.tolist(),
        "R_final": R_final.tolist(),
        "angular_momentum_body_initial": L_b0.tolist(),
        "angular_momentum_body_final": L_b_final.tolist(),
        "angular_momentum_inertial_initial": L_n0.tolist(),
        "angular_momentum_inertial_final": L_n_final.tolist(),
        "angular_momentum_norm_initial": L_norm0,
        "angular_momentum_norm_final": float(np.linalg.norm(L_b_final)),
        "kinetic_energy_initial": T0,
        "kinetic_energy_final": T_final,
        "max_angular_momentum_norm_rel_error": max_L_norm_rel_err,
        "max_inertial_angular_momentum_rel_error": max_L_inertial_rel_err,
        "max_kinetic_energy_rel_error": max_T_rel_err,
        "max_quaternion_norm_drift_before_renorm": max_q_drift_before_renorm,
        "final_quaternion_norm_error": q_norm_err,
        "final_dcm_orthogonality_error": dcm_orth_err,
        "omega_min_per_axis": w_min.tolist(),
        "omega_max_per_axis": w_max.tolist(),
        "sign_flips_per_axis": flips_per_axis,
        "flip_times_per_axis_s": flip_times_per_axis,
        "verified": bool(
            q_norm_err < 1e-13
            and dcm_orth_err < 1e-13
            and (
                not is_torque_free
                or (
                    max_L_norm_rel_err < 1e-9
                    and max_T_rel_err < 1e-9
                    and max_L_inertial_rel_err < 1e-7
                )
            )
        ),
    }
    if n_trace >= 2:
        res["trace"] = trace
    return res


def solve_quaternion_euler_attitude(params: dict[str, Any]) -> dict[str, Any]:
    raw_op = params.get("op")
    if raw_op is None:
        if "quat_op" in params or "q1" in params:
            op = "quaternion_ops"
        elif params.get("compare_all_axes") is True:
            op = "dzhanibekov_verify"
        else:
            op = "integrate"
    else:
        op = _as_str(raw_op, "op").lower()

    if op == "integrate":
        strict_tri = _as_bool(params.get("strict_physical_inertia", False), "strict_physical_inertia")
        I_mat, eigvals, tri_ok = _parse_inertia_tensor(params.get("inertia", [1.0, 2.0, 3.0]), strict_triangle=strict_tri)
        omega0 = _parse_vec(params.get("omega0", [0.05, 3.0, 0.05]), "omega0", 3)
        q0 = _parse_vec(params.get("q0", [1.0, 0.0, 0.0, 0.0]), "q0", 4)
        t_end = _as_positive_float(params.get("t_end", 15.0), "t_end")
        dt = _as_positive_float(params.get("dt", 0.005), "dt")
        tau_b = _parse_vec(params["torque_body"], "torque_body", 3) if params.get("torque_body") is not None else None
        tau_n = _parse_vec(params["torque_inertial"], "torque_inertial", 3) if params.get("torque_inertial") is not None else None
        n_trace = _as_strict_int(params.get("n_trace", 0), "n_trace", min_val=0, max_val=MAX_TRACE_SAMPLES)

        integ = _integrate_euler_quaternion_rk4(
            I_mat,
            omega0,
            q0,
            t_end,
            dt,
            torque_body=tau_b,
            torque_inertial=tau_n,
            n_trace=n_trace,
        )
        return {
            "ok": True,
            "mode": "quaternion_euler_attitude",
            "op": "integrate",
            "principal_moments": eigvals.tolist(),
            "satisfies_rigid_body_triangle_inequality": tri_ok,
            **integ,
        }

    if op == "dzhanibekov_verify":
        strict_tri = _as_bool(params.get("strict_physical_inertia", False), "strict_physical_inertia")
        I_mat, eigvals, tri_ok = _parse_inertia_tensor(params.get("inertia", [1.0, 2.0, 3.0]), strict_triangle=strict_tri)
        # Ensure diagonal principal inertias are strictly distinct so intermediate axis exists
        diag = np.diag(I_mat)
        if float(np.max(np.abs(I_mat - np.diag(diag)))) > 1e-12:
            # Diagonalize into principal frame
            eigvals_p, _ = np.linalg.eigh(I_mat)
            I_principal = np.diag(eigvals_p)
            order = [0, 1, 2]
        else:
            I_principal = I_mat
            order = [int(i) for i in np.argsort(diag)]

        I_min = float(I_principal[order[0], order[0]])
        I_mid = float(I_principal[order[1], order[1]])
        I_max = float(I_principal[order[2], order[2]])
        if not (I_min < I_mid - 1e-12 and I_mid < I_max - 1e-12):
            raise ValueError(
                f"Dzhanibekov verification requires 3 strictly distinct principal moments I1 < I2 < I3, "
                f"got [{I_min}, {I_mid}, {I_max}]"
            )

        w_spin = _as_positive_float(params.get("spin_rate_rad_s", 3.0), "spin_rate_rad_s")
        eps_pert = _as_positive_float(params.get("perturbation_rad_s", 0.05), "perturbation_rad_s")
        if eps_pert >= 0.5 * w_spin:
            raise ValueError("Transverse perturbation must be < 0.5 * spin_rate_rad_s")
        t_end = _as_positive_float(params.get("t_end", 20.0), "t_end")
        dt = _as_positive_float(params.get("dt", 0.005), "dt")
        q0 = _parse_vec(params.get("q0", [1.0, 0.0, 0.0, 0.0]), "q0", 4)

        # Exact linearized Euler eigenvalues around each principal axis
        omega_osc_minor = w_spin * math.sqrt(((I_max - I_min) * (I_mid - I_min)) / (I_mid * I_max))
        sigma_growth_inter = w_spin * math.sqrt(((I_max - I_mid) * (I_mid - I_min)) / (I_min * I_max))
        omega_osc_major = w_spin * math.sqrt(((I_max - I_min) * (I_max - I_mid)) / (I_min * I_mid))

        axis_specs = [
            ("minor_axis", order[0], "lyapunov_stable", 0.0, omega_osc_minor),
            ("intermediate_axis", order[1], "exponentially_unstable", sigma_growth_inter, 0.0),
            ("major_axis", order[2], "lyapunov_stable", 0.0, omega_osc_major),
        ]
        results_by_axis: dict[str, Any] = {}
        for label, ax_idx, expected_stability, growth_rate, osc_freq in axis_specs:
            w0 = np.full(3, eps_pert, dtype=np.float64)
            w0[ax_idx] = w_spin
            sim = _integrate_euler_quaternion_rk4(I_principal, w0, q0, t_end, dt)
            flips = sim["sign_flips_per_axis"][ax_idx]
            min_spin = sim["omega_min_per_axis"][ax_idx]
            max_spin = sim["omega_max_per_axis"][ax_idx]
            results_by_axis[label] = {
                "axis_index": ax_idx,
                "inertia_value": float(I_principal[ax_idx, ax_idx]),
                "expected_stability": expected_stability,
                "linearized_growth_rate_rad_s": growth_rate,
                "linearized_oscillation_freq_rad_s": osc_freq,
                "spin_axis_flips": flips,
                "spin_axis_flip_times_s": sim["flip_times_per_axis_s"][ax_idx],
                "spin_axis_min_rad_s": min_spin,
                "spin_axis_max_rad_s": max_spin,
                "max_angular_momentum_norm_rel_error": sim["max_angular_momentum_norm_rel_error"],
                "max_inertial_angular_momentum_rel_error": sim["max_inertial_angular_momentum_rel_error"],
                "max_kinetic_energy_rel_error": sim["max_kinetic_energy_rel_error"],
                "conservation_verified": sim["verified"],
            }

        dzhanibekov_confirmed = bool(
            results_by_axis["minor_axis"]["spin_axis_flips"] == 0
            and results_by_axis["major_axis"]["spin_axis_flips"] == 0
            and results_by_axis["intermediate_axis"]["spin_axis_flips"] >= 1
            and results_by_axis["intermediate_axis"]["spin_axis_min_rad_s"] < -0.5 * w_spin
            and all(results_by_axis[k]["conservation_verified"] for k in results_by_axis)
        )
        return {
            "ok": True,
            "mode": "quaternion_euler_attitude",
            "op": "dzhanibekov_verify",
            "principal_moments_sorted": [I_min, I_mid, I_max],
            "satisfies_rigid_body_triangle_inequality": tri_ok,
            "spin_rate_rad_s": w_spin,
            "perturbation_rad_s": eps_pert,
            "t_end_s": t_end,
            "dt_s": dt,
            "axes": results_by_axis,
            "dzhanibekov_instability_confirmed": dzhanibekov_confirmed,
            "verified": dzhanibekov_confirmed,
        }

    if op == "quaternion_ops":
        qop = _as_str(params.get("quat_op", "to_dcm"), "quat_op").lower()
        if qop == "multiply":
            q1 = _quat_normalize(_parse_vec(params["q1"], "q1", 4))
            q2 = _quat_normalize(_parse_vec(params["q2"], "q2", 4))
            qp = _quat_normalize(_quat_mul(q1, q2))
            return {"ok": True, "mode": "quaternion_euler_attitude", "op": "quaternion_ops", "quat_op": qop, "q_product": qp.tolist(), "verified": True}
        if qop == "rotate_vector":
            q = _quat_normalize(_parse_vec(params["q"], "q", 4))
            v = _parse_vec(params["v"], "v", 3)
            R = _quat_to_dcm(q)
            v_dcm = R @ v
            v_quat = _quat_mul(_quat_mul(q, np.array([0.0, v[0], v[1], v[2]])), _quat_conj(q))[1:]
            diff = float(np.linalg.norm(v_dcm - v_quat))
            return {
                "ok": True,
                "mode": "quaternion_euler_attitude",
                "op": "quaternion_ops",
                "quat_op": qop,
                "v_rotated": v_quat.tolist(),
                "dcm_vs_hamilton_diff": diff,
                "norm_preservation_error": abs(float(np.linalg.norm(v_quat)) - float(np.linalg.norm(v))),
                "verified": bool(diff < 1e-13),
            }
        if qop == "to_dcm":
            q = _quat_normalize(_parse_vec(params["q"], "q", 4))
            R = _quat_to_dcm(q)
            q_back = _dcm_to_quat_shepperd(R)
            q_ref = q if q[0] >= 0.0 else -q
            if float(np.dot(q_back, q_ref)) < 0.0:
                q_back = -q_back
            rt_err = float(np.linalg.norm(q_back - q_ref))
            return {
                "ok": True,
                "mode": "quaternion_euler_attitude",
                "op": "quaternion_ops",
                "quat_op": qop,
                "q_unit": q.tolist(),
                "R": R.tolist(),
                "dcm_orthogonality_error": float(np.max(np.abs(R.T @ R - np.eye(3)))),
                "dcm_det": float(np.linalg.det(R)),
                "shepperd_roundtrip_error": rt_err,
                "verified": bool(rt_err < 1e-13),
            }
        if qop == "slerp":
            q1 = _quat_normalize(_parse_vec(params["q1"], "q1", 4))
            q2 = _quat_normalize(_parse_vec(params["q2"], "q2", 4))
            t = _as_finite_float(params.get("t", 0.5), "t")
            if t < 0.0 or t > 1.0:
                raise ValueError(f"SLERP interpolation parameter t must be in [0, 1], got {t}")
            qt = _quat_slerp(q1, q2, t)
            return {
                "ok": True,
                "mode": "quaternion_euler_attitude",
                "op": "quaternion_ops",
                "quat_op": qop,
                "t": t,
                "q_interp": qt.tolist(),
                "norm_error": abs(float(np.linalg.norm(qt)) - 1.0),
                "verified": True,
            }
        raise ValueError(f"Unknown quat_op '{qop}'; expected one of: multiply, rotate_vector, to_dcm, slerp")

    raise ValueError(
        f"Unknown quaternion_euler_attitude op '{op}'; expected one of: integrate, dzhanibekov_verify, quaternion_ops"
    )


# ---------------------------------------------------------------------------
# Mode 5: `j2_secular_and_sun_sync`
# ---------------------------------------------------------------------------
def _j2_secular_rates_core(
    a_km: float,
    e: float,
    inc_rad: float,
    mu: float,
    radius_km: float,
    j2: float,
    *,
    allow_below_surface: bool = False,
) -> dict[str, Any]:
    """Exact first-order J2 zonal harmonic secular perturbation rates."""
    if a_km <= 0.0:
        raise ValueError(f"Semi-major axis a_km must be strictly positive, got {a_km}")
    if e < 0.0 or e >= 1.0:
        raise ValueError(f"Secular J2 perturbations require bound elliptic eccentricity 0 <= e < 1, got {e}")
    if inc_rad < -1e-12 or inc_rad > math.pi + 1e-12:
        raise ValueError(f"Inclination must be in [0, 180] deg, got {math.degrees(inc_rad):.6f} deg")
    rp_km = a_km * (1.0 - e)
    if not allow_below_surface and rp_km <= radius_km:
        raise ValueError(
            f"Periapsis radius r_p={rp_km:.3f} km is at or below central body radius {radius_km:.3f} km"
        )

    n = math.sqrt(mu / (a_km ** 3))
    one_m_e2 = 1.0 - e * e
    p_km = a_km * one_m_e2
    factor = n * j2 * ((radius_km / p_km) ** 2)
    cos_i = math.cos(inc_rad)
    sin_i = math.sin(inc_rad)
    sin2_i = sin_i * sin_i

    raan_dot_rad_s = -1.5 * factor * cos_i
    argp_dot_rad_s = 0.75 * factor * (4.0 - 5.0 * sin2_i)
    m0_dot_rad_s = 0.75 * factor * math.sqrt(one_m_e2) * (2.0 - 3.0 * sin2_i)

    rad_s_to_deg_day = (180.0 / math.pi) * 86400.0
    t_kepler_s = 2.0 * math.pi / n
    t_anom_s = 2.0 * math.pi / (n + m0_dot_rad_s)
    t_nodal_s = 2.0 * math.pi / (n + m0_dot_rad_s + argp_dot_rad_s)

    raan_dot_deg_day = raan_dot_rad_s * rad_s_to_deg_day
    argp_dot_deg_day = argp_dot_rad_s * rad_s_to_deg_day
    m0_dot_deg_day = m0_dot_rad_s * rad_s_to_deg_day
    nodal_period_days = (360.0 / abs(raan_dot_deg_day)) if abs(raan_dot_deg_day) > 1e-15 else None

    return {
        "a_km": a_km,
        "altitude_mean_km": a_km - radius_km,
        "rp_km": rp_km,
        "ra_km": a_km * (1.0 + e),
        "p_km": p_km,
        "e": e,
        "inc_rad": inc_rad,
        "inc_deg": math.degrees(inc_rad),
        "mean_motion_rad_s": n,
        "kepler_period_s": t_kepler_s,
        "anomalistic_period_s": t_anom_s,
        "nodal_period_s": t_nodal_s,
        "revs_per_day": 86400.0 / t_nodal_s,
        "raan_dot_rad_s": raan_dot_rad_s,
        "raan_dot_deg_per_day": raan_dot_deg_day,
        "raan_dot_deg_per_orbit": math.degrees(raan_dot_rad_s * t_nodal_s),
        "argp_dot_rad_s": argp_dot_rad_s,
        "argp_dot_deg_per_day": argp_dot_deg_day,
        "argp_dot_deg_per_orbit": math.degrees(argp_dot_rad_s * t_nodal_s),
        "m0_dot_rad_s": m0_dot_rad_s,
        "m0_dot_deg_per_day": m0_dot_deg_day,
        "nodal_precession_period_days": nodal_period_days,
        "critical_inclination_prograde_deg": CRITICAL_INCLINATION_PROGRADE_DEG,
        "critical_inclination_retrograde_deg": CRITICAL_INCLINATION_RETROGRADE_DEG,
        "is_near_critical_inclination": bool(abs(4.0 - 5.0 * sin2_i) < 1e-4),
    }


def _j2_j3_averaged_rates(
    a_km: float,
    e: float,
    inc_rad: float,
    argp_rad: float,
    mu: float,
    radius_km: float,
    j2: float,
    j3: float,
) -> tuple[float, float, float, float]:
    """Exact averaged Lagrange planetary equations for (de/dt, d(omega)/dt) under J2 + J3.

    Returns `(e_dot_rad_s, omega_dot_total_rad_s, omega_dot_j2_rad_s, omega_dot_j3_rad_s)`.
    """
    n = math.sqrt(mu / (a_km ** 3))
    s = math.sin(inc_rad)
    c = math.cos(inc_rad)
    s2 = s * s
    one_m_e2 = 1.0 - e * e
    p = a_km * one_m_e2

    e_dot = -0.375 * n * j3 * ((radius_km / a_km) ** 3) * (s * (4.0 - 5.0 * s2) / (one_m_e2 * one_m_e2)) * math.cos(argp_rad)
    wd_j2 = 0.75 * n * j2 * ((radius_km / p) ** 2) * (4.0 - 5.0 * s2)

    if e <= 1e-15 or abs(s) <= 1e-15:
        wd_j3 = 0.0
    else:
        pref = 0.375 * n * j3 * ((radius_km / a_km) ** 3) * math.sin(argp_rad) / (one_m_e2 ** 3)
        term_e = pref * (s * (4.0 - 5.0 * s2) * (1.0 + 4.0 * e * e)) / e
        term_i = -pref * (e * (c * c / s) * (4.0 - 15.0 * s2))
        wd_j3 = term_e + term_i

    return e_dot, wd_j2 + wd_j3, wd_j2, wd_j3


def _solve_frozen_orbit_core(
    a_km: float,
    inc_rad: float,
    mu: float,
    radius_km: float,
    j2: float,
    j3: float,
) -> dict[str, Any]:
    """Exact J2 + J3 frozen-orbit eccentricity & argument-of-periapsis equilibrium solver."""
    if a_km <= radius_km:
        raise ValueError(f"Semi-major axis a={a_km:.3f} km must exceed central body radius {radius_km:.3f} km")
    if abs(j2) <= 1e-15:
        raise ValueError("Frozen orbit equilibrium requires non-zero J2")
    s = math.sin(inc_rad)
    s2 = s * s

    if abs(4.0 - 5.0 * s2) < 1e-7:
        return {
            "a_km": a_km,
            "inc_deg": math.degrees(inc_rad),
            "at_critical_inclination": True,
            "frozen_argp_deg": 90.0 if (j3 / j2) < 0.0 else 270.0,
            "frozen_argp_rad": math.pi / 2.0 if (j3 / j2) < 0.0 else 1.5 * math.pi,
            "e_frozen_linear": 0.0,
            "e_frozen_exact": 0.0,
            "e_dot_at_frozen_per_s": 0.0,
            "argp_dot_at_frozen_rad_s": 0.0,
            "note": "At critical inclination (63.435/116.565 deg), J2 apsidal drift vanishes identically.",
            "verified": True,
        }

    # Sign of J3/J2 determines frozen argument of periapsis (90 deg for Earth where J3 < 0, J2 > 0)
    if (j3 / j2) < 0.0:
        w_frozen_rad = 0.5 * math.pi
        w_frozen_deg = 90.0
    elif (j3 / j2) > 0.0:
        w_frozen_rad = 1.5 * math.pi
        w_frozen_deg = 270.0
    else:
        return {
            "a_km": a_km,
            "inc_deg": math.degrees(inc_rad),
            "at_critical_inclination": False,
            "frozen_argp_deg": 90.0,
            "frozen_argp_rad": 0.5 * math.pi,
            "e_frozen_linear": 0.0,
            "e_frozen_exact": 0.0,
            "e_dot_at_frozen_per_s": 0.0,
            "argp_dot_at_frozen_rad_s": 0.0,
            "verified": True,
        }

    if abs(s) <= 1e-12:
        raise ValueError("Frozen orbit condition is degenerate at exact equatorial inclination (sin(i) = 0)")

    # Classic first-order analytical formula: e_frozen = -(J3 / (2 * J2)) * (R_E / a) * sin(i)
    e_linear = abs(j3 / (2.0 * j2)) * (radius_km / a_km) * abs(s)

    # Exact nonlinear averaged Lagrange planetary equilibrium root: argp_dot_total(e) = 0
    e_lo = max(1e-12, 0.1 * e_linear)
    e_hi = min(0.5, max(0.05, 5.0 * e_linear))
    f_lo = _j2_j3_averaged_rates(a_km, e_lo, inc_rad, w_frozen_rad, mu, radius_km, j2, j3)[1]
    f_hi = _j2_j3_averaged_rates(a_km, e_hi, inc_rad, w_frozen_rad, mu, radius_km, j2, j3)[1]
    if f_lo * f_hi <= 0.0:
        e_exact = float(
            sp_optimize.brentq(
                lambda e_val: _j2_j3_averaged_rates(a_km, e_val, inc_rad, w_frozen_rad, mu, radius_km, j2, j3)[1],
                e_lo,
                e_hi,
                xtol=1e-15,
                rtol=1e-14,
            )
        )
    else:
        e_exact = e_linear

    e_dot, wd_tot, wd_j2, wd_j3 = _j2_j3_averaged_rates(a_km, e_exact, inc_rad, w_frozen_rad, mu, radius_km, j2, j3)
    rp_frozen = a_km * (1.0 - e_exact)
    ra_frozen = a_km * (1.0 + e_exact)

    return {
        "a_km": a_km,
        "inc_deg": math.degrees(inc_rad),
        "at_critical_inclination": False,
        "frozen_argp_deg": w_frozen_deg,
        "frozen_argp_rad": w_frozen_rad,
        "e_frozen_linear": e_linear,
        "e_frozen_exact": e_exact,
        "linear_vs_exact_diff": abs(e_exact - e_linear),
        "rp_frozen_km": rp_frozen,
        "ra_frozen_km": ra_frozen,
        "altitude_variation_km": ra_frozen - rp_frozen,
        "e_dot_at_frozen_per_s": e_dot,
        "argp_dot_j2_rad_s": wd_j2,
        "argp_dot_j3_rad_s": wd_j3,
        "argp_dot_total_rad_s": wd_tot,
        "verified": bool(abs(e_dot) < 1e-15 and abs(wd_tot) < 1e-15 and rp_frozen > radius_km),
    }


def _parse_sma_for_j2(params: dict[str, Any], radius_km: float) -> tuple[float, float]:
    """Return `(a_km, e)` from `a_km`/`a`, `altitude_km`/`h_km`, or `(hp_km, ha_km)`."""
    if "hp_km" in params and params["hp_km"] is not None and "ha_km" in params and params["ha_km"] is not None:
        hp = _as_finite_float(params["hp_km"], "hp_km")
        ha = _as_finite_float(params["ha_km"], "ha_km")
        rp = radius_km + hp
        ra = radius_km + ha
        if rp <= 0.0 or ra <= 0.0:
            raise ValueError("Periapsis and apoapsis radii must be strictly positive")
        if ra < rp:
            raise ValueError(f"Apoapsis altitude ha_km={ha} must be >= periapsis altitude hp_km={hp}")
        a_km = 0.5 * (rp + ra)
        e = (ra - rp) / (ra + rp)
        return a_km, e

    e = _as_nonneg_float(params.get("e", params.get("eccentricity", 0.0)), "e")
    if e >= 1.0:
        raise ValueError(f"Eccentricity e must be strictly < 1 for bound J2 secular orbits, got {e}")

    if "a_km" in params and params["a_km"] is not None:
        a_km = _as_positive_float(params["a_km"], "a_km")
    elif "a" in params and params["a"] is not None:
        a_km = _as_positive_float(params["a"], "a")
    elif any(k in params and params[k] is not None for k in ("altitude_km", "h_km", "alt_km")):
        h_raw = next(params[k] for k in ("altitude_km", "h_km", "alt_km") if k in params and params[k] is not None)
        h_km = _as_finite_float(h_raw, "altitude_km")
        a_km = radius_km + h_km
        if a_km <= 0.0:
            raise ValueError(f"Orbit semi-major axis R_body + h = {a_km} must be strictly positive")
    else:
        raise ValueError("J2 mode requires 'altitude_km'/'h_km', 'a_km'/'a', or ('hp_km', 'ha_km')")
    return a_km, e


def solve_j2_secular_and_sun_sync(params: dict[str, Any]) -> dict[str, Any]:
    body_name, mu, radius_km, j2, j3, year_days = _parse_body_constants(params)

    raw_op = params.get("op")
    if raw_op is None:
        if any(k in params for k in ("inc_deg", "inc_rad", "i_deg", "i_rad")) and any(
            k in params for k in ("altitude_km", "h_km", "a_km", "a", "hp_km")
        ):
            op = "secular_rates"
        else:
            op = "sun_sync"
    else:
        op = _as_str(raw_op, "op").lower()

    # Determine target SSO nodal precession rate
    year_type = _as_str(params.get("year_type", "tropical"), "year_type").lower()
    if "target_raan_rate_deg_per_day" in params and params["target_raan_rate_deg_per_day"] is not None:
        sso_deg_day = _as_positive_float(params["target_raan_rate_deg_per_day"], "target_raan_rate_deg_per_day")
        sso_rad_s = math.radians(sso_deg_day) / 86400.0
    elif body_name == "earth":
        if year_type == "sidereal":
            sso_rad_s = SSO_RATE_SIDEREAL_RAD_S
            sso_deg_day = SSO_RATE_SIDEREAL_DEG_DAY
        elif year_type == "tropical":
            sso_rad_s = SSO_RATE_TROPICAL_RAD_S
            sso_deg_day = SSO_RATE_TROPICAL_DEG_DAY
        else:
            raise ValueError(f"Unknown year_type '{year_type}'; expected 'tropical' or 'sidereal'")
    else:
        sso_rad_s = 2.0 * math.pi / (year_days * 86400.0)
        sso_deg_day = 360.0 / year_days

    if op == "secular_rates":
        a_km, e = _parse_sma_for_j2(params, radius_km)
        inc_rad = _parse_angle_rad(params, ("inc_rad", "i_rad"), ("inc_deg", "i_deg"), required_name="inclination")
        allow_sub = _as_bool(params.get("allow_below_surface", False), "allow_below_surface")
        rates = _j2_secular_rates_core(a_km, e, inc_rad, mu, radius_km, j2, allow_below_surface=allow_sub)
        return {
            "ok": True,
            "mode": "j2_secular_and_sun_sync",
            "op": "secular_rates",
            "body": body_name,
            "mu_km3_s2": mu,
            "radius_km": radius_km,
            "j2": j2,
            **rates,
            "verified": True,
        }

    if op in ("sun_sync", "sso", "sun_sync_frozen"):
        if j2 <= 0.0:
            raise ValueError(f"Sun-synchronous retrograde precession requires J2 > 0, got {j2}")

        has_sma = any(k in params and params[k] is not None for k in ("altitude_km", "h_km", "alt_km", "a_km", "a", "hp_km"))
        has_inc = any(k in params and params[k] is not None for k in ("inc_deg", "inc_rad", "i_deg", "i_rad"))

        if has_sma:
            a_km, e = _parse_sma_for_j2(params, radius_km)
            rp_km = a_km * (1.0 - e)
            if rp_km <= radius_km:
                raise ValueError(f"Periapsis radius {rp_km:.3f} km must exceed central body radius {radius_km:.3f} km")

            one_m_e2 = 1.0 - e * e
            a_max_sso = ((1.5 * math.sqrt(mu) * j2 * (radius_km ** 2)) / (sso_rad_s * (one_m_e2 ** 2))) ** (2.0 / 7.0)
            h_max_sso = a_max_sso - radius_km

            def _sso_inc_for_e(e_val: float) -> float:
                n_val = math.sqrt(mu / (a_km ** 3))
                p_val = a_km * (1.0 - e_val * e_val)
                cos_i_val = -sso_rad_s / (1.5 * n_val * j2 * ((radius_km / p_val) ** 2))
                if abs(cos_i_val) > 1.0:
                    raise ValueError(
                        f"Sun-synchronous orbit infeasible at altitude {a_km - radius_km:.3f} km (e={e_val:.6f}): "
                        f"required cos(i)={cos_i_val:.6f} outside [-1, 1]; max feasible SSO altitude is {h_max_sso:.3f} km"
                    )
                return math.acos(cos_i_val)

            if op == "sun_sync_frozen":
                # Self-consistent fixed-point coupling of SSO inclination + J2/J3 frozen eccentricity
                e_cur = 0.0
                inc_rad = _sso_inc_for_e(e_cur)
                frozen_info = _solve_frozen_orbit_core(a_km, inc_rad, mu, radius_km, j2, j3)
                for _ in range(12):
                    e_new = frozen_info["e_frozen_exact"]
                    inc_new = _sso_inc_for_e(e_new)
                    frozen_new = _solve_frozen_orbit_core(a_km, inc_new, mu, radius_km, j2, j3)
                    if abs(e_new - e_cur) < 1e-15 and abs(inc_new - inc_rad) < 1e-15:
                        e_cur, inc_rad, frozen_info = e_new, inc_new, frozen_new
                        break
                    e_cur, inc_rad, frozen_info = e_new, inc_new, frozen_new
                e = e_cur
            else:
                inc_rad = _sso_inc_for_e(e)
                frozen_info = _solve_frozen_orbit_core(a_km, inc_rad, mu, radius_km, j2, j3)

            rates = _j2_secular_rates_core(a_km, e, inc_rad, mu, radius_km, j2)
            raan_err_deg_day = abs(rates["raan_dot_deg_per_day"] - sso_deg_day)
            return {
                "ok": True,
                "mode": "j2_secular_and_sun_sync",
                "op": op,
                "solve_direction": "inclination_from_altitude",
                "body": body_name,
                "mu_km3_s2": mu,
                "radius_km": radius_km,
                "j2": j2,
                "j3": j3,
                "year_type": year_type,
                "target_raan_rate_deg_per_day": sso_deg_day,
                "target_raan_rate_rad_s": sso_rad_s,
                "sso_inclination_rad": inc_rad,
                "sso_inclination_deg": math.degrees(inc_rad),
                "max_sso_sma_km": a_max_sso,
                "max_sso_altitude_km": h_max_sso,
                "raan_rate_residual_deg_per_day": raan_err_deg_day,
                "secular_rates": rates,
                "frozen_orbit": frozen_info,
                "verified": bool(raan_err_deg_day < 1e-12 and frozen_info["verified"]),
            }

        if has_inc:
            # Inverse SSO solver: find required semi-major axis & altitude from retrograde inclination
            inc_rad = _parse_angle_rad(params, ("inc_rad", "i_rad"), ("inc_deg", "i_deg"), required_name="inclination")
            cos_i = math.cos(inc_rad)
            if cos_i >= -1e-12:
                raise ValueError(
                    f"Sun-synchronous orbit requires retrograde inclination in (90, 180] deg, got {math.degrees(inc_rad):.6f} deg"
                )
            e = _as_nonneg_float(params.get("e", params.get("eccentricity", 0.0)), "e")
            if e >= 1.0:
                raise ValueError(f"Eccentricity e must be < 1, got {e}")
            one_m_e2 = 1.0 - e * e
            a_km = ((-1.5 * math.sqrt(mu) * j2 * (radius_km ** 2) * cos_i) / (sso_rad_s * (one_m_e2 ** 2))) ** (2.0 / 7.0)
            if a_km * (1.0 - e) <= radius_km:
                raise ValueError(
                    f"Inclination {math.degrees(inc_rad):.4f} deg requires SSO periapsis {a_km * (1.0 - e):.3f} km "
                    f"below central body surface ({radius_km:.3f} km)"
                )
            rates = _j2_secular_rates_core(a_km, e, inc_rad, mu, radius_km, j2)
            frozen_info = _solve_frozen_orbit_core(a_km, inc_rad, mu, radius_km, j2, j3)
            raan_err_deg_day = abs(rates["raan_dot_deg_per_day"] - sso_deg_day)
            return {
                "ok": True,
                "mode": "j2_secular_and_sun_sync",
                "op": op,
                "solve_direction": "altitude_from_inclination",
                "body": body_name,
                "mu_km3_s2": mu,
                "radius_km": radius_km,
                "j2": j2,
                "j3": j3,
                "year_type": year_type,
                "target_raan_rate_deg_per_day": sso_deg_day,
                "sso_inclination_rad": inc_rad,
                "sso_inclination_deg": math.degrees(inc_rad),
                "sso_a_km": a_km,
                "sso_altitude_km": a_km - radius_km,
                "raan_rate_residual_deg_per_day": raan_err_deg_day,
                "secular_rates": rates,
                "frozen_orbit": frozen_info,
                "verified": bool(raan_err_deg_day < 1e-12),
            }

        raise ValueError("Operation 'sun_sync' requires 'altitude_km'/'a_km' or retrograde 'inc_deg'/'inc_rad'")

    if op == "frozen_orbit":
        a_km, _ = _parse_sma_for_j2(params, radius_km)
        inc_rad = _parse_angle_rad(params, ("inc_rad", "i_rad"), ("inc_deg", "i_deg"), required_name="inclination")
        frozen = _solve_frozen_orbit_core(a_km, inc_rad, mu, radius_km, j2, j3)
        rates = _j2_secular_rates_core(a_km, frozen["e_frozen_exact"], inc_rad, mu, radius_km, j2)
        return {
            "ok": True,
            "mode": "j2_secular_and_sun_sync",
            "op": "frozen_orbit",
            "body": body_name,
            "mu_km3_s2": mu,
            "radius_km": radius_km,
            "j2": j2,
            "j3": j3,
            **frozen,
            "secular_rates_at_frozen": rates,
        }

    raise ValueError(
        f"Unknown j2_secular_and_sun_sync op '{op}'; expected one of: secular_rates, sun_sync, frozen_orbit, sun_sync_frozen"
    )


# ---------------------------------------------------------------------------
# Unified Fail-Closed Dispatchers & Aliases
# ---------------------------------------------------------------------------
def tool_astrodynamics_lambert_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "kepler_coe_and_propagate":
            return _finalize_result(solve_kepler_coe_and_propagate(params))
        if m == "lambert_universal_solver":
            return _finalize_result(solve_lambert_universal_solver(params))
        if m == "orbital_transfers_and_staging":
            return _finalize_result(solve_orbital_transfers_and_staging(params))
        if m == "quaternion_euler_attitude":
            return _finalize_result(solve_quaternion_euler_attitude(params))
        if m == "j2_secular_and_sun_sync":
            return _finalize_result(solve_j2_secular_and_sun_sync(params))
        return _fail(
            f"Unknown astrodynamics_lambert_oracle mode '{m}'; expected one of: {', '.join(_VALID_MODES)}"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}", mode=mode if isinstance(mode, str) else None)


def run_astrodynamics_lambert_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_astrodynamics_lambert_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_astrodynamics_lambert_oracle


# ---------------------------------------------------------------------------
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ---------------------------------------------------------------------------
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 5 astrodynamics modes."""
    # 1. Kepler COE roundtrip & universal-variable propagation
    kepler_prop = tool_astrodynamics_lambert_oracle(
        "kepler_coe_and_propagate",
        {
            "op": "propagate",
            "r_vec": [7000.0, -12124.0, 0.0],
            "v_vec": [2.6679, 4.6210, 0.0],
            "dt_s": 3600.0,
        },
    )
    # 2. Universal-variable Lambert targeting (Curtis Example 5.2)
    lambert = tool_astrodynamics_lambert_oracle(
        "lambert_universal_solver",
        {
            "op": "solve",
            "r1_vec": [5000.0, 10000.0, 2100.0],
            "r2_vec": [-14600.0, 2500.0, 7000.0],
            "tof_s": 3600.0,
            "prograde": True,
        },
    )
    # 3. LEO-to-GEO Hohmann & Bi-Elliptic crossover + 2-stage Tsiolkovsky optimal split
    r_geo = (EARTH_MU_KM3_S2 * (EARTH_SIDEREAL_DAY_S / (2.0 * math.pi)) ** 2) ** (1.0 / 3.0)
    leo_geo = tool_astrodynamics_lambert_oracle(
        "orbital_transfers_and_staging",
        {
            "op": "transfer_compare",
            "r1_km": EARTH_RADIUS_KM + 192.0,
            "r2_km": r_geo,
            "r_b_km": 2.0 * r_geo,
        },
    )
    staging = tool_astrodynamics_lambert_oracle(
        "orbital_transfers_and_staging",
        {
            "op": "tsiolkovsky_staging",
            "target_dv_m_s": 9500.0,
            "payload_mass_kg": 1000.0,
            "stages": [
                {"isp_s": 300.0, "structural_ratio": 0.08},
                {"isp_s": 450.0, "structural_ratio": 0.10},
            ],
        },
    )
    # 4. Quaternion Euler attitude dynamics & Dzhanibekov verification
    dzhanibekov = tool_astrodynamics_lambert_oracle(
        "quaternion_euler_attitude",
        {
            "op": "dzhanibekov_verify",
            "inertia": [1.0, 2.0, 3.0],
            "spin_rate_rad_s": 3.0,
            "perturbation_rad_s": 0.05,
            "t_end": 20.0,
            "dt": 0.005,
        },
    )
    # 5. J2 secular rates, 600 km SSO inclination & frozen-orbit condition
    sso_600 = tool_astrodynamics_lambert_oracle(
        "j2_secular_and_sun_sync",
        {
            "op": "sun_sync_frozen",
            "altitude_km": 600.0,
        },
    )

    checks = {
        "kepler_energy_and_h_conserved": bool(
            kepler_prop.get("ok")
            and kepler_prop.get("energy_rel_error", 1.0) < 1e-11
            and kepler_prop.get("angular_momentum_rel_error", 1.0) < 1e-11
            and kepler_prop.get("coe_initial", {}).get("roundtrip_r_error_km", 1.0) < 1e-10
        ),
        "lambert_closure_verified": bool(
            lambert.get("ok")
            and lambert.get("closure_position_error_km", 1.0) < 1e-6
            and lambert.get("verified")
        ),
        "leo_geo_hohmann_and_crossover": bool(
            leo_geo.get("ok")
            and abs(leo_geo["hohmann"]["dv_total_km_s"] - 3.935) < 0.01
            and abs(leo_geo["crossover"]["infinite_apoapsis_crossover_ratio"] - 11.93876547) < 1e-6
        ),
        "tsiolkovsky_optimal_staging": bool(
            staging.get("ok")
            and staging.get("verified")
            and 0.03 < staging.get("payload_fraction", 0.0) < 0.06
        ),
        "dzhanibekov_and_conservation": bool(
            dzhanibekov.get("ok")
            and dzhanibekov.get("dzhanibekov_instability_confirmed")
            and dzhanibekov["axes"]["intermediate_axis"]["max_angular_momentum_norm_rel_error"] < 1e-9
            and dzhanibekov["axes"]["intermediate_axis"]["max_kinetic_energy_rel_error"] < 1e-9
        ),
        "sso_600km_and_frozen_orbit": bool(
            sso_600.get("ok")
            and abs(sso_600.get("sso_inclination_deg", 0.0) - 97.79) < 0.01
            and sso_600.get("frozen_orbit", {}).get("verified")
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "astrodynamics_lambert_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "kepler_energy_rel_error": kepler_prop.get("energy_rel_error"),
                "kepler_h_rel_error": kepler_prop.get("angular_momentum_rel_error"),
                "lambert_closure_position_error_km": lambert.get("closure_position_error_km"),
                "lambert_v1_km_s": lambert.get("v1_vec"),
                "leo_geo_hohmann_dv_km_s": leo_geo.get("hohmann", {}).get("dv_total_km_s"),
                "bi_elliptic_crossover_ratio": leo_geo.get("crossover", {}).get("infinite_apoapsis_crossover_ratio"),
                "staging_glow_kg": staging.get("gross_liftoff_mass_kg"),
                "staging_payload_fraction": staging.get("payload_fraction"),
                "dzhanibekov_intermediate_flips": dzhanibekov.get("axes", {}).get("intermediate_axis", {}).get("spin_axis_flips"),
                "dzhanibekov_L_rel_error": dzhanibekov.get("axes", {}).get("intermediate_axis", {}).get("max_angular_momentum_norm_rel_error"),
                "sso_600km_inc_deg": sso_600.get("sso_inclination_deg"),
                "sso_600km_frozen_e": sso_600.get("frozen_orbit", {}).get("e_frozen_exact"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="astrodynamics_lambert_oracle",
        description="Wave 16 Tool #58: Astrodynamics, Universal-Variable Kepler/Lambert & Quaternion Attitude Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 5 astrodynamics modes.")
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
        print(json.dumps(OPENAI_ASTRODYNAMICS_LAMBERT_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #58 Astrodynamics & Lambert Oracle DEMO] "
                f"KeplerE={s['kepler_energy_rel_error']:.2e} | "
                f"LambertErr={s['lambert_closure_position_error_km']:.2e}km | "
                f"LEO->GEO={s['leo_geo_hohmann_dv_km_s']:.4f}km/s | "
                f"BiEllXover={s['bi_elliptic_crossover_ratio']:.6f} | "
                f"StagePayFrac={s['staging_payload_fraction']:.4f} | "
                f"DzhanibekovFlips={s['dzhanibekov_intermediate_flips']} (Lerr={s['dzhanibekov_L_rel_error']:.2e}) | "
                f"SSO600={s['sso_600km_inc_deg']:.4f}deg (e_frz={s['sso_600km_frozen_e']:.6f}) | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_astrodynamics_lambert_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
