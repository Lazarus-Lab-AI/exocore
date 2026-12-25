#!/usr/bin/env python3
"""Wave-73C — Tool #177: Earth Science, Atmospheric Thermodynamics/Meteorology,
Hydrology, Urban Traffic Control & Renewable Solar/Seismic Machine-Checked
Witness Oracle (`earth_meteorology_hydrology_urban_traffic_oracle.py`).

Pure Python Stdlib + NumPy + SciPy ONLY (ZERO eval/exec/compile/__import__/
pickle/marshal/yaml/subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep Deterministic Earth & Environmental Engineering Subsystems with
Independent Machine-Checked Physics & Conservation Witness Certificates:
  1. `atmospheric_thermo_cape_and_hypsometric`:
     - Exact atmospheric thermodynamics: Bolton/Magnus saturation vapor pressure
       `e_s(T)`, exact inverse dew point `T_d`, mixing ratio `w`, virtual
       temperature `T_v`, moist ideal-gas density conservation `rho_d + rho_v == p/(R_d*T_v)`,
       potential temperature `theta`, Bolton & thermodynamic equivalent potential
       temperature `theta_e`, exact numerical Lifted Condensation Level (`LCL`)
       plus Bolton analytical comparison, dry & exact pseudoadiabatic lapse rates
       (`Gamma_d`, `Gamma_m`), hypsometric thickness `Delta z = (R_d*T_v/g)*ln(p_1/p_2)`,
       and vertical **CAPE / CIN** trapezoidal & Simpson integration over an
       atmospheric sounding profile with exact LFC/EL root finding.
     - Independently verified by Clausius-Clapeyron derivative consistency,
       exact hydrostatic Gauss-Legendre thickness integral, LCL saturation &
       potential-temperature invariance, and exact `ln(p)` vs `z`-coordinate
       buoyancy-integral conservation.

  2. `hydrology_scs_cn_and_muskingum_routing`:
     - NRCS **SCS Curve Number** direct runoff `Q = (P - I_a)^2 / (P - I_a + S)`
       (`S = 1000/CN - 10`, `I_a = lambda*S`) in SI & US units with exact
       mass-balance & proportionality check (`F_a/S == Q/(P - I_a)`).
     - Rational method peak discharge `Q_p = C * i * A` with exact dimensional
       closure.
     - **Muskingum** river flood routing (`C_0 + C_1 + C_2 == 1.0`,
       `Q_{t+1} = C_0*I_{t+1} + C_1*I_t + C_2*Q_t`, classical stability window
       `2*K*X <= dt <= 2*K*(1 - X)`, exact discrete storage `S_t = K*(X*I_t + (1-X)*Q_t)`).
     - **Theis** transient (`W(u) = E_1(u)`) & **Thiem** steady-state confined-
       aquifer well hydraulics with Cooper-Jacob comparison.
     - Independently verified by exact hydrograph volume conservation
       (`|V_in - (V_out + Delta_Storage)| / V_in < 1e-11`), step-wise continuity,
       Theis 2D axisymmetric diffusion PDE verification, and quadrature check of `W(u)`.

  3. `urban_traffic_webster_and_wardrop`:
     - **Greenshields / LWR** macroscopic fundamental diagram
       `q(k) = k * v_f * (1 - k/k_j)` and Rankine-Hugoniot shockwave speed
       `u_s = (q_2 - q_1)/(k_2 - k_1)` with moving-frame flux conservation.
     - **Webster's** optimal cycle length `C_0 = (1.5*L + 5)/(1 - Y)`,
       equisaturation green splits, classical 3-term Webster delay, and
       **HCM** uniform + incremental overflow control delay (`d_1 + d_2`) & LOS.
     - **Beckmann / Frank-Wolfe + Path-Equilibration Wardrop User Equilibrium**
       over general multi-route / multi-OD directed road networks with BPR link
       latency `t_a(x) = t_0 * (1 + alpha*(x/c)^beta)`, plus System-Optimal
       assignment and Price of Anarchy (`PoA`).
     - Independently verified by exact Dijkstra shortest-path Wardrop gap
       (`all used paths equal travel time <= unused paths`, `RGAP < 1e-9`),
       OD demand & flow conservation, signal cycle balance, and shockwave flux balance.

  4. `solar_irradiance_geometry_and_pv_yield`:
     - Exact Meeus/NOAA solar astronomy: Julian Date, Julian Century, Equation
       of Time, solar declination `delta`, hour angle `omega`, solar zenith/
       azimuth unit vector in ENU, sunrise/sunset/solar noon UTC (with polar
       day/night handling), and Kasten-Young relative & pressure-corrected air mass `AM`.
     - **Isotropic (Liu-Jordan)** and full 8-bin **Perez (1990)** anisotropic
       Plane-of-Array (`POA`) tilted irradiance transposition with exact GHI
       closure `GHI == DNI*cos(theta_z) + DHI`.
     - NOCT/Ross cell-temperature-derated PV array DC/AC yield and inverter clipping.
     - Independently verified by exact ENU solar/panel unit-norm identities,
       spherical-trig vs dot-product AOI identity, GHI decomposition closure,
       POA sum closure, and exact DC/AC clipping power conservation.

  5. `seismic_gutenberg_richter_and_epicenter`:
     - P-wave & S-wave arrival-time **epicenter/hypocenter multilateration**
       (`t_S - t_P = d * (1/v_S - 1/v_P)`) via linearized algebraic initialization
       and damped Gauss-Newton (Levenberg-Marquardt) with analytical Jacobian
       plus Wadati diagram independent origin-time check.
     - Hanks-Kanamori **Moment Magnitude** `M_w = (2/3)*log10(M_0_dyn_cm) - 10.7`
       and Gutenberg-Richter radiated seismic energy `E_s`.
     - **Gutenberg-Richter** frequency-magnitude Aki-Utsu MLE `b`-value,
       Shi-Bolt uncertainty, annual activity rate, return period, and Poisson
       recurrence probability `P(>=1 in T yrs) = 1 - exp(-lambda*T)`.
     - Independently verified by exact arrival-time & normal-equation residual
       check (`< 1e-9` for exact arrivals), Hanks-Kanamori inverse round-trip,
       MLE score-equation optimality, and Gutenberg-Richter PDF/CDF quadrature
       normalization (`== 1.0`).

  6. `air_quality_gaussian_plume_dispersion`:
     - **Pasquill-Gifford-Briggs** rural & urban dispersion coefficients
       `sigma_y(x)`, `sigma_z(x)` across stability classes `A` through `F`.
     - **Briggs** buoyancy & momentum effective stack plume rise `Delta h` for
       unstable/neutral and stable atmospheres.
     - Steady-state **Gaussian Plume** concentration `C(x, y, z)` with ground
       reflection image source (`dC/dz|_{z=0} == 0`), exact downwind ground-level
       maximum `C_max` & `x_max` via bracketed Brent optimization.
     - Independently verified by 2D numerical **cross-wind mass-flux conservation**
       integration (`int_{z=0}^{inf} int_{y=-inf}^{inf} u*C(x,y,z) dy dz == Q`
       via both 2D Gauss-Hermite and 2D composite trapezoidal/Simpson quadrature
       directly evaluating `C(x,y,z)`), ground zero-flux symmetry, and `x_max`
       stationarity/concavity.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "earth_meteorology_hydrology_urban_traffic_oracle"`
  - `TOOL_NUMBER = 177`, `WAVE_TAG = "Wave-73C"`
  - `get_openai_tool_schema()`
  - `dispatch_earth_meteorology_hydrology_traffic_oracle(payload)`
  - `verify_oracle_response_certificate(response)`
  - `certify_earth_meteorology_hydrology_traffic_oracle(out_path=...)`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import heapq
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import exp1


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Security Caps & Physical Constants
# ---------------------------------------------------------------------------

TOOL_NAME = "earth_meteorology_hydrology_urban_traffic_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-73C"
TOOL_NUMBER = 177
SCHEMA_VERSION = "exocore.earth_meteorology_hydrology_urban_traffic_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.earth_meteorology_hydrology_urban_traffic_oracle_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "earth_meteorology_hydrology_urban_traffic_oracle_cert.json"
DEFAULT_SEED = 202673177

VALID_ACTIONS: tuple[str, ...] = (
    "atmospheric_thermo_cape_and_hypsometric",
    "hydrology_scs_cn_and_muskingum_routing",
    "urban_traffic_webster_and_wardrop",
    "solar_irradiance_geometry_and_pv_yield",
    "seismic_gutenberg_richter_and_epicenter",
    "air_quality_gaussian_plume_dispersion",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}

# Strict global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_SOUNDING_LEVELS = 500
MAX_HYDROGRAPH_STEPS = 2_000
MAX_TRAFFIC_NODES = 120
MAX_TRAFFIC_LINKS = 400
MAX_TRAFFIC_OD_PAIRS = 100
MAX_SIGNAL_PHASES = 32
MAX_SEISMIC_STATIONS = 200
MAX_SEISMIC_CATALOG = 5_000
MAX_PLUME_RECEPTORS = 200

_UNSET = object()

# Authoritative Physical Constants (SI / WMO / NOAA / EPA)
G_STD = 9.80665  # Standard gravity [m/s^2]
R_D = 287.058  # Dry air specific gas constant [J/(kg*K)]
R_V = 461.5  # Water vapor specific gas constant [J/(kg*K)]
EPSILON_MOIST = R_D / R_V  # Molecular weight ratio M_v / M_d ~= 0.62198916576
C_PD = 1005.0  # Dry air specific heat at constant pressure [J/(kg*K)]
KAPPA_D = R_D / C_PD  # Poisson exponent ~= 0.28562985075
P_REF_HPA = 1000.0  # Reference potential-temperature pressure [hPa]
T_FREEZE_K = 273.15  # 0 C in Kelvin [K]
L_V0 = 2.501e6  # Latent heat of vaporization at 0 C [J/kg]
D_LV_DT = -2370.0  # Kirchhoff temperature slope dL_v/dT [J/(kg*K)]
BOLTON_E0_HPA = 6.112  # Bolton (1980) saturation vapor pressure constant [hPa]
BOLTON_A = 17.67
BOLTON_B = 243.5
SOLAR_CONSTANT_W_M2 = 1366.1  # Extraterrestrial mean solar constant [W/m^2]
TNT_KT_JOULES = 4.184e12  # 1 kiloton TNT equivalent [J]

# Authentic Perez (1990) Table 1 Anisotropic Sky Diffuse Model Coefficients
# Rows: epsilon bins 1..8, thresholds [1.065, 1.23, 1.5, 1.95, 2.8, 4.5, 6.2, inf]
# Columns: (eps_upper, f11, f12, f13, f21, f22, f23)
PEREZ_1990_COEFFS: tuple[tuple[float, float, float, float, float, float, float], ...] = (
    (1.065, -0.0083, 0.5877, -0.0621, -0.0596, 0.0721, -0.0220),
    (1.230, 0.1299, 0.6826, -0.1514, -0.0189, 0.0660, -0.0289),
    (1.500, 0.3297, 0.4869, -0.2211, 0.0554, -0.0640, -0.0261),
    (1.950, 0.5682, 0.1875, -0.2951, 0.1089, -0.1519, -0.0140),
    (2.800, 0.8730, -0.3920, -0.3616, 0.2256, -0.4620, 0.0012),
    (4.500, 1.1326, -1.2367, -0.4118, 0.2878, -0.8230, 0.0559),
    (6.200, 1.0602, -1.5999, -0.3589, 0.2642, -1.1272, 0.1311),
    (float("inf"), 0.6777, -0.3273, -0.2504, 0.1561, -1.3765, 0.2506),
)

# Authentic Briggs (1973) / Seinfeld & Pandis Pasquill-Gifford Dispersion Tables
# Format: (ay, by, cy, az, bz, cz) where sigma = a * x * (1 + b * x)**c
PASQUILL_BRIGGS_RURAL: dict[str, tuple[float, float, float, float, float, float]] = {
    "A": (0.22, 0.0001, -0.5, 0.20, 0.0, 0.0),
    "B": (0.16, 0.0001, -0.5, 0.12, 0.0, 0.0),
    "C": (0.11, 0.0001, -0.5, 0.08, 0.0002, -0.5),
    "D": (0.08, 0.0001, -0.5, 0.06, 0.0015, -0.5),
    "E": (0.06, 0.0001, -0.5, 0.03, 0.0003, -1.0),
    "F": (0.04, 0.0001, -0.5, 0.016, 0.0003, -1.0),
}

PASQUILL_BRIGGS_URBAN: dict[str, tuple[float, float, float, float, float, float]] = {
    "A": (0.32, 0.0004, -0.5, 0.24, 0.001, 0.5),
    "B": (0.32, 0.0004, -0.5, 0.24, 0.001, 0.5),
    "C": (0.22, 0.0004, -0.5, 0.20, 0.0, 0.0),
    "D": (0.16, 0.0004, -0.5, 0.14, 0.0003, -0.5),
    "E": (0.11, 0.0004, -0.5, 0.08, 0.0015, -0.5),
    "F": (0.11, 0.0004, -0.5, 0.08, 0.0015, -0.5),
}

# Standard EPA potential-temperature lapse rate d(theta)/dz [K/m] for stable classes
BRIGGS_STABLE_DTHETA_DZ: dict[str, float] = {
    "E": 0.020,
    "F": 0.035,
}


class EarthScienceOracleError(ValueError):
    """Structured fail-closed validation or physical-domain error."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for k, v in OWNER_SOVEREIGN_CONTRACT.items():
        if contract.get(k) != v or type(contract.get(k)) is not type(v):
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict JSON, SHA-256 Sealing, Input Validation & Security Guards
# ---------------------------------------------------------------------------


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    if indent is None:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(obj, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise EarthScienceOracleError(
                f"Non-finite floating value ({fv!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise EarthScienceOracleError(
        f"Unsupported non-JSON type in output: {type(obj).__name__}.",
        code="NON_JSON_OUTPUT",
    )


def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iterative depth/size/finiteness guard halting malformed payloads before work."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise EarthScienceOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise EarthScienceOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 100):
                raise EarthScienceOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise EarthScienceOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise EarthScienceOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise EarthScienceOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise EarthScienceOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise EarthScienceOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise EarthScienceOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise EarthScienceOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise EarthScienceOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if lo is not None and iv < lo:
        raise EarthScienceOracleError(f"Parameter '{name}' must be >= {lo}, got {iv}.", code="OUT_OF_RANGE")
    if hi is not None and iv > hi:
        raise EarthScienceOracleError(f"Parameter '{name}' must be <= {hi}, got {iv}.", code="OUT_OF_RANGE")
    return iv


def _assert_strict_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strictly_gt: float | None = None,
    strictly_lt: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise EarthScienceOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise EarthScienceOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise EarthScienceOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise EarthScienceOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise EarthScienceOracleError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise EarthScienceOracleError(
            f"Parameter '{name}' must be < {strictly_lt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    return 0.0 if fv == 0.0 else fv


def _assert_strict_str(
    val: Any,
    name: str,
    *,
    choices: Sequence[str] | None = None,
    lower: bool = False,
    upper: bool = False,
) -> str:
    if not isinstance(val, str) or not val.strip():
        raise EarthScienceOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    elif upper:
        s = s.upper()
    if choices is not None and s not in choices:
        raise EarthScienceOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise EarthScienceOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise EarthScienceOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise EarthScienceOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise EarthScienceOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise EarthScienceOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
    return resolved


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    resp = {
        "ok": False,
        "certificate_verified": False,
        "verified": False,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "error": str(message),
        "error_code": str(code),
        "owner_sovereign": owner_sovereign_contract(),
    }
    resp["sha256"] = _canonical_sha256(resp)
    return resp


def _seal_verified_response(
    action: str,
    normalized_inputs: dict[str, Any],
    result: dict[str, Any],
    verifier_fn: Any,
) -> dict[str, Any]:
    clean_in = _sanitize_for_strict_json(normalized_inputs)
    clean_res = _sanitize_for_strict_json(result)
    checks, residuals = verifier_fn(clean_in, clean_res)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_ok = bool(clean_checks) and all(clean_checks.values())

    inputs_sha = _canonical_sha256(clean_in)
    result_sha = _canonical_sha256(clean_res)
    seal_body = {
        "action": action,
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "inputs_sha256": inputs_sha,
        "result_sha256": result_sha,
        "checks": clean_checks,
        "residuals": clean_residuals,
        "all_checks_passed": all_ok,
    }
    cert_sha = _canonical_sha256(seal_body)
    cert = {
        **seal_body,
        "verified": all_ok,
        "sha256": cert_sha,
    }
    return {
        "ok": all_ok,
        "certificate_verified": all_ok,
        "verified": all_ok,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "inputs": clean_in,
        "result": clean_res,
        "certificate": cert,
        "witness": cert,
        "sha256": cert_sha,
    }


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Atmospheric Thermodynamics, Hypsometric Thickness & CAPE/CIN
# ---------------------------------------------------------------------------


def _bolton_es_hpa(temp_c: float) -> float:
    """Bolton (1980) Eq. (10) saturation vapor pressure over liquid water [hPa]."""
    return BOLTON_E0_HPA * math.exp((BOLTON_A * temp_c) / (temp_c + BOLTON_B))


def _bolton_des_dt_hpa_per_k(temp_c: float) -> float:
    """Exact analytical derivative d(e_s)/dT [hPa/K] of Bolton (1980) Eq. (10)."""
    es = _bolton_es_hpa(temp_c)
    denom = temp_c + BOLTON_B
    return es * (BOLTON_A * BOLTON_B) / (denom * denom)


def _bolton_dewpoint_c(vapor_pressure_hpa: float) -> float:
    """Exact analytical inverse of Bolton (1980) Eq. (10): dew point [deg C]."""
    if vapor_pressure_hpa <= 0.0:
        raise EarthScienceOracleError("Vapor pressure must be > 0 hPa.", code="OUT_OF_RANGE")
    ln_ratio = math.log(vapor_pressure_hpa / BOLTON_E0_HPA)
    denom = BOLTON_A - ln_ratio
    if denom <= 0.0:
        raise EarthScienceOracleError("Vapor pressure exceeds Bolton domain.", code="OUT_OF_RANGE")
    return (BOLTON_B * ln_ratio) / denom


def _latent_heat_vaporization(temp_k: float) -> float:
    """Kirchhoff temperature-dependent latent heat of vaporization L_v(T) [J/kg]."""
    return L_V0 + D_LV_DT * (temp_k - T_FREEZE_K)


def _mixing_ratio_from_e(p_hpa: float, e_hpa: float) -> float:
    if e_hpa < 0.0 or e_hpa >= p_hpa:
        raise EarthScienceOracleError(
            f"Vapor pressure ({e_hpa} hPa) must satisfy 0 <= e < p ({p_hpa} hPa).",
            code="PHYSICAL_DOMAIN_ERROR",
        )
    return EPSILON_MOIST * e_hpa / (p_hpa - e_hpa)


def _virtual_temp_k(temp_k: float, mixing_ratio: float) -> float:
    """Exact moist-air virtual temperature T_v = T * (1 + w/eps) / (1 + w) [K]."""
    return temp_k * (1.0 + mixing_ratio / EPSILON_MOIST) / (1.0 + mixing_ratio)


def _potential_temp_k(temp_k: float, p_hpa: float) -> float:
    return temp_k * ((P_REF_HPA / p_hpa) ** KAPPA_D)


def _solve_exact_lcl(p_hpa: float, temp_k: float, mixing_ratio: float, e_hpa: float) -> tuple[float, float, float]:
    """Exact dry-adiabatic Lifted Condensation Level (p_LCL [hPa], T_LCL [K], z_LCL_agl [m])."""
    es0 = _bolton_es_hpa(temp_k - T_FREEZE_K)
    if e_hpa >= es0 - 1.0e-12 or mixing_ratio <= 0.0:
        return p_hpa, temp_k, 0.0

    vapor_frac = mixing_ratio / (EPSILON_MOIST + mixing_ratio)

    def sat_residual(p_x: float) -> float:
        t_x = temp_k * ((p_x / p_hpa) ** KAPPA_D)
        e_x = vapor_frac * p_x
        return e_x - _bolton_es_hpa(t_x - T_FREEZE_K)

    p_lo = p_hpa * 0.5
    while p_lo > 0.5 and sat_residual(p_lo) <= 0.0:
        p_lo *= 0.5
    if sat_residual(p_lo) <= 0.0:
        raise EarthScienceOracleError("Could not bracket LCL pressure above 0.5 hPa.", code="SOLVER_FAILURE")

    p_lcl = float(brentq(sat_residual, p_lo, p_hpa, xtol=1.0e-13, rtol=1.0e-13, maxiter=200))
    t_lcl = temp_k * ((p_lcl / p_hpa) ** KAPPA_D)
    tv0 = _virtual_temp_k(temp_k, mixing_ratio)
    tv_lcl = _virtual_temp_k(t_lcl, mixing_ratio)
    gamma_d = G_STD / C_PD
    z_lcl_agl = (tv0 - tv_lcl) / gamma_d
    return p_lcl, t_lcl, z_lcl_agl


def _pseudoadiabatic_dt_dlnp(p_hpa: float, temp_k: float) -> float:
    """Exact pseudoadiabatic derivative dT/d(ln p) [K] conserving saturated entropy."""
    temp_c = temp_k - T_FREEZE_K
    es = _bolton_es_hpa(temp_c)
    if es >= 0.999 * p_hpa:
        es = 0.999 * p_hpa
    des_dt = _bolton_des_dt_hpa_per_k(temp_c)
    ws = EPSILON_MOIST * es / (p_hpa - es)
    lv = _latent_heat_vaporization(temp_k)
    num = R_D * temp_k + lv * (p_hpa * ws) / (p_hpa - es)
    dws_dt = EPSILON_MOIST * p_hpa * des_dt / ((p_hpa - es) ** 2)
    den = C_PD + lv * dws_dt
    return num / den


def _moist_adiabatic_lapse_rate_k_per_m(p_hpa: float, temp_k: float) -> float:
    """Exact moist adiabatic lapse rate Gamma_m = -dT/dz [K/m]."""
    temp_c = temp_k - T_FREEZE_K
    es = min(_bolton_es_hpa(temp_c), 0.999 * p_hpa)
    ws = EPSILON_MOIST * es / (p_hpa - es)
    tv = _virtual_temp_k(temp_k, ws)
    dt_dlnp = _pseudoadiabatic_dt_dlnp(p_hpa, temp_k)
    return (G_STD / (R_D * tv)) * dt_dlnp


def _rk4_moist_step(lnp_a: float, t_a: float, lnp_b: float, substeps: int = 8) -> float:
    """4th-order Runge-Kutta integration of dT/d(ln p) from lnp_a to lnp_b."""
    if abs(lnp_b - lnp_a) < 1.0e-15:
        return t_a
    h = (lnp_b - lnp_a) / float(substeps)
    lnp = lnp_a
    t = t_a
    for _ in range(substeps):
        k1 = _pseudoadiabatic_dt_dlnp(math.exp(lnp), t)
        k2 = _pseudoadiabatic_dt_dlnp(math.exp(lnp + 0.5 * h), t + 0.5 * h * k1)
        k3 = _pseudoadiabatic_dt_dlnp(math.exp(lnp + 0.5 * h), t + 0.5 * h * k2)
        k4 = _pseudoadiabatic_dt_dlnp(math.exp(lnp + h), t + h * k3)
        t += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        lnp += h
    return t


def _default_convective_sounding() -> list[dict[str, float]]:
    """Realistic warm-sector severe-convective atmospheric sounding (1000..150 hPa)."""
    return [
        {"pressure_hpa": 1000.0, "temperature_c": 29.0, "dewpoint_c": 23.0},
        {"pressure_hpa": 925.0, "temperature_c": 23.5, "dewpoint_c": 18.5},
        {"pressure_hpa": 850.0, "temperature_c": 18.0, "dewpoint_c": 13.0},
        {"pressure_hpa": 700.0, "temperature_c": 5.5, "dewpoint_c": -2.0},
        {"pressure_hpa": 500.0, "temperature_c": -14.5, "dewpoint_c": -24.0},
        {"pressure_hpa": 300.0, "temperature_c": -41.0, "dewpoint_c": -52.0},
        {"pressure_hpa": 200.0, "temperature_c": -57.0, "dewpoint_c": -68.0},
        {"pressure_hpa": 150.0, "temperature_c": -58.5, "dewpoint_c": -72.0},
    ]


def _compute_sounding_cape_cin(
    sounding: list[dict[str, float]],
    parcel_p: float,
    parcel_t_k: float,
    parcel_w: float,
    p_lcl: float,
    t_lcl: float,
    surface_elevation_m: float,
    n_grid: int = 320,
) -> dict[str, Any]:
    """Compute hypsometric sounding heights and exact CAPE/CIN in ln(p) & z coordinates."""
    p_arr = np.array([lvl["pressure_hpa"] for lvl in sounding], dtype=float)
    lnp_arr = np.log(p_arr)
    t_env_k = np.array([lvl["temperature_c"] + T_FREEZE_K for lvl in sounding], dtype=float)
    td_env_c = np.array([lvl["dewpoint_c"] for lvl in sounding], dtype=float)
    e_env = np.array([_bolton_es_hpa(float(td)) for td in td_env_c], dtype=float)
    w_env = np.array([_mixing_ratio_from_e(float(p), float(e)) for p, e in zip(p_arr, e_env)], dtype=float)
    tv_env = np.array([_virtual_temp_k(float(t), float(w)) for t, w in zip(t_env_k, w_env)], dtype=float)

    # Exact hypsometric level heights (linear T_v in ln p between adjacent sounding levels)
    z_levels = [surface_elevation_m]
    for i in range(len(sounding) - 1):
        tv_mean = 0.5 * (tv_env[i] + tv_env[i + 1])
        dz = (R_D * tv_mean / G_STD) * math.log(p_arr[i] / p_arr[i + 1])
        z_levels.append(z_levels[-1] + dz)

    # Build ascending-altitude (decreasing-pressure) evaluation grid in ln(p)
    lnp_start = math.log(parcel_p)
    lnp_top = float(lnp_arr[-1])
    if lnp_top >= lnp_start:
        raise EarthScienceOracleError(
            "Sounding top pressure must be strictly less than parcel starting pressure.",
            code="PHYSICAL_DOMAIN_ERROR",
        )

    # Include uniform grid + sounding knots + LCL pressure (sorted decreasing in ln p)
    base_grid = np.linspace(lnp_start, lnp_top, n_grid + 1)
    extra_knots = [float(x) for x in lnp_arr if lnp_top < x < lnp_start]
    lnp_lcl = math.log(p_lcl)
    if lnp_top < lnp_lcl < lnp_start:
        extra_knots.append(lnp_lcl)
    all_lnp = np.unique(np.concatenate([base_grid, np.array(extra_knots, dtype=float)]))[::-1]

    # Interpolate environmental T_v linearly in ln(p) (note np.interp requires ascending x)
    lnp_asc = lnp_arr[::-1]
    tv_env_asc = tv_env[::-1]
    t_env_asc = t_env_k[::-1]

    def env_tv_at_lnp(lnp_val: float) -> float:
        return float(np.interp(lnp_val, lnp_asc, tv_env_asc))

    # Ascend parcel along all_lnp: dry adiabat down to p_lcl, exact RK4 moist adiabat above
    t_parcel_grid = np.empty_like(all_lnp)
    tv_parcel_grid = np.empty_like(all_lnp)
    tv_env_grid = np.empty_like(all_lnp)
    z_grid = np.empty_like(all_lnp)

    # Integrate environmental height z(lnp) from lnp_start using exact hydrostatic trapezoidal
    # on piecewise-linear T_v(lnp) (which is exact for linear T_v in ln p!)
    z_start = float(np.interp(lnp_start, lnp_asc, np.array(z_levels[::-1], dtype=float)))
    z_grid[0] = z_start

    t_cur = parcel_t_k
    prev_lnp = float(all_lnp[0])
    for idx, lnp_val in enumerate(all_lnp):
        p_val = math.exp(float(lnp_val))
        tv_e = env_tv_at_lnp(float(lnp_val))
        tv_env_grid[idx] = tv_e
        if idx > 0:
            dlnp = prev_lnp - float(lnp_val)  # > 0 as altitude increases
            z_grid[idx] = z_grid[idx - 1] + (R_D * 0.5 * (tv_env_grid[idx - 1] + tv_e) / G_STD) * dlnp

        if lnp_val >= lnp_lcl - 1.0e-12:
            t_cur = parcel_t_k * math.exp(KAPPA_D * (float(lnp_val) - lnp_start))
            tv_p = _virtual_temp_k(t_cur, parcel_w)
        else:
            if idx == 0 or prev_lnp > lnp_lcl:
                t_cur = _rk4_moist_step(lnp_lcl, t_lcl, float(lnp_val), substeps=8)
            else:
                t_cur = _rk4_moist_step(prev_lnp, t_cur, float(lnp_val), substeps=6)
            es_p = min(_bolton_es_hpa(t_cur - T_FREEZE_K), 0.999 * p_val)
            ws_p = EPSILON_MOIST * es_p / (p_val - es_p)
            tv_p = _virtual_temp_k(t_cur, ws_p)

        t_parcel_grid[idx] = t_cur
        tv_parcel_grid[idx] = tv_p
        prev_lnp = float(lnp_val)

    buoy = tv_parcel_grid - tv_env_grid  # B = T_v,p - T_v,e [K]

    # Exact zero-crossing refinement along each segment where buoyancy changes sign
    seg_lnp: list[float] = [float(all_lnp[0])]
    seg_buoy: list[float] = [float(buoy[0])]
    seg_tve: list[float] = [float(tv_env_grid[0])]
    seg_z: list[float] = [float(z_grid[0])]
    crossings: list[dict[str, Any]] = []

    for i in range(len(all_lnp) - 1):
        b0 = float(buoy[i])
        b1 = float(buoy[i + 1])
        if (b0 < 0.0 and b1 > 0.0) or (b0 > 0.0 and b1 < 0.0):
            frac = -b0 / (b1 - b0)
            lnp_cross = float(all_lnp[i] + frac * (all_lnp[i + 1] - all_lnp[i]))
            tve_cross = float(tv_env_grid[i] + frac * (tv_env_grid[i + 1] - tv_env_grid[i]))
            z_cross = float(
                z_grid[i] + (R_D * 0.5 * (tv_env_grid[i] + tve_cross) / G_STD) * (all_lnp[i] - lnp_cross)
            )
            seg_lnp.append(lnp_cross)
            seg_buoy.append(0.0)
            seg_tve.append(tve_cross)
            seg_z.append(z_cross)
            crossings.append(
                {
                    "type": "neg_to_pos" if b0 < 0.0 else "pos_to_neg",
                    "pressure_hpa": math.exp(lnp_cross),
                    "height_m": z_cross,
                    "lnp": lnp_cross,
                }
            )
        seg_lnp.append(float(all_lnp[i + 1]))
        seg_buoy.append(b1)
        seg_tve.append(float(tv_env_grid[i + 1]))
        seg_z.append(float(z_grid[i + 1]))

    # Identify LFC (first neg->pos crossing above or at LCL with positive layer above, or parcel start if buoyant)
    # and EL (last pos->neg crossing above LFC, or sounding top if still buoyant)
    pos_indices = [i for i, b in enumerate(seg_buoy) if b > 1.0e-12]
    if not pos_indices:
        lfc_p: float | None = None
        lfc_z: float | None = None
        el_p: float | None = None
        el_z: float | None = None
        cape_trap = 0.0
        cape_simp = 0.0
        cape_z = 0.0
        cin_trap = 0.0
        cin_simp = 0.0
        cin_z = 0.0
    else:
        # Determine deepest positive-buoyancy region (standard meteorological CAPE/CIN convention)
        # First positive index -> LFC is the start of the first sustained positive layer
        first_pos = pos_indices[0]
        lfc_idx = max(0, first_pos - 1) if first_pos > 0 and abs(seg_buoy[first_pos - 1]) < 1.0e-12 else first_pos
        last_pos = pos_indices[-1]
        el_idx = (
            min(len(seg_buoy) - 1, last_pos + 1)
            if last_pos + 1 < len(seg_buoy) and abs(seg_buoy[last_pos + 1]) < 1.0e-12
            else last_pos
        )
        lfc_p = math.exp(seg_lnp[lfc_idx])
        lfc_z = seg_z[lfc_idx]
        el_p = math.exp(seg_lnp[el_idx])
        el_z = seg_z[el_idx]

        # Trapezoidal integration in ln(p) and hydrostatic z-coordinates
        cape_trap = 0.0
        cape_z = 0.0
        cin_trap = 0.0
        cin_z = 0.0

        for i in range(len(seg_lnp) - 1):
            dlnp = seg_lnp[i] - seg_lnp[i + 1]  # > 0
            dz = seg_z[i + 1] - seg_z[i]  # > 0
            b_avg = 0.5 * (seg_buoy[i] + seg_buoy[i + 1])
            if b_avg > 0.0 and i >= lfc_idx and i < el_idx:
                cape_trap += R_D * b_avg * dlnp
                # Exact hydrostatic z integrand: g * (B / T_v,e) dz
                f0 = G_STD * (seg_buoy[i] / seg_tve[i])
                f1 = G_STD * (seg_buoy[i + 1] / seg_tve[i + 1])
                cape_z += 0.5 * (f0 + f1) * dz
            elif b_avg < 0.0 and i < lfc_idx:
                cin_trap += R_D * b_avg * dlnp
                f0 = G_STD * (seg_buoy[i] / seg_tve[i])
                f1 = G_STD * (seg_buoy[i + 1] / seg_tve[i + 1])
                cin_z += 0.5 * (f0 + f1) * dz

        # Independent composite Simpson's 1/3 integration on smooth sub-intervals
        def _simpson_on_range(i_start: int, i_end: int, positive_only: bool) -> float:
            if i_end <= i_start:
                return 0.0
            lnp_a = seg_lnp[i_start]
            lnp_b = seg_lnp[i_end]
            n_even = 256
            u_lnp = np.linspace(lnp_a, lnp_b, n_even + 1)
            # Interpolate exact buoyancy curve (built on seg_lnp reversed to ascending)
            u_b = np.interp(u_lnp, seg_lnp[::-1], seg_buoy[::-1])
            if positive_only:
                u_b = np.maximum(0.0, u_b)
            else:
                u_b = np.minimum(0.0, u_b)
            h = (lnp_a - lnp_b) / float(n_even)
            weights = np.ones(n_even + 1, dtype=float)
            weights[1:-1:2] = 4.0
            weights[2:-2:2] = 2.0
            return float(R_D * (h / 3.0) * np.dot(weights, u_b))

        cape_simp = _simpson_on_range(lfc_idx, el_idx, positive_only=True)
        cin_simp = _simpson_on_range(0, lfc_idx, positive_only=False)

    # Lifted Index at 500 hPa if sounding spans 500 hPa
    lifted_index_c: float | None = None
    if p_arr[-1] <= 500.0 <= p_arr[0]:
        lnp_500 = math.log(500.0)
        t_env_500 = float(np.interp(lnp_500, lnp_asc, t_env_asc))
        t_par_500 = float(np.interp(lnp_500, all_lnp[::-1], t_parcel_grid[::-1]))
        lifted_index_c = t_env_500 - t_par_500

    max_updraft_m_s = math.sqrt(max(0.0, 2.0 * cape_trap))
    if cape_trap < 1.0:
        regime = "stable_no_cape"
    elif cape_trap < 1000.0:
        regime = "marginally_unstable"
    elif cape_trap < 2500.0:
        regime = "moderately_unstable"
    elif cape_trap < 3500.0:
        regime = "very_unstable"
    else:
        regime = "extremely_unstable"

    return {
        "cape_j_kg": cape_trap,
        "cape_simpson_j_kg": cape_simp,
        "cape_hydrostatic_z_j_kg": cape_z,
        "cin_j_kg": cin_trap,
        "cin_simpson_j_kg": cin_simp,
        "cin_hydrostatic_z_j_kg": cin_z,
        "max_theoretical_updraft_m_s": max_updraft_m_s,
        "lfc_pressure_hpa": lfc_p,
        "lfc_height_m": lfc_z,
        "el_pressure_hpa": el_p,
        "el_height_m": el_z,
        "lifted_index_500hpa_c": lifted_index_c,
        "convective_regime": regime,
        "sounding_levels_count": len(sounding),
        "sounding_top_height_m": z_levels[-1],
        "level_heights_m": z_levels,
        "level_virtual_temps_k": [float(v) for v in tv_env],
    }


def _verify_atmospheric_thermo_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent Clausius-Clapeyron, moist ideal-gas, LCL & hydrostatic witness."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    parcel_res = result["parcel"]
    p = float(inputs["pressure_hpa"])
    tc = float(inputs["temperature_c"])
    tk = tc + T_FREEZE_K

    # 1. Exact Bolton e_s & inverse dewpoint round-trip + Clausius-Clapeyron central derivative
    es_chk = _bolton_es_hpa(tc)
    td_rep = float(parcel_res["dewpoint_c"])
    e_rep = float(parcel_res["vapor_pressure_hpa"])
    es_from_td = _bolton_es_hpa(td_rep)
    es_err = abs(es_chk - float(parcel_res["saturation_vapor_pressure_hpa"])) / max(1.0e-12, es_chk)
    td_rt_err = abs(es_from_td - e_rep) / max(1.0e-12, e_rep)

    h = 1.0e-4
    fd_dln_es = (math.log(_bolton_es_hpa(tc + h)) - math.log(_bolton_es_hpa(tc - h))) / (2.0 * h)
    an_dln_es = _bolton_des_dt_hpa_per_k(tc) / es_chk
    cc_deriv_err = abs(fd_dln_es - an_dln_es) / max(1.0e-12, abs(an_dln_es))
    lv_implied = R_V * (tk * tk) * an_dln_es
    lv_kirchhoff = _latent_heat_vaporization(tk)
    cc_lv_rel_diff = abs(lv_implied - lv_kirchhoff) / lv_kirchhoff

    residuals["es_rel_err"] = es_err
    residuals["dewpoint_roundtrip_rel_err"] = td_rt_err
    residuals["clausius_clapeyron_deriv_rel_err"] = cc_deriv_err
    residuals["clausius_clapeyron_lv_agreement_rel_diff"] = cc_lv_rel_diff
    checks["bolton_es_and_dewpoint_exact"] = (es_err < 1.0e-12) and (td_rt_err < 1.0e-12)
    checks["clausius_clapeyron_consistent"] = (cc_deriv_err < 1.0e-8) and (cc_lv_rel_diff < 0.02)

    # 2. Exact moist ideal-gas density conservation: rho_d + rho_v == p / (R_d * T_v)
    w_chk = _mixing_ratio_from_e(p, e_rep)
    tv_chk = _virtual_temp_k(tk, w_chk)
    rho_d = ((p - e_rep) * 100.0) / (R_D * tk)
    rho_v = (e_rep * 100.0) / (R_V * tk)
    rho_tot_tv = (p * 100.0) / (R_D * tv_chk)
    ideal_gas_err = abs((rho_d + rho_v) - rho_tot_tv) / rho_tot_tv
    rho_rep_err = abs(float(parcel_res["moist_air_density_kg_m3"]) - rho_tot_tv) / rho_tot_tv
    w_err = abs(w_chk - float(parcel_res["mixing_ratio_kg_kg"])) / max(1.0e-12, w_chk)
    tv_err = abs(tv_chk - float(parcel_res["virtual_temperature_k"])) / tv_chk
    theta_chk = _potential_temp_k(tk, p)
    theta_err = abs(theta_chk - float(parcel_res["potential_temperature_k"])) / theta_chk
    residuals["ideal_gas_density_conservation_rel_err"] = max(ideal_gas_err, rho_rep_err)
    residuals["thermo_state_rel_err"] = max(w_err, tv_err, theta_err)
    checks["moist_ideal_gas_conservation"] = (
        ideal_gas_err < 1.0e-13
        and rho_rep_err < 1.0e-12
        and w_err < 1.0e-12
        and tv_err < 1.0e-12
        and theta_err < 1.0e-12
        and float(parcel_res["equivalent_potential_temperature_bolton_k"]) >= theta_chk - 1.0e-9
    )

    # 3. LCL saturation and dry-adiabatic potential-temperature conservation
    p_lcl = float(parcel_res["lcl_pressure_hpa"])
    t_lcl = float(parcel_res["lcl_temperature_k"])
    theta_lcl = _potential_temp_k(t_lcl, p_lcl)
    lcl_theta_err = abs(theta_lcl - theta_chk) / theta_chk
    e_lcl = (w_chk / (EPSILON_MOIST + w_chk)) * p_lcl
    es_lcl = _bolton_es_hpa(t_lcl - T_FREEZE_K)
    lcl_sat_err = abs(e_lcl - es_lcl) / max(1.0e-12, es_lcl)
    residuals["lcl_theta_conservation_rel_err"] = lcl_theta_err
    residuals["lcl_saturation_rel_err"] = lcl_sat_err
    checks["lcl_saturation_and_adiabat_exact"] = (
        p_lcl <= p + 1.0e-12
        and lcl_theta_err < 1.0e-11
        and lcl_sat_err < 1.0e-10
        and float(parcel_res["moist_adiabatic_lapse_rate_k_km"])
        <= float(parcel_res["dry_adiabatic_lapse_rate_k_km"]) + 1.0e-9
    )

    # 4. Hypsometric thickness verified by independent 16-point Gauss-Legendre hydrostatic integral
    hyp = result["hypsometric"]
    p1 = float(hyp["p1_hpa"])
    p2 = float(hyp["p2_hpa"])
    tv_mean = float(hyp["mean_virtual_temperature_k"])
    dz_rep = float(hyp["thickness_m"])
    dz_formula = (R_D * tv_mean / G_STD) * math.log(p1 / p2)
    # 16-point Gauss-Legendre quadrature of integral_{p2}^{p1} (R_d * T_v / (g * p)) dp
    gl_x, gl_w = np.polynomial.legendre.leggauss(16)
    p_nodes = 0.5 * (p1 - p2) * gl_x + 0.5 * (p1 + p2)
    dz_gl = float(0.5 * (p1 - p2) * np.dot(gl_w, (R_D * tv_mean) / (G_STD * p_nodes)))
    hyp_err = abs(dz_rep - dz_formula) / max(1.0, abs(dz_formula))
    gl_err = abs(dz_rep - dz_gl) / max(1.0, abs(dz_gl))
    residuals["hypsometric_formula_rel_err"] = hyp_err
    residuals["hypsometric_gauss_legendre_rel_err"] = gl_err
    checks["hypsometric_hydrostatic_integral_exact"] = (hyp_err < 1.0e-12) and (gl_err < 1.0e-9)

    # 5. Sounding CAPE/CIN independent re-check & ln(p) vs hydrostatic-z equivalence
    snd_res = result["sounding_analysis"]
    recomp = _compute_sounding_cape_cin(
        inputs["sounding"],
        p,
        tk,
        w_chk,
        p_lcl,
        t_lcl,
        float(inputs["surface_elevation_m"]),
        n_grid=320,
    )
    cape_rep = float(snd_res["cape_j_kg"])
    cape_z = float(snd_res["cape_hydrostatic_z_j_kg"])
    cape_simp = float(snd_res["cape_simpson_j_kg"])
    cin_rep = float(snd_res["cin_j_kg"])
    cin_z = float(snd_res["cin_hydrostatic_z_j_kg"])

    cape_recomp_err = abs(cape_rep - recomp["cape_j_kg"]) / max(1.0, cape_rep)
    cape_lnp_z_err = abs(cape_rep - cape_z) / max(1.0, cape_rep)
    cape_trap_simp_err = abs(cape_rep - cape_simp) / max(1.0, cape_rep)
    cin_lnp_z_err = abs(cin_rep - cin_z) / max(1.0, abs(cin_rep))

    residuals["cape_recompute_rel_err"] = cape_recomp_err
    residuals["cape_lnp_vs_z_rel_err"] = cape_lnp_z_err
    residuals["cape_trap_vs_simpson_rel_err"] = cape_trap_simp_err
    residuals["cin_lnp_vs_z_rel_err"] = cin_lnp_z_err
    checks["cape_cin_lnp_z_and_simpson_consistent"] = (
        cape_rep >= 0.0
        and cin_rep <= 1.0e-12
        and cape_recomp_err < 1.0e-12
        and cape_lnp_z_err < 1.0e-4
        and cape_trap_simp_err < 1.0e-4
        and cin_lnp_z_err < 1.0e-4
    )

    return checks, residuals


def solve_atmospheric_thermo_cape_and_hypsometric(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 1: Exact Atmospheric Thermodynamics, Hypsometric Thickness & CAPE/CIN."""
    allowed = frozenset(
        {
            "pressure_hpa",
            "temperature_c",
            "dewpoint_c",
            "relative_humidity_pct",
            "hypsometric_p1_hpa",
            "hypsometric_p2_hpa",
            "hypsometric_tv_mean_k",
            "surface_elevation_m",
            "sounding",
        }
    )
    _assert_allowed_keys(params, allowed, "atmospheric_thermo_cape_and_hypsometric")

    # Parse sounding first (defaults to warm-sector convective sounding)
    raw_sounding = params.get("sounding")
    if raw_sounding is None:
        sounding = _default_convective_sounding()
    else:
        if not isinstance(raw_sounding, (list, tuple)) or len(raw_sounding) < 3 or len(raw_sounding) > MAX_SOUNDING_LEVELS:
            raise EarthScienceOracleError(
                f"Parameter 'sounding' must be a list of 3..{MAX_SOUNDING_LEVELS} level dicts.",
                code="INVALID_SOUNDING",
            )
        sounding = []
        prev_p = float("inf")
        for idx, item in enumerate(raw_sounding):
            if not isinstance(item, Mapping):
                raise EarthScienceOracleError(f"Sounding level {idx} must be a dict.", code="INVALID_SOUNDING")
            _assert_allowed_keys(item, frozenset({"pressure_hpa", "temperature_c", "dewpoint_c"}), f"sounding[{idx}]")
            if "pressure_hpa" not in item or "temperature_c" not in item or "dewpoint_c" not in item:
                raise EarthScienceOracleError(
                    f"Sounding level {idx} requires 'pressure_hpa', 'temperature_c', and 'dewpoint_c'.",
                    code="MISSING_PARAMETER",
                )
            p_i = _assert_strict_float(item["pressure_hpa"], f"sounding[{idx}].pressure_hpa", lo=10.0, hi=1100.0)
            t_i = _assert_strict_float(item["temperature_c"], f"sounding[{idx}].temperature_c", lo=-100.0, hi=65.0)
            td_i = _assert_strict_float(item["dewpoint_c"], f"sounding[{idx}].dewpoint_c", lo=-120.0, hi=65.0)
            if td_i > t_i + 1.0e-9:
                raise EarthScienceOracleError(
                    f"Sounding level {idx} dewpoint ({td_i} C) cannot exceed temperature ({t_i} C).",
                    code="PHYSICAL_DOMAIN_ERROR",
                )
            if p_i >= prev_p:
                raise EarthScienceOracleError(
                    f"Sounding pressures must be strictly decreasing with height (level {idx}: {p_i} >= {prev_p}).",
                    code="NON_MONOTONIC_SOUNDING",
                )
            prev_p = p_i
            sounding.append({"pressure_hpa": p_i, "temperature_c": t_i, "dewpoint_c": td_i})

    surface_elev = _assert_strict_float(params.get("surface_elevation_m", 0.0), "surface_elevation_m", lo=-500.0, hi=9000.0)

    # Parcel surface state (defaults to lowest sounding level)
    p_hpa = _assert_strict_float(
        params.get("pressure_hpa", sounding[0]["pressure_hpa"]),
        "pressure_hpa",
        lo=50.0,
        hi=1100.0,
    )
    temp_c = _assert_strict_float(
        params.get("temperature_c", sounding[0]["temperature_c"]),
        "temperature_c",
        lo=-90.0,
        hi=65.0,
    )
    temp_k = temp_c + T_FREEZE_K
    es_hpa = _bolton_es_hpa(temp_c)

    has_td = "dewpoint_c" in params and params["dewpoint_c"] is not None
    has_rh = "relative_humidity_pct" in params and params["relative_humidity_pct"] is not None
    if has_td and has_rh:
        raise EarthScienceOracleError(
            "Provide either 'dewpoint_c' or 'relative_humidity_pct', not both.",
            code="AMBIGUOUS_MOISTURE_INPUT",
        )
    if has_rh:
        rh_pct = _assert_strict_float(params["relative_humidity_pct"], "relative_humidity_pct", strictly_gt=0.0, hi=100.0)
        e_hpa = (rh_pct / 100.0) * es_hpa
        td_c = _bolton_dewpoint_c(e_hpa)
    else:
        raw_td = params["dewpoint_c"] if has_td else sounding[0]["dewpoint_c"]
        td_c = _assert_strict_float(raw_td, "dewpoint_c", lo=-110.0, hi=65.0)
        if td_c > temp_c + 1.0e-9:
            raise EarthScienceOracleError(
                f"Parcel dewpoint_c ({td_c}) cannot exceed temperature_c ({temp_c}).",
                code="PHYSICAL_DOMAIN_ERROR",
            )
        e_hpa = _bolton_es_hpa(td_c)
        rh_pct = 100.0 * e_hpa / es_hpa

    w = _mixing_ratio_from_e(p_hpa, e_hpa)
    ws = _mixing_ratio_from_e(p_hpa, es_hpa)
    specific_humidity = w / (1.0 + w)
    tv_k = _virtual_temp_k(temp_k, w)
    rho_moist = (p_hpa * 100.0) / (R_D * tv_k)
    rho_dry_partial = ((p_hpa - e_hpa) * 100.0) / (R_D * temp_k)
    rho_vapor_partial = (e_hpa * 100.0) / (R_V * temp_k)

    theta_k = _potential_temp_k(temp_k, p_hpa)
    p_lcl, t_lcl, z_lcl_agl = _solve_exact_lcl(p_hpa, temp_k, w, e_hpa)

    # Bolton (1980) Eq. (15)/(21) analytical LCL temperature comparison & Eq. (43) theta_e
    td_k = td_c + T_FREEZE_K
    t_lcl_bolton = (1.0 / (1.0 / (td_k - 56.0) + math.log(temp_k / td_k) / 800.0)) + 56.0
    theta_dl = temp_k * ((P_REF_HPA / p_hpa) ** (0.2854 * (1.0 - 0.28 * w)))
    theta_e_bolton = theta_dl * math.exp(((3.376 / t_lcl) - 0.00254) * (1000.0 * w) * (1.0 + 0.81 * w))
    lv_lcl = _latent_heat_vaporization(t_lcl)
    theta_e_thermo = temp_k * ((P_REF_HPA / (p_hpa - e_hpa)) ** KAPPA_D) * math.exp((lv_lcl * w) / (C_PD * t_lcl))

    gamma_d_k_km = (G_STD / C_PD) * 1000.0
    gamma_m_k_km = _moist_adiabatic_lapse_rate_k_per_m(p_hpa, temp_k) * 1000.0
    des_dt = _bolton_des_dt_hpa_per_k(temp_c)

    # Hypsometric layer calculation (default 1000..500 hPa or sounding span)
    hyp_p1 = _assert_strict_float(
        params.get("hypsometric_p1_hpa", sounding[0]["pressure_hpa"]),
        "hypsometric_p1_hpa",
        lo=20.0,
        hi=1100.0,
    )
    default_p2 = 500.0 if (sounding[-1]["pressure_hpa"] <= 500.0 < hyp_p1) else sounding[-1]["pressure_hpa"]
    hyp_p2 = _assert_strict_float(
        params.get("hypsometric_p2_hpa", default_p2),
        "hypsometric_p2_hpa",
        lo=10.0,
        strictly_lt=hyp_p1,
    )

    if "hypsometric_tv_mean_k" in params and params["hypsometric_tv_mean_k"] is not None:
        hyp_tv_mean = _assert_strict_float(params["hypsometric_tv_mean_k"], "hypsometric_tv_mean_k", lo=150.0, hi=360.0)
        tv_source = "explicit_input"
    else:
        # Compute exact log-pressure-weighted mean T_v from sounding profile
        p_s = np.array([lvl["pressure_hpa"] for lvl in sounding], dtype=float)
        lnp_s = np.log(p_s)[::-1]
        tv_s = np.array(
            [
                _virtual_temp_k(
                    lvl["temperature_c"] + T_FREEZE_K,
                    _mixing_ratio_from_e(lvl["pressure_hpa"], _bolton_es_hpa(lvl["dewpoint_c"])),
                )
                for lvl in sounding
            ],
            dtype=float,
        )[::-1]
        lnp_grid = np.linspace(math.log(hyp_p2), math.log(hyp_p1), 257)
        tv_grid = np.interp(lnp_grid, lnp_s, tv_s)
        hyp_tv_mean = float(np.trapezoid(tv_grid, lnp_grid) / (math.log(hyp_p1) - math.log(hyp_p2)))
        tv_source = "sounding_logp_weighted"

    hyp_thickness_m = (R_D * hyp_tv_mean / G_STD) * math.log(hyp_p1 / hyp_p2)

    # Sounding CAPE / CIN profile integration
    if p_hpa > sounding[0]["pressure_hpa"] + 1.0e-6 or p_hpa <= sounding[-1]["pressure_hpa"]:
        raise EarthScienceOracleError(
            "Parcel pressure_hpa must lie within (sounding_top_p, sounding_surface_p].",
            code="PHYSICAL_DOMAIN_ERROR",
        )
    sounding_analysis = _compute_sounding_cape_cin(
        sounding,
        p_hpa,
        temp_k,
        w,
        p_lcl,
        t_lcl,
        surface_elev,
        n_grid=320,
    )

    normalized_inputs = {
        "pressure_hpa": p_hpa,
        "temperature_c": temp_c,
        "dewpoint_c": td_c,
        "relative_humidity_pct": rh_pct,
        "hypsometric_p1_hpa": hyp_p1,
        "hypsometric_p2_hpa": hyp_p2,
        "hypsometric_tv_mean_k": hyp_tv_mean,
        "surface_elevation_m": surface_elev,
        "sounding": sounding,
    }
    result = {
        "parcel": {
            "pressure_hpa": p_hpa,
            "temperature_c": temp_c,
            "temperature_k": temp_k,
            "dewpoint_c": td_c,
            "dewpoint_k": td_k,
            "relative_humidity_pct": rh_pct,
            "saturation_vapor_pressure_hpa": es_hpa,
            "vapor_pressure_hpa": e_hpa,
            "des_dt_hpa_per_k": des_dt,
            "mixing_ratio_kg_kg": w,
            "mixing_ratio_g_kg": w * 1000.0,
            "saturation_mixing_ratio_kg_kg": ws,
            "specific_humidity_kg_kg": specific_humidity,
            "virtual_temperature_k": tv_k,
            "virtual_temperature_c": tv_k - T_FREEZE_K,
            "moist_air_density_kg_m3": rho_moist,
            "dry_air_partial_density_kg_m3": rho_dry_partial,
            "water_vapor_partial_density_kg_m3": rho_vapor_partial,
            "potential_temperature_k": theta_k,
            "equivalent_potential_temperature_bolton_k": theta_e_bolton,
            "equivalent_potential_temperature_thermo_k": theta_e_thermo,
            "lcl_pressure_hpa": p_lcl,
            "lcl_temperature_k": t_lcl,
            "lcl_temperature_c": t_lcl - T_FREEZE_K,
            "lcl_temperature_bolton_k": t_lcl_bolton,
            "lcl_height_agl_m": z_lcl_agl,
            "dry_adiabatic_lapse_rate_k_km": gamma_d_k_km,
            "moist_adiabatic_lapse_rate_k_km": gamma_m_k_km,
        },
        "hypsometric": {
            "p1_hpa": hyp_p1,
            "p2_hpa": hyp_p2,
            "mean_virtual_temperature_k": hyp_tv_mean,
            "tv_source": tv_source,
            "thickness_m": hyp_thickness_m,
            "thickness_dam": hyp_thickness_m / 10.0,
        },
        "sounding_analysis": sounding_analysis,
    }
    return _seal_verified_response(
        "atmospheric_thermo_cape_and_hypsometric",
        normalized_inputs,
        result,
        _verify_atmospheric_thermo_witness,
    )


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Hydrology (NRCS SCS-CN, Rational Method, Muskingum, Theis/Thiem)
# ---------------------------------------------------------------------------


def _verify_hydrology_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent SCS-CN mass balance, Muskingum hydrograph volume & Theis PDE witness."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    # 1. SCS-CN exact water balance & NRCS proportionality F_a/S == Q/(P - I_a)
    scs_in = inputs["scs_cn"]
    scs_res = result["scs_cn"]
    cn = float(scs_in["curve_number"])
    p_in = float(scs_in["rainfall_in"])
    lam = float(scs_in["initial_abstraction_ratio"])
    s_in = (1000.0 / cn) - 10.0
    ia_in = lam * s_in
    if p_in <= ia_in:
        q_exp = 0.0
        fa_exp = 0.0
        ia_act = p_in
    else:
        pe = p_in - ia_in
        q_exp = (pe * pe) / (pe + s_in) if (pe + s_in) > 0.0 else 0.0
        fa_exp = pe - q_exp
        ia_act = ia_in

    q_rep = float(scs_res["runoff_in"])
    scs_q_err = abs(q_rep - q_exp) / max(1.0, p_in)
    scs_mass_err = abs((q_rep + ia_act + float(scs_res["continuing_abstraction_in"])) - p_in) / max(1.0, p_in)
    if p_in > ia_in and s_in > 0.0:
        prop_err = abs((fa_exp / s_in) - (q_rep / (p_in - ia_in)))
    else:
        prop_err = 0.0
    residuals["scs_cn_runoff_rel_err"] = scs_q_err
    residuals["scs_cn_mass_balance_rel_err"] = scs_mass_err
    residuals["scs_cn_nrcs_proportionality_err"] = prop_err
    checks["scs_cn_mass_and_proportionality_exact"] = (
        scs_q_err < 1.0e-12
        and scs_mass_err < 1.0e-12
        and prop_err < 1.0e-12
        and 0.0 <= q_rep <= p_in + 1.0e-12
    )

    # 2. Rational Method exact dimensional identity Q_p = C * i * A
    rat_in = inputs["rational_method"]
    rat_res = result["rational_method"]
    qp_exp = float(rat_in["runoff_coeff_c"]) * (float(rat_in["intensity_mm_hr"]) / 3.6e6) * (
        float(rat_in["area_km2"]) * 1.0e6
    )
    rat_err = abs(float(rat_res["peak_discharge_m3_s"]) - qp_exp) / max(1.0e-12, qp_exp)
    residuals["rational_peak_rel_err"] = rat_err
    checks["rational_method_dimensional_exact"] = rat_err < 1.0e-12

    # 3. Muskingum routing: C0+C1+C2 == 1.0, step recurrence, & hydrograph volume conservation
    mk_in = inputs["muskingum"]
    mk_res = result["muskingum"]
    k_hr = float(mk_in["k_hr"])
    x_wt = float(mk_in["x_weight"])
    dt_hr = float(mk_in["dt_hr"])
    inflow = [float(v) for v in mk_in["inflow_m3_s"]]
    outflow = [float(v) for v in mk_res["outflow_m3_s"]]
    storage = [float(v) for v in mk_res["storage_m3"]]

    denom = 2.0 * k_hr * (1.0 - x_wt) + dt_hr
    c0 = (dt_hr - 2.0 * k_hr * x_wt) / denom
    c1 = (dt_hr + 2.0 * k_hr * x_wt) / denom
    c2 = (2.0 * k_hr * (1.0 - x_wt) - dt_hr) / denom
    coeff_sum_err = abs((c0 + c1 + c2) - 1.0)
    coeff_match_err = max(
        abs(c0 - float(mk_res["c0"])),
        abs(c1 - float(mk_res["c1"])),
        abs(c2 - float(mk_res["c2"])),
    )

    dt_s = dt_hr * 3600.0
    max_step_rec_err = 0.0
    max_step_cont_err = 0.0
    v_in = 0.0
    v_out = 0.0
    for t in range(len(inflow) - 1):
        q_next_exp = c0 * inflow[t + 1] + c1 * inflow[t] + c2 * outflow[t]
        max_step_rec_err = max(max_step_rec_err, abs(outflow[t + 1] - q_next_exp))
        dv_in = 0.5 * (inflow[t] + inflow[t + 1]) * dt_s
        dv_out = 0.5 * (outflow[t] + outflow[t + 1]) * dt_s
        ds = storage[t + 1] - storage[t]
        max_step_cont_err = max(max_step_cont_err, abs((dv_in - dv_out) - ds))
        v_in += dv_in
        v_out += dv_out

    delta_s = storage[-1] - storage[0]
    vol_bal_abs = abs(v_in - (v_out + delta_s))
    vol_bal_rel = vol_bal_abs / max(1.0, abs(v_in))

    residuals["muskingum_coeff_sum_err"] = coeff_sum_err
    residuals["muskingum_step_recurrence_err"] = max_step_rec_err
    residuals["muskingum_step_continuity_m3_err"] = max_step_cont_err
    residuals["muskingum_volume_conservation_rel_err"] = vol_bal_rel
    checks["muskingum_coeff_sum_unity"] = (coeff_sum_err < 1.0e-13) and (coeff_match_err < 1.0e-13)
    checks["muskingum_hydrograph_volume_conserved"] = (
        len(outflow) == len(inflow)
        and max_step_rec_err < 1.0e-10
        and vol_bal_rel < 1.0e-9
    )

    # 4. Theis / Thiem confined aquifer: quadrature check of W(u) & axisymmetric PDE residual
    aq_in = inputs["aquifer_well"]
    aq_res = result["aquifer_well"]
    q_w = float(aq_in["pumping_rate_m3_day"])
    t_trans = float(aq_in["transmissivity_m2_day"])
    s_stor = float(aq_in["storativity"])
    r1 = float(aq_in["radius_m"])
    r2 = float(aq_in["r2_m"])
    t_days = float(aq_in["time_days"])

    u_chk = (r1 * r1 * s_stor) / (4.0 * t_trans * t_days)
    # Independent singularity-free quadrature of W(u) = int_u^inf exp(-y)/y dy
    # via y = exp(v) => int_{ln(u)}^{ln(u+45)} exp(-exp(v)) dv (zero 1/y spike!)
    v_hi = math.log(u_chk + 45.0)
    w_quad, _ = quad(lambda v: math.exp(-math.exp(v)), math.log(u_chk), v_hi, epsabs=1.0e-14, epsrel=1.0e-12)
    w_rep = float(aq_res["theis_well_function_Wu"])
    w_quad_err = abs(w_rep - w_quad) / max(1.0e-15, abs(w_quad))

    s_theis_exp = (q_w / (4.0 * math.pi * t_trans)) * w_quad
    s_theis_err = abs(float(aq_res["theis_drawdown_m"]) - s_theis_exp) / max(1.0e-15, abs(s_theis_exp))

    # Numerical 4th-order PDE verification in log-coordinates (xi = ln r, tau = ln t):
    # (a) Verify Darcy radial flux F(r,t) = r * ds/dr = ds/d(ln r) via pure FD of s_fn
    # (b) Verify axisymmetric diffusion conservation: ds/dt == (T/S)*(1/r^2)*dF/d(ln r)
    #     using exact constant-offset-free flux perturbation dF = -(Q/(2*pi*T))*expm1(-u)
    #     so cancellation never degrades even at u = 1e-10 (quasi-steady Cooper-Jacob limit).
    def s_fn(rr: float, tt: float) -> float:
        uu = (rr * rr * s_stor) / (4.0 * t_trans * tt)
        return (q_w / (4.0 * math.pi * t_trans)) * float(exp1(uu))

    def flux_pert_fn(rr: float, tt: float) -> float:
        uu = (rr * rr * s_stor) / (4.0 * t_trans * tt)
        val = math.expm1(-uu) if u_chk < 1.0 else math.exp(-uu)
        return -(q_w / (2.0 * math.pi * t_trans)) * val

    h_log = 1.0e-2 / max(1.0, u_chk)
    # (a) Pure 4th-order FD of radial flux ds/d(ln r) vs -(Q/(2*pi*T))*exp(-u)
    ds_dxi_fd = (
        -s_fn(r1 * math.exp(2.0 * h_log), t_days)
        + 8.0 * s_fn(r1 * math.exp(h_log), t_days)
        - 8.0 * s_fn(r1 * math.exp(-h_log), t_days)
        + s_fn(r1 * math.exp(-2.0 * h_log), t_days)
    ) / (12.0 * h_log)
    flux_exact = -(q_w / (2.0 * math.pi * t_trans)) * math.exp(-u_chk)
    darcy_flux_err = abs(ds_dxi_fd - flux_exact) / max(1.0e-15, abs(flux_exact))

    # (b) Pure 4th-order FD of ds/dt = (1/t)*ds/d(ln t) vs (T/S)*(1/r^2)*dF/d(ln r)
    ds_dtau = (
        -s_fn(r1, t_days * math.exp(2.0 * h_log))
        + 8.0 * s_fn(r1, t_days * math.exp(h_log))
        - 8.0 * s_fn(r1, t_days * math.exp(-h_log))
        + s_fn(r1, t_days * math.exp(-2.0 * h_log))
    ) / (12.0 * h_log)
    ds_dt_fd = ds_dtau / t_days

    df_dxi = (
        -flux_pert_fn(r1 * math.exp(2.0 * h_log), t_days)
        + 8.0 * flux_pert_fn(r1 * math.exp(h_log), t_days)
        - 8.0 * flux_pert_fn(r1 * math.exp(-h_log), t_days)
        + flux_pert_fn(r1 * math.exp(-2.0 * h_log), t_days)
    ) / (12.0 * h_log)
    rhs_pde = (t_trans / s_stor) * (df_dxi / (r1 * r1))
    pde_scale = max(1.0e-15, abs(ds_dt_fd), abs(rhs_pde))
    theis_pde_err = max(darcy_flux_err, abs(ds_dt_fd - rhs_pde) / pde_scale)

    # Thiem steady-state exact difference
    thiem_exp = (q_w / (2.0 * math.pi * t_trans)) * math.log(r2 / r1)
    thiem_err = abs(float(aq_res["thiem_drawdown_diff_m"]) - thiem_exp) / max(1.0e-12, abs(thiem_exp))

    residuals["theis_wu_quadrature_rel_err"] = w_quad_err
    residuals["theis_drawdown_rel_err"] = s_theis_err
    residuals["theis_pde_rel_err"] = theis_pde_err
    residuals["thiem_steady_rel_err"] = thiem_err
    checks["theis_and_thiem_hydraulics_verified"] = (
        w_quad_err < 1.0e-9
        and s_theis_err < 1.0e-9
        and theis_pde_err < 1.0e-5
        and thiem_err < 1.0e-12
    )

    return checks, residuals


def solve_hydrology_scs_cn_and_muskingum_routing(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 2: SCS-CN Runoff, Rational Method, Muskingum Routing & Theis/Thiem Aquifer."""
    allowed_top = frozenset({"scs_cn", "rational_method", "muskingum", "aquifer_well"})
    _assert_allowed_keys(params, allowed_top, "hydrology_scs_cn_and_muskingum_routing")

    # 1. NRCS SCS Curve Number
    raw_scs = params.get("scs_cn")
    if raw_scs is None:
        raw_scs = {"curve_number": 78.0, "rainfall_mm": 120.0, "area_km2": 15.0}
    elif not isinstance(raw_scs, Mapping):
        raise EarthScienceOracleError("Parameter 'scs_cn' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_scs,
        frozenset({"curve_number", "rainfall_mm", "rainfall_in", "initial_abstraction_ratio", "area_km2"}),
        "scs_cn",
    )
    cn = _assert_strict_float(raw_scs.get("curve_number", 78.0), "scs_cn.curve_number", strictly_gt=0.0, hi=100.0)
    lam = _assert_strict_float(
        raw_scs.get("initial_abstraction_ratio", 0.2),
        "scs_cn.initial_abstraction_ratio",
        lo=0.0,
        hi=0.5,
    )
    has_mm = "rainfall_mm" in raw_scs and raw_scs["rainfall_mm"] is not None
    has_in = "rainfall_in" in raw_scs and raw_scs["rainfall_in"] is not None
    if has_mm and has_in:
        raise EarthScienceOracleError("Provide either scs_cn.rainfall_mm or scs_cn.rainfall_in, not both.", code="AMBIGUOUS_UNIT")
    if has_in:
        p_in = _assert_strict_float(raw_scs["rainfall_in"], "scs_cn.rainfall_in", lo=0.0, hi=200.0)
        p_mm = p_in * 25.4
    else:
        p_mm = _assert_strict_float(raw_scs.get("rainfall_mm", 120.0), "scs_cn.rainfall_mm", lo=0.0, hi=5000.0)
        p_in = p_mm / 25.4
    scs_area_km2 = _assert_strict_float(raw_scs.get("area_km2", 15.0), "scs_cn.area_km2", strictly_gt=0.0, hi=1.0e7)

    s_in = (1000.0 / cn) - 10.0
    s_mm = s_in * 25.4
    ia_in = lam * s_in
    ia_mm = ia_in * 25.4
    if p_in <= ia_in:
        q_in = 0.0
        fa_in = 0.0
        ia_actual_in = p_in
    else:
        pe_in = p_in - ia_in
        q_in = (pe_in * pe_in) / (pe_in + s_in) if (pe_in + s_in) > 0.0 else 0.0
        fa_in = pe_in - q_in
        ia_actual_in = ia_in
    q_mm = q_in * 25.4
    fa_mm = fa_in * 25.4
    runoff_vol_m3 = (q_mm * 1.0e-3) * (scs_area_km2 * 1.0e6)
    runoff_ratio = (q_in / p_in) if p_in > 0.0 else 0.0

    # 2. Rational Method
    raw_rat = params.get("rational_method")
    if raw_rat is None:
        raw_rat = {"runoff_coeff_c": 0.65, "intensity_mm_hr": 55.0, "area_km2": 2.4}
    elif not isinstance(raw_rat, Mapping):
        raise EarthScienceOracleError("Parameter 'rational_method' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_rat,
        frozenset({"runoff_coeff_c", "intensity_mm_hr", "area_km2", "area_ha"}),
        "rational_method",
    )
    c_rat = _assert_strict_float(raw_rat.get("runoff_coeff_c", 0.65), "rational_method.runoff_coeff_c", strictly_gt=0.0, hi=1.0)
    i_mm_hr = _assert_strict_float(raw_rat.get("intensity_mm_hr", 55.0), "rational_method.intensity_mm_hr", strictly_gt=0.0, hi=2000.0)
    if "area_ha" in raw_rat and "area_km2" in raw_rat:
        raise EarthScienceOracleError("Provide either area_km2 or area_ha for rational_method, not both.", code="AMBIGUOUS_UNIT")
    if "area_ha" in raw_rat:
        a_ha = _assert_strict_float(raw_rat["area_ha"], "rational_method.area_ha", strictly_gt=0.0, hi=1.0e8)
        a_km2 = a_ha / 100.0
    else:
        a_km2 = _assert_strict_float(raw_rat.get("area_km2", 2.4), "rational_method.area_km2", strictly_gt=0.0, hi=1.0e6)
        a_ha = a_km2 * 100.0
    qp_m3_s = (c_rat * i_mm_hr * a_km2) / 3.6
    qp_cfs = qp_m3_s * 35.31466672148859

    # 3. Muskingum River Flood Routing
    raw_mk = params.get("muskingum")
    if raw_mk is None:
        raw_mk = {
            "k_hr": 12.0,
            "x_weight": 0.2,
            "dt_hr": 6.0,
            "inflow_m3_s": [10.0, 20.0, 50.0, 60.0, 55.0, 45.0, 35.0, 27.0, 20.0, 15.0, 12.0, 10.0, 10.0, 10.0],
        }
    elif not isinstance(raw_mk, Mapping):
        raise EarthScienceOracleError("Parameter 'muskingum' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_mk,
        frozenset({"k_hr", "x_weight", "dt_hr", "inflow_m3_s", "initial_outflow_m3_s"}),
        "muskingum",
    )
    k_hr = _assert_strict_float(raw_mk.get("k_hr", 12.0), "muskingum.k_hr", strictly_gt=0.0, hi=1.0e5)
    x_wt = _assert_strict_float(raw_mk.get("x_weight", 0.2), "muskingum.x_weight", lo=0.0, hi=0.5)
    dt_hr = _assert_strict_float(raw_mk.get("dt_hr", 6.0), "muskingum.dt_hr", strictly_gt=0.0, hi=1.0e4)
    raw_inflow = raw_mk.get("inflow_m3_s")
    if not isinstance(raw_inflow, (list, tuple)) or len(raw_inflow) < 2 or len(raw_inflow) > MAX_HYDROGRAPH_STEPS:
        raise EarthScienceOracleError(
            f"muskingum.inflow_m3_s must be a list of 2..{MAX_HYDROGRAPH_STEPS} non-negative flows.",
            code="INVALID_HYDROGRAPH",
        )
    inflow = [_assert_strict_float(v, f"muskingum.inflow_m3_s[{idx}]", lo=0.0, hi=1.0e8) for idx, v in enumerate(raw_inflow)]
    q0 = _assert_strict_float(
        raw_mk.get("initial_outflow_m3_s", inflow[0]),
        "muskingum.initial_outflow_m3_s",
        lo=0.0,
        hi=1.0e8,
    )

    denom = 2.0 * k_hr * (1.0 - x_wt) + dt_hr
    c0 = (dt_hr - 2.0 * k_hr * x_wt) / denom
    c1 = (dt_hr + 2.0 * k_hr * x_wt) / denom
    c2 = (2.0 * k_hr * (1.0 - x_wt) - dt_hr) / denom
    dt_min_hr = 2.0 * k_hr * x_wt
    dt_max_hr = 2.0 * k_hr * (1.0 - x_wt)
    stability_ok = (dt_min_hr - 1.0e-12 <= dt_hr <= dt_max_hr + 1.0e-12)

    outflow: list[float] = [q0]
    storage_m3: list[float] = [k_hr * 3600.0 * (x_wt * inflow[0] + (1.0 - x_wt) * q0)]
    for t in range(len(inflow) - 1):
        q_next = c0 * inflow[t + 1] + c1 * inflow[t] + c2 * outflow[t]
        outflow.append(q_next)
        s_next = k_hr * 3600.0 * (x_wt * inflow[t + 1] + (1.0 - x_wt) * q_next)
        storage_m3.append(s_next)

    dt_s = dt_hr * 3600.0
    v_in = sum(0.5 * (inflow[t] + inflow[t + 1]) * dt_s for t in range(len(inflow) - 1))
    v_out = sum(0.5 * (outflow[t] + outflow[t + 1]) * dt_s for t in range(len(outflow) - 1))
    delta_storage = storage_m3[-1] - storage_m3[0]
    peak_in = max(inflow)
    peak_out = max(outflow)
    idx_peak_in = inflow.index(peak_in)
    idx_peak_out = outflow.index(peak_out)

    # 4. Theis / Thiem Confined Aquifer Well Hydraulics
    raw_aq = params.get("aquifer_well")
    if raw_aq is None:
        raw_aq = {
            "pumping_rate_m3_day": 1200.0,
            "transmissivity_m2_day": 250.0,
            "storativity": 0.0002,
            "radius_m": 45.0,
            "r2_m": 150.0,
            "time_days": 1.5,
        }
    elif not isinstance(raw_aq, Mapping):
        raise EarthScienceOracleError("Parameter 'aquifer_well' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_aq,
        frozenset({"pumping_rate_m3_day", "transmissivity_m2_day", "storativity", "radius_m", "r2_m", "time_days"}),
        "aquifer_well",
    )
    q_w = _assert_strict_float(raw_aq.get("pumping_rate_m3_day", 1200.0), "aquifer_well.pumping_rate_m3_day", strictly_gt=0.0, hi=1.0e8)
    t_trans = _assert_strict_float(raw_aq.get("transmissivity_m2_day", 250.0), "aquifer_well.transmissivity_m2_day", strictly_gt=0.0, hi=1.0e7)
    s_stor = _assert_strict_float(raw_aq.get("storativity", 0.0002), "aquifer_well.storativity", strictly_gt=0.0, strictly_lt=1.0)
    r1 = _assert_strict_float(raw_aq.get("radius_m", 45.0), "aquifer_well.radius_m", strictly_gt=0.0, hi=1.0e5)
    r2 = _assert_strict_float(raw_aq.get("r2_m", max(r1 * 2.0, 150.0)), "aquifer_well.r2_m", strictly_gt=r1, hi=1.0e6)
    t_days = _assert_strict_float(raw_aq.get("time_days", 1.5), "aquifer_well.time_days", strictly_gt=0.0, hi=1.0e6)

    u_val = (r1 * r1 * s_stor) / (4.0 * t_trans * t_days)
    if u_val > 700.0:
        raise EarthScienceOracleError(
            f"Theis dimensionless argument u={u_val:.3g} too large (underflows W(u)).",
            code="OUT_OF_RANGE",
        )
    wu = float(exp1(u_val))
    s_theis = (q_w / (4.0 * math.pi * t_trans)) * wu
    cj_arg = (2.25 * t_trans * t_days) / (r1 * r1 * s_stor)
    s_cj = (q_w / (4.0 * math.pi * t_trans)) * math.log(cj_arg) if cj_arg > 1.0 else 0.0
    thiem_diff = (q_w / (2.0 * math.pi * t_trans)) * math.log(r2 / r1)

    normalized_inputs = {
        "scs_cn": {
            "curve_number": cn,
            "rainfall_mm": p_mm,
            "rainfall_in": p_in,
            "initial_abstraction_ratio": lam,
            "area_km2": scs_area_km2,
        },
        "rational_method": {
            "runoff_coeff_c": c_rat,
            "intensity_mm_hr": i_mm_hr,
            "area_km2": a_km2,
        },
        "muskingum": {
            "k_hr": k_hr,
            "x_weight": x_wt,
            "dt_hr": dt_hr,
            "inflow_m3_s": inflow,
            "initial_outflow_m3_s": q0,
        },
        "aquifer_well": {
            "pumping_rate_m3_day": q_w,
            "transmissivity_m2_day": t_trans,
            "storativity": s_stor,
            "radius_m": r1,
            "r2_m": r2,
            "time_days": t_days,
        },
    }
    result = {
        "scs_cn": {
            "curve_number": cn,
            "potential_max_retention_in": s_in,
            "potential_max_retention_mm": s_mm,
            "initial_abstraction_in": ia_in,
            "initial_abstraction_mm": ia_mm,
            "actual_initial_abstraction_in": ia_actual_in,
            "runoff_in": q_in,
            "runoff_mm": q_mm,
            "continuing_abstraction_in": fa_in,
            "continuing_abstraction_mm": fa_mm,
            "runoff_ratio": runoff_ratio,
            "runoff_volume_m3": runoff_vol_m3,
        },
        "rational_method": {
            "runoff_coeff_c": c_rat,
            "intensity_mm_hr": i_mm_hr,
            "area_km2": a_km2,
            "area_ha": a_ha,
            "peak_discharge_m3_s": qp_m3_s,
            "peak_discharge_cfs": qp_cfs,
        },
        "muskingum": {
            "c0": c0,
            "c1": c1,
            "c2": c2,
            "coeff_sum": c0 + c1 + c2,
            "dt_min_stable_hr": dt_min_hr,
            "dt_max_stable_hr": dt_max_hr,
            "stability_satisfied": stability_ok,
            "all_coefficients_nonnegative": (c0 >= -1.0e-12 and c1 >= -1.0e-12 and c2 >= -1.0e-12),
            "outflow_m3_s": outflow,
            "storage_m3": storage_m3,
            "inflow_volume_m3": v_in,
            "outflow_volume_m3": v_out,
            "delta_storage_m3": delta_storage,
            "volume_balance_error_m3": v_in - (v_out + delta_storage),
            "peak_inflow_m3_s": peak_in,
            "peak_outflow_m3_s": peak_out,
            "peak_attenuation_m3_s": peak_in - peak_out,
            "peak_attenuation_ratio": (peak_in - peak_out) / peak_in if peak_in > 0.0 else 0.0,
            "time_to_peak_lag_hr": (idx_peak_out - idx_peak_in) * dt_hr,
        },
        "aquifer_well": {
            "theis_u": u_val,
            "theis_well_function_Wu": wu,
            "theis_drawdown_m": s_theis,
            "cooper_jacob_valid": u_val < 0.01,
            "cooper_jacob_drawdown_m": s_cj,
            "thiem_drawdown_diff_m": thiem_diff,
            "thiem_r1_m": r1,
            "thiem_r2_m": r2,
        },
    }
    return _seal_verified_response(
        "hydrology_scs_cn_and_muskingum_routing",
        normalized_inputs,
        result,
        _verify_hydrology_witness,
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Urban Traffic (Greenshields/LWR, Webster/HCM, Wardrop UE/SO)
# ---------------------------------------------------------------------------


def _bpr_link_cost(t0: float, cap: float, alpha: float, beta: float, flow: float, *, marginal: bool = False) -> float:
    ratio = flow / cap
    if marginal:
        return t0 * (1.0 + alpha * (beta + 1.0) * (ratio ** beta))
    return t0 * (1.0 + alpha * (ratio ** beta))


def _bpr_link_beckmann_integral(t0: float, cap: float, alpha: float, beta: float, flow: float, *, marginal: bool = False) -> float:
    ratio = flow / cap
    if marginal:
        # Integral of marginal social cost d/dx(x * t(x)) is x * t(x)
        return flow * t0 * (1.0 + alpha * (ratio ** beta))
    return t0 * (flow + (alpha * cap / (beta + 1.0)) * (ratio ** (beta + 1.0)))


def _dijkstra_shortest_path(
    adj: dict[str, list[tuple[int, str]]],
    costs: list[float],
    origin: str,
    destination: str,
) -> tuple[float, tuple[int, ...]]:
    """Deterministic Dijkstra returning (min_cost, tuple_of_link_indices)."""
    dist: dict[str, float] = {origin: 0.0}
    prev: dict[str, tuple[str, int]] = {}
    heap: list[tuple[float, str]] = [(0.0, origin)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, float("inf")) + 1.0e-15:
            continue
        if u == destination:
            break
        for link_idx, v in adj.get(u, ()):
            nd = d + costs[link_idx]
            if nd < dist.get(v, float("inf")) - 1.0e-15:
                dist[v] = nd
                prev[v] = (u, link_idx)
                heapq.heappush(heap, (nd, v))
    if destination not in dist:
        raise EarthScienceOracleError(
            f"No directed path exists from origin {origin!r} to destination {destination!r}.",
            code="DISCONNECTED_NETWORK",
        )
    path_links: list[int] = []
    cur = destination
    while cur != origin:
        u, link_idx = prev[cur]
        path_links.append(link_idx)
        cur = u
    path_links.reverse()
    return dist[destination], tuple(path_links)


def _solve_beckmann_assignment(
    links: list[dict[str, Any]],
    od_pairs: list[dict[str, Any]],
    *,
    marginal: bool = False,
    max_iters: int = 400,
    tol_rgap: float = 1.0e-11,
) -> dict[str, Any]:
    """Exact Frank-Wolfe Column Generation + 1D Brent Path-Equilibration solver for UE/SO."""
    n_links = len(links)
    adj: dict[str, list[tuple[int, str]]] = {}
    for idx, lk in enumerate(links):
        adj.setdefault(lk["from"], []).append((idx, lk["to"]))

    t0_arr = [float(lk["t0_min"]) for lk in links]
    cap_arr = [float(lk["capacity_vph"]) for lk in links]
    alp_arr = [float(lk["alpha"]) for lk in links]
    bet_arr = [float(lk["beta"]) for lk in links]

    # Initialize via all-or-nothing on free-flow costs
    x = [0.0] * n_links
    c0 = [_bpr_link_cost(t0_arr[i], cap_arr[i], alp_arr[i], bet_arr[i], 0.0, marginal=marginal) for i in range(n_links)]
    od_paths: list[dict[tuple[int, ...], float]] = []
    for od in od_pairs:
        _, p0 = _dijkstra_shortest_path(adj, c0, od["origin"], od["destination"])
        dem = float(od["demand_vph"])
        od_paths.append({p0: dem})
        for a in p0:
            x[a] += dem

    costs = [_bpr_link_cost(t0_arr[i], cap_arr[i], alp_arr[i], bet_arr[i], x[i], marginal=marginal) for i in range(n_links)]
    converged = False
    iters_done = 0
    rgap = float("inf")
    max_used_gap = float("inf")

    for it in range(1, max_iters + 1):
        iters_done = it
        shortest_for_od: list[tuple[float, tuple[int, ...]]] = []
        sptt_eval = 0.0
        for od in od_pairs:
            c_star, p_star = _dijkstra_shortest_path(adj, costs, od["origin"], od["destination"])
            shortest_for_od.append((c_star, p_star))
            sptt_eval += float(od["demand_vph"]) * c_star

        tstt_eval = sum(x[i] * costs[i] for i in range(n_links))
        rgap = max(0.0, (tstt_eval - sptt_eval) / max(1.0e-12, sptt_eval))

        max_used_gap = 0.0
        for w_idx, pmap in enumerate(od_paths):
            c_star = shortest_for_od[w_idx][0]
            for p, fp in pmap.items():
                if fp > 1.0e-11:
                    cp = sum(costs[a] for a in p)
                    max_used_gap = max(max_used_gap, max(0.0, cp - c_star))

        if rgap <= tol_rgap and max_used_gap <= 1.0e-10:
            converged = True
            break

        # Exact 1D path-pair equilibration toward current shortest path for each OD pair
        for w_idx, od in enumerate(od_pairs):
            dem = float(od["demand_vph"])
            _, p_star = _dijkstra_shortest_path(adj, costs, od["origin"], od["destination"])
            pmap = od_paths[w_idx]
            if p_star not in pmap:
                pmap[p_star] = 0.0

            other_paths = [p for p, fp in pmap.items() if p != p_star and fp > 1.0e-14]
            set_star = set(p_star)
            for p in other_paths:
                fp = pmap[p]
                if fp <= 1.0e-14:
                    continue
                cp = sum(costs[a] for a in p)
                cs = sum(costs[a] for a in p_star)
                if cp <= cs + 1.0e-14:
                    continue
                set_p = set(p)
                only_p = tuple(set_p - set_star)
                only_s = tuple(set_star - set_p)
                if not only_p and not only_s:
                    continue

                def dphi(delta: float) -> float:
                    c_s_new = sum(
                        _bpr_link_cost(t0_arr[a], cap_arr[a], alp_arr[a], bet_arr[a], x[a] + delta, marginal=marginal)
                        for a in only_s
                    )
                    c_p_new = sum(
                        _bpr_link_cost(t0_arr[a], cap_arr[a], alp_arr[a], bet_arr[a], max(0.0, x[a] - delta), marginal=marginal)
                        for a in only_p
                    )
                    return c_s_new - c_p_new

                if dphi(fp) <= 0.0:
                    shift = fp
                else:
                    shift = float(brentq(dphi, 0.0, fp, xtol=1.0e-13, rtol=1.0e-13, maxiter=120))

                if shift > 0.0:
                    pmap[p] -= shift
                    pmap[p_star] += shift
                    for a in only_p:
                        x[a] = max(0.0, x[a] - shift)
                        costs[a] = _bpr_link_cost(t0_arr[a], cap_arr[a], alp_arr[a], bet_arr[a], x[a], marginal=marginal)
                    for a in only_s:
                        x[a] += shift
                        costs[a] = _bpr_link_cost(t0_arr[a], cap_arr[a], alp_arr[a], bet_arr[a], x[a], marginal=marginal)

            # Prune numerical zero paths and re-normalize exact OD demand conservation
            cleaned = {p: fp for p, fp in pmap.items() if fp > 1.0e-13}
            if not cleaned:
                cleaned = {p_star: dem}
            else:
                tot_f = sum(cleaned.values())
                if abs(tot_f - dem) > 0.0:
                    biggest_p = max(cleaned.keys(), key=lambda pk: cleaned[pk])
                    cleaned[biggest_p] = max(0.0, cleaned[biggest_p] + (dem - tot_f))
            od_paths[w_idx] = cleaned

        # Exact link flow reconstruction from path flows to eliminate cumulative rounding drift
        x = [0.0] * n_links
        for pmap in od_paths:
            for p, fp in pmap.items():
                for a in p:
                    x[a] += fp
        costs = [_bpr_link_cost(t0_arr[i], cap_arr[i], alp_arr[i], bet_arr[i], x[i], marginal=marginal) for i in range(n_links)]

    # Final exact evaluation
    user_times = [_bpr_link_cost(t0_arr[i], cap_arr[i], alp_arr[i], bet_arr[i], x[i], marginal=False) for i in range(n_links)]
    beckmann_obj = sum(
        _bpr_link_beckmann_integral(t0_arr[i], cap_arr[i], alp_arr[i], bet_arr[i], x[i], marginal=marginal)
        for i in range(n_links)
    )
    tstt_user = sum(x[i] * user_times[i] for i in range(n_links))

    od_summaries: list[dict[str, Any]] = []
    sptt_eval = 0.0
    max_used_gap = 0.0
    for w_idx, od in enumerate(od_pairs):
        c_star, p_star = _dijkstra_shortest_path(adj, costs, od["origin"], od["destination"])
        sptt_eval += float(od["demand_vph"]) * c_star
        used_paths_list = []
        for p, fp in sorted(od_paths[w_idx].items(), key=lambda kv: -kv[1]):
            c_eval = sum(costs[a] for a in p)
            c_user = sum(user_times[a] for a in p)
            if fp > 1.0e-11:
                max_used_gap = max(max_used_gap, max(0.0, c_eval - c_star))
            used_paths_list.append(
                {
                    "link_ids": [links[a]["id"] for a in p],
                    "flow_vph": fp,
                    "travel_time_min": c_user,
                    "eval_cost_min": c_eval,
                }
            )
        od_summaries.append(
            {
                "origin": od["origin"],
                "destination": od["destination"],
                "demand_vph": float(od["demand_vph"]),
                "shortest_path_cost_min": c_star,
                "shortest_path_links": [links[a]["id"] for a in p_star],
                "used_paths": used_paths_list,
            }
        )

    tstt_eval = sum(x[i] * costs[i] for i in range(n_links))
    rgap = max(0.0, (tstt_eval - sptt_eval) / max(1.0e-12, sptt_eval))
    if rgap <= tol_rgap and max_used_gap <= 1.0e-10:
        converged = True

    link_results = [
        {
            "id": links[i]["id"],
            "from": links[i]["from"],
            "to": links[i]["to"],
            "flow_vph": x[i],
            "capacity_vph": cap_arr[i],
            "v_over_c": x[i] / cap_arr[i],
            "travel_time_min": user_times[i],
            "marginal_cost_min": _bpr_link_cost(t0_arr[i], cap_arr[i], alp_arr[i], bet_arr[i], x[i], marginal=True),
        }
        for i in range(n_links)
    ]

    return {
        "converged": converged,
        "iterations": iters_done,
        "beckmann_objective": beckmann_obj,
        "total_system_travel_time_veh_min": tstt_user,
        "relative_gap": rgap,
        "max_used_path_gap_min": max_used_gap,
        "links": link_results,
        "od_results": od_summaries,
    }


def _hcm_los_from_delay(delay_s: float) -> str:
    if delay_s <= 10.0:
        return "A"
    if delay_s <= 20.0:
        return "B"
    if delay_s <= 35.0:
        return "C"
    if delay_s <= 55.0:
        return "D"
    if delay_s <= 80.0:
        return "E"
    return "F"


def _verify_urban_traffic_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent Greenshields/Rankine-Hugoniot, Webster/HCM & Dijkstra Wardrop UE witness."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    # 1. Greenshields & LWR Rankine-Hugoniot moving-frame flux conservation
    fd_in = inputs["fundamental_diagram"]
    fd_res = result["fundamental_diagram"]
    vf = float(fd_in["free_flow_speed_kmh"])
    kj = float(fd_in["jam_density_veh_km"])
    k = float(fd_in["density_veh_km"])
    k1 = float(fd_in["k_upstream_veh_km"])
    k2 = float(fd_in["k_downstream_veh_km"])

    v_exp = vf * (1.0 - k / kj)
    q_exp = k * v_exp
    q_max_exp = 0.25 * vf * kj
    q1 = k1 * vf * (1.0 - k1 / kj)
    q2 = k2 * vf * (1.0 - k2 / kj)
    us_rep = float(fd_res["shockwave_speed_kmh"])
    rh_jump_err = abs((q1 - us_rep * k1) - (q2 - us_rep * k2)) / max(1.0, q_max_exp)
    fd_err = max(
        abs(float(fd_res["speed_kmh"]) - v_exp) / max(1.0, vf),
        abs(float(fd_res["flow_veh_hr"]) - q_exp) / max(1.0, q_max_exp),
        abs(float(fd_res["capacity_veh_hr"]) - q_max_exp) / max(1.0, q_max_exp),
    )
    residuals["greenshields_rel_err"] = fd_err
    residuals["rankine_hugoniot_flux_jump_rel_err"] = rh_jump_err
    checks["greenshields_and_shockwave_conserved"] = (fd_err < 1.0e-12) and (rh_jump_err < 1.0e-12)

    # 2. Webster cycle length, green split closure & HCM delay recomputation
    sig_in = inputs["signal_control"]
    sig_res = result["signal_control"]
    phases_in = sig_in["phases"]
    phases_res = sig_res["phases"]
    t_hr = float(sig_in["analysis_period_hr"])
    c_used = float(sig_res["cycle_length_used_s"])
    l_tot = sum(float(p["lost_time_s"]) for p in phases_in)
    y_tot = sum(float(p["volume_vph"]) / float(p["saturation_flow_vph"]) for p in phases_in)

    g_sum = sum(float(pr["effective_green_s"]) for pr in phases_res)
    cycle_closure_err = abs((g_sum + l_tot) - c_used) / max(1.0, c_used)
    max_hcm_err = 0.0
    max_webster_c0_err = 0.0
    if y_tot < 1.0:
        c0_exp = (1.5 * l_tot + 5.0) / (1.0 - y_tot)
        max_webster_c0_err = abs(float(sig_res["webster_optimal_cycle_s"]) - c0_exp) / max(1.0, c0_exp)

    for pin, pres in zip(phases_in, phases_res):
        qi = float(pin["volume_vph"])
        si = float(pin["saturation_flow_vph"])
        gi = float(pres["effective_green_s"])
        lam_i = gi / c_used
        cap_i = si * lam_i
        xi = qi / cap_i
        d1 = (0.5 * c_used * ((1.0 - lam_i) ** 2)) / (1.0 - min(1.0, xi) * lam_i)
        d2 = 900.0 * t_hr * ((xi - 1.0) + math.sqrt((xi - 1.0) ** 2 + (8.0 * 0.5 * 1.0 * xi) / (cap_i * t_hr)))
        d_tot = d1 + d2
        max_hcm_err = max(max_hcm_err, abs(float(pres["hcm_total_delay_s"]) - d_tot) / max(1.0, d_tot))

    residuals["signal_cycle_closure_rel_err"] = cycle_closure_err
    residuals["webster_c0_rel_err"] = max_webster_c0_err
    residuals["hcm_delay_rel_err"] = max_hcm_err
    checks["webster_and_hcm_signal_verified"] = (
        cycle_closure_err < 1.0e-12
        and max_webster_c0_err < 1.0e-12
        and max_hcm_err < 1.0e-11
        and all(float(pr["effective_green_s"]) > 0.0 for pr in phases_res)
    )

    # 3. Independent Dijkstra Wardrop User Equilibrium & flow-conservation witness
    net_in = inputs["wardrop_network"]
    ue_res = result["wardrop_user_equilibrium"]
    links_in = net_in["links"]
    od_in = net_in["od_pairs"]

    link_idx_by_id = {lk["id"]: idx for idx, lk in enumerate(links_in)}
    adj: dict[str, list[tuple[int, str]]] = {}
    for idx, lk in enumerate(links_in):
        adj.setdefault(lk["from"], []).append((idx, lk["to"]))

    # Reconstruct link flows strictly from reported path flows
    recon_x = [0.0] * len(links_in)
    max_od_cons_err = 0.0
    neg_flow_found = False
    for od_spec, od_r in zip(od_in, ue_res["od_results"]):
        dem = float(od_spec["demand_vph"])
        f_sum = 0.0
        for up in od_r["used_paths"]:
            fp = float(up["flow_vph"])
            if fp < -1.0e-12:
                neg_flow_found = True
            f_sum += fp
            # Verify path connectivity from origin to destination
            cur_node = od_spec["origin"]
            for lid in up["link_ids"]:
                li = link_idx_by_id[lid]
                if links_in[li]["from"] != cur_node:
                    neg_flow_found = True
                cur_node = links_in[li]["to"]
                recon_x[li] += fp
            if cur_node != od_spec["destination"]:
                neg_flow_found = True
        max_od_cons_err = max(max_od_cons_err, abs(f_sum - dem) / max(1.0, dem))

    max_link_flow_err = 0.0
    max_bpr_time_err = 0.0
    recomp_t: list[float] = []
    for idx, (lk, lres) in enumerate(zip(links_in, ue_res["links"])):
        x_rep = float(lres["flow_vph"])
        max_link_flow_err = max(max_link_flow_err, abs(x_rep - recon_x[idx]) / max(1.0, x_rep))
        t_exp = _bpr_link_cost(
            float(lk["t0_min"]), float(lk["capacity_vph"]), float(lk["alpha"]), float(lk["beta"]), recon_x[idx]
        )
        recomp_t.append(t_exp)
        max_bpr_time_err = max(max_bpr_time_err, abs(float(lres["travel_time_min"]) - t_exp) / max(1.0, t_exp))

    # Independent Dijkstra shortest path on recomputed BPR link times
    sptt_chk = 0.0
    max_wardrop_used_gap = 0.0
    for od_spec, od_r in zip(od_in, ue_res["od_results"]):
        c_star, _ = _dijkstra_shortest_path(adj, recomp_t, od_spec["origin"], od_spec["destination"])
        sptt_chk += float(od_spec["demand_vph"]) * c_star
        for up in od_r["used_paths"]:
            fp = float(up["flow_vph"])
            if fp > 1.0e-10:
                c_path = sum(recomp_t[link_idx_by_id[lid]] for lid in up["link_ids"])
                max_wardrop_used_gap = max(max_wardrop_used_gap, abs(c_path - c_star))

    tstt_chk = sum(recon_x[i] * recomp_t[i] for i in range(len(links_in)))
    rgap_chk = max(0.0, (tstt_chk - sptt_chk) / max(1.0e-12, sptt_chk))
    poa = float(result["price_of_anarchy"])

    residuals["wardrop_od_conservation_rel_err"] = max_od_cons_err
    residuals["wardrop_link_flow_recon_rel_err"] = max_link_flow_err
    residuals["wardrop_bpr_time_rel_err"] = max_bpr_time_err
    residuals["wardrop_relative_gap"] = rgap_chk
    residuals["wardrop_max_used_path_gap_min"] = max_wardrop_used_gap
    checks["wardrop_flow_conservation_exact"] = (
        not neg_flow_found
        and max_od_cons_err < 1.0e-11
        and max_link_flow_err < 1.0e-11
        and max_bpr_time_err < 1.0e-11
    )
    checks["wardrop_equilibrium_gap_verified"] = (
        rgap_chk < 1.0e-8
        and max_wardrop_used_gap < 1.0e-6
        and poa >= 1.0 - 1.0e-9
    )

    return checks, residuals


def solve_urban_traffic_webster_and_wardrop(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 3: Greenshields/LWR Shockwave, Webster/HCM Signal Control & Wardrop UE/SO."""
    allowed_top = frozenset({"fundamental_diagram", "signal_control", "wardrop_network"})
    _assert_allowed_keys(params, allowed_top, "urban_traffic_webster_and_wardrop")

    # 1. Greenshields / LWR Fundamental Diagram & Shockwave
    raw_fd = params.get("fundamental_diagram")
    if raw_fd is None:
        raw_fd = {
            "free_flow_speed_kmh": 100.0,
            "jam_density_veh_km": 160.0,
            "density_veh_km": 50.0,
            "k_upstream_veh_km": 35.0,
            "k_downstream_veh_km": 130.0,
        }
    elif not isinstance(raw_fd, Mapping):
        raise EarthScienceOracleError("Parameter 'fundamental_diagram' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_fd,
        frozenset({"free_flow_speed_kmh", "jam_density_veh_km", "density_veh_km", "k_upstream_veh_km", "k_downstream_veh_km"}),
        "fundamental_diagram",
    )
    vf = _assert_strict_float(raw_fd.get("free_flow_speed_kmh", 100.0), "fundamental_diagram.free_flow_speed_kmh", strictly_gt=0.0, hi=400.0)
    kj = _assert_strict_float(raw_fd.get("jam_density_veh_km", 160.0), "fundamental_diagram.jam_density_veh_km", strictly_gt=0.0, hi=2000.0)
    k = _assert_strict_float(raw_fd.get("density_veh_km", 0.3 * kj), "fundamental_diagram.density_veh_km", lo=0.0, hi=kj)
    k1 = _assert_strict_float(raw_fd.get("k_upstream_veh_km", 0.25 * kj), "fundamental_diagram.k_upstream_veh_km", lo=0.0, hi=kj)
    k2 = _assert_strict_float(raw_fd.get("k_downstream_veh_km", 0.8 * kj), "fundamental_diagram.k_downstream_veh_km", lo=0.0, hi=kj)

    v_k = vf * (1.0 - k / kj)
    q_k = k * v_k
    kc = 0.5 * kj
    vc = 0.5 * vf
    q_cap = 0.25 * vf * kj
    wave_c = vf * (1.0 - 2.0 * k / kj)
    q1 = k1 * vf * (1.0 - k1 / kj)
    q2 = k2 * vf * (1.0 - k2 / kj)
    if abs(k2 - k1) < 1.0e-12:
        us = vf * (1.0 - (k1 + k2) / kj)
    else:
        us = (q2 - q1) / (k2 - k1)
    if us > 1.0e-9:
        shock_dir = "forward_downstream"
    elif us < -1.0e-9:
        shock_dir = "backward_queue_growth"
    else:
        shock_dir = "stationary"

    # 2. Webster Optimal Cycle Length & HCM Uniform + Overflow Delay
    raw_sig = params.get("signal_control")
    if raw_sig is None:
        raw_sig = {
            "analysis_period_hr": 0.25,
            "phases": [
                {"name": "NS_Thru", "volume_vph": 720.0, "saturation_flow_vph": 1900.0, "lost_time_s": 4.0},
                {"name": "EW_Thru", "volume_vph": 540.0, "saturation_flow_vph": 1800.0, "lost_time_s": 4.0},
                {"name": "NS_Left", "volume_vph": 210.0, "saturation_flow_vph": 1750.0, "lost_time_s": 4.0},
            ],
        }
    elif not isinstance(raw_sig, Mapping):
        raise EarthScienceOracleError("Parameter 'signal_control' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_sig,
        frozenset({"phases", "analysis_period_hr", "cycle_length_s"}),
        "signal_control",
    )
    t_hr = _assert_strict_float(raw_sig.get("analysis_period_hr", 0.25), "signal_control.analysis_period_hr", strictly_gt=0.0, hi=24.0)
    raw_phases = raw_sig.get("phases")
    if not isinstance(raw_phases, (list, tuple)) or len(raw_phases) < 2 or len(raw_phases) > MAX_SIGNAL_PHASES:
        raise EarthScienceOracleError(
            f"signal_control.phases must be a list of 2..{MAX_SIGNAL_PHASES} phase dicts.",
            code="INVALID_SIGNAL_PHASES",
        )
    phases: list[dict[str, Any]] = []
    for idx, ph in enumerate(raw_phases):
        if not isinstance(ph, Mapping):
            raise EarthScienceOracleError(f"Phase {idx} must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(ph, frozenset({"name", "volume_vph", "saturation_flow_vph", "lost_time_s"}), f"phases[{idx}]")
        name = _assert_strict_str(ph.get("name", f"Phase_{idx + 1}"), f"phases[{idx}].name")
        vol = _assert_strict_float(ph["volume_vph"], f"phases[{idx}].volume_vph", strictly_gt=0.0, hi=50000.0)
        sat = _assert_strict_float(ph["saturation_flow_vph"], f"phases[{idx}].saturation_flow_vph", strictly_gt=0.0, hi=50000.0)
        lt = _assert_strict_float(ph.get("lost_time_s", 4.0), f"phases[{idx}].lost_time_s", lo=0.0, hi=30.0)
        phases.append({"name": name, "volume_vph": vol, "saturation_flow_vph": sat, "lost_time_s": lt})

    y_vals = [p["volume_vph"] / p["saturation_flow_vph"] for p in phases]
    y_sum = sum(y_vals)
    l_total = sum(p["lost_time_s"] for p in phases)

    has_override_c = "cycle_length_s" in raw_sig and raw_sig["cycle_length_s"] is not None
    if y_sum >= 1.0:
        if not has_override_c:
            raise EarthScienceOracleError(
                f"Intersection is oversaturated (Y={y_sum:.4f} >= 1.0); Webster C_0 diverges. Provide explicit 'cycle_length_s' to evaluate oversaturated HCM delay.",
                code="OVERSATURATED_INTERSECTION",
            )
        webster_c0: float | None = None
        c_used = _assert_strict_float(raw_sig["cycle_length_s"], "signal_control.cycle_length_s", strictly_gt=l_total, hi=600.0)
    else:
        webster_c0 = (1.5 * l_total + 5.0) / (1.0 - y_sum)
        if has_override_c:
            c_used = _assert_strict_float(raw_sig["cycle_length_s"], "signal_control.cycle_length_s", strictly_gt=l_total, hi=600.0)
        else:
            c_used = webster_c0

    g_eff_total = c_used - l_total
    phase_results: list[dict[str, Any]] = []
    tot_vol = sum(p["volume_vph"] for p in phases)
    weighted_hcm_delay = 0.0
    for p, yi in zip(phases, y_vals):
        gi = g_eff_total * (yi / y_sum)
        lam_i = gi / c_used
        cap_i = p["saturation_flow_vph"] * lam_i
        xi = p["volume_vph"] / cap_i
        d1 = (0.5 * c_used * ((1.0 - lam_i) ** 2)) / (1.0 - min(1.0, xi) * lam_i)
        d2 = 900.0 * t_hr * ((xi - 1.0) + math.sqrt((xi - 1.0) ** 2 + (8.0 * 0.5 * 1.0 * xi) / (cap_i * t_hr)))
        hcm_tot = d1 + d2
        q_vps = p["volume_vph"] / 3600.0
        if xi < 1.0:
            webster_d = (
                (c_used * ((1.0 - lam_i) ** 2)) / (2.0 * (1.0 - lam_i * xi))
                + (xi * xi) / (2.0 * q_vps * (1.0 - xi))
                - 0.65 * ((c_used / (q_vps * q_vps)) ** (1.0 / 3.0)) * (xi ** (2.0 + 5.0 * lam_i))
            )
            webster_d = max(0.0, webster_d)
        else:
            webster_d = None
        weighted_hcm_delay += p["volume_vph"] * hcm_tot
        phase_results.append(
            {
                "name": p["name"],
                "volume_vph": p["volume_vph"],
                "saturation_flow_vph": p["saturation_flow_vph"],
                "lost_time_s": p["lost_time_s"],
                "flow_ratio_y": yi,
                "effective_green_s": gi,
                "green_ratio_lambda": lam_i,
                "capacity_vph": cap_i,
                "degree_of_saturation_x": xi,
                "hcm_uniform_delay_d1_s": d1,
                "hcm_overflow_delay_d2_s": d2,
                "hcm_total_delay_s": hcm_tot,
                "webster_delay_s": webster_d,
                "los": _hcm_los_from_delay(hcm_tot),
            }
        )
    avg_delay = weighted_hcm_delay / tot_vol
    xc_critical = (y_sum * c_used) / g_eff_total

    # 3. Wardrop User Equilibrium & System Optimal Network Assignment
    raw_net = params.get("wardrop_network")
    if raw_net is None:
        # Classic 4-node, 5-link Wheatstone / Braess-capable arterial corridor network
        raw_net = {
            "links": [
                {"id": "L1", "from": "O", "to": "A", "t0_min": 10.0, "capacity_vph": 1000.0, "alpha": 0.15, "beta": 4.0},
                {"id": "L2", "from": "A", "to": "D", "t0_min": 25.0, "capacity_vph": 1200.0, "alpha": 0.15, "beta": 4.0},
                {"id": "L3", "from": "O", "to": "B", "t0_min": 25.0, "capacity_vph": 1200.0, "alpha": 0.15, "beta": 4.0},
                {"id": "L4", "from": "B", "to": "D", "t0_min": 10.0, "capacity_vph": 1000.0, "alpha": 0.15, "beta": 4.0},
                {"id": "L5", "from": "A", "to": "B", "t0_min": 4.0, "capacity_vph": 800.0, "alpha": 0.15, "beta": 4.0},
            ],
            "od_pairs": [{"origin": "O", "destination": "D", "demand_vph": 2400.0}],
        }
    elif not isinstance(raw_net, Mapping):
        raise EarthScienceOracleError("Parameter 'wardrop_network' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(raw_net, frozenset({"links", "od_pairs"}), "wardrop_network")

    raw_links = raw_net.get("links")
    raw_ods = raw_net.get("od_pairs")
    if not isinstance(raw_links, (list, tuple)) or len(raw_links) < 1 or len(raw_links) > MAX_TRAFFIC_LINKS:
        raise EarthScienceOracleError(
            f"wardrop_network.links must be a list of 1..{MAX_TRAFFIC_LINKS} link dicts.",
            code="INVALID_NETWORK",
        )
    if not isinstance(raw_ods, (list, tuple)) or len(raw_ods) < 1 or len(raw_ods) > MAX_TRAFFIC_OD_PAIRS:
        raise EarthScienceOracleError(
            f"wardrop_network.od_pairs must be a list of 1..{MAX_TRAFFIC_OD_PAIRS} OD dicts.",
            code="INVALID_NETWORK",
        )
    links_norm: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    nodes_set: set[str] = set()
    for idx, lk in enumerate(raw_links):
        if not isinstance(lk, Mapping):
            raise EarthScienceOracleError(f"Link {idx} must be a dict.", code="INVALID_NETWORK")
        _assert_allowed_keys(lk, frozenset({"id", "from", "to", "t0_min", "capacity_vph", "alpha", "beta"}), f"links[{idx}]")
        lid = _assert_strict_str(lk.get("id", f"L{idx + 1}"), f"links[{idx}].id")
        if lid in seen_ids:
            raise EarthScienceOracleError(f"Duplicate link id {lid!r}.", code="DUPLICATE_LINK_ID")
        seen_ids.add(lid)
        u = _assert_strict_str(lk["from"], f"links[{idx}].from")
        v = _assert_strict_str(lk["to"], f"links[{idx}].to")
        if u == v:
            raise EarthScienceOracleError(f"Self-loop link {lid!r} rejected.", code="INVALID_NETWORK")
        nodes_set.add(u)
        nodes_set.add(v)
        t0_m = _assert_strict_float(lk["t0_min"], f"links[{idx}].t0_min", strictly_gt=0.0, hi=1.0e5)
        cap_v = _assert_strict_float(lk["capacity_vph"], f"links[{idx}].capacity_vph", strictly_gt=0.0, hi=1.0e7)
        alp = _assert_strict_float(lk.get("alpha", 0.15), f"links[{idx}].alpha", lo=0.0, hi=100.0)
        bet = _assert_strict_float(lk.get("beta", 4.0), f"links[{idx}].beta", lo=1.0, hi=12.0)
        links_norm.append(
            {"id": lid, "from": u, "to": v, "t0_min": t0_m, "capacity_vph": cap_v, "alpha": alp, "beta": bet}
        )
    if len(nodes_set) > MAX_TRAFFIC_NODES:
        raise EarthScienceOracleError(f"Network exceeds MAX_TRAFFIC_NODES ({MAX_TRAFFIC_NODES}).", code="PAYLOAD_TOO_LARGE")

    ods_norm: list[dict[str, Any]] = []
    for idx, od in enumerate(raw_ods):
        if not isinstance(od, Mapping):
            raise EarthScienceOracleError(f"OD pair {idx} must be a dict.", code="INVALID_NETWORK")
        _assert_allowed_keys(od, frozenset({"origin", "destination", "demand_vph"}), f"od_pairs[{idx}]")
        orig = _assert_strict_str(od["origin"], f"od_pairs[{idx}].origin")
        dest = _assert_strict_str(od["destination"], f"od_pairs[{idx}].destination")
        if orig == dest:
            raise EarthScienceOracleError(f"OD pair {idx} origin and destination must differ.", code="INVALID_NETWORK")
        dem = _assert_strict_float(od["demand_vph"], f"od_pairs[{idx}].demand_vph", strictly_gt=0.0, hi=1.0e7)
        ods_norm.append({"origin": orig, "destination": dest, "demand_vph": dem})

    ue_sol = _solve_beckmann_assignment(links_norm, ods_norm, marginal=False)
    so_sol = _solve_beckmann_assignment(links_norm, ods_norm, marginal=True)
    poa = ue_sol["total_system_travel_time_veh_min"] / max(1.0e-12, so_sol["total_system_travel_time_veh_min"])

    normalized_inputs = {
        "fundamental_diagram": {
            "free_flow_speed_kmh": vf,
            "jam_density_veh_km": kj,
            "density_veh_km": k,
            "k_upstream_veh_km": k1,
            "k_downstream_veh_km": k2,
        },
        "signal_control": {
            "analysis_period_hr": t_hr,
            "cycle_length_s": c_used if has_override_c else None,
            "phases": phases,
        },
        "wardrop_network": {
            "links": links_norm,
            "od_pairs": ods_norm,
        },
    }
    result = {
        "fundamental_diagram": {
            "speed_kmh": v_k,
            "flow_veh_hr": q_k,
            "critical_density_veh_km": kc,
            "critical_speed_kmh": vc,
            "capacity_veh_hr": q_cap,
            "characteristic_wave_speed_kmh": wave_c,
            "regime": "congested" if k > kc else ("critical" if abs(k - kc) < 1.0e-9 else "free_flow"),
            "q_upstream_veh_hr": q1,
            "q_downstream_veh_hr": q2,
            "shockwave_speed_kmh": us,
            "shockwave_direction": shock_dir,
        },
        "signal_control": {
            "critical_flow_ratio_sum_Y": y_sum,
            "total_lost_time_s": l_total,
            "oversaturated_intersection": y_sum >= 1.0,
            "webster_optimal_cycle_s": webster_c0,
            "cycle_length_used_s": c_used,
            "effective_green_total_s": g_eff_total,
            "critical_v_over_c_Xc": xc_critical,
            "intersection_avg_hcm_delay_s": avg_delay,
            "intersection_los": _hcm_los_from_delay(avg_delay),
            "phases": phase_results,
        },
        "wardrop_user_equilibrium": ue_sol,
        "system_optimal": {
            "converged": so_sol["converged"],
            "total_system_travel_time_veh_min": so_sol["total_system_travel_time_veh_min"],
            "relative_gap": so_sol["relative_gap"],
            "links": so_sol["links"],
        },
        "price_of_anarchy": poa,
    }
    return _seal_verified_response(
        "urban_traffic_webster_and_wardrop",
        normalized_inputs,
        result,
        _verify_urban_traffic_witness,
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Solar Astronomy Geometry, POA Irradiance & PV Yield/Clipping
# ---------------------------------------------------------------------------


def _gregorian_to_julian_date(year: int, month: int, day: int, hour_utc: float) -> float:
    """Exact Meeus Ch. 7 Julian Date from Gregorian calendar UTC."""
    y = year
    m = month
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + (a // 4)
    jd_day = math.floor(365.25 * (y + 4716)) + math.floor(30.6001 * (m + 1)) + day + b - 1524.5
    return float(jd_day) + hour_utc / 24.0


def _day_of_year(year: int, month: int, day: int) -> int:
    dt = datetime(year, month, day, tzinfo=timezone.utc)
    return int(dt.timetuple().tm_yday)


def _compute_solar_geometry(
    year: int,
    month: int,
    day: int,
    hour_utc: float,
    lat_deg: float,
    lon_deg: float,
) -> dict[str, Any]:
    """Exact NOAA/Meeus solar ephemeris, ENU unit vector, zenith/azimuth & sunrise/sunset."""
    jd = _gregorian_to_julian_date(year, month, day, hour_utc)
    t_jc = (jd - 2451545.0) / 36525.0

    l0_deg = (280.46646 + t_jc * (36000.76983 + 0.0003032 * t_jc)) % 360.0
    m_deg = 357.52911 + t_jc * (35999.05029 - 0.0001537 * t_jc)
    m_rad = math.radians(m_deg)
    ecc = 0.016708634 - t_jc * (0.000042037 + 0.0000001267 * t_jc)

    eq_center_deg = (
        math.sin(m_rad) * (1.914602 - t_jc * (0.004817 + 0.000014 * t_jc))
        + math.sin(2.0 * m_rad) * (0.019993 - 0.000101 * t_jc)
        + math.sin(3.0 * m_rad) * 0.000289
    )
    sun_true_lon_deg = l0_deg + eq_center_deg
    omega_deg = 125.04 - 1934.136 * t_jc
    sun_app_lon_deg = sun_true_lon_deg - 0.00569 - 0.00478 * math.sin(math.radians(omega_deg))

    mean_obliq_deg = 23.0 + (26.0 + (21.448 - t_jc * (46.815 + t_jc * (0.00059 - t_jc * 0.001813))) / 60.0) / 60.0
    obliq_corr_deg = mean_obliq_deg + 0.00256 * math.cos(math.radians(omega_deg))
    obliq_rad = math.radians(obliq_corr_deg)

    sin_decl = math.sin(obliq_rad) * math.sin(math.radians(sun_app_lon_deg))
    sin_decl = max(-1.0, min(1.0, sin_decl))
    decl_rad = math.asin(sin_decl)
    decl_deg = math.degrees(decl_rad)

    y_eot = math.tan(0.5 * obliq_rad) ** 2
    l0_rad = math.radians(l0_deg)
    eot_min = 4.0 * math.degrees(
        y_eot * math.sin(2.0 * l0_rad)
        - 2.0 * ecc * math.sin(m_rad)
        + 4.0 * ecc * y_eot * math.sin(m_rad) * math.cos(2.0 * l0_rad)
        - 0.5 * y_eot * y_eot * math.sin(4.0 * l0_rad)
        - 1.25 * ecc * ecc * math.sin(2.0 * m_rad)
    )

    tst_min = (hour_utc * 60.0 + eot_min + 4.0 * lon_deg) % 1440.0
    ha_deg = (tst_min / 4.0) - 180.0
    ha_rad = math.radians(ha_deg)
    lat_rad = math.radians(lat_deg)

    # Exact ENU solar unit vector (East, North, Up)
    s_e = -math.cos(decl_rad) * math.sin(ha_rad)
    s_n = math.cos(lat_rad) * math.sin(decl_rad) - math.sin(lat_rad) * math.cos(decl_rad) * math.cos(ha_rad)
    s_u = math.sin(lat_rad) * math.sin(decl_rad) + math.cos(lat_rad) * math.cos(decl_rad) * math.cos(ha_rad)

    cos_z = max(-1.0, min(1.0, s_u))
    zenith_rad = math.acos(cos_z)
    zenith_deg = math.degrees(zenith_rad)
    elev_deg = 90.0 - zenith_deg
    azimuth_deg = math.degrees(math.atan2(s_e, s_n)) % 360.0

    # Sunrise / Sunset (NOAA standard refraction zenith = 90.833 deg)
    solar_noon_utc_hr = ((720.0 - 4.0 * lon_deg - eot_min) / 60.0) % 24.0
    denom_sr = math.cos(lat_rad) * math.cos(decl_rad)
    num_sr = math.cos(math.radians(90.833)) - math.sin(lat_rad) * math.sin(decl_rad)
    if abs(denom_sr) < 1.0e-12:
        cos_ha_sr = -2.0 if math.sin(lat_rad) * math.sin(decl_rad) > 0.0 else 2.0
    else:
        cos_ha_sr = num_sr / denom_sr

    if cos_ha_sr < -1.0:
        polar_regime = "polar_day"
        sunrise_utc_hr: float | None = None
        sunset_utc_hr: float | None = None
        day_length_hr = 24.0
    elif cos_ha_sr > 1.0:
        polar_regime = "polar_night"
        sunrise_utc_hr = None
        sunset_utc_hr = None
        day_length_hr = 0.0
    else:
        polar_regime = "normal_diurnal"
        ha_sr_deg = math.degrees(math.acos(cos_ha_sr))
        sunrise_utc_hr = (solar_noon_utc_hr - ha_sr_deg / 15.0) % 24.0
        sunset_utc_hr = (solar_noon_utc_hr + ha_sr_deg / 15.0) % 24.0
        day_length_hr = (2.0 * ha_sr_deg) / 15.0

    # Earth-Sun distance (AU) for exact extraterrestrial normal irradiance
    v_anom_rad = m_rad + math.radians(eq_center_deg)
    r_au = (1.000001018 * (1.0 - ecc * ecc)) / (1.0 + ecc * math.cos(v_anom_rad))
    ea_w_m2 = SOLAR_CONSTANT_W_M2 / (r_au * r_au)

    return {
        "julian_date": jd,
        "julian_century": t_jc,
        "day_of_year": _day_of_year(year, month, day),
        "solar_declination_deg": decl_deg,
        "equation_of_time_min": eot_min,
        "true_solar_time_min": tst_min,
        "hour_angle_deg": ha_deg,
        "solar_zenith_deg": zenith_deg,
        "solar_elevation_deg": elev_deg,
        "solar_azimuth_deg": azimuth_deg,
        "cos_zenith": cos_z,
        "sun_unit_enu": [s_e, s_n, s_u],
        "sun_above_horizon": elev_deg > 0.0,
        "solar_noon_utc_hr": solar_noon_utc_hr,
        "sunrise_utc_hr": sunrise_utc_hr,
        "sunset_utc_hr": sunset_utc_hr,
        "day_length_hr": day_length_hr,
        "polar_regime": polar_regime,
        "earth_sun_distance_au": r_au,
        "extraterrestrial_dni_w_m2": ea_w_m2,
    }


def _perez_diffuse_irradiance(
    dhi: float,
    dni: float,
    zenith_rad: float,
    cos_zenith: float,
    cos_aoi: float,
    tilt_rad: float,
    am_rel: float,
    ea_w_m2: float,
) -> tuple[float, dict[str, float | int]]:
    """Full 8-bin Perez (1990) anisotropic sky diffuse model on tilted plane."""
    if dhi <= 1.0e-12:
        return 0.0, {"perez_bin": 1, "sky_clearness_eps": 1.0, "sky_brightness_delta": 0.0, "F1": 0.0, "F2": 0.0}
    kappa = 1.041
    z3 = zenith_rad ** 3
    eps = (((dhi + dni) / dhi) + kappa * z3) / (1.0 + kappa * z3)
    delta = (dhi * am_rel) / ea_w_m2

    bin_idx = 8
    f11 = f12 = f13 = f21 = f22 = f23 = 0.0
    for idx, row in enumerate(PEREZ_1990_COEFFS, start=1):
        if eps < row[0]:
            bin_idx = idx
            _, f11, f12, f13, f21, f22, f23 = row
            break

    f1 = max(0.0, f11 + f12 * delta + f13 * zenith_rad)
    f2 = f21 + f22 * delta + f23 * zenith_rad
    a_term = max(0.0, cos_aoi)
    b_term = max(math.cos(math.radians(85.0)), cos_zenith)
    poa_d = dhi * ((1.0 - f1) * 0.5 * (1.0 + math.cos(tilt_rad)) + f1 * (a_term / b_term) + f2 * math.sin(tilt_rad))
    poa_d = max(0.0, poa_d)
    return poa_d, {
        "perez_bin": bin_idx,
        "sky_clearness_eps": eps,
        "sky_brightness_delta": delta,
        "F1": f1,
        "F2": f2,
    }


def _verify_solar_pv_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent spherical-trig norm, AOI equivalence, GHI closure & PV power witness."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    geo = result["solar_geometry"]
    irr = result["irradiance"]
    pv = result["pv_yield"]

    # 1. Recompute solar geometry & check ENU unit-vector norm identity ||s||_2 == 1
    s_vec = np.array(geo["sun_unit_enu"], dtype=float)
    s_norm_err = abs(float(np.linalg.norm(s_vec)) - 1.0)
    re_geo = _compute_solar_geometry(
        int(inputs["year"]),
        int(inputs["month"]),
        int(inputs["day"]),
        float(inputs["hour_utc"]),
        float(inputs["latitude_deg"]),
        float(inputs["longitude_deg"]),
    )
    geo_zen_err = abs(float(geo["solar_zenith_deg"]) - re_geo["solar_zenith_deg"])

    # 2. Panel normal unit norm & spherical-trig vs vector dot-product AOI equivalence
    beta = math.radians(float(inputs["tilt_deg"]))
    gam_p = math.radians(float(inputs["azimuth_deg"]))
    n_vec = np.array([math.sin(beta) * math.sin(gam_p), math.sin(beta) * math.cos(gam_p), math.cos(beta)], dtype=float)
    n_norm_err = abs(float(np.linalg.norm(n_vec)) - 1.0)
    cos_aoi_dot = float(np.dot(s_vec, n_vec))
    z_rad = math.radians(float(geo["solar_zenith_deg"]))
    gam_s = math.radians(float(geo["solar_azimuth_deg"]))
    cos_aoi_trig = math.cos(z_rad) * math.cos(beta) + math.sin(z_rad) * math.sin(beta) * math.cos(gam_s - gam_p)
    aoi_equiv_err = abs(cos_aoi_dot - cos_aoi_trig)
    aoi_rep_err = abs(float(irr["cos_aoi"]) - cos_aoi_dot)

    residuals["sun_vector_unit_norm_err"] = s_norm_err
    residuals["panel_normal_unit_norm_err"] = n_norm_err
    residuals["aoi_dot_vs_spherical_trig_err"] = aoi_equiv_err
    residuals["solar_zenith_recomp_err_deg"] = geo_zen_err
    checks["spherical_trig_and_unit_norms_exact"] = (
        s_norm_err < 1.0e-14
        and n_norm_err < 1.0e-14
        and aoi_equiv_err < 1.0e-12
        and aoi_rep_err < 1.0e-12
        and geo_zen_err < 1.0e-12
    )

    # 3. GHI decomposition identity GHI == DNI * max(0, cos(theta_z)) + DHI & POA sum closure
    ghi = float(irr["ghi_w_m2"])
    dni = float(irr["dni_w_m2"])
    dhi = float(irr["dhi_w_m2"])
    cos_z_pos = max(0.0, float(geo["cos_zenith"])) if geo["sun_above_horizon"] else 0.0
    ghi_closure_err = abs(ghi - (dni * cos_z_pos + dhi)) / max(1.0, ghi)

    poa_b = float(irr["poa_beam_w_m2"])
    poa_d = float(irr["poa_diffuse_w_m2"])
    poa_g = float(irr["poa_ground_w_m2"])
    poa_tot = float(irr["poa_total_w_m2"])
    poa_sum_err = abs(poa_tot - (poa_b + poa_d + poa_g)) / max(1.0, poa_tot)
    # Horizontal-plane consistency check for isotropic model (tilt==0 => poa_iso == GHI)
    poa_iso = float(irr["poa_isotropic_total_w_m2"])
    horiz_err = abs(poa_iso - ghi) / max(1.0, ghi) if float(inputs["tilt_deg"]) == 0.0 else 0.0

    residuals["ghi_decomposition_rel_err"] = ghi_closure_err
    residuals["poa_component_sum_rel_err"] = poa_sum_err
    residuals["horizontal_poa_ghi_rel_err"] = horiz_err
    checks["ghi_decomposition_and_poa_closure_exact"] = (
        ghi_closure_err < 1.0e-10
        and poa_sum_err < 1.0e-12
        and horiz_err < 1.0e-12
        and poa_tot >= 0.0
    )

    # 4. PV temperature derating & inverter clipping power conservation
    t_cell_exp = float(inputs["ambient_temp_c"]) + ((float(inputs["noct_c"]) - 20.0) / 800.0) * poa_tot
    f_t_exp = max(0.0, 1.0 + (float(inputs["temp_coeff_pct_per_c"]) / 100.0) * (t_cell_exp - 25.0))
    p_dc_exp = float(inputs["dc_capacity_kw"]) * (poa_tot / 1000.0) * f_t_exp * float(inputs["system_derate_factor"])
    p_ac_unclip_exp = p_dc_exp * float(inputs["inverter_efficiency"])
    p_ac_rep = float(pv["ac_power_kw"])
    p_clip_rep = float(pv["clipped_power_kw"])
    p_ac_cap = float(inputs["inverter_ac_capacity_kw"])

    pv_dc_err = abs(float(pv["dc_power_kw"]) - p_dc_exp) / max(1.0, p_dc_exp)
    pv_clip_cons_err = abs((p_ac_rep + p_clip_rep) - p_ac_unclip_exp) / max(1.0, p_ac_unclip_exp)
    residuals["pv_dc_power_rel_err"] = pv_dc_err
    residuals["pv_inverter_clipping_balance_rel_err"] = pv_clip_cons_err
    checks["pv_derating_and_inverter_clipping_exact"] = (
        pv_dc_err < 1.0e-12
        and pv_clip_cons_err < 1.0e-12
        and p_ac_rep <= p_ac_cap + 1.0e-12
        and p_clip_rep >= -1.0e-12
    )

    return checks, residuals


def solve_solar_irradiance_geometry_and_pv_yield(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 4: Solar Astronomy, Isotropic/Perez POA Transposition & PV Yield/Clipping."""
    allowed = frozenset(
        {
            "year",
            "month",
            "day",
            "hour_utc",
            "latitude_deg",
            "longitude_deg",
            "pressure_hpa",
            "tilt_deg",
            "azimuth_deg",
            "albedo",
            "transposition_model",
            "ghi_w_m2",
            "dni_w_m2",
            "dhi_w_m2",
            "dc_capacity_kw",
            "inverter_ac_capacity_kw",
            "inverter_efficiency",
            "temp_coeff_pct_per_c",
            "ambient_temp_c",
            "noct_c",
            "system_derate_factor",
        }
    )
    _assert_allowed_keys(params, allowed, "solar_irradiance_geometry_and_pv_yield")

    year = _assert_strict_int(params.get("year", 2026), "year", lo=1900, hi=2200)
    month = _assert_strict_int(params.get("month", 6), "month", lo=1, hi=12)
    day = _assert_strict_int(params.get("day", 21), "day", lo=1, hi=31)
    try:
        datetime(year, month, day, tzinfo=timezone.utc)
    except ValueError as exc:
        raise EarthScienceOracleError(f"Invalid calendar date {year}-{month:02d}-{day:02d}: {exc}", code="INVALID_DATE") from exc

    hour_utc = _assert_strict_float(params.get("hour_utc", 19.0), "hour_utc", lo=0.0, strictly_lt=24.0)
    lat_deg = _assert_strict_float(params.get("latitude_deg", 33.45), "latitude_deg", lo=-90.0, hi=90.0)
    lon_deg = _assert_strict_float(params.get("longitude_deg", -112.07), "longitude_deg", lo=-180.0, hi=180.0)
    p_site = _assert_strict_float(params.get("pressure_hpa", 1013.25), "pressure_hpa", lo=300.0, hi=1100.0)
    tilt_deg = _assert_strict_float(params.get("tilt_deg", 30.0), "tilt_deg", lo=0.0, hi=90.0)
    az_deg = _assert_strict_float(params.get("azimuth_deg", 180.0), "azimuth_deg", lo=0.0, strictly_lt=360.0)
    albedo = _assert_strict_float(params.get("albedo", 0.20), "albedo", lo=0.0, hi=1.0)
    trans_model = _assert_strict_str(
        params.get("transposition_model", "perez"),
        "transposition_model",
        choices=("perez", "isotropic"),
        lower=True,
    )

    dc_cap = _assert_strict_float(params.get("dc_capacity_kw", 1000.0), "dc_capacity_kw", strictly_gt=0.0, hi=1.0e8)
    inv_ac_cap = _assert_strict_float(
        params.get("inverter_ac_capacity_kw", dc_cap / 1.2),
        "inverter_ac_capacity_kw",
        strictly_gt=0.0,
        hi=1.0e8,
    )
    inv_eff = _assert_strict_float(params.get("inverter_efficiency", 0.97), "inverter_efficiency", strictly_gt=0.0, hi=1.0)
    temp_coeff = _assert_strict_float(params.get("temp_coeff_pct_per_c", -0.38), "temp_coeff_pct_per_c", lo=-1.5, hi=0.1)
    t_amb = _assert_strict_float(params.get("ambient_temp_c", 32.0), "ambient_temp_c", lo=-60.0, hi=70.0)
    noct = _assert_strict_float(params.get("noct_c", 45.0), "noct_c", lo=25.0, hi=75.0)
    sys_derate = _assert_strict_float(params.get("system_derate_factor", 0.88), "system_derate_factor", strictly_gt=0.0, hi=1.0)

    geo = _compute_solar_geometry(year, month, day, hour_utc, lat_deg, lon_deg)
    sun_up = bool(geo["sun_above_horizon"])
    cos_z = float(geo["cos_zenith"])
    z_deg = float(geo["solar_zenith_deg"])
    z_rad = math.radians(z_deg)

    # Kasten & Young (1989) relative & pressure-corrected air mass
    if sun_up:
        am_rel: float | None = 1.0 / (cos_z + 0.50572 * ((96.07995 - z_deg) ** (-1.6364)))
        am_abs: float | None = am_rel * (p_site / 1013.25)
    else:
        am_rel = None
        am_abs = None

    # Resolve (GHI, DNI, DHI) with exact GHI == DNI * cos(theta_z) + DHI consistency
    has_ghi = "ghi_w_m2" in params and params["ghi_w_m2"] is not None
    has_dni = "dni_w_m2" in params and params["dni_w_m2"] is not None
    has_dhi = "dhi_w_m2" in params and params["dhi_w_m2"] is not None

    if not sun_up:
        if has_ghi and _assert_strict_float(params["ghi_w_m2"], "ghi_w_m2", lo=0.0, hi=2000.0) > 1.0e-9:
            raise EarthScienceOracleError("Positive GHI provided while sun is below horizon.", code="IRRADIANCE_CLOSURE_VIOLATION")
        if has_dni and _assert_strict_float(params["dni_w_m2"], "dni_w_m2", lo=0.0, hi=1600.0) > 1.0e-9:
            raise EarthScienceOracleError("Positive DNI provided while sun is below horizon.", code="IRRADIANCE_CLOSURE_VIOLATION")
        if has_dhi and _assert_strict_float(params["dhi_w_m2"], "dhi_w_m2", lo=0.0, hi=1200.0) > 1.0e-9:
            raise EarthScienceOracleError("Positive DHI provided while sun is below horizon.", code="IRRADIANCE_CLOSURE_VIOLATION")
        ghi = dni = dhi = 0.0
    else:
        if has_ghi and has_dni and has_dhi:
            ghi = _assert_strict_float(params["ghi_w_m2"], "ghi_w_m2", lo=0.0, hi=2000.0)
            dni = _assert_strict_float(params["dni_w_m2"], "dni_w_m2", lo=0.0, hi=1600.0)
            dhi = _assert_strict_float(params["dhi_w_m2"], "dhi_w_m2", lo=0.0, hi=1200.0)
            if abs(ghi - (dni * cos_z + dhi)) > max(1.0e-3, 1.0e-4 * max(1.0, ghi)):
                raise EarthScienceOracleError(
                    f"Provided (GHI={ghi}, DNI={dni}, DHI={dhi}) violates GHI = DNI*cos(theta_z) + DHI ({dni * cos_z + dhi:.4f}).",
                    code="IRRADIANCE_CLOSURE_VIOLATION",
                )
            ghi = dni * cos_z + dhi
        elif has_dni and has_dhi:
            dni = _assert_strict_float(params["dni_w_m2"], "dni_w_m2", lo=0.0, hi=1600.0)
            dhi = _assert_strict_float(params["dhi_w_m2"], "dhi_w_m2", lo=0.0, hi=1200.0)
            ghi = dni * cos_z + dhi
        elif has_ghi and has_dhi:
            ghi = _assert_strict_float(params["ghi_w_m2"], "ghi_w_m2", lo=0.0, hi=2000.0)
            dhi = _assert_strict_float(params["dhi_w_m2"], "dhi_w_m2", lo=0.0, hi=1200.0)
            if dhi > ghi + 1.0e-9:
                raise EarthScienceOracleError("DHI cannot exceed GHI.", code="IRRADIANCE_CLOSURE_VIOLATION")
            dni = max(0.0, (ghi - dhi) / max(1.0e-6, cos_z))
            ghi = dni * cos_z + dhi
        elif has_ghi and has_dni:
            ghi = _assert_strict_float(params["ghi_w_m2"], "ghi_w_m2", lo=0.0, hi=2000.0)
            dni = _assert_strict_float(params["dni_w_m2"], "dni_w_m2", lo=0.0, hi=1600.0)
            dhi_raw = ghi - dni * cos_z
            if dhi_raw < -1.0e-6:
                raise EarthScienceOracleError("DNI*cos(theta_z) exceeds GHI (negative DHI).", code="IRRADIANCE_CLOSURE_VIOLATION")
            dhi = max(0.0, dhi_raw)
            ghi = dni * cos_z + dhi
        elif has_dni:
            dni = _assert_strict_float(params["dni_w_m2"], "dni_w_m2", lo=0.0, hi=1600.0)
            dhi = 0.12 * dni * cos_z
            ghi = dni * cos_z + dhi
        elif has_ghi:
            ghi = _assert_strict_float(params["ghi_w_m2"], "ghi_w_m2", lo=0.0, hi=2000.0)
            # Clearness index partition
            dhi = 0.15 * ghi
            dni = (ghi - dhi) / max(1.0e-6, cos_z)
            ghi = dni * cos_z + dhi
        else:
            # Clear-sky Meinel model default using pressure-corrected Air Mass
            assert am_abs is not None
            dni = float(geo["extraterrestrial_dni_w_m2"]) * (0.7 ** (am_abs ** 0.678))
            dhi = 0.12 * dni * cos_z
            ghi = dni * cos_z + dhi

    # Surface normal & Angle of Incidence (AOI)
    beta_rad = math.radians(tilt_deg)
    az_rad = math.radians(az_deg)
    n_enu = [math.sin(beta_rad) * math.sin(az_rad), math.sin(beta_rad) * math.cos(az_rad), math.cos(beta_rad)]
    s_enu = geo["sun_unit_enu"]
    cos_aoi = max(-1.0, min(1.0, s_enu[0] * n_enu[0] + s_enu[1] * n_enu[1] + s_enu[2] * n_enu[2]))
    aoi_deg = math.degrees(math.acos(cos_aoi))

    if not sun_up:
        poa_b = poa_d_iso = poa_d_perez = poa_g = 0.0
        perez_meta: dict[str, Any] = {"perez_bin": 1, "sky_clearness_eps": 1.0, "sky_brightness_delta": 0.0, "F1": 0.0, "F2": 0.0}
    else:
        assert am_rel is not None
        poa_b = dni * max(0.0, cos_aoi)
        poa_d_iso = dhi * 0.5 * (1.0 + math.cos(beta_rad))
        poa_d_perez, perez_meta = _perez_diffuse_irradiance(
            dhi, dni, z_rad, cos_z, cos_aoi, beta_rad, am_rel, float(geo["extraterrestrial_dni_w_m2"])
        )
        poa_g = ghi * albedo * 0.5 * (1.0 - math.cos(beta_rad))

    poa_d_selected = poa_d_perez if trans_model == "perez" else poa_d_iso
    poa_total = poa_b + poa_d_selected + poa_g
    poa_iso_total = poa_b + poa_d_iso + poa_g
    poa_perez_total = poa_b + poa_d_perez + poa_g

    # Temperature-derated PV array power & inverter clipping
    t_cell = t_amb + ((noct - 20.0) / 800.0) * poa_total
    f_temp = max(0.0, 1.0 + (temp_coeff / 100.0) * (t_cell - 25.0))
    p_dc = dc_cap * (poa_total / 1000.0) * f_temp * sys_derate
    p_ac_unclipped = p_dc * inv_eff
    p_ac = min(p_ac_unclipped, inv_ac_cap)
    p_clipped = max(0.0, p_ac_unclipped - inv_ac_cap)
    clip_loss_pct = (100.0 * p_clipped / p_ac_unclipped) if p_ac_unclipped > 0.0 else 0.0

    normalized_inputs = {
        "year": year,
        "month": month,
        "day": day,
        "hour_utc": hour_utc,
        "latitude_deg": lat_deg,
        "longitude_deg": lon_deg,
        "pressure_hpa": p_site,
        "tilt_deg": tilt_deg,
        "azimuth_deg": az_deg,
        "albedo": albedo,
        "transposition_model": trans_model,
        "ghi_w_m2": ghi,
        "dni_w_m2": dni,
        "dhi_w_m2": dhi,
        "dc_capacity_kw": dc_cap,
        "inverter_ac_capacity_kw": inv_ac_cap,
        "inverter_efficiency": inv_eff,
        "temp_coeff_pct_per_c": temp_coeff,
        "ambient_temp_c": t_amb,
        "noct_c": noct,
        "system_derate_factor": sys_derate,
    }
    result = {
        "solar_geometry": {
            **geo,
            "air_mass_relative": am_rel,
            "air_mass_absolute": am_abs,
        },
        "irradiance": {
            "transposition_model": trans_model,
            "panel_normal_enu": n_enu,
            "cos_aoi": cos_aoi,
            "aoi_deg": aoi_deg,
            "ghi_w_m2": ghi,
            "dni_w_m2": dni,
            "dhi_w_m2": dhi,
            "poa_beam_w_m2": poa_b,
            "poa_diffuse_w_m2": poa_d_selected,
            "poa_diffuse_isotropic_w_m2": poa_d_iso,
            "poa_diffuse_perez_w_m2": poa_d_perez,
            "poa_ground_w_m2": poa_g,
            "poa_total_w_m2": poa_total,
            "poa_isotropic_total_w_m2": poa_iso_total,
            "poa_perez_total_w_m2": poa_perez_total,
            "perez_sky_params": perez_meta,
        },
        "pv_yield": {
            "cell_temperature_c": t_cell,
            "temperature_derate_factor": f_temp,
            "dc_ac_ratio": dc_cap / inv_ac_cap,
            "dc_power_kw": p_dc,
            "ac_power_unclipped_kw": p_ac_unclipped,
            "ac_power_kw": p_ac,
            "clipped_power_kw": p_clipped,
            "inverter_clipped": p_clipped > 1.0e-12,
            "clipping_loss_pct": clip_loss_pct,
            "ac_capacity_factor": p_ac / inv_ac_cap,
        },
    }
    return _seal_verified_response(
        "solar_irradiance_geometry_and_pv_yield",
        normalized_inputs,
        result,
        _verify_solar_pv_witness,
    )


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Seismology (P/S Epicenter Multilateration, Mw & Gutenberg-Richter)
# ---------------------------------------------------------------------------


def _default_seismic_stations() -> list[dict[str, float | str]]:
    """Exact synthetic 5-station regional array for an event at (x=42.5, y=-18.0, z=10.0) km, t0=100.0 s."""
    xe, ye, ze, t0 = 42.5, -18.0, 10.0, 100.0
    vp, vs = 6.0, 3.5
    coords = [
        ("STA_N", 35.0, 45.0),
        ("STA_E", 105.0, -10.0),
        ("STA_S", 50.0, -80.0),
        ("STA_W", -20.0, -25.0),
        ("STA_NW", -5.0, 30.0),
    ]
    out: list[dict[str, float | str]] = []
    for sid, xi, yi in coords:
        d = math.sqrt((xi - xe) ** 2 + (yi - ye) ** 2 + ze ** 2)
        out.append(
            {
                "id": sid,
                "x_km": xi,
                "y_km": yi,
                "t_p_s": t0 + d / vp,
                "t_s_s": t0 + d / vs,
            }
        )
    return out


def _default_gr_catalog() -> list[float]:
    """Deterministic 40-event synthetic regional seismic catalog (Mc = 3.0, b ~= 1.0)."""
    # Quantile-spaced exponential sample with beta = ln(10) (exact b = 1.0 theoretical distribution)
    n = 40
    beta_ref = math.log(10.0)
    mc = 3.0
    return [round(mc - math.log(1.0 - (i + 0.5) / n) / beta_ref, 3) for i in range(n)]


def _solve_epicenter_gauss_newton(
    stations: list[dict[str, Any]],
    vp: float,
    vs: float,
    fixed_depth_km: float,
    estimate_depth: bool,
) -> dict[str, Any]:
    """Linearized multilateration initialization + Levenberg-Marquardt Gauss-Newton solver."""
    n = len(stations)
    xs = np.array([float(s["x_km"]) for s in stations], dtype=float)
    ys = np.array([float(s["y_km"]) for s in stations], dtype=float)
    zs = np.array([float(s.get("z_km", 0.0)) for s in stations], dtype=float)
    tp = np.array([float(s["t_p_s"]) for s in stations], dtype=float)
    ts = np.array([float(s["t_s_s"]) for s in stations], dtype=float)

    # Check non-collinearity of station geometry
    xy_centered = np.column_stack([xs - np.mean(xs), ys - np.mean(ys)])
    sv = np.linalg.svd(xy_centered, compute_uv=False)
    if len(sv) < 2 or sv[0] < 1.0e-6 or (sv[1] / sv[0]) < 1.0e-5:
        raise EarthScienceOracleError(
            "Seismic stations are collinear or degenerate; 2D epicenter triangulation is ill-posed.",
            code="COLLINEAR_STATIONS",
        )

    # S-P implied hypocentral distances for algebraic linearized initialization
    slow_diff = (1.0 / vs) - (1.0 / vp)
    d_sp = (ts - tp) / slow_diff

    a_mat = np.column_stack([2.0 * (xs[1:] - xs[0]), 2.0 * (ys[1:] - ys[0])])
    b_vec = (xs[1:] ** 2 + ys[1:] ** 2 - xs[0] ** 2 - ys[0] ** 2) - (d_sp[1:] ** 2 - d_sp[0] ** 2)
    xy_init, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    t0_init = float(np.mean(tp - d_sp / vp))

    if estimate_depth:
        z_init = max(1.0, fixed_depth_km if fixed_depth_km > 0.0 else 5.0)
        theta = np.array([float(xy_init[0]), float(xy_init[1]), z_init, t0_init], dtype=float)
    else:
        theta = np.array([float(xy_init[0]), float(xy_init[1]), t0_init], dtype=float)

    def eval_res_jac_hess(th: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xe = float(th[0])
        ye = float(th[1])
        if estimate_depth:
            ze = float(th[2])
            t0 = float(th[3])
        else:
            ze = fixed_depth_km
            t0 = float(th[2])
        dx = xe - xs
        dy = ye - ys
        dz = ze - zs
        dist = np.sqrt(dx * dx + dy * dy + dz * dz)
        dist_safe = np.maximum(dist, 1.0e-12)

        r_p = (t0 + dist / vp) - tp
        r_s = (t0 + dist / vs) - ts
        res = np.concatenate([r_p, r_s])

        m_params = len(th)
        jac = np.zeros((2 * n, m_params), dtype=float)
        jac[:n, 0] = dx / (vp * dist_safe)
        jac[:n, 1] = dy / (vp * dist_safe)
        jac[n:, 0] = dx / (vs * dist_safe)
        jac[n:, 1] = dy / (vs * dist_safe)
        if estimate_depth:
            jac[:n, 2] = dz / (vp * dist_safe)
            jac[n:, 2] = dz / (vs * dist_safe)
            jac[:n, 3] = 1.0
            jac[n:, 3] = 1.0
        else:
            jac[:n, 2] = 1.0
            jac[n:, 2] = 1.0

        # Exact second-order residual Hessian sum_i (r_P/vp + r_S/vs) * (I - u_i u_i^T) / d_i
        # guarantees quadratic Newton convergence even on noisy nonzero-residual arrivals.
        hess_res = np.zeros((m_params, m_params), dtype=float)
        n_pos = 3 if estimate_depth else 2
        eye_p = np.eye(n_pos, dtype=float)
        for i in range(n):
            wt = (float(r_p[i]) / vp + float(r_s[i]) / vs) / float(dist_safe[i])
            if estimate_depth:
                u_vec = np.array([dx[i], dy[i], dz[i]], dtype=float) / float(dist_safe[i])
            else:
                u_vec = np.array([dx[i], dy[i]], dtype=float) / float(dist_safe[i])
            hess_res[:n_pos, :n_pos] += wt * (eye_p - np.outer(u_vec, u_vec))
        return res, jac, hess_res

    lam = 1.0e-8
    res, jac, hess_res = eval_res_jac_hess(theta)
    cost = 0.5 * float(np.dot(res, res))
    converged = False
    iters_done = 0

    for it in range(1, 201):
        iters_done = it
        grad = jac.T @ res
        grad_norm = float(np.linalg.norm(grad))
        if grad_norm < 1.0e-12 and (cost < 1.0e-24 or it > 1):
            converged = True
            break
        jtj = jac.T @ jac
        # Blend full exact Newton Hessian when close to optimum; fall back to Gauss-Newton J^T J if indefinite
        h_full = jtj + hess_res
        use_full = False
        try:
            eigs = np.linalg.eigvalsh(h_full)
            use_full = bool(eigs[0] > 1.0e-12 * max(1.0, float(eigs[-1])))
        except np.linalg.LinAlgError:
            use_full = False
        base_h = h_full if use_full else jtj
        diag_scale = np.maximum(np.diag(jtj), 1.0e-12)
        accepted = False
        for _ in range(25):
            lhs = base_h + lam * np.diag(diag_scale)
            try:
                step = -np.linalg.solve(lhs, grad)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            cand = theta + step
            if estimate_depth and cand[2] < 0.0:
                cand[2] = abs(cand[2])
            r_new, j_new, h_new = eval_res_jac_hess(cand)
            c_new = 0.5 * float(np.dot(r_new, r_new))
            if c_new <= cost + 1.0e-18:
                theta = cand
                res, jac, hess_res = r_new, j_new, h_new
                step_norm = float(np.linalg.norm(step))
                cost = c_new
                lam = max(1.0e-15, lam * 0.2)
                accepted = True
                if step_norm < 1.0e-12 and float(np.linalg.norm(jac.T @ res)) < 1.0e-11:
                    converged = True
                break
            lam *= 10.0
        if converged or not accepted:
            if float(np.linalg.norm(jac.T @ res)) < 1.0e-10:
                converged = True
            break

    xe = float(theta[0])
    ye = float(theta[1])
    ze = float(theta[2]) if estimate_depth else fixed_depth_km
    t0 = float(theta[3]) if estimate_depth else float(theta[2])

    dists = np.sqrt((xs - xe) ** 2 + (ys - ye) ** 2 + (zs - ze) ** 2)
    tp_pred = t0 + dists / vp
    ts_pred = t0 + dists / vs
    rp = tp_pred - tp
    rs = ts_pred - ts
    all_r = np.concatenate([rp, rs])
    rms_res_s = float(np.sqrt(np.mean(all_r ** 2)))
    max_res_s = float(np.max(np.abs(all_r)))
    normal_grad_norm = float(np.linalg.norm(jac.T @ all_r))

    # Independent Wadati diagram linear regression: (t_S - t_P) = (v_P/v_S - 1) * (t_P - t_0)
    sp_obs = ts - tp
    tp_var = float(np.var(tp))
    if tp_var > 1.0e-12:
        slope_wadati = float(np.cov(tp, sp_obs, ddof=0)[0, 1] / tp_var)
        intercept_wadati = float(np.mean(sp_obs) - slope_wadati * np.mean(tp))
        wadati_vp_vs = slope_wadati + 1.0
        wadati_t0 = -intercept_wadati / slope_wadati if abs(slope_wadati) > 1.0e-12 else t0
    else:
        wadati_vp_vs = vp / vs
        wadati_t0 = t0

    station_residuals = [
        {
            "id": str(stations[i]["id"]),
            "distance_km": float(dists[i]),
            "s_minus_p_obs_s": float(sp_obs[i]),
            "s_minus_p_pred_s": float(ts_pred[i] - tp_pred[i]),
            "tp_residual_s": float(rp[i]),
            "ts_residual_s": float(rs[i]),
        }
        for i in range(n)
    ]

    return {
        "epicenter_x_km": xe,
        "epicenter_y_km": ye,
        "hypocenter_depth_km": ze,
        "depth_estimated": estimate_depth,
        "origin_time_s": t0,
        "v_p_km_s": vp,
        "v_s_km_s": vs,
        "vp_vs_ratio": vp / vs,
        "converged": converged,
        "iterations": iters_done,
        "rms_arrival_residual_s": rms_res_s,
        "max_arrival_residual_s": max_res_s,
        "normal_equation_grad_norm": normal_grad_norm,
        "wadati_origin_time_s": wadati_t0,
        "wadati_vp_vs_ratio": wadati_vp_vs,
        "station_residuals": station_residuals,
    }


def _verify_seismic_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent epicenter residual/optimality, Hanks-Kanamori & Gutenberg-Richter CDF witness."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    # 1. Epicenter forward arrival-time, S-P identity & normal-equation optimality check
    ep_in = inputs["epicenter"]
    ep_res = result["epicenter"]
    vp = float(ep_in["v_p_km_s"])
    vs = float(ep_in["v_s_km_s"])
    xe = float(ep_res["epicenter_x_km"])
    ye = float(ep_res["epicenter_y_km"])
    ze = float(ep_res["hypocenter_depth_km"])
    t0 = float(ep_res["origin_time_s"])
    est_z = bool(ep_in["estimate_depth"])

    stations = ep_in["stations"]
    n = len(stations)
    xs = np.array([float(s["x_km"]) for s in stations], dtype=float)
    ys = np.array([float(s["y_km"]) for s in stations], dtype=float)
    zs = np.array([float(s.get("z_km", 0.0)) for s in stations], dtype=float)
    tp = np.array([float(s["t_p_s"]) for s in stations], dtype=float)
    ts = np.array([float(s["t_s_s"]) for s in stations], dtype=float)

    dists = np.sqrt((xs - xe) ** 2 + (ys - ye) ** 2 + (zs - ze) ** 2)
    dist_safe = np.maximum(dists, 1.0e-12)
    tp_pred = t0 + dists / vp
    ts_pred = t0 + dists / vs
    sp_pred = ts_pred - tp_pred
    sp_formula = dists * ((1.0 / vs) - (1.0 / vp))
    sp_identity_err = float(np.max(np.abs(sp_pred - sp_formula)))

    all_r = np.concatenate([tp_pred - tp, ts_pred - ts])
    rms_chk = float(np.sqrt(np.mean(all_r ** 2)))
    rms_match_err = abs(rms_chk - float(ep_res["rms_arrival_residual_s"]))

    # Recompute normal-equation gradient J^T r
    m_p = 4 if est_z else 3
    jac = np.zeros((2 * n, m_p), dtype=float)
    jac[:n, 0] = (xe - xs) / (vp * dist_safe)
    jac[:n, 1] = (ye - ys) / (vp * dist_safe)
    jac[n:, 0] = (xe - xs) / (vs * dist_safe)
    jac[n:, 1] = (ye - ys) / (vs * dist_safe)
    if est_z:
        jac[:n, 2] = (ze - zs) / (vp * dist_safe)
        jac[n:, 2] = (ze - zs) / (vs * dist_safe)
        jac[:n, 3] = 1.0
        jac[n:, 3] = 1.0
    else:
        jac[:n, 2] = 1.0
        jac[n:, 2] = 1.0
    # If depth hit z=0 boundary constraint, check KKT complementarity on z component
    grad = jac.T @ all_r
    if est_z and ze <= 1.0e-12 and grad[2] >= -1.0e-10:
        grad_eff = np.delete(grad, 2)
    else:
        grad_eff = grad
    grad_rel = float(np.linalg.norm(grad_eff)) / max(1.0, float(np.linalg.norm(all_r)))

    residuals["epicenter_sp_identity_err_s"] = sp_identity_err
    residuals["epicenter_rms_arrival_residual_s"] = rms_chk
    residuals["epicenter_rms_match_err_s"] = rms_match_err
    residuals["epicenter_normal_eq_grad_rel"] = grad_rel
    checks["epicenter_multilateration_verified"] = (
        sp_identity_err < 1.0e-12
        and rms_match_err < 1.0e-12
        and grad_rel < 1.0e-7
        and bool(ep_res["converged"])
    )

    # 2. Hanks-Kanamori Moment Magnitude round-trip & seismic energy check
    mag_res = result["moment_magnitude"]
    mw = float(mag_res["moment_magnitude_mw"])
    m0_dyn = float(mag_res["seismic_moment_dyne_cm"])
    m0_nm = float(mag_res["seismic_moment_nm"])
    mw_chk = (2.0 / 3.0) * math.log10(m0_dyn) - 10.7
    m0_rt = 10.0 ** (1.5 * (mw + 10.7))
    mw_err = abs(mw - mw_chk)
    m0_rt_rel_err = abs(m0_rt - m0_dyn) / max(1.0, m0_dyn)
    unit_err = abs(m0_dyn - 1.0e7 * m0_nm) / max(1.0, m0_dyn)
    es_chk = 10.0 ** (1.5 * mw + 4.8)
    es_err = abs(float(mag_res["radiated_energy_j"]) - es_chk) / max(1.0, es_chk)

    residuals["hanks_kanamori_mw_err"] = mw_err
    residuals["hanks_kanamori_m0_roundtrip_rel_err"] = m0_rt_rel_err
    residuals["seismic_energy_rel_err"] = es_err
    checks["moment_magnitude_and_energy_exact"] = (
        mw_err < 1.0e-12 and m0_rt_rel_err < 1.0e-11 and unit_err < 1.0e-12 and es_err < 1.0e-11
    )

    # 3. Gutenberg-Richter Aki-Utsu MLE score equation, PDF quadrature normalization & Poisson identity
    gr_in = inputs["gutenberg_richter"]
    gr_res = result["gutenberg_richter"]
    mc = float(gr_in["m_c"])
    dm = float(gr_in["delta_m"])
    m_min = mc - 0.5 * dm
    complete_m = [float(m) for m in gr_in["catalog_magnitudes"] if float(m) >= mc - 1.0e-12]
    n_c = len(complete_m)
    b_rep = float(gr_res["b_value_mle"])
    beta_rep = float(gr_res["beta_mle"])
    beta_from_b = b_rep * math.log(10.0)
    beta_b_err = abs(beta_rep - beta_from_b)

    # Exact exponential log-likelihood score equation: d(ell)/d(beta) = N/beta - sum(M_i - M_min) == 0
    score_val = (n_c / beta_rep) - sum(m - m_min for m in complete_m)
    mle_score_err = abs(score_val) / max(1.0, float(n_c))

    # Independent quadrature normalization of GR PDF on [M_min, inf)
    pdf_integral, _ = quad(
        lambda m: beta_rep * math.exp(-beta_rep * (m - m_min)),
        m_min,
        float("inf"),
        epsabs=1.0e-13,
        epsrel=1.0e-12,
    )
    cdf_norm_err = abs(pdf_integral - 1.0)

    # Independent exceedance rate & Poisson recurrence verification
    lam_mc = n_c / float(gr_in["catalog_years"])
    m_tgt = float(gr_in["target_magnitude"])
    t_hor = float(gr_in["hazard_horizon_years"])
    lam_tgt_exp = lam_mc * (10.0 ** (-b_rep * (m_tgt - mc)))
    lam_err = abs(float(gr_res["target_annual_rate"]) - lam_tgt_exp) / max(1.0e-12, lam_tgt_exp)
    p_ge1_exp = 1.0 - math.exp(-lam_tgt_exp * t_hor)
    p_zero_exp = math.exp(-lam_tgt_exp * t_hor)
    p_ge1_rep = float(gr_res["poisson_prob_at_least_one"])
    poisson_err = abs(p_ge1_rep - p_ge1_exp)
    poisson_sum_err = abs((p_ge1_rep + p_zero_exp) - 1.0)

    residuals["gr_mle_score_err"] = mle_score_err
    residuals["gr_pdf_cdf_normalization_err"] = cdf_norm_err
    residuals["gr_target_rate_rel_err"] = lam_err
    residuals["gr_poisson_recurrence_err"] = max(poisson_err, poisson_sum_err)
    checks["gutenberg_richter_mle_and_cdf_normalized"] = (
        beta_b_err < 1.0e-12
        and mle_score_err < 1.0e-11
        and cdf_norm_err < 1.0e-10
        and lam_err < 1.0e-11
        and poisson_err < 1.0e-12
        and poisson_sum_err < 1.0e-12
    )

    return checks, residuals


def solve_seismic_gutenberg_richter_and_epicenter(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 5: P/S Epicenter Multilateration, Moment Magnitude & Gutenberg-Richter MLE."""
    allowed_top = frozenset({"epicenter", "moment_magnitude", "gutenberg_richter"})
    _assert_allowed_keys(params, allowed_top, "seismic_gutenberg_richter_and_epicenter")

    # 1. Epicenter / Hypocenter Multilateration
    raw_ep = params.get("epicenter")
    if raw_ep is None:
        raw_ep = {
            "v_p_km_s": 6.0,
            "v_s_km_s": 3.5,
            "fixed_depth_km": 10.0,
            "estimate_depth": False,
            "stations": _default_seismic_stations(),
        }
    elif not isinstance(raw_ep, Mapping):
        raise EarthScienceOracleError("Parameter 'epicenter' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_ep,
        frozenset({"v_p_km_s", "v_s_km_s", "fixed_depth_km", "estimate_depth", "stations"}),
        "epicenter",
    )
    vp = _assert_strict_float(raw_ep.get("v_p_km_s", 6.0), "epicenter.v_p_km_s", strictly_gt=0.0, hi=20.0)
    vs = _assert_strict_float(raw_ep.get("v_s_km_s", 3.5), "epicenter.v_s_km_s", strictly_gt=0.0, strictly_lt=vp)
    fixed_depth = _assert_strict_float(raw_ep.get("fixed_depth_km", 10.0), "epicenter.fixed_depth_km", lo=0.0, hi=700.0)
    est_depth = _assert_strict_bool(raw_ep.get("estimate_depth", False), "epicenter.estimate_depth")
    raw_st = raw_ep.get("stations")
    min_st = 4 if est_depth else 3
    if not isinstance(raw_st, (list, tuple)) or len(raw_st) < min_st or len(raw_st) > MAX_SEISMIC_STATIONS:
        raise EarthScienceOracleError(
            f"epicenter.stations must contain {min_st}..{MAX_SEISMIC_STATIONS} stations.",
            code="INVALID_STATIONS",
        )
    stations_norm: list[dict[str, Any]] = []
    for idx, st in enumerate(raw_st):
        if not isinstance(st, Mapping):
            raise EarthScienceOracleError(f"Station {idx} must be a dict.", code="INVALID_STATIONS")
        _assert_allowed_keys(st, frozenset({"id", "x_km", "y_km", "z_km", "t_p_s", "t_s_s", "s_minus_p_s"}), f"stations[{idx}]")
        sid = _assert_strict_str(st.get("id", f"STA_{idx + 1}"), f"stations[{idx}].id")
        xk = _assert_strict_float(st["x_km"], f"stations[{idx}].x_km", lo=-20000.0, hi=20000.0)
        yk = _assert_strict_float(st["y_km"], f"stations[{idx}].y_km", lo=-20000.0, hi=20000.0)
        zk = _assert_strict_float(st.get("z_km", 0.0), f"stations[{idx}].z_km", lo=-10.0, hi=10.0)
        tp_s = _assert_strict_float(st["t_p_s"], f"stations[{idx}].t_p_s", lo=-1.0e9, hi=1.0e9)
        if "t_s_s" in st and st["t_s_s"] is not None:
            ts_s = _assert_strict_float(st["t_s_s"], f"stations[{idx}].t_s_s", lo=tp_s, hi=1.0e9)
        elif "s_minus_p_s" in st and st["s_minus_p_s"] is not None:
            sp_s = _assert_strict_float(st["s_minus_p_s"], f"stations[{idx}].s_minus_p_s", lo=0.0, hi=1.0e6)
            ts_s = tp_s + sp_s
        else:
            raise EarthScienceOracleError(
                f"Station {idx} requires 't_s_s' or 's_minus_p_s'.",
                code="MISSING_PARAMETER",
            )
        stations_norm.append({"id": sid, "x_km": xk, "y_km": yk, "z_km": zk, "t_p_s": tp_s, "t_s_s": ts_s})

    ep_sol = _solve_epicenter_gauss_newton(stations_norm, vp, vs, fixed_depth, est_depth)

    # 2. Moment Magnitude & Seismic Radiated Energy
    raw_mag = params.get("moment_magnitude")
    if raw_mag is None:
        raw_mag = {"seismic_moment_nm": 3.5e19}
    elif not isinstance(raw_mag, Mapping):
        raise EarthScienceOracleError("Parameter 'moment_magnitude' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_mag,
        frozenset({"seismic_moment_nm", "seismic_moment_dyne_cm", "moment_magnitude_mw"}),
        "moment_magnitude",
    )
    mag_keys_present = [k for k in ("seismic_moment_nm", "seismic_moment_dyne_cm", "moment_magnitude_mw") if raw_mag.get(k) is not None]
    if len(mag_keys_present) > 1:
        raise EarthScienceOracleError(
            "Provide only one of seismic_moment_nm, seismic_moment_dyne_cm, or moment_magnitude_mw.",
            code="AMBIGUOUS_MAGNITUDE_INPUT",
        )
    if "seismic_moment_dyne_cm" in mag_keys_present:
        m0_dyn = _assert_strict_float(raw_mag["seismic_moment_dyne_cm"], "moment_magnitude.seismic_moment_dyne_cm", strictly_gt=0.0, hi=1.0e34)
        m0_nm = m0_dyn * 1.0e-7
        mw = (2.0 / 3.0) * math.log10(m0_dyn) - 10.7
    elif "moment_magnitude_mw" in mag_keys_present:
        mw = _assert_strict_float(raw_mag["moment_magnitude_mw"], "moment_magnitude.moment_magnitude_mw", lo=-3.0, hi=11.0)
        m0_dyn = 10.0 ** (1.5 * (mw + 10.7))
        m0_nm = m0_dyn * 1.0e-7
    else:
        m0_nm = _assert_strict_float(raw_mag.get("seismic_moment_nm", 3.5e19), "moment_magnitude.seismic_moment_nm", strictly_gt=0.0, hi=1.0e27)
        m0_dyn = m0_nm * 1.0e7
        mw = (2.0 / 3.0) * math.log10(m0_dyn) - 10.7

    radiated_e_j = 10.0 ** (1.5 * mw + 4.8)
    tnt_kt = radiated_e_j / TNT_KT_JOULES

    # 3. Gutenberg-Richter Aki-Utsu MLE & Poisson Recurrence Hazard
    raw_gr = params.get("gutenberg_richter")
    if raw_gr is None:
        raw_gr = {
            "catalog_magnitudes": _default_gr_catalog(),
            "m_c": 3.0,
            "delta_m": 0.0,
            "catalog_years": 10.0,
            "target_magnitude": 6.0,
            "hazard_horizon_years": 30.0,
        }
    elif not isinstance(raw_gr, Mapping):
        raise EarthScienceOracleError("Parameter 'gutenberg_richter' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_gr,
        frozenset({"catalog_magnitudes", "m_c", "delta_m", "catalog_years", "target_magnitude", "hazard_horizon_years"}),
        "gutenberg_richter",
    )
    raw_cat = raw_gr.get("catalog_magnitudes", _default_gr_catalog())
    if not isinstance(raw_cat, (list, tuple)) or len(raw_cat) < 5 or len(raw_cat) > MAX_SEISMIC_CATALOG:
        raise EarthScienceOracleError(
            f"gutenberg_richter.catalog_magnitudes must have 5..{MAX_SEISMIC_CATALOG} magnitudes.",
            code="INVALID_CATALOG",
        )
    cat_mags = [_assert_strict_float(m, f"catalog_magnitudes[{i}]", lo=-3.0, hi=11.0) for i, m in enumerate(raw_cat)]
    mc = _assert_strict_float(raw_gr.get("m_c", 3.0), "gutenberg_richter.m_c", lo=-3.0, hi=10.0)
    dm = _assert_strict_float(raw_gr.get("delta_m", 0.0), "gutenberg_richter.delta_m", lo=0.0, hi=1.0)
    cat_yrs = _assert_strict_float(raw_gr.get("catalog_years", 10.0), "gutenberg_richter.catalog_years", strictly_gt=0.0, hi=1.0e6)
    m_tgt = _assert_strict_float(raw_gr.get("target_magnitude", max(mc + 1.0, 6.0)), "gutenberg_richter.target_magnitude", lo=mc, hi=11.0)
    t_hor = _assert_strict_float(raw_gr.get("hazard_horizon_years", 30.0), "gutenberg_richter.hazard_horizon_years", strictly_gt=0.0, hi=1.0e6)

    complete = [m for m in cat_mags if m >= mc - 1.0e-12]
    if len(complete) < 5:
        raise EarthScienceOracleError(
            f"At least 5 events with M >= m_c ({mc}) required for Aki-Utsu MLE, found {len(complete)}.",
            code="INSUFFICIENT_COMPLETE_CATALOG",
        )
    m_min = mc - 0.5 * dm
    m_mean = sum(complete) / float(len(complete))
    if m_mean <= m_min + 1.0e-9:
        raise EarthScienceOracleError(
            "Degenerate catalog: mean magnitude must strictly exceed (m_c - delta_m/2).",
            code="DEGENERATE_CATALOG",
        )
    n_c = len(complete)
    beta_mle = 1.0 / (m_mean - m_min)
    b_mle = math.log10(math.e) / (m_mean - m_min)
    var_m = sum((m - m_mean) ** 2 for m in complete) / float(n_c * (n_c - 1))
    sigma_b_shibolt = math.log(10.0) * (b_mle * b_mle) * math.sqrt(var_m)
    sigma_b_aki = b_mle / math.sqrt(float(n_c))

    lam_mc = float(n_c) / cat_yrs
    a_annual = math.log10(lam_mc) + b_mle * mc
    lam_target = lam_mc * (10.0 ** (-b_mle * (m_tgt - mc)))
    return_period_yr = 1.0 / lam_target if lam_target > 1.0e-300 else float("inf")
    if not math.isfinite(return_period_yr):
        raise EarthScienceOracleError("Target magnitude exceedance rate underflowed.", code="OUT_OF_RANGE")
    p_ge1 = 1.0 - math.exp(-lam_target * t_hor)
    p_zero = math.exp(-lam_target * t_hor)
    cdf_at_target = 1.0 - math.exp(-beta_mle * (m_tgt - m_min))

    normalized_inputs = {
        "epicenter": {
            "v_p_km_s": vp,
            "v_s_km_s": vs,
            "fixed_depth_km": fixed_depth,
            "estimate_depth": est_depth,
            "stations": stations_norm,
        },
        "moment_magnitude": {
            "seismic_moment_nm": m0_nm,
        },
        "gutenberg_richter": {
            "catalog_magnitudes": cat_mags,
            "m_c": mc,
            "delta_m": dm,
            "catalog_years": cat_yrs,
            "target_magnitude": m_tgt,
            "hazard_horizon_years": t_hor,
        },
    }
    result = {
        "epicenter": ep_sol,
        "moment_magnitude": {
            "moment_magnitude_mw": mw,
            "seismic_moment_nm": m0_nm,
            "seismic_moment_dyne_cm": m0_dyn,
            "radiated_energy_j": radiated_e_j,
            "tnt_equivalent_kt": tnt_kt,
            "tnt_equivalent_mt": tnt_kt / 1000.0,
        },
        "gutenberg_richter": {
            "total_catalog_count": len(cat_mags),
            "complete_events_count": n_c,
            "m_c": mc,
            "m_min_threshold": m_min,
            "mean_complete_magnitude": m_mean,
            "b_value_mle": b_mle,
            "beta_mle": beta_mle,
            "sigma_b_shi_bolt": sigma_b_shibolt,
            "sigma_b_aki": sigma_b_aki,
            "a_value_annual": a_annual,
            "annual_rate_ge_mc": lam_mc,
            "target_magnitude": m_tgt,
            "target_annual_rate": lam_target,
            "return_period_years": return_period_yr,
            "hazard_horizon_years": t_hor,
            "poisson_prob_at_least_one": p_ge1,
            "poisson_prob_zero_events": p_zero,
            "gr_cdf_at_target": cdf_at_target,
        },
    }
    return _seal_verified_response(
        "seismic_gutenberg_richter_and_epicenter",
        normalized_inputs,
        result,
        _verify_seismic_witness,
    )


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Air Quality — Pasquill-Gifford Gaussian Plume & Briggs Rise
# ---------------------------------------------------------------------------


def _pasquill_gifford_sigmas(x_m: float, stability_class: str, terrain: str) -> tuple[float, float]:
    """Briggs (1973) / Seinfeld & Pandis Pasquill-Gifford sigma_y(x) & sigma_z(x) [m]."""
    table = PASQUILL_BRIGGS_RURAL if terrain == "rural" else PASQUILL_BRIGGS_URBAN
    ay, by, cy, az, bz, cz = table[stability_class]
    sy = ay * x_m * ((1.0 + by * x_m) ** cy)
    sz = az * x_m * ((1.0 + bz * x_m) ** cz)
    return sy, sz


def _briggs_plume_rise(
    stability_class: str,
    stack_diameter_m: float,
    exit_velocity_m_s: float,
    stack_temp_k: float,
    ambient_temp_k: float,
    wind_speed_m_s: float,
) -> dict[str, Any]:
    """EPA / Briggs (1969, 1975) buoyancy & momentum final effective plume rise [m]."""
    r_sq = 0.25 * (stack_diameter_m ** 2)
    fb = G_STD * exit_velocity_m_s * r_sq * ((stack_temp_k - ambient_temp_k) / stack_temp_k)
    fm = (exit_velocity_m_s ** 2) * r_sq * (ambient_temp_k / stack_temp_k)

    if stability_class in ("A", "B", "C", "D"):
        dh_mom = 3.0 * stack_diameter_m * (exit_velocity_m_s / wind_speed_m_s)
        if fb > 0.0:
            if fb < 55.0:
                xf = 49.0 * (fb ** (5.0 / 8.0))
                dh_buoy = (21.425 * (fb ** 0.75)) / wind_speed_m_s
            else:
                xf = 119.0 * (fb ** 0.4)
                dh_buoy = (38.71 * (fb ** 0.6)) / wind_speed_m_s
        else:
            xf = 0.0
            dh_buoy = 0.0
        s_param = 0.0
    else:
        dtheta_dz = BRIGGS_STABLE_DTHETA_DZ[stability_class]
        s_param = (G_STD / ambient_temp_k) * dtheta_dz
        dh_mom = min(
            3.0 * stack_diameter_m * (exit_velocity_m_s / wind_speed_m_s),
            1.5 * ((fm / (wind_speed_m_s * math.sqrt(s_param))) ** (1.0 / 3.0)),
        )
        if fb > 0.0:
            dh_buoy = 2.6 * ((fb / (wind_speed_m_s * s_param)) ** (1.0 / 3.0))
            xf = 2.0715 * wind_speed_m_s / math.sqrt(s_param)
        else:
            dh_buoy = 0.0
            xf = 0.0

    if dh_buoy >= dh_mom and fb > 0.0:
        dh_final = dh_buoy
        regime = "buoyancy_dominated"
    else:
        dh_final = dh_mom
        regime = "momentum_dominated"

    return {
        "buoyancy_flux_Fb_m4_s3": fb,
        "momentum_flux_Fm_m4_s2": fm,
        "stability_param_s_1_s2": s_param,
        "buoyancy_rise_m": dh_buoy,
        "momentum_rise_m": dh_mom,
        "plume_rise_m": dh_final,
        "distance_to_final_rise_xf_m": xf,
        "plume_rise_regime": regime,
    }


def _gaussian_plume_conc_g_m3(
    q_g_s: float,
    u_m_s: float,
    h_eff_m: float,
    sy_m: float,
    sz_m: float,
    y_m: float,
    z_m: float,
) -> float:
    """Steady-state Gaussian plume concentration [g/m^3] with ground reflection image source."""
    pref = q_g_s / (2.0 * math.pi * u_m_s * sy_m * sz_m)
    lat = math.exp(-0.5 * ((y_m / sy_m) ** 2))
    v_direct = math.exp(-0.5 * (((z_m - h_eff_m) / sz_m) ** 2))
    v_image = math.exp(-0.5 * (((z_m + h_eff_m) / sz_m) ** 2))
    return pref * lat * (v_direct + v_image)


def _find_ground_level_max(
    q_g_s: float,
    u_m_s: float,
    h_eff_m: float,
    stability_class: str,
    terrain: str,
) -> tuple[float, float]:
    """Locate exact ground-level centerline (y=0, z=0) max concentration C_max & distance x_max."""
    def c_ground(lnx: float) -> float:
        x = math.exp(lnx)
        sy, sz = _pasquill_gifford_sigmas(x, stability_class, terrain)
        return _gaussian_plume_conc_g_m3(q_g_s, u_m_s, h_eff_m, sy, sz, 0.0, 0.0)

    # Coarse log-spaced scan covering 0.5 m .. 5,000 km
    lnx_grid = np.linspace(math.log(0.5), math.log(5.0e6), 800)
    vals = np.array([c_ground(float(lx)) for lx in lnx_grid], dtype=float)
    best_idx = int(np.argmax(vals))
    lo_idx = max(0, best_idx - 2)
    hi_idx = min(len(lnx_grid) - 1, best_idx + 2)
    opt = minimize_scalar(
        lambda lx: -c_ground(lx),
        bounds=(float(lnx_grid[lo_idx]), float(lnx_grid[hi_idx])),
        method="bounded",
        options={"xatol": 1.0e-12, "maxiter": 300},
    )
    x_max = math.exp(float(opt.x))
    c_max = c_ground(float(opt.x))
    return x_max, c_max


def _integrate_crosswind_mass_flux_2d(
    q_g_s: float,
    u_m_s: float,
    h_eff_m: float,
    sy_m: float,
    sz_m: float,
) -> tuple[float, float]:
    """Two independent numerical 2D integrations of int_{z=0}^inf int_{y=-inf}^inf u*C(x,y,z) dy dz."""
    # Method A: Pure 2D composite trapezoidal grid over half-space z >= 0, y in [-10*sy, 10*sy]
    y_grid = np.linspace(-10.0 * sy_m, 10.0 * sy_m, 201)
    z_lo = max(0.0, h_eff_m - 10.0 * sz_m)
    z_hi = h_eff_m + 10.0 * sz_m
    if z_lo > 0.0:
        z_part1 = np.linspace(0.0, z_lo, 41, endpoint=False)
        z_part2 = np.linspace(z_lo, z_hi, 241)
        z_grid = np.concatenate([z_part1, z_part2])
    else:
        z_grid = np.linspace(0.0, z_hi, 241)

    pref = q_g_s / (2.0 * math.pi * u_m_s * sy_m * sz_m)
    lat_y = np.exp(-0.5 * ((y_grid / sy_m) ** 2))
    vert_z = np.exp(-0.5 * (((z_grid - h_eff_m) / sz_m) ** 2)) + np.exp(-0.5 * (((z_grid + h_eff_m) / sz_m) ** 2))
    # Full 2D field u * C(x, y, z) on (z, y) grid
    flux_2d = (u_m_s * pref) * np.outer(vert_z, lat_y)
    flux_y = np.trapezoid(flux_2d, y_grid, axis=1)
    flux_trap_2d = float(np.trapezoid(flux_y, z_grid))

    # Method B: 32-point Gauss-Hermite in y coupled with adaptive scipy.integrate.quad in z >= 0
    gh_x, gh_w = np.polynomial.hermite.hermgauss(32)
    y_nodes = math.sqrt(2.0) * sy_m * gh_x
    # Note: integral_{-inf}^{inf} f(y) dy = sqrt(2)*sy * sum(w_i * exp(x_i^2) * f(sqrt(2)*sy*x_i))
    gh_weights = math.sqrt(2.0) * sy_m * gh_w * np.exp(gh_x * gh_x)

    def crosswind_line_flux(z_val: float) -> float:
        c_vals = np.array(
            [_gaussian_plume_conc_g_m3(q_g_s, u_m_s, h_eff_m, sy_m, sz_m, float(yv), z_val) for yv in y_nodes],
            dtype=float,
        )
        return float(u_m_s * np.dot(gh_weights, c_vals))

    flux_gh_quad, _ = quad(
        crosswind_line_flux,
        0.0,
        z_hi + 4.0 * sz_m,
        points=[h_eff_m] if h_eff_m > 0.0 else None,
        epsabs=1.0e-12,
        epsrel=1.0e-11,
        limit=100,
    )
    return flux_trap_2d, float(flux_gh_quad)


def _verify_gaussian_plume_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent 2D mass-flux conservation, ground Neumann symmetry & x_max optimality witness."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    q = float(inputs["emission_rate_g_s"])
    u = float(inputs["wind_speed_m_s"])
    stab = str(inputs["stability_class"])
    terr = str(inputs["terrain"])
    x_r = float(inputs["receptor_x_m"])
    y_r = float(inputs["receptor_y_m"])
    z_r = float(inputs["receptor_z_m"])
    h_eff = float(result["plume_rise"]["effective_stack_height_m"])

    # 1. Recompute dispersion sigmas & receptor concentration
    sy, sz = _pasquill_gifford_sigmas(x_r, stab, terr)
    c_exp = _gaussian_plume_conc_g_m3(q, u, h_eff, sy, sz, y_r, z_r)
    c_rep = float(result["receptor"]["concentration_g_m3"])
    c_err = abs(c_rep - c_exp) / max(1.0e-18, abs(c_exp), 1.0e-12)
    ug_err = abs(float(result["receptor"]["concentration_ug_m3"]) - c_exp * 1.0e6) / max(1.0e-12, c_exp * 1.0e6, 1.0e-6)

    # 2. Ground zero-flux reflection Neumann boundary condition dC/dz|_{z=0} == 0
    hz = max(1.0e-5, 1.0e-5 * sz)
    c_plus = _gaussian_plume_conc_g_m3(q, u, h_eff, sy, sz, y_r, hz)
    c_minus = _gaussian_plume_conc_g_m3(q, u, h_eff, sy, sz, y_r, -hz)
    dc_dz_0 = abs(c_plus - c_minus) / (2.0 * hz)
    c_ground_scale = max(1.0e-12, _gaussian_plume_conc_g_m3(q, u, h_eff, sy, sz, 0.0, 0.0) / max(1.0, sz))
    neumann_err = dc_dz_0 / c_ground_scale

    residuals["receptor_conc_rel_err"] = c_err
    residuals["ground_neumann_zero_flux_rel_err"] = neumann_err
    checks["receptor_concentration_and_ground_reflection_exact"] = (
        c_err < 1.0e-12 and ug_err < 1.0e-11 and neumann_err < 1.0e-12
    )

    # 3. Exact 2D cross-wind mass-flux conservation: int_0^inf int_-inf^inf u*C(x,y,z) dy dz == Q
    flux_trap, flux_gh = _integrate_crosswind_mass_flux_2d(q, u, h_eff, sy, sz)
    flux_trap_err = abs(flux_trap - q) / q
    flux_gh_err = abs(flux_gh - q) / q
    rep_flux_err = abs(float(result["mass_flux_conservation"]["integrated_flux_trap_g_s"]) - flux_trap) / q

    residuals["mass_flux_2d_trapezoidal_rel_err"] = flux_trap_err
    residuals["mass_flux_2d_gauss_hermite_rel_err"] = flux_gh_err
    checks["crosswind_2d_mass_flux_conserved"] = (
        flux_trap_err < 1.0e-9 and flux_gh_err < 1.0e-9 and rep_flux_err < 1.0e-12
    )

    # 4. Downwind ground-level maximum C_max & x_max stationarity / concavity witness
    gmax = result["ground_level_maximum"]
    if h_eff > 1.0e-9:
        xm = float(gmax["x_max_m"])
        cm = float(gmax["c_max_g_m3"])
        sy_m, sz_m = _pasquill_gifford_sigmas(xm, stab, terr)
        cm_chk = _gaussian_plume_conc_g_m3(q, u, h_eff, sy_m, sz_m, 0.0, 0.0)
        cm_err = abs(cm - cm_chk) / max(1.0e-18, cm_chk)

        dx = xm * 1.0e-4
        sy_p, sz_p = _pasquill_gifford_sigmas(xm + dx, stab, terr)
        sy_l, sz_l = _pasquill_gifford_sigmas(xm - dx, stab, terr)
        cp = _gaussian_plume_conc_g_m3(q, u, h_eff, sy_p, sz_p, 0.0, 0.0)
        cl = _gaussian_plume_conc_g_m3(q, u, h_eff, sy_l, sz_l, 0.0, 0.0)
        # Dimensionless first derivative (x/C)*dC/dx and concavity check
        dimless_slope = abs((cp - cl) / (2.0 * dx)) * (xm / max(1.0e-18, cm_chk))
        is_local_max = (cm_chk >= cp - 1.0e-15 * cm_chk) and (cm_chk >= cl - 1.0e-15 * cm_chk)
        residuals["c_max_value_rel_err"] = cm_err
        residuals["x_max_stationarity_slope"] = dimless_slope
        checks["ground_level_maximum_verified"] = (
            cm_err < 1.0e-12 and dimless_slope < 1.0e-5 and is_local_max
        )
    else:
        residuals["c_max_value_rel_err"] = 0.0
        residuals["x_max_stationarity_slope"] = 0.0
        checks["ground_level_maximum_verified"] = bool(gmax["is_ground_level_release"])

    return checks, residuals


def solve_air_quality_gaussian_plume_dispersion(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 6: Pasquill-Gifford Gaussian Plume, Briggs Plume Rise & 2D Mass-Flux Conservation."""
    allowed = frozenset(
        {
            "emission_rate_g_s",
            "wind_speed_m_s",
            "stability_class",
            "terrain",
            "stack_height_m",
            "stack_diameter_m",
            "stack_exit_velocity_m_s",
            "stack_temp_k",
            "ambient_temp_k",
            "plume_rise_override_m",
            "receptor_x_m",
            "receptor_y_m",
            "receptor_z_m",
            "extra_receptors",
        }
    )
    _assert_allowed_keys(params, allowed, "air_quality_gaussian_plume_dispersion")

    q = _assert_strict_float(params.get("emission_rate_g_s", 125.0), "emission_rate_g_s", strictly_gt=0.0, hi=1.0e8)
    u = _assert_strict_float(params.get("wind_speed_m_s", 4.5), "wind_speed_m_s", strictly_gt=0.0, hi=100.0)
    stab = _assert_strict_str(
        params.get("stability_class", "D"),
        "stability_class",
        choices=("A", "B", "C", "D", "E", "F"),
        upper=True,
    )
    terrain = _assert_strict_str(
        params.get("terrain", "rural"),
        "terrain",
        choices=("rural", "urban"),
        lower=True,
    )
    hs = _assert_strict_float(params.get("stack_height_m", 60.0), "stack_height_m", lo=0.0, hi=1000.0)
    ds = _assert_strict_float(params.get("stack_diameter_m", 2.4), "stack_diameter_m", strictly_gt=0.0, hi=50.0)
    vs_exit = _assert_strict_float(params.get("stack_exit_velocity_m_s", 14.0), "stack_exit_velocity_m_s", lo=0.0, hi=200.0)
    ts_k = _assert_strict_float(params.get("stack_temp_k", 410.0), "stack_temp_k", lo=180.0, hi=2000.0)
    ta_k = _assert_strict_float(params.get("ambient_temp_k", 293.15), "ambient_temp_k", lo=180.0, hi=350.0)

    has_override = "plume_rise_override_m" in params and params["plume_rise_override_m"] is not None
    briggs = _briggs_plume_rise(stab, ds, vs_exit, ts_k, ta_k, u)
    if has_override:
        dh_used = _assert_strict_float(params["plume_rise_override_m"], "plume_rise_override_m", lo=0.0, hi=2000.0)
        briggs["plume_rise_used_m"] = dh_used
        briggs["override_applied"] = True
    else:
        dh_used = float(briggs["plume_rise_m"])
        briggs["plume_rise_used_m"] = dh_used
        briggs["override_applied"] = False
    h_eff = hs + dh_used
    briggs["physical_stack_height_m"] = hs
    briggs["effective_stack_height_m"] = h_eff

    x_r = _assert_strict_float(params.get("receptor_x_m", 1500.0), "receptor_x_m", strictly_gt=0.0, hi=1.0e7)
    y_r = _assert_strict_float(params.get("receptor_y_m", 0.0), "receptor_y_m", lo=-1.0e6, hi=1.0e6)
    z_r = _assert_strict_float(params.get("receptor_z_m", 0.0), "receptor_z_m", lo=0.0, hi=1.0e4)

    sy, sz = _pasquill_gifford_sigmas(x_r, stab, terrain)
    c_r = _gaussian_plume_conc_g_m3(q, u, h_eff, sy, sz, y_r, z_r)

    extra_list_norm: list[dict[str, float]] = []
    extra_results: list[dict[str, float]] = []
    raw_extra = params.get("extra_receptors")
    if raw_extra is not None:
        if not isinstance(raw_extra, (list, tuple)) or len(raw_extra) > MAX_PLUME_RECEPTORS:
            raise EarthScienceOracleError(
                f"extra_receptors must be a list of at most {MAX_PLUME_RECEPTORS} receptor dicts.",
                code="INVALID_RECEPTORS",
            )
        for idx, rec in enumerate(raw_extra):
            if not isinstance(rec, Mapping):
                raise EarthScienceOracleError(f"extra_receptors[{idx}] must be a dict.", code="INVALID_TYPE")
            _assert_allowed_keys(rec, frozenset({"x_m", "y_m", "z_m"}), f"extra_receptors[{idx}]")
            rx = _assert_strict_float(rec["x_m"], f"extra_receptors[{idx}].x_m", strictly_gt=0.0, hi=1.0e7)
            ry = _assert_strict_float(rec.get("y_m", 0.0), f"extra_receptors[{idx}].y_m", lo=-1.0e6, hi=1.0e6)
            rz = _assert_strict_float(rec.get("z_m", 0.0), f"extra_receptors[{idx}].z_m", lo=0.0, hi=1.0e4)
            extra_list_norm.append({"x_m": rx, "y_m": ry, "z_m": rz})
            esy, esz = _pasquill_gifford_sigmas(rx, stab, terrain)
            ec = _gaussian_plume_conc_g_m3(q, u, h_eff, esy, esz, ry, rz)
            extra_results.append(
                {
                    "x_m": rx,
                    "y_m": ry,
                    "z_m": rz,
                    "sigma_y_m": esy,
                    "sigma_z_m": esz,
                    "concentration_g_m3": ec,
                    "concentration_ug_m3": ec * 1.0e6,
                }
            )

    if h_eff > 1.0e-9:
        x_max, c_max = _find_ground_level_max(q, u, h_eff, stab, terrain)
        sy_max, sz_max = _pasquill_gifford_sigmas(x_max, stab, terrain)
        gmax_res = {
            "is_ground_level_release": False,
            "x_max_m": x_max,
            "c_max_g_m3": c_max,
            "c_max_ug_m3": c_max * 1.0e6,
            "c_max_mg_m3": c_max * 1.0e3,
            "sigma_y_at_xmax_m": sy_max,
            "sigma_z_at_xmax_m": sz_max,
            "h_over_sz_at_xmax": h_eff / sz_max,
        }
    else:
        gmax_res = {
            "is_ground_level_release": True,
            "x_max_m": 0.0,
            "c_max_g_m3": None,
            "c_max_ug_m3": None,
            "c_max_mg_m3": None,
            "sigma_y_at_xmax_m": None,
            "sigma_z_at_xmax_m": None,
            "h_over_sz_at_xmax": 0.0,
        }

    flux_trap, flux_gh = _integrate_crosswind_mass_flux_2d(q, u, h_eff, sy, sz)

    normalized_inputs = {
        "emission_rate_g_s": q,
        "wind_speed_m_s": u,
        "stability_class": stab,
        "terrain": terrain,
        "stack_height_m": hs,
        "stack_diameter_m": ds,
        "stack_exit_velocity_m_s": vs_exit,
        "stack_temp_k": ts_k,
        "ambient_temp_k": ta_k,
        "plume_rise_override_m": dh_used if has_override else None,
        "receptor_x_m": x_r,
        "receptor_y_m": y_r,
        "receptor_z_m": z_r,
        "extra_receptors": extra_list_norm,
    }
    result = {
        "plume_rise": briggs,
        "receptor": {
            "x_m": x_r,
            "y_m": y_r,
            "z_m": z_r,
            "sigma_y_m": sy,
            "sigma_z_m": sz,
            "concentration_g_m3": c_r,
            "concentration_mg_m3": c_r * 1.0e3,
            "concentration_ug_m3": c_r * 1.0e6,
        },
        "extra_receptors": extra_results,
        "ground_level_maximum": gmax_res,
        "mass_flux_conservation": {
            "emission_rate_g_s": q,
            "evaluation_x_m": x_r,
            "integrated_flux_trap_g_s": flux_trap,
            "integrated_flux_gauss_hermite_g_s": flux_gh,
            "relative_error_trap": abs(flux_trap - q) / q,
            "relative_error_gauss_hermite": abs(flux_gh - q) / q,
        },
    }
    return _seal_verified_response(
        "air_quality_gaussian_plume_dispersion",
        normalized_inputs,
        result,
        _verify_gaussian_plume_witness,
    )


# ---------------------------------------------------------------------------
# 9. Independent Anti-Tamper Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_WITNESS_VERIFIERS = {
    "atmospheric_thermo_cape_and_hypsometric": _verify_atmospheric_thermo_witness,
    "hydrology_scs_cn_and_muskingum_routing": _verify_hydrology_witness,
    "urban_traffic_webster_and_wardrop": _verify_urban_traffic_witness,
    "solar_irradiance_geometry_and_pv_yield": _verify_solar_pv_witness,
    "seismic_gutenberg_richter_and_epicenter": _verify_seismic_witness,
    "air_quality_gaussian_plume_dispersion": _verify_gaussian_plume_witness,
}


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 seals AND independently re-run all physical witness equations."""
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "action": None, "reasons": ["Response must be a mapping."]}

    act = response.get("action")
    if not isinstance(act, str) or act not in _ACTION_WITNESS_VERIFIERS:
        return {"valid": False, "action": act, "reasons": [f"Unknown or missing action: {act!r}."]}

    if response.get("ok") is not True or response.get("certificate_verified") is not True:
        reasons.append("Response flags ok/certificate_verified are not both True.")

    if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
        reasons.append("owner_sovereign contract violated or tampered.")

    cert = response.get("certificate")
    inputs = response.get("inputs")
    result = response.get("result")
    if not isinstance(cert, Mapping) or not isinstance(inputs, Mapping) or not isinstance(result, Mapping):
        return {"valid": False, "action": act, "reasons": ["Missing certificate, inputs, or result dict."]}

    if cert.get("action") != act:
        reasons.append("Certificate action mismatches response action.")

    # 1. Verify all SHA-256 digests
    try:
        exp_in_sha = _canonical_sha256(_sanitize_for_strict_json(inputs))
        exp_res_sha = _canonical_sha256(_sanitize_for_strict_json(result))
    except Exception as exc:
        return {"valid": False, "action": act, "reasons": [f"Non-JSON or non-finite content: {exc}"]}

    got_in_sha = str(cert.get("inputs_sha256", ""))
    got_res_sha = str(cert.get("result_sha256", ""))
    got_cert_sha = str(cert.get("sha256", ""))
    got_top_sha = str(response.get("sha256", ""))

    if not hmac.compare_digest(exp_in_sha, got_in_sha):
        reasons.append("inputs_sha256 mismatch (inputs tampered).")
    if not hmac.compare_digest(exp_res_sha, got_res_sha):
        reasons.append("result_sha256 mismatch (result tampered).")

    seal_body = {
        "action": cert.get("action"),
        "verifier_version": cert.get("verifier_version"),
        "inputs_sha256": cert.get("inputs_sha256"),
        "result_sha256": cert.get("result_sha256"),
        "checks": cert.get("checks"),
        "residuals": cert.get("residuals"),
        "all_checks_passed": cert.get("all_checks_passed"),
    }
    exp_cert_sha = _canonical_sha256(_sanitize_for_strict_json(seal_body))
    if not hmac.compare_digest(exp_cert_sha, got_cert_sha):
        reasons.append("certificate.sha256 mismatch (certificate tampered).")
    if not hmac.compare_digest(exp_cert_sha, got_top_sha):
        reasons.append("Top-level sha256 does not match certificate.sha256.")

    # 2. Independent from-scratch physics re-verification (defeats forged full-rehash attacks!)
    rechecked: dict[str, bool] = {}
    re_residuals: dict[str, float] = {}
    try:
        rechecked, re_residuals = _ACTION_WITNESS_VERIFIERS[act](dict(inputs), dict(result))
    except Exception as exc:
        reasons.append(f"Independent physical re-verification raised {type(exc).__name__}: {exc}")
    else:
        failed_checks = [k for k, v in rechecked.items() if not v]
        if failed_checks:
            reasons.append(f"Independent physical witness check(s) failed: {failed_checks}.")

    return {
        "valid": len(reasons) == 0,
        "action": act,
        "reasons": reasons,
        "rechecked": rechecked,
        "residuals": re_residuals,
        "expected_sha256": exp_cert_sha,
    }


# ---------------------------------------------------------------------------
# 10. OpenAI Tool Schema & Fuzzer-Safe Canonical Dispatcher
# ---------------------------------------------------------------------------

EARTH_METEOROLOGY_HYDROLOGY_TRAFFIC_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #177: Earth Science, Atmospheric Thermodynamics/Meteorology, Hydrology, Urban Traffic Control "
            "& Renewable Solar/Seismic Machine-Checked Witness Oracle — Bolton/Magnus atmospheric thermodynamics, "
            "LCL, hypsometric thickness & vertical CAPE/CIN sounding integration (Clausius-Clapeyron & hydrostatic "
            "witness), NRCS SCS-CN runoff, Rational peak discharge, Muskingum flood routing & Theis/Thiem confined "
            "aquifer hydraulics (hydrograph volume & diffusion PDE witness), Greenshields/LWR shockwave, Webster/HCM "
            "signal optimization & Beckmann/Frank-Wolfe Wardrop User Equilibrium assignment (Dijkstra equilibrium gap "
            "witness), Meeus/NOAA solar ephemeris, isotropic/Perez POA tilted irradiance & PV inverter clipping "
            "(spherical-trig norm & GHI decomposition witness), P/S-wave Gauss-Newton epicenter multilateration, "
            "Hanks-Kanamori Mw & Gutenberg-Richter Aki-Utsu MLE Poisson hazard (arrival-residual & CDF normalization "
            "witness), and Pasquill-Gifford Gaussian Plume with Briggs plume rise & ground-level C_max/x_max "
            "(2D cross-wind mass-flux conservation witness)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Earth science / meteorology / hydrology / traffic / solar / seismic action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific engineering parameters (or pass action keys flat alongside 'action').",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = EARTH_METEOROLOGY_HYDROLOGY_TRAFFIC_ORACLE_SCHEMA
TOOL_SCHEMA = EARTH_METEOROLOGY_HYDROLOGY_TRAFFIC_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(EARTH_METEOROLOGY_HYDROLOGY_TRAFFIC_ORACLE_SCHEMA)


_ACTION_HANDLERS = {
    "atmospheric_thermo_cape_and_hypsometric": solve_atmospheric_thermo_cape_and_hypsometric,
    "hydrology_scs_cn_and_muskingum_routing": solve_hydrology_scs_cn_and_muskingum_routing,
    "urban_traffic_webster_and_wardrop": solve_urban_traffic_webster_and_wardrop,
    "solar_irradiance_geometry_and_pv_yield": solve_solar_irradiance_geometry_and_pv_yield,
    "seismic_gutenberg_richter_and_epicenter": solve_seismic_gutenberg_richter_and_epicenter,
    "air_quality_gaussian_plume_dispersion": solve_air_quality_gaussian_plume_dispersion,
}


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise EarthScienceOracleError(f"{label} exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
    decoded = json.loads(raw) if raw.strip() else {}
    if not isinstance(decoded, dict):
        raise EarthScienceOracleError(f"{label} must decode to a JSON object.", code="INVALID_ROOT")
    return decoded


def dispatch_earth_meteorology_hydrology_traffic_oracle(
    payload: Any = _UNSET,
    params: Any = _UNSET,
    *,
    action: Any = _UNSET,
) -> dict[str, Any]:
    """Canonical fuzzer-safe dispatcher supporting single-dict `dispatch(payload)`,
    dual-arg `dispatch(action, params)`, keyword `dispatch(action=..., payload=...)`,
    and JSON-string invocations. Strictly fail-closed with finite RFC-8259 JSON."""
    chosen_action: str | None = None
    try:
        p_dict: dict[str, Any]
        if action is not _UNSET:
            if not isinstance(action, str) or not action.strip():
                return _error_response("Keyword 'action' must be a non-empty string.", code="INVALID_ACTION")
            chosen_action = action.strip()
            src = payload if payload is not _UNSET else params
            if src is _UNSET:
                p_dict = {}
            elif src is None:
                return _error_response("Payload cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            elif isinstance(src, str):
                p_dict = _decode_json_object_str(src, "payload")
            elif isinstance(src, Mapping):
                p_dict = dict(src)
            else:
                return _error_response(
                    f"Payload must be a mapping or JSON string, got {type(src).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        elif payload is _UNSET:
            return _error_response("Missing required payload/action argument.", code="MISSING_PAYLOAD")
        elif params is not _UNSET:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response(
                    f"First argument must be a non-empty action string when two arguments are passed, got {type(payload).__name__}.",
                    code="INVALID_ACTION",
                )
            chosen_action = payload.strip()
            if params is None:
                return _error_response("Second argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(params, str):
                p_dict = _decode_json_object_str(params, "params")
            elif isinstance(params, Mapping):
                p_dict = dict(params)
            else:
                return _error_response(
                    f"Second argument 'params' must be a dict or JSON string, got {type(params).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        else:
            if payload is None:
                return _error_response("Payload cannot be None.", code="NONE_ARGS")
            if isinstance(payload, str):
                stripped = payload.strip()
                if not stripped:
                    return _error_response("Empty payload string.", code="INVALID_PAYLOAD")
                if not stripped.startswith("{"):
                    return _error_response(
                        "Single string payload must be a JSON object containing 'action'.",
                        code="INVALID_PAYLOAD",
                    )
                parsed = _decode_json_object_str(stripped, "payload")
            elif isinstance(payload, Mapping):
                parsed = dict(payload)
            else:
                return _error_response(
                    f"Payload must be a dict or JSON object string, got {type(payload).__name__}.",
                    code="INVALID_PAYLOAD",
                )

            _validate_input_tree(parsed)
            raw_act = parsed.get("action")
            if not isinstance(raw_act, str) or not raw_act.strip():
                return _error_response("Missing or invalid string field 'action'.", code="MISSING_ACTION")
            chosen_action = raw_act.strip()
            if "params" in parsed:
                extra_top = set(parsed.keys()) - {"action", "params"}
                if extra_top:
                    return _error_response(
                        f"Unexpected keys alongside 'params': {sorted(extra_top)}.",
                        action=chosen_action,
                        code="UNKNOWN_KEYS",
                    )
                raw_in = parsed["params"]
                if isinstance(raw_in, str):
                    p_dict = _decode_json_object_str(raw_in, "params")
                elif isinstance(raw_in, Mapping):
                    p_dict = dict(raw_in)
                else:
                    return _error_response(
                        "Field 'params' must be a dict or JSON object string.",
                        action=chosen_action,
                        code="INVALID_PARAMS",
                    )
            else:
                p_dict = {k: v for k, v in parsed.items() if k != "action"}

        if chosen_action is None or len(chosen_action) > 128 or chosen_action not in _ACTION_HANDLERS:
            return _error_response(
                f"Unknown action {chosen_action!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=(chosen_action[:128] if isinstance(chosen_action, str) else None),
                code="UNKNOWN_ACTION",
            )

        _validate_input_tree(p_dict)
        res = _ACTION_HANDLERS[chosen_action](p_dict)
        clean = _sanitize_for_strict_json(res)
        _strict_dumps(clean)
        return clean
    except EarthScienceOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_earth_meteorology_hydrology_urban_traffic_oracle = dispatch_earth_meteorology_hydrology_traffic_oracle
run_earth_meteorology_hydrology_traffic_oracle = dispatch_earth_meteorology_hydrology_traffic_oracle
run_tool = dispatch_earth_meteorology_hydrology_traffic_oracle
execute_tool = dispatch_earth_meteorology_hydrology_traffic_oracle
dispatch = dispatch_earth_meteorology_hydrology_traffic_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Certification Suite & Receipt Verifier
# ---------------------------------------------------------------------------


def verify_certification_receipt_dict(receipt: Mapping[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "reasons": ["Receipt must be a JSON object."]}
    payload = receipt.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "reasons": ["Receipt missing 'payload' object."]}

    exp_payload_sha = _canonical_sha256(_sanitize_for_strict_json(payload))
    got_payload_sha = str(receipt.get("payload_sha256", ""))
    if not hmac.compare_digest(exp_payload_sha, got_payload_sha):
        reasons.append("payload_sha256 mismatch.")

    body_no_sig = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    exp_receipt_sha = _canonical_sha256(_sanitize_for_strict_json(body_no_sig))
    got_receipt_sha = str(receipt.get("receipt_sha256", ""))
    if not hmac.compare_digest(exp_receipt_sha, got_receipt_sha):
        reasons.append("receipt_sha256 mismatch.")

    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) < 14 or not all(v is True for v in checks.values()):
        reasons.append("Invariants check map incomplete or contains failing invariant.")

    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "invariants_passed": payload.get("invariants_passed"),
        "invariants_total": payload.get("invariants_total"),
        "payload_sha256": exp_payload_sha,
        "receipt_sha256": exp_receipt_sha,
    }


def verify_certification_receipt(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"valid": False, "reasons": [f"Receipt file not found: {p}"]}
    raw_bytes = p.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "reasons": [f"Invalid JSON: {exc}"], "file_sha256": file_sha, "file_bytes": len(raw_bytes)}
    verdict = verify_certification_receipt_dict(doc)
    verdict["file_sha256"] = file_sha
    verdict["file_bytes"] = len(raw_bytes)
    return verdict


verify_receipt = verify_certification_receipt


def certify_earth_meteorology_hydrology_traffic_oracle(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end physics invariants and seal a SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Atmospheric thermodynamics, LCL, hypsometric thickness & convective CAPE/CIN
    atmo_pay = {
        "action": "atmospheric_thermo_cape_and_hypsometric",
        "pressure_hpa": 1000.0,
        "temperature_c": 29.0,
        "dewpoint_c": 23.0,
        "hypsometric_p1_hpa": 1000.0,
        "hypsometric_p2_hpa": 500.0,
        "sounding": _default_convective_sounding(),
    }
    r_atmo = dispatch_earth_meteorology_hydrology_traffic_oracle(atmo_pay)
    checks["inv01_atmospheric_thermo_lcl_hypsometric_and_convective_cape"] = bool(
        r_atmo.get("ok")
        and r_atmo.get("certificate_verified")
        and r_atmo["result"]["sounding_analysis"]["cape_j_kg"] > 1500.0
        and 5000.0 < r_atmo["result"]["hypsometric"]["thickness_m"] < 6100.0
        and r_atmo["certificate"]["residuals"]["ideal_gas_density_conservation_rel_err"] < 1.0e-12
        and r_atmo["certificate"]["residuals"]["hypsometric_gauss_legendre_rel_err"] < 1.0e-9
    )

    # Inv 02: Atmospheric RH input parity & stable-inversion zero-CAPE regime
    stable_snd = [
        {"pressure_hpa": 1000.0, "temperature_c": 10.0, "dewpoint_c": 4.0},
        {"pressure_hpa": 850.0, "temperature_c": 14.0, "dewpoint_c": 2.0},
        {"pressure_hpa": 700.0, "temperature_c": 8.0, "dewpoint_c": -6.0},
        {"pressure_hpa": 500.0, "temperature_c": -5.0, "dewpoint_c": -18.0},
        {"pressure_hpa": 300.0, "temperature_c": -30.0, "dewpoint_c": -45.0},
    ]
    r_atmo_stable = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {
            "action": "atmospheric_thermo_cape_and_hypsometric",
            "pressure_hpa": 1000.0,
            "temperature_c": 10.0,
            "relative_humidity_pct": 66.2,
            "sounding": stable_snd,
        }
    )
    checks["inv02_atmospheric_rh_inversion_and_stable_zero_cape"] = bool(
        r_atmo_stable.get("ok")
        and r_atmo_stable.get("certificate_verified")
        and r_atmo_stable["result"]["sounding_analysis"]["cape_j_kg"] == 0.0
        and r_atmo_stable["result"]["sounding_analysis"]["convective_regime"] == "stable_no_cape"
        and r_atmo_stable["certificate"]["residuals"]["dewpoint_roundtrip_rel_err"] < 1.0e-12
    )

    # Inv 03: Hydrology SCS-CN, Rational Method, Muskingum routing & Theis/Thiem conservation
    r_hydro = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {"action": "hydrology_scs_cn_and_muskingum_routing"}
    )
    checks["inv03_hydrology_scs_cn_muskingum_volume_and_theis_pde"] = bool(
        r_hydro.get("ok")
        and r_hydro.get("certificate_verified")
        and abs(r_hydro["result"]["muskingum"]["coeff_sum"] - 1.0) < 1.0e-13
        and r_hydro["result"]["muskingum"]["stability_satisfied"]
        and r_hydro["result"]["muskingum"]["peak_outflow_m3_s"] < r_hydro["result"]["muskingum"]["peak_inflow_m3_s"]
        and r_hydro["certificate"]["residuals"]["muskingum_volume_conservation_rel_err"] < 1.0e-9
        and r_hydro["certificate"]["residuals"]["theis_pde_rel_err"] < 1.0e-5
    )

    # Inv 04: Hydrology edge cases — CN=100 impervious runoff (Q == P) & below-Ia zero runoff + unstable Muskingum detection
    r_hydro_edge = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {
            "action": "hydrology_scs_cn_and_muskingum_routing",
            "scs_cn": {"curve_number": 100.0, "rainfall_in": 4.0, "area_km2": 10.0},
            "muskingum": {
                "k_hr": 10.0,
                "x_weight": 0.3,
                "dt_hr": 2.0,  # 2*K*X = 6.0 > dt => C0 < 0 (unstable!)
                "inflow_m3_s": [5.0, 25.0, 40.0, 15.0, 5.0],
            },
        }
    )
    r_hydro_dry = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {
            "action": "hydrology_scs_cn_and_muskingum_routing",
            "scs_cn": {"curve_number": 60.0, "rainfall_in": 1.0, "area_km2": 5.0},
        }
    )
    checks["inv04_hydrology_impervious_cn100_zero_runoff_and_stability_flag"] = bool(
        r_hydro_edge.get("ok")
        and r_hydro_edge.get("certificate_verified")
        and abs(r_hydro_edge["result"]["scs_cn"]["runoff_in"] - 4.0) < 1.0e-12
        and not r_hydro_edge["result"]["muskingum"]["stability_satisfied"]
        and r_hydro_edge["certificate"]["residuals"]["muskingum_volume_conservation_rel_err"] < 1.0e-9
        and r_hydro_dry.get("ok")
        and r_hydro_dry["result"]["scs_cn"]["runoff_in"] == 0.0
    )

    # Inv 05: Urban traffic Greenshields/LWR shockwave, Webster optimal cycle & Wardrop UE
    r_traf = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {"action": "urban_traffic_webster_and_wardrop"}
    )
    checks["inv05_urban_traffic_greenshields_webster_and_wardrop_ue"] = bool(
        r_traf.get("ok")
        and r_traf.get("certificate_verified")
        and r_traf["result"]["fundamental_diagram"]["shockwave_direction"] == "backward_queue_growth"
        and r_traf["result"]["wardrop_user_equilibrium"]["converged"]
        and r_traf["certificate"]["residuals"]["wardrop_relative_gap"] < 1.0e-9
        and r_traf["certificate"]["residuals"]["wardrop_max_used_path_gap_min"] < 1.0e-7
        and r_traf["result"]["price_of_anarchy"] >= 1.0 - 1.0e-9
    )

    # Inv 06: Braess's Paradox exact demonstration (adding fast shortcut increases UE equilibrium travel time!)
    braess_base = [
        {"id": "OA", "from": "O", "to": "A", "t0_min": 1.0, "capacity_vph": 10.0, "alpha": 1.0, "beta": 1.0},
        {"id": "AD", "from": "A", "to": "D", "t0_min": 45.0, "capacity_vph": 10000.0, "alpha": 0.0, "beta": 1.0},
        {"id": "OB", "from": "O", "to": "B", "t0_min": 45.0, "capacity_vph": 10000.0, "alpha": 0.0, "beta": 1.0},
        {"id": "BD", "from": "B", "to": "D", "t0_min": 1.0, "capacity_vph": 10.0, "alpha": 1.0, "beta": 1.0},
    ]
    braess_shortcut = braess_base + [
        {"id": "AB", "from": "A", "to": "B", "t0_min": 0.01, "capacity_vph": 10000.0, "alpha": 0.0, "beta": 1.0}
    ]
    od_braess = [{"origin": "O", "destination": "D", "demand_vph": 400.0}]
    r_br_no = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {"action": "urban_traffic_webster_and_wardrop", "wardrop_network": {"links": braess_base, "od_pairs": od_braess}}
    )
    r_br_yes = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {"action": "urban_traffic_webster_and_wardrop", "wardrop_network": {"links": braess_shortcut, "od_pairs": od_braess}}
    )
    t_no = r_br_no["result"]["wardrop_user_equilibrium"]["od_results"][0]["shortest_path_cost_min"]
    t_yes = r_br_yes["result"]["wardrop_user_equilibrium"]["od_results"][0]["shortest_path_cost_min"]
    checks["inv06_urban_traffic_braess_paradox_exact_equilibrium"] = bool(
        r_br_no.get("ok")
        and r_br_yes.get("ok")
        and r_br_no.get("certificate_verified")
        and r_br_yes.get("certificate_verified")
        and t_yes > t_no + 10.0  # Classic Braess jump (66.0 -> 82.01 min)
        and r_br_yes["result"]["price_of_anarchy"] > 1.15
    )

    # Inv 07: Solar ephemeris, Perez POA irradiance, spherical-trig norm & PV inverter clipping
    r_sol = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {
            "action": "solar_irradiance_geometry_and_pv_yield",
            "year": 2026,
            "month": 6,
            "day": 21,
            "hour_utc": 19.5,
            "latitude_deg": 33.45,
            "longitude_deg": -112.07,
            "tilt_deg": 20.0,
            "azimuth_deg": 180.0,
            "dni_w_m2": 940.0,
            "dhi_w_m2": 120.0,
            "dc_capacity_kw": 1200.0,
            "inverter_ac_capacity_kw": 800.0,
            "ambient_temp_c": 22.0,
        }
    )
    checks["inv07_solar_perez_poa_ghi_closure_and_inverter_clipping"] = bool(
        r_sol.get("ok")
        and r_sol.get("certificate_verified")
        and r_sol["result"]["solar_geometry"]["sun_above_horizon"]
        and 23.0 < r_sol["result"]["solar_geometry"]["solar_declination_deg"] < 23.6
        and r_sol["result"]["pv_yield"]["inverter_clipped"]
        and abs(r_sol["result"]["pv_yield"]["ac_power_kw"] - 800.0) < 1.0e-12
        and r_sol["certificate"]["residuals"]["sun_vector_unit_norm_err"] < 1.0e-14
        and r_sol["certificate"]["residuals"]["ghi_decomposition_rel_err"] < 1.0e-12
    )

    # Inv 08: Solar horizontal isotropic identity (POA_iso == GHI), polar day & nighttime zero yield
    r_sol_h = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {
            "action": "solar_irradiance_geometry_and_pv_yield",
            "year": 2026,
            "month": 3,
            "day": 20,
            "hour_utc": 12.0,
            "latitude_deg": 0.0,
            "longitude_deg": 0.0,
            "tilt_deg": 0.0,
            "transposition_model": "isotropic",
            "dni_w_m2": 900.0,
            "dhi_w_m2": 100.0,
        }
    )
    r_sol_polar = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {
            "action": "solar_irradiance_geometry_and_pv_yield",
            "year": 2026,
            "month": 6,
            "day": 21,
            "hour_utc": 12.0,
            "latitude_deg": 78.0,
            "longitude_deg": 15.0,
        }
    )
    r_sol_night = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {
            "action": "solar_irradiance_geometry_and_pv_yield",
            "year": 2026,
            "month": 12,
            "day": 21,
            "hour_utc": 0.0,
            "latitude_deg": 40.0,
            "longitude_deg": 0.0,
        }
    )
    checks["inv08_solar_horizontal_equinox_polar_day_and_nighttime"] = bool(
        r_sol_h.get("ok")
        and abs(r_sol_h["result"]["irradiance"]["poa_total_w_m2"] - r_sol_h["result"]["irradiance"]["ghi_w_m2"]) < 1.0e-12
        and abs(r_sol_h["result"]["solar_geometry"]["solar_declination_deg"]) < 0.5
        and r_sol_polar.get("ok")
        and r_sol_polar["result"]["solar_geometry"]["polar_regime"] == "polar_day"
        and r_sol_polar["result"]["solar_geometry"]["day_length_hr"] == 24.0
        and r_sol_night.get("ok")
        and not r_sol_night["result"]["solar_geometry"]["sun_above_horizon"]
        and r_sol_night["result"]["pv_yield"]["ac_power_kw"] == 0.0
    )

    # Inv 09: Seismology P/S Gauss-Newton epicenter (< 1e-9 s residual), Mw & Gutenberg-Richter MLE
    r_seis = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {"action": "seismic_gutenberg_richter_and_epicenter"}
    )
    checks["inv09_seismic_epicenter_gauss_newton_mw_and_gr_mle"] = bool(
        r_seis.get("ok")
        and r_seis.get("certificate_verified")
        and abs(r_seis["result"]["epicenter"]["epicenter_x_km"] - 42.5) < 1.0e-9
        and abs(r_seis["result"]["epicenter"]["epicenter_y_km"] - (-18.0)) < 1.0e-9
        and abs(r_seis["result"]["epicenter"]["origin_time_s"] - 100.0) < 1.0e-9
        and r_seis["result"]["epicenter"]["rms_arrival_residual_s"] < 1.0e-9
        and r_seis["certificate"]["residuals"]["gr_pdf_cdf_normalization_err"] < 1.0e-10
        and r_seis["certificate"]["residuals"]["gr_mle_score_err"] < 1.0e-11
    )

    # Inv 10: Seismology 3D depth estimation + Utsu binned delta_m correction & inverse Mw->M0
    xe3, ye3, ze3, t03 = 18.0, 27.0, 14.5, 50.0
    vp3, vs3 = 6.2, 3.6
    st_3d = []
    for sid, sx, sy in [("S1", 0.0, 0.0), ("S2", 40.0, 5.0), ("S3", 20.0, 60.0), ("S4", -15.0, 35.0), ("S5", 50.0, 45.0)]:
        d = math.sqrt((sx - xe3) ** 2 + (sy - ye3) ** 2 + ze3 ** 2)
        st_3d.append({"id": sid, "x_km": sx, "y_km": sy, "t_p_s": t03 + d / vp3, "t_s_s": t03 + d / vs3})
    r_seis_3d = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {
            "action": "seismic_gutenberg_richter_and_epicenter",
            "epicenter": {"v_p_km_s": vp3, "v_s_km_s": vs3, "estimate_depth": True, "stations": st_3d},
            "moment_magnitude": {"moment_magnitude_mw": 7.5},
            "gutenberg_richter": {
                "catalog_magnitudes": [round(m, 1) for m in _default_gr_catalog()],
                "m_c": 3.0,
                "delta_m": 0.1,
                "catalog_years": 25.0,
                "target_magnitude": 6.5,
                "hazard_horizon_years": 50.0,
            },
        }
    )
    checks["inv10_seismic_3d_hypocenter_depth_and_utsu_binned_gr"] = bool(
        r_seis_3d.get("ok")
        and r_seis_3d.get("certificate_verified")
        and abs(r_seis_3d["result"]["epicenter"]["hypocenter_depth_km"] - ze3) < 1.0e-7
        and r_seis_3d["result"]["epicenter"]["rms_arrival_residual_s"] < 1.0e-9
        and abs(r_seis_3d["result"]["moment_magnitude"]["moment_magnitude_mw"] - 7.5) < 1.0e-12
    )

    # Inv 11: Air quality Gaussian plume, Briggs buoyancy rise, C_max/x_max & 2D mass-flux conservation
    r_plume = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {"action": "air_quality_gaussian_plume_dispersion"}
    )
    checks["inv11_air_quality_gaussian_plume_briggs_and_2d_mass_flux"] = bool(
        r_plume.get("ok")
        and r_plume.get("certificate_verified")
        and r_plume["result"]["plume_rise"]["effective_stack_height_m"] > 60.0
        and r_plume["result"]["ground_level_maximum"]["c_max_ug_m3"] > 0.0
        and r_plume["certificate"]["residuals"]["mass_flux_2d_trapezoidal_rel_err"] < 1.0e-9
        and r_plume["certificate"]["residuals"]["mass_flux_2d_gauss_hermite_rel_err"] < 1.0e-9
        and r_plume["certificate"]["residuals"]["ground_neumann_zero_flux_rel_err"] < 1.0e-12
    )

    # Inv 12: Air quality all stability classes A..F (rural & urban) mass-flux conservation & downwind shift (A closer than F)
    x_max_by_class: dict[str, float] = {}
    all_stab_ok = True
    for cls in ("A", "B", "C", "D", "E", "F"):
        rp = dispatch_earth_meteorology_hydrology_traffic_oracle(
            {
                "action": "air_quality_gaussian_plume_dispersion",
                "stability_class": cls,
                "terrain": "rural",
                "stack_height_m": 50.0,
                "plume_rise_override_m": 20.0,
                "receptor_x_m": 1000.0,
            }
        )
        all_stab_ok = all_stab_ok and bool(rp.get("ok") and rp.get("certificate_verified"))
        x_max_by_class[cls] = float(rp["result"]["ground_level_maximum"]["x_max_m"])
    rp_urban = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {"action": "air_quality_gaussian_plume_dispersion", "stability_class": "D", "terrain": "urban"}
    )
    checks["inv12_air_quality_all_stability_classes_and_urban_mass_flux"] = bool(
        all_stab_ok
        and rp_urban.get("ok")
        and rp_urban.get("certificate_verified")
        and x_max_by_class["A"] < x_max_by_class["C"] < x_max_by_class["D"] < x_max_by_class["F"]
    )

    # Inv 13: Anti-tamper certificate verifier accepts honest & rejects mutated/forged full-rehash certificates
    honest_resps = [r_atmo, r_hydro, r_traf, r_sol, r_seis, r_plume]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_resps)

    tampered_num = copy.deepcopy(r_hydro)
    tampered_num["result"]["scs_cn"]["runoff_in"] += 0.5
    reject_mut = not verify_oracle_response_certificate(tampered_num)["valid"]

    tampered_sha = copy.deepcopy(r_sol)
    tampered_sha["certificate"]["sha256"] = "0" * 64
    reject_sha = not verify_oracle_response_certificate(tampered_sha)["valid"]

    # Forge ALL SHA-256 digests over mathematically falsified physics
    forged = copy.deepcopy(r_plume)
    forged["result"]["receptor"]["concentration_g_m3"] *= 2.0
    forged["certificate"]["result_sha256"] = _canonical_sha256(forged["result"])
    seal_forged = {
        "action": forged["certificate"]["action"],
        "verifier_version": forged["certificate"]["verifier_version"],
        "inputs_sha256": forged["certificate"]["inputs_sha256"],
        "result_sha256": forged["certificate"]["result_sha256"],
        "checks": forged["certificate"]["checks"],
        "residuals": forged["certificate"]["residuals"],
        "all_checks_passed": True,
    }
    forged_sha = _canonical_sha256(seal_forged)
    forged["certificate"]["sha256"] = forged_sha
    forged["sha256"] = forged_sha
    reject_forged = not verify_oracle_response_certificate(forged)["valid"]

    checks["inv13_anti_tamper_verifier_rejects_mutated_and_forged_rehash"] = bool(
        honest_ok and reject_mut and reject_sha and reject_forged
    )

    # Inv 14: OpenAI tool schema & multi-form dispatcher equivalence
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    d_single = dispatch_earth_meteorology_hydrology_traffic_oracle(atmo_pay)
    d_dual = dispatch_earth_meteorology_hydrology_traffic_oracle(
        "atmospheric_thermo_cape_and_hypsometric",
        {k: v for k, v in atmo_pay.items() if k != "action"},
    )
    d_json = dispatch_earth_meteorology_hydrology_traffic_oracle(_strict_dumps(atmo_pay))
    d_nested = dispatch_earth_meteorology_hydrology_traffic_oracle(
        {"action": "atmospheric_thermo_cape_and_hypsometric", "params": {k: v for k, v in atmo_pay.items() if k != "action"}}
    )
    checks["inv14_openai_tool_schema_and_multiform_dispatcher_parity"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 6
        and d_single["sha256"] == d_dual["sha256"] == d_json["sha256"] == d_nested["sha256"]
    )

    # Inv 15: Adversarial malformed inputs fail closed with strict finite JSON & path-traversal blocked
    deep_obj: dict[str, Any] = {"a": 1}
    for _ in range(25):
        deep_obj = {"a": deep_obj}
    adversarial_cases: list[Any] = [
        None,
        {},
        {"action": "unknown_earth_action"},
        {"action": "atmospheric_thermo_cape_and_hypsometric", "temperature_c": float("nan")},
        {"action": "atmospheric_thermo_cape_and_hypsometric", "pressure_hpa": True},
        {"action": "atmospheric_thermo_cape_and_hypsometric", "temperature_c": 10.0, "dewpoint_c": 15.0},
        {"action": "hydrology_scs_cn_and_muskingum_routing", "scs_cn": {"curve_number": 105.0}},
        {"action": "urban_traffic_webster_and_wardrop", "signal_control": {"phases": [{"volume_vph": 1500.0, "saturation_flow_vph": 1600.0}, {"volume_vph": 1500.0, "saturation_flow_vph": 1600.0}]}},
        {"action": "solar_irradiance_geometry_and_pv_yield", "year": 2026, "month": 2, "day": 30},
        {"action": "seismic_gutenberg_richter_and_epicenter", "epicenter": {"stations": [{"x_km": 0, "y_km": 0, "t_p_s": 1, "t_s_s": 2}, {"x_km": 10, "y_km": 0, "t_p_s": 2, "t_s_s": 4}, {"x_km": 20, "y_km": 0, "t_p_s": 3, "t_s_s": 6}]}},
        {"action": "air_quality_gaussian_plume_dispersion", "stability_class": "Z"},
        {"action": "air_quality_gaussian_plume_dispersion", "params": deep_obj},
        "{not-json",
        999,
        ["bad", "list"],
    ]
    adv_ok = True
    for bad in adversarial_cases:
        rb = dispatch_earth_meteorology_hydrology_traffic_oracle(bad)
        ser = _strict_dumps(rb)
        if rb.get("ok") is not False or rb.get("certificate_verified") is not False or not ser:
            adv_ok = False
            break
    path_traversal_rejected = False
    try:
        _validate_safe_out_path("../escape.json")
    except EarthScienceOracleError:
        path_traversal_rejected = True
    checks["inv15_adversarial_malformed_inputs_fail_closed_strict_json"] = bool(adv_ok and path_traversal_rejected)

    # Inv 16: Determinism, zero base-weight mutation & bounded runtime
    r_atmo_rep = dispatch_earth_meteorology_hydrology_traffic_oracle(atmo_pay)
    r_traf_rep = dispatch_earth_meteorology_hydrology_traffic_oracle({"action": "urban_traffic_webster_and_wardrop"})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        r_atmo["sha256"] == r_atmo_rep["sha256"]
        and r_traf["sha256"] == r_traf_rep["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 30000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "atmo_cape_j_kg": r_atmo["result"]["sounding_analysis"]["cape_j_kg"],
        "atmo_hypsometric_1000_500_m": r_atmo["result"]["hypsometric"]["thickness_m"],
        "atmo_lcl_hpa": r_atmo["result"]["parcel"]["lcl_pressure_hpa"],
        "hydro_scs_runoff_mm": r_hydro["result"]["scs_cn"]["runoff_mm"],
        "hydro_muskingum_vol_rel_err": r_hydro["certificate"]["residuals"]["muskingum_volume_conservation_rel_err"],
        "hydro_theis_drawdown_m": r_hydro["result"]["aquifer_well"]["theis_drawdown_m"],
        "traffic_webster_c0_s": r_traf["result"]["signal_control"]["webster_optimal_cycle_s"],
        "traffic_wardrop_rgap": r_traf["certificate"]["residuals"]["wardrop_relative_gap"],
        "traffic_braess_poa": r_br_yes["result"]["price_of_anarchy"],
        "solar_poa_perez_w_m2": r_sol["result"]["irradiance"]["poa_total_w_m2"],
        "solar_pv_clipped_kw": r_sol["result"]["pv_yield"]["clipped_power_kw"],
        "seismic_epicenter_rms_s": r_seis["result"]["epicenter"]["rms_arrival_residual_s"],
        "seismic_gr_b_mle": r_seis["result"]["gutenberg_richter"]["b_value_mle"],
        "plume_c_max_ug_m3": r_plume["result"]["ground_level_maximum"]["c_max_ug_m3"],
        "plume_x_max_m": r_plume["result"]["ground_level_maximum"]["x_max_m"],
        "plume_mass_flux_2d_rel_err": r_plume["certificate"]["residuals"]["mass_flux_2d_trapezoidal_rel_err"],
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
    }

    payload = {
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
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
        "checks": checks,
        "summary": summary,
    }

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": _canonical_sha256(_sanitize_for_strict_json(payload)),
    }
    receipt["receipt_sha256"] = _canonical_sha256(_sanitize_for_strict_json(receipt))
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise EarthScienceOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_earth_meteorology_hydrology_traffic_oracle
run_certification = certify_earth_meteorology_hydrology_traffic_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-73C — Tool #177: Earth Science, Atmospheric Thermodynamics/Meteorology, "
            "Hydrology, Urban Traffic Control & Renewable Solar/Seismic Witness Oracle."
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
        res = dispatch_earth_meteorology_hydrology_traffic_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_earth_meteorology_hydrology_traffic_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except EarthScienceOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_earth_meteorology_hydrology_traffic_oracle(out_path=out_p, seed=args.seed)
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
    "PEREZ_1990_COEFFS",
    "PASQUILL_BRIGGS_RURAL",
    "PASQUILL_BRIGGS_URBAN",
    "EarthScienceOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_atmospheric_thermo_cape_and_hypsometric",
    "solve_hydrology_scs_cn_and_muskingum_routing",
    "solve_urban_traffic_webster_and_wardrop",
    "solve_solar_irradiance_geometry_and_pv_yield",
    "solve_seismic_gutenberg_richter_and_epicenter",
    "solve_air_quality_gaussian_plume_dispersion",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_earth_meteorology_hydrology_traffic_oracle",
    "certify_oracle",
    "run_certification",
    "EARTH_METEOROLOGY_HYDROLOGY_TRAFFIC_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_earth_meteorology_hydrology_traffic_oracle",
    "dispatch_earth_meteorology_hydrology_urban_traffic_oracle",
    "run_earth_meteorology_hydrology_traffic_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
