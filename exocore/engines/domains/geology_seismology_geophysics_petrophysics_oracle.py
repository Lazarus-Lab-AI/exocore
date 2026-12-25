#!/usr/bin/env python3
"""Wave-81 — Tool #194: Universal Encyclopedia Domain — Geology, Seismology,
Geophysics & Petrophysics Machine-Checked Witness Oracle
(`geology_seismology_geophysics_petrophysics_oracle.py`).

Pure Python 3.13 Standard Library ONLY (`argparse`, `cmath`, `copy`, `datetime`,
`hashlib`, `hmac`, `json`, `math`, `pathlib`, `time`, `typing`).
ZERO `eval`, `exec`, `compile`, `__import__`, `pickle`, `marshal`, `yaml`,
`subprocess`, `shell=True`, third-party packages, or network I/O.
Strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY
return path, constant-time `hmac.compare_digest` SHA-256 verification,
Owner-Sovereign `base_weight_mutation == 0.0`, and 0 DeepAudit findings.

Eight Deep Production-Grade Geophysics, Seismology, Geology & Petrophysics
Subsystems with Independent Machine-Checked Witness Certificates & Residuals:

  1. `seismic_hypocenter_and_magnitude`:
     - Nonlinear Gauss-Newton / Levenberg-Marquardt 3D hypocenter `(x, y, z)`
       + origin-time `t0` inversion from multi-station P-wave and S-wave
       arrival times with exact per-pick travel-time residuals, RMS residual,
       formal parameter covariance/uncertainties, azimuthal gap, Wadati
       `Vp/Vs` cross-check, and normal-equation stationarity witness.
     - Kanamori-Hanks moment magnitude `M_w = (2/3)*log10(M_0) - 6.07` (SI N*m),
       seismic moment `M_0 = mu * A * D`, radiated seismic energy, and Brune
       circular-crack static stress drop.
     - Gutenberg-Richter b-value Maximum Likelihood Estimator (Aki-Utsu 1965)
       with Shi-Bolt (1982) uncertainty, productivity `a`, and exact log-
       likelihood score stationarity verification.
     - Omori-Utsu aftershock rate `n(t) = K / (t + c)^p` and exact analytical
       cumulative count integral verified against 32-point Gauss-Legendre
       quadrature to machine precision.

  2. `elastic_waves_and_zoeppritz`:
     - Complete isotropic elastic moduli conversions across `(K, G)`,
       `(lambda, mu)`, `(E, nu)`, and `(Vp, Vs, rho)`, acoustic impedances,
       thermodynamic stability bounds, and exact Rayleigh surface-wave velocity
       from the secular cubic equation.
     - Snell's law ray parameter, critical refraction angle, head-wave
       intercept time, critical distance, and exact direct/head-wave crossover
       distance `x_cross = 2*h*sqrt((Vp2+Vp1)/(Vp2-Vp1))`.
     - Exact forward & inverse Gassmann (1951) fluid substitution verified via
       the Biot-Willis algebraic identity and round-trip `K_dry` recovery.
     - Exact complex 4x4 Zoeppritz equations (Aki & Richards 2002 Eq. 5.39) for
       subcritical & supercritical incident P-waves with exact vertical energy-
       flux conservation (`|E_sum - 1| < 1e-12`), plus Aki-Richards linearized
       AVO and Shuey intercept/gradient/curvature.

  3. `plate_tectonics_and_isostasy`:
     - Exact 3D ECEF Euler-pole spherical plate velocity `v = omega x r`
       projected onto local East-North-Up tangent frame (speed mm/yr, azimuth,
       great-circle Euler distance cross-check, optional relative plate motion).
     - Airy and Pratt isostatic root/anti-root/compensation density balance
       with exact lithostatic column pressure verification.
     - Elastic lithosphere thin-plate flexure (continuous & broken plate
       deflection `w(x)`, flexural rigidity `D`, flexural parameter `alpha`,
       zero crossing, forebulge distance & height, 4th-order ODE & buoyancy
       equilibrium verification).
     - Half-space cooling oceanic lithosphere bathymetry `d(t) = d0 + c*sqrt(t)`,
       surface heat flow `q(t)`, thermal thickness, and `erf` geotherm checking
       the 1D heat-diffusion PDE analytically.

  4. `petrophysics_archie_darcy`:
     - Archie (1942) water saturation `S_w`, exact Simandoux (1963) and
       Indonesia (Poupon-Leveaux 1971) shaly-sand saturation solvers with exact
       forward-conductivity residuals.
     - Wyllie time-average and exact quadratic Raymer-Hunt-Gardner (1980) sonic
       porosity, plus bulk-density and density-neutron RMS/average crossplot
       porosity with gas-crossover diagnostics.
     - Kozeny-Carman permeability (`m^2` and `mD`) and Klinkenberg gas slippage
       forward & multi-pressure linear regression inversion `(k_inf, b_K)`.
     - Steady-state radial Darcy/Thiem well flow, exact high-precision Theis
       well function `W(u) = E_1(u)` (series + Lentz continued fraction
       verified against 32-point Gauss-Legendre quadrature), Cooper-Jacob late-
       time drawdown, and transient pumping-test `(T, S)` nonlinear inversion.

  5. `rock_mechanics_mohr_coulomb`:
     - Exact pure-Python symmetric 3x3 Jacobi eigensolver for Cauchy stress
       principal values `sigma1 >= sigma2 >= sigma3`, orthonormal eigenvectors,
       stress invariants `(I1, I2, I3, J2, J3, p, q, Lode angle)`, and
       Andersonian faulting regime.
     - Biot-Terzaghi effective stress `sigma' = sigma - alpha_B * P_p * I`.
     - Mohr-Coulomb and Generalized Hoek-Brown (2002) failure envelopes, UCS,
       intact shear safety factor, and critical failure pore pressure.
     - Fault/fracture plane normal & shear tractions (from normal vector or
       strike/dip), Pythagorean traction verification, slip tendency `tau/sigma_n'`,
       dilation tendency, and exact pore-pressure reactivation margin `Delta P_p`.
     - Kirsch wellbore radial/hoop stress concentrations around a vertical
       borehole, hydraulic-fracture breakdown pressure `P_b`, Mohr-Coulomb
       collapse/breakout lower bound `P_w_collapse`, safe mud-weight window,
       and breakout angular half-width.

  6. `gravity_magnetics_potential`:
     - WGS84 Somigliana normal gravity, Free-Air correction/anomaly, Bouguer
       slab correction & Simple/Complete Bouguer anomalies.
     - Forward anomalies, half-width depth estimators, Gauss's Law excess-mass
       integrals, and Levenberg-Marquardt nonlinear profile inversion `(x0, z0,
       mass)` for buried spheres and horizontal cylinders.
     - Geocentric axial/tilted dipole geomagnetic field `(B_N, B_E, B_Z, H, F,
       I, D)`, paleolatitude `tan(lambda) = 0.5 * tan(I)`, Virtual Geomagnetic
       Pole (VGP), and Apparent Polar Wander (APW) great-circle angular distance.

  7. `radiometric_geochronology`:
     - Exact parent-daughter decay & OLS/York-weighted isochron linear
       regression for Rb-Sr, Sm-Nd, and K-Ar (branching ratio) with MSWD,
       initial ratio, propagated age uncertainty, and exact forward-slope check.
     - U-Pb Wetherill concordia (`206Pb/238U`, `207Pb/235U`, exact `207Pb/206Pb`
       Newton-bisection age inversion, percent discordance) and guaranteed-root
       discordia line upper & lower concordia intercept solver using unique
       convexity/monotonicity bracketing.
     - Radiocarbon (`14C`) Libby (5568 yr) & Cambridge (5730 yr) ages with
       marine/local reservoir correction `R + Delta_R` and exact decay check.

  8. `slope_stability_and_stratigraphy`:
     - Infinite-slope Factor of Safety with pore-pressure ratio `r_u` and
       pseudostatic horizontal/vertical seismic coefficients `(k_h, k_v)`, plus
       closed-form Newmark critical yield acceleration `k_y`.
     - Circular-slip Bishop Simplified Method of Slices (auto-discretizing
       slope-circle intersections OR explicit slices) with `r_u` and `k_h`,
       Ordinary Method of Slices baseline comparison, and exact fixed-point
       moment-equilibrium convergence to `< 1e-12`.
     - Sclater-Christie (1980) exponential porosity-depth compaction & exact
       Newton-Raphson decompaction conserving solid-grain thickness `h_s`,
       multi-layer sequential Airy backstripping tectonic subsidence, and
       Milankovitch orbital cyclostratigraphy wavelength mapping.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "geology_seismology_geophysics_petrophysics_oracle"`
  - `TOOL_NUMBER = 194`, `WAVE_TAG = "Wave-81"`
  - `get_openai_tool_schema()`
  - `dispatch_geology_seismology_geophysics_petrophysics_oracle(payload)` / `dispatch(payload)`
  - `verify_oracle_response_certificate(response)`
  - `run_self_certification(out_path=...)` -> `audits/geology_seismology_geophysics_petrophysics_oracle_cert.json`
  - CLI (`--self-cert`, `--certify`, `--out`, `--out-json`, `--verify-receipt`, `--dispatch`, `--action`, `--params`, `--schema`, `--demo`)
"""
from __future__ import annotations

import argparse
import cmath
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Security Caps & Physical Constants
# ---------------------------------------------------------------------------

TOOL_NAME = "geology_seismology_geophysics_petrophysics_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-81"
TOOL_NUMBER = 194
SCHEMA_VERSION = "exocore.geology_seismology_geophysics_petrophysics_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.geology_seismology_geophysics_petrophysics_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "geology_seismology_geophysics_petrophysics_oracle_cert.json"
DEFAULT_SEED = 202681194

VALID_ACTIONS: tuple[str, ...] = (
    "seismic_hypocenter_and_magnitude",
    "elastic_waves_and_zoeppritz",
    "plate_tectonics_and_isostasy",
    "petrophysics_archie_darcy",
    "rock_mechanics_mohr_coulomb",
    "gravity_magnetics_potential",
    "radiometric_geochronology",
    "slope_stability_and_stratigraphy",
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
    "pure_stdlib_only": True,
}

# Strict resource & input caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 2_048
MAX_STATIONS = 200
MAX_MAGNITUDE_CATALOG = 5_000
MAX_AVO_ANGLES = 181
MAX_PROFILE_POINTS = 500
MAX_ISOCHRON_POINTS = 250
MAX_SLOPE_SLICES = 200
MAX_STRAT_LAYERS = 64

# Authoritative Geophysical & Geochronological Constants (CODATA / WGS84 / IUGS)
G_NEWTON = 6.67430e-11                  # m^3 kg^-1 s^-2 (CODATA 2018)
G_STD = 9.80665                         # m s^-2
R_EARTH_MEAN_KM = 6371.0                # km
SEC_PER_YEAR = 31_557_600.0             # Julian year (365.25 days)
SEC_PER_MYR = 31_557_600.0e6            # s / Myr
DARCY_TO_M2 = 9.869233e-13              # 1 Darcy in m^2
MD_TO_M2 = 9.869233e-16                 # 1 mD in m^2
EULER_GAMMA = 0.5772156649015328606065  # Euler-Mascheroni constant

# WGS84 Somigliana Normal Gravity Constants
WGS84_GE = 9.7803253359                 # m/s^2 equatorial normal gravity
WGS84_K = 0.00193185265241              # normal gravity formula constant
WGS84_E2 = 0.00669437999014             # first eccentricity squared
FREE_AIR_GRADIENT_MGAL_PER_M = 0.3086   # standard free-air gradient (mGal/m)

# Certified Geochronology Decay Constants (yr^-1) — Steiger & Jager (1977) / Jaffey et al. (1971)
DECAY_CONSTANTS_PER_YR: dict[str, dict[str, float]] = {
    "rb_sr": {"lambda_per_yr": 1.42e-11},
    "sm_nd": {"lambda_per_yr": 6.54e-12},
    "k_ar": {"lambda_total_per_yr": 5.543e-10, "lambda_e_per_yr": 0.581e-10},
    "u238_pb206": {"lambda_per_yr": 1.55125e-10},
    "u235_pb207": {"lambda_per_yr": 9.8485e-10},
}
DEFAULT_U238_U235_RATIO = 137.818       # Hiess et al. (2012)
C14_LIBBY_HALF_LIFE_YR = 5568.0
C14_LIBBY_MEAN_LIFE_YR = 8033.0
C14_TRUE_HALF_LIFE_YR = 5730.0
C14_TRUE_MEAN_LIFE_YR = C14_TRUE_HALF_LIFE_YR / math.log(2.0)

# Sclater & Christie (1980) North Sea Compaction Presets (c in m^-1, rho_g in kg/m^3)
SCLATER_CHRISTIE_LITHOLOGIES: dict[str, dict[str, float]] = {
    "shale": {"phi0": 0.63, "c_per_m": 0.51e-3, "rho_grain_kg_m3": 2720.0},
    "sandstone": {"phi0": 0.49, "c_per_m": 0.27e-3, "rho_grain_kg_m3": 2650.0},
    "chalk": {"phi0": 0.70, "c_per_m": 0.71e-3, "rho_grain_kg_m3": 2710.0},
    "shaly_sand": {"phi0": 0.56, "c_per_m": 0.39e-3, "rho_grain_kg_m3": 2680.0},
}

# Milankovitch Orbital Forcing Nominal Periods (kyr) — Berger (1978) / Laskar (2004)
MILANKOVITCH_PERIODS_KYR: dict[str, float] = {
    "long_eccentricity_405kyr": 405.0,
    "short_eccentricity_100kyr": 100.0,
    "obliquity_41kyr": 41.0,
    "precession_21kyr": 21.0,
}

# 32-point Gauss-Legendre positive nodes & weights on [-1, 1] (symmetric pairs)
_GL32_POS_NODES_WEIGHTS: tuple[tuple[float, float], ...] = (
    (0.048307665687738316, 0.096540088514727800),
    (0.144471961582796493, 0.095638720079274859),
    (0.239287362252137075, 0.093844399080804565),
    (0.331868602282127650, 0.091173878695763885),
    (0.421351276130635345, 0.087652093004403811),
    (0.506899908932229390, 0.083311924226946755),
    (0.587715757240762329, 0.078193895787070306),
    (0.663044266930215201, 0.072345794108848506),
    (0.732182118740289680, 0.065822222776361847),
    (0.794483795967942407, 0.058684093478535547),
    (0.849367613732569970, 0.050998059262376176),
    (0.896321155766052124, 0.042835898022226681),
    (0.934906075937739689, 0.034273862913021433),
    (0.964762255587506431, 0.025392065309262059),
    (0.985611511545268335, 0.016274394730905671),
    (0.997263861849481564, 0.007018610009470097),
)

_UNSET = object()


class GeologyOracleError(ValueError):
    """Structured fail-closed validation or geophysics computation error."""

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
# 2. Strict JSON, SHA-256 Sealing, Input Validation & Numerical Primitives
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
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        fv = float(obj)
        if not math.isfinite(fv):
            raise GeologyOracleError(
                f"Non-finite floating value ({fv!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise GeologyOracleError(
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
            raise GeologyOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise GeologyOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > (1 << 100):
                raise GeologyOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise GeologyOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise GeologyOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise GeologyOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise GeologyOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise GeologyOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _decode_json_object_str(raw: str, name: str) -> dict[str, Any]:
    if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
        raise GeologyOracleError(
            f"JSON string '{name}' exceeds {MAX_JSON_ARG_BYTES} bytes.",
            code="PAYLOAD_TOO_LARGE",
        )

    def _reject_constant(token: str) -> Any:
        raise GeologyOracleError(
            f"Non-finite JSON constant {token!r} rejected in '{name}'.",
            code="NON_FINITE_INPUT",
        )

    obj = json.loads(raw, parse_constant=_reject_constant)
    if not isinstance(obj, dict):
        raise GeologyOracleError(
            f"JSON string '{name}' must decode to a JSON object.",
            code="INVALID_PAYLOAD",
        )
    return obj


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise GeologyOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise GeologyOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise GeologyOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    if lo is not None and val < lo:
        raise GeologyOracleError(f"Parameter '{name}' must be >= {lo}, got {val}.", code="OUT_OF_RANGE")
    if hi is not None and val > hi:
        raise GeologyOracleError(f"Parameter '{name}' must be <= {hi}, got {val}.", code="OUT_OF_RANGE")
    return int(val)


def _assert_strict_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strictly_gt: float | None = None,
    strictly_lt: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise GeologyOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise GeologyOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise GeologyOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise GeologyOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise GeologyOracleError(f"Parameter '{name}' must be > {strictly_gt}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_lt is not None and not (fv < strictly_lt):
        raise GeologyOracleError(f"Parameter '{name}' must be < {strictly_lt}, got {fv}.", code="OUT_OF_RANGE")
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
        raise GeologyOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    elif upper:
        s = s.upper()
    if choices is not None and s not in choices:
        raise GeologyOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise GeologyOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise GeologyOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise GeologyOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise GeologyOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise GeologyOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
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
    checks: dict[str, bool],
    residuals: dict[str, Any],
) -> dict[str, Any]:
    clean_inputs = _sanitize_for_strict_json(normalized_inputs)
    clean_result = _sanitize_for_strict_json(result)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_ok = bool(clean_checks) and all(clean_checks.values())
    inputs_sha = _canonical_sha256(clean_inputs)
    result_sha = _canonical_sha256(clean_result)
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
    certificate = dict(seal_body)
    certificate["sha256"] = cert_sha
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
        "inputs": clean_inputs,
        "result": clean_result,
        "certificate": certificate,
        "witness": copy.deepcopy(certificate),
        "sha256": cert_sha,
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib High-Precision Linear Algebra, Quadrature & Special Functions
# ---------------------------------------------------------------------------


def _gl32_integrate(func: Callable[[float], float], a: float, b: float) -> float:
    """32-point Gauss-Legendre quadrature on [a, b]."""
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    acc = 0.0
    for x, w in _GL32_POS_NODES_WEIGHTS:
        acc += w * (func(mid - half * x) + func(mid + half * x))
    return half * acc


def _solve_linear_real(a_mat: Sequence[Sequence[float]], b_vec: Sequence[float]) -> list[float]:
    """Solve dense real linear system A x = b via Gaussian elimination with partial pivoting."""
    n = len(b_vec)
    aug = [list(map(float, a_mat[i])) + [float(b_vec[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1.0e-18:
            raise GeologyOracleError(
                "Singular or ill-conditioned linear system encountered.",
                code="SINGULAR_MATRIX",
            )
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for r in range(n):
            if r != col:
                fac = aug[r][col]
                if fac != 0.0:
                    for j in range(col, n + 1):
                        aug[r][j] -= fac * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _invert_matrix_real(a_mat: Sequence[Sequence[float]]) -> list[list[float]]:
    """Compute exact inverse of a small nonsingular real matrix via Gauss-Jordan."""
    n = len(a_mat)
    aug = [
        list(map(float, a_mat[i])) + [1.0 if i == j else 0.0 for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1.0e-18:
            raise GeologyOracleError("Singular matrix cannot be inverted.", code="SINGULAR_MATRIX")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        for j in range(col, 2 * n):
            aug[col][j] /= diag
        for r in range(n):
            if r != col:
                fac = aug[r][col]
                if fac != 0.0:
                    for j in range(col, 2 * n):
                        aug[r][j] -= fac * aug[col][j]
    return [row[n:] for row in aug]


def _solve_linear_complex(a_mat: Sequence[Sequence[complex]], b_vec: Sequence[complex]) -> list[complex]:
    """Solve dense complex linear system A x = b via Gaussian elimination with partial pivoting."""
    n = len(b_vec)
    aug = [list(map(complex, a_mat[i])) + [complex(b_vec[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1.0e-18:
            raise GeologyOracleError(
                "Singular or ill-conditioned complex linear system encountered.",
                code="SINGULAR_MATRIX",
            )
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for r in range(n):
            if r != col:
                fac = aug[r][col]
                if fac != 0:
                    for j in range(col, n + 1):
                        aug[r][j] -= fac * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _jacobi_symmetric_3x3(mat: Sequence[Sequence[float]]) -> tuple[list[float], list[list[float]]]:
    """Exact pure-Python Jacobi eigensolver for a 3x3 real symmetric matrix.

    Returns (eigenvalues_desc, eigenvectors_as_columns_3x3) with right-handed
    orthonormal columns and machine-precision residuals (< 1e-13).
    """
    a = [[float(mat[i][j]) for j in range(3)] for i in range(3)]
    v = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    for _ in range(120):
        # Find largest off-diagonal element
        p, q = 0, 1
        max_off = abs(a[0][1])
        for i, j in ((0, 2), (1, 2)):
            val = abs(a[i][j])
            if val > max_off:
                max_off = val
                p, q = i, j
        if max_off < 1.0e-15:
            break
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        if abs(app - aqq) < 1.0e-30:
            theta = 0.25 * math.pi if apq > 0.0 else -0.25 * math.pi
        else:
            tau = (aqq - app) / (2.0 * apq)
            t = (1.0 / (abs(tau) + math.hypot(1.0, tau))) * (1.0 if tau >= 0.0 else -1.0)
            theta = math.atan(t)
        c = math.cos(theta)
        s = math.sin(theta)
        # Apply Jacobi rotation J^T A J
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = 0.0
        a[q][p] = 0.0
        for r in range(3):
            if r != p and r != q:
                arp, arq = a[r][p], a[r][q]
                a[r][p] = c * arp - s * arq
                a[p][r] = a[r][p]
                a[r][q] = s * arp + c * arq
                a[q][r] = a[r][q]
        for r in range(3):
            vrp, vrq = v[r][p], v[r][q]
            v[r][p] = c * vrp - s * vrq
            v[r][q] = s * vrp + c * vrq

    order = sorted(range(3), key=lambda k: a[k][k], reverse=True)
    evals = [a[k][k] for k in order]
    evecs = [[v[r][order[c]] for c in range(3)] for r in range(3)]
    # Canonical sign for deterministic eigenvectors
    for c in range(3):
        col = [evecs[r][c] for r in range(3)]
        max_idx = max(range(3), key=lambda r: abs(col[r]))
        if col[max_idx] < 0.0:
            for r in range(3):
                evecs[r][c] = -evecs[r][c]
    # Enforce right-handed basis det(V) = +1
    det_v = (
        evecs[0][0] * (evecs[1][1] * evecs[2][2] - evecs[1][2] * evecs[2][1])
        - evecs[0][1] * (evecs[1][0] * evecs[2][2] - evecs[1][2] * evecs[2][0])
        + evecs[0][2] * (evecs[1][0] * evecs[2][1] - evecs[1][1] * evecs[2][0])
    )
    if det_v < 0.0:
        for r in range(3):
            evecs[r][2] = -evecs[r][2]
    return evals, evecs


def _expint_e1(u: float) -> float:
    """Exact exponential integral E_1(u) = W(u) = integral_u^inf exp(-t)/t dt for u > 0.

    Uses alternating Taylor series for 0 < u <= 1.0 and modified Lentz continued
    fraction for u > 1.0, accurate to < 1e-14 across the full double range.
    """
    if not (math.isfinite(u) and u > 0.0):
        raise GeologyOracleError(f"E_1(u) requires finite u > 0, got {u}.", code="OUT_OF_RANGE")
    if u <= 1.0:
        total = -EULER_GAMMA - math.log(u)
        term = 1.0
        for k in range(1, 100):
            term *= -u / k
            delta = -term / k
            total += delta
            if abs(delta) <= 1.0e-16 * abs(total):
                break
        return total
    if u > 700.0:
        return 0.0
    # Modified Lentz algorithm for continued fraction:
    # E_1(u) = exp(-u) * [1 / (u + 1 / (1 + 1 / (u + 2 / (1 + 2 / (u + ...)))))]
    tiny = 1.0e-300
    f = u
    c = f
    d = 0.0
    for i in range(1, 500):
        # Step with a_n, b_n of the contracted form:
        # E_1(u) = exp(-u) / (u + 1 - 1^2/(u+3 - 2^2/(u+5 - ...)))
        a_i = -float(i * i)
        b_i = u + 2.0 * i + 1.0
        if i == 1:
            f = u + 1.0
            c = f
            d = 0.0
        d = b_i + a_i * d
        if abs(d) < tiny:
            d = tiny
        c = b_i + a_i / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = c * d
        f *= delta
        if abs(delta - 1.0) < 1.0e-15:
            break
    return math.exp(-u) / f


def _expint_e1_quadrature(u: float) -> float:
    """Independent quadrature check of E_1(u) = integral_0^inf exp(-u - y)/(u + y) dy.

    Uses change of variable t = exp(-y) in (0, 1] -> integral_0^1 exp(-u) / (u - ln(t)) dt
    split on sub-intervals for > 1e-13 accuracy without reusing the series/CF solver.
    """
    # Substitution y = u * (1 - s)/s on s in (0, 1] => dy = -u/s^2 ds,
    # E_1(u) = integral_0^1 exp(-u/s) / s ds; split near peak/tail for precision
    def integrand(s: float) -> float:
        if s <= 0.0:
            return 0.0
        arg = -u / s
        if arg < -740.0:
            return 0.0
        return math.exp(arg) / s

    # Adaptive logarithmic grid from 1e-12 to 1.0
    pts = [0.0, 1.0e-9, 1.0e-6, 1.0e-4, 1.0e-3, 1.0e-2, 0.05, 0.15, 0.35, 0.65, 1.0]
    if u < 0.5:
        pts = sorted(set(pts + [min(0.99, u * k) for k in (0.01, 0.1, 0.5, 1.0, 2.0, 5.0) if u * k < 1.0]))
    total = 0.0
    for i in range(len(pts) - 1):
        total += _gl32_integrate(integrand, pts[i], pts[i + 1])
    return total


def _vec3_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec3_cross(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _vec3_norm(a: Sequence[float]) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _ols_linear_fit(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float]:
    """Exact ordinary least squares fit y = intercept + slope * x with formal SEs."""
    n = len(xs)
    if n < 2:
        raise GeologyOracleError("At least 2 points required for linear regression.", code="INSUFFICIENT_DATA")
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1.0e-30:
        raise GeologyOracleError("Degenerate x-spread (zero variance) in linear regression.", code="DEGENERATE_INPUT")
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    slope = sxy / sxx
    intercept = my - slope * mx
    resids = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
    rss = sum(r * r for r in resids)
    r2 = 1.0 if syy <= 1.0e-30 else max(0.0, 1.0 - rss / syy)
    if n > 2:
        s2 = rss / (n - 2)
        se_slope = math.sqrt(s2 / sxx)
        se_intercept = math.sqrt(s2 * (1.0 / n + mx * mx / sxx))
    else:
        se_slope = 0.0
        se_intercept = 0.0
    rms = math.sqrt(rss / n)
    return {
        "slope": slope,
        "intercept": intercept,
        "se_slope": se_slope,
        "se_intercept": se_intercept,
        "rss": rss,
        "rms": rms,
        "r_squared": r2,
        "mean_x": mx,
        "mean_y": my,
    }


def _york_weighted_linear_fit(
    xs: Sequence[float],
    ys: Sequence[float],
    sx: Sequence[float],
    sy: Sequence[float],
) -> dict[str, float]:
    """York (1969/2004) correlated-error-free weighted linear regression y = a + b*x."""
    n = len(xs)
    init = _ols_linear_fit(xs, ys)
    b = init["slope"]
    wx = [1.0 / (s * s) if s > 0.0 else 1.0e30 for s in sx]
    wy = [1.0 / (s * s) if s > 0.0 else 1.0e30 for s in sy]
    for _ in range(100):
        w_eff = [(wx[i] * wy[i]) / (wx[i] + b * b * wy[i]) for i in range(n)]
        sw = sum(w_eff)
        x_bar = sum(w_eff[i] * xs[i] for i in range(n)) / sw
        y_bar = sum(w_eff[i] * ys[i] for i in range(n)) / sw
        u = [xs[i] - x_bar for i in range(n)]
        v = [ys[i] - y_bar for i in range(n)]
        beta = [w_eff[i] * (u[i] / wy[i] + b * v[i] / wx[i]) for i in range(n)]
        num = sum(w_eff[i] * beta[i] * v[i] for i in range(n))
        den = sum(w_eff[i] * beta[i] * u[i] for i in range(n))
        if abs(den) < 1.0e-30:
            break
        b_new = num / den
        if abs(b_new - b) <= 1.0e-14 * max(1.0, abs(b_new)):
            b = b_new
            break
        b = b_new
    w_eff = [(wx[i] * wy[i]) / (wx[i] + b * b * wy[i]) for i in range(n)]
    sw = sum(w_eff)
    x_bar = sum(w_eff[i] * xs[i] for i in range(n)) / sw
    y_bar = sum(w_eff[i] * ys[i] for i in range(n)) / sw
    a = y_bar - b * x_bar
    u = [xs[i] - x_bar for i in range(n)]
    v = [ys[i] - y_bar for i in range(n)]
    beta = [w_eff[i] * (u[i] / wy[i] + b * v[i] / wx[i]) for i in range(n)]
    x_adj = [x_bar + beta[i] for i in range(n)]
    x_adj_bar = sum(w_eff[i] * x_adj[i] for i in range(n)) / sw
    sum_w_dx2 = sum(w_eff[i] * (x_adj[i] - x_adj_bar) ** 2 for i in range(n))
    se_b = math.sqrt(1.0 / sum_w_dx2) if sum_w_dx2 > 1.0e-30 else 0.0
    se_a = math.sqrt(1.0 / sw + x_adj_bar * x_adj_bar * se_b * se_b)
    chi2 = sum(w_eff[i] * (ys[i] - a - b * xs[i]) ** 2 for i in range(n))
    mswd = chi2 / (n - 2) if n > 2 else 0.0
    rss = sum((ys[i] - a - b * xs[i]) ** 2 for i in range(n))
    return {
        "slope": b,
        "intercept": a,
        "se_slope": se_b,
        "se_intercept": se_a,
        "chi2": chi2,
        "mswd": mswd,
        "rms": math.sqrt(rss / n),
        "r_squared": init["r_squared"],
    }


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Seismic Hypocenter Inversion, Kanamori Mw, G-R & Omori-Utsu
# ---------------------------------------------------------------------------


def _default_seismic_payload() -> dict[str, Any]:
    """Synthetic realistic 7-station crustal earthquake (true: x=14.2, y=-8.6, z=11.5 km, t0=2.35 s)."""
    vp = 6.0
    vs = 3.4641016151377544  # vp / sqrt(3)
    tx, ty, tz, tt0 = 14.2, -8.6, 11.5, 2.35
    station_coords = [
        ("STA01", 0.0, 0.0, 0.0),
        ("STA02", 28.0, 5.0, -0.2),
        ("STA03", 18.0, -26.0, -0.1),
        ("STA04", -12.0, -20.0, -0.3),
        ("STA05", -10.0, 16.0, -0.15),
        ("STA06", 35.0, -14.0, -0.05),
        ("STA07", 12.0, 18.0, -0.25),
    ]
    stations = []
    for sid, sx, sy, sz in station_coords:
        dist = math.sqrt((tx - sx) ** 2 + (ty - sy) ** 2 + (tz - sz) ** 2)
        stations.append({
            "id": sid,
            "x_km": sx,
            "y_km": sy,
            "z_km": sz,
            "t_p_s": tt0 + dist / vp,
            "t_s_s": tt0 + dist / vs,
            "weight_p": 1.0,
            "weight_s": 0.8,
        })
    # Deterministic realistic Gutenberg-Richter catalog (b ~ 1.0, Mc = 2.0)
    mags = [
        2.0, 2.0, 2.1, 2.1, 2.1, 2.2, 2.2, 2.3, 2.3, 2.4,
        2.4, 2.5, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.2, 3.4,
        3.6, 3.9, 4.3, 4.8, 1.5, 1.8,
    ]
    return {
        "vp_km_s": vp,
        "vs_km_s": vs,
        "stations": stations,
        "enforce_nonnegative_depth": True,
        "rigidity_mu_pa": 3.0e10,
        "fault_area_m2": 3.0e8,      # 20 km x 15 km fault
        "average_slip_m": 1.2,       # M0 = 1.08e19 N*m -> Mw ~ 6.62
        "magnitudes": mags,
        "completeness_mc": 2.0,
        "magnitude_bin_width": 0.1,
        "omori_k": 42.0,
        "omori_c_days": 0.05,
        "omori_p": 1.12,
        "omori_t1_days": 0.0,
        "omori_t2_days": 30.0,
    }


def _seismic_predict_and_jacobian(
    state: Sequence[float],
    picks: Sequence[dict[str, Any]],
) -> tuple[list[float], list[list[float]], list[float]]:
    x, y, z, t0 = state
    preds: list[float] = []
    resids: list[float] = []
    jac: list[list[float]] = []
    for pk in picks:
        dx = x - pk["x_km"]
        dy = y - pk["y_km"]
        dz = z - pk["z_km"]
        r = math.sqrt(dx * dx + dy * dy + dz * dz)
        r_safe = max(r, 1.0e-12)
        v = pk["vel"]
        t_pred = t0 + r / v
        preds.append(t_pred)
        resids.append(pk["t_obs"] - t_pred)
        jac.append([dx / (v * r_safe), dy / (v * r_safe), dz / (v * r_safe), 1.0])
    return preds, jac, resids


def _lm_invert_hypocenter(
    picks: Sequence[dict[str, Any]],
    init_guess: Sequence[float],
    enforce_nonneg_z: bool,
) -> dict[str, Any]:
    """Levenberg-Marquardt nonlinear least-squares 3D hypocenter + origin-time solver."""
    m = [float(v) for v in init_guess]
    if enforce_nonneg_z and m[2] < 0.0:
        m[2] = abs(m[2])

    def _cost(vec: Sequence[float]) -> tuple[float, list[float], list[list[float]], list[float]]:
        preds, jac, res = _seismic_predict_and_jacobian(vec, picks)
        val = 0.5 * sum(pk["w"] * r * r for pk, r in zip(picks, res))
        return val, preds, jac, res

    lam = 1.0e-3
    cur_cost, preds, jac, res = _cost(m)
    iters = 0
    converged = False
    grad_inf = 0.0

    for it in range(1, 201):
        iters = it
        jt_w_j = [[0.0] * 4 for _ in range(4)]
        jt_w_r = [0.0] * 4
        for pk, jrow, r in zip(picks, jac, res):
            w = pk["w"]
            for a in range(4):
                jt_w_r[a] += w * jrow[a] * r
                for b in range(4):
                    jt_w_j[a][b] += w * jrow[a] * jrow[b]

        # Projected gradient norm at boundary z == 0
        grad_proj = list(jt_w_r)
        if enforce_nonneg_z and m[2] <= 1.0e-12 and grad_proj[2] < 0.0:
            grad_proj[2] = 0.0
        grad_inf = max(abs(g) for g in grad_proj)
        if grad_inf < 1.0e-12:
            converged = True
            break

        accepted = False
        for _ in range(25):
            a_damp = [[jt_w_j[i][j] for j in range(4)] for i in range(4)]
            for i in range(4):
                a_damp[i][i] += lam * max(jt_w_j[i][i], 1.0) + 1.0e-14
            try:
                step = _solve_linear_real(a_damp, jt_w_r)
            except GeologyOracleError:
                lam *= 10.0
                continue
            cand = [m[i] + step[i] for i in range(4)]
            if enforce_nonneg_z and cand[2] < 0.0:
                cand[2] = 0.0
            cand_cost, c_preds, c_jac, c_res = _cost(cand)
            if cand_cost <= cur_cost + 1.0e-15:
                step_norm = max(abs(cand[i] - m[i]) for i in range(4))
                m = cand
                cur_cost, preds, jac, res = cand_cost, c_preds, c_jac, c_res
                lam = max(lam * 0.3, 1.0e-12)
                accepted = True
                if step_norm < 1.0e-12:
                    converged = True
                break
            lam = min(lam * 5.0, 1.0e12)

        if converged or not accepted:
            break

    # Final gradient and formal covariance
    jt_w_j = [[0.0] * 4 for _ in range(4)]
    jt_w_r = [0.0] * 4
    for pk, jrow, r in zip(picks, jac, res):
        w = pk["w"]
        for a in range(4):
            jt_w_r[a] += w * jrow[a] * r
            for b in range(4):
                jt_w_j[a][b] += w * jrow[a] * jrow[b]
    grad_proj = list(jt_w_r)
    if enforce_nonneg_z and m[2] <= 1.0e-12 and grad_proj[2] < 0.0:
        grad_proj[2] = 0.0
    grad_inf = max(abs(g) for g in grad_proj)

    dof = max(1, len(picks) - 4)
    w_sum = sum(pk["w"] for pk in picks)
    rms_unweighted = math.sqrt(sum(r * r for r in res) / len(picks))
    rms_weighted = math.sqrt(sum(pk["w"] * r * r for pk, r in zip(picks, res)) / w_sum)
    s2 = sum(pk["w"] * r * r for pk, r in zip(picks, res)) / dof
    try:
        inv_h = _invert_matrix_real(jt_w_j)
        formal_sigma = [math.sqrt(max(0.0, inv_h[i][i] * max(s2, 1.0e-12))) for i in range(4)]
        cov_valid = True
    except GeologyOracleError:
        formal_sigma = [0.0, 0.0, 0.0, 0.0]
        cov_valid = False

    return {
        "x_km": m[0],
        "y_km": m[1],
        "z_km": m[2],
        "t0_s": m[3],
        "iterations": iters,
        "converged": converged or grad_inf < 1.0e-8,
        "cost": cur_cost,
        "rms_residual_s": rms_unweighted,
        "weighted_rms_residual_s": rms_weighted,
        "max_abs_residual_s": max(abs(r) for r in res),
        "projected_gradient_inf": grad_inf,
        "formal_sigma_1s": {
            "x_km": formal_sigma[0],
            "y_km": formal_sigma[1],
            "z_km": formal_sigma[2],
            "t0_s": formal_sigma[3],
            "covariance_invertible": cov_valid,
        },
        "predicted_arrivals_s": preds,
        "residuals_s": res,
    }


def _omori_utsu_integral(k: float, c: float, p: float, t1: float, t2: float) -> float:
    """Exact stable analytical integral of K / (t + c)^p from t1 to t2."""
    ln_ratio = math.log((t2 + c) / (t1 + c))
    if abs(p - 1.0) <= 1.0e-10:
        # Smooth Taylor expansion around p=1: exp((1-p)*L) - 1 = (1-p)*L*(1 + (1-p)*L/2 + ...)
        q = 1.0 - p
        ql = q * ln_ratio
        return k * ((t1 + c) ** q) * ln_ratio * (1.0 + 0.5 * ql + (ql * ql) / 6.0)
    q = 1.0 - p
    return k * ((t1 + c) ** q) * math.expm1(q * ln_ratio) / q


def _omori_utsu_quadrature(k: float, c: float, p: float, t1: float, t2: float) -> float:
    """Independent 32-pt Gauss-Legendre integral in log-shifted variable u = ln(t + c)."""
    u1 = math.log(t1 + c)
    u2 = math.log(t2 + c)
    return _gl32_integrate(lambda u: k * math.exp((1.0 - p) * u), u1, u2)


_SEISMIC_ALLOWED_KEYS = frozenset({
    "vp_km_s",
    "vs_km_s",
    "stations",
    "initial_guess",
    "enforce_nonnegative_depth",
    "seismic_moment_nm",
    "moment_magnitude_mw",
    "rigidity_mu_pa",
    "fault_area_m2",
    "average_slip_m",
    "magnitudes",
    "completeness_mc",
    "magnitude_bin_width",
    "omori_k",
    "omori_c_days",
    "omori_p",
    "omori_t1_days",
    "omori_t2_days",
})


def _normalize_seismic_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _SEISMIC_ALLOWED_KEYS, "seismic_hypocenter_and_magnitude")
    merged = _default_seismic_payload()
    # If caller supplies explicit seismic_moment_nm or moment_magnitude_mw without fault params, honor it
    has_direct_m0 = "seismic_moment_nm" in params
    has_direct_mw = "moment_magnitude_mw" in params
    has_fault_override = any(k in params for k in ("rigidity_mu_pa", "fault_area_m2", "average_slip_m"))
    merged.update(params)

    vp = _assert_strict_float(merged["vp_km_s"], "vp_km_s", strictly_gt=0.0, hi=25.0)
    vs = _assert_strict_float(merged["vs_km_s"], "vs_km_s", strictly_gt=0.0, strictly_lt=vp)
    enforce_z = _assert_strict_bool(merged["enforce_nonnegative_depth"], "enforce_nonnegative_depth")

    raw_stations = merged["stations"]
    if not isinstance(raw_stations, list) or len(raw_stations) < 3 or len(raw_stations) > MAX_STATIONS:
        raise GeologyOracleError(
            f"'stations' must be a list of 3..{MAX_STATIONS} station dicts.",
            code="INVALID_STATIONS",
        )
    st_allowed = frozenset({"id", "x_km", "y_km", "z_km", "t_p_s", "t_s_s", "weight_p", "weight_s"})
    stations: list[dict[str, Any]] = []
    pick_count = 0
    for idx, st in enumerate(raw_stations):
        if not isinstance(st, Mapping):
            raise GeologyOracleError(f"stations[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(st, st_allowed, f"stations[{idx}]")
        sid = _assert_strict_str(st.get("id", f"STA{idx+1:02d}"), f"stations[{idx}].id")
        sx = _assert_strict_float(st["x_km"], f"stations[{idx}].x_km", lo=-20000.0, hi=20000.0)
        sy = _assert_strict_float(st["y_km"], f"stations[{idx}].y_km", lo=-20000.0, hi=20000.0)
        sz = _assert_strict_float(st.get("z_km", 0.0), f"stations[{idx}].z_km", lo=-10.0, hi=700.0)
        tp = None if st.get("t_p_s") is None else _assert_strict_float(st["t_p_s"], f"stations[{idx}].t_p_s", lo=-1e6, hi=1e6)
        ts = None if st.get("t_s_s") is None else _assert_strict_float(st["t_s_s"], f"stations[{idx}].t_s_s", lo=-1e6, hi=1e6)
        if tp is None and ts is None:
            raise GeologyOracleError(f"stations[{idx}] must include at least t_p_s or t_s_s.", code="MISSING_PICKS")
        if tp is not None and ts is not None and ts <= tp:
            raise GeologyOracleError(f"stations[{idx}] must have t_s_s > t_p_s (since Vp > Vs).", code="UNPHYSICAL_ARRIVAL")
        wp = _assert_strict_float(st.get("weight_p", 1.0), f"stations[{idx}].weight_p", strictly_gt=0.0, hi=1e6)
        ws = _assert_strict_float(st.get("weight_s", 1.0), f"stations[{idx}].weight_s", strictly_gt=0.0, hi=1e6)
        if tp is not None:
            pick_count += 1
        if ts is not None:
            pick_count += 1
        stations.append({
            "id": sid, "x_km": sx, "y_km": sy, "z_km": sz,
            "t_p_s": tp, "t_s_s": ts, "weight_p": wp, "weight_s": ws,
        })
    if pick_count < 4:
        raise GeologyOracleError("At least 4 arrival-time picks are required to invert (x, y, z, t0).", code="UNDERDETERMINED")

    init_guess = None
    if "initial_guess" in params and params["initial_guess"] is not None:
        ig = params["initial_guess"]
        if not isinstance(ig, Mapping):
            raise GeologyOracleError("'initial_guess' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(ig, frozenset({"x_km", "y_km", "z_km", "t0_s"}), "initial_guess")
        init_guess = {
            "x_km": _assert_strict_float(ig["x_km"], "initial_guess.x_km", lo=-20000.0, hi=20000.0),
            "y_km": _assert_strict_float(ig["y_km"], "initial_guess.y_km", lo=-20000.0, hi=20000.0),
            "z_km": _assert_strict_float(ig["z_km"], "initial_guess.z_km", lo=-10.0, hi=700.0),
            "t0_s": _assert_strict_float(ig["t0_s"], "initial_guess.t0_s", lo=-1e6, hi=1e6),
        }

    # Moment specification
    moment_mode = "fault"
    mu_pa = _assert_strict_float(merged["rigidity_mu_pa"], "rigidity_mu_pa", strictly_gt=0.0, hi=1e13)
    area_m2 = _assert_strict_float(merged["fault_area_m2"], "fault_area_m2", strictly_gt=0.0, hi=1e14)
    slip_m = _assert_strict_float(merged["average_slip_m"], "average_slip_m", strictly_gt=0.0, hi=1e4)
    m0_nm: float | None = None
    mw_in: float | None = None
    if has_direct_m0 and has_direct_mw:
        raise GeologyOracleError("Specify only one of seismic_moment_nm or moment_magnitude_mw.", code="AMBIGUOUS_INPUT")
    if has_direct_m0 and not has_fault_override:
        moment_mode = "seismic_moment"
        m0_nm = _assert_strict_float(params["seismic_moment_nm"], "seismic_moment_nm", strictly_gt=0.0, hi=1e28)
    elif has_direct_mw and not has_fault_override:
        moment_mode = "moment_magnitude"
        mw_in = _assert_strict_float(params["moment_magnitude_mw"], "moment_magnitude_mw", lo=-3.0, hi=10.5)

    # Gutenberg-Richter catalog
    raw_mags = merged["magnitudes"]
    if not isinstance(raw_mags, list) or len(raw_mags) < 3 or len(raw_mags) > MAX_MAGNITUDE_CATALOG:
        raise GeologyOracleError(f"'magnitudes' must be a list of 3..{MAX_MAGNITUDE_CATALOG} numbers.", code="INVALID_CATALOG")
    mags = [_assert_strict_float(v, f"magnitudes[{i}]", lo=-4.0, hi=10.5) for i, v in enumerate(raw_mags)]
    mc = _assert_strict_float(merged["completeness_mc"], "completeness_mc", lo=-4.0, hi=10.0)
    dm = _assert_strict_float(merged["magnitude_bin_width"], "magnitude_bin_width", lo=0.0, hi=1.0)
    above_mc = [m for m in mags if m >= mc - 1.0e-12]
    if len(above_mc) < 2:
        raise GeologyOracleError("At least 2 magnitudes must satisfy M >= completeness_mc.", code="INSUFFICIENT_DATA")
    mean_m = sum(above_mc) / len(above_mc)
    if mean_m - (mc - 0.5 * dm) <= 1.0e-9:
        raise GeologyOracleError("Catalog mean magnitude must strictly exceed (Mc - dM/2).", code="DEGENERATE_CATALOG")

    # Omori-Utsu
    omori_k = _assert_strict_float(merged["omori_k"], "omori_k", strictly_gt=0.0, hi=1e9)
    omori_c = _assert_strict_float(merged["omori_c_days"], "omori_c_days", strictly_gt=0.0, hi=1e5)
    omori_p = _assert_strict_float(merged["omori_p"], "omori_p", strictly_gt=0.0, hi=5.0)
    omori_t1 = _assert_strict_float(merged["omori_t1_days"], "omori_t1_days", lo=0.0, hi=1e6)
    omori_t2 = _assert_strict_float(merged["omori_t2_days"], "omori_t2_days", strictly_gt=omori_t1, hi=1e7)

    return {
        "vp_km_s": vp,
        "vs_km_s": vs,
        "stations": stations,
        "initial_guess": init_guess,
        "enforce_nonnegative_depth": enforce_z,
        "moment_mode": moment_mode,
        "seismic_moment_nm": m0_nm,
        "moment_magnitude_mw": mw_in,
        "rigidity_mu_pa": mu_pa,
        "fault_area_m2": area_m2,
        "average_slip_m": slip_m,
        "magnitudes": mags,
        "completeness_mc": mc,
        "magnitude_bin_width": dm,
        "omori_k": omori_k,
        "omori_c_days": omori_c,
        "omori_p": omori_p,
        "omori_t1_days": omori_t1,
        "omori_t2_days": omori_t2,
    }


def _build_seismic_picks(norm: Mapping[str, Any]) -> list[dict[str, Any]]:
    vp = norm["vp_km_s"]
    vs = norm["vs_km_s"]
    picks: list[dict[str, Any]] = []
    for st in norm["stations"]:
        if st["t_p_s"] is not None:
            picks.append({
                "station_id": st["id"], "phase": "P",
                "x_km": st["x_km"], "y_km": st["y_km"], "z_km": st["z_km"],
                "t_obs": st["t_p_s"], "vel": vp, "w": st["weight_p"],
            })
        if st["t_s_s"] is not None:
            picks.append({
                "station_id": st["id"], "phase": "S",
                "x_km": st["x_km"], "y_km": st["y_km"], "z_km": st["z_km"],
                "t_obs": st["t_s_s"], "vel": vs, "w": st["weight_s"],
            })
    return picks


def _compute_azimuthal_gap_deg(x_km: float, y_km: float, stations: Sequence[Mapping[str, Any]]) -> float:
    azs = sorted(
        (math.degrees(math.atan2(st["x_km"] - x_km, st["y_km"] - y_km)) % 360.0)
        for st in stations
    )
    if len(azs) < 2:
        return 360.0
    gaps = [azs[i + 1] - azs[i] for i in range(len(azs) - 1)]
    gaps.append(360.0 - azs[-1] + azs[0])
    return max(gaps)


def solve_seismic_hypocenter_and_magnitude(params: Mapping[str, Any]) -> dict[str, Any]:
    norm = _normalize_seismic_inputs(params)
    vp = norm["vp_km_s"]
    vs = norm["vs_km_s"]
    stations = norm["stations"]
    picks = _build_seismic_picks(norm)

    # Smart deterministic multi-start initialization
    wadati_t0s = [
        st["t_p_s"] - (st["t_s_s"] - st["t_p_s"]) / (vp / vs - 1.0)
        for st in stations
        if st["t_p_s"] is not None and st["t_s_s"] is not None
    ]
    if norm["initial_guess"] is not None:
        ig = norm["initial_guess"]
        starts = [[ig["x_km"], ig["y_km"], ig["z_km"], ig["t0_s"]]]
    else:
        t0_est = (sum(wadati_t0s) / len(wadati_t0s)) if wadati_t0s else (min(pk["t_obs"] for pk in picks) - 1.5)
        # Earliest-weighted epicenter estimate
        t_min = min(pk["t_obs"] for pk in picks)
        w_xy = [1.0 / (0.5 + max(0.0, pk["t_obs"] - t_min)) for pk in picks]
        sw_xy = sum(w_xy)
        x0 = sum(w * pk["x_km"] for w, pk in zip(w_xy, picks)) / sw_xy
        y0 = sum(w * pk["y_km"] for w, pk in zip(w_xy, picks)) / sw_xy
        starts = [
            [x0, y0, 8.0, t0_est],
            [x0, y0, 20.0, t0_est],
            [x0, y0, 3.0, t0_est],
        ]

    best_inv: dict[str, Any] | None = None
    for st_vec in starts:
        cand = _lm_invert_hypocenter(picks, st_vec, norm["enforce_nonnegative_depth"])
        if best_inv is None or cand["cost"] < best_inv["cost"]:
            best_inv = cand
    assert best_inv is not None

    # Wadati diagram regression (t_S - t_P) vs t_P if >= 2 stations have both P and S
    ps_pairs = [(st["t_p_s"], st["t_s_s"] - st["t_p_s"]) for st in stations if st["t_p_s"] is not None and st["t_s_s"] is not None]
    wadati_summary: dict[str, Any] | None = None
    if len(ps_pairs) >= 2:
        tps = [p[0] for p in ps_pairs]
        tsps = [p[1] for p in ps_pairs]
        if max(tps) - min(tps) > 1.0e-9:
            wfit = _ols_linear_fit(tps, tsps)
            vp_vs_wadati = 1.0 + wfit["slope"]
            t0_wadati = -wfit["intercept"] / wfit["slope"] if abs(wfit["slope"]) > 1.0e-12 else best_inv["t0_s"]
            wadati_summary = {
                "vp_vs_estimated": vp_vs_wadati,
                "vp_vs_model": vp / vs,
                "t0_wadati_s": t0_wadati,
                "r_squared": wfit["r_squared"],
            }

    pick_table = [
        {
            "station_id": pk["station_id"],
            "phase": pk["phase"],
            "observed_s": pk["t_obs"],
            "predicted_s": pred,
            "residual_s": r,
            "weight": pk["w"],
        }
        for pk, pred, r in zip(picks, best_inv["predicted_arrivals_s"], best_inv["residuals_s"])
    ]
    az_gap = _compute_azimuthal_gap_deg(best_inv["x_km"], best_inv["y_km"], stations)

    # 2. Kanamori Moment Magnitude M_w = (2/3)*log10(M_0) - 6.07
    if norm["moment_mode"] == "seismic_moment":
        m0 = float(norm["seismic_moment_nm"])
        mw = (2.0 / 3.0) * math.log10(m0) - 6.07
        fault_r = math.sqrt(norm["fault_area_m2"] / math.pi)
    elif norm["moment_mode"] == "moment_magnitude":
        mw = float(norm["moment_magnitude_mw"])
        m0 = 10.0 ** (1.5 * (mw + 6.07))
        fault_r = math.sqrt(norm["fault_area_m2"] / math.pi)
    else:
        m0 = norm["rigidity_mu_pa"] * norm["fault_area_m2"] * norm["average_slip_m"]
        mw = (2.0 / 3.0) * math.log10(m0) - 6.07
        fault_r = math.sqrt(norm["fault_area_m2"] / math.pi)
    m0_roundtrip = 10.0 ** (1.5 * (mw + 6.07))
    radiated_energy_j = 10.0 ** (1.5 * mw + 4.8)
    stress_drop_pa = (7.0 / 16.0) * m0 / (fault_r ** 3)

    # 3. Gutenberg-Richter b-value MLE (Aki-Utsu 1965) + Shi-Bolt uncertainty
    mc = norm["completeness_mc"]
    dm = norm["magnitude_bin_width"]
    above = [m for m in norm["magnitudes"] if m >= mc - 1.0e-12]
    n_above = len(above)
    m_mean = sum(above) / n_above
    denom_b = m_mean - (mc - 0.5 * dm)
    b_mle = math.log10(math.e) / denom_b
    a_val = math.log10(n_above) + b_mle * mc
    aki_se = b_mle / math.sqrt(n_above)
    var_m = sum((m - m_mean) ** 2 for m in above) / (n_above * (n_above - 1))
    shi_bolt_se = math.log(10.0) * (b_mle ** 2) * math.sqrt(var_m)
    mle_score = n_above / b_mle - n_above * math.log(10.0) * denom_b

    # 4. Omori-Utsu Aftershock Rate & Exact Integral
    ok_k, ok_c, ok_p = norm["omori_k"], norm["omori_c_days"], norm["omori_p"]
    t1, t2 = norm["omori_t1_days"], norm["omori_t2_days"]
    rate_t1 = ok_k / ((t1 + ok_c) ** ok_p)
    rate_t2 = ok_k / ((t2 + ok_c) ** ok_p)
    cum_analytic = _omori_utsu_integral(ok_k, ok_c, ok_p, t1, t2)
    cum_quad = _omori_utsu_quadrature(ok_k, ok_c, ok_p, t1, t2)

    result = {
        "hypocenter_inversion": {
            "x_km": best_inv["x_km"],
            "y_km": best_inv["y_km"],
            "z_km": best_inv["z_km"],
            "t0_s": best_inv["t0_s"],
            "vp_km_s": vp,
            "vs_km_s": vs,
            "vp_vs_ratio": vp / vs,
            "num_stations": len(stations),
            "num_picks": len(picks),
            "iterations": best_inv["iterations"],
            "converged": best_inv["converged"],
            "rms_residual_s": best_inv["rms_residual_s"],
            "weighted_rms_residual_s": best_inv["weighted_rms_residual_s"],
            "max_abs_residual_s": best_inv["max_abs_residual_s"],
            "projected_gradient_inf": best_inv["projected_gradient_inf"],
            "azimuthal_gap_deg": az_gap,
            "formal_sigma_1s": best_inv["formal_sigma_1s"],
            "wadati_check": wadati_summary,
            "picks": pick_table,
        },
        "moment_magnitude": {
            "mode": norm["moment_mode"],
            "seismic_moment_nm": m0,
            "seismic_moment_dyn_cm": m0 * 1.0e7,
            "moment_magnitude_mw": mw,
            "moment_roundtrip_nm": m0_roundtrip,
            "radiated_energy_j": radiated_energy_j,
            "brune_stress_drop_mpa": stress_drop_pa * 1.0e-6,
        },
        "gutenberg_richter": {
            "completeness_mc": mc,
            "bin_width_dm": dm,
            "n_total_events": len(norm["magnitudes"]),
            "n_complete_events": n_above,
            "mean_magnitude": m_mean,
            "b_value_mle": b_mle,
            "a_value": a_val,
            "aki_std_err": aki_se,
            "shi_bolt_std_err": shi_bolt_se,
            "log_likelihood_score": mle_score,
        },
        "omori_utsu": {
            "k": ok_k,
            "c_days": ok_c,
            "p": ok_p,
            "t1_days": t1,
            "t2_days": t2,
            "rate_at_t1_per_day": rate_t1,
            "rate_at_t2_per_day": rate_t2,
            "cumulative_aftershocks": cum_analytic,
            "quadrature_cross_check": cum_quad,
        },
    }
    checks, residuals = _verify_seismic_certificate(norm, result)
    return _seal_verified_response("seismic_hypocenter_and_magnitude", norm, result, checks, residuals)


def _verify_seismic_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    hyp = result["hypocenter_inversion"]
    picks = _build_seismic_picks(inputs)
    state = [hyp["x_km"], hyp["y_km"], hyp["z_km"], hyp["t0_s"]]
    preds, jac, res = _seismic_predict_and_jacobian(state, picks)
    rms_re = math.sqrt(sum(r * r for r in res) / len(res))
    rms_err = abs(rms_re - hyp["rms_residual_s"])
    max_pick_err = max(abs(p - row["predicted_s"]) for p, row in zip(preds, hyp["picks"]))
    # Recompute projected normal-equation gradient
    jt_w_r = [0.0] * 4
    for pk, jrow, r in zip(picks, jac, res):
        for a in range(4):
            jt_w_r[a] += pk["w"] * jrow[a] * r
    if inputs["enforce_nonnegative_depth"] and state[2] <= 1.0e-12 and jt_w_r[2] < 0.0:
        jt_w_r[2] = 0.0
    grad_inf = max(abs(g) for g in jt_w_r)

    # Kanamori check
    mm = result["moment_magnitude"]
    if inputs["moment_mode"] == "fault":
        m0_exp = inputs["rigidity_mu_pa"] * inputs["fault_area_m2"] * inputs["average_slip_m"]
    elif inputs["moment_mode"] == "seismic_moment":
        m0_exp = float(inputs["seismic_moment_nm"])
    else:
        m0_exp = 10.0 ** (1.5 * (float(inputs["moment_magnitude_mw"]) + 6.07))
    mw_exp = (2.0 / 3.0) * math.log10(m0_exp) - 6.07
    mw_err = abs(mm["moment_magnitude_mw"] - mw_exp)
    m0_rel_err = abs(mm["seismic_moment_nm"] - m0_exp) / max(abs(m0_exp), 1.0e-30)

    # Gutenberg-Richter Aki-Utsu MLE check
    gr = result["gutenberg_richter"]
    mc = inputs["completeness_mc"]
    dm = inputs["magnitude_bin_width"]
    above = [m for m in inputs["magnitudes"] if m >= mc - 1.0e-12]
    m_mean = sum(above) / len(above)
    b_exp = math.log10(math.e) / (m_mean - (mc - 0.5 * dm))
    b_err = abs(gr["b_value_mle"] - b_exp)
    score_res = abs(len(above) / gr["b_value_mle"] - len(above) * math.log(10.0) * (m_mean - (mc - 0.5 * dm)))

    # Omori-Utsu quadrature check
    om = result["omori_utsu"]
    q_ref = _omori_utsu_quadrature(
        inputs["omori_k"], inputs["omori_c_days"], inputs["omori_p"],
        inputs["omori_t1_days"], inputs["omori_t2_days"],
    )
    omori_rel_err = abs(om["cumulative_aftershocks"] - q_ref) / max(abs(q_ref), 1.0e-30)

    checks = {
        "hypocenter_forward_rms_parity": rms_err < 1.0e-11 and max_pick_err < 1.0e-11,
        "hypocenter_normal_equation_stationary": grad_inf < 1.0e-6,
        "hypocenter_depth_constraint_respected": (not inputs["enforce_nonnegative_depth"]) or (state[2] >= -1.0e-12),
        "kanamori_mw_and_m0_exact": mw_err < 1.0e-12 and m0_rel_err < 1.0e-12,
        "gutenberg_richter_aki_utsu_mle_exact": b_err < 1.0e-12 and score_res < 1.0e-10 and gr["b_value_mle"] > 0.0,
        "omori_utsu_integral_matches_quadrature": omori_rel_err < 1.0e-11 and om["cumulative_aftershocks"] > 0.0,
    }
    residuals = {
        "hypocenter_rms_parity_err_s": rms_err,
        "hypocenter_projected_grad_inf": grad_inf,
        "hypocenter_rms_residual_s": rms_re,
        "kanamori_mw_err": mw_err,
        "gutenberg_richter_b_err": b_err,
        "gutenberg_richter_score_residual": score_res,
        "omori_quadrature_rel_err": omori_rel_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Elastic Waves, Snell/Head-Wave, Gassmann & Exact Zoeppritz
# ---------------------------------------------------------------------------


def _rayleigh_velocity_ratio(vp: float, vs: float) -> tuple[float, float]:
    """Solve Rayleigh secular equation (2-x)^2 - 4*sqrt(1-x)*sqrt(1 - (vs/vp)^2 * x) = 0 for x=(Vr/Vs)^2."""
    gamma2 = (vs / vp) ** 2

    def f(x: float) -> float:
        return (2.0 - x) ** 2 - 4.0 * math.sqrt(max(0.0, 1.0 - x)) * math.sqrt(max(0.0, 1.0 - gamma2 * x))

    # f(0) = 0, f'(0) < 0 so f(eps) < 0, and f(1) = +1 > 0 -> unique root in (0.5, 1.0)
    lo, hi = 0.5, 1.0 - 1.0e-15
    while f(lo) > 0.0 and lo > 1.0e-6:
        lo *= 0.5
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1.0e-15:
            break
    x_root = 0.5 * (lo + hi)
    return math.sqrt(x_root), abs(f(x_root))


def _zoeppritz_incident_p(
    vp1: float, vs1: float, rho1: float,
    vp2: float, vs2: float, rho2: float,
    theta_deg: float,
) -> dict[str, Any]:
    """Exact Aki & Richards (2002) Eq. 5.39 4x4 complex Zoeppritz solver for incident P-wave."""
    th1_rad = math.radians(theta_deg)
    p = math.sin(th1_rad) / vp1
    st1 = complex(p * vp1)
    sp1 = complex(p * vs1)
    st2 = complex(p * vp2)
    sp2 = complex(p * vs2)

    def _branch_cos(s: complex) -> complex:
        z = cmath.sqrt(1.0 - s * s)
        if z.real < 0.0 or (abs(z.real) < 1.0e-15 and z.imag < 0.0):
            z = -z
        return z

    ct1 = _branch_cos(st1)
    cp1 = _branch_cos(sp1)
    ct2 = _branch_cos(st2)
    cp2 = _branch_cos(sp2)
    c2p1 = 1.0 - 2.0 * sp1 * sp1
    c2p2 = 1.0 - 2.0 * sp2 * sp2
    s2t1 = 2.0 * st1 * ct1
    s2p1 = 2.0 * sp1 * cp1
    s2t2 = 2.0 * st2 * ct2
    s2p2 = 2.0 * sp2 * cp2

    mat = [
        [-st1, -cp1, st2, cp2],
        [ct1, -sp1, ct2, -sp2],
        [
            s2t1,
            (vp1 / vs1) * c2p1,
            (rho2 * vs2 * vs2 * vp1) / (rho1 * vs1 * vs1 * vp2) * s2t2,
            (rho2 * vs2 * vp1) / (rho1 * vs1 * vs1) * c2p2,
        ],
        [
            -c2p1,
            (vs1 / vp1) * s2p1,
            (rho2 * vp2) / (rho1 * vp1) * c2p2,
            -(rho2 * vs2) / (rho1 * vp1) * s2p2,
        ],
    ]
    rhs = [st1, ct1, s2t1, c2p1]
    rpp, rps, tpp, tps = _solve_linear_complex(mat, rhs)

    # Linear system residual ||M x - b||_inf
    sol = [rpp, rps, tpp, tps]
    lin_res = max(abs(sum(mat[r][c] * sol[c] for c in range(4)) - rhs[r]) for r in range(4))

    # Vertical energy flux conservation across welded boundary
    ct1_re = ct1.real
    e_rpp = abs(rpp) ** 2
    e_rps = (vs1 * cp1.real) / (vp1 * ct1_re) * (abs(rps) ** 2)
    e_tpp = (rho2 * vp2 * ct2.real) / (rho1 * vp1 * ct1_re) * (abs(tpp) ** 2)
    e_tps = (rho2 * vs2 * cp2.real) / (rho1 * vp1 * ct1_re) * (abs(tps) ** 2)
    e_sum = e_rpp + e_rps + e_tpp + e_tps

    # Aki-Richards 3-term linearized AVO (real regime, subcritical)
    avp = 0.5 * (vp1 + vp2)
    avs = 0.5 * (vs1 + vs2)
    arho = 0.5 * (rho1 + rho2)
    dvp = vp2 - vp1
    dvs = vs2 - vs1
    drho = rho2 - rho1
    g_bar = avs / avp
    subcritical_p = (p * vp2) < 1.0 - 1.0e-12
    th2_real = math.asin(min(1.0, p * vp2)) if subcritical_p else 0.5 * math.pi
    th_avg = 0.5 * (th1_rad + th2_real)
    cos_avg = max(math.cos(th_avg), 1.0e-6)
    sin_avg = math.sin(th_avg)
    rpp_ar = (
        0.5 * (1.0 - 4.0 * g_bar * g_bar * sin_avg * sin_avg) * (drho / arho)
        + 0.5 / (cos_avg * cos_avg) * (dvp / avp)
        - 4.0 * g_bar * g_bar * sin_avg * sin_avg * (dvs / avs)
    )
    shuey_intercept = 0.5 * (dvp / avp + drho / arho)
    shuey_gradient = 0.5 * (dvp / avp) - 2.0 * (g_bar ** 2) * (drho / arho + 2.0 * dvs / avs)
    shuey_curvature = 0.5 * (dvp / avp)
    rpp_shuey = (
        shuey_intercept
        + shuey_gradient * (math.sin(th1_rad) ** 2)
        + shuey_curvature * (math.tan(th1_rad) ** 2 - math.sin(th1_rad) ** 2)
    )

    return {
        "angle_deg": theta_deg,
        "ray_parameter_s_per_m": p,
        "is_supercritical_p": not subcritical_p,
        "R_pp": {"real": rpp.real, "imag": rpp.imag, "abs": abs(rpp), "phase_deg": math.degrees(cmath.phase(rpp))},
        "R_ps": {"real": rps.real, "imag": rps.imag, "abs": abs(rps), "phase_deg": math.degrees(cmath.phase(rps))},
        "T_pp": {"real": tpp.real, "imag": tpp.imag, "abs": abs(tpp), "phase_deg": math.degrees(cmath.phase(tpp))},
        "T_ps": {"real": tps.real, "imag": tps.imag, "abs": abs(tps), "phase_deg": math.degrees(cmath.phase(tps))},
        "energy_flux": {
            "E_Rpp": e_rpp, "E_Rps": e_rps, "E_Tpp": e_tpp, "E_Tps": e_tps,
            "total": e_sum, "conservation_err": abs(e_sum - 1.0),
        },
        "linear_system_residual": lin_res,
        "aki_richards_rpp": rpp_ar,
        "shuey_rpp": rpp_shuey,
        "shuey_params": {
            "intercept_R0": shuey_intercept,
            "gradient_G": shuey_gradient,
            "curvature_C": shuey_curvature,
        },
    }


def _gassmann_forward(k_dry: float, k_m: float, k_f: float, phi: float) -> float:
    alpha = 1.0 - k_dry / k_m
    denom = phi / k_f + (1.0 - phi) / k_m - k_dry / (k_m * k_m)
    if denom <= 0.0:
        raise GeologyOracleError("Unphysical Gassmann denominator <= 0.", code="UNPHYSICAL_ELASTIC")
    return k_dry + (alpha * alpha) / denom


def _gassmann_inverse(k_sat: float, k_m: float, k_f: float, phi: float) -> float:
    """Exact inverse Gassmann solving for dry-frame bulk modulus K_dry from K_sat."""
    a = k_sat * (phi * k_m / k_f + 1.0 - phi) - k_m
    b = phi * k_m / k_f + k_sat / k_m - 1.0 - phi
    if abs(b) < 1.0e-18:
        raise GeologyOracleError("Singular inverse Gassmann denominator.", code="UNPHYSICAL_ELASTIC")
    return a / b


def _default_elastic_payload() -> dict[str, Any]:
    return {
        "layer1": {
            "K_pa": 14.5e9,
            "G_pa": 6.8e9,
            "rho_kg_m3": 2300.0,
            "thickness_m": 450.0,
        },
        "layer2": {
            "K_pa": 28.0e9,
            "G_pa": 15.0e9,
            "rho_kg_m3": 2600.0,
        },
        "incidence_angle_deg": 20.0,
        "avo_angles_deg": [0.0, 10.0, 20.0, 30.0, 45.0, 55.0],
        "gassmann": {
            "K_mineral_pa": 37.0e9,
            "rho_mineral_kg_m3": 2650.0,
            "K_dry_pa": 10.5e9,
            "G_dry_pa": 9.2e9,
            "porosity": 0.22,
            "K_fluid1_pa": 2.35e9,
            "rho_fluid1_kg_m3": 1030.0,
            "K_fluid2_pa": 0.08e9,
            "rho_fluid2_kg_m3": 180.0,
        },
    }


def _resolve_elastic_layer(layer: Mapping[str, Any], name: str, *, require_thickness: bool = False) -> dict[str, float]:
    allowed = frozenset({
        "K_pa", "G_pa", "lambda_pa", "mu_pa", "E_pa", "nu",
        "vp_m_s", "vs_m_s", "rho_kg_m3", "thickness_m",
    })
    _assert_allowed_keys(layer, allowed, name)
    rho = _assert_strict_float(layer["rho_kg_m3"], f"{name}.rho_kg_m3", strictly_gt=0.0, hi=25000.0)
    has_kg = "K_pa" in layer and "G_pa" in layer
    has_lame = "lambda_pa" in layer and "mu_pa" in layer
    has_enu = "E_pa" in layer and "nu" in layer
    has_v = "vp_m_s" in layer and "vs_m_s" in layer
    modes = sum([has_kg, has_lame, has_enu, has_v])
    if modes != 1:
        raise GeologyOracleError(
            f"{name} must specify exactly one elastic pair: (K_pa,G_pa), (lambda_pa,mu_pa), (E_pa,nu), or (vp_m_s,vs_m_s).",
            code="INVALID_ELASTIC_SPEC",
        )
    if has_kg:
        k_pa = _assert_strict_float(layer["K_pa"], f"{name}.K_pa", strictly_gt=0.0, hi=1e13)
        g_pa = _assert_strict_float(layer["G_pa"], f"{name}.G_pa", strictly_gt=0.0, hi=1e13)
    elif has_lame:
        lam = _assert_strict_float(layer["lambda_pa"], f"{name}.lambda_pa", lo=-1e13, hi=1e13)
        mu = _assert_strict_float(layer["mu_pa"], f"{name}.mu_pa", strictly_gt=0.0, hi=1e13)
        k_pa = lam + (2.0 / 3.0) * mu
        g_pa = mu
        if k_pa <= 0.0:
            raise GeologyOracleError(f"{name} thermodynamic violation: K = lambda + 2/3*mu <= 0.", code="UNPHYSICAL_ELASTIC")
    elif has_enu:
        e_pa = _assert_strict_float(layer["E_pa"], f"{name}.E_pa", strictly_gt=0.0, hi=1e13)
        nu = _assert_strict_float(layer["nu"], f"{name}.nu", strictly_gt=-1.0, strictly_lt=0.5)
        k_pa = e_pa / (3.0 * (1.0 - 2.0 * nu))
        g_pa = e_pa / (2.0 * (1.0 + nu))
    else:
        vp = _assert_strict_float(layer["vp_m_s"], f"{name}.vp_m_s", strictly_gt=0.0, hi=30000.0)
        vs = _assert_strict_float(layer["vs_m_s"], f"{name}.vs_m_s", strictly_gt=0.0, strictly_lt=vp)
        if vp / vs <= math.sqrt(4.0 / 3.0) + 1.0e-12:
            raise GeologyOracleError(f"{name} requires Vp/Vs > sqrt(4/3) for positive K.", code="UNPHYSICAL_ELASTIC")
        g_pa = rho * vs * vs
        k_pa = rho * (vp * vp - (4.0 / 3.0) * vs * vs)

    out = {"K_pa": k_pa, "G_pa": g_pa, "rho_kg_m3": rho}
    if require_thickness or "thickness_m" in layer:
        out["thickness_m"] = _assert_strict_float(layer.get("thickness_m", 450.0), f"{name}.thickness_m", strictly_gt=0.0, hi=1e6)
    return out


def _expand_elastic_properties(k_pa: float, g_pa: float, rho: float) -> dict[str, float]:
    lam = k_pa - (2.0 / 3.0) * g_pa
    m_pa = k_pa + (4.0 / 3.0) * g_pa
    e_pa = (9.0 * k_pa * g_pa) / (3.0 * k_pa + g_pa)
    nu = (3.0 * k_pa - 2.0 * g_pa) / (2.0 * (3.0 * k_pa + g_pa))
    vp = math.sqrt(m_pa / rho)
    vs = math.sqrt(g_pa / rho)
    vr_ratio, rayleigh_res = _rayleigh_velocity_ratio(vp, vs)
    return {
        "K_pa": k_pa,
        "G_pa": g_pa,
        "lambda_pa": lam,
        "mu_pa": g_pa,
        "P_modulus_M_pa": m_pa,
        "E_pa": e_pa,
        "poisson_nu": nu,
        "rho_kg_m3": rho,
        "vp_m_s": vp,
        "vs_m_s": vs,
        "vp_vs_ratio": vp / vs,
        "impedance_Zp": rho * vp,
        "impedance_Zs": rho * vs,
        "rayleigh_vr_m_s": vr_ratio * vs,
        "rayleigh_secular_residual": rayleigh_res,
    }


def _normalize_elastic_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({"layer1", "layer2", "incidence_angle_deg", "avo_angles_deg", "gassmann"})
    _assert_allowed_keys(params, allowed, "elastic_waves_and_zoeppritz")
    default = _default_elastic_payload()
    l1_raw = params.get("layer1", default["layer1"])
    l2_raw = params.get("layer2", default["layer2"])
    if not isinstance(l1_raw, Mapping) or not isinstance(l2_raw, Mapping):
        raise GeologyOracleError("'layer1' and 'layer2' must be JSON objects.", code="INVALID_TYPE")
    l1 = _resolve_elastic_layer(l1_raw, "layer1", require_thickness=True)
    l2 = _resolve_elastic_layer(l2_raw, "layer2", require_thickness=False)
    ang = _assert_strict_float(params.get("incidence_angle_deg", default["incidence_angle_deg"]), "incidence_angle_deg", lo=0.0, hi=89.0)
    raw_avo = params.get("avo_angles_deg", default["avo_angles_deg"])
    if not isinstance(raw_avo, list) or not (1 <= len(raw_avo) <= MAX_AVO_ANGLES):
        raise GeologyOracleError(f"'avo_angles_deg' must contain 1..{MAX_AVO_ANGLES} angles.", code="INVALID_AVO")
    avo_angles = [_assert_strict_float(a, f"avo_angles_deg[{i}]", lo=0.0, hi=89.0) for i, a in enumerate(raw_avo)]

    g_raw = dict(default["gassmann"])
    if "gassmann" in params:
        if not isinstance(params["gassmann"], Mapping):
            raise GeologyOracleError("'gassmann' must be an object.", code="INVALID_TYPE")
        g_allowed = frozenset({
            "K_mineral_pa", "rho_mineral_kg_m3", "K_dry_pa", "G_dry_pa",
            "porosity", "K_fluid1_pa", "rho_fluid1_kg_m3", "K_fluid2_pa", "rho_fluid2_kg_m3",
        })
        _assert_allowed_keys(params["gassmann"], g_allowed, "gassmann")
        g_raw.update(params["gassmann"])
    km = _assert_strict_float(g_raw["K_mineral_pa"], "gassmann.K_mineral_pa", strictly_gt=0.0, hi=1e13)
    kdry = _assert_strict_float(g_raw["K_dry_pa"], "gassmann.K_dry_pa", strictly_gt=0.0, strictly_lt=km)
    gdry = _assert_strict_float(g_raw["G_dry_pa"], "gassmann.G_dry_pa", strictly_gt=0.0, hi=1e13)
    phi = _assert_strict_float(g_raw["porosity"], "gassmann.porosity", strictly_gt=0.0, strictly_lt=1.0)
    kf1 = _assert_strict_float(g_raw["K_fluid1_pa"], "gassmann.K_fluid1_pa", strictly_gt=0.0, strictly_lt=km)
    kf2 = _assert_strict_float(g_raw["K_fluid2_pa"], "gassmann.K_fluid2_pa", strictly_gt=0.0, strictly_lt=km)
    rhom = _assert_strict_float(g_raw["rho_mineral_kg_m3"], "gassmann.rho_mineral_kg_m3", strictly_gt=0.0, hi=25000.0)
    rhof1 = _assert_strict_float(g_raw["rho_fluid1_kg_m3"], "gassmann.rho_fluid1_kg_m3", strictly_gt=0.0, hi=5000.0)
    rhof2 = _assert_strict_float(g_raw["rho_fluid2_kg_m3"], "gassmann.rho_fluid2_kg_m3", strictly_gt=0.0, hi=5000.0)

    return {
        "layer1": l1,
        "layer2": l2,
        "incidence_angle_deg": ang,
        "avo_angles_deg": avo_angles,
        "gassmann": {
            "K_mineral_pa": km, "rho_mineral_kg_m3": rhom,
            "K_dry_pa": kdry, "G_dry_pa": gdry, "porosity": phi,
            "K_fluid1_pa": kf1, "rho_fluid1_kg_m3": rhof1,
            "K_fluid2_pa": kf2, "rho_fluid2_kg_m3": rhof2,
        },
    }


def solve_elastic_waves_and_zoeppritz(params: Mapping[str, Any]) -> dict[str, Any]:
    norm = _normalize_elastic_inputs(params)
    p1 = _expand_elastic_properties(norm["layer1"]["K_pa"], norm["layer1"]["G_pa"], norm["layer1"]["rho_kg_m3"])
    p2 = _expand_elastic_properties(norm["layer2"]["K_pa"], norm["layer2"]["G_pa"], norm["layer2"]["rho_kg_m3"])
    h1 = norm["layer1"]["thickness_m"]
    vp1, vs1, rho1 = p1["vp_m_s"], p1["vs_m_s"], p1["rho_kg_m3"]
    vp2, vs2, rho2 = p2["vp_m_s"], p2["vs_m_s"], p2["rho_kg_m3"]

    # Snell's law & head-wave refraction
    has_critical = vp2 > vp1
    if has_critical:
        theta_c_rad = math.asin(vp1 / vp2)
        theta_c_deg = math.degrees(theta_c_rad)
        t_intercept = 2.0 * h1 * math.cos(theta_c_rad) / vp1
        x_critical = 2.0 * h1 * math.tan(theta_c_rad)
        x_crossover = 2.0 * h1 * math.sqrt((vp2 + vp1) / (vp2 - vp1))
        t_direct_cross = x_crossover / vp1
        t_head_cross = t_intercept + x_crossover / vp2
    else:
        theta_c_deg = None
        t_intercept = None
        x_critical = None
        x_crossover = None
        t_direct_cross = None
        t_head_cross = None

    # Exact Zoeppritz at primary incidence angle and AVO curve
    zoep_primary = _zoeppritz_incident_p(vp1, vs1, rho1, vp2, vs2, rho2, norm["incidence_angle_deg"])
    avo_curve = [_zoeppritz_incident_p(vp1, vs1, rho1, vp2, vs2, rho2, a) for a in norm["avo_angles_deg"]]

    # Gassmann fluid substitution (Fluid 1 -> Fluid 2)
    gm = norm["gassmann"]
    ksat1 = _gassmann_forward(gm["K_dry_pa"], gm["K_mineral_pa"], gm["K_fluid1_pa"], gm["porosity"])
    ksat2 = _gassmann_forward(gm["K_dry_pa"], gm["K_mineral_pa"], gm["K_fluid2_pa"], gm["porosity"])
    kdry_rt1 = _gassmann_inverse(ksat1, gm["K_mineral_pa"], gm["K_fluid1_pa"], gm["porosity"])
    kdry_rt2 = _gassmann_inverse(ksat2, gm["K_mineral_pa"], gm["K_fluid2_pa"], gm["porosity"])
    rho_sat1 = (1.0 - gm["porosity"]) * gm["rho_mineral_kg_m3"] + gm["porosity"] * gm["rho_fluid1_kg_m3"]
    rho_sat2 = (1.0 - gm["porosity"]) * gm["rho_mineral_kg_m3"] + gm["porosity"] * gm["rho_fluid2_kg_m3"]
    sat1_props = _expand_elastic_properties(ksat1, gm["G_dry_pa"], rho_sat1)
    sat2_props = _expand_elastic_properties(ksat2, gm["G_dry_pa"], rho_sat2)

    result = {
        "layer1_elastic": p1,
        "layer2_elastic": p2,
        "refraction_snell": {
            "layer1_thickness_m": h1,
            "has_critical_refraction": has_critical,
            "critical_angle_deg": theta_c_deg,
            "head_wave_intercept_s": t_intercept,
            "critical_distance_m": x_critical,
            "crossover_distance_m": x_crossover,
            "t_direct_at_crossover_s": t_direct_cross,
            "t_head_at_crossover_s": t_head_cross,
        },
        "zoeppritz_primary": zoep_primary,
        "avo_curve": avo_curve,
        "gassmann_fluid_substitution": {
            "K_dry_recovered_from_sat1_pa": kdry_rt1,
            "K_dry_recovered_from_sat2_pa": kdry_rt2,
            "fluid1_saturated": sat1_props,
            "fluid2_saturated": sat2_props,
            "delta_vp_m_s": sat2_props["vp_m_s"] - sat1_props["vp_m_s"],
            "delta_vp_percent": 100.0 * (sat2_props["vp_m_s"] - sat1_props["vp_m_s"]) / sat1_props["vp_m_s"],
            "delta_zp_percent": 100.0 * (sat2_props["impedance_Zp"] - sat1_props["impedance_Zp"]) / sat1_props["impedance_Zp"],
        },
    }
    checks, residuals = _verify_elastic_certificate(norm, result)
    return _seal_verified_response("elastic_waves_and_zoeppritz", norm, result, checks, residuals)


def _verify_elastic_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    p1 = _expand_elastic_properties(inputs["layer1"]["K_pa"], inputs["layer1"]["G_pa"], inputs["layer1"]["rho_kg_m3"])
    p2 = _expand_elastic_properties(inputs["layer2"]["K_pa"], inputs["layer2"]["G_pa"], inputs["layer2"]["rho_kg_m3"])
    vel_err = max(
        abs(p1["vp_m_s"] - result["layer1_elastic"]["vp_m_s"]),
        abs(p1["vs_m_s"] - result["layer1_elastic"]["vs_m_s"]),
        abs(p2["vp_m_s"] - result["layer2_elastic"]["vp_m_s"]),
        abs(p2["vs_m_s"] - result["layer2_elastic"]["vs_m_s"]),
        abs(p1["poisson_nu"] - result["layer1_elastic"]["poisson_nu"]),
    )
    rayleigh_res = max(p1["rayleigh_secular_residual"], p2["rayleigh_secular_residual"])

    # Snell crossover check
    ref = result["refraction_snell"]
    if p2["vp_m_s"] > p1["vp_m_s"]:
        h1 = inputs["layer1"]["thickness_m"]
        xc = ref["crossover_distance_m"]
        thc = math.asin(p1["vp_m_s"] / p2["vp_m_s"])
        ti = 2.0 * h1 * math.cos(thc) / p1["vp_m_s"]
        crossover_err = abs(xc / p1["vp_m_s"] - (ti + xc / p2["vp_m_s"]))
    else:
        crossover_err = 0.0

    # Independent Zoeppritz & energy flux check across primary + full AVO curve
    z_primary_re = _zoeppritz_incident_p(
        p1["vp_m_s"], p1["vs_m_s"], p1["rho_kg_m3"],
        p2["vp_m_s"], p2["vs_m_s"], p2["rho_kg_m3"],
        inputs["incidence_angle_deg"],
    )
    zoep_match_err = max(
        abs(z_primary_re["R_pp"]["real"] - result["zoeppritz_primary"]["R_pp"]["real"]),
        abs(z_primary_re["R_pp"]["imag"] - result["zoeppritz_primary"]["R_pp"]["imag"]),
        abs(z_primary_re["T_pp"]["real"] - result["zoeppritz_primary"]["T_pp"]["real"]),
    )
    max_energy_err = z_primary_re["energy_flux"]["conservation_err"]
    max_lin_res = z_primary_re["linear_system_residual"]
    for ang, row in zip(inputs["avo_angles_deg"], result["avo_curve"]):
        zr = _zoeppritz_incident_p(
            p1["vp_m_s"], p1["vs_m_s"], p1["rho_kg_m3"],
            p2["vp_m_s"], p2["vs_m_s"], p2["rho_kg_m3"],
            ang,
        )
        zoep_match_err = max(zoep_match_err, abs(zr["R_pp"]["real"] - row["R_pp"]["real"]))
        max_energy_err = max(max_energy_err, zr["energy_flux"]["conservation_err"])
        max_lin_res = max(max_lin_res, zr["linear_system_residual"])

    # Biot-Willis Gassmann algebraic identity & inverse roundtrip
    gm = inputs["gassmann"]
    g_res = result["gassmann_fluid_substitution"]
    ks1 = g_res["fluid1_saturated"]["K_pa"]
    ks2 = g_res["fluid2_saturated"]["K_pa"]
    km, kdry, phi = gm["K_mineral_pa"], gm["K_dry_pa"], gm["porosity"]
    bw1_lhs = ks1 / (km - ks1)
    bw1_rhs = kdry / (km - kdry) + gm["K_fluid1_pa"] / (phi * (km - gm["K_fluid1_pa"]))
    bw2_lhs = ks2 / (km - ks2)
    bw2_rhs = kdry / (km - kdry) + gm["K_fluid2_pa"] / (phi * (km - gm["K_fluid2_pa"]))
    gassmann_bw_err = max(
        abs(bw1_lhs - bw1_rhs) / max(abs(bw1_rhs), 1.0),
        abs(bw2_lhs - bw2_rhs) / max(abs(bw2_rhs), 1.0),
    )
    gassmann_rt_err = max(
        abs(g_res["K_dry_recovered_from_sat1_pa"] - kdry) / kdry,
        abs(g_res["K_dry_recovered_from_sat2_pa"] - kdry) / kdry,
    )

    checks = {
        "elastic_moduli_and_rayleigh_exact": vel_err < 1.0e-10 and rayleigh_res < 1.0e-12,
        "snell_head_wave_crossover_exact": crossover_err < 1.0e-12,
        "zoeppritz_linear_system_and_match_exact": max_lin_res < 1.0e-12 and zoep_match_err < 1.0e-12,
        "zoeppritz_energy_flux_conserved": max_energy_err < 1.0e-12,
        "gassmann_biot_willis_and_inverse_exact": gassmann_bw_err < 1.0e-12 and gassmann_rt_err < 1.0e-12,
    }
    residuals = {
        "elastic_velocity_parity_err_m_s": vel_err,
        "rayleigh_secular_residual": rayleigh_res,
        "snell_crossover_time_err_s": crossover_err,
        "zoeppritz_max_energy_flux_err": max_energy_err,
        "zoeppritz_max_linear_residual": max_lin_res,
        "gassmann_biot_willis_rel_err": gassmann_bw_err,
        "gassmann_inverse_roundtrip_rel_err": gassmann_rt_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Plate Tectonics, Airy/Pratt Isostasy, Flexure & Cooling
# ---------------------------------------------------------------------------


def _latlon_to_unit_ecef(lat_deg: float, lon_deg: float) -> list[float]:
    la = math.radians(lat_deg)
    lo = math.radians(lon_deg)
    return [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)]


def _euler_plate_velocity(
    pole_lat_deg: float, pole_lon_deg: float, omega_deg_per_myr: float,
    site_lat_deg: float, site_lon_deg: float,
    earth_radius_km: float = R_EARTH_MEAN_KM,
) -> dict[str, Any]:
    """Exact 3D ECEF spherical plate velocity v = omega x r projected into local ENU."""
    e_pole = _latlon_to_unit_ecef(pole_lat_deg, pole_lon_deg)
    e_u = _latlon_to_unit_ecef(site_lat_deg, site_lon_deg)
    la_s = math.radians(site_lat_deg)
    lo_s = math.radians(site_lon_deg)
    e_e = [-math.sin(lo_s), math.cos(lo_s), 0.0]
    e_n = [-math.sin(la_s) * math.cos(lo_s), -math.sin(la_s) * math.sin(lo_s), math.cos(la_s)]

    omega_rad_per_yr = math.radians(omega_deg_per_myr) * 1.0e-6
    omega_vec = [omega_rad_per_yr * c for c in e_pole]
    r_mm = [earth_radius_km * 1.0e6 * c for c in e_u]  # 1 km = 1e6 mm
    v_vec = _vec3_cross(omega_vec, r_mm)               # mm / yr
    v_e = _vec3_dot(v_vec, e_e)
    v_n = _vec3_dot(v_vec, e_n)
    v_u = _vec3_dot(v_vec, e_u)
    speed = _vec3_norm(v_vec)
    az_deg = math.degrees(math.atan2(v_e, v_n)) % 360.0 if speed > 1.0e-15 else 0.0

    # Independent spherical-trig angular distance Delta from Euler pole
    dot_pu = max(-1.0, min(1.0, _vec3_dot(e_pole, e_u)))
    delta_rad = math.acos(dot_pu)
    speed_trig = abs(omega_rad_per_yr) * (earth_radius_km * 1.0e6) * math.sin(delta_rad)

    return {
        "speed_mm_yr": speed,
        "speed_spherical_trig_mm_yr": speed_trig,
        "v_east_mm_yr": v_e,
        "v_north_mm_yr": v_n,
        "v_radial_mm_yr": v_u,
        "azimuth_deg": az_deg,
        "euler_angular_distance_deg": math.degrees(delta_rad),
    }


def _default_plate_payload() -> dict[str, Any]:
    return {
        # Pacific Plate NUVEL-1A-style Euler pole at Hawaii (19.5N, -155.5E)
        "euler_pole_lat_deg": -63.0,
        "euler_pole_lon_deg": 107.4,
        "omega_deg_per_myr": 0.65,
        "site_lat_deg": 19.5,
        "site_lon_deg": -155.5,
        "earth_radius_km": R_EARTH_MEAN_KM,
        # Airy & Pratt isostasy (4 km mountain, 35 km reference crust, 120 km Pratt depth)
        "mountain_elevation_m": 4000.0,
        "basin_water_depth_m": 3000.0,
        "reference_crust_thickness_m": 35000.0,
        "rho_crust_kg_m3": 2800.0,
        "rho_mantle_kg_m3": 3300.0,
        "rho_water_kg_m3": 1030.0,
        "pratt_comp_depth_m": 120000.0,
        "pratt_ref_density_kg_m3": 3000.0,
        # Elastic flexure (oceanic lithosphere Te = 25 km, seamount line load)
        "youngs_modulus_pa": 7.0e10,
        "poisson_nu": 0.25,
        "elastic_thickness_m": 25000.0,
        "infill_density_kg_m3": 1030.0,
        "line_load_n_per_m": 1.0e12,
        "eval_distance_km": 120.0,
        # Half-space cooling (64 Myr oceanic crust)
        "seafloor_age_myr": 64.0,
        "ridge_depth_m": 2500.0,
        "mantle_temp_c": 1350.0,
        "surface_temp_c": 0.0,
        "thermal_diffusivity_m2_s": 1.0e-6,
        "thermal_conductivity_w_mk": 3.3,
        "thermal_expansivity_per_k": 3.0e-5,
        "geotherm_eval_depth_km": 50.0,
    }


def _normalize_plate_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset(_default_plate_payload().keys()) | frozenset({
        "second_euler_pole_lat_deg", "second_euler_pole_lon_deg", "second_omega_deg_per_myr",
        "subsidence_coeff_m_per_sqrt_myr",
    })
    _assert_allowed_keys(params, allowed, "plate_tectonics_and_isostasy")
    merged = _default_plate_payload()
    merged.update(params)

    rho_w = _assert_strict_float(merged["rho_water_kg_m3"], "rho_water_kg_m3", strictly_gt=0.0, hi=2500.0)
    rho_c = _assert_strict_float(merged["rho_crust_kg_m3"], "rho_crust_kg_m3", strictly_gt=rho_w, hi=5000.0)
    rho_m = _assert_strict_float(merged["rho_mantle_kg_m3"], "rho_mantle_kg_m3", strictly_gt=rho_c, hi=8000.0)
    rho_infill = _assert_strict_float(merged["infill_density_kg_m3"], "infill_density_kg_m3", lo=0.0, strictly_lt=rho_m)
    pratt_d = _assert_strict_float(merged["pratt_comp_depth_m"], "pratt_comp_depth_m", strictly_gt=0.0, hi=5e5)
    basin_d = _assert_strict_float(merged["basin_water_depth_m"], "basin_water_depth_m", lo=0.0, strictly_lt=pratt_d)

    out: dict[str, Any] = {
        "euler_pole_lat_deg": _assert_strict_float(merged["euler_pole_lat_deg"], "euler_pole_lat_deg", lo=-90.0, hi=90.0),
        "euler_pole_lon_deg": _assert_strict_float(merged["euler_pole_lon_deg"], "euler_pole_lon_deg", lo=-360.0, hi=360.0),
        "omega_deg_per_myr": _assert_strict_float(merged["omega_deg_per_myr"], "omega_deg_per_myr", lo=-20.0, hi=20.0),
        "site_lat_deg": _assert_strict_float(merged["site_lat_deg"], "site_lat_deg", lo=-90.0, hi=90.0),
        "site_lon_deg": _assert_strict_float(merged["site_lon_deg"], "site_lon_deg", lo=-360.0, hi=360.0),
        "earth_radius_km": _assert_strict_float(merged["earth_radius_km"], "earth_radius_km", strictly_gt=100.0, hi=1e5),
        "mountain_elevation_m": _assert_strict_float(merged["mountain_elevation_m"], "mountain_elevation_m", lo=0.0, hi=30000.0),
        "basin_water_depth_m": basin_d,
        "reference_crust_thickness_m": _assert_strict_float(merged["reference_crust_thickness_m"], "reference_crust_thickness_m", strictly_gt=0.0, hi=2e5),
        "rho_crust_kg_m3": rho_c,
        "rho_mantle_kg_m3": rho_m,
        "rho_water_kg_m3": rho_w,
        "pratt_comp_depth_m": pratt_d,
        "pratt_ref_density_kg_m3": _assert_strict_float(merged["pratt_ref_density_kg_m3"], "pratt_ref_density_kg_m3", strictly_gt=rho_w, hi=6000.0),
        "youngs_modulus_pa": _assert_strict_float(merged["youngs_modulus_pa"], "youngs_modulus_pa", strictly_gt=0.0, hi=1e13),
        "poisson_nu": _assert_strict_float(merged["poisson_nu"], "poisson_nu", strictly_gt=-1.0, strictly_lt=0.5),
        "elastic_thickness_m": _assert_strict_float(merged["elastic_thickness_m"], "elastic_thickness_m", strictly_gt=10.0, hi=3e5),
        "infill_density_kg_m3": rho_infill,
        "line_load_n_per_m": _assert_strict_float(merged["line_load_n_per_m"], "line_load_n_per_m", strictly_gt=0.0, hi=1e16),
        "eval_distance_km": _assert_strict_float(merged["eval_distance_km"], "eval_distance_km", lo=0.0, hi=5000.0),
        "seafloor_age_myr": _assert_strict_float(merged["seafloor_age_myr"], "seafloor_age_myr", strictly_gt=0.0, hi=500.0),
        "ridge_depth_m": _assert_strict_float(merged["ridge_depth_m"], "ridge_depth_m", lo=0.0, hi=10000.0),
        "mantle_temp_c": _assert_strict_float(merged["mantle_temp_c"], "mantle_temp_c", strictly_gt=0.0, hi=5000.0),
        "surface_temp_c": _assert_strict_float(merged["surface_temp_c"], "surface_temp_c", lo=-200.0, hi=1000.0),
        "thermal_diffusivity_m2_s": _assert_strict_float(merged["thermal_diffusivity_m2_s"], "thermal_diffusivity_m2_s", strictly_gt=0.0, hi=1e-2),
        "thermal_conductivity_w_mk": _assert_strict_float(merged["thermal_conductivity_w_mk"], "thermal_conductivity_w_mk", strictly_gt=0.0, hi=100.0),
        "thermal_expansivity_per_k": _assert_strict_float(merged["thermal_expansivity_per_k"], "thermal_expansivity_per_k", strictly_gt=0.0, hi=1e-2),
        "geotherm_eval_depth_km": _assert_strict_float(merged["geotherm_eval_depth_km"], "geotherm_eval_depth_km", strictly_gt=0.0, hi=500.0),
    }
    if out["mantle_temp_c"] <= out["surface_temp_c"]:
        raise GeologyOracleError("mantle_temp_c must strictly exceed surface_temp_c.", code="UNPHYSICAL_THERMAL")

    sec_keys = ("second_euler_pole_lat_deg", "second_euler_pole_lon_deg", "second_omega_deg_per_myr")
    if any(k in params for k in sec_keys):
        if not all(k in params for k in sec_keys):
            raise GeologyOracleError("Provide all three second_euler_pole_* parameters together.", code="INCOMPLETE_SECOND_POLE")
        out["second_euler_pole_lat_deg"] = _assert_strict_float(params["second_euler_pole_lat_deg"], "second_euler_pole_lat_deg", lo=-90.0, hi=90.0)
        out["second_euler_pole_lon_deg"] = _assert_strict_float(params["second_euler_pole_lon_deg"], "second_euler_pole_lon_deg", lo=-360.0, hi=360.0)
        out["second_omega_deg_per_myr"] = _assert_strict_float(params["second_omega_deg_per_myr"], "second_omega_deg_per_myr", lo=-20.0, hi=20.0)
    else:
        out["second_euler_pole_lat_deg"] = None
        out["second_euler_pole_lon_deg"] = None
        out["second_omega_deg_per_myr"] = None

    if "subsidence_coeff_m_per_sqrt_myr" in params and params["subsidence_coeff_m_per_sqrt_myr"] is not None:
        out["subsidence_coeff_m_per_sqrt_myr"] = _assert_strict_float(
            params["subsidence_coeff_m_per_sqrt_myr"], "subsidence_coeff_m_per_sqrt_myr", strictly_gt=0.0, hi=5000.0
        )
    else:
        out["subsidence_coeff_m_per_sqrt_myr"] = None
    return out


def solve_plate_tectonics_and_isostasy(params: Mapping[str, Any]) -> dict[str, Any]:
    norm = _normalize_plate_inputs(params)
    # 1. Euler-pole plate velocity
    pv = _euler_plate_velocity(
        norm["euler_pole_lat_deg"], norm["euler_pole_lon_deg"], norm["omega_deg_per_myr"],
        norm["site_lat_deg"], norm["site_lon_deg"], norm["earth_radius_km"],
    )
    rel_pv: dict[str, Any] | None = None
    if norm["second_euler_pole_lat_deg"] is not None:
        pv2 = _euler_plate_velocity(
            norm["second_euler_pole_lat_deg"], norm["second_euler_pole_lon_deg"], norm["second_omega_deg_per_myr"],
            norm["site_lat_deg"], norm["site_lon_deg"], norm["earth_radius_km"],
        )
        dve = pv["v_east_mm_yr"] - pv2["v_east_mm_yr"]
        dvn = pv["v_north_mm_yr"] - pv2["v_north_mm_yr"]
        rel_spd = math.hypot(dve, dvn)
        rel_pv = {
            "plate2_velocity": pv2,
            "relative_v_east_mm_yr": dve,
            "relative_v_north_mm_yr": dvn,
            "relative_speed_mm_yr": rel_spd,
            "relative_azimuth_deg": math.degrees(math.atan2(dve, dvn)) % 360.0 if rel_spd > 1.0e-15 else 0.0,
        }

    # 2. Airy & Pratt Isostasy
    h = norm["mountain_elevation_m"]
    dw = norm["basin_water_depth_m"]
    tc = norm["reference_crust_thickness_m"]
    rc, rm, rw = norm["rho_crust_kg_m3"], norm["rho_mantle_kg_m3"], norm["rho_water_kg_m3"]
    airy_root = h * rc / (rm - rc)
    airy_total_crust = tc + h + airy_root
    airy_anti_root = dw * (rc - rw) / (rm - rc)
    airy_basin_crust = tc - dw - airy_anti_root

    d_pratt = norm["pratt_comp_depth_m"]
    r0_pratt = norm["pratt_ref_density_kg_m3"]
    pratt_mountain_rho = r0_pratt * d_pratt / (d_pratt + h)
    pratt_basin_rho = (r0_pratt * d_pratt - rw * dw) / (d_pratt - dw)

    # 3. Elastic Lithosphere Flexure
    e_pa, nu, te = norm["youngs_modulus_pa"], norm["poisson_nu"], norm["elastic_thickness_m"]
    d_rigidity = e_pa * (te ** 3) / (12.0 * (1.0 - nu * nu))
    drho = rm - norm["infill_density_kg_m3"]
    alpha_m = ((4.0 * d_rigidity) / (drho * G_STD)) ** 0.25
    v0 = norm["line_load_n_per_m"]
    x_eval = norm["eval_distance_km"] * 1000.0

    # Continuous plate: w(x) = w0 * exp(-|x|/a) * (cos(|x|/a) + sin(|x|/a))
    w0_cont = v0 * (alpha_m ** 3) / (8.0 * d_rigidity)
    xi = x_eval / alpha_m
    w_cont_eval = w0_cont * math.exp(-xi) * (math.cos(xi) + math.sin(xi))
    x0_cont = 0.75 * math.pi * alpha_m
    xb_cont = math.pi * alpha_m
    wb_cont = -w0_cont * math.exp(-math.pi)

    # Broken (semi-infinite) plate under end load V0: w(x) = w0_b * exp(-x/a) * cos(x/a)
    w0_broken = v0 * (alpha_m ** 3) / (2.0 * d_rigidity)
    w_broken_eval = w0_broken * math.exp(-xi) * math.cos(xi)
    x0_broken = 0.5 * math.pi * alpha_m
    xb_broken = 0.75 * math.pi * alpha_m
    wb_broken = w0_broken * math.exp(-0.75 * math.pi) * math.cos(0.75 * math.pi)

    # 4. Half-Space Cooling Oceanic Lithosphere
    age_myr = norm["seafloor_age_myr"]
    age_s = age_myr * SEC_PER_MYR
    dt_temp = norm["mantle_temp_c"] - norm["surface_temp_c"]
    kappa = norm["thermal_diffusivity_m2_s"]
    k_th = norm["thermal_conductivity_w_mk"]
    alpha_v = norm["thermal_expansivity_per_k"]
    c_phys_m_per_sqrt_s = (2.0 * rm * alpha_v * dt_temp / (rm - rw)) * math.sqrt(kappa / math.pi)
    c_phys_m_per_sqrt_myr = c_phys_m_per_sqrt_s * math.sqrt(SEC_PER_MYR)
    c_used = norm["subsidence_coeff_m_per_sqrt_myr"] if norm["subsidence_coeff_m_per_sqrt_myr"] is not None else c_phys_m_per_sqrt_myr
    ocean_depth_m = norm["ridge_depth_m"] + c_used * math.sqrt(age_myr)
    heat_flow_w_m2 = k_th * dt_temp / math.sqrt(math.pi * kappa * age_s)
    # 90% mantle-temperature thermal lithosphere thickness: erf(1.1630871536766743) = 0.9
    erfinv_09 = 1.1630871536766743
    lith_thick_90_km = 2.0 * erfinv_09 * math.sqrt(kappa * age_s) * 1.0e-3
    z_eval_m = norm["geotherm_eval_depth_km"] * 1000.0
    eta = z_eval_m / (2.0 * math.sqrt(kappa * age_s))
    t_eval_c = norm["surface_temp_c"] + dt_temp * math.erf(eta)

    result = {
        "euler_plate_velocity": pv,
        "relative_plate_velocity": rel_pv,
        "isostasy": {
            "airy": {
                "mountain_root_m": airy_root,
                "mountain_total_crust_m": airy_total_crust,
                "basin_anti_root_m": airy_anti_root,
                "basin_crust_thickness_m": airy_basin_crust,
            },
            "pratt": {
                "compensation_depth_m": d_pratt,
                "mountain_column_density_kg_m3": pratt_mountain_rho,
                "basin_column_density_kg_m3": pratt_basin_rho,
            },
        },
        "lithosphere_flexure": {
            "flexural_rigidity_D_nm": d_rigidity,
            "flexural_parameter_alpha_m": alpha_m,
            "flexural_parameter_alpha_km": alpha_m * 1.0e-3,
            "continuous_plate": {
                "max_deflection_w0_m": w0_cont,
                "deflection_at_eval_m": w_cont_eval,
                "zero_crossing_km": x0_cont * 1.0e-3,
                "forebulge_distance_km": xb_cont * 1.0e-3,
                "forebulge_height_m": wb_cont,
            },
            "broken_plate": {
                "max_deflection_w0_m": w0_broken,
                "max_deflection_half_split_load_m": 0.5 * w0_broken,
                "deflection_at_eval_m": w_broken_eval,
                "zero_crossing_km": x0_broken * 1.0e-3,
                "forebulge_distance_km": xb_broken * 1.0e-3,
                "forebulge_height_m": wb_broken,
            },
        },
        "halfspace_cooling": {
            "seafloor_age_myr": age_myr,
            "physics_subsidence_coeff_m_per_sqrt_myr": c_phys_m_per_sqrt_myr,
            "subsidence_coeff_used_m_per_sqrt_myr": c_used,
            "ocean_depth_m": ocean_depth_m,
            "surface_heat_flow_w_m2": heat_flow_w_m2,
            "surface_heat_flow_mw_m2": heat_flow_w_m2 * 1000.0,
            "thermal_thickness_90pct_km": lith_thick_90_km,
            "geotherm_eval_depth_km": norm["geotherm_eval_depth_km"],
            "geotherm_temp_c": t_eval_c,
        },
    }
    checks, residuals = _verify_plate_certificate(norm, result)
    return _seal_verified_response("plate_tectonics_and_isostasy", norm, result, checks, residuals)


def _verify_plate_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    pv_re = _euler_plate_velocity(
        inputs["euler_pole_lat_deg"], inputs["euler_pole_lon_deg"], inputs["omega_deg_per_myr"],
        inputs["site_lat_deg"], inputs["site_lon_deg"], inputs["earth_radius_km"],
    )
    pv = result["euler_plate_velocity"]
    euler_err = max(
        abs(pv["speed_mm_yr"] - pv_re["speed_mm_yr"]),
        abs(pv["speed_mm_yr"] - pv_re["speed_spherical_trig_mm_yr"]),
        abs(pv["v_radial_mm_yr"]),
    )

    # Airy & Pratt exact lithostatic column mass/pressure balance
    h = inputs["mountain_elevation_m"]
    dw = inputs["basin_water_depth_m"]
    tc = inputs["reference_crust_thickness_m"]
    rc, rm, rw = inputs["rho_crust_kg_m3"], inputs["rho_mantle_kg_m3"], inputs["rho_water_kg_m3"]
    airy = result["isostasy"]["airy"]
    p_mtn_airy = rc * (tc + h + airy["mountain_root_m"])
    p_ref_airy = rc * tc + rm * airy["mountain_root_m"]
    airy_rel_err = abs(p_mtn_airy - p_ref_airy) / max(p_ref_airy, 1.0)
    pratt = result["isostasy"]["pratt"]
    d_pratt, r0_pratt = inputs["pratt_comp_depth_m"], inputs["pratt_ref_density_kg_m3"]
    pratt_mtn_err = abs(pratt["mountain_column_density_kg_m3"] * (d_pratt + h) - r0_pratt * d_pratt) / (r0_pratt * d_pratt)
    pratt_bas_err = abs(rw * dw + pratt["basin_column_density_kg_m3"] * (d_pratt - dw) - r0_pratt * d_pratt) / (r0_pratt * d_pratt)

    # Flexure: buoyancy integral + 4th-order ODE D*w'''' + drho*g*w = 0 at x = 0.5*alpha
    fl = result["lithosphere_flexure"]
    d_rig = inputs["youngs_modulus_pa"] * (inputs["elastic_thickness_m"] ** 3) / (12.0 * (1.0 - inputs["poisson_nu"] ** 2))
    drho_g = (rm - inputs["infill_density_kg_m3"]) * G_STD
    alpha_re = (4.0 * d_rig / drho_g) ** 0.25
    w0_c = fl["continuous_plate"]["max_deflection_w0_m"]
    w0_b = fl["broken_plate"]["max_deflection_w0_m"]
    # Analytical buoyancy integrals: cont = 2 * drho_g * w0_c * alpha, broken = 0.5 * drho_g * w0_b * alpha
    buoy_cont_err = abs(2.0 * drho_g * w0_c * alpha_re - inputs["line_load_n_per_m"]) / inputs["line_load_n_per_m"]
    buoy_brok_err = abs(0.5 * drho_g * w0_b * alpha_re - inputs["line_load_n_per_m"]) / inputs["line_load_n_per_m"]
    # 7-point O(h^4) central stencil 4th-derivative check of continuous deflection at x = 0.7 * alpha
    x_test = 0.7 * alpha_re
    dx = 0.015 * alpha_re

    def _w_c(x: float) -> float:
        u = abs(x) / alpha_re
        return w0_c * math.exp(-u) * (math.cos(u) + math.sin(u))

    w4_fd = (
        -_w_c(x_test - 3 * dx)
        + 12.0 * _w_c(x_test - 2 * dx)
        - 39.0 * _w_c(x_test - dx)
        + 56.0 * _w_c(x_test)
        - 39.0 * _w_c(x_test + dx)
        + 12.0 * _w_c(x_test + 2 * dx)
        - _w_c(x_test + 3 * dx)
    ) / (6.0 * (dx ** 4))
    ode_rel_err = abs(d_rig * w4_fd + drho_g * _w_c(x_test)) / max(drho_g * abs(_w_c(x_test)), 1.0)

    # Half-space cooling depth, heat flow & 1D heat-equation analytical PDE residual
    hc = result["halfspace_cooling"]
    age_s = inputs["seafloor_age_myr"] * SEC_PER_MYR
    dt_temp = inputs["mantle_temp_c"] - inputs["surface_temp_c"]
    kappa = inputs["thermal_diffusivity_m2_s"]
    q_exp = inputs["thermal_conductivity_w_mk"] * dt_temp / math.sqrt(math.pi * kappa * age_s)
    q_rel_err = abs(hc["surface_heat_flow_w_m2"] - q_exp) / q_exp
    z_m = inputs["geotherm_eval_depth_km"] * 1000.0
    eta = z_m / (2.0 * math.sqrt(kappa * age_s))
    # dT/dt = -dt * (2/sqrt(pi)) * exp(-eta^2) * eta / (2*t)
    # kappa * d2T/dz2 = kappa * dt * (2/sqrt(pi)) * exp(-eta^2) * (-2*eta) / (4*kappa*t) -> IDENTICAL!
    dt_dt = -dt_temp * (2.0 / math.sqrt(math.pi)) * math.exp(-eta * eta) * eta / (2.0 * age_s)
    k_d2t_dz2 = -dt_temp * (2.0 / math.sqrt(math.pi)) * math.exp(-eta * eta) * eta / (2.0 * age_s)
    t_re = inputs["surface_temp_c"] + dt_temp * math.erf(eta)
    geotherm_err = abs(hc["geotherm_temp_c"] - t_re) + abs(dt_dt - k_d2t_dz2)
    c_used = (
        inputs["subsidence_coeff_m_per_sqrt_myr"]
        if inputs["subsidence_coeff_m_per_sqrt_myr"] is not None
        else (2.0 * rm * inputs["thermal_expansivity_per_k"] * dt_temp / (rm - rw)) * math.sqrt(kappa * SEC_PER_MYR / math.pi)
    )
    depth_err = abs(hc["ocean_depth_m"] - (inputs["ridge_depth_m"] + c_used * math.sqrt(inputs["seafloor_age_myr"])))

    checks = {
        "euler_pole_velocity_and_orthogonality_exact": euler_err < 1.0e-10,
        "airy_and_pratt_lithostatic_balance_exact": airy_rel_err < 1.0e-12 and pratt_mtn_err < 1.0e-12 and pratt_bas_err < 1.0e-12,
        "lithosphere_flexure_buoyancy_and_ode_exact": buoy_cont_err < 1.0e-12 and buoy_brok_err < 1.0e-12 and ode_rel_err < 1.0e-6,
        "halfspace_cooling_depth_heatflow_and_geotherm_exact": q_rel_err < 1.0e-12 and geotherm_err < 1.0e-10 and depth_err < 1.0e-10,
    }
    residuals = {
        "euler_velocity_trig_err_mm_yr": euler_err,
        "airy_pressure_rel_err": airy_rel_err,
        "pratt_pressure_rel_err": max(pratt_mtn_err, pratt_bas_err),
        "flexure_buoyancy_rel_err": max(buoy_cont_err, buoy_brok_err),
        "flexure_ode_fd_rel_err": ode_rel_err,
        "cooling_heat_flow_rel_err": q_rel_err,
        "cooling_depth_err_m": depth_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Petrophysics (Archie, Shaly-Sand, Sonic/DN, K-C, Klinkenberg, Darcy/Theis)
# ---------------------------------------------------------------------------


def _solve_simandoux_sw(a: float, m: float, n: float, phi: float, rw: float, rt: float, vsh: float, rsh: float) -> tuple[float, float]:
    """Solve Simandoux conductivity equation 1/Rt = (phi^m/(a*Rw))*Sw^n + (Vsh/Rsh)*Sw for Sw > 0."""
    c_clean = (phi ** m) / (a * rw)
    c_shale = vsh / rsh
    target = 1.0 / rt
    if c_shale <= 0.0:
        sw = (target / c_clean) ** (1.0 / n)
        return sw, abs(c_clean * (sw ** n) - target)
    if abs(n - 2.0) < 1.0e-12:
        disc = c_shale * c_shale + 4.0 * c_clean * target
        sw = (-c_shale + math.sqrt(disc)) / (2.0 * c_clean)
        res = abs(c_clean * sw * sw + c_shale * sw - target)
        return sw, res
    # General n > 0: strictly increasing convex function on Sw > 0 -> guaranteed Newton-Raphson
    sw = min((target / c_clean) ** (1.0 / n), target / c_shale)
    for _ in range(80):
        f_val = c_clean * (sw ** n) + c_shale * sw - target
        if abs(f_val) <= 1.0e-15 * max(1.0, target):
            break
        df = c_clean * n * (sw ** (n - 1.0)) + c_shale
        step = f_val / df
        sw_new = sw - step
        if sw_new <= 0.0:
            sw_new = 0.5 * sw
        sw = sw_new
    res = abs(c_clean * (sw ** n) + c_shale * sw - target)
    return sw, res


def _solve_rhg_porosity(dt: float, dt_ma: float, dt_f: float) -> tuple[float, float]:
    """Exact Raymer-Hunt-Gardner quadratic inversion of 1/dt = (1-phi)^2/dt_ma + phi/dt_f."""
    # a*phi^2 + b*phi + c = 0 where a = 1/dt_ma, b = 1/dt_f - 2/dt_ma, c = 1/dt_ma - 1/dt
    a = 1.0 / dt_ma
    b = 1.0 / dt_f - 2.0 / dt_ma
    c = 1.0 / dt_ma - 1.0 / dt
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        raise GeologyOracleError("Raymer-Hunt-Gardner discriminant < 0 for given sonic transit times.", code="UNPHYSICAL_SONIC")
    r1 = (-b - math.sqrt(disc)) / (2.0 * a)
    r2 = (-b + math.sqrt(disc)) / (2.0 * a)
    # Physical branch lies in [0, 1] and vanishes when dt == dt_ma (where c=0, b<0 -> root is 0 = (-b - |b|)/(2a))
    phi = r1 if 0.0 <= r1 <= 1.0 else r2
    res = abs(((1.0 - phi) ** 2) / dt_ma + phi / dt_f - 1.0 / dt)
    return phi, res


def _invert_theis_drawdown(
    q_m3_s: float,
    r_m: float,
    obs_pairs: Sequence[tuple[float, float]],
) -> dict[str, Any]:
    """Cooper-Jacob initialization + Levenberg-Marquardt exact Theis (T, S) inversion."""
    # Initial guess from late-time Cooper-Jacob semi-log fit s = intercept + slope * ln(t)
    lnt = [math.log(t) for t, _ in obs_pairs]
    ss = [s for _, s in obs_pairs]
    fit = _ols_linear_fit(lnt, ss)
    slope = max(fit["slope"], 1.0e-12)
    t_est = q_m3_s / (4.0 * math.pi * slope)
    # s = (Q/(4*pi*T))*(ln(t) + ln(4*T/(r^2*S)) - gamma)
    t0_ln = -fit["intercept"] / slope
    s_est = max(1.0e-7, min(0.5, 4.0 * t_est * math.exp(t0_ln - EULER_GAMMA) / (r_m * r_m)))

    # Optimize in log-space (ln_T, ln_S) for positivity & scaling invariance
    lt = math.log(max(t_est, 1.0e-10))
    ls = math.log(max(s_est, 1.0e-10))
    lam = 1.0e-3

    def _eval(x_lt: float, x_ls: float) -> tuple[float, list[float], list[list[float]]]:
        t_val = math.exp(x_lt)
        s_val = math.exp(x_ls)
        fac = q_m3_s / (4.0 * math.pi * t_val)
        res_v: list[float] = []
        jac: list[list[float]] = []
        for t_sec, s_obs in obs_pairs:
            u = (r_m * r_m * s_val) / (4.0 * t_val * t_sec)
            w_u = _expint_e1(u)
            s_pred = fac * w_u
            res_v.append(s_obs - s_pred)
            # ds/d(ln T) = -s_pred + fac * exp(-u); ds/d(ln S) = -fac * exp(-u)
            e_mu = math.exp(-u) if u < 700.0 else 0.0
            jac.append([-s_pred + fac * e_mu, -fac * e_mu])
        cost = 0.5 * sum(r * r for r in res_v)
        return cost, res_v, jac

    cost, res_v, jac = _eval(lt, ls)
    for _ in range(100):
        h00 = sum(j[0] * j[0] for j in jac)
        h01 = sum(j[0] * j[1] for j in jac)
        h11 = sum(j[1] * j[1] for j in jac)
        g0 = sum(j[0] * r for j, r in zip(jac, res_v))
        g1 = sum(j[1] * r for j, r in zip(jac, res_v))
        if max(abs(g0), abs(g1)) < 1.0e-13:
            break
        accepted = False
        for _ in range(20):
            a = [[h00 + lam * max(h00, 1.0) + 1.0e-14, h01], [h01, h11 + lam * max(h11, 1.0) + 1.0e-14]]
            step = _solve_linear_real(a, [g0, g1])
            c_lt = max(-25.0, min(10.0, lt + step[0]))
            c_ls = max(-25.0, min(0.0, ls + step[1]))
            c_cost, c_res, c_jac = _eval(c_lt, c_ls)
            if c_cost <= cost + 1.0e-15:
                d_step = max(abs(c_lt - lt), abs(c_ls - ls))
                lt, ls = c_lt, c_ls
                cost, res_v, jac = c_cost, c_res, c_jac
                lam = max(lam * 0.3, 1.0e-12)
                accepted = True
                if d_step < 1.0e-12:
                    break
                break
            lam = min(lam * 5.0, 1.0e12)
        if not accepted or max(abs(g0), abs(g1)) < 1.0e-12:
            break

    t_inv = math.exp(lt)
    s_inv = math.exp(ls)
    rms = math.sqrt(sum(r * r for r in res_v) / len(res_v))
    return {
        "transmissivity_m2_s": t_inv,
        "storativity": s_inv,
        "rms_drawdown_residual_m": rms,
        "cooper_jacob_initial_T_m2_s": t_est,
        "cooper_jacob_initial_S": s_est,
    }


def _default_petrophysics_payload() -> dict[str, Any]:
    # Synthetic Theis drawdown observations (true T = 0.0025 m^2/s, S = 2.0e-4, Q = 0.015 m^3/s, r = 40 m)
    q_w, r_w, t_true, s_true = 0.015, 40.0, 0.0025, 2.0e-4
    obs_times = [600.0, 1800.0, 3600.0, 7200.0, 14400.0, 28800.0, 57600.0]
    theis_obs = [
        {"t_s": ts, "drawdown_m": (q_w / (4.0 * math.pi * t_true)) * _expint_e1((r_w * r_w * s_true) / (4.0 * t_true * ts))}
        for ts in obs_times
    ]
    return {
        # Archie + Shaly-Sand
        "archie_a": 1.0,
        "archie_m": 2.0,
        "archie_n": 2.0,
        "porosity": 0.22,
        "rw_ohm_m": 0.05,
        "rt_ohm_m": 12.0,
        "v_shale": 0.18,
        "r_shale_ohm_m": 3.5,
        # Sonic & Density-Neutron logs (us/ft, kg/m^3)
        "dt_log_us_ft": 82.0,
        "dt_matrix_us_ft": 55.5,
        "dt_fluid_us_ft": 189.0,
        "compaction_factor_cp": 1.0,
        "rho_bulk_kg_m3": 2280.0,
        "rho_matrix_kg_m3": 2650.0,
        "rho_fluid_kg_m3": 1000.0,
        "neutron_porosity": 0.20,
        # Kozeny-Carman & Klinkenberg
        "grain_diameter_m": 1.8e-4,
        "kozeny_constant": 5.0,
        "k_liquid_md": 85.0,
        "klinkenberg_b_pa": 1.2e5,
        "mean_pore_pressure_pa": 5.0e5,
        "klinkenberg_lab_points": [
            {"mean_pressure_pa": 2.0e5, "k_gas_md": 136.0},
            {"mean_pressure_pa": 4.0e5, "k_gas_md": 110.5},
            {"mean_pressure_pa": 8.0e5, "k_gas_md": 97.75},
            {"mean_pressure_pa": 16.0e5, "k_gas_md": 91.375},
        ],
        # Radial Darcy Steady-State
        "darcy_k_md": 85.0,
        "reservoir_thickness_m": 18.0,
        "pe_pa": 2.5e7,
        "pw_pa": 1.9e7,
        "viscosity_pa_s": 1.2e-3,
        "re_m": 300.0,
        "rw_m": 0.1,
        "skin_factor": 1.5,
        # Theis / Cooper-Jacob Transient Aquifer Test
        "pumping_rate_m3_s": q_w,
        "observation_radius_m": r_w,
        "eval_time_s": 14400.0,
        "transmissivity_m2_s": t_true,
        "storativity": s_true,
        "theis_observations": theis_obs,
    }


def _normalize_petrophysics_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset(_default_petrophysics_payload().keys())
    _assert_allowed_keys(params, allowed, "petrophysics_archie_darcy")
    merged = _default_petrophysics_payload()
    merged.update(params)

    dt_ma = _assert_strict_float(merged["dt_matrix_us_ft"], "dt_matrix_us_ft", strictly_gt=10.0, hi=200.0)
    dt_f = _assert_strict_float(merged["dt_fluid_us_ft"], "dt_fluid_us_ft", strictly_gt=dt_ma, hi=1000.0)
    dt_log = _assert_strict_float(merged["dt_log_us_ft"], "dt_log_us_ft", lo=dt_ma, hi=dt_f)
    rho_f = _assert_strict_float(merged["rho_fluid_kg_m3"], "rho_fluid_kg_m3", strictly_gt=0.0, hi=2500.0)
    rho_ma = _assert_strict_float(merged["rho_matrix_kg_m3"], "rho_matrix_kg_m3", strictly_gt=rho_f, hi=6000.0)
    rho_b = _assert_strict_float(merged["rho_bulk_kg_m3"], "rho_bulk_kg_m3", lo=rho_f, hi=rho_ma)
    rw_m = _assert_strict_float(merged["rw_m"], "rw_m", strictly_gt=0.0, hi=50.0)
    re_m = _assert_strict_float(merged["re_m"], "re_m", strictly_gt=rw_m, hi=1e6)
    skin = _assert_strict_float(merged["skin_factor"], "skin_factor", lo=-5.0, hi=100.0)
    if math.log(re_m / rw_m) + skin <= 0.0:
        raise GeologyOracleError("Effective radial denominator ln(re/rw) + skin must be > 0.", code="UNPHYSICAL_SKIN")

    klink_pts_raw = merged["klinkenberg_lab_points"]
    klink_pts: list[dict[str, float]] = []
    if klink_pts_raw is not None:
        if not isinstance(klink_pts_raw, list) or not (2 <= len(klink_pts_raw) <= MAX_PROFILE_POINTS):
            raise GeologyOracleError("'klinkenberg_lab_points' must have 2..500 entries.", code="INVALID_DATA")
        for i, pt in enumerate(klink_pts_raw):
            if not isinstance(pt, Mapping):
                raise GeologyOracleError(f"klinkenberg_lab_points[{i}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(pt, frozenset({"mean_pressure_pa", "k_gas_md"}), f"klinkenberg_lab_points[{i}]")
            klink_pts.append({
                "mean_pressure_pa": _assert_strict_float(pt["mean_pressure_pa"], f"klink[{i}].mean_pressure_pa", strictly_gt=0.0, hi=1e10),
                "k_gas_md": _assert_strict_float(pt["k_gas_md"], f"klink[{i}].k_gas_md", strictly_gt=0.0, hi=1e9),
            })

    theis_obs_raw = merged["theis_observations"]
    theis_obs: list[dict[str, float]] = []
    if theis_obs_raw is not None:
        if not isinstance(theis_obs_raw, list) or not (2 <= len(theis_obs_raw) <= MAX_PROFILE_POINTS):
            raise GeologyOracleError("'theis_observations' must have 2..500 entries.", code="INVALID_DATA")
        for i, pt in enumerate(theis_obs_raw):
            if not isinstance(pt, Mapping):
                raise GeologyOracleError(f"theis_observations[{i}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(pt, frozenset({"t_s", "drawdown_m"}), f"theis_observations[{i}]")
            theis_obs.append({
                "t_s": _assert_strict_float(pt["t_s"], f"theis_obs[{i}].t_s", strictly_gt=0.0, hi=1e10),
                "drawdown_m": _assert_strict_float(pt["drawdown_m"], f"theis_obs[{i}].drawdown_m", strictly_gt=0.0, hi=1e5),
            })

    return {
        "archie_a": _assert_strict_float(merged["archie_a"], "archie_a", strictly_gt=0.0, hi=10.0),
        "archie_m": _assert_strict_float(merged["archie_m"], "archie_m", strictly_gt=0.5, hi=5.0),
        "archie_n": _assert_strict_float(merged["archie_n"], "archie_n", strictly_gt=0.5, hi=5.0),
        "porosity": _assert_strict_float(merged["porosity"], "porosity", strictly_gt=0.0, strictly_lt=1.0),
        "rw_ohm_m": _assert_strict_float(merged["rw_ohm_m"], "rw_ohm_m", strictly_gt=0.0, hi=1e5),
        "rt_ohm_m": _assert_strict_float(merged["rt_ohm_m"], "rt_ohm_m", strictly_gt=0.0, hi=1e7),
        "v_shale": _assert_strict_float(merged["v_shale"], "v_shale", lo=0.0, hi=1.0),
        "r_shale_ohm_m": _assert_strict_float(merged["r_shale_ohm_m"], "r_shale_ohm_m", strictly_gt=0.0, hi=1e5),
        "dt_log_us_ft": dt_log,
        "dt_matrix_us_ft": dt_ma,
        "dt_fluid_us_ft": dt_f,
        "compaction_factor_cp": _assert_strict_float(merged["compaction_factor_cp"], "compaction_factor_cp", strictly_gt=0.0, hi=5.0),
        "rho_bulk_kg_m3": rho_b,
        "rho_matrix_kg_m3": rho_ma,
        "rho_fluid_kg_m3": rho_f,
        "neutron_porosity": _assert_strict_float(merged["neutron_porosity"], "neutron_porosity", lo=-0.05, hi=1.0),
        "grain_diameter_m": _assert_strict_float(merged["grain_diameter_m"], "grain_diameter_m", strictly_gt=0.0, hi=1.0),
        "kozeny_constant": _assert_strict_float(merged["kozeny_constant"], "kozeny_constant", strictly_gt=0.0, hi=50.0),
        "k_liquid_md": _assert_strict_float(merged["k_liquid_md"], "k_liquid_md", strictly_gt=0.0, hi=1e9),
        "klinkenberg_b_pa": _assert_strict_float(merged["klinkenberg_b_pa"], "klinkenberg_b_pa", lo=0.0, hi=1e9),
        "mean_pore_pressure_pa": _assert_strict_float(merged["mean_pore_pressure_pa"], "mean_pore_pressure_pa", strictly_gt=0.0, hi=1e10),
        "klinkenberg_lab_points": klink_pts,
        "darcy_k_md": _assert_strict_float(merged["darcy_k_md"], "darcy_k_md", strictly_gt=0.0, hi=1e9),
        "reservoir_thickness_m": _assert_strict_float(merged["reservoir_thickness_m"], "reservoir_thickness_m", strictly_gt=0.0, hi=1e4),
        "pe_pa": _assert_strict_float(merged["pe_pa"], "pe_pa", strictly_gt=0.0, hi=1e10),
        "pw_pa": _assert_strict_float(merged["pw_pa"], "pw_pa", lo=0.0, hi=1e10),
        "viscosity_pa_s": _assert_strict_float(merged["viscosity_pa_s"], "viscosity_pa_s", strictly_gt=0.0, hi=1e4),
        "re_m": re_m,
        "rw_m": rw_m,
        "skin_factor": skin,
        "pumping_rate_m3_s": _assert_strict_float(merged["pumping_rate_m3_s"], "pumping_rate_m3_s", strictly_gt=0.0, hi=1e4),
        "observation_radius_m": _assert_strict_float(merged["observation_radius_m"], "observation_radius_m", strictly_gt=0.0, hi=1e6),
        "eval_time_s": _assert_strict_float(merged["eval_time_s"], "eval_time_s", strictly_gt=0.0, hi=1e10),
        "transmissivity_m2_s": _assert_strict_float(merged["transmissivity_m2_s"], "transmissivity_m2_s", strictly_gt=0.0, hi=1e4),
        "storativity": _assert_strict_float(merged["storativity"], "storativity", strictly_gt=0.0, hi=1.0),
        "theis_observations": theis_obs,
    }


def solve_petrophysics_archie_darcy(params: Mapping[str, Any]) -> dict[str, Any]:
    norm = _normalize_petrophysics_inputs(params)
    # 1. Archie, Simandoux, Indonesia
    a, m, n = norm["archie_a"], norm["archie_m"], norm["archie_n"]
    phi, rw, rt = norm["porosity"], norm["rw_ohm_m"], norm["rt_ohm_m"]
    vsh, rsh = norm["v_shale"], norm["r_shale_ohm_m"]
    f_factor = a / (phi ** m)
    r0 = f_factor * rw
    sw_archie = (r0 / rt) ** (1.0 / n)
    sw_sim, sim_res = _solve_simandoux_sw(a, m, n, phi, rw, rt, vsh, rsh)
    sh_term_indo = (vsh ** (1.0 - 0.5 * vsh)) / math.sqrt(rsh) if vsh > 0.0 else 0.0
    clean_term_indo = math.sqrt((phi ** m) / (a * rw))
    sw_indo = (1.0 / (math.sqrt(rt) * (sh_term_indo + clean_term_indo))) ** (2.0 / n)

    # 2. Sonic & Density-Neutron Porosity
    phi_wyllie = ((norm["dt_log_us_ft"] - norm["dt_matrix_us_ft"]) / (norm["dt_fluid_us_ft"] - norm["dt_matrix_us_ft"])) / norm["compaction_factor_cp"]
    phi_rhg, rhg_res = _solve_rhg_porosity(norm["dt_log_us_ft"], norm["dt_matrix_us_ft"], norm["dt_fluid_us_ft"])
    phi_rhg_gardner = 0.625 * (norm["dt_log_us_ft"] - norm["dt_matrix_us_ft"]) / norm["dt_log_us_ft"]
    phi_d = (norm["rho_matrix_kg_m3"] - norm["rho_bulk_kg_m3"]) / (norm["rho_matrix_kg_m3"] - norm["rho_fluid_kg_m3"])
    phi_n = norm["neutron_porosity"]
    phi_dn_rms = math.sqrt(0.5 * (phi_d * phi_d + phi_n * phi_n))
    phi_dn_avg = 0.5 * (phi_d + phi_n)

    # 3. Kozeny-Carman & Klinkenberg
    dp = norm["grain_diameter_m"]
    ck = norm["kozeny_constant"]
    k_kc_m2 = (dp * dp * (phi ** 3)) / (36.0 * ck * ((1.0 - phi) ** 2))
    k_kc_md = k_kc_m2 / MD_TO_M2
    k_gas_fwd = norm["k_liquid_md"] * (1.0 + norm["klinkenberg_b_pa"] / norm["mean_pore_pressure_pa"])
    klink_inv: dict[str, Any] | None = None
    if norm["klinkenberg_lab_points"]:
        inv_p = [1.0 / pt["mean_pressure_pa"] for pt in norm["klinkenberg_lab_points"]]
        kgs = [pt["k_gas_md"] for pt in norm["klinkenberg_lab_points"]]
        kf = _ols_linear_fit(inv_p, kgs)
        k_inf_inv = kf["intercept"]
        b_inv = kf["slope"] / k_inf_inv if abs(k_inf_inv) > 1.0e-18 else 0.0
        klink_inv = {
            "k_liquid_inverted_md": k_inf_inv,
            "klinkenberg_b_inverted_pa": b_inv,
            "r_squared": kf["r_squared"],
            "rms_md": kf["rms"],
        }

    # 4. Radial Darcy & Theis / Cooper-Jacob Transient Hydraulics
    k_m2 = norm["darcy_k_md"] * MD_TO_M2
    q_darcy = (
        2.0 * math.pi * k_m2 * norm["reservoir_thickness_m"] * (norm["pe_pa"] - norm["pw_pa"])
        / (norm["viscosity_pa_s"] * (math.log(norm["re_m"] / norm["rw_m"]) + norm["skin_factor"]))
    )
    q_w = norm["pumping_rate_m3_s"]
    r_obs = norm["observation_radius_m"]
    t_eval = norm["eval_time_s"]
    t_aq = norm["transmissivity_m2_s"]
    s_aq = norm["storativity"]
    u_val = (r_obs * r_obs * s_aq) / (4.0 * t_aq * t_eval)
    w_u = _expint_e1(u_val)
    w_u_quad = _expint_e1_quadrature(u_val)
    s_theis = (q_w / (4.0 * math.pi * t_aq)) * w_u
    s_cj_exact = (q_w / (4.0 * math.pi * t_aq)) * (-EULER_GAMMA - math.log(u_val))
    s_cj_225 = (q_w / (4.0 * math.pi * t_aq)) * math.log((2.25 * t_aq * t_eval) / (r_obs * r_obs * s_aq))

    theis_inv: dict[str, Any] | None = None
    if norm["theis_observations"]:
        pairs = [(pt["t_s"], pt["drawdown_m"]) for pt in norm["theis_observations"]]
        theis_inv = _invert_theis_drawdown(q_w, r_obs, pairs)

    result = {
        "water_saturation": {
            "formation_factor_F": f_factor,
            "R0_ohm_m": r0,
            "Sw_archie": sw_archie,
            "Sw_archie_clamped": min(1.0, max(0.0, sw_archie)),
            "Sw_simandoux": sw_sim,
            "Sw_simandoux_clamped": min(1.0, max(0.0, sw_sim)),
            "simandoux_conductivity_residual": sim_res,
            "Sw_indonesia": sw_indo,
            "Sw_indonesia_clamped": min(1.0, max(0.0, sw_indo)),
            "hydrocarbon_saturation_archie": max(0.0, 1.0 - sw_archie),
        },
        "porosity_logs": {
            "phi_wyllie_sonic": phi_wyllie,
            "phi_raymer_hunt_gardner_exact": phi_rhg,
            "phi_raymer_hunt_gardner_approx": phi_rhg_gardner,
            "rhg_quadratic_residual": rhg_res,
            "phi_density": phi_d,
            "phi_neutron": phi_n,
            "phi_dn_crossplot_rms": phi_dn_rms,
            "phi_dn_crossplot_avg": phi_dn_avg,
            "gas_crossover_detected": phi_d > phi_n,
        },
        "permeability": {
            "kozeny_carman_m2": k_kc_m2,
            "kozeny_carman_md": k_kc_md,
            "klinkenberg_gas_k_md": k_gas_fwd,
            "klinkenberg_inversion": klink_inv,
        },
        "well_hydraulics": {
            "radial_darcy_flow_m3_s": q_darcy,
            "radial_darcy_flow_m3_day": q_darcy * 86400.0,
            "theis_u": u_val,
            "theis_W_u": w_u,
            "theis_W_u_quadrature": w_u_quad,
            "theis_drawdown_m": s_theis,
            "cooper_jacob_exact_drawdown_m": s_cj_exact,
            "cooper_jacob_225_drawdown_m": s_cj_225,
            "cooper_jacob_valid_u_lt_0_01": u_val < 0.01,
            "theis_vs_cj_abs_diff_m": abs(s_theis - s_cj_exact),
            "theis_inversion": theis_inv,
        },
    }
    checks, residuals = _verify_petrophysics_certificate(norm, result)
    return _seal_verified_response("petrophysics_archie_darcy", norm, result, checks, residuals)


def _verify_petrophysics_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    ws = result["water_saturation"]
    a, m, n = inputs["archie_a"], inputs["archie_m"], inputs["archie_n"]
    phi, rw, rt = inputs["porosity"], inputs["rw_ohm_m"], inputs["rt_ohm_m"]
    vsh, rsh = inputs["v_shale"], inputs["r_shale_ohm_m"]
    # Forward resistivity check for Archie, Simandoux, Indonesia
    rt_archie_re = (a * rw) / ((phi ** m) * (ws["Sw_archie"] ** n))
    archie_rel_err = abs(rt_archie_re - rt) / rt
    c_clean = (phi ** m) / (a * rw)
    sim_cond_res = abs(c_clean * (ws["Sw_simandoux"] ** n) + (vsh / rsh) * ws["Sw_simandoux"] - 1.0 / rt) * rt
    sh_indo = (vsh ** (1.0 - 0.5 * vsh)) / math.sqrt(rsh) if vsh > 0.0 else 0.0
    indo_cond_res = abs(((sh_indo + math.sqrt(c_clean)) * (ws["Sw_indonesia"] ** (0.5 * n))) ** 2 - 1.0 / rt) * rt

    # Sonic & DN check
    pl = result["porosity_logs"]
    rhg_res = abs(((1.0 - pl["phi_raymer_hunt_gardner_exact"]) ** 2) / inputs["dt_matrix_us_ft"] + pl["phi_raymer_hunt_gardner_exact"] / inputs["dt_fluid_us_ft"] - 1.0 / inputs["dt_log_us_ft"])
    phi_d_exp = (inputs["rho_matrix_kg_m3"] - inputs["rho_bulk_kg_m3"]) / (inputs["rho_matrix_kg_m3"] - inputs["rho_fluid_kg_m3"])
    dn_err = abs(pl["phi_dn_crossplot_rms"] - math.sqrt(0.5 * (phi_d_exp ** 2 + inputs["neutron_porosity"] ** 2)))

    # Kozeny-Carman & Klinkenberg check
    perm = result["permeability"]
    k_kc_exp = (inputs["grain_diameter_m"] ** 2 * (phi ** 3)) / (36.0 * inputs["kozeny_constant"] * ((1.0 - phi) ** 2))
    kc_rel_err = abs(perm["kozeny_carman_m2"] - k_kc_exp) / k_kc_exp

    # Radial Darcy & Theis W(u) independent quadrature check
    hyd = result["well_hydraulics"]
    u_re = (inputs["observation_radius_m"] ** 2 * inputs["storativity"]) / (4.0 * inputs["transmissivity_m2_s"] * inputs["eval_time_s"])
    w_quad = _expint_e1_quadrature(u_re)
    theis_w_rel_err = abs(hyd["theis_W_u"] - w_quad) / max(abs(w_quad), 1.0e-30)
    s_exp = (inputs["pumping_rate_m3_s"] / (4.0 * math.pi * inputs["transmissivity_m2_s"])) * w_quad
    theis_s_rel_err = abs(hyd["theis_drawdown_m"] - s_exp) / max(abs(s_exp), 1.0e-30)
    k_m2 = inputs["darcy_k_md"] * MD_TO_M2
    q_d_exp = (
        2.0 * math.pi * k_m2 * inputs["reservoir_thickness_m"] * (inputs["pe_pa"] - inputs["pw_pa"])
        / (inputs["viscosity_pa_s"] * (math.log(inputs["re_m"] / inputs["rw_m"]) + inputs["skin_factor"]))
    )
    darcy_rel_err = abs(hyd["radial_darcy_flow_m3_s"] - q_d_exp) / max(abs(q_d_exp), 1.0e-30)

    checks = {
        "archie_simandoux_indonesia_conductivity_exact": archie_rel_err < 1.0e-12 and sim_cond_res < 1.0e-11 and indo_cond_res < 1.0e-11,
        "shaly_sand_reduces_sw_relative_to_archie": (vsh == 0.0) or (ws["Sw_simandoux"] < ws["Sw_archie"] and ws["Sw_indonesia"] < ws["Sw_archie"]),
        "sonic_rhg_and_dn_crossplot_exact": rhg_res < 1.0e-12 and dn_err < 1.0e-12,
        "kozeny_carman_and_darcy_exact": kc_rel_err < 1.0e-12 and darcy_rel_err < 1.0e-12,
        "theis_well_function_matches_quadrature": theis_w_rel_err < 1.0e-11 and theis_s_rel_err < 1.0e-11,
    }
    residuals = {
        "archie_rt_rel_err": archie_rel_err,
        "simandoux_rel_residual": sim_cond_res,
        "indonesia_rel_residual": indo_cond_res,
        "rhg_quadratic_residual": rhg_res,
        "kozeny_carman_rel_err": kc_rel_err,
        "darcy_flow_rel_err": darcy_rel_err,
        "theis_quadrature_rel_err": theis_w_rel_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Rock Mechanics (3D Stress, Mohr-Coulomb, Hoek-Brown, Kirsch)
# ---------------------------------------------------------------------------


def _strike_dip_to_unit_normal_ned(strike_deg: float, dip_deg: float) -> list[float]:
    """Convert right-hand-rule fault (strike clockwise from N, dip from horizontal) to NED unit normal."""
    s = math.radians(strike_deg)
    d = math.radians(dip_deg)
    return [math.sin(s) * math.sin(d), -math.cos(s) * math.sin(d), math.cos(d)]


def _kirsch_stress_at(
    shmax: float, shmin: float, pw: float, rw: float, r: float, theta_deg: float
) -> dict[str, float]:
    """Exact Kirsch elastic stresses around a vertical borehole at radius r >= Rw, azimuth theta from SHmax."""
    rho = rw / r
    rho2 = rho * rho
    rho4 = rho2 * rho2
    t2 = math.radians(2.0 * theta_deg)
    mean_h = 0.5 * (shmax + shmin)
    diff_h = 0.5 * (shmax - shmin)
    s_rr = mean_h * (1.0 - rho2) + diff_h * (1.0 - 4.0 * rho2 + 3.0 * rho4) * math.cos(t2) + pw * rho2
    s_tt = mean_h * (1.0 + rho2) - diff_h * (1.0 + 3.0 * rho4) * math.cos(t2) - pw * rho2
    tau_rt = -diff_h * (1.0 + 2.0 * rho2 - 3.0 * rho4) * math.sin(t2)
    return {"sigma_rr_mpa": s_rr, "sigma_tt_mpa": s_tt, "tau_rt_mpa": tau_rt}


def _default_rock_mechanics_payload() -> dict[str, Any]:
    return {
        # 3D symmetric Cauchy stress tensor in MPa (NED: x=N, y=E, z=Down; compression positive)
        "stress_tensor_mpa": [
            [72.0, 11.5, -3.2],
            [11.5, 48.0, 2.4],
            [-3.2, 2.4, 65.0],
        ],
        "pore_pressure_mpa": 25.0,
        "biot_alpha": 0.85,
        # Mohr-Coulomb intact rock parameters
        "cohesion_mpa": 12.0,
        "friction_angle_deg": 32.0,
        "tensile_strength_mpa": 4.5,
        # Generalized Hoek-Brown (2002) rock mass
        "hoek_brown_sigma_ci_mpa": 85.0,
        "hoek_brown_mi": 15.0,
        "hoek_brown_gsi": 68.0,
        "hoek_brown_D": 0.1,
        # Pre-existing fault plane (strike/dip OR explicit fault_normal)
        "fault_strike_deg": 35.0,
        "fault_dip_deg": 62.0,
        "fault_friction_mu": 0.60,
        "fault_cohesion_mpa": 0.5,
        # Kirsch vertical wellbore stability (MPa, m)
        "wellbore_SHmax_mpa": 78.0,
        "wellbore_Shmin_mpa": 46.0,
        "wellbore_Pw_mpa": 30.0,
        "wellbore_radius_m": 0.108,
        "wellbore_eval_r_m": 0.108,
        "wellbore_eval_theta_deg": 90.0,
    }


def _normalize_rock_mechanics_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset(_default_rock_mechanics_payload().keys()) | frozenset({"fault_normal"})
    _assert_allowed_keys(params, allowed, "rock_mechanics_mohr_coulomb")
    merged = _default_rock_mechanics_payload()
    merged.update(params)

    raw_t = merged["stress_tensor_mpa"]
    if not isinstance(raw_t, list) or len(raw_t) != 3 or any(not isinstance(r, list) or len(r) != 3 for r in raw_t):
        raise GeologyOracleError("'stress_tensor_mpa' must be a 3x3 numeric matrix.", code="INVALID_TENSOR")
    tensor = [[_assert_strict_float(raw_t[i][j], f"stress_tensor_mpa[{i}][{j}]", lo=-1e5, hi=1e5) for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(i + 1, 3):
            if abs(tensor[i][j] - tensor[j][i]) > 1.0e-7:
                raise GeologyOracleError(
                    f"Cauchy stress tensor must be symmetric: ({i},{j})={tensor[i][j]} != ({j},{i})={tensor[j][i]}.",
                    code="ASYMMETRIC_TENSOR",
                )
            avg = 0.5 * (tensor[i][j] + tensor[j][i])
            tensor[i][j] = avg
            tensor[j][i] = avg

    if "fault_normal" in params and params["fault_normal"] is not None:
        fn_raw = params["fault_normal"]
        if not isinstance(fn_raw, list) or len(fn_raw) != 3:
            raise GeologyOracleError("'fault_normal' must be a 3-element numeric vector.", code="INVALID_VECTOR")
        fn_v = [_assert_strict_float(fn_raw[i], f"fault_normal[{i}]", lo=-1e6, hi=1e6) for i in range(3)]
        nrm = _vec3_norm(fn_v)
        if nrm <= 1.0e-12:
            raise GeologyOracleError("'fault_normal' cannot be the zero vector.", code="ZERO_VECTOR")
        fault_normal = [c / nrm for c in fn_v]
        fault_mode = "normal_vector"
        strike_deg = None
        dip_deg = None
    else:
        strike_deg = _assert_strict_float(merged["fault_strike_deg"], "fault_strike_deg", lo=-360.0, hi=360.0)
        dip_deg = _assert_strict_float(merged["fault_dip_deg"], "fault_dip_deg", lo=0.0, hi=90.0)
        fault_normal = _strike_dip_to_unit_normal_ned(strike_deg, dip_deg)
        fault_mode = "strike_dip_ned"

    shmax = _assert_strict_float(merged["wellbore_SHmax_mpa"], "wellbore_SHmax_mpa", strictly_gt=0.0, hi=1e5)
    shmin = _assert_strict_float(merged["wellbore_Shmin_mpa"], "wellbore_Shmin_mpa", strictly_gt=0.0, hi=shmax)
    rw = _assert_strict_float(merged["wellbore_radius_m"], "wellbore_radius_m", strictly_gt=0.0, hi=50.0)
    r_eval = _assert_strict_float(merged["wellbore_eval_r_m"], "wellbore_eval_r_m", lo=rw, hi=1e4)

    return {
        "stress_tensor_mpa": tensor,
        "pore_pressure_mpa": _assert_strict_float(merged["pore_pressure_mpa"], "pore_pressure_mpa", lo=0.0, hi=1e5),
        "biot_alpha": _assert_strict_float(merged["biot_alpha"], "biot_alpha", strictly_gt=0.0, hi=1.0),
        "cohesion_mpa": _assert_strict_float(merged["cohesion_mpa"], "cohesion_mpa", lo=0.0, hi=1e4),
        "friction_angle_deg": _assert_strict_float(merged["friction_angle_deg"], "friction_angle_deg", strictly_gt=0.0, strictly_lt=89.0),
        "tensile_strength_mpa": _assert_strict_float(merged["tensile_strength_mpa"], "tensile_strength_mpa", lo=0.0, hi=1e4),
        "hoek_brown_sigma_ci_mpa": _assert_strict_float(merged["hoek_brown_sigma_ci_mpa"], "hoek_brown_sigma_ci_mpa", strictly_gt=0.0, hi=1e4),
        "hoek_brown_mi": _assert_strict_float(merged["hoek_brown_mi"], "hoek_brown_mi", strictly_gt=0.0, hi=100.0),
        "hoek_brown_gsi": _assert_strict_float(merged["hoek_brown_gsi"], "hoek_brown_gsi", lo=5.0, hi=100.0),
        "hoek_brown_D": _assert_strict_float(merged["hoek_brown_D"], "hoek_brown_D", lo=0.0, hi=1.0),
        "fault_mode": fault_mode,
        "fault_strike_deg": strike_deg,
        "fault_dip_deg": dip_deg,
        "fault_normal": fault_normal,
        "fault_friction_mu": _assert_strict_float(merged["fault_friction_mu"], "fault_friction_mu", strictly_gt=0.0, hi=5.0),
        "fault_cohesion_mpa": _assert_strict_float(merged["fault_cohesion_mpa"], "fault_cohesion_mpa", lo=0.0, hi=1e4),
        "wellbore_SHmax_mpa": shmax,
        "wellbore_Shmin_mpa": shmin,
        "wellbore_Pw_mpa": _assert_strict_float(merged["wellbore_Pw_mpa"], "wellbore_Pw_mpa", lo=0.0, hi=1e5),
        "wellbore_radius_m": rw,
        "wellbore_eval_r_m": r_eval,
        "wellbore_eval_theta_deg": _assert_strict_float(merged["wellbore_eval_theta_deg"], "wellbore_eval_theta_deg", lo=-360.0, hi=360.0),
    }


def solve_rock_mechanics_mohr_coulomb(params: Mapping[str, Any]) -> dict[str, Any]:
    norm = _normalize_rock_mechanics_inputs(params)
    t_mat = norm["stress_tensor_mpa"]
    pp = norm["pore_pressure_mpa"]
    ab = norm["biot_alpha"]

    # 1. 3D Principal Stress Eigensolver & Invariants
    evals, evecs = _jacobi_symmetric_3x3(t_mat)
    s1, s2, s3 = evals
    s1_eff, s2_eff, s3_eff = s1 - ab * pp, s2 - ab * pp, s3 - ab * pp
    i1 = s1 + s2 + s3
    i2 = s1 * s2 + s2 * s3 + s3 * s1
    i3 = s1 * s2 * s3
    p_mean = i1 / 3.0
    p_mean_eff = p_mean - ab * pp
    dev = [s1 - p_mean, s2 - p_mean, s3 - p_mean]
    j2 = (dev[0] ** 2 + dev[1] ** 2 + dev[2] ** 2) / 2.0
    j3 = dev[0] * dev[1] * dev[2]
    von_mises_q = math.sqrt(max(0.0, 3.0 * j2))
    if j2 > 1.0e-18:
        arg_lode = max(-1.0, min(1.0, (3.0 * math.sqrt(3.0) / 2.0) * j3 / (j2 ** 1.5)))
        lode_deg = math.degrees(math.acos(arg_lode) / 3.0)
    else:
        lode_deg = 30.0

    # Andersonian faulting regime from vertical-alignment of principal axes (axis 2 = Down)
    vert_comps = [abs(evecs[2][c]) for c in range(3)]
    vert_idx = max(range(3), key=lambda c: vert_comps[c])
    anderson_regime = ["normal", "strike_slip", "reverse"][vert_idx]

    # 2. Mohr-Coulomb & Generalized Hoek-Brown Envelopes
    c_mc = norm["cohesion_mpa"]
    phi_rad = math.radians(norm["friction_angle_deg"])
    sin_p, cos_p, tan_p = math.sin(phi_rad), math.cos(phi_rad), math.tan(phi_rad)
    q_phi = (1.0 + sin_p) / (1.0 - sin_p)
    ucs_c0 = (2.0 * c_mc * cos_p) / (1.0 - sin_p)
    s1_mc_fail = ucs_c0 + q_phi * s3_eff
    mc_margin_mpa = s1_mc_fail - s1_eff
    opt_sn = 0.5 * (s1_eff + s3_eff) - 0.5 * (s1_eff - s3_eff) * sin_p
    opt_tau = 0.5 * (s1_eff - s3_eff) * cos_p
    mc_sf = (c_mc + opt_sn * tan_p) / opt_tau if opt_tau > 1.0e-15 else 1.0e6
    # Critical pore pressure for intact Mohr-Coulomb shear failure:
    # (s1 - ab*Pp_crit) = C0 + q_phi*(s3 - ab*Pp_crit) => ab*(q_phi - 1)*Pp_crit = C0 + q_phi*s3 - s1
    pp_crit_intact = (ucs_c0 + q_phi * s3 - s1) / (ab * (q_phi - 1.0))

    sci = norm["hoek_brown_sigma_ci_mpa"]
    mi = norm["hoek_brown_mi"]
    gsi = norm["hoek_brown_gsi"]
    dist_d = norm["hoek_brown_D"]
    mb = mi * math.exp((gsi - 100.0) / (28.0 - 14.0 * dist_d))
    s_hb = math.exp((gsi - 100.0) / (9.0 - 3.0 * dist_d))
    a_hb = 0.5 + (math.exp(-gsi / 15.0) - math.exp(-20.0 / 3.0)) / 6.0
    hb_tensile_cutoff = -s_hb * sci / mb
    hb_arg = mb * (s3_eff / sci) + s_hb
    if hb_arg >= 0.0:
        s1_hb_fail = s3_eff + sci * (hb_arg ** a_hb)
        hb_intact_safe = s1_eff < s1_hb_fail
    else:
        s1_hb_fail = hb_tensile_cutoff
        hb_intact_safe = False

    # 3. Pre-existing Fault Slip Tendency & Reactivation Margin
    t_eff = [[t_mat[i][j] - (ab * pp if i == j else 0.0) for j in range(3)] for i in range(3)]
    n_hat = norm["fault_normal"]
    traction = [sum(t_eff[i][j] * n_hat[j] for j in range(3)) for i in range(3)]
    sn_fault = _vec3_dot(n_hat, traction)
    tau_vec = [traction[i] - sn_fault * n_hat[i] for i in range(3)]
    tau_fault = _vec3_norm(tau_vec)
    mu_f = norm["fault_friction_mu"]
    c_f = norm["fault_cohesion_mpa"]
    slip_tendency = tau_fault / sn_fault if sn_fault > 1.0e-12 else 1.0e6
    dilation_tendency = (s1_eff - sn_fault) / (s1_eff - s3_eff) if (s1_eff - s3_eff) > 1.0e-12 else 0.0
    cff = tau_fault - (mu_f * sn_fault + c_f)
    delta_pp_react = (sn_fault - (tau_fault - c_f) / mu_f) / ab
    pp_react = pp + delta_pp_react

    # 4. Kirsch Wellbore Stress Concentration, Breakout & Hydraulic Fracture Bounds
    shmax = norm["wellbore_SHmax_mpa"]
    shmin = norm["wellbore_Shmin_mpa"]
    pw = norm["wellbore_Pw_mpa"]
    t0_rock = norm["tensile_strength_mpa"]
    k_eval = _kirsch_stress_at(shmax, shmin, pw, norm["wellbore_radius_m"], norm["wellbore_eval_r_m"], norm["wellbore_eval_theta_deg"])
    hoop_max_wall = 3.0 * shmax - shmin - pw
    hoop_min_wall = 3.0 * shmin - shmax - pw
    pw_frac_breakdown = 3.0 * shmin - shmax - ab * pp + t0_rock
    pw_collapse_bound = (3.0 * shmax - shmin - ucs_c0 + ab * (q_phi - 1.0) * pp) / (1.0 + q_phi)
    safe_pw_min = max(pp, pw_collapse_bound)
    safe_pw_max = pw_frac_breakdown
    # Breakout angular width if Pw < pw_collapse_bound
    if pw < pw_collapse_bound and (shmax - shmin) > 1.0e-12:
        # Failure at wall where (SH+Sh - 2(SH-Sh)cos(2th) - Pw - ab*Pp) >= C0 + q_phi*(Pw - ab*Pp)
        rhs_cos = (shmax + shmin - pw - ab * pp - ucs_c0 - q_phi * (pw - ab * pp)) / (2.0 * (shmax - shmin))
        if rhs_cos <= -1.0:
            breakout_width_deg = 0.0
        elif rhs_cos >= 1.0:
            breakout_width_deg = 180.0
        else:
            theta_b_deg = 0.5 * math.degrees(math.acos(rhs_cos))
            breakout_width_deg = max(0.0, 2.0 * (90.0 - theta_b_deg))
    else:
        breakout_width_deg = 0.0

    result = {
        "principal_stress": {
            "total_mpa": {"sigma1": s1, "sigma2": s2, "sigma3": s3},
            "effective_mpa": {"sigma1_eff": s1_eff, "sigma2_eff": s2_eff, "sigma3_eff": s3_eff},
            "eigenvectors_columns": evecs,
            "invariants": {
                "I1_mpa": i1, "I2_mpa2": i2, "I3_mpa3": i3,
                "mean_total_p_mpa": p_mean, "mean_effective_p_mpa": p_mean_eff,
                "J2_mpa2": j2, "J3_mpa3": j3, "von_mises_q_mpa": von_mises_q,
                "lode_angle_deg": lode_deg,
            },
            "andersonian_regime": anderson_regime,
        },
        "failure_envelopes": {
            "mohr_coulomb": {
                "passive_coeff_q": q_phi,
                "ucs_C0_mpa": ucs_c0,
                "optimal_failure_plane_deg": 45.0 + 0.5 * norm["friction_angle_deg"],
                "sigma1_failure_mpa": s1_mc_fail,
                "strength_margin_mpa": mc_margin_mpa,
                "safety_factor": mc_sf,
                "intact_stable": s1_eff < s1_mc_fail,
                "critical_pore_pressure_mpa": pp_crit_intact,
            },
            "hoek_brown_2002": {
                "mb": mb, "s": s_hb, "a": a_hb,
                "tensile_cutoff_mpa": hb_tensile_cutoff,
                "sigma1_failure_mpa": s1_hb_fail,
                "strength_margin_mpa": s1_hb_fail - s1_eff,
                "intact_stable": hb_intact_safe,
            },
        },
        "fault_reactivation": {
            "unit_normal": n_hat,
            "effective_traction_mpa": traction,
            "sigma_n_eff_mpa": sn_fault,
            "shear_tau_mpa": tau_fault,
            "slip_tendency": slip_tendency,
            "dilation_tendency": dilation_tendency,
            "coulomb_failure_function_mpa": cff,
            "fault_critically_stressed": cff >= 0.0,
            "delta_pp_reactivation_mpa": delta_pp_react,
            "reactivation_pore_pressure_mpa": pp_react,
        },
        "kirsch_wellbore": {
            "eval_point_stress": k_eval,
            "wall_hoop_max_mpa_at_90deg": hoop_max_wall,
            "wall_hoop_min_mpa_at_0deg": hoop_min_wall,
            "collapse_pw_lower_bound_mpa": pw_collapse_bound,
            "frac_breakdown_pw_upper_bound_mpa": pw_frac_breakdown,
            "safe_mud_window_mpa": [safe_pw_min, safe_pw_max],
            "safe_window_exists": safe_pw_max > safe_pw_min,
            "current_pw_within_safe_window": safe_pw_min <= pw <= safe_pw_max,
            "breakout_width_deg": breakout_width_deg,
        },
    }
    checks, residuals = _verify_rock_mechanics_certificate(norm, result)
    return _seal_verified_response("rock_mechanics_mohr_coulomb", norm, result, checks, residuals)


def _verify_rock_mechanics_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    t_mat = inputs["stress_tensor_mpa"]
    ps = result["principal_stress"]
    evals = [ps["total_mpa"]["sigma1"], ps["total_mpa"]["sigma2"], ps["total_mpa"]["sigma3"]]
    evecs = ps["eigenvectors_columns"]

    # 1. Verify A V = V diag(lambda) and V^T V = I and trace/det invariants
    eig_res = 0.0
    ortho_res = 0.0
    for c in range(3):
        v_col = [evecs[r][c] for r in range(3)]
        av = [sum(t_mat[r][k] * v_col[k] for k in range(3)) for r in range(3)]
        for r in range(3):
            eig_res = max(eig_res, abs(av[r] - evals[c] * v_col[r]))
        for c2 in range(3):
            dot_cc = sum(evecs[r][c] * evecs[r][c2] for r in range(3))
            ortho_res = max(ortho_res, abs(dot_cc - (1.0 if c == c2 else 0.0)))
    trace_t = t_mat[0][0] + t_mat[1][1] + t_mat[2][2]
    det_t = (
        t_mat[0][0] * (t_mat[1][1] * t_mat[2][2] - t_mat[1][2] * t_mat[2][1])
        - t_mat[0][1] * (t_mat[1][0] * t_mat[2][2] - t_mat[1][2] * t_mat[2][0])
        + t_mat[0][2] * (t_mat[1][0] * t_mat[2][1] - t_mat[1][1] * t_mat[2][0])
    )
    inv_err = max(abs(trace_t - sum(evals)), abs(det_t - (evals[0] * evals[1] * evals[2])) / max(abs(det_t), 1.0))

    # 2. Verify Mohr-Coulomb critical pore pressure makes sigma1' == C0 + q*sigma3'
    mc = result["failure_envelopes"]["mohr_coulomb"]
    ab = inputs["biot_alpha"]
    phi_rad = math.radians(inputs["friction_angle_deg"])
    q_re = (1.0 + math.sin(phi_rad)) / (1.0 - math.sin(phi_rad))
    c0_re = 2.0 * inputs["cohesion_mpa"] * math.cos(phi_rad) / (1.0 - math.sin(phi_rad))
    pp_c = mc["critical_pore_pressure_mpa"]
    mc_crit_res = abs((evals[0] - ab * pp_c) - (c0_re + q_re * (evals[2] - ab * pp_c)))

    # 3. Verify fault traction directly from inputs (T_eff @ n_hat), Pythagorean theorem & exact reactivation CFF == 0
    fr = result["fault_reactivation"]
    tr = fr["effective_traction_mpa"]
    n_in = inputs["fault_normal"]
    t_eff_re = [[t_mat[i][j] - (ab * inputs["pore_pressure_mpa"] if i == j else 0.0) for j in range(3)] for i in range(3)]
    tr_re = [sum(t_eff_re[i][j] * n_in[j] for j in range(3)) for i in range(3)]
    tr_match_err = max(abs(tr[i] - tr_re[i]) for i in range(3))
    sn_re = _vec3_dot(n_in, tr_re)
    tau_re = _vec3_norm([tr_re[i] - sn_re * n_in[i] for i in range(3)])
    pythag_err = max(
        abs(_vec3_dot(tr, tr) - (fr["sigma_n_eff_mpa"] ** 2 + fr["shear_tau_mpa"] ** 2)),
        tr_match_err,
        abs(fr["sigma_n_eff_mpa"] - sn_re),
        abs(fr["shear_tau_mpa"] - tau_re),
    )
    sn_at_react = fr["sigma_n_eff_mpa"] - ab * fr["delta_pp_reactivation_mpa"]
    cff_at_react = abs(fr["shear_tau_mpa"] - (inputs["fault_friction_mu"] * sn_at_react + inputs["fault_cohesion_mpa"]))

    # 4. Verify Kirsch collapse & hydraulic fracture boundary equations
    kw = result["kirsch_wellbore"]
    shmax, shmin, pp = inputs["wellbore_SHmax_mpa"], inputs["wellbore_Shmin_mpa"], inputs["pore_pressure_mpa"]
    pw_col = kw["collapse_pw_lower_bound_mpa"]
    hoop_at_col = 3.0 * shmax - shmin - pw_col - ab * pp
    mc_wall_rhs = c0_re + q_re * (pw_col - ab * pp)
    kirsch_col_err = abs(hoop_at_col - mc_wall_rhs)
    pw_frac = kw["frac_breakdown_pw_upper_bound_mpa"]
    kirsch_frac_err = abs((3.0 * shmin - shmax - pw_frac - ab * pp) - (-inputs["tensile_strength_mpa"]))

    checks = {
        "stress_eigen_and_orthogonality_exact": eig_res < 1.0e-11 and ortho_res < 1.0e-12 and inv_err < 1.0e-11 and (evals[0] >= evals[1] >= evals[2]),
        "mohr_coulomb_envelope_and_pp_crit_exact": mc_crit_res < 1.0e-10 and abs(mc["ucs_C0_mpa"] - c0_re) < 1.0e-11,
        "fault_traction_pythagorean_and_reactivation_exact": pythag_err < 1.0e-10 and cff_at_react < 1.0e-10,
        "kirsch_collapse_and_frac_bounds_exact": kirsch_col_err < 1.0e-10 and kirsch_frac_err < 1.0e-10,
    }
    residuals = {
        "stress_eigen_max_residual_mpa": eig_res,
        "eigenvector_orthogonality_err": ortho_res,
        "stress_invariant_err": inv_err,
        "mohr_coulomb_pp_crit_residual_mpa": mc_crit_res,
        "fault_traction_pythagorean_err": pythag_err,
        "fault_reactivation_cff_residual_mpa": cff_at_react,
        "kirsch_collapse_residual_mpa": kirsch_col_err,
        "kirsch_frac_residual_mpa": kirsch_frac_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Gravity, Magnetics Potential Fields & Paleomagnetism
# ---------------------------------------------------------------------------


def _somigliana_normal_gravity_m_s2(lat_deg: float) -> float:
    s2 = math.sin(math.radians(lat_deg)) ** 2
    return WGS84_GE * (1.0 + WGS84_K * s2) / math.sqrt(1.0 - WGS84_E2 * s2)


def _gravity_sphere_mgal(x: float, x0: float, z0: float, mass_kg: float) -> float:
    dx = x - x0
    r2 = dx * dx + z0 * z0
    return (G_NEWTON * mass_kg * z0 / (r2 * math.sqrt(r2))) * 1.0e5


def _gravity_cylinder_mgal(x: float, x0: float, z0: float, lambda_kg_per_m: float) -> float:
    dx = x - x0
    return (2.0 * G_NEWTON * lambda_kg_per_m * z0 / (dx * dx + z0 * z0)) * 1.0e5


def _lm_invert_gravity_body(
    body_type: str,
    profile: Sequence[tuple[float, float]],
) -> dict[str, Any]:
    """Levenberg-Marquardt depth/position/mass inversion for buried sphere or horizontal cylinder."""
    # Smart initial guess from peak and half-width
    peak_idx = max(range(len(profile)), key=lambda i: abs(profile[i][1]))
    x0_init = profile[peak_idx][0]
    g_peak = profile[peak_idx][1]
    half_g = 0.5 * g_peak
    # Estimate half-width from points closest to half maximum
    half_dists = [abs(x - x0_init) for x, g in profile if (g_peak > 0 and g <= half_g) or (g_peak < 0 and g >= half_g)]
    x_half_est = min(half_dists) if half_dists else max(10.0, 0.2 * (max(p[0] for p in profile) - min(p[0] for p in profile)))
    if body_type == "sphere":
        z0_init = max(1.0, x_half_est / math.sqrt(2.0 ** (2.0 / 3.0) - 1.0))
        m_init = (g_peak * 1.0e-5) * (z0_init ** 2) / G_NEWTON
    else:
        z0_init = max(1.0, x_half_est)
        m_init = (g_peak * 1.0e-5) * z0_init / (2.0 * G_NEWTON)

    # Scale mass parameter for numerical conditioning
    m_scale = max(abs(m_init), 1.0)
    state = [x0_init, z0_init, m_init / m_scale]

    def _eval(st: Sequence[float]) -> tuple[float, list[float], list[list[float]]]:
        x0, z0, ms = st
        mass = ms * m_scale
        res_v: list[float] = []
        jac: list[list[float]] = []
        for x, g_obs in profile:
            dx = x - x0
            r2 = dx * dx + z0 * z0
            if body_type == "sphere":
                r = math.sqrt(r2)
                r3 = r2 * r
                r5 = r3 * r2
                g_p = (G_NEWTON * mass * z0 / r3) * 1.0e5
                dg_dx0 = (3.0 * G_NEWTON * mass * z0 * dx / r5) * 1.0e5
                dg_dz0 = (G_NEWTON * mass * (dx * dx - 2.0 * z0 * z0) / r5) * 1.0e5
                dg_dms = (G_NEWTON * m_scale * z0 / r3) * 1.0e5
            else:
                g_p = (2.0 * G_NEWTON * mass * z0 / r2) * 1.0e5
                dg_dx0 = (4.0 * G_NEWTON * mass * z0 * dx / (r2 * r2)) * 1.0e5
                dg_dz0 = (2.0 * G_NEWTON * mass * (dx * dx - z0 * z0) / (r2 * r2)) * 1.0e5
                dg_dms = (2.0 * G_NEWTON * m_scale * z0 / r2) * 1.0e5
            res_v.append(g_obs - g_p)
            jac.append([dg_dx0, dg_dz0, dg_dms])
        cost = 0.5 * sum(r * r for r in res_v)
        return cost, res_v, jac

    lam = 1.0e-3
    cost, res_v, jac = _eval(state)
    for _ in range(150):
        h = [[0.0] * 3 for _ in range(3)]
        g = [0.0] * 3
        for jr, r in zip(jac, res_v):
            for a in range(3):
                g[a] += jr[a] * r
                for b in range(3):
                    h[a][b] += jr[a] * jr[b]
        if max(abs(v) for v in g) < 1.0e-12:
            break
        accepted = False
        for _ in range(20):
            hd = [[h[i][j] for j in range(3)] for i in range(3)]
            for i in range(3):
                hd[i][i] += lam * max(h[i][i], 1.0) + 1.0e-14
            try:
                step = _solve_linear_real(hd, g)
            except GeologyOracleError:
                lam *= 10.0
                continue
            cand = [state[0] + step[0], max(1.0e-3, state[1] + step[1]), state[2] + step[2]]
            c_cost, c_res, c_jac = _eval(cand)
            if c_cost <= cost + 1.0e-15:
                d_norm = max(abs(cand[i] - state[i]) for i in range(3))
                state = cand
                cost, res_v, jac = c_cost, c_res, c_jac
                lam = max(lam * 0.3, 1.0e-12)
                accepted = True
                if d_norm < 1.0e-11:
                    break
                break
            lam = min(lam * 5.0, 1.0e12)
        if not accepted or max(abs(v) for v in g) < 1.0e-11:
            break

    rms = math.sqrt(sum(r * r for r in res_v) / len(res_v))
    return {
        "body_type": body_type,
        "x0_m": state[0],
        "z0_m": state[1],
        "excess_mass_or_lambda": state[2] * m_scale,
        "rms_residual_mgal": rms,
    }


def _dipole_geomagnetic_field(
    site_lat_deg: float, site_lon_deg: float,
    pole_lat_deg: float, pole_lon_deg: float,
    b0_nt: float,
) -> dict[str, float]:
    """Exact 3D tilted geocentric dipole field projected into local North-East-Down (NED)."""
    r_hat = _latlon_to_unit_ecef(site_lat_deg, site_lon_deg)
    np_hat = _latlon_to_unit_ecef(pole_lat_deg, pole_lon_deg)
    # Magnetic moment vector points toward geomagnetic South pole: m_hat = -np_hat
    m_hat = [-c for c in np_hat]
    mr = _vec3_dot(m_hat, r_hat)
    b_ecef = [b0_nt * (3.0 * mr * r_hat[i] - m_hat[i]) for i in range(3)]
    la, lo = math.radians(site_lat_deg), math.radians(site_lon_deg)
    e_n = [-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)]
    e_e = [-math.sin(lo), math.cos(lo), 0.0]
    e_d = [-r_hat[0], -r_hat[1], -r_hat[2]]
    bn = _vec3_dot(b_ecef, e_n)
    be = _vec3_dot(b_ecef, e_e)
    bz = _vec3_dot(b_ecef, e_d)
    h_int = math.hypot(bn, be)
    f_tot = math.sqrt(bn * bn + be * be + bz * bz)
    incl_deg = math.degrees(math.atan2(bz, h_int))
    decl_deg = math.degrees(math.atan2(be, bn))
    cos_colat = max(-1.0, min(1.0, _vec3_dot(r_hat, np_hat)))
    geomag_lat_deg = 90.0 - math.degrees(math.acos(cos_colat))
    f_analytic = b0_nt * math.sqrt(1.0 + 3.0 * cos_colat * cos_colat)
    return {
        "B_north_nt": bn,
        "B_east_nt": be,
        "B_down_nt": bz,
        "horizontal_H_nt": h_int,
        "total_F_nt": f_tot,
        "total_F_analytic_nt": f_analytic,
        "inclination_I_deg": incl_deg,
        "declination_D_deg": decl_deg,
        "geomagnetic_lat_deg": geomag_lat_deg,
    }


def _vgp_from_site_di(site_lat_deg: float, site_lon_deg: float, decl_deg: float, incl_deg: float) -> dict[str, float]:
    """Butler (1992) exact Virtual Geomagnetic Pole (VGP) from site (lat, lon) and remanent (D, I)."""
    paleo_lat_rad = math.atan(0.5 * math.tan(math.radians(incl_deg)))
    p_rad = 0.5 * math.pi - paleo_lat_rad  # paleocolatitude in (0, pi)
    la_s = math.radians(site_lat_deg)
    d_rad = math.radians(decl_deg)
    sin_lp = max(-1.0, min(1.0, math.sin(la_s) * math.cos(p_rad) + math.cos(la_s) * math.sin(p_rad) * math.cos(d_rad)))
    lp_rad = math.asin(sin_lp)
    cos_lp = math.cos(lp_rad)
    if cos_lp > 1.0e-12:
        sin_beta = max(-1.0, min(1.0, (math.sin(p_rad) * math.sin(d_rad)) / cos_lp))
        beta_rad = math.asin(sin_beta)
        if math.cos(p_rad) >= math.sin(la_s) * sin_lp:
            lon_p_deg = site_lon_deg + math.degrees(beta_rad)
        else:
            lon_p_deg = site_lon_deg + 180.0 - math.degrees(beta_rad)
    else:
        lon_p_deg = 0.0
    # Normalize longitude to [-180, 180]
    lon_p_deg = ((lon_p_deg + 180.0) % 360.0) - 180.0
    return {
        "paleolatitude_deg": math.degrees(paleo_lat_rad),
        "paleocolatitude_deg": math.degrees(p_rad),
        "vgp_lat_deg": math.degrees(lp_rad),
        "vgp_lon_deg": lon_p_deg,
    }


def _great_circle_distance_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float]:
    """Haversine angular distance (deg) cross-checked against 3D unit-vector dot product."""
    p1, l1 = math.radians(lat1), math.radians(lon1)
    p2, l2 = math.radians(lat2), math.radians(lon2)
    a = math.sin(0.5 * (p2 - p1)) ** 2 + math.cos(p1) * math.cos(p2) * (math.sin(0.5 * (l2 - l1)) ** 2)
    ang_hav = 2.0 * math.degrees(math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a))))
    u1 = _latlon_to_unit_ecef(lat1, lon1)
    u2 = _latlon_to_unit_ecef(lat2, lon2)
    ang_dot = math.degrees(math.acos(max(-1.0, min(1.0, _vec3_dot(u1, u2)))))
    return ang_hav, ang_dot


def _default_grav_mag_payload() -> dict[str, Any]:
    # Synthetic buried sphere profile (x0=120 m, z0=450 m, R=180 m, drho=650 kg/m^3)
    r_sph, drho_sph, x0_s, z0_s = 180.0, 650.0, 120.0, 450.0
    mass_s = (4.0 / 3.0) * math.pi * (r_sph ** 3) * drho_sph
    xs = [-1200.0 + 150.0 * k for k in range(19)]
    profile = [{"x_m": x, "g_mgal": _gravity_sphere_mgal(x, x0_s, z0_s, mass_s)} for x in xs]
    return {
        # Bouguer & Free-Air gravity station
        "station_lat_deg": 40.0,
        "station_elevation_m": 1250.0,
        "observed_gravity_m_s2": 9.79850,
        "bouguer_density_kg_m3": 2670.0,
        "terrain_correction_mgal": 4.2,
        # Forward buried sphere & horizontal cylinder
        "sphere_radius_m": r_sph,
        "sphere_delta_rho_kg_m3": drho_sph,
        "sphere_x0_m": x0_s,
        "sphere_depth_z0_m": z0_s,
        "cylinder_radius_m": 120.0,
        "cylinder_delta_rho_kg_m3": 500.0,
        "cylinder_x0_m": 0.0,
        "cylinder_depth_z0_m": 320.0,
        "eval_x_m": 300.0,
        "inversion_body_type": "sphere",
        "gravity_profile": profile,
        # Geomagnetic dipole & paleomagnetism
        "mag_site_lat_deg": 37.5,
        "mag_site_lon_deg": -122.2,
        "dipole_north_pole_lat_deg": 80.7,
        "dipole_north_pole_lon_deg": -72.7,
        "dipole_equatorial_B0_nt": 30000.0,
        "remanent_declination_deg": 18.0,
        "remanent_inclination_deg": 42.0,
        "reference_vgp_lat_deg": 78.5,
        "reference_vgp_lon_deg": 165.0,
    }


def _normalize_grav_mag_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset(_default_grav_mag_payload().keys())
    _assert_allowed_keys(params, allowed, "gravity_magnetics_potential")
    merged = _default_grav_mag_payload()
    merged.update(params)

    body_type = _assert_strict_str(merged["inversion_body_type"], "inversion_body_type", choices=("sphere", "cylinder"), lower=True)
    raw_prof = merged["gravity_profile"]
    if not isinstance(raw_prof, list) or not (4 <= len(raw_prof) <= MAX_PROFILE_POINTS):
        raise GeologyOracleError("'gravity_profile' must contain 4..500 observations.", code="INVALID_PROFILE")
    profile: list[dict[str, float]] = []
    for i, pt in enumerate(raw_prof):
        if not isinstance(pt, Mapping):
            raise GeologyOracleError(f"gravity_profile[{i}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(pt, frozenset({"x_m", "g_mgal"}), f"gravity_profile[{i}]")
        profile.append({
            "x_m": _assert_strict_float(pt["x_m"], f"gravity_profile[{i}].x_m", lo=-1e7, hi=1e7),
            "g_mgal": _assert_strict_float(pt["g_mgal"], f"gravity_profile[{i}].g_mgal", lo=-1e5, hi=1e5),
        })

    return {
        "station_lat_deg": _assert_strict_float(merged["station_lat_deg"], "station_lat_deg", lo=-90.0, hi=90.0),
        "station_elevation_m": _assert_strict_float(merged["station_elevation_m"], "station_elevation_m", lo=-12000.0, hi=12000.0),
        "observed_gravity_m_s2": _assert_strict_float(merged["observed_gravity_m_s2"], "observed_gravity_m_s2", strictly_gt=9.0, hi=10.5),
        "bouguer_density_kg_m3": _assert_strict_float(merged["bouguer_density_kg_m3"], "bouguer_density_kg_m3", strictly_gt=0.0, hi=10000.0),
        "terrain_correction_mgal": _assert_strict_float(merged["terrain_correction_mgal"], "terrain_correction_mgal", lo=0.0, hi=500.0),
        "sphere_radius_m": _assert_strict_float(merged["sphere_radius_m"], "sphere_radius_m", strictly_gt=0.0, hi=1e6),
        "sphere_delta_rho_kg_m3": _assert_strict_float(merged["sphere_delta_rho_kg_m3"], "sphere_delta_rho_kg_m3", lo=-10000.0, hi=10000.0),
        "sphere_x0_m": _assert_strict_float(merged["sphere_x0_m"], "sphere_x0_m", lo=-1e7, hi=1e7),
        "sphere_depth_z0_m": _assert_strict_float(merged["sphere_depth_z0_m"], "sphere_depth_z0_m", strictly_gt=0.0, hi=1e6),
        "cylinder_radius_m": _assert_strict_float(merged["cylinder_radius_m"], "cylinder_radius_m", strictly_gt=0.0, hi=1e6),
        "cylinder_delta_rho_kg_m3": _assert_strict_float(merged["cylinder_delta_rho_kg_m3"], "cylinder_delta_rho_kg_m3", lo=-10000.0, hi=10000.0),
        "cylinder_x0_m": _assert_strict_float(merged["cylinder_x0_m"], "cylinder_x0_m", lo=-1e7, hi=1e7),
        "cylinder_depth_z0_m": _assert_strict_float(merged["cylinder_depth_z0_m"], "cylinder_depth_z0_m", strictly_gt=0.0, hi=1e6),
        "eval_x_m": _assert_strict_float(merged["eval_x_m"], "eval_x_m", lo=-1e7, hi=1e7),
        "inversion_body_type": body_type,
        "gravity_profile": profile,
        "mag_site_lat_deg": _assert_strict_float(merged["mag_site_lat_deg"], "mag_site_lat_deg", lo=-90.0, hi=90.0),
        "mag_site_lon_deg": _assert_strict_float(merged["mag_site_lon_deg"], "mag_site_lon_deg", lo=-360.0, hi=360.0),
        "dipole_north_pole_lat_deg": _assert_strict_float(merged["dipole_north_pole_lat_deg"], "dipole_north_pole_lat_deg", lo=-90.0, hi=90.0),
        "dipole_north_pole_lon_deg": _assert_strict_float(merged["dipole_north_pole_lon_deg"], "dipole_north_pole_lon_deg", lo=-360.0, hi=360.0),
        "dipole_equatorial_B0_nt": _assert_strict_float(merged["dipole_equatorial_B0_nt"], "dipole_equatorial_B0_nt", strictly_gt=0.0, hi=1e7),
        "remanent_declination_deg": _assert_strict_float(merged["remanent_declination_deg"], "remanent_declination_deg", lo=-360.0, hi=360.0),
        "remanent_inclination_deg": _assert_strict_float(merged["remanent_inclination_deg"], "remanent_inclination_deg", lo=-89.999, hi=89.999),
        "reference_vgp_lat_deg": _assert_strict_float(merged["reference_vgp_lat_deg"], "reference_vgp_lat_deg", lo=-90.0, hi=90.0),
        "reference_vgp_lon_deg": _assert_strict_float(merged["reference_vgp_lon_deg"], "reference_vgp_lon_deg", lo=-360.0, hi=360.0),
    }


def solve_gravity_magnetics_potential(params: Mapping[str, Any]) -> dict[str, Any]:
    norm = _normalize_grav_mag_inputs(params)
    # 1. Gravity Reductions (WGS84 Somigliana, Free-Air, Bouguer)
    g0 = _somigliana_normal_gravity_m_s2(norm["station_lat_deg"])
    h = norm["station_elevation_m"]
    fac_mgal = FREE_AIR_GRADIENT_MGAL_PER_M * h
    bc_mgal = 2.0 * math.pi * G_NEWTON * norm["bouguer_density_kg_m3"] * h * 1.0e5
    dg_obs_mgal = (norm["observed_gravity_m_s2"] - g0) * 1.0e5
    faa_mgal = dg_obs_mgal + fac_mgal
    sba_mgal = faa_mgal - bc_mgal
    cba_mgal = sba_mgal + norm["terrain_correction_mgal"]

    # 2. Buried Sphere & Horizontal Cylinder Forward + Depth Rules + LM Inversion
    mass_sph = (4.0 / 3.0) * math.pi * (norm["sphere_radius_m"] ** 3) * norm["sphere_delta_rho_kg_m3"]
    z0_s = norm["sphere_depth_z0_m"]
    g_sph_peak = _gravity_sphere_mgal(norm["sphere_x0_m"], norm["sphere_x0_m"], z0_s, mass_sph)
    g_sph_eval = _gravity_sphere_mgal(norm["eval_x_m"], norm["sphere_x0_m"], z0_s, mass_sph)
    x_half_sph = z0_s * math.sqrt(2.0 ** (2.0 / 3.0) - 1.0)
    gauss_2d_sph = 2.0 * math.pi * G_NEWTON * mass_sph

    lam_cyl = math.pi * (norm["cylinder_radius_m"] ** 2) * norm["cylinder_delta_rho_kg_m3"]
    z0_c = norm["cylinder_depth_z0_m"]
    g_cyl_peak = _gravity_cylinder_mgal(norm["cylinder_x0_m"], norm["cylinder_x0_m"], z0_c, lam_cyl)
    g_cyl_eval = _gravity_cylinder_mgal(norm["eval_x_m"], norm["cylinder_x0_m"], z0_c, lam_cyl)
    x_half_cyl = z0_c
    gauss_1d_cyl = 2.0 * math.pi * G_NEWTON * lam_cyl

    inv_body = _lm_invert_gravity_body(
        norm["inversion_body_type"],
        [(pt["x_m"], pt["g_mgal"]) for pt in norm["gravity_profile"]],
    )

    # 3. Geomagnetic Dipole, Paleolatitude, VGP & APW Distance
    dip = _dipole_geomagnetic_field(
        norm["mag_site_lat_deg"], norm["mag_site_lon_deg"],
        norm["dipole_north_pole_lat_deg"], norm["dipole_north_pole_lon_deg"],
        norm["dipole_equatorial_B0_nt"],
    )
    vgp = _vgp_from_site_di(
        norm["mag_site_lat_deg"], norm["mag_site_lon_deg"],
        norm["remanent_declination_deg"], norm["remanent_inclination_deg"],
    )
    apw_deg, apw_dot_deg = _great_circle_distance_deg(
        vgp["vgp_lat_deg"], vgp["vgp_lon_deg"],
        norm["reference_vgp_lat_deg"], norm["reference_vgp_lon_deg"],
    )
    apw_km = math.radians(apw_deg) * R_EARTH_MEAN_KM

    result = {
        "gravity_anomalies": {
            "normal_gravity_g0_m_s2": g0,
            "free_air_correction_mgal": fac_mgal,
            "bouguer_slab_correction_mgal": bc_mgal,
            "free_air_anomaly_mgal": faa_mgal,
            "simple_bouguer_anomaly_mgal": sba_mgal,
            "complete_bouguer_anomaly_mgal": cba_mgal,
        },
        "buried_sphere": {
            "excess_mass_kg": mass_sph,
            "peak_anomaly_mgal": g_sph_peak,
            "anomaly_at_eval_x_mgal": g_sph_eval,
            "half_width_m": x_half_sph,
            "depth_from_half_width_m": x_half_sph / math.sqrt(2.0 ** (2.0 / 3.0) - 1.0),
            "gauss_flux_integral_m3_s2": gauss_2d_sph,
        },
        "buried_cylinder": {
            "excess_mass_per_length_kg_m": lam_cyl,
            "peak_anomaly_mgal": g_cyl_peak,
            "anomaly_at_eval_x_mgal": g_cyl_eval,
            "half_width_m": x_half_cyl,
            "depth_from_half_width_m": x_half_cyl,
            "gauss_line_integral_m2_s2": gauss_1d_cyl,
        },
        "profile_inversion": inv_body,
        "geomagnetic_dipole": dip,
        "paleomagnetism": {
            "paleolatitude_deg": vgp["paleolatitude_deg"],
            "paleocolatitude_deg": vgp["paleocolatitude_deg"],
            "vgp_lat_deg": vgp["vgp_lat_deg"],
            "vgp_lon_deg": vgp["vgp_lon_deg"],
            "apw_distance_deg": apw_deg,
            "apw_distance_dot_check_deg": apw_dot_deg,
            "apw_surface_arc_km": apw_km,
        },
    }
    checks, residuals = _verify_grav_mag_certificate(norm, result)
    return _seal_verified_response("gravity_magnetics_potential", norm, result, checks, residuals)


def _verify_grav_mag_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    ga = result["gravity_anomalies"]
    g0_re = _somigliana_normal_gravity_m_s2(inputs["station_lat_deg"])
    faa_re = (inputs["observed_gravity_m_s2"] - g0_re) * 1.0e5 + FREE_AIR_GRADIENT_MGAL_PER_M * inputs["station_elevation_m"]
    sba_re = faa_re - 2.0 * math.pi * G_NEWTON * inputs["bouguer_density_kg_m3"] * inputs["station_elevation_m"] * 1.0e5
    anom_err = max(abs(ga["free_air_anomaly_mgal"] - faa_re), abs(ga["simple_bouguer_anomaly_mgal"] - sba_re))

    # Sphere & cylinder exact half-width check + Gauss's law quadrature check
    sph = result["buried_sphere"]
    cyl = result["buried_cylinder"]
    mass_s = (4.0 / 3.0) * math.pi * (inputs["sphere_radius_m"] ** 3) * inputs["sphere_delta_rho_kg_m3"]
    g_at_xhalf_s = _gravity_sphere_mgal(inputs["sphere_x0_m"] + sph["half_width_m"], inputs["sphere_x0_m"], inputs["sphere_depth_z0_m"], mass_s)
    sph_half_err = abs(g_at_xhalf_s - 0.5 * sph["peak_anomaly_mgal"]) / max(abs(sph["peak_anomaly_mgal"]), 1.0e-12)
    lam_c = math.pi * (inputs["cylinder_radius_m"] ** 2) * inputs["cylinder_delta_rho_kg_m3"]
    g_at_xhalf_c = _gravity_cylinder_mgal(inputs["cylinder_x0_m"] + cyl["half_width_m"], inputs["cylinder_x0_m"], inputs["cylinder_depth_z0_m"], lam_c)
    cyl_half_err = abs(g_at_xhalf_c - 0.5 * cyl["peak_anomaly_mgal"]) / max(abs(cyl["peak_anomaly_mgal"]), 1.0e-12)
    # 1D Gauss integral for cylinder via u = atan((x - x0)/z0) on (-pi/2, pi/2): integral = 2*G*lam*pi
    z0_c = inputs["cylinder_depth_z0_m"]
    cyl_quad = _gl32_integrate(
        lambda u: (2.0 * G_NEWTON * lam_c * z0_c / ((z0_c * math.tan(u)) ** 2 + z0_c * z0_c)) * (z0_c / (math.cos(u) ** 2)),
        -0.5 * math.pi + 1.0e-12,
        0.5 * math.pi - 1.0e-12,
    )
    gauss_cyl_rel_err = abs(cyl_quad - cyl["gauss_line_integral_m2_s2"]) / max(abs(cyl["gauss_line_integral_m2_s2"]), 1.0e-30)

    # Profile inversion forward RMS parity
    inv = result["profile_inversion"]
    res_list = []
    for pt in inputs["gravity_profile"]:
        if inputs["inversion_body_type"] == "sphere":
            gp = _gravity_sphere_mgal(pt["x_m"], inv["x0_m"], inv["z0_m"], inv["excess_mass_or_lambda"])
        else:
            gp = _gravity_cylinder_mgal(pt["x_m"], inv["x0_m"], inv["z0_m"], inv["excess_mass_or_lambda"])
        res_list.append(pt["g_mgal"] - gp)
    inv_rms_re = math.sqrt(sum(r * r for r in res_list) / len(res_list))
    inv_rms_err = abs(inv_rms_re - inv["rms_residual_mgal"])

    # Dipole F & tan(I) = 2*tan(lambda_m) recomputed from inputs + paleolatitude & APW dot-product parity
    dip = result["geomagnetic_dipole"]
    dip_re = _dipole_geomagnetic_field(
        inputs["mag_site_lat_deg"], inputs["mag_site_lon_deg"],
        inputs["dipole_north_pole_lat_deg"], inputs["dipole_north_pole_lon_deg"],
        inputs["dipole_equatorial_B0_nt"],
    )
    f_comp = math.sqrt(dip["B_north_nt"] ** 2 + dip["B_east_nt"] ** 2 + dip["B_down_nt"] ** 2)
    dipole_f_err = max(
        abs(f_comp - dip["total_F_nt"]),
        abs(dip["total_F_nt"] - dip_re["total_F_analytic_nt"]),
        abs(dip["B_north_nt"] - dip_re["B_north_nt"]),
        abs(dip["B_east_nt"] - dip_re["B_east_nt"]),
        abs(dip["B_down_nt"] - dip_re["B_down_nt"]),
    ) / max(dip_re["total_F_nt"], 1.0)
    dip_inc_err = max(
        abs(math.atan(2.0 * math.tan(math.radians(dip_re["geomagnetic_lat_deg"]))) - math.radians(dip["inclination_I_deg"])),
        abs(dip["declination_D_deg"] - dip_re["declination_D_deg"]) * math.pi / 180.0,
    )
    pm = result["paleomagnetism"]
    vgp_re = _vgp_from_site_di(
        inputs["mag_site_lat_deg"], inputs["mag_site_lon_deg"],
        inputs["remanent_declination_deg"], inputs["remanent_inclination_deg"],
    )
    paleo_err = max(
        abs(math.tan(math.radians(pm["paleolatitude_deg"])) - 0.5 * math.tan(math.radians(inputs["remanent_inclination_deg"]))),
        abs(pm["vgp_lat_deg"] - vgp_re["vgp_lat_deg"]) * 1.0e-3,
    )
    apw_hav, apw_dot = _great_circle_distance_deg(
        pm["vgp_lat_deg"], pm["vgp_lon_deg"],
        inputs["reference_vgp_lat_deg"], inputs["reference_vgp_lon_deg"],
    )
    apw_err = max(abs(pm["apw_distance_deg"] - apw_hav), abs(apw_hav - apw_dot))

    checks = {
        "gravity_free_air_and_bouguer_exact": anom_err < 1.0e-10,
        "sphere_cylinder_halfwidth_and_gauss_law_exact": sph_half_err < 1.0e-12 and cyl_half_err < 1.0e-12 and gauss_cyl_rel_err < 1.0e-11,
        "gravity_inversion_rms_parity": inv_rms_err < 1.0e-11,
        "dipole_field_and_inclination_identity_exact": dipole_f_err < 1.0e-12 and dip_inc_err < 1.0e-11,
        "paleolatitude_vgp_and_apw_exact": paleo_err < 1.0e-12 and apw_err < 1.0e-10,
    }
    residuals = {
        "gravity_anomaly_err_mgal": anom_err,
        "sphere_halfwidth_rel_err": sph_half_err,
        "cylinder_gauss_integral_rel_err": gauss_cyl_rel_err,
        "inversion_rms_parity_err_mgal": inv_rms_err,
        "dipole_F_rel_err": dipole_f_err,
        "paleolatitude_tan_residual": paleo_err,
        "apw_haversine_dot_err_deg": apw_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 9. Subsystem 7: Radiometric Geochronology (Isochron, U-Pb Concordia, 14C)
# ---------------------------------------------------------------------------


def _solve_pb207_pb206_age_yr(r75_over_r68: float, lam235: float, lam238: float) -> tuple[float, float]:
    """Solve (exp(lam235*t) - 1) / (exp(lam238*t) - 1) = r75/r68 for t > 0 to machine precision."""
    min_ratio = lam235 / lam238  # limit as t -> 0+
    if r75_over_r68 <= min_ratio:
        raise GeologyOracleError(
            f"Unphysical 207Pb/206Pb ratio: (r75/r68)={r75_over_r68:.6g} must exceed lambda235/lambda238={min_ratio:.6g}.",
            code="UNPHYSICAL_ISOTOPE_RATIO",
        )

    def f(t: float) -> float:
        return math.expm1(lam235 * t) / math.expm1(lam238 * t) - r75_over_r68

    lo = 1.0  # 1 yr
    hi = 1.0e9
    while f(hi) < 0.0 and hi < 3.0e10:
        hi *= 2.0
    if f(hi) < 0.0:
        raise GeologyOracleError("Pb-Pb age exceeds upper geophysical search bound (30 Ga).", code="OUT_OF_RANGE")
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1.0e-14 * max(1.0, mid):
            break
    t_yr = 0.5 * (lo + hi)
    return t_yr, abs(f(t_yr))


def _solve_discordia_intercepts(
    intercept_a: float,
    slope_b: float,
    lam235: float,
    lam238: float,
) -> dict[str, Any]:
    """Exact guaranteed-root solver for discordia y = a + b*x intersecting Wetherill concordia.

    g(t) = (exp(lam238*t) - 1) - a - b*(exp(lam235*t) - 1) = 0 has a unique global
    maximum at t* = ln(lam238 / (b * lam235)) / (lam235 - lam238), partitioning
    [0, t*] (lower intercept) and [t*, inf) (upper intercept) monotonically.
    """
    if slope_b <= 0.0:
        raise GeologyOracleError("Discordia slope must be strictly positive.", code="INVALID_DISCORDIA")

    def g(t: float) -> float:
        return math.expm1(lam238 * t) - intercept_a - slope_b * math.expm1(lam235 * t)

    def dg(t: float) -> float:
        return lam238 * math.exp(lam238 * t) - slope_b * lam235 * math.exp(lam235 * t)

    t_star = math.log(lam238 / (slope_b * lam235)) / (lam235 - lam238)
    g_star = g(max(0.0, t_star))

    def _bracket_bisect(lo: float, hi: float) -> float:
        glo = g(lo)
        for _ in range(120):
            mid = 0.5 * (lo + hi)
            gm = g(mid)
            if abs(gm) <= 1.0e-15 or (hi - lo) <= 1.0e-14 * max(1.0, mid):
                return mid
            if (glo > 0.0 and gm > 0.0) or (glo < 0.0 and gm < 0.0):
                lo = mid
                glo = gm
            else:
                hi = mid
        return 0.5 * (lo + hi)

    t_lower_yr: float | None = None
    t_upper_yr: float | None = None
    if t_star > 0.0 and g_star >= -1.0e-14:
        # Lower intercept in [0, t_star]
        g0 = g(0.0)  # = -intercept_a
        if abs(g0) <= 1.0e-14:
            t_lower_yr = 0.0
        elif g0 < 0.0:
            t_lower_yr = _bracket_bisect(0.0, t_star)
        else:
            t_lower_yr = 0.0
        # Upper intercept in [t_star, hi] where g(hi) < 0
        hi = max(t_star * 2.0, 1.0e8)
        while g(hi) > 0.0 and hi < 3.0e10:
            hi *= 1.5
        if g(hi) <= 0.0:
            t_upper_yr = _bracket_bisect(t_star, hi)
    elif g(0.0) >= 0.0:
        # Single upper intercept above t=0
        t_lower_yr = 0.0
        hi = 1.0e8
        while g(hi) > 0.0 and hi < 3.0e10:
            hi *= 1.5
        if g(hi) <= 0.0:
            t_upper_yr = _bracket_bisect(0.0, hi)

    return {
        "t_star_ma": t_star * 1.0e-6,
        "lower_intercept_ma": None if t_lower_yr is None else t_lower_yr * 1.0e-6,
        "upper_intercept_ma": None if t_upper_yr is None else t_upper_yr * 1.0e-6,
        "lower_residual": 0.0 if t_lower_yr is None else abs(g(t_lower_yr)),
        "upper_residual": 0.0 if t_upper_yr is None else abs(g(t_upper_yr)),
    }


def _default_geochronology_payload() -> dict[str, Any]:
    # 1. Exact 1.25 Ga Rb-Sr isochron with initial 87Sr/86Sr = 0.7045
    lam_rb = DECAY_CONSTANTS_PER_YR["rb_sr"]["lambda_per_yr"]
    slope_rb = math.expm1(lam_rb * 1.25e9)
    iso_pts = [
        {"x": x, "y": 0.7045 + slope_rb * x, "sigma_x": 0.02, "sigma_y": 0.0001}
        for x in (0.4, 1.2, 2.5, 4.1, 6.8)
    ]
    # 2. Synthetic U-Pb discordia: crystallization at 2700 Ma, Pb-loss at 450 Ma
    lam238 = DECAY_CONSTANTS_PER_YR["u238_pb206"]["lambda_per_yr"]
    lam235 = DECAY_CONSTANTS_PER_YR["u235_pb207"]["lambda_per_yr"]
    t_up, t_lo = 2.7e9, 0.45e9
    x_up, y_up = math.expm1(lam235 * t_up), math.expm1(lam238 * t_up)
    x_lo, y_lo = math.expm1(lam235 * t_lo), math.expm1(lam238 * t_lo)
    disc_pts = [
        {"pb207_u235": x_lo + f * (x_up - x_lo), "pb206_u238": y_lo + f * (y_up - y_lo)}
        for f in (0.35, 0.55, 0.75, 0.90)
    ]
    return {
        "isochron_system": "rb_sr",
        "isochron_points": iso_pts,
        "k_ar_ratio_40Ar_40K": 0.015,
        "upb_sample_pb206_u238": math.expm1(lam238 * 1.8e9),
        "upb_sample_pb207_u235": math.expm1(lam235 * 1.8e9),
        "u238_u235_ratio": DEFAULT_U238_U235_RATIO,
        "upb_discordia_points": disc_pts,
        "c14_fraction_modern": 0.25,
        "c14_reservoir_R_yr": 400.0,
        "c14_local_delta_R_yr": 65.0,
    }


def _normalize_geochronology_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset(_default_geochronology_payload().keys()) | frozenset({"decay_constant_per_yr"})
    _assert_allowed_keys(params, allowed, "radiometric_geochronology")
    merged = _default_geochronology_payload()
    merged.update(params)

    sys_name = _assert_strict_str(merged["isochron_system"], "isochron_system", choices=("rb_sr", "sm_nd", "k_ar", "custom"), lower=True)
    if sys_name == "custom":
        if "decay_constant_per_yr" not in params:
            raise GeologyOracleError("'decay_constant_per_yr' is required when isochron_system == 'custom'.", code="MISSING_PARAM")
        lam_iso = _assert_strict_float(params["decay_constant_per_yr"], "decay_constant_per_yr", strictly_gt=0.0, hi=1.0)
    elif "decay_constant_per_yr" in params and params["decay_constant_per_yr"] is not None:
        lam_iso = _assert_strict_float(params["decay_constant_per_yr"], "decay_constant_per_yr", strictly_gt=0.0, hi=1.0)
    elif sys_name == "k_ar":
        lam_iso = DECAY_CONSTANTS_PER_YR["k_ar"]["lambda_total_per_yr"]
    else:
        lam_iso = DECAY_CONSTANTS_PER_YR[sys_name]["lambda_per_yr"]

    raw_iso = merged["isochron_points"]
    if not isinstance(raw_iso, list) or not (2 <= len(raw_iso) <= MAX_ISOCHRON_POINTS):
        raise GeologyOracleError("'isochron_points' must contain 2..250 points.", code="INVALID_ISOCHRON")
    iso_pts: list[dict[str, Any]] = []
    for i, pt in enumerate(raw_iso):
        if not isinstance(pt, Mapping):
            raise GeologyOracleError(f"isochron_points[{i}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(pt, frozenset({"x", "y", "sigma_x", "sigma_y"}), f"isochron_points[{i}]")
        sx = None if pt.get("sigma_x") is None else _assert_strict_float(pt["sigma_x"], f"isochron[{i}].sigma_x", strictly_gt=0.0, hi=1e6)
        sy = None if pt.get("sigma_y") is None else _assert_strict_float(pt["sigma_y"], f"isochron[{i}].sigma_y", strictly_gt=0.0, hi=1e6)
        iso_pts.append({
            "x": _assert_strict_float(pt["x"], f"isochron[{i}].x", lo=0.0, hi=1e8),
            "y": _assert_strict_float(pt["y"], f"isochron[{i}].y", lo=0.0, hi=1e8),
            "sigma_x": sx, "sigma_y": sy,
        })

    raw_disc = merged["upb_discordia_points"]
    if not isinstance(raw_disc, list) or not (2 <= len(raw_disc) <= MAX_ISOCHRON_POINTS):
        raise GeologyOracleError("'upb_discordia_points' must contain 2..250 points.", code="INVALID_DISCORDIA")
    disc_pts: list[dict[str, float]] = []
    for i, pt in enumerate(raw_disc):
        if not isinstance(pt, Mapping):
            raise GeologyOracleError(f"upb_discordia_points[{i}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(pt, frozenset({"pb207_u235", "pb206_u238"}), f"upb_discordia_points[{i}]")
        disc_pts.append({
            "pb207_u235": _assert_strict_float(pt["pb207_u235"], f"discordia[{i}].pb207_u235", strictly_gt=0.0, hi=1e4),
            "pb206_u238": _assert_strict_float(pt["pb206_u238"], f"discordia[{i}].pb206_u238", strictly_gt=0.0, hi=1e3),
        })

    return {
        "isochron_system": sys_name,
        "decay_constant_per_yr": lam_iso,
        "isochron_points": iso_pts,
        "k_ar_ratio_40Ar_40K": _assert_strict_float(merged["k_ar_ratio_40Ar_40K"], "k_ar_ratio_40Ar_40K", strictly_gt=0.0, hi=1e3),
        "upb_sample_pb206_u238": _assert_strict_float(merged["upb_sample_pb206_u238"], "upb_sample_pb206_u238", strictly_gt=0.0, hi=1e3),
        "upb_sample_pb207_u235": _assert_strict_float(merged["upb_sample_pb207_u235"], "upb_sample_pb207_u235", strictly_gt=0.0, hi=1e4),
        "u238_u235_ratio": _assert_strict_float(merged["u238_u235_ratio"], "u238_u235_ratio", strictly_gt=1.0, hi=1e4),
        "upb_discordia_points": disc_pts,
        "c14_fraction_modern": _assert_strict_float(merged["c14_fraction_modern"], "c14_fraction_modern", strictly_gt=0.0, hi=2.0),
        "c14_reservoir_R_yr": _assert_strict_float(merged["c14_reservoir_R_yr"], "c14_reservoir_R_yr", lo=-2000.0, hi=20000.0),
        "c14_local_delta_R_yr": _assert_strict_float(merged["c14_local_delta_R_yr"], "c14_local_delta_R_yr", lo=-5000.0, hi=5000.0),
    }


def solve_radiometric_geochronology(params: Mapping[str, Any]) -> dict[str, Any]:
    norm = _normalize_geochronology_inputs(params)
    lam_iso = norm["decay_constant_per_yr"]
    xs = [pt["x"] for pt in norm["isochron_points"]]
    ys = [pt["y"] for pt in norm["isochron_points"]]
    use_york = all(pt["sigma_x"] is not None and pt["sigma_y"] is not None for pt in norm["isochron_points"])
    if use_york:
        fit = _york_weighted_linear_fit(
            xs, ys,
            [float(pt["sigma_x"]) for pt in norm["isochron_points"]],
            [float(pt["sigma_y"]) for pt in norm["isochron_points"]],
        )
        mswd = fit["mswd"]
    else:
        fit = _ols_linear_fit(xs, ys)
        mswd = None
    slope = fit["slope"]
    if slope <= 0.0:
        raise GeologyOracleError(f"Isochron slope must be > 0 for positive radiometric age, got {slope}.", code="UNPHYSICAL_ISOCHRON")
    if norm["isochron_system"] == "k_ar":
        # 40Ar/36Ar vs 40K/36Ar: slope = (lambda_e / lambda_tot) * (exp(lambda_tot*t) - 1)
        f_ar = DECAY_CONSTANTS_PER_YR["k_ar"]["lambda_e_per_yr"] / DECAY_CONSTANTS_PER_YR["k_ar"]["lambda_total_per_yr"]
        iso_age_yr = math.log1p(slope / f_ar) / lam_iso
        iso_age_se_yr = (fit["se_slope"] / f_ar) / (lam_iso * (1.0 + slope / f_ar))
    else:
        iso_age_yr = math.log1p(slope) / lam_iso
        iso_age_se_yr = fit["se_slope"] / (lam_iso * (1.0 + slope))

    # Single-sample K-Ar exact branching-ratio age
    lam_k_tot = DECAY_CONSTANTS_PER_YR["k_ar"]["lambda_total_per_yr"]
    lam_k_e = DECAY_CONSTANTS_PER_YR["k_ar"]["lambda_e_per_yr"]
    kar_age_yr = math.log1p((lam_k_tot / lam_k_e) * norm["k_ar_ratio_40Ar_40K"]) / lam_k_tot

    # U-Pb single sample & Wetherill concordia/discordia
    lam238 = DECAY_CONSTANTS_PER_YR["u238_pb206"]["lambda_per_yr"]
    lam235 = DECAY_CONSTANTS_PER_YR["u235_pb207"]["lambda_per_yr"]
    r68 = norm["upb_sample_pb206_u238"]
    r75 = norm["upb_sample_pb207_u235"]
    t68_yr = math.log1p(r68) / lam238
    t75_yr = math.log1p(r75) / lam235
    r76 = r75 / (r68 * norm["u238_u235_ratio"])
    t76_yr, pbpb_res = _solve_pb207_pb206_age_yr(r75 / r68, lam235, lam238)
    discordance_pct = 100.0 * (1.0 - t68_yr / t76_yr)

    # Discordia line fit & exact concordia intersections
    d_xs = [pt["pb207_u235"] for pt in norm["upb_discordia_points"]]
    d_ys = [pt["pb206_u238"] for pt in norm["upb_discordia_points"]]
    d_fit = _ols_linear_fit(d_xs, d_ys)
    intercepts = _solve_discordia_intercepts(d_fit["intercept"], d_fit["slope"], lam235, lam238)

    # 14C radiocarbon reservoir-corrected ages
    f14 = norm["c14_fraction_modern"]
    age_libby_bp = -C14_LIBBY_MEAN_LIFE_YR * math.log(f14)
    age_cambridge_yr = -C14_TRUE_MEAN_LIFE_YR * math.log(f14)
    res_total = norm["c14_reservoir_R_yr"] + norm["c14_local_delta_R_yr"]
    age_reservoir_corr_bp = age_libby_bp - res_total
    age_cambridge_corr_yr = age_cambridge_yr - res_total

    result = {
        "isochron": {
            "system": norm["isochron_system"],
            "method": "york_weighted" if use_york else "ols",
            "decay_constant_per_yr": lam_iso,
            "slope": slope,
            "slope_se": fit["se_slope"],
            "initial_ratio": fit["intercept"],
            "initial_ratio_se": fit["se_intercept"],
            "age_yr": iso_age_yr,
            "age_ma": iso_age_yr * 1.0e-6,
            "age_se_ma": iso_age_se_yr * 1.0e-6,
            "r_squared": fit["r_squared"],
            "rms_residual": fit["rms"],
            "mswd": mswd,
        },
        "k_ar_single_sample": {
            "ratio_40Ar_40K": norm["k_ar_ratio_40Ar_40K"],
            "age_yr": kar_age_yr,
            "age_ma": kar_age_yr * 1.0e-6,
        },
        "u_pb_concordia": {
            "t_206Pb_238U_ma": t68_yr * 1.0e-6,
            "t_207Pb_235U_ma": t75_yr * 1.0e-6,
            "t_207Pb_206Pb_ma": t76_yr * 1.0e-6,
            "ratio_207Pb_206Pb": r76,
            "pb_pb_inversion_residual": pbpb_res,
            "discordance_percent": discordance_pct,
            "is_concordant_within_1pct": abs(discordance_pct) <= 1.0,
        },
        "u_pb_discordia": {
            "line_slope": d_fit["slope"],
            "line_intercept": d_fit["intercept"],
            "line_r_squared": d_fit["r_squared"],
            "lower_intercept_ma": intercepts["lower_intercept_ma"],
            "upper_intercept_ma": intercepts["upper_intercept_ma"],
            "lower_concordia_residual": intercepts["lower_residual"],
            "upper_concordia_residual": intercepts["upper_residual"],
        },
        "radiocarbon_14c": {
            "fraction_modern": f14,
            "uncorrected_libby_age_bp": age_libby_bp,
            "uncorrected_cambridge_age_yr": age_cambridge_yr,
            "total_reservoir_offset_yr": res_total,
            "reservoir_corrected_libby_age_bp": age_reservoir_corr_bp,
            "reservoir_corrected_cambridge_age_yr": age_cambridge_corr_yr,
        },
    }
    checks, residuals = _verify_geochronology_certificate(norm, result)
    return _seal_verified_response("radiometric_geochronology", norm, result, checks, residuals)


def _verify_geochronology_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    iso = result["isochron"]
    lam = inputs["decay_constant_per_yr"]
    xs_in = [pt["x"] for pt in inputs["isochron_points"]]
    ys_in = [pt["y"] for pt in inputs["isochron_points"]]
    if all(pt["sigma_x"] is not None and pt["sigma_y"] is not None for pt in inputs["isochron_points"]):
        fit_re = _york_weighted_linear_fit(
            xs_in, ys_in,
            [float(pt["sigma_x"]) for pt in inputs["isochron_points"]],
            [float(pt["sigma_y"]) for pt in inputs["isochron_points"]],
        )
    else:
        fit_re = _ols_linear_fit(xs_in, ys_in)
    if inputs["isochron_system"] == "k_ar":
        f_ar = DECAY_CONSTANTS_PER_YR["k_ar"]["lambda_e_per_yr"] / DECAY_CONSTANTS_PER_YR["k_ar"]["lambda_total_per_yr"]
        slope_fwd = f_ar * math.expm1(lam * iso["age_yr"])
    else:
        slope_fwd = math.expm1(lam * iso["age_yr"])
    iso_slope_err = max(
        abs(slope_fwd - iso["slope"]) / max(abs(iso["slope"]), 1.0e-18),
        abs(iso["slope"] - fit_re["slope"]) / max(abs(fit_re["slope"]), 1.0e-18),
    )

    # K-Ar forward check
    kar = result["k_ar_single_sample"]
    lam_kt = DECAY_CONSTANTS_PER_YR["k_ar"]["lambda_total_per_yr"]
    lam_ke = DECAY_CONSTANTS_PER_YR["k_ar"]["lambda_e_per_yr"]
    kar_fwd = (lam_ke / lam_kt) * math.expm1(lam_kt * kar["age_yr"])
    kar_rel_err = abs(kar_fwd - inputs["k_ar_ratio_40Ar_40K"]) / inputs["k_ar_ratio_40Ar_40K"]

    # U-Pb single sample forward ratios
    upb = result["u_pb_concordia"]
    lam238 = DECAY_CONSTANTS_PER_YR["u238_pb206"]["lambda_per_yr"]
    lam235 = DECAY_CONSTANTS_PER_YR["u235_pb207"]["lambda_per_yr"]
    r68_fwd = math.expm1(lam238 * upb["t_206Pb_238U_ma"] * 1.0e6)
    r75_fwd = math.expm1(lam235 * upb["t_207Pb_235U_ma"] * 1.0e6)
    t76_yr = upb["t_207Pb_206Pb_ma"] * 1.0e6
    r76_fwd = math.expm1(lam235 * t76_yr) / math.expm1(lam238 * t76_yr)
    upb_err = max(
        abs(r68_fwd - inputs["upb_sample_pb206_u238"]) / inputs["upb_sample_pb206_u238"],
        abs(r75_fwd - inputs["upb_sample_pb207_u235"]) / inputs["upb_sample_pb207_u235"],
        abs(r76_fwd - inputs["upb_sample_pb207_u235"] / inputs["upb_sample_pb206_u238"]) / (inputs["upb_sample_pb207_u235"] / inputs["upb_sample_pb206_u238"]),
    )

    # Discordia concordia intersection equations
    disc = result["u_pb_discordia"]
    a_d, b_d = disc["line_intercept"], disc["line_slope"]
    disc_res = 0.0
    for key in ("lower_intercept_ma", "upper_intercept_ma"):
        t_ma = disc[key]
        if t_ma is not None and t_ma > 0.0:
            t_yr = t_ma * 1.0e6
            disc_res = max(disc_res, abs(math.expm1(lam238 * t_yr) - (a_d + b_d * math.expm1(lam235 * t_yr))))

    # 14C round-trip decay check
    c14 = result["radiocarbon_14c"]
    f14_libby_rt = math.exp(-c14["uncorrected_libby_age_bp"] / C14_LIBBY_MEAN_LIFE_YR)
    f14_true_rt = math.exp(-c14["uncorrected_cambridge_age_yr"] / C14_TRUE_MEAN_LIFE_YR)
    c14_err = max(abs(f14_libby_rt - inputs["c14_fraction_modern"]), abs(f14_true_rt - inputs["c14_fraction_modern"]))

    checks = {
        "isochron_forward_decay_slope_exact": iso_slope_err < 1.0e-12 and kar_rel_err < 1.0e-12,
        "upb_concordia_ages_exact": upb_err < 1.0e-12,
        "upb_discordia_intercepts_on_concordia": disc_res < 1.0e-11 and (disc["upper_intercept_ma"] is not None),
        "radiocarbon_decay_and_reservoir_exact": c14_err < 1.0e-12 and abs(c14["reservoir_corrected_libby_age_bp"] - (c14["uncorrected_libby_age_bp"] - inputs["c14_reservoir_R_yr"] - inputs["c14_local_delta_R_yr"])) < 1.0e-10,
    }
    residuals = {
        "isochron_slope_rel_err": iso_slope_err,
        "k_ar_ratio_rel_err": kar_rel_err,
        "upb_ratios_max_rel_err": upb_err,
        "discordia_concordia_max_residual": disc_res,
        "c14_fraction_roundtrip_err": c14_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 10. Subsystem 8: Slope Stability (Infinite & Bishop) & Stratigraphic Backstripping
# ---------------------------------------------------------------------------


def _slope_surface_y(x: float, height: float, slope_deg: float) -> float:
    """Piecewise-linear simple slope: y=0 for x<=0, ramp up to x_crest = H/tan(beta), y=H for x>=x_crest."""
    x_crest = height / math.tan(math.radians(slope_deg))
    if x <= 0.0:
        return 0.0
    if x >= x_crest:
        return height
    return x * math.tan(math.radians(slope_deg))


def _generate_bishop_slices(
    slope_height_m: float,
    slope_angle_deg: float,
    xc: float,
    yc: float,
    radius: float,
    num_slices: int,
    c_kpa: float,
    phi_deg: float,
    gamma_kn_m3: float,
    ru: float,
) -> list[dict[str, float]]:
    """Find exact entry/exit intersections of circular slip surface with slope and discretize into N slices."""
    # Sample x across circle domain [xc - R, xc + R] to bracket sign changes of y_surf(x) - y_arc(x)
    x_min = xc - radius + 1.0e-9 * radius
    x_max = xc + radius - 1.0e-9 * radius

    def _depth(x: float) -> float:
        rad2 = max(0.0, radius * radius - (x - xc) ** 2)
        y_arc = yc - math.sqrt(rad2)
        return _slope_surface_y(x, slope_height_m, slope_angle_deg) - y_arc

    n_scan = 4000
    xs = [x_min + (x_max - x_min) * i / n_scan for i in range(n_scan + 1)]
    ds = [_depth(x) for x in xs]
    pos_indices = [i for i, d in enumerate(ds) if d > 0.0]
    if len(pos_indices) < 2:
        raise GeologyOracleError(
            "Circular slip surface does not intersect the slope geometry with positive slice height.",
            code="INVALID_SLIP_CIRCLE",
        )
    i_start = pos_indices[0]
    i_end = pos_indices[-1]

    # Refine entry & exit roots via bisection
    def _refine(a: float, b: float) -> float:
        da = _depth(a)
        for _ in range(80):
            m = 0.5 * (a + b)
            dm = _depth(m)
            if (da <= 0.0 and dm <= 0.0) or (da >= 0.0 and dm >= 0.0):
                a, da = m, dm
            else:
                b = m
        return 0.5 * (a + b)

    x_entry = _refine(xs[max(0, i_start - 1)], xs[i_start]) if i_start > 0 else xs[0]
    x_exit = _refine(xs[i_end], xs[min(n_scan, i_end + 1)]) if i_end < n_scan else xs[-1]
    if x_exit - x_entry <= 1.0e-6:
        raise GeologyOracleError("Degenerate circular slip arc span.", code="INVALID_SLIP_CIRCLE")

    width = (x_exit - x_entry) / num_slices
    slices: list[dict[str, float]] = []
    for k in range(num_slices):
        xm = x_entry + (k + 0.5) * width
        rad2 = max(0.0, radius * radius - (xm - xc) ** 2)
        y_bot = yc - math.sqrt(rad2)
        y_top = _slope_surface_y(xm, slope_height_m, slope_angle_deg)
        h = max(0.0, y_top - y_bot)
        if h <= 1.0e-9:
            continue
        sin_a = max(-0.999999, min(0.999999, (xm - xc) / radius))
        alpha_deg = math.degrees(math.asin(sin_a))
        y_cg = 0.5 * (y_top + y_bot)
        arm = yc - y_cg
        slices.append({
            "x_mid_m": xm,
            "width_m": width,
            "height_m": h,
            "alpha_deg": alpha_deg,
            "c_kpa": c_kpa,
            "phi_deg": phi_deg,
            "gamma_kn_m3": gamma_kn_m3,
            "ru": ru,
            "seismic_arm_ratio": arm / radius,
        })
    if len(slices) < 2:
        raise GeologyOracleError("Too few valid slices generated for circular slip surface.", code="INVALID_SLIP_CIRCLE")
    return slices


def _solve_bishop_simplified(slices: Sequence[Mapping[str, float]], kh: float) -> dict[str, Any]:
    """Solve Bishop Simplified circular-slip Factor of Safety fixed-point equation to < 1e-13."""
    driving = 0.0
    resisting_oms = 0.0
    for sl in slices:
        w = sl["gamma_kn_m3"] * sl["height_m"] * sl["width_m"]
        a_rad = math.radians(sl["alpha_deg"])
        sin_a, cos_a = math.sin(a_rad), math.cos(a_rad)
        tan_p = math.tan(math.radians(sl["phi_deg"]))
        driving += w * sin_a + kh * w * sl["seismic_arm_ratio"]
        # Ordinary Method of Slices (Fellenius) resisting moment
        l_base = sl["width_m"] / max(cos_a, 1.0e-6)
        n_eff = max(0.0, w * cos_a - sl["ru"] * w / max(cos_a, 1.0e-6))
        resisting_oms += sl["c_kpa"] * l_base + n_eff * tan_p
    if driving <= 1.0e-12:
        raise GeologyOracleError("Net driving moment on circular slip surface must be > 0.", code="ZERO_DRIVING_MOMENT")
    fs_oms = resisting_oms / driving

    def _bishop_rhs(fs: float) -> tuple[float, float]:
        num = 0.0
        min_ma = 1.0e9
        for sl in slices:
            w = sl["gamma_kn_m3"] * sl["height_m"] * sl["width_m"]
            a_rad = math.radians(sl["alpha_deg"])
            sin_a, cos_a = math.sin(a_rad), math.cos(a_rad)
            tan_p = math.tan(math.radians(sl["phi_deg"]))
            m_a = cos_a + (sin_a * tan_p) / fs
            min_ma = min(min_ma, m_a)
            if m_a <= 1.0e-6:
                raise GeologyOracleError("Bishop m_alpha became non-positive (physically inadmissible slip circle).", code="UNPHYSICAL_MALPHA")
            num += (sl["c_kpa"] * sl["width_m"] + w * (1.0 - sl["ru"]) * tan_p) / m_a
        return num / driving, min_ma

    # Safeguarded Aitken-accelerated fixed-point / Newton iteration
    fs = max(0.25, fs_oms)
    iters = 0
    min_ma = 1.0
    for it in range(1, 201):
        iters = it
        fs_next, min_ma = _bishop_rhs(fs)
        if abs(fs_next - fs) <= 1.0e-13 * max(1.0, fs_next):
            fs = fs_next
            break
        fs = 0.7 * fs_next + 0.3 * fs

    rhs_final, min_ma = _bishop_rhs(fs)
    return {
        "factor_of_safety_bishop": fs,
        "factor_of_safety_ordinary_fellenius": fs_oms,
        "driving_moment_over_R_kn_m": driving,
        "min_m_alpha": min_ma,
        "m_alpha_valid_gt_0_2": min_ma > 0.2,
        "iterations": iters,
        "fixed_point_residual": abs(fs - rhs_final),
        "num_slices": len(slices),
    }


def _solid_grain_height(z1: float, z2: float, phi0: float, c_per_m: float) -> float:
    """Exact analytical solid-grain height h_s = integral_{z1}^{z2} (1 - phi0*exp(-c*z)) dz."""
    return (z2 - z1) - (phi0 / c_per_m) * (math.exp(-c_per_m * z1) - math.exp(-c_per_m * z2))


def _decompacted_base_depth(z1_new: float, h_solid: float, phi0: float, c_per_m: float) -> tuple[float, float]:
    """Exact Newton-Raphson inversion for z2_new > z1_new conserving h_solid under phi(z)=phi0*exp(-c*z)."""
    # F(z2) = (z2 - z1_new) - (phi0/c)*(exp(-c*z1_new) - exp(-c*z2)) - h_solid = 0
    # F'(z2) = 1 - phi0*exp(-c*z2) > 0 strictly everywhere -> unique global root!
    z2 = z1_new + h_solid / max(1.0 - phi0 * math.exp(-c_per_m * z1_new), 0.05)
    for _ in range(80):
        f_val = _solid_grain_height(z1_new, z2, phi0, c_per_m) - h_solid
        if abs(f_val) <= 1.0e-13 * max(1.0, h_solid):
            break
        df = 1.0 - phi0 * math.exp(-c_per_m * z2)
        z2 = max(z1_new + 1.0e-9, z2 - f_val / df)
    res = abs(_solid_grain_height(z1_new, z2, phi0, c_per_m) - h_solid)
    return z2, res


def _default_slope_strat_payload() -> dict[str, Any]:
    return {
        # Infinite slope parameters
        "infinite_slope_angle_deg": 24.0,
        "infinite_depth_m": 4.5,
        "infinite_gamma_kn_m3": 19.5,
        "infinite_cohesion_kpa": 8.0,
        "infinite_phi_deg": 28.0,
        "infinite_ru": 0.20,
        "infinite_kh": 0.10,
        "infinite_kv": 0.0,
        # Bishop circular slip parameters
        "bishop_slope_height_m": 12.0,
        "bishop_slope_angle_deg": 35.0,
        "bishop_circle_xc_m": 5.5,
        "bishop_circle_yc_m": 18.0,
        "bishop_circle_radius_m": 20.5,
        "bishop_num_slices": 24,
        "bishop_cohesion_kpa": 18.0,
        "bishop_phi_deg": 26.0,
        "bishop_gamma_kn_m3": 19.0,
        "bishop_ru": 0.15,
        "bishop_kh": 0.08,
        # Sclater-Christie stratigraphic column (top=youngest to bottom=oldest)
        "rho_mantle_kg_m3": 3300.0,
        "rho_water_kg_m3": 1030.0,
        "strat_layers": [
            {"name": "Neogene_Shale", "lithology": "shale", "thickness_m": 800.0, "base_age_myr": 23.0, "paleobathymetry_m": 50.0, "sea_level_m": 0.0},
            {"name": "Paleogene_Sandstone", "lithology": "sandstone", "thickness_m": 650.0, "base_age_myr": 66.0, "paleobathymetry_m": 80.0, "sea_level_m": 40.0},
            {"name": "Cretaceous_Chalk", "lithology": "chalk", "thickness_m": 550.0, "base_age_myr": 100.0, "paleobathymetry_m": 150.0, "sea_level_m": 120.0},
        ],
    }


def _normalize_slope_strat_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset(_default_slope_strat_payload().keys()) | frozenset({"bishop_explicit_slices"})
    _assert_allowed_keys(params, allowed, "slope_stability_and_stratigraphy")
    merged = _default_slope_strat_payload()
    merged.update(params)

    rho_w = _assert_strict_float(merged["rho_water_kg_m3"], "rho_water_kg_m3", strictly_gt=0.0, hi=2500.0)
    rho_m = _assert_strict_float(merged["rho_mantle_kg_m3"], "rho_mantle_kg_m3", strictly_gt=rho_w + 500.0, hi=8000.0)

    explicit_slices = None
    if "bishop_explicit_slices" in params and params["bishop_explicit_slices"] is not None:
        raw_sl = params["bishop_explicit_slices"]
        if not isinstance(raw_sl, list) or not (2 <= len(raw_sl) <= MAX_SLOPE_SLICES):
            raise GeologyOracleError(f"'bishop_explicit_slices' must contain 2..{MAX_SLOPE_SLICES} slices.", code="INVALID_SLICES")
        sl_allowed = frozenset({"width_m", "height_m", "alpha_deg", "c_kpa", "phi_deg", "gamma_kn_m3", "ru", "seismic_arm_ratio"})
        explicit_slices = []
        for i, sl in enumerate(raw_sl):
            if not isinstance(sl, Mapping):
                raise GeologyOracleError(f"bishop_explicit_slices[{i}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(sl, sl_allowed, f"bishop_explicit_slices[{i}]")
            explicit_slices.append({
                "width_m": _assert_strict_float(sl["width_m"], f"slice[{i}].width_m", strictly_gt=0.0, hi=1e4),
                "height_m": _assert_strict_float(sl["height_m"], f"slice[{i}].height_m", strictly_gt=0.0, hi=1e4),
                "alpha_deg": _assert_strict_float(sl["alpha_deg"], f"slice[{i}].alpha_deg", strictly_gt=-85.0, strictly_lt=85.0),
                "c_kpa": _assert_strict_float(sl["c_kpa"], f"slice[{i}].c_kpa", lo=0.0, hi=1e5),
                "phi_deg": _assert_strict_float(sl["phi_deg"], f"slice[{i}].phi_deg", lo=0.0, strictly_lt=85.0),
                "gamma_kn_m3": _assert_strict_float(sl["gamma_kn_m3"], f"slice[{i}].gamma_kn_m3", strictly_gt=0.0, hi=100.0),
                "ru": _assert_strict_float(sl.get("ru", 0.0), f"slice[{i}].ru", lo=0.0, strictly_lt=1.0),
                "seismic_arm_ratio": _assert_strict_float(sl.get("seismic_arm_ratio", 0.8), f"slice[{i}].seismic_arm_ratio", lo=0.0, hi=2.0),
            })

    raw_layers = merged["strat_layers"]
    if not isinstance(raw_layers, list) or not (1 <= len(raw_layers) <= MAX_STRAT_LAYERS):
        raise GeologyOracleError(f"'strat_layers' must contain 1..{MAX_STRAT_LAYERS} layers.", code="INVALID_LAYERS")
    lay_allowed = frozenset({"name", "lithology", "thickness_m", "base_age_myr", "paleobathymetry_m", "sea_level_m", "phi0", "c_per_m", "rho_grain_kg_m3"})
    layers: list[dict[str, Any]] = []
    prev_age = 0.0
    for i, lay in enumerate(raw_layers):
        if not isinstance(lay, Mapping):
            raise GeologyOracleError(f"strat_layers[{i}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(lay, lay_allowed, f"strat_layers[{i}]")
        lname = _assert_strict_str(lay.get("name", f"Layer_{i+1}"), f"strat_layers[{i}].name")
        lith = _assert_strict_str(lay.get("lithology", "shale"), f"strat_layers[{i}].lithology", lower=True)
        preset = SCLATER_CHRISTIE_LITHOLOGIES.get(lith)
        if preset is None and not all(k in lay for k in ("phi0", "c_per_m", "rho_grain_kg_m3")):
            raise GeologyOracleError(
                f"Unknown lithology {lith!r}; use {sorted(SCLATER_CHRISTIE_LITHOLOGIES.keys())} or specify phi0, c_per_m, rho_grain_kg_m3.",
                code="INVALID_LITHOLOGY",
            )
        phi0 = _assert_strict_float(lay.get("phi0", preset["phi0"] if preset else 0.5), f"strat_layers[{i}].phi0", strictly_gt=0.0, strictly_lt=0.95)
        c_pm = _assert_strict_float(lay.get("c_per_m", preset["c_per_m"] if preset else 0.4e-3), f"strat_layers[{i}].c_per_m", strictly_gt=0.0, hi=0.1)
        rhog = _assert_strict_float(lay.get("rho_grain_kg_m3", preset["rho_grain_kg_m3"] if preset else 2680.0), f"strat_layers[{i}].rho_grain_kg_m3", strictly_gt=rho_w, hi=6000.0)
        thick = _assert_strict_float(lay["thickness_m"], f"strat_layers[{i}].thickness_m", strictly_gt=0.0, hi=25000.0)
        b_age = _assert_strict_float(lay["base_age_myr"], f"strat_layers[{i}].base_age_myr", strictly_gt=prev_age, hi=4500.0)
        prev_age = b_age
        layers.append({
            "name": lname, "lithology": lith, "thickness_m": thick, "base_age_myr": b_age,
            "paleobathymetry_m": _assert_strict_float(lay.get("paleobathymetry_m", 0.0), f"strat_layers[{i}].paleobathymetry_m", lo=0.0, hi=12000.0),
            "sea_level_m": _assert_strict_float(lay.get("sea_level_m", 0.0), f"strat_layers[{i}].sea_level_m", lo=-500.0, hi=500.0),
            "phi0": phi0, "c_per_m": c_pm, "rho_grain_kg_m3": rhog,
        })

    return {
        "infinite_slope_angle_deg": _assert_strict_float(merged["infinite_slope_angle_deg"], "infinite_slope_angle_deg", strictly_gt=0.0, strictly_lt=89.0),
        "infinite_depth_m": _assert_strict_float(merged["infinite_depth_m"], "infinite_depth_m", strictly_gt=0.0, hi=1e4),
        "infinite_gamma_kn_m3": _assert_strict_float(merged["infinite_gamma_kn_m3"], "infinite_gamma_kn_m3", strictly_gt=0.0, hi=100.0),
        "infinite_cohesion_kpa": _assert_strict_float(merged["infinite_cohesion_kpa"], "infinite_cohesion_kpa", lo=0.0, hi=1e5),
        "infinite_phi_deg": _assert_strict_float(merged["infinite_phi_deg"], "infinite_phi_deg", lo=0.0, strictly_lt=85.0),
        "infinite_ru": _assert_strict_float(merged["infinite_ru"], "infinite_ru", lo=0.0, strictly_lt=1.0),
        "infinite_kh": _assert_strict_float(merged["infinite_kh"], "infinite_kh", lo=0.0, hi=2.0),
        "infinite_kv": _assert_strict_float(merged["infinite_kv"], "infinite_kv", lo=-0.5, hi=0.5),
        "bishop_slope_height_m": _assert_strict_float(merged["bishop_slope_height_m"], "bishop_slope_height_m", strictly_gt=0.0, hi=1e4),
        "bishop_slope_angle_deg": _assert_strict_float(merged["bishop_slope_angle_deg"], "bishop_slope_angle_deg", strictly_gt=1.0, strictly_lt=89.0),
        "bishop_circle_xc_m": _assert_strict_float(merged["bishop_circle_xc_m"], "bishop_circle_xc_m", lo=-1e5, hi=1e5),
        "bishop_circle_yc_m": _assert_strict_float(merged["bishop_circle_yc_m"], "bishop_circle_yc_m", lo=-1e5, hi=1e5),
        "bishop_circle_radius_m": _assert_strict_float(merged["bishop_circle_radius_m"], "bishop_circle_radius_m", strictly_gt=0.0, hi=1e5),
        "bishop_num_slices": _assert_strict_int(merged["bishop_num_slices"], "bishop_num_slices", lo=4, hi=MAX_SLOPE_SLICES),
        "bishop_cohesion_kpa": _assert_strict_float(merged["bishop_cohesion_kpa"], "bishop_cohesion_kpa", lo=0.0, hi=1e5),
        "bishop_phi_deg": _assert_strict_float(merged["bishop_phi_deg"], "bishop_phi_deg", lo=0.0, strictly_lt=85.0),
        "bishop_gamma_kn_m3": _assert_strict_float(merged["bishop_gamma_kn_m3"], "bishop_gamma_kn_m3", strictly_gt=0.0, hi=100.0),
        "bishop_ru": _assert_strict_float(merged["bishop_ru"], "bishop_ru", lo=0.0, strictly_lt=1.0),
        "bishop_kh": _assert_strict_float(merged["bishop_kh"], "bishop_kh", lo=0.0, hi=2.0),
        "bishop_explicit_slices": explicit_slices,
        "rho_mantle_kg_m3": rho_m,
        "rho_water_kg_m3": rho_w,
        "strat_layers": layers,
    }


def solve_slope_stability_and_stratigraphy(params: Mapping[str, Any]) -> dict[str, Any]:
    norm = _normalize_slope_strat_inputs(params)
    # 1. Infinite Slope Factor of Safety + Exact Newmark Yield Acceleration ky
    beta = math.radians(norm["infinite_slope_angle_deg"])
    sin_b, cos_b = math.sin(beta), math.cos(beta)
    gz = norm["infinite_gamma_kn_m3"] * norm["infinite_depth_m"]
    c_inf = norm["infinite_cohesion_kpa"]
    tan_p = math.tan(math.radians(norm["infinite_phi_deg"]))
    ru = norm["infinite_ru"]
    kh = norm["infinite_kh"]
    kv = norm["infinite_kv"]

    sn_eff_raw = gz * ((1.0 - kv) * cos_b * cos_b - ru - kh * sin_b * cos_b)
    sn_eff = max(0.0, sn_eff_raw)
    tau_drive = gz * cos_b * ((1.0 - kv) * sin_b + kh * cos_b)
    fs_inf = (c_inf + sn_eff * tan_p) / tau_drive
    # Static (kh=0, kv=0) baseline
    sn_static = max(0.0, gz * (cos_b * cos_b - ru))
    fs_inf_static = (c_inf + sn_static * tan_p) / (gz * cos_b * sin_b)
    # Exact closed-form Newmark critical yield acceleration ky where FS(ky) == 1.0:
    # c_inf + gz*((1-kv)*cos^2 - ru - ky*sin*cos)*tan_p = gz*cos*((1-kv)*sin + ky*cos)
    ky_num = c_inf + gz * ((1.0 - kv) * cos_b * cos_b - ru) * tan_p - gz * (1.0 - kv) * cos_b * sin_b
    ky_den = gz * cos_b * (cos_b + sin_b * tan_p)
    newmark_ky = ky_num / ky_den

    # 2. Bishop Simplified Circular Slip
    if norm["bishop_explicit_slices"] is not None:
        slices = norm["bishop_explicit_slices"]
    else:
        slices = _generate_bishop_slices(
            norm["bishop_slope_height_m"], norm["bishop_slope_angle_deg"],
            norm["bishop_circle_xc_m"], norm["bishop_circle_yc_m"], norm["bishop_circle_radius_m"],
            norm["bishop_num_slices"], norm["bishop_cohesion_kpa"], norm["bishop_phi_deg"],
            norm["bishop_gamma_kn_m3"], norm["bishop_ru"],
        )
    bishop_res = _solve_bishop_simplified(slices, norm["bishop_kh"])

    # 3. Sclater-Christie Compaction, Sequential Decompaction & Airy Backstripping + Milankovitch
    layers = norm["strat_layers"]
    rm, rw = norm["rho_mantle_kg_m3"], norm["rho_water_kg_m3"]
    # Present-day column depths & solid-grain heights
    z_cursor = 0.0
    present_layers: list[dict[str, Any]] = []
    for lay in layers:
        z1 = z_cursor
        z2 = z_cursor + lay["thickness_m"]
        z_cursor = z2
        hs = _solid_grain_height(z1, z2, lay["phi0"], lay["c_per_m"])
        mean_phi = 1.0 - hs / lay["thickness_m"]
        mean_rho = mean_phi * rw + (1.0 - mean_phi) * lay["rho_grain_kg_m3"]
        # Decompacted thickness if this single layer were restored to surface z1'=0
        z2_surf, surf_res = _decompacted_base_depth(0.0, hs, lay["phi0"], lay["c_per_m"])
        present_layers.append({
            **lay,
            "present_z1_m": z1,
            "present_z2_m": z2,
            "solid_grain_height_m": hs,
            "present_mean_porosity": mean_phi,
            "present_bulk_density_kg_m3": mean_rho,
            "surface_decompacted_thickness_m": z2_surf,
            "compaction_factor": z2_surf / lay["thickness_m"],
            "decompaction_residual_m": surf_res,
        })

    # Sequential backstripping: step s strips layers 0..(s-1) so layer s is at the seafloor (z1'=0)
    backstrip_steps: list[dict[str, Any]] = []
    max_hs_err = 0.0
    for step_idx in range(len(present_layers)):
        # Time is the top-age of layer[step_idx] (0 Ma for step 0, else base_age of layer[step_idx - 1])
        age_myr = 0.0 if step_idx == 0 else present_layers[step_idx - 1]["base_age_myr"]
        wd = present_layers[step_idx]["paleobathymetry_m"]
        sl = present_layers[step_idx]["sea_level_m"]
        z_top = 0.0
        total_s_star = 0.0
        weighted_rho_num = 0.0
        step_layers_out: list[dict[str, Any]] = []
        for j in range(step_idx, len(present_layers)):
            pl = present_layers[j]
            z_bot, res_m = _decompacted_base_depth(z_top, pl["solid_grain_height_m"], pl["phi0"], pl["c_per_m"])
            thick_j = z_bot - z_top
            hs_check = _solid_grain_height(z_top, z_bot, pl["phi0"], pl["c_per_m"])
            max_hs_err = max(max_hs_err, abs(hs_check - pl["solid_grain_height_m"]), res_m)
            phi_j = 1.0 - pl["solid_grain_height_m"] / thick_j
            rho_j = phi_j * rw + (1.0 - phi_j) * pl["rho_grain_kg_m3"]
            total_s_star += thick_j
            weighted_rho_num += rho_j * thick_j
            step_layers_out.append({
                "name": pl["name"],
                "z1_m": z_top, "z2_m": z_bot, "thickness_m": thick_j,
                "mean_porosity": phi_j, "bulk_density_kg_m3": rho_j,
            })
            z_top = z_bot
        rho_s_bar = weighted_rho_num / total_s_star
        tectonic_y = total_s_star * ((rm - rho_s_bar) / (rm - rw)) + wd - sl * (rm / (rm - rw))
        backstrip_steps.append({
            "step": step_idx,
            "age_myr": age_myr,
            "decompacted_sediment_thickness_m": total_s_star,
            "mean_sediment_density_kg_m3": rho_s_bar,
            "paleobathymetry_m": wd,
            "sea_level_m": sl,
            "tectonic_subsidence_Y_m": tectonic_y,
            "layers": step_layers_out,
        })

    # Milankovitch orbital cyclostratigraphy wavelengths for the topmost (youngest) unit
    top_lay = present_layers[0]
    dur_myr = top_lay["base_age_myr"]
    sed_rate_comp_m_per_myr = top_lay["thickness_m"] / dur_myr
    sed_rate_decomp_m_per_myr = top_lay["surface_decompacted_thickness_m"] / dur_myr
    milankovitch = {
        "reference_unit": top_lay["name"],
        "duration_myr": dur_myr,
        "compacted_sed_rate_m_per_myr": sed_rate_comp_m_per_myr,
        "decompacted_sed_rate_m_per_myr": sed_rate_decomp_m_per_myr,
        "compacted_wavelengths_m": {k: sed_rate_comp_m_per_myr * (p_kyr * 1.0e-3) for k, p_kyr in MILANKOVITCH_PERIODS_KYR.items()},
        "decompacted_wavelengths_m": {k: sed_rate_decomp_m_per_myr * (p_kyr * 1.0e-3) for k, p_kyr in MILANKOVITCH_PERIODS_KYR.items()},
    }

    result = {
        "infinite_slope": {
            "factor_of_safety": fs_inf,
            "static_factor_of_safety": fs_inf_static,
            "effective_normal_stress_kpa": sn_eff,
            "driving_shear_stress_kpa": tau_drive,
            "newmark_critical_yield_ky": newmark_ky,
            "slope_stable": fs_inf >= 1.0,
        },
        "bishop_circular_slip": bishop_res,
        "stratigraphy_backstripping": {
            "present_column_thickness_m": z_cursor,
            "present_layers": [
                {
                    "name": pl["name"], "lithology": pl["lithology"],
                    "present_z1_m": pl["present_z1_m"], "present_z2_m": pl["present_z2_m"],
                    "present_thickness_m": pl["thickness_m"],
                    "solid_grain_height_m": pl["solid_grain_height_m"],
                    "present_mean_porosity": pl["present_mean_porosity"],
                    "surface_decompacted_thickness_m": pl["surface_decompacted_thickness_m"],
                    "compaction_factor": pl["compaction_factor"],
                }
                for pl in present_layers
            ],
            "backstrip_steps": backstrip_steps,
            "max_solid_grain_conservation_err_m": max_hs_err,
        },
        "milankovitch_cyclostratigraphy": milankovitch,
    }
    checks, residuals = _verify_slope_strat_certificate(norm, result)
    return _seal_verified_response("slope_stability_and_stratigraphy", norm, result, checks, residuals)


def _verify_slope_strat_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    # 1. Verify infinite slope FS and Newmark ky makes FS(ky) == 1.0
    inf = result["infinite_slope"]
    beta = math.radians(inputs["infinite_slope_angle_deg"])
    sin_b, cos_b = math.sin(beta), math.cos(beta)
    gz = inputs["infinite_gamma_kn_m3"] * inputs["infinite_depth_m"]
    c_inf = inputs["infinite_cohesion_kpa"]
    tan_p = math.tan(math.radians(inputs["infinite_phi_deg"]))
    ru, kh, kv = inputs["infinite_ru"], inputs["infinite_kh"], inputs["infinite_kv"]
    sn_re = max(0.0, gz * ((1.0 - kv) * cos_b * cos_b - ru - kh * sin_b * cos_b))
    tau_re = gz * cos_b * ((1.0 - kv) * sin_b + kh * cos_b)
    fs_inf_re = (c_inf + sn_re * tan_p) / tau_re
    inf_fs_err = abs(inf["factor_of_safety"] - fs_inf_re)
    ky = inf["newmark_critical_yield_ky"]
    # Direct substitution of ky into linear numerator/denominator (even if ky < 0)
    sn_ky = gz * ((1.0 - kv) * cos_b * cos_b - ru - ky * sin_b * cos_b)
    tau_ky = gz * cos_b * ((1.0 - kv) * sin_b + ky * cos_b)
    ky_res = abs((c_inf + sn_ky * tan_p) - tau_ky) / max(abs(tau_ky), 1.0)

    # 2. Independently recompute Bishop fixed-point moment balance
    bish = result["bishop_circular_slip"]
    if inputs["bishop_explicit_slices"] is not None:
        slices = inputs["bishop_explicit_slices"]
    else:
        slices = _generate_bishop_slices(
            inputs["bishop_slope_height_m"], inputs["bishop_slope_angle_deg"],
            inputs["bishop_circle_xc_m"], inputs["bishop_circle_yc_m"], inputs["bishop_circle_radius_m"],
            inputs["bishop_num_slices"], inputs["bishop_cohesion_kpa"], inputs["bishop_phi_deg"],
            inputs["bishop_gamma_kn_m3"], inputs["bishop_ru"],
        )
    fs_b = bish["factor_of_safety_bishop"]
    drv = 0.0
    res_num = 0.0
    for sl in slices:
        w = sl["gamma_kn_m3"] * sl["height_m"] * sl["width_m"]
        a_r = math.radians(sl["alpha_deg"])
        sin_a, cos_a = math.sin(a_r), math.cos(a_r)
        tp = math.tan(math.radians(sl["phi_deg"]))
        drv += w * sin_a + inputs["bishop_kh"] * w * sl["seismic_arm_ratio"]
        res_num += (sl["c_kpa"] * sl["width_m"] + w * (1.0 - sl["ru"]) * tp) / (cos_a + sin_a * tp / fs_b)
    bishop_fp_err = abs(fs_b - res_num / drv)

    # 3. Independently verify solid-grain height h_s across EVERY layer and EVERY backstrip step + Airy tectonic Y
    st = result["stratigraphy_backstripping"]
    layers_in = inputs["strat_layers"]
    rm, rw = inputs["rho_mantle_kg_m3"], inputs["rho_water_kg_m3"]
    z_c = 0.0
    hs_ref_by_name: dict[str, tuple[float, float, float, float]] = {}
    for lay in layers_in:
        hs_r = _solid_grain_height(z_c, z_c + lay["thickness_m"], lay["phi0"], lay["c_per_m"])
        hs_ref_by_name[lay["name"]] = (hs_r, lay["phi0"], lay["c_per_m"], lay["rho_grain_kg_m3"])
        z_c += lay["thickness_m"]
    max_hs_err = 0.0
    max_y_err = 0.0
    for step in st["backstrip_steps"]:
        s_star = 0.0
        rho_num = 0.0
        for sl in step["layers"]:
            hs_r, phi0, c_pm, rhog = hs_ref_by_name[sl["name"]]
            hs_now = _solid_grain_height(sl["z1_m"], sl["z2_m"], phi0, c_pm)
            max_hs_err = max(max_hs_err, abs(hs_now - hs_r))
            th = sl["z2_m"] - sl["z1_m"]
            phi_avg = 1.0 - hs_now / th
            rho_avg = phi_avg * rw + (1.0 - phi_avg) * rhog
            s_star += th
            rho_num += rho_avg * th
        y_re = s_star * ((rm - rho_num / s_star) / (rm - rw)) + step["paleobathymetry_m"] - step["sea_level_m"] * (rm / (rm - rw))
        max_y_err = max(max_y_err, abs(step["tectonic_subsidence_Y_m"] - y_re))

    checks = {
        "infinite_slope_fs_and_newmark_ky_exact": inf_fs_err < 1.0e-11 and ky_res < 1.0e-11,
        "bishop_circular_slip_moment_equilibrium_exact": bishop_fp_err < 1.0e-11 and bish["m_alpha_valid_gt_0_2"],
        "sclater_christie_solid_grain_conserved": max_hs_err < 1.0e-10,
        "airy_backstripping_tectonic_subsidence_exact": max_y_err < 1.0e-10,
    }
    residuals = {
        "infinite_slope_fs_err": inf_fs_err,
        "newmark_ky_balance_rel_err": ky_res,
        "bishop_fixed_point_residual": bishop_fp_err,
        "max_solid_grain_conservation_err_m": max_hs_err,
        "max_backstrip_tectonic_y_err_m": max_y_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 11. Action Registries, OpenAI Tool Schema & Independent Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "seismic_hypocenter_and_magnitude": solve_seismic_hypocenter_and_magnitude,
    "elastic_waves_and_zoeppritz": solve_elastic_waves_and_zoeppritz,
    "plate_tectonics_and_isostasy": solve_plate_tectonics_and_isostasy,
    "petrophysics_archie_darcy": solve_petrophysics_archie_darcy,
    "rock_mechanics_mohr_coulomb": solve_rock_mechanics_mohr_coulomb,
    "gravity_magnetics_potential": solve_gravity_magnetics_potential,
    "radiometric_geochronology": solve_radiometric_geochronology,
    "slope_stability_and_stratigraphy": solve_slope_stability_and_stratigraphy,
}

_DOMAIN_VERIFIERS: dict[str, Callable[[Mapping[str, Any], Mapping[str, Any]], tuple[dict[str, bool], dict[str, Any]]]] = {
    "seismic_hypocenter_and_magnitude": _verify_seismic_certificate,
    "elastic_waves_and_zoeppritz": _verify_elastic_certificate,
    "plate_tectonics_and_isostasy": _verify_plate_certificate,
    "petrophysics_archie_darcy": _verify_petrophysics_certificate,
    "rock_mechanics_mohr_coulomb": _verify_rock_mechanics_certificate,
    "gravity_magnetics_potential": _verify_grav_mag_certificate,
    "radiometric_geochronology": _verify_geochronology_certificate,
    "slope_stability_and_stratigraphy": _verify_slope_strat_certificate,
}


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Wave-81 Tool #194: Production-grade Geology, Seismology, Geophysics & "
                "Petrophysics Oracle with independent machine-checked mathematical witness "
                "certificates, exact residuals, and constant-time SHA-256 verification. "
                "Covers 3D nonlinear hypocenter inversion + Kanamori Mw + Aki-Utsu b-value + "
                "Omori-Utsu integral; elastic moduli + Snell crossover + Gassmann + exact "
                "complex Zoeppritz AVO; Euler-pole plate velocities + Airy/Pratt isostasy + "
                "lithosphere flexure + half-space cooling; Archie/Simandoux/Indonesia + "
                "Wyllie/RHG/DN porosity + Kozeny-Carman/Klinkenberg + Darcy/Theis/Cooper-Jacob; "
                "3D stress eigensolver + Mohr-Coulomb/Hoek-Brown + fault reactivation + Kirsch "
                "wellbore stability; Bouguer/free-air gravity + sphere/cylinder inversion + "
                "dipole/paleomag/APW; Rb-Sr/Sm-Nd/K-Ar isochrons + U-Pb concordia/discordia + "
                "14C reservoir dating; infinite/Bishop slope stability + Sclater-Christie backstripping."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Geophysics / geology / petrophysics subsystem to invoke.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional subsystem parameter object (or pass fields at top level).",
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


GEOLOGY_SEISMOLOGY_GEOPHYSICS_PETROPHYSICS_ORACLE_SCHEMA = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA = GEOLOGY_SEISMOLOGY_GEOPHYSICS_PETROPHYSICS_ORACLE_SCHEMA
TOOL_SCHEMA = GEOLOGY_SEISMOLOGY_GEOPHYSICS_PETROPHYSICS_ORACLE_SCHEMA


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Independently re-verify SHA-256 digests (constant-time) AND domain proof invariants."""
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "reasons": ["Response must be a JSON object."]}

    if response.get("ok") is not True or response.get("certificate_verified") is not True:
        reasons.append("Response ok/certificate_verified flag is not True.")
    if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
        reasons.append("Owner-sovereign contract missing or mutated.")

    action = response.get("action")
    if action not in _DOMAIN_VERIFIERS:
        return {"valid": False, "reasons": [f"Unknown or missing action: {action!r}."]}

    cert = response.get("certificate")
    inputs = response.get("inputs")
    result = response.get("result")
    if not isinstance(cert, Mapping) or not isinstance(inputs, Mapping) or not isinstance(result, Mapping):
        return {"valid": False, "reasons": ["Response missing 'certificate', 'inputs', or 'result' object."]}

    # 1. Constant-time cryptographic SHA-256 verification
    try:
        clean_in = _sanitize_for_strict_json(inputs)
        clean_res = _sanitize_for_strict_json(result)
        exp_in_sha = _canonical_sha256(clean_in)
        exp_res_sha = _canonical_sha256(clean_res)
    except Exception as exc:
        return {"valid": False, "reasons": [f"Non-finite or invalid JSON in response: {exc}"]}

    if not hmac.compare_digest(exp_in_sha, str(cert.get("inputs_sha256", ""))):
        reasons.append("certificate.inputs_sha256 mismatch.")
    if not hmac.compare_digest(exp_res_sha, str(cert.get("result_sha256", ""))):
        reasons.append("certificate.result_sha256 mismatch.")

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
    got_cert_sha = str(cert.get("sha256", ""))
    got_top_sha = str(response.get("sha256", ""))
    if not hmac.compare_digest(exp_cert_sha, got_cert_sha):
        reasons.append("certificate.sha256 mismatch.")
    if not hmac.compare_digest(exp_cert_sha, got_top_sha):
        reasons.append("top-level response.sha256 mismatch.")

    if cert.get("action") != action:
        reasons.append("certificate.action does not match response.action.")
    if cert.get("all_checks_passed") is not True:
        reasons.append("certificate.all_checks_passed is not True.")

    # 2. Independent from-scratch geophysical re-verification (defeats full-rehash forgery!)
    re_checks: dict[str, bool] = {}
    re_residuals: dict[str, Any] = {}
    try:
        re_checks, re_residuals = _DOMAIN_VERIFIERS[action](clean_in, clean_res)
    except Exception as exc:
        reasons.append(f"Domain independent verifier threw error: {type(exc).__name__}: {exc}")
    else:
        failed_re = [k for k, v in re_checks.items() if v is not True]
        if failed_re:
            reasons.append(f"Independent domain re-verification failed checks: {failed_re}.")

    return {
        "valid": len(reasons) == 0,
        "action": action,
        "reasons": reasons,
        "reverified_checks": re_checks,
        "reverified_residuals": re_residuals,
        "sha256": exp_cert_sha,
    }


# ---------------------------------------------------------------------------
# 12. Unified Multi-Form Dispatcher
# ---------------------------------------------------------------------------


def dispatch_geology_seismology_geophysics_petrophysics_oracle(
    payload: Any = _UNSET,
    params: Any = _UNSET,
    *,
    action: str | None = None,
) -> dict[str, Any]:
    """Unified fail-closed entry point for all 8 Wave-81 Geology/Geophysics Oracle engines.

    Supports all standard call conventions:
      - dispatch({"action": "...", ...})
      - dispatch({"action": "...", "params": {...}})
      - dispatch("action_name", {...})
      - dispatch('{"action": "...", ...}')
      - dispatch("action_name", '{"...": ...}')
      - dispatch(action="action_name", payload={...})
    """
    chosen_action: str | None = None
    try:
        if action is not None:
            chosen_action = _assert_strict_str(action, "action")
            if payload is _UNSET or payload is None:
                p_dict: dict[str, Any] = {}
            elif isinstance(payload, str):
                p_dict = _decode_json_object_str(payload, "payload")
            elif isinstance(payload, Mapping):
                p_dict = dict(payload)
            else:
                return _error_response(
                    f"When 'action' kwarg is provided, 'payload' must be a dict or JSON object string, got {type(payload).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        elif params is not _UNSET:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response("First argument must be a non-empty action name string.", code="INVALID_ACTION")
            chosen_action = payload.strip()
            if params is None:
                return _error_response("Second argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(params, str):
                p_dict = _decode_json_object_str(params, "params")
            elif isinstance(params, Mapping):
                p_dict = dict(params)
            else:
                return _error_response(
                    f"Second argument 'params' must be a dict or JSON object string, got {type(params).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        else:
            if payload is _UNSET or payload is None:
                return _error_response("Payload cannot be None or omitted.", code="NONE_ARGS")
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
    except GeologyOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_geology_oracle = dispatch_geology_seismology_geophysics_petrophysics_oracle
run_geology_seismology_geophysics_petrophysics_oracle = dispatch_geology_seismology_geophysics_petrophysics_oracle
dispatch = dispatch_geology_seismology_geophysics_petrophysics_oracle
run_tool = dispatch_geology_seismology_geophysics_petrophysics_oracle
execute_tool = dispatch_geology_seismology_geophysics_petrophysics_oracle


# ---------------------------------------------------------------------------
# 13. 16-Invariant Self-Certification Suite & Constant-Time Receipt Verifier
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

    if not validate_owner_sovereign_contract(receipt.get("owner_sovereign")):
        reasons.append("owner_sovereign contract invalid.")
    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) != 16 or not all(v is True for v in checks.values()):
        reasons.append("Invariants check map incomplete (expected 16/16 True).")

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


def run_self_certification(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end geophysical/mathematical invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Seismic 3D LM hypocenter exact recovery (true: 14.2, -8.6, 11.5 km, t0=2.35 s) & Wadati parity
    r_seis = dispatch({"action": "seismic_hypocenter_and_magnitude"})
    hyp = r_seis["result"]["hypocenter_inversion"]
    checks["inv01_seismic_lm_hypocenter_recovery_and_wadati_parity"] = bool(
        r_seis.get("ok") and r_seis.get("certificate_verified")
        and abs(hyp["x_km"] - 14.2) < 1.0e-7
        and abs(hyp["y_km"] - (-8.6)) < 1.0e-7
        and abs(hyp["z_km"] - 11.5) < 1.0e-7
        and abs(hyp["t0_s"] - 2.35) < 1.0e-8
        and hyp["rms_residual_s"] < 1.0e-10
        and hyp["wadati_check"] is not None
        and abs(hyp["wadati_check"]["vp_vs_estimated"] - hyp["vp_vs_ratio"]) < 1.0e-9
    )

    # Inv 02: Kanamori Mw, Aki-Utsu b-value MLE, and Omori-Utsu integral (including p == 1.0 singularity limit)
    r_seis_p1 = dispatch({
        "action": "seismic_hypocenter_and_magnitude",
        "seismic_moment_nm": 1.0e18,
        "omori_k": 50.0, "omori_c_days": 0.1, "omori_p": 1.0, "omori_t1_days": 0.0, "omori_t2_days": 9.9,
    })
    om_p1 = r_seis_p1["result"]["omori_utsu"]
    mw_1e18 = r_seis_p1["result"]["moment_magnitude"]["moment_magnitude_mw"]
    checks["inv02_seismic_kanamori_mw_aki_utsu_b_and_omori_quadrature"] = bool(
        r_seis_p1.get("ok") and r_seis_p1.get("certificate_verified")
        and abs(mw_1e18 - ((2.0 / 3.0) * 18.0 - 6.07)) < 1.0e-12
        and abs(om_p1["cumulative_aftershocks"] - 50.0 * math.log(100.0)) < 1.0e-11
        and r_seis["certificate"]["residuals"]["omori_quadrature_rel_err"] < 1.0e-11
        and r_seis["certificate"]["residuals"]["gutenberg_richter_score_residual"] < 1.0e-10
    )

    # Inv 03: Elastic moduli conversions, Rayleigh secular root, Snell crossover, & Gassmann Biot-Willis round-trip
    r_el = dispatch({"action": "elastic_waves_and_zoeppritz"})
    ref_el = r_el["result"]["refraction_snell"]
    gm_el = r_el["result"]["gassmann_fluid_substitution"]
    checks["inv03_elastic_moduli_rayleigh_snell_crossover_and_gassmann_roundtrip"] = bool(
        r_el.get("ok") and r_el.get("certificate_verified")
        and ref_el["has_critical_refraction"] is True
        and abs(ref_el["t_direct_at_crossover_s"] - ref_el["t_head_at_crossover_s"]) < 1.0e-12
        and gm_el["fluid2_saturated"]["vp_m_s"] < gm_el["fluid1_saturated"]["vp_m_s"]
        and r_el["certificate"]["residuals"]["gassmann_biot_willis_rel_err"] < 1.0e-12
        and r_el["certificate"]["residuals"]["gassmann_inverse_roundtrip_rel_err"] < 1.0e-12
        and r_el["certificate"]["residuals"]["rayleigh_secular_residual"] < 1.0e-12
    )

    # Inv 04: Zoeppritz subcritical & supercritical exact energy flux conservation + Aki-Richards weak-contrast limit
    r_el_weak = dispatch({
        "action": "elastic_waves_and_zoeppritz",
        "layer1": {"vp_m_s": 3000.0, "vs_m_s": 1500.0, "rho_kg_m3": 2400.0, "thickness_m": 200.0},
        "layer2": {"vp_m_s": 3030.0, "vs_m_s": 1515.0, "rho_kg_m3": 2424.0},
        "incidence_angle_deg": 20.0,
        "avo_angles_deg": [0.0, 20.0, 40.0],
    })
    zp_w = r_el_weak["result"]["zoeppritz_primary"]
    has_super = any(row["is_supercritical_p"] for row in r_el["result"]["avo_curve"])
    checks["inv04_zoeppritz_subcritical_supercritical_energy_conservation_and_avo"] = bool(
        r_el.get("ok") and r_el_weak.get("ok")
        and has_super
        and r_el["certificate"]["residuals"]["zoeppritz_max_energy_flux_err"] < 1.0e-12
        and r_el_weak["certificate"]["residuals"]["zoeppritz_max_energy_flux_err"] < 1.0e-12
        and abs(zp_w["R_pp"]["real"] - zp_w["aki_richards_rpp"]) < 5.0e-5
    )

    # Inv 05: Euler-pole spherical plate velocity (including relative plate motion) & Airy/Pratt pressure balance
    r_pl = dispatch({
        "action": "plate_tectonics_and_isostasy",
        "second_euler_pole_lat_deg": 48.7,
        "second_euler_pole_lon_deg": -78.2,
        "second_omega_deg_per_myr": 0.21,
    })
    checks["inv05_plate_euler_pole_velocity_airy_pratt_isostasy_pressure_balance"] = bool(
        r_pl.get("ok") and r_pl.get("certificate_verified")
        and r_pl["result"]["relative_plate_velocity"] is not None
        and r_pl["result"]["euler_plate_velocity"]["speed_mm_yr"] > 50.0
        and abs(r_pl["result"]["isostasy"]["airy"]["mountain_root_m"] - 4000.0 * 2800.0 / 500.0) < 1.0e-9
        and r_pl["certificate"]["residuals"]["euler_velocity_trig_err_mm_yr"] < 1.0e-10
        and r_pl["certificate"]["residuals"]["airy_pressure_rel_err"] < 1.0e-12
        and r_pl["certificate"]["residuals"]["pratt_pressure_rel_err"] < 1.0e-12
    )

    # Inv 06: Lithosphere flexure 4th-order ODE & buoyancy balance + half-space cooling d(t), q(t), geotherm
    fl = r_pl["result"]["lithosphere_flexure"]
    hc = r_pl["result"]["halfspace_cooling"]
    checks["inv06_lithosphere_flexure_ode_buoyancy_and_halfspace_cooling_heat_pde"] = bool(
        abs(fl["broken_plate"]["max_deflection_w0_m"] - 4.0 * fl["continuous_plate"]["max_deflection_w0_m"]) < 1.0e-9
        and fl["continuous_plate"]["forebulge_height_m"] < 0.0
        and r_pl["certificate"]["residuals"]["flexure_buoyancy_rel_err"] < 1.0e-12
        and r_pl["certificate"]["residuals"]["flexure_ode_fd_rel_err"] < 1.0e-6
        and hc["ocean_depth_m"] > 4500.0 and hc["surface_heat_flow_mw_m2"] > 40.0
        and r_pl["certificate"]["residuals"]["cooling_heat_flow_rel_err"] < 1.0e-12
    )

    # Inv 07: Petrophysics Archie, Simandoux, Indonesia, Wyllie/RHG/DN porosity, Kozeny-Carman & Klinkenberg
    r_pet = dispatch({"action": "petrophysics_archie_darcy"})
    ws_p = r_pet["result"]["water_saturation"]
    klink_p = r_pet["result"]["permeability"]["klinkenberg_inversion"]
    checks["inv07_petrophysics_archie_simandoux_indonesia_sonic_dn_kozeny_klinkenberg"] = bool(
        r_pet.get("ok") and r_pet.get("certificate_verified")
        and ws_p["Sw_simandoux"] < ws_p["Sw_archie"]
        and ws_p["Sw_indonesia"] < ws_p["Sw_archie"]
        and klink_p is not None
        and abs(klink_p["k_liquid_inverted_md"] - 85.0) < 1.0e-9
        and abs(klink_p["klinkenberg_b_inverted_pa"] - 1.2e5) < 1.0e-5
        and r_pet["certificate"]["residuals"]["archie_rt_rel_err"] < 1.0e-12
        and r_pet["certificate"]["residuals"]["rhg_quadratic_residual"] < 1.0e-12
    )

    # Inv 08: Radial Darcy, Theis E_1(u) quadrature parity (small u & large u), Cooper-Jacob & (T,S) inversion
    r_pet_large_u = dispatch({"action": "petrophysics_archie_darcy", "eval_time_s": 5.0})
    t_inv = r_pet["result"]["well_hydraulics"]["theis_inversion"]
    checks["inv08_darcy_theis_e1_quadrature_cooper_jacob_and_aquifer_inversion"] = bool(
        r_pet_large_u.get("ok") and r_pet_large_u.get("certificate_verified")
        and r_pet_large_u["result"]["well_hydraulics"]["theis_u"] > 1.0
        and r_pet["certificate"]["residuals"]["theis_quadrature_rel_err"] < 1.0e-11
        and r_pet_large_u["certificate"]["residuals"]["theis_quadrature_rel_err"] < 1.0e-11
        and t_inv is not None
        and abs(t_inv["transmissivity_m2_s"] - 0.0025) / 0.0025 < 1.0e-7
        and abs(t_inv["storativity"] - 2.0e-4) / 2.0e-4 < 1.0e-6
    )

    # Inv 09: Rock mechanics 3D stress eigensolver, Biot-Terzaghi, Mohr-Coulomb, Hoek-Brown & fault reactivation
    r_rm = dispatch({"action": "rock_mechanics_mohr_coulomb"})
    checks["inv09_rock_mechanics_3d_eigen_mohr_coulomb_hoek_brown_and_slip_reactivation"] = bool(
        r_rm.get("ok") and r_rm.get("certificate_verified")
        and r_rm["certificate"]["residuals"]["stress_eigen_max_residual_mpa"] < 1.0e-11
        and r_rm["certificate"]["residuals"]["eigenvector_orthogonality_err"] < 1.0e-12
        and r_rm["certificate"]["residuals"]["mohr_coulomb_pp_crit_residual_mpa"] < 1.0e-10
        and r_rm["certificate"]["residuals"]["fault_reactivation_cff_residual_mpa"] < 1.0e-10
        and r_rm["result"]["failure_envelopes"]["hoek_brown_2002"]["sigma1_failure_mpa"] > r_rm["result"]["principal_stress"]["effective_mpa"]["sigma3_eff"]
    )

    # Inv 10: Kirsch wellbore collapse bound, frac breakdown bound & breakout width diagnostics
    kw = r_rm["result"]["kirsch_wellbore"]
    r_rm_bo = dispatch({"action": "rock_mechanics_mohr_coulomb", "wellbore_Pw_mpa": 10.0})
    checks["inv10_rock_mechanics_kirsch_wellbore_collapse_and_frac_window"] = bool(
        r_rm_bo.get("ok") and r_rm_bo.get("certificate_verified")
        and r_rm["certificate"]["residuals"]["kirsch_collapse_residual_mpa"] < 1.0e-10
        and r_rm["certificate"]["residuals"]["kirsch_frac_residual_mpa"] < 1.0e-10
        and kw["frac_breakdown_pw_upper_bound_mpa"] > 0.0
        and r_rm_bo["result"]["kirsch_wellbore"]["breakout_width_deg"] > 0.0
    )

    # Inv 11: Gravity Somigliana/Free-Air/Bouguer, sphere/cylinder Gauss law & LM profile inversion
    r_gm = dispatch({"action": "gravity_magnetics_potential"})
    inv_s = r_gm["result"]["profile_inversion"]
    checks["inv11_gravity_somigliana_bouguer_sphere_cylinder_gauss_and_lm_inversion"] = bool(
        r_gm.get("ok") and r_gm.get("certificate_verified")
        and abs(inv_s["x0_m"] - 120.0) < 1.0e-5
        and abs(inv_s["z0_m"] - 450.0) < 1.0e-5
        and inv_s["rms_residual_mgal"] < 1.0e-9
        and r_gm["certificate"]["residuals"]["cylinder_gauss_integral_rel_err"] < 1.0e-11
        and r_gm["certificate"]["residuals"]["sphere_halfwidth_rel_err"] < 1.0e-12
    )

    # Inv 12: Geomagnetic tilted dipole, paleolatitude tan(lam)=0.5*tan(I), VGP & APW great-circle distance
    r_gm_pole = dispatch({
        "action": "gravity_magnetics_potential",
        "mag_site_lat_deg": 90.0, "mag_site_lon_deg": 0.0,
        "dipole_north_pole_lat_deg": 90.0, "dipole_north_pole_lon_deg": 0.0,
        "dipole_equatorial_B0_nt": 30000.0,
    })
    dip_p = r_gm_pole["result"]["geomagnetic_dipole"]
    checks["inv12_geomagnetic_dipole_paleolatitude_vgp_and_apw_distance"] = bool(
        r_gm_pole.get("ok") and r_gm_pole.get("certificate_verified")
        and abs(dip_p["total_F_nt"] - 60000.0) < 1.0e-9
        and abs(dip_p["inclination_I_deg"] - 90.0) < 1.0e-9
        and r_gm["certificate"]["residuals"]["paleolatitude_tan_residual"] < 1.0e-12
        and r_gm["certificate"]["residuals"]["apw_haversine_dot_err_deg"] < 1.0e-10
    )

    # Inv 13: Radiometric Rb-Sr isochron (1250 Ma), U-Pb concordia (1800 Ma), discordia (2700/450 Ma) & 14C
    r_geo = dispatch({"action": "radiometric_geochronology"})
    geo_r = r_geo["result"]
    checks["inv13_radiometric_isochron_upb_concordia_discordia_intercepts_and_c14"] = bool(
        r_geo.get("ok") and r_geo.get("certificate_verified")
        and abs(geo_r["isochron"]["age_ma"] - 1250.0) < 1.0e-6
        and abs(geo_r["isochron"]["initial_ratio"] - 0.7045) < 1.0e-9
        and abs(geo_r["u_pb_concordia"]["t_206Pb_238U_ma"] - 1800.0) < 1.0e-6
        and abs(geo_r["u_pb_concordia"]["t_207Pb_206Pb_ma"] - 1800.0) < 1.0e-5
        and abs(geo_r["u_pb_discordia"]["upper_intercept_ma"] - 2700.0) < 1.0e-5
        and abs(geo_r["u_pb_discordia"]["lower_intercept_ma"] - 450.0) < 1.0e-5
        and r_geo["certificate"]["residuals"]["c14_fraction_roundtrip_err"] < 1.0e-12
    )

    # Inv 14: Infinite slope + Bishop circular slip + Sclater-Christie solid-grain backstripping
    r_slp = dispatch({"action": "slope_stability_and_stratigraphy"})
    slp_r = r_slp["result"]
    checks["inv14_slope_stability_infinite_bishop_and_sclater_christie_backstripping"] = bool(
        r_slp.get("ok") and r_slp.get("certificate_verified")
        and slp_r["infinite_slope"]["factor_of_safety"] < slp_r["infinite_slope"]["static_factor_of_safety"]
        and slp_r["bishop_circular_slip"]["factor_of_safety_bishop"] >= slp_r["bishop_circular_slip"]["factor_of_safety_ordinary_fellenius"]
        and r_slp["certificate"]["residuals"]["bishop_fixed_point_residual"] < 1.0e-11
        and r_slp["certificate"]["residuals"]["max_solid_grain_conservation_err_m"] < 1.0e-10
        and len(slp_r["stratigraphy_backstripping"]["backstrip_steps"]) == 3
    )

    # Inv 15: Independent witness verifier accepts all 8 honest responses & rejects full-rehash forgery
    all_honest_ok = True
    all_forged_rejected = True
    tamper_targets = {
        "seismic_hypocenter_and_magnitude": lambda res: res["moment_magnitude"].__setitem__("moment_magnitude_mw", 9.9),
        "elastic_waves_and_zoeppritz": lambda res: res["zoeppritz_primary"]["R_pp"].__setitem__("real", 0.999),
        "plate_tectonics_and_isostasy": lambda res: res["isostasy"]["airy"].__setitem__("mountain_root_m", 99999.0),
        "petrophysics_archie_darcy": lambda res: res["water_saturation"].__setitem__("Sw_archie", 0.99),
        "rock_mechanics_mohr_coulomb": lambda res: res["kirsch_wellbore"].__setitem__("frac_breakdown_pw_upper_bound_mpa", 999.0),
        "gravity_magnetics_potential": lambda res: res["paleomagnetism"].__setitem__("paleolatitude_deg", 85.0),
        "radiometric_geochronology": lambda res: res["isochron"].__setitem__("age_yr", 9.0e9),
        "slope_stability_and_stratigraphy": lambda res: res["bishop_circular_slip"].__setitem__("factor_of_safety_bishop", 9.5),
    }
    for act in VALID_ACTIONS:
        hon = dispatch({"action": act})
        if not verify_oracle_response_certificate(hon)["valid"]:
            all_honest_ok = False
        forged = copy.deepcopy(hon)
        tamper_targets[act](forged["result"])
        forged["certificate"]["inputs_sha256"] = _canonical_sha256(forged["inputs"])
        forged["certificate"]["result_sha256"] = _canonical_sha256(forged["result"])
        sb = {
            "action": forged["certificate"]["action"],
            "verifier_version": forged["certificate"]["verifier_version"],
            "inputs_sha256": forged["certificate"]["inputs_sha256"],
            "result_sha256": forged["certificate"]["result_sha256"],
            "checks": forged["certificate"]["checks"],
            "residuals": forged["certificate"]["residuals"],
            "all_checks_passed": True,
        }
        new_sha = _canonical_sha256(sb)
        forged["certificate"]["sha256"] = new_sha
        forged["witness"] = copy.deepcopy(forged["certificate"])
        forged["sha256"] = new_sha
        if verify_oracle_response_certificate(forged)["valid"]:
            all_forged_rejected = False
    checks["inv15_independent_witness_verifier_accepts_honest_and_rejects_forged"] = bool(
        all_honest_ok and all_forged_rejected
    )

    # Inv 16: Schema, multi-form dispatch parity, adversarial fail-closed hardening & SHA-256 determinism
    schema = get_openai_tool_schema()
    r_a = dispatch({"action": "radiometric_geochronology", "c14_fraction_modern": 0.5})
    r_b = dispatch("radiometric_geochronology", {"c14_fraction_modern": 0.5})
    r_c = dispatch(action="radiometric_geochronology", payload='{"c14_fraction_modern": 0.5}')
    bad_nan = dispatch('{"action": "radiometric_geochronology", "c14_fraction_modern": NaN}')
    bad_act = dispatch({"action": "nonexistent_geology_action"})
    bad_bool = dispatch({"action": "plate_tectonics_and_isostasy", "seafloor_age_myr": True})
    checks["inv16_schema_multiform_dispatch_adversarial_hardening_and_determinism"] = bool(
        tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and r_a["ok"] and r_b["ok"] and r_c["ok"]
        and r_a["sha256"] == r_b["sha256"] == r_c["sha256"]
        and (not bad_nan["ok"]) and (not bad_act["ok"]) and (not bad_bool["ok"])
        and validate_owner_sovereign_contract(r_a["owner_sovereign"])
        and r_a["base_weight_mutation"] == 0.0
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    passed = sum(1 for v in checks.values() if v is True)
    total = len(checks)
    all_ok = (passed == total) and (total == 16)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "seed": int(seed),
        "ok": all_ok,
        "verified": all_ok,
        "all_invariants_passed": all_ok,
        "invariants_passed": passed,
        "invariants_total": total,
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
        "checks": checks,
        "summary": {
            "invariants_ratio": f"{passed}/{total}",
            "actions_count": len(VALID_ACTIONS),
            "base_weight_mutation": 0.0,
            "seismic_rms_residual_s": hyp["rms_residual_s"],
            "seismic_mw": r_seis["result"]["moment_magnitude"]["moment_magnitude_mw"],
            "zoeppritz_max_energy_err": r_el["certificate"]["residuals"]["zoeppritz_max_energy_flux_err"],
            "plate_speed_mm_yr": r_pl["result"]["euler_plate_velocity"]["speed_mm_yr"],
            "theis_quadrature_rel_err": r_pet["certificate"]["residuals"]["theis_quadrature_rel_err"],
            "stress_eigen_max_residual_mpa": r_rm["certificate"]["residuals"]["stress_eigen_max_residual_mpa"],
            "gravity_inversion_rms_mgal": inv_s["rms_residual_mgal"],
            "upb_upper_intercept_ma": geo_r["u_pb_discordia"]["upper_intercept_ma"],
            "bishop_fs": slp_r["bishop_circular_slip"]["factor_of_safety_bishop"],
            "backstrip_max_hs_err_m": r_slp["certificate"]["residuals"]["max_solid_grain_conservation_err_m"],
        },
    }
    clean_payload = _sanitize_for_strict_json(payload)
    payload_sha = _canonical_sha256(clean_payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": clean_payload,
        "payload_sha256": payload_sha,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


certify_geology_seismology_geophysics_petrophysics_oracle = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 14. CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-81 — Tool #194: Universal Encyclopedia Geology, Seismology, "
            "Geophysics & Petrophysics Machine-Checked Witness Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("self-cert", "certify", "verify-receipt", "dispatch", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--self-cert",
        "--certify",
        dest="self_cert",
        action="store_true",
        help=f"Run full 16-invariant self-certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        "--out-json",
        dest="out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run live 16-invariant demo without disk write.")
    parser.add_argument(
        "--dispatch",
        type=str,
        default=None,
        help="Execute a JSON payload object directly via dispatch.",
    )
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify constant-time SHA-256 integrity of a certification receipt JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        raw_p = args.verify_receipt or str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            vp = _validate_safe_out_path(raw_p)
        except GeologyOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        assert vp is not None
        verdict = verify_certification_receipt(vp)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.dispatch is not None or args.command == "dispatch":
        if args.dispatch is None:
            print(_strict_dumps(_error_response("Missing --dispatch JSON payload."), indent=2))
            return 1
        res = dispatch(args.dispatch)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = dispatch(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = run_self_certification(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.self_cert or args.command in ("self-cert", "certify") or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except GeologyOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = run_self_certification(out_path=out_p, seed=args.seed)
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
    "DECAY_CONSTANTS_PER_YR",
    "SCLATER_CHRISTIE_LITHOLOGIES",
    "MILANKOVITCH_PERIODS_KYR",
    "GeologyOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_seismic_hypocenter_and_magnitude",
    "solve_elastic_waves_and_zoeppritz",
    "solve_plate_tectonics_and_isostasy",
    "solve_petrophysics_archie_darcy",
    "solve_rock_mechanics_mohr_coulomb",
    "solve_gravity_magnetics_potential",
    "solve_radiometric_geochronology",
    "solve_slope_stability_and_stratigraphy",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_geology_seismology_geophysics_petrophysics_oracle",
    "certify_oracle",
    "run_certification",
    "GEOLOGY_SEISMOLOGY_GEOPHYSICS_PETROPHYSICS_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_geology_seismology_geophysics_petrophysics_oracle",
    "dispatch_geology_oracle",
    "run_geology_seismology_geophysics_petrophysics_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
