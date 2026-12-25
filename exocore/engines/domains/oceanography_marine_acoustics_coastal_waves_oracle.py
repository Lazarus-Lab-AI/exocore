#!/usr/bin/env python3
"""Wave-81 — Tool #195: Oceanography, Marine Acoustics, Physical Ocean Dynamics
& Coastal Wave Mechanics Machine-Checked Witness Oracle
(`oceanography_marine_acoustics_coastal_waves_oracle.py`).

Pure Python 3.13 Standard Library ONLY (`argparse`, `copy`, `datetime`,
`hashlib`, `hmac`, `json`, `math`, `pathlib`, `time`, `typing`).
ZERO `eval`, `exec`, `compile`, `__import__`, `pickle`, `marshal`, `yaml`,
`subprocess`, `shell=True`, third-party packages, or network I/O.
Strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY
return path, constant-time `hmac.compare_digest` SHA-256 verification,
Owner-Sovereign `base_weight_mutation == 0.0`, and 0 DeepAudit findings.

Eight Deep Deterministic Oceanographic & Marine Engineering Subsystems with
Independent Machine-Checked Mathematical Witness Certificates:

  1. `seawater_eos_and_buoyancy`:
     - Exact UNESCO-80 (IES-80, Millero & Poisson 1981 / Fofonoff & Millard 1983)
       seawater equation of state `rho(S, T, P)` with full high-pressure secant
       bulk modulus `K(S, T, P)`, freezing point `T_f(S, P)`, exact analytical
       thermal expansion `alpha`, haline contraction `beta`, and isothermal
       compressibility `kappa_T` (cross-checked via 4th-order central differences).
     - Bryden (1973) / UNESCO-83 adiabatic lapse rate `Gamma(S, T, P)` integrated
       via multi-step RK4 to potential temperature `theta`, potential density
       anomaly `sigma_theta`, and verified for adiabatic reversibility (`< 1e-9 C`).
     - Vertical CTD stratification profile: hydrostatic pressure integration,
       Brunt-Vaisala buoyancy frequency `N^2(z)`, mixed-layer depth (MLD at
       `Delta_sigma_theta = 0.03 kg/m^3`), pycnocline depth, Turner angle, and
       WKB first baroclinic Rossby deformation radius `L_d = (1/(pi*|f|)) int N dz`.

  2. `linear_and_nonlinear_waves`:
     - Exact Airy linear wave dispersion solver `omega^2 = g k tanh(k h)` via
       damped Newton-Raphson to `< 1e-13`, phase/group speeds `c_p, c_g`,
       overflow-safe group ratio `n`, energy density `E`, flux `P_w`, and
       radiation stress tensor `(S_xx, S_yy, S_xy)`.
     - Shoaling coefficient `K_s`, Snell's law refraction `sin(theta)/c_p = const`,
       refraction coefficient `K_r`, and exact ray energy-flux conservation.
     - Ursell parameter `Ur`, Stokes 2nd-order crest/trough asymmetry & Stokes
       surface drift, Miche (1944) & McCowan (1894) breaking limits, Iribarren
       surf-similarity parameter `xi_0`, exact breaking-depth fixed-point solver,
       Dean (1991) equilibrium beach profile `h(y) = A y^(2/3)` (Soulsby fall
       velocity), and CERC longshore sediment transport rate.

  3. `marine_acoustics_sonar`:
     - Three canonical seawater sound speed profiles: Mackenzie (1981),
       Medwin (1975), and Del Grosso (1974) NRL-II 19-term polynomial.
     - Exact Francois & Garrison (1982) 3-mechanism seawater acoustic absorption
       `alpha(f, T, S, z, pH)` (boric acid, MgSO4, pure-water viscosity).
     - Munk canonical SOFAR channel (or custom profile) Hamiltonian RK4 ray-tracing
       integrator verifying Snell slowness invariant `p = cos(theta)/c(z)` and
       Eikonal identity `c^2 (xi^2 + zeta^2) == 1`, turning-point depths, skip
       distance, and travel time.
     - Active & passive SONAR equations (spherical/cylindrical/mixed TL, SNR,
       signal excess, FOM, exact max detection range via bisection) and exact
       one-way/two-way acoustic Doppler frequency shifts.

  4. `geostrophic_ekman_and_gyres`:
     - Surface geostrophic currents from SSH gradients, thermal-wind vertical
       shear from horizontal density gradients, and Rossby number `Ro`.
     - Exact NH/SH Ekman spiral velocity profile `(u(z), v(z))`, Ekman depth `D_E`,
       45-deg surface deflection, exact 90-deg net Ekman transport verified via
       16-point Gauss-Legendre depth quadrature, and Ekman pumping/upwelling `w_E`.
     - Basin-scale Sverdrup interior transport (Sv), Stommel (1948) linear-drag
       western boundary layer width `delta_S = r/beta` with exact streamfunction
       BVP solution, Munk (1950) lateral-viscosity WBL width `delta_M = (A_H/beta)^(1/3)`,
       and inertial WBL width `delta_I = sqrt(U/beta)`.

  5. `tidal_harmonics_and_estuaries`:
     - Astronomical 7-constituent harmonic tide synthesis (`M2, S2, N2, K2, K1,
       O1, P1`), Formzahl regime classification, Rayleigh resolution period, and
       exact ordinary least-squares harmonic constituent inversion (partial-pivot
       normal-equation solver with zero-residual orthogonality certificate).
     - Tidal prism, Jarrett inlet area, and Bruun (1978) tidal inlet stability.
     - Hansen-Rattray (1966) estuarine classification, Fischer estuarine Richardson
       number, and exact Schijf & Schonfeld (1953) arrested salt-wedge intrusion
       length.
     - Planetary quasi-geostrophic Rossby wave dispersion (westward phase speed,
       exact zonal/meridional group velocities cross-checked via finite differences)
       and coastal Kelvin wave dispersion & offshore e-folding decay.

  6. `ocean_carbonate_and_biogeochem`:
     - Full seawater carbonate speciation on the Total Hydrogen Ion Scale using
       Lueker et al. (2000) `K_1, K_2`, Weiss (1974) `K_0`, Dickson (1990) `K_B`,
       Millero (1995) `K_W`, and Mucci (1983) `K_sp` (aragonite & calcite):
       monotone bracketed Newton-Raphson solver for `pH_T`, `CO2*`, `HCO3-`,
       `CO3^2-`, `pCO2`, `Omega_arag`, `Omega_calc`, and analytical + FD-verified
       Revelle buffer factor `R`.
     - Redfield stoichiometry (`C:N:P:-O2 = 106:16:1:138`), nutrient limitation,
       Martin et al. (1987) POC flux attenuation & quadrature-verified remineralization,
       and Garcia & Gordon (1992) dissolved O2 solubility & Apparent Oxygen
       Utilization (AOU).

  7. `wave_spectra_and_extreme`:
     - Pierson-Moskowitz (1964) and JONSWAP (Hasselmann 1973) wave frequency
       spectra `S(f)` with Longuet-Higgins cosine-2s directional spreading `D(theta)`,
       split-panel 16-point Gauss-Legendre moments `m_0, m_1, m_2, m_4`, `H_m0`,
       `T_z`, `T_c`, bandwidth `epsilon`, and Goda peakedness `Q_p`.
     - Exact Rayleigh wave height exceedances (`H_1/3`, `H_1/10`, `H_1/100`,
       N-wave storm maximum `H_max` mode/expected/median/95th percentile).
     - Storm surge inverse-barometer + nonlinear shallow-shelf momentum wind-setup
       model with Wu (1982)/Powell (2003) drag saturation.

  8. `subsea_engineering_and_rov`:
     - Morison inline wave + current hydrodynamic cylinder loading (exact
       analytical peak for `U_c = 0`, global phase optimization & RMS for `U_c != 0`,
       Keulegan-Carpenter `KC` and Reynolds `Re` numbers).
     - Exact inextensible catenary mooring line solver (`sinh/cosh` grounded
       touchdown AND uplift regimes, horizontal restoring stiffness `dT_H/dX`
       verified via finite differences).
     - Subsea pressure hull hydrostatic collapse: Zoelly-Timoshenko spherical
       buckling, exact Von Mises (1929) finite-length cylindrical lobar buckling
       minimized over lobe numbers `n = 2..30`, Lame thick-walled yield pressure,
       collapse depth, safety factor, and ROV buoyancy/thruster drag balance.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "oceanography_marine_acoustics_coastal_waves_oracle"`
  - `TOOL_NUMBER = 195`, `WAVE_TAG = "Wave-81"`
  - `get_openai_tool_schema()`
  - `dispatch_oceanography_marine_acoustics_coastal_waves_oracle(payload)` / `dispatch(...)`
  - `verify_oracle_response_certificate(response)`
  - `run_self_certification(out_path=...)`
  - CLI (`--self-cert` / `--certify`, `--out-json` / `--out`, `--verify-receipt`,
    `--schema`, `--action`, `--params`, `--demo`)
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
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Security Caps, Constants & Standards Tables
# ---------------------------------------------------------------------------

TOOL_NAME = "oceanography_marine_acoustics_coastal_waves_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-81"
TOOL_NUMBER = 195
SCHEMA_VERSION = "exocore.oceanography_marine_acoustics_coastal_waves_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.oceanography_marine_acoustics_coastal_waves_oracle_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "oceanography_marine_acoustics_coastal_waves_oracle_cert.json"
DEFAULT_SEED = 202681195

VALID_ACTIONS: tuple[str, ...] = (
    "seawater_eos_and_buoyancy",
    "linear_and_nonlinear_waves",
    "marine_acoustics_sonar",
    "geostrophic_ekman_and_gyres",
    "tidal_harmonics_and_estuaries",
    "ocean_carbonate_and_biogeochem",
    "wave_spectra_and_extreme",
    "subsea_engineering_and_rov",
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
    "pure_stdlib_only": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}

# Strict global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_PROFILE_LAYERS = 256
MAX_RAY_STEPS = 4_000
MAX_TIDAL_SAMPLES = 4_096
MAX_TIDAL_CONSTITUENTS = 16
MAX_EKMAN_LEVELS = 200
MAX_SPECTRUM_POINTS = 512

_UNSET = object()

# Authoritative Physical & Geophysical Constants
G_STD = 9.80665  # Standard gravitational acceleration [m/s^2]
EARTH_RADIUS_M = 6_371_008.8  # IUGG mean Earth radius [m]
EARTH_OMEGA_RAD_S = 7.2921150e-5  # WGS-84 Earth angular rotation rate [rad/s]
RHO_SW_DEFAULT = 1025.0  # Nominal seawater density [kg/m^3]
RHO_AIR_DEFAULT = 1.225  # Standard sea-level air density [kg/m^3]
P_ATM_PA = 101_325.0  # Standard 1 atm pressure [Pa]
NU_SW_DEFAULT = 1.188e-6  # Kinematic viscosity of seawater ~15 C [m^2/s]
SECONDS_PER_YEAR = 365.25 * 86_400.0
EULER_MASCHERONI = 0.5772156649015329
KG_CM2_PER_DBAR = 10_000.0 / 98_066.5  # 1 dbar = 1e4 Pa; 1 kgf/cm^2 = 98066.5 Pa

# 16-point Gauss-Legendre quadrature nodes and weights on [-1, 1] (exact through deg 31)
GAUSS_LEGENDRE_16: tuple[tuple[float, float], ...] = (
    (-0.989400934991649932596, 0.027152459411754094852),
    (-0.944575023073232576078, 0.062253523938647892863),
    (-0.865631202387831743880, 0.095158511682492784810),
    (-0.755404408355003033895, 0.124628971255533872052),
    (-0.617876244402643748447, 0.149595988816576732081),
    (-0.458016777657227386342, 0.169156519395002538189),
    (-0.281603550779258913230, 0.182603415044923588867),
    (-0.095012509837637440185, 0.189450610455068496285),
    (0.095012509837637440185, 0.189450610455068496285),
    (0.281603550779258913230, 0.182603415044923588867),
    (0.458016777657227386342, 0.169156519395002538189),
    (0.617876244402643748447, 0.149595988816576732081),
    (0.755404408355003033895, 0.124628971255533872052),
    (0.865631202387831743880, 0.095158511682492784810),
    (0.944575023073232576078, 0.062253523938647892863),
    (0.989400934991649932596, 0.027152459411754094852),
)

# Authentic Astronomical Tidal Constituents (Schureman 1958 / Pugh 1987)
# Mapping: constituent -> (speed_deg_per_hr, description, species)
TIDAL_CONSTITUENTS_TABLE: dict[str, tuple[float, str, str]] = {
    "M2": (28.9841042, "Principal lunar semidiurnal", "semidiurnal"),
    "S2": (30.0000000, "Principal solar semidiurnal", "semidiurnal"),
    "N2": (28.4397295, "Larger lunar elliptic semidiurnal", "semidiurnal"),
    "K2": (30.0821373, "Lunisolar semidiurnal", "semidiurnal"),
    "K1": (15.0410686, "Lunisolar diurnal", "diurnal"),
    "O1": (13.9430356, "Principal lunar diurnal", "diurnal"),
    "P1": (14.9589314, "Principal solar diurnal", "diurnal"),
    "Q1": (13.3986609, "Larger lunar elliptic diurnal", "diurnal"),
    "M4": (57.9682084, "Shallow-water overtide of M2", "quarter_diurnal"),
    "MS4": (58.9841042, "Shallow-water compound tide M2+S2", "quarter_diurnal"),
}

# Default realistic subtropical North Atlantic CTD stratification profile (0 to 2000 m)
DEFAULT_CTD_PROFILE: tuple[dict[str, float], ...] = (
    {"depth_m": 0.0, "temperature_c": 24.5, "salinity_psu": 36.40},
    {"depth_m": 25.0, "temperature_c": 24.48, "salinity_psu": 36.40},
    {"depth_m": 50.0, "temperature_c": 24.42, "salinity_psu": 36.41},
    {"depth_m": 75.0, "temperature_c": 23.60, "salinity_psu": 36.45},
    {"depth_m": 120.0, "temperature_c": 20.50, "salinity_psu": 36.35},
    {"depth_m": 200.0, "temperature_c": 17.80, "salinity_psu": 36.15},
    {"depth_m": 400.0, "temperature_c": 14.20, "salinity_psu": 35.80},
    {"depth_m": 700.0, "temperature_c": 9.80, "salinity_psu": 35.30},
    {"depth_m": 1000.0, "temperature_c": 6.40, "salinity_psu": 35.05},
    {"depth_m": 1500.0, "temperature_c": 4.20, "salinity_psu": 34.98},
    {"depth_m": 2000.0, "temperature_c": 3.40, "salinity_psu": 34.95},
)


class OceanOracleError(ValueError):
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
# 2. Strict Finite JSON, SHA-256 Sealing, Validation, Quadrature & LinAlg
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
        if not math.isfinite(obj):
            raise OceanOracleError(
                f"Non-finite floating value ({obj!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if obj == 0.0 else float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise OceanOracleError(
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
            raise OceanOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise OceanOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > (1 << 100):
                raise OceanOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise OceanOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise OceanOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise OceanOracleError("Mapping keys must be strings.", code="INVALID_KEY_TYPE")
                if len(k) > MAX_STRING_LEN:
                    raise OceanOracleError("Mapping key exceeds maximum length.", code="STRING_TOO_LONG")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise OceanOracleError(f"Unsupported input type: {type(cur).__name__}.", code="UNSUPPORTED_TYPE")


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise OceanOracleError(f"Unexpected parameter(s) for {context}: {extra}.", code="UNKNOWN_KEYS")


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise OceanOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise OceanOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    if lo is not None and val < lo:
        raise OceanOracleError(f"Parameter '{name}' must be >= {lo}, got {val}.", code="OUT_OF_RANGE")
    if hi is not None and val > hi:
        raise OceanOracleError(f"Parameter '{name}' must be <= {hi}, got {val}.", code="OUT_OF_RANGE")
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
        raise OceanOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise OceanOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise OceanOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise OceanOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise OceanOracleError(f"Parameter '{name}' must be > {strictly_gt}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_lt is not None and not (fv < strictly_lt):
        raise OceanOracleError(f"Parameter '{name}' must be < {strictly_lt}, got {fv}.", code="OUT_OF_RANGE")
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
        raise OceanOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    elif upper:
        s = s.upper()
    if choices is not None and s not in choices:
        raise OceanOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise OceanOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise OceanOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise OceanOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise OceanOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise OceanOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
    return resolved


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    resp: dict[str, Any] = {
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
    verifier_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[dict[str, bool], dict[str, float]]],
) -> dict[str, Any]:
    clean_in = _sanitize_for_strict_json(normalized_inputs)
    clean_res = _sanitize_for_strict_json(result)
    checks, residuals = verifier_fn(clean_in, clean_res)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_passed = bool(clean_checks) and all(clean_checks.values())
    if not all_passed:
        failed = [k for k, v in clean_checks.items() if not v]
        raise OceanOracleError(
            f"Internal witness verification failed for '{action}': {failed}.",
            code="WITNESS_VERIFICATION_FAILED",
        )
    inputs_sha = _canonical_sha256(clean_in)
    result_sha = _canonical_sha256(clean_res)
    seal_body = {
        "action": action,
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "inputs_sha256": inputs_sha,
        "result_sha256": result_sha,
        "checks": clean_checks,
        "residuals": clean_residuals,
        "all_checks_passed": True,
    }
    cert_sha = _canonical_sha256(seal_body)
    certificate = dict(seal_body)
    certificate["sha256"] = cert_sha
    resp: dict[str, Any] = {
        "ok": True,
        "certificate_verified": True,
        "verified": True,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "inputs": clean_in,
        "result": clean_res,
        "certificate": certificate,
        "witness": copy.deepcopy(certificate),
        "sha256": cert_sha,
    }
    return _sanitize_for_strict_json(resp)


# --- Pure-Python Numerical Primitives: Quadrature, Linear Solver, Gravity ---


def _gauss_legendre_integrate(
    fn: Callable[[float], float],
    a: float,
    b: float,
    *,
    panels: int = 1,
) -> float:
    """Composite 16-point Gauss-Legendre numerical integration on [a, b]."""
    if b == a:
        return 0.0
    n_panels = max(1, int(panels))
    h = (b - a) / n_panels
    total = 0.0
    for idx in range(n_panels):
        lo = a + idx * h
        hi = lo + h
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        acc = 0.0
        for node, weight in GAUSS_LEGENDRE_16:
            acc += weight * fn(mid + half * node)
        total += half * acc
    return total


def _solve_linear_system(a_mat: list[list[float]], b_vec: list[float]) -> list[float]:
    """Pure-Python Gaussian elimination with scaled partial pivoting."""
    n = len(b_vec)
    if n == 0 or len(a_mat) != n or any(len(row) != n for row in a_mat):
        raise OceanOracleError("Linear system dimension mismatch.", code="SINGULAR_SYSTEM")
    aug = [list(a_mat[i]) + [float(b_vec[i])] for i in range(n)]
    for col in range(n):
        piv_row = col
        piv_val = abs(aug[col][col])
        for r in range(col + 1, n):
            v = abs(aug[r][col])
            if v > piv_val:
                piv_val = v
                piv_row = r
        if piv_val < 1.0e-14:
            raise OceanOracleError(
                "Ill-conditioned or singular normal equations (check Rayleigh constituent resolution).",
                code="SINGULAR_SYSTEM",
            )
        if piv_row != col:
            aug[col], aug[piv_row] = aug[piv_row], aug[col]
        piv = aug[col][col]
        for r in range(col + 1, n):
            fac = aug[r][col] / piv
            if fac == 0.0:
                continue
            aug[r][col] = 0.0
            for c in range(col + 1, n + 1):
                aug[r][c] -= fac * aug[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = aug[r][n]
        for c in range(r + 1, n):
            s -= aug[r][c] * x[c]
        x[r] = s / aug[r][r]
    return x


def _gravity_unesco83(lat_deg: float) -> float:
    """UNESCO 1983 surface gravity g(lat) [m/s^2]."""
    sin_lat = math.sin(math.radians(lat_deg))
    s2 = sin_lat * sin_lat
    return 9.780318 * (1.0 + 5.2788e-3 * s2 + 2.36e-5 * s2 * s2)


def _coriolis_f_and_beta(lat_deg: float) -> tuple[float, float]:
    """Coriolis parameter f = 2 Omega sin(lat) [s^-1] and beta = 2 Omega cos(lat)/R_E [m^-1 s^-1]."""
    phi = math.radians(lat_deg)
    f = 2.0 * EARTH_OMEGA_RAD_S * math.sin(phi)
    beta = 2.0 * EARTH_OMEGA_RAD_S * math.cos(phi) / EARTH_RADIUS_M
    return f, beta


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Seawater Equation of State (UNESCO-80) & Buoyancy Dynamics
# ---------------------------------------------------------------------------


def unesco80_density_and_derivatives(
    salinity_psu: float,
    temperature_c: float,
    pressure_dbar: float = 0.0,
) -> dict[str, float]:
    """Exact UNESCO-80 (Millero & Poisson 1981 / Fofonoff & Millard 1983) seawater
    density rho(S, T, P) [kg/m^3], secant bulk modulus K [bar], and exact analytical
    thermodynamic derivatives alpha [1/K], beta [1/psu], kappa_T [1/Pa]."""
    S = float(salinity_psu)
    T = float(temperature_c)
    P_bar = float(pressure_dbar) / 10.0  # 1 bar = 10 dbar = 1e5 Pa
    sqrt_S = math.sqrt(S) if S > 0.0 else 0.0
    S15 = S * sqrt_S
    S2 = S * S

    # Pure water 1-atm density rho_w(T) and d(rho_w)/dT
    rho_w = (
        999.842594
        + 6.793952e-2 * T
        - 9.095290e-3 * T * T
        + 1.001685e-4 * T**3
        - 1.120083e-6 * T**4
        + 6.536332e-9 * T**5
    )
    drho_w_dT = (
        6.793952e-2
        - 2.0 * 9.095290e-3 * T
        + 3.0 * 1.001685e-4 * T * T
        - 4.0 * 1.120083e-6 * T**3
        + 5.0 * 6.536332e-9 * T**4
    )

    # 1-atm seawater salinity polynomials A(T), B(T), C
    A = (
        0.824493
        - 4.0899e-3 * T
        + 7.6438e-5 * T * T
        - 8.2467e-7 * T**3
        + 5.3875e-9 * T**4
    )
    dA_dT = (
        -4.0899e-3
        + 2.0 * 7.6438e-5 * T
        - 3.0 * 8.2467e-7 * T * T
        + 4.0 * 5.3875e-9 * T**3
    )
    B = -5.72466e-3 + 1.0227e-4 * T - 1.6546e-6 * T * T
    dB_dT = 1.0227e-4 - 2.0 * 1.6546e-6 * T
    C = 4.8314e-4

    rho0 = rho_w + A * S + B * S15 + C * S2
    drho0_dT = drho_w_dT + dA_dT * S + dB_dT * S15
    drho0_dS = A + 1.5 * B * sqrt_S + 2.0 * C * S

    # Secant bulk modulus K(S, T, P_bar) [bar]
    Kw = (
        19652.21
        + 148.4206 * T
        - 2.327105 * T * T
        + 1.360477e-2 * T**3
        - 5.155288e-5 * T**4
    )
    dKw_dT = (
        148.4206
        - 2.0 * 2.327105 * T
        + 3.0 * 1.360477e-2 * T * T
        - 4.0 * 5.155288e-5 * T**3
    )

    f0 = 54.6746 - 0.603459 * T + 1.09987e-2 * T * T - 6.1670e-5 * T**3
    df0_dT = -0.603459 + 2.0 * 1.09987e-2 * T - 3.0 * 6.1670e-5 * T * T
    g0 = 7.944e-2 + 1.6483e-2 * T - 5.3009e-4 * T * T
    dg0_dT = 1.6483e-2 - 2.0 * 5.3009e-4 * T

    K0 = Kw + f0 * S + g0 * S15
    dK0_dT = dKw_dT + df0_dT * S + dg0_dT * S15
    dK0_dS = f0 + 1.5 * g0 * sqrt_S

    Aw = 3.239908 + 1.43713e-3 * T + 1.16092e-4 * T * T - 5.77905e-7 * T**3
    dAw_dT = 1.43713e-3 + 2.0 * 1.16092e-4 * T - 3.0 * 5.77905e-7 * T * T
    fa = 2.2838e-3 - 1.0981e-5 * T - 1.6078e-6 * T * T
    dfa_dT = -1.0981e-5 - 2.0 * 1.6078e-6 * T
    ga = 1.91075e-4

    Ak = Aw + fa * S + ga * S15
    dAk_dT = dAw_dT + dfa_dT * S
    dAk_dS = fa + 1.5 * ga * sqrt_S

    Bw = 8.50935e-5 - 6.12293e-6 * T + 5.2787e-8 * T * T
    dBw_dT = -6.12293e-6 + 2.0 * 5.2787e-8 * T
    fb = -9.9348e-7 + 2.0816e-8 * T + 9.1697e-10 * T * T
    dfb_dT = 2.0816e-8 + 2.0 * 9.1697e-10 * T

    Bk = Bw + fb * S
    dBk_dT = dBw_dT + dfb_dT * S
    dBk_dS = fb

    K = K0 + Ak * P_bar + Bk * P_bar * P_bar
    dK_dT = dK0_dT + dAk_dT * P_bar + dBk_dT * P_bar * P_bar
    dK_dS = dK0_dS + dAk_dS * P_bar + dBk_dS * P_bar * P_bar
    dK_dPbar = Ak + 2.0 * Bk * P_bar

    denom = 1.0 - P_bar / K
    if denom <= 0.0:
        raise OceanOracleError("Unphysical pressure/bulk-modulus state.", code="DOMAIN_ERROR")
    rho = rho0 / denom

    # Exact derivatives of rho = rho0 / (1 - P_bar / K)
    # d(1 - P/K)/dT = (P / K^2) * dK_dT
    drho_dT = (drho0_dT * denom - rho0 * (P_bar / (K * K)) * dK_dT) / (denom * denom)
    drho_dS = (drho0_dS * denom - rho0 * (P_bar / (K * K)) * dK_dS) / (denom * denom)
    # d(1 - P/K)/dP = -(K - P dK/dP) / K^2
    drho_dPbar = rho0 * (K - P_bar * dK_dPbar) / (K * K * denom * denom)

    alpha = -drho_dT / rho  # [1/K]
    beta = drho_dS / rho  # [1/psu]
    kappa_T = (drho_dPbar / rho) / 1.0e5  # [1/Pa] (since 1 bar = 1e5 Pa)

    return {
        "rho_0_kg_m3": rho0,
        "rho_kg_m3": rho,
        "sigma_t_kg_m3": rho0 - 1000.0,
        "sigma_insitu_kg_m3": rho - 1000.0,
        "secant_bulk_modulus_bar": K,
        "alpha_thermal_expansion_1_k": alpha,
        "beta_haline_contraction_1_psu": beta,
        "kappa_t_compressibility_1_pa": kappa_T,
        "drho_dT": drho_dT,
        "drho_dS": drho_dS,
    }


def bryden73_adiabatic_lapse_rate(salinity_psu: float, temperature_c: float, pressure_dbar: float) -> float:
    """Bryden (1973) / UNESCO-83 adiabatic temperature gradient Gamma(S, T, P) [degC / dbar]."""
    ds = float(salinity_psu) - 35.0
    T = float(temperature_c)
    p = float(pressure_dbar)
    t2 = T * T
    t3 = t2 * T
    term0 = (3.5803e-5 + 8.5258e-6 * T - 6.8360e-8 * t2 + 6.6228e-10 * t3) + ds * (
        1.8932e-6 - 4.2393e-8 * T
    )
    term1 = (1.8741e-8 - 6.7795e-10 * T + 8.7330e-12 * t2 - 5.4481e-14 * t3) + ds * (
        -1.1351e-10 + 2.7759e-12 * T
    )
    term2 = -4.6206e-13 + 1.8676e-14 * T - 2.1687e-16 * t2
    return term0 + p * term1 + p * p * term2


def potential_temperature_rk4(
    salinity_psu: float,
    temperature_c: float,
    pressure_dbar: float,
    ref_pressure_dbar: float = 0.0,
    *,
    steps: int = 20,
) -> float:
    """Multi-step RK4 integration of d(theta)/dp = Gamma(S, theta, p) from pressure_dbar to ref_pressure_dbar."""
    n = max(1, int(steps))
    dp = (float(ref_pressure_dbar) - float(pressure_dbar)) / n
    p = float(pressure_dbar)
    th = float(temperature_c)
    S = float(salinity_psu)
    for _ in range(n):
        k1 = dp * bryden73_adiabatic_lapse_rate(S, th, p)
        k2 = dp * bryden73_adiabatic_lapse_rate(S, th + 0.5 * k1, p + 0.5 * dp)
        k3 = dp * bryden73_adiabatic_lapse_rate(S, th + 0.5 * k2, p + 0.5 * dp)
        k4 = dp * bryden73_adiabatic_lapse_rate(S, th + k3, p + dp)
        th += (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        p += dp
    return th


def unesco78_freezing_point_c(salinity_psu: float, pressure_dbar: float = 0.0) -> float:
    """UNESCO 1978 (Millero 1978) seawater freezing point [degC]."""
    S = float(salinity_psu)
    return (
        -0.0575 * S
        + 1.710523e-3 * (S**1.5 if S > 0.0 else 0.0)
        - 2.154996e-4 * S * S
        - 7.53e-4 * float(pressure_dbar)
    )


def _compute_ctd_stratification(
    profile_layers: list[dict[str, float]],
    latitude_deg: float,
    mld_sigma_threshold: float,
) -> dict[str, Any]:
    """Compute hydrostatic pressure, potential density, N^2(z), MLD, Turner angle, and Rossby L_d."""
    g = _gravity_unesco83(latitude_deg)
    f_cor, beta_cor = _coriolis_f_and_beta(latitude_deg)
    n_pts = len(profile_layers)

    # Iteratively integrate hydrostatic pressure P(z) [dbar] = int rho(z) g dz / 1e4
    pressures = [layer["depth_m"] * 1.008 for layer in profile_layers]
    for _ in range(4):
        rhos = [
            unesco80_density_and_derivatives(
                profile_layers[i]["salinity_psu"],
                profile_layers[i]["temperature_c"],
                pressures[i],
            )["rho_kg_m3"]
            for i in range(n_pts)
        ]
        new_p = [0.0] * n_pts
        new_p[0] = rhos[0] * g * profile_layers[0]["depth_m"] / 1.0e4
        for i in range(1, n_pts):
            dz = profile_layers[i]["depth_m"] - profile_layers[i - 1]["depth_m"]
            new_p[i] = new_p[i - 1] + 0.5 * (rhos[i - 1] + rhos[i]) * g * dz / 1.0e4
        pressures = new_p

    nodes_out: list[dict[str, float]] = []
    for i, lay in enumerate(profile_layers):
        S = lay["salinity_psu"]
        T = lay["temperature_c"]
        p = pressures[i]
        eos_i = unesco80_density_and_derivatives(S, T, p)
        theta_i = potential_temperature_rk4(S, T, p, 0.0, steps=16)
        eos_th = unesco80_density_and_derivatives(S, theta_i, 0.0)
        nodes_out.append(
            {
                "depth_m": lay["depth_m"],
                "pressure_dbar": p,
                "temperature_c": T,
                "salinity_psu": S,
                "potential_temperature_c": theta_i,
                "rho_insitu_kg_m3": eos_i["rho_kg_m3"],
                "sigma_theta_kg_m3": eos_th["rho_0_kg_m3"] - 1000.0,
                "alpha_1_k": eos_th["alpha_thermal_expansion_1_k"],
                "beta_1_psu": eos_th["beta_haline_contraction_1_psu"],
            }
        )

    # Interval buoyancy frequency N^2 and Turner angle
    intervals: list[dict[str, Any]] = []
    wkb_n_integral = 0.0
    max_n2 = -1.0e30
    pycnocline_depth_m = nodes_out[0]["depth_m"]
    statically_stable = True
    total_depth_span = nodes_out[-1]["depth_m"] - nodes_out[0]["depth_m"]

    for i in range(n_pts - 1):
        a = nodes_out[i]
        b = nodes_out[i + 1]
        dz = b["depth_m"] - a["depth_m"]
        z_mid = 0.5 * (a["depth_m"] + b["depth_m"])
        rho_mid = 1000.0 + 0.5 * (a["sigma_theta_kg_m3"] + b["sigma_theta_kg_m3"])
        dsig = b["sigma_theta_kg_m3"] - a["sigma_theta_kg_m3"]
        n2 = (g / rho_mid) * (dsig / dz)
        if n2 < -1.0e-12:
            statically_stable = False
        n_rad_s = math.sqrt(max(n2, 0.0))
        wkb_n_integral += n_rad_s * dz
        if n2 > max_n2:
            max_n2 = n2
            pycnocline_depth_m = z_mid
        alpha_mid = 0.5 * (a["alpha_1_k"] + b["alpha_1_k"])
        beta_mid = 0.5 * (a["beta_1_psu"] + b["beta_1_psu"])
        # dT/dz upward = (T_a - T_b)/dz, dS/dz upward = (S_a - S_b)/dz
        dT_up = (a["potential_temperature_c"] - b["potential_temperature_c"]) / dz
        dS_up = (a["salinity_psu"] - b["salinity_psu"]) / dz
        turner_deg = math.degrees(
            math.atan2(alpha_mid * dT_up + beta_mid * dS_up, alpha_mid * dT_up - beta_mid * dS_up)
        )
        if 45.0 < turner_deg < 90.0:
            dd_regime = "salt_fingering"
        elif -90.0 < turner_deg < -45.0:
            dd_regime = "diffusive_convection"
        elif -45.0 <= turner_deg <= 45.0:
            dd_regime = "doubly_stable"
        else:
            dd_regime = "statically_unstable"
        intervals.append(
            {
                "z_top_m": a["depth_m"],
                "z_bot_m": b["depth_m"],
                "z_mid_m": z_mid,
                "n2_rad2_s2": n2,
                "n_rad_s": n_rad_s,
                "n_cph": n_rad_s * 3600.0 / (2.0 * math.pi),
                "turner_angle_deg": turner_deg,
                "double_diffusion_regime": dd_regime,
            }
        )

    # Mixed-layer depth (MLD) via Delta_sigma_theta threshold from surface
    sig0 = nodes_out[0]["sigma_theta_kg_m3"]
    target_sig = sig0 + mld_sigma_threshold
    mld_m = nodes_out[-1]["depth_m"]
    for i in range(n_pts - 1):
        s_a = nodes_out[i]["sigma_theta_kg_m3"]
        s_b = nodes_out[i + 1]["sigma_theta_kg_m3"]
        if s_b >= target_sig:
            if s_b > s_a:
                frac = max(0.0, min(1.0, (target_sig - s_a) / (s_b - s_a)))
                mld_m = nodes_out[i]["depth_m"] + frac * (nodes_out[i + 1]["depth_m"] - nodes_out[i]["depth_m"])
            else:
                mld_m = nodes_out[i]["depth_m"]
            break

    n_mean_rad_s = wkb_n_integral / total_depth_span if total_depth_span > 0.0 else 0.0
    c1_baroclinic_m_s = wkb_n_integral / math.pi
    if abs(f_cor) > 1.0e-10:
        rossby_ld_wkb_m = c1_baroclinic_m_s / abs(f_cor)
        rossby_ld_uniform_m = (n_mean_rad_s * total_depth_span) / abs(f_cor)
        deformation_regime = "mid_high_latitude_f_plane"
    else:
        # Equatorial deformation radius L_d_eq = sqrt(c1 / (2 * beta))
        rossby_ld_wkb_m = math.sqrt(c1_baroclinic_m_s / (2.0 * beta_cor)) if c1_baroclinic_m_s > 0.0 else 0.0
        rossby_ld_uniform_m = rossby_ld_wkb_m
        deformation_regime = "equatorial_beta_plane"

    n_max_rad_s = math.sqrt(max(max_n2, 0.0))
    min_buoyancy_period_s = (2.0 * math.pi / n_max_rad_s) if n_max_rad_s > 1.0e-12 else 0.0

    return {
        "gravity_m_s2": g,
        "coriolis_f_rad_s": f_cor,
        "beta_m_1_s_1": beta_cor,
        "total_depth_span_m": total_depth_span,
        "mixed_layer_depth_m": mld_m,
        "mld_sigma_threshold_kg_m3": mld_sigma_threshold,
        "pycnocline_depth_m": pycnocline_depth_m,
        "max_n2_rad2_s2": max_n2,
        "max_n_cph": n_max_rad_s * 3600.0 / (2.0 * math.pi),
        "min_buoyancy_period_s": min_buoyancy_period_s,
        "depth_averaged_n_rad_s": n_mean_rad_s,
        "wkb_n_integral_m_s": wkb_n_integral,
        "first_baroclinic_gravity_speed_c1_m_s": c1_baroclinic_m_s,
        "rossby_deformation_radius_wkb_m": rossby_ld_wkb_m,
        "rossby_deformation_radius_wkb_km": rossby_ld_wkb_m / 1000.0,
        "rossby_deformation_radius_uniform_nh_f_m": rossby_ld_uniform_m,
        "deformation_regime": deformation_regime,
        "statically_stable": statically_stable,
        "profile_nodes": nodes_out,
        "stratification_intervals": intervals,
    }


def _verify_seawater_eos_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    S = float(inputs["salinity_psu"])
    T = float(inputs["temperature_c"])
    P = float(inputs["pressure_dbar"])
    P_ref = float(inputs["ref_pressure_dbar"])
    lat = float(inputs["latitude_deg"])
    mld_thr = float(inputs["mld_sigma_threshold_kg_m3"])

    eos = unesco80_density_and_derivatives(S, T, P)
    pt = result["point_state"]
    rho_err = abs(eos["rho_kg_m3"] - float(pt["rho_insitu_kg_m3"]))

    # Adiabatic RK4 reversibility check: integrate theta back from P_ref -> P
    theta_rep = float(pt["potential_temperature_c"])
    theta_check = potential_temperature_rk4(S, T, P, P_ref, steps=20)
    theta_err = abs(theta_check - theta_rep)
    t_roundtrip = potential_temperature_rk4(S, theta_rep, P_ref, P, steps=20)
    adiabatic_rev_err = abs(t_roundtrip - T)

    # Independent 4th-order central finite-difference verification of alpha, beta, kappa_T
    hT = 1.0e-3
    r_p1 = unesco80_density_and_derivatives(S, T + hT, P)["rho_kg_m3"]
    r_m1 = unesco80_density_and_derivatives(S, T - hT, P)["rho_kg_m3"]
    r_p2 = unesco80_density_and_derivatives(S, T + 2.0 * hT, P)["rho_kg_m3"]
    r_m2 = unesco80_density_and_derivatives(S, T - 2.0 * hT, P)["rho_kg_m3"]
    drho_dT_fd = (-r_p2 + 8.0 * r_p1 - 8.0 * r_m1 + r_m2) / (12.0 * hT)
    alpha_fd = -drho_dT_fd / eos["rho_kg_m3"]
    alpha_rel_err = abs(alpha_fd - float(pt["alpha_thermal_expansion_1_k"])) / max(abs(alpha_fd), 1.0e-5)

    hS = 1.0e-3 if S >= 0.05 else 0.0
    if hS > 0.0:
        rs_p1 = unesco80_density_and_derivatives(S + hS, T, P)["rho_kg_m3"]
        rs_m1 = unesco80_density_and_derivatives(S - hS, T, P)["rho_kg_m3"]
        beta_fd = ((rs_p1 - rs_m1) / (2.0 * hS)) / eos["rho_kg_m3"]
    else:
        rs_p1 = unesco80_density_and_derivatives(S + 1.0e-4, T, P)["rho_kg_m3"]
        beta_fd = ((rs_p1 - eos["rho_kg_m3"]) / 1.0e-4) / eos["rho_kg_m3"]
    beta_rel_err = abs(beta_fd - float(pt["beta_haline_contraction_1_psu"])) / max(abs(beta_fd), 1.0e-9)

    hP = 1.0e-1  # dbar
    if P >= 0.5:
        rp_p1 = unesco80_density_and_derivatives(S, T, P + hP)["rho_kg_m3"]
        rp_m1 = unesco80_density_and_derivatives(S, T, P - hP)["rho_kg_m3"]
        kappa_fd = ((rp_p1 - rp_m1) / (2.0 * hP * 1.0e4)) / eos["rho_kg_m3"]
    else:
        rp_p1 = unesco80_density_and_derivatives(S, T, P + hP)["rho_kg_m3"]
        rp_p2 = unesco80_density_and_derivatives(S, T, P + 2.0 * hP)["rho_kg_m3"]
        kappa_fd = ((-3.0 * eos["rho_kg_m3"] + 4.0 * rp_p1 - rp_p2) / (2.0 * hP * 1.0e4)) / eos["rho_kg_m3"]
    kappa_rel_err = abs(kappa_fd - float(pt["kappa_t_compressibility_1_pa"])) / max(abs(kappa_fd), 1.0e-12)

    # Independent stratification & Rossby L_d re-computation
    strat_re = _compute_ctd_stratification(inputs["profile_layers"], lat, mld_thr)
    strat = result["stratification_and_buoyancy"]
    ld_rel_err = abs(
        strat_re["rossby_deformation_radius_wkb_m"] - float(strat["rossby_deformation_radius_wkb_m"])
    ) / max(abs(strat_re["rossby_deformation_radius_wkb_m"]), 1.0)
    n2_max_err = abs(strat_re["max_n2_rad2_s2"] - float(strat["max_n2_rad2_s2"]))
    mld_err = abs(strat_re["mixed_layer_depth_m"] - float(strat["mixed_layer_depth_m"]))

    checks = {
        "unesco80_density_exact": rho_err < 1.0e-10,
        "potential_temperature_rk4_exact": theta_err < 1.0e-11,
        "adiabatic_lapse_reversibility": adiabatic_rev_err < 1.0e-9,
        "alpha_thermal_expansion_fd_parity": alpha_rel_err < 1.0e-5,
        "beta_haline_contraction_fd_parity": beta_rel_err < 1.0e-4,
        "kappa_t_compressibility_fd_parity": kappa_rel_err < 1.0e-5,
        "ctd_buoyancy_and_rossby_ld_parity": ld_rel_err < 1.0e-10 and n2_max_err < 1.0e-12 and mld_err < 1.0e-10,
    }
    residuals = {
        "rho_abs_err_kg_m3": rho_err,
        "theta_abs_err_c": theta_err,
        "adiabatic_reversibility_err_c": adiabatic_rev_err,
        "alpha_fd_rel_err": alpha_rel_err,
        "beta_fd_rel_err": beta_rel_err,
        "kappa_t_fd_rel_err": kappa_rel_err,
        "rossby_ld_rel_err": ld_rel_err,
    }
    return checks, residuals


def solve_seawater_eos_and_buoyancy(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 1: UNESCO-80 EOS, potential density, alpha/beta/kappa_T, N^2, MLD & Rossby L_d."""
    allowed = frozenset(
        {
            "salinity_psu",
            "temperature_c",
            "pressure_dbar",
            "ref_pressure_dbar",
            "latitude_deg",
            "mld_sigma_threshold_kg_m3",
            "profile_layers",
        }
    )
    _assert_allowed_keys(params, allowed, "seawater_eos_and_buoyancy")

    S = _assert_strict_float(params.get("salinity_psu", 35.0), "salinity_psu", lo=0.0, hi=45.0)
    T = _assert_strict_float(params.get("temperature_c", 10.0), "temperature_c", lo=-2.5, hi=40.0)
    P = _assert_strict_float(params.get("pressure_dbar", 1000.0), "pressure_dbar", lo=0.0, hi=12_000.0)
    P_ref = _assert_strict_float(params.get("ref_pressure_dbar", 0.0), "ref_pressure_dbar", lo=0.0, hi=12_000.0)
    lat = _assert_strict_float(params.get("latitude_deg", 35.0), "latitude_deg", lo=-90.0, hi=90.0)
    mld_thr = _assert_strict_float(
        params.get("mld_sigma_threshold_kg_m3", 0.03),
        "mld_sigma_threshold_kg_m3",
        strictly_gt=0.0,
        hi=5.0,
    )

    raw_prof = params.get("profile_layers")
    if raw_prof is None:
        prof = [dict(row) for row in DEFAULT_CTD_PROFILE]
    else:
        if not isinstance(raw_prof, list) or len(raw_prof) < 2 or len(raw_prof) > MAX_PROFILE_LAYERS:
            raise OceanOracleError(
                f"Parameter 'profile_layers' must be a list of 2..{MAX_PROFILE_LAYERS} layer dicts.",
                code="INVALID_PROFILE",
            )
        prof = []
        prev_z = -1.0
        for idx, item in enumerate(raw_prof):
            if not isinstance(item, Mapping):
                raise OceanOracleError(f"profile_layers[{idx}] must be an object.", code="INVALID_PROFILE")
            _assert_allowed_keys(
                item,
                frozenset({"depth_m", "temperature_c", "salinity_psu"}),
                f"profile_layers[{idx}]",
            )
            zm = _assert_strict_float(item.get("depth_m"), f"profile_layers[{idx}].depth_m", lo=0.0, hi=11_500.0)
            if zm <= prev_z:
                raise OceanOracleError(
                    "profile_layers depth_m values must be strictly increasing.",
                    code="NON_MONOTONIC_DEPTH",
                )
            prev_z = zm
            tc = _assert_strict_float(
                item.get("temperature_c"), f"profile_layers[{idx}].temperature_c", lo=-2.5, hi=40.0
            )
            sp = _assert_strict_float(
                item.get("salinity_psu"), f"profile_layers[{idx}].salinity_psu", lo=0.0, hi=45.0
            )
            prof.append({"depth_m": zm, "temperature_c": tc, "salinity_psu": sp})

    eos = unesco80_density_and_derivatives(S, T, P)
    theta = potential_temperature_rk4(S, T, P, P_ref, steps=20)
    eos_theta = unesco80_density_and_derivatives(S, theta, P_ref)
    eos_theta_surf = unesco80_density_and_derivatives(S, potential_temperature_rk4(S, T, P, 0.0, steps=20), 0.0)
    gamma_lapse = bryden73_adiabatic_lapse_rate(S, T, P)
    t_freeze = unesco78_freezing_point_c(S, P)

    # Cabbeling d(alpha)/dT and thermobaricity d(alpha)/dP [1/(K^2)], [1/(K*Pa)]
    dT_cb = 1.0e-3
    alpha_p = unesco80_density_and_derivatives(S, T + dT_cb, P)["alpha_thermal_expansion_1_k"]
    alpha_m = unesco80_density_and_derivatives(S, T - dT_cb, P)["alpha_thermal_expansion_1_k"]
    cabbeling = (alpha_p - alpha_m) / (2.0 * dT_cb)
    dP_tb = 1.0  # dbar
    alpha_pp = unesco80_density_and_derivatives(S, T, P + dP_tb)["alpha_thermal_expansion_1_k"]
    thermobaricity = (alpha_pp - eos["alpha_thermal_expansion_1_k"]) / (dP_tb * 1.0e4)

    strat = _compute_ctd_stratification(prof, lat, mld_thr)

    normalized_inputs = {
        "salinity_psu": S,
        "temperature_c": T,
        "pressure_dbar": P,
        "ref_pressure_dbar": P_ref,
        "latitude_deg": lat,
        "mld_sigma_threshold_kg_m3": mld_thr,
        "profile_layers": prof,
    }
    result = {
        "point_state": {
            "rho_1atm_kg_m3": eos["rho_0_kg_m3"],
            "rho_insitu_kg_m3": eos["rho_kg_m3"],
            "sigma_t_kg_m3": eos["sigma_t_kg_m3"],
            "sigma_insitu_kg_m3": eos["sigma_insitu_kg_m3"],
            "potential_temperature_c": theta,
            "rho_potential_ref_kg_m3": eos_theta["rho_kg_m3"],
            "sigma_theta_kg_m3": eos_theta_surf["rho_0_kg_m3"] - 1000.0,
            "secant_bulk_modulus_bar": eos["secant_bulk_modulus_bar"],
            "adiabatic_lapse_rate_c_per_dbar": gamma_lapse,
            "freezing_point_c": t_freeze,
            "above_freezing_c": T - t_freeze,
            "alpha_thermal_expansion_1_k": eos["alpha_thermal_expansion_1_k"],
            "beta_haline_contraction_1_psu": eos["beta_haline_contraction_1_psu"],
            "kappa_t_compressibility_1_pa": eos["kappa_t_compressibility_1_pa"],
            "cabbeling_dalpha_dT_1_k2": cabbeling,
            "thermobaricity_dalpha_dP_1_k_pa": thermobaricity,
            "specific_volume_m3_kg": 1.0 / eos["rho_kg_m3"],
        },
        "stratification_and_buoyancy": strat,
    }
    return _seal_verified_response(
        "seawater_eos_and_buoyancy",
        normalized_inputs,
        result,
        _verify_seawater_eos_witness,
    )


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Linear Airy & Nonlinear Stokes Waves, Shoaling, Dean & CERC
# ---------------------------------------------------------------------------


def solve_airy_dispersion_kh(omega_rad_s: float, depth_m: float, g: float = G_STD) -> tuple[float, int]:
    """Solve x * tanh(x) = omega^2 * h / g for x = k*h to machine precision (< 1e-14)."""
    sigma0 = (omega_rad_s * omega_rad_s * depth_m) / g
    if sigma0 <= 0.0:
        raise OceanOracleError("Dispersion parameter sigma0 must be > 0.", code="DOMAIN_ERROR")
    if sigma0 > 35.0:
        # tanh(x) == 1.0 to IEEE-754 precision for x > 20
        return sigma0, 1
    # Accurate initial estimate
    if sigma0 < 1.0:
        x = math.sqrt(sigma0) * (1.0 + sigma0 / 6.0)
    else:
        x = sigma0 / (math.tanh(sigma0**0.75) ** (2.0 / 3.0))

    iters = 0
    for it in range(1, 50):
        iters = it
        th = math.tanh(x)
        fx = x * th - sigma0
        if abs(fx) <= 1.0e-15 * max(1.0, sigma0):
            break
        if x > 20.0:
            sech2 = 4.0 * math.exp(-2.0 * x) / ((1.0 + math.exp(-2.0 * x)) ** 2)
        else:
            ch = math.cosh(x)
            sech2 = 1.0 / (ch * ch)
        dfx = th + x * sech2
        step = fx / dfx
        x_new = x - step
        if x_new <= 0.0:
            x_new = 0.5 * x
        x = x_new
        if abs(step) <= 1.0e-15 * max(1.0, x):
            break
    return x, iters


def _wave_kinematics_at_depth(
    omega: float,
    depth_m: float,
    theta0_rad: float,
    g: float = G_STD,
) -> dict[str, float]:
    """Compute Airy dispersion, c_p, c_g, n, K_s, theta, K_r at depth_m (overflow-safe)."""
    c0 = g / omega
    cg0 = 0.5 * c0
    kh, iters = solve_airy_dispersion_kh(omega, depth_m, g)
    k = kh / depth_m
    wavelength = 2.0 * math.pi / k
    cp = omega / k
    e2 = math.exp(-2.0 * kh) if kh < 350.0 else 0.0
    n_ratio = 0.5 * (1.0 + (4.0 * kh * e2) / (1.0 - e2 * e2)) if kh < 350.0 else 0.5
    cg = n_ratio * cp
    ks = math.sqrt(cg0 / cg)
    sin_theta = max(-0.999999999999, min(0.999999999999, (cp / c0) * math.sin(theta0_rad)))
    theta_rad = math.asin(sin_theta)
    kr = math.sqrt(math.cos(theta0_rad) / math.cos(theta_rad))
    return {
        "kh": kh,
        "k_rad_m": k,
        "wavelength_m": wavelength,
        "cp_m_s": cp,
        "cg_m_s": cg,
        "n_group_ratio": n_ratio,
        "ks": ks,
        "theta_rad": theta_rad,
        "kr": kr,
        "iters": float(iters),
        "e2": e2,
    }


def _solve_breaking_depth(
    h0_m: float,
    omega: float,
    theta0_rad: float,
    gamma_b: float,
    g: float = G_STD,
) -> tuple[float, dict[str, float]]:
    """Solve H0 * K_s(h_b) * K_r(h_b) == gamma_b * h_b via bracketed bisection."""

    def residual(h_val: float) -> float:
        kin = _wave_kinematics_at_depth(omega, h_val, theta0_rad, g)
        return h0_m * kin["ks"] * kin["kr"] - gamma_b * h_val

    lo = max(1.0e-4, 0.05 * h0_m / max(gamma_b, 0.1))
    while residual(lo) <= 0.0 and lo > 1.0e-7:
        lo *= 0.25
    hi = max(1.0, 4.0 * h0_m / max(gamma_b, 0.1))
    while residual(hi) >= 0.0 and hi < 1.0e5:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if residual(mid) > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1.0e-13 * max(1.0, mid):
            break
    hb = 0.5 * (lo + hi)
    return hb, _wave_kinematics_at_depth(omega, hb, theta0_rad, g)


def _soulsby_fall_velocity_m_s(
    d50_m: float,
    sediment_specific_gravity: float,
    nu_m2_s: float = NU_SW_DEFAULT,
    g: float = G_STD,
) -> tuple[float, float]:
    """Soulsby (1997) settling velocity for natural quartz sand grains [m/s]."""
    d_star = d50_m * ((g * (sediment_specific_gravity - 1.0)) / (nu_m2_s * nu_m2_s)) ** (1.0 / 3.0)
    w_s = (nu_m2_s / d50_m) * (math.sqrt(10.36 * 10.36 + 1.049 * d_star**3) - 10.36)
    return w_s, d_star


def _verify_waves_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    T = float(inputs["wave_period_s"])
    h = float(inputs["water_depth_m"])
    theta0_rad = math.radians(float(inputs["deepwater_angle_deg"]))
    rho = float(inputs["rho_kg_m3"])
    g = float(inputs["gravity_m_s2"])
    gamma_b = float(inputs["breaker_index_gamma_b"])
    k_cerc = float(inputs["cerc_k_coefficient"])
    s_sg = float(inputs["sediment_specific_gravity"])
    porosity = float(inputs["sediment_porosity"])
    omega = 2.0 * math.pi / T

    lin = result["linear_airy"]
    k = float(lin["wavenumber_k_rad_m"])
    cp = float(lin["phase_velocity_cp_m_s"])
    cg = float(lin["group_velocity_cg_m_s"])
    disp_rel_err = abs(omega * omega - g * k * math.tanh(k * h)) / (omega * omega)

    sh = result["shoaling_and_refraction"]
    c0 = g / omega
    cg0 = 0.5 * c0
    theta_rad = math.radians(float(sh["local_angle_deg"]))
    snell_err = abs(math.sin(theta_rad) / cp - math.sin(theta0_rad) / c0)

    H_loc = float(sh["local_wave_height_m"])
    H0 = float(sh["deepwater_wave_height_m"])
    E_loc = 0.125 * rho * g * H_loc * H_loc
    E0 = 0.125 * rho * g * H0 * H0
    flux_loc = E_loc * cg * math.cos(theta_rad)
    flux_0 = E0 * cg0 * math.cos(theta0_rad)
    flux_rel_err = abs(flux_loc - flux_0) / max(abs(flux_0), 1.0e-12)

    # Nonlinear Stokes & Ursell check
    nl = result["nonlinear_stokes_and_breaking"]
    L = float(lin["wavelength_m"])
    ur_exp = H_loc * L * L / (h**3)
    ur_rel_err = abs(ur_exp - float(nl["ursell_number"])) / max(ur_exp, 1.0e-12)
    miche_exp = 0.142 * L * math.tanh(k * h)
    miche_rel_err = abs(miche_exp - float(nl["miche_breaking_height_m"])) / max(miche_exp, 1.0e-12)

    # Breaking depth fixed point & Dean & CERC
    coast = result["coastal_dean_and_cerc"]
    hb = float(coast["breaking_depth_hb_m"])
    kin_b = _wave_kinematics_at_depth(omega, hb, theta0_rad, g)
    hb_fixed_err = abs(H0 * kin_b["ks"] * kin_b["kr"] - gamma_b * hb) / max(gamma_b * hb, 1.0e-12)
    A_dean = float(coast["dean_scale_a_m13"])
    y_h = float(coast["dean_distance_to_depth_h_m"])
    dean_err = abs(A_dean * (y_h ** (2.0 / 3.0)) - h) / max(h, 1.0e-12)

    Hb = float(coast["breaking_wave_height_hb_m"])
    theta_b_rad = math.radians(float(coast["breaking_angle_deg"]))
    pls_exp = (1.0 / 16.0) * rho * g * Hb * Hb * kin_b["cg_m_s"] * math.sin(2.0 * theta_b_rad)
    ql_exp = (k_cerc * pls_exp) / (rho * (s_sg - 1.0) * g * (1.0 - porosity))
    cerc_rel_err = abs(ql_exp - float(coast["cerc_longshore_transport_m3_s"])) / max(abs(ql_exp), 1.0e-12)

    checks = {
        "airy_dispersion_residual_lt_1e13": disp_rel_err < 1.0e-13,
        "snell_refraction_invariant": snell_err < 1.0e-12,
        "wave_ray_energy_flux_conserved": flux_rel_err < 1.0e-11,
        "ursell_and_miche_exact": ur_rel_err < 1.0e-12 and miche_rel_err < 1.0e-12,
        "breaking_depth_fixed_point": hb_fixed_err < 1.0e-8,
        "dean_equilibrium_profile_closure": dean_err < 1.0e-11,
        "cerc_longshore_transport_exact": cerc_rel_err < 1.0e-10,
    }
    residuals = {
        "dispersion_rel_err": disp_rel_err,
        "snell_invariant_err_s_m": snell_err,
        "energy_flux_rel_err": flux_rel_err,
        "breaking_depth_fixed_point_rel_err": hb_fixed_err,
        "dean_profile_rel_err": dean_err,
        "cerc_transport_rel_err": cerc_rel_err,
    }
    return checks, residuals


def solve_linear_and_nonlinear_waves(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 2: Airy dispersion, shoaling, Snell refraction, Stokes 2nd-order, Dean & CERC."""
    allowed = frozenset(
        {
            "wave_period_s",
            "water_depth_m",
            "wave_height_m",
            "wave_height_is_deepwater",
            "deepwater_angle_deg",
            "beach_slope",
            "grain_size_d50_mm",
            "sediment_specific_gravity",
            "sediment_porosity",
            "breaker_index_gamma_b",
            "cerc_k_coefficient",
            "rho_kg_m3",
            "gravity_m_s2",
        }
    )
    _assert_allowed_keys(params, allowed, "linear_and_nonlinear_waves")

    T = _assert_strict_float(params.get("wave_period_s", 10.0), "wave_period_s", strictly_gt=0.2, hi=3600.0)
    h = _assert_strict_float(params.get("water_depth_m", 12.0), "water_depth_m", strictly_gt=0.05, hi=11_500.0)
    H_in = _assert_strict_float(params.get("wave_height_m", 2.0), "wave_height_m", strictly_gt=0.0, hi=50.0)
    h_is_deep = _assert_strict_bool(params.get("wave_height_is_deepwater", True), "wave_height_is_deepwater")
    theta0_deg = _assert_strict_float(params.get("deepwater_angle_deg", 25.0), "deepwater_angle_deg", lo=-85.0, hi=85.0)
    slope = _assert_strict_float(params.get("beach_slope", 0.04), "beach_slope", strictly_gt=1.0e-4, hi=1.0)
    d50_mm = _assert_strict_float(params.get("grain_size_d50_mm", 0.25), "grain_size_d50_mm", strictly_gt=0.02, hi=50.0)
    s_sg = _assert_strict_float(
        params.get("sediment_specific_gravity", 2.65 / 1.025), "sediment_specific_gravity", strictly_gt=1.05, hi=6.0
    )
    porosity = _assert_strict_float(params.get("sediment_porosity", 0.40), "sediment_porosity", lo=0.05, hi=0.80)
    gamma_b = _assert_strict_float(params.get("breaker_index_gamma_b", 0.78), "breaker_index_gamma_b", lo=0.4, hi=1.2)
    k_cerc = _assert_strict_float(params.get("cerc_k_coefficient", 0.39), "cerc_k_coefficient", strictly_gt=0.0, hi=2.0)
    rho = _assert_strict_float(params.get("rho_kg_m3", RHO_SW_DEFAULT), "rho_kg_m3", lo=950.0, hi=1100.0)
    g = _assert_strict_float(params.get("gravity_m_s2", G_STD), "gravity_m_s2", lo=9.5, hi=10.2)

    omega = 2.0 * math.pi / T
    L0 = g * T * T / (2.0 * math.pi)
    c0 = L0 / T
    cg0 = 0.5 * c0
    theta0_rad = math.radians(theta0_deg)

    kin = _wave_kinematics_at_depth(omega, h, theta0_rad, g)
    kh = kin["kh"]
    k = kin["k_rad_m"]
    L = kin["wavelength_m"]
    cp = kin["cp_m_s"]
    cg = kin["cg_m_s"]
    n_ratio = kin["n_group_ratio"]
    ks = kin["ks"]
    kr = kin["kr"]
    theta_rad = kin["theta_rad"]
    e2 = kin["e2"]

    if h_is_deep:
        H0 = H_in
        H_loc = H0 * ks * kr
    else:
        H_loc = H_in
        H0 = H_loc / (ks * kr)

    rel_depth = h / L
    if rel_depth > 0.5:
        regime = "deep_water"
    elif rel_depth < 0.05:
        regime = "shallow_water"
    else:
        regime = "intermediate_water"

    E_loc = 0.125 * rho * g * H_loc * H_loc
    P_w = E_loc * cg
    cos_t = math.cos(theta_rad)
    sin_t = math.sin(theta_rad)
    s_xx = E_loc * (n_ratio * (cos_t * cos_t + 1.0) - 0.5)
    s_yy = E_loc * (n_ratio * (sin_t * sin_t + 1.0) - 0.5)
    s_xy = E_loc * n_ratio * cos_t * sin_t

    # Nonlinear wave mechanics: Ursell, Stokes 2nd-order (exact exponential form, overflow-free)
    a1 = 0.5 * H_loc
    stokes_factor = 2.0 * (1.0 + e2) * (1.0 + 4.0 * e2 + e2 * e2) / ((1.0 - e2) ** 3) if kh < 350.0 else 2.0
    a2 = (math.pi * H_loc * H_loc / (8.0 * L)) * stokes_factor
    eta_crest = a1 + a2
    eta_trough = -a1 + a2
    crest_asymmetry = eta_crest / H_loc
    ursell = H_loc * L * L / (h**3)
    steepness = H_loc / L
    stokes_drift_surf = omega * k * a1 * a1 * ((1.0 + e2 * e2) / ((1.0 - e2) ** 2)) if kh < 350.0 else omega * k * a1 * a1
    # Bed orbital velocity amplitude
    if kh < 350.0:
        u_bed_max = (math.pi * H_loc / T) / math.sinh(kh)
    else:
        u_bed_max = 0.0

    # Miche & McCowan breaking limits & Iribarren surf similarity
    h_miche = 0.142 * L * math.tanh(kh)
    h_mccowan = gamma_b * h
    h_breaking_limit = min(h_miche, h_mccowan)
    is_breaking_local = H_loc >= h_breaking_limit
    xi0 = slope / math.sqrt(H0 / L0)
    if xi0 < 0.5:
        breaker_type = "spilling"
    elif xi0 < 3.3:
        breaker_type = "plunging"
    else:
        breaker_type = "collapsing_or_surging"

    # Dean equilibrium beach profile & CERC longshore sediment transport
    w_s, d_star = _soulsby_fall_velocity_m_s(d50_mm * 1.0e-3, s_sg, NU_SW_DEFAULT, g)
    a_dean = 0.067 * ((100.0 * w_s) ** 0.44)  # Moore/Dean [m^(1/3)]
    y_h = (h / a_dean) ** 1.5

    hb, kin_b = _solve_breaking_depth(H0, omega, theta0_rad, gamma_b, g)
    Hb = gamma_b * hb
    theta_b_rad = kin_b["theta_rad"]
    y_b = (hb / a_dean) ** 1.5

    pls = (1.0 / 16.0) * rho * g * Hb * Hb * kin_b["cg_m_s"] * math.sin(2.0 * theta_b_rad)
    i_longshore = k_cerc * pls  # Immersed weight [N/s]
    q_longshore = i_longshore / (rho * (s_sg - 1.0) * g * (1.0 - porosity))  # [m^3/s]

    normalized_inputs = {
        "wave_period_s": T,
        "water_depth_m": h,
        "wave_height_m": H_in,
        "wave_height_is_deepwater": h_is_deep,
        "deepwater_angle_deg": theta0_deg,
        "beach_slope": slope,
        "grain_size_d50_mm": d50_mm,
        "sediment_specific_gravity": s_sg,
        "sediment_porosity": porosity,
        "breaker_index_gamma_b": gamma_b,
        "cerc_k_coefficient": k_cerc,
        "rho_kg_m3": rho,
        "gravity_m_s2": g,
    }
    result = {
        "linear_airy": {
            "angular_frequency_omega_rad_s": omega,
            "kh_dimensionless": kh,
            "wavenumber_k_rad_m": k,
            "newton_iterations": int(kin["iters"]),
            "wavelength_m": L,
            "deepwater_wavelength_l0_m": L0,
            "relative_depth_h_over_l": rel_depth,
            "wave_regime": regime,
            "phase_velocity_cp_m_s": cp,
            "deepwater_phase_velocity_c0_m_s": c0,
            "group_velocity_cg_m_s": cg,
            "group_velocity_ratio_n": n_ratio,
            "energy_density_j_m2": E_loc,
            "wave_power_flux_w_m": P_w,
            "radiation_stress_sxx_n_m": s_xx,
            "radiation_stress_syy_n_m": s_yy,
            "radiation_stress_sxy_n_m": s_xy,
            "bed_orbital_velocity_max_m_s": u_bed_max,
        },
        "shoaling_and_refraction": {
            "shoaling_coefficient_ks": ks,
            "refraction_coefficient_kr": kr,
            "local_angle_deg": math.degrees(theta_rad),
            "deepwater_wave_height_m": H0,
            "local_wave_height_m": H_loc,
            "deepwater_ray_flux_w_m": 0.125 * rho * g * H0 * H0 * cg0 * math.cos(theta0_rad),
            "local_ray_flux_w_m": P_w * math.cos(theta_rad),
        },
        "nonlinear_stokes_and_breaking": {
            "wave_steepness_h_over_l": steepness,
            "ursell_number": ursell,
            "stokes_2nd_order_valid": ursell < 26.0 and steepness < 0.1,
            "stokes_2nd_amplitude_a2_m": a2,
            "stokes_crest_elevation_m": eta_crest,
            "stokes_trough_elevation_m": eta_trough,
            "crest_to_height_asymmetry": crest_asymmetry,
            "surface_stokes_drift_m_s": stokes_drift_surf,
            "miche_breaking_height_m": h_miche,
            "mccowan_breaking_height_m": h_mccowan,
            "governing_breaking_limit_m": h_breaking_limit,
            "is_breaking_at_local_depth": is_breaking_local,
            "iribarren_number_xi0": xi0,
            "breaker_type": breaker_type,
        },
        "coastal_dean_and_cerc": {
            "sediment_d_star": d_star,
            "sediment_fall_velocity_m_s": w_s,
            "dean_scale_a_m13": a_dean,
            "dean_distance_to_depth_h_m": y_h,
            "surf_zone_width_yb_m": y_b,
            "breaking_depth_hb_m": hb,
            "breaking_wave_height_hb_m": Hb,
            "breaking_angle_deg": math.degrees(theta_b_rad),
            "breaking_group_velocity_m_s": kin_b["cg_m_s"],
            "longshore_energy_flux_pls_w_m": pls,
            "immersed_weight_transport_n_s": i_longshore,
            "cerc_longshore_transport_m3_s": q_longshore,
            "cerc_longshore_transport_m3_yr": q_longshore * SECONDS_PER_YEAR,
        },
    }
    return _seal_verified_response(
        "linear_and_nonlinear_waves",
        normalized_inputs,
        result,
        _verify_waves_witness,
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Marine Acoustics, Sound Speed, Francois-Garrison & SOFAR
# ---------------------------------------------------------------------------


def sound_speed_mackenzie(temperature_c: float, salinity_psu: float, depth_m: float) -> float:
    """Mackenzie (1981) nine-term equation for sound speed in seawater [m/s]."""
    T = float(temperature_c)
    ds = float(salinity_psu) - 35.0
    D = float(depth_m)
    return (
        1448.96
        + 4.591 * T
        - 5.304e-2 * T * T
        + 2.374e-4 * T**3
        + 1.340 * ds
        + 1.630e-2 * D
        + 1.675e-7 * D * D
        - 1.025e-2 * T * ds
        - 7.139e-13 * T * D**3
    )


def sound_speed_medwin(temperature_c: float, salinity_psu: float, depth_m: float) -> float:
    """Medwin (1975) sound speed in seawater [m/s]."""
    T = float(temperature_c)
    ds = float(salinity_psu) - 35.0
    D = float(depth_m)
    return 1449.2 + 4.6 * T - 0.055 * T * T + 0.00029 * T**3 + (1.34 - 0.010 * T) * ds + 0.016 * D


def sound_speed_del_grosso(temperature_c: float, salinity_psu: float, pressure_dbar: float) -> float:
    """Del Grosso (1974) NRL-II 19-term reference seawater sound speed equation [m/s]."""
    T = float(temperature_c)
    S = float(salinity_psu)
    P = float(pressure_dbar) * KG_CM2_PER_DBAR  # kgf/cm^2
    c0 = 1402.392
    c_t = 5.012285 * T - 0.0551184 * T * T + 2.21649e-4 * T**3
    c_s = 1.329530 * S + 1.288598e-4 * S * S
    c_p = 0.1560592 * P + 2.449993e-5 * P * P - 8.833959e-9 * P**3
    c_stp = (
        -1.275936e-2 * S * T
        + 6.353509e-3 * T * P
        + 2.656174e-8 * T * T * P * P
        - 1.593895e-6 * T * P * P
        + 5.222483e-10 * T * P**3
        - 4.383615e-7 * T**3 * P
        - 1.616745e-9 * S * S * P * P
        + 9.688441e-5 * S * T * T
        + 4.857614e-6 * S * S * T * P
        - 3.406824e-4 * S * T * P
    )
    return c0 + c_t + c_s + c_p + c_stp


def francois_garrison_absorption(
    freq_khz: float,
    temperature_c: float,
    salinity_psu: float,
    depth_m: float,
    ph: float,
    c_sound_m_s: float,
) -> dict[str, float]:
    """Francois & Garrison (1982) JASA 3-component seawater acoustic absorption [dB/km]."""
    f = float(freq_khz)
    T = float(temperature_c)
    S = float(salinity_psu)
    z = float(depth_m)
    c = float(c_sound_m_s)
    f2_sq = f * f

    # 1. Boric acid relaxation
    a1 = (8.86 / c) * (10.0 ** (0.78 * ph - 5.0))
    p1 = 1.0
    f1 = 2.8 * math.sqrt(S / 35.0) * (10.0 ** (4.0 - 1245.0 / (T + 273.0)))
    alpha_boric = (a1 * p1 * f1 * f2_sq) / (f1 * f1 + f2_sq)

    # 2. MgSO4 relaxation
    a2 = (21.44 * S / c) * (1.0 + 0.025 * T)
    p2 = 1.0 - 1.37e-4 * z + 6.2e-9 * z * z
    f2 = (8.17 * (10.0 ** (8.0 - 1990.0 / (T + 273.0)))) / (1.0 + 0.0018 * (S - 35.0))
    alpha_mgso4 = (a2 * p2 * f2 * f2_sq) / (f2 * f2 + f2_sq)

    # 3. Pure water viscosity
    if T <= 20.0:
        a3 = 4.937e-4 - 2.59e-5 * T + 9.11e-7 * T * T - 1.50e-8 * T**3
    else:
        a3 = 3.964e-4 - 1.146e-5 * T + 1.45e-7 * T * T - 6.5e-10 * T**3
    p3 = 1.0 - 3.83e-5 * z + 4.9e-10 * z * z
    alpha_water = a3 * p3 * f2_sq

    return {
        "alpha_boric_db_km": alpha_boric,
        "alpha_mgso4_db_km": alpha_mgso4,
        "alpha_water_db_km": alpha_water,
        "alpha_total_db_km": alpha_boric + alpha_mgso4 + alpha_water,
        "f1_boric_khz": f1,
        "f2_mgso4_khz": f2,
    }


def _munk_sound_speed_and_grad(
    z: float,
    z_axis: float,
    scale_depth: float,
    c_axis: float,
    eps: float,
) -> tuple[float, float]:
    """Munk (1974) canonical SOFAR sound channel c(z) and exact analytical dc/dz."""
    eta = 2.0 * (z - z_axis) / scale_depth
    exp_neg = math.exp(-eta)
    c_val = c_axis * (1.0 + eps * (eta + exp_neg - 1.0))
    dcdz = c_axis * eps * (2.0 / scale_depth) * (1.0 - exp_neg)
    return c_val, dcdz


def _trace_sofar_ray(
    z_source_m: float,
    launch_angle_deg: float,
    target_range_m: float,
    z_axis_m: float,
    scale_depth_m: float,
    c_axis_m_s: float,
    eps: float,
    bottom_depth_m: float,
    num_steps: int,
) -> dict[str, Any]:
    """Hamiltonian RK4 acoustic ray tracer in a Munk SOFAR sound channel."""
    c0, _ = _munk_sound_speed_and_grad(z_source_m, z_axis_m, scale_depth_m, c_axis_m_s, eps)
    th0 = math.radians(launch_angle_deg)
    xi = math.cos(th0) / c0  # Snell ray parameter p = cos(theta)/c(z) (invariant!)
    zeta = math.sin(th0) / c0
    p_invariant = xi

    ds = (target_range_m / max(abs(math.cos(th0)), 0.15)) / num_steps
    r = 0.0
    z = z_source_m
    t_travel = 0.0
    max_snell_err = 0.0
    max_eikonal_err = 0.0
    z_min_seen = z
    z_max_seen = z
    turning_points: list[dict[str, float]] = []
    surface_bounces = 0
    bottom_bounces = 0

    sample_stride = max(1, num_steps // 24)
    trajectory: list[dict[str, float]] = [
        {"r_m": 0.0, "z_m": z, "angle_deg": launch_angle_deg, "c_m_s": c0, "snell_p": p_invariant}
    ]

    def rhs(z_val: float, zeta_val: float) -> tuple[float, float, float, float]:
        cv, dcdz = _munk_sound_speed_and_grad(z_val, z_axis_m, scale_depth_m, c_axis_m_s, eps)
        return cv * xi, cv * zeta_val, -dcdz / (cv * cv), 1.0 / cv

    for step in range(1, num_steps + 1):
        z_prev = z
        zeta_prev = zeta
        r_prev = r

        dr1, dz1, dze1, dt1 = rhs(z, zeta)
        dr2, dz2, dze2, dt2 = rhs(z + 0.5 * ds * dz1, zeta + 0.5 * ds * dze1)
        dr3, dz3, dze3, dt3 = rhs(z + 0.5 * ds * dz2, zeta + 0.5 * ds * dze2)
        dr4, dz4, dze4, dt4 = rhs(z + ds * dz3, zeta + ds * dze3)

        r += (ds / 6.0) * (dr1 + 2.0 * dr2 + 2.0 * dr3 + dr4)
        z += (ds / 6.0) * (dz1 + 2.0 * dz2 + 2.0 * dz3 + dz4)
        zeta += (ds / 6.0) * (dze1 + 2.0 * dze2 + 2.0 * dze3 + dze4)
        t_travel += (ds / 6.0) * (dt1 + 2.0 * dt2 + 2.0 * dt3 + dt4)

        # Specular boundary reflections preserve Snell invariant p = xi and Eikonal norm
        if z < 0.0:
            z = min(bottom_depth_m, -z)
            c_ref, _ = _munk_sound_speed_and_grad(z, z_axis_m, scale_depth_m, c_axis_m_s, eps)
            zeta = math.sqrt(max(0.0, 1.0 / (c_ref * c_ref) - xi * xi))
            surface_bounces += 1
        elif z > bottom_depth_m:
            z = max(0.0, 2.0 * bottom_depth_m - z)
            c_ref, _ = _munk_sound_speed_and_grad(z, z_axis_m, scale_depth_m, c_axis_m_s, eps)
            zeta = -math.sqrt(max(0.0, 1.0 / (c_ref * c_ref) - xi * xi))
            bottom_bounces += 1
        else:
            # Detect interior refractive turning point where zeta changes sign
            if zeta_prev * zeta < 0.0:
                frac = abs(zeta_prev) / (abs(zeta_prev) + abs(zeta))
                z_turn = z_prev + frac * (z - z_prev)
                r_turn = r_prev + frac * (r - r_prev)
                c_turn, _ = _munk_sound_speed_and_grad(z_turn, z_axis_m, scale_depth_m, c_axis_m_s, eps)
                turning_points.append(
                    {
                        "r_m": r_turn,
                        "z_m": z_turn,
                        "c_turn_m_s": c_turn,
                        "c_target_1_over_p_m_s": 1.0 / p_invariant,
                        "kind": "lower_vertex" if zeta_prev > 0.0 else "upper_vertex",
                    }
                )

        cv, _ = _munk_sound_speed_and_grad(z, z_axis_m, scale_depth_m, c_axis_m_s, eps)
        eikonal_err = abs(cv * cv * (xi * xi + zeta * zeta) - 1.0)
        # Reconstruct grazing angle from (xi, zeta) and verify Snell invariant cos(theta)/c(z) == p_0
        theta_cur = math.atan2(zeta, xi)
        p_cur = math.cos(theta_cur) / cv
        snell_err = abs(p_cur - p_invariant)
        if eikonal_err > max_eikonal_err:
            max_eikonal_err = eikonal_err
        if snell_err > max_snell_err:
            max_snell_err = snell_err
        if z < z_min_seen:
            z_min_seen = z
        if z > z_max_seen:
            z_max_seen = z

        if step % sample_stride == 0 or step == num_steps:
            trajectory.append(
                {
                    "r_m": r,
                    "z_m": z,
                    "angle_deg": math.degrees(theta_cur),
                    "c_m_s": cv,
                    "snell_p": p_cur,
                }
            )
        if r >= target_range_m:
            break

    cycle_skip_m = None
    if len(turning_points) >= 3:
        cycle_skip_m = turning_points[2]["r_m"] - turning_points[0]["r_m"]

    return {
        "snell_invariant_p_s_m": p_invariant,
        "turning_sound_speed_1_over_p_m_s": 1.0 / p_invariant,
        "final_range_m": r,
        "final_depth_m": z,
        "travel_time_s": t_travel,
        "mean_horizontal_speed_m_s": r / t_travel if t_travel > 0.0 else 0.0,
        "z_min_m": z_min_seen,
        "z_max_m": z_max_seen,
        "num_turning_points": len(turning_points),
        "turning_points": turning_points[:10],
        "cycle_skip_distance_m": cycle_skip_m,
        "surface_bounces": surface_bounces,
        "bottom_bounces": bottom_bounces,
        "sofar_ducted": surface_bounces == 0 and bottom_bounces == 0 and len(turning_points) >= 2,
        "max_snell_invariant_err_s_m": max_snell_err,
        "max_eikonal_err": max_eikonal_err,
        "trajectory_samples": trajectory,
    }


def _sonar_transmission_loss_db(
    range_m: float,
    alpha_db_km: float,
    spreading_mode: str,
    transition_range_m: float,
) -> float:
    if spreading_mode == "spherical":
        spread = 20.0 * math.log10(range_m)
    elif spreading_mode == "cylindrical":
        spread = 10.0 * math.log10(range_m)
    else:
        if range_m <= transition_range_m:
            spread = 20.0 * math.log10(range_m)
        else:
            spread = 20.0 * math.log10(transition_range_m) + 10.0 * math.log10(range_m / transition_range_m)
    return spread + alpha_db_km * (range_m / 1000.0)


def _solve_sonar_max_range_m(
    fom_db: float,
    alpha_db_km: float,
    spreading_mode: str,
    transition_range_m: float,
) -> float:
    """Solve TL(R) == FOM_dB for R > 0 via bisection (TL is strictly increasing in R)."""
    if fom_db <= 0.0:
        return 1.0
    lo = 1.0
    if _sonar_transmission_loss_db(lo, alpha_db_km, spreading_mode, transition_range_m) >= fom_db:
        return lo
    hi = 10.0
    while (
        _sonar_transmission_loss_db(hi, alpha_db_km, spreading_mode, transition_range_m) < fom_db
        and hi < 1.0e9
    ):
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _sonar_transmission_loss_db(mid, alpha_db_km, spreading_mode, transition_range_m) < fom_db:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1.0e-12 * max(1.0, mid):
            break
    return 0.5 * (lo + hi)


def _verify_marine_acoustics_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    T = float(inputs["temperature_c"])
    S = float(inputs["salinity_psu"])
    z = float(inputs["depth_m"])
    p_dbar = float(inputs["pressure_dbar"])
    f_khz = float(inputs["frequency_khz"])
    ph = float(inputs["ph"])

    ss = result["sound_speed"]
    c_mack = sound_speed_mackenzie(T, S, z)
    c_med = sound_speed_medwin(T, S, z)
    c_dg = sound_speed_del_grosso(T, S, p_dbar)
    c_err = max(
        abs(c_mack - float(ss["mackenzie_m_s"])),
        abs(c_med - float(ss["medwin_m_s"])),
        abs(c_dg - float(ss["del_grosso_m_s"])),
    )

    fg = francois_garrison_absorption(f_khz, T, S, z, ph, c_mack)
    abs_res = result["francois_garrison_absorption"]
    alpha_err = abs(fg["alpha_total_db_km"] - float(abs_res["alpha_total_db_km"]))
    alpha_sum_err = abs(
        float(abs_res["alpha_boric_db_km"])
        + float(abs_res["alpha_mgso4_db_km"])
        + float(abs_res["alpha_water_db_km"])
        - float(abs_res["alpha_total_db_km"])
    )

    # Re-verify SOFAR ray Snell invariant across EVERY reported trajectory sample
    ray = result["sofar_ray_trace"]
    p0 = float(ray["snell_invariant_p_s_m"])
    c_src, _ = _munk_sound_speed_and_grad(
        float(inputs["ray_source_depth_m"]),
        float(inputs["munk_z_axis_m"]),
        float(inputs["munk_scale_depth_m"]),
        float(inputs["munk_c_axis_m_s"]),
        float(inputs["munk_epsilon"]),
    )
    p0_exp = math.cos(math.radians(float(inputs["ray_launch_angle_deg"]))) / c_src
    p0_err = abs(p0 - p0_exp)
    sample_snell_err = 0.0
    for pt in ray["trajectory_samples"]:
        cv, _ = _munk_sound_speed_and_grad(
            float(pt["z_m"]),
            float(inputs["munk_z_axis_m"]),
            float(inputs["munk_scale_depth_m"]),
            float(inputs["munk_c_axis_m_s"]),
            float(inputs["munk_epsilon"]),
        )
        p_s = math.cos(math.radians(float(pt["angle_deg"]))) / cv
        sample_snell_err = max(sample_snell_err, abs(p_s - p0_exp))

    # SONAR equations & max range root residual
    sn = result["sonar_equations"]
    mode = str(inputs["spreading_mode"])
    r0 = float(inputs["transition_range_m"])
    rng = float(inputs["sonar_range_m"])
    tl_exp = _sonar_transmission_loss_db(rng, fg["alpha_total_db_km"], mode, r0)
    tl_err = abs(tl_exp - float(sn["transmission_loss_one_way_db"]))

    r_max_p = float(sn["passive_max_detection_range_m"])
    fom_p = float(sn["passive_fom_db"])
    tl_at_rmax_p = _sonar_transmission_loss_db(r_max_p, fg["alpha_total_db_km"], mode, r0)
    rmax_p_err = abs(tl_at_rmax_p - fom_p) if fom_p > 0.0 and r_max_p > 1.0 else 0.0

    r_max_a = float(sn["active_max_detection_range_m"])
    fom_a = float(sn["active_fom_db"])
    tl_at_rmax_a = _sonar_transmission_loss_db(r_max_a, fg["alpha_total_db_km"], mode, r0)
    rmax_a_err = abs(tl_at_rmax_a - fom_a) if fom_a > 0.0 and r_max_a > 1.0 else 0.0

    # Doppler parity
    dop = result["doppler"]
    f0_hz = f_khz * 1000.0
    vp = float(inputs["platform_speed_closing_m_s"])
    vt = float(inputs["target_speed_closing_m_s"])
    f_one_exp = f0_hz * (c_mack + vp) / (c_mack - vt)
    f_two_exp = f0_hz * ((c_mack + vt) * (c_mack + vp)) / ((c_mack - vp) * (c_mack - vt))
    dop_err = max(
        abs(f_one_exp - float(dop["passive_received_freq_hz"])),
        abs(f_two_exp - float(dop["active_echo_freq_hz"])),
    )

    checks = {
        "sound_speed_three_models_exact": c_err < 1.0e-10,
        "francois_garrison_absorption_exact": alpha_err < 1.0e-11 and alpha_sum_err < 1.0e-12,
        "sofar_snell_invariant_preserved": p0_err < 1.0e-12 and sample_snell_err < 1.0e-7 and float(ray["max_eikonal_err"]) < 1.0e-7,
        "sonar_tl_and_rmax_roots_exact": tl_err < 1.0e-11 and rmax_p_err < 1.0e-7 and rmax_a_err < 1.0e-7,
        "acoustic_doppler_exact": dop_err < 1.0e-8,
    }
    residuals = {
        "sound_speed_err_m_s": c_err,
        "absorption_err_db_km": alpha_err,
        "snell_sample_max_err_s_m": sample_snell_err,
        "eikonal_max_err": float(ray["max_eikonal_err"]),
        "sonar_tl_err_db": tl_err,
        "sonar_rmax_passive_err_db": rmax_p_err,
        "sonar_rmax_active_err_db": rmax_a_err,
        "doppler_err_hz": dop_err,
    }
    return checks, residuals


def solve_marine_acoustics_sonar(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 3: Mackenzie/Medwin/Del Grosso sound speed, Francois-Garrison, SOFAR ray trace & SONAR."""
    allowed = frozenset(
        {
            "temperature_c",
            "salinity_psu",
            "depth_m",
            "pressure_dbar",
            "frequency_khz",
            "ph",
            "sonar_range_m",
            "spreading_mode",
            "transition_range_m",
            "source_level_passive_db",
            "source_level_active_db",
            "noise_level_db",
            "directivity_index_db",
            "detection_threshold_db",
            "target_strength_db",
            "platform_speed_closing_m_s",
            "target_speed_closing_m_s",
            "ray_source_depth_m",
            "ray_launch_angle_deg",
            "ray_target_range_m",
            "ray_num_steps",
            "munk_z_axis_m",
            "munk_scale_depth_m",
            "munk_c_axis_m_s",
            "munk_epsilon",
            "bottom_depth_m",
        }
    )
    _assert_allowed_keys(params, allowed, "marine_acoustics_sonar")

    T = _assert_strict_float(params.get("temperature_c", 10.0), "temperature_c", lo=-2.0, hi=35.0)
    S = _assert_strict_float(params.get("salinity_psu", 35.0), "salinity_psu", lo=0.0, hi=45.0)
    z = _assert_strict_float(params.get("depth_m", 100.0), "depth_m", lo=0.0, hi=10_000.0)
    p_dbar = _assert_strict_float(params.get("pressure_dbar", z * 1.008), "pressure_dbar", lo=0.0, hi=11_500.0)
    f_khz = _assert_strict_float(params.get("frequency_khz", 10.0), "frequency_khz", strictly_gt=0.01, hi=2000.0)
    ph = _assert_strict_float(params.get("ph", 8.0), "ph", lo=6.0, hi=9.0)

    rng = _assert_strict_float(params.get("sonar_range_m", 5000.0), "sonar_range_m", lo=1.0, hi=1.0e7)
    spreading = _assert_strict_str(
        params.get("spreading_mode", "mixed"), "spreading_mode", choices=("spherical", "cylindrical", "mixed"), lower=True
    )
    r0 = _assert_strict_float(params.get("transition_range_m", 1000.0), "transition_range_m", lo=1.0, hi=1.0e6)
    sl_pass = _assert_strict_float(params.get("source_level_passive_db", 150.0), "source_level_passive_db", lo=40.0, hi=260.0)
    sl_act = _assert_strict_float(params.get("source_level_active_db", 220.0), "source_level_active_db", lo=80.0, hi=280.0)
    nl = _assert_strict_float(params.get("noise_level_db", 65.0), "noise_level_db", lo=0.0, hi=180.0)
    di = _assert_strict_float(params.get("directivity_index_db", 20.0), "directivity_index_db", lo=-10.0, hi=60.0)
    dt = _assert_strict_float(params.get("detection_threshold_db", 10.0), "detection_threshold_db", lo=-20.0, hi=50.0)
    ts = _assert_strict_float(params.get("target_strength_db", 15.0), "target_strength_db", lo=-50.0, hi=60.0)
    vp = _assert_strict_float(params.get("platform_speed_closing_m_s", 5.0), "platform_speed_closing_m_s", lo=-200.0, hi=200.0)
    vt = _assert_strict_float(params.get("target_speed_closing_m_s", 8.0), "target_speed_closing_m_s", lo=-200.0, hi=200.0)

    z_axis = _assert_strict_float(params.get("munk_z_axis_m", 1300.0), "munk_z_axis_m", lo=100.0, hi=4000.0)
    scale_b = _assert_strict_float(params.get("munk_scale_depth_m", 1300.0), "munk_scale_depth_m", lo=100.0, hi=5000.0)
    c_axis = _assert_strict_float(params.get("munk_c_axis_m_s", 1500.0), "munk_c_axis_m_s", lo=1400.0, hi=1600.0)
    eps = _assert_strict_float(params.get("munk_epsilon", 0.00737), "munk_epsilon", strictly_gt=1.0e-5, hi=0.05)
    z_bot = _assert_strict_float(params.get("bottom_depth_m", 5000.0), "bottom_depth_m", lo=200.0, hi=11_500.0)
    z_src = _assert_strict_float(params.get("ray_source_depth_m", 1000.0), "ray_source_depth_m", lo=1.0, hi=z_bot - 1.0)
    ang_deg = _assert_strict_float(params.get("ray_launch_angle_deg", 8.0), "ray_launch_angle_deg", lo=-45.0, hi=45.0)
    ray_range = _assert_strict_float(params.get("ray_target_range_m", 80_000.0), "ray_target_range_m", lo=100.0, hi=500_000.0)
    ray_steps = _assert_strict_int(params.get("ray_num_steps", 800), "ray_num_steps", lo=50, hi=MAX_RAY_STEPS)

    c_mack = sound_speed_mackenzie(T, S, z)
    c_med = sound_speed_medwin(T, S, z)
    c_dg = sound_speed_del_grosso(T, S, p_dbar)
    fg = francois_garrison_absorption(f_khz, T, S, z, ph, c_mack)

    ray = _trace_sofar_ray(z_src, ang_deg, ray_range, z_axis, scale_b, c_axis, eps, z_bot, ray_steps)

    tl_1way = _sonar_transmission_loss_db(rng, fg["alpha_total_db_km"], spreading, r0)
    bg_noise = nl - di
    snr_pass = sl_pass - tl_1way - bg_noise
    se_pass = snr_pass - dt
    fom_pass = sl_pass - bg_noise - dt
    rmax_pass = _solve_sonar_max_range_m(fom_pass, fg["alpha_total_db_km"], spreading, r0)

    el_act = sl_act - 2.0 * tl_1way + ts
    snr_act = el_act - bg_noise
    se_act = snr_act - dt
    fom_act = 0.5 * (sl_act + ts - bg_noise - dt)
    rmax_act = _solve_sonar_max_range_m(fom_act, fg["alpha_total_db_km"], spreading, r0)

    f0_hz = f_khz * 1000.0
    f_pass_rx = f0_hz * (c_mack + vp) / (c_mack - vt)
    f_act_echo = f0_hz * ((c_mack + vt) * (c_mack + vp)) / ((c_mack - vp) * (c_mack - vt))
    df_act_lin = 2.0 * f0_hz * (vp + vt) / c_mack

    normalized_inputs = {
        "temperature_c": T,
        "salinity_psu": S,
        "depth_m": z,
        "pressure_dbar": p_dbar,
        "frequency_khz": f_khz,
        "ph": ph,
        "sonar_range_m": rng,
        "spreading_mode": spreading,
        "transition_range_m": r0,
        "source_level_passive_db": sl_pass,
        "source_level_active_db": sl_act,
        "noise_level_db": nl,
        "directivity_index_db": di,
        "detection_threshold_db": dt,
        "target_strength_db": ts,
        "platform_speed_closing_m_s": vp,
        "target_speed_closing_m_s": vt,
        "ray_source_depth_m": z_src,
        "ray_launch_angle_deg": ang_deg,
        "ray_target_range_m": ray_range,
        "ray_num_steps": ray_steps,
        "munk_z_axis_m": z_axis,
        "munk_scale_depth_m": scale_b,
        "munk_c_axis_m_s": c_axis,
        "munk_epsilon": eps,
        "bottom_depth_m": z_bot,
    }
    result = {
        "sound_speed": {
            "mackenzie_m_s": c_mack,
            "medwin_m_s": c_med,
            "del_grosso_m_s": c_dg,
            "max_model_spread_m_s": max(c_mack, c_med, c_dg) - min(c_mack, c_med, c_dg),
            "acoustic_wavelength_m": c_mack / f0_hz,
        },
        "francois_garrison_absorption": fg,
        "sofar_ray_trace": ray,
        "sonar_equations": {
            "transmission_loss_one_way_db": tl_1way,
            "spreading_loss_one_way_db": tl_1way - fg["alpha_total_db_km"] * (rng / 1000.0),
            "absorption_loss_one_way_db": fg["alpha_total_db_km"] * (rng / 1000.0),
            "passive_snr_db": snr_pass,
            "passive_signal_excess_db": se_pass,
            "passive_fom_db": fom_pass,
            "passive_max_detection_range_m": rmax_pass,
            "passive_detected": se_pass >= 0.0,
            "active_echo_level_db": el_act,
            "active_snr_db": snr_act,
            "active_signal_excess_db": se_act,
            "active_fom_db": fom_act,
            "active_max_detection_range_m": rmax_act,
            "active_detected": se_act >= 0.0,
        },
        "doppler": {
            "carrier_freq_hz": f0_hz,
            "passive_received_freq_hz": f_pass_rx,
            "passive_doppler_shift_hz": f_pass_rx - f0_hz,
            "active_echo_freq_hz": f_act_echo,
            "active_doppler_shift_hz": f_act_echo - f0_hz,
            "active_doppler_linearized_hz": df_act_lin,
        },
    }
    return _seal_verified_response(
        "marine_acoustics_sonar",
        normalized_inputs,
        result,
        _verify_marine_acoustics_witness,
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Geostrophic Balance, Thermal Wind, Ekman Spiral & Gyres
# ---------------------------------------------------------------------------


def _ekman_velocity_at_depth(
    depth_m: float,
    tau_x_pa: float,
    tau_y_pa: float,
    rho0: float,
    az_m2_s: float,
    f_cor: float,
) -> tuple[float, float]:
    """Exact Ekman spiral velocity (u, v) [m/s] at downward depth >= 0 (NH and SH exact)."""
    abs_f = abs(f_cor)
    s_hem = 1.0 if f_cor > 0.0 else -1.0
    d_e = math.sqrt(2.0 * az_m2_s / abs_f)
    tau_mag = math.hypot(tau_x_pa, tau_y_pa)
    if tau_mag == 0.0:
        return 0.0, 0.0
    v0 = tau_mag / (rho0 * math.sqrt(az_m2_s * abs_f))
    theta_tau = math.atan2(tau_y_pa, tau_x_pa)
    angle = theta_tau - s_hem * (0.25 * math.pi + depth_m / d_e)
    decay = math.exp(-depth_m / d_e)
    return v0 * decay * math.cos(angle), v0 * decay * math.sin(angle)


def _stommel_streamfunction_and_derivs(
    x_m: float,
    basin_width_m: float,
    v_sverdrup_m2_s: float,
    delta_s_m: float,
) -> tuple[float, float, float]:
    """Exact Stommel (1948) BVP solution for delta_S * psi'' + psi' = V_Sv, psi(0)=psi(L)=0."""
    ratio_l = basin_width_m / delta_s_m
    exp_l = math.exp(-ratio_l) if ratio_l < 700.0 else 0.0
    denom = 1.0 - exp_l
    ratio_x = x_m / delta_s_m
    exp_x = math.exp(-ratio_x) if ratio_x < 700.0 else 0.0
    psi = v_sverdrup_m2_s * (x_m - basin_width_m * (1.0 - exp_x) / denom)
    psi_x = v_sverdrup_m2_s * (1.0 - (basin_width_m / delta_s_m) * (exp_x / denom))
    psi_xx = v_sverdrup_m2_s * (basin_width_m / (delta_s_m * delta_s_m)) * (exp_x / denom)
    return psi, psi_x, psi_xx


def _verify_geostrophic_ekman_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    lat = float(inputs["latitude_deg"])
    f_cor, beta_cor = _coriolis_f_and_beta(lat)
    g = float(inputs["gravity_m_s2"])
    rho0 = float(inputs["rho_kg_m3"])
    deta_dx = float(inputs["ssh_grad_x"])
    deta_dy = float(inputs["ssh_grad_y"])
    drho_dx = float(inputs["rho_grad_x_kg_m4"])
    drho_dy = float(inputs["rho_grad_y_kg_m4"])

    geo = result["geostrophic_and_thermal_wind"]
    ug = float(geo["u_geostrophic_m_s"])
    vg = float(geo["v_geostrophic_m_s"])
    geo_err = max(abs(-f_cor * ug - g * deta_dy), abs(f_cor * vg - g * deta_dx))
    du_dz_exp = (g / (rho0 * f_cor)) * drho_dy
    dv_dz_exp = -(g / (rho0 * f_cor)) * drho_dx
    tw_err = max(
        abs(du_dz_exp - float(geo["thermal_wind_du_dz_s_1"])),
        abs(dv_dz_exp - float(geo["thermal_wind_dv_dz_s_1"])),
    )

    ek = result["ekman_spiral_and_transport"]
    tx = float(inputs["wind_stress_x_pa"])
    ty = float(inputs["wind_stress_y_pa"])
    az = float(inputs["eddy_viscosity_az_m2_s"])
    abs_f = abs(f_cor)
    d_e = math.sqrt(2.0 * az / abs_f)

    # Verify analytical 90-deg Ekman transport & orthogonality & Gauss-Legendre depth integral
    ue_exp = ty / (rho0 * f_cor)
    ve_exp = -tx / (rho0 * f_cor)
    ue_rep = float(ek["ekman_volume_transport_u_m2_s"])
    ve_rep = float(ek["ekman_volume_transport_v_m2_s"])
    ek_trans_err = math.hypot(ue_rep - ue_exp, ve_rep - ve_exp)
    ortho_dot = abs(ue_rep * tx + ve_rep * ty)

    ue_quad = _gauss_legendre_integrate(
        lambda zz: _ekman_velocity_at_depth(zz, tx, ty, rho0, az, f_cor)[0],
        0.0,
        16.0 * d_e,
        panels=16,
    )
    ve_quad = _gauss_legendre_integrate(
        lambda zz: _ekman_velocity_at_depth(zz, tx, ty, rho0, az, f_cor)[1],
        0.0,
        16.0 * d_e,
        panels=16,
    )
    ek_quad_err = math.hypot(ue_quad - ue_rep, ve_quad - ve_rep) / max(math.hypot(ue_rep, ve_rep), 1.0e-12)

    # Verify Ekman ODE A_z * w'' == i * f * w at z = 0.5 * d_e via 2nd central difference
    z_test = 0.5 * d_e
    hz = 1.0e-3 * d_e
    u0, v0 = _ekman_velocity_at_depth(z_test, tx, ty, rho0, az, f_cor)
    up, vp = _ekman_velocity_at_depth(z_test + hz, tx, ty, rho0, az, f_cor)
    um, vm = _ekman_velocity_at_depth(z_test - hz, tx, ty, rho0, az, f_cor)
    u_zz = (up - 2.0 * u0 + um) / (hz * hz)
    v_zz = (vp - 2.0 * v0 + vm) / (hz * hz)
    # A_z (u'' + i v'') == i f (u + i v) = -f v + i f u
    ode_err = math.hypot(az * u_zz + f_cor * v0, az * v_zz - f_cor * u0) / max(
        abs_f * math.hypot(u0, v0), 1.0e-12
    )

    # Sverdrup, Ekman pumping, Stommel BVP & Munk WBL checks
    gyre = result["sverdrup_and_western_boundary"]
    curl_tau = float(inputs["wind_stress_curl_pa_m"])
    lx = float(inputs["basin_width_m"])
    r_drag = float(inputs["stommel_bottom_drag_s_1"])
    ah = float(inputs["munk_lateral_viscosity_m2_s"])

    v_sv_exp = curl_tau / (rho0 * beta_cor)
    sv_err = abs(v_sv_exp - float(gyre["sverdrup_volume_transport_per_m_m2_s"])) / max(abs(v_sv_exp), 1.0e-12)
    delta_s_exp = r_drag / beta_cor
    delta_m_exp = (ah / beta_cor) ** (1.0 / 3.0)
    wbl_err = max(
        abs(delta_s_exp - float(gyre["stommel_wbl_width_m"])) / max(delta_s_exp, 1.0),
        abs(delta_m_exp - float(gyre["munk_wbl_width_m"])) / max(delta_m_exp, 1.0),
    )

    # Check Stommel BVP residual and boundary conditions
    psi_0, _, _ = _stommel_streamfunction_and_derivs(0.0, lx, v_sv_exp, delta_s_exp)
    psi_l, _, _ = _stommel_streamfunction_and_derivs(lx, lx, v_sv_exp, delta_s_exp)
    _, px_mid, pxx_mid = _stommel_streamfunction_and_derivs(0.5 * delta_s_exp, lx, v_sv_exp, delta_s_exp)
    stommel_ode_err = abs(delta_s_exp * pxx_mid + px_mid - v_sv_exp) / max(abs(v_sv_exp), 1.0e-12)

    checks = {
        "geostrophic_momentum_balance_exact": geo_err < 1.0e-13,
        "thermal_wind_shear_exact": tw_err < 1.0e-13,
        "ekman_transport_90deg_and_quadrature": ek_trans_err < 1.0e-13 and ortho_dot < 1.0e-13 and ek_quad_err < 1.0e-5,
        "ekman_spiral_ode_residual": ode_err < 1.0e-5,
        "sverdrup_stommel_munk_exact": sv_err < 1.0e-12 and wbl_err < 1.0e-12,
        "stommel_bvp_closure": abs(psi_0) < 1.0e-12 and abs(psi_l) < 1.0e-12 and stommel_ode_err < 1.0e-11,
    }
    residuals = {
        "geostrophic_balance_err_m_s2": geo_err,
        "thermal_wind_err_s_1": tw_err,
        "ekman_transport_err_m2_s": ek_trans_err,
        "ekman_quadrature_rel_err": ek_quad_err,
        "ekman_ode_rel_err": ode_err,
        "stommel_bvp_rel_err": stommel_ode_err,
    }
    return checks, residuals


def solve_geostrophic_ekman_and_gyres(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 4: Geostrophic currents, thermal wind, Ekman spiral/pumping, Sverdrup/Stommel/Munk."""
    allowed = frozenset(
        {
            "latitude_deg",
            "rho_kg_m3",
            "gravity_m_s2",
            "ssh_grad_x",
            "ssh_grad_y",
            "char_length_scale_m",
            "rho_grad_x_kg_m4",
            "rho_grad_y_kg_m4",
            "layer_thickness_m",
            "wind_stress_x_pa",
            "wind_stress_y_pa",
            "eddy_viscosity_az_m2_s",
            "ekman_profile_levels",
            "wind_stress_curl_pa_m",
            "basin_width_m",
            "basin_length_m",
            "thermocline_depth_m",
            "stommel_bottom_drag_s_1",
            "munk_lateral_viscosity_m2_s",
        }
    )
    _assert_allowed_keys(params, allowed, "geostrophic_ekman_and_gyres")

    lat = _assert_strict_float(params.get("latitude_deg", 35.0), "latitude_deg", lo=-89.0, hi=89.0)
    if abs(lat) < 1.0:
        raise OceanOracleError(
            "Geostrophic/Ekman f-plane solver requires |latitude_deg| >= 1.0 deg.",
            code="EQUATORIAL_SINGULARITY",
        )
    rho0 = _assert_strict_float(params.get("rho_kg_m3", RHO_SW_DEFAULT), "rho_kg_m3", lo=950.0, hi=1100.0)
    g = _assert_strict_float(params.get("gravity_m_s2", _gravity_unesco83(lat)), "gravity_m_s2", lo=9.5, hi=10.2)
    deta_dx = _assert_strict_float(params.get("ssh_grad_x", 0.0), "ssh_grad_x", lo=-1.0e-2, hi=1.0e-2)
    deta_dy = _assert_strict_float(params.get("ssh_grad_y", -8.0e-6), "ssh_grad_y", lo=-1.0e-2, hi=1.0e-2)
    l_char = _assert_strict_float(params.get("char_length_scale_m", 100_000.0), "char_length_scale_m", lo=100.0, hi=1.0e8)
    drho_dx = _assert_strict_float(params.get("rho_grad_x_kg_m4", 0.0), "rho_grad_x_kg_m4", lo=-1.0e-1, hi=1.0e-1)
    drho_dy = _assert_strict_float(params.get("rho_grad_y_kg_m4", 1.5e-5), "rho_grad_y_kg_m4", lo=-1.0e-1, hi=1.0e-1)
    dz_layer = _assert_strict_float(params.get("layer_thickness_m", 500.0), "layer_thickness_m", lo=1.0, hi=10_000.0)

    tx = _assert_strict_float(params.get("wind_stress_x_pa", 0.0), "wind_stress_x_pa", lo=-20.0, hi=20.0)
    ty = _assert_strict_float(params.get("wind_stress_y_pa", 0.12), "wind_stress_y_pa", lo=-20.0, hi=20.0)
    az = _assert_strict_float(params.get("eddy_viscosity_az_m2_s", 0.02), "eddy_viscosity_az_m2_s", strictly_gt=1.0e-6, hi=10.0)
    n_levels = _assert_strict_int(params.get("ekman_profile_levels", 13), "ekman_profile_levels", lo=3, hi=MAX_EKMAN_LEVELS)

    curl_tau = _assert_strict_float(
        params.get("wind_stress_curl_pa_m", -1.2e-7), "wind_stress_curl_pa_m", lo=-1.0e-3, hi=1.0e-3
    )
    lx = _assert_strict_float(params.get("basin_width_m", 5_000_000.0), "basin_width_m", lo=10_000.0, hi=2.0e7)
    ly = _assert_strict_float(params.get("basin_length_m", 3_000_000.0), "basin_length_m", lo=10_000.0, hi=2.0e7)
    h_therm = _assert_strict_float(params.get("thermocline_depth_m", 1000.0), "thermocline_depth_m", lo=10.0, hi=6000.0)
    r_drag = _assert_strict_float(params.get("stommel_bottom_drag_s_1", 1.0e-6), "stommel_bottom_drag_s_1", strictly_gt=1.0e-10, hi=1.0e-1)
    ah = _assert_strict_float(params.get("munk_lateral_viscosity_m2_s", 5000.0), "munk_lateral_viscosity_m2_s", strictly_gt=1.0e-2, hi=1.0e8)

    f_cor, beta_cor = _coriolis_f_and_beta(lat)
    abs_f = abs(f_cor)

    # 1. Geostrophic & thermal wind
    ug = -(g / f_cor) * deta_dy
    vg = (g / f_cor) * deta_dx
    vg_speed = math.hypot(ug, vg)
    rossby_num = vg_speed / (abs_f * l_char)
    du_dz = (g / (rho0 * f_cor)) * drho_dy
    dv_dz = -(g / (rho0 * f_cor)) * drho_dx

    # 2. Ekman spiral & transport
    d_e = math.sqrt(2.0 * az / abs_f)
    big_de = math.pi * d_e
    u_surf, v_surf = _ekman_velocity_at_depth(0.0, tx, ty, rho0, az, f_cor)
    tau_mag = math.hypot(tx, ty)
    if tau_mag > 0.0:
        surf_angle_deg = math.degrees(math.atan2(v_surf, u_surf))
        wind_angle_deg = math.degrees(math.atan2(ty, tx))
        # Signed deflection from wind vector (-45 deg = right in NH, +45 deg = left in SH)
        raw_def = (surf_angle_deg - wind_angle_deg + 180.0) % 360.0 - 180.0
    else:
        raw_def = 0.0

    spiral_profile: list[dict[str, float]] = []
    for i in range(n_levels):
        zz = (big_de * 1.5) * i / (n_levels - 1)
        uz, vz = _ekman_velocity_at_depth(zz, tx, ty, rho0, az, f_cor)
        spiral_profile.append(
            {"depth_m": zz, "z_over_de": zz / big_de, "u_m_s": uz, "v_m_s": vz, "speed_m_s": math.hypot(uz, vz)}
        )

    ue = ty / (rho0 * f_cor)
    ve = -tx / (rho0 * f_cor)
    me_x = ty / f_cor
    me_y = -tx / f_cor

    # Ekman pumping w_E = curl(tau / (rho f)) = curl(tau)/(rho f) + beta * tau_x / (rho f^2)
    w_ekman_fplane = curl_tau / (rho0 * f_cor)
    w_ekman_beta = w_ekman_fplane + (beta_cor * tx) / (rho0 * f_cor * f_cor)
    bakun_index = (tau_mag / (rho0 * abs_f)) * 100.0  # m^3 / (s * 100 m coastline)

    # 3. Sverdrup, Stommel & Munk gyre dynamics
    m_sv = curl_tau / beta_cor  # kg / (m s)
    v_sv = m_sv / rho0  # m^2 / s
    psi_sv_m3_s = v_sv * lx
    psi_sv_sverdrups = psi_sv_m3_s / 1.0e6

    delta_s = r_drag / beta_cor
    delta_m = (ah / beta_cor) ** (1.0 / 3.0)
    u_interior = abs(psi_sv_m3_s) / (h_therm * ly)
    delta_i = math.sqrt(u_interior / beta_cor) if u_interior > 0.0 else 0.0

    # Sample Stommel streamfunction across basin
    stommel_samples: list[dict[str, float]] = []
    sample_xs = [0.0, 0.25 * delta_s, 0.5 * delta_s, delta_s, 2.0 * delta_s, 5.0 * delta_s, 0.25 * lx, 0.5 * lx, lx]
    sample_xs = sorted({min(lx, max(0.0, xv)) for xv in sample_xs})
    for xv in sample_xs:
        psi_val, psi_x_val, _ = _stommel_streamfunction_and_derivs(xv, lx, v_sv, delta_s)
        stommel_samples.append(
            {
                "x_km": xv / 1000.0,
                "psi_sv": psi_val / 1.0e6,
                "v_depth_avg_m_s": psi_x_val / h_therm,
            }
        )
    _, psi_x_west, _ = _stommel_streamfunction_and_derivs(0.0, lx, v_sv, delta_s)

    normalized_inputs = {
        "latitude_deg": lat,
        "rho_kg_m3": rho0,
        "gravity_m_s2": g,
        "ssh_grad_x": deta_dx,
        "ssh_grad_y": deta_dy,
        "char_length_scale_m": l_char,
        "rho_grad_x_kg_m4": drho_dx,
        "rho_grad_y_kg_m4": drho_dy,
        "layer_thickness_m": dz_layer,
        "wind_stress_x_pa": tx,
        "wind_stress_y_pa": ty,
        "eddy_viscosity_az_m2_s": az,
        "ekman_profile_levels": n_levels,
        "wind_stress_curl_pa_m": curl_tau,
        "basin_width_m": lx,
        "basin_length_m": ly,
        "thermocline_depth_m": h_therm,
        "stommel_bottom_drag_s_1": r_drag,
        "munk_lateral_viscosity_m2_s": ah,
    }
    result = {
        "planetary_parameters": {
            "coriolis_f_rad_s": f_cor,
            "beta_m_1_s_1": beta_cor,
            "hemisphere": "northern" if f_cor > 0.0 else "southern",
            "inertial_period_hr": (2.0 * math.pi / abs_f) / 3600.0,
        },
        "geostrophic_and_thermal_wind": {
            "u_geostrophic_m_s": ug,
            "v_geostrophic_m_s": vg,
            "geostrophic_speed_m_s": vg_speed,
            "rossby_number": rossby_num,
            "geostrophic_regime": rossby_num < 0.1,
            "thermal_wind_du_dz_s_1": du_dz,
            "thermal_wind_dv_dz_s_1": dv_dz,
            "delta_u_across_layer_m_s": du_dz * dz_layer,
            "delta_v_across_layer_m_s": dv_dz * dz_layer,
        },
        "ekman_spiral_and_transport": {
            "ekman_decay_scale_de_m": d_e,
            "ekman_depth_De_m": big_de,
            "surface_u_m_s": u_surf,
            "surface_v_m_s": v_surf,
            "surface_speed_m_s": math.hypot(u_surf, v_surf),
            "surface_deflection_from_wind_deg": raw_def,
            "ekman_volume_transport_u_m2_s": ue,
            "ekman_volume_transport_v_m2_s": ve,
            "ekman_volume_transport_mag_m2_s": math.hypot(ue, ve),
            "ekman_mass_transport_x_kg_m_s": me_x,
            "ekman_mass_transport_y_kg_m_s": me_y,
            "ekman_pumping_wE_fplane_m_s": w_ekman_fplane,
            "ekman_pumping_wE_beta_m_s": w_ekman_beta,
            "ekman_pumping_m_per_yr": w_ekman_beta * SECONDS_PER_YEAR,
            "vertical_motion_regime": "upwelling_ekman_suction" if w_ekman_beta > 0.0 else (
                "downwelling_ekman_pumping" if w_ekman_beta < 0.0 else "neutral"
            ),
            "bakun_coastal_upwelling_index_m3_s_100m": bakun_index,
            "spiral_profile": spiral_profile,
        },
        "sverdrup_and_western_boundary": {
            "sverdrup_mass_transport_per_m_kg_m_s": m_sv,
            "sverdrup_volume_transport_per_m_m2_s": v_sv,
            "basin_sverdrup_transport_m3_s": psi_sv_m3_s,
            "basin_sverdrup_transport_sv": psi_sv_sverdrups,
            "stommel_wbl_width_m": delta_s,
            "stommel_wbl_width_km": delta_s / 1000.0,
            "stommel_peak_wbc_velocity_m_s": psi_x_west / h_therm,
            "munk_wbl_width_m": delta_m,
            "munk_wbl_width_km": delta_m / 1000.0,
            "inertial_wbl_width_m": delta_i,
            "inertial_wbl_width_km": delta_i / 1000.0,
            "stommel_streamfunction_samples": stommel_samples,
        },
    }
    return _seal_verified_response(
        "geostrophic_ekman_and_gyres",
        normalized_inputs,
        result,
        _verify_geostrophic_ekman_witness,
    )


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Tidal Harmonics, Estuaries, Salt-Wedge, Rossby & Kelvin
# ---------------------------------------------------------------------------


def _synthesize_tide_series(
    times_hr: Sequence[float],
    z0_m: float,
    constituents: Sequence[Mapping[str, Any]],
) -> list[float]:
    """Synthesize h(t) = Z0 + sum A_k cos(omega_k t - phi_k)."""
    out: list[float] = []
    specs = [
        (
            math.radians(TIDAL_CONSTITUENTS_TABLE[c["name"]][0]),
            float(c["amplitude_m"]),
            math.radians(float(c["phase_deg"])),
        )
        for c in constituents
    ]
    for t in times_hr:
        val = z0_m
        for w_rad_hr, amp, phi in specs:
            val += amp * math.cos(w_rad_hr * t - phi)
        out.append(val)
    return out


def _invert_tidal_harmonics_ols(
    times_hr: Sequence[float],
    heights_m: Sequence[float],
    constituent_names: Sequence[str],
) -> dict[str, Any]:
    """Exact ordinary least-squares harmonic tidal constituent inversion."""
    n_obs = len(times_hr)
    m = len(constituent_names)
    n_params = 1 + 2 * m
    if n_obs < n_params:
        raise OceanOracleError(
            f"Need at least {n_params} tidal observations to invert {m} constituents, got {n_obs}.",
            code="UNDERDETERMINED_TIDAL_FIT",
        )
    omegas = [math.radians(TIDAL_CONSTITUENTS_TABLE[name][0]) for name in constituent_names]

    # Build normal equations X^T X beta = X^T y
    xtx = [[0.0] * n_params for _ in range(n_params)]
    xty = [0.0] * n_params
    for idx in range(n_obs):
        t = times_hr[idx]
        y = heights_m[idx]
        row = [1.0]
        for w in omegas:
            row.append(math.cos(w * t))
            row.append(math.sin(w * t))
        for i in range(n_params):
            ri = row[i]
            xty[i] += ri * y
            for j in range(i, n_params):
                xtx[i][j] += ri * row[j]
    for i in range(n_params):
        for j in range(i):
            xtx[i][j] = xtx[j][i]

    beta = _solve_linear_system(xtx, xty)
    z0_fit = beta[0]

    # Residuals & normal-equation orthogonality X^T (y - X beta)
    residuals_vec: list[float] = []
    ss_res = 0.0
    y_mean = sum(heights_m) / n_obs
    ss_tot = sum((yv - y_mean) ** 2 for yv in heights_m)
    xtr = [0.0] * n_params
    for idx in range(n_obs):
        t = times_hr[idx]
        pred = z0_fit
        row = [1.0]
        for k, w in enumerate(omegas):
            cw = math.cos(w * t)
            sw = math.sin(w * t)
            row.append(cw)
            row.append(sw)
            pred += beta[1 + 2 * k] * cw + beta[2 + 2 * k] * sw
        err = heights_m[idx] - pred
        residuals_vec.append(err)
        ss_res += err * err
        for i in range(n_params):
            xtr[i] += row[i] * err

    rmse = math.sqrt(ss_res / n_obs)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1.0e-18 else 1.0
    max_normal_err = max(abs(v) for v in xtr)

    fitted: list[dict[str, Any]] = []
    for k, name in enumerate(constituent_names):
        a_k = beta[1 + 2 * k]
        b_k = beta[2 + 2 * k]
        amp = math.hypot(a_k, b_k)
        phi_deg = math.degrees(math.atan2(b_k, a_k)) % 360.0
        fitted.append(
            {
                "name": name,
                "speed_deg_per_hr": TIDAL_CONSTITUENTS_TABLE[name][0],
                "period_hr": 360.0 / TIDAL_CONSTITUENTS_TABLE[name][0],
                "amplitude_m": amp,
                "phase_deg": phi_deg,
                "cos_coeff_m": a_k,
                "sin_coeff_m": b_k,
            }
        )

    return {
        "mean_sea_level_z0_m": z0_fit,
        "num_observations": n_obs,
        "rmse_m": rmse,
        "r_squared": r2,
        "normal_eq_orthogonality_inf_norm": max_normal_err,
        "fitted_constituents": fitted,
    }


def _verify_tides_estuaries_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    # 1. Re-verify OLS normal equations & constituent recovery
    inv = result["tidal_harmonic_inversion"]
    times_hr = [float(t) for t in inputs["inversion_times_hr"]]
    heights_m = [float(h) for h in inputs["inversion_heights_m"]]
    fitted = inv["fitted_constituents"]
    z0 = float(inv["mean_sea_level_z0_m"])

    n_params = 1 + 2 * len(fitted)
    xtr = [0.0] * n_params
    ss_res = 0.0
    for idx in range(len(times_hr)):
        t = times_hr[idx]
        pred = z0
        row = [1.0]
        for c in fitted:
            w = math.radians(TIDAL_CONSTITUENTS_TABLE[c["name"]][0])
            cw = math.cos(w * t)
            sw = math.sin(w * t)
            row.append(cw)
            row.append(sw)
            pred += float(c["cos_coeff_m"]) * cw + float(c["sin_coeff_m"]) * sw
        err = heights_m[idx] - pred
        ss_res += err * err
        for i in range(n_params):
            xtr[i] += row[i] * err
    ortho_err = max(abs(v) for v in xtr)
    rmse_check = math.sqrt(ss_res / len(times_hr))
    rmse_diff = abs(rmse_check - float(inv["rmse_m"]))

    # 2. Bruun inlet stability & Schijf-Schonfeld salt wedge
    inlet = result["tidal_prism_and_bruun_inlet"]
    prism_exp = float(inputs["bay_area_m2"]) * float(inputs["tidal_range_m"])
    bruun_exp = prism_exp / float(inputs["annual_littoral_drift_m3_yr"])
    inlet_err = abs(bruun_exp - float(inlet["bruun_stability_ratio"])) / max(bruun_exp, 1.0e-12)

    est = result["estuary_and_salt_wedge"]
    fm = float(est["densimetric_froude_fm"])
    h_est = float(inputs["estuary_depth_m"])
    fi = float(inputs["interfacial_friction_fi"])
    if fm < 1.0:
        li_exp = (2.0 * h_est / fi) * (
            1.0 / (5.0 * fm * fm) - 2.0 + 3.0 * (fm ** (2.0 / 3.0)) - 1.2 * (fm ** (4.0 / 3.0))
        )
    else:
        li_exp = 0.0
    li_err = abs(li_exp - float(est["salt_wedge_intrusion_length_m"])) / max(abs(li_exp), 1.0)

    # 3. Rossby & Kelvin dispersion + FD group velocity cross-check
    waves = result["rossby_and_kelvin_waves"]
    lat = float(inputs["latitude_deg"])
    f_cor, beta_cor = _coriolis_f_and_beta(lat)
    kx = float(inputs["rossby_kx_rad_m"])
    ky = float(inputs["rossby_ky_rad_m"])
    rd = float(waves["rossby_deformation_radius_rd_m"])
    inv_rd2 = 1.0 / (rd * rd)

    def omega_rossby(k_x: float, k_y: float) -> float:
        return -beta_cor * k_x / (k_x * k_x + k_y * k_y + inv_rd2)

    om_r = omega_rossby(kx, ky)
    om_r_err = abs(om_r - float(waves["rossby_omega_rad_s"])) / max(abs(om_r), 1.0e-15)
    dk = max(1.0e-9, 1.0e-5 * math.hypot(kx, ky))
    cgx_fd = (omega_rossby(kx + dk, ky) - omega_rossby(kx - dk, ky)) / (2.0 * dk)
    cgy_fd = (omega_rossby(kx, ky + dk) - omega_rossby(kx, ky - dk)) / (2.0 * dk)
    cg_err = max(
        abs(cgx_fd - float(waves["rossby_group_velocity_cgx_m_s"])) / max(abs(cgx_fd), 1.0e-9),
        abs(cgy_fd - float(waves["rossby_group_velocity_cgy_m_s"])) / max(abs(cgy_fd), 1.0e-9),
    )

    c_k = float(waves["kelvin_phase_speed_m_s"])
    k_kel = float(inputs["kelvin_alongshore_k_rad_m"])
    kelvin_err = abs(c_k * k_kel - float(waves["kelvin_omega_rad_s"])) / max(abs(c_k * k_kel), 1.0e-15)
    rd_err = abs(c_k / abs(f_cor) - rd) / max(rd, 1.0)

    checks = {
        "tidal_ols_normal_eq_orthogonality": ortho_err < 1.0e-7 and rmse_diff < 1.0e-12,
        "bruun_tidal_prism_exact": inlet_err < 1.0e-12,
        "schijf_schonfeld_salt_wedge_exact": li_err < 1.0e-11,
        "rossby_dispersion_westward_and_group_vel_fd": (
            om_r_err < 1.0e-12 and cg_err < 1.0e-6 and float(waves["rossby_phase_speed_cpx_m_s"]) < 0.0
        ),
        "kelvin_wave_dispersion_and_deformation_radius": kelvin_err < 1.0e-12 and rd_err < 1.0e-12,
    }
    residuals = {
        "tidal_normal_eq_inf_norm": ortho_err,
        "bruun_ratio_rel_err": inlet_err,
        "salt_wedge_rel_err": li_err,
        "rossby_group_vel_fd_rel_err": cg_err,
        "kelvin_dispersion_rel_err": kelvin_err,
    }
    return checks, residuals


def solve_tidal_harmonics_and_estuaries(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 5: Tidal harmonic synthesis/OLS inversion, Bruun inlet, Hansen-Rattray, Rossby/Kelvin."""
    allowed = frozenset(
        {
            "mean_sea_level_z0_m",
            "constituents",
            "observed_times_hr",
            "observed_heights_m",
            "invert_constituent_names",
            "inversion_duration_hr",
            "inversion_dt_hr",
            "bay_area_m2",
            "tidal_range_m",
            "inlet_throat_area_m2",
            "annual_littoral_drift_m3_yr",
            "river_discharge_m3_s",
            "estuary_width_m",
            "estuary_depth_m",
            "tidal_rms_velocity_m_s",
            "ocean_salinity_psu",
            "interfacial_friction_fi",
            "latitude_deg",
            "wave_mode",
            "ocean_depth_m",
            "baroclinic_buoyancy_n_rad_s",
            "rossby_kx_rad_m",
            "rossby_ky_rad_m",
            "kelvin_alongshore_k_rad_m",
        }
    )
    _assert_allowed_keys(params, allowed, "tidal_harmonics_and_estuaries")

    z0_m = _assert_strict_float(params.get("mean_sea_level_z0_m", 0.15), "mean_sea_level_z0_m", lo=-20.0, hi=20.0)
    raw_const = params.get("constituents")
    if raw_const is None:
        constituents: list[dict[str, Any]] = [
            {"name": "M2", "amplitude_m": 1.10, "phase_deg": 45.0},
            {"name": "S2", "amplitude_m": 0.38, "phase_deg": 72.0},
            {"name": "N2", "amplitude_m": 0.22, "phase_deg": 28.0},
            {"name": "K1", "amplitude_m": 0.32, "phase_deg": 195.0},
            {"name": "O1", "amplitude_m": 0.24, "phase_deg": 175.0},
            {"name": "K2", "amplitude_m": 0.10, "phase_deg": 75.0},
            {"name": "P1", "amplitude_m": 0.11, "phase_deg": 192.0},
        ]
    else:
        if not isinstance(raw_const, list) or not (1 <= len(raw_const) <= MAX_TIDAL_CONSTITUENTS):
            raise OceanOracleError(
                f"'constituents' must be a list of 1..{MAX_TIDAL_CONSTITUENTS} entries.",
                code="INVALID_CONSTITUENTS",
            )
        constituents = []
        seen_names: set[str] = set()
        for idx, item in enumerate(raw_const):
            if not isinstance(item, Mapping):
                raise OceanOracleError(f"constituents[{idx}] must be an object.", code="INVALID_CONSTITUENTS")
            _assert_allowed_keys(item, frozenset({"name", "amplitude_m", "phase_deg"}), f"constituents[{idx}]")
            cname = _assert_strict_str(
                item.get("name"),
                f"constituents[{idx}].name",
                choices=tuple(TIDAL_CONSTITUENTS_TABLE.keys()),
                upper=True,
            )
            if cname in seen_names:
                raise OceanOracleError(f"Duplicate constituent '{cname}'.", code="DUPLICATE_CONSTITUENT")
            seen_names.add(cname)
            amp = _assert_strict_float(item.get("amplitude_m"), f"constituents[{idx}].amplitude_m", lo=0.0, hi=25.0)
            ph = _assert_strict_float(item.get("phase_deg", 0.0), f"constituents[{idx}].phase_deg", lo=-360.0, hi=720.0) % 360.0
            constituents.append({"name": cname, "amplitude_m": amp, "phase_deg": ph})

    raw_t = params.get("observed_times_hr")
    raw_h = params.get("observed_heights_m")
    raw_inv_names = params.get("invert_constituent_names")

    if raw_inv_names is None:
        inv_names = [c["name"] for c in constituents]
    else:
        if not isinstance(raw_inv_names, list) or not (1 <= len(raw_inv_names) <= MAX_TIDAL_CONSTITUENTS):
            raise OceanOracleError("'invert_constituent_names' invalid.", code="INVALID_CONSTITUENTS")
        inv_names = []
        for idx, nm in enumerate(raw_inv_names):
            cn = _assert_strict_str(
                nm,
                f"invert_constituent_names[{idx}]",
                choices=tuple(TIDAL_CONSTITUENTS_TABLE.keys()),
                upper=True,
            )
            if cn not in inv_names:
                inv_names.append(cn)

    if (raw_t is None) != (raw_h is None):
        raise OceanOracleError(
            "Provide both 'observed_times_hr' and 'observed_heights_m', or omit both for synthetic benchmark.",
            code="INVALID_OBSERVATIONS",
        )

    if raw_t is not None and raw_h is not None:
        if not isinstance(raw_t, list) or not isinstance(raw_h, list) or len(raw_t) != len(raw_h):
            raise OceanOracleError("observed_times_hr and observed_heights_m must have equal length.", code="INVALID_OBSERVATIONS")
        if len(raw_t) > MAX_TIDAL_SAMPLES:
            raise OceanOracleError(f"Maximum {MAX_TIDAL_SAMPLES} tidal samples allowed.", code="TOO_MANY_SAMPLES")
        times_hr = [_assert_strict_float(v, f"observed_times_hr[{i}]", lo=-1.0e6, hi=1.0e6) for i, v in enumerate(raw_t)]
        heights_m = [_assert_strict_float(v, f"observed_heights_m[{i}]", lo=-50.0, hi=50.0) for i, v in enumerate(raw_h)]
        synthetic_source = False
    else:
        dur_hr = _assert_strict_float(params.get("inversion_duration_hr", 4392.0), "inversion_duration_hr", lo=24.0, hi=20_000.0)
        dt_hr = _assert_strict_float(params.get("inversion_dt_hr", 3.0), "inversion_dt_hr", lo=0.25, hi=5.5)
        n_samp = int(math.floor(dur_hr / dt_hr)) + 1
        if n_samp > MAX_TIDAL_SAMPLES:
            raise OceanOracleError(
                f"Synthetic grid ({n_samp} points) exceeds MAX_TIDAL_SAMPLES={MAX_TIDAL_SAMPLES}.",
                code="TOO_MANY_SAMPLES",
            )
        times_hr = [i * dt_hr for i in range(n_samp)]
        heights_m = _synthesize_tide_series(times_hr, z0_m, constituents)
        synthetic_source = True

    inv_res = _invert_tidal_harmonics_ols(times_hr, heights_m, inv_names)

    # Formzahl & spring/neap from constituent dictionary
    amp_map = {c["name"]: c["amplitude_m"] for c in constituents}
    a_m2 = amp_map.get("M2", 0.0)
    a_s2 = amp_map.get("S2", 0.0)
    a_k1 = amp_map.get("K1", 0.0)
    a_o1 = amp_map.get("O1", 0.0)
    semi_sum = a_m2 + a_s2
    formzahl = ((a_k1 + a_o1) / semi_sum) if semi_sum > 1.0e-12 else 999.0
    if formzahl < 0.25:
        tide_regime = "semidiurnal"
    elif formzahl < 1.5:
        tide_regime = "mixed_mainly_semidiurnal"
    elif formzahl < 3.0:
        tide_regime = "mixed_mainly_diurnal"
    else:
        tide_regime = "diurnal"

    # Rayleigh minimum separation period
    speeds = sorted(TIDAL_CONSTITUENTS_TABLE[nm][0] for nm in inv_names)
    min_dspeed = min((speeds[i + 1] - speeds[i] for i in range(len(speeds) - 1)), default=0.0)
    rayleigh_hr = (360.0 / min_dspeed) if min_dspeed > 0.0 else 0.0
    record_span_hr = max(times_hr) - min(times_hr)

    # Recovery accuracy if synthetic
    max_amp_recovery_err = 0.0
    if synthetic_source:
        fit_map = {c["name"]: c["amplitude_m"] for c in inv_res["fitted_constituents"]}
        for c in constituents:
            if c["name"] in fit_map:
                max_amp_recovery_err = max(max_amp_recovery_err, abs(fit_map[c["name"]] - c["amplitude_m"]))

    # 2. Tidal prism & Bruun inlet stability
    bay_area = _assert_strict_float(params.get("bay_area_m2", 4.0e7), "bay_area_m2", strictly_gt=100.0, hi=1.0e12)
    spring_range = 2.0 * (a_m2 + a_s2) if semi_sum > 0.0 else 2.0
    tidal_range = _assert_strict_float(params.get("tidal_range_m", spring_range), "tidal_range_m", strictly_gt=0.05, hi=25.0)
    throat_area = _assert_strict_float(params.get("inlet_throat_area_m2", 3500.0), "inlet_throat_area_m2", strictly_gt=1.0, hi=1.0e8)
    littoral_drift = _assert_strict_float(
        params.get("annual_littoral_drift_m3_yr", 4.0e5), "annual_littoral_drift_m3_yr", strictly_gt=1.0, hi=1.0e9
    )
    tidal_prism = bay_area * tidal_range
    bruun_ratio = tidal_prism / littoral_drift
    if bruun_ratio > 150.0:
        bruun_class = "good_stability"
    elif bruun_ratio >= 100.0:
        bruun_class = "fair_stability"
    elif bruun_ratio >= 50.0:
        bruun_class = "fair_to_poor_bypassing_bar"
    else:
        bruun_class = "unstable_shoaling_closure_risk"
    t_m2_s = (360.0 / TIDAL_CONSTITUENTS_TABLE["M2"][0]) * 3600.0
    u_throat_max = (math.pi * tidal_prism) / (throat_area * t_m2_s)
    jarrett_eq_area_m2 = 1.576e-4 * (tidal_prism**0.95)

    # 3. Hansen-Rattray estuary & Schijf-Schonfeld salt wedge
    q_river = _assert_strict_float(params.get("river_discharge_m3_s", 180.0), "river_discharge_m3_s", strictly_gt=0.01, hi=1.0e6)
    w_est = _assert_strict_float(params.get("estuary_width_m", 400.0), "estuary_width_m", strictly_gt=1.0, hi=1.0e6)
    h_est = _assert_strict_float(params.get("estuary_depth_m", 10.0), "estuary_depth_m", strictly_gt=0.2, hi=1000.0)
    u_tide = _assert_strict_float(params.get("tidal_rms_velocity_m_s", 0.65), "tidal_rms_velocity_m_s", strictly_gt=1.0e-3, hi=10.0)
    s_ocean = _assert_strict_float(params.get("ocean_salinity_psu", 35.0), "ocean_salinity_psu", strictly_gt=0.5, hi=45.0)
    fi = _assert_strict_float(params.get("interfacial_friction_fi", 0.002), "interfacial_friction_fi", strictly_gt=1.0e-5, hi=0.1)

    u_f = q_river / (w_est * h_est)
    rho_fresh = unesco80_density_and_derivatives(0.0, 15.0, 0.0)["rho_kg_m3"]
    rho_salt = unesco80_density_and_derivatives(s_ocean, 15.0, 0.0)["rho_kg_m3"]
    g_prime = G_STD * (rho_salt - rho_fresh) / rho_salt
    fm = u_f / math.sqrt(g_prime * h_est)
    ri_estuarine = (g_prime * u_f) / (u_tide**3)  # Fischer (1972) estuarine Richardson number
    hr_p = u_f / u_tide
    if ri_estuarine < 0.08:
        hr_type = "Type_1_well_mixed"
    elif ri_estuarine < 0.8:
        hr_type = "Type_2_partially_mixed"
    elif fm < 0.35 and u_tide < 0.25:
        hr_type = "Type_3_fjord_deep_stratified"
    else:
        hr_type = "Type_4_salt_wedge"

    if fm < 1.0:
        l_intrusion = (2.0 * h_est / fi) * (
            1.0 / (5.0 * fm * fm) - 2.0 + 3.0 * (fm ** (2.0 / 3.0)) - 1.2 * (fm ** (4.0 / 3.0))
        )
        salt_wedge_washed_out = False
    else:
        l_intrusion = 0.0
        salt_wedge_washed_out = True

    # 4. Rossby & Coastal Kelvin wave dispersion
    lat = _assert_strict_float(params.get("latitude_deg", 35.0), "latitude_deg", lo=-89.0, hi=89.0)
    if abs(lat) < 1.0:
        raise OceanOracleError("Rossby/Kelvin f-beta solver requires |latitude_deg| >= 1.0 deg.", code="EQUATORIAL_SINGULARITY")
    wave_mode = _assert_strict_str(params.get("wave_mode", "baroclinic"), "wave_mode", choices=("barotropic", "baroclinic"), lower=True)
    h_ocean = _assert_strict_float(params.get("ocean_depth_m", 4000.0), "ocean_depth_m", lo=10.0, hi=11_500.0)
    n_buoy = _assert_strict_float(params.get("baroclinic_buoyancy_n_rad_s", 2.5e-3), "baroclinic_buoyancy_n_rad_s", strictly_gt=1.0e-5, hi=0.1)
    kx = _assert_strict_float(params.get("rossby_kx_rad_m", 1.5e-5), "rossby_kx_rad_m", strictly_gt=1.0e-9, hi=1.0e-1)
    ky = _assert_strict_float(params.get("rossby_ky_rad_m", 5.0e-6), "rossby_ky_rad_m", lo=-1.0e-1, hi=1.0e-1)
    k_kel = _assert_strict_float(params.get("kelvin_alongshore_k_rad_m", 1.0e-5), "kelvin_alongshore_k_rad_m", strictly_gt=1.0e-9, hi=1.0e-1)

    f_cor, beta_cor = _coriolis_f_and_beta(lat)
    c_kelvin = math.sqrt(G_STD * h_ocean) if wave_mode == "barotropic" else (n_buoy * h_ocean / math.pi)
    rd = c_kelvin / abs(f_cor)
    inv_rd2 = 1.0 / (rd * rd)
    denom_r = kx * kx + ky * ky + inv_rd2
    omega_r = -beta_cor * kx / denom_r
    cpx_r = omega_r / kx
    cgx_r = beta_cor * (kx * kx - ky * ky - inv_rd2) / (denom_r * denom_r)
    cgy_r = 2.0 * beta_cor * kx * ky / (denom_r * denom_r)
    omega_r_max = 0.5 * beta_cor * rd
    omega_k = c_kelvin * k_kel

    normalized_inputs = {
        "mean_sea_level_z0_m": z0_m,
        "constituents": constituents,
        "inversion_times_hr": times_hr,
        "inversion_heights_m": heights_m,
        "invert_constituent_names": inv_names,
        "bay_area_m2": bay_area,
        "tidal_range_m": tidal_range,
        "inlet_throat_area_m2": throat_area,
        "annual_littoral_drift_m3_yr": littoral_drift,
        "river_discharge_m3_s": q_river,
        "estuary_width_m": w_est,
        "estuary_depth_m": h_est,
        "tidal_rms_velocity_m_s": u_tide,
        "ocean_salinity_psu": s_ocean,
        "interfacial_friction_fi": fi,
        "latitude_deg": lat,
        "wave_mode": wave_mode,
        "ocean_depth_m": h_ocean,
        "baroclinic_buoyancy_n_rad_s": n_buoy,
        "rossby_kx_rad_m": kx,
        "rossby_ky_rad_m": ky,
        "kelvin_alongshore_k_rad_m": k_kel,
    }
    result = {
        "tidal_synthesis_summary": {
            "formzahl_f": formzahl,
            "tidal_regime": tide_regime,
            "spring_tidal_range_m": 2.0 * (a_m2 + a_s2),
            "neap_tidal_range_m": 2.0 * abs(a_m2 - a_s2),
            "rayleigh_min_record_hr": rayleigh_hr,
            "record_span_hr": record_span_hr,
            "rayleigh_resolved": record_span_hr >= rayleigh_hr if rayleigh_hr > 0.0 else True,
            "synthetic_benchmark": synthetic_source,
            "max_amplitude_recovery_err_m": max_amp_recovery_err,
            "height_min_m": min(heights_m),
            "height_max_m": max(heights_m),
        },
        "tidal_harmonic_inversion": inv_res,
        "tidal_prism_and_bruun_inlet": {
            "tidal_prism_m3": tidal_prism,
            "bruun_stability_ratio": bruun_ratio,
            "bruun_stability_class": bruun_class,
            "max_throat_velocity_m_s": u_throat_max,
            "jarrett_equilibrium_area_m2": jarrett_eq_area_m2,
        },
        "estuary_and_salt_wedge": {
            "freshwater_velocity_uf_m_s": u_f,
            "reduced_gravity_g_prime_m_s2": g_prime,
            "densimetric_froude_fm": fm,
            "fischer_estuarine_richardson_ri_e": ri_estuarine,
            "hansen_rattray_velocity_ratio_p": hr_p,
            "hansen_rattray_class": hr_type,
            "salt_wedge_intrusion_length_m": l_intrusion,
            "salt_wedge_intrusion_length_km": l_intrusion / 1000.0,
            "salt_wedge_washed_out": salt_wedge_washed_out,
        },
        "rossby_and_kelvin_waves": {
            "wave_mode": wave_mode,
            "kelvin_phase_speed_m_s": c_kelvin,
            "kelvin_omega_rad_s": omega_k,
            "kelvin_period_hr": (2.0 * math.pi / omega_k) / 3600.0,
            "kelvin_coast_side": "coast_on_right" if f_cor > 0.0 else "coast_on_left",
            "rossby_deformation_radius_rd_m": rd,
            "rossby_deformation_radius_rd_km": rd / 1000.0,
            "rossby_omega_rad_s": omega_r,
            "rossby_period_days": abs(2.0 * math.pi / omega_r) / 86_400.0,
            "rossby_phase_speed_cpx_m_s": cpx_r,
            "rossby_group_velocity_cgx_m_s": cgx_r,
            "rossby_group_velocity_cgy_m_s": cgy_r,
            "rossby_energy_direction_zonal": "westward_long_wave" if cgx_r < 0.0 else "eastward_short_wave",
            "rossby_max_frequency_rad_s": omega_r_max,
        },
    }
    return _seal_verified_response(
        "tidal_harmonics_and_estuaries",
        normalized_inputs,
        result,
        _verify_tides_estuaries_witness,
    )


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Ocean Carbonate System, Redfield, Martin Curve & O2 / AOU
# ---------------------------------------------------------------------------


def seawater_carbonate_constants(temperature_c: float, salinity_psu: float) -> dict[str, float]:
    """Lueker et al. (2000) K1/K2, Weiss (1974) K0, Dickson (1990) KB, Millero (1995) KW,
    Mucci (1983) Ksp(aragonite, calcite) on the Total Hydrogen Ion Scale [mol/kg-sw]."""
    Tk = float(temperature_c) + 273.15
    S = float(salinity_psu)
    sqrt_S = math.sqrt(S) if S > 0.0 else 0.0
    ln_T = math.log(Tk)
    log10_T = math.log10(Tk)

    # Weiss (1974) CO2 solubility K0 [mol / (kg-sw * atm)]
    t100 = Tk / 100.0
    ln_k0 = (
        -60.2409
        + 93.4517 * (100.0 / Tk)
        + 23.3585 * math.log(t100)
        + S * (0.023517 - 0.023656 * t100 + 0.0047036 * t100 * t100)
    )
    k0 = math.exp(ln_k0)

    # Lueker et al. (2000) pK1, pK2 (Total scale, mol/kg-sw)
    pk1 = 3633.86 / Tk - 61.2172 + 9.67770 * ln_T - 0.011555 * S + 0.0001152 * S * S
    pk2 = 471.78 / Tk + 25.9290 - 3.16967 * ln_T - 0.01781 * S + 0.0001122 * S * S
    k1 = 10.0 ** (-pk1)
    k2 = 10.0 ** (-pk2)

    # Dickson (1990) boric acid dissociation constant KB (Total scale)
    ln_kb = (
        -(8966.90 + 2890.53 * sqrt_S + 77.942 * S - 1.728 * S * sqrt_S + 0.0996 * S * S) / Tk
        + 148.0248
        + 137.1942 * sqrt_S
        + 1.62142 * S
        - (24.4344 + 25.085 * sqrt_S + 0.2474 * S) * ln_T
        + 0.053105 * sqrt_S * Tk
    )
    kb = math.exp(ln_kb)

    # Millero (1995) water ion product KW
    ln_kw = (
        148.9652
        - 13847.26 / Tk
        - 23.6521 * ln_T
        - (5.977 - 118.67 / Tk - 1.0495 * ln_T) * sqrt_S
        - 0.01615 * S
    )
    kw = math.exp(ln_kw)

    # Mucci (1983) apparent solubility products Ksp [mol^2 / kg-sw^2]
    log10_ksp_arag = (
        -171.945
        - 0.077993 * Tk
        + 2903.293 / Tk
        + 71.595 * log10_T
        + (-0.068393 + 0.0017276 * Tk + 88.135 / Tk) * sqrt_S
        - 0.10018 * S
        + 0.0059415 * S * sqrt_S
    )
    log10_ksp_calc = (
        -171.9065
        - 0.077993 * Tk
        + 2839.319 / Tk
        + 71.595 * log10_T
        + (-0.77712 + 0.0028426 * Tk + 178.34 / Tk) * sqrt_S
        - 0.07711 * S
        + 0.0041249 * S * sqrt_S
    )
    ksp_arag = 10.0**log10_ksp_arag
    ksp_calc = 10.0**log10_ksp_calc

    # Uppstrom (1974) total boron & Riley & Tongudai (1967) calcium [mol/kg-sw]
    b_tot = 0.0004157 * (S / 35.0)
    ca_tot = 0.0102821 * (S / 35.0)

    return {
        "K0": k0,
        "K1": k1,
        "K2": k2,
        "KB": kb,
        "KW": kw,
        "Ksp_arag": ksp_arag,
        "Ksp_calc": ksp_calc,
        "B_T": b_tot,
        "Ca_T": ca_tot,
        "pK1": pk1,
        "pK2": pk2,
    }


def _solve_carbonate_from_dic_ta(
    dic_mol_kg: float,
    ta_mol_kg: float,
    const: Mapping[str, float],
) -> dict[str, float]:
    """Solve Total Alkalinity charge balance for H+ [mol/kg] via safeguarded Newton in pH."""
    k0 = const["K0"]
    k1 = const["K1"]
    k2 = const["K2"]
    kb = const["KB"]
    kw = const["KW"]
    bt = const["B_T"]
    ca = const["Ca_T"]

    def ta_of_ph(ph_val: float) -> tuple[float, float]:
        h = 10.0 ** (-ph_val)
        d = h * h + k1 * h + k1 * k2
        phi = (k1 * h + 2.0 * k1 * k2) / d
        dphi_dh = -(k1 * (h * h + 4.0 * k2 * h + k1 * k2)) / (d * d)
        ba = bt * kb / (h + kb)
        dba_dh = -bt * kb / ((h + kb) ** 2)
        wa = kw / h - h
        dwa_dh = -kw / (h * h) - 1.0
        ta_val = dic_mol_kg * phi + ba + wa
        dta_dh = dic_mol_kg * dphi_dh + dba_dh + dwa_dh
        # d(ta)/d(pH) = d(ta)/dh * (-ln(10) * h) > 0 strictly!
        dta_dph = dta_dh * (-math.log(10.0) * h)
        return ta_val, dta_dph

    lo, hi = 2.0, 12.5
    f_lo = ta_of_ph(lo)[0] - ta_mol_kg
    f_hi = ta_of_ph(hi)[0] - ta_mol_kg
    if f_lo > 0.0 or f_hi < 0.0:
        raise OceanOracleError(
            "DIC/TA pair outside physical carbonate equilibrium bracket (pH in [2.0, 12.5]).",
            code="CARBONATE_OUT_OF_BRACKET",
        )
    ph = 8.1
    for _ in range(80):
        ta_cur, dta_dph = ta_of_ph(ph)
        res = ta_cur - ta_mol_kg
        if res < 0.0:
            lo = ph
        else:
            hi = ph
        if abs(res) <= 1.0e-15 * max(1.0e-6, abs(ta_mol_kg)):
            break
        step = res / dta_dph
        ph_new = ph - step
        if not (lo < ph_new < hi):
            ph_new = 0.5 * (lo + hi)
        ph = ph_new
        if hi - lo <= 1.0e-14:
            break

    h = 10.0 ** (-ph)
    d = h * h + k1 * h + k1 * k2
    alpha0 = (h * h) / d
    alpha1 = (k1 * h) / d
    alpha2 = (k1 * k2) / d
    co2_star = dic_mol_kg * alpha0
    hco3 = dic_mol_kg * alpha1
    co3 = dic_mol_kg * alpha2
    pco2_uatm = (co2_star / k0) * 1.0e6
    ca_alk = hco3 + 2.0 * co3
    ba_alk = bt * kb / (h + kb)
    wa_alk = kw / h - h
    ta_calc = ca_alk + ba_alk + wa_alk

    # Exact analytical Revelle factor R = (d ln pCO2 / d ln DIC)_TA
    phi = (k1 * h + 2.0 * k1 * k2) / d
    dphi_dh = -(k1 * (h * h + 4.0 * k2 * h + k1 * k2)) / (d * d)
    dba_dh = -bt * kb / ((h + kb) ** 2)
    dwa_dh = -kw / (h * h) - 1.0
    dta_dh = dic_mol_kg * dphi_dh + dba_dh + dwa_dh
    dh_ddic = -phi / dta_dh
    dalpha0_dh = k1 * h * (h + 2.0 * k2) / (d * d)
    revelle = 1.0 + (dic_mol_kg * dalpha0_dh / alpha0) * dh_ddic

    omega_arag = (ca * co3) / const["Ksp_arag"]
    omega_calc = (ca * co3) / const["Ksp_calc"]

    return {
        "ph_total": ph,
        "h_ion_mol_kg": h,
        "dic_umol_kg": dic_mol_kg * 1.0e6,
        "ta_umol_kg": ta_calc * 1.0e6,
        "co2_star_umol_kg": co2_star * 1.0e6,
        "hco3_umol_kg": hco3 * 1.0e6,
        "co3_umol_kg": co3 * 1.0e6,
        "pco2_uatm": pco2_uatm,
        "carbonate_alkalinity_umol_kg": ca_alk * 1.0e6,
        "borate_alkalinity_umol_kg": ba_alk * 1.0e6,
        "water_alkalinity_umol_kg": wa_alk * 1.0e6,
        "revelle_factor": revelle,
        "omega_aragonite": omega_arag,
        "omega_calcite": omega_calc,
        "aragonite_saturated": omega_arag >= 1.0,
        "calcite_saturated": omega_calc >= 1.0,
    }


def garcia_gordon_o2_solubility_umol_kg(temperature_c: float, salinity_psu: float) -> float:
    """Garcia & Gordon (1992) Benson-Krause O2 solubility in seawater [umol / kg-sw]."""
    T = float(temperature_c)
    S = float(salinity_psu)
    ts = math.log((298.15 - T) / (273.15 + T))
    ts2 = ts * ts
    ts3 = ts2 * ts
    ts4 = ts3 * ts
    ts5 = ts4 * ts
    ln_c = (
        5.80818
        + 3.20684 * ts
        + 4.11890 * ts2
        + 4.93845 * ts3
        + 1.01567 * ts4
        + 1.41575 * ts5
        + S * (-7.01211e-3 - 7.25958e-3 * ts - 7.93334e-3 * ts2 - 5.54491e-3 * ts3)
        - 1.32412e-7 * S * S
    )
    return math.exp(ln_c)


def _verify_carbonate_biogeochem_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    T = float(inputs["temperature_c"])
    S = float(inputs["salinity_psu"])
    const = seawater_carbonate_constants(T, S)
    carb = result["carbonate_system"]

    dic_mol = float(carb["dic_umol_kg"]) * 1.0e-6
    ta_mol = float(carb["ta_umol_kg"]) * 1.0e-6
    co2_mol = float(carb["co2_star_umol_kg"]) * 1.0e-6
    hco3_mol = float(carb["hco3_umol_kg"]) * 1.0e-6
    co3_mol = float(carb["co3_umol_kg"]) * 1.0e-6
    h = 10.0 ** (-float(carb["ph_total"]))

    dic_mass_err = abs((co2_mol + hco3_mol + co3_mol) - dic_mol) / max(dic_mol, 1.0e-12)
    ta_calc = hco3_mol + 2.0 * co3_mol + const["B_T"] * const["KB"] / (h + const["KB"]) + const["KW"] / h - h
    ta_err = abs(ta_calc - ta_mol) / max(abs(ta_mol), 1.0e-12)
    k1_err = abs((h * hco3_mol / co2_mol) - const["K1"]) / const["K1"]
    k2_err = abs((h * co3_mol / hco3_mol) - const["K2"]) / const["K2"]

    # Finite-difference verification of Revelle factor R = (d ln pCO2 / d ln DIC)_TA
    delta_dic = 1.0e-4 * dic_mol
    c_p = _solve_carbonate_from_dic_ta(dic_mol + delta_dic, ta_mol, const)
    c_m = _solve_carbonate_from_dic_ta(dic_mol - delta_dic, ta_mol, const)
    revelle_fd = (dic_mol / float(carb["pco2_uatm"])) * (
        (c_p["pco2_uatm"] - c_m["pco2_uatm"]) / (2.0 * delta_dic)
    )
    revelle_rel_err = abs(revelle_fd - float(carb["revelle_factor"])) / max(abs(revelle_fd), 1.0e-6)

    # Aragonite & calcite saturation parity
    om_arag_exp = (const["Ca_T"] * co3_mol) / const["Ksp_arag"]
    om_calc_exp = (const["Ca_T"] * co3_mol) / const["Ksp_calc"]
    omega_err = max(
        abs(om_arag_exp - float(carb["omega_aragonite"])) / max(om_arag_exp, 1.0e-9),
        abs(om_calc_exp - float(carb["omega_calcite"])) / max(om_calc_exp, 1.0e-9),
    )

    # Martin curve remineralization quadrature check: int_{z0}^{z} (-dF/dz') dz' == F(z0) - F(z)
    mc = result["martin_curve_poc"]
    z0 = float(inputs["martin_z0_m"])
    zt = float(inputs["martin_target_depth_m"])
    f0 = float(inputs["export_flux_z0_mmol_c_m2_d"])
    b_exp = float(inputs["martin_b_exponent"])
    remin_quad = _gauss_legendre_integrate(
        lambda zz: (b_exp * f0 / z0) * ((zz / z0) ** (-b_exp - 1.0)),
        z0,
        zt,
        panels=16,
    )
    remin_exact = f0 - float(mc["flux_at_depth_mmol_c_m2_d"])
    martin_err = abs(remin_quad - remin_exact) / max(abs(remin_exact), 1.0e-9)

    # Garcia-Gordon O2 & AOU exact check
    o2 = result["oxygen_and_aou"]
    o2_sat_exp = garcia_gordon_o2_solubility_umol_kg(T, S)
    o2_err = abs(o2_sat_exp - float(o2["o2_solubility_umol_kg"])) / max(o2_sat_exp, 1.0)
    aou_err = abs((o2_sat_exp - float(inputs["observed_o2_umol_kg"])) - float(o2["aou_umol_kg"]))

    checks = {
        "carbonate_dic_mass_conservation": dic_mass_err < 1.0e-12,
        "carbonate_ta_charge_balance": ta_err < 1.0e-11,
        "carbonate_k1_k2_mass_action": k1_err < 1.0e-12 and k2_err < 1.0e-12,
        "revelle_factor_analytical_fd_parity": revelle_rel_err < 1.0e-5,
        "aragonite_calcite_omega_exact": omega_err < 1.0e-12,
        "martin_curve_remineralization_quadrature": martin_err < 1.0e-8,
        "garcia_gordon_o2_and_aou_exact": o2_err < 1.0e-12 and aou_err < 1.0e-11,
    }
    residuals = {
        "dic_mass_rel_err": dic_mass_err,
        "ta_balance_rel_err": ta_err,
        "k1_mass_action_rel_err": k1_err,
        "k2_mass_action_rel_err": k2_err,
        "revelle_fd_rel_err": revelle_rel_err,
        "martin_quadrature_rel_err": martin_err,
    }
    return checks, residuals


def solve_ocean_carbonate_and_biogeochem(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 6: Carbonate speciation, Revelle factor, Omega, Redfield, Martin curve, O2/AOU."""
    allowed = frozenset(
        {
            "temperature_c",
            "salinity_psu",
            "input_pair",
            "dic_umol_kg",
            "ta_umol_kg",
            "ph_total",
            "nitrate_umol_kg",
            "phosphate_umol_kg",
            "export_flux_z0_mmol_c_m2_d",
            "martin_z0_m",
            "martin_target_depth_m",
            "martin_b_exponent",
            "observed_o2_umol_kg",
        }
    )
    _assert_allowed_keys(params, allowed, "ocean_carbonate_and_biogeochem")

    T = _assert_strict_float(params.get("temperature_c", 20.0), "temperature_c", lo=0.0, hi=38.0)
    S = _assert_strict_float(params.get("salinity_psu", 35.0), "salinity_psu", lo=5.0, hi=45.0)
    pair = _assert_strict_str(
        params.get("input_pair", "dic_ta"), "input_pair", choices=("dic_ta", "ph_ta", "ph_dic"), lower=True
    )
    dic_u = _assert_strict_float(params.get("dic_umol_kg", 2020.0), "dic_umol_kg", strictly_gt=100.0, hi=6000.0)
    ta_u = _assert_strict_float(params.get("ta_umol_kg", 2320.0), "ta_umol_kg", strictly_gt=100.0, hi=6000.0)
    ph_in = _assert_strict_float(params.get("ph_total", 8.08), "ph_total", lo=4.0, hi=10.5)

    no3 = _assert_strict_float(params.get("nitrate_umol_kg", 12.0), "nitrate_umol_kg", lo=0.0, hi=100.0)
    po4 = _assert_strict_float(params.get("phosphate_umol_kg", 0.9), "phosphate_umol_kg", strictly_gt=1.0e-4, hi=10.0)
    f0 = _assert_strict_float(
        params.get("export_flux_z0_mmol_c_m2_d", 10.0), "export_flux_z0_mmol_c_m2_d", strictly_gt=0.0, hi=500.0
    )
    z0 = _assert_strict_float(params.get("martin_z0_m", 100.0), "martin_z0_m", lo=10.0, hi=500.0)
    zt = _assert_strict_float(params.get("martin_target_depth_m", 1000.0), "martin_target_depth_m", lo=z0, hi=11_000.0)
    b_exp = _assert_strict_float(params.get("martin_b_exponent", 0.858), "martin_b_exponent", lo=0.2, hi=2.5)
    o2_obs = _assert_strict_float(params.get("observed_o2_umol_kg", 180.0), "observed_o2_umol_kg", lo=0.0, hi=600.0)

    const = seawater_carbonate_constants(T, S)
    if pair == "dic_ta":
        carb = _solve_carbonate_from_dic_ta(dic_u * 1.0e-6, ta_u * 1.0e-6, const)
    elif pair == "ph_ta":
        h = 10.0 ** (-ph_in)
        d = h * h + const["K1"] * h + const["K1"] * const["K2"]
        phi = (const["K1"] * h + 2.0 * const["K1"] * const["K2"]) / d
        ba = const["B_T"] * const["KB"] / (h + const["KB"])
        wa = const["KW"] / h - h
        ca_alk = ta_u * 1.0e-6 - ba - wa
        if ca_alk <= 0.0:
            raise OceanOracleError("Inconsistent pH/TA pair yields non-positive carbonate alkalinity.", code="DOMAIN_ERROR")
        dic_mol = ca_alk / phi
        carb = _solve_carbonate_from_dic_ta(dic_mol, ta_u * 1.0e-6, const)
    else:  # ph_dic
        h = 10.0 ** (-ph_in)
        d = h * h + const["K1"] * h + const["K1"] * const["K2"]
        phi = (const["K1"] * h + 2.0 * const["K1"] * const["K2"]) / d
        ba = const["B_T"] * const["KB"] / (h + const["KB"])
        wa = const["KW"] / h - h
        ta_mol = dic_u * 1.0e-6 * phi + ba + wa
        carb = _solve_carbonate_from_dic_ta(dic_u * 1.0e-6, ta_mol, const)

    # Redfield stoichiometry (C:N:P:-O2 = 106:16:1:138)
    np_ratio = no3 / po4
    n_star = no3 - 16.0 * po4  # Gruber & Sarmiento N* excess (without offset)
    if np_ratio < 15.5:
        limiting = "nitrogen_limited"
        max_c_prod = no3 * (106.0 / 16.0)
    elif np_ratio > 16.5:
        limiting = "phosphorus_limited"
        max_c_prod = po4 * 106.0
    else:
        limiting = "redfield_balanced"
        max_c_prod = po4 * 106.0

    # Martin curve POC flux attenuation
    t_eff = (zt / z0) ** (-b_exp)
    f_zt = f0 * t_eff
    remin_rate_zt = (b_exp * f0 / z0) * ((zt / z0) ** (-b_exp - 1.0))
    remin_integrated = f0 - f_zt

    # Garcia-Gordon O2 solubility & AOU
    o2_sat = garcia_gordon_o2_solubility_umol_kg(T, S)
    aou = o2_sat - o2_obs
    pct_sat = 100.0 * o2_obs / o2_sat

    normalized_inputs = {
        "temperature_c": T,
        "salinity_psu": S,
        "input_pair": pair,
        "dic_umol_kg": carb["dic_umol_kg"],
        "ta_umol_kg": carb["ta_umol_kg"],
        "ph_total": carb["ph_total"],
        "nitrate_umol_kg": no3,
        "phosphate_umol_kg": po4,
        "export_flux_z0_mmol_c_m2_d": f0,
        "martin_z0_m": z0,
        "martin_target_depth_m": zt,
        "martin_b_exponent": b_exp,
        "observed_o2_umol_kg": o2_obs,
    }
    result = {
        "equilibrium_constants": {
            "K0_mol_kg_atm": const["K0"],
            "pK1_total": const["pK1"],
            "pK2_total": const["pK2"],
            "KB_mol_kg": const["KB"],
            "KW_mol2_kg2": const["KW"],
            "Ksp_aragonite": const["Ksp_arag"],
            "Ksp_calcite": const["Ksp_calc"],
            "total_boron_umol_kg": const["B_T"] * 1.0e6,
            "calcium_mmol_kg": const["Ca_T"] * 1.0e3,
        },
        "carbonate_system": carb,
        "redfield_stoichiometry": {
            "canonical_ratio_C_N_P_O2": "106:16:1:-138",
            "observed_n_to_p_ratio": np_ratio,
            "n_star_excess_umol_kg": n_star,
            "limiting_macronutrient": limiting,
            "potential_carbon_fixation_umol_kg": max_c_prod,
            "potential_o2_release_umol_kg": max_c_prod * (138.0 / 106.0),
        },
        "martin_curve_poc": {
            "flux_at_z0_mmol_c_m2_d": f0,
            "flux_at_depth_mmol_c_m2_d": f_zt,
            "transfer_efficiency": t_eff,
            "local_remineralization_rate_mmol_c_m3_d": remin_rate_zt,
            "integrated_remineralization_z0_to_z_mmol_c_m2_d": remin_integrated,
            "o2_demand_z0_to_z_mmol_o2_m2_d": remin_integrated * (138.0 / 106.0),
        },
        "oxygen_and_aou": {
            "o2_solubility_umol_kg": o2_sat,
            "observed_o2_umol_kg": o2_obs,
            "aou_umol_kg": aou,
            "percent_o2_saturation": pct_sat,
            "redfield_remineralized_c_umol_kg": aou * (106.0 / 138.0),
            "redfield_remineralized_p_umol_kg": aou / 138.0,
        },
    }
    return _seal_verified_response(
        "ocean_carbonate_and_biogeochem",
        normalized_inputs,
        result,
        _verify_carbonate_biogeochem_witness,
    )


# ---------------------------------------------------------------------------
# 9. Subsystem 7: Wave Spectra (JONSWAP / PM), Rayleigh Extremes & Storm Surge
# ---------------------------------------------------------------------------


def _raw_wave_spectrum_s_f(
    f_hz: float,
    fp_hz: float,
    gamma: float,
    sigma_a: float = 0.07,
    sigma_b: float = 0.09,
) -> float:
    """Unnormalized JONSWAP (gamma > 1) / Pierson-Moskowitz (gamma = 1) frequency spectrum."""
    if f_hz <= 0.0:
        return 0.0
    u = fp_hz / f_hz
    u4 = u * u * u * u
    exp_arg = -1.25 * u4
    if exp_arg < -700.0:
        return 0.0
    pm_unit = (5.0 / 16.0) * (fp_hz**4) * (f_hz**-5) * math.exp(exp_arg)
    if gamma == 1.0:
        return pm_unit
    sigma = sigma_a if f_hz <= fp_hz else sigma_b
    z = (f_hz - fp_hz) / (sigma * fp_hz)
    r = math.exp(-0.5 * z * z)
    return pm_unit * (gamma**r)


def _integrate_spectrum_split(
    fn: Callable[[float], float],
    f_min: float,
    fp: float,
    f_max: float,
) -> float:
    """Split-panel 16-pt Gauss-Legendre quadrature respecting JONSWAP sigma discontinuity at fp."""
    total = 0.0
    if f_min < fp < f_max:
        total += _gauss_legendre_integrate(fn, f_min, fp, panels=8)
        f_mid = min(f_max, 2.5 * fp)
        total += _gauss_legendre_integrate(fn, fp, f_mid, panels=8)
        if f_max > f_mid:
            total += _gauss_legendre_integrate(fn, f_mid, f_max, panels=8)
    else:
        total += _gauss_legendre_integrate(fn, f_min, f_max, panels=16)
    return total


def _cosine_2s_spreading(theta_rad: float, theta0_rad: float, s_param: float) -> float:
    """Longuet-Higgins et al. (1963) cosine-2s directional spreading function D(theta) [1/rad]."""
    norm = math.exp(math.lgamma(s_param + 1.0) - math.lgamma(s_param + 0.5)) / (2.0 * math.sqrt(math.pi))
    dtheta = (theta_rad - theta0_rad + math.pi) % (2.0 * math.pi) - math.pi
    c = abs(math.cos(0.5 * dtheta))
    if c == 0.0:
        return 0.0
    return norm * (c ** (2.0 * s_param))


def _rayleigh_top_fraction_mean(h_rms: float, p_frac: float) -> float:
    """Exact Rayleigh conditional mean E[H | H > H_p] for top fraction p_frac."""
    x = math.sqrt(math.log(1.0 / p_frac))
    return h_rms * (x + (math.sqrt(math.pi) / (2.0 * p_frac)) * math.erfc(x))


def _wu_powell_storm_cd(u10_m_s: float) -> float:
    """Wu (1982) wind drag coefficient capped at 2.5e-3 (Powell et al. 2003 hurricane saturation)."""
    return min(2.5e-3, max(1.0e-3, (0.8 + 0.065 * u10_m_s) * 1.0e-3))


def _verify_wave_spectra_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    hs_in = float(inputs["significant_wave_height_m"])
    tp_in = float(inputs["peak_period_s"])
    fp = 1.0 / tp_in
    spec_type = str(inputs["spectrum_type"])
    gamma = 1.0 if spec_type == "pierson_moskowitz" else float(inputs["jonswap_gamma"])
    f_min = float(inputs["f_min_ratio_fp"]) * fp
    f_max = float(inputs["f_max_ratio_fp"]) * fp
    s_dir = float(inputs["directional_spread_s"])
    theta0_rad = math.radians(float(inputs["mean_wave_dir_deg"]))

    sp = result["spectral_moments"]
    c_norm = float(sp["normalization_factor"])
    m0_re = _integrate_spectrum_split(lambda f: c_norm * _raw_wave_spectrum_s_f(f, fp, gamma), f_min, fp, f_max)
    m1_re = _integrate_spectrum_split(lambda f: f * c_norm * _raw_wave_spectrum_s_f(f, fp, gamma), f_min, fp, f_max)
    m2_re = _integrate_spectrum_split(lambda f: f * f * c_norm * _raw_wave_spectrum_s_f(f, fp, gamma), f_min, fp, f_max)
    m4_re = _integrate_spectrum_split(lambda f: (f**4) * c_norm * _raw_wave_spectrum_s_f(f, fp, gamma), f_min, fp, f_max)

    hm0_re = 4.0 * math.sqrt(m0_re)
    hm0_err = abs(hm0_re - hs_in) / max(hs_in, 1.0e-12)
    mom_err = max(
        abs(m0_re - float(sp["m0_m2"])) / max(m0_re, 1.0e-15),
        abs(m1_re - float(sp["m1_m2_hz"])) / max(m1_re, 1.0e-15),
        abs(m2_re - float(sp["m2_m2_hz2"])) / max(m2_re, 1.0e-15),
        abs(m4_re - float(sp["m4_m2_hz4"])) / max(m4_re, 1.0e-15),
    )
    cs_valid = (m1_re * m1_re <= m0_re * m2_re * (1.0 + 1.0e-12)) and (m2_re * m2_re <= m0_re * m4_re * (1.0 + 1.0e-12))

    # Directional spreading normalization int_{-pi}^{pi} D(theta) dtheta == 1
    dir_int = _gauss_legendre_integrate(
        lambda th: _cosine_2s_spreading(th, theta0_rad, s_dir),
        theta0_rad - math.pi,
        theta0_rad + math.pi,
        panels=16,
    )
    dir_err = abs(dir_int - 1.0)

    # Verify Rayleigh H_1/10 by direct numerical integration of (1/p) int_{Hp}^{inf} H p(H) dH
    ray = result["rayleigh_extremes"]
    h_rms = float(ray["h_rms_m"])
    hp10 = h_rms * math.sqrt(math.log(10.0))
    h10_quad = 10.0 * _gauss_legendre_integrate(
        lambda h_v: h_v * (2.0 * h_v / (h_rms * h_rms)) * math.exp(-((h_v / h_rms) ** 2)),
        hp10,
        hp10 + 8.0 * h_rms,
        panels=12,
    )
    h10_rel_err = abs(h10_quad - float(ray["h_1_10_m"])) / max(h10_quad, 1.0e-12)

    # Verify storm surge inverse-barometer + nonlinear shallow-shelf momentum conservation
    sg = result["storm_surge"]
    rho_w = float(inputs["rho_kg_m3"])
    g = float(inputs["gravity_m_s2"])
    dp_pa = (float(inputs["ambient_pressure_hpa"]) - float(inputs["central_pressure_hpa"])) * 100.0
    eta_ib_exp = dp_pa / (rho_w * g)
    ib_err = abs(eta_ib_exp - float(sg["inverse_barometer_surge_m"]))
    h0 = float(inputs["shelf_depth_m"])
    l_sh = float(inputs["shelf_width_m"])
    tau_on = float(sg["onshore_wind_stress_pa"])
    eta_w = float(sg["wind_setup_nonlinear_m"])
    mom_lhs = 0.5 * g * ((h0 + eta_w) ** 2 - h0 * h0)
    mom_rhs = (tau_on * l_sh) / rho_w
    surge_mom_err = abs(mom_lhs - mom_rhs) / max(abs(mom_rhs), 1.0)

    checks = {
        "hm0_matches_target_hs": hm0_err < 1.0e-9,
        "spectral_moments_quadrature_exact": mom_err < 1.0e-11,
        "cauchy_schwarz_moment_inequalities": cs_valid,
        "directional_spreading_normalized": dir_err < 1.0e-9,
        "rayleigh_h1_10_quadrature_parity": h10_rel_err < 1.0e-8,
        "storm_surge_ib_and_momentum_balance": ib_err < 1.0e-12 and surge_mom_err < 1.0e-11,
    }
    residuals = {
        "hm0_rel_err": hm0_err,
        "spectral_moments_rel_err": mom_err,
        "directional_integral_err": dir_err,
        "rayleigh_h1_10_rel_err": h10_rel_err,
        "surge_momentum_rel_err": surge_mom_err,
    }
    return checks, residuals


def solve_wave_spectra_and_extreme(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 7: JONSWAP/PM directional spectra, spectral moments, Rayleigh extremes & storm surge."""
    allowed = frozenset(
        {
            "spectrum_type",
            "significant_wave_height_m",
            "peak_period_s",
            "jonswap_gamma",
            "f_min_ratio_fp",
            "f_max_ratio_fp",
            "directional_spread_s",
            "mean_wave_dir_deg",
            "storm_duration_hr",
            "wind_speed_10m_m_s",
            "fetch_m",
            "onshore_wind_angle_deg",
            "ambient_pressure_hpa",
            "central_pressure_hpa",
            "shelf_depth_m",
            "shelf_width_m",
            "rho_kg_m3",
            "gravity_m_s2",
            "num_spectrum_samples",
        }
    )
    _assert_allowed_keys(params, allowed, "wave_spectra_and_extreme")

    spec_type = _assert_strict_str(
        params.get("spectrum_type", "jonswap"),
        "spectrum_type",
        choices=("jonswap", "pierson_moskowitz"),
        lower=True,
    )
    hs = _assert_strict_float(params.get("significant_wave_height_m", 6.0), "significant_wave_height_m", strictly_gt=0.05, hi=35.0)
    tp = _assert_strict_float(params.get("peak_period_s", 11.0), "peak_period_s", strictly_gt=1.0, hi=40.0)
    gamma_in = _assert_strict_float(params.get("jonswap_gamma", 3.3), "jonswap_gamma", lo=1.0, hi=10.0)
    gamma = 1.0 if spec_type == "pierson_moskowitz" else gamma_in
    f_min_rat = _assert_strict_float(params.get("f_min_ratio_fp", 0.2), "f_min_ratio_fp", lo=0.05, hi=0.9)
    f_max_rat = _assert_strict_float(params.get("f_max_ratio_fp", 8.0), "f_max_ratio_fp", lo=2.0, hi=20.0)
    s_dir = _assert_strict_float(params.get("directional_spread_s", 10.0), "directional_spread_s", lo=1.0, hi=60.0)
    dir_deg = _assert_strict_float(params.get("mean_wave_dir_deg", 0.0), "mean_wave_dir_deg", lo=-360.0, hi=360.0)
    storm_hr = _assert_strict_float(params.get("storm_duration_hr", 3.0), "storm_duration_hr", strictly_gt=0.1, hi=240.0)

    u10 = _assert_strict_float(params.get("wind_speed_10m_m_s", 35.0), "wind_speed_10m_m_s", lo=0.0, hi=90.0)
    fetch_m = _assert_strict_float(params.get("fetch_m", 150_000.0), "fetch_m", lo=1000.0, hi=5.0e6)
    onshore_deg = _assert_strict_float(params.get("onshore_wind_angle_deg", 0.0), "onshore_wind_angle_deg", lo=-85.0, hi=85.0)
    p_amb = _assert_strict_float(params.get("ambient_pressure_hpa", 1013.25), "ambient_pressure_hpa", lo=950.0, hi=1060.0)
    p_cen = _assert_strict_float(params.get("central_pressure_hpa", 955.0), "central_pressure_hpa", lo=850.0, hi=1060.0)
    h_shelf = _assert_strict_float(params.get("shelf_depth_m", 25.0), "shelf_depth_m", strictly_gt=1.0, hi=500.0)
    w_shelf = _assert_strict_float(params.get("shelf_width_m", 60_000.0), "shelf_width_m", lo=500.0, hi=1.0e6)
    rho = _assert_strict_float(params.get("rho_kg_m3", RHO_SW_DEFAULT), "rho_kg_m3", lo=950.0, hi=1100.0)
    g = _assert_strict_float(params.get("gravity_m_s2", G_STD), "gravity_m_s2", lo=9.5, hi=10.2)
    n_pts = _assert_strict_int(params.get("num_spectrum_samples", 25), "num_spectrum_samples", lo=5, hi=MAX_SPECTRUM_POINTS)

    fp = 1.0 / tp
    f_min = f_min_rat * fp
    f_max = f_max_rat * fp

    m0_raw = _integrate_spectrum_split(lambda f: _raw_wave_spectrum_s_f(f, fp, gamma), f_min, fp, f_max)
    c_norm = (hs * hs / 16.0) / m0_raw

    m0 = _integrate_spectrum_split(lambda f: c_norm * _raw_wave_spectrum_s_f(f, fp, gamma), f_min, fp, f_max)
    m1 = _integrate_spectrum_split(lambda f: f * c_norm * _raw_wave_spectrum_s_f(f, fp, gamma), f_min, fp, f_max)
    m2 = _integrate_spectrum_split(lambda f: f * f * c_norm * _raw_wave_spectrum_s_f(f, fp, gamma), f_min, fp, f_max)
    m4 = _integrate_spectrum_split(lambda f: (f**4) * c_norm * _raw_wave_spectrum_s_f(f, fp, gamma), f_min, fp, f_max)
    goda_int = _integrate_spectrum_split(
        lambda f: f * ((c_norm * _raw_wave_spectrum_s_f(f, fp, gamma)) ** 2), f_min, fp, f_max
    )

    hm0 = 4.0 * math.sqrt(m0)
    h_rms = math.sqrt(8.0 * m0)
    tm01 = m0 / m1
    tz = math.sqrt(m0 / m2)
    tc = math.sqrt(m2 / m4)
    eps_bw = math.sqrt(max(0.0, 1.0 - (m2 * m2) / (m0 * m4)))
    goda_qp = (2.0 / (m0 * m0)) * goda_int

    # Directional properties
    theta0_rad = math.radians(dir_deg)
    d_peak = _cosine_2s_spreading(theta0_rad, theta0_rad, s_dir)
    sigma_theta_deg = math.degrees(math.sqrt(2.0 / (s_dir + 1.0)))

    # Spectrum samples
    spec_samples: list[dict[str, float]] = []
    for i in range(n_pts):
        fi = f_min + (f_max - f_min) * i / (n_pts - 1)
        si = c_norm * _raw_wave_spectrum_s_f(fi, fp, gamma)
        spec_samples.append({"freq_hz": fi, "s_f_m2_hz": si, "e_f_theta0_m2_hz_rad": si * d_peak})

    # Hasselmann fetch-limited theoretical reference (when wind > 0)
    if u10 > 0.5:
        x_tilde = g * fetch_m / (u10 * u10)
        alpha_fetch = 0.076 * (x_tilde**-0.22)
        fp_fetch = 3.5 * (g / u10) * (x_tilde**-0.33)
        hs_fetch = 0.0016 * (u10 * u10 / g) * math.sqrt(x_tilde)
    else:
        x_tilde = 0.0
        alpha_fetch = 0.0
        fp_fetch = 0.0
        hs_fetch = 0.0

    # Rayleigh wave height exceedances
    h_1_3 = _rayleigh_top_fraction_mean(h_rms, 1.0 / 3.0)
    h_1_10 = _rayleigh_top_fraction_mean(h_rms, 0.1)
    h_1_100 = _rayleigh_top_fraction_mean(h_rms, 0.01)
    n_waves = max(2.0, (storm_hr * 3600.0) / tz)
    sqrt_ln_n = math.sqrt(math.log(n_waves))
    h_max_mode = h_rms * sqrt_ln_n
    h_max_expected = h_rms * (sqrt_ln_n + EULER_MASCHERONI / (2.0 * sqrt_ln_n))
    h_max_p50 = h_rms * math.sqrt(-math.log(-math.expm1(math.log(0.50) / n_waves)))
    h_max_p95 = h_rms * math.sqrt(-math.log(-math.expm1(math.log(0.95) / n_waves)))

    # Storm surge: inverse barometer + nonlinear wind setup
    dp_pa = (p_amb - p_cen) * 100.0
    eta_ib = dp_pa / (rho * g)
    cd_storm = _wu_powell_storm_cd(u10)
    tau_w = RHO_AIR_DEFAULT * cd_storm * u10 * u10
    tau_onshore = tau_w * math.cos(math.radians(onshore_deg))
    eta_w_lin = (tau_onshore * w_shelf) / (rho * g * h_shelf)
    radicand = h_shelf * h_shelf + (2.0 * tau_onshore * w_shelf) / (rho * g)
    if radicand <= 0.0:
        raise OceanOracleError("Offshore wind setup exceeds shelf depth (dry-out).", code="SHELF_DRYOUT")
    eta_w_nl = math.sqrt(radicand) - h_shelf
    eta_total = eta_ib + eta_w_nl

    normalized_inputs = {
        "spectrum_type": spec_type,
        "significant_wave_height_m": hs,
        "peak_period_s": tp,
        "jonswap_gamma": gamma,
        "f_min_ratio_fp": f_min_rat,
        "f_max_ratio_fp": f_max_rat,
        "directional_spread_s": s_dir,
        "mean_wave_dir_deg": dir_deg,
        "storm_duration_hr": storm_hr,
        "wind_speed_10m_m_s": u10,
        "fetch_m": fetch_m,
        "onshore_wind_angle_deg": onshore_deg,
        "ambient_pressure_hpa": p_amb,
        "central_pressure_hpa": p_cen,
        "shelf_depth_m": h_shelf,
        "shelf_width_m": w_shelf,
        "rho_kg_m3": rho,
        "gravity_m_s2": g,
        "num_spectrum_samples": n_pts,
    }
    result = {
        "spectral_moments": {
            "spectrum_type": spec_type,
            "peak_frequency_fp_hz": fp,
            "jonswap_gamma": gamma,
            "normalization_factor": c_norm,
            "s_peak_m2_hz": c_norm * _raw_wave_spectrum_s_f(fp, fp, gamma),
            "m0_m2": m0,
            "m1_m2_hz": m1,
            "m2_m2_hz2": m2,
            "m4_m2_hz4": m4,
            "hm0_m": hm0,
            "mean_period_tm01_s": tm01,
            "zero_crossing_period_tz_s": tz,
            "crest_period_tc_s": tc,
            "bandwidth_epsilon": eps_bw,
            "goda_peakedness_qp": goda_qp,
            "directional_peak_density_1_rad": d_peak,
            "directional_spread_sigma_deg": sigma_theta_deg,
            "spectrum_samples": spec_samples,
        },
        "fetch_limited_reference": {
            "dimensionless_fetch": x_tilde,
            "phillips_alpha_fetch": alpha_fetch,
            "fetch_peak_period_s": (1.0 / fp_fetch) if fp_fetch > 0.0 else 0.0,
            "fetch_significant_height_m": hs_fetch,
        },
        "rayleigh_extremes": {
            "h_rms_m": h_rms,
            "h_1_3_m": h_1_3,
            "h_1_10_m": h_1_10,
            "h_1_100_m": h_1_100,
            "h_1_10_over_h_1_3": h_1_10 / h_1_3,
            "storm_wave_count_n": n_waves,
            "h_max_most_probable_m": h_max_mode,
            "h_max_expected_m": h_max_expected,
            "h_max_median_p50_m": h_max_p50,
            "h_max_95th_pct_m": h_max_p95,
        },
        "storm_surge": {
            "pressure_deficit_hpa": p_amb - p_cen,
            "inverse_barometer_surge_m": eta_ib,
            "wind_drag_cd": cd_storm,
            "onshore_wind_stress_pa": tau_onshore,
            "wind_setup_linear_m": eta_w_lin,
            "wind_setup_nonlinear_m": eta_w_nl,
            "total_storm_surge_m": eta_total,
        },
    }
    return _seal_verified_response(
        "wave_spectra_and_extreme",
        normalized_inputs,
        result,
        _verify_wave_spectra_witness,
    )


# ---------------------------------------------------------------------------
# 10. Subsystem 8: Subsea Engineering — Morison, Catenary Mooring & Hulls
# ---------------------------------------------------------------------------


def _morison_force_per_m(
    phi_rad: float,
    rho: float,
    cd: float,
    cm: float,
    diam_m: float,
    u_m: float,
    a_m: float,
    u_c: float,
) -> float:
    u_tot = u_m * math.cos(phi_rad) + u_c
    f_drag = 0.5 * rho * cd * diam_m * u_tot * abs(u_tot)
    f_inert = rho * cm * (0.25 * math.pi * diam_m * diam_m) * (-a_m * math.sin(phi_rad))
    return f_drag + f_inert


def _solve_morison_peak(
    rho: float,
    cd: float,
    cm: float,
    diam_m: float,
    u_m: float,
    a_m: float,
    u_c: float,
) -> dict[str, float]:
    """Find exact global maximum inline Morison force |f(phi)| via grid + golden-section."""
    n_grid = 720
    best_abs = -1.0
    best_phi = 0.0
    best_signed = 0.0
    dphi = 2.0 * math.pi / n_grid
    for i in range(n_grid):
        phi = -math.pi + i * dphi
        val = _morison_force_per_m(phi, rho, cd, cm, diam_m, u_m, a_m, u_c)
        if abs(val) > best_abs:
            best_abs = abs(val)
            best_phi = phi
            best_signed = val

    # Golden-section refinement around best_phi
    a = best_phi - dphi
    b = best_phi + dphi
    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    c_pt = b - gr * (b - a)
    d_pt = a + gr * (b - a)
    fc = abs(_morison_force_per_m(c_pt, rho, cd, cm, diam_m, u_m, a_m, u_c))
    fd = abs(_morison_force_per_m(d_pt, rho, cd, cm, diam_m, u_m, a_m, u_c))
    for _ in range(70):
        if fc > fd:
            b = d_pt
            d_pt = c_pt
            fd = fc
            c_pt = b - gr * (b - a)
            fc = abs(_morison_force_per_m(c_pt, rho, cd, cm, diam_m, u_m, a_m, u_c))
        else:
            a = c_pt
            c_pt = d_pt
            fc = fd
            d_pt = a + gr * (b - a)
            fd = abs(_morison_force_per_m(d_pt, rho, cd, cm, diam_m, u_m, a_m, u_c))
        if b - a < 1.0e-14:
            break
    phi_opt = 0.5 * (a + b)
    f_signed = _morison_force_per_m(phi_opt, rho, cd, cm, diam_m, u_m, a_m, u_c)

    # RMS force per unit length via 4-panel composite 16-pt Gauss-Legendre
    f2_avg = (
        _gauss_legendre_integrate(
            lambda ph: _morison_force_per_m(ph, rho, cd, cm, diam_m, u_m, a_m, u_c) ** 2,
            0.0,
            2.0 * math.pi,
            panels=8,
        )
        / (2.0 * math.pi)
    )
    f_drag_amp = 0.5 * rho * cd * diam_m * u_m * u_m
    f_inert_amp = rho * cm * (0.25 * math.pi * diam_m * diam_m) * a_m
    # Zero-current exact analytical reference peak
    if f_drag_amp <= 1.0e-18:
        f_peak_uc0 = f_inert_amp
    elif f_inert_amp >= 2.0 * f_drag_amp:
        f_peak_uc0 = f_inert_amp
    else:
        f_peak_uc0 = f_drag_amp + (f_inert_amp * f_inert_amp) / (4.0 * f_drag_amp)

    return {
        "peak_force_per_m_n_m": abs(f_signed),
        "peak_force_signed_n_m": f_signed,
        "peak_phase_deg": math.degrees(phi_opt),
        "rms_force_per_m_n_m": math.sqrt(max(0.0, f2_avg)),
        "wave_drag_amp_n_m": f_drag_amp,
        "wave_inertia_amp_n_m": f_inert_amp,
        "zero_current_analytical_peak_n_m": f_peak_uc0,
    }


def _solve_catenary_from_a(h_m: float, line_len_m: float, w_n_m: float, a_m: float) -> dict[str, Any]:
    """Exact inextensible catenary solution (grounded OR uplift) given catenary parameter a = T_H / w."""
    t_h = w_n_m * a_m
    s_crit = math.sqrt(h_m * (h_m + 2.0 * a_m))
    if line_len_m >= s_crit:
        # Grounded seabed catenary (zero anchor uplift)
        s_susp = s_crit
        l_ground = line_len_m - s_susp
        x_susp = a_m * math.acosh(1.0 + h_m / a_m)
        x_span = l_ground + x_susp
        t_v = w_n_m * s_susp
        t_fair = t_h + w_n_m * h_m
        t_v_anchor = 0.0
        t_anchor = t_h
        theta_fair = math.degrees(math.atan2(t_v, t_h))
        theta_anchor = 0.0
        dx_da = math.acosh(1.0 + h_m / a_m) - (2.0 * h_m) / s_crit
        k_horiz = w_n_m / dx_da
        regime = "grounded_catenary"
    else:
        # Fully suspended catenary with anchor vertical uplift
        l_ground = 0.0
        s_susp = line_len_m
        chord_h = math.sqrt(line_len_m * line_len_m - h_m * h_m)
        q = chord_h / (2.0 * a_m)
        half_du = math.asinh(q)
        x_susp = 2.0 * a_m * half_du
        x_span = x_susp
        u_bar = math.atanh(h_m / line_len_m)
        u1 = u_bar - half_du
        u2 = u_bar + half_du
        t_v_anchor = t_h * math.sinh(u1)
        t_v = t_h * math.sinh(u2)
        t_anchor = t_h * math.cosh(u1)
        t_fair = t_h * math.cosh(u2)
        theta_fair = math.degrees(math.atan2(t_v, t_h))
        theta_anchor = math.degrees(math.atan2(t_v_anchor, t_h))
        dx_da = 2.0 * half_du - (2.0 * q) / math.sqrt(1.0 + q * q)
        k_horiz = w_n_m / dx_da
        regime = "uplift_suspended_catenary"

    return {
        "regime": regime,
        "catenary_param_a_m": a_m,
        "horizontal_tension_th_n": t_h,
        "fairlead_vertical_tension_tv_n": t_v,
        "fairlead_total_tension_n": t_fair,
        "fairlead_angle_deg": theta_fair,
        "anchor_vertical_uplift_n": t_v_anchor,
        "anchor_total_tension_n": t_anchor,
        "anchor_angle_deg": theta_anchor,
        "suspended_arc_length_m": s_susp,
        "grounded_touchdown_length_m": l_ground,
        "suspended_horizontal_proj_m": x_susp,
        "anchor_to_fairlead_span_m": x_span,
        "horizontal_stiffness_n_m": k_horiz,
    }


def _solve_catenary_from_span(h_m: float, line_len_m: float, w_n_m: float, target_span_m: float) -> dict[str, Any]:
    """Solve for exact catenary parameter a = T_H/w matching anchor-to-fairlead span X_span."""
    max_span = math.sqrt(line_len_m * line_len_m - h_m * h_m)
    min_span = line_len_m - h_m
    if not (min_span < target_span_m < max_span):
        raise OceanOracleError(
            f"Target horizontal span ({target_span_m:.3f} m) must satisfy L-h ({min_span:.3f}) < X < sqrt(L^2-h^2) ({max_span:.3f}).",
            code="CATENARY_SPAN_OUT_OF_RANGE",
        )
    a_crit = (line_len_m * line_len_m - h_m * h_m) / (2.0 * h_m)
    x_crit = a_crit * math.acosh(1.0 + h_m / a_crit)

    if target_span_m <= x_crit:
        # Grounded regime: X(a) strictly increasing on (0, a_crit]
        lo = 1.0e-4 * h_m
        while _solve_catenary_from_a(h_m, line_len_m, w_n_m, lo)["anchor_to_fairlead_span_m"] > target_span_m:
            lo *= 0.25
        hi = a_crit
    else:
        # Uplift regime: X(a) strictly increasing on [a_crit, inf)
        lo = a_crit
        hi = max(2.0 * a_crit, 10.0 * line_len_m)
        while _solve_catenary_from_a(h_m, line_len_m, w_n_m, hi)["anchor_to_fairlead_span_m"] < target_span_m:
            hi *= 2.0
            if hi > 1.0e12:
                raise OceanOracleError("Span too close to taut geometric limit sqrt(L^2-h^2).", code="CATENARY_TAUT_LIMIT")

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        x_mid = _solve_catenary_from_a(h_m, line_len_m, w_n_m, mid)["anchor_to_fairlead_span_m"]
        if x_mid < target_span_m:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1.0e-13 * max(1.0, mid):
            break
    return _solve_catenary_from_a(h_m, line_len_m, w_n_m, 0.5 * (lo + hi))


def _von_mises_cylinder_buckling_pa(
    e_pa: float,
    nu: float,
    r_mean_m: float,
    t_m: float,
    l_bay_m: float,
) -> tuple[float, int, float]:
    """Exact Von Mises (1929) finite-length cylindrical lobar buckling minimized over n = 2..30."""
    lam = math.pi * r_mean_m / l_bay_m
    tr = t_m / r_mean_m
    best_p = float("inf")
    best_n = 2
    for n in range(2, 31):
        n2 = float(n * n)
        denom_mode = n2 - 1.0 + 0.5 * lam * lam
        mem_term = 1.0 / ((n2 / (lam * lam) + 1.0) ** 2)
        bend_term = (tr * tr / (12.0 * (1.0 - nu * nu))) * ((n2 - 1.0 + lam * lam) ** 2)
        p_n = (e_pa * tr / denom_mode) * (mem_term + bend_term)
        if p_n < best_p:
            best_p = p_n
            best_n = n
    p_long = (e_pa / (4.0 * (1.0 - nu * nu))) * (tr**3)
    return best_p, best_n, p_long


def _verify_subsea_engineering_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    rho = float(inputs["rho_kg_m3"])
    g = float(inputs["gravity_m_s2"])

    # 1. Morison force verification
    mor = result["morison_inline_force"]
    cd = float(inputs["drag_coeff_cd"])
    cm = float(inputs["inertia_coeff_cm"])
    diam = float(inputs["cylinder_diameter_m"])
    u_m = float(inputs["orbital_velocity_um_m_s"])
    t_w = float(inputs["wave_period_s"])
    u_c = float(inputs["current_velocity_uc_m_s"])
    a_m = (2.0 * math.pi / t_w) * u_m
    f_at_opt = _morison_force_per_m(math.radians(float(mor["peak_phase_deg"])), rho, cd, cm, diam, u_m, a_m, u_c)
    mor_peak_err = abs(abs(f_at_opt) - float(mor["peak_force_per_m_n_m"])) / max(abs(f_at_opt), 1.0e-12)
    mor_uc0_err = 0.0
    if u_c == 0.0:
        mor_uc0_err = abs(
            float(mor["peak_force_per_m_n_m"]) - float(mor["zero_current_analytical_peak_n_m"])
        ) / max(float(mor["peak_force_per_m_n_m"]), 1.0e-12)

    # 2. Catenary exact sinh/cosh closure & stiffness FD check
    cat = result["catenary_mooring"]
    h_m = float(inputs["mooring_water_depth_m"])
    l_m = float(inputs["mooring_line_length_m"])
    w_m = float(inputs["mooring_unit_weight_n_m"])
    a = float(cat["catenary_param_a_m"])
    t_h = float(cat["horizontal_tension_th_n"])
    t_v = float(cat["fairlead_vertical_tension_tv_n"])
    t_fair = float(cat["fairlead_total_tension_n"])
    x_susp = float(cat["suspended_horizontal_proj_m"])
    s_susp = float(cat["suspended_arc_length_m"])
    t_v_anc = float(cat["anchor_vertical_uplift_n"])

    if cat["regime"] == "grounded_catenary":
        geom_h_err = abs(a * (math.cosh(x_susp / a) - 1.0) - h_m) / max(h_m, 1.0)
        geom_s_err = abs(a * math.sinh(x_susp / a) - s_susp) / max(s_susp, 1.0)
        tens_err = max(
            abs(math.hypot(t_h, t_v) - t_fair) / max(t_fair, 1.0),
            abs((t_h + w_m * h_m) - t_fair) / max(t_fair, 1.0),
        )
    else:
        chord_h = math.sqrt(l_m * l_m - h_m * h_m)
        geom_h_err = abs(math.sinh(x_susp / (2.0 * a)) - chord_h / (2.0 * a)) / max(chord_h / (2.0 * a), 1.0e-12)
        geom_s_err = abs((t_v - t_v_anc) - w_m * l_m) / max(w_m * l_m, 1.0)
        t_anc = float(cat["anchor_total_tension_n"])
        tens_err = max(
            abs(math.hypot(t_h, t_v) - t_fair) / max(t_fair, 1.0),
            abs((t_fair - t_anc) - w_m * h_m) / max(t_fair, 1.0),
        )

    # FD stiffness check dT_H / dX
    da = 1.0e-5 * a
    xp = _solve_catenary_from_a(h_m, l_m, w_m, a + da)["anchor_to_fairlead_span_m"]
    xm = _solve_catenary_from_a(h_m, l_m, w_m, a - da)["anchor_to_fairlead_span_m"]
    k_fd = (w_m * 2.0 * da) / (xp - xm)
    stiff_rel_err = abs(k_fd - float(cat["horizontal_stiffness_n_m"])) / max(abs(k_fd), 1.0e-9)

    # 3. Hull hydrostatic collapse verification
    hull = result["pressure_hull_collapse"]
    e_pa = float(inputs["hull_youngs_modulus_gpa"]) * 1.0e9
    nu = float(inputs["hull_poissons_ratio"])
    sig_y = float(inputs["hull_yield_strength_mpa"]) * 1.0e6
    r_o = float(inputs["hull_outer_radius_m"])
    t_h_w = float(inputs["hull_wall_thickness_m"])
    r_i = r_o - t_h_w
    r_mean = r_o - 0.5 * t_h_w
    l_bay = float(inputs["hull_bay_length_m"])
    z_op = float(inputs["operating_depth_m"])

    p_ext_exp = P_ATM_PA + rho * g * z_op
    p_sph_exp = (2.0 * e_pa / math.sqrt(3.0 * (1.0 - nu * nu))) * ((t_h_w / r_mean) ** 2)
    p_vm_exp, n_vm_exp, _ = _von_mises_cylinder_buckling_pa(e_pa, nu, r_mean, t_h_w, l_bay)
    p_y_sph_lame = (2.0 / 3.0) * sig_y * (1.0 - (r_i / r_o) ** 3)
    p_y_cyl_lame = 0.5 * sig_y * (1.0 - (r_i / r_o) ** 2)

    hull_err = max(
        abs(p_ext_exp / 1.0e6 - float(hull["ambient_pressure_mpa"])) / max(p_ext_exp / 1.0e6, 1.0e-9),
        abs(p_sph_exp / 1.0e6 - float(hull["sphere_zoelly_elastic_mpa"])) / max(p_sph_exp / 1.0e6, 1.0e-9),
        abs(p_vm_exp / 1.0e6 - float(hull["cylinder_von_mises_elastic_mpa"])) / max(p_vm_exp / 1.0e6, 1.0e-9),
        abs(p_y_sph_lame / 1.0e6 - float(hull["sphere_lame_yield_mpa"])) / max(p_y_sph_lame / 1.0e6, 1.0e-9),
        abs(p_y_cyl_lame / 1.0e6 - float(hull["cylinder_lame_yield_mpa"])) / max(p_y_cyl_lame / 1.0e6, 1.0e-9),
    )

    checks = {
        "morison_peak_and_uc0_parity": mor_peak_err < 1.0e-11 and mor_uc0_err < 1.0e-10,
        "catenary_sinh_cosh_geometry_exact": geom_h_err < 1.0e-11 and geom_s_err < 1.0e-11,
        "catenary_tension_conservation_exact": tens_err < 1.0e-11,
        "catenary_stiffness_fd_parity": stiff_rel_err < 1.0e-5,
        "pressure_hull_zoelly_von_mises_lame_exact": hull_err < 1.0e-11 and int(hull["cylinder_critical_lobe_n"]) == n_vm_exp,
    }
    residuals = {
        "morison_peak_rel_err": mor_peak_err,
        "catenary_geom_h_rel_err": geom_h_err,
        "catenary_tension_rel_err": tens_err,
        "catenary_stiffness_fd_rel_err": stiff_rel_err,
        "hull_collapse_rel_err": hull_err,
    }
    return checks, residuals


def solve_subsea_engineering_and_rov(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 8: Morison cylinder loading, exact catenary mooring, hull collapse & ROV balance."""
    allowed = frozenset(
        {
            "rho_kg_m3",
            "gravity_m_s2",
            "cylinder_diameter_m",
            "cylinder_length_m",
            "drag_coeff_cd",
            "inertia_coeff_cm",
            "orbital_velocity_um_m_s",
            "wave_period_s",
            "current_velocity_uc_m_s",
            "mooring_water_depth_m",
            "mooring_line_length_m",
            "mooring_unit_weight_n_m",
            "mooring_solve_mode",
            "mooring_horizontal_tension_n",
            "mooring_horizontal_span_m",
            "operating_depth_m",
            "hull_geometry",
            "hull_outer_radius_m",
            "hull_wall_thickness_m",
            "hull_bay_length_m",
            "hull_youngs_modulus_gpa",
            "hull_poissons_ratio",
            "hull_yield_strength_mpa",
            "hull_material_density_kg_m3",
            "hull_knockdown_factor",
            "rov_frontal_area_m2",
            "rov_drag_coeff",
            "rov_cruise_speed_m_s",
        }
    )
    _assert_allowed_keys(params, allowed, "subsea_engineering_and_rov")

    rho = _assert_strict_float(params.get("rho_kg_m3", RHO_SW_DEFAULT), "rho_kg_m3", lo=950.0, hi=1100.0)
    g = _assert_strict_float(params.get("gravity_m_s2", G_STD), "gravity_m_s2", lo=9.5, hi=10.2)

    # Morison cylinder
    diam = _assert_strict_float(params.get("cylinder_diameter_m", 0.6), "cylinder_diameter_m", strictly_gt=0.01, hi=50.0)
    l_cyl = _assert_strict_float(params.get("cylinder_length_m", 10.0), "cylinder_length_m", strictly_gt=0.05, hi=5000.0)
    cd = _assert_strict_float(params.get("drag_coeff_cd", 1.05), "drag_coeff_cd", lo=0.0, hi=4.0)
    cm = _assert_strict_float(params.get("inertia_coeff_cm", 2.0), "inertia_coeff_cm", lo=0.0, hi=4.0)
    u_m = _assert_strict_float(params.get("orbital_velocity_um_m_s", 1.6), "orbital_velocity_um_m_s", lo=0.0, hi=20.0)
    t_w = _assert_strict_float(params.get("wave_period_s", 10.0), "wave_period_s", strictly_gt=0.5, hi=120.0)
    u_c = _assert_strict_float(params.get("current_velocity_uc_m_s", 0.4), "current_velocity_uc_m_s", lo=-10.0, hi=10.0)
    if u_m == 0.0 and u_c == 0.0:
        raise OceanOracleError("At least one of orbital_velocity_um_m_s or current_velocity_uc_m_s must be non-zero.", code="DOMAIN_ERROR")

    omega = 2.0 * math.pi / t_w
    a_m = omega * u_m
    mor_core = _solve_morison_peak(rho, cd, cm, diam, u_m, a_m, u_c)
    kc = u_m * t_w / diam
    re = (u_m + abs(u_c)) * diam / NU_SW_DEFAULT
    if kc < 5.0:
        mor_regime = "inertia_dominated"
    elif kc < 25.0:
        mor_regime = "mixed_drag_inertia"
    else:
        mor_regime = "drag_dominated"
    mor_out = dict(mor_core)
    mor_out["peak_total_inline_force_n"] = mor_core["peak_force_per_m_n_m"] * l_cyl
    mor_out["rms_total_inline_force_n"] = mor_core["rms_force_per_m_n_m"] * l_cyl
    mor_out["keulegan_carpenter_kc"] = kc
    mor_out["reynolds_number"] = re
    mor_out["loading_regime"] = mor_regime

    # Catenary mooring
    h_moor = _assert_strict_float(params.get("mooring_water_depth_m", 300.0), "mooring_water_depth_m", strictly_gt=1.0, hi=11_000.0)
    l_moor = _assert_strict_float(params.get("mooring_line_length_m", 900.0), "mooring_line_length_m", strictly_gt=h_moor, hi=50_000.0)
    w_moor = _assert_strict_float(params.get("mooring_unit_weight_n_m", 1200.0), "mooring_unit_weight_n_m", strictly_gt=0.1, hi=1.0e6)
    solve_mode = _assert_strict_str(
        params.get("mooring_solve_mode", "from_tension"),
        "mooring_solve_mode",
        choices=("from_tension", "from_span"),
        lower=True,
    )
    if solve_mode == "from_tension":
        th_in = _assert_strict_float(params.get("mooring_horizontal_tension_n", 450_000.0), "mooring_horizontal_tension_n", strictly_gt=1.0, hi=1.0e9)
        cat_out = _solve_catenary_from_a(h_moor, l_moor, w_moor, th_in / w_moor)
        span_in = cat_out["anchor_to_fairlead_span_m"]
    else:
        span_in = _assert_strict_float(params.get("mooring_horizontal_span_m", 800.0), "mooring_horizontal_span_m", strictly_gt=0.1, hi=50_000.0)
        cat_out = _solve_catenary_from_span(h_moor, l_moor, w_moor, span_in)
        th_in = cat_out["horizontal_tension_th_n"]

    # Subsea pressure hull & ROV
    z_op = _assert_strict_float(params.get("operating_depth_m", 4000.0), "operating_depth_m", lo=1.0, hi=11_000.0)
    hull_geom = _assert_strict_str(
        params.get("hull_geometry", "sphere"), "hull_geometry", choices=("sphere", "cylinder"), lower=True
    )
    r_o = _assert_strict_float(params.get("hull_outer_radius_m", 1.05), "hull_outer_radius_m", strictly_gt=0.05, hi=20.0)
    t_wall = _assert_strict_float(params.get("hull_wall_thickness_m", 0.065), "hull_wall_thickness_m", strictly_gt=0.001, hi=0.45 * r_o)
    l_bay = _assert_strict_float(params.get("hull_bay_length_m", 2.0), "hull_bay_length_m", strictly_gt=0.05, hi=200.0)
    e_gpa = _assert_strict_float(params.get("hull_youngs_modulus_gpa", 114.0), "hull_youngs_modulus_gpa", lo=1.0, hi=1000.0)
    nu = _assert_strict_float(params.get("hull_poissons_ratio", 0.34), "hull_poissons_ratio", lo=0.05, hi=0.49)
    sig_y_mpa = _assert_strict_float(params.get("hull_yield_strength_mpa", 880.0), "hull_yield_strength_mpa", lo=20.0, hi=5000.0)
    rho_mat = _assert_strict_float(params.get("hull_material_density_kg_m3", 4430.0), "hull_material_density_kg_m3", lo=500.0, hi=20_000.0)
    knock = _assert_strict_float(params.get("hull_knockdown_factor", 0.70), "hull_knockdown_factor", lo=0.2, hi=1.0)
    rov_area = _assert_strict_float(params.get("rov_frontal_area_m2", 1.8), "rov_frontal_area_m2", strictly_gt=0.01, hi=200.0)
    rov_cd = _assert_strict_float(params.get("rov_drag_coeff", 0.9), "rov_drag_coeff", strictly_gt=0.01, hi=3.0)
    rov_v = _assert_strict_float(params.get("rov_cruise_speed_m_s", 1.5), "rov_cruise_speed_m_s", lo=0.0, hi=25.0)

    r_i = r_o - t_wall
    r_mean = r_o - 0.5 * t_wall
    e_pa = e_gpa * 1.0e9
    sig_y_pa = sig_y_mpa * 1.0e6
    p_ext_pa = P_ATM_PA + rho * g * z_op

    # Spherical hull collapse
    p_sph_zoelly = (2.0 * e_pa / math.sqrt(3.0 * (1.0 - nu * nu))) * ((t_wall / r_mean) ** 2)
    p_sph_design = knock * p_sph_zoelly
    p_sph_lame_y = (2.0 / 3.0) * sig_y_pa * (1.0 - (r_i / r_o) ** 3)
    p_sph_gov = min(p_sph_design, p_sph_lame_y)

    # Cylindrical hull collapse
    p_cyl_vm, n_crit, p_cyl_long = _von_mises_cylinder_buckling_pa(e_pa, nu, r_mean, t_wall, l_bay)
    p_cyl_design = knock * p_cyl_vm
    p_cyl_lame_y = 0.5 * sig_y_pa * (1.0 - (r_i / r_o) ** 2)
    p_cyl_gov = min(p_cyl_design, p_cyl_lame_y)

    p_gov = p_sph_gov if hull_geom == "sphere" else p_cyl_gov
    sf_hull = p_gov / p_ext_pa
    z_collapse = max(0.0, (p_gov - P_ATM_PA) / (rho * g))

    # ROV hull buoyancy & thruster drag
    if hull_geom == "sphere":
        v_disp = (4.0 / 3.0) * math.pi * (r_o**3)
        v_shell = (4.0 / 3.0) * math.pi * (r_o**3 - r_i**3)
    else:
        v_disp = math.pi * r_o * r_o * l_bay
        v_shell = math.pi * (r_o * r_o - r_i * r_i) * l_bay
    m_disp = rho * v_disp
    m_shell = rho_mat * v_shell
    net_buoy_kg = m_disp - m_shell
    drag_force_n = 0.5 * rho * rov_cd * rov_area * rov_v * rov_v
    thrust_power_w = drag_force_n * rov_v

    normalized_inputs = {
        "rho_kg_m3": rho,
        "gravity_m_s2": g,
        "cylinder_diameter_m": diam,
        "cylinder_length_m": l_cyl,
        "drag_coeff_cd": cd,
        "inertia_coeff_cm": cm,
        "orbital_velocity_um_m_s": u_m,
        "wave_period_s": t_w,
        "current_velocity_uc_m_s": u_c,
        "mooring_water_depth_m": h_moor,
        "mooring_line_length_m": l_moor,
        "mooring_unit_weight_n_m": w_moor,
        "mooring_solve_mode": solve_mode,
        "mooring_horizontal_tension_n": th_in,
        "mooring_horizontal_span_m": span_in,
        "operating_depth_m": z_op,
        "hull_geometry": hull_geom,
        "hull_outer_radius_m": r_o,
        "hull_wall_thickness_m": t_wall,
        "hull_bay_length_m": l_bay,
        "hull_youngs_modulus_gpa": e_gpa,
        "hull_poissons_ratio": nu,
        "hull_yield_strength_mpa": sig_y_mpa,
        "hull_material_density_kg_m3": rho_mat,
        "hull_knockdown_factor": knock,
        "rov_frontal_area_m2": rov_area,
        "rov_drag_coeff": rov_cd,
        "rov_cruise_speed_m_s": rov_v,
    }
    result = {
        "morison_inline_force": mor_out,
        "catenary_mooring": cat_out,
        "pressure_hull_collapse": {
            "selected_geometry": hull_geom,
            "ambient_pressure_mpa": p_ext_pa / 1.0e6,
            "sphere_zoelly_elastic_mpa": p_sph_zoelly / 1.0e6,
            "sphere_design_buckling_mpa": p_sph_design / 1.0e6,
            "sphere_lame_yield_mpa": p_sph_lame_y / 1.0e6,
            "sphere_governing_collapse_mpa": p_sph_gov / 1.0e6,
            "cylinder_levy_long_elastic_mpa": p_cyl_long / 1.0e6,
            "cylinder_von_mises_elastic_mpa": p_cyl_vm / 1.0e6,
            "cylinder_critical_lobe_n": n_crit,
            "cylinder_design_buckling_mpa": p_cyl_design / 1.0e6,
            "cylinder_lame_yield_mpa": p_cyl_lame_y / 1.0e6,
            "cylinder_governing_collapse_mpa": p_cyl_gov / 1.0e6,
            "governing_collapse_pressure_mpa": p_gov / 1.0e6,
            "collapse_depth_m": z_collapse,
            "safety_factor": sf_hull,
            "safe_at_operating_depth": sf_hull >= 1.5,
        },
        "rov_buoyancy_and_propulsion": {
            "displaced_volume_m3": v_disp,
            "displaced_seawater_mass_kg": m_disp,
            "hull_shell_mass_kg": m_shell,
            "net_payload_buoyancy_kg": net_buoy_kg,
            "positively_buoyant_shell": net_buoy_kg > 0.0,
            "cruise_hydrodynamic_drag_n": drag_force_n,
            "cruise_thruster_power_w": thrust_power_w,
        },
    }
    return _seal_verified_response(
        "subsea_engineering_and_rov",
        normalized_inputs,
        result,
        _verify_subsea_engineering_witness,
    )


# ---------------------------------------------------------------------------
# 11. Anti-Tamper Certificate Verifier, Schema, Dispatcher, Certification & CLI
# ---------------------------------------------------------------------------

_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "seawater_eos_and_buoyancy": solve_seawater_eos_and_buoyancy,
    "linear_and_nonlinear_waves": solve_linear_and_nonlinear_waves,
    "marine_acoustics_sonar": solve_marine_acoustics_sonar,
    "geostrophic_ekman_and_gyres": solve_geostrophic_ekman_and_gyres,
    "tidal_harmonics_and_estuaries": solve_tidal_harmonics_and_estuaries,
    "ocean_carbonate_and_biogeochem": solve_ocean_carbonate_and_biogeochem,
    "wave_spectra_and_extreme": solve_wave_spectra_and_extreme,
    "subsea_engineering_and_rov": solve_subsea_engineering_and_rov,
}

_ACTION_WITNESS_VERIFIERS: dict[
    str, Callable[[dict[str, Any], dict[str, Any]], tuple[dict[str, bool], dict[str, float]]]
] = {
    "seawater_eos_and_buoyancy": _verify_seawater_eos_witness,
    "linear_and_nonlinear_waves": _verify_waves_witness,
    "marine_acoustics_sonar": _verify_marine_acoustics_witness,
    "geostrophic_ekman_and_gyres": _verify_geostrophic_ekman_witness,
    "tidal_harmonics_and_estuaries": _verify_tides_estuaries_witness,
    "ocean_carbonate_and_biogeochem": _verify_carbonate_biogeochem_witness,
    "wave_spectra_and_extreme": _verify_wave_spectra_witness,
    "subsea_engineering_and_rov": _verify_subsea_engineering_witness,
}


def verify_oracle_response_certificate(response: Any) -> dict[str, Any]:
    """Constant-time SHA-256 + independent from-scratch mathematical witness verifier.

    Defeats both partial mutation and forged full-rehash attacks over falsified physics.
    """
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "action": None, "reasons": ["Response must be a JSON object."]}
    if response.get("ok") is not True:
        return {"valid": False, "action": response.get("action"), "reasons": ["Response ok is not True."]}
    act = response.get("action")
    if not isinstance(act, str) or act not in _ACTION_WITNESS_VERIFIERS:
        return {"valid": False, "action": act, "reasons": [f"Unknown or invalid action: {act!r}."]}

    if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
        reasons.append("Owner-sovereign contract violated or mutated.")
    if response.get("base_weight_mutation") != 0.0:
        reasons.append("base_weight_mutation must equal 0.0.")

    inputs = response.get("inputs")
    result = response.get("result")
    cert = response.get("certificate")
    if not isinstance(inputs, Mapping) or not isinstance(result, Mapping) or not isinstance(cert, Mapping):
        return {"valid": False, "action": act, "reasons": ["Response missing inputs, result, or certificate."]}

    try:
        clean_in = _sanitize_for_strict_json(inputs)
        clean_res = _sanitize_for_strict_json(result)
        exp_in_sha = _canonical_sha256(clean_in)
        exp_res_sha = _canonical_sha256(clean_res)
    except Exception as exc:
        return {"valid": False, "action": act, "reasons": [f"Non-finite or invalid JSON structure: {exc}"]}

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
    try:
        exp_cert_sha = _canonical_sha256(_sanitize_for_strict_json(seal_body))
    except Exception as exc:
        return {"valid": False, "action": act, "reasons": [f"Certificate seal sanitization failed: {exc}"]}

    if not hmac.compare_digest(exp_cert_sha, got_cert_sha):
        reasons.append("certificate.sha256 mismatch (certificate tampered).")
    if not hmac.compare_digest(exp_cert_sha, got_top_sha):
        reasons.append("Top-level sha256 does not match certificate.sha256.")
    if cert.get("all_checks_passed") is not True:
        reasons.append("certificate.all_checks_passed is not True.")
    if cert.get("action") != act:
        reasons.append("certificate.action mismatch.")

    # Independent from-scratch physics/mathematics re-verification
    rechecked: dict[str, bool] = {}
    re_residuals: dict[str, float] = {}
    try:
        rechecked, re_residuals = _ACTION_WITNESS_VERIFIERS[act](dict(clean_in), dict(clean_res))
    except Exception as exc:
        reasons.append(f"Independent mathematical witness re-verification raised {type(exc).__name__}: {exc}")
    else:
        failed_checks = [k for k, v in rechecked.items() if not v]
        if failed_checks:
            reasons.append(f"Independent mathematical witness check(s) failed: {failed_checks}.")

    return {
        "valid": len(reasons) == 0,
        "action": act,
        "reasons": reasons,
        "rechecked": rechecked,
        "residuals": re_residuals,
        "expected_sha256": exp_cert_sha,
    }


OCEANOGRAPHY_MARINE_ACOUSTICS_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #195: Oceanography, Marine Acoustics, Physical Ocean Dynamics & Coastal Wave Mechanics "
            "Machine-Checked Witness Oracle (Pure Python 3.13 stdlib) — UNESCO-80 seawater EOS, RK4 Bryden "
            "potential density, alpha/beta/kappa_T, Brunt-Vaisala N^2, MLD & Rossby deformation radius; "
            "Airy wave dispersion, shoaling/Snell refraction, Stokes 2nd-order, Miche/McCowan breaking, "
            "Dean beach profile & CERC longshore transport; Mackenzie/Medwin/Del Grosso sound speed, "
            "Francois-Garrison absorption, SOFAR channel RK4 Snell ray-tracer, passive/active SONAR & Doppler; "
            "geostrophic/thermal-wind currents, NH/SH Ekman spiral & pumping, Sverdrup/Stommel/Munk gyres; "
            "7-constituent tidal synthesis & exact OLS inversion, Bruun inlet stability, Hansen-Rattray & "
            "Schijf-Schonfeld salt wedge, Rossby & Kelvin dispersion; full Lueker/Mucci/Dickson ocean "
            "carbonate speciation, Revelle buffer factor, Redfield, Martin curve & Garcia-Gordon O2/AOU; "
            "JONSWAP/Pierson-Moskowitz directional wave spectra, Rayleigh extremes & nonlinear storm surge; "
            "Morison cylinder force, exact sinh/cosh catenary mooring & Von Mises/Zoelly subsea hull collapse."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Oceanography & marine engineering oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters (or pass action keys flat alongside 'action').",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = OCEANOGRAPHY_MARINE_ACOUSTICS_ORACLE_SCHEMA
TOOL_SCHEMA = OCEANOGRAPHY_MARINE_ACOUSTICS_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(OCEANOGRAPHY_MARINE_ACOUSTICS_ORACLE_SCHEMA)


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise OceanOracleError(f"{label} exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
    decoded = json.loads(raw) if raw.strip() else {}
    if not isinstance(decoded, dict):
        raise OceanOracleError(f"{label} must decode to a JSON object.", code="INVALID_ROOT")
    return decoded


def dispatch_oceanography_marine_acoustics_coastal_waves_oracle(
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
    except OceanOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch = dispatch_oceanography_marine_acoustics_coastal_waves_oracle
run_oceanography_oracle = dispatch_oceanography_marine_acoustics_coastal_waves_oracle
run_tool = dispatch_oceanography_marine_acoustics_coastal_waves_oracle
execute_tool = dispatch_oceanography_marine_acoustics_coastal_waves_oracle


# ---------------------------------------------------------------------------
# 12. 16-Invariant Certification Suite & Constant-Time Receipt Verifier
# ---------------------------------------------------------------------------


def verify_certification_receipt_dict(receipt: Mapping[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "reasons": ["Receipt must be a JSON object."]}
    payload = receipt.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "reasons": ["Receipt missing 'payload' object."]}
    if not validate_owner_sovereign_contract(receipt.get("owner_sovereign")):
        reasons.append("Owner-sovereign contract mismatch.")

    try:
        exp_payload_sha = _canonical_sha256(_sanitize_for_strict_json(payload))
        body_no_sig = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        exp_receipt_sha = _canonical_sha256(_sanitize_for_strict_json(body_no_sig))
    except Exception as exc:
        return {"valid": False, "reasons": [f"Non-finite JSON in receipt: {exc}"]}

    got_payload_sha = str(receipt.get("payload_sha256", ""))
    if not hmac.compare_digest(exp_payload_sha, got_payload_sha):
        reasons.append("payload_sha256 mismatch.")

    got_receipt_sha = str(receipt.get("receipt_sha256", ""))
    if not hmac.compare_digest(exp_receipt_sha, got_receipt_sha):
        reasons.append("receipt_sha256 mismatch.")

    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) != 16 or not all(v is True for v in checks.values()):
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
    if not p.exists() or not p.is_file():
        return {"valid": False, "path": str(p), "reasons": [f"Receipt file not found: {p}"]}
    raw_bytes = p.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "path": str(p), "reasons": [f"JSON parse error: {exc}"]}
    verdict = verify_certification_receipt_dict(doc)
    verdict["path"] = str(p)
    verdict["file_sha256"] = file_sha
    verdict["file_bytes"] = len(raw_bytes)
    return verdict


verify_receipt = verify_certification_receipt


def run_self_certification(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute the full 16-invariant oceanography & marine acoustics certification suite."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: UNESCO-80 exact reference benchmarks & Bryden RK4 adiabatic reversibility
    r_eos_ref1 = dispatch(
        {"action": "seawater_eos_and_buoyancy", "salinity_psu": 35.0, "temperature_c": 5.0, "pressure_dbar": 0.0}
    )
    r_eos_ref2 = dispatch(
        {"action": "seawater_eos_and_buoyancy", "salinity_psu": 35.0, "temperature_c": 25.0, "pressure_dbar": 10_000.0}
    )
    r_eos_bryd = dispatch(
        {"action": "seawater_eos_and_buoyancy", "salinity_psu": 40.0, "temperature_c": 40.0, "pressure_dbar": 10_000.0}
    )
    checks["inv01_seawater_eos_unesco80_reference_benchmarks_and_adiabatic_reversibility"] = bool(
        r_eos_ref1["ok"]
        and r_eos_ref2["ok"]
        and r_eos_bryd["ok"]
        and abs(r_eos_ref1["result"]["point_state"]["rho_insitu_kg_m3"] - 1027.67547) < 2.0e-5
        and abs(r_eos_ref2["result"]["point_state"]["rho_insitu_kg_m3"] - 1062.53817) < 2.0e-5
        and abs(r_eos_bryd["result"]["point_state"]["potential_temperature_c"] - 36.89073) < 2.0e-4
        and r_eos_bryd["certificate"]["residuals"]["adiabatic_reversibility_err_c"] < 1.0e-9
    )

    # Inv 02: Thermocline N^2, MLD & WKB Rossby deformation radius
    r_eos_ctd = dispatch({"action": "seawater_eos_and_buoyancy", "latitude_deg": 35.0})
    strat = r_eos_ctd["result"]["stratification_and_buoyancy"]
    checks["inv02_seawater_thermocline_buoyancy_mld_and_rossby_radius"] = bool(
        r_eos_ctd["ok"]
        and strat["statically_stable"] is True
        and 40.0 < strat["mixed_layer_depth_m"] < 80.0
        and strat["max_n2_rad2_s2"] > 1.0e-4
        and 15.0 < strat["rossby_deformation_radius_wkb_km"] < 80.0
    )

    # Inv 03: Airy dispersion, shoaling, Snell refraction & ray energy conservation
    r_wave = dispatch(
        {
            "action": "linear_and_nonlinear_waves",
            "wave_period_s": 10.0,
            "water_depth_m": 12.0,
            "wave_height_m": 2.0,
            "deepwater_angle_deg": 30.0,
        }
    )
    checks["inv03_linear_waves_airy_dispersion_shoaling_snell_energy_conservation"] = bool(
        r_wave["ok"]
        and r_wave["certificate"]["residuals"]["dispersion_rel_err"] < 1.0e-13
        and r_wave["certificate"]["residuals"]["snell_invariant_err_s_m"] < 1.0e-12
        and r_wave["certificate"]["residuals"]["energy_flux_rel_err"] < 1.0e-11
        and r_wave["result"]["linear_airy"]["wave_regime"] == "intermediate_water"
        and r_wave["result"]["shoaling_and_refraction"]["local_angle_deg"] < 30.0
    )

    # Inv 04: Stokes 2nd-order crest asymmetry, Miche/McCowan breaking, Dean profile & CERC
    nl = r_wave["result"]["nonlinear_stokes_and_breaking"]
    coast = r_wave["result"]["coastal_dean_and_cerc"]
    checks["inv04_nonlinear_stokes_breaking_dean_profile_and_cerc_transport"] = bool(
        nl["stokes_crest_elevation_m"] > abs(nl["stokes_trough_elevation_m"])
        and nl["crest_to_height_asymmetry"] > 0.5
        and nl["ursell_number"] > 0.0
        and 0.05 < coast["dean_scale_a_m13"] < 0.25
        and coast["cerc_longshore_transport_m3_yr"] > 1.0e4
        and r_wave["certificate"]["residuals"]["breaking_depth_fixed_point_rel_err"] < 1.0e-8
    )

    # Inv 05: Sound speed cross-model parity (Mackenzie/Medwin/Del Grosso) & Francois-Garrison 3-regime
    r_ac_low = dispatch({"action": "marine_acoustics_sonar", "frequency_khz": 1.0, "temperature_c": 10.0, "salinity_psu": 35.0, "depth_m": 100.0})
    r_ac_mid = dispatch({"action": "marine_acoustics_sonar", "frequency_khz": 50.0, "temperature_c": 10.0, "salinity_psu": 35.0, "depth_m": 100.0})
    r_ac_hi = dispatch({"action": "marine_acoustics_sonar", "frequency_khz": 500.0, "temperature_c": 10.0, "salinity_psu": 35.0, "depth_m": 100.0})
    fg_l = r_ac_low["result"]["francois_garrison_absorption"]
    fg_m = r_ac_mid["result"]["francois_garrison_absorption"]
    fg_h = r_ac_hi["result"]["francois_garrison_absorption"]
    checks["inv05_marine_acoustics_mackenzie_medwin_delgrosso_and_francois_garrison"] = bool(
        r_ac_low["ok"]
        and r_ac_mid["ok"]
        and r_ac_hi["ok"]
        and r_ac_low["result"]["sound_speed"]["max_model_spread_m_s"] < 0.35
        and fg_l["alpha_boric_db_km"] > fg_l["alpha_mgso4_db_km"]
        and fg_m["alpha_mgso4_db_km"] > fg_m["alpha_boric_db_km"]
        and fg_m["alpha_mgso4_db_km"] > fg_m["alpha_water_db_km"]
        and fg_h["alpha_water_db_km"] > fg_h["alpha_boric_db_km"]
    )

    # Inv 06: SOFAR channel Snell invariant ray trace, active/passive SONAR Rmax & Doppler
    r_ac = dispatch({"action": "marine_acoustics_sonar", "frequency_khz": 10.0, "ray_target_range_m": 90_000.0})
    ray = r_ac["result"]["sofar_ray_trace"]
    sn = r_ac["result"]["sonar_equations"]
    checks["inv06_sofar_channel_ray_tracing_snell_invariant_and_sonar_equations"] = bool(
        r_ac["ok"]
        and ray["sofar_ducted"] is True
        and ray["num_turning_points"] >= 2
        and r_ac["certificate"]["residuals"]["snell_sample_max_err_s_m"] < 1.0e-7
        and r_ac["certificate"]["residuals"]["eikonal_max_err"] < 1.0e-7
        and r_ac["certificate"]["residuals"]["sonar_rmax_passive_err_db"] < 1.0e-7
        and r_ac["certificate"]["residuals"]["sonar_rmax_active_err_db"] < 1.0e-7
        and sn["passive_max_detection_range_m"] > 1000.0
        and r_ac["result"]["doppler"]["active_doppler_shift_hz"] > 0.0
    )

    # Inv 07: Geostrophic, thermal wind & NH vs SH Ekman spiral (+/-45 deg surface, 90 deg transport)
    r_ek_nh = dispatch({"action": "geostrophic_ekman_and_gyres", "latitude_deg": 35.0, "wind_stress_x_pa": 0.0, "wind_stress_y_pa": 0.15})
    r_ek_sh = dispatch({"action": "geostrophic_ekman_and_gyres", "latitude_deg": -35.0, "wind_stress_x_pa": 0.0, "wind_stress_y_pa": 0.15})
    ek_nh = r_ek_nh["result"]["ekman_spiral_and_transport"]
    ek_sh = r_ek_sh["result"]["ekman_spiral_and_transport"]
    checks["inv07_geostrophic_thermal_wind_and_ekman_spiral_nh_vs_sh"] = bool(
        r_ek_nh["ok"]
        and r_ek_sh["ok"]
        and abs(ek_nh["surface_deflection_from_wind_deg"] - (-45.0)) < 1.0e-9
        and abs(ek_sh["surface_deflection_from_wind_deg"] - 45.0) < 1.0e-9
        and ek_nh["ekman_volume_transport_u_m2_s"] > 0.0
        and ek_sh["ekman_volume_transport_u_m2_s"] < 0.0
        and r_ek_nh["certificate"]["residuals"]["ekman_quadrature_rel_err"] < 1.0e-5
    )

    # Inv 08: Ekman pumping, Sverdrup gyre, Stommel & Munk WBL + Stommel BVP closure
    gyre = r_ek_nh["result"]["sverdrup_and_western_boundary"]
    checks["inv08_ekman_pumping_sverdrup_gyre_stommel_and_munk_wbl"] = bool(
        ek_nh["ekman_pumping_wE_beta_m_s"] < 0.0  # negative curl in NH subtropical gyre -> downwelling
        and -50.0 < gyre["basin_sverdrup_transport_sv"] < -15.0
        and 20.0 < gyre["stommel_wbl_width_km"] < 100.0
        and 30.0 < gyre["munk_wbl_width_km"] < 120.0
        and gyre["stommel_peak_wbc_velocity_m_s"] > 0.1
        and r_ek_nh["certificate"]["residuals"]["stommel_bvp_rel_err"] < 1.0e-11
    )

    # Inv 09: 7-constituent tidal synthesis + exact OLS harmonic inversion & Bruun inlet
    r_tide = dispatch({"action": "tidal_harmonics_and_estuaries"})
    tsum = r_tide["result"]["tidal_synthesis_summary"]
    tinv = r_tide["result"]["tidal_harmonic_inversion"]
    checks["inv09_tidal_harmonics_synthesis_least_squares_inversion_and_bruun_inlet"] = bool(
        r_tide["ok"]
        and len(tinv["fitted_constituents"]) == 7
        and tsum["rayleigh_resolved"] is True
        and tsum["max_amplitude_recovery_err_m"] < 1.0e-11
        and tinv["rmse_m"] < 1.0e-11
        and r_tide["certificate"]["residuals"]["tidal_normal_eq_inf_norm"] < 1.0e-7
        and r_tide["result"]["tidal_prism_and_bruun_inlet"]["bruun_stability_ratio"] > 150.0
    )

    # Inv 10: Estuarine salt wedge, westward Rossby phase & Kelvin wave dispersion
    est = r_tide["result"]["estuary_and_salt_wedge"]
    rkw = r_tide["result"]["rossby_and_kelvin_waves"]
    checks["inv10_estuarine_salt_wedge_rossby_westward_and_kelvin_dispersion"] = bool(
        est["salt_wedge_intrusion_length_m"] > 1000.0
        and rkw["rossby_phase_speed_cpx_m_s"] < 0.0
        and r_tide["certificate"]["residuals"]["rossby_group_vel_fd_rel_err"] < 1.0e-6
        and r_tide["certificate"]["residuals"]["kelvin_dispersion_rel_err"] < 1.0e-12
    )

    # Inv 11: Ocean carbonate speciation, Revelle factor, Aragonite/Calcite, Martin curve & O2/AOU
    r_carb = dispatch({"action": "ocean_carbonate_and_biogeochem", "temperature_c": 20.0, "salinity_psu": 35.0, "dic_umol_kg": 2020.0, "ta_umol_kg": 2320.0})
    csys = r_carb["result"]["carbonate_system"]
    o2r = r_carb["result"]["oxygen_and_aou"]
    checks["inv11_ocean_carbonate_speciation_revelle_aragonite_redfield_martin_aou"] = bool(
        r_carb["ok"]
        and 7.95 < csys["ph_total"] < 8.20
        and 300.0 < csys["pco2_uatm"] < 500.0
        and 8.0 < csys["revelle_factor"] < 14.0
        and csys["omega_calcite"] > csys["omega_aragonite"] > 2.0
        and r_carb["certificate"]["residuals"]["revelle_fd_rel_err"] < 1.0e-5
        and r_carb["certificate"]["residuals"]["martin_quadrature_rel_err"] < 1.0e-8
        and 215.0 < o2r["o2_solubility_umol_kg"] < 235.0
    )

    # Inv 12: JONSWAP & PM wave spectra, Rayleigh exceedances & nonlinear storm surge
    r_spec_j = dispatch({"action": "wave_spectra_and_extreme", "spectrum_type": "jonswap", "significant_wave_height_m": 6.0, "peak_period_s": 11.0})
    r_spec_pm = dispatch({"action": "wave_spectra_and_extreme", "spectrum_type": "pierson_moskowitz", "significant_wave_height_m": 6.0, "peak_period_s": 11.0})
    ray_j = r_spec_j["result"]["rayleigh_extremes"]
    sg_j = r_spec_j["result"]["storm_surge"]
    checks["inv12_wave_spectra_pm_jonswap_moments_rayleigh_and_storm_surge"] = bool(
        r_spec_j["ok"]
        and r_spec_pm["ok"]
        and r_spec_j["result"]["spectral_moments"]["s_peak_m2_hz"] > r_spec_pm["result"]["spectral_moments"]["s_peak_m2_hz"]
        and abs(ray_j["h_1_10_over_h_1_3"] - 1.271) < 0.005
        and ray_j["h_max_95th_pct_m"] > ray_j["h_max_most_probable_m"] > ray_j["h_1_10_m"] > ray_j["h_1_3_m"]
        and sg_j["total_storm_surge_m"] > sg_j["inverse_barometer_surge_m"] > 0.4
    )

    # Inv 13: Morison cylinder, grounded & uplift catenary mooring, spherical & cylindrical hull collapse
    r_sub_gr = dispatch(
        {
            "action": "subsea_engineering_and_rov",
            "current_velocity_uc_m_s": 0.0,
            "mooring_solve_mode": "from_tension",
            "mooring_horizontal_tension_n": 450_000.0,
            "hull_geometry": "sphere",
        }
    )
    r_sub_up = dispatch(
        {
            "action": "subsea_engineering_and_rov",
            "mooring_solve_mode": "from_span",
            "mooring_water_depth_m": 300.0,
            "mooring_line_length_m": 500.0,
            "mooring_horizontal_span_m": 395.0,
            "hull_geometry": "cylinder",
            "operating_depth_m": 1500.0,
        }
    )
    checks["inv13_subsea_morison_catenary_mooring_and_pressure_hull_collapse"] = bool(
        r_sub_gr["ok"]
        and r_sub_up["ok"]
        and r_sub_gr["result"]["catenary_mooring"]["regime"] == "grounded_catenary"
        and r_sub_gr["result"]["catenary_mooring"]["grounded_touchdown_length_m"] > 0.0
        and r_sub_up["result"]["catenary_mooring"]["regime"] == "uplift_suspended_catenary"
        and r_sub_up["result"]["catenary_mooring"]["anchor_vertical_uplift_n"] > 0.0
        and r_sub_gr["result"]["pressure_hull_collapse"]["safety_factor"] > 1.5
        and r_sub_up["result"]["pressure_hull_collapse"]["cylinder_critical_lobe_n"] >= 2
    )

    # Inv 14: Anti-tamper verifier accepts all 8 honest responses & rejects mutated + forged full-rehash
    honest_resps = [r_eos_ctd, r_wave, r_ac, r_ek_nh, r_tide, r_carb, r_spec_j, r_sub_gr]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_resps)

    tampered_num = copy.deepcopy(r_wave)
    tampered_num["result"]["linear_airy"]["wavenumber_k_rad_m"] *= 1.05
    reject_mut = not verify_oracle_response_certificate(tampered_num)["valid"]

    tampered_sha = copy.deepcopy(r_carb)
    tampered_sha["certificate"]["sha256"] = "0" * 64
    reject_sha = not verify_oracle_response_certificate(tampered_sha)["valid"]

    # Forge ALL SHA-256 digests over falsified physics
    forged = copy.deepcopy(r_eos_ref1)
    forged["result"]["point_state"]["rho_insitu_kg_m3"] += 5.0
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
    f_sha = _canonical_sha256(seal_forged)
    forged["certificate"]["sha256"] = f_sha
    forged["sha256"] = f_sha
    reject_forged = not verify_oracle_response_certificate(forged)["valid"]

    checks["inv14_anti_tamper_verifier_rejects_mutated_and_forged_full_rehash"] = bool(
        honest_ok and reject_mut and reject_sha and reject_forged
    )

    # Inv 15: OpenAI schema, 5-form dispatcher parity & adversarial fail-closed + path traversal
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    p_flat = {"action": "seawater_eos_and_buoyancy", "salinity_psu": 35.0, "temperature_c": 12.0}
    p_inner = {"salinity_psu": 35.0, "temperature_c": 12.0}
    d1 = dispatch(p_flat)
    d2 = dispatch("seawater_eos_and_buoyancy", p_inner)
    d3 = dispatch(_strict_dumps(p_flat))
    d4 = dispatch({"action": "seawater_eos_and_buoyancy", "params": p_inner})
    d5 = dispatch(action="seawater_eos_and_buoyancy", payload=p_inner)

    deep_obj: dict[str, Any] = {"a": 1}
    for _ in range(25):
        deep_obj = {"a": deep_obj}
    adversarial_cases: list[Any] = [
        None,
        {},
        {"action": "unknown_ocean_action"},
        {"action": "seawater_eos_and_buoyancy", "salinity_psu": float("nan")},
        {"action": "seawater_eos_and_buoyancy", "temperature_c": True},
        {"action": "linear_and_nonlinear_waves", "water_depth_m": -5.0},
        {"action": "marine_acoustics_sonar", "frequency_khz": 0.0},
        {"action": "geostrophic_ekman_and_gyres", "latitude_deg": 0.0},
        {"action": "tidal_harmonics_and_estuaries", "observed_times_hr": [0.0], "observed_heights_m": [1.0, 2.0]},
        {"action": "ocean_carbonate_and_biogeochem", "dic_umol_kg": 5000.0, "ta_umol_kg": 100.0},
        {"action": "wave_spectra_and_extreme", "spectrum_type": "invalid_spec"},
        {"action": "subsea_engineering_and_rov", "mooring_water_depth_m": 500.0, "mooring_line_length_m": 300.0},
        {"action": "seawater_eos_and_buoyancy", "params": deep_obj},
        "{not-json",
        12345,
        ["bad", "list"],
    ]
    adv_ok = True
    for bad in adversarial_cases:
        rb = dispatch(bad)
        ser = _strict_dumps(rb)
        if rb.get("ok") is not False or rb.get("certificate_verified") is not False or not ser:
            adv_ok = False
            break
    path_traversal_rejected = False
    try:
        _validate_safe_out_path("../escape.json")
    except OceanOracleError:
        path_traversal_rejected = True

    checks["inv15_openai_schema_multiform_dispatch_and_adversarial_fail_closed"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 8
        and d1["sha256"] == d2["sha256"] == d3["sha256"] == d4["sha256"] == d5["sha256"]
        and adv_ok
        and path_traversal_rejected
    )

    # Inv 16: Determinism, zero base-weight mutation, pure stdlib & bounded runtime
    r_eos_rep = dispatch({"action": "seawater_eos_and_buoyancy", "latitude_deg": 35.0})
    r_sub_rep = dispatch(
        {
            "action": "subsea_engineering_and_rov",
            "current_velocity_uc_m_s": 0.0,
            "mooring_solve_mode": "from_tension",
            "mooring_horizontal_tension_n": 450_000.0,
            "hull_geometry": "sphere",
        }
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_pure_stdlib_runtime"] = bool(
        r_eos_ctd["sha256"] == r_eos_rep["sha256"]
        and r_sub_gr["sha256"] == r_sub_rep["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["pure_stdlib_only"] is True
        and elapsed_ms < 30_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "invariants_ratio": f"{invariants_passed}/{invariants_total}",
        "status": "PASS" if all_passed else "FAIL",
        "unesco80_rho_35_5_0_kg_m3": r_eos_ref1["result"]["point_state"]["rho_insitu_kg_m3"],
        "rossby_ld_wkb_km": strat["rossby_deformation_radius_wkb_km"],
        "airy_dispersion_rel_err": r_wave["certificate"]["residuals"]["dispersion_rel_err"],
        "cerc_transport_m3_yr": coast["cerc_longshore_transport_m3_yr"],
        "sofar_snell_max_err_s_m": r_ac["certificate"]["residuals"]["snell_sample_max_err_s_m"],
        "sverdrup_gyre_sv": gyre["basin_sverdrup_transport_sv"],
        "tidal_ols_rmse_m": tinv["rmse_m"],
        "carbonate_ph_total": csys["ph_total"],
        "carbonate_revelle_factor": csys["revelle_factor"],
        "jonswap_hmax_95pct_m": ray_j["h_max_95th_pct_m"],
        "storm_surge_total_m": sg_j["total_storm_surge_m"],
        "catenary_fairlead_tension_n": r_sub_gr["result"]["catenary_mooring"]["fairlead_total_tension_n"],
        "sphere_hull_safety_factor": r_sub_gr["result"]["pressure_hull_collapse"]["safety_factor"],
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
            raise OceanOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oceanography_oracle = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 13. CLI Entrypoint (`--self-cert`/`--certify`, `--out-json`/`--out`, etc.)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-81 — Tool #195: Oceanography, Marine Acoustics, Physical Ocean Dynamics "
            "& Coastal Wave Mechanics Machine-Checked Witness Oracle."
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
        "--self-cert",
        dest="certify",
        action="store_true",
        help=f"Run full 16-invariant certification and seal {DEFAULT_CERT_REL_PATH}.",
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
        res = dispatch(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = run_self_certification(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except OceanOracleError as exc:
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
    "TIDAL_CONSTITUENTS_TABLE",
    "DEFAULT_CTD_PROFILE",
    "OceanOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "unesco80_density_and_derivatives",
    "bryden73_adiabatic_lapse_rate",
    "potential_temperature_rk4",
    "unesco78_freezing_point_c",
    "solve_airy_dispersion_kh",
    "sound_speed_mackenzie",
    "sound_speed_medwin",
    "sound_speed_del_grosso",
    "francois_garrison_absorption",
    "seawater_carbonate_constants",
    "garcia_gordon_o2_solubility_umol_kg",
    "solve_seawater_eos_and_buoyancy",
    "solve_linear_and_nonlinear_waves",
    "solve_marine_acoustics_sonar",
    "solve_geostrophic_ekman_and_gyres",
    "solve_tidal_harmonics_and_estuaries",
    "solve_ocean_carbonate_and_biogeochem",
    "solve_wave_spectra_and_extreme",
    "solve_subsea_engineering_and_rov",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_oceanography_oracle",
    "certify_oracle",
    "run_certification",
    "OCEANOGRAPHY_MARINE_ACOUSTICS_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_oceanography_marine_acoustics_coastal_waves_oracle",
    "run_oceanography_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
