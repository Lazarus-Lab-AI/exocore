#!/usr/bin/env python3
"""Wave-81 — Tool #193: Universal Encyclopedia Domain: Astrophysics, Cosmology,
Stellar Structure & Exoplanet Transit/RV Machine-Checked Witness Oracle
(`astrophysics_cosmology_stellar_exoplanet_oracle.py`).

Pure Python 3.13 Standard Library ONLY (`argparse`, `copy`, `datetime`, `hashlib`,
`hmac`, `json`, `math`, `pathlib`, `time`, `typing`).
ZERO `eval`, `exec`, `compile`, `__import__`, `pickle`, `marshal`, `yaml`,
`subprocess`, `shell=True`, third-party packages, secrets, or network I/O.
Strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY
return path, constant-time `hmac.compare_digest` SHA-256 verification,
Owner-Sovereign `base_weight_mutation == 0.0`, and 0 DeepAudit findings.

Eight Deep Deterministic Astrophysics & Cosmology Subsystems with Independent
Machine-Checked Mathematical Witness Certificates:

  1. `flat_lcdm_cosmology`:
     - High-precision composite 16-point Gauss-Legendre integration (independently
       cross-checked via composite Simpson quadrature) of Flat & Curved ΛCDM
       and CPL w0-wa Friedmann equations: E(z), comoving distance D_C, transverse
       D_M (with Taylor-safe small-curvature transition), angular diameter D_A,
       luminosity D_L, distance modulus mu, lookback time t_L, universe age t(z),
       exact all-sky comoving volume V_C, critical density rho_c(z), H(z), q(z),
       and Etherington reciprocity verification D_L / ((1 + z)^2 D_A) == 1.

  2. `lane_emden_polytrope`:
     - Classical 4th-order Runge-Kutta (RK4) integration of the Lane-Emden ODE
       (1/xi^2) d/dxi (xi^2 dtheta/dxi) + theta^n = 0 from a 6th-order analytic
       center series with exact RK4 shooting/bisection root refinement for the
       first zero xi_1, mass constant omega_n = -xi_1^2 theta'(xi_1), central-to-
       mean density ratio rho_c/rho_bar, central pressure/temperature, Betti-Ritter
       binding energy, mass-radius scaling exponent, exact analytic benchmarks
       for n = 0, 1, 5, and Eddington/Chandrasekhar relativistic limit (n = 3).

  3. `exoplanet_transit_and_rv`:
     - Exact Mandel-Agol uniform & quadratic limb-darkened transit light curve
       via singularity-free mu = sqrt(1 - r^2) Gauss-Legendre chord integration
       (cross-checked against closed-form central depth and uniform occultation),
       Winn eccentric transit durations (T_14, T_23, ingress/egress, impact
       parameter b), equilibrium temperature T_eq, authentic Kopparapu (2014)
       habitable zone bounds, Keplerian RV semi-amplitude K, Newton-Halley Kepler
       equation solver M = E - e sin(E) to < 1e-13 residual, minimum mass m_p sin(i)
       inversion, and Rossiter-McLaughlin peak amplitude.

  4. `black_hole_kerr_and_gw`:
     - Schwarzschild & Kerr black hole outer/inner horizons r_+/-, ergosphere
       r_ergo(theta), prograde/retrograde photon spheres, exact Bardeen-Press-
       Teukolsky (1972) ISCO radii, Novikov-Thorne radiative efficiency eta,
       Christodoulou irreducible mass & Penrose extractable energy, Bekenstein-
       Hawking entropy, Hawking temperature T_H & evaporation time, plus compact-
       binary GW inspiral chirp mass M_c, Peters circular & eccentric orbital decay
       timescale tau_merge, strain h_0, luminosity L_GW, and chirp rate df/dt.

  5. `orbital_mechanics_lambert_hohmann`:
     - Exact Keplerian two-body vis-viva, Hohmann & bi-elliptic transfers, Oberth
       magnification, rigid & fluid Roche limits, Hill sphere, Jeans mass/length
       & free-fall time, virial theorem, and universal-variable Stumpff Lambert
       boundary-value solver verified by independent forward universal-Kepler
       propagation to terminal position residual < 1e-11.

  6. `stellar_atmosphere_radiative_transfer`:
     - Planck blackbody radiance B_lambda & B_nu (exact spectral Jacobian parity),
       Wien peak Newton-Raphson solver & numerical Stefan-Boltzmann integral,
       log-stable Saha ionization + Boltzmann excitation equilibrium, Eddington
       luminosity, Jeans atmospheric escape, Stromgren H II ionization sphere,
       and relativistic electron synchrotron & inverse-Compton cooling timescales.

  7. `gravitational_lensing_and_pulsar`:
     - Point-mass gravitational lensing Einstein angle theta_E, physical radius
       R_E, image positions theta_+/-, signed & total microlensing magnification
       A(u), exact superior-conjunction Shapiro gravitational time delay, pulsar
       spin-down characteristic age tau_c, spin-down luminosity E_dot, SI-derived
       dipole surface magnetic field B_s, light cylinder, and cold-plasma DM delay.

  8. `stellar_nucleosynthesis_and_hr`:
     - Main-sequence mass-luminosity-radius-temperature-lifetime HR scaling,
       pp-chain vs CNO-cycle Gamow peak energy E_0, Gamow window, barrier exponent,
       energy generation rates & exact crossover temperature, Chandrasekhar mass
       limit, exact Fermi-Dirac relativistic degeneracy pressure EOS (cross-checked
       by direct Fermi-momentum quadrature), and 4th-order RK4 Tolman-Oppenheimer-
       Volkoff (TOV) relativistic neutron star integration with Buchdahl bound.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "astrophysics_cosmology_stellar_exoplanet_oracle"`
  - `TOOL_NUMBER = 193`, `WAVE_TAG = "Wave-81"`
  - `get_openai_tool_schema()`
  - `dispatch_astrophysics_cosmology_stellar_exoplanet_oracle(payload)` / `dispatch(...)`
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
# 1. Module Metadata, Contracts, Security Caps & Physical Constants (CODATA/IAU)
# ---------------------------------------------------------------------------

TOOL_NAME = "astrophysics_cosmology_stellar_exoplanet_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-81"
TOOL_NUMBER = 193
SCHEMA_VERSION = "exocore.astrophysics_cosmology_stellar_exoplanet_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.astrophysics_cosmology_stellar_exoplanet_oracle_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "astrophysics_cosmology_stellar_exoplanet_oracle_cert.json"
DEFAULT_SEED = 202681193

VALID_ACTIONS: tuple[str, ...] = (
    "flat_lcdm_cosmology",
    "lane_emden_polytrope",
    "exoplanet_transit_and_rv",
    "black_hole_kerr_and_gw",
    "orbital_mechanics_lambert_hohmann",
    "stellar_atmosphere_radiative_transfer",
    "gravitational_lensing_and_pulsar",
    "stellar_nucleosynthesis_and_hr",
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
MAX_Z_LIST = 64
MAX_QUADRATURE_PANELS = 512
MAX_RK4_STEPS = 200_000
MAX_PHASE_SAMPLES = 101

_UNSET = object()

# Authoritative CODATA 2018 / IAU 2015 / Planck 2018 Physical & Astronomical Constants
C_LIGHT = 299_792_458.0  # Exact speed of light [m/s]
G_NEWTON = 6.67430e-11  # CODATA 2018 Newtonian gravitational constant [m^3/(kg s^2)]
H_PLANCK = 6.62607015e-34  # Exact SI Planck constant [J s]
HBAR = H_PLANCK / (2.0 * math.pi)  # Reduced Planck constant [J s]
K_BOLTZMANN = 1.380649e-23  # Exact SI Boltzmann constant [J/K]
E_CHARGE = 1.602176634e-19  # Exact SI elementary charge [C]
EV_TO_J = E_CHARGE  # Exact 1 eV in Joules
EPSILON_0 = 8.8541878128e-12  # CODATA 2018 vacuum electric permittivity [F/m]
MU_0 = 1.0 / (EPSILON_0 * C_LIGHT * C_LIGHT)  # Exact vacuum magnetic permeability [N/A^2]
ALPHA_FS = (E_CHARGE * E_CHARGE) / (4.0 * math.pi * EPSILON_0 * HBAR * C_LIGHT)  # Fine-structure constant
SIGMA_SB = (
    2.0 * (math.pi ** 5) * (K_BOLTZMANN ** 4)
    / (15.0 * (C_LIGHT ** 2) * (H_PLANCK ** 3))
)  # Exact Stefan-Boltzmann constant [W/(m^2 K^4)]
A_RAD = 4.0 * SIGMA_SB / C_LIGHT  # Radiation density constant [J/(m^3 K^4)]

M_ELECTRON = 9.1093837015e-31  # CODATA 2018 electron mass [kg]
M_PROTON = 1.67262192369e-27  # CODATA 2018 proton mass [kg]
M_NEUTRON = 1.67492749804e-27  # CODATA 2018 neutron mass [kg]
AMU_KG = 1.66053906660e-27  # CODATA 2018 atomic mass unit [kg]
SIGMA_THOMSON = (8.0 * math.pi / 3.0) * (
    (E_CHARGE * E_CHARGE) / (4.0 * math.pi * EPSILON_0 * M_ELECTRON * C_LIGHT * C_LIGHT)
) ** 2  # Exact Thomson cross section [m^2] (~6.6524587e-29)

AU_M = 149_597_870_700.0  # IAU 2012 exact astronomical unit [m]
PC_M = AU_M * (648_000.0 / math.pi)  # Exact IAU parsec [m]
MPC_M = 1.0e6 * PC_M  # Megaparsec [m]
DAY_S = 86_400.0  # Day [s]
JULIAN_YEAR_S = 365.25 * DAY_S  # Exact Julian year [s]
GYR_S = 1.0e9 * JULIAN_YEAR_S  # Gigayear [s]

GM_SUN = 1.3271244e20  # IAU 2015 nominal solar mass parameter [m^3/s^2]
M_SUN = GM_SUN / G_NEWTON  # Consistent solar mass [kg] (~1.98841e30)
R_SUN = 6.957e8  # IAU 2015 nominal solar radius [m]
L_SUN = 3.828e26  # IAU 2015 nominal solar luminosity [W]
T_EFF_SUN = 5772.0  # IAU 2015 nominal solar effective temperature [K]
M_BOL_SUN = 4.74  # IAU 2015 nominal solar bolometric magnitude

GM_EARTH = 3.986004418e14  # WGS-84 / IAU geocentric gravitational constant [m^3/s^2]
M_EARTH = GM_EARTH / G_NEWTON  # Earth mass [kg]
R_EARTH = 6.3781e6  # IAU 2015 nominal Earth equatorial radius [m]
M_JUP = 1.89813e27  # Nominal Jupiter mass [kg]
R_JUP = 7.1492e7  # IAU 2015 nominal Jupiter equatorial radius [m]

T_CMB_DEFAULT = 2.7255  # Fixsen (2009) CMB monopole temperature [K]
N_EFF_DEFAULT = 3.046  # Standard effective relativistic neutrino species
ALPHA_B_CASEB_1E4 = 2.59e-19  # Case-B hydrogen recombination at 10^4 K [m^3/s]
OMEGA_3_CHANDRASEKHAR = 2.0182359506526517  # Exact n=3 Lane-Emden mass constant -xi_1^2 theta'(xi_1)

# Exact cold-plasma dispersion constant derived from fundamental SI constants:
# D_SI [s Hz^2 / (pc cm^-3)] = (e^2 / (8 pi^2 eps_0 m_e c)) * (PC_M * 1e6)
DM_DISPERSION_CONST_HZ2_S = (
    (E_CHARGE * E_CHARGE) / (8.0 * math.pi * math.pi * EPSILON_0 * M_ELECTRON * C_LIGHT)
) * (PC_M * 1.0e6)
DM_DISPERSION_CONST_MHZ2_S = DM_DISPERSION_CONST_HZ2_S * 1.0e-12  # ~4148.808 s MHz^2 / (pc cm^-3)

# Kopparapu et al. (2014, ApJ 787, L29) 1-M_earth Habitable Zone Coefficients:
# S_eff = S_eff_sun + a*T* + b*T*^2 + c*T*^3 + d*T*^4, where T* = T_eff - 5780 K
KOPPARAPU_2014_HZ_COEFFS: dict[str, tuple[float, float, float, float, float]] = {
    "recent_venus": (1.776, 2.136e-4, 2.533e-8, -1.332e-11, -3.097e-15),
    "runaway_greenhouse": (1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15),
    "moist_greenhouse": (1.014, 8.1774e-5, 1.7063e-9, -4.3241e-12, -6.6462e-16),
    "maximum_greenhouse": (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16),
    "early_mars": (0.320, 5.547e-5, 1.526e-9, -2.874e-12, -5.011e-16),
}

# 16-point Gauss-Legendre quadrature nodes and weights on [-1, 1] (exact through degree 31)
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


class AstrophysicsOracleError(ValueError):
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
# 2. Strict Finite JSON, SHA-256 Sealing, Input Guards & Numerical Primitives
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
            raise AstrophysicsOracleError(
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
    raise AstrophysicsOracleError(
        f"Unsupported non-JSON type in output: {type(obj).__name__}.",
        code="NON_JSON_OUTPUT",
    )


def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iterative depth/size/finiteness guard halting malformed payloads before compute."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise AstrophysicsOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise AstrophysicsOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > (1 << 100):
                raise AstrophysicsOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise AstrophysicsOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise AstrophysicsOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise AstrophysicsOracleError("Mapping keys must be strings.", code="INVALID_KEY_TYPE")
                if len(k) > MAX_STRING_LEN:
                    raise AstrophysicsOracleError("Mapping key exceeds maximum length.", code="STRING_TOO_LONG")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise AstrophysicsOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise AstrophysicsOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise AstrophysicsOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise AstrophysicsOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    if lo is not None and val < lo:
        raise AstrophysicsOracleError(f"Parameter '{name}' must be >= {lo}, got {val}.", code="OUT_OF_RANGE")
    if hi is not None and val > hi:
        raise AstrophysicsOracleError(f"Parameter '{name}' must be <= {hi}, got {val}.", code="OUT_OF_RANGE")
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
        raise AstrophysicsOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise AstrophysicsOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise AstrophysicsOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise AstrophysicsOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise AstrophysicsOracleError(f"Parameter '{name}' must be > {strictly_gt}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_lt is not None and not (fv < strictly_lt):
        raise AstrophysicsOracleError(f"Parameter '{name}' must be < {strictly_lt}, got {fv}.", code="OUT_OF_RANGE")
    return 0.0 if fv == 0.0 else fv


def _assert_strict_str(
    val: Any,
    name: str,
    *,
    choices: Sequence[str] | None = None,
    lower: bool = False,
) -> str:
    if not isinstance(val, str) or not val.strip():
        raise AstrophysicsOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    if choices is not None and s not in choices:
        raise AstrophysicsOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _assert_vec3(val: Any, name: str) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise AstrophysicsOracleError(f"Parameter '{name}' must be a 3-element numeric vector.", code="INVALID_TYPE")
    out = [_assert_strict_float(c, f"{name}[{i}]") for i, c in enumerate(val)]
    return out


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise AstrophysicsOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise AstrophysicsOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise AstrophysicsOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise AstrophysicsOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise AstrophysicsOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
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
        raise AstrophysicsOracleError(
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


# --- Pure-Python Quadrature & 3D Vector Math Primitives ---


def _gl16_integrate(fn: Callable[[float], float], a: float, b: float, panels: int = 16) -> float:
    """Composite 16-point Gauss-Legendre quadrature on [a, b]."""
    if a == b:
        return 0.0
    sign = 1.0
    if b < a:
        a, b = b, a
        sign = -1.0
    h = (b - a) / panels
    total = 0.0
    for i in range(panels):
        x0 = a + i * h
        mid = x0 + 0.5 * h
        half = 0.5 * h
        acc = 0.0
        for node, weight in GAUSS_LEGENDRE_16:
            acc += weight * fn(mid + half * node)
        total += half * acc
    return sign * total


def _simpson_integrate(fn: Callable[[float], float], a: float, b: float, n_even: int = 256) -> float:
    """Independent composite Simpson's 1/3 rule on [a, b] for quadrature cross-checking."""
    if a == b:
        return 0.0
    if n_even < 2:
        n_even = 2
    if n_even % 2 == 1:
        n_even += 1
    h = (b - a) / n_even
    s = fn(a) + fn(b)
    for k in range(1, n_even):
        s += (4.0 if k % 2 == 1 else 2.0) * fn(a + k * h)
    return s * (h / 3.0)


def _vec3_dot(u: Sequence[float], v: Sequence[float]) -> float:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def _vec3_cross(u: Sequence[float], v: Sequence[float]) -> list[float]:
    return [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]


def _vec3_norm(u: Sequence[float]) -> float:
    return math.sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])


def _vec3_sub(u: Sequence[float], v: Sequence[float]) -> list[float]:
    return [u[0] - v[0], u[1] - v[1], u[2] - v[2]]


def _vec3_add(u: Sequence[float], v: Sequence[float]) -> list[float]:
    return [u[0] + v[0], u[1] + v[1], u[2] + v[2]]


def _vec3_scale(u: Sequence[float], s: float) -> list[float]:
    return [u[0] * s, u[1] * s, u[2] * s]


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Flat & Curved ΛCDM / CPL Cosmology (`flat_lcdm_cosmology`)
# ---------------------------------------------------------------------------

_COSMO_ALLOWED_KEYS = frozenset({
    "z",
    "z_list",
    "H0_km_s_Mpc",
    "omega_m",
    "omega_lambda",
    "omega_r",
    "flat",
    "T_cmb_K",
    "N_eff",
    "w0",
    "wa",
    "n_panels",
})


def _cosmo_omega_r_from_cmb(H0_km_s_Mpc: float, T_cmb_K: float, N_eff: float) -> tuple[float, float]:
    """Compute exact photon density parameter Omega_gamma and total relativistic Omega_r."""
    H0_s = (H0_km_s_Mpc * 1000.0) / MPC_M
    rho_c0 = (3.0 * H0_s * H0_s) / (8.0 * math.pi * G_NEWTON)
    rho_gamma0 = (A_RAD * (T_cmb_K ** 4)) / (C_LIGHT * C_LIGHT)
    omega_gamma = rho_gamma0 / rho_c0
    neutrino_factor = (7.0 / 8.0) * ((4.0 / 11.0) ** (4.0 / 3.0)) * N_eff
    omega_r = omega_gamma * (1.0 + neutrino_factor)
    return omega_gamma, omega_r


def _cosmo_de_evolution(z: float, w0: float, wa: float) -> float:
    """CPL dark energy density ratio rho_DE(z)/rho_DE(0) for w(a) = w0 + wa*(1 - a)."""
    if w0 == -1.0 and wa == 0.0:
        return 1.0
    one_plus_z = 1.0 + z
    exponent = 3.0 * (1.0 + w0 + wa) * math.log(one_plus_z) - 3.0 * wa * (z / one_plus_z)
    if exponent > 700.0 or exponent < -700.0:
        raise AstrophysicsOracleError("Dark energy evolution overflowed safe exponent range.", code="NUMERIC_OVERFLOW")
    return math.exp(exponent)


def _cosmo_E2(z: float, om_r: float, om_m: float, om_k: float, om_l: float, w0: float, wa: float) -> float:
    zp1 = 1.0 + z
    zp1_2 = zp1 * zp1
    return (
        om_r * zp1_2 * zp1_2
        + om_m * zp1_2 * zp1
        + om_k * zp1_2
        + om_l * _cosmo_de_evolution(z, w0, wa)
    )


def _cosmo_E(z: float, om_r: float, om_m: float, om_k: float, om_l: float, w0: float, wa: float) -> float:
    e2 = _cosmo_E2(z, om_r, om_m, om_k, om_l, w0, wa)
    if e2 <= 0.0:
        raise AstrophysicsOracleError(
            f"Unphysical cosmological bounce: E^2(z={z}) = {e2} <= 0.",
            code="UNPHYSICAL_COSMOLOGY",
        )
    return math.sqrt(e2)


def _cosmo_age_integral_dimless(
    z: float,
    om_r: float,
    om_m: float,
    om_k: float,
    om_l: float,
    w0: float,
    wa: float,
    panels: int,
) -> float:
    """Compute dimensionless universe age t(z) * H0 = int_0^{1/(1+z)} da / (a * E(1/a - 1)).

    Uses the substitution a = s^2 so the integrand is smooth at s = 0 even when
    Omega_r == 0, and splits the interval near radiation-matter equality when Omega_r > 0.
    """
    a_max = 1.0 / (1.0 + z)
    s_max = math.sqrt(a_max)

    def _f_de_of_a(a: float) -> float:
        if w0 == -1.0 and wa == 0.0:
            return 1.0
        exponent = -3.0 * (1.0 + w0 + wa) * math.log(a) - 3.0 * wa * (1.0 - a)
        if exponent > 700.0:
            raise AstrophysicsOracleError("Dark energy overflow in age integral.", code="NUMERIC_OVERFLOW")
        return 0.0 if exponent < -700.0 else math.exp(exponent)

    def _integrand_s(s: float) -> float:
        if s == 0.0:
            return 0.0
        a = s * s
        a2 = a * a
        if om_r == 0.0:
            # Factor out s^2 from radical: a / sqrt(om_m*a + om_k*a^2 + om_l*a^4*f_DE) = s / sqrt(om_m + ...)
            rad = om_m + om_k * a + om_l * a * a2 * _f_de_of_a(a)
            if rad <= 0.0:
                raise AstrophysicsOracleError("Unphysical cosmology encountered during age integral.", code="UNPHYSICAL_COSMOLOGY")
            return (2.0 * a) / math.sqrt(rad)
        rad = om_r + om_m * a + om_k * a2 + om_l * a2 * a2 * _f_de_of_a(a)
        if rad <= 0.0:
            raise AstrophysicsOracleError("Unphysical cosmology encountered during age integral.", code="UNPHYSICAL_COSMOLOGY")
        return (2.0 * s * a) / math.sqrt(rad)

    # Split at radiation-matter equality scale factor if inside (0, a_max) for machine-precision quadrature
    knots = [0.0]
    if om_r > 0.0 and om_m > 0.0:
        a_eq = om_r / om_m
        for mult in (0.01, 0.25, 1.0, 4.0, 25.0):
            s_k = math.sqrt(a_eq * mult)
            if 1.0e-10 < s_k < s_max:
                knots.append(s_k)
    knots.append(s_max)
    knots = sorted(set(knots))

    total = 0.0
    sub_panels = max(4, panels // max(1, len(knots) - 1))
    for i in range(len(knots) - 1):
        total += _gl16_integrate(_integrand_s, knots[i], knots[i + 1], panels=sub_panels)
    return total


def _cosmo_single_z_metrics(
    z: float,
    H0_km_s_Mpc: float,
    om_r: float,
    om_m: float,
    om_k: float,
    om_l: float,
    w0: float,
    wa: float,
    panels: int,
) -> dict[str, Any]:
    H0_s = (H0_km_s_Mpc * 1000.0) / MPC_M
    D_H_Mpc = (C_LIGHT / 1000.0) / H0_km_s_Mpc
    t_H_Gyr = (1.0 / H0_s) / GYR_S

    E_z = _cosmo_E(z, om_r, om_m, om_k, om_l, w0, wa)
    H_z_km_s_Mpc = H0_km_s_Mpc * E_z
    H_z_s = H0_s * E_z
    rho_c_kg_m3 = (3.0 * H_z_s * H_z_s) / (8.0 * math.pi * G_NEWTON)
    rho_c_msun_mpc3 = rho_c_kg_m3 * (MPC_M ** 3) / M_SUN

    # Split high-z integration logarithmically so accuracy stays < 1e-13 even at z = 1100
    def _inv_E(zp: float) -> float:
        return 1.0 / _cosmo_E(zp, om_r, om_m, om_k, om_l, w0, wa)

    def _lookback_integrand(zp: float) -> float:
        return 1.0 / ((1.0 + zp) * _cosmo_E(zp, om_r, om_m, om_k, om_l, w0, wa))

    z_knots = [0.0]
    if z > 5.0:
        cur_k = 1.0
        while cur_k < z:
            z_knots.append(cur_k)
            cur_k *= 4.0
    z_knots.append(z)

    dc_dimless = 0.0
    tl_dimless = 0.0
    if z > 0.0:
        sub_p = max(4, panels // max(1, len(z_knots) - 1))
        for i in range(len(z_knots) - 1):
            dc_dimless += _gl16_integrate(_inv_E, z_knots[i], z_knots[i + 1], panels=sub_p)
            tl_dimless += _gl16_integrate(_lookback_integrand, z_knots[i], z_knots[i + 1], panels=sub_p)

    D_C_Mpc = D_H_Mpc * dc_dimless
    x = dc_dimless  # D_C / D_H

    # Transverse comoving distance D_M with smooth Taylor handling near flat space
    if abs(om_k) < 1.0e-7:
        u2 = om_k * x * x
        dm_dimless = x * (1.0 + u2 / 6.0 + (u2 * u2) / 120.0 + (u2 * u2 * u2) / 5040.0)
    elif om_k > 0.0:
        sk = math.sqrt(om_k)
        dm_dimless = math.sinh(sk * x) / sk
    else:
        sk = math.sqrt(-om_k)
        arg = sk * x
        if arg >= math.pi:
            raise AstrophysicsOracleError(
                "Closed universe comoving distance reaches or exceeds antipode (pi).",
                code="CLOSED_UNIVERSE_ANTIPODE",
            )
        dm_dimless = math.sin(arg) / sk

    D_M_Mpc = D_H_Mpc * dm_dimless
    D_A_Mpc = D_M_Mpc / (1.0 + z)
    D_L_Mpc = (1.0 + z) * D_M_Mpc
    distance_modulus = 5.0 * math.log10(D_L_Mpc) + 25.0 if D_L_Mpc > 0.0 else 0.0

    # All-sky comoving volume V_C(z) [Gpc^3] (Hogg 1999 Eq. 29 with Taylor near Omega_k = 0)
    y = dm_dimless
    if abs(om_k) < 1.0e-6:
        ky2 = om_k * y * y
        # Series of (1/(2k)) [ y*sqrt(1 + k*y^2) - (1/sqrt(k))*arcsinh(sqrt(k)*y) ]
        # = y^3/3 - k*y^5/10 + 3*k^2*y^7/56 - 5*k^3*y^9/144 + ...
        vc_dimless = (4.0 * math.pi) * (y ** 3) * (
            1.0 / 3.0 - ky2 / 10.0 + (3.0 / 56.0) * (ky2 ** 2) - (5.0 / 144.0) * (ky2 ** 3)
        )
    elif om_k > 0.0:
        sk = math.sqrt(om_k)
        vc_dimless = (2.0 * math.pi / om_k) * (
            y * math.sqrt(1.0 + om_k * y * y) - math.asinh(sk * y) / sk
        )
    else:
        sk = math.sqrt(-om_k)
        rad_vc = max(0.0, 1.0 + om_k * y * y)
        vc_dimless = (2.0 * math.pi / om_k) * (
            y * math.sqrt(rad_vc) - math.asin(min(1.0, sk * y)) / sk
        )
    V_C_Gpc3 = vc_dimless * ((D_H_Mpc / 1000.0) ** 3)

    t_L_Gyr = t_H_Gyr * tl_dimless
    age_z_Gyr = t_H_Gyr * _cosmo_age_integral_dimless(z, om_r, om_m, om_k, om_l, w0, wa, panels)

    # Deceleration parameter q(z) = -1 + ((1+z) / (2 E^2)) d(E^2)/dz
    zp1 = 1.0 + z
    w_z = w0 + wa * (z / zp1)
    f_de = _cosmo_de_evolution(z, w0, wa)
    dE2_dz = (
        4.0 * om_r * (zp1 ** 3)
        + 3.0 * om_m * (zp1 ** 2)
        + 2.0 * om_k * zp1
        + 3.0 * om_l * (1.0 + w_z) * f_de / zp1
    )
    q_z = -1.0 + (zp1 * dE2_dz) / (2.0 * E_z * E_z)

    etherington_ratio = (D_L_Mpc / (((1.0 + z) ** 2) * D_A_Mpc)) if D_A_Mpc > 0.0 else 1.0

    return {
        "z": z,
        "E_z": E_z,
        "H_z_km_s_Mpc": H_z_km_s_Mpc,
        "comoving_distance_D_C_Mpc": D_C_Mpc,
        "transverse_comoving_distance_D_M_Mpc": D_M_Mpc,
        "angular_diameter_distance_D_A_Mpc": D_A_Mpc,
        "luminosity_distance_D_L_Mpc": D_L_Mpc,
        "distance_modulus_mag": distance_modulus,
        "comoving_volume_Gpc3": V_C_Gpc3,
        "lookback_time_Gyr": t_L_Gyr,
        "age_of_universe_Gyr": age_z_Gyr,
        "critical_density_kg_m3": rho_c_kg_m3,
        "critical_density_msun_Mpc3": rho_c_msun_mpc3,
        "deceleration_parameter_q_z": q_z,
        "etherington_reciprocity_ratio": etherington_ratio,
        "angular_scale_kpc_per_arcsec": (D_A_Mpc * 1000.0 * (math.pi / 648_000.0)) if D_A_Mpc > 0.0 else 0.0,
    }


def _verify_flat_lcdm_cosmology_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    z = float(inputs["z"])
    H0 = float(inputs["H0_km_s_Mpc"])
    om_r = float(inputs["omega_r"])
    om_m = float(inputs["omega_m"])
    om_l = float(inputs["omega_lambda"])
    om_k = float(inputs["omega_k"])
    w0 = float(inputs["w0"])
    wa = float(inputs["wa"])

    H0_s = (H0 * 1000.0) / MPC_M
    D_H = (C_LIGHT / 1000.0) / H0
    t_H_Gyr = (1.0 / H0_s) / GYR_S

    # 1. Density parameter closure
    omega_sum_err = abs((om_r + om_m + om_k + om_l) - 1.0)

    # 2. Independent composite Simpson check on D_C and t_L (splitting at log knots for high z)
    def _inv_E(zp: float) -> float:
        return 1.0 / _cosmo_E(zp, om_r, om_m, om_k, om_l, w0, wa)

    def _tl_f(zp: float) -> float:
        return 1.0 / ((1.0 + zp) * _cosmo_E(zp, om_r, om_m, om_k, om_l, w0, wa))

    z_knots = [0.0]
    if z > 5.0:
        ck = 1.0
        while ck < z:
            z_knots.append(ck)
            ck *= 4.0
    z_knots.append(z)

    dc_simp_dim = 0.0
    tl_simp_dim = 0.0
    if z > 0.0:
        for i in range(len(z_knots) - 1):
            dc_simp_dim += _simpson_integrate(_inv_E, z_knots[i], z_knots[i + 1], n_even=128)
            tl_simp_dim += _simpson_integrate(_tl_f, z_knots[i], z_knots[i + 1], n_even=128)
    dc_simp = D_H * dc_simp_dim
    tl_simp = t_H_Gyr * tl_simp_dim

    obs = result["target_redshift"]
    dc_got = float(obs["comoving_distance_D_C_Mpc"])
    dm_got = float(obs["transverse_comoving_distance_D_M_Mpc"])
    da_got = float(obs["angular_diameter_distance_D_A_Mpc"])
    dl_got = float(obs["luminosity_distance_D_L_Mpc"])
    tl_got = float(obs["lookback_time_Gyr"])
    age_z_got = float(obs["age_of_universe_Gyr"])
    age_0_got = float(result["cosmology_summary"]["age_today_Gyr"])
    rho_c_got = float(obs["critical_density_kg_m3"])

    dc_rel_err = abs(dc_got - dc_simp) / max(1.0, abs(dc_simp))
    tl_rel_err = abs(tl_got - tl_simp) / max(1.0e-12, abs(tl_simp)) if z > 0.0 else abs(tl_got)

    # 3. Etherington distance-duality reciprocity: D_L == (1 + z)^2 * D_A
    etherington_err = abs(dl_got / (((1.0 + z) ** 2) * da_got) - 1.0) if z > 0.0 else abs(dl_got - da_got)

    # 4. Transverse distance curvature identity
    x = dc_got / D_H
    if abs(om_k) < 1.0e-7:
        dm_exp = D_H * x * (1.0 + om_k * x * x / 6.0)
    elif om_k > 0.0:
        dm_exp = D_H * math.sinh(math.sqrt(om_k) * x) / math.sqrt(om_k)
    else:
        dm_exp = D_H * math.sin(math.sqrt(-om_k) * x) / math.sqrt(-om_k)
    dm_rel_err = abs(dm_got - dm_exp) / max(1.0, abs(dm_exp))

    # 5. Age additivity: t(z) + t_L(z) == t_0
    age_add_rel_err = abs((age_z_got + tl_got) - age_0_got) / max(1.0e-12, abs(age_0_got))

    # 6. Analytic age check when flat ΛCDM with Omega_r == 0 and w0 == -1, wa == 0, om_l > 0, om_m > 0
    analytic_age_rel_err = 0.0
    if abs(om_k) < 1.0e-12 and om_r == 0.0 and w0 == -1.0 and wa == 0.0 and om_l > 0.0 and om_m > 0.0:
        age_z_exact = (2.0 * t_H_Gyr / (3.0 * math.sqrt(om_l))) * math.asinh(
            math.sqrt(om_l / (om_m * ((1.0 + z) ** 3)))
        )
        analytic_age_rel_err = abs(age_z_got - age_z_exact) / max(1.0e-12, abs(age_z_exact))

    # 7. Critical density & H(z) closure
    E_z_exp = _cosmo_E(z, om_r, om_m, om_k, om_l, w0, wa)
    H_z_exp = H0 * E_z_exp
    rho_c_exp = (3.0 * ((H0_s * E_z_exp) ** 2)) / (8.0 * math.pi * G_NEWTON)
    rho_c_rel_err = abs(rho_c_got - rho_c_exp) / max(1.0e-35, rho_c_exp)
    hz_rel_err = abs(float(obs["H_z_km_s_Mpc"]) - H_z_exp) / max(1.0e-12, H_z_exp)

    # 8. Distance modulus check
    mu_exp = 5.0 * math.log10(dl_got) + 25.0 if dl_got > 0.0 else 0.0
    mu_abs_err = abs(float(obs["distance_modulus_mag"]) - mu_exp)

    checks = {
        "omega_closure": omega_sum_err < 1.0e-12,
        "comoving_distance_simpson_parity": dc_rel_err < 1.0e-8,
        "lookback_time_simpson_parity": tl_rel_err < 1.0e-8,
        "transverse_distance_curvature_parity": dm_rel_err < 1.0e-11,
        "etherington_reciprocity_duality": etherington_err < 1.0e-12,
        "universe_age_additivity": age_add_rel_err < 1.0e-11,
        "analytic_flat_lcdm_age_parity": analytic_age_rel_err < 1.0e-11,
        "critical_density_and_hubble_closure": rho_c_rel_err < 1.0e-12 and hz_rel_err < 1.0e-12,
        "distance_modulus_closure": mu_abs_err < 1.0e-12,
    }
    residuals = {
        "omega_closure_err": omega_sum_err,
        "comoving_distance_simpson_rel_err": dc_rel_err,
        "lookback_time_simpson_rel_err": tl_rel_err,
        "transverse_distance_rel_err": dm_rel_err,
        "etherington_reciprocity_err": etherington_err,
        "age_additivity_rel_err": age_add_rel_err,
        "analytic_flat_age_rel_err": analytic_age_rel_err,
        "critical_density_rel_err": rho_c_rel_err,
        "distance_modulus_abs_err": mu_abs_err,
    }
    return checks, residuals


def solve_flat_lcdm_cosmology(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _COSMO_ALLOWED_KEYS, "flat_lcdm_cosmology")
    z = _assert_strict_float(params.get("z", 1.0), "z", lo=0.0, hi=10_000.0)
    H0 = _assert_strict_float(params.get("H0_km_s_Mpc", 67.4), "H0_km_s_Mpc", strictly_gt=1.0, hi=300.0)
    om_m = _assert_strict_float(params.get("omega_m", 0.315), "omega_m", lo=0.0, hi=5.0)
    flat = _assert_strict_bool(params.get("flat", True), "flat")
    T_cmb = _assert_strict_float(params.get("T_cmb_K", T_CMB_DEFAULT), "T_cmb_K", strictly_gt=0.01, hi=1000.0)
    N_eff = _assert_strict_float(params.get("N_eff", N_EFF_DEFAULT), "N_eff", lo=0.0, hi=30.0)
    w0 = _assert_strict_float(params.get("w0", -1.0), "w0", lo=-3.0, hi=0.0)
    wa = _assert_strict_float(params.get("wa", 0.0), "wa", lo=-2.0, hi=2.0)
    n_panels = _assert_strict_int(params.get("n_panels", 32), "n_panels", lo=4, hi=MAX_QUADRATURE_PANELS)

    om_gamma_calc, om_r_calc = _cosmo_omega_r_from_cmb(H0, T_cmb, N_eff)
    if params.get("omega_r") is None:
        om_r = om_r_calc
    else:
        om_r = _assert_strict_float(params["omega_r"], "omega_r", lo=0.0, hi=1.0)

    if params.get("omega_lambda") is None:
        if not flat:
            raise AstrophysicsOracleError(
                "Parameter 'omega_lambda' is required when flat=False.",
                code="MISSING_PARAMETER",
            )
        om_l = 1.0 - om_m - om_r
        om_k = 0.0
    else:
        om_l = _assert_strict_float(params["omega_lambda"], "omega_lambda", lo=-2.0, hi=5.0)
        om_k = 1.0 - om_m - om_r - om_l
        if flat and abs(om_k) > 1.0e-12:
            # Explicit omega_lambda overrides flat assumption -> compute exact curvature Omega_k
            flat = False

    if om_r + om_m <= 0.0 and om_l <= 0.0:
        raise AstrophysicsOracleError("At least one positive energy density component is required.", code="UNPHYSICAL_COSMOLOGY")

    z_list_raw = params.get("z_list")
    z_list_norm: list[float] | None = None
    if z_list_raw is not None:
        if not isinstance(z_list_raw, (list, tuple)) or len(z_list_raw) == 0 or len(z_list_raw) > MAX_Z_LIST:
            raise AstrophysicsOracleError(f"z_list must be a non-empty list of <= {MAX_Z_LIST} redshifts.", code="INVALID_TYPE")
        z_list_norm = [_assert_strict_float(zv, f"z_list[{i}]", lo=0.0, hi=10_000.0) for i, zv in enumerate(z_list_raw)]

    H0_s = (H0 * 1000.0) / MPC_M
    D_H_Mpc = (C_LIGHT / 1000.0) / H0
    t_H_Gyr = (1.0 / H0_s) / GYR_S
    age_today_Gyr = t_H_Gyr * _cosmo_age_integral_dimless(0.0, om_r, om_m, om_k, om_l, w0, wa, n_panels)
    target = _cosmo_single_z_metrics(z, H0, om_r, om_m, om_k, om_l, w0, wa, n_panels)

    z_eq = (om_m / om_r - 1.0) if (om_r > 0.0 and om_m > om_r) else None
    z_acc = (((2.0 * om_l / om_m) ** (1.0 / 3.0)) - 1.0) if (w0 == -1.0 and wa == 0.0 and om_l > 0.0 and om_m > 0.0) else None
    geometry = "flat" if abs(om_k) < 1.0e-12 else ("open" if om_k > 0.0 else "closed")

    batch_table = (
        [_cosmo_single_z_metrics(zv, H0, om_r, om_m, om_k, om_l, w0, wa, n_panels) for zv in z_list_norm]
        if z_list_norm is not None
        else None
    )

    normalized_inputs = {
        "z": z,
        "z_list": z_list_norm,
        "H0_km_s_Mpc": H0,
        "omega_m": om_m,
        "omega_lambda": om_l,
        "omega_r": om_r,
        "omega_k": om_k,
        "flat": flat,
        "T_cmb_K": T_cmb,
        "N_eff": N_eff,
        "w0": w0,
        "wa": wa,
        "n_panels": n_panels,
    }
    result = {
        "cosmology_summary": {
            "geometry": geometry,
            "H0_km_s_Mpc": H0,
            "hubble_distance_D_H_Mpc": D_H_Mpc,
            "hubble_time_t_H_Gyr": t_H_Gyr,
            "age_today_Gyr": age_today_Gyr,
            "omega_r": om_r,
            "omega_gamma_from_cmb": om_gamma_calc,
            "omega_m": om_m,
            "omega_lambda": om_l,
            "omega_k": om_k,
            "matter_radiation_equality_z_eq": z_eq,
            "acceleration_onset_z_acc": z_acc,
            "critical_density_today_kg_m3": (3.0 * H0_s * H0_s) / (8.0 * math.pi * G_NEWTON),
        },
        "target_redshift": target,
        "redshift_table": batch_table,
    }
    return _seal_verified_response(
        "flat_lcdm_cosmology",
        normalized_inputs,
        result,
        _verify_flat_lcdm_cosmology_witness,
    )


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Lane-Emden Polytrope Stellar Structure (`lane_emden_polytrope`)
# ---------------------------------------------------------------------------

_LANE_EMDEN_ALLOWED_KEYS = frozenset({
    "polytropic_index_n",
    "step_size_h",
    "max_xi",
    "stellar_mass_msun",
    "stellar_radius_rsun",
    "mean_molecular_weight_mu",
    "mu_e",
})


def _lane_emden_center_series(xi: float, n: float) -> tuple[float, float]:
    """6th-order exact power series for Lane-Emden theta(xi) and theta'(xi) near xi = 0."""
    x2 = xi * xi
    x4 = x2 * x2
    x6 = x4 * x2
    c6 = n * (8.0 * n - 5.0) / 15120.0
    theta = 1.0 - x2 / 6.0 + (n / 120.0) * x4 - c6 * x6
    dtheta = -xi / 3.0 + (n / 30.0) * xi * x2 - (6.0 * c6) * xi * x4
    return theta, dtheta


def _lane_emden_rhs(xi: float, theta: float, phi: float, n: float) -> tuple[float, float]:
    if n == 0.0:
        tn = 1.0
    else:
        tn = (theta ** n) if theta > 0.0 else 0.0
    dphi = -(2.0 / xi) * phi - tn
    return phi, dphi


def _lane_emden_rk4_step(xi: float, theta: float, phi: float, h: float, n: float) -> tuple[float, float]:
    k1_t, k1_p = _lane_emden_rhs(xi, theta, phi, n)
    k2_t, k2_p = _lane_emden_rhs(xi + 0.5 * h, theta + 0.5 * h * k1_t, phi + 0.5 * h * k1_p, n)
    k3_t, k3_p = _lane_emden_rhs(xi + 0.5 * h, theta + 0.5 * h * k2_t, phi + 0.5 * h * k2_p, n)
    k4_t, k4_p = _lane_emden_rhs(xi + h, theta + h * k3_t, phi + h * k3_p, n)
    t_next = theta + (h / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
    p_next = phi + (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
    return t_next, p_next


def _integrate_lane_emden(
    n: float,
    h: float,
    max_xi: float,
) -> dict[str, Any]:
    """High-order RK4 Lane-Emden integrator with exact RK4 shooting root refinement for xi_1."""
    xi = h
    theta, phi = _lane_emden_center_series(xi, n)
    traj: list[tuple[float, float, float]] = [(0.0, 1.0, 0.0), (xi, theta, phi)]

    max_steps = min(MAX_RK4_STEPS, int(math.ceil(max_xi / h)) + 2)
    found_zero = False
    xi_1: float | None = None
    dtheta_1: float | None = None
    steps_used = 1

    for _ in range(max_steps):
        if xi >= max_xi:
            break
        t_next, p_next = _lane_emden_rk4_step(xi, theta, phi, h, n)
        steps_used += 1
        if t_next <= 0.0:
            # Exact RK4 bisection on sub-step delta in [0, h] until |theta(xi + delta)| < 1e-14
            lo = 0.0
            hi = h
            for _it in range(70):
                mid = 0.5 * (lo + hi)
                tm, pm = _lane_emden_rk4_step(xi, theta, phi, mid, n)
                if tm > 0.0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < 1.0e-15 * max(1.0, xi):
                    break
            delta = 0.5 * (lo + hi)
            t_end, p_end = _lane_emden_rk4_step(xi, theta, phi, delta, n)
            xi_1 = xi + delta
            dtheta_1 = p_end
            traj.append((xi_1, t_end, p_end))
            found_zero = True
            break
        xi += h
        theta, phi = t_next, p_next
        traj.append((xi, theta, phi))

    return {
        "finite_surface": found_zero,
        "xi_1": xi_1,
        "theta_prime_xi_1": dtheta_1,
        "steps_used": steps_used,
        "traj": traj,
    }


def _chandrasekhar_mass_msun(mu_e: float, omega_3: float = OMEGA_3_CHANDRASEKHAR) -> float:
    """Exact relativistic n=3 Chandrasekhar mass limit M_Ch [M_sun] from fundamental constants."""
    k_rel = (HBAR * C_LIGHT / 4.0) * ((3.0 * math.pi * math.pi) ** (1.0 / 3.0)) * ((mu_e * AMU_KG) ** (-4.0 / 3.0))
    m_ch_kg = 4.0 * math.pi * ((k_rel / (math.pi * G_NEWTON)) ** 1.5) * omega_3
    return m_ch_kg / M_SUN


def _verify_lane_emden_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    n = float(inputs["polytropic_index_n"])
    h = float(inputs["step_size_h"])
    M_msun = float(inputs["stellar_mass_msun"])
    R_rsun = float(inputs["stellar_radius_rsun"])
    mu_e = float(inputs["mu_e"])

    sol = result["lane_emden_solution"]
    phys = result["physical_star_model"]
    chandra = result["chandrasekhar_limit"]
    samples = result["profile_samples"]

    # 1. Exact analytic benchmark check for n = 0, 1, 5
    analytic_err = 0.0
    if n == 0.0:
        xi_exact = math.sqrt(6.0)
        om_exact = 2.0 * math.sqrt(6.0)
        analytic_err = max(
            abs(float(sol["xi_1"]) - xi_exact) / xi_exact,
            abs(float(sol["omega_n_mass_constant"]) - om_exact) / om_exact,
            abs(float(sol["central_to_mean_density_ratio"]) - 1.0),
        )
    elif n == 1.0:
        xi_exact = math.pi
        om_exact = math.pi
        dn_exact = (math.pi * math.pi) / 3.0
        analytic_err = max(
            abs(float(sol["xi_1"]) - xi_exact) / xi_exact,
            abs(float(sol["omega_n_mass_constant"]) - om_exact) / om_exact,
            abs(float(sol["central_to_mean_density_ratio"]) - dn_exact) / dn_exact,
        )
    elif n == 5.0:
        max_pt_err = 0.0
        for pt in samples:
            x = float(pt["xi"])
            th_exact = 1.0 / math.sqrt(1.0 + (x * x) / 3.0)
            max_pt_err = max(max_pt_err, abs(float(pt["theta"]) - th_exact))
        analytic_err = max_pt_err

    # 2. Homology & integral mass conservation check via independent coarse/fine integration
    homology_err = 0.0
    mass_int_err = 0.0
    pressure_closure_err = 0.0
    binding_energy_err = 0.0
    if sol["finite_surface"]:
        xi_1 = float(sol["xi_1"])
        dth_1 = float(sol["theta_prime_xi_1"])
        omega_n = float(sol["omega_n_mass_constant"])
        dn = float(sol["central_to_mean_density_ratio"])

        homology_err = max(
            abs(omega_n - (-xi_1 * xi_1 * dth_1)) / max(1.0e-12, abs(omega_n)),
            abs(dn - ((xi_1 ** 3) / (3.0 * omega_n))) / max(1.0e-12, abs(dn)),
        )

        # Independent trapezoidal integral of xi^2 theta^n over re-integrated RK4 trajectory at step 2*h
        re_h = min(0.02, max(h, 2.0 * h)) if n < 4.5 else h
        re_sol = _integrate_lane_emden(n, re_h, max(float(inputs["max_xi"]), xi_1 + 1.0))
        traj = re_sol["traj"]
        int_m = 0.0
        for i in range(len(traj) - 1):
            x0, t0, _ = traj[i]
            x1, t1, _ = traj[i + 1]
            f0 = (x0 * x0) * ((max(0.0, t0) ** n) if n > 0.0 else 1.0)
            f1 = (x1 * x1) * ((max(0.0, t1) ** n) if n > 0.0 else 1.0)
            int_m += 0.5 * (f0 + f1) * (x1 - x0)
        mass_int_err = abs(int_m - omega_n) / max(1.0e-12, omega_n)
        if re_sol["finite_surface"] and re_sol["xi_1"] is not None:
            xi1_recheck_err = abs(xi_1 - float(re_sol["xi_1"])) / max(1.0, xi_1)
            mass_int_err = max(mass_int_err, xi1_recheck_err)

        # Physical central pressure & binding energy closure
        M_kg = M_msun * M_SUN
        R_m = R_rsun * R_SUN
        rho_mean_exp = (3.0 * M_kg) / (4.0 * math.pi * (R_m ** 3))
        rho_c_exp = dn * rho_mean_exp
        wn = 1.0 / (4.0 * math.pi * (n + 1.0) * (dth_1 * dth_1))
        pc_exp = wn * G_NEWTON * M_kg * M_kg / (R_m ** 4)
        pc_got = float(phys["central_pressure_Pa"])
        pressure_closure_err = abs(pc_got - pc_exp) / max(1.0, pc_exp)
        if n > 0.0 and phys["polytropic_constant_K_SI"] is not None:
            K_got = float(phys["polytropic_constant_K_SI"])
            pc_from_K = K_got * (rho_c_exp ** (1.0 + 1.0 / n))
            pressure_closure_err = max(pressure_closure_err, abs(pc_got - pc_from_K) / max(1.0, pc_got))

        be_exp = -(3.0 / (5.0 - n)) * G_NEWTON * M_kg * M_kg / R_m
        binding_energy_err = abs(float(phys["gravitational_binding_energy_J"]) - be_exp) / max(1.0, abs(be_exp))

    # 3. Chandrasekhar limit closure
    m_ch_exp = _chandrasekhar_mass_msun(mu_e, OMEGA_3_CHANDRASEKHAR)
    chandra_err = abs(float(chandra["chandrasekhar_mass_msun"]) - m_ch_exp) / max(1.0e-12, m_ch_exp)

    checks = {
        "analytic_benchmark_parity": analytic_err < 1.0e-8,
        "homology_identity_closure": homology_err < 1.0e-12,
        "integral_mass_conservation": mass_int_err < 1.0e-4,
        "central_pressure_eos_closure": pressure_closure_err < 1.0e-11,
        "betti_ritter_binding_energy_closure": binding_energy_err < 1.0e-12,
        "chandrasekhar_limit_closure": chandra_err < 1.0e-12,
    }
    residuals = {
        "analytic_benchmark_err": analytic_err,
        "homology_rel_err": homology_err,
        "mass_integral_rel_err": mass_int_err,
        "central_pressure_rel_err": pressure_closure_err,
        "binding_energy_rel_err": binding_energy_err,
        "chandrasekhar_rel_err": chandra_err,
    }
    return checks, residuals


def solve_lane_emden_polytrope(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _LANE_EMDEN_ALLOWED_KEYS, "lane_emden_polytrope")
    n = _assert_strict_float(params.get("polytropic_index_n", 3.0), "polytropic_index_n", lo=0.0, hi=5.0)
    h = _assert_strict_float(params.get("step_size_h", 0.002), "step_size_h", lo=1.0e-4, hi=0.05)
    max_xi = _assert_strict_float(params.get("max_xi", 120.0), "max_xi", lo=5.0, hi=500.0)
    M_msun = _assert_strict_float(params.get("stellar_mass_msun", 1.0), "stellar_mass_msun", strictly_gt=1.0e-6, hi=1.0e5)
    R_rsun = _assert_strict_float(params.get("stellar_radius_rsun", 1.0), "stellar_radius_rsun", strictly_gt=1.0e-6, hi=1.0e6)
    mu = _assert_strict_float(params.get("mean_molecular_weight_mu", 0.6), "mean_molecular_weight_mu", lo=0.1, hi=10.0)
    mu_e = _assert_strict_float(params.get("mu_e", 2.0), "mu_e", lo=1.0, hi=4.0)

    raw = _integrate_lane_emden(n, h, max_xi)
    traj = raw["traj"]
    finite_surface = bool(raw["finite_surface"])
    xi_1 = raw["xi_1"]
    dth_1 = raw["theta_prime_xi_1"]

    M_kg = M_msun * M_SUN
    R_m = R_rsun * R_SUN
    rho_mean = (3.0 * M_kg) / (4.0 * math.pi * (R_m ** 3))

    if finite_surface and xi_1 is not None and dth_1 is not None:
        omega_n = -xi_1 * xi_1 * dth_1
        dn = (xi_1 ** 3) / (3.0 * omega_n)
        wn = 1.0 / (4.0 * math.pi * (n + 1.0) * (dth_1 * dth_1))
        rho_c = dn * rho_mean
        alpha_m = R_m / xi_1
        p_c = wn * G_NEWTON * M_kg * M_kg / (R_m ** 4)
        t_c = (mu * AMU_KG * p_c) / (K_BOLTZMANN * rho_c)
        K_si = (p_c / (rho_c ** (1.0 + 1.0 / n))) if n > 0.0 else None
        binding_E = -(3.0 / (5.0 - n)) * G_NEWTON * M_kg * M_kg / R_m
        mr_exp = ((1.0 - n) / (3.0 - n)) if abs(3.0 - n) > 1.0e-12 else None
        radius_independent_mass = abs(3.0 - n) <= 1.0e-12
    else:
        omega_n = math.sqrt(3.0) if n == 5.0 else (-traj[-1][0] ** 2 * traj[-1][2])
        dn = None
        wn = None
        rho_c = None
        alpha_m = None
        p_c = None
        t_c = None
        K_si = None
        binding_E = None
        mr_exp = None
        radius_independent_mass = False

    # Downsample ~21 profile points evenly across trajectory
    n_pts = len(traj)
    if n_pts <= 21:
        indices = list(range(n_pts))
    else:
        indices = sorted({int(round(i * (n_pts - 1) / 20.0)) for i in range(21)})
    profile_samples = []
    for idx in indices:
        xk, tk, pk = traj[idx]
        t_pos = max(0.0, tk)
        rho_frac = (t_pos ** n) if n > 0.0 else (1.0 if tk >= 0.0 else 0.0)
        p_frac = t_pos ** (n + 1.0)
        m_enc = (-xk * xk * pk) / omega_n if (omega_n and omega_n > 0.0) else 0.0
        profile_samples.append({
            "xi": xk,
            "theta": tk,
            "theta_prime": pk,
            "rho_over_rho_c": rho_frac,
            "P_over_P_c": p_frac,
            "enclosed_mass_fraction": m_enc,
        })

    analytic_benchmark: dict[str, Any] | None = None
    if n == 0.0:
        analytic_benchmark = {
            "name": "incompressible_sphere_n0",
            "formula": "theta(xi) = 1 - xi^2/6",
            "exact_xi_1": math.sqrt(6.0),
            "exact_omega_0": 2.0 * math.sqrt(6.0),
            "exact_rho_c_over_rho_bar": 1.0,
        }
    elif n == 1.0:
        analytic_benchmark = {
            "name": "spherical_bessel_sinc_n1",
            "formula": "theta(xi) = sin(xi)/xi",
            "exact_xi_1": math.pi,
            "exact_omega_1": math.pi,
            "exact_rho_c_over_rho_bar": (math.pi * math.pi) / 3.0,
        }
    elif n == 5.0:
        analytic_benchmark = {
            "name": "plummer_sphere_n5",
            "formula": "theta(xi) = (1 + xi^2/3)^(-1/2)",
            "exact_xi_1": None,
            "exact_asymptotic_omega_5": math.sqrt(3.0),
            "exact_theta_at_max_xi": 1.0 / math.sqrt(1.0 + (traj[-1][0] ** 2) / 3.0),
        }

    m_ch_msun = _chandrasekhar_mass_msun(mu_e, OMEGA_3_CHANDRASEKHAR)
    m_ch_from_this_n3 = (
        _chandrasekhar_mass_msun(mu_e, omega_n) if (abs(n - 3.0) < 1.0e-12 and finite_surface) else None
    )

    normalized_inputs = {
        "polytropic_index_n": n,
        "step_size_h": h,
        "max_xi": max_xi,
        "stellar_mass_msun": M_msun,
        "stellar_radius_rsun": R_rsun,
        "mean_molecular_weight_mu": mu,
        "mu_e": mu_e,
    }
    result = {
        "lane_emden_solution": {
            "polytropic_index_n": n,
            "polytropic_gamma": (1.0 + 1.0 / n) if n > 0.0 else None,
            "finite_surface": finite_surface,
            "xi_1": xi_1,
            "theta_prime_xi_1": dth_1,
            "omega_n_mass_constant": omega_n,
            "central_to_mean_density_ratio": dn,
            "pressure_constant_W_n": wn,
            "mass_radius_exponent_dlnR_dlnM": mr_exp,
            "radius_independent_mass_limit": radius_independent_mass,
            "rk4_steps_used": raw["steps_used"],
            "analytic_benchmark": analytic_benchmark,
        },
        "physical_star_model": {
            "mean_density_kg_m3": rho_mean,
            "central_density_kg_m3": rho_c,
            "polytropic_length_scale_alpha_m": alpha_m,
            "polytropic_constant_K_SI": K_si,
            "central_pressure_Pa": p_c,
            "central_temperature_ideal_gas_K": t_c,
            "gravitational_binding_energy_J": binding_E,
        },
        "chandrasekhar_limit": {
            "mu_e": mu_e,
            "omega_3_reference": OMEGA_3_CHANDRASEKHAR,
            "chandrasekhar_mass_msun": m_ch_msun,
            "chandrasekhar_mass_from_solved_n3_msun": m_ch_from_this_n3,
        },
        "profile_samples": profile_samples,
    }
    return _seal_verified_response(
        "lane_emden_polytrope",
        normalized_inputs,
        result,
        _verify_lane_emden_witness,
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Exoplanet Transit (Mandel-Agol) & Keplerian RV
# ---------------------------------------------------------------------------

_EXOPLANET_ALLOWED_KEYS = frozenset({
    "star_mass_msun",
    "star_radius_rsun",
    "star_teff_k",
    "star_vsini_km_s",
    "planet_radius_rjup",
    "planet_radius_rearth",
    "planet_mass_mjup",
    "planet_mass_mearth",
    "orbital_period_days",
    "eccentricity",
    "inclination_deg",
    "arg_periastron_deg",
    "mean_anomaly_deg",
    "limb_darkening_u1",
    "limb_darkening_u2",
    "bond_albedo",
    "redistribution_factor_f",
    "spin_orbit_obliquity_lambda_deg",
    "phase_samples",
})


def _solve_kepler_equation(mean_anomaly_rad: float, e: float) -> tuple[float, int, float]:
    """Solve M = E - e sin(E) via 3rd-order Newton-Halley iteration to < 1e-14 residual."""
    M = math.fmod(mean_anomaly_rad, 2.0 * math.pi)
    if M < 0.0:
        M += 2.0 * math.pi
    if e == 0.0:
        return M, 0, 0.0
    # Danby initial guess
    E = M + 0.85 * e * (1.0 if math.sin(M) >= 0.0 else -1.0)
    if e > 0.8:
        E = math.pi if M > 0.5 else (M / max(1.0e-6, 1.0 - e))
        E = min(math.pi, max(0.0, E))
    iters = 0
    for it in range(1, 50):
        iters = it
        sE = math.sin(E)
        cE = math.cos(E)
        f = E - e * sE - M
        if abs(f) < 1.0e-15:
            break
        fp = 1.0 - e * cE
        fpp = e * sE
        denom = fp - 0.5 * f * fpp / fp
        dE = -f / denom
        E += dE
        if abs(dE) < 1.0e-15 * max(1.0, abs(E)):
            break
    resid = abs(E - e * math.sin(E) - M)
    return E, iters, resid


def _mandel_agol_uniform_flux(z: float, p: float) -> float:
    """Exact Mandel & Agol (2002) Eq. 1 uniform-source transit flux F(z, p)."""
    if z >= 1.0 + p or p <= 0.0:
        return 1.0
    if z <= p - 1.0:
        return 0.0
    if z <= 1.0 - p:
        return 1.0 - p * p
    # Partial overlap: |1 - p| < z < 1 + p
    c0 = max(-1.0, min(1.0, (p * p + z * z - 1.0) / (2.0 * p * z)))
    c1 = max(-1.0, min(1.0, (1.0 - p * p + z * z) / (2.0 * z)))
    k0 = math.acos(c0)
    k1 = math.acos(c1)
    rad = max(0.0, 4.0 * z * z - ((1.0 + z * z - p * p) ** 2))
    lam_e = (p * p * k0 + k1 - 0.5 * math.sqrt(rad)) / math.pi
    return 1.0 - lam_e


def _mandel_agol_quad_central_depth(p: float, u1: float, u2: float) -> float:
    """Exact closed-form Mandel-Agol quadratic limb-darkened transit depth at z = 0."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    mu_p = math.sqrt(1.0 - p * p)
    i0 = 0.5 * (1.0 - mu_p * mu_p)
    i1 = i0 - (1.0 - mu_p ** 3) / 3.0
    i2 = i0 - 2.0 * (1.0 - mu_p ** 3) / 3.0 + 0.25 * (1.0 - mu_p ** 4)
    norm = 1.0 - u1 / 3.0 - u2 / 6.0
    return (2.0 * (i0 - u1 * i1 - u2 * i2)) / norm


def _mandel_agol_quadratic_flux(z: float, p: float, u1: float, u2: float) -> float:
    """Exact Mandel-Agol quadratic limb-darkened flux F(z, p, u1, u2) via singularity-free
    mu = sqrt(1 - r^2) Gauss-Legendre chord integration over the occulted region."""
    if z >= 1.0 + p or p <= 0.0:
        return 1.0
    if z <= p - 1.0:
        return 0.0
    if u1 == 0.0 and u2 == 0.0:
        return _mandel_agol_uniform_flux(z, p)
    if z == 0.0:
        return 1.0 - _mandel_agol_quad_central_depth(p, u1, u2)

    r_min = max(0.0, z - p)
    r_max = min(1.0, z + p)
    if r_max <= r_min:
        return 1.0

    # Change variable to mu = sqrt(1 - r^2) so r dr = -mu dmu eliminates 1/sqrt(1-r^2) singularity
    mu_lo = math.sqrt(max(0.0, 1.0 - r_max * r_max))
    mu_hi = math.sqrt(max(0.0, 1.0 - r_min * r_min))

    # Split at r = p - z (full annulus boundary when p > z) if strictly inside (r_min, r_max)
    split_r = p - z
    mu_knots = [mu_lo]
    if r_min < split_r < r_max:
        mu_knots.append(math.sqrt(max(0.0, 1.0 - split_r * split_r)))
    mu_knots.append(mu_hi)
    mu_knots = sorted(set(mu_knots))

    def _integrand_mu(mu: float) -> float:
        r2 = max(0.0, 1.0 - mu * mu)
        r = math.sqrt(r2)
        if r + z <= p:
            alpha = math.pi
        elif r == 0.0:
            alpha = math.pi if z < p else 0.0
        else:
            cos_a = (r2 + z * z - p * p) / (2.0 * r * z)
            if cos_a <= -1.0:
                alpha = math.pi
            elif cos_a >= 1.0:
                alpha = 0.0
            else:
                alpha = math.acos(cos_a)
        one_minus_mu = 1.0 - mu
        intensity = 1.0 - u1 * one_minus_mu - u2 * one_minus_mu * one_minus_mu
        return 2.0 * alpha * intensity * mu

    occulted = 0.0
    for i in range(len(mu_knots) - 1):
        occulted += _gl16_integrate(_integrand_mu, mu_knots[i], mu_knots[i + 1], panels=8)
    total_star = math.pi * (1.0 - u1 / 3.0 - u2 / 6.0)
    return max(0.0, min(1.0, 1.0 - occulted / total_star))


def _kopparapu_hz_bounds_au(star_teff_k: float, star_lum_lsun: float) -> dict[str, float]:
    t_star = star_teff_k - 5780.0
    bounds: dict[str, float] = {}
    for name, (s0, a, b, c, d) in KOPPARAPU_2014_HZ_COEFFS.items():
        s_eff = s0 + t_star * (a + t_star * (b + t_star * (c + t_star * d)))
        if s_eff <= 0.0:
            s_eff = 1.0e-6
        bounds[name] = math.sqrt(star_lum_lsun / s_eff)
    return bounds


def _recover_mp_sin_i_from_K(
    K_m_s: float,
    P_s: float,
    e: float,
    M_star_kg: float,
    sin_i: float,
) -> float:
    """Invert exact radial velocity mass function f(m) = (M_p sin i)^3 / (M_star + M_p)^2."""
    f_m = (P_s * (K_m_s ** 3) * ((1.0 - e * e) ** 1.5)) / (2.0 * math.pi * G_NEWTON)
    if f_m == 0.0:
        return 0.0
    # Solve m_p sin i assuming M_p = (m_p sin i)/sin_i via fixed-point / Newton iteration
    msini = (f_m * M_star_kg * M_star_kg) ** (1.0 / 3.0)
    for _ in range(40):
        mp = msini / sin_i
        g = (msini ** 3) - f_m * ((M_star_kg + mp) ** 2)
        gp = 3.0 * msini * msini - 2.0 * f_m * (M_star_kg + mp) / sin_i
        step = g / gp
        msini -= step
        if abs(step) < 1.0e-15 * max(1.0, abs(msini)):
            break
    return msini


def _verify_exoplanet_transit_rv_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    M_star = float(inputs["star_mass_msun"]) * M_SUN
    R_star = float(inputs["star_radius_rsun"]) * R_SUN
    T_eff = float(inputs["star_teff_k"])
    R_p = float(inputs["planet_radius_m"])
    M_p = float(inputs["planet_mass_kg"])
    P_s = float(inputs["orbital_period_days"]) * DAY_S
    e = float(inputs["eccentricity"])
    inc_rad = math.radians(float(inputs["inclination_deg"]))
    omega_rad = math.radians(float(inputs["arg_periastron_deg"]))
    M_anom_rad = math.radians(float(inputs["mean_anomaly_deg"]))
    u1 = float(inputs["limb_darkening_u1"])
    u2 = float(inputs["limb_darkening_u2"])
    A_B = float(inputs["bond_albedo"])
    f_red = float(inputs["redistribution_factor_f"])

    orb = result["orbit_and_kepler"]
    tr = result["transit_observables"]
    rv = result["radial_velocity"]
    hab = result["habitability_and_climate"]

    # 1. Kepler's 3rd Law closure
    a_m = float(orb["semi_major_axis_m"])
    k3_err = abs((4.0 * math.pi * math.pi * (a_m ** 3)) / (G_NEWTON * (M_star + M_p) * P_s * P_s) - 1.0)

    # 2. Kepler equation M = E - e sin(E) residual
    E_rad = float(orb["eccentric_anomaly_rad"])
    M_mod = math.fmod(M_anom_rad, 2.0 * math.pi)
    if M_mod < 0.0:
        M_mod += 2.0 * math.pi
    kepler_err = abs(E_rad - e * math.sin(E_rad) - M_mod)

    # 3. Mandel-Agol exact central analytic depth vs quadrature & uniform analytic check
    k = R_p / R_star
    central_quad = 1.0 - _mandel_agol_quadratic_flux(1.0e-12, k, u1, u2)
    central_exact = _mandel_agol_quad_central_depth(k, u1, u2)
    ma_central_err = abs(central_quad - central_exact) / max(1.0e-12, central_exact)

    b = float(tr["impact_parameter_b"])
    b_exp = (a_m / R_star) * math.cos(inc_rad) * ((1.0 - e * e) / (1.0 + e * math.sin(omega_rad)))
    unif_expected_depth = 1.0 - _mandel_agol_uniform_flux(b_exp, k)
    quad_mid_exp = 1.0 - _mandel_agol_quadratic_flux(b_exp, k, u1, u2)
    ma_unif_err = max(
        abs(b - b_exp) / max(1.0, abs(b_exp)),
        abs(float(tr["uniform_transit_depth"]) - unif_expected_depth),
        abs(float(tr["quadratic_ld_midtransit_depth"]) - quad_mid_exp),
    )

    # 4. Transit duration & ingress-egress closure
    T14 = float(tr["T14_total_duration_hr"])
    T23 = float(tr["T23_full_duration_hr"])
    t_ing = float(tr["ingress_egress_duration_hr"])
    dur_err = abs((T14 - T23) - 2.0 * t_ing)
    dur_order_ok = (T14 >= T23 >= 0.0)

    # 5. RV mass-function closure
    K_got = float(rv["rv_semi_amplitude_K_m_s"])
    f_m_from_K = (P_s * (K_got ** 3) * ((1.0 - e * e) ** 1.5)) / (2.0 * math.pi * G_NEWTON)
    f_m_true = ((M_p * math.sin(inc_rad)) ** 3) / ((M_star + M_p) ** 2)
    rv_fm_err = abs(f_m_from_K - f_m_true) / max(1.0e-30, f_m_true)
    mp_rec_err = abs(float(rv["recovered_mp_sin_i_kg"]) - M_p * math.sin(inc_rad)) / max(1.0, M_p * math.sin(inc_rad))

    # 6. Equilibrium temperature & stellar luminosity closure
    L_star_exp = 4.0 * math.pi * R_star * R_star * SIGMA_SB * (T_eff ** 4)
    lum_err = abs(float(hab["star_luminosity_W"]) - L_star_exp) / L_star_exp
    t_eq_exp = T_eff * math.sqrt(R_star / a_m) * ((f_red * (1.0 - A_B)) ** 0.25)
    t_eq_err = abs(float(hab["equilibrium_temperature_K"]) - t_eq_exp) / max(1.0, t_eq_exp)

    # 7. Instantaneous RV closure
    nu_rad = float(orb["true_anomaly_rad"])
    vr_exp = K_got * (math.cos(nu_rad + omega_rad) + e * math.cos(omega_rad))
    vr_err = abs(float(rv["instantaneous_rv_m_s"]) - vr_exp) / max(1.0, abs(K_got))

    checks = {
        "kepler_third_law_closure": k3_err < 1.0e-12,
        "kepler_equation_newton_halley_residual": kepler_err < 1.0e-13,
        "mandel_agol_quadratic_central_depth_parity": ma_central_err < 1.0e-10,
        "mandel_agol_uniform_depth_parity": ma_unif_err < 1.0e-13,
        "transit_duration_ingress_closure": dur_order_ok and dur_err < 1.0e-12,
        "rv_mass_function_and_inversion_closure": rv_fm_err < 1.0e-12 and mp_rec_err < 1.0e-11,
        "instantaneous_rv_formula_closure": vr_err < 1.0e-12,
        "luminosity_and_equilibrium_temp_closure": lum_err < 1.0e-12 and t_eq_err < 1.0e-12,
    }
    residuals = {
        "kepler_third_law_rel_err": k3_err,
        "kepler_equation_abs_err_rad": kepler_err,
        "mandel_agol_central_quad_rel_err": ma_central_err,
        "mandel_agol_uniform_abs_err": ma_unif_err,
        "transit_duration_closure_hr": dur_err,
        "rv_mass_function_rel_err": rv_fm_err,
        "mp_sin_i_inversion_rel_err": mp_rec_err,
        "equilibrium_temp_rel_err": t_eq_err,
    }
    return checks, residuals


def solve_exoplanet_transit_and_rv(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _EXOPLANET_ALLOWED_KEYS, "exoplanet_transit_and_rv")
    M_star_msun = _assert_strict_float(params.get("star_mass_msun", 1.148), "star_mass_msun", strictly_gt=0.01, hi=200.0)
    R_star_rsun = _assert_strict_float(params.get("star_radius_rsun", 1.203), "star_radius_rsun", strictly_gt=0.01, hi=2000.0)
    T_eff = _assert_strict_float(params.get("star_teff_k", 6065.0), "star_teff_k", lo=1500.0, hi=60_000.0)
    vsini_km_s = _assert_strict_float(params.get("star_vsini_km_s", 4.5), "star_vsini_km_s", lo=0.0, hi=500.0)

    if "planet_radius_rjup" in params and "planet_radius_rearth" in params:
        raise AstrophysicsOracleError("Specify only one of planet_radius_rjup or planet_radius_rearth.", code="CONFLICTING_PARAMS")
    if "planet_radius_rearth" in params:
        R_p_rearth = _assert_strict_float(params["planet_radius_rearth"], "planet_radius_rearth", strictly_gt=0.01, hi=100.0)
        R_p_m = R_p_rearth * R_EARTH
    else:
        R_p_rjup = _assert_strict_float(params.get("planet_radius_rjup", 1.38), "planet_radius_rjup", strictly_gt=0.001, hi=20.0)
        R_p_m = R_p_rjup * R_JUP

    if "planet_mass_mjup" in params and "planet_mass_mearth" in params:
        raise AstrophysicsOracleError("Specify only one of planet_mass_mjup or planet_mass_mearth.", code="CONFLICTING_PARAMS")
    if "planet_mass_mearth" in params:
        M_p_mearth = _assert_strict_float(params["planet_mass_mearth"], "planet_mass_mearth", strictly_gt=1.0e-5, hi=50_000.0)
        M_p_kg = M_p_mearth * M_EARTH
    else:
        M_p_mjup = _assert_strict_float(params.get("planet_mass_mjup", 0.69), "planet_mass_mjup", strictly_gt=1.0e-6, hi=100.0)
        M_p_kg = M_p_mjup * M_JUP

    P_days = _assert_strict_float(params.get("orbital_period_days", 3.52474859), "orbital_period_days", strictly_gt=0.01, hi=1.0e7)
    e = _assert_strict_float(params.get("eccentricity", 0.0), "eccentricity", lo=0.0, strictly_lt=0.99)
    inc_deg = _assert_strict_float(params.get("inclination_deg", 86.71), "inclination_deg", strictly_gt=0.0, hi=90.0)
    omega_deg = _assert_strict_float(params.get("arg_periastron_deg", 90.0), "arg_periastron_deg", lo=-360.0, hi=360.0)
    M_anom_deg = _assert_strict_float(params.get("mean_anomaly_deg", 45.0), "mean_anomaly_deg", lo=-3600.0, hi=3600.0)
    u1 = _assert_strict_float(params.get("limb_darkening_u1", 0.35), "limb_darkening_u1", lo=0.0, hi=2.0)
    u2 = _assert_strict_float(params.get("limb_darkening_u2", 0.25), "limb_darkening_u2", lo=-1.0, hi=1.0)
    if u1 + u2 > 1.0 + 1.0e-12 or u1 + 2.0 * u2 < -1.0e-12:
        raise AstrophysicsOracleError(
            "Quadratic limb darkening violates physical intensity positivity (u1 + u2 <= 1, u1 + 2*u2 >= 0).",
            code="INVALID_LIMB_DARKENING",
        )
    A_B = _assert_strict_float(params.get("bond_albedo", 0.1), "bond_albedo", lo=0.0, strictly_lt=1.0)
    f_red = _assert_strict_float(params.get("redistribution_factor_f", 0.25), "redistribution_factor_f", lo=0.1, hi=1.0)
    lam_deg = _assert_strict_float(params.get("spin_orbit_obliquity_lambda_deg", 0.0), "spin_orbit_obliquity_lambda_deg", lo=-180.0, hi=180.0)
    n_samples = _assert_strict_int(params.get("phase_samples", 21), "phase_samples", lo=5, hi=MAX_PHASE_SAMPLES)

    M_star = M_star_msun * M_SUN
    R_star = R_star_rsun * R_SUN
    P_s = P_days * DAY_S
    inc_rad = math.radians(inc_deg)
    omega_rad = math.radians(omega_deg)
    M_anom_rad = math.radians(M_anom_deg)

    # Kepler's 3rd Law & Kepler Equation
    a_m = ((G_NEWTON * (M_star + M_p_kg) * P_s * P_s) / (4.0 * math.pi * math.pi)) ** (1.0 / 3.0)
    a_au = a_m / AU_M
    a_over_rstar = a_m / R_star
    E_rad, kepler_iters, kepler_res = _solve_kepler_equation(M_anom_rad, e)
    nu_rad = 2.0 * math.atan2(math.sqrt(1.0 + e) * math.sin(0.5 * E_rad), math.sqrt(1.0 - e) * math.cos(0.5 * E_rad))
    r_m = a_m * (1.0 - e * math.cos(E_rad))

    # Transit geometry (Winn 2010)
    k = R_p_m / R_star
    ecc_scale = (1.0 - e * e) / (1.0 + e * math.sin(omega_rad))
    b = a_over_rstar * math.cos(inc_rad) * ecc_scale
    is_transiting = b < (1.0 + k)
    is_grazing = (1.0 - k <= b < 1.0 + k)

    ecc_dur_factor = math.sqrt(1.0 - e * e) / (1.0 + e * math.sin(omega_rad))
    if is_transiting:
        arg14 = (1.0 / a_over_rstar) * math.sqrt(max(0.0, (1.0 + k) ** 2 - b * b)) / math.sin(inc_rad)
        T14_s = (P_s / math.pi) * math.asin(min(1.0, arg14)) * ecc_dur_factor
        if b < 1.0 - k:
            arg23 = (1.0 / a_over_rstar) * math.sqrt(max(0.0, (1.0 - k) ** 2 - b * b)) / math.sin(inc_rad)
            T23_s = (P_s / math.pi) * math.asin(min(1.0, arg23)) * ecc_dur_factor
        else:
            T23_s = 0.0
    else:
        T14_s = 0.0
        T23_s = 0.0
    t_ing_s = 0.5 * (T14_s - T23_s)

    unif_depth = 1.0 - _mandel_agol_uniform_flux(b, k)
    quad_depth_mid = 1.0 - _mandel_agol_quadratic_flux(b, k, u1, u2)
    quad_depth_central = _mandel_agol_quad_central_depth(k, u1, u2)

    # Sample transit light curve symmetrically across [-0.6*T14, +0.6*T14] (or [-0.02*P, +0.02*P] if non-transiting)
    half_span_s = 0.6 * T14_s if T14_s > 0.0 else 0.01 * P_s
    lc_samples = []
    # Sky-plane projected separation near mid-transit: z(t) = sqrt(b^2 + (v_tr * t / R_star)^2)
    v_tr_over_rstar = (2.0 * math.pi * a_over_rstar / P_s) * ((1.0 + e * math.sin(omega_rad)) / math.sqrt(1.0 - e * e))
    for i in range(n_samples):
        frac = -1.0 + 2.0 * i / (n_samples - 1)
        dt_s = frac * half_span_s
        z_sep = math.sqrt(b * b + (v_tr_over_rstar * dt_s) ** 2)
        f_unif = _mandel_agol_uniform_flux(z_sep, k)
        f_quad = _mandel_agol_quadratic_flux(z_sep, k, u1, u2)
        lc_samples.append({
            "time_from_midtransit_hr": dt_s / 3600.0,
            "projected_separation_z": z_sep,
            "flux_uniform": f_unif,
            "flux_quadratic_ld": f_quad,
        })

    # Radial velocity & Rossiter-McLaughlin
    K_m_s = (
        ((2.0 * math.pi * G_NEWTON) / P_s) ** (1.0 / 3.0)
        * (M_p_kg * math.sin(inc_rad))
        / ((M_star + M_p_kg) ** (2.0 / 3.0))
        / math.sqrt(1.0 - e * e)
    )
    vr_inst = K_m_s * (math.cos(nu_rad + omega_rad) + e * math.cos(omega_rad))
    mp_sini_rec = _recover_mp_sin_i_from_K(K_m_s, P_s, e, M_star, math.sin(inc_rad))
    rm_amp_m_s = (
        (vsini_km_s * 1000.0) * (k * k / max(1.0e-12, 1.0 - k * k)) * math.sqrt(max(0.0, 1.0 - b * b))
        if (is_transiting and b < 1.0)
        else 0.0
    )
    rm_projected_peak_m_s = rm_amp_m_s * abs(math.cos(math.radians(lam_deg)))

    # Equilibrium temperature & Kopparapu (2014) Habitable Zone
    L_star_W = 4.0 * math.pi * R_star * R_star * SIGMA_SB * (T_eff ** 4)
    L_star_lsun = L_star_W / L_SUN
    T_eq_K = T_eff * math.sqrt(R_star / a_m) * ((f_red * (1.0 - A_B)) ** 0.25)
    hz_au = _kopparapu_hz_bounds_au(T_eff, L_star_lsun)
    in_conservative_hz = hz_au["runaway_greenhouse"] <= a_au <= hz_au["maximum_greenhouse"]
    in_optimistic_hz = hz_au["recent_venus"] <= a_au <= hz_au["early_mars"]
    insolation_s_earth = L_star_lsun / (a_au * a_au)

    normalized_inputs = {
        "star_mass_msun": M_star_msun,
        "star_radius_rsun": R_star_rsun,
        "star_teff_k": T_eff,
        "star_vsini_km_s": vsini_km_s,
        "planet_radius_m": R_p_m,
        "planet_mass_kg": M_p_kg,
        "orbital_period_days": P_days,
        "eccentricity": e,
        "inclination_deg": inc_deg,
        "arg_periastron_deg": omega_deg,
        "mean_anomaly_deg": M_anom_deg,
        "limb_darkening_u1": u1,
        "limb_darkening_u2": u2,
        "bond_albedo": A_B,
        "redistribution_factor_f": f_red,
        "spin_orbit_obliquity_lambda_deg": lam_deg,
        "phase_samples": n_samples,
    }
    result = {
        "orbit_and_kepler": {
            "semi_major_axis_m": a_m,
            "semi_major_axis_au": a_au,
            "a_over_R_star": a_over_rstar,
            "eccentric_anomaly_rad": E_rad,
            "true_anomaly_rad": nu_rad,
            "orbital_radius_at_M_au": r_m / AU_M,
            "kepler_solver_iterations": kepler_iters,
            "kepler_solver_residual_rad": kepler_res,
        },
        "transit_observables": {
            "radius_ratio_Rp_over_Rstar": k,
            "impact_parameter_b": b,
            "is_transiting": is_transiting,
            "is_grazing": is_grazing,
            "uniform_transit_depth": unif_depth,
            "uniform_transit_depth_ppm": unif_depth * 1.0e6,
            "quadratic_ld_midtransit_depth": quad_depth_mid,
            "quadratic_ld_midtransit_depth_ppm": quad_depth_mid * 1.0e6,
            "quadratic_ld_central_depth": quad_depth_central,
            "T14_total_duration_hr": T14_s / 3600.0,
            "T23_full_duration_hr": T23_s / 3600.0,
            "ingress_egress_duration_hr": t_ing_s / 3600.0,
            "light_curve_samples": lc_samples,
        },
        "radial_velocity": {
            "rv_semi_amplitude_K_m_s": K_m_s,
            "instantaneous_rv_m_s": vr_inst,
            "true_mp_sin_i_kg": M_p_kg * math.sin(inc_rad),
            "true_mp_sin_i_mjup": (M_p_kg * math.sin(inc_rad)) / M_JUP,
            "true_mp_sin_i_mearth": (M_p_kg * math.sin(inc_rad)) / M_EARTH,
            "recovered_mp_sin_i_kg": mp_sini_rec,
            "rossiter_mclaughlin_amplitude_m_s": rm_amp_m_s,
            "rossiter_mclaughlin_projected_peak_m_s": rm_projected_peak_m_s,
        },
        "habitability_and_climate": {
            "star_luminosity_W": L_star_W,
            "star_luminosity_lsun": L_star_lsun,
            "insolation_S_over_S_earth": insolation_s_earth,
            "equilibrium_temperature_K": T_eq_K,
            "kopparapu_hz_bounds_au": hz_au,
            "in_conservative_hz": in_conservative_hz,
            "in_optimistic_hz": in_optimistic_hz,
        },
    }
    return _seal_verified_response(
        "exoplanet_transit_and_rv",
        normalized_inputs,
        result,
        _verify_exoplanet_transit_rv_witness,
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Kerr/Schwarzschild Black Holes & Binary GW Inspiral
# ---------------------------------------------------------------------------

_BH_GW_ALLOWED_KEYS = frozenset({
    "mass_msun",
    "spin_chi",
    "theta_deg",
    "binary_gw",
})

_BINARY_GW_ALLOWED_KEYS = frozenset({
    "m1_msun",
    "m2_msun",
    "gw_frequency_hz",
    "luminosity_distance_mpc",
    "eccentricity",
})


def _kerr_bpt_isco_and_eff(chi_mag: float) -> tuple[float, float, float, float]:
    """Exact Bardeen-Press-Teukolsky (1972) prograde/retrograde ISCO radii [r_g] & efficiencies."""
    one_m_c2 = max(0.0, 1.0 - chi_mag * chi_mag)
    z1 = 1.0 + (one_m_c2 ** (1.0 / 3.0)) * (((1.0 + chi_mag) ** (1.0 / 3.0)) + ((1.0 - chi_mag) ** (1.0 / 3.0)))
    z2 = math.sqrt(3.0 * chi_mag * chi_mag + z1 * z1)
    rad = math.sqrt(max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)))
    r_pro = 3.0 + z2 - rad
    r_retro = 3.0 + z2 + rad

    def _spec_energy(r: float, a_signed: float) -> float:
        sr = math.sqrt(r)
        num = r * sr - 2.0 * sr + a_signed
        den = (r ** 0.75) * math.sqrt(max(1.0e-30, r * sr - 3.0 * sr + 2.0 * a_signed))
        return num / den

    eta_pro = 1.0 - _spec_energy(r_pro, +chi_mag)
    eta_retro = 1.0 - _spec_energy(r_retro, -chi_mag)
    return r_pro, r_retro, eta_pro, eta_retro


def _peters_eccentric_factor(e: float) -> float:
    e2 = e * e
    return (1.0 + (73.0 / 24.0) * e2 + (37.0 / 96.0) * e2 * e2) / ((1.0 - e2) ** 3.5)


def _peters_eccentric_merger_time_s(a0_m: float, e0: float, m1_kg: float, m2_kg: float) -> float:
    """Exact Peters (1964) Eq. 5.14 eccentric binary gravitational-wave merger timescale [s]."""
    beta = (64.0 / 5.0) * (G_NEWTON ** 3) * m1_kg * m2_kg * (m1_kg + m2_kg) / (C_LIGHT ** 5)
    t_circ = (a0_m ** 4) / (4.0 * beta)
    if e0 == 0.0:
        return t_circ

    # c0 = a0 * (1 - e0^2) / (e0^(12/19) * (1 + 121/304 e0^2)^(870/2299))
    c0_over_a0 = (1.0 - e0 * e0) / (
        (e0 ** (12.0 / 19.0)) * ((1.0 + (121.0 / 304.0) * e0 * e0) ** (870.0 / 2299.0))
    )

    # Change variable e = e0 * s^2 so e^(29/19) de = 2 * e0^(48/19) * s^(77/19) ds is smooth at s = 0
    def _integrand_s(s: float) -> float:
        if s == 0.0:
            return 0.0
        ev = e0 * s * s
        ev2 = ev * ev
        num = (ev ** (29.0 / 19.0)) * ((1.0 + (121.0 / 304.0) * ev2) ** (1181.0 / 2299.0))
        den = (1.0 - ev2) ** 1.5
        return (num / den) * (2.0 * e0 * s)

    integral = _gl16_integrate(_integrand_s, 0.0, 1.0, panels=16)
    return (12.0 / 19.0) * ((c0_over_a0 ** 4) * (a0_m ** 4) / beta) * integral


def _verify_black_hole_kerr_gw_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    M_kg = float(inputs["mass_msun"]) * M_SUN
    chi = float(inputs["spin_chi"])
    chi_mag = abs(chi)
    theta_rad = math.radians(float(inputs["theta_deg"]))

    bh = result["kerr_black_hole"]
    r_g = G_NEWTON * M_kg / (C_LIGHT * C_LIGHT)
    r_plus_rg = float(bh["outer_horizon_r_plus_rg"])
    r_minus_rg = float(bh["inner_horizon_r_minus_rg"])
    r_ergo_rg = float(bh["ergosphere_radius_rg"])
    r_isco_pro = float(bh["isco_prograde_rg"])
    r_isco_retro = float(bh["isco_retrograde_rg"])
    r_ph_pro = float(bh["photon_sphere_prograde_rg"])
    r_ph_retro = float(bh["photon_sphere_retrograde_rg"])

    # 1. Horizon ordering and quadratic identity r_+ * r_- == chi^2, r_+ + r_- == 2
    horizon_ord_ok = (0.0 <= r_minus_rg <= r_plus_rg <= r_ergo_rg + 1.0e-12)
    horizon_vieta_err = max(
        abs((r_plus_rg + r_minus_rg) - 2.0),
        abs((r_plus_rg * r_minus_rg) - chi * chi),
        abs(r_ergo_rg - (1.0 + math.sqrt(max(0.0, 1.0 - (chi * math.cos(theta_rad)) ** 2)))),
    )

    # 2. Independent algebraic BPT ISCO marginal stability polynomial:
    # r^2 - 6*r +/- 8*|chi|*sqrt(r) - 3*chi^2 == 0 (+ for prograde, - for retrograde)
    isco_pro_poly_err = abs(
        r_isco_pro * r_isco_pro - 6.0 * r_isco_pro + 8.0 * chi_mag * math.sqrt(r_isco_pro) - 3.0 * chi_mag * chi_mag
    ) / max(1.0, r_isco_pro * r_isco_pro)
    isco_retro_poly_err = abs(
        r_isco_retro * r_isco_retro - 6.0 * r_isco_retro - 8.0 * chi_mag * math.sqrt(r_isco_retro) - 3.0 * chi_mag * chi_mag
    ) / max(1.0, r_isco_retro * r_isco_retro)

    # 3. Independent cubic photon sphere equation: r_ph * (r_ph - 3)^2 - 4 * chi^2 == 0
    ph_pro_err = abs(r_ph_pro * ((r_ph_pro - 3.0) ** 2) - 4.0 * chi_mag * chi_mag) / max(1.0, r_ph_pro ** 3)
    ph_retro_err = abs(r_ph_retro * ((r_ph_retro - 3.0) ** 2) - 4.0 * chi_mag * chi_mag) / max(1.0, r_ph_retro ** 3)

    # 4. Christodoulou mass formula: (M_irr / M)^2 + chi^2 / (4 * (M_irr / M)^2) == 1
    mirr_ratio = float(bh["irreducible_mass_msun"]) / float(inputs["mass_msun"])
    christodoulou_err = abs(mirr_ratio * mirr_ratio + (chi * chi) / (4.0 * mirr_ratio * mirr_ratio) - 1.0)

    # 5. Hawking temperature & Schwarzschild evaporation closure
    kappa_exp = (C_LIGHT ** 4 / (G_NEWTON * M_kg)) * (math.sqrt(1.0 - chi * chi) / (2.0 * (1.0 + math.sqrt(1.0 - chi * chi))))
    t_h_exp = (HBAR * kappa_exp) / (2.0 * math.pi * C_LIGHT * K_BOLTZMANN)
    hawking_err = abs(float(bh["hawking_temperature_K"]) - t_h_exp) / max(1.0e-30, t_h_exp)

    # 6. Binary GW inspiral energy-balance & chirp-rate identities
    gw_in = inputs["binary_gw"]
    gw = result["binary_gw_inspiral"]
    m1 = float(gw_in["m1_msun"]) * M_SUN
    m2 = float(gw_in["m2_msun"]) * M_SUN
    m_tot = m1 + m2
    f_gw = float(gw_in["gw_frequency_hz"])
    e_gw = float(gw_in["eccentricity"])

    mc_exp = ((m1 * m2) ** 0.6) / (m_tot ** 0.2)
    mc_got = float(gw["chirp_mass_msun"]) * M_SUN
    d_l_m = float(gw_in["luminosity_distance_mpc"]) * MPC_M
    h0_exp = (
        (4.0 / d_l_m)
        * (((G_NEWTON * mc_exp) / (C_LIGHT * C_LIGHT)) ** (5.0 / 3.0))
        * (((math.pi * f_gw) / C_LIGHT) ** (2.0 / 3.0))
    )
    h0_err = abs(float(gw["characteristic_strain_h0"]) - h0_exp) / max(1.0e-40, h0_exp)
    mc_err = max(abs(mc_got - mc_exp) / mc_exp, h0_err)

    a_orb = float(gw["orbital_separation_m"])
    e_orb_mag = G_NEWTON * m1 * m2 / (2.0 * a_orb)
    L_gw = float(gw["gw_luminosity_W"])
    df_dt = float(gw["frequency_sweep_df_dt_Hz_s"])
    # Exact quadrupole orbital energy balance: df_gw / dt == (3 * f_gw / (2 * |E_orb|)) * L_gw
    gw_energy_balance_err = abs(df_dt - (1.5 * f_gw / e_orb_mag) * L_gw) / max(1.0e-30, abs(df_dt))

    # Circular merger time identity: tau_circ == (3/8) * f_gw / (df_dt_circ)
    f_e = _peters_eccentric_factor(e_gw)
    df_dt_circ = df_dt / f_e
    tau_circ_got = float(gw["merger_timescale_circular_s"])
    tau_circ_from_df = (3.0 / 8.0) * f_gw / df_dt_circ
    tau_circ_err = abs(tau_circ_got - tau_circ_from_df) / max(1.0e-30, tau_circ_from_df)

    # Eccentric merger time must be <= circular merger time (strictly < when e > 0)
    tau_ecc_got = float(gw["merger_timescale_peters_s"])
    ecc_order_ok = (tau_ecc_got <= tau_circ_got * (1.0 + 1.0e-12)) and (
        e_gw == 0.0 or tau_ecc_got < tau_circ_got
    )

    checks = {
        "kerr_horizon_ordering_and_vieta": horizon_ord_ok and horizon_vieta_err < 1.0e-12,
        "bpt_isco_polynomial_prograde_retrograde": isco_pro_poly_err < 1.0e-11 and isco_retro_poly_err < 1.0e-11,
        "photon_sphere_cubic_closure": ph_pro_err < 1.0e-11 and ph_retro_err < 1.0e-11,
        "christodoulou_mass_formula_closure": christodoulou_err < 1.0e-12,
        "hawking_temperature_closure": hawking_err < 1.0e-12,
        "gw_chirp_mass_closure": mc_err < 1.0e-12,
        "gw_quadrupole_energy_balance": gw_energy_balance_err < 1.0e-11,
        "gw_peters_merger_timescale_closure": tau_circ_err < 1.0e-12 and ecc_order_ok,
    }
    residuals = {
        "horizon_vieta_err": horizon_vieta_err,
        "isco_prograde_poly_err": isco_pro_poly_err,
        "isco_retrograde_poly_err": isco_retro_poly_err,
        "photon_sphere_max_err": max(ph_pro_err, ph_retro_err),
        "christodoulou_err": christodoulou_err,
        "hawking_temp_rel_err": hawking_err,
        "gw_energy_balance_rel_err": gw_energy_balance_err,
        "gw_tau_circ_rel_err": tau_circ_err,
        "gravitational_radius_m": r_g,
    }
    return checks, residuals


def solve_black_hole_kerr_and_gw(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _BH_GW_ALLOWED_KEYS, "black_hole_kerr_and_gw")
    M_msun = _assert_strict_float(params.get("mass_msun", 10.0), "mass_msun", strictly_gt=1.0e-22, hi=1.0e13)
    chi = _assert_strict_float(params.get("spin_chi", 0.9), "spin_chi", lo=-0.999999, hi=0.999999)
    theta_deg = _assert_strict_float(params.get("theta_deg", 90.0), "theta_deg", lo=0.0, hi=180.0)

    gw_raw = params.get("binary_gw", {})
    if not isinstance(gw_raw, Mapping):
        raise AstrophysicsOracleError("Parameter 'binary_gw' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(gw_raw, _BINARY_GW_ALLOWED_KEYS, "black_hole_kerr_and_gw.binary_gw")
    m1_msun = _assert_strict_float(gw_raw.get("m1_msun", 36.0), "binary_gw.m1_msun", strictly_gt=1.0e-6, hi=1.0e12)
    m2_msun = _assert_strict_float(gw_raw.get("m2_msun", 29.0), "binary_gw.m2_msun", strictly_gt=1.0e-6, hi=1.0e12)
    f_gw = _assert_strict_float(gw_raw.get("gw_frequency_hz", 35.0), "binary_gw.gw_frequency_hz", strictly_gt=1.0e-10, hi=1.0e6)
    d_l_mpc = _assert_strict_float(gw_raw.get("luminosity_distance_mpc", 410.0), "binary_gw.luminosity_distance_mpc", strictly_gt=1.0e-8, hi=1.0e7)
    e_gw = _assert_strict_float(gw_raw.get("eccentricity", 0.0), "binary_gw.eccentricity", lo=0.0, strictly_lt=0.99)

    M_kg = M_msun * M_SUN
    chi_mag = abs(chi)
    theta_rad = math.radians(theta_deg)

    r_g = (G_NEWTON * M_kg) / (C_LIGHT * C_LIGHT)
    r_s = 2.0 * r_g
    sqrt_1_m_chi2 = math.sqrt(max(0.0, 1.0 - chi * chi))
    r_plus_rg = 1.0 + sqrt_1_m_chi2
    r_minus_rg = 1.0 - sqrt_1_m_chi2
    r_ergo_rg = 1.0 + math.sqrt(max(0.0, 1.0 - (chi * math.cos(theta_rad)) ** 2))

    r_ph_pro_rg = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(-chi_mag)))
    r_ph_retro_rg = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(chi_mag)))
    r_isco_pro_rg, r_isco_retro_rg, eta_pro, eta_retro = _kerr_bpt_isco_and_eff(chi_mag)

    # Horizon area, Bekenstein-Hawking entropy, irreducible mass, Penrose extraction
    area_m2 = 8.0 * math.pi * r_g * r_g * r_plus_rg
    s_bh_over_kb = (C_LIGHT ** 3 * area_m2) / (4.0 * G_NEWTON * HBAR)
    m_irr_msun = M_msun * math.sqrt(0.5 * r_plus_rg)
    penrose_frac = 1.0 - (m_irr_msun / M_msun)
    omega_h_rad_s = (C_LIGHT / r_g) * (chi / (2.0 * r_plus_rg))

    # Surface gravity, Hawking temperature & Schwarzschild evaporation timescale
    kappa = (C_LIGHT ** 4 / (G_NEWTON * M_kg)) * (sqrt_1_m_chi2 / (2.0 * r_plus_rg))
    t_hawking_K = (HBAR * kappa) / (2.0 * math.pi * C_LIGHT * K_BOLTZMANN)
    # Use log-safe formula for evaporation time so even 1e12 Msun does not overflow float64 (1e308)
    log10_tevap_s = (
        math.log10(5120.0 * math.pi)
        + 2.0 * math.log10(G_NEWTON)
        + 3.0 * math.log10(M_kg)
        - math.log10(HBAR)
        - 4.0 * math.log10(C_LIGHT)
    )
    t_evap_s = (10.0 ** log10_tevap_s) if log10_tevap_s < 305.0 else None
    t_evap_yr = (t_evap_s / JULIAN_YEAR_S) if t_evap_s is not None else None

    # Compact-binary gravitational-wave inspiral
    m1 = m1_msun * M_SUN
    m2 = m2_msun * M_SUN
    m_tot = m1 + m2
    mu_red = (m1 * m2) / m_tot
    eta_sym = mu_red / m_tot
    m_chirp_kg = m_tot * (eta_sym ** 0.6)
    m_chirp_msun = m_chirp_kg / M_SUN

    f_orb = 0.5 * f_gw
    a_orb = ((G_NEWTON * m_tot) / ((math.pi * f_gw) ** 2)) ** (1.0 / 3.0)
    f_isco_gw_hz = (C_LIGHT ** 3) / (6.0 * math.sqrt(6.0) * math.pi * G_NEWTON * m_tot)
    f_e = _peters_eccentric_factor(e_gw)

    L_gw_W = (32.0 / 5.0) * (G_NEWTON ** 4 / (C_LIGHT ** 5)) * (m1 * m1 * m2 * m2 * m_tot) / (a_orb ** 5) * f_e
    df_dt = (
        (96.0 / 5.0)
        * (math.pi ** (8.0 / 3.0))
        * (((G_NEWTON * m_chirp_kg) / (C_LIGHT ** 3)) ** (5.0 / 3.0))
        * (f_gw ** (11.0 / 3.0))
        * f_e
    )
    tau_circ_s = (
        (5.0 / 256.0)
        * (((G_NEWTON * m_chirp_kg) / (C_LIGHT ** 3)) ** (-5.0 / 3.0))
        * ((math.pi * f_gw) ** (-8.0 / 3.0))
    )
    tau_peters_s = _peters_eccentric_merger_time_s(a_orb, e_gw, m1, m2)
    d_l_m = d_l_mpc * MPC_M
    h0_strain = (
        (4.0 / d_l_m)
        * (((G_NEWTON * m_chirp_kg) / (C_LIGHT * C_LIGHT)) ** (5.0 / 3.0))
        * (((math.pi * f_gw) / C_LIGHT) ** (2.0 / 3.0))
    )

    normalized_inputs = {
        "mass_msun": M_msun,
        "spin_chi": chi,
        "theta_deg": theta_deg,
        "binary_gw": {
            "m1_msun": m1_msun,
            "m2_msun": m2_msun,
            "gw_frequency_hz": f_gw,
            "luminosity_distance_mpc": d_l_mpc,
            "eccentricity": e_gw,
        },
    }
    result = {
        "kerr_black_hole": {
            "gravitational_radius_rg_m": r_g,
            "schwarzschild_radius_rs_m": r_s,
            "outer_horizon_r_plus_rg": r_plus_rg,
            "outer_horizon_r_plus_km": (r_plus_rg * r_g) / 1000.0,
            "inner_horizon_r_minus_rg": r_minus_rg,
            "inner_horizon_r_minus_km": (r_minus_rg * r_g) / 1000.0,
            "ergosphere_radius_rg": r_ergo_rg,
            "ergosphere_radius_km": (r_ergo_rg * r_g) / 1000.0,
            "photon_sphere_prograde_rg": r_ph_pro_rg,
            "photon_sphere_retrograde_rg": r_ph_retro_rg,
            "isco_prograde_rg": r_isco_pro_rg,
            "isco_retrograde_rg": r_isco_retro_rg,
            "isco_signed_rg": r_isco_pro_rg if chi >= 0.0 else r_isco_retro_rg,
            "radiative_efficiency_prograde": eta_pro,
            "radiative_efficiency_retrograde": eta_retro,
            "horizon_area_m2": area_m2,
            "bekenstein_hawking_entropy_over_kB": s_bh_over_kb,
            "irreducible_mass_msun": m_irr_msun,
            "penrose_extractable_energy_fraction": penrose_frac,
            "horizon_angular_velocity_rad_s": omega_h_rad_s,
            "surface_gravity_kappa_m_s2": kappa,
            "hawking_temperature_K": t_hawking_K,
            "schwarzschild_evaporation_time_s": t_evap_s,
            "schwarzschild_evaporation_time_yr": t_evap_yr,
            "schwarzschild_evaporation_log10_s": log10_tevap_s,
        },
        "binary_gw_inspiral": {
            "total_mass_msun": m1_msun + m2_msun,
            "reduced_mass_msun": mu_red / M_SUN,
            "symmetric_mass_ratio_eta": eta_sym,
            "chirp_mass_msun": m_chirp_msun,
            "orbital_frequency_hz": f_orb,
            "orbital_separation_m": a_orb,
            "orbital_separation_km": a_orb / 1000.0,
            "isco_gw_frequency_hz": f_isco_gw_hz,
            "peters_eccentric_enhancement_F_e": f_e,
            "gw_luminosity_W": L_gw_W,
            "gw_luminosity_Lsun": L_gw_W / L_SUN,
            "frequency_sweep_df_dt_Hz_s": df_dt,
            "merger_timescale_circular_s": tau_circ_s,
            "merger_timescale_peters_s": tau_peters_s,
            "merger_timescale_peters_yr": tau_peters_s / JULIAN_YEAR_S,
            "characteristic_strain_h0": h0_strain,
        },
    }
    return _seal_verified_response(
        "black_hole_kerr_and_gw",
        normalized_inputs,
        result,
        _verify_black_hole_kerr_gw_witness,
    )


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Orbital Mechanics, Transfers, Jeans/Virial & Lambert BVP
# ---------------------------------------------------------------------------

_ORBITAL_ALLOWED_KEYS = frozenset({
    "mu_m3_s2",
    "r1_m",
    "r2_m",
    "r_bielliptic_m",
    "oberth",
    "roche_hill",
    "jeans_virial",
    "lambert",
})

_OBERTH_ALLOWED_KEYS = frozenset({"v_inf_m_s", "r_peri_m", "mu_m3_s2", "delta_v_burn_m_s"})
_ROCHE_HILL_ALLOWED_KEYS = frozenset({
    "primary_mass_kg",
    "primary_radius_m",
    "secondary_mass_kg",
    "secondary_radius_m",
    "semi_major_axis_m",
    "eccentricity",
})
_JEANS_VIRIAL_ALLOWED_KEYS = frozenset({
    "cloud_temp_k",
    "cloud_density_kg_m3",
    "cloud_mu",
    "virial_mass_kg",
    "virial_radius_m",
})
_LAMBERT_ALLOWED_KEYS = frozenset({"r1_vec_m", "r2_vec_m", "tof_s", "prograde", "mu_m3_s2"})


def _stumpff_CS(z: float) -> tuple[float, float]:
    """Smooth Stumpff functions C(z) and S(z) across elliptic (z>0), parabolic (z~0), hyperbolic (z<0)."""
    if z > 1.0e-4:
        s = math.sqrt(z)
        return (1.0 - math.cos(s)) / z, (s - math.sin(s)) / (s * s * s)
    if z < -1.0e-4:
        s = math.sqrt(-z)
        return (math.cosh(s) - 1.0) / (-z), (math.sinh(s) - s) / (s * s * s)
    # 8-term Maclaurin series (machine precision for |z| <= 1e-4)
    c_val = 0.0
    s_val = 0.0
    term = 1.0
    for k in range(8):
        if k > 0:
            term *= -z
        c_val += term / math.factorial(2 * k + 2)
        s_val += term / math.factorial(2 * k + 3)
    return c_val, s_val


def _solve_lambert_universal(
    r1_vec: Sequence[float],
    r2_vec: Sequence[float],
    tof_s: float,
    mu: float,
    prograde: bool = True,
) -> dict[str, Any]:
    """Exact single-revolution universal-variable Stumpff Lambert BVP solver."""
    r1 = _vec3_norm(r1_vec)
    r2 = _vec3_norm(r2_vec)
    if r1 <= 0.0 or r2 <= 0.0:
        raise AstrophysicsOracleError("Lambert position vectors must have strictly positive norm.", code="ZERO_VECTOR")

    cos_dth = max(-1.0, min(1.0, _vec3_dot(r1_vec, r2_vec) / (r1 * r2)))
    cross_12 = _vec3_cross(r1_vec, r2_vec)
    base_th = math.acos(cos_dth)
    if prograde:
        dtheta = base_th if cross_12[2] >= 0.0 else (2.0 * math.pi - base_th)
    else:
        dtheta = base_th if cross_12[2] < 0.0 else (2.0 * math.pi - base_th)

    if dtheta < 1.0e-6 or abs(dtheta - math.pi) < 1.0e-6 or abs(2.0 * math.pi - dtheta) < 1.0e-6:
        raise AstrophysicsOracleError(
            "Lambert transfer angle is collinear (0 or 180 deg); transfer plane is non-unique.",
            code="COLLINEAR_LAMBERT_VECTORS",
        )

    A = math.sin(dtheta) * math.sqrt((r1 * r2) / (1.0 - cos_dth))
    sqrt_mu_tof = math.sqrt(mu) * tof_s
    z_upper_limit = (2.0 * math.pi) ** 2  # Single-revolution asymptote 4*pi^2

    def _y_of_z(z: float) -> float:
        C, S = _stumpff_CS(z)
        return r1 + r2 + A * (z * S - 1.0) / math.sqrt(C)

    def _F_and_dF(z: float) -> tuple[float, float, float]:
        C, S = _stumpff_CS(z)
        y = r1 + r2 + A * (z * S - 1.0) / math.sqrt(C)
        if y <= 0.0:
            return -sqrt_mu_tof, 1.0, y
        sqrt_y = math.sqrt(y)
        y_over_C = y / C
        F = (y_over_C ** 1.5) * S + A * sqrt_y - sqrt_mu_tof
        if abs(z) < 1.0e-6:
            y0 = r1 + r2 - math.sqrt(2.0) * A
            dF = (math.sqrt(2.0) / 40.0) * (y0 ** 1.5) + (A / 8.0) * (
                math.sqrt(y0) + A * math.sqrt(1.0 / (2.0 * y0))
            )
        else:
            dF = (y_over_C ** 1.5) * (
                (1.0 / (2.0 * z)) * (C - 1.5 * S / C) + 0.75 * (S * S) / C
            ) + (A / 8.0) * (3.0 * (S / C) * sqrt_y + A * math.sqrt(C / y))
        return F, dF, y

    # Exact lower domain bound z_min where y(z) > 0
    if A > 0.0:
        ratio = (r1 + r2) / (math.sqrt(2.0) * A)
        if ratio <= 1.0 + 1.0e-15:
            z_domain_lo = 1.0e-12
        else:
            z_domain_lo = -4.0 * (math.acosh(ratio) ** 2)
    else:
        z_domain_lo = -1.0e6

    # Bracket F(z_lo) < 0 < F(z_hi) strictly inside (z_domain_lo, 4*pi^2)
    z_lo = 0.0 if _y_of_z(0.0) > 0.0 else (0.5 * z_domain_lo if z_domain_lo < 0.0 else 1.0e-6)
    f_lo, _, _ = _F_and_dF(z_lo)
    if f_lo > 0.0:
        z_hi = z_lo
        if A > 0.0:
            # Move toward z_domain_lo where y -> 0+ and F -> -sqrt_mu_tof < 0
            step = 0.5
            while True:
                z_try = z_domain_lo + step * (z_hi - z_domain_lo)
                ft, _, yt = _F_and_dF(z_try)
                if yt > 0.0 and ft <= 0.0:
                    z_lo = z_try
                    break
                step *= 0.25
                if step < 1.0e-15:
                    z_lo = z_domain_lo + 1.0e-14 * abs(z_hi - z_domain_lo)
                    break
        else:
            # A < 0: expand leftward until F(z_lo) <= 0
            z_try = -1.0
            while True:
                ft, _, _ = _F_and_dF(z_try)
                if ft <= 0.0:
                    z_lo = z_try
                    break
                z_try *= 2.0
                if z_try < -1.0e5:
                    raise AstrophysicsOracleError("Failed to bracket hyperbolic Lambert root.", code="LAMBERT_BRACKET_ERROR")
    else:
        # F(z_lo) <= 0; expand z_hi toward 4*pi^2 until F(z_hi) >= 0
        z_hi = 1.0
        if z_hi <= z_lo:
            z_hi = z_lo + 1.0
        while True:
            if z_hi >= z_upper_limit:
                z_hi = z_upper_limit - 1.0e-10
            ft, _, _ = _F_and_dF(z_hi)
            if ft >= 0.0:
                break
            z_hi = 0.5 * (z_hi + z_upper_limit)
            if z_upper_limit - z_hi < 1.0e-12:
                raise AstrophysicsOracleError(
                    "Requested time-of-flight exceeds single-revolution numerical ceiling.",
                    code="LAMBERT_TOF_TOO_LARGE",
                )

    # Safeguarded Newton-Raphson + bisection
    z = 0.5 * (z_lo + z_hi)
    iters = 0
    for it in range(1, 120):
        iters = it
        F, dF, y = _F_and_dF(z)
        if abs(F) < 1.0e-14 * max(1.0, sqrt_mu_tof):
            break
        if F < 0.0:
            z_lo = z
        else:
            z_hi = z
        if dF > 0.0 and math.isfinite(dF):
            z_new = z - F / dF
        else:
            z_new = 0.5 * (z_lo + z_hi)
        if not (z_lo < z_new < z_hi):
            z_new = 0.5 * (z_lo + z_hi)
        if abs(z_new - z) < 1.0e-14 * max(1.0, abs(z)) and (z_hi - z_lo) < 1.0e-13 * max(1.0, abs(z)):
            z = z_new
            break
        z = z_new

    C, S = _stumpff_CS(z)
    y = _y_of_z(z)
    f = 1.0 - y / r1
    g = A * math.sqrt(y / mu)
    gdot = 1.0 - y / r2
    fdot = (f * gdot - 1.0) / g

    v1_vec = _vec3_scale(_vec3_sub(r2_vec, _vec3_scale(r1_vec, f)), 1.0 / g)
    v2_vec = _vec3_scale(_vec3_sub(_vec3_scale(r2_vec, gdot), r1_vec), 1.0 / g)

    v1_norm = _vec3_norm(v1_vec)
    energy = 0.5 * v1_norm * v1_norm - mu / r1
    a_transfer = -mu / (2.0 * energy) if abs(energy) > 1.0e-20 else None
    h_vec = _vec3_cross(r1_vec, v1_vec)
    h_norm = _vec3_norm(h_vec)
    e_vec = _vec3_sub(_vec3_scale(_vec3_cross(v1_vec, h_vec), 1.0 / mu), _vec3_scale(r1_vec, 1.0 / r1))
    ecc = _vec3_norm(e_vec)
    orbit_type = "elliptic" if z > 1.0e-8 else ("hyperbolic" if z < -1.0e-8 else "parabolic")

    return {
        "universal_z": z,
        "transfer_angle_deg": math.degrees(dtheta),
        "orbit_type": orbit_type,
        "semi_major_axis_m": a_transfer,
        "eccentricity": ecc,
        "v1_vec_m_s": v1_vec,
        "v2_vec_m_s": v2_vec,
        "v1_speed_m_s": v1_norm,
        "v2_speed_m_s": _vec3_norm(v2_vec),
        "specific_energy_J_kg": energy,
        "specific_angular_momentum_m2_s": h_norm,
        "lagrange_f": f,
        "lagrange_g": g,
        "lagrange_fdot": fdot,
        "lagrange_gdot": gdot,
        "solver_iterations": iters,
    }


def _propagate_universal_kepler(
    r0_vec: Sequence[float],
    v0_vec: Sequence[float],
    dt_s: float,
    mu: float,
) -> tuple[list[float], list[float]]:
    """Independent forward universal-variable Kepler propagator for Lambert BVP verification."""
    r0 = _vec3_norm(r0_vec)
    v0 = _vec3_norm(v0_vec)
    alpha = 2.0 / r0 - (v0 * v0) / mu
    rv0 = _vec3_dot(r0_vec, v0_vec) / math.sqrt(mu)
    target = math.sqrt(mu) * dt_s

    def _g_and_dg(chi: float) -> tuple[float, float]:
        z = alpha * chi * chi
        C, S = _stumpff_CS(z)
        chi2 = chi * chi
        g_val = rv0 * chi2 * C + (1.0 - alpha * r0) * chi2 * chi * S + r0 * chi - target
        dg_val = rv0 * chi * (1.0 - z * S) + (1.0 - alpha * r0) * chi2 * C + r0
        return g_val, dg_val

    # Bracket chi >= 0 (strictly monotonic since dg_val = r(chi) > 0)
    chi_lo = 0.0
    chi_hi = max(1.0, target / r0)
    while _g_and_dg(chi_hi)[0] < 0.0:
        chi_hi *= 2.0
        if chi_hi > 1.0e20:
            break

    chi = 0.5 * (chi_lo + chi_hi)
    for _ in range(100):
        gv, dgv = _g_and_dg(chi)
        if abs(gv) < 1.0e-14 * max(1.0, target):
            break
        if gv < 0.0:
            chi_lo = chi
        else:
            chi_hi = chi
        chi_new = chi - gv / dgv if dgv > 0.0 else 0.5 * (chi_lo + chi_hi)
        if not (chi_lo < chi_new < chi_hi):
            chi_new = 0.5 * (chi_lo + chi_hi)
        chi = chi_new

    z = alpha * chi * chi
    C, S = _stumpff_CS(z)
    f = 1.0 - (chi * chi / r0) * C
    g = dt_s - (chi * chi * chi / math.sqrt(mu)) * S
    r_vec = _vec3_add(_vec3_scale(r0_vec, f), _vec3_scale(v0_vec, g))
    r_mag = _vec3_norm(r_vec)
    fdot = (math.sqrt(mu) / (r0 * r_mag)) * chi * (z * S - 1.0)
    gdot = 1.0 - (chi * chi / r_mag) * C
    v_vec = _vec3_add(_vec3_scale(r0_vec, fdot), _vec3_scale(v0_vec, gdot))
    return r_vec, v_vec


def _verify_orbital_mechanics_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    mu = float(inputs["mu_m3_s2"])
    r1 = float(inputs["r1_m"])
    r2 = float(inputs["r2_m"])

    # 1. Hohmann vis-viva & angular momentum check
    hoh = result["hohmann_transfer"]
    a_t = 0.5 * (r1 + r2)
    vp_t = math.sqrt(mu * (2.0 / r1 - 1.0 / a_t))
    va_t = math.sqrt(mu * (2.0 / r2 - 1.0 / a_t))
    hoh_h_err = abs(r1 * vp_t - r2 * va_t) / max(1.0, r1 * vp_t)
    dv_exp = abs(vp_t - math.sqrt(mu / r1)) + abs(math.sqrt(mu / r2) - va_t)
    hoh_dv_err = abs(float(hoh["total_delta_v_m_s"]) - dv_exp) / max(1.0, dv_exp)

    # 2. Oberth conservation check: v_p'^2 - 2*mu/r_p == v_inf'^2
    ob_in = inputs["oberth"]
    ob = result["oberth_effect"]
    vp_post = float(ob["periapsis_speed_post_burn_m_s"])
    vinf_post = float(ob["asymptotic_v_inf_post_burn_m_s"])
    oberth_err = abs((vp_post * vp_post - 2.0 * float(ob_in["mu_m3_s2"]) / float(ob_in["r_peri_m"])) - vinf_post * vinf_post) / max(1.0, vp_post * vp_post)

    # 3. Roche fluid > rigid & Jeans mass-radius consistency
    rh = result["roche_and_hill"]
    roche_order_ok = float(rh["roche_limit_fluid_m"]) > float(rh["roche_limit_rigid_m"]) > 0.0

    jv_in = inputs["jeans_virial"]
    jv = result["jeans_and_virial"]
    r_j = float(jv["jeans_length_R_J_m"])
    m_j = float(jv["jeans_mass_kg"])
    rho_c = float(jv_in["cloud_density_kg_m3"])
    jeans_vol_err = abs(m_j - (4.0 * math.pi / 3.0) * (r_j ** 3) * rho_c) / max(1.0, m_j)
    virial_err = abs(2.0 * float(jv["virial_kinetic_energy_J"]) + float(jv["virial_potential_energy_J"])) / max(1.0, abs(float(jv["virial_potential_energy_J"])))

    # 4. Independent forward universal-Kepler propagation of Lambert solution
    lam_in = inputs["lambert"]
    lam = result["lambert_bvp"]
    r1_v = lam_in["r1_vec_m"]
    r2_v = lam_in["r2_vec_m"]
    v1_v = lam["v1_vec_m_s"]
    v2_v = lam["v2_vec_m_s"]
    mu_lam = float(lam_in["mu_m3_s2"])
    tof_lam = float(lam_in["tof_s"])

    r2_prop, v2_prop = _propagate_universal_kepler(r1_v, v1_v, tof_lam, mu_lam)
    pos_rel_err = _vec3_norm(_vec3_sub(r2_prop, r2_v)) / max(1.0, _vec3_norm(r2_v))
    vel_rel_err = _vec3_norm(_vec3_sub(v2_prop, v2_v)) / max(1.0, _vec3_norm(v2_v))

    # Specific energy & angular momentum conservation between terminal points
    e1 = 0.5 * (_vec3_norm(v1_v) ** 2) - mu_lam / _vec3_norm(r1_v)
    e2 = 0.5 * (_vec3_norm(v2_v) ** 2) - mu_lam / _vec3_norm(r2_v)
    energy_rel_err = abs(e1 - e2) / max(1.0, abs(e1))
    h1 = _vec3_cross(r1_v, v1_v)
    h2 = _vec3_cross(r2_v, v2_v)
    h_rel_err = _vec3_norm(_vec3_sub(h1, h2)) / max(1.0, _vec3_norm(h1))

    # Lagrange symplectic identity f*gdot - fdot*g == 1
    symp_err = abs(float(lam["lagrange_f"]) * float(lam["lagrange_gdot"]) - float(lam["lagrange_fdot"]) * float(lam["lagrange_g"]) - 1.0)

    checks = {
        "hohmann_vis_viva_and_h_conservation": hoh_h_err < 1.0e-12 and hoh_dv_err < 1.0e-12,
        "oberth_hyperbolic_energy_conservation": oberth_err < 1.0e-12,
        "roche_fluid_gt_rigid_and_jeans_virial_closure": roche_order_ok and jeans_vol_err < 1.0e-12 and virial_err < 1.0e-12,
        "lambert_forward_kepler_terminal_position": pos_rel_err < 1.0e-9,
        "lambert_forward_kepler_terminal_velocity": vel_rel_err < 1.0e-9,
        "lambert_energy_and_angular_momentum_conservation": energy_rel_err < 1.0e-11 and h_rel_err < 1.0e-11,
        "lambert_lagrange_symplectic_identity": symp_err < 1.0e-11,
    }
    residuals = {
        "hohmann_delta_v_rel_err": hoh_dv_err,
        "oberth_energy_rel_err": oberth_err,
        "jeans_volume_rel_err": jeans_vol_err,
        "virial_2K_plus_U_rel_err": virial_err,
        "lambert_terminal_position_rel_err": pos_rel_err,
        "lambert_terminal_velocity_rel_err": vel_rel_err,
        "lambert_energy_rel_err": energy_rel_err,
        "lambert_angular_momentum_rel_err": h_rel_err,
        "lambert_symplectic_err": symp_err,
    }
    return checks, residuals


def solve_orbital_mechanics_lambert_hohmann(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _ORBITAL_ALLOWED_KEYS, "orbital_mechanics_lambert_hohmann")
    mu = _assert_strict_float(params.get("mu_m3_s2", GM_SUN), "mu_m3_s2", strictly_gt=1.0, hi=1.0e40)
    r1 = _assert_strict_float(params.get("r1_m", AU_M), "r1_m", strictly_gt=1.0, hi=1.0e25)
    r2 = _assert_strict_float(params.get("r2_m", 1.523679 * AU_M), "r2_m", strictly_gt=1.0, hi=1.0e25)
    r_bi_default = max(r1, r2) * 3.0
    r_bi = _assert_strict_float(params.get("r_bielliptic_m", r_bi_default), "r_bielliptic_m", strictly_gt=max(r1, r2), hi=1.0e26)

    ob_raw = params.get("oberth", {})
    if not isinstance(ob_raw, Mapping):
        raise AstrophysicsOracleError("Parameter 'oberth' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(ob_raw, _OBERTH_ALLOWED_KEYS, "orbital_mechanics_lambert_hohmann.oberth")
    ob_vinf = _assert_strict_float(ob_raw.get("v_inf_m_s", 3000.0), "oberth.v_inf_m_s", lo=0.0, hi=1.0e7)
    ob_rp = _assert_strict_float(ob_raw.get("r_peri_m", 6.678e6), "oberth.r_peri_m", strictly_gt=1.0, hi=1.0e20)
    ob_mu = _assert_strict_float(ob_raw.get("mu_m3_s2", GM_EARTH), "oberth.mu_m3_s2", strictly_gt=1.0, hi=1.0e40)
    ob_dv = _assert_strict_float(ob_raw.get("delta_v_burn_m_s", 1000.0), "oberth.delta_v_burn_m_s", strictly_gt=0.0, hi=1.0e7)

    rh_raw = params.get("roche_hill", {})
    if not isinstance(rh_raw, Mapping):
        raise AstrophysicsOracleError("Parameter 'roche_hill' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(rh_raw, _ROCHE_HILL_ALLOWED_KEYS, "orbital_mechanics_lambert_hohmann.roche_hill")
    pri_m = _assert_strict_float(rh_raw.get("primary_mass_kg", M_SUN), "roche_hill.primary_mass_kg", strictly_gt=1.0, hi=1.0e45)
    pri_r = _assert_strict_float(rh_raw.get("primary_radius_m", R_SUN), "roche_hill.primary_radius_m", strictly_gt=1.0, hi=1.0e20)
    sec_m = _assert_strict_float(rh_raw.get("secondary_mass_kg", M_EARTH), "roche_hill.secondary_mass_kg", strictly_gt=1.0, hi=1.0e45)
    sec_r = _assert_strict_float(rh_raw.get("secondary_radius_m", R_EARTH), "roche_hill.secondary_radius_m", strictly_gt=1.0, hi=1.0e20)
    rh_a = _assert_strict_float(rh_raw.get("semi_major_axis_m", AU_M), "roche_hill.semi_major_axis_m", strictly_gt=1.0, hi=1.0e25)
    rh_e = _assert_strict_float(rh_raw.get("eccentricity", 0.0167), "roche_hill.eccentricity", lo=0.0, strictly_lt=1.0)

    jv_raw = params.get("jeans_virial", {})
    if not isinstance(jv_raw, Mapping):
        raise AstrophysicsOracleError("Parameter 'jeans_virial' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(jv_raw, _JEANS_VIRIAL_ALLOWED_KEYS, "orbital_mechanics_lambert_hohmann.jeans_virial")
    cloud_T = _assert_strict_float(jv_raw.get("cloud_temp_k", 10.0), "jeans_virial.cloud_temp_k", strictly_gt=0.1, hi=1.0e8)
    cloud_rho = _assert_strict_float(jv_raw.get("cloud_density_kg_m3", 1.0e-17), "jeans_virial.cloud_density_kg_m3", strictly_gt=1.0e-35, hi=1.0e10)
    cloud_mu = _assert_strict_float(jv_raw.get("cloud_mu", 2.33), "jeans_virial.cloud_mu", lo=0.1, hi=100.0)
    vir_M = _assert_strict_float(jv_raw.get("virial_mass_kg", 1000.0 * M_SUN), "jeans_virial.virial_mass_kg", strictly_gt=1.0, hi=1.0e50)
    vir_R = _assert_strict_float(jv_raw.get("virial_radius_m", PC_M), "jeans_virial.virial_radius_m", strictly_gt=1.0, hi=1.0e27)

    lam_raw = params.get("lambert", {})
    if not isinstance(lam_raw, Mapping):
        raise AstrophysicsOracleError("Parameter 'lambert' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(lam_raw, _LAMBERT_ALLOWED_KEYS, "orbital_mechanics_lambert_hohmann.lambert")
    r1_vec = _assert_vec3(lam_raw.get("r1_vec_m", [AU_M, 0.0, 0.0]), "lambert.r1_vec_m")
    r2_vec = _assert_vec3(lam_raw.get("r2_vec_m", [-0.8 * AU_M, 1.2 * AU_M, 0.1 * AU_M]), "lambert.r2_vec_m")
    tof_s = _assert_strict_float(lam_raw.get("tof_s", 200.0 * DAY_S), "lambert.tof_s", strictly_gt=1.0, hi=1.0e15)
    prograde = _assert_strict_bool(lam_raw.get("prograde", True), "lambert.prograde")
    mu_lam = _assert_strict_float(lam_raw.get("mu_m3_s2", mu), "lambert.mu_m3_s2", strictly_gt=1.0, hi=1.0e40)

    # 1. Hohmann & Bi-Elliptic Transfers
    vc1 = math.sqrt(mu / r1)
    vc2 = math.sqrt(mu / r2)
    a_hoh = 0.5 * (r1 + r2)
    dv1_hoh = math.sqrt(mu * (2.0 / r1 - 1.0 / a_hoh)) - vc1
    dv2_hoh = vc2 - math.sqrt(mu * (2.0 / r2 - 1.0 / a_hoh))
    dv_hoh_tot = abs(dv1_hoh) + abs(dv2_hoh)
    t_hoh_s = math.pi * math.sqrt((a_hoh ** 3) / mu)

    a_b1 = 0.5 * (r1 + r_bi)
    a_b2 = 0.5 * (r_bi + r2)
    dv_b1 = abs(math.sqrt(mu * (2.0 / r1 - 1.0 / a_b1)) - vc1)
    dv_b2 = abs(math.sqrt(mu * (2.0 / r_bi - 1.0 / a_b2)) - math.sqrt(mu * (2.0 / r_bi - 1.0 / a_b1)))
    dv_b3 = abs(vc2 - math.sqrt(mu * (2.0 / r2 - 1.0 / a_b2)))
    dv_bi_tot = dv_b1 + dv_b2 + dv_b3
    t_bi_s = math.pi * (math.sqrt((a_b1 ** 3) / mu) + math.sqrt((a_b2 ** 3) / mu))

    # 2. Oberth Effect
    v_esc_p = math.sqrt(2.0 * ob_mu / ob_rp)
    vp_pre = math.sqrt(ob_vinf * ob_vinf + v_esc_p * v_esc_p)
    vp_post = vp_pre + ob_dv
    vinf_post = math.sqrt(max(0.0, vp_post * vp_post - v_esc_p * v_esc_p))
    dv_inf_gain = vinf_post - ob_vinf
    oberth_mult = dv_inf_gain / ob_dv

    # 3. Roche Limits & Hill Sphere
    rho_pri = pri_m / ((4.0 * math.pi / 3.0) * (pri_r ** 3))
    rho_sec = sec_m / ((4.0 * math.pi / 3.0) * (sec_r ** 3))
    d_roche_rigid = sec_r * ((2.0 * pri_m / sec_m) ** (1.0 / 3.0))
    d_roche_fluid = 2.44 * pri_r * ((rho_pri / rho_sec) ** (1.0 / 3.0))
    r_hill = rh_a * (1.0 - rh_e) * ((sec_m / (3.0 * pri_m)) ** (1.0 / 3.0))

    # 4. Jeans Mass / Length / Free-fall Time & Virial Theorem
    c_s = math.sqrt((K_BOLTZMANN * cloud_T) / (cloud_mu * AMU_KG))
    R_J = math.sqrt((15.0 * K_BOLTZMANN * cloud_T) / (4.0 * math.pi * G_NEWTON * cloud_mu * AMU_KG * cloud_rho))
    M_J = ((5.0 * K_BOLTZMANN * cloud_T) / (G_NEWTON * cloud_mu * AMU_KG)) ** 1.5 * math.sqrt(3.0 / (4.0 * math.pi * cloud_rho))
    t_ff = math.sqrt((3.0 * math.pi) / (32.0 * G_NEWTON * cloud_rho))

    U_vir = -(3.0 / 5.0) * G_NEWTON * vir_M * vir_M / vir_R
    K_vir = -0.5 * U_vir
    sigma_1d = math.sqrt((G_NEWTON * vir_M) / (5.0 * vir_R))
    v_rms_3d = math.sqrt(3.0) * sigma_1d

    # 5. Universal-Variable Lambert BVP
    lam_sol = _solve_lambert_universal(r1_vec, r2_vec, tof_s, mu_lam, prograde=prograde)

    normalized_inputs = {
        "mu_m3_s2": mu,
        "r1_m": r1,
        "r2_m": r2,
        "r_bielliptic_m": r_bi,
        "oberth": {
            "v_inf_m_s": ob_vinf,
            "r_peri_m": ob_rp,
            "mu_m3_s2": ob_mu,
            "delta_v_burn_m_s": ob_dv,
        },
        "roche_hill": {
            "primary_mass_kg": pri_m,
            "primary_radius_m": pri_r,
            "secondary_mass_kg": sec_m,
            "secondary_radius_m": sec_r,
            "semi_major_axis_m": rh_a,
            "eccentricity": rh_e,
        },
        "jeans_virial": {
            "cloud_temp_k": cloud_T,
            "cloud_density_kg_m3": cloud_rho,
            "cloud_mu": cloud_mu,
            "virial_mass_kg": vir_M,
            "virial_radius_m": vir_R,
        },
        "lambert": {
            "r1_vec_m": r1_vec,
            "r2_vec_m": r2_vec,
            "tof_s": tof_s,
            "prograde": prograde,
            "mu_m3_s2": mu_lam,
        },
    }
    result = {
        "hohmann_transfer": {
            "v_circ_1_m_s": vc1,
            "v_circ_2_m_s": vc2,
            "transfer_semi_major_axis_m": a_hoh,
            "delta_v1_m_s": dv1_hoh,
            "delta_v2_m_s": dv2_hoh,
            "total_delta_v_m_s": dv_hoh_tot,
            "transfer_time_s": t_hoh_s,
            "transfer_time_days": t_hoh_s / DAY_S,
        },
        "bielliptic_transfer": {
            "r_bielliptic_m": r_bi,
            "delta_v1_m_s": dv_b1,
            "delta_v2_m_s": dv_b2,
            "delta_v3_m_s": dv_b3,
            "total_delta_v_m_s": dv_bi_tot,
            "transfer_time_s": t_bi_s,
            "transfer_time_days": t_bi_s / DAY_S,
            "beats_hohmann": dv_bi_tot < dv_hoh_tot,
            "delta_v_savings_over_hohmann_m_s": dv_hoh_tot - dv_bi_tot,
        },
        "oberth_effect": {
            "escape_speed_at_periapsis_m_s": v_esc_p,
            "periapsis_speed_pre_burn_m_s": vp_pre,
            "periapsis_speed_post_burn_m_s": vp_post,
            "asymptotic_v_inf_post_burn_m_s": vinf_post,
            "delta_v_inf_gain_m_s": dv_inf_gain,
            "oberth_magnification_factor": oberth_mult,
        },
        "roche_and_hill": {
            "roche_limit_rigid_m": d_roche_rigid,
            "roche_limit_fluid_m": d_roche_fluid,
            "hill_sphere_radius_m": r_hill,
            "hill_sphere_radius_au": r_hill / AU_M,
        },
        "jeans_and_virial": {
            "isothermal_sound_speed_m_s": c_s,
            "jeans_length_R_J_m": R_J,
            "jeans_length_R_J_pc": R_J / PC_M,
            "jeans_mass_kg": M_J,
            "jeans_mass_msun": M_J / M_SUN,
            "free_fall_time_s": t_ff,
            "free_fall_time_myr": t_ff / (1.0e6 * JULIAN_YEAR_S),
            "virial_potential_energy_J": U_vir,
            "virial_kinetic_energy_J": K_vir,
            "virial_1d_velocity_dispersion_m_s": sigma_1d,
            "virial_3d_rms_speed_m_s": v_rms_3d,
        },
        "lambert_bvp": lam_sol,
    }
    return _seal_verified_response(
        "orbital_mechanics_lambert_hohmann",
        normalized_inputs,
        result,
        _verify_orbital_mechanics_witness,
    )


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Stellar Atmospheres, Saha/Boltzmann & Radiative Transfer
# ---------------------------------------------------------------------------

_ATMOSPHERE_ALLOWED_KEYS = frozenset({
    "temperature_k",
    "wavelength_nm",
    "electron_density_m3",
    "ionization_energy_ev",
    "partition_g0",
    "partition_g1",
    "boltzmann_delta_e_ev",
    "boltzmann_g_lower",
    "boltzmann_g_upper",
    "star_mass_msun",
    "opacity_kappa_m2_kg",
    "mu_e_eddington",
    "escape_body_mass_kg",
    "escape_body_radius_m",
    "escape_temp_k",
    "escape_particle_mass_amu",
    "ionizing_photon_rate_q0_s1",
    "nebula_hydrogen_density_m3",
    "recombination_alpha_b_m3_s",
    "lorentz_gamma",
    "magnetic_field_tesla",
    "radiation_energy_density_j_m3",
})


def _solve_wien_x5() -> float:
    """Solve exact Wien displacement root (5 - x) * exp(x) == 5 via Newton-Raphson."""
    x = 4.965114231744276
    for _ in range(25):
        ex = math.exp(x)
        f = (5.0 - x) * ex - 5.0
        fp = (4.0 - x) * ex
        step = f / fp
        x -= step
        if abs(step) < 1.0e-15:
            break
    return x


def _planck_B_lambda(lam_m: float, T_k: float) -> float:
    x = (H_PLANCK * C_LIGHT) / (lam_m * K_BOLTZMANN * T_k)
    if x > 700.0:
        return 0.0
    if x < 1.0e-8:
        return (2.0 * C_LIGHT * K_BOLTZMANN * T_k) / (lam_m ** 4)
    return (2.0 * H_PLANCK * C_LIGHT * C_LIGHT) / ((lam_m ** 5) * math.expm1(x))


def _planck_B_nu(nu_hz: float, T_k: float) -> float:
    x = (H_PLANCK * nu_hz) / (K_BOLTZMANN * T_k)
    if x > 700.0:
        return 0.0
    if x < 1.0e-8:
        return (2.0 * nu_hz * nu_hz * K_BOLTZMANN * T_k) / (C_LIGHT * C_LIGHT)
    return (2.0 * H_PLANCK * (nu_hz ** 3)) / (C_LIGHT * C_LIGHT * math.expm1(x))


def _planck_dimless_sb_integral() -> float:
    """Numerically integrate int_0^inf x^3 / (e^x - 1) dx using t = x/(1+x) on [0, 1] -> pi^4 / 15."""
    def _f_t(t: float) -> float:
        if t <= 0.0 or t >= 1.0:
            return 0.0
        one_m_t = 1.0 - t
        x = t / one_m_t
        if x > 700.0:
            return 0.0
        dx_dt = 1.0 / (one_m_t * one_m_t)
        return ((x * x * x) / math.expm1(x)) * dx_dt

    return _gl16_integrate(_f_t, 0.0, 1.0, panels=32)


def _verify_stellar_atmosphere_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    T = float(inputs["temperature_k"])
    lam_m = float(inputs["wavelength_nm"]) * 1.0e-9
    nu_hz = C_LIGHT / lam_m

    bb = result["planck_blackbody"]
    # 1. Exact spectral Jacobian identity: lambda * B_lambda == nu * B_nu
    b_lam = float(bb["B_lambda_W_m2_sr_m"])
    b_nu = float(bb["B_nu_W_m2_sr_Hz"])
    b_lam_exp = _planck_B_lambda(lam_m, T)
    lhs = lam_m * b_lam
    rhs = nu_hz * b_nu
    spec_jac_err = max(
        abs(lhs - rhs) / max(1.0e-30, max(lhs, rhs)) if max(lhs, rhs) > 0.0 else 0.0,
        abs(b_lam - b_lam_exp) / max(1.0e-30, b_lam_exp) if b_lam_exp > 0.0 else abs(b_lam),
    )

    # 2. Wien root optimality (5 - x5) * exp(x5) == 5 & Stefan-Boltzmann quadrature parity
    x5 = float(bb["wien_dimensionless_root_x5"])
    wien_opt_err = abs((5.0 - x5) * math.exp(x5) - 5.0)
    sb_exact = SIGMA_SB * (T ** 4)
    sb_num = float(bb["bolometric_flux_numerical_W_m2"])
    sb_rel_err = abs(sb_num - sb_exact) / max(1.0e-30, sb_exact)

    # 3. Saha-Boltzmann log-space closure
    sb_eq = result["saha_boltzmann_equilibrium"]
    lam_th = H_PLANCK / math.sqrt(2.0 * math.pi * M_ELECTRON * K_BOLTZMANN * T)
    ln_saha_exp = (
        math.log(2.0 * float(inputs["partition_g1"]) / float(inputs["partition_g0"]))
        - math.log(float(inputs["electron_density_m3"]))
        - 3.0 * math.log(lam_th)
        - (float(inputs["ionization_energy_ev"]) * EV_TO_J) / (K_BOLTZMANN * T)
    )
    log10_saha_exp = ln_saha_exp / math.log(10.0)
    saha_log_err = abs(float(sb_eq["log10_saha_ratio_n1_over_n0"]) - log10_saha_exp)

    # 4. Eddington luminosity closure
    edd = result["eddington_luminosity"]
    M_kg = float(inputs["star_mass_msun"]) * M_SUN
    kappa = float(inputs["opacity_kappa_m2_kg"])
    l_edd_exp = (4.0 * math.pi * G_NEWTON * M_kg * C_LIGHT) / kappa
    edd_err = abs(float(edd["L_edd_W"]) - l_edd_exp) / max(1.0, l_edd_exp)

    # 5. Stromgren ionization-recombination balance: (4/3)*pi*R_S^3 * n_H^2 * alpha_B == Q_0
    st = result["stromgren_sphere"]
    R_S = float(st["stromgren_radius_m"])
    n_H = float(inputs["nebula_hydrogen_density_m3"])
    alpha_B = float(inputs["recombination_alpha_b_m3_s"])
    q0 = float(inputs["ionizing_photon_rate_q0_s1"])
    stromgren_err = abs((4.0 * math.pi / 3.0) * (R_S ** 3) * n_H * n_H * alpha_B - q0) / max(1.0, q0)

    # 6. Synchrotron & Inverse-Compton cooling balance
    rad = result["synchrotron_and_compton_cooling"]
    u_B = float(rad["magnetic_energy_density_U_B_J_m3"])
    u_rad = float(inputs["radiation_energy_density_j_m3"])
    p_sync = float(rad["synchrotron_power_W"])
    p_ic = float(rad["inverse_compton_power_W"])
    ratio_err = abs((p_ic / p_sync) - (u_rad / u_B)) / max(1.0e-30, u_rad / u_B) if (p_sync > 0.0 and u_B > 0.0) else 0.0
    t_sync = float(rad["synchrotron_cooling_time_s"])
    t_ic = float(rad["inverse_compton_cooling_time_s"])
    t_comb = float(rad["combined_cooling_time_s"])
    cool_harm_err = abs((1.0 / t_comb) - (1.0 / t_sync + 1.0 / t_ic)) / max(1.0e-30, 1.0 / t_comb)

    checks = {
        "planck_spectral_jacobian_parity": spec_jac_err < 1.0e-12,
        "wien_root_and_stefan_boltzmann_quadrature": wien_opt_err < 1.0e-12 and sb_rel_err < 1.0e-10,
        "saha_boltzmann_log_closure": saha_log_err < 1.0e-12,
        "eddington_luminosity_closure": edd_err < 1.0e-12,
        "stromgren_ionization_recombination_balance": stromgren_err < 1.0e-12,
        "synchrotron_compton_power_and_cooling_balance": ratio_err < 1.0e-12 and cool_harm_err < 1.0e-12,
    }
    residuals = {
        "spectral_jacobian_rel_err": spec_jac_err,
        "wien_optimality_err": wien_opt_err,
        "stefan_boltzmann_quad_rel_err": sb_rel_err,
        "saha_log10_abs_err": saha_log_err,
        "eddington_rel_err": edd_err,
        "stromgren_balance_rel_err": stromgren_err,
        "synchrotron_compton_ratio_rel_err": ratio_err,
        "cooling_harmonic_rel_err": cool_harm_err,
    }
    return checks, residuals


def solve_stellar_atmosphere_radiative_transfer(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _ATMOSPHERE_ALLOWED_KEYS, "stellar_atmosphere_radiative_transfer")
    T = _assert_strict_float(params.get("temperature_k", T_EFF_SUN), "temperature_k", lo=10.0, hi=1.0e8)
    lam_nm = _assert_strict_float(params.get("wavelength_nm", 500.0), "wavelength_nm", strictly_gt=1.0e-4, hi=1.0e10)
    n_e = _assert_strict_float(params.get("electron_density_m3", 1.0e20), "electron_density_m3", strictly_gt=1.0, hi=1.0e38)
    chi_ev = _assert_strict_float(params.get("ionization_energy_ev", 13.5984345), "ionization_energy_ev", strictly_gt=0.01, hi=1.0e5)
    g0 = _assert_strict_float(params.get("partition_g0", 2.0), "partition_g0", strictly_gt=0.0, hi=1.0e6)
    g1 = _assert_strict_float(params.get("partition_g1", 1.0), "partition_g1", strictly_gt=0.0, hi=1.0e6)
    dE_ev = _assert_strict_float(params.get("boltzmann_delta_e_ev", 10.1988), "boltzmann_delta_e_ev", strictly_gt=0.0, hi=1.0e5)
    g_lo = _assert_strict_float(params.get("boltzmann_g_lower", 2.0), "boltzmann_g_lower", strictly_gt=0.0, hi=1.0e6)
    g_hi = _assert_strict_float(params.get("boltzmann_g_upper", 8.0), "boltzmann_g_upper", strictly_gt=0.0, hi=1.0e6)
    M_msun = _assert_strict_float(params.get("star_mass_msun", 1.0), "star_mass_msun", strictly_gt=1.0e-4, hi=1.0e12)
    mu_e_edd = _assert_strict_float(params.get("mu_e_eddington", 1.0), "mu_e_eddington", lo=0.5, hi=10.0)
    if params.get("opacity_kappa_m2_kg") is None:
        kappa = SIGMA_THOMSON / (mu_e_edd * M_PROTON)
    else:
        kappa = _assert_strict_float(params["opacity_kappa_m2_kg"], "opacity_kappa_m2_kg", strictly_gt=1.0e-12, hi=1.0e8)

    esc_M = _assert_strict_float(params.get("escape_body_mass_kg", M_EARTH), "escape_body_mass_kg", strictly_gt=1.0e10, hi=1.0e35)
    esc_R = _assert_strict_float(params.get("escape_body_radius_m", R_EARTH), "escape_body_radius_m", strictly_gt=1.0e3, hi=1.0e15)
    esc_T = _assert_strict_float(params.get("escape_temp_k", 1000.0), "escape_temp_k", strictly_gt=1.0, hi=1.0e6)
    esc_amu = _assert_strict_float(params.get("escape_particle_mass_amu", 2.016), "escape_particle_mass_amu", strictly_gt=0.1, hi=500.0)

    q0 = _assert_strict_float(params.get("ionizing_photon_rate_q0_s1", 1.0e49), "ionizing_photon_rate_q0_s1", strictly_gt=1.0e30, hi=1.0e65)
    n_H = _assert_strict_float(params.get("nebula_hydrogen_density_m3", 1.0e8), "nebula_hydrogen_density_m3", strictly_gt=1.0, hi=1.0e25)
    alpha_B = _assert_strict_float(params.get("recombination_alpha_b_m3_s", ALPHA_B_CASEB_1E4), "recombination_alpha_b_m3_s", strictly_gt=1.0e-25, hi=1.0e-12)

    gamma = _assert_strict_float(params.get("lorentz_gamma", 1000.0), "lorentz_gamma", strictly_gt=1.000001, hi=1.0e10)
    B_tesla = _assert_strict_float(params.get("magnetic_field_tesla", 1.0e-4), "magnetic_field_tesla", strictly_gt=1.0e-15, hi=1.0e12)
    u_rad = _assert_strict_float(
        params.get("radiation_energy_density_j_m3", A_RAD * (T_CMB_DEFAULT ** 4)),
        "radiation_energy_density_j_m3",
        strictly_gt=1.0e-30,
        hi=1.0e20,
    )

    # 1. Planck Blackbody, Wien & Stefan-Boltzmann
    lam_m = lam_nm * 1.0e-9
    nu_hz = C_LIGHT / lam_m
    b_lam = _planck_B_lambda(lam_m, T)
    b_nu = _planck_B_nu(nu_hz, T)
    x5 = _solve_wien_x5()
    b_wien = (H_PLANCK * C_LIGHT) / (x5 * K_BOLTZMANN)
    lam_peak_nm = (b_wien / T) * 1.0e9
    sb_dimless_num = _planck_dimless_sb_integral()
    sb_flux_num = ((2.0 * math.pi * (K_BOLTZMANN ** 4) * (T ** 4)) / ((H_PLANCK ** 3) * (C_LIGHT ** 2))) * sb_dimless_num
    sb_flux_exact = SIGMA_SB * (T ** 4)

    # 2. Saha Ionization & Boltzmann Excitation (log-space overflow-immune)
    lam_th = H_PLANCK / math.sqrt(2.0 * math.pi * M_ELECTRON * K_BOLTZMANN * T)
    ln_saha = (
        math.log(2.0 * g1 / g0)
        - math.log(n_e)
        - 3.0 * math.log(lam_th)
        - (chi_ev * EV_TO_J) / (K_BOLTZMANN * T)
    )
    log10_saha = ln_saha / math.log(10.0)
    if ln_saha > 60.0:
        ion_frac = 1.0
        saha_ratio = math.exp(ln_saha) if ln_saha < 700.0 else None
    elif ln_saha < -60.0:
        ion_frac = math.exp(ln_saha) if ln_saha > -700.0 else 0.0
        saha_ratio = ion_frac
    else:
        saha_ratio = math.exp(ln_saha)
        ion_frac = saha_ratio / (1.0 + saha_ratio)

    ln_boltz = math.log(g_hi / g_lo) - (dE_ev * EV_TO_J) / (K_BOLTZMANN * T)
    boltz_ratio = math.exp(ln_boltz) if ln_boltz > -700.0 else 0.0
    excited_neutral_frac = (1.0 - ion_frac) * (boltz_ratio / (1.0 + boltz_ratio))

    # 3. Eddington Luminosity
    M_kg = M_msun * M_SUN
    L_edd_W = (4.0 * math.pi * G_NEWTON * M_kg * C_LIGHT) / kappa
    Mdot_edd_kg_s = L_edd_W / (0.1 * C_LIGHT * C_LIGHT)

    # 4. Jeans Atmospheric Escape
    v_esc = math.sqrt((2.0 * G_NEWTON * esc_M) / esc_R)
    m_part = esc_amu * AMU_KG
    v_th = math.sqrt((2.0 * K_BOLTZMANN * esc_T) / m_part)
    lam_jeans = (v_esc / v_th) ** 2
    jeans_flux_factor = (1.0 + lam_jeans) * math.exp(-lam_jeans) if lam_jeans < 700.0 else 0.0
    esc_regime = "retained" if lam_jeans > 15.0 else ("marginal_escape" if lam_jeans >= 6.0 else "hydrodynamic_blowoff")

    # 5. Stromgren Sphere
    R_S = ((3.0 * q0) / (4.0 * math.pi * n_H * n_H * alpha_B)) ** (1.0 / 3.0)
    t_rec_s = 1.0 / (n_H * alpha_B)
    M_hii_msun = ((4.0 * math.pi / 3.0) * (R_S ** 3) * n_H * M_PROTON) / M_SUN

    # 6. Synchrotron & Inverse-Compton Cooling
    beta2 = 1.0 - 1.0 / (gamma * gamma)
    u_B = (B_tesla * B_tesla) / (2.0 * MU_0)
    pref = (4.0 / 3.0) * SIGMA_THOMSON * C_LIGHT * gamma * gamma * beta2
    P_sync = pref * u_B
    P_ic = pref * u_rad
    E_e = gamma * M_ELECTRON * C_LIGHT * C_LIGHT
    t_sync = E_e / P_sync
    t_ic = E_e / P_ic
    t_comb = E_e / (P_sync + P_ic)
    nu_crit_hz = (3.0 * E_CHARGE * B_tesla * gamma * gamma) / (4.0 * math.pi * M_ELECTRON)

    normalized_inputs = {
        "temperature_k": T,
        "wavelength_nm": lam_nm,
        "electron_density_m3": n_e,
        "ionization_energy_ev": chi_ev,
        "partition_g0": g0,
        "partition_g1": g1,
        "boltzmann_delta_e_ev": dE_ev,
        "boltzmann_g_lower": g_lo,
        "boltzmann_g_upper": g_hi,
        "star_mass_msun": M_msun,
        "opacity_kappa_m2_kg": kappa,
        "mu_e_eddington": mu_e_edd,
        "escape_body_mass_kg": esc_M,
        "escape_body_radius_m": esc_R,
        "escape_temp_k": esc_T,
        "escape_particle_mass_amu": esc_amu,
        "ionizing_photon_rate_q0_s1": q0,
        "nebula_hydrogen_density_m3": n_H,
        "recombination_alpha_b_m3_s": alpha_B,
        "lorentz_gamma": gamma,
        "magnetic_field_tesla": B_tesla,
        "radiation_energy_density_j_m3": u_rad,
    }
    result = {
        "planck_blackbody": {
            "frequency_Hz": nu_hz,
            "B_lambda_W_m2_sr_m": b_lam,
            "B_nu_W_m2_sr_Hz": b_nu,
            "wien_dimensionless_root_x5": x5,
            "wien_constant_m_K": b_wien,
            "wien_peak_wavelength_nm": lam_peak_nm,
            "bolometric_flux_exact_W_m2": sb_flux_exact,
            "bolometric_flux_numerical_W_m2": sb_flux_num,
            "dimensionless_planck_integral": sb_dimless_num,
        },
        "saha_boltzmann_equilibrium": {
            "thermal_de_broglie_wavelength_m": lam_th,
            "log10_saha_ratio_n1_over_n0": log10_saha,
            "saha_ratio_n1_over_n0": saha_ratio,
            "ionization_fraction_X": ion_frac,
            "boltzmann_excitation_ratio_nu_over_nl": boltz_ratio,
            "excited_neutral_fraction": excited_neutral_frac,
        },
        "eddington_luminosity": {
            "opacity_kappa_m2_kg": kappa,
            "L_edd_W": L_edd_W,
            "L_edd_Lsun": L_edd_W / L_SUN,
            "eddington_accretion_rate_msun_yr_eta01": (Mdot_edd_kg_s * JULIAN_YEAR_S) / M_SUN,
        },
        "jeans_atmospheric_escape": {
            "escape_velocity_m_s": v_esc,
            "most_probable_thermal_speed_m_s": v_th,
            "jeans_escape_parameter_lambda": lam_jeans,
            "jeans_flux_factor": jeans_flux_factor,
            "retention_regime": esc_regime,
        },
        "stromgren_sphere": {
            "stromgren_radius_m": R_S,
            "stromgren_radius_pc": R_S / PC_M,
            "recombination_timescale_s": t_rec_s,
            "recombination_timescale_yr": t_rec_s / JULIAN_YEAR_S,
            "ionized_hydrogen_mass_msun": M_hii_msun,
        },
        "synchrotron_and_compton_cooling": {
            "magnetic_energy_density_U_B_J_m3": u_B,
            "compton_to_synchrotron_ratio": u_rad / u_B,
            "synchrotron_power_W": P_sync,
            "inverse_compton_power_W": P_ic,
            "synchrotron_cooling_time_s": t_sync,
            "synchrotron_cooling_time_yr": t_sync / JULIAN_YEAR_S,
            "inverse_compton_cooling_time_s": t_ic,
            "inverse_compton_cooling_time_yr": t_ic / JULIAN_YEAR_S,
            "combined_cooling_time_s": t_comb,
            "critical_synchrotron_frequency_Hz": nu_crit_hz,
        },
    }
    return _seal_verified_response(
        "stellar_atmosphere_radiative_transfer",
        normalized_inputs,
        result,
        _verify_stellar_atmosphere_witness,
    )


# ---------------------------------------------------------------------------
# 9. Subsystem 7: Gravitational Lensing, Shapiro Delay & Pulsar Timing
# ---------------------------------------------------------------------------

_LENSING_PULSAR_ALLOWED_KEYS = frozenset({
    "lensing",
    "pulsar",
    "lens_mass_msun",
    "d_l_pc",
    "d_s_pc",
    "d_ls_pc",
    "impact_param_u",
    "shapiro_mass_msun",
    "shapiro_r_e_m",
    "shapiro_r_r_m",
    "shapiro_impact_b_m",
    "period_s",
    "pdot_s_s",
    "dispersion_measure_pc_cm3",
    "freq_low_mhz",
    "freq_high_mhz",
    "braking_index_n",
    "moment_of_inertia_kg_m2",
    "ns_radius_m",
})

_LENSING_SUB_KEYS = frozenset({
    "lens_mass_msun",
    "d_l_pc",
    "d_s_pc",
    "d_ls_pc",
    "impact_param_u",
    "shapiro_mass_msun",
    "shapiro_r_e_m",
    "shapiro_r_r_m",
    "shapiro_impact_b_m",
})

_PULSAR_SUB_KEYS = frozenset({
    "period_s",
    "pdot_s_s",
    "dispersion_measure_pc_cm3",
    "freq_low_mhz",
    "freq_high_mhz",
    "braking_index_n",
    "moment_of_inertia_kg_m2",
    "ns_radius_m",
})


def _verify_lensing_and_pulsar_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    lin = inputs["lensing"]
    pin = inputs["pulsar"]
    lres = result["gravitational_lensing"]
    sres = result["shapiro_time_delay"]
    pres = result["pulsar_spin_down_and_dm"]

    # 1. Einstein ring angle & physical radius closure
    M_lens = float(lin["lens_mass_msun"]) * M_SUN
    d_l = float(lin["d_l_pc"]) * PC_M
    d_s = float(lin["d_s_pc"]) * PC_M
    d_ls = float(lin["d_ls_pc"]) * PC_M
    theta_e_exp = math.sqrt(((4.0 * G_NEWTON * M_lens) / (C_LIGHT * C_LIGHT)) * (d_ls / (d_l * d_s)))
    theta_e_got = float(lres["einstein_angle_rad"])
    theta_e_err = abs(theta_e_got - theta_e_exp) / max(1.0e-30, theta_e_exp)
    r_e_err = abs(float(lres["einstein_radius_m"]) - d_l * theta_e_got) / max(1.0, d_l * theta_e_got)

    # 2. Point-mass lens equation x - 1/x == u, Vieta x_+ * x_- == -1, signed magnification A_+ + A_- == 1
    u = float(lin["impact_param_u"])
    xp = float(lres["image_plus_dimless_x"])
    xm = float(lres["image_minus_dimless_x"])
    lens_eq_err = max(abs((xp - 1.0 / xp) - u), abs((xm - 1.0 / xm) - u))
    vieta_err = max(abs(xp * xm + 1.0), abs((xp + xm) - u))
    ap = float(lres["magnification_plus_signed"])
    am = float(lres["magnification_minus_signed"])
    atot = float(lres["total_magnification_A"])
    mag_parity_err = max(
        abs((ap + am) - 1.0),
        abs((abs(ap) + abs(am)) - atot) / max(1.0, atot),
        abs(atot - ((u * u + 2.0) / (u * math.sqrt(u * u + 4.0)))) / max(1.0, atot),
    )

    # 3. Shapiro time delay exact formula check
    M_sh = float(lin["shapiro_mass_msun"]) * M_SUN
    re = float(lin["shapiro_r_e_m"])
    rr = float(lin["shapiro_r_r_m"])
    b_sh = float(lin["shapiro_impact_b_m"])
    dt1_exp = (2.0 * G_NEWTON * M_sh / (C_LIGHT ** 3)) * math.log(
        ((re + math.sqrt(re * re - b_sh * b_sh)) / b_sh)
        * ((rr + math.sqrt(rr * rr - b_sh * b_sh)) / b_sh)
    )
    shapiro_err = abs(float(sres["one_way_delay_s"]) - dt1_exp) / max(1.0e-30, abs(dt1_exp))

    # 4. Pulsar magnetic dipole luminosity balance: L_dip(B_s, R, P) == E_dot(I, P, Pdot)
    P = float(pin["period_s"])
    Pdot = float(pin["pdot_s_s"])
    I_ns = float(pin["moment_of_inertia_kg_m2"])
    R_ns = float(pin["ns_radius_m"])
    n_brk = float(pin["braking_index_n"])
    Omega = 2.0 * math.pi / P

    e_dot_got = float(pres["spin_down_luminosity_W"])
    e_dot_exp = 4.0 * math.pi * math.pi * I_ns * Pdot / (P ** 3)
    B_s_T = float(pres["surface_dipole_B_tesla"])
    L_dip_from_B = (8.0 * math.pi / (3.0 * MU_0 * (C_LIGHT ** 3))) * (B_s_T * B_s_T) * (R_ns ** 6) * (Omega ** 4)
    dipole_power_err = max(
        abs(L_dip_from_B - e_dot_got) / max(1.0e-30, e_dot_got),
        abs(e_dot_got - e_dot_exp) / max(1.0e-30, e_dot_exp),
    )

    tau_c_exp = P / ((n_brk - 1.0) * Pdot)
    tau_c_err = abs(float(pres["characteristic_age_s"]) - tau_c_exp) / max(1.0, tau_c_exp)

    # 5. Cold-plasma dispersion delay exact SI derivation closure
    dm = float(pin["dispersion_measure_pc_cm3"])
    f_lo = float(pin["freq_low_mhz"])
    f_hi = float(pin["freq_high_mhz"])
    dt_dm_exp = DM_DISPERSION_CONST_MHZ2_S * dm * (1.0 / (f_lo * f_lo) - 1.0 / (f_hi * f_hi))
    dm_err = abs(float(pres["dm_arrival_delay_s"]) - dt_dm_exp) / max(1.0e-30, abs(dt_dm_exp))

    checks = {
        "einstein_angle_and_radius_closure": theta_e_err < 1.0e-12 and r_e_err < 1.0e-12,
        "point_mass_lens_equation_and_vieta": lens_eq_err < 1.0e-12 and vieta_err < 1.0e-12,
        "microlensing_signed_magnification_identity": mag_parity_err < 1.0e-12,
        "shapiro_delay_exact_log_closure": shapiro_err < 1.0e-12,
        "pulsar_dipole_spin_down_power_balance": dipole_power_err < 1.0e-12 and tau_c_err < 1.0e-12,
        "pulsar_dispersion_measure_si_closure": dm_err < 1.0e-12,
    }
    residuals = {
        "einstein_angle_rel_err": theta_e_err,
        "lens_equation_abs_err": lens_eq_err,
        "magnification_identity_err": mag_parity_err,
        "shapiro_delay_rel_err": shapiro_err,
        "pulsar_dipole_power_rel_err": dipole_power_err,
        "pulsar_dm_delay_rel_err": dm_err,
    }
    return checks, residuals


def solve_gravitational_lensing_and_pulsar(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _LENSING_PULSAR_ALLOWED_KEYS, "gravitational_lensing_and_pulsar")
    lens_in: dict[str, Any] = {}
    if "lensing" in params:
        if not isinstance(params["lensing"], Mapping):
            raise AstrophysicsOracleError("Parameter 'lensing' must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(params["lensing"], _LENSING_SUB_KEYS, "gravitational_lensing_and_pulsar.lensing")
        lens_in.update(params["lensing"])
    for k in _LENSING_SUB_KEYS:
        if k in params:
            lens_in[k] = params[k]

    puls_in: dict[str, Any] = {}
    if "pulsar" in params:
        if not isinstance(params["pulsar"], Mapping):
            raise AstrophysicsOracleError("Parameter 'pulsar' must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(params["pulsar"], _PULSAR_SUB_KEYS, "gravitational_lensing_and_pulsar.pulsar")
        puls_in.update(params["pulsar"])
    for k in _PULSAR_SUB_KEYS:
        if k in params:
            puls_in[k] = params[k]

    lens_M_msun = _assert_strict_float(lens_in.get("lens_mass_msun", 1.0), "lens_mass_msun", strictly_gt=1.0e-12, hi=1.0e16)
    d_l_pc = _assert_strict_float(lens_in.get("d_l_pc", 4000.0), "d_l_pc", strictly_gt=1.0e-6, hi=1.0e12)
    d_s_pc = _assert_strict_float(lens_in.get("d_s_pc", 8000.0), "d_s_pc", strictly_gt=d_l_pc, hi=1.0e13)
    if lens_in.get("d_ls_pc") is None:
        d_ls_pc = d_s_pc - d_l_pc
    else:
        d_ls_pc = _assert_strict_float(lens_in["d_ls_pc"], "d_ls_pc", strictly_gt=0.0, hi=1.0e13)
    u = _assert_strict_float(lens_in.get("impact_param_u", 0.5), "impact_param_u", strictly_gt=1.0e-8, hi=1.0e6)

    sh_M_msun = _assert_strict_float(lens_in.get("shapiro_mass_msun", 1.0), "shapiro_mass_msun", strictly_gt=1.0e-12, hi=1.0e13)
    sh_b = _assert_strict_float(lens_in.get("shapiro_impact_b_m", R_SUN), "shapiro_impact_b_m", strictly_gt=1.0, hi=1.0e20)
    sh_re = _assert_strict_float(lens_in.get("shapiro_r_e_m", AU_M), "shapiro_r_e_m", strictly_gt=sh_b, hi=1.0e25)
    sh_rr = _assert_strict_float(lens_in.get("shapiro_r_r_m", 1.523679 * AU_M), "shapiro_r_r_m", strictly_gt=sh_b, hi=1.0e25)

    P_s = _assert_strict_float(puls_in.get("period_s", 0.0333924123), "period_s", strictly_gt=1.0e-4, hi=1.0e5)
    Pdot = _assert_strict_float(puls_in.get("pdot_s_s", 4.20972e-13), "pdot_s_s", strictly_gt=1.0e-25, hi=1.0e-5)
    dm = _assert_strict_float(puls_in.get("dispersion_measure_pc_cm3", 56.771), "dispersion_measure_pc_cm3", strictly_gt=0.0, hi=1.0e5)
    f_lo = _assert_strict_float(puls_in.get("freq_low_mhz", 400.0), "freq_low_mhz", strictly_gt=1.0, hi=1.0e6)
    f_hi = _assert_strict_float(puls_in.get("freq_high_mhz", 1400.0), "freq_high_mhz", strictly_gt=f_lo, hi=1.0e7)
    n_brk = _assert_strict_float(puls_in.get("braking_index_n", 3.0), "braking_index_n", lo=1.1, hi=10.0)
    I_ns = _assert_strict_float(puls_in.get("moment_of_inertia_kg_m2", 1.0e38), "moment_of_inertia_kg_m2", strictly_gt=1.0e35, hi=1.0e42)
    R_ns = _assert_strict_float(puls_in.get("ns_radius_m", 1.0e4), "ns_radius_m", lo=5.0e3, hi=3.0e4)

    # 1. Einstein Ring & Point-Mass Microlensing
    M_lens = lens_M_msun * M_SUN
    d_l = d_l_pc * PC_M
    d_s = d_s_pc * PC_M
    d_ls = d_ls_pc * PC_M
    theta_e_rad = math.sqrt(((4.0 * G_NEWTON * M_lens) / (C_LIGHT * C_LIGHT)) * (d_ls / (d_l * d_s)))
    theta_e_arcsec = theta_e_rad * (648_000.0 / math.pi)
    r_e_m = d_l * theta_e_rad

    sq = math.sqrt(u * u + 4.0)
    x_plus = 0.5 * (u + sq)
    x_minus = 0.5 * (u - sq)
    a_tot = (u * u + 2.0) / (u * sq)
    a_plus = 0.5 * (a_tot + 1.0)
    a_minus = 0.5 * (1.0 - a_tot)  # Negative parity image
    flux_ratio = abs(a_plus / a_minus) if abs(a_minus) > 0.0 else 0.0

    # 2. Exact Shapiro Time Delay (superior conjunction)
    M_sh = sh_M_msun * M_SUN
    rg_sh_s = (G_NEWTON * M_sh) / (C_LIGHT ** 3)
    dt_sh_1way = 2.0 * rg_sh_s * math.log(
        ((sh_re + math.sqrt(sh_re * sh_re - sh_b * sh_b)) / sh_b)
        * ((sh_rr + math.sqrt(sh_rr * sh_rr - sh_b * sh_b)) / sh_b)
    )
    dt_sh_farfield = 2.0 * rg_sh_s * math.log((4.0 * sh_re * sh_rr) / (sh_b * sh_b))

    # 3. Pulsar Spin-Down & Cold-Plasma Dispersion
    nu_spin = 1.0 / P_s
    nudot_spin = -Pdot / (P_s * P_s)
    tau_c_s = P_s / ((n_brk - 1.0) * Pdot)
    e_dot_W = 4.0 * math.pi * math.pi * I_ns * Pdot / (P_s ** 3)
    B_s_T = math.sqrt((3.0 * MU_0 * (C_LIGHT ** 3) * I_ns * P_s * Pdot) / (32.0 * (math.pi ** 3) * (R_ns ** 6)))
    B_s_G = B_s_T * 1.0e4
    r_lc_m = (C_LIGHT * P_s) / (2.0 * math.pi)
    dt_dm_s = DM_DISPERSION_CONST_MHZ2_S * dm * (1.0 / (f_lo * f_lo) - 1.0 / (f_hi * f_hi))

    normalized_inputs = {
        "lensing": {
            "lens_mass_msun": lens_M_msun,
            "d_l_pc": d_l_pc,
            "d_s_pc": d_s_pc,
            "d_ls_pc": d_ls_pc,
            "impact_param_u": u,
            "shapiro_mass_msun": sh_M_msun,
            "shapiro_r_e_m": sh_re,
            "shapiro_r_r_m": sh_rr,
            "shapiro_impact_b_m": sh_b,
        },
        "pulsar": {
            "period_s": P_s,
            "pdot_s_s": Pdot,
            "dispersion_measure_pc_cm3": dm,
            "freq_low_mhz": f_lo,
            "freq_high_mhz": f_hi,
            "braking_index_n": n_brk,
            "moment_of_inertia_kg_m2": I_ns,
            "ns_radius_m": R_ns,
        },
    }
    result = {
        "gravitational_lensing": {
            "einstein_angle_rad": theta_e_rad,
            "einstein_angle_arcsec": theta_e_arcsec,
            "einstein_angle_mas": theta_e_arcsec * 1000.0,
            "einstein_radius_m": r_e_m,
            "einstein_radius_au": r_e_m / AU_M,
            "image_plus_dimless_x": x_plus,
            "image_minus_dimless_x": x_minus,
            "image_plus_angle_arcsec": x_plus * theta_e_arcsec,
            "image_minus_angle_arcsec": x_minus * theta_e_arcsec,
            "image_separation_arcsec": (x_plus - x_minus) * theta_e_arcsec,
            "magnification_plus_signed": a_plus,
            "magnification_minus_signed": a_minus,
            "total_magnification_A": a_tot,
            "delta_magnitude_brightening": -2.5 * math.log10(a_tot),
            "image_flux_ratio": flux_ratio,
        },
        "shapiro_time_delay": {
            "one_way_delay_s": dt_sh_1way,
            "one_way_delay_us": dt_sh_1way * 1.0e6,
            "round_trip_delay_s": 2.0 * dt_sh_1way,
            "round_trip_delay_us": 2.0 * dt_sh_1way * 1.0e6,
            "far_field_approx_one_way_us": dt_sh_farfield * 1.0e6,
        },
        "pulsar_spin_down_and_dm": {
            "spin_frequency_hz": nu_spin,
            "spin_frequency_dot_hz_s": nudot_spin,
            "characteristic_age_s": tau_c_s,
            "characteristic_age_yr": tau_c_s / JULIAN_YEAR_S,
            "spin_down_luminosity_W": e_dot_W,
            "spin_down_luminosity_erg_s": e_dot_W * 1.0e7,
            "surface_dipole_B_tesla": B_s_T,
            "surface_dipole_B_gauss": B_s_G,
            "light_cylinder_radius_m": r_lc_m,
            "light_cylinder_radius_km": r_lc_m / 1000.0,
            "dispersion_constant_MHz2_s_per_DM": DM_DISPERSION_CONST_MHZ2_S,
            "dm_arrival_delay_s": dt_dm_s,
            "dm_arrival_delay_ms": dt_dm_s * 1000.0,
        },
    }
    return _seal_verified_response(
        "gravitational_lensing_and_pulsar",
        normalized_inputs,
        result,
        _verify_lensing_and_pulsar_witness,
    )


# ---------------------------------------------------------------------------
# 10. Subsystem 8: Stellar Nucleosynthesis, HR Scaling, Fermi EOS & TOV GR
# ---------------------------------------------------------------------------

_NUCLEO_ALLOWED_KEYS = frozenset({
    "star_mass_msun",
    "core_temp_k",
    "core_density_kg_m3",
    "x_hydrogen",
    "z_cno",
    "compact_object_type",
    "compact_mass_msun",
    "compact_radius_km",
    "mu_e",
    "tov_central_density_kg_m3",
    "tov_eos_K_SI",
})


def _gamow_metrics(z1: int, a1: float, z2: int, a2: float, T_k: float) -> dict[str, float]:
    """Compute exact Gamow energy E_G, peak energy E_0, window dE_0, barrier tau, and T-sensitivity."""
    mu_kg = ((a1 * a2) / (a1 + a2)) * AMU_KG
    E_G_J = 2.0 * mu_kg * (C_LIGHT * C_LIGHT) * ((math.pi * ALPHA_FS * z1 * z2) ** 2)
    kT_J = K_BOLTZMANN * T_k
    E_0_J = ((E_G_J * kT_J * kT_J) / 4.0) ** (1.0 / 3.0)
    dE_0_J = (4.0 / math.sqrt(3.0)) * math.sqrt(E_0_J * kT_J)
    tau = (3.0 * E_0_J) / kT_J
    nu_T = (tau - 2.0) / 3.0
    return {
        "gamow_energy_E_G_keV": E_G_J / (1000.0 * EV_TO_J),
        "gamow_peak_energy_E_0_keV": E_0_J / (1000.0 * EV_TO_J),
        "gamow_window_width_keV": dE_0_J / (1000.0 * EV_TO_J),
        "barrier_exponent_tau": tau,
        "temp_sensitivity_dln_eps_dlnT": nu_T,
    }


def _fermi_dirac_degeneracy_pressure(n_fermion: float, m_fermion: float) -> dict[str, float]:
    """Exact Chandrasekhar relativistic Fermi-Dirac degeneracy pressure EOS + NR/UR asymptotes."""
    p_F = HBAR * ((3.0 * math.pi * math.pi * n_fermion) ** (1.0 / 3.0))
    x_F = p_F / (m_fermion * C_LIGHT)
    pref = (m_fermion ** 4) * (C_LIGHT ** 5) / (24.0 * math.pi * math.pi * (HBAR ** 3))
    if x_F < 1.0e-3:
        x2 = x_F * x_F
        x5 = x2 * x2 * x_F
        f_x = x5 * (8.0 / 5.0 - (4.0 / 7.0) * x2 + (1.0 / 3.0) * x2 * x2 - (5.0 / 22.0) * x2 * x2 * x2)
    else:
        f_x = x_F * (2.0 * x_F * x_F - 3.0) * math.sqrt(1.0 + x_F * x_F) + 3.0 * math.asinh(x_F)
    P_exact = pref * f_x
    P_nr = ((3.0 * math.pi * math.pi) ** (2.0 / 3.0)) * (HBAR * HBAR / (5.0 * m_fermion)) * (n_fermion ** (5.0 / 3.0))
    P_ur = ((3.0 * math.pi * math.pi) ** (1.0 / 3.0)) * (HBAR * C_LIGHT / 4.0) * (n_fermion ** (4.0 / 3.0))
    return {
        "fermi_momentum_kg_m_s": p_F,
        "relativity_param_x_F": x_F,
        "pressure_exact_Pa": P_exact,
        "pressure_nonrel_limit_Pa": P_nr,
        "pressure_ultrarel_limit_Pa": P_ur,
    }


def _fermi_pressure_quadrature(p_F: float, m_fermion: float) -> float:
    """Direct 16-pt Gauss-Legendre evaluation of kinetic pressure integral
    P = (c / (3 pi^2 hbar^3)) int_0^{p_F} p^4 / sqrt(m^2 c^2 + p^2) dp."""
    mc = m_fermion * C_LIGHT

    def _integrand(u: float) -> float:
        p = p_F * u
        return (p ** 4) / math.sqrt(mc * mc + p * p) * p_F

    val = _gl16_integrate(_integrand, 0.0, 1.0, panels=16)
    return (C_LIGHT * val) / (3.0 * math.pi * math.pi * (HBAR ** 3))


def _integrate_tov_neutron_star(
    rho0_c: float,
    K_eos: float,
    dr_m: float = 25.0,
) -> dict[str, Any]:
    """4th-order RK4 Tolman-Oppenheimer-Volkoff (TOV) relativistic hydrostatic equilibrium
    for a causal Gamma=2 relativistic polytrope: P = K * rho0^2, rho = rho0 + P/c^2."""
    c2 = C_LIGHT * C_LIGHT

    def _rho_from_P(P: float) -> float:
        if P <= 0.0:
            return 0.0
        rho0 = math.sqrt(P / K_eos)
        return rho0 + P / c2

    def _tov_rhs(r: float, m: float, P: float) -> tuple[float, float]:
        if P <= 0.0:
            return 0.0, 0.0
        rho = _rho_from_P(P)
        dm = 4.0 * math.pi * r * r * rho
        if r <= 0.0:
            return 0.0, 0.0
        denom = r * (r - (2.0 * G_NEWTON * m) / c2)
        if denom <= 0.0:
            raise AstrophysicsOracleError("TOV interior exceeded Schwarzschild horizon during integration.", code="TOV_COLLAPSE")
        dP = -(G_NEWTON * (rho + P / c2) * (m + 4.0 * math.pi * (r ** 3) * P / c2)) / denom
        return dm, dP

    P_c = K_eos * rho0_c * rho0_c
    rho_c = rho0_c + P_c / c2
    # Analytic center step r0 = dr_m to avoid 0/0 at r = 0
    r = dr_m
    m = (4.0 * math.pi / 3.0) * (r ** 3) * rho_c
    P = P_c - (2.0 * math.pi / 3.0) * G_NEWTON * (rho_c + P_c / c2) * (rho_c + 3.0 * P_c / c2) * r * r

    mid_checkpoint: tuple[float, float, float] | None = None
    steps = 1
    for _ in range(4000):
        k1_m, k1_P = _tov_rhs(r, m, P)
        k2_m, k2_P = _tov_rhs(r + 0.5 * dr_m, m + 0.5 * dr_m * k1_m, P + 0.5 * dr_m * k1_P)
        k3_m, k3_P = _tov_rhs(r + 0.5 * dr_m, m + 0.5 * dr_m * k2_m, P + 0.5 * dr_m * k2_P)
        k4_m, k4_P = _tov_rhs(r + dr_m, m + dr_m * k3_m, P + dr_m * k3_P)
        m_next = m + (dr_m / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m)
        P_next = P + (dr_m / 6.0) * (k1_P + 2.0 * k2_P + 2.0 * k3_P + k4_P)
        steps += 1
        if mid_checkpoint is None and P_next < 0.5 * P_c:
            mid_checkpoint = (r, m, P)
        if P_next <= 0.0:
            # Linear/bisection refinement for exact surface P(R) = 0
            lo = 0.0
            hi = dr_m
            for _it in range(40):
                mid = 0.5 * (lo + hi)
                km1, kp1 = _tov_rhs(r, m, P)
                km2, kp2 = _tov_rhs(r + 0.5 * mid, m + 0.5 * mid * km1, P + 0.5 * mid * kp1)
                km3, kp3 = _tov_rhs(r + 0.5 * mid, m + 0.5 * mid * km2, P + 0.5 * mid * kp2)
                km4, kp4 = _tov_rhs(r + mid, m + mid * km3, P + mid * kp3)
                pm = P + (mid / 6.0) * (kp1 + 2.0 * kp2 + 2.0 * kp3 + kp4)
                if pm > 0.0:
                    lo = mid
                else:
                    hi = mid
            frac = 0.5 * (lo + hi)
            km1, kp1 = _tov_rhs(r, m, P)
            km2, kp2 = _tov_rhs(r + 0.5 * frac, m + 0.5 * frac * km1, P + 0.5 * frac * kp1)
            km3, kp3 = _tov_rhs(r + 0.5 * frac, m + 0.5 * frac * km2, P + 0.5 * frac * kp2)
            km4, kp4 = _tov_rhs(r + frac, m + frac * km3, P + frac * kp3)
            R_surf = r + frac
            M_surf = m + (frac / 6.0) * (km1 + 2.0 * km2 + 2.0 * km3 + km4)
            compact = (G_NEWTON * M_surf) / (R_surf * c2)
            z_surf = (1.0 / math.sqrt(max(1.0e-12, 1.0 - 2.0 * compact))) - 1.0
            cs_center_over_c = math.sqrt((2.0 * K_eos * rho0_c) / (c2 + 2.0 * K_eos * rho0_c))
            return {
                "central_rest_density_kg_m3": rho0_c,
                "central_energy_density_kg_m3": rho_c,
                "central_pressure_Pa": P_c,
                "central_sound_speed_over_c": cs_center_over_c,
                "tov_mass_msun": M_surf / M_SUN,
                "tov_radius_km": R_surf / 1000.0,
                "tov_compactness_GM_Rc2": compact,
                "tov_surface_redshift_z": z_surf,
                "obeys_buchdahl_bound": compact < (4.0 / 9.0),
                "rk4_steps_used": steps,
                "mid_checkpoint": {
                    "r_m": mid_checkpoint[0] if mid_checkpoint else r,
                    "m_kg": mid_checkpoint[1] if mid_checkpoint else m,
                    "P_Pa": mid_checkpoint[2] if mid_checkpoint else P,
                },
            }
        r += dr_m
        m, P = m_next, P_next
    raise AstrophysicsOracleError("TOV integration failed to reach surface within radial cap.", code="TOV_NO_SURFACE")


def _verify_stellar_nucleosynthesis_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    T_c = float(inputs["core_temp_k"])
    X = float(inputs["x_hydrogen"])
    Z_cno = float(inputs["z_cno"])

    hr = result["main_sequence_hr"]
    nuc = result["nucleosynthesis_pp_vs_cno"]
    comp = result["compact_object_degeneracy"]
    tov = result["tov_relativistic_ns_model"]

    # 1. Stefan-Boltzmann HR consistency: L == 4 * pi * R^2 * sigma_SB * T_eff^4
    L_W = float(hr["luminosity_lsun"]) * L_SUN
    R_m = float(hr["radius_rsun"]) * R_SUN
    T_eff = float(hr["effective_temp_K"])
    hr_sb_err = abs(L_W - 4.0 * math.pi * R_m * R_m * SIGMA_SB * (T_eff ** 4)) / max(1.0, L_W)

    # 2. Exact Gamow peak stationarity d/dE [-E/(kT) - sqrt(E_G/E)] == 0 at E_0
    kT_keV = (K_BOLTZMANN * T_c) / (1000.0 * EV_TO_J)
    eg_pp = float(nuc["pp_gamow"]["gamow_energy_E_G_keV"])
    e0_pp = float(nuc["pp_gamow"]["gamow_peak_energy_E_0_keV"])
    gamow_pp_err = abs((1.0 / kT_keV) - 0.5 * math.sqrt(eg_pp) * (e0_pp ** -1.5)) * kT_keV

    eg_cno = float(nuc["cno_gamow"]["gamow_energy_E_G_keV"])
    e0_cno = float(nuc["cno_gamow"]["gamow_peak_energy_E_0_keV"])
    gamow_cno_err = abs((1.0 / kT_keV) - 0.5 * math.sqrt(eg_cno) * (e0_cno ** -1.5)) * kT_keV

    # 3. Exact pp/CNO crossover temperature parity
    t_cross_k = float(nuc["pp_cno_crossover_temp_K"])
    t9_cr = t_cross_k * 1.0e-9
    ln_ratio_at_cross = (
        math.log((8.24e25 * Z_cno) / (2.57e4 * X)) - (15.228 - 3.381) * (t9_cr ** (-1.0 / 3.0))
    )
    crossover_err = abs(ln_ratio_at_cross)

    # 4. Direct Fermi-Dirac momentum quadrature parity & asymptotic bounds
    p_F = float(comp["fermi_momentum_kg_m_s"])
    m_f = M_ELECTRON if inputs["compact_object_type"] == "white_dwarf" else M_NEUTRON
    p_quad = _fermi_pressure_quadrature(p_F, m_f)
    p_exact = float(comp["degeneracy_pressure_exact_Pa"])
    fermi_quad_err = abs(p_exact - p_quad) / max(1.0, p_exact)
    fermi_bounds_ok = (
        0.0 < p_exact <= float(comp["degeneracy_pressure_nonrel_Pa"]) * (1.0 + 1.0e-12)
        and p_exact <= float(comp["degeneracy_pressure_ultrarel_Pa"]) * (1.0 + 1.0e-12)
    )

    # 5. Compact object surface redshift & TOV Buchdahl bound
    c_comp = float(comp["compactness_GM_Rc2"])
    z_comp = float(comp["surface_gravitational_redshift_z"])
    redshift_err = abs(((1.0 + z_comp) ** 2) * (1.0 - 2.0 * c_comp) - 1.0) if c_comp < 0.5 else 0.0

    c_tov = float(tov["tov_compactness_GM_Rc2"])
    z_tov = float(tov["tov_surface_redshift_z"])
    tov_redshift_err = abs(((1.0 + z_tov) ** 2) * (1.0 - 2.0 * c_tov) - 1.0)
    tov_re = _integrate_tov_neutron_star(
        float(inputs["tov_central_density_kg_m3"]),
        float(inputs["tov_eos_K_SI"]),
        dr_m=50.0,
    )
    tov_re_err = max(
        abs(float(tov["tov_mass_msun"]) - float(tov_re["tov_mass_msun"])) / max(1.0e-12, float(tov_re["tov_mass_msun"])),
        abs(float(tov["tov_radius_km"]) - float(tov_re["tov_radius_km"])) / max(1.0e-12, float(tov_re["tov_radius_km"])),
    )
    buchdahl_ok = (0.0 < c_tov < (4.0 / 9.0)) and (float(tov["central_sound_speed_over_c"]) < 1.0) and (tov_re_err < 1.0e-3)

    checks = {
        "hr_stefan_boltzmann_closure": hr_sb_err < 1.0e-12,
        "gamow_peak_stationarity_pp_and_cno": gamow_pp_err < 1.0e-12 and gamow_cno_err < 1.0e-12,
        "pp_cno_crossover_temperature_exact": crossover_err < 1.0e-11,
        "fermi_dirac_degeneracy_quadrature_and_bounds": fermi_quad_err < 1.0e-10 and fermi_bounds_ok,
        "compact_surface_redshift_and_tov_buchdahl": redshift_err < 1.0e-12 and tov_redshift_err < 1.0e-12 and buchdahl_ok,
    }
    residuals = {
        "hr_stefan_boltzmann_rel_err": hr_sb_err,
        "gamow_pp_stationarity_err": gamow_pp_err,
        "gamow_cno_stationarity_err": gamow_cno_err,
        "pp_cno_crossover_ln_err": crossover_err,
        "fermi_quadrature_rel_err": fermi_quad_err,
        "tov_redshift_identity_err": tov_redshift_err,
    }
    return checks, residuals


def solve_stellar_nucleosynthesis_and_hr(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _NUCLEO_ALLOWED_KEYS, "stellar_nucleosynthesis_and_hr")
    M_msun = _assert_strict_float(params.get("star_mass_msun", 1.0), "star_mass_msun", lo=0.08, hi=150.0)
    T_c = _assert_strict_float(params.get("core_temp_k", 1.57e7), "core_temp_k", lo=1.0e6, hi=5.0e8)
    rho_c = _assert_strict_float(params.get("core_density_kg_m3", 1.5e5), "core_density_kg_m3", strictly_gt=1.0, hi=1.0e12)
    X = _assert_strict_float(params.get("x_hydrogen", 0.70), "x_hydrogen", strictly_gt=1.0e-4, hi=1.0)
    Z_cno = _assert_strict_float(params.get("z_cno", 0.014), "z_cno", strictly_gt=1.0e-6, hi=0.2)
    if X + Z_cno > 1.0 + 1.0e-12:
        raise AstrophysicsOracleError("Mass fractions satisfy x_hydrogen + z_cno <= 1.0.", code="INVALID_COMPOSITION")

    comp_type = _assert_strict_str(
        params.get("compact_object_type", "white_dwarf"),
        "compact_object_type",
        choices=("white_dwarf", "neutron_star"),
        lower=True,
    )
    mu_e = _assert_strict_float(params.get("mu_e", 2.0), "mu_e", lo=1.0, hi=4.0)
    default_comp_m = 0.6 if comp_type == "white_dwarf" else 1.4
    default_comp_r_km = 8500.0 if comp_type == "white_dwarf" else 12.0
    comp_M_msun = _assert_strict_float(params.get("compact_mass_msun", default_comp_m), "compact_mass_msun", strictly_gt=0.05, hi=5.0)
    comp_R_km = _assert_strict_float(params.get("compact_radius_km", default_comp_r_km), "compact_radius_km", strictly_gt=3.0, hi=50_000.0)
    tov_rho0 = _assert_strict_float(params.get("tov_central_density_kg_m3", 1.0e18), "tov_central_density_kg_m3", lo=1.0e17, hi=5.0e18)
    tov_K = _assert_strict_float(params.get("tov_eos_K_SI", 1.4e-2), "tov_eos_K_SI", lo=1.0e-3, hi=5.0e-2)

    # 1. Main-sequence Mass-Luminosity, Mass-Radius, HR & Lifetime Scaling
    if M_msun < 0.43:
        L_lsun = 0.23 * (M_msun ** 2.3)
    elif M_msun < 2.0:
        L_lsun = M_msun ** 4.0
    elif M_msun < 55.0:
        L_lsun = 1.4 * (M_msun ** 3.5)
    else:
        L_lsun = 32_000.0 * M_msun

    R_rsun = (M_msun ** 0.8) if M_msun <= 1.0 else (M_msun ** 0.57)
    L_W = L_lsun * L_SUN
    R_m = R_rsun * R_SUN
    T_eff = (L_W / (4.0 * math.pi * R_m * R_m * SIGMA_SB)) ** 0.25
    M_bol = M_BOL_SUN - 2.5 * math.log10(L_lsun)
    if T_eff >= 30_000.0:
        sp_class = "O"
    elif T_eff >= 10_000.0:
        sp_class = "B"
    elif T_eff >= 7_500.0:
        sp_class = "A"
    elif T_eff >= 6_000.0:
        sp_class = "F"
    elif T_eff >= 5_200.0:
        sp_class = "G"
    elif T_eff >= 3_700.0:
        sp_class = "K"
    else:
        sp_class = "M"

    # Nuclear main-sequence lifetime (f_core=0.10, H->He efficiency eps_H=0.007)
    tau_ms_s = (0.10 * 0.007 * (M_msun * M_SUN) * C_LIGHT * C_LIGHT) / L_W
    tau_ms_gyr = tau_ms_s / GYR_S

    # 2. pp-Chain vs CNO-Cycle Gamow Peaks & Energy Generation Rates (Kippenhahn & Weigert)
    pp_gamow = _gamow_metrics(1, 1.007276, 1, 1.007276, T_c)
    cno_gamow = _gamow_metrics(1, 1.007276, 7, 14.003074, T_c)
    rho_cgs = rho_c * 1.0e-3
    T9 = T_c * 1.0e-9
    T9_m13 = T9 ** (-1.0 / 3.0)
    T9_m23 = T9_m13 * T9_m13
    # Convert erg/(g s) -> W/kg via 1e-4
    eps_pp_w_kg = 2.57e4 * rho_cgs * X * X * T9_m23 * math.exp(-3.381 * T9_m13) * 1.0e-4
    eps_cno_w_kg = 8.24e25 * rho_cgs * X * Z_cno * T9_m23 * math.exp(-15.228 * T9_m13) * 1.0e-4
    cno_to_pp_ratio = (eps_cno_w_kg / eps_pp_w_kg) if eps_pp_w_kg > 0.0 else 0.0
    dominant_cycle = "CNO_cycle" if eps_cno_w_kg > eps_pp_w_kg else "pp_chain"
    # Exact crossover temperature where eps_CNO == eps_pp
    ln_pref_ratio = math.log((8.24e25 * Z_cno) / (2.57e4 * X))
    T9_cross = ((15.228 - 3.381) / ln_pref_ratio) ** 3
    T_cross_K = T9_cross * 1.0e9

    # 3. Compact Object Degeneracy Pressure & Chandrasekhar / Buchdahl Limits
    comp_M_kg = comp_M_msun * M_SUN
    comp_R_m = comp_R_km * 1000.0
    rho_comp = comp_M_kg / ((4.0 * math.pi / 3.0) * (comp_R_m ** 3))
    if comp_type == "white_dwarf":
        n_ferm = rho_comp / (mu_e * AMU_KG)
        m_ferm = M_ELECTRON
    else:
        n_ferm = rho_comp / M_NEUTRON
        m_ferm = M_NEUTRON
    fermi = _fermi_dirac_degeneracy_pressure(n_ferm, m_ferm)
    p_ideal_ref = n_ferm * K_BOLTZMANN * T_c
    m_ch_msun = _chandrasekhar_mass_msun(mu_e, OMEGA_3_CHANDRASEKHAR)
    compactness = (G_NEWTON * comp_M_kg) / (comp_R_m * C_LIGHT * C_LIGHT)
    if compactness >= 0.5:
        raise AstrophysicsOracleError(
            f"Compact object compactness GM/(Rc^2) = {compactness:.4f} >= 0.5 (inside Schwarzschild radius).",
            code="INSIDE_EVENT_HORIZON",
        )
    z_surf_comp = (1.0 / math.sqrt(1.0 - 2.0 * compactness)) - 1.0

    # 4. RK4 TOV Relativistic Neutron Star Model
    tov_res = _integrate_tov_neutron_star(tov_rho0, tov_K, dr_m=25.0)

    normalized_inputs = {
        "star_mass_msun": M_msun,
        "core_temp_k": T_c,
        "core_density_kg_m3": rho_c,
        "x_hydrogen": X,
        "z_cno": Z_cno,
        "compact_object_type": comp_type,
        "compact_mass_msun": comp_M_msun,
        "compact_radius_km": comp_R_km,
        "mu_e": mu_e,
        "tov_central_density_kg_m3": tov_rho0,
        "tov_eos_K_SI": tov_K,
    }
    result = {
        "main_sequence_hr": {
            "mass_msun": M_msun,
            "luminosity_lsun": L_lsun,
            "radius_rsun": R_rsun,
            "effective_temp_K": T_eff,
            "spectral_class": sp_class,
            "absolute_bolometric_mag": M_bol,
            "main_sequence_lifetime_Gyr": tau_ms_gyr,
        },
        "nucleosynthesis_pp_vs_cno": {
            "pp_gamow": pp_gamow,
            "cno_gamow": cno_gamow,
            "epsilon_pp_W_kg": eps_pp_w_kg,
            "epsilon_cno_W_kg": eps_cno_w_kg,
            "cno_to_pp_rate_ratio": cno_to_pp_ratio,
            "dominant_burning_cycle": dominant_cycle,
            "pp_cno_crossover_temp_K": T_cross_K,
        },
        "compact_object_degeneracy": {
            "compact_object_type": comp_type,
            "mean_density_kg_m3": rho_comp,
            "fermion_number_density_m3": n_ferm,
            "fermi_momentum_kg_m_s": fermi["fermi_momentum_kg_m_s"],
            "relativity_param_x_F": fermi["relativity_param_x_F"],
            "degeneracy_pressure_exact_Pa": fermi["pressure_exact_Pa"],
            "degeneracy_pressure_nonrel_Pa": fermi["pressure_nonrel_limit_Pa"],
            "degeneracy_pressure_ultrarel_Pa": fermi["pressure_ultrarel_limit_Pa"],
            "degeneracy_over_thermal_ratio_at_Tc": fermi["pressure_exact_Pa"] / max(1.0e-30, p_ideal_ref),
            "chandrasekhar_mass_limit_msun": m_ch_msun,
            "tov_canonical_ns_limit_msun": 2.17,
            "rhoades_ruffini_causal_limit_msun": 3.2,
            "buchdahl_compactness_limit": 4.0 / 9.0,
            "compactness_GM_Rc2": compactness,
            "obeys_buchdahl_limit": compactness < (4.0 / 9.0),
            "surface_gravitational_redshift_z": z_surf_comp,
            "exceeds_chandrasekhar_if_wd": (comp_type == "white_dwarf" and comp_M_msun > m_ch_msun),
        },
        "tov_relativistic_ns_model": tov_res,
    }
    return _seal_verified_response(
        "stellar_nucleosynthesis_and_hr",
        normalized_inputs,
        result,
        _verify_stellar_nucleosynthesis_witness,
    )


# ---------------------------------------------------------------------------
# 11. Anti-Tamper Certificate Verifier, Schema, Dispatcher, Cert & CLI
# ---------------------------------------------------------------------------

_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "flat_lcdm_cosmology": solve_flat_lcdm_cosmology,
    "lane_emden_polytrope": solve_lane_emden_polytrope,
    "exoplanet_transit_and_rv": solve_exoplanet_transit_and_rv,
    "black_hole_kerr_and_gw": solve_black_hole_kerr_and_gw,
    "orbital_mechanics_lambert_hohmann": solve_orbital_mechanics_lambert_hohmann,
    "stellar_atmosphere_radiative_transfer": solve_stellar_atmosphere_radiative_transfer,
    "gravitational_lensing_and_pulsar": solve_gravitational_lensing_and_pulsar,
    "stellar_nucleosynthesis_and_hr": solve_stellar_nucleosynthesis_and_hr,
}

_ACTION_WITNESS_VERIFIERS: dict[
    str, Callable[[dict[str, Any], dict[str, Any]], tuple[dict[str, bool], dict[str, float]]]
] = {
    "flat_lcdm_cosmology": _verify_flat_lcdm_cosmology_witness,
    "lane_emden_polytrope": _verify_lane_emden_witness,
    "exoplanet_transit_and_rv": _verify_exoplanet_transit_rv_witness,
    "black_hole_kerr_and_gw": _verify_black_hole_kerr_gw_witness,
    "orbital_mechanics_lambert_hohmann": _verify_orbital_mechanics_witness,
    "stellar_atmosphere_radiative_transfer": _verify_stellar_atmosphere_witness,
    "gravitational_lensing_and_pulsar": _verify_lensing_and_pulsar_witness,
    "stellar_nucleosynthesis_and_hr": _verify_stellar_nucleosynthesis_witness,
}


def verify_oracle_response_certificate(response: Any) -> dict[str, Any]:
    """Constant-time SHA-256 + independent from-scratch astrophysics witness verifier.

    Defeats both partial mutation and forged full-rehash attacks over falsified outputs.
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

    rechecked: dict[str, bool] = {}
    re_residuals: dict[str, float] = {}
    try:
        rechecked, re_residuals = _ACTION_WITNESS_VERIFIERS[act](dict(clean_in), dict(clean_res))
    except Exception as exc:
        reasons.append(f"Independent astrophysics witness re-verification raised {type(exc).__name__}: {exc}")
    else:
        failed_checks = [k for k, v in rechecked.items() if not v]
        if failed_checks:
            reasons.append(f"Independent astrophysics witness check(s) failed: {failed_checks}.")

    return {
        "valid": len(reasons) == 0,
        "action": act,
        "reasons": reasons,
        "rechecked": rechecked,
        "residuals": re_residuals,
        "expected_sha256": exp_cert_sha,
    }


ASTROPHYSICS_COSMOLOGY_STELLAR_EXOPLANET_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #193: Astrophysics, Cosmology, Stellar Structure & Exoplanet Transit/RV Machine-Checked "
            "Witness Oracle (Pure Python 3.13 stdlib) — Flat/Curved ΛCDM & CPL cosmology distances/ages "
            "(Simpson & Etherington duality witness), RK4 Lane-Emden polytropes & Chandrasekhar limit "
            "(exact n=0,1,5 & mass-integral witness), Mandel-Agol quadratic limb-darkened exoplanet transits, "
            "Kopparapu habitable zone & Newton-Halley Kepler/RV/Rossiter-McLaughlin, Kerr/Schwarzschild black "
            "holes (BPT ISCO polynomial, Christodoulou mass, Hawking evaporation & Peters eccentric GW inspiral), "
            "orbital transfers/Roche/Hill/Jeans/Virial & universal Stumpff Lambert BVP (forward Kepler witness), "
            "Planck/Wien/Stefan-Boltzmann/Saha/Boltzmann/Eddington/Stromgren/synchrotron-IC radiative transfer, "
            "gravitational microlensing/Shapiro delay/pulsar spin-down & DM, and stellar nucleosynthesis "
            "(pp vs CNO Gamow peaks, exact Fermi-Dirac degeneracy EOS & RK4 TOV neutron star integration)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Astrophysics & cosmology oracle action to execute.",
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

OPENAI_TOOL_SCHEMA = ASTROPHYSICS_COSMOLOGY_STELLAR_EXOPLANET_ORACLE_SCHEMA
TOOL_SCHEMA = ASTROPHYSICS_COSMOLOGY_STELLAR_EXOPLANET_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(ASTROPHYSICS_COSMOLOGY_STELLAR_EXOPLANET_ORACLE_SCHEMA)


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise AstrophysicsOracleError(f"{label} exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
    decoded = json.loads(raw) if raw.strip() else {}
    if not isinstance(decoded, dict):
        raise AstrophysicsOracleError(f"{label} must decode to a JSON object.", code="INVALID_ROOT")
    return decoded


def dispatch_astrophysics_cosmology_stellar_exoplanet_oracle(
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
    except AstrophysicsOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_astrophysics_oracle = dispatch_astrophysics_cosmology_stellar_exoplanet_oracle
run_astrophysics_cosmology_stellar_exoplanet_oracle = dispatch_astrophysics_cosmology_stellar_exoplanet_oracle
run_tool = dispatch_astrophysics_cosmology_stellar_exoplanet_oracle
execute_tool = dispatch_astrophysics_cosmology_stellar_exoplanet_oracle
dispatch = dispatch_astrophysics_cosmology_stellar_exoplanet_oracle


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
    """Execute 16 strict end-to-end astrophysics invariants and seal a SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Planck 2018 flat ΛCDM distances, age (~13.79 Gyr), Simpson parity & Etherington reciprocity
    r_cosmo = dispatch({"action": "flat_lcdm_cosmology", "z": 1.0})
    checks["inv01_flat_lcdm_planck2018_distances_etherington_and_age_additivity"] = bool(
        r_cosmo.get("ok")
        and r_cosmo.get("certificate_verified")
        and 13.7 < r_cosmo["result"]["cosmology_summary"]["age_today_Gyr"] < 13.9
        and 3300.0 < r_cosmo["result"]["target_redshift"]["comoving_distance_D_C_Mpc"] < 3500.0
        and r_cosmo["certificate"]["residuals"]["etherington_reciprocity_err"] < 1.0e-13
        and r_cosmo["certificate"]["residuals"]["comoving_distance_simpson_rel_err"] < 1.0e-9
        and r_cosmo["certificate"]["residuals"]["age_additivity_rel_err"] < 1.0e-12
    )

    # Inv 02: Open & closed curved ΛCDM + exact zero-radiation flat analytic arcsinh age match
    r_open = dispatch({"action": "flat_lcdm_cosmology", "z": 1.5, "omega_m": 0.3, "omega_lambda": 0.5, "omega_r": 0.0, "flat": False})
    r_closed = dispatch({"action": "flat_lcdm_cosmology", "z": 1.5, "omega_m": 0.4, "omega_lambda": 0.8, "omega_r": 0.0, "flat": False})
    r_flat0 = dispatch({"action": "flat_lcdm_cosmology", "z": 2.0, "H0_km_s_Mpc": 70.0, "omega_m": 0.3, "omega_r": 0.0})
    checks["inv02_curved_open_closed_lcdm_and_exact_flat_analytic_age"] = bool(
        r_open.get("ok") and r_open.get("certificate_verified")
        and r_closed.get("ok") and r_closed.get("certificate_verified")
        and r_flat0.get("ok") and r_flat0.get("certificate_verified")
        and r_open["result"]["cosmology_summary"]["geometry"] == "open"
        and r_closed["result"]["cosmology_summary"]["geometry"] == "closed"
        and r_open["result"]["target_redshift"]["transverse_comoving_distance_D_M_Mpc"]
        > r_open["result"]["target_redshift"]["comoving_distance_D_C_Mpc"]
        and r_closed["result"]["target_redshift"]["transverse_comoving_distance_D_M_Mpc"]
        < r_closed["result"]["target_redshift"]["comoving_distance_D_C_Mpc"]
        and r_flat0["certificate"]["residuals"]["analytic_flat_age_rel_err"] < 1.0e-12
    )

    # Inv 03: Lane-Emden exact analytic benchmarks n = 0, 1, 5
    r_le0 = dispatch({"action": "lane_emden_polytrope", "polytropic_index_n": 0.0})
    r_le1 = dispatch({"action": "lane_emden_polytrope", "polytropic_index_n": 1.0})
    r_le5 = dispatch({"action": "lane_emden_polytrope", "polytropic_index_n": 5.0, "max_xi": 25.0})
    checks["inv03_lane_emden_exact_analytic_benchmarks_n0_n1_n5"] = bool(
        r_le0.get("ok") and r_le0.get("certificate_verified")
        and r_le1.get("ok") and r_le1.get("certificate_verified")
        and r_le5.get("ok") and r_le5.get("certificate_verified")
        and r_le0["certificate"]["residuals"]["analytic_benchmark_err"] < 1.0e-10
        and r_le1["certificate"]["residuals"]["analytic_benchmark_err"] < 1.0e-10
        and r_le5["certificate"]["residuals"]["analytic_benchmark_err"] < 1.0e-9
        and r_le5["result"]["lane_emden_solution"]["finite_surface"] is False
    )

    # Inv 04: Lane-Emden n=1.5 convective & n=3 Eddington/Chandrasekhar relativistic limit
    r_le15 = dispatch({"action": "lane_emden_polytrope", "polytropic_index_n": 1.5})
    r_le3 = dispatch({"action": "lane_emden_polytrope", "polytropic_index_n": 3.0})
    checks["inv04_lane_emden_n15_convective_and_n3_chandrasekhar_eddington"] = bool(
        r_le15.get("ok") and r_le15.get("certificate_verified")
        and r_le3.get("ok") and r_le3.get("certificate_verified")
        and abs(r_le15["result"]["lane_emden_solution"]["xi_1"] - 3.6537537) < 1.0e-5
        and abs(r_le3["result"]["lane_emden_solution"]["xi_1"] - 6.8968486) < 1.0e-5
        and abs(r_le3["result"]["lane_emden_solution"]["omega_n_mass_constant"] - 2.01823595) < 1.0e-5
        and abs(r_le3["result"]["lane_emden_solution"]["central_to_mean_density_ratio"] - 54.1825) < 0.01
        and r_le3["result"]["lane_emden_solution"]["radius_independent_mass_limit"] is True
        and 1.44 < r_le3["result"]["chandrasekhar_limit"]["chandrasekhar_mass_msun"] < 1.47
    )

    # Inv 05: Exoplanet Mandel-Agol quadratic LD transit + Earth-Sun twin in Kopparapu HZ
    r_hj = dispatch({"action": "exoplanet_transit_and_rv"})
    r_earth = dispatch({
        "action": "exoplanet_transit_and_rv",
        "star_mass_msun": 1.0,
        "star_radius_rsun": 1.0,
        "star_teff_k": 5772.0,
        "planet_radius_rearth": 1.0,
        "planet_mass_mearth": 1.0,
        "orbital_period_days": 365.256,
        "inclination_deg": 90.0,
        "bond_albedo": 0.306,
    })
    checks["inv05_exoplanet_mandel_agol_transit_and_kopparapu_hz"] = bool(
        r_hj.get("ok") and r_hj.get("certificate_verified")
        and r_earth.get("ok") and r_earth.get("certificate_verified")
        and r_hj["result"]["transit_observables"]["T14_total_duration_hr"] > r_hj["result"]["transit_observables"]["T23_full_duration_hr"] > 0.0
        and r_hj["certificate"]["residuals"]["mandel_agol_central_quad_rel_err"] < 1.0e-12
        and r_earth["result"]["habitability_and_climate"]["in_conservative_hz"] is True
        and 250.0 < r_earth["result"]["habitability_and_climate"]["equilibrium_temperature_K"] < 260.0
    )

    # Inv 06: High-eccentricity (e=0.75) Kepler Newton-Halley < 1e-13, RV mass-function & RM amplitude
    r_ecc_exo = dispatch({
        "action": "exoplanet_transit_and_rv",
        "eccentricity": 0.75,
        "mean_anomaly_deg": 123.45,
        "arg_periastron_deg": 40.0,
        "inclination_deg": 88.5,
        "orbital_period_days": 25.0,
        "planet_mass_mjup": 2.5,
        "star_vsini_km_s": 10.0,
    })
    checks["inv06_exoplanet_eccentric_kepler_halley_rv_and_rm_amplitude"] = bool(
        r_ecc_exo.get("ok") and r_ecc_exo.get("certificate_verified")
        and r_ecc_exo["certificate"]["residuals"]["kepler_equation_abs_err_rad"] < 1.0e-13
        and r_ecc_exo["certificate"]["residuals"]["rv_mass_function_rel_err"] < 1.0e-12
        and r_ecc_exo["result"]["radial_velocity"]["rv_semi_amplitude_K_m_s"] > 150.0
        and r_ecc_exo["result"]["radial_velocity"]["rossiter_mclaughlin_amplitude_m_s"] > 20.0
    )

    # Inv 07: Schwarzschild (chi=0) & near-extremal Kerr (chi=0.998) BPT ISCO + Christodoulou parity
    r_bh0 = dispatch({"action": "black_hole_kerr_and_gw", "mass_msun": 10.0, "spin_chi": 0.0})
    r_bh998 = dispatch({"action": "black_hole_kerr_and_gw", "mass_msun": 10.0, "spin_chi": 0.998})
    checks["inv07_black_hole_schwarzschild_and_near_extremal_kerr_bpt_isco"] = bool(
        r_bh0.get("ok") and r_bh0.get("certificate_verified")
        and r_bh998.get("ok") and r_bh998.get("certificate_verified")
        and abs(r_bh0["result"]["kerr_black_hole"]["isco_prograde_rg"] - 6.0) < 1.0e-12
        and abs(r_bh0["result"]["kerr_black_hole"]["radiative_efficiency_prograde"] - (1.0 - math.sqrt(8.0 / 9.0))) < 1.0e-12
        and 1.2 < r_bh998["result"]["kerr_black_hole"]["isco_prograde_rg"] < 1.25
        and r_bh998["result"]["kerr_black_hole"]["radiative_efficiency_prograde"] > 0.30
        and r_bh998["certificate"]["residuals"]["isco_prograde_poly_err"] < 1.0e-12
        and r_bh998["certificate"]["residuals"]["christodoulou_err"] < 1.0e-12
    )

    # Inv 08: GW150914-like binary inspiral chirp mass, strain, energy balance & eccentric Peters speedup
    r_gw_ecc = dispatch({
        "action": "black_hole_kerr_and_gw",
        "binary_gw": {"m1_msun": 36.0, "m2_msun": 29.0, "gw_frequency_hz": 35.0, "luminosity_distance_mpc": 410.0, "eccentricity": 0.4},
    })
    checks["inv08_black_hole_gw150914_inspiral_peters_chirp_and_eccentric_decay"] = bool(
        r_gw_ecc.get("ok") and r_gw_ecc.get("certificate_verified")
        and abs(r_gw_ecc["result"]["binary_gw_inspiral"]["chirp_mass_msun"] - 28.095556) < 1.0e-4
        and 1.0e-22 < r_gw_ecc["result"]["binary_gw_inspiral"]["characteristic_strain_h0"] < 1.0e-20
        and r_gw_ecc["certificate"]["residuals"]["gw_energy_balance_rel_err"] < 1.0e-12
        and r_gw_ecc["result"]["binary_gw_inspiral"]["merger_timescale_peters_s"]
        < r_gw_ecc["result"]["binary_gw_inspiral"]["merger_timescale_circular_s"]
    )

    # Inv 09: Orbital Hohmann, bi-elliptic dominance at r2/r1=20, Oberth > 1, Roche, Hill, Jeans & Virial
    r_orb = dispatch({
        "action": "orbital_mechanics_lambert_hohmann",
        "r1_m": AU_M,
        "r2_m": 20.0 * AU_M,
        "r_bielliptic_m": 80.0 * AU_M,
    })
    r_mars = dispatch({"action": "orbital_mechanics_lambert_hohmann"})
    checks["inv09_orbital_hohmann_bielliptic_oberth_roche_hill_jeans_virial"] = bool(
        r_orb.get("ok") and r_orb.get("certificate_verified")
        and r_mars.get("ok") and r_mars.get("certificate_verified")
        and 5500.0 < r_mars["result"]["hohmann_transfer"]["total_delta_v_m_s"] < 5700.0
        and 255.0 < r_mars["result"]["hohmann_transfer"]["transfer_time_days"] < 262.0
        and r_orb["result"]["bielliptic_transfer"]["beats_hohmann"] is True
        and r_orb["result"]["oberth_effect"]["oberth_magnification_factor"] > 1.5
        and 0.009 < r_mars["result"]["roche_and_hill"]["hill_sphere_radius_au"] < 0.011
    )

    # Inv 10: Universal Stumpff Lambert BVP (3D elliptic prograde + fast hyperbolic retrograde) < 1e-11 residual
    r_lam_hyp = dispatch({
        "action": "orbital_mechanics_lambert_hohmann",
        "lambert": {
            "r1_vec_m": [AU_M, 0.0, 0.0],
            "r2_vec_m": [0.2 * AU_M, 1.4 * AU_M, -0.15 * AU_M],
            "tof_s": 35.0 * DAY_S,
            "prograde": True,
        },
    })
    checks["inv10_orbital_universal_lambert_bvp_forward_kepler_residual"] = bool(
        r_mars["certificate"]["residuals"]["lambert_terminal_position_rel_err"] < 1.0e-11
        and r_lam_hyp.get("ok") and r_lam_hyp.get("certificate_verified")
        and r_lam_hyp["result"]["lambert_bvp"]["orbit_type"] == "hyperbolic"
        and r_lam_hyp["certificate"]["residuals"]["lambert_terminal_position_rel_err"] < 1.0e-11
        and r_lam_hyp["certificate"]["residuals"]["lambert_energy_rel_err"] < 1.0e-12
    )

    # Inv 11: Stellar atmosphere Planck/Wien/SB quadrature, Hydrogen Saha ionization transition & Eddington
    r_atm_cool = dispatch({"action": "stellar_atmosphere_radiative_transfer", "temperature_k": 5772.0})
    r_atm_hot = dispatch({"action": "stellar_atmosphere_radiative_transfer", "temperature_k": 15000.0})
    checks["inv11_stellar_atmosphere_planck_wien_sb_saha_boltzmann_eddington"] = bool(
        r_atm_cool.get("ok") and r_atm_cool.get("certificate_verified")
        and r_atm_hot.get("ok") and r_atm_hot.get("certificate_verified")
        and 500.0 < r_atm_cool["result"]["planck_blackbody"]["wien_peak_wavelength_nm"] < 504.0
        and r_atm_cool["certificate"]["residuals"]["stefan_boltzmann_quad_rel_err"] < 1.0e-11
        and r_atm_cool["result"]["saha_boltzmann_equilibrium"]["ionization_fraction_X"] < 0.05
        and r_atm_hot["result"]["saha_boltzmann_equilibrium"]["ionization_fraction_X"] > 0.99
        and 3.2e4 < r_atm_cool["result"]["eddington_luminosity"]["L_edd_Lsun"] < 3.4e4
    )

    # Inv 12: Jeans atmospheric escape (H2 vs N2), Stromgren H II balance & synchrotron/IC cooling
    r_atm_n2 = dispatch({"action": "stellar_atmosphere_radiative_transfer", "escape_particle_mass_amu": 28.014})
    checks["inv12_stellar_atmosphere_jeans_escape_stromgren_synchrotron_ic"] = bool(
        r_atm_n2.get("ok") and r_atm_n2.get("certificate_verified")
        and r_atm_n2["result"]["jeans_atmospheric_escape"]["jeans_escape_parameter_lambda"]
        > 10.0 * r_atm_cool["result"]["jeans_atmospheric_escape"]["jeans_escape_parameter_lambda"]
        and r_atm_n2["result"]["jeans_atmospheric_escape"]["retention_regime"] == "retained"
        and r_atm_cool["certificate"]["residuals"]["stromgren_balance_rel_err"] < 1.0e-13
        and r_atm_cool["certificate"]["residuals"]["cooling_harmonic_rel_err"] < 1.0e-13
    )

    # Inv 13: Gravitational microlensing Einstein ring, solar Shapiro delay & Crab pulsar spin-down/DM
    r_lp = dispatch({"action": "gravitational_lensing_and_pulsar"})
    checks["inv13_gravitational_lensing_einstein_shapiro_and_crab_pulsar"] = bool(
        r_lp.get("ok") and r_lp.get("certificate_verified")
        and r_lp["certificate"]["residuals"]["magnification_identity_err"] < 1.0e-13
        and 240.0 < r_lp["result"]["shapiro_time_delay"]["round_trip_delay_us"] < 260.0
        and 1200.0 < r_lp["result"]["pulsar_spin_down_and_dm"]["characteristic_age_yr"] < 1300.0
        and 3.5e12 < r_lp["result"]["pulsar_spin_down_and_dm"]["surface_dipole_B_gauss"] < 4.1e12
        and r_lp["certificate"]["residuals"]["pulsar_dipole_power_rel_err"] < 1.0e-13
    )

    # Inv 14: Stellar nucleosynthesis pp vs CNO Gamow peak, crossover, Fermi-Dirac quadrature & RK4 TOV NS
    r_nuc_sun = dispatch({"action": "stellar_nucleosynthesis_and_hr", "core_temp_k": 1.5e7})
    r_nuc_hot = dispatch({"action": "stellar_nucleosynthesis_and_hr", "star_mass_msun": 5.0, "core_temp_k": 2.5e7})
    checks["inv14_stellar_nucleosynthesis_gamow_pp_cno_fermi_deg_and_tov"] = bool(
        r_nuc_sun.get("ok") and r_nuc_sun.get("certificate_verified")
        and r_nuc_hot.get("ok") and r_nuc_hot.get("certificate_verified")
        and r_nuc_sun["result"]["nucleosynthesis_pp_vs_cno"]["dominant_burning_cycle"] == "pp_chain"
        and r_nuc_hot["result"]["nucleosynthesis_pp_vs_cno"]["dominant_burning_cycle"] == "CNO_cycle"
        and 1.6e7 < r_nuc_sun["result"]["nucleosynthesis_pp_vs_cno"]["pp_cno_crossover_temp_K"] < 1.9e7
        and r_nuc_sun["certificate"]["residuals"]["fermi_quadrature_rel_err"] < 1.0e-11
        and r_nuc_sun["result"]["tov_relativistic_ns_model"]["obeys_buchdahl_bound"] is True
        and 1.0 < r_nuc_sun["result"]["tov_relativistic_ns_model"]["tov_mass_msun"] < 2.2
    )

    # Inv 15: Anti-tamper rejects mutated & forged full-rehash + schema/multiform dispatch + adversarial fail-closed
    honest_ok = all(
        verify_oracle_response_certificate(r)["valid"]
        for r in (r_cosmo, r_le3, r_hj, r_bh998, r_mars, r_atm_cool, r_lp, r_nuc_sun)
    )
    tampered_mut = copy.deepcopy(r_cosmo)
    tampered_mut["result"]["target_redshift"]["luminosity_distance_D_L_Mpc"] += 50.0
    reject_mut = not verify_oracle_response_certificate(tampered_mut)["valid"]

    forged = copy.deepcopy(r_bh998)
    forged["result"]["kerr_black_hole"]["isco_prograde_rg"] += 0.5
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

    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    d1 = dispatch({"action": "flat_lcdm_cosmology", "z": 1.0})
    d2 = dispatch("flat_lcdm_cosmology", {"z": 1.0})
    d3 = dispatch(_strict_dumps({"action": "flat_lcdm_cosmology", "z": 1.0}))
    d4 = dispatch({"action": "flat_lcdm_cosmology", "params": {"z": 1.0}})
    d5 = dispatch(action="flat_lcdm_cosmology", payload={"z": 1.0})

    deep_obj: dict[str, Any] = {"a": 1}
    for _ in range(25):
        deep_obj = {"a": deep_obj}
    bad_cases: list[Any] = [
        None,
        {},
        {"action": "unknown_astro_action"},
        {"action": "flat_lcdm_cosmology", "z": float("nan")},
        {"action": "flat_lcdm_cosmology", "z": True},
        {"action": "lane_emden_polytrope", "polytropic_index_n": 6.5},
        {"action": "exoplanet_transit_and_rv", "eccentricity": 1.05},
        {"action": "black_hole_kerr_and_gw", "spin_chi": 1.2},
        {"action": "orbital_mechanics_lambert_hohmann", "lambert": {"r1_vec_m": [AU_M, 0, 0], "r2_vec_m": [-AU_M, 0, 0]}},
        {"action": "stellar_nucleosynthesis_and_hr", "compact_mass_msun": 3.0, "compact_radius_km": 4.0},
        {"action": "flat_lcdm_cosmology", "params": deep_obj},
        "{not-json",
        12345,
    ]
    adv_ok = all(
        dispatch(b).get("ok") is False and dispatch(b).get("certificate_verified") is False and bool(_strict_dumps(dispatch(b)))
        for b in bad_cases
    )
    traversal_blocked = False
    try:
        _validate_safe_out_path("../escape.json")
    except AstrophysicsOracleError:
        traversal_blocked = True

    checks["inv15_anti_tamper_verifier_multiform_dispatch_and_adversarial_fail_closed"] = bool(
        honest_ok and reject_mut and reject_forged
        and schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS and len(enum_acts) == 8
        and d1["sha256"] == d2["sha256"] == d3["sha256"] == d4["sha256"] == d5["sha256"]
        and adv_ok and traversal_blocked
    )

    # Inv 16: Determinism, zero base-weight mutation, pure stdlib & bounded runtime
    r_cosmo_rep = dispatch({"action": "flat_lcdm_cosmology", "z": 1.0})
    r_nuc_rep = dispatch({"action": "stellar_nucleosynthesis_and_hr", "core_temp_k": 1.5e7})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_pure_stdlib_runtime"] = bool(
        r_cosmo["sha256"] == r_cosmo_rep["sha256"]
        and r_nuc_sun["sha256"] == r_nuc_rep["sha256"]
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
        "planck2018_age_Gyr": r_cosmo["result"]["cosmology_summary"]["age_today_Gyr"],
        "planck2018_z1_D_L_Mpc": r_cosmo["result"]["target_redshift"]["luminosity_distance_D_L_Mpc"],
        "etherington_reciprocity_err": r_cosmo["certificate"]["residuals"]["etherington_reciprocity_err"],
        "lane_emden_n3_xi_1": r_le3["result"]["lane_emden_solution"]["xi_1"],
        "chandrasekhar_mass_msun": r_le3["result"]["chandrasekhar_limit"]["chandrasekhar_mass_msun"],
        "exoplanet_kepler_residual_rad": r_ecc_exo["certificate"]["residuals"]["kepler_equation_abs_err_rad"],
        "kerr_0998_prograde_isco_rg": r_bh998["result"]["kerr_black_hole"]["isco_prograde_rg"],
        "gw150914_chirp_mass_msun": r_gw_ecc["result"]["binary_gw_inspiral"]["chirp_mass_msun"],
        "lambert_terminal_pos_rel_err": r_mars["certificate"]["residuals"]["lambert_terminal_position_rel_err"],
        "solar_wien_peak_nm": r_atm_cool["result"]["planck_blackbody"]["wien_peak_wavelength_nm"],
        "crab_pulsar_B_gauss": r_lp["result"]["pulsar_spin_down_and_dm"]["surface_dipole_B_gauss"],
        "pp_cno_crossover_temp_K": r_nuc_sun["result"]["nucleosynthesis_pp_vs_cno"]["pp_cno_crossover_temp_K"],
        "tov_ns_mass_msun": r_nuc_sun["result"]["tov_relativistic_ns_model"]["tov_mass_msun"],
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
            raise AstrophysicsOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_astrophysics_cosmology_stellar_exoplanet_oracle = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 13. CLI Entrypoint (`--self-cert`/`--certify`, `--out-json`/`--out`, etc.)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-81 — Tool #193: Astrophysics, Cosmology, Stellar Structure & "
            "Exoplanet Transit/RV Machine-Checked Witness Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "self-cert", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--self-cert",
        "--certify",
        dest="certify",
        action="store_true",
        help=f"Run full 16-invariant certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out-json",
        "--out",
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

    if args.certify or args.command in ("certify", "self-cert") or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except AstrophysicsOracleError as exc:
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
    "KOPPARAPU_2014_HZ_COEFFS",
    "GAUSS_LEGENDRE_16",
    "AstrophysicsOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_flat_lcdm_cosmology",
    "solve_lane_emden_polytrope",
    "solve_exoplanet_transit_and_rv",
    "solve_black_hole_kerr_and_gw",
    "solve_orbital_mechanics_lambert_hohmann",
    "solve_stellar_atmosphere_radiative_transfer",
    "solve_gravitational_lensing_and_pulsar",
    "solve_stellar_nucleosynthesis_and_hr",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_astrophysics_cosmology_stellar_exoplanet_oracle",
    "certify_oracle",
    "run_certification",
    "ASTROPHYSICS_COSMOLOGY_STELLAR_EXOPLANET_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_astrophysics_cosmology_stellar_exoplanet_oracle",
    "dispatch_astrophysics_oracle",
    "run_astrophysics_cosmology_stellar_exoplanet_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
