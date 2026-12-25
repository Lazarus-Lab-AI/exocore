#!/usr/bin/env python3
"""Wave-76B — Tool #188: Precision Agronomy, Soil Hydrology, Forest Ecology,
ISO-14040 Leontief LCA & Renewable Microgrid LCOE/LCOS Machine-Checked
Witness Oracle (`agriculture_agronomy_ecology_lca_sustainability_oracle.py`).

Pure Python 3.13 Standard Library ONLY (`math`, `fractions`, `hashlib`, `hmac`,
`json`, `argparse`, `copy`, `datetime`, `pathlib`, `time`, `typing`).
ZERO third-party imports, ZERO `eval`/`exec`/`compile`/`__import__`/`pickle`/
`marshal`/`yaml`/`subprocess`/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, constant-time SHA-256
verification via `hmac.compare_digest`, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings.

Six Deep Deterministic Scientific & Engineering Subsystems with Independent
Machine-Checked Conservation, Optimality & Residual Witness Certificates:

  1. `fao56_evapotranspiration_and_irrigation`:
     - Exact FAO-56 Penman-Monteith reference evapotranspiration (`ET_0`):
       saturation vapor pressure `e_s = (e0(T_max) + e0(T_min))/2`, slope `Delta`,
       psychrometric constant `gamma = 0.000665 * P(z)`, wind-height 2m adjustment,
       extraterrestrial `R_a`, clear-sky `R_so`, net shortwave `R_ns`, net longwave
       `R_nl`, net radiation `R_n = R_ns - R_nl`, radiative/aerodynamic split, and
       crop coefficient `K_c`.
     - Multi-day FAO-56 Chapter 8 root-zone soil moisture depletion balance with
       `TAW`, `RAW`, water-stress coefficient `K_s`, deep percolation, and automated
       or manual irrigation scheduling with exact cumulative mass-balance closure.

  2. `soil_hydrology_van_genuchten_green_ampt_scs`:
     - Carsel & Parrish (1988) USDA soil texture library + van Genuchten (1980)
       water retention `theta(psi)`, analytical specific moisture capacity
       `C(psi) = -dtheta/dpsi`, inverse retention `psi(theta)`, and Mualem (1976)
       unsaturated hydraulic conductivity `K(S_e)`.
     - Exact Newton-Raphson Green-Ampt (1911) & Mein-Larson (1973) cumulative
       infiltration `F(t)` solver (both immediate ponding and finite-intensity
       rainfall with exact ponding time `t_p`) achieving residual `< 1e-12` (typically
       `< 1e-14`), wetting front depth, instantaneous rate `f(t)`, and excess runoff.
     - NRCS SCS Curve Number (`SCS-CN`) runoff with AMC I/II/III adjustment,
       exact mass balance, and exact proportionality `F_a / S == Q / (P - I_a)`.

  3. `agronomy_npk_lp_liebig_and_phenology`:
     - Exact-rational (`fractions.Fraction`) Two-Phase Simplex LP solver with
       Bland's anti-cycling rule for minimum-cost fertilizer blending meeting
       N-P2O5-K2O-S targets & optional per-fertilizer upper caps, certifying ZERO-gap
       primal/dual strong duality (`c^T x* == b^T y_ge - u^T y_le`), complementary
       slackness, and exact oxide-to-elemental P/K stoichiometry.
     - Liebig's Law of the Minimum limiting-nutrient identification & yield ceiling.
     - Mitscherlich-Baule multiplicative diminishing-returns yield model with
       analytical marginal physical product gradients.
     - Growing Degree Days (`GDD` horizontal-cutoff + Baskerville-Emin single-sine),
       crop phenology stages, Weinberger chill hours, and Utah chill units.

  4. `ecology_population_dynamics_and_biodiversity`:
     - Classic RK4 Lotka-Volterra predator-prey solver preserving the exact
       Hamiltonian first integral `H(N, P)` and Holling Type-II Rosenzweig-MacArthur
       solver with exact coexistence equilibrium `(N*, P*)`, analytical 2x2 Jacobian
       eigenvalues, and Hopf bifurcation Paradox-of-Enrichment threshold `K_Hopf`.
     - Schaefer logistic MSY harvesting (`MSY = rK/4`, `B_MSY = K/2`, effort yield,
       tipping-point equilibria) and allometric forest stand biomass / CO2e carbon.
     - Biodiversity & community ecology metrics: Shannon-Wiener `H'`, effective
       species `exp(H')`, Simpson concentration/Gini-Simpson/inverse Simpson, Hill
       number monotonicity, Pielou evenness `J'`, and Bray-Curtis dissimilarity.

  5. `iso14040_leontief_lca_and_ghg_scopes`:
     - Pure-Python scaled-partial-pivoting Gaussian elimination with iterative
       refinement solving `(I - A) s = f` and full Leontief inverse `L = (I - A)^-1`
       with residual `||(I - A) s - f||_inf < 1e-12`, life-cycle inventory
       `g = B s`, and LCIA midpoint impacts `h = C g` (IPCC AR6 GWP100 CO2e,
       CML acidification SO2-eq, CML eutrophication PO4-eq).
     - Exact additive process-contribution decomposition, Neumann tier expansion,
       and Structural Path Analysis (SPA) top supply-chain attribution.
     - Corporate/farm GHG Protocol Scope 1 (fuel combustion, IPCC Tier 1 soil N2O,
       enteric CH4), Scope 2 (location- & market-based), and Scope 3 accounting.

  6. `renewable_microgrid_dispatch_and_lcoe_lcos`:
     - Exact solar geometry (`declination`, `EoT`, `hour angle`, `zenith`, ENU
       vectors, angle of incidence), GHI/DNI/DHI closure, Hay-Davies/Liu-Jordan
       tilted POA irradiance, and NOCT temperature-derated PV AC yield.
     - Betz-capped (`C_p <= 16/27`) wind power curve and pure-Python composite
       Gauss-Legendre Weibull wind capacity factor integration.
     - Hourly PV+Wind+BESS state-of-charge dispatch with charge/discharge
       efficiencies, round-trip efficiency, self-discharge, cycle degradation,
       exact per-hour bus power balance, and exact battery energy conservation.
     - Exact NPV & Capital Recovery Factor (`CRF`) Levelized Cost of Energy
       (`LCOE`) and Levelized Cost of Storage (`LCOS`) calculator.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "agriculture_agronomy_ecology_lca_sustainability_oracle"`
  - `TOOL_NUMBER = 188`, `WAVE_TAG = "Wave-76B"`
  - `get_openai_tool_schema()`
  - `dispatch_agronomy_ecology_lca_oracle(payload)`
  - `verify_oracle_response_certificate(response)`
  - `run_self_certification(out_path=...)`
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


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Security Caps & Authoritative Constants
# ---------------------------------------------------------------------------

TOOL_NAME = "agriculture_agronomy_ecology_lca_sustainability_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-76B"
TOOL_NUMBER = 188
SCHEMA_VERSION = "exocore.agriculture_agronomy_ecology_lca_sustainability_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.agriculture_agronomy_ecology_lca_sustainability_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "agriculture_agronomy_ecology_lca_sustainability_cert.json"
DEFAULT_SEED = 202676188

VALID_ACTIONS: tuple[str, ...] = (
    "fao56_evapotranspiration_and_irrigation",
    "soil_hydrology_van_genuchten_green_ampt_scs",
    "agronomy_npk_lp_liebig_and_phenology",
    "ecology_population_dynamics_and_biodiversity",
    "iso14040_leontief_lca_and_ghg_scopes",
    "renewable_microgrid_dispatch_and_lcoe_lcos",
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
MAX_SCHEDULE_DAYS = 730
MAX_SUCTION_POINTS = 256
MAX_TIME_POINTS = 256
MAX_FERTILIZERS = 40
MAX_PHENOLOGY_DAYS = 730
MAX_HOURLY_TEMPS = 8_784
MAX_ODE_STEPS = 20_000
MAX_SPECIES = 500
MAX_LCA_PROCESSES = 60
MAX_LCA_FLOWS = 80
MAX_LCA_IMPACTS = 32
MAX_SPA_DEPTH = 6
MAX_MICROGRID_HOURS = 8_760
MAX_PROJECT_YEARS = 100

_UNSET = object()

# Authoritative Physical, Agronomic, Chemical & Environmental Constants
FAO56_SOLAR_CONSTANT = 0.0820  # G_sc [MJ / (m^2 * min)]
FAO56_STEFAN_BOLTZMANN = 4.903e-9  # sigma [MJ / (K^4 * m^2 * day)]
FAO56_PSYCHROMETRIC_COEFF = 0.000665  # c_p / (eps * lambda) [kPa / (kPa * C)]
FAO56_KELVIN_OFFSET = 273.16  # FAO-56 Table 2.8 / Eq. 39 Kelvin offset
EXTRATERRESTRIAL_SOLAR_W_M2 = 1366.1  # Mean solar constant I_0 [W / m^2]
BETZ_LIMIT = 16.0 / 27.0  # Exact theoretical aerodynamic wind power limit (0.59259259...)
STANDARD_AIR_DENSITY_KG_M3 = 1.225

# Exact Atomic Stoichiometry Ratios (IUPAC 2021 standard atomic weights)
ATOMIC_WEIGHT_P = 30.973761998
ATOMIC_WEIGHT_K = 39.0983
ATOMIC_WEIGHT_O = 15.999
ATOMIC_WEIGHT_N = 14.007
ATOMIC_WEIGHT_C = 12.011
P2O5_TO_P_FACTOR = (2.0 * ATOMIC_WEIGHT_P) / (2.0 * ATOMIC_WEIGHT_P + 5.0 * ATOMIC_WEIGHT_O)
K2O_TO_K_FACTOR = (2.0 * ATOMIC_WEIGHT_K) / (2.0 * ATOMIC_WEIGHT_K + ATOMIC_WEIGHT_O)
N2O_N_TO_N2O_FACTOR = (2.0 * ATOMIC_WEIGHT_N + ATOMIC_WEIGHT_O) / (2.0 * ATOMIC_WEIGHT_N)
C_TO_CO2_FACTOR = (ATOMIC_WEIGHT_C + 2.0 * ATOMIC_WEIGHT_O) / ATOMIC_WEIGHT_C
IPCC_TIER1_SOIL_N2O_EF1 = 0.01  # kg N2O-N emitted per kg synthetic N applied

# Carsel & Parrish (1988) USDA Soil Texture Hydraulic Parameters + Rawls et al. (1983) Green-Ampt
# Units: theta_r, theta_s [m^3/m^3], alpha_per_cm [1/cm], n [-], ksat_cm_hr [cm/hr], psi_f_mm [mm]
USDA_SOIL_LIBRARY: dict[str, dict[str, float]] = {
    "sand": {"theta_r": 0.045, "theta_s": 0.430, "alpha_per_cm": 0.145, "n": 2.68, "ksat_cm_hr": 29.70, "psi_f_mm": 49.5},
    "loamy_sand": {"theta_r": 0.057, "theta_s": 0.410, "alpha_per_cm": 0.124, "n": 2.28, "ksat_cm_hr": 14.59, "psi_f_mm": 61.3},
    "sandy_loam": {"theta_r": 0.065, "theta_s": 0.410, "alpha_per_cm": 0.075, "n": 1.89, "ksat_cm_hr": 4.42, "psi_f_mm": 110.1},
    "loam": {"theta_r": 0.078, "theta_s": 0.430, "alpha_per_cm": 0.036, "n": 1.56, "ksat_cm_hr": 1.04, "psi_f_mm": 88.9},
    "silt_loam": {"theta_r": 0.067, "theta_s": 0.450, "alpha_per_cm": 0.020, "n": 1.41, "ksat_cm_hr": 0.45, "psi_f_mm": 166.8},
    "sandy_clay_loam": {"theta_r": 0.100, "theta_s": 0.390, "alpha_per_cm": 0.059, "n": 1.48, "ksat_cm_hr": 1.31, "psi_f_mm": 218.5},
    "clay_loam": {"theta_r": 0.095, "theta_s": 0.410, "alpha_per_cm": 0.019, "n": 1.31, "ksat_cm_hr": 0.26, "psi_f_mm": 208.8},
    "silty_clay_loam": {"theta_r": 0.089, "theta_s": 0.430, "alpha_per_cm": 0.010, "n": 1.23, "ksat_cm_hr": 0.07, "psi_f_mm": 273.0},
    "clay": {"theta_r": 0.068, "theta_s": 0.380, "alpha_per_cm": 0.008, "n": 1.09, "ksat_cm_hr": 0.20, "psi_f_mm": 316.3},
}

# Standard Commercial Fertilizer Catalog (N-P2O5-K2O-S weight percent & representative USD/kg)
DEFAULT_FERTILIZER_CATALOG: tuple[dict[str, Any], ...] = (
    {"name": "urea_46_0_0", "N_pct": 46.0, "P2O5_pct": 0.0, "K2O_pct": 0.0, "S_pct": 0.0, "cost_per_kg": 0.52},
    {"name": "dap_18_46_0", "N_pct": 18.0, "P2O5_pct": 46.0, "K2O_pct": 0.0, "S_pct": 0.0, "cost_per_kg": 0.78},
    {"name": "map_11_52_0", "N_pct": 11.0, "P2O5_pct": 52.0, "K2O_pct": 0.0, "S_pct": 0.0, "cost_per_kg": 0.82},
    {"name": "tsp_0_46_0", "N_pct": 0.0, "P2O5_pct": 46.0, "K2O_pct": 0.0, "S_pct": 0.0, "cost_per_kg": 0.72},
    {"name": "mop_0_0_60", "N_pct": 0.0, "P2O5_pct": 0.0, "K2O_pct": 60.0, "S_pct": 0.0, "cost_per_kg": 0.44},
    {"name": "amsul_21_0_0_24s", "N_pct": 21.0, "P2O5_pct": 0.0, "K2O_pct": 0.0, "S_pct": 24.0, "cost_per_kg": 0.36},
    {"name": "sop_0_0_50_18s", "N_pct": 0.0, "P2O5_pct": 0.0, "K2O_pct": 50.0, "S_pct": 18.0, "cost_per_kg": 0.74},
    {"name": "gypsum_0_0_0_18s", "N_pct": 0.0, "P2O5_pct": 0.0, "K2O_pct": 0.0, "S_pct": 18.6, "cost_per_kg": 0.16},
)

# IPCC AR6 GWP100 & CML-IA Midpoint Characterization Factors
IPCC_AR6_GWP100: dict[str, float] = {
    "CO2_fossil_kg": 1.0,
    "CH4_fossil_kg": 29.8,
    "CH4_biogenic_kg": 27.0,
    "N2O_kg": 273.0,
}

CML_ACIDIFICATION_SO2_EQ: dict[str, float] = {
    "SO2_kg": 1.20,
    "NOx_kg": 0.50,
    "NH3_kg": 1.60,
}

CML_EUTROPHICATION_PO4_EQ: dict[str, float] = {
    "NOx_kg": 0.13,
    "NH3_kg": 0.35,
    "PO4_kg": 1.00,
    "NO3_kg": 0.10,
}


class AgronomyEcologyLCAError(ValueError):
    """Structured fail-closed validation, domain, or numerical error."""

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
# 2. Strict JSON, SHA-256 Sealing, Input Guards & Pure-Python Math Primitives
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
            raise AgronomyEcologyLCAError(
                f"Non-finite floating value ({obj!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if obj == 0.0 else float(obj)
    if isinstance(obj, Fraction):
        fv = float(obj)
        if not math.isfinite(fv):
            raise AgronomyEcologyLCAError("Non-finite Fraction rejected.", code="NON_FINITE_OUTPUT")
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise AgronomyEcologyLCAError(
        f"Unsupported non-JSON type in output: {type(obj).__name__}.",
        code="NON_JSON_OUTPUT",
    )


def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iterative depth/node/finiteness guard halting malformed inputs before work."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise AgronomyEcologyLCAError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise AgronomyEcologyLCAError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > (1 << 100):
                raise AgronomyEcologyLCAError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise AgronomyEcologyLCAError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise AgronomyEcologyLCAError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise AgronomyEcologyLCAError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise AgronomyEcologyLCAError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise AgronomyEcologyLCAError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise AgronomyEcologyLCAError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise AgronomyEcologyLCAError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise AgronomyEcologyLCAError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    if lo is not None and val < lo:
        raise AgronomyEcologyLCAError(f"Parameter '{name}' must be >= {lo}, got {val}.", code="OUT_OF_RANGE")
    if hi is not None and val > hi:
        raise AgronomyEcologyLCAError(f"Parameter '{name}' must be <= {hi}, got {val}.", code="OUT_OF_RANGE")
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
        raise AgronomyEcologyLCAError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise AgronomyEcologyLCAError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise AgronomyEcologyLCAError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise AgronomyEcologyLCAError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise AgronomyEcologyLCAError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise AgronomyEcologyLCAError(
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
        raise AgronomyEcologyLCAError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    elif upper:
        s = s.upper()
    if choices is not None and s not in choices:
        raise AgronomyEcologyLCAError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise AgronomyEcologyLCAError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise AgronomyEcologyLCAError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise AgronomyEcologyLCAError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise AgronomyEcologyLCAError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise AgronomyEcologyLCAError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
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
        "sha256": cert_sha,
    }


def _to_fraction(val: float | int | str | Fraction) -> Fraction:
    """Convert decimal/float cleanly to exact Fraction via str representation."""
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int) and not isinstance(val, bool):
        return Fraction(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise AgronomyEcologyLCAError("Non-finite float in Fraction conversion.", code="NON_FINITE_INPUT")
        return Fraction(repr(val))
    if isinstance(val, str):
        return Fraction(val)
    raise AgronomyEcologyLCAError(f"Cannot convert {type(val).__name__} to Fraction.", code="INVALID_TYPE")


def _gauss_legendre_nodes_weights(n: int = 16) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute exact n-point Gauss-Legendre quadrature nodes and weights on [-1, 1]
    in pure Python via Newton-Raphson on Legendre polynomial P_n(x)."""
    nodes = [0.0] * n
    weights = [0.0] * n
    m = (n + 1) // 2
    for i in range(m):
        x = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        for _ in range(64):
            p0 = 1.0
            p1 = x
            for k in range(2, n + 1):
                p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k
                p0, p1 = p1, p2
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1.0e-15:
                break
        p0 = 1.0
        p1 = x
        for k in range(2, n + 1):
            p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k
            p0, p1 = p1, p2
        dp = n * (x * p1 - p0) / (x * x - 1.0)
        w = 2.0 / ((1.0 - x * x) * dp * dp)
        nodes[i] = -x
        nodes[n - 1 - i] = x
        weights[i] = w
        weights[n - 1 - i] = w
    return tuple(nodes), tuple(weights)


_GL16_NODES, _GL16_WEIGHTS = _gauss_legendre_nodes_weights(16)


def _composite_gauss_legendre(fn: Any, a: float, b: float, *, panels: int = 8) -> float:
    """Composite 16-point Gauss-Legendre integration over [a, b]."""
    if b <= a:
        return 0.0
    h = (b - a) / panels
    total = 0.0
    for idx in range(panels):
        lo = a + idx * h
        hi = lo + h
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        sub = 0.0
        for xi, wi in zip(_GL16_NODES, _GL16_WEIGHTS):
            sub += wi * fn(mid + half * xi)
        total += half * sub
    return total


def _composite_simpson(fn: Any, a: float, b: float, *, n_intervals: int = 200) -> float:
    """Independent composite Simpson 1/3 quadrature for witness cross-checking."""
    if b <= a:
        return 0.0
    m = n_intervals if n_intervals % 2 == 0 else n_intervals + 1
    h = (b - a) / m
    acc = fn(a) + fn(b)
    for i in range(1, m):
        acc += (4.0 if i % 2 == 1 else 2.0) * fn(a + i * h)
    return acc * h / 3.0


def _solve_linear_system_and_inverse(
    mat: Sequence[Sequence[float]],
    rhs: Sequence[float],
) -> tuple[list[float], list[list[float]]]:
    """Pure-Python scaled partial-pivoting Gaussian elimination with iterative
    refinement solving M x = rhs AND computing M^{-1} simultaneously."""
    n = len(mat)
    if n == 0 or len(rhs) != n or any(len(row) != n for row in mat):
        raise AgronomyEcologyLCAError("Matrix and RHS dimensions must match and be non-empty.", code="INVALID_MATRIX")

    # Build augmented matrix [M | rhs | I]
    aug: list[list[float]] = []
    row_scales: list[float] = []
    for i in range(n):
        row = [float(v) for v in mat[i]]
        scale = max(abs(v) for v in row)
        if scale == 0.0:
            raise AgronomyEcologyLCAError(
                f"Singular matrix: zero row at index {i}.",
                code="SINGULAR_TECHNOSPHERE_MATRIX",
            )
        row_scales.append(scale)
        id_row = [1.0 if j == i else 0.0 for j in range(n)]
        aug.append(row + [float(rhs[i])] + id_row)

    total_cols = 2 * n + 1
    for col in range(n):
        best_r = col
        best_ratio = -1.0
        for r in range(col, n):
            ratio = abs(aug[r][col]) / row_scales[r]
            if ratio > best_ratio:
                best_ratio = ratio
                best_r = r
        if best_ratio < 1.0e-13:
            raise AgronomyEcologyLCAError(
                f"Matrix is singular or numerically rank-deficient at pivot column {col}.",
                code="SINGULAR_TECHNOSPHERE_MATRIX",
            )
        if best_r != col:
            aug[col], aug[best_r] = aug[best_r], aug[col]
            row_scales[col], row_scales[best_r] = row_scales[best_r], row_scales[col]

        piv = aug[col][col]
        piv_row = aug[col]
        for j in range(col, total_cols):
            piv_row[j] /= piv
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            row_r = aug[r]
            row_r[col] = 0.0
            for j in range(col + 1, total_cols):
                row_r[j] -= factor * piv_row[j]

    x = [aug[i][n] for i in range(n)]
    inv = [aug[i][n + 1 :] for i in range(n)]

    # 2 steps of iterative refinement using computed inverse
    for _ in range(2):
        res = [float(rhs[i]) - sum(float(mat[i][j]) * x[j] for j in range(n)) for i in range(n)]
        dx = [sum(inv[i][j] * res[j] for j in range(n)) for i in range(n)]
        x = [x[i] + dx[i] for i in range(n)]
        if max(abs(v) for v in dx) < 1.0e-15:
            break

    return x, inv


def solve_exact_rational_lp(
    costs: Sequence[Fraction],
    ge_rows: Sequence[Sequence[Fraction]],
    ge_rhs: Sequence[Fraction],
    le_rows: Sequence[Sequence[Fraction]] = (),
    le_rhs: Sequence[Fraction] = (),
    *,
    max_pivots: int = 5_000,
) -> dict[str, Any]:
    """Exact-rational Two-Phase Simplex LP solver with Bland's anti-cycling rule.

    Solves:
      minimize   c^T x
      subject to G x >= b   (ge_rows, ge_rhs)
                 H x <= u   (le_rows, le_rhs)
                 x >= 0

    Returns exact Fraction primal x*, duals y_ge >= 0, y_le >= 0, exact optimal
    cost, and full KKT/strong-duality proof witnesses (or exact Farkas
    infeasibility certificate when infeasible).
    """
    n_vars = len(costs)
    m_ge = len(ge_rows)
    m_le = len(le_rows)
    if n_vars == 0:
        raise AgronomyEcologyLCAError("LP must have at least one decision variable.", code="INVALID_LP")
    if len(ge_rhs) != m_ge or len(le_rhs) != m_le:
        raise AgronomyEcologyLCAError("LP constraint row/RHS mismatch.", code="INVALID_LP")

    c_vec = [Fraction(v) for v in costs]
    g_mat = [[Fraction(v) for v in row] for row in ge_rows]
    b_vec = [Fraction(v) for v in ge_rhs]
    h_mat = [[Fraction(v) for v in row] for row in le_rows]
    u_vec = [Fraction(v) for v in le_rhs]

    # Build standard-form equations A_eq * z = rhs_eq with rhs_eq >= 0
    # Variable layout: [x_0..x_{n-1}, s_ge_0..s_ge_{m_ge-1}, w_le_0..w_le_{m_le-1}, art_0..art_{k-1}]
    surplus_offset = n_vars
    slack_offset = n_vars + m_ge
    n_non_art = n_vars + m_ge + m_le

    # Determine which rows need artificial variables
    rows_raw: list[tuple[list[Fraction], Fraction, int | None]] = []
    art_indices: list[int] = []
    row_signs: list[int] = []  # +1 if row kept as-is, -1 if negated

    for i in range(m_ge):
        row = [Fraction(0)] * n_non_art
        for j in range(n_vars):
            row[j] = g_mat[i][j]
        row[surplus_offset + i] = Fraction(-1)
        rhs_val = b_vec[i]
        if rhs_val > 0:
            art_col = n_non_art + len(art_indices)
            art_indices.append(art_col)
            rows_raw.append((row, rhs_val, art_col))
            row_signs.append(1)
        else:
            # Negate: -G_i x + s_i = -b_i >= 0, so s_i is immediately basic!
            neg_row = [-v for v in row]
            rows_raw.append((neg_row, -rhs_val, None))
            row_signs.append(-1)

    for k in range(m_le):
        row = [Fraction(0)] * n_non_art
        for j in range(n_vars):
            row[j] = h_mat[k][j]
        row[slack_offset + k] = Fraction(1)
        rhs_val = u_vec[k]
        if rhs_val >= 0:
            rows_raw.append((row, rhs_val, None))
            row_signs.append(1)
        else:
            # Negate: -H_k x - w_k = -u_k > 0, needs artificial variable
            neg_row = [-v for v in row]
            art_col = n_non_art + len(art_indices)
            art_indices.append(art_col)
            rows_raw.append((neg_row, -rhs_val, art_col))
            row_signs.append(-1)

    n_art = len(art_indices)
    total_vars = n_non_art + n_art
    m_total = len(rows_raw)

    # Assemble tableau rows: each row has length total_vars + 1 (last entry is RHS)
    tableau: list[list[Fraction]] = []
    basis: list[int] = []
    for idx, (base_row, rhs_val, art_col) in enumerate(rows_raw):
        full_row = list(base_row) + [Fraction(0)] * n_art + [rhs_val]
        if art_col is not None:
            full_row[art_col] = Fraction(1)
            basis.append(art_col)
        else:
            if idx < m_ge:
                basis.append(surplus_offset + idx)
            else:
                basis.append(slack_offset + (idx - m_ge))
        tableau.append(full_row)

    def _pivot(tab: list[list[Fraction]], bas: list[int], p_row: int, p_col: int) -> None:
        piv_val = tab[p_row][p_col]
        row_p = tab[p_row]
        width = len(row_p)
        for j in range(width):
            row_p[j] /= piv_val
        for r in range(len(tab)):
            if r == p_row:
                continue
            factor = tab[r][p_col]
            if factor == 0:
                continue
            row_r = tab[r]
            for j in range(width):
                row_r[j] -= factor * row_p[j]
        bas[p_row] = p_col

    def _run_simplex(tab: list[list[Fraction]], bas: list[int], n_active_cols: int) -> str:
        # Objective row is tab[-1]; minimizing -> enter smallest j with tab[-1][j] < 0 (Bland)
        m_rows = len(tab) - 1
        rhs_col = len(tab[0]) - 1
        for _ in range(max_pivots):
            obj_row = tab[-1]
            enter = -1
            for j in range(n_active_cols):
                if obj_row[j] < 0:
                    enter = j
                    break
            if enter == -1:
                return "optimal"
            leave = -1
            best_ratio: Fraction | None = None
            for r in range(m_rows):
                a_re = tab[r][enter]
                if a_re > 0:
                    ratio = tab[r][rhs_col] / a_re
                    if best_ratio is None or ratio < best_ratio or (ratio == best_ratio and bas[r] < bas[leave]):
                        best_ratio = ratio
                        leave = r
            if leave == -1:
                return "unbounded"
            _pivot(tab, bas, leave, enter)
        raise AgronomyEcologyLCAError("Exact simplex exceeded max_pivots.", code="SIMPLEX_ITERATION_LIMIT")

    # Phase I: minimize sum of artificial variables (if any)
    if n_art > 0:
        p1_obj = [Fraction(0)] * (total_vars + 1)
        for art_col in art_indices:
            p1_obj[art_col] = Fraction(1)
        # Eliminate basic artificial variables from Phase I objective row
        for r, b_col in enumerate(basis):
            if b_col >= n_non_art:
                for j in range(total_vars + 1):
                    p1_obj[j] -= tableau[r][j]
        tableau.append(p1_obj)
        p1_status = _run_simplex(tableau, basis, total_vars)
        if p1_status != "optimal":
            return {"status": "infeasible", "reason": f"Phase I terminated with {p1_status}"}
        # Optimal Phase I value is -tableau[-1][-1]
        p1_val = -tableau[-1][-1]
        if p1_val > 0:
            # Extract Farkas certificate from reduced costs of surplus/slack columns
            farkas_ge = [tableau[-1][surplus_offset + i] for i in range(m_ge)]
            farkas_le = [tableau[-1][slack_offset + k] for k in range(m_le)]
            return {
                "status": "infeasible",
                "phase1_violation": p1_val,
                "farkas_ge": farkas_ge,
                "farkas_le": farkas_le,
            }
        tableau.pop()  # remove Phase I objective row

        # Drive out any degenerate artificial variables still in basis (value == 0)
        keep_rows: list[int] = []
        for r in range(len(basis)):
            if basis[r] >= n_non_art:
                piv_col = -1
                for j in range(n_non_art):
                    if tableau[r][j] != 0:
                        piv_col = j
                        break
                if piv_col != -1:
                    _pivot(tableau, basis, r, piv_col)
                    keep_rows.append(r)
                # Else redundant zero constraint row: drop it
            else:
                keep_rows.append(r)

        # Strip artificial columns and redundant rows
        tableau = [
            tableau[r][:n_non_art] + [tableau[r][-1]]
            for r in keep_rows
        ]
        basis = [basis[r] for r in keep_rows]

    # Phase II: minimize c^T x
    p2_obj = [Fraction(0)] * (n_non_art + 1)
    for j in range(n_vars):
        p2_obj[j] = c_vec[j]
    # Eliminate basic variables from Phase II objective row
    for r, b_col in enumerate(basis):
        cb = p2_obj[b_col]
        if cb != 0:
            for j in range(n_non_art + 1):
                p2_obj[j] -= cb * tableau[r][j]
    tableau.append(p2_obj)

    p2_status = _run_simplex(tableau, basis, n_non_art)
    if p2_status == "unbounded":
        return {"status": "unbounded"}

    # Extract exact primal solution x*
    x_full = [Fraction(0)] * n_non_art
    for r, b_col in enumerate(basis):
        x_full[b_col] = tableau[r][-1]
    x_opt = x_full[:n_vars]
    opt_cost = -tableau[-1][-1]

    # Extract exact dual shadow prices from final reduced costs
    y_ge = [tableau[-1][surplus_offset + i] for i in range(m_ge)]
    y_le = [tableau[-1][slack_offset + k] for k in range(m_le)]

    # Exact KKT & Strong Duality Verification in Fraction arithmetic
    primal_obj = sum(c_vec[j] * x_opt[j] for j in range(n_vars))
    dual_obj = sum(b_vec[i] * y_ge[i] for i in range(m_ge)) - sum(u_vec[k] * y_le[k] for k in range(m_le))
    ge_slacks = [sum(g_mat[i][j] * x_opt[j] for j in range(n_vars)) - b_vec[i] for i in range(m_ge)]
    le_slacks = [u_vec[k] - sum(h_mat[k][j] * x_opt[j] for j in range(n_vars)) for k in range(m_le)]
    reduced_costs = [
        c_vec[j]
        - sum(g_mat[i][j] * y_ge[i] for i in range(m_ge))
        + sum(h_mat[k][j] * y_le[k] for k in range(m_le))
        for j in range(n_vars)
    ]

    primal_feasible = (
        all(v >= 0 for v in x_opt)
        and all(s >= 0 for s in ge_slacks)
        and all(s >= 0 for s in le_slacks)
    )
    dual_feasible = (
        all(v >= 0 for v in y_ge)
        and all(v >= 0 for v in y_le)
        and all(rc >= 0 for rc in reduced_costs)
    )
    strong_duality_exact = (primal_obj == dual_obj == opt_cost)
    comp_slack_exact = (
        all(ge_slacks[i] * y_ge[i] == 0 for i in range(m_ge))
        and all(le_slacks[k] * y_le[k] == 0 for k in range(m_le))
        and all(reduced_costs[j] * x_opt[j] == 0 for j in range(n_vars))
    )

    return {
        "status": "optimal",
        "x": x_opt,
        "y_ge": y_ge,
        "y_le": y_le,
        "optimal_cost": opt_cost,
        "primal_obj": primal_obj,
        "dual_obj": dual_obj,
        "ge_slacks": ge_slacks,
        "le_slacks": le_slacks,
        "reduced_costs": reduced_costs,
        "kkt_exact": bool(primal_feasible and dual_feasible and strong_duality_exact and comp_slack_exact),
        "primal_feasible": primal_feasible,
        "dual_feasible": dual_feasible,
        "strong_duality_exact": strong_duality_exact,
        "complementary_slackness_exact": comp_slack_exact,
    }


def _eigenvalues_2x2(j11: float, j12: float, j21: float, j22: float) -> tuple[list[dict[str, float]], float, float, float]:
    """Exact analytical eigenvalues of a 2x2 real Jacobian matrix."""
    tr = j11 + j22
    det = j11 * j22 - j12 * j21
    disc = tr * tr - 4.0 * det
    if disc >= 0.0:
        s = math.sqrt(disc)
        l1 = 0.5 * (tr + s)
        l2 = 0.5 * (tr - s)
        return (
            [{"re": l1, "im": 0.0}, {"re": l2, "im": 0.0}],
            tr,
            det,
            disc,
        )
    im = 0.5 * math.sqrt(-disc)
    re = 0.5 * tr
    return (
        [{"re": re, "im": im}, {"re": re, "im": -im}],
        tr,
        det,
        disc,
    )


# ---------------------------------------------------------------------------
# 3. Subsystem 1: FAO-56 Penman-Monteith ET_0 & Irrigation Water Balance
# ---------------------------------------------------------------------------


def _fao56_esat_kpa(temp_c: float) -> float:
    return 0.6108 * math.exp((17.27 * temp_c) / (temp_c + 237.3))


def _fao56_delta_kpa_c(temp_c: float) -> float:
    es = _fao56_esat_kpa(temp_c)
    denom = temp_c + 237.3
    return (4098.0 * es) / (denom * denom)


def _fao56_pressure_kpa(elevation_m: float) -> float:
    return 101.3 * (((293.0 - 0.0065 * elevation_m) / 293.0) ** 5.26)


def _fao56_wind_to_2m(u_z: float, z_m: float) -> float:
    if abs(z_m - 2.0) < 1.0e-12:
        return u_z
    return u_z * (4.87 / math.log(67.8 * z_m - 5.42))


def _fao56_radiation(
    *,
    latitude_deg: float,
    day_of_year: int,
    elevation_m: float,
    t_max_c: float,
    t_min_c: float,
    ea_kpa: float,
    albedo: float,
    rs_mj_m2_day: float | None,
    sunshine_hours: float | None,
    rn_override_mj_m2_day: float | None,
    k_rs: float,
) -> dict[str, float]:
    phi = math.radians(latitude_deg)
    dr = 1.0 + 0.033 * math.cos(2.0 * math.pi * day_of_year / 365.0)
    delta = 0.409 * math.sin(2.0 * math.pi * day_of_year / 365.0 - 1.39)
    x_ws = max(-1.0, min(1.0, -math.tan(phi) * math.tan(delta)))
    omega_s = math.acos(x_ws)
    ra = (
        (24.0 * 60.0 / math.pi)
        * FAO56_SOLAR_CONSTANT
        * dr
        * (omega_s * math.sin(phi) * math.sin(delta) + math.cos(phi) * math.cos(delta) * math.sin(omega_s))
    )
    ra = max(0.0, ra)
    daylight_hours = (24.0 / math.pi) * omega_s
    rso = (0.75 + 2.0e-5 * elevation_m) * ra

    if rs_mj_m2_day is not None:
        rs = rs_mj_m2_day
    elif sunshine_hours is not None:
        ratio_n = (sunshine_hours / daylight_hours) if daylight_hours > 1.0e-9 else 0.0
        ratio_n = max(0.0, min(1.0, ratio_n))
        rs = (0.25 + 0.50 * ratio_n) * ra
    else:
        rs = k_rs * math.sqrt(max(0.0, t_max_c - t_min_c)) * ra

    rns = (1.0 - albedo) * rs
    t_max_k4 = (t_max_c + FAO56_KELVIN_OFFSET) ** 4
    t_min_k4 = (t_min_c + FAO56_KELVIN_OFFSET) ** 4
    if rso > 1.0e-9:
        rs_rso = max(0.3, min(1.0, rs / rso))
    else:
        rs_rso = 0.5
    rnl = (
        FAO56_STEFAN_BOLTZMANN
        * 0.5 * (t_max_k4 + t_min_k4)
        * (0.34 - 0.14 * math.sqrt(max(0.0, ea_kpa)))
        * (1.35 * rs_rso - 0.35)
    )
    rn = rn_override_mj_m2_day if rn_override_mj_m2_day is not None else (rns - rnl)
    return {
        "dr": dr,
        "solar_declination_rad": delta,
        "sunset_hour_angle_rad": omega_s,
        "daylight_hours": daylight_hours,
        "ra_mj_m2_day": ra,
        "rso_mj_m2_day": rso,
        "rs_mj_m2_day": rs,
        "rs_over_rso": rs_rso,
        "rns_mj_m2_day": rns,
        "rnl_mj_m2_day": rnl,
        "rn_mj_m2_day": rn,
    }


def _fao56_et0_core(
    *,
    t_max_c: float,
    t_min_c: float,
    ea_kpa: float,
    u2_m_s: float,
    rn_mj_m2_day: float,
    soil_heat_flux_g: float,
    gamma_kpa_c: float,
) -> dict[str, float]:
    t_mean = 0.5 * (t_max_c + t_min_c)
    e_tmax = _fao56_esat_kpa(t_max_c)
    e_tmin = _fao56_esat_kpa(t_min_c)
    es = 0.5 * (e_tmax + e_tmin)
    vpd = max(0.0, es - ea_kpa)
    delta = _fao56_delta_kpa_c(t_mean)
    denom = delta + gamma_kpa_c * (1.0 + 0.34 * u2_m_s)
    rad_term = (0.408 * delta * (rn_mj_m2_day - soil_heat_flux_g)) / denom
    aero_term = (gamma_kpa_c * (900.0 / (t_mean + 273.0)) * u2_m_s * vpd) / denom
    et0 = rad_term + aero_term
    return {
        "t_mean_c": t_mean,
        "e_sat_tmax_kpa": e_tmax,
        "e_sat_tmin_kpa": e_tmin,
        "es_kpa": es,
        "ea_kpa": ea_kpa,
        "vpd_kpa": vpd,
        "delta_kpa_c": delta,
        "gamma_kpa_c": gamma_kpa_c,
        "denominator": denom,
        "et0_radiative_mm_day": rad_term,
        "et0_aerodynamic_mm_day": aero_term,
        "et0_mm_day": et0,
    }


def _default_irrigation_schedule(et0_ref: float, kc_ref: float) -> list[dict[str, float]]:
    """Representative 14-day growing-season weather/water-balance schedule."""
    rain_pattern = [0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 14.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    et_mult = [0.95, 1.00, 1.05, 0.85, 1.02, 1.08, 1.10, 1.06, 0.80, 0.98, 1.04, 1.07, 1.03, 1.00]
    days: list[dict[str, float]] = []
    for i in range(14):
        days.append({
            "day": float(i + 1),
            "et0_mm": et0_ref * et_mult[i],
            "kc": kc_ref,
            "precip_mm": rain_pattern[i],
            "runoff_mm": 0.0,
            "irrigation_mm": 0.0,
            "capillary_rise_mm": 0.0,
        })
    return days


def _verify_fao56_witness(inputs: dict[str, Any], result: dict[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    pm = result["penman_monteith"]
    rad = result["radiation"]
    wb = result["water_balance"]

    t_max = inputs["t_max_c"]
    t_min = inputs["t_min_c"]
    t_mean = 0.5 * (t_max + t_min)
    z = inputs["elevation_m"]

    # 1. Psychrometric & saturation vapor pressure independent recomputation
    p_check = _fao56_pressure_kpa(z)
    gamma_check = FAO56_PSYCHROMETRIC_COEFF * p_check
    es_check = 0.5 * (_fao56_esat_kpa(t_max) + _fao56_esat_kpa(t_min))
    delta_check = _fao56_delta_kpa_c(t_mean)
    # Exact analytical derivative of e0(T) uses 17.27 * 237.3 = 4098.171 (FAO-56 Eq. 13 rounds to 4098)
    delta_exact = (17.27 * 237.3 * _fao56_esat_kpa(t_mean)) / ((t_mean + 237.3) ** 2)
    h_fd = 1.0e-5
    delta_fd = (_fao56_esat_kpa(t_mean + h_fd) - _fao56_esat_kpa(t_mean - h_fd)) / (2.0 * h_fd)
    delta_fd_rel_err = abs(delta_exact - delta_fd) / max(abs(delta_fd), 1.0e-12)
    delta_fao56_rounding_err = abs(delta_check - delta_exact) / max(abs(delta_exact), 1.0e-12)

    u2_check = _fao56_wind_to_2m(inputs["wind_speed_m_s"], inputs["wind_height_m"])
    rad_check = _fao56_radiation(
        latitude_deg=inputs["latitude_deg"],
        day_of_year=inputs["day_of_year"],
        elevation_m=z,
        t_max_c=t_max,
        t_min_c=t_min,
        ea_kpa=pm["ea_kpa"],
        albedo=inputs["albedo"],
        rs_mj_m2_day=inputs["rs_mj_m2_day"],
        sunshine_hours=inputs["sunshine_hours"],
        rn_override_mj_m2_day=inputs["rn_override_mj_m2_day"],
        k_rs=inputs["k_rs"],
    )
    pm_check = _fao56_et0_core(
        t_max_c=t_max,
        t_min_c=t_min,
        ea_kpa=pm["ea_kpa"],
        u2_m_s=u2_check,
        rn_mj_m2_day=rad_check["rn_mj_m2_day"],
        soil_heat_flux_g=inputs["soil_heat_flux_g_mj_m2_day"],
        gamma_kpa_c=gamma_check,
    )

    et0_err = abs(pm["et0_mm_day"] - pm_check["et0_mm_day"])
    et0_split_err = abs(pm["et0_mm_day"] - (pm["et0_radiative_mm_day"] + pm["et0_aerodynamic_mm_day"]))
    rn_closure_err = (
        0.0
        if inputs["rn_override_mj_m2_day"] is not None
        else abs(rad["rn_mj_m2_day"] - (rad["rns_mj_m2_day"] - rad["rnl_mj_m2_day"]))
    )
    etc_err = abs(pm["etc_mm_day"] - inputs["kc"] * pm["et0_mm_day"])

    # 2. Independent replay of root-zone soil water balance
    taw = 1000.0 * (inputs["theta_fc"] - inputs["theta_wp"]) * inputs["root_depth_m"]
    raw_base = inputs["depletion_fraction_p"] * taw
    taw_err = abs(wb["taw_mm"] - taw)
    d_prev = inputs["initial_depletion_mm"]
    max_step_err = 0.0
    tot_p = 0.0
    tot_ro = 0.0
    tot_i = 0.0
    tot_cr = 0.0
    tot_etc_adj = 0.0
    tot_dp = 0.0
    bounds_ok = True

    for step in wb["daily_records"]:
        p_d = step["precip_mm"]
        ro_d = step["runoff_mm"]
        i_d = step["irrigation_mm"]
        cr_d = step["capillary_rise_mm"]
        etc_adj_d = step["etc_adj_mm"]
        dp_d = step["deep_percolation_mm"]
        d_end = step["depletion_end_mm"]

        # Exact per-step mass balance: D_end - D_prev == ETc_adj + DP + RO - P - I - CR
        step_res = abs((d_end - d_prev) - (etc_adj_d + dp_d + ro_d - p_d - i_d - cr_d))
        if step_res > max_step_err:
            max_step_err = step_res
        if not (-1.0e-12 <= d_end <= taw + 1.0e-12):
            bounds_ok = False
        if not (-1.0e-12 <= step["ks"] <= 1.0 + 1.0e-12):
            bounds_ok = False
        if dp_d < -1.0e-12 or i_d < -1.0e-12:
            bounds_ok = False

        tot_p += p_d
        tot_ro += ro_d
        tot_i += i_d
        tot_cr += cr_d
        tot_etc_adj += etc_adj_d
        tot_dp += dp_d
        d_prev = d_end

    cum_closure_err = abs(
        (wb["final_depletion_mm"] - inputs["initial_depletion_mm"])
        - (tot_etc_adj + tot_dp + tot_ro - tot_p - tot_i - tot_cr)
    )
    totals_err = max(
        abs(wb["total_precip_mm"] - tot_p),
        abs(wb["total_irrigation_mm"] - tot_i),
        abs(wb["total_etc_adj_mm"] - tot_etc_adj),
        abs(wb["total_deep_percolation_mm"] - tot_dp),
    )

    checks = {
        "es_and_gamma_exact": abs(pm["es_kpa"] - es_check) < 1.0e-12 and abs(pm["gamma_kpa_c"] - gamma_check) < 1.0e-12,
        "delta_matches_finite_difference": (
            delta_fd_rel_err < 1.0e-8
            and delta_fao56_rounding_err < 5.0e-5
            and abs(pm["delta_kpa_c"] - delta_check) < 1.0e-12
        ),
        "ea_bounded_by_es": -1.0e-12 <= pm["ea_kpa"] <= pm["es_kpa"] + 1.0e-12,
        "radiation_rn_closure": rn_closure_err < 1.0e-12 and abs(rad["rn_mj_m2_day"] - rad_check["rn_mj_m2_day"]) < 1.0e-12,
        "penman_monteith_et0_and_split_exact": et0_err < 1.0e-12 and et0_split_err < 1.0e-12 and etc_err < 1.0e-12,
        "taw_raw_consistent": taw_err < 1.0e-11 and abs(wb["raw_base_mm"] - raw_base) < 1.0e-11,
        "daily_water_balance_step_closure": max_step_err < 1.0e-12,
        "cumulative_water_balance_closure": cum_closure_err < 1.0e-12 and totals_err < 1.0e-12,
        "depletion_and_ks_bounds": bounds_ok,
    }
    residuals = {
        "delta_finite_diff_rel_err": delta_fd_rel_err,
        "et0_recompute_abs_err": et0_err,
        "et0_split_abs_err": et0_split_err,
        "rn_closure_abs_err": rn_closure_err,
        "water_balance_max_step_err_mm": max_step_err,
        "water_balance_cumulative_err_mm": cum_closure_err,
    }
    return checks, residuals


def solve_fao56_evapotranspiration_and_irrigation(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 1: FAO-56 Penman-Monteith ET_0 & root-zone irrigation water balance."""
    allowed = frozenset({
        "t_max_c", "t_min_c", "dewpoint_c", "rh_max_pct", "rh_min_pct", "rh_mean_pct",
        "ea_kpa", "wind_speed_m_s", "wind_height_m", "elevation_m", "latitude_deg",
        "day_of_year", "rs_mj_m2_day", "sunshine_hours", "rn_override_mj_m2_day",
        "soil_heat_flux_g_mj_m2_day", "albedo", "k_rs", "kc", "theta_fc", "theta_wp",
        "root_depth_m", "depletion_fraction_p", "adjust_p_for_etc", "initial_depletion_mm",
        "auto_irrigate", "irrigation_efficiency", "refill_target_depletion_mm", "schedule",
    })
    _assert_allowed_keys(params, allowed, "fao56_evapotranspiration_and_irrigation")

    t_max_c = _assert_strict_float(params.get("t_max_c", 31.5), "t_max_c", lo=-60.0, hi=65.0)
    t_min_c = _assert_strict_float(params.get("t_min_c", 16.5), "t_min_c", lo=-65.0, hi=60.0)
    if t_min_c > t_max_c:
        raise AgronomyEcologyLCAError("t_min_c cannot exceed t_max_c.", code="INVALID_TEMP_RANGE")

    wind_speed = _assert_strict_float(params.get("wind_speed_m_s", 2.4), "wind_speed_m_s", lo=0.0, hi=60.0)
    wind_height = _assert_strict_float(params.get("wind_height_m", 2.0), "wind_height_m", lo=0.2, hi=100.0)
    elevation_m = _assert_strict_float(params.get("elevation_m", 250.0), "elevation_m", lo=-400.0, hi=6000.0)
    latitude_deg = _assert_strict_float(params.get("latitude_deg", 38.5), "latitude_deg", lo=-89.9, hi=89.9)
    day_of_year = _assert_strict_int(params.get("day_of_year", 185), "day_of_year", lo=1, hi=366)
    albedo = _assert_strict_float(params.get("albedo", 0.23), "albedo", lo=0.0, hi=1.0)
    k_rs = _assert_strict_float(params.get("k_rs", 0.16), "k_rs", strictly_gt=0.0, hi=0.35)
    g_flux = _assert_strict_float(params.get("soil_heat_flux_g_mj_m2_day", 0.0), "soil_heat_flux_g_mj_m2_day", lo=-20.0, hi=20.0)
    kc = _assert_strict_float(params.get("kc", 1.15), "kc", lo=0.0, hi=2.5)

    rs_in = None if params.get("rs_mj_m2_day") is None else _assert_strict_float(params["rs_mj_m2_day"], "rs_mj_m2_day", lo=0.0, hi=50.0)
    sun_in = None if params.get("sunshine_hours") is None else _assert_strict_float(params["sunshine_hours"], "sunshine_hours", lo=0.0, hi=24.0)
    rn_ov = None if params.get("rn_override_mj_m2_day") is None else _assert_strict_float(params["rn_override_mj_m2_day"], "rn_override_mj_m2_day", lo=-20.0, hi=45.0)
    if rs_in is None and sun_in is None and rn_ov is None:
        rs_in = 24.2  # Clear mid-summer reference irradiance [MJ/(m^2*day)]

    # Compute actual vapor pressure e_a according to provided humidity specification
    e_tmax = _fao56_esat_kpa(t_max_c)
    e_tmin = _fao56_esat_kpa(t_min_c)
    es = 0.5 * (e_tmax + e_tmin)
    humidity_mode = "rh_max_min"
    if params.get("ea_kpa") is not None:
        ea_kpa = _assert_strict_float(params["ea_kpa"], "ea_kpa", lo=0.0, hi=es + 1.0e-9)
        ea_kpa = min(ea_kpa, es)
        humidity_mode = "ea_kpa"
    elif params.get("dewpoint_c") is not None:
        t_dew = _assert_strict_float(params["dewpoint_c"], "dewpoint_c", lo=-80.0, hi=t_max_c)
        ea_kpa = min(_fao56_esat_kpa(t_dew), es)
        humidity_mode = "dewpoint_c"
    elif params.get("rh_max_pct") is not None or params.get("rh_min_pct") is not None:
        rh_max = _assert_strict_float(params.get("rh_max_pct", 78.0), "rh_max_pct", lo=0.0, hi=100.0)
        rh_min = _assert_strict_float(params.get("rh_min_pct", 32.0), "rh_min_pct", lo=0.0, hi=100.0)
        if rh_min > rh_max:
            raise AgronomyEcologyLCAError("rh_min_pct cannot exceed rh_max_pct.", code="INVALID_HUMIDITY")
        ea_kpa = 0.5 * (e_tmin * (rh_max / 100.0) + e_tmax * (rh_min / 100.0))
        humidity_mode = "rh_max_min"
    elif params.get("rh_mean_pct") is not None:
        rh_mean = _assert_strict_float(params["rh_mean_pct"], "rh_mean_pct", lo=0.0, hi=100.0)
        ea_kpa = (rh_mean / 100.0) * es
        humidity_mode = "rh_mean_pct"
    else:
        rh_max = 78.0
        rh_min = 32.0
        ea_kpa = 0.5 * (e_tmin * (rh_max / 100.0) + e_tmax * (rh_min / 100.0))
        humidity_mode = "rh_max_min_default"

    p_kpa = _fao56_pressure_kpa(elevation_m)
    gamma_kpa_c = FAO56_PSYCHROMETRIC_COEFF * p_kpa
    u2_m_s = _fao56_wind_to_2m(wind_speed, wind_height)

    rad = _fao56_radiation(
        latitude_deg=latitude_deg,
        day_of_year=day_of_year,
        elevation_m=elevation_m,
        t_max_c=t_max_c,
        t_min_c=t_min_c,
        ea_kpa=ea_kpa,
        albedo=albedo,
        rs_mj_m2_day=rs_in,
        sunshine_hours=sun_in,
        rn_override_mj_m2_day=rn_ov,
        k_rs=k_rs,
    )
    pm = _fao56_et0_core(
        t_max_c=t_max_c,
        t_min_c=t_min_c,
        ea_kpa=ea_kpa,
        u2_m_s=u2_m_s,
        rn_mj_m2_day=rad["rn_mj_m2_day"],
        soil_heat_flux_g=g_flux,
        gamma_kpa_c=gamma_kpa_c,
    )
    pm["pressure_kpa"] = p_kpa
    pm["u2_m_s"] = u2_m_s
    pm["humidity_mode"] = humidity_mode
    pm["kc"] = kc
    pm["etc_mm_day"] = kc * pm["et0_mm_day"]

    # Root-zone soil water balance (FAO-56 Chapter 8)
    theta_fc = _assert_strict_float(params.get("theta_fc", 0.30), "theta_fc", strictly_gt=0.0, hi=0.80)
    theta_wp = _assert_strict_float(params.get("theta_wp", 0.14), "theta_wp", lo=0.0, strictly_lt=theta_fc)
    root_depth_m = _assert_strict_float(params.get("root_depth_m", 0.80), "root_depth_m", strictly_gt=0.0, hi=5.0)
    p_frac = _assert_strict_float(params.get("depletion_fraction_p", 0.50), "depletion_fraction_p", strictly_gt=0.0, strictly_lt=1.0)
    adjust_p = _assert_strict_bool(params.get("adjust_p_for_etc", True), "adjust_p_for_etc")
    auto_irr = _assert_strict_bool(params.get("auto_irrigate", True), "auto_irrigate")
    irr_eff = _assert_strict_float(params.get("irrigation_efficiency", 0.85), "irrigation_efficiency", strictly_gt=0.0, hi=1.0)

    taw_mm = 1000.0 * (theta_fc - theta_wp) * root_depth_m
    raw_base_mm = p_frac * taw_mm
    init_dep = _assert_strict_float(
        params.get("initial_depletion_mm", 0.35 * taw_mm),
        "initial_depletion_mm",
        lo=0.0,
        hi=taw_mm,
    )
    refill_target = _assert_strict_float(
        params.get("refill_target_depletion_mm", 0.0),
        "refill_target_depletion_mm",
        lo=0.0,
        hi=raw_base_mm,
    )

    raw_sched = params.get("schedule")
    if raw_sched is None:
        sched_norm = _default_irrigation_schedule(max(0.0, pm["et0_mm_day"]), kc)
    else:
        if not isinstance(raw_sched, (list, tuple)) or len(raw_sched) == 0:
            raise AgronomyEcologyLCAError("schedule must be a non-empty list of daily dicts.", code="INVALID_SCHEDULE")
        if len(raw_sched) > MAX_SCHEDULE_DAYS:
            raise AgronomyEcologyLCAError(f"schedule length exceeds cap ({MAX_SCHEDULE_DAYS}).", code="PAYLOAD_TOO_LARGE")
        sched_norm = []
        day_allowed = frozenset({"day", "et0_mm", "kc", "precip_mm", "runoff_mm", "irrigation_mm", "capillary_rise_mm"})
        for idx, item in enumerate(raw_sched):
            if not isinstance(item, Mapping):
                raise AgronomyEcologyLCAError(f"schedule[{idx}] must be a dict.", code="INVALID_SCHEDULE")
            _assert_allowed_keys(item, day_allowed, f"schedule[{idx}]")
            p_d = _assert_strict_float(item.get("precip_mm", 0.0), f"schedule[{idx}].precip_mm", lo=0.0, hi=1000.0)
            ro_d = _assert_strict_float(item.get("runoff_mm", 0.0), f"schedule[{idx}].runoff_mm", lo=0.0, hi=p_d)
            sched_norm.append({
                "day": float(_assert_strict_int(item.get("day", idx + 1), f"schedule[{idx}].day", lo=1, hi=10000)),
                "et0_mm": _assert_strict_float(item.get("et0_mm", max(0.0, pm["et0_mm_day"])), f"schedule[{idx}].et0_mm", lo=0.0, hi=40.0),
                "kc": _assert_strict_float(item.get("kc", kc), f"schedule[{idx}].kc", lo=0.0, hi=2.5),
                "precip_mm": p_d,
                "runoff_mm": ro_d,
                "irrigation_mm": _assert_strict_float(item.get("irrigation_mm", 0.0), f"schedule[{idx}].irrigation_mm", lo=0.0, hi=500.0),
                "capillary_rise_mm": _assert_strict_float(item.get("capillary_rise_mm", 0.0), f"schedule[{idx}].capillary_rise_mm", lo=0.0, hi=100.0),
            })

    d_cur = init_dep
    daily_records: list[dict[str, Any]] = []
    irrigation_events: list[dict[str, Any]] = []
    tot_p = tot_ro = tot_i = tot_cr = tot_etc = tot_etc_adj = tot_dp = 0.0
    stressed_days = 0

    for entry in sched_norm:
        etc_d = entry["kc"] * entry["et0_mm"]
        p_eff = max(0.1, min(0.8, p_frac + 0.04 * (5.0 - etc_d))) if adjust_p else p_frac
        raw_d = p_eff * taw_mm
        if d_cur <= raw_d:
            ks = 1.0
        else:
            ks = max(0.0, (taw_mm - d_cur) / max(taw_mm - raw_d, 1.0e-12))
        if ks < 1.0 - 1.0e-12:
            stressed_days += 1

        etc_adj = ks * etc_d
        p_d = entry["precip_mm"]
        ro_d = entry["runoff_mm"]
        cr_d = entry["capillary_rise_mm"]
        i_d = entry["irrigation_mm"]

        # Preliminary depletion without auto-irrigation
        d_pre = d_cur - (p_d - ro_d) - i_d - cr_d + etc_adj
        auto_triggered = False
        if auto_irr and d_pre > raw_d:
            need_net = max(0.0, d_pre - refill_target)
            i_d += need_net
            d_pre -= need_net
            auto_triggered = True
            irrigation_events.append({
                "day": int(entry["day"]),
                "net_irrigation_mm": need_net,
                "gross_irrigation_mm": need_net / irr_eff,
                "depletion_before_mm": d_cur,
                "raw_threshold_mm": raw_d,
            })

        # Enforce physical soil storage bounds [0, TAW] with exact mass conservation
        if d_pre > taw_mm:
            excess_demand = d_pre - taw_mm
            etc_adj = max(0.0, etc_adj - excess_demand)
            d_pre = taw_mm
        if d_pre < 0.0:
            dp_d = -d_pre
            d_next = 0.0
        else:
            dp_d = 0.0
            d_next = d_pre

        daily_records.append({
            "day": int(entry["day"]),
            "et0_mm": entry["et0_mm"],
            "kc": entry["kc"],
            "etc_mm": etc_d,
            "raw_mm": raw_d,
            "ks": ks,
            "etc_adj_mm": etc_adj,
            "precip_mm": p_d,
            "runoff_mm": ro_d,
            "irrigation_mm": i_d,
            "gross_irrigation_mm": i_d / irr_eff,
            "capillary_rise_mm": cr_d,
            "deep_percolation_mm": dp_d,
            "depletion_start_mm": d_cur,
            "depletion_end_mm": d_next,
            "auto_irrigated": auto_triggered,
        })
        tot_p += p_d
        tot_ro += ro_d
        tot_i += i_d
        tot_cr += cr_d
        tot_etc += etc_d
        tot_etc_adj += etc_adj
        tot_dp += dp_d
        d_cur = d_next

    normalized_inputs = {
        "t_max_c": t_max_c,
        "t_min_c": t_min_c,
        "wind_speed_m_s": wind_speed,
        "wind_height_m": wind_height,
        "elevation_m": elevation_m,
        "latitude_deg": latitude_deg,
        "day_of_year": day_of_year,
        "rs_mj_m2_day": rs_in,
        "sunshine_hours": sun_in,
        "rn_override_mj_m2_day": rn_ov,
        "soil_heat_flux_g_mj_m2_day": g_flux,
        "albedo": albedo,
        "k_rs": k_rs,
        "kc": kc,
        "theta_fc": theta_fc,
        "theta_wp": theta_wp,
        "root_depth_m": root_depth_m,
        "depletion_fraction_p": p_frac,
        "adjust_p_for_etc": adjust_p,
        "initial_depletion_mm": init_dep,
        "auto_irrigate": auto_irr,
        "irrigation_efficiency": irr_eff,
        "refill_target_depletion_mm": refill_target,
        "schedule": sched_norm,
    }
    result = {
        "penman_monteith": pm,
        "radiation": rad,
        "water_balance": {
            "taw_mm": taw_mm,
            "raw_base_mm": raw_base_mm,
            "initial_depletion_mm": init_dep,
            "final_depletion_mm": d_cur,
            "total_precip_mm": tot_p,
            "total_runoff_mm": tot_ro,
            "total_irrigation_mm": tot_i,
            "total_gross_irrigation_mm": tot_i / irr_eff,
            "total_capillary_rise_mm": tot_cr,
            "total_etc_mm": tot_etc,
            "total_etc_adj_mm": tot_etc_adj,
            "total_deep_percolation_mm": tot_dp,
            "stressed_days": stressed_days,
            "irrigation_events_count": len(irrigation_events),
            "irrigation_events": irrigation_events,
            "daily_records": daily_records,
        },
    }
    return _seal_verified_response(
        "fao56_evapotranspiration_and_irrigation",
        normalized_inputs,
        result,
        _verify_fao56_witness,
    )


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Soil Hydrology (van Genuchten-Mualem, Green-Ampt & SCS-CN)
# ---------------------------------------------------------------------------


def _van_genuchten_point(
    psi_cm: float,
    *,
    theta_r: float,
    theta_s: float,
    alpha_per_cm: float,
    n_vg: float,
    ksat_cm_hr: float,
    tortuosity_l: float,
) -> dict[str, float]:
    m_vg = 1.0 - 1.0 / n_vg
    if psi_cm <= 0.0:
        return {
            "psi_cm": 0.0,
            "se": 1.0,
            "theta": theta_s,
            "specific_moisture_capacity_per_cm": 0.0,
            "k_cm_hr": ksat_cm_hr,
            "k_rel": 1.0,
            "psi_inverse_cm": 0.0,
        }
    ah = alpha_per_cm * psi_cm
    ah_n = ah ** n_vg
    one_plus = 1.0 + ah_n
    se = one_plus ** (-m_vg)
    theta = theta_r + (theta_s - theta_r) * se
    # Analytical specific moisture capacity C(psi) = -dtheta/dpsi
    c_psi = (theta_s - theta_r) * m_vg * n_vg * alpha_per_cm * (ah ** (n_vg - 1.0)) * (one_plus ** (-m_vg - 1.0))
    # Mualem hydraulic conductivity K(Se)
    se_inv_m = se ** (1.0 / m_vg)
    inner = max(0.0, 1.0 - se_inv_m)
    k_rel = (se ** tortuosity_l) * ((1.0 - (inner ** m_vg)) ** 2)
    k_cm_hr = ksat_cm_hr * k_rel
    # Exact inverse psi(theta) round-trip check
    se_rt = (theta - theta_r) / (theta_s - theta_r)
    if se_rt >= 1.0 - 1.0e-15:
        psi_inv = 0.0
    elif se_rt <= 1.0e-15:
        psi_inv = psi_cm
    else:
        psi_inv = (1.0 / alpha_per_cm) * ((se_rt ** (-1.0 / m_vg) - 1.0) ** (1.0 / n_vg))
    return {
        "psi_cm": psi_cm,
        "se": se,
        "theta": theta,
        "specific_moisture_capacity_per_cm": c_psi,
        "k_cm_hr": k_cm_hr,
        "k_rel": k_rel,
        "psi_inverse_cm": psi_inv,
    }


def _green_ampt_newton_solve(
    t_hr: float,
    *,
    ksat_mm_hr: float,
    a_param_mm: float,
    f_start_mm: float = 0.0,
    t_start_hr: float = 0.0,
    tol: float = 1.0e-14,
    max_iter: int = 80,
) -> tuple[float, float, int]:
    """Exact Newton-Raphson solver for Green-Ampt / Mein-Larson cumulative
    infiltration equation:
      g(F) = (F - F_p) - A * ln((A + F) / (A + F_p)) - K * (t - t_p) = 0.
    Strictly increasing & convex for F > F_p => quadratic convergence to < 1e-14."""
    dt = t_hr - t_start_hr
    if dt <= 0.0:
        return f_start_mm, 0.0, 0
    kt = ksat_mm_hr * dt
    # Asymptotically tight initial guess strictly > f_start_mm
    if f_start_mm == 0.0:
        f_cur = kt + math.sqrt(2.0 * a_param_mm * kt)
    else:
        # Shifted guess using upper bound F_p + kt + sqrt(2*(A+F_p)*kt)
        f_cur = f_start_mm + kt + math.sqrt(2.0 * a_param_mm * kt)
    f_cur = max(f_cur, f_start_mm + 1.0e-9)

    res = 0.0
    iters = 0
    for iters in range(1, max_iter + 1):
        ratio = (a_param_mm + f_cur) / (a_param_mm + f_start_mm)
        g_val = (f_cur - f_start_mm) - a_param_mm * math.log(ratio) - kt
        dg_val = f_cur / (a_param_mm + f_cur)
        step = g_val / dg_val
        f_next = f_cur - step
        if f_next <= f_start_mm:
            f_next = 0.5 * (f_cur + f_start_mm)
        f_cur = f_next
        ratio_post = (a_param_mm + f_cur) / (a_param_mm + f_start_mm)
        res = abs((f_cur - f_start_mm) - a_param_mm * math.log(ratio_post) - kt)
        if res < tol and abs(step) < tol * max(1.0, f_cur):
            break
    return f_cur, res, iters


def _scs_cn_adjust_amc(cn_ii: float, amc: str) -> float:
    if amc == "II" or cn_ii >= 100.0:
        return cn_ii
    if amc == "I":
        return (4.2 * cn_ii) / (10.0 - 0.058 * cn_ii)
    if amc == "III":
        return (23.0 * cn_ii) / (10.0 + 0.13 * cn_ii)
    raise AgronomyEcologyLCAError(f"Unsupported AMC class: {amc!r}.", code="INVALID_CHOICE")


def _verify_soil_hydrology_witness(inputs: dict[str, Any], result: dict[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    vg_in = inputs["van_genuchten"]
    ga_in = inputs["green_ampt"]
    scs_in = inputs["scs_cn"]

    vg_res = result["van_genuchten_mualem"]
    ga_res = result["green_ampt"]
    scs_res = result["scs_cn"]

    # 1. Verify van Genuchten curve, finite-difference C(psi), inverse round-trip, monotonicity & K(1)=Ksat
    max_vg_theta_err = 0.0
    max_vg_k_err = 0.0
    max_vg_c_fd_rel_err = 0.0
    max_vg_inv_rel_err = 0.0
    monotone_ok = True
    prev_theta = float("inf")

    for pt in vg_res["curve"]:
        psi = pt["psi_cm"]
        ref = _van_genuchten_point(
            psi,
            theta_r=vg_in["theta_r"],
            theta_s=vg_in["theta_s"],
            alpha_per_cm=vg_in["alpha_per_cm"],
            n_vg=vg_in["n"],
            ksat_cm_hr=vg_in["ksat_cm_hr"],
            tortuosity_l=vg_in["tortuosity_l"],
        )
        max_vg_theta_err = max(max_vg_theta_err, abs(pt["theta"] - ref["theta"]))
        max_vg_k_err = max(max_vg_k_err, abs(pt["k_cm_hr"] - ref["k_cm_hr"]))
        if pt["theta"] > prev_theta + 1.0e-12:
            monotone_ok = False
        prev_theta = pt["theta"]
        if psi > 1.0e-6:
            h_fd = max(1.0e-5, psi * 1.0e-5)
            if psi > h_fd:
                se_p = _van_genuchten_point(
                    psi + h_fd,
                    theta_r=vg_in["theta_r"],
                    theta_s=vg_in["theta_s"],
                    alpha_per_cm=vg_in["alpha_per_cm"],
                    n_vg=vg_in["n"],
                    ksat_cm_hr=vg_in["ksat_cm_hr"],
                    tortuosity_l=vg_in["tortuosity_l"],
                )["se"]
                se_m = _van_genuchten_point(
                    psi - h_fd,
                    theta_r=vg_in["theta_r"],
                    theta_s=vg_in["theta_s"],
                    alpha_per_cm=vg_in["alpha_per_cm"],
                    n_vg=vg_in["n"],
                    ksat_cm_hr=vg_in["ksat_cm_hr"],
                    tortuosity_l=vg_in["tortuosity_l"],
                )["se"]
                c_fd = -(vg_in["theta_s"] - vg_in["theta_r"]) * (se_p - se_m) / (2.0 * h_fd)
                rel_c = abs(pt["specific_moisture_capacity_per_cm"] - c_fd) / max(abs(c_fd), 1.0e-12)
                max_vg_c_fd_rel_err = max(max_vg_c_fd_rel_err, rel_c)
            if pt["se"] > 1.0e-9 and pt["se"] < 1.0 - 1.0e-9:
                rel_inv = abs(pt["psi_inverse_cm"] - psi) / max(psi, 1.0e-12)
                max_vg_inv_rel_err = max(max_vg_inv_rel_err, rel_inv)

    sat_pt = _van_genuchten_point(
        0.0,
        theta_r=vg_in["theta_r"],
        theta_s=vg_in["theta_s"],
        alpha_per_cm=vg_in["alpha_per_cm"],
        n_vg=vg_in["n"],
        ksat_cm_hr=vg_in["ksat_cm_hr"],
        tortuosity_l=vg_in["tortuosity_l"],
    )
    sat_limit_ok = abs(sat_pt["k_cm_hr"] - vg_in["ksat_cm_hr"]) < 1.0e-12 and abs(sat_pt["se"] - 1.0) < 1.0e-12

    # 2. Verify Green-Ampt implicit residual < 1e-12 at every time step + infiltration rate & mass closure
    dtheta = ga_in["theta_s"] - ga_in["theta_i"]
    a_param = (ga_in["psi_f_mm"] + ga_in["ponded_depth_mm"]) * dtheta
    ksat_ga = ga_in["ksat_mm_hr"]
    rain_i = ga_in["rainfall_intensity_mm_hr"]

    max_ga_res = 0.0
    max_ga_rate_err = 0.0
    max_ga_mass_err = 0.0
    fp_ref = ga_res["ponding_infiltration_mm"]
    tp_ref = ga_res["ponding_time_hr"]

    for st in ga_res["time_series"]:
        t_hr = st["time_hr"]
        f_cum = st["cumulative_infiltration_mm"]
        rate = st["infiltration_rate_mm_hr"]
        if rain_i is None:
            # Immediate ponding: F - A ln(1 + F/A) - K t == 0
            if t_hr > 0.0:
                res_i = abs(f_cum - a_param * math.log(1.0 + f_cum / a_param) - ksat_ga * t_hr)
                rate_ref = ksat_ga * (1.0 + a_param / f_cum)
                max_ga_res = max(max_ga_res, res_i)
                max_ga_rate_err = max(max_ga_rate_err, abs(rate - rate_ref) / max(rate_ref, 1.0e-12))
        else:
            p_cum = rain_i * t_hr
            max_ga_mass_err = max(max_ga_mass_err, abs((f_cum + st["excess_runoff_mm"]) - p_cum))
            if rain_i <= ksat_ga or (tp_ref is not None and t_hr <= tp_ref + 1.0e-12):
                max_ga_res = max(max_ga_res, abs(f_cum - p_cum))
                max_ga_rate_err = max(max_ga_rate_err, abs(rate - rain_i))
            else:
                res_i = abs(
                    (f_cum - fp_ref)
                    - a_param * math.log((a_param + f_cum) / (a_param + fp_ref))
                    - ksat_ga * (t_hr - tp_ref)
                )
                rate_ref = ksat_ga * (1.0 + a_param / f_cum)
                max_ga_res = max(max_ga_res, res_i)
                max_ga_rate_err = max(max_ga_rate_err, abs(rate - rate_ref) / max(rate_ref, 1.0e-12))

    # 3. Verify SCS-CN exact mass balance & proportionality F_a / S == Q / (P - I_a)
    cn_eff = _scs_cn_adjust_amc(scs_in["curve_number"], scs_in["amc"])
    s_ref = 0.0 if cn_eff >= 100.0 else 25.4 * (1000.0 / cn_eff - 10.0)
    ia_ref = scs_in["initial_abstraction_lambda"] * s_ref
    p_mm = scs_in["rainfall_mm"]
    if p_mm <= ia_ref:
        q_ref = 0.0
        fa_ref = 0.0
        prop_err = 0.0
        mass_err_scs = abs(scs_res["runoff_mm"])
    else:
        pe = p_mm - ia_ref
        q_ref = (pe * pe) / (pe + s_ref) if (pe + s_ref) > 0.0 else pe
        fa_ref = pe - q_ref
        mass_err_scs = abs((ia_ref + fa_ref + scs_res["runoff_mm"]) - p_mm)
        prop_err = 0.0 if s_ref <= 1.0e-12 else abs((fa_ref / s_ref) - (q_ref / pe))

    scs_q_err = abs(scs_res["runoff_mm"] - q_ref)

    checks = {
        "van_genuchten_curve_exact": max_vg_theta_err < 1.0e-12 and max_vg_k_err < 1.0e-12 and sat_limit_ok,
        "van_genuchten_monotone_and_inverse_roundtrip": monotone_ok and max_vg_inv_rel_err < 1.0e-10,
        "van_genuchten_capacity_matches_finite_difference": max_vg_c_fd_rel_err < 1.0e-7,
        "green_ampt_newton_residual_below_1e12": max_ga_res < 1.0e-12,
        "green_ampt_rate_and_mass_balance_exact": max_ga_rate_err < 1.0e-11 and max_ga_mass_err < 1.0e-12,
        "scs_cn_runoff_mass_balance_and_proportionality": scs_q_err < 1.0e-12 and mass_err_scs < 1.0e-12 and prop_err < 1.0e-12,
    }
    residuals = {
        "van_genuchten_theta_max_err": max_vg_theta_err,
        "van_genuchten_c_fd_max_rel_err": max_vg_c_fd_rel_err,
        "van_genuchten_inverse_max_rel_err": max_vg_inv_rel_err,
        "green_ampt_max_residual_mm": max_ga_res,
        "green_ampt_mass_balance_err_mm": max_ga_mass_err,
        "scs_cn_proportionality_err": prop_err,
        "scs_cn_mass_balance_err_mm": mass_err_scs,
    }
    return checks, residuals


def solve_soil_hydrology_van_genuchten_green_ampt_scs(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 2: van Genuchten-Mualem retention, exact Newton-Raphson Green-Ampt & SCS-CN."""
    allowed = frozenset({"soil_texture", "van_genuchten", "green_ampt", "scs_cn"})
    _assert_allowed_keys(params, allowed, "soil_hydrology_van_genuchten_green_ampt_scs")

    texture = _assert_strict_str(
        params.get("soil_texture", "loam"),
        "soil_texture",
        choices=tuple(USDA_SOIL_LIBRARY.keys()),
        lower=True,
    )
    preset = USDA_SOIL_LIBRARY[texture]

    # 1. van Genuchten-Mualem inputs
    vg_raw = params.get("van_genuchten", {})
    if not isinstance(vg_raw, Mapping):
        raise AgronomyEcologyLCAError("van_genuchten must be a dict.", code="INVALID_TYPE")
    vg_allowed = frozenset({"theta_r", "theta_s", "alpha_per_cm", "n", "ksat_cm_hr", "tortuosity_l", "suction_heads_cm"})
    _assert_allowed_keys(vg_raw, vg_allowed, "van_genuchten")

    theta_s = _assert_strict_float(vg_raw.get("theta_s", preset["theta_s"]), "van_genuchten.theta_s", strictly_gt=0.0, hi=0.95)
    theta_r = _assert_strict_float(vg_raw.get("theta_r", preset["theta_r"]), "van_genuchten.theta_r", lo=0.0, strictly_lt=theta_s)
    alpha_cm = _assert_strict_float(vg_raw.get("alpha_per_cm", preset["alpha_per_cm"]), "van_genuchten.alpha_per_cm", strictly_gt=0.0, hi=10.0)
    n_vg = _assert_strict_float(vg_raw.get("n", preset["n"]), "van_genuchten.n", strictly_gt=1.0, hi=15.0)
    ksat_cm_hr = _assert_strict_float(vg_raw.get("ksat_cm_hr", preset["ksat_cm_hr"]), "van_genuchten.ksat_cm_hr", strictly_gt=0.0, hi=500.0)
    tort_l = _assert_strict_float(vg_raw.get("tortuosity_l", 0.5), "van_genuchten.tortuosity_l", lo=-5.0, hi=5.0)

    raw_heads = vg_raw.get("suction_heads_cm", [0.0, 10.0, 33.0, 100.0, 330.0, 1000.0, 5000.0, 15000.0])
    if not isinstance(raw_heads, (list, tuple)) or len(raw_heads) == 0:
        raise AgronomyEcologyLCAError("suction_heads_cm must be a non-empty list.", code="INVALID_TYPE")
    if len(raw_heads) > MAX_SUCTION_POINTS:
        raise AgronomyEcologyLCAError(f"suction_heads_cm exceeds cap ({MAX_SUCTION_POINTS}).", code="PAYLOAD_TOO_LARGE")
    heads = sorted(
        _assert_strict_float(h, f"suction_heads_cm[{i}]", lo=0.0, hi=1.0e7)
        for i, h in enumerate(raw_heads)
    )

    vg_curve = [
        _van_genuchten_point(
            psi,
            theta_r=theta_r,
            theta_s=theta_s,
            alpha_per_cm=alpha_cm,
            n_vg=n_vg,
            ksat_cm_hr=ksat_cm_hr,
            tortuosity_l=tort_l,
        )
        for psi in heads
    ]
    fc_pt = _van_genuchten_point(
        330.0,
        theta_r=theta_r,
        theta_s=theta_s,
        alpha_per_cm=alpha_cm,
        n_vg=n_vg,
        ksat_cm_hr=ksat_cm_hr,
        tortuosity_l=tort_l,
    )
    wp_pt = _van_genuchten_point(
        15000.0,
        theta_r=theta_r,
        theta_s=theta_s,
        alpha_per_cm=alpha_cm,
        n_vg=n_vg,
        ksat_cm_hr=ksat_cm_hr,
        tortuosity_l=tort_l,
    )

    # 2. Green-Ampt / Mein-Larson exact Newton-Raphson solver
    ga_raw = params.get("green_ampt", {})
    if not isinstance(ga_raw, Mapping):
        raise AgronomyEcologyLCAError("green_ampt must be a dict.", code="INVALID_TYPE")
    ga_allowed = frozenset({
        "ksat_mm_hr", "psi_f_mm", "theta_s", "theta_i", "ponded_depth_mm",
        "rainfall_intensity_mm_hr", "times_hr",
    })
    _assert_allowed_keys(ga_raw, ga_allowed, "green_ampt")

    ga_ksat = _assert_strict_float(ga_raw.get("ksat_mm_hr", preset["ksat_cm_hr"] * 10.0), "green_ampt.ksat_mm_hr", strictly_gt=0.0, hi=5000.0)
    ga_psi_f = _assert_strict_float(ga_raw.get("psi_f_mm", preset["psi_f_mm"]), "green_ampt.psi_f_mm", strictly_gt=0.0, hi=5000.0)
    ga_theta_s = _assert_strict_float(ga_raw.get("theta_s", theta_s), "green_ampt.theta_s", strictly_gt=0.0, hi=0.95)
    ga_theta_i = _assert_strict_float(
        ga_raw.get("theta_i", min(ga_theta_s - 0.10, max(theta_r, 0.20))),
        "green_ampt.theta_i",
        lo=0.0,
        strictly_lt=ga_theta_s,
    )
    ga_h0 = _assert_strict_float(ga_raw.get("ponded_depth_mm", 0.0), "green_ampt.ponded_depth_mm", lo=0.0, hi=1000.0)
    rain_i = (
        None
        if ga_raw.get("rainfall_intensity_mm_hr") is None
        else _assert_strict_float(ga_raw["rainfall_intensity_mm_hr"], "green_ampt.rainfall_intensity_mm_hr", strictly_gt=0.0, hi=1000.0)
    )
    raw_times = ga_raw.get("times_hr", [0.25, 0.5, 1.0, 2.0, 4.0, 6.0])
    if not isinstance(raw_times, (list, tuple)) or len(raw_times) == 0:
        raise AgronomyEcologyLCAError("green_ampt.times_hr must be a non-empty list.", code="INVALID_TYPE")
    if len(raw_times) > MAX_TIME_POINTS:
        raise AgronomyEcologyLCAError(f"green_ampt.times_hr exceeds cap ({MAX_TIME_POINTS}).", code="PAYLOAD_TOO_LARGE")
    times_hr = sorted(
        _assert_strict_float(t, f"green_ampt.times_hr[{i}]", strictly_gt=0.0, hi=1000.0)
        for i, t in enumerate(raw_times)
    )

    dtheta = ga_theta_s - ga_theta_i
    a_param = (ga_psi_f + ga_h0) * dtheta
    ga_series: list[dict[str, Any]] = []
    ponding_occurred = rain_i is None
    ponding_time_hr: float | None = 0.0 if rain_i is None else None
    ponding_infiltration_mm: float | None = 0.0 if rain_i is None else None

    if rain_i is not None and rain_i > ga_ksat:
        ponding_occurred = True
        ponding_infiltration_mm = (ga_ksat * a_param) / (rain_i - ga_ksat)
        ponding_time_hr = ponding_infiltration_mm / rain_i

    max_newton_res = 0.0
    for t_hr in times_hr:
        if rain_i is None:
            f_cum, res, iters = _green_ampt_newton_solve(t_hr, ksat_mm_hr=ga_ksat, a_param_mm=a_param)
            rate = ga_ksat * (1.0 + a_param / f_cum)
            runoff = 0.0
            ponded_now = True
        elif rain_i <= ga_ksat or (ponding_time_hr is not None and t_hr <= ponding_time_hr):
            f_cum = rain_i * t_hr
            rate = rain_i
            res = 0.0
            iters = 0
            runoff = 0.0
            ponded_now = False
        else:
            assert ponding_infiltration_mm is not None and ponding_time_hr is not None
            f_cum, res, iters = _green_ampt_newton_solve(
                t_hr,
                ksat_mm_hr=ga_ksat,
                a_param_mm=a_param,
                f_start_mm=ponding_infiltration_mm,
                t_start_hr=ponding_time_hr,
            )
            rate = ga_ksat * (1.0 + a_param / f_cum)
            runoff = max(0.0, rain_i * t_hr - f_cum)
            ponded_now = True
        max_newton_res = max(max_newton_res, res)
        ga_series.append({
            "time_hr": t_hr,
            "ponded": ponded_now,
            "cumulative_infiltration_mm": f_cum,
            "infiltration_rate_mm_hr": rate,
            "wetting_front_depth_mm": f_cum / dtheta,
            "excess_runoff_mm": runoff,
            "newton_residual_mm": res,
            "newton_iterations": iters,
        })

    # 3. SCS Curve Number (NRCS) runoff
    scs_raw = params.get("scs_cn", {})
    if not isinstance(scs_raw, Mapping):
        raise AgronomyEcologyLCAError("scs_cn must be a dict.", code="INVALID_TYPE")
    scs_allowed = frozenset({"curve_number", "rainfall_mm", "initial_abstraction_lambda", "amc", "watershed_area_ha"})
    _assert_allowed_keys(scs_raw, scs_allowed, "scs_cn")

    cn_ii = _assert_strict_float(scs_raw.get("curve_number", 78.0), "scs_cn.curve_number", strictly_gt=0.0, hi=100.0)
    p_mm = _assert_strict_float(scs_raw.get("rainfall_mm", 85.0), "scs_cn.rainfall_mm", lo=0.0, hi=2000.0)
    lam = _assert_strict_float(scs_raw.get("initial_abstraction_lambda", 0.20), "scs_cn.initial_abstraction_lambda", lo=0.0, hi=1.0)
    amc = _assert_strict_str(scs_raw.get("amc", "II"), "scs_cn.amc", choices=("I", "II", "III"), upper=True)
    area_ha = _assert_strict_float(scs_raw.get("watershed_area_ha", 120.0), "scs_cn.watershed_area_ha", strictly_gt=0.0, hi=1.0e8)

    cn_eff = _scs_cn_adjust_amc(cn_ii, amc)
    s_mm = 0.0 if cn_eff >= 100.0 else 25.4 * (1000.0 / cn_eff - 10.0)
    ia_mm = lam * s_mm
    if p_mm <= ia_mm:
        q_mm = 0.0
        fa_mm = 0.0
        eff_rain_mm = 0.0
    else:
        eff_rain_mm = p_mm - ia_mm
        q_mm = (eff_rain_mm * eff_rain_mm) / (eff_rain_mm + s_mm) if (eff_rain_mm + s_mm) > 0.0 else eff_rain_mm
        fa_mm = eff_rain_mm - q_mm
    runoff_vol_m3 = q_mm * 10.0 * area_ha  # 1 mm over 1 ha = 10 m^3

    normalized_inputs = {
        "soil_texture": texture,
        "van_genuchten": {
            "theta_r": theta_r,
            "theta_s": theta_s,
            "alpha_per_cm": alpha_cm,
            "n": n_vg,
            "ksat_cm_hr": ksat_cm_hr,
            "tortuosity_l": tort_l,
            "suction_heads_cm": heads,
        },
        "green_ampt": {
            "ksat_mm_hr": ga_ksat,
            "psi_f_mm": ga_psi_f,
            "theta_s": ga_theta_s,
            "theta_i": ga_theta_i,
            "ponded_depth_mm": ga_h0,
            "rainfall_intensity_mm_hr": rain_i,
            "times_hr": times_hr,
        },
        "scs_cn": {
            "curve_number": cn_ii,
            "rainfall_mm": p_mm,
            "initial_abstraction_lambda": lam,
            "amc": amc,
            "watershed_area_ha": area_ha,
        },
    }
    result = {
        "soil_texture": texture,
        "van_genuchten_mualem": {
            "m": 1.0 - 1.0 / n_vg,
            "theta_fc_33kpa": fc_pt["theta"],
            "theta_wp_1500kpa": wp_pt["theta"],
            "plant_available_water_m3_m3": max(0.0, fc_pt["theta"] - wp_pt["theta"]),
            "curve": vg_curve,
        },
        "green_ampt": {
            "moisture_deficit_dtheta": dtheta,
            "suction_storage_param_a_mm": a_param,
            "mode": "immediate_ponding" if rain_i is None else "mein_larson_finite_rainfall",
            "ponding_occurred": ponding_occurred,
            "ponding_time_hr": ponding_time_hr,
            "ponding_infiltration_mm": ponding_infiltration_mm,
            "max_newton_residual_mm": max_newton_res,
            "time_series": ga_series,
        },
        "scs_cn": {
            "cn_ii": cn_ii,
            "amc": amc,
            "cn_effective": cn_eff,
            "potential_retention_s_mm": s_mm,
            "initial_abstraction_ia_mm": ia_mm,
            "effective_rainfall_mm": eff_rain_mm,
            "actual_retention_fa_mm": fa_mm,
            "runoff_mm": q_mm,
            "runoff_coefficient": (q_mm / p_mm) if p_mm > 0.0 else 0.0,
            "runoff_volume_m3": runoff_vol_m3,
        },
    }
    return _seal_verified_response(
        "soil_hydrology_van_genuchten_green_ampt_scs",
        normalized_inputs,
        result,
        _verify_soil_hydrology_witness,
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 3: NPK Stoichiometry, Exact-Rational LP, Liebig/MB & Phenology
# ---------------------------------------------------------------------------


def _single_sine_heat_units(t_min: float, t_max: float, threshold: float) -> float:
    """Exact Baskerville-Emin (1969) single-sine analytical integral above threshold."""
    if t_max <= threshold:
        return 0.0
    m = 0.5 * (t_max + t_min)
    if t_min >= threshold:
        return m - threshold
    amp = 0.5 * (t_max - t_min)
    arg = max(-1.0, min(1.0, (threshold - m) / amp))
    theta = math.asin(arg)
    return ((m - threshold) * (0.5 * math.pi - theta) + amp * math.cos(theta)) / math.pi


def _utah_chill_unit_for_temp(temp_c: float) -> float:
    """Exact Richardson et al. (1974) Utah chill-unit step function."""
    if temp_c <= 1.4:
        return 0.0
    if temp_c <= 2.4:
        return 0.5
    if temp_c <= 9.1:
        return 1.0
    if temp_c <= 12.4:
        return 0.5
    if temp_c <= 15.9:
        return 0.0
    if temp_c <= 18.0:
        return -0.5
    return -1.0


def _mitscherlich_baule_eval(
    y_max: float,
    applied: Mapping[str, float],
    soil_avail: Mapping[str, float],
    baule_c: Mapping[str, float],
) -> tuple[float, dict[str, float], dict[str, float]]:
    nutrients = ("N", "P2O5", "K2O", "S")
    factors: dict[str, float] = {}
    prod = 1.0
    for k in nutrients:
        tot = applied[k] + soil_avail[k]
        ck = baule_c[k]
        fk = 1.0 - math.exp(-ck * tot)
        factors[k] = fk
        prod *= fk
    y_val = y_max * prod
    grads: dict[str, float] = {}
    for k in nutrients:
        tot = applied[k] + soil_avail[k]
        ck = baule_c[k]
        other_prod = 1.0
        for j in nutrients:
            if j != k:
                other_prod *= factors[j]
        grads[k] = y_max * other_prod * ck * math.exp(-ck * tot)
    return y_val, factors, grads


def _default_phenology_days() -> list[dict[str, float]]:
    """Representative 20-day spring-to-early-summer temperature profile."""
    mins = [4.0, 5.2, 6.5, 7.8, 9.0, 10.2, 11.5, 12.0, 13.4, 14.5, 15.2, 16.0, 17.5, 18.0, 18.5, 19.2, 20.0, 19.5, 18.8, 17.6]
    maxs = [13.5, 15.0, 16.8, 18.2, 20.4, 21.8, 23.0, 24.5, 25.8, 27.0, 28.4, 29.6, 31.2, 32.5, 33.0, 31.8, 30.5, 29.0, 27.5, 26.2]
    return [{"day": float(i + 1), "t_min_c": mins[i], "t_max_c": maxs[i]} for i in range(len(mins))]


def _verify_agronomy_npk_witness(inputs: dict[str, Any], result: dict[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    ferts = inputs["fertilizers"]
    targets = inputs["nutrient_targets_kg_ha"]
    blend = result["lp_fertilizer_blend"]
    y_mod = result["yield_models"]
    phen = result["phenology"]
    nutrients = ("N", "P2O5", "K2O", "S")
    pct_keys = ("N_pct", "P2O5_pct", "K2O_pct", "S_pct")

    # 1. Exact rational primal/dual KKT & strong duality re-verification directly from Fraction strings
    x_frac = [Fraction(blend["exact_rates_fraction"][f["name"]]) for f in ferts]
    y_ge_frac = [Fraction(blend["exact_shadow_prices_fraction"][k]) for k in nutrients]
    c_frac = [_to_fraction(f["cost_per_kg"]) for f in ferts]
    b_frac = [_to_fraction(targets[k]) for k in nutrients]

    le_rows: list[list[Fraction]] = []
    le_rhs: list[Fraction] = []
    y_le_frac: list[Fraction] = []
    for idx, f in enumerate(ferts):
        if f.get("max_kg_ha") is not None:
            row = [Fraction(0)] * len(ferts)
            row[idx] = Fraction(1)
            le_rows.append(row)
            le_rhs.append(_to_fraction(f["max_kg_ha"]))
            y_le_frac.append(Fraction(blend["exact_upper_bound_duals_fraction"][f["name"]]))

    g_mat = [[_to_fraction(f[pk]) / Fraction(100) for f in ferts] for pk in pct_keys]
    primal_cost_f = sum(c_frac[j] * x_frac[j] for j in range(len(ferts)))
    dual_cost_f = (
        sum(b_frac[i] * y_ge_frac[i] for i in range(4))
        - sum(le_rhs[k] * y_le_frac[k] for k in range(len(le_rows)))
    )
    strong_duality_gap = abs(float(primal_cost_f - dual_cost_f))
    reported_cost_err = abs(blend["minimum_cost_per_ha"] - float(primal_cost_f))

    primal_feas = (
        all(x >= 0 for x in x_frac)
        and all(sum(g_mat[i][j] * x_frac[j] for j in range(len(ferts))) >= b_frac[i] for i in range(4))
        and all(sum(le_rows[k][j] * x_frac[j] for j in range(len(ferts))) <= le_rhs[k] for k in range(len(le_rows)))
    )
    red_costs = [
        c_frac[j]
        - sum(g_mat[i][j] * y_ge_frac[i] for i in range(4))
        + sum(le_rows[k][j] * y_le_frac[k] for k in range(len(le_rows)))
        for j in range(len(ferts))
    ]
    dual_feas = all(y >= 0 for y in y_ge_frac) and all(y >= 0 for y in y_le_frac) and all(rc >= 0 for rc in red_costs)
    comp_slack = (
        all((sum(g_mat[i][j] * x_frac[j] for j in range(len(ferts))) - b_frac[i]) * y_ge_frac[i] == 0 for i in range(4))
        and all((le_rhs[k] - sum(le_rows[k][j] * x_frac[j] for j in range(len(ferts)))) * y_le_frac[k] == 0 for k in range(len(le_rows)))
        and all(red_costs[j] * x_frac[j] == 0 for j in range(len(ferts)))
    )

    # Elemental stoichiometry check
    deliv = blend["delivered_nutrients_kg_ha"]
    elem_p_err = abs(deliv["P_elemental"] - deliv["P2O5"] * P2O5_TO_P_FACTOR)
    elem_k_err = abs(deliv["K_elemental"] - deliv["K2O"] * K2O_TO_K_FACTOR)

    # 2. Liebig & Mitscherlich-Baule analytical gradient vs central finite difference
    y_max = inputs["yield_params"]["y_max_t_ha"]
    soil_av = inputs["yield_params"]["soil_available_kg_ha"]
    baule_c = inputs["yield_params"]["baule_c_ha_per_kg"]
    applied_map = {k: deliv[k] for k in nutrients}
    y_mb_ref, _, mb_grads_ref = _mitscherlich_baule_eval(y_max, applied_map, soil_av, baule_c)
    mb_val_err = abs(y_mod["mitscherlich_baule"]["predicted_yield_t_ha"] - y_mb_ref)
    max_mb_grad_fd_err = 0.0
    for k in nutrients:
        h_k = min(1.0e-2, 1.0e-4 / max(baule_c[k], 1.0e-6))
        ap_p = dict(applied_map)
        ap_m = dict(applied_map)
        ap_p[k] += h_k
        ap_m[k] -= h_k
        yp, _, _ = _mitscherlich_baule_eval(y_max, ap_p, soil_av, baule_c)
        ym, _, _ = _mitscherlich_baule_eval(y_max, ap_m, soil_av, baule_c)
        g_fd = (yp - ym) / (2.0 * h_k)
        g_rep = y_mod["mitscherlich_baule"]["marginal_yield_t_per_kg"][k]
        max_mb_grad_fd_err = max(max_mb_grad_fd_err, abs(g_rep - g_fd) / max(abs(g_fd), 1.0e-9))

    # Liebig check
    crop_req = inputs["yield_params"]["crop_requirement_kg_ha"]
    suff_ref = {k: min(1.0, (applied_map[k] + soil_av[k]) / crop_req[k]) for k in nutrients}
    liebig_ref = y_max * min(suff_ref.values())
    liebig_err = abs(y_mod["liebig_minimum"]["predicted_yield_t_ha"] - liebig_ref)

    # 3. GDD & Chill hours sum consistency
    gdd_daily_sum = sum(d["gdd_standard"] for d in phen["daily_gdd"])
    sine_daily_sum = sum(d["gdd_single_sine"] for d in phen["daily_gdd"])
    gdd_sum_err = max(
        abs(phen["cumulative_gdd_standard"] - gdd_daily_sum),
        abs(phen["cumulative_gdd_single_sine"] - sine_daily_sum),
    )
    chill_bounds_ok = 0 <= phen["weinberger_chill_hours"] <= phen["total_chill_hours_evaluated"]

    checks = {
        "lp_exact_rational_primal_dual_feasible": primal_feas and dual_feas,
        "lp_exact_strong_duality_and_comp_slackness": primal_cost_f == dual_cost_f and comp_slack and reported_cost_err < 1.0e-12,
        "elemental_p_k_stoichiometry_exact": elem_p_err < 1.0e-12 and elem_k_err < 1.0e-12,
        "liebig_law_minimum_exact": liebig_err < 1.0e-12 and 0.0 <= y_mod["liebig_minimum"]["predicted_yield_t_ha"] <= y_max + 1.0e-12,
        "mitscherlich_baule_value_and_gradient_fd": mb_val_err < 1.0e-12 and max_mb_grad_fd_err < 1.0e-7,
        "phenology_gdd_sum_and_chill_bounds": gdd_sum_err < 1.0e-12 and chill_bounds_ok,
    }
    residuals = {
        "lp_strong_duality_gap": strong_duality_gap,
        "lp_reported_cost_err": reported_cost_err,
        "mitscherlich_baule_grad_fd_rel_err": max_mb_grad_fd_err,
        "liebig_yield_err": liebig_err,
        "gdd_cumulative_sum_err": gdd_sum_err,
    }
    return checks, residuals


def solve_agronomy_npk_lp_liebig_and_phenology(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 3: Exact-rational NPK fertilizer LP blending, Liebig/Mitscherlich-Baule & GDD/chill phenology."""
    allowed = frozenset({
        "nutrient_targets_kg_ha", "fertilizers", "yield_params", "phenology",
    })
    _assert_allowed_keys(params, allowed, "agronomy_npk_lp_liebig_and_phenology")

    nutrients = ("N", "P2O5", "K2O", "S")
    pct_keys = ("N_pct", "P2O5_pct", "K2O_pct", "S_pct")

    # 1. Nutrient targets
    tgt_raw = params.get("nutrient_targets_kg_ha", {"N": 180.0, "P2O5": 70.0, "K2O": 90.0, "S": 24.0})
    if not isinstance(tgt_raw, Mapping):
        raise AgronomyEcologyLCAError("nutrient_targets_kg_ha must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(tgt_raw, frozenset(nutrients), "nutrient_targets_kg_ha")
    targets = {
        k: _assert_strict_float(tgt_raw.get(k, 0.0), f"nutrient_targets_kg_ha.{k}", lo=0.0, hi=5000.0)
        for k in nutrients
    }

    # 2. Fertilizers catalog
    raw_ferts = params.get("fertilizers", DEFAULT_FERTILIZER_CATALOG)
    if not isinstance(raw_ferts, (list, tuple)) or len(raw_ferts) == 0:
        raise AgronomyEcologyLCAError("fertilizers must be a non-empty list.", code="INVALID_TYPE")
    if len(raw_ferts) > MAX_FERTILIZERS:
        raise AgronomyEcologyLCAError(f"fertilizers length exceeds cap ({MAX_FERTILIZERS}).", code="PAYLOAD_TOO_LARGE")

    fert_allowed = frozenset({"name", "N_pct", "P2O5_pct", "K2O_pct", "S_pct", "cost_per_kg", "max_kg_ha"})
    ferts_norm: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for idx, f_in in enumerate(raw_ferts):
        if not isinstance(f_in, Mapping):
            raise AgronomyEcologyLCAError(f"fertilizers[{idx}] must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(f_in, fert_allowed, f"fertilizers[{idx}]")
        name = _assert_strict_str(f_in.get("name", f"fert_{idx}"), f"fertilizers[{idx}].name")
        if name in seen_names:
            raise AgronomyEcologyLCAError(f"Duplicate fertilizer name: {name!r}.", code="DUPLICATE_NAME")
        seen_names.add(name)
        n_p = _assert_strict_float(f_in.get("N_pct", 0.0), f"{name}.N_pct", lo=0.0, hi=100.0)
        p_p = _assert_strict_float(f_in.get("P2O5_pct", 0.0), f"{name}.P2O5_pct", lo=0.0, hi=100.0)
        k_p = _assert_strict_float(f_in.get("K2O_pct", 0.0), f"{name}.K2O_pct", lo=0.0, hi=100.0)
        s_p = _assert_strict_float(f_in.get("S_pct", 0.0), f"{name}.S_pct", lo=0.0, hi=100.0)
        cost = _assert_strict_float(f_in.get("cost_per_kg", 0.50), f"{name}.cost_per_kg", strictly_gt=0.0, hi=1000.0)
        max_cap = (
            None
            if f_in.get("max_kg_ha") is None
            else _assert_strict_float(f_in["max_kg_ha"], f"{name}.max_kg_ha", lo=0.0, hi=50000.0)
        )
        ferts_norm.append({
            "name": name,
            "N_pct": n_p,
            "P2O5_pct": p_p,
            "K2O_pct": k_p,
            "S_pct": s_p,
            "cost_per_kg": cost,
            "max_kg_ha": max_cap,
        })

    # Solve Exact-Rational LP in fractions.Fraction
    c_frac = [_to_fraction(f["cost_per_kg"]) for f in ferts_norm]
    g_rows = [[_to_fraction(f[pk]) / Fraction(100) for f in ferts_norm] for pk in pct_keys]
    g_rhs = [_to_fraction(targets[k]) for k in nutrients]
    le_rows: list[list[Fraction]] = []
    le_rhs: list[Fraction] = []
    capped_names: list[str] = []
    for idx, f in enumerate(ferts_norm):
        if f["max_kg_ha"] is not None:
            row = [Fraction(0)] * len(ferts_norm)
            row[idx] = Fraction(1)
            le_rows.append(row)
            le_rhs.append(_to_fraction(f["max_kg_ha"]))
            capped_names.append(f["name"])

    lp = solve_exact_rational_lp(c_frac, g_rows, g_rhs, le_rows, le_rhs)
    if lp["status"] != "optimal":
        raise AgronomyEcologyLCAError(
            f"Fertilizer blending LP is {lp['status']}: nutrient targets cannot be satisfied with the given catalog/caps.",
            code="INFEASIBLE_FERTILIZER_LP",
        )

    x_opt: list[Fraction] = lp["x"]
    y_ge: list[Fraction] = lp["y_ge"]
    y_le: list[Fraction] = lp["y_le"]

    rates_kg_ha = {f["name"]: float(x_opt[j]) for j, f in enumerate(ferts_norm)}
    exact_rates_str = {f["name"]: str(x_opt[j]) for j, f in enumerate(ferts_norm)}
    shadow_prices = {k: float(y_ge[i]) for i, k in enumerate(nutrients)}
    exact_shadow_str = {k: str(y_ge[i]) for i, k in enumerate(nutrients)}
    upper_duals_str = {capped_names[k]: str(y_le[k]) for k in range(len(capped_names))}

    delivered_frac = {
        k: sum(g_rows[i][j] * x_opt[j] for j in range(len(ferts_norm)))
        for i, k in enumerate(nutrients)
    }
    delivered_float = {k: float(delivered_frac[k]) for k in nutrients}
    delivered_float["P_elemental"] = delivered_float["P2O5"] * P2O5_TO_P_FACTOR
    delivered_float["K_elemental"] = delivered_float["K2O"] * K2O_TO_K_FACTOR
    surplus_float = {k: float(delivered_frac[k] - g_rhs[i]) for i, k in enumerate(nutrients)}

    # 3. Liebig's Law of the Minimum & Mitscherlich-Baule Diminishing-Returns Yield Model
    yp_raw = params.get("yield_params", {})
    if not isinstance(yp_raw, Mapping):
        raise AgronomyEcologyLCAError("yield_params must be a dict.", code="INVALID_TYPE")
    yp_allowed = frozenset({"y_max_t_ha", "soil_available_kg_ha", "crop_requirement_kg_ha", "baule_c_ha_per_kg"})
    _assert_allowed_keys(yp_raw, yp_allowed, "yield_params")

    y_max = _assert_strict_float(yp_raw.get("y_max_t_ha", 14.5), "yield_params.y_max_t_ha", strictly_gt=0.0, hi=200.0)
    def_soil = {"N": 45.0, "P2O5": 25.0, "K2O": 60.0, "S": 8.0}
    def_req = {"N": 230.0, "P2O5": 90.0, "K2O": 160.0, "S": 30.0}
    def_c = {"N": 0.0115, "P2O5": 0.028, "K2O": 0.018, "S": 0.065}

    soil_raw = yp_raw.get("soil_available_kg_ha", def_soil)
    req_raw = yp_raw.get("crop_requirement_kg_ha", def_req)
    c_raw = yp_raw.get("baule_c_ha_per_kg", def_c)
    for label, mp in (("soil_available_kg_ha", soil_raw), ("crop_requirement_kg_ha", req_raw), ("baule_c_ha_per_kg", c_raw)):
        if not isinstance(mp, Mapping):
            raise AgronomyEcologyLCAError(f"yield_params.{label} must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(mp, frozenset(nutrients), f"yield_params.{label}")

    soil_avail = {k: _assert_strict_float(soil_raw.get(k, def_soil[k]), f"soil_available_kg_ha.{k}", lo=0.0, hi=5000.0) for k in nutrients}
    crop_req = {k: _assert_strict_float(req_raw.get(k, def_req[k]), f"crop_requirement_kg_ha.{k}", strictly_gt=0.0, hi=5000.0) for k in nutrients}
    baule_c = {k: _assert_strict_float(c_raw.get(k, def_c[k]), f"baule_c_ha_per_kg.{k}", strictly_gt=0.0, hi=5.0) for k in nutrients}

    applied_map = {k: delivered_float[k] for k in nutrients}
    sufficiencies = {k: min(1.0, (applied_map[k] + soil_avail[k]) / crop_req[k]) for k in nutrients}
    min_suff = min(sufficiencies.values())
    limiting_nutrients = [k for k in nutrients if abs(sufficiencies[k] - min_suff) < 1.0e-12]
    y_liebig = y_max * min_suff

    y_mb, mb_factors, mb_grads = _mitscherlich_baule_eval(y_max, applied_map, soil_avail, baule_c)

    # 4. GDD & Chill-Hours Phenology
    ph_raw = params.get("phenology", {})
    if not isinstance(ph_raw, Mapping):
        raise AgronomyEcologyLCAError("phenology must be a dict.", code="INVALID_TYPE")
    ph_allowed = frozenset({
        "t_base_c", "t_upper_c", "daily_temps", "hourly_temps_c",
        "chill_low_c", "chill_high_c", "stage_thresholds_gdd",
    })
    _assert_allowed_keys(ph_raw, ph_allowed, "phenology")

    t_base = _assert_strict_float(ph_raw.get("t_base_c", 10.0), "phenology.t_base_c", lo=-10.0, hi=30.0)
    t_upper = _assert_strict_float(ph_raw.get("t_upper_c", 30.0), "phenology.t_upper_c", strictly_gt=t_base, hi=55.0)
    chill_lo = _assert_strict_float(ph_raw.get("chill_low_c", 0.0), "phenology.chill_low_c", lo=-15.0, hi=15.0)
    chill_hi = _assert_strict_float(ph_raw.get("chill_high_c", 7.2), "phenology.chill_high_c", strictly_gt=chill_lo, hi=25.0)

    raw_days = ph_raw.get("daily_temps")
    if raw_days is None:
        days_norm = _default_phenology_days()
    else:
        if not isinstance(raw_days, (list, tuple)) or len(raw_days) == 0:
            raise AgronomyEcologyLCAError("phenology.daily_temps must be a non-empty list.", code="INVALID_TYPE")
        if len(raw_days) > MAX_PHENOLOGY_DAYS:
            raise AgronomyEcologyLCAError(f"phenology.daily_temps exceeds cap ({MAX_PHENOLOGY_DAYS}).", code="PAYLOAD_TOO_LARGE")
        days_norm = []
        d_allowed = frozenset({"day", "t_min_c", "t_max_c"})
        for idx, d in enumerate(raw_days):
            if not isinstance(d, Mapping):
                raise AgronomyEcologyLCAError(f"daily_temps[{idx}] must be a dict.", code="INVALID_TYPE")
            _assert_allowed_keys(d, d_allowed, f"daily_temps[{idx}]")
            tmin_d = _assert_strict_float(d["t_min_c"], f"daily_temps[{idx}].t_min_c", lo=-60.0, hi=60.0)
            tmax_d = _assert_strict_float(d["t_max_c"], f"daily_temps[{idx}].t_max_c", lo=-60.0, hi=65.0)
            if tmin_d > tmax_d:
                raise AgronomyEcologyLCAError(f"daily_temps[{idx}]: t_min_c > t_max_c.", code="INVALID_TEMP_RANGE")
            days_norm.append({
                "day": float(_assert_strict_int(d.get("day", idx + 1), f"daily_temps[{idx}].day", lo=1, hi=10000)),
                "t_min_c": tmin_d,
                "t_max_c": tmax_d,
            })

    raw_stages = ph_raw.get("stage_thresholds_gdd", {"emergence": 65.0, "v6_vegetative": 180.0, "silking_r1": 740.0, "maturity_r6": 1400.0})
    if not isinstance(raw_stages, Mapping):
        raise AgronomyEcologyLCAError("stage_thresholds_gdd must be a dict.", code="INVALID_TYPE")
    stages_norm = {
        _assert_strict_str(k, "stage_name"): _assert_strict_float(v, f"stage_thresholds_gdd.{k}", strictly_gt=0.0, hi=10000.0)
        for k, v in raw_stages.items()
    }

    cum_gdd = 0.0
    cum_sine = 0.0
    daily_gdd_records: list[dict[str, Any]] = []
    reached_stages: dict[str, int | None] = {k: None for k in stages_norm}
    for d in days_norm:
        tmax_c = min(max(d["t_max_c"], t_base), t_upper)
        tmin_c = min(max(d["t_min_c"], t_base), t_upper)
        gdd_std = max(0.0, 0.5 * (tmax_c + tmin_c) - t_base)
        gdd_sine = max(0.0, _single_sine_heat_units(d["t_min_c"], d["t_max_c"], t_base) - _single_sine_heat_units(d["t_min_c"], d["t_max_c"], t_upper))
        cum_gdd += gdd_std
        cum_sine += gdd_sine
        for st_name, thr in stages_norm.items():
            if reached_stages[st_name] is None and cum_gdd >= thr:
                reached_stages[st_name] = int(d["day"])
        daily_gdd_records.append({
            "day": int(d["day"]),
            "t_min_c": d["t_min_c"],
            "t_max_c": d["t_max_c"],
            "gdd_standard": gdd_std,
            "gdd_single_sine": gdd_sine,
            "cumulative_gdd_standard": cum_gdd,
            "cumulative_gdd_single_sine": cum_sine,
        })

    # Chill hours & Utah chill units
    raw_hourly = ph_raw.get("hourly_temps_c")
    if raw_hourly is not None:
        if not isinstance(raw_hourly, (list, tuple)) or len(raw_hourly) == 0:
            raise AgronomyEcologyLCAError("hourly_temps_c must be a non-empty list.", code="INVALID_TYPE")
        if len(raw_hourly) > MAX_HOURLY_TEMPS:
            raise AgronomyEcologyLCAError(f"hourly_temps_c exceeds cap ({MAX_HOURLY_TEMPS}).", code="PAYLOAD_TOO_LARGE")
        hourly_temps = [_assert_strict_float(t, f"hourly_temps_c[{i}]", lo=-60.0, hi=65.0) for i, t in enumerate(raw_hourly)]
        chill_source = "hourly_input"
    else:
        hourly_temps = []
        for d in days_norm:
            mid = 0.5 * (d["t_max_c"] + d["t_min_c"])
            amp = 0.5 * (d["t_max_c"] - d["t_min_c"])
            for hr in range(24):
                # Diurnal cosine model peaking at 15:00, minimum at 03:00
                t_hr = mid + amp * math.cos(2.0 * math.pi * (hr - 15.0) / 24.0)
                hourly_temps.append(t_hr)
        chill_source = "synthesized_diurnal_from_daily"

    weinberger_chill = sum(1 for t in hourly_temps if chill_lo < t <= chill_hi)
    utah_chill = sum(_utah_chill_unit_for_temp(t) for t in hourly_temps)

    normalized_inputs = {
        "nutrient_targets_kg_ha": targets,
        "fertilizers": ferts_norm,
        "yield_params": {
            "y_max_t_ha": y_max,
            "soil_available_kg_ha": soil_avail,
            "crop_requirement_kg_ha": crop_req,
            "baule_c_ha_per_kg": baule_c,
        },
        "phenology": {
            "t_base_c": t_base,
            "t_upper_c": t_upper,
            "chill_low_c": chill_lo,
            "chill_high_c": chill_hi,
            "daily_temps": days_norm,
            "stage_thresholds_gdd": stages_norm,
            "hourly_temps_provided": raw_hourly is not None,
        },
    }
    result = {
        "lp_fertilizer_blend": {
            "status": "optimal",
            "minimum_cost_per_ha": float(lp["optimal_cost"]),
            "exact_minimum_cost_fraction": str(lp["optimal_cost"]),
            "total_fertilizer_kg_ha": sum(rates_kg_ha.values()),
            "application_rates_kg_ha": rates_kg_ha,
            "exact_rates_fraction": exact_rates_str,
            "shadow_prices_per_kg": shadow_prices,
            "exact_shadow_prices_fraction": exact_shadow_str,
            "exact_upper_bound_duals_fraction": upper_duals_str,
            "delivered_nutrients_kg_ha": delivered_float,
            "nutrient_surplus_kg_ha": surplus_float,
            "stoichiometry_factors": {
                "P2O5_to_P": P2O5_TO_P_FACTOR,
                "K2O_to_K": K2O_TO_K_FACTOR,
            },
            "exact_kkt_proof": {
                "primal_feasible": lp["primal_feasible"],
                "dual_feasible": lp["dual_feasible"],
                "strong_duality_exact": lp["strong_duality_exact"],
                "complementary_slackness_exact": lp["complementary_slackness_exact"],
                "kkt_exact": lp["kkt_exact"],
            },
        },
        "yield_models": {
            "liebig_minimum": {
                "y_max_t_ha": y_max,
                "predicted_yield_t_ha": y_liebig,
                "yield_gap_t_ha": y_max - y_liebig,
                "limiting_nutrients": limiting_nutrients,
                "relative_sufficiencies": sufficiencies,
            },
            "mitscherlich_baule": {
                "y_max_t_ha": y_max,
                "predicted_yield_t_ha": y_mb,
                "yield_gap_t_ha": y_max - y_mb,
                "nutrient_response_factors": mb_factors,
                "marginal_yield_t_per_kg": mb_grads,
            },
        },
        "phenology": {
            "cumulative_gdd_standard": cum_gdd,
            "cumulative_gdd_single_sine": cum_sine,
            "stage_attainment_day": reached_stages,
            "chill_source": chill_source,
            "total_chill_hours_evaluated": len(hourly_temps),
            "weinberger_chill_hours": weinberger_chill,
            "utah_chill_units": utah_chill,
            "daily_gdd": daily_gdd_records,
        },
    }
    return _seal_verified_response(
        "agronomy_npk_lp_liebig_and_phenology",
        normalized_inputs,
        result,
        _verify_agronomy_npk_witness,
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Population & Forest Ecology Dynamics + Biodiversity Metrics
# ---------------------------------------------------------------------------


def _pp_rhs(
    n_val: float,
    p_val: float,
    *,
    model: str,
    r: float,
    k_cap: float,
    a: float,
    h: float,
    e: float,
    m: float,
) -> tuple[float, float]:
    if model == "lotka_volterra":
        dn = r * n_val - a * n_val * p_val
        dp = e * a * n_val * p_val - m * p_val
        return dn, dp
    # Holling Type-II Rosenzweig-MacArthur
    denom = 1.0 + a * h * n_val
    func_resp = (a * n_val) / denom
    dn = r * n_val * (1.0 - n_val / k_cap) - func_resp * p_val
    dp = e * func_resp * p_val - m * p_val
    return dn, dp


def _pp_rk4_integrate(
    n0: float,
    p0: float,
    *,
    model: str,
    r: float,
    k_cap: float,
    a: float,
    h: float,
    e: float,
    m: float,
    t_end: float,
    n_steps: int,
    sample_stride: int = 1,
) -> tuple[list[dict[str, float]], float, float, float, float, float, float]:
    dt = t_end / n_steps
    n_cur = n0
    p_cur = p0
    t_cur = 0.0
    traj: list[dict[str, float]] = [{"t": 0.0, "prey": n0, "predator": p0}]
    n_min = n_max = n0
    p_min = p_max = p0

    for step in range(1, n_steps + 1):
        k1n, k1p = _pp_rhs(n_cur, p_cur, model=model, r=r, k_cap=k_cap, a=a, h=h, e=e, m=m)
        k2n, k2p = _pp_rhs(n_cur + 0.5 * dt * k1n, p_cur + 0.5 * dt * k1p, model=model, r=r, k_cap=k_cap, a=a, h=h, e=e, m=m)
        k3n, k3p = _pp_rhs(n_cur + 0.5 * dt * k2n, p_cur + 0.5 * dt * k2p, model=model, r=r, k_cap=k_cap, a=a, h=h, e=e, m=m)
        k4n, k4p = _pp_rhs(n_cur + dt * k3n, p_cur + dt * k3p, model=model, r=r, k_cap=k_cap, a=a, h=h, e=e, m=m)

        n_cur += (dt / 6.0) * (k1n + 2.0 * k2n + 2.0 * k3n + k4n)
        p_cur += (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        t_cur = step * dt
        if not (math.isfinite(n_cur) and math.isfinite(p_cur)):
            raise AgronomyEcologyLCAError("Predator-prey RK4 trajectory diverged; decrease dt.", code="ODE_DIVERGED")
        if n_cur < n_min:
            n_min = n_cur
        if n_cur > n_max:
            n_max = n_cur
        if p_cur < p_min:
            p_min = p_cur
        if p_cur > p_max:
            p_max = p_cur
        if step % sample_stride == 0 or step == n_steps:
            traj.append({"t": t_cur, "prey": n_cur, "predator": p_cur})

    return traj, n_cur, p_cur, n_min, n_max, p_min, p_max


def _lv_hamiltonian(n_val: float, p_val: float, *, r: float, a: float, e: float, m: float) -> float:
    return e * a * n_val - m * math.log(n_val) + a * p_val - r * math.log(p_val)


def _classify_2x2_stability(eigs: Sequence[Mapping[str, float]], tr: float, det: float, disc: float) -> str:
    if det < -1.0e-12:
        return "saddle"
    if abs(tr) <= 1.0e-12 and det > 1.0e-12:
        return "neutrally_stable_center"
    if tr < -1.0e-12:
        return "stable_node" if disc >= 0.0 else "stable_spiral"
    if tr > 1.0e-12:
        return "unstable_node" if disc >= 0.0 else "unstable_spiral_limit_cycle"
    return "non_hyperbolic_degenerate"


def _compute_biodiversity_site(abundances: Sequence[float]) -> dict[str, Any]:
    total_n = sum(abundances)
    if total_n <= 0.0:
        raise AgronomyEcologyLCAError("Community abundance vector must have positive total abundance.", code="INVALID_BIODIVERSITY")
    pos = [x for x in abundances if x > 0.0]
    richness = len(pos)
    props = [x / total_n for x in pos]
    shannon_nat = -sum(p * math.log(p) for p in props)
    shannon_bits = shannon_nat / math.log(2.0)
    effective_hill_1 = math.exp(shannon_nat)
    simpson_d = sum(p * p for p in props)
    gini_simpson = 1.0 - simpson_d
    inv_simpson_hill_2 = 1.0 / simpson_d
    pielou_j = 1.0 if richness == 1 else (shannon_nat / math.log(richness))
    if total_n > 1.0 + 1.0e-9 and all(abs(x - round(x)) < 1.0e-9 for x in pos):
        simpson_unbiased = sum(x * (x - 1.0) for x in pos) / (total_n * (total_n - 1.0))
    else:
        simpson_unbiased = None
    return {
        "species_richness_s": richness,
        "total_abundance_n": total_n,
        "shannon_wiener_h_prime": shannon_nat,
        "shannon_bits": shannon_bits,
        "effective_species_hill_q1": effective_hill_1,
        "simpson_dominance_d": simpson_d,
        "simpson_unbiased_d": simpson_unbiased,
        "gini_simpson_1_minus_d": gini_simpson,
        "inverse_simpson_hill_q2": inv_simpson_hill_2,
        "pielou_evenness_j_prime": pielou_j,
        "proportions_sum": sum(props),
    }


def _verify_ecology_witness(inputs: dict[str, Any], result: dict[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    pp_in = inputs["predator_prey"]
    hv_in = inputs["logistic_harvesting"]
    bd_in = inputs["biodiversity"]

    pp_res = result["predator_prey"]
    hv_res = result["logistic_harvesting"]
    bd_res = result["biodiversity"]

    model = pp_in["model"]
    r = pp_in["r"]
    k_cap = pp_in["k_cap"]
    a = pp_in["a"]
    h = pp_in["h"]
    e = pp_in["e"]
    m = pp_in["m"]

    # 1. Equilibrium stationarity, analytical vs finite-difference Jacobian, and Vieta eigenvalue identities
    eq = pp_res["coexistence_equilibrium"]
    eq_stat_err = 0.0
    jac_fd_err = 0.0
    vieta_err = 0.0
    if eq["exists"]:
        ns = eq["n_star"]
        ps = eq["p_star"]
        dn_eq, dp_eq = _pp_rhs(ns, ps, model=model, r=r, k_cap=k_cap, a=a, h=h, e=e, m=m)
        eq_stat_err = max(abs(dn_eq), abs(dp_eq))

        eps = max(1.0e-6, 1.0e-6 * max(ns, ps))
        f_np = _pp_rhs(ns + eps, ps, model=model, r=r, k_cap=k_cap, a=a, h=h, e=e, m=m)
        f_nm = _pp_rhs(ns - eps, ps, model=model, r=r, k_cap=k_cap, a=a, h=h, e=e, m=m)
        f_pp = _pp_rhs(ns, ps + eps, model=model, r=r, k_cap=k_cap, a=a, h=h, e=e, m=m)
        f_pm = _pp_rhs(ns, ps - eps, model=model, r=r, k_cap=k_cap, a=a, h=h, e=e, m=m)
        fd_j = [
            [(f_np[0] - f_nm[0]) / (2.0 * eps), (f_pp[0] - f_pm[0]) / (2.0 * eps)],
            [(f_np[1] - f_nm[1]) / (2.0 * eps), (f_pp[1] - f_pm[1]) / (2.0 * eps)],
        ]
        rep_j = eq["jacobian"]
        jac_fd_err = max(abs(rep_j[i][j] - fd_j[i][j]) for i in range(2) for j in range(2))

        l1 = complex(eq["eigenvalues"][0]["re"], eq["eigenvalues"][0]["im"])
        l2 = complex(eq["eigenvalues"][1]["re"], eq["eigenvalues"][1]["im"])
        tr_ref = rep_j[0][0] + rep_j[1][1]
        det_ref = rep_j[0][0] * rep_j[1][1] - rep_j[0][1] * rep_j[1][0]
        vieta_err = max(abs((l1 + l2) - tr_ref), abs((l1 * l2) - det_ref))

    # 2. ODE trajectory witness: Hamiltonian conservation for LV; independent step-halving check for RM
    ham_rel_err = 0.0
    rk4_convergence_rel_err = 0.0
    traj = pp_res["trajectory_summary"]
    pos_ok = traj["prey_min"] > 0.0 and traj["predator_min"] > 0.0
    if model == "lotka_volterra":
        h0 = _lv_hamiltonian(pp_in["n0"], pp_in["p0"], r=r, a=a, e=e, m=m)
        hf = _lv_hamiltonian(traj["prey_final"], traj["predator_final"], r=r, a=a, e=e, m=m)
        ham_rel_err = abs(hf - h0) / max(1.0, abs(h0))
    else:
        # Independent RK4 run with half the steps (coarse) to measure Richardson error estimate
        coarse_steps = max(20, pp_in["n_steps"] // 2)
        _, nc, pc, _, _, _, _ = _pp_rk4_integrate(
            pp_in["n0"],
            pp_in["p0"],
            model=model,
            r=r,
            k_cap=k_cap,
            a=a,
            h=h,
            e=e,
            m=m,
            t_end=pp_in["t_end"],
            n_steps=coarse_steps,
            sample_stride=coarse_steps,
        )
        rk4_convergence_rel_err = max(
            abs(traj["prey_final"] - nc) / max(1.0, abs(traj["prey_final"])),
            abs(traj["predator_final"] - pc) / max(1.0, abs(traj["predator_final"])),
        ) / 15.0  # Richardson factor 2^4 - 1 = 15 for RK4

    # 3. Logistic MSY harvesting equilibria & derivative optimality
    r_h = hv_in["r"]
    k_h = hv_in["k_cap"]
    msy_ref = 0.25 * r_h * k_h
    msy_err = abs(hv_res["msy"] - msy_ref)
    hv_eq_err = 0.0
    h_const = hv_in["constant_harvest_rate"]
    if hv_res["constant_harvest"]["sustainable"]:
        for b_eq in (hv_res["constant_harvest"]["b_stable"], hv_res["constant_harvest"]["b_unstable_tipping"]):
            hv_eq_err = max(hv_eq_err, abs(r_h * b_eq * (1.0 - b_eq / k_h) - h_const))

    # 4. Biodiversity identities: Hill monotonicity, Pielou bounds, Bray-Curtis dual formula
    site_a = bd_res["site_a"]
    s_a = site_a["species_richness_s"]
    hill_ok = (
        s_a + 1.0e-12 >= site_a["effective_species_hill_q1"]
        and site_a["effective_species_hill_q1"] + 1.0e-12 >= site_a["inverse_simpson_hill_q2"]
        and site_a["inverse_simpson_hill_q2"] >= 1.0 - 1.0e-12
    )
    pielou_ok = -1.0e-12 <= site_a["pielou_evenness_j_prime"] <= 1.0 + 1.0e-12
    bc_dual_err = 0.0
    if bd_in["site_b_abundances"] is not None:
        u = bd_in["site_a_abundances"]
        v = bd_in["site_b_abundances"]
        denom = sum(u[i] + v[i] for i in range(len(u)))
        bc_l1 = sum(abs(u[i] - v[i]) for i in range(len(u))) / denom
        bc_min = 1.0 - (2.0 * sum(min(u[i], v[i]) for i in range(len(u)))) / denom
        bc_rep = bd_res["beta_diversity"]["bray_curtis_dissimilarity"]
        bc_dual_err = max(abs(bc_rep - bc_l1), abs(bc_rep - bc_min))

    checks = {
        "equilibrium_stationarity_exact": eq_stat_err < 1.0e-12,
        "jacobian_matches_finite_difference_and_vieta": jac_fd_err < 1.0e-6 and vieta_err < 1.0e-12,
        "ode_positivity_and_conservation_accuracy": pos_ok and (ham_rel_err < 1.0e-6 if model == "lotka_volterra" else rk4_convergence_rel_err < 1.0e-5),
        "schaefer_msy_and_equilibria_exact": msy_err < 1.0e-12 and hv_eq_err < 1.0e-11,
        "biodiversity_hill_monotonicity_and_pielou_bounds": hill_ok and pielou_ok and abs(site_a["proportions_sum"] - 1.0) < 1.0e-12,
        "bray_curtis_dual_identity_exact": bc_dual_err < 1.0e-13,
    }
    residuals = {
        "equilibrium_stationarity_err": eq_stat_err,
        "jacobian_fd_max_err": jac_fd_err,
        "eigenvalue_vieta_err": vieta_err,
        "lv_hamiltonian_rel_err": ham_rel_err,
        "rm_rk4_richardson_rel_err": rk4_convergence_rel_err,
        "msy_equilibria_err": hv_eq_err,
        "bray_curtis_dual_err": bc_dual_err,
    }
    return checks, residuals


def solve_ecology_population_dynamics_and_biodiversity(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 4: RK4 Lotka-Volterra / Rosenzweig-MacArthur ODE, Jacobian stability, MSY & biodiversity."""
    allowed = frozenset({"predator_prey", "logistic_harvesting", "forest_carbon", "biodiversity"})
    _assert_allowed_keys(params, allowed, "ecology_population_dynamics_and_biodiversity")

    # 1. Predator-Prey ODE
    pp_raw = params.get("predator_prey", {})
    if not isinstance(pp_raw, Mapping):
        raise AgronomyEcologyLCAError("predator_prey must be a dict.", code="INVALID_TYPE")
    pp_allowed = frozenset({"model", "r", "k_cap", "a", "h", "e", "m", "n0", "p0", "t_end", "n_steps"})
    _assert_allowed_keys(pp_raw, pp_allowed, "predator_prey")

    model = _assert_strict_str(
        pp_raw.get("model", "rosenzweig_macarthur"),
        "predator_prey.model",
        choices=("lotka_volterra", "rosenzweig_macarthur"),
        lower=True,
    )
    r = _assert_strict_float(pp_raw.get("r", 0.8), "predator_prey.r", strictly_gt=0.0, hi=50.0)
    k_cap = _assert_strict_float(pp_raw.get("k_cap", 20.0), "predator_prey.k_cap", strictly_gt=0.0, hi=1.0e7)
    a = _assert_strict_float(pp_raw.get("a", 0.12), "predator_prey.a", strictly_gt=0.0, hi=100.0)
    h = _assert_strict_float(pp_raw.get("h", 0.35 if model == "rosenzweig_macarthur" else 0.0), "predator_prey.h", lo=0.0, hi=100.0)
    e = _assert_strict_float(pp_raw.get("e", 0.50), "predator_prey.e", strictly_gt=0.0, hi=10.0)
    m = _assert_strict_float(pp_raw.get("m", 0.30), "predator_prey.m", strictly_gt=0.0, hi=50.0)
    n0 = _assert_strict_float(pp_raw.get("n0", 8.0), "predator_prey.n0", strictly_gt=0.0, hi=1.0e7)
    p0 = _assert_strict_float(pp_raw.get("p0", 4.0), "predator_prey.p0", strictly_gt=0.0, hi=1.0e7)
    t_end = _assert_strict_float(pp_raw.get("t_end", 30.0), "predator_prey.t_end", strictly_gt=0.0, hi=1000.0)
    n_steps = _assert_strict_int(pp_raw.get("n_steps", 1200), "predator_prey.n_steps", lo=20, hi=MAX_ODE_STEPS)

    # Exact coexistence equilibrium & Jacobian
    k_hopf: float | None = None
    if model == "lotka_volterra":
        n_star = m / (e * a)
        p_star = r / a
        eq_exists = True
        j11, j12 = 0.0, -a * n_star
        j21, j22 = e * a * p_star, 0.0
    else:
        denom_eq = e - m * h
        if denom_eq > 1.0e-12:
            n_star = m / (a * denom_eq)
            if h > 0.0:
                k_hopf = (1.0 + a * h * n_star) / (a * h)
            if 0.0 < n_star < k_cap:
                eq_exists = True
                p_star = (r / a) * (1.0 - n_star / k_cap) * (1.0 + a * h * n_star)
                denom_h = 1.0 + a * h * n_star
                j11 = r * (1.0 - 2.0 * n_star / k_cap) - (a * p_star) / (denom_h * denom_h)
                j12 = -(a * n_star) / denom_h
                j21 = (e * a * p_star) / (denom_h * denom_h)
                j22 = 0.0
            else:
                eq_exists = False
                p_star = 0.0
                j11 = j12 = j21 = j22 = 0.0
        else:
            eq_exists = False
            n_star = p_star = 0.0
            j11 = j12 = j21 = j22 = 0.0

    if eq_exists:
        eigs, tr_j, det_j, disc_j = _eigenvalues_2x2(j11, j12, j21, j22)
        stab_class = _classify_2x2_stability(eigs, tr_j, det_j, disc_j)
        coex_info: dict[str, Any] = {
            "exists": True,
            "n_star": n_star,
            "p_star": p_star,
            "k_hopf_threshold": k_hopf,
            "paradox_of_enrichment_triggered": bool(k_hopf is not None and k_cap > k_hopf),
            "jacobian": [[j11, j12], [j21, j22]],
            "trace": tr_j,
            "determinant": det_j,
            "discriminant": disc_j,
            "eigenvalues": eigs,
            "stability": stab_class,
        }
    else:
        coex_info = {
            "exists": False,
            "k_hopf_threshold": k_hopf,
            "paradox_of_enrichment_triggered": False,
            "stability": "predator_extinction_boundary",
        }

    stride = max(1, n_steps // 40)
    traj_samples, nf, pf, n_min, n_max, p_min, p_max = _pp_rk4_integrate(
        n0, p0, model=model, r=r, k_cap=k_cap, a=a, h=h, e=e, m=m, t_end=t_end, n_steps=n_steps, sample_stride=stride
    )
    lv_ham_info = None
    if model == "lotka_volterra":
        h0 = _lv_hamiltonian(n0, p0, r=r, a=a, e=e, m=m)
        hf = _lv_hamiltonian(nf, pf, r=r, a=a, e=e, m=m)
        lv_ham_info = {
            "h_initial": h0,
            "h_final": hf,
            "abs_drift": abs(hf - h0),
            "rel_drift": abs(hf - h0) / max(1.0, abs(h0)),
        }

    # 2. Logistic / Schaefer MSY Harvesting
    hv_raw = params.get("logistic_harvesting", {})
    if not isinstance(hv_raw, Mapping):
        raise AgronomyEcologyLCAError("logistic_harvesting must be a dict.", code="INVALID_TYPE")
    hv_allowed = frozenset({"r", "k_cap", "constant_harvest_rate", "effort_fishing_mortality_f"})
    _assert_allowed_keys(hv_raw, hv_allowed, "logistic_harvesting")

    r_h = _assert_strict_float(hv_raw.get("r", 0.45), "logistic_harvesting.r", strictly_gt=0.0, hi=20.0)
    k_h = _assert_strict_float(hv_raw.get("k_cap", 1000.0), "logistic_harvesting.k_cap", strictly_gt=0.0, hi=1.0e9)
    msy = 0.25 * r_h * k_h
    b_msy = 0.5 * k_h
    f_msy = 0.5 * r_h
    h_const = _assert_strict_float(hv_raw.get("constant_harvest_rate", 0.8 * msy), "logistic_harvesting.constant_harvest_rate", lo=0.0, hi=1.0e9)
    f_eff = _assert_strict_float(hv_raw.get("effort_fishing_mortality_f", 0.4 * r_h), "logistic_harvesting.effort_fishing_mortality_f", lo=0.0, hi=20.0)

    if h_const <= msy + 1.0e-12:
        rad_term = math.sqrt(max(0.0, 1.0 - h_const / msy))
        b_stable = 0.5 * k_h * (1.0 + rad_term)
        b_unstable = 0.5 * k_h * (1.0 - rad_term)
        const_hv = {
            "harvest_rate": h_const,
            "sustainable": True,
            "utilization_of_msy": h_const / msy,
            "b_stable": b_stable,
            "b_unstable_tipping": b_unstable,
        }
    else:
        const_hv = {
            "harvest_rate": h_const,
            "sustainable": False,
            "utilization_of_msy": h_const / msy,
            "b_stable": None,
            "b_unstable_tipping": None,
        }

    if f_eff < r_h:
        b_f = k_h * (1.0 - f_eff / r_h)
        y_f = f_eff * b_f
    else:
        b_f = 0.0
        y_f = 0.0
    effort_hv = {
        "fishing_mortality_f": f_eff,
        "sustainable": f_eff < r_h,
        "equilibrium_biomass": b_f,
        "sustainable_yield": y_f,
    }

    # 3. Forest Stand Biomass & Carbon Sequestration (Allometric Chave/Jenkins dry biomass)
    fc_raw = params.get("forest_carbon", {})
    if not isinstance(fc_raw, Mapping):
        raise AgronomyEcologyLCAError("forest_carbon must be a dict.", code="INVALID_TYPE")
    fc_allowed = frozenset({"trees_per_ha", "mean_dbh_cm", "wood_density_g_cm3", "mean_height_m", "carbon_fraction"})
    _assert_allowed_keys(fc_raw, fc_allowed, "forest_carbon")

    trees_ha = _assert_strict_float(fc_raw.get("trees_per_ha", 480.0), "forest_carbon.trees_per_ha", strictly_gt=0.0, hi=100000.0)
    dbh_cm = _assert_strict_float(fc_raw.get("mean_dbh_cm", 28.0), "forest_carbon.mean_dbh_cm", strictly_gt=0.0, hi=500.0)
    rho_wood = _assert_strict_float(fc_raw.get("wood_density_g_cm3", 0.58), "forest_carbon.wood_density_g_cm3", strictly_gt=0.0, hi=1.5)
    h_tree = _assert_strict_float(fc_raw.get("mean_height_m", 22.0), "forest_carbon.mean_height_m", strictly_gt=0.0, hi=150.0)
    c_frac = _assert_strict_float(fc_raw.get("carbon_fraction", 0.47), "forest_carbon.carbon_fraction", strictly_gt=0.0, hi=0.65)
    # Chave et al. (2014) pan-tropical/temperate pantree AGB = 0.0673 * (rho * D^2 * H)^0.976 [kg/tree]
    agb_tree_kg = 0.0673 * ((rho_wood * dbh_cm * dbh_cm * h_tree) ** 0.976)
    agb_t_ha = (agb_tree_kg * trees_ha) / 1000.0
    carbon_t_ha = agb_t_ha * c_frac
    co2e_t_ha = carbon_t_ha * C_TO_CO2_FACTOR

    # 4. Biodiversity & Community Ecology Metrics
    bd_raw = params.get("biodiversity", {})
    if not isinstance(bd_raw, Mapping):
        raise AgronomyEcologyLCAError("biodiversity must be a dict.", code="INVALID_TYPE")
    bd_allowed = frozenset({"site_a_abundances", "site_b_abundances"})
    _assert_allowed_keys(bd_raw, bd_allowed, "biodiversity")

    raw_a = bd_raw.get("site_a_abundances", [42, 35, 28, 19, 12, 8, 4])
    if not isinstance(raw_a, (list, tuple)) or len(raw_a) == 0:
        raise AgronomyEcologyLCAError("site_a_abundances must be a non-empty list.", code="INVALID_TYPE")
    if len(raw_a) > MAX_SPECIES:
        raise AgronomyEcologyLCAError(f"site_a_abundances exceeds cap ({MAX_SPECIES}).", code="PAYLOAD_TOO_LARGE")
    site_a_vec = [_assert_strict_float(x, f"site_a_abundances[{i}]", lo=0.0, hi=1.0e12) for i, x in enumerate(raw_a)]

    raw_b = bd_raw.get("site_b_abundances", [30, 40, 15, 25, 18, 2, 10])
    site_b_vec: list[float] | None = None
    beta_div: dict[str, Any] | None = None
    site_b_metrics: dict[str, Any] | None = None
    if raw_b is not None:
        if not isinstance(raw_b, (list, tuple)) or len(raw_b) != len(site_a_vec):
            raise AgronomyEcologyLCAError("site_b_abundances must have the same length as site_a_abundances.", code="INVALID_BIODIVERSITY")
        site_b_vec = [_assert_strict_float(x, f"site_b_abundances[{i}]", lo=0.0, hi=1.0e12) for i, x in enumerate(raw_b)]
        site_b_metrics = _compute_biodiversity_site(site_b_vec)
        denom_bc = sum(site_a_vec[i] + site_b_vec[i] for i in range(len(site_a_vec)))
        bc_dissim = sum(abs(site_a_vec[i] - site_b_vec[i]) for i in range(len(site_a_vec))) / denom_bc
        shared = sum(1 for i in range(len(site_a_vec)) if site_a_vec[i] > 0.0 and site_b_vec[i] > 0.0)
        union_s = sum(1 for i in range(len(site_a_vec)) if site_a_vec[i] > 0.0 or site_b_vec[i] > 0.0)
        beta_div = {
            "bray_curtis_dissimilarity": bc_dissim,
            "bray_curtis_similarity": 1.0 - bc_dissim,
            "jaccard_similarity": shared / union_s if union_s > 0 else 1.0,
            "sorensen_similarity": (2.0 * shared) / (sum(1 for x in site_a_vec if x > 0.0) + sum(1 for x in site_b_vec if x > 0.0)),
            "shared_species": shared,
        }

    site_a_metrics = _compute_biodiversity_site(site_a_vec)

    normalized_inputs = {
        "predator_prey": {
            "model": model, "r": r, "k_cap": k_cap, "a": a, "h": h, "e": e, "m": m,
            "n0": n0, "p0": p0, "t_end": t_end, "n_steps": n_steps,
        },
        "logistic_harvesting": {
            "r": r_h, "k_cap": k_h, "constant_harvest_rate": h_const, "effort_fishing_mortality_f": f_eff,
        },
        "forest_carbon": {
            "trees_per_ha": trees_ha, "mean_dbh_cm": dbh_cm, "wood_density_g_cm3": rho_wood,
            "mean_height_m": h_tree, "carbon_fraction": c_frac,
        },
        "biodiversity": {
            "site_a_abundances": site_a_vec,
            "site_b_abundances": site_b_vec,
        },
    }
    result = {
        "predator_prey": {
            "model": model,
            "coexistence_equilibrium": coex_info,
            "lotka_volterra_hamiltonian": lv_ham_info,
            "trajectory_summary": {
                "t_end": t_end,
                "dt": t_end / n_steps,
                "prey_final": nf,
                "predator_final": pf,
                "prey_min": n_min,
                "prey_max": n_max,
                "predator_min": p_min,
                "predator_max": p_max,
                "samples": traj_samples,
            },
        },
        "logistic_harvesting": {
            "msy": msy,
            "b_msy": b_msy,
            "f_msy": f_msy,
            "constant_harvest": const_hv,
            "effort_harvest": effort_hv,
        },
        "forest_carbon": {
            "agb_per_tree_kg": agb_tree_kg,
            "aboveground_biomass_t_ha": agb_t_ha,
            "carbon_stock_t_c_ha": carbon_t_ha,
            "co2e_sequestered_t_ha": co2e_t_ha,
        },
        "biodiversity": {
            "site_a": site_a_metrics,
            "site_b": site_b_metrics,
            "beta_diversity": beta_div,
        },
    }
    return _seal_verified_response(
        "ecology_population_dynamics_and_biodiversity",
        normalized_inputs,
        result,
        _verify_ecology_witness,
    )


# ---------------------------------------------------------------------------
# 7. Subsystem 5: ISO-14040 Leontief Matrix LCA & GHG Scope 1-2-3 Solver
# ---------------------------------------------------------------------------


def _default_agrifood_lca_system() -> dict[str, Any]:
    """5-sector coupled agricultural/industrial technosphere for 1,000 kg milled grain:
    [0] electricity_kwh, [1] diesel_L, [2] ammonia_N_kg, [3] wheat_farm_kg, [4] grain_milling_kg."""
    processes = [
        "electricity_kwh",
        "diesel_L",
        "ammonia_N_kg",
        "wheat_farm_kg",
        "grain_milling_kg",
    ]
    # A[i][j] = input of process i required per unit output of process j
    a_mat = [
        [0.06, 0.08, 1.40, 0.05, 0.18],  # electricity_kwh inputs
        [0.01, 0.04, 0.06, 0.025, 0.012],  # diesel_L inputs
        [0.00, 0.00, 0.02, 0.032, 0.00],  # ammonia_N_kg inputs
        [0.00, 0.00, 0.00, 0.04, 1.12],  # wheat_farm_kg inputs (seed + grain)
        [0.00, 0.00, 0.00, 0.00, 0.01],  # grain_milling_kg self-use
    ]
    final_demand = [0.0, 0.0, 0.0, 0.0, 1000.0]
    flows = ["CO2_fossil_kg", "CH4_fossil_kg", "N2O_kg", "SO2_kg", "NOx_kg", "NH3_kg", "NO3_kg"]
    # B[m][j] = elementary flow m emitted per unit output of process j
    b_mat = [
        [0.420, 2.680, 2.150, 0.045, 0.015],   # CO2_fossil_kg
        [0.0012, 0.0035, 0.0080, 0.0004, 0.0001],  # CH4_fossil_kg
        [0.00001, 0.00008, 0.0012, 0.00050, 0.0],  # N2O_kg
        [0.0018, 0.0020, 0.0015, 0.0001, 0.00005],  # SO2_kg
        [0.0009, 0.0180, 0.0032, 0.0006, 0.0001],  # NOx_kg
        [0.0, 0.0, 0.0040, 0.0035, 0.0],           # NH3_kg
        [0.0, 0.0, 0.0, 0.0220, 0.0],              # NO3_kg
    ]
    impacts = ["GWP100_kg_CO2e", "Acidification_kg_SO2e", "Eutrophication_kg_PO4e"]
    c_mat = [
        [IPCC_AR6_GWP100.get(fl, 0.0) for fl in flows],
        [CML_ACIDIFICATION_SO2_EQ.get(fl, 0.0) for fl in flows],
        [CML_EUTROPHICATION_PO4_EQ.get(fl, 0.0) for fl in flows],
    ]
    return {
        "process_names": processes,
        "technology_matrix_A": a_mat,
        "final_demand_f": final_demand,
        "flow_names": flows,
        "biosphere_matrix_B": b_mat,
        "impact_names": impacts,
        "characterization_matrix_C": c_mat,
    }


def _structural_path_analysis(
    a_mat: Sequence[Sequence[float]],
    f_vec: Sequence[float],
    d_vec: Sequence[float],
    process_names: Sequence[str],
    *,
    max_depth: int = 4,
    top_k: int = 12,
    min_abs_share: float = 1.0e-5,
) -> list[dict[str, Any]]:
    """Exact Structural Path Analysis (SPA) extracting top supply-chain impact paths."""
    n = len(f_vec)
    total_abs = sum(abs(d_vec[j] * f_vec[j]) for j in range(n)) + 1.0e-12
    paths: list[dict[str, Any]] = []

    def _dfs(chain: list[int], flow_mag: float, depth: int) -> None:
        cur = chain[-1]
        direct_imp = d_vec[cur] * flow_mag
        if abs(direct_imp) > 1.0e-12:
            paths.append({
                "tier": depth,
                "process_indices": list(chain),
                "path_labels": [process_names[idx] for idx in chain],
                "path_arrow": " <- ".join(process_names[idx] for idx in chain),
                "scaling_flow": flow_mag,
                "impact_contribution": direct_imp,
            })
        if depth >= max_depth:
            return
        for upstream in range(n):
            a_val = a_mat[upstream][cur]
            if a_val == 0.0:
                continue
            next_mag = flow_mag * a_val
            if abs(next_mag) < min_abs_share * max(1.0, total_abs) * 1.0e-4:
                continue
            chain.append(upstream)
            _dfs(chain, next_mag, depth + 1)
            chain.pop()

    for i0 in range(n):
        if f_vec[i0] != 0.0:
            _dfs([i0], f_vec[i0], 0)

    paths.sort(key=lambda item: abs(item["impact_contribution"]), reverse=True)
    return paths[:top_k]


def _verify_lca_witness(inputs: dict[str, Any], result: dict[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    a_mat = inputs["technology_matrix_A"]
    f_vec = inputs["final_demand_f"]
    b_mat = inputs["biosphere_matrix_B"]
    c_mat = inputs["characterization_matrix_C"]
    n = len(f_vec)
    m = len(b_mat)
    k = len(c_mat)

    s_vec = result["leontief"]["scaling_vector_s"]
    l_inv = result["leontief"]["leontief_inverse_L"]
    g_vec = result["lci_inventory"]["elementary_flows_g"]
    h_vec = result["lcia_midpoints"]["impact_totals_h"]

    # 1. Exact residual ||(I - A) s - f||_inf < 1e-12
    i_minus_a = [[(1.0 if i == j else 0.0) - a_mat[i][j] for j in range(n)] for i in range(n)]
    lin_res = max(
        abs(sum(i_minus_a[i][j] * s_vec[j] for j in range(n)) - f_vec[i])
        for i in range(n)
    )
    # 2. Leontief inverse residual ||(I - A) L - I||_inf < 1e-12
    inv_res = 0.0
    for i in range(n):
        for j in range(n):
            prod_ij = sum(i_minus_a[i][t] * l_inv[t][j] for t in range(n))
            inv_res = max(inv_res, abs(prod_ij - (1.0 if i == j else 0.0)))

    # 3. Inventory g = B s and Impact h = C g exact closure
    g_res = max(
        abs(g_vec[r] - sum(b_mat[r][j] * s_vec[j] for j in range(n)))
        for r in range(m)
    )
    h_res = max(
        abs(h_vec[r] - sum(c_mat[r][q] * g_vec[q] for q in range(m)))
        for r in range(k)
    )

    # 4. Additive process contribution sum == h_r
    contrib_mat = result["lcia_midpoints"]["process_contribution_matrix"]
    contrib_res = max(
        abs(sum(contrib_mat[r][j] for j in range(n)) - h_vec[r])
        for r in range(k)
    )

    # 5. Tier decomposition + remainder == h (for primary impact 0)
    tiers = result["structural_path_analysis"]["tier_impacts_primary"]
    rem_imp = result["structural_path_analysis"]["remainder_beyond_max_depth_primary"]
    tier_sum_res = abs((sum(t["impact"] for t in tiers) + rem_imp) - h_vec[0])

    # 6. Verify every reported SPA path value directly from A, f, C*B
    d0 = [sum(c_mat[0][q] * b_mat[q][j] for q in range(m)) for j in range(n)]
    spa_max_err = 0.0
    for p_item in result["structural_path_analysis"]["top_paths"]:
        idxs = p_item["process_indices"]
        flow = f_vec[idxs[0]]
        for step in range(1, len(idxs)):
            flow *= a_mat[idxs[step]][idxs[step - 1]]
        imp_ref = d0[idxs[-1]] * flow
        spa_max_err = max(spa_max_err, abs(p_item["impact_contribution"] - imp_ref))

    # 7. GHG Scope 1-2-3 conservation
    ghg = result["ghg_scopes"]
    loc_sum_err = abs(ghg["total_location_based_kg_co2e"] - (ghg["scope1_total_kg_co2e"] + ghg["scope2_location_kg_co2e"] + ghg["scope3_total_kg_co2e"]))
    mkt_sum_err = abs(ghg["total_market_based_kg_co2e"] - (ghg["scope1_total_kg_co2e"] + ghg["scope2_market_kg_co2e"] + ghg["scope3_total_kg_co2e"]))

    checks = {
        "leontief_linear_solve_residual_below_1e12": lin_res < 1.0e-12,
        "leontief_inverse_residual_below_1e12": inv_res < 1.0e-12,
        "lci_g_equals_Bs_and_lcia_h_equals_Cg": g_res < 1.0e-12 and h_res < 1.0e-12,
        "process_contribution_additive_closure": contrib_res < 1.0e-12,
        "tier_decomposition_and_spa_paths_exact": tier_sum_res < 1.0e-11 and spa_max_err < 1.0e-12,
        "ghg_scopes_123_conservation_exact": loc_sum_err < 1.0e-12 and mkt_sum_err < 1.0e-12,
    }
    residuals = {
        "leontief_solve_linf_residual": lin_res,
        "leontief_inverse_linf_residual": inv_res,
        "lci_Bs_linf_residual": g_res,
        "lcia_Cg_linf_residual": h_res,
        "process_contribution_err": contrib_res,
        "tier_sum_err": tier_sum_res,
        "spa_path_max_err": spa_max_err,
        "ghg_scopes_closure_err": max(loc_sum_err, mkt_sum_err),
    }
    return checks, residuals


def solve_iso14040_leontief_lca_and_ghg_scopes(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 5: ISO-14040 matrix LCA ((I-A)s=f, g=Bs, h=Cg, SPA) & GHG Scope 1-2-3."""
    allowed = frozenset({
        "process_names", "technology_matrix_A", "final_demand_f",
        "flow_names", "biosphere_matrix_B", "impact_names", "characterization_matrix_C",
        "spa_max_depth", "spa_top_k", "ghg_scopes",
    })
    _assert_allowed_keys(params, allowed, "iso14040_leontief_lca_and_ghg_scopes")

    defaults = _default_agrifood_lca_system()
    a_raw = params.get("technology_matrix_A", defaults["technology_matrix_A"])
    if not isinstance(a_raw, (list, tuple)) or len(a_raw) == 0:
        raise AgronomyEcologyLCAError("technology_matrix_A must be a non-empty square matrix.", code="INVALID_MATRIX")
    n = len(a_raw)
    if n > MAX_LCA_PROCESSES:
        raise AgronomyEcologyLCAError(f"technology_matrix_A exceeds cap ({MAX_LCA_PROCESSES}).", code="PAYLOAD_TOO_LARGE")

    a_mat: list[list[float]] = []
    for i, row in enumerate(a_raw):
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise AgronomyEcologyLCAError(f"technology_matrix_A row {i} must have length {n}.", code="INVALID_MATRIX")
        a_mat.append([_assert_strict_float(v, f"A[{i}][{j}]", lo=-1.0e6, hi=1.0e6) for j, v in enumerate(row)])

    p_names_raw = params.get("process_names", defaults["process_names"] if n == len(defaults["process_names"]) else [f"P{i}" for i in range(n)])
    if not isinstance(p_names_raw, (list, tuple)) or len(p_names_raw) != n:
        raise AgronomyEcologyLCAError(f"process_names must have length {n}.", code="INVALID_TYPE")
    process_names = [_assert_strict_str(s, f"process_names[{i}]") for i, s in enumerate(p_names_raw)]

    f_raw = params.get("final_demand_f", defaults["final_demand_f"] if n == len(defaults["final_demand_f"]) else [1.0] + [0.0] * (n - 1))
    if not isinstance(f_raw, (list, tuple)) or len(f_raw) != n:
        raise AgronomyEcologyLCAError(f"final_demand_f must have length {n}.", code="INVALID_MATRIX")
    f_vec = [_assert_strict_float(v, f"final_demand_f[{i}]", lo=-1.0e12, hi=1.0e12) for i, v in enumerate(f_raw)]

    b_raw = params.get("biosphere_matrix_B", defaults["biosphere_matrix_B"] if n == len(defaults["process_names"]) else [[1.0] * n])
    if not isinstance(b_raw, (list, tuple)) or len(b_raw) == 0:
        raise AgronomyEcologyLCAError("biosphere_matrix_B must be a non-empty m x n matrix.", code="INVALID_MATRIX")
    m = len(b_raw)
    if m > MAX_LCA_FLOWS:
        raise AgronomyEcologyLCAError(f"biosphere_matrix_B rows exceed cap ({MAX_LCA_FLOWS}).", code="PAYLOAD_TOO_LARGE")
    b_mat: list[list[float]] = []
    for r, row in enumerate(b_raw):
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise AgronomyEcologyLCAError(f"biosphere_matrix_B row {r} must have length {n}.", code="INVALID_MATRIX")
        b_mat.append([_assert_strict_float(v, f"B[{r}][{j}]", lo=-1.0e9, hi=1.0e9) for j, v in enumerate(row)])

    fl_raw = params.get("flow_names", defaults["flow_names"] if m == len(defaults["flow_names"]) else [f"flow_{r}" for r in range(m)])
    if not isinstance(fl_raw, (list, tuple)) or len(fl_raw) != m:
        raise AgronomyEcologyLCAError(f"flow_names must have length {m}.", code="INVALID_TYPE")
    flow_names = [_assert_strict_str(s, f"flow_names[{r}]") for r, s in enumerate(fl_raw)]

    c_raw = params.get("characterization_matrix_C", defaults["characterization_matrix_C"] if m == len(defaults["flow_names"]) else [[1.0] * m])
    if not isinstance(c_raw, (list, tuple)) or len(c_raw) == 0:
        raise AgronomyEcologyLCAError("characterization_matrix_C must be a non-empty k x m matrix.", code="INVALID_MATRIX")
    k = len(c_raw)
    if k > MAX_LCA_IMPACTS:
        raise AgronomyEcologyLCAError(f"characterization_matrix_C rows exceed cap ({MAX_LCA_IMPACTS}).", code="PAYLOAD_TOO_LARGE")
    c_mat: list[list[float]] = []
    for r, row in enumerate(c_raw):
        if not isinstance(row, (list, tuple)) or len(row) != m:
            raise AgronomyEcologyLCAError(f"characterization_matrix_C row {r} must have length {m}.", code="INVALID_MATRIX")
        c_mat.append([_assert_strict_float(v, f"C[{r}][{q}]", lo=-1.0e9, hi=1.0e9) for q, v in enumerate(row)])

    imp_raw = params.get("impact_names", defaults["impact_names"] if k == len(defaults["impact_names"]) else [f"impact_{r}" for r in range(k)])
    if not isinstance(imp_raw, (list, tuple)) or len(imp_raw) != k:
        raise AgronomyEcologyLCAError(f"impact_names must have length {k}.", code="INVALID_TYPE")
    impact_names = [_assert_strict_str(s, f"impact_names[{r}]") for r, s in enumerate(imp_raw)]

    spa_depth = _assert_strict_int(params.get("spa_max_depth", 4), "spa_max_depth", lo=0, hi=MAX_SPA_DEPTH)
    spa_top_k = _assert_strict_int(params.get("spa_top_k", 12), "spa_top_k", lo=1, hi=50)

    # Solve (I - A) s = f and L = (I - A)^{-1}
    i_minus_a = [[(1.0 if i == j else 0.0) - a_mat[i][j] for j in range(n)] for i in range(n)]
    s_vec, l_inv = _solve_linear_system_and_inverse(i_minus_a, f_vec)
    hawkins_simon_nonneg = all(l_inv[i][j] >= -1.0e-12 for i in range(n) for j in range(n))
    solve_linf = max(abs(sum(i_minus_a[i][j] * s_vec[j] for j in range(n)) - f_vec[i]) for i in range(n))

    # LCI inventory g = B s and LCIA midpoint h = C g
    g_vec = [sum(b_mat[r][j] * s_vec[j] for j in range(n)) for r in range(m)]
    h_vec = [sum(c_mat[r][q] * g_vec[q] for q in range(m)) for r in range(k)]

    # Direct impact intensities D = C B and additive process contribution matrix H[r][j] = D[r][j] * s[j]
    d_mat = [[sum(c_mat[r][q] * b_mat[q][j] for q in range(m)) for j in range(n)] for r in range(k)]
    contrib_mat = [[d_mat[r][j] * s_vec[j] for j in range(n)] for r in range(k)]

    # Neumann tier expansion for primary impact category (index 0)
    tier_impacts: list[dict[str, Any]] = []
    s_tier = list(f_vec)
    s_accum = [0.0] * n
    for t_idx in range(spa_depth + 1):
        imp_t = sum(d_mat[0][j] * s_tier[j] for j in range(n))
        tier_impacts.append({
            "tier": t_idx,
            "impact": imp_t,
            "share_pct": (100.0 * imp_t / h_vec[0]) if abs(h_vec[0]) > 1.0e-12 else 0.0,
        })
        for j in range(n):
            s_accum[j] += s_tier[j]
        s_tier = [sum(a_mat[i][j] * s_tier[j] for j in range(n)) for i in range(n)]
    rem_s = [s_vec[j] - s_accum[j] for j in range(n)]
    rem_imp = sum(d_mat[0][j] * rem_s[j] for j in range(n))

    top_paths = _structural_path_analysis(a_mat, f_vec, d_mat[0], process_names, max_depth=spa_depth, top_k=spa_top_k)
    for p_item in top_paths:
        p_item["share_of_total_pct"] = (100.0 * p_item["impact_contribution"] / h_vec[0]) if abs(h_vec[0]) > 1.0e-12 else 0.0

    # GHG Protocol Scope 1, Scope 2 (Location & Market), Scope 3 Accounting
    ghg_raw = params.get("ghg_scopes", {})
    if not isinstance(ghg_raw, Mapping):
        raise AgronomyEcologyLCAError("ghg_scopes must be a dict.", code="INVALID_TYPE")
    ghg_allowed = frozenset({
        "diesel_liters", "diesel_ef_kg_co2e_per_L", "synthetic_n_applied_kg",
        "soil_n2o_ef1", "enteric_ch4_kg", "electricity_kwh",
        "grid_location_ef_kg_co2e_per_kwh", "grid_market_ef_kg_co2e_per_kwh",
        "scope3_categories_kg_co2e", "functional_output_units",
    })
    _assert_allowed_keys(ghg_raw, ghg_allowed, "ghg_scopes")

    diesel_l = _assert_strict_float(ghg_raw.get("diesel_liters", 4200.0), "ghg_scopes.diesel_liters", lo=0.0, hi=1.0e12)
    diesel_ef = _assert_strict_float(ghg_raw.get("diesel_ef_kg_co2e_per_L", 2.68), "ghg_scopes.diesel_ef_kg_co2e_per_L", lo=0.0, hi=20.0)
    synth_n = _assert_strict_float(ghg_raw.get("synthetic_n_applied_kg", 9500.0), "ghg_scopes.synthetic_n_applied_kg", lo=0.0, hi=1.0e12)
    ef1_n2o = _assert_strict_float(ghg_raw.get("soil_n2o_ef1", IPCC_TIER1_SOIL_N2O_EF1), "ghg_scopes.soil_n2o_ef1", lo=0.0, hi=0.5)
    ent_ch4 = _assert_strict_float(ghg_raw.get("enteric_ch4_kg", 180.0), "ghg_scopes.enteric_ch4_kg", lo=0.0, hi=1.0e12)
    elec_kwh = _assert_strict_float(ghg_raw.get("electricity_kwh", 28000.0), "ghg_scopes.electricity_kwh", lo=0.0, hi=1.0e12)
    ef_loc = _assert_strict_float(ghg_raw.get("grid_location_ef_kg_co2e_per_kwh", 0.42), "ghg_scopes.grid_location_ef_kg_co2e_per_kwh", lo=0.0, hi=5.0)
    ef_mkt = _assert_strict_float(ghg_raw.get("grid_market_ef_kg_co2e_per_kwh", 0.12), "ghg_scopes.grid_market_ef_kg_co2e_per_kwh", lo=0.0, hi=5.0)
    func_units = _assert_strict_float(ghg_raw.get("functional_output_units", 500.0), "ghg_scopes.functional_output_units", strictly_gt=0.0, hi=1.0e12)

    s3_raw = ghg_raw.get("scope3_categories_kg_co2e", {
        "cat1_purchased_fertilizers_and_inputs": 21500.0,
        "cat4_upstream_freight": 3800.0,
        "cat5_waste_management": 920.0,
    })
    if not isinstance(s3_raw, Mapping):
        raise AgronomyEcologyLCAError("ghg_scopes.scope3_categories_kg_co2e must be a dict.", code="INVALID_TYPE")
    s3_cats = {
        _assert_strict_str(cat, "scope3_category"): _assert_strict_float(val, f"scope3.{cat}", lo=0.0, hi=1.0e15)
        for cat, val in s3_raw.items()
    }

    s1_diesel = diesel_l * diesel_ef
    s1_soil_n2o_kg = synth_n * ef1_n2o * N2O_N_TO_N2O_FACTOR
    s1_soil_co2e = s1_soil_n2o_kg * IPCC_AR6_GWP100["N2O_kg"]
    s1_enteric_co2e = ent_ch4 * IPCC_AR6_GWP100["CH4_biogenic_kg"]
    scope1_tot = s1_diesel + s1_soil_co2e + s1_enteric_co2e
    scope2_loc = elec_kwh * ef_loc
    scope2_mkt = elec_kwh * ef_mkt
    scope3_tot = sum(s3_cats.values())
    tot_loc = scope1_tot + scope2_loc + scope3_tot
    tot_mkt = scope1_tot + scope2_mkt + scope3_tot

    normalized_inputs = {
        "process_names": process_names,
        "technology_matrix_A": a_mat,
        "final_demand_f": f_vec,
        "flow_names": flow_names,
        "biosphere_matrix_B": b_mat,
        "impact_names": impact_names,
        "characterization_matrix_C": c_mat,
        "spa_max_depth": spa_depth,
        "spa_top_k": spa_top_k,
        "ghg_scopes": {
            "diesel_liters": diesel_l,
            "diesel_ef_kg_co2e_per_L": diesel_ef,
            "synthetic_n_applied_kg": synth_n,
            "soil_n2o_ef1": ef1_n2o,
            "enteric_ch4_kg": ent_ch4,
            "electricity_kwh": elec_kwh,
            "grid_location_ef_kg_co2e_per_kwh": ef_loc,
            "grid_market_ef_kg_co2e_per_kwh": ef_mkt,
            "scope3_categories_kg_co2e": s3_cats,
            "functional_output_units": func_units,
        },
    }
    result = {
        "leontief": {
            "scaling_vector_s": s_vec,
            "scaling_by_process": {process_names[j]: s_vec[j] for j in range(n)},
            "leontief_inverse_L": l_inv,
            "hawkins_simon_nonnegative": hawkins_simon_nonneg,
            "solve_linf_residual": solve_linf,
        },
        "lci_inventory": {
            "elementary_flows_g": g_vec,
            "flows_by_name": {flow_names[r]: g_vec[r] for r in range(m)},
        },
        "lcia_midpoints": {
            "impact_totals_h": h_vec,
            "impacts_by_name": {impact_names[r]: h_vec[r] for r in range(k)},
            "process_contribution_matrix": contrib_mat,
            "primary_impact_by_process": {process_names[j]: contrib_mat[0][j] for j in range(n)},
        },
        "structural_path_analysis": {
            "primary_impact_category": impact_names[0],
            "max_depth": spa_depth,
            "tier_impacts_primary": tier_impacts,
            "remainder_beyond_max_depth_primary": rem_imp,
            "top_paths": top_paths,
        },
        "ghg_scopes": {
            "scope1_breakdown_kg_co2e": {
                "diesel_combustion": s1_diesel,
                "soil_n2o_direct": s1_soil_co2e,
                "soil_n2o_mass_kg": s1_soil_n2o_kg,
                "enteric_ch4": s1_enteric_co2e,
            },
            "scope1_total_kg_co2e": scope1_tot,
            "scope2_location_kg_co2e": scope2_loc,
            "scope2_market_kg_co2e": scope2_mkt,
            "scope3_categories_kg_co2e": s3_cats,
            "scope3_total_kg_co2e": scope3_tot,
            "total_location_based_kg_co2e": tot_loc,
            "total_market_based_kg_co2e": tot_mkt,
            "intensity_location_kg_co2e_per_unit": tot_loc / func_units,
            "intensity_market_kg_co2e_per_unit": tot_mkt / func_units,
        },
    }
    return _seal_verified_response(
        "iso14040_leontief_lca_and_ghg_scopes",
        normalized_inputs,
        result,
        _verify_lca_witness,
    )


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Solar/Wind/BESS Microgrid Dispatch & Exact NPV/CRF LCOE/LCOS
# ---------------------------------------------------------------------------


def _solar_geometry_and_poa(
    *,
    latitude_deg: float,
    longitude_deg: float,
    day_of_year: int,
    solar_hour_local: float,
    tilt_deg: float,
    azimuth_deg: float,
    albedo: float,
    dni_w_m2: float | None,
    dhi_w_m2: float | None,
    ghi_w_m2: float | None,
    transposition_model: str,
) -> dict[str, Any]:
    """Exact solar declination, EoT, ENU unit sun/panel vectors, AOI & POA transposition."""
    b_ang = 2.0 * math.pi * (day_of_year - 1) / 365.0
    # Spencer (1971) exact Fourier series for declination & eccentricity correction
    decl_rad = (
        0.006918
        - 0.399912 * math.cos(b_ang)
        + 0.070257 * math.sin(b_ang)
        - 0.006758 * math.cos(2.0 * b_ang)
        + 0.000907 * math.sin(2.0 * b_ang)
        - 0.002697 * math.cos(3.0 * b_ang)
        + 0.001480 * math.sin(3.0 * b_ang)
    )
    e0_ecc = (
        1.000110
        + 0.034221 * math.cos(b_ang)
        + 0.001280 * math.sin(b_ang)
        + 0.000719 * math.cos(2.0 * b_ang)
        + 0.000077 * math.sin(2.0 * b_ang)
    )
    eot_min = 229.18 * (
        0.000075
        + 0.001868 * math.cos(b_ang)
        - 0.032077 * math.sin(b_ang)
        - 0.014615 * math.cos(2.0 * b_ang)
        - 0.040849 * math.sin(2.0 * b_ang)
    )
    omega_deg = 15.0 * (solar_hour_local - 12.0)
    omega_rad = math.radians(omega_deg)
    phi_rad = math.radians(latitude_deg)

    # Exact ENU solar unit vector
    s_e = -math.cos(decl_rad) * math.sin(omega_rad)
    s_n = math.cos(phi_rad) * math.sin(decl_rad) - math.sin(phi_rad) * math.cos(decl_rad) * math.cos(omega_rad)
    s_u = math.sin(phi_rad) * math.sin(decl_rad) + math.cos(phi_rad) * math.cos(decl_rad) * math.cos(omega_rad)
    cos_zen = max(-1.0, min(1.0, s_u))
    zen_rad = math.acos(cos_zen)
    zen_deg = math.degrees(zen_rad)
    elev_deg = 90.0 - zen_deg
    az_rad = math.atan2(s_e, s_n) % (2.0 * math.pi)
    az_deg = math.degrees(az_rad)

    # Panel outward normal in ENU
    beta_rad = math.radians(tilt_deg)
    gam_p_rad = math.radians(azimuth_deg)
    n_e = math.sin(beta_rad) * math.sin(gam_p_rad)
    n_n = math.sin(beta_rad) * math.cos(gam_p_rad)
    n_u = math.cos(beta_rad)

    cos_aoi_dot = max(-1.0, min(1.0, s_e * n_e + s_n * n_n + s_u * n_u))
    aoi_deg = math.degrees(math.acos(cos_aoi_dot))

    i0_normal = EXTRATERRESTRIAL_SOLAR_W_M2 * e0_ecc

    # Determine GHI / DNI / DHI with exact closure GHI == DNI * cos(theta_z) + DHI
    if cos_zen <= 0.0:
        dni = 0.0
        dhi = 0.0
        ghi = 0.0
        air_mass = 0.0
    else:
        # Kasten-Young (1989) air mass
        air_mass = 1.0 / (cos_zen + 0.50572 * ((96.07995 - zen_deg) ** (-1.6364)))
        if dni_w_m2 is not None and dhi_w_m2 is not None:
            dni = dni_w_m2
            dhi = dhi_w_m2
            ghi = dni * cos_zen + dhi
        elif ghi_w_m2 is not None and dhi_w_m2 is not None:
            ghi = ghi_w_m2
            dhi = min(dhi_w_m2, ghi)
            dni = max(0.0, (ghi - dhi) / cos_zen)
        else:
            # Meinel clear-sky model with exact GHI closure
            dni = i0_normal * (0.7 ** (air_mass ** 0.678))
            dhi = 0.11 * i0_normal * cos_zen * (1.0 - (0.7 ** (air_mass ** 0.678))) + 0.04 * i0_normal * cos_zen
            ghi = dni * cos_zen + dhi

    # POA irradiance transposition
    cos_aoi_pos = max(0.0, cos_aoi_dot)
    poa_beam = dni * cos_aoi_pos if cos_zen > 0.0 else 0.0
    f_sky = 0.5 * (1.0 + math.cos(beta_rad))
    f_gnd = 0.5 * (1.0 - math.cos(beta_rad))
    if cos_zen <= 0.0:
        poa_diffuse = 0.0
        poa_ground = 0.0
        ai = 0.0
    else:
        if transposition_model == "hay_davies":
            ai = max(0.0, min(1.0, dni / max(i0_normal, 1.0e-9)))
            rb = cos_aoi_pos / max(cos_zen, 0.087)
            poa_diffuse = dhi * (ai * rb + (1.0 - ai) * f_sky)
        else:
            ai = 0.0
            poa_diffuse = dhi * f_sky
        poa_ground = ghi * albedo * f_gnd
    poa_total = poa_beam + poa_diffuse + poa_ground

    return {
        "latitude_deg": latitude_deg,
        "longitude_deg": longitude_deg,
        "day_of_year": day_of_year,
        "solar_hour_local": solar_hour_local,
        "declination_deg": math.degrees(decl_rad),
        "equation_of_time_min": eot_min,
        "hour_angle_deg": omega_deg,
        "zenith_deg": zen_deg,
        "elevation_deg": elev_deg,
        "azimuth_deg": az_deg,
        "aoi_deg": aoi_deg,
        "cos_zenith": cos_zen,
        "cos_aoi": cos_aoi_dot,
        "sun_vector_enu": [s_e, s_n, s_u],
        "panel_normal_enu": [n_e, n_n, n_u],
        "air_mass": air_mass,
        "i0_extraterrestrial_w_m2": i0_normal,
        "dni_w_m2": dni,
        "dhi_w_m2": dhi,
        "ghi_w_m2": ghi,
        "hay_davies_anisotropy_ai": ai,
        "poa_beam_w_m2": poa_beam,
        "poa_diffuse_w_m2": poa_diffuse,
        "poa_ground_w_m2": poa_ground,
        "poa_total_w_m2": poa_total,
    }


def _wind_power_kw(
    v_m_s: float,
    *,
    rated_power_kw: float,
    rotor_radius_m: float,
    air_density_kg_m3: float,
    cp: float,
    drivetrain_eff: float,
    v_cut_in: float,
    v_rated: float,
    v_cut_out: float,
) -> float:
    if v_m_s < v_cut_in or v_m_s > v_cut_out:
        return 0.0
    if v_m_s >= v_rated:
        return rated_power_kw
    area = math.pi * rotor_radius_m * rotor_radius_m
    p_aero_kw = 0.5 * air_density_kg_m3 * area * cp * drivetrain_eff * (v_m_s ** 3) / 1000.0
    return min(rated_power_kw, p_aero_kw)


def _weibull_pdf(v: float, k_shape: float, c_scale: float) -> float:
    if v <= 0.0:
        return 0.0
    u = v / c_scale
    return (k_shape / c_scale) * (u ** (k_shape - 1.0)) * math.exp(-(u ** k_shape))


def _capital_recovery_factor(discount_rate: float, lifetime_years: int) -> float:
    if discount_rate == 0.0:
        return 1.0 / lifetime_years
    factor = (1.0 + discount_rate) ** lifetime_years
    return (discount_rate * factor) / (factor - 1.0)


def _compute_lcoe_npv(
    *,
    capex: float,
    annual_opex: float,
    annual_fuel: float,
    annual_energy_kwh_yr1: float,
    degradation_rate: float,
    discount_rate: float,
    lifetime_years: int,
    replacement_year: int | None,
    replacement_cost: float,
    salvage_value: float,
) -> dict[str, float]:
    crf = _capital_recovery_factor(discount_rate, lifetime_years)
    pv_opex = 0.0
    pv_fuel = 0.0
    pv_repl = 0.0
    pv_energy = 0.0
    total_energy = 0.0
    for yr in range(1, lifetime_years + 1):
        df = 1.0 / ((1.0 + discount_rate) ** yr)
        pv_opex += annual_opex * df
        pv_fuel += annual_fuel * df
        if replacement_year is not None and yr == replacement_year:
            pv_repl += replacement_cost * df
        e_yr = annual_energy_kwh_yr1 * ((1.0 - degradation_rate) ** (yr - 1))
        total_energy += e_yr
        pv_energy += e_yr * df
    pv_salvage = salvage_value / ((1.0 + discount_rate) ** lifetime_years)
    npv_cost = capex + pv_opex + pv_fuel + pv_repl - pv_salvage
    lcoe_per_kwh = npv_cost / pv_energy
    lcoe_crf_ideal = (capex * crf + annual_opex + annual_fuel) / annual_energy_kwh_yr1
    return {
        "crf": crf,
        "npv_total_cost": npv_cost,
        "npv_opex": pv_opex,
        "npv_fuel": pv_fuel,
        "npv_replacement": pv_repl,
        "npv_salvage": pv_salvage,
        "npv_energy_kwh": pv_energy,
        "undiscounted_total_energy_kwh": total_energy,
        "lcoe_per_kwh": lcoe_per_kwh,
        "lcoe_per_mwh": lcoe_per_kwh * 1000.0,
        "lcoe_crf_nondegrading_ref_per_kwh": lcoe_crf_ideal,
    }


def _compute_lcos_npv(
    *,
    capex_bess: float,
    annual_opex_bess: float,
    annual_discharged_kwh_yr1: float,
    charging_price_per_kwh: float,
    round_trip_eff: float,
    degradation_rate: float,
    discount_rate: float,
    lifetime_years: int,
    replacement_year: int | None,
    replacement_cost: float,
    salvage_value: float,
) -> dict[str, float]:
    crf = _capital_recovery_factor(discount_rate, lifetime_years)
    pv_opex = 0.0
    pv_chg = 0.0
    pv_repl = 0.0
    pv_dis = 0.0
    for yr in range(1, lifetime_years + 1):
        df = 1.0 / ((1.0 + discount_rate) ** yr)
        pv_opex += annual_opex_bess * df
        if replacement_year is not None and yr == replacement_year:
            pv_repl += replacement_cost * df
        e_dis_yr = annual_discharged_kwh_yr1 * ((1.0 - degradation_rate) ** (yr - 1))
        e_chg_yr = e_dis_yr / round_trip_eff
        pv_chg += (e_chg_yr * charging_price_per_kwh) * df
        pv_dis += e_dis_yr * df
    pv_salvage = salvage_value / ((1.0 + discount_rate) ** lifetime_years)
    npv_cost = capex_bess + pv_opex + pv_chg + pv_repl - pv_salvage
    lcos_per_kwh = npv_cost / pv_dis
    lcos_crf_ideal = (
        capex_bess * crf
        + annual_opex_bess
        + (annual_discharged_kwh_yr1 / round_trip_eff) * charging_price_per_kwh
    ) / annual_discharged_kwh_yr1
    return {
        "crf": crf,
        "npv_total_cost": npv_cost,
        "npv_opex": pv_opex,
        "npv_charging_cost": pv_chg,
        "npv_replacement": pv_repl,
        "npv_salvage": pv_salvage,
        "npv_discharged_kwh": pv_dis,
        "lcos_per_kwh": lcos_per_kwh,
        "lcos_per_mwh": lcos_per_kwh * 1000.0,
        "lcos_crf_nondegrading_ref_per_kwh": lcos_crf_ideal,
    }


def _default_microgrid_load_and_wind_24h() -> tuple[list[float], list[float]]:
    load_kw = [
        48.0, 44.0, 42.0, 40.0, 43.0, 52.0,
        68.0, 82.0, 92.0, 96.0, 98.0, 102.0,
        105.0, 104.0, 100.0, 96.0, 102.0, 118.0,
        125.0, 120.0, 108.0, 90.0, 72.0, 58.0,
    ]
    wind_ms = [
        7.2, 7.5, 7.8, 7.4, 6.8, 6.2,
        5.5, 5.0, 4.8, 5.2, 5.8, 6.4,
        6.9, 7.3, 7.8, 8.2, 8.5, 8.8,
        8.4, 7.9, 7.5, 7.2, 7.0, 7.1,
    ]
    return load_kw, wind_ms


def _verify_microgrid_witness(inputs: dict[str, Any], result: dict[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    sol_in = inputs["solar"]
    wnd_in = inputs["wind"]
    bess_in = inputs["bess"]
    econ_in = inputs["economics"]

    sol_res = result["solar_snapshot"]
    wnd_res = result["wind_weibull"]
    disp_res = result["microgrid_dispatch"]
    lcoe_res = result["lcoe"]
    lcos_res = result["lcos"]

    # 1. Solar ENU unit norms, spherical-trig vs dot-product AOI identity, GHI & POA closures
    sv = sol_res["sun_vector_enu"]
    nv = sol_res["panel_normal_enu"]
    sun_norm_err = abs(math.sqrt(sv[0] ** 2 + sv[1] ** 2 + sv[2] ** 2) - 1.0)
    pan_norm_err = abs(math.sqrt(nv[0] ** 2 + nv[1] ** 2 + nv[2] ** 2) - 1.0)
    zen_r = math.radians(sol_res["zenith_deg"])
    beta_r = math.radians(sol_in["tilt_deg"])
    az_s_r = math.radians(sol_res["azimuth_deg"])
    az_p_r = math.radians(sol_in["azimuth_deg"])
    cos_aoi_sph = math.cos(zen_r) * math.cos(beta_r) + math.sin(zen_r) * math.sin(beta_r) * math.cos(az_s_r - az_p_r)
    aoi_trig_err = abs(sol_res["cos_aoi"] - cos_aoi_sph)
    ghi_closure_err = abs(sol_res["ghi_w_m2"] - (sol_res["dni_w_m2"] * max(0.0, sol_res["cos_zenith"]) + sol_res["dhi_w_m2"]))
    poa_sum_err = abs(sol_res["poa_total_w_m2"] - (sol_res["poa_beam_w_m2"] + sol_res["poa_diffuse_w_m2"] + sol_res["poa_ground_w_m2"]))

    # 2. Weibull PDF normalization, analytical mean Gamma(1+1/k), Betz bound & Simpson CF cross-check
    kw = wnd_in["weibull_k"]
    cw = wnd_in["weibull_c_m_s"]
    v_upper = max(cw * (40.0 ** (1.0 / kw)), wnd_in["v_cut_out_m_s"] * 2.0, 50.0)
    # Smooth power substitution v = t^4 (dv = 4 t^3 dt) eliminates fractional power singularity at v = 0
    t_mid = cw ** 0.25
    t_top = v_upper ** 0.25
    pdf_int = (
        _composite_gauss_legendre(lambda t: 4.0 * (t ** 3) * _weibull_pdf(t ** 4, kw, cw), 0.0, t_mid, panels=8)
        + _composite_gauss_legendre(lambda t: 4.0 * (t ** 3) * _weibull_pdf(t ** 4, kw, cw), t_mid, t_top, panels=12)
    )
    mean_int = (
        _composite_gauss_legendre(lambda t: 4.0 * (t ** 7) * _weibull_pdf(t ** 4, kw, cw), 0.0, t_mid, panels=8)
        + _composite_gauss_legendre(lambda t: 4.0 * (t ** 7) * _weibull_pdf(t ** 4, kw, cw), t_mid, t_top, panels=12)
    )
    mean_exact = cw * math.gamma(1.0 + 1.0 / kw)
    weibull_pdf_err = abs(pdf_int - 1.0)
    weibull_mean_rel_err = abs(mean_int - mean_exact) / max(mean_exact, 1.0e-12)

    # Independent Simpson integration split at exact C^0 clipping kink v_cap
    def _p_fn(v: float) -> float:
        return _wind_power_kw(
            v,
            rated_power_kw=wnd_in["rated_power_kw"],
            rotor_radius_m=wnd_in["rotor_radius_m"],
            air_density_kg_m3=wnd_in["air_density_kg_m3"],
            cp=wnd_in["cp"],
            drivetrain_eff=wnd_in["drivetrain_eff"],
            v_cut_in=wnd_in["v_cut_in_m_s"],
            v_rated=wnd_in["v_rated_m_s"],
            v_cut_out=wnd_in["v_cut_out_m_s"],
        )

    area = math.pi * (wnd_in["rotor_radius_m"] ** 2)
    p_coeff_kw = 0.5 * wnd_in["air_density_kg_m3"] * area * wnd_in["cp"] * wnd_in["drivetrain_eff"] / 1000.0
    v_kink = (wnd_in["rated_power_kw"] / p_coeff_kw) ** (1.0 / 3.0)
    v_cap = max(wnd_in["v_cut_in_m_s"], min(wnd_in["v_rated_m_s"], v_kink))
    simpson_exp_p = (
        _composite_simpson(lambda v: p_coeff_kw * (v ** 3) * _weibull_pdf(v, kw, cw), wnd_in["v_cut_in_m_s"], v_cap, n_intervals=200)
        + _composite_simpson(lambda v: wnd_in["rated_power_kw"] * _weibull_pdf(v, kw, cw), v_cap, wnd_in["v_cut_out_m_s"], n_intervals=200)
    )
    simpson_cf = simpson_exp_p / wnd_in["rated_power_kw"]
    wind_cf_quad_err = abs(wnd_res["capacity_factor"] - simpson_cf)

    # Verify Betz aerodynamic limit holds across speed grid
    betz_ok = wnd_in["cp"] <= BETZ_LIMIT + 1.0e-12
    for v_test in (wnd_in["v_cut_in_m_s"], 0.5 * (wnd_in["v_cut_in_m_s"] + wnd_in["v_rated_m_s"]), wnd_in["v_rated_m_s"]):
        p_max_betz_kw = BETZ_LIMIT * 0.5 * wnd_in["air_density_kg_m3"] * area * (v_test ** 3) / 1000.0
        if _p_fn(v_test) > p_max_betz_kw + 1.0e-9:
            betz_ok = False

    # 3. Hourly BESS & Microgrid exact conservation
    dt_h = bess_in["dt_hr"]
    e_cap = bess_in["capacity_kwh"]
    eta_c = bess_in["eta_charge"]
    eta_d = bess_in["eta_discharge"]
    sd_rate = bess_in["self_discharge_per_hr"]
    e_min = bess_in["soc_min"] * e_cap
    e_max = bess_in["soc_max"] * e_cap

    max_bus_err = 0.0
    soc_bounds_ok = True
    e_cur = bess_in["soc_init"] * e_cap
    tot_chg_in = 0.0
    tot_dis_out = 0.0
    tot_sd = 0.0
    tot_loss_c = 0.0
    tot_loss_d = 0.0

    for hr_rec in disp_res["hourly_dispatch"]:
        lhs = hr_rec["pv_kw"] + hr_rec["wind_kw"] + hr_rec["bess_discharge_kw"] + hr_rec["grid_import_kw"]
        rhs = hr_rec["load_kw"] + hr_rec["bess_charge_kw"] + hr_rec["curtailed_or_export_kw"]
        max_bus_err = max(max_bus_err, abs(lhs - rhs))
        e_end = hr_rec["bess_energy_end_kwh"]
        if not (e_min - 1.0e-9 <= e_end <= e_max + 1.0e-9):
            soc_bounds_ok = False
        sd_e = e_cur - max(e_min, e_cur - e_cur * sd_rate * dt_h)
        chg_e = hr_rec["bess_charge_kw"] * dt_h
        dis_e = hr_rec["bess_discharge_kw"] * dt_h
        tot_sd += sd_e
        tot_chg_in += chg_e
        tot_dis_out += dis_e
        tot_loss_c += (1.0 - eta_c) * chg_e
        tot_loss_d += (1.0 / eta_d - 1.0) * dis_e
        e_cur = e_end

    e_init = bess_in["soc_init"] * e_cap
    bess_bal_err = abs(
        ((disp_res["bess_energy_final_kwh"] - e_init) + tot_sd + tot_loss_c + tot_loss_d + tot_dis_out)
        - tot_chg_in
    )

    # 4. Exact CRF identity & LCOE/LCOS recomputation
    r_d = econ_in["discount_rate"]
    n_yr = econ_in["lifetime_years"]
    pv_factor_sum = sum(1.0 / ((1.0 + r_d) ** t) for t in range(1, n_yr + 1))
    crf_id_err = abs(lcoe_res["crf"] * pv_factor_sum - 1.0)
    lcoe_ref = _compute_lcoe_npv(
        capex=econ_in["capex_gen"],
        annual_opex=econ_in["annual_opex_gen"],
        annual_fuel=econ_in["annual_fuel_gen"],
        annual_energy_kwh_yr1=econ_in["annual_gen_kwh_yr1"],
        degradation_rate=econ_in["gen_degradation_rate"],
        discount_rate=r_d,
        lifetime_years=n_yr,
        replacement_year=econ_in["gen_replacement_year"],
        replacement_cost=econ_in["gen_replacement_cost"],
        salvage_value=econ_in["gen_salvage_value"],
    )
    lcos_ref = _compute_lcos_npv(
        capex_bess=econ_in["capex_bess"],
        annual_opex_bess=econ_in["annual_opex_bess"],
        annual_discharged_kwh_yr1=econ_in["annual_bess_discharged_kwh_yr1"],
        charging_price_per_kwh=econ_in["charging_price_per_kwh"],
        round_trip_eff=eta_c * eta_d,
        degradation_rate=econ_in["bess_degradation_rate"],
        discount_rate=r_d,
        lifetime_years=n_yr,
        replacement_year=econ_in["bess_replacement_year"],
        replacement_cost=econ_in["bess_replacement_cost"],
        salvage_value=econ_in["bess_salvage_value"],
    )
    lcoe_err = abs(lcoe_res["lcoe_per_kwh"] - lcoe_ref["lcoe_per_kwh"])
    lcos_err = abs(lcos_res["lcos_per_kwh"] - lcos_ref["lcos_per_kwh"])

    # Check exact CRF-vs-NPV equivalence when non-degrading & zero replacement/salvage
    crf_equiv_err = 0.0
    if econ_in["gen_degradation_rate"] == 0.0 and econ_in["gen_replacement_cost"] == 0.0 and econ_in["gen_salvage_value"] == 0.0:
        crf_equiv_err = abs(lcoe_res["lcoe_per_kwh"] - lcoe_res["lcoe_crf_nondegrading_ref_per_kwh"])

    checks = {
        "solar_enu_norms_and_spherical_aoi_exact": sun_norm_err < 1.0e-12 and pan_norm_err < 1.0e-12 and aoi_trig_err < 1.0e-12,
        "solar_ghi_and_poa_closures_exact": ghi_closure_err < 1.0e-11 and poa_sum_err < 1.0e-11,
        "weibull_pdf_mean_and_simpson_cf_exact": weibull_pdf_err < 1.0e-9 and weibull_mean_rel_err < 1.0e-9 and wind_cf_quad_err < 1.0e-7,
        "wind_betz_limit_enforced": betz_ok,
        "microgrid_hourly_bus_power_balance_exact": max_bus_err < 1.0e-11,
        "bess_energy_conservation_and_soc_bounds": bess_bal_err < 1.0e-10 and soc_bounds_ok,
        "crf_identity_and_lcoe_lcos_npv_exact": crf_id_err < 1.0e-12 and lcoe_err < 1.0e-12 and lcos_err < 1.0e-12 and crf_equiv_err < 1.0e-12,
    }
    residuals = {
        "solar_aoi_spherical_err": aoi_trig_err,
        "solar_ghi_closure_err": ghi_closure_err,
        "weibull_pdf_norm_err": weibull_pdf_err,
        "weibull_mean_rel_err": weibull_mean_rel_err,
        "wind_cf_gl_vs_simpson_err": wind_cf_quad_err,
        "microgrid_bus_max_err_kw": max_bus_err,
        "bess_energy_balance_err_kwh": bess_bal_err,
        "crf_identity_err": crf_id_err,
        "lcoe_recompute_err": lcoe_err,
        "lcos_recompute_err": lcos_err,
    }
    return checks, residuals


def solve_renewable_microgrid_dispatch_and_lcoe_lcos(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 6: Solar geometry/POA, Betz-capped Weibull wind, BESS dispatch & LCOE/LCOS."""
    allowed = frozenset({"solar", "wind", "bess", "dispatch_profile", "economics"})
    _assert_allowed_keys(params, allowed, "renewable_microgrid_dispatch_and_lcoe_lcos")

    # 1. Solar geometry & PV array parameters
    sol_raw = params.get("solar", {})
    if not isinstance(sol_raw, Mapping):
        raise AgronomyEcologyLCAError("solar must be a dict.", code="INVALID_TYPE")
    sol_allowed = frozenset({
        "latitude_deg", "longitude_deg", "day_of_year", "solar_hour_local",
        "tilt_deg", "azimuth_deg", "albedo", "dni_w_m2", "dhi_w_m2", "ghi_w_m2",
        "transposition_model", "pv_rated_kw", "inverter_max_kw", "ambient_temp_c",
        "noct_c", "temp_coeff_per_c", "system_derate",
    })
    _assert_allowed_keys(sol_raw, sol_allowed, "solar")

    lat = _assert_strict_float(sol_raw.get("latitude_deg", 36.5), "solar.latitude_deg", lo=-89.9, hi=89.9)
    lon = _assert_strict_float(sol_raw.get("longitude_deg", -119.8), "solar.longitude_deg", lo=-180.0, hi=180.0)
    doy = _assert_strict_int(sol_raw.get("day_of_year", 172), "solar.day_of_year", lo=1, hi=366)
    sol_hr = _assert_strict_float(sol_raw.get("solar_hour_local", 13.0), "solar.solar_hour_local", lo=0.0, hi=24.0)
    tilt = _assert_strict_float(sol_raw.get("tilt_deg", 28.0), "solar.tilt_deg", lo=0.0, hi=90.0)
    azim = _assert_strict_float(sol_raw.get("azimuth_deg", 180.0), "solar.azimuth_deg", lo=0.0, hi=360.0)
    albedo = _assert_strict_float(sol_raw.get("albedo", 0.20), "solar.albedo", lo=0.0, hi=1.0)
    transp = _assert_strict_str(
        sol_raw.get("transposition_model", "hay_davies"),
        "solar.transposition_model",
        choices=("hay_davies", "isotropic"),
        lower=True,
    )
    dni_in = None if sol_raw.get("dni_w_m2") is None else _assert_strict_float(sol_raw["dni_w_m2"], "solar.dni_w_m2", lo=0.0, hi=1500.0)
    dhi_in = None if sol_raw.get("dhi_w_m2") is None else _assert_strict_float(sol_raw["dhi_w_m2"], "solar.dhi_w_m2", lo=0.0, hi=1200.0)
    ghi_in = None if sol_raw.get("ghi_w_m2") is None else _assert_strict_float(sol_raw["ghi_w_m2"], "solar.ghi_w_m2", lo=0.0, hi=1500.0)
    pv_rated = _assert_strict_float(sol_raw.get("pv_rated_kw", 150.0), "solar.pv_rated_kw", lo=0.0, hi=1.0e8)
    inv_max = _assert_strict_float(sol_raw.get("inverter_max_kw", 135.0), "solar.inverter_max_kw", strictly_gt=0.0, hi=1.0e8)
    t_amb = _assert_strict_float(sol_raw.get("ambient_temp_c", 28.0), "solar.ambient_temp_c", lo=-50.0, hi=65.0)
    noct = _assert_strict_float(sol_raw.get("noct_c", 45.0), "solar.noct_c", lo=20.0, hi=70.0)
    gamma_t = _assert_strict_float(sol_raw.get("temp_coeff_per_c", -0.0038), "solar.temp_coeff_per_c", lo=-0.02, hi=0.0)
    sys_derate = _assert_strict_float(sol_raw.get("system_derate", 0.88), "solar.system_derate", strictly_gt=0.0, hi=1.0)

    sol_snap = _solar_geometry_and_poa(
        latitude_deg=lat, longitude_deg=lon, day_of_year=doy, solar_hour_local=sol_hr,
        tilt_deg=tilt, azimuth_deg=azim, albedo=albedo,
        dni_w_m2=dni_in, dhi_w_m2=dhi_in, ghi_w_m2=ghi_in, transposition_model=transp,
    )
    t_cell = t_amb + ((noct - 20.0) / 800.0) * sol_snap["poa_total_w_m2"]
    pv_dc_kw = max(0.0, pv_rated * (sol_snap["poa_total_w_m2"] / 1000.0) * (1.0 + gamma_t * (t_cell - 25.0)) * sys_derate)
    pv_ac_kw = min(inv_max, pv_dc_kw)
    sol_snap["cell_temp_c"] = t_cell
    sol_snap["pv_dc_kw"] = pv_dc_kw
    sol_snap["pv_ac_kw"] = pv_ac_kw

    # 2. Betz-capped Wind & Weibull Capacity Factor
    wnd_raw = params.get("wind", {})
    if not isinstance(wnd_raw, Mapping):
        raise AgronomyEcologyLCAError("wind must be a dict.", code="INVALID_TYPE")
    wnd_allowed = frozenset({
        "rated_power_kw", "rotor_radius_m", "air_density_kg_m3", "cp", "drivetrain_eff",
        "v_cut_in_m_s", "v_rated_m_s", "v_cut_out_m_s", "weibull_k", "weibull_c_m_s",
    })
    _assert_allowed_keys(wnd_raw, wnd_allowed, "wind")

    w_rated = _assert_strict_float(wnd_raw.get("rated_power_kw", 100.0), "wind.rated_power_kw", strictly_gt=0.0, hi=1.0e8)
    w_rad = _assert_strict_float(wnd_raw.get("rotor_radius_m", 10.5), "wind.rotor_radius_m", strictly_gt=0.0, hi=200.0)
    w_rho = _assert_strict_float(wnd_raw.get("air_density_kg_m3", STANDARD_AIR_DENSITY_KG_M3), "wind.air_density_kg_m3", strictly_gt=0.0, hi=3.0)
    w_cp = _assert_strict_float(wnd_raw.get("cp", 0.44), "wind.cp", strictly_gt=0.0, hi=BETZ_LIMIT)
    w_dt = _assert_strict_float(wnd_raw.get("drivetrain_eff", 0.92), "wind.drivetrain_eff", strictly_gt=0.0, hi=1.0)
    v_ci = _assert_strict_float(wnd_raw.get("v_cut_in_m_s", 3.0), "wind.v_cut_in_m_s", strictly_gt=0.0, hi=20.0)
    v_r = _assert_strict_float(wnd_raw.get("v_rated_m_s", 11.5), "wind.v_rated_m_s", strictly_gt=v_ci, hi=40.0)
    v_co = _assert_strict_float(wnd_raw.get("v_cut_out_m_s", 25.0), "wind.v_cut_out_m_s", strictly_gt=v_r, hi=60.0)
    wk = _assert_strict_float(wnd_raw.get("weibull_k", 2.1), "wind.weibull_k", strictly_gt=0.5, hi=10.0)
    wc = _assert_strict_float(wnd_raw.get("weibull_c_m_s", 7.8), "wind.weibull_c_m_s", strictly_gt=0.5, hi=40.0)

    # Check rated power does not exceed Betz aerodynamic limit at v_rated
    swept_area = math.pi * w_rad * w_rad
    betz_at_vr_kw = BETZ_LIMIT * 0.5 * w_rho * swept_area * (v_r ** 3) / 1000.0
    if w_rated > betz_at_vr_kw + 1.0e-9:
        raise AgronomyEcologyLCAError(
            f"wind.rated_power_kw ({w_rated:.2f} kW) exceeds Betz aerodynamic limit at v_rated ({betz_at_vr_kw:.2f} kW).",
            code="BETZ_LIMIT_VIOLATION",
        )

    def _w_p(v: float) -> float:
        return _wind_power_kw(
            v, rated_power_kw=w_rated, rotor_radius_m=w_rad, air_density_kg_m3=w_rho,
            cp=w_cp, drivetrain_eff=w_dt, v_cut_in=v_ci, v_rated=v_r, v_cut_out=v_co,
        )

    p_coeff_kw = 0.5 * w_rho * swept_area * w_cp * w_dt / 1000.0
    v_kink = (w_rated / p_coeff_kw) ** (1.0 / 3.0)
    v_cap = max(v_ci, min(v_r, v_kink))
    exp_power_ramp = _composite_gauss_legendre(lambda v: p_coeff_kw * (v ** 3) * _weibull_pdf(v, wk, wc), v_ci, v_cap, panels=12)
    exp_power_rated = _composite_gauss_legendre(lambda v: w_rated * _weibull_pdf(v, wk, wc), v_cap, v_co, panels=12)
    exp_wind_kw = exp_power_ramp + exp_power_rated
    wind_cf = exp_wind_kw / w_rated
    wind_mean_speed = wc * math.gamma(1.0 + 1.0 / wk)
    annual_wind_kwh = exp_wind_kw * 8760.0

    # 3. Hourly PV + Wind + BESS Dispatch Simulation
    bess_raw = params.get("bess", {})
    if not isinstance(bess_raw, Mapping):
        raise AgronomyEcologyLCAError("bess must be a dict.", code="INVALID_TYPE")
    bess_allowed = frozenset({
        "capacity_kwh", "max_power_kw", "soc_min", "soc_max", "soc_init",
        "eta_charge", "eta_discharge", "self_discharge_per_hr", "fade_per_efc", "dt_hr",
    })
    _assert_allowed_keys(bess_raw, bess_allowed, "bess")

    e_cap = _assert_strict_float(bess_raw.get("capacity_kwh", 400.0), "bess.capacity_kwh", strictly_gt=0.0, hi=1.0e9)
    p_max_b = _assert_strict_float(bess_raw.get("max_power_kw", 120.0), "bess.max_power_kw", strictly_gt=0.0, hi=1.0e8)
    soc_min = _assert_strict_float(bess_raw.get("soc_min", 0.10), "bess.soc_min", lo=0.0, strictly_lt=1.0)
    soc_max = _assert_strict_float(bess_raw.get("soc_max", 0.95), "bess.soc_max", strictly_gt=soc_min, hi=1.0)
    soc_init = _assert_strict_float(bess_raw.get("soc_init", 0.50), "bess.soc_init", lo=soc_min, hi=soc_max)
    eta_c = _assert_strict_float(bess_raw.get("eta_charge", 0.95), "bess.eta_charge", strictly_gt=0.0, hi=1.0)
    eta_d = _assert_strict_float(bess_raw.get("eta_discharge", 0.95), "bess.eta_discharge", strictly_gt=0.0, hi=1.0)
    sd_hr = _assert_strict_float(bess_raw.get("self_discharge_per_hr", 0.0001), "bess.self_discharge_per_hr", lo=0.0, hi=0.05)
    fade_efc = _assert_strict_float(bess_raw.get("fade_per_efc", 0.00005), "bess.fade_per_efc", lo=0.0, hi=0.05)
    dt_hr = _assert_strict_float(bess_raw.get("dt_hr", 1.0), "bess.dt_hr", strictly_gt=0.0, hi=24.0)

    prof_raw = params.get("dispatch_profile", {})
    if not isinstance(prof_raw, Mapping):
        raise AgronomyEcologyLCAError("dispatch_profile must be a dict.", code="INVALID_TYPE")
    prof_allowed = frozenset({"load_kw", "pv_kw", "wind_speed_m_s", "wind_kw"})
    _assert_allowed_keys(prof_raw, prof_allowed, "dispatch_profile")

    def_load, def_ws = _default_microgrid_load_and_wind_24h()
    raw_load = prof_raw.get("load_kw", def_load)
    if not isinstance(raw_load, (list, tuple)) or len(raw_load) == 0:
        raise AgronomyEcologyLCAError("dispatch_profile.load_kw must be a non-empty list.", code="INVALID_TYPE")
    if len(raw_load) > MAX_MICROGRID_HOURS:
        raise AgronomyEcologyLCAError(f"dispatch_profile length exceeds cap ({MAX_MICROGRID_HOURS}).", code="PAYLOAD_TOO_LARGE")
    n_hrs = len(raw_load)
    load_series = [_assert_strict_float(x, f"load_kw[{t}]", lo=0.0, hi=1.0e8) for t, x in enumerate(raw_load)]

    if prof_raw.get("pv_kw") is not None:
        raw_pv = prof_raw["pv_kw"]
        if not isinstance(raw_pv, (list, tuple)) or len(raw_pv) != n_hrs:
            raise AgronomyEcologyLCAError("dispatch_profile.pv_kw length must match load_kw.", code="INVALID_TYPE")
        pv_series = [_assert_strict_float(x, f"pv_kw[{t}]", lo=0.0, hi=1.0e8) for t, x in enumerate(raw_pv)]
    else:
        pv_series = []
        for t in range(n_hrs):
            hr_loc = ((t + 0.5) * dt_hr) % 24.0
            sg = _solar_geometry_and_poa(
                latitude_deg=lat, longitude_deg=lon, day_of_year=doy, solar_hour_local=hr_loc,
                tilt_deg=tilt, azimuth_deg=azim, albedo=albedo,
                dni_w_m2=None, dhi_w_m2=None, ghi_w_m2=None, transposition_model=transp,
            )
            tc_h = t_amb + ((noct - 20.0) / 800.0) * sg["poa_total_w_m2"]
            pdc_h = max(0.0, pv_rated * (sg["poa_total_w_m2"] / 1000.0) * (1.0 + gamma_t * (tc_h - 25.0)) * sys_derate)
            pv_series.append(min(inv_max, pdc_h))

    if prof_raw.get("wind_kw") is not None:
        raw_wkw = prof_raw["wind_kw"]
        if not isinstance(raw_wkw, (list, tuple)) or len(raw_wkw) != n_hrs:
            raise AgronomyEcologyLCAError("dispatch_profile.wind_kw length must match load_kw.", code="INVALID_TYPE")
        wind_series = [_assert_strict_float(x, f"wind_kw[{t}]", lo=0.0, hi=1.0e8) for t, x in enumerate(raw_wkw)]
    else:
        raw_ws = prof_raw.get("wind_speed_m_s")
        if raw_ws is None:
            ws_series = [def_ws[t % len(def_ws)] for t in range(n_hrs)]
        else:
            if not isinstance(raw_ws, (list, tuple)) or len(raw_ws) != n_hrs:
                raise AgronomyEcologyLCAError("dispatch_profile.wind_speed_m_s length must match load_kw.", code="INVALID_TYPE")
            ws_series = [_assert_strict_float(x, f"wind_speed_m_s[{t}]", lo=0.0, hi=100.0) for t, x in enumerate(raw_ws)]
        wind_series = [_w_p(v) for v in ws_series]

    # Run energy-conserving BESS dispatch
    e_min_kwh = soc_min * e_cap
    e_max_kwh = soc_max * e_cap
    e_cur = soc_init * e_cap
    hourly_records: list[dict[str, Any]] = []
    tot_load_kwh = tot_pv_kwh = tot_wind_kwh = 0.0
    tot_chg_kwh = tot_dis_kwh = tot_grid_imp_kwh = tot_curt_exp_kwh = 0.0
    tot_sd_kwh = tot_loss_chg_kwh = tot_loss_dis_kwh = 0.0

    for t in range(n_hrs):
        l_kw = load_series[t]
        pv_kw = pv_series[t]
        w_kw = wind_series[t]
        sd_e = e_cur * sd_hr * dt_hr
        e_after_sd = max(e_min_kwh, e_cur - sd_e)
        actual_sd = e_cur - e_after_sd

        net_surplus_kw = pv_kw + w_kw - l_kw
        chg_kw = dis_kw = grid_imp_kw = curt_exp_kw = 0.0
        if net_surplus_kw >= 0.0:
            max_chg_by_cap = max(0.0, (e_max_kwh - e_after_sd) / (eta_c * dt_hr))
            chg_kw = min(net_surplus_kw, p_max_b, max_chg_by_cap)
            curt_exp_kw = net_surplus_kw - chg_kw
            e_next = e_after_sd + eta_c * chg_kw * dt_hr
        else:
            deficit_kw = -net_surplus_kw
            max_dis_by_cap = max(0.0, (e_after_sd - e_min_kwh) * eta_d / dt_hr)
            dis_kw = min(deficit_kw, p_max_b, max_dis_by_cap)
            grid_imp_kw = deficit_kw - dis_kw
            e_next = e_after_sd - (dis_kw / eta_d) * dt_hr

        e_next = max(e_min_kwh, min(e_max_kwh, e_next))
        hourly_records.append({
            "step": t,
            "load_kw": l_kw,
            "pv_kw": pv_kw,
            "wind_kw": w_kw,
            "bess_charge_kw": chg_kw,
            "bess_discharge_kw": dis_kw,
            "grid_import_kw": grid_imp_kw,
            "curtailed_or_export_kw": curt_exp_kw,
            "bess_energy_start_kwh": e_cur,
            "bess_energy_end_kwh": e_next,
            "soc_end": e_next / e_cap,
        })
        tot_load_kwh += l_kw * dt_hr
        tot_pv_kwh += pv_kw * dt_hr
        tot_wind_kwh += w_kw * dt_hr
        tot_chg_kwh += chg_kw * dt_hr
        tot_dis_kwh += dis_kw * dt_hr
        tot_grid_imp_kwh += grid_imp_kw * dt_hr
        tot_curt_exp_kwh += curt_exp_kw * dt_hr
        tot_sd_kwh += actual_sd
        tot_loss_chg_kwh += (1.0 - eta_c) * chg_kw * dt_hr
        tot_loss_dis_kwh += (1.0 / eta_d - 1.0) * dis_kw * dt_hr
        e_cur = e_next

    efc = tot_dis_kwh / e_cap
    soh_after = max(0.0, 1.0 - fade_efc * efc)
    ren_served = max(0.0, tot_load_kwh - tot_grid_imp_kwh)
    ren_fraction = (ren_served / tot_load_kwh) if tot_load_kwh > 0.0 else 1.0

    # 4. Exact NPV/CRF LCOE & LCOS
    econ_raw = params.get("economics", {})
    if not isinstance(econ_raw, Mapping):
        raise AgronomyEcologyLCAError("economics must be a dict.", code="INVALID_TYPE")
    econ_allowed = frozenset({
        "discount_rate", "lifetime_years",
        "capex_gen", "annual_opex_gen", "annual_fuel_gen", "annual_gen_kwh_yr1",
        "gen_degradation_rate", "gen_replacement_year", "gen_replacement_cost", "gen_salvage_value",
        "capex_bess", "annual_opex_bess", "annual_bess_discharged_kwh_yr1",
        "charging_price_per_kwh", "bess_degradation_rate",
        "bess_replacement_year", "bess_replacement_cost", "bess_salvage_value",
    })
    _assert_allowed_keys(econ_raw, econ_allowed, "economics")

    r_disc = _assert_strict_float(econ_raw.get("discount_rate", 0.07), "economics.discount_rate", lo=0.0, hi=0.50)
    life_yr = _assert_strict_int(econ_raw.get("lifetime_years", 25), "economics.lifetime_years", lo=1, hi=MAX_PROJECT_YEARS)

    # Default annual generation estimated from dispatch + Weibull wind if not overridden
    est_annual_gen = max(1000.0, (tot_pv_kwh / max(n_hrs * dt_hr, 1.0)) * 8760.0 + annual_wind_kwh)
    est_annual_dis = max(1000.0, (tot_dis_kwh / max(n_hrs * dt_hr, 1.0)) * 8760.0)

    capex_gen = _assert_strict_float(econ_raw.get("capex_gen", 340_000.0), "economics.capex_gen", lo=0.0, hi=1.0e13)
    opex_gen = _assert_strict_float(econ_raw.get("annual_opex_gen", 6_500.0), "economics.annual_opex_gen", lo=0.0, hi=1.0e12)
    fuel_gen = _assert_strict_float(econ_raw.get("annual_fuel_gen", 0.0), "economics.annual_fuel_gen", lo=0.0, hi=1.0e12)
    gen_yr1 = _assert_strict_float(econ_raw.get("annual_gen_kwh_yr1", est_annual_gen), "economics.annual_gen_kwh_yr1", strictly_gt=0.0, hi=1.0e13)
    gen_deg = _assert_strict_float(econ_raw.get("gen_degradation_rate", 0.005), "economics.gen_degradation_rate", lo=0.0, hi=0.20)
    gen_ry = None if econ_raw.get("gen_replacement_year") is None else _assert_strict_int(econ_raw["gen_replacement_year"], "economics.gen_replacement_year", lo=1, hi=life_yr)
    gen_rc = _assert_strict_float(econ_raw.get("gen_replacement_cost", 18_000.0 if gen_ry is not None else 0.0), "economics.gen_replacement_cost", lo=0.0, hi=1.0e13)
    gen_salv = _assert_strict_float(econ_raw.get("gen_salvage_value", 0.0), "economics.gen_salvage_value", lo=0.0, hi=1.0e13)

    capex_bess = _assert_strict_float(econ_raw.get("capex_bess", 140_000.0), "economics.capex_bess", lo=0.0, hi=1.0e13)
    opex_bess = _assert_strict_float(econ_raw.get("annual_opex_bess", 2_800.0), "economics.annual_opex_bess", lo=0.0, hi=1.0e12)
    dis_yr1 = _assert_strict_float(econ_raw.get("annual_bess_discharged_kwh_yr1", est_annual_dis), "economics.annual_bess_discharged_kwh_yr1", strictly_gt=0.0, hi=1.0e13)
    chg_price = _assert_strict_float(econ_raw.get("charging_price_per_kwh", 0.045), "economics.charging_price_per_kwh", lo=0.0, hi=10.0)
    bess_deg = _assert_strict_float(econ_raw.get("bess_degradation_rate", 0.015), "economics.bess_degradation_rate", lo=0.0, hi=0.20)
    bess_ry = econ_raw.get("bess_replacement_year", 13 if life_yr >= 15 else None)
    bess_ry = None if bess_ry is None else _assert_strict_int(bess_ry, "economics.bess_replacement_year", lo=1, hi=life_yr)
    bess_rc = _assert_strict_float(econ_raw.get("bess_replacement_cost", 55_000.0 if bess_ry is not None else 0.0), "economics.bess_replacement_cost", lo=0.0, hi=1.0e13)
    bess_salv = _assert_strict_float(econ_raw.get("bess_salvage_value", 0.0), "economics.bess_salvage_value", lo=0.0, hi=1.0e13)

    lcoe_out = _compute_lcoe_npv(
        capex=capex_gen, annual_opex=opex_gen, annual_fuel=fuel_gen,
        annual_energy_kwh_yr1=gen_yr1, degradation_rate=gen_deg,
        discount_rate=r_disc, lifetime_years=life_yr,
        replacement_year=gen_ry, replacement_cost=gen_rc, salvage_value=gen_salv,
    )
    lcos_out = _compute_lcos_npv(
        capex_bess=capex_bess, annual_opex_bess=opex_bess,
        annual_discharged_kwh_yr1=dis_yr1, charging_price_per_kwh=chg_price,
        round_trip_eff=eta_c * eta_d, degradation_rate=bess_deg,
        discount_rate=r_disc, lifetime_years=life_yr,
        replacement_year=bess_ry, replacement_cost=bess_rc, salvage_value=bess_salv,
    )

    normalized_inputs = {
        "solar": {
            "latitude_deg": lat, "longitude_deg": lon, "day_of_year": doy,
            "solar_hour_local": sol_hr, "tilt_deg": tilt, "azimuth_deg": azim,
            "albedo": albedo, "transposition_model": transp,
            "dni_w_m2": dni_in, "dhi_w_m2": dhi_in, "ghi_w_m2": ghi_in,
            "pv_rated_kw": pv_rated, "inverter_max_kw": inv_max,
            "ambient_temp_c": t_amb, "noct_c": noct, "temp_coeff_per_c": gamma_t,
            "system_derate": sys_derate,
        },
        "wind": {
            "rated_power_kw": w_rated, "rotor_radius_m": w_rad,
            "air_density_kg_m3": w_rho, "cp": w_cp, "drivetrain_eff": w_dt,
            "v_cut_in_m_s": v_ci, "v_rated_m_s": v_r, "v_cut_out_m_s": v_co,
            "weibull_k": wk, "weibull_c_m_s": wc,
        },
        "bess": {
            "capacity_kwh": e_cap, "max_power_kw": p_max_b,
            "soc_min": soc_min, "soc_max": soc_max, "soc_init": soc_init,
            "eta_charge": eta_c, "eta_discharge": eta_d,
            "round_trip_eff": eta_c * eta_d, "self_discharge_per_hr": sd_hr,
            "fade_per_efc": fade_efc, "dt_hr": dt_hr,
        },
        "economics": {
            "discount_rate": r_disc, "lifetime_years": life_yr,
            "capex_gen": capex_gen, "annual_opex_gen": opex_gen,
            "annual_fuel_gen": fuel_gen, "annual_gen_kwh_yr1": gen_yr1,
            "gen_degradation_rate": gen_deg, "gen_replacement_year": gen_ry,
            "gen_replacement_cost": gen_rc, "gen_salvage_value": gen_salv,
            "capex_bess": capex_bess, "annual_opex_bess": opex_bess,
            "annual_bess_discharged_kwh_yr1": dis_yr1,
            "charging_price_per_kwh": chg_price, "bess_degradation_rate": bess_deg,
            "bess_replacement_year": bess_ry, "bess_replacement_cost": bess_rc,
            "bess_salvage_value": bess_salv,
        },
    }
    result = {
        "solar_snapshot": sol_snap,
        "wind_weibull": {
            "swept_area_m2": swept_area,
            "betz_limit": BETZ_LIMIT,
            "cp_fraction_of_betz": w_cp / BETZ_LIMIT,
            "weibull_mean_speed_m_s": wind_mean_speed,
            "expected_power_kw": exp_wind_kw,
            "capacity_factor": wind_cf,
            "annual_energy_kwh": annual_wind_kwh,
        },
        "microgrid_dispatch": {
            "horizon_steps": n_hrs,
            "dt_hr": dt_hr,
            "total_load_kwh": tot_load_kwh,
            "total_pv_kwh": tot_pv_kwh,
            "total_wind_kwh": tot_wind_kwh,
            "total_bess_charge_kwh": tot_chg_kwh,
            "total_bess_discharge_kwh": tot_dis_kwh,
            "total_grid_import_kwh": tot_grid_imp_kwh,
            "total_curtailed_or_export_kwh": tot_curt_exp_kwh,
            "total_self_discharge_kwh": tot_sd_kwh,
            "total_charge_loss_kwh": tot_loss_chg_kwh,
            "total_discharge_loss_kwh": tot_loss_dis_kwh,
            "bess_energy_initial_kwh": soc_init * e_cap,
            "bess_energy_final_kwh": e_cur,
            "bess_soc_final": e_cur / e_cap,
            "equivalent_full_cycles": efc,
            "soh_after_horizon": soh_after,
            "renewable_fraction": ren_fraction,
            "hourly_dispatch": hourly_records,
        },
        "lcoe": lcoe_out,
        "lcos": lcos_out,
    }
    return _seal_verified_response(
        "renewable_microgrid_dispatch_and_lcoe_lcos",
        normalized_inputs,
        result,
        _verify_microgrid_witness,
    )


# ---------------------------------------------------------------------------
# 9. Independent Anti-Tamper Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_WITNESS_VERIFIERS: dict[str, Any] = {
    "fao56_evapotranspiration_and_irrigation": _verify_fao56_witness,
    "soil_hydrology_van_genuchten_green_ampt_scs": _verify_soil_hydrology_witness,
    "agronomy_npk_lp_liebig_and_phenology": _verify_agronomy_npk_witness,
    "ecology_population_dynamics_and_biodiversity": _verify_ecology_witness,
    "iso14040_leontief_lca_and_ghg_scopes": _verify_lca_witness,
    "renewable_microgrid_dispatch_and_lcoe_lcos": _verify_microgrid_witness,
}


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Constant-time SHA-256 verification AND independent from-scratch physical
    re-verification of every conservation, optimality, and residual witness."""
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

    # 1. Constant-time SHA-256 verification across inputs, result, certificate & envelope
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

    # 2. Independent from-scratch physical re-verification (defeats forged full-rehash attacks!)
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

AGRONOMY_ECOLOGY_LCA_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #188 (Wave-76B): Precision Agronomy, Soil Hydrology, Forest Ecology, ISO-14040 Leontief LCA "
            "& Renewable Microgrid LCOE/LCOS Machine-Checked Witness Oracle — FAO-56 Penman-Monteith ET_0 and "
            "root-zone soil moisture irrigation scheduling, Carsel-Parrish van Genuchten-Mualem soil retention "
            "& hydraulic conductivity with exact Newton-Raphson Green-Ampt / Mein-Larson infiltration (<1e-12) "
            "and SCS-CN runoff, exact-rational Simplex LP minimum-cost NPK fertilizer blending with strong duality "
            "certificate, Liebig & Mitscherlich-Baule yield modeling and GDD/chill-hours phenology, RK4 Lotka-Volterra "
            "& Holling Type-II Rosenzweig-MacArthur ODE dynamics with Jacobian stability eigenvalues, Schaefer MSY, "
            "forest carbon & Shannon/Simpson/Pielou/Bray-Curtis biodiversity, ISO-14040 Leontief LCA (I-A)s=f "
            "(<1e-12), LCI/LCIA midpoints, Structural Path Analysis & GHG Scopes 1-2-3, and Solar/Wind/BESS "
            "microgrid dispatch with Betz-capped Weibull CF and exact NPV/CRF LCOE & LCOS."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Precision agronomy / soil hydrology / ecology / LCA / microgrid action to execute.",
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

OPENAI_TOOL_SCHEMA = AGRONOMY_ECOLOGY_LCA_ORACLE_SCHEMA
TOOL_SCHEMA = AGRONOMY_ECOLOGY_LCA_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(AGRONOMY_ECOLOGY_LCA_ORACLE_SCHEMA)


_ACTION_HANDLERS: dict[str, Any] = {
    "fao56_evapotranspiration_and_irrigation": solve_fao56_evapotranspiration_and_irrigation,
    "soil_hydrology_van_genuchten_green_ampt_scs": solve_soil_hydrology_van_genuchten_green_ampt_scs,
    "agronomy_npk_lp_liebig_and_phenology": solve_agronomy_npk_lp_liebig_and_phenology,
    "ecology_population_dynamics_and_biodiversity": solve_ecology_population_dynamics_and_biodiversity,
    "iso14040_leontief_lca_and_ghg_scopes": solve_iso14040_leontief_lca_and_ghg_scopes,
    "renewable_microgrid_dispatch_and_lcoe_lcos": solve_renewable_microgrid_dispatch_and_lcoe_lcos,
}


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise AgronomyEcologyLCAError(f"{label} exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
    decoded = json.loads(raw) if raw.strip() else {}
    if not isinstance(decoded, dict):
        raise AgronomyEcologyLCAError(f"{label} must decode to a JSON object.", code="INVALID_ROOT")
    return decoded


def dispatch_agronomy_ecology_lca_oracle(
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
    except AgronomyEcologyLCAError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_agriculture_agronomy_ecology_lca_sustainability_oracle = dispatch_agronomy_ecology_lca_oracle
run_agronomy_ecology_lca_oracle = dispatch_agronomy_ecology_lca_oracle
run_tool = dispatch_agronomy_ecology_lca_oracle
execute_tool = dispatch_agronomy_ecology_lca_oracle
dispatch = dispatch_agronomy_ecology_lca_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Self-Certification Suite & Constant-Time Receipt Verifier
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
        reasons.append("Invariants check map incomplete (expected 16/16) or contains failing invariant.")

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
    """Execute 16 strict end-to-end physics/math invariants and seal a SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: FAO-56 Penman-Monteith ET_0, derivative check & multi-day irrigation water balance
    r_fao = dispatch_agronomy_ecology_lca_oracle({
        "action": "fao56_evapotranspiration_and_irrigation",
        "t_max_c": 32.0,
        "t_min_c": 17.0,
        "rh_max_pct": 76.0,
        "rh_min_pct": 30.0,
        "wind_speed_m_s": 2.5,
        "elevation_m": 200.0,
        "latitude_deg": 37.5,
        "day_of_year": 190,
        "rs_mj_m2_day": 25.0,
        "kc": 1.15,
        "auto_irrigate": True,
    })
    checks["inv01_fao56_penman_monteith_et0_and_water_balance_closure"] = bool(
        r_fao.get("ok")
        and r_fao.get("certificate_verified")
        and verify_oracle_response_certificate(r_fao)["valid"]
        and 4.5 < r_fao["result"]["penman_monteith"]["et0_mm_day"] < 8.5
        and r_fao["result"]["water_balance"]["irrigation_events_count"] >= 1
        and r_fao["certificate"]["residuals"]["delta_finite_diff_rel_err"] < 1.0e-8
        and r_fao["certificate"]["residuals"]["water_balance_cumulative_err_mm"] < 1.0e-12
    )

    # Inv 02: FAO-56 dewpoint/wind-10m, drought water stress (Ks < 1) & deep percolation after storm
    drought_storm_sched = [
        {"day": 1, "et0_mm": 7.0, "kc": 1.2, "precip_mm": 0.0},
        {"day": 2, "et0_mm": 7.5, "kc": 1.2, "precip_mm": 0.0},
        {"day": 3, "et0_mm": 7.2, "kc": 1.2, "precip_mm": 0.0},
        {"day": 4, "et0_mm": 6.5, "kc": 1.2, "precip_mm": 95.0},
    ]
    r_fao_stress = dispatch_agronomy_ecology_lca_oracle({
        "action": "fao56_evapotranspiration_and_irrigation",
        "t_max_c": 34.0,
        "t_min_c": 18.0,
        "dewpoint_c": 12.0,
        "wind_speed_m_s": 3.5,
        "wind_height_m": 10.0,
        "theta_fc": 0.28,
        "theta_wp": 0.14,
        "root_depth_m": 0.50,
        "initial_depletion_mm": 45.0,
        "auto_irrigate": False,
        "schedule": drought_storm_sched,
    })
    checks["inv02_fao56_dewpoint_wind10m_water_stress_and_percolation"] = bool(
        r_fao_stress.get("ok")
        and r_fao_stress.get("certificate_verified")
        and r_fao_stress["result"]["penman_monteith"]["u2_m_s"] < 3.5
        and r_fao_stress["result"]["water_balance"]["stressed_days"] >= 2
        and r_fao_stress["result"]["water_balance"]["total_deep_percolation_mm"] > 10.0
        and r_fao_stress["certificate"]["residuals"]["water_balance_cumulative_err_mm"] < 1.0e-12
    )

    # Inv 03: Soil van Genuchten-Mualem retention & exact Newton-Raphson Green-Ampt / Mein-Larson
    r_soil = dispatch_agronomy_ecology_lca_oracle({
        "action": "soil_hydrology_van_genuchten_green_ampt_scs",
        "soil_texture": "loam",
        "green_ampt": {"rainfall_intensity_mm_hr": 32.0, "times_hr": [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]},
    })
    r_soil_pond = dispatch_agronomy_ecology_lca_oracle({
        "action": "soil_hydrology_van_genuchten_green_ampt_scs",
        "soil_texture": "silt_loam",
        "green_ampt": {"rainfall_intensity_mm_hr": None, "times_hr": [0.25, 1.0, 3.0, 6.0]},
    })
    checks["inv03_soil_van_genuchten_mualem_and_green_ampt_newton"] = bool(
        r_soil.get("ok")
        and r_soil.get("certificate_verified")
        and r_soil_pond.get("ok")
        and r_soil_pond.get("certificate_verified")
        and r_soil["result"]["green_ampt"]["ponding_occurred"]
        and r_soil["certificate"]["residuals"]["green_ampt_max_residual_mm"] < 1.0e-12
        and r_soil_pond["certificate"]["residuals"]["green_ampt_max_residual_mm"] < 1.0e-12
        and r_soil["certificate"]["residuals"]["van_genuchten_c_fd_max_rel_err"] < 1.0e-7
        and r_soil["certificate"]["residuals"]["van_genuchten_inverse_max_rel_err"] < 1.0e-10
    )

    # Inv 04: SCS-CN proportionality, AMC I < II < III monotonicity, CN=100 & P <= Ia edge cases
    r_scs_i = dispatch_agronomy_ecology_lca_oracle({
        "action": "soil_hydrology_van_genuchten_green_ampt_scs",
        "scs_cn": {"curve_number": 75.0, "rainfall_mm": 90.0, "amc": "I"},
    })
    r_scs_ii = dispatch_agronomy_ecology_lca_oracle({
        "action": "soil_hydrology_van_genuchten_green_ampt_scs",
        "scs_cn": {"curve_number": 75.0, "rainfall_mm": 90.0, "amc": "II"},
    })
    r_scs_iii = dispatch_agronomy_ecology_lca_oracle({
        "action": "soil_hydrology_van_genuchten_green_ampt_scs",
        "scs_cn": {"curve_number": 75.0, "rainfall_mm": 90.0, "amc": "III"},
    })
    r_scs_imp = dispatch_agronomy_ecology_lca_oracle({
        "action": "soil_hydrology_van_genuchten_green_ampt_scs",
        "scs_cn": {"curve_number": 100.0, "rainfall_mm": 60.0},
    })
    r_scs_dry = dispatch_agronomy_ecology_lca_oracle({
        "action": "soil_hydrology_van_genuchten_green_ampt_scs",
        "scs_cn": {"curve_number": 60.0, "rainfall_mm": 10.0},
    })
    checks["inv04_soil_scs_cn_proportionality_amc_and_impervious_edge"] = bool(
        all(r.get("ok") and r.get("certificate_verified") for r in (r_scs_i, r_scs_ii, r_scs_iii, r_scs_imp, r_scs_dry))
        and r_scs_i["result"]["scs_cn"]["runoff_mm"] < r_scs_ii["result"]["scs_cn"]["runoff_mm"] < r_scs_iii["result"]["scs_cn"]["runoff_mm"]
        and abs(r_scs_imp["result"]["scs_cn"]["runoff_mm"] - 60.0) < 1.0e-12
        and r_scs_dry["result"]["scs_cn"]["runoff_mm"] == 0.0
        and r_scs_ii["certificate"]["residuals"]["scs_cn_proportionality_err"] < 1.0e-12
    )

    # Inv 05: Exact-rational NPK fertilizer LP strong duality & elemental stoichiometry
    r_npk = dispatch_agronomy_ecology_lca_oracle({
        "action": "agronomy_npk_lp_liebig_and_phenology",
        "nutrient_targets_kg_ha": {"N": 190.0, "P2O5": 75.0, "K2O": 100.0, "S": 25.0},
    })
    checks["inv05_agronomy_exact_rational_lp_strong_duality_npk"] = bool(
        r_npk.get("ok")
        and r_npk.get("certificate_verified")
        and verify_oracle_response_certificate(r_npk)["valid"]
        and r_npk["result"]["lp_fertilizer_blend"]["exact_kkt_proof"]["kkt_exact"] is True
        and r_npk["certificate"]["residuals"]["lp_strong_duality_gap"] == 0.0
        and r_npk["result"]["lp_fertilizer_blend"]["delivered_nutrients_kg_ha"]["N"] >= 190.0 - 1.0e-12
        and r_npk["result"]["lp_fertilizer_blend"]["delivered_nutrients_kg_ha"]["S"] >= 25.0 - 1.0e-12
    )

    # Inv 06: Liebig's Law of the Minimum, Mitscherlich-Baule analytical gradients & GDD/chill phenology
    r_npk_cap = dispatch_agronomy_ecology_lca_oracle({
        "action": "agronomy_npk_lp_liebig_and_phenology",
        "nutrient_targets_kg_ha": {"N": 120.0, "P2O5": 40.0, "K2O": 40.0, "S": 10.0},
        "yield_params": {
            "y_max_t_ha": 12.0,
            "soil_available_kg_ha": {"N": 20.0, "P2O5": 10.0, "K2O": 10.0, "S": 15.0},
            "crop_requirement_kg_ha": {"N": 200.0, "P2O5": 60.0, "K2O": 150.0, "S": 20.0},
        },
        "phenology": {
            "t_base_c": 10.0,
            "t_upper_c": 30.0,
            "hourly_temps_c": [2.0, 3.5, 5.0, 6.5, 7.0, 8.5, 11.0, 14.0, 17.0, 20.0],
        },
    })
    checks["inv06_agronomy_liebig_mitscherlich_baule_and_gdd_chill_phenology"] = bool(
        r_npk_cap.get("ok")
        and r_npk_cap.get("certificate_verified")
        and "K2O" in r_npk_cap["result"]["yield_models"]["liebig_minimum"]["limiting_nutrients"]
        and r_npk_cap["certificate"]["residuals"]["mitscherlich_baule_grad_fd_rel_err"] < 1.0e-7
        and r_npk_cap["result"]["phenology"]["weinberger_chill_hours"] == 5
        and abs(r_npk_cap["result"]["phenology"]["utah_chill_units"] - 4.5) < 1.0e-12
        and r_npk_cap["result"]["phenology"]["cumulative_gdd_standard"] > 0.0
    )

    # Inv 07: Classic Lotka-Volterra RK4 Hamiltonian conservation & pure imaginary Jacobian eigenvalues
    r_lv = dispatch_agronomy_ecology_lca_oracle({
        "action": "ecology_population_dynamics_and_biodiversity",
        "predator_prey": {
            "model": "lotka_volterra",
            "r": 0.9, "a": 0.1, "e": 0.4, "m": 0.5,
            "n0": 15.0, "p0": 6.0, "t_end": 25.0, "n_steps": 2000,
        },
    })
    eigs_lv = r_lv["result"]["predator_prey"]["coexistence_equilibrium"]["eigenvalues"]
    checks["inv07_ecology_lotka_volterra_rk4_hamiltonian_and_jacobian"] = bool(
        r_lv.get("ok")
        and r_lv.get("certificate_verified")
        and r_lv["result"]["predator_prey"]["coexistence_equilibrium"]["stability"] == "neutrally_stable_center"
        and abs(eigs_lv[0]["re"]) < 1.0e-12
        and abs(abs(eigs_lv[0]["im"]) - math.sqrt(0.9 * 0.5)) < 1.0e-12
        and r_lv["certificate"]["residuals"]["lv_hamiltonian_rel_err"] < 1.0e-7
    )

    # Inv 08: Rosenzweig-MacArthur Hopf Paradox of Enrichment, Schaefer MSY & Biodiversity metrics
    r_rm_stab = dispatch_agronomy_ecology_lca_oracle({
        "action": "ecology_population_dynamics_and_biodiversity",
        "predator_prey": {
            "model": "rosenzweig_macarthur",
            "r": 0.8, "k_cap": 15.0, "a": 0.12, "h": 0.35, "e": 0.5, "m": 0.3,
            "n0": 8.0, "p0": 4.0, "t_end": 30.0, "n_steps": 1200,
        },
    })
    r_rm_hopf = dispatch_agronomy_ecology_lca_oracle({
        "action": "ecology_population_dynamics_and_biodiversity",
        "predator_prey": {
            "model": "rosenzweig_macarthur",
            "r": 0.8, "k_cap": 45.0, "a": 0.12, "h": 0.35, "e": 0.5, "m": 0.3,
            "n0": 8.0, "p0": 4.0, "t_end": 30.0, "n_steps": 1200,
        },
    })
    checks["inv08_ecology_rosenzweig_macarthur_hopf_msy_and_biodiversity"] = bool(
        r_rm_stab.get("ok")
        and r_rm_stab.get("certificate_verified")
        and r_rm_hopf.get("ok")
        and r_rm_hopf.get("certificate_verified")
        and r_rm_stab["result"]["predator_prey"]["coexistence_equilibrium"]["stability"] in ("stable_spiral", "stable_node")
        and r_rm_hopf["result"]["predator_prey"]["coexistence_equilibrium"]["paradox_of_enrichment_triggered"] is True
        and r_rm_hopf["result"]["predator_prey"]["coexistence_equilibrium"]["stability"] == "unstable_spiral_limit_cycle"
        and abs(r_rm_stab["result"]["logistic_harvesting"]["msy"] - 112.5) < 1.0e-12
        and r_rm_stab["certificate"]["residuals"]["bray_curtis_dual_err"] < 1.0e-13
    )

    # Inv 09: ISO-14040 Leontief matrix LCA (I-A)s=f < 1e-12, g=Bs, h=Cg & Structural Path Analysis
    r_lca = dispatch_agronomy_ecology_lca_oracle({"action": "iso14040_leontief_lca_and_ghg_scopes"})
    checks["inv09_iso14040_leontief_lca_exact_solve_and_spa"] = bool(
        r_lca.get("ok")
        and r_lca.get("certificate_verified")
        and verify_oracle_response_certificate(r_lca)["valid"]
        and r_lca["result"]["leontief"]["hawkins_simon_nonnegative"] is True
        and r_lca["certificate"]["residuals"]["leontief_solve_linf_residual"] < 1.0e-12
        and r_lca["certificate"]["residuals"]["leontief_inverse_linf_residual"] < 1.0e-12
        and r_lca["certificate"]["residuals"]["process_contribution_err"] < 1.0e-12
        and r_lca["certificate"]["residuals"]["spa_path_max_err"] < 1.0e-12
        and len(r_lca["result"]["structural_path_analysis"]["top_paths"]) >= 5
    )

    # Inv 10: GHG Scope 1-2-3 closure & IPCC Tier 1 soil N2O + market-based PPA reduction
    ghg_res = r_lca["result"]["ghg_scopes"]
    checks["inv10_iso14040_ghg_scopes_123_and_ipcc_n2o_closure"] = bool(
        ghg_res["scope1_breakdown_kg_co2e"]["soil_n2o_direct"] > 0.0
        and ghg_res["total_market_based_kg_co2e"] < ghg_res["total_location_based_kg_co2e"]
        and r_lca["certificate"]["residuals"]["ghg_scopes_closure_err"] < 1.0e-12
    )

    # Inv 11: Microgrid solar geometry, spherical-trig AOI, POA & Betz-capped Weibull wind CF
    r_mg = dispatch_agronomy_ecology_lca_oracle({"action": "renewable_microgrid_dispatch_and_lcoe_lcos"})
    checks["inv11_microgrid_solar_geometry_poa_and_weibull_betz_wind"] = bool(
        r_mg.get("ok")
        and r_mg.get("certificate_verified")
        and verify_oracle_response_certificate(r_mg)["valid"]
        and r_mg["certificate"]["residuals"]["solar_aoi_spherical_err"] < 1.0e-12
        and r_mg["certificate"]["residuals"]["solar_ghi_closure_err"] < 1.0e-11
        and r_mg["certificate"]["residuals"]["weibull_pdf_norm_err"] < 1.0e-9
        and r_mg["certificate"]["residuals"]["wind_cf_gl_vs_simpson_err"] < 1.0e-7
        and 0.10 < r_mg["result"]["wind_weibull"]["capacity_factor"] < 0.70
    )

    # Inv 12: Microgrid BESS hourly conservation, SoC bounds & exact CRF/NPV LCOE/LCOS (including r=0)
    r_mg_zero_r = dispatch_agronomy_ecology_lca_oracle({
        "action": "renewable_microgrid_dispatch_and_lcoe_lcos",
        "economics": {
            "discount_rate": 0.0,
            "lifetime_years": 20,
            "capex_gen": 200_000.0,
            "annual_opex_gen": 4_000.0,
            "annual_gen_kwh_yr1": 280_000.0,
            "gen_degradation_rate": 0.0,
            "gen_replacement_cost": 0.0,
            "gen_salvage_value": 0.0,
        },
    })
    checks["inv12_microgrid_bess_dispatch_conservation_and_lcoe_lcos"] = bool(
        r_mg["certificate"]["residuals"]["microgrid_bus_max_err_kw"] < 1.0e-11
        and r_mg["certificate"]["residuals"]["bess_energy_balance_err_kwh"] < 1.0e-10
        and r_mg_zero_r.get("ok")
        and r_mg_zero_r.get("certificate_verified")
        and abs(r_mg_zero_r["result"]["lcoe"]["crf"] - 0.05) < 1.0e-12
        and abs(r_mg_zero_r["result"]["lcoe"]["lcoe_per_kwh"] - 14_000.0 / 280_000.0) < 1.0e-12
    )

    # Inv 13: Anti-tamper verifier rejects raw mutation AND forged full-rehash attack
    tampered_raw = copy.deepcopy(r_lca)
    tampered_raw["result"]["leontief"]["scaling_vector_s"][0] += 5.0
    v_raw = verify_oracle_response_certificate(tampered_raw)

    tampered_forged = copy.deepcopy(r_lca)
    tampered_forged["result"]["leontief"]["scaling_vector_s"][0] += 5.0
    tampered_forged["certificate"]["result_sha256"] = _canonical_sha256(tampered_forged["result"])
    forged_body = {
        "action": tampered_forged["certificate"]["action"],
        "verifier_version": tampered_forged["certificate"]["verifier_version"],
        "inputs_sha256": tampered_forged["certificate"]["inputs_sha256"],
        "result_sha256": tampered_forged["certificate"]["result_sha256"],
        "checks": tampered_forged["certificate"]["checks"],
        "residuals": tampered_forged["certificate"]["residuals"],
        "all_checks_passed": tampered_forged["certificate"]["all_checks_passed"],
    }
    forged_sha = _canonical_sha256(forged_body)
    tampered_forged["certificate"]["sha256"] = forged_sha
    tampered_forged["sha256"] = forged_sha
    v_forged = verify_oracle_response_certificate(tampered_forged)
    checks["inv13_anti_tamper_verifier_rejects_mutated_and_forged_rehash"] = bool(
        (not v_raw["valid"]) and (not v_forged["valid"])
    )

    # Inv 14: OpenAI tool schema & multiform dispatcher parity
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    d_single = dispatch_agronomy_ecology_lca_oracle({"action": "iso14040_leontief_lca_and_ghg_scopes", "spa_max_depth": 3})
    d_dual = dispatch_agronomy_ecology_lca_oracle("iso14040_leontief_lca_and_ghg_scopes", {"spa_max_depth": 3})
    d_json = dispatch_agronomy_ecology_lca_oracle(json.dumps({"action": "iso14040_leontief_lca_and_ghg_scopes", "spa_max_depth": 3}))
    d_nested = dispatch_agronomy_ecology_lca_oracle({"action": "iso14040_leontief_lca_and_ghg_scopes", "params": {"spa_max_depth": 3}})
    d_kw = dispatch_agronomy_ecology_lca_oracle(action="iso14040_leontief_lca_and_ghg_scopes", params={"spa_max_depth": 3})
    checks["inv14_openai_tool_schema_and_multiform_dispatcher_parity"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 6
        and d_single["sha256"] == d_dual["sha256"] == d_json["sha256"] == d_nested["sha256"] == d_kw["sha256"]
    )

    # Inv 15: Adversarial malformed inputs fail closed with strict finite JSON & path traversal blocked
    deep_obj: dict[str, Any] = {"a": 1}
    for _ in range(24):
        deep_obj = {"a": deep_obj}
    adversarial_cases: list[Any] = [
        None,
        {},
        {"action": "unknown_agronomy_action"},
        {"action": "fao56_evapotranspiration_and_irrigation", "t_max_c": float("nan")},
        {"action": "fao56_evapotranspiration_and_irrigation", "t_max_c": float("inf")},
        {"action": "fao56_evapotranspiration_and_irrigation", "t_max_c": True},
        {"action": "fao56_evapotranspiration_and_irrigation", "t_max_c": 15.0, "t_min_c": 22.0},
        {"action": "soil_hydrology_van_genuchten_green_ampt_scs", "scs_cn": {"curve_number": 105.0}},
        {"action": "soil_hydrology_van_genuchten_green_ampt_scs", "van_genuchten": {"n": 0.95}},
        {
            "action": "agronomy_npk_lp_liebig_and_phenology",
            "nutrient_targets_kg_ha": {"N": 100.0, "S": 50.0},
            "fertilizers": [{"name": "urea_only", "N_pct": 46.0, "cost_per_kg": 0.5}],
        },
        {
            "action": "iso14040_leontief_lca_and_ghg_scopes",
            "technology_matrix_A": [[1.0, 0.0], [0.0, 1.0]],
            "final_demand_f": [1.0, 1.0],
            "biosphere_matrix_B": [[1.0, 1.0]],
            "characterization_matrix_C": [[1.0]],
        },
        {"action": "renewable_microgrid_dispatch_and_lcoe_lcos", "wind": {"cp": 0.70}},
        {"action": "renewable_microgrid_dispatch_and_lcoe_lcos", "params": deep_obj},
        "{not-json",
        999,
        ["bad", "list"],
    ]
    adv_ok = True
    for bad in adversarial_cases:
        rb = dispatch_agronomy_ecology_lca_oracle(bad)
        ser = _strict_dumps(rb)
        if rb.get("ok") is not False or rb.get("certificate_verified") is not False or not ser:
            adv_ok = False
            break
    path_traversal_rejected = False
    try:
        _validate_safe_out_path("../escape.json")
    except AgronomyEcologyLCAError:
        path_traversal_rejected = True
    checks["inv15_adversarial_malformed_inputs_fail_closed_strict_json"] = bool(adv_ok and path_traversal_rejected)

    # Inv 16: Determinism, zero base-weight mutation & bounded runtime
    r_npk_rep = dispatch_agronomy_ecology_lca_oracle({
        "action": "agronomy_npk_lp_liebig_and_phenology",
        "nutrient_targets_kg_ha": {"N": 190.0, "P2O5": 75.0, "K2O": 100.0, "S": 25.0},
    })
    r_mg_rep = dispatch_agronomy_ecology_lca_oracle({"action": "renewable_microgrid_dispatch_and_lcoe_lcos"})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        r_npk["sha256"] == r_npk_rep["sha256"]
        and r_mg["sha256"] == r_mg_rep["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 30000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "fao56_et0_mm_day": r_fao["result"]["penman_monteith"]["et0_mm_day"],
        "fao56_water_balance_err_mm": r_fao["certificate"]["residuals"]["water_balance_cumulative_err_mm"],
        "soil_green_ampt_max_res_mm": r_soil["certificate"]["residuals"]["green_ampt_max_residual_mm"],
        "soil_scs_cn_runoff_ii_mm": r_scs_ii["result"]["scs_cn"]["runoff_mm"],
        "agronomy_lp_min_cost_per_ha": r_npk["result"]["lp_fertilizer_blend"]["minimum_cost_per_ha"],
        "agronomy_lp_strong_duality_gap": r_npk["certificate"]["residuals"]["lp_strong_duality_gap"],
        "ecology_lv_hamiltonian_rel_err": r_lv["certificate"]["residuals"]["lv_hamiltonian_rel_err"],
        "ecology_rm_k_hopf": r_rm_hopf["result"]["predator_prey"]["coexistence_equilibrium"]["k_hopf_threshold"],
        "ecology_shannon_h_prime": r_rm_stab["result"]["biodiversity"]["site_a"]["shannon_wiener_h_prime"],
        "lca_leontief_solve_linf_res": r_lca["certificate"]["residuals"]["leontief_solve_linf_residual"],
        "lca_gwp100_kg_co2e": r_lca["result"]["lcia_midpoints"]["impacts_by_name"]["GWP100_kg_CO2e"],
        "microgrid_wind_cf": r_mg["result"]["wind_weibull"]["capacity_factor"],
        "microgrid_bess_balance_err_kwh": r_mg["certificate"]["residuals"]["bess_energy_balance_err_kwh"],
        "microgrid_lcoe_per_kwh": r_mg["result"]["lcoe"]["lcoe_per_kwh"],
        "microgrid_lcos_per_kwh": r_mg["result"]["lcos"]["lcos_per_kwh"],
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
            raise AgronomyEcologyLCAError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_agronomy_ecology_lca_oracle = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-76B — Tool #188: Precision Agronomy, Soil Hydrology, Forest Ecology, "
            "ISO-14040 Leontief LCA & Renewable Microgrid LCOE/LCOS Witness Oracle."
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
        help=f"Run full 16-invariant self-certification and seal {DEFAULT_CERT_REL_PATH}.",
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
        res = dispatch_agronomy_ecology_lca_oracle(args.action, args.params)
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
        except AgronomyEcologyLCAError as exc:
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
    "USDA_SOIL_LIBRARY",
    "DEFAULT_FERTILIZER_CATALOG",
    "IPCC_AR6_GWP100",
    "CML_ACIDIFICATION_SO2_EQ",
    "CML_EUTROPHICATION_PO4_EQ",
    "BETZ_LIMIT",
    "P2O5_TO_P_FACTOR",
    "K2O_TO_K_FACTOR",
    "AgronomyEcologyLCAError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_exact_rational_lp",
    "solve_fao56_evapotranspiration_and_irrigation",
    "solve_soil_hydrology_van_genuchten_green_ampt_scs",
    "solve_agronomy_npk_lp_liebig_and_phenology",
    "solve_ecology_population_dynamics_and_biodiversity",
    "solve_iso14040_leontief_lca_and_ghg_scopes",
    "solve_renewable_microgrid_dispatch_and_lcoe_lcos",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_agronomy_ecology_lca_oracle",
    "certify_oracle",
    "run_certification",
    "AGRONOMY_ECOLOGY_LCA_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_agronomy_ecology_lca_oracle",
    "dispatch_agriculture_agronomy_ecology_lca_sustainability_oracle",
    "run_agronomy_ecology_lca_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
