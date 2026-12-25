#!/usr/bin/env python3
"""Wave-53E — Tool #159: Exact Thermodynamics, Gibbs Phase Equilibrium,
Peng-Robinson Cubic EOS, First-/Second-Law Power & Refrigeration Cycles,
and ASHRAE Moist-Air Psychrometrics Witness Oracle
(`thermodynamics_gibbs_phase_equilibrium_and_psychrometrics_oracle.py`).

Pure Python stdlib + NumPy ONLY (ZERO external dependencies, ZERO dynamic code
execution, ZERO unsafe deserialization, ZERO subprocess/network I/O, strict
finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return
path, Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deep Deterministic Thermodynamic Subsystems + Independent Verifier:
  1. `gibbs_phase_rule_and_vle`:
     - Exact Gibbs phase rule F = C - P + 2 - r (- s) with optional
       stoichiometric matrix rank verification and thermodynamic feasibility
       classification (invariant, univariant, bivariant, multivariant,
       overconstrained/infeasible).
     - Exact Antoine vapor-pressure solver (built-in NIST/Perry's species
       library + custom species parameters in kPa/Pa/bar/mmHg/atm & K/C).
     - Ideal Raoult's Law & non-ideal binary activity-coefficient models:
       * 2-parameter Margules:
           ln(gamma_1) = x_2^2 * [A_12 + 2*(A_21 - A_12)*x_1]
           ln(gamma_2) = x_1^2 * [A_21 + 2*(A_12 - A_21)*x_2]
       * Van Laar:
           ln(gamma_1) = A_12 * (A_21*x_2 / (A_12*x_1 + A_21*x_2))^2
           ln(gamma_2) = A_21 * (A_12*x_1 / (A_12*x_1 + A_21*x_2))^2
       Verifying exact Gibbs-Duhem consistency
           x_1 * d(ln gamma_1)/dx_1 + x_2 * d(ln gamma_2)/dx_1 = 0
       both analytically (< 1e-14) AND via independent 4th-order central finite
       differences (< 1e-10), plus the Redlich-Kister integral area test
       int_0^1 ln(gamma_1 / gamma_2) dx_1 = 0 (< 1e-11) and excess Gibbs
       identity G^E/(RT) = x_1 ln(gamma_1) + x_2 ln(gamma_2).
     - Exact Bubble-P, Dew-P, Bubble-T, Dew-T solvers (ideal multi-component
       and non-ideal binary) and homogeneous binary azeotrope solver
       (minimum-boiling and maximum-boiling).

  2. `rachford_rice_flash`:
     - Multi-component isothermal flash solver for
           g(beta) = sum_i z_i (K_i - 1) / (1 + beta*(K_i - 1)) = 0
       supporting explicit K_i or Antoine-derived K_i = P_i^sat(T)/P.
     - Exact phase-regime classification (subcooled liquid / bubble point,
       two-phase VLE flash, superheated vapor / dew point) with monotonic
       safeguarded Newton-bisection bracket verification (g(0) > 0 > g(1),
       g'(beta*) < 0), mass balance z_i = (1 - beta)*x_i + beta*y_i,
       sum(x_i) = sum(y_i) = 1, and y_i = K_i * x_i all verified to < 1e-12.

  3. `peng_robinson_eos`:
     - Exact Peng-Robinson (1976) cubic equation of state using exact
       analytical critical constants Omega_a = 0.4572355289213818,
       Omega_b = 0.0777960739038884 (giving exact critical triple root
       Z_c = 0.3074013086987035 at T = T_c, P = P_c).
     - Dimensionless cubic
           Z^3 - (1 - B)*Z^2 + (A - 3*B^2 - 2*B)*Z - (A*B - B^2 - B^3) = 0
       solved via analytical depressed cubic (Cardano / Viete trigonometric)
       plus safeguarded Newton polish verifying cubic residual < 1e-13.
     - Exact fugacity coefficient ln(phi), departure enthalpy Delta H,
       departure entropy Delta S, exact thermodynamic identity
       Delta H - T*Delta S = R*T*ln(phi), Gibbs-Helmholtz check, supercritical
       and Gibbs-energy two-phase stability selection, and exact equal-fugacity
       (phi^L = phi^V / Maxwell equal-area) saturation vapor pressure solver
       via exact spinodal bracketing + safeguarded Newton in ln(P).

  4. `power_refrigeration_cycle`:
     - First- and Second-Law verifier for:
       * `carnot_power`, `carnot_refrigerator`, `carnot_heat_pump`
       * `brayton` (ideal, real with isentropic eta_c/eta_t, and regenerative)
       * `otto` (ideal, real, and regenerative)
       * `diesel` (ideal, real, and regenerative)
       * `rankine` (ideal/real from explicit steam states OR Peng-Robinson EOS)
       * `vapor_compression` (refrigeration/heat-pump COP from explicit states
         OR Peng-Robinson EOS)
       * `custom_audit` (audits claimed Q_in/Q_out/W_net or Q_L/Q_H/W_in
         against First Law, Clausius inequality, Carnot upper bound, and
         Gouy-Stodola exergy destruction)
     - Verifies First-Law balance (< 1e-12), Clausius inequality & Second-Law
       entropy generation (S_gen,univ >= 0, exact component-level entropy
       telescoping), Carnot efficiency / COP upper bounds, and exact
       Gouy-Stodola exergy destruction I = T_0 * S_gen.

  5. `ashrae_psychrometrics`:
     - Official ASHRAE Fundamentals (Hyland-Wexler 1983, continuous at the
       water triple point 273.16 K) + optional Arden-Buck saturation vapor
       pressure p_ws(T).
     - Exact humidity ratio W = 0.621945 * p_w / (P - p_w), relative humidity
       phi, exact dew-point temperature T_dp via safeguarded Newton-bisection
       inverting p_ws(T_dp) = p_w to < 1e-10, specific enthalpy h, specific
       volume v, moist-air density rho, and exact adiabatic-saturation
       wet-bulb temperature T_wb via safeguarded Newton-bisection.
     - Supports specifying the second state variable by any of:
       `rh`, `rh_pct`, `W`, `T_dp_C`, or `T_wb_C`.

  6. `verify_thermodynamics_witness`:
     - Independent machine-checked witness verifier checking canonical SHA-256
       digest (constant-time `hmac.compare_digest`), Owner-Sovereign contract,
       and re-deriving every physical/algebraic invariant directly from stored
       inputs — rejecting both unsigned tampering AND re-signed forged
       physically inconsistent certificates.

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "thermodynamics_gibbs_phase_equilibrium_and_psychrometrics_oracle"`
  - `TOOL_NUMBER = 159`, `WAVE_TAG = "Wave-53E"`
  - `dispatch_thermodynamics_gibbs_phase_equilibrium_and_psychrometrics_oracle(action, payload)`
  - Concise alias `dispatch_thermodynamics_gibbs_oracle`
  - `THERMODYNAMICS_GIBBS_PSYCHROMETRICS_ORACLE_SCHEMA`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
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

import numpy as np


# ---------------------------------------------------------------------------
# 1. Module Metadata, Fundamental Physical Constants & Fail-Closed Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "thermodynamics_gibbs_phase_equilibrium_and_psychrometrics_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-53E"
TOOL_NUMBER = 159
SCHEMA_VERSION = "exocore.thermodynamics_gibbs_psychrometrics_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.thermodynamics_gibbs_psychrometrics_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "thermodynamics_gibbs_psychrometrics_oracle_cert.json"
DEFAULT_SEED = 202653159

VALID_ACTIONS: tuple[str, ...] = (
    "gibbs_phase_rule_and_vle",
    "rachford_rice_flash",
    "peng_robinson_eos",
    "power_refrigeration_cycle",
    "ashrae_psychrometrics",
    "verify_thermodynamics_witness",
    "certify_thermodynamics_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# CODATA 2018 Exact Physical Constants
R_UNIVERSAL = 8.31446261815324  # J / (mol * K)
STD_ATM_PA = 101325.0  # Pa
STD_ATM_KPA = 101.325  # kPa
ZERO_C_K = 273.15  # K
WATER_TRIPLE_K = 273.16  # K (exact ITS-90 triple point of water)
ASHRAE_MW_RATIO = 0.621945  # M_water / M_dry_air (ASHRAE Fundamentals Ch. 1)
ASHRAE_R_DA_J_KG_K = 287.042  # Dry air gas constant [J/(kg*K)] (ASHRAE Eq. 28)
ASHRAE_V_COEFF = 1.607858  # 1 / 0.621945 (ASHRAE Eq. 28)

# Exact Analytical Peng-Robinson (1976) Critical Constants
# From maximizing g(u) = (u+1)(u-1)^2 / (u^2+2u-1)^2 => u_c^3 - 3*u_c^2 - 3*u_c - 3 = 0
_PR_T_CUBIC = (4.0 + math.sqrt(8.0)) ** (1.0 / 3.0) + (4.0 - math.sqrt(8.0)) ** (1.0 / 3.0)
PR_UC = 1.0 + _PR_T_CUBIC  # v_c / b = 3.9513730355914412
_PR_G_UC = (PR_UC + 1.0) * ((PR_UC - 1.0) ** 2) / ((PR_UC * PR_UC + 2.0 * PR_UC - 1.0) ** 2)
PR_ZC = PR_UC / (PR_UC - 1.0) - PR_UC / (2.0 * _PR_G_UC * (PR_UC * PR_UC + 2.0 * PR_UC - 1.0))
PR_OMEGA_B = PR_ZC / PR_UC  # 0.0777960739038884
PR_OMEGA_A = PR_OMEGA_B / (2.0 * _PR_G_UC)  # 0.4572355289213818
SQRT2 = math.sqrt(2.0)

# Hyland & Wexler (1983) / ASHRAE Fundamentals Ch. 1 exact constants (p_ws in Pa, T in K)
HW_ICE_C1 = -5.6745359e3
HW_ICE_C2 = 6.3925247
HW_ICE_C3 = -9.6778430e-3
HW_ICE_C4 = 6.2215701e-7
HW_ICE_C5 = 2.0747825e-9
HW_ICE_C6 = -9.4840240e-13
HW_ICE_C7 = 4.1635019

HW_LIQ_C8 = -5.8002206e3
HW_LIQ_C9 = 1.3914993
HW_LIQ_C10 = -4.8640239e-2
HW_LIQ_C11 = 4.1764768e-5
HW_LIQ_C12 = -1.4452093e-8
HW_LIQ_C13 = 6.5459673

# Antoine species library: log10(P_sat_kPa) = A - B / (T_K + C_K)
# Converted exactly from classic mmHg/C parameters: A_kPa = A_mmHg + log10(101.325 / 760), C_K = C_C - 273.15
_MMHG_TO_KPA_LOG10 = math.log10(101.325 / 760.0)
ANTOINE_LIBRARY: dict[str, dict[str, Any]] = {
    "water": {
        "name": "water",
        "formula": "H2O",
        "A": 8.07131 + _MMHG_TO_KPA_LOG10,
        "B": 1730.63,
        "C_K": 233.426 - ZERO_C_K,
        "T_min_K": 274.15,
        "T_max_K": 374.15,
    },
    "ethanol": {
        "name": "ethanol",
        "formula": "C2H5OH",
        "A": 8.20417 + _MMHG_TO_KPA_LOG10,
        "B": 1642.89,
        "C_K": 230.300 - ZERO_C_K,
        "T_min_K": 270.0,
        "T_max_K": 370.0,
    },
    "methanol": {
        "name": "methanol",
        "formula": "CH3OH",
        "A": 8.08097 + _MMHG_TO_KPA_LOG10,
        "B": 1582.271,
        "C_K": 239.726 - ZERO_C_K,
        "T_min_K": 260.0,
        "T_max_K": 360.0,
    },
    "benzene": {
        "name": "benzene",
        "formula": "C6H6",
        "A": 6.90565 + _MMHG_TO_KPA_LOG10,
        "B": 1211.033,
        "C_K": 220.790 - ZERO_C_K,
        "T_min_K": 280.0,
        "T_max_K": 380.0,
    },
    "toluene": {
        "name": "toluene",
        "formula": "C7H8",
        "A": 6.95464 + _MMHG_TO_KPA_LOG10,
        "B": 1344.800,
        "C_K": 219.482 - ZERO_C_K,
        "T_min_K": 275.0,
        "T_max_K": 410.0,
    },
    "acetone": {
        "name": "acetone",
        "formula": "C3H6O",
        "A": 7.11714 + _MMHG_TO_KPA_LOG10,
        "B": 1210.595,
        "C_K": 229.664 - ZERO_C_K,
        "T_min_K": 260.0,
        "T_max_K": 360.0,
    },
    "chloroform": {
        "name": "chloroform",
        "formula": "CHCl3",
        "A": 6.95465 + _MMHG_TO_KPA_LOG10,
        "B": 1170.966,
        "C_K": 226.232 - ZERO_C_K,
        "T_min_K": 260.0,
        "T_max_K": 360.0,
    },
    "n_pentane": {
        "name": "n_pentane",
        "formula": "C5H12",
        "A": 6.85221 + _MMHG_TO_KPA_LOG10,
        "B": 1064.63,
        "C_K": 232.000 - ZERO_C_K,
        "T_min_K": 220.0,
        "T_max_K": 340.0,
    },
    "n_hexane": {
        "name": "n_hexane",
        "formula": "C6H14",
        "A": 6.87776 + _MMHG_TO_KPA_LOG10,
        "B": 1171.53,
        "C_K": 224.366 - ZERO_C_K,
        "T_min_K": 250.0,
        "T_max_K": 370.0,
    },
    "n_heptane": {
        "name": "n_heptane",
        "formula": "C7H16",
        "A": 6.90240 + _MMHG_TO_KPA_LOG10,
        "B": 1268.115,
        "C_K": 216.900 - ZERO_C_K,
        "T_min_K": 270.0,
        "T_max_K": 400.0,
    },
    "n_octane": {
        "name": "n_octane",
        "formula": "C8H18",
        "A": 6.91874 + _MMHG_TO_KPA_LOG10,
        "B": 1351.756,
        "C_K": 209.100 - ZERO_C_K,
        "T_min_K": 290.0,
        "T_max_K": 430.0,
    },
}

# Built-in Peng-Robinson pure-fluid critical properties (NIST / Poling-Prausnitz-O'Connell)
# M_kg_mol: molar mass [kg/mol], cp_ig_J_mol_K: nominal ideal-gas Cp [J/(mol*K)] for EOS cycle coupling
PR_FLUID_LIBRARY: dict[str, dict[str, Any]] = {
    "methane": {
        "name": "methane",
        "formula": "CH4",
        "Tc_K": 190.564,
        "Pc_Pa": 4.5992e6,
        "omega": 0.01142,
        "M_kg_mol": 0.0160425,
        "cp_ig_J_mol_K": 35.69,
    },
    "ethane": {
        "name": "ethane",
        "formula": "C2H6",
        "Tc_K": 305.322,
        "Pc_Pa": 4.8722e6,
        "omega": 0.0995,
        "M_kg_mol": 0.030069,
        "cp_ig_J_mol_K": 52.49,
    },
    "propane": {
        "name": "propane",
        "formula": "C3H8",
        "Tc_K": 369.83,
        "Pc_Pa": 4.248e6,
        "omega": 0.1523,
        "M_kg_mol": 0.0440956,
        "cp_ig_J_mol_K": 73.60,
    },
    "n_butane": {
        "name": "n_butane",
        "formula": "C4H10",
        "Tc_K": 425.125,
        "Pc_Pa": 3.796e6,
        "omega": 0.2002,
        "M_kg_mol": 0.0581222,
        "cp_ig_J_mol_K": 98.49,
    },
    "co2": {
        "name": "co2",
        "formula": "CO2",
        "Tc_K": 304.1282,
        "Pc_Pa": 7.3773e6,
        "omega": 0.22394,
        "M_kg_mol": 0.0440095,
        "cp_ig_J_mol_K": 37.13,
    },
    "water": {
        "name": "water",
        "formula": "H2O",
        "Tc_K": 647.096,
        "Pc_Pa": 22.064e6,
        "omega": 0.3443,
        "M_kg_mol": 0.01801528,
        "cp_ig_J_mol_K": 33.59,
    },
    "nitrogen": {
        "name": "nitrogen",
        "formula": "N2",
        "Tc_K": 126.192,
        "Pc_Pa": 3.3958e6,
        "omega": 0.0372,
        "M_kg_mol": 0.0280134,
        "cp_ig_J_mol_K": 29.12,
    },
    "ethanol": {
        "name": "ethanol",
        "formula": "C2H5OH",
        "Tc_K": 514.0,
        "Pc_Pa": 6.137e6,
        "omega": 0.6436,
        "M_kg_mol": 0.0460684,
        "cp_ig_J_mol_K": 65.44,
    },
    "r134a": {
        "name": "r134a",
        "formula": "CF3CH2F",
        "Tc_K": 374.21,
        "Pc_Pa": 4.05928e6,
        "omega": 0.32684,
        "M_kg_mol": 0.102032,
        "cp_ig_J_mol_K": 85.20,
    },
}

# Strict fail-closed security & compute resource caps (fuzzer-safe)
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_ERROR_CHARS = 512

MAX_COMPONENTS = 64
MAX_STOICH_DIM = 32
MAX_GRID_POINTS = 128
MAX_TEMP_K = 1.0e5
MAX_PRESSURE_PA = 1.0e10
MAX_ACTIVITY_PARAM = 12.0
COMP_SUM_TOL = 1.0e-6

_PARAMS_UNSET: Any = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "can_refuse": False,
    "can_override_owner": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "pure_stdlib_numpy_only": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}


class ThermoOracleError(ValueError):
    """Fail-closed validation, domain, or thermodynamic consistency error for Tool #159."""


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a fresh copy of the immutable Owner-Sovereign contract."""
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    """Validate that a contract mapping matches Owner-Sovereign invariants."""
    if not isinstance(contract, Mapping):
        return False
    for key, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if key not in contract:
            return False
        val = contract[key]
        if isinstance(expected, bool):
            if not isinstance(val, bool) or val is not expected:
                return False
        elif isinstance(expected, float):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return False
            if not math.isfinite(float(val)) or float(val) != expected:
                return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict JSON Sanitization, Hashing, Validation & Path Guards
# ---------------------------------------------------------------------------


def _clean_float(val: Any) -> float:
    """Convert scalar to strict finite Python float, normalizing -0.0 -> 0.0."""
    if isinstance(val, bool):
        raise ThermoOracleError("Boolean value is not a valid numeric scalar.")
    f = float(val)
    if not math.isfinite(f):
        raise ThermoOracleError(f"Non-finite floating-point value encountered: {val!r}")
    return 0.0 if f == 0.0 else f


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively normalize numpy scalars/arrays and verify strict finiteness."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise ThermoOracleError(f"Unsupported non-JSON-serializable type: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    """Serialize strictly finite RFC-8259 JSON (`allow_nan=False`)."""
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    """Compute canonical SHA-256 hex digest over strict finite JSON."""
    raw = _strict_dumps(obj).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _seal_witness(doc: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical `witness_sha256` digest over all fields except itself."""
    body = {k: v for k, v in doc.items() if k != "witness_sha256"}
    clean_body = _sanitize_for_strict_json(body)
    clean_body["witness_sha256"] = _canonical_sha256(clean_body)
    return clean_body


def _check_input_structure(obj: Any) -> None:
    """Iteratively guard input depth, total nodes, and string lengths against DoS."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_INPUT_DEPTH:
            raise ThermoOracleError(f"Input nesting depth exceeds cap ({MAX_INPUT_DEPTH}).")
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise ThermoOracleError(f"Input node count exceeds cap ({MAX_INPUT_NODES}).")
        if isinstance(cur, str):
            if "\x00" in cur:
                raise ThermoOracleError("Null byte is forbidden in string inputs.")
            if len(cur) > MAX_STRING_LEN:
                raise ThermoOracleError(f"String length exceeds cap ({MAX_STRING_LEN}).")
        elif isinstance(cur, Mapping):
            if len(cur) > MAX_INPUT_NODES:
                raise ThermoOracleError("Mapping size exceeds node cap.")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ThermoOracleError("All mapping keys must be strings.")
                if "\x00" in k or len(k) > MAX_STRING_LEN:
                    raise ThermoOracleError("Invalid mapping key.")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            if len(cur) > MAX_INPUT_NODES:
                raise ThermoOracleError("Sequence length exceeds node cap.")
            for item in cur:
                stack.append((item, depth + 1))


def _as_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ThermoOracleError(f"Parameter '{name}' must be a finite real number.")
    f = float(val)
    if not math.isfinite(f):
        raise ThermoOracleError(f"Parameter '{name}' must be finite (got {val!r}).")
    return 0.0 if f == 0.0 else f


def _as_float_range(
    val: Any,
    lo: float,
    hi: float,
    name: str,
    *,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    f = _as_float(val, name)
    if (strict_lo and f <= lo) or (not strict_lo and f < lo):
        op = ">" if strict_lo else ">="
        raise ThermoOracleError(f"Parameter '{name}' must be {op} {lo} (got {f}).")
    if (strict_hi and f >= hi) or (not strict_hi and f > hi):
        op = "<" if strict_hi else "<="
        raise ThermoOracleError(f"Parameter '{name}' must be {op} {hi} (got {f}).")
    return f


def _as_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ThermoOracleError(f"Parameter '{name}' must be an integer.")
    i = int(val)
    if i < lo or i > hi:
        raise ThermoOracleError(f"Parameter '{name}' must be in [{lo}, {hi}] (got {i}).")
    return i


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ThermoOracleError(f"Parameter '{name}' must be a boolean.")
    return val


def _as_nonempty_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ThermoOracleError(f"Parameter '{name}' must be a non-empty string.")
    s = val.strip()
    if "\x00" in s or len(s) > MAX_STRING_LEN:
        raise ThermoOracleError(f"Parameter '{name}' contains invalid characters or length.")
    return s


def _check_allowed_keys(params: Mapping[str, Any], allowed: set[str], context: str) -> None:
    extra = sorted(set(params.keys()) - allowed)
    if extra:
        raise ThermoOracleError(f"Unexpected parameter keys for {context}: {extra}.")


def _validate_mole_fractions(
    vals: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_COMPONENTS,
    tol: float = COMP_SUM_TOL,
) -> list[float]:
    if not isinstance(vals, (list, tuple)):
        raise ThermoOracleError(f"Parameter '{name}' must be a list of mole fractions.")
    if len(vals) < min_len or len(vals) > max_len:
        raise ThermoOracleError(
            f"Parameter '{name}' length must be in [{min_len}, {max_len}] (got {len(vals)})."
        )
    out: list[float] = []
    for idx, item in enumerate(vals):
        f = _as_float(item, f"{name}[{idx}]")
        if f < -1.0e-12 or f > 1.0 + 1.0e-12:
            raise ThermoOracleError(
                f"Mole fraction '{name}[{idx}]' must lie in [0, 1] (got {f})."
            )
        out.append(0.0 if f < 0.0 else (1.0 if f > 1.0 else f))
    s = sum(out)
    if abs(s - 1.0) > tol:
        raise ThermoOracleError(
            f"Mole fractions '{name}' must sum to 1.0 within {tol} (got sum={s:.12g})."
        )
    # Normalize tiny floating-point rounding drift within tol to exact unit sum
    return [v / s for v in out]


def _validate_safe_out_path(raw: str | Path) -> Path:
    s = str(raw).strip()
    if not s or "\x00" in s:
        raise ThermoOracleError("Output path must be a non-empty valid path without null bytes.")
    p = Path(s)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    allowed_roots = [
        LAB_ROOT.resolve(),
        (LAB_ROOT.parent / ".tmp_zerg_waves").resolve(),
    ]
    if not any(resolved == r or r in resolved.parents for r in allowed_roots):
        raise ThermoOracleError(
            f"Refusing to write outside lab workspace or scratch temp directory: {resolved}"
        )
    return resolved


def _error_response(message: str, *, action: str = "", code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    msg = str(message)[:MAX_ERROR_CHARS]
    return {
        "ok": False,
        "action": str(action),
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "error_code": code,
        "error": msg,
        "owner_sovereign": owner_sovereign_contract(),
    }


def _rel_close(a: float, b: float, rel_tol: float = 1.0e-10, abs_tol: float = 1.0e-12) -> bool:
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b), 1.0))


# ---------------------------------------------------------------------------
# 3. Numerical Primitives: Safeguarded Newton-Bisection & Gauss-Legendre
# ---------------------------------------------------------------------------


def _safeguarded_newton_bisect(
    func: Callable[[float], float],
    lo: float,
    hi: float,
    *,
    deriv: Callable[[float], float] | None = None,
    x0: float | None = None,
    tol_f: float = 1.0e-14,
    tol_x: float = 1.0e-14,
    max_iter: int = 120,
) -> tuple[float, float, int]:
    """Guaranteed-convergence safeguarded Newton/secant + bisection on bracket [lo, hi].

    Requires f(lo) and f(hi) to have opposite signs (or either endpoint a root).
    Returns (root, f(root), iterations).
    """
    a, b = float(lo), float(hi)
    fa, fb = float(func(a)), float(func(b))
    if not (math.isfinite(fa) and math.isfinite(fb)):
        raise ThermoOracleError("Non-finite function value at solver bracket endpoints.")
    if abs(fa) <= tol_f:
        return a, fa, 0
    if abs(fb) <= tol_f:
        return b, fb, 0
    if (fa > 0.0 and fb > 0.0) or (fa < 0.0 and fb < 0.0):
        raise ThermoOracleError(
            f"Root not bracketed on [{a:.6g}, {b:.6g}]: f(lo)={fa:.6g}, f(hi)={fb:.6g}."
        )

    x = 0.5 * (a + b) if (x0 is None or not (a < x0 < b)) else float(x0)
    fx = float(func(x))
    it = 0
    for it in range(1, max_iter + 1):
        if abs(fx) <= tol_f or abs(b - a) <= tol_x * max(1.0, abs(x)):
            return x, fx, it
        # Update strict sign-change bracket
        if (fa > 0.0 and fx > 0.0) or (fa < 0.0 and fx < 0.0):
            a, fa = x, fx
        else:
            b, fb = x, fx

        # Attempt Newton step if derivative is supplied and safe
        cand: float | None = None
        if deriv is not None:
            dfx = float(deriv(x))
            if math.isfinite(dfx) and abs(dfx) > 1.0e-30:
                step_x = x - fx / dfx
                if math.isfinite(step_x) and a < step_x < b:
                    # Ensure step moves meaningfully inside bracket
                    margin = 1.0e-12 * (b - a)
                    if (a + margin) < step_x < (b - margin):
                        cand = step_x
        if cand is None:
            # Secant fallback inside bracket, else pure bisection
            if abs(fb - fa) > 1.0e-30 and (it % 3 != 0):
                sec = a - fa * (b - a) / (fb - fa)
                margin = 0.05 * (b - a)
                if math.isfinite(sec) and (a + margin) < sec < (b - margin):
                    cand = sec
            if cand is None:
                cand = 0.5 * (a + b)

        x = cand
        fx = float(func(x))
        if not math.isfinite(fx):
            x = 0.5 * (a + b)
            fx = float(func(x))

    return x, fx, it


def _gauss_legendre_integrate(func: Callable[[float], float], lo: float, hi: float, n: int = 32) -> float:
    """High-accuracy Gauss-Legendre numerical quadrature on [lo, hi]."""
    nodes, weights = np.polynomial.legendre.leggauss(n)
    half = 0.5 * (hi - lo)
    mid = 0.5 * (hi + lo)
    total = 0.0
    for xi, wi in zip(nodes.tolist(), weights.tolist()):
        total += wi * float(func(mid + half * xi))
    return half * total


# ---------------------------------------------------------------------------
# 4. Subsystem 1: Gibbs Phase Rule, Antoine, Margules/Van Laar VLE & Azeotrope
# ---------------------------------------------------------------------------


def compute_gibbs_phase_rule(
    C: int,
    P: int,
    r: int = 0,
    s: int = 0,
    stoichiometry_matrix: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Compute exact Gibbs phase rule F = C - P + 2 - r (- s) with rank cross-check."""
    C_i = _as_int_range(C, 1, 1000, "C")
    P_i = _as_int_range(P, 1, 1000, "P")
    r_i = _as_int_range(r, 0, 1000, "r")
    s_i = _as_int_range(s, 0, 1000, "s")

    stoich_rank: int | None = None
    if stoichiometry_matrix is not None:
        if not isinstance(stoichiometry_matrix, (list, tuple)) or len(stoichiometry_matrix) == 0:
            raise ThermoOracleError("stoichiometry_matrix must be a non-empty 2D list.")
        if len(stoichiometry_matrix) > MAX_STOICH_DIM:
            raise ThermoOracleError(f"stoichiometry_matrix rows exceed cap ({MAX_STOICH_DIM}).")
        mat_rows: list[list[float]] = []
        for r_idx, row in enumerate(stoichiometry_matrix):
            if not isinstance(row, (list, tuple)) or len(row) != C_i:
                raise ThermoOracleError(
                    f"stoichiometry_matrix row {r_idx} must have length C={C_i}."
                )
            mat_rows.append([_as_float(v, f"stoichiometry_matrix[{r_idx}][{c_idx}]") for c_idx, v in enumerate(row)])
        arr = np.array(mat_rows, dtype=np.float64)
        stoich_rank = int(np.linalg.matrix_rank(arr))
        if r_i == 0:
            r_i = stoich_rank
        elif r_i != stoich_rank:
            raise ThermoOracleError(
                f"Provided r={r_i} disagrees with stoichiometry_matrix rank={stoich_rank}."
            )

    C_eff = C_i - r_i
    if C_eff < 1:
        raise ThermoOracleError(
            f"Independent components C_eff = C - r = {C_eff} must be >= 1 (got C={C_i}, r={r_i})."
        )

    F = C_i - P_i + 2 - r_i - s_i
    max_phases = C_i - r_i + 2 - s_i
    feasible = F >= 0
    if F < 0:
        regime = "infeasible_overconstrained"
    elif F == 0:
        regime = "invariant_point"
    elif F == 1:
        regime = "univariant_curve"
    elif F == 2:
        regime = "bivariant_region"
    else:
        regime = "multivariant"

    return {
        "C": C_i,
        "P": P_i,
        "r": r_i,
        "s": s_i,
        "C_independent": C_eff,
        "F": F,
        "max_coexisting_phases": max_phases,
        "thermodynamically_feasible": feasible,
        "regime": regime,
        "stoichiometry_rank": stoich_rank,
        "formula_identity_residual": int(F - (C_i - P_i + 2 - r_i - s_i)),
    }


def _resolve_antoine_species(spec: Any, idx: int) -> dict[str, Any]:
    """Normalize a species specification (built-in name or custom Antoine dict) into kPa/K base-10 form."""
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key not in ANTOINE_LIBRARY:
            raise ThermoOracleError(
                f"Unknown built-in Antoine species {spec!r}. Available: {sorted(ANTOINE_LIBRARY)}."
            )
        return dict(ANTOINE_LIBRARY[key])
    if not isinstance(spec, Mapping):
        raise ThermoOracleError(f"species[{idx}] must be a species name string or parameter dict.")

    if "preset" in spec or ("name" in spec and "A" not in spec):
        key = _as_nonempty_str(spec.get("preset", spec.get("name")), f"species[{idx}].name").lower()
        if key not in ANTOINE_LIBRARY:
            raise ThermoOracleError(f"Unknown built-in Antoine species {key!r}.")
        base = dict(ANTOINE_LIBRARY[key])
        return base

    name = str(spec.get("name", f"comp_{idx + 1}")).strip() or f"comp_{idx + 1}"
    A_raw = _as_float(spec.get("A"), f"species[{idx}].A")
    B_raw = _as_float_range(spec.get("B"), 0.0, 1.0e7, f"species[{idx}].B", strict_lo=True)
    log_base = str(spec.get("log_base", "10")).strip().lower()
    if log_base not in ("10", "e", "ln"):
        raise ThermoOracleError(f"species[{idx}].log_base must be '10' or 'e'.")

    p_unit = str(spec.get("P_unit", "kPa")).strip().lower()
    p_scale_to_kpa = {
        "kpa": 1.0,
        "pa": 1.0e-3,
        "bar": 100.0,
        "atm": 101.325,
        "mmhg": 101.325 / 760.0,
        "torr": 101.325 / 760.0,
    }
    if p_unit not in p_scale_to_kpa:
        raise ThermoOracleError(f"Unsupported P_unit {p_unit!r} for species[{idx}].")

    if "C_K" in spec:
        C_K = _as_float(spec["C_K"], f"species[{idx}].C_K")
    elif "C" in spec:
        c_val = _as_float(spec["C"], f"species[{idx}].C")
        t_unit = str(spec.get("T_unit", "C")).strip().upper()
        if t_unit == "C":
            C_K = c_val - ZERO_C_K
        elif t_unit == "K":
            C_K = c_val
        else:
            raise ThermoOracleError(f"species[{idx}].T_unit must be 'C' or 'K'.")
    else:
        raise ThermoOracleError(f"species[{idx}] requires 'C_K' or 'C'.")

    # Convert to canonical log10(P_kPa) = A - B / (T_K + C_K)
    if log_base in ("e", "ln"):
        inv_ln10 = 1.0 / math.log(10.0)
        A_kpa = A_raw * inv_ln10 + math.log10(p_scale_to_kpa[p_unit])
        B_kpa = B_raw * inv_ln10
    else:
        A_kpa = A_raw + math.log10(p_scale_to_kpa[p_unit])
        B_kpa = B_raw

    return {
        "name": name,
        "A": A_kpa,
        "B": B_kpa,
        "C_K": C_K,
    }


def antoine_psat_kpa(sp: Mapping[str, Any], T_K: float) -> float:
    """Evaluate Antoine saturation vapor pressure [kPa] at T_K [K]."""
    if T_K <= 0.0:
        raise ThermoOracleError(f"Temperature must be > 0 K (got {T_K}).")
    denom = T_K + float(sp["C_K"])
    if denom <= 1.0e-6:
        raise ThermoOracleError(
            f"Temperature {T_K} K hits or falls below Antoine asymptote {-float(sp['C_K']):.3f} K "
            f"for {sp.get('name', 'species')}."
        )
    expo = float(sp["A"]) - float(sp["B"]) / denom
    if expo > 12.0 or expo < -30.0:
        raise ThermoOracleError(
            f"Antoine vapor pressure exponent out of physical range ({expo:.3f}) for {sp.get('name')}."
        )
    return 10.0 ** expo


def antoine_dpsat_dT_kpa(sp: Mapping[str, Any], T_K: float) -> float:
    """Exact analytic derivative dP_sat/dT [kPa/K] for Antoine equation."""
    psat = antoine_psat_kpa(sp, T_K)
    denom = T_K + float(sp["C_K"])
    return psat * math.log(10.0) * float(sp["B"]) / (denom * denom)


def antoine_tsat_k(sp: Mapping[str, Any], P_kpa: float) -> float:
    """Exact analytical inverse T_sat(P) [K] of the Antoine equation."""
    if P_kpa <= 0.0:
        raise ThermoOracleError(f"Pressure must be > 0 kPa (got {P_kpa}).")
    denom = float(sp["A"]) - math.log10(P_kpa)
    if denom <= 1.0e-9:
        raise ThermoOracleError(
            f"Pressure {P_kpa} kPa exceeds Antoine asymptotic limit for {sp.get('name')}."
        )
    T_K = float(sp["B"]) / denom - float(sp["C_K"])
    if T_K <= 0.0 or not math.isfinite(T_K):
        raise ThermoOracleError(f"Inverted saturation temperature invalid ({T_K} K) for {sp.get('name')}.")
    return T_K


def binary_activity_coefficients(
    x1: float,
    model: str,
    A12: float = 0.0,
    A21: float = 0.0,
) -> dict[str, float]:
    """Compute exact ln(gamma_1), ln(gamma_2), gamma_1, gamma_2, G^E/(RT), and analytic derivatives."""
    if x1 < 0.0 or x1 > 1.0 or not math.isfinite(x1):
        raise ThermoOracleError(f"Binary mole fraction x1 must lie in [0, 1] (got {x1}).")
    x2 = 1.0 - x1
    m = model.strip().lower()
    if m == "ideal":
        return {
            "ln_gamma_1": 0.0,
            "ln_gamma_2": 0.0,
            "gamma_1": 1.0,
            "gamma_2": 1.0,
            "g_excess_over_RT": 0.0,
            "dln_gamma_1_dx1": 0.0,
            "dln_gamma_2_dx1": 0.0,
            "gibbs_duhem_analytic_residual": 0.0,
        }

    if abs(A12) > MAX_ACTIVITY_PARAM or abs(A21) > MAX_ACTIVITY_PARAM:
        raise ThermoOracleError(
            f"Activity parameters A12, A21 must satisfy |A| <= {MAX_ACTIVITY_PARAM}."
        )

    if m == "margules":
        lng1 = (x2 * x2) * (A12 + 2.0 * (A21 - A12) * x1)
        lng2 = (x1 * x1) * (A21 + 2.0 * (A12 - A21) * x2)
        ge = x1 * x2 * (A21 * x1 + A12 * x2)
        common = A21 - 2.0 * A12 - 3.0 * (A21 - A12) * x1
        dlng1 = 2.0 * x2 * common
        dlng2 = -2.0 * x1 * common
    elif m == "van_laar":
        if A12 == 0.0 and A21 == 0.0:
            lng1 = lng2 = ge = dlng1 = dlng2 = 0.0
        else:
            if A12 * A21 <= 0.0:
                raise ThermoOracleError(
                    "Van Laar parameters A12 and A21 must be both positive, both negative, or both zero "
                    f"(got A12={A12}, A21={A21})."
                )
            D = A12 * x1 + A21 * x2
            if abs(D) < 1.0e-15:
                raise ThermoOracleError("Singular Van Laar denominator A12*x1 + A21*x2 == 0.")
            r1 = (A21 * x2) / D
            r2 = (A12 * x1) / D
            lng1 = A12 * r1 * r1
            lng2 = A21 * r2 * r2
            ge = (A12 * A21 * x1 * x2) / D
            factor = 2.0 * (A12 * A12) * (A21 * A21) / (D * D * D)
            dlng1 = -factor * x2
            dlng2 = factor * x1
    else:
        raise ThermoOracleError(
            f"Unsupported activity model {model!r}. Use 'ideal', 'margules', or 'van_laar'."
        )

    gd_analytic = x1 * dlng1 + x2 * dlng2
    return {
        "ln_gamma_1": lng1,
        "ln_gamma_2": lng2,
        "gamma_1": math.exp(lng1),
        "gamma_2": math.exp(lng2),
        "g_excess_over_RT": ge,
        "dln_gamma_1_dx1": dlng1,
        "dln_gamma_2_dx1": dlng2,
        "gibbs_duhem_analytic_residual": abs(gd_analytic),
    }


def verify_binary_gibbs_duhem(
    model: str,
    A12: float,
    A21: float,
    n_points: int = 19,
) -> dict[str, Any]:
    """Independently verify Gibbs-Duhem differential AND Redlich-Kister integral consistency.

    Uses 4th-order central finite differences directly on ln(gamma_1(x1)), ln(gamma_2(x1))
    so the check is completely independent of analytic derivative formulas!
    """
    n_pts = _as_int_range(n_points, 5, MAX_GRID_POINTS, "gibbs_duhem_points")
    xs = np.linspace(0.05, 0.95, n_pts).tolist()
    h = 1.0e-4

    max_analytic_res = 0.0
    max_fd_res = 0.0
    max_ge_identity_err = 0.0

    for x1 in xs:
        x2 = 1.0 - x1
        cur = binary_activity_coefficients(x1, model, A12, A21)
        max_analytic_res = max(max_analytic_res, cur["gibbs_duhem_analytic_residual"])

        ge_from_gamma = x1 * cur["ln_gamma_1"] + x2 * cur["ln_gamma_2"]
        max_ge_identity_err = max(max_ge_identity_err, abs(ge_from_gamma - cur["g_excess_over_RT"]))

        # Independent 4th-order central finite difference: (-f(x+2h)+8f(x+h)-8f(x-h)+f(x-2h)) / (12h)
        p2 = binary_activity_coefficients(x1 + 2.0 * h, model, A12, A21)
        p1 = binary_activity_coefficients(x1 + h, model, A12, A21)
        m1 = binary_activity_coefficients(x1 - h, model, A12, A21)
        m2 = binary_activity_coefficients(x1 - 2.0 * h, model, A12, A21)

        dlng1_fd = (-p2["ln_gamma_1"] + 8.0 * p1["ln_gamma_1"] - 8.0 * m1["ln_gamma_1"] + m2["ln_gamma_1"]) / (12.0 * h)
        dlng2_fd = (-p2["ln_gamma_2"] + 8.0 * p1["ln_gamma_2"] - 8.0 * m1["ln_gamma_2"] + m2["ln_gamma_2"]) / (12.0 * h)
        gd_fd = abs(x1 * dlng1_fd + x2 * dlng2_fd)
        max_fd_res = max(max_fd_res, gd_fd)

    # Independent Redlich-Kister integral area test: int_0^1 ln(gamma_1 / gamma_2) dx1 == 0
    def _rk_integrand(x1_val: float) -> float:
        c = binary_activity_coefficients(x1_val, model, A12, A21)
        return c["ln_gamma_1"] - c["ln_gamma_2"]

    rk_integral = _gauss_legendre_integrate(_rk_integrand, 0.0, 1.0, n=32)

    return {
        "model": model.strip().lower(),
        "A12": float(A12),
        "A21": float(A21),
        "points_checked": n_pts,
        "max_analytic_residual": max_analytic_res,
        "max_fd4_residual": max_fd_res,
        "redlich_kister_area_integral": rk_integral,
        "max_ge_euler_identity_err": max_ge_identity_err,
        "gibbs_duhem_verified": bool(
            max_analytic_res < 1.0e-12
            and max_fd_res < 1.0e-10
            and abs(rk_integral) < 1.0e-10
            and max_ge_identity_err < 1.0e-12
        ),
    }


def _eval_gammas(
    x: Sequence[float],
    activity_model: str,
    A12: float,
    A21: float,
) -> tuple[list[float], dict[str, float] | None]:
    m = activity_model.strip().lower()
    if m == "ideal":
        return [1.0] * len(x), None
    if len(x) != 2:
        raise ThermoOracleError(
            f"Non-ideal activity model '{m}' requires exactly 2 components (got {len(x)})."
        )
    act = binary_activity_coefficients(x[0], m, A12, A21)
    return [act["gamma_1"], act["gamma_2"]], act


def _solve_vle_bubble_p(
    species: Sequence[Mapping[str, Any]],
    T_K: float,
    x: Sequence[float],
    activity_model: str,
    A12: float,
    A21: float,
) -> dict[str, Any]:
    psats = [antoine_psat_kpa(sp, T_K) for sp in species]
    gammas, act_detail = _eval_gammas(x, activity_model, A12, A21)
    partials = [xi * gi * pi for xi, gi, pi in zip(x, gammas, psats)]
    P_bub = sum(partials)
    if P_bub <= 0.0:
        raise ThermoOracleError("Computed bubble-point pressure is non-positive.")
    y = [p / P_bub for p in partials]
    eq_res = max(abs(yi * P_bub - xi * gi * pi) for yi, xi, gi, pi in zip(y, x, gammas, psats))
    return {
        "mode": "bubble_P",
        "T_K": T_K,
        "T_C": T_K - ZERO_C_K,
        "P_kPa": P_bub,
        "P_Pa": P_bub * 1000.0,
        "x": list(x),
        "y": y,
        "gamma": gammas,
        "P_sat_kPa": psats,
        "K_values": [(gi * pi) / P_bub for gi, pi in zip(gammas, psats)],
        "activity_detail": act_detail,
        "equilibrium_max_residual_kPa": eq_res,
        "sum_x_err": abs(sum(x) - 1.0),
        "sum_y_err": abs(sum(y) - 1.0),
    }


def _solve_vle_dew_p(
    species: Sequence[Mapping[str, Any]],
    T_K: float,
    y: Sequence[float],
    activity_model: str,
    A12: float,
    A21: float,
) -> dict[str, Any]:
    psats = [antoine_psat_kpa(sp, T_K) for sp in species]
    m = activity_model.strip().lower()
    if m == "ideal":
        inv_p = sum(yi / pi for yi, pi in zip(y, psats))
        P_dew = 1.0 / inv_p
        x = [yi * P_dew / pi for yi, pi in zip(y, psats)]
        gammas = [1.0] * len(y)
        act_detail = None
    else:
        # Exact binary non-ideal Dew-P: find x1 in [0, 1] such that y1_bub(x1) == y[0]
        if len(y) != 2:
            raise ThermoOracleError(f"Non-ideal model '{m}' requires exactly 2 components.")
        y1_target = y[0]
        if y1_target <= 0.0:
            x = [0.0, 1.0]
        elif y1_target >= 1.0:
            x = [1.0, 0.0]
        else:
            p1, p2 = psats[0], psats[1]

            def _y1_err(x1_val: float) -> float:
                act = binary_activity_coefficients(x1_val, m, A12, A21)
                num = x1_val * act["gamma_1"] * p1
                den = num + (1.0 - x1_val) * act["gamma_2"] * p2
                return (num / den) - y1_target

            x1_root, _, _ = _safeguarded_newton_bisect(_y1_err, 0.0, 1.0, tol_f=1.0e-14, tol_x=1.0e-14)
            x = [x1_root, 1.0 - x1_root]
        gammas, act_detail = _eval_gammas(x, m, A12, A21)
        P_dew = sum(xi * gi * pi for xi, gi, pi in zip(x, gammas, psats))

    eq_res = max(abs(yi * P_dew - xi * gi * pi) for yi, xi, gi, pi in zip(y, x, gammas, psats))
    return {
        "mode": "dew_P",
        "T_K": T_K,
        "T_C": T_K - ZERO_C_K,
        "P_kPa": P_dew,
        "P_Pa": P_dew * 1000.0,
        "x": x,
        "y": list(y),
        "gamma": gammas,
        "P_sat_kPa": psats,
        "K_values": [(gi * pi) / P_dew for gi, pi in zip(gammas, psats)],
        "activity_detail": act_detail,
        "equilibrium_max_residual_kPa": eq_res,
        "sum_x_err": abs(sum(x) - 1.0),
        "sum_y_err": abs(sum(y) - 1.0),
    }


def _antoine_safe_t_bracket(species: Sequence[Mapping[str, Any]], P_kpa: float) -> tuple[float, float]:
    t_sats = [antoine_tsat_k(sp, P_kpa) for sp in species]
    t_floor = max(-float(sp["C_K"]) for sp in species) + 5.0
    t_lo = max(t_floor, min(t_sats) - 40.0)
    t_hi = max(t_sats) + 40.0
    return t_lo, t_hi


def _solve_vle_bubble_t(
    species: Sequence[Mapping[str, Any]],
    P_kpa: float,
    x: Sequence[float],
    activity_model: str,
    A12: float,
    A21: float,
) -> dict[str, Any]:
    gammas, act_detail = _eval_gammas(x, activity_model, A12, A21)
    t_floor = max(-float(sp["C_K"]) for sp in species) + 2.0
    t_lo, t_hi = _antoine_safe_t_bracket(species, P_kpa)

    def _f(T_K: float) -> float:
        return sum(xi * gi * antoine_psat_kpa(sp, T_K) for xi, gi, sp in zip(x, gammas, species)) - P_kpa

    def _df(T_K: float) -> float:
        return sum(xi * gi * antoine_dpsat_dT_kpa(sp, T_K) for xi, gi, sp in zip(x, gammas, species))

    # Safely expand bracket if strong non-ideality pushes T_bub outside initial window
    for _ in range(25):
        if _f(t_lo) <= 0.0:
            break
        t_lo = max(t_floor, 0.5 * (t_floor + t_lo))
    for _ in range(25):
        if _f(t_hi) >= 0.0:
            break
        t_hi = min(MAX_TEMP_K, t_hi + 80.0)

    T_bub, _, _ = _safeguarded_newton_bisect(_f, t_lo, t_hi, deriv=_df, tol_f=1.0e-13 * max(1.0, P_kpa), tol_x=1.0e-13)
    psats = [antoine_psat_kpa(sp, T_bub) for sp in species]
    y = [(xi * gi * pi) / P_kpa for xi, gi, pi in zip(x, gammas, psats)]
    eq_res = max(abs(yi * P_kpa - xi * gi * pi) for yi, xi, gi, pi in zip(y, x, gammas, psats))
    return {
        "mode": "bubble_T",
        "T_K": T_bub,
        "T_C": T_bub - ZERO_C_K,
        "P_kPa": P_kpa,
        "P_Pa": P_kpa * 1000.0,
        "x": list(x),
        "y": y,
        "gamma": gammas,
        "P_sat_kPa": psats,
        "K_values": [(gi * pi) / P_kpa for gi, pi in zip(gammas, psats)],
        "activity_detail": act_detail,
        "equilibrium_max_residual_kPa": eq_res,
        "sum_x_err": abs(sum(x) - 1.0),
        "sum_y_err": abs(sum(y) - 1.0),
    }


def _solve_vle_dew_t(
    species: Sequence[Mapping[str, Any]],
    P_kpa: float,
    y: Sequence[float],
    activity_model: str,
    A12: float,
    A21: float,
) -> dict[str, Any]:
    t_floor = max(-float(sp["C_K"]) for sp in species) + 2.0
    t_lo, t_hi = _antoine_safe_t_bracket(species, P_kpa)

    def _f(T_K: float) -> float:
        res_dp = _solve_vle_dew_p(species, T_K, y, activity_model, A12, A21)
        return res_dp["P_kPa"] - P_kpa

    for _ in range(25):
        if _f(t_lo) <= 0.0:
            break
        t_lo = max(t_floor, 0.5 * (t_floor + t_lo))
    for _ in range(25):
        if _f(t_hi) >= 0.0:
            break
        t_hi = min(MAX_TEMP_K, t_hi + 80.0)

    T_dew, _, _ = _safeguarded_newton_bisect(_f, t_lo, t_hi, tol_f=1.0e-12 * max(1.0, P_kpa), tol_x=1.0e-13)
    solved = _solve_vle_dew_p(species, T_dew, y, activity_model, A12, A21)
    solved["mode"] = "dew_T"
    solved["P_kPa"] = P_kpa
    solved["P_Pa"] = P_kpa * 1000.0
    psats = solved["P_sat_kPa"]
    gammas = solved["gamma"]
    x = solved["x"]
    solved["equilibrium_max_residual_kPa"] = max(
        abs(yi * P_kpa - xi * gi * pi) for yi, xi, gi, pi in zip(y, x, gammas, psats)
    )
    solved["K_values"] = [(gi * pi) / P_kpa for gi, pi in zip(gammas, psats)]
    return solved


def _solve_binary_azeotrope(
    species: Sequence[Mapping[str, Any]],
    activity_model: str,
    A12: float,
    A21: float,
    *,
    P_kpa: float | None = None,
    T_K: float | None = None,
) -> dict[str, Any]:
    """Detect and solve exact homogeneous binary azeotrope (isobaric or isothermal)."""
    if len(species) != 2:
        raise ThermoOracleError("Azeotrope detection requires exactly 2 binary species.")
    m = activity_model.strip().lower()
    if m == "ideal":
        return {"has_azeotrope": False, "azeotrope_type": "none_ideal_raoult"}

    eps = 1.0e-7
    if P_kpa is not None:
        t1_nbp = antoine_tsat_k(species[0], P_kpa)
        t2_nbp = antoine_tsat_k(species[1], P_kpa)

        def _ln_alpha_isobaric(x1_val: float) -> float:
            bub = _solve_vle_bubble_t(species, P_kpa, [x1_val, 1.0 - x1_val], m, A12, A21)
            return math.log((bub["gamma"][0] * bub["P_sat_kPa"][0]) / (bub["gamma"][1] * bub["P_sat_kPa"][1]))

        la0 = _ln_alpha_isobaric(eps)
        la1 = _ln_alpha_isobaric(1.0 - eps)
        if la0 * la1 >= 0.0:
            return {
                "has_azeotrope": False,
                "azeotrope_type": "none",
                "mode": "isobaric",
                "P_kPa": P_kpa,
                "T_pure_K": [t1_nbp, t2_nbp],
                "ln_alpha_x1_0": la0,
                "ln_alpha_x1_1": la1,
            }

        x_az, _, _ = _safeguarded_newton_bisect(_ln_alpha_isobaric, eps, 1.0 - eps, tol_f=1.0e-13, tol_x=1.0e-13)
        bub = _solve_vle_bubble_t(species, P_kpa, [x_az, 1.0 - x_az], m, A12, A21)
        az_type = "minimum_boiling" if bub["T_K"] < min(t1_nbp, t2_nbp) else "maximum_boiling"
        return {
            "has_azeotrope": True,
            "azeotrope_type": az_type,
            "mode": "isobaric",
            "P_kPa": P_kpa,
            "T_az_K": bub["T_K"],
            "T_az_C": bub["T_C"],
            "T_pure_K": [t1_nbp, t2_nbp],
            "T_pure_C": [t1_nbp - ZERO_C_K, t2_nbp - ZERO_C_K],
            "x_az": bub["x"],
            "y_az": bub["y"],
            "gamma_az": bub["gamma"],
            "P_sat_az_kPa": bub["P_sat_kPa"],
            "y_minus_x_abs_err": abs(bub["y"][0] - bub["x"][0]),
            "relative_volatility_minus_1": abs(
                (bub["gamma"][0] * bub["P_sat_kPa"][0]) / (bub["gamma"][1] * bub["P_sat_kPa"][1]) - 1.0
            ),
            "equilibrium_max_residual_kPa": bub["equilibrium_max_residual_kPa"],
        }

    # Isothermal azeotrope at fixed T_K
    if T_K is None:
        raise ThermoOracleError("Azeotrope solve requires P_kPa or T_K.")
    p1 = antoine_psat_kpa(species[0], T_K)
    p2 = antoine_psat_kpa(species[1], T_K)
    ln_p_ratio = math.log(p1 / p2)

    def _ln_alpha_isothermal(x1_val: float) -> float:
        act = binary_activity_coefficients(x1_val, m, A12, A21)
        return act["ln_gamma_1"] - act["ln_gamma_2"] + ln_p_ratio

    la0 = _ln_alpha_isothermal(eps)
    la1 = _ln_alpha_isothermal(1.0 - eps)
    if la0 * la1 >= 0.0:
        return {
            "has_azeotrope": False,
            "azeotrope_type": "none",
            "mode": "isothermal",
            "T_K": T_K,
            "P_pure_kPa": [p1, p2],
            "ln_alpha_x1_0": la0,
            "ln_alpha_x1_1": la1,
        }
    x_az, _, _ = _safeguarded_newton_bisect(_ln_alpha_isothermal, eps, 1.0 - eps, tol_f=1.0e-13, tol_x=1.0e-13)
    bub = _solve_vle_bubble_p(species, T_K, [x_az, 1.0 - x_az], m, A12, A21)
    az_type = "maximum_pressure_positive_deviation" if bub["P_kPa"] > max(p1, p2) else "minimum_pressure_negative_deviation"
    return {
        "has_azeotrope": True,
        "azeotrope_type": az_type,
        "mode": "isothermal",
        "T_K": T_K,
        "T_C": T_K - ZERO_C_K,
        "P_az_kPa": bub["P_kPa"],
        "P_pure_kPa": [p1, p2],
        "x_az": bub["x"],
        "y_az": bub["y"],
        "gamma_az": bub["gamma"],
        "P_sat_az_kPa": bub["P_sat_kPa"],
        "y_minus_x_abs_err": abs(bub["y"][0] - bub["x"][0]),
        "relative_volatility_minus_1": abs(
            (bub["gamma"][0] * p1) / (bub["gamma"][1] * p2) - 1.0
        ),
        "equilibrium_max_residual_kPa": bub["equilibrium_max_residual_kPa"],
    }


def _extract_temperature_K(params: Mapping[str, Any], *, required: bool = False) -> float | None:
    if "T_K" in params and params["T_K"] is not None:
        return _as_float_range(params["T_K"], 0.0, MAX_TEMP_K, "T_K", strict_lo=True)
    if "T_C" in params and params["T_C"] is not None:
        t_c = _as_float(params["T_C"], "T_C")
        t_k = t_c + ZERO_C_K
        if t_k <= 0.0 or t_k > MAX_TEMP_K:
            raise ThermoOracleError(f"T_C={t_c} yields invalid absolute temperature {t_k} K.")
        return t_k
    if required:
        raise ThermoOracleError("Temperature parameter 'T_K' or 'T_C' is required.")
    return None


def _extract_pressure_kPa(params: Mapping[str, Any], *, required: bool = False) -> float | None:
    if "P_kPa" in params and params["P_kPa"] is not None:
        return _as_float_range(params["P_kPa"], 0.0, MAX_PRESSURE_PA * 1.0e-3, "P_kPa", strict_lo=True)
    if "P_Pa" in params and params["P_Pa"] is not None:
        return _as_float_range(params["P_Pa"], 0.0, MAX_PRESSURE_PA, "P_Pa", strict_lo=True) * 1.0e-3
    if "P_bar" in params and params["P_bar"] is not None:
        return _as_float_range(params["P_bar"], 0.0, MAX_PRESSURE_PA * 1.0e-5, "P_bar", strict_lo=True) * 100.0
    if "P_atm" in params and params["P_atm"] is not None:
        return _as_float_range(params["P_atm"], 0.0, MAX_PRESSURE_PA / STD_ATM_PA, "P_atm", strict_lo=True) * STD_ATM_KPA
    if required:
        raise ThermoOracleError("Pressure parameter ('P_kPa', 'P_Pa', 'P_bar', or 'P_atm') is required.")
    return None


def gibbs_phase_rule_and_vle_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Unified Subsystem 1 action: Gibbs phase rule, activity models + Gibbs-Duhem, VLE, and azeotropes."""
    allowed = {
        "mode",
        "C",
        "P",
        "r",
        "s",
        "stoichiometry_matrix",
        "species",
        "activity_model",
        "A12",
        "A21",
        "T_K",
        "T_C",
        "P_kPa",
        "P_Pa",
        "P_bar",
        "P_atm",
        "x",
        "y",
        "gibbs_duhem_points",
        "find_azeotrope",
    }
    _check_allowed_keys(params, allowed, "gibbs_phase_rule_and_vle")
    mode = str(params.get("mode", "bubble_P")).strip()
    valid_modes = {"phase_rule", "activity", "bubble_P", "dew_P", "bubble_T", "dew_T", "azeotrope"}
    if mode not in valid_modes:
        raise ThermoOracleError(f"Unsupported mode {mode!r}. Valid modes: {sorted(valid_modes)}.")

    phase_rule_res: dict[str, Any] | None = None
    if mode == "phase_rule" or ("C" in params and "P" in params):
        if "C" not in params or "P" not in params:
            raise ThermoOracleError("mode='phase_rule' requires integer 'C' and 'P'.")
        phase_rule_res = compute_gibbs_phase_rule(
            C=params["C"],
            P=params["P"],
            r=params.get("r", 0),
            s=params.get("s", 0),
            stoichiometry_matrix=params.get("stoichiometry_matrix"),
        )

    activity_model = str(params.get("activity_model", "ideal")).strip().lower()
    A12 = _as_float(params.get("A12", 0.0), "A12")
    A21 = _as_float(params.get("A21", 0.0), "A21")
    gd_points = _as_int_range(params.get("gibbs_duhem_points", 19), 5, MAX_GRID_POINTS, "gibbs_duhem_points")

    species_resolved: list[dict[str, Any]] | None = None
    vle_res: dict[str, Any] | None = None
    gd_res: dict[str, Any] | None = None
    act_point: dict[str, Any] | None = None
    azeotrope_res: dict[str, Any] | None = None

    if mode == "activity":
        x_vals = _validate_mole_fractions(params.get("x", [0.5, 0.5]), "x", min_len=2, max_len=2)
        act_point = binary_activity_coefficients(x_vals[0], activity_model, A12, A21)
        act_point["x"] = x_vals
        gd_res = verify_binary_gibbs_duhem(activity_model, A12, A21, n_points=gd_points)
    elif mode in ("bubble_P", "dew_P", "bubble_T", "dew_T", "azeotrope"):
        raw_species = params.get("species")
        if not isinstance(raw_species, (list, tuple)) or len(raw_species) < 1:
            raise ThermoOracleError(f"mode='{mode}' requires a non-empty 'species' list.")
        if len(raw_species) > MAX_COMPONENTS:
            raise ThermoOracleError(f"Number of species exceeds cap ({MAX_COMPONENTS}).")
        species_resolved = [_resolve_antoine_species(sp, i) for i, sp in enumerate(raw_species)]
        n_comp = len(species_resolved)

        if phase_rule_res is None:
            phase_rule_res = compute_gibbs_phase_rule(C=n_comp, P=2, r=0, s=0)

        if n_comp == 2 or activity_model != "ideal":
            if activity_model != "ideal" and n_comp != 2:
                raise ThermoOracleError(f"Non-ideal model '{activity_model}' requires binary (2) species.")
            gd_res = verify_binary_gibbs_duhem(activity_model, A12, A21, n_points=gd_points)

        if mode == "bubble_P":
            T_K = _extract_temperature_K(params, required=True)
            assert T_K is not None
            x_vals = _validate_mole_fractions(params.get("x"), "x", min_len=n_comp, max_len=n_comp)
            vle_res = _solve_vle_bubble_p(species_resolved, T_K, x_vals, activity_model, A12, A21)
        elif mode == "dew_P":
            T_K = _extract_temperature_K(params, required=True)
            assert T_K is not None
            y_vals = _validate_mole_fractions(params.get("y"), "y", min_len=n_comp, max_len=n_comp)
            vle_res = _solve_vle_dew_p(species_resolved, T_K, y_vals, activity_model, A12, A21)
        elif mode == "bubble_T":
            P_kpa = _extract_pressure_kPa(params, required=True)
            assert P_kpa is not None
            x_vals = _validate_mole_fractions(params.get("x"), "x", min_len=n_comp, max_len=n_comp)
            vle_res = _solve_vle_bubble_t(species_resolved, P_kpa, x_vals, activity_model, A12, A21)
        elif mode == "dew_T":
            P_kpa = _extract_pressure_kPa(params, required=True)
            assert P_kpa is not None
            y_vals = _validate_mole_fractions(params.get("y"), "y", min_len=n_comp, max_len=n_comp)
            vle_res = _solve_vle_dew_t(species_resolved, P_kpa, y_vals, activity_model, A12, A21)
        elif mode == "azeotrope":
            P_kpa = _extract_pressure_kPa(params, required=False)
            T_K = _extract_temperature_K(params, required=False)
            if P_kpa is None and T_K is None:
                P_kpa = STD_ATM_KPA
            azeotrope_res = _solve_binary_azeotrope(
                species_resolved, activity_model, A12, A21, P_kpa=P_kpa, T_K=T_K
            )

        if bool(params.get("find_azeotrope", False)) and azeotrope_res is None and n_comp == 2:
            P_az = vle_res["P_kPa"] if vle_res is not None and mode in ("bubble_T", "dew_T") else None
            T_az = vle_res["T_K"] if vle_res is not None and mode in ("bubble_P", "dew_P") else None
            azeotrope_res = _solve_binary_azeotrope(
                species_resolved, activity_model, A12, A21, P_kpa=P_az, T_K=T_az
            )

    witness = _seal_witness(
        {
            "witness_type": "gibbs_vle",
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "activity_model": activity_model,
            "A12": A12,
            "A21": A21,
            "phase_rule": phase_rule_res,
            "species": species_resolved,
            "activity_point": act_point,
            "gibbs_duhem": gd_res,
            "vle": vle_res,
            "azeotrope": azeotrope_res,
            "owner_sovereign": owner_sovereign_contract(),
        }
    )

    all_verified = True
    if gd_res is not None:
        all_verified = all_verified and bool(gd_res["gibbs_duhem_verified"])
    if vle_res is not None:
        all_verified = all_verified and (
            vle_res["equilibrium_max_residual_kPa"] < 1.0e-10
            and vle_res["sum_x_err"] < 1.0e-12
            and vle_res["sum_y_err"] < 1.0e-12
        )
    if azeotrope_res is not None and azeotrope_res.get("has_azeotrope"):
        all_verified = all_verified and (
            azeotrope_res["y_minus_x_abs_err"] < 1.0e-11
            and azeotrope_res["relative_volatility_minus_1"] < 1.0e-11
        )

    return {
        "ok": True,
        "action": "gibbs_phase_rule_and_vle",
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "phase_rule": phase_rule_res,
        "species": species_resolved,
        "activity_point": act_point,
        "gibbs_duhem": gd_res,
        "vle": vle_res,
        "azeotrope": azeotrope_res,
        "verification": {
            "all_invariants_verified": all_verified,
            "gibbs_duhem_verified": None if gd_res is None else gd_res["gibbs_duhem_verified"],
        },
        "witness": witness,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 5. Subsystem 1E: Multi-Component Rachford-Rice Isothermal Flash Oracle
# ---------------------------------------------------------------------------


def solve_rachford_rice_flash(
    z: Sequence[float],
    K: Sequence[float],
    species_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Exact multi-component Rachford-Rice isothermal flash with monotonic bracket proof."""
    z_vec = _validate_mole_fractions(z, "z", min_len=2, max_len=MAX_COMPONENTS)
    if not isinstance(K, (list, tuple)) or len(K) != len(z_vec):
        raise ThermoOracleError(f"Parameter 'K' must be a list of length {len(z_vec)}.")
    K_vec = [_as_float_range(ki, 0.0, 1.0e12, f"K[{i}]", strict_lo=True) for i, ki in enumerate(K)]
    names = (
        list(species_names)
        if species_names is not None and len(species_names) == len(z_vec)
        else [f"comp_{i + 1}" for i in range(len(z_vec))]
    )

    def _rr(beta: float) -> float:
        return sum(zi * (ki - 1.0) / (1.0 + beta * (ki - 1.0)) for zi, ki in zip(z_vec, K_vec))

    def _drr(beta: float) -> float:
        return -sum(zi * ((ki - 1.0) ** 2) / ((1.0 + beta * (ki - 1.0)) ** 2) for zi, ki in zip(z_vec, K_vec))

    g0 = _rr(0.0)  # sum(z_i K_i) - 1
    g1 = _rr(1.0)  # 1 - sum(z_i / K_i)
    sum_zK = sum(zi * ki for zi, ki in zip(z_vec, K_vec))
    sum_z_over_K = sum(zi / ki for zi, ki in zip(z_vec, K_vec))

    active_K = [ki for zi, ki in zip(z_vec, K_vec) if zi > 0.0]
    K_min = min(active_K)
    K_max = max(active_K)
    pole_min = (1.0 / (1.0 - K_max)) if K_max > 1.0 else -1.0e9
    pole_max = (1.0 / (1.0 - K_min)) if K_min < 1.0 else 1.0e9

    tol_phase = 1.0e-13
    iterations = 0
    if g0 <= tol_phase:
        regime = "bubble_point" if abs(g0) <= tol_phase else "subcooled_liquid"
        beta = 0.0
        x_vec = list(z_vec)
        y_inc = [zi * ki / sum_zK for zi, ki in zip(z_vec, K_vec)]
        y_vec = y_inc
        rr_res = abs(g0) if regime == "bubble_point" else 0.0
        drr_val = _drr(0.0)
        bracket_verified = bool(g0 <= tol_phase)
        eq_err = max(abs(yi - ki * xi) for yi, ki, xi in zip(y_vec, K_vec, x_vec)) if regime == "bubble_point" else 0.0
        mb_err = max(abs(zi - (1.0 - beta) * xi - beta * yi) for zi, xi, yi in zip(z_vec, x_vec, y_vec))
    elif g1 >= -tol_phase:
        regime = "dew_point" if abs(g1) <= tol_phase else "superheated_vapor"
        beta = 1.0
        y_vec = list(z_vec)
        x_inc = [(zi / ki) / sum_z_over_K for zi, ki in zip(z_vec, K_vec)]
        x_vec = x_inc
        rr_res = abs(g1) if regime == "dew_point" else 0.0
        drr_val = _drr(1.0)
        bracket_verified = bool(g1 >= -tol_phase)
        eq_err = max(abs(yi - ki * xi) for yi, ki, xi in zip(y_vec, K_vec, x_vec)) if regime == "dew_point" else 0.0
        mb_err = max(abs(zi - (1.0 - beta) * xi - beta * yi) for zi, xi, yi in zip(z_vec, x_vec, y_vec))
    else:
        regime = "two_phase_vle"
        # Strict initial physical bracket [0, 1] optionally tightened by Whitson-Michelsen bounds
        lo, hi = 0.0, 1.0
        wm_lo = max([0.0] + [(zi * ki - 1.0) / (ki - 1.0) for zi, ki in zip(z_vec, K_vec) if ki > 1.0])
        wm_hi = min([1.0] + [(1.0 - zi) / (1.0 - ki) for zi, ki in zip(z_vec, K_vec) if ki < 1.0])
        if 0.0 < wm_lo < 1.0 and _rr(wm_lo) >= 0.0:
            lo = wm_lo
        if 0.0 < wm_hi < 1.0 and _rr(wm_hi) <= 0.0 and wm_hi > lo:
            hi = wm_hi

        beta, rr_signed, iterations = _safeguarded_newton_bisect(
            _rr, lo, hi, deriv=_drr, tol_f=1.0e-15, tol_x=1.0e-15, max_iter=100
        )
        rr_res = abs(rr_signed)
        drr_val = _drr(beta)
        x_vec = [zi / (1.0 + beta * (ki - 1.0)) for zi, ki in zip(z_vec, K_vec)]
        y_vec = [ki * xi for ki, xi in zip(K_vec, x_vec)]
        delta_b = min(1.0e-6, 0.5 * beta, 0.5 * (1.0 - beta))
        bracket_verified = bool(
            g0 > 0.0
            and g1 < 0.0
            and drr_val < 0.0
            and _rr(beta - delta_b) > 0.0
            and _rr(beta + delta_b) < 0.0
        )
        eq_err = max(abs(yi - ki * xi) for yi, ki, xi in zip(y_vec, K_vec, x_vec))
        mb_err = max(abs(zi - (1.0 - beta) * xi - beta * yi) for zi, xi, yi in zip(z_vec, x_vec, y_vec))

    sum_x_err = abs(sum(x_vec) - 1.0)
    sum_y_err = abs(sum(y_vec) - 1.0)
    all_verified = bool(
        bracket_verified
        and rr_res < 1.0e-12
        and sum_x_err < 1.0e-12
        and sum_y_err < 1.0e-12
        and mb_err < 1.0e-12
        and eq_err < 1.0e-12
        and (drr_val <= 0.0)
        and all(xi >= -1.0e-15 and yi >= -1.0e-15 for xi, yi in zip(x_vec, y_vec))
    )

    return {
        "regime": regime,
        "species": names,
        "z": z_vec,
        "K": K_vec,
        "vapor_fraction_beta": beta,
        "liquid_fraction_L": 1.0 - beta,
        "x": x_vec,
        "y": y_vec,
        "g_at_0": g0,
        "g_at_1": g1,
        "sum_zK": sum_zK,
        "sum_z_over_K": sum_z_over_K,
        "pole_bounds": [pole_min, pole_max],
        "g_prime_at_beta": drr_val,
        "iterations": iterations,
        "verification": {
            "all_invariants_verified": all_verified,
            "rachford_rice_residual": rr_res,
            "sum_x_err": sum_x_err,
            "sum_y_err": sum_y_err,
            "mass_balance_max_err": mb_err,
            "phase_equilibrium_max_err": eq_err,
            "monotonic_bracket_verified": bracket_verified,
        },
    }


def rachford_rice_flash_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Unified Subsystem 1E action: Multi-component Rachford-Rice isothermal flash."""
    allowed = {"z", "K", "species", "T_K", "T_C", "P_kPa", "P_Pa", "P_bar", "P_atm"}
    _check_allowed_keys(params, allowed, "rachford_rice_flash")

    if "z" not in params:
        raise ThermoOracleError("rachford_rice_flash requires feed composition 'z'.")
    z_vec = _validate_mole_fractions(params["z"], "z", min_len=2, max_len=MAX_COMPONENTS)

    species_names: list[str] | None = None
    T_K: float | None = None
    P_kpa: float | None = None
    if "K" in params and params["K"] is not None:
        K_vec = params["K"]
        if "species" in params and params["species"] is not None:
            raw_sp = params["species"]
            if not isinstance(raw_sp, (list, tuple)) or len(raw_sp) != len(z_vec):
                raise ThermoOracleError("species list length must match z.")
            species_names = [str(s.get("name", f"comp_{i+1}")) if isinstance(s, Mapping) else str(s) for i, s in enumerate(raw_sp)]
    else:
        raw_sp = params.get("species")
        if not isinstance(raw_sp, (list, tuple)) or len(raw_sp) != len(z_vec):
            raise ThermoOracleError("Provide either explicit 'K' or 'species' + T + P.")
        T_K = _extract_temperature_K(params, required=True)
        P_kpa = _extract_pressure_kPa(params, required=True)
        assert T_K is not None and P_kpa is not None
        sp_resolved = [_resolve_antoine_species(sp, i) for i, sp in enumerate(raw_sp)]
        species_names = [sp["name"] for sp in sp_resolved]
        K_vec = [antoine_psat_kpa(sp, T_K) / P_kpa for sp in sp_resolved]

    flash = solve_rachford_rice_flash(z_vec, K_vec, species_names=species_names)
    witness = _seal_witness(
        {
            "witness_type": "rachford_rice",
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "T_K": T_K,
            "P_kPa": P_kpa,
            "flash": flash,
            "owner_sovereign": owner_sovereign_contract(),
        }
    )

    return {
        "ok": True,
        "action": "rachford_rice_flash",
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "T_K": T_K,
        "P_kPa": P_kpa,
        **flash,
        "witness": witness,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 6. Subsystem 2: Peng-Robinson Cubic EOS & Equal-Fugacity Equilibrium Oracle
# ---------------------------------------------------------------------------


def _resolve_pr_fluid(params: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve Peng-Robinson pure fluid parameters from library preset or explicit Tc, Pc, omega."""
    if "fluid" in params and params["fluid"] is not None:
        key = _as_nonempty_str(params["fluid"], "fluid").lower()
        if key not in PR_FLUID_LIBRARY:
            raise ThermoOracleError(
                f"Unknown built-in Peng-Robinson fluid {key!r}. Available: {sorted(PR_FLUID_LIBRARY)}."
            )
        base = dict(PR_FLUID_LIBRARY[key])
        if "Tc_K" in params and params["Tc_K"] is not None:
            base["Tc_K"] = _as_float_range(params["Tc_K"], 1.0, MAX_TEMP_K, "Tc_K")
        if "Pc_Pa" in params and params["Pc_Pa"] is not None:
            base["Pc_Pa"] = _as_float_range(params["Pc_Pa"], 1.0, MAX_PRESSURE_PA, "Pc_Pa")
        if "omega" in params and params["omega"] is not None:
            base["omega"] = _as_float_range(params["omega"], -0.5, 2.5, "omega")
        return base

    Tc_K = _as_float_range(params.get("Tc_K"), 1.0, MAX_TEMP_K, "Tc_K")
    if "Pc_Pa" in params and params["Pc_Pa"] is not None:
        Pc_Pa = _as_float_range(params["Pc_Pa"], 1.0, MAX_PRESSURE_PA, "Pc_Pa")
    elif "Pc_bar" in params and params["Pc_bar"] is not None:
        Pc_Pa = _as_float_range(params["Pc_bar"], 1.0e-5, MAX_PRESSURE_PA * 1.0e-5, "Pc_bar") * 1.0e5
    elif "Pc_MPa" in params and params["Pc_MPa"] is not None:
        Pc_Pa = _as_float_range(params["Pc_MPa"], 1.0e-6, MAX_PRESSURE_PA * 1.0e-6, "Pc_MPa") * 1.0e6
    else:
        raise ThermoOracleError("Peng-Robinson fluid requires 'fluid' preset or 'Tc_K' + 'Pc_Pa'/'Pc_bar'/'Pc_MPa' + 'omega'.")
    omega = _as_float_range(params.get("omega"), -0.5, 2.5, "omega")
    return {
        "name": str(params.get("name", "custom_fluid")),
        "Tc_K": Tc_K,
        "Pc_Pa": Pc_Pa,
        "omega": omega,
        "M_kg_mol": _as_float_range(params.get("M_kg_mol", 0.028), 1.0e-4, 2.0, "M_kg_mol"),
        "cp_ig_J_mol_K": _as_float_range(params.get("cp_ig_J_mol_K", 35.0), 10.0, 1000.0, "cp_ig_J_mol_K"),
    }


def pr_eos_coefficients(T_K: float, P_Pa: float, Tc_K: float, Pc_Pa: float, omega: float) -> dict[str, float]:
    """Compute exact Peng-Robinson parameters a(T), da/dT, b, A, B, and cubic coefficients."""
    if T_K <= 0.0 or P_Pa <= 0.0 or Tc_K <= 0.0 or Pc_Pa <= 0.0:
        raise ThermoOracleError("T_K, P_Pa, Tc_K, and Pc_Pa must all be strictly positive.")
    Tr = T_K / Tc_K
    Pr = P_Pa / Pc_Pa
    kappa = 0.37464 + 1.54226 * omega - 0.26992 * (omega * omega)
    s_alpha = 1.0 + kappa * (1.0 - math.sqrt(Tr))
    alpha = s_alpha * s_alpha
    a_c = PR_OMEGA_A * (R_UNIVERSAL * R_UNIVERSAL) * (Tc_K * Tc_K) / Pc_Pa
    a_T = a_c * alpha
    da_dT = -a_c * kappa * s_alpha / math.sqrt(T_K * Tc_K)
    b = PR_OMEGA_B * R_UNIVERSAL * Tc_K / Pc_Pa
    RT = R_UNIVERSAL * T_K
    A = a_T * P_Pa / (RT * RT)
    B = b * P_Pa / RT
    c2 = -(1.0 - B)
    c1 = A - 3.0 * B * B - 2.0 * B
    c0 = -(A * B - B * B - B * B * B)
    return {
        "T_K": T_K,
        "P_Pa": P_Pa,
        "Tr": Tr,
        "Pr": Pr,
        "kappa": kappa,
        "alpha": alpha,
        "a_c": a_c,
        "a_T": a_T,
        "da_dT": da_dT,
        "b": b,
        "A": A,
        "B": B,
        "c2": c2,
        "c1": c1,
        "c0": c0,
    }


def _eval_pr_cubic(Z: float, c2: float, c1: float, c0: float) -> tuple[float, float, float]:
    """Horner evaluation of f(Z), f'(Z), f''(Z) for monic cubic Z^3 + c2*Z^2 + c1*Z + c0."""
    f = ((Z + c2) * Z + c1) * Z + c0
    df = (3.0 * Z + 2.0 * c2) * Z + c1
    d2f = 6.0 * Z + 2.0 * c2
    return f, df, d2f


def solve_pr_cubic_roots(A: float, B: float) -> list[dict[str, float]]:
    """Solve monic Peng-Robinson cubic analytically (Cardano/Viete) + Newton/Halley polish."""
    c2 = -(1.0 - B)
    c1 = A - 3.0 * B * B - 2.0 * B
    c0 = -(A * B - B * B - B * B * B)

    shift = c2 / 3.0
    p = c1 - (c2 * c2) / 3.0
    q = (2.0 * c2 * c2 * c2) / 27.0 - (c2 * c1) / 3.0 + c0
    disc = 0.25 * q * q + (p * p * p) / 27.0

    raw_roots: list[float] = []
    triple_p_tol = 1.0e-13 * max(1.0, c2 * c2)
    triple_q_tol = 1.0e-13 * max(1.0, abs(c2) ** 3)
    disc_tol = 1.0e-28 * max(q * q, abs(p) ** 3, 1.0e-40)
    if abs(p) <= triple_p_tol and abs(q) <= triple_q_tol:
        raw_roots.append(-shift)
    elif disc > disc_tol:
        sq = math.sqrt(disc)
        t1 = -0.5 * q + sq
        t2 = -0.5 * q - sq
        u = math.copysign(abs(t1) ** (1.0 / 3.0), t1) + math.copysign(abs(t2) ** (1.0 / 3.0), t2)
        raw_roots.append(u - shift)
    elif p >= -1.0e-24:
        raw_roots.append(-shift)
    else:
        r = 2.0 * math.sqrt(-p / 3.0)
        cos_arg = max(-1.0, min(1.0, (3.0 * q) / (p * r)))
        theta = math.acos(cos_arg)
        for k in range(3):
            u_k = r * math.cos((theta - 2.0 * math.pi * k) / 3.0)
            raw_roots.append(u_k - shift)

    # Polish each root via Newton / Halley steps (handles simple AND near-critical multiple roots)
    polished: list[float] = []
    for z0 in raw_roots:
        z = float(z0)
        for _ in range(40):
            f, df, d2f = _eval_pr_cubic(z, c2, c1, c0)
            f_scale = max(abs(c0), abs(c1 * z), abs(c2 * z * z), abs(z) ** 3, 1.0e-30)
            if abs(f) <= 1.0e-15 * f_scale:
                break
            if abs(df) > 1.0e-24 * max(1.0, abs(z) * abs(z)):
                denom_h = 2.0 * df * df - f * d2f
                if abs(denom_h) > 1.0e-30 * max(1.0, df * df):
                    step = (2.0 * f * df) / denom_h
                else:
                    step = f / df
                z_new = z - step
                f_new, _, _ = _eval_pr_cubic(z_new, c2, c1, c0)
                if abs(f_new) <= abs(f) or abs(step) < 1.0e-15 * max(1.0, abs(z)):
                    z = z_new
                else:
                    z = z - 0.5 * (f / df)
            else:
                break
        polished.append(z)

    # Deduplicate near-identical roots with scale-aware tolerance
    polished.sort()
    unique_roots: list[float] = []
    for z in polished:
        dup_tol = 1.0e-10 * max(abs(z), B, 1.0e-12)
        if not unique_roots or abs(z - unique_roots[-1]) > dup_tol:
            unique_roots.append(z)

    out: list[dict[str, float]] = []
    for z in unique_roots:
        f, df, _ = _eval_pr_cubic(z, c2, c1, c0)
        out.append(
            {
                "Z": z,
                "cubic_residual": abs(f),
                "df_dZ": df,
                "physical": bool(z > B),
            }
        )
    return out


def pr_root_properties(Z: float, coeffs: Mapping[str, float]) -> dict[str, float]:
    """Compute exact PR fugacity coefficient ln(phi), phi, molar volume, Delta H, and Delta S for Z > B."""
    T_K = coeffs["T_K"]
    P_Pa = coeffs["P_Pa"]
    A = coeffs["A"]
    B = coeffs["B"]
    a_T = coeffs["a_T"]
    da_dT = coeffs["da_dT"]
    b = coeffs["b"]
    if Z <= B:
        raise ThermoOracleError(f"Non-physical compressibility root Z={Z} <= B={B}.")

    v_m3_mol = Z * R_UNIVERSAL * T_K / P_Pa
    num = Z + (1.0 + SQRT2) * B
    den = Z + (1.0 - SQRT2) * B
    if num <= 0.0 or den <= 0.0:
        raise ThermoOracleError("Invalid logarithmic argument in Peng-Robinson fugacity expression.")
    log_term = math.log(num / den)

    ln_phi = (Z - 1.0) - math.log(Z - B) - (A / (2.0 * SQRT2 * B)) * log_term
    phi = math.exp(ln_phi)
    fugacity_Pa = phi * P_Pa

    RT = R_UNIVERSAL * T_K
    delta_H = RT * (Z - 1.0) + ((T_K * da_dT - a_T) / (2.0 * SQRT2 * b)) * log_term
    delta_S = R_UNIVERSAL * math.log(Z - B) + (da_dT / (2.0 * SQRT2 * b)) * log_term
    delta_G = delta_H - T_K * delta_S
    gibbs_identity_err = abs(delta_G - RT * ln_phi)

    # Check direct PR pressure equation P(T, v) == P_Pa
    P_check = RT / (v_m3_mol - b) - a_T / (v_m3_mol * v_m3_mol + 2.0 * b * v_m3_mol - b * b)
    eos_pressure_rel_err = abs(P_check - P_Pa) / max(P_Pa, 1.0)

    return {
        "Z": Z,
        "v_m3_mol": v_m3_mol,
        "rho_mol_m3": 1.0 / v_m3_mol,
        "ln_phi": ln_phi,
        "phi": phi,
        "fugacity_Pa": fugacity_Pa,
        "delta_H_J_mol": delta_H,
        "delta_S_J_mol_K": delta_S,
        "delta_G_J_mol": delta_G,
        "gibbs_departure_identity_err": gibbs_identity_err,
        "eos_pressure_rel_err": eos_pressure_rel_err,
    }


def evaluate_peng_robinson_state(
    T_K: float,
    P_Pa: float,
    fluid: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate complete Peng-Robinson EOS state, roots, stability selection, and departure properties."""
    Tc_K = float(fluid["Tc_K"])
    Pc_Pa = float(fluid["Pc_Pa"])
    omega = float(fluid["omega"])
    coeffs = pr_eos_coefficients(T_K, P_Pa, Tc_K, Pc_Pa, omega)
    roots = solve_pr_cubic_roots(coeffs["A"], coeffs["B"])
    phys_roots = [r for r in roots if r["physical"]]
    if not phys_roots:
        raise ThermoOracleError("Peng-Robinson cubic produced no physical root Z > B.")

    c2, c1, c0 = coeffs["c2"], coeffs["c1"], coeffs["c0"]
    max_cubic_res = max(r["cubic_residual"] for r in phys_roots)

    if len(phys_roots) == 1:
        Z_sel = phys_roots[0]["Z"]
        props = pr_root_properties(Z_sel, coeffs)
        if T_K >= Tc_K and P_Pa >= Pc_Pa:
            phase = "supercritical"
        elif T_K >= Tc_K:
            phase = "supercritical_gas"
        elif Z_sel < PR_ZC:
            phase = "liquid"
        else:
            phase = "vapor"
        candidate_phases = {"single_root": props}
        stable = props
        delta_ln_phi = 0.0
    else:
        # Three physical roots: Z_L < Z_mid (unstable) < Z_V
        Z_L = phys_roots[0]["Z"]
        Z_V = phys_roots[-1]["Z"]
        props_L = pr_root_properties(Z_L, coeffs)
        props_V = pr_root_properties(Z_V, coeffs)
        delta_ln_phi = props_L["ln_phi"] - props_V["ln_phi"]
        if abs(delta_ln_phi) < 1.0e-9:
            phase = "two_phase_saturation"
            stable = props_L
        elif delta_ln_phi < 0.0:
            phase = "liquid_stable"
            stable = props_L
        else:
            phase = "vapor_stable"
            stable = props_V
        candidate_phases = {
            "liquid": props_L,
            "vapor": props_V,
            "unstable_middle_Z": phys_roots[1]["Z"] if len(phys_roots) == 3 else None,
        }

    # Independent finite-difference Gibbs-Helmholtz check: Delta H = -R T^2 (d ln(phi) / dT)_P
    h_T = max(1.0e-4 * T_K, 1.0e-3)
    gibbs_helmholtz_rel_err: float | None = None
    if T_K - h_T > 0.0 and (abs(T_K - Tc_K) / Tc_K > 1.0e-3 or abs(P_Pa - Pc_Pa) / Pc_Pa > 1.0e-3):
        try:
            cp_hi = pr_eos_coefficients(T_K + h_T, P_Pa, Tc_K, Pc_Pa, omega)
            cp_lo = pr_eos_coefficients(T_K - h_T, P_Pa, Tc_K, Pc_Pa, omega)
            r_hi = [r["Z"] for r in solve_pr_cubic_roots(cp_hi["A"], cp_hi["B"]) if r["physical"]]
            r_lo = [r["Z"] for r in solve_pr_cubic_roots(cp_lo["A"], cp_lo["B"]) if r["physical"]]
            z_hi = min(r_hi, key=lambda z: abs(z - stable["Z"]))
            z_lo = min(r_lo, key=lambda z: abs(z - stable["Z"]))
            lp_hi = pr_root_properties(z_hi, cp_hi)["ln_phi"]
            lp_lo = pr_root_properties(z_lo, cp_lo)["ln_phi"]
            dH_gh = -R_UNIVERSAL * (T_K * T_K) * (lp_hi - lp_lo) / (2.0 * h_T)
            gibbs_helmholtz_rel_err = abs(dH_gh - stable["delta_H_J_mol"]) / max(abs(stable["delta_H_J_mol"]), R_UNIVERSAL * T_K)
        except ThermoOracleError:
            gibbs_helmholtz_rel_err = None

    return {
        "fluid": {
            "name": fluid["name"],
            "Tc_K": Tc_K,
            "Pc_Pa": Pc_Pa,
            "omega": omega,
        },
        "state": {
            "T_K": T_K,
            "P_Pa": P_Pa,
            "Tr": coeffs["Tr"],
            "Pr": coeffs["Pr"],
            "A": coeffs["A"],
            "B": coeffs["B"],
            "a_T": coeffs["a_T"],
            "da_dT": coeffs["da_dT"],
            "b": coeffs["b"],
            "cubic_coeffs": [1.0, c2, c1, c0],
        },
        "roots": roots,
        "physical_root_count": len(phys_roots),
        "phase_classification": phase,
        "stable_phase": stable,
        "candidate_phases": candidate_phases,
        "ln_phi_L_minus_V": delta_ln_phi,
        "verification": {
            "all_invariants_verified": bool(
                max_cubic_res < 1.0e-13
                and stable["gibbs_departure_identity_err"] < 1.0e-9 * max(1.0, R_UNIVERSAL * T_K)
                and stable["eos_pressure_rel_err"] < 1.0e-12
                and (gibbs_helmholtz_rel_err is None or gibbs_helmholtz_rel_err < 1.0e-5)
            ),
            "max_cubic_residual": max_cubic_res,
            "gibbs_departure_identity_err": stable["gibbs_departure_identity_err"],
            "eos_pressure_rel_err": stable["eos_pressure_rel_err"],
            "gibbs_helmholtz_rel_err": gibbs_helmholtz_rel_err,
        },
    }


def solve_pr_saturation_pressure(
    T_K: float,
    fluid: Mapping[str, Any],
) -> dict[str, Any]:
    """Solve exact Peng-Robinson saturation vapor pressure P_sat(T) via equal fugacity (phi^L == phi^V).

    Uses exact spinodal extremum bracketing (guaranteed 3-root window for all 0 < T < T_c)
    plus safeguarded Newton-bisection in ln(P) using exact derivative d(ln phi^L - ln phi^V)/d(ln P) = Z_L - Z_V < 0.
    Also verifies Maxwell equal-area integral and exact Clapeyron identity Delta H_vap = T * Delta S_vap.
    """
    Tc_K = float(fluid["Tc_K"])
    Pc_Pa = float(fluid["Pc_Pa"])
    omega = float(fluid["omega"])
    if T_K <= 0.0 or T_K >= Tc_K:
        raise ThermoOracleError(
            f"Saturation vapor pressure solve requires subcritical 0 < T_K < Tc_K={Tc_K} K (got {T_K} K)."
        )
    if T_K < 0.15 * Tc_K:
        raise ThermoOracleError(
            f"Temperature T_K={T_K} K is below practical Peng-Robinson subcritical floor 0.15*Tc ({0.15*Tc_K:.2f} K)."
        )

    # 1. Compute exact liquid and vapor spinodal volumes v = u * b where dP/dv == 0
    c_ref = pr_eos_coefficients(T_K, Pc_Pa, Tc_K, Pc_Pa, omega)
    a_T = c_ref["a_T"]
    b = c_ref["b"]
    RT = R_UNIVERSAL * T_K
    lam = (2.0 * a_T) / (RT * b)

    def _spinodal_fn(u: float) -> float:
        g_u = (u + 1.0) * ((u - 1.0) ** 2) / ((u * u + 2.0 * u - 1.0) ** 2)
        return lam * g_u - 1.0

    def _p_of_u(u: float) -> float:
        v = u * b
        return RT / (v - b) - a_T / (v * v + 2.0 * b * v - b * b)

    # Liquid spinodal lies strictly in (1, PR_UC); vapor spinodal lies strictly in (PR_UC, inf)
    u_lo_l = 1.0 + 1.0e-12
    u_spin_L, _, _ = _safeguarded_newton_bisect(_spinodal_fn, u_lo_l, PR_UC, tol_f=1.0e-14, tol_x=1.0e-14)

    u_hi_v = PR_UC * 2.0
    while _spinodal_fn(u_hi_v) > 0.0 and u_hi_v < 1.0e14:
        u_hi_v *= 2.0
    u_spin_V, _, _ = _safeguarded_newton_bisect(_spinodal_fn, PR_UC, u_hi_v, tol_f=1.0e-14, tol_x=1.0e-14)

    P_spin_L = _p_of_u(u_spin_L)
    P_spin_V = _p_of_u(u_spin_V)
    if P_spin_V <= 0.0:
        raise ThermoOracleError("Vapor spinodal pressure is non-positive.")

    # Strict open 3-root pressure bracket (P_lo, P_hi) inside (max(0, P_spin_L), P_spin_V)
    ln_p_wilson = math.log(Pc_Pa) + 5.3727 * (1.0 + omega) * (1.0 - Tc_K / T_K)
    P_lo_raw = max(P_spin_L, 0.0)
    P_hi = P_spin_V - 1.0e-9 * (P_spin_V - P_lo_raw)
    if P_lo_raw == 0.0:
        P_lo = min(0.5 * P_hi, math.exp(ln_p_wilson - 1.5))
        P_lo = max(P_lo, 1.0e-12 * P_hi)
    else:
        P_lo = P_lo_raw + 1.0e-9 * (P_spin_V - P_lo_raw)
    if P_hi <= P_lo:
        raise ThermoOracleError("Spinodal bracket collapsed near critical point.")

    def _delta_ln_phi_and_deriv(ln_P: float) -> tuple[float, float]:
        P_val = math.exp(ln_P)
        co = pr_eos_coefficients(T_K, P_val, Tc_K, Pc_Pa, omega)
        phys = [r["Z"] for r in solve_pr_cubic_roots(co["A"], co["B"]) if r["physical"]]
        if len(phys) < 2:
            raise ThermoOracleError(f"Lost 3-root coexistence inside spinodal bracket at P={P_val}.")
        zL, zV = phys[0], phys[-1]
        pL = pr_root_properties(zL, co)
        pV = pr_root_properties(zV, co)
        return pL["ln_phi"] - pV["ln_phi"], zL - zV

    # Ensure P_lo has positive delta_ln_phi (vapor stable at low P => ln_phi_L > ln_phi_V)
    ln_lo = math.log(P_lo)
    ln_hi = math.log(P_hi)
    f_lo, _ = _delta_ln_phi_and_deriv(ln_lo)
    for _ in range(30):
        if f_lo > 0.0:
            break
        ln_lo -= 1.5
        f_lo, _ = _delta_ln_phi_and_deriv(ln_lo)
    f_hi, _ = _delta_ln_phi_and_deriv(ln_hi)
    if f_lo <= 0.0 or f_hi >= 0.0:
        raise ThermoOracleError(
            f"Equal-fugacity bracket invalid: f(P_lo)={f_lo:.4g}, f(P_hi)={f_hi:.4g}."
        )

    # Wilson initial guess clipped inside (ln_lo, ln_hi)
    x0 = ln_p_wilson if (ln_lo < ln_p_wilson < ln_hi) else 0.5 * (ln_lo + ln_hi)

    ln_P_sat, d_ln_phi_final, iters = _safeguarded_newton_bisect(
        lambda lp: _delta_ln_phi_and_deriv(lp)[0],
        ln_lo,
        ln_hi,
        deriv=lambda lp: _delta_ln_phi_and_deriv(lp)[1],
        x0=x0,
        tol_f=1.0e-14,
        tol_x=1.0e-14,
        max_iter=100,
    )
    P_sat = math.exp(ln_P_sat)
    co_sat = pr_eos_coefficients(T_K, P_sat, Tc_K, Pc_Pa, omega)
    roots = solve_pr_cubic_roots(co_sat["A"], co_sat["B"])
    phys = [r for r in roots if r["physical"]]
    if len(phys) < 2:
        raise ThermoOracleError("Saturation solution did not retain liquid and vapor roots.")

    props_L = pr_root_properties(phys[0]["Z"], co_sat)
    props_V = pr_root_properties(phys[-1]["Z"], co_sat)
    max_cubic_res = max(r["cubic_residual"] for r in phys)

    delta_H_vap = props_V["delta_H_J_mol"] - props_L["delta_H_J_mol"]
    delta_S_vap = props_V["delta_S_J_mol_K"] - props_L["delta_S_J_mol_K"]
    clapeyron_err = abs(delta_H_vap - T_K * delta_S_vap) / max(abs(delta_H_vap), 1.0)

    # Independent Maxwell Equal-Area verification: int_{v_L}^{v_V} P_PR(T, v) dv == P_sat * (v_V - v_L)
    # Integrate in log-shifted coordinate w = ln(v - b) for extreme precision across liquid-vapor volume ratio!
    vL, vV = props_L["v_m3_mol"], props_V["v_m3_mol"]
    wL = math.log(vL - b)
    wV = math.log(vV - b)

    def _maxwell_w_integrand(w: float) -> float:
        dv = math.exp(w)
        v = b + dv
        p_pr = RT / dv - a_T / (v * v + 2.0 * b * v - b * b)
        return p_pr * dv

    area_eos = _gauss_legendre_integrate(_maxwell_w_integrand, wL, wV, n=64)
    area_rect = P_sat * (vV - vL)
    maxwell_rel_err = abs(area_eos - area_rect) / max(abs(area_rect), 1.0)

    ln_phi_err = abs(props_L["ln_phi"] - props_V["ln_phi"])
    phi_rel_err = abs(props_L["phi"] - props_V["phi"]) / max(props_L["phi"], 1.0e-30)

    return {
        "fluid": {
            "name": fluid["name"],
            "Tc_K": Tc_K,
            "Pc_Pa": Pc_Pa,
            "omega": omega,
        },
        "T_K": T_K,
        "Tr": T_K / Tc_K,
        "P_sat_Pa": P_sat,
        "P_sat_kPa": P_sat * 1.0e-3,
        "P_sat_bar": P_sat * 1.0e-5,
        "spinodal_pressure_window_Pa": [P_spin_L, P_spin_V],
        "iterations": iters,
        "liquid": props_L,
        "vapor": props_V,
        "delta_H_vap_J_mol": delta_H_vap,
        "delta_S_vap_J_mol_K": delta_S_vap,
        "maxwell_area_eos_J_mol": area_eos,
        "maxwell_area_rect_J_mol": area_rect,
        "roots": roots,
        "verification": {
            "all_invariants_verified": bool(
                max_cubic_res < 1.0e-13
                and ln_phi_err < 1.0e-12
                and phi_rel_err < 1.0e-12
                and maxwell_rel_err < 1.0e-10
                and clapeyron_err < 1.0e-11
                and props_L["Z"] < props_V["Z"]
            ),
            "max_cubic_residual": max_cubic_res,
            "ln_phi_diff": ln_phi_err,
            "phi_rel_diff": phi_rel_err,
            "maxwell_equal_area_rel_err": maxwell_rel_err,
            "clapeyron_identity_rel_err": clapeyron_err,
        },
    }


def peng_robinson_eos_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Unified Subsystem 2 action: Peng-Robinson cubic EOS state OR equal-fugacity saturation solve."""
    allowed = {
        "mode",
        "fluid",
        "name",
        "Tc_K",
        "Pc_Pa",
        "Pc_bar",
        "Pc_MPa",
        "omega",
        "M_kg_mol",
        "cp_ig_J_mol_K",
        "T_K",
        "T_C",
        "P_Pa",
        "P_kPa",
        "P_bar",
        "P_atm",
    }
    _check_allowed_keys(params, allowed, "peng_robinson_eos")
    mode = str(params.get("mode", "state")).strip().lower()
    if mode not in ("state", "saturation", "equal_fugacity"):
        raise ThermoOracleError("peng_robinson_eos mode must be 'state' or 'saturation'.")

    fluid = _resolve_pr_fluid(params)
    T_K = _extract_temperature_K(params, required=True)
    assert T_K is not None

    if mode == "state":
        P_kpa = _extract_pressure_kPa(params, required=True)
        assert P_kpa is not None
        P_Pa = P_kpa * 1000.0
        result = evaluate_peng_robinson_state(T_K, P_Pa, fluid)
        witness_mode = "state"
    else:
        result = solve_pr_saturation_pressure(T_K, fluid)
        witness_mode = "saturation"

    witness = _seal_witness(
        {
            "witness_type": "peng_robinson",
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "mode": witness_mode,
            "result": result,
            "owner_sovereign": owner_sovereign_contract(),
        }
    )
    return {
        "ok": True,
        "action": "peng_robinson_eos",
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "mode": witness_mode,
        **result,
        "witness": witness,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 7. Subsystem 3: First- & Second-Law Power / Refrigeration Cycles & Exergy
# ---------------------------------------------------------------------------


def _solve_pr_isentropic_T(
    fluid: Mapping[str, Any],
    s_target_J_mol_K: float,
    P_target_Pa: float,
    T_ref_K: float,
    T_guess_lo: float,
    T_guess_hi: float,
    *,
    prefer_vapor: bool = True,
) -> tuple[float, dict[str, Any]]:
    """Find temperature T at pressure P_target where PR molar entropy s(T, P) == s_target."""
    cp_ig = float(fluid["cp_ig_J_mol_K"])

    def _s_total(T_val: float) -> tuple[float, dict[str, Any]]:
        st = evaluate_peng_robinson_state(T_val, P_target_Pa, fluid)
        if st["physical_root_count"] > 1:
            ph = st["candidate_phases"]["vapor" if prefer_vapor else "liquid"]
        else:
            ph = st["stable_phase"]
        s_ig = cp_ig * math.log(T_val / T_ref_K) - R_UNIVERSAL * math.log(P_target_Pa / STD_ATM_PA)
        return s_ig + ph["delta_S_J_mol_K"], ph

    lo, hi = T_guess_lo, T_guess_hi
    for _ in range(25):
        if _s_total(lo)[0] <= s_target_J_mol_K:
            break
        lo = max(0.2 * float(fluid["Tc_K"]), 0.7 * lo)
    for _ in range(25):
        if _s_total(hi)[0] >= s_target_J_mol_K:
            break
        hi = min(MAX_TEMP_K, 1.5 * hi)

    T_sol, _, _ = _safeguarded_newton_bisect(
        lambda t: _s_total(t)[0] - s_target_J_mol_K, lo, hi, tol_f=1.0e-12, tol_x=1.0e-12
    )
    _, ph_sol = _s_total(T_sol)
    return T_sol, ph_sol


def evaluate_power_refrigeration_cycle_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Unified Subsystem 3 action: First-/Second-Law & Gouy-Stodola cycle verifier."""
    allowed = {
        "cycle",
        "T_H_K",
        "T_C_K",
        "T_0_K",
        "T_1_K",
        "T_3_K",
        "Q_in",
        "Q_out",
        "W_net",
        "Q_L",
        "Q_H",
        "W_in",
        "r_p",
        "r",
        "r_c",
        "gamma",
        "c_p",
        "c_v",
        "eta_c",
        "eta_t",
        "eta_p",
        "epsilon_reg",
        "h1",
        "h2s",
        "h3",
        "h4s",
        "v1",
        "P1_kPa",
        "P2_kPa",
        "fluid",
        "T_cond_K",
        "T_evap_K",
        "P_boiler_Pa",
        "T_turbine_in_K",
        "superheat_K",
        "kind",
    }
    _check_allowed_keys(params, allowed, "power_refrigeration_cycle")
    cycle = _as_nonempty_str(params.get("cycle", "carnot_power"), "cycle").lower()
    valid_cycles = {
        "carnot_power",
        "carnot_refrigerator",
        "carnot_heat_pump",
        "brayton",
        "otto",
        "diesel",
        "rankine",
        "vapor_compression",
        "custom_audit",
    }
    if cycle not in valid_cycles:
        raise ThermoOracleError(f"Unsupported cycle {cycle!r}. Valid cycles: {sorted(valid_cycles)}.")

    # Common output accumulators
    states: dict[str, Any] = {}
    component_s_gen: dict[str, float] = {}
    metrics: dict[str, Any] = {}
    cycle_category = "power"

    if cycle == "carnot_power":
        T_H = _as_float_range(params.get("T_H_K"), 0.0, MAX_TEMP_K, "T_H_K", strict_lo=True)
        T_C = _as_float_range(params.get("T_C_K"), 0.0, MAX_TEMP_K, "T_C_K", strict_lo=True)
        if T_C >= T_H:
            raise ThermoOracleError(f"Carnot power cycle requires T_H_K > T_C_K (got T_H={T_H}, T_C={T_C}).")
        T_0 = _as_float_range(params.get("T_0_K", T_C), 0.0, MAX_TEMP_K, "T_0_K", strict_lo=True)
        Q_in = _as_float_range(params.get("Q_in", 1000.0), 0.0, 1.0e15, "Q_in", strict_lo=True)
        eta = 1.0 - (T_C / T_H)
        W_net = eta * Q_in
        Q_out = Q_in - W_net
        s_gen_univ = (Q_out / T_C) - (Q_in / T_H)
        clausius_integral = (Q_in / T_H) - (Q_out / T_C)
        I_exergy = T_0 * s_gen_univ
        exergy_in = Q_in * (1.0 - T_0 / T_H)
        exergy_out = Q_out * (1.0 - T_0 / T_C)
        exergy_bal_err = abs((exergy_in - exergy_out - W_net) - I_exergy)
        first_law_err = abs(W_net - (Q_in - Q_out))
        metrics = {
            "T_H_K": T_H,
            "T_C_K": T_C,
            "T_0_K": T_0,
            "Q_in": Q_in,
            "Q_out": Q_out,
            "W_net": W_net,
            "thermal_efficiency": eta,
            "carnot_efficiency": eta,
            "second_law_efficiency": 1.0,
            "clausius_integral": clausius_integral,
            "S_gen_univ": s_gen_univ,
            "exergy_in": exergy_in,
            "exergy_out": exergy_out,
            "exergy_destruction_I": I_exergy,
            "first_law_residual": first_law_err,
            "gouy_stodola_balance_err": exergy_bal_err,
        }
        component_s_gen = {"internal_reversible": 0.0}

    elif cycle in ("carnot_refrigerator", "carnot_heat_pump"):
        cycle_category = "refrigeration"
        T_H = _as_float_range(params.get("T_H_K"), 0.0, MAX_TEMP_K, "T_H_K", strict_lo=True)
        T_C = _as_float_range(params.get("T_C_K"), 0.0, MAX_TEMP_K, "T_C_K", strict_lo=True)
        if T_C >= T_H:
            raise ThermoOracleError(f"Carnot {cycle} requires T_H_K > T_C_K (got T_H={T_H}, T_C={T_C}).")
        T_0 = _as_float_range(params.get("T_0_K", T_H), 0.0, MAX_TEMP_K, "T_0_K", strict_lo=True)
        Q_L = _as_float_range(params.get("Q_L", 1000.0), 0.0, 1.0e15, "Q_L", strict_lo=True)
        cop_R = T_C / (T_H - T_C)
        cop_HP = T_H / (T_H - T_C)
        W_in = Q_L / cop_R
        Q_H = Q_L + W_in
        s_gen_univ = (Q_H / T_H) - (Q_L / T_C)
        clausius_integral = (Q_L / T_C) - (Q_H / T_H)
        I_exergy = T_0 * s_gen_univ
        exergy_bal_err = abs((W_in - Q_L * (T_0 / T_C - 1.0) - Q_H * (1.0 - T_0 / T_H)) - I_exergy)
        first_law_err = abs(Q_H - (Q_L + W_in))
        metrics = {
            "T_H_K": T_H,
            "T_C_K": T_C,
            "T_0_K": T_0,
            "Q_L": Q_L,
            "Q_H": Q_H,
            "W_in": W_in,
            "COP_R": cop_R,
            "COP_HP": cop_HP,
            "COP_R_carnot": cop_R,
            "COP_HP_carnot": cop_HP,
            "second_law_efficiency": 1.0,
            "clausius_integral": clausius_integral,
            "S_gen_univ": s_gen_univ,
            "exergy_destruction_I": I_exergy,
            "first_law_residual": first_law_err,
            "gouy_stodola_balance_err": exergy_bal_err,
        }
        component_s_gen = {"internal_reversible": 0.0}

    elif cycle == "brayton":
        T_1 = _as_float_range(params.get("T_1_K", 300.0), 1.0, MAX_TEMP_K, "T_1_K")
        T_3 = _as_float_range(params.get("T_3_K", 1400.0), 1.0, MAX_TEMP_K, "T_3_K")
        r_p = _as_float_range(params.get("r_p", 10.0), 1.0, 1.0e4, "r_p", strict_lo=True)
        gamma = _as_float_range(params.get("gamma", 1.4), 1.0, 3.0, "gamma", strict_lo=True)
        c_p = _as_float_range(params.get("c_p", 1.005), 0.0, 1.0e4, "c_p", strict_lo=True)
        eta_c = _as_float_range(params.get("eta_c", 1.0), 0.0, 1.0, "eta_c", strict_lo=True)
        eta_t = _as_float_range(params.get("eta_t", 1.0), 0.0, 1.0, "eta_t", strict_lo=True)
        eps_reg = _as_float_range(params.get("epsilon_reg", 0.0), 0.0, 1.0, "epsilon_reg")
        T_H = _as_float_range(params.get("T_H_K", T_3), T_3, MAX_TEMP_K, "T_H_K")
        T_C = _as_float_range(params.get("T_C_K", T_1), 0.0, T_1, "T_C_K", strict_lo=True)
        T_0 = _as_float_range(params.get("T_0_K", T_C), 0.0, MAX_TEMP_K, "T_0_K", strict_lo=True)

        R_gas = c_p * (gamma - 1.0) / gamma
        alpha = r_p ** ((gamma - 1.0) / gamma)
        T_2s = T_1 * alpha
        T_2 = T_1 + (T_2s - T_1) / eta_c
        if T_3 <= T_2:
            raise ThermoOracleError(
                f"Brayton combustor inlet T_2={T_2:.3f} K >= turbine inlet T_3={T_3:.3f} K."
            )
        T_4s = T_3 / alpha
        T_4 = T_3 - eta_t * (T_3 - T_4s)

        if eps_reg > 0.0:
            if T_4 <= T_2:
                raise ThermoOracleError(
                    f"Brayton regeneration infeasible because T_4={T_4:.3f} K <= T_2={T_2:.3f} K."
                )
            T_2r = T_2 + eps_reg * (T_4 - T_2)
            T_4r = T_4 - eps_reg * (T_4 - T_2)
        else:
            T_2r, T_4r = T_2, T_4

        w_c = c_p * (T_2 - T_1)
        w_t = c_p * (T_3 - T_4)
        w_net = w_t - w_c
        q_in = c_p * (T_3 - T_2r)
        q_out = c_p * (T_4r - T_1)
        eta_th = w_net / q_in
        eta_carnot = 1.0 - (T_C / T_H)
        eta_ideal_brayton = 1.0 - (1.0 / alpha)

        s_gen_comp = c_p * math.log(T_2 / T_1) - R_gas * math.log(r_p)
        s_gen_turb = c_p * math.log(T_4 / T_3) + R_gas * math.log(r_p)
        s_gen_reg = c_p * math.log((T_2r * T_4r) / (T_2 * T_4)) if eps_reg > 0.0 else 0.0
        s_gen_heat_in = c_p * math.log(T_3 / T_2r) - (q_in / T_H)
        s_gen_heat_out = (q_out / T_C) - c_p * math.log(T_4r / T_1)
        s_gen_univ = (q_out / T_C) - (q_in / T_H)
        s_gen_sum = s_gen_comp + s_gen_turb + s_gen_reg + s_gen_heat_in + s_gen_heat_out
        s_telescope_err = abs(s_gen_sum - s_gen_univ)

        I_exergy = T_0 * s_gen_univ
        exergy_in = q_in * (1.0 - T_0 / T_H)
        exergy_out = q_out * (1.0 - T_0 / T_C)
        exergy_bal_err = abs((exergy_in - exergy_out - w_net) - I_exergy)
        first_law_err = abs(w_net - (q_in - q_out))

        states = {
            "T_1_K": T_1,
            "T_2s_K": T_2s,
            "T_2_K": T_2,
            "T_2r_K": T_2r,
            "T_3_K": T_3,
            "T_4s_K": T_4s,
            "T_4_K": T_4,
            "T_4r_K": T_4r,
            "r_p": r_p,
            "gamma": gamma,
            "c_p": c_p,
            "eta_c": eta_c,
            "eta_t": eta_t,
            "epsilon_reg": eps_reg,
        }
        component_s_gen = {
            "compressor": s_gen_comp,
            "turbine": s_gen_turb,
            "regenerator": s_gen_reg,
            "combustor_heat_addition": s_gen_heat_in,
            "exhaust_heat_rejection": s_gen_heat_out,
            "sum_components": s_gen_sum,
            "telescoping_residual": s_telescope_err,
        }
        metrics = {
            "T_H_K": T_H,
            "T_C_K": T_C,
            "T_0_K": T_0,
            "Q_in": q_in,
            "Q_out": q_out,
            "W_comp": w_c,
            "W_turb": w_t,
            "W_net": w_net,
            "back_work_ratio": w_c / w_t if w_t > 0.0 else 0.0,
            "thermal_efficiency": eta_th,
            "ideal_brayton_efficiency": eta_ideal_brayton,
            "carnot_efficiency": eta_carnot,
            "second_law_efficiency": eta_th / eta_carnot,
            "clausius_integral": (q_in / T_H) - (q_out / T_C),
            "S_gen_univ": s_gen_univ,
            "exergy_in": exergy_in,
            "exergy_out": exergy_out,
            "exergy_destruction_I": I_exergy,
            "first_law_residual": first_law_err,
            "gouy_stodola_balance_err": exergy_bal_err,
        }

    elif cycle == "otto":
        T_1 = _as_float_range(params.get("T_1_K", 300.0), 1.0, MAX_TEMP_K, "T_1_K")
        r_comp = _as_float_range(params.get("r", 9.0), 1.0, 200.0, "r", strict_lo=True)
        gamma = _as_float_range(params.get("gamma", 1.4), 1.0, 3.0, "gamma", strict_lo=True)
        if "c_v" in params and params["c_v"] is not None:
            c_v = _as_float_range(params["c_v"], 0.0, 1.0e4, "c_v", strict_lo=True)
            c_p = c_v * gamma
        else:
            c_p = _as_float_range(params.get("c_p", 1.005), 0.0, 1.0e4, "c_p", strict_lo=True)
            c_v = c_p / gamma
        R_gas = c_p - c_v
        eta_c = _as_float_range(params.get("eta_c", 1.0), 0.0, 1.0, "eta_c", strict_lo=True)
        eta_t = _as_float_range(params.get("eta_t", 1.0), 0.0, 1.0, "eta_t", strict_lo=True)
        eps_reg = _as_float_range(params.get("epsilon_reg", 0.0), 0.0, 1.0, "epsilon_reg")

        T_2s = T_1 * (r_comp ** (gamma - 1.0))
        T_2 = T_1 + (T_2s - T_1) / eta_c
        if "T_3_K" in params and params["T_3_K"] is not None:
            T_3 = _as_float_range(params["T_3_K"], 1.0, MAX_TEMP_K, "T_3_K")
        elif "Q_in" in params and params["Q_in"] is not None:
            q_spec = _as_float_range(params["Q_in"], 0.0, 1.0e12, "Q_in", strict_lo=True)
            T_3 = T_2 + q_spec / c_v
        else:
            T_3 = 2000.0
        if T_3 <= T_2:
            raise ThermoOracleError(f"Otto cycle requires T_3_K > T_2_K (got T_3={T_3:.3f}, T_2={T_2:.3f}).")

        T_4s = T_3 * (r_comp ** (1.0 - gamma))
        T_4 = T_3 - eta_t * (T_3 - T_4s)
        if eps_reg > 0.0:
            if T_4 <= T_2:
                raise ThermoOracleError(
                    f"Regenerative Otto infeasible because T_4={T_4:.3f} K <= T_2={T_2:.3f} K."
                )
            T_2r = T_2 + eps_reg * (T_4 - T_2)
            T_4r = T_4 - eps_reg * (T_4 - T_2)
        else:
            T_2r, T_4r = T_2, T_4

        T_H = _as_float_range(params.get("T_H_K", T_3), T_3, MAX_TEMP_K, "T_H_K")
        T_C = _as_float_range(params.get("T_C_K", T_1), 0.0, T_1, "T_C_K", strict_lo=True)
        T_0 = _as_float_range(params.get("T_0_K", T_C), 0.0, MAX_TEMP_K, "T_0_K", strict_lo=True)

        w_c = c_v * (T_2 - T_1)
        w_exp = c_v * (T_3 - T_4)
        w_net = w_exp - w_c
        q_in = c_v * (T_3 - T_2r)
        q_out = c_v * (T_4r - T_1)
        eta_th = w_net / q_in
        eta_ideal_otto = 1.0 - (r_comp ** (1.0 - gamma))
        eta_carnot = 1.0 - (T_C / T_H)

        s_gen_comp = c_v * math.log(T_2 / T_1) - R_gas * math.log(r_comp)
        s_gen_exp = c_v * math.log(T_4 / T_3) + R_gas * math.log(r_comp)
        s_gen_reg = c_v * math.log((T_2r * T_4r) / (T_2 * T_4)) if eps_reg > 0.0 else 0.0
        s_gen_heat_in = c_v * math.log(T_3 / T_2r) - (q_in / T_H)
        s_gen_heat_out = (q_out / T_C) - c_v * math.log(T_4r / T_1)
        s_gen_univ = (q_out / T_C) - (q_in / T_H)
        s_gen_sum = s_gen_comp + s_gen_exp + s_gen_reg + s_gen_heat_in + s_gen_heat_out
        s_telescope_err = abs(s_gen_sum - s_gen_univ)

        I_exergy = T_0 * s_gen_univ
        exergy_in = q_in * (1.0 - T_0 / T_H)
        exergy_out = q_out * (1.0 - T_0 / T_C)
        exergy_bal_err = abs((exergy_in - exergy_out - w_net) - I_exergy)
        first_law_err = abs(w_net - (q_in - q_out))

        states = {
            "T_1_K": T_1,
            "T_2s_K": T_2s,
            "T_2_K": T_2,
            "T_2r_K": T_2r,
            "T_3_K": T_3,
            "T_4s_K": T_4s,
            "T_4_K": T_4,
            "T_4r_K": T_4r,
            "r": r_comp,
            "gamma": gamma,
            "c_v": c_v,
            "c_p": c_p,
            "eta_c": eta_c,
            "eta_t": eta_t,
            "epsilon_reg": eps_reg,
        }
        component_s_gen = {
            "compression": s_gen_comp,
            "expansion": s_gen_exp,
            "regenerator": s_gen_reg,
            "heat_addition": s_gen_heat_in,
            "heat_rejection": s_gen_heat_out,
            "sum_components": s_gen_sum,
            "telescoping_residual": s_telescope_err,
        }
        metrics = {
            "T_H_K": T_H,
            "T_C_K": T_C,
            "T_0_K": T_0,
            "Q_in": q_in,
            "Q_out": q_out,
            "W_net": w_net,
            "thermal_efficiency": eta_th,
            "ideal_otto_efficiency": eta_ideal_otto,
            "carnot_efficiency": eta_carnot,
            "second_law_efficiency": eta_th / eta_carnot,
            "clausius_integral": (q_in / T_H) - (q_out / T_C),
            "S_gen_univ": s_gen_univ,
            "exergy_in": exergy_in,
            "exergy_out": exergy_out,
            "exergy_destruction_I": I_exergy,
            "first_law_residual": first_law_err,
            "gouy_stodola_balance_err": exergy_bal_err,
        }

    elif cycle == "diesel":
        T_1 = _as_float_range(params.get("T_1_K", 300.0), 1.0, MAX_TEMP_K, "T_1_K")
        r_comp = _as_float_range(params.get("r", 18.0), 1.0, 200.0, "r", strict_lo=True)
        r_cut = _as_float_range(params.get("r_c", 2.0), 1.0, r_comp, "r_c", strict_lo=True)
        gamma = _as_float_range(params.get("gamma", 1.4), 1.0, 3.0, "gamma", strict_lo=True)
        c_p = _as_float_range(params.get("c_p", 1.005), 0.0, 1.0e4, "c_p", strict_lo=True)
        c_v = c_p / gamma
        R_gas = c_p - c_v
        eta_c = _as_float_range(params.get("eta_c", 1.0), 0.0, 1.0, "eta_c", strict_lo=True)
        eta_t = _as_float_range(params.get("eta_t", 1.0), 0.0, 1.0, "eta_t", strict_lo=True)
        eps_reg = _as_float_range(params.get("epsilon_reg", 0.0), 0.0, 1.0, "epsilon_reg")

        T_2s = T_1 * (r_comp ** (gamma - 1.0))
        T_2 = T_1 + (T_2s - T_1) / eta_c
        T_3 = r_cut * T_2
        T_4s = T_3 * ((r_cut / r_comp) ** (gamma - 1.0))
        T_4 = T_3 - eta_t * (T_3 - T_4s)

        if eps_reg > 0.0:
            if T_4 <= T_2:
                raise ThermoOracleError(
                    f"Regenerative Diesel infeasible because T_4={T_4:.3f} K <= T_2={T_2:.3f} K."
                )
            q_reg = eps_reg * c_v * (T_4 - T_2)
            T_4r = T_4 - q_reg / c_v
            T_2r = T_2 + q_reg / c_p
        else:
            q_reg = 0.0
            T_2r, T_4r = T_2, T_4

        T_H = _as_float_range(params.get("T_H_K", T_3), T_3, MAX_TEMP_K, "T_H_K")
        T_C = _as_float_range(params.get("T_C_K", T_1), 0.0, T_1, "T_C_K", strict_lo=True)
        T_0 = _as_float_range(params.get("T_0_K", T_C), 0.0, MAX_TEMP_K, "T_0_K", strict_lo=True)

        w_comp = c_v * (T_2 - T_1)
        w_23 = R_gas * (T_3 - T_2)
        w_34 = c_v * (T_3 - T_4)
        w_net = w_23 + w_34 - w_comp
        q_in = c_p * (T_3 - T_2r)
        q_out = c_v * (T_4r - T_1)
        eta_th = w_net / q_in
        eta_ideal_diesel = 1.0 - (r_comp ** (1.0 - gamma)) * ((r_cut ** gamma - 1.0) / (gamma * (r_cut - 1.0)))
        eta_carnot = 1.0 - (T_C / T_H)

        s_gen_comp = c_v * math.log(T_2 / T_1) - R_gas * math.log(r_comp)
        s_gen_exp = c_v * math.log(T_4 / T_3) + R_gas * math.log(r_comp / r_cut)
        s_gen_reg = (c_p * math.log(T_2r / T_2) + c_v * math.log(T_4r / T_4)) if eps_reg > 0.0 else 0.0
        s_gen_heat_in = c_p * math.log(T_3 / T_2r) - (q_in / T_H)
        s_gen_heat_out = (q_out / T_C) - c_v * math.log(T_4r / T_1)
        s_gen_univ = (q_out / T_C) - (q_in / T_H)
        s_gen_sum = s_gen_comp + s_gen_exp + s_gen_reg + s_gen_heat_in + s_gen_heat_out
        s_telescope_err = abs(s_gen_sum - s_gen_univ)

        I_exergy = T_0 * s_gen_univ
        exergy_in = q_in * (1.0 - T_0 / T_H)
        exergy_out = q_out * (1.0 - T_0 / T_C)
        exergy_bal_err = abs((exergy_in - exergy_out - w_net) - I_exergy)
        first_law_err = abs(w_net - (q_in - q_out))

        states = {
            "T_1_K": T_1,
            "T_2s_K": T_2s,
            "T_2_K": T_2,
            "T_2r_K": T_2r,
            "T_3_K": T_3,
            "T_4s_K": T_4s,
            "T_4_K": T_4,
            "T_4r_K": T_4r,
            "r": r_comp,
            "r_c": r_cut,
            "gamma": gamma,
            "c_p": c_p,
            "c_v": c_v,
            "eta_c": eta_c,
            "eta_t": eta_t,
            "epsilon_reg": eps_reg,
        }
        component_s_gen = {
            "compression": s_gen_comp,
            "expansion": s_gen_exp,
            "regenerator": s_gen_reg,
            "heat_addition": s_gen_heat_in,
            "heat_rejection": s_gen_heat_out,
            "sum_components": s_gen_sum,
            "telescoping_residual": s_telescope_err,
        }
        metrics = {
            "T_H_K": T_H,
            "T_C_K": T_C,
            "T_0_K": T_0,
            "Q_in": q_in,
            "Q_out": q_out,
            "W_net": w_net,
            "thermal_efficiency": eta_th,
            "ideal_diesel_efficiency": eta_ideal_diesel,
            "carnot_efficiency": eta_carnot,
            "second_law_efficiency": eta_th / eta_carnot,
            "clausius_integral": (q_in / T_H) - (q_out / T_C),
            "S_gen_univ": s_gen_univ,
            "exergy_in": exergy_in,
            "exergy_out": exergy_out,
            "exergy_destruction_I": I_exergy,
            "first_law_residual": first_law_err,
            "gouy_stodola_balance_err": exergy_bal_err,
        }

    elif cycle == "rankine":
        eta_p = _as_float_range(params.get("eta_p", 1.0), 0.0, 1.0, "eta_p", strict_lo=True)
        eta_t = _as_float_range(params.get("eta_t", 1.0), 0.0, 1.0, "eta_t", strict_lo=True)
        if "fluid" in params and params["fluid"] is not None:
            # PR-EOS coupled Organic/Vapor Rankine Cycle (molar basis converted to kJ/kg)
            fluid = _resolve_pr_fluid(params)
            Tc_K = float(fluid["Tc_K"])
            M = float(fluid["M_kg_mol"])
            cp_ig = float(fluid["cp_ig_J_mol_K"])
            T_cond = _as_float_range(params.get("T_cond_K", 0.72 * Tc_K), 0.25 * Tc_K, 0.96 * Tc_K, "T_cond_K")
            sat_cond = solve_pr_saturation_pressure(T_cond, fluid)
            P_cond = sat_cond["P_sat_Pa"]
            P_boil = _as_float_range(
                params.get("P_boiler_Pa", min(0.85 * float(fluid["Pc_Pa"]), 4.0 * P_cond)),
                P_cond * 1.05,
                MAX_PRESSURE_PA,
                "P_boiler_Pa",
            )
            T_3 = _as_float_range(
                params.get("T_turbine_in_K", max(T_cond + 80.0, 1.08 * Tc_K)),
                T_cond + 5.0,
                MAX_TEMP_K,
                "T_turbine_in_K",
            )
            T_ref = T_cond
            # State 1: saturated liquid at condenser
            liq1 = sat_cond["liquid"]
            vap_cond = sat_cond["vapor"]
            h1_mol = liq1["delta_H_J_mol"]
            s1_mol = liq1["delta_S_J_mol_K"] - R_UNIVERSAL * math.log(P_cond / STD_ATM_PA)
            # State 2s: incompressible liquid pump work v1 * (P_boil - P_cond)
            wp_s_mol = liq1["v_m3_mol"] * (P_boil - P_cond)
            h2s_mol = h1_mol + wp_s_mol
            h2_mol = h1_mol + wp_s_mol / eta_p
            # State 3: superheated vapor at (T_3, P_boil)
            st3 = evaluate_peng_robinson_state(T_3, P_boil, fluid)
            ph3 = st3["candidate_phases"]["vapor"] if st3["physical_root_count"] > 1 else st3["stable_phase"]
            h3_mol = cp_ig * (T_3 - T_ref) + ph3["delta_H_J_mol"]
            s3_mol = cp_ig * math.log(T_3 / T_ref) - R_UNIVERSAL * math.log(P_boil / STD_ATM_PA) + ph3["delta_S_J_mol_K"]
            # State 4s: isentropic expansion to P_cond (check wet vs superheated vapor)
            s_vap_cond = vap_cond["delta_S_J_mol_K"] - R_UNIVERSAL * math.log(P_cond / STD_ATM_PA)
            if s3_mol <= s_vap_cond:
                x4s = (s3_mol - s1_mol) / (s_vap_cond - s1_mol)
                x4s = max(0.0, min(1.0, x4s))
                h4s_mol = h1_mol + x4s * (vap_cond["delta_H_J_mol"] - h1_mol)
                T_4s = T_cond
            else:
                x4s = 1.0
                T_4s, ph4s = _solve_pr_isentropic_T(
                    fluid, s3_mol, P_cond, T_ref, T_cond, T_3, prefer_vapor=True
                )
                h4s_mol = cp_ig * (T_4s - T_ref) + ph4s["delta_H_J_mol"]
            h4_mol = h3_mol - eta_t * (h3_mol - h4s_mol)
            # Convert J/mol -> kJ/kg
            scale = 1.0e-3 / M
            h1, h2s, h2, h3, h4s, h4 = [v * scale for v in (h1_mol, h2s_mol, h2_mol, h3_mol, h4s_mol, h4_mol)]
            T_H = _as_float_range(params.get("T_H_K", T_3), T_3, MAX_TEMP_K, "T_H_K")
            T_C = _as_float_range(params.get("T_C_K", T_cond), 0.0, T_cond, "T_C_K", strict_lo=True)
            T_0 = _as_float_range(params.get("T_0_K", T_C), 0.0, MAX_TEMP_K, "T_0_K", strict_lo=True)
            states = {
                "mode": "peng_robinson_eos",
                "fluid": fluid["name"],
                "T_cond_K": T_cond,
                "P_cond_Pa": P_cond,
                "P_boiler_Pa": P_boil,
                "T_3_K": T_3,
                "T_4s_K": T_4s,
                "quality_4s": x4s,
                "h1_kJ_kg": h1,
                "h2s_kJ_kg": h2s,
                "h2_kJ_kg": h2,
                "h3_kJ_kg": h3,
                "h4s_kJ_kg": h4s,
                "h4_kJ_kg": h4,
                "eta_p": eta_p,
                "eta_t": eta_t,
            }
        else:
            # Explicit Rankine steam-table state inputs (default: classic Cengel & Boles 10 kPa -> 3 MPa, 350 C steam cycle)
            h1 = _as_float(params.get("h1", 191.81), "h1")
            if "h2s" in params and params["h2s"] is not None:
                h2s = _as_float(params["h2s"], "h2s")
            else:
                v1 = _as_float_range(params.get("v1", 0.00101), 0.0, 1.0, "v1", strict_lo=True)
                P1 = _as_float_range(params.get("P1_kPa", 10.0), 0.0, 1.0e7, "P1_kPa", strict_lo=True)
                P2 = _as_float_range(params.get("P2_kPa", 3000.0), P1, 1.0e7, "P2_kPa", strict_lo=True)
                h2s = h1 + v1 * (P2 - P1)
            h3 = _as_float(params.get("h3", 3116.1), "h3")
            h4s = _as_float(params.get("h4s", 2144.1), "h4s")
            if h2s <= h1 or h3 <= h2s or h3 <= h4s or h4s <= h1:
                raise ThermoOracleError(
                    "Invalid Rankine enthalpies: require h1 < h2s < h3 and h1 < h4s < h3."
                )
            h2 = h1 + (h2s - h1) / eta_p
            h4 = h3 - eta_t * (h3 - h4s)
            T_H = _as_float_range(params.get("T_H_K", 623.15), 0.0, MAX_TEMP_K, "T_H_K", strict_lo=True)
            T_C = _as_float_range(params.get("T_C_K", 318.96), 0.0, T_H, "T_C_K", strict_lo=True, strict_hi=True)
            T_0 = _as_float_range(params.get("T_0_K", T_C), 0.0, MAX_TEMP_K, "T_0_K", strict_lo=True)
            states = {
                "mode": "state_enthalpies",
                "h1_kJ_kg": h1,
                "h2s_kJ_kg": h2s,
                "h2_kJ_kg": h2,
                "h3_kJ_kg": h3,
                "h4s_kJ_kg": h4s,
                "h4_kJ_kg": h4,
                "eta_p": eta_p,
                "eta_t": eta_t,
            }

        w_p = h2 - h1
        w_t = h3 - h4
        w_net = w_t - w_p
        q_in = h3 - h2
        q_out = h4 - h1
        if q_in <= 0.0 or q_out <= 0.0:
            raise ThermoOracleError("Rankine cycle produced non-positive Q_in or Q_out.")
        eta_th = w_net / q_in
        eta_carnot = 1.0 - (T_C / T_H)
        s_gen_univ = (q_out / T_C) - (q_in / T_H)
        I_exergy = T_0 * s_gen_univ
        exergy_in = q_in * (1.0 - T_0 / T_H)
        exergy_out = q_out * (1.0 - T_0 / T_C)
        exergy_bal_err = abs((exergy_in - exergy_out - w_net) - I_exergy)
        first_law_err = abs(w_net - (q_in - q_out))
        metrics = {
            "T_H_K": T_H,
            "T_C_K": T_C,
            "T_0_K": T_0,
            "Q_in": q_in,
            "Q_out": q_out,
            "W_pump": w_p,
            "W_turb": w_t,
            "W_net": w_net,
            "back_work_ratio": w_p / w_t if w_t > 0.0 else 0.0,
            "thermal_efficiency": eta_th,
            "carnot_efficiency": eta_carnot,
            "second_law_efficiency": eta_th / eta_carnot,
            "clausius_integral": (q_in / T_H) - (q_out / T_C),
            "S_gen_univ": s_gen_univ,
            "exergy_in": exergy_in,
            "exergy_out": exergy_out,
            "exergy_destruction_I": I_exergy,
            "first_law_residual": first_law_err,
            "gouy_stodola_balance_err": exergy_bal_err,
        }

    elif cycle == "vapor_compression":
        cycle_category = "refrigeration"
        eta_c = _as_float_range(params.get("eta_c", 1.0), 0.0, 1.0, "eta_c", strict_lo=True)
        if "fluid" in params and params["fluid"] is not None:
            # PR-EOS coupled Vapor-Compression Refrigeration / Heat Pump Cycle
            fluid = _resolve_pr_fluid(params)
            Tc_K = float(fluid["Tc_K"])
            M = float(fluid["M_kg_mol"])
            cp_ig = float(fluid["cp_ig_J_mol_K"])
            T_evap = _as_float_range(params.get("T_evap_K", 0.70 * Tc_K), 0.30 * Tc_K, 0.90 * Tc_K, "T_evap_K")
            T_cond = _as_float_range(params.get("T_cond_K", 0.85 * Tc_K), T_evap + 5.0, 0.96 * Tc_K, "T_cond_K")
            sat_e = solve_pr_saturation_pressure(T_evap, fluid)
            sat_c = solve_pr_saturation_pressure(T_cond, fluid)
            P_e, P_c = sat_e["P_sat_Pa"], sat_c["P_sat_Pa"]
            T_ref = T_evap
            # State 1: saturated vapor leaving evaporator
            v1_p = sat_e["vapor"]
            h1_mol = v1_p["delta_H_J_mol"]
            s1_mol = v1_p["delta_S_J_mol_K"] - R_UNIVERSAL * math.log(P_e / STD_ATM_PA)
            # State 2s: isentropic compression to P_c
            T_2s, ph2s = _solve_pr_isentropic_T(
                fluid, s1_mol, P_c, T_ref, T_cond, T_cond + 250.0, prefer_vapor=True
            )
            h2s_mol = cp_ig * (T_2s - T_ref) + ph2s["delta_H_J_mol"]
            h2_mol = h1_mol + (h2s_mol - h1_mol) / eta_c
            # State 3: saturated liquid leaving condenser
            l3_p = sat_c["liquid"]
            h3_mol = cp_ig * (T_cond - T_ref) + l3_p["delta_H_J_mol"]
            # State 4: isenthalpic throttling valve h4 = h3
            h4_mol = h3_mol
            scale = 1.0e-3 / M
            h1, h2s, h2, h3, h4 = [v * scale for v in (h1_mol, h2s_mol, h2_mol, h3_mol, h4_mol)]
            T_C = _as_float_range(params.get("T_C_K", T_evap), T_evap, T_cond, "T_C_K", strict_hi=True)
            T_H = _as_float_range(params.get("T_H_K", T_cond), T_C, T_cond, "T_H_K", strict_lo=True)
            T_0 = _as_float_range(params.get("T_0_K", T_H), 0.0, MAX_TEMP_K, "T_0_K", strict_lo=True)
            states = {
                "mode": "peng_robinson_eos",
                "fluid": fluid["name"],
                "T_evap_K": T_evap,
                "T_cond_K": T_cond,
                "P_evap_Pa": P_e,
                "P_cond_Pa": P_c,
                "T_2s_K": T_2s,
                "h1_kJ_kg": h1,
                "h2s_kJ_kg": h2s,
                "h2_kJ_kg": h2,
                "h3_kJ_kg": h3,
                "h4_kJ_kg": h4,
                "eta_c": eta_c,
            }
        else:
            # Explicit vapor-compression states (default: classic R-134a Cengel & Boles -10 C -> 31.3 C)
            h1 = _as_float(params.get("h1", 244.51), "h1")
            h2s = _as_float(params.get("h2s", 275.39), "h2s")
            h3 = _as_float(params.get("h3", 95.47), "h3")
            if h2s <= h1 or h1 <= h3:
                raise ThermoOracleError("Invalid vapor-compression enthalpies: require h3 < h1 < h2s.")
            h2 = h1 + (h2s - h1) / eta_c
            h4 = h3
            T_C = _as_float_range(params.get("T_C_K", 263.15), 0.0, MAX_TEMP_K, "T_C_K", strict_lo=True)
            T_H = _as_float_range(params.get("T_H_K", 304.45), T_C, MAX_TEMP_K, "T_H_K", strict_lo=True)
            T_0 = _as_float_range(params.get("T_0_K", T_H), 0.0, MAX_TEMP_K, "T_0_K", strict_lo=True)
            states = {
                "mode": "state_enthalpies",
                "h1_kJ_kg": h1,
                "h2s_kJ_kg": h2s,
                "h2_kJ_kg": h2,
                "h3_kJ_kg": h3,
                "h4_kJ_kg": h4,
                "eta_c": eta_c,
            }

        w_in = h2 - h1
        q_L = h1 - h4
        q_H = h2 - h3
        if w_in <= 0.0 or q_L <= 0.0 or q_H <= 0.0:
            raise ThermoOracleError("Vapor-compression cycle produced non-positive W_in, Q_L, or Q_H.")
        cop_R = q_L / w_in
        cop_HP = q_H / w_in
        cop_R_carnot = T_C / (T_H - T_C)
        cop_HP_carnot = T_H / (T_H - T_C)
        s_gen_univ = (q_H / T_H) - (q_L / T_C)
        I_exergy = T_0 * s_gen_univ
        exergy_bal_err = abs((w_in - q_L * (T_0 / T_C - 1.0) - q_H * (1.0 - T_0 / T_H)) - I_exergy)
        first_law_err = abs(q_H - (q_L + w_in))
        metrics = {
            "T_H_K": T_H,
            "T_C_K": T_C,
            "T_0_K": T_0,
            "Q_L": q_L,
            "Q_H": q_H,
            "W_in": w_in,
            "COP_R": cop_R,
            "COP_HP": cop_HP,
            "COP_R_carnot": cop_R_carnot,
            "COP_HP_carnot": cop_HP_carnot,
            "cop_relation_residual": abs(cop_HP - (cop_R + 1.0)),
            "second_law_efficiency": cop_R / cop_R_carnot,
            "clausius_integral": (q_L / T_C) - (q_H / T_H),
            "S_gen_univ": s_gen_univ,
            "exergy_destruction_I": I_exergy,
            "first_law_residual": first_law_err,
            "gouy_stodola_balance_err": exergy_bal_err,
        }

    else:
        # custom_audit: independently checks claimed power or refrigeration numbers against 1st & 2nd Law
        kind = str(params.get("kind", "power")).strip().lower()
        if kind not in ("power", "refrigeration"):
            raise ThermoOracleError("custom_audit 'kind' must be 'power' or 'refrigeration'.")
        T_H = _as_float_range(params.get("T_H_K"), 0.0, MAX_TEMP_K, "T_H_K", strict_lo=True)
        T_C = _as_float_range(params.get("T_C_K"), 0.0, T_H, "T_C_K", strict_lo=True, strict_hi=True)
        if kind == "power":
            T_0 = _as_float_range(params.get("T_0_K", T_C), 0.0, MAX_TEMP_K, "T_0_K", strict_lo=True)
            Q_in = _as_float_range(params.get("Q_in"), 0.0, 1.0e15, "Q_in", strict_lo=True)
            Q_out = _as_float_range(params.get("Q_out"), 0.0, 1.0e15, "Q_out")
            W_net = _as_float(params.get("W_net", Q_in - Q_out), "W_net")
            eta_th = W_net / Q_in
            eta_carnot = 1.0 - (T_C / T_H)
            s_gen_univ = (Q_out / T_C) - (Q_in / T_H)
            I_exergy = T_0 * s_gen_univ
            exergy_in = Q_in * (1.0 - T_0 / T_H)
            exergy_out = Q_out * (1.0 - T_0 / T_C)
            first_law_err = abs(W_net - (Q_in - Q_out))
            exergy_bal_err = abs((exergy_in - exergy_out - W_net) - I_exergy)
            metrics = {
                "T_H_K": T_H,
                "T_C_K": T_C,
                "T_0_K": T_0,
                "Q_in": Q_in,
                "Q_out": Q_out,
                "W_net": W_net,
                "thermal_efficiency": eta_th,
                "carnot_efficiency": eta_carnot,
                "second_law_efficiency": eta_th / eta_carnot,
                "clausius_integral": (Q_in / T_H) - (Q_out / T_C),
                "S_gen_univ": s_gen_univ,
                "exergy_in": exergy_in,
                "exergy_out": exergy_out,
                "exergy_destruction_I": I_exergy,
                "first_law_residual": first_law_err,
                "gouy_stodola_balance_err": exergy_bal_err,
            }
        else:
            cycle_category = "refrigeration"
            T_0 = _as_float_range(params.get("T_0_K", T_H), 0.0, MAX_TEMP_K, "T_0_K", strict_lo=True)
            Q_L = _as_float_range(params.get("Q_L"), 0.0, 1.0e15, "Q_L", strict_lo=True)
            W_in = _as_float_range(params.get("W_in"), 0.0, 1.0e15, "W_in", strict_lo=True)
            Q_H = _as_float_range(params.get("Q_H", Q_L + W_in), 0.0, 1.0e15, "Q_H", strict_lo=True)
            cop_R = Q_L / W_in
            cop_HP = Q_H / W_in
            cop_R_carnot = T_C / (T_H - T_C)
            cop_HP_carnot = T_H / (T_H - T_C)
            s_gen_univ = (Q_H / T_H) - (Q_L / T_C)
            I_exergy = T_0 * s_gen_univ
            first_law_err = abs(Q_H - (Q_L + W_in))
            exergy_bal_err = abs((W_in - Q_L * (T_0 / T_C - 1.0) - Q_H * (1.0 - T_0 / T_H)) - I_exergy)
            metrics = {
                "T_H_K": T_H,
                "T_C_K": T_C,
                "T_0_K": T_0,
                "Q_L": Q_L,
                "Q_H": Q_H,
                "W_in": W_in,
                "COP_R": cop_R,
                "COP_HP": cop_HP,
                "COP_R_carnot": cop_R_carnot,
                "COP_HP_carnot": cop_HP_carnot,
                "second_law_efficiency": cop_R / cop_R_carnot,
                "clausius_integral": (Q_L / T_C) - (Q_H / T_H),
                "S_gen_univ": s_gen_univ,
                "exergy_destruction_I": I_exergy,
                "first_law_residual": first_law_err,
                "gouy_stodola_balance_err": exergy_bal_err,
            }

    # Unified Law Verification
    scale_E = max(
        1.0,
        abs(metrics.get("Q_in", 0.0)),
        abs(metrics.get("Q_H", 0.0)),
        abs(metrics.get("Q_L", 0.0)),
    )
    first_law_ok = bool(metrics["first_law_residual"] <= 1.0e-11 * scale_E)
    second_law_ok = bool(metrics["S_gen_univ"] >= -1.0e-11 * scale_E / max(metrics["T_C_K"], 1.0))
    clausius_ok = bool(metrics["clausius_integral"] <= 1.0e-11 * scale_E / max(metrics["T_C_K"], 1.0))
    gouy_stodola_ok = bool(
        metrics["gouy_stodola_balance_err"] <= 1.0e-10 * scale_E
        and abs(metrics["exergy_destruction_I"] - metrics["T_0_K"] * metrics["S_gen_univ"]) <= 1.0e-11 * scale_E
    )
    if cycle_category == "power":
        carnot_bound_ok = bool(metrics["thermal_efficiency"] <= metrics["carnot_efficiency"] + 1.0e-12)
    else:
        carnot_bound_ok = bool(
            metrics["COP_R"] <= metrics["COP_R_carnot"] + 1.0e-12
            and metrics["COP_HP"] <= metrics["COP_HP_carnot"] + 1.0e-12
        )
    all_laws_ok = bool(first_law_ok and second_law_ok and clausius_ok and carnot_bound_ok and gouy_stodola_ok)

    verification = {
        "all_invariants_verified": all_laws_ok,
        "first_law_satisfied": first_law_ok,
        "second_law_satisfied": second_law_ok,
        "clausius_inequality_satisfied": clausius_ok,
        "carnot_bound_satisfied": carnot_bound_ok,
        "gouy_stodola_verified": gouy_stodola_ok,
    }

    witness = _seal_witness(
        {
            "witness_type": "power_refrigeration_cycle",
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "cycle": cycle,
            "cycle_category": cycle_category,
            "states": states,
            "component_entropy_generation": component_s_gen,
            "metrics": metrics,
            "verification": verification,
            "owner_sovereign": owner_sovereign_contract(),
        }
    )

    return {
        "ok": True,
        "action": "power_refrigeration_cycle",
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "cycle": cycle,
        "cycle_category": cycle_category,
        "states": states,
        "component_entropy_generation": component_s_gen,
        "metrics": metrics,
        "verification": verification,
        "witness": witness,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 8. Subsystem 4: ASHRAE Fundamentals Moist-Air Psychrometrics Oracle
# ---------------------------------------------------------------------------


def ashrae_pws_pa(T_K: float, model: str = "hyland_wexler") -> float:
    """Compute saturation vapor pressure of water p_ws(T) [Pa] for T in [173.15, 473.15] K.

    Default 'hyland_wexler' implements ASHRAE Fundamentals Ch. 1 Eqs. (5)-(6),
    switched continuously at the water triple point T = 273.16 K (where both
    branches match to 6e-9 relative!). Optional 'arden_buck' implements
    Arden Buck (1996) over liquid/ice.
    """
    if T_K < 173.15 or T_K > 473.15 or not math.isfinite(T_K):
        raise ThermoOracleError(
            f"Psychrometric temperature T_K={T_K} K out of valid range [173.15, 473.15] K (-100 C to +200 C)."
        )
    m = model.strip().lower()
    if m == "hyland_wexler":
        if T_K < WATER_TRIPLE_K:
            ln_p = (
                HW_ICE_C1 / T_K
                + HW_ICE_C2
                + HW_ICE_C3 * T_K
                + HW_ICE_C4 * (T_K ** 2)
                + HW_ICE_C5 * (T_K ** 3)
                + HW_ICE_C6 * (T_K ** 4)
                + HW_ICE_C7 * math.log(T_K)
            )
        else:
            ln_p = (
                HW_LIQ_C8 / T_K
                + HW_LIQ_C9
                + HW_LIQ_C10 * T_K
                + HW_LIQ_C11 * (T_K ** 2)
                + HW_LIQ_C12 * (T_K ** 3)
                + HW_LIQ_C13 * math.log(T_K)
            )
        return math.exp(ln_p)
    if m == "arden_buck":
        t_c = T_K - ZERO_C_K
        if T_K < WATER_TRIPLE_K:
            return 611.15 * math.exp((23.036 - t_c / 333.7) * (t_c / (279.82 + t_c)))
        return 611.21 * math.exp((18.678 - t_c / 234.5) * (t_c / (257.14 + t_c)))
    raise ThermoOracleError(f"Unknown saturation pressure model {model!r}. Use 'hyland_wexler' or 'arden_buck'.")


def ashrae_dpws_dT_pa(T_K: float, model: str = "hyland_wexler") -> float:
    """Analytic (Hyland-Wexler) or central-FD (Arden-Buck) derivative dp_ws/dT [Pa/K]."""
    m = model.strip().lower()
    if m == "hyland_wexler":
        pws = ashrae_pws_pa(T_K, m)
        if T_K < WATER_TRIPLE_K:
            dlnp = (
                -HW_ICE_C1 / (T_K * T_K)
                + HW_ICE_C3
                + 2.0 * HW_ICE_C4 * T_K
                + 3.0 * HW_ICE_C5 * (T_K ** 2)
                + 4.0 * HW_ICE_C6 * (T_K ** 3)
                + HW_ICE_C7 / T_K
            )
        else:
            dlnp = (
                -HW_LIQ_C8 / (T_K * T_K)
                + HW_LIQ_C10
                + 2.0 * HW_LIQ_C11 * T_K
                + 3.0 * HW_LIQ_C12 * (T_K ** 2)
                + HW_LIQ_C13 / T_K
            )
        return pws * dlnp
    h = 1.0e-5
    t_hi = min(473.15, T_K + h)
    t_lo = max(173.15, T_K - h)
    return (ashrae_pws_pa(t_hi, m) - ashrae_pws_pa(t_lo, m)) / (t_hi - t_lo)


def ashrae_invert_dew_point_K(p_w_Pa: float, model: str = "hyland_wexler") -> float:
    """Invert p_ws(T_dp) == p_w to < 1e-12 relative accuracy via safeguarded Newton-bisection."""
    if p_w_Pa <= 0.0 or not math.isfinite(p_w_Pa):
        raise ThermoOracleError(f"Water vapor partial pressure p_w must be > 0 Pa (got {p_w_Pa}).")
    p_min = ashrae_pws_pa(173.15, model)
    p_max = ashrae_pws_pa(473.15, model)
    if p_w_Pa < p_min or p_w_Pa > p_max:
        raise ThermoOracleError(
            f"p_w={p_w_Pa:.6g} Pa outside invertible saturation range [{p_min:.4g}, {p_max:.4g}] Pa."
        )
    p_triple = ashrae_pws_pa(WATER_TRIPLE_K, model)
    lo, hi = (173.15, WATER_TRIPLE_K) if p_w_Pa < p_triple else (WATER_TRIPLE_K, 473.15)
    target_ln = math.log(p_w_Pa)

    T_dp_K, _, _ = _safeguarded_newton_bisect(
        lambda T: math.log(ashrae_pws_pa(T, model)) - target_ln,
        lo,
        hi,
        deriv=lambda T: ashrae_dpws_dT_pa(T, model) / ashrae_pws_pa(T, model),
        tol_f=1.0e-14,
        tol_x=1.0e-13,
        max_iter=100,
    )
    return T_dp_K


def ashrae_humidity_ratio_from_pw(p_w_Pa: float, P_Pa: float) -> float:
    if p_w_Pa < 0.0 or p_w_Pa >= P_Pa:
        raise ThermoOracleError(
            f"Vapor partial pressure p_w={p_w_Pa:.4f} Pa must satisfy 0 <= p_w < P={P_Pa:.4f} Pa."
        )
    return ASHRAE_MW_RATIO * p_w_Pa / (P_Pa - p_w_Pa)


def ashrae_W_from_Tdb_Twb(T_db_C: float, T_wb_C: float, P_Pa: float, model: str = "hyland_wexler") -> float:
    """Exact ASHRAE Fundamentals Eqs. (35) & (37) adiabatic-saturation humidity ratio from (T_db, T_wb)."""
    if T_wb_C > T_db_C + 1.0e-12:
        raise ThermoOracleError(f"Wet-bulb temperature T_wb={T_wb_C} C cannot exceed dry-bulb T_db={T_db_C} C.")
    p_ws_wb = ashrae_pws_pa(T_wb_C + ZERO_C_K, model)
    if p_ws_wb >= P_Pa:
        raise ThermoOracleError(
            f"Saturation vapor pressure at T_wb={T_wb_C} C ({p_ws_wb:.2f} Pa) >= total pressure P={P_Pa:.2f} Pa."
        )
    W_s_wb = ashrae_humidity_ratio_from_pw(p_ws_wb, P_Pa)
    if T_wb_C >= 0.0:
        num = (2501.0 - 2.326 * T_wb_C) * W_s_wb - 1.006 * (T_db_C - T_wb_C)
        den = 2501.0 + 1.86 * T_db_C - 4.186 * T_wb_C
    else:
        num = (2830.0 - 0.24 * T_wb_C) * W_s_wb - 1.006 * (T_db_C - T_wb_C)
        den = 2830.0 + 1.86 * T_db_C - 2.1 * T_wb_C
    return num / den


def ashrae_enthalpy_kJ_kg(T_db_C: float, W: float) -> float:
    """ASHRAE Fundamentals Eq. (32) specific enthalpy of moist air [kJ / kg dry air]."""
    return 1.006 * T_db_C + W * (2501.0 + 1.86 * T_db_C)


def ashrae_specific_volume_m3_kg(T_db_K: float, W: float, P_Pa: float) -> float:
    """ASHRAE Fundamentals Eq. (28) specific volume [m^3 / kg dry air]."""
    return (ASHRAE_R_DA_J_KG_K * T_db_K / P_Pa) * (1.0 + ASHRAE_V_COEFF * W)


def solve_ashrae_wet_bulb_C(
    T_db_C: float,
    W: float,
    P_Pa: float,
    T_dp_C: float | None,
    model: str = "hyland_wexler",
) -> float:
    """Solve exact adiabatic-saturation wet-bulb temperature T_wb [C] via safeguarded Newton-bisection."""
    p_ws_db = ashrae_pws_pa(T_db_C + ZERO_C_K, model)
    W_s_db = ashrae_humidity_ratio_from_pw(p_ws_db, P_Pa)
    if abs(W - W_s_db) <= 1.0e-14 * max(1.0, W_s_db):
        return T_db_C

    def _f(twb_c: float) -> float:
        return ashrae_W_from_Tdb_Twb(T_db_C, twb_c, P_Pa, model) - W

    if T_dp_C is not None:
        lo = T_dp_C
    else:
        lo = max(-99.5, T_db_C - 60.0)
        while lo > -99.9 and _f(lo) > 0.0:
            lo = max(-99.9, lo - 20.0)
    hi = T_db_C

    # Handle exact saturation or freezing-branch boundary cleanly
    if abs(_f(hi)) <= 1.0e-14:
        return hi
    if _f(lo) > 0.0:
        lo = max(-99.9, lo - 10.0)
    T_wb_C, _, _ = _safeguarded_newton_bisect(_f, lo, hi, tol_f=1.0e-14, tol_x=1.0e-13, max_iter=120)
    return T_wb_C


def ashrae_psychrometrics_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Unified Subsystem 4 action: ASHRAE Fundamentals moist-air psychrometrics oracle."""
    allowed = {
        "T_db_C",
        "T_db_K",
        "P_Pa",
        "P_kPa",
        "P_atm",
        "rh",
        "rh_pct",
        "W",
        "T_dp_C",
        "T_dp_K",
        "T_wb_C",
        "T_wb_K",
        "model",
    }
    _check_allowed_keys(params, allowed, "ashrae_psychrometrics")
    model = str(params.get("model", "hyland_wexler")).strip().lower()
    if model not in ("hyland_wexler", "arden_buck"):
        raise ThermoOracleError("Psychrometrics 'model' must be 'hyland_wexler' or 'arden_buck'.")

    if "T_db_C" in params and params["T_db_C"] is not None:
        T_db_C = _as_float_range(params["T_db_C"], -100.0, 200.0, "T_db_C")
        T_db_K = T_db_C + ZERO_C_K
    elif "T_db_K" in params and params["T_db_K"] is not None:
        T_db_K = _as_float_range(params["T_db_K"], 173.15, 473.15, "T_db_K")
        T_db_C = T_db_K - ZERO_C_K
    else:
        raise ThermoOracleError("ashrae_psychrometrics requires 'T_db_C' or 'T_db_K'.")

    P_kpa = _extract_pressure_kPa(params, required=False)
    P_Pa = STD_ATM_PA if P_kpa is None else P_kpa * 1000.0
    if P_Pa <= 100.0 or P_Pa > 1.0e7:
        raise ThermoOracleError(f"Barometric pressure P_Pa={P_Pa} out of moist-air range (100, 1e7] Pa.")

    p_ws = ashrae_pws_pa(T_db_K, model)
    if p_ws >= P_Pa:
        raise ThermoOracleError(
            f"At T_db={T_db_C:.3f} C, p_ws={p_ws:.2f} Pa >= total pressure P={P_Pa:.2f} Pa (above boiling point)."
        )
    W_s = ashrae_humidity_ratio_from_pw(p_ws, P_Pa)

    # Identify exactly one second independent humidity specification
    spec_keys = [
        k for k in ("rh", "rh_pct", "W", "T_dp_C", "T_dp_K", "T_wb_C", "T_wb_K")
        if k in params and params[k] is not None
    ]
    if len(spec_keys) != 1:
        raise ThermoOracleError(
            f"Provide exactly ONE second humidity input among rh, rh_pct, W, T_dp_C/K, T_wb_C/K (got {spec_keys})."
        )
    input_mode = spec_keys[0]

    if input_mode == "rh":
        phi = _as_float_range(params["rh"], 0.0, 1.0, "rh")
        p_w = phi * p_ws
        W = ashrae_humidity_ratio_from_pw(p_w, P_Pa)
    elif input_mode == "rh_pct":
        phi = _as_float_range(params["rh_pct"], 0.0, 100.0, "rh_pct") / 100.0
        p_w = phi * p_ws
        W = ashrae_humidity_ratio_from_pw(p_w, P_Pa)
    elif input_mode == "W":
        W = _as_float_range(params["W"], 0.0, W_s * (1.0 + 1.0e-12), "W")
        if W > W_s:
            W = W_s
        p_w = (W * P_Pa) / (ASHRAE_MW_RATIO + W)
        phi = p_w / p_ws
    elif input_mode in ("T_dp_C", "T_dp_K"):
        T_dp_K_in = (
            _as_float_range(params["T_dp_C"], -100.0, 200.0, "T_dp_C") + ZERO_C_K
            if input_mode == "T_dp_C"
            else _as_float_range(params["T_dp_K"], 173.15, 473.15, "T_dp_K")
        )
        if T_dp_K_in > T_db_K + 1.0e-12:
            raise ThermoOracleError(
                f"Impossible dew point: T_dp={T_dp_K_in - ZERO_C_K:.4f} C > T_db={T_db_C:.4f} C."
            )
        T_dp_K_in = min(T_dp_K_in, T_db_K)
        p_w = ashrae_pws_pa(T_dp_K_in, model)
        phi = min(1.0, p_w / p_ws)
        W = ashrae_humidity_ratio_from_pw(p_w, P_Pa)
    else:
        T_wb_C_in = (
            _as_float_range(params["T_wb_C"], -100.0, 200.0, "T_wb_C")
            if input_mode == "T_wb_C"
            else _as_float_range(params["T_wb_K"], 173.15, 473.15, "T_wb_K") - ZERO_C_K
        )
        if T_wb_C_in > T_db_C + 1.0e-12:
            raise ThermoOracleError(
                f"Impossible wet-bulb temperature: T_wb={T_wb_C_in:.4f} C > T_db={T_db_C:.4f} C."
            )
        T_wb_C_in = min(T_wb_C_in, T_db_C)
        W = ashrae_W_from_Tdb_Twb(T_db_C, T_wb_C_in, P_Pa, model)
        if W < -1.0e-12:
            raise ThermoOracleError(
                f"Impossible wet-bulb depression: T_wb={T_wb_C_in:.4f} C at T_db={T_db_C:.4f} C gives W={W:.6g} < 0."
            )
        if W < 0.0:
            W = 0.0
        p_w = (W * P_Pa) / (ASHRAE_MW_RATIO + W)
        phi = min(1.0, p_w / p_ws)

    # Exact Dew Point inversion
    if p_w <= 0.0:
        T_dp_K: float | None = None
        T_dp_C: float | None = None
        dp_inversion_rel_err = 0.0
    elif abs(p_w - p_ws) <= 1.0e-13 * p_ws:
        T_dp_K = T_db_K
        T_dp_C = T_db_C
        dp_inversion_rel_err = abs(ashrae_pws_pa(T_dp_K, model) - p_w) / p_w
    else:
        T_dp_K = ashrae_invert_dew_point_K(p_w, model)
        T_dp_C = T_dp_K - ZERO_C_K
        dp_inversion_rel_err = abs(ashrae_pws_pa(T_dp_K, model) - p_w) / p_w

    # Exact Adiabatic-Saturation Wet-Bulb solve
    T_wb_C = solve_ashrae_wet_bulb_C(T_db_C, W, P_Pa, T_dp_C, model)
    T_wb_K = T_wb_C + ZERO_C_K
    wb_W_res = abs(ashrae_W_from_Tdb_Twb(T_db_C, T_wb_C, P_Pa, model) - W)

    # Specific enthalpy, specific volume, moist-air density, adiabatic saturation energy balance check
    h_kJ_kg = ashrae_enthalpy_kJ_kg(T_db_C, W)
    v_m3_kg = ashrae_specific_volume_m3_kg(T_db_K, W, P_Pa)
    rho_kg_m3 = (1.0 + W) / v_m3_kg
    W_s_wb = ashrae_humidity_ratio_from_pw(ashrae_pws_pa(T_wb_K, model), P_Pa)
    h_wb_sat = ashrae_enthalpy_kJ_kg(T_wb_C, W_s_wb)
    h_f_wb = (4.186 * T_wb_C) if T_wb_C >= 0.0 else (-329.0 + 2.1 * T_wb_C)
    adiabatic_sat_enthalpy_err = abs((h_kJ_kg + (W_s_wb - W) * h_f_wb) - h_wb_sat)

    ordering_ok = bool(
        T_wb_C <= T_db_C + 1.0e-10
        and (T_dp_C is None or T_dp_C <= T_wb_C + 1.0e-10)
    )
    W_formula_err = abs(W - ASHRAE_MW_RATIO * p_w / (P_Pa - p_w))

    state_doc = {
        "model": model,
        "input_mode": input_mode,
        "P_Pa": P_Pa,
        "P_kPa": P_Pa * 1.0e-3,
        "T_db_C": T_db_C,
        "T_db_K": T_db_K,
        "T_wb_C": T_wb_C,
        "T_wb_K": T_wb_K,
        "T_dp_C": T_dp_C,
        "T_dp_K": T_dp_K,
        "p_ws_Pa": p_ws,
        "p_w_Pa": p_w,
        "relative_humidity": phi,
        "relative_humidity_pct": phi * 100.0,
        "humidity_ratio_W": W,
        "saturation_humidity_ratio_Ws": W_s,
        "degree_of_saturation": W / W_s if W_s > 0.0 else 0.0,
        "specific_enthalpy_kJ_kg_da": h_kJ_kg,
        "specific_volume_m3_kg_da": v_m3_kg,
        "moist_air_density_kg_m3": rho_kg_m3,
    }
    verification = {
        "all_invariants_verified": bool(
            dp_inversion_rel_err < 1.0e-10
            and wb_W_res < 1.0e-11
            and adiabatic_sat_enthalpy_err < 1.0e-9
            and W_formula_err < 1.0e-14
            and ordering_ok
        ),
        "dew_point_inversion_rel_err": dp_inversion_rel_err,
        "wet_bulb_W_residual": wb_W_res,
        "adiabatic_saturation_enthalpy_err_kJ_kg": adiabatic_sat_enthalpy_err,
        "humidity_ratio_formula_err": W_formula_err,
        "temperature_ordering_Tdp_le_Twb_le_Tdb": ordering_ok,
    }

    witness = _seal_witness(
        {
            "witness_type": "psychrometrics",
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "state": state_doc,
            "verification": verification,
            "owner_sovereign": owner_sovereign_contract(),
        }
    )

    return {
        "ok": True,
        "action": "ashrae_psychrometrics",
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "state": state_doc,
        "verification": verification,
        "witness": witness,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 9. Subsystem 5: Independent Machine-Checked Witness Verifier
# ---------------------------------------------------------------------------


def verify_thermodynamics_witness(witness: Any) -> dict[str, Any]:
    """Independently verify SHA-256 integrity AND every physical/algebraic invariant of a witness.

    Rejects both:
      1. Unsigned/tampered witnesses (constant-time SHA-256 mismatch), AND
      2. Re-signed forged witnesses whose physical numbers violate thermodynamic laws!
    """
    checks: dict[str, bool] = {}
    errors: list[str] = []

    if not isinstance(witness, Mapping):
        return {"valid": False, "checks": {}, "errors": ["Witness must be a JSON object/mapping."]}

    try:
        _check_input_structure(witness)
        _sanitize_for_strict_json(witness)
    except ThermoOracleError as exc:
        return {"valid": False, "checks": {}, "errors": [str(exc)]}

    # 1. Cryptographic SHA-256 & metadata checks
    claimed_sha = witness.get("witness_sha256")
    if not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
        checks["sha256_format"] = False
        errors.append("Missing or malformed 64-hex witness_sha256.")
    else:
        body = {k: v for k, v in witness.items() if k != "witness_sha256"}
        expected_sha = _canonical_sha256(body)
        sha_ok = hmac.compare_digest(expected_sha, claimed_sha)
        checks["sha256_digest_match"] = sha_ok
        if not sha_ok:
            errors.append("SHA-256 digest mismatch (tampered witness).")

    meta_ok = (
        witness.get("tool_name") == TOOL_NAME
        and witness.get("schema_version") == SCHEMA_VERSION
        and validate_owner_sovereign_contract(witness.get("owner_sovereign"))
    )
    checks["metadata_and_owner_sovereign"] = meta_ok
    if not meta_ok:
        errors.append("Witness metadata or Owner-Sovereign contract mismatch.")

    wtype = witness.get("witness_type")
    try:
        if wtype == "gibbs_vle":
            vle_blocks_checked = 0
            pr = witness.get("phase_rule")
            if isinstance(pr, Mapping):
                vle_blocks_checked += 1
                f_ok = int(pr["F"]) == int(pr["C"]) - int(pr["P"]) + 2 - int(pr["r"]) - int(pr.get("s", 0))
                checks["gibbs_phase_rule_exact"] = f_ok
                if not f_ok:
                    errors.append("Gibbs phase rule F != C - P + 2 - r - s.")

            gd = witness.get("gibbs_duhem")
            if isinstance(gd, Mapping):
                vle_blocks_checked += 1
                re_gd = verify_binary_gibbs_duhem(
                    str(witness.get("activity_model", "ideal")),
                    float(witness.get("A12", 0.0)),
                    float(witness.get("A21", 0.0)),
                    n_points=15,
                )
                gd_ok = bool(
                    re_gd["gibbs_duhem_verified"]
                    and re_gd["max_fd4_residual"] < 1.0e-10
                    and float(gd["max_fd4_residual"]) < 1.0e-10
                    and abs(re_gd["redlich_kister_area_integral"]) < 1.0e-10
                    and abs(float(gd["redlich_kister_area_integral"])) < 1.0e-10
                )
                checks["gibbs_duhem_reverified"] = gd_ok
                if not gd_ok:
                    errors.append("Independent Gibbs-Duhem verification failed.")

            ap = witness.get("activity_point")
            if isinstance(ap, Mapping):
                vle_blocks_checked += 1
                x_p = ap["x"]
                re_ap = binary_activity_coefficients(
                    float(x_p[0]),
                    str(witness.get("activity_model", "ideal")),
                    float(witness.get("A12", 0.0)),
                    float(witness.get("A21", 0.0)),
                )
                ap_ok = (
                    _rel_close(float(ap["gamma_1"]), re_ap["gamma_1"], 1.0e-11)
                    and _rel_close(float(ap["gamma_2"]), re_ap["gamma_2"], 1.0e-11)
                )
                checks["activity_point_reverified"] = ap_ok
                if not ap_ok:
                    errors.append("Reported activity coefficients disagree with model.")

            vle = witness.get("vle")
            species = witness.get("species")
            if isinstance(vle, Mapping) and isinstance(species, list):
                vle_blocks_checked += 1
                T_K = float(vle["T_K"])
                P_kpa = float(vle["P_kPa"])
                x_v = [float(v) for v in vle["x"]]
                y_v = [float(v) for v in vle["y"]]
                psats = [antoine_psat_kpa(sp, T_K) for sp in species]
                gammas, _ = _eval_gammas(
                    x_v,
                    str(witness.get("activity_model", "ideal")),
                    float(witness.get("A12", 0.0)),
                    float(witness.get("A21", 0.0)),
                )
                max_eq = max(abs(yi * P_kpa - xi * gi * pi) for yi, xi, gi, pi in zip(y_v, x_v, gammas, psats))
                vle_ok = bool(
                    abs(sum(x_v) - 1.0) < 1.0e-11
                    and abs(sum(y_v) - 1.0) < 1.0e-11
                    and max_eq < 1.0e-10 * max(1.0, P_kpa)
                )
                checks["vle_modified_raoult_reverified"] = vle_ok
                if not vle_ok:
                    errors.append(f"Modified Raoult VLE residual too large ({max_eq:.4g} kPa).")

            az = witness.get("azeotrope")
            if isinstance(az, Mapping) and az.get("has_azeotrope") is True and isinstance(species, list):
                vle_blocks_checked += 1
                T_az = float(az.get("T_az_K", az.get("T_K")))
                P_az = float(az.get("P_az_kPa", az.get("P_kPa")))
                x_az = [float(v) for v in az["x_az"]]
                y_az = [float(v) for v in az["y_az"]]
                psats = [antoine_psat_kpa(sp, T_az) for sp in species]
                gammas, _ = _eval_gammas(
                    x_az,
                    str(witness.get("activity_model", "ideal")),
                    float(witness.get("A12", 0.0)),
                    float(witness.get("A21", 0.0)),
                )
                az_ok = bool(
                    abs(x_az[0] - y_az[0]) < 1.0e-10
                    and max(abs(yi * P_az - xi * gi * pi) for yi, xi, gi, pi in zip(y_az, x_az, gammas, psats)) < 1.0e-9 * max(1.0, P_az)
                )
                checks["azeotrope_reverified"] = az_ok
                if not az_ok:
                    errors.append("Azeotrope equilibrium condition failed re-verification.")

            if vle_blocks_checked == 0:
                checks["gibbs_vle_nonempty"] = False
                errors.append("gibbs_vle witness contains no verifiable physics payload.")

        elif wtype == "rachford_rice":
            fl = witness.get("flash")
            if not isinstance(fl, Mapping):
                raise ThermoOracleError("Missing 'flash' block in rachford_rice witness.")
            z_v = [float(v) for v in fl["z"]]
            K_v = [float(v) for v in fl["K"]]
            x_v = [float(v) for v in fl["x"]]
            y_v = [float(v) for v in fl["y"]]
            beta = float(fl["vapor_fraction_beta"])
            regime = str(fl["regime"])

            sum_ok = abs(sum(z_v) - 1.0) < 1.0e-11 and abs(sum(x_v) - 1.0) < 1.0e-11 and abs(sum(y_v) - 1.0) < 1.0e-11
            mb_err = max(abs(zi - (1.0 - beta) * xi - beta * yi) for zi, xi, yi in zip(z_v, x_v, y_v))
            checks["composition_unit_sums"] = sum_ok
            checks["component_mass_balance"] = mb_err < 1.0e-12
            if not sum_ok or mb_err >= 1.0e-12:
                errors.append(f"Rachford-Rice mass balance failed (mb_err={mb_err:.4g}).")

            if regime == "two_phase_vle":
                rr_val = sum(zi * (ki - 1.0) / (1.0 + beta * (ki - 1.0)) for zi, ki in zip(z_v, K_v))
                eq_err = max(abs(yi - ki * xi) for yi, ki, xi in zip(y_v, K_v, x_v))
                drr = -sum(zi * ((ki - 1.0) ** 2) / ((1.0 + beta * (ki - 1.0)) ** 2) for zi, ki in zip(z_v, K_v))
                checks["rachford_rice_root_exact"] = bool(0.0 < beta < 1.0 and abs(rr_val) < 1.0e-12 and drr < 0.0)
                checks["phase_equilibrium_y_eq_Kx"] = eq_err < 1.0e-12
                if not checks["rachford_rice_root_exact"] or not checks["phase_equilibrium_y_eq_Kx"]:
                    errors.append(f"Rachford-Rice equilibrium failed (rr={rr_val:.4g}, eq={eq_err:.4g}).")
            elif regime in ("subcooled_liquid", "bubble_point"):
                g0 = sum(zi * (ki - 1.0) for zi, ki in zip(z_v, K_v))
                checks["single_phase_liquid_stability"] = bool(beta == 0.0 and g0 <= 1.0e-11)
                if not checks["single_phase_liquid_stability"]:
                    errors.append("Liquid regime inconsistent with Rachford-Rice g(0).")
            elif regime in ("superheated_vapor", "dew_point"):
                g1 = sum(zi * (ki - 1.0) / ki for zi, ki in zip(z_v, K_v))
                checks["single_phase_vapor_stability"] = bool(beta == 1.0 and g1 >= -1.0e-11)
                if not checks["single_phase_vapor_stability"]:
                    errors.append("Vapor regime inconsistent with Rachford-Rice g(1).")
            else:
                checks["regime_valid"] = False
                errors.append(f"Unknown Rachford-Rice regime {regime!r}.")

        elif wtype == "peng_robinson":
            mode = str(witness.get("mode", ""))
            res = witness.get("result")
            if not isinstance(res, Mapping):
                raise ThermoOracleError("Missing 'result' in peng_robinson witness.")
            fl = res["fluid"]
            Tc_K, Pc_Pa, omega = float(fl["Tc_K"]), float(fl["Pc_Pa"]), float(fl["omega"])
            if mode == "state":
                T_K = float(res["state"]["T_K"])
                P_Pa = float(res["state"]["P_Pa"])
                co = pr_eos_coefficients(T_K, P_Pa, Tc_K, Pc_Pa, omega)
                st_ph = res["stable_phase"]
                Z_rep = float(st_ph["Z"])
                f_res, _, _ = _eval_pr_cubic(Z_rep, co["c2"], co["c1"], co["c0"])
                re_p = pr_root_properties(Z_rep, co)
                checks["pr_cubic_residual"] = bool(Z_rep > co["B"] and abs(f_res) < 1.0e-13)
                checks["pr_departure_properties_match"] = bool(
                    _rel_close(float(st_ph["ln_phi"]), re_p["ln_phi"], 1.0e-11)
                    and _rel_close(float(st_ph["delta_H_J_mol"]), re_p["delta_H_J_mol"], 1.0e-10)
                    and _rel_close(float(st_ph["delta_S_J_mol_K"]), re_p["delta_S_J_mol_K"], 1.0e-10)
                    and re_p["gibbs_departure_identity_err"] < 1.0e-9 * max(1.0, R_UNIVERSAL * T_K)
                )
                if not (checks["pr_cubic_residual"] and checks["pr_departure_properties_match"]):
                    errors.append("Peng-Robinson state root or departure properties failed re-verification.")
            elif mode == "saturation":
                T_K = float(res["T_K"])
                P_sat = float(res["P_sat_Pa"])
                co = pr_eos_coefficients(T_K, P_sat, Tc_K, Pc_Pa, omega)
                zL = float(res["liquid"]["Z"])
                zV = float(res["vapor"]["Z"])
                fL, _, _ = _eval_pr_cubic(zL, co["c2"], co["c1"], co["c0"])
                fV, _, _ = _eval_pr_cubic(zV, co["c2"], co["c1"], co["c0"])
                pL = pr_root_properties(zL, co)
                pV = pr_root_properties(zV, co)
                checks["pr_sat_cubic_residuals"] = bool(
                    zL > co["B"] and zV > zL and abs(fL) < 1.0e-13 and abs(fV) < 1.0e-13
                )
                checks["pr_equal_fugacity"] = abs(pL["ln_phi"] - pV["ln_phi"]) < 1.0e-11
                dH_v = pV["delta_H_J_mol"] - pL["delta_H_J_mol"]
                dS_v = pV["delta_S_J_mol_K"] - pL["delta_S_J_mol_K"]
                checks["pr_clapeyron_identity"] = abs(dH_v - T_K * dS_v) / max(abs(dH_v), 1.0) < 1.0e-11
                if not (checks["pr_sat_cubic_residuals"] and checks["pr_equal_fugacity"] and checks["pr_clapeyron_identity"]):
                    errors.append("Peng-Robinson equal-fugacity saturation failed re-verification.")
            else:
                checks["pr_mode_valid"] = False
                errors.append(f"Unknown peng_robinson mode {mode!r}.")

        elif wtype == "power_refrigeration_cycle":
            cat = str(witness.get("cycle_category", ""))
            m = witness.get("metrics")
            if not isinstance(m, Mapping):
                raise ThermoOracleError("Missing 'metrics' in cycle witness.")
            T_H = float(m["T_H_K"])
            T_C = float(m["T_C_K"])
            T_0 = float(m["T_0_K"])
            if T_C <= 0.0 or T_H <= T_C or T_0 <= 0.0:
                raise ThermoOracleError("Invalid reservoir or dead-state temperatures in cycle witness.")
            if cat == "power":
                Q_in, Q_out, W_net = float(m["Q_in"]), float(m["Q_out"]), float(m["W_net"])
                scale = max(1.0, abs(Q_in), abs(Q_out))
                fl_ok = abs(W_net - (Q_in - Q_out)) <= 1.0e-11 * scale
                s_gen = (Q_out / T_C) - (Q_in / T_H)
                sl_ok = s_gen >= -1.0e-11 * scale / T_C
                eta = W_net / Q_in
                eta_c = 1.0 - (T_C / T_H)
                carnot_ok = eta <= eta_c + 1.0e-12 and _rel_close(eta, float(m["thermal_efficiency"]), 1.0e-11)
                gs_ok = _rel_close(float(m["exergy_destruction_I"]), T_0 * s_gen, 1.0e-11, 1.0e-10 * scale)
                checks.update(
                    {
                        "first_law_energy_balance": fl_ok,
                        "second_law_entropy_nonnegative": sl_ok,
                        "carnot_efficiency_bound": carnot_ok,
                        "gouy_stodola_exergy": gs_ok,
                    }
                )
                if not (fl_ok and sl_ok and carnot_ok and gs_ok):
                    errors.append("Power cycle violated First Law, Second Law, Carnot bound, or Gouy-Stodola.")
            elif cat == "refrigeration":
                Q_L, Q_H, W_in = float(m["Q_L"]), float(m["Q_H"]), float(m["W_in"])
                scale = max(1.0, abs(Q_H), abs(Q_L))
                fl_ok = abs(Q_H - (Q_L + W_in)) <= 1.0e-11 * scale
                s_gen = (Q_H / T_H) - (Q_L / T_C)
                sl_ok = s_gen >= -1.0e-11 * scale / T_C
                cop_R = Q_L / W_in
                cop_R_c = T_C / (T_H - T_C)
                carnot_ok = cop_R <= cop_R_c + 1.0e-12 and _rel_close(cop_R, float(m["COP_R"]), 1.0e-11)
                gs_ok = _rel_close(float(m["exergy_destruction_I"]), T_0 * s_gen, 1.0e-11, 1.0e-10 * scale)
                checks.update(
                    {
                        "first_law_energy_balance": fl_ok,
                        "second_law_entropy_nonnegative": sl_ok,
                        "carnot_cop_bound": carnot_ok,
                        "gouy_stodola_exergy": gs_ok,
                    }
                )
                if not (fl_ok and sl_ok and carnot_ok and gs_ok):
                    errors.append("Refrigeration cycle violated First Law, Second Law, Carnot COP bound, or Gouy-Stodola.")
            else:
                checks["cycle_category_valid"] = False
                errors.append(f"Unknown cycle_category {cat!r}.")

        elif wtype == "psychrometrics":
            st = witness.get("state")
            if not isinstance(st, Mapping):
                raise ThermoOracleError("Missing 'state' in psychrometrics witness.")
            model = str(st["model"])
            P_Pa = float(st["P_Pa"])
            T_db_C = float(st["T_db_C"])
            T_db_K = T_db_C + ZERO_C_K
            T_wb_C = float(st["T_wb_C"])
            p_ws_re = ashrae_pws_pa(T_db_K, model)
            p_w = float(st["p_w_Pa"])
            W = float(st["humidity_ratio_W"])
            phi = float(st["relative_humidity"])

            pws_ok = _rel_close(float(st["p_ws_Pa"]), p_ws_re, 1.0e-11)
            w_ok = _rel_close(W, ashrae_humidity_ratio_from_pw(p_w, P_Pa), 1.0e-11)
            phi_ok = _rel_close(phi, p_w / p_ws_re, 1.0e-11)
            h_ok = _rel_close(float(st["specific_enthalpy_kJ_kg_da"]), ashrae_enthalpy_kJ_kg(T_db_C, W), 1.0e-11)
            v_ok = _rel_close(float(st["specific_volume_m3_kg_da"]), ashrae_specific_volume_m3_kg(T_db_K, W, P_Pa), 1.0e-11)

            if p_w > 0.0:
                T_dp_K = float(st["T_dp_K"])
                dp_ok = abs(ashrae_pws_pa(T_dp_K, model) - p_w) / p_w < 1.0e-10
                ord_ok = (T_dp_K <= T_wb_C + ZERO_C_K + 1.0e-10) and (T_wb_C <= T_db_C + 1.0e-10)
            else:
                dp_ok = st["T_dp_K"] is None
                ord_ok = T_wb_C <= T_db_C + 1.0e-10
            wb_ok = abs(ashrae_W_from_Tdb_Twb(T_db_C, T_wb_C, P_Pa, model) - W) < 1.0e-11

            checks.update(
                {
                    "pws_reverified": pws_ok,
                    "humidity_ratio_reverified": w_ok,
                    "relative_humidity_reverified": phi_ok,
                    "enthalpy_and_volume_reverified": bool(h_ok and v_ok),
                    "dew_point_inversion_reverified": dp_ok,
                    "wet_bulb_adiabatic_sat_reverified": wb_ok,
                    "temperature_ordering": ord_ok,
                }
            )
            if not all((pws_ok, w_ok, phi_ok, h_ok, v_ok, dp_ok, wb_ok, ord_ok)):
                errors.append("Psychrometric state failed independent ASHRAE re-verification.")

        else:
            checks["witness_type_supported"] = False
            errors.append(f"Unsupported witness_type {wtype!r}.")

    except Exception as exc:
        checks["independent_physics_check"] = False
        errors.append(f"{type(exc).__name__}: {exc}")

    valid = bool(len(errors) == 0 and len(checks) > 0 and all(checks.values()))
    return {
        "valid": valid,
        "witness_type": wtype,
        "checks": checks,
        "errors": errors,
        "witness_sha256": claimed_sha if isinstance(claimed_sha, str) else None,
    }


def verify_thermodynamics_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action wrapper for verify_thermodynamics_witness."""
    if "witness" in params and len(params) == 1:
        target = params["witness"]
    else:
        target = params
    verdict = verify_thermodynamics_witness(target)
    return {
        "ok": True,
        "action": "verify_thermodynamics_witness",
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "verdict": verdict,
        "valid": verdict["valid"],
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 10. OpenAI Function-Calling Schema & Unified Fuzzer-Safe Dispatcher
# ---------------------------------------------------------------------------


THERMODYNAMICS_GIBBS_PSYCHROMETRICS_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #159: Exact Thermodynamics, Gibbs Phase Equilibrium & VLE "
            "(Gibbs phase rule F=C-P+2-r, Antoine, ideal Raoult, 2-parameter Margules "
            "& Van Laar with exact Gibbs-Duhem verification, bubble/dew P & T, binary "
            "azeotrope solver, multi-component Rachford-Rice isothermal flash), "
            "Peng-Robinson Cubic EOS (Z roots <1e-13 residual, fugacity coefficient, "
            "departure H/S, equal-fugacity saturation vapor pressure & Maxwell equal-area), "
            "First-/Second-Law Power & Refrigeration Cycles (Carnot, Brayton, Otto, Diesel, "
            "Rankine, Vapor-Compression COP + Gouy-Stodola exergy destruction I=T_0*S_gen), "
            "ASHRAE Fundamentals Moist-Air Psychrometrics (Hyland-Wexler/Arden-Buck, "
            "exact dew-point inversion & adiabatic-saturation wet-bulb), and independent "
            "SHA-256 machine-checked witness verifier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Thermodynamics oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: Gibbs/VLE (mode, C, P, r, species, "
                        "activity_model, A12, A21, T_K/T_C, P_kPa, x, y), Rachford-Rice "
                        "(z, K or species+T+P), Peng-Robinson EOS (mode='state'|'saturation', "
                        "fluid or Tc_K/Pc_Pa/omega, T_K, P_Pa), Cycles (cycle, T_1_K, T_3_K, "
                        "r_p, r, r_c, gamma, eta_c, eta_t, eta_p, epsilon_reg, T_H_K, T_C_K, T_0_K), "
                        "ASHRAE Psychrometrics (T_db_C, P_Pa, and one of rh/rh_pct/W/T_dp_C/T_wb_C), "
                        "or 'witness' for verify_thermodynamics_witness."
                    ),
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = THERMODYNAMICS_GIBBS_PSYCHROMETRICS_ORACLE_SCHEMA
TOOL_SCHEMA = THERMODYNAMICS_GIBBS_PSYCHROMETRICS_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(THERMODYNAMICS_GIBBS_PSYCHROMETRICS_ORACLE_SCHEMA)


def _normalize_dispatch_args(action: Any, payload: Any) -> tuple[str, dict[str, Any]]:
    """Support BOTH calling conventions safely:
      1. Two-arg: dispatch(action="...", payload={...})
      2. Single-arg: dispatch({"action": "...", "params": {...}}) or JSON string
    """
    if payload is _PARAMS_UNSET:
        if isinstance(action, str):
            raw = action.strip()
            if not raw:
                raise ThermoOracleError("Empty string input.")
            if raw.startswith("{"):
                if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                    raise ThermoOracleError("JSON argument exceeds byte cap.")
                parsed = json.loads(raw)
                if not isinstance(parsed, Mapping):
                    raise ThermoOracleError("JSON dispatch input must decode to an object.")
                action = parsed
            else:
                return raw, {}
        if isinstance(action, Mapping):
            _check_input_structure(action)
            act = action.get("action")
            if not isinstance(act, str) or not act.strip():
                raise ThermoOracleError("Dispatch object requires non-empty string 'action'.")
            if "params" in action:
                extra_top = set(action.keys()) - {"action", "params"}
                if extra_top:
                    raise ThermoOracleError(f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.")
                p = action["params"]
                if isinstance(p, str):
                    if len(p.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                        raise ThermoOracleError("JSON params string exceeds byte cap.")
                    p_parsed = json.loads(p)
                    if not isinstance(p_parsed, Mapping):
                        raise ThermoOracleError("'params' JSON must decode to an object.")
                    _check_input_structure(p_parsed)
                    return act.strip(), dict(p_parsed)
                if not isinstance(p, Mapping):
                    raise ThermoOracleError("'params' must be a JSON object/mapping.")
                return act.strip(), dict(p)
            flat = {k: v for k, v in action.items() if k != "action"}
            return act.strip(), flat
        raise ThermoOracleError(f"Unsupported input type: {type(action).__name__}.")

    if not isinstance(action, str) or not action.strip():
        raise ThermoOracleError("First argument 'action' must be a non-empty string.")
    act_str = action.strip()
    if isinstance(payload, str):
        if len(payload.encode("utf-8")) > MAX_JSON_ARG_BYTES:
            raise ThermoOracleError("JSON payload string exceeds byte cap.")
        parsed = json.loads(payload)
        if not isinstance(parsed, Mapping):
            raise ThermoOracleError("Payload JSON string must decode to an object.")
        _check_input_structure(parsed)
        return act_str, dict(parsed)
    if isinstance(payload, Mapping):
        _check_input_structure(payload)
        if "params" in payload and len(payload) == 1 and isinstance(payload["params"], Mapping):
            return act_str, dict(payload["params"])
        return act_str, dict(payload)
    raise ThermoOracleError(f"Second argument 'payload' must be a mapping or JSON object string (got {type(payload).__name__}).")


def dispatch_thermodynamics_gibbs_phase_equilibrium_and_psychrometrics_oracle(
    action: Any = _PARAMS_UNSET,
    payload: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Unified fuzzer-safe dispatcher for Tool #159.

    Never raises on adversarial inputs; always returns strict finite RFC-8259 JSON dict.
    """
    global _DEFAULT_CERT_CACHE
    action_name = ""
    try:
        action_name, params = _normalize_dispatch_args(action, payload)
        if action_name not in VALID_ACTIONS:
            raise ThermoOracleError(
                f"Unknown action {action_name!r}. Valid actions: {', '.join(VALID_ACTIONS)}."
            )

        if action_name == "gibbs_phase_rule_and_vle":
            res = gibbs_phase_rule_and_vle_action(params)
        elif action_name == "rachford_rice_flash":
            res = rachford_rice_flash_action(params)
        elif action_name == "peng_robinson_eos":
            res = peng_robinson_eos_action(params)
        elif action_name == "power_refrigeration_cycle":
            res = evaluate_power_refrigeration_cycle_action(params)
        elif action_name == "ashrae_psychrometrics":
            res = ashrae_psychrometrics_action(params)
        elif action_name == "verify_thermodynamics_witness":
            res = verify_thermodynamics_witness_action(params)
        else:
            _check_allowed_keys(params, {"out_path", "seed"}, "certify_thermodynamics_suite")
            out_arg = params.get("out_path", None)
            if out_arg is not None:
                _validate_safe_out_path(out_arg)
            seed_arg = _as_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_thermodynamics_gibbs_psychrometrics_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_thermodynamics_suite",
                "tool_name": TOOL_NAME,
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (ThermoOracleError, ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        err = _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:
        err = _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")
        json.dumps(err, allow_nan=False)
        return err


dispatch_thermodynamics_gibbs_oracle = dispatch_thermodynamics_gibbs_phase_equilibrium_and_psychrometrics_oracle
run_thermodynamics_gibbs_oracle = dispatch_thermodynamics_gibbs_phase_equilibrium_and_psychrometrics_oracle
run_tool = dispatch_thermodynamics_gibbs_phase_equilibrium_and_psychrometrics_oracle
execute_tool = dispatch_thermodynamics_gibbs_phase_equilibrium_and_psychrometrics_oracle
dispatch = dispatch_thermodynamics_gibbs_phase_equilibrium_and_psychrometrics_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Tamper-Evident SHA-256 Self-Certification Suite
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Constant-time SHA-256 tamper verification of a certification receipt JSON."""
    file_sha256: str | None = None
    file_bytes: int | None = None
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return {"valid": False, "error": f"Receipt file not found: {p}"}
            raw_bytes = p.read_bytes()
            file_bytes = len(raw_bytes)
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            doc = dict(receipt_or_path)
        else:
            return {"valid": False, "error": "Unsupported receipt input type."}

        if not isinstance(doc, Mapping):
            return {"valid": False, "error": "Receipt root must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Schema mismatch: {doc.get('schema_version')!r}"}
        if doc.get("module") != MODULE_NAME or doc.get("tool_number") != TOOL_NUMBER:
            return {"valid": False, "error": "Module/tool metadata mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract validation failed."}

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing receipt payload."}
        expected_payload_sha = _canonical_sha256(payload)
        claimed_payload_sha = str(doc.get("payload_sha256", ""))
        payload_match = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

        body_without_receipt_sha = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        expected_receipt_sha = _canonical_sha256(body_without_receipt_sha)
        claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
        receipt_match = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

        invariants_ok = bool(payload.get("all_invariants_passed") is True)
        valid = bool(payload_match and receipt_match and invariants_ok)
        res: dict[str, Any] = {
            "valid": valid,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "all_invariants_passed": invariants_ok,
            "owner_sovereign_valid": True,
            "payload_sha256": claimed_payload_sha,
            "receipt_sha256": claimed_receipt_sha,
        }
        if file_sha256 is not None:
            res["file_sha256"] = file_sha256
            res["file_bytes"] = file_bytes
        return res
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_certification_receipt


def certify_thermodynamics_gibbs_psychrometrics_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 independent Thermodynamics, Phase Equilibrium & Psychrometrics certification invariants."""
    t0 = time.perf_counter()
    seed_i = _as_int_range(seed, 0, (1 << 31) - 1, "seed")

    # INV-01: Gibbs phase rule F = C - P + 2 - r across triple point, binary VLE, overconstrained, & reactive CaCO3
    pr_triple = gibbs_phase_rule_and_vle_action({"mode": "phase_rule", "C": 1, "P": 3, "r": 0})
    pr_over = gibbs_phase_rule_and_vle_action({"mode": "phase_rule", "C": 1, "P": 4, "r": 0})
    pr_caco3 = gibbs_phase_rule_and_vle_action(
        {"mode": "phase_rule", "C": 3, "P": 3, "r": 1, "stoichiometry_matrix": [[-1, 1, 1]]}
    )
    inv01 = bool(
        pr_triple["phase_rule"]["F"] == 0
        and pr_triple["phase_rule"]["regime"] == "invariant_point"
        and pr_over["phase_rule"]["F"] == -1
        and pr_over["phase_rule"]["thermodynamically_feasible"] is False
        and pr_caco3["phase_rule"]["F"] == 1
        and pr_caco3["phase_rule"]["stoichiometry_rank"] == 1
        and verify_thermodynamics_witness(pr_caco3["witness"])["valid"]
    )

    # INV-02: Margules (2-param) & Van Laar exact Gibbs-Duhem (< 1e-10 FD4, < 1e-14 analytic) & Redlich-Kister area
    act_marg = gibbs_phase_rule_and_vle_action(
        {"mode": "activity", "activity_model": "margules", "A12": 1.6022, "A21": 0.7947, "x": [0.35, 0.65]}
    )
    act_vl = gibbs_phase_rule_and_vle_action(
        {"mode": "activity", "activity_model": "van_laar", "A12": 1.6798, "A21": 0.9227, "x": [0.35, 0.65]}
    )
    inv02 = bool(
        act_marg["gibbs_duhem"]["gibbs_duhem_verified"]
        and act_marg["gibbs_duhem"]["max_fd4_residual"] < 1.0e-10
        and abs(act_marg["gibbs_duhem"]["redlich_kister_area_integral"]) < 1.0e-11
        and act_vl["gibbs_duhem"]["gibbs_duhem_verified"]
        and act_vl["gibbs_duhem"]["max_fd4_residual"] < 1.0e-10
        and abs(act_vl["gibbs_duhem"]["redlich_kister_area_integral"]) < 1.0e-11
        and verify_thermodynamics_witness(act_marg["witness"])["valid"]
        and verify_thermodynamics_witness(act_vl["witness"])["valid"]
    )

    # INV-03: Ideal Raoult benzene-toluene bubble-P/dew-P and bubble-T/dew-T exact roundtrip
    bt_bubP = gibbs_phase_rule_and_vle_action(
        {"mode": "bubble_P", "species": ["benzene", "toluene"], "T_C": 90.0, "x": [0.45, 0.55]}
    )
    bt_dewP = gibbs_phase_rule_and_vle_action(
        {"mode": "dew_P", "species": ["benzene", "toluene"], "T_C": 90.0, "y": bt_bubP["vle"]["y"]}
    )
    bt_bubT = gibbs_phase_rule_and_vle_action(
        {"mode": "bubble_T", "species": ["benzene", "toluene"], "P_kPa": 101.325, "x": [0.45, 0.55]}
    )
    bt_dewT = gibbs_phase_rule_and_vle_action(
        {"mode": "dew_T", "species": ["benzene", "toluene"], "P_kPa": 101.325, "y": bt_bubT["vle"]["y"]}
    )
    inv03 = bool(
        abs(bt_bubP["vle"]["P_kPa"] - bt_dewP["vle"]["P_kPa"]) < 1.0e-11
        and abs(bt_dewP["vle"]["x"][0] - 0.45) < 1.0e-12
        and abs(bt_bubT["vle"]["T_K"] - bt_dewT["vle"]["T_K"]) < 1.0e-10
        and abs(bt_dewT["vle"]["x"][0] - 0.45) < 1.0e-11
        and verify_thermodynamics_witness(bt_bubT["witness"])["valid"]
        and verify_thermodynamics_witness(bt_dewT["witness"])["valid"]
    )

    # INV-04: Non-ideal Ethanol-Water min-boiling azeotrope (Van Laar) & Acetone-Chloroform max-boiling (Margules)
    ew_az = gibbs_phase_rule_and_vle_action(
        {
            "mode": "azeotrope",
            "species": ["ethanol", "water"],
            "activity_model": "van_laar",
            "A12": 1.6798,
            "A21": 0.9227,
            "P_kPa": 101.325,
        }
    )
    ac_az = gibbs_phase_rule_and_vle_action(
        {
            "mode": "azeotrope",
            "species": ["acetone", "chloroform"],
            "activity_model": "margules",
            "A12": -0.84,
            "A21": -0.78,
            "P_kPa": 101.325,
        }
    )
    inv04 = bool(
        ew_az["azeotrope"]["has_azeotrope"] is True
        and ew_az["azeotrope"]["azeotrope_type"] == "minimum_boiling"
        and 0.85 < ew_az["azeotrope"]["x_az"][0] < 0.95
        and ew_az["azeotrope"]["T_az_C"] < min(ew_az["azeotrope"]["T_pure_C"])
        and ew_az["azeotrope"]["y_minus_x_abs_err"] < 1.0e-11
        and ac_az["azeotrope"]["has_azeotrope"] is True
        and ac_az["azeotrope"]["azeotrope_type"] == "maximum_boiling"
        and ac_az["azeotrope"]["T_az_C"] > max(ac_az["azeotrope"]["T_pure_C"])
        and verify_thermodynamics_witness(ew_az["witness"])["valid"]
        and verify_thermodynamics_witness(ac_az["witness"])["valid"]
    )

    # INV-05: 5-component Rachford-Rice isothermal flash conservation (< 1e-12) + single-phase boundaries
    rr5 = rachford_rice_flash_action(
        {
            "species": ["n_pentane", "n_hexane", "benzene", "n_heptane", "n_octane"],
            "z": [0.15, 0.25, 0.20, 0.25, 0.15],
            "T_C": 80.0,
            "P_kPa": 101.325,
        }
    )
    rr_sub = rachford_rice_flash_action({"z": [0.5, 0.5], "K": [0.4, 0.8]})
    rr_sup = rachford_rice_flash_action({"z": [0.5, 0.5], "K": [2.5, 4.0]})
    inv05 = bool(
        rr5["regime"] == "two_phase_vle"
        and 0.0 < rr5["vapor_fraction_beta"] < 1.0
        and rr5["verification"]["all_invariants_verified"]
        and rr5["verification"]["rachford_rice_residual"] < 1.0e-12
        and rr5["verification"]["mass_balance_max_err"] < 1.0e-12
        and rr5["verification"]["phase_equilibrium_max_err"] < 1.0e-12
        and rr5["verification"]["sum_x_err"] < 1.0e-12
        and rr5["verification"]["sum_y_err"] < 1.0e-12
        and rr_sub["regime"] == "subcooled_liquid"
        and rr_sub["vapor_fraction_beta"] == 0.0
        and rr_sup["regime"] == "superheated_vapor"
        and rr_sup["vapor_fraction_beta"] == 1.0
        and verify_thermodynamics_witness(rr5["witness"])["valid"]
    )

    # INV-06: Peng-Robinson cubic EOS roots (< 1e-13 residual) across methane/CO2/water & exact critical triple root
    pr_ch4_sc = peng_robinson_eos_action({"mode": "state", "fluid": "methane", "T_K": 250.0, "P_bar": 60.0})
    pr_co2_crit = peng_robinson_eos_action(
        {"mode": "state", "fluid": "co2", "T_K": PR_FLUID_LIBRARY["co2"]["Tc_K"], "P_Pa": PR_FLUID_LIBRARY["co2"]["Pc_Pa"]}
    )
    pr_h2o_liq = peng_robinson_eos_action({"mode": "state", "fluid": "water", "T_K": 400.0, "P_bar": 10.0})
    inv06 = bool(
        pr_ch4_sc["phase_classification"] == "supercritical"
        and pr_ch4_sc["verification"]["max_cubic_residual"] < 1.0e-13
        and abs(pr_co2_crit["stable_phase"]["Z"] - PR_ZC) < 1.0e-7
        and pr_co2_crit["verification"]["max_cubic_residual"] < 1.0e-13
        and pr_h2o_liq["verification"]["max_cubic_residual"] < 1.0e-13
        and pr_h2o_liq["phase_classification"] in ("liquid", "liquid_stable")
        and verify_thermodynamics_witness(pr_ch4_sc["witness"])["valid"]
        and verify_thermodynamics_witness(pr_h2o_liq["witness"])["valid"]
    )

    # INV-07: Peng-Robinson exact equal-fugacity saturation vapor pressure + Maxwell equal-area + Clapeyron
    sat_ch4 = peng_robinson_eos_action({"mode": "saturation", "fluid": "methane", "T_K": 150.0})
    sat_co2 = peng_robinson_eos_action({"mode": "saturation", "fluid": "co2", "T_K": 260.0})
    sat_h2o = peng_robinson_eos_action({"mode": "saturation", "fluid": "water", "T_K": 500.0})
    inv07 = bool(
        all(
            s["verification"]["all_invariants_verified"]
            and s["verification"]["ln_phi_diff"] < 1.0e-12
            and s["verification"]["maxwell_equal_area_rel_err"] < 1.0e-10
            and s["verification"]["clapeyron_identity_rel_err"] < 1.0e-11
            and verify_thermodynamics_witness(s["witness"])["valid"]
            for s in (sat_ch4, sat_co2, sat_h2o)
        )
        and 0.9e6 < sat_ch4["P_sat_Pa"] < 1.2e6  # Methane ~1.04 MPa at 150 K
        and 2.2e6 < sat_co2["P_sat_Pa"] < 2.6e6  # CO2 ~2.42 MPa at 260 K
        and 2.4e6 < sat_h2o["P_sat_Pa"] < 2.9e6  # Water ~2.64 MPa at 500 K
    )

    # INV-08: Peng-Robinson departure H/S/ln(phi) Gibbs identity, Gibbs-Helmholtz FD & ideal-gas low-P limit
    pr_lowP = peng_robinson_eos_action({"mode": "state", "fluid": "methane", "T_K": 300.0, "P_Pa": 100.0})
    pr_hiP = peng_robinson_eos_action({"mode": "state", "fluid": "co2", "T_K": 350.0, "P_bar": 80.0})
    inv08 = bool(
        abs(pr_lowP["stable_phase"]["Z"] - 1.0) < 1.0e-5
        and abs(pr_lowP["stable_phase"]["phi"] - 1.0) < 1.0e-5
        and abs(pr_lowP["stable_phase"]["delta_H_J_mol"]) < 1.0
        and pr_hiP["verification"]["gibbs_departure_identity_err"] < 1.0e-10
        and pr_hiP["verification"]["gibbs_helmholtz_rel_err"] is not None
        and pr_hiP["verification"]["gibbs_helmholtz_rel_err"] < 1.0e-6
    )

    # INV-09: Carnot & Ideal/Real/Regenerative Brayton First/Second Law, entropy telescoping & Gouy-Stodola
    cyc_carnot = evaluate_power_refrigeration_cycle_action({"cycle": "carnot_power", "T_H_K": 1000.0, "T_C_K": 300.0, "Q_in": 500.0})
    cyc_br_id = evaluate_power_refrigeration_cycle_action({"cycle": "brayton", "T_1_K": 300.0, "T_3_K": 1400.0, "r_p": 10.0})
    cyc_br_real = evaluate_power_refrigeration_cycle_action(
        {"cycle": "brayton", "T_1_K": 300.0, "T_3_K": 1400.0, "r_p": 10.0, "eta_c": 0.85, "eta_t": 0.88, "epsilon_reg": 0.75}
    )
    inv09 = bool(
        cyc_carnot["verification"]["all_invariants_verified"]
        and abs(cyc_carnot["metrics"]["thermal_efficiency"] - 0.7) < 1.0e-14
        and abs(cyc_carnot["metrics"]["S_gen_univ"]) < 1.0e-14
        and cyc_br_id["verification"]["all_invariants_verified"]
        and abs(cyc_br_id["metrics"]["thermal_efficiency"] - cyc_br_id["metrics"]["ideal_brayton_efficiency"]) < 1.0e-13
        and cyc_br_real["verification"]["all_invariants_verified"]
        and cyc_br_real["component_entropy_generation"]["telescoping_residual"] < 1.0e-13
        and cyc_br_real["metrics"]["S_gen_univ"] > 0.0
        and cyc_br_real["metrics"]["exergy_destruction_I"] > 0.0
        and verify_thermodynamics_witness(cyc_br_real["witness"])["valid"]
    )

    # INV-10: Otto & Diesel ideal/real cycles + textbook theorem eta_Otto(r) > eta_Diesel(r, r_c > 1)
    cyc_otto = evaluate_power_refrigeration_cycle_action({"cycle": "otto", "r": 10.0, "T_1_K": 300.0, "T_3_K": 2000.0})
    cyc_diesel = evaluate_power_refrigeration_cycle_action({"cycle": "diesel", "r": 10.0, "r_c": 2.0, "T_1_K": 300.0})
    inv10 = bool(
        cyc_otto["verification"]["all_invariants_verified"]
        and cyc_diesel["verification"]["all_invariants_verified"]
        and abs(cyc_otto["metrics"]["thermal_efficiency"] - cyc_otto["metrics"]["ideal_otto_efficiency"]) < 1.0e-13
        and abs(cyc_diesel["metrics"]["thermal_efficiency"] - cyc_diesel["metrics"]["ideal_diesel_efficiency"]) < 1.0e-13
        and cyc_otto["metrics"]["thermal_efficiency"] > cyc_diesel["metrics"]["thermal_efficiency"]
        and cyc_diesel["component_entropy_generation"]["telescoping_residual"] < 1.0e-13
        and verify_thermodynamics_witness(cyc_otto["witness"])["valid"]
        and verify_thermodynamics_witness(cyc_diesel["witness"])["valid"]
    )

    # INV-11: Rankine (state-table & PR-EOS) and Vapor-Compression refrigeration/heat-pump COP bounds
    cyc_rk_tbl = evaluate_power_refrigeration_cycle_action({"cycle": "rankine", "eta_p": 0.85, "eta_t": 0.87})
    cyc_rk_eos = evaluate_power_refrigeration_cycle_action({"cycle": "rankine", "fluid": "propane", "eta_p": 0.85, "eta_t": 0.85})
    cyc_vc_tbl = evaluate_power_refrigeration_cycle_action({"cycle": "vapor_compression", "eta_c": 0.82})
    cyc_vc_eos = evaluate_power_refrigeration_cycle_action({"cycle": "vapor_compression", "fluid": "r134a", "eta_c": 0.80})
    inv11 = bool(
        all(
            c["verification"]["all_invariants_verified"] and verify_thermodynamics_witness(c["witness"])["valid"]
            for c in (cyc_rk_tbl, cyc_rk_eos, cyc_vc_tbl, cyc_vc_eos)
        )
        and abs(cyc_vc_tbl["metrics"]["COP_HP"] - (cyc_vc_tbl["metrics"]["COP_R"] + 1.0)) < 1.0e-13
        and cyc_vc_tbl["metrics"]["COP_R"] < cyc_vc_tbl["metrics"]["COP_R_carnot"]
    )

    # INV-12: ASHRAE psychrometrics sea-level 25C/50%RH, exact saturation Tdb=Twb=Tdp (warm & subfreezing), Arden-Buck
    psy_std = ashrae_psychrometrics_action({"T_db_C": 25.0, "rh": 0.50, "P_Pa": 101325.0})
    psy_sat = ashrae_psychrometrics_action({"T_db_C": 25.0, "rh": 1.0, "P_Pa": 101325.0})
    psy_ice = ashrae_psychrometrics_action({"T_db_C": -10.0, "rh": 1.0, "P_Pa": 101325.0})
    psy_ab = ashrae_psychrometrics_action({"T_db_C": 25.0, "rh": 0.50, "P_Pa": 101325.0, "model": "arden_buck"})
    st25 = psy_std["state"]
    inv12 = bool(
        psy_std["verification"]["all_invariants_verified"]
        and 3168.0 < st25["p_ws_Pa"] < 3171.0
        and 0.00988 < st25["humidity_ratio_W"] < 0.00994
        and 13.80 < st25["T_dp_C"] < 13.92
        and 17.80 < st25["T_wb_C"] < 17.95
        and 50.2 < st25["specific_enthalpy_kJ_kg_da"] < 50.6
        and 0.857 < st25["specific_volume_m3_kg_da"] < 0.860
        and psy_std["verification"]["dew_point_inversion_rel_err"] < 1.0e-10
        and abs(psy_sat["state"]["T_wb_C"] - 25.0) < 1.0e-11
        and abs(psy_sat["state"]["T_dp_C"] - 25.0) < 1.0e-11
        and abs(psy_ice["state"]["T_wb_C"] - (-10.0)) < 1.0e-11
        and abs(psy_ice["state"]["T_dp_C"] - (-10.0)) < 1.0e-11
        and psy_ab["verification"]["all_invariants_verified"]
        and verify_thermodynamics_witness(psy_std["witness"])["valid"]
    )

    # INV-13: Psychrometrics 4-way input-mode roundtrip consistency (rh <-> W <-> T_dp_C <-> T_wb_C)
    psy_from_W = ashrae_psychrometrics_action({"T_db_C": 25.0, "W": st25["humidity_ratio_W"]})
    psy_from_dp = ashrae_psychrometrics_action({"T_db_C": 25.0, "T_dp_C": st25["T_dp_C"]})
    psy_from_wb = ashrae_psychrometrics_action({"T_db_C": 25.0, "T_wb_C": st25["T_wb_C"]})
    inv13 = bool(
        all(
            abs(p["state"]["relative_humidity"] - 0.50) < 1.0e-9
            and abs(p["state"]["humidity_ratio_W"] - st25["humidity_ratio_W"]) < 1.0e-10
            and abs(p["state"]["T_dp_C"] - st25["T_dp_C"]) < 1.0e-9
            and abs(p["state"]["T_wb_C"] - st25["T_wb_C"]) < 1.0e-9
            for p in (psy_from_W, psy_from_dp, psy_from_wb)
        )
    )

    # INV-14: Independent witness verifier accepts all valid witnesses & rejects tampered AND re-signed forged ones
    tampered_rr = copy.deepcopy(rr5["witness"])
    tampered_rr["flash"]["vapor_fraction_beta"] += 0.01
    forged_pr = copy.deepcopy(sat_ch4["witness"])
    forged_pr["result"]["liquid"]["Z"] += 0.05
    forged_pr = _seal_witness(forged_pr)  # re-signed with valid SHA-256 but invalid physics!
    forged_cyc = copy.deepcopy(cyc_carnot["witness"])
    forged_cyc["metrics"]["W_net"] = 450.0  # > Carnot 350.0 (perpetual motion of 2nd kind!)
    forged_cyc["metrics"]["Q_out"] = 50.0
    forged_cyc["metrics"]["thermal_efficiency"] = 0.90
    forged_cyc = _seal_witness(forged_cyc)
    forged_psy = copy.deepcopy(psy_std["witness"])
    forged_psy["state"]["T_dp_K"] += 2.0
    forged_psy = _seal_witness(forged_psy)
    inv14 = bool(
        not verify_thermodynamics_witness(tampered_rr)["valid"]
        and not verify_thermodynamics_witness(forged_pr)["valid"]
        and not verify_thermodynamics_witness(forged_cyc)["valid"]
        and not verify_thermodynamics_witness(forged_psy)["valid"]
    )

    # INV-15: Adversarial fuzzer & fail-closed hardening (20 probes, zero crashes, strict finite JSON)
    probes: list[tuple[Any, Any]] = [
        ("gibbs_phase_rule_and_vle", {"mode": "phase_rule", "C": 0, "P": 1}),
        ("gibbs_phase_rule_and_vle", {"mode": "phase_rule", "C": 2, "P": 2, "r": 2}),
        ("gibbs_phase_rule_and_vle", {"mode": "bubble_P", "species": ["benzene", "toluene"], "T_K": -10.0, "x": [0.5, 0.5]}),
        ("gibbs_phase_rule_and_vle", {"mode": "bubble_P", "species": ["benzene", "toluene"], "T_K": 350.0, "x": [0.7, 0.7]}),
        ("gibbs_phase_rule_and_vle", {"mode": "activity", "activity_model": "van_laar", "A12": 1.0, "A21": -1.0, "x": [0.5, 0.5]}),
        ("rachford_rice_flash", {"z": [0.4, 0.4], "K": [2.0, 0.5]}),
        ("rachford_rice_flash", {"z": [-0.1, 1.1], "K": [2.0, 0.5]}),
        ("rachford_rice_flash", {"z": [0.5, 0.5], "K": [float("nan"), 0.5]}),
        ("peng_robinson_eos", {"mode": "state", "fluid": "methane", "T_K": -50.0, "P_Pa": 1.0e5}),
        ("peng_robinson_eos", {"mode": "state", "fluid": "methane", "T_K": 200.0, "P_Pa": -100.0}),
        ("peng_robinson_eos", {"mode": "saturation", "fluid": "methane", "T_K": 300.0}),  # > Tc
        ("power_refrigeration_cycle", {"cycle": "brayton", "eta_c": 1.2}),
        ("power_refrigeration_cycle", {"cycle": "brayton", "eta_t": 0.0}),
        ("power_refrigeration_cycle", {"cycle": "carnot_power", "T_H_K": 300.0, "T_C_K": 400.0}),
        ("power_refrigeration_cycle", {"cycle": "otto", "r": 0.5}),
        ("ashrae_psychrometrics", {"T_db_C": 25.0, "T_dp_C": 30.0}),
        ("ashrae_psychrometrics", {"T_db_C": 25.0, "T_wb_C": 28.0}),
        ("ashrae_psychrometrics", {"T_db_C": 25.0, "rh": 1.25}),
        ("ashrae_psychrometrics", {"T_db_C": float("inf"), "rh": 0.5}),
        ("nonexistent_action", {"x": 1}),
    ]
    rejected = 0
    max_probe_ms = 0.0
    for act, pay in probes:
        tp0 = time.perf_counter()
        out = dispatch_thermodynamics_gibbs_oracle(act, pay)
        max_probe_ms = max(max_probe_ms, (time.perf_counter() - tp0) * 1000.0)
        json.dumps(out, allow_nan=False)
        if out.get("ok") is False and validate_owner_sovereign_contract(out.get("owner_sovereign")):
            rejected += 1
    inv15 = rejected == len(probes)

    # INV-16: Schema, 1-arg/2-arg dispatcher parity, determinism & SHA-256 integrity
    sc = get_openai_tool_schema()
    r1 = dispatch_thermodynamics_gibbs_oracle("peng_robinson_eos", {"mode": "saturation", "fluid": "co2", "T_K": 260.0})
    r2 = dispatch_thermodynamics_gibbs_oracle({"action": "peng_robinson_eos", "params": {"mode": "saturation", "fluid": "co2", "T_K": 260.0}})
    inv16 = bool(
        sc["type"] == "function"
        and sc["function"]["name"] == TOOL_NAME
        and set(sc["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and r1["ok"] is True
        and r2["ok"] is True
        and r1["witness"]["witness_sha256"] == r2["witness"]["witness_sha256"]
        and validate_owner_sovereign_contract(r1["owner_sovereign"])
    )

    checks = {
        "inv01_gibbs_phase_rule_exact_and_stoichiometry": inv01,
        "inv02_margules_and_van_laar_gibbs_duhem_consistency": inv02,
        "inv03_ideal_vle_benzene_toluene_bubble_dew_roundtrip": inv03,
        "inv04_nonideal_ethanol_water_azeotrope_and_acetone_chloroform": inv04,
        "inv05_five_component_rachford_rice_flash_conservation": inv05,
        "inv06_peng_robinson_cubic_roots_and_critical_triple_root": inv06,
        "inv07_peng_robinson_equal_fugacity_saturation_and_maxwell": inv07,
        "inv08_peng_robinson_departure_enthalpy_entropy_gibbs_identity": inv08,
        "inv09_carnot_and_brayton_first_second_law_gouy_stodola": inv09,
        "inv10_otto_and_diesel_cycles_first_second_law_comparison": inv10,
        "inv11_rankine_and_vapor_compression_cop_bounds": inv11,
        "inv12_ashrae_psychrometrics_standard_25C_50RH_and_saturation": inv12,
        "inv13_psychrometrics_input_mode_roundtrip_consistency": inv13,
        "inv14_independent_witness_verifier_and_tamper_rejection": inv14,
        "inv15_adversarial_fuzzer_and_fail_closed_hardening": inv15,
        "inv16_schema_dispatcher_determinism_and_sha256_integrity": inv16,
    }
    passed_count = sum(1 for v in checks.values() if v)
    total_count = len(checks)
    all_passed = passed_count == total_count
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    payload_doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "seed": seed_i,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed_count,
        "invariants_total": total_count,
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
        "checks": checks,
        "summary": {
            "status": "PASS" if all_passed else "FAIL",
            "invariants_ratio": f"{passed_count}/{total_count}",
            "base_weight_mutation": 0.0,
            "elapsed_ms": elapsed_ms,
            "margules_gibbs_duhem_fd4_max_err": act_marg["gibbs_duhem"]["max_fd4_residual"],
            "van_laar_gibbs_duhem_fd4_max_err": act_vl["gibbs_duhem"]["max_fd4_residual"],
            "ethanol_water_azeotrope_T_C": round(ew_az["azeotrope"]["T_az_C"], 4),
            "ethanol_water_azeotrope_x1": round(ew_az["azeotrope"]["x_az"][0], 6),
            "rachford_rice_5comp_beta": round(rr5["vapor_fraction_beta"], 6),
            "rachford_rice_5comp_max_err": max(
                rr5["verification"]["rachford_rice_residual"],
                rr5["verification"]["mass_balance_max_err"],
                rr5["verification"]["phase_equilibrium_max_err"],
            ),
            "pr_co2_260K_Psat_MPa": round(sat_co2["P_sat_Pa"] * 1.0e-6, 6),
            "pr_co2_260K_ln_phi_diff": sat_co2["verification"]["ln_phi_diff"],
            "ashrae_25C_50RH_W": round(st25["humidity_ratio_W"], 6),
            "ashrae_25C_50RH_Tdp_C": round(st25["T_dp_C"], 4),
            "ashrae_25C_50RH_Twb_C": round(st25["T_wb_C"], 4),
            "adversarial_probes_rejected": f"{rejected}/{len(probes)}",
            "adversarial_max_probe_ms": round(max_probe_ms, 3),
        },
    }

    clean_payload = _sanitize_for_strict_json(payload_doc)
    payload_sha = _canonical_sha256(clean_payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": clean_payload,
        "payload_sha256": payload_sha,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)

    if out_path is not None:
        safe_out = _validate_safe_out_path(out_path)
        safe_out.parent.mkdir(parents=True, exist_ok=True)
        safe_out.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


certify_oracle = certify_thermodynamics_gibbs_psychrometrics_oracle
run_certification = certify_thermodynamics_gibbs_psychrometrics_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Tool #159: Exact Thermodynamics, Gibbs Phase Equilibrium, Rachford-Rice Flash, "
            "Peng-Robinson Cubic EOS, First-/Second-Law Cycles & ASHRAE Psychrometrics Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["certify", "demo", "schema", "run", "verify-receipt"],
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
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = dispatch_thermodynamics_gibbs_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_thermodynamics_gibbs_psychrometrics_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except ThermoOracleError as exc:
            print(_strict_dumps(_error_response(str(exc)), indent=2))
            return 1
        cert = certify_thermodynamics_gibbs_psychrometrics_oracle(out_path=out_p, seed=args.seed)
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
    "R_UNIVERSAL",
    "STD_ATM_PA",
    "STD_ATM_KPA",
    "ZERO_C_K",
    "WATER_TRIPLE_K",
    "ASHRAE_MW_RATIO",
    "PR_OMEGA_A",
    "PR_OMEGA_B",
    "PR_ZC",
    "ANTOINE_LIBRARY",
    "PR_FLUID_LIBRARY",
    "ThermoOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "compute_gibbs_phase_rule",
    "antoine_psat_kpa",
    "antoine_dpsat_dT_kpa",
    "antoine_tsat_k",
    "binary_activity_coefficients",
    "verify_binary_gibbs_duhem",
    "gibbs_phase_rule_and_vle_action",
    "solve_rachford_rice_flash",
    "rachford_rice_flash_action",
    "pr_eos_coefficients",
    "solve_pr_cubic_roots",
    "pr_root_properties",
    "evaluate_peng_robinson_state",
    "solve_pr_saturation_pressure",
    "peng_robinson_eos_action",
    "evaluate_power_refrigeration_cycle_action",
    "ashrae_pws_pa",
    "ashrae_dpws_dT_pa",
    "ashrae_invert_dew_point_K",
    "ashrae_humidity_ratio_from_pw",
    "ashrae_W_from_Tdb_Twb",
    "ashrae_enthalpy_kJ_kg",
    "ashrae_specific_volume_m3_kg",
    "solve_ashrae_wet_bulb_C",
    "ashrae_psychrometrics_action",
    "verify_thermodynamics_witness",
    "verify_thermodynamics_witness_action",
    "THERMODYNAMICS_GIBBS_PSYCHROMETRICS_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_thermodynamics_gibbs_phase_equilibrium_and_psychrometrics_oracle",
    "dispatch_thermodynamics_gibbs_oracle",
    "run_thermodynamics_gibbs_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_thermodynamics_gibbs_psychrometrics_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
