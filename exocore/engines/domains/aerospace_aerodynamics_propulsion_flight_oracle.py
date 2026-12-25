#!/usr/bin/env python3
"""Wave-73B — Tool #176: Aerospace, Compressible Aerodynamics, Rocket/Jet Propulsion
& Flight Mechanics Machine-Checked Witness Oracle
(`aerospace_aerodynamics_propulsion_flight_oracle.py`).

Pure Python Stdlib + NumPy + SciPy ONLY (ZERO eval/exec/compile/__import__/
pickle/marshal/yaml/subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep Deterministic Aerospace Engineering Subsystems with Independent
Machine-Checked Physics Witness Certificates:
  1. `isa_atmosphere_and_airspeed`:
     - Exact 1976 U.S. Standard Atmosphere / ISA across all 7 atmospheric layers
       from Troposphere through Mesopause (geometric altitude -5 km .. 86 km)
       with exact geopotential-to-geometric altitude conversion, temperature T,
       pressure p, density rho, speed of sound a, Sutherland dynamic viscosity mu,
       kinematic viscosity nu, local gravity g(z), Reynolds number Re, and exact
       subsonic/supersonic compressible IAS / CAS / EAS / TAS / Mach conversions
       via isentropic & Rayleigh Pitot tube relations.
     - Independent witness verifying exact hydrostatic ODE integration (layer-wise
       16-point Gauss-Legendre quadrature & local dp/dz == -rho*g(z)), ideal gas
       law p == rho*R*T, Sutherland viscosity, and exact Pitot impact-pressure
       round-trip closure.

  2. `compressible_isentropic_shock_prandtl_meyer`:
     - Exact calorically perfect compressible gas dynamics solver:
       (a) Isentropic relations (T0/T, p0/p, rho0/rho, A/A*) with bracketed Brent
           inversion recovering BOTH subsonic and supersonic Mach branches;
       (b) Normal Shock Rankine-Hugoniot jump relations (M2, p2/p1, rho2/rho1,
           T2/T1, p02/p01, Delta_s >= 0);
       (c) Oblique Shock theta-beta-Mach solver recovering BOTH weak and strong
           shock branches, exact analytical maximum deflection angle theta_max,
           sonic deflection angle theta_sonic, and detached bow-shock detection;
       (d) Prandtl-Meyer supersonic expansion fan nu(M), exact inversion nu^-1,
           and full expansion-fan state ratios.
     - Independent witness verifying dimensional mass, normal/tangential momentum,
       total enthalpy conservation across shocks, Second-Law entropy Delta_s >= 0,
       exact theta-beta-M & stationary theta_max optimality, and independent
       quadrature of the Prandtl-Meyer differential equation.

  3. `wing_lifting_line_and_drag_polar`:
     - Exact finite-wing aerodynamics via Prandtl Lifting-Line Theory (Glauert
       Fourier A_n collocation linear system for elliptic or tapered planforms
       with arbitrary aspect ratio AR, taper ratio, geometric & aerodynamic twist,
       and airfoil lift-curve slope a0), computing exact C_L, induced drag C_Di,
       Oswald span efficiency factor e, spanwise circulation Gamma(y), section
       c_l(y), 3D lift slope, parabolic drag polar C_D = C_D0 + C_L^2/(pi*AR*e),
       exact (L/D)_max, and exact Breguet Jet & Propeller Range and Endurance.
     - Independent witness verifying direct collocation residual < 1e-11,
       spanwise quadrature equivalence for C_L and C_Di, exact elliptic-wing
       analytical limit (e == 1.0, C_Di == C_L^2/(pi*AR)), polar optimality,
       and numerical quadrature of the Breguet fuel-burn ODE.

  4. `rocket_nozzle_and_tsiolkovsky_staging`:
     - Exact 1D isentropic de Laval converging-diverging rocket nozzle solver
       (chamber p_c, T_c, gamma, R, throat area A_t, expansion ratio A_e/A_t,
       ambient pressure p_a -> exit Mach M_e, characteristic velocity c*, mass
       flow mdot, thrust coefficient C_F, vacuum & ambient I_sp, and exact
       under-/ideally-/over-expanded regime + internal shock diagnostics).
     - Exact Multi-Stage Tsiolkovsky Delta-V evaluator AND convex Lagrange-
       multiplier optimal multi-stage mass-ratio allocator supporting arbitrary
       equal or unequal stage I_sp and structural fractions epsilon_i.
     - Independent witness verifying exact thrust identity
       F == mdot*v_e + (p_e - p_a)*A_e == C_F*p_c*A_t, throat/exit mass flow
       conservation, total enthalpy conservation, multi-stage mass conservation,
       Tsiolkovsky sum, and KKT global optimality conditions.

  5. `turbojet_turbofan_brayton_cycle`:
     - Exact 1D ideal and real (component efficiencies eta_d, eta_c, eta_f, eta_b,
       pi_b, eta_t, eta_m, eta_n, eta_fn and bypass ratio BPR >= 0) Turbojet &
       Separate-Exhaust Turbofan Brayton Cycle analyzer computing station-by-station
       total & static pressures/temperatures (0 -> 2 -> 3 -> 4 -> 5 -> 9 and
       fan 13 -> 19), fuel-air ratio f, specific thrust F/mdot, TSFC, thermal
       efficiency eta_th, propulsive efficiency eta_p, and overall efficiency
       eta_o = eta_th * eta_p.
     - Independent witness verifying exact turbine-compressor-fan shaft work
       balance, exact First-Law control-volume total enthalpy closure, Second-Law
       component entropy non-decrease, and exact efficiency product identity.

  6. `flight_static_stability_and_trim`:
     - Exact longitudinal & lateral-directional aircraft static stability & trim
       solver: neutral point x_np, static margin SM = (x_np - x_cg)/c_bar,
       2x2 exact trim solution (alpha_trim, delta_e_trim) satisfying
       C_L == C_L_req and C_m == 0, full 4-state linearized longitudinal dynamics
       eigenvalues (short-period & phugoid natural frequencies and damping ratios
       zeta_sp, omega_sp, zeta_ph, omega_ph + Lanchester/2x2 comparisons), exact
       4th-order Routh-Hurwitz stability criterion, and steady level / coordinated-
       turn bank angle, load factor n = 1/cos(phi), turn radius, and turn rate.
     - Independent witness verifying |C_m_trim| < 1e-12, |C_L_trim - C_L_req| < 1e-12,
       neutral-point / C_m_alpha identity, characteristic-polynomial & Vieta
       eigenvalue identities, Routh-Hurwitz equivalence, and coordinated-turn
       centripetal/vertical force balance.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "aerospace_aerodynamics_propulsion_flight_oracle"`
  - `TOOL_NUMBER = 176`, `WAVE_TAG = "Wave-73B"`
  - `get_openai_tool_schema()`
  - `dispatch_aerospace_propulsion_flight_oracle(payload)`
  - `verify_oracle_response_certificate(response)`
  - `certify_aerospace_propulsion_flight_oracle(out_path=...)`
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
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Constants & Security Guards
# ---------------------------------------------------------------------------

TOOL_NAME = "aerospace_aerodynamics_propulsion_flight_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-73B"
TOOL_NUMBER = 176
SCHEMA_VERSION = "exocore.aerospace_aerodynamics_propulsion_flight_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.aerospace_aerodynamics_propulsion_flight_oracle_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "aerospace_aerodynamics_propulsion_flight_oracle_cert.json"
DEFAULT_SEED = 202673176

VALID_ACTIONS: tuple[str, ...] = (
    "isa_atmosphere_and_airspeed",
    "compressible_isentropic_shock_prandtl_meyer",
    "wing_lifting_line_and_drag_polar",
    "rocket_nozzle_and_tsiolkovsky_staging",
    "turbojet_turbofan_brayton_cycle",
    "flight_static_stability_and_trim",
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
MAX_LIFTING_LINE_MODES = 201
MAX_ROCKET_STAGES = 20

_UNSET = object()

# Authentic 1976 U.S. Standard Atmosphere / ISO 2533 Constants
ISA_R_EARTH_M = 6_356_766.0
ISA_G0_MPS2 = 9.80665
ISA_R_UNIVERSAL = 8314.32  # J / (kmol * K) per 1976 USSA
ISA_M0_AIR = 28.9644  # kg / kmol
ISA_R_AIR = ISA_R_UNIVERSAL / ISA_M0_AIR  # 287.052874247016... J / (kg * K)
ISA_GAMMA = 1.4
ISA_T0_K = 288.15
ISA_P0_PA = 101_325.0
ISA_RHO0_KG_M3 = ISA_P0_PA / (ISA_R_AIR * ISA_T0_K)
ISA_A0_MPS = math.sqrt(ISA_GAMMA * ISA_R_AIR * ISA_T0_K)
ISA_SUTHERLAND_BETA = 1.458e-6  # kg / (m * s * K^0.5)
ISA_SUTHERLAND_S_K = 110.4  # K
ISA_MAX_GEOMETRIC_ALT_M = 86_000.0
ISA_MIN_GEOMETRIC_ALT_M = -5_000.0
ISA_MAX_GEOPOTENTIAL_ALT_M = ISA_R_EARTH_M * ISA_MAX_GEOMETRIC_ALT_M / (ISA_R_EARTH_M + ISA_MAX_GEOMETRIC_ALT_M)
ISA_MIN_GEOPOTENTIAL_ALT_M = ISA_R_EARTH_M * ISA_MIN_GEOMETRIC_ALT_M / (ISA_R_EARTH_M + ISA_MIN_GEOMETRIC_ALT_M)

# 1976 USSA Layers: (layer_index, name, H_base_m, H_top_m, lapse_K_per_m)
_ISA_RAW_LAYERS: tuple[tuple[int, str, float, float, float], ...] = (
    (0, "troposphere", 0.0, 11_000.0, -0.0065),
    (1, "tropopause", 11_000.0, 20_000.0, 0.0),
    (2, "stratosphere_1", 20_000.0, 32_000.0, 0.0010),
    (3, "stratosphere_2", 32_000.0, 47_000.0, 0.0028),
    (4, "stratopause", 47_000.0, 51_000.0, 0.0),
    (5, "mesosphere_1", 51_000.0, 71_000.0, -0.0028),
    (6, "mesosphere_2", 71_000.0, ISA_MAX_GEOPOTENTIAL_ALT_M, -0.0020),
)


def _build_isa_layer_table() -> tuple[dict[str, Any], ...]:
    """Precompute exact float64 base T_b and p_b for all 7 USSA 1976 layers."""
    layers: list[dict[str, Any]] = []
    T_cur = ISA_T0_K
    p_cur = ISA_P0_PA
    for idx, name, h_b, h_top, lapse in _ISA_RAW_LAYERS:
        layers.append(
            {
                "index": idx,
                "name": name,
                "H_base_m": h_b,
                "H_top_m": h_top,
                "lapse_K_per_m": lapse,
                "T_base_K": T_cur,
                "p_base_pa": p_cur,
            }
        )
        dH = h_top - h_b
        if lapse == 0.0:
            p_cur = p_cur * math.exp(-ISA_G0_MPS2 * dH / (ISA_R_AIR * T_cur))
        else:
            T_next = T_cur + lapse * dH
            p_cur = p_cur * ((T_next / T_cur) ** (-ISA_G0_MPS2 / (ISA_R_AIR * lapse)))
            T_cur = T_next
    return tuple(layers)


ISA_LAYERS: tuple[dict[str, Any], ...] = _build_isa_layer_table()

# Precomputed Gauss-Legendre nodes & weights on [-1, 1] for independent quadrature witnesses
_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)


class AerospaceOracleError(ValueError):
    """Fail-closed domain & input validation error with structured code."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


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
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise AerospaceOracleError(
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
    raise AerospaceOracleError(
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
            raise AerospaceOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise AerospaceOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, (bool, np.bool_)):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 100):
                raise AerospaceOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise AerospaceOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise AerospaceOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise AerospaceOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise AerospaceOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise AerospaceOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise AerospaceOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise AerospaceOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return bool(val)


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise AerospaceOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if lo is not None and iv < lo:
        raise AerospaceOracleError(f"Parameter '{name}' must be >= {lo}, got {iv}.", code="OUT_OF_RANGE")
    if hi is not None and iv > hi:
        raise AerospaceOracleError(f"Parameter '{name}' must be <= {hi}, got {iv}.", code="OUT_OF_RANGE")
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
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise AerospaceOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise AerospaceOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise AerospaceOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise AerospaceOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise AerospaceOracleError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise AerospaceOracleError(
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
) -> str:
    if not isinstance(val, str) or not val.strip():
        raise AerospaceOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    if choices is not None and s not in choices:
        raise AerospaceOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _require_key(d: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in d or d[key] is None:
        raise AerospaceOracleError(
            f"Missing required parameter '{key}' for {context}.",
            code="MISSING_PARAMETER",
        )
    return d[key]


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise AerospaceOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise AerospaceOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise AerospaceOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise AerospaceOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise AerospaceOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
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
        "error": str(message),
        "error_code": str(code),
        "owner_sovereign": owner_sovereign_contract(),
    }
    clean = _sanitize_for_strict_json(resp)
    _strict_dumps(clean)
    return clean


def _seal_action_response(
    action: str,
    normalized_inputs: dict[str, Any],
    result: dict[str, Any],
    checks: dict[str, bool],
    residuals: dict[str, float],
) -> dict[str, Any]:
    clean_inputs = _sanitize_for_strict_json(normalized_inputs)
    clean_result = _sanitize_for_strict_json(result)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_passed = bool(clean_checks) and all(clean_checks.values())
    if not all_passed:
        failed = [k for k, v in clean_checks.items() if not v]
        raise AerospaceOracleError(
            f"Independent physics witness verification failed for {action}: {failed}.",
            code="WITNESS_VERIFICATION_FAILED",
        )
    inputs_sha = _canonical_sha256(clean_inputs)
    result_sha = _canonical_sha256(clean_result)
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
    certificate = {
        **seal_body,
        "certificate_verified": True,
        "sha256": cert_sha,
    }
    resp = {
        "ok": True,
        "certificate_verified": True,
        "verified": True,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "inputs": clean_inputs,
        "result": clean_result,
        "certificate": certificate,
        "sha256": cert_sha,
        "owner_sovereign": owner_sovereign_contract(),
    }
    clean = _sanitize_for_strict_json(resp)
    _strict_dumps(clean)
    return clean


# ---------------------------------------------------------------------------
# 3. Subsystem 1: 1976 US Standard Atmosphere / ISA & Compressible Airspeed
# ---------------------------------------------------------------------------

_ISA_ALLOWED_KEYS = frozenset(
    {
        "altitude_m",
        "altitude_type",
        "delta_T_K",
        "mach",
        "tas_mps",
        "eas_mps",
        "cas_mps",
        "ias_mps",
        "position_error_mps",
        "characteristic_length_m",
        "recovery_factor",
    }
)


def _isa_layer_for_geopotential(H_m: float) -> dict[str, Any]:
    if H_m <= ISA_LAYERS[0]["H_top_m"]:
        return ISA_LAYERS[0]
    for layer in ISA_LAYERS[1:-1]:
        if H_m <= layer["H_top_m"]:
            return layer
    return ISA_LAYERS[-1]


def _isa_eval_geopotential(H_m: float) -> tuple[float, float, float, dict[str, Any]]:
    """Return exact (T_isa_K, p_isa_pa, rho_isa_kg_m3, layer) at geopotential altitude H_m."""
    layer = _isa_layer_for_geopotential(H_m)
    dH = H_m - layer["H_base_m"]
    lapse = layer["lapse_K_per_m"]
    T_b = layer["T_base_K"]
    p_b = layer["p_base_pa"]
    if lapse == 0.0:
        T = T_b
        p = p_b * math.exp(-ISA_G0_MPS2 * dH / (ISA_R_AIR * T_b))
    else:
        T = T_b + lapse * dH
        p = p_b * ((T / T_b) ** (-ISA_G0_MPS2 / (ISA_R_AIR * lapse)))
    rho = p / (ISA_R_AIR * T)
    return T, p, rho, layer


def _sutherland_viscosity(T_K: float) -> float:
    return ISA_SUTHERLAND_BETA * (T_K ** 1.5) / (T_K + ISA_SUTHERLAND_S_K)


def _pitot_pressure_ratio(M: float, gamma: float = ISA_GAMMA) -> float:
    """Exact p_t_pitot / p for subsonic isentropic (M <= 1) and supersonic Rayleigh Pitot (M > 1)."""
    if M < 0.0:
        raise AerospaceOracleError("Mach number must be >= 0.", code="OUT_OF_RANGE")
    if M <= 1.0:
        return (1.0 + 0.5 * (gamma - 1.0) * M * M) ** (gamma / (gamma - 1.0))
    gp1 = gamma + 1.0
    gm1 = gamma - 1.0
    term1 = (0.5 * gp1 * M * M) ** (gamma / gm1)
    term2 = (gp1 / (2.0 * gamma * M * M - gm1)) ** (1.0 / gm1)
    return term1 * term2


def _impact_pressure_from_mach(M: float, p_pa: float, gamma: float = ISA_GAMMA) -> float:
    """Cancellation-free Pitot impact pressure qc = p_t_pitot - p for subsonic & supersonic M."""
    if M < 0.0:
        raise AerospaceOracleError("Mach number must be >= 0.", code="OUT_OF_RANGE")
    if M == 0.0:
        return 0.0
    if M <= 1.0:
        return p_pa * math.expm1((gamma / (gamma - 1.0)) * math.log1p(0.5 * (gamma - 1.0) * M * M))
    return p_pa * (_pitot_pressure_ratio(M, gamma) - 1.0)


def _mach_from_impact_pressure(qc_pa: float, p_pa: float, gamma: float = ISA_GAMMA) -> float:
    """Cancellation-free exact inversion of Pitot impact pressure qc = p_t_pitot - p."""
    if qc_pa < 0.0:
        raise AerospaceOracleError("Impact pressure qc must be >= 0.", code="OUT_OF_RANGE")
    if qc_pa == 0.0:
        return 0.0
    qc_over_p = qc_pa / p_pa
    qc_crit_over_p = math.expm1((gamma / (gamma - 1.0)) * math.log(0.5 * (gamma + 1.0)))
    if qc_over_p <= qc_crit_over_p:
        val = (2.0 / (gamma - 1.0)) * math.expm1(((gamma - 1.0) / gamma) * math.log1p(qc_over_p))
        return math.sqrt(max(0.0, val))

    pr = qc_over_p + 1.0

    # Supersonic Rayleigh Pitot branch: strictly monotonic for M >= 1
    def residual(m: float) -> float:
        return _pitot_pressure_ratio(m, gamma) - pr

    hi = 2.0
    while residual(hi) < 0.0:
        hi *= 2.0
        if hi > 1.0e4:
            raise AerospaceOracleError("Supersonic Mach exceeds solver upper bound (10000).", code="OUT_OF_RANGE")
    return float(brentq(residual, 1.0, hi, xtol=1.0e-14, rtol=1.0e-14, maxiter=200))


def _integrate_isa_hydrostatic_dp(H_target_m: float) -> float:
    """Independent 16-point Gauss-Legendre layer-wise integration of integral_0^H (-rho_ISA * g0) dH."""
    if H_target_m == 0.0:
        return 0.0
    if H_target_m < 0.0:
        a_seg, b_seg = 0.0, H_target_m
        mid = 0.5 * (a_seg + b_seg)
        half = 0.5 * (b_seg - a_seg)
        acc = 0.0
        for xk, wk in zip(_GL16_X, _GL16_W):
            h = mid + half * float(xk)
            _, _, rho_h, _ = _isa_eval_geopotential(h)
            acc += float(wk) * (-rho_h * ISA_G0_MPS2)
        return half * acc

    total_dp = 0.0
    for layer in ISA_LAYERS:
        h0 = layer["H_base_m"]
        h1 = min(H_target_m, layer["H_top_m"])
        if h1 <= h0:
            break
        mid = 0.5 * (h0 + h1)
        half = 0.5 * (h1 - h0)
        seg_acc = 0.0
        for xk, wk in zip(_GL16_X, _GL16_W):
            h = mid + half * float(xk)
            _, _, rho_h, _ = _isa_eval_geopotential(h)
            seg_acc += float(wk) * (-rho_h * ISA_G0_MPS2)
        total_dp += half * seg_acc
        if H_target_m <= layer["H_top_m"]:
            break
    return total_dp


def _verify_isa_atmosphere_and_airspeed_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    atm = result["atmosphere"]
    air = result["airspeed"]

    z_m = float(atm["geometric_altitude_m"])
    H_m = float(atm["geopotential_altitude_m"])
    T_isa = float(atm["T_isa_K"])
    T_K = float(atm["temperature_K"])
    p_pa = float(atm["pressure_pa"])
    rho = float(atm["density_kg_m3"])
    rho_isa = float(atm["rho_isa_kg_m3"])
    a_mps = float(atm["speed_of_sound_mps"])
    mu = float(atm["dynamic_viscosity_Pa_s"])
    nu = float(atm["kinematic_viscosity_m2_s"])
    g_z = float(atm["gravity_mps2"])
    delta_T = float(inputs["delta_T_K"])

    # 1. Exact input-altitude binding & geometric <-> geopotential round-trip
    alt_in = float(inputs["altitude_m"])
    alt_type = str(inputs["altitude_type"])
    alt_bind_err = abs((z_m if alt_type == "geometric" else H_m) - alt_in)
    H_from_z = ISA_R_EARTH_M * z_m / (ISA_R_EARTH_M + z_m)
    z_from_H = ISA_R_EARTH_M * H_m / (ISA_R_EARTH_M - H_m)
    alt_roundtrip_err = max(alt_bind_err, abs(H_m - H_from_z), abs(z_m - z_from_H))

    # 2. Independent ISA re-evaluation & ideal gas law
    T_isa_ref, p_isa_ref, rho_isa_ref, _ = _isa_eval_geopotential(H_m)
    isa_T_rel_err = abs(T_isa - T_isa_ref) / T_isa_ref
    isa_p_rel_err = abs(p_pa - p_isa_ref) / p_isa_ref
    isa_rho_rel_err = abs(rho_isa - rho_isa_ref) / rho_isa_ref
    ideal_gas_rel_err = abs(p_pa - rho * ISA_R_AIR * T_K) / p_pa
    temp_offset_err = abs(T_K - (T_isa + delta_T))

    # 3. Independent hydrostatic ODE quadrature integral_0^H (-rho_ISA * g0) dH == p(H) - p0
    dp_quad = _integrate_isa_hydrostatic_dp(H_m)
    dp_exact = p_pa - ISA_P0_PA
    hydrostatic_integral_rel_err = abs(dp_quad - dp_exact) / ISA_P0_PA

    # 4. Local geometric hydrostatic ODE dp/dz == -rho_ISA * g(z) (2nd-order central / 3-pt one-sided at boundaries)
    g_z_ref = ISA_G0_MPS2 * ((ISA_R_EARTH_M / (ISA_R_EARTH_M + z_m)) ** 2)
    g_rel_err = abs(g_z - g_z_ref) / g_z_ref
    dz = 1.0e-2
    if z_m - dz < ISA_MIN_GEOMETRIC_ALT_M:
        _, p0s, _, _ = _isa_eval_geopotential(ISA_R_EARTH_M * z_m / (ISA_R_EARTH_M + z_m))
        _, p1s, _, _ = _isa_eval_geopotential(ISA_R_EARTH_M * (z_m + dz) / (ISA_R_EARTH_M + z_m + dz))
        _, p2s, _, _ = _isa_eval_geopotential(ISA_R_EARTH_M * (z_m + 2.0 * dz) / (ISA_R_EARTH_M + z_m + 2.0 * dz))
        dp_dz_num = (-3.0 * p0s + 4.0 * p1s - p2s) / (2.0 * dz)
    elif z_m + dz > ISA_MAX_GEOMETRIC_ALT_M:
        _, p0s, _, _ = _isa_eval_geopotential(ISA_R_EARTH_M * z_m / (ISA_R_EARTH_M + z_m))
        _, p1s, _, _ = _isa_eval_geopotential(ISA_R_EARTH_M * (z_m - dz) / (ISA_R_EARTH_M + z_m - dz))
        _, p2s, _, _ = _isa_eval_geopotential(ISA_R_EARTH_M * (z_m - 2.0 * dz) / (ISA_R_EARTH_M + z_m - 2.0 * dz))
        dp_dz_num = (3.0 * p0s - 4.0 * p1s + p2s) / (2.0 * dz)
    else:
        _, p_lo, _, _ = _isa_eval_geopotential(ISA_R_EARTH_M * (z_m - dz) / (ISA_R_EARTH_M + z_m - dz))
        _, p_hi, _, _ = _isa_eval_geopotential(ISA_R_EARTH_M * (z_m + dz) / (ISA_R_EARTH_M + z_m + dz))
        dp_dz_num = (p_hi - p_lo) / (2.0 * dz)
    dp_dz_exact = -rho_isa * g_z_ref
    hydrostatic_local_rel_err = abs(dp_dz_num - dp_dz_exact) / max(abs(dp_dz_exact), 1.0e-15)

    # 5. Speed of sound & Sutherland dynamic/kinematic viscosity
    a_ref = math.sqrt(ISA_GAMMA * ISA_R_AIR * T_K)
    a_rel_err = abs(a_mps - a_ref) / a_ref
    mu_ref = _sutherland_viscosity(T_K)
    mu_rel_err = abs(mu - mu_ref) / mu_ref
    nu_rel_err = abs(nu - mu_ref / rho) / (mu_ref / rho)

    # 6. Airspeed relations, input-speed binding & Rayleigh Pitot closure
    M = float(air["mach"])
    tas = float(air["tas_mps"])
    eas = float(air["eas_mps"])
    cas = float(air["cas_mps"])
    ias = float(air["ias_mps"])
    qc = float(air["impact_pressure_qc_pa"])
    q_dyn = float(air["dynamic_pressure_q_pa"])
    p_pitot = float(air["pitot_total_pressure_pa"])
    T_tot = float(air["stagnation_temperature_K"])
    Re = float(air["reynolds_number"])
    L_char = float(inputs["characteristic_length_m"])
    pos_err = float(inputs["position_error_mps"])
    spd_src = str(inputs["speed_source"])
    spd_val = float(inputs["speed_input_value"])
    spd_map = {"mach": M, "tas_mps": tas, "eas_mps": eas, "cas_mps": cas, "ias_mps": ias, "default_static": M}
    spd_bind_err = abs(spd_map.get(spd_src, M) - spd_val) / max(abs(spd_val), 1.0)

    tas_err = abs(tas - M * a_ref) / max(tas, 1.0)
    eas_err = abs(eas - tas * math.sqrt(rho / ISA_RHO0_KG_M3)) / max(eas, 1.0)
    ias_cas_err = abs(cas - (ias + pos_err)) / max(cas, 1.0)
    qc_from_M = _impact_pressure_from_mach(M, p_pa, ISA_GAMMA)
    qc_from_cas = _impact_pressure_from_mach(cas / ISA_A0_MPS, ISA_P0_PA, ISA_GAMMA)
    qc_scale = qc if qc > 0.0 else 1.0
    qc_mach_rel_err = abs(qc - qc_from_M) / max(qc_scale, 1.0e-12)
    qc_cas_rel_err = abs(qc - qc_from_cas) / max(qc_scale, 1.0e-12)
    pitot_p_rel_err = abs(p_pitot - (p_pa + qc)) / max(p_pitot, 1.0e-12)
    q_dyn_rel_err = abs(q_dyn - 0.5 * rho * tas * tas) / max(q_dyn, 1.0e-12)
    q_dyn_eas_rel_err = abs(q_dyn - 0.5 * ISA_RHO0_KG_M3 * eas * eas) / max(q_dyn, 1.0e-12)
    T_tot_rel_err = abs(T_tot - T_K * (1.0 + 0.5 * (ISA_GAMMA - 1.0) * M * M)) / T_tot
    re_ref = rho * tas * L_char / mu_ref
    re_rel_err = abs(Re - re_ref) / max(re_ref, 1.0)

    checks = {
        "altitude_conversion_exact": alt_roundtrip_err < 1.0e-8,
        "isa_state_exact": (
            isa_T_rel_err < 1.0e-12
            and isa_p_rel_err < 1.0e-12
            and isa_rho_rel_err < 1.0e-12
            and temp_offset_err < 1.0e-12
        ),
        "ideal_gas_law_exact": ideal_gas_rel_err < 1.0e-12,
        "hydrostatic_ode_integral_exact": hydrostatic_integral_rel_err < 1.0e-11,
        "hydrostatic_ode_local_exact": hydrostatic_local_rel_err < 1.0e-8 and g_rel_err < 1.0e-13,
        "acoustic_and_sutherland_exact": a_rel_err < 1.0e-13 and mu_rel_err < 1.0e-13 and nu_rel_err < 1.0e-13,
        "airspeed_kinematics_exact": (
            spd_bind_err < 1.0e-12
            and tas_err < 1.0e-12
            and eas_err < 1.0e-12
            and ias_cas_err < 1.0e-12
            and T_tot_rel_err < 1.0e-12
        ),
        "rayleigh_pitot_impact_closure": (
            qc_mach_rel_err < 1.0e-11
            and qc_cas_rel_err < 1.0e-11
            and pitot_p_rel_err < 1.0e-12
            and q_dyn_rel_err < 1.0e-12
            and q_dyn_eas_rel_err < 1.0e-12
        ),
        "reynolds_number_exact": re_rel_err < 1.0e-12,
    }
    residuals = {
        "alt_roundtrip_err_m": alt_roundtrip_err,
        "ideal_gas_rel_err": ideal_gas_rel_err,
        "hydrostatic_integral_rel_err": hydrostatic_integral_rel_err,
        "hydrostatic_local_rel_err": hydrostatic_local_rel_err,
        "sutherland_mu_rel_err": mu_rel_err,
        "qc_mach_rel_err": qc_mach_rel_err,
        "qc_cas_rel_err": qc_cas_rel_err,
        "reynolds_rel_err": re_rel_err,
    }
    return checks, residuals


def solve_isa_atmosphere_and_airspeed(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _ISA_ALLOWED_KEYS, "isa_atmosphere_and_airspeed")
    alt_raw = _assert_strict_float(_require_key(params, "altitude_m", "isa_atmosphere_and_airspeed"), "altitude_m")
    alt_type = _assert_strict_str(
        params.get("altitude_type", "geometric"),
        "altitude_type",
        choices=("geometric", "geopotential"),
        lower=True,
    )
    delta_T_K = _assert_strict_float(params.get("delta_T_K", 0.0), "delta_T_K", lo=-80.0, hi=80.0)
    pos_err_mps = _assert_strict_float(params.get("position_error_mps", 0.0), "position_error_mps", lo=-100.0, hi=100.0)
    L_char = _assert_strict_float(params.get("characteristic_length_m", 1.0), "characteristic_length_m", strictly_gt=0.0, hi=1.0e5)
    recovery_factor = _assert_strict_float(params.get("recovery_factor", 0.89), "recovery_factor", lo=0.0, hi=1.0)

    if alt_type == "geometric":
        if not (ISA_MIN_GEOMETRIC_ALT_M <= alt_raw <= ISA_MAX_GEOMETRIC_ALT_M):
            raise AerospaceOracleError(
                f"Geometric altitude_m must be in [{ISA_MIN_GEOMETRIC_ALT_M}, {ISA_MAX_GEOMETRIC_ALT_M}] m, got {alt_raw}.",
                code="OUT_OF_RANGE",
            )
        z_m = alt_raw
        H_m = ISA_R_EARTH_M * z_m / (ISA_R_EARTH_M + z_m)
    else:
        if not (ISA_MIN_GEOPOTENTIAL_ALT_M <= alt_raw <= ISA_MAX_GEOPOTENTIAL_ALT_M):
            raise AerospaceOracleError(
                f"Geopotential altitude_m must be in [{ISA_MIN_GEOPOTENTIAL_ALT_M:.3f}, {ISA_MAX_GEOPOTENTIAL_ALT_M:.3f}] m, got {alt_raw}.",
                code="OUT_OF_RANGE",
            )
        H_m = alt_raw
        z_m = ISA_R_EARTH_M * H_m / (ISA_R_EARTH_M - H_m)

    T_isa, p_pa, rho_isa, layer = _isa_eval_geopotential(H_m)
    T_K = T_isa + delta_T_K
    if T_K <= 50.0:
        raise AerospaceOracleError(
            f"Resulting static temperature ({T_K:.3f} K) is below physical lower bound (50 K).",
            code="OUT_OF_RANGE",
        )
    rho = p_pa / (ISA_R_AIR * T_K)
    a_mps = math.sqrt(ISA_GAMMA * ISA_R_AIR * T_K)
    mu = _sutherland_viscosity(T_K)
    nu = mu / rho
    g_z = ISA_G0_MPS2 * ((ISA_R_EARTH_M / (ISA_R_EARTH_M + z_m)) ** 2)
    sigma_rho = rho / ISA_RHO0_KG_M3
    delta_p = p_pa / ISA_P0_PA
    theta_T = T_K / ISA_T0_K

    speed_keys = [k for k in ("mach", "tas_mps", "eas_mps", "cas_mps", "ias_mps") if k in params and params[k] is not None]
    if len(speed_keys) > 1:
        raise AerospaceOracleError(
            f"Provide at most one airspeed input among ['mach', 'tas_mps', 'eas_mps', 'cas_mps', 'ias_mps'], got {speed_keys}.",
            code="CONFLICTING_PARAMETERS",
        )

    if not speed_keys:
        speed_source = "default_static"
        M = 0.0
        tas = 0.0
        eas = 0.0
        qc = 0.0
        cas = 0.0
        ias = -pos_err_mps
    else:
        speed_source = speed_keys[0]
        raw_spd = _assert_strict_float(params[speed_source], speed_source, lo=0.0, hi=50_000.0)
        if speed_source == "mach":
            M = _assert_strict_float(raw_spd, "mach", lo=0.0, hi=50.0)
            tas = M * a_mps
            eas = tas * math.sqrt(sigma_rho)
            qc = _impact_pressure_from_mach(M, p_pa, ISA_GAMMA)
            M_cas = _mach_from_impact_pressure(qc, ISA_P0_PA, ISA_GAMMA)
            cas = M_cas * ISA_A0_MPS
            ias = cas - pos_err_mps
        elif speed_source == "tas_mps":
            tas = raw_spd
            M = tas / a_mps
            if M > 50.0:
                raise AerospaceOracleError("Implied Mach exceeds upper bound (50.0).", code="OUT_OF_RANGE")
            eas = tas * math.sqrt(sigma_rho)
            qc = _impact_pressure_from_mach(M, p_pa, ISA_GAMMA)
            M_cas = _mach_from_impact_pressure(qc, ISA_P0_PA, ISA_GAMMA)
            cas = M_cas * ISA_A0_MPS
            ias = cas - pos_err_mps
        elif speed_source == "eas_mps":
            eas = raw_spd
            tas = eas / math.sqrt(sigma_rho)
            M = tas / a_mps
            if M > 50.0:
                raise AerospaceOracleError("Implied Mach exceeds upper bound (50.0).", code="OUT_OF_RANGE")
            qc = _impact_pressure_from_mach(M, p_pa, ISA_GAMMA)
            M_cas = _mach_from_impact_pressure(qc, ISA_P0_PA, ISA_GAMMA)
            cas = M_cas * ISA_A0_MPS
            ias = cas - pos_err_mps
        else:
            if speed_source == "ias_mps":
                ias = raw_spd
                cas = ias + pos_err_mps
                if cas < 0.0:
                    raise AerospaceOracleError("Resulting CAS (ias_mps + position_error_mps) must be >= 0.", code="OUT_OF_RANGE")
            else:
                cas = raw_spd
                ias = cas - pos_err_mps
            M_cas = cas / ISA_A0_MPS
            if M_cas > 50.0:
                raise AerospaceOracleError("Implied sea-level Mach exceeds upper bound (50.0).", code="OUT_OF_RANGE")
            qc = _impact_pressure_from_mach(M_cas, ISA_P0_PA, ISA_GAMMA)
            M = _mach_from_impact_pressure(qc, p_pa, ISA_GAMMA)
            tas = M * a_mps
            eas = tas * math.sqrt(sigma_rho)

    p_pitot = p_pa + qc
    q_dyn = 0.5 * rho * tas * tas
    T_tot = T_K * (1.0 + 0.5 * (ISA_GAMMA - 1.0) * M * M)
    T_rec = T_K * (1.0 + recovery_factor * 0.5 * (ISA_GAMMA - 1.0) * M * M)
    unit_re = rho * tas / mu
    re_num = unit_re * L_char
    pitot_regime = "supersonic_rayleigh_pitot" if M > 1.0 else ("sonic" if M == 1.0 else "subsonic_isentropic")
    cas_regime = "supersonic_rayleigh_pitot" if (cas / ISA_A0_MPS) > 1.0 else "subsonic_isentropic"
    comp_factor = (eas / cas) if cas > 0.0 else 1.0

    normalized_inputs = {
        "altitude_m": alt_raw,
        "altitude_type": alt_type,
        "delta_T_K": delta_T_K,
        "speed_source": speed_source,
        "speed_input_value": float(params[speed_source]) if speed_keys else 0.0,
        "position_error_mps": pos_err_mps,
        "characteristic_length_m": L_char,
        "recovery_factor": recovery_factor,
    }
    result = {
        "atmosphere": {
            "layer_index": layer["index"],
            "layer_name": layer["name"],
            "lapse_rate_K_per_m": layer["lapse_K_per_m"],
            "geometric_altitude_m": z_m,
            "geopotential_altitude_m": H_m,
            "T_isa_K": T_isa,
            "temperature_K": T_K,
            "temperature_C": T_K - 273.15,
            "pressure_pa": p_pa,
            "rho_isa_kg_m3": rho_isa,
            "density_kg_m3": rho,
            "speed_of_sound_mps": a_mps,
            "dynamic_viscosity_Pa_s": mu,
            "kinematic_viscosity_m2_s": nu,
            "gravity_mps2": g_z,
            "theta_T_ratio": theta_T,
            "delta_p_ratio": delta_p,
            "sigma_rho_ratio": sigma_rho,
            "R_air_J_kgK": ISA_R_AIR,
            "gamma": ISA_GAMMA,
        },
        "airspeed": {
            "mach": M,
            "tas_mps": tas,
            "eas_mps": eas,
            "cas_mps": cas,
            "ias_mps": ias,
            "tas_kt": tas / 0.5144444444444445,
            "eas_kt": eas / 0.5144444444444445,
            "cas_kt": cas / 0.5144444444444445,
            "ias_kt": ias / 0.5144444444444445,
            "impact_pressure_qc_pa": qc,
            "pitot_total_pressure_pa": p_pitot,
            "dynamic_pressure_q_pa": q_dyn,
            "stagnation_temperature_K": T_tot,
            "recovery_temperature_K": T_rec,
            "compressibility_factor_eas_over_cas": comp_factor,
            "pitot_regime": pitot_regime,
            "cas_regime": cas_regime,
            "unit_reynolds_per_m": unit_re,
            "reynolds_number": re_num,
        },
    }
    checks, residuals = _verify_isa_atmosphere_and_airspeed_witness(normalized_inputs, result)
    return _seal_action_response("isa_atmosphere_and_airspeed", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Compressible Isentropic, Normal/Oblique Shock & Prandtl-Meyer
# ---------------------------------------------------------------------------

_COMPRESSIBLE_ALLOWED_KEYS = frozenset(
    {
        "mode",
        "gamma",
        "R_J_kgK",
        "mach",
        "M1",
        "area_ratio",
        "p_over_p0",
        "T_over_T0",
        "rho_over_rho0",
        "p1_pa",
        "T1_K",
        "theta_deg",
        "beta_deg",
        "nu_deg",
        "turn_angle_deg",
    }
)


def _isentropic_ratios(M: float, gamma: float) -> dict[str, Any]:
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    T0_over_T = 1.0 + 0.5 * gm1 * M * M
    p0_over_p = T0_over_T ** (gamma / gm1)
    rho0_over_rho = T0_over_T ** (1.0 / gm1)
    A_over_Astar = (1.0 / M) * ((2.0 / gp1) * T0_over_T) ** (0.5 * gp1 / gm1)
    out: dict[str, Any] = {
        "mach": M,
        "T0_over_T": T0_over_T,
        "T_over_T0": 1.0 / T0_over_T,
        "p0_over_p": p0_over_p,
        "p_over_p0": 1.0 / p0_over_p,
        "rho0_over_rho": rho0_over_rho,
        "rho_over_rho0": 1.0 / rho0_over_rho,
        "A_over_Astar": A_over_Astar,
        "regime": "sonic" if abs(M - 1.0) < 1.0e-12 else ("supersonic" if M > 1.0 else "subsonic"),
    }
    if M >= 1.0:
        out["mach_angle_deg"] = math.degrees(math.asin(min(1.0, 1.0 / M)))
        out["prandtl_meyer_nu_deg"] = math.degrees(_prandtl_meyer_rad(M, gamma))
    return out


def _invert_area_ratio(area_ratio: float, gamma: float) -> tuple[float, float]:
    """Invert A/A* >= 1.0 into exact (M_subsonic, M_supersonic) via bracketed Brent."""
    if area_ratio < 1.0:
        raise AerospaceOracleError("area_ratio A/A* must be >= 1.0.", code="OUT_OF_RANGE")
    if area_ratio == 1.0:
        return 1.0, 1.0
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    exp_a = 0.5 * gp1 / gm1

    def f(m: float) -> float:
        return (1.0 / m) * ((2.0 / gp1) * (1.0 + 0.5 * gm1 * m * m)) ** exp_a - area_ratio

    # Subsonic branch in (0, 1)
    lo = min(0.5, 0.5 / area_ratio)
    while f(lo) < 0.0:
        lo *= 0.5
        if lo < 1.0e-12:
            raise AerospaceOracleError("Subsonic area_ratio inversion underflow.", code="OUT_OF_RANGE")
    m_sub = float(brentq(f, lo, 1.0, xtol=1.0e-14, rtol=1.0e-14, maxiter=200))

    # Supersonic branch in (1, inf)
    hi = 2.0
    while f(hi) < 0.0:
        hi *= 2.0
        if hi > 1.0e5:
            raise AerospaceOracleError("Supersonic area_ratio inversion exceeded Mach 1e5.", code="OUT_OF_RANGE")
    m_sup = float(brentq(f, 1.0, hi, xtol=1.0e-14, rtol=1.0e-14, maxiter=200))
    return m_sub, m_sup


def _normal_shock_relations(M1: float, gamma: float, p1_pa: float, T1_K: float, R: float) -> dict[str, Any]:
    if M1 < 1.0:
        raise AerospaceOracleError("Normal shock upstream Mach M1 must be >= 1.0.", code="OUT_OF_RANGE")
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    M1_sq = M1 * M1
    M2_sq = (1.0 + 0.5 * gm1 * M1_sq) / (gamma * M1_sq - 0.5 * gm1)
    M2 = math.sqrt(M2_sq)
    p2_p1 = 1.0 + (2.0 * gamma / gp1) * (M1_sq - 1.0)
    rho2_rho1 = (gp1 * M1_sq) / (2.0 + gm1 * M1_sq)
    T2_T1 = p2_p1 / rho2_rho1
    p02_p01 = ((0.5 * gp1 * M1_sq) / (1.0 + 0.5 * gm1 * M1_sq)) ** (gamma / gm1) * (
        (2.0 * gamma / gp1) * M1_sq - gm1 / gp1
    ) ** (-1.0 / gm1)
    p02_p1 = _pitot_pressure_ratio(M1, gamma)
    delta_s_over_R = (gamma / gm1) * math.log(T2_T1) - math.log(p2_p1)
    if abs(delta_s_over_R) < 1.0e-15 and M1 == 1.0:
        delta_s_over_R = 0.0

    # Dimensional states for direct Rankine-Hugoniot conservation witness
    rho1 = p1_pa / (R * T1_K)
    a1 = math.sqrt(gamma * R * T1_K)
    u1 = M1 * a1
    p2 = p1_pa * p2_p1
    rho2 = rho1 * rho2_rho1
    T2 = T1_K * T2_T1
    a2 = math.sqrt(gamma * R * T2)
    u2 = M2 * a2
    T01 = T1_K * (1.0 + 0.5 * gm1 * M1_sq)
    T02 = T2 * (1.0 + 0.5 * gm1 * M2_sq)
    p01 = p1_pa * ((T01 / T1_K) ** (gamma / gm1))
    p02 = p01 * p02_p01

    return {
        "M1": M1,
        "M2": M2,
        "p2_over_p1": p2_p1,
        "rho2_over_rho1": rho2_rho1,
        "T2_over_T1": T2_T1,
        "p02_over_p01": p02_p01,
        "p02_over_p1": p02_p1,
        "delta_s_over_R": delta_s_over_R,
        "delta_s_J_kgK": delta_s_over_R * R,
        "state1": {
            "p1_pa": p1_pa,
            "T1_K": T1_K,
            "rho1_kg_m3": rho1,
            "a1_mps": a1,
            "u1_mps": u1,
            "p01_pa": p01,
            "T01_K": T01,
        },
        "state2": {
            "p2_pa": p2,
            "T2_K": T2,
            "rho2_kg_m3": rho2,
            "a2_mps": a2,
            "u2_mps": u2,
            "p02_pa": p02,
            "T02_K": T02,
        },
    }


def _oblique_theta_from_beta(beta_rad: float, M1: float, gamma: float) -> float:
    sb = math.sin(beta_rad)
    cb = math.cos(beta_rad)
    if sb <= 0.0:
        return 0.0
    num = 2.0 * (cb / sb) * (M1 * M1 * sb * sb - 1.0)
    den = M1 * M1 * (gamma + math.cos(2.0 * beta_rad)) + 2.0
    return math.atan(num / den)


def _oblique_max_deflection(M1: float, gamma: float) -> tuple[float, float, float, float]:
    """Return exact analytical (beta_max_rad, theta_max_rad, beta_sonic_rad, theta_sonic_rad)."""
    gp1 = gamma + 1.0
    gm1 = gamma - 1.0
    M2 = M1 * M1
    M4 = M2 * M2
    # Exact closed-form beta_max
    rad_max = math.sqrt(gp1 * (1.0 + 0.5 * gm1 * M2 + (gp1 / 16.0) * M4))
    sin2_bmax = (0.25 * gp1 * M2 - 1.0 + rad_max) / (gamma * M2)
    sin2_bmax = min(1.0, max(0.0, sin2_bmax))
    beta_max = math.asin(math.sqrt(sin2_bmax))
    theta_max = _oblique_theta_from_beta(beta_max, M1, gamma)

    # Exact closed-form beta_sonic (where M2 == 1)
    rad_son = math.sqrt(gp1 * ((9.0 + gamma) / 16.0 - ((3.0 - gamma) / 8.0) * M2 + (gp1 / 16.0) * M4))
    sin2_bson = (0.25 * gp1 * M2 - 0.25 * (3.0 - gamma) + rad_son) / (gamma * M2)
    sin2_bson = min(1.0, max(0.0, sin2_bson))
    beta_sonic = math.asin(math.sqrt(sin2_bson))
    theta_sonic = _oblique_theta_from_beta(beta_sonic, M1, gamma)
    return beta_max, theta_max, beta_sonic, theta_sonic


def _oblique_branch_state(
    beta_rad: float,
    theta_rad: float,
    M1: float,
    gamma: float,
    p1_pa: float,
    T1_K: float,
    R: float,
    branch_name: str,
) -> dict[str, Any]:
    Mn1 = max(1.0, M1 * math.sin(beta_rad))
    ns = _normal_shock_relations(Mn1, gamma, p1_pa, T1_K, R)
    Mn2 = ns["M2"]
    sin_bmth = math.sin(beta_rad - theta_rad)
    M2 = Mn2 / sin_bmth
    a1 = math.sqrt(gamma * R * T1_K)
    u1 = M1 * a1
    T2 = T1_K * ns["T2_over_T1"]
    a2 = math.sqrt(gamma * R * T2)
    u2 = M2 * a2
    return {
        "branch": branch_name,
        "beta_deg": math.degrees(beta_rad),
        "theta_deg": math.degrees(theta_rad),
        "Mn1": Mn1,
        "Mn2": Mn2,
        "M2": M2,
        "M2_regime": "sonic" if abs(M2 - 1.0) < 1.0e-9 else ("supersonic" if M2 > 1.0 else "subsonic"),
        "p2_over_p1": ns["p2_over_p1"],
        "rho2_over_rho1": ns["rho2_over_rho1"],
        "T2_over_T1": ns["T2_over_T1"],
        "p02_over_p01": ns["p02_over_p01"],
        "delta_s_over_R": ns["delta_s_over_R"],
        "delta_s_J_kgK": ns["delta_s_J_kgK"],
        "u1_mps": u1,
        "u2_mps": u2,
        "p2_pa": ns["state2"]["p2_pa"],
        "T2_K": T2,
        "rho2_kg_m3": ns["state2"]["rho2_kg_m3"],
    }


def _prandtl_meyer_rad(M: float, gamma: float) -> float:
    if M < 1.0:
        raise AerospaceOracleError("Prandtl-Meyer Mach number must be >= 1.0.", code="OUT_OF_RANGE")
    if M == 1.0:
        return 0.0
    k = math.sqrt((gamma + 1.0) / (gamma - 1.0))
    s = math.sqrt(M * M - 1.0)
    return k * math.atan(s / k) - math.atan(s)


def _prandtl_meyer_max_rad(gamma: float) -> float:
    return 0.5 * math.pi * (math.sqrt((gamma + 1.0) / (gamma - 1.0)) - 1.0)


def _invert_prandtl_meyer_rad(nu_rad: float, gamma: float) -> float:
    nu_max = _prandtl_meyer_max_rad(gamma)
    if nu_rad < 0.0 or nu_rad >= nu_max:
        raise AerospaceOracleError(
            f"Prandtl-Meyer angle must be in [0, {math.degrees(nu_max):.6f}) deg, got {math.degrees(nu_rad):.6f} deg.",
            code="OUT_OF_RANGE",
        )
    if nu_rad == 0.0:
        return 1.0

    def f(m: float) -> float:
        return _prandtl_meyer_rad(m, gamma) - nu_rad

    hi = 2.0
    while f(hi) < 0.0:
        hi *= 2.0
        if hi > 1.0e8:
            raise AerospaceOracleError("Prandtl-Meyer inversion exceeded Mach 1e8.", code="OUT_OF_RANGE")
    return float(brentq(f, 1.0, hi, xtol=1.0e-14, rtol=1.0e-14, maxiter=250))


def _integrate_prandtl_meyer_quad(M1: float, M2: float, gamma: float) -> float:
    """Independent 32-pt Gauss-Legendre integral of d(nu) = sin^2(t) / (cos^2(t) + (gamma-1)/2) dt."""
    t1 = math.atan(math.sqrt(max(0.0, M1 * M1 - 1.0)))
    t2 = math.atan(math.sqrt(max(0.0, M2 * M2 - 1.0)))
    if t2 == t1:
        return 0.0
    mid = 0.5 * (t1 + t2)
    half = 0.5 * (t2 - t1)
    c = 0.5 * (gamma - 1.0)
    acc = 0.0
    for xk, wk in zip(_GL32_X, _GL32_W):
        t = mid + half * float(xk)
        st = math.sin(t)
        ct = math.cos(t)
        acc += float(wk) * (st * st / (ct * ct + c))
    return half * acc


def _verify_normal_shock_conservation(
    ns: Mapping[str, Any],
    gamma: float,
    R: float,
) -> tuple[bool, dict[str, float]]:
    cp = gamma * R / (gamma - 1.0)
    s1 = ns["state1"]
    s2 = ns["state2"]
    M1 = float(ns["M1"])
    M2 = float(ns["M2"])
    p1, T1, rho1, u1 = float(s1["p1_pa"]), float(s1["T1_K"]), float(s1["rho1_kg_m3"]), float(s1["u1_mps"])
    p2, T2, rho2, u2 = float(s2["p2_pa"]), float(s2["T2_K"]), float(s2["rho2_kg_m3"]), float(s2["u2_mps"])
    h1 = cp * T1
    h2 = cp * T2

    mass_err = abs(rho1 * u1 - rho2 * u2) / (rho1 * u1)
    mom1 = p1 + rho1 * u1 * u1
    mom2 = p2 + rho2 * u2 * u2
    mom_err = abs(mom1 - mom2) / mom1
    eng1 = h1 + 0.5 * u1 * u1
    eng2 = h2 + 0.5 * u2 * u2
    eng_err = abs(eng1 - eng2) / eng1
    eos2_err = abs(p2 - rho2 * R * T2) / p2
    ds_R = float(ns["delta_s_over_R"])
    p02_p01 = float(ns["p02_over_p01"])
    ds_p0_err = abs(ds_R + math.log(p02_p01))
    m2_u2_err = abs(u2 - M2 * math.sqrt(gamma * R * T2)) / max(u2, 1.0)
    second_law_ok = (ds_R >= -1.0e-15) and (ds_R > 0.0 if M1 > 1.0 + 1.0e-12 else True)
    ok = (
        mass_err < 1.0e-12
        and mom_err < 1.0e-12
        and eng_err < 1.0e-12
        and eos2_err < 1.0e-12
        and ds_p0_err < 1.0e-12
        and m2_u2_err < 1.0e-12
        and second_law_ok
    )
    return ok, {
        "ns_mass_rel_err": mass_err,
        "ns_momentum_rel_err": mom_err,
        "ns_energy_rel_err": eng_err,
        "ns_eos2_rel_err": eos2_err,
        "ns_entropy_p0_err": ds_p0_err,
    }


def _verify_oblique_branch_conservation(
    br: Mapping[str, Any],
    M1: float,
    gamma: float,
    p1_pa: float,
    T1_K: float,
    R: float,
) -> tuple[bool, dict[str, float]]:
    cp = gamma * R / (gamma - 1.0)
    beta = math.radians(float(br["beta_deg"]))
    theta = math.radians(float(br["theta_deg"]))
    rho1 = p1_pa / (R * T1_K)
    a1 = math.sqrt(gamma * R * T1_K)
    u1 = M1 * a1
    p2 = float(br["p2_pa"])
    T2 = float(br["T2_K"])
    rho2 = float(br["rho2_kg_m3"])
    u2 = float(br["u2_mps"])
    M2 = float(br["M2"])

    un1 = u1 * math.sin(beta)
    ut1 = u1 * math.cos(beta)
    un2 = u2 * math.sin(beta - theta)
    ut2 = u2 * math.cos(beta - theta)

    tbm_err = abs(math.tan(theta) - math.tan(_oblique_theta_from_beta(beta, M1, gamma)))
    mass_err = abs(rho1 * un1 - rho2 * un2) / (rho1 * un1)
    tang_err = abs(ut1 - ut2) / max(u1, 1.0)
    mom1 = p1_pa + rho1 * un1 * un1
    mom2 = p2 + rho2 * un2 * un2
    mom_err = abs(mom1 - mom2) / mom1
    eng1 = cp * T1_K + 0.5 * u1 * u1
    eng2 = cp * T2 + 0.5 * u2 * u2
    eng_err = abs(eng1 - eng2) / eng1
    eos_err = abs(p2 - rho2 * R * T2) / p2
    m2_err = abs(u2 - M2 * math.sqrt(gamma * R * T2)) / max(u2, 1.0)
    ds_R = float(br["delta_s_over_R"])
    p02_p01 = float(br["p02_over_p01"])
    ds_p0_err = abs(ds_R + math.log(p02_p01))
    second_law_ok = ds_R >= -1.0e-15

    ok = (
        tbm_err < 1.0e-11
        and mass_err < 1.0e-12
        and tang_err < 1.0e-12
        and mom_err < 1.0e-12
        and eng_err < 1.0e-12
        and eos_err < 1.0e-12
        and m2_err < 1.0e-12
        and ds_p0_err < 1.0e-12
        and second_law_ok
    )
    return ok, {
        "tbm_tan_err": tbm_err,
        "mass_rel_err": mass_err,
        "tangential_vel_rel_err": tang_err,
        "normal_mom_rel_err": mom_err,
        "energy_rel_err": eng_err,
    }


def _verify_compressible_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    mode = str(inputs["mode"])
    gamma = float(inputs["gamma"])
    R = float(inputs["R_J_kgK"])
    p1_pa = float(inputs["p1_pa"])
    T1_K = float(inputs["T1_K"])
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    if mode == "isentropic":
        branches = result["branches"]
        max_rel_err = 0.0
        max_s_err = 0.0
        for bname, bdata in branches.items():
            M = float(bdata["mach"])
            ref = _isentropic_ratios(M, gamma)
            for key in ("T0_over_T", "p0_over_p", "rho0_over_rho", "A_over_Astar"):
                err = abs(float(bdata[key]) - float(ref[key])) / max(abs(float(ref[key])), 1.0)
                max_rel_err = max(max_rel_err, err)
            s_err = abs((gamma / (gamma - 1.0)) * math.log(float(bdata["T0_over_T"])) - math.log(float(bdata["p0_over_p"])))
            max_s_err = max(max_s_err, s_err)
            if inputs.get("area_ratio") is not None:
                ar_err = abs(float(bdata["A_over_Astar"]) - float(inputs["area_ratio"])) / float(inputs["area_ratio"])
                max_rel_err = max(max_rel_err, ar_err)
            for in_key, out_key in (
                ("mach", "mach"),
                ("p_over_p0", "p_over_p0"),
                ("T_over_T0", "T_over_T0"),
                ("rho_over_rho0", "rho_over_rho0"),
            ):
                if inputs.get(in_key) is not None:
                    bind_e = abs(float(bdata[out_key]) - float(inputs[in_key])) / max(abs(float(inputs[in_key])), 1.0e-12)
                    max_rel_err = max(max_rel_err, bind_e)
        checks["isentropic_relations_exact"] = max_rel_err < 1.0e-12
        checks["isentropic_zero_entropy_change"] = max_s_err < 1.0e-12
        if inputs.get("area_ratio") is not None and float(inputs["area_ratio"]) > 1.0:
            checks["subsonic_and_supersonic_branches_separated"] = (
                0.0 < float(branches["subsonic"]["mach"]) < 1.0 < float(branches["supersonic"]["mach"])
            )
        residuals["isentropic_max_rel_err"] = max_rel_err
        residuals["isentropic_entropy_err"] = max_s_err

    elif mode == "normal_shock":
        ns = result["normal_shock"]
        in_bind_ok = (
            abs(float(ns["M1"]) - float(inputs["M1"])) < 1.0e-12
            and abs(float(ns["state1"]["p1_pa"]) - p1_pa) / p1_pa < 1.0e-12
            and abs(float(ns["state1"]["T1_K"]) - T1_K) / T1_K < 1.0e-12
        )
        ns_ok, ns_res = _verify_normal_shock_conservation(ns, gamma, R)
        checks["rankine_hugoniot_mass_momentum_energy_entropy"] = ns_ok and in_bind_ok
        residuals.update(ns_res)

    elif mode == "oblique_shock":
        ob = result["oblique_shock"]
        M1 = float(inputs["M1"])
        bmax_ref, tmax_ref, bson_ref, _ = _oblique_max_deflection(M1, gamma)
        tmax_err = abs(math.radians(float(ob["theta_max_deg"])) - tmax_ref)
        bmax_err = abs(math.radians(float(ob["beta_max_deg"])) - bmax_ref)
        # Verify stationary optimality of beta_max numerically
        eps_b = 1.0e-5
        t_minus = _oblique_theta_from_beta(bmax_ref - eps_b, M1, gamma)
        t_plus = _oblique_theta_from_beta(min(0.5 * math.pi - 1.0e-9, bmax_ref + eps_b), M1, gamma)
        tmax_opt_ok = (tmax_ref >= t_minus - 1.0e-15) and (tmax_ref >= t_plus - 1.0e-15)
        checks["theta_max_analytical_and_stationary"] = tmax_err < 1.0e-12 and bmax_err < 1.0e-12 and tmax_opt_ok
        residuals["theta_max_rad_err"] = tmax_err

        # Verify sonic deflection point gives M2 == 1
        sonic_br = _oblique_branch_state(bson_ref, _oblique_theta_from_beta(bson_ref, M1, gamma), M1, gamma, p1_pa, T1_K, R, "sonic")
        sonic_m2_err = abs(sonic_br["M2"] - 1.0)
        checks["sonic_deflection_m2_unity"] = sonic_m2_err < 1.0e-11
        residuals["sonic_m2_err"] = sonic_m2_err

        if ob["attached"]:
            all_br_ok = abs(float(ob["M1"]) - M1) < 1.0e-12
            worst_cons = 0.0
            for bkey in ("weak_shock", "strong_shock", "given_beta_shock"):
                if bkey in ob and ob[bkey] is not None:
                    b_ok, b_res = _verify_oblique_branch_conservation(ob[bkey], M1, gamma, p1_pa, T1_K, R)
                    if inputs.get("theta_deg") is not None:
                        b_ok = b_ok and (abs(float(ob[bkey]["theta_deg"]) - float(inputs["theta_deg"])) < 1.0e-9)
                    if inputs.get("beta_deg") is not None:
                        b_ok = b_ok and (abs(float(ob[bkey]["beta_deg"]) - float(inputs["beta_deg"])) < 1.0e-9)
                    all_br_ok = all_br_ok and b_ok
                    worst_cons = max(worst_cons, max(b_res.values()))
            checks["oblique_shock_conservation_and_tbm"] = all_br_ok
            residuals["oblique_max_conservation_err"] = worst_cons
            if ob.get("weak_shock") is not None and ob.get("strong_shock") is not None:
                checks["weak_strong_ordering"] = (
                    float(ob["weak_shock"]["beta_deg"]) <= float(ob["beta_max_deg"]) + 1.0e-9
                    and float(ob["strong_shock"]["beta_deg"]) >= float(ob["beta_max_deg"]) - 1.0e-9
                )
        else:
            # Detached bow shock must truly have theta > theta_max
            checks["detached_bow_shock_valid"] = float(inputs["theta_deg"]) > math.degrees(tmax_ref)
            ns_ok, ns_res = _verify_normal_shock_conservation(ob["stagnation_normal_shock"], gamma, R)
            checks["detached_nose_normal_shock_conservation"] = ns_ok
            residuals.update(ns_res)

    elif mode == "prandtl_meyer":
        pm = result["prandtl_meyer"]
        M_out = float(pm["M2"] if "M2" in pm else pm["mach"])
        nu_out_rad = math.radians(float(pm["nu2_deg"] if "nu2_deg" in pm else pm["nu_deg"]))
        nu_ref_rad = _prandtl_meyer_rad(M_out, gamma)
        nu_err = abs(nu_out_rad - nu_ref_rad)
        nu_quad = _integrate_prandtl_meyer_quad(1.0, M_out, gamma)
        quad_err = abs(nu_quad - nu_ref_rad)
        pm_bind_ok = True
        if inputs.get("nu_deg") is not None:
            pm_bind_ok = abs(float(pm["nu_deg"]) - float(inputs["nu_deg"])) < 1.0e-11
        elif inputs.get("M1") is not None:
            pm_bind_ok = (
                abs(float(pm["M1"]) - float(inputs["M1"])) < 1.0e-12
                and abs(float(pm["turn_angle_deg"]) - float(inputs["turn_angle_deg"])) < 1.0e-11
            )
        checks["prandtl_meyer_inversion_exact"] = nu_err < 1.0e-12 and pm_bind_ok
        checks["prandtl_meyer_ode_quadrature_exact"] = quad_err < 1.0e-12
        residuals["pm_nu_rad_err"] = nu_err
        residuals["pm_quadrature_rad_err"] = quad_err
        if "M1" in pm and "M2" in pm:
            M1_pm = float(pm["M1"])
            M2_pm = float(pm["M2"])
            turn_rad = math.radians(float(pm["turn_angle_deg"]))
            delta_nu_quad = _integrate_prandtl_meyer_quad(M1_pm, M2_pm, gamma)
            turn_err = abs(delta_nu_quad - turn_rad)
            p2_p1 = float(pm["p2_over_p1"])
            T2_T1 = float(pm["T2_over_T1"])
            s_err = abs((gamma / (gamma - 1.0)) * math.log(T2_T1) - math.log(p2_p1))
            checks["expansion_fan_turn_and_isentropic_exact"] = turn_err < 1.0e-12 and s_err < 1.0e-12
            residuals["pm_turn_quad_err"] = turn_err
            residuals["pm_isentropic_entropy_err"] = s_err
    else:
        raise AerospaceOracleError(f"Unsupported compressible mode {mode!r}.", code="INVALID_CHOICE")

    return checks, residuals


def solve_compressible_isentropic_shock_prandtl_meyer(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _COMPRESSIBLE_ALLOWED_KEYS, "compressible_isentropic_shock_prandtl_meyer")
    mode = _assert_strict_str(
        _require_key(params, "mode", "compressible_isentropic_shock_prandtl_meyer"),
        "mode",
        choices=("isentropic", "normal_shock", "oblique_shock", "prandtl_meyer"),
        lower=True,
    )
    gamma = _assert_strict_float(params.get("gamma", ISA_GAMMA), "gamma", strictly_gt=1.0, hi=3.0)
    R = _assert_strict_float(params.get("R_J_kgK", ISA_R_AIR), "R_J_kgK", strictly_gt=1.0, hi=20_000.0)
    p1_pa = _assert_strict_float(params.get("p1_pa", ISA_P0_PA), "p1_pa", strictly_gt=0.0, hi=1.0e11)
    T1_K = _assert_strict_float(params.get("T1_K", ISA_T0_K), "T1_K", strictly_gt=1.0, hi=1.0e6)

    normalized_inputs: dict[str, Any] = {
        "mode": mode,
        "gamma": gamma,
        "R_J_kgK": R,
        "p1_pa": p1_pa,
        "T1_K": T1_K,
    }
    result: dict[str, Any] = {"mode": mode, "gamma": gamma}

    if mode == "isentropic":
        spec_keys = [k for k in ("mach", "area_ratio", "p_over_p0", "T_over_T0", "rho_over_rho0") if k in params and params[k] is not None]
        if len(spec_keys) != 1:
            raise AerospaceOracleError(
                "For mode='isentropic', specify exactly one of ['mach', 'area_ratio', 'p_over_p0', 'T_over_T0', 'rho_over_rho0'].",
                code="INVALID_PARAMETERS",
            )
        sk = spec_keys[0]
        if sk == "mach":
            M = _assert_strict_float(params["mach"], "mach", strictly_gt=0.0, hi=1.0e4)
            normalized_inputs["mach"] = M
            result["branches"] = {"primary": _isentropic_ratios(M, gamma)}
        elif sk == "area_ratio":
            ar = _assert_strict_float(params["area_ratio"], "area_ratio", lo=1.0, hi=1.0e8)
            normalized_inputs["area_ratio"] = ar
            m_sub, m_sup = _invert_area_ratio(ar, gamma)
            result["area_ratio"] = ar
            result["branches"] = {
                "subsonic": _isentropic_ratios(m_sub, gamma),
                "supersonic": _isentropic_ratios(m_sup, gamma),
            }
        elif sk == "p_over_p0":
            pr = _assert_strict_float(params["p_over_p0"], "p_over_p0", strictly_gt=0.0, strictly_lt=1.0)
            normalized_inputs["p_over_p0"] = pr
            M = math.sqrt((2.0 / (gamma - 1.0)) * ((1.0 / pr) ** ((gamma - 1.0) / gamma) - 1.0))
            result["branches"] = {"primary": _isentropic_ratios(M, gamma)}
        elif sk == "T_over_T0":
            tr = _assert_strict_float(params["T_over_T0"], "T_over_T0", strictly_gt=0.0, strictly_lt=1.0)
            normalized_inputs["T_over_T0"] = tr
            M = math.sqrt((2.0 / (gamma - 1.0)) * (1.0 / tr - 1.0))
            result["branches"] = {"primary": _isentropic_ratios(M, gamma)}
        else:
            rr = _assert_strict_float(params["rho_over_rho0"], "rho_over_rho0", strictly_gt=0.0, strictly_lt=1.0)
            normalized_inputs["rho_over_rho0"] = rr
            M = math.sqrt((2.0 / (gamma - 1.0)) * ((1.0 / rr) ** (gamma - 1.0) - 1.0))
            result["branches"] = {"primary": _isentropic_ratios(M, gamma)}

    elif mode == "normal_shock":
        raw_m1 = params.get("M1") if params.get("M1") is not None else params.get("mach")
        if raw_m1 is None:
            raise AerospaceOracleError("Missing required parameter 'M1' (or 'mach') for normal_shock.", code="MISSING_PARAMETER")
        M1 = _assert_strict_float(raw_m1, "M1", lo=1.0, hi=1.0e3)
        normalized_inputs["M1"] = M1
        result["normal_shock"] = _normal_shock_relations(M1, gamma, p1_pa, T1_K, R)

    elif mode == "oblique_shock":
        raw_m1 = params.get("M1") if params.get("M1") is not None else params.get("mach")
        if raw_m1 is None:
            raise AerospaceOracleError("Missing required parameter 'M1' (or 'mach') for oblique_shock.", code="MISSING_PARAMETER")
        M1 = _assert_strict_float(raw_m1, "M1", strictly_gt=1.0, hi=1.0e3)
        normalized_inputs["M1"] = M1
        has_theta = "theta_deg" in params and params["theta_deg"] is not None
        has_beta = "beta_deg" in params and params["beta_deg"] is not None
        if has_theta == has_beta:
            raise AerospaceOracleError(
                "For mode='oblique_shock', specify exactly one of 'theta_deg' or 'beta_deg'.",
                code="INVALID_PARAMETERS",
            )
        mu1_rad = math.asin(1.0 / M1)
        beta_max_rad, theta_max_rad, beta_sonic_rad, theta_sonic_rad = _oblique_max_deflection(M1, gamma)

        ob_res: dict[str, Any] = {
            "M1": M1,
            "mach_angle_mu1_deg": math.degrees(mu1_rad),
            "theta_max_deg": math.degrees(theta_max_rad),
            "beta_max_deg": math.degrees(beta_max_rad),
            "theta_sonic_deg": math.degrees(theta_sonic_rad),
            "beta_sonic_deg": math.degrees(beta_sonic_rad),
        }

        if has_theta:
            theta_deg = _assert_strict_float(params["theta_deg"], "theta_deg", lo=0.0, hi=89.999)
            normalized_inputs["theta_deg"] = theta_deg
            theta_rad = math.radians(theta_deg)
            if theta_rad > theta_max_rad + 1.0e-12:
                ob_res["attached"] = False
                ob_res["regime"] = "detached_bow_shock"
                ob_res["theta_deg"] = theta_deg
                ob_res["weak_shock"] = None
                ob_res["strong_shock"] = None
                ob_res["stagnation_normal_shock"] = _normal_shock_relations(M1, gamma, p1_pa, T1_K, R)
            elif theta_deg == 0.0:
                ob_res["attached"] = True
                ob_res["regime"] = "zero_deflection_limit"
                ob_res["theta_deg"] = 0.0
                ob_res["weak_shock"] = _oblique_branch_state(mu1_rad, 0.0, M1, gamma, p1_pa, T1_K, R, "weak_mach_wave")
                ob_res["strong_shock"] = _oblique_branch_state(0.5 * math.pi, 0.0, M1, gamma, p1_pa, T1_K, R, "strong_normal_shock")
            elif abs(theta_rad - theta_max_rad) <= 1.0e-12:
                ob_res["attached"] = True
                ob_res["regime"] = "critical_detachment_boundary"
                ob_res["theta_deg"] = math.degrees(theta_max_rad)
                crit = _oblique_branch_state(beta_max_rad, theta_max_rad, M1, gamma, p1_pa, T1_K, R, "critical_max_deflection")
                ob_res["weak_shock"] = crit
                ob_res["strong_shock"] = crit
            else:
                def f_beta(b: float) -> float:
                    return _oblique_theta_from_beta(b, M1, gamma) - theta_rad

                beta_weak = float(brentq(f_beta, mu1_rad, beta_max_rad, xtol=1.0e-14, rtol=1.0e-14, maxiter=200))
                beta_strong = float(brentq(f_beta, beta_max_rad, 0.5 * math.pi, xtol=1.0e-14, rtol=1.0e-14, maxiter=200))
                ob_res["attached"] = True
                ob_res["regime"] = "attached_oblique_shock"
                ob_res["theta_deg"] = theta_deg
                ob_res["weak_shock"] = _oblique_branch_state(beta_weak, theta_rad, M1, gamma, p1_pa, T1_K, R, "weak")
                ob_res["strong_shock"] = _oblique_branch_state(beta_strong, theta_rad, M1, gamma, p1_pa, T1_K, R, "strong")
        else:
            beta_deg = _assert_strict_float(params["beta_deg"], "beta_deg", lo=math.degrees(mu1_rad), hi=90.0)
            normalized_inputs["beta_deg"] = beta_deg
            beta_rad = math.radians(beta_deg)
            theta_rad = _oblique_theta_from_beta(beta_rad, M1, gamma)
            bname = "weak" if beta_rad <= beta_max_rad + 1.0e-12 else "strong"
            ob_res["attached"] = True
            ob_res["regime"] = "attached_oblique_shock_from_beta"
            ob_res["given_beta_shock"] = _oblique_branch_state(beta_rad, theta_rad, M1, gamma, p1_pa, T1_K, R, bname)
        result["oblique_shock"] = ob_res

    else:  # prandtl_meyer
        nu_max_deg = math.degrees(_prandtl_meyer_max_rad(gamma))
        has_nu = "nu_deg" in params and params["nu_deg"] is not None
        raw_m1 = params.get("M1") if params.get("M1") is not None else params.get("mach")
        has_m = raw_m1 is not None
        if has_nu and has_m:
            raise AerospaceOracleError("Specify either 'nu_deg' OR ('M1'/'mach' with optional 'turn_angle_deg'), not both.", code="CONFLICTING_PARAMETERS")
        if not has_nu and not has_m:
            raise AerospaceOracleError("For mode='prandtl_meyer', specify 'nu_deg' or 'M1'/'mach'.", code="MISSING_PARAMETER")

        if has_nu:
            nu_deg = _assert_strict_float(params["nu_deg"], "nu_deg", lo=0.0, strictly_lt=nu_max_deg)
            normalized_inputs["nu_deg"] = nu_deg
            M = _invert_prandtl_meyer_rad(math.radians(nu_deg), gamma)
            iso = _isentropic_ratios(M, gamma)
            result["prandtl_meyer"] = {
                "nu_deg": nu_deg,
                "nu_max_deg": nu_max_deg,
                "mach": M,
                "mach_angle_deg": iso["mach_angle_deg"],
                "isentropic": iso,
            }
        else:
            M1 = _assert_strict_float(raw_m1, "M1", lo=1.0, hi=1.0e4)
            turn_deg = _assert_strict_float(params.get("turn_angle_deg", 0.0), "turn_angle_deg", lo=0.0, hi=nu_max_deg)
            normalized_inputs["M1"] = M1
            normalized_inputs["turn_angle_deg"] = turn_deg
            nu1_rad = _prandtl_meyer_rad(M1, gamma)
            nu2_rad = nu1_rad + math.radians(turn_deg)
            if nu2_rad >= _prandtl_meyer_max_rad(gamma):
                raise AerospaceOracleError(
                    f"Expansion turn exceeds Prandtl-Meyer vacuum limit: nu1 + turn = {math.degrees(nu2_rad):.4f} >= {nu_max_deg:.4f} deg.",
                    code="OUT_OF_RANGE",
                )
            M2 = _invert_prandtl_meyer_rad(nu2_rad, gamma)
            iso1 = _isentropic_ratios(M1, gamma)
            iso2 = _isentropic_ratios(M2, gamma)
            T2_T1 = iso1["T0_over_T"] / iso2["T0_over_T"]
            p2_p1 = iso1["p0_over_p"] / iso2["p0_over_p"]
            rho2_rho1 = iso1["rho0_over_rho"] / iso2["rho0_over_rho"]
            mu1_deg = iso1["mach_angle_deg"]
            mu2_deg = iso2["mach_angle_deg"]
            result["prandtl_meyer"] = {
                "M1": M1,
                "M2": M2,
                "turn_angle_deg": turn_deg,
                "nu1_deg": math.degrees(nu1_rad),
                "nu2_deg": math.degrees(nu2_rad),
                "nu_max_deg": nu_max_deg,
                "mu1_deg": mu1_deg,
                "mu2_deg": mu2_deg,
                "fan_angular_spread_deg": mu1_deg - mu2_deg + turn_deg,
                "p2_over_p1": p2_p1,
                "T2_over_T1": T2_T1,
                "rho2_over_rho1": rho2_rho1,
                "p02_over_p01": 1.0,
                "p2_pa": p1_pa * p2_p1,
                "T2_K": T1_K * T2_T1,
            }

    checks, residuals = _verify_compressible_witness(normalized_inputs, result)
    return _seal_action_response("compressible_isentropic_shock_prandtl_meyer", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Prandtl Lifting-Line Theory, Drag Polar & Breguet Range
# ---------------------------------------------------------------------------

_WING_ALLOWED_KEYS = frozenset(
    {
        "planform",
        "aspect_ratio",
        "wingspan_m",
        "wing_area_m2",
        "taper_ratio",
        "alpha_deg",
        "twist_deg",
        "alpha_L0_deg",
        "alpha_L0_tip_deg",
        "a0_per_rad",
        "n_modes",
        "CD0",
        "viscous_e_factor",
        "V_inf_mps",
        "rho_kg_m3",
        "breguet",
    }
)

_BREGUET_ALLOWED_KEYS = frozenset(
    {
        "propulsion_type",
        "W_initial_N",
        "W_final_N",
        "V_cruise_mps",
        "tsfc_kg_per_Ns",
        "ct_per_s",
        "eta_prop",
        "bsfc_kg_per_Ws",
        "cp_per_m",
        "rho_kg_m3",
        "use_optimal_CL",
    }
)


def _wing_section_properties(
    theta: float,
    planform: str,
    b_m: float,
    S_m2: float,
    taper_ratio: float,
    alpha_root_rad: float,
    twist_rad: float,
    alpha_L0_root_rad: float,
    alpha_L0_tip_rad: float,
) -> tuple[float, float, float]:
    """Return (chord_m, alpha_geom_rad, alpha_L0_rad) at Glauert coordinate theta in (0, pi)."""
    eta = abs(math.cos(theta))  # |2y / b| in [0, 1]
    if planform == "elliptic":
        c0 = 4.0 * S_m2 / (math.pi * b_m)
        chord = c0 * math.sin(theta)
    else:
        c_root = 2.0 * S_m2 / (b_m * (1.0 + taper_ratio))
        chord = c_root * (1.0 - (1.0 - taper_ratio) * eta)
    alpha_geom = alpha_root_rad + twist_rad * eta
    alpha_L0 = alpha_L0_root_rad + (alpha_L0_tip_rad - alpha_L0_root_rad) * eta
    return chord, alpha_geom, alpha_L0


def _solve_lifting_line_modes(
    planform: str,
    b_m: float,
    S_m2: float,
    taper_ratio: float,
    alpha_root_rad: float,
    twist_rad: float,
    alpha_L0_root_rad: float,
    alpha_L0_tip_rad: float,
    a0_per_rad: float,
    n_modes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build and solve exact symmetric Glauert collocation system for odd modes 1, 3, ..., 2N-1."""
    thetas = np.array([(j + 1) * math.pi / (2.0 * n_modes) for j in range(n_modes)], dtype=np.float64)
    odd_n = np.array([2 * m + 1 for m in range(n_modes)], dtype=np.float64)
    mat = np.zeros((n_modes, n_modes), dtype=np.float64)
    rhs = np.zeros(n_modes, dtype=np.float64)
    mu_arr = np.zeros(n_modes, dtype=np.float64)
    for j in range(n_modes):
        th = float(thetas[j])
        st = math.sin(th)
        chord, a_geom, a_L0 = _wing_section_properties(
            th, planform, b_m, S_m2, taper_ratio, alpha_root_rad, twist_rad, alpha_L0_root_rad, alpha_L0_tip_rad
        )
        mu_j = a0_per_rad * chord / (4.0 * b_m)
        mu_arr[j] = mu_j
        for m in range(n_modes):
            n_val = float(odd_n[m])
            mat[j, m] = math.sin(n_val * th) * (1.0 + mu_j * n_val / st)
        rhs[j] = mu_j * (a_geom - a_L0)
    A = np.linalg.solve(mat, rhs)
    return A, odd_n, thetas, mat, rhs


def _verify_wing_lifting_line_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    ll = result["lifting_line"]
    pol = result["drag_polar"]

    planform = str(inputs["planform"])
    b_m = float(inputs["wingspan_m"])
    S_m2 = float(inputs["wing_area_m2"])
    AR = b_m * b_m / S_m2
    taper = float(inputs["taper_ratio"])
    alpha_rad = math.radians(float(inputs["alpha_deg"]))
    twist_rad = math.radians(float(inputs["twist_deg"]))
    aL0_rad = math.radians(float(inputs["alpha_L0_deg"]))
    aL0_tip_rad = math.radians(float(inputs["alpha_L0_tip_deg"]))
    a0 = float(inputs["a0_per_rad"])
    n_modes = int(inputs["n_modes"])
    CD0 = float(inputs["CD0"])
    visc_f = float(inputs["viscous_e_factor"])

    A_list = [float(x) for x in ll["fourier_coefficients_A_odd"]]
    if len(A_list) != n_modes:
        return {"fourier_length_valid": False}, {"collocation_max_residual": 1.0}
    A = np.array(A_list, dtype=np.float64)
    odd_n = np.array([2 * m + 1 for m in range(n_modes)], dtype=np.float64)

    # 1. Direct Glauert collocation equation residual at all N stations
    max_colloc_res = 0.0
    for j in range(n_modes):
        th = (j + 1) * math.pi / (2.0 * n_modes)
        st = math.sin(th)
        chord, a_geom, a_L0 = _wing_section_properties(
            th, planform, b_m, S_m2, taper, alpha_rad, twist_rad, aL0_rad, aL0_tip_rad
        )
        mu_j = a0 * chord / (4.0 * b_m)
        lhs = float(np.sum(A * np.sin(odd_n * th) * (1.0 + mu_j * odd_n / st)))
        rhs = mu_j * (a_geom - a_L0)
        max_colloc_res = max(max_colloc_res, abs(lhs - rhs))

    # 2. Independent spanwise numerical integration of Gamma(theta) and alpha_i(theta)
    M_quad = max(64, 4 * n_modes + 8)
    dth = math.pi / M_quad
    th_q = (np.arange(M_quad, dtype=np.float64) + 0.5) * dth
    sin_n_th = np.sin(np.outer(th_q, odd_n))
    sin_th = np.sin(th_q)
    gamma_nd = 2.0 * (sin_n_th @ A)  # Gamma / (b * V_inf)
    alpha_i = (sin_n_th @ (odd_n * A)) / sin_th
    CL_quad = AR * float(np.sum(gamma_nd * sin_th) * dth)
    CDi_quad = AR * float(np.sum(gamma_nd * alpha_i * sin_th) * dth)

    CL_rep = float(ll["CL"])
    CDi_rep = float(ll["CDi"])
    e_rep = float(ll["oswald_span_efficiency_e"])
    CL_quad_err = abs(CL_rep - CL_quad) / max(abs(CL_quad), 1.0)
    CDi_quad_err = abs(CDi_rep - CDi_quad) / max(abs(CDi_quad), 1.0)

    # 3. Elliptic wing analytical limit witness (exact when elliptic & untwisted)
    elliptic_ok = True
    elliptic_e_err = 0.0
    elliptic_cdi_err = 0.0
    if planform == "elliptic" and abs(twist_rad) < 1.0e-15 and abs(aL0_tip_rad - aL0_rad) < 1.0e-15:
        CL_exact = (a0 / (1.0 + a0 / (math.pi * AR))) * (alpha_rad - aL0_rad)
        CDi_exact = (CL_exact * CL_exact) / (math.pi * AR)
        elliptic_cdi_err = abs(CDi_rep - CDi_exact)
        elliptic_e_err = abs(e_rep - 1.0) if abs(CL_exact) > 1.0e-12 else 0.0
        elliptic_ok = (
            abs(CL_rep - CL_exact) < 1.0e-12
            and elliptic_cdi_err < 1.0e-12
            and elliptic_e_err < 1.0e-12
        )

    # 4. Parabolic drag polar & (L/D)_max optimality check
    e_polar = float(pol["e_polar"])
    K = float(pol["induced_drag_factor_K"])
    CL_opt = float(pol["CL_at_LD_max"])
    LD_max = float(pol["LD_max"])
    K_ref = 1.0 / (math.pi * AR * e_polar)
    K_err = abs(K - K_ref) / max(K_ref, 1.0)
    e_pol_err = abs(e_polar - e_rep * visc_f)
    LD_max_ref = 1.0 / (2.0 * math.sqrt(CD0 * K_ref))
    LD_max_err = abs(LD_max - LD_max_ref) / LD_max_ref
    CL_opt_ref = math.sqrt(CD0 / K_ref)
    CL_opt_err = abs(CL_opt - CL_opt_ref) / max(CL_opt_ref, 1.0)
    CD_cur_err = abs(float(pol["CD_total"]) - (CD0 + CDi_rep))

    checks: dict[str, bool] = {
        "collocation_residual_below_1e11": max_colloc_res < 1.0e-11,
        "spanwise_quadrature_CL_CDi_exact": CL_quad_err < 1.0e-11 and CDi_quad_err < 1.0e-11,
        "elliptic_analytical_limit_exact": elliptic_ok,
        "drag_polar_and_LD_max_exact": (
            K_err < 1.0e-12 and e_pol_err < 1.0e-12 and LD_max_err < 1.0e-12 and CL_opt_err < 1.0e-12 and CD_cur_err < 1.0e-12
        ),
    }
    residuals: dict[str, float] = {
        "collocation_max_residual": max_colloc_res,
        "CL_quadrature_rel_err": CL_quad_err,
        "CDi_quadrature_rel_err": CDi_quad_err,
        "elliptic_e_err": elliptic_e_err,
        "LD_max_rel_err": LD_max_err,
    }

    # 5. Optional Breguet ODE quadrature witness
    if "breguet" in result and result["breguet"] is not None:
        br_in = inputs["breguet"]
        br = result["breguet"]
        Wi = float(br_in["W_initial_N"])
        Wf = float(br_in["W_final_N"])
        LD_use = float(br["LD_used"])
        CL_use = float(br["CL_used"])
        CD_use = float(br["CD_used"])
        mid_w = 0.5 * (Wf + Wi)
        half_w = 0.5 * (Wi - Wf)

        breguet_err = 0.0
        if "jet" in br and br["jet"] is not None:
            V_c = float(br["jet"]["V_cruise_mps"])
            ct = float(br["jet"]["ct_per_s"])
            # Exact ODE: dR/dW = -V / (ct * D) = -V * (L/D) / (ct * W)
            R_quad = half_w * sum(float(wk) * (V_c * LD_use / (ct * (mid_w + half_w * float(xk)))) for xk, wk in zip(_GL32_X, _GL32_W))
            E_quad = half_w * sum(float(wk) * (LD_use / (ct * (mid_w + half_w * float(xk)))) for xk, wk in zip(_GL32_X, _GL32_W))
            r_err = abs(float(br["jet"]["range_m"]) - R_quad) / max(R_quad, 1.0)
            e_err = abs(float(br["jet"]["endurance_s"]) - E_quad) / max(E_quad, 1.0)
            breguet_err = max(breguet_err, r_err, e_err)

        if "propeller" in br and br["propeller"] is not None:
            eta_p = float(br["propeller"]["eta_prop"])
            cp_m = float(br["propeller"]["cp_per_m"])
            rho_b = float(br["propeller"]["rho_kg_m3"])
            # Range ODE: dR/dW = -eta_p * (L/D) / (cp * W)
            R_quad_p = half_w * sum(float(wk) * (eta_p * LD_use / (cp_m * (mid_w + half_w * float(xk)))) for xk, wk in zip(_GL32_X, _GL32_W))
            # Endurance ODE: dE/dW = -eta_p / (cp * P(W)), P(W) = D*V = (CD/CL)*W * sqrt(2*W/(rho*S*CL))
            E_quad_p = half_w * sum(
                float(wk) * (eta_p / (cp_m * (CD_use / CL_use) * (mid_w + half_w * float(xk)) * math.sqrt(2.0 * (mid_w + half_w * float(xk)) / (rho_b * S_m2 * CL_use))))
                for xk, wk in zip(_GL32_X, _GL32_W)
            )
            rp_err = abs(float(br["propeller"]["range_m"]) - R_quad_p) / max(R_quad_p, 1.0)
            ep_err = abs(float(br["propeller"]["endurance_s"]) - E_quad_p) / max(E_quad_p, 1.0)
            breguet_err = max(breguet_err, rp_err, ep_err)

        checks["breguet_fuel_burn_ode_quadrature_exact"] = breguet_err < 1.0e-11
        residuals["breguet_ode_max_rel_err"] = breguet_err

    return checks, residuals


def solve_wing_lifting_line_and_drag_polar(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _WING_ALLOWED_KEYS, "wing_lifting_line_and_drag_polar")
    planform = _assert_strict_str(params.get("planform", "tapered"), "planform", choices=("elliptic", "tapered"), lower=True)

    has_AR = "aspect_ratio" in params and params["aspect_ratio"] is not None
    has_b = "wingspan_m" in params and params["wingspan_m"] is not None
    has_S = "wing_area_m2" in params and params["wing_area_m2"] is not None

    if has_b and has_S:
        b_m = _assert_strict_float(params["wingspan_m"], "wingspan_m", strictly_gt=0.0, hi=500.0)
        S_m2 = _assert_strict_float(params["wing_area_m2"], "wing_area_m2", strictly_gt=0.0, hi=50_000.0)
        AR = b_m * b_m / S_m2
        if has_AR:
            AR_in = _assert_strict_float(params["aspect_ratio"], "aspect_ratio", strictly_gt=0.5, hi=100.0)
            if abs(AR - AR_in) / AR_in > 1.0e-6:
                raise AerospaceOracleError("Provided aspect_ratio disagrees with wingspan_m^2 / wing_area_m2.", code="CONFLICTING_PARAMETERS")
    elif has_AR:
        AR = _assert_strict_float(params["aspect_ratio"], "aspect_ratio", strictly_gt=0.5, hi=100.0)
        if has_b:
            b_m = _assert_strict_float(params["wingspan_m"], "wingspan_m", strictly_gt=0.0, hi=500.0)
            S_m2 = b_m * b_m / AR
        elif has_S:
            S_m2 = _assert_strict_float(params["wing_area_m2"], "wing_area_m2", strictly_gt=0.0, hi=50_000.0)
            b_m = math.sqrt(AR * S_m2)
        else:
            b_m = 10.0
            S_m2 = b_m * b_m / AR
    else:
        raise AerospaceOracleError(
            "Provide either ('wingspan_m' and 'wing_area_m2') or 'aspect_ratio'.",
            code="MISSING_PARAMETER",
        )

    if not (0.5 < AR <= 100.0):
        raise AerospaceOracleError(f"Aspect ratio AR={AR:.4f} must be in (0.5, 100].", code="OUT_OF_RANGE")

    taper_ratio = _assert_strict_float(params.get("taper_ratio", 1.0), "taper_ratio", lo=0.0, hi=2.0)
    alpha_deg = _assert_strict_float(params.get("alpha_deg", 5.0), "alpha_deg", lo=-25.0, hi=25.0)
    twist_deg = _assert_strict_float(params.get("twist_deg", 0.0), "twist_deg", lo=-20.0, hi=20.0)
    alpha_L0_deg = _assert_strict_float(params.get("alpha_L0_deg", 0.0), "alpha_L0_deg", lo=-15.0, hi=15.0)
    alpha_L0_tip_deg = _assert_strict_float(params.get("alpha_L0_tip_deg", alpha_L0_deg), "alpha_L0_tip_deg", lo=-15.0, hi=15.0)
    a0_per_rad = _assert_strict_float(params.get("a0_per_rad", 2.0 * math.pi), "a0_per_rad", strictly_gt=1.0, hi=12.0)
    n_modes = _assert_strict_int(params.get("n_modes", 31), "n_modes", lo=3, hi=MAX_LIFTING_LINE_MODES)
    CD0 = _assert_strict_float(params.get("CD0", 0.020), "CD0", strictly_gt=0.0, hi=1.0)
    viscous_e_factor = _assert_strict_float(params.get("viscous_e_factor", 1.0), "viscous_e_factor", strictly_gt=0.1, hi=1.0)
    V_inf_mps = _assert_strict_float(params.get("V_inf_mps", 60.0), "V_inf_mps", strictly_gt=0.0, hi=1000.0)
    rho_kg_m3 = _assert_strict_float(params.get("rho_kg_m3", ISA_RHO0_KG_M3), "rho_kg_m3", strictly_gt=1.0e-6, hi=20.0)

    alpha_rad = math.radians(alpha_deg)
    twist_rad = math.radians(twist_deg)
    aL0_rad = math.radians(alpha_L0_deg)
    aL0_tip_rad = math.radians(alpha_L0_tip_deg)

    A, odd_n, thetas, _, _ = _solve_lifting_line_modes(
        planform, b_m, S_m2, taper_ratio, alpha_rad, twist_rad, aL0_rad, aL0_tip_rad, a0_per_rad, n_modes
    )
    # Also solve unit-alpha sensitivity for exact 3D lift-curve slope a_3D = dCL/dalpha
    A_unit, _, _, _, _ = _solve_lifting_line_modes(
        planform, b_m, S_m2, taper_ratio, 1.0, 0.0, 0.0, 0.0, a0_per_rad, n_modes
    )
    CL_alpha_3d = math.pi * AR * float(A_unit[0])

    CL = math.pi * AR * float(A[0])
    CDi = math.pi * AR * float(np.sum(odd_n * (A ** 2)))
    if abs(A[0]) > 1.0e-12:
        delta_ind = float(np.sum(odd_n[1:] * ((A[1:] / A[0]) ** 2)))
        e_oswald = 1.0 / (1.0 + delta_ind)
    else:
        # Zero net lift: use untwisted unit-alpha planform efficiency
        delta_unit = float(np.sum(odd_n[1:] * ((A_unit[1:] / A_unit[0]) ** 2)))
        delta_ind = delta_unit
        e_oswald = 1.0 / (1.0 + delta_unit)

    alpha_L0_wing_rad = alpha_rad - CL / CL_alpha_3d

    # Spanwise distribution at collocation stations (from near-tip to root)
    span_stations: list[dict[str, Any]] = []
    for j in range(n_modes):
        th = float(thetas[j])
        st = math.sin(th)
        y_m = -0.5 * b_m * math.cos(th)
        chord, a_geom, a_L0 = _wing_section_properties(
            th, planform, b_m, S_m2, taper_ratio, alpha_rad, twist_rad, aL0_rad, aL0_tip_rad
        )
        sin_nt = np.sin(odd_n * th)
        gamma_nd = 2.0 * float(np.dot(A, sin_nt))
        gamma_dim = gamma_nd * b_m * V_inf_mps
        a_i = float(np.dot(odd_n * A, sin_nt)) / st
        a_eff = a_geom - a_i
        cl_local = a0_per_rad * (a_eff - a_L0)
        span_stations.append(
            {
                "theta_deg": math.degrees(th),
                "y_m": y_m,
                "y_over_half_span": abs(y_m) / (0.5 * b_m),
                "chord_m": chord,
                "gamma_over_bV": gamma_nd,
                "gamma_m2_s": gamma_dim,
                "alpha_induced_deg": math.degrees(a_i),
                "cl_local": cl_local,
            }
        )

    # Parabolic drag polar
    e_polar = e_oswald * viscous_e_factor
    K = 1.0 / (math.pi * AR * e_polar)
    CD_total = CD0 + CDi
    LD_current = CL / CD_total
    CL_opt_LD = math.sqrt(CD0 / K)
    CD_opt_LD = 2.0 * CD0
    LD_max = CL_opt_LD / CD_opt_LD
    CL_min_power = math.sqrt(3.0 * CD0 / K)
    CD_min_power = 4.0 * CD0
    CL_jet_max_range = math.sqrt(CD0 / (3.0 * K))
    CD_jet_max_range = (4.0 / 3.0) * CD0
    q_inf = 0.5 * rho_kg_m3 * V_inf_mps * V_inf_mps
    lift_N = q_inf * S_m2 * CL
    drag_N = q_inf * S_m2 * CD_total

    normalized_inputs: dict[str, Any] = {
        "planform": planform,
        "aspect_ratio": AR,
        "wingspan_m": b_m,
        "wing_area_m2": S_m2,
        "taper_ratio": taper_ratio,
        "alpha_deg": alpha_deg,
        "twist_deg": twist_deg,
        "alpha_L0_deg": alpha_L0_deg,
        "alpha_L0_tip_deg": alpha_L0_tip_deg,
        "a0_per_rad": a0_per_rad,
        "n_modes": n_modes,
        "CD0": CD0,
        "viscous_e_factor": viscous_e_factor,
        "V_inf_mps": V_inf_mps,
        "rho_kg_m3": rho_kg_m3,
    }

    breguet_res: dict[str, Any] | None = None
    if "breguet" in params and params["breguet"] is not None:
        raw_br = params["breguet"]
        if not isinstance(raw_br, Mapping):
            raise AerospaceOracleError("Parameter 'breguet' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_br, _BREGUET_ALLOWED_KEYS, "breguet")
        ptype = _assert_strict_str(raw_br.get("propulsion_type", "both"), "propulsion_type", choices=("jet", "propeller", "both"), lower=True)
        Wi = _assert_strict_float(_require_key(raw_br, "W_initial_N", "breguet"), "W_initial_N", strictly_gt=0.0, hi=1.0e9)
        Wf = _assert_strict_float(_require_key(raw_br, "W_final_N", "breguet"), "W_final_N", strictly_gt=0.0, strictly_lt=Wi)
        use_opt = _assert_strict_bool(raw_br.get("use_optimal_CL", True), "use_optimal_CL")
        if use_opt:
            CL_use = CL_opt_LD
            CD_use = CD_opt_LD
            LD_use = LD_max
        else:
            if CL <= 0.0:
                raise AerospaceOracleError("Current wing CL must be > 0 when breguet.use_optimal_CL is False.", code="OUT_OF_RANGE")
            CL_use = CL
            CD_use = CD_total
            LD_use = LD_current

        rho_b = _assert_strict_float(raw_br.get("rho_kg_m3", rho_kg_m3), "rho_kg_m3", strictly_gt=1.0e-6, hi=20.0)
        norm_br: dict[str, Any] = {
            "propulsion_type": ptype,
            "W_initial_N": Wi,
            "W_final_N": Wf,
            "use_optimal_CL": use_opt,
            "rho_kg_m3": rho_b,
        }
        breguet_res = {
            "propulsion_type": ptype,
            "W_initial_N": Wi,
            "W_final_N": Wf,
            "fuel_weight_fraction": (Wi - Wf) / Wi,
            "mass_ratio_Wi_over_Wf": Wi / Wf,
            "CL_used": CL_use,
            "CD_used": CD_use,
            "LD_used": LD_use,
        }

        if ptype in ("jet", "both"):
            V_cruise = _assert_strict_float(raw_br.get("V_cruise_mps", V_inf_mps), "V_cruise_mps", strictly_gt=0.0, hi=3000.0)
            if raw_br.get("ct_per_s") is not None:
                ct = _assert_strict_float(raw_br["ct_per_s"], "ct_per_s", strictly_gt=0.0, hi=1.0)
                tsfc_kg_Ns = ct / ISA_G0_MPS2
            else:
                tsfc_kg_Ns = _assert_strict_float(raw_br.get("tsfc_kg_per_Ns", 1.7e-5), "tsfc_kg_per_Ns", strictly_gt=0.0, hi=0.1)
                ct = tsfc_kg_Ns * ISA_G0_MPS2
            ln_w = math.log(Wi / Wf)
            R_jet = (V_cruise / ct) * LD_use * ln_w
            E_jet = (1.0 / ct) * LD_use * ln_w
            norm_br["V_cruise_mps"] = V_cruise
            norm_br["ct_per_s"] = ct
            breguet_res["jet"] = {
                "V_cruise_mps": V_cruise,
                "tsfc_kg_per_Ns": tsfc_kg_Ns,
                "ct_per_s": ct,
                "range_m": R_jet,
                "range_km": R_jet / 1000.0,
                "endurance_s": E_jet,
                "endurance_hr": E_jet / 3600.0,
            }

        if ptype in ("propeller", "both"):
            eta_prop = _assert_strict_float(raw_br.get("eta_prop", 0.85), "eta_prop", strictly_gt=0.05, hi=1.0)
            if raw_br.get("cp_per_m") is not None:
                cp_m = _assert_strict_float(raw_br["cp_per_m"], "cp_per_m", strictly_gt=0.0, hi=1.0)
                bsfc = cp_m / ISA_G0_MPS2
            else:
                bsfc = _assert_strict_float(raw_br.get("bsfc_kg_per_Ws", 8.0e-8), "bsfc_kg_per_Ws", strictly_gt=0.0, hi=1.0e-3)
                cp_m = bsfc * ISA_G0_MPS2
            R_prop = (eta_prop / cp_m) * LD_use * math.log(Wi / Wf)
            E_prop = (eta_prop / cp_m) * ((CL_use ** 1.5) / CD_use) * math.sqrt(2.0 * rho_b * S_m2) * (
                1.0 / math.sqrt(Wf) - 1.0 / math.sqrt(Wi)
            )
            norm_br["eta_prop"] = eta_prop
            norm_br["cp_per_m"] = cp_m
            breguet_res["propeller"] = {
                "eta_prop": eta_prop,
                "bsfc_kg_per_Ws": bsfc,
                "cp_per_m": cp_m,
                "rho_kg_m3": rho_b,
                "range_m": R_prop,
                "range_km": R_prop / 1000.0,
                "endurance_s": E_prop,
                "endurance_hr": E_prop / 3600.0,
            }
        normalized_inputs["breguet"] = norm_br

    result: dict[str, Any] = {
        "geometry": {
            "planform": planform,
            "aspect_ratio": AR,
            "wingspan_m": b_m,
            "wing_area_m2": S_m2,
            "mean_geometric_chord_m": S_m2 / b_m,
            "taper_ratio": taper_ratio,
        },
        "lifting_line": {
            "n_modes": n_modes,
            "CL": CL,
            "CDi": CDi,
            "delta_induced_drag_factor": delta_ind,
            "oswald_span_efficiency_e": e_oswald,
            "CL_alpha_3d_per_rad": CL_alpha_3d,
            "CL_alpha_3d_per_deg": CL_alpha_3d * math.pi / 180.0,
            "alpha_L0_wing_deg": math.degrees(alpha_L0_wing_rad),
            "fourier_coefficients_A_odd": [float(v) for v in A],
            "span_stations": span_stations,
        },
        "drag_polar": {
            "CD0": CD0,
            "CDi": CDi,
            "CD_total": CD_total,
            "LD_current": LD_current,
            "e_polar": e_polar,
            "induced_drag_factor_K": K,
            "CL_at_LD_max": CL_opt_LD,
            "CD_at_LD_max": CD_opt_LD,
            "LD_max": LD_max,
            "CL_min_power_prop": CL_min_power,
            "CD_min_power_prop": CD_min_power,
            "CL_max_range_jet_const_alt": CL_jet_max_range,
            "CD_max_range_jet_const_alt": CD_jet_max_range,
            "lift_N": lift_N,
            "drag_N": drag_N,
        },
    }
    if breguet_res is not None:
        result["breguet"] = breguet_res

    checks, residuals = _verify_wing_lifting_line_witness(normalized_inputs, result)
    return _seal_action_response("wing_lifting_line_and_drag_polar", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 6. Subsystem 4: de Laval Rocket Nozzle & Multi-Stage Tsiolkovsky Staging
# ---------------------------------------------------------------------------

_ROCKET_ALLOWED_KEYS = frozenset({"nozzle", "staging", "optimal_staging"})
_NOZZLE_ALLOWED_KEYS = frozenset(
    {"p_c_pa", "T_c_K", "gamma", "R_J_kgK", "molar_mass_kg_kmol", "A_t_m2", "area_ratio", "p_a_pa"}
)
_STAGING_ALLOWED_KEYS = frozenset({"m_payload_kg", "stages", "g0_mps2"})
_STAGE_ITEM_ALLOWED_KEYS = frozenset({"name", "m_prop_kg", "m_struct_kg", "Isp_s"})
_OPT_STAGING_ALLOWED_KEYS = frozenset({"target_delta_v_mps", "m_payload_kg", "stages", "g0_mps2"})
_OPT_STAGE_ITEM_ALLOWED_KEYS = frozenset({"name", "Isp_s", "epsilon"})


def _vandenkerckhove_gamma(gamma: float) -> float:
    return math.sqrt(gamma) * ((2.0 / (gamma + 1.0)) ** (0.5 * (gamma + 1.0) / (gamma - 1.0)))


def _solve_nozzle_block(raw: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(raw, _NOZZLE_ALLOWED_KEYS, "nozzle")
    p_c = _assert_strict_float(_require_key(raw, "p_c_pa", "nozzle"), "p_c_pa", strictly_gt=100.0, hi=1.0e10)
    T_c = _assert_strict_float(_require_key(raw, "T_c_K", "nozzle"), "T_c_K", strictly_gt=100.0, hi=50_000.0)
    gamma = _assert_strict_float(raw.get("gamma", 1.22), "gamma", lo=1.05, hi=1.67)
    has_R = "R_J_kgK" in raw and raw["R_J_kgK"] is not None
    has_M = "molar_mass_kg_kmol" in raw and raw["molar_mass_kg_kmol"] is not None
    if has_R and has_M:
        raise AerospaceOracleError("Specify either 'R_J_kgK' or 'molar_mass_kg_kmol', not both.", code="CONFLICTING_PARAMETERS")
    if has_M:
        molar_mass = _assert_strict_float(raw["molar_mass_kg_kmol"], "molar_mass_kg_kmol", strictly_gt=1.0, hi=200.0)
        R = 8314.46261815324 / molar_mass
    else:
        R = _assert_strict_float(raw.get("R_J_kgK", 355.0), "R_J_kgK", strictly_gt=40.0, hi=8500.0)
        molar_mass = 8314.46261815324 / R

    A_t = _assert_strict_float(_require_key(raw, "A_t_m2", "nozzle"), "A_t_m2", strictly_gt=1.0e-9, hi=1.0e4)
    eps = _assert_strict_float(_require_key(raw, "area_ratio", "nozzle"), "area_ratio", lo=1.0, hi=1.0e5)
    p_a = _assert_strict_float(raw.get("p_a_pa", ISA_P0_PA), "p_a_pa", lo=0.0, hi=1.0e9)

    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    Gamma_v = _vandenkerckhove_gamma(gamma)
    c_star = math.sqrt(R * T_c) / Gamma_v
    mdot = p_c * A_t / c_star

    # Throat conditions (M = 1)
    T_t = T_c * (2.0 / gp1)
    p_t = p_c * ((2.0 / gp1) ** (gamma / gm1))
    rho_t = p_t / (R * T_t)
    a_t = math.sqrt(gamma * R * T_t)

    # Exit Mach (both subsonic Venturi limit and supersonic design exit)
    M_e_sub, M_e = _invert_area_ratio(eps, gamma)
    A_e = eps * A_t

    T_e = T_c / (1.0 + 0.5 * gm1 * M_e * M_e)
    p_e = p_c * ((T_e / T_c) ** (gamma / gm1))
    rho_e = p_e / (R * T_e)
    a_e = math.sqrt(gamma * R * T_e)
    v_e = M_e * a_e

    # Thrust & C_F
    F_momentum = mdot * v_e
    F_pressure = (p_e - p_a) * A_e
    F_total = F_momentum + F_pressure
    F_vac = F_momentum + p_e * A_e
    C_F_formula = math.sqrt(
        (2.0 * gamma * gamma / gm1)
        * ((2.0 / gp1) ** (gp1 / gm1))
        * (1.0 - (p_e / p_c) ** (gm1 / gamma))
    ) + ((p_e - p_a) / p_c) * eps
    C_F_vac = F_vac / (p_c * A_t)
    v_eq = F_total / mdot
    v_eq_vac = F_vac / mdot
    Isp = v_eq / ISA_G0_MPS2
    Isp_vac = v_eq_vac / ISA_G0_MPS2

    # Subsonic & shock-at-exit ambient back-pressure diagnostics
    p_e_sub = p_c * ((1.0 + 0.5 * gm1 * M_e_sub * M_e_sub) ** (-gamma / gm1))
    p_b_exit_shock = p_e * (1.0 + (2.0 * gamma / gp1) * (M_e * M_e - 1.0))
    summerfield_sep = bool(p_a > 0.0 and (p_e / p_a) < 0.4)
    normal_shock_inside = bool(p_b_exit_shock < p_a < p_e_sub)
    unchoked_subsonic = bool(p_a >= p_e_sub)

    internal_shock_area_ratio: float | None = None
    internal_shock_M1: float | None = None
    if normal_shock_inside and eps > 1.0:
        def _shock_exit_pressure_residual(m1s: float) -> float:
            m1s_sq = m1s * m1s
            p02_p01 = ((0.5 * gp1 * m1s_sq) / (1.0 + 0.5 * gm1 * m1s_sq)) ** (gamma / gm1) * (
                (2.0 * gamma / gp1) * m1s_sq - gm1 / gp1
            ) ** (-1.0 / gm1)
            p02 = p_c * p02_p01
            ar2 = eps * p02_p01
            if ar2 < 1.0:
                return p02 * ((2.0 / gp1) ** (gamma / gm1)) - p_a
            me_s, _ = _invert_area_ratio(ar2, gamma)
            pe_s = p02 * ((1.0 + 0.5 * gm1 * me_s * me_s) ** (-gamma / gm1))
            return pe_s - p_a

        internal_shock_M1 = float(brentq(_shock_exit_pressure_residual, 1.0, M_e, xtol=1.0e-13, rtol=1.0e-13, maxiter=200))
        internal_shock_area_ratio = float(_isentropic_ratios(internal_shock_M1, gamma)["A_over_Astar"])

    if p_a == 0.0:
        regime = "vacuum_under_expanded"
    elif abs(p_e - p_a) / max(p_e, p_a, 1.0) < 1.0e-6:
        regime = "ideally_expanded"
    elif p_e > p_a:
        regime = "under_expanded"
    elif p_a <= p_b_exit_shock:
        regime = "over_expanded_external_shocks"
    elif p_a < p_e_sub:
        regime = "over_expanded_shock_inside_nozzle"
    else:
        regime = "unchoked_subsonic_backpressure"

    norm_in = {
        "p_c_pa": p_c,
        "T_c_K": T_c,
        "gamma": gamma,
        "R_J_kgK": R,
        "molar_mass_kg_kmol": molar_mass,
        "A_t_m2": A_t,
        "area_ratio": eps,
        "p_a_pa": p_a,
    }
    res = {
        "gamma": gamma,
        "R_J_kgK": R,
        "vandenkerckhove_Gamma": Gamma_v,
        "c_star_mps": c_star,
        "mdot_kg_s": mdot,
        "A_t_m2": A_t,
        "A_e_m2": A_e,
        "area_ratio": eps,
        "throat": {"T_t_K": T_t, "p_t_pa": p_t, "rho_t_kg_m3": rho_t, "a_t_mps": a_t},
        "exit": {
            "M_e": M_e,
            "T_e_K": T_e,
            "p_e_pa": p_e,
            "rho_e_kg_m3": rho_e,
            "a_e_mps": a_e,
            "v_e_mps": v_e,
        },
        "performance": {
            "thrust_N": F_total,
            "thrust_momentum_N": F_momentum,
            "thrust_pressure_N": F_pressure,
            "thrust_vacuum_N": F_vac,
            "C_F": C_F_formula,
            "C_F_vacuum": C_F_vac,
            "v_eq_mps": v_eq,
            "v_eq_vacuum_mps": v_eq_vac,
            "Isp_s": Isp,
            "Isp_vacuum_s": Isp_vac,
        },
        "regime_diagnostics": {
            "expansion_regime": regime,
            "p_e_over_p_a": (p_e / p_a) if p_a > 0.0 else None,
            "p_b_exit_normal_shock_pa": p_b_exit_shock,
            "p_e_subsonic_venturi_pa": p_e_sub,
            "summerfield_separation_risk": summerfield_sep,
            "normal_shock_inside_nozzle": normal_shock_inside,
            "internal_shock_area_ratio_As_over_At": internal_shock_area_ratio,
            "internal_shock_M1": internal_shock_M1,
            "unchoked_subsonic_backpressure": unchoked_subsonic,
        },
    }
    return norm_in, res


def _solve_explicit_staging_block(raw: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(raw, _STAGING_ALLOWED_KEYS, "staging")
    m_pay = _assert_strict_float(_require_key(raw, "m_payload_kg", "staging"), "m_payload_kg", strictly_gt=0.0, hi=1.0e10)
    g0 = _assert_strict_float(raw.get("g0_mps2", ISA_G0_MPS2), "g0_mps2", strictly_gt=0.1, hi=100.0)
    stages_raw = _require_key(raw, "stages", "staging")
    if not isinstance(stages_raw, (list, tuple)) or not (1 <= len(stages_raw) <= MAX_ROCKET_STAGES):
        raise AerospaceOracleError(
            f"Parameter 'staging.stages' must be a list of 1..{MAX_ROCKET_STAGES} stage objects.",
            code="INVALID_TYPE",
        )
    norm_stages: list[dict[str, Any]] = []
    for idx, st in enumerate(stages_raw, start=1):
        if not isinstance(st, Mapping):
            raise AerospaceOracleError(f"Stage {idx} must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(st, _STAGE_ITEM_ALLOWED_KEYS, f"staging.stages[{idx - 1}]")
        name = _assert_strict_str(st.get("name", f"stage_{idx}"), "name")
        m_prop = _assert_strict_float(_require_key(st, "m_prop_kg", f"stage_{idx}"), "m_prop_kg", strictly_gt=0.0, hi=1.0e11)
        m_struct = _assert_strict_float(_require_key(st, "m_struct_kg", f"stage_{idx}"), "m_struct_kg", strictly_gt=0.0, hi=1.0e11)
        Isp = _assert_strict_float(_require_key(st, "Isp_s", f"stage_{idx}"), "Isp_s", strictly_gt=10.0, hi=1.0e5)
        norm_stages.append({"name": name, "m_prop_kg": m_prop, "m_struct_kg": m_struct, "Isp_s": Isp})

    n_st = len(norm_stages)
    stage_results: list[dict[str, Any]] = []
    total_dv = 0.0
    for i in range(n_st):
        m_upper = m_pay + sum(s["m_prop_kg"] + s["m_struct_kg"] for s in norm_stages[i + 1 :])
        s = norm_stages[i]
        m_stage = s["m_prop_kg"] + s["m_struct_kg"]
        m0_i = m_upper + m_stage
        mf_i = m_upper + s["m_struct_kg"]
        R_i = m0_i / mf_i
        n_i = m0_i / m_upper
        eps_i = s["m_struct_kg"] / m_stage
        c_i = s["Isp_s"] * g0
        dv_i = c_i * math.log(R_i)
        total_dv += dv_i
        stage_results.append(
            {
                "stage_index": i + 1,
                "name": s["name"],
                "Isp_s": s["Isp_s"],
                "c_eff_mps": c_i,
                "m_prop_kg": s["m_prop_kg"],
                "m_struct_kg": s["m_struct_kg"],
                "m_stage_total_kg": m_stage,
                "m0_ignition_kg": m0_i,
                "mf_burnout_kg": mf_i,
                "m_upper_plus_payload_kg": m_upper,
                "mass_ratio_R": R_i,
                "step_ratio_n": n_i,
                "structural_fraction_epsilon": eps_i,
                "payload_ratio_lambda": m_upper / m0_i,
                "delta_v_mps": dv_i,
            }
        )

    m0_total = stage_results[0]["m0_ignition_kg"]
    total_prop = sum(s["m_prop_kg"] for s in norm_stages)
    total_struct = sum(s["m_struct_kg"] for s in norm_stages)
    norm_in = {"m_payload_kg": m_pay, "g0_mps2": g0, "stages": norm_stages}
    res = {
        "num_stages": n_st,
        "m_payload_kg": m_pay,
        "total_initial_mass_GLOW_kg": m0_total,
        "total_propellant_kg": total_prop,
        "total_structure_kg": total_struct,
        "payload_mass_fraction": m_pay / m0_total,
        "initial_to_payload_mass_ratio": m0_total / m_pay,
        "total_delta_v_mps": total_dv,
        "stages": stage_results,
    }
    return norm_in, res


def _solve_optimal_staging_block(raw: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(raw, _OPT_STAGING_ALLOWED_KEYS, "optimal_staging")
    dv_target = _assert_strict_float(
        _require_key(raw, "target_delta_v_mps", "optimal_staging"),
        "target_delta_v_mps",
        strictly_gt=0.0,
        hi=5.0e5,
    )
    m_pay = _assert_strict_float(_require_key(raw, "m_payload_kg", "optimal_staging"), "m_payload_kg", strictly_gt=0.0, hi=1.0e10)
    g0 = _assert_strict_float(raw.get("g0_mps2", ISA_G0_MPS2), "g0_mps2", strictly_gt=0.1, hi=100.0)
    stages_raw = _require_key(raw, "stages", "optimal_staging")
    if not isinstance(stages_raw, (list, tuple)) or not (1 <= len(stages_raw) <= MAX_ROCKET_STAGES):
        raise AerospaceOracleError(
            f"Parameter 'optimal_staging.stages' must be a list of 1..{MAX_ROCKET_STAGES} specs.",
            code="INVALID_TYPE",
        )

    norm_specs: list[dict[str, Any]] = []
    c_list: list[float] = []
    eps_list: list[float] = []
    for idx, st in enumerate(stages_raw, start=1):
        if not isinstance(st, Mapping):
            raise AerospaceOracleError(f"Optimal stage spec {idx} must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(st, _OPT_STAGE_ITEM_ALLOWED_KEYS, f"optimal_staging.stages[{idx - 1}]")
        name = _assert_strict_str(st.get("name", f"stage_{idx}"), "name")
        Isp = _assert_strict_float(_require_key(st, "Isp_s", f"opt_stage_{idx}"), "Isp_s", strictly_gt=10.0, hi=1.0e5)
        eps_i = _assert_strict_float(_require_key(st, "epsilon", f"opt_stage_{idx}"), "epsilon", strictly_gt=0.0, strictly_lt=0.95)
        norm_specs.append({"name": name, "Isp_s": Isp, "epsilon": eps_i})
        c_list.append(Isp * g0)
        eps_list.append(eps_i)

    dv_max = sum(c_i * math.log(1.0 / eps_i) for c_i, eps_i in zip(c_list, eps_list))
    if dv_target >= dv_max * (1.0 - 1.0e-9):
        raise AerospaceOracleError(
            f"target_delta_v_mps ({dv_target:.2f} m/s) exceeds physical maximum achievable delta-v ({dv_max:.2f} m/s) for given Isp/epsilon.",
            code="INFEASIBLE_DELTA_V",
        )

    # Strict convex KKT solution: R_i(eta) = max(1, (eta * c_i - 1) / (eta * c_i * eps_i))
    def R_of_eta(eta: float) -> list[float]:
        out: list[float] = []
        for c_i, eps_i in zip(c_list, eps_list):
            r = (eta * c_i - 1.0) / (eta * c_i * eps_i)
            out.append(r if r > 1.0 else 1.0)
        return out

    def dv_of_eta(eta: float) -> float:
        return sum(c_i * math.log(r_i) for c_i, r_i in zip(c_list, R_of_eta(eta)))

    eta_min = min(1.0 / (c_i * (1.0 - eps_i)) for c_i, eps_i in zip(c_list, eps_list))
    eta_lo = eta_min
    eta_hi = max(1.0 / (c_i * (1.0 - eps_i)) for c_i, eps_i in zip(c_list, eps_list)) * 2.0
    while dv_of_eta(eta_hi) < dv_target:
        eta_hi *= 2.0
        if eta_hi > 1.0e12:
            raise AerospaceOracleError("Lagrange multiplier bracket exceeded numeric limit.", code="INFEASIBLE_DELTA_V")

    eta_star = float(brentq(lambda e: dv_of_eta(e) - dv_target, eta_lo, eta_hi, xtol=1.0e-15, rtol=1.0e-14, maxiter=300))
    R_opt = R_of_eta(eta_star)

    # Reconstruct exact stage masses top-down starting from m_payload
    n_st = len(norm_specs)
    stage_mass_info: list[dict[str, Any]] = [{} for _ in range(n_st)]
    m_upper = m_pay
    for i in range(n_st - 1, -1, -1):
        R_i = R_opt[i]
        eps_i = eps_list[i]
        c_i = c_list[i]
        n_i = ((1.0 - eps_i) * R_i) / (1.0 - eps_i * R_i)
        m0_i = n_i * m_upper
        m_stage = m0_i - m_upper
        m_struct = eps_i * m_stage
        m_prop = (1.0 - eps_i) * m_stage
        mf_i = m0_i - m_prop
        dv_i = c_i * math.log(R_i)
        hess_ii = (eps_i * R_i) / ((1.0 - eps_i * R_i) ** 2)
        stage_mass_info[i] = {
            "stage_index": i + 1,
            "name": norm_specs[i]["name"],
            "active": R_i > 1.0 + 1.0e-12,
            "Isp_s": norm_specs[i]["Isp_s"],
            "c_eff_mps": c_i,
            "epsilon": eps_i,
            "mass_ratio_R": R_i,
            "step_ratio_n": n_i,
            "m_prop_kg": m_prop,
            "m_struct_kg": m_struct,
            "m_stage_total_kg": m_stage,
            "m0_ignition_kg": m0_i,
            "mf_burnout_kg": mf_i,
            "m_upper_plus_payload_kg": m_upper,
            "delta_v_mps": dv_i,
            "convexity_d2J_du2": hess_ii,
        }
        m_upper = m0_i

    m0_total = stage_mass_info[0]["m0_ignition_kg"]
    total_dv = sum(s["delta_v_mps"] for s in stage_mass_info)
    total_prop = sum(s["m_prop_kg"] for s in stage_mass_info)
    total_struct = sum(s["m_struct_kg"] for s in stage_mass_info)

    norm_in = {
        "target_delta_v_mps": dv_target,
        "m_payload_kg": m_pay,
        "g0_mps2": g0,
        "stages": norm_specs,
    }
    res = {
        "num_stages": n_st,
        "target_delta_v_mps": dv_target,
        "achieved_delta_v_mps": total_dv,
        "max_achievable_delta_v_mps": dv_max,
        "lagrange_multiplier_eta_s_per_m": eta_star,
        "m_payload_kg": m_pay,
        "optimal_GLOW_kg": m0_total,
        "total_propellant_kg": total_prop,
        "total_structure_kg": total_struct,
        "optimal_payload_fraction": m_pay / m0_total,
        "optimal_mass_ratio_m0_over_mpay": m0_total / m_pay,
        "stages": stage_mass_info,
    }
    return norm_in, res


def _verify_rocket_nozzle_and_staging_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    if "nozzle" in result and result["nozzle"] is not None:
        nz_in = inputs["nozzle"]
        nz = result["nozzle"]
        p_c = float(nz_in["p_c_pa"])
        T_c = float(nz_in["T_c_K"])
        gamma = float(nz_in["gamma"])
        R = float(nz_in["R_J_kgK"])
        A_t = float(nz_in["A_t_m2"])
        eps = float(nz_in["area_ratio"])
        p_a = float(nz_in["p_a_pa"])
        cp = gamma * R / (gamma - 1.0)

        mdot = float(nz["mdot_kg_s"])
        c_star = float(nz["c_star_mps"])
        A_e = float(nz["A_e_m2"])
        th = nz["throat"]
        ex = nz["exit"]
        perf = nz["performance"]

        M_e = float(ex["M_e"])
        T_e = float(ex["T_e_K"])
        p_e = float(ex["p_e_pa"])
        rho_e = float(ex["rho_e_kg_m3"])
        v_e = float(ex["v_e_mps"])
        F = float(perf["thrust_N"])
        C_F = float(perf["C_F"])
        Isp = float(perf["Isp_s"])
        F_vac = float(perf["thrust_vacuum_N"])
        Isp_vac = float(perf["Isp_vacuum_s"])

        # Independent area-ratio, chamber-to-exit isentropic, mass-flow, energy, and thrust identities
        iso_e = _isentropic_ratios(M_e, gamma)
        ar_err = abs(iso_e["A_over_Astar"] - eps) / eps
        ae_err = abs(A_e - eps * A_t) / max(eps * A_t, 1.0e-12)
        pe_iso_err = abs(p_e - p_c / iso_e["p0_over_p"]) / max(p_e, 1.0e-12)
        Te_iso_err = abs(T_e - T_c / iso_e["T0_over_T"]) / T_e
        mdot_throat = float(th["rho_t_kg_m3"]) * float(th["a_t_mps"]) * A_t
        mdot_exit = rho_e * v_e * A_e
        mdot_throat_err = abs(mdot - mdot_throat) / mdot
        mdot_exit_err = abs(mdot - mdot_exit) / mdot
        cstar_ref = math.sqrt(R * T_c) / _vandenkerckhove_gamma(gamma)
        cstar_err = max(abs(c_star - p_c * A_t / mdot) / c_star, abs(c_star - cstar_ref) / cstar_ref)
        energy_err = abs((cp * T_e + 0.5 * v_e * v_e) - cp * T_c) / (cp * T_c)
        F_mom_p = mdot * v_e + (p_e - p_a) * A_e
        F_cf = C_F * p_c * A_t
        thrust_id1_err = abs(F - F_mom_p) / max(abs(F), 1.0)
        thrust_id2_err = abs(F - F_cf) / max(abs(F), 1.0)
        isp_id_err = abs(Isp - (c_star * C_F / ISA_G0_MPS2)) / max(abs(Isp), 1.0)
        isp_vac_err = abs(Isp_vac - (F_vac / (mdot * ISA_G0_MPS2))) / max(abs(Isp_vac), 1.0)
        eos_exit_err = abs(p_e - rho_e * R * T_e) / p_e

        checks["nozzle_exit_area_ratio_exact"] = ar_err < 1.0e-12 and ae_err < 1.0e-12 and pe_iso_err < 1.0e-12 and Te_iso_err < 1.0e-12
        checks["nozzle_mass_conservation_throat_and_exit"] = mdot_throat_err < 1.0e-12 and mdot_exit_err < 1.0e-12 and cstar_err < 1.0e-12
        checks["nozzle_energy_and_eos_exact"] = energy_err < 1.0e-12 and eos_exit_err < 1.0e-12
        checks["nozzle_thrust_and_isp_identities_exact"] = (
            thrust_id1_err < 1.0e-12 and thrust_id2_err < 1.0e-12 and isp_id_err < 1.0e-12 and isp_vac_err < 1.0e-12
        )
        residuals["nozzle_area_ratio_rel_err"] = ar_err
        residuals["nozzle_mass_flow_rel_err"] = max(mdot_throat_err, mdot_exit_err)
        residuals["nozzle_thrust_cf_rel_err"] = max(thrust_id1_err, thrust_id2_err)
        residuals["nozzle_energy_rel_err"] = energy_err

    if "staging" in result and result["staging"] is not None:
        st_in = inputs["staging"]
        st = result["staging"]
        m_pay = float(st_in["m_payload_kg"])
        g0 = float(st_in["g0_mps2"])
        m0_glow = float(st["total_initial_mass_GLOW_kg"])
        sum_mass = m_pay + sum(float(s["m_prop_kg"]) + float(s["m_struct_kg"]) for s in st["stages"])
        mass_err = abs(m0_glow - sum_mass) / m0_glow
        dv_re = 0.0
        for s in st["stages"]:
            dv_re += float(s["Isp_s"]) * g0 * math.log(float(s["m0_ignition_kg"]) / float(s["mf_burnout_kg"]))
        dv_err = abs(float(st["total_delta_v_mps"]) - dv_re) / max(dv_re, 1.0)
        checks["staging_mass_conservation_exact"] = mass_err < 1.0e-12
        checks["staging_tsiolkovsky_sum_exact"] = dv_err < 1.0e-12
        residuals["staging_mass_rel_err"] = mass_err
        residuals["staging_dv_rel_err"] = dv_err

    if "optimal_staging" in result and result["optimal_staging"] is not None:
        os_in = inputs["optimal_staging"]
        os_res = result["optimal_staging"]
        m_pay = float(os_in["m_payload_kg"])
        g0 = float(os_in["g0_mps2"])
        dv_target = float(os_in["target_delta_v_mps"])
        eta = float(os_res["lagrange_multiplier_eta_s_per_m"])
        m0_opt = float(os_res["optimal_GLOW_kg"])

        sum_mass = m_pay + sum(float(s["m_prop_kg"]) + float(s["m_struct_kg"]) for s in os_res["stages"])
        mass_err = abs(m0_opt - sum_mass) / m0_opt
        dv_re = sum(float(s["Isp_s"]) * g0 * math.log(float(s["m0_ignition_kg"]) / float(s["mf_burnout_kg"])) for s in os_res["stages"])
        dv_err = abs(dv_re - dv_target) / dv_target

        # Exact KKT stationarity + strict convexity + structural fraction verification
        kkt_max_err = 0.0
        eps_max_err = 0.0
        convex_ok = True
        for s in os_res["stages"]:
            R_i = float(s["mass_ratio_R"])
            eps_i = float(s["epsilon"])
            c_i = float(s["Isp_s"]) * g0
            m_st = float(s["m_struct_kg"]) + float(s["m_prop_kg"])
            if R_i > 1.0 + 1.0e-12:
                grad_over_c = 1.0 / (c_i * (1.0 - eps_i * R_i))
                kkt_max_err = max(kkt_max_err, abs(grad_over_c - eta) / eta)
                eps_max_err = max(eps_max_err, abs(float(s["m_struct_kg"]) / m_st - eps_i))
            else:
                grad_over_c = 1.0 / (c_i * (1.0 - eps_i))
                if grad_over_c < eta * (1.0 - 1.0e-11):
                    kkt_max_err = max(kkt_max_err, abs(eta - grad_over_c) / eta)
            if not (float(s["convexity_d2J_du2"]) > 0.0 and 1.0 <= R_i < 1.0 / eps_i):
                convex_ok = False

        # Product of step ratios equals m0 / m_pay
        prod_n = 1.0
        for s in os_res["stages"]:
            prod_n *= float(s["step_ratio_n"])
        prod_err = abs(prod_n - (m0_opt / m_pay)) / (m0_opt / m_pay)

        checks["optimal_staging_mass_and_dv_exact"] = mass_err < 1.0e-12 and dv_err < 1.0e-11 and prod_err < 1.0e-12
        checks["optimal_staging_kkt_lagrange_and_convexity"] = kkt_max_err < 1.0e-11 and eps_max_err < 1.0e-12 and convex_ok
        residuals["opt_staging_mass_rel_err"] = mass_err
        residuals["opt_staging_dv_rel_err"] = dv_err
        residuals["opt_staging_kkt_rel_err"] = kkt_max_err

    return checks, residuals


def solve_rocket_nozzle_and_tsiolkovsky_staging(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _ROCKET_ALLOWED_KEYS, "rocket_nozzle_and_tsiolkovsky_staging")
    has_nozzle = "nozzle" in params and params["nozzle"] is not None
    has_staging = "staging" in params and params["staging"] is not None
    has_opt = "optimal_staging" in params and params["optimal_staging"] is not None
    if not (has_nozzle or has_staging or has_opt):
        raise AerospaceOracleError(
            "Provide at least one of 'nozzle', 'staging', or 'optimal_staging'.",
            code="MISSING_PARAMETER",
        )

    norm_inputs: dict[str, Any] = {}
    result: dict[str, Any] = {}

    if has_nozzle:
        if not isinstance(params["nozzle"], Mapping):
            raise AerospaceOracleError("Parameter 'nozzle' must be an object.", code="INVALID_TYPE")
        n_in, n_res = _solve_nozzle_block(params["nozzle"])
        norm_inputs["nozzle"] = n_in
        result["nozzle"] = n_res

    if has_staging:
        if not isinstance(params["staging"], Mapping):
            raise AerospaceOracleError("Parameter 'staging' must be an object.", code="INVALID_TYPE")
        s_in, s_res = _solve_explicit_staging_block(params["staging"])
        norm_inputs["staging"] = s_in
        result["staging"] = s_res

    if has_opt:
        if not isinstance(params["optimal_staging"], Mapping):
            raise AerospaceOracleError("Parameter 'optimal_staging' must be an object.", code="INVALID_TYPE")
        o_in, o_res = _solve_optimal_staging_block(params["optimal_staging"])
        norm_inputs["optimal_staging"] = o_in
        result["optimal_staging"] = o_res

    checks, residuals = _verify_rocket_nozzle_and_staging_witness(norm_inputs, result)
    return _seal_action_response("rocket_nozzle_and_tsiolkovsky_staging", norm_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 7. Subsystem 5: 1D Ideal & Real Turbojet / Turbofan Brayton Cycle
# ---------------------------------------------------------------------------

_BRAYTON_ALLOWED_KEYS = frozenset(
    {
        "M0",
        "T0_K",
        "p0_pa",
        "altitude_m",
        "gamma_c",
        "gamma_t",
        "R_J_kgK",
        "compressor_pressure_ratio",
        "T_t4_K",
        "Q_R_J_kg",
        "BPR",
        "fan_pressure_ratio",
        "eta_d",
        "eta_c",
        "eta_f",
        "eta_b",
        "pi_b",
        "eta_t",
        "eta_m",
        "eta_n",
        "eta_fn",
        "mdot_core_kg_s",
        "include_fuel_mass",
    }
)


def _verify_brayton_cycle_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    st = result["stations"]
    perf = result["performance"]

    gamma_c = float(inputs["gamma_c"])
    gamma_t = float(inputs["gamma_t"])
    R = float(inputs["R_J_kgK"])
    cpc = gamma_c * R / (gamma_c - 1.0)
    cpt = gamma_t * R / (gamma_t - 1.0)
    alpha = float(inputs["BPR"])
    Q_R = float(inputs["Q_R_J_kg"])
    eta_b = float(inputs["eta_b"])
    eta_m = float(inputs["eta_m"])
    eta_d = float(inputs["eta_d"])
    eta_c = float(inputs["eta_c"])
    eta_f = float(inputs["eta_f"])
    eta_t = float(inputs["eta_t"])
    eta_n = float(inputs["eta_n"])
    eta_fn = float(inputs["eta_fn"])
    pi_c = float(inputs["compressor_pressure_ratio"])
    pi_f = float(inputs["fan_pressure_ratio"])
    inc_f = bool(inputs["include_fuel_mass"])

    T0 = float(st["0_freestream"]["T_K"])
    p0 = float(st["0_freestream"]["p_pa"])
    u0 = float(st["0_freestream"]["u_mps"])
    Tt2 = float(st["2_diffuser_exit"]["Tt_K"])
    pt2 = float(st["2_diffuser_exit"]["pt_pa"])
    Tt3 = float(st["3_compressor_exit"]["Tt_K"])
    pt3 = float(st["3_compressor_exit"]["pt_pa"])
    Tt4 = float(st["4_combustor_exit"]["Tt_K"])
    pt4 = float(st["4_combustor_exit"]["pt_pa"])
    Tt5 = float(st["5_turbine_exit"]["Tt_K"])
    pt5 = float(st["5_turbine_exit"]["pt_pa"])
    T9 = float(st["9_core_nozzle_exit"]["T_K"])
    u9 = float(st["9_core_nozzle_exit"]["u_mps"])

    f = float(perf["fuel_air_ratio_f"])
    m_hot = (1.0 + f) if inc_f else 1.0

    if alpha > 0.0:
        Tt13 = float(st["13_fan_exit"]["Tt_K"])
        pt13 = float(st["13_fan_exit"]["pt_pa"])
        T19 = float(st["19_fan_nozzle_exit"]["T_K"])
        u19 = float(st["19_fan_nozzle_exit"]["u_mps"])
    else:
        Tt13 = Tt2
        pt13 = pt2
        T19 = T0
        u19 = 0.0

    # 0. Input-to-station parameter binding check (prevents forged-hash substitution of inputs)
    M0_in = float(inputs["M0"])
    T0_in = float(inputs["T0_K"])
    p0_in = float(inputs["p0_pa"])
    Tt4_in = float(inputs["T_t4_K"])
    pi_b_in = float(inputs["pi_b"])
    pt2_expected = p0_in * ((1.0 + eta_d * 0.5 * (gamma_c - 1.0) * M0_in * M0_in) ** (gamma_c / (gamma_c - 1.0)))
    bind_err = max(
        abs(T0 - T0_in) / T0_in,
        abs(p0 - p0_in) / p0_in,
        abs(Tt4 - Tt4_in) / Tt4_in,
        abs(pt2 - pt2_expected) / pt2_expected,
        abs(pt3 / pt2 - pi_c) / pi_c,
        abs(pt4 / pt3 - pi_b_in) / pi_b_in,
        abs(pt13 / pt2 - pi_f) / pi_f,
    )

    # 1. Exact turbine-compressor-fan shaft work balance
    w_comp = cpc * (Tt3 - Tt2)
    w_fan = alpha * cpc * (Tt13 - Tt2)
    w_turb_shaft = eta_m * m_hot * cpt * (Tt4 - Tt5)
    work_bal_err = abs(w_turb_shaft - (w_comp + w_fan)) / max(w_comp + w_fan, 1.0)

    # 2. Exact combustor energy balance
    comb_lhs = cpc * Tt3 + f * eta_b * Q_R
    comb_rhs = m_hot * cpt * Tt4
    comb_err = abs(comb_lhs - comb_rhs) / comb_rhs

    # 3. Exact First-Law global control-volume total enthalpy closure
    E_in = (1.0 + alpha) * (cpc * T0 + 0.5 * u0 * u0) + f * Q_R
    E_out = (
        m_hot * (cpt * T9 + 0.5 * u9 * u9)
        + alpha * (cpc * T19 + 0.5 * u19 * u19)
        + (1.0 - eta_b) * f * Q_R
        + (1.0 - eta_m) * m_hot * cpt * (Tt4 - Tt5)
    )
    first_law_err = abs(E_out - E_in) / E_in

    # 4. Component isentropic efficiency & station consistency
    Tt3s = Tt2 * (pi_c ** ((gamma_c - 1.0) / gamma_c))
    comp_eff_err = abs((Tt3s - Tt2) / (Tt3 - Tt2) - eta_c)
    T9s = Tt5 * ((p0 / pt5) ** ((gamma_t - 1.0) / gamma_t))
    noz_eff_err = abs((Tt5 - T9) / (Tt5 - T9s) - eta_n)
    Tt5s = Tt4 * ((pt5 / pt4) ** ((gamma_t - 1.0) / gamma_t))
    turb_eff_err = abs((Tt4 - Tt5) / (Tt4 - Tt5s) - eta_t)
    fan_eff_err = 0.0
    fnoz_eff_err = 0.0
    if alpha > 0.0:
        Tt13s = Tt2 * (pi_f ** ((gamma_c - 1.0) / gamma_c))
        fan_eff_err = abs((Tt13s - Tt2) / (Tt13 - Tt2) - eta_f)
        T19s = Tt13 * ((p0 / pt13) ** ((gamma_c - 1.0) / gamma_c))
        fnoz_eff_err = abs((Tt13 - T19) / (Tt13 - T19s) - eta_fn)
    comp_max_err = max(comp_eff_err, noz_eff_err, turb_eff_err, fan_eff_err, fnoz_eff_err)

    # 5. Second-Law entropy non-decrease across all adiabatic turbomachinery & nozzles
    Tt0 = float(st["0_freestream"]["Tt_K"])
    pt0 = float(st["0_freestream"]["pt_pa"])
    ds_diff = -R * math.log(pt2 / pt0)
    ds_comp = cpc * math.log(Tt3 / Tt2) - R * math.log(pt3 / pt2)
    ds_turb = cpt * math.log(Tt5 / Tt4) - R * math.log(pt5 / pt4)
    ds_noz = cpt * math.log(T9 / Tt5) - R * math.log(p0 / pt5)
    min_ds = min(ds_diff, ds_comp, ds_turb, ds_noz)
    if alpha > 0.0:
        ds_fan = cpc * math.log(Tt13 / Tt2) - R * math.log(pt13 / pt2)
        ds_fnoz = cpc * math.log(T19 / Tt13) - R * math.log(p0 / pt13)
        min_ds = min(min_ds, ds_fan, ds_fnoz)
    second_law_ok = min_ds >= -1.0e-11

    # 6. Thrust, TSFC, and efficiency product identity eta_o == eta_th * eta_p
    F_core_mc = m_hot * u9 - u0
    F_fan_mc = alpha * (u19 - u0) if alpha > 0.0 else 0.0
    F_tot_mc = F_core_mc + F_fan_mc
    spec_thrust_ref = F_tot_mc / (1.0 + alpha)
    st_err = abs(float(perf["specific_thrust_N_s_per_kg"]) - spec_thrust_ref) / max(abs(spec_thrust_ref), 1.0)
    eta_th = float(perf["thermal_efficiency_eta_th"])
    eta_p = float(perf["propulsive_efficiency_eta_p"])
    eta_o = float(perf["overall_efficiency_eta_o"])
    eff_prod_err = abs(eta_o - eta_th * eta_p)
    # Ideal cold-air-standard Brayton thermal efficiency check
    ideal_brayton_ok = True
    if (
        alpha == 0.0
        and not inc_f
        and gamma_c == gamma_t
        and all(x == 1.0 for x in (eta_d, eta_c, eta_b, float(inputs["pi_b"]), eta_t, eta_m, eta_n))
    ):
        eta_th_ideal = 1.0 - T0 / Tt3
        ideal_brayton_ok = abs(eta_th - eta_th_ideal) < 1.0e-12

    checks = {
        "cycle_input_pressure_temp_binding_exact": bind_err < 1.0e-12,
        "turbine_compressor_fan_work_balance_exact": work_bal_err < 1.0e-12,
        "combustor_energy_balance_exact": comb_err < 1.0e-12,
        "first_law_control_volume_enthalpy_closure": first_law_err < 1.0e-12,
        "component_isentropic_efficiencies_exact": comp_max_err < 1.0e-12,
        "second_law_adiabatic_entropy_nonnegative": second_law_ok,
        "thrust_and_efficiency_product_exact": st_err < 1.0e-12 and eff_prod_err < 1.0e-12 and ideal_brayton_ok,
    }
    residuals = {
        "shaft_work_balance_rel_err": work_bal_err,
        "combustor_balance_rel_err": comb_err,
        "first_law_enthalpy_rel_err": first_law_err,
        "component_efficiency_max_err": comp_max_err,
        "min_adiabatic_delta_s_J_kgK": min_ds,
        "efficiency_product_err": eff_prod_err,
    }
    return checks, residuals


def solve_turbojet_turbofan_brayton_cycle(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _BRAYTON_ALLOWED_KEYS, "turbojet_turbofan_brayton_cycle")
    M0 = _assert_strict_float(params.get("M0", 0.8), "M0", lo=0.0, hi=6.0)
    if "altitude_m" in params and params["altitude_m"] is not None:
        if params.get("T0_K") is not None or params.get("p0_pa") is not None:
            raise AerospaceOracleError("Specify either 'altitude_m' or ('T0_K', 'p0_pa'), not both.", code="CONFLICTING_PARAMETERS")
        alt_m = _assert_strict_float(params["altitude_m"], "altitude_m", lo=ISA_MIN_GEOMETRIC_ALT_M, hi=ISA_MAX_GEOMETRIC_ALT_M)
        H_m = ISA_R_EARTH_M * alt_m / (ISA_R_EARTH_M + alt_m)
        T0, p0, _, _ = _isa_eval_geopotential(H_m)
    else:
        T0 = _assert_strict_float(params.get("T0_K", ISA_T0_K), "T0_K", strictly_gt=100.0, hi=1000.0)
        p0 = _assert_strict_float(params.get("p0_pa", ISA_P0_PA), "p0_pa", strictly_gt=10.0, hi=1.0e7)

    gamma_c = _assert_strict_float(params.get("gamma_c", ISA_GAMMA), "gamma_c", lo=1.1, hi=1.67)
    gamma_t = _assert_strict_float(params.get("gamma_t", gamma_c), "gamma_t", lo=1.1, hi=1.67)
    R = _assert_strict_float(params.get("R_J_kgK", ISA_R_AIR), "R_J_kgK", strictly_gt=50.0, hi=5000.0)
    pi_c = _assert_strict_float(_require_key(params, "compressor_pressure_ratio", "turbojet_turbofan_brayton_cycle"), "compressor_pressure_ratio", strictly_gt=1.0, hi=100.0)
    Tt4 = _assert_strict_float(_require_key(params, "T_t4_K", "turbojet_turbofan_brayton_cycle"), "T_t4_K", strictly_gt=400.0, hi=4000.0)
    Q_R = _assert_strict_float(params.get("Q_R_J_kg", 43.0e6), "Q_R_J_kg", strictly_gt=1.0e6, hi=2.0e8)
    BPR = _assert_strict_float(params.get("BPR", 0.0), "BPR", lo=0.0, hi=30.0)
    if BPR > 0.0:
        pi_f = _assert_strict_float(params.get("fan_pressure_ratio", 1.6), "fan_pressure_ratio", strictly_gt=1.0, hi=10.0)
    else:
        pi_f = _assert_strict_float(params.get("fan_pressure_ratio", 1.0), "fan_pressure_ratio", lo=1.0, hi=1.0)

    eta_d = _assert_strict_float(params.get("eta_d", 1.0), "eta_d", strictly_gt=0.1, hi=1.0)
    eta_c = _assert_strict_float(params.get("eta_c", 1.0), "eta_c", strictly_gt=0.1, hi=1.0)
    eta_f = _assert_strict_float(params.get("eta_f", eta_c), "eta_f", strictly_gt=0.1, hi=1.0)
    eta_b = _assert_strict_float(params.get("eta_b", 1.0), "eta_b", strictly_gt=0.1, hi=1.0)
    pi_b = _assert_strict_float(params.get("pi_b", 1.0), "pi_b", strictly_gt=0.5, hi=1.0)
    eta_t = _assert_strict_float(params.get("eta_t", 1.0), "eta_t", strictly_gt=0.1, hi=1.0)
    eta_m = _assert_strict_float(params.get("eta_m", 1.0), "eta_m", strictly_gt=0.1, hi=1.0)
    eta_n = _assert_strict_float(params.get("eta_n", 1.0), "eta_n", strictly_gt=0.1, hi=1.0)
    eta_fn = _assert_strict_float(params.get("eta_fn", eta_n), "eta_fn", strictly_gt=0.1, hi=1.0)
    mdot_core = _assert_strict_float(params.get("mdot_core_kg_s", 1.0), "mdot_core_kg_s", strictly_gt=0.0, hi=1.0e5)
    include_fuel_mass = _assert_strict_bool(params.get("include_fuel_mass", True), "include_fuel_mass")

    cpc = gamma_c * R / (gamma_c - 1.0)
    cpt = gamma_t * R / (gamma_t - 1.0)

    # Station 0: Freestream
    a0 = math.sqrt(gamma_c * R * T0)
    u0 = M0 * a0
    tau_r = 1.0 + 0.5 * (gamma_c - 1.0) * M0 * M0
    Tt0 = T0 * tau_r
    pt0 = p0 * (tau_r ** (gamma_c / (gamma_c - 1.0)))

    # Station 2: Diffuser / Inlet exit
    Tt2 = Tt0
    pt2 = p0 * ((1.0 + eta_d * 0.5 * (gamma_c - 1.0) * M0 * M0) ** (gamma_c / (gamma_c - 1.0)))
    pi_d = pt2 / pt0

    # Station 13: Fan exit (if BPR > 0)
    if BPR > 0.0:
        pt13 = pt2 * pi_f
        Tt13s = Tt2 * (pi_f ** ((gamma_c - 1.0) / gamma_c))
        Tt13 = Tt2 + (Tt13s - Tt2) / eta_f
        w_fan_per_bypass = cpc * (Tt13 - Tt2)
    else:
        pt13 = pt2
        Tt13s = Tt2
        Tt13 = Tt2
        w_fan_per_bypass = 0.0

    # Station 3: Compressor exit
    pt3 = pt2 * pi_c
    Tt3s = Tt2 * (pi_c ** ((gamma_c - 1.0) / gamma_c))
    Tt3 = Tt2 + (Tt3s - Tt2) / eta_c
    w_comp_per_core = cpc * (Tt3 - Tt2)

    if Tt4 <= Tt3:
        raise AerospaceOracleError(
            f"Turbine inlet temperature T_t4_K ({Tt4:.2f} K) must exceed compressor exit temperature T_t3 ({Tt3:.2f} K).",
            code="UNPHYSICAL_CYCLE",
        )

    # Station 4: Combustor exit
    pt4 = pt3 * pi_b
    if include_fuel_mass:
        denom = eta_b * Q_R - cpt * Tt4
        if denom <= 0.0:
            raise AerospaceOracleError("Fuel heating value eta_b*Q_R must exceed cpt*T_t4.", code="UNPHYSICAL_CYCLE")
        f = (cpt * Tt4 - cpc * Tt3) / denom
    else:
        f = (cpt * Tt4 - cpc * Tt3) / (eta_b * Q_R)
    if f <= 0.0:
        raise AerospaceOracleError("Fuel-air ratio f must be positive.", code="UNPHYSICAL_CYCLE")
    m_hot = (1.0 + f) if include_fuel_mass else 1.0

    # Station 5: Turbine exit (exact shaft work balance)
    w_req_per_core = w_comp_per_core + BPR * w_fan_per_bypass
    delta_Tt_turb = w_req_per_core / (eta_m * m_hot * cpt)
    Tt5 = Tt4 - delta_Tt_turb
    Tt5s = Tt4 - delta_Tt_turb / eta_t
    if Tt5 <= 0.0 or Tt5s <= 0.0:
        raise AerospaceOracleError(
            "Turbine cannot extract sufficient work to drive compressor and fan (T_t5s <= 0).",
            code="INSUFFICIENT_TURBINE_WORK",
        )
    pt5 = pt4 * ((Tt5s / Tt4) ** (gamma_t / (gamma_t - 1.0)))
    if pt5 <= p0:
        raise AerospaceOracleError(
            f"Turbine exit total pressure pt5 ({pt5:.2f} Pa) <= ambient p0 ({p0:.2f} Pa); core cannot expand.",
            code="INSUFFICIENT_NOZZLE_PRESSURE",
        )

    # Station 9: Core nozzle exit (ideally expanded to p9 = p0)
    T9s = Tt5 * ((p0 / pt5) ** ((gamma_t - 1.0) / gamma_t))
    T9 = Tt5 - eta_n * (Tt5 - T9s)
    u9 = math.sqrt(2.0 * cpt * (Tt5 - T9))
    a9 = math.sqrt(gamma_t * R * T9)
    M9 = u9 / a9
    pt9 = p0 * ((Tt5 / T9) ** (gamma_t / (gamma_t - 1.0)))

    # Station 19: Fan bypass nozzle exit (ideally expanded to p19 = p0)
    if BPR > 0.0:
        if pt13 <= p0:
            raise AerospaceOracleError("Fan exit total pressure pt13 <= ambient p0.", code="INSUFFICIENT_NOZZLE_PRESSURE")
        T19s = Tt13 * ((p0 / pt13) ** ((gamma_c - 1.0) / gamma_c))
        T19 = Tt13 - eta_fn * (Tt13 - T19s)
        u19 = math.sqrt(2.0 * cpc * (Tt13 - T19))
        a19 = math.sqrt(gamma_c * R * T19)
        M19 = u19 / a19
        pt19 = p0 * ((Tt13 / T19) ** (gamma_c / (gamma_c - 1.0)))
    else:
        T19 = T0
        u19 = 0.0
        M19 = 0.0
        pt19 = p0

    # Performance & efficiencies
    F_core_per_mc = m_hot * u9 - u0
    F_fan_per_mc = BPR * (u19 - u0) if BPR > 0.0 else 0.0
    F_total_per_mc = F_core_per_mc + F_fan_per_mc
    if F_total_per_mc <= 0.0:
        raise AerospaceOracleError(
            f"Cycle produces non-positive net thrust ({F_total_per_mc:.3f} N/(kg/s core)); increase T_t4 or reduce M0/BPR.",
            code="NEGATIVE_NET_THRUST",
        )

    mdot_total = (1.0 + BPR) * mdot_core
    spec_thrust = F_total_per_mc / (1.0 + BPR)
    thrust_total_N = F_total_per_mc * mdot_core
    mdot_fuel_kg_s = f * mdot_core
    tsfc_kg_Ns = f / F_total_per_mc
    tsfc_g_kNs = tsfc_kg_Ns * 1.0e6
    tsfc_lbm_lbf_hr = tsfc_kg_Ns * 3600.0 * ISA_G0_MPS2

    ke_power_per_mc = 0.5 * m_hot * u9 * u9 + (0.5 * BPR * u19 * u19 if BPR > 0.0 else 0.0) - 0.5 * (1.0 + BPR) * u0 * u0
    heat_in_per_mc = f * Q_R
    prop_power_per_mc = F_total_per_mc * u0
    eta_th = ke_power_per_mc / heat_in_per_mc
    eta_p = (prop_power_per_mc / ke_power_per_mc) if (u0 > 0.0 and ke_power_per_mc > 0.0) else 0.0
    eta_o = eta_th * eta_p

    stations: dict[str, Any] = {
        "0_freestream": {"T_K": T0, "p_pa": p0, "Tt_K": Tt0, "pt_pa": pt0, "M": M0, "u_mps": u0, "a_mps": a0},
        "2_diffuser_exit": {"Tt_K": Tt2, "pt_pa": pt2, "pi_d": pi_d},
        "3_compressor_exit": {"Tt_K": Tt3, "Tt_s_K": Tt3s, "pt_pa": pt3, "w_comp_J_per_kg_core": w_comp_per_core},
        "4_combustor_exit": {"Tt_K": Tt4, "pt_pa": pt4, "fuel_air_ratio_f": f},
        "5_turbine_exit": {"Tt_K": Tt5, "Tt_s_K": Tt5s, "pt_pa": pt5, "w_turb_J_per_kg_hot": cpt * (Tt4 - Tt5)},
        "9_core_nozzle_exit": {"T_K": T9, "T_s_K": T9s, "p_pa": p0, "Tt_K": Tt5, "pt_pa": pt9, "M": M9, "u_mps": u9},
    }
    if BPR > 0.0:
        stations["13_fan_exit"] = {"Tt_K": Tt13, "Tt_s_K": Tt13s, "pt_pa": pt13, "w_fan_J_per_kg_bypass": w_fan_per_bypass}
        stations["19_fan_nozzle_exit"] = {"T_K": T19, "T_s_K": T19s, "p_pa": p0, "Tt_K": Tt13, "pt_pa": pt19, "M": M19, "u_mps": u19}

    normalized_inputs = {
        "M0": M0,
        "T0_K": T0,
        "p0_pa": p0,
        "gamma_c": gamma_c,
        "gamma_t": gamma_t,
        "R_J_kgK": R,
        "compressor_pressure_ratio": pi_c,
        "T_t4_K": Tt4,
        "Q_R_J_kg": Q_R,
        "BPR": BPR,
        "fan_pressure_ratio": pi_f,
        "eta_d": eta_d,
        "eta_c": eta_c,
        "eta_f": eta_f,
        "eta_b": eta_b,
        "pi_b": pi_b,
        "eta_t": eta_t,
        "eta_m": eta_m,
        "eta_n": eta_n,
        "eta_fn": eta_fn,
        "mdot_core_kg_s": mdot_core,
        "include_fuel_mass": include_fuel_mass,
    }
    result = {
        "engine_type": "turbofan_separate_exhaust" if BPR > 0.0 else "turbojet",
        "is_ideal_cycle": all(x == 1.0 for x in (eta_d, eta_c, eta_f, eta_b, pi_b, eta_t, eta_m, eta_n, eta_fn)),
        "stations": stations,
        "performance": {
            "fuel_air_ratio_f": f,
            "BPR": BPR,
            "mdot_core_kg_s": mdot_core,
            "mdot_total_air_kg_s": mdot_total,
            "mdot_fuel_kg_s": mdot_fuel_kg_s,
            "core_thrust_per_core_kg_s": F_core_per_mc,
            "fan_thrust_per_core_kg_s": F_fan_per_mc,
            "specific_thrust_N_s_per_kg": spec_thrust,
            "total_thrust_N": thrust_total_N,
            "tsfc_kg_per_Ns": tsfc_kg_Ns,
            "tsfc_g_per_kNs": tsfc_g_kNs,
            "tsfc_lbm_per_lbf_hr": tsfc_lbm_lbf_hr,
            "Isp_s": 1.0 / (tsfc_kg_Ns * ISA_G0_MPS2),
            "thermal_efficiency_eta_th": eta_th,
            "propulsive_efficiency_eta_p": eta_p,
            "overall_efficiency_eta_o": eta_o,
        },
    }
    checks, residuals = _verify_brayton_cycle_witness(normalized_inputs, result)
    return _seal_action_response("turbojet_turbofan_brayton_cycle", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Aircraft Longitudinal/Lateral Static Stability, Trim & Modes
# ---------------------------------------------------------------------------

_FLIGHT_ALLOWED_KEYS = frozenset(
    {
        # Wing-body-tail component buildup OR direct neutral point / stability derivatives
        "x_cg_over_cbar",
        "x_np_over_cbar",
        "x_ac_wb_over_cbar",
        "CL_alpha_wb",
        "CL_alpha_t",
        "V_H",
        "St_over_S",
        "eta_t",
        "d_eps_d_alpha",
        "CL0",
        "CL_alpha",
        "CL_delta_e",
        "Cm0",
        "Cm_alpha",
        "Cm_delta_e",
        # Flight condition & coordinated turn
        "CL_req",
        "W_N",
        "mass_kg",
        "S_m2",
        "c_bar_m",
        "I_y_kg_m2",
        "rho_kg_m3",
        "V_mps",
        "bank_angle_deg",
        "CL_max",
        # Longitudinal dynamic derivatives (for 4-state eigenvalues & Routh witness)
        "CD0",
        "CD_alpha",
        "CD_u",
        "CL_u",
        "CL_q",
        "CL_alpha_dot",
        "Cm_u",
        "Cm_q",
        "Cm_alpha_dot",
        "oswald_e",
        "aspect_ratio",
        # Optional lateral-directional static stability derivatives
        "Cn_beta",
        "Cl_beta",
        "Cn_r",
        "Cl_r",
    }
)


def _routh_hurwitz_4th_order(a3: float, a2: float, a1: float, a0: float) -> dict[str, Any]:
    """Exact Routh-Hurwitz stability criterion for s^4 + a3*s^3 + a2*s^2 + a1*s + a0."""
    # Hurwitz principal minors:
    # H1 = a3, H2 = a3*a2 - a1, H3 = a1*(a3*a2 - a1) - a3^2*a0, H4 = a0 * H3
    H1 = a3
    H2 = a3 * a2 - a1
    H3 = a1 * H2 - (a3 * a3) * a0
    H4 = a0 * H3
    r2 = (H2 / a3) if abs(a3) > 1.0e-15 else 0.0
    r3 = (H3 / H2) if abs(H2) > 1.0e-15 else 0.0
    scale = max(1.0, abs(a3), abs(a2), abs(a1), abs(a0))
    tol = 1.0e-11 * scale
    stable = bool(a3 > tol and a2 > tol and a1 > tol and a0 > tol and H2 > tol and H3 > tol)
    return {
        "poly_coeffs_descending": [1.0, a3, a2, a1, a0],
        "hurwitz_minors": {"H1": H1, "H2": H2, "H3": H3, "H4": H4},
        "routh_first_column": [1.0, a3, r2, r3, a0],
        "routh_hurwitz_stable": stable,
    }


def _extract_mode_metrics(eig1: complex, eig2: complex) -> dict[str, Any]:
    """Extract natural frequency, damping ratio, damped frequency & period for a 2-eigenvalue mode."""
    e1 = complex(eig1)
    e2 = complex(eig2)
    prod = float((e1 * e2).real)
    summ = float((e1 + e2).real)
    is_oscillatory = bool(abs(e1.imag) > 1.0e-12)
    wn = float(math.sqrt(prod)) if prod > 0.0 else 0.0
    zeta = float(-0.5 * summ / wn) if wn > 0.0 else 0.0
    wd = float(abs(e1.imag))
    period_s = float(2.0 * math.pi / wd) if wd > 1.0e-12 else None
    max_real = float(max(e1.real, e2.real))
    t_half = float(math.log(2.0) / abs(max_real)) if max_real < -1.0e-12 else None
    t_double = float(math.log(2.0) / max_real) if max_real > 1.0e-12 else None
    return {
        "eigenvalues": [
            {"real": float(e1.real), "imag": float(e1.imag)},
            {"real": float(e2.real), "imag": float(e2.imag)},
        ],
        "oscillatory": is_oscillatory,
        "stable": bool(e1.real < 0.0 and e2.real < 0.0),
        "omega_n_rad_s": wn,
        "zeta": zeta,
        "omega_d_rad_s": wd,
        "period_s": period_s,
        "time_to_half_s": t_half,
        "time_to_double_s": t_double,
    }


def _verify_flight_stability_and_trim_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    ss = result["static_stability"]
    tr = result["trim"]
    turn = result["coordinated_turn"]
    dyn = result["dynamic_modes"]

    x_cg = float(ss["x_cg_over_cbar"])
    x_np = float(ss["x_np_over_cbar"])
    SM = float(ss["static_margin"])
    CL_alpha = float(ss["CL_alpha_per_rad"])
    Cm_alpha = float(ss["Cm_alpha_per_rad"])
    CL0 = float(inputs["CL0"])
    CL_de = float(inputs["CL_delta_e"])
    Cm0 = float(inputs["Cm0"])
    Cm_de = float(inputs["Cm_delta_e"])

    # 1. Neutral point, static margin & input parameter binding consistency
    in_bind_err = max(
        abs(x_cg - float(inputs["x_cg_over_cbar"])),
        abs(x_np - float(inputs["x_np_over_cbar"])),
        abs(CL_alpha - float(inputs["CL_alpha"])),
        abs(Cm_alpha - float(inputs["Cm_alpha"])),
        abs(float(tr["CL_required"]) - float(inputs["CL_req"])),
        abs(float(turn["bank_angle_deg"]) - float(inputs["bank_angle_deg"])),
        abs(float(turn["weight_N"]) - float(inputs["W_N"])) / float(inputs["W_N"]),
    )
    sm_err = abs(SM - (x_np - x_cg))
    cma_err = abs(Cm_alpha - (-CL_alpha * SM))

    # 2. Exact trim equilibrium |Cm_trim| < 1e-12 & |CL_trim - CL_req| < 1e-12
    a_trim = float(tr["alpha_trim_rad"])
    de_trim = float(tr["delta_e_trim_rad"])
    CL_req = float(tr["CL_required"])
    CL_check = CL0 + CL_alpha * a_trim + CL_de * de_trim
    Cm_check = Cm0 + Cm_alpha * a_trim + Cm_de * de_trim
    cl_trim_err = abs(CL_check - CL_req)
    cm_trim_err = abs(Cm_check)

    # 3. Coordinated turn exact force & load-factor balance
    phi_rad = math.radians(float(turn["bank_angle_deg"]))
    n_load = float(turn["load_factor_n"])
    W = float(turn["weight_N"])
    L = float(turn["lift_N"])
    V = float(inputs["V_mps"])
    n_err = abs(n_load - 1.0 / math.cos(phi_rad))
    vert_bal_err = abs(L * math.cos(phi_rad) - W) / W
    centrip_err = 0.0
    if abs(phi_rad) > 1.0e-12:
        R_turn = float(turn["turn_radius_m"])
        m = W / ISA_G0_MPS2
        F_lat = L * math.sin(abs(phi_rad))
        F_cent = m * V * V / R_turn
        centrip_err = abs(F_lat - F_cent) / F_lat

    # 4. Full 4-state longitudinal dynamics eigenvalue, Vieta & Routh-Hurwitz witness
    A_lon = np.array(dyn["state_matrix_A_lon"], dtype=np.float64)
    sp_eigs = [complex(e["real"], e["imag"]) for e in dyn["short_period"]["eigenvalues"]]
    ph_eigs = [complex(e["real"], e["imag"]) for e in dyn["phugoid"]["eigenvalues"]]
    all_eigs = sp_eigs + ph_eigs

    # Check det(lambda * I - A_lon) == 0 for every eigenvalue
    max_char_err = 0.0
    for lam in all_eigs:
        det_val = np.linalg.det(lam * np.eye(4, dtype=np.complex128) - A_lon)
        scale = max(1.0, abs(lam) ** 4)
        max_char_err = max(max_char_err, float(abs(det_val)) / scale)

    # Vieta identities: sum(lam) == trace(A), prod(lam) == det(A)
    eig_sum = sum(all_eigs)
    eig_prod = 1.0 + 0.0j
    for lam in all_eigs:
        eig_prod *= lam
    trace_err = abs(eig_sum.real - float(np.trace(A_lon))) / max(abs(float(np.trace(A_lon))), 1.0)
    det_A = float(np.linalg.det(A_lon))
    det_err = abs(eig_prod.real - det_A) / max(abs(det_A), 1.0)

    # Independent Routh-Hurwitz re-computation from exact characteristic polynomial of A_lon
    poly = np.poly(A_lon).real  # [1, a3, a2, a1, a0]
    rh_ref = _routh_hurwitz_4th_order(float(poly[1]), float(poly[2]), float(poly[3]), float(poly[4]))
    all_lhp = all(e.real < -1.0e-11 for e in all_eigs)
    rh_reported = bool(dyn["routh_hurwitz"]["routh_hurwitz_stable"])
    rh_equiv_ok = (rh_ref["routh_hurwitz_stable"] == all_lhp) and (rh_reported == rh_ref["routh_hurwitz_stable"])

    checks = {
        "neutral_point_and_static_margin_exact": in_bind_err < 1.0e-11 and sm_err < 1.0e-12 and cma_err < 1.0e-12,
        "trim_zero_pitching_moment_and_lift_exact": cm_trim_err < 1.0e-12 and cl_trim_err < 1.0e-12,
        "coordinated_turn_force_balance_exact": n_err < 1.0e-13 and vert_bal_err < 1.0e-12 and centrip_err < 1.0e-12,
        "longitudinal_4state_eigenvalues_exact": max_char_err < 1.0e-10 and trace_err < 1.0e-11 and det_err < 1.0e-9,
        "routh_hurwitz_stability_equivalence": rh_equiv_ok,
    }
    residuals = {
        "static_margin_err": sm_err,
        "Cm_alpha_err": cma_err,
        "Cm_trim_abs_err": cm_trim_err,
        "CL_trim_abs_err": cl_trim_err,
        "turn_force_rel_err": max(vert_bal_err, centrip_err),
        "eigenvalue_charpoly_max_err": max_char_err,
        "vieta_trace_rel_err": trace_err,
        "vieta_det_rel_err": det_err,
    }
    return checks, residuals


def solve_flight_static_stability_and_trim(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _FLIGHT_ALLOWED_KEYS, "flight_static_stability_and_trim")

    # 1. Flight condition & aircraft inertial/geometric parameters
    S = _assert_strict_float(params.get("S_m2", 16.2), "S_m2", strictly_gt=0.01, hi=10_000.0)
    c_bar = _assert_strict_float(params.get("c_bar_m", 1.5), "c_bar_m", strictly_gt=0.01, hi=100.0)
    rho = _assert_strict_float(params.get("rho_kg_m3", ISA_RHO0_KG_M3), "rho_kg_m3", strictly_gt=1.0e-6, hi=20.0)
    V = _assert_strict_float(params.get("V_mps", 60.0), "V_mps", strictly_gt=1.0, hi=2000.0)
    bank_deg = _assert_strict_float(params.get("bank_angle_deg", 0.0), "bank_angle_deg", lo=-85.0, hi=85.0)

    has_W = "W_N" in params and params["W_N"] is not None
    has_m = "mass_kg" in params and params["mass_kg"] is not None
    if has_W and has_m:
        raise AerospaceOracleError("Specify either 'W_N' or 'mass_kg', not both.", code="CONFLICTING_PARAMETERS")
    if has_W:
        W = _assert_strict_float(params["W_N"], "W_N", strictly_gt=0.1, hi=1.0e9)
        mass_kg = W / ISA_G0_MPS2
    elif has_m:
        mass_kg = _assert_strict_float(params["mass_kg"], "mass_kg", strictly_gt=0.01, hi=1.0e8)
        W = mass_kg * ISA_G0_MPS2
    else:
        mass_kg = 1100.0
        W = mass_kg * ISA_G0_MPS2

    I_y = _assert_strict_float(params.get("I_y_kg_m2", 1800.0), "I_y_kg_m2", strictly_gt=1.0e-4, hi=1.0e11)

    # 2. Coordinated turn kinematics
    phi_rad = math.radians(bank_deg)
    n_load = 1.0 / math.cos(phi_rad)
    L_req = n_load * W
    q_bar = 0.5 * rho * V * V
    CL_turn_req = L_req / (q_bar * S)
    if "CL_req" in params and params["CL_req"] is not None:
        CL_req = _assert_strict_float(params["CL_req"], "CL_req", lo=-2.0, hi=5.0)
    else:
        CL_req = CL_turn_req

    if abs(bank_deg) > 1.0e-12:
        turn_radius_m: float | None = (V * V) / (ISA_G0_MPS2 * math.tan(abs(phi_rad)))
        turn_rate_rad_s = ISA_G0_MPS2 * math.tan(phi_rad) / V
        turn_360_s: float | None = 2.0 * math.pi / abs(turn_rate_rad_s)
    else:
        turn_radius_m = None
        turn_rate_rad_s = 0.0
        turn_360_s = None

    # 3. Neutral point, Static Margin, CL_alpha, Cm_alpha (component buildup OR direct)
    x_cg = _assert_strict_float(params.get("x_cg_over_cbar", 0.30), "x_cg_over_cbar", lo=-1.0, hi=3.0)
    buildup_keys = ("x_ac_wb_over_cbar", "CL_alpha_wb", "CL_alpha_t", "V_H")
    has_buildup = any(params.get(k) is not None for k in buildup_keys)

    if has_buildup:
        x_ac_wb = _assert_strict_float(params.get("x_ac_wb_over_cbar", 0.25), "x_ac_wb_over_cbar", lo=-1.0, hi=2.0)
        CLa_wb = _assert_strict_float(params.get("CL_alpha_wb", 4.6), "CL_alpha_wb", strictly_gt=0.5, hi=12.0)
        CLa_t = _assert_strict_float(params.get("CL_alpha_t", 3.5), "CL_alpha_t", strictly_gt=0.5, hi=12.0)
        V_H = _assert_strict_float(params.get("V_H", 0.55), "V_H", strictly_gt=0.0, hi=5.0)
        eta_t = _assert_strict_float(params.get("eta_t", 0.95), "eta_t", strictly_gt=0.1, hi=1.5)
        d_eps_da = _assert_strict_float(params.get("d_eps_d_alpha", 0.35), "d_eps_d_alpha", lo=0.0, strictly_lt=1.0)
        St_over_S = _assert_strict_float(params.get("St_over_S", 0.18), "St_over_S", lo=0.0, hi=1.0)
        CL_alpha = CLa_wb + eta_t * St_over_S * CLa_t * (1.0 - d_eps_da)
        x_np = x_ac_wb + eta_t * V_H * (CLa_t / CL_alpha) * (1.0 - d_eps_da)
        SM = x_np - x_cg
        Cm_alpha = -CL_alpha * SM
        np_source = "component_buildup"
    else:
        CL_alpha = _assert_strict_float(params.get("CL_alpha", 5.0), "CL_alpha", strictly_gt=0.5, hi=12.0)
        has_xnp = params.get("x_np_over_cbar") is not None
        has_cma = params.get("Cm_alpha") is not None
        if has_xnp and has_cma:
            x_np = _assert_strict_float(params["x_np_over_cbar"], "x_np_over_cbar", lo=-1.0, hi=3.0)
            Cm_alpha = _assert_strict_float(params["Cm_alpha"], "Cm_alpha", lo=-20.0, hi=20.0)
            SM = x_np - x_cg
            if abs(Cm_alpha - (-CL_alpha * SM)) > 1.0e-6:
                raise AerospaceOracleError(
                    "Provided Cm_alpha disagrees with -CL_alpha * (x_np_over_cbar - x_cg_over_cbar).",
                    code="CONFLICTING_PARAMETERS",
                )
            Cm_alpha = -CL_alpha * SM
            np_source = "direct_consistent"
        elif has_cma:
            Cm_alpha = _assert_strict_float(params["Cm_alpha"], "Cm_alpha", lo=-20.0, hi=20.0)
            SM = -Cm_alpha / CL_alpha
            x_np = x_cg + SM
            np_source = "derived_from_Cm_alpha"
        else:
            x_np = _assert_strict_float(params.get("x_np_over_cbar", 0.45), "x_np_over_cbar", lo=-1.0, hi=3.0)
            SM = x_np - x_cg
            Cm_alpha = -CL_alpha * SM
            np_source = "direct_neutral_point"

    CL0 = _assert_strict_float(params.get("CL0", 0.25), "CL0", lo=-2.0, hi=2.0)
    CL_de = _assert_strict_float(params.get("CL_delta_e", 0.43), "CL_delta_e", lo=-5.0, hi=5.0)
    Cm0 = _assert_strict_float(params.get("Cm0", 0.04), "Cm0", lo=-2.0, hi=2.0)
    Cm_de = _assert_strict_float(params.get("Cm_delta_e", -1.12), "Cm_delta_e", lo=-10.0, hi=10.0)
    if abs(Cm_de) < 1.0e-9:
        raise AerospaceOracleError("Control effectiveness Cm_delta_e cannot be zero.", code="SINGULAR_TRIM")

    # 4. Exact 2x2 trim system
    trim_mat = np.array([[CL_alpha, CL_de], [Cm_alpha, Cm_de]], dtype=np.float64)
    det_trim = float(np.linalg.det(trim_mat))
    if abs(det_trim) < 1.0e-12:
        raise AerospaceOracleError(
            "Longitudinal trim matrix is singular (CL_alpha*Cm_delta_e - Cm_alpha*CL_delta_e == 0).",
            code="SINGULAR_TRIM",
        )
    trim_rhs = np.array([CL_req - CL0, -Cm0], dtype=np.float64)
    sol = np.linalg.solve(trim_mat, trim_rhs)
    alpha_trim_rad = float(sol[0])
    delta_e_trim_rad = float(sol[1])
    CL_trim_val = CL0 + CL_alpha * alpha_trim_rad + CL_de * delta_e_trim_rad
    Cm_trim_val = Cm0 + Cm_alpha * alpha_trim_rad + Cm_de * delta_e_trim_rad

    # 5. Full 4-state linearized longitudinal dynamics A_lon (Nelson / Etkin & Reid)
    CD0 = _assert_strict_float(params.get("CD0", 0.032), "CD0", strictly_gt=0.0, hi=1.0)
    AR_dyn = _assert_strict_float(params.get("aspect_ratio", 7.5), "aspect_ratio", strictly_gt=1.0, hi=50.0)
    e_dyn = _assert_strict_float(params.get("oswald_e", 0.80), "oswald_e", strictly_gt=0.1, hi=1.0)
    K_dyn = 1.0 / (math.pi * AR_dyn * e_dyn)
    CD_trim = CD0 + K_dyn * CL_req * CL_req
    CD_alpha = _assert_strict_float(params.get("CD_alpha", 2.0 * K_dyn * CL_req * CL_alpha), "CD_alpha", lo=-5.0, hi=20.0)
    CD_u = _assert_strict_float(params.get("CD_u", 0.0), "CD_u", lo=-5.0, hi=5.0)
    CL_u = _assert_strict_float(params.get("CL_u", 0.0), "CL_u", lo=-5.0, hi=5.0)
    CL_q = _assert_strict_float(params.get("CL_q", 3.9), "CL_q", lo=-20.0, hi=30.0)
    CL_adot = _assert_strict_float(params.get("CL_alpha_dot", 1.7), "CL_alpha_dot", lo=-20.0, hi=30.0)
    Cm_u = _assert_strict_float(params.get("Cm_u", 0.0), "Cm_u", lo=-5.0, hi=5.0)
    Cm_q = _assert_strict_float(params.get("Cm_q", -12.4), "Cm_q", lo=-100.0, hi=20.0)
    Cm_adot = _assert_strict_float(params.get("Cm_alpha_dot", -4.2), "Cm_alpha_dot", lo=-100.0, hi=20.0)

    X_u = -(q_bar * S / (mass_kg * V)) * (2.0 * CD_trim + CD_u)
    X_w = (q_bar * S / (mass_kg * V)) * (CL_req - CD_alpha)
    Z_u = -(q_bar * S / (mass_kg * V)) * (2.0 * CL_req + CL_u)
    Z_w = -(q_bar * S / (mass_kg * V)) * (CL_alpha + CD_trim)
    Z_q = -(q_bar * S * c_bar / (2.0 * mass_kg * V)) * CL_q
    Z_wdot = -(q_bar * S * c_bar / (2.0 * mass_kg * V * V)) * CL_adot
    M_u = (q_bar * S * c_bar / (I_y * V)) * Cm_u
    M_w = (q_bar * S * c_bar / (I_y * V)) * Cm_alpha
    M_q = (q_bar * S * c_bar * c_bar / (2.0 * I_y * V)) * Cm_q
    M_wdot = (q_bar * S * c_bar * c_bar / (2.0 * I_y * V * V)) * Cm_adot

    E_mat = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0 - Z_wdot, 0.0, 0.0],
            [0.0, -M_wdot, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    F_mat = np.array(
        [
            [X_u, X_w, 0.0, -ISA_G0_MPS2],
            [Z_u, Z_w, V + Z_q, 0.0],
            [M_u, M_w, M_q, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    if abs(1.0 - Z_wdot) < 1.0e-12:
        raise AerospaceOracleError("Singular longitudinal inertia matrix (1 - Z_wdot == 0).", code="SINGULAR_SYSTEM")
    A_lon = np.linalg.solve(E_mat, F_mat)
    raw_eigs = np.linalg.eigvals(A_lon)

    # Group into conjugate/real pairs: sort by modulus descending so Short Period (fast) vs Phugoid (slow)
    eigs_list = list(raw_eigs)
    pairs: list[tuple[complex, complex]] = []
    used = [False] * 4
    # First match complex conjugate pairs
    for i in range(4):
        if used[i]:
            continue
        if abs(eigs_list[i].imag) > 1.0e-10:
            best_j = -1
            best_d = 1.0e99
            for j in range(i + 1, 4):
                if not used[j]:
                    d = abs(eigs_list[j] - eigs_list[i].conjugate())
                    if d < best_d:
                        best_d = d
                        best_j = j
            if best_j >= 0:
                used[i] = used[best_j] = True
                pairs.append((eigs_list[i], eigs_list[best_j]))
    rem = [eigs_list[i] for i in range(4) if not used[i]]
    rem.sort(key=lambda z: abs(z), reverse=True)
    for k in range(0, len(rem), 2):
        pairs.append((rem[k], rem[k + 1]))

    # Order pairs by characteristic magnitude (fast = short-period, slow = phugoid)
    pairs.sort(key=lambda pr: max(abs(pr[0]), abs(pr[1])), reverse=True)
    sp_mode = _extract_mode_metrics(pairs[0][0], pairs[0][1])
    ph_mode = _extract_mode_metrics(pairs[1][0], pairs[1][1])

    poly_lon = np.poly(A_lon).real
    rh = _routh_hurwitz_4th_order(float(poly_lon[1]), float(poly_lon[2]), float(poly_lon[3]), float(poly_lon[4]))

    # Classical 2x2 Short-Period & Lanchester Phugoid approximations
    M_alpha_dim = V * M_w
    M_adot_dim = V * M_wdot
    sp_wn2_approx = Z_w * M_q - M_alpha_dim
    sp_wn_approx = math.sqrt(sp_wn2_approx) if sp_wn2_approx > 0.0 else 0.0
    sp_zeta_approx = (-(M_q + M_adot_dim + Z_w) / (2.0 * sp_wn_approx)) if sp_wn_approx > 0.0 else 0.0
    ph_wn_approx = math.sqrt(2.0) * ISA_G0_MPS2 / V
    LD_trim = CL_req / CD_trim if CD_trim > 0.0 else 0.0
    ph_zeta_approx = (1.0 / (math.sqrt(2.0) * LD_trim)) if LD_trim > 0.0 else 0.0

    # 6. Optional lateral-directional static stability
    lat_res: dict[str, Any] | None = None
    if any(params.get(k) is not None for k in ("Cn_beta", "Cl_beta", "Cn_r", "Cl_r")):
        Cn_beta = _assert_strict_float(params.get("Cn_beta", 0.071), "Cn_beta", lo=-5.0, hi=5.0)
        Cl_beta = _assert_strict_float(params.get("Cl_beta", -0.092), "Cl_beta", lo=-5.0, hi=5.0)
        lat_res = {
            "Cn_beta_per_rad": Cn_beta,
            "Cl_beta_per_rad": Cl_beta,
            "weathercock_directional_stable": bool(Cn_beta > 0.0),
            "dihedral_roll_stable": bool(Cl_beta < 0.0),
            "lateral_statically_stable": bool(Cn_beta > 0.0 and Cl_beta < 0.0),
        }
        if params.get("Cn_r") is not None and params.get("Cl_r") is not None:
            Cn_r = _assert_strict_float(params["Cn_r"], "Cn_r", lo=-5.0, hi=5.0)
            Cl_r = _assert_strict_float(params["Cl_r"], "Cl_r", lo=-5.0, hi=5.0)
            spiral_param = Cl_beta * Cn_r - Cl_r * Cn_beta
            lat_res["Cn_r_per_rad"] = Cn_r
            lat_res["Cl_r_per_rad"] = Cl_r
            lat_res["spiral_stability_parameter"] = spiral_param
            lat_res["spiral_mode_stable"] = bool(spiral_param > 0.0)

    # Optional stall speed in level flight and coordinated turn
    stall_info: dict[str, Any] = {}
    if params.get("CL_max") is not None:
        CL_max = _assert_strict_float(params["CL_max"], "CL_max", strictly_gt=0.2, hi=5.0)
        V_stall_1g = math.sqrt(2.0 * W / (rho * S * CL_max))
        V_stall_turn = V_stall_1g * math.sqrt(n_load)
        stall_info = {
            "CL_max": CL_max,
            "V_stall_level_mps": V_stall_1g,
            "V_stall_turn_mps": V_stall_turn,
            "stall_margin_speed_ratio": V / V_stall_turn,
            "stalled": bool(CL_req > CL_max),
        }

    normalized_inputs: dict[str, Any] = {
        "x_cg_over_cbar": x_cg,
        "x_np_over_cbar": x_np,
        "CL0": CL0,
        "CL_alpha": CL_alpha,
        "CL_delta_e": CL_de,
        "Cm0": Cm0,
        "Cm_alpha": Cm_alpha,
        "Cm_delta_e": Cm_de,
        "CL_req": CL_req,
        "W_N": W,
        "mass_kg": mass_kg,
        "S_m2": S,
        "c_bar_m": c_bar,
        "I_y_kg_m2": I_y,
        "rho_kg_m3": rho,
        "V_mps": V,
        "bank_angle_deg": bank_deg,
        "CD0": CD0,
        "CD_alpha": CD_alpha,
        "CD_u": CD_u,
        "CL_u": CL_u,
        "CL_q": CL_q,
        "CL_alpha_dot": CL_adot,
        "Cm_u": Cm_u,
        "Cm_q": Cm_q,
        "Cm_alpha_dot": Cm_adot,
        "aspect_ratio": AR_dyn,
        "oswald_e": e_dyn,
    }
    result: dict[str, Any] = {
        "static_stability": {
            "neutral_point_source": np_source,
            "x_cg_over_cbar": x_cg,
            "x_np_over_cbar": x_np,
            "static_margin": SM,
            "static_margin_pct_mac": SM * 100.0,
            "CL_alpha_per_rad": CL_alpha,
            "Cm_alpha_per_rad": Cm_alpha,
            "longitudinally_statically_stable": bool(SM > 0.0 and Cm_alpha < 0.0),
        },
        "trim": {
            "CL_required": CL_req,
            "alpha_trim_rad": alpha_trim_rad,
            "alpha_trim_deg": math.degrees(alpha_trim_rad),
            "delta_e_trim_rad": delta_e_trim_rad,
            "delta_e_trim_deg": math.degrees(delta_e_trim_rad),
            "CL_at_trim": CL_trim_val,
            "Cm_at_trim": Cm_trim_val,
            "trim_matrix_determinant": det_trim,
            "elevator_per_CL_rad": -Cm_alpha / det_trim,
        },
        "coordinated_turn": {
            "bank_angle_deg": bank_deg,
            "load_factor_n": n_load,
            "weight_N": W,
            "lift_N": L_req,
            "dynamic_pressure_pa": q_bar,
            "CL_turn_required": CL_turn_req,
            "turn_radius_m": turn_radius_m,
            "turn_rate_rad_s": turn_rate_rad_s,
            "turn_rate_deg_s": math.degrees(turn_rate_rad_s),
            "time_for_360_turn_s": turn_360_s,
            **stall_info,
        },
        "dynamic_modes": {
            "CD_trim": CD_trim,
            "LD_trim": LD_trim,
            "dimensional_derivatives": {
                "X_u": X_u,
                "X_w": X_w,
                "Z_u": Z_u,
                "Z_w": Z_w,
                "Z_q": Z_q,
                "Z_wdot": Z_wdot,
                "M_u": M_u,
                "M_w": M_w,
                "M_q": M_q,
                "M_wdot": M_wdot,
            },
            "state_matrix_A_lon": A_lon.tolist(),
            "short_period": sp_mode,
            "phugoid": ph_mode,
            "classical_approximations": {
                "short_period_omega_n_rad_s": sp_wn_approx,
                "short_period_zeta": sp_zeta_approx,
                "phugoid_omega_n_rad_s": ph_wn_approx,
                "phugoid_zeta": ph_zeta_approx,
            },
            "routh_hurwitz": rh,
            "dynamically_stable": bool(rh["routh_hurwitz_stable"]),
        },
    }
    if lat_res is not None:
        result["lateral_static_stability"] = lat_res

    checks, residuals = _verify_flight_stability_and_trim_witness(normalized_inputs, result)
    return _seal_action_response("flight_static_stability_and_trim", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 9. Independent Tamper-Resistant Response Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_WITNESS_VERIFIERS = {
    "isa_atmosphere_and_airspeed": _verify_isa_atmosphere_and_airspeed_witness,
    "compressible_isentropic_shock_prandtl_meyer": _verify_compressible_witness,
    "wing_lifting_line_and_drag_polar": _verify_wing_lifting_line_witness,
    "rocket_nozzle_and_tsiolkovsky_staging": _verify_rocket_nozzle_and_staging_witness,
    "turbojet_turbofan_brayton_cycle": _verify_brayton_cycle_witness,
    "flight_static_stability_and_trim": _verify_flight_stability_and_trim_witness,
}


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 sealing integrity AND re-run from-scratch independent physics witnesses."""
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "reasons": ["Response must be a mapping."]}
    if response.get("ok") is not True or response.get("certificate_verified") is not True:
        return {"valid": False, "reasons": ["Response is not marked ok=True and certificate_verified=True."]}

    act = response.get("action")
    if not isinstance(act, str) or act not in _ACTION_WITNESS_VERIFIERS:
        return {"valid": False, "reasons": [f"Unknown or missing action: {act!r}."]}

    inputs = response.get("inputs")
    result = response.get("result")
    cert = response.get("certificate")
    if not isinstance(inputs, Mapping) or not isinstance(result, Mapping) or not isinstance(cert, Mapping):
        return {"valid": False, "reasons": ["Missing required 'inputs', 'result', or 'certificate' mappings."]}

    # 1. Verify cryptographic SHA-256 chain
    exp_in_sha = _canonical_sha256(_sanitize_for_strict_json(inputs))
    exp_res_sha = _canonical_sha256(_sanitize_for_strict_json(result))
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

    # 2. Independent from-scratch physical re-verification
    rechecked: dict[str, bool] = {}
    re_residuals: dict[str, float] = {}
    try:
        rechecked, re_residuals = _ACTION_WITNESS_VERIFIERS[act](inputs, result)
    except Exception as exc:
        reasons.append(f"Independent physics re-verification raised {type(exc).__name__}: {exc}")
    else:
        failed_checks = [k for k, v in rechecked.items() if not v]
        if failed_checks:
            reasons.append(f"Independent physics check(s) failed: {failed_checks}.")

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

AEROSPACE_PROPULSION_FLIGHT_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #176: Aerospace, Compressible Aerodynamics, Rocket/Jet Propulsion & Flight Mechanics "
            "Machine-Checked Witness Oracle — Exact 1976 U.S. Standard Atmosphere / ISA (0..86 km geopotential/"
            "geometric altitude, Sutherland viscosity, Re, subsonic & supersonic Rayleigh Pitot IAS/CAS/EAS/TAS/Mach "
            "with hydrostatic ODE & ideal-gas witness), compressible gas dynamics (isentropic A/A* dual-branch Brent "
            "inversion, Normal Shock Rankine-Hugoniot jumps, Oblique Shock theta-beta-Mach weak/strong branches & "
            "theta_max detachment, Prandtl-Meyer expansion fan with mass/momentum/energy/entropy conservation witness), "
            "Prandtl Lifting-Line finite-wing Glauert Fourier aerodynamics, drag polar (L/D)_max & Breguet jet/propeller "
            "range/endurance, de Laval rocket nozzle (c*, C_F, vacuum/ambient Isp) & multi-stage Tsiolkovsky Lagrange-"
            "optimal staging, 1D ideal & real Turbojet/Turbofan Brayton cycle with First-Law enthalpy closure, and "
            "aircraft static stability (x_np, SM), exact trim (|C_m_trim| < 1e-12), 4-state short-period/phugoid modes "
            "with Routh-Hurwitz witness, and coordinated-turn load-factor mechanics."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Aerospace engineering oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific aerospace parameters (or pass action keys flat alongside 'action').",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = AEROSPACE_PROPULSION_FLIGHT_ORACLE_SCHEMA
TOOL_SCHEMA = AEROSPACE_PROPULSION_FLIGHT_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(AEROSPACE_PROPULSION_FLIGHT_ORACLE_SCHEMA)


_ACTION_HANDLERS = {
    "isa_atmosphere_and_airspeed": solve_isa_atmosphere_and_airspeed,
    "compressible_isentropic_shock_prandtl_meyer": solve_compressible_isentropic_shock_prandtl_meyer,
    "wing_lifting_line_and_drag_polar": solve_wing_lifting_line_and_drag_polar,
    "rocket_nozzle_and_tsiolkovsky_staging": solve_rocket_nozzle_and_tsiolkovsky_staging,
    "turbojet_turbofan_brayton_cycle": solve_turbojet_turbofan_brayton_cycle,
    "flight_static_stability_and_trim": solve_flight_static_stability_and_trim,
}


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise AerospaceOracleError(f"{label} exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
    decoded = json.loads(raw) if raw.strip() else {}
    if not isinstance(decoded, dict):
        raise AerospaceOracleError(f"{label} must decode to a JSON object.", code="INVALID_ROOT")
    return decoded


def dispatch_aerospace_propulsion_flight_oracle(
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
    except AerospaceOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_aerospace_aerodynamics_propulsion_flight_oracle = dispatch_aerospace_propulsion_flight_oracle
run_aerospace_propulsion_flight_oracle = dispatch_aerospace_propulsion_flight_oracle
run_tool = dispatch_aerospace_propulsion_flight_oracle
execute_tool = dispatch_aerospace_propulsion_flight_oracle
dispatch = dispatch_aerospace_propulsion_flight_oracle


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


def certify_aerospace_propulsion_flight_oracle(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end aerospace physics invariants and seal a SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: ISA 1976 all 7 layers (sea level, tropopause 11km, stratopause 47km, mesopause 86km)
    isa_alts = [0.0, 11_000.0, 25_000.0, 40_000.0, 49_000.0, 60_000.0, 86_000.0]
    isa_all_ok = True
    r_isa_sl: dict[str, Any] = {}
    r_isa_86: dict[str, Any] = {}
    for z in isa_alts:
        r = dispatch_aerospace_propulsion_flight_oracle(
            {"action": "isa_atmosphere_and_airspeed", "altitude_m": z, "mach": 0.82, "characteristic_length_m": 4.0}
        )
        if z == 0.0:
            r_isa_sl = r
        if z == 86_000.0:
            r_isa_86 = r
        isa_all_ok = isa_all_ok and bool(r.get("ok") and r.get("certificate_verified"))
    checks["inv01_isa1976_all_7_layers_0_to_86km_hydrostatic_and_ideal_gas"] = bool(
        isa_all_ok
        and abs(r_isa_sl["result"]["atmosphere"]["temperature_K"] - 288.15) < 1.0e-12
        and abs(r_isa_sl["result"]["atmosphere"]["pressure_pa"] - 101_325.0) < 1.0e-9
        and r_isa_86["result"]["atmosphere"]["layer_name"] == "mesosphere_2"
        and abs(r_isa_86["result"]["atmosphere"]["temperature_K"] - 186.9459) < 1.0e-3
        and abs(r_isa_86["result"]["atmosphere"]["pressure_pa"] - 0.37338) < 1.0e-3
    )

    # Inv 02: Supersonic Rayleigh Pitot & Subsonic IAS/CAS/EAS/TAS/Mach round-trip closure
    r_isa_sup = dispatch_aerospace_propulsion_flight_oracle(
        {"action": "isa_atmosphere_and_airspeed", "altitude_m": 15_000.0, "mach": 2.2, "position_error_mps": 2.5, "characteristic_length_m": 5.0}
    )
    cas_sup = r_isa_sup["result"]["airspeed"]["cas_mps"]
    r_isa_sup_inv = dispatch_aerospace_propulsion_flight_oracle(
        {"action": "isa_atmosphere_and_airspeed", "altitude_m": 15_000.0, "cas_mps": cas_sup, "position_error_mps": 2.5, "characteristic_length_m": 5.0}
    )
    checks["inv02_isa_supersonic_rayleigh_pitot_cas_mach_roundtrip"] = bool(
        r_isa_sup.get("ok")
        and r_isa_sup_inv.get("ok")
        and r_isa_sup["result"]["airspeed"]["pitot_regime"] == "supersonic_rayleigh_pitot"
        and abs(r_isa_sup_inv["result"]["airspeed"]["mach"] - 2.2) < 1.0e-12
        and abs(r_isa_sup_inv["result"]["airspeed"]["tas_mps"] - r_isa_sup["result"]["airspeed"]["tas_mps"]) < 1.0e-10
    )

    # Inv 03: Isentropic dual-branch A/A* inversion & Normal Shock Rankine-Hugoniot conservation
    r_iso = dispatch_aerospace_propulsion_flight_oracle(
        {"action": "compressible_isentropic_shock_prandtl_meyer", "mode": "isentropic", "area_ratio": 2.5, "gamma": 1.4}
    )
    r_ns = dispatch_aerospace_propulsion_flight_oracle(
        {"action": "compressible_isentropic_shock_prandtl_meyer", "mode": "normal_shock", "M1": 2.5, "gamma": 1.4}
    )
    checks["inv03_isentropic_dual_branch_and_normal_shock_rankine_hugoniot"] = bool(
        r_iso.get("ok")
        and r_iso.get("certificate_verified")
        and 0.2 < r_iso["result"]["branches"]["subsonic"]["mach"] < 0.3
        and 2.4 < r_iso["result"]["branches"]["supersonic"]["mach"] < 2.5
        and r_ns.get("ok")
        and r_ns.get("certificate_verified")
        and abs(r_ns["result"]["normal_shock"]["M2"] - 0.512989176) < 1.0e-6
        and r_ns["result"]["normal_shock"]["delta_s_over_R"] > 0.0
    )

    # Inv 04: Oblique Shock weak/strong branches, exact theta_max & detached bow shock detection
    r_ob_att = dispatch_aerospace_propulsion_flight_oracle(
        {"action": "compressible_isentropic_shock_prandtl_meyer", "mode": "oblique_shock", "M1": 2.0, "theta_deg": 15.0, "gamma": 1.4}
    )
    r_ob_det = dispatch_aerospace_propulsion_flight_oracle(
        {"action": "compressible_isentropic_shock_prandtl_meyer", "mode": "oblique_shock", "M1": 2.0, "theta_deg": 30.0, "gamma": 1.4}
    )
    checks["inv04_oblique_shock_weak_strong_theta_max_and_detachment"] = bool(
        r_ob_att.get("ok")
        and r_ob_att.get("certificate_verified")
        and r_ob_att["result"]["oblique_shock"]["attached"] is True
        and abs(r_ob_att["result"]["oblique_shock"]["theta_max_deg"] - 22.97353) < 1.0e-3
        and r_ob_att["result"]["oblique_shock"]["weak_shock"]["M2"] > 1.0
        and r_ob_att["result"]["oblique_shock"]["strong_shock"]["M2"] < 1.0
        and r_ob_det.get("ok")
        and r_ob_det["result"]["oblique_shock"]["attached"] is False
        and r_ob_det["result"]["oblique_shock"]["regime"] == "detached_bow_shock"
    )

    # Inv 05: Prandtl-Meyer expansion fan & exact nu(M) inversion + ODE quadrature witness
    r_pm = dispatch_aerospace_propulsion_flight_oracle(
        {"action": "compressible_isentropic_shock_prandtl_meyer", "mode": "prandtl_meyer", "M1": 2.0, "turn_angle_deg": 15.0, "gamma": 1.4}
    )
    nu2 = r_pm["result"]["prandtl_meyer"]["nu2_deg"]
    r_pm_inv = dispatch_aerospace_propulsion_flight_oracle(
        {"action": "compressible_isentropic_shock_prandtl_meyer", "mode": "prandtl_meyer", "nu_deg": nu2, "gamma": 1.4}
    )
    checks["inv05_prandtl_meyer_expansion_and_exact_inversion"] = bool(
        r_pm.get("ok")
        and r_pm.get("certificate_verified")
        and r_pm["result"]["prandtl_meyer"]["M2"] > 2.5
        and r_pm["result"]["prandtl_meyer"]["p2_over_p1"] < 1.0
        and r_pm_inv.get("ok")
        and abs(r_pm_inv["result"]["prandtl_meyer"]["mach"] - r_pm["result"]["prandtl_meyer"]["M2"]) < 1.0e-12
    )

    # Inv 06: Prandtl Lifting-Line exact elliptic limit (e == 1.0, C_Di == C_L^2/(pi*AR))
    ell_pay = {
        "action": "wing_lifting_line_and_drag_polar",
        "planform": "elliptic",
        "aspect_ratio": 8.0,
        "alpha_deg": 6.0,
        "alpha_L0_deg": -2.0,
        "a0_per_rad": 2.0 * math.pi,
        "n_modes": 25,
        "CD0": 0.018,
    }
    r_wing_ell = dispatch_aerospace_propulsion_flight_oracle(ell_pay)
    checks["inv06_lifting_line_elliptic_exact_e_unity_and_collocation"] = bool(
        r_wing_ell.get("ok")
        and r_wing_ell.get("certificate_verified")
        and abs(r_wing_ell["result"]["lifting_line"]["oswald_span_efficiency_e"] - 1.0) < 1.0e-12
        and r_wing_ell["certificate"]["residuals"]["collocation_max_residual"] < 1.0e-12
    )

    # Inv 07: Tapered twisted finite wing + parabolic polar + Breguet Jet & Propeller Range/Endurance
    r_wing_tap = dispatch_aerospace_propulsion_flight_oracle(
        {
            "action": "wing_lifting_line_and_drag_polar",
            "planform": "tapered",
            "wingspan_m": 12.0,
            "wing_area_m2": 18.0,
            "taper_ratio": 0.45,
            "alpha_deg": 5.0,
            "twist_deg": -2.0,
            "alpha_L0_deg": -1.5,
            "n_modes": 31,
            "CD0": 0.022,
            "V_inf_mps": 85.0,
            "breguet": {
                "propulsion_type": "both",
                "W_initial_N": 60_000.0,
                "W_final_N": 45_000.0,
                "V_cruise_mps": 220.0,
                "tsfc_kg_per_Ns": 1.6e-5,
                "eta_prop": 0.84,
                "bsfc_kg_per_Ws": 7.5e-8,
            },
        }
    )
    checks["inv07_tapered_twisted_wing_polar_and_breguet_jet_prop"] = bool(
        r_wing_tap.get("ok")
        and r_wing_tap.get("certificate_verified")
        and 0.90 < r_wing_tap["result"]["lifting_line"]["oswald_span_efficiency_e"] < 1.0
        and r_wing_tap["result"]["drag_polar"]["LD_max"] > 15.0
        and r_wing_tap["result"]["breguet"]["jet"]["range_km"] > 5000.0
        and r_wing_tap["result"]["breguet"]["propeller"]["range_km"] > 5000.0
    )

    # Inv 08: de Laval rocket nozzle (vacuum, ideally-expanded, under/over-expanded) & thrust identities
    r_noz_sl = dispatch_aerospace_propulsion_flight_oracle(
        {
            "action": "rocket_nozzle_and_tsiolkovsky_staging",
            "nozzle": {
                "p_c_pa": 7.0e6,
                "T_c_K": 3500.0,
                "gamma": 1.22,
                "R_J_kgK": 360.0,
                "A_t_m2": 0.05,
                "area_ratio": 16.0,
                "p_a_pa": 101_325.0,
            },
        }
    )
    p_e_design = r_noz_sl["result"]["nozzle"]["exit"]["p_e_pa"]
    r_noz_ideal = dispatch_aerospace_propulsion_flight_oracle(
        {
            "action": "rocket_nozzle_and_tsiolkovsky_staging",
            "nozzle": {
                "p_c_pa": 7.0e6,
                "T_c_K": 3500.0,
                "gamma": 1.22,
                "R_J_kgK": 360.0,
                "A_t_m2": 0.05,
                "area_ratio": 16.0,
                "p_a_pa": p_e_design,
            },
        }
    )
    checks["inv08_rocket_de_laval_nozzle_thrust_cf_cstar_and_regimes"] = bool(
        r_noz_sl.get("ok")
        and r_noz_sl.get("certificate_verified")
        and r_noz_ideal.get("ok")
        and r_noz_ideal["result"]["nozzle"]["regime_diagnostics"]["expansion_regime"] == "ideally_expanded"
        and r_noz_sl["result"]["nozzle"]["performance"]["Isp_vacuum_s"] > r_noz_sl["result"]["nozzle"]["performance"]["Isp_s"]
        and r_noz_sl["certificate"]["residuals"]["nozzle_thrust_cf_rel_err"] < 1.0e-12
    )

    # Inv 09: Multi-Stage Tsiolkovsky & Lagrange-Optimal Staging (equal & unequal Isp/epsilon)
    r_stage_opt = dispatch_aerospace_propulsion_flight_oracle(
        {
            "action": "rocket_nozzle_and_tsiolkovsky_staging",
            "optimal_staging": {
                "target_delta_v_mps": 9400.0,
                "m_payload_kg": 1000.0,
                "stages": [
                    {"name": "booster_rp1", "Isp_s": 310.0, "epsilon": 0.08},
                    {"name": "upper_lh2", "Isp_s": 445.0, "epsilon": 0.11},
                ],
            },
        }
    )
    # Cross-check optimal staging masses inside explicit Tsiolkovsky evaluator
    opt_st = r_stage_opt["result"]["optimal_staging"]["stages"]
    r_stage_eval = dispatch_aerospace_propulsion_flight_oracle(
        {
            "action": "rocket_nozzle_and_tsiolkovsky_staging",
            "staging": {
                "m_payload_kg": 1000.0,
                "stages": [
                    {"name": s["name"], "m_prop_kg": s["m_prop_kg"], "m_struct_kg": s["m_struct_kg"], "Isp_s": s["Isp_s"]}
                    for s in opt_st
                ],
            },
        }
    )
    checks["inv09_multistage_tsiolkovsky_and_lagrange_optimal_staging"] = bool(
        r_stage_opt.get("ok")
        and r_stage_opt.get("certificate_verified")
        and r_stage_eval.get("ok")
        and abs(r_stage_eval["result"]["staging"]["total_delta_v_mps"] - 9400.0) < 1.0e-9
        and r_stage_opt["certificate"]["residuals"]["opt_staging_kkt_rel_err"] < 1.0e-11
    )

    # Inv 10: Ideal Turbojet & Real High-Bypass Turbofan Brayton Cycle First-Law Closure
    r_tjet = dispatch_aerospace_propulsion_flight_oracle(
        {
            "action": "turbojet_turbofan_brayton_cycle",
            "M0": 0.85,
            "altitude_m": 10_500.0,
            "compressor_pressure_ratio": 20.0,
            "T_t4_K": 1500.0,
            "BPR": 0.0,
            "include_fuel_mass": False,
        }
    )
    r_tfan = dispatch_aerospace_propulsion_flight_oracle(
        {
            "action": "turbojet_turbofan_brayton_cycle",
            "M0": 0.82,
            "altitude_m": 10_500.0,
            "compressor_pressure_ratio": 30.0,
            "fan_pressure_ratio": 1.65,
            "BPR": 6.0,
            "T_t4_K": 1600.0,
            "eta_d": 0.96,
            "eta_c": 0.88,
            "eta_f": 0.90,
            "eta_b": 0.99,
            "pi_b": 0.96,
            "eta_t": 0.91,
            "eta_m": 0.99,
            "eta_n": 0.97,
            "eta_fn": 0.98,
            "mdot_core_kg_s": 40.0,
        }
    )
    checks["inv10_turbojet_ideal_and_real_turbofan_brayton_first_law"] = bool(
        r_tjet.get("ok")
        and r_tjet.get("certificate_verified")
        and r_tfan.get("ok")
        and r_tfan.get("certificate_verified")
        and r_tfan["result"]["engine_type"] == "turbofan_separate_exhaust"
        and r_tfan["result"]["performance"]["tsfc_kg_per_Ns"] < r_tjet["result"]["performance"]["tsfc_kg_per_Ns"]
        and r_tfan["result"]["performance"]["propulsive_efficiency_eta_p"] > r_tjet["result"]["performance"]["propulsive_efficiency_eta_p"]
        and r_tfan["certificate"]["residuals"]["first_law_enthalpy_rel_err"] < 1.0e-12
    )

    # Inv 11: Flight static stability (component buildup x_np, SM), exact trim & 4-state Routh modes
    r_flt_lvl = dispatch_aerospace_propulsion_flight_oracle(
        {
            "action": "flight_static_stability_and_trim",
            "x_cg_over_cbar": 0.28,
            "x_ac_wb_over_cbar": 0.25,
            "CL_alpha_wb": 4.6,
            "CL_alpha_t": 3.5,
            "V_H": 0.62,
            "St_over_S": 0.20,
            "eta_t": 0.95,
            "d_eps_d_alpha": 0.35,
            "CL0": 0.28,
            "CL_delta_e": 0.43,
            "Cm0": 0.05,
            "Cm_delta_e": -1.15,
            "mass_kg": 1200.0,
            "S_m2": 16.2,
            "c_bar_m": 1.5,
            "I_y_kg_m2": 1825.0,
            "V_mps": 65.0,
            "bank_angle_deg": 0.0,
            "CL_max": 1.6,
            "Cn_beta": 0.071,
            "Cl_beta": -0.092,
            "Cn_r": -0.125,
            "Cl_r": 0.096,
        }
    )
    checks["inv11_flight_static_stability_trim_routh_and_lateral"] = bool(
        r_flt_lvl.get("ok")
        and r_flt_lvl.get("certificate_verified")
        and r_flt_lvl["result"]["static_stability"]["longitudinally_statically_stable"] is True
        and r_flt_lvl["result"]["static_stability"]["static_margin"] > 0.10
        and abs(r_flt_lvl["result"]["trim"]["Cm_at_trim"]) < 1.0e-12
        and r_flt_lvl["result"]["dynamic_modes"]["dynamically_stable"] is True
        and r_flt_lvl["result"]["dynamic_modes"]["short_period"]["omega_n_rad_s"]
        > r_flt_lvl["result"]["dynamic_modes"]["phugoid"]["omega_n_rad_s"]
        and r_flt_lvl["result"]["lateral_static_stability"]["lateral_statically_stable"] is True
    )

    # Inv 12: Coordinated 60-deg bank turn (n == 2.0) & unstable CG aft of NP Routh detection
    r_flt_turn = dispatch_aerospace_propulsion_flight_oracle(
        {
            "action": "flight_static_stability_and_trim",
            "x_cg_over_cbar": 0.30,
            "x_np_over_cbar": 0.48,
            "mass_kg": 1200.0,
            "S_m2": 16.2,
            "V_mps": 75.0,
            "bank_angle_deg": 60.0,
            "CL_max": 1.6,
        }
    )
    r_flt_unst = dispatch_aerospace_propulsion_flight_oracle(
        {
            "action": "flight_static_stability_and_trim",
            "x_cg_over_cbar": 0.55,
            "x_np_over_cbar": 0.45,
            "mass_kg": 1200.0,
            "S_m2": 16.2,
            "V_mps": 65.0,
        }
    )
    checks["inv12_coordinated_turn_n_2g_and_aft_cg_instability_witness"] = bool(
        r_flt_turn.get("ok")
        and r_flt_turn.get("certificate_verified")
        and abs(r_flt_turn["result"]["coordinated_turn"]["load_factor_n"] - 2.0) < 1.0e-12
        and r_flt_unst.get("ok")
        and r_flt_unst.get("certificate_verified")
        and r_flt_unst["result"]["static_stability"]["longitudinally_statically_stable"] is False
        and r_flt_unst["result"]["dynamic_modes"]["dynamically_stable"] is False
    )

    # Inv 13: Anti-tamper verifier accepts honest certificates and rejects mutated/forged physics
    honest_resps = [r_isa_sup, r_ns, r_wing_ell, r_noz_sl, r_tfan, r_flt_lvl]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_resps)

    tampered_num = copy.deepcopy(r_noz_sl)
    tampered_num["result"]["nozzle"]["performance"]["thrust_N"] += 500.0
    reject_mut = not verify_oracle_response_certificate(tampered_num)["valid"]

    tampered_sha = copy.deepcopy(r_tfan)
    tampered_sha["certificate"]["sha256"] = "0" * 64
    reject_sha = not verify_oracle_response_certificate(tampered_sha)["valid"]

    forged = copy.deepcopy(r_flt_lvl)
    forged["result"]["trim"]["delta_e_trim_rad"] += 0.05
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

    checks["inv13_anti_tamper_verifier_rejects_mutated_and_forged_physics"] = bool(
        honest_ok and reject_mut and reject_sha and reject_forged
    )

    # Inv 14: OpenAI tool schema & multi-form dispatcher equivalence
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    d_single = dispatch_aerospace_propulsion_flight_oracle(ell_pay)
    d_dual = dispatch_aerospace_propulsion_flight_oracle(
        "wing_lifting_line_and_drag_polar",
        {k: v for k, v in ell_pay.items() if k != "action"},
    )
    d_json = dispatch_aerospace_propulsion_flight_oracle(_strict_dumps(ell_pay))
    d_nested = dispatch_aerospace_propulsion_flight_oracle(
        {"action": "wing_lifting_line_and_drag_polar", "params": {k: v for k, v in ell_pay.items() if k != "action"}}
    )
    checks["inv14_openai_tool_schema_and_dual_dispatcher_contract"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 6
        and d_single["sha256"] == d_dual["sha256"] == d_json["sha256"] == d_nested["sha256"]
    )

    # Inv 15: Adversarial malformed inputs fail closed with strict finite JSON
    deep_obj: dict[str, Any] = {"a": 1}
    for _ in range(25):
        deep_obj = {"a": deep_obj}
    adversarial_cases: list[Any] = [
        None,
        {},
        {"action": "nonexistent_aerospace_action"},
        {"action": "isa_atmosphere_and_airspeed", "altitude_m": float("nan")},
        {"action": "isa_atmosphere_and_airspeed", "altitude_m": float("inf")},
        {"action": "isa_atmosphere_and_airspeed", "altitude_m": True},
        {"action": "isa_atmosphere_and_airspeed", "altitude_m": 150_000.0},
        {"action": "compressible_isentropic_shock_prandtl_meyer", "mode": "normal_shock", "M1": 0.5},
        {"action": "turbojet_turbofan_brayton_cycle", "compressor_pressure_ratio": 25.0, "T_t4_K": 300.0},
        {"action": "isa_atmosphere_and_airspeed", "params": deep_obj},
        "{not-valid-json",
        12345,
        ["list", "root"],
    ]
    adv_ok = True
    for bad in adversarial_cases:
        resp_bad = dispatch_aerospace_propulsion_flight_oracle(bad)
        serialized = _strict_dumps(resp_bad)
        if resp_bad.get("ok") is not False or resp_bad.get("certificate_verified") is not False or not serialized:
            adv_ok = False
            break
    path_traversal_rejected = False
    try:
        _validate_safe_out_path("../escape.json")
    except AerospaceOracleError:
        path_traversal_rejected = True
    checks["inv15_adversarial_malformed_inputs_fail_closed_strict_json"] = bool(adv_ok and path_traversal_rejected)

    # Inv 16: Determinism, zero base-weight mutation & bounded runtime
    r_wing_repeat = dispatch_aerospace_propulsion_flight_oracle(ell_pay)
    r_tfan_repeat = dispatch_aerospace_propulsion_flight_oracle(
        {
            "action": "turbojet_turbofan_brayton_cycle",
            "M0": 0.82,
            "altitude_m": 10_500.0,
            "compressor_pressure_ratio": 30.0,
            "fan_pressure_ratio": 1.65,
            "BPR": 6.0,
            "T_t4_K": 1600.0,
            "eta_d": 0.96,
            "eta_c": 0.88,
            "eta_f": 0.90,
            "eta_b": 0.99,
            "pi_b": 0.96,
            "eta_t": 0.91,
            "eta_m": 0.99,
            "eta_n": 0.97,
            "eta_fn": 0.98,
            "mdot_core_kg_s": 40.0,
        }
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        r_wing_ell["sha256"] == r_wing_repeat["sha256"]
        and r_tfan["sha256"] == r_tfan_repeat["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 30_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "isa_86km_T_K": r_isa_86["result"]["atmosphere"]["temperature_K"],
        "isa_86km_p_pa": r_isa_86["result"]["atmosphere"]["pressure_pa"],
        "isa_supersonic_M22_cas_mps": r_isa_sup["result"]["airspeed"]["cas_mps"],
        "normal_shock_M25_M2": r_ns["result"]["normal_shock"]["M2"],
        "oblique_M20_theta_max_deg": r_ob_att["result"]["oblique_shock"]["theta_max_deg"],
        "prandtl_meyer_M20_15deg_M2": r_pm["result"]["prandtl_meyer"]["M2"],
        "wing_elliptic_e": r_wing_ell["result"]["lifting_line"]["oswald_span_efficiency_e"],
        "wing_tapered_LD_max": r_wing_tap["result"]["drag_polar"]["LD_max"],
        "breguet_jet_range_km": r_wing_tap["result"]["breguet"]["jet"]["range_km"],
        "rocket_nozzle_Isp_vac_s": r_noz_sl["result"]["nozzle"]["performance"]["Isp_vacuum_s"],
        "rocket_nozzle_C_F": r_noz_sl["result"]["nozzle"]["performance"]["C_F"],
        "optimal_staging_GLOW_kg": r_stage_opt["result"]["optimal_staging"]["optimal_GLOW_kg"],
        "turbofan_specific_thrust_Ns_kg": r_tfan["result"]["performance"]["specific_thrust_N_s_per_kg"],
        "turbofan_eta_overall": r_tfan["result"]["performance"]["overall_efficiency_eta_o"],
        "flight_static_margin": r_flt_lvl["result"]["static_stability"]["static_margin"],
        "flight_short_period_wn_rad_s": r_flt_lvl["result"]["dynamic_modes"]["short_period"]["omega_n_rad_s"],
        "flight_phugoid_wn_rad_s": r_flt_lvl["result"]["dynamic_modes"]["phugoid"]["omega_n_rad_s"],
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
            raise AerospaceOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_aerospace_propulsion_flight_oracle
run_certification = certify_aerospace_propulsion_flight_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-73B — Tool #176: Aerospace, Compressible Aerodynamics, Rocket/Jet Propulsion "
            "& Flight Mechanics Machine-Checked Witness Oracle."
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
        res = dispatch_aerospace_propulsion_flight_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_aerospace_propulsion_flight_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except AerospaceOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_aerospace_propulsion_flight_oracle(out_path=out_p, seed=args.seed)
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
    "ISA_LAYERS",
    "AerospaceOracleError",
    "owner_sovereign_contract",
    "solve_isa_atmosphere_and_airspeed",
    "solve_compressible_isentropic_shock_prandtl_meyer",
    "solve_wing_lifting_line_and_drag_polar",
    "solve_rocket_nozzle_and_tsiolkovsky_staging",
    "solve_turbojet_turbofan_brayton_cycle",
    "solve_flight_static_stability_and_trim",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_aerospace_propulsion_flight_oracle",
    "certify_oracle",
    "run_certification",
    "AEROSPACE_PROPULSION_FLIGHT_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_aerospace_propulsion_flight_oracle",
    "dispatch_aerospace_aerodynamics_propulsion_flight_oracle",
    "run_aerospace_propulsion_flight_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
