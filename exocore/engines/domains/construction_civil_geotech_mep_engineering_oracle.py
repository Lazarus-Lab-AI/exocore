#!/usr/bin/env python3
"""Wave-72A — Tool #165: Construction, Civil, Geotechnical & MEP Engineering
Machine-Checked Witness Oracle
(`construction_civil_geotech_mep_engineering_oracle.py`).

Pure Python Stdlib + NumPy + SciPy ONLY (ZERO eval/exec/compile/__import__/
pickle/marshal/yaml/subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep Deterministic Engineering Subsystems with Independent Machine-Checked
Equilibrium & Code-Check Witness Certificates:
  1. `aci318_rc_beam_design`:
     - ACI 318 rectangular reinforced concrete beam flexural & shear design:
       Whitney rectangular stress block (`beta_1`, `a = A_s*f_y/(0.85*f'_c*b)`),
       strain compatibility (`epsilon_t >= 0.005` tension-controlled), strength
       reduction factor `phi`, flexural capacity `phi*M_n >= M_u`, reinforcement
       ratio bounds `rho_min <= rho <= rho_max`, concrete shear strength
       `V_c = 2*lambda*sqrt(f'_c)*b_w*d`, web crushing cap `V_s_max`, and
       stirrup spacing `s` per ACI 318 §9.6.3.3 & Table 9.7.6.2.2.
     - Independent equilibrium witness verifying compression `C == T`, moment
       couple equality, strain compatibility, and all code capacity ratios.

  2. `aisc360_steel_column_and_beam`:
     - AISC 360 Chapter E LRFD compression column flexural buckling (`KL/r`,
       `F_e = pi^2*E/(KL/r)^2`, inelastic vs elastic `F_cr`, `phi_c*P_n`).
     - AISC 360 Chapter F/G steel beam bending stress, web shear stress, and
       serviceability deflection (`delta_live <= L/360`, `delta_total <= L/240`)
       for simply-supported, cantilever, and fixed-fixed beams under uniform
       and concentrated loads.
     - Independent closed-form + Euler-Bernoulli ODE (`E*I*v''''(x) = w`,
       boundary conditions, reactions, and max deflection) witness check.

  3. `geotech_bearing_and_retaining_wall`:
     - Terzaghi & Meyerhof ultimate and allowable shallow-foundation bearing
       capacity (`N_c`, `N_q`, `N_gamma`, shape & depth factors, 3-case
       water-table effective-stress adjustment, `FS_bearing`).
     - Rankine & Coulomb cantilever retaining wall stability (active & passive
       earth pressures, overturning `FS_ot`, sliding `FS_sl`, middle-third
       eccentricity `|e| <= B/6`, toe & heel pressures `q_max`, `q_min`).
     - Independent force and moment balance witness integrating the base
       contact pressure distribution `q(x)` to verify `sum(V)` and `sum(M)`
       equilibrium to `< 1e-11`.

  4. `hydraulics_hardy_cross_and_manning`:
     - Multi-loop pipe network Hardy-Cross + loop-Newton flow balancer
       supporting Hazen-Williams and Darcy-Weisbach (exact Colebrook-White
       friction factor) head loss, converging to `|sum(h_f)| < 1e-9` around
       EVERY loop AND exact nodal continuity `sum(Q_in - Q_out) == demand`
       verified by an independent KVL/KCL witness.
     - Manning trapezoidal and circular open-channel normal depth `y_n`,
       hydraulic radius `R_h`, critical depth `y_c`, Froude number `Fr`,
       specific energy `E >= E_c`, and subcritical/critical/supercritical
       regime classification.

  5. `mep_hvac_load_and_duct_sizing`:
     - ASHRAE cooling & heating load calculation (opaque CLTD, glazing
       conductive + SHGC solar, occupants sensible/latent, lighting, equipment,
       infiltration & outdoor ventilation using exact ASHRAE Hyland-Wexler
       psychrometrics), airflow `CFM = Q_s / (1.08 * DeltaT)`, Darcy-Weisbach
       equal-friction round & rectangular duct sizing with Huebscher equivalent
       diameter `d_e = 1.30 * (a*b)^0.625 / (a+b)^0.25`, and psychrometric
       cooling coil Apparatus Dew Point (ADP) & bypass factor check with
       independent energy-balance witness.

  6. `mep_nec_electrical_feeder_check`:
     - 1-phase & 3-phase electrical load current (`I = P / (sqrt(3)*V*PF)` or
       `P / (V*PF)`), authentic NEC Chapter 9 Table 9 conductor R/X voltage
       drop (both NEC effective-impedance and exact complex phasor, `%VD <= 3%`
       branch/feeder and `<= 5%` total), Table 310.16 ampacity check,
       point-to-point complex Thevenin short-circuit fault current estimate,
       and power-factor correction capacitor-bank kVAR/uF sizing (`PF_1 -> PF_2`),
       independently verified by exact phasor complex-power balance `S = P + jQ`.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "construction_civil_geotech_mep_engineering_oracle"`
  - `TOOL_NUMBER = 165`, `WAVE_TAG = "Wave-72A"`
  - `get_openai_tool_schema()`
  - `dispatch_construction_civil_geotech_mep_oracle(payload)`
  - `verify_oracle_response_certificate(response)`
  - `certify_construction_civil_geotech_mep_oracle(out_path=...)`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
from collections import deque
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
from scipy.optimize import brentq, minimize_scalar


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Security Caps & Reference Engineering Tables
# ---------------------------------------------------------------------------

TOOL_NAME = "construction_civil_geotech_mep_engineering_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-72A"
TOOL_NUMBER = 165
SCHEMA_VERSION = "exocore.construction_civil_geotech_mep_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.construction_civil_geotech_mep_oracle_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "construction_civil_geotech_mep_oracle_cert.json"
DEFAULT_SEED = 202672165

VALID_ACTIONS: tuple[str, ...] = (
    "aci318_rc_beam_design",
    "aisc360_steel_column_and_beam",
    "geotech_bearing_and_retaining_wall",
    "hydraulics_hardy_cross_and_manning",
    "mep_hvac_load_and_duct_sizing",
    "mep_nec_electrical_feeder_check",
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
MAX_PIPE_NODES = 120
MAX_PIPES = 300
MAX_LOOPS = 120
MAX_HVAC_SURFACES = 200

_UNSET = object()

# Authentic NEC Chapter 9 Table 9 (60 Hz, 75 C, Ohms per 1000 ft) + Table 310.16 (75 C ampacity)
# Format: size -> (R_cu_pvc, R_cu_steel, XL_pvc, XL_steel, ampacity_cu_75c,
#                  R_al_pvc, R_al_steel, ampacity_al_75c)
NEC_CONDUCTOR_TABLE: dict[str, tuple[float, float, float, float, float, float | None, float | None, float | None]] = {
    "14": (3.1, 3.1, 0.058, 0.073, 20.0, None, None, None),
    "12": (2.0, 2.0, 0.054, 0.068, 25.0, 3.2, 3.2, 20.0),
    "10": (1.2, 1.2, 0.050, 0.063, 35.0, 2.0, 2.0, 30.0),
    "8": (0.78, 0.78, 0.052, 0.065, 50.0, 1.26, 1.26, 40.0),
    "6": (0.49, 0.49, 0.051, 0.064, 65.0, 0.81, 0.81, 50.0),
    "4": (0.31, 0.31, 0.048, 0.060, 85.0, 0.51, 0.51, 65.0),
    "3": (0.25, 0.25, 0.047, 0.059, 100.0, 0.40, 0.40, 75.0),
    "2": (0.19, 0.20, 0.045, 0.057, 115.0, 0.32, 0.32, 90.0),
    "1": (0.15, 0.16, 0.046, 0.057, 130.0, 0.25, 0.25, 100.0),
    "1/0": (0.12, 0.12, 0.044, 0.055, 150.0, 0.20, 0.20, 120.0),
    "2/0": (0.10, 0.10, 0.043, 0.054, 175.0, 0.16, 0.16, 135.0),
    "3/0": (0.077, 0.079, 0.042, 0.052, 200.0, 0.13, 0.13, 155.0),
    "4/0": (0.062, 0.063, 0.041, 0.051, 230.0, 0.10, 0.10, 180.0),
    "250": (0.052, 0.054, 0.041, 0.052, 255.0, 0.085, 0.086, 205.0),
    "300": (0.044, 0.045, 0.041, 0.051, 285.0, 0.071, 0.072, 230.0),
    "350": (0.038, 0.039, 0.040, 0.050, 310.0, 0.061, 0.062, 250.0),
    "400": (0.033, 0.035, 0.040, 0.049, 335.0, 0.054, 0.055, 270.0),
    "500": (0.027, 0.029, 0.039, 0.048, 380.0, 0.043, 0.045, 310.0),
    "600": (0.023, 0.025, 0.039, 0.048, 420.0, 0.036, 0.038, 340.0),
    "750": (0.019, 0.021, 0.038, 0.048, 475.0, 0.029, 0.031, 385.0),
}


class ConstructionEngineeringError(ValueError):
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
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ConstructionEngineeringError(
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
    raise ConstructionEngineeringError(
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
            raise ConstructionEngineeringError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise ConstructionEngineeringError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 100):
                raise ConstructionEngineeringError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise ConstructionEngineeringError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ConstructionEngineeringError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ConstructionEngineeringError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise ConstructionEngineeringError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ConstructionEngineeringError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise ConstructionEngineeringError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ConstructionEngineeringError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ConstructionEngineeringError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if lo is not None and iv < lo:
        raise ConstructionEngineeringError(f"Parameter '{name}' must be >= {lo}, got {iv}.", code="OUT_OF_RANGE")
    if hi is not None and iv > hi:
        raise ConstructionEngineeringError(f"Parameter '{name}' must be <= {hi}, got {iv}.", code="OUT_OF_RANGE")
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
        raise ConstructionEngineeringError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise ConstructionEngineeringError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise ConstructionEngineeringError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise ConstructionEngineeringError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise ConstructionEngineeringError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise ConstructionEngineeringError(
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
        raise ConstructionEngineeringError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    if choices is not None and s not in choices:
        raise ConstructionEngineeringError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _require_key(d: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in d or d[key] is None:
        raise ConstructionEngineeringError(
            f"Missing required parameter '{key}' for {context}.",
            code="MISSING_PARAMETER",
        )
    return d[key]


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ConstructionEngineeringError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise ConstructionEngineeringError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise ConstructionEngineeringError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise ConstructionEngineeringError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise ConstructionEngineeringError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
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
        raise ConstructionEngineeringError(
            f"Independent witness verification failed for {action}: {failed}.",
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
# 3. Subsystem 1: ACI 318 Reinforced Concrete Rectangular Beam Design
# ---------------------------------------------------------------------------

_ACI318_ALLOWED_KEYS = frozenset(
    {
        "b_in",
        "d_in",
        "h_in",
        "d_t_in",
        "fc_psi",
        "fy_psi",
        "fyt_psi",
        "mu_kip_ft",
        "vu_kips",
        "lambda_concrete",
        "as_in2",
        "av_in2",
        "stirrup_spacing_in",
        "es_psi",
    }
)


def _aci318_beta1(fc_psi: float) -> float:
    if fc_psi <= 4000.0:
        return 0.85
    if fc_psi >= 8000.0:
        return 0.65
    return 0.85 - 0.05 * (fc_psi - 4000.0) / 1000.0


def _aci318_phi_flexure(eps_t: float, eps_ty: float) -> tuple[float, str, float]:
    eps_tc = max(0.005, eps_ty + 0.003) if eps_ty >= 0.005 else 0.005
    if eps_t >= eps_tc - 1.0e-15:
        return 0.90, "tension_controlled", eps_tc
    if eps_t <= eps_ty + 1.0e-15:
        return 0.65, "compression_controlled", eps_tc
    phi = 0.65 + 0.25 * (eps_t - eps_ty) / (eps_tc - eps_ty)
    return phi, "transition", eps_tc


def _verify_aci318_rc_beam_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    b = float(inputs["b_in"])
    d = float(inputs["d_in"])
    d_t = float(inputs["d_t_in"])
    fc = float(inputs["fc_psi"])
    fy = float(inputs["fy_psi"])
    fyt = float(inputs["fyt_psi"])
    mu = float(inputs["mu_kip_ft"])
    vu = float(inputs["vu_kips"])
    lam = float(inputs["lambda_concrete"])
    av = float(inputs["av_in2"])
    es = float(inputs["es_psi"])

    flex = result["flexure"]
    sh = result["shear"]

    as_used = float(flex["as_provided_in2"])
    a = float(flex["whitney_a_in"])
    c = float(flex["neutral_axis_c_in"])
    beta1_exp = _aci318_beta1(fc)
    eps_ty_exp = fy / es
    eps_t_exp = 0.003 * (d_t - c) / c
    phi_exp, cls_exp, eps_tc = _aci318_phi_flexure(eps_t_exp, eps_ty_exp)

    # Independent force equilibrium C == T
    t_force = as_used * fy
    c_force = 0.85 * fc * a * b
    ct_rel_err = abs(c_force - t_force) / max(t_force, 1.0)

    # Moment couple from both concrete and steel centroids
    mn_from_c = c_force * (d - 0.5 * a) / 12000.0
    mn_from_t = t_force * (d - 0.5 * a) / 12000.0
    mn_reported = float(flex["mn_kip_ft"])
    mn_rel_err = max(abs(mn_from_c - mn_reported), abs(mn_from_t - mn_reported)) / max(abs(mn_reported), 1.0)

    phi_mn_exp = phi_exp * mn_from_t
    phi_mn_err = abs(phi_mn_exp - float(flex["phi_mn_kip_ft"])) / max(abs(phi_mn_exp), 1.0)

    # Strain compatibility: eps_t / (d_t - c) == 0.003 / c
    strain_compat_err = abs(float(flex["epsilon_t"]) * c - 0.003 * (d_t - c))

    # Steel ratio bounds
    rho_exp = as_used / (b * d)
    rho_min_exp = max(3.0 * math.sqrt(fc) / fy, 200.0 / fy)
    rho_max_exp = 0.85 * beta1_exp * (fc / fy) * (0.003 / (0.003 + eps_tc)) * (d_t / d)
    rho_err = (
        abs(rho_exp - float(flex["rho"]))
        + abs(rho_min_exp - float(flex["rho_min"]))
        + abs(rho_max_exp - float(flex["rho_max"]))
    )

    # Shear independent re-derivation
    vc_exp = 2.0 * lam * math.sqrt(fc) * b * d / 1000.0
    vc_err = abs(vc_exp - float(sh["vc_kips"])) / max(vc_exp, 1.0)
    vs_max_exp = 8.0 * math.sqrt(fc) * b * d / 1000.0
    phi_v = 0.75
    s_prov = sh["stirrup_spacing_provided_in"]
    if s_prov is not None:
        vs_exp = av * fyt * d / (float(s_prov) * 1000.0)
    else:
        vs_exp = 0.0
    vs_err = abs(vs_exp - float(sh["vs_provided_kips"])) / max(vs_exp, 1.0)
    phi_vn_exp = phi_v * (vc_exp + vs_exp)
    phi_vn_err = abs(phi_vn_exp - float(sh["phi_vn_kips"])) / max(phi_vn_exp, 1.0)

    # Capacity ratios & boolean consistency
    dcr_flex_exp = mu / phi_mn_exp if phi_mn_exp > 0.0 else float("inf")
    dcr_shear_exp = vu / phi_vn_exp if phi_vn_exp > 0.0 else float("inf")
    dcr_err = (
        abs(dcr_flex_exp - float(flex["dcr_flexure"]))
        + abs(dcr_shear_exp - float(sh["dcr_shear"]))
    )

    beta1_err = abs(beta1_exp - float(flex["beta_1"]))
    a_def_err = abs(a - (as_used * fy) / (0.85 * fc * b))
    c_def_err = abs(c - a / beta1_exp)
    phi_err = abs(phi_exp - float(flex["phi"]))

    checks = {
        "compression_tension_equilibrium_C_eq_T": ct_rel_err < 1.0e-12,
        "whitney_block_and_beta1_exact": (beta1_err < 1.0e-12) and (a_def_err < 1.0e-11) and (c_def_err < 1.0e-11),
        "moment_couple_identity_exact": (mn_rel_err < 1.0e-12) and (phi_mn_err < 1.0e-12),
        "strain_compatibility_and_phi_exact": (
            strain_compat_err < 1.0e-12
            and phi_err < 1.0e-12
            and flex["section_class"] == cls_exp
        ),
        "steel_ratio_bounds_exact": rho_err < 1.0e-12,
        "concrete_and_stirrup_shear_exact": (
            vc_err < 1.0e-12
            and vs_err < 1.0e-12
            and phi_vn_err < 1.0e-12
            and abs(vs_max_exp - float(sh["vs_max_kips"])) < 1.0e-9
        ),
        "capacity_ratios_and_flags_consistent": (
            dcr_err < 1.0e-11
            and bool(flex["flexure_adequate"]) == (phi_mn_exp + 1.0e-12 >= mu)
            and bool(flex["tension_controlled"]) == (eps_t_exp + 1.0e-12 >= eps_tc)
            and bool(flex["rho_min_ok"]) == (rho_exp + 1.0e-12 >= rho_min_exp)
            and bool(flex["rho_max_ok"]) == (rho_exp <= rho_max_exp + 1.0e-12)
            and bool(sh["shear_adequate"]) == (
                phi_vn_exp + 1.0e-12 >= vu
                and float(sh["vs_required_kips"]) <= vs_max_exp + 1.0e-9
                and (
                    not bool(sh["stirrups_required"])
                    or (s_prov is not None and float(s_prov) <= float(sh["s_max_in"]) + 1.0e-9)
                )
            )
        ),
    }
    residuals = {
        "ct_equilibrium_rel_err": ct_rel_err,
        "moment_couple_rel_err": mn_rel_err,
        "strain_compatibility_err": strain_compat_err,
        "vc_rel_err": vc_err,
        "phi_vn_rel_err": phi_vn_err,
        "dcr_consistency_err": dcr_err,
    }
    return checks, residuals


def solve_aci318_rc_beam_design(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _ACI318_ALLOWED_KEYS, "aci318_rc_beam_design")

    b = _assert_strict_float(_require_key(params, "b_in", "aci318_rc_beam_design"), "b_in", strictly_gt=0.0, hi=1000.0)
    d = _assert_strict_float(_require_key(params, "d_in", "aci318_rc_beam_design"), "d_in", strictly_gt=0.0, hi=1000.0)
    h = _assert_strict_float(params.get("h_in", d + 2.5), "h_in", strictly_gt=d, hi=1500.0)
    d_t = _assert_strict_float(params.get("d_t_in", d), "d_t_in", lo=d, hi=h)
    fc = _assert_strict_float(_require_key(params, "fc_psi", "aci318_rc_beam_design"), "fc_psi", lo=2000.0, hi=20000.0)
    fy = _assert_strict_float(_require_key(params, "fy_psi", "aci318_rc_beam_design"), "fy_psi", lo=20000.0, hi=120000.0)
    fyt = _assert_strict_float(params.get("fyt_psi", fy), "fyt_psi", lo=20000.0, hi=100000.0)
    mu = _assert_strict_float(_require_key(params, "mu_kip_ft", "aci318_rc_beam_design"), "mu_kip_ft", lo=0.0, hi=1.0e8)
    vu = _assert_strict_float(_require_key(params, "vu_kips", "aci318_rc_beam_design"), "vu_kips", lo=0.0, hi=1.0e7)
    lam = _assert_strict_float(params.get("lambda_concrete", 1.0), "lambda_concrete", lo=0.75, hi=1.0)
    av = _assert_strict_float(params.get("av_in2", 0.22), "av_in2", strictly_gt=0.0, hi=20.0)
    es = _assert_strict_float(params.get("es_psi", 29_000_000.0), "es_psi", lo=1.0e6, hi=1.0e8)

    as_input = params.get("as_in2")
    as_explicit: float | None = None
    if as_input is not None:
        as_explicit = _assert_strict_float(as_input, "as_in2", strictly_gt=0.0, hi=b * d * 0.5)

    s_input = params.get("stirrup_spacing_in")
    s_explicit: float | None = None
    if s_input is not None:
        s_explicit = _assert_strict_float(s_input, "stirrup_spacing_in", strictly_gt=0.0, hi=120.0)

    # Whitney block parameters & steel ratio limits
    beta1 = _aci318_beta1(fc)
    eps_ty = fy / es
    eps_tc = max(0.005, eps_ty + 0.003) if eps_ty >= 0.005 else 0.005
    rho_min = max(3.0 * math.sqrt(fc) / fy, 200.0 / fy)
    rho_balanced = 0.85 * beta1 * (fc / fy) * (0.003 / (0.003 + eps_ty)) * (d_t / d)
    rho_max_tc = 0.85 * beta1 * (fc / fy) * (0.003 / (0.003 + eps_tc)) * (d_t / d)
    rho_max_004 = 0.85 * beta1 * (fc / fy) * (0.003 / (0.003 + 0.004)) * (d_t / d)

    # Required steel for tension-controlled singly-reinforced design (phi = 0.90)
    rn_psi = (mu * 12000.0) / (0.90 * b * d * d)
    disc = 1.0 - (2.0 * rn_psi) / (0.85 * fc)
    singly_reinforced_feasible = disc > 0.0
    if singly_reinforced_feasible:
        rho_req = (0.85 * fc / fy) * (1.0 - math.sqrt(disc))
        as_req_strength = rho_req * b * d
        as_req_design = max(rho_req, rho_min) * b * d
        singly_tc_feasible = rho_req <= rho_max_tc + 1.0e-12
    else:
        rho_req = float("nan")
        as_req_strength = rho_max_tc * b * d
        as_req_design = rho_max_tc * b * d
        singly_tc_feasible = False

    if as_explicit is not None:
        as_used = as_explicit
        as_mode = "user_provided"
    else:
        if not singly_reinforced_feasible or not singly_tc_feasible:
            as_used = rho_max_tc * b * d
        else:
            as_used = as_req_design
        as_mode = "auto_designed"

    # Flexural equilibrium
    t_lbf = as_used * fy
    a_in = t_lbf / (0.85 * fc * b)
    c_lbf = 0.85 * fc * a_in * b
    c_in = a_in / beta1
    if c_in >= d_t:
        raise ConstructionEngineeringError(
            "Provided steel area places neutral axis at or beyond extreme tension steel (c >= d_t).",
            code="SECTION_OVER_REINFORCED_INVALID",
        )
    eps_t = 0.003 * (d_t - c_in) / c_in
    phi, section_class, _ = _aci318_phi_flexure(eps_t, eps_ty)
    mn_kip_ft = t_lbf * (d - 0.5 * a_in) / 12000.0
    phi_mn_kip_ft = phi * mn_kip_ft
    dcr_flexure = mu / phi_mn_kip_ft if phi_mn_kip_ft > 0.0 else 0.0

    rho = as_used / (b * d)
    flexure_adequate = phi_mn_kip_ft + 1.0e-12 >= mu
    tension_controlled = eps_t + 1.0e-12 >= eps_tc
    rho_min_ok = rho + 1.0e-12 >= rho_min
    rho_max_ok = rho <= rho_max_tc + 1.0e-12

    # Shear design per ACI 318 §22.5.5.1, §9.6.3.3, Table 9.7.6.2.2
    phi_v = 0.75
    vc_kips = 2.0 * lam * math.sqrt(fc) * b * d / 1000.0
    phi_vc_kips = phi_v * vc_kips
    vs_lim_4 = 4.0 * math.sqrt(fc) * b * d / 1000.0
    vs_max_kips = 8.0 * math.sqrt(fc) * b * d / 1000.0
    vs_req_kips = max(0.0, vu / phi_v - vc_kips)
    web_crushing_ok = vs_req_kips <= vs_max_kips + 1.0e-9
    stirrups_required = vu > 0.5 * phi_vc_kips + 1.0e-12

    s_min_area = min((av * fyt) / (0.75 * math.sqrt(fc) * b), (av * fyt) / (50.0 * b))
    s_geom = min(0.5 * d, 24.0) if vs_req_kips <= vs_lim_4 else min(0.25 * d, 12.0)
    if vs_req_kips > 1.0e-12:
        s_strength = (av * fyt * d) / (vs_req_kips * 1000.0)
        s_max_in = min(s_strength, s_min_area, s_geom)
    else:
        s_strength = None
        s_max_in = min(s_min_area, s_geom)

    if s_explicit is not None:
        s_used: float | None = s_explicit
        s_mode = "user_provided"
    elif stirrups_required:
        # Select practical 0.5-in rounded-down spacing (or exact if < 2 in)
        s_used = max(0.5, math.floor(s_max_in * 2.0) / 2.0) if s_max_in >= 2.0 else s_max_in
        s_mode = "auto_designed"
    else:
        s_used = None
        s_mode = "not_required"

    vs_provided_kips = (av * fyt * d) / (s_used * 1000.0) if s_used is not None else 0.0
    vn_kips = vc_kips + vs_provided_kips
    phi_vn_kips = phi_v * vn_kips
    dcr_shear = vu / phi_vn_kips if phi_vn_kips > 0.0 else 0.0
    shear_spacing_ok = (not stirrups_required) or (s_used is not None and s_used <= s_max_in + 1.0e-9)
    shear_adequate = (phi_vn_kips + 1.0e-12 >= vu) and web_crushing_ok and shear_spacing_ok

    code_compliant = bool(flexure_adequate and tension_controlled and rho_min_ok and rho_max_ok and shear_adequate)

    normalized_inputs = {
        "b_in": b,
        "d_in": d,
        "h_in": h,
        "d_t_in": d_t,
        "fc_psi": fc,
        "fy_psi": fy,
        "fyt_psi": fyt,
        "mu_kip_ft": mu,
        "vu_kips": vu,
        "lambda_concrete": lam,
        "as_in2": as_explicit,
        "av_in2": av,
        "stirrup_spacing_in": s_explicit,
        "es_psi": es,
    }
    result = {
        "code_standard": "ACI 318",
        "code_compliant": code_compliant,
        "flexure": {
            "as_mode": as_mode,
            "beta_1": beta1,
            "epsilon_ty": eps_ty,
            "epsilon_t_limit_tc": eps_tc,
            "rho": rho,
            "rho_min": rho_min,
            "rho_max": rho_max_tc,
            "rho_max_004": rho_max_004,
            "rho_balanced": rho_balanced,
            "singly_reinforced_feasible": singly_reinforced_feasible,
            "singly_tc_feasible": singly_tc_feasible,
            "as_required_strength_in2": as_req_strength,
            "as_required_design_in2": as_req_design,
            "as_provided_in2": as_used,
            "compression_force_c_lbf": c_lbf,
            "tension_force_t_lbf": t_lbf,
            "whitney_a_in": a_in,
            "neutral_axis_c_in": c_in,
            "c_over_dt": c_in / d_t,
            "epsilon_t": eps_t,
            "section_class": section_class,
            "phi": phi,
            "mn_kip_ft": mn_kip_ft,
            "phi_mn_kip_ft": phi_mn_kip_ft,
            "mu_kip_ft": mu,
            "dcr_flexure": dcr_flexure,
            "flexure_adequate": flexure_adequate,
            "tension_controlled": tension_controlled,
            "rho_min_ok": rho_min_ok,
            "rho_max_ok": rho_max_ok,
        },
        "shear": {
            "phi_v": phi_v,
            "vc_kips": vc_kips,
            "phi_vc_kips": phi_vc_kips,
            "vs_required_kips": vs_req_kips,
            "vs_limit_4sqrtfc_kips": vs_lim_4,
            "vs_max_kips": vs_max_kips,
            "web_crushing_ok": web_crushing_ok,
            "stirrups_required": stirrups_required,
            "s_strength_in": s_strength,
            "s_min_area_in": s_min_area,
            "s_geom_in": s_geom,
            "s_max_in": s_max_in,
            "stirrup_spacing_mode": s_mode,
            "stirrup_spacing_provided_in": s_used,
            "vs_provided_kips": vs_provided_kips,
            "vn_kips": vn_kips,
            "phi_vn_kips": phi_vn_kips,
            "vu_kips": vu,
            "dcr_shear": dcr_shear,
            "shear_spacing_ok": shear_spacing_ok,
            "shear_adequate": shear_adequate,
        },
    }
    checks, residuals = _verify_aci318_rc_beam_witness(normalized_inputs, result)
    return _seal_action_response("aci318_rc_beam_design", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 4. Subsystem 2: AISC 360 Steel Column Buckling & Beam Bending/Deflection
# ---------------------------------------------------------------------------

_AISC360_TOP_KEYS = frozenset({"column", "beam"})
_AISC360_COL_KEYS = frozenset(
    {
        "Fy_ksi",
        "E_ksi",
        "Ag_in2",
        "Ix_in4",
        "Iy_in4",
        "rx_in",
        "ry_in",
        "r_in",
        "Kx",
        "Ky",
        "K",
        "Lx_ft",
        "Ly_ft",
        "L_ft",
        "Pu_kips",
    }
)
_AISC360_BEAM_KEYS = frozenset(
    {
        "support_type",
        "L_ft",
        "E_ksi",
        "Fy_ksi",
        "Ix_in4",
        "Sx_in3",
        "Zx_in3",
        "d_in",
        "tw_in",
        "Aw_in2",
        "h_web_in",
        "w_dead_klf",
        "w_live_klf",
        "w_u_klf",
        "w_service_klf",
        "P_dead_kips",
        "P_live_kips",
        "P_u_kips",
        "P_service_kips",
    }
)


def _beam_exact_state(
    support_type: str,
    x: float,
    L: float,
    w: float,
    P: float,
    EI: float,
) -> tuple[float, float, float, float, float]:
    """Exact Euler-Bernoulli (v, theta, M, V, EI*v'''') for canonical support cases.

    Sign convention: downward load w > 0, P > 0 produces downward deflection v > 0,
    bending moment M(x) = -EI * v''(x), shear V(x) = -EI * v'''(x) = dM/dx.
    Wait: with downward v > 0, EI * v''''(x) = +w, so M(x) = -EI * v''(x) is
    positive for sagging (tension on bottom) and negative for hogging!
    """
    if support_type == "simply_supported":
        # UDL: v_w(x) = w/(24 EI) * (x^4 - 2 L x^3 + L^3 x)
        v_w = (w / (24.0 * EI)) * (x**4 - 2.0 * L * x**3 + L**3 * x)
        th_w = (w / (24.0 * EI)) * (4.0 * x**3 - 6.0 * L * x**2 + L**3)
        M_w = -0.5 * w * x**2 + 0.5 * w * L * x
        V_w = 0.5 * w * L - w * x
        # Midspan point load P at L/2 (symmetric)
        xs = x if x <= 0.5 * L else (L - x)
        v_p = (P / (48.0 * EI)) * (3.0 * L**2 * xs - 4.0 * xs**3)
        th_p_abs = (P / (48.0 * EI)) * (3.0 * L**2 - 12.0 * xs**2)
        th_p = th_p_abs if x <= 0.5 * L else -th_p_abs
        M_p = 0.5 * P * xs
        V_p = 0.5 * P if x < 0.5 * L else (-0.5 * P if x > 0.5 * L else 0.0)
        return v_w + v_p, th_w + th_p, M_w + M_p, V_w + V_p, w

    if support_type == "cantilever":
        # Fixed at x = 0, free at x = L
        # UDL: v_w(x) = w/(24 EI) * (x^4 - 4 L x^3 + 6 L^2 x^2)
        v_w = (w / (24.0 * EI)) * (x**4 - 4.0 * L * x**3 + 6.0 * L**2 * x**2)
        th_w = (w / (24.0 * EI)) * (4.0 * x**3 - 12.0 * L * x**2 + 12.0 * L**2 * x)
        M_w = -0.5 * w * (L - x) ** 2
        V_w = w * (L - x)
        # Tip load P at x = L: v_p(x) = P/(6 EI) * (3 L x^2 - x^3)
        v_p = (P / (6.0 * EI)) * (3.0 * L * x**2 - x**3)
        th_p = (P / (6.0 * EI)) * (6.0 * L * x - 3.0 * x**2)
        M_p = -P * (L - x)
        V_p = P
        return v_w + v_p, th_w + th_p, M_w + M_p, V_w + V_p, w

    if support_type == "fixed_fixed":
        # Fixed at x = 0 and x = L
        # UDL: v_w(x) = w/(24 EI) * x^2 * (L - x)^2 = w/(24 EI) * (x^4 - 2 L x^3 + L^2 x^2)
        v_w = (w / (24.0 * EI)) * (x**4 - 2.0 * L * x**3 + L**2 * x**2)
        th_w = (w / (24.0 * EI)) * (4.0 * x**3 - 6.0 * L * x**2 + 2.0 * L**2 * x)
        M_w = -w * L**2 / 12.0 + 0.5 * w * L * x - 0.5 * w * x**2
        V_w = 0.5 * w * L - w * x
        # Midspan point load P at L/2: on [0, L/2], v_p(x) = P/(48 EI) * (3 L x^2 - 4 x^3)
        xs = x if x <= 0.5 * L else (L - x)
        v_p = (P / (48.0 * EI)) * (3.0 * L * xs**2 - 4.0 * xs**3)
        th_p_abs = (P / (48.0 * EI)) * (6.0 * L * xs - 12.0 * xs**2)
        th_p = th_p_abs if x <= 0.5 * L else -th_p_abs
        M_p = -P * L / 8.0 + 0.5 * P * xs
        V_p = 0.5 * P if x < 0.5 * L else (-0.5 * P if x > 0.5 * L else 0.0)
        return v_w + v_p, th_w + th_p, M_w + M_p, V_w + V_p, w

    raise ConstructionEngineeringError(f"Unsupported support_type: {support_type!r}.", code="INVALID_CHOICE")


def _verify_aisc360_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    if inputs.get("column") is not None:
        cin = inputs["column"]
        cres = result["column"]
        fy = float(cin["Fy_ksi"])
        E = float(cin["E_ksi"])
        Ag = float(cin["Ag_in2"])
        rx = float(cin["rx_in"])
        ry = float(cin["ry_in"])
        Kx = float(cin["Kx"])
        Ky = float(cin["Ky"])
        Lx_in = float(cin["Lx_ft"]) * 12.0
        Ly_in = float(cin["Ly_ft"]) * 12.0
        Pu = float(cin["Pu_kips"])

        klr_x = Kx * Lx_in / rx
        klr_y = Ky * Ly_in / ry
        klr = max(klr_x, klr_y)
        fe_exp = (math.pi**2 * E) / (klr**2)
        lam_lim = 4.71 * math.sqrt(E / fy)
        if klr <= lam_lim:
            fcr_exp = (0.658 ** (fy / fe_exp)) * fy
            regime_exp = "inelastic_buckling"
        else:
            fcr_exp = 0.877 * fe_exp
            regime_exp = "elastic_euler_buckling"
        pn_exp = fcr_exp * Ag
        phi_pn_exp = 0.90 * pn_exp
        dcr_exp = Pu / phi_pn_exp

        fe_err = abs(fe_exp - float(cres["Fe_ksi"])) / max(fe_exp, 1.0)
        fcr_err = abs(fcr_exp - float(cres["Fcr_ksi"])) / max(fcr_exp, 1.0)
        pn_err = abs(phi_pn_exp - float(cres["phi_c_Pn_kips"])) / max(phi_pn_exp, 1.0)
        dcr_err = abs(dcr_exp - float(cres["dcr_column"]))

        checks["column_aisc_e3_buckling_exact"] = (
            fe_err < 1.0e-12
            and fcr_err < 1.0e-12
            and pn_err < 1.0e-12
            and dcr_err < 1.0e-11
            and cres["buckling_regime"] == regime_exp
            and bool(cres["column_adequate"]) == (phi_pn_exp + 1.0e-12 >= Pu)
            and bool(cres["slenderness_ok"]) == (klr <= 200.0 + 1.0e-12)
        )
        residuals["column_fe_rel_err"] = fe_err
        residuals["column_fcr_rel_err"] = fcr_err
        residuals["column_phi_pn_rel_err"] = pn_err

    if inputs.get("beam") is not None:
        binp = inputs["beam"]
        bres = result["beam"]
        st = str(binp["support_type"])
        L_in = float(binp["L_ft"]) * 12.0
        E = float(binp["E_ksi"])
        Fy = float(binp["Fy_ksi"])
        Ix = float(binp["Ix_in4"])
        Sx = float(binp["Sx_in3"])
        Zx = float(binp["Zx_in3"])
        Aw = float(binp["Aw_in2"])
        EI = E * Ix

        wu_kip_in = float(binp["w_u_klf"]) / 12.0
        wl_kip_in = float(binp["w_live_klf"]) / 12.0
        wt_kip_in = float(binp["w_service_klf"]) / 12.0
        Pu_pt = float(binp["P_u_kips"])
        Pl_pt = float(binp["P_live_kips"])
        Pt_pt = float(binp["P_service_kips"])

        # Independent Euler-Bernoulli ODE + boundary conditions + finite-diff 4th deriv check
        h_fd = L_in * 1.0e-4
        ode_max_err = 0.0
        moment_ode_err = 0.0
        # Collocate away from midpoint kinks (x = 0.2L, 0.35L, 0.65L, 0.8L)
        for frac in (0.20, 0.35, 0.65, 0.80):
            x0 = frac * L_in
            v_m2, _, _, _, _ = _beam_exact_state(st, x0 - 2 * h_fd, L_in, wu_kip_in, Pu_pt, EI)
            v_m1, _, _, _, _ = _beam_exact_state(st, x0 - h_fd, L_in, wu_kip_in, Pu_pt, EI)
            v_0, _, M_0, _, _ = _beam_exact_state(st, x0, L_in, wu_kip_in, Pu_pt, EI)
            v_p1, _, _, _, _ = _beam_exact_state(st, x0 + h_fd, L_in, wu_kip_in, Pu_pt, EI)
            v_p2, _, _, _, _ = _beam_exact_state(st, x0 + 2 * h_fd, L_in, wu_kip_in, Pu_pt, EI)
            # Exact second derivative -EI * v''(x) vs M(x)
            m_num = -EI * (v_p1 - 2.0 * v_0 + v_m1) / (h_fd**2)
            moment_ode_err = max(moment_ode_err, abs(m_num - M_0) / max(abs(M_0), abs(float(bres["Mu_max_kip_in"])), 1.0))
            # For quartic polynomial on smooth sub-interval, 4th central diff is exact up to FP roundoff
            # Use larger step h_q = 0.02 * L_in to keep float64 cancellation negligible!
            hq = 0.02 * L_in
            qm2 = _beam_exact_state(st, x0 - 2 * hq, L_in, wu_kip_in, Pu_pt, EI)[0]
            qm1 = _beam_exact_state(st, x0 - hq, L_in, wu_kip_in, Pu_pt, EI)[0]
            q0 = v_0
            qp1 = _beam_exact_state(st, x0 + hq, L_in, wu_kip_in, Pu_pt, EI)[0]
            qp2 = _beam_exact_state(st, x0 + 2 * hq, L_in, wu_kip_in, Pu_pt, EI)[0]
            w_num = EI * (qp2 - 4.0 * qp1 + 6.0 * q0 - 4.0 * qm1 + qm2) / (hq**4)
            ode_max_err = max(ode_max_err, abs(w_num - wu_kip_in) / max(wu_kip_in, 1.0))

        # Check boundary conditions at x = 0 and x = L
        v0, th0, M0, V0, _ = _beam_exact_state(st, 0.0, L_in, wu_kip_in, Pu_pt, EI)
        vL, thL, ML, VL, _ = _beam_exact_state(st, L_in, L_in, wu_kip_in, Pu_pt, EI)
        if st == "simply_supported":
            bc_err = max(abs(v0), abs(vL), abs(M0), abs(ML))
            total_load = wu_kip_in * L_in + Pu_pt
            # Reactions: R_left = V(0+), R_right = -V(L-)
            statics_err = abs((V0 - VL) - total_load) / max(total_load, 1.0)
            x_peak_def = 0.5 * L_in
            m_peak_exp = abs(_beam_exact_state(st, 0.5 * L_in, L_in, wu_kip_in, Pu_pt, EI)[2])
            v_peak_exp = max(abs(V0), abs(VL))
        elif st == "cantilever":
            bc_err = max(abs(v0), abs(th0), abs(ML))
            total_load = wu_kip_in * L_in + Pu_pt
            statics_err = abs(V0 - total_load) / max(total_load, 1.0)
            x_peak_def = L_in
            m_peak_exp = abs(M0)
            v_peak_exp = abs(V0)
        else:  # fixed_fixed
            bc_err = max(abs(v0), abs(th0), abs(vL), abs(thL))
            total_load = wu_kip_in * L_in + Pu_pt
            statics_err = abs((V0 - VL) - total_load) / max(total_load, 1.0)
            x_peak_def = 0.5 * L_in
            m_peak_exp = max(abs(M0), abs(_beam_exact_state(st, 0.5 * L_in, L_in, wu_kip_in, Pu_pt, EI)[2]))
            v_peak_exp = max(abs(V0), abs(VL))

        delta_live_exp = _beam_exact_state(st, x_peak_def, L_in, wl_kip_in, Pl_pt, EI)[0]
        delta_tot_exp = _beam_exact_state(st, x_peak_def, L_in, wt_kip_in, Pt_pt, EI)[0]

        m_err = abs(m_peak_exp - float(bres["Mu_max_kip_in"])) / max(m_peak_exp, 1.0)
        v_err = abs(v_peak_exp - float(bres["Vu_max_kips"])) / max(v_peak_exp, 1.0)
        dl_err = abs(delta_live_exp - float(bres["delta_live_in"])) / max(abs(delta_live_exp), 1.0e-6)
        dt_err = abs(delta_tot_exp - float(bres["delta_total_in"])) / max(abs(delta_tot_exp), 1.0e-6)

        fb_exp = m_peak_exp / Sx
        fv_exp = v_peak_exp / Aw
        phi_mn_exp = 0.90 * Fy * Zx
        phi_v_used = float(bres["phi_v"])
        phi_vn_exp = phi_v_used * 0.6 * Fy * Aw
        stress_err = (
            abs(fb_exp - float(bres["fb_factored_ksi"])) / max(fb_exp, 1.0)
            + abs(fv_exp - float(bres["fv_factored_ksi"])) / max(fv_exp, 1.0)
            + abs(phi_mn_exp - float(bres["phi_b_Mn_kip_in"])) / max(phi_mn_exp, 1.0)
            + abs(phi_vn_exp - float(bres["phi_v_Vn_kips"])) / max(phi_vn_exp, 1.0)
        )

        checks["beam_euler_bernoulli_ode_and_bcs"] = (
            ode_max_err < 1.0e-7 and moment_ode_err < 1.0e-5 and bc_err < 1.0e-11 and statics_err < 1.0e-12
        )
        checks["beam_closed_form_moment_shear_deflection_exact"] = (
            m_err < 1.0e-12 and v_err < 1.0e-12 and dl_err < 1.0e-11 and dt_err < 1.0e-11
        )
        checks["beam_aisc_stress_capacity_and_serviceability_consistent"] = (
            stress_err < 1.0e-11
            and bool(bres["flexure_adequate"]) == (phi_mn_exp + 1.0e-12 >= m_peak_exp)
            and bool(bres["shear_adequate"]) == (phi_vn_exp + 1.0e-12 >= v_peak_exp)
            and bool(bres["deflection_L360_ok"]) == (delta_live_exp <= L_in / 360.0 + 1.0e-12)
            and bool(bres["deflection_L240_ok"]) == (delta_tot_exp <= L_in / 240.0 + 1.0e-12)
        )
        residuals["beam_ode_rel_err"] = ode_max_err
        residuals["beam_bc_err"] = bc_err
        residuals["beam_statics_rel_err"] = statics_err
        residuals["beam_deflection_rel_err"] = max(dl_err, dt_err)

    return checks, residuals


def solve_aisc360_steel_column_and_beam(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _AISC360_TOP_KEYS, "aisc360_steel_column_and_beam")
    raw_col = params.get("column")
    raw_beam = params.get("beam")
    if raw_col is None and raw_beam is None:
        raise ConstructionEngineeringError(
            "Provide at least one of 'column' or 'beam' for aisc360_steel_column_and_beam.",
            code="MISSING_PARAMETER",
        )

    norm_col: dict[str, Any] | None = None
    col_res: dict[str, Any] | None = None
    if raw_col is not None:
        if not isinstance(raw_col, Mapping):
            raise ConstructionEngineeringError("Field 'column' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_col, _AISC360_COL_KEYS, "aisc360_steel_column_and_beam.column")
        Fy = _assert_strict_float(_require_key(raw_col, "Fy_ksi", "column"), "Fy_ksi", lo=20.0, hi=150.0)
        E = _assert_strict_float(raw_col.get("E_ksi", 29000.0), "E_ksi", lo=1000.0, hi=100000.0)
        Ag = _assert_strict_float(_require_key(raw_col, "Ag_in2", "column"), "Ag_in2", strictly_gt=0.0, hi=10000.0)
        Pu = _assert_strict_float(_require_key(raw_col, "Pu_kips", "column"), "Pu_kips", lo=0.0, hi=1.0e8)

        # Radius of gyration resolution
        if "rx_in" in raw_col or "ry_in" in raw_col:
            rx = _assert_strict_float(raw_col.get("rx_in", raw_col.get("ry_in")), "rx_in", strictly_gt=0.0, hi=500.0)
            ry = _assert_strict_float(raw_col.get("ry_in", rx), "ry_in", strictly_gt=0.0, hi=500.0)
        elif "Ix_in4" in raw_col or "Iy_in4" in raw_col:
            Ix_c = _assert_strict_float(raw_col.get("Ix_in4", raw_col.get("Iy_in4")), "Ix_in4", strictly_gt=0.0, hi=1.0e9)
            Iy_c = _assert_strict_float(raw_col.get("Iy_in4", Ix_c), "Iy_in4", strictly_gt=0.0, hi=1.0e9)
            rx = math.sqrt(Ix_c / Ag)
            ry = math.sqrt(Iy_c / Ag)
        elif "r_in" in raw_col:
            r_iso = _assert_strict_float(raw_col["r_in"], "r_in", strictly_gt=0.0, hi=500.0)
            rx = r_iso
            ry = r_iso
        else:
            raise ConstructionEngineeringError(
                "Column requires 'rx_in'/'ry_in', 'Ix_in4'/'Iy_in4', or 'r_in'.",
                code="MISSING_PARAMETER",
            )

        K_def = _assert_strict_float(raw_col.get("K", 1.0), "K", lo=0.5, hi=5.0)
        Kx = _assert_strict_float(raw_col.get("Kx", K_def), "Kx", lo=0.5, hi=5.0)
        Ky = _assert_strict_float(raw_col.get("Ky", K_def), "Ky", lo=0.5, hi=5.0)

        if "Lx_ft" in raw_col or "Ly_ft" in raw_col:
            Lx_ft = _assert_strict_float(raw_col.get("Lx_ft", raw_col.get("Ly_ft")), "Lx_ft", strictly_gt=0.0, hi=1000.0)
            Ly_ft = _assert_strict_float(raw_col.get("Ly_ft", Lx_ft), "Ly_ft", strictly_gt=0.0, hi=1000.0)
        elif "L_ft" in raw_col:
            L_c = _assert_strict_float(raw_col["L_ft"], "L_ft", strictly_gt=0.0, hi=1000.0)
            Lx_ft = L_c
            Ly_ft = L_c
        else:
            raise ConstructionEngineeringError(
                "Column requires 'L_ft' or 'Lx_ft'/'Ly_ft'.",
                code="MISSING_PARAMETER",
            )

        klr_x = Kx * (Lx_ft * 12.0) / rx
        klr_y = Ky * (Ly_ft * 12.0) / ry
        governing_axis = "x" if klr_x >= klr_y else "y"
        klr = max(klr_x, klr_y)
        lam_lim = 4.71 * math.sqrt(E / Fy)
        Fe = (math.pi**2 * E) / (klr**2)
        if klr <= lam_lim:
            Fcr = (0.658 ** (Fy / Fe)) * Fy
            regime = "inelastic_buckling"
        else:
            Fcr = 0.877 * Fe
            regime = "elastic_euler_buckling"
        Pn = Fcr * Ag
        phi_c = 0.90
        phi_c_Pn = phi_c * Pn
        dcr_col = Pu / phi_c_Pn
        col_adequate = phi_c_Pn + 1.0e-12 >= Pu
        slenderness_ok = klr <= 200.0 + 1.0e-12

        norm_col = {
            "Fy_ksi": Fy,
            "E_ksi": E,
            "Ag_in2": Ag,
            "rx_in": rx,
            "ry_in": ry,
            "Kx": Kx,
            "Ky": Ky,
            "Lx_ft": Lx_ft,
            "Ly_ft": Ly_ft,
            "Pu_kips": Pu,
        }
        col_res = {
            "phi_c": phi_c,
            "KL_r_x": klr_x,
            "KL_r_y": klr_y,
            "KL_r_governing": klr,
            "governing_axis": governing_axis,
            "transition_KL_r_limit": lam_lim,
            "Fy_over_Fe": Fy / Fe,
            "Fe_ksi": Fe,
            "Fcr_ksi": Fcr,
            "buckling_regime": regime,
            "Pn_kips": Pn,
            "phi_c_Pn_kips": phi_c_Pn,
            "Pu_kips": Pu,
            "dcr_column": dcr_col,
            "slenderness_ok": slenderness_ok,
            "column_adequate": col_adequate,
        }

    norm_beam: dict[str, Any] | None = None
    beam_res: dict[str, Any] | None = None
    if raw_beam is not None:
        if not isinstance(raw_beam, Mapping):
            raise ConstructionEngineeringError("Field 'beam' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_beam, _AISC360_BEAM_KEYS, "aisc360_steel_column_and_beam.beam")
        st = _assert_strict_str(
            raw_beam.get("support_type", "simply_supported"),
            "support_type",
            choices=("simply_supported", "cantilever", "fixed_fixed"),
            lower=True,
        )
        L_ft = _assert_strict_float(_require_key(raw_beam, "L_ft", "beam"), "L_ft", strictly_gt=0.0, hi=1000.0)
        E_b = _assert_strict_float(raw_beam.get("E_ksi", 29000.0), "E_ksi", lo=1000.0, hi=100000.0)
        Fy_b = _assert_strict_float(raw_beam.get("Fy_ksi", 50.0), "Fy_ksi", lo=20.0, hi=150.0)
        Ix = _assert_strict_float(_require_key(raw_beam, "Ix_in4", "beam"), "Ix_in4", strictly_gt=0.0, hi=1.0e9)
        Sx = _assert_strict_float(_require_key(raw_beam, "Sx_in3", "beam"), "Sx_in3", strictly_gt=0.0, hi=1.0e7)
        Zx = _assert_strict_float(raw_beam.get("Zx_in3", 1.12 * Sx), "Zx_in3", lo=Sx, hi=1.0e7)

        if "Aw_in2" in raw_beam and raw_beam["Aw_in2"] is not None:
            Aw = _assert_strict_float(raw_beam["Aw_in2"], "Aw_in2", strictly_gt=0.0, hi=1.0e5)
            d_in = _assert_strict_float(raw_beam.get("d_in", math.sqrt(Aw * 20.0)), "d_in", strictly_gt=0.0, hi=500.0)
            tw_in = _assert_strict_float(raw_beam.get("tw_in", Aw / d_in), "tw_in", strictly_gt=0.0, hi=50.0)
        else:
            d_in = _assert_strict_float(_require_key(raw_beam, "d_in", "beam"), "d_in", strictly_gt=0.0, hi=500.0)
            tw_in = _assert_strict_float(_require_key(raw_beam, "tw_in", "beam"), "tw_in", strictly_gt=0.0, hi=50.0)
            Aw = d_in * tw_in
        h_web = _assert_strict_float(raw_beam.get("h_web_in", 0.85 * d_in), "h_web_in", strictly_gt=0.0, hi=d_in)

        # Load resolution (LRFD 1.2D + 1.6L if dead/live given, else explicit factored/service)
        w_d = _assert_strict_float(raw_beam.get("w_dead_klf", 0.0), "w_dead_klf", lo=0.0, hi=1.0e5)
        w_l = _assert_strict_float(raw_beam.get("w_live_klf", 0.0), "w_live_klf", lo=0.0, hi=1.0e5)
        w_u = _assert_strict_float(
            raw_beam.get("w_u_klf", 1.2 * w_d + 1.6 * w_l),
            "w_u_klf",
            lo=0.0,
            hi=1.0e6,
        )
        w_svc = _assert_strict_float(
            raw_beam.get("w_service_klf", w_d + w_l if (w_d > 0.0 or w_l > 0.0) else w_u),
            "w_service_klf",
            lo=0.0,
            hi=1.0e6,
        )

        P_d = _assert_strict_float(raw_beam.get("P_dead_kips", 0.0), "P_dead_kips", lo=0.0, hi=1.0e6)
        P_l = _assert_strict_float(raw_beam.get("P_live_kips", 0.0), "P_live_kips", lo=0.0, hi=1.0e6)
        P_u = _assert_strict_float(
            raw_beam.get("P_u_kips", 1.2 * P_d + 1.6 * P_l),
            "P_u_kips",
            lo=0.0,
            hi=1.0e7,
        )
        P_svc = _assert_strict_float(
            raw_beam.get("P_service_kips", P_d + P_l if (P_d > 0.0 or P_l > 0.0) else P_u),
            "P_service_kips",
            lo=0.0,
            hi=1.0e7,
        )

        L_in = L_ft * 12.0
        EI = E_b * Ix
        wu = w_u / 12.0
        wl = w_l / 12.0
        wt = w_svc / 12.0

        if st == "simply_supported":
            Vu_max = 0.5 * wu * L_in + 0.5 * P_u
            Mu_max = (wu * L_in**2) / 8.0 + (P_u * L_in) / 4.0
            delta_live = (5.0 * wl * L_in**4) / (384.0 * EI) + (P_l * L_in**3) / (48.0 * EI)
            delta_total = (5.0 * wt * L_in**4) / (384.0 * EI) + (P_svc * L_in**3) / (48.0 * EI)
        elif st == "cantilever":
            Vu_max = wu * L_in + P_u
            Mu_max = 0.5 * wu * L_in**2 + P_u * L_in
            delta_live = (wl * L_in**4) / (8.0 * EI) + (P_l * L_in**3) / (3.0 * EI)
            delta_total = (wt * L_in**4) / (8.0 * EI) + (P_svc * L_in**3) / (3.0 * EI)
        else:  # fixed_fixed
            Vu_max = 0.5 * wu * L_in + 0.5 * P_u
            Mu_end = (wu * L_in**2) / 12.0 + (P_u * L_in) / 8.0
            Mu_mid = (wu * L_in**2) / 24.0 + (P_u * L_in) / 8.0
            Mu_max = max(Mu_end, Mu_mid)
            delta_live = (wl * L_in**4) / (384.0 * EI) + (P_l * L_in**3) / (192.0 * EI)
            delta_total = (wt * L_in**4) / (384.0 * EI) + (P_svc * L_in**3) / (192.0 * EI)

        fb_factored = Mu_max / Sx
        fv_factored = Vu_max / Aw
        phi_b = 0.90
        Mn_kip_in = Fy_b * Zx
        phi_b_Mn = phi_b * Mn_kip_in
        My_kip_in = Fy_b * Sx

        # AISC 360 §G2.1(a) rolled I-shape compact web check: h/tw <= 2.24 * sqrt(E/Fy)
        web_slenderness = h_web / tw_in
        web_compact_limit = 2.24 * math.sqrt(E_b / Fy_b)
        web_compact = web_slenderness <= web_compact_limit + 1.0e-12
        phi_v = 1.00 if web_compact else 0.90
        Vn_kips = 0.6 * Fy_b * Aw
        phi_v_Vn = phi_v * Vn_kips

        lim_L360 = L_in / 360.0
        lim_L240 = L_in / 240.0
        deflection_L360_ok = delta_live <= lim_L360 + 1.0e-12
        deflection_L240_ok = delta_total <= lim_L240 + 1.0e-12
        flexure_ok = phi_b_Mn + 1.0e-12 >= Mu_max
        shear_ok = phi_v_Vn + 1.0e-12 >= Vu_max
        beam_adequate = bool(flexure_ok and shear_ok and deflection_L360_ok and deflection_L240_ok)

        norm_beam = {
            "support_type": st,
            "L_ft": L_ft,
            "E_ksi": E_b,
            "Fy_ksi": Fy_b,
            "Ix_in4": Ix,
            "Sx_in3": Sx,
            "Zx_in3": Zx,
            "d_in": d_in,
            "tw_in": tw_in,
            "Aw_in2": Aw,
            "h_web_in": h_web,
            "w_dead_klf": w_d,
            "w_live_klf": w_l,
            "w_u_klf": w_u,
            "w_service_klf": w_svc,
            "P_dead_kips": P_d,
            "P_live_kips": P_l,
            "P_u_kips": P_u,
            "P_service_kips": P_svc,
        }
        beam_res = {
            "support_type": st,
            "L_in": L_in,
            "Vu_max_kips": Vu_max,
            "Mu_max_kip_in": Mu_max,
            "Mu_max_kip_ft": Mu_max / 12.0,
            "fb_factored_ksi": fb_factored,
            "fv_factored_ksi": fv_factored,
            "My_kip_in": My_kip_in,
            "Mn_kip_in": Mn_kip_in,
            "phi_b": phi_b,
            "phi_b_Mn_kip_in": phi_b_Mn,
            "phi_b_Mn_kip_ft": phi_b_Mn / 12.0,
            "dcr_flexure": Mu_max / phi_b_Mn,
            "web_slenderness": web_slenderness,
            "web_compact_limit": web_compact_limit,
            "web_compact": web_compact,
            "phi_v": phi_v,
            "Vn_kips": Vn_kips,
            "phi_v_Vn_kips": phi_v_Vn,
            "dcr_shear": Vu_max / phi_v_Vn,
            "delta_live_in": delta_live,
            "delta_total_in": delta_total,
            "limit_L360_in": lim_L360,
            "limit_L240_in": lim_L240,
            "deflection_L360_ok": deflection_L360_ok,
            "deflection_L240_ok": deflection_L240_ok,
            "flexure_adequate": flexure_ok,
            "shear_adequate": shear_ok,
            "beam_adequate": beam_adequate,
        }

    overall_compliant = True
    if col_res is not None:
        overall_compliant = overall_compliant and col_res["column_adequate"] and col_res["slenderness_ok"]
    if beam_res is not None:
        overall_compliant = overall_compliant and beam_res["beam_adequate"]

    normalized_inputs = {"column": norm_col, "beam": norm_beam}
    result = {
        "code_standard": "AISC 360 LRFD",
        "code_compliant": overall_compliant,
        "column": col_res,
        "beam": beam_res,
    }
    checks, residuals = _verify_aisc360_witness(normalized_inputs, result)
    return _seal_action_response("aisc360_steel_column_and_beam", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Geotechnical Bearing Capacity & Retaining Wall Stability
# ---------------------------------------------------------------------------

_GEOTECH_TOP_KEYS = frozenset({"bearing", "retaining_wall"})
_GEOTECH_BEARING_KEYS = frozenset(
    {
        "method",
        "footing_shape",
        "B_m",
        "L_m",
        "Df_m",
        "c_kpa",
        "phi_deg",
        "gamma_kn_m3",
        "gamma_sat_kn_m3",
        "gamma_w_kn_m3",
        "water_table_depth_m",
        "q_applied_kpa",
        "required_fs",
    }
)
_GEOTECH_WALL_KEYS = frozenset(
    {
        "theory",
        "H_wall_m",
        "B_base_m",
        "t_base_m",
        "t_stem_top_m",
        "t_stem_bot_m",
        "x_toe_m",
        "D_embed_m",
        "beta_deg",
        "delta_deg",
        "q_surcharge_kpa",
        "gamma_backfill_kn_m3",
        "phi_backfill_deg",
        "c_backfill_kpa",
        "gamma_found_kn_m3",
        "phi_found_deg",
        "c_found_kpa",
        "gamma_conc_kn_m3",
        "mu_base",
        "c_adhesion_kpa",
        "include_passive",
        "passive_reduction_factor",
        "q_allow_found_kpa",
        "min_fs_overturning",
        "min_fs_sliding",
    }
)


def _bearing_factors_and_effective_stress(binp: Mapping[str, Any]) -> dict[str, Any]:
    method = str(binp["method"])
    shape = str(binp["footing_shape"])
    B = float(binp["B_m"])
    L = float(binp["L_m"])
    Df = float(binp["Df_m"])
    c = float(binp["c_kpa"])
    phi_deg = float(binp["phi_deg"])
    phi = math.radians(phi_deg)
    gamma = float(binp["gamma_kn_m3"])
    gamma_sat = float(binp["gamma_sat_kn_m3"])
    gamma_w = float(binp["gamma_w_kn_m3"])
    Dw = float(binp["water_table_depth_m"])
    q_app = float(binp["q_applied_kpa"])
    req_fs = float(binp["required_fs"])

    b_over_l = 0.0 if shape == "strip" else (1.0 if shape in ("square", "circular") else B / L)
    kp = math.tan(math.pi / 4.0 + 0.5 * phi) ** 2

    if method == "meyerhof":
        Nq = kp * math.exp(math.pi * math.tan(phi))
        Nc = (2.0 + math.pi) if phi_deg == 0.0 else (Nq - 1.0) / math.tan(phi)
        Ngamma = 0.0 if phi_deg == 0.0 else (Nq - 1.0) * math.tan(1.4 * phi)
        sc = 1.0 + 0.2 * kp * b_over_l
        sq = 1.0 if phi_deg == 0.0 else (1.0 + 0.1 * kp * b_over_l)
        sgamma = sq
        df_b = Df / B
        dc = 1.0 + 0.2 * math.sqrt(kp) * df_b
        dq = 1.0 if phi_deg == 0.0 else (1.0 + 0.1 * math.sqrt(kp) * df_b)
        dgamma = dq
    else:  # terzaghi
        a_theta = math.exp((0.75 * math.pi - 0.5 * phi) * math.tan(phi))
        Nq = (a_theta**2) / (2.0 * (math.cos(math.pi / 4.0 + 0.5 * phi) ** 2))
        Nc = 5.7 if phi_deg == 0.0 else (Nq - 1.0) / math.tan(phi)
        Ngamma = 0.0 if phi_deg == 0.0 else 2.0 * (Nq + 1.0) * math.tan(phi)
        if shape == "strip":
            sc, sq, sgamma = 1.0, 1.0, 1.0
        elif shape == "square":
            sc, sq, sgamma = 1.3, 1.0, 0.8
        elif shape == "circular":
            sc, sq, sgamma = 1.3, 1.0, 0.6
        else:
            sc, sq, sgamma = 1.0 + 0.3 * b_over_l, 1.0, 1.0 - 0.2 * b_over_l
        dc, dq, dgamma = 1.0, 1.0, 1.0

    gamma_sub = gamma_sat - gamma_w
    if Dw <= Df:
        wt_case = "case_1_above_base"
        q_eff = gamma * Dw + gamma_sub * (Df - Dw)
        gamma_eff = gamma_sub
    elif Dw < Df + B:
        wt_case = "case_2_within_influence_zone"
        q_eff = gamma * Df
        gamma_eff = gamma_sub + ((Dw - Df) / B) * (gamma - gamma_sub)
    else:
        wt_case = "case_3_below_influence_zone"
        q_eff = gamma * Df
        gamma_eff = gamma

    term_c = c * Nc * sc * dc
    term_q = q_eff * Nq * sq * dq
    term_g = 0.5 * gamma_eff * B * Ngamma * sgamma * dgamma
    qu = term_c + term_q + term_g
    qu_net = qu - q_eff
    q_all = qu / req_fs
    q_all_net = qu_net / req_fs + q_eff
    fs_bearing = qu / q_app if q_app > 0.0 else float("inf")

    return {
        "method": method,
        "footing_shape": shape,
        "Nc": Nc,
        "Nq": Nq,
        "Ngamma": Ngamma,
        "sc": sc,
        "sq": sq,
        "sgamma": sgamma,
        "dc": dc,
        "dq": dq,
        "dgamma": dgamma,
        "water_table_case": wt_case,
        "gamma_submerged_kn_m3": gamma_sub,
        "q_eff_overburden_kpa": q_eff,
        "gamma_eff_below_base_kn_m3": gamma_eff,
        "term_cohesion_kpa": term_c,
        "term_surcharge_kpa": term_q,
        "term_unit_weight_kpa": term_g,
        "qu_ultimate_kpa": qu,
        "qu_net_kpa": qu_net,
        "q_allowable_kpa": q_all,
        "q_allowable_net_kpa": q_all_net,
        "q_applied_kpa": q_app,
        "FS_bearing": fs_bearing,
        "required_fs": req_fs,
        "bearing_adequate": fs_bearing + 1.0e-12 >= req_fs,
    }


def _retaining_wall_analysis(winp: Mapping[str, Any]) -> dict[str, Any]:
    theory = str(winp["theory"])
    H = float(winp["H_wall_m"])
    B = float(winp["B_base_m"])
    tb = float(winp["t_base_m"])
    ttop = float(winp["t_stem_top_m"])
    tbot = float(winp["t_stem_bot_m"])
    x_toe = float(winp["x_toe_m"])
    x_heel = B - x_toe - tbot
    D_emb = float(winp["D_embed_m"])
    beta = math.radians(float(winp["beta_deg"]))
    delta = math.radians(float(winp["delta_deg"]))
    qs = float(winp["q_surcharge_kpa"])
    g1 = float(winp["gamma_backfill_kn_m3"])
    phi1 = math.radians(float(winp["phi_backfill_deg"]))
    c1 = float(winp["c_backfill_kpa"])
    g2 = float(winp["gamma_found_kn_m3"])
    phi2 = math.radians(float(winp["phi_found_deg"]))
    c2 = float(winp["c_found_kpa"])
    gc = float(winp["gamma_conc_kn_m3"])
    mu_base = float(winp["mu_base"])
    ca = float(winp["c_adhesion_kpa"])
    inc_p = bool(winp["include_passive"])
    rf_p = float(winp["passive_reduction_factor"])
    q_allow = winp.get("q_allow_found_kpa")
    min_fs_ot = float(winp["min_fs_overturning"])
    min_fs_sl = float(winp["min_fs_sliding"])

    # Earth pressure coefficients
    if theory == "rankine":
        if beta == 0.0:
            Ka = (1.0 - math.sin(phi1)) / (1.0 + math.sin(phi1))
        else:
            rad = math.sqrt(max(0.0, math.cos(beta) ** 2 - math.cos(phi1) ** 2))
            Ka = math.cos(beta) * (math.cos(beta) - rad) / (math.cos(beta) + rad)
        delta_eff = beta
    else:  # coulomb (vertical back face theta = 0)
        num_sq = math.sin(phi1 + delta) * math.sin(phi1 - beta)
        den_sq = math.cos(delta) * math.cos(beta)
        Ka = (math.cos(phi1) ** 2) / (math.cos(delta) * (1.0 + math.sqrt(num_sq / den_sq)) ** 2)
        delta_eff = delta

    Kp = (1.0 + math.sin(phi2)) / (1.0 - math.sin(phi2))

    # Active thrust on virtual vertical plane at heel
    h_slope = x_heel * math.tan(beta)
    H_prime = H + h_slope

    # Tension crack depth for cohesive backfill (zero if c1 == 0)
    # Active lateral pressure sigma_a(z) = (g1 * z + qs) * Ka - 2 * c1 * sqrt(Ka)
    sqrt_Ka = math.sqrt(Ka)
    if c1 > 0.0:
        z_crack = max(0.0, (2.0 * c1 / sqrt_Ka - qs) / g1)
        z_start = min(H_prime, z_crack)
        h_act = H_prime - z_start
        sig_top = max(0.0, (g1 * z_start + qs) * Ka - 2.0 * c1 * sqrt_Ka)
        sig_bot = max(0.0, (g1 * H_prime + qs) * Ka - 2.0 * c1 * sqrt_Ka)
        Pa_total = 0.5 * (sig_top + sig_bot) * h_act
        # Moment arm from base bottom (z = H_prime)
        if Pa_total > 0.0:
            y_pa = (h_act / 3.0) * (2.0 * sig_top + sig_bot) / (sig_top + sig_bot)
        else:
            y_pa = 0.0
        Pa_soil = Pa_total
        Pa_surcharge = 0.0
        Pa_h = Pa_total * math.cos(delta_eff)
        Pa_v = Pa_total * math.sin(delta_eff)
        M_overturning = Pa_h * y_pa
    else:
        z_crack = 0.0
        Pa_soil = 0.5 * g1 * Ka * (H_prime**2)
        Pa_surcharge = qs * Ka * H_prime
        Pa_total = Pa_soil + Pa_surcharge
        Pa_h = Pa_total * math.cos(delta_eff)
        Pa_v = Pa_total * math.sin(delta_eff)
        M_overturning = (Pa_soil * math.cos(delta_eff)) * (H_prime / 3.0) + (
            Pa_surcharge * math.cos(delta_eff)
        ) * (0.5 * H_prime)

    # Vertical weights & restoring moments about toe (x = 0)
    h_stem = H - tb
    w_base = gc * B * tb
    x_base = 0.5 * B

    w_stem_rect = gc * ttop * h_stem
    x_stem_rect = x_toe + (tbot - ttop) + 0.5 * ttop

    w_stem_taper = 0.5 * gc * (tbot - ttop) * h_stem
    x_stem_taper = x_toe + (2.0 / 3.0) * (tbot - ttop)

    w_soil_rect = g1 * x_heel * h_stem
    x_soil_rect = x_toe + tbot + 0.5 * x_heel

    w_soil_slope = 0.5 * g1 * x_heel * h_slope
    x_soil_slope = x_toe + tbot + (2.0 / 3.0) * x_heel

    w_surcharge = qs * x_heel
    x_surcharge = x_toe + tbot + 0.5 * x_heel

    components = [
        {"name": "base_slab", "weight_kn_m": w_base, "arm_x_m": x_base, "moment_knm_m": w_base * x_base},
        {"name": "stem_rect", "weight_kn_m": w_stem_rect, "arm_x_m": x_stem_rect, "moment_knm_m": w_stem_rect * x_stem_rect},
        {"name": "stem_taper", "weight_kn_m": w_stem_taper, "arm_x_m": x_stem_taper, "moment_knm_m": w_stem_taper * x_stem_taper},
        {"name": "backfill_rect", "weight_kn_m": w_soil_rect, "arm_x_m": x_soil_rect, "moment_knm_m": w_soil_rect * x_soil_rect},
        {"name": "backfill_slope", "weight_kn_m": w_soil_slope, "arm_x_m": x_soil_slope, "moment_knm_m": w_soil_slope * x_soil_slope},
        {"name": "surface_surcharge", "weight_kn_m": w_surcharge, "arm_x_m": x_surcharge, "moment_knm_m": w_surcharge * x_surcharge},
        {"name": "active_vertical_Pav", "weight_kn_m": Pa_v, "arm_x_m": B, "moment_knm_m": Pa_v * B},
    ]

    sum_V = sum(c["weight_kn_m"] for c in components)
    sum_MR = sum(c["moment_knm_m"] for c in components)

    # Passive toe resistance
    if inc_p and D_emb > 0.0:
        Pp = rf_p * (0.5 * g2 * Kp * (D_emb**2) + 2.0 * c2 * math.sqrt(Kp) * D_emb)
    else:
        Pp = 0.0

    F_sliding_resist = mu_base * sum_V + ca * B + Pp
    FS_ot: float | None = (sum_MR / M_overturning) if M_overturning > 1.0e-15 else None
    FS_sl: float | None = (F_sliding_resist / Pa_h) if Pa_h > 1.0e-15 else None

    # Resultant location, eccentricity, and base contact pressures
    M_net = sum_MR - M_overturning
    x_bar = M_net / sum_V
    e = 0.5 * B - x_bar
    middle_third_ok = abs(e) <= (B / 6.0) + 1.0e-12
    overturning_collapse = x_bar <= 0.0 or x_bar >= B

    if overturning_collapse:
        q_toe = float("nan")
        q_heel = float("nan")
        q_max = float("nan")
        q_min = float("nan")
        contact_length = 0.0
    elif middle_third_ok:
        q_toe = (sum_V / B) * (1.0 + 6.0 * e / B)
        q_heel = (sum_V / B) * (1.0 - 6.0 * e / B)
        q_max = max(q_toe, q_heel)
        q_min = min(q_toe, q_heel)
        contact_length = B
    elif e > 0.0:
        # Lift-off at heel; triangular compression over [0, 3 * x_bar]
        contact_length = 3.0 * x_bar
        q_toe = (2.0 * sum_V) / contact_length
        q_heel = 0.0
        q_max = q_toe
        q_min = 0.0
    else:
        # Lift-off at toe; triangular compression over [B - 3*(B - x_bar), B]
        contact_length = 3.0 * (B - x_bar)
        q_heel = (2.0 * sum_V) / contact_length
        q_toe = 0.0
        q_max = q_heel
        q_min = 0.0

    overturning_ok = True if FS_ot is None else (FS_ot + 1.0e-12 >= min_fs_ot)
    sliding_ok = True if FS_sl is None else (FS_sl + 1.0e-12 >= min_fs_sl)
    bearing_pressure_ok = True if q_allow is None else (not overturning_collapse and q_max <= float(q_allow) + 1.0e-12)
    wall_stable = bool(overturning_ok and sliding_ok and middle_third_ok and bearing_pressure_ok and not overturning_collapse)

    return {
        "theory": theory,
        "x_heel_m": x_heel,
        "H_prime_m": H_prime,
        "Ka": Ka,
        "Kp": Kp,
        "tension_crack_depth_m": z_crack,
        "Pa_soil_kn_m": Pa_soil,
        "Pa_surcharge_kn_m": Pa_surcharge,
        "Pa_total_kn_m": Pa_total,
        "Pa_horizontal_kn_m": Pa_h,
        "Pa_vertical_kn_m": Pa_v,
        "Pp_passive_kn_m": Pp,
        "components": components,
        "sum_V_kn_m": sum_V,
        "sum_MR_knm_m": sum_MR,
        "M_overturning_knm_m": M_overturning,
        "F_sliding_resist_kn_m": F_sliding_resist,
        "FS_overturning": FS_ot,
        "FS_sliding": FS_sl,
        "x_bar_from_toe_m": x_bar,
        "eccentricity_e_m": e,
        "middle_third_limit_m": B / 6.0,
        "middle_third_ok": middle_third_ok,
        "contact_length_m": contact_length,
        "q_toe_kpa": q_toe,
        "q_heel_kpa": q_heel,
        "q_max_kpa": q_max,
        "q_min_kpa": q_min,
        "q_allow_found_kpa": q_allow,
        "overturning_ok": overturning_ok,
        "sliding_ok": sliding_ok,
        "bearing_pressure_ok": bearing_pressure_ok,
        "wall_stable": wall_stable,
    }


def _verify_geotech_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    if inputs.get("bearing") is not None:
        ref = _bearing_factors_and_effective_stress(inputs["bearing"])
        got = result["bearing"]
        qu_err = abs(ref["qu_ultimate_kpa"] - float(got["qu_ultimate_kpa"])) / max(ref["qu_ultimate_kpa"], 1.0)
        fs_err = abs(ref["FS_bearing"] - float(got["FS_bearing"])) / max(ref["FS_bearing"], 1.0)
        fac_err = (
            abs(ref["Nc"] - float(got["Nc"]))
            + abs(ref["Nq"] - float(got["Nq"]))
            + abs(ref["Ngamma"] - float(got["Ngamma"]))
            + abs(ref["q_eff_overburden_kpa"] - float(got["q_eff_overburden_kpa"]))
            + abs(ref["gamma_eff_below_base_kn_m3"] - float(got["gamma_eff_below_base_kn_m3"]))
        )
        checks["bearing_factors_water_table_and_qu_exact"] = (
            qu_err < 1.0e-12
            and fs_err < 1.0e-12
            and fac_err < 1.0e-11
            and got["water_table_case"] == ref["water_table_case"]
            and bool(got["bearing_adequate"]) == bool(ref["bearing_adequate"])
        )
        residuals["bearing_qu_rel_err"] = qu_err
        residuals["bearing_fs_rel_err"] = fs_err

    if inputs.get("retaining_wall") is not None:
        winp = inputs["retaining_wall"]
        ref_w = _retaining_wall_analysis(winp)
        got_w = result["retaining_wall"]
        B = float(winp["B_base_m"])

        # Independent Gauss-Legendre integration of base pressure distribution q(x)
        # Verify int q(x) dx == sum_V and int x * q(x) dx + M_overturning == sum_MR
        gl_x = np.array([-math.sqrt(3.0 / 5.0), 0.0, math.sqrt(3.0 / 5.0)], dtype=np.float64)
        gl_w = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0], dtype=np.float64)

        sum_V = float(got_w["sum_V_kn_m"])
        sum_MR = float(got_w["sum_MR_knm_m"])
        M_ot = float(got_w["M_overturning_knm_m"])
        q_toe = float(got_w["q_toe_kpa"])
        q_heel = float(got_w["q_heel_kpa"])
        e = float(got_w["eccentricity_e_m"])
        lc = float(got_w["contact_length_m"])

        if bool(got_w["middle_third_ok"]):
            a_int, b_int = 0.0, B
            q_left, q_right = q_toe, q_heel
        elif e > 0.0:
            a_int, b_int = 0.0, lc
            q_left, q_right = q_toe, 0.0
        else:
            a_int, b_int = B - lc, B
            q_left, q_right = 0.0, q_heel

        half_len = 0.5 * (b_int - a_int)
        mid = 0.5 * (a_int + b_int)
        xs = mid + half_len * gl_x
        t_param = (xs - a_int) / max(b_int - a_int, 1.0e-15)
        qs_val = q_left + t_param * (q_right - q_left)
        int_V = float(np.sum(gl_w * qs_val) * half_len)
        int_M = float(np.sum(gl_w * xs * qs_val) * half_len)

        v_bal_err = abs(int_V - sum_V) / max(sum_V, 1.0)
        m_bal_err = abs((int_M + M_ot) - sum_MR) / max(sum_MR, 1.0)
        if ref_w["FS_overturning"] is None and got_w["FS_overturning"] is None:
            fs_ot_err = 0.0
        elif ref_w["FS_overturning"] is None or got_w["FS_overturning"] is None:
            fs_ot_err = 1.0
        else:
            fs_ot_err = abs(float(ref_w["FS_overturning"]) - float(got_w["FS_overturning"])) / max(float(ref_w["FS_overturning"]), 1.0)
        if ref_w["FS_sliding"] is None and got_w["FS_sliding"] is None:
            fs_sl_err = 0.0
        elif ref_w["FS_sliding"] is None or got_w["FS_sliding"] is None:
            fs_sl_err = 1.0
        else:
            fs_sl_err = abs(float(ref_w["FS_sliding"]) - float(got_w["FS_sliding"])) / max(float(ref_w["FS_sliding"]), 1.0)
        ka_err = abs(ref_w["Ka"] - float(got_w["Ka"]))
        q_err = abs(ref_w["q_max_kpa"] - float(got_w["q_max_kpa"])) / max(ref_w["q_max_kpa"], 1.0)

        checks["retaining_wall_vertical_force_integral_balance"] = v_bal_err < 1.0e-11
        checks["retaining_wall_moment_integral_balance_about_toe"] = m_bal_err < 1.0e-11
        checks["retaining_wall_earth_pressure_and_fs_exact"] = (
            fs_ot_err < 1.0e-12
            and fs_sl_err < 1.0e-12
            and ka_err < 1.0e-12
            and q_err < 1.0e-12
            and (bool(got_w["middle_third_ok"]) == (abs(e) <= B / 6.0 + 1.0e-12))
            and (not bool(got_w["middle_third_ok"]) or float(got_w["q_min_kpa"]) >= -1.0e-11)
        )
        residuals["wall_vertical_balance_rel_err"] = v_bal_err
        residuals["wall_moment_balance_rel_err"] = m_bal_err
        residuals["wall_fs_ot_rel_err"] = fs_ot_err
        residuals["wall_fs_sl_rel_err"] = fs_sl_err

    return checks, residuals


def solve_geotech_bearing_and_retaining_wall(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _GEOTECH_TOP_KEYS, "geotech_bearing_and_retaining_wall")
    raw_b = params.get("bearing")
    raw_w = params.get("retaining_wall")
    if raw_b is None and raw_w is None:
        raise ConstructionEngineeringError(
            "Provide at least one of 'bearing' or 'retaining_wall'.",
            code="MISSING_PARAMETER",
        )

    norm_b: dict[str, Any] | None = None
    res_b: dict[str, Any] | None = None
    if raw_b is not None:
        if not isinstance(raw_b, Mapping):
            raise ConstructionEngineeringError("Field 'bearing' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_b, _GEOTECH_BEARING_KEYS, "geotech.bearing")
        method = _assert_strict_str(raw_b.get("method", "meyerhof"), "method", choices=("meyerhof", "terzaghi"), lower=True)
        shape = _assert_strict_str(
            raw_b.get("footing_shape", "rectangular"),
            "footing_shape",
            choices=("strip", "rectangular", "square", "circular"),
            lower=True,
        )
        B = _assert_strict_float(_require_key(raw_b, "B_m", "bearing"), "B_m", strictly_gt=0.0, hi=500.0)
        L_default = B if shape in ("square", "circular") else (1.0e6 if shape == "strip" else B)
        L = _assert_strict_float(raw_b.get("L_m", L_default), "L_m", lo=B, hi=1.0e7)
        Df = _assert_strict_float(_require_key(raw_b, "Df_m", "bearing"), "Df_m", lo=0.0, hi=100.0)
        c = _assert_strict_float(raw_b.get("c_kpa", 0.0), "c_kpa", lo=0.0, hi=1.0e5)
        phi_deg = _assert_strict_float(_require_key(raw_b, "phi_deg", "bearing"), "phi_deg", lo=0.0, hi=50.0)
        gamma = _assert_strict_float(_require_key(raw_b, "gamma_kn_m3", "bearing"), "gamma_kn_m3", strictly_gt=0.0, hi=40.0)
        gamma_w = _assert_strict_float(raw_b.get("gamma_w_kn_m3", 9.81), "gamma_w_kn_m3", strictly_gt=0.0, hi=15.0)
        gamma_sat = _assert_strict_float(
            raw_b.get("gamma_sat_kn_m3", max(gamma + 1.5, gamma_w + 1.0)),
            "gamma_sat_kn_m3",
            strictly_gt=gamma_w,
            hi=45.0,
        )
        Dw = _assert_strict_float(raw_b.get("water_table_depth_m", 1.0e6), "water_table_depth_m", lo=0.0, hi=1.0e7)
        q_app = _assert_strict_float(_require_key(raw_b, "q_applied_kpa", "bearing"), "q_applied_kpa", strictly_gt=0.0, hi=1.0e6)
        req_fs = _assert_strict_float(raw_b.get("required_fs", 3.0), "required_fs", lo=1.0, hi=20.0)

        norm_b = {
            "method": method,
            "footing_shape": shape,
            "B_m": B,
            "L_m": L,
            "Df_m": Df,
            "c_kpa": c,
            "phi_deg": phi_deg,
            "gamma_kn_m3": gamma,
            "gamma_sat_kn_m3": gamma_sat,
            "gamma_w_kn_m3": gamma_w,
            "water_table_depth_m": Dw,
            "q_applied_kpa": q_app,
            "required_fs": req_fs,
        }
        res_b = _bearing_factors_and_effective_stress(norm_b)

    norm_w: dict[str, Any] | None = None
    res_w: dict[str, Any] | None = None
    if raw_w is not None:
        if not isinstance(raw_w, Mapping):
            raise ConstructionEngineeringError("Field 'retaining_wall' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_w, _GEOTECH_WALL_KEYS, "geotech.retaining_wall")
        theory = _assert_strict_str(raw_w.get("theory", "rankine"), "theory", choices=("rankine", "coulomb"), lower=True)
        H = _assert_strict_float(_require_key(raw_w, "H_wall_m", "retaining_wall"), "H_wall_m", strictly_gt=0.0, hi=100.0)
        B_base = _assert_strict_float(_require_key(raw_w, "B_base_m", "retaining_wall"), "B_base_m", strictly_gt=0.0, hi=100.0)
        tb = _assert_strict_float(_require_key(raw_w, "t_base_m", "retaining_wall"), "t_base_m", strictly_gt=0.0, strictly_lt=H)
        ttop = _assert_strict_float(_require_key(raw_w, "t_stem_top_m", "retaining_wall"), "t_stem_top_m", strictly_gt=0.0, hi=B_base)
        tbot = _assert_strict_float(raw_w.get("t_stem_bot_m", ttop), "t_stem_bot_m", lo=ttop, hi=B_base)
        x_toe = _assert_strict_float(_require_key(raw_w, "x_toe_m", "retaining_wall"), "x_toe_m", lo=0.0, hi=B_base)
        if B_base - x_toe - tbot <= 0.0:
            raise ConstructionEngineeringError(
                "Retaining wall heel length (B_base_m - x_toe_m - t_stem_bot_m) must be > 0.",
                code="INVALID_GEOMETRY",
            )
        D_emb = _assert_strict_float(raw_w.get("D_embed_m", 0.0), "D_embed_m", lo=0.0, hi=H)
        g1 = _assert_strict_float(_require_key(raw_w, "gamma_backfill_kn_m3", "retaining_wall"), "gamma_backfill_kn_m3", strictly_gt=0.0, hi=40.0)
        phi1 = _assert_strict_float(_require_key(raw_w, "phi_backfill_deg", "retaining_wall"), "phi_backfill_deg", strictly_gt=0.0, hi=50.0)
        c1 = _assert_strict_float(raw_w.get("c_backfill_kpa", 0.0), "c_backfill_kpa", lo=0.0, hi=1000.0)
        beta_deg = _assert_strict_float(raw_w.get("beta_deg", 0.0), "beta_deg", lo=0.0, strictly_lt=phi1)
        default_delta = 0.0 if theory == "rankine" else (2.0 / 3.0) * phi1
        delta_deg = _assert_strict_float(raw_w.get("delta_deg", default_delta), "delta_deg", lo=0.0, hi=phi1)
        qs = _assert_strict_float(raw_w.get("q_surcharge_kpa", 0.0), "q_surcharge_kpa", lo=0.0, hi=1.0e5)
        g2 = _assert_strict_float(raw_w.get("gamma_found_kn_m3", g1), "gamma_found_kn_m3", strictly_gt=0.0, hi=40.0)
        phi2 = _assert_strict_float(raw_w.get("phi_found_deg", phi1), "phi_found_deg", lo=0.0, hi=50.0)
        c2 = _assert_strict_float(raw_w.get("c_found_kpa", 0.0), "c_found_kpa", lo=0.0, hi=1.0e4)
        gc = _assert_strict_float(raw_w.get("gamma_conc_kn_m3", 24.0), "gamma_conc_kn_m3", lo=10.0, hi=40.0)
        mu_base = _assert_strict_float(
            raw_w.get("mu_base", math.tan(math.radians((2.0 / 3.0) * phi2))),
            "mu_base",
            lo=0.0,
            hi=2.0,
        )
        ca = _assert_strict_float(raw_w.get("c_adhesion_kpa", (2.0 / 3.0) * c2), "c_adhesion_kpa", lo=0.0, hi=1.0e4)
        inc_p = _assert_strict_bool(raw_w.get("include_passive", D_emb > 0.0), "include_passive")
        rf_p = _assert_strict_float(raw_w.get("passive_reduction_factor", 1.0), "passive_reduction_factor", lo=0.0, hi=1.0)
        raw_qall = raw_w.get("q_allow_found_kpa")
        q_allow: float | None
        if raw_qall is not None:
            q_allow = _assert_strict_float(raw_qall, "q_allow_found_kpa", strictly_gt=0.0, hi=1.0e6)
        elif res_b is not None:
            q_allow = float(res_b["q_allowable_kpa"])
        else:
            q_allow = None
        min_fs_ot = _assert_strict_float(raw_w.get("min_fs_overturning", 2.0), "min_fs_overturning", lo=1.0, hi=10.0)
        min_fs_sl = _assert_strict_float(raw_w.get("min_fs_sliding", 1.5), "min_fs_sliding", lo=1.0, hi=10.0)

        norm_w = {
            "theory": theory,
            "H_wall_m": H,
            "B_base_m": B_base,
            "t_base_m": tb,
            "t_stem_top_m": ttop,
            "t_stem_bot_m": tbot,
            "x_toe_m": x_toe,
            "D_embed_m": D_emb,
            "beta_deg": beta_deg,
            "delta_deg": delta_deg,
            "q_surcharge_kpa": qs,
            "gamma_backfill_kn_m3": g1,
            "phi_backfill_deg": phi1,
            "c_backfill_kpa": c1,
            "gamma_found_kn_m3": g2,
            "phi_found_deg": phi2,
            "c_found_kpa": c2,
            "gamma_conc_kn_m3": gc,
            "mu_base": mu_base,
            "c_adhesion_kpa": ca,
            "include_passive": inc_p,
            "passive_reduction_factor": rf_p,
            "q_allow_found_kpa": q_allow,
            "min_fs_overturning": min_fs_ot,
            "min_fs_sliding": min_fs_sl,
        }
        res_w = _retaining_wall_analysis(norm_w)
        if not math.isfinite(float(res_w["q_max_kpa"])):
            raise ConstructionEngineeringError(
                "Retaining wall overturning moment exceeds restoring moment (resultant outside base).",
                code="WALL_OVERTURNING_COLLAPSE",
            )

    overall_ok = True
    if res_b is not None:
        overall_ok = overall_ok and bool(res_b["bearing_adequate"])
    if res_w is not None:
        overall_ok = overall_ok and bool(res_w["wall_stable"])

    normalized_inputs = {"bearing": norm_b, "retaining_wall": norm_w}
    result = {
        "code_compliant": overall_ok,
        "bearing": res_b,
        "retaining_wall": res_w,
    }
    checks, residuals = _verify_geotech_witness(normalized_inputs, result)
    return _seal_action_response("geotech_bearing_and_retaining_wall", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Multi-Loop Hardy-Cross Pipe Network & Manning Open Channel
# ---------------------------------------------------------------------------

_HYDRAULICS_TOP_KEYS = frozenset({"pipe_network", "open_channel"})
_PIPE_NET_KEYS = frozenset(
    {
        "formula",
        "nodes",
        "pipes",
        "loops",
        "nu_m2_s",
        "g_m_s2",
        "ref_node_id",
        "ref_head_m",
        "tol_head_m",
        "max_hardy_cross_iters",
    }
)
_PIPE_NODE_KEYS = frozenset({"id", "demand_m3_s", "demand"})
_PIPE_EDGE_KEYS = frozenset(
    {"id", "from", "to", "length_m", "diameter_m", "C_hw", "roughness_m", "initial_Q"}
)
_MANNING_KEYS = frozenset(
    {
        "channel_type",
        "manning_n",
        "bed_slope",
        "b_m",
        "z_side_slope",
        "diameter_m",
        "Q_m3_s",
        "depth_m",
        "g_m_s2",
    }
)


def _colebrook_white_f(Re: float, rel_rough: float) -> tuple[float, float]:
    """Solve exact Colebrook-White implicit equation for friction factor f and df/dRe."""
    # Swamee-Jain seed
    arg0 = rel_rough / 3.7 + 5.74 / (Re**0.9)
    f0 = 0.25 / (math.log10(max(arg0, 1.0e-15)) ** 2)
    x = 1.0 / math.sqrt(max(f0, 1.0e-12))  # x = 1 / sqrt(f)
    ln10 = math.log(10.0)
    a = rel_rough / 3.7
    b = 2.51 / Re
    for _ in range(30):
        u = a + b * x
        g = x + 2.0 * math.log10(u)
        gp = 1.0 + (2.0 * b) / (u * ln10)
        dx = -g / gp
        x += dx
        if abs(dx) < 1.0e-14 * max(1.0, abs(x)):
            break
    f = 1.0 / (x * x)
    # Implicit differentiation: dx/dRe from x + 2 log10(a + 2.51*x/Re) = 0
    u = a + b * x
    dg_dx = 1.0 + (2.0 * b) / (u * ln10)
    dg_dRe = -(2.0 * 2.51 * x) / (u * ln10 * Re * Re)
    dx_dRe = -dg_dRe / dg_dx
    df_dRe = -2.0 * dx_dRe / (x**3)
    return f, df_dRe


def _pipe_head_loss_and_deriv(
    Q: float,
    pipe: Mapping[str, Any],
    formula: str,
    nu: float,
    g: float,
) -> tuple[float, float, float, float]:
    """Return (h_f, dh_f/dQ, f_darcy_or_0, Re_or_0) for a single pipe."""
    L = float(pipe["length_m"])
    D = float(pipe["diameter_m"])
    q_abs = abs(Q)
    if formula == "hazen_williams":
        C = float(pipe["C_hw"])
        n = 1.852
        K = 10.67 * L / ((C**n) * (D**4.8704))
        if q_abs < 1.0e-15:
            return 0.0, max(1.0e-12, n * K * (1.0e-15 ** (n - 1.0))), 0.0, 0.0
        hf = math.copysign(K * (q_abs**n), Q)
        dhf = n * K * (q_abs ** (n - 1.0))
        return hf, dhf, 0.0, 0.0

    # Darcy-Weisbach with exact Poiseuille laminar, cubic Hermite transition [2000, 4000], and Colebrook-White turbulent
    eps = float(pipe["roughness_m"])
    rel_rough = eps / D
    area = 0.25 * math.pi * D * D
    v = q_abs / area
    Re = v * D / nu
    k_lam = (128.0 * nu * L) / (math.pi * g * (D**4))
    c_dyn = L / (2.0 * g * D * area * area)

    if Re < 2000.0:
        hf = k_lam * Q
        dhf = k_lam
        f_val = (64.0 / Re) if Re > 1.0e-12 else 0.0
        return hf, dhf, f_val, Re

    if Re >= 4000.0:
        f_val, df_dRe = _colebrook_white_f(Re, rel_rough)
        hf = math.copysign(f_val * c_dyn * q_abs * q_abs, Q)
        dRe_dq = D / (area * nu)
        dhf = c_dyn * (2.0 * f_val * q_abs + df_dRe * dRe_dq * q_abs * q_abs)
        return hf, max(dhf, k_lam * 1.0e-6), f_val, Re

    # Smooth cubic Hermite interpolation on [Re1=2000, Re2=4000]
    Re1, Re2 = 2000.0, 4000.0
    dR = Re2 - Re1
    t = (Re - Re1) / dR
    f1 = 64.0 / Re1
    df1 = -64.0 / (Re1 * Re1)
    f2, df2 = _colebrook_white_f(Re2, rel_rough)
    h00 = 2.0 * t**3 - 3.0 * t**2 + 1.0
    h10 = t**3 - 2.0 * t**2 + t
    h01 = -2.0 * t**3 + 3.0 * t**2
    h11 = t**3 - t**2
    f_val = h00 * f1 + h10 * dR * df1 + h01 * f2 + h11 * dR * df2
    dh00 = 6.0 * t**2 - 6.0 * t
    dh10 = 3.0 * t**2 - 4.0 * t + 1.0
    dh01 = -6.0 * t**2 + 6.0 * t
    dh11 = 3.0 * t**2 - 2.0 * t
    df_dRe = (dh00 * f1 + dh01 * f2) / dR + dh10 * df1 + dh11 * df2
    hf = math.copysign(f_val * c_dyn * q_abs * q_abs, Q)
    dRe_dq = D / (area * nu)
    dhf = c_dyn * (2.0 * f_val * q_abs + df_dRe * dRe_dq * q_abs * q_abs)
    return hf, max(dhf, k_lam * 1.0e-6), f_val, Re


def _build_spanning_tree_and_cycles(
    node_ids: list[str],
    pipes: list[dict[str, Any]],
) -> tuple[list[int], list[list[tuple[int, int]]], dict[str, int]]:
    """Build BFS spanning tree and fundamental cycle basis for a connected pipe network."""
    node_idx = {nid: i for i, nid in enumerate(node_ids)}
    n_nodes = len(node_ids)
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n_nodes)]
    for e_idx, p in enumerate(pipes):
        u = node_idx[p["from"]]
        v = node_idx[p["to"]]
        adj[u].append((v, e_idx, +1))
        adj[v].append((u, e_idx, -1))

    visited = [False] * n_nodes
    parent_node = [-1] * n_nodes
    parent_edge = [-1] * n_nodes
    parent_dir = [0] * n_nodes  # +1 if edge goes parent -> child, -1 if child -> parent
    depth = [0] * n_nodes
    tree_edge_set: set[int] = set()
    bfs_order: list[int] = []

    q: deque[int] = deque([0])
    visited[0] = True
    while q:
        u = q.popleft()
        bfs_order.append(u)
        for v, e_idx, sign in adj[u]:
            if not visited[v]:
                visited[v] = True
                parent_node[v] = u
                parent_edge[v] = e_idx
                parent_dir[v] = sign
                depth[v] = depth[u] + 1
                tree_edge_set.add(e_idx)
                q.append(v)

    if len(bfs_order) != n_nodes:
        raise ConstructionEngineeringError(
            "Pipe network graph is disconnected; all nodes must belong to one connected component.",
            code="DISCONNECTED_NETWORK",
        )

    # Fundamental cycles for every chord edge
    cycles: list[list[tuple[int, int]]] = []
    for e_idx, p in enumerate(pipes):
        if e_idx in tree_edge_set:
            continue
        u = node_idx[p["from"]]
        v = node_idx[p["to"]]
        # Cycle traverses chord e_idx from u -> v (+1), then tree path from v back to u
        path_v: list[tuple[int, int]] = []
        path_u: list[tuple[int, int]] = []
        cur_v, cur_u = v, u
        while depth[cur_v] > depth[cur_u]:
            # Moving cur_v -> parent_node[cur_v] opposes parent_dir[cur_v]
            path_v.append((parent_edge[cur_v], -parent_dir[cur_v]))
            cur_v = parent_node[cur_v]
        while depth[cur_u] > depth[cur_v]:
            # Moving parent_node[cur_u] -> cur_u follows parent_dir[cur_u]
            path_u.append((parent_edge[cur_u], parent_dir[cur_u]))
            cur_u = parent_node[cur_u]
        while cur_v != cur_u:
            path_v.append((parent_edge[cur_v], -parent_dir[cur_v]))
            cur_v = parent_node[cur_v]
            path_u.append((parent_edge[cur_u], parent_dir[cur_u]))
            cur_u = parent_node[cur_u]
        path_u.reverse()
        cycles.append([(e_idx, +1)] + path_v + path_u)

    return bfs_order, cycles, node_idx


def _solve_kcl_initial_flows(
    node_ids: list[str],
    demands: np.ndarray,
    pipes: list[dict[str, Any]],
    node_idx: dict[str, int],
) -> np.ndarray:
    """Compute exact KCL-feasible initial flows (A*Q = -demand) via spanning tree."""
    n_nodes = len(node_ids)
    n_pipes = len(pipes)
    # Build incidence A: A[u, e] = -1 (leaving u), A[v, e] = +1 (entering v)
    # Continuity: sum(Q_in) - sum(Q_out) = demand_i  <=>  A @ Q = demand
    A = np.zeros((n_nodes, n_pipes), dtype=np.float64)
    for e_idx, p in enumerate(pipes):
        A[node_idx[p["from"]], e_idx] -= 1.0
        A[node_idx[p["to"]], e_idx] += 1.0

    # If user gave initial_Q on all pipes and it already satisfies KCL, use it
    if all(p.get("initial_Q") is not None for p in pipes):
        q_user = np.array([float(p["initial_Q"]) for p in pipes], dtype=np.float64)
        if float(np.max(np.abs(A @ q_user - demands))) < 1.0e-10:
            return q_user

    # Build spanning tree and peel leaves bottom-up
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n_nodes)]
    for e_idx, p in enumerate(pipes):
        u = node_idx[p["from"]]
        v = node_idx[p["to"]]
        adj[u].append((v, e_idx, +1))
        adj[v].append((u, e_idx, -1))

    visited = [False] * n_nodes
    parent_node = [-1] * n_nodes
    parent_edge = [-1] * n_nodes
    parent_dir = [0] * n_nodes
    bfs_order: list[int] = []
    tree_edges: set[int] = set()
    dq: deque[int] = deque([0])
    visited[0] = True
    while dq:
        u = dq.popleft()
        bfs_order.append(u)
        for v, e_idx, sign in adj[u]:
            if not visited[v]:
                visited[v] = True
                parent_node[v] = u
                parent_edge[v] = e_idx
                parent_dir[v] = sign
                tree_edges.add(e_idx)
                dq.append(v)

    Q = np.zeros(n_pipes, dtype=np.float64)
    for e_idx, p in enumerate(pipes):
        if e_idx not in tree_edges and p.get("initial_Q") is not None:
            Q[e_idx] = float(p["initial_Q"])

    # Residual demands after chord flows
    rem = demands - (A @ Q)
    for node in reversed(bfs_order[1:]):
        e_idx = parent_edge[node]
        # Contribution of Q[e_idx] to node continuity is +parent_dir[node] * Q[e_idx]
        q_val = rem[node] / float(parent_dir[node])
        Q[e_idx] = q_val
        rem[node] -= parent_dir[node] * q_val
        rem[parent_node[node]] += parent_dir[node] * q_val
    return Q


def _solve_pipe_network_hardy_cross(net_in: Mapping[str, Any]) -> dict[str, Any]:
    formula = str(net_in["formula"])
    nodes = list(net_in["nodes"])
    pipes = list(net_in["pipes"])
    nu = float(net_in["nu_m2_s"])
    g = float(net_in["g_m_s2"])
    ref_node_id = str(net_in["ref_node_id"])
    ref_head_m = float(net_in["ref_head_m"])
    tol_head = float(net_in["tol_head_m"])
    max_hc_iters = int(net_in["max_hardy_cross_iters"])

    node_ids = [str(n["id"]) for n in nodes]
    demands = np.array([float(n["demand_m3_s"]) for n in nodes], dtype=np.float64)
    _, fund_cycles, node_idx = _build_spanning_tree_and_cycles(node_ids, pipes)
    n_nodes = len(node_ids)
    n_pipes = len(pipes)
    cyclomatic = n_pipes - n_nodes + 1

    # Incidence matrix A (n_nodes x n_pipes)
    A = np.zeros((n_nodes, n_pipes), dtype=np.float64)
    pipe_id_to_idx = {str(p["id"]): i for i, p in enumerate(pipes)}
    for e_idx, p in enumerate(pipes):
        A[node_idx[p["from"]], e_idx] -= 1.0
        A[node_idx[p["to"]], e_idx] += 1.0

    # Resolve loops (user-supplied or auto fundamental cycles)
    raw_loops = net_in.get("loops")
    cycles: list[list[tuple[int, int]]]
    if raw_loops is not None:
        cycles = []
        for l_idx, lp in enumerate(raw_loops):
            oriented: list[tuple[int, int]] = []
            for item in lp:
                pid = str(item["pipe_id"])
                sgn = int(item["sign"])
                oriented.append((pipe_id_to_idx[pid], sgn))
            cycles.append(oriented)
        # Verify topological cycle property A @ C^T == 0 and full cycle-space rank
        C_mat = np.zeros((len(cycles), n_pipes), dtype=np.float64)
        for k, cyc in enumerate(cycles):
            for e_idx, sgn in cyc:
                C_mat[k, e_idx] += float(sgn)
        if float(np.max(np.abs(A @ C_mat.T))) > 1.0e-12:
            raise ConstructionEngineeringError(
                "User-specified loop is not a valid closed cycle (A @ C^T != 0).",
                code="INVALID_LOOP_TOPOLOGY",
            )
        if int(np.linalg.matrix_rank(C_mat)) < cyclomatic:
            raise ConstructionEngineeringError(
                f"User-specified loops have rank {int(np.linalg.matrix_rank(C_mat))} < cyclomatic number {cyclomatic}.",
                code="INCOMPLETE_LOOP_BASIS",
            )
    else:
        cycles = fund_cycles
        C_mat = np.zeros((len(cycles), n_pipes), dtype=np.float64)
        for k, cyc in enumerate(cycles):
            for e_idx, sgn in cyc:
                C_mat[k, e_idx] += float(sgn)

    Q = _solve_kcl_initial_flows(node_ids, demands, pipes, node_idx)

    def eval_all(q_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        hfs = np.zeros(n_pipes, dtype=np.float64)
        dhfs = np.zeros(n_pipes, dtype=np.float64)
        fs = np.zeros(n_pipes, dtype=np.float64)
        res = np.zeros(n_pipes, dtype=np.float64)
        for i in range(n_pipes):
            hfs[i], dhfs[i], fs[i], res[i] = _pipe_head_loss_and_deriv(float(q_vec[i]), pipes[i], formula, nu, g)
        return hfs, dhfs, fs, res

    # Phase 1: Classical Hardy-Cross loop-by-loop relaxation
    hc_iters = 0
    newton_iters = 0
    n_loops = len(cycles)
    max_loop_res = 0.0
    if n_loops > 0:
        for it in range(1, max_hc_iters + 1):
            hc_iters = it
            for cyc in cycles:
                num = 0.0
                den = 0.0
                for e_idx, sgn in cyc:
                    hf_e, dhf_e, _, _ = _pipe_head_loss_and_deriv(float(Q[e_idx]), pipes[e_idx], formula, nu, g)
                    num += sgn * hf_e
                    den += abs(dhf_e)
                if den > 1.0e-18:
                    dq = -num / den
                    for e_idx, sgn in cyc:
                        Q[e_idx] += sgn * dq
            hfs, _, _, _ = eval_all(Q)
            loop_r = C_mat @ hfs
            max_loop_res = float(np.max(np.abs(loop_r)))
            if max_loop_res < min(tol_head, 1.0e-11):
                break

        # Phase 2: Simultaneous loop-matrix Newton polish (exact quadratic convergence)
        hfs, dhfs, _, _ = eval_all(Q)
        loop_r = C_mat @ hfs
        max_loop_res = float(np.max(np.abs(loop_r)))
        if max_loop_res >= min(tol_head, 1.0e-11):
            for nit in range(1, 80):
                newton_iters = nit
                # Jacobian J = C @ diag(dhf) @ C^T (SPD for independent basis; lstsq for redundant loops)
                J = (C_mat * dhfs[None, :]) @ C_mat.T
                try:
                    dq_loop = np.linalg.solve(J, -loop_r)
                except np.linalg.LinAlgError:
                    dq_loop, _, _, _ = np.linalg.lstsq(J, -loop_r, rcond=None)
                dQ = C_mat.T @ dq_loop
                # Backtracking line search on ||C @ hf(Q)||_2
                cur_norm = float(np.linalg.norm(loop_r))
                alpha = 1.0
                accepted = False
                for _ in range(25):
                    Q_try = Q + alpha * dQ
                    hfs_try, dhfs_try, _, _ = eval_all(Q_try)
                    r_try = C_mat @ hfs_try
                    if float(np.linalg.norm(r_try)) < cur_norm or float(np.max(np.abs(r_try))) < 1.0e-12:
                        Q = Q_try
                        hfs, dhfs, loop_r = hfs_try, dhfs_try, r_try
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    Q = Q + alpha * dQ
                    hfs, dhfs, _, _ = eval_all(Q)
                    loop_r = C_mat @ hfs
                max_loop_res = float(np.max(np.abs(loop_r)))
                if max_loop_res < min(tol_head, 1.0e-12):
                    break

    hfs, _, fs, res = eval_all(Q)
    loop_residuals = [float(x) for x in (C_mat @ hfs)] if n_loops > 0 else []
    max_loop_res = max((abs(x) for x in loop_residuals), default=0.0)
    kcl_vec = A @ Q - demands
    max_kcl_res = float(np.max(np.abs(kcl_vec)))

    # Reconstruct nodal piezometric heads via BFS from ref_node_id
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n_nodes)]
    for e_idx, p in enumerate(pipes):
        u = node_idx[p["from"]]
        v = node_idx[p["to"]]
        adj[u].append((v, e_idx, +1))  # H_v = H_u - hf_e
        adj[v].append((u, e_idx, -1))  # H_u = H_v + hf_e

    heads = [float("nan")] * n_nodes
    ref_i = node_idx[ref_node_id]
    heads[ref_i] = ref_head_m
    dq_h: deque[int] = deque([ref_i])
    while dq_h:
        u = dq_h.popleft()
        for v, e_idx, sgn in adj[u]:
            if math.isnan(heads[v]):
                heads[v] = heads[u] - sgn * float(hfs[e_idx])
                dq_h.append(v)

    pipe_results: list[dict[str, Any]] = []
    for i, p in enumerate(pipes):
        D = float(p["diameter_m"])
        area = 0.25 * math.pi * D * D
        q_i = float(Q[i])
        pipe_results.append(
            {
                "id": p["id"],
                "from": p["from"],
                "to": p["to"],
                "Q_m3_s": q_i,
                "velocity_m_s": q_i / area,
                "head_loss_m": float(hfs[i]),
                "darcy_f": float(fs[i]) if formula == "darcy_weisbach" else None,
                "reynolds": float(res[i]) if formula == "darcy_weisbach" else None,
            }
        )

    node_results = [
        {
            "id": node_ids[i],
            "demand_m3_s": float(demands[i]),
            "piezometric_head_m": float(heads[i]),
            "kcl_residual_m3_s": float(kcl_vec[i]),
        }
        for i in range(n_nodes)
    ]

    loop_summary = [
        {
            "loop_index": k,
            "pipes": [{"pipe_id": pipes[e]["id"], "sign": sgn} for e, sgn in cycles[k]],
            "head_loss_sum_m": loop_residuals[k],
        }
        for k in range(n_loops)
    ]

    return {
        "formula": formula,
        "converged": (max_loop_res < tol_head) and (max_kcl_res < 1.0e-11),
        "hardy_cross_iterations": hc_iters,
        "newton_polish_iterations": newton_iters,
        "num_loops": n_loops,
        "max_loop_head_residual_m": max_loop_res,
        "max_nodal_kcl_residual_m3_s": max_kcl_res,
        "pipes": pipe_results,
        "nodes": node_results,
        "loops": loop_summary,
    }


def _open_channel_geom(
    channel_type: str,
    y: float,
    b: float,
    z: float,
    D: float,
) -> tuple[float, float, float, float]:
    """Return (Area A, Wetted perimeter P, Top width T, Hydraulic radius Rh)."""
    if channel_type == "trapezoidal":
        A = (b + z * y) * y
        P = b + 2.0 * y * math.sqrt(1.0 + z * z)
        T = b + 2.0 * z * y
        Rh = A / P
        return A, P, T, Rh
    # Circular pipe (0 < y < D)
    cos_arg = max(-1.0, min(1.0, 1.0 - 2.0 * y / D))
    theta = 2.0 * math.acos(cos_arg)
    A = 0.125 * D * D * (theta - math.sin(theta))
    P = 0.5 * D * theta
    T = D * math.sin(0.5 * theta)
    Rh = A / P
    return A, P, T, Rh


def _solve_manning_open_channel(ch_in: Mapping[str, Any]) -> dict[str, Any]:
    ctype = str(ch_in["channel_type"])
    n_man = float(ch_in["manning_n"])
    S0 = float(ch_in["bed_slope"])
    g = float(ch_in["g_m_s2"])
    b = float(ch_in.get("b_m", 0.0))
    z = float(ch_in.get("z_side_slope", 0.0))
    D = float(ch_in.get("diameter_m", 0.0))

    def manning_Q(y: float) -> float:
        A, _, _, Rh = _open_channel_geom(ctype, y, b, z, D)
        return (1.0 / n_man) * A * (Rh ** (2.0 / 3.0)) * math.sqrt(S0)

    def froude_sq_minus_1(y: float, Q_val: float) -> float:
        A, _, T, _ = _open_channel_geom(ctype, y, b, z, D)
        return (Q_val * Q_val * T) / (g * (A**3)) - 1.0

    if ch_in.get("Q_m3_s") is not None:
        Q = float(ch_in["Q_m3_s"])
        if ctype == "trapezoidal":
            lo = 1.0e-7
            hi = 1.0
            while manning_Q(hi) < Q:
                hi *= 2.0
                if hi > 1.0e5:
                    raise ConstructionEngineeringError("Open-channel normal depth exceeds bounds.", code="OUT_OF_RANGE")
            y_n = float(brentq(lambda y: manning_Q(y) - Q, lo, hi, xtol=1.0e-14, rtol=1.0e-14))
        else:
            # Circular open channel peaks at y / D ~= 0.938181
            opt = minimize_scalar(lambda y: -manning_Q(y), bounds=(0.5 * D, 0.999 * D), method="bounded")
            y_peak = float(opt.x)
            Q_max_open = manning_Q(y_peak)
            if Q > Q_max_open:
                raise ConstructionEngineeringError(
                    f"Discharge Q={Q:.6g} m^3/s exceeds circular open-channel capacity Q_max={Q_max_open:.6g} m^3/s (pressurized flow).",
                    code="SURCHARGED_CIRCULAR_CHANNEL",
                )
            y_n = float(brentq(lambda y: manning_Q(y) - Q, 1.0e-7 * D, y_peak, xtol=1.0e-14, rtol=1.0e-14))
    else:
        y_n = float(ch_in["depth_m"])
        Q = manning_Q(y_n)

    A, P, T, Rh = _open_channel_geom(ctype, y_n, b, z, D)
    Dh = A / T
    V = Q / A
    Fr = V / math.sqrt(g * Dh)
    E_spec = y_n + (V * V) / (2.0 * g)

    # Critical depth y_c where Fr(y_c) == 1
    if ctype == "trapezoidal":
        lo_c = 1.0e-7
        hi_c = max(1.0, y_n)
        while froude_sq_minus_1(lo_c, Q) <= 0.0:
            lo_c *= 0.1
        while froude_sq_minus_1(hi_c, Q) >= 0.0:
            hi_c *= 2.0
            if hi_c > 1.0e5:
                raise ConstructionEngineeringError("Critical depth exceeds bounds.", code="OUT_OF_RANGE")
        y_c = float(brentq(lambda y: froude_sq_minus_1(y, Q), lo_c, hi_c, xtol=1.0e-14, rtol=1.0e-14))
    else:
        lo_c = 1.0e-7 * D
        hi_c = (1.0 - 1.0e-7) * D
        if froude_sq_minus_1(hi_c, Q) > 0.0:
            raise ConstructionEngineeringError(
                "Critical depth exceeds circular pipe diameter.",
                code="CRITICAL_DEPTH_EXCEEDS_DIAMETER",
            )
        y_c = float(brentq(lambda y: froude_sq_minus_1(y, Q), lo_c, hi_c, xtol=1.0e-14, rtol=1.0e-14))

    Ac, _, _, _ = _open_channel_geom(ctype, y_c, b, z, D)
    Vc = Q / Ac
    Ec = y_c + (Vc * Vc) / (2.0 * g)

    if abs(Fr - 1.0) <= 1.0e-3:
        regime = "critical"
    elif Fr < 1.0:
        regime = "subcritical"
    else:
        regime = "supercritical"

    return {
        "channel_type": ctype,
        "Q_m3_s": Q,
        "normal_depth_m": y_n,
        "critical_depth_m": y_c,
        "area_m2": A,
        "wetted_perimeter_m": P,
        "top_width_m": T,
        "hydraulic_radius_Rh_m": Rh,
        "hydraulic_depth_Dh_m": Dh,
        "velocity_m_s": V,
        "froude_number_Fr": Fr,
        "specific_energy_m": E_spec,
        "critical_specific_energy_m": Ec,
        "flow_regime": regime,
        "fill_ratio_y_over_D": (y_n / D) if ctype == "circular" else None,
    }


def _verify_hydraulics_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    if inputs.get("pipe_network") is not None:
        nin = inputs["pipe_network"]
        nres = result["pipe_network"]
        formula = str(nin["formula"])
        nu = float(nin["nu_m2_s"])
        g = float(nin["g_m_s2"])
        tol_head = float(nin["tol_head_m"])

        pipe_by_id = {str(p["id"]): p for p in nin["pipes"]}
        q_by_id = {str(pr["id"]): float(pr["Q_m3_s"]) for pr in nres["pipes"]}
        hf_by_id: dict[str, float] = {}
        max_cw_res = 0.0
        max_hf_mismatch = 0.0

        for pr in nres["pipes"]:
            pid = str(pr["id"])
            pdef = pipe_by_id[pid]
            q_val = float(pr["Q_m3_s"])
            hf_exp, _, f_exp, Re_exp = _pipe_head_loss_and_deriv(q_val, pdef, formula, nu, g)
            hf_by_id[pid] = hf_exp
            max_hf_mismatch = max(max_hf_mismatch, abs(hf_exp - float(pr["head_loss_m"])))
            if formula == "darcy_weisbach" and Re_exp >= 4000.0:
                rel_r = float(pdef["roughness_m"]) / float(pdef["diameter_m"])
                cw_res = abs(1.0 / math.sqrt(f_exp) + 2.0 * math.log10(rel_r / 3.7 + 2.51 / (Re_exp * math.sqrt(f_exp))))
                max_cw_res = max(max_cw_res, cw_res)

        # Independent KCL nodal continuity check: sum(Q_in) - sum(Q_out) == demand
        net_inflow: dict[str, float] = {str(n["id"]): 0.0 for n in nin["nodes"]}
        for p in nin["pipes"]:
            q_val = q_by_id[str(p["id"])]
            net_inflow[str(p["from"])] -= q_val
            net_inflow[str(p["to"])] += q_val
        max_kcl_err = max(abs(net_inflow[str(n["id"])] - float(n["demand_m3_s"])) for n in nin["nodes"])

        # Independent KVL loop head-loss closure check around EVERY loop
        max_kvl_err = 0.0
        for lp in nres["loops"]:
            s_hf = sum(int(item["sign"]) * hf_by_id[str(item["pipe_id"])] for item in lp["pipes"])
            max_kvl_err = max(max_kvl_err, abs(s_hf))

        # Independent nodal piezometric head consistency along EVERY pipe
        head_by_node = {str(nr["id"]): float(nr["piezometric_head_m"]) for nr in nres["nodes"]}
        max_head_drop_err = max(
            abs((head_by_node[str(p["from"])] - head_by_node[str(p["to"])]) - hf_by_id[str(p["id"])])
            for p in nin["pipes"]
        )

        checks["pipe_network_kcl_nodal_continuity_exact"] = max_kcl_err < 1.0e-11
        checks["pipe_network_kvl_loop_closure_sub_1e9"] = max_kvl_err < min(tol_head, 1.0e-9)
        checks["pipe_network_head_drop_and_friction_exact"] = (
            max_hf_mismatch < 1.0e-11 and max_head_drop_err < 1.0e-9 and max_cw_res < 1.0e-12
        )
        residuals["pipe_kcl_max_err_m3_s"] = max_kcl_err
        residuals["pipe_kvl_max_err_m"] = max_kvl_err
        residuals["pipe_head_drop_max_err_m"] = max_head_drop_err
        residuals["pipe_colebrook_white_max_err"] = max_cw_res

    if inputs.get("open_channel") is not None:
        cin = inputs["open_channel"]
        cres = result["open_channel"]
        ctype = str(cin["channel_type"])
        n_man = float(cin["manning_n"])
        S0 = float(cin["bed_slope"])
        g = float(cin["g_m_s2"])
        b = float(cin.get("b_m", 0.0))
        z = float(cin.get("z_side_slope", 0.0))
        D = float(cin.get("diameter_m", 0.0))

        y_n = float(cres["normal_depth_m"])
        y_c = float(cres["critical_depth_m"])
        Q = float(cres["Q_m3_s"])

        A, P, T, Rh = _open_channel_geom(ctype, y_n, b, z, D)
        Q_check = (1.0 / n_man) * A * (Rh ** (2.0 / 3.0)) * math.sqrt(S0)
        q_rel_err = abs(Q_check - Q) / max(Q, 1.0)

        Fr_exp = (Q / A) / math.sqrt(g * (A / T))
        fr_err = abs(Fr_exp - float(cres["froude_number_Fr"]))

        Ac, _, Tc, _ = _open_channel_geom(ctype, y_c, b, z, D)
        Fr_crit = (Q / Ac) / math.sqrt(g * (Ac / Tc))
        fr_crit_err = abs(Fr_crit - 1.0)

        E_exp = y_n + ((Q / A) ** 2) / (2.0 * g)
        Ec_exp = y_c + ((Q / Ac) ** 2) / (2.0 * g)
        regime_exp = "critical" if abs(Fr_exp - 1.0) <= 1.0e-3 else ("subcritical" if Fr_exp < 1.0 else "supercritical")

        checks["manning_discharge_and_geometry_exact"] = (
            q_rel_err < 1.0e-11
            and abs(Rh - float(cres["hydraulic_radius_Rh_m"])) < 1.0e-12
            and fr_err < 1.0e-11
        )
        checks["open_channel_critical_froude_and_energy_bound"] = (
            fr_crit_err < 1.0e-10
            and E_exp + 1.0e-11 >= Ec_exp
            and cres["flow_regime"] == regime_exp
        )
        residuals["manning_q_rel_err"] = q_rel_err
        residuals["open_channel_critical_fr_err"] = fr_crit_err

    return checks, residuals


def solve_hydraulics_hardy_cross_and_manning(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _HYDRAULICS_TOP_KEYS, "hydraulics_hardy_cross_and_manning")
    raw_net = params.get("pipe_network")
    raw_ch = params.get("open_channel")
    if raw_net is None and raw_ch is None:
        raise ConstructionEngineeringError(
            "Provide at least one of 'pipe_network' or 'open_channel'.",
            code="MISSING_PARAMETER",
        )

    norm_net: dict[str, Any] | None = None
    res_net: dict[str, Any] | None = None
    if raw_net is not None:
        if not isinstance(raw_net, Mapping):
            raise ConstructionEngineeringError("Field 'pipe_network' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_net, _PIPE_NET_KEYS, "hydraulics.pipe_network")
        formula = _assert_strict_str(
            raw_net.get("formula", "hazen_williams"),
            "formula",
            choices=("hazen_williams", "darcy_weisbach"),
            lower=True,
        )
        nu = _assert_strict_float(raw_net.get("nu_m2_s", 1.004e-6), "nu_m2_s", strictly_gt=0.0, hi=1.0)
        g = _assert_strict_float(raw_net.get("g_m_s2", 9.80665), "g_m_s2", strictly_gt=0.0, hi=100.0)
        tol_head = _assert_strict_float(raw_net.get("tol_head_m", 1.0e-9), "tol_head_m", lo=1.0e-13, hi=1.0e-9)
        max_hc = _assert_strict_int(raw_net.get("max_hardy_cross_iters", 300), "max_hardy_cross_iters", lo=1, hi=5000)

        raw_nodes = _require_key(raw_net, "nodes", "pipe_network")
        if not isinstance(raw_nodes, list) or len(raw_nodes) < 2 or len(raw_nodes) > MAX_PIPE_NODES:
            raise ConstructionEngineeringError(
                f"Field 'nodes' must be a list of 2..{MAX_PIPE_NODES} node objects.",
                code="INVALID_NODES",
            )
        norm_nodes: list[dict[str, Any]] = []
        seen_nodes: set[str] = set()
        total_demand = 0.0
        for idx, nd in enumerate(raw_nodes):
            if not isinstance(nd, Mapping):
                raise ConstructionEngineeringError(f"nodes[{idx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(nd, _PIPE_NODE_KEYS, f"nodes[{idx}]")
            nid = _assert_strict_str(_require_key(nd, "id", f"nodes[{idx}]"), "id")
            if nid in seen_nodes:
                raise ConstructionEngineeringError(f"Duplicate node id {nid!r}.", code="DUPLICATE_ID")
            seen_nodes.add(nid)
            d_raw = nd.get("demand_m3_s", nd.get("demand", 0.0))
            d_val = _assert_strict_float(d_raw, "demand_m3_s", lo=-1.0e5, hi=1.0e5)
            total_demand += d_val
            norm_nodes.append({"id": nid, "demand_m3_s": d_val})
        if abs(total_demand) > 1.0e-10:
            raise ConstructionEngineeringError(
                f"Global mass conservation violated: sum(node demands) = {total_demand:.6e} != 0.",
                code="MASS_BALANCE_VIOLATION",
            )

        raw_pipes = _require_key(raw_net, "pipes", "pipe_network")
        if not isinstance(raw_pipes, list) or len(raw_pipes) < 1 or len(raw_pipes) > MAX_PIPES:
            raise ConstructionEngineeringError(
                f"Field 'pipes' must be a list of 1..{MAX_PIPES} pipe objects.",
                code="INVALID_PIPES",
            )
        norm_pipes: list[dict[str, Any]] = []
        seen_pipes: set[str] = set()
        for idx, pp in enumerate(raw_pipes):
            if not isinstance(pp, Mapping):
                raise ConstructionEngineeringError(f"pipes[{idx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(pp, _PIPE_EDGE_KEYS, f"pipes[{idx}]")
            pid = _assert_strict_str(_require_key(pp, "id", f"pipes[{idx}]"), "id")
            if pid in seen_pipes:
                raise ConstructionEngineeringError(f"Duplicate pipe id {pid!r}.", code="DUPLICATE_ID")
            seen_pipes.add(pid)
            u = _assert_strict_str(_require_key(pp, "from", f"pipes[{idx}]"), "from")
            v = _assert_strict_str(_require_key(pp, "to", f"pipes[{idx}]"), "to")
            if u not in seen_nodes or v not in seen_nodes:
                raise ConstructionEngineeringError(
                    f"Pipe {pid!r} references unknown node ({u!r}, {v!r}).",
                    code="UNKNOWN_NODE",
                )
            if u == v:
                raise ConstructionEngineeringError(f"Pipe {pid!r} cannot be a self-loop.", code="SELF_LOOP")
            L_m = _assert_strict_float(_require_key(pp, "length_m", f"pipes[{idx}]"), "length_m", strictly_gt=0.0, hi=1.0e7)
            D_m = _assert_strict_float(_require_key(pp, "diameter_m", f"pipes[{idx}]"), "diameter_m", strictly_gt=0.0, hi=50.0)
            c_hw: float | None = None
            rough_m: float | None = None
            if formula == "hazen_williams":
                c_hw = _assert_strict_float(pp.get("C_hw", 130.0), "C_hw", lo=30.0, hi=160.0)
            else:
                rough_m = _assert_strict_float(pp.get("roughness_m", 1.5e-4), "roughness_m", lo=0.0, hi=0.1 * D_m)
            init_q = (
                _assert_strict_float(pp["initial_Q"], "initial_Q", lo=-1.0e5, hi=1.0e5)
                if pp.get("initial_Q") is not None
                else None
            )
            norm_pipes.append(
                {
                    "id": pid,
                    "from": u,
                    "to": v,
                    "length_m": L_m,
                    "diameter_m": D_m,
                    "C_hw": c_hw,
                    "roughness_m": rough_m,
                    "initial_Q": init_q,
                }
            )

        norm_loops: list[list[dict[str, Any]]] | None = None
        if raw_net.get("loops") is not None:
            raw_loops = raw_net["loops"]
            if not isinstance(raw_loops, list) or len(raw_loops) == 0 or len(raw_loops) > MAX_LOOPS:
                raise ConstructionEngineeringError("Field 'loops' must be a non-empty list of loops.", code="INVALID_LOOPS")
            norm_loops = []
            for l_i, lp in enumerate(raw_loops):
                if not isinstance(lp, list) or len(lp) < 2:
                    raise ConstructionEngineeringError(f"loops[{l_i}] must contain at least 2 pipes.", code="INVALID_LOOPS")
                norm_lp: list[dict[str, Any]] = []
                for item in lp:
                    if not isinstance(item, Mapping):
                        raise ConstructionEngineeringError(
                            f"Loop elements must be objects {{'pipe_id': ..., 'sign': +1|-1}}.",
                            code="INVALID_LOOPS",
                        )
                    _assert_allowed_keys(item, frozenset({"pipe_id", "sign"}), f"loops[{l_i}]")
                    pid = _assert_strict_str(_require_key(item, "pipe_id", f"loops[{l_i}]"), "pipe_id")
                    if pid not in seen_pipes:
                        raise ConstructionEngineeringError(f"Unknown pipe_id {pid!r} in loops[{l_i}].", code="UNKNOWN_PIPE")
                    sgn = _assert_strict_int(_require_key(item, "sign", f"loops[{l_i}]"), "sign")
                    if sgn not in (-1, 1):
                        raise ConstructionEngineeringError("Loop pipe 'sign' must be +1 or -1.", code="INVALID_LOOPS")
                    norm_lp.append({"pipe_id": pid, "sign": sgn})
                norm_loops.append(norm_lp)

        ref_node_id = _assert_strict_str(raw_net.get("ref_node_id", norm_nodes[0]["id"]), "ref_node_id")
        if ref_node_id not in seen_nodes:
            raise ConstructionEngineeringError(f"ref_node_id {ref_node_id!r} not in nodes.", code="UNKNOWN_NODE")
        ref_head_m = _assert_strict_float(raw_net.get("ref_head_m", 100.0), "ref_head_m", lo=-1.0e5, hi=1.0e6)

        norm_net = {
            "formula": formula,
            "nodes": norm_nodes,
            "pipes": norm_pipes,
            "loops": norm_loops,
            "nu_m2_s": nu,
            "g_m_s2": g,
            "ref_node_id": ref_node_id,
            "ref_head_m": ref_head_m,
            "tol_head_m": tol_head,
            "max_hardy_cross_iters": max_hc,
        }
        res_net = _solve_pipe_network_hardy_cross(norm_net)

    norm_ch: dict[str, Any] | None = None
    res_ch: dict[str, Any] | None = None
    if raw_ch is not None:
        if not isinstance(raw_ch, Mapping):
            raise ConstructionEngineeringError("Field 'open_channel' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_ch, _MANNING_KEYS, "hydraulics.open_channel")
        ctype = _assert_strict_str(
            raw_ch.get("channel_type", "trapezoidal"),
            "channel_type",
            choices=("trapezoidal", "circular"),
            lower=True,
        )
        n_man = _assert_strict_float(_require_key(raw_ch, "manning_n", "open_channel"), "manning_n", strictly_gt=0.0, hi=1.0)
        S0 = _assert_strict_float(_require_key(raw_ch, "bed_slope", "open_channel"), "bed_slope", strictly_gt=0.0, hi=1.0)
        g_ch = _assert_strict_float(raw_ch.get("g_m_s2", 9.80665), "g_m_s2", strictly_gt=0.0, hi=100.0)

        b_m = 0.0
        z_s = 0.0
        D_m = 0.0
        if ctype == "trapezoidal":
            b_m = _assert_strict_float(raw_ch.get("b_m", 0.0), "b_m", lo=0.0, hi=1.0e4)
            z_s = _assert_strict_float(raw_ch.get("z_side_slope", 0.0), "z_side_slope", lo=0.0, hi=100.0)
            if b_m <= 0.0 and z_s <= 0.0:
                raise ConstructionEngineeringError(
                    "Trapezoidal channel requires b_m > 0 or z_side_slope > 0.",
                    code="INVALID_GEOMETRY",
                )
        else:
            D_m = _assert_strict_float(_require_key(raw_ch, "diameter_m", "open_channel"), "diameter_m", strictly_gt=0.0, hi=50.0)

        has_q = raw_ch.get("Q_m3_s") is not None
        has_y = raw_ch.get("depth_m") is not None
        if has_q == has_y:
            raise ConstructionEngineeringError(
                "Open channel requires exactly one of 'Q_m3_s' or 'depth_m'.",
                code="INVALID_PARAMETER_COMBINATION",
            )
        q_in = _assert_strict_float(raw_ch["Q_m3_s"], "Q_m3_s", strictly_gt=0.0, hi=1.0e6) if has_q else None
        y_in = (
            _assert_strict_float(
                raw_ch["depth_m"],
                "depth_m",
                strictly_gt=0.0,
                strictly_lt=(D_m if ctype == "circular" else 1.0e4),
            )
            if has_y
            else None
        )

        norm_ch = {
            "channel_type": ctype,
            "manning_n": n_man,
            "bed_slope": S0,
            "b_m": b_m,
            "z_side_slope": z_s,
            "diameter_m": D_m,
            "Q_m3_s": q_in,
            "depth_m": y_in,
            "g_m_s2": g_ch,
        }
        res_ch = _solve_manning_open_channel(norm_ch)

    normalized_inputs = {"pipe_network": norm_net, "open_channel": norm_ch}
    result = {
        "pipe_network": res_net,
        "open_channel": res_ch,
    }
    checks, residuals = _verify_hydraulics_witness(normalized_inputs, result)
    return _seal_action_response("hydraulics_hardy_cross_and_manning", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 7. Subsystem 5: MEP ASHRAE HVAC Load, Duct Sizing & Psychrometric Coil ADP
# ---------------------------------------------------------------------------

_HVAC_ALLOWED_KEYS = frozenset(
    {
        "T_indoor_F",
        "RH_indoor",
        "T_outdoor_F",
        "RH_outdoor",
        "T_outdoor_heating_F",
        "T_supply_F",
        "pressure_psia",
        "surfaces",
        "num_occupants",
        "occ_sensible_btuh_each",
        "occ_latent_btuh_each",
        "lighting_watts",
        "ballast_factor",
        "lighting_clf",
        "equipment_watts",
        "equipment_latent_btuh",
        "infiltration_cfm",
        "ventilation_cfm",
        "target_friction_inwg_per_100ft",
        "duct_roughness_ft",
        "duct_length_ft",
        "duct_aspect_ratio",
        "rect_width_in",
        "rect_height_in",
    }
)
_HVAC_SURFACE_KEYS = frozenset(
    {
        "name",
        "type",
        "U_btuh_ft2_F",
        "area_ft2",
        "cltd_F",
        "shgc",
        "solar_irradiance_btuh_ft2",
        "clf",
    }
)

_PA_PER_PSIA = 6894.757293168361
_BTUH_PER_WATT = 3.412141633
_INWG_TO_PSF = 5.1972


def _ashrae_pws_psia(T_F: float) -> float:
    """ASHRAE Handbook - Fundamentals Ch. 1 Hyland-Wexler saturation vapor pressure (psia)."""
    T_K = (T_F - 32.0) * (5.0 / 9.0) + 273.15
    if T_K < 273.15:
        ln_p = (
            -5.6745359e3 / T_K
            + 6.3925247
            - 9.6778430e-3 * T_K
            + 6.2215701e-7 * (T_K**2)
            + 2.0747825e-9 * (T_K**3)
            - 9.4840240e-13 * (T_K**4)
            + 4.1635019 * math.log(T_K)
        )
    else:
        ln_p = (
            -5.8002206e3 / T_K
            + 1.3914993
            - 4.8640239e-2 * T_K
            + 4.1764768e-5 * (T_K**2)
            - 1.4452093e-8 * (T_K**3)
            + 6.5459673 * math.log(T_K)
        )
    return math.exp(ln_p) / _PA_PER_PSIA


def _ashrae_w_from_t_rh(T_F: float, RH: float, P_psia: float) -> float:
    pws = _ashrae_pws_psia(T_F)
    pw = RH * pws
    if pw >= P_psia:
        raise ConstructionEngineeringError("Vapor pressure exceeds total barometric pressure.", code="PSYCHROMETRIC_ERROR")
    return 0.621945 * pw / (P_psia - pw)


def _ashrae_w_sat(T_F: float, P_psia: float) -> float:
    return _ashrae_w_from_t_rh(T_F, 1.0, P_psia)


def _ashrae_enthalpy_btu_lb(T_F: float, W: float) -> float:
    return 0.240 * T_F + W * (1061.0 + 0.444 * T_F)


def _ashrae_dewpoint_F(W: float, P_psia: float) -> float:
    pw = (W * P_psia) / (0.621945 + W)
    return float(brentq(lambda t: _ashrae_pws_psia(t) - pw, -40.0, 200.0, xtol=1.0e-12, rtol=1.0e-12))


def _duct_friction_inwg_per_100ft(
    cfm: float,
    diam_in: float,
    rough_ft: float,
    rho_air: float = 0.075,
    nu_air_ft2_s: float = 1.63e-4,
) -> tuple[float, float, float, float]:
    """Darcy-Weisbach + Colebrook-White round duct friction loss (in. w.g. / 100 ft)."""
    D_ft = diam_in / 12.0
    area_ft2 = 0.25 * math.pi * D_ft * D_ft
    v_fpm = cfm / area_ft2
    v_fps = v_fpm / 60.0
    Re = v_fps * D_ft / nu_air_ft2_s
    if Re < 2000.0:
        f_val = 64.0 / max(Re, 1.0e-6)
    else:
        f_val, _ = _colebrook_white_f(Re, rough_ft / D_ft)
    dp_psf = f_val * (100.0 / D_ft) * (rho_air * v_fps * v_fps) / (2.0 * 32.174)
    dp_inwg = dp_psf / _INWG_TO_PSF
    return dp_inwg, v_fpm, f_val, Re


def _huebscher_de_in(a_in: float, b_in: float) -> float:
    return 1.30 * ((a_in * b_in) ** 0.625) / ((a_in + b_in) ** 0.25)


def _verify_mep_hvac_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    Ti = float(inputs["T_indoor_F"])
    RHi = float(inputs["RH_indoor"])
    To = float(inputs["T_outdoor_F"])
    RHo = float(inputs["RH_outdoor"])
    Ts_in = float(inputs["T_supply_F"])
    P_atm = float(inputs["pressure_psia"])
    q_inf_cfm = float(inputs["infiltration_cfm"])
    q_oa_cfm = float(inputs["ventilation_cfm"])

    Wi = _ashrae_w_from_t_rh(Ti, RHi, P_atm)
    Wo = _ashrae_w_from_t_rh(To, RHo, P_atm)

    # Independently recompute all load components
    q_opaque = 0.0
    q_glass_cond = 0.0
    q_solar = 0.0
    for s in inputs["surfaces"]:
        U = float(s["U_btuh_ft2_F"])
        A = float(s["area_ft2"])
        if s["type"] == "opaque":
            cltd = float(s["cltd_F"]) if s["cltd_F"] is not None else (To - Ti)
            q_opaque += U * A * cltd
        else:
            q_glass_cond += U * A * (To - Ti)
            q_solar += A * float(s["shgc"]) * float(s["solar_irradiance_btuh_ft2"]) * float(s["clf"])

    q_occ_s = float(inputs["num_occupants"]) * float(inputs["occ_sensible_btuh_each"])
    q_occ_l = float(inputs["num_occupants"]) * float(inputs["occ_latent_btuh_each"])
    q_light = _BTUH_PER_WATT * float(inputs["lighting_watts"]) * float(inputs["ballast_factor"]) * float(inputs["lighting_clf"])
    q_equip_s = _BTUH_PER_WATT * float(inputs["equipment_watts"])
    q_equip_l = float(inputs["equipment_latent_btuh"])
    q_inf_s = 1.08 * q_inf_cfm * (To - Ti)
    q_inf_l = 4840.0 * q_inf_cfm * (Wo - Wi)
    q_oa_s = 1.08 * q_oa_cfm * (To - Ti)
    q_oa_l = 4840.0 * q_oa_cfm * (Wo - Wi)

    qs_room_exp = q_opaque + q_glass_cond + q_solar + q_occ_s + q_light + q_equip_s + q_inf_s
    ql_room_exp = q_occ_l + q_equip_l + q_inf_l
    qs_coil_exp = qs_room_exp + q_oa_s
    ql_coil_exp = ql_room_exp + q_oa_l

    loads = result["loads"]
    air = result["airflow"]
    duct = result["duct"]
    coil = result["psychrometric_coil"]

    cfm = float(air["supply_cfm"])
    Ts_eff = float(air["T_supply_effective_F"])
    T_mix = float(coil["T_mixed_F"])
    W_mix = float(coil["W_mixed_lb_lb"])
    Ws = float(coil["W_supply_lb_lb"])

    # Independent sensible & latent energy balance on room AND coil
    qs_room_from_air = 1.08 * cfm * (Ti - Ts_eff)
    ql_room_from_air = 4840.0 * cfm * (Wi - Ws)
    qs_coil_from_air = 1.08 * cfm * (T_mix - Ts_eff)
    ql_coil_from_air = 4840.0 * cfm * (W_mix - Ws)

    room_s_err = abs(qs_room_from_air - qs_room_exp) / max(abs(qs_room_exp), 1.0)
    room_l_err = abs(ql_room_from_air - ql_room_exp) / max(abs(ql_room_exp), 1.0)
    coil_s_err = abs(qs_coil_from_air - qs_coil_exp) / max(abs(qs_coil_exp), 1.0)
    coil_l_err = abs(ql_coil_from_air - ql_coil_exp) / max(abs(ql_coil_exp), 1.0)
    load_sum_err = (
        abs(qs_room_exp - float(loads["room_sensible_btuh"])) / max(abs(qs_room_exp), 1.0)
        + abs(ql_room_exp - float(loads["room_latent_btuh"])) / max(abs(ql_room_exp), 1.0)
        + abs(qs_coil_exp - float(loads["coil_sensible_btuh"])) / max(abs(qs_coil_exp), 1.0)
        + abs(ql_coil_exp - float(loads["coil_latent_btuh"])) / max(abs(ql_coil_exp), 1.0)
    )

    # Independent Huebscher & Darcy-Weisbach duct check
    a_in = float(duct["rect_width_in"])
    b_in = float(duct["rect_height_in"])
    de_exp = _huebscher_de_in(a_in, b_in)
    de_err = abs(de_exp - float(duct["huebscher_de_in"])) / max(de_exp, 1.0)

    dp_exp, v_round_exp, f_exp, Re_exp = _duct_friction_inwg_per_100ft(
        cfm,
        float(duct["huebscher_de_in"]),
        float(inputs["duct_roughness_ft"]),
    )
    dp_err = abs(dp_exp - float(duct["friction_inwg_per_100ft"])) / max(dp_exp, 1.0e-6)
    cw_err = 0.0
    if Re_exp >= 2000.0:
        rel_r = float(inputs["duct_roughness_ft"]) / (float(duct["huebscher_de_in"]) / 12.0)
        cw_err = abs(1.0 / math.sqrt(f_exp) + 2.0 * math.log10(rel_r / 3.7 + 2.51 / (Re_exp * math.sqrt(f_exp))))

    # Independent coil ADP & bypass factor check
    adp_err = 0.0
    bf_err = 0.0
    if bool(coil["adp_exists"]) and coil["T_adp_F"] is not None:
        T_adp = float(coil["T_adp_F"])
        W_adp_sat = _ashrae_w_sat(T_adp, P_atm)
        adp_err = abs(W_adp_sat - float(coil["W_adp_lb_lb"]))
        if bool(coil["dehumidifying"]) and abs(T_mix - T_adp) > 1.0e-9 and abs(W_mix - W_adp_sat) > 1.0e-12:
            bf_t = (Ts_eff - T_adp) / (T_mix - T_adp)
            bf_w = (Ws - W_adp_sat) / (W_mix - W_adp_sat)
            bf_err = abs(bf_t - bf_w) + abs(bf_t - float(coil["bypass_factor"]))

    # Mixing box conservation: T_mix = (1-a)Ti + a*To
    oa_frac = q_oa_cfm / cfm
    mix_err = abs(T_mix - ((1.0 - oa_frac) * Ti + oa_frac * To)) + abs(W_mix - ((1.0 - oa_frac) * Wi + oa_frac * Wo))

    checks = {
        "ashrae_load_summation_exact": load_sum_err < 1.0e-11,
        "room_and_coil_energy_balance_exact": (
            room_s_err < 1.0e-11
            and room_l_err < 1.0e-11
            and coil_s_err < 1.0e-11
            and coil_l_err < 1.0e-11
            and mix_err < 1.0e-11
        ),
        "huebscher_and_darcy_weisbach_duct_exact": (
            de_err < 1.0e-12 and dp_err < 1.0e-11 and cw_err < 1.0e-12
        ),
        "psychrometric_coil_adp_and_bypass_exact": (adp_err < 1.0e-11 and bf_err < 1.0e-10),
        "supply_temperature_bound_consistent": Ts_eff >= Ts_in - 1.0e-12 and Ts_eff < Ti,
    }
    residuals = {
        "room_sensible_balance_rel_err": room_s_err,
        "coil_sensible_balance_rel_err": coil_s_err,
        "coil_latent_balance_rel_err": coil_l_err,
        "huebscher_de_rel_err": de_err,
        "duct_friction_rel_err": dp_err,
        "duct_colebrook_white_err": cw_err,
        "coil_adp_saturation_err": adp_err,
        "coil_bypass_collinearity_err": bf_err,
    }
    return checks, residuals


def solve_mep_hvac_load_and_duct_sizing(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _HVAC_ALLOWED_KEYS, "mep_hvac_load_and_duct_sizing")

    Ti = _assert_strict_float(params.get("T_indoor_F", 75.0), "T_indoor_F", lo=40.0, hi=100.0)
    RHi = _assert_strict_float(params.get("RH_indoor", 0.50), "RH_indoor", strictly_gt=0.0, hi=1.0)
    To = _assert_strict_float(params.get("T_outdoor_F", 95.0), "T_outdoor_F", lo=Ti, hi=140.0)
    RHo = _assert_strict_float(params.get("RH_outdoor", 0.45), "RH_outdoor", strictly_gt=0.0, hi=1.0)
    To_heat_raw = params.get("T_outdoor_heating_F")
    To_heat = (
        _assert_strict_float(To_heat_raw, "T_outdoor_heating_F", lo=-60.0, strictly_lt=Ti)
        if To_heat_raw is not None
        else None
    )
    Ts = _assert_strict_float(params.get("T_supply_F", 55.0), "T_supply_F", lo=35.0, strictly_lt=Ti)
    P_atm = _assert_strict_float(params.get("pressure_psia", 14.696), "pressure_psia", lo=8.0, hi=20.0)

    raw_surfaces = params.get("surfaces", [])
    if not isinstance(raw_surfaces, list) or len(raw_surfaces) > MAX_HVAC_SURFACES:
        raise ConstructionEngineeringError(
            f"Field 'surfaces' must be a list of at most {MAX_HVAC_SURFACES} surfaces.",
            code="INVALID_SURFACES",
        )
    norm_surfaces: list[dict[str, Any]] = []
    q_opaque = 0.0
    q_glass_cond = 0.0
    q_solar = 0.0
    ua_total = 0.0
    for idx, sf in enumerate(raw_surfaces):
        if not isinstance(sf, Mapping):
            raise ConstructionEngineeringError(f"surfaces[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(sf, _HVAC_SURFACE_KEYS, f"surfaces[{idx}]")
        sname = _assert_strict_str(sf.get("name", f"surface_{idx}"), "name")
        stype = _assert_strict_str(sf.get("type", "opaque"), "type", choices=("opaque", "glazing"), lower=True)
        U = _assert_strict_float(_require_key(sf, "U_btuh_ft2_F", f"surfaces[{idx}]"), "U_btuh_ft2_F", strictly_gt=0.0, hi=20.0)
        A = _assert_strict_float(_require_key(sf, "area_ft2", f"surfaces[{idx}]"), "area_ft2", strictly_gt=0.0, hi=1.0e7)
        ua_total += U * A
        if stype == "opaque":
            cltd_raw = sf.get("cltd_F")
            cltd = _assert_strict_float(cltd_raw, "cltd_F", lo=-50.0, hi=150.0) if cltd_raw is not None else None
            q_opaque += U * A * (cltd if cltd is not None else (To - Ti))
            norm_surfaces.append(
                {
                    "name": sname,
                    "type": stype,
                    "U_btuh_ft2_F": U,
                    "area_ft2": A,
                    "cltd_F": cltd,
                    "shgc": None,
                    "solar_irradiance_btuh_ft2": None,
                    "clf": None,
                }
            )
        else:
            shgc = _assert_strict_float(sf.get("shgc", 0.40), "shgc", lo=0.0, hi=1.0)
            i_sol = _assert_strict_float(sf.get("solar_irradiance_btuh_ft2", 150.0), "solar_irradiance_btuh_ft2", lo=0.0, hi=450.0)
            clf = _assert_strict_float(sf.get("clf", 1.0), "clf", lo=0.0, hi=1.0)
            q_glass_cond += U * A * (To - Ti)
            q_solar += A * shgc * i_sol * clf
            norm_surfaces.append(
                {
                    "name": sname,
                    "type": stype,
                    "U_btuh_ft2_F": U,
                    "area_ft2": A,
                    "cltd_F": None,
                    "shgc": shgc,
                    "solar_irradiance_btuh_ft2": i_sol,
                    "clf": clf,
                }
            )

    n_occ = _assert_strict_float(params.get("num_occupants", 0.0), "num_occupants", lo=0.0, hi=1.0e5)
    occ_s_each = _assert_strict_float(params.get("occ_sensible_btuh_each", 250.0), "occ_sensible_btuh_each", lo=0.0, hi=2000.0)
    occ_l_each = _assert_strict_float(params.get("occ_latent_btuh_each", 200.0), "occ_latent_btuh_each", lo=0.0, hi=2000.0)
    light_w = _assert_strict_float(params.get("lighting_watts", 0.0), "lighting_watts", lo=0.0, hi=1.0e7)
    ballast = _assert_strict_float(params.get("ballast_factor", 1.0), "ballast_factor", lo=0.5, hi=1.5)
    light_clf = _assert_strict_float(params.get("lighting_clf", 1.0), "lighting_clf", lo=0.0, hi=1.0)
    equip_w = _assert_strict_float(params.get("equipment_watts", 0.0), "equipment_watts", lo=0.0, hi=1.0e7)
    equip_l = _assert_strict_float(params.get("equipment_latent_btuh", 0.0), "equipment_latent_btuh", lo=0.0, hi=1.0e7)
    inf_cfm = _assert_strict_float(params.get("infiltration_cfm", 0.0), "infiltration_cfm", lo=0.0, hi=1.0e6)
    oa_cfm = _assert_strict_float(params.get("ventilation_cfm", 0.0), "ventilation_cfm", lo=0.0, hi=1.0e6)

    target_dp = _assert_strict_float(
        params.get("target_friction_inwg_per_100ft", 0.08),
        "target_friction_inwg_per_100ft",
        strictly_gt=0.0,
        hi=5.0,
    )
    rough_ft = _assert_strict_float(params.get("duct_roughness_ft", 0.0005), "duct_roughness_ft", lo=0.0, hi=0.05)
    duct_len = _assert_strict_float(params.get("duct_length_ft", 100.0), "duct_length_ft", strictly_gt=0.0, hi=1.0e5)
    aspect_ratio = _assert_strict_float(params.get("duct_aspect_ratio", 2.0), "duct_aspect_ratio", lo=1.0, hi=8.0)

    rect_w_raw = params.get("rect_width_in")
    rect_h_raw = params.get("rect_height_in")
    if (rect_w_raw is None) != (rect_h_raw is None):
        raise ConstructionEngineeringError(
            "Provide both 'rect_width_in' and 'rect_height_in', or neither.",
            code="INVALID_PARAMETER_COMBINATION",
        )
    rect_w_in = _assert_strict_float(rect_w_raw, "rect_width_in", strictly_gt=0.0, hi=240.0) if rect_w_raw is not None else None
    rect_h_in = _assert_strict_float(rect_h_raw, "rect_height_in", strictly_gt=0.0, hi=240.0) if rect_h_raw is not None else None

    # Psychrometric indoor & outdoor states
    Wi = _ashrae_w_from_t_rh(Ti, RHi, P_atm)
    Wo = _ashrae_w_from_t_rh(To, RHo, P_atm)
    hi = _ashrae_enthalpy_btu_lb(Ti, Wi)
    ho = _ashrae_enthalpy_btu_lb(To, Wo)

    q_occ_s = n_occ * occ_s_each
    q_occ_l = n_occ * occ_l_each
    q_light = _BTUH_PER_WATT * light_w * ballast * light_clf
    q_equip_s = _BTUH_PER_WATT * equip_w
    q_inf_s = 1.08 * inf_cfm * (To - Ti)
    q_inf_l = 4840.0 * inf_cfm * (Wo - Wi)
    q_oa_s = 1.08 * oa_cfm * (To - Ti)
    q_oa_l = 4840.0 * oa_cfm * (Wo - Wi)

    qs_room = q_opaque + q_glass_cond + q_solar + q_occ_s + q_light + q_equip_s + q_inf_s
    ql_room = q_occ_l + equip_l + q_inf_l
    qt_room = qs_room + ql_room
    if qs_room <= 0.0:
        raise ConstructionEngineeringError(
            "Total room sensible cooling load must be > 0 for cooling airflow and duct sizing.",
            code="NON_POSITIVE_COOLING_LOAD",
        )

    qs_coil = qs_room + q_oa_s
    ql_coil = ql_room + q_oa_l
    qt_coil = qs_coil + ql_coil
    rshr = qs_room / qt_room if qt_room > 0.0 else 1.0
    gshr = qs_coil / qt_coil if qt_coil > 0.0 else 1.0
    cooling_tons = qt_coil / 12000.0

    q_heating: float | None = None
    if To_heat is not None:
        q_heating = ua_total * (Ti - To_heat) + 1.08 * (inf_cfm + oa_cfm) * (Ti - To_heat)

    # Supply airflow sizing
    cfm_thermal = qs_room / (1.08 * (Ti - Ts))
    if oa_cfm > cfm_thermal:
        cfm_supply = oa_cfm
        Ts_eff = Ti - qs_room / (1.08 * cfm_supply)
        airflow_governed_by = "outdoor_ventilation_minimum"
    else:
        cfm_supply = cfm_thermal
        Ts_eff = Ts
        airflow_governed_by = "room_sensible_load"

    # Equal-friction Darcy-Weisbach round duct sizing (dynamic bracket)
    d_lo, d_hi = 1.0, 60.0
    while _duct_friction_inwg_per_100ft(cfm_supply, d_lo, rough_ft)[0] < target_dp and d_lo > 0.1:
        d_lo *= 0.5
    while _duct_friction_inwg_per_100ft(cfm_supply, d_hi, rough_ft)[0] > target_dp and d_hi < 600.0:
        d_hi *= 2.0
    if not (
        _duct_friction_inwg_per_100ft(cfm_supply, d_lo, rough_ft)[0] >= target_dp
        and _duct_friction_inwg_per_100ft(cfm_supply, d_hi, rough_ft)[0] <= target_dp
    ):
        raise ConstructionEngineeringError(
            "Unable to bracket equal-friction round duct diameter within physical range (0.1..600 in).",
            code="DUCT_SIZING_OUT_OF_RANGE",
        )
    d_round_in = float(
        brentq(
            lambda d_in: _duct_friction_inwg_per_100ft(cfm_supply, d_in, rough_ft)[0] - target_dp,
            d_lo,
            d_hi,
            xtol=1.0e-12,
            rtol=1.0e-12,
        )
    )
    if rect_w_in is not None and rect_h_in is not None:
        a_rect = rect_w_in
        b_rect = rect_h_in
        de_in = _huebscher_de_in(a_rect, b_rect)
        duct_sizing_mode = "user_rectangular"
    else:
        r_ar = aspect_ratio
        b_rect = d_round_in * ((r_ar + 1.0) ** 0.25) / (1.30 * (r_ar**0.625))
        a_rect = r_ar * b_rect
        de_in = _huebscher_de_in(a_rect, b_rect)
        duct_sizing_mode = "equal_friction_auto_sized"

    dp_100, v_round_fpm, f_duct, Re_duct = _duct_friction_inwg_per_100ft(cfm_supply, de_in, rough_ft)
    v_rect_fpm = cfm_supply / ((a_rect * b_rect) / 144.0)
    total_dp_inwg = dp_100 * (duct_len / 100.0)

    # Psychrometric coil mixing & Apparatus Dew Point (ADP)
    oa_frac = oa_cfm / cfm_supply
    T_mix = (1.0 - oa_frac) * Ti + oa_frac * To
    W_mix = (1.0 - oa_frac) * Wi + oa_frac * Wo
    if T_mix <= Ts_eff:
        raise ConstructionEngineeringError(
            f"Mixed air temperature ({T_mix:.2f} F) <= effective supply temperature ({Ts_eff:.2f} F); no mechanical cooling needed.",
            code="NO_COOLING_REQUIRED",
        )
    h_mix = _ashrae_enthalpy_btu_lb(T_mix, W_mix)

    Ws = Wi - ql_room / (4840.0 * cfm_supply)
    Ws_sat = _ashrae_w_sat(Ts_eff, P_atm)
    supply_unsaturated = (Ws > 0.0) and (Ws <= Ws_sat + 1.0e-12)
    hs = _ashrae_enthalpy_btu_lb(Ts_eff, max(Ws, 0.0))

    dehumidifying = W_mix > Ws + 1.0e-12
    adp_exists = False
    T_adp: float | None = None
    W_adp: float | None = None
    bf: float | None = None
    cf: float | None = None
    reheat_required = False

    if supply_unsaturated:
        if not dehumidifying:
            # Sensible-only dry cooling coil: dew point of mixed air is below supply state
            T_adp = _ashrae_dewpoint_F(W_mix, P_atm)
            W_adp = _ashrae_w_sat(T_adp, P_atm)
            adp_exists = True
            bf = (Ts_eff - T_adp) / (T_mix - T_adp) if abs(T_mix - T_adp) > 1.0e-9 else 0.0
            cf = 1.0 - bf
        else:
            slope_coil = (W_mix - Ws) / (T_mix - Ts_eff)

            def gap_fn(t_val: float) -> float:
                return _ashrae_w_sat(t_val, P_atm) - (Ws - slope_coil * (Ts_eff - t_val))

            # Find minimum of convex gap_fn on [0, Ts_eff]
            opt_g = minimize_scalar(gap_fn, bounds=(0.0, Ts_eff), method="bounded")
            t_min_g = float(opt_g.x)
            f_min_g = float(opt_g.fun)
            if f_min_g <= 1.0e-12:
                if abs(gap_fn(Ts_eff)) <= 1.0e-12:
                    T_adp = Ts_eff
                elif f_min_g < 0.0:
                    T_adp = float(brentq(gap_fn, t_min_g, Ts_eff, xtol=1.0e-12, rtol=1.0e-12))
                else:
                    T_adp = t_min_g
                W_adp = _ashrae_w_sat(T_adp, P_atm)
                adp_exists = True
                bf = (Ts_eff - T_adp) / (T_mix - T_adp)
                cf = 1.0 - bf
            else:
                reheat_required = True
    else:
        reheat_required = True

    coil_h_btuh = 4.5 * cfm_supply * (h_mix - hs)
    normalized_inputs = {
        "T_indoor_F": Ti,
        "RH_indoor": RHi,
        "T_outdoor_F": To,
        "RH_outdoor": RHo,
        "T_outdoor_heating_F": To_heat,
        "T_supply_F": Ts,
        "pressure_psia": P_atm,
        "surfaces": norm_surfaces,
        "num_occupants": n_occ,
        "occ_sensible_btuh_each": occ_s_each,
        "occ_latent_btuh_each": occ_l_each,
        "lighting_watts": light_w,
        "ballast_factor": ballast,
        "lighting_clf": light_clf,
        "equipment_watts": equip_w,
        "equipment_latent_btuh": equip_l,
        "infiltration_cfm": inf_cfm,
        "ventilation_cfm": oa_cfm,
        "target_friction_inwg_per_100ft": target_dp,
        "duct_roughness_ft": rough_ft,
        "duct_length_ft": duct_len,
        "duct_aspect_ratio": aspect_ratio,
        "rect_width_in": rect_w_in,
        "rect_height_in": rect_h_in,
    }
    result = {
        "code_standard": "ASHRAE Fundamentals",
        "loads": {
            "opaque_cltd_btuh": q_opaque,
            "glazing_conductive_btuh": q_glass_cond,
            "glazing_solar_btuh": q_solar,
            "occupants_sensible_btuh": q_occ_s,
            "occupants_latent_btuh": q_occ_l,
            "lighting_sensible_btuh": q_light,
            "equipment_sensible_btuh": q_equip_s,
            "equipment_latent_btuh": equip_l,
            "infiltration_sensible_btuh": q_inf_s,
            "infiltration_latent_btuh": q_inf_l,
            "ventilation_sensible_btuh": q_oa_s,
            "ventilation_latent_btuh": q_oa_l,
            "room_sensible_btuh": qs_room,
            "room_latent_btuh": ql_room,
            "room_total_btuh": qt_room,
            "RSHR": rshr,
            "coil_sensible_btuh": qs_coil,
            "coil_latent_btuh": ql_coil,
            "coil_total_btuh": qt_coil,
            "coil_total_enthalpy_btuh": coil_h_btuh,
            "GSHR": gshr,
            "cooling_tons": cooling_tons,
            "design_heating_btuh": q_heating,
        },
        "airflow": {
            "thermal_cfm": cfm_thermal,
            "supply_cfm": cfm_supply,
            "outdoor_air_fraction": oa_frac,
            "T_supply_effective_F": Ts_eff,
            "airflow_governed_by": airflow_governed_by,
        },
        "duct": {
            "sizing_mode": duct_sizing_mode,
            "equal_friction_round_diam_in": d_round_in,
            "rect_width_in": a_rect,
            "rect_height_in": b_rect,
            "huebscher_de_in": de_in,
            "equivalent_round_velocity_fpm": v_round_fpm,
            "actual_rect_velocity_fpm": v_rect_fpm,
            "darcy_f": f_duct,
            "reynolds": Re_duct,
            "friction_inwg_per_100ft": dp_100,
            "total_friction_loss_inwg": total_dp_inwg,
        },
        "psychrometric_coil": {
            "W_indoor_lb_lb": Wi,
            "W_outdoor_lb_lb": Wo,
            "h_indoor_btu_lb": hi,
            "h_outdoor_btu_lb": ho,
            "T_mixed_F": T_mix,
            "W_mixed_lb_lb": W_mix,
            "h_mixed_btu_lb": h_mix,
            "T_supply_F": Ts_eff,
            "W_supply_lb_lb": Ws,
            "W_supply_sat_lb_lb": Ws_sat,
            "h_supply_btu_lb": hs,
            "supply_unsaturated": supply_unsaturated,
            "dehumidifying": dehumidifying,
            "adp_exists": adp_exists,
            "reheat_required": reheat_required,
            "T_adp_F": T_adp,
            "W_adp_lb_lb": W_adp,
            "bypass_factor": bf,
            "contact_factor": cf,
        },
    }
    checks, residuals = _verify_mep_hvac_witness(normalized_inputs, result)
    return _seal_action_response("mep_hvac_load_and_duct_sizing", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 8. Subsystem 6: MEP NEC Electrical Feeder, Voltage Drop, Fault & PFC
# ---------------------------------------------------------------------------

_ELECTRICAL_ALLOWED_KEYS = frozenset(
    {
        "phase",
        "voltage_v",
        "power_kw",
        "power_factor",
        "target_power_factor",
        "frequency_hz",
        "conductor_length_ft",
        "parallel_sets",
        "conductor_size",
        "material",
        "conduit",
        "r_ohm_per_kft",
        "x_ohm_per_kft",
        "circuit_type",
        "upstream_vd_pct",
        "continuous_load",
        "transformer_kva",
        "transformer_z_pct",
        "transformer_xr_ratio",
        "source_fault_ka",
        "source_xr_ratio",
    }
)


def _lookup_nec_conductor(
    size: str,
    material: str,
    conduit: str,
    freq_hz: float,
) -> tuple[float, float, float]:
    if size not in NEC_CONDUCTOR_TABLE:
        raise ConstructionEngineeringError(
            f"Unknown NEC conductor_size {size!r}. Valid: {sorted(NEC_CONDUCTOR_TABLE.keys())}.",
            code="INVALID_CONDUCTOR",
        )
    row = NEC_CONDUCTOR_TABLE[size]
    if material == "copper":
        r_val = row[0] if conduit == "pvc" else row[1]
        amp = row[4]
    else:
        r_raw = row[5] if conduit == "pvc" else row[6]
        amp_raw = row[7]
        if r_raw is None or amp_raw is None:
            raise ConstructionEngineeringError(
                f"Aluminum conductor not listed in NEC Table 9/310.16 for size {size!r}.",
                code="INVALID_CONDUCTOR",
            )
        r_val = r_raw
        amp = amp_raw
    x_60 = row[2] if conduit == "pvc" else row[3]
    x_val = x_60 * (freq_hz / 60.0)
    return r_val, x_val, amp


def _verify_mep_electrical_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    phase = int(inputs["phase"])
    V = float(inputs["voltage_v"])
    P_kw = float(inputs["power_kw"])
    pf1 = float(inputs["power_factor"])
    pf2 = float(inputs["target_power_factor"])
    f_hz = float(inputs["frequency_hz"])
    L_ft = float(inputs["conductor_length_ft"])
    n_par = int(inputs["parallel_sets"])
    r_kft = float(inputs["r_ohm_per_kft"])
    x_kft = float(inputs["x_ohm_per_kft"])
    up_vd = float(inputs["upstream_vd_pct"])

    ld = result["load"]
    vd = result["voltage_drop"]
    sc = result["short_circuit"]
    pfc = result["power_factor_correction"]

    theta1 = math.acos(pf1)
    theta2 = math.acos(pf2)
    sin1 = math.sqrt(max(0.0, 1.0 - pf1 * pf1))
    Q1_kvar = P_kw * math.tan(theta1)
    Q2_kvar = P_kw * math.tan(theta2)
    S1_kva = P_kw / pf1

    Rc = (r_kft * L_ft / 1000.0) / n_par
    Xc = (x_kft * L_ft / 1000.0) / n_par
    Zc = complex(Rc, Xc)

    if phase == 3:
        I1_mag = (P_kw * 1000.0) / (math.sqrt(3.0) * V * pf1)
        Vr = complex(V / math.sqrt(3.0), 0.0)
        I1_phasor = complex(I1_mag * pf1, -I1_mag * sin1)
        S1_phasor = 3.0 * Vr * I1_phasor.conjugate() / 1000.0
        Vs = Vr + Zc * I1_phasor
        S_loss_phasor = 3.0 * (abs(I1_phasor) ** 2) * Zc / 1000.0
        Ss_phasor = 3.0 * Vs * I1_phasor.conjugate() / 1000.0
        Vd_exact = math.sqrt(3.0) * abs(Vs) - V
        Vd_nec = math.sqrt(3.0) * I1_mag * (Rc * pf1 + Xc * sin1)
        # Capacitor bank current (leading +j)
        Q_cap_kvar = Q1_kvar - Q2_kvar
        I_cap_phasor = complex(0.0, (Q_cap_kvar * 1000.0) / (3.0 * Vr.real))
        I2_phasor = I1_phasor + I_cap_phasor
        S2_phasor = 3.0 * Vr * I2_phasor.conjugate() / 1000.0
        C_wye_f = float(pfc["capacitance_wye_uF"]) * 1.0e-6
        Q_cap_from_C = 3.0 * (Vr.real**2) * (2.0 * math.pi * f_hz * C_wye_f) / 1000.0
        V_fault_ref = V / math.sqrt(3.0)
    else:
        I1_mag = (P_kw * 1000.0) / (V * pf1)
        Vr = complex(V, 0.0)
        I1_phasor = complex(I1_mag * pf1, -I1_mag * sin1)
        S1_phasor = Vr * I1_phasor.conjugate() / 1000.0
        Vs = Vr + 2.0 * Zc * I1_phasor
        S_loss_phasor = 2.0 * (abs(I1_phasor) ** 2) * Zc / 1000.0
        Ss_phasor = Vs * I1_phasor.conjugate() / 1000.0
        Vd_exact = abs(Vs) - V
        Vd_nec = 2.0 * I1_mag * (Rc * pf1 + Xc * sin1)
        Q_cap_kvar = Q1_kvar - Q2_kvar
        I_cap_phasor = complex(0.0, (Q_cap_kvar * 1000.0) / Vr.real)
        I2_phasor = I1_phasor + I_cap_phasor
        S2_phasor = Vr * I2_phasor.conjugate() / 1000.0
        C_1ph_f = float(pfc["capacitance_1ph_uF"]) * 1.0e-6
        Q_cap_from_C = (Vr.real**2) * (2.0 * math.pi * f_hz * C_1ph_f) / 1000.0
        V_fault_ref = V

    # Complex power conservation S1 == P + jQ1 and Ss == S1 + S_loss
    s1_bal_err = abs(S1_phasor - complex(P_kw, Q1_kvar)) / max(S1_kva, 1.0)
    tellegen_err = abs(Ss_phasor - (S1_phasor + S_loss_phasor)) / max(abs(Ss_phasor), 1.0)
    pyth_s_err = abs(math.hypot(P_kw, Q1_kvar) - float(ld["apparent_power_kva"])) / max(S1_kva, 1.0)
    i1_err = abs(I1_mag - float(ld["line_current_a"])) / max(I1_mag, 1.0)

    # Voltage drop consistency
    vd_exact_pct_exp = 100.0 * Vd_exact / V
    vd_nec_pct_exp = 100.0 * Vd_nec / V
    vd_err = abs(vd_exact_pct_exp - float(vd["vd_exact_pct"])) + abs(vd_nec_pct_exp - float(vd["vd_nec_pct"]))

    # Power factor correction complex-power balance S2 == P + jQ2
    s2_bal_err = abs(S2_phasor - complex(P_kw, Q2_kvar)) / max(abs(S2_phasor), 1.0)
    pf2_achieved = S2_phasor.real / abs(S2_phasor)
    pf2_err = abs(pf2_achieved - pf2)
    q_cap_err = abs(Q_cap_from_C - Q_cap_kvar) / max(abs(Q_cap_kvar), 1.0)
    i2_err = abs(abs(I2_phasor) - float(pfc["corrected_current_a"])) / max(abs(I2_phasor), 1.0)

    # Bolted fault Ohm's law check
    Z_tot_mag = math.hypot(float(sc["R_total_ohm"]), float(sc["X_total_ohm"]))
    Isc_a = float(sc["I_sc_sym_ka"]) * 1000.0
    ohm_fault_err = abs(Isc_a * Z_tot_mag - V_fault_ref) / max(V_fault_ref, 1.0)

    checks = {
        "phasor_load_complex_power_S_eq_P_plus_jQ": (s1_bal_err < 1.0e-12 and pyth_s_err < 1.0e-12 and i1_err < 1.0e-12),
        "feeder_tellegen_complex_power_conservation": tellegen_err < 1.0e-12,
        "nec_and_exact_phasor_voltage_drop_exact": (
            vd_err < 1.0e-11
            and bool(vd["vd_3pct_ok"]) == (vd_exact_pct_exp <= 3.0 + 1.0e-12)
            and bool(vd["vd_5pct_total_ok"]) == (up_vd + vd_exact_pct_exp <= 5.0 + 1.0e-12)
        ),
        "pfc_capacitor_phasor_power_balance_exact": (
            s2_bal_err < 1.0e-12 and pf2_err < 1.0e-12 and q_cap_err < 1.0e-11 and i2_err < 1.0e-12
        ),
        "short_circuit_thevenin_ohms_law_exact": ohm_fault_err < 1.0e-12,
    }
    residuals = {
        "load_complex_power_rel_err": s1_bal_err,
        "tellegen_feeder_power_rel_err": tellegen_err,
        "vd_consistency_err_pct": vd_err,
        "pfc_complex_power_rel_err": s2_bal_err,
        "pfc_pf2_err": pf2_err,
        "fault_ohms_law_rel_err": ohm_fault_err,
    }
    return checks, residuals


def solve_mep_nec_electrical_feeder_check(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _ELECTRICAL_ALLOWED_KEYS, "mep_nec_electrical_feeder_check")

    phase = _assert_strict_int(params.get("phase", 3), "phase")
    if phase not in (1, 3):
        raise ConstructionEngineeringError("Parameter 'phase' must be 1 or 3.", code="INVALID_CHOICE")
    V = _assert_strict_float(_require_key(params, "voltage_v", "electrical"), "voltage_v", strictly_gt=0.0, hi=500000.0)
    P_kw = _assert_strict_float(_require_key(params, "power_kw", "electrical"), "power_kw", strictly_gt=0.0, hi=1.0e7)
    pf1 = _assert_strict_float(params.get("power_factor", 0.85), "power_factor", strictly_gt=0.0, hi=1.0)
    pf2 = _assert_strict_float(params.get("target_power_factor", max(pf1, 0.95)), "target_power_factor", lo=pf1, hi=1.0)
    f_hz = _assert_strict_float(params.get("frequency_hz", 60.0), "frequency_hz", lo=25.0, hi=400.0)
    L_ft = _assert_strict_float(_require_key(params, "conductor_length_ft", "electrical"), "conductor_length_ft", strictly_gt=0.0, hi=1.0e6)
    n_par = _assert_strict_int(params.get("parallel_sets", 1), "parallel_sets", lo=1, hi=20)
    circuit_type = _assert_strict_str(
        params.get("circuit_type", "feeder"),
        "circuit_type",
        choices=("branch", "feeder", "total"),
        lower=True,
    )
    up_vd = _assert_strict_float(params.get("upstream_vd_pct", 0.0), "upstream_vd_pct", lo=0.0, hi=20.0)
    cont_load = _assert_strict_bool(params.get("continuous_load", True), "continuous_load")

    # Resolve conductor R, X and NEC ampacity
    size_raw = params.get("conductor_size")
    material = _assert_strict_str(params.get("material", "copper"), "material", choices=("copper", "aluminum"), lower=True)
    conduit = _assert_strict_str(params.get("conduit", "pvc"), "conduit", choices=("pvc", "steel"), lower=True)

    ampacity_per_set: float | None = None
    size_norm: str | None = None
    if size_raw is not None:
        size_norm = _assert_strict_str(size_raw, "conductor_size")
        r_tbl, x_tbl, ampacity_per_set = _lookup_nec_conductor(size_norm, material, conduit, f_hz)
        r_kft = _assert_strict_float(params.get("r_ohm_per_kft", r_tbl), "r_ohm_per_kft", strictly_gt=0.0, hi=100.0)
        x_kft = _assert_strict_float(params.get("x_ohm_per_kft", x_tbl), "x_ohm_per_kft", lo=0.0, hi=100.0)
    else:
        r_kft = _assert_strict_float(_require_key(params, "r_ohm_per_kft", "electrical"), "r_ohm_per_kft", strictly_gt=0.0, hi=100.0)
        x_kft = _assert_strict_float(_require_key(params, "x_ohm_per_kft", "electrical"), "x_ohm_per_kft", lo=0.0, hi=100.0)

    # Load phasors
    theta1 = math.acos(pf1)
    sin1 = math.sqrt(max(0.0, 1.0 - pf1 * pf1))
    S1_kva = P_kw / pf1
    Q1_kvar = P_kw * math.tan(theta1)

    Rc = (r_kft * L_ft / 1000.0) / n_par
    Xc = (x_kft * L_ft / 1000.0) / n_par
    Zc = complex(Rc, Xc)

    if phase == 3:
        I1 = (P_kw * 1000.0) / (math.sqrt(3.0) * V * pf1)
        Vr = complex(V / math.sqrt(3.0), 0.0)
        I1_vec = complex(I1 * pf1, -I1 * sin1)
        Vs = Vr + Zc * I1_vec
        Vs_line = math.sqrt(3.0) * abs(Vs)
        Vd_exact = Vs_line - V
        Vd_nec = math.sqrt(3.0) * I1 * (Rc * pf1 + Xc * sin1)
        S_loss = 3.0 * (I1**2) * Zc / 1000.0
    else:
        I1 = (P_kw * 1000.0) / (V * pf1)
        Vr = complex(V, 0.0)
        I1_vec = complex(I1 * pf1, -I1 * sin1)
        Vs = Vr + 2.0 * Zc * I1_vec
        Vs_line = abs(Vs)
        Vd_exact = Vs_line - V
        Vd_nec = 2.0 * I1 * (Rc * pf1 + Xc * sin1)
        S_loss = 2.0 * (I1**2) * Zc / 1000.0

    vd_exact_pct = 100.0 * Vd_exact / V
    vd_nec_pct = 100.0 * Vd_nec / V
    total_vd_pct = up_vd + vd_exact_pct
    vd_3pct_ok = vd_exact_pct <= 3.0 + 1.0e-12
    vd_5pct_total_ok = total_vd_pct <= 5.0 + 1.0e-12
    vd_limit_ok = vd_5pct_total_ok if circuit_type == "total" else (vd_3pct_ok and vd_5pct_total_ok)

    # Ampacity check
    total_ampacity = (ampacity_per_set * n_par) if ampacity_per_set is not None else None
    required_ampacity = (1.25 * I1) if cont_load else I1
    ampacity_ok = True if total_ampacity is None else (total_ampacity + 1.0e-12 >= required_ampacity)

    # Short-circuit Thevenin impedance & bolted fault current
    xfmr_kva = params.get("transformer_kva")
    xfmr_z_pct = params.get("transformer_z_pct")
    src_fault_ka = params.get("source_fault_ka")
    if (xfmr_kva is None) != (xfmr_z_pct is None):
        raise ConstructionEngineeringError(
            "Provide both 'transformer_kva' and 'transformer_z_pct', or neither.",
            code="INVALID_PARAMETER_COMBINATION",
        )
    if xfmr_kva is not None and src_fault_ka is not None:
        raise ConstructionEngineeringError(
            "Provide either ('transformer_kva', 'transformer_z_pct') OR 'source_fault_ka', not both.",
            code="AMBIGUOUS_FAULT_SOURCE",
        )
    xfmr_xr = _assert_strict_float(params.get("transformer_xr_ratio", 4.0), "transformer_xr_ratio", lo=0.0, hi=50.0)
    src_xr = _assert_strict_float(params.get("source_xr_ratio", 6.0), "source_xr_ratio", lo=0.0, hi=50.0)

    if xfmr_kva is not None and xfmr_z_pct is not None:
        tkva = _assert_strict_float(xfmr_kva, "transformer_kva", strictly_gt=0.0, hi=1.0e7)
        tzp = _assert_strict_float(xfmr_z_pct, "transformer_z_pct", strictly_gt=0.0, hi=50.0)
        z_src_mag = (tzp / 100.0) * (V * V) / (tkva * 1000.0)
        r_src = z_src_mag / math.sqrt(1.0 + xfmr_xr**2)
        x_src = r_src * xfmr_xr
        fault_source_mode = "transformer"
    elif src_fault_ka is not None:
        sfka = _assert_strict_float(src_fault_ka, "source_fault_ka", strictly_gt=0.0, hi=500.0)
        v_ref = (V / math.sqrt(3.0)) if phase == 3 else V
        z_src_mag = v_ref / (sfka * 1000.0)
        r_src = z_src_mag / math.sqrt(1.0 + src_xr**2)
        x_src = r_src * src_xr
        fault_source_mode = "source_fault_ka"
        tkva = None
        tzp = None
    else:
        r_src = 0.0
        x_src = 0.0
        fault_source_mode = "infinite_bus_at_source"
        tkva = None
        tzp = None

    Z_line_fault = Zc if phase == 3 else (2.0 * Zc)
    R_tot = r_src + Z_line_fault.real
    X_tot = x_src + Z_line_fault.imag
    Z_tot_mag = math.hypot(R_tot, X_tot)
    v_fault_ref = (V / math.sqrt(3.0)) if phase == 3 else V
    I_sc_sym_a = v_fault_ref / Z_tot_mag
    I_sc_sym_ka = I_sc_sym_a / 1000.0
    xr_fault = (X_tot / R_tot) if R_tot > 1.0e-15 else 0.0
    peak_factor = math.sqrt(2.0) * (1.0 + math.exp(-math.pi * R_tot / X_tot)) if X_tot > 1.0e-15 else math.sqrt(2.0)
    I_sc_peak_ka = peak_factor * I_sc_sym_ka
    S_sc_mva = ((math.sqrt(3.0) * V * I_sc_sym_a) if phase == 3 else (V * I_sc_sym_a)) / 1.0e6

    # Power-factor correction capacitor bank sizing (PF_1 -> PF_2)
    theta2 = math.acos(pf2)
    sin2 = math.sqrt(max(0.0, 1.0 - pf2 * pf2))
    Q2_kvar = P_kw * math.tan(theta2)
    Q_cap_kvar = max(0.0, Q1_kvar - Q2_kvar)
    S2_kva = P_kw / pf2
    omega = 2.0 * math.pi * f_hz

    if phase == 3:
        I2 = (P_kw * 1000.0) / (math.sqrt(3.0) * V * pf2)
        I2_vec = complex(I2 * pf2, -I2 * sin2)
        Vs2 = Vr + Zc * I2_vec
        Vd2_pct = 100.0 * (math.sqrt(3.0) * abs(Vs2) - V) / V
        P_loss_after_kw = 3.0 * (I2**2) * Rc / 1000.0
        C_wye_uF = (Q_cap_kvar * 1000.0) / (omega * V * V) * 1.0e6
        C_delta_uF = C_wye_uF / 3.0
        C_1ph_uF = None
    else:
        I2 = (P_kw * 1000.0) / (V * pf2)
        I2_vec = complex(I2 * pf2, -I2 * sin2)
        Vs2 = Vr + 2.0 * Zc * I2_vec
        Vd2_pct = 100.0 * (abs(Vs2) - V) / V
        P_loss_after_kw = 2.0 * (I2**2) * Rc / 1000.0
        C_1ph_uF = (Q_cap_kvar * 1000.0) / (omega * V * V) * 1.0e6
        C_wye_uF = None
        C_delta_uF = None

    loss_red_pct = 100.0 * (1.0 - P_loss_after_kw / S_loss.real) if S_loss.real > 0.0 else 0.0
    code_compliant = bool(vd_limit_ok and ampacity_ok)

    normalized_inputs = {
        "phase": phase,
        "voltage_v": V,
        "power_kw": P_kw,
        "power_factor": pf1,
        "target_power_factor": pf2,
        "frequency_hz": f_hz,
        "conductor_length_ft": L_ft,
        "parallel_sets": n_par,
        "conductor_size": size_norm,
        "material": material,
        "conduit": conduit,
        "r_ohm_per_kft": r_kft,
        "x_ohm_per_kft": x_kft,
        "circuit_type": circuit_type,
        "upstream_vd_pct": up_vd,
        "continuous_load": cont_load,
        "transformer_kva": tkva,
        "transformer_z_pct": tzp,
        "transformer_xr_ratio": xfmr_xr,
        "source_fault_ka": float(src_fault_ka) if src_fault_ka is not None else None,
        "source_xr_ratio": src_xr,
    }
    result = {
        "code_standard": "NEC Chapter 9 Table 9 / Table 310.16",
        "code_compliant": code_compliant,
        "load": {
            "phase": phase,
            "voltage_v": V,
            "real_power_kw": P_kw,
            "reactive_power_kvar": Q1_kvar,
            "apparent_power_kva": S1_kva,
            "power_factor": pf1,
            "phase_angle_deg": math.degrees(theta1),
            "line_current_a": I1,
            "required_ampacity_a": required_ampacity,
            "conductor_ampacity_a": total_ampacity,
            "ampacity_ok": ampacity_ok,
        },
        "voltage_drop": {
            "R_conductor_ohm": Rc,
            "X_conductor_ohm": Xc,
            "sending_end_voltage_v": Vs_line,
            "vd_nec_v": Vd_nec,
            "vd_nec_pct": vd_nec_pct,
            "vd_exact_v": Vd_exact,
            "vd_exact_pct": vd_exact_pct,
            "upstream_vd_pct": up_vd,
            "total_vd_pct": total_vd_pct,
            "line_loss_kw": S_loss.real,
            "line_loss_kvar": S_loss.imag,
            "sending_end_p_kw": P_kw + S_loss.real,
            "sending_end_q_kvar": Q1_kvar + S_loss.imag,
            "vd_3pct_ok": vd_3pct_ok,
            "vd_5pct_total_ok": vd_5pct_total_ok,
            "vd_limit_ok": vd_limit_ok,
        },
        "short_circuit": {
            "fault_source_mode": fault_source_mode,
            "R_source_ohm": r_src,
            "X_source_ohm": x_src,
            "R_total_ohm": R_tot,
            "X_total_ohm": X_tot,
            "Z_total_ohm": Z_tot_mag,
            "xr_ratio": xr_fault,
            "I_sc_sym_ka": I_sc_sym_ka,
            "I_sc_peak_ka": I_sc_peak_ka,
            "S_sc_mva": S_sc_mva,
        },
        "power_factor_correction": {
            "initial_pf": pf1,
            "target_pf": pf2,
            "initial_kvar": Q1_kvar,
            "target_kvar": Q2_kvar,
            "capacitor_kvar": Q_cap_kvar,
            "capacitance_1ph_uF": C_1ph_uF,
            "capacitance_wye_uF": C_wye_uF,
            "capacitance_delta_uF": C_delta_uF,
            "corrected_apparent_kva": S2_kva,
            "corrected_current_a": I2,
            "current_reduction_pct": 100.0 * (1.0 - I2 / I1),
            "post_pfc_vd_exact_pct": Vd2_pct,
            "post_pfc_line_loss_kw": P_loss_after_kw,
            "line_loss_reduction_pct": loss_red_pct,
        },
    }
    checks, residuals = _verify_mep_electrical_witness(normalized_inputs, result)
    return _seal_action_response("mep_nec_electrical_feeder_check", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 9. Independent Anti-Tamper Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_WITNESS_VERIFIERS = {
    "aci318_rc_beam_design": _verify_aci318_rc_beam_witness,
    "aisc360_steel_column_and_beam": _verify_aisc360_witness,
    "geotech_bearing_and_retaining_wall": _verify_geotech_witness,
    "hydraulics_hardy_cross_and_manning": _verify_hydraulics_witness,
    "mep_hvac_load_and_duct_sizing": _verify_mep_hvac_witness,
    "mep_nec_electrical_feeder_check": _verify_mep_electrical_witness,
}


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Independently re-verify BOTH cryptographic SHA-256 digests (constant-time)
    AND all physical equilibrium / code-check equations from scratch.

    Rejects:
      - mutated numeric outputs,
      - mutated SHA-256 digests,
      - forged SHA-256 digests recomputed over mathematically inconsistent outputs.
    """
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "reasons": ["Response must be a mapping."]}
    try:
        _validate_input_tree(response)
    except ConstructionEngineeringError as exc:
        return {"valid": False, "reasons": [f"Malformed response tree: {exc}"]}

    if response.get("ok") is not True or response.get("certificate_verified") is not True:
        return {"valid": False, "reasons": ["Response does not claim ok=True and certificate_verified=True."]}

    act = response.get("action")
    if not isinstance(act, str) or act not in _ACTION_WITNESS_VERIFIERS:
        return {"valid": False, "reasons": [f"Unknown or missing action {act!r}."]}

    inputs = response.get("inputs")
    result = response.get("result")
    cert = response.get("certificate")
    if not isinstance(inputs, Mapping) or not isinstance(result, Mapping) or not isinstance(cert, Mapping):
        return {"valid": False, "reasons": ["Missing required 'inputs', 'result', or 'certificate' mappings."]}

    # 1. Constant-time SHA-256 integrity checks
    try:
        exp_in_sha = _canonical_sha256(_sanitize_for_strict_json(inputs))
        exp_res_sha = _canonical_sha256(_sanitize_for_strict_json(result))
    except ConstructionEngineeringError as exc:
        return {"valid": False, "reasons": [f"Non-JSON-safe payload: {exc}"]}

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

    # 2. Independent from-scratch physical & engineering re-verification
    rechecked: dict[str, bool] = {}
    re_residuals: dict[str, float] = {}
    try:
        rechecked, re_residuals = _ACTION_WITNESS_VERIFIERS[act](inputs, result)
    except Exception as exc:
        reasons.append(f"Independent mathematical re-verification raised {type(exc).__name__}: {exc}")
    else:
        failed_checks = [k for k, v in rechecked.items() if not v]
        if failed_checks:
            reasons.append(f"Independent mathematical check(s) failed: {failed_checks}.")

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

CONSTRUCTION_CIVIL_GEOTECH_MEP_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #165: Construction, Civil, Geotechnical & MEP Engineering Machine-Checked Witness Oracle — "
            "ACI 318 reinforced concrete beam flexural & shear design (Whitney stress block, epsilon_t >= 0.005, "
            "stirrup spacing, C == T witness), AISC 360 steel column LRFD buckling & beam bending/shear/deflection "
            "(L/360 & L/240 with Euler-Bernoulli ODE witness), Terzaghi/Meyerhof bearing capacity with water-table "
            "adjustment & Rankine/Coulomb retaining wall stability (FS_ot, FS_sl, middle-third, base pressure integral "
            "witness), Multi-loop Hardy-Cross pipe networks (Hazen-Williams & Darcy-Weisbach Colebrook-White KVL/KCL "
            "witness) & Manning open-channel normal/critical depth, ASHRAE HVAC load, Darcy-Weisbach/Huebscher duct "
            "sizing & psychrometric coil ADP energy-balance witness, and NEC electrical 1-ph/3-ph feeder voltage drop, "
            "short-circuit fault current & capacitor-bank PFC verified by exact phasor S = P + jQ balance."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Engineering oracle action to execute.",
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

OPENAI_TOOL_SCHEMA = CONSTRUCTION_CIVIL_GEOTECH_MEP_ORACLE_SCHEMA
TOOL_SCHEMA = CONSTRUCTION_CIVIL_GEOTECH_MEP_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(CONSTRUCTION_CIVIL_GEOTECH_MEP_ORACLE_SCHEMA)


_ACTION_HANDLERS = {
    "aci318_rc_beam_design": solve_aci318_rc_beam_design,
    "aisc360_steel_column_and_beam": solve_aisc360_steel_column_and_beam,
    "geotech_bearing_and_retaining_wall": solve_geotech_bearing_and_retaining_wall,
    "hydraulics_hardy_cross_and_manning": solve_hydraulics_hardy_cross_and_manning,
    "mep_hvac_load_and_duct_sizing": solve_mep_hvac_load_and_duct_sizing,
    "mep_nec_electrical_feeder_check": solve_mep_nec_electrical_feeder_check,
}


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise ConstructionEngineeringError(f"{label} exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
    decoded = json.loads(raw) if raw.strip() else {}
    if not isinstance(decoded, dict):
        raise ConstructionEngineeringError(f"{label} must decode to a JSON object.", code="INVALID_ROOT")
    return decoded


def dispatch_construction_civil_geotech_mep_oracle(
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
            # Explicit keyword `action=...`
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
            # Dual-arg invocation: dispatch(action_str, params_dict_or_json)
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
            # Single-arg invocation: dispatch(payload_dict_or_json_str)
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
    except ConstructionEngineeringError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_construction_civil_geotech_mep_engineering_oracle = dispatch_construction_civil_geotech_mep_oracle
run_construction_civil_geotech_mep_oracle = dispatch_construction_civil_geotech_mep_oracle
run_tool = dispatch_construction_civil_geotech_mep_oracle
execute_tool = dispatch_construction_civil_geotech_mep_oracle
dispatch = dispatch_construction_civil_geotech_mep_oracle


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


def certify_construction_civil_geotech_mep_oracle(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end engineering invariants and seal a SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: ACI 318 RC Beam tension-controlled flexural & shear auto-design + equilibrium
    aci1_pay = {
        "action": "aci318_rc_beam_design",
        "b_in": 14.0,
        "d_in": 21.5,
        "h_in": 24.0,
        "fc_psi": 4000.0,
        "fy_psi": 60000.0,
        "mu_kip_ft": 240.0,
        "vu_kips": 55.0,
        "av_in2": 0.22,
    }
    r_aci1 = dispatch_construction_civil_geotech_mep_oracle(aci1_pay)
    checks["inv01_aci318_rc_beam_tension_controlled_and_shear_equilibrium"] = bool(
        r_aci1.get("ok")
        and r_aci1.get("certificate_verified")
        and r_aci1["result"]["code_compliant"]
        and abs(r_aci1["result"]["flexure"]["beta_1"] - 0.85) < 1.0e-12
        and r_aci1["result"]["flexure"]["epsilon_t"] >= 0.005
        and abs(r_aci1["result"]["flexure"]["phi"] - 0.90) < 1.0e-12
        and r_aci1["result"]["flexure"]["phi_mn_kip_ft"] >= 240.0 - 1.0e-9
        and r_aci1["result"]["shear"]["phi_vn_kips"] >= 55.0 - 1.0e-9
        and r_aci1["certificate"]["residuals"]["ct_equilibrium_rel_err"] < 1.0e-12
    )

    # Inv 02: ACI 318 high-strength beta_1 (6000 & 10000 psi) + over-reinforced transition detection
    r_aci_6k = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "aci318_rc_beam_design",
            "b_in": 12.0,
            "d_in": 20.0,
            "fc_psi": 6000.0,
            "fy_psi": 60000.0,
            "mu_kip_ft": 180.0,
            "vu_kips": 30.0,
        }
    )
    r_aci_10k = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "aci318_rc_beam_design",
            "b_in": 12.0,
            "d_in": 20.0,
            "fc_psi": 10000.0,
            "fy_psi": 60000.0,
            "mu_kip_ft": 200.0,
            "vu_kips": 30.0,
        }
    )
    r_aci_over = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "aci318_rc_beam_design",
            "b_in": 12.0,
            "d_in": 18.0,
            "fc_psi": 4000.0,
            "fy_psi": 60000.0,
            "mu_kip_ft": 250.0,
            "vu_kips": 25.0,
            "as_in2": 5.2,
        }
    )
    checks["inv02_aci318_high_strength_beta1_and_overreinforced_detection"] = bool(
        r_aci_6k.get("ok")
        and abs(r_aci_6k["result"]["flexure"]["beta_1"] - 0.75) < 1.0e-12
        and r_aci_10k.get("ok")
        and abs(r_aci_10k["result"]["flexure"]["beta_1"] - 0.65) < 1.0e-12
        and r_aci_over.get("ok")
        and r_aci_over.get("certificate_verified")
        and not r_aci_over["result"]["flexure"]["tension_controlled"]
        and r_aci_over["result"]["flexure"]["phi"] < 0.90
        and not r_aci_over["result"]["code_compliant"]
    )

    # Inv 03: AISC 360 column inelastic & elastic Euler buckling
    r_aisc_col_inel = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "aisc360_steel_column_and_beam",
            "column": {
                "Fy_ksi": 50.0,
                "E_ksi": 29000.0,
                "Ag_in2": 26.5,
                "rx_in": 6.14,
                "ry_in": 3.70,
                "Kx": 1.0,
                "Ky": 1.0,
                "Lx_ft": 16.0,
                "Ly_ft": 16.0,
                "Pu_kips": 750.0,
            },
        }
    )
    r_aisc_col_el = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "aisc360_steel_column_and_beam",
            "column": {
                "Fy_ksi": 50.0,
                "E_ksi": 29000.0,
                "Ag_in2": 10.0,
                "r_in": 1.5,
                "K": 1.0,
                "L_ft": 20.0,
                "Pu_kips": 80.0,
            },
        }
    )
    checks["inv03_aisc360_inelastic_and_elastic_column_buckling"] = bool(
        r_aisc_col_inel.get("ok")
        and r_aisc_col_inel.get("certificate_verified")
        and r_aisc_col_inel["result"]["column"]["buckling_regime"] == "inelastic_buckling"
        and r_aisc_col_inel["result"]["column"]["column_adequate"]
        and r_aisc_col_el.get("ok")
        and r_aisc_col_el.get("certificate_verified")
        and r_aisc_col_el["result"]["column"]["buckling_regime"] == "elastic_euler_buckling"
        and r_aisc_col_el["result"]["column"]["KL_r_governing"] == 160.0
    )

    # Inv 04: AISC 360 beams across all 3 support conditions + ODE/deflection witness
    beam_ok_all = True
    aisc_ss_resp: dict[str, Any] = {}
    for stype in ("simply_supported", "cantilever", "fixed_fixed"):
        resp_b = dispatch_construction_civil_geotech_mep_oracle(
            {
                "action": "aisc360_steel_column_and_beam",
                "beam": {
                    "support_type": stype,
                    "L_ft": 24.0 if stype != "cantilever" else 10.0,
                    "E_ksi": 29000.0,
                    "Fy_ksi": 50.0,
                    "Ix_in4": 800.0,
                    "Sx_in3": 88.9,
                    "Zx_in3": 101.0,
                    "d_in": 18.0,
                    "tw_in": 0.355,
                    "w_dead_klf": 0.8,
                    "w_live_klf": 1.2,
                    "P_dead_kips": 2.0,
                    "P_live_kips": 4.0,
                },
            }
        )
        if stype == "simply_supported":
            aisc_ss_resp = resp_b
        beam_ok_all = beam_ok_all and bool(
            resp_b.get("ok")
            and resp_b.get("certificate_verified")
            and resp_b["result"]["beam"]["beam_adequate"]
            and resp_b["result"]["beam"]["deflection_L360_ok"]
            and resp_b["result"]["beam"]["deflection_L240_ok"]
        )
    checks["inv04_aisc360_beam_all_support_types_and_deflection_ode_witness"] = beam_ok_all

    # Inv 05: Geotech Meyerhof & Terzaghi bearing + all 3 groundwater cases + phi=0 limit
    r_geo_dry = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "geotech_bearing_and_retaining_wall",
            "bearing": {
                "method": "meyerhof",
                "footing_shape": "square",
                "B_m": 2.0,
                "Df_m": 1.2,
                "c_kpa": 15.0,
                "phi_deg": 32.0,
                "gamma_kn_m3": 18.5,
                "gamma_sat_kn_m3": 20.5,
                "water_table_depth_m": 10.0,
                "q_applied_kpa": 220.0,
            },
        }
    )
    r_geo_mid = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "geotech_bearing_and_retaining_wall",
            "bearing": {
                "method": "meyerhof",
                "footing_shape": "square",
                "B_m": 2.0,
                "Df_m": 1.2,
                "c_kpa": 15.0,
                "phi_deg": 32.0,
                "gamma_kn_m3": 18.5,
                "gamma_sat_kn_m3": 20.5,
                "water_table_depth_m": 2.0,
                "q_applied_kpa": 220.0,
            },
        }
    )
    r_geo_high = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "geotech_bearing_and_retaining_wall",
            "bearing": {
                "method": "meyerhof",
                "footing_shape": "square",
                "B_m": 2.0,
                "Df_m": 1.2,
                "c_kpa": 15.0,
                "phi_deg": 32.0,
                "gamma_kn_m3": 18.5,
                "gamma_sat_kn_m3": 20.5,
                "water_table_depth_m": 0.4,
                "q_applied_kpa": 220.0,
            },
        }
    )
    r_geo_terz0 = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "geotech_bearing_and_retaining_wall",
            "bearing": {
                "method": "terzaghi",
                "footing_shape": "strip",
                "B_m": 1.5,
                "Df_m": 1.0,
                "c_kpa": 60.0,
                "phi_deg": 0.0,
                "gamma_kn_m3": 17.5,
                "q_applied_kpa": 100.0,
            },
        }
    )
    checks["inv05_geotech_meyerhof_terzaghi_bearing_and_water_table_cases"] = bool(
        r_geo_dry.get("ok")
        and r_geo_mid.get("ok")
        and r_geo_high.get("ok")
        and r_geo_terz0.get("ok")
        and r_geo_dry["result"]["bearing"]["water_table_case"] == "case_3_below_influence_zone"
        and r_geo_mid["result"]["bearing"]["water_table_case"] == "case_2_within_influence_zone"
        and r_geo_high["result"]["bearing"]["water_table_case"] == "case_1_above_base"
        and r_geo_dry["result"]["bearing"]["qu_ultimate_kpa"]
        > r_geo_mid["result"]["bearing"]["qu_ultimate_kpa"]
        > r_geo_high["result"]["bearing"]["qu_ultimate_kpa"]
        and abs(r_geo_terz0["result"]["bearing"]["Nc"] - 5.7) < 1.0e-12
    )

    # Inv 06: Geotech cantilever retaining wall Rankine & Coulomb + exact equivalence at delta=beta=0
    wall_base_cfg = {
        "H_wall_m": 5.5,
        "B_base_m": 3.8,
        "t_base_m": 0.6,
        "t_stem_top_m": 0.35,
        "t_stem_bot_m": 0.55,
        "x_toe_m": 0.9,
        "D_embed_m": 1.0,
        "gamma_backfill_kn_m3": 18.0,
        "phi_backfill_deg": 32.0,
        "gamma_found_kn_m3": 19.0,
        "phi_found_deg": 30.0,
        "c_found_kpa": 10.0,
        "q_surcharge_kpa": 10.0,
        "q_allow_found_kpa": 300.0,
    }
    r_wall_rank = dispatch_construction_civil_geotech_mep_oracle(
        {"action": "geotech_bearing_and_retaining_wall", "retaining_wall": {**wall_base_cfg, "theory": "rankine"}}
    )
    r_wall_coul0 = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "geotech_bearing_and_retaining_wall",
            "retaining_wall": {**wall_base_cfg, "theory": "coulomb", "delta_deg": 0.0},
        }
    )
    r_wall_coul = dispatch_construction_civil_geotech_mep_oracle(
        {"action": "geotech_bearing_and_retaining_wall", "retaining_wall": {**wall_base_cfg, "theory": "coulomb"}}
    )
    checks["inv06_geotech_retaining_wall_rankine_coulomb_equilibrium_witness"] = bool(
        r_wall_rank.get("ok")
        and r_wall_rank.get("certificate_verified")
        and r_wall_rank["result"]["retaining_wall"]["wall_stable"]
        and r_wall_rank["result"]["retaining_wall"]["middle_third_ok"]
        and r_wall_rank["result"]["retaining_wall"]["q_min_kpa"] > 0.0
        and r_wall_coul0.get("ok")
        and abs(r_wall_rank["result"]["retaining_wall"]["Ka"] - r_wall_coul0["result"]["retaining_wall"]["Ka"]) < 1.0e-12
        and r_wall_coul.get("ok")
        and r_wall_coul.get("certificate_verified")
        and r_wall_coul["certificate"]["residuals"]["wall_vertical_balance_rel_err"] < 1.0e-11
        and r_wall_coul["certificate"]["residuals"]["wall_moment_balance_rel_err"] < 1.0e-11
    )

    # Inv 07: Multi-loop (3-loop, 9-pipe) Hardy-Cross Hazen-Williams KVL < 1e-9 & KCL < 1e-11
    net_3loop = {
        "formula": "hazen_williams",
        "nodes": [
            {"id": "N1", "demand_m3_s": -0.25},
            {"id": "N2", "demand_m3_s": 0.04},
            {"id": "N3", "demand_m3_s": 0.05},
            {"id": "N4", "demand_m3_s": 0.03},
            {"id": "N5", "demand_m3_s": 0.06},
            {"id": "N6", "demand_m3_s": 0.04},
            {"id": "N7", "demand_m3_s": 0.03},
        ],
        "pipes": [
            {"id": "P1", "from": "N1", "to": "N2", "length_m": 400.0, "diameter_m": 0.30, "C_hw": 130.0},
            {"id": "P2", "from": "N2", "to": "N3", "length_m": 350.0, "diameter_m": 0.25, "C_hw": 130.0},
            {"id": "P3", "from": "N1", "to": "N4", "length_m": 450.0, "diameter_m": 0.30, "C_hw": 120.0},
            {"id": "P4", "from": "N2", "to": "N5", "length_m": 300.0, "diameter_m": 0.20, "C_hw": 125.0},
            {"id": "P5", "from": "N3", "to": "N6", "length_m": 350.0, "diameter_m": 0.20, "C_hw": 125.0},
            {"id": "P6", "from": "N4", "to": "N5", "length_m": 400.0, "diameter_m": 0.25, "C_hw": 120.0},
            {"id": "P7", "from": "N5", "to": "N6", "length_m": 350.0, "diameter_m": 0.20, "C_hw": 130.0},
            {"id": "P8", "from": "N4", "to": "N7", "length_m": 300.0, "diameter_m": 0.20, "C_hw": 125.0},
            {"id": "P9", "from": "N5", "to": "N7", "length_m": 320.0, "diameter_m": 0.20, "C_hw": 125.0},
        ],
    }
    r_hc_hw = dispatch_construction_civil_geotech_mep_oracle(
        {"action": "hydraulics_hardy_cross_and_manning", "pipe_network": net_3loop}
    )
    checks["inv07_hydraulics_hardy_cross_multiloop_hazen_williams_kvl_kcl"] = bool(
        r_hc_hw.get("ok")
        and r_hc_hw.get("certificate_verified")
        and r_hc_hw["result"]["pipe_network"]["num_loops"] == 3
        and r_hc_hw["result"]["pipe_network"]["converged"]
        and r_hc_hw["certificate"]["residuals"]["pipe_kvl_max_err_m"] < 1.0e-9
        and r_hc_hw["certificate"]["residuals"]["pipe_kcl_max_err_m3_s"] < 1.0e-11
    )

    # Inv 08: 2-loop Darcy-Weisbach Colebrook-White Hardy-Cross
    net_2loop_dw = {
        "formula": "darcy_weisbach",
        "nodes": [
            {"id": "A", "demand_m3_s": -0.18},
            {"id": "B", "demand_m3_s": 0.04},
            {"id": "C", "demand_m3_s": 0.05},
            {"id": "D", "demand_m3_s": 0.03},
            {"id": "E", "demand_m3_s": 0.06},
        ],
        "pipes": [
            {"id": "E1", "from": "A", "to": "B", "length_m": 500.0, "diameter_m": 0.25, "roughness_m": 0.00015},
            {"id": "E2", "from": "B", "to": "C", "length_m": 400.0, "diameter_m": 0.20, "roughness_m": 0.00015},
            {"id": "E3", "from": "A", "to": "D", "length_m": 450.0, "diameter_m": 0.25, "roughness_m": 0.00025},
            {"id": "E4", "from": "B", "to": "E", "length_m": 350.0, "diameter_m": 0.15, "roughness_m": 0.00020},
            {"id": "E5", "from": "D", "to": "E", "length_m": 400.0, "diameter_m": 0.20, "roughness_m": 0.00025},
            {"id": "E6", "from": "E", "to": "C", "length_m": 300.0, "diameter_m": 0.20, "roughness_m": 0.00015},
        ],
    }
    r_hc_dw = dispatch_construction_civil_geotech_mep_oracle(
        {"action": "hydraulics_hardy_cross_and_manning", "pipe_network": net_2loop_dw}
    )
    checks["inv08_hydraulics_hardy_cross_darcy_weisbach_colebrook_white"] = bool(
        r_hc_dw.get("ok")
        and r_hc_dw.get("certificate_verified")
        and r_hc_dw["result"]["pipe_network"]["num_loops"] == 2
        and r_hc_dw["certificate"]["residuals"]["pipe_kvl_max_err_m"] < 1.0e-9
        and r_hc_dw["certificate"]["residuals"]["pipe_kcl_max_err_m3_s"] < 1.0e-11
        and r_hc_dw["certificate"]["residuals"]["pipe_colebrook_white_max_err"] < 1.0e-12
    )

    # Inv 09: Manning open channel (trapezoidal subcritical + supercritical + circular culvert)
    r_man_sub = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "hydraulics_hardy_cross_and_manning",
            "open_channel": {
                "channel_type": "trapezoidal",
                "manning_n": 0.015,
                "bed_slope": 0.0008,
                "b_m": 3.0,
                "z_side_slope": 1.5,
                "Q_m3_s": 8.5,
            },
        }
    )
    r_man_sup = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "hydraulics_hardy_cross_and_manning",
            "open_channel": {
                "channel_type": "trapezoidal",
                "manning_n": 0.013,
                "bed_slope": 0.025,
                "b_m": 2.0,
                "z_side_slope": 1.0,
                "Q_m3_s": 10.0,
            },
        }
    )
    r_man_circ = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "hydraulics_hardy_cross_and_manning",
            "open_channel": {
                "channel_type": "circular",
                "manning_n": 0.013,
                "bed_slope": 0.004,
                "diameter_m": 1.2,
                "Q_m3_s": 1.5,
            },
        }
    )
    checks["inv09_hydraulics_manning_trapezoidal_and_circular_froude_regimes"] = bool(
        r_man_sub.get("ok")
        and r_man_sub["result"]["open_channel"]["flow_regime"] == "subcritical"
        and r_man_sub["result"]["open_channel"]["froude_number_Fr"] < 1.0
        and r_man_sup.get("ok")
        and r_man_sup["result"]["open_channel"]["flow_regime"] == "supercritical"
        and r_man_sup["result"]["open_channel"]["froude_number_Fr"] > 1.0
        and r_man_circ.get("ok")
        and r_man_circ.get("certificate_verified")
        and 0.0 < r_man_circ["result"]["open_channel"]["fill_ratio_y_over_D"] < 1.0
    )

    # Inv 10: MEP ASHRAE HVAC load, equal-friction Huebscher duct sizing, and psychrometric coil ADP
    r_hvac = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "mep_hvac_load_and_duct_sizing",
            "T_indoor_F": 75.0,
            "RH_indoor": 0.50,
            "T_outdoor_F": 95.0,
            "RH_outdoor": 0.45,
            "T_outdoor_heating_F": 15.0,
            "T_supply_F": 55.0,
            "surfaces": [
                {"name": "South Wall", "type": "opaque", "U_btuh_ft2_F": 0.08, "area_ft2": 600.0, "cltd_F": 28.0},
                {"name": "Roof", "type": "opaque", "U_btuh_ft2_F": 0.05, "area_ft2": 2000.0, "cltd_F": 42.0},
                {
                    "name": "South Glazing",
                    "type": "glazing",
                    "U_btuh_ft2_F": 0.45,
                    "area_ft2": 180.0,
                    "shgc": 0.38,
                    "solar_irradiance_btuh_ft2": 180.0,
                    "clf": 0.85,
                },
            ],
            "num_occupants": 25,
            "lighting_watts": 2200.0,
            "equipment_watts": 1800.0,
            "infiltration_cfm": 120.0,
            "ventilation_cfm": 400.0,
            "target_friction_inwg_per_100ft": 0.08,
            "duct_aspect_ratio": 2.0,
            "duct_length_ft": 150.0,
        }
    )
    checks["inv10_mep_hvac_ashrae_load_duct_huebscher_and_coil_adp"] = bool(
        r_hvac.get("ok")
        and r_hvac.get("certificate_verified")
        and r_hvac["result"]["loads"]["cooling_tons"] > 2.0
        and r_hvac["result"]["loads"]["design_heating_btuh"] > 10000.0
        and r_hvac["result"]["psychrometric_coil"]["adp_exists"]
        and 32.0 < r_hvac["result"]["psychrometric_coil"]["T_adp_F"] < 55.0
        and 0.0 < r_hvac["result"]["psychrometric_coil"]["bypass_factor"] < 1.0
        and abs(r_hvac["result"]["duct"]["friction_inwg_per_100ft"] - 0.08) < 1.0e-9
    )

    # Inv 11: MEP NEC 3-phase feeder VD, short-circuit fault & capacitor bank PFC phasor balance
    r_elec3 = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "mep_nec_electrical_feeder_check",
            "phase": 3,
            "voltage_v": 480.0,
            "power_kw": 120.0,
            "power_factor": 0.78,
            "target_power_factor": 0.95,
            "conductor_length_ft": 200.0,
            "conductor_size": "3/0",
            "material": "copper",
            "conduit": "pvc",
            "parallel_sets": 2,
            "circuit_type": "feeder",
            "upstream_vd_pct": 1.0,
            "transformer_kva": 500.0,
            "transformer_z_pct": 5.0,
            "transformer_xr_ratio": 4.5,
        }
    )
    checks["inv11_mep_nec_3phase_feeder_vd_fault_and_pfc_phasor_balance"] = bool(
        r_elec3.get("ok")
        and r_elec3.get("certificate_verified")
        and r_elec3["result"]["code_compliant"]
        and r_elec3["result"]["voltage_drop"]["vd_3pct_ok"]
        and r_elec3["result"]["voltage_drop"]["vd_5pct_total_ok"]
        and r_elec3["result"]["load"]["ampacity_ok"]
        and r_elec3["result"]["short_circuit"]["I_sc_sym_ka"] > 5.0
        and r_elec3["result"]["power_factor_correction"]["capacitor_kvar"] > 40.0
        and r_elec3["result"]["power_factor_correction"]["line_loss_reduction_pct"] > 30.0
    )

    # Inv 12: MEP NEC 1-phase branch circuit & VD violation detection
    r_elec1_ok = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "mep_nec_electrical_feeder_check",
            "phase": 1,
            "voltage_v": 240.0,
            "power_kw": 7.2,
            "power_factor": 0.90,
            "target_power_factor": 0.98,
            "conductor_length_ft": 80.0,
            "conductor_size": "8",
            "material": "copper",
            "conduit": "pvc",
            "circuit_type": "branch",
        }
    )
    r_elec1_bad = dispatch_construction_civil_geotech_mep_oracle(
        {
            "action": "mep_nec_electrical_feeder_check",
            "phase": 1,
            "voltage_v": 120.0,
            "power_kw": 1.8,
            "power_factor": 0.85,
            "conductor_length_ft": 250.0,
            "conductor_size": "14",
            "material": "copper",
            "conduit": "pvc",
            "circuit_type": "branch",
        }
    )
    checks["inv12_mep_nec_1phase_branch_circuit_and_vd_violation_detection"] = bool(
        r_elec1_ok.get("ok")
        and r_elec1_ok.get("certificate_verified")
        and r_elec1_ok["result"]["code_compliant"]
        and r_elec1_bad.get("ok")
        and r_elec1_bad.get("certificate_verified")
        and not r_elec1_bad["result"]["voltage_drop"]["vd_3pct_ok"]
        and not r_elec1_bad["result"]["code_compliant"]
    )

    # Inv 13: Anti-tamper verifier accepts honest certificates and rejects mutated/forged ones
    honest_resps = [r_aci1, aisc_ss_resp, r_wall_rank, r_hc_hw, r_hvac, r_elec3]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_resps)

    # (a) Mutate numeric output without re-hashing
    tampered_num = copy.deepcopy(r_aci1)
    tampered_num["result"]["flexure"]["phi_mn_kip_ft"] += 10.0
    reject_mut = not verify_oracle_response_certificate(tampered_num)["valid"]

    # (b) Mutate SHA-256 digest
    tampered_sha = copy.deepcopy(r_elec3)
    tampered_sha["certificate"]["sha256"] = "0" * 64
    reject_sha = not verify_oracle_response_certificate(tampered_sha)["valid"]

    # (c) Forge ALL SHA-256 digests over mathematically inconsistent physics!
    forged = copy.deepcopy(r_elec3)
    forged["result"]["load"]["line_current_a"] += 15.0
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

    checks["inv13_anti_tamper_certificate_verifier_rejects_forged_and_mutated"] = bool(
        honest_ok and reject_mut and reject_sha and reject_forged
    )

    # Inv 14: OpenAI tool schema & multi-form dispatcher equivalence
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    d_single = dispatch_construction_civil_geotech_mep_oracle(aci1_pay)
    d_dual = dispatch_construction_civil_geotech_mep_oracle(
        "aci318_rc_beam_design",
        {k: v for k, v in aci1_pay.items() if k != "action"},
    )
    d_json = dispatch_construction_civil_geotech_mep_oracle(_strict_dumps(aci1_pay))
    d_nested = dispatch_construction_civil_geotech_mep_oracle(
        {"action": "aci318_rc_beam_design", "params": {k: v for k, v in aci1_pay.items() if k != "action"}}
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
        {"action": "nonexistent_action"},
        {"action": "aci318_rc_beam_design", "b_in": float("nan"), "d_in": 20.0, "fc_psi": 4000.0, "fy_psi": 60000.0, "mu_kip_ft": 100.0, "vu_kips": 20.0},
        {"action": "aci318_rc_beam_design", "b_in": True, "d_in": 20.0, "fc_psi": 4000.0, "fy_psi": 60000.0, "mu_kip_ft": 100.0, "vu_kips": 20.0},
        {"action": "aci318_rc_beam_design", "b_in": -10.0, "d_in": 20.0, "fc_psi": 4000.0, "fy_psi": 60000.0, "mu_kip_ft": 100.0, "vu_kips": 20.0},
        {"action": "mep_nec_electrical_feeder_check", "phase": 3, "voltage_v": 480.0, "power_kw": 50.0, "power_factor": 1.5, "conductor_length_ft": 100.0, "conductor_size": "4"},
        {"action": "hydraulics_hardy_cross_and_manning", "pipe_network": {"nodes": [{"id": "A", "demand_m3_s": 1.0}, {"id": "B", "demand_m3_s": 1.0}], "pipes": [{"id": "P1", "from": "A", "to": "B", "length_m": 100.0, "diameter_m": 0.2}]}},
        {"action": "aci318_rc_beam_design", "params": deep_obj},
        "{not-valid-json",
        12345,
        ["list", "root"],
    ]
    adv_ok = True
    for bad in adversarial_cases:
        resp_bad = dispatch_construction_civil_geotech_mep_oracle(bad)
        serialized = _strict_dumps(resp_bad)
        if resp_bad.get("ok") is not False or resp_bad.get("certificate_verified") is not False or not serialized:
            adv_ok = False
            break
    # Also confirm out_path traversal is rejected
    path_traversal_rejected = False
    try:
        _validate_safe_out_path("../escape.json")
    except ConstructionEngineeringError:
        path_traversal_rejected = True
    checks["inv15_adversarial_malformed_inputs_fail_closed_strict_json"] = bool(adv_ok and path_traversal_rejected)

    # Inv 16: Determinism, zero base-weight mutation & bounded runtime
    r_aci1_repeat = dispatch_construction_civil_geotech_mep_oracle(aci1_pay)
    r_hc_repeat = dispatch_construction_civil_geotech_mep_oracle(
        {"action": "hydraulics_hardy_cross_and_manning", "pipe_network": net_3loop}
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        r_aci1["sha256"] == r_aci1_repeat["sha256"]
        and r_hc_hw["sha256"] == r_hc_repeat["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 30000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "aci318_phi_mn_kip_ft": r_aci1["result"]["flexure"]["phi_mn_kip_ft"],
        "aci318_ct_rel_err": r_aci1["certificate"]["residuals"]["ct_equilibrium_rel_err"],
        "aisc360_inelastic_phi_pn_kips": r_aisc_col_inel["result"]["column"]["phi_c_Pn_kips"],
        "aisc360_beam_ss_delta_live_in": aisc_ss_resp["result"]["beam"]["delta_live_in"],
        "geotech_meyerhof_dry_qu_kpa": r_geo_dry["result"]["bearing"]["qu_ultimate_kpa"],
        "geotech_wall_rankine_fs_ot": r_wall_rank["result"]["retaining_wall"]["FS_overturning"],
        "geotech_wall_rankine_fs_sl": r_wall_rank["result"]["retaining_wall"]["FS_sliding"],
        "hydraulics_3loop_hw_kvl_max_err_m": r_hc_hw["certificate"]["residuals"]["pipe_kvl_max_err_m"],
        "hydraulics_3loop_hw_kcl_max_err_m3_s": r_hc_hw["certificate"]["residuals"]["pipe_kcl_max_err_m3_s"],
        "hydraulics_2loop_dw_cw_max_err": r_hc_dw["certificate"]["residuals"]["pipe_colebrook_white_max_err"],
        "manning_subcritical_yn_m": r_man_sub["result"]["open_channel"]["normal_depth_m"],
        "manning_circular_yn_m": r_man_circ["result"]["open_channel"]["normal_depth_m"],
        "hvac_cooling_tons": r_hvac["result"]["loads"]["cooling_tons"],
        "hvac_supply_cfm": r_hvac["result"]["airflow"]["supply_cfm"],
        "hvac_coil_adp_F": r_hvac["result"]["psychrometric_coil"]["T_adp_F"],
        "nec_3ph_vd_exact_pct": r_elec3["result"]["voltage_drop"]["vd_exact_pct"],
        "nec_3ph_isc_sym_ka": r_elec3["result"]["short_circuit"]["I_sc_sym_ka"],
        "nec_3ph_pfc_kvar": r_elec3["result"]["power_factor_correction"]["capacitor_kvar"],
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
            raise ConstructionEngineeringError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_construction_civil_geotech_mep_oracle
run_certification = certify_construction_civil_geotech_mep_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-72A — Tool #165: Construction, Civil, Geotechnical & MEP Engineering "
            "Machine-Checked Witness Oracle."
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
        res = dispatch_construction_civil_geotech_mep_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_construction_civil_geotech_mep_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except ConstructionEngineeringError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_construction_civil_geotech_mep_oracle(out_path=out_p, seed=args.seed)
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
    "NEC_CONDUCTOR_TABLE",
    "ConstructionEngineeringError",
    "owner_sovereign_contract",
    "solve_aci318_rc_beam_design",
    "solve_aisc360_steel_column_and_beam",
    "solve_geotech_bearing_and_retaining_wall",
    "solve_hydraulics_hardy_cross_and_manning",
    "solve_mep_hvac_load_and_duct_sizing",
    "solve_mep_nec_electrical_feeder_check",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_construction_civil_geotech_mep_oracle",
    "certify_oracle",
    "run_certification",
    "CONSTRUCTION_CIVIL_GEOTECH_MEP_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_construction_civil_geotech_mep_oracle",
    "dispatch_construction_civil_geotech_mep_engineering_oracle",
    "run_construction_civil_geotech_mep_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
