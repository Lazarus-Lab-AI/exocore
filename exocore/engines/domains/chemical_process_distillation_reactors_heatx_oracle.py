#!/usr/bin/env python3
"""Wave-75C — Tool #183: Chemical Process Engineering, Distillation, Reactor Design,
Heat Exchangers & Process Safety Machine-Checked Witness Oracle
(`chemical_process_distillation_reactors_heatx_oracle.py`).

Pure Python Stdlib + NumPy + SciPy ONLY (ZERO eval/exec/compile/__import__/
pickle/marshal/yaml/subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep Deterministic Chemical Process Engineering Subsystems with Independent
Machine-Checked Conservation & Physics Witness Certificates:
  1. `mccabe_thiele_and_fenske_distillation`:
     - Exact binary constant-relative-volatility (alpha > 1) continuous
       distillation column solver: overall & component material balance
       (F == D + B, F*z_F == D*x_D + B*x_B), exact Fenske minimum stages N_min,
       exact arbitrary feed thermal quality q (subcooled q > 1, saturated liquid
       q = 1, two-phase 0 < q < 1, saturated vapor q = 0, superheated q < 0)
       pinch intersection & minimum reflux R_min cross-checked identically
       against exact Underwood root theta in (1, alpha), constant molar overflow
       rectifying & stripping operating lines, optimal feed stage, exact
       stage-by-stage McCabe-Thiele stepping (total/partial condenser & ideal or
       Murphree vapor efficiency E_MV in (0, 1]), and Molokanov (1972) / Eduljee
       (1975) Gilliland shortcut cross-checks.
     - Independent witness verifying overall/component material balances < 1e-12,
       Fenske identity, Underwood vs pinch R_min exact parity < 1e-11, operating-
       line triple intersection, and full stage-by-stage VLE/Murphree + operating-
       line replay < 1e-12.

  2. `reactor_cstr_pfr_and_damkohler`:
     - Exact isothermal & adiabatic chemical reactor design for n-th order
       irreversible, reversible first-order (A <-> B with van 't Hoff K_eq(T)),
       and series-parallel (A -> B -> C, A -> D) reaction networks with optional
       gas-phase volume expansion epsilon: exact CSTR volume V_CSTR, exact PFR
       volume V_PFR (both closed-form analytical & composite Gauss-Legendre
       quadrature parity), Damkohler number Da, equal-volume N-CSTRs-in-series
       convergence to PFR, adiabatic energy balance T(X), and Packed-Bed Reactor
       (PBR) with coupled Ergun pressure drop (dy/dW via DOP853).
     - Independent witness verifying analytical vs independent quadrature parity
       < 1e-11, positive-order Levenspiel inequality V_PFR < V_CSTR, N-CSTR stage
       mass balances, adiabatic T(X) & Arrhenius/van 't Hoff closure, series-
       parallel mass balance & optimal residence time, and PBR Ergun ODE
       independent integration + analytical sqrt(1 - alpha*W) closure.

  3. `heat_exchanger_lmtd_and_ntu`:
     - Exact heat-exchanger thermal rating & sizing across counterflow, parallel-
       flow, 1-shell/2N-tube TEMA E, multi-shell 2-4N TEMA E, crossflow (one
       fluid mixed), and exact Nusselt-Mason (regularized incomplete gamma
       series) crossflow (both fluids unmixed), exact LMTD (with L'Hopital limit
       as dT1 -> dT2), exact Bowman/Kern multi-pass correction factor F (with
       exact R -> 1 limit), Second-Law entropy generation S_gen >= 0, and overall
       heat transfer coefficient 1/U thermal-resistance buildup with Gnielinski
       (1976), Dittus-Boelter (1930), and laminar Nusselt correlations.
     - Independent witness verifying First-Law enthalpy balance
       Q == C_h*(T_hi - T_ho) == C_c*(T_co - T_ci) == U*A*F*LMTD < 1e-10, exact
       LMTD-F == epsilon-NTU equivalence, Second-Law S_gen >= 0, and 1/U &
       Nusselt recomputation.

  4. `pump_npsh_affinity_and_compressible_pipe`:
     - Exact centrifugal pump Affinity Laws (Q ~ N*D^3, H ~ N^2*D^2,
       P ~ rho*N^3*D^5), quadratic pump curve vs system curve (fixed K_sys or
       Colebrook-White Darcy friction) operating-point intersection, hydraulic &
       shaft power, exact NPSH_available vs NPSH_required cavitation margin
       (NPSH_a = (P_s - P_v)/(rho*g) + z_s - h_f), Thoma cavitation number, AND
       adiabatic Fanno & Isothermal compressible gas pipe flow choking length
       (M_lim = 1 for Fanno, M_lim = 1/sqrt(gamma) for Isothermal) and exit Mach
       / state solver.
     - Independent witness verifying exact affinity scaling identities, operating-
       point residual < 1e-10, Colebrook-White & NPSH identities, and independent
       Gauss-Legendre ODE quadrature of the Fanno and Isothermal compressible
       duct differential equations.

  5. `absorption_kremser_and_extraction`:
     - Exact dilute stagewise mass-transfer separations: Kremser-Souders-Brown
       gas absorption & stripping analytical stages N for absorption factor
       A = L/(m*G) (both A != 1 and exact L'Hopital A == 1 limit without
       cancellation), packed-tower HTU/NTU height Z = HTU_OG * NTU_OG, and
       countercurrent immiscible liquid-liquid extraction solute recovery.
     - Independent witness verifying exact stage-by-stage tridiagonal mass-
       balance matrix solve parity < 1e-11, overall solute conservation < 1e-12,
       and independent Gauss-Legendre quadrature of NTU_OG.

  6. `process_safety_api520_and_sil_lopa`:
     - Quantitative process safety engineering: API 520 Part I pressure relief
       valve required orifice area for gas/vapor (critical choked vs subcritical
       via exact r_c = (2/(k+1))^(k/(k-1)) and F_2) and liquid relief (Bernoulli
       + optional API 520 viscosity K_v correlation) with API 526 letter orifice
       sizing, PLUS IEC 61511 LOPA & Safety Instrumented System (SIS) voting
       architectures (1oo1, 1oo2, 2oo2, 2oo3) with beta-factor common-cause
       failure, computing both IEC 61508-6 closed-form & exact reliability-
       integral PFD_avg, RRF = 1/PFD_avg, and SIL 1-4 compliance.
     - Independent witness verifying exact choked/subcritical continuity at
       P_2 == P_cf (< 1e-12), API 520 mass-flux & liquid Bernoulli closure, exact
       IEC 61508 + quadrature reliability parity, RRF-PFD inversion, and LOPA
       mitigated frequency & SIL band consistency.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "chemical_process_distillation_reactors_heatx_oracle"`
  - `TOOL_NUMBER = 183`, `WAVE_TAG = "Wave-75C"`
  - `get_openai_tool_schema()`
  - `dispatch_chemical_process_engineering_oracle(payload)`
  - `verify_oracle_response_certificate(response)`
  - `certify_chemical_process_engineering_oracle(out_path=...)`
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
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import gammainc


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Physical Constants & Security Guards
# ---------------------------------------------------------------------------

TOOL_NAME = "chemical_process_distillation_reactors_heatx_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-75C"
TOOL_NUMBER = 183
SCHEMA_VERSION = "exocore.chemical_process_distillation_reactors_heatx_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.chemical_process_distillation_reactors_heatx_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "chemical_process_distillation_reactors_heatx_cert.json"
DEFAULT_SEED = 202675183

VALID_ACTIONS: tuple[str, ...] = (
    "mccabe_thiele_and_fenske_distillation",
    "reactor_cstr_pfr_and_damkohler",
    "heat_exchanger_lmtd_and_ntu",
    "pump_npsh_affinity_and_compressible_pipe",
    "absorption_kremser_and_extraction",
    "process_safety_api520_and_sil_lopa",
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

# Strict security & compute resource bounds enforced before numerical work
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_DISTILLATION_STAGES = 500
MAX_CSTR_SERIES = 200
MAX_KREMSER_STAGES = 500
MAX_LOPA_IPLS = 64
MAX_SHELL_PASSES = 12

_UNSET = object()

# Authentic CODATA 2018 / SI Physical Constants
R_UNIVERSAL_J_MOLK = 8.31446261815324  # J / (mol * K)
R_UNIVERSAL_J_KMOLK = 8314.46261815324  # J / (kmol * K)
G_STANDARD_MPS2 = 9.80665  # m / s^2
P_ATM_STD_PA = 101_325.0  # Pa

# Standard API 526 Effective Orifice Designations & Areas (mm^2)
API526_ORIFICES_MM2: tuple[tuple[str, float], ...] = (
    ("D", 71.0),
    ("E", 126.0),
    ("F", 198.0),
    ("G", 325.0),
    ("H", 506.0),
    ("J", 830.0),
    ("K", 1186.0),
    ("L", 1841.0),
    ("M", 2323.0),
    ("N", 2800.0),
    ("P", 4116.0),
    ("Q", 7129.0),
    ("R", 10323.0),
    ("T", 16774.0),
)

# Precomputed Gauss-Legendre quadrature nodes & weights on [-1, 1]
_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)


class ChemProcessOracleError(ValueError):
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
            raise ChemProcessOracleError(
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
    raise ChemProcessOracleError(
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
            raise ChemProcessOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise ChemProcessOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, (bool, np.bool_)):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 100):
                raise ChemProcessOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise ChemProcessOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ChemProcessOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ChemProcessOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise ChemProcessOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ChemProcessOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise ChemProcessOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise ChemProcessOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return bool(val)


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ChemProcessOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if lo is not None and iv < lo:
        raise ChemProcessOracleError(f"Parameter '{name}' must be >= {lo}, got {iv}.", code="OUT_OF_RANGE")
    if hi is not None and iv > hi:
        raise ChemProcessOracleError(f"Parameter '{name}' must be <= {hi}, got {iv}.", code="OUT_OF_RANGE")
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
        raise ChemProcessOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise ChemProcessOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise ChemProcessOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise ChemProcessOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise ChemProcessOracleError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise ChemProcessOracleError(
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
        raise ChemProcessOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    if choices is not None and s not in choices:
        raise ChemProcessOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _assert_mapping(val: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(val, Mapping):
        raise ChemProcessOracleError(f"Parameter '{name}' must be a JSON object.", code="INVALID_TYPE")
    return val


def _require_key(d: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in d or d[key] is None:
        raise ChemProcessOracleError(
            f"Missing required parameter '{key}' for {context}.",
            code="MISSING_PARAMETER",
        )
    return d[key]


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ChemProcessOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise ChemProcessOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise ChemProcessOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise ChemProcessOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise ChemProcessOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
    return resolved


def _composite_gl_quad(
    func: Callable[[float], float],
    a: float,
    b: float,
    *,
    panels: int = 8,
    order: int = 32,
) -> float:
    """High-precision deterministic composite Gauss-Legendre quadrature on [a, b]."""
    if a == b:
        return 0.0
    xs, ws = (_GL32_X, _GL32_W) if order == 32 else (_GL16_X, _GL16_W)
    h = (b - a) / panels
    total = 0.0
    for i in range(panels):
        x0 = a + i * h
        x1 = x0 + h
        mid = 0.5 * (x0 + x1)
        half = 0.5 * (x1 - x0)
        sub = 0.0
        for xi, wi in zip(xs, ws):
            val = func(mid + half * float(xi))
            if not math.isfinite(val):
                raise ChemProcessOracleError(
                    "Non-finite integrand encountered during quadrature.",
                    code="SINGULAR_INTEGRAND",
                )
            sub += float(wi) * val
        total += half * sub
    return float(total)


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
        raise ChemProcessOracleError(
            f"Independent chemical-process witness verification failed for {action}: {failed}.",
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
# 3. Subsystem 1: McCabe-Thiele, Fenske, Underwood & Gilliland Distillation
# ---------------------------------------------------------------------------

_DISTILLATION_ALLOWED_KEYS = frozenset(
    {
        "alpha",
        "z_F",
        "x_D",
        "x_B",
        "F_mol_s",
        "q",
        "reflux_ratio",
        "reflux_multiplier",
        "condenser_type",
        "murphree_efficiency_E_MV",
        "max_stages",
    }
)


def _vle_y_from_x(x: float, alpha: float) -> float:
    return (alpha * x) / (1.0 + (alpha - 1.0) * x)


def _vle_x_from_y(y: float, alpha: float) -> float:
    return y / (alpha - (alpha - 1.0) * y)


def _q_line_pinch_intersection(alpha: float, z_F: float, q: float) -> tuple[float, float]:
    """Exact intersection (x_p, y_p) of q-line (1-q)*y + q*x = z_F with VLE curve."""
    if abs(q - 1.0) <= 1.0e-14:
        x_p = z_F
        return x_p, _vle_y_from_x(x_p, alpha)
    if abs(q) <= 1.0e-14:
        y_p = z_F
        return _vle_x_from_y(y_p, alpha), y_p
    a_c = q * (alpha - 1.0)
    b_c = alpha - (q + z_F) * (alpha - 1.0)
    c_c = -z_F
    disc = b_c * b_c - 4.0 * a_c * c_c
    if disc < 0.0:
        raise ChemProcessOracleError("No real q-line equilibrium intersection.", code="PINCH_ERROR")
    sqrt_d = math.sqrt(disc)
    # Unique root in (0, 1) since f(0) = -z_F < 0 and f(1) = alpha*(1 - z_F) > 0
    if b_c >= 0.0:
        x_p = (-2.0 * c_c) / (b_c + sqrt_d)
    else:
        x_p = (-b_c + sqrt_d) / (2.0 * a_c)
    y_p = _vle_y_from_x(x_p, alpha)
    return x_p, y_p


def _underwood_binary_r_min(alpha: float, z_F: float, x_D: float, q: float) -> tuple[float, float]:
    """Exact binary Underwood root theta in (1, alpha) and R_min."""
    def _uw_eq(theta: float) -> float:
        return (alpha * z_F) / (alpha - theta) + (1.0 - z_F) / (1.0 - theta) - (1.0 - q)

    eps = 1.0e-12 * (alpha - 1.0)
    lo = 1.0 + eps
    hi = alpha - eps
    # Refine bracket close to poles if needed
    while _uw_eq(lo) > 0.0 and lo > 1.0 + 1.0e-15:
        lo = 1.0 + 0.1 * (lo - 1.0)
    while _uw_eq(hi) < 0.0 and hi < alpha - 1.0e-15:
        hi = alpha - 0.1 * (alpha - hi)
    theta = float(brentq(_uw_eq, lo, hi, xtol=1.0e-14, rtol=1.0e-14, maxiter=200))
    r_min = (alpha * x_D) / (alpha - theta) + (1.0 - x_D) / (1.0 - theta) - 1.0
    return theta, float(r_min)


def _solve_stage_liquid_x(
    y_out: float,
    alpha: float,
    e_mv: float,
    m_op: float,
    b_op: float,
    x_upper: float,
) -> float:
    """Solve y_out = (1 - E_MV)*(m_op*x + b_op) + E_MV * alpha*x/(1 + (alpha-1)*x) for x."""
    if abs(e_mv - 1.0) <= 1.0e-15:
        return _vle_x_from_y(y_out, alpha)

    def _res(x: float) -> float:
        y_op = m_op * x + b_op
        y_eq = _vle_y_from_x(x, alpha)
        return (1.0 - e_mv) * y_op + e_mv * y_eq - y_out

    hi = min(1.0, max(0.0, x_upper))
    # Ensure upper bracket >= 0
    if _res(hi) < -1.0e-14:
        hi = 1.0
    lo = 0.0
    if _res(lo) > 0.0:
        return 0.0
    return float(brentq(_res, lo, hi, xtol=1.0e-14, rtol=1.0e-14, maxiter=200))


def _feed_thermal_classification(q: float) -> str:
    if abs(q - 1.0) <= 1.0e-12:
        return "saturated_liquid"
    if abs(q) <= 1.0e-12:
        return "saturated_vapor"
    if q > 1.0:
        return "subcooled_liquid"
    if q < 0.0:
        return "superheated_vapor"
    return "two_phase_vapor_liquid"


def _verify_mccabe_thiele_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    alpha = float(inputs["alpha"])
    z_F = float(inputs["z_F"])
    x_D = float(inputs["x_D"])
    x_B = float(inputs["x_B"])
    F = float(inputs["F_mol_s"])
    q = float(inputs["q"])
    R = float(inputs["reflux_ratio"])
    cond_type = str(inputs["condenser_type"])
    e_mv = float(inputs["murphree_efficiency_E_MV"])

    mb = result["material_balance"]
    D = float(mb["D_mol_s"])
    B = float(mb["B_mol_s"])

    overall_mb_rel = abs(F - (D + B)) / max(1.0, F)
    comp_mb_rel = abs(F * z_F - (D * x_D + B * x_B)) / max(1.0e-12, F * z_F)

    # Fenske identity check: alpha^N_min == (x_D/(1-x_D)) / (x_B/(1-x_B))
    fenske = result["fenske_minimum_stages"]
    n_min = float(fenske["N_min_total_stages"])
    sep_factor = (x_D / (1.0 - x_D)) * ((1.0 - x_B) / x_B)
    fenske_rel = abs((alpha ** n_min) - sep_factor) / max(1.0, sep_factor)

    # Independent Underwood vs pinch R_min check
    uw = result["underwood_minimum_reflux"]
    theta_rep = float(uw["underwood_theta"])
    r_min_rep = float(uw["R_min"])
    x_p = float(uw["pinch_x"])
    y_p = float(uw["pinch_y"])

    theta_ind, r_min_uw_ind = _underwood_binary_r_min(alpha, z_F, x_D, q)
    r_min_pinch_ind = (x_D - y_p) / (y_p - x_p)
    qline_res = abs((1.0 - q) * y_p + q * x_p - z_F)
    pinch_vle_res = abs(y_p - _vle_y_from_x(x_p, alpha))
    uw_pinch_rel = abs(r_min_uw_ind - r_min_pinch_ind) / max(1.0, abs(r_min_uw_ind))
    r_min_rep_rel = abs(r_min_rep - r_min_uw_ind) / max(1.0, abs(r_min_uw_ind))
    theta_rel = abs(theta_rep - theta_ind) / max(1.0, abs(theta_ind))

    # Operating line intersection & internal flows check
    op = result["operating_lines"]
    L = float(op["L_rectifying_mol_s"])
    V = float(op["V_rectifying_mol_s"])
    Lp = float(op["L_stripping_mol_s"])
    Vp = float(op["V_stripping_mol_s"])
    x_int = float(op["intersection_x"])
    y_int = float(op["intersection_y"])

    cmo_flow_err = max(
        abs(L - R * D) / max(1.0, F),
        abs(V - (R + 1.0) * D) / max(1.0, F),
        abs(Lp - (L + q * F)) / max(1.0, F),
        abs(Vp - (V - (1.0 - q) * F)) / max(1.0, F),
        abs((Lp - Vp) - B) / max(1.0, F),
    )
    m_rect = R / (R + 1.0)
    b_rect = x_D / (R + 1.0)
    m_strip = Lp / Vp
    b_strip = -(B / Vp) * x_B
    y_rect_int = m_rect * x_int + b_rect
    y_strip_int = m_strip * x_int + b_strip
    op_int_err = max(
        abs(y_rect_int - y_int),
        abs(y_strip_int - y_int),
        abs((1.0 - q) * y_int + q * x_int - z_F),
    )

    # Independent stage-by-stage equilibrium/Murphree + operating-line replay
    mt = result["mccabe_thiele"]
    stages = mt["stages"]
    n_int = int(mt["N_integer_stages"])
    n_exact = float(mt["N_exact_stages"])
    max_vle_err = 0.0
    max_op_err = 0.0
    monotonic_x = True
    prev_x = x_D if cond_type == "total" else 1.0
    if len(stages) != n_int or n_int < 1:
        monotonic_x = False
    for idx, st in enumerate(stages):
        st_num = int(st["stage"])
        sec = str(st["section"])
        y_out = float(st["y_out"])
        x_out = float(st["x_out"])
        y_eq_x = _vle_y_from_x(x_out, alpha)
        if st_num != idx + 1:
            monotonic_x = False
        if idx > 0 and not (x_out < prev_x):
            monotonic_x = False
        # Top boundary check
        if idx == 0:
            max_op_err = max(max_op_err, abs(y_out - x_D))
        else:
            prev_st = stages[idx - 1]
            prev_sec = str(prev_st["section"])
            m_use, b_use = (m_rect, b_rect) if prev_sec == "rectifying" else (m_strip, b_strip)
            y_expected = m_use * float(prev_st["x_out"]) + b_use
            max_op_err = max(max_op_err, abs(y_out - y_expected))
        # Equilibrium or Murphree efficiency check on stage
        is_eq_stage = (cond_type == "partial" and idx == 0) or (idx == len(stages) - 1) or abs(e_mv - 1.0) <= 1.0e-15
        if is_eq_stage:
            max_vle_err = max(max_vle_err, abs(y_out - y_eq_x))
        else:
            m_cur, b_cur = (m_rect, b_rect) if sec == "rectifying" else (m_strip, b_strip)
            y_in_below = m_cur * x_out + b_cur
            y_murphree = y_in_below + e_mv * (y_eq_x - y_in_below)
            max_vle_err = max(max_vle_err, abs(y_out - y_murphree))
        prev_x = x_out

    terminal_x_ok = bool(len(stages) >= 1 and float(stages[-1]["x_out"]) <= x_B + 1.0e-12)
    if len(stages) >= 2:
        terminal_x_ok = terminal_x_ok and bool(float(stages[-2]["x_out"]) > x_B - 1.0e-12)
    # Fractional stage formula verification
    if len(stages) == 1:
        x_prev_term = x_D
    else:
        x_prev_term = float(stages[-2]["x_out"])
    x_last = float(stages[-1]["x_out"])
    denom_frac = x_prev_term - x_last
    n_exact_ind = (n_int - 1) + ((x_prev_term - x_B) / denom_frac if denom_frac > 0.0 else 1.0)
    n_exact_err = abs(n_exact - n_exact_ind)

    # Gilliland shortcut Molokanov & Eduljee check
    gill = result["gilliland_shortcut"]
    xg_ind = (R - r_min_uw_ind) / (R + 1.0)
    yg_mol_ind = 1.0 - math.exp(((1.0 + 54.4 * xg_ind) / (11.0 + 117.2 * xg_ind)) * ((xg_ind - 1.0) / math.sqrt(xg_ind)))
    n_mol_ind = (n_min + yg_mol_ind) / (1.0 - yg_mol_ind)
    yg_edu_ind = 0.75 * (1.0 - (xg_ind ** 0.5668))
    n_edu_ind = (n_min + yg_edu_ind) / (1.0 - yg_edu_ind)
    gill_err = max(
        abs(float(gill["N_molokanov"]) - n_mol_ind) / max(1.0, n_mol_ind),
        abs(float(gill["N_eduljee"]) - n_edu_ind) / max(1.0, n_edu_ind),
    )

    checks = {
        "overall_material_balance": bool(overall_mb_rel < 1.0e-12),
        "component_material_balance": bool(comp_mb_rel < 1.0e-12),
        "fenske_identity": bool(fenske_rel < 1.0e-11),
        "underwood_equals_pinch_r_min": bool(uw_pinch_rel < 1.0e-11 and r_min_rep_rel < 1.0e-11 and theta_rel < 1.0e-11),
        "q_line_vle_pinch_exact": bool(qline_res < 1.0e-12 and pinch_vle_res < 1.0e-12),
        "cmo_and_operating_line_intersection": bool(cmo_flow_err < 1.0e-12 and op_int_err < 1.0e-12),
        "stage_by_stage_replay_exact": bool(
            monotonic_x and terminal_x_ok and max_vle_err < 1.0e-11 and max_op_err < 1.0e-12 and n_exact_err < 1.0e-11
        ),
        "actual_stages_exceed_fenske_min": bool(n_exact > n_min - 1.0e-12),
        "gilliland_shortcut_exact": bool(gill_err < 1.0e-12),
    }
    residuals = {
        "overall_material_balance_rel_err": overall_mb_rel,
        "component_material_balance_rel_err": comp_mb_rel,
        "fenske_identity_rel_err": fenske_rel,
        "underwood_vs_pinch_rel_err": uw_pinch_rel,
        "q_line_pinch_residual": max(qline_res, pinch_vle_res),
        "operating_line_intersection_err": max(cmo_flow_err, op_int_err),
        "stage_replay_vle_max_err": max_vle_err,
        "stage_replay_op_max_err": max_op_err,
        "fractional_stage_err": n_exact_err,
        "gilliland_rel_err": gill_err,
    }
    return checks, residuals


def solve_mccabe_thiele_and_fenske_distillation(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _DISTILLATION_ALLOWED_KEYS, "mccabe_thiele_and_fenske_distillation")
    alpha = _assert_strict_float(_require_key(params, "alpha", "distillation"), "alpha", strictly_gt=1.001, hi=1000.0)
    z_F = _assert_strict_float(_require_key(params, "z_F", "distillation"), "z_F", strictly_gt=0.0, strictly_lt=1.0)
    x_D = _assert_strict_float(_require_key(params, "x_D", "distillation"), "x_D", strictly_gt=0.0, strictly_lt=1.0)
    x_B = _assert_strict_float(_require_key(params, "x_B", "distillation"), "x_B", strictly_gt=0.0, strictly_lt=1.0)
    if not (x_B < z_F < x_D):
        raise ChemProcessOracleError(
            f"Compositions must satisfy 0 < x_B < z_F < x_D < 1 (got x_B={x_B}, z_F={z_F}, x_D={x_D}).",
            code="INVALID_COMPOSITIONS",
        )

    F = _assert_strict_float(params.get("F_mol_s", 100.0), "F_mol_s", strictly_gt=0.0, hi=1.0e9)
    q = _assert_strict_float(params.get("q", 1.0), "q", lo=-5.0, hi=5.0)
    cond_type = _assert_strict_str(
        params.get("condenser_type", "total"),
        "condenser_type",
        choices=("total", "partial"),
        lower=True,
    )
    e_mv = _assert_strict_float(
        params.get("murphree_efficiency_E_MV", 1.0),
        "murphree_efficiency_E_MV",
        lo=0.05,
        hi=1.0,
    )
    max_stages = _assert_strict_int(params.get("max_stages", 250), "max_stages", lo=2, hi=MAX_DISTILLATION_STAGES)

    # 1. Overall & component material balance
    D = F * (z_F - x_B) / (x_D - x_B)
    B = F - D

    # 2. Exact Fenske minimum stages at total reflux
    sep_factor = (x_D / (1.0 - x_D)) * ((1.0 - x_B) / x_B)
    N_min = math.log(sep_factor) / math.log(alpha)

    # 3. Exact q-line pinch & Underwood R_min
    x_p, y_p = _q_line_pinch_intersection(alpha, z_F, q)
    if not (x_B < x_p < x_D and y_p < x_D - 1.0e-12):
        raise ChemProcessOracleError(
            f"Feed thermal state q={q} yields non-pinched or degenerate separation (x_p={x_p:.6f}, y_p={y_p:.6f}, x_D={x_D}).",
            code="INFEASIBLE_PINCH",
        )
    R_min_pinch = (x_D - y_p) / (y_p - x_p)
    theta_uw, R_min_uw = _underwood_binary_r_min(alpha, z_F, x_D, q)
    R_min = R_min_uw

    # Reflux ratio selection
    has_r = params.get("reflux_ratio") is not None
    has_mult = params.get("reflux_multiplier") is not None
    if has_r and has_mult:
        raise ChemProcessOracleError(
            "Provide either 'reflux_ratio' or 'reflux_multiplier', not both.",
            code="CONFLICTING_PARAMETERS",
        )
    if has_r:
        R = _assert_strict_float(params["reflux_ratio"], "reflux_ratio", strictly_gt=R_min, hi=1.0e4)
        R_mult = R / R_min
    else:
        R_mult = _assert_strict_float(params.get("reflux_multiplier", 1.3), "reflux_multiplier", strictly_gt=1.0, hi=500.0)
        R = R_mult * R_min

    # 4. Operating lines & CMO internal molar flows
    L = R * D
    V = (R + 1.0) * D
    Lp = L + q * F
    Vp = V - (1.0 - q) * F
    if Lp <= 0.0 or Vp <= 0.0:
        raise ChemProcessOracleError(
            f"Non-positive stripping flows (L'={Lp:.6g}, V'={Vp:.6g}); increase reflux ratio.",
            code="UNPHYSICAL_FLOWS",
        )
    boilup_ratio = Vp / B
    m_rect = R / (R + 1.0)
    b_rect = x_D / (R + 1.0)
    m_strip = Lp / Vp
    b_strip = -(B / Vp) * x_B

    # Triple intersection (x_int, y_int) of rectifying, stripping, and q-line
    if abs(R + q) <= 1.0e-14:
        raise ChemProcessOracleError("Degenerate rectifying/q-line intersection (R + q == 0).", code="DEGENERATE_OP_LINES")
    x_int = (z_F * (R + 1.0) - x_D * (1.0 - q)) / (R + q)
    y_int = m_rect * x_int + b_rect

    # 5. Exact stage-by-stage McCabe-Thiele stepping from top down
    stages: list[dict[str, Any]] = []
    y_cur = x_D
    x_prev = x_D
    optimal_feed_stage: int | None = None
    reached_bottoms = False

    for n in range(1, max_stages + 1):
        # First check equilibrium x_eq(y_cur) to see if this stage reaches bottoms (reboiler is equilibrium stage)
        x_eq_direct = _vle_x_from_y(y_cur, alpha)
        in_rectifying = optimal_feed_stage is None and (x_eq_direct >= x_int - 1.0e-14)
        section = "rectifying" if in_rectifying else "stripping"
        m_cur, b_cur = (m_rect, b_rect) if section == "rectifying" else (m_strip, b_strip)

        if (cond_type == "partial" and n == 1) or abs(e_mv - 1.0) <= 1.0e-15 or x_eq_direct <= x_B + 1.0e-14:
            x_n = x_eq_direct
            stage_role = "partial_condenser" if (cond_type == "partial" and n == 1) else (
                "partial_reboiler" if x_eq_direct <= x_B + 1.0e-14 else "equilibrium_tray"
            )
        else:
            x_n = _solve_stage_liquid_x(y_cur, alpha, e_mv, m_cur, b_cur, x_prev)
            # Re-check section crossover after Murphree solve
            if optimal_feed_stage is None and x_n < x_int - 1.0e-14:
                section = "stripping"
                m_cur, b_cur = m_strip, b_strip
                x_n = _solve_stage_liquid_x(y_cur, alpha, e_mv, m_cur, b_cur, x_prev)
            stage_role = "murphree_tray"
            if x_n <= x_B + 1.0e-14:
                # Final stage is an equilibrium partial reboiler
                x_n = x_eq_direct
                stage_role = "partial_reboiler"

        # Assign optimal feed stage at the first stage whose liquid drops to/below x_int
        is_feed_stage = False
        if optimal_feed_stage is None and x_n <= x_int + 1.0e-14:
            optimal_feed_stage = n
            is_feed_stage = True
            section = "stripping"
            m_cur, b_cur = m_strip, b_strip

        y_eq_of_xn = _vle_y_from_x(x_n, alpha)
        y_next = m_cur * x_n + b_cur
        stages.append(
            {
                "stage": n,
                "role": stage_role,
                "section": section,
                "is_feed_stage": is_feed_stage,
                "y_out": y_cur,
                "x_out": x_n,
                "y_eq_at_x_out": y_eq_of_xn,
                "y_in_from_below": y_next if x_n > x_B + 1.0e-14 else x_B,
            }
        )

        if x_n <= x_B + 1.0e-14:
            reached_bottoms = True
            break
        if x_n >= x_prev - 1.0e-14:
            raise ChemProcessOracleError(
                "McCabe-Thiele stepping stalled at pinch (x_n did not decrease).",
                code="PINCH_STALL",
            )
        x_prev = x_n
        y_cur = y_next

    if not reached_bottoms:
        raise ChemProcessOracleError(
            f"Column exceeded max_stages={max_stages} without reaching x_B={x_B}. Increase reflux_ratio or max_stages.",
            code="MAX_STAGES_EXCEEDED",
        )

    n_int = len(stages)
    if optimal_feed_stage is None:
        optimal_feed_stage = n_int
        stages[-1]["is_feed_stage"] = True
    x_before_last = x_D if n_int == 1 else stages[-2]["x_out"]
    x_last = stages[-1]["x_out"]
    n_exact = (n_int - 1) + (x_before_last - x_B) / (x_before_last - x_last)
    n_trays_excl_reboiler = max(0, n_int - 1 - (1 if cond_type == "partial" else 0))

    # 6. Gilliland shortcut correlations (Molokanov 1972 & Eduljee 1975)
    x_gill = (R - R_min) / (R + 1.0)
    y_molokanov = 1.0 - math.exp(
        ((1.0 + 54.4 * x_gill) / (11.0 + 117.2 * x_gill)) * ((x_gill - 1.0) / math.sqrt(x_gill))
    )
    n_molokanov = (N_min + y_molokanov) / (1.0 - y_molokanov)
    y_eduljee = 0.75 * (1.0 - (x_gill ** 0.5668))
    n_eduljee = (N_min + y_eduljee) / (1.0 - y_eduljee)

    normalized_inputs = {
        "alpha": alpha,
        "z_F": z_F,
        "x_D": x_D,
        "x_B": x_B,
        "F_mol_s": F,
        "q": q,
        "reflux_ratio": R,
        "reflux_multiplier": R_mult,
        "condenser_type": cond_type,
        "murphree_efficiency_E_MV": e_mv,
        "max_stages": max_stages,
    }
    result = {
        "material_balance": {
            "F_mol_s": F,
            "D_mol_s": D,
            "B_mol_s": B,
            "distillate_fraction_D_over_F": D / F,
            "bottoms_fraction_B_over_F": B / F,
            "light_key_recovery_in_distillate": (D * x_D) / (F * z_F),
            "heavy_key_recovery_in_bottoms": (B * (1.0 - x_B)) / (F * (1.0 - z_F)),
        },
        "fenske_minimum_stages": {
            "N_min_total_stages": N_min,
            "N_min_excluding_reboiler": max(0.0, N_min - 1.0),
            "separation_factor": sep_factor,
        },
        "underwood_minimum_reflux": {
            "feed_thermal_state": _feed_thermal_classification(q),
            "pinch_x": x_p,
            "pinch_y": y_p,
            "underwood_theta": theta_uw,
            "R_min": R_min,
            "R_min_pinch": R_min_pinch,
            "R_operating": R,
            "R_over_R_min": R_mult,
        },
        "operating_lines": {
            "rectifying_slope_L_over_V": m_rect,
            "rectifying_intercept": b_rect,
            "stripping_slope_Lp_over_Vp": m_strip,
            "stripping_intercept": b_strip,
            "L_rectifying_mol_s": L,
            "V_rectifying_mol_s": V,
            "L_stripping_mol_s": Lp,
            "V_stripping_mol_s": Vp,
            "boilup_ratio_V_B": boilup_ratio,
            "intersection_x": x_int,
            "intersection_y": y_int,
        },
        "mccabe_thiele": {
            "condenser_type": cond_type,
            "murphree_efficiency_E_MV": e_mv,
            "N_exact_stages": n_exact,
            "N_integer_stages": n_int,
            "N_trays_excluding_reboiler_and_partial_condenser": n_trays_excl_reboiler,
            "optimal_feed_stage": optimal_feed_stage,
            "stages": stages,
        },
        "gilliland_shortcut": {
            "X_gilliland": x_gill,
            "Y_molokanov": y_molokanov,
            "N_molokanov": n_molokanov,
            "Y_eduljee": y_eduljee,
            "N_eduljee": n_eduljee,
            "molokanov_vs_mccabe_thiele_rel_diff": abs(n_molokanov - n_exact) / max(1.0, n_exact),
        },
    }
    checks, residuals = _verify_mccabe_thiele_witness(normalized_inputs, result)
    return _seal_action_response("mccabe_thiele_and_fenske_distillation", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Chemical Reactor Design (CSTR, PFR, N-CSTR, Adiabatic, PBR)
# ---------------------------------------------------------------------------

_REACTOR_ALLOWED_KEYS = frozenset(
    {
        "reaction_type",
        "thermal_mode",
        "F_A0_mol_s",
        "v0_m3_s",
        "X_target",
        "k_ref",
        "order_n",
        "epsilon_expansion",
        "K_eq_ref",
        "theta_B0",
        "k1",
        "k2",
        "k3",
        "tau_s",
        "T0_K",
        "T_ref_K",
        "E_a_J_mol",
        "delta_H_rxn_J_mol",
        "sum_theta_Cp_J_molK",
        "delta_Cp_J_molK",
        "n_cstr_series",
        "pbr",
    }
)

_PBR_ALLOWED_KEYS = frozenset(
    {
        "k_prime",
        "alpha_ergun_per_kg",
        "W_max_kg",
        "W_target_kg",
        "D_p_m",
        "void_fraction",
        "mu_Pa_s",
        "rho0_kg_m3",
        "G_kg_m2s",
        "A_c_m2",
        "rho_catalyst_kg_m3",
        "P0_Pa",
    }
)


def _reactor_temp_K(
    X: float,
    thermal_mode: str,
    T0_K: float,
    delta_H_rxn: float,
    sum_theta_Cp: float,
    delta_Cp: float,
) -> float:
    if thermal_mode == "isothermal":
        return T0_K
    denom = sum_theta_Cp + delta_Cp * X
    if denom <= 0.0:
        raise ChemProcessOracleError("Non-positive heat capacity denominator in adiabatic energy balance.", code="UNPHYSICAL_THERMO")
    T = T0_K + (-delta_H_rxn) * X / denom
    if T <= 1.0:
        raise ChemProcessOracleError(f"Adiabatic temperature collapsed to {T:.3f} K <= 1 K.", code="UNPHYSICAL_THERMO")
    return T


def _arrhenius_k(k_ref: float, E_a: float, T_ref: float, T: float, thermal_mode: str) -> float:
    if thermal_mode == "isothermal" or E_a == 0.0:
        return k_ref
    exponent = (E_a / R_UNIVERSAL_J_MOLK) * (1.0 / T_ref - 1.0 / T)
    if exponent > 500.0 or exponent < -500.0:
        raise ChemProcessOracleError("Arrhenius exponent overflow/underflow.", code="THERMAL_RUNAWAY")
    return k_ref * math.exp(exponent)


def _vant_hoff_Keq(K_eq_ref: float, delta_H_rxn: float, T_ref: float, T: float, thermal_mode: str) -> float:
    if thermal_mode == "isothermal" or delta_H_rxn == 0.0:
        return K_eq_ref
    exponent = (-delta_H_rxn / R_UNIVERSAL_J_MOLK) * (1.0 / T - 1.0 / T_ref)
    if exponent > 500.0 or exponent < -500.0:
        raise ChemProcessOracleError("van 't Hoff exponent overflow/underflow.", code="THERMO_OVERFLOW")
    return K_eq_ref * math.exp(exponent)


def _eval_neg_rA(
    X: float,
    *,
    reaction_type: str,
    thermal_mode: str,
    C_A0: float,
    k_ref: float,
    order_n: float,
    eps: float,
    K_eq_ref: float,
    theta_B0: float,
    T0_K: float,
    T_ref_K: float,
    E_a: float,
    delta_H_rxn: float,
    sum_theta_Cp: float,
    delta_Cp: float,
    y_pressure_ratio: float = 1.0,
) -> tuple[float, float, float]:
    """Return (-r_A, T_K, C_A) at conversion X and pressure ratio y = P/P0."""
    T = _reactor_temp_K(X, thermal_mode, T0_K, delta_H_rxn, sum_theta_Cp, delta_Cp)
    k_T = _arrhenius_k(k_ref, E_a, T_ref_K, T, thermal_mode)
    vol_factor = (1.0 + eps * X) * (T / T0_K) / y_pressure_ratio
    if vol_factor <= 0.0:
        raise ChemProcessOracleError("Non-positive volumetric expansion factor.", code="UNPHYSICAL_EXPANSION")
    C_A = C_A0 * (1.0 - X) / vol_factor
    if reaction_type == "irreversible_nth":
        if C_A <= 0.0 and order_n > 0.0:
            return 0.0, T, max(0.0, C_A)
        rate = k_T * (C_A ** order_n) if order_n > 0.0 else k_T
        return rate, T, C_A
    # reversible_first: A <-> B
    C_B = C_A0 * (theta_B0 + X) / vol_factor
    K_e = _vant_hoff_Keq(K_eq_ref, delta_H_rxn, T_ref_K, T, thermal_mode)
    rate = k_T * (C_A - C_B / K_e)
    return rate, T, C_A


def _analytical_pfr_volume(
    *,
    reaction_type: str,
    thermal_mode: str,
    F_A0: float,
    C_A0: float,
    X: float,
    k_ref: float,
    order_n: float,
    eps: float,
    K_eq_ref: float,
    theta_B0: float,
) -> float | None:
    """Exact closed-form PFR volume when an elementary antiderivative exists."""
    if thermal_mode != "isothermal":
        return None
    if reaction_type == "irreversible_nth":
        if abs(order_n) <= 1.0e-15:
            return F_A0 * X / k_ref
        if abs(eps) <= 1.0e-15:
            if abs(order_n - 1.0) <= 1.0e-12:
                return (F_A0 / (k_ref * C_A0)) * (-math.log1p(-X))
            return (F_A0 / (k_ref * (C_A0 ** order_n) * (order_n - 1.0))) * (((1.0 - X) ** (1.0 - order_n)) - 1.0)
        if abs(order_n - 1.0) <= 1.0e-12:
            return (F_A0 / (k_ref * C_A0)) * (-(1.0 + eps) * math.log1p(-X) - eps * X)
        if abs(order_n - 2.0) <= 1.0e-12:
            term = ((1.0 + eps) ** 2) * (X / (1.0 - X)) + (eps * eps) * X + 2.0 * eps * (1.0 + eps) * math.log1p(-X)
            return (F_A0 / (k_ref * C_A0 * C_A0)) * term
        return None
    if reaction_type == "reversible_first" and abs(eps) <= 1.0e-15:
        X_eq = (K_eq_ref - theta_B0) / (K_eq_ref + 1.0)
        return (F_A0 / (k_ref * C_A0 * (1.0 + 1.0 / K_eq_ref))) * (-math.log1p(-X / X_eq))
    return None


def _solve_n_cstr_series_equal_volume(
    n_tanks: int,
    X_target: float,
    F_A0: float,
    rate_fn: Callable[[float], float],
    X_upper_bound: float,
    *,
    is_iso_first_order_const_vol: bool = False,
    k_ref: float = 1.0,
    v0: float = 1.0,
) -> tuple[float, list[float]]:
    """Find equal single-tank volume V1 so N CSTRs in series reach X_target exactly."""
    if n_tanks == 1:
        r_out = rate_fn(X_target)
        return F_A0 * X_target / r_out, [X_target]
    if is_iso_first_order_const_vol:
        da_one = ((1.0 - X_target) ** (-1.0 / n_tanks)) - 1.0
        v1 = da_one * v0 / k_ref
        xs = [1.0 - ((1.0 + da_one) ** (-i)) for i in range(1, n_tanks + 1)]
        return v1, xs

    def _march_backward(v1: float) -> tuple[float, list[float]]:
        """Explicit backward marching from X_N = X_target down to X_0(v1).
        Completely eliminates adiabatic exothermic S-curve multiplicity jumps."""
        xs_rev: list[float] = [X_target]
        x_cur = X_target
        for _ in range(n_tanks):
            r_val = rate_fn(x_cur) if x_cur > 0.0 else rate_fn(0.0)
            x_prev = x_cur - (v1 / F_A0) * r_val
            xs_rev.append(x_prev)
            x_cur = x_prev
        # xs_rev = [X_N, X_{N-1}, ..., X_1, X_0]
        return x_cur, list(reversed(xs_rev[:-1]))

    # Bracket V1 where X_0(V1) crosses from +X_target (at V1=0) to < 0
    v_guess = (F_A0 * X_target / max(1.0e-30, rate_fn(X_target))) / n_tanks
    v_lo = 0.0
    v_hi = max(v_guess, 1.0e-12)
    while _march_backward(v_hi)[0] > 0.0 and v_hi < 1.0e12:
        v_hi *= 2.0
    if _march_backward(v_hi)[0] > 0.0:
        raise ChemProcessOracleError(
            "Unable to bracket equal-volume N-CSTRs-in-series.",
            code="CSTR_SERIES_BRACKET_ERROR",
        )
    v1_sol = float(brentq(lambda v: _march_backward(v)[0], v_lo, v_hi, xtol=1.0e-14, rtol=1.0e-14, maxiter=200))
    _, xs_sol = _march_backward(v1_sol)
    return v1_sol, xs_sol


def _solve_series_parallel_network(params: Mapping[str, Any]) -> dict[str, Any]:
    """Exact isothermal first-order series-parallel network: A -k1-> B -k2-> C, A -k3-> D."""
    F_A0 = _assert_strict_float(params.get("F_A0_mol_s", 10.0), "F_A0_mol_s", strictly_gt=0.0, hi=1.0e9)
    v0 = _assert_strict_float(params.get("v0_m3_s", 0.1), "v0_m3_s", strictly_gt=0.0, hi=1.0e6)
    C_A0 = F_A0 / v0
    k1 = _assert_strict_float(_require_key(params, "k1", "series_parallel"), "k1", strictly_gt=0.0, hi=1.0e6)
    k2 = _assert_strict_float(_require_key(params, "k2", "series_parallel"), "k2", strictly_gt=0.0, hi=1.0e6)
    k3 = _assert_strict_float(params.get("k3", 0.0), "k3", lo=0.0, hi=1.0e6)
    k13 = k1 + k3

    # Exact optimal residence times maximizing desired intermediate B
    if abs(k2 - k13) <= 1.0e-10 * max(k2, k13):
        tau_opt_pfr = 1.0 / k13
    else:
        tau_opt_pfr = math.log(k2 / k13) / (k2 - k13)
    tau_opt_cstr = 1.0 / math.sqrt(k13 * k2)

    tau = _assert_strict_float(params.get("tau_s", tau_opt_pfr), "tau_s", strictly_gt=0.0, hi=1.0e8)

    def _pfr_state(t: float) -> dict[str, float]:
        e13 = math.exp(-k13 * t)
        e2 = math.exp(-k2 * t)
        ca = C_A0 * e13
        if abs(k2 - k13) <= 1.0e-10 * max(k2, k13):
            cb = C_A0 * k1 * t * e13
        else:
            cb = C_A0 * (k1 / (k2 - k13)) * (e13 - e2)
        cd = C_A0 * (k3 / k13) * (1.0 - e13)
        cc = C_A0 - ca - cb - cd
        x_a = 1.0 - ca / C_A0
        yield_b = cb / C_A0
        sel_b = cb / max(1.0e-30, C_A0 - ca)
        return {
            "tau_s": t,
            "V_m3": t * v0,
            "C_A_mol_m3": ca,
            "C_B_mol_m3": cb,
            "C_C_mol_m3": cc,
            "C_D_mol_m3": cd,
            "X_A": x_a,
            "yield_B": yield_b,
            "overall_selectivity_B_over_reacted_A": sel_b,
            "Damkohler_k13_tau": k13 * t,
        }

    def _cstr_state(t: float) -> dict[str, float]:
        ca = C_A0 / (1.0 + k13 * t)
        cb = (k1 * t * ca) / (1.0 + k2 * t)
        cc = k2 * t * cb
        cd = k3 * t * ca
        x_a = 1.0 - ca / C_A0
        yield_b = cb / C_A0
        sel_b = cb / max(1.0e-30, C_A0 - ca)
        return {
            "tau_s": t,
            "V_m3": t * v0,
            "C_A_mol_m3": ca,
            "C_B_mol_m3": cb,
            "C_C_mol_m3": cc,
            "C_D_mol_m3": cd,
            "X_A": x_a,
            "yield_B": yield_b,
            "overall_selectivity_B_over_reacted_A": sel_b,
            "Damkohler_k13_tau": k13 * t,
        }

    pfr_at_tau = _pfr_state(tau)
    cstr_at_tau = _cstr_state(tau)
    pfr_opt = _pfr_state(tau_opt_pfr)
    cstr_opt = _cstr_state(tau_opt_cstr)

    normalized_inputs = {
        "reaction_type": "series_parallel",
        "thermal_mode": "isothermal",
        "F_A0_mol_s": F_A0,
        "v0_m3_s": v0,
        "C_A0_mol_m3": C_A0,
        "k1": k1,
        "k2": k2,
        "k3": k3,
        "tau_s": tau,
    }
    result = {
        "reaction_type": "series_parallel",
        "pfr_at_tau": pfr_at_tau,
        "cstr_at_tau": cstr_at_tau,
        "pfr_optimal_B": pfr_opt,
        "cstr_optimal_B": cstr_opt,
        "pfr_beats_cstr_max_yield_B": bool(pfr_opt["yield_B"] > cstr_opt["yield_B"]),
    }
    checks, residuals = _verify_reactor_witness(normalized_inputs, result)
    return _seal_action_response("reactor_cstr_pfr_and_damkohler", normalized_inputs, result, checks, residuals)


def _solve_pbr_ergun(
    pbr_raw: Mapping[str, Any],
    *,
    reaction_type: str,
    thermal_mode: str,
    F_A0: float,
    C_A0: float,
    X_target: float,
    k_ref: float,
    order_n: float,
    eps: float,
    K_eq_ref: float,
    theta_B0: float,
    T0_K: float,
    T_ref_K: float,
    E_a: float,
    delta_H_rxn: float,
    sum_theta_Cp: float,
    delta_Cp: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(pbr_raw, _PBR_ALLOWED_KEYS, "reactor.pbr")
    k_prime = _assert_strict_float(pbr_raw.get("k_prime", k_ref), "pbr.k_prime", strictly_gt=0.0, hi=1.0e8)
    beta0_Pa_m: float | None = None
    if pbr_raw.get("alpha_ergun_per_kg") is not None:
        alpha_ergun = _assert_strict_float(pbr_raw["alpha_ergun_per_kg"], "pbr.alpha_ergun_per_kg", lo=0.0, hi=1.0e4)
    else:
        D_p = _assert_strict_float(_require_key(pbr_raw, "D_p_m", "pbr"), "pbr.D_p_m", strictly_gt=0.0, hi=1.0)
        phi = _assert_strict_float(_require_key(pbr_raw, "void_fraction", "pbr"), "pbr.void_fraction", strictly_gt=0.05, strictly_lt=0.95)
        mu = _assert_strict_float(_require_key(pbr_raw, "mu_Pa_s", "pbr"), "pbr.mu_Pa_s", strictly_gt=0.0, hi=10.0)
        rho0 = _assert_strict_float(_require_key(pbr_raw, "rho0_kg_m3", "pbr"), "pbr.rho0_kg_m3", strictly_gt=0.0, hi=1.0e4)
        G = _assert_strict_float(_require_key(pbr_raw, "G_kg_m2s", "pbr"), "pbr.G_kg_m2s", strictly_gt=0.0, hi=1.0e5)
        A_c = _assert_strict_float(_require_key(pbr_raw, "A_c_m2", "pbr"), "pbr.A_c_m2", strictly_gt=0.0, hi=1.0e4)
        rho_c = _assert_strict_float(_require_key(pbr_raw, "rho_catalyst_kg_m3", "pbr"), "pbr.rho_catalyst_kg_m3", strictly_gt=0.0, hi=2.0e4)
        P0 = _assert_strict_float(_require_key(pbr_raw, "P0_Pa", "pbr"), "pbr.P0_Pa", strictly_gt=100.0, hi=1.0e9)
        beta0_Pa_m = (G * (1.0 - phi) / (rho0 * D_p * (phi ** 3))) * (150.0 * (1.0 - phi) * mu / D_p + 1.75 * G)
        alpha_ergun = (2.0 * beta0_Pa_m) / (A_c * (1.0 - phi) * rho_c * P0)

    has_w_target = pbr_raw.get("W_target_kg") is not None
    if has_w_target:
        W_span_end = _assert_strict_float(pbr_raw["W_target_kg"], "pbr.W_target_kg", strictly_gt=0.0, hi=1.0e7)
    else:
        default_w_max = (0.98 / alpha_ergun) if alpha_ergun > 1.0e-12 else 1.0e5
        W_span_end = _assert_strict_float(pbr_raw.get("W_max_kg", default_w_max), "pbr.W_max_kg", strictly_gt=0.0, hi=1.0e7)

    def _pbr_rhs(_w: float, state: np.ndarray) -> list[float]:
        X_val = float(state[0])
        y_val = float(state[1])
        if y_val <= 1.0e-6:
            return [0.0, 0.0]
        rate, T_val, _ = _eval_neg_rA(
            min(max(X_val, 0.0), 0.999999999),
            reaction_type=reaction_type,
            thermal_mode=thermal_mode,
            C_A0=C_A0,
            k_ref=k_prime,
            order_n=order_n,
            eps=eps,
            K_eq_ref=K_eq_ref,
            theta_B0=theta_B0,
            T0_K=T0_K,
            T_ref_K=T_ref_K,
            E_a=E_a,
            delta_H_rxn=delta_H_rxn,
            sum_theta_Cp=sum_theta_Cp,
            delta_Cp=delta_Cp,
            y_pressure_ratio=y_val,
        )
        dXdW = rate / F_A0
        dydW = -0.5 * (alpha_ergun / y_val) * (T_val / T0_K) * (1.0 + eps * X_val)
        return [dXdW, dydW]

    def _ev_pressure_collapse(_w: float, state: np.ndarray) -> float:
        return float(state[1]) - 0.02

    _ev_pressure_collapse.terminal = True  # type: ignore[attr-defined]
    _ev_pressure_collapse.direction = -1  # type: ignore[attr-defined]

    events: list[Any] = [_ev_pressure_collapse]
    if not has_w_target:
        def _ev_x_reached(_w: float, state: np.ndarray) -> float:
            return float(state[0]) - X_target

        _ev_x_reached.terminal = True  # type: ignore[attr-defined]
        _ev_x_reached.direction = 1  # type: ignore[attr-defined]
        events.append(_ev_x_reached)

    sol = solve_ivp(
        _pbr_rhs,
        (0.0, W_span_end),
        [0.0, 1.0],
        method="DOP853",
        rtol=1.0e-12,
        atol=1.0e-14,
        events=events,
        max_step=W_span_end / 40.0,
    )
    if not sol.success:
        raise ChemProcessOracleError(f"PBR Ergun ODE integration failed: {sol.message}", code="PBR_ODE_FAILED")
    if len(sol.t_events[0]) > 0:
        raise ChemProcessOracleError(
            "PBR Ergun pressure drop collapsed (P/P0 <= 0.02) before reaching target; reduce alpha_ergun_per_kg or bed length.",
            code="PBR_PRESSURE_COLLAPSE",
        )
    if not has_w_target and len(sol.t_events[1]) == 0:
        raise ChemProcessOracleError(
            f"PBR did not reach X_target={X_target} within W_max_kg={W_span_end} (reached X={float(sol.y[0, -1]):.6f}).",
            code="PBR_W_MAX_EXCEEDED",
        )

    W_end = float(sol.t[-1])
    X_end = float(sol.y[0, -1])
    y_end = float(sol.y[1, -1])
    T_end = _reactor_temp_K(X_end, thermal_mode, T0_K, delta_H_rxn, sum_theta_Cp, delta_Cp)
    y_analytical_iso_eps0 = (
        math.sqrt(max(0.0, 1.0 - alpha_ergun * W_end))
        if (thermal_mode == "isothermal" and abs(eps) <= 1.0e-15 and alpha_ergun * W_end < 1.0)
        else None
    )

    pbr_inputs = {
        "k_prime": k_prime,
        "alpha_ergun_per_kg": alpha_ergun,
        "beta0_Pa_per_m": beta0_Pa_m,
        "mode": "fixed_W" if has_w_target else "target_X",
        "W_span_end_kg": W_span_end,
    }
    pbr_res = {
        "W_catalyst_kg": W_end,
        "X_exit": X_end,
        "pressure_ratio_y_exit": y_end,
        "fractional_pressure_drop": 1.0 - y_end,
        "T_exit_K": T_end,
        "alpha_ergun_per_kg": alpha_ergun,
        "beta0_Pa_per_m": beta0_Pa_m,
        "y_analytical_isothermal_eps0": y_analytical_iso_eps0,
    }
    return pbr_inputs, pbr_res


def _verify_reactor_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    rxn_type = str(inputs["reaction_type"])
    if rxn_type == "series_parallel":
        C_A0 = float(inputs["C_A0_mol_m3"])
        k1 = float(inputs["k1"])
        k2 = float(inputs["k2"])
        k3 = float(inputs["k3"])
        k13 = k1 + k3
        tau = float(inputs["tau_s"])

        pfr = result["pfr_at_tau"]
        cstr = result["cstr_at_tau"]
        pfr_opt = result["pfr_optimal_B"]
        cstr_opt = result["cstr_optimal_B"]

        # Mass balance C_A + C_B + C_C + C_D == C_A0
        mb_pfr = abs(pfr["C_A_mol_m3"] + pfr["C_B_mol_m3"] + pfr["C_C_mol_m3"] + pfr["C_D_mol_m3"] - C_A0) / C_A0
        mb_cstr = abs(cstr["C_A_mol_m3"] + cstr["C_B_mol_m3"] + cstr["C_C_mol_m3"] + cstr["C_D_mol_m3"] - C_A0) / C_A0

        # CSTR algebraic design equation verification: C_A0 - C_A = tau * k13 * C_A, C_B = tau * (k1*C_A - k2*C_B)
        cstr_eq_a = abs((C_A0 - cstr["C_A_mol_m3"]) - tau * k13 * cstr["C_A_mol_m3"]) / C_A0
        cstr_eq_b = abs(cstr["C_B_mol_m3"] - tau * (k1 * cstr["C_A_mol_m3"] - k2 * cstr["C_B_mol_m3"])) / C_A0

        # Independent DOP853 ODE integration of PFR system for C_A, C_B, C_C, C_D
        sol_sp = solve_ivp(
            lambda _t, y: [-k13 * y[0], k1 * y[0] - k2 * y[1], k2 * y[1], k3 * y[0]],
            (0.0, tau),
            [C_A0, 0.0, 0.0, 0.0],
            method="DOP853",
            rtol=1.0e-12,
            atol=1.0e-14,
        )
        pfr_ode_err = max(
            abs(float(sol_sp.y[0, -1]) - pfr["C_A_mol_m3"]) / C_A0,
            abs(float(sol_sp.y[1, -1]) - pfr["C_B_mol_m3"]) / C_A0,
            abs(float(sol_sp.y[2, -1]) - pfr["C_C_mol_m3"]) / C_A0,
            abs(float(sol_sp.y[3, -1]) - pfr["C_D_mol_m3"]) / C_A0,
        )

        # Stationary optimality dC_B/dtau == 0 at tau_opt for PFR and CSTR
        t_opt_p = float(pfr_opt["tau_s"])
        dcb_dt_pfr = abs(k1 * pfr_opt["C_A_mol_m3"] - k2 * pfr_opt["C_B_mol_m3"]) / max(1.0e-12, k1 * C_A0)
        t_opt_c = float(cstr_opt["tau_s"])
        # d/dt [t / ((1+k13*t)(1+k2*t))] = (1 - k13*k2*t^2) / ((1+k13*t)(1+k2*t))^2 == 0
        dcb_dt_cstr = abs(1.0 - k13 * k2 * t_opt_c * t_opt_c)

        checks = {
            "series_parallel_mass_balance": bool(mb_pfr < 1.0e-12 and mb_cstr < 1.0e-12),
            "cstr_algebraic_design_closure": bool(cstr_eq_a < 1.0e-12 and cstr_eq_b < 1.0e-12),
            "pfr_analytical_vs_ode_parity": bool(pfr_ode_err < 1.0e-10),
            "optimal_tau_stationarity": bool(dcb_dt_pfr < 1.0e-10 and dcb_dt_cstr < 1.0e-12),
            "pfr_max_yield_exceeds_cstr": bool(pfr_opt["yield_B"] > cstr_opt["yield_B"]),
        }
        residuals = {
            "mass_balance_rel_err": max(mb_pfr, mb_cstr),
            "cstr_design_rel_err": max(cstr_eq_a, cstr_eq_b),
            "pfr_ode_rel_err": pfr_ode_err,
            "pfr_opt_stationarity_err": dcb_dt_pfr,
            "cstr_opt_stationarity_err": dcb_dt_cstr,
        }
        return checks, residuals

    thermal_mode = str(inputs["thermal_mode"])
    F_A0 = float(inputs["F_A0_mol_s"])
    v0 = float(inputs["v0_m3_s"])
    C_A0 = F_A0 / v0
    X = float(inputs["X_target"])
    k_ref = float(inputs["k_ref"])
    order_n = float(inputs["order_n"])
    eps = float(inputs["epsilon_expansion"])
    K_eq_ref = float(inputs["K_eq_ref"])
    theta_B0 = float(inputs["theta_B0"])
    T0_K = float(inputs["T0_K"])
    T_ref_K = float(inputs["T_ref_K"])
    E_a = float(inputs["E_a_J_mol"])
    delta_H_rxn = float(inputs["delta_H_rxn_J_mol"])
    sum_theta_Cp = float(inputs["sum_theta_Cp_J_molK"])
    delta_Cp = float(inputs["delta_Cp_J_molK"])

    def _rate_at(xv: float) -> float:
        r, _, _ = _eval_neg_rA(
            xv,
            reaction_type=rxn_type,
            thermal_mode=thermal_mode,
            C_A0=C_A0,
            k_ref=k_ref,
            order_n=order_n,
            eps=eps,
            K_eq_ref=K_eq_ref,
            theta_B0=theta_B0,
            T0_K=T0_K,
            T_ref_K=T_ref_K,
            E_a=E_a,
            delta_H_rxn=delta_H_rxn,
            sum_theta_Cp=sum_theta_Cp,
            delta_Cp=delta_Cp,
        )
        return r

    # 1. CSTR algebraic design equation verification
    cstr = result["cstr"]
    r_at_X = _rate_at(X)
    v_cstr_ind = F_A0 * X / r_at_X
    cstr_rel = abs(float(cstr["V_cstr_m3"]) - v_cstr_ind) / max(1.0e-30, v_cstr_ind)

    # 2. PFR independent 16-panel x 32-pt Gauss-Legendre quadrature & analytical parity
    pfr = result["pfr"]
    v_pfr_rep = float(pfr["V_pfr_m3"])
    v_pfr_quad_ind = F_A0 * _composite_gl_quad(lambda xv: 1.0 / _rate_at(xv), 0.0, X, panels=16, order=32)
    pfr_quad_rel = abs(v_pfr_rep - v_pfr_quad_ind) / max(1.0e-30, v_pfr_quad_ind)

    v_pfr_ana = _analytical_pfr_volume(
        reaction_type=rxn_type,
        thermal_mode=thermal_mode,
        F_A0=F_A0,
        C_A0=C_A0,
        X=X,
        k_ref=k_ref,
        order_n=order_n,
        eps=eps,
        K_eq_ref=K_eq_ref,
        theta_B0=theta_B0,
    )
    if v_pfr_ana is not None:
        pfr_ana_quad_rel = abs(v_pfr_ana - v_pfr_quad_ind) / max(1.0e-30, v_pfr_ana)
    else:
        pfr_ana_quad_rel = pfr_quad_rel

    # 3. Positive-order isothermal Levenspiel inequality: V_PFR < V_CSTR when -r_A strictly decreases
    levenspiel_applicable = bool(
        thermal_mode == "isothermal" and (rxn_type == "reversible_first" or order_n > 0.0)
    )
    levenspiel_ok = True
    if levenspiel_applicable:
        levenspiel_ok = bool(v_pfr_rep < float(cstr["V_cstr_m3"]))
    elif thermal_mode == "isothermal" and abs(order_n) <= 1.0e-15 and rxn_type == "irreversible_nth":
        levenspiel_ok = bool(abs(v_pfr_rep - float(cstr["V_cstr_m3"])) / max(1.0e-30, v_pfr_rep) < 1.0e-12)

    # 4. Adiabatic energy balance T(X) verification
    T_exit_ind = _reactor_temp_K(X, thermal_mode, T0_K, delta_H_rxn, sum_theta_Cp, delta_Cp)
    T_exit_rel = abs(float(result["thermal_state"]["T_exit_K"]) - T_exit_ind) / max(1.0, T_exit_ind)

    # 5. N-CSTRs-in-series stage-by-stage mass balance replay
    n_cstr = result["n_cstr_series"]
    v1_rep = float(n_cstr["V_single_tank_m3"])
    xs_rep = [float(x) for x in n_cstr["stage_conversions"]]
    max_series_err = 0.0
    x_prev = 0.0
    for xi in xs_rep:
        r_i = _rate_at(xi)
        lhs = F_A0 * (xi - x_prev)
        rhs = v1_rep * r_i
        max_series_err = max(max_series_err, abs(lhs - rhs) / max(1.0e-30, abs(lhs) + abs(rhs)))
        x_prev = xi
    series_final_err = abs(xs_rep[-1] - X) if xs_rep else 1.0

    # 6. Damkohler number closure
    r0 = _rate_at(0.0)
    da_cstr_ind = (float(cstr["tau_cstr_s"]) * r0) / C_A0
    da_pfr_ind = (float(pfr["tau_pfr_s"]) * r0) / C_A0
    da_rel = max(
        abs(float(cstr["Damkohler_Da"]) - da_cstr_ind) / max(1.0e-12, da_cstr_ind),
        abs(float(pfr["Damkohler_Da"]) - da_pfr_ind) / max(1.0e-12, da_pfr_ind),
    )

    checks: dict[str, bool] = {
        "cstr_design_equation_exact": bool(cstr_rel < 1.0e-12),
        "pfr_analytical_vs_quadrature_parity": bool(pfr_quad_rel < 1.0e-11 and pfr_ana_quad_rel < 1.0e-11),
        "levenspiel_volume_ordering": bool(levenspiel_ok),
        "adiabatic_energy_balance_exact": bool(T_exit_rel < 1.0e-12),
        "n_cstr_series_stage_balances_exact": bool(max_series_err < 1.0e-11 and series_final_err < 1.0e-11),
        "damkohler_closure": bool(da_rel < 1.0e-12),
    }
    residuals: dict[str, float] = {
        "cstr_design_rel_err": cstr_rel,
        "pfr_quadrature_rel_err": pfr_quad_rel,
        "pfr_analytical_vs_quad_rel_err": pfr_ana_quad_rel,
        "adiabatic_T_rel_err": T_exit_rel,
        "n_cstr_series_stage_rel_err": max_series_err,
        "n_cstr_series_final_X_err": series_final_err,
        "damkohler_rel_err": da_rel,
    }

    # 7. Independent PBR Ergun ODE verification if PBR block is present
    if "pbr" in result and result["pbr"] is not None:
        pbr_in = inputs["pbr"]
        pbr_out = result["pbr"]
        W_end = float(pbr_out["W_catalyst_kg"])
        k_prime = float(pbr_in["k_prime"])
        alpha_ergun = float(pbr_in["alpha_ergun_per_kg"])

        # Independent RK4 fine-step integration on [0, W_end]
        n_steps = 400
        h = W_end / n_steps
        x_rk, y_rk = 0.0, 1.0

        def _rhs_rk(xv: float, yv: float) -> tuple[float, float]:
            r_v, t_v, _ = _eval_neg_rA(
                min(max(xv, 0.0), 0.999999999),
                reaction_type=rxn_type,
                thermal_mode=thermal_mode,
                C_A0=C_A0,
                k_ref=k_prime,
                order_n=order_n,
                eps=eps,
                K_eq_ref=K_eq_ref,
                theta_B0=theta_B0,
                T0_K=T0_K,
                T_ref_K=T_ref_K,
                E_a=E_a,
                delta_H_rxn=delta_H_rxn,
                sum_theta_Cp=sum_theta_Cp,
                delta_Cp=delta_Cp,
                y_pressure_ratio=yv,
            )
            return r_v / F_A0, -0.5 * (alpha_ergun / yv) * (t_v / T0_K) * (1.0 + eps * xv)

        for _ in range(n_steps):
            k1x, k1y = _rhs_rk(x_rk, y_rk)
            k2x, k2y = _rhs_rk(x_rk + 0.5 * h * k1x, y_rk + 0.5 * h * k1y)
            k3x, k3y = _rhs_rk(x_rk + 0.5 * h * k2x, y_rk + 0.5 * h * k2y)
            k4x, k4y = _rhs_rk(x_rk + h * k3x, y_rk + h * k3y)
            x_rk += (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
            y_rk += (h / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)

        pbr_x_err = abs(x_rk - float(pbr_out["X_exit"]))
        pbr_y_err = abs(y_rk - float(pbr_out["pressure_ratio_y_exit"]))
        pbr_ana_err = 0.0
        if pbr_out.get("y_analytical_isothermal_eps0") is not None:
            y_ana_ind = math.sqrt(max(0.0, 1.0 - alpha_ergun * W_end))
            pbr_ana_err = abs(float(pbr_out["pressure_ratio_y_exit"]) - y_ana_ind)
        checks["pbr_ergun_ode_verified"] = bool(pbr_x_err < 1.0e-8 and pbr_y_err < 1.0e-8 and pbr_ana_err < 1.0e-10)
        residuals["pbr_rk4_X_err"] = pbr_x_err
        residuals["pbr_rk4_y_err"] = pbr_y_err
        residuals["pbr_ergun_analytical_y_err"] = pbr_ana_err

    return checks, residuals


def solve_reactor_cstr_pfr_and_damkohler(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _REACTOR_ALLOWED_KEYS, "reactor_cstr_pfr_and_damkohler")
    rxn_type = _assert_strict_str(
        params.get("reaction_type", "irreversible_nth"),
        "reaction_type",
        choices=("irreversible_nth", "reversible_first", "series_parallel"),
        lower=True,
    )
    if rxn_type == "series_parallel":
        return _solve_series_parallel_network(params)

    thermal_mode = _assert_strict_str(
        params.get("thermal_mode", "isothermal"),
        "thermal_mode",
        choices=("isothermal", "adiabatic"),
        lower=True,
    )
    F_A0 = _assert_strict_float(params.get("F_A0_mol_s", 10.0), "F_A0_mol_s", strictly_gt=0.0, hi=1.0e9)
    v0 = _assert_strict_float(params.get("v0_m3_s", 0.1), "v0_m3_s", strictly_gt=0.0, hi=1.0e6)
    C_A0 = F_A0 / v0
    X_target = _assert_strict_float(_require_key(params, "X_target", "reactor"), "X_target", strictly_gt=0.0, strictly_lt=0.999999)
    k_ref = _assert_strict_float(_require_key(params, "k_ref", "reactor"), "k_ref", strictly_gt=0.0, hi=1.0e8)
    order_n = _assert_strict_float(params.get("order_n", 1.0), "order_n", lo=0.0, hi=4.0)
    if rxn_type == "reversible_first" and abs(order_n - 1.0) > 1.0e-12:
        raise ChemProcessOracleError("reversible_first requires order_n == 1.0.", code="INVALID_ORDER")
    eps = _assert_strict_float(params.get("epsilon_expansion", 0.0), "epsilon_expansion", strictly_gt=-0.99, hi=10.0)
    K_eq_ref = _assert_strict_float(params.get("K_eq_ref", 10.0), "K_eq_ref", strictly_gt=1.0e-6, hi=1.0e9)
    theta_B0 = _assert_strict_float(params.get("theta_B0", 0.0), "theta_B0", lo=0.0, hi=100.0)
    n_cstr_series = _assert_strict_int(params.get("n_cstr_series", 5), "n_cstr_series", lo=1, hi=MAX_CSTR_SERIES)

    T0_K = _assert_strict_float(params.get("T0_K", 300.0), "T0_K", strictly_gt=50.0, hi=3000.0)
    T_ref_K = _assert_strict_float(params.get("T_ref_K", T0_K), "T_ref_K", strictly_gt=50.0, hi=3000.0)
    if thermal_mode == "adiabatic":
        E_a = _assert_strict_float(_require_key(params, "E_a_J_mol", "adiabatic reactor"), "E_a_J_mol", lo=0.0, hi=5.0e5)
        delta_H_rxn = _assert_strict_float(
            _require_key(params, "delta_H_rxn_J_mol", "adiabatic reactor"),
            "delta_H_rxn_J_mol",
            lo=-2.0e6,
            hi=2.0e6,
        )
        sum_theta_Cp = _assert_strict_float(
            _require_key(params, "sum_theta_Cp_J_molK", "adiabatic reactor"),
            "sum_theta_Cp_J_molK",
            strictly_gt=0.0,
            hi=1.0e5,
        )
        delta_Cp = _assert_strict_float(params.get("delta_Cp_J_molK", 0.0), "delta_Cp_J_molK", lo=-1.0e4, hi=1.0e4)
    else:
        E_a = 0.0
        delta_H_rxn = 0.0
        sum_theta_Cp = 100.0
        delta_Cp = 0.0

    # Verify positive net forward rate across [0, X_target] (and compute X_eq for reversible)
    X_eq: float | None = None
    X_upper_bound = 1.0
    if rxn_type == "reversible_first":
        if thermal_mode == "isothermal":
            X_eq = (K_eq_ref - theta_B0) / (K_eq_ref + 1.0)
        else:
            # Find equilibrium conversion along adiabatic operating line: (1 - X) = (theta_B0 + X) / K_e(T(X))
            def _eq_res(xv: float) -> float:
                Tv = _reactor_temp_K(xv, thermal_mode, T0_K, delta_H_rxn, sum_theta_Cp, delta_Cp)
                Kv = _vant_hoff_Keq(K_eq_ref, delta_H_rxn, T_ref_K, Tv, thermal_mode)
                return (1.0 - xv) - (theta_B0 + xv) / Kv

            if _eq_res(0.0) <= 0.0:
                raise ChemProcessOracleError("Inlet composition is already past thermodynamic equilibrium.", code="PAST_EQUILIBRIUM")
            X_eq = float(brentq(_eq_res, 0.0, 1.0 - 1.0e-12, xtol=1.0e-14, rtol=1.0e-14, maxiter=200))
        X_upper_bound = X_eq
        if X_target >= X_eq - 1.0e-9:
            raise ChemProcessOracleError(
                f"X_target={X_target} meets or exceeds thermodynamic equilibrium X_eq={X_eq:.6f}.",
                code="EXCEEDS_EQUILIBRIUM",
            )

    def _rate_at(xv: float) -> float:
        r, _, _ = _eval_neg_rA(
            xv,
            reaction_type=rxn_type,
            thermal_mode=thermal_mode,
            C_A0=C_A0,
            k_ref=k_ref,
            order_n=order_n,
            eps=eps,
            K_eq_ref=K_eq_ref,
            theta_B0=theta_B0,
            T0_K=T0_K,
            T_ref_K=T_ref_K,
            E_a=E_a,
            delta_H_rxn=delta_H_rxn,
            sum_theta_Cp=sum_theta_Cp,
            delta_Cp=delta_Cp,
        )
        if r <= 0.0:
            raise ChemProcessOracleError(f"Non-positive reaction rate (-r_A={r:.6g}) at X={xv:.6f}.", code="NON_POSITIVE_RATE")
        return r

    rate_inlet, T_inlet, _ = _eval_neg_rA(
        0.0,
        reaction_type=rxn_type,
        thermal_mode=thermal_mode,
        C_A0=C_A0,
        k_ref=k_ref,
        order_n=order_n,
        eps=eps,
        K_eq_ref=K_eq_ref,
        theta_B0=theta_B0,
        T0_K=T0_K,
        T_ref_K=T_ref_K,
        E_a=E_a,
        delta_H_rxn=delta_H_rxn,
        sum_theta_Cp=sum_theta_Cp,
        delta_Cp=delta_Cp,
    )
    rate_exit, T_exit, C_A_exit = _eval_neg_rA(
        X_target,
        reaction_type=rxn_type,
        thermal_mode=thermal_mode,
        C_A0=C_A0,
        k_ref=k_ref,
        order_n=order_n,
        eps=eps,
        K_eq_ref=K_eq_ref,
        theta_B0=theta_B0,
        T0_K=T0_K,
        T_ref_K=T_ref_K,
        E_a=E_a,
        delta_H_rxn=delta_H_rxn,
        sum_theta_Cp=sum_theta_Cp,
        delta_Cp=delta_Cp,
    )
    if rate_inlet <= 0.0 or rate_exit <= 0.0:
        raise ChemProcessOracleError("Reaction rate must be strictly positive over [0, X_target].", code="NON_POSITIVE_RATE")

    # 1. Exact CSTR volume
    V_cstr = F_A0 * X_target / rate_exit
    tau_cstr = V_cstr / v0
    Da_cstr = tau_cstr * rate_inlet / C_A0

    # 2. Exact PFR volume (quadrature + closed-form analytical)
    V_pfr_quad = F_A0 * _composite_gl_quad(lambda xv: 1.0 / _rate_at(xv), 0.0, X_target, panels=8, order=32)
    V_pfr_ana = _analytical_pfr_volume(
        reaction_type=rxn_type,
        thermal_mode=thermal_mode,
        F_A0=F_A0,
        C_A0=C_A0,
        X=X_target,
        k_ref=k_ref,
        order_n=order_n,
        eps=eps,
        K_eq_ref=K_eq_ref,
        theta_B0=theta_B0,
    )
    V_pfr = V_pfr_ana if V_pfr_ana is not None else V_pfr_quad
    tau_pfr = V_pfr / v0
    Da_pfr = tau_pfr * rate_inlet / C_A0

    # 3. Equal-volume N-CSTRs-in-series & convergence ladder to PFR
    is_iso_1st_const = bool(
        thermal_mode == "isothermal"
        and rxn_type == "irreversible_nth"
        and abs(order_n - 1.0) <= 1.0e-12
        and abs(eps) <= 1.0e-15
    )
    V1_series, xs_series = _solve_n_cstr_series_equal_volume(
        n_cstr_series,
        X_target,
        F_A0,
        _rate_at,
        X_upper_bound,
        is_iso_first_order_const_vol=is_iso_1st_const,
        k_ref=k_ref,
        v0=v0,
    )
    V_series_total = n_cstr_series * V1_series

    ladder: list[dict[str, Any]] = []
    if thermal_mode == "isothermal":
        for n_k in (1, 2, 5, 10, 25, 100):
            vk, _ = _solve_n_cstr_series_equal_volume(
                n_k,
                X_target,
                F_A0,
                _rate_at,
                X_upper_bound,
                is_iso_first_order_const_vol=is_iso_1st_const,
                k_ref=k_ref,
                v0=v0,
            )
            v_tot_k = n_k * vk
            ladder.append(
                {
                    "N_tanks": n_k,
                    "V_total_m3": v_tot_k,
                    "V_total_over_V_pfr": v_tot_k / V_pfr,
                }
            )

    # 4. Optional Packed-Bed Reactor (PBR) with Ergun pressure drop
    pbr_inputs_norm: dict[str, Any] | None = None
    pbr_res: dict[str, Any] | None = None
    if params.get("pbr") is not None:
        pbr_raw = _assert_mapping(params["pbr"], "pbr")
        pbr_inputs_norm, pbr_res = _solve_pbr_ergun(
            pbr_raw,
            reaction_type=rxn_type,
            thermal_mode=thermal_mode,
            F_A0=F_A0,
            C_A0=C_A0,
            X_target=X_target,
            k_ref=k_ref,
            order_n=order_n,
            eps=eps,
            K_eq_ref=K_eq_ref,
            theta_B0=theta_B0,
            T0_K=T0_K,
            T_ref_K=T_ref_K,
            E_a=E_a,
            delta_H_rxn=delta_H_rxn,
            sum_theta_Cp=sum_theta_Cp,
            delta_Cp=delta_Cp,
        )

    normalized_inputs: dict[str, Any] = {
        "reaction_type": rxn_type,
        "thermal_mode": thermal_mode,
        "F_A0_mol_s": F_A0,
        "v0_m3_s": v0,
        "C_A0_mol_m3": C_A0,
        "X_target": X_target,
        "k_ref": k_ref,
        "order_n": order_n,
        "epsilon_expansion": eps,
        "K_eq_ref": K_eq_ref,
        "theta_B0": theta_B0,
        "T0_K": T0_K,
        "T_ref_K": T_ref_K,
        "E_a_J_mol": E_a,
        "delta_H_rxn_J_mol": delta_H_rxn,
        "sum_theta_Cp_J_molK": sum_theta_Cp,
        "delta_Cp_J_molK": delta_Cp,
        "n_cstr_series": n_cstr_series,
    }
    if pbr_inputs_norm is not None:
        normalized_inputs["pbr"] = pbr_inputs_norm

    result: dict[str, Any] = {
        "reaction_type": rxn_type,
        "thermal_mode": thermal_mode,
        "feed": {
            "F_A0_mol_s": F_A0,
            "v0_m3_s": v0,
            "C_A0_mol_m3": C_A0,
            "C_A_exit_mol_m3": C_A_exit,
            "X_target": X_target,
            "X_equilibrium": X_eq,
            "neg_rA_inlet_mol_m3s": rate_inlet,
            "neg_rA_exit_mol_m3s": rate_exit,
        },
        "thermal_state": {
            "T_inlet_K": T_inlet,
            "T_exit_K": T_exit,
            "delta_T_K": T_exit - T_inlet,
            "adiabatic_temperature_rise_per_unit_X_K": (-delta_H_rxn / sum_theta_Cp) if thermal_mode == "adiabatic" else 0.0,
        },
        "cstr": {
            "V_cstr_m3": V_cstr,
            "tau_cstr_s": tau_cstr,
            "Damkohler_Da": Da_cstr,
        },
        "pfr": {
            "V_pfr_m3": V_pfr,
            "V_pfr_quadrature_m3": V_pfr_quad,
            "V_pfr_analytical_m3": V_pfr_ana,
            "tau_pfr_s": tau_pfr,
            "Damkohler_Da": Da_pfr,
            "V_cstr_over_V_pfr": V_cstr / V_pfr,
        },
        "n_cstr_series": {
            "N_tanks": n_cstr_series,
            "V_single_tank_m3": V1_series,
            "V_total_m3": V_series_total,
            "V_total_over_V_pfr": V_series_total / V_pfr,
            "V_total_over_V_cstr": V_series_total / V_cstr,
            "stage_conversions": xs_series,
            "convergence_ladder": ladder,
        },
    }
    if pbr_res is not None:
        result["pbr"] = pbr_res

    checks, residuals = _verify_reactor_witness(normalized_inputs, result)
    return _seal_action_response("reactor_cstr_pfr_and_damkohler", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Heat Exchanger LMTD, Bowman/Kern F, epsilon-NTU & 1/U
# ---------------------------------------------------------------------------

_HEATX_ALLOWED_KEYS = frozenset(
    {
        "mode",
        "configuration",
        "n_shell_passes",
        "C_h_W_K",
        "C_c_W_K",
        "m_dot_h_kg_s",
        "cp_h_J_kgK",
        "m_dot_c_kg_s",
        "cp_c_J_kgK",
        "T_hi_K",
        "T_ci_K",
        "T_ho_K",
        "T_co_K",
        "Q_W",
        "U_W_m2K",
        "A_m2",
        "overall_u",
    }
)

_OVERALL_U_ALLOWED_KEYS = frozenset(
    {
        "geometry",
        "h_i_W_m2K",
        "h_o_W_m2K",
        "inside_convection",
        "outside_convection",
        "R_fi_m2K_W",
        "R_fo_m2K_W",
        "wall_thickness_m",
        "k_wall_W_mK",
        "D_i_m",
        "D_o_m",
    }
)

_CONVECTION_ALLOWED_KEYS = frozenset(
    {
        "correlation",
        "Re",
        "Pr",
        "k_W_mK",
        "D_m",
        "heating",
        "f_darcy",
        "laminar_bc",
    }
)

_HEATX_CONFIGS: tuple[str, ...] = (
    "counterflow",
    "parallel_flow",
    "shell_tube_1_2n",
    "shell_tube_2_4n",
    "crossflow_both_unmixed",
    "crossflow_cmax_mixed_cmin_unmixed",
    "crossflow_cmin_mixed_cmax_unmixed",
)


def _compute_nusselt_and_h(spec: Mapping[str, Any], label: str) -> dict[str, Any]:
    _assert_allowed_keys(spec, _CONVECTION_ALLOWED_KEYS, label)
    corr = _assert_strict_str(
        spec.get("correlation", "gnielinski"),
        f"{label}.correlation",
        choices=("gnielinski", "dittus_boelter", "laminar"),
        lower=True,
    )
    Re = _assert_strict_float(_require_key(spec, "Re", label), f"{label}.Re", strictly_gt=0.0, hi=1.0e8)
    Pr = _assert_strict_float(_require_key(spec, "Pr", label), f"{label}.Pr", strictly_gt=0.0, hi=1.0e5)
    k_fluid = _assert_strict_float(_require_key(spec, "k_W_mK", label), f"{label}.k_W_mK", strictly_gt=0.0, hi=500.0)
    D_m = _assert_strict_float(_require_key(spec, "D_m", label), f"{label}.D_m", strictly_gt=0.0, hi=10.0)

    f_darcy_used: float | None = None
    if corr == "gnielinski":
        if not (3000.0 <= Re <= 5.0e6):
            raise ChemProcessOracleError(
                f"Gnielinski correlation requires 3000 <= Re <= 5e6 (got Re={Re}).",
                code="CORRELATION_OUT_OF_RANGE",
            )
        if not (0.5 <= Pr <= 2000.0):
            raise ChemProcessOracleError(
                f"Gnielinski correlation requires 0.5 <= Pr <= 2000 (got Pr={Pr}).",
                code="CORRELATION_OUT_OF_RANGE",
            )
        if spec.get("f_darcy") is not None:
            f_d = _assert_strict_float(spec["f_darcy"], f"{label}.f_darcy", strictly_gt=1.0e-4, hi=0.5)
        else:
            # Petukhov smooth-pipe friction factor
            f_d = (0.790 * math.log(Re) - 1.64) ** -2
        f_darcy_used = f_d
        f8 = f_d / 8.0
        Nu = (f8 * (Re - 1000.0) * Pr) / (1.0 + 12.7 * math.sqrt(f8) * ((Pr ** (2.0 / 3.0)) - 1.0))
    elif corr == "dittus_boelter":
        if Re < 10_000.0:
            raise ChemProcessOracleError(
                f"Dittus-Boelter requires turbulent Re >= 10000 (got Re={Re}).",
                code="CORRELATION_OUT_OF_RANGE",
            )
        if not (0.6 <= Pr <= 160.0):
            raise ChemProcessOracleError(
                f"Dittus-Boelter requires 0.6 <= Pr <= 160 (got Pr={Pr}).",
                code="CORRELATION_OUT_OF_RANGE",
            )
        heating = _assert_strict_bool(spec.get("heating", True), f"{label}.heating")
        n_pr = 0.4 if heating else 0.3
        Nu = 0.023 * (Re ** 0.8) * (Pr ** n_pr)
    else:
        if Re >= 2300.0:
            raise ChemProcessOracleError(
                f"Laminar correlation requires Re < 2300 (got Re={Re}).",
                code="CORRELATION_OUT_OF_RANGE",
            )
        bc = _assert_strict_str(
            spec.get("laminar_bc", "constant_wall_temp"),
            f"{label}.laminar_bc",
            choices=("constant_wall_temp", "constant_heat_flux"),
            lower=True,
        )
        Nu = 3.66 if bc == "constant_wall_temp" else 4.36

    h_val = Nu * k_fluid / D_m
    return {
        "correlation": corr,
        "Re": Re,
        "Pr": Pr,
        "k_W_mK": k_fluid,
        "D_m": D_m,
        "heating": bool(spec.get("heating", True)) if corr == "dittus_boelter" else None,
        "laminar_bc": str(spec.get("laminar_bc", "constant_wall_temp")).lower() if corr == "laminar" else None,
        "f_darcy": f_darcy_used,
        "Nu": Nu,
        "h_W_m2K": h_val,
    }


def _compute_overall_u_network(spec: Mapping[str, Any]) -> tuple[float, dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(spec, _OVERALL_U_ALLOWED_KEYS, "overall_u")
    geom = _assert_strict_str(
        spec.get("geometry", "planar"),
        "overall_u.geometry",
        choices=("planar", "cylindrical"),
        lower=True,
    )
    in_conv: dict[str, Any] | None = None
    out_conv: dict[str, Any] | None = None

    if spec.get("inside_convection") is not None:
        if spec.get("h_i_W_m2K") is not None:
            raise ChemProcessOracleError("Specify either 'h_i_W_m2K' or 'inside_convection', not both.", code="CONFLICTING_PARAMETERS")
        in_conv = _compute_nusselt_and_h(_assert_mapping(spec["inside_convection"], "overall_u.inside_convection"), "overall_u.inside_convection")
        h_i = float(in_conv["h_W_m2K"])
    else:
        h_i = _assert_strict_float(_require_key(spec, "h_i_W_m2K", "overall_u"), "overall_u.h_i_W_m2K", strictly_gt=0.0, hi=1.0e7)

    if spec.get("outside_convection") is not None:
        if spec.get("h_o_W_m2K") is not None:
            raise ChemProcessOracleError("Specify either 'h_o_W_m2K' or 'outside_convection', not both.", code="CONFLICTING_PARAMETERS")
        out_conv = _compute_nusselt_and_h(_assert_mapping(spec["outside_convection"], "overall_u.outside_convection"), "overall_u.outside_convection")
        h_o = float(out_conv["h_W_m2K"])
    else:
        h_o = _assert_strict_float(_require_key(spec, "h_o_W_m2K", "overall_u"), "overall_u.h_o_W_m2K", strictly_gt=0.0, hi=1.0e7)

    R_fi = _assert_strict_float(spec.get("R_fi_m2K_W", 0.0), "overall_u.R_fi_m2K_W", lo=0.0, hi=1.0)
    R_fo = _assert_strict_float(spec.get("R_fo_m2K_W", 0.0), "overall_u.R_fo_m2K_W", lo=0.0, hi=1.0)
    k_wall = _assert_strict_float(spec.get("k_wall_W_mK", 45.0), "overall_u.k_wall_W_mK", strictly_gt=0.0, hi=1.0e4)

    norm_u: dict[str, Any] = {
        "geometry": geom,
        "h_i_W_m2K": h_i,
        "h_o_W_m2K": h_o,
        "R_fi_m2K_W": R_fi,
        "R_fo_m2K_W": R_fo,
        "k_wall_W_mK": k_wall,
    }
    if in_conv is not None:
        norm_u["inside_convection"] = in_conv
    if out_conv is not None:
        norm_u["outside_convection"] = out_conv

    if geom == "planar":
        t_wall = _assert_strict_float(spec.get("wall_thickness_m", 0.002), "overall_u.wall_thickness_m", lo=0.0, hi=1.0)
        norm_u["wall_thickness_m"] = t_wall
        r_conv_i = 1.0 / h_i
        r_foul_i = R_fi
        r_wall = t_wall / k_wall
        r_foul_o = R_fo
        r_conv_o = 1.0 / h_o
    else:
        D_i = _assert_strict_float(_require_key(spec, "D_i_m", "cylindrical overall_u"), "overall_u.D_i_m", strictly_gt=0.0, hi=10.0)
        D_o = _assert_strict_float(_require_key(spec, "D_o_m", "cylindrical overall_u"), "overall_u.D_o_m", strictly_gt=D_i, hi=10.0)
        norm_u["D_i_m"] = D_i
        norm_u["D_o_m"] = D_o
        ratio = D_o / D_i
        r_conv_i = ratio / h_i
        r_foul_i = ratio * R_fi
        r_wall = (D_o * math.log(ratio)) / (2.0 * k_wall)
        r_foul_o = R_fo
        r_conv_o = 1.0 / h_o

    r_clean = r_conv_i + r_wall + r_conv_o
    r_total = r_clean + r_foul_i + r_foul_o
    U_clean = 1.0 / r_clean
    U_fouled = 1.0 / r_total
    u_res = {
        "geometry": geom,
        "U_fouled_W_m2K": U_fouled,
        "U_clean_W_m2K": U_clean,
        "R_total_m2K_W": r_total,
        "R_clean_m2K_W": r_clean,
        "fouling_overdesign_fraction": (U_clean / U_fouled) - 1.0,
        "resistances_m2K_W": {
            "inside_convection": r_conv_i,
            "inside_fouling": r_foul_i,
            "wall_conduction": r_wall,
            "outside_fouling": r_foul_o,
            "outside_convection": r_conv_o,
        },
        "inside_convection": in_conv,
        "outside_convection": out_conv,
    }
    return U_fouled, norm_u, u_res


def _lmtd_stable(dt1: float, dt2: float) -> float:
    """Exact LMTD with cancellation-free Taylor limit as dt1 -> dt2."""
    if dt1 <= 0.0 or dt2 <= 0.0:
        raise ChemProcessOracleError(
            f"LMTD requires positive terminal temperature differences (dT1={dt1:.6g}, dT2={dt2:.6g}).",
            code="TEMPERATURE_CROSS",
        )
    rel = abs(dt1 - dt2) / max(dt1, dt2)
    if rel < 1.0e-7:
        delta = (dt1 - dt2) / dt2
        return dt2 * (1.0 + 0.5 * delta - (delta * delta) / 12.0 + (delta ** 3) / 24.0)
    return (dt1 - dt2) / math.log(dt1 / dt2)


def _eps_crossflow_both_unmixed(ntu: float, cr: float) -> float:
    """Exact Nusselt (1930) / Mason (1954) series via regularized incomplete gamma."""
    if ntu <= 0.0:
        return 0.0
    if ntu > 500.0:
        raise ChemProcessOracleError("NTU exceeds maximum supported bound (500) for exact unmixed crossflow series.", code="NTU_OUT_OF_RANGE")
    if cr < 1.0e-12:
        return -math.expm1(-ntu)
    s = 0.0
    m = 0
    max_m = max(120, int(max(ntu, cr * ntu) * 6.0) + 120)
    while m < max_m:
        t = float(gammainc(m + 1, ntu)) * float(gammainc(m + 1, cr * ntu))
        s += t
        if m > max(ntu, cr * ntu) + 10.0 and t <= 1.0e-16 * max(1.0, s):
            break
        m += 1
    return min(1.0, s / (cr * ntu))


def _effectiveness_from_ntu(config: str, ntu: float, cr: float, n_shells: int = 1) -> float:
    """Exact epsilon(NTU, Cr) with cancellation-free Cr -> 0 and Cr -> 1 limits."""
    if ntu <= 0.0:
        return 0.0
    if config == "counterflow":
        if abs(1.0 - cr) < 1.0e-7:
            d = 1.0 - cr
            base = ntu / (1.0 + ntu)
            # First-order exact derivative around Cr = 1: d(eps)/d(Cr) = -0.5 * ntu^2 / (1 + ntu)^2
            return base + 0.5 * (ntu * ntu / ((1.0 + ntu) ** 2)) * d
        ex = math.exp(-ntu * (1.0 - cr))
        return (1.0 - ex) / (1.0 - cr * ex)
    if config == "parallel_flow":
        return (-math.expm1(-ntu * (1.0 + cr))) / (1.0 + cr)
    if config in ("shell_tube_1_2n", "shell_tube_2_4n"):
        ns = 1 if config == "shell_tube_1_2n" else n_shells
        ntu_1 = ntu / float(ns)
        gamma = math.sqrt(1.0 + cr * cr)
        # coth(z) = (1 + e^-2z) / (1 - e^-2z)
        z = 0.5 * ntu_1 * gamma
        if z > 350.0:
            coth_z = 1.0
        else:
            e_m2z = math.exp(-2.0 * z)
            coth_z = (1.0 + e_m2z) / (-math.expm1(-2.0 * z))
        eps_1 = 2.0 / (1.0 + cr + gamma * coth_z)
        if ns == 1:
            return eps_1
        if abs(1.0 - cr) < 1.0e-8:
            return (ns * eps_1) / (1.0 + (ns - 1.0) * eps_1)
        ratio = (1.0 - eps_1 * cr) / (1.0 - eps_1)
        r_ns = ratio ** ns
        return (r_ns - 1.0) / (r_ns - cr)
    if config == "crossflow_cmax_mixed_cmin_unmixed":
        if cr < 1.0e-12:
            return -math.expm1(-ntu)
        return (-math.expm1(-cr * (-math.expm1(-ntu)))) / cr
    if config == "crossflow_cmin_mixed_cmax_unmixed":
        if cr < 1.0e-12:
            return -math.expm1(-ntu)
        return -math.expm1(-(-math.expm1(-cr * ntu)) / cr)
    if config == "crossflow_both_unmixed":
        return _eps_crossflow_both_unmixed(ntu, cr)
    raise ChemProcessOracleError(f"Unsupported heat exchanger configuration {config!r}.", code="INVALID_CHOICE")


def _max_effectiveness(config: str, cr: float, n_shells: int = 1) -> float:
    if config in ("counterflow", "crossflow_both_unmixed"):
        return 1.0
    if config == "parallel_flow":
        return 1.0 / (1.0 + cr)
    if config == "crossflow_cmax_mixed_cmin_unmixed":
        return (-math.expm1(-cr)) / cr if cr > 1.0e-12 else 1.0
    if config == "crossflow_cmin_mixed_cmax_unmixed":
        return -math.expm1(-1.0 / cr) if cr > 1.0e-12 else 1.0
    if config in ("shell_tube_1_2n", "shell_tube_2_4n"):
        ns = 1 if config == "shell_tube_1_2n" else n_shells
        eps1_max = 2.0 / (1.0 + cr + math.sqrt(1.0 + cr * cr))
        if ns == 1:
            return eps1_max
        if abs(1.0 - cr) < 1.0e-8:
            return (ns * eps1_max) / (1.0 + (ns - 1.0) * eps1_max)
        r_ns = ((1.0 - eps1_max * cr) / (1.0 - eps1_max)) ** ns
        return (r_ns - 1.0) / (r_ns - cr)
    return 1.0


def _ntu_from_effectiveness(config: str, eps: float, cr: float, n_shells: int = 1) -> float:
    """Exact inverse NTU(epsilon, Cr) with closed-form where elementary, Brent for unmixed crossflow."""
    eps_max = _max_effectiveness(config, cr, n_shells)
    if not (0.0 < eps < eps_max - 1.0e-12):
        raise ChemProcessOracleError(
            f"Requested effectiveness eps={eps:.6f} exceeds thermodynamic/configuration asymptote eps_max={eps_max:.6f} for {config}.",
            code="EFFECTIVENESS_EXCEEDS_ASYMPTOTE",
        )
    if config == "counterflow":
        if abs(1.0 - cr) < 1.0e-7:
            return eps / (1.0 - eps)
        return math.log((1.0 - eps * cr) / (1.0 - eps)) / (1.0 - cr)
    if config == "parallel_flow":
        return -math.log1p(-eps * (1.0 + cr)) / (1.0 + cr)
    if config in ("shell_tube_1_2n", "shell_tube_2_4n"):
        ns = 1 if config == "shell_tube_1_2n" else n_shells
        if ns == 1:
            eps_1 = eps
        elif abs(1.0 - cr) < 1.0e-8:
            eps_1 = eps / (ns - (ns - 1.0) * eps)
        else:
            w_fac = ((1.0 - eps * cr) / (1.0 - eps)) ** (1.0 / ns)
            eps_1 = (w_fac - 1.0) / (w_fac - cr)
        gamma = math.sqrt(1.0 + cr * cr)
        E_val = (2.0 / eps_1 - (1.0 + cr)) / gamma
        if E_val <= 1.0:
            raise ChemProcessOracleError("TEMA E shell-and-tube sizing hit temperature-cross asymptote (E <= 1).", code="TEMPERATURE_CROSS")
        return float(ns) * (-math.log((E_val - 1.0) / (E_val + 1.0)) / gamma)
    if config == "crossflow_cmax_mixed_cmin_unmixed":
        if cr < 1.0e-12:
            return -math.log1p(-eps)
        inner = 1.0 + math.log1p(-cr * eps) / cr
        return -math.log(inner)
    if config == "crossflow_cmin_mixed_cmax_unmixed":
        if cr < 1.0e-12:
            return -math.log1p(-eps)
        return -math.log1p(cr * math.log1p(-eps)) / cr
    if config == "crossflow_both_unmixed":
        hi = 1.0
        while _eps_crossflow_both_unmixed(hi, cr) < eps and hi < 200.0:
            hi *= 2.0
        if _eps_crossflow_both_unmixed(hi, cr) < eps:
            raise ChemProcessOracleError("Crossflow unmixed NTU exceeded solver bound (NTU > 200).", code="NTU_OUT_OF_RANGE")
        return float(brentq(lambda n: _eps_crossflow_both_unmixed(n, cr) - eps, 1.0e-12, hi, xtol=1.0e-13, rtol=1.0e-13, maxiter=200))
    raise ChemProcessOracleError(f"Unsupported heat exchanger configuration {config!r}.", code="INVALID_CHOICE")


def _bowman_kern_F_factor(P: float, R: float, n_shells: int = 1) -> float:
    """Exact Bowman-Mueller-Nagle / Kern multi-pass shell-and-tube LMTD correction factor F."""
    if P <= 0.0:
        return 1.0
    if n_shells > 1:
        if abs(R - 1.0) < 1.0e-8:
            P1 = P / (n_shells - (n_shells - 1.0) * P)
        else:
            w = ((1.0 - P * R) / (1.0 - P)) ** (1.0 / n_shells)
            P1 = (1.0 - w) / (R - w)
    else:
        P1 = P
    S = math.sqrt(R * R + 1.0)
    # Cancellation-free R + 1 - S == 1 - 1 / (R + S) for large R
    r_plus_1_minus_s = 1.0 - 1.0 / (R + S)
    num_arg = 2.0 - P1 * r_plus_1_minus_s
    den_arg = 2.0 - P1 * (R + 1.0 + S)
    if num_arg <= 0.0 or den_arg <= 0.0:
        raise ChemProcessOracleError("Bowman/Kern F-factor undefined (temperature cross asymptote reached).", code="TEMPERATURE_CROSS")
    ln_den = math.log(num_arg / den_arg)
    if abs(R - 1.0) < 1.0e-8:
        return (math.sqrt(2.0) * (P1 / (1.0 - P1))) / ln_den
    return (S * math.log((1.0 - P1) / (1.0 - R * P1))) / ((R - 1.0) * ln_den)


def _verify_heat_exchanger_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    config = str(inputs["configuration"])
    n_shells = int(inputs["n_shell_passes"])
    C_h = float(inputs["C_h_W_K"])
    C_c = float(inputs["C_c_W_K"])
    T_hi = float(inputs["T_hi_K"])
    T_ci = float(inputs["T_ci_K"])
    U = float(inputs["U_W_m2K"])

    th = result["thermal_solution"]
    A = float(th["A_m2"])
    Q = float(th["Q_W"])
    T_ho = float(th["T_ho_K"])
    T_co = float(th["T_co_K"])
    eps_rep = float(th["effectiveness_epsilon"])
    ntu_rep = float(th["NTU"])
    lmtd_cf = float(th["LMTD_counterflow_K"])
    F_rep = float(th["F_correction_factor"])

    # 1. First-Law enthalpy balance (exact cancellation-free dT + ULP-safe outlet temp closure)
    dT_h_rep = float(th["dT_hot_K"])
    dT_c_rep = float(th["dT_cold_K"])
    first_law_dt_err = max(
        abs(Q - C_h * dT_h_rep) / max(1.0, abs(Q)),
        abs(Q - C_c * dT_c_rep) / max(1.0, abs(Q)),
    )
    t_out_consistency_ok = bool(
        abs(T_ho - (T_hi - Q / C_h)) <= max(1.0e-11, 1.0e-13 * T_hi)
        and abs(T_co - (T_ci + Q / C_c)) <= max(1.0e-11, 1.0e-13 * T_ci)
        and abs(Q - C_h * (T_hi - T_ho)) <= max(1.0e-11 * max(1.0, abs(Q)), 1.0e-13 * C_h * T_hi)
        and abs(Q - C_c * (T_co - T_ci)) <= max(1.0e-11 * max(1.0, abs(Q)), 1.0e-13 * C_c * T_ci)
    )
    first_law_err = first_law_dt_err

    # 2. Independent epsilon-NTU recomputation & crossflow reciprocity check
    C_min = min(C_h, C_c)
    C_max = max(C_h, C_c)
    Cr = C_min / C_max
    ntu_ind = U * A / C_min
    eps_ind = _effectiveness_from_ntu(config, ntu_ind, Cr, n_shells)
    q_eps_ind = eps_ind * C_min * (T_hi - T_ci)
    eps_ntu_err = max(
        abs(ntu_rep - ntu_ind) / max(1.0e-12, ntu_ind),
        abs(eps_rep - eps_ind) / max(1.0e-12, eps_ind),
        abs(Q - q_eps_ind) / max(1.0, abs(Q)),
    )
    if config == "crossflow_both_unmixed" and Cr > 1.0e-9:
        # Exact Mason reciprocity symmetry: eps(NTU, Cr) == (1/Cr) * eps(Cr*NTU, 1/Cr)
        eps_recip = _eps_crossflow_both_unmixed(Cr * ntu_ind, 1.0 / Cr) / Cr
        eps_ntu_err = max(eps_ntu_err, abs(eps_ind - eps_recip) / max(1.0e-12, eps_ind))

    # 3. Independent LMTD & F-factor vs epsilon-NTU equivalence: Q == U * A * F * LMTD_cf
    dt1 = T_hi - T_co
    dt2 = T_ho - T_ci
    lmtd_cf_ind = _lmtd_stable(dt1, dt2)
    lmtd_err = abs(lmtd_cf - lmtd_cf_ind) / max(1.0e-12, lmtd_cf_ind)
    q_lmtd = U * A * F_rep * lmtd_cf_ind
    lmtd_vs_ntu_err = abs(Q - q_lmtd) / max(1.0, abs(Q))

    # Independent Bowman/Kern F check for TEMA E shell-and-tube
    f_bowman_err = 0.0
    if config in ("shell_tube_1_2n", "shell_tube_2_4n"):
        P_ind = (Q / C_c) / (T_hi - T_ci)
        R_ind = C_c / C_h
        F_ind = _bowman_kern_F_factor(P_ind, R_ind, n_shells)
        f_bowman_err = abs(F_rep - F_ind) / max(1.0e-12, F_ind)
    elif config == "counterflow":
        f_bowman_err = abs(F_rep - 1.0)
    elif config == "parallel_flow":
        lmtd_pf_ind = _lmtd_stable(T_hi - T_ci, T_ho - T_co)
        f_bowman_err = abs(F_rep - (lmtd_pf_ind / lmtd_cf_ind))

    # 4. Second-Law entropy generation S_gen = C_h*ln(1 - dT_h/T_hi) + C_c*ln(1 + dT_c/T_ci) >= 0
    s_gen = C_h * math.log1p(-(Q / C_h) / T_hi) + C_c * math.log1p((Q / C_c) / T_ci)
    s_gen_rep = float(th["entropy_generation_W_K"])
    s_gen_err = abs(s_gen - s_gen_rep) / max(1.0, abs(s_gen))
    second_law_ok = bool(s_gen >= -1.0e-11 and s_gen_err < 1.0e-11)

    checks: dict[str, bool] = {
        "first_law_enthalpy_balance": bool(first_law_err < 1.0e-12 and t_out_consistency_ok),
        "epsilon_ntu_exact": bool(eps_ntu_err < 1.0e-11),
        "lmtd_equals_epsilon_ntu": bool(lmtd_err < 1.0e-12 and lmtd_vs_ntu_err < 1.0e-10),
        "f_correction_factor_exact": bool(f_bowman_err < 1.0e-11),
        "second_law_entropy_nonnegative": second_law_ok,
    }
    residuals: dict[str, float] = {
        "first_law_rel_err": first_law_err,
        "epsilon_ntu_rel_err": eps_ntu_err,
        "lmtd_rel_err": lmtd_err,
        "lmtd_vs_ntu_rel_err": lmtd_vs_ntu_err,
        "f_factor_rel_err": f_bowman_err,
        "entropy_generation_W_K": s_gen,
    }

    # 5. Independent 1/U thermal-resistance & Nusselt verification if overall_u supplied
    if "overall_u" in inputs and inputs["overall_u"] is not None:
        u_in = inputs["overall_u"]
        u_out = result["overall_u"]
        geom = str(u_in["geometry"])
        h_i = float(u_in["h_i_W_m2K"])
        h_o = float(u_in["h_o_W_m2K"])
        R_fi = float(u_in["R_fi_m2K_W"])
        R_fo = float(u_in["R_fo_m2K_W"])
        k_w = float(u_in["k_wall_W_mK"])
        if geom == "planar":
            r_tot_ind = 1.0 / h_i + R_fi + float(u_in["wall_thickness_m"]) / k_w + R_fo + 1.0 / h_o
        else:
            ratio = float(u_in["D_o_m"]) / float(u_in["D_i_m"])
            r_tot_ind = ratio / h_i + ratio * R_fi + (float(u_in["D_o_m"]) * math.log(ratio)) / (2.0 * k_w) + R_fo + 1.0 / h_o
        u_ind = 1.0 / r_tot_ind
        u_rel = abs(float(u_out["U_fouled_W_m2K"]) - u_ind) / max(1.0e-12, u_ind)
        checks["overall_u_resistance_network_exact"] = bool(u_rel < 1.0e-12 and abs(U - u_ind) / u_ind < 1.0e-12)
        residuals["overall_u_rel_err"] = u_rel

    return checks, residuals


def solve_heat_exchanger_lmtd_and_ntu(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _HEATX_ALLOWED_KEYS, "heat_exchanger_lmtd_and_ntu")
    mode = _assert_strict_str(params.get("mode", "rating"), "mode", choices=("rating", "sizing"), lower=True)
    config = _assert_strict_str(
        params.get("configuration", "counterflow"),
        "configuration",
        choices=_HEATX_CONFIGS,
        lower=True,
    )
    if config == "shell_tube_2_4n":
        n_shells = _assert_strict_int(params.get("n_shell_passes", 2), "n_shell_passes", lo=2, hi=MAX_SHELL_PASSES)
    else:
        n_shells = _assert_strict_int(params.get("n_shell_passes", 1), "n_shell_passes", lo=1, hi=1)

    # Heat capacity rates C_h and C_c
    if params.get("C_h_W_K") is not None:
        C_h = _assert_strict_float(params["C_h_W_K"], "C_h_W_K", strictly_gt=0.0, hi=1.0e12)
    else:
        mh = _assert_strict_float(_require_key(params, "m_dot_h_kg_s", "heat_exchanger"), "m_dot_h_kg_s", strictly_gt=0.0, hi=1.0e7)
        cph = _assert_strict_float(_require_key(params, "cp_h_J_kgK", "heat_exchanger"), "cp_h_J_kgK", strictly_gt=0.0, hi=1.0e6)
        C_h = mh * cph

    if params.get("C_c_W_K") is not None:
        C_c = _assert_strict_float(params["C_c_W_K"], "C_c_W_K", strictly_gt=0.0, hi=1.0e12)
    else:
        mc = _assert_strict_float(_require_key(params, "m_dot_c_kg_s", "heat_exchanger"), "m_dot_c_kg_s", strictly_gt=0.0, hi=1.0e7)
        cpc = _assert_strict_float(_require_key(params, "cp_c_J_kgK", "heat_exchanger"), "cp_c_J_kgK", strictly_gt=0.0, hi=1.0e6)
        C_c = mc * cpc

    T_hi = _assert_strict_float(_require_key(params, "T_hi_K", "heat_exchanger"), "T_hi_K", strictly_gt=1.0, hi=5000.0)
    T_ci = _assert_strict_float(_require_key(params, "T_ci_K", "heat_exchanger"), "T_ci_K", strictly_gt=1.0, hi=5000.0)
    if T_hi <= T_ci:
        raise ChemProcessOracleError(f"Hot inlet T_hi_K ({T_hi}) must exceed cold inlet T_ci_K ({T_ci}).", code="INVALID_TEMPERATURES")

    # Overall heat transfer coefficient U
    norm_u: dict[str, Any] | None = None
    u_res: dict[str, Any] | None = None
    if params.get("overall_u") is not None:
        if params.get("U_W_m2K") is not None:
            raise ChemProcessOracleError("Specify either 'U_W_m2K' or 'overall_u', not both.", code="CONFLICTING_PARAMETERS")
        U, norm_u, u_res = _compute_overall_u_network(_assert_mapping(params["overall_u"], "overall_u"))
    else:
        U = _assert_strict_float(_require_key(params, "U_W_m2K", "heat_exchanger"), "U_W_m2K", strictly_gt=0.0, hi=1.0e7)

    C_min = min(C_h, C_c)
    C_max = max(C_h, C_c)
    Cr = C_min / C_max
    Q_max = C_min * (T_hi - T_ci)

    if mode == "rating":
        A = _assert_strict_float(_require_key(params, "A_m2", "rating mode"), "A_m2", strictly_gt=0.0, hi=1.0e7)
        NTU = U * A / C_min
        eps = _effectiveness_from_ntu(config, NTU, Cr, n_shells)
        Q = eps * Q_max
        T_ho = T_hi - Q / C_h
        T_co = T_ci + Q / C_c
    else:
        spec_count = sum(params.get(k) is not None for k in ("T_ho_K", "T_co_K", "Q_W"))
        if spec_count != 1:
            raise ChemProcessOracleError(
                "Sizing mode requires exactly one thermal target among 'T_ho_K', 'T_co_K', or 'Q_W'.",
                code="INVALID_SIZING_TARGET",
            )
        if params.get("T_ho_K") is not None:
            T_ho = _assert_strict_float(params["T_ho_K"], "T_ho_K", strictly_gt=T_ci, strictly_lt=T_hi)
            Q = C_h * (T_hi - T_ho)
            T_co = T_ci + Q / C_c
        elif params.get("T_co_K") is not None:
            T_co = _assert_strict_float(params["T_co_K"], "T_co_K", strictly_gt=T_ci, strictly_lt=T_hi)
            Q = C_c * (T_co - T_ci)
            T_ho = T_hi - Q / C_h
        else:
            Q = _assert_strict_float(params["Q_W"], "Q_W", strictly_gt=0.0, strictly_lt=Q_max)
            T_ho = T_hi - Q / C_h
            T_co = T_ci + Q / C_c
        if T_ho <= T_ci or T_co >= T_hi:
            raise ChemProcessOracleError("Sizing target violates Second Law (outlet crosses opposite inlet).", code="TEMPERATURE_CROSS")
        eps = Q / Q_max
        NTU = _ntu_from_effectiveness(config, eps, Cr, n_shells)
        A = NTU * C_min / U

    # Compute exact LMTD_cf and configuration F correction factor (cancellation-free for Cr -> 0)
    dT_hot = Q / C_h
    dT_cold = Q / C_c
    dt1 = T_hi - T_co
    dt2 = T_ho - T_ci
    lmtd_cf = _lmtd_stable(dt1, dt2)
    P_val = dT_cold / (T_hi - T_ci)
    R_val = C_c / C_h

    lmtd_pf: float | None = None
    if config == "counterflow":
        F_factor = 1.0
    elif config == "parallel_flow":
        lmtd_pf = _lmtd_stable(T_hi - T_ci, T_ho - T_co)
        F_factor = lmtd_pf / lmtd_cf
    elif config in ("shell_tube_1_2n", "shell_tube_2_4n"):
        F_factor = _bowman_kern_F_factor(P_val, R_val, n_shells)
    else:
        ntu_cf = _ntu_from_effectiveness("counterflow", eps, Cr, 1)
        F_factor = ntu_cf / NTU

    s_gen = C_h * math.log1p(-dT_hot / T_hi) + C_c * math.log1p(dT_cold / T_ci)

    normalized_inputs: dict[str, Any] = {
        "mode": mode,
        "configuration": config,
        "n_shell_passes": n_shells,
        "C_h_W_K": C_h,
        "C_c_W_K": C_c,
        "T_hi_K": T_hi,
        "T_ci_K": T_ci,
        "U_W_m2K": U,
        "A_m2": A,
    }
    if norm_u is not None:
        normalized_inputs["overall_u"] = norm_u

    result: dict[str, Any] = {
        "mode": mode,
        "configuration": config,
        "n_shell_passes": n_shells,
        "capacity_rates": {
            "C_h_W_K": C_h,
            "C_c_W_K": C_c,
            "C_min_W_K": C_min,
            "C_max_W_K": C_max,
            "C_r": Cr,
            "limiting_fluid": "hot" if C_h <= C_c else "cold",
            "Q_max_W": Q_max,
        },
        "thermal_solution": {
            "Q_W": Q,
            "U_W_m2K": U,
            "A_m2": A,
            "UA_W_K": U * A,
            "T_hi_K": T_hi,
            "T_ho_K": T_ho,
            "T_ci_K": T_ci,
            "T_co_K": T_co,
            "dT_hot_K": dT_hot,
            "dT_cold_K": dT_cold,
            "dT1_K": dt1,
            "dT2_K": dt2,
            "LMTD_counterflow_K": lmtd_cf,
            "LMTD_parallel_flow_K": lmtd_pf,
            "P_temperature_effectiveness": P_val,
            "R_capacity_ratio": R_val,
            "F_correction_factor": F_factor,
            "LMTD_effective_K": F_factor * lmtd_cf,
            "NTU": NTU,
            "effectiveness_epsilon": eps,
            "effectiveness_asymptote_max": _max_effectiveness(config, Cr, n_shells),
            "Q_from_LMTD_W": U * A * F_factor * lmtd_cf,
            "entropy_generation_W_K": s_gen,
        },
    }
    if u_res is not None:
        result["overall_u"] = u_res

    checks, residuals = _verify_heat_exchanger_witness(normalized_inputs, result)
    return _seal_action_response("heat_exchanger_lmtd_and_ntu", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Pump Affinity, NPSH, Operating Point & Compressible Pipes
# ---------------------------------------------------------------------------

_PUMP_PIPE_ALLOWED_KEYS = frozenset({"pump", "compressible_pipe"})

_PUMP_ALLOWED_KEYS = frozenset(
    {
        "N1_rpm",
        "N2_rpm",
        "D1_m",
        "D2_m",
        "Q1_m3_s",
        "H1_m",
        "eta_pump",
        "rho_kg_m3",
        "rho2_kg_m3",
        "a0_m",
        "a1_s_m2",
        "a2_s2_m5",
        "H_static_m",
        "K_sys_s2_m5",
        "pipe_L_m",
        "pipe_D_m",
        "pipe_roughness_m",
        "pipe_sum_K_minor",
        "mu_Pa_s",
        "P_suction_Pa",
        "P_vapor_Pa",
        "z_suction_m",
        "h_f_suction_m",
        "NPSH_r_m",
    }
)

_COMP_PIPE_ALLOWED_KEYS = frozenset(
    {
        "flow_model",
        "gamma",
        "R_specific_J_kgK",
        "M1",
        "f_darcy",
        "L_m",
        "D_m",
        "p1_Pa",
        "T1_K",
    }
)


def _colebrook_darcy_f(Re: float, rel_rough: float) -> float:
    """Exact Colebrook-White Darcy friction factor solved via Brent."""
    if Re < 2300.0:
        return 64.0 / Re
    # Initial Haaland estimate for bracketing
    inv_sqrt_h = -1.8 * math.log10((rel_rough / 3.7) ** 1.11 + 6.9 / Re)
    f0 = 1.0 / (inv_sqrt_h * inv_sqrt_h)

    def _cw(f: float) -> float:
        sf = math.sqrt(f)
        return 1.0 / sf + 2.0 * math.log10(rel_rough / 3.7 + 2.51 / (Re * sf))

    lo = max(1.0e-5, f0 * 0.25)
    hi = min(1.0, f0 * 4.0)
    while _cw(lo) < 0.0 and lo > 1.0e-7:
        lo *= 0.5
    while _cw(hi) > 0.0 and hi < 2.0:
        hi *= 1.5
    return float(brentq(_cw, lo, hi, xtol=1.0e-14, rtol=1.0e-14, maxiter=200))


def _fanno_phi(M: float, gamma: float) -> float:
    """Exact Fanno friction parameter f_D * L* / D."""
    m2 = M * M
    term1 = (1.0 - m2) / (gamma * m2)
    term2 = ((gamma + 1.0) / (2.0 * gamma)) * math.log(((gamma + 1.0) * m2) / (2.0 + (gamma - 1.0) * m2))
    return term1 + term2


def _fanno_ratios(M: float, gamma: float) -> dict[str, float]:
    """Exact Fanno state ratios relative to sonic (*) reference state."""
    m2 = M * M
    gp1 = gamma + 1.0
    gm1 = gamma - 1.0
    denom = 2.0 + gm1 * m2
    T_ratio = gp1 / denom
    p_ratio = (1.0 / M) * math.sqrt(T_ratio)
    rho_ratio = (1.0 / M) * math.sqrt(denom / gp1)
    V_ratio = M * math.sqrt(T_ratio)
    p0_ratio = (1.0 / M) * ((denom / gp1) ** (gp1 / (2.0 * gm1)))
    return {
        "T_over_T_star": T_ratio,
        "p_over_p_star": p_ratio,
        "rho_over_rho_star": rho_ratio,
        "V_over_V_star": V_ratio,
        "p0_over_p0_star": p0_ratio,
    }


def _isothermal_phi(M: float, gamma: float) -> float:
    """Exact isothermal compressible duct friction parameter f_D * L_max / D."""
    gm2 = gamma * M * M
    return (1.0 - gm2) / gm2 + math.log(gm2)


def _solve_pump_block(p_raw: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(p_raw, _PUMP_ALLOWED_KEYS, "pump")
    N1 = _assert_strict_float(p_raw.get("N1_rpm", 1750.0), "pump.N1_rpm", strictly_gt=0.0, hi=1.0e6)
    N2 = _assert_strict_float(p_raw.get("N2_rpm", N1), "pump.N2_rpm", strictly_gt=0.0, hi=1.0e6)
    D1 = _assert_strict_float(p_raw.get("D1_m", 0.25), "pump.D1_m", strictly_gt=0.0, hi=10.0)
    D2 = _assert_strict_float(p_raw.get("D2_m", D1), "pump.D2_m", strictly_gt=0.0, hi=10.0)
    rho1 = _assert_strict_float(p_raw.get("rho_kg_m3", 998.0), "pump.rho_kg_m3", strictly_gt=10.0, hi=2.5e4)
    rho2 = _assert_strict_float(p_raw.get("rho2_kg_m3", rho1), "pump.rho2_kg_m3", strictly_gt=10.0, hi=2.5e4)
    eta = _assert_strict_float(p_raw.get("eta_pump", 0.78), "pump.eta_pump", strictly_gt=0.05, hi=1.0)

    s_ratio = N2 / N1
    d_ratio = D2 / D1
    rho_ratio = rho2 / rho1

    # 1. Affinity laws homologous point scaling
    Q1 = _assert_strict_float(p_raw.get("Q1_m3_s", 0.05), "pump.Q1_m3_s", strictly_gt=0.0, hi=1.0e4)
    H1 = _assert_strict_float(p_raw.get("H1_m", 40.0), "pump.H1_m", strictly_gt=0.0, hi=1.0e5)
    P_hyd1 = rho1 * G_STANDARD_MPS2 * Q1 * H1
    P_shaft1 = P_hyd1 / eta

    Q2_aff = Q1 * s_ratio * (d_ratio ** 3)
    H2_aff = H1 * (s_ratio ** 2) * (d_ratio ** 2)
    P_hyd2_aff = P_hyd1 * rho_ratio * (s_ratio ** 3) * (d_ratio ** 5)
    P_shaft2_aff = P_shaft1 * rho_ratio * (s_ratio ** 3) * (d_ratio ** 5)

    # 2. Pump curve vs System curve operating-point intersection (at speed N2, impeller D2)
    # Default pump curve at N1 anchored through (Q1, H1) if not explicitly provided
    a0_1 = _assert_strict_float(p_raw.get("a0_m", H1 * 1.25), "pump.a0_m", strictly_gt=0.0, hi=1.0e5)
    a1_1 = _assert_strict_float(p_raw.get("a1_s_m2", 0.0), "pump.a1_s_m2", lo=0.0, hi=1.0e8)
    default_a2 = max(1.0e-6, (a0_1 - H1 - a1_1 * Q1) / (Q1 * Q1))
    a2_1 = _assert_strict_float(p_raw.get("a2_s2_m5", default_a2), "pump.a2_s2_m5", strictly_gt=0.0, hi=1.0e12)

    # Transform quadratic pump curve via exact affinity laws:
    # H2(Q) = s^2*d^2*a0 - (s/d)*a1*Q - (1/d^4)*a2*Q^2
    a0_2 = (s_ratio ** 2) * (d_ratio ** 2) * a0_1
    a1_2 = (s_ratio / d_ratio) * a1_1
    a2_2 = a2_1 / (d_ratio ** 4)

    H_static = _assert_strict_float(p_raw.get("H_static_m", 0.35 * a0_2), "pump.H_static_m", lo=-1.0e4, hi=1.0e5)
    if a0_2 <= H_static:
        raise ChemProcessOracleError(
            f"Pump shutoff head at N2 ({a0_2:.3f} m) cannot overcome static head ({H_static:.3f} m).",
            code="INSUFFICIENT_SHUTOFF_HEAD",
        )

    use_colebrook = p_raw.get("pipe_L_m") is not None
    pipe_norm: dict[str, Any] = {}
    op_f_darcy: float | None = None
    op_Re: float | None = None
    if use_colebrook:
        L_p = _assert_strict_float(p_raw["pipe_L_m"], "pump.pipe_L_m", strictly_gt=0.0, hi=1.0e7)
        D_p = _assert_strict_float(_require_key(p_raw, "pipe_D_m", "pump pipe"), "pump.pipe_D_m", strictly_gt=0.001, hi=20.0)
        eps_r = _assert_strict_float(p_raw.get("pipe_roughness_m", 4.5e-5), "pump.pipe_roughness_m", lo=0.0, hi=0.05 * D_p)
        sum_K = _assert_strict_float(p_raw.get("pipe_sum_K_minor", 2.0), "pump.pipe_sum_K_minor", lo=0.0, hi=1.0e4)
        mu = _assert_strict_float(p_raw.get("mu_Pa_s", 1.0e-3), "pump.mu_Pa_s", strictly_gt=1.0e-6, hi=100.0)
        A_pipe = 0.25 * math.pi * D_p * D_p
        rel_rough = eps_r / D_p
        pipe_norm = {
            "pipe_L_m": L_p,
            "pipe_D_m": D_p,
            "pipe_roughness_m": eps_r,
            "pipe_sum_K_minor": sum_K,
            "mu_Pa_s": mu,
        }

        def _h_sys_cb(qv: float) -> float:
            if qv <= 0.0:
                return H_static
            vel = qv / A_pipe
            re_v = rho2 * vel * D_p / mu
            f_d = _colebrook_darcy_f(re_v, rel_rough)
            return H_static + (f_d * (L_p / D_p) + sum_K) * (vel * vel) / (2.0 * G_STANDARD_MPS2)

        # Max possible flow when H_pump(Q) == H_static
        q_max_pump = (-a1_2 + math.sqrt(a1_2 * a1_2 + 4.0 * a2_2 * (a0_2 - H_static))) / (2.0 * a2_2)
        Q_op = float(
            brentq(
                lambda qv: (a0_2 - a1_2 * qv - a2_2 * qv * qv) - _h_sys_cb(qv),
                1.0e-12,
                q_max_pump,
                xtol=1.0e-14,
                rtol=1.0e-14,
                maxiter=200,
            )
        )
        vel_op = Q_op / A_pipe
        op_Re = rho2 * vel_op * D_p / mu
        op_f_darcy = _colebrook_darcy_f(op_Re, rel_rough)
        H_op = a0_2 - a1_2 * Q_op - a2_2 * Q_op * Q_op
        K_sys_eff = (H_op - H_static) / (Q_op * Q_op)
    else:
        default_k = (a0_2 - H_static) / (2.0 * Q2_aff * Q2_aff)
        K_sys_eff = _assert_strict_float(p_raw.get("K_sys_s2_m5", default_k), "pump.K_sys_s2_m5", lo=0.0, hi=1.0e14)
        # Solve (a2_2 + K_sys) Q^2 + a1_2 Q - (a0_2 - H_static) = 0
        A_q = a2_2 + K_sys_eff
        disc = a1_2 * a1_2 + 4.0 * A_q * (a0_2 - H_static)
        Q_op = (-a1_2 + math.sqrt(disc)) / (2.0 * A_q)
        H_op = a0_2 - a1_2 * Q_op - a2_2 * Q_op * Q_op

    P_hyd_op = rho2 * G_STANDARD_MPS2 * Q_op * H_op
    P_shaft_op = P_hyd_op / eta

    # 3. NPSH_available vs NPSH_required cavitation margin
    P_s = _assert_strict_float(p_raw.get("P_suction_Pa", P_ATM_STD_PA), "pump.P_suction_Pa", strictly_gt=0.0, hi=1.0e9)
    P_v = _assert_strict_float(p_raw.get("P_vapor_Pa", 2338.0), "pump.P_vapor_Pa", lo=0.0, hi=1.0e9)
    z_s = _assert_strict_float(p_raw.get("z_suction_m", 2.0), "pump.z_suction_m", lo=-50.0, hi=500.0)
    h_f_s = _assert_strict_float(p_raw.get("h_f_suction_m", 0.5), "pump.h_f_suction_m", lo=0.0, hi=500.0)
    NPSH_r = _assert_strict_float(p_raw.get("NPSH_r_m", 3.0), "pump.NPSH_r_m", strictly_gt=0.0, hi=500.0)

    NPSH_a = (P_s - P_v) / (rho2 * G_STANDARD_MPS2) + z_s - h_f_s
    npsh_margin = NPSH_a - NPSH_r
    npsh_ratio = NPSH_a / NPSH_r
    cavitation_free = bool(NPSH_a > NPSH_r)
    thoma_sigma = NPSH_a / H_op
    # Dimensionless SI specific speed N_s = N(rpm) * sqrt(Q) / H^(3/4)
    specific_speed_si = N2 * math.sqrt(Q_op) / (H_op ** 0.75)

    p_norm: dict[str, Any] = {
        "N1_rpm": N1,
        "N2_rpm": N2,
        "D1_m": D1,
        "D2_m": D2,
        "Q1_m3_s": Q1,
        "H1_m": H1,
        "eta_pump": eta,
        "rho_kg_m3": rho1,
        "rho2_kg_m3": rho2,
        "a0_m": a0_1,
        "a1_s_m2": a1_1,
        "a2_s2_m5": a2_1,
        "H_static_m": H_static,
        "K_sys_s2_m5": K_sys_eff,
        "system_model": "colebrook_white_pipe" if use_colebrook else "quadratic_K_sys",
        **pipe_norm,
        "P_suction_Pa": P_s,
        "P_vapor_Pa": P_v,
        "z_suction_m": z_s,
        "h_f_suction_m": h_f_s,
        "NPSH_r_m": NPSH_r,
    }
    p_res: dict[str, Any] = {
        "affinity_laws": {
            "speed_ratio_N2_over_N1": s_ratio,
            "diameter_ratio_D2_over_D1": d_ratio,
            "density_ratio_rho2_over_rho1": rho_ratio,
            "Q1_m3_s": Q1,
            "H1_m": H1,
            "P_hydraulic_1_W": P_hyd1,
            "P_shaft_1_W": P_shaft1,
            "Q2_m3_s": Q2_aff,
            "H2_m": H2_aff,
            "P_hydraulic_2_W": P_hyd2_aff,
            "P_shaft_2_W": P_shaft2_aff,
        },
        "operating_point": {
            "system_model": "colebrook_white_pipe" if use_colebrook else "quadratic_K_sys",
            "pump_curve_at_N2": {"a0_m": a0_2, "a1_s_m2": a1_2, "a2_s2_m5": a2_2},
            "Q_op_m3_s": Q_op,
            "H_op_m": H_op,
            "H_static_m": H_static,
            "H_friction_m": H_op - H_static,
            "K_sys_effective_s2_m5": K_sys_eff,
            "Re_pipe": op_Re,
            "f_darcy_pipe": op_f_darcy,
            "P_hydraulic_W": P_hyd_op,
            "P_shaft_W": P_shaft_op,
            "specific_speed_si": specific_speed_si,
        },
        "cavitation_npsh": {
            "NPSH_a_m": NPSH_a,
            "NPSH_r_m": NPSH_r,
            "npsh_margin_m": npsh_margin,
            "npsh_ratio_a_over_r": npsh_ratio,
            "cavitation_free": cavitation_free,
            "thoma_cavitation_number": thoma_sigma,
        },
    }
    return p_norm, p_res


def _solve_compressible_pipe_block(c_raw: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(c_raw, _COMP_PIPE_ALLOWED_KEYS, "compressible_pipe")
    model = _assert_strict_str(
        c_raw.get("flow_model", "fanno_adiabatic"),
        "compressible_pipe.flow_model",
        choices=("fanno_adiabatic", "isothermal"),
        lower=True,
    )
    gamma = _assert_strict_float(c_raw.get("gamma", 1.4), "compressible_pipe.gamma", strictly_gt=1.01, hi=2.0)
    R_spec = _assert_strict_float(c_raw.get("R_specific_J_kgK", 287.052874), "compressible_pipe.R_specific_J_kgK", strictly_gt=10.0, hi=1.0e4)
    f_d = _assert_strict_float(_require_key(c_raw, "f_darcy", "compressible_pipe"), "compressible_pipe.f_darcy", strictly_gt=1.0e-5, hi=0.5)
    L_m = _assert_strict_float(_require_key(c_raw, "L_m", "compressible_pipe"), "compressible_pipe.L_m", strictly_gt=0.0, hi=1.0e7)
    D_m = _assert_strict_float(_require_key(c_raw, "D_m", "compressible_pipe"), "compressible_pipe.D_m", strictly_gt=1.0e-4, hi=20.0)
    p1 = _assert_strict_float(c_raw.get("p1_Pa", 500_000.0), "compressible_pipe.p1_Pa", strictly_gt=100.0, hi=1.0e9)
    T1 = _assert_strict_float(c_raw.get("T1_K", 300.0), "compressible_pipe.T1_K", strictly_gt=20.0, hi=5000.0)

    K_f = f_d * L_m / D_m
    rho1 = p1 / (R_spec * T1)
    a1 = math.sqrt(gamma * R_spec * T1)

    if model == "fanno_adiabatic":
        M1 = _assert_strict_float(_require_key(c_raw, "M1", "fanno_adiabatic"), "compressible_pipe.M1", strictly_gt=1.0e-4, hi=15.0)
        if abs(M1 - 1.0) < 1.0e-12:
            raise ChemProcessOracleError("Fanno inlet Mach M1 == 1.0 is already choked at zero length.", code="ALREADY_CHOKED")
        phi1 = _fanno_phi(M1, gamma)
        L_choke = phi1 * D_m / f_d
        V1 = M1 * a1
        T01 = T1 * (1.0 + 0.5 * (gamma - 1.0) * M1 * M1)
        p01 = p1 * ((1.0 + 0.5 * (gamma - 1.0) * M1 * M1) ** (gamma / (gamma - 1.0)))
        r1 = _fanno_ratios(M1, gamma)

        is_choked = bool(K_f > phi1 + 1.0e-12)
        M1_max_unchoked: float | None = None
        if is_choked:
            M2 = 1.0
            # For subsonic flow, compute exact reduced inlet Mach that chokes right at exit L
            if M1 < 1.0:
                M1_max_unchoked = float(
                    brentq(lambda m: _fanno_phi(m, gamma) - K_f, 1.0e-6, 1.0 - 1.0e-12, xtol=1.0e-14, rtol=1.0e-14, maxiter=200)
                )
        elif abs(K_f - phi1) <= 1.0e-12:
            M2 = 1.0
        else:
            phi2_target = phi1 - K_f
            if M1 < 1.0:
                M2 = float(
                    brentq(lambda m: _fanno_phi(m, gamma) - phi2_target, M1, 1.0 - 1.0e-14, xtol=1.0e-14, rtol=1.0e-14, maxiter=200)
                )
            else:
                M2 = float(
                    brentq(lambda m: _fanno_phi(m, gamma) - phi2_target, 1.0 + 1.0e-14, M1, xtol=1.0e-14, rtol=1.0e-14, maxiter=200)
                )

        r2 = _fanno_ratios(M2, gamma)
        T2 = T1 * (r2["T_over_T_star"] / r1["T_over_T_star"])
        p2 = p1 * (r2["p_over_p_star"] / r1["p_over_p_star"])
        rho2 = rho1 * (r2["rho_over_rho_star"] / r1["rho_over_rho_star"])
        V2 = V1 * (r2["V_over_V_star"] / r1["V_over_V_star"])
        p02 = p01 * (r2["p0_over_p0_star"] / r1["p0_over_p0_star"])
        T02 = T2 * (1.0 + 0.5 * (gamma - 1.0) * M2 * M2)
        delta_s = -R_spec * math.log(p02 / p01)

        c_norm = {
            "flow_model": model,
            "gamma": gamma,
            "R_specific_J_kgK": R_spec,
            "M1": M1,
            "f_darcy": f_d,
            "L_m": L_m,
            "D_m": D_m,
            "p1_Pa": p1,
            "T1_K": T1,
        }
        c_res = {
            "flow_model": model,
            "branch": "subsonic" if M1 < 1.0 else "supersonic",
            "f_darcy": f_d,
            "f_fanning": 0.25 * f_d,
            "friction_parameter_fL_over_D": K_f,
            "phi_M1": phi1,
            "phi_M2": _fanno_phi(M2, gamma),
            "M_limit": 1.0,
            "L_choke_m": L_choke,
            "length_ratio_L_over_L_choke": L_m / L_choke,
            "is_choked": is_choked,
            "M1_max_unchoked_for_L": M1_max_unchoked,
            "inlet": {"M1": M1, "p1_Pa": p1, "T1_K": T1, "rho1_kg_m3": rho1, "V1_mps": V1, "p01_Pa": p01, "T01_K": T01},
            "exit": {"M2": M2, "p2_Pa": p2, "T2_K": T2, "rho2_kg_m3": rho2, "V2_mps": V2, "p02_Pa": p02, "T02_K": T02},
            "mass_flux_G_kg_m2s": rho1 * V1,
            "delta_s_J_kgK": delta_s,
            "pressure_drop_Pa": p1 - p2,
        }
        return c_norm, c_res

    # Isothermal compressible pipe flow (M_lim = 1 / sqrt(gamma))
    M_lim = 1.0 / math.sqrt(gamma)
    M1 = _assert_strict_float(_require_key(c_raw, "M1", "isothermal pipe"), "compressible_pipe.M1", strictly_gt=1.0e-4, strictly_lt=M_lim - 1.0e-9)
    phi1 = _isothermal_phi(M1, gamma)
    L_choke = phi1 * D_m / f_d
    V1 = M1 * a1

    is_choked = bool(K_f > phi1 + 1.0e-12)
    M1_max_unchoked = None
    if is_choked:
        M2 = M_lim
        M1_max_unchoked = float(
            brentq(lambda m: _isothermal_phi(m, gamma) - K_f, 1.0e-6, M_lim - 1.0e-12, xtol=1.0e-14, rtol=1.0e-14, maxiter=200)
        )
    elif abs(K_f - phi1) <= 1.0e-12:
        M2 = M_lim
    else:
        phi2_target = phi1 - K_f
        M2 = float(
            brentq(lambda m: _isothermal_phi(m, gamma) - phi2_target, M1, M_lim - 1.0e-13, xtol=1.0e-14, rtol=1.0e-14, maxiter=200)
        )

    p2 = p1 * (M1 / M2)
    T2 = T1
    rho2 = rho1 * (M1 / M2)
    V2 = M2 * a1
    c_norm = {
        "flow_model": model,
        "gamma": gamma,
        "R_specific_J_kgK": R_spec,
        "M1": M1,
        "f_darcy": f_d,
        "L_m": L_m,
        "D_m": D_m,
        "p1_Pa": p1,
        "T1_K": T1,
    }
    c_res = {
        "flow_model": model,
        "branch": "subsonic_isothermal",
        "f_darcy": f_d,
        "f_fanning": 0.25 * f_d,
        "friction_parameter_fL_over_D": K_f,
        "phi_M1": phi1,
        "phi_M2": _isothermal_phi(M2, gamma),
        "M_limit": M_lim,
        "L_choke_m": L_choke,
        "length_ratio_L_over_L_choke": L_m / L_choke,
        "is_choked": is_choked,
        "M1_max_unchoked_for_L": M1_max_unchoked,
        "inlet": {"M1": M1, "p1_Pa": p1, "T1_K": T1, "rho1_kg_m3": rho1, "V1_mps": V1},
        "exit": {"M2": M2, "p2_Pa": p2, "T2_K": T2, "rho2_kg_m3": rho2, "V2_mps": V2},
        "mass_flux_G_kg_m2s": rho1 * V1,
        "pressure_ratio_p2_over_p1": p2 / p1,
        "pressure_drop_Pa": p1 - p2,
    }
    return c_norm, c_res


def _verify_pump_and_compressible_pipe_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    if "pump" in inputs and inputs["pump"] is not None:
        pi = inputs["pump"]
        po = result["pump"]
        aff = po["affinity_laws"]
        op = po["operating_point"]
        cav = po["cavitation_npsh"]

        s = float(pi["N2_rpm"]) / float(pi["N1_rpm"])
        d = float(pi["D2_m"]) / float(pi["D1_m"])
        rr = float(pi["rho2_kg_m3"]) / float(pi["rho_kg_m3"])

        aff_err = max(
            abs(float(aff["Q2_m3_s"]) / float(pi["Q1_m3_s"]) - s * (d ** 3)),
            abs(float(aff["H2_m"]) / float(pi["H1_m"]) - (s ** 2) * (d ** 2)),
            abs(float(aff["P_shaft_2_W"]) / float(aff["P_shaft_1_W"]) - rr * (s ** 3) * (d ** 5)),
        )

        # Operating-point residual |H_pump(Q_op) - H_sys(Q_op)|
        Q_op = float(op["Q_op_m3_s"])
        H_op = float(op["H_op_m"])
        a0_2 = (s ** 2) * (d ** 2) * float(pi["a0_m"])
        a1_2 = (s / d) * float(pi["a1_s_m2"])
        a2_2 = float(pi["a2_s2_m5"]) / (d ** 4)
        h_pump_ind = a0_2 - a1_2 * Q_op - a2_2 * Q_op * Q_op
        if pi["system_model"] == "colebrook_white_pipe":
            D_p = float(pi["pipe_D_m"])
            L_p = float(pi["pipe_L_m"])
            A_p = 0.25 * math.pi * D_p * D_p
            vel = Q_op / A_p
            re_ind = float(pi["rho2_kg_m3"]) * vel * D_p / float(pi["mu_Pa_s"])
            rel_r = float(pi["pipe_roughness_m"]) / D_p
            f_rep = float(op["f_darcy_pipe"])
            cw_res = abs(1.0 / math.sqrt(f_rep) + 2.0 * math.log10(rel_r / 3.7 + 2.51 / (re_ind * math.sqrt(f_rep)))) if re_ind >= 2300.0 else abs(f_rep - 64.0 / re_ind)
            h_sys_ind = float(pi["H_static_m"]) + (f_rep * (L_p / D_p) + float(pi["pipe_sum_K_minor"])) * (vel * vel) / (2.0 * G_STANDARD_MPS2)
            checks["colebrook_white_residual"] = bool(cw_res < 1.0e-11)
            residuals["colebrook_white_res"] = cw_res
        else:
            h_sys_ind = float(pi["H_static_m"]) + float(pi["K_sys_s2_m5"]) * Q_op * Q_op

        op_res = max(abs(H_op - h_pump_ind), abs(H_op - h_sys_ind)) / max(1.0, abs(H_op))

        # Power & NPSH identities
        p_hyd_ind = float(pi["rho2_kg_m3"]) * G_STANDARD_MPS2 * Q_op * H_op
        p_shaft_ind = p_hyd_ind / float(pi["eta_pump"])
        pow_err = max(
            abs(float(op["P_hydraulic_W"]) - p_hyd_ind) / max(1.0, p_hyd_ind),
            abs(float(op["P_shaft_W"]) - p_shaft_ind) / max(1.0, p_shaft_ind),
        )
        npsh_a_ind = (float(pi["P_suction_Pa"]) - float(pi["P_vapor_Pa"])) / (float(pi["rho2_kg_m3"]) * G_STANDARD_MPS2) + float(pi["z_suction_m"]) - float(pi["h_f_suction_m"])
        npsh_err = max(
            abs(float(cav["NPSH_a_m"]) - npsh_a_ind),
            abs(float(cav["npsh_margin_m"]) - (npsh_a_ind - float(pi["NPSH_r_m"]))),
        )
        cav_flag_ok = bool(cav["cavitation_free"] is (npsh_a_ind > float(pi["NPSH_r_m"])))

        checks["pump_affinity_laws_exact"] = bool(aff_err < 1.0e-12)
        checks["pump_operating_point_residual"] = bool(op_res < 1.0e-10)
        checks["pump_power_and_npsh_exact"] = bool(pow_err < 1.0e-12 and npsh_err < 1.0e-12 and cav_flag_ok)
        residuals["affinity_scaling_err"] = aff_err
        residuals["operating_point_rel_err"] = op_res
        residuals["pump_power_rel_err"] = pow_err
        residuals["npsh_abs_err_m"] = npsh_err

    if "compressible_pipe" in inputs and inputs["compressible_pipe"] is not None:
        ci = inputs["compressible_pipe"]
        co = result["compressible_pipe"]
        model = str(ci["flow_model"])
        gamma = float(ci["gamma"])
        R_spec = float(ci["R_specific_J_kgK"])
        M1 = float(ci["M1"])
        M2 = float(co["exit"]["M2"])
        f_d = float(ci["f_darcy"])
        L_m = float(ci["L_m"])
        D_m = float(ci["D_m"])
        K_f = f_d * L_m / D_m
        is_choked = bool(co["is_choked"])

        if model == "fanno_adiabatic":
            # Independent 32-pt Gauss-Legendre quadrature of Fanno ODE:
            # integral_{M1}^{M2} 2*(1 - M^2) / (gamma * M^3 * (1 + 0.5*(gamma-1)*M^2)) dM
            def _fanno_integrand(m: float) -> float:
                return (2.0 * (1.0 - m * m)) / (gamma * (m ** 3) * (1.0 + 0.5 * (gamma - 1.0) * m * m))

            quad_kf = _composite_gl_quad(_fanno_integrand, M1, M2, panels=8, order=32)
            target_kf = float(co["phi_M1"]) if is_choked else K_f
            ode_err = abs(quad_kf - target_kf) / max(1.0, abs(target_kf))

            # Verify choking length & constant total enthalpy T02 == T01 & mass flux & Second Law delta_s >= 0
            l_choke_ind = _fanno_phi(M1, gamma) * D_m / f_d
            l_choke_err = abs(float(co["L_choke_m"]) - l_choke_ind) / max(1.0, l_choke_ind)
            t0_err = abs(float(co["exit"]["T02_K"]) - float(co["inlet"]["T01_K"])) / float(co["inlet"]["T01_K"])
            g1 = float(co["inlet"]["rho1_kg_m3"]) * float(co["inlet"]["V1_mps"])
            g2 = float(co["exit"]["rho2_kg_m3"]) * float(co["exit"]["V2_mps"])
            mass_flux_err = abs(g1 - g2) / max(1.0e-12, g1)
            ds_ok = bool(float(co["delta_s_J_kgK"]) >= -1.0e-12)

            choked_m1_err = 0.0
            if is_choked and co.get("M1_max_unchoked_for_L") is not None:
                choked_m1_err = abs(_fanno_phi(float(co["M1_max_unchoked_for_L"]), gamma) - K_f) / max(1.0, K_f)

            checks["fanno_ode_quadrature_exact"] = bool(ode_err < 1.0e-11 and l_choke_err < 1.0e-12 and choked_m1_err < 1.0e-11)
            checks["fanno_conservation_and_second_law"] = bool(t0_err < 1.0e-12 and mass_flux_err < 1.0e-12 and ds_ok)
            residuals["fanno_ode_rel_err"] = ode_err
            residuals["fanno_t0_rel_err"] = t0_err
            residuals["fanno_mass_flux_rel_err"] = mass_flux_err
        else:
            # Isothermal ODE quadrature: integral_{M1}^{M2} 2*(1 - gamma*M^2)/(gamma*M^3) dM
            def _iso_integrand(m: float) -> float:
                return (2.0 * (1.0 - gamma * m * m)) / (gamma * (m ** 3))

            quad_kf = _composite_gl_quad(_iso_integrand, M1, M2, panels=8, order=32)
            target_kf = float(co["phi_M1"]) if is_choked else K_f
            ode_err = abs(quad_kf - target_kf) / max(1.0, abs(target_kf))

            # Integral momentum closure: fL/D == (1/(gamma*M1^2))*(1 - (p2/p1)^2) - 2*ln(p1/p2)
            p1 = float(co["inlet"]["p1_Pa"])
            p2 = float(co["exit"]["p2_Pa"])
            mom_rhs = (1.0 / (gamma * M1 * M1)) * (1.0 - (p2 / p1) ** 2) - 2.0 * math.log(p1 / p2)
            mom_err = abs(mom_rhs - target_kf) / max(1.0, abs(target_kf))
            pm_err = abs(p1 * M1 - p2 * M2) / max(1.0, p1 * M1)
            g1 = float(co["inlet"]["rho1_kg_m3"]) * float(co["inlet"]["V1_mps"])
            g2 = float(co["exit"]["rho2_kg_m3"]) * float(co["exit"]["V2_mps"])
            mass_flux_err = abs(g1 - g2) / max(1.0e-12, g1)

            checks["isothermal_pipe_ode_and_momentum_exact"] = bool(ode_err < 1.0e-11 and mom_err < 1.0e-11)
            checks["isothermal_pipe_mass_and_pM_conservation"] = bool(pm_err < 1.0e-12 and mass_flux_err < 1.0e-12)
            residuals["isothermal_ode_rel_err"] = ode_err
            residuals["isothermal_momentum_rel_err"] = mom_err
            residuals["isothermal_pM_rel_err"] = pm_err

    return checks, residuals


def solve_pump_npsh_affinity_and_compressible_pipe(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _PUMP_PIPE_ALLOWED_KEYS, "pump_npsh_affinity_and_compressible_pipe")
    has_pump = params.get("pump") is not None
    has_pipe = params.get("compressible_pipe") is not None
    if not (has_pump or has_pipe):
        raise ChemProcessOracleError(
            "Provide at least one of 'pump' or 'compressible_pipe' blocks.",
            code="MISSING_PARAMETER",
        )

    norm_inputs: dict[str, Any] = {}
    result: dict[str, Any] = {}
    if has_pump:
        p_norm, p_res = _solve_pump_block(_assert_mapping(params["pump"], "pump"))
        norm_inputs["pump"] = p_norm
        result["pump"] = p_res
    if has_pipe:
        c_norm, c_res = _solve_compressible_pipe_block(_assert_mapping(params["compressible_pipe"], "compressible_pipe"))
        norm_inputs["compressible_pipe"] = c_norm
        result["compressible_pipe"] = c_res

    checks, residuals = _verify_pump_and_compressible_pipe_witness(norm_inputs, result)
    return _seal_action_response("pump_npsh_affinity_and_compressible_pipe", norm_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Kremser Absorption/Stripping, Packed-Tower HTU/NTU & Extraction
# ---------------------------------------------------------------------------

_ABSORPTION_CONTAINER_KEYS = frozenset({"kremser", "packed_tower", "extraction"})

_KREMSER_ALLOWED_KEYS = frozenset(
    {
        "mode",
        "L_mol_s",
        "G_mol_s",
        "m",
        "b",
        "y_in",
        "y_out",
        "x_in",
        "x_out",
        "N_stages",
    }
)

_PACKED_TOWER_ALLOWED_KEYS = frozenset(
    {
        "L_mol_s",
        "G_mol_s",
        "m",
        "b",
        "y_in",
        "y_out",
        "x_in",
        "HTU_OG_m",
        "HTU_G_m",
        "HTU_L_m",
        "K_ya_mol_m3s",
        "A_col_m2",
    }
)

_EXTRACTION_ALLOWED_KEYS = frozenset(
    {
        "R_raffinate_mol_s",
        "E_extract_mol_s",
        "K_D",
        "x_in",
        "x_out",
        "y_in",
        "N_stages",
    }
)


def _kremser_n_from_phi(factor: float, phi: float) -> float:
    """Exact Kremser N for factor (A or S or E) with cancellation-free L'Hopital limit at factor == 1."""
    if not (0.0 < phi < 1.0):
        raise ChemProcessOracleError(f"Unabsorbed/unstripped fraction phi={phi:.6g} must lie in (0, 1).", code="OUT_OF_RANGE")
    u = (1.0 / phi) - 1.0
    delta = factor - 1.0
    if abs(delta) < 1.0e-12:
        return u - 0.5 * u * (u + 1.0) * delta
    arg = 1.0 + (delta * u) / (1.0 + delta)
    if arg <= 0.0:
        raise ChemProcessOracleError(
            f"Pinch condition violated: factor={factor:.6g} cannot reach phi={phi:.6g} (minimum attainable phi={1.0 - factor:.6g}).",
            code="PINCH_VIOLATED",
        )
    if abs(delta) < 1.0e-4:
        return math.log1p((delta * u) / (1.0 + delta)) / math.log1p(delta)
    return math.log(arg) / math.log(factor)


def _kremser_phi_from_n(factor: float, n_stages: float) -> float:
    """Exact forward Kremser fraction phi(factor, N) with L'Hopital limit at factor == 1."""
    delta = factor - 1.0
    if abs(delta) < 1.0e-10:
        # Taylor around delta=0: (delta) / ((1+delta)^(N+1) - 1)
        # = 1/(N+1) * (1 - 0.5*N*delta + ...)
        return (1.0 / (n_stages + 1.0)) * (1.0 - 0.5 * n_stages * delta + (n_stages * (n_stages + 2.0) / 12.0) * delta * delta)
    # Use log/expm1 for numerical stability even at large N
    log_fac = math.log(factor)
    exp_arg = (n_stages + 1.0) * log_fac
    if exp_arg > 700.0:
        return 0.0
    return delta / math.expm1(exp_arg)


def _solve_countercurrent_tridiagonal(
    n_stages: int,
    L: float,
    G: float,
    m: float,
    b: float,
    x_in: float,
    y_in: float,
) -> tuple[list[float], list[float]]:
    """Solve exact N x N tridiagonal stage-by-stage mass-balance system for y_i = m*x_i + b."""
    if n_stages < 1 or n_stages > MAX_KREMSER_STAGES:
        raise ChemProcessOracleError(f"N_stages must be in [1, {MAX_KREMSER_STAGES}], got {n_stages}.", code="OUT_OF_RANGE")
    mat = np.zeros((n_stages, n_stages), dtype=np.float64)
    rhs = np.zeros(n_stages, dtype=np.float64)
    diag = L + m * G
    if n_stages == 1:
        mat[0, 0] = diag
        rhs[0] = L * x_in + G * (y_in - b)
    else:
        for i in range(n_stages):
            mat[i, i] = diag
            if i > 0:
                mat[i, i - 1] = -L
            if i < n_stages - 1:
                mat[i, i + 1] = -m * G
        rhs[0] = L * x_in
        rhs[n_stages - 1] = G * (y_in - b)
    xs = np.linalg.solve(mat, rhs)
    ys = m * xs + b
    return [float(v) for v in xs], [float(v) for v in ys]


def _solve_kremser_block(k_raw: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(k_raw, _KREMSER_ALLOWED_KEYS, "kremser")
    mode = _assert_strict_str(k_raw.get("mode", "absorption"), "kremser.mode", choices=("absorption", "stripping"), lower=True)
    L = _assert_strict_float(_require_key(k_raw, "L_mol_s", "kremser"), "kremser.L_mol_s", strictly_gt=0.0, hi=1.0e9)
    G = _assert_strict_float(_require_key(k_raw, "G_mol_s", "kremser"), "kremser.G_mol_s", strictly_gt=0.0, hi=1.0e9)
    m = _assert_strict_float(_require_key(k_raw, "m", "kremser"), "kremser.m", strictly_gt=0.0, hi=1.0e6)
    b = _assert_strict_float(k_raw.get("b", 0.0), "kremser.b", lo=-10.0, hi=10.0)
    y_in = _assert_strict_float(_require_key(k_raw, "y_in", "kremser"), "kremser.y_in", lo=0.0, hi=1.0)
    x_in = _assert_strict_float(k_raw.get("x_in", 0.0), "kremser.x_in", lo=0.0, hi=1.0)

    A = L / (m * G)
    S = 1.0 / A
    y_eq_xin = m * x_in + b
    x_eq_yin = (y_in - b) / m

    has_n = k_raw.get("N_stages") is not None
    has_y_out = k_raw.get("y_out") is not None
    has_x_out = k_raw.get("x_out") is not None

    if mode == "absorption":
        if y_in <= y_eq_xin:
            raise ChemProcessOracleError(
                f"Absorption requires inlet gas y_in ({y_in}) > equilibrium y*(x_in) ({y_eq_xin}).",
                code="DRIVING_FORCE_REVERSED",
            )
        if has_n and (has_y_out or has_x_out):
            raise ChemProcessOracleError("Specify either 'N_stages' (rating) or 'y_out' (design), not both.", code="CONFLICTING_PARAMETERS")
        if has_n:
            spec_mode = "rating_given_N"
            n_int = _assert_strict_int(k_raw["N_stages"], "kremser.N_stages", lo=1, hi=MAX_KREMSER_STAGES)
            n_exact = float(n_int)
            phi_design = _kremser_phi_from_n(A, n_exact)
            y_out_design = y_eq_xin + phi_design * (y_in - y_eq_xin)
            x_out_design = x_in + (G / L) * (y_in - y_out_design)
        else:
            spec_mode = "design_given_y_out"
            y_out_design = _assert_strict_float(_require_key(k_raw, "y_out", "absorption design"), "kremser.y_out", strictly_gt=y_eq_xin, strictly_lt=y_in)
            phi_design = (y_out_design - y_eq_xin) / (y_in - y_eq_xin)
            n_exact = _kremser_n_from_phi(A, phi_design)
            if n_exact > MAX_KREMSER_STAGES:
                raise ChemProcessOracleError(
                    f"Required stages N={n_exact:.2f} exceeds MAX_KREMSER_STAGES={MAX_KREMSER_STAGES}.",
                    code="MAX_STAGES_EXCEEDED",
                )
            n_int = max(1, int(math.ceil(n_exact - 1.0e-12)))
            x_out_design = x_in + (G / L) * (y_in - y_out_design)
        # Integer-stage Kremser & tridiagonal matrix solve at N_int
        phi_int_kremser = _kremser_phi_from_n(A, float(n_int))
        y_out_int_kremser = y_eq_xin + phi_int_kremser * (y_in - y_eq_xin)
        x_out_int_kremser = x_in + (G / L) * (y_in - y_out_int_kremser)
        removal_design = (y_in - y_out_design) / max(1.0e-30, y_in)
    else:
        if x_in <= x_eq_yin:
            raise ChemProcessOracleError(
                f"Stripping requires inlet liquid x_in ({x_in}) > equilibrium x*(y_in) ({x_eq_yin}).",
                code="DRIVING_FORCE_REVERSED",
            )
        if has_n and (has_y_out or has_x_out):
            raise ChemProcessOracleError("Specify either 'N_stages' (rating) or 'x_out' (design), not both.", code="CONFLICTING_PARAMETERS")
        if has_n:
            spec_mode = "rating_given_N"
            n_int = _assert_strict_int(k_raw["N_stages"], "kremser.N_stages", lo=1, hi=MAX_KREMSER_STAGES)
            n_exact = float(n_int)
            phi_design = _kremser_phi_from_n(S, n_exact)
            x_out_design = x_eq_yin + phi_design * (x_in - x_eq_yin)
            y_out_design = y_in + (L / G) * (x_in - x_out_design)
        else:
            spec_mode = "design_given_x_out"
            x_out_design = _assert_strict_float(_require_key(k_raw, "x_out", "stripping design"), "kremser.x_out", strictly_gt=x_eq_yin, strictly_lt=x_in)
            phi_design = (x_out_design - x_eq_yin) / (x_in - x_eq_yin)
            n_exact = _kremser_n_from_phi(S, phi_design)
            if n_exact > MAX_KREMSER_STAGES:
                raise ChemProcessOracleError(
                    f"Required stages N={n_exact:.2f} exceeds MAX_KREMSER_STAGES={MAX_KREMSER_STAGES}.",
                    code="MAX_STAGES_EXCEEDED",
                )
            n_int = max(1, int(math.ceil(n_exact - 1.0e-12)))
            y_out_design = y_in + (L / G) * (x_in - x_out_design)
        phi_int_kremser = _kremser_phi_from_n(S, float(n_int))
        x_out_int_kremser = x_eq_yin + phi_int_kremser * (x_in - x_eq_yin)
        y_out_int_kremser = y_in + (L / G) * (x_in - x_out_int_kremser)
        removal_design = (x_in - x_out_design) / max(1.0e-30, x_in)

    xs_mat, ys_mat = _solve_countercurrent_tridiagonal(n_int, L, G, m, b, x_in, y_in)
    y_out_mat = ys_mat[0]
    x_out_mat = xs_mat[-1]

    k_norm = {
        "mode": mode,
        "spec_mode": spec_mode,
        "L_mol_s": L,
        "G_mol_s": G,
        "m": m,
        "b": b,
        "y_in": y_in,
        "x_in": x_in,
        "y_out_design": y_out_design,
        "x_out_design": x_out_design,
        "N_integer_stages": n_int,
    }
    k_res = {
        "mode": mode,
        "spec_mode": spec_mode,
        "absorption_factor_A": A,
        "stripping_factor_S": S,
        "is_A_equals_1_lhopital_regime": bool(abs(A - 1.0) < 1.0e-8),
        "N_exact_stages": n_exact,
        "N_integer_stages": n_int,
        "phi_untransferred_design": phi_design,
        "solute_removal_fraction_design": removal_design,
        "y_out_design": y_out_design,
        "x_out_design": x_out_design,
        "integer_stage_kremser": {
            "N_stages": n_int,
            "phi_untransferred": phi_int_kremser,
            "y_out": y_out_int_kremser,
            "x_out": x_out_int_kremser,
        },
        "tridiagonal_matrix_solution": {
            "N_stages": n_int,
            "y_out": y_out_mat,
            "x_out": x_out_mat,
            "stage_x": xs_mat,
            "stage_y": ys_mat,
            "kremser_vs_matrix_abs_diff": max(abs(y_out_mat - y_out_int_kremser), abs(x_out_mat - x_out_int_kremser)),
        },
    }
    return k_norm, k_res


def _solve_packed_tower_block(pt_raw: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(pt_raw, _PACKED_TOWER_ALLOWED_KEYS, "packed_tower")
    L = _assert_strict_float(_require_key(pt_raw, "L_mol_s", "packed_tower"), "packed_tower.L_mol_s", strictly_gt=0.0, hi=1.0e9)
    G = _assert_strict_float(_require_key(pt_raw, "G_mol_s", "packed_tower"), "packed_tower.G_mol_s", strictly_gt=0.0, hi=1.0e9)
    m = _assert_strict_float(_require_key(pt_raw, "m", "packed_tower"), "packed_tower.m", strictly_gt=0.0, hi=1.0e6)
    b = _assert_strict_float(pt_raw.get("b", 0.0), "packed_tower.b", lo=-10.0, hi=10.0)
    y_in = _assert_strict_float(_require_key(pt_raw, "y_in", "packed_tower"), "packed_tower.y_in", strictly_gt=0.0, hi=1.0)
    x_in = _assert_strict_float(pt_raw.get("x_in", 0.0), "packed_tower.x_in", lo=0.0, hi=1.0)
    y_eq_xin = m * x_in + b
    y_out = _assert_strict_float(_require_key(pt_raw, "y_out", "packed_tower"), "packed_tower.y_out", strictly_gt=y_eq_xin, strictly_lt=y_in)

    A = L / (m * G)
    phi_a = (y_out - y_eq_xin) / (y_in - y_eq_xin)
    u = (1.0 / phi_a) - 1.0
    delta_inv = 1.0 - 1.0 / A
    if abs(delta_inv) < 1.0e-10:
        NTU_OG = u * (1.0 - 0.5 * u * delta_inv + (u * u / 3.0) * delta_inv * delta_inv)
    else:
        arg = 1.0 + delta_inv * u
        if arg <= 0.0:
            raise ChemProcessOracleError(
                f"Packed tower pinch violated at bottom (A={A:.6g}, phi={phi_a:.6g}).",
                code="PINCH_VIOLATED",
            )
        NTU_OG = math.log1p(delta_inv * u) / delta_inv

    # HTU_OG specification: direct, volumetric K_ya*A_col, or two-film HTU_G + HTU_L/A
    if pt_raw.get("HTU_OG_m") is not None:
        htu_source = "direct"
        HTU_OG = _assert_strict_float(pt_raw["HTU_OG_m"], "packed_tower.HTU_OG_m", strictly_gt=0.0, hi=1000.0)
    elif pt_raw.get("K_ya_mol_m3s") is not None:
        htu_source = "volumetric_Kya"
        K_ya = _assert_strict_float(pt_raw["K_ya_mol_m3s"], "packed_tower.K_ya_mol_m3s", strictly_gt=0.0, hi=1.0e8)
        A_col = _assert_strict_float(_require_key(pt_raw, "A_col_m2", "packed_tower"), "packed_tower.A_col_m2", strictly_gt=0.0, hi=1.0e5)
        HTU_OG = G / (K_ya * A_col)
    elif pt_raw.get("HTU_G_m") is not None and pt_raw.get("HTU_L_m") is not None:
        htu_source = "two_film"
        HTU_G = _assert_strict_float(pt_raw["HTU_G_m"], "packed_tower.HTU_G_m", lo=0.0, hi=1000.0)
        HTU_L = _assert_strict_float(pt_raw["HTU_L_m"], "packed_tower.HTU_L_m", lo=0.0, hi=1000.0)
        HTU_OG = HTU_G + HTU_L / A
        if HTU_OG <= 0.0:
            raise ChemProcessOracleError("HTU_OG must be strictly positive.", code="OUT_OF_RANGE")
    else:
        htu_source = "default"
        HTU_OG = 0.6

    Z_m = HTU_OG * NTU_OG
    x_out = x_in + (G / L) * (y_in - y_out)
    n_kremser = _kremser_n_from_phi(A, phi_a)
    hetp_m = Z_m / n_kremser

    pt_norm = {
        "L_mol_s": L,
        "G_mol_s": G,
        "m": m,
        "b": b,
        "y_in": y_in,
        "y_out": y_out,
        "x_in": x_in,
        "HTU_OG_m": HTU_OG,
        "htu_source": htu_source,
    }
    pt_res = {
        "absorption_factor_A": A,
        "NTU_OG": NTU_OG,
        "HTU_OG_m": HTU_OG,
        "packed_height_Z_m": Z_m,
        "equivalent_kremser_stages": n_kremser,
        "HETP_m": hetp_m,
        "x_out": x_out,
        "solute_removal_fraction": (y_in - y_out) / y_in,
    }
    return pt_norm, pt_res


def _solve_extraction_block(ex_raw: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(ex_raw, _EXTRACTION_ALLOWED_KEYS, "extraction")
    R_s = _assert_strict_float(_require_key(ex_raw, "R_raffinate_mol_s", "extraction"), "extraction.R_raffinate_mol_s", strictly_gt=0.0, hi=1.0e9)
    E_s = _assert_strict_float(_require_key(ex_raw, "E_extract_mol_s", "extraction"), "extraction.E_extract_mol_s", strictly_gt=0.0, hi=1.0e9)
    K_D = _assert_strict_float(_require_key(ex_raw, "K_D", "extraction"), "extraction.K_D", strictly_gt=0.0, hi=1.0e6)
    x_in = _assert_strict_float(_require_key(ex_raw, "x_in", "extraction"), "extraction.x_in", strictly_gt=0.0, hi=1.0)
    y_in = _assert_strict_float(ex_raw.get("y_in", 0.0), "extraction.y_in", lo=0.0, hi=1.0)

    E_factor = (K_D * E_s) / R_s
    x_eq_yin = y_in / K_D
    if x_in <= x_eq_yin:
        raise ChemProcessOracleError(
            f"Extraction requires raffinate x_in ({x_in}) > equilibrium y_in/K_D ({x_eq_yin}).",
            code="DRIVING_FORCE_REVERSED",
        )

    has_n = ex_raw.get("N_stages") is not None
    has_x_out = ex_raw.get("x_out") is not None
    if has_n and has_x_out:
        raise ChemProcessOracleError("Specify either 'N_stages' or 'x_out' for extraction, not both.", code="CONFLICTING_PARAMETERS")
    if has_n:
        spec_mode = "rating_given_N"
        n_int = _assert_strict_int(ex_raw["N_stages"], "extraction.N_stages", lo=1, hi=MAX_KREMSER_STAGES)
        n_exact = float(n_int)
        phi_e = _kremser_phi_from_n(E_factor, n_exact)
        x_out_design = x_eq_yin + phi_e * (x_in - x_eq_yin)
        y_out_design = y_in + (R_s / E_s) * (x_in - x_out_design)
    else:
        spec_mode = "design_given_x_out"
        x_out_design = _assert_strict_float(_require_key(ex_raw, "x_out", "extraction design"), "extraction.x_out", strictly_gt=x_eq_yin, strictly_lt=x_in)
        phi_e = (x_out_design - x_eq_yin) / (x_in - x_eq_yin)
        n_exact = _kremser_n_from_phi(E_factor, phi_e)
        if n_exact > MAX_KREMSER_STAGES:
            raise ChemProcessOracleError(
                f"Extraction requires N={n_exact:.2f} > MAX_KREMSER_STAGES={MAX_KREMSER_STAGES}.",
                code="MAX_STAGES_EXCEEDED",
            )
        n_int = max(1, int(math.ceil(n_exact - 1.0e-12)))
        y_out_design = y_in + (R_s / E_s) * (x_in - x_out_design)

    phi_int = _kremser_phi_from_n(E_factor, float(n_int))
    x_out_int_krem = x_eq_yin + phi_int * (x_in - x_eq_yin)
    y_out_int_krem = y_in + (R_s / E_s) * (x_in - x_out_int_krem)

    xs_mat, ys_mat = _solve_countercurrent_tridiagonal(n_int, R_s, E_s, K_D, 0.0, x_in, y_in)
    x_out_mat = xs_mat[-1]
    y_out_mat = ys_mat[0]
    recovery_design = (x_in - x_out_design) / x_in
    recovery_int = (x_in - x_out_mat) / x_in

    ex_norm = {
        "spec_mode": spec_mode,
        "R_raffinate_mol_s": R_s,
        "E_extract_mol_s": E_s,
        "K_D": K_D,
        "x_in": x_in,
        "y_in": y_in,
        "x_out_design": x_out_design,
        "N_integer_stages": n_int,
    }
    ex_res = {
        "spec_mode": spec_mode,
        "extraction_factor_E": E_factor,
        "is_E_equals_1_lhopital_regime": bool(abs(E_factor - 1.0) < 1.0e-8),
        "N_exact_stages": n_exact,
        "N_integer_stages": n_int,
        "unextracted_fraction_design": phi_e,
        "solute_recovery_design": recovery_design,
        "solute_recovery_integer_stages": recovery_int,
        "x_out_design": x_out_design,
        "y_out_design": y_out_design,
        "integer_stage_kremser": {"N_stages": n_int, "x_out": x_out_int_krem, "y_out": y_out_int_krem},
        "tridiagonal_matrix_solution": {
            "N_stages": n_int,
            "x_out": x_out_mat,
            "y_out": y_out_mat,
            "stage_x": xs_mat,
            "stage_y": ys_mat,
            "kremser_vs_matrix_abs_diff": max(abs(x_out_mat - x_out_int_krem), abs(y_out_mat - y_out_int_krem)),
        },
    }
    return ex_norm, ex_res


def _verify_absorption_and_extraction_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    if "kremser" in inputs and inputs["kremser"] is not None:
        ki = inputs["kremser"]
        ko = result["kremser"]
        L = float(ki["L_mol_s"])
        G = float(ki["G_mol_s"])
        m = float(ki["m"])
        b = float(ki["b"])
        x_in = float(ki["x_in"])
        y_in = float(ki["y_in"])
        n_int = int(ko["N_integer_stages"])
        A = L / (m * G)
        S = 1.0 / A

        # Re-solve tridiagonal system independently & check every stage's mass balance + equilibrium
        xs_ind, ys_ind = _solve_countercurrent_tridiagonal(n_int, L, G, m, b, x_in, y_in)
        xs_rep = [float(v) for v in ko["tridiagonal_matrix_solution"]["stage_x"]]
        ys_rep = [float(v) for v in ko["tridiagonal_matrix_solution"]["stage_y"]]
        max_stage_mb = 0.0
        max_stage_eq = 0.0
        scale = max(1.0e-12, L * x_in + G * y_in)
        for i in range(n_int):
            x_above = x_in if i == 0 else xs_rep[i - 1]
            y_below = y_in if i == n_int - 1 else ys_rep[i + 1]
            mb_res = abs((L * x_above + G * y_below) - (L * xs_rep[i] + G * ys_rep[i])) / scale
            eq_res = abs(ys_rep[i] - (m * xs_rep[i] + b))
            max_stage_mb = max(max_stage_mb, mb_res)
            max_stage_eq = max(max_stage_eq, eq_res)
        overall_mb = abs(G * (y_in - ys_rep[0]) - L * (xs_rep[-1] - x_in)) / scale

        # Exact Kremser analytical vs tridiagonal matrix parity
        krem_int = ko["integer_stage_kremser"]
        parity_err = max(
            abs(ys_ind[0] - float(krem_int["y_out"])),
            abs(xs_ind[-1] - float(krem_int["x_out"])),
            abs(ys_ind[0] - ys_rep[0]),
            abs(xs_ind[-1] - xs_rep[-1]),
        )
        # Round-trip inverse Kremser on matrix solution recovers exact N_int
        if ki["mode"] == "absorption":
            y_eq0 = m * x_in + b
            phi_mat = (ys_ind[0] - y_eq0) / (y_in - y_eq0)
            n_back = _kremser_n_from_phi(A, phi_mat)
            phi_des = (float(ko["y_out_design"]) - y_eq0) / (y_in - y_eq0)
            n_des_ind = _kremser_n_from_phi(A, phi_des)
        else:
            x_eqn = (y_in - b) / m
            phi_mat = (xs_ind[-1] - x_eqn) / (x_in - x_eqn)
            n_back = _kremser_n_from_phi(S, phi_mat)
            phi_des = (float(ko["x_out_design"]) - x_eqn) / (x_in - x_eqn)
            n_des_ind = _kremser_n_from_phi(S, phi_des)
        n_roundtrip_err = max(abs(n_back - float(n_int)), abs(float(ko["N_exact_stages"]) - n_des_ind))

        checks["kremser_tridiagonal_matrix_parity"] = bool(parity_err < 1.0e-11 and n_roundtrip_err < 1.0e-10)
        checks["kremser_stage_and_overall_mass_balance"] = bool(max_stage_mb < 1.0e-12 and max_stage_eq < 1.0e-12 and overall_mb < 1.0e-12)
        residuals["kremser_vs_matrix_err"] = parity_err
        residuals["kremser_n_roundtrip_err"] = n_roundtrip_err
        residuals["kremser_stage_mb_rel_err"] = max(max_stage_mb, overall_mb)

    if "packed_tower" in inputs and inputs["packed_tower"] is not None:
        pi = inputs["packed_tower"]
        po = result["packed_tower"]
        L = float(pi["L_mol_s"])
        G = float(pi["G_mol_s"])
        m = float(pi["m"])
        b = float(pi["b"])
        y_in = float(pi["y_in"])
        y_out = float(pi["y_out"])
        x_in = float(pi["x_in"])
        HTU_OG = float(pi["HTU_OG_m"])

        # Independent 32-pt Gauss-Legendre quadrature of NTU_OG = int_{y_out}^{y_in} dy / (y - y*(x(y)))
        def _ntu_integrand(y: float) -> float:
            x_y = x_in + (G / L) * (y - y_out)
            y_star = m * x_y + b
            return 1.0 / (y - y_star)

        ntu_quad = _composite_gl_quad(_ntu_integrand, y_out, y_in, panels=8, order=32)
        ntu_err = abs(float(po["NTU_OG"]) - ntu_quad) / max(1.0e-12, ntu_quad)
        z_err = abs(float(po["packed_height_Z_m"]) - HTU_OG * ntu_quad) / max(1.0e-12, HTU_OG * ntu_quad)
        pt_mb_err = abs(G * (y_in - y_out) - L * (float(po["x_out"]) - x_in)) / max(1.0e-12, G * y_in)

        checks["packed_tower_ntu_quadrature_exact"] = bool(ntu_err < 1.0e-11 and z_err < 1.0e-11 and pt_mb_err < 1.0e-12)
        residuals["packed_tower_ntu_rel_err"] = ntu_err
        residuals["packed_tower_height_rel_err"] = z_err

    if "extraction" in inputs and inputs["extraction"] is not None:
        ei = inputs["extraction"]
        eo = result["extraction"]
        R_s = float(ei["R_raffinate_mol_s"])
        E_s = float(ei["E_extract_mol_s"])
        K_D = float(ei["K_D"])
        x_in = float(ei["x_in"])
        y_in = float(ei["y_in"])
        n_int = int(eo["N_integer_stages"])

        xs_ind, ys_ind = _solve_countercurrent_tridiagonal(n_int, R_s, E_s, K_D, 0.0, x_in, y_in)
        ex_int = eo["integer_stage_kremser"]
        ex_mat = eo["tridiagonal_matrix_solution"]
        ex_parity = max(
            abs(xs_ind[-1] - float(ex_int["x_out"])),
            abs(ys_ind[0] - float(ex_int["y_out"])),
            abs(xs_ind[-1] - float(ex_mat["x_out"])),
            abs(ys_ind[0] - float(ex_mat["y_out"])),
        )
        scale = max(1.0e-12, R_s * x_in + E_s * y_in)
        ex_mb = abs(R_s * (x_in - xs_ind[-1]) - E_s * (ys_ind[0] - y_in)) / scale

        checks["extraction_tridiagonal_matrix_parity"] = bool(ex_parity < 1.0e-11 and ex_mb < 1.0e-12)
        residuals["extraction_vs_matrix_err"] = ex_parity
        residuals["extraction_mb_rel_err"] = ex_mb

    return checks, residuals


def solve_absorption_kremser_and_extraction(params: Mapping[str, Any]) -> dict[str, Any]:
    has_container = any(k in params for k in _ABSORPTION_CONTAINER_KEYS)
    if has_container:
        _assert_allowed_keys(params, _ABSORPTION_CONTAINER_KEYS, "absorption_kremser_and_extraction")
        k_raw = params.get("kremser")
        pt_raw = params.get("packed_tower")
        ex_raw = params.get("extraction")
    else:
        # Allow flat top-level Kremser fields for caller ergonomics
        _assert_allowed_keys(params, _KREMSER_ALLOWED_KEYS, "absorption_kremser_and_extraction")
        k_raw = params
        pt_raw = None
        ex_raw = None

    if k_raw is None and pt_raw is None and ex_raw is None:
        raise ChemProcessOracleError(
            "Provide at least one of 'kremser', 'packed_tower', or 'extraction' (or flat Kremser parameters).",
            code="MISSING_PARAMETER",
        )

    norm_inputs: dict[str, Any] = {}
    result: dict[str, Any] = {}
    if k_raw is not None:
        kn, kr = _solve_kremser_block(_assert_mapping(k_raw, "kremser"))
        norm_inputs["kremser"] = kn
        result["kremser"] = kr
    if pt_raw is not None:
        pn, pr = _solve_packed_tower_block(_assert_mapping(pt_raw, "packed_tower"))
        norm_inputs["packed_tower"] = pn
        result["packed_tower"] = pr
    if ex_raw is not None:
        en, er = _solve_extraction_block(_assert_mapping(ex_raw, "extraction"))
        norm_inputs["extraction"] = en
        result["extraction"] = er

    checks, residuals = _verify_absorption_and_extraction_witness(norm_inputs, result)
    return _seal_action_response("absorption_kremser_and_extraction", norm_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 8. Subsystem 6: API 520 Pressure Relief Sizing & IEC 61511 LOPA / SIL
# ---------------------------------------------------------------------------

_SAFETY_ALLOWED_KEYS = frozenset({"api520_gas", "api520_liquid", "sil_lopa"})

_API520_GAS_KEYS = frozenset(
    {
        "W_kg_h",
        "W_kg_s",
        "P1_kPa_abs",
        "P2_kPa_abs",
        "T_K",
        "M_kg_kmol",
        "k_cp_cv",
        "Z_compressibility",
        "K_d",
        "K_b",
        "K_c",
    }
)

_API520_LIQ_KEYS = frozenset(
    {
        "Q_m3_h",
        "Q_L_min",
        "W_kg_h",
        "rho_kg_m3",
        "P1_kPa_abs",
        "P2_kPa_abs",
        "K_d",
        "K_w",
        "K_c",
        "K_v",
        "mu_Pa_s",
    }
)

_SIL_LOPA_KEYS = frozenset(
    {
        "architecture",
        "lambda_DU_per_hr",
        "T_I_hr",
        "beta_ccf",
        "initiating_event_freq_per_yr",
        "tolerable_freq_per_yr",
        "ipls",
        "conditional_modifiers",
    }
)


def _select_api526_orifice(area_mm2: float) -> dict[str, Any]:
    for letter, std_area in API526_ORIFICES_MM2:
        if std_area >= area_mm2:
            return {
                "orifice_letter": letter,
                "standard_area_mm2": std_area,
                "utilization_fraction": area_mm2 / std_area,
                "multiple_valves_needed": False,
                "min_parallel_T_valves": 1,
            }
    max_t = API526_ORIFICES_MM2[-1][1]
    n_t = int(math.ceil(area_mm2 / max_t))
    return {
        "orifice_letter": "MULTIPLE_T",
        "standard_area_mm2": n_t * max_t,
        "utilization_fraction": area_mm2 / (n_t * max_t),
        "multiple_valves_needed": True,
        "min_parallel_T_valves": n_t,
    }


def _api520_gas_c_dim(k: float) -> float:
    return math.sqrt(k * ((2.0 / (k + 1.0)) ** ((k + 1.0) / (k - 1.0))))


def _api520_gas_f2(k: float, r: float) -> float:
    return math.sqrt((k / (k - 1.0)) * (r ** (2.0 / k)) * ((1.0 - (r ** ((k - 1.0) / k))) / (1.0 - r)))


def _sil_band_from_pfd(pfd: float) -> dict[str, Any]:
    """Map PFD_avg (and RRF = 1/PFD_avg) to exact IEC 61511 low-demand SIL 0..4."""
    rrf = 1.0 / pfd
    if pfd > 1.0e-1:
        sil = 0
        label = "SIL_0_NO_SIL"
    elif pfd > 1.0e-2:
        sil = 1
        label = "SIL_1"
    elif pfd > 1.0e-3:
        sil = 2
        label = "SIL_2"
    elif pfd > 1.0e-4:
        sil = 3
        label = "SIL_3"
    elif pfd >= 1.0e-5:
        sil = 4
        label = "SIL_4"
    else:
        sil = 5
        label = "EXCEEDS_SIL_4"
    return {"sil_level": sil, "sil_label": label, "RRF": rrf}


def _sis_pfd_instantaneous(arch: str, t: float, lam_i: float, lam_c: float, lam_du: float) -> float:
    """Cancellation-free instantaneous probability of failure on demand P_fail(t)."""
    if arch == "1oo1":
        return -math.expm1(-lam_du * t)
    qc = -math.expm1(-lam_c * t)
    qi = -math.expm1(-lam_i * t)
    surv_c = 1.0 - qc
    if arch == "1oo2":
        return qc + surv_c * (qi * qi)
    if arch == "2oo2":
        return qc + surv_c * (2.0 * qi - qi * qi)
    if arch == "2oo3":
        return qc + surv_c * (3.0 * qi * qi - 2.0 * (qi ** 3))
    raise ChemProcessOracleError(f"Unsupported SIS architecture {arch!r}.", code="INVALID_CHOICE")


def _sis_pfd_iec61508_closed_form(arch: str, lam_du: float, t_i: float, beta: float) -> float:
    """Standard IEC 61508-6 low-demand simplified PFD_avg with beta-factor CCF."""
    lt = lam_du * t_i
    li_t = (1.0 - beta) * lt
    lc_t = beta * lt
    if arch == "1oo1":
        return 0.5 * lt
    if arch == "1oo2":
        return (li_t * li_t) / 3.0 + 0.5 * lc_t
    if arch == "2oo2":
        return li_t + 0.5 * lc_t
    if arch == "2oo3":
        return (li_t * li_t) + 0.5 * lc_t
    raise ChemProcessOracleError(f"Unsupported SIS architecture {arch!r}.", code="INVALID_CHOICE")


def _solve_api520_gas_block(g_raw: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(g_raw, _API520_GAS_KEYS, "api520_gas")
    has_w_h = g_raw.get("W_kg_h") is not None
    has_w_s = g_raw.get("W_kg_s") is not None
    if has_w_h and has_w_s:
        raise ChemProcessOracleError("Specify either 'W_kg_h' or 'W_kg_s', not both.", code="CONFLICTING_PARAMETERS")
    if has_w_s:
        mdot_kg_s = _assert_strict_float(g_raw["W_kg_s"], "api520_gas.W_kg_s", strictly_gt=0.0, hi=1.0e6)
        W_kg_h = mdot_kg_s * 3600.0
    else:
        W_kg_h = _assert_strict_float(_require_key(g_raw, "W_kg_h", "api520_gas"), "api520_gas.W_kg_h", strictly_gt=0.0, hi=1.0e9)
        mdot_kg_s = W_kg_h / 3600.0

    P1_kPa = _assert_strict_float(_require_key(g_raw, "P1_kPa_abs", "api520_gas"), "api520_gas.P1_kPa_abs", strictly_gt=1.0, hi=1.0e6)
    P2_kPa = _assert_strict_float(g_raw.get("P2_kPa_abs", 101.325), "api520_gas.P2_kPa_abs", strictly_gt=0.0, strictly_lt=P1_kPa)
    T_K = _assert_strict_float(_require_key(g_raw, "T_K", "api520_gas"), "api520_gas.T_K", strictly_gt=20.0, hi=4000.0)
    M_mw = _assert_strict_float(_require_key(g_raw, "M_kg_kmol", "api520_gas"), "api520_gas.M_kg_kmol", strictly_gt=1.0, hi=1000.0)
    k = _assert_strict_float(_require_key(g_raw, "k_cp_cv", "api520_gas"), "api520_gas.k_cp_cv", strictly_gt=1.01, hi=2.0)
    Z = _assert_strict_float(g_raw.get("Z_compressibility", 1.0), "api520_gas.Z_compressibility", strictly_gt=0.1, hi=3.0)
    K_d = _assert_strict_float(g_raw.get("K_d", 0.975), "api520_gas.K_d", strictly_gt=0.1, hi=1.0)
    K_b = _assert_strict_float(g_raw.get("K_b", 1.0), "api520_gas.K_b", strictly_gt=0.1, hi=1.0)
    K_c = _assert_strict_float(g_raw.get("K_c", 1.0), "api520_gas.K_c", strictly_gt=0.1, hi=1.0)

    P1_Pa = P1_kPa * 1000.0
    P2_Pa = P2_kPa * 1000.0
    r_p = P2_Pa / P1_Pa
    r_c = (2.0 / (k + 1.0)) ** (k / (k - 1.0))
    P_cf_kPa = P1_kPa * r_c
    C_dim = _api520_gas_c_dim(k)
    C_api520_si = (3.6 / math.sqrt(R_UNIVERSAL_J_KMOLK)) * C_dim

    is_critical = bool(r_p <= r_c + 1.0e-14)
    F2_at_rc = _api520_gas_f2(k, r_c)
    G_crit = P1_Pa * C_dim * math.sqrt(M_mw / (Z * R_UNIVERSAL_J_KMOLK * T_K))
    A_crit_m2 = mdot_kg_s / (K_d * K_b * K_c * G_crit)

    if is_critical:
        regime = "critical_choked"
        F2_val = F2_at_rc
        G_flux = G_crit
        A_req_m2 = A_crit_m2
    else:
        regime = "subcritical"
        F2_val = _api520_gas_f2(k, r_p)
        G_flux = P1_Pa * F2_val * math.sqrt(2.0 * (1.0 - r_p)) * math.sqrt(M_mw / (Z * R_UNIVERSAL_J_KMOLK * T_K))
        A_req_m2 = mdot_kg_s / (K_d * K_c * G_flux)

    A_req_mm2 = A_req_m2 * 1.0e6
    # Subcritical formula evaluated right at r_c (with K_b == 1 comparison) to witness exact continuity
    G_sub_at_rc = P1_Pa * F2_at_rc * math.sqrt(2.0 * (1.0 - r_c)) * math.sqrt(M_mw / (Z * R_UNIVERSAL_J_KMOLK * T_K))
    A_sub_at_rc_m2 = mdot_kg_s / (K_d * K_b * K_c * G_sub_at_rc)

    g_norm = {
        "W_kg_h": W_kg_h,
        "W_kg_s": mdot_kg_s,
        "P1_kPa_abs": P1_kPa,
        "P2_kPa_abs": P2_kPa,
        "T_K": T_K,
        "M_kg_kmol": M_mw,
        "k_cp_cv": k,
        "Z_compressibility": Z,
        "K_d": K_d,
        "K_b": K_b,
        "K_c": K_c,
    }
    g_res = {
        "flow_regime": regime,
        "is_critical_choked": is_critical,
        "pressure_ratio_P2_over_P1": r_p,
        "critical_pressure_ratio_rc": r_c,
        "P_cf_kPa_abs": P_cf_kPa,
        "C_dimensionless": C_dim,
        "C_api520_si": C_api520_si,
        "F2_subcritical_coefficient": F2_val,
        "mass_flux_G_kg_m2s": G_flux,
        "required_area_m2": A_req_m2,
        "required_area_mm2": A_req_mm2,
        "critical_area_at_Pcf_m2": A_crit_m2,
        "subcritical_area_at_Pcf_m2": A_sub_at_rc_m2,
        "api526_selection": _select_api526_orifice(A_req_mm2),
    }
    return g_norm, g_res


def _solve_api520_liquid_block(l_raw: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(l_raw, _API520_LIQ_KEYS, "api520_liquid")
    rho = _assert_strict_float(l_raw.get("rho_kg_m3", 998.0), "api520_liquid.rho_kg_m3", strictly_gt=100.0, hi=2.5e4)
    flow_specs = sum(l_raw.get(k) is not None for k in ("Q_m3_h", "Q_L_min", "W_kg_h"))
    if flow_specs != 1:
        raise ChemProcessOracleError(
            "Provide exactly one flow rate among 'Q_m3_h', 'Q_L_min', or 'W_kg_h' for api520_liquid.",
            code="INVALID_FLOW_SPEC",
        )
    if l_raw.get("Q_m3_h") is not None:
        Q_m3_h = _assert_strict_float(l_raw["Q_m3_h"], "api520_liquid.Q_m3_h", strictly_gt=0.0, hi=1.0e7)
        Q_m3_s = Q_m3_h / 3600.0
    elif l_raw.get("Q_L_min") is not None:
        Q_L_min = _assert_strict_float(l_raw["Q_L_min"], "api520_liquid.Q_L_min", strictly_gt=0.0, hi=1.0e9)
        Q_m3_s = Q_L_min / 60_000.0
        Q_m3_h = Q_m3_s * 3600.0
    else:
        W_kg_h = _assert_strict_float(l_raw["W_kg_h"], "api520_liquid.W_kg_h", strictly_gt=0.0, hi=1.0e10)
        Q_m3_s = (W_kg_h / 3600.0) / rho
        Q_m3_h = Q_m3_s * 3600.0

    P1_kPa = _assert_strict_float(_require_key(l_raw, "P1_kPa_abs", "api520_liquid"), "api520_liquid.P1_kPa_abs", strictly_gt=1.0, hi=1.0e6)
    P2_kPa = _assert_strict_float(l_raw.get("P2_kPa_abs", 101.325), "api520_liquid.P2_kPa_abs", strictly_gt=0.0, strictly_lt=P1_kPa)
    K_d = _assert_strict_float(l_raw.get("K_d", 0.65), "api520_liquid.K_d", strictly_gt=0.1, hi=1.0)
    K_w = _assert_strict_float(l_raw.get("K_w", 1.0), "api520_liquid.K_w", strictly_gt=0.1, hi=1.0)
    K_c = _assert_strict_float(l_raw.get("K_c", 1.0), "api520_liquid.K_c", strictly_gt=0.1, hi=1.0)

    dP_Pa = (P1_kPa - P2_kPa) * 1000.0
    A_prelim_m2 = (Q_m3_s / (K_d * K_w * K_c)) * math.sqrt(rho / (2.0 * dP_Pa))

    Re_orifice: float | None = None
    mu_val: float | None = None
    if l_raw.get("mu_Pa_s") is not None:
        if l_raw.get("K_v") is not None:
            raise ChemProcessOracleError("Specify either 'K_v' or 'mu_Pa_s', not both.", code="CONFLICTING_PARAMETERS")
        mu_val = _assert_strict_float(l_raw["mu_Pa_s"], "api520_liquid.mu_Pa_s", strictly_gt=1.0e-6, hi=1000.0)
        # API 520 §5.7.2.2 iterative viscosity correction: Re = (Q*rho)/(mu*sqrt(A)) * (2/sqrt(pi)) = rho*v*D/mu
        A_cur = A_prelim_m2
        K_v = 1.0
        for _ in range(40):
            D_eq = math.sqrt(4.0 * A_cur / math.pi)
            vel = Q_m3_s / A_cur
            Re_orifice = rho * vel * D_eq / mu_val
            if Re_orifice < 30.0:
                raise ChemProcessOracleError(
                    f"API 520 viscosity correlation out of valid range (Re={Re_orifice:.2f} < 30).",
                    code="VISCOSITY_OUT_OF_RANGE",
                )
            K_v_new = min(1.0, 1.0 / (0.9935 + 2.878 / math.sqrt(Re_orifice) + 342.75 / (Re_orifice ** 1.5)))
            A_next = A_prelim_m2 / K_v_new
            if abs(A_next - A_cur) <= 1.0e-14 * A_cur:
                K_v = K_v_new
                A_cur = A_next
                break
            K_v = K_v_new
            A_cur = A_next
        A_req_m2 = A_cur
    else:
        K_v = _assert_strict_float(l_raw.get("K_v", 1.0), "api520_liquid.K_v", strictly_gt=0.05, hi=1.0)
        A_req_m2 = A_prelim_m2 / K_v

    A_req_mm2 = A_req_m2 * 1.0e6
    l_norm = {
        "Q_m3_h": Q_m3_h,
        "Q_m3_s": Q_m3_s,
        "rho_kg_m3": rho,
        "P1_kPa_abs": P1_kPa,
        "P2_kPa_abs": P2_kPa,
        "K_d": K_d,
        "K_w": K_w,
        "K_c": K_c,
        "K_v": K_v,
        "mu_Pa_s": mu_val,
    }
    l_res = {
        "specific_gravity_G": rho / 1000.0,
        "delta_P_kPa": P1_kPa - P2_kPa,
        "K_v_effective": K_v,
        "Re_orifice": Re_orifice,
        "preliminary_area_mm2": A_prelim_m2 * 1.0e6,
        "required_area_m2": A_req_m2,
        "required_area_mm2": A_req_mm2,
        "api526_selection": _select_api526_orifice(A_req_mm2),
    }
    return l_norm, l_res


def _solve_sil_lopa_block(s_raw: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(s_raw, _SIL_LOPA_KEYS, "sil_lopa")
    arch = _assert_strict_str(
        s_raw.get("architecture", "1oo2"),
        "sil_lopa.architecture",
        choices=("1oo1", "1oo2", "2oo2", "2oo3"),
        lower=True,
    )
    lam_du = _assert_strict_float(_require_key(s_raw, "lambda_DU_per_hr", "sil_lopa"), "sil_lopa.lambda_DU_per_hr", strictly_gt=0.0, hi=1.0e-1)
    T_I = _assert_strict_float(_require_key(s_raw, "T_I_hr", "sil_lopa"), "sil_lopa.T_I_hr", strictly_gt=0.0, hi=876_000.0)
    default_beta = 0.0 if arch == "1oo1" else 0.05
    beta = _assert_strict_float(s_raw.get("beta_ccf", default_beta), "sil_lopa.beta_ccf", lo=0.0, strictly_lt=1.0)
    if arch == "1oo1":
        beta = 0.0

    lam_i = (1.0 - beta) * lam_du
    lam_c = beta * lam_du
    pfd_iec = _sis_pfd_iec61508_closed_form(arch, lam_du, T_I, beta)
    # Exact time-averaged integral PFD_avg = (1/T_I) * int_0^{T_I} P_fail(t) dt
    pfd_exact = _composite_gl_quad(
        lambda t: _sis_pfd_instantaneous(arch, t, lam_i, lam_c, lam_du),
        0.0,
        T_I,
        panels=8,
        order=32,
    ) / T_I
    if pfd_iec <= 0.0 or pfd_exact <= 0.0:
        raise ChemProcessOracleError("Computed PFD_avg must be strictly positive.", code="UNDERFLOW")
    rrf_iec = 1.0 / pfd_iec
    rrf_exact = 1.0 / pfd_exact
    sil_iec = _sil_band_from_pfd(pfd_iec)
    sil_exact = _sil_band_from_pfd(pfd_exact)

    # Optional LOPA layer aggregation
    lopa_norm: dict[str, Any] | None = None
    lopa_res: dict[str, Any] | None = None
    if s_raw.get("initiating_event_freq_per_yr") is not None:
        f_ie = _assert_strict_float(s_raw["initiating_event_freq_per_yr"], "sil_lopa.initiating_event_freq_per_yr", strictly_gt=0.0, hi=1.0e4)
        f_tol = _assert_strict_float(_require_key(s_raw, "tolerable_freq_per_yr", "LOPA"), "sil_lopa.tolerable_freq_per_yr", strictly_gt=1.0e-12, hi=1.0)
        raw_ipls = s_raw.get("ipls", [])
        if not isinstance(raw_ipls, list) or len(raw_ipls) > MAX_LOPA_IPLS:
            raise ChemProcessOracleError(f"sil_lopa.ipls must be a list of at most {MAX_LOPA_IPLS} IPLs.", code="INVALID_TYPE")
        ipl_list: list[dict[str, Any]] = []
        ipl_prod = 1.0
        for idx, item in enumerate(raw_ipls):
            m_it = _assert_mapping(item, f"sil_lopa.ipls[{idx}]")
            _assert_allowed_keys(m_it, frozenset({"name", "pfd"}), f"sil_lopa.ipls[{idx}]")
            nm = _assert_strict_str(m_it.get("name", f"IPL_{idx + 1}"), f"sil_lopa.ipls[{idx}].name")
            p_v = _assert_strict_float(_require_key(m_it, "pfd", f"ipls[{idx}]"), f"sil_lopa.ipls[{idx}].pfd", strictly_gt=1.0e-6, hi=1.0)
            ipl_list.append({"name": nm, "pfd": p_v})
            ipl_prod *= p_v

        raw_cms = s_raw.get("conditional_modifiers", [])
        if not isinstance(raw_cms, list) or len(raw_cms) > MAX_LOPA_IPLS:
            raise ChemProcessOracleError("sil_lopa.conditional_modifiers must be a list.", code="INVALID_TYPE")
        cm_list: list[dict[str, Any]] = []
        cm_prod = 1.0
        for idx, item in enumerate(raw_cms):
            m_it = _assert_mapping(item, f"sil_lopa.conditional_modifiers[{idx}]")
            _assert_allowed_keys(m_it, frozenset({"name", "probability"}), f"sil_lopa.conditional_modifiers[{idx}]")
            nm = _assert_strict_str(m_it.get("name", f"CM_{idx + 1}"), f"sil_lopa.conditional_modifiers[{idx}].name")
            pr = _assert_strict_float(_require_key(m_it, "probability", f"cm[{idx}]"), f"sil_lopa.conditional_modifiers[{idx}].probability", strictly_gt=0.0, hi=1.0)
            cm_list.append({"name": nm, "probability": pr})
            cm_prod *= pr

        f_before_sis = f_ie * cm_prod * ipl_prod
        pfd_req = min(1.0, f_tol / f_before_sis)
        rrf_req = f_before_sis / f_tol
        target_sil = _sil_band_from_pfd(pfd_req)
        f_mitigated_iec = f_before_sis * pfd_iec
        f_mitigated_exact = f_before_sis * pfd_exact

        lopa_norm = {
            "initiating_event_freq_per_yr": f_ie,
            "tolerable_freq_per_yr": f_tol,
            "ipls": ipl_list,
            "conditional_modifiers": cm_list,
        }
        lopa_res = {
            "initiating_event_freq_per_yr": f_ie,
            "conditional_modifier_product": cm_prod,
            "ipl_pfd_product": ipl_prod,
            "unmitigated_by_sis_freq_per_yr": f_before_sis,
            "tolerable_freq_per_yr": f_tol,
            "required_PFD": pfd_req,
            "required_RRF": rrf_req,
            "target_SIL": target_sil["sil_level"],
            "target_SIL_label": target_sil["sil_label"],
            "mitigated_freq_iec_per_yr": f_mitigated_iec,
            "mitigated_freq_exact_per_yr": f_mitigated_exact,
            "sis_meets_lopa_target_iec": bool(f_mitigated_iec <= f_tol + 1.0e-18),
            "sis_meets_lopa_target_exact": bool(f_mitigated_exact <= f_tol + 1.0e-18),
        }

    s_norm: dict[str, Any] = {
        "architecture": arch,
        "lambda_DU_per_hr": lam_du,
        "T_I_hr": T_I,
        "beta_ccf": beta,
    }
    if lopa_norm is not None:
        s_norm["lopa"] = lopa_norm

    s_res: dict[str, Any] = {
        "sis": {
            "architecture": arch,
            "lambda_DU_per_hr": lam_du,
            "T_I_hr": T_I,
            "T_I_years": T_I / 8760.0,
            "beta_ccf": beta,
            "lambda_independent_per_hr": lam_i,
            "lambda_common_cause_per_hr": lam_c,
            "lambda_DU_times_T_I": lam_du * T_I,
            "PFD_avg_iec61508": pfd_iec,
            "RRF_iec61508": rrf_iec,
            "achieved_SIL_iec61508": sil_iec["sil_level"],
            "achieved_SIL_label_iec61508": sil_iec["sil_label"],
            "PFD_avg_exact_integral": pfd_exact,
            "RRF_exact_integral": rrf_exact,
            "achieved_SIL_exact_integral": sil_exact["sil_level"],
            "achieved_SIL_label_exact_integral": sil_exact["sil_label"],
            "iec_vs_exact_rel_diff": abs(pfd_iec - pfd_exact) / max(1.0e-30, pfd_exact),
        }
    }
    if lopa_res is not None:
        s_res["lopa"] = lopa_res
    return s_norm, s_res


def _verify_process_safety_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    if "api520_gas" in inputs and inputs["api520_gas"] is not None:
        gi = inputs["api520_gas"]
        go = result["api520_gas"]
        k = float(gi["k_cp_cv"])
        P1_Pa = float(gi["P1_kPa_abs"]) * 1000.0
        P2_Pa = float(gi["P2_kPa_abs"]) * 1000.0
        T_K = float(gi["T_K"])
        M_mw = float(gi["M_kg_kmol"])
        Z = float(gi["Z_compressibility"])
        K_d = float(gi["K_d"])
        K_b = float(gi["K_b"])
        K_c = float(gi["K_c"])
        mdot = float(gi["W_kg_s"])

        r_c = (2.0 / (k + 1.0)) ** (k / (k - 1.0))
        c_dim = _api520_gas_c_dim(k)
        f2_rc = _api520_gas_f2(k, r_c)
        # Exact choked/subcritical continuity identity at P_2 == P_cf: F2(r_c)*sqrt(2*(1-r_c)) == C_dim
        cont_err = abs(f2_rc * math.sqrt(2.0 * (1.0 - r_c)) - c_dim) / c_dim
        area_cont_err = abs(float(go["subcritical_area_at_Pcf_m2"]) - float(go["critical_area_at_Pcf_m2"])) / max(
            1.0e-30, float(go["critical_area_at_Pcf_m2"])
        )

        # Mass flux closure
        r_p = P2_Pa / P1_Pa
        if r_p <= r_c + 1.0e-14:
            g_ind = P1_Pa * c_dim * math.sqrt(M_mw / (Z * R_UNIVERSAL_J_KMOLK * T_K))
            mdot_ind = K_d * K_b * K_c * g_ind * float(go["required_area_m2"])
        else:
            f2_ind = _api520_gas_f2(k, r_p)
            g_ind = P1_Pa * f2_ind * math.sqrt(2.0 * (1.0 - r_p)) * math.sqrt(M_mw / (Z * R_UNIVERSAL_J_KMOLK * T_K))
            mdot_ind = K_d * K_c * g_ind * float(go["required_area_m2"])
        flux_err = abs(mdot_ind - mdot) / max(1.0e-30, mdot)

        checks["api520_gas_choked_subcritical_continuity"] = bool(cont_err < 1.0e-12 and area_cont_err < 1.0e-12)
        checks["api520_gas_mass_flux_closure"] = bool(flux_err < 1.0e-12)
        residuals["api520_gas_continuity_rel_err"] = max(cont_err, area_cont_err)
        residuals["api520_gas_mass_flux_rel_err"] = flux_err

    if "api520_liquid" in inputs and inputs["api520_liquid"] is not None:
        li = inputs["api520_liquid"]
        lo = result["api520_liquid"]
        Q_s = float(li["Q_m3_s"])
        rho = float(li["rho_kg_m3"])
        dP_Pa = (float(li["P1_kPa_abs"]) - float(li["P2_kPa_abs"])) * 1000.0
        A_m2 = float(lo["required_area_m2"])
        K_v = float(lo["K_v_effective"])
        q_ind = float(li["K_d"]) * float(li["K_w"]) * float(li["K_c"]) * K_v * A_m2 * math.sqrt(2.0 * dP_Pa / rho)
        liq_err = abs(q_ind - Q_s) / max(1.0e-30, Q_s)
        checks["api520_liquid_bernoulli_closure"] = bool(liq_err < 1.0e-12)
        residuals["api520_liquid_bernoulli_rel_err"] = liq_err

    if "sil_lopa" in inputs and inputs["sil_lopa"] is not None:
        si = inputs["sil_lopa"]
        so = result["sil_lopa"]
        sis = so["sis"]
        arch = str(si["architecture"])
        lam_du = float(si["lambda_DU_per_hr"])
        T_I = float(si["T_I_hr"])
        beta = float(si["beta_ccf"])
        lam_i = (1.0 - beta) * lam_du
        lam_c = beta * lam_du

        pfd_iec_ind = _sis_pfd_iec61508_closed_form(arch, lam_du, T_I, beta)
        pfd_quad_ind = _composite_gl_quad(
            lambda t: _sis_pfd_instantaneous(arch, t, lam_i, lam_c, lam_du),
            0.0,
            T_I,
            panels=16,
            order=32,
        ) / T_I
        iec_err = abs(float(sis["PFD_avg_iec61508"]) - pfd_iec_ind) / max(1.0e-30, pfd_iec_ind)
        quad_err = abs(float(sis["PFD_avg_exact_integral"]) - pfd_quad_ind) / max(1.0e-30, pfd_quad_ind)
        rrf_inv_err = max(
            abs(float(sis["RRF_iec61508"]) * float(sis["PFD_avg_iec61508"]) - 1.0),
            abs(float(sis["RRF_exact_integral"]) * float(sis["PFD_avg_exact_integral"]) - 1.0),
        )
        sil_band_ok = bool(
            sis["achieved_SIL_iec61508"] == _sil_band_from_pfd(float(sis["PFD_avg_iec61508"]))["sil_level"]
            and sis["achieved_SIL_exact_integral"] == _sil_band_from_pfd(float(sis["PFD_avg_exact_integral"]))["sil_level"]
        )

        checks["sis_iec61508_and_exact_quadrature_verified"] = bool(iec_err < 1.0e-12 and quad_err < 1.0e-12)
        checks["sis_rrf_pfd_inversion_and_sil_band"] = bool(rrf_inv_err < 1.0e-13 and sil_band_ok)
        residuals["sis_iec61508_rel_err"] = iec_err
        residuals["sis_quadrature_rel_err"] = quad_err
        residuals["sis_rrf_pfd_inv_err"] = rrf_inv_err

        if "lopa" in si and si["lopa"] is not None:
            li_l = si["lopa"]
            lo_l = so["lopa"]
            f_prod = float(li_l["initiating_event_freq_per_yr"])
            for cm in li_l["conditional_modifiers"]:
                f_prod *= float(cm["probability"])
            for ipl in li_l["ipls"]:
                f_prod *= float(ipl["pfd"])
            lopa_err = abs(float(lo_l["unmitigated_by_sis_freq_per_yr"]) - f_prod) / max(1.0e-30, f_prod)
            mit_err = abs(float(lo_l["mitigated_freq_iec_per_yr"]) - f_prod * float(sis["PFD_avg_iec61508"])) / max(
                1.0e-30, f_prod * float(sis["PFD_avg_iec61508"])
            )
            checks["lopa_frequency_and_mitigation_exact"] = bool(lopa_err < 1.0e-12 and mit_err < 1.0e-12)
            residuals["lopa_freq_rel_err"] = max(lopa_err, mit_err)

    return checks, residuals


def solve_process_safety_api520_and_sil_lopa(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _SAFETY_ALLOWED_KEYS, "process_safety_api520_and_sil_lopa")
    has_gas = params.get("api520_gas") is not None
    has_liq = params.get("api520_liquid") is not None
    has_sil = params.get("sil_lopa") is not None
    if not (has_gas or has_liq or has_sil):
        raise ChemProcessOracleError(
            "Provide at least one of 'api520_gas', 'api520_liquid', or 'sil_lopa' blocks.",
            code="MISSING_PARAMETER",
        )

    norm_inputs: dict[str, Any] = {}
    result: dict[str, Any] = {}
    if has_gas:
        gn, gr = _solve_api520_gas_block(_assert_mapping(params["api520_gas"], "api520_gas"))
        norm_inputs["api520_gas"] = gn
        result["api520_gas"] = gr
    if has_liq:
        ln, lr = _solve_api520_liquid_block(_assert_mapping(params["api520_liquid"], "api520_liquid"))
        norm_inputs["api520_liquid"] = ln
        result["api520_liquid"] = lr
    if has_sil:
        sn, sr = _solve_sil_lopa_block(_assert_mapping(params["sil_lopa"], "sil_lopa"))
        norm_inputs["sil_lopa"] = sn
        result["sil_lopa"] = sr

    checks, residuals = _verify_process_safety_witness(norm_inputs, result)
    return _seal_action_response("process_safety_api520_and_sil_lopa", norm_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 9. Independent Tamper-Resistant Response Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_WITNESS_VERIFIERS = {
    "mccabe_thiele_and_fenske_distillation": _verify_mccabe_thiele_witness,
    "reactor_cstr_pfr_and_damkohler": _verify_reactor_witness,
    "heat_exchanger_lmtd_and_ntu": _verify_heat_exchanger_witness,
    "pump_npsh_affinity_and_compressible_pipe": _verify_pump_and_compressible_pipe_witness,
    "absorption_kremser_and_extraction": _verify_absorption_and_extraction_witness,
    "process_safety_api520_and_sil_lopa": _verify_process_safety_witness,
}


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 sealing chain AND re-run from-scratch independent physics witnesses."""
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

    # 1. Cryptographic SHA-256 chain check
    try:
        exp_in_sha = _canonical_sha256(_sanitize_for_strict_json(inputs))
        exp_res_sha = _canonical_sha256(_sanitize_for_strict_json(result))
    except Exception as exc:
        return {"valid": False, "reasons": [f"Non-JSON or non-finite content: {exc}"]}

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

    # 2. Independent from-scratch physical conservation & equation re-verification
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
# 10. OpenAI Tool Schema & Fuzzer-Safe Multi-Form Canonical Dispatcher
# ---------------------------------------------------------------------------

CHEMICAL_PROCESS_ENGINEERING_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #183: Chemical Process Engineering, Distillation, Reactor Design, Heat Exchangers & Process "
            "Safety Machine-Checked Witness Oracle — Exact binary McCabe-Thiele stage-by-stage distillation "
            "(arbitrary feed q, Fenske N_min, Underwood R_min, Murphree E_MV, Molokanov/Eduljee Gilliland), "
            "isothermal & adiabatic CSTR/PFR/N-CSTRs-in-series/series-parallel & Packed-Bed Ergun reactors "
            "(analytical vs Gauss-Legendre parity, Damkohler Da), heat-exchanger LMTD & Bowman/Kern F vs "
            "epsilon-NTU exact equivalence (counterflow, parallel, TEMA E 1-2N/2-4N, exact Nusselt-Mason "
            "unmixed crossflow, Gnielinski/Dittus-Boelter 1/U), centrifugal pump Affinity Laws, Colebrook-White "
            "operating point, NPSH cavitation margin & Fanno/Isothermal compressible gas pipe choking, dilute "
            "Kremser absorption/stripping (with exact A==1 L'Hopital limit & tridiagonal matrix parity), "
            "packed-tower HTU/NTU & countercurrent liquid-liquid extraction, and API 520 gas/liquid pressure "
            "relief valve sizing & IEC 61511 LOPA/SIS (1oo1/1oo2/2oo2/2oo3 with beta-factor CCF & SIL 1-4)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Chemical process engineering oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific process parameters (or pass action keys flat alongside 'action').",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = CHEMICAL_PROCESS_ENGINEERING_ORACLE_SCHEMA
TOOL_SCHEMA = CHEMICAL_PROCESS_ENGINEERING_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(CHEMICAL_PROCESS_ENGINEERING_ORACLE_SCHEMA)


_ACTION_HANDLERS = {
    "mccabe_thiele_and_fenske_distillation": solve_mccabe_thiele_and_fenske_distillation,
    "reactor_cstr_pfr_and_damkohler": solve_reactor_cstr_pfr_and_damkohler,
    "heat_exchanger_lmtd_and_ntu": solve_heat_exchanger_lmtd_and_ntu,
    "pump_npsh_affinity_and_compressible_pipe": solve_pump_npsh_affinity_and_compressible_pipe,
    "absorption_kremser_and_extraction": solve_absorption_kremser_and_extraction,
    "process_safety_api520_and_sil_lopa": solve_process_safety_api520_and_sil_lopa,
}


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise ChemProcessOracleError(f"{label} exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
    decoded = json.loads(raw) if raw.strip() else {}
    if not isinstance(decoded, dict):
        raise ChemProcessOracleError(f"{label} must decode to a JSON object.", code="INVALID_ROOT")
    return decoded


def dispatch_chemical_process_engineering_oracle(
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
    except ChemProcessOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_chemical_process_distillation_reactors_heatx_oracle = dispatch_chemical_process_engineering_oracle
run_chemical_process_engineering_oracle = dispatch_chemical_process_engineering_oracle
run_tool = dispatch_chemical_process_engineering_oracle
execute_tool = dispatch_chemical_process_engineering_oracle
dispatch = dispatch_chemical_process_engineering_oracle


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


def certify_chemical_process_engineering_oracle(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end chemical engineering invariants and seal a SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Binary McCabe-Thiele (saturated liquid q=1), Fenske, Underwood & Gilliland
    mt_pay = {
        "action": "mccabe_thiele_and_fenske_distillation",
        "alpha": 2.5,
        "z_F": 0.50,
        "x_D": 0.95,
        "x_B": 0.05,
        "F_mol_s": 100.0,
        "q": 1.0,
        "reflux_multiplier": 1.3,
    }
    r_mt = dispatch_chemical_process_engineering_oracle(mt_pay)
    checks["inv01_mccabe_thiele_sat_liquid_fenske_underwood_gilliland"] = bool(
        r_mt.get("ok")
        and r_mt.get("certificate_verified")
        and abs(r_mt["result"]["material_balance"]["D_mol_s"] - 50.0) < 1.0e-12
        and r_mt["result"]["mccabe_thiele"]["N_exact_stages"] > r_mt["result"]["fenske_minimum_stages"]["N_min_total_stages"]
        and r_mt["certificate"]["residuals"]["underwood_vs_pinch_rel_err"] < 1.0e-11
        and r_mt["certificate"]["residuals"]["stage_replay_vle_max_err"] < 1.0e-12
    )

    # Inv 02: Arbitrary feed quality q (subcooled, 2-phase, sat vapor, superheated) & Murphree efficiency
    q_cases = [1.3, 0.5, 0.0, -0.2]
    q_res = [
        dispatch_chemical_process_engineering_oracle(
            {
                "action": "mccabe_thiele_and_fenske_distillation",
                "alpha": 2.4,
                "z_F": 0.45,
                "x_D": 0.92,
                "x_B": 0.06,
                "q": qv,
                "reflux_multiplier": 1.4,
            }
        )
        for qv in q_cases
    ]
    r_mt_emv = dispatch_chemical_process_engineering_oracle(
        {**mt_pay, "murphree_efficiency_E_MV": 0.75}
    )
    r_mt_part = dispatch_chemical_process_engineering_oracle(
        {**mt_pay, "condenser_type": "partial"}
    )
    checks["inv02_mccabe_thiele_arbitrary_q_partial_condenser_and_murphree"] = bool(
        all(r.get("ok") and r.get("certificate_verified") for r in q_res)
        and r_mt_emv.get("ok")
        and r_mt_emv.get("certificate_verified")
        and r_mt_emv["result"]["mccabe_thiele"]["N_exact_stages"] > r_mt["result"]["mccabe_thiele"]["N_exact_stages"]
        and r_mt_part.get("ok")
        and r_mt_part.get("certificate_verified")
    )

    # Inv 03: Isothermal 2nd-order gas-expansion CSTR/PFR analytical vs quadrature & N-CSTR convergence
    r_rxn2 = dispatch_chemical_process_engineering_oracle(
        {
            "action": "reactor_cstr_pfr_and_damkohler",
            "reaction_type": "irreversible_nth",
            "thermal_mode": "isothermal",
            "F_A0_mol_s": 5.0,
            "v0_m3_s": 0.1,
            "X_target": 0.80,
            "k_ref": 0.002,
            "order_n": 2.0,
            "epsilon_expansion": 0.5,
            "n_cstr_series": 10,
        }
    )
    ladder = r_rxn2["result"]["n_cstr_series"]["convergence_ladder"]
    ladder_vols = [row["V_total_m3"] for row in ladder]
    ladder_monotone = all(ladder_vols[i] > ladder_vols[i + 1] for i in range(len(ladder_vols) - 1))
    checks["inv03_reactor_cstr_pfr_analytical_quadrature_and_ncstr_convergence"] = bool(
        r_rxn2.get("ok")
        and r_rxn2.get("certificate_verified")
        and r_rxn2["certificate"]["residuals"]["pfr_analytical_vs_quad_rel_err"] < 1.0e-11
        and r_rxn2["result"]["pfr"]["V_pfr_m3"] < r_rxn2["result"]["cstr"]["V_cstr_m3"]
        and ladder_monotone
        and ladder[-1]["V_total_over_V_pfr"] < 1.05
    )

    # Inv 04: Adiabatic exothermic reversible reactor, series-parallel optimal B & PBR Ergun pressure drop
    r_rxn_ad = dispatch_chemical_process_engineering_oracle(
        {
            "action": "reactor_cstr_pfr_and_damkohler",
            "reaction_type": "reversible_first",
            "thermal_mode": "adiabatic",
            "F_A0_mol_s": 10.0,
            "v0_m3_s": 0.2,
            "X_target": 0.50,
            "k_ref": 0.05,
            "K_eq_ref": 10.0,
            "T0_K": 330.0,
            "T_ref_K": 330.0,
            "E_a_J_mol": 45_000.0,
            "delta_H_rxn_J_mol": -30_000.0,
            "sum_theta_Cp_J_molK": 250.0,
            "n_cstr_series": 4,
        }
    )
    r_rxn_sp = dispatch_chemical_process_engineering_oracle(
        {
            "action": "reactor_cstr_pfr_and_damkohler",
            "reaction_type": "series_parallel",
            "F_A0_mol_s": 10.0,
            "v0_m3_s": 0.1,
            "k1": 0.4,
            "k2": 0.15,
            "k3": 0.05,
        }
    )
    r_rxn_pbr = dispatch_chemical_process_engineering_oracle(
        {
            "action": "reactor_cstr_pfr_and_damkohler",
            "reaction_type": "irreversible_nth",
            "thermal_mode": "isothermal",
            "F_A0_mol_s": 5.0,
            "v0_m3_s": 0.1,
            "X_target": 0.60,
            "k_ref": 0.05,
            "order_n": 1.0,
            "pbr": {"k_prime": 0.002, "alpha_ergun_per_kg": 0.005, "W_max_kg": 180.0},
        }
    )
    checks["inv04_reactor_adiabatic_reversible_series_parallel_and_pbr_ergun"] = bool(
        r_rxn_ad.get("ok")
        and r_rxn_ad.get("certificate_verified")
        and r_rxn_ad["result"]["thermal_state"]["T_exit_K"] > 330.0
        and r_rxn_sp.get("ok")
        and r_rxn_sp.get("certificate_verified")
        and r_rxn_sp["result"]["pfr_beats_cstr_max_yield_B"] is True
        and r_rxn_pbr.get("ok")
        and r_rxn_pbr.get("certificate_verified")
        and r_rxn_pbr["certificate"]["residuals"]["pbr_ergun_analytical_y_err"] < 1.0e-10
    )

    # Inv 05: Heat exchanger LMTD == epsilon-NTU across counterflow, parallel, TEMA E 1-2N/2-4N, crossflow unmixed
    hx_cfgs = ("counterflow", "parallel_flow", "shell_tube_1_2n", "shell_tube_2_4n", "crossflow_both_unmixed")
    hx_res = [
        dispatch_chemical_process_engineering_oracle(
            {
                "action": "heat_exchanger_lmtd_and_ntu",
                "mode": "rating",
                "configuration": cfg,
                "C_h_W_K": 4200.0,
                "C_c_W_K": 6000.0,
                "T_hi_K": 420.0,
                "T_ci_K": 300.0,
                "U_W_m2K": 650.0,
                "A_m2": 12.0,
            }
        )
        for cfg in hx_cfgs
    ]
    # Sizing round-trip on TEMA E 1-2N
    t_ho_tema = hx_res[2]["result"]["thermal_solution"]["T_ho_K"]
    r_hx_size = dispatch_chemical_process_engineering_oracle(
        {
            "action": "heat_exchanger_lmtd_and_ntu",
            "mode": "sizing",
            "configuration": "shell_tube_1_2n",
            "C_h_W_K": 4200.0,
            "C_c_W_K": 6000.0,
            "T_hi_K": 420.0,
            "T_ci_K": 300.0,
            "T_ho_K": t_ho_tema,
            "U_W_m2K": 650.0,
        }
    )
    checks["inv05_heat_exchanger_lmtd_equals_ntu_across_all_configurations"] = bool(
        all(r.get("ok") and r.get("certificate_verified") for r in hx_res)
        and all(r["certificate"]["residuals"]["lmtd_vs_ntu_rel_err"] < 1.0e-11 for r in hx_res)
        and hx_res[0]["result"]["thermal_solution"]["Q_W"] > hx_res[1]["result"]["thermal_solution"]["Q_W"]
        and r_hx_size.get("ok")
        and abs(r_hx_size["result"]["thermal_solution"]["A_m2"] - 12.0) < 1.0e-10
    )

    # Inv 06: Heat exchanger 1/U (Gnielinski + Dittus-Boelter + fouling) & Cr == 1 balanced L'Hopital limit
    r_hx_u = dispatch_chemical_process_engineering_oracle(
        {
            "action": "heat_exchanger_lmtd_and_ntu",
            "mode": "rating",
            "configuration": "shell_tube_1_2n",
            "C_h_W_K": 5000.0,
            "C_c_W_K": 5000.0,
            "T_hi_K": 390.0,
            "T_ci_K": 300.0,
            "A_m2": 15.0,
            "overall_u": {
                "geometry": "cylindrical",
                "D_i_m": 0.020,
                "D_o_m": 0.025,
                "k_wall_W_mK": 16.0,
                "R_fi_m2K_W": 0.0002,
                "R_fo_m2K_W": 0.0003,
                "inside_convection": {"correlation": "gnielinski", "Re": 45_000.0, "Pr": 4.2, "k_W_mK": 0.62, "D_m": 0.020},
                "outside_convection": {"correlation": "dittus_boelter", "Re": 25_000.0, "Pr": 3.5, "k_W_mK": 0.58, "D_m": 0.030, "heating": False},
            },
        }
    )
    checks["inv06_heat_exchanger_overall_u_gnielinski_dittus_boelter_and_cr1"] = bool(
        r_hx_u.get("ok")
        and r_hx_u.get("certificate_verified")
        and r_hx_u["result"]["overall_u"]["U_fouled_W_m2K"] < r_hx_u["result"]["overall_u"]["U_clean_W_m2K"]
        and r_hx_u["certificate"]["residuals"]["lmtd_vs_ntu_rel_err"] < 1.0e-11
    )

    # Inv 07: Centrifugal pump Affinity Laws, Colebrook-White operating point & NPSH cavitation margin
    r_pump = dispatch_chemical_process_engineering_oracle(
        {
            "action": "pump_npsh_affinity_and_compressible_pipe",
            "pump": {
                "N1_rpm": 1450.0,
                "N2_rpm": 1750.0,
                "D1_m": 0.25,
                "D2_m": 0.27,
                "Q1_m3_s": 0.04,
                "H1_m": 32.0,
                "eta_pump": 0.78,
                "rho_kg_m3": 998.0,
                "a0_m": 42.0,
                "a1_s_m2": 20.0,
                "a2_s2_m5": 5750.0,
                "H_static_m": 18.0,
                "pipe_L_m": 250.0,
                "pipe_D_m": 0.15,
                "pipe_roughness_m": 4.5e-5,
                "pipe_sum_K_minor": 4.5,
                "mu_Pa_s": 1.0e-3,
                "P_suction_Pa": 101_325.0,
                "P_vapor_Pa": 3170.0,
                "z_suction_m": 2.5,
                "h_f_suction_m": 0.8,
                "NPSH_r_m": 3.5,
            },
        }
    )
    checks["inv07_pump_affinity_laws_colebrook_operating_point_and_npsh"] = bool(
        r_pump.get("ok")
        and r_pump.get("certificate_verified")
        and r_pump["result"]["pump"]["cavitation_npsh"]["cavitation_free"] is True
        and r_pump["certificate"]["residuals"]["operating_point_rel_err"] < 1.0e-11
        and r_pump["certificate"]["residuals"]["affinity_scaling_err"] < 1.0e-12
    )

    # Inv 08: Adiabatic Fanno (unchoked & choked) and Isothermal compressible pipe flow
    r_fanno = dispatch_chemical_process_engineering_oracle(
        {
            "action": "pump_npsh_affinity_and_compressible_pipe",
            "compressible_pipe": {
                "flow_model": "fanno_adiabatic",
                "gamma": 1.4,
                "M1": 0.30,
                "f_darcy": 0.02,
                "L_m": 15.0,
                "D_m": 0.10,
                "p1_Pa": 500_000.0,
                "T1_K": 300.0,
            },
        }
    )
    r_fanno_choked = dispatch_chemical_process_engineering_oracle(
        {
            "action": "pump_npsh_affinity_and_compressible_pipe",
            "compressible_pipe": {
                "flow_model": "fanno_adiabatic",
                "gamma": 1.4,
                "M1": 0.50,
                "f_darcy": 0.02,
                "L_m": 20.0,
                "D_m": 0.10,
                "p1_Pa": 500_000.0,
                "T1_K": 300.0,
            },
        }
    )
    r_iso = dispatch_chemical_process_engineering_oracle(
        {
            "action": "pump_npsh_affinity_and_compressible_pipe",
            "compressible_pipe": {
                "flow_model": "isothermal",
                "gamma": 1.4,
                "M1": 0.25,
                "f_darcy": 0.018,
                "L_m": 30.0,
                "D_m": 0.10,
                "p1_Pa": 600_000.0,
                "T1_K": 310.0,
            },
        }
    )
    checks["inv08_compressible_pipe_fanno_choking_and_isothermal_flow"] = bool(
        r_fanno.get("ok")
        and r_fanno.get("certificate_verified")
        and r_fanno["result"]["compressible_pipe"]["is_choked"] is False
        and r_fanno_choked.get("ok")
        and r_fanno_choked["result"]["compressible_pipe"]["is_choked"] is True
        and r_fanno_choked["result"]["compressible_pipe"]["M1_max_unchoked_for_L"] < 0.50
        and r_iso.get("ok")
        and r_iso.get("certificate_verified")
        and abs(r_iso["result"]["compressible_pipe"]["M_limit"] - 1.0 / math.sqrt(1.4)) < 1.0e-12
    )

    # Inv 09: Kremser absorption (A > 1), stripping (S > 1) & exact A == 1 L'Hopital limit + tridiagonal matrix parity
    r_krem_gt1 = dispatch_chemical_process_engineering_oracle(
        {
            "action": "absorption_kremser_and_extraction",
            "kremser": {"mode": "absorption", "L_mol_s": 140.0, "G_mol_s": 100.0, "m": 1.0, "y_in": 0.05, "y_out": 0.002, "x_in": 0.0},
        }
    )
    r_krem_eq1 = dispatch_chemical_process_engineering_oracle(
        {
            "action": "absorption_kremser_and_extraction",
            "kremser": {"mode": "absorption", "L_mol_s": 100.0, "G_mol_s": 100.0, "m": 1.0, "y_in": 0.05, "y_out": 0.005, "x_in": 0.0},
        }
    )
    r_strip = dispatch_chemical_process_engineering_oracle(
        {
            "action": "absorption_kremser_and_extraction",
            "kremser": {"mode": "stripping", "L_mol_s": 100.0, "G_mol_s": 120.0, "m": 1.25, "x_in": 0.04, "x_out": 0.002, "y_in": 0.0},
        }
    )
    checks["inv09_kremser_absorption_stripping_a1_lhopital_and_tridiagonal_parity"] = bool(
        r_krem_gt1.get("ok")
        and r_krem_gt1.get("certificate_verified")
        and r_krem_eq1.get("ok")
        and r_krem_eq1["result"]["kremser"]["is_A_equals_1_lhopital_regime"] is True
        and abs(r_krem_eq1["result"]["kremser"]["N_exact_stages"] - 9.0) < 1.0e-12
        and r_strip.get("ok")
        and r_strip.get("certificate_verified")
        and r_krem_gt1["certificate"]["residuals"]["kremser_vs_matrix_err"] < 1.0e-12
    )

    # Inv 10: Packed-tower HTU/NTU Gauss-Legendre quadrature & countercurrent liquid-liquid extraction
    r_pt_ex = dispatch_chemical_process_engineering_oracle(
        {
            "action": "absorption_kremser_and_extraction",
            "packed_tower": {
                "L_mol_s": 150.0,
                "G_mol_s": 100.0,
                "m": 1.0,
                "y_in": 0.06,
                "y_out": 0.003,
                "x_in": 0.0,
                "HTU_G_m": 0.45,
                "HTU_L_m": 0.30,
            },
            "extraction": {
                "R_raffinate_mol_s": 50.0,
                "E_extract_mol_s": 40.0,
                "K_D": 2.0,
                "x_in": 0.08,
                "x_out": 0.004,
                "y_in": 0.0,
            },
        }
    )
    checks["inv10_packed_tower_htu_ntu_and_countercurrent_extraction_matrix"] = bool(
        r_pt_ex.get("ok")
        and r_pt_ex.get("certificate_verified")
        and r_pt_ex["certificate"]["residuals"]["packed_tower_ntu_rel_err"] < 1.0e-11
        and r_pt_ex["certificate"]["residuals"]["extraction_vs_matrix_err"] < 1.0e-12
    )

    # Inv 11: API 520 gas critical/subcritical continuity at P2 == Pcf & liquid viscosity Kv relief
    r_api_crit = dispatch_chemical_process_engineering_oracle(
        {
            "action": "process_safety_api520_and_sil_lopa",
            "api520_gas": {
                "W_kg_h": 15_000.0,
                "P1_kPa_abs": 1200.0,
                "P2_kPa_abs": 101.325,
                "T_K": 360.0,
                "M_kg_kmol": 44.1,
                "k_cp_cv": 1.15,
                "Z_compressibility": 0.92,
            },
            "api520_liquid": {
                "Q_m3_h": 60.0,
                "rho_kg_m3": 850.0,
                "P1_kPa_abs": 900.0,
                "P2_kPa_abs": 150.0,
                "mu_Pa_s": 0.08,
            },
        }
    )
    p_cf_val = r_api_crit["result"]["api520_gas"]["P_cf_kPa_abs"]
    r_api_sub = dispatch_chemical_process_engineering_oracle(
        {
            "action": "process_safety_api520_and_sil_lopa",
            "api520_gas": {
                "W_kg_h": 15_000.0,
                "P1_kPa_abs": 1200.0,
                "P2_kPa_abs": p_cf_val + 1.0e-6,
                "T_K": 360.0,
                "M_kg_kmol": 44.1,
                "k_cp_cv": 1.15,
                "Z_compressibility": 0.92,
            },
        }
    )
    a_crit = r_api_crit["result"]["api520_gas"]["required_area_mm2"]
    a_sub_near = r_api_sub["result"]["api520_gas"]["required_area_mm2"]
    checks["inv11_api520_gas_choked_subcritical_continuity_and_liquid_relief"] = bool(
        r_api_crit.get("ok")
        and r_api_crit.get("certificate_verified")
        and r_api_sub.get("ok")
        and r_api_crit["result"]["api520_gas"]["is_critical_choked"] is True
        and r_api_sub["result"]["api520_gas"]["is_critical_choked"] is False
        and abs(a_sub_near - a_crit) / a_crit < 1.0e-8
        and r_api_crit["certificate"]["residuals"]["api520_gas_continuity_rel_err"] < 1.0e-12
        and r_api_crit["result"]["api520_liquid"]["K_v_effective"] < 1.0
    )

    # Inv 12: IEC 61511 LOPA & SIS 1oo1/1oo2/2oo2/2oo3 voting architecture ordering & SIL bands
    sis_archs = {}
    for arch_name in ("1oo1", "1oo2", "2oo2", "2oo3"):
        r_s = dispatch_chemical_process_engineering_oracle(
            {
                "action": "process_safety_api520_and_sil_lopa",
                "sil_lopa": {
                    "architecture": arch_name,
                    "lambda_DU_per_hr": 5.0e-7,
                    "T_I_hr": 8760.0,
                    "beta_ccf": 0.0 if arch_name == "1oo1" else 0.05,
                    "initiating_event_freq_per_yr": 0.1,
                    "tolerable_freq_per_yr": 1.0e-5,
                    "ipls": [
                        {"name": "BPCS_control", "pfd": 0.1},
                        {"name": "PSV_relief", "pfd": 0.05},
                    ],
                },
            }
        )
        sis_archs[arch_name] = r_s
    pfd_1oo1 = sis_archs["1oo1"]["result"]["sil_lopa"]["sis"]["PFD_avg_iec61508"]
    pfd_1oo2 = sis_archs["1oo2"]["result"]["sil_lopa"]["sis"]["PFD_avg_iec61508"]
    pfd_2oo3 = sis_archs["2oo3"]["result"]["sil_lopa"]["sis"]["PFD_avg_iec61508"]
    pfd_2oo2 = sis_archs["2oo2"]["result"]["sil_lopa"]["sis"]["PFD_avg_iec61508"]
    checks["inv12_iec61511_sis_voting_ccf_lopa_and_sil_bands"] = bool(
        all(r.get("ok") and r.get("certificate_verified") for r in sis_archs.values())
        and (pfd_1oo2 < pfd_2oo3 < pfd_1oo1 < pfd_2oo2)
        and sis_archs["1oo2"]["result"]["sil_lopa"]["sis"]["achieved_SIL_iec61508"] == 3
        and sis_archs["1oo2"]["result"]["sil_lopa"]["lopa"]["sis_meets_lopa_target_iec"] is True
    )

    # Inv 13: Anti-tamper verifier accepts honest receipts & rejects mutated/forged physics across all 6 actions
    honest_six = [r_mt, r_rxn2, hx_res[2], r_pump, r_pt_ex, r_api_crit]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_six)

    tampered_num = copy.deepcopy(r_mt)
    tampered_num["result"]["material_balance"]["D_mol_s"] += 1.0
    reject_mut = not verify_oracle_response_certificate(tampered_num)["valid"]

    tampered_sha = copy.deepcopy(hx_res[2])
    tampered_sha["certificate"]["sha256"] = "0" * 64
    reject_sha = not verify_oracle_response_certificate(tampered_sha)["valid"]

    forged = copy.deepcopy(r_api_crit)
    forged["result"]["api520_gas"]["required_area_m2"] *= 1.15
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
    mt_body = {k: v for k, v in mt_pay.items() if k != "action"}
    d_single = dispatch_chemical_process_engineering_oracle(mt_pay)
    d_dual = dispatch_chemical_process_engineering_oracle("mccabe_thiele_and_fenske_distillation", mt_body)
    d_json = dispatch_chemical_process_engineering_oracle(_strict_dumps(mt_pay))
    d_nested = dispatch_chemical_process_engineering_oracle({"action": "mccabe_thiele_and_fenske_distillation", "params": mt_body})
    d_kw = dispatch_chemical_process_engineering_oracle(action="mccabe_thiele_and_fenske_distillation", payload=mt_body)
    checks["inv14_openai_tool_schema_and_multiform_dispatcher_contract"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 6
        and d_single["sha256"] == d_dual["sha256"] == d_json["sha256"] == d_nested["sha256"] == d_kw["sha256"]
    )

    # Inv 15: Adversarial malformed inputs & physical impossibilities fail closed with strict finite JSON
    deep_obj: dict[str, Any] = {"a": 1}
    for _ in range(24):
        deep_obj = {"a": deep_obj}
    adversarial_cases: list[Any] = [
        None,
        {},
        {"action": "nonexistent_chem_action"},
        {"action": "mccabe_thiele_and_fenske_distillation", "alpha": float("nan"), "z_F": 0.5, "x_D": 0.9, "x_B": 0.1},
        {"action": "mccabe_thiele_and_fenske_distillation", "alpha": float("inf"), "z_F": 0.5, "x_D": 0.9, "x_B": 0.1},
        {"action": "mccabe_thiele_and_fenske_distillation", "alpha": True, "z_F": 0.5, "x_D": 0.9, "x_B": 0.1},
        {"action": "mccabe_thiele_and_fenske_distillation", "alpha": 2.5, "z_F": 0.5, "x_D": 0.4, "x_B": 0.1},
        {"action": "heat_exchanger_lmtd_and_ntu", "C_h_W_K": 1000.0, "C_c_W_K": 1000.0, "T_hi_K": 300.0, "T_ci_K": 350.0, "U_W_m2K": 500.0, "A_m2": 10.0},
        {"action": "process_safety_api520_and_sil_lopa", "api520_gas": {"W_kg_h": 1000.0, "P1_kPa_abs": 200.0, "P2_kPa_abs": 300.0, "T_K": 300.0, "M_kg_kmol": 28.97, "k_cp_cv": 1.4}},
        {"action": "reactor_cstr_pfr_and_damkohler", "params": deep_obj},
        "{not-valid-json",
        12345,
        ["list", "root"],
    ]
    adv_ok = True
    for bad in adversarial_cases:
        resp_bad = dispatch_chemical_process_engineering_oracle(bad)
        serialized = _strict_dumps(resp_bad)
        if resp_bad.get("ok") is not False or resp_bad.get("certificate_verified") is not False or not serialized:
            adv_ok = False
            break
    path_traversal_rejected = False
    try:
        _validate_safe_out_path("../escape.json")
    except ChemProcessOracleError:
        path_traversal_rejected = True
    checks["inv15_adversarial_malformed_inputs_fail_closed_strict_json"] = bool(adv_ok and path_traversal_rejected)

    # Inv 16: Determinism, zero base-weight mutation & bounded runtime
    r_mt_repeat = dispatch_chemical_process_engineering_oracle(mt_pay)
    r_hx_repeat = dispatch_chemical_process_engineering_oracle(
        {
            "action": "heat_exchanger_lmtd_and_ntu",
            "mode": "rating",
            "configuration": "crossflow_both_unmixed",
            "C_h_W_K": 4200.0,
            "C_c_W_K": 6000.0,
            "T_hi_K": 420.0,
            "T_ci_K": 300.0,
            "U_W_m2K": 650.0,
            "A_m2": 12.0,
        }
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        r_mt["sha256"] == r_mt_repeat["sha256"]
        and hx_res[4]["sha256"] == r_hx_repeat["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 30_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "distillation_N_min_fenske": r_mt["result"]["fenske_minimum_stages"]["N_min_total_stages"],
        "distillation_R_min_underwood": r_mt["result"]["underwood_minimum_reflux"]["R_min"],
        "distillation_N_exact_mccabe_thiele": r_mt["result"]["mccabe_thiele"]["N_exact_stages"],
        "reactor_2nd_order_V_cstr_m3": r_rxn2["result"]["cstr"]["V_cstr_m3"],
        "reactor_2nd_order_V_pfr_m3": r_rxn2["result"]["pfr"]["V_pfr_m3"],
        "reactor_pbr_y_exit": r_rxn_pbr["result"]["pbr"]["pressure_ratio_y_exit"],
        "heatx_tema_e_Q_W": hx_res[2]["result"]["thermal_solution"]["Q_W"],
        "heatx_tema_e_F_factor": hx_res[2]["result"]["thermal_solution"]["F_correction_factor"],
        "heatx_crossflow_unmixed_eps": hx_res[4]["result"]["thermal_solution"]["effectiveness_epsilon"],
        "pump_Q_op_m3_s": r_pump["result"]["pump"]["operating_point"]["Q_op_m3_s"],
        "pump_NPSH_a_m": r_pump["result"]["pump"]["cavitation_npsh"]["NPSH_a_m"],
        "fanno_L_choke_m": r_fanno["result"]["compressible_pipe"]["L_choke_m"],
        "kremser_a1_exact_stages": r_krem_eq1["result"]["kremser"]["N_exact_stages"],
        "packed_tower_Z_m": r_pt_ex["result"]["packed_tower"]["packed_height_Z_m"],
        "api520_gas_crit_area_mm2": r_api_crit["result"]["api520_gas"]["required_area_mm2"],
        "sis_1oo2_PFD_avg": pfd_1oo2,
        "sis_1oo2_RRF": sis_archs["1oo2"]["result"]["sil_lopa"]["sis"]["RRF_iec61508"],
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
            raise ChemProcessOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_chemical_process_engineering_oracle
run_certification = certify_chemical_process_engineering_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-75C — Tool #183: Chemical Process Engineering, Distillation, Reactor Design, "
            "Heat Exchangers & Process Safety Machine-Checked Witness Oracle."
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
        res = dispatch_chemical_process_engineering_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_chemical_process_engineering_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except ChemProcessOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_chemical_process_engineering_oracle(out_path=out_p, seed=args.seed)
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
    "R_UNIVERSAL_J_MOLK",
    "R_UNIVERSAL_J_KMOLK",
    "G_STANDARD_MPS2",
    "P_ATM_STD_PA",
    "API526_ORIFICES_MM2",
    "ChemProcessOracleError",
    "owner_sovereign_contract",
    "solve_mccabe_thiele_and_fenske_distillation",
    "solve_reactor_cstr_pfr_and_damkohler",
    "solve_heat_exchanger_lmtd_and_ntu",
    "solve_pump_npsh_affinity_and_compressible_pipe",
    "solve_absorption_kremser_and_extraction",
    "solve_process_safety_api520_and_sil_lopa",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_chemical_process_engineering_oracle",
    "certify_oracle",
    "run_certification",
    "CHEMICAL_PROCESS_ENGINEERING_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_chemical_process_engineering_oracle",
    "dispatch_chemical_process_distillation_reactors_heatx_oracle",
    "run_chemical_process_engineering_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
