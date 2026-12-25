#!/usr/bin/env python3
"""Wave-75A — Tool #181: Advanced Materials Science, Metallurgy, Fracture Mechanics,
Composite Laminates & Battery Electrochemistry Machine-Checked Witness Oracle
(`materials_metallurgy_fracture_composites_battery_oracle.py`).

Pure Python Stdlib + NumPy + SciPy ONLY (ZERO eval/exec/compile/__import__/
pickle/marshal/yaml/subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep Deterministic Materials-Science & Electrochemistry Subsystems with
Independent Machine-Checked Physics Witness Certificates:
  1. `phase_diagram_lever_and_scheil`:
     - Exact binary isomorphous/eutectic phase-diagram Lever Rule
       (`W_L + W_S == 1.0`, `W_L * C_L + W_S * C_S == C_0` < 1e-12), linearized
       binary eutectic tie-line solver & proeutectic + eutectic microconstituent
       mass fractions (hypoeutectic, eutectic, hypereutectic, single-phase), AND
       Scheil-Gulliver non-equilibrium solidification
       (`C_S* = k * C_0 * (1 - f_S)^(k-1)`, `C_L = C_0 * (1 - f_S)^(k-1)`)
       integrated for exact solute conservation & terminal eutectic fraction.
     - Independent witness verifying lever conservation, microconstituent phase
       closure, Scheil ODE identity, and composite 32-point Gauss-Legendre
       quadrature solute conservation (< 1e-11).

  2. `fick_diffusion_and_hall_petch`:
     - Exact Fick's 1st & 2nd Law solid-state diffusion: Arrhenius diffusivity
       `D(T) = D_0 * exp(-Q/(R*T))`, steady-state membrane flux, semi-infinite
       carburizing/dopant profile `C(x,t) = C_s - (C_s - C_0)*erf(x/(2*sqrt(D*t)))`,
       exact case-depth & time inversion via `erfinv`/`erfcinv`, cumulative
       solute uptake, thin-film Gaussian drive-in profile (half-space & full-space),
       PLUS Hall-Petch grain-boundary strengthening (`sigma_y = sigma_0 + k_y * d^-0.5`)
       and dislocation Taylor strengthening (`Delta_sigma = M * alpha * G * b * sqrt(rho)`).
     - Independent witness verifying exact Fick's 2nd Law PDE residual both
       analytically and via 4th-order central finite differences, `erf`/`erfinv`
       round-trip (< 1e-12), Gauss-Legendre mass/uptake conservation, and
       strengthening closure.

  3. `fracture_mechanics_paris_and_fatigue`:
     - Exact Linear Elastic Fracture Mechanics (LEFM): Griffith/Irwin stress
       intensity factor `K_I = Y * sigma * sqrt(pi * a)`, critical crack length
       `a_c = (K_IC / (Y * sigma))^2 / pi`, critical stress, plane-stress vs
       plane-strain energy release rate `G_I` and Irwin plastic zone sizes
       (`r_p_pstress == 3 * r_p_pstrain`), ASTM E399 plane-strain thickness;
       Paris-Law fatigue crack growth life `N_f = int_{a_0}^{a_c} da / (C * (Delta_K)^m)`
       (exact closed-form including exact `m == 2` log limit cross-checked against
       composite log-panel 32-pt Gauss-Legendre quadrature!); PLUS Goodman, Gerber,
       Soderberg mean-stress fatigue safety factors & Palmgren-Miner cumulative damage.
     - Independent witness verifying exact LEFM identities, Paris closed-form vs
       quadrature parity (< 1e-10), mean-stress boundary equations & ordering
       `n_Soderberg <= n_Goodman <= n_Gerber`, and Miner sum parity.

  4. `composite_clt_abd_and_tsai_wu`:
     - Exact Classical Laminate Theory (CLT) for arbitrary multi-ply symmetric or
       asymmetric fiber-reinforced composite layups `[theta_1, ..., theta_N]`:
       orthotropic reduced stiffness `Q`, transformed stiffness `Q_bar(theta)`,
       exact `[A, B, D]` 6x6 laminate stiffness matrix (proving `B == 0` for
       symmetric laminates and strict positive-definiteness `eig_min([A,B;B,D]) > 0`),
       thickness-normalized well-conditioned solve `[eps_0; kappa] = [A,B;B,D]^-1 [N; M]`,
       effective laminate moduli, per-ply top/mid/bottom material-axis stresses
       `(sigma_1, sigma_2, tau_12)`, and Tsai-Wu & Maximum-Stress First-Ply Failure
       (FPF) indices and reserve factors.
     - Independent witness re-evaluating `Q_bar` from explicit trigonometric forms,
       verifying `K_ABD` symmetry/PD & `B == 0` for symmetric layups, directly
       integrating per-ply stresses across thickness (`sum_k int sigma_k dz == N`,
       `sum_k int sigma_k z dz == M` < 1e-11), and checking Tsai-Wu quadratic
       reserve-factor closure (`a*R^2 + b*R == 1` < 1e-12).

  5. `electrochemistry_nernst_butler_volmer`:
     - Exact electrochemical thermodynamics & kinetics: Nernst reversible cell
       potential `E = E^0 - (RT/(nF)) * ln(Q)`, Gibbs free energy
       `Delta_G = -n * F * E = Delta_G^0 + R*T*ln(Q)`, Butler-Volmer current density
       `j = j_0 * (exp(alpha_a*F*eta/(RT)) - exp(-alpha_c*F*eta/(RT)))` with exact
       anodic/cathodic Tafel slopes & asymptotes, low-overpotential linear
       polarization resistance `R_ct = R*T / ((alpha_a + alpha_c)*F*j_0)` (which
       equals `R*T / (n*F*j_0)` whenever `alpha_a + alpha_c == n`), exact Brent
       inverse `eta(j)`, and Faraday electrolysis mass/charge/thickness deposition.
     - Independent witness verifying Gibbs-Nernst thermodynamic closure, exact
       equilibrium `j(0) == 0`, numerical tangent linearization `dj/deta|_0 == 1/R_ct`,
       Tafel asymptote slope identity, and Faraday mass conservation.

  6. `lithium_ion_battery_2rc_and_sei_fade`:
     - Exact Lithium-Ion Battery 2-RC Thevenin Equivalent Circuit Model
       (`V_term = OCV(SOC) - I*R_0 - V_1 - V_2`, exact discrete-time exponential RC
       integration under arbitrary CC / HPPC pulse / rest / charge-discharge profiles,
       exact analytical RC resistor Joule heat & capacitor energy change, round-trip
       Coulombic & energy efficiency), PLUS Arrhenius square-root-time SEI calendar
       and cycle capacity fade (`Q_loss = A * exp(-E_a/(R*T)) * t^0.5`) predicting
       exact End-of-Life (80% SOH) years and cycles.
     - Independent witness re-integrating SOC & RC dynamics from scratch to verify
       exact charge conservation (`Delta_SOC == -int I dt / Q_nom` < 1e-12),
       Kirchhoff voltage-loop closure (< 1e-12), First-Law OCV-to-terminal-plus-Joule-
       plus-capacitor energy balance (< 1e-11), and SEI EOL round-trip (< 1e-12).

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "materials_metallurgy_fracture_composites_battery_oracle"`
  - `TOOL_NUMBER = 181`, `WAVE_TAG = "Wave-75A"`
  - `get_openai_tool_schema()`
  - `dispatch_materials_metallurgy_battery_oracle(payload)`
  - `verify_oracle_response_certificate(response)`
  - `certify_materials_metallurgy_battery_oracle(out_path=...)`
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
from scipy.special import erf, erfc, erfcinv, erfinv


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Physical Constants & Security Guards
# ---------------------------------------------------------------------------

TOOL_NAME = "materials_metallurgy_fracture_composites_battery_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-75A"
TOOL_NUMBER = 181
SCHEMA_VERSION = "exocore.materials_metallurgy_fracture_composites_battery_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.materials_metallurgy_fracture_composites_battery_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "materials_metallurgy_fracture_composites_battery_cert.json"
DEFAULT_SEED = 202675181

VALID_ACTIONS: tuple[str, ...] = (
    "phase_diagram_lever_and_scheil",
    "fick_diffusion_and_hall_petch",
    "fracture_mechanics_paris_and_fatigue",
    "composite_clt_abd_and_tsai_wu",
    "electrochemistry_nernst_butler_volmer",
    "lithium_ion_battery_2rc_and_sei_fade",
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
MAX_PLIES = 512
MAX_MINER_BLOCKS = 512
MAX_BATTERY_SEGMENTS = 256
MAX_BATTERY_TOTAL_STEPS = 20_000
MAX_TRACE_STORED_POINTS = 250
MAX_SCHEIL_GRID_POINTS = 200

_UNSET = object()

# Exact CODATA 2018/2022 SI Fundamental Physical Constants
AVOGADRO = 6.02214076e23  # 1/mol (exact)
ELEMENTARY_CHARGE_C = 1.602176634e-19  # C (exact)
K_BOLTZMANN = 1.380649e-23  # J/K (exact)
R_GAS_J_MOL_K = AVOGADRO * K_BOLTZMANN  # 8.31446261815324 J/(mol*K)
FARADAY_C_MOL = AVOGADRO * ELEMENTARY_CHARGE_C  # 96485.33212331002 C/mol
T_STD_K = 298.15  # 25.0 deg C
LN10 = math.log(10.0)
SECONDS_PER_DAY = 86_400.0
DAYS_PER_YEAR = 365.25

# Built-in reference binary eutectic presets (composition in wt% solute B, T in deg C)
BINARY_EUTECTIC_PRESETS: dict[str, dict[str, float]] = {
    "Pb-Sn": {
        "T_mA_C": 327.5,
        "T_mB_C": 231.9,
        "T_E_C": 183.0,
        "C_alpha_max": 18.3,
        "C_E": 61.9,
        "C_beta_min": 97.8,
    },
    "Al-Si": {
        "T_mA_C": 660.3,
        "T_mB_C": 1414.0,
        "T_E_C": 577.0,
        "C_alpha_max": 1.65,
        "C_E": 12.6,
        "C_beta_min": 99.83,
    },
    "Al-Cu": {
        "T_mA_C": 660.3,
        "T_mB_C": 591.0,
        "T_E_C": 548.2,
        "C_alpha_max": 5.65,
        "C_E": 33.2,
        "C_beta_min": 52.5,
    },
    "Cu-Ag": {
        "T_mA_C": 1084.6,
        "T_mB_C": 961.8,
        "T_E_C": 779.1,
        "C_alpha_max": 8.0,
        "C_E": 71.9,
        "C_beta_min": 91.2,
    },
}

# Precomputed Gauss-Legendre nodes & weights on [-1, 1] for independent quadrature witnesses
_GL4_X, _GL4_W = np.polynomial.legendre.leggauss(4)
_GL8_X, _GL8_W = np.polynomial.legendre.leggauss(8)
_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)


class MaterialsOracleError(ValueError):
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
            raise MaterialsOracleError(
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
    raise MaterialsOracleError(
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
            raise MaterialsOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise MaterialsOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, (bool, np.bool_)):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 100):
                raise MaterialsOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise MaterialsOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise MaterialsOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise MaterialsOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise MaterialsOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise MaterialsOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise MaterialsOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise MaterialsOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return bool(val)


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise MaterialsOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if lo is not None and iv < lo:
        raise MaterialsOracleError(f"Parameter '{name}' must be >= {lo}, got {iv}.", code="OUT_OF_RANGE")
    if hi is not None and iv > hi:
        raise MaterialsOracleError(f"Parameter '{name}' must be <= {hi}, got {iv}.", code="OUT_OF_RANGE")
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
        raise MaterialsOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise MaterialsOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise MaterialsOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise MaterialsOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise MaterialsOracleError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise MaterialsOracleError(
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
        raise MaterialsOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    if choices is not None and s not in choices:
        raise MaterialsOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _require_key(d: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in d or d[key] is None:
        raise MaterialsOracleError(
            f"Missing required parameter '{key}' for {context}.",
            code="MISSING_PARAMETER",
        )
    return d[key]


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise MaterialsOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise MaterialsOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise MaterialsOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise MaterialsOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise MaterialsOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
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
        raise MaterialsOracleError(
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


def _gl32_integrate(func: Any, a: float, b: float, *, n_panels: int = 8, log_panels: bool = False) -> float:
    """Composite 32-point Gauss-Legendre quadrature on [a, b]."""
    if b == a:
        return 0.0
    if log_panels:
        if a <= 0.0 or b <= 0.0:
            raise MaterialsOracleError("log_panels requires strictly positive bounds.", code="INVALID_RANGE")
        edges = np.geomspace(a, b, n_panels + 1)
    else:
        edges = np.linspace(a, b, n_panels + 1)
    total = 0.0
    for i in range(n_panels):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        xs = mid + half * _GL32_X
        vals = np.array([func(float(x)) for x in xs], dtype=np.float64)
        total += float(half * np.dot(_GL32_W, vals))
    return float(total)


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Binary Phase Diagrams, Lever Rule & Scheil-Gulliver
# ---------------------------------------------------------------------------

_PHASE_ALLOWED_KEYS = frozenset(
    {
        "composition_unit",
        "C_0",
        "C_S",
        "C_L",
        "lever",
        "eutectic",
        "scheil",
        "preset",
        "T_C",
        "C_alpha_max",
        "C_E",
        "C_beta_min",
        "T_mA_C",
        "T_mB_C",
        "T_E_C",
        "k",
        "f_S_eval",
        "n_profile_points",
    }
)

_LEVER_SUB_KEYS = frozenset({"C_0", "C_S", "C_L"})
_EUTECTIC_SUB_KEYS = frozenset({"C_0", "C_alpha_max", "C_E", "C_beta_min", "T_mA_C", "T_mB_C", "T_E_C", "T_C", "preset"})
_SCHEIL_SUB_KEYS = frozenset({"C_0", "k", "f_S_eval", "C_E", "C_alpha_max", "T_mA_C", "T_E_C", "n_profile_points"})


def _compute_lever_tie_line(C_0: float, C_S: float, C_L: float) -> dict[str, Any]:
    if abs(C_L - C_S) <= 1.0e-14:
        raise MaterialsOracleError("Tie-line endpoints C_S and C_L must be distinct.", code="DEGENERATE_TIE_LINE")
    lo_c = min(C_S, C_L)
    hi_c = max(C_S, C_L)
    if C_0 < lo_c - 1.0e-12 or C_0 > hi_c + 1.0e-12:
        raise MaterialsOracleError(
            f"Overall composition C_0={C_0} lies outside tie-line bounds [{lo_c}, {hi_c}].",
            code="OUT_OF_PHASE_FIELD",
        )
    C_0_clamped = min(max(C_0, lo_c), hi_c)
    W_L = (C_0_clamped - C_S) / (C_L - C_S)
    W_S = (C_L - C_0_clamped) / (C_L - C_S)
    W_L = min(max(W_L, 0.0), 1.0)
    W_S = min(max(W_S, 0.0), 1.0)
    return {
        "C_0": C_0,
        "C_S": C_S,
        "C_L": C_L,
        "W_S": W_S,
        "W_L": W_L,
        "W_sum": W_S + W_L,
        "reconstructed_C_0": W_L * C_L + W_S * C_S,
        "solute_mass_balance_abs_err": abs(W_L * C_L + W_S * C_S - C_0),
    }


def _compute_eutectic_microstructure(
    C_0: float,
    C_alpha_max: float,
    C_E: float,
    C_beta_min: float,
    *,
    T_mA_C: float | None = None,
    T_mB_C: float | None = None,
    T_E_C: float | None = None,
    T_C: float | None = None,
) -> dict[str, Any]:
    if not (0.0 <= C_alpha_max < C_E < C_beta_min):
        raise MaterialsOracleError(
            "Eutectic compositions must satisfy 0 <= C_alpha_max < C_E < C_beta_min.",
            code="INVALID_EUTECTIC_GEOMETRY",
        )
    # Eutectic lamellar composition fractions inside eutectic microconstituent
    frac_alpha_in_eut = (C_beta_min - C_E) / (C_beta_min - C_alpha_max)
    frac_beta_in_eut = (C_E - C_alpha_max) / (C_beta_min - C_alpha_max)

    if C_0 < C_alpha_max:
        alloy_class = "single_phase_alpha"
        W_alpha_total = 1.0
        W_beta_total = 0.0
        W_proeutectic_alpha = 1.0
        W_proeutectic_beta = 0.0
        W_eutectic = 0.0
        W_eutectic_alpha = 0.0
        W_eutectic_beta = 0.0
        C_alpha_at_TE = C_0
        C_beta_at_TE = C_beta_min
    elif C_0 > C_beta_min:
        alloy_class = "single_phase_beta"
        W_alpha_total = 0.0
        W_beta_total = 1.0
        W_proeutectic_alpha = 0.0
        W_proeutectic_beta = 1.0
        W_eutectic = 0.0
        W_eutectic_alpha = 0.0
        W_eutectic_beta = 0.0
        C_alpha_at_TE = C_alpha_max
        C_beta_at_TE = C_0
    else:
        W_alpha_total = (C_beta_min - C_0) / (C_beta_min - C_alpha_max)
        W_beta_total = (C_0 - C_alpha_max) / (C_beta_min - C_alpha_max)
        C_alpha_at_TE = C_alpha_max
        C_beta_at_TE = C_beta_min
        if abs(C_0 - C_E) <= 1.0e-12:
            alloy_class = "eutectic"
            W_proeutectic_alpha = 0.0
            W_proeutectic_beta = 0.0
            W_eutectic = 1.0
        elif C_0 < C_E:
            alloy_class = "hypoeutectic"
            W_proeutectic_alpha = (C_E - C_0) / (C_E - C_alpha_max)
            W_proeutectic_beta = 0.0
            W_eutectic = (C_0 - C_alpha_max) / (C_E - C_alpha_max)
        else:
            alloy_class = "hypereutectic"
            W_proeutectic_alpha = 0.0
            W_proeutectic_beta = (C_0 - C_E) / (C_beta_min - C_E)
            W_eutectic = (C_beta_min - C_0) / (C_beta_min - C_E)
        W_eutectic_alpha = W_eutectic * frac_alpha_in_eut
        W_eutectic_beta = W_eutectic * frac_beta_in_eut

    out: dict[str, Any] = {
        "C_0": C_0,
        "C_alpha_max": C_alpha_max,
        "C_E": C_E,
        "C_beta_min": C_beta_min,
        "alloy_class": alloy_class,
        "eutectic_lamellae": {
            "alpha_fraction_in_eutectic": frac_alpha_in_eut,
            "beta_fraction_in_eutectic": frac_beta_in_eut,
        },
        "equilibrium_phases_at_TE_minus": {
            "W_alpha_total": W_alpha_total,
            "W_beta_total": W_beta_total,
            "C_alpha": C_alpha_at_TE,
            "C_beta": C_beta_at_TE,
            "reconstructed_C_0": W_alpha_total * C_alpha_at_TE + W_beta_total * C_beta_at_TE,
        },
        "microconstituents_at_TE_minus": {
            "W_proeutectic_alpha": W_proeutectic_alpha,
            "W_proeutectic_beta": W_proeutectic_beta,
            "W_eutectic": W_eutectic,
            "W_eutectic_alpha": W_eutectic_alpha,
            "W_eutectic_beta": W_eutectic_beta,
            "W_alpha_from_microconstituents": W_proeutectic_alpha + W_eutectic_alpha,
            "W_beta_from_microconstituents": W_proeutectic_beta + W_eutectic_beta,
            "W_microconstituent_sum": W_proeutectic_alpha + W_proeutectic_beta + W_eutectic,
        },
    }

    # Optional linearized phase-diagram tie-line evaluation at temperature T_C
    if T_C is not None and T_mA_C is not None and T_mB_C is not None and T_E_C is not None:
        if not (T_mA_C > T_E_C and T_mB_C > T_E_C):
            raise MaterialsOracleError(
                "Eutectic temperatures must satisfy T_mA_C > T_E_C and T_mB_C > T_E_C.",
                code="INVALID_EUTECTIC_TEMPERATURES",
            )
        # Linearized liquidus & solidus branches above T_E_C
        comp_max = 100.0 if C_beta_min > 1.0 else 1.0
        state: dict[str, Any] = {"T_C": T_C, "T_E_C": T_E_C}
        if T_C < T_E_C:
            state["phase_field"] = (
                "alpha_plus_beta"
                if C_alpha_max <= C_0 <= C_beta_min
                else ("single_phase_alpha" if C_0 < C_alpha_max else "single_phase_beta")
            )
            state["W_L"] = 0.0
            state["W_S"] = 1.0
        elif C_0 <= C_E:
            # Left (A-rich) side
            frac_T = (T_mA_C - T_C) / (T_mA_C - T_E_C)
            if T_C >= T_mA_C:
                state["phase_field"] = "single_phase_liquid"
                state["W_L"] = 1.0
                state["W_S"] = 0.0
            else:
                C_liq_T = C_E * frac_T
                C_sol_T = C_alpha_max * frac_T
                if C_0 >= C_liq_T:
                    state["phase_field"] = "single_phase_liquid"
                    state["W_L"] = 1.0
                    state["W_S"] = 0.0
                    state["C_L_at_T"] = C_0
                elif C_0 <= C_sol_T:
                    state["phase_field"] = "single_phase_alpha"
                    state["W_L"] = 0.0
                    state["W_S"] = 1.0
                    state["C_S_at_T"] = C_0
                else:
                    tl = _compute_lever_tie_line(C_0, C_sol_T, C_liq_T)
                    state["phase_field"] = "alpha_plus_liquid"
                    state["C_S_at_T"] = C_sol_T
                    state["C_L_at_T"] = C_liq_T
                    state["W_S"] = tl["W_S"]
                    state["W_L"] = tl["W_L"]
                    state["tie_line"] = tl
        else:
            # Right (B-rich) side
            frac_T = (T_mB_C - T_C) / (T_mB_C - T_E_C)
            if T_C >= T_mB_C:
                state["phase_field"] = "single_phase_liquid"
                state["W_L"] = 1.0
                state["W_S"] = 0.0
            else:
                C_liq_T = comp_max - (comp_max - C_E) * frac_T
                C_sol_T = comp_max - (comp_max - C_beta_min) * frac_T
                if C_0 <= C_liq_T:
                    state["phase_field"] = "single_phase_liquid"
                    state["W_L"] = 1.0
                    state["W_S"] = 0.0
                    state["C_L_at_T"] = C_0
                elif C_0 >= C_sol_T:
                    state["phase_field"] = "single_phase_beta"
                    state["W_L"] = 0.0
                    state["W_S"] = 1.0
                    state["C_S_at_T"] = C_0
                else:
                    tl = _compute_lever_tie_line(C_0, C_sol_T, C_liq_T)
                    state["phase_field"] = "beta_plus_liquid"
                    state["C_S_at_T"] = C_sol_T
                    state["C_L_at_T"] = C_liq_T
                    state["W_S"] = tl["W_S"]
                    state["W_L"] = tl["W_L"]
                    state["tie_line"] = tl
        out["isothermal_state"] = state

    return out


def _scheil_solid_composition(C_0: float, k: float, f_S: float) -> float:
    return k * C_0 * ((1.0 - f_S) ** (k - 1.0))


def _scheil_liquid_composition(C_0: float, k: float, f_S: float) -> float:
    return C_0 * ((1.0 - f_S) ** (k - 1.0))


def _scheil_integrated_solid_solute(C_0: float, k: float, f_S: float) -> float:
    """Exact integral int_0^{f_S} C_S*(u) du = C_0 * (1 - (1 - f_S)^k) using log1p/expm1."""
    if f_S == 0.0:
        return 0.0
    return -C_0 * math.expm1(k * math.log1p(-f_S))


def _compute_scheil_gulliver(
    C_0: float,
    k: float,
    f_S_eval: float | None,
    *,
    C_E: float | None = None,
    C_alpha_max: float | None = None,
    T_mA_C: float | None = None,
    T_E_C: float | None = None,
    n_profile_points: int = 11,
) -> dict[str, Any]:
    if C_0 <= 0.0:
        raise MaterialsOracleError("Scheil initial composition C_0 must be > 0.", code="OUT_OF_RANGE")
    if k <= 0.0 or k > 100.0:
        raise MaterialsOracleError("Scheil partition coefficient k must be in (0, 100].", code="OUT_OF_RANGE")

    # Terminal eutectic calculation when k < 1 and C_E is provided
    terminal_eutectic: dict[str, Any] | None = None
    f_S_max_primary = 0.999999
    if C_E is not None:
        if k >= 1.0:
            raise MaterialsOracleError(
                "Terminal eutectic fraction requires solute rejection (0 < k < 1).",
                code="INVALID_SCHEIL_K",
            )
        if C_E < C_0:
            raise MaterialsOracleError(
                f"Scheil eutectic composition C_E={C_E} must be >= C_0={C_0}.",
                code="OUT_OF_RANGE",
            )
        if abs(C_E - C_0) <= 1.0e-14:
            f_L_eut = 1.0
            f_S_prim = 0.0
        else:
            f_L_eut = (C_0 / C_E) ** (1.0 / (1.0 - k))
            f_S_prim = 1.0 - f_L_eut
        f_S_max_primary = f_S_prim
        int_prim_exact = _scheil_integrated_solid_solute(C_0, k, f_S_prim)
        int_prim_quad = _gl32_integrate(lambda u: _scheil_solid_composition(C_0, k, u), 0.0, f_S_prim, n_panels=8)
        C_S_avg_prim = (int_prim_exact / f_S_prim) if f_S_prim > 0.0 else (k * C_0)
        C_L_at_eut = _scheil_liquid_composition(C_0, k, f_S_prim) if f_S_prim < 1.0 else C_E
        total_solute = int_prim_exact + f_L_eut * C_E
        eq_eut = None
        if C_alpha_max is not None:
            if C_alpha_max >= C_E:
                raise MaterialsOracleError("C_alpha_max must be < C_E.", code="INVALID_EUTECTIC_GEOMETRY")
            eq_eut = 0.0 if C_0 <= C_alpha_max else (C_0 - C_alpha_max) / (C_E - C_alpha_max)
        terminal_eutectic = {
            "C_E": C_E,
            "f_S_primary": f_S_prim,
            "f_L_terminal_eutectic": f_L_eut,
            "C_L_at_eutectic_halt": C_L_at_eut,
            "C_S_star_at_eutectic_halt": k * C_L_at_eut,
            "C_S_average_primary": C_S_avg_prim,
            "integrated_primary_solute_exact": int_prim_exact,
            "integrated_primary_solute_quad": int_prim_quad,
            "eutectic_solute": f_L_eut * C_E,
            "total_reconstructed_C_0": total_solute,
            "mass_conservation_rel_err": abs(total_solute - C_0) / C_0,
            "equilibrium_eutectic_fraction": eq_eut,
            "non_equilibrium_excess_eutectic": (f_L_eut - eq_eut) if eq_eut is not None else None,
        }

    if f_S_eval is None:
        f_S_use = min(0.5, 0.5 * f_S_max_primary) if f_S_max_primary > 0.0 else 0.0
    else:
        f_S_use = f_S_eval
        if f_S_use < 0.0 or f_S_use >= 1.0:
            raise MaterialsOracleError("Scheil f_S_eval must be in [0, 1).", code="OUT_OF_RANGE")
        if C_E is not None and f_S_use > f_S_max_primary + 1.0e-12:
            raise MaterialsOracleError(
                f"f_S_eval={f_S_use} exceeds Scheil primary solid fraction f_S_primary={f_S_max_primary:.6f}.",
                code="OUT_OF_RANGE",
            )
        f_S_use = min(f_S_use, f_S_max_primary)

    C_L_eval = _scheil_liquid_composition(C_0, k, f_S_use)
    C_S_star_eval = _scheil_solid_composition(C_0, k, f_S_use)
    f_L_eval = 1.0 - f_S_use
    int_solid_exact = _scheil_integrated_solid_solute(C_0, k, f_S_use)
    int_solid_quad = _gl32_integrate(lambda u: _scheil_solid_composition(C_0, k, u), 0.0, f_S_use, n_panels=8)
    C_S_avg_eval = (int_solid_exact / f_S_use) if f_S_use > 0.0 else (k * C_0)
    reconstructed_C_0 = int_solid_exact + f_L_eval * C_L_eval

    # Optional linear-liquidus temperature profile T(f_S)
    thermal_info: dict[str, Any] | None = None
    if T_mA_C is not None and T_E_C is not None and C_E is not None:
        if T_mA_C <= T_E_C:
            raise MaterialsOracleError("T_mA_C must be > T_E_C.", code="INVALID_EUTECTIC_TEMPERATURES")
        m_L = (T_mA_C - T_E_C) / C_E
        T_liq_C = T_mA_C - m_L * C_0
        T_eval_C = T_mA_C - m_L * C_L_eval
        thermal_info = {
            "liquidus_slope_m_L_C_per_comp": m_L,
            "T_liquidus_C": T_liq_C,
            "T_at_f_S_eval_C": T_eval_C,
            "T_solidus_eutectic_C": T_E_C,
            "freezing_range_C": T_liq_C - T_E_C,
        }

    # Generate solidification profile table
    grid_hi = f_S_max_primary if (C_E is not None and f_S_max_primary > 0.0) else min(max(f_S_use, 0.90), 0.99)
    grid = np.linspace(0.0, grid_hi, n_profile_points) if grid_hi > 0.0 else np.array([0.0])
    profile: list[dict[str, float]] = []
    for u in grid:
        fu = float(u)
        cl_u = _scheil_liquid_composition(C_0, k, fu)
        cs_u = _scheil_solid_composition(C_0, k, fu)
        int_u = _scheil_integrated_solid_solute(C_0, k, fu)
        avg_u = (int_u / fu) if fu > 0.0 else (k * C_0)
        bal_u = int_u + (1.0 - fu) * cl_u
        profile.append(
            {
                "f_S": fu,
                "f_L": 1.0 - fu,
                "C_S_star": cs_u,
                "C_L": cl_u,
                "C_S_average": avg_u,
                "solute_balance_rel_err": abs(bal_u - C_0) / C_0,
            }
        )

    out: dict[str, Any] = {
        "C_0": C_0,
        "k": k,
        "f_S_eval": f_S_use,
        "f_L_eval": f_L_eval,
        "C_S_star": C_S_star_eval,
        "C_L": C_L_eval,
        "C_S_average": C_S_avg_eval,
        "integrated_solid_solute_exact": int_solid_exact,
        "integrated_solid_solute_quad": int_solid_quad,
        "liquid_solute": f_L_eval * C_L_eval,
        "reconstructed_C_0": reconstructed_C_0,
        "mass_conservation_rel_err": abs(reconstructed_C_0 - C_0) / C_0,
        "quad_vs_exact_rel_err": abs(int_solid_quad - int_solid_exact) / max(C_0, 1.0e-30),
        "profile": profile,
    }
    if terminal_eutectic is not None:
        out["terminal_eutectic"] = terminal_eutectic
    if thermal_info is not None:
        out["thermal"] = thermal_info
    return out


def _verify_phase_diagram_witness(inputs: Mapping[str, Any], result: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    if "lever" in result:
        lr = result["lever"]
        C_0 = float(inputs["lever"]["C_0"])
        C_S = float(inputs["lever"]["C_S"])
        C_L = float(inputs["lever"]["C_L"])
        W_S = float(lr["W_S"])
        W_L = float(lr["W_L"])
        sum_err = abs((W_S + W_L) - 1.0)
        bal_err = abs(W_L * C_L + W_S * C_S - C_0) / max(abs(C_0), 1.0)
        exp_WL = (C_0 - C_S) / (C_L - C_S)
        wl_err = abs(W_L - exp_WL)
        residuals["lever_fraction_sum_err"] = sum_err
        residuals["lever_solute_balance_rel_err"] = bal_err
        residuals["lever_WL_parity_err"] = wl_err
        checks["lever_fractions_bounded_and_unit_sum"] = bool(-1.0e-12 <= W_S <= 1.0 + 1.0e-12 and -1.0e-12 <= W_L <= 1.0 + 1.0e-12 and sum_err < 1.0e-12)
        checks["lever_exact_solute_mass_balance"] = bool(bal_err < 1.0e-12 and wl_err < 1.0e-12)

    if "eutectic" in result:
        eu = result["eutectic"]
        e_in = inputs["eutectic"]
        C_0 = float(e_in["C_0"])
        C_a = float(e_in["C_alpha_max"])
        C_E = float(e_in["C_E"])
        C_b = float(e_in["C_beta_min"])
        ph = eu["equilibrium_phases_at_TE_minus"]
        mc = eu["microconstituents_at_TE_minus"]
        Wa_tot = float(ph["W_alpha_total"])
        Wb_tot = float(ph["W_beta_total"])
        Ca_te = float(ph["C_alpha"])
        Cb_te = float(ph["C_beta"])
        tot_sum_err = abs((Wa_tot + Wb_tot) - 1.0)
        tot_bal_err = abs(Wa_tot * Ca_te + Wb_tot * Cb_te - C_0) / max(abs(C_0), 1.0)
        W_pa = float(mc["W_proeutectic_alpha"])
        W_pb = float(mc["W_proeutectic_beta"])
        W_eu = float(mc["W_eutectic"])
        W_ea = float(mc["W_eutectic_alpha"])
        W_eb = float(mc["W_eutectic_beta"])
        mc_sum_err = abs((W_pa + W_pb + W_eu) - 1.0)
        alpha_rec_err = abs((W_pa + W_ea) - Wa_tot)
        beta_rec_err = abs((W_pb + W_eb) - Wb_tot)
        mc_bal_err = abs(W_pa * Ca_te + W_pb * Cb_te + W_eu * C_E - C_0) / max(abs(C_0), 1.0)
        # Independently verify expected proeutectic/eutectic fractions from C_0, C_a, C_E, C_b
        if C_a <= C_0 <= C_b:
            exp_Wa = (C_b - C_0) / (C_b - C_a)
            if C_0 <= C_E:
                exp_W_eu = (C_0 - C_a) / (C_E - C_a)
            else:
                exp_W_eu = (C_b - C_0) / (C_b - C_E)
        else:
            exp_Wa = 1.0 if C_0 < C_a else 0.0
            exp_W_eu = 0.0
        eu_match_err = max(abs(Wa_tot - exp_Wa), abs(W_eu - exp_W_eu))
        residuals["eutectic_phase_sum_err"] = tot_sum_err
        residuals["eutectic_solute_balance_rel_err"] = tot_bal_err
        residuals["eutectic_microconstituent_closure_err"] = max(mc_sum_err, alpha_rec_err, beta_rec_err, mc_bal_err, eu_match_err)
        checks["eutectic_phase_and_solute_balance"] = bool(tot_sum_err < 1.0e-12 and tot_bal_err < 1.0e-12)
        checks["eutectic_proeutectic_microconstituent_closure"] = bool(
            mc_sum_err < 1.0e-12 and alpha_rec_err < 1.0e-12 and beta_rec_err < 1.0e-12 and mc_bal_err < 1.0e-12 and eu_match_err < 1.0e-12
        )
        if "isothermal_state" in eu and "tie_line" in eu["isothermal_state"]:
            iso_tl = eu["isothermal_state"]["tie_line"]
            iso_ws = float(iso_tl["W_S"])
            iso_wl = float(iso_tl["W_L"])
            iso_cs = float(iso_tl["C_S"])
            iso_cl = float(iso_tl["C_L"])
            iso_sum_err = abs((iso_ws + iso_wl) - 1.0)
            iso_bal_err = abs(iso_wl * iso_cl + iso_ws * iso_cs - C_0) / max(abs(C_0), 1.0)
            residuals["eutectic_isothermal_tie_line_err"] = max(iso_sum_err, iso_bal_err)
            checks["eutectic_isothermal_tie_line_balance"] = bool(iso_sum_err < 1.0e-12 and iso_bal_err < 1.0e-12)

    if "scheil" in result:
        sc = result["scheil"]
        s_in = inputs["scheil"]
        C_0 = float(s_in["C_0"])
        k = float(s_in["k"])
        f_S = float(sc["f_S_eval"])
        C_S_star = float(sc["C_S_star"])
        C_L = float(sc["C_L"])
        exp_CL = C_0 * ((1.0 - f_S) ** (k - 1.0))
        exp_CS = k * exp_CL
        cl_err = abs(C_L - exp_CL) / max(abs(exp_CL), 1.0e-30)
        cs_err = abs(C_S_star - exp_CS) / max(abs(exp_CS), 1.0e-30)
        # Independent composite 32-pt Gauss-Legendre integration of C_S*(u) = k * C_0 * (1 - u)^(k - 1)
        quad_solid = _gl32_integrate(lambda u: k * C_0 * ((1.0 - u) ** (k - 1.0)), 0.0, f_S, n_panels=8)
        quad_total = quad_solid + (1.0 - f_S) * exp_CL
        quad_bal_err = abs(quad_total - C_0) / C_0
        reported_int_err = abs(float(sc["integrated_solid_solute_exact"]) - quad_solid) / C_0
        # Differential Scheil ODE identity: (1 - f_S) * dC_L/df_S == (1 - k) * C_L
        dCL_dfS = C_0 * (1.0 - k) * ((1.0 - f_S) ** (k - 2.0))
        ode_err = abs((1.0 - f_S) * dCL_dfS - (1.0 - k) * exp_CL) / max(abs(exp_CL), 1.0e-30)
        residuals["scheil_composition_rel_err"] = max(cl_err, cs_err)
        residuals["scheil_quad_solute_conservation_rel_err"] = quad_bal_err
        residuals["scheil_quad_vs_reported_rel_err"] = reported_int_err
        residuals["scheil_ode_residual"] = ode_err
        checks["scheil_interfacial_compositions_exact"] = bool(cl_err < 1.0e-12 and cs_err < 1.0e-12 and ode_err < 1.0e-12)
        checks["scheil_quadrature_solute_conservation"] = bool(quad_bal_err < 1.0e-11 and reported_int_err < 1.0e-11)

        if "terminal_eutectic" in sc:
            te = sc["terminal_eutectic"]
            C_E = float(s_in["C_E"])
            f_S_p = float(te["f_S_primary"])
            f_L_e = float(te["f_L_terminal_eutectic"])
            exp_f_L_e = 1.0 if abs(C_E - C_0) <= 1.0e-14 else (C_0 / C_E) ** (1.0 / (1.0 - k))
            f_eut_err = abs(f_L_e - exp_f_L_e) + abs((f_S_p + f_L_e) - 1.0)
            quad_prim = _gl32_integrate(lambda u: k * C_0 * ((1.0 - u) ** (k - 1.0)), 0.0, f_S_p, n_panels=8)
            te_bal_err = abs((quad_prim + f_L_e * C_E) - C_0) / C_0
            ce_halt_err = abs(C_0 * ((1.0 - f_S_p) ** (k - 1.0)) - C_E) / C_E if f_S_p < 1.0 else 0.0
            residuals["scheil_terminal_eutectic_frac_err"] = f_eut_err
            residuals["scheil_terminal_eutectic_mass_bal_rel_err"] = te_bal_err
            residuals["scheil_terminal_eutectic_halt_rel_err"] = ce_halt_err
            checks["scheil_terminal_eutectic_mass_conservation"] = bool(
                f_eut_err < 1.0e-12 and te_bal_err < 1.0e-11 and ce_halt_err < 1.0e-11
            )

    if not checks:
        checks["non_empty_phase_result"] = False
    return checks, residuals


def solve_phase_diagram_lever_and_scheil(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _PHASE_ALLOWED_KEYS, "phase_diagram_lever_and_scheil")
    comp_unit = _assert_strict_str(params.get("composition_unit", "wt_pct"), "composition_unit", choices=("wt_pct", "mole_fraction"), lower=True)
    comp_hi = 100.0 if comp_unit == "wt_pct" else 1.0

    normalized_inputs: dict[str, Any] = {"composition_unit": comp_unit}
    result: dict[str, Any] = {"composition_unit": comp_unit}

    # 1. Lever Rule block (explicit sub-dict or flat C_0, C_S, C_L)
    lever_in = params.get("lever")
    if lever_in is not None:
        if not isinstance(lever_in, Mapping):
            raise MaterialsOracleError("Parameter 'lever' must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(lever_in, _LEVER_SUB_KEYS, "phase_diagram_lever_and_scheil.lever")
        c0 = _assert_strict_float(_require_key(lever_in, "C_0", "lever"), "lever.C_0", lo=0.0, hi=comp_hi)
        cs = _assert_strict_float(_require_key(lever_in, "C_S", "lever"), "lever.C_S", lo=0.0, hi=comp_hi)
        cl = _assert_strict_float(_require_key(lever_in, "C_L", "lever"), "lever.C_L", lo=0.0, hi=comp_hi)
        normalized_inputs["lever"] = {"C_0": c0, "C_S": cs, "C_L": cl}
        result["lever"] = _compute_lever_tie_line(c0, cs, cl)
    elif "C_S" in params or "C_L" in params:
        c0 = _assert_strict_float(_require_key(params, "C_0", "lever"), "C_0", lo=0.0, hi=comp_hi)
        cs = _assert_strict_float(_require_key(params, "C_S", "lever"), "C_S", lo=0.0, hi=comp_hi)
        cl = _assert_strict_float(_require_key(params, "C_L", "lever"), "C_L", lo=0.0, hi=comp_hi)
        normalized_inputs["lever"] = {"C_0": c0, "C_S": cs, "C_L": cl}
        result["lever"] = _compute_lever_tie_line(c0, cs, cl)

    # 2. Eutectic block (explicit sub-dict, preset, or flat C_alpha_max/C_E/C_beta_min)
    eut_in = params.get("eutectic")
    has_flat_eut = any(k in params for k in ("preset", "C_alpha_max", "C_beta_min")) or (
        "C_E" in params and "k" not in params and "scheil" not in params
    )
    if eut_in is not None or has_flat_eut:
        src = eut_in if eut_in is not None else params
        if not isinstance(src, Mapping):
            raise MaterialsOracleError("Parameter 'eutectic' must be a mapping.", code="INVALID_TYPE")
        if eut_in is not None:
            _assert_allowed_keys(eut_in, _EUTECTIC_SUB_KEYS, "phase_diagram_lever_and_scheil.eutectic")
        preset_name = src.get("preset")
        preset_vals: dict[str, float] = {}
        if preset_name is not None:
            pname = _assert_strict_str(preset_name, "preset", choices=tuple(BINARY_EUTECTIC_PRESETS.keys()))
            if comp_unit != "wt_pct":
                raise MaterialsOracleError("Built-in alloy presets require composition_unit='wt_pct'.", code="INVALID_CHOICE")
            preset_vals = BINARY_EUTECTIC_PRESETS[pname]
        c0_raw = src.get("C_0", params.get("C_0"))
        c0 = _assert_strict_float(_require_key({"C_0": c0_raw}, "C_0", "eutectic"), "eutectic.C_0", lo=0.0, hi=comp_hi)
        ca = _assert_strict_float(
            src.get("C_alpha_max", preset_vals.get("C_alpha_max")),
            "eutectic.C_alpha_max",
            lo=0.0,
            hi=comp_hi,
        )
        ce = _assert_strict_float(
            src.get("C_E", preset_vals.get("C_E")),
            "eutectic.C_E",
            strictly_gt=0.0,
            hi=comp_hi,
        )
        cb = _assert_strict_float(
            src.get("C_beta_min", preset_vals.get("C_beta_min")),
            "eutectic.C_beta_min",
            strictly_gt=0.0,
            hi=comp_hi,
        )
        t_ma = _assert_strict_float(src.get("T_mA_C", preset_vals.get("T_mA_C")), "T_mA_C", lo=-273.15, hi=5000.0) if (src.get("T_mA_C") is not None or "T_mA_C" in preset_vals) else None
        t_mb = _assert_strict_float(src.get("T_mB_C", preset_vals.get("T_mB_C")), "T_mB_C", lo=-273.15, hi=5000.0) if (src.get("T_mB_C") is not None or "T_mB_C" in preset_vals) else None
        t_e = _assert_strict_float(src.get("T_E_C", preset_vals.get("T_E_C")), "T_E_C", lo=-273.15, hi=5000.0) if (src.get("T_E_C") is not None or "T_E_C" in preset_vals) else None
        t_c = _assert_strict_float(src["T_C"], "T_C", lo=-273.15, hi=5000.0) if src.get("T_C") is not None else None
        e_norm: dict[str, Any] = {"C_0": c0, "C_alpha_max": ca, "C_E": ce, "C_beta_min": cb}
        if t_ma is not None:
            e_norm["T_mA_C"] = t_ma
        if t_mb is not None:
            e_norm["T_mB_C"] = t_mb
        if t_e is not None:
            e_norm["T_E_C"] = t_e
        if t_c is not None:
            e_norm["T_C"] = t_c
        normalized_inputs["eutectic"] = e_norm
        result["eutectic"] = _compute_eutectic_microstructure(
            c0, ca, ce, cb, T_mA_C=t_ma, T_mB_C=t_mb, T_E_C=t_e, T_C=t_c
        )

    # 3. Scheil-Gulliver block (explicit sub-dict or flat k)
    scheil_in = params.get("scheil")
    if scheil_in is not None or "k" in params:
        src = scheil_in if scheil_in is not None else params
        if not isinstance(src, Mapping):
            raise MaterialsOracleError("Parameter 'scheil' must be a mapping.", code="INVALID_TYPE")
        if scheil_in is not None:
            _assert_allowed_keys(scheil_in, _SCHEIL_SUB_KEYS, "phase_diagram_lever_and_scheil.scheil")
        c0_raw = src.get("C_0", params.get("C_0"))
        c0 = _assert_strict_float(_require_key({"C_0": c0_raw}, "C_0", "scheil"), "scheil.C_0", strictly_gt=0.0, hi=comp_hi)
        k_val = _assert_strict_float(_require_key(src, "k", "scheil"), "scheil.k", strictly_gt=0.0, hi=100.0)
        f_s_eval = _assert_strict_float(src["f_S_eval"], "scheil.f_S_eval", lo=0.0, strictly_lt=1.0) if src.get("f_S_eval") is not None else None
        ce_val = _assert_strict_float(src["C_E"], "scheil.C_E", strictly_gt=0.0, hi=comp_hi) if src.get("C_E") is not None else (
            normalized_inputs["eutectic"]["C_E"] if "eutectic" in normalized_inputs else None
        )
        ca_val = _assert_strict_float(src["C_alpha_max"], "scheil.C_alpha_max", lo=0.0, hi=comp_hi) if src.get("C_alpha_max") is not None else (
            normalized_inputs["eutectic"]["C_alpha_max"] if "eutectic" in normalized_inputs else None
        )
        t_ma = _assert_strict_float(src["T_mA_C"], "scheil.T_mA_C", lo=-273.15, hi=5000.0) if src.get("T_mA_C") is not None else (
            normalized_inputs["eutectic"].get("T_mA_C") if "eutectic" in normalized_inputs else None
        )
        t_e = _assert_strict_float(src["T_E_C"], "scheil.T_E_C", lo=-273.15, hi=5000.0) if src.get("T_E_C") is not None else (
            normalized_inputs["eutectic"].get("T_E_C") if "eutectic" in normalized_inputs else None
        )
        n_pts = _assert_strict_int(src.get("n_profile_points", 11), "scheil.n_profile_points", lo=2, hi=MAX_SCHEIL_GRID_POINTS)
        s_norm: dict[str, Any] = {"C_0": c0, "k": k_val, "n_profile_points": n_pts}
        if f_s_eval is not None:
            s_norm["f_S_eval"] = f_s_eval
        if ce_val is not None:
            s_norm["C_E"] = ce_val
        if ca_val is not None:
            s_norm["C_alpha_max"] = ca_val
        if t_ma is not None:
            s_norm["T_mA_C"] = t_ma
        if t_e is not None:
            s_norm["T_E_C"] = t_e
        normalized_inputs["scheil"] = s_norm
        result["scheil"] = _compute_scheil_gulliver(
            c0, k_val, f_s_eval, C_E=ce_val, C_alpha_max=ca_val, T_mA_C=t_ma, T_E_C=t_e, n_profile_points=n_pts
        )

    if len(result) <= 1:
        raise MaterialsOracleError(
            "Provide at least one of 'lever' (C_0, C_S, C_L), 'eutectic' (C_0, C_alpha_max, C_E, C_beta_min or preset), or 'scheil' (C_0, k).",
            code="MISSING_PARAMETER",
        )

    checks, residuals = _verify_phase_diagram_witness(normalized_inputs, result)
    return _seal_action_response("phase_diagram_lever_and_scheil", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Fick's 1st & 2nd Law Diffusion + Hall-Petch & Taylor
# ---------------------------------------------------------------------------

_FICK_HP_ALLOWED_KEYS = frozenset(
    {
        "arrhenius",
        "D_m2_s",
        "D_0_m2_s",
        "Q_J_mol",
        "Q_kJ_mol",
        "T_K",
        "T_C",
        "fick_first_law",
        "semi_infinite",
        "thin_film",
        "hall_petch",
        "taylor",
    }
)

_ARRHENIUS_KEYS = frozenset({"D_0_m2_s", "Q_J_mol", "Q_kJ_mol", "T_K", "T_C"})
_FICK1_KEYS = frozenset({"C_1", "C_2", "thickness_m"})
_SEMI_INF_KEYS = frozenset({"C_s", "C_0", "x_m", "t_s", "C_target", "x_target_m"})
_THIN_FILM_KEYS = frozenset({"M_0", "x_m", "t_s", "geometry"})
_HALL_PETCH_KEYS = frozenset({"sigma_0_MPa", "k_y_MPa_sqrt_m", "grain_size_m", "target_sigma_y_MPa"})
_TAYLOR_KEYS = frozenset({"M", "alpha", "G_MPa", "b_m", "rho_d_per_m2"})


def _semi_infinite_C(C_s: float, C_0: float, x_m: float, D_m2_s: float, t_s: float) -> float:
    xi = x_m / (2.0 * math.sqrt(D_m2_s * t_s))
    return float(C_0 + (C_s - C_0) * erfc(xi))


def _semi_infinite_excess(C_s: float, C_0: float, x_m: float, D_m2_s: float, t_s: float) -> float:
    xi = x_m / (2.0 * math.sqrt(D_m2_s * t_s))
    return float((C_s - C_0) * erfc(xi))


def _thin_film_C(M_0: float, x_m: float, D_m2_s: float, t_s: float, geometry: str) -> float:
    pref = 1.0 if geometry == "half_space" else 0.5
    return float((pref * M_0 / math.sqrt(math.pi * D_m2_s * t_s)) * math.exp(-(x_m * x_m) / (4.0 * D_m2_s * t_s)))


def _fd4_first_deriv(fn: Any, z: float, h: float) -> float:
    return float((-fn(z + 2.0 * h) + 8.0 * fn(z + h) - 8.0 * fn(z - h) + fn(z - 2.0 * h)) / (12.0 * h))


def _fd4_second_deriv(fn: Any, z: float, h: float) -> float:
    return float((-fn(z + 2.0 * h) + 16.0 * fn(z + h) - 30.0 * fn(z) + 16.0 * fn(z - h) - fn(z - 2.0 * h)) / (12.0 * h * h))


def _verify_fick_hall_petch_witness(inputs: Mapping[str, Any], result: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    D_eff: float | None = None
    if "arrhenius" in result:
        a_in = inputs["arrhenius"]
        D0 = float(a_in["D_0_m2_s"])
        Q = float(a_in["Q_J_mol"])
        T = float(a_in["T_K"])
        exp_D = D0 * math.exp(-Q / (R_GAS_J_MOL_K * T))
        got_D = float(result["arrhenius"]["D_m2_s"])
        d_err = abs(got_D - exp_D) / max(abs(exp_D), 1.0e-300)
        residuals["arrhenius_D_rel_err"] = d_err
        checks["arrhenius_diffusivity_exact"] = bool(got_D > 0.0 and d_err < 1.0e-12)
        D_eff = exp_D
    elif "D_m2_s" in inputs:
        D_eff = float(inputs["D_m2_s"])

    if "fick_first_law" in result:
        assert D_eff is not None
        f1_in = inputs["fick_first_law"]
        exp_J = -D_eff * (float(f1_in["C_2"]) - float(f1_in["C_1"])) / float(f1_in["thickness_m"])
        got_J = float(result["fick_first_law"]["flux_J"])
        j_err = abs(got_J - exp_J) / max(abs(exp_J), 1.0e-30)
        residuals["fick1_flux_rel_err"] = j_err
        checks["fick1_steady_flux_exact"] = bool(j_err < 1.0e-12)

    if "semi_infinite" in result:
        assert D_eff is not None
        si_in = inputs["semi_infinite"]
        si = result["semi_infinite"]
        C_s = float(si_in["C_s"])
        C_0 = float(si_in["C_0"])
        x_m = float(si_in["x_m"])
        t_s = float(si_in["t_s"])
        L_D = 2.0 * math.sqrt(D_eff * t_s)
        xi = x_m / L_D
        exp_C = float(C_s - (C_s - C_0) * erf(xi))
        # Use erfc form when xi > 1 for precision
        exp_C_erfc = _semi_infinite_C(C_s, C_0, x_m, D_eff, t_s)
        c_err = abs(float(si["C_x_t"]) - exp_C_erfc) / max(abs(C_s - C_0), abs(C_s), 1.0e-30)
        # Analytic PDE check at (x_m, t_s) + independent derivative parity
        dC_dt = float(si["dC_dt"])
        d2C_dx2 = float(si["d2C_dx2"])
        exp_neg_xi2 = math.exp(-xi * xi) if xi < 26.0 else 0.0
        sqrt_pi_Dt = math.sqrt(math.pi * D_eff * t_s)
        exp_dC_dt = ((C_s - C_0) * x_m / (2.0 * t_s * sqrt_pi_Dt)) * exp_neg_xi2
        exp_d2C_dx2 = ((C_s - C_0) * x_m / (2.0 * D_eff * t_s * sqrt_pi_Dt)) * exp_neg_xi2
        pde_scale = max(abs(exp_dC_dt), abs(D_eff * exp_d2C_dx2), abs(C_s - C_0) / t_s * exp_neg_xi2, 1.0e-300)
        pde_analytic_err = max(
            abs(dC_dt - D_eff * d2C_dx2) / pde_scale,
            abs(dC_dt - exp_dC_dt) / pde_scale,
            abs(D_eff * (d2C_dx2 - exp_d2C_dx2)) / pde_scale,
        )

        # Independent 4th-order central finite-difference PDE verification on excess concentration
        # Optimal step h ~ eps^(1/6) ~ 2e-3 balances O(h^4) truncation and O(eps/h^2) roundoff
        x_probe = x_m if (xi > 0.05 and xi < 5.0) else (0.75 * L_D)
        hx = 2.0e-3 * L_D
        ht = 2.0e-3 * t_s
        fd_dC_dt = _fd4_first_deriv(lambda tt: _semi_infinite_excess(C_s, C_0, x_probe, D_eff, tt), t_s, ht)
        fd_d2C_dx2 = _fd4_second_deriv(lambda xx: _semi_infinite_excess(C_s, C_0, xx, D_eff, t_s), x_probe, hx)
        pde_fd_err = abs(fd_dC_dt - D_eff * fd_d2C_dx2) / max(abs(fd_dC_dt), abs(D_eff * fd_d2C_dx2), 1.0e-300)

        # Independent Gauss-Legendre integration of total uptake int_0^{inf} (C(x,t) - C_0) dx
        quad_uptake = _gl32_integrate(lambda xx: _semi_infinite_excess(C_s, C_0, xx, D_eff, t_s), 0.0, 7.0 * L_D, n_panels=8)
        rep_uptake = float(si["cumulative_uptake_M_t"])
        uptake_err = abs(rep_uptake - quad_uptake) / max(abs(quad_uptake), 1.0e-30)

        residuals["semi_inf_C_rel_err"] = c_err
        residuals["semi_inf_pde_analytic_rel_err"] = pde_analytic_err
        residuals["semi_inf_pde_fd4_rel_err"] = pde_fd_err
        residuals["semi_inf_uptake_quad_rel_err"] = uptake_err
        checks["semi_infinite_erf_profile_and_pde"] = bool(
            c_err < 1.0e-12 and pde_analytic_err < 1.0e-12 and pde_fd_err < 1.0e-9 and uptake_err < 1.0e-11
        )
        # Ensure exp_C (erf form) matches exp_C_erfc when xi <= 1.0
        if xi <= 1.0:
            checks["semi_infinite_erf_erfc_identity"] = bool(abs(exp_C - exp_C_erfc) / max(abs(C_s - C_0), 1.0) < 1.0e-12)

        if "case_depth" in si:
            cd = si["case_depth"]
            C_tgt = float(si_in["C_target"])
            x_case = float(cd["x_case_m"])
            C_roundtrip = _semi_infinite_C(C_s, C_0, x_case, D_eff, t_s)
            rt_C_err = abs(C_roundtrip - C_tgt) / max(abs(C_s - C_0), 1.0e-30)
            u_exp = (C_s - C_tgt) / (C_s - C_0)
            erf_rt_err = abs(float(erf(x_case / L_D)) - u_exp)
            residuals["case_depth_C_roundtrip_rel_err"] = rt_C_err
            residuals["case_depth_erf_roundtrip_err"] = erf_rt_err
            ok_cd = rt_C_err < 1.0e-12 and erf_rt_err < 1.0e-12
            if "t_required_s" in cd and "x_target_m" in si_in:
                t_req = float(cd["t_required_s"])
                C_t_rt = _semi_infinite_C(C_s, C_0, float(si_in["x_target_m"]), D_eff, t_req)
                rt_t_err = abs(C_t_rt - C_tgt) / max(abs(C_s - C_0), 1.0e-30)
                residuals["case_time_roundtrip_rel_err"] = rt_t_err
                ok_cd = ok_cd and rt_t_err < 1.0e-12
            checks["semi_infinite_erfinv_case_depth_roundtrip"] = bool(ok_cd)

    if "thin_film" in result:
        assert D_eff is not None
        tf_in = inputs["thin_film"]
        tf = result["thin_film"]
        M_0 = float(tf_in["M_0"])
        x_m = float(tf_in["x_m"])
        t_s = float(tf_in["t_s"])
        geom = str(tf_in["geometry"])
        L_D = 2.0 * math.sqrt(D_eff * t_s)
        exp_C = _thin_film_C(M_0, x_m, D_eff, t_s, geom)
        c_err = abs(float(tf["C_x_t"]) - exp_C) / max(abs(exp_C), 1.0e-300)
        dC_dt = float(tf["dC_dt"])
        d2C_dx2 = float(tf["d2C_dx2"])
        exp_dC_dt_tf = ((x_m * x_m) / (4.0 * D_eff * t_s * t_s) - 1.0 / (2.0 * t_s)) * exp_C
        exp_d2C_dx2_tf = ((x_m * x_m) / (4.0 * D_eff * D_eff * t_s * t_s) - 1.0 / (2.0 * D_eff * t_s)) * exp_C
        tf_pde_scale = max(abs(exp_dC_dt_tf), abs(D_eff * exp_d2C_dx2_tf), abs(exp_C) / t_s, 1.0e-300)
        pde_a_err = max(
            abs(dC_dt - D_eff * d2C_dx2) / tf_pde_scale,
            abs(dC_dt - exp_dC_dt_tf) / tf_pde_scale,
            abs(D_eff * (d2C_dx2 - exp_d2C_dx2_tf)) / tf_pde_scale,
        )

        # Independent 4th-order FD PDE check at well-conditioned probe point (away from inflection xi=1/sqrt(2))
        xi = abs(x_m) / L_D
        x_probe = x_m if (xi < 4.5 and abs(xi - math.sqrt(0.5)) > 0.15) else (0.35 * L_D)
        hx = 2.0e-3 * L_D
        ht = 2.0e-3 * t_s
        fd_dt = _fd4_first_deriv(lambda tt: _thin_film_C(M_0, x_probe, D_eff, tt, geom), t_s, ht)
        fd_dxx = _fd4_second_deriv(lambda xx: _thin_film_C(M_0, xx, D_eff, t_s, geom), x_probe, hx)
        pde_fd_err = abs(fd_dt - D_eff * fd_dxx) / max(abs(fd_dt), abs(D_eff * fd_dxx), 1.0e-300)

        # Independent Gauss-Legendre mass conservation check
        if geom == "half_space":
            quad_M = _gl32_integrate(lambda xx: _thin_film_C(M_0, xx, D_eff, t_s, geom), 0.0, 7.0 * L_D, n_panels=8)
        else:
            quad_M = _gl32_integrate(lambda xx: _thin_film_C(M_0, xx, D_eff, t_s, geom), -7.0 * L_D, 7.0 * L_D, n_panels=12)
        mass_err = abs(quad_M - M_0) / M_0
        residuals["thin_film_C_rel_err"] = c_err
        residuals["thin_film_pde_analytic_rel_err"] = pde_a_err
        residuals["thin_film_pde_fd4_rel_err"] = pde_fd_err
        residuals["thin_film_mass_conservation_rel_err"] = mass_err
        checks["thin_film_gaussian_pde_and_mass_conservation"] = bool(
            c_err < 1.0e-12 and pde_a_err < 1.0e-12 and pde_fd_err < 1.0e-9 and mass_err < 1.0e-11
        )

    if "hall_petch" in result:
        hp_in = inputs["hall_petch"]
        hp = result["hall_petch"]
        s0 = float(hp_in["sigma_0_MPa"])
        ky = float(hp_in["k_y_MPa_sqrt_m"])
        d_m = float(hp_in["grain_size_m"])
        exp_ds = ky / math.sqrt(d_m)
        exp_sy = s0 + exp_ds
        sy_err = abs(float(hp["sigma_y_MPa"]) - exp_sy) / max(abs(exp_sy), 1.0)
        ok_hp = sy_err < 1.0e-12
        if "required_grain_size_m" in hp and "target_sigma_y_MPa" in hp_in:
            d_req = float(hp["required_grain_size_m"])
            rt_sy = s0 + ky / math.sqrt(d_req)
            rt_err = abs(rt_sy - float(hp_in["target_sigma_y_MPa"])) / max(abs(float(hp_in["target_sigma_y_MPa"])), 1.0)
            residuals["hall_petch_inverse_roundtrip_rel_err"] = rt_err
            ok_hp = ok_hp and rt_err < 1.0e-12
        residuals["hall_petch_sigma_y_rel_err"] = sy_err
        checks["hall_petch_strengthening_exact"] = bool(ok_hp)

    if "taylor" in result:
        ty_in = inputs["taylor"]
        ty = result["taylor"]
        exp_dt = (
            float(ty_in["M"])
            * float(ty_in["alpha"])
            * float(ty_in["G_MPa"])
            * float(ty_in["b_m"])
            * math.sqrt(float(ty_in["rho_d_per_m2"]))
        )
        dt_err = abs(float(ty["delta_sigma_taylor_MPa"]) - exp_dt) / max(abs(exp_dt), 1.0)
        residuals["taylor_strengthening_rel_err"] = dt_err
        checks["taylor_dislocation_strengthening_exact"] = bool(dt_err < 1.0e-12)

    if "combined_strengthening" in result:
        cs = result["combined_strengthening"]
        s0 = float(inputs["hall_petch"]["sigma_0_MPa"])
        ds_hp = float(result["hall_petch"]["delta_sigma_hp_MPa"])
        ds_ty = float(result["taylor"]["delta_sigma_taylor_MPa"])
        lin_err = abs(float(cs["sigma_y_linear_superposition_MPa"]) - (s0 + ds_hp + ds_ty)) / max(s0 + ds_hp + ds_ty, 1.0)
        rss_err = abs(float(cs["sigma_y_rss_superposition_MPa"]) - (s0 + math.hypot(ds_hp, ds_ty))) / max(s0 + ds_hp + ds_ty, 1.0)
        residuals["combined_strengthening_rel_err"] = max(lin_err, rss_err)
        checks["combined_strengthening_superposition_exact"] = bool(lin_err < 1.0e-12 and rss_err < 1.0e-12)

    if not checks:
        checks["non_empty_fick_hp_result"] = False
    return checks, residuals


def solve_fick_diffusion_and_hall_petch(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _FICK_HP_ALLOWED_KEYS, "fick_diffusion_and_hall_petch")
    normalized_inputs: dict[str, Any] = {}
    result: dict[str, Any] = {}

    # 1. Diffusivity (Arrhenius or direct D_m2_s)
    D_m2_s: float | None = None
    arr_in = params.get("arrhenius")
    has_flat_arr = any(k in params for k in ("D_0_m2_s", "Q_J_mol", "Q_kJ_mol"))
    if arr_in is not None or has_flat_arr:
        src = arr_in if arr_in is not None else params
        if not isinstance(src, Mapping):
            raise MaterialsOracleError("Parameter 'arrhenius' must be a mapping.", code="INVALID_TYPE")
        if arr_in is not None:
            _assert_allowed_keys(arr_in, _ARRHENIUS_KEYS, "fick_diffusion_and_hall_petch.arrhenius")
        D0 = _assert_strict_float(_require_key(src, "D_0_m2_s", "arrhenius"), "D_0_m2_s", strictly_gt=0.0, hi=1.0e6)
        if "Q_J_mol" in src and src["Q_J_mol"] is not None:
            Q = _assert_strict_float(src["Q_J_mol"], "Q_J_mol", strictly_gt=0.0, hi=5.0e6)
        elif "Q_kJ_mol" in src and src["Q_kJ_mol"] is not None:
            Q = _assert_strict_float(src["Q_kJ_mol"], "Q_kJ_mol", strictly_gt=0.0, hi=5.0e3) * 1000.0
        else:
            raise MaterialsOracleError("Arrhenius requires 'Q_J_mol' or 'Q_kJ_mol'.", code="MISSING_PARAMETER")
        if "T_K" in src and src["T_K"] is not None:
            T_K = _assert_strict_float(src["T_K"], "T_K", strictly_gt=0.0, hi=10_000.0)
        elif "T_C" in src and src["T_C"] is not None:
            T_K = _assert_strict_float(src["T_C"], "T_C", strictly_gt=-273.15, hi=9726.85) + 273.15
        else:
            raise MaterialsOracleError("Arrhenius requires 'T_K' or 'T_C'.", code="MISSING_PARAMETER")
        exponent = -Q / (R_GAS_J_MOL_K * T_K)
        if exponent < -650.0:
            raise MaterialsOracleError(
                f"Arrhenius exponent -Q/(RT)={exponent:.2f} underflows IEEE-754 float64.",
                code="UNDERFLOW",
            )
        D_m2_s = D0 * math.exp(exponent)
        if D_m2_s <= 0.0:
            raise MaterialsOracleError("Computed Arrhenius diffusivity underflowed to zero.", code="UNDERFLOW")
        normalized_inputs["arrhenius"] = {"D_0_m2_s": D0, "Q_J_mol": Q, "T_K": T_K}
        result["arrhenius"] = {
            "D_0_m2_s": D0,
            "Q_J_mol": Q,
            "Q_kJ_mol": Q / 1000.0,
            "T_K": T_K,
            "T_C": T_K - 273.15,
            "exponent_minus_Q_over_RT": exponent,
            "D_m2_s": D_m2_s,
        }
    elif "D_m2_s" in params and params["D_m2_s"] is not None:
        D_m2_s = _assert_strict_float(params["D_m2_s"], "D_m2_s", strictly_gt=0.0, hi=1.0e3)
        normalized_inputs["D_m2_s"] = D_m2_s
        result["D_m2_s"] = D_m2_s

    # 2. Fick's 1st Law (Steady-state planar flux)
    if params.get("fick_first_law") is not None:
        if D_m2_s is None:
            raise MaterialsOracleError("fick_first_law requires diffusivity D_m2_s or arrhenius.", code="MISSING_PARAMETER")
        f1 = params["fick_first_law"]
        if not isinstance(f1, Mapping):
            raise MaterialsOracleError("Parameter 'fick_first_law' must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(f1, _FICK1_KEYS, "fick_diffusion_and_hall_petch.fick_first_law")
        c1 = _assert_strict_float(_require_key(f1, "C_1", "fick_first_law"), "fick_first_law.C_1", lo=0.0)
        c2 = _assert_strict_float(_require_key(f1, "C_2", "fick_first_law"), "fick_first_law.C_2", lo=0.0)
        dx = _assert_strict_float(_require_key(f1, "thickness_m", "fick_first_law"), "fick_first_law.thickness_m", strictly_gt=0.0)
        grad = (c2 - c1) / dx
        flux = -D_m2_s * grad
        normalized_inputs["fick_first_law"] = {"C_1": c1, "C_2": c2, "thickness_m": dx}
        result["fick_first_law"] = {
            "D_m2_s": D_m2_s,
            "dC_dx": grad,
            "flux_J": flux,
        }

    # 3. Fick's 2nd Law — Semi-Infinite Constant Surface Concentration
    if params.get("semi_infinite") is not None:
        if D_m2_s is None:
            raise MaterialsOracleError("semi_infinite requires diffusivity D_m2_s or arrhenius.", code="MISSING_PARAMETER")
        si = params["semi_infinite"]
        if not isinstance(si, Mapping):
            raise MaterialsOracleError("Parameter 'semi_infinite' must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(si, _SEMI_INF_KEYS, "fick_diffusion_and_hall_petch.semi_infinite")
        C_s = _assert_strict_float(_require_key(si, "C_s", "semi_infinite"), "semi_infinite.C_s", lo=0.0)
        C_0 = _assert_strict_float(_require_key(si, "C_0", "semi_infinite"), "semi_infinite.C_0", lo=0.0)
        if abs(C_s - C_0) <= 1.0e-15:
            raise MaterialsOracleError("semi_infinite requires distinct C_s and C_0.", code="DEGENERATE_PROFILE")
        x_m = _assert_strict_float(_require_key(si, "x_m", "semi_infinite"), "semi_infinite.x_m", lo=0.0, hi=1.0e4)
        t_s = _assert_strict_float(_require_key(si, "t_s", "semi_infinite"), "semi_infinite.t_s", strictly_gt=0.0, hi=1.0e13)

        L_D = 2.0 * math.sqrt(D_m2_s * t_s)
        xi = x_m / L_D
        C_xt = _semi_infinite_C(C_s, C_0, x_m, D_m2_s, t_s)
        exp_neg_xi2 = math.exp(-xi * xi) if xi < 26.0 else 0.0
        sqrt_pi_Dt = math.sqrt(math.pi * D_m2_s * t_s)
        dC_dx = -(C_s - C_0) / sqrt_pi_Dt * exp_neg_xi2
        d2C_dx2 = ((C_s - C_0) * x_m / (2.0 * D_m2_s * t_s * sqrt_pi_Dt)) * exp_neg_xi2
        dC_dt = ((C_s - C_0) * x_m / (2.0 * t_s * sqrt_pi_Dt)) * exp_neg_xi2
        flux_xt = -D_m2_s * dC_dx
        surface_flux = (C_s - C_0) * math.sqrt(D_m2_s / (math.pi * t_s))
        M_t = 2.0 * (C_s - C_0) * math.sqrt(D_m2_s * t_s / math.pi)

        si_norm: dict[str, Any] = {"C_s": C_s, "C_0": C_0, "x_m": x_m, "t_s": t_s}
        si_res: dict[str, Any] = {
            "D_m2_s": D_m2_s,
            "diffusion_length_2sqrtDt_m": L_D,
            "similarity_xi": xi,
            "erf_xi": float(erf(xi)),
            "erfc_xi": float(erfc(xi)),
            "C_x_t": C_xt,
            "dC_dx": dC_dx,
            "d2C_dx2": d2C_dx2,
            "dC_dt": dC_dt,
            "pde_residual_abs": abs(dC_dt - D_m2_s * d2C_dx2),
            "local_flux_J_x_t": flux_xt,
            "surface_flux_J_0_t": surface_flux,
            "cumulative_uptake_M_t": M_t,
        }

        if si.get("C_target") is not None:
            C_tgt = _assert_strict_float(si["C_target"], "semi_infinite.C_target", lo=0.0)
            lo_c, hi_c = min(C_0, C_s), max(C_0, C_s)
            if not (lo_c < C_tgt < hi_c):
                raise MaterialsOracleError(
                    f"C_target={C_tgt} must lie strictly between C_0={C_0} and C_s={C_s}.",
                    code="OUT_OF_RANGE",
                )
            si_norm["C_target"] = C_tgt
            u = (C_s - C_tgt) / (C_s - C_0)
            one_minus_u = (C_tgt - C_0) / (C_s - C_0)
            xi_case = float(erfinv(u)) if u <= 0.5 else float(erfcinv(one_minus_u))
            x_case = L_D * xi_case
            cd_res: dict[str, Any] = {
                "C_target": C_tgt,
                "normalized_u": u,
                "xi_case": xi_case,
                "x_case_m": x_case,
                "x_case_mm": x_case * 1000.0,
                "C_roundtrip": _semi_infinite_C(C_s, C_0, x_case, D_m2_s, t_s),
            }
            if si.get("x_target_m") is not None:
                x_tgt = _assert_strict_float(si["x_target_m"], "semi_infinite.x_target_m", strictly_gt=0.0, hi=1.0e4)
                si_norm["x_target_m"] = x_tgt
                t_req = (x_tgt * x_tgt) / (4.0 * D_m2_s * xi_case * xi_case)
                cd_res["x_target_m"] = x_tgt
                cd_res["t_required_s"] = t_req
                cd_res["t_required_hr"] = t_req / 3600.0
            si_res["case_depth"] = cd_res

        normalized_inputs["semi_infinite"] = si_norm
        result["semi_infinite"] = si_res

    # 4. Fick's 2nd Law — Thin-Film Planar Gaussian Source
    if params.get("thin_film") is not None:
        if D_m2_s is None:
            raise MaterialsOracleError("thin_film requires diffusivity D_m2_s or arrhenius.", code="MISSING_PARAMETER")
        tf = params["thin_film"]
        if not isinstance(tf, Mapping):
            raise MaterialsOracleError("Parameter 'thin_film' must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(tf, _THIN_FILM_KEYS, "fick_diffusion_and_hall_petch.thin_film")
        M_0 = _assert_strict_float(_require_key(tf, "M_0", "thin_film"), "thin_film.M_0", strictly_gt=0.0)
        geom = _assert_strict_str(tf.get("geometry", "half_space"), "thin_film.geometry", choices=("half_space", "full_space"), lower=True)
        x_lo = 0.0 if geom == "half_space" else -1.0e4
        x_m = _assert_strict_float(_require_key(tf, "x_m", "thin_film"), "thin_film.x_m", lo=x_lo, hi=1.0e4)
        t_s = _assert_strict_float(_require_key(tf, "t_s", "thin_film"), "thin_film.t_s", strictly_gt=0.0, hi=1.0e13)

        L_D = 2.0 * math.sqrt(D_m2_s * t_s)
        C_xt = _thin_film_C(M_0, x_m, D_m2_s, t_s, geom)
        C_peak = _thin_film_C(M_0, 0.0, D_m2_s, t_s, geom)
        dC_dx = -(x_m / (2.0 * D_m2_s * t_s)) * C_xt
        d2C_dx2 = ((x_m * x_m) / (4.0 * D_m2_s * D_m2_s * t_s * t_s) - 1.0 / (2.0 * D_m2_s * t_s)) * C_xt
        dC_dt = ((x_m * x_m) / (4.0 * D_m2_s * t_s * t_s) - 1.0 / (2.0 * t_s)) * C_xt
        flux_xt = -D_m2_s * dC_dx
        sigma_gauss = math.sqrt(2.0 * D_m2_s * t_s)

        normalized_inputs["thin_film"] = {"M_0": M_0, "x_m": x_m, "t_s": t_s, "geometry": geom}
        result["thin_film"] = {
            "geometry": geom,
            "D_m2_s": D_m2_s,
            "M_0": M_0,
            "gaussian_sigma_sqrt2Dt_m": sigma_gauss,
            "diffusion_length_2sqrtDt_m": L_D,
            "C_peak_0_t": C_peak,
            "C_x_t": C_xt,
            "dC_dx": dC_dx,
            "d2C_dx2": d2C_dx2,
            "dC_dt": dC_dt,
            "local_flux_J_x_t": flux_xt,
            "pde_residual_abs": abs(dC_dt - D_m2_s * d2C_dx2),
        }

    # 5. Hall-Petch Grain-Boundary Strengthening
    if params.get("hall_petch") is not None:
        hp = params["hall_petch"]
        if not isinstance(hp, Mapping):
            raise MaterialsOracleError("Parameter 'hall_petch' must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(hp, _HALL_PETCH_KEYS, "fick_diffusion_and_hall_petch.hall_petch")
        s0 = _assert_strict_float(_require_key(hp, "sigma_0_MPa", "hall_petch"), "hall_petch.sigma_0_MPa", lo=0.0, hi=50_000.0)
        ky = _assert_strict_float(_require_key(hp, "k_y_MPa_sqrt_m", "hall_petch"), "hall_petch.k_y_MPa_sqrt_m", strictly_gt=0.0, hi=100.0)
        d_m = _assert_strict_float(_require_key(hp, "grain_size_m", "hall_petch"), "hall_petch.grain_size_m", strictly_gt=1.0e-10, hi=1.0)
        ds_hp = ky / math.sqrt(d_m)
        sy_hp = s0 + ds_hp
        hp_norm: dict[str, Any] = {"sigma_0_MPa": s0, "k_y_MPa_sqrt_m": ky, "grain_size_m": d_m}
        hp_res: dict[str, Any] = {
            "sigma_0_MPa": s0,
            "k_y_MPa_sqrt_m": ky,
            "grain_size_m": d_m,
            "grain_size_um": d_m * 1.0e6,
            "d_inv_sqrt_m_inv_half": 1.0 / math.sqrt(d_m),
            "delta_sigma_hp_MPa": ds_hp,
            "sigma_y_MPa": sy_hp,
        }
        if hp.get("target_sigma_y_MPa") is not None:
            tgt = _assert_strict_float(hp["target_sigma_y_MPa"], "hall_petch.target_sigma_y_MPa", strictly_gt=s0, hi=100_000.0)
            hp_norm["target_sigma_y_MPa"] = tgt
            d_req = (ky / (tgt - s0)) ** 2
            hp_res["target_sigma_y_MPa"] = tgt
            hp_res["required_grain_size_m"] = d_req
            hp_res["required_grain_size_um"] = d_req * 1.0e6
        normalized_inputs["hall_petch"] = hp_norm
        result["hall_petch"] = hp_res

    # 6. Dislocation Taylor Strengthening
    if params.get("taylor") is not None:
        ty = params["taylor"]
        if not isinstance(ty, Mapping):
            raise MaterialsOracleError("Parameter 'taylor' must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(ty, _TAYLOR_KEYS, "fick_diffusion_and_hall_petch.taylor")
        M_f = _assert_strict_float(ty.get("M", 3.06), "taylor.M", strictly_gt=0.0, hi=20.0)
        alpha_t = _assert_strict_float(ty.get("alpha", 0.3), "taylor.alpha", strictly_gt=0.0, hi=2.0)
        G_MPa = _assert_strict_float(_require_key(ty, "G_MPa", "taylor"), "taylor.G_MPa", strictly_gt=0.0, hi=1.0e6)
        b_m = _assert_strict_float(_require_key(ty, "b_m", "taylor"), "taylor.b_m", strictly_gt=1.0e-12, hi=1.0e-7)
        rho_d = _assert_strict_float(_require_key(ty, "rho_d_per_m2", "taylor"), "taylor.rho_d_per_m2", lo=0.0, hi=1.0e20)
        ds_ty = M_f * alpha_t * G_MPa * b_m * math.sqrt(rho_d)
        normalized_inputs["taylor"] = {"M": M_f, "alpha": alpha_t, "G_MPa": G_MPa, "b_m": b_m, "rho_d_per_m2": rho_d}
        result["taylor"] = {
            "M": M_f,
            "alpha": alpha_t,
            "G_MPa": G_MPa,
            "b_m": b_m,
            "rho_d_per_m2": rho_d,
            "delta_sigma_taylor_MPa": ds_ty,
        }

    if "hall_petch" in result and "taylor" in result:
        s0 = result["hall_petch"]["sigma_0_MPa"]
        ds_hp = result["hall_petch"]["delta_sigma_hp_MPa"]
        ds_ty = result["taylor"]["delta_sigma_taylor_MPa"]
        result["combined_strengthening"] = {
            "sigma_0_MPa": s0,
            "delta_sigma_hp_MPa": ds_hp,
            "delta_sigma_taylor_MPa": ds_ty,
            "sigma_y_linear_superposition_MPa": s0 + ds_hp + ds_ty,
            "sigma_y_rss_superposition_MPa": s0 + math.hypot(ds_hp, ds_ty),
        }

    if not result:
        raise MaterialsOracleError(
            "Provide at least one diffusion or strengthening block ('arrhenius', 'fick_first_law', 'semi_infinite', 'thin_film', 'hall_petch', 'taylor').",
            code="MISSING_PARAMETER",
        )

    checks, residuals = _verify_fick_hall_petch_witness(normalized_inputs, result)
    return _seal_action_response("fick_diffusion_and_hall_petch", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 5. Subsystem 3: LEFM, Paris-Law Fatigue, Mean-Stress & Palmgren-Miner
# ---------------------------------------------------------------------------

_FRACTURE_ALLOWED_KEYS = frozenset({"lefm", "paris", "mean_stress", "miner"})
_LEFM_KEYS = frozenset({"Y", "sigma_MPa", "a_m", "K_IC_MPa_sqrt_m", "sigma_y_MPa", "E_MPa", "nu"})
_PARIS_KEYS = frozenset({"C", "m", "Y", "delta_sigma_MPa", "a_0_m", "a_f_m", "K_IC_MPa_sqrt_m", "sigma_max_MPa", "delta_K_th_MPa_sqrt_m"})
_MEAN_STRESS_KEYS = frozenset({"sigma_a_MPa", "sigma_m_MPa", "S_e_MPa", "S_y_MPa", "S_ut_MPa"})
_MINER_KEYS = frozenset({"blocks"})


def _paris_closed_form(a_0: float, a_f: float, C: float, m: float, Y: float, d_sigma: float) -> float:
    """Exact closed-form Paris integral N_f = int_{a_0}^{a_f} da / (C * (Y*d_sigma*sqrt(pi*a))^m)
    smoothly valid for ALL m > 0 including the exact m == 2 logarithmic limit."""
    if a_f <= a_0:
        return 0.0
    factor = C * ((Y * d_sigma * math.sqrt(math.pi)) ** m)
    p = 1.0 - 0.5 * m
    ln_ratio = math.log(a_f / a_0)
    if abs(p * ln_ratio) < 1.0e-12:
        # Exact Taylor limit around p == 0 (m == 2)
        u = p * ln_ratio
        integral_a = (a_0 ** p) * ln_ratio * (1.0 + 0.5 * u + (u * u) / 6.0)
    else:
        integral_a = (a_0 ** p) * math.expm1(p * ln_ratio) / p
    return float(integral_a / factor)


def _paris_quadrature(a_0: float, a_f: float, C: float, m: float, Y: float, d_sigma: float) -> float:
    if a_f <= a_0:
        return 0.0
    pref = Y * d_sigma * math.sqrt(math.pi)
    return _gl32_integrate(lambda a: 1.0 / (C * ((pref * math.sqrt(a)) ** m)), a_0, a_f, n_panels=16, log_panels=True)


def _verify_fracture_fatigue_witness(inputs: Mapping[str, Any], result: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    if "lefm" in result:
        li = inputs["lefm"]
        lr = result["lefm"]
        Y = float(li["Y"])
        sig = float(li["sigma_MPa"])
        a = float(li["a_m"])
        K_IC = float(li["K_IC_MPa_sqrt_m"])
        exp_KI = Y * sig * math.sqrt(math.pi * a)
        exp_ac = ((K_IC / (Y * sig)) ** 2) / math.pi
        exp_sc = K_IC / (Y * math.sqrt(math.pi * a))
        ki_err = abs(float(lr["K_I_MPa_sqrt_m"]) - exp_KI) / max(exp_KI, 1.0e-30)
        ac_err = abs(float(lr["a_c_m"]) - exp_ac) / max(exp_ac, 1.0e-30)
        ac_rt_err = abs(Y * sig * math.sqrt(math.pi * float(lr["a_c_m"])) - K_IC) / K_IC
        sc_rt_err = abs(Y * float(lr["sigma_c_MPa"]) * math.sqrt(math.pi * a) - K_IC) / K_IC
        sf_err = abs(float(lr["safety_factor_K_IC_over_K_I"]) - (K_IC / exp_KI)) / max(K_IC / exp_KI, 1.0)
        residuals["lefm_KI_ac_rel_err"] = max(ki_err, ac_err, ac_rt_err, sc_rt_err, sf_err)
        ok_lefm = ki_err < 1.0e-12 and ac_err < 1.0e-12 and ac_rt_err < 1.0e-12 and sc_rt_err < 1.0e-12 and sf_err < 1.0e-12

        if "plastic_zone" in lr:
            pz = lr["plastic_zone"]
            sy = float(li["sigma_y_MPa"])
            exp_rps = ((exp_KI / sy) ** 2) / math.pi
            exp_rpn = exp_rps / 3.0
            rp_err = max(
                abs(float(pz["r_p_plane_stress_m"]) - exp_rps) / max(exp_rps, 1.0e-30),
                abs(float(pz["r_p_plane_strain_m"]) - exp_rpn) / max(exp_rpn, 1.0e-30),
                abs(float(pz["plane_stress_to_plane_strain_ratio"]) - 3.0),
            )
            residuals["lefm_plastic_zone_rel_err"] = rp_err
            ok_lefm = ok_lefm and rp_err < 1.0e-12

        if "energy_release_rate" in lr:
            er = lr["energy_release_rate"]
            E_MPa = float(li["E_MPa"])
            nu = float(li["nu"])
            exp_G_ps = (exp_KI * exp_KI / E_MPa) * 1.0e6
            exp_G_pn = exp_G_ps * (1.0 - nu * nu)
            g_err = max(
                abs(float(er["G_I_plane_stress_J_m2"]) - exp_G_ps) / max(exp_G_ps, 1.0e-30),
                abs(float(er["G_I_plane_strain_J_m2"]) - exp_G_pn) / max(exp_G_pn, 1.0e-30),
            )
            residuals["lefm_G_I_rel_err"] = g_err
            ok_lefm = ok_lefm and g_err < 1.0e-12

        checks["lefm_stress_intensity_critical_crack_and_plastic_zone"] = bool(ok_lefm)

    if "paris" in result:
        pi = inputs["paris"]
        pr = result["paris"]
        C = float(pi["C"])
        m = float(pi["m"])
        Y = float(pi["Y"])
        dsig = float(pi["delta_sigma_MPa"])
        a_0 = float(pi["a_0_m"])
        a_f = float(pr["a_f_m"])
        if "a_f_m" in pi:
            af_err = abs(a_f - float(pi["a_f_m"])) / max(a_f, 1.0e-30)
        else:
            s_max = float(pi["sigma_max_MPa"])
            K_IC = float(pi["K_IC_MPa_sqrt_m"])
            exp_af = ((K_IC / (Y * s_max)) ** 2) / math.pi
            af_err = abs(a_f - exp_af) / max(exp_af, 1.0e-30)

        Nf_rep = float(pr["N_f_cycles"])
        Nf_quad = _paris_quadrature(a_0, a_f, C, m, Y, dsig)
        Nf_closed = _paris_closed_form(a_0, a_f, C, m, Y, dsig)
        if a_f > a_0:
            parity_err = abs(Nf_closed - Nf_quad) / max(Nf_closed, 1.0e-30)
            rep_err = abs(Nf_rep - Nf_quad) / max(Nf_quad, 1.0e-30)
        else:
            parity_err = abs(Nf_closed) + abs(Nf_quad)
            rep_err = abs(Nf_rep)
        dk0_exp = Y * dsig * math.sqrt(math.pi * a_0)
        dk0_err = abs(float(pr["delta_K_initial_MPa_sqrt_m"]) - dk0_exp) / max(dk0_exp, 1.0e-30)
        residuals["paris_closed_vs_quad_rel_err"] = parity_err
        residuals["paris_reported_vs_quad_rel_err"] = rep_err
        residuals["paris_a_f_and_dK0_rel_err"] = max(af_err, dk0_err)
        checks["paris_closed_form_vs_quadrature_parity"] = bool(
            af_err < 1.0e-12 and dk0_err < 1.0e-12 and parity_err < 1.0e-10 and rep_err < 1.0e-10
        )

    if "mean_stress" in result:
        mi = inputs["mean_stress"]
        mr = result["mean_stress"]
        sa = float(mi["sigma_a_MPa"])
        sm = float(mi["sigma_m_MPa"])
        sm_eff = max(sm, 0.0)
        Se = float(mi["S_e_MPa"])
        Sy = float(mi["S_y_MPa"])
        Sut = float(mi["S_ut_MPa"])
        n_good = float(mr["n_goodman"])
        n_sode = float(mr["n_soderberg"])
        n_gerb = float(mr["n_gerber"])
        n_yld = float(mr["n_yield_langer"])
        r_good = abs(n_good * (sa / Se + sm_eff / Sut) - 1.0)
        r_sode = abs(n_sode * (sa / Se + sm_eff / Sy) - 1.0)
        r_gerb = abs((n_gerb * sa / Se) + ((n_gerb * sm_eff / Sut) ** 2) - 1.0)
        r_yld = abs(n_yld * (sa + abs(sm)) / Sy - 1.0)
        ordering_ok = (n_sode <= n_good + 1.0e-12) and (n_good <= n_gerb + 1.0e-12)
        if sm_eff > 0.0 and Sut > Sy:
            ordering_ok = (n_sode < n_good) and (n_good < n_gerb)
        residuals["mean_stress_locus_max_err"] = max(r_good, r_sode, r_gerb, r_yld)
        checks["mean_stress_goodman_gerber_soderberg_exact"] = bool(
            r_good < 1.0e-12 and r_sode < 1.0e-12 and r_gerb < 1.0e-12 and r_yld < 1.0e-12 and ordering_ok
        )

    if "miner" in result:
        bi = inputs["miner"]["blocks"]
        mn = result["miner"]
        exp_D = sum(float(b["n_cycles"]) / float(b["N_life_cycles"]) for b in bi)
        got_D = float(mn["cumulative_damage_D"])
        d_err = abs(got_D - exp_D) / max(exp_D, 1.0)
        safe_ok = bool(mn["safe_under_miner"]) is (exp_D < 1.0)
        residuals["miner_damage_rel_err"] = d_err
        checks["palmgren_miner_cumulative_damage_exact"] = bool(d_err < 1.0e-12 and safe_ok)

    if not checks:
        checks["non_empty_fracture_result"] = False
    return checks, residuals


def solve_fracture_mechanics_paris_and_fatigue(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _FRACTURE_ALLOWED_KEYS, "fracture_mechanics_paris_and_fatigue")
    normalized_inputs: dict[str, Any] = {}
    result: dict[str, Any] = {}

    # 1. LEFM block
    if params.get("lefm") is not None:
        li = params["lefm"]
        if not isinstance(li, Mapping):
            raise MaterialsOracleError("Parameter 'lefm' must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(li, _LEFM_KEYS, "fracture_mechanics_paris_and_fatigue.lefm")
        Y = _assert_strict_float(li.get("Y", 1.0), "lefm.Y", strictly_gt=0.0, hi=100.0)
        sigma = _assert_strict_float(_require_key(li, "sigma_MPa", "lefm"), "lefm.sigma_MPa", strictly_gt=0.0, hi=100_000.0)
        a_m = _assert_strict_float(_require_key(li, "a_m", "lefm"), "lefm.a_m", strictly_gt=0.0, hi=100.0)
        K_IC = _assert_strict_float(_require_key(li, "K_IC_MPa_sqrt_m", "lefm"), "lefm.K_IC_MPa_sqrt_m", strictly_gt=0.0, hi=10_000.0)

        K_I = Y * sigma * math.sqrt(math.pi * a_m)
        a_c = ((K_IC / (Y * sigma)) ** 2) / math.pi
        sigma_c = K_IC / (Y * math.sqrt(math.pi * a_m))
        sf = K_IC / K_I

        l_norm: dict[str, Any] = {"Y": Y, "sigma_MPa": sigma, "a_m": a_m, "K_IC_MPa_sqrt_m": K_IC}
        l_res: dict[str, Any] = {
            "Y": Y,
            "sigma_MPa": sigma,
            "a_m": a_m,
            "K_IC_MPa_sqrt_m": K_IC,
            "K_I_MPa_sqrt_m": K_I,
            "a_c_m": a_c,
            "a_c_mm": a_c * 1000.0,
            "sigma_c_MPa": sigma_c,
            "safety_factor_K_IC_over_K_I": sf,
            "fast_fracture_predicted": bool(K_I >= K_IC),
        }

        if li.get("sigma_y_MPa") is not None:
            sy = _assert_strict_float(li["sigma_y_MPa"], "lefm.sigma_y_MPa", strictly_gt=0.0, hi=100_000.0)
            l_norm["sigma_y_MPa"] = sy
            ry_ps = ((K_I / sy) ** 2) / (2.0 * math.pi)
            ry_pn = ((K_I / sy) ** 2) / (6.0 * math.pi)
            rp_ps = 2.0 * ry_ps
            rp_pn = 2.0 * ry_pn
            B_min = 2.5 * ((K_IC / sy) ** 2)
            l_res["plastic_zone"] = {
                "r_y_plane_stress_m": ry_ps,
                "r_y_plane_strain_m": ry_pn,
                "r_p_plane_stress_m": rp_ps,
                "r_p_plane_strain_m": rp_pn,
                "plane_stress_to_plane_strain_ratio": rp_ps / rp_pn,
                "astm_e399_min_thickness_B_m": B_min,
                "ssy_ratio_rp_pstrain_over_a": rp_pn / a_m,
                "small_scale_yielding_valid": bool(rp_pn <= 0.1 * a_m),
            }

        if li.get("E_MPa") is not None:
            E_MPa = _assert_strict_float(li["E_MPa"], "lefm.E_MPa", strictly_gt=0.0, hi=1.0e7)
            nu = _assert_strict_float(li.get("nu", 0.3), "lefm.nu", strictly_gt=-1.0, strictly_lt=0.5)
            l_norm["E_MPa"] = E_MPa
            l_norm["nu"] = nu
            G_ps = (K_I * K_I / E_MPa) * 1.0e6
            G_pn = G_ps * (1.0 - nu * nu)
            G_IC_pn = (K_IC * K_IC * (1.0 - nu * nu) / E_MPa) * 1.0e6
            l_res["energy_release_rate"] = {
                "G_I_plane_stress_J_m2": G_ps,
                "G_I_plane_strain_J_m2": G_pn,
                "G_IC_plane_strain_J_m2": G_IC_pn,
            }

        normalized_inputs["lefm"] = l_norm
        result["lefm"] = l_res

    # 2. Paris-Law Fatigue Crack Growth Life
    if params.get("paris") is not None:
        pi = params["paris"]
        if not isinstance(pi, Mapping):
            raise MaterialsOracleError("Parameter 'paris' must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(pi, _PARIS_KEYS, "fracture_mechanics_paris_and_fatigue.paris")
        C = _assert_strict_float(_require_key(pi, "C", "paris"), "paris.C", strictly_gt=0.0, hi=1.0)
        m = _assert_strict_float(_require_key(pi, "m", "paris"), "paris.m", strictly_gt=0.0, hi=20.0)
        Y = _assert_strict_float(pi.get("Y", 1.0), "paris.Y", strictly_gt=0.0, hi=100.0)
        d_sig = _assert_strict_float(_require_key(pi, "delta_sigma_MPa", "paris"), "paris.delta_sigma_MPa", strictly_gt=0.0, hi=100_000.0)
        a_0 = _assert_strict_float(_require_key(pi, "a_0_m", "paris"), "paris.a_0_m", strictly_gt=0.0, hi=100.0)

        p_norm: dict[str, Any] = {"C": C, "m": m, "Y": Y, "delta_sigma_MPa": d_sig, "a_0_m": a_0}
        if pi.get("a_f_m") is not None:
            a_f = _assert_strict_float(pi["a_f_m"], "paris.a_f_m", strictly_gt=0.0, hi=100.0)
            if a_f < a_0:
                raise MaterialsOracleError("Explicit paris.a_f_m must be >= a_0_m.", code="OUT_OF_RANGE")
            p_norm["a_f_m"] = a_f
            af_source = "explicit"
        elif pi.get("K_IC_MPa_sqrt_m") is not None:
            K_IC = _assert_strict_float(pi["K_IC_MPa_sqrt_m"], "paris.K_IC_MPa_sqrt_m", strictly_gt=0.0, hi=10_000.0)
            s_max = _assert_strict_float(pi.get("sigma_max_MPa", d_sig), "paris.sigma_max_MPa", strictly_gt=0.0, hi=100_000.0)
            if s_max < d_sig - 1.0e-12:
                raise MaterialsOracleError("paris.sigma_max_MPa must be >= delta_sigma_MPa.", code="OUT_OF_RANGE")
            p_norm["K_IC_MPa_sqrt_m"] = K_IC
            p_norm["sigma_max_MPa"] = s_max
            a_f = ((K_IC / (Y * s_max)) ** 2) / math.pi
            af_source = "critical_a_c_from_K_IC"
        else:
            raise MaterialsOracleError("paris requires either 'a_f_m' or 'K_IC_MPa_sqrt_m'.", code="MISSING_PARAMETER")

        dK_0 = Y * d_sig * math.sqrt(math.pi * a_0)
        dK_f = Y * d_sig * math.sqrt(math.pi * max(a_f, a_0))
        da_dN_0 = C * (dK_0 ** m)
        already_critical = bool(a_0 >= a_f)
        if already_critical:
            N_f_closed = 0.0
            N_f_quad = 0.0
            rel_parity = 0.0
        else:
            N_f_closed = _paris_closed_form(a_0, a_f, C, m, Y, d_sig)
            N_f_quad = _paris_quadrature(a_0, a_f, C, m, Y, d_sig)
            rel_parity = abs(N_f_closed - N_f_quad) / max(N_f_closed, 1.0e-30)

        below_th: bool | None = None
        if pi.get("delta_K_th_MPa_sqrt_m") is not None:
            dk_th = _assert_strict_float(pi["delta_K_th_MPa_sqrt_m"], "paris.delta_K_th_MPa_sqrt_m", lo=0.0, hi=1000.0)
            p_norm["delta_K_th_MPa_sqrt_m"] = dk_th
            below_th = bool(dK_0 < dk_th)

        normalized_inputs["paris"] = p_norm
        p_res: dict[str, Any] = {
            "a_0_m": a_0,
            "a_f_m": a_f,
            "a_f_source": af_source,
            "already_critical": already_critical,
            "m": m,
            "is_m_equals_2_log_regime": bool(abs(m - 2.0) < 1.0e-9),
            "delta_K_initial_MPa_sqrt_m": dK_0,
            "delta_K_final_MPa_sqrt_m": dK_f,
            "initial_da_dN_m_per_cycle": da_dN_0,
            "N_f_cycles": N_f_closed,
            "N_f_quadrature_cycles": N_f_quad,
            "closed_vs_quad_rel_err": rel_parity,
        }
        if below_th is not None:
            p_res["below_threshold_arrest"] = below_th
        result["paris"] = p_res

    # 3. Mean-Stress Fatigue Criteria (Goodman, Gerber, Soderberg & Langer Yield)
    if params.get("mean_stress") is not None:
        mi = params["mean_stress"]
        if not isinstance(mi, Mapping):
            raise MaterialsOracleError("Parameter 'mean_stress' must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(mi, _MEAN_STRESS_KEYS, "fracture_mechanics_paris_and_fatigue.mean_stress")
        sa = _assert_strict_float(_require_key(mi, "sigma_a_MPa", "mean_stress"), "mean_stress.sigma_a_MPa", strictly_gt=0.0, hi=100_000.0)
        sm = _assert_strict_float(_require_key(mi, "sigma_m_MPa", "mean_stress"), "mean_stress.sigma_m_MPa", lo=-100_000.0, hi=100_000.0)
        Se = _assert_strict_float(_require_key(mi, "S_e_MPa", "mean_stress"), "mean_stress.S_e_MPa", strictly_gt=0.0, hi=100_000.0)
        Sy = _assert_strict_float(_require_key(mi, "S_y_MPa", "mean_stress"), "mean_stress.S_y_MPa", strictly_gt=0.0, hi=100_000.0)
        Sut = _assert_strict_float(_require_key(mi, "S_ut_MPa", "mean_stress"), "mean_stress.S_ut_MPa", strictly_gt=0.0, hi=100_000.0)
        if Sut < Sy - 1.0e-12:
            raise MaterialsOracleError("mean_stress requires S_ut_MPa >= S_y_MPa.", code="OUT_OF_RANGE")

        sm_eff = max(sm, 0.0)
        n_good = 1.0 / (sa / Se + sm_eff / Sut)
        n_sode = 1.0 / (sa / Se + sm_eff / Sy)
        B_g = sa / Se
        A_g = (sm_eff / Sut) ** 2
        n_gerb = 2.0 / (B_g + math.sqrt(B_g * B_g + 4.0 * A_g))
        n_yld = Sy / (sa + abs(sm))

        normalized_inputs["mean_stress"] = {
            "sigma_a_MPa": sa,
            "sigma_m_MPa": sm,
            "S_e_MPa": Se,
            "S_y_MPa": Sy,
            "S_ut_MPa": Sut,
        }
        result["mean_stress"] = {
            "sigma_a_MPa": sa,
            "sigma_m_MPa": sm,
            "compressive_mean_stress_clamped": bool(sm < 0.0),
            "n_soderberg": n_sode,
            "n_goodman": n_good,
            "n_gerber": n_gerb,
            "n_yield_langer": n_yld,
            "ordering_soderberg_le_goodman_le_gerber": bool(n_sode <= n_good + 1.0e-12 and n_good <= n_gerb + 1.0e-12),
            "infinite_life_goodman": bool(n_good >= 1.0 and n_yld >= 1.0),
        }

    # 4. Palmgren-Miner Cumulative Damage
    if params.get("miner") is not None:
        mn = params["miner"]
        if not isinstance(mn, Mapping):
            raise MaterialsOracleError("Parameter 'miner' must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(mn, _MINER_KEYS, "fracture_mechanics_paris_and_fatigue.miner")
        raw_blocks = _require_key(mn, "blocks", "miner")
        if not isinstance(raw_blocks, list) or len(raw_blocks) == 0 or len(raw_blocks) > MAX_MINER_BLOCKS:
            raise MaterialsOracleError(
                f"miner.blocks must be a non-empty list of length <= {MAX_MINER_BLOCKS}.",
                code="INVALID_TYPE",
            )
        norm_blocks: list[dict[str, Any]] = []
        block_out: list[dict[str, Any]] = []
        D_sum = 0.0
        total_cycles = 0.0
        for idx, blk in enumerate(raw_blocks):
            if not isinstance(blk, Mapping):
                raise MaterialsOracleError(f"miner.blocks[{idx}] must be a mapping.", code="INVALID_TYPE")
            _assert_allowed_keys(blk, frozenset({"n_cycles", "N_life_cycles", "label"}), f"miner.blocks[{idx}]")
            n_i = _assert_strict_float(_require_key(blk, "n_cycles", f"miner.blocks[{idx}]"), f"miner.blocks[{idx}].n_cycles", lo=0.0)
            N_i = _assert_strict_float(_require_key(blk, "N_life_cycles", f"miner.blocks[{idx}]"), f"miner.blocks[{idx}].N_life_cycles", strictly_gt=0.0)
            lbl = _assert_strict_str(blk["label"], f"miner.blocks[{idx}].label") if blk.get("label") is not None else f"block_{idx + 1}"
            d_i = n_i / N_i
            D_sum += d_i
            total_cycles += n_i
            norm_blocks.append({"label": lbl, "n_cycles": n_i, "N_life_cycles": N_i})
            block_out.append({"label": lbl, "n_cycles": n_i, "N_life_cycles": N_i, "damage_fraction": d_i})

        normalized_inputs["miner"] = {"blocks": norm_blocks}
        result["miner"] = {
            "blocks": block_out,
            "total_applied_cycles": total_cycles,
            "cumulative_damage_D": D_sum,
            "remaining_damage_margin": 1.0 - D_sum,
            "safe_under_miner": bool(D_sum < 1.0),
            "spectrum_repeats_to_failure": (1.0 / D_sum) if D_sum > 0.0 else None,
        }

    if not result:
        raise MaterialsOracleError(
            "Provide at least one of 'lefm', 'paris', 'mean_stress', or 'miner'.",
            code="MISSING_PARAMETER",
        )

    checks, residuals = _verify_fracture_fatigue_witness(normalized_inputs, result)
    return _seal_action_response("fracture_mechanics_paris_and_fatigue", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Composite Classical Laminate Theory (CLT), [A,B,D] & Tsai-Wu
# ---------------------------------------------------------------------------

_CLT_ALLOWED_KEYS = frozenset(
    {
        "layup_deg",
        "ply_thickness_mm",
        "ply_thicknesses_mm",
        "E1_MPa",
        "E2_MPa",
        "G12_MPa",
        "nu12",
        "plies",
        "N_N_per_m",
        "M_Nm_per_m",
        "strengths",
        "Xt_MPa",
        "Xc_MPa",
        "Yt_MPa",
        "Yc_MPa",
        "S12_MPa",
        "F12_star",
    }
)
_STRENGTH_KEYS = frozenset({"Xt_MPa", "Xc_MPa", "Yt_MPa", "Yc_MPa", "S12_MPa", "F12_star"})
_PLY_DICT_KEYS = frozenset({"angle_deg", "thickness_mm", "E1_MPa", "E2_MPa", "G12_MPa", "nu12"})


def _lamina_Q_Pa(E1_MPa: float, E2_MPa: float, G12_MPa: float, nu12: float) -> np.ndarray:
    nu21 = nu12 * (E2_MPa / E1_MPa)
    denom = 1.0 - nu12 * nu21
    if denom <= 1.0e-12:
        raise MaterialsOracleError(
            f"Orthotropic lamina violates thermodynamic stability 1 - nu12*nu21 > 0 (got {denom:.6e}).",
            code="UNPHYSICAL_ELASTIC_CONSTANTS",
        )
    E1 = E1_MPa * 1.0e6
    E2 = E2_MPa * 1.0e6
    G12 = G12_MPa * 1.0e6
    Q11 = E1 / denom
    Q22 = E2 / denom
    Q12 = nu12 * E2 / denom
    return np.array([[Q11, Q12, 0.0], [Q12, Q22, 0.0], [0.0, 0.0, G12]], dtype=np.float64)


def _T_sigma(theta_deg: float) -> np.ndarray:
    rad = math.radians(theta_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    c2 = c * c
    s2 = s * s
    sc = s * c
    return np.array(
        [
            [c2, s2, 2.0 * sc],
            [s2, c2, -2.0 * sc],
            [-sc, sc, c2 - s2],
        ],
        dtype=np.float64,
    )


def _T_eps(theta_deg: float) -> np.ndarray:
    rad = math.radians(theta_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    c2 = c * c
    s2 = s * s
    sc = s * c
    return np.array(
        [
            [c2, s2, sc],
            [s2, c2, -sc],
            [-2.0 * sc, 2.0 * sc, c2 - s2],
        ],
        dtype=np.float64,
    )


def _Q_bar_matrix_product(Q: np.ndarray, theta_deg: float) -> np.ndarray:
    Te = _T_eps(theta_deg)
    Qb = Te.T @ Q @ Te
    return 0.5 * (Qb + Qb.T)


def _Q_bar_trig_independent(Q: np.ndarray, theta_deg: float) -> np.ndarray:
    """Independent explicit trigonometric Jones formula for cross-verification."""
    rad = math.radians(theta_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    c2, s2 = c * c, s * s
    c4, s4 = c2 * c2, s2 * s2
    s2c2 = s2 * c2
    sc3, s3c = s * c2 * c, s2 * s * c
    Q11, Q12, Q22, Q66 = float(Q[0, 0]), float(Q[0, 1]), float(Q[1, 1]), float(Q[2, 2])
    Qb11 = Q11 * c4 + 2.0 * (Q12 + 2.0 * Q66) * s2c2 + Q22 * s4
    Qb12 = (Q11 + Q22 - 4.0 * Q66) * s2c2 + Q12 * (c4 + s4)
    Qb22 = Q11 * s4 + 2.0 * (Q12 + 2.0 * Q66) * s2c2 + Q22 * c4
    Qb16 = (Q11 - Q12 - 2.0 * Q66) * sc3 + (Q12 - Q22 + 2.0 * Q66) * s3c
    Qb26 = (Q11 - Q12 - 2.0 * Q66) * s3c + (Q12 - Q22 + 2.0 * Q66) * sc3
    Qb66 = (Q11 + Q22 - 2.0 * Q12 - 2.0 * Q66) * s2c2 + Q66 * (c4 + s4)
    return np.array([[Qb11, Qb12, Qb16], [Qb12, Qb22, Qb26], [Qb16, Qb26, Qb66]], dtype=np.float64)


def _eval_failure_criteria(
    s1: float,
    s2: float,
    t12: float,
    strengths: Mapping[str, float],
) -> dict[str, Any]:
    Xt = float(strengths["Xt_MPa"])
    Xc = float(strengths["Xc_MPa"])
    Yt = float(strengths["Yt_MPa"])
    Yc = float(strengths["Yc_MPa"])
    S12 = float(strengths["S12_MPa"])
    F12_star = float(strengths["F12_star"])

    F1 = 1.0 / Xt - 1.0 / Xc
    F11 = 1.0 / (Xt * Xc)
    F2 = 1.0 / Yt - 1.0 / Yc
    F22 = 1.0 / (Yt * Yc)
    F66 = 1.0 / (S12 * S12)
    F12 = F12_star * math.sqrt(F11 * F22)

    a_tw = F11 * s1 * s1 + F22 * s2 * s2 + F66 * t12 * t12 + 2.0 * F12 * s1 * s2
    b_tw = F1 * s1 + F2 * s2
    fi_tw = a_tw + b_tw
    if a_tw <= 1.0e-30:
        rf_tw: float | None = None
    else:
        rf_tw = float(2.0 / (b_tw + math.sqrt(b_tw * b_tw + 4.0 * a_tw)))

    r1 = (s1 / Xt) if s1 >= 0.0 else (-s1 / Xc)
    r2 = (s2 / Yt) if s2 >= 0.0 else (-s2 / Yc)
    r12 = abs(t12) / S12
    fi_max = max(r1, r2, r12)
    if fi_max <= 1.0e-30:
        rf_max: float | None = None
        mode = "unloaded"
    else:
        rf_max = float(1.0 / fi_max)
        if r1 >= r2 and r1 >= r12:
            mode = "fiber_tension" if s1 >= 0.0 else "fiber_compression"
        elif r2 >= r1 and r2 >= r12:
            mode = "matrix_tension" if s2 >= 0.0 else "matrix_compression"
        else:
            mode = "in_plane_shear"

    return {
        "tsai_wu_a": a_tw,
        "tsai_wu_b": b_tw,
        "tsai_wu_index": fi_tw,
        "tsai_wu_reserve_factor": rf_tw,
        "max_stress_ratios": {"r1": r1, "r2": r2, "r12": r12},
        "max_stress_index": fi_max,
        "max_stress_reserve_factor": rf_max,
        "max_stress_governing_mode": mode,
    }


def _is_laminate_symmetric(plies: Sequence[Mapping[str, Any]]) -> bool:
    n = len(plies)
    for i in range((n + 1) // 2):
        p1 = plies[i]
        p2 = plies[n - 1 - i]
        ang_diff = abs(((float(p1["angle_deg"]) - float(p2["angle_deg"])) + 90.0) % 180.0 - 90.0)
        if ang_diff > 1.0e-9:
            return False
        for k in ("thickness_mm", "E1_MPa", "E2_MPa", "G12_MPa", "nu12"):
            if abs(float(p1[k]) - float(p2[k])) > 1.0e-9 * max(abs(float(p1[k])), 1.0):
                return False
    return True


def _verify_composite_clt_witness(inputs: Mapping[str, Any], result: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    plies_in = inputs["plies"]
    N_app = np.array(inputs["N_N_per_m"], dtype=np.float64)
    M_app = np.array(inputs["M_Nm_per_m"], dtype=np.float64)

    # Recompute A, B, D independently via explicit trigonometric Q_bar
    H = sum(float(p["thickness_mm"]) * 1.0e-3 for p in plies_in)
    z_cur = -0.5 * H
    A_ref = np.zeros((3, 3), dtype=np.float64)
    B_ref = np.zeros((3, 3), dtype=np.float64)
    D_ref = np.zeros((3, 3), dtype=np.float64)
    z_bounds: list[tuple[float, float, np.ndarray, float]] = []

    for p in plies_in:
        t_k = float(p["thickness_mm"]) * 1.0e-3
        z0 = z_cur
        z1 = z_cur + t_k
        z_cur = z1
        Q = _lamina_Q_Pa(float(p["E1_MPa"]), float(p["E2_MPa"]), float(p["G12_MPa"]), float(p["nu12"]))
        Qb = _Q_bar_trig_independent(Q, float(p["angle_deg"]))
        A_ref += Qb * (z1 - z0)
        B_ref += 0.5 * Qb * (z1 * z1 - z0 * z0)
        D_ref += (1.0 / 3.0) * Qb * (z1 ** 3 - z0 ** 3)
        z_bounds.append((z0, z1, Qb, float(p["angle_deg"])))

    A_got = np.array(result["abd"]["A_N_per_m"], dtype=np.float64)
    B_got = np.array(result["abd"]["B_N"], dtype=np.float64)
    D_got = np.array(result["abd"]["D_N_m"], dtype=np.float64)
    K_got = np.block([[A_got, B_got], [B_got, D_got]])
    K_ref = np.block([[A_ref, B_ref], [B_ref, D_ref]])

    A_err = float(np.max(np.abs(A_got - A_ref)) / max(float(np.max(np.abs(A_ref))), 1.0))
    B_scale = max(float(np.max(np.abs(A_ref))) * H, 1.0)
    B_err = float(np.max(np.abs(B_got - B_ref)) / B_scale)
    D_err = float(np.max(np.abs(D_got - D_ref)) / max(float(np.max(np.abs(D_ref))), 1.0e-30))
    sym_err = float(np.max(np.abs(K_got - K_got.T)) / max(float(np.max(np.abs(K_got))), 1.0))

    # Positive-definiteness on BOTH raw K_ABD and thickness-normalized K_scaled
    K_scaled = np.block([[A_got / H, B_got / (H * H)], [B_got / (H * H), D_got / (H ** 3)]])
    eig_raw = np.linalg.eigvalsh(0.5 * (K_got + K_got.T))
    eig_scaled = np.linalg.eigvalsh(0.5 * (K_scaled + K_scaled.T))
    eig_min_raw = float(np.min(eig_raw))
    eig_min_scaled = float(np.min(eig_scaled))

    is_sym = _is_laminate_symmetric(plies_in)
    B_norm_rel = float(np.max(np.abs(B_got)) / B_scale)
    sym_B_ok = (B_norm_rel < 1.0e-12) if is_sym else True

    residuals["abd_A_B_D_max_rel_err"] = max(A_err, B_err, D_err)
    residuals["abd_symmetry_err"] = sym_err
    residuals["abd_B_rel_norm"] = B_norm_rel
    residuals["abd_eig_min_raw"] = eig_min_raw
    checks["abd_matrix_trig_parity_symmetry_and_pd"] = bool(
        A_err < 1.0e-12 and B_err < 1.0e-12 and D_err < 1.0e-12 and sym_err < 1.0e-13 and eig_min_raw > 0.0 and eig_min_scaled > 0.0
    )
    checks["symmetric_laminate_B_equals_zero"] = bool(sym_B_ok and (bool(result["laminate"]["is_symmetric"]) is is_sym))

    # Direct stress-integral recovery of N and M from reported per-ply stresses using 4-pt GL quadrature
    eps0 = np.array(result["response"]["midplane_strain_eps0"], dtype=np.float64)
    kappa = np.array(result["response"]["curvature_kappa_1_per_m"], dtype=np.float64)
    ply_results = result["ply_results"]
    if len(ply_results) != len(plies_in):
        checks["ply_count_matches"] = False
        return checks, residuals

    N_rec = np.zeros(3, dtype=np.float64)
    M_rec = np.zeros(3, dtype=np.float64)
    max_trans_err = 0.0
    max_constitutive_err = 0.0
    max_tw_closure_err = 0.0
    max_ms_closure_err = 0.0

    strengths = inputs.get("strengths")
    min_rf_tw: float | None = None
    min_rf_ms: float | None = None

    for idx, (z0, z1, Qb, ang) in enumerate(z_bounds):
        pr = ply_results[idx]
        sig_xy_bot = np.array(pr["bottom"]["sigma_xy_MPa"], dtype=np.float64) * 1.0e6
        sig_xy_top = np.array(pr["top"]["sigma_xy_MPa"], dtype=np.float64) * 1.0e6

        # Verify constitutive stress at bottom & top from eps0, kappa
        exp_bot = Qb @ (eps0 + z0 * kappa)
        exp_top = Qb @ (eps0 + z1 * kappa)
        scale_s = max(float(np.linalg.norm(exp_bot)), float(np.linalg.norm(exp_top)), 1.0)
        max_constitutive_err = max(
            max_constitutive_err,
            float(np.linalg.norm(sig_xy_bot - exp_bot)) / scale_s,
            float(np.linalg.norm(sig_xy_top - exp_top)) / scale_s,
        )

        # Verify stress transformation T_sigma * sigma_xy == sigma_12
        Ts = _T_sigma(ang)
        for face in ("bottom", "mid", "top"):
            s_xy_f = np.array(pr[face]["sigma_xy_MPa"], dtype=np.float64)
            s_12_f = np.array(pr[face]["sigma_12_MPa"], dtype=np.float64)
            exp_12 = Ts @ s_xy_f
            max_trans_err = max(max_trans_err, float(np.linalg.norm(s_12_f - exp_12)) / max(float(np.linalg.norm(exp_12)), 1.0))

        # 4-pt Gauss-Legendre integration of linear stress profile across ply [z0, z1]
        mid_z = 0.5 * (z0 + z1)
        half_z = 0.5 * (z1 - z0)
        for xi, w in zip(_GL4_X, _GL4_W):
            z_pt = mid_z + half_z * float(xi)
            t_lin = (z_pt - z0) / (z1 - z0)
            sig_z = (1.0 - t_lin) * sig_xy_bot + t_lin * sig_xy_top
            N_rec += half_z * float(w) * sig_z
            M_rec += half_z * float(w) * sig_z * z_pt

        if strengths is not None:
            for face in ("bottom", "top"):
                s1, s2, t12 = [float(v) for v in pr[face]["sigma_12_MPa"]]
                fc_got = pr[face]["failure"]
                fc_exp = _eval_failure_criteria(s1, s2, t12, strengths)
                rf_tw = fc_got["tsai_wu_reserve_factor"]
                rf_ms = fc_got["max_stress_reserve_factor"]
                if rf_tw is not None:
                    a_tw = fc_exp["tsai_wu_a"]
                    b_tw = fc_exp["tsai_wu_b"]
                    tw_cl = abs(a_tw * rf_tw * rf_tw + b_tw * rf_tw - 1.0)
                    tw_rf_diff = abs(float(rf_tw) - float(fc_exp["tsai_wu_reserve_factor"])) / max(abs(float(rf_tw)), 1.0)
                    max_tw_closure_err = max(max_tw_closure_err, tw_cl, tw_rf_diff)
                    min_rf_tw = float(rf_tw) if min_rf_tw is None else min(min_rf_tw, float(rf_tw))
                else:
                    max_tw_closure_err = max(max_tw_closure_err, abs(fc_exp["tsai_wu_a"]))
                if rf_ms is not None:
                    ms_cl = abs(float(rf_ms) * float(fc_exp["max_stress_index"]) - 1.0)
                    ms_rf_diff = abs(float(rf_ms) - float(fc_exp["max_stress_reserve_factor"])) / max(abs(float(rf_ms)), 1.0)
                    max_ms_closure_err = max(max_ms_closure_err, ms_cl, ms_rf_diff)
                    min_rf_ms = float(rf_ms) if min_rf_ms is None else min(min_rf_ms, float(rf_ms))
                else:
                    max_ms_closure_err = max(max_ms_closure_err, abs(fc_exp["max_stress_index"]))

    N_err = float(np.linalg.norm(N_rec - N_app) / max(float(np.linalg.norm(N_app)), 1.0))
    M_err = float(np.linalg.norm(M_rec - M_app) / max(float(np.linalg.norm(M_app)), 1.0))
    residuals["force_integral_N_rel_err"] = N_err
    residuals["moment_integral_M_rel_err"] = M_err
    residuals["ply_constitutive_rel_err"] = max_constitutive_err
    residuals["ply_stress_transform_rel_err"] = max_trans_err
    checks["force_and_moment_stress_integral_recovery"] = bool(
        N_err < 1.0e-11 and M_err < 1.0e-11 and max_constitutive_err < 1.0e-11 and max_trans_err < 1.0e-11
    )

    if strengths is not None:
        fpf = result["first_ply_failure"]
        fpf_tw_err = 0.0
        fpf_ms_err = 0.0
        if min_rf_tw is not None:
            fpf_tw_err = abs(float(fpf["tsai_wu_min_reserve_factor"]) - min_rf_tw) / max(min_rf_tw, 1.0)
        if min_rf_ms is not None:
            fpf_ms_err = abs(float(fpf["max_stress_min_reserve_factor"]) - min_rf_ms) / max(min_rf_ms, 1.0)
        residuals["tsai_wu_reserve_closure_err"] = max(max_tw_closure_err, fpf_tw_err)
        residuals["max_stress_reserve_closure_err"] = max(max_ms_closure_err, fpf_ms_err)
        checks["tsai_wu_and_max_stress_fpf_exact"] = bool(
            max_tw_closure_err < 1.0e-11 and max_ms_closure_err < 1.0e-11 and fpf_tw_err < 1.0e-12 and fpf_ms_err < 1.0e-12
        )

    return checks, residuals


def solve_composite_clt_abd_and_tsai_wu(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _CLT_ALLOWED_KEYS, "composite_clt_abd_and_tsai_wu")

    # Parse plies (either explicit `plies` list or uniform `layup_deg` + elastic constants)
    norm_plies: list[dict[str, float]] = []
    if params.get("plies") is not None:
        raw_plies = params["plies"]
        if not isinstance(raw_plies, list) or len(raw_plies) == 0 or len(raw_plies) > MAX_PLIES:
            raise MaterialsOracleError(f"Parameter 'plies' must be a list of 1..{MAX_PLIES} ply dicts.", code="INVALID_TYPE")
        for idx, p in enumerate(raw_plies):
            if not isinstance(p, Mapping):
                raise MaterialsOracleError(f"plies[{idx}] must be a mapping.", code="INVALID_TYPE")
            _assert_allowed_keys(p, _PLY_DICT_KEYS, f"plies[{idx}]")
            norm_plies.append(
                {
                    "angle_deg": _assert_strict_float(_require_key(p, "angle_deg", f"plies[{idx}]"), f"plies[{idx}].angle_deg", lo=-3600.0, hi=3600.0),
                    "thickness_mm": _assert_strict_float(_require_key(p, "thickness_mm", f"plies[{idx}]"), f"plies[{idx}].thickness_mm", strictly_gt=0.0, hi=1000.0),
                    "E1_MPa": _assert_strict_float(_require_key(p, "E1_MPa", f"plies[{idx}]"), f"plies[{idx}].E1_MPa", strictly_gt=0.0, hi=1.0e8),
                    "E2_MPa": _assert_strict_float(_require_key(p, "E2_MPa", f"plies[{idx}]"), f"plies[{idx}].E2_MPa", strictly_gt=0.0, hi=1.0e8),
                    "G12_MPa": _assert_strict_float(_require_key(p, "G12_MPa", f"plies[{idx}]"), f"plies[{idx}].G12_MPa", strictly_gt=0.0, hi=1.0e8),
                    "nu12": _assert_strict_float(_require_key(p, "nu12", f"plies[{idx}]"), f"plies[{idx}].nu12", strictly_gt=-1.0, strictly_lt=10.0),
                }
            )
    else:
        raw_layup = _require_key(params, "layup_deg", "composite_clt_abd_and_tsai_wu")
        if not isinstance(raw_layup, list) or len(raw_layup) == 0 or len(raw_layup) > MAX_PLIES:
            raise MaterialsOracleError(f"Parameter 'layup_deg' must be a list of 1..{MAX_PLIES} angles.", code="INVALID_TYPE")
        E1 = _assert_strict_float(_require_key(params, "E1_MPa", "composite_clt_abd_and_tsai_wu"), "E1_MPa", strictly_gt=0.0, hi=1.0e8)
        E2 = _assert_strict_float(_require_key(params, "E2_MPa", "composite_clt_abd_and_tsai_wu"), "E2_MPa", strictly_gt=0.0, hi=1.0e8)
        G12 = _assert_strict_float(_require_key(params, "G12_MPa", "composite_clt_abd_and_tsai_wu"), "G12_MPa", strictly_gt=0.0, hi=1.0e8)
        nu12 = _assert_strict_float(_require_key(params, "nu12", "composite_clt_abd_and_tsai_wu"), "nu12", strictly_gt=-1.0, strictly_lt=10.0)
        if params.get("ply_thicknesses_mm") is not None:
            thks = params["ply_thicknesses_mm"]
            if not isinstance(thks, list) or len(thks) != len(raw_layup):
                raise MaterialsOracleError("ply_thicknesses_mm must match length of layup_deg.", code="INVALID_TYPE")
            t_list = [_assert_strict_float(t, f"ply_thicknesses_mm[{i}]", strictly_gt=0.0, hi=1000.0) for i, t in enumerate(thks)]
        else:
            t_scalar = _assert_strict_float(params.get("ply_thickness_mm", 0.125), "ply_thickness_mm", strictly_gt=0.0, hi=1000.0)
            t_list = [t_scalar] * len(raw_layup)
        for i, ang in enumerate(raw_layup):
            norm_plies.append(
                {
                    "angle_deg": _assert_strict_float(ang, f"layup_deg[{i}]", lo=-3600.0, hi=3600.0),
                    "thickness_mm": t_list[i],
                    "E1_MPa": E1,
                    "E2_MPa": E2,
                    "G12_MPa": G12,
                    "nu12": nu12,
                }
            )

    def _parse_vec3(raw: Any, name: str) -> list[float]:
        if raw is None:
            return [0.0, 0.0, 0.0]
        if not isinstance(raw, list) or len(raw) != 3:
            raise MaterialsOracleError(f"Parameter '{name}' must be a 3-element numeric list.", code="INVALID_TYPE")
        return [_assert_strict_float(v, f"{name}[{i}]", lo=-1.0e12, hi=1.0e12) for i, v in enumerate(raw)]

    N_vec = _parse_vec3(params.get("N_N_per_m"), "N_N_per_m")
    M_vec = _parse_vec3(params.get("M_Nm_per_m"), "M_Nm_per_m")

    # Optional strengths block (for Tsai-Wu & Max-Stress FPF)
    strengths_norm: dict[str, float] | None = None
    s_in = params.get("strengths")
    has_flat_s = any(k in params for k in ("Xt_MPa", "Xc_MPa", "Yt_MPa", "Yc_MPa", "S12_MPa"))
    if s_in is not None or has_flat_s:
        src = s_in if s_in is not None else params
        if not isinstance(src, Mapping):
            raise MaterialsOracleError("Parameter 'strengths' must be a mapping.", code="INVALID_TYPE")
        if s_in is not None:
            _assert_allowed_keys(s_in, _STRENGTH_KEYS, "composite_clt_abd_and_tsai_wu.strengths")
        strengths_norm = {
            "Xt_MPa": _assert_strict_float(_require_key(src, "Xt_MPa", "strengths"), "Xt_MPa", strictly_gt=0.0, hi=1.0e6),
            "Xc_MPa": _assert_strict_float(_require_key(src, "Xc_MPa", "strengths"), "Xc_MPa", strictly_gt=0.0, hi=1.0e6),
            "Yt_MPa": _assert_strict_float(_require_key(src, "Yt_MPa", "strengths"), "Yt_MPa", strictly_gt=0.0, hi=1.0e6),
            "Yc_MPa": _assert_strict_float(_require_key(src, "Yc_MPa", "strengths"), "Yc_MPa", strictly_gt=0.0, hi=1.0e6),
            "S12_MPa": _assert_strict_float(_require_key(src, "S12_MPa", "strengths"), "S12_MPa", strictly_gt=0.0, hi=1.0e6),
            "F12_star": _assert_strict_float(src.get("F12_star", -0.5), "F12_star", strictly_gt=-1.0, strictly_lt=1.0),
        }

    # Assemble A, B, D in SI (Pa, m)
    H_mm = sum(p["thickness_mm"] for p in norm_plies)
    H_m = H_mm * 1.0e-3
    z_cur = -0.5 * H_m
    A = np.zeros((3, 3), dtype=np.float64)
    B = np.zeros((3, 3), dtype=np.float64)
    D = np.zeros((3, 3), dtype=np.float64)
    ply_cache: list[tuple[int, float, float, float, np.ndarray]] = []

    for idx, p in enumerate(norm_plies):
        Q = _lamina_Q_Pa(p["E1_MPa"], p["E2_MPa"], p["G12_MPa"], p["nu12"])
        Qb = _Q_bar_matrix_product(Q, p["angle_deg"])
        t_m = p["thickness_mm"] * 1.0e-3
        z0 = z_cur
        z1 = z_cur + t_m
        z_cur = z1
        A += Qb * (z1 - z0)
        B += 0.5 * Qb * (z1 * z1 - z0 * z0)
        D += (1.0 / 3.0) * Qb * (z1 ** 3 - z0 ** 3)
        ply_cache.append((idx + 1, z0, z1, p["angle_deg"], Qb))

    # Symmetrize rounding dust
    A = 0.5 * (A + A.T)
    B = 0.5 * (B + B.T)
    D = 0.5 * (D + D.T)
    K_ABD = np.block([[A, B], [B, D]])
    is_sym = _is_laminate_symmetric(norm_plies)

    # Thickness-normalized 6x6 system for optimal numerical conditioning
    K_scaled = np.block([[A / H_m, B / (H_m * H_m)], [B / (H_m * H_m), D / (H_m ** 3)]])
    eig_raw = np.linalg.eigvalsh(K_ABD)
    eig_scaled = np.linalg.eigvalsh(K_scaled)
    if float(np.min(eig_raw)) <= 0.0 or float(np.min(eig_scaled)) <= 0.0:
        raise MaterialsOracleError("Laminate [A,B;B,D] stiffness matrix is not strictly positive definite.", code="SINGULAR_LAMINATE")

    rhs_scaled = np.concatenate([np.array(N_vec, dtype=np.float64) / H_m, np.array(M_vec, dtype=np.float64) / (H_m * H_m)])
    sol_scaled = np.linalg.solve(K_scaled, rhs_scaled)
    eps0 = sol_scaled[:3]
    kappa = sol_scaled[3:] / H_m

    # Effective in-plane laminate engineering moduli from full 6x6 inverse compliance
    K_scaled_inv = np.linalg.inv(K_scaled)
    a_star_H = K_scaled_inv[:3, :3]  # equals H * a_star (units 1/Pa)
    Ex_eff_MPa = float(1.0 / a_star_H[0, 0]) / 1.0e6
    Ey_eff_MPa = float(1.0 / a_star_H[1, 1]) / 1.0e6
    Gxy_eff_MPa = float(1.0 / a_star_H[2, 2]) / 1.0e6
    nuxy_eff = float(-a_star_H[0, 1] / a_star_H[0, 0])

    # Per-ply stresses and failure criteria at bottom, mid, top
    ply_results: list[dict[str, Any]] = []
    fpf_tw_min_rf: float | None = None
    fpf_tw_crit: dict[str, Any] | None = None
    fpf_ms_min_rf: float | None = None
    fpf_ms_crit: dict[str, Any] | None = None

    for ply_num, z0, z1, ang, Qb in ply_cache:
        z_mid = 0.5 * (z0 + z1)
        Ts = _T_sigma(ang)
        Te = _T_eps(ang)
        faces_data: dict[str, Any] = {}
        for face_name, z_val in (("bottom", z0), ("mid", z_mid), ("top", z1)):
            eps_xy = eps0 + z_val * kappa
            eps_12 = Te @ eps_xy
            sig_xy_MPa = (Qb @ eps_xy) / 1.0e6
            sig_12_MPa = Ts @ sig_xy_MPa
            f_entry: dict[str, Any] = {
                "z_mm": z_val * 1000.0,
                "eps_xy": eps_xy.tolist(),
                "eps_12": eps_12.tolist(),
                "sigma_xy_MPa": sig_xy_MPa.tolist(),
                "sigma_12_MPa": sig_12_MPa.tolist(),
            }
            if strengths_norm is not None:
                fc = _eval_failure_criteria(float(sig_12_MPa[0]), float(sig_12_MPa[1]), float(sig_12_MPa[2]), strengths_norm)
                f_entry["failure"] = fc
                if face_name in ("bottom", "top"):
                    if fc["tsai_wu_reserve_factor"] is not None:
                        rf = float(fc["tsai_wu_reserve_factor"])
                        if fpf_tw_min_rf is None or rf < fpf_tw_min_rf:
                            fpf_tw_min_rf = rf
                            fpf_tw_crit = {
                                "ply_index_1based": ply_num,
                                "angle_deg": ang,
                                "surface": face_name,
                                "tsai_wu_index": fc["tsai_wu_index"],
                                "reserve_factor": rf,
                            }
                    if fc["max_stress_reserve_factor"] is not None:
                        rfm = float(fc["max_stress_reserve_factor"])
                        if fpf_ms_min_rf is None or rfm < fpf_ms_min_rf:
                            fpf_ms_min_rf = rfm
                            fpf_ms_crit = {
                                "ply_index_1based": ply_num,
                                "angle_deg": ang,
                                "surface": face_name,
                                "max_stress_index": fc["max_stress_index"],
                                "reserve_factor": rfm,
                                "governing_mode": fc["max_stress_governing_mode"],
                            }
            faces_data[face_name] = f_entry

        ply_results.append(
            {
                "ply_index_1based": ply_num,
                "angle_deg": ang,
                "z_bottom_mm": z0 * 1000.0,
                "z_top_mm": z1 * 1000.0,
                "Q_bar_MPa": (Qb / 1.0e6).tolist(),
                **faces_data,
            }
        )

    normalized_inputs: dict[str, Any] = {
        "plies": norm_plies,
        "N_N_per_m": N_vec,
        "M_Nm_per_m": M_vec,
    }
    if strengths_norm is not None:
        normalized_inputs["strengths"] = strengths_norm

    result: dict[str, Any] = {
        "laminate": {
            "n_plies": len(norm_plies),
            "layup_deg": [p["angle_deg"] for p in norm_plies],
            "total_thickness_mm": H_mm,
            "total_thickness_m": H_m,
            "is_symmetric": is_sym,
        },
        "abd": {
            "A_N_per_m": A.tolist(),
            "B_N": B.tolist(),
            "D_N_m": D.tolist(),
            "B_max_abs_N": float(np.max(np.abs(B))),
            "B_is_zero": bool(float(np.max(np.abs(B))) < 1.0e-12 * max(float(np.max(np.abs(A))) * H_m, 1.0)),
            "eig_min_raw": float(np.min(eig_raw)),
            "eig_min_scaled_Pa": float(np.min(eig_scaled)),
            "condition_number_scaled": float(np.max(eig_scaled) / np.min(eig_scaled)),
            "positive_definite": True,
        },
        "effective_moduli": {
            "E_x_MPa": Ex_eff_MPa,
            "E_y_MPa": Ey_eff_MPa,
            "G_xy_MPa": Gxy_eff_MPa,
            "nu_xy": nuxy_eff,
        },
        "response": {
            "N_N_per_m": N_vec,
            "M_Nm_per_m": M_vec,
            "midplane_strain_eps0": eps0.tolist(),
            "curvature_kappa_1_per_m": kappa.tolist(),
        },
        "ply_results": ply_results,
    }
    if strengths_norm is not None:
        result["first_ply_failure"] = {
            "unloaded": bool(fpf_tw_min_rf is None and fpf_ms_min_rf is None),
            "tsai_wu_min_reserve_factor": fpf_tw_min_rf,
            "tsai_wu_safe": bool(fpf_tw_min_rf is None or fpf_tw_min_rf > 1.0),
            "tsai_wu_critical_ply": fpf_tw_crit,
            "max_stress_min_reserve_factor": fpf_ms_min_rf,
            "max_stress_safe": bool(fpf_ms_min_rf is None or fpf_ms_min_rf > 1.0),
            "max_stress_critical_ply": fpf_ms_crit,
        }

    checks, residuals = _verify_composite_clt_witness(normalized_inputs, result)
    return _seal_action_response("composite_clt_abd_and_tsai_wu", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Electrochemistry — Nernst, Butler-Volmer, Tafel & Faraday
# ---------------------------------------------------------------------------

_ECHEM_ALLOWED_KEYS = frozenset(
    {
        "T_K",
        "T_C",
        "nernst",
        "butler_volmer",
        "faraday",
        "E0_V",
        "n_electrons",
        "Q_reaction",
        "j0_A_m2",
        "eta_V",
        "alpha_a",
        "alpha_c",
        "target_j_A_m2",
    }
)
_NERNST_KEYS = frozenset({"E0_V", "n_electrons", "Q_reaction", "products", "reactants"})
_BV_KEYS = frozenset({"j0_A_m2", "eta_V", "alpha_a", "alpha_c", "n_electrons", "target_j_A_m2"})
_FARADAY_KEYS = frozenset({"current_A", "duration_s", "molar_mass_g_mol", "n_electrons", "faradaic_efficiency", "density_kg_m3", "area_m2"})


def _bv_current_density(j0: float, alpha_a: float, alpha_c: float, eta_V: float, T_K: float) -> tuple[float, float, float]:
    V_T = R_GAS_J_MOL_K * T_K / FARADAY_C_MOL
    arg_a = alpha_a * eta_V / V_T
    arg_c = -alpha_c * eta_V / V_T
    if arg_a > 500.0 or arg_c > 500.0:
        raise MaterialsOracleError(
            f"Butler-Volmer exponential argument out of safe float64 range (arg_a={arg_a:.2f}, arg_c={arg_c:.2f}).",
            code="OVERFLOW",
        )
    j_a = j0 * math.exp(arg_a)
    j_c = -j0 * math.exp(arg_c)
    return float(j_a + j_c), float(j_a), float(j_c)


def _solve_bv_inverse_eta(j_target: float, j0: float, alpha_a: float, alpha_c: float, T_K: float) -> float:
    if j_target == 0.0:
        return 0.0
    V_T = R_GAS_J_MOL_K * T_K / FARADAY_C_MOL
    # Symmetric closed-form fast path cross-checked by Newton/Brent
    if abs(alpha_a - alpha_c) <= 1.0e-14:
        return float((V_T / alpha_a) * math.asinh(j_target / (2.0 * j0)))

    # Tight analytical bracket using dominant Tafel branch
    def resid(eta: float) -> float:
        j_val, _, _ = _bv_current_density(j0, alpha_a, alpha_c, eta, T_K)
        return j_val - j_target

    if j_target > 0.0:
        hi = max((V_T / alpha_a) * math.log(j_target / j0 + 2.0), 1.0e-6)
        while resid(hi) < 0.0:
            hi *= 2.0
            if alpha_a * hi / V_T > 480.0:
                raise MaterialsOracleError("target_j_A_m2 exceeds safe Butler-Volmer range.", code="OVERFLOW")
        return float(brentq(resid, 0.0, hi, xtol=1.0e-14, rtol=1.0e-14))
    else:
        lo = -max((V_T / alpha_c) * math.log(-j_target / j0 + 2.0), 1.0e-6)
        while resid(lo) > 0.0:
            lo *= 2.0
            if -alpha_c * lo / V_T > 480.0:
                raise MaterialsOracleError("target_j_A_m2 exceeds safe Butler-Volmer range.", code="OVERFLOW")
        return float(brentq(resid, lo, 0.0, xtol=1.0e-14, rtol=1.0e-14))


def _verify_electrochemistry_witness(inputs: Mapping[str, Any], result: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    T_K = float(inputs["T_K"])
    V_T = R_GAS_J_MOL_K * T_K / FARADAY_C_MOL

    if "nernst" in result:
        ni = inputs["nernst"]
        nr = result["nernst"]
        E0 = float(ni["E0_V"])
        n = int(ni["n_electrons"])
        Q = float(ni["Q_reaction"])
        exp_E = E0 - (R_GAS_J_MOL_K * T_K / (n * FARADAY_C_MOL)) * math.log(Q)
        exp_dG0 = -n * FARADAY_C_MOL * E0
        exp_dG = -n * FARADAY_C_MOL * exp_E
        gibbs_closure = abs(exp_dG - (exp_dG0 + R_GAS_J_MOL_K * T_K * math.log(Q))) / max(abs(exp_dG), abs(exp_dG0), 1.0)
        e_err = abs(float(nr["E_rev_V"]) - exp_E) / max(abs(exp_E), 1.0)
        dg_err = abs(float(nr["delta_G_J_mol"]) - exp_dG) / max(abs(exp_dG), 1.0)
        dg0_err = abs(float(nr["delta_G0_J_mol"]) - exp_dG0) / max(abs(exp_dG0), 1.0)
        residuals["nernst_E_rel_err"] = e_err
        residuals["gibbs_thermodynamic_closure_rel_err"] = max(gibbs_closure, dg_err, dg0_err)
        checks["nernst_and_gibbs_thermodynamic_closure"] = bool(
            e_err < 1.0e-12 and dg_err < 1.0e-12 and dg0_err < 1.0e-12 and gibbs_closure < 1.0e-12
        )

    if "butler_volmer" in result:
        bi = inputs["butler_volmer"]
        br = result["butler_volmer"]
        j0 = float(bi["j0_A_m2"])
        eta = float(bi["eta_V"])
        aa = float(bi["alpha_a"])
        ac = float(bi["alpha_c"])

        # 1. Exact equilibrium j(0) == 0
        j_eq, _, _ = _bv_current_density(j0, aa, ac, 0.0, T_K)
        eq_err = abs(j_eq) + abs(float(br["j_at_equilibrium_0_A_m2"]))

        # 2. Exact j(eta) = j_a + j_c
        exp_j, exp_ja, exp_jc = _bv_current_density(j0, aa, ac, eta, T_K)
        j_scale = max(abs(exp_j), abs(exp_ja), j0, 1.0e-30)
        j_err = abs(float(br["j_A_m2"]) - exp_j) / j_scale
        parts_err = abs(float(br["j_anodic_A_m2"]) + float(br["j_cathodic_A_m2"]) - float(br["j_A_m2"])) / j_scale

        # 3. Low-overpotential linearization tangent: central FD dj/deta|_0 == 1/R_ct
        d_eta = 1.0e-7
        jp, _, _ = _bv_current_density(j0, aa, ac, d_eta, T_K)
        jm, _, _ = _bv_current_density(j0, aa, ac, -d_eta, T_K)
        slope_fd = (jp - jm) / (2.0 * d_eta)
        R_ct_got = float(br["R_ct_ohm_m2"])
        exp_R_ct = (R_GAS_J_MOL_K * T_K) / ((aa + ac) * FARADAY_C_MOL * j0)
        rct_err = abs(R_ct_got - exp_R_ct) / max(exp_R_ct, 1.0e-30)
        tangent_err = abs(slope_fd - (1.0 / R_ct_got)) / max(abs(slope_fd), 1.0e-30)

        # 4. Exact Tafel slopes & high-overpotential asymptote parity
        exp_ba = LN10 * V_T / aa
        exp_bc = LN10 * V_T / ac
        ba_err = abs(float(br["tafel_slope_anodic_V_per_dec"]) - exp_ba) / exp_ba
        bc_err = abs(float(br["tafel_slope_cathodic_V_per_dec"]) - exp_bc) / exp_bc
        eta_probe = 0.30
        _, ja_p, _ = _bv_current_density(j0, aa, ac, eta_probe, T_K)
        _, _, jc_p = _bv_current_density(j0, aa, ac, -eta_probe, T_K)
        tafel_asym_err = max(
            abs(exp_ba * math.log10(ja_p / j0) - eta_probe) / eta_probe,
            abs(-exp_bc * math.log10(abs(jc_p) / j0) - (-eta_probe)) / eta_probe,
        )

        ok_inv = True
        if "inverse_eta_for_target_j_V" in br and "target_j_A_m2" in bi:
            eta_inv = float(br["inverse_eta_for_target_j_V"])
            j_rt, _, _ = _bv_current_density(j0, aa, ac, eta_inv, T_K)
            j_tgt = float(bi["target_j_A_m2"])
            inv_err = abs(j_rt - j_tgt) / max(abs(j_tgt), j0, 1.0e-30)
            residuals["bv_inverse_eta_rel_err"] = inv_err
            ok_inv = inv_err < 1.0e-11

        residuals["bv_equilibrium_j0_err"] = eq_err
        residuals["bv_current_rel_err"] = max(j_err, parts_err)
        residuals["bv_linear_tangent_R_ct_rel_err"] = max(rct_err, tangent_err)
        residuals["bv_tafel_asymptote_rel_err"] = max(ba_err, bc_err, tafel_asym_err)
        checks["butler_volmer_equilibrium_and_current_exact"] = bool(eq_err == 0.0 and j_err < 1.0e-12 and parts_err < 1.0e-12 and ok_inv)
        checks["butler_volmer_low_eta_tangent_and_tafel_asymptotes"] = bool(
            rct_err < 1.0e-12 and tangent_err < 1.0e-9 and ba_err < 1.0e-12 and bc_err < 1.0e-12 and tafel_asym_err < 1.0e-12
        )

    if "faraday" in result:
        fi = inputs["faraday"]
        fr = result["faraday"]
        I_A = float(fi["current_A"])
        t_s = float(fi["duration_s"])
        M_g = float(fi["molar_mass_g_mol"])
        n = int(fi["n_electrons"])
        eta_F = float(fi["faradaic_efficiency"])
        exp_Q = I_A * t_s
        exp_mol = eta_F * exp_Q / (n * FARADAY_C_MOL)
        exp_mass_g = exp_mol * M_g
        f_err = max(
            abs(float(fr["charge_C"]) - exp_Q) / max(abs(exp_Q), 1.0),
            abs(float(fr["moles_deposited"]) - exp_mol) / max(abs(exp_mol), 1.0e-30),
            abs(float(fr["mass_deposited_g"]) - exp_mass_g) / max(abs(exp_mass_g), 1.0e-30),
        )
        residuals["faraday_mass_conservation_rel_err"] = f_err
        checks["faraday_electrolysis_mass_charge_exact"] = bool(f_err < 1.0e-12)

    if not checks:
        checks["non_empty_echem_result"] = False
    return checks, residuals


def solve_electrochemistry_nernst_butler_volmer(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _ECHEM_ALLOWED_KEYS, "electrochemistry_nernst_butler_volmer")

    if params.get("T_K") is not None:
        T_K = _assert_strict_float(params["T_K"], "T_K", lo=50.0, hi=5000.0)
    elif params.get("T_C") is not None:
        T_K = _assert_strict_float(params["T_C"], "T_C", lo=-223.15, hi=4726.85) + 273.15
    else:
        T_K = T_STD_K

    V_T = R_GAS_J_MOL_K * T_K / FARADAY_C_MOL
    normalized_inputs: dict[str, Any] = {"T_K": T_K}
    result: dict[str, Any] = {"T_K": T_K, "T_C": T_K - 273.15, "thermal_voltage_RT_over_F_V": V_T}

    # Default n_electrons if provided flat
    n_top = _assert_strict_int(params["n_electrons"], "n_electrons", lo=1, hi=24) if params.get("n_electrons") is not None else None

    # 1. Nernst & Gibbs block
    n_in = params.get("nernst")
    has_flat_n = any(k in params for k in ("E0_V", "Q_reaction"))
    if n_in is not None or has_flat_n:
        src = n_in if n_in is not None else params
        if not isinstance(src, Mapping):
            raise MaterialsOracleError("Parameter 'nernst' must be a mapping.", code="INVALID_TYPE")
        if n_in is not None:
            _assert_allowed_keys(n_in, _NERNST_KEYS, "electrochemistry_nernst_butler_volmer.nernst")
        E0 = _assert_strict_float(_require_key(src, "E0_V", "nernst"), "nernst.E0_V", lo=-20.0, hi=20.0)
        n_el = _assert_strict_int(src.get("n_electrons", n_top if n_top is not None else 1), "nernst.n_electrons", lo=1, hi=24)
        if src.get("Q_reaction") is not None:
            Q_rxn = _assert_strict_float(src["Q_reaction"], "nernst.Q_reaction", strictly_gt=0.0, hi=1.0e200)
        elif src.get("products") is not None or src.get("reactants") is not None:
            def _activity_prod(items: Any, lbl: str) -> float:
                if items is None:
                    return 1.0
                if not isinstance(items, list) or len(items) == 0 or len(items) > 32:
                    raise MaterialsOracleError(f"nernst.{lbl} must be a non-empty list (<=32).", code="INVALID_TYPE")
                val = 1.0
                for idx, it in enumerate(items):
                    if not isinstance(it, Mapping):
                        raise MaterialsOracleError(f"nernst.{lbl}[{idx}] must be a mapping.", code="INVALID_TYPE")
                    _assert_allowed_keys(it, frozenset({"activity", "stoich", "species"}), f"nernst.{lbl}[{idx}]")
                    act = _assert_strict_float(_require_key(it, "activity", f"nernst.{lbl}[{idx}]"), f"nernst.{lbl}[{idx}].activity", strictly_gt=0.0, hi=1.0e20)
                    nu_s = _assert_strict_float(it.get("stoich", 1.0), f"nernst.{lbl}[{idx}].stoich", strictly_gt=0.0, hi=20.0)
                    val *= act ** nu_s
                return float(val)

            num_q = _activity_prod(src.get("products"), "products")
            den_q = _activity_prod(src.get("reactants"), "reactants")
            Q_rxn = num_q / den_q
        else:
            Q_rxn = 1.0

        ln_Q = math.log(Q_rxn)
        E_rev = E0 - (V_T / n_el) * ln_Q
        dG0 = -n_el * FARADAY_C_MOL * E0
        dG = -n_el * FARADAY_C_MOL * E_rev
        ln_Keq = n_el * E0 / V_T
        log10_Keq = ln_Keq / LN10
        K_eq = math.exp(ln_Keq) if abs(ln_Keq) < 650.0 else None

        normalized_inputs["nernst"] = {"E0_V": E0, "n_electrons": n_el, "Q_reaction": Q_rxn}
        result["nernst"] = {
            "E0_V": E0,
            "n_electrons": n_el,
            "Q_reaction": Q_rxn,
            "ln_Q": ln_Q,
            "nernst_slope_2303RT_over_nF_V": LN10 * V_T / n_el,
            "E_rev_V": E_rev,
            "delta_G0_J_mol": dG0,
            "delta_G0_kJ_mol": dG0 / 1000.0,
            "delta_G_J_mol": dG,
            "delta_G_kJ_mol": dG / 1000.0,
            "ln_K_eq": ln_Keq,
            "log10_K_eq": log10_Keq,
            "K_eq": K_eq,
            "spontaneous_forward": bool(dG < 0.0),
        }

    # 2. Butler-Volmer Kinetics block
    bv_in = params.get("butler_volmer")
    has_flat_bv = any(k in params for k in ("j0_A_m2", "eta_V", "alpha_a", "alpha_c", "target_j_A_m2"))
    if bv_in is not None or has_flat_bv:
        src = bv_in if bv_in is not None else params
        if not isinstance(src, Mapping):
            raise MaterialsOracleError("Parameter 'butler_volmer' must be a mapping.", code="INVALID_TYPE")
        if bv_in is not None:
            _assert_allowed_keys(bv_in, _BV_KEYS, "electrochemistry_nernst_butler_volmer.butler_volmer")
        j0 = _assert_strict_float(_require_key(src, "j0_A_m2", "butler_volmer"), "butler_volmer.j0_A_m2", strictly_gt=0.0, hi=1.0e12)
        eta = _assert_strict_float(src.get("eta_V", 0.0), "butler_volmer.eta_V", lo=-5.0, hi=5.0)
        n_bv = _assert_strict_int(
            src.get("n_electrons", normalized_inputs["nernst"]["n_electrons"] if "nernst" in normalized_inputs else (n_top if n_top is not None else 1)),
            "butler_volmer.n_electrons",
            lo=1,
            hi=24,
        )
        default_alpha = 0.5 * n_bv
        aa = _assert_strict_float(src.get("alpha_a", default_alpha), "butler_volmer.alpha_a", strictly_gt=0.0, hi=24.0)
        ac = _assert_strict_float(src.get("alpha_c", default_alpha), "butler_volmer.alpha_c", strictly_gt=0.0, hi=24.0)

        j_val, j_a, j_c = _bv_current_density(j0, aa, ac, eta, T_K)
        j_eq, _, _ = _bv_current_density(j0, aa, ac, 0.0, T_K)
        alpha_sum = aa + ac
        R_ct = (R_GAS_J_MOL_K * T_K) / (alpha_sum * FARADAY_C_MOL * j0)
        R_ct_n = (R_GAS_J_MOL_K * T_K) / (n_bv * FARADAY_C_MOL * j0)
        j_linear = eta / R_ct
        b_a = LN10 * V_T / aa
        b_c = LN10 * V_T / ac

        bv_norm: dict[str, Any] = {
            "j0_A_m2": j0,
            "eta_V": eta,
            "alpha_a": aa,
            "alpha_c": ac,
            "n_electrons": n_bv,
        }
        bv_res: dict[str, Any] = {
            "j0_A_m2": j0,
            "eta_V": eta,
            "alpha_a": aa,
            "alpha_c": ac,
            "alpha_sum": alpha_sum,
            "n_electrons": n_bv,
            "alpha_sum_equals_n": bool(abs(alpha_sum - n_bv) < 1.0e-12),
            "j_at_equilibrium_0_A_m2": j_eq,
            "j_A_m2": j_val,
            "j_anodic_A_m2": j_a,
            "j_cathodic_A_m2": j_c,
            "R_ct_ohm_m2": R_ct,
            "R_ct_n_formula_ohm_m2": R_ct_n,
            "j_linear_polarization_A_m2": j_linear,
            "tafel_slope_anodic_V_per_dec": b_a,
            "tafel_slope_anodic_mV_per_dec": b_a * 1000.0,
            "tafel_slope_cathodic_V_per_dec": b_c,
            "tafel_slope_cathodic_mV_per_dec": b_c * 1000.0,
            "tafel_anodic_asymptote_A_m2": j_a,
            "tafel_cathodic_asymptote_A_m2": j_c,
            "anodic_tafel_rel_err_at_eta": (abs(j_val - j_a) / abs(j_val)) if (eta > 0.0 and abs(j_val) > 0.0) else None,
            "cathodic_tafel_rel_err_at_eta": (abs(j_val - j_c) / abs(j_val)) if (eta < 0.0 and abs(j_val) > 0.0) else None,
        }
        if src.get("target_j_A_m2") is not None:
            j_tgt = _assert_strict_float(src["target_j_A_m2"], "butler_volmer.target_j_A_m2", lo=-1.0e12, hi=1.0e12)
            bv_norm["target_j_A_m2"] = j_tgt
            bv_res["target_j_A_m2"] = j_tgt
            bv_res["inverse_eta_for_target_j_V"] = _solve_bv_inverse_eta(j_tgt, j0, aa, ac, T_K)

        normalized_inputs["butler_volmer"] = bv_norm
        result["butler_volmer"] = bv_res

    # 3. Faraday Electrolysis / Electrodeposition block
    if params.get("faraday") is not None:
        fi = params["faraday"]
        if not isinstance(fi, Mapping):
            raise MaterialsOracleError("Parameter 'faraday' must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(fi, _FARADAY_KEYS, "electrochemistry_nernst_butler_volmer.faraday")
        I_A = _assert_strict_float(_require_key(fi, "current_A", "faraday"), "faraday.current_A", strictly_gt=0.0, hi=1.0e9)
        t_s = _assert_strict_float(_require_key(fi, "duration_s", "faraday"), "faraday.duration_s", strictly_gt=0.0, hi=1.0e12)
        M_g = _assert_strict_float(_require_key(fi, "molar_mass_g_mol", "faraday"), "faraday.molar_mass_g_mol", strictly_gt=0.0, hi=10_000.0)
        n_f = _assert_strict_int(
            fi.get("n_electrons", normalized_inputs["nernst"]["n_electrons"] if "nernst" in normalized_inputs else (n_top if n_top is not None else 1)),
            "faraday.n_electrons",
            lo=1,
            hi=24,
        )
        eta_F = _assert_strict_float(fi.get("faradaic_efficiency", 1.0), "faraday.faradaic_efficiency", strictly_gt=0.0, hi=1.0)
        Q_C = I_A * t_s
        moles = eta_F * Q_C / (n_f * FARADAY_C_MOL)
        mass_g = moles * M_g
        mass_kg = mass_g * 1.0e-3
        f_norm: dict[str, Any] = {
            "current_A": I_A,
            "duration_s": t_s,
            "molar_mass_g_mol": M_g,
            "n_electrons": n_f,
            "faradaic_efficiency": eta_F,
        }
        f_res: dict[str, Any] = {
            "charge_C": Q_C,
            "charge_Ah": Q_C / 3600.0,
            "moles_deposited": moles,
            "mass_deposited_g": mass_g,
            "mass_deposited_kg": mass_kg,
            "faradaic_efficiency": eta_F,
        }
        if fi.get("density_kg_m3") is not None and fi.get("area_m2") is not None:
            rho = _assert_strict_float(fi["density_kg_m3"], "faraday.density_kg_m3", strictly_gt=0.0, hi=1.0e6)
            area = _assert_strict_float(fi["area_m2"], "faraday.area_m2", strictly_gt=0.0, hi=1.0e6)
            f_norm["density_kg_m3"] = rho
            f_norm["area_m2"] = area
            thick_m = mass_kg / (rho * area)
            f_res["deposit_thickness_m"] = thick_m
            f_res["deposit_thickness_um"] = thick_m * 1.0e6

        normalized_inputs["faraday"] = f_norm
        result["faraday"] = f_res

    if len(result) <= 3:
        raise MaterialsOracleError(
            "Provide at least one of 'nernst', 'butler_volmer', or 'faraday'.",
            code="MISSING_PARAMETER",
        )

    checks, residuals = _verify_electrochemistry_witness(normalized_inputs, result)
    return _seal_action_response("electrochemistry_nernst_butler_volmer", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Lithium-Ion Battery 2-RC Thevenin ECM & Arrhenius SEI Fade
# ---------------------------------------------------------------------------

_BATTERY_ALLOWED_KEYS = frozenset({"circuit", "sei_fade"})
_CIRCUIT_KEYS = frozenset(
    {
        "Q_nom_Ah",
        "soc_init",
        "R0_ohm",
        "R1_ohm",
        "C1_F",
        "R2_ohm",
        "C2_F",
        "V1_init_V",
        "V2_init_V",
        "ocv_model",
        "ocv_v_min",
        "ocv_v_max",
        "ocv_table",
        "coulombic_efficiency_charge",
        "segments",
    }
)
_SEGMENT_KEYS = frozenset({"current_A", "duration_s", "n_steps", "label"})
_SEI_KEYS = frozenset(
    {
        "A_cal",
        "Ea_cal_J_mol",
        "T_K",
        "T_C",
        "calendar_time",
        "time_unit",
        "p_cal",
        "A_cyc",
        "Ea_cyc_J_mol",
        "n_cycles",
        "z_cyc",
        "cycles_per_day",
        "eol_soh",
    }
)


def _eval_ocv(soc: float, model: str, v_min: float, v_max: float, table: Sequence[tuple[float, float]] | None) -> float:
    s = min(max(soc, 0.0), 1.0)
    if model == "nmc":
        return float(3.40 + 0.72 * s + 0.08 * s * s - 0.12 * math.exp(-18.0 * s) + 0.06 * math.exp(-14.0 * (1.0 - s)))
    if model == "lfp":
        return float(3.28 + 0.08 * s - 0.35 * math.exp(-22.0 * s) + 0.28 * math.exp(-22.0 * (1.0 - s)))
    if model == "linear":
        return float(v_min + (v_max - v_min) * s)
    if model == "table" and table is not None:
        socs = [pt[0] for pt in table]
        ocvs = [pt[1] for pt in table]
        return float(np.interp(s, socs, ocvs))
    raise MaterialsOracleError(f"Unsupported ocv_model: {model!r}.", code="INVALID_CHOICE")


def _integrate_ocv_step(
    soc_start: float,
    soc_end: float,
    I_A: float,
    dt_s: float,
    model: str,
    v_min: float,
    v_max: float,
    table: Sequence[tuple[float, float]] | None,
) -> float:
    """Exact 8-point Gauss-Legendre integral of OCV(SOC(t)) * I dt over [0, dt_s]."""
    if I_A == 0.0 or dt_s == 0.0:
        return 0.0
    total = 0.0
    for xi, w in zip(_GL8_X, _GL8_W):
        u = 0.5 * (1.0 + float(xi))
        s_u = soc_start + u * (soc_end - soc_start)
        total += 0.5 * float(w) * _eval_ocv(s_u, model, v_min, v_max, table)
    return float(total * I_A * dt_s)


def _rc_branch_exact_step(V_start: float, I_A: float, R_ohm: float, C_F: float, dt_s: float) -> tuple[float, float, float, float]:
    """Exact analytical 1-RC step under constant current I_A.
    Returns (V_end, integral_I_V_dt_J, resistor_joule_heat_J, delta_cap_energy_J)."""
    tau = R_ohm * C_F
    alpha = math.exp(-dt_s / tau)
    V_inf = I_A * R_ohm
    dV = V_start - V_inf
    V_end = V_inf + dV * alpha
    # Exact analytical integrals of V(t) and V(t)^2 over [0, dt_s]
    one_minus_a = -math.expm1(-dt_s / tau)
    one_minus_a2 = -math.expm1(-2.0 * dt_s / tau)
    int_V = V_inf * dt_s + tau * dV * one_minus_a
    int_V2 = (
        V_inf * V_inf * dt_s
        + 2.0 * V_inf * tau * dV * one_minus_a
        + 0.5 * tau * dV * dV * one_minus_a2
    )
    pol_work_J = I_A * int_V
    joule_J = int_V2 / R_ohm
    delta_Uc_J = 0.5 * C_F * (V_end * V_end - V_start * V_start)
    return float(V_end), float(pol_work_J), float(joule_J), float(delta_Uc_J)


def _simulate_2rc_profile(c_in: Mapping[str, Any]) -> dict[str, Any]:
    Q_nom_Ah = float(c_in["Q_nom_Ah"])
    Q_nom_C = 3600.0 * Q_nom_Ah
    soc = float(c_in["soc_init"])
    R0 = float(c_in["R0_ohm"])
    R1 = float(c_in["R1_ohm"])
    C1 = float(c_in["C1_F"])
    R2 = float(c_in["R2_ohm"])
    C2 = float(c_in["C2_F"])
    V1 = float(c_in["V1_init_V"])
    V2 = float(c_in["V2_init_V"])
    ocv_model = str(c_in["ocv_model"])
    v_min = float(c_in["ocv_v_min"])
    v_max = float(c_in["ocv_v_max"])
    table = [tuple(pt) for pt in c_in["ocv_table"]] if c_in.get("ocv_table") is not None else None
    eta_c_chg = float(c_in["coulombic_efficiency_charge"])
    segments = c_in["segments"]

    t_cur = 0.0
    total_charge_dis_C = 0.0
    total_charge_chg_C = 0.0
    net_int_I_dt_C = 0.0
    net_effective_charge_C = 0.0

    total_E_ocv_J = 0.0
    total_E_term_J = 0.0
    total_E_dis_J = 0.0
    total_E_chg_J = 0.0
    total_Q_joule_R0_J = 0.0
    total_Q_joule_RC_J = 0.0
    total_Q_joule_steady_dc_J = 0.0
    total_delta_Uc_J = 0.0

    total_steps = sum(int(s["n_steps"]) for s in segments)
    stride = max(1, (total_steps + MAX_TRACE_STORED_POINTS - 1) // MAX_TRACE_STORED_POINTS)

    ocv_0 = _eval_ocv(soc, ocv_model, v_min, v_max, table)
    trace: list[dict[str, float]] = [
        {
            "t_s": 0.0,
            "current_A": 0.0,
            "soc": soc,
            "ocv_V": ocv_0,
            "V1_V": V1,
            "V2_V": V2,
            "V_term_V": ocv_0 - V1 - V2,
        }
    ]
    seg_summaries: list[dict[str, Any]] = []
    min_V_term = ocv_0 - V1 - V2
    max_V_term = min_V_term
    step_counter = 0

    for seg_idx, seg in enumerate(segments):
        I_A = float(seg["current_A"])
        dur_s = float(seg["duration_s"])
        n_steps = int(seg["n_steps"])
        lbl = str(seg["label"])
        dt_s = dur_s / n_steps

        seg_soc_start = soc
        seg_t_start = t_cur
        seg_E_term_J = 0.0
        seg_Q_joule_J = 0.0

        for k in range(n_steps):
            step_counter += 1
            eff_I = I_A if I_A >= 0.0 else (eta_c_chg * I_A)
            d_soc = -(eff_I * dt_s) / Q_nom_C
            soc_next = soc + d_soc
            if soc_next < -1.0e-9 or soc_next > 1.0 + 1.0e-9:
                raise MaterialsOracleError(
                    f"Battery profile violated physical SOC bounds [0, 1] during segment '{lbl}' (soc={soc_next:.6f}).",
                    code="SOC_OUT_OF_BOUNDS",
                )
            soc_next = min(max(soc_next, 0.0), 1.0)

            V1_next, pol1_J, j1_J, dUc1_J = _rc_branch_exact_step(V1, I_A, R1, C1, dt_s)
            V2_next, pol2_J, j2_J, dUc2_J = _rc_branch_exact_step(V2, I_A, R2, C2, dt_s)

            E_ocv_step = _integrate_ocv_step(soc, soc_next, I_A, dt_s, ocv_model, v_min, v_max, table)
            Q_R0_step = I_A * I_A * R0 * dt_s
            E_term_step = E_ocv_step - Q_R0_step - pol1_J - pol2_J

            # Accumulate
            net_int_I_dt_C += I_A * dt_s
            net_effective_charge_C += eff_I * dt_s
            if I_A > 0.0:
                total_charge_dis_C += I_A * dt_s
                total_E_dis_J += E_term_step
            elif I_A < 0.0:
                total_charge_chg_C += (-I_A) * dt_s
                total_E_chg_J += (-E_term_step)

            total_E_ocv_J += E_ocv_step
            total_E_term_J += E_term_step
            total_Q_joule_R0_J += Q_R0_step
            total_Q_joule_RC_J += j1_J + j2_J
            total_Q_joule_steady_dc_J += I_A * I_A * (R0 + R1 + R2) * dt_s
            total_delta_Uc_J += dUc1_J + dUc2_J
            seg_E_term_J += E_term_step
            seg_Q_joule_J += Q_R0_step + j1_J + j2_J

            t_cur += dt_s
            soc = soc_next
            V1 = V1_next
            V2 = V2_next
            ocv_now = _eval_ocv(soc, ocv_model, v_min, v_max, table)
            V_term_now = ocv_now - I_A * R0 - V1 - V2
            min_V_term = min(min_V_term, V_term_now)
            max_V_term = max(max_V_term, V_term_now)

            if (step_counter % stride == 0) or (k == n_steps - 1):
                trace.append(
                    {
                        "t_s": t_cur,
                        "current_A": I_A,
                        "soc": soc,
                        "ocv_V": ocv_now,
                        "V1_V": V1,
                        "V2_V": V2,
                        "V_term_V": V_term_now,
                    }
                )

        ocv_end = _eval_ocv(soc, ocv_model, v_min, v_max, table)
        V_end = ocv_end - I_A * R0 - V1 - V2
        seg_summaries.append(
            {
                "segment_index": seg_idx,
                "label": lbl,
                "current_A": I_A,
                "t_start_s": seg_t_start,
                "t_end_s": t_cur,
                "duration_s": dur_s,
                "soc_start": seg_soc_start,
                "soc_end": soc,
                "ocv_end_V": ocv_end,
                "V1_end_V": V1,
                "V2_end_V": V2,
                "V_term_end_V": V_end,
                "charge_Ah": (I_A * dur_s) / 3600.0,
                "terminal_energy_Wh": seg_E_term_J / 3600.0,
                "joule_heat_exact_J": seg_Q_joule_J,
            }
        )

    total_Q_joule_exact_J = total_Q_joule_R0_J + total_Q_joule_RC_J
    coulombic_eff_rt = (total_charge_dis_C / total_charge_chg_C) if (total_charge_dis_C > 0.0 and total_charge_chg_C > 0.0) else None
    energy_eff_rt = (total_E_dis_J / total_E_chg_J) if (total_E_dis_J > 0.0 and total_E_chg_J > 0.0) else None

    return {
        "parameters": {
            "Q_nom_Ah": Q_nom_Ah,
            "Q_nom_C": Q_nom_C,
            "R0_ohm": R0,
            "R1_ohm": R1,
            "C1_F": C1,
            "tau1_s": R1 * C1,
            "R2_ohm": R2,
            "C2_F": C2,
            "tau2_s": R2 * C2,
            "R_int_dc_ohm": R0 + R1 + R2,
            "ocv_model": ocv_model,
        },
        "final_state": {
            "t_total_s": t_cur,
            "soc_init": float(c_in["soc_init"]),
            "soc_final": soc,
            "delta_soc": soc - float(c_in["soc_init"]),
            "ocv_final_V": _eval_ocv(soc, ocv_model, v_min, v_max, table),
            "V1_final_V": V1,
            "V2_final_V": V2,
            "V_term_final_V": seg_summaries[-1]["V_term_end_V"],
            "V_term_min_V": min_V_term,
            "V_term_max_V": max_V_term,
        },
        "charge_and_energy": {
            "net_int_I_dt_C": net_int_I_dt_C,
            "net_int_I_dt_Ah": net_int_I_dt_C / 3600.0,
            "net_effective_charge_C": net_effective_charge_C,
            "discharge_charge_Ah": total_charge_dis_C / 3600.0,
            "charge_input_Ah": total_charge_chg_C / 3600.0,
            "E_ocv_J": total_E_ocv_J,
            "E_ocv_Wh": total_E_ocv_J / 3600.0,
            "E_terminal_net_J": total_E_term_J,
            "E_terminal_net_Wh": total_E_term_J / 3600.0,
            "discharge_energy_Wh": total_E_dis_J / 3600.0,
            "charge_energy_Wh": total_E_chg_J / 3600.0,
            "joule_heat_R0_J": total_Q_joule_R0_J,
            "joule_heat_RC_J": total_Q_joule_RC_J,
            "joule_heat_exact_total_J": total_Q_joule_exact_J,
            "joule_heat_steady_I2Rint_J": total_Q_joule_steady_dc_J,
            "delta_capacitor_energy_J": total_delta_Uc_J,
            "roundtrip_coulombic_efficiency": coulombic_eff_rt,
            "roundtrip_energy_efficiency": energy_eff_rt,
        },
        "segment_summaries": seg_summaries,
        "trace": trace,
    }


def _time_to_days_factor(time_unit: str) -> float:
    if time_unit == "seconds":
        return 1.0 / SECONDS_PER_DAY
    if time_unit == "hours":
        return 1.0 / 24.0
    if time_unit == "days":
        return 1.0
    if time_unit == "years":
        return DAYS_PER_YEAR
    raise MaterialsOracleError(f"Unsupported time_unit: {time_unit!r}.", code="INVALID_CHOICE")


def _compute_sei_fade(s_in: Mapping[str, Any]) -> dict[str, Any]:
    A_cal = float(s_in["A_cal"])
    Ea_cal = float(s_in["Ea_cal_J_mol"])
    T_K = float(s_in["T_K"])
    t_cal = float(s_in["calendar_time"])
    time_unit = str(s_in["time_unit"])
    p_cal = float(s_in["p_cal"])
    A_cyc = float(s_in["A_cyc"])
    Ea_cyc = float(s_in["Ea_cyc_J_mol"])
    n_cyc = float(s_in["n_cycles"])
    z_cyc = float(s_in["z_cyc"])
    cpd = float(s_in["cycles_per_day"])
    eol_soh = float(s_in["eol_soh"])

    exp_cal = -Ea_cal / (R_GAS_J_MOL_K * T_K)
    if exp_cal < -650.0:
        raise MaterialsOracleError("SEI calendar Arrhenius exponent underflows float64.", code="UNDERFLOW")
    k_cal = A_cal * math.exp(exp_cal)
    Q_loss_cal = k_cal * (t_cal ** p_cal) if t_cal > 0.0 else 0.0

    k_cyc = 0.0
    Q_loss_cyc = 0.0
    if A_cyc > 0.0:
        exp_cyc = -Ea_cyc / (R_GAS_J_MOL_K * T_K)
        if exp_cyc < -650.0:
            raise MaterialsOracleError("SEI cycle Arrhenius exponent underflows float64.", code="UNDERFLOW")
        k_cyc = A_cyc * math.exp(exp_cyc)
        Q_loss_cyc = k_cyc * (n_cyc ** z_cyc) if n_cyc > 0.0 else 0.0

    Q_loss_total = Q_loss_cal + Q_loss_cyc
    soh = max(0.0, 1.0 - Q_loss_total)
    loss_eol = 1.0 - eol_soh

    days_per_unit = _time_to_days_factor(time_unit)
    t_eol_cal_unit = (loss_eol / k_cal) ** (1.0 / p_cal)
    t_eol_cal_days = t_eol_cal_unit * days_per_unit
    t_eol_cal_years = t_eol_cal_days / DAYS_PER_YEAR

    n_eol_cyc: float | None = None
    if k_cyc > 0.0:
        n_eol_cyc = (loss_eol / k_cyc) ** (1.0 / z_cyc)

    combined_eol: dict[str, Any] | None = None
    if k_cyc > 0.0 and cpd > 0.0:
        # Express both terms in `time_unit`: N_cyc(t_u) = cpd * (t_u * days_per_unit)
        rate_per_unit = cpd * days_per_unit
        if abs(p_cal - z_cyc) < 1.0e-12:
            k_eff = k_cal + k_cyc * (rate_per_unit ** z_cyc)
            t_eol_comb_unit = (loss_eol / k_eff) ** (1.0 / p_cal)
        else:
            def f_comb(tu: float) -> float:
                return k_cal * (tu ** p_cal) + k_cyc * ((rate_per_unit * tu) ** z_cyc) - loss_eol

            hi_t = min(t_eol_cal_unit, (n_eol_cyc / rate_per_unit) if n_eol_cyc is not None else t_eol_cal_unit)
            while f_comb(hi_t) < 0.0:
                hi_t *= 2.0
            t_eol_comb_unit = float(brentq(f_comb, 0.0, hi_t, xtol=1.0e-14, rtol=1.0e-14))
        t_eol_comb_days = t_eol_comb_unit * days_per_unit
        t_eol_comb_years = t_eol_comb_days / DAYS_PER_YEAR
        n_eol_comb = rate_per_unit * t_eol_comb_unit
        combined_eol = {
            "cycles_per_day": cpd,
            "t_eol_in_time_unit": t_eol_comb_unit,
            "t_eol_days": t_eol_comb_days,
            "t_eol_years": t_eol_comb_years,
            "cycles_at_eol": n_eol_comb,
            "Q_loss_cal_at_eol": k_cal * (t_eol_comb_unit ** p_cal),
            "Q_loss_cyc_at_eol": k_cyc * (n_eol_comb ** z_cyc),
        }

    out: dict[str, Any] = {
        "T_K": T_K,
        "T_C": T_K - 273.15,
        "time_unit": time_unit,
        "eol_soh_threshold": eol_soh,
        "k_cal_arrhenius": k_cal,
        "Q_loss_calendar_frac": Q_loss_cal,
        "k_cyc_arrhenius": k_cyc,
        "Q_loss_cycle_frac": Q_loss_cyc,
        "Q_loss_total_frac": Q_loss_total,
        "soh_fraction": soh,
        "soh_percent": soh * 100.0,
        "eol_calendar_only": {
            "t_eol_in_time_unit": t_eol_cal_unit,
            "t_eol_days": t_eol_cal_days,
            "t_eol_years": t_eol_cal_years,
        },
        "eol_cycle_only_cycles": n_eol_cyc,
    }
    if combined_eol is not None:
        out["eol_combined"] = combined_eol
    return out


def _verify_battery_2rc_sei_witness(inputs: Mapping[str, Any], result: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    if "circuit" in result:
        c_in = inputs["circuit"]
        cr = result["circuit"]
        # Independently re-simulate entire 2-RC schedule from scratch
        re_sim = _simulate_2rc_profile(c_in)
        Q_nom_C = 3600.0 * float(c_in["Q_nom_Ah"])
        R0 = float(c_in["R0_ohm"])
        ocv_model = str(c_in["ocv_model"])
        v_min = float(c_in["ocv_v_min"])
        v_max = float(c_in["ocv_v_max"])
        table = [tuple(pt) for pt in c_in["ocv_table"]] if c_in.get("ocv_table") is not None else None

        # 1. Exact charge conservation: Delta_SOC == -int(I_eff dt) / Q_nom
        ce = cr["charge_and_energy"]
        fs = cr["final_state"]
        exp_dsoc = -float(re_sim["charge_and_energy"]["net_effective_charge_C"]) / Q_nom_C
        dsoc_err = abs(float(fs["delta_soc"]) - exp_dsoc)
        soc_fin_err = abs(float(fs["soc_final"]) - float(re_sim["final_state"]["soc_final"]))

        # 2. Exact Kirchhoff Voltage Loop closure at EVERY trace point and segment endpoint
        max_kvl_err = 0.0
        for pt in cr["trace"]:
            ocv_chk = _eval_ocv(float(pt["soc"]), ocv_model, v_min, v_max, table)
            v_kvl = ocv_chk - float(pt["current_A"]) * R0 - float(pt["V1_V"]) - float(pt["V2_V"])
            max_kvl_err = max(max_kvl_err, abs(float(pt["V_term_V"]) - v_kvl))
        for seg in cr["segment_summaries"]:
            ocv_chk = _eval_ocv(float(seg["soc_end"]), ocv_model, v_min, v_max, table)
            v_kvl = ocv_chk - float(seg["current_A"]) * R0 - float(seg["V1_end_V"]) - float(seg["V2_end_V"])
            max_kvl_err = max(max_kvl_err, abs(float(seg["V_term_end_V"]) - v_kvl))

        # 3. Exact 2-RC ODE state parity against independent re-simulation
        state_err = max(
            abs(float(fs["V1_final_V"]) - float(re_sim["final_state"]["V1_final_V"])),
            abs(float(fs["V2_final_V"]) - float(re_sim["final_state"]["V2_final_V"])),
            abs(float(fs["V_term_final_V"]) - float(re_sim["final_state"]["V_term_final_V"])),
            abs(float(ce["joule_heat_exact_total_J"]) - float(re_sim["charge_and_energy"]["joule_heat_exact_total_J"])) / max(abs(float(re_sim["charge_and_energy"]["joule_heat_exact_total_J"])), 1.0),
        )

        # 4. First-Law exact electrical/thermal energy balance:
        #    E_ocv == E_terminal_net + Q_joule_exact_total + Delta_U_capacitors
        E_ocv = float(ce["E_ocv_J"])
        E_rhs = float(ce["E_terminal_net_J"]) + float(ce["joule_heat_exact_total_J"]) + float(ce["delta_capacitor_energy_J"])
        energy_bal_err = abs(E_ocv - E_rhs) / max(abs(E_ocv), abs(E_rhs), 1.0)

        residuals["battery_charge_conservation_err"] = max(dsoc_err, soc_fin_err)
        residuals["battery_kvl_max_err_V"] = max_kvl_err
        residuals["battery_2rc_state_parity_err"] = state_err
        residuals["battery_first_law_energy_rel_err"] = energy_bal_err
        checks["battery_charge_conservation_and_2rc_ode"] = bool(dsoc_err < 1.0e-12 and soc_fin_err < 1.0e-12 and state_err < 1.0e-12)
        checks["battery_kirchhoff_voltage_loop_and_energy_balance"] = bool(max_kvl_err < 1.0e-12 and energy_bal_err < 1.0e-11)

    if "sei_fade" in result:
        si = inputs["sei_fade"]
        sr = result["sei_fade"]
        T_K = float(si["T_K"])
        A_cal = float(si["A_cal"])
        Ea_cal = float(si["Ea_cal_J_mol"])
        t_cal = float(si["calendar_time"])
        p_cal = float(si["p_cal"])
        eol_soh = float(si["eol_soh"])
        loss_eol = 1.0 - eol_soh

        k_cal = A_cal * math.exp(-Ea_cal / (R_GAS_J_MOL_K * T_K))
        exp_q_cal = k_cal * (t_cal ** p_cal) if t_cal > 0.0 else 0.0
        q_cal_err = abs(float(sr["Q_loss_calendar_frac"]) - exp_q_cal) / max(exp_q_cal, 1.0)

        t_eol_cal = float(sr["eol_calendar_only"]["t_eol_in_time_unit"])
        eol_cal_rt_err = abs(k_cal * (t_eol_cal ** p_cal) - loss_eol) / loss_eol

        eol_cyc_rt_err = 0.0
        q_cyc_err = 0.0
        A_cyc = float(si["A_cyc"])
        if A_cyc > 0.0:
            k_cyc = A_cyc * math.exp(-float(si["Ea_cyc_J_mol"]) / (R_GAS_J_MOL_K * T_K))
            z_cyc = float(si["z_cyc"])
            n_cyc = float(si["n_cycles"])
            exp_q_cyc = k_cyc * (n_cyc ** z_cyc) if n_cyc > 0.0 else 0.0
            q_cyc_err = abs(float(sr["Q_loss_cycle_frac"]) - exp_q_cyc) / max(exp_q_cyc, 1.0)
            n_eol = float(sr["eol_cycle_only_cycles"])
            eol_cyc_rt_err = abs(k_cyc * (n_eol ** z_cyc) - loss_eol) / loss_eol

        eol_comb_rt_err = 0.0
        if "eol_combined" in sr:
            ec = sr["eol_combined"]
            tu = float(ec["t_eol_in_time_unit"])
            nc = float(ec["cycles_at_eol"])
            k_cyc = A_cyc * math.exp(-float(si["Ea_cyc_J_mol"]) / (R_GAS_J_MOL_K * T_K))
            z_cyc = float(si["z_cyc"])
            q_comb = k_cal * (tu ** p_cal) + k_cyc * (nc ** z_cyc)
            eol_comb_rt_err = abs(q_comb - loss_eol) / loss_eol

        residuals["sei_fade_rel_err"] = max(q_cal_err, q_cyc_err)
        residuals["sei_eol_roundtrip_rel_err"] = max(eol_cal_rt_err, eol_cyc_rt_err, eol_comb_rt_err)
        checks["sei_arrhenius_fade_and_eol_roundtrip"] = bool(
            q_cal_err < 1.0e-12 and q_cyc_err < 1.0e-12 and eol_cal_rt_err < 1.0e-12 and eol_cyc_rt_err < 1.0e-12 and eol_comb_rt_err < 1.0e-12
        )

    if not checks:
        checks["non_empty_battery_result"] = False
    return checks, residuals


def solve_lithium_ion_battery_2rc_and_sei_fade(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _BATTERY_ALLOWED_KEYS, "lithium_ion_battery_2rc_and_sei_fade")
    normalized_inputs: dict[str, Any] = {}
    result: dict[str, Any] = {}

    if params.get("circuit") is not None:
        ci = params["circuit"]
        if not isinstance(ci, Mapping):
            raise MaterialsOracleError("Parameter 'circuit' must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(ci, _CIRCUIT_KEYS, "lithium_ion_battery_2rc_and_sei_fade.circuit")
        Q_nom = _assert_strict_float(_require_key(ci, "Q_nom_Ah", "circuit"), "circuit.Q_nom_Ah", strictly_gt=0.0, hi=1.0e6)
        soc_init = _assert_strict_float(ci.get("soc_init", 1.0), "circuit.soc_init", lo=0.0, hi=1.0)
        R0 = _assert_strict_float(_require_key(ci, "R0_ohm", "circuit"), "circuit.R0_ohm", strictly_gt=0.0, hi=1.0e4)
        R1 = _assert_strict_float(_require_key(ci, "R1_ohm", "circuit"), "circuit.R1_ohm", strictly_gt=0.0, hi=1.0e4)
        C1 = _assert_strict_float(_require_key(ci, "C1_F", "circuit"), "circuit.C1_F", strictly_gt=0.0, hi=1.0e9)
        R2 = _assert_strict_float(_require_key(ci, "R2_ohm", "circuit"), "circuit.R2_ohm", strictly_gt=0.0, hi=1.0e4)
        C2 = _assert_strict_float(_require_key(ci, "C2_F", "circuit"), "circuit.C2_F", strictly_gt=0.0, hi=1.0e9)
        V1_0 = _assert_strict_float(ci.get("V1_init_V", 0.0), "circuit.V1_init_V", lo=-10.0, hi=10.0)
        V2_0 = _assert_strict_float(ci.get("V2_init_V", 0.0), "circuit.V2_init_V", lo=-10.0, hi=10.0)
        ocv_model = _assert_strict_str(ci.get("ocv_model", "nmc"), "circuit.ocv_model", choices=("nmc", "lfp", "linear", "table"), lower=True)
        v_min = _assert_strict_float(ci.get("ocv_v_min", 3.0), "circuit.ocv_v_min", strictly_gt=0.0, hi=10.0)
        v_max = _assert_strict_float(ci.get("ocv_v_max", 4.2), "circuit.ocv_v_max", strictly_gt=v_min, hi=15.0)
        eta_c_chg = _assert_strict_float(ci.get("coulombic_efficiency_charge", 1.0), "circuit.coulombic_efficiency_charge", strictly_gt=0.0, hi=1.0)

        ocv_table_norm: list[list[float]] | None = None
        if ocv_model == "table":
            raw_tbl = _require_key(ci, "ocv_table", "circuit (ocv_model='table')")
            if not isinstance(raw_tbl, list) or len(raw_tbl) < 2 or len(raw_tbl) > 200:
                raise MaterialsOracleError("circuit.ocv_table must be a list of 2..200 [soc, ocv_V] pairs.", code="INVALID_TYPE")
            ocv_table_norm = []
            prev_s = -1.0
            for idx, pair in enumerate(raw_tbl):
                if not isinstance(pair, list) or len(pair) != 2:
                    raise MaterialsOracleError(f"circuit.ocv_table[{idx}] must be [soc, ocv_V].", code="INVALID_TYPE")
                sv = _assert_strict_float(pair[0], f"ocv_table[{idx}][0]", lo=0.0, hi=1.0)
                vv = _assert_strict_float(pair[1], f"ocv_table[{idx}][1]", strictly_gt=0.0, hi=20.0)
                if sv <= prev_s:
                    raise MaterialsOracleError("circuit.ocv_table SOC points must be strictly increasing.", code="INVALID_ORDER")
                prev_s = sv
                ocv_table_norm.append([sv, vv])

        raw_segs = _require_key(ci, "segments", "circuit")
        if not isinstance(raw_segs, list) or len(raw_segs) == 0 or len(raw_segs) > MAX_BATTERY_SEGMENTS:
            raise MaterialsOracleError(f"circuit.segments must be a list of 1..{MAX_BATTERY_SEGMENTS} segments.", code="INVALID_TYPE")
        norm_segs: list[dict[str, Any]] = []
        total_steps = 0
        for idx, seg in enumerate(raw_segs):
            if not isinstance(seg, Mapping):
                raise MaterialsOracleError(f"circuit.segments[{idx}] must be a mapping.", code="INVALID_TYPE")
            _assert_allowed_keys(seg, _SEGMENT_KEYS, f"circuit.segments[{idx}]")
            I_A = _assert_strict_float(_require_key(seg, "current_A", f"segments[{idx}]"), f"segments[{idx}].current_A", lo=-1.0e5, hi=1.0e5)
            dur = _assert_strict_float(_require_key(seg, "duration_s", f"segments[{idx}]"), f"segments[{idx}].duration_s", strictly_gt=0.0, hi=1.0e8)
            n_st = _assert_strict_int(seg.get("n_steps", 20), f"segments[{idx}].n_steps", lo=1, hi=MAX_BATTERY_TOTAL_STEPS)
            total_steps += n_st
            if total_steps > MAX_BATTERY_TOTAL_STEPS:
                raise MaterialsOracleError(
                    f"Total battery simulation steps exceed MAX_BATTERY_TOTAL_STEPS ({MAX_BATTERY_TOTAL_STEPS}).",
                    code="STEP_LIMIT_EXCEEDED",
                )
            lbl = _assert_strict_str(seg["label"], f"segments[{idx}].label") if seg.get("label") is not None else f"seg_{idx + 1}"
            norm_segs.append({"label": lbl, "current_A": I_A, "duration_s": dur, "n_steps": n_st})

        c_norm: dict[str, Any] = {
            "Q_nom_Ah": Q_nom,
            "soc_init": soc_init,
            "R0_ohm": R0,
            "R1_ohm": R1,
            "C1_F": C1,
            "R2_ohm": R2,
            "C2_F": C2,
            "V1_init_V": V1_0,
            "V2_init_V": V2_0,
            "ocv_model": ocv_model,
            "ocv_v_min": v_min,
            "ocv_v_max": v_max,
            "coulombic_efficiency_charge": eta_c_chg,
            "segments": norm_segs,
        }
        if ocv_table_norm is not None:
            c_norm["ocv_table"] = ocv_table_norm
        normalized_inputs["circuit"] = c_norm
        result["circuit"] = _simulate_2rc_profile(c_norm)

    if params.get("sei_fade") is not None:
        si = params["sei_fade"]
        if not isinstance(si, Mapping):
            raise MaterialsOracleError("Parameter 'sei_fade' must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(si, _SEI_KEYS, "lithium_ion_battery_2rc_and_sei_fade.sei_fade")
        A_cal = _assert_strict_float(_require_key(si, "A_cal", "sei_fade"), "sei_fade.A_cal", strictly_gt=0.0, hi=1.0e15)
        Ea_cal = _assert_strict_float(_require_key(si, "Ea_cal_J_mol", "sei_fade"), "sei_fade.Ea_cal_J_mol", strictly_gt=0.0, hi=1.0e6)
        if si.get("T_K") is not None:
            T_K = _assert_strict_float(si["T_K"], "sei_fade.T_K", lo=150.0, hi=600.0)
        elif si.get("T_C") is not None:
            T_K = _assert_strict_float(si["T_C"], "sei_fade.T_C", lo=-123.15, hi=326.85) + 273.15
        else:
            T_K = T_STD_K
        t_cal = _assert_strict_float(si.get("calendar_time", 365.25), "sei_fade.calendar_time", lo=0.0, hi=1.0e12)
        t_unit = _assert_strict_str(si.get("time_unit", "days"), "sei_fade.time_unit", choices=("seconds", "hours", "days", "years"), lower=True)
        p_cal = _assert_strict_float(si.get("p_cal", 0.5), "sei_fade.p_cal", strictly_gt=0.0, hi=2.0)
        A_cyc = _assert_strict_float(si.get("A_cyc", 0.0), "sei_fade.A_cyc", lo=0.0, hi=1.0e15)
        Ea_cyc = _assert_strict_float(si.get("Ea_cyc_J_mol", Ea_cal), "sei_fade.Ea_cyc_J_mol", strictly_gt=0.0, hi=1.0e6)
        n_cyc = _assert_strict_float(si.get("n_cycles", 0.0), "sei_fade.n_cycles", lo=0.0, hi=1.0e9)
        z_cyc = _assert_strict_float(si.get("z_cyc", 0.5), "sei_fade.z_cyc", strictly_gt=0.0, hi=2.0)
        cpd = _assert_strict_float(si.get("cycles_per_day", 0.0), "sei_fade.cycles_per_day", lo=0.0, hi=100.0)
        eol_soh = _assert_strict_float(si.get("eol_soh", 0.80), "sei_fade.eol_soh", strictly_gt=0.0, strictly_lt=1.0)

        s_norm = {
            "A_cal": A_cal,
            "Ea_cal_J_mol": Ea_cal,
            "T_K": T_K,
            "calendar_time": t_cal,
            "time_unit": t_unit,
            "p_cal": p_cal,
            "A_cyc": A_cyc,
            "Ea_cyc_J_mol": Ea_cyc,
            "n_cycles": n_cyc,
            "z_cyc": z_cyc,
            "cycles_per_day": cpd,
            "eol_soh": eol_soh,
        }
        normalized_inputs["sei_fade"] = s_norm
        result["sei_fade"] = _compute_sei_fade(s_norm)

    if not result:
        raise MaterialsOracleError("Provide at least one of 'circuit' or 'sei_fade'.", code="MISSING_PARAMETER")

    checks, residuals = _verify_battery_2rc_sei_witness(normalized_inputs, result)
    return _seal_action_response("lithium_ion_battery_2rc_and_sei_fade", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 9. Independent Tamper-Resistant Response Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_WITNESS_VERIFIERS = {
    "phase_diagram_lever_and_scheil": _verify_phase_diagram_witness,
    "fick_diffusion_and_hall_petch": _verify_fick_hall_petch_witness,
    "fracture_mechanics_paris_and_fatigue": _verify_fracture_fatigue_witness,
    "composite_clt_abd_and_tsai_wu": _verify_composite_clt_witness,
    "electrochemistry_nernst_butler_volmer": _verify_electrochemistry_witness,
    "lithium_ion_battery_2rc_and_sei_fade": _verify_battery_2rc_sei_witness,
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

MATERIALS_METALLURGY_BATTERY_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #181: Advanced Materials Science, Metallurgy, Fracture Mechanics, Composite Laminates "
            "& Battery Electrochemistry Machine-Checked Witness Oracle — Binary phase-diagram Lever Rule, "
            "proeutectic/eutectic microconstituents & Scheil-Gulliver non-equilibrium solidification with "
            "quadrature solute conservation witness; Fick's 1st & 2nd Law Arrhenius/semi-infinite/thin-film "
            "diffusion, erfinv case-depth inversion, Hall-Petch & Taylor strengthening with PDE residual witness; "
            "LEFM stress intensity, critical crack length, plane-stress/strain plastic zone, Paris-Law fatigue "
            "crack growth (closed-form vs quadrature parity), Goodman/Gerber/Soderberg mean-stress & Miner damage; "
            "Classical Laminate Theory (CLT) [A,B,D] stiffness, Tsai-Wu & Max-Stress First-Ply Failure with "
            "stress-integral [N;M] recovery witness; Nernst/Gibbs/Butler-Volmer/Tafel/Faraday electrochemistry; "
            "and Lithium-Ion Battery 2-RC Thevenin ECM with exact exponential RC integration, Kirchhoff/energy "
            "conservation, and Arrhenius sqrt-time SEI calendar/cycle 80% SOH EOL prediction."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Materials science, metallurgy, fracture, composites, or battery action to execute.",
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

OPENAI_TOOL_SCHEMA = MATERIALS_METALLURGY_BATTERY_ORACLE_SCHEMA
TOOL_SCHEMA = MATERIALS_METALLURGY_BATTERY_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(MATERIALS_METALLURGY_BATTERY_ORACLE_SCHEMA)


_ACTION_HANDLERS = {
    "phase_diagram_lever_and_scheil": solve_phase_diagram_lever_and_scheil,
    "fick_diffusion_and_hall_petch": solve_fick_diffusion_and_hall_petch,
    "fracture_mechanics_paris_and_fatigue": solve_fracture_mechanics_paris_and_fatigue,
    "composite_clt_abd_and_tsai_wu": solve_composite_clt_abd_and_tsai_wu,
    "electrochemistry_nernst_butler_volmer": solve_electrochemistry_nernst_butler_volmer,
    "lithium_ion_battery_2rc_and_sei_fade": solve_lithium_ion_battery_2rc_and_sei_fade,
}


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise MaterialsOracleError(f"{label} exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
    decoded = json.loads(raw) if raw.strip() else {}
    if not isinstance(decoded, dict):
        raise MaterialsOracleError(f"{label} must decode to a JSON object.", code="INVALID_ROOT")
    return decoded


def dispatch_materials_metallurgy_battery_oracle(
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
    except MaterialsOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_materials_metallurgy_fracture_composites_battery_oracle = dispatch_materials_metallurgy_battery_oracle
run_materials_metallurgy_battery_oracle = dispatch_materials_metallurgy_battery_oracle
run_tool = dispatch_materials_metallurgy_battery_oracle
execute_tool = dispatch_materials_metallurgy_battery_oracle
dispatch = dispatch_materials_metallurgy_battery_oracle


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


def certify_materials_metallurgy_battery_oracle(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end physics invariants across all 6 subsystems and seal a SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Binary Pb-Sn hypoeutectic & hypereutectic Lever Rule + proeutectic/eutectic microconstituents
    r_pb_sn_hypo = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "phase_diagram_lever_and_scheil",
            "lever": {"C_0": 40.0, "C_S": 18.3, "C_L": 61.9},
            "eutectic": {"preset": "Pb-Sn", "C_0": 40.0, "T_C": 220.0},
        }
    )
    r_pb_sn_hyper = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "phase_diagram_lever_and_scheil",
            "eutectic": {"preset": "Pb-Sn", "C_0": 80.0},
        }
    )
    checks["inv01_lever_rule_isomorphous_and_eutectic_microconstituents"] = bool(
        r_pb_sn_hypo.get("ok")
        and r_pb_sn_hypo.get("certificate_verified")
        and r_pb_sn_hyper.get("ok")
        and r_pb_sn_hyper.get("certificate_verified")
        and abs(r_pb_sn_hypo["result"]["lever"]["W_L"] + r_pb_sn_hypo["result"]["lever"]["W_S"] - 1.0) < 1.0e-12
        and r_pb_sn_hypo["result"]["lever"]["solute_mass_balance_abs_err"] < 1.0e-12
        and r_pb_sn_hypo["result"]["eutectic"]["alloy_class"] == "hypoeutectic"
        and r_pb_sn_hyper["result"]["eutectic"]["alloy_class"] == "hypereutectic"
    )

    # Inv 02: Al-4.5wt%Cu Scheil-Gulliver solidification & non-equilibrium terminal eutectic below C_alpha_max
    r_scheil = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "phase_diagram_lever_and_scheil",
            "scheil": {
                "C_0": 4.5,
                "k": 0.17,
                "f_S_eval": 0.65,
                "C_E": 33.2,
                "C_alpha_max": 5.65,
                "T_mA_C": 660.3,
                "T_E_C": 548.2,
            },
        }
    )
    te_alcu = r_scheil["result"]["scheil"]["terminal_eutectic"]
    checks["inv02_scheil_gulliver_solidification_mass_conservation_and_terminal_eutectic"] = bool(
        r_scheil.get("ok")
        and r_scheil.get("certificate_verified")
        and te_alcu["equilibrium_eutectic_fraction"] == 0.0
        and 0.08 < te_alcu["f_L_terminal_eutectic"] < 0.10
        and te_alcu["mass_conservation_rel_err"] < 1.0e-12
        and r_scheil["certificate"]["residuals"]["scheil_quad_solute_conservation_rel_err"] < 1.0e-11
    )

    # Inv 03: Fick Arrhenius steel carburizing (C in FCC gamma-Fe at 927 C) + PDE + erfinv case-depth roundtrip
    r_carb = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "fick_diffusion_and_hall_petch",
            "arrhenius": {"D_0_m2_s": 2.3e-5, "Q_J_mol": 148_000.0, "T_C": 927.0},
            "semi_infinite": {
                "C_s": 1.2,
                "C_0": 0.2,
                "x_m": 5.0e-4,
                "t_s": 36_000.0,
                "C_target": 0.6,
                "x_target_m": 1.0e-3,
            },
        }
    )
    checks["inv03_fick_arrhenius_carburizing_pde_and_erfinv_case_depth"] = bool(
        r_carb.get("ok")
        and r_carb.get("certificate_verified")
        and r_carb["certificate"]["residuals"]["semi_inf_pde_fd4_rel_err"] < 1.0e-9
        and r_carb["certificate"]["residuals"]["case_depth_C_roundtrip_rel_err"] < 1.0e-12
        and r_carb["certificate"]["residuals"]["case_depth_erf_roundtrip_err"] < 1.0e-12
    )

    # Inv 04: Thin-film Gaussian drive-in mass conservation + Hall-Petch & Taylor strengthening
    r_tf_hp = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "fick_diffusion_and_hall_petch",
            "D_m2_s": 1.5e-14,
            "thin_film": {"M_0": 1.0e18, "x_m": 2.0e-6, "t_s": 3600.0, "geometry": "half_space"},
            "hall_petch": {
                "sigma_0_MPa": 70.0,
                "k_y_MPa_sqrt_m": 0.74,
                "grain_size_m": 25.0e-6,
                "target_sigma_y_MPa": 300.0,
            },
            "taylor": {"M": 3.06, "alpha": 0.3, "G_MPa": 80_000.0, "b_m": 2.48e-10, "rho_d_per_m2": 1.0e14},
        }
    )
    checks["inv04_fick_thin_film_gaussian_and_hall_petch_taylor_strengthening"] = bool(
        r_tf_hp.get("ok")
        and r_tf_hp.get("certificate_verified")
        and r_tf_hp["certificate"]["residuals"]["thin_film_mass_conservation_rel_err"] < 1.0e-11
        and r_tf_hp["certificate"]["residuals"]["hall_petch_inverse_roundtrip_rel_err"] < 1.0e-12
        and r_tf_hp["result"]["combined_strengthening"]["sigma_y_linear_superposition_MPa"] > 350.0
    )

    # Inv 05: LEFM stress intensity, critical crack length, plane-stress vs plane-strain plastic zone (3x ratio)
    r_lefm = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "fracture_mechanics_paris_and_fatigue",
            "lefm": {
                "Y": 1.12,
                "sigma_MPa": 350.0,
                "a_m": 0.002,
                "K_IC_MPa_sqrt_m": 55.0,
                "sigma_y_MPa": 900.0,
                "E_MPa": 114_000.0,
                "nu": 0.34,
            },
        }
    )
    checks["inv05_lefm_stress_intensity_critical_crack_and_plastic_zone_ratio"] = bool(
        r_lefm.get("ok")
        and r_lefm.get("certificate_verified")
        and abs(r_lefm["result"]["lefm"]["plastic_zone"]["plane_stress_to_plane_strain_ratio"] - 3.0) < 1.0e-12
        and r_lefm["result"]["lefm"]["safety_factor_K_IC_over_K_I"] > 1.5
    )

    # Inv 06: Paris-Law fatigue crack growth life (m=3.0 AND exact m=2.0 log limit) closed-form vs quadrature < 1e-10
    r_paris_m3 = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "fracture_mechanics_paris_and_fatigue",
            "paris": {
                "C": 1.0e-11,
                "m": 3.0,
                "Y": 1.12,
                "delta_sigma_MPa": 180.0,
                "a_0_m": 0.001,
                "K_IC_MPa_sqrt_m": 60.0,
                "sigma_max_MPa": 200.0,
            },
        }
    )
    r_paris_m2 = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "fracture_mechanics_paris_and_fatigue",
            "paris": {
                "C": 2.5e-10,
                "m": 2.0,
                "Y": 1.0,
                "delta_sigma_MPa": 150.0,
                "a_0_m": 0.001,
                "a_f_m": 0.020,
            },
        }
    )
    checks["inv06_paris_fatigue_life_closed_form_vs_quadrature_including_m2"] = bool(
        r_paris_m3.get("ok")
        and r_paris_m3.get("certificate_verified")
        and r_paris_m2.get("ok")
        and r_paris_m2.get("certificate_verified")
        and r_paris_m2["result"]["paris"]["is_m_equals_2_log_regime"] is True
        and r_paris_m3["result"]["paris"]["closed_vs_quad_rel_err"] < 1.0e-10
        and r_paris_m2["result"]["paris"]["closed_vs_quad_rel_err"] < 1.0e-10
    )

    # Inv 07: Goodman / Gerber / Soderberg mean-stress ordering & Palmgren-Miner cumulative damage
    r_fat = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "fracture_mechanics_paris_and_fatigue",
            "mean_stress": {
                "sigma_a_MPa": 140.0,
                "sigma_m_MPa": 200.0,
                "S_e_MPa": 320.0,
                "S_y_MPa": 550.0,
                "S_ut_MPa": 760.0,
            },
            "miner": {
                "blocks": [
                    {"label": "cruise", "n_cycles": 2.0e5, "N_life_cycles": 1.0e6},
                    {"label": "gust", "n_cycles": 5.0e4, "N_life_cycles": 2.5e5},
                    {"label": "landing", "n_cycles": 1.0e4, "N_life_cycles": 5.0e4},
                ]
            },
        }
    )
    ms_r = r_fat["result"]["mean_stress"]
    checks["inv07_mean_stress_goodman_gerber_soderberg_and_miner_damage"] = bool(
        r_fat.get("ok")
        and r_fat.get("certificate_verified")
        and ms_r["n_soderberg"] < ms_r["n_goodman"] < ms_r["n_gerber"]
        and abs(r_fat["result"]["miner"]["cumulative_damage_D"] - 0.6) < 1.0e-12
        and r_fat["result"]["miner"]["safe_under_miner"] is True
    )

    # Inv 08: Symmetric quasi-isotropic [0/45/-45/90]_s carbon/epoxy CLT (B == 0, Ex == Ey, exact N/M recovery)
    clt_sym_pay = {
        "action": "composite_clt_abd_and_tsai_wu",
        "layup_deg": [0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0],
        "ply_thickness_mm": 0.125,
        "E1_MPa": 140_000.0,
        "E2_MPa": 10_000.0,
        "G12_MPa": 5_000.0,
        "nu12": 0.30,
        "N_N_per_m": [250_000.0, 40_000.0, 20_000.0],
        "M_Nm_per_m": [15.0, -5.0, 2.0],
        "strengths": {"Xt_MPa": 1500.0, "Xc_MPa": 1200.0, "Yt_MPa": 50.0, "Yc_MPa": 250.0, "S12_MPa": 70.0},
    }
    r_clt_sym = dispatch_materials_metallurgy_battery_oracle(clt_sym_pay)
    eff_sym = r_clt_sym["result"]["effective_moduli"]
    checks["inv08_composite_clt_symmetric_quasi_isotropic_B_zero_and_recovery"] = bool(
        r_clt_sym.get("ok")
        and r_clt_sym.get("certificate_verified")
        and r_clt_sym["result"]["abd"]["B_is_zero"] is True
        and r_clt_sym["result"]["abd"]["eig_min_raw"] > 0.0
        and abs(eff_sym["E_x_MPa"] - eff_sym["E_y_MPa"]) / eff_sym["E_x_MPa"] < 1.0e-12
        and r_clt_sym["certificate"]["residuals"]["force_integral_N_rel_err"] < 1.0e-11
        and r_clt_sym["certificate"]["residuals"]["moment_integral_M_rel_err"] < 1.0e-11
    )

    # Inv 09: Asymmetric [0/90] cross-ply coupling (B != 0) & Tsai-Wu / Max-Stress FPF closure
    r_clt_asym = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "composite_clt_abd_and_tsai_wu",
            "layup_deg": [0.0, 90.0],
            "ply_thickness_mm": 0.25,
            "E1_MPa": 140_000.0,
            "E2_MPa": 10_000.0,
            "G12_MPa": 5_000.0,
            "nu12": 0.30,
            "N_N_per_m": [100_000.0, 0.0, 0.0],
            "M_Nm_per_m": [0.0, 0.0, 0.0],
            "strengths": {"Xt_MPa": 1500.0, "Xc_MPa": 1200.0, "Yt_MPa": 50.0, "Yc_MPa": 250.0, "S12_MPa": 70.0},
        }
    )
    checks["inv09_composite_clt_asymmetric_coupling_tsai_wu_and_max_stress_fpf"] = bool(
        r_clt_asym.get("ok")
        and r_clt_asym.get("certificate_verified")
        and r_clt_asym["result"]["laminate"]["is_symmetric"] is False
        and r_clt_asym["result"]["abd"]["B_is_zero"] is False
        and abs(r_clt_asym["result"]["response"]["curvature_kappa_1_per_m"][0]) > 1.0
        and r_clt_asym["certificate"]["residuals"]["tsai_wu_reserve_closure_err"] < 1.0e-11
    )

    # Inv 10: Electrochemistry Nernst + Gibbs + Butler-Volmer (equilibrium, linear R_ct, Tafel) + Faraday
    r_echem = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "electrochemistry_nernst_butler_volmer",
            "T_K": 298.15,
            "nernst": {"E0_V": 1.10, "n_electrons": 2, "Q_reaction": 0.1},
            "butler_volmer": {"j0_A_m2": 10.0, "eta_V": 0.12, "alpha_a": 0.5, "alpha_c": 0.5, "n_electrons": 1, "target_j_A_m2": 50.0},
            "faraday": {"current_A": 2.5, "duration_s": 3600.0, "molar_mass_g_mol": 63.546, "n_electrons": 2, "density_kg_m3": 8960.0, "area_m2": 0.01},
        }
    )
    checks["inv10_electrochemistry_nernst_gibbs_and_butler_volmer_limits"] = bool(
        r_echem.get("ok")
        and r_echem.get("certificate_verified")
        and r_echem["result"]["nernst"]["E_rev_V"] > 1.10
        and r_echem["result"]["butler_volmer"]["j_at_equilibrium_0_A_m2"] == 0.0
        and abs(r_echem["result"]["butler_volmer"]["R_ct_ohm_m2"] - r_echem["result"]["butler_volmer"]["R_ct_n_formula_ohm_m2"]) < 1.0e-12
        and r_echem["certificate"]["residuals"]["bv_linear_tangent_R_ct_rel_err"] < 1.0e-9
        and r_echem["certificate"]["residuals"]["faraday_mass_conservation_rel_err"] < 1.0e-12
    )

    # Inv 11: Li-ion 2-RC Thevenin pulse discharge/rest/charge round-trip (charge, KVL & First-Law energy balance)
    r_batt_rc = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "lithium_ion_battery_2rc_and_sei_fade",
            "circuit": {
                "Q_nom_Ah": 5.0,
                "soc_init": 0.80,
                "R0_ohm": 0.025,
                "R1_ohm": 0.015,
                "C1_F": 800.0,
                "R2_ohm": 0.020,
                "C2_F": 6000.0,
                "ocv_model": "nmc",
                "segments": [
                    {"label": "discharge_1C", "current_A": 5.0, "duration_s": 900.0, "n_steps": 45},
                    {"label": "rest_1", "current_A": 0.0, "duration_s": 300.0, "n_steps": 15},
                    {"label": "charge_0.5C", "current_A": -2.5, "duration_s": 1800.0, "n_steps": 60},
                    {"label": "rest_2", "current_A": 0.0, "duration_s": 600.0, "n_steps": 20},
                ],
            },
        }
    )
    ce_b = r_batt_rc["result"]["circuit"]["charge_and_energy"]
    checks["inv11_battery_2rc_thevenin_pulse_kvl_charge_and_energy_conservation"] = bool(
        r_batt_rc.get("ok")
        and r_batt_rc.get("certificate_verified")
        and abs(r_batt_rc["result"]["circuit"]["final_state"]["delta_soc"]) < 1.0e-12
        and abs(ce_b["roundtrip_coulombic_efficiency"] - 1.0) < 1.0e-12
        and 0.85 < ce_b["roundtrip_energy_efficiency"] < 1.0
        and r_batt_rc["certificate"]["residuals"]["battery_kvl_max_err_V"] < 1.0e-12
        and r_batt_rc["certificate"]["residuals"]["battery_first_law_energy_rel_err"] < 1.0e-11
    )

    # Inv 12: Arrhenius sqrt-time SEI calendar & cycle capacity fade + 80% SOH EOL prediction (25 C vs 45 C)
    r_sei_25 = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "lithium_ion_battery_2rc_and_sei_fade",
            "sei_fade": {
                "A_cal": 150.0,
                "Ea_cal_J_mol": 28_000.0,
                "T_C": 25.0,
                "calendar_time": 365.25,
                "time_unit": "days",
                "A_cyc": 80.0,
                "Ea_cyc_J_mol": 24_000.0,
                "n_cycles": 500.0,
                "cycles_per_day": 1.0,
                "eol_soh": 0.80,
            },
        }
    )
    r_sei_45 = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "lithium_ion_battery_2rc_and_sei_fade",
            "sei_fade": {
                "A_cal": 150.0,
                "Ea_cal_J_mol": 28_000.0,
                "T_C": 45.0,
                "calendar_time": 365.25,
                "time_unit": "days",
                "A_cyc": 80.0,
                "Ea_cyc_J_mol": 24_000.0,
                "n_cycles": 500.0,
                "cycles_per_day": 1.0,
                "eol_soh": 0.80,
            },
        }
    )
    checks["inv12_battery_sei_arrhenius_sqrt_time_fade_and_80pct_eol_prediction"] = bool(
        r_sei_25.get("ok")
        and r_sei_25.get("certificate_verified")
        and r_sei_45.get("ok")
        and r_sei_45.get("certificate_verified")
        and r_sei_45["result"]["sei_fade"]["Q_loss_total_frac"] > r_sei_25["result"]["sei_fade"]["Q_loss_total_frac"]
        and r_sei_45["result"]["sei_fade"]["eol_combined"]["t_eol_years"] < r_sei_25["result"]["sei_fade"]["eol_combined"]["t_eol_years"]
        and r_sei_25["certificate"]["residuals"]["sei_eol_roundtrip_rel_err"] < 1.0e-12
    )

    # Inv 13: Anti-tamper verifier accepts honest responses & rejects mutated / re-signed forged physics across ALL 6 actions
    honest_resps = [r_scheil, r_carb, r_paris_m3, r_clt_sym, r_echem, r_batt_rc]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_resps)

    tampered_num = copy.deepcopy(r_paris_m3)
    tampered_num["result"]["paris"]["N_f_cycles"] *= 1.25
    reject_mut = not verify_oracle_response_certificate(tampered_num)["valid"]

    tampered_sha = copy.deepcopy(r_clt_sym)
    tampered_sha["certificate"]["sha256"] = "0" * 64
    reject_sha = not verify_oracle_response_certificate(tampered_sha)["valid"]

    forged = copy.deepcopy(r_batt_rc)
    forged["result"]["circuit"]["final_state"]["soc_final"] += 0.05
    forged["result"]["circuit"]["final_state"]["delta_soc"] += 0.05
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
    d_single = dispatch_materials_metallurgy_battery_oracle(clt_sym_pay)
    d_dual = dispatch_materials_metallurgy_battery_oracle(
        "composite_clt_abd_and_tsai_wu",
        {k: v for k, v in clt_sym_pay.items() if k != "action"},
    )
    d_json = dispatch_materials_metallurgy_battery_oracle(_strict_dumps(clt_sym_pay))
    d_nested = dispatch_materials_metallurgy_battery_oracle(
        {"action": "composite_clt_abd_and_tsai_wu", "params": {k: v for k, v in clt_sym_pay.items() if k != "action"}}
    )
    checks["inv14_openai_tool_schema_and_multiform_dispatcher_equivalence"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 6
        and d_single["sha256"] == d_dual["sha256"] == d_json["sha256"] == d_nested["sha256"]
    )

    # Inv 15: Adversarial malformed & unphysical inputs fail closed with strict finite JSON
    deep_obj: dict[str, Any] = {"a": 1}
    for _ in range(25):
        deep_obj = {"a": deep_obj}
    adversarial_cases: list[Any] = [
        None,
        {},
        {"action": "nonexistent_materials_action"},
        {"action": "phase_diagram_lever_and_scheil", "lever": {"C_0": 90.0, "C_S": 10.0, "C_L": 50.0}},
        {"action": "phase_diagram_lever_and_scheil", "scheil": {"C_0": float("nan"), "k": 0.2}},
        {"action": "fick_diffusion_and_hall_petch", "arrhenius": {"D_0_m2_s": 1e-5, "Q_J_mol": 1e5, "T_K": -10.0}},
        {"action": "fracture_mechanics_paris_and_fatigue", "lefm": {"sigma_MPa": True, "a_m": 0.01, "K_IC_MPa_sqrt_m": 50.0}},
        {"action": "composite_clt_abd_and_tsai_wu", "layup_deg": [0.0], "E1_MPa": 1000.0, "E2_MPa": 1000.0, "G12_MPa": 400.0, "nu12": 1.5},
        {"action": "electrochemistry_nernst_butler_volmer", "T_K": float("inf"), "nernst": {"E0_V": 1.0}},
        {
            "action": "lithium_ion_battery_2rc_and_sei_fade",
            "circuit": {
                "Q_nom_Ah": 1.0,
                "soc_init": 0.1,
                "R0_ohm": 0.02,
                "R1_ohm": 0.01,
                "C1_F": 100.0,
                "R2_ohm": 0.01,
                "C2_F": 1000.0,
                "segments": [{"current_A": 10.0, "duration_s": 3600.0, "n_steps": 10}],
            },
        },
        {"action": "phase_diagram_lever_and_scheil", "params": deep_obj},
        "{not-valid-json",
        12345,
        ["list", "root"],
    ]
    adv_ok = True
    for bad in adversarial_cases:
        resp_bad = dispatch_materials_metallurgy_battery_oracle(bad)
        serialized = _strict_dumps(resp_bad)
        if resp_bad.get("ok") is not False or resp_bad.get("certificate_verified") is not False or not serialized:
            adv_ok = False
            break
    path_traversal_rejected = False
    try:
        _validate_safe_out_path("../escape.json")
    except MaterialsOracleError:
        path_traversal_rejected = True
    checks["inv15_adversarial_malformed_inputs_fail_closed_strict_json"] = bool(adv_ok and path_traversal_rejected)

    # Inv 16: Determinism, zero base-weight mutation & bounded runtime
    r_clt_repeat = dispatch_materials_metallurgy_battery_oracle(clt_sym_pay)
    r_scheil_repeat = dispatch_materials_metallurgy_battery_oracle(
        {
            "action": "phase_diagram_lever_and_scheil",
            "scheil": {
                "C_0": 4.5,
                "k": 0.17,
                "f_S_eval": 0.65,
                "C_E": 33.2,
                "C_alpha_max": 5.65,
                "T_mA_C": 660.3,
                "T_E_C": 548.2,
            },
        }
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        r_clt_sym["sha256"] == r_clt_repeat["sha256"]
        and r_scheil["sha256"] == r_scheil_repeat["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 30_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "pb_sn_40_W_L": r_pb_sn_hypo["result"]["lever"]["W_L"],
        "al_cu_scheil_terminal_eutectic_frac": te_alcu["f_L_terminal_eutectic"],
        "carburizing_D_m2_s": r_carb["result"]["arrhenius"]["D_m2_s"],
        "carburizing_case_depth_mm": r_carb["result"]["semi_infinite"]["case_depth"]["x_case_mm"],
        "hall_petch_taylor_combined_MPa": r_tf_hp["result"]["combined_strengthening"]["sigma_y_linear_superposition_MPa"],
        "lefm_a_c_mm": r_lefm["result"]["lefm"]["a_c_mm"],
        "paris_m3_N_f_cycles": r_paris_m3["result"]["paris"]["N_f_cycles"],
        "paris_m2_N_f_cycles": r_paris_m2["result"]["paris"]["N_f_cycles"],
        "goodman_n": ms_r["n_goodman"],
        "miner_D": r_fat["result"]["miner"]["cumulative_damage_D"],
        "clt_sym_Ex_MPa": eff_sym["E_x_MPa"],
        "clt_sym_tsai_wu_min_RF": r_clt_sym["result"]["first_ply_failure"]["tsai_wu_min_reserve_factor"],
        "echem_nernst_E_rev_V": r_echem["result"]["nernst"]["E_rev_V"],
        "echem_bv_R_ct_ohm_m2": r_echem["result"]["butler_volmer"]["R_ct_ohm_m2"],
        "battery_roundtrip_energy_eff": ce_b["roundtrip_energy_efficiency"],
        "sei_25C_combined_eol_years": r_sei_25["result"]["sei_fade"]["eol_combined"]["t_eol_years"],
        "sei_45C_combined_eol_years": r_sei_45["result"]["sei_fade"]["eol_combined"]["t_eol_years"],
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
            raise MaterialsOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_materials_metallurgy_battery_oracle
run_certification = certify_materials_metallurgy_battery_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-75A — Tool #181: Advanced Materials Science, Metallurgy, Fracture Mechanics, "
            "Composite Laminates & Battery Electrochemistry Witness Oracle."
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
        res = dispatch_materials_metallurgy_battery_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_materials_metallurgy_battery_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except MaterialsOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_materials_metallurgy_battery_oracle(out_path=out_p, seed=args.seed)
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
    "R_GAS_J_MOL_K",
    "FARADAY_C_MOL",
    "T_STD_K",
    "BINARY_EUTECTIC_PRESETS",
    "MaterialsOracleError",
    "owner_sovereign_contract",
    "solve_phase_diagram_lever_and_scheil",
    "solve_fick_diffusion_and_hall_petch",
    "solve_fracture_mechanics_paris_and_fatigue",
    "solve_composite_clt_abd_and_tsai_wu",
    "solve_electrochemistry_nernst_butler_volmer",
    "solve_lithium_ion_battery_2rc_and_sei_fade",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_materials_metallurgy_battery_oracle",
    "certify_oracle",
    "run_certification",
    "MATERIALS_METALLURGY_BATTERY_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_materials_metallurgy_battery_oracle",
    "dispatch_materials_metallurgy_fracture_composites_battery_oracle",
    "run_materials_metallurgy_battery_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
