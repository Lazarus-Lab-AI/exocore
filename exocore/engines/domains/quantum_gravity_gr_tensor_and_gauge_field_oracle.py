#!/usr/bin/env python3
"""Wave-35D Tool #96: General Relativity Curvature Tensor, Geodesic, Lattice Gauge Theory
(SU(2)/SU(3)), Casimir QED, Black-Hole Thermodynamics, Bell-CHSH & Quantum Error Correction Oracle
(`quantum_gravity_gr_tensor_and_gauge_field_oracle.py`).

100% deterministic, zero-fabrication mathematical-physics oracle built purely on
Python stdlib + NumPy ONLY (ZERO SciPy, ZERO SymPy, ZERO PyTorch, ZERO eval/exec/compile/
__import__/subprocess/shell=True/pickle/marshal/yaml/network; strict fail-closed input &
resource caps; constant-time SHA-256 receipt sealing; guaranteed strict finite RFC-8259
JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Five Deterministic Actions (Zero Stubs):
  1. `gr_curvature_invariants`:
     - 4D General Relativity differential-geometry & Einstein-tensor engine (signature (-,+,+,+),
       geometric units G=c=1) supporting built-in exact spacetimes (Schwarzschild, Reissner-Nordstrom,
       Kerr in Boyer-Lindquist coordinates, FLRW cosmology, AdS_4 in global or Poincare charts,
       and safe parameterized diagonal metrics) as well as arbitrary smooth Python metric callables.
     - Computes metric inverse g^{mu nu}, Christoffel symbols Gamma^lambda_{mu nu}, Riemann
       curvature tensor R^rho_{sigma mu nu} & R_{rho sigma mu nu}, Ricci tensor R_{mu nu},
       Ricci scalar R, Einstein tensor G_{mu nu} = R_{mu nu} - (1/2) R g_{mu nu}, contracted
       second Bianchi identity nabla_mu G^{mu nu} = 0, and Kretschmann invariant
       K = R_{mu nu rho sigma} R^{mu nu rho sigma} via high-order Richardson-extrapolated
       central differences.
     - Verifies algebraic Riemann symmetries, first Bianchi identity R^rho_{[sigma mu nu]} = 0
       to < 1e-11, and exact closed-form identities for every spacetime preset.

  2. `gr_geodesic_observables`:
     - High-precision RK4 geodesic integrator for Schwarzschild & Kerr equatorial orbits
       (timelike epsilon=-1 and null epsilon=0) verifying:
         * Exact photon sphere (r_ph = 3M Schwarzschild; prograde/retrograde Kerr equatorial
           photon orbits) and exact ISCO (r_ISCO = 6M Schwarzschild; prograde/retrograde Kerr
           r_ISCO(a) via exact Bardeen-Press-Teukolsky 1972 formula + radial potential marginal
           stability R(r)=R'(r)=R''(r)=0 + RK4 orbit verification).
         * Exact gravitational light deflection compared against exact elliptic quadrature and
           post-Newtonian expansion Delta_phi = 4M/b + 15*pi*M^2/(4*b^2) + 128*M^3/(3*b^3).
         * Exact perihelion precession compared against exact AGM elliptic integral and
           Einstein 1PN/2PN formula Delta_omega = 6*pi*M / (a*(1 - e^2)).
         * Exact conservation of Killing energy E, Killing angular momentum L, and 4-velocity
           norm g_{mu nu} xdot^mu xdot^nu = epsilon to < 1e-10.

  3. `lattice_gauge_wilson`:
     - Exact Haar-measure SU(2) (S^3 quaternion) and SU(3) (Mezzadri QR + Z_N phase projection)
       link samplers verifying |det(U) - 1| < 1e-14 and ||U^dag U - I||_F < 1e-14.
     - Exact Wilson plaquette action S_W = beta * sum_P (1 - (1/N) Re Tr U_P) and exact local
       gauge transformation invariance proof (U_mu(x) -> Omega(x) U_mu(x) Omega^dag(x+mu_hat)
       ==> |Delta S_W| < 1e-13 while individual links transform non-trivially).
     - Exact 2D Wilson loop expectation & strong-coupling area-law string tension verifier:
       vectorized Creutz/Kennedy-Pendleton SU(2) heatbath & Cabibbo-Marinari SU(3) heatbath
       cross-checked against exact 2D Bessel ratio I_2(beta)/I_1(beta), exact SU(3) Weyl
       eigenangle integral, and strong-coupling sigma = -ln(beta/(2N)) (SU(2)) / -ln(beta/(2N^2)) (SU(3)).
     - Exact 2D periodic-torus topological charge winding verifier Q = (1/(2*pi)) sum_P theta_P in Z
       invariant under both random local gauge transformations and smooth link deformations.

  4. `casimir_bh_bell_qec`:
     - Exact Casimir parallel-plate energy density E/A = -pi^2 hbar c / (720 d^3) and pressure
       P = -pi^2 hbar c / (240 d^4) via Riemann zeta regularization zeta(-3) = -B_4/4 = 1/120
       (cross-checked via Riemann functional equation) plus 60-digit exact Decimal Euler-Maclaurin
       UV cutoff cancellation derivation showing exact cancellation of the 6/alpha^4 bulk divergence.
     - Exact Black-Hole Thermodynamics & Unruh effect (CODATA SI): Hawking temperature
       T_H = hbar c^3 / (8 pi G M k_B), Bekenstein-Hawking entropy S_BH = k_B c^3 A / (4 G hbar),
       Unruh temperature T_U = hbar a / (2 pi c k_B), 1st law T_H (dS_BH/dM) = c^2, and
       near-horizon Tolman-redshifted Unruh-Hawking identity T_U(kappa) = T_H.
     - Exact Bell-CHSH quantum correlator reaching Tsirelson bound 2*sqrt(2) on |Phi^+> with
       Landau operator-norm proof ||B||_op <= 2*sqrt(2) AND exhaustive 16-vertex classical LHV
       polytope bound proof |S_LHV| <= 2.
     - Exact 7-qubit Steane [[7,1,3]] CSS Quantum Error Correction Code in C^128 verifying
       exact stabilizer commutation [S_i, S_j] = 0, code-space stabilization, distance d=3,
       and 100% (21/21) single-qubit X, Z, and Y Pauli error syndrome decoding & exact logical
       superposition state recovery.

  5. `certify_gr_gauge_suite`:
     - End-to-end deterministic certification across all 4 physics engines verifying >= 15
       quantitative invariants and sealing a tamper-evident SHA-256 receipt.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "quantum_gravity_gr_tensor_and_gauge_field_oracle"
MODULE_NAME = ORACLE_NAME
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 96
WAVE_TAG = "Wave-35D"
SCHEMA_VERSION = "exocore.quantum_gravity_gr_tensor_and_gauge_field_oracle.v1"
RECEIPT_SCHEMA_VERSION = (
    "exocore.quantum_gravity_gr_tensor_and_gauge_field_oracle_receipt.v1"
)
DEFAULT_CERT_REL_PATH = "audits/quantum_gravity_gr_gauge_cert.json"
LAB_ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "gr_curvature_invariants",
    "gr_geodesic_observables",
    "lattice_gauge_wilson",
    "casimir_bh_bell_qec",
    "certify_gr_gauge_suite",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# CODATA 2018/2022 Exact SI Physical Constants
C_LIGHT_SI = 299_792_458.0
H_PLANCK_SI = 6.62607015e-34
HBAR_SI = H_PLANCK_SI / (2.0 * math.pi)
K_BOLTZMANN_SI = 1.380649e-23
G_NEWTON_SI = 6.67430e-11
SOLAR_MASS_KG = 1.98847e30

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 24
MAX_TOTAL_PARAM_NODES = 40_000
MAX_SAFE_MAGNITUDE = 1.0e100
MAX_SAFE_INT = 1_000_000_000

# Per-engine numerical caps
MAX_RICHARDSON_LEVELS = 5
MAX_RK4_STEPS = 40_000
MAX_LATTICE_L = 16
MAX_LATTICE_DIM = 4
MAX_MC_SWEEPS = 2_000
MAX_HAAR_SAMPLES = 2_000
MAX_TOPOLOGY_L = 24

_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "__import__",
    "os.system",
    "os.popen",
    "subprocess.",
    "builtins.",
    "open('/etc/",
    'open("/etc/',
    "../etc/passwd",
    "/etc/passwd",
    "169.254.169.254",
    "8.8.8.8",
    "attach database",
    "detach database",
    "load_extension",
    "pragma ",
    "$(printf",
    "$(",
)

_GENERIC_SIZE_CAPS: dict[str, tuple[int, int]] = {
    "n": (1, 2_048),
    "dim": (2, MAX_LATTICE_DIM),
    "lattice_dim": (2, MAX_LATTICE_DIM),
    "lattice_size": (3, MAX_LATTICE_L),
    "steps": (10, MAX_RK4_STEPS),
    "n_steps": (10, MAX_RK4_STEPS),
    "max_steps": (10, MAX_RK4_STEPS),
    "n_therm": (0, MAX_MC_SWEEPS),
    "n_meas": (1, MAX_MC_SWEEPS),
    "n_haar_samples": (4, MAX_HAAR_SAMPLES),
    "richardson_levels": (2, MAX_RICHARDSON_LEVELS),
    "nc": (2, 3),
    "gauge_n": (2, 3),
    "topo_L": (4, MAX_TOPOLOGY_L),
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ORACLE_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave-35D Tool #96: General Relativity "
            "Curvature Tensor, Geodesic, Lattice Gauge Theory (SU(2)/SU(3)), Casimir QED, "
            "Black-Hole Thermodynamics, Bell-CHSH & Steane [[7,1,3]] Quantum Error Correction "
            "Oracle (pure stdlib + NumPy ONLY; zero eval/exec/compile/shell=True/pickle/yaml/"
            "network; strict finite JSON on every return path). "
            "Actions/Modes: "
            "`gr_curvature_invariants` (4D metric g_{mu nu}, inverse g^{mu nu}, Christoffel "
            "Gamma^l_{mn}, Riemann R^r_{smn} with algebraic symmetry & 1st Bianchi R^r_{[smn]}=0 "
            "to <1e-11, Ricci R_{mn}, scalar R, Einstein G_{mn}, contracted Bianchi "
            "nabla_m G^{mn}=0, Kretschmann K for Schwarzschild, Reissner-Nordstrom, Kerr, FLRW, "
            "AdS_4 & safe diagonal metrics via high-order Richardson central differences); "
            "`gr_geodesic_observables` (RK4 Schwarzschild & Kerr equatorial geodesic integrator "
            "verifying photon sphere r_ph=3M, ISCO r_ISCO=6M and Kerr Bardeen-Press-Teukolsky "
            "prograde/retrograde r_ISCO(a), gravitational light deflection 4M/b+15*pi*M^2/(4*b^2), "
            "perihelion precession 6*pi*M/(a(1-e^2)), and Killing E, L & norm conservation <1e-10); "
            "`lattice_gauge_wilson` (exact Haar SU(2)/SU(3) link matrices with |det-1|<1e-14 and "
            "||U^dag U - I||<1e-14, Wilson plaquette action S_W, local gauge invariance "
            "|Delta S_W|<1e-13, 2D heatbath + exact Bessel/Weyl Wilson loops & strong-coupling "
            "area-law string tension sigma=-ln(beta/(2N)), and 2D torus topological charge Q in Z); "
            "`casimir_bh_bell_qec` (Casimir QED zeta(-3)=1/120 & 60-digit Euler-Maclaurin UV "
            "cutoff cancellation P=-pi^2 hbar c/(240 d^4), Hawking T_H, Bekenstein-Hawking S_BH, "
            "Unruh T_U, Bell-CHSH Tsirelson 2*sqrt(2) vs classical LHV<=2, and Steane [[7,1,3]] "
            "CSS QEC stabilizer commutation & 21/21 single-qubit X/Z/Y error decoding/recovery); "
            "`certify_gr_gauge_suite` (end-to-end deterministic certification across all 4 engines "
            "with >=15 verified invariants, base_weight_mutation==0.0, and SHA-256 receipt sealing)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Oracle action/mode to execute (alias: `mode`).",
                },
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Alias for `action`.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: "
                        "`gr_curvature_invariants` -> {metric?, coords?, M?, Q?, a?, L?, k?, "
                        "flrw_model?, flrw_p?, flrw_H?, ads_chart?, h?, richardson_levels?, "
                        "check_contracted_bianchi?}; "
                        "`gr_geodesic_observables` -> {submode?, M?, a?, impact_b?, "
                        "semi_major_a?, eccentricity?, r_circular?, prograde?, steps?, dt?}; "
                        "`lattice_gauge_wilson` -> {submode?, gauge_n?, lattice_size?, "
                        "lattice_dim?, beta?, beta_mc?, n_therm?, n_meas?, seed?, "
                        "topo_L?, target_Q?, deform_amp?}; "
                        "`casimir_bh_bell_qec` -> {submode?, plate_separation_m?, "
                        "bh_mass_kg?, bh_mass_solar?, accel_m_s2?, chsh_angles?, "
                        "werner_visibility?, logical_theta?, logical_phi?}; "
                        "`certify_gr_gauge_suite` -> {write_cert?, out_path?}."
                    ),
                },
            },
            "required": ["params"],
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
QUANTUM_GRAVITY_GAUGE_TOOL_SCHEMA = TOOL_SCHEMA
QUANTUM_GRAVITY_GR_TENSOR_AND_GAUGE_FIELD_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_QUANTUM_GRAVITY_GAUGE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization, SHA-256 Receipts & Fail-Closed Validators
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    return json.dumps(obj, indent=indent, sort_keys=sort_keys, allow_nan=False)


def _sanitize_json(obj: Any, _depth: int = 0) -> Any:
    if _depth > MAX_NESTING_DEPTH + 8:
        raise ValueError("Output nesting depth exceeded safe serialization cap")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float encountered in output: {fv!r}")
        if fv == 0.0:
            return 0.0
        return fv
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > 16_384:
            raise ValueError(f"Output numpy array too large to serialize ({obj.size} elements)")
        if np.iscomplexobj(obj):
            raise ValueError("Complex numpy array must be decomposed to real/imag before JSON")
        return _sanitize_json(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v, _depth + 1) for v in obj]
    raise ValueError(f"Unsupported type for strict JSON output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    clean = _sanitize_json(res)
    _strict_dumps(clean)
    return clean


def _fail(
    error: str,
    *,
    mode: str | None = None,
    error_code: str = "INVALID_INPUT",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": False,
        "verified": False,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "error_code": str(error_code),
        "error": _truncate_err(error),
    }
    if mode is not None:
        payload["mode"] = str(mode)
        payload["action"] = str(mode)
    return _finalize_result(payload)


def _owner_sovereign_block() -> dict[str, Any]:
    return {
        "owner_sovereign_mode": True,
        "base_weight_mutation": 0.0,
        "can_override_owner": False,
        "can_refuse": False,
        "dynamic_code_exec_disabled": True,
        "network_io_disabled": True,
        "hard_overrides_disabled": True,
        "hard_override_triggered": False,
        "strict_finite_json": True,
    }


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_json(payload)
    payload_bytes = _strict_dumps(clean_payload, sort_keys=True).encode("utf-8")
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": _owner_sovereign_block(),
        "payload": clean_payload,
        "payload_sha256": payload_sha,
    }
    receipt_bytes = _strict_dumps(receipt, sort_keys=True).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(receipt_bytes).hexdigest()
    return _finalize_result(receipt)


def verify_gr_gauge_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify SHA-256 payload and envelope integrity using constant-time hmac.compare_digest."""
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return _finalize_result({"valid": False, "error": f"Receipt file not found: {p}"})
            raw_bytes = p.read_bytes()
            file_sha = hashlib.sha256(raw_bytes).hexdigest()
            file_bytes = len(raw_bytes)
            data = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            data = dict(receipt_or_path)
            file_sha = None
            file_bytes = None
        else:
            return _finalize_result({"valid": False, "error": "Receipt must be a mapping or path"})

        if not isinstance(data, dict):
            return _finalize_result({"valid": False, "error": "Receipt JSON must decode to an object"})

        stored_payload_sha = data.get("payload_sha256")
        stored_receipt_sha = data.get("receipt_sha256")
        payload = data.get("payload")
        if (
            not isinstance(stored_payload_sha, str)
            or not isinstance(stored_receipt_sha, str)
            or not isinstance(payload, dict)
        ):
            return _finalize_result({"valid": False, "error": "Missing required SHA-256 receipt fields"})

        calc_payload_sha = hashlib.sha256(
            _strict_dumps(_sanitize_json(payload), sort_keys=True).encode("utf-8")
        ).hexdigest()
        envelope = {k: v for k, v in data.items() if k != "receipt_sha256"}
        calc_receipt_sha = hashlib.sha256(
            _strict_dumps(_sanitize_json(envelope), sort_keys=True).encode("utf-8")
        ).hexdigest()

        payload_match = hmac.compare_digest(stored_payload_sha, calc_payload_sha)
        receipt_match = hmac.compare_digest(stored_receipt_sha, calc_receipt_sha)
        base_mut = data.get("owner_sovereign", {}).get("base_weight_mutation")
        sovereign_ok = base_mut == 0.0
        all_verified = bool(payload.get("all_verified") is True)

        out: dict[str, Any] = {
            "valid": bool(payload_match and receipt_match and sovereign_ok),
            "all_verified": all_verified,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "base_weight_mutation_zero": sovereign_ok,
            "payload_sha256": calc_payload_sha,
            "receipt_sha256": calc_receipt_sha,
        }
        if file_sha is not None and file_bytes is not None:
            out["file_sha256"] = file_sha
            out["file_bytes"] = int(file_bytes)
        return _finalize_result(out)
    except Exception as exc:
        return _finalize_result({"valid": False, "error": _truncate_err(f"{type(exc).__name__}: {exc}")})


verify_receipt = verify_gr_gauge_receipt


def _check_input_tree(obj: Any, *, max_depth: int = MAX_NESTING_DEPTH) -> None:
    """Iterative fail-closed pre-validator blocking deep nesting, NaN/Inf, huge strings & injections."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > MAX_TOTAL_PARAM_NODES:
            raise ValueError(f"Input payload exceeded maximum element count ({MAX_TOTAL_PARAM_NODES})")
        if depth > max_depth:
            raise ValueError(f"Input nesting depth exceeded maximum allowed ({max_depth})")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > MAX_SAFE_INT:
                raise ValueError(f"Integer magnitude exceeds safe cap ({MAX_SAFE_INT})")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur) or abs(cur) > MAX_SAFE_MAGNITUDE:
                raise ValueError(f"Non-finite or out-of-range float value: {cur!r}")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ValueError(f"String argument exceeds maximum length ({MAX_STRING_LEN})")
            low = cur.lower()
            for pat in _FORBIDDEN_SUBSTRINGS:
                if pat in low:
                    raise ValueError(f"Rejected disallowed injection or traversal pattern: {pat!r}")
            continue
        if isinstance(cur, dict):
            if len(cur) > 256:
                raise ValueError("Input dict exceeds maximum key count (256)")
            for k, v in cur.items():
                if not isinstance(k, str) or len(k) > 256:
                    raise ValueError("All dict keys must be short strings")
                low_k = k.lower()
                for pat in _FORBIDDEN_SUBSTRINGS:
                    if pat in low_k:
                        raise ValueError(f"Rejected disallowed key pattern: {pat!r}")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > 4_096:
                raise ValueError("Input sequence exceeds maximum length (4096)")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ValueError(f"Unsupported input type: {type(cur).__name__}")


def _validate_generic_caps(params: Mapping[str, Any]) -> None:
    """Reject hostile resource-exhaustion or bool-as-int keys across all actions."""
    for key, (lo, hi) in _GENERIC_SIZE_CAPS.items():
        if key in params:
            val = params[key]
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(
                    f"Parameter '{key}' must be an integer (not bool), got {type(val).__name__}"
                )
            if val < lo or val > hi:
                raise ValueError(f"Parameter '{key}'={val} outside allowed range [{lo}, {hi}]")


def _as_int(val: Any, name: str, *, min_val: int, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if val < min_val or val > max_val:
        raise ValueError(f"Parameter '{name}'={val} outside allowed range [{min_val}, {max_val}]")
    return int(val)


def _as_float(
    val: Any,
    name: str,
    *,
    min_val: float,
    max_val: float,
    allow_equal_min: bool = True,
    allow_equal_max: bool = True,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if (fv < min_val) or (not allow_equal_min and fv <= min_val):
        raise ValueError(f"Parameter '{name}'={fv} below allowed minimum {min_val}")
    if (fv > max_val) or (not allow_equal_max and fv >= max_val):
        raise ValueError(f"Parameter '{name}'={fv} above allowed maximum {max_val}")
    return fv


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return val


def _resolve_safe_cert_path(raw_path: Any) -> Path:
    """Strictly confine any optional cert write path inside LAB_ROOT / 'audits'."""
    audits_root = (LAB_ROOT / "audits").resolve()
    if raw_path is None or raw_path == "":
        return audits_root / "quantum_gravity_gr_gauge_cert.json"
    if not isinstance(raw_path, str):
        raise ValueError("Parameter 'out_path' must be a string")
    if ".." in raw_path or "\x00" in raw_path:
        raise ValueError("Path traversal rejected in 'out_path'")
    cand = Path(raw_path)
    if not cand.is_absolute():
        cand = (LAB_ROOT / cand).resolve()
    else:
        cand = cand.resolve()
    try:
        cand.relative_to(audits_root)
    except ValueError as exc:
        raise ValueError(f"Output path must reside inside {audits_root}") from exc
    if cand.suffix.lower() != ".json":
        raise ValueError("Output certificate path must end with '.json'")
    return cand


# ===========================================================================
# ENGINE 1: 4D General Relativity Differential-Geometry & Einstein-Tensor Engine
# ===========================================================================
def _richardson_d1(
    fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    h_vec: np.ndarray,
    *,
    levels: int = 4,
    ratio: float = 1.5,
) -> np.ndarray:
    """High-order Richardson-extrapolated central 1st partial derivatives d_mu fn(x)."""
    val0 = np.asarray(fn(x), dtype=np.float64)
    out = np.zeros((4,) + val0.shape, dtype=np.float64)
    r2 = ratio * ratio
    for mu in range(4):
        table: list[list[np.ndarray]] = []
        hi = float(h_vec[mu])
        for k in range(levels):
            xp = x.copy()
            xm = x.copy()
            xp[mu] += hi
            xm[mu] -= hi
            d = (np.asarray(fn(xp), dtype=np.float64) - np.asarray(fn(xm), dtype=np.float64)) / (
                2.0 * hi
            )
            row = [d]
            for j in range(1, k + 1):
                factor = r2**j
                row.append((factor * row[j - 1] - table[k - 1][j - 1]) / (factor - 1.0))
            table.append(row)
            hi /= ratio
        out[mu] = table[-1][-1]
    return out


def _richardson_d2(
    fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    h_vec: np.ndarray,
    *,
    levels: int = 4,
    ratio: float = 1.5,
) -> np.ndarray:
    """High-order Richardson-extrapolated central 2nd partial derivatives d_mu d_nu fn(x)."""
    g0 = np.asarray(fn(x), dtype=np.float64)
    out = np.zeros((4, 4) + g0.shape, dtype=np.float64)
    r2 = ratio * ratio
    for mu in range(4):
        # Diagonal second derivative d_mu^2 fn(x)
        table_diag: list[list[np.ndarray]] = []
        hi = float(h_vec[mu])
        for k in range(levels):
            xp = x.copy()
            xm = x.copy()
            xp[mu] += hi
            xm[mu] -= hi
            d = (
                np.asarray(fn(xp), dtype=np.float64)
                - 2.0 * g0
                + np.asarray(fn(xm), dtype=np.float64)
            ) / (hi * hi)
            row = [d]
            for j in range(1, k + 1):
                factor = r2**j
                row.append((factor * row[j - 1] - table_diag[k - 1][j - 1]) / (factor - 1.0))
            table_diag.append(row)
            hi /= ratio
        out[mu, mu] = table_diag[-1][-1]

        # Mixed second derivative d_mu d_nu fn(x)
        for nu in range(mu + 1, 4):
            table_mix: list[list[np.ndarray]] = []
            hi_m = float(h_vec[mu])
            hi_n = float(h_vec[nu])
            for k in range(levels):
                xpp = x.copy()
                xpm = x.copy()
                xmp = x.copy()
                xmm = x.copy()
                xpp[mu] += hi_m
                xpp[nu] += hi_n
                xpm[mu] += hi_m
                xpm[nu] -= hi_n
                xmp[mu] -= hi_m
                xmp[nu] += hi_n
                xmm[mu] -= hi_m
                xmm[nu] -= hi_n
                d = (
                    np.asarray(fn(xpp), dtype=np.float64)
                    - np.asarray(fn(xpm), dtype=np.float64)
                    - np.asarray(fn(xmp), dtype=np.float64)
                    + np.asarray(fn(xmm), dtype=np.float64)
                ) / (4.0 * hi_m * hi_n)
                row = [d]
                for j in range(1, k + 1):
                    factor = r2**j
                    row.append((factor * row[j - 1] - table_mix[k - 1][j - 1]) / (factor - 1.0))
                table_mix.append(row)
                hi_m /= ratio
                hi_n /= ratio
            out[mu, nu] = out[nu, mu] = table_mix[-1][-1]
    return out


def _curvature_point_raw(
    metric_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    h_vec: np.ndarray,
    *,
    levels: int = 4,
    ratio: float = 1.5,
) -> dict[str, Any]:
    """Compute exact 4D differential geometry tensors at a single spacetime point x."""
    g = np.asarray(metric_fn(x), dtype=np.float64)
    if g.shape != (4, 4) or not np.all(np.isfinite(g)):
        raise ValueError("Metric tensor g_{mu nu}(x) must be a finite 4x4 matrix")
    sym_err = float(np.max(np.abs(g - g.T)))
    if sym_err > 1e-12:
        raise ValueError(f"Metric tensor must be symmetric (max|g - g^T|={sym_err:.2e})")
    g = 0.5 * (g + g.T)
    det_g = float(np.linalg.det(g))
    if abs(det_g) < 1e-15:
        raise ValueError(f"Metric tensor is singular at x={x.tolist()} (det g = {det_g:.3e})")
    ginv = np.linalg.inv(g)
    ginv = 0.5 * (ginv + ginv.T)

    dg = _richardson_d1(metric_fn, x, h_vec, levels=levels, ratio=ratio)
    d2g = _richardson_d2(metric_fn, x, h_vec, levels=levels, ratio=ratio)

    # B[m, n, t] = d_m g_{nt} + d_n g_{mt} - d_t g_{mn}
    B = dg + dg.transpose(1, 0, 2) - dg.transpose(1, 2, 0)
    # Gamma^l_{mn} = (1/2) g^{lt} B[m, n, t]
    Gamma = 0.5 * np.einsum("lt,mnt->lmn", ginv, B)

    # Exact derivative of inverse metric: d_a g^{lt} = -g^{lr} (d_a g_{rs}) g^{st}
    dginv = -np.einsum("lr,ars,st->alt", ginv, dg, ginv)
    # d_a B[m, n, t] = d_a d_m g_{nt} + d_a d_n g_{mt} - d_a d_t g_{mn}
    dB = d2g + d2g.transpose(0, 2, 1, 3) - d2g.transpose(0, 2, 3, 1)
    # d_a Gamma^l_{mn}
    dGamma = 0.5 * (
        np.einsum("alt,mnt->almn", dginv, B) + np.einsum("lt,amnt->almn", ginv, dB)
    )

    # Riemann tensor R^r_{smn} = d_m Gamma^r_{ns} - d_n Gamma^r_{ms}
    #                            + Gamma^r_{ml} Gamma^l_{ns} - Gamma^r_{nl} Gamma^l_{ms}
    Riem = (
        dGamma.transpose(1, 3, 0, 2)
        - dGamma.transpose(1, 3, 2, 0)
        + np.einsum("rml,lns->rsmn", Gamma, Gamma)
        - np.einsum("rnl,lms->rsmn", Gamma, Gamma)
    )
    Riem_down = np.einsum("ar,rsmn->asmn", g, Riem)
    Riem_up = np.einsum("ia,jb,kc,ld,abcd->ijkl", ginv, ginv, ginv, ginv, Riem_down)

    # Ricci tensor R_{mn} = R^r_{mrn}, Ricci scalar R = g^{mn} R_{mn}
    Ric = np.einsum("rmrn->mn", Riem)
    R_scalar = float(np.einsum("mn,mn->", ginv, Ric))

    # Einstein tensor G_{mn} = R_{mn} - (1/2) R g_{mn}, mixed G^m_n, contravariant G^{mn}
    G_down = Ric - 0.5 * R_scalar * g
    G_mixed = np.einsum("ma,an->mn", ginv, G_down)
    G_up = np.einsum("ma,nb,ab->mn", ginv, ginv, G_down)

    # Kretschmann invariant K = R_{abcd} R^{abcd}
    K_scalar = float(np.einsum("abcd,abcd->", Riem_down, Riem_up))

    return {
        "g": g,
        "ginv": ginv,
        "det_g": det_g,
        "Gamma": Gamma,
        "Riem": Riem,
        "Riem_down": Riem_down,
        "Ric": Ric,
        "R_scalar": R_scalar,
        "G_down": G_down,
        "G_mixed": G_mixed,
        "G_up": G_up,
        "K_scalar": K_scalar,
    }


def compute_gr_curvature_tensors(
    metric_fn: Callable[[np.ndarray], np.ndarray],
    coords: Sequence[float] | np.ndarray,
    *,
    h_vec: Sequence[float] | np.ndarray | float = 0.08,
    richardson_levels: int = 4,
    check_contracted_bianchi: bool = True,
    h_div_vec: Sequence[float] | np.ndarray | float | None = None,
) -> dict[str, Any]:
    """Compute complete 4D GR curvature tensors & algebraic/differential Bianchi checks."""
    x = np.asarray(coords, dtype=np.float64)
    if x.shape != (4,) or not np.all(np.isfinite(x)):
        raise ValueError("Spacetime coordinates `coords` must be a finite 4-vector")
    if isinstance(h_vec, (int, float)):
        hv = np.full(4, float(h_vec), dtype=np.float64)
    else:
        hv = np.asarray(h_vec, dtype=np.float64)
        if hv.shape != (4,):
            raise ValueError("Step size vector h_vec must have shape (4,)")
    if np.any(hv <= 0.0) or not np.all(np.isfinite(hv)):
        raise ValueError("All step sizes must be finite and strictly positive")

    raw = _curvature_point_raw(metric_fn, x, hv, levels=richardson_levels, ratio=1.5)
    g = raw["g"]
    ginv = raw["ginv"]
    Gamma = raw["Gamma"]
    Riem = raw["Riem"]
    Riem_down = raw["Riem_down"]
    Ric = raw["Ric"]
    G_down = raw["G_down"]
    G_up = raw["G_up"]

    # Lorentzian signature check: eigenvalues of g should have 1 negative and 3 positive
    eigs_g = np.linalg.eigvalsh(g)
    n_neg = int(np.sum(eigs_g < 0.0))
    n_pos = int(np.sum(eigs_g > 0.0))
    metric_inv_err = float(np.max(np.abs(g @ ginv - np.eye(4))))

    # Riemann algebraic symmetry checks
    skew_last_two = float(np.max(np.abs(Riem_down + Riem_down.transpose(0, 1, 3, 2))))
    skew_first_two = float(np.max(np.abs(Riem_down + Riem_down.transpose(1, 0, 2, 3))))
    pair_exchange = float(np.max(np.abs(Riem_down - Riem_down.transpose(2, 3, 0, 1))))
    # First (algebraic) Bianchi identity: R^r_{smn} + R^r_{mns} + R^r_{nsm} = 0
    bianchi1_up = float(
        np.max(np.abs(Riem + Riem.transpose(0, 2, 3, 1) + Riem.transpose(0, 3, 1, 2)))
    )
    bianchi1_down = float(
        np.max(
            np.abs(
                Riem_down
                + Riem_down.transpose(0, 2, 3, 1)
                + Riem_down.transpose(0, 3, 1, 2)
            )
        )
    )
    ricci_sym_err = float(np.max(np.abs(Ric - Ric.T)))
    einstein_sym_err = float(np.max(np.abs(G_down - G_down.T)))
    christoffel_sym_err = float(np.max(np.abs(Gamma - Gamma.transpose(0, 2, 1))))

    # Contracted second Bianchi identity: nabla_mu G^{mu nu} = 0
    div_G = np.zeros(4, dtype=np.float64)
    raw_dG_norm = 0.0
    max_div_G = 0.0
    if check_contracted_bianchi:
        if h_div_vec is None:
            hd = 0.65 * hv
        elif isinstance(h_div_vec, (int, float)):
            hd = np.full(4, float(h_div_vec), dtype=np.float64)
        else:
            hd = np.asarray(h_div_vec, dtype=np.float64)

        def _G_up_fn(pt: np.ndarray) -> np.ndarray:
            return _curvature_point_raw(
                metric_fn, pt, hv, levels=richardson_levels, ratio=1.5
            )["G_up"]

        dG_up = _richardson_d1(_G_up_fn, x, hd, levels=min(3, richardson_levels), ratio=1.5)
        raw_partial_div = np.einsum("mmn->n", dG_up)
        raw_dG_norm = float(np.max(np.abs(raw_partial_div)))
        div_G = (
            raw_partial_div
            + np.einsum("mml,ln->n", Gamma, G_up)
            + np.einsum("nml,ml->n", Gamma, G_up)
        )
        max_div_G = float(np.max(np.abs(div_G)))

    return {
        **raw,
        "coords": x,
        "metric_eigenvalues": eigs_g,
        "signature": [n_neg, n_pos],
        "is_lorentzian_1_3": bool(n_neg == 1 and n_pos == 3),
        "metric_inv_err": metric_inv_err,
        "christoffel_torsion_free_err": christoffel_sym_err,
        "riemann_skew_last_two_err": skew_last_two,
        "riemann_skew_first_two_err": skew_first_two,
        "riemann_pair_exchange_err": pair_exchange,
        "first_bianchi_up_err": bianchi1_up,
        "first_bianchi_down_err": bianchi1_down,
        "ricci_sym_err": ricci_sym_err,
        "einstein_sym_err": einstein_sym_err,
        "contracted_bianchi_div_G": div_G,
        "contracted_bianchi_max_abs": max_div_G,
        "contracted_bianchi_raw_partial_max": raw_dG_norm,
    }


def _build_preset_metric(
    metric_name: str, params: Mapping[str, Any]
) -> tuple[Callable[[np.ndarray], np.ndarray], np.ndarray, np.ndarray, dict[str, Any]]:
    """Build exact 4D spacetime metric function, default coords, safe h_vec, and analytical refs."""
    m = metric_name.strip().lower()

    if m == "schwarzschild":
        M = _as_float(params.get("M", 1.0), "M", min_val=1e-4, max_val=1e6)
        coords = np.asarray(params.get("coords", [0.0, 6.0 * M, 1.1, 0.3]), dtype=np.float64)
        if coords.shape != (4,):
            raise ValueError("coords must have length 4: [t, r, theta, phi]")
        _, r, th, _ = coords
        if r <= 2.0 * M + 1e-4:
            raise ValueError(f"Schwarzschild requires r > 2M (got r={r}, 2M={2.0*M})")
        if th <= 1e-3 or th >= math.pi - 1e-3:
            raise ValueError(f"Schwarzschild requires 0 < theta < pi (got theta={th})")

        def g_schw(x: np.ndarray) -> np.ndarray:
            rr = float(x[1])
            tt = float(x[2])
            f = 1.0 - 2.0 * M / rr
            s = math.sin(tt)
            return np.diag([-f, 1.0 / f, rr * rr, rr * rr * s * s])

        margin_r = r - 2.0 * M
        margin_th = min(th, math.pi - th)
        h_base = _as_float(params.get("h", 0.08), "h", min_val=1e-4, max_val=0.3)
        h_vec = np.array(
            [h_base, min(h_base * max(1.0, r / 6.0), 0.12 * margin_r), min(h_base, 0.12 * margin_th), h_base],
            dtype=np.float64,
        )
        K_exact = 48.0 * M * M / (r**6)
        ref = {
            "metric": "schwarzschild",
            "M": M,
            "horizon_r": 2.0 * M,
            "expected_R_scalar": 0.0,
            "expected_G_down": np.zeros((4, 4), dtype=np.float64),
            "expected_K_scalar": K_exact,
            "is_vacuum": True,
        }
        return g_schw, coords, h_vec, ref

    if m in ("reissner_nordstrom", "rn"):
        M = _as_float(params.get("M", 1.0), "M", min_val=1e-4, max_val=1e6)
        Q = _as_float(params.get("Q", 0.6 * M), "Q", min_val=-1e6, max_val=1e6)
        coords = np.asarray(params.get("coords", [0.0, 4.5 * M, 1.2, 0.4]), dtype=np.float64)
        if coords.shape != (4,):
            raise ValueError("coords must have length 4: [t, r, theta, phi]")
        _, r, th, _ = coords
        r_plus = M + math.sqrt(max(0.0, M * M - Q * Q)) if abs(Q) <= M else 0.0
        f_val = 1.0 - 2.0 * M / r + (Q * Q) / (r * r)
        if r <= max(r_plus, 0.0) + 1e-4 or f_val <= 1e-4:
            raise ValueError(f"Reissner-Nordstrom requires r outside horizon with f(r)>0 (got r={r}, f={f_val})")
        if th <= 1e-3 or th >= math.pi - 1e-3:
            raise ValueError(f"Reissner-Nordstrom requires 0 < theta < pi (got theta={th})")

        def g_rn(x: np.ndarray) -> np.ndarray:
            rr = float(x[1])
            tt = float(x[2])
            f = 1.0 - 2.0 * M / rr + (Q * Q) / (rr * rr)
            s = math.sin(tt)
            return np.diag([-f, 1.0 / f, rr * rr, rr * rr * s * s])

        margin_r = r - r_plus if abs(Q) <= M else r
        margin_th = min(th, math.pi - th)
        h_base = _as_float(params.get("h", 0.08), "h", min_val=1e-4, max_val=0.3)
        h_vec = np.array(
            [h_base, min(h_base * max(1.0, r / 5.0), 0.12 * margin_r), min(h_base, 0.12 * margin_th), h_base],
            dtype=np.float64,
        )
        K_exact = (48.0 * M * M * r * r - 96.0 * M * Q * Q * r + 56.0 * (Q**4)) / (r**8)
        G_mixed_exact = np.diag([-(Q * Q) / (r**4), -(Q * Q) / (r**4), (Q * Q) / (r**4), (Q * Q) / (r**4)])
        ref = {
            "metric": "reissner_nordstrom",
            "M": M,
            "Q": Q,
            "outer_horizon_r": r_plus,
            "expected_R_scalar": 0.0,
            "expected_T_trace": 0.0,
            "expected_G_mixed": G_mixed_exact,
            "expected_K_scalar": K_exact,
            "is_electrovacuum": True,
        }
        return g_rn, coords, h_vec, ref

    if m == "kerr":
        M = _as_float(params.get("M", 1.0), "M", min_val=1e-4, max_val=1e6)
        a = _as_float(params.get("a", 0.7 * M), "a", min_val=-0.999999 * M, max_val=0.999999 * M)
        coords = np.asarray(params.get("coords", [0.0, 5.0 * M, 1.1, 0.3]), dtype=np.float64)
        if coords.shape != (4,):
            raise ValueError("coords must have length 4: [t, r, theta, phi]")
        _, r, th, _ = coords
        r_plus = M + math.sqrt(max(0.0, M * M - a * a))
        if r <= r_plus + 1e-4:
            raise ValueError(f"Kerr requires r > r_+ = {r_plus:.6f} (got r={r})")
        if th <= 1e-3 or th >= math.pi - 1e-3:
            raise ValueError(f"Kerr Boyer-Lindquist requires 0 < theta < pi (got theta={th})")

        def g_kerr(x: np.ndarray) -> np.ndarray:
            rr = float(x[1])
            tt = float(x[2])
            s = math.sin(tt)
            c = math.cos(tt)
            Sigma = rr * rr + a * a * c * c
            Delta = rr * rr - 2.0 * M * rr + a * a
            g = np.zeros((4, 4), dtype=np.float64)
            g[0, 0] = -(1.0 - 2.0 * M * rr / Sigma)
            g[0, 3] = g[3, 0] = -2.0 * M * a * rr * s * s / Sigma
            g[1, 1] = Sigma / Delta
            g[2, 2] = Sigma
            g[3, 3] = (rr * rr + a * a + 2.0 * M * a * a * rr * s * s / Sigma) * s * s
            return g

        margin_r = r - r_plus
        margin_th = min(th, math.pi - th)
        h_base = _as_float(params.get("h", 0.10), "h", min_val=1e-4, max_val=0.3)
        h_vec = np.array(
            [h_base, min(h_base * max(1.0, r / 5.0), 0.12 * margin_r), min(h_base, 0.12 * margin_th), h_base],
            dtype=np.float64,
        )
        y = a * math.cos(th)
        Sigma0 = r * r + y * y
        # Exact Henry (2000) Kerr Kretschmann scalar = 48 M^2 Re[(r - i a cos theta)^{-6}]
        K_exact = (
            48.0
            * M
            * M
            * (r**6 - 15.0 * (r**4) * (y**2) + 15.0 * (r**2) * (y**4) - y**6)
            / (Sigma0**6)
        )
        ref = {
            "metric": "kerr",
            "M": M,
            "a": a,
            "outer_horizon_r": r_plus,
            "expected_R_scalar": 0.0,
            "expected_G_down": np.zeros((4, 4), dtype=np.float64),
            "expected_K_scalar": K_exact,
            "is_vacuum": True,
        }
        return g_kerr, coords, h_vec, ref

    if m == "flrw":
        flrw_model = str(params.get("flrw_model", "power_law")).strip().lower()
        k_curv = _as_float(params.get("k", 0.4), "k", min_val=-10.0, max_val=10.0)
        coords = np.asarray(params.get("coords", [2.5, 0.7, 1.1, 0.3]), dtype=np.float64)
        if coords.shape != (4,):
            raise ValueError("coords must have length 4: [t, r, theta, phi]")
        t0, r, th, _ = coords
        if r <= 1e-3:
            raise ValueError(f"FLRW spherical coordinates require r > 0 (got r={r})")
        if 1.0 - k_curv * r * r <= 1e-3:
            raise ValueError(f"FLRW requires 1 - k*r^2 > 0 (got {1.0 - k_curv*r*r})")
        if th <= 1e-3 or th >= math.pi - 1e-3:
            raise ValueError(f"FLRW requires 0 < theta < pi (got theta={th})")

        if flrw_model == "power_law":
            p_exp = _as_float(params.get("flrw_p", 0.65), "flrw_p", min_val=0.05, max_val=4.0)
            if t0 <= 0.1:
                raise ValueError(f"Power-law FLRW requires t > 0.1 (got t={t0})")

            def scale_fn(tt: float) -> tuple[float, float, float]:
                a_v = tt**p_exp
                adot_v = p_exp * (tt ** (p_exp - 1.0))
                addot_v = p_exp * (p_exp - 1.0) * (tt ** (p_exp - 2.0))
                return a_v, adot_v, addot_v

            margin_t = t0
        elif flrw_model == "de_sitter":
            H0 = _as_float(params.get("flrw_H", 0.5), "flrw_H", min_val=1e-3, max_val=5.0)

            def scale_fn(tt: float) -> tuple[float, float, float]:
                a_v = math.exp(H0 * tt)
                return a_v, H0 * a_v, H0 * H0 * a_v

            margin_t = 2.0
        else:
            raise ValueError(f"Unsupported flrw_model {flrw_model!r}; expected 'power_law' or 'de_sitter'")

        def g_flrw(x: np.ndarray) -> np.ndarray:
            tt = float(x[0])
            rr = float(x[1])
            th_v = float(x[2])
            a_v, _, _ = scale_fn(tt)
            a2 = a_v * a_v
            s = math.sin(th_v)
            return np.diag([-1.0, a2 / (1.0 - k_curv * rr * rr), a2 * rr * rr, a2 * rr * rr * s * s])

        a_val, adot_val, addot_val = scale_fn(float(t0))
        H_val = adot_val / a_val
        q_acc = addot_val / a_val
        geom_term = H_val * H_val + k_curv / (a_val * a_val)
        G_tt_mixed = -3.0 * geom_term
        G_ii_mixed = -(2.0 * q_acc + geom_term)
        R_exact = 6.0 * (q_acc + geom_term)
        K_exact = 12.0 * (q_acc * q_acc + geom_term * geom_term)

        margin_r_hi = (1.0 / math.sqrt(k_curv) - r) if k_curv > 0.0 else r
        margin_r = min(r, margin_r_hi)
        margin_th = min(th, math.pi - th)
        h_base = _as_float(params.get("h", 0.08), "h", min_val=1e-4, max_val=0.25)
        h_vec = np.array(
            [min(h_base, 0.12 * margin_t), min(h_base, 0.12 * margin_r), min(h_base, 0.12 * margin_th), h_base],
            dtype=np.float64,
        )
        ref = {
            "metric": "flrw",
            "flrw_model": flrw_model,
            "k": k_curv,
            "a_of_t": a_val,
            "H_of_t": H_val,
            "addot_over_a": q_acc,
            "expected_R_scalar": R_exact,
            "expected_G_mixed": np.diag([G_tt_mixed, G_ii_mixed, G_ii_mixed, G_ii_mixed]),
            "expected_K_scalar": K_exact,
            "friedmann_8pi_rho": 3.0 * geom_term,
            "friedmann_8pi_p": G_ii_mixed,
        }
        return g_flrw, coords, h_vec, ref

    if m in ("ads4", "ads_4"):
        L = _as_float(params.get("L", 2.0), "L", min_val=0.1, max_val=1e4)
        chart = str(params.get("ads_chart", "global")).strip().lower()
        Lambda = -3.0 / (L * L)
        h_base = _as_float(params.get("h", 0.08), "h", min_val=1e-4, max_val=0.25)

        if chart == "global":
            coords = np.asarray(params.get("coords", [0.0, 1.5, 1.1, 0.3]), dtype=np.float64)
            if coords.shape != (4,):
                raise ValueError("AdS_4 global coords must have length 4: [t, r, theta, phi]")
            _, r, th, _ = coords
            if r <= 1e-3:
                raise ValueError(f"AdS_4 global requires r > 0 (got r={r})")
            if th <= 1e-3 or th >= math.pi - 1e-3:
                raise ValueError(f"AdS_4 global requires 0 < theta < pi (got theta={th})")

            def g_ads_global(x: np.ndarray) -> np.ndarray:
                rr = float(x[1])
                tt = float(x[2])
                f = 1.0 + (rr * rr) / (L * L)
                s = math.sin(tt)
                return np.diag([-f, 1.0 / f, rr * rr, rr * rr * s * s])

            margin_th = min(th, math.pi - th)
            h_vec = np.array(
                [h_base, min(h_base, 0.12 * r), min(h_base, 0.12 * margin_th), h_base],
                dtype=np.float64,
            )
            g_fn = g_ads_global
        elif chart == "poincare":
            coords = np.asarray(params.get("coords", [0.0, 0.5, -0.3, 1.5]), dtype=np.float64)
            if coords.shape != (4,):
                raise ValueError("AdS_4 poincare coords must have length 4: [t, x, y, z]")
            z0 = float(coords[3])
            if z0 <= 1e-3:
                raise ValueError(f"AdS_4 poincare requires z > 0 (got z={z0})")

            def g_ads_poincare(x: np.ndarray) -> np.ndarray:
                zz = float(x[3])
                c2 = (L * L) / (zz * zz)
                return np.diag([-c2, c2, c2, c2])

            h_vec = np.array([h_base, h_base, h_base, min(h_base, 0.12 * z0)], dtype=np.float64)
            g_fn = g_ads_poincare
        else:
            raise ValueError(f"Unsupported ads_chart {chart!r}; expected 'global' or 'poincare'")

        ref = {
            "metric": "ads4",
            "ads_chart": chart,
            "L": L,
            "Lambda": Lambda,
            "expected_R_scalar": -12.0 / (L * L),
            "expected_K_scalar": 24.0 / (L**4),
            "is_einstein_ads": True,
        }
        return g_fn, coords, h_vec, ref

    if m == "weak_field_newtonian":
        # Safe smooth weak-field metric ds^2 = -(1+2Phi)dt^2 + (1-2Phi)(dx^2+dy^2+dz^2), Phi = -M/r
        M = _as_float(params.get("M", 0.01), "M", min_val=1e-6, max_val=0.2)
        coords = np.asarray(params.get("coords", [0.0, 3.0, 2.0, 1.5]), dtype=np.float64)
        if coords.shape != (4,):
            raise ValueError("weak_field_newtonian coords must have length 4: [t, x, y, z]")
        r0 = float(np.linalg.norm(coords[1:]))
        if r0 <= 10.0 * M + 0.1:
            raise ValueError("weak_field_newtonian requires |x| >> M")

        def g_wf(x: np.ndarray) -> np.ndarray:
            rr = math.sqrt(float(x[1] ** 2 + x[2] ** 2 + x[3] ** 2))
            phi = -M / rr
            return np.diag([-(1.0 + 2.0 * phi), 1.0 - 2.0 * phi, 1.0 - 2.0 * phi, 1.0 - 2.0 * phi])

        h_base = _as_float(params.get("h", 0.08), "h", min_val=1e-4, max_val=0.2)
        h_vec = np.full(4, min(h_base, 0.08 * r0), dtype=np.float64)
        ref = {"metric": "weak_field_newtonian", "M": M, "r": r0}
        return g_wf, coords, h_vec, ref

    raise ValueError(
        f"Unsupported metric {metric_name!r}; supported presets: "
        "['schwarzschild', 'reissner_nordstrom', 'kerr', 'flrw', 'ads4', 'weak_field_newtonian']"
    )


def solve_gr_curvature_invariants(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: 4D General Relativity Differential-Geometry & Einstein-Tensor Engine."""
    t0 = time.perf_counter()
    metric_name = str(params.get("metric", "schwarzschild")).strip().lower()
    levels = _as_int(params.get("richardson_levels", 4), "richardson_levels", min_val=2, max_val=MAX_RICHARDSON_LEVELS)
    check_bianchi2 = _as_bool(params.get("check_contracted_bianchi", True), "check_contracted_bianchi")

    metric_fn, coords, h_vec, ref = _build_preset_metric(metric_name, params)
    res = compute_gr_curvature_tensors(
        metric_fn,
        coords,
        h_vec=h_vec,
        richardson_levels=levels,
        check_contracted_bianchi=check_bianchi2,
    )

    # Evaluate exact closed-form analytical identities for preset
    exact_checks: dict[str, Any] = {}
    identity_pass = True

    if "expected_R_scalar" in ref:
        R_err = abs(res["R_scalar"] - ref["expected_R_scalar"])
        exact_checks["ricci_scalar_exact"] = ref["expected_R_scalar"]
        exact_checks["ricci_scalar_abs_err"] = R_err
        identity_pass = identity_pass and (R_err < 1e-10)

    if "expected_K_scalar" in ref:
        K_ex = ref["expected_K_scalar"]
        K_abs_err = abs(res["K_scalar"] - K_ex)
        K_rel_err = K_abs_err / max(abs(K_ex), 1e-30)
        exact_checks["kretschmann_exact"] = K_ex
        exact_checks["kretschmann_abs_err"] = K_abs_err
        exact_checks["kretschmann_rel_err"] = K_rel_err
        identity_pass = identity_pass and (K_rel_err < 1e-10)

    if "expected_G_down" in ref:
        G_err = float(np.max(np.abs(res["G_down"] - ref["expected_G_down"])))
        exact_checks["einstein_vacuum_max_abs_err"] = G_err
        identity_pass = identity_pass and (G_err < 1e-10)

    if "expected_G_mixed" in ref:
        Gm_err = float(np.max(np.abs(res["G_mixed"] - ref["expected_G_mixed"])))
        exact_checks["einstein_mixed_max_abs_err"] = Gm_err
        identity_pass = identity_pass and (Gm_err < 1e-10)

    if ref.get("is_electrovacuum"):
        T_trace = float(np.trace(res["G_mixed"]) / (8.0 * math.pi))
        exact_checks["stress_energy_trace_T_mu_mu"] = T_trace
        identity_pass = identity_pass and (abs(T_trace) < 1e-11)

    if ref.get("is_einstein_ads"):
        Lam = float(ref["Lambda"])
        ads_eq = res["G_down"] + Lam * res["g"]
        ads_err = float(np.max(np.abs(ads_eq)))
        exact_checks["Lambda"] = Lam
        exact_checks["ads_einstein_eq_max_abs_err"] = ads_err
        identity_pass = identity_pass and (ads_err < 1e-10)

    sym_pass = (
        res["is_lorentzian_1_3"]
        and res["metric_inv_err"] < 1e-12
        and res["christoffel_torsion_free_err"] < 1e-12
        and res["riemann_skew_last_two_err"] < 1e-11
        and res["riemann_skew_first_two_err"] < 1e-11
        and res["riemann_pair_exchange_err"] < 1e-11
        and res["first_bianchi_up_err"] < 1e-11
        and res["first_bianchi_down_err"] < 1e-11
        and res["ricci_sym_err"] < 1e-11
        and res["einstein_sym_err"] < 1e-11
    )
    bianchi2_pass = (not check_bianchi2) or (res["contracted_bianchi_max_abs"] < 1e-8)

    # Compact nonzero Christoffel summary (avoid bloating JSON with 64 mostly-zero entries while also exposing full tensor)
    nonzero_gamma: list[dict[str, Any]] = []
    for l_idx in range(4):
        for m_idx in range(4):
            for n_idx in range(m_idx, 4):
                val = float(res["Gamma"][l_idx, m_idx, n_idx])
                if abs(val) > 1e-13:
                    nonzero_gamma.append(
                        {"up": l_idx, "down": [m_idx, n_idx], "value": val}
                    )

    verified = bool(sym_pass and bianchi2_pass and identity_pass)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return _finalize_result(
        {
            "ok": True,
            "verified": verified,
            "mode": "gr_curvature_invariants",
            "action": "gr_curvature_invariants",
            "oracle": ORACLE_NAME,
            "tool_number": TOOL_NUMBER,
            "wave": WAVE_TAG,
            "schema_version": SCHEMA_VERSION,
            "metric": ref["metric"],
            "coords": coords.tolist(),
            "h_vec": h_vec.tolist(),
            "richardson_levels": levels,
            "signature": res["signature"],
            "is_lorentzian_1_3": res["is_lorentzian_1_3"],
            "det_g": res["det_g"],
            "g_down": res["g"].tolist(),
            "g_up": res["ginv"].tolist(),
            "christoffel_nonzero": nonzero_gamma,
            "christoffel_count_nonzero": len(nonzero_gamma),
            "ricci_down": res["Ric"].tolist(),
            "ricci_scalar": res["R_scalar"],
            "einstein_down": res["G_down"].tolist(),
            "einstein_mixed": res["G_mixed"].tolist(),
            "kretschmann_scalar": res["K_scalar"],
            "symmetry_checks": {
                "metric_inv_err": res["metric_inv_err"],
                "christoffel_torsion_free_err": res["christoffel_torsion_free_err"],
                "riemann_skew_last_two_err": res["riemann_skew_last_two_err"],
                "riemann_skew_first_two_err": res["riemann_skew_first_two_err"],
                "riemann_pair_exchange_err": res["riemann_pair_exchange_err"],
                "first_bianchi_up_err": res["first_bianchi_up_err"],
                "first_bianchi_down_err": res["first_bianchi_down_err"],
                "ricci_sym_err": res["ricci_sym_err"],
                "einstein_sym_err": res["einstein_sym_err"],
                "all_algebraic_symmetries_pass": sym_pass,
            },
            "contracted_bianchi": {
                "checked": check_bianchi2,
                "nabla_mu_G_mu_nu": res["contracted_bianchi_div_G"].tolist(),
                "max_abs": res["contracted_bianchi_max_abs"],
                "raw_partial_dG_max_abs": res["contracted_bianchi_raw_partial_max"],
                "pass": bianchi2_pass,
            },
            "exact_identity_checks": exact_checks,
            "exact_identities_pass": identity_pass,
            "elapsed_ms": round(elapsed_ms, 3),
        }
    )


# ===========================================================================
# ENGINE 2: Exact Geodesic Integrator & Strong-Field Relativistic Observables
# ===========================================================================
def kerr_isco_bpt(M: float, a: float, *, prograde: bool = True) -> float:
    """Exact Bardeen-Press-Teukolsky (1972) Kerr equatorial ISCO radius."""
    if M <= 0.0:
        raise ValueError("Mass M must be strictly positive")
    chi = abs(a) / M
    if chi > 1.0 + 1e-12:
        raise ValueError(f"Kerr requires |a| <= M (got |a|/M = {chi})")
    chi = min(1.0, chi)
    s = 1.0 if prograde else -1.0
    if a < 0.0:
        # Negative spin reverses prograde/retrograde relative to +phi
        s = -s
    one_m_chi2 = max(0.0, 1.0 - chi * chi)
    Z1 = 1.0 + (one_m_chi2 ** (1.0 / 3.0)) * (
        ((1.0 + chi) ** (1.0 / 3.0)) + (max(0.0, 1.0 - chi) ** (1.0 / 3.0))
    )
    Z2 = math.sqrt(3.0 * chi * chi + Z1 * Z1)
    radicand = max(0.0, (3.0 - Z1) * (3.0 + Z1 + 2.0 * Z2))
    return M * (3.0 + Z2 - s * math.sqrt(radicand))


def kerr_photon_orbit_eq(M: float, a: float, *, prograde: bool = True) -> float:
    """Exact Bardeen-Press-Teukolsky (1972) Kerr equatorial photon orbit radius."""
    chi = a / M
    if abs(chi) > 1.0 + 1e-12:
        raise ValueError(f"Kerr requires |a| <= M (got a/M = {chi})")
    chi = max(-1.0, min(1.0, chi))
    sign = -1.0 if prograde else 1.0
    return 2.0 * M * (1.0 + math.cos((2.0 / 3.0) * math.acos(sign * chi)))


def _kerr_eq_circular_EL(r: float, M: float, a: float, *, prograde: bool = True) -> tuple[float, float, float]:
    """Exact specific energy E, angular momentum L, and coordinate angular velocity Omega for Kerr circular orbit."""
    s = 1.0 if prograde else -1.0
    sqM = math.sqrt(M)
    sqr = math.sqrt(r)
    r32 = r * sqr
    inner = r32 - 3.0 * M * sqr + 2.0 * s * a * sqM
    if inner <= 0.0:
        raise ValueError(f"No timelike circular geodesic exists at r={r} (inside photon orbit)")
    denom = (r**0.75) * math.sqrt(inner)
    E = (r32 - 2.0 * M * sqr + s * a * sqM) / denom
    L = s * sqM * (r * r - 2.0 * s * a * sqM * sqr + a * a) / denom
    Omega = s * sqM / (r32 + s * a * sqM)
    return E, L, Omega


def _kerr_eq_radial_potential_derivs(
    r: float, M: float, a: float, E: float, L: float, *, epsilon: float = -1.0
) -> tuple[float, float, float]:
    """Exact Kerr equatorial radial geodesic potential R(r), R'(r), R''(r) where r^4 (dr/dlambda)^2 = R(r)."""
    # R(r) = [(r^2 + a^2)E - a L]^2 - (r^2 - 2Mr + a^2) * [(-epsilon) r^2 + (L - aE)^2]
    A = (r * r + a * a) * E - a * L
    dA = 2.0 * r * E
    d2A = 2.0 * E
    Delta = r * r - 2.0 * M * r + a * a
    dDelta = 2.0 * r - 2.0 * M
    d2Delta = 2.0
    mu2 = -epsilon
    C = mu2 * r * r + (L - a * E) ** 2
    dC = 2.0 * mu2 * r
    d2C = 2.0 * mu2

    R0 = A * A - Delta * C
    R1 = 2.0 * A * dA - (dDelta * C + Delta * dC)
    R2 = 2.0 * (dA * dA + A * d2A) - (d2Delta * C + 2.0 * dDelta * dC + Delta * d2C)
    return R0, R1, R2


def _kerr_eq_metric_and_dr(r: float, M: float, a: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact equatorial (theta=pi/2) Kerr (t, r, phi) 3x3 metric block and exact dr derivative."""
    Delta = r * r - 2.0 * M * r + a * a
    if Delta <= 1e-12:
        raise ValueError(f"Geodesic approached Kerr/Schwarzschild horizon (r={r}, Delta={Delta:.3e})")
    inv_r = 1.0 / r
    inv_r2 = inv_r * inv_r
    g_tt = -(1.0 - 2.0 * M * inv_r)
    g_tp = -2.0 * M * a * inv_r
    g_rr = (r * r) / Delta
    g_pp = r * r + a * a + 2.0 * M * a * a * inv_r
    g = np.array(
        [[g_tt, 0.0, g_tp], [0.0, g_rr, 0.0], [g_tp, 0.0, g_pp]],
        dtype=np.float64,
    )
    dg_tt = -2.0 * M * inv_r2
    dg_tp = 2.0 * M * a * inv_r2
    dg_rr = (2.0 * r * Delta - r * r * (2.0 * r - 2.0 * M)) / (Delta * Delta)
    dg_pp = 2.0 * r - 2.0 * M * a * a * inv_r2
    dg = np.array(
        [[dg_tt, 0.0, dg_tp], [0.0, dg_rr, 0.0], [dg_tp, 0.0, dg_pp]],
        dtype=np.float64,
    )
    return g, dg


def _kerr_eq_geodesic_rhs(state: np.ndarray, M: float, a: float) -> np.ndarray:
    """Exact equatorial geodesic ODE d^2 x^mu / dlambda^2 = -Gamma^mu_{ab} v^a v^b for (t, r, phi)."""
    r = float(state[1])
    v = state[3:6]
    vr = float(v[1])
    g, dg = _kerr_eq_metric_and_dr(r, M, a)
    # Only r-derivatives of g_{ab} are nonzero on the equatorial plane theta=pi/2 (by Z_2 symmetry)
    dg_v = dg @ v
    rhs_cov = 2.0 * vr * dg_v
    rhs_cov[1] -= float(v @ dg_v)
    acc = -0.5 * np.linalg.solve(g, rhs_cov)
    return np.array([v[0], v[1], v[2], acc[0], acc[1], acc[2]], dtype=np.float64)


def _rk4_geodesic_step(state: np.ndarray, h: float, M: float, a: float) -> np.ndarray:
    k1 = _kerr_eq_geodesic_rhs(state, M, a)
    k2 = _kerr_eq_geodesic_rhs(state + 0.5 * h * k1, M, a)
    k3 = _kerr_eq_geodesic_rhs(state + 0.5 * h * k2, M, a)
    k4 = _kerr_eq_geodesic_rhs(state + h * k3, M, a)
    return state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _kerr_eq_conserved(state: np.ndarray, M: float, a: float) -> tuple[float, float, float]:
    """Compute Killing energy E, Killing angular momentum L, and 4-velocity norm g_{mn} v^m v^n."""
    r = float(state[1])
    v = state[3:6]
    g, _ = _kerr_eq_metric_and_dr(r, M, a)
    E = -float(g[0, 0] * v[0] + g[0, 2] * v[2])
    L = float(g[2, 0] * v[0] + g[2, 2] * v[2])
    norm = float(v @ g @ v)
    return E, L, norm


def _initial_eq_state_from_EL(
    r0: float, E: float, L: float, M: float, a: float, *, vr0: float = 0.0
) -> np.ndarray:
    """Solve g_{t,phi} block for (vt, vphi) given Killing (E, L) at equatorial radius r0."""
    g, _ = _kerr_eq_metric_and_dr(r0, M, a)
    sub = np.array([[g[0, 0], g[0, 2]], [g[2, 0], g[2, 2]]], dtype=np.float64)
    vtp = np.linalg.solve(sub, np.array([-E, L], dtype=np.float64))
    return np.array([0.0, r0, 0.0, float(vtp[0]), float(vr0), float(vtp[1])], dtype=np.float64)


def _elliptic_K_agm(m: float) -> float:
    """16-digit exact complete elliptic integral K(m) via Gauss's Arithmetic-Geometric Mean."""
    if m < 0.0 or m >= 1.0:
        raise ValueError(f"Elliptic parameter m must lie in [0, 1), got {m}")
    a_v = 1.0
    b_v = math.sqrt(1.0 - m)
    for _ in range(16):
        a_next = 0.5 * (a_v + b_v)
        b_next = math.sqrt(a_v * b_v)
        a_v, b_v = a_next, b_next
        if abs(a_v - b_v) < 1e-16:
            break
    return math.pi / (2.0 * a_v)


def _verify_photon_sphere_and_isco(M: float, a: float) -> dict[str, Any]:
    """Verify Schwarzschild photon sphere (3M), Schwarzschild ISCO (6M), and Kerr prograde/retrograde ISCO."""
    # 1. Schwarzschild photon sphere r_ph = 3M (exact null circular orbit + instability test)
    r_ph_schw = 3.0 * M
    b_crit_schw = 3.0 * math.sqrt(3.0) * M
    E_ph = 1.0
    L_ph = b_crit_schw
    R0_ph, R1_ph, R2_ph = _kerr_eq_radial_potential_derivs(r_ph_schw, M, 0.0, E_ph, L_ph, epsilon=0.0)
    st_ph = _initial_eq_state_from_EL(r_ph_schw, E_ph, L_ph, M, 0.0, vr0=0.0)
    E_i, L_i, norm_i = _kerr_eq_conserved(st_ph, M, 0.0)
    max_dE_ph = max_dL_ph = max_dN_ph = max_dr_ph = 0.0
    for _ in range(400):
        st_ph = _rk4_geodesic_step(st_ph, 0.05 * M, M, 0.0)
        E_c, L_c, N_c = _kerr_eq_conserved(st_ph, M, 0.0)
        max_dE_ph = max(max_dE_ph, abs(E_c - E_i))
        max_dL_ph = max(max_dL_ph, abs(L_c - L_i))
        max_dN_ph = max(max_dN_ph, abs(N_c))
        max_dr_ph = max(max_dr_ph, abs(st_ph[1] - r_ph_schw))

    # Instability check of photon sphere: R''(r_ph) > 0 => saddle/maximum of effective potential
    photon_unstable = bool(R2_ph > 0.0)

    # 2. Schwarzschild ISCO r_ISCO = 6M
    r_isco_schw = kerr_isco_bpt(M, 0.0, prograde=True)
    E_s, L_s, _ = _kerr_eq_circular_EL(r_isco_schw, M, 0.0, prograde=True)
    R0_s, R1_s, R2_s = _kerr_eq_radial_potential_derivs(r_isco_schw, M, 0.0, E_s, L_s, epsilon=-1.0)

    # 3. Kerr prograde & retrograde ISCO via exact Bardeen-Press-Teukolsky formula + RK4 orbit check
    r_isco_pro = kerr_isco_bpt(M, a, prograde=True)
    r_isco_ret = kerr_isco_bpt(M, a, prograde=False)
    r_ph_pro = kerr_photon_orbit_eq(M, a, prograde=True)
    r_ph_ret = kerr_photon_orbit_eq(M, a, prograde=False)

    E_kp, L_kp, Om_kp = _kerr_eq_circular_EL(r_isco_pro, M, a, prograde=True)
    R0_kp, R1_kp, R2_kp = _kerr_eq_radial_potential_derivs(r_isco_pro, M, a, E_kp, L_kp, epsilon=-1.0)

    E_kr, L_kr, Om_kr = _kerr_eq_circular_EL(r_isco_ret, M, a, prograde=False)
    R0_kr, R1_kr, R2_kr = _kerr_eq_radial_potential_derivs(r_isco_ret, M, a, E_kr, L_kr, epsilon=-1.0)

    # Integrate Kerr prograde circular orbit at r_isco_pro using full RK4 geodesic solver
    st_kp = _initial_eq_state_from_EL(r_isco_pro, E_kp, L_kp, M, a, vr0=0.0)
    E0_k, L0_k, _ = _kerr_eq_conserved(st_kp, M, a)
    max_dE_k = max_dL_k = max_dN_k = max_dr_k = 0.0
    for _ in range(600):
        st_kp = _rk4_geodesic_step(st_kp, 0.05 * M, M, a)
        E_c, L_c, N_c = _kerr_eq_conserved(st_kp, M, a)
        max_dE_k = max(max_dE_k, abs(E_c - E0_k))
        max_dL_k = max(max_dL_k, abs(L_c - L0_k))
        max_dN_k = max(max_dN_k, abs(N_c + 1.0))
        max_dr_k = max(max_dr_k, abs(st_kp[1] - r_isco_pro))

    # Also test extremal Kerr limits a -> M: r_ISCO_pro -> 1M, r_ISCO_ret -> 9M
    r_isco_ext_pro = kerr_isco_bpt(M, M, prograde=True)
    r_isco_ext_ret = kerr_isco_bpt(M, M, prograde=False)

    # Also integrate a non-circular oscillating Kerr equatorial bound orbit (r > r_isco_pro) to test non-trivial radial motion conservation!
    r_osc = max(r_isco_pro + 2.5 * M, 6.0 * M)
    E_circ_osc, L_circ_osc, _ = _kerr_eq_circular_EL(r_osc, M, a, prograde=True)
    # Perturb energy slightly upward for eccentric radial oscillation
    E_ecc = min(0.995, E_circ_osc + 0.004)
    g_osc, _ = _kerr_eq_metric_and_dr(r_osc, M, a)
    sub_osc = np.array([[g_osc[0, 0], g_osc[0, 2]], [g_osc[2, 0], g_osc[2, 2]]], dtype=np.float64)
    vtp_osc = np.linalg.solve(sub_osc, np.array([-E_ecc, L_circ_osc], dtype=np.float64))
    rem = -1.0 - float(
        g_osc[0, 0] * vtp_osc[0] ** 2
        + 2.0 * g_osc[0, 2] * vtp_osc[0] * vtp_osc[1]
        + g_osc[2, 2] * vtp_osc[1] ** 2
    )
    vr_osc = math.sqrt(max(0.0, rem / g_osc[1, 1]))
    st_osc = np.array([0.0, r_osc, 0.0, float(vtp_osc[0]), vr_osc, float(vtp_osc[1])], dtype=np.float64)
    E0_o, L0_o, _ = _kerr_eq_conserved(st_osc, M, a)
    max_dE_o = max_dL_o = max_dN_o = 0.0
    r_min_o = r_max_o = r_osc
    for _ in range(1200):
        st_osc = _rk4_geodesic_step(st_osc, 0.05 * M, M, a)
        E_c, L_c, N_c = _kerr_eq_conserved(st_osc, M, a)
        max_dE_o = max(max_dE_o, abs(E_c - E0_o))
        max_dL_o = max(max_dL_o, abs(L_c - L0_o))
        max_dN_o = max(max_dN_o, abs(N_c + 1.0))
        r_min_o = min(r_min_o, float(st_osc[1]))
        r_max_o = max(r_max_o, float(st_osc[1]))

    verified = (
        abs(r_ph_schw - 3.0 * M) < 1e-14
        and abs(R0_ph) < 1e-12
        and abs(R1_ph) < 1e-12
        and photon_unstable
        and max_dE_ph < 1e-10
        and max_dL_ph < 1e-10
        and max_dN_ph < 1e-10
        and abs(r_isco_schw - 6.0 * M) < 1e-14
        and max(abs(R0_s), abs(R1_s), abs(R2_s)) < 1e-10
        and max(abs(R0_kp), abs(R1_kp), abs(R2_kp)) < 1e-10
        and max(abs(R0_kr), abs(R1_kr), abs(R2_kr)) < 1e-10
        and max(max_dE_k, max_dL_k, max_dN_k, max_dr_k) < 1e-10
        and max(max_dE_o, max_dL_o, max_dN_o) < 1e-10
        and (r_max_o - r_min_o) > 0.1 * M
        and abs(r_isco_ext_pro - M) < 1e-12
        and abs(r_isco_ext_ret - 9.0 * M) < 1e-12
    )

    return {
        "verified": bool(verified),
        "schwarzschild_photon_sphere": {
            "r_ph": r_ph_schw,
            "b_crit": b_crit_schw,
            "potential_R": R0_ph,
            "potential_R_prime": R1_ph,
            "potential_R_double_prime": R2_ph,
            "unstable_equilibrium": photon_unstable,
            "rk4_max_dE": max_dE_ph,
            "rk4_max_dL": max_dL_ph,
            "rk4_max_dNorm": max_dN_ph,
            "rk4_max_dr": max_dr_ph,
        },
        "schwarzschild_isco": {
            "r_isco": r_isco_schw,
            "E_isco": E_s,
            "L_isco": L_s,
            "potential_R": R0_s,
            "potential_R_prime": R1_s,
            "potential_R_double_prime": R2_s,
        },
        "kerr_isco_bpt": {
            "M": M,
            "a": a,
            "r_ph_prograde": r_ph_pro,
            "r_ph_retrograde": r_ph_ret,
            "r_isco_prograde": r_isco_pro,
            "r_isco_retrograde": r_isco_ret,
            "E_isco_prograde": E_kp,
            "L_isco_prograde": L_kp,
            "Omega_isco_prograde": Om_kp,
            "E_isco_retrograde": E_kr,
            "L_isco_retrograde": L_kr,
            "Omega_isco_retrograde": Om_kr,
            "prograde_marginal_stability_residuals": [R0_kp, R1_kp, R2_kp],
            "retrograde_marginal_stability_residuals": [R0_kr, R1_kr, R2_kr],
            "extremal_kerr_a_eq_M_r_isco_prograde": r_isco_ext_pro,
            "extremal_kerr_a_eq_M_r_isco_retrograde": r_isco_ext_ret,
            "rk4_circular_max_dE": max_dE_k,
            "rk4_circular_max_dL": max_dL_k,
            "rk4_circular_max_dNorm": max_dN_k,
            "rk4_circular_max_dr": max_dr_k,
        },
        "kerr_eccentric_bound_orbit": {
            "r_min": r_min_o,
            "r_max": r_max_o,
            "rk4_max_dE": max_dE_o,
            "rk4_max_dL": max_dL_o,
            "rk4_max_dNorm": max_dN_o,
        },
    }


def _verify_light_deflection(M: float, impact_b: float) -> dict[str, Any]:
    """Exact RK4 null-geodesic gravitational light deflection vs exact elliptic & 2PN/3PN expansion."""
    b_crit = 3.0 * math.sqrt(3.0) * M
    if impact_b <= b_crit * 1.05:
        raise ValueError(f"Impact parameter b must exceed 1.05 * b_crit ({1.05*b_crit:.4f}), got {impact_b}")

    # Exact turning point u0 = 1/r0 solving 2 M u0^3 - u0^2 + 1/b^2 = 0
    u0 = 1.0 / impact_b
    for _ in range(30):
        f = 2.0 * M * (u0**3) - u0 * u0 + 1.0 / (impact_b * impact_b)
        df = 6.0 * M * u0 * u0 - 2.0 * u0
        step = f / df
        u0 -= step
        if abs(step) < 1e-16 * abs(u0):
            break
    r0 = 1.0 / u0

    # 16-digit exact deflection via 48-point Gauss-Legendre with u = u0 * (1 - t^2)
    xi, wi = np.polynomial.legendre.leggauss(48)
    t_q = 0.5 * (xi + 1.0)
    w_q = 0.5 * wi
    u_q = u0 * (1.0 - t_q * t_q)
    poly_q = (u0 + u_q) - 2.0 * M * (u0 * u0 + u0 * u_q + u_q * u_q)
    phi_half_exact = float(np.sum(w_q * (2.0 * math.sqrt(u0) / np.sqrt(poly_q))))
    dphi_exact = 2.0 * phi_half_exact - math.pi

    # Direct 4D/equatorial RK4 null geodesic integration from turning point r0 out to r_max = 15 * b
    E0 = 1.0
    L0 = impact_b
    st = _initial_eq_state_from_EL(r0, E0, L0, M, 0.0, vr0=0.0)
    E_i, L_i, norm_i = _kerr_eq_conserved(st, M, 0.0)
    r_target = 15.0 * impact_b
    max_dE = max_dL = max_dN = abs(norm_i)
    n_steps = 0
    # Use smooth radius-adaptive affine step size keeping RK4 truncation & conservation errors < 1e-11
    while float(st[1]) < r_target and n_steps < 30_000:
        h = min(0.0012 * float(st[1]), 0.012 * impact_b)
        st = _rk4_geodesic_step(st, h, M, 0.0)
        n_steps += 1
        E_c, L_c, N_c = _kerr_eq_conserved(st, M, 0.0)
        max_dE = max(max_dE, abs(E_c - E_i))
        max_dL = max(max_dL, abs(L_c - L_i))
        max_dN = max(max_dN, abs(N_c))

    r_end = float(st[1])
    phi_rk4_finite = float(st[2])
    # Exact asymptotic tail from r_end to infinity: int_0^{1/r_end} du / sqrt(b^-2 - u^2 + 2 M u^3)
    u_end = 1.0 / r_end
    u_tail = 0.5 * u_end * (xi + 1.0)
    w_tail = 0.5 * u_end * wi
    denom_tail = np.sqrt(1.0 / (impact_b * impact_b) - u_tail * u_tail + 2.0 * M * (u_tail**3))
    phi_tail = float(np.sum(w_tail / denom_tail))
    dphi_rk4 = 2.0 * (phi_rk4_finite + phi_tail) - math.pi

    dphi_1pn = 4.0 * M / impact_b
    dphi_2pn = dphi_1pn + 15.0 * math.pi * (M * M) / (4.0 * impact_b * impact_b)
    dphi_3pn = dphi_2pn + 128.0 * (M**3) / (3.0 * (impact_b**3))
    dphi_4pn = dphi_3pn + 3465.0 * math.pi * (M**4) / (64.0 * (impact_b**4))

    rk4_vs_exact_err = abs(dphi_rk4 - dphi_exact)
    rel_2pn = abs(dphi_rk4 - dphi_2pn) / max(abs(dphi_exact), 1e-30)
    # 2PN error should be bounded by O((M/b)^3) ~ 2 * 128/3 * (M/b)^3
    expected_3pn_scale = 2.0 * (128.0 / 3.0) * ((M / impact_b) ** 3)
    rel_dL = max_dL / max(abs(L_i), 1.0)

    verified = (
        rk4_vs_exact_err < 1e-10
        and max_dE < 1e-10
        and rel_dL < 1e-10
        and max_dL < 1e-10 * max(1.0, abs(L_i) / 50.0)
        and max_dN < 1e-10
        and abs(dphi_rk4 - dphi_2pn) <= expected_3pn_scale
    )

    return {
        "verified": bool(verified),
        "M": M,
        "impact_b": impact_b,
        "turning_point_r0": r0,
        "rk4_steps": n_steps,
        "rk4_r_end": r_end,
        "deflection_rk4_rad": dphi_rk4,
        "deflection_exact_rad": dphi_exact,
        "deflection_1pn_rad": dphi_1pn,
        "deflection_2pn_rad": dphi_2pn,
        "deflection_3pn_rad": dphi_3pn,
        "deflection_4pn_rad": dphi_4pn,
        "rk4_vs_exact_abs_err": rk4_vs_exact_err,
        "rk4_vs_2pn_abs_err": abs(dphi_rk4 - dphi_2pn),
        "rk4_vs_2pn_rel_err": rel_2pn,
        "rk4_max_dE": max_dE,
        "rk4_max_dL": max_dL,
        "rk4_max_dL_rel": rel_dL,
        "rk4_max_dNorm": max_dN,
    }


def _verify_perihelion_precession(M: float, semi_major_a: float, ecc: float) -> dict[str, Any]:
    """Exact RK4 timelike Schwarzschild perihelion precession vs exact AGM elliptic & 1PN/2PN formulas."""
    p = semi_major_a * (1.0 - ecc * ecc)
    if p <= M * (6.0 + 2.0 * ecc) * 1.15:
        raise ValueError(
            f"Bound orbit semi-latus rectum p={p:.3f} must exceed separatrix (6+2e)M={M*(6+2*ecc):.3f}"
        )
    r_p = p / (1.0 + ecc)
    r_a = p / (1.0 - ecc)

    L2 = M * p * p / (p - M * (3.0 + ecc * ecc))
    E2 = ((p - 2.0 * M) ** 2 - 4.0 * M * M * ecc * ecc) / (p * (p - M * (3.0 + ecc * ecc)))
    L0 = math.sqrt(L2)
    E0 = math.sqrt(E2)

    # Exact AGM elliptic integral perihelion advance per orbit
    x_mp = M / p
    denom = 1.0 - (6.0 - 2.0 * ecc) * x_mp
    m_ell = (4.0 * ecc * x_mp) / denom
    domega_exact = 4.0 * _elliptic_K_agm(m_ell) / math.sqrt(denom) - 2.0 * math.pi
    domega_1pn = 6.0 * math.pi * M / p
    domega_2pn = domega_1pn * (1.0 + x_mp * (4.5 + 0.25 * ecc * ecc))

    # Full RK4 geodesic integration over 1 radial period (perihelion -> aphelion -> perihelion)
    st = _initial_eq_state_from_EL(r_p, E0, L0, M, 0.0, vr0=0.0)
    E_i, L_i, norm_i = _kerr_eq_conserved(st, M, 0.0)
    T_kepler = 2.0 * math.pi * math.sqrt((semi_major_a**3) / M)
    h = T_kepler / 2400.0

    max_dE = max_dL = 0.0
    max_dN = abs(norm_i + 1.0)
    passed_aphelion = False
    st_end: np.ndarray | None = None
    n_steps = 0
    for _ in range(10_000):
        prev = st.copy()
        st = _rk4_geodesic_step(st, h, M, 0.0)
        n_steps += 1
        E_c, L_c, N_c = _kerr_eq_conserved(st, M, 0.0)
        max_dE = max(max_dE, abs(E_c - E_i))
        max_dL = max(max_dL, abs(L_c - L_i))
        max_dN = max(max_dN, abs(N_c + 1.0))
        if prev[4] > 0.0 and st[4] <= 0.0:
            passed_aphelion = True
        if passed_aphelion and prev[4] < 0.0 and st[4] >= 0.0:
            # 52-iteration bisection on exact RK4 sub-step for vr == 0
            lo, hi = 0.0, h
            for _ in range(52):
                mid = 0.5 * (lo + hi)
                sm = _rk4_geodesic_step(prev, mid, M, 0.0)
                if sm[4] < 0.0:
                    lo = mid
                else:
                    hi = mid
            st_end = _rk4_geodesic_step(prev, 0.5 * (lo + hi), M, 0.0)
            break

    if st_end is None:
        raise RuntimeError("RK4 geodesic failed to complete one full radial period within step cap")

    domega_rk4 = float(st_end[2]) - 2.0 * math.pi
    rk4_vs_exact_err = abs(domega_rk4 - domega_exact)
    rel_1pn = abs(domega_rk4 - domega_1pn) / max(abs(domega_1pn), 1e-30)
    rel_2pn = abs(domega_rk4 - domega_2pn) / max(abs(domega_exact), 1e-30)
    # 1PN relative error is ~ (4.5 + 0.25*e^2)*(M/p)
    expected_1pn_rel_bound = 2.0 * (4.5 + 0.25 * ecc * ecc) * x_mp

    verified = (
        rk4_vs_exact_err < 1e-10
        and max_dE < 1e-10
        and max_dL < 1e-10
        and max_dN < 1e-10
        and rel_1pn <= expected_1pn_rel_bound
    )

    return {
        "verified": bool(verified),
        "M": M,
        "semi_major_a": semi_major_a,
        "eccentricity": ecc,
        "semi_latus_rectum_p": p,
        "perihelion_r_p": r_p,
        "aphelion_r_a": r_a,
        "E": E0,
        "L": L0,
        "rk4_steps": n_steps,
        "precession_rk4_rad": domega_rk4,
        "precession_exact_agm_rad": domega_exact,
        "precession_1pn_rad": domega_1pn,
        "precession_2pn_rad": domega_2pn,
        "rk4_vs_exact_abs_err": rk4_vs_exact_err,
        "rk4_vs_1pn_rel_err": rel_1pn,
        "rk4_vs_2pn_rel_err": rel_2pn,
        "rk4_max_dE": max_dE,
        "rk4_max_dL": max_dL,
        "rk4_max_dNorm": max_dN,
    }


def solve_gr_geodesic_observables(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact Geodesic Integrator & Strong-Field Relativistic Observables."""
    t0 = time.perf_counter()
    submode = str(params.get("submode", "full")).strip().lower()
    M = _as_float(params.get("M", 1.0), "M", min_val=1e-3, max_val=1e5)
    a = _as_float(params.get("a", 0.7 * M), "a", min_val=-0.999 * M, max_val=0.999 * M)
    impact_b = _as_float(params.get("impact_b", 50.0 * M), "impact_b", min_val=6.0 * M, max_val=1e5 * M)
    semi_major_a = _as_float(
        params.get("semi_major_a", 200.0 * M), "semi_major_a", min_val=15.0 * M, max_val=1e5 * M
    )
    ecc = _as_float(params.get("eccentricity", 0.2), "eccentricity", min_val=0.01, max_val=0.75)

    out: dict[str, Any] = {
        "ok": True,
        "mode": "gr_geodesic_observables",
        "action": "gr_geodesic_observables",
        "submode": submode,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
    }

    checks: list[bool] = []
    if submode in ("full", "photon_isco", "isco"):
        pi_res = _verify_photon_sphere_and_isco(M, a)
        out["photon_sphere_and_isco"] = pi_res
        checks.append(pi_res["verified"])
    if submode in ("full", "light_deflection", "deflection"):
        ld_res = _verify_light_deflection(M, impact_b)
        out["light_deflection"] = ld_res
        checks.append(ld_res["verified"])
    if submode in ("full", "perihelion_precession", "precession"):
        pp_res = _verify_perihelion_precession(M, semi_major_a, ecc)
        out["perihelion_precession"] = pp_res
        checks.append(pp_res["verified"])

    if not checks:
        raise ValueError(
            f"Unknown submode {submode!r}; expected one of "
            "['full', 'photon_isco', 'light_deflection', 'perihelion_precession']"
        )

    out["verified"] = bool(all(checks))
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result(out)


# ===========================================================================
# ENGINE 3: Lattice Yang-Mills SU(2) & SU(3) Plaquette Gauge Theory Engine
# ===========================================================================
def haar_sample_su2(rng: np.random.Generator, shape: tuple[int, ...] = ()) -> np.ndarray:
    """Exact Haar-measure sampler on SU(2) via unit S^3 quaternions."""
    a = rng.normal(size=shape + (4,))
    norms = np.linalg.norm(a, axis=-1, keepdims=True)
    a = a / norms
    U = np.empty(shape + (2, 2), dtype=np.complex128)
    U[..., 0, 0] = a[..., 0] + 1j * a[..., 3]
    U[..., 0, 1] = a[..., 2] + 1j * a[..., 1]
    U[..., 1, 0] = -a[..., 2] + 1j * a[..., 1]
    U[..., 1, 1] = a[..., 0] - 1j * a[..., 3]
    return U


def haar_sample_sun(rng: np.random.Generator, N: int, shape: tuple[int, ...] = ()) -> np.ndarray:
    """Exact Haar-measure sampler on SU(N) (S^3 for N=2; Mezzadri QR + Z_N phase projection for N>=3)."""
    if N == 2:
        return haar_sample_su2(rng, shape)
    count = int(np.prod(shape)) if shape else 1
    out = np.empty((count, N, N), dtype=np.complex128)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for i in range(count):
        Z = (rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))) * inv_sqrt2
        Q, R = np.linalg.qr(Z)
        d = np.diag(R)
        ph = d / np.abs(d)
        V = Q * ph[np.newaxis, :]
        detV = np.linalg.det(V)
        k = int(rng.integers(0, N))
        angle = (float(np.angle(detV)) + 2.0 * math.pi * k) / float(N)
        out[i] = V * np.exp(-1j * angle)
    return out.reshape(shape + (N, N))


def _su_group_errors(U: np.ndarray) -> tuple[float, float]:
    """Compute max|det(U) - 1| and max||U^dag U - I||_F across an arbitrary batch of SU(N) matrices."""
    N = U.shape[-1]
    det_err = float(np.max(np.abs(np.linalg.det(U) - 1.0)))
    prod = np.einsum("...ji,...jk->...ik", U.conj(), U) - np.eye(N, dtype=np.complex128)
    unit_err = float(np.max(np.linalg.norm(prod, axis=(-2, -1))))
    return det_err, unit_err


def _wilson_plaquette_action(links: np.ndarray, beta: float) -> tuple[float, float, int]:
    """Compute exact Wilson plaquette action S_W = beta * sum_P (1 - (1/N) Re Tr U_P).

    `links` has shape (D, L, ..., L, N, N) where axis 0 indexes direction mu in 0..D-1
    and axes 1..D index periodic lattice coordinates.
    """
    D = links.shape[0]
    N = links.shape[-1]
    total_re_tr_norm = 0.0
    n_plaquettes = 0
    for mu in range(D):
        for nu in range(mu + 1, D):
            U_mu = links[mu]
            U_nu_pmu = np.roll(links[nu], -1, axis=mu)
            U_mu_pnu_dag = np.swapaxes(np.roll(links[mu], -1, axis=nu).conj(), -2, -1)
            U_nu_dag = np.swapaxes(links[nu].conj(), -2, -1)
            U_P = U_mu @ U_nu_pmu @ U_mu_pnu_dag @ U_nu_dag
            re_tr = np.real(np.trace(U_P, axis1=-2, axis2=-1)) / float(N)
            total_re_tr_norm += float(np.sum(re_tr))
            n_plaquettes += int(re_tr.size)
    avg_plaquette = total_re_tr_norm / float(n_plaquettes)
    S_W = beta * (float(n_plaquettes) - total_re_tr_norm)
    return S_W, avg_plaquette, n_plaquettes


def _apply_local_gauge_transform(links: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Apply local gauge transformation U'_mu(x) = Omega(x) U_mu(x) Omega^dag(x + mu_hat)."""
    D = links.shape[0]
    transformed = np.empty_like(links)
    for mu in range(D):
        omega_shifted_dag = np.swapaxes(np.roll(omega, -1, axis=mu).conj(), -2, -1)
        transformed[mu] = omega @ links[mu] @ omega_shifted_dag
    return transformed


def _bessel_I_ratio_2_1(beta: float) -> float:
    """16-digit exact modified Bessel ratio I_2(beta) / I_1(beta) via shifted periodic quadrature."""
    if beta <= 0.0:
        return 0.0
    th = np.linspace(0.0, math.pi, 128, endpoint=False) + 0.5 * math.pi / 128.0
    w = np.exp(beta * (np.cos(th) - 1.0))
    I1 = float(np.mean(w * np.cos(th)))
    I2 = float(np.mean(w * np.cos(2.0 * th)))
    return I2 / I1


def _exact_su3_plaquette_weyl(beta: float, grid_M: int = 48) -> float:
    """15-digit exact 2D SU(3) single-plaquette expectation u_3(beta) via Weyl eigenangle integral."""
    th = np.linspace(0.0, 2.0 * math.pi, grid_M, endpoint=False)
    t1, t2 = np.meshgrid(th, th, indexing="ij")
    t3 = -(t1 + t2)
    vand = (
        64.0
        * (np.sin(0.5 * (t1 - t2)) ** 2)
        * (np.sin(0.5 * (t1 - t3)) ** 2)
        * (np.sin(0.5 * (t2 - t3)) ** 2)
    )
    re_tr_norm = (np.cos(t1) + np.cos(t2) + np.cos(t3)) / 3.0
    w = vand * np.exp(beta * (re_tr_norm - 1.0))
    return float(np.sum(w * re_tr_norm) / np.sum(w))


def _qmul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            p[..., 0] * q[..., 0] - p[..., 1] * q[..., 1] - p[..., 2] * q[..., 2] - p[..., 3] * q[..., 3],
            p[..., 0] * q[..., 1] + p[..., 1] * q[..., 0] + p[..., 2] * q[..., 3] - p[..., 3] * q[..., 2],
            p[..., 0] * q[..., 2] - p[..., 1] * q[..., 3] + p[..., 2] * q[..., 0] + p[..., 3] * q[..., 1],
            p[..., 0] * q[..., 3] + p[..., 1] * q[..., 2] - p[..., 2] * q[..., 1] + p[..., 3] * q[..., 0],
        ],
        axis=-1,
    )


def _qconj(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def _sample_su2_heatbath_a0(rng: np.random.Generator, alpha: np.ndarray) -> np.ndarray:
    """Exact hybrid Creutz (alpha < 1.5) + Kennedy-Pendleton (alpha >= 1.5) SU(2) heatbath sampler.

    Samples x in [-1, 1] from exact density p(x) proportional to sqrt(1 - x^2) * exp(alpha * x).
    """
    shape = alpha.shape
    a_flat = alpha.ravel()
    n = a_flat.size
    out = np.empty(n, dtype=np.float64)

    # Branch 1: Small alpha < 1.5 -> exact Creutz inverse-CDF exponential proposal (acceptance >= 78.5%)
    small_idx = np.where(a_flat < 1.5)[0]
    todo = small_idx
    while todo.size > 0:
        al = a_flat[todo]
        u = rng.uniform(0.0, 1.0, size=todo.size)
        x = np.empty(todo.size, dtype=np.float64)
        tiny = al < 1e-8
        if np.any(tiny):
            x[tiny] = 2.0 * u[tiny] - 1.0
        if np.any(~tiny):
            al_nt = al[~tiny]
            u_nt = u[~tiny]
            # Inverse CDF of exp(alpha * x) on [-1, 1]: x = -1 + (1/al) * log(1 + u * (exp(2*al) - 1))
            x[~tiny] = -1.0 + np.log1p(u_nt * np.expm1(2.0 * al_nt)) / al_nt
        x = np.clip(x, -1.0, 1.0)
        r = rng.uniform(0.0, 1.0, size=todo.size)
        acc = (r * r) <= np.maximum(0.0, 1.0 - x * x)
        if np.any(acc):
            out[todo[acc]] = x[acc]
            todo = todo[~acc]

    # Branch 2: Larger alpha >= 1.5 -> exact Kennedy-Pendleton (1985) rejection sampler
    large_idx = np.where(a_flat >= 1.5)[0]
    todo = large_idx
    while todo.size > 0:
        al = a_flat[todo]
        r1 = rng.uniform(1e-15, 1.0, size=todo.size)
        r2 = rng.uniform(1e-15, 1.0, size=todo.size)
        r3 = rng.uniform(0.0, 1.0, size=todo.size)
        lam2 = -(np.log(r1) + (np.cos(2.0 * math.pi * r3) ** 2) * np.log(r2)) / (2.0 * al)
        r4 = rng.uniform(0.0, 1.0, size=todo.size)
        acc = (lam2 <= 1.0) & ((r4 * r4) <= (1.0 - lam2))
        if np.any(acc):
            out[todo[acc]] = 1.0 - 2.0 * lam2[acc]
            todo = todo[~acc]

    return out.reshape(shape)


def _run_2d_su2_heatbath_wilson_loops(
    L: int, beta: float, n_therm: int, n_meas: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Run exact vectorized 2D periodic SU(2) heatbath and measure rectangular Wilson loops W(R,T)."""
    U = np.zeros((2, L, L, 4), dtype=np.float64)
    U[..., 0] = 1.0
    xs, ys = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    masks = [(xs + ys) % 2 == 0, (xs + ys) % 2 == 1]

    w11_list: list[float] = []
    w21_list: list[float] = []
    w22_list: list[float] = []

    for sw in range(n_therm + n_meas):
        for mu in (0, 1):
            nu = 1 - mu
            for mask in masks:
                u_nu = U[nu]
                u_mu_pnu = np.roll(U[mu], -1, axis=nu)
                u_nu_pmu = np.roll(U[nu], -1, axis=mu)
                V_fwd = _qmul(_qmul(u_nu, u_mu_pnu), _qconj(u_nu_pmu))

                u_nu_mnu = np.roll(U[nu], 1, axis=nu)
                u_mu_mnu = np.roll(U[mu], 1, axis=nu)
                u_nu_pmu_mnu = np.roll(u_nu_mnu, -1, axis=mu)
                V_bwd = _qmul(_qmul(_qconj(u_nu_mnu), u_mu_mnu), u_nu_pmu_mnu)

                V = V_fwd + V_bwd
                Vm = V[mask]
                k = np.linalg.norm(Vm, axis=-1)
                k_safe = np.where(k > 1e-14, k, 1.0)
                Vhat = Vm / k_safe[:, None]
                a0 = _sample_su2_heatbath_a0(rng, beta * k)
                s = np.sqrt(np.maximum(0.0, 1.0 - a0 * a0))
                vec = rng.normal(size=(a0.size, 3))
                vec /= np.linalg.norm(vec, axis=-1, keepdims=True)
                X = np.concatenate([a0[:, None], s[:, None] * vec], axis=-1)
                U[mu][mask] = _qmul(X, Vhat)

        if sw >= n_therm:
            P = _qmul(
                _qmul(U[0], np.roll(U[1], -1, axis=0)),
                _qmul(_qconj(np.roll(U[0], -1, axis=1)), _qconj(U[1])),
            )
            w11_list.append(float(np.mean(P[..., 0])))

            top2 = _qmul(U[0], np.roll(U[0], -1, axis=0))
            right1 = np.roll(U[1], -2, axis=0)
            bot2 = _qconj(np.roll(top2, -1, axis=1))
            L21 = _qmul(_qmul(top2, right1), _qmul(bot2, _qconj(U[1])))
            w21_list.append(float(np.mean(L21[..., 0])))

            right2 = np.roll(_qmul(U[1], np.roll(U[1], -1, axis=1)), -2, axis=0)
            bot22 = _qconj(np.roll(top2, -2, axis=1))
            left2 = _qconj(_qmul(U[1], np.roll(U[1], -1, axis=1)))
            L22 = _qmul(_qmul(top2, right2), _qmul(bot22, left2))
            w22_list.append(float(np.mean(L22[..., 0])))

    w11_mean, w11_se = float(np.mean(w11_list)), float(np.std(w11_list, ddof=1) / math.sqrt(len(w11_list)))
    w21_mean, w21_se = float(np.mean(w21_list)), float(np.std(w21_list, ddof=1) / math.sqrt(len(w21_list)))
    w22_mean, w22_se = float(np.mean(w22_list)), float(np.std(w22_list, ddof=1) / math.sqrt(len(w22_list)))

    u2_exact = _bessel_I_ratio_2_1(beta)
    sigma_exact = -math.log(u2_exact)
    sigma_mc_11 = -math.log(max(w11_mean, 1e-12))
    sigma_mc_creutz_21 = -math.log(max(w21_mean / max(w11_mean, 1e-12), 1e-12))

    return {
        "L": L,
        "beta": beta,
        "n_therm": n_therm,
        "n_meas": n_meas,
        "W_1x1_mc": w11_mean,
        "W_1x1_se": w11_se,
        "W_1x1_exact": u2_exact,
        "W_2x1_mc": w21_mean,
        "W_2x1_se": w21_se,
        "W_2x1_exact": u2_exact**2,
        "W_2x2_mc": w22_mean,
        "W_2x2_se": w22_se,
        "W_2x2_exact": u2_exact**4,
        "sigma_exact_2d": sigma_exact,
        "sigma_mc_from_W11": sigma_mc_11,
        "sigma_mc_creutz_21": sigma_mc_creutz_21,
        "sigma_rel_err": abs(sigma_mc_11 - sigma_exact) / max(sigma_exact, 1e-12),
    }


def _su2_quat_to_mat(q: np.ndarray) -> np.ndarray:
    U = np.empty(q.shape[:-1] + (2, 2), dtype=np.complex128)
    U[..., 0, 0] = q[..., 0] + 1j * q[..., 3]
    U[..., 0, 1] = q[..., 2] + 1j * q[..., 1]
    U[..., 1, 0] = -q[..., 2] + 1j * q[..., 1]
    U[..., 1, 1] = q[..., 0] - 1j * q[..., 3]
    return U


def _run_2d_su3_cabibbo_marinari_heatbath(
    L: int, beta: float, n_therm: int, n_meas: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Exact Cabibbo-Marinari SU(3) heatbath on 2D periodic lattice via 3 SU(2) subgroup updates."""
    U = np.zeros((2, L, L, 3, 3), dtype=np.complex128)
    U[..., 0, 0] = 1.0
    U[..., 1, 1] = 1.0
    U[..., 2, 2] = 1.0
    xs, ys = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    masks = [(xs + ys) % 2 == 0, (xs + ys) % 2 == 1]
    subgroups = ((0, 1), (0, 2), (1, 2))

    w11_list: list[float] = []
    w21_list: list[float] = []

    for sw in range(n_therm + n_meas):
        for mu in (0, 1):
            nu = 1 - mu
            for mask in masks:
                u_nu = U[nu]
                u_mu_pnu = np.roll(U[mu], -1, axis=nu)
                u_nu_pmu_dag = np.swapaxes(np.roll(U[nu], -1, axis=mu).conj(), -2, -1)
                # Staple A such that Re Tr(U_mu A) = Re Tr(U_P_fwd + U_P_bwd)
                # U_P_fwd = U_mu(x) [U_nu(x+mu) U_mu^dag(x+nu) U_nu^dag(x)] -> A_fwd = U_nu(x+mu) U_mu^dag(x+nu) U_nu^dag(x)
                A_fwd = (
                    np.roll(U[nu], -1, axis=mu)
                    @ np.swapaxes(np.roll(U[mu], -1, axis=nu).conj(), -2, -1)
                    @ np.swapaxes(u_nu.conj(), -2, -1)
                )
                u_nu_mnu = np.roll(U[nu], 1, axis=nu)
                u_mu_mnu = np.roll(U[mu], 1, axis=nu)
                u_nu_pmu_mnu = np.roll(u_nu_mnu, -1, axis=mu)
                # U_P_bwd = U_mu(x) [U_nu^dag(x+mu-nu) U_mu^dag(x-nu) U_nu(x-nu)]
                A_bwd = (
                    np.swapaxes(u_nu_pmu_mnu.conj(), -2, -1)
                    @ np.swapaxes(u_mu_mnu.conj(), -2, -1)
                    @ u_nu_mnu
                )
                A = (A_fwd + A_bwd)[mask]  # shape (M, 3, 3)
                Um = U[mu][mask]
                for i_s, j_s in subgroups:
                    W = Um @ A  # want Re Tr(R_sub W) with R_sub in SU(2) embedded in (i_s, j_s)
                    # Extract 2x2 block w = [[W_ii, W_ij], [W_ji, W_jj]]
                    # Project w onto k * V_sub with V_sub in SU(2):
                    # Any 2x2 complex matrix has Re Tr(R w) = Re Tr(R * (w_su2)) where
                    # w_su2 = [[a0 + i a3, a2 + i a1], [-a2 + i a1, a0 - i a3]]^dag?
                    # Carefully: for R = r0 I + i (r1 s1 + r2 s2 + r3 s3),
                    # Re Tr(R w) = r0 Re(w00+w11) - r1 Im(w01+w10) + r2 Re(w10-w01) - r3 Im(w00-w11)
                    # Wait: check!
                    # (R w)_00 + (R w)_11 = (r0+i r3)w00 + (r2+i r1)w10 + (-r2+i r1)w01 + (r0-i r3)w11
                    # Real part = r0 Re(w00+w11) + r1 (-Im(w10+w01)) + r2 Re(w10-w01) + r3 (-Im(w00-w11))
                    # And for V = (v0, v1, v2, v3) unit quaternion, Re Tr(R V^dag) = 2 (r0 v0 + r1 v1 + r2 v2 + r3 v3)!
                    # So 2 * V_raw = [Re(w00+w11), -Im(w10+w01), Re(w10-w01), -Im(w00-w11)]!
                    w00 = W[:, i_s, i_s]
                    w01 = W[:, i_s, j_s]
                    w10 = W[:, j_s, i_s]
                    w11 = W[:, j_s, j_s]
                    v_raw = 0.5 * np.stack(
                        [
                            np.real(w00 + w11),
                            -np.imag(w10 + w01),
                            np.real(w10 - w01),
                            -np.imag(w00 - w11),
                        ],
                        axis=-1,
                    )
                    k_v = np.linalg.norm(v_raw, axis=-1)
                    k_safe = np.where(k_v > 1e-14, k_v, 1.0)
                    Vhat = v_raw / k_safe[:, None]
                    # Action weight is exp((beta / 3) * Re Tr(R W)) = exp((2 * beta / 3) * k_v * a0)
                    a0 = _sample_su2_heatbath_a0(rng, (2.0 * beta / 3.0) * k_v)
                    s = np.sqrt(np.maximum(0.0, 1.0 - a0 * a0))
                    vec = rng.normal(size=(a0.size, 3))
                    vec /= np.linalg.norm(vec, axis=-1, keepdims=True)
                    X = np.concatenate([a0[:, None], s[:, None] * vec], axis=-1)
                    R_q = _qmul(X, Vhat)
                    R2 = _su2_quat_to_mat(R_q)
                    R3 = np.broadcast_to(np.eye(3, dtype=np.complex128), Um.shape).copy()
                    R3[:, i_s, i_s] = R2[:, 0, 0]
                    R3[:, i_s, j_s] = R2[:, 0, 1]
                    R3[:, j_s, i_s] = R2[:, 1, 0]
                    R3[:, j_s, j_s] = R2[:, 1, 1]
                    Um = R3 @ Um
                U[mu][mask] = Um

        if sw >= n_therm:
            P = (
                U[0]
                @ np.roll(U[1], -1, axis=0)
                @ np.swapaxes(np.roll(U[0], -1, axis=1).conj(), -2, -1)
                @ np.swapaxes(U[1].conj(), -2, -1)
            )
            w11_list.append(float(np.mean(np.real(np.trace(P, axis1=-2, axis2=-1)) / 3.0)))

            top2 = U[0] @ np.roll(U[0], -1, axis=0)
            right1 = np.roll(U[1], -2, axis=0)
            bot2 = np.swapaxes(np.roll(top2, -1, axis=1).conj(), -2, -1)
            L21 = top2 @ right1 @ bot2 @ np.swapaxes(U[1].conj(), -2, -1)
            w21_list.append(float(np.mean(np.real(np.trace(L21, axis1=-2, axis2=-1)) / 3.0)))

    # Verify SU(3) group preservation after all sweeps
    det_err, unit_err = _su_group_errors(U)
    u3_exact = _exact_su3_plaquette_weyl(beta)
    sigma_exact = -math.log(u3_exact)
    w11_mean = float(np.mean(w11_list))
    w11_se = float(np.std(w11_list, ddof=1) / math.sqrt(len(w11_list)))
    w21_mean = float(np.mean(w21_list))
    w21_se = float(np.std(w21_list, ddof=1) / math.sqrt(len(w21_list)))
    sigma_mc_11 = -math.log(max(w11_mean, 1e-12))

    return {
        "L": L,
        "beta": beta,
        "n_therm": n_therm,
        "n_meas": n_meas,
        "W_1x1_mc": w11_mean,
        "W_1x1_se": w11_se,
        "W_1x1_exact": u3_exact,
        "W_2x1_mc": w21_mean,
        "W_2x1_se": w21_se,
        "W_2x1_exact": u3_exact**2,
        "sigma_exact_2d": sigma_exact,
        "sigma_mc_from_W11": sigma_mc_11,
        "sigma_rel_err": abs(sigma_mc_11 - sigma_exact) / max(sigma_exact, 1e-12),
        "post_mc_max_det_err": det_err,
        "post_mc_max_unitarity_err": unit_err,
    }


def _verify_2d_topological_charge(
    L: int, target_Q: int, deform_amp: float, rng: np.random.Generator
) -> dict[str, Any]:
    """Exact 2D periodic-torus U(1) & Cartan-SU(2) topological charge winding verifier Q in Z."""
    max_safe_Q = (L * L) // 4
    if abs(target_Q) > max_safe_Q:
        raise ValueError(f"|target_Q|={abs(target_Q)} exceeds smooth lattice cap {max_safe_Q} for L={L}")

    def compute_Q(theta_x: np.ndarray, theta_y: np.ndarray) -> tuple[float, float, float]:
        Ux = np.exp(1j * theta_x)
        Uy = np.exp(1j * theta_y)
        Up = Ux * np.roll(Uy, -1, axis=0) * np.roll(Ux, -1, axis=1).conj() * Uy.conj()
        phi_p = np.angle(Up)  # strictly in (-pi, pi]
        Q_val = float(np.sum(phi_p) / (2.0 * math.pi))
        max_abs_plaq = float(np.max(np.abs(phi_p)))
        # Wilson action S_U1 = sum_P (1 - cos(phi_p))
        S_u1 = float(np.sum(1.0 - np.cos(phi_p)))
        return Q_val, max_abs_plaq, S_u1

    # Construct exact smooth 't Hooft constant-flux instanton on periodic L x L torus T^2
    theta_x = np.zeros((L, L), dtype=np.float64)
    theta_y = np.zeros((L, L), dtype=np.float64)
    flux_per_plaq = 2.0 * math.pi * float(target_Q) / float(L * L)
    for x in range(L):
        for y in range(L):
            theta_y[x, y] = flux_per_plaq * float(x)
            if x == L - 1:
                theta_x[x, y] = -2.0 * math.pi * float(target_Q) * float(y) / float(L)

    Q_clean, max_plaq_clean, S_clean = compute_Q(theta_x, theta_y)

    # 1. Apply arbitrary random local U(1) gauge transformation alpha(x, y) in [-pi, pi]
    alpha = rng.uniform(-math.pi, math.pi, size=(L, L))
    tx_g = theta_x + alpha - np.roll(alpha, -1, axis=0)
    ty_g = theta_y + alpha - np.roll(alpha, -1, axis=1)
    Q_gauge, _, S_gauge = compute_Q(tx_g, ty_g)

    # 2. Apply continuous smooth link deformations keeping plaquette angles away from +-pi cut
    safe_amp = min(deform_amp, 0.2 * (math.pi - max_plaq_clean))
    dtx = rng.uniform(-safe_amp, safe_amp, size=(L, L))
    dty = rng.uniform(-safe_amp, safe_amp, size=(L, L))
    Q_deformed, max_plaq_def, S_deformed = compute_Q(tx_g + dtx, ty_g + dty)

    # 3. Also embed in SU(2) Cartan subgroup U_mu = exp(i theta_mu sigma_3) and verify SU(2) det/unitarity
    U_su2_x = np.zeros((L, L, 2, 2), dtype=np.complex128)
    U_su2_x[..., 0, 0] = np.exp(1j * theta_x)
    U_su2_x[..., 1, 1] = np.exp(-1j * theta_x)
    U_su2_y = np.zeros((L, L, 2, 2), dtype=np.complex128)
    U_su2_y[..., 0, 0] = np.exp(1j * theta_y)
    U_su2_y[..., 1, 1] = np.exp(-1j * theta_y)
    links_cartan = np.stack([U_su2_x, U_su2_y], axis=0)
    det_err_c, unit_err_c = _su_group_errors(links_cartan)

    verified = (
        abs(Q_clean - float(target_Q)) < 1e-13
        and abs(Q_gauge - float(target_Q)) < 1e-13
        and abs(Q_deformed - float(target_Q)) < 1e-13
        and abs(S_gauge - S_clean) < 1e-12
        and det_err_c < 1e-14
        and unit_err_c < 1e-14
    )

    return {
        "verified": bool(verified),
        "L": L,
        "target_Q": target_Q,
        "Q_clean": Q_clean,
        "Q_after_local_gauge_transform": Q_gauge,
        "Q_after_smooth_deformation": Q_deformed,
        "Q_clean_err": abs(Q_clean - float(target_Q)),
        "Q_gauge_err": abs(Q_gauge - float(target_Q)),
        "Q_deformed_err": abs(Q_deformed - float(target_Q)),
        "action_clean": S_clean,
        "action_after_gauge": S_gauge,
        "action_gauge_diff": abs(S_gauge - S_clean),
        "action_after_deformation": S_deformed,
        "max_plaquette_angle_deformed": max_plaq_def,
        "cartan_su2_det_err": det_err_c,
        "cartan_su2_unitarity_err": unit_err_c,
    }


def solve_lattice_gauge_wilson(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Lattice Yang-Mills SU(2) & SU(3) Plaquette Gauge Theory Engine."""
    t0 = time.perf_counter()
    submode = str(params.get("submode", "full")).strip().lower()
    seed = _as_int(params.get("seed", 2026035), "seed", min_val=0, max_val=MAX_SAFE_INT)
    L = _as_int(params.get("lattice_size", params.get("L", 6)), "lattice_size", min_val=3, max_val=MAX_LATTICE_L)
    D = _as_int(params.get("lattice_dim", params.get("dim", 2)), "lattice_dim", min_val=2, max_val=MAX_LATTICE_DIM)
    if D == 4 and L > 4:
        raise ValueError("For 4D lattice, lattice_size L is capped at 4 to keep runtime bounded")
    if D == 3 and L > 6:
        raise ValueError("For 3D lattice, lattice_size L is capped at 6 to keep runtime bounded")

    beta_sc = _as_float(params.get("beta", 0.4), "beta", min_val=0.05, max_val=10.0)
    beta_mc_su2 = _as_float(params.get("beta_mc", 2.0), "beta_mc", min_val=0.1, max_val=12.0)
    beta_mc_su3 = _as_float(params.get("beta_mc_su3", 4.0), "beta_mc_su3", min_val=0.2, max_val=14.0)
    n_therm = _as_int(params.get("n_therm", 60), "n_therm", min_val=0, max_val=MAX_MC_SWEEPS)
    n_meas = _as_int(params.get("n_meas", 250), "n_meas", min_val=10, max_val=MAX_MC_SWEEPS)
    topo_L = _as_int(params.get("topo_L", 8), "topo_L", min_val=4, max_val=MAX_TOPOLOGY_L)
    target_Q = _as_int(params.get("target_Q", 2), "target_Q", min_val=-12, max_val=12)
    deform_amp = _as_float(params.get("deform_amp", 0.25), "deform_amp", min_val=0.0, max_val=1.0)

    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {
        "ok": True,
        "mode": "lattice_gauge_wilson",
        "action": "lattice_gauge_wilson",
        "submode": submode,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
    }
    checks: list[bool] = []

    if submode in ("full", "gauge_invariance", "haar"):
        gauge_results: dict[str, Any] = {}
        lat_shape = (L,) * D
        for N in (2, 3):
            links = haar_sample_sun(rng, N, (D,) + lat_shape)
            det_err, unit_err = _su_group_errors(links)
            S_before, avg_p_before, n_plaq = _wilson_plaquette_action(links, beta_mc_su2 if N == 2 else beta_mc_su3)

            omega = haar_sample_sun(rng, N, lat_shape)
            om_det_err, om_unit_err = _su_group_errors(omega)
            links_tr = _apply_local_gauge_transform(links, omega)
            tr_det_err, tr_unit_err = _su_group_errors(links_tr)
            S_after, avg_p_after, _ = _wilson_plaquette_action(links_tr, beta_mc_su2 if N == 2 else beta_mc_su3)

            delta_S = abs(S_after - S_before)
            link_change_max = float(np.max(np.linalg.norm(links_tr - links, axis=(-2, -1))))
            tr_vals = np.trace(links, axis1=-2, axis2=-1)
            haar_e_tr_sq = float(np.mean(np.abs(tr_vals) ** 2))

            ok_n = (
                det_err < 1e-14
                and unit_err < 1e-14
                and om_det_err < 1e-14
                and om_unit_err < 1e-14
                and tr_det_err < 1e-14
                and tr_unit_err < 1e-14
                and delta_S < 1e-13
                and link_change_max > 0.5
            )
            checks.append(ok_n)
            gauge_results[f"SU({N})"] = {
                "N": N,
                "lattice_dim": D,
                "lattice_size": L,
                "n_plaquettes": n_plaq,
                "max_det_err": max(det_err, om_det_err, tr_det_err),
                "max_unitarity_err": max(unit_err, om_unit_err, tr_unit_err),
                "S_W_before": S_before,
                "S_W_after": S_after,
                "delta_S_W": delta_S,
                "avg_plaquette_before": avg_p_before,
                "avg_plaquette_after": avg_p_after,
                "max_link_transform_frob": link_change_max,
                "haar_sample_E_abs_tr_sq": haar_e_tr_sq,
                "verified": bool(ok_n),
            }
        out["haar_and_gauge_invariance"] = gauge_results

    if submode in ("full", "wilson_area_law", "string_tension"):
        # Strong-coupling exact vs leading -ln(beta / 2N) for SU(2) and exact Weyl vs -ln(beta / 2N^2) for SU(3)
        u2_sc_exact = _bessel_I_ratio_2_1(beta_sc)
        sigma_su2_exact = -math.log(u2_sc_exact)
        sigma_su2_sc = -math.log(beta_sc / (2.0 * 2.0))  # -ln(beta / (2N)) for N=2
        sigma_su2_sc_rel_err = abs(sigma_su2_exact - sigma_su2_sc) / sigma_su2_exact
        # Next order correction in SU(2) is +beta^2 / 24
        sigma_su2_sc_nlo = sigma_su2_sc + (beta_sc * beta_sc) / 24.0
        sigma_su2_nlo_rel_err = abs(sigma_su2_exact - sigma_su2_sc_nlo) / sigma_su2_exact

        u3_sc_exact = _exact_su3_plaquette_weyl(beta_sc)
        sigma_su3_exact = -math.log(u3_sc_exact)
        # For S_W = beta*(1 - (1/N) Re Tr U_P), N>=3 has complex Tr U -> <Re(Tr U)^2> = 1/2 -> u_N = beta / (2 N^2)
        sigma_su3_sc = -math.log(beta_sc / (2.0 * 3.0 * 3.0))
        u3_sc_nlo = beta_sc / 18.0 + (beta_sc * beta_sc) / 216.0
        sigma_su3_sc_nlo = -math.log(u3_sc_nlo)
        sigma_su3_nlo_rel_err = abs(sigma_su3_exact - sigma_su3_sc_nlo) / sigma_su3_exact

        # Real 2D Monte Carlo heatbath verification of area law <W(R,T)> = exp(-sigma * R * T)
        mc_su2 = _run_2d_su2_heatbath_wilson_loops(max(6, L), beta_mc_su2, n_therm, n_meas, rng)
        mc_su3 = _run_2d_su3_cabibbo_marinari_heatbath(max(4, min(6, L)), beta_mc_su3, max(40, n_therm // 2), max(120, n_meas // 2), rng)

        # Area-law check: W(1,1) > W(2,1) > W(2,2) > 0 and MC sigma matches exact 2D sigma within 5%
        area_law_ok = (
            sigma_su2_sc_rel_err < max(0.05, (beta_sc * beta_sc) / 10.0)
            and sigma_su2_nlo_rel_err < max(0.01, (beta_sc**4) / 20.0)
            and sigma_su3_nlo_rel_err < max(0.02, (beta_sc**2) / 5.0)
            and mc_su2["W_1x1_mc"] > mc_su2["W_2x1_mc"] > mc_su2["W_2x2_mc"] > 0.0
            and mc_su2["sigma_rel_err"] < 0.06
            and mc_su3["W_1x1_mc"] > mc_su3["W_2x1_mc"] > 0.0
            and mc_su3["sigma_rel_err"] < 0.08
            and mc_su3["post_mc_max_det_err"] < 1e-13
            and mc_su3["post_mc_max_unitarity_err"] < 1e-13
        )
        checks.append(area_law_ok)
        out["wilson_loop_area_law"] = {
            "verified": bool(area_law_ok),
            "strong_coupling_beta": beta_sc,
            "su2_strong_coupling": {
                "u2_exact_bessel": u2_sc_exact,
                "sigma_exact": sigma_su2_exact,
                "sigma_formula_minus_ln_beta_over_2N": sigma_su2_sc,
                "sigma_nlo": sigma_su2_sc_nlo,
                "lo_rel_err": sigma_su2_sc_rel_err,
                "nlo_rel_err": sigma_su2_nlo_rel_err,
                "exact_area_law_loops": {
                    "W_1x1": u2_sc_exact,
                    "W_1x2": u2_sc_exact**2,
                    "W_2x2": u2_sc_exact**4,
                },
            },
            "su3_strong_coupling": {
                "u3_exact_weyl": u3_sc_exact,
                "sigma_exact": sigma_su3_exact,
                "sigma_formula_minus_ln_beta_over_2N2": sigma_su3_sc,
                "sigma_nlo_with_baryon_term": sigma_su3_sc_nlo,
                "nlo_rel_err": sigma_su3_nlo_rel_err,
                "note_trace_factor": (
                    "For Wilson action S_W=beta*(1-(1/N)Re Tr U_P), SU(2) has real Tr U giving "
                    "u_2=beta/(2N)=beta/4, whereas SU(N>=3) has complex Tr U giving "
                    "<(Re Tr U)^2>=1/2 and u_N=beta/(2N^2)=beta/18 (+ beta^2/216 for SU(3))."
                ),
            },
            "su2_2d_heatbath_mc": mc_su2,
            "su3_2d_cabibbo_marinari_mc": mc_su3,
        }

    if submode in ("full", "topology", "topological_charge"):
        topo_main = _verify_2d_topological_charge(topo_L, target_Q, deform_amp, rng)
        # Also verify a full spectrum of winding sectors Q in {-2, -1, 0, +1, +2}
        sector_results: list[dict[str, Any]] = []
        all_sectors_ok = True
        for q_sec in (-2, -1, 0, 1, 2):
            sr = _verify_2d_topological_charge(topo_L, q_sec, deform_amp, rng)
            sector_results.append(
                {
                    "target_Q": q_sec,
                    "Q_clean": sr["Q_clean"],
                    "Q_gauge": sr["Q_after_local_gauge_transform"],
                    "Q_deformed": sr["Q_after_smooth_deformation"],
                    "max_err": max(sr["Q_clean_err"], sr["Q_gauge_err"], sr["Q_deformed_err"]),
                    "verified": sr["verified"],
                }
            )
            all_sectors_ok = all_sectors_ok and sr["verified"]
        topo_ok = topo_main["verified"] and all_sectors_ok
        checks.append(topo_ok)
        out["topological_charge_2d"] = {
            "verified": bool(topo_ok),
            "primary_sector": topo_main,
            "winding_sectors": sector_results,
        }

    if not checks:
        raise ValueError(
            f"Unknown submode {submode!r}; expected one of "
            "['full', 'gauge_invariance', 'wilson_area_law', 'topological_charge']"
        )

    out["verified"] = bool(all(checks))
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result(out)


# ===========================================================================
# ENGINE 4: Zero-Point Casimir QED, BH Thermodynamics, Bell-CHSH & Steane QEC
# ===========================================================================
def _casimir_qed_analysis(d_meters: float) -> dict[str, Any]:
    """Exact Casimir parallel-plate QED via zeta(-3)=1/120 & 60-digit Euler-Maclaurin UV cancellation."""
    # 1. Exact zeta(-3) via Bernoulli B_4 = -1/30 and via Riemann functional equation
    B4 = -1.0 / 30.0
    zeta_m3_bernoulli = -B4 / 4.0  # 1/120
    # Functional equation: zeta(1 - s) = 2 * (2*pi)^(-s) * cos(pi*s/2) * Gamma(s) * zeta(s) at s=4
    zeta_4 = (math.pi**4) / 90.0
    zeta_m3_functional = 2.0 * ((2.0 * math.pi) ** (-4)) * math.cos(2.0 * math.pi) * math.gamma(4.0) * zeta_4

    # 2. Explicit 60-digit Decimal Euler-Maclaurin UV cutoff cancellation derivation!
    # Discrete regulated zero-point mode sum (2 pols n>=1, 1 pol n=0):
    #   S_disc(alpha) = (1/2) F(0) + sum_{n=1}^inf F(n), where F(x) = int_x^inf u^2 exp(-alpha u) du
    # Continuum vacuum subtraction:
    #   S_cont(alpha) = int_0^inf F(x) dx = 6 / alpha^4  (diverges as alpha -> 0+)
    # Euler-Maclaurin: S_disc(alpha) - S_cont(alpha) = -B_2/2! F'(0) - B_4/4! F'''(0) + O(alpha^2)
    #   with F'(0) = 0, F'''(0) = -2 ==> -(-1/30)/24 * (-2) = -1/360 = -zeta(-3)/3 EXACT!
    em_target = -1.0 / 360.0
    cutoff_table: list[dict[str, Any]] = []
    with localcontext() as ctx:
        ctx.prec = 64
        target_dec = Decimal(-1) / Decimal(360)
        for alpha_str in ("0.2", "0.1", "0.05", "0.01", "0.001", "0.0001"):
            a_d = Decimal(alpha_str)
            r_d = (-a_d).exp()
            one_m_r = Decimal(1) - r_d
            s0 = r_d / one_m_r
            s1 = r_d / (one_m_r**2)
            s2 = r_d * (Decimal(1) + r_d) / (one_m_r**3)
            F0 = Decimal(2) / (a_d**3)
            disc = Decimal("0.5") * F0 + (s2 / a_d + Decimal(2) * s1 / (a_d**2) + Decimal(2) * s0 / (a_d**3))
            cont = Decimal(6) / (a_d**4)
            diff = disc - cont
            err = abs(diff - target_dec)
            cutoff_table.append(
                {
                    "alpha": float(alpha_str),
                    "divergent_bulk_6_over_alpha4": float(cont),
                    "regulated_difference": float(diff),
                    "target_minus_1_over_360": em_target,
                    "abs_err_from_limit": float(err),
                }
            )

    # Physical SI Casimir energy density E/A and attractive pressure P = -d(E/A)/dd
    energy_density = -(math.pi**2) * HBAR_SI * C_LIGHT_SI / (720.0 * (d_meters**3))
    pressure = -(math.pi**2) * HBAR_SI * C_LIGHT_SI / (240.0 * (d_meters**4))
    # Cross-check P = -d(E/A)/dd numerically via 4th-order central difference (truncation ~ 2e-13, roundoff ~ 7e-13)
    hd = 3.0e-4 * d_meters
    e_p = -(math.pi**2) * HBAR_SI * C_LIGHT_SI / (720.0 * ((d_meters + hd) ** 3))
    e_m = -(math.pi**2) * HBAR_SI * C_LIGHT_SI / (720.0 * ((d_meters - hd) ** 3))
    e_p2 = -(math.pi**2) * HBAR_SI * C_LIGHT_SI / (720.0 * ((d_meters + 2.0 * hd) ** 3))
    e_m2 = -(math.pi**2) * HBAR_SI * C_LIGHT_SI / (720.0 * ((d_meters - 2.0 * hd) ** 3))
    p_num = -(-e_p2 + 8.0 * e_p - 8.0 * e_m + e_m2) / (12.0 * hd)
    p_deriv_rel_err = abs(p_num - pressure) / abs(pressure)

    finest_cutoff_err = cutoff_table[-1]["abs_err_from_limit"]
    verified = (
        abs(zeta_m3_bernoulli - 1.0 / 120.0) < 1e-15
        and abs(zeta_m3_functional - 1.0 / 120.0) < 1e-15
        and finest_cutoff_err < 1e-10
        and p_deriv_rel_err < 1e-11
        and pressure < 0.0
    )

    return {
        "verified": bool(verified),
        "plate_separation_m": d_meters,
        "zeta_minus_3_bernoulli": zeta_m3_bernoulli,
        "zeta_minus_3_functional_eq": zeta_m3_functional,
        "zeta_minus_3_exact": 1.0 / 120.0,
        "zeta_minus_3_err": abs(zeta_m3_functional - 1.0 / 120.0),
        "euler_maclaurin_uv_cancellation": cutoff_table,
        "euler_maclaurin_finest_err": finest_cutoff_err,
        "energy_per_area_J_m2": energy_density,
        "pressure_Pa": pressure,
        "pressure_attractive": bool(pressure < 0.0),
        "pressure_vs_neg_dE_dd_rel_err": p_deriv_rel_err,
    }


def _black_hole_unruh_analysis(mass_kg: float, accel_m_s2: float) -> dict[str, Any]:
    """Exact Hawking temperature, Bekenstein-Hawking entropy, Unruh temperature & 1st law check."""
    r_s = 2.0 * G_NEWTON_SI * mass_kg / (C_LIGHT_SI**2)
    area_m2 = 4.0 * math.pi * (r_s**2)
    planck_len_m = math.sqrt(HBAR_SI * G_NEWTON_SI / (C_LIGHT_SI**3))
    kappa = (C_LIGHT_SI**4) / (4.0 * G_NEWTON_SI * mass_kg)

    T_H = (HBAR_SI * (C_LIGHT_SI**3)) / (8.0 * math.pi * G_NEWTON_SI * mass_kg * K_BOLTZMANN_SI)
    S_BH = (K_BOLTZMANN_SI * (C_LIGHT_SI**3) * area_m2) / (4.0 * G_NEWTON_SI * HBAR_SI)
    S_BH_bits = (area_m2 / (4.0 * (planck_len_m**2))) / math.log(2.0)

    T_U = (HBAR_SI * accel_m_s2) / (2.0 * math.pi * C_LIGHT_SI * K_BOLTZMANN_SI)
    T_U_at_kappa = (HBAR_SI * kappa) / (2.0 * math.pi * C_LIGHT_SI * K_BOLTZMANN_SI)
    unruh_hawking_rel_err = abs(T_U_at_kappa - T_H) / T_H

    # First law of BH thermodynamics: dE = T_H dS_BH => T_H * (dS_BH/dM) == c^2
    def s_bh_of_m(m: float) -> float:
        rs_m = 2.0 * G_NEWTON_SI * m / (C_LIGHT_SI**2)
        return (K_BOLTZMANN_SI * (C_LIGHT_SI**3) * 4.0 * math.pi * rs_m * rs_m) / (4.0 * G_NEWTON_SI * HBAR_SI)

    dm = 1e-4 * mass_kg
    dS_dM_num = (s_bh_of_m(mass_kg + dm) - s_bh_of_m(mass_kg - dm)) / (2.0 * dm)
    first_law_lhs = T_H * dS_dM_num
    first_law_rhs = C_LIGHT_SI**2
    first_law_rel_err = abs(first_law_lhs - first_law_rhs) / first_law_rhs

    # Near-horizon Tolman redshift check at r = r_s * (1 + eps)
    eps = 1e-8
    r_near = r_s * (1.0 + eps)
    redshift = math.sqrt(1.0 - r_s / r_near)
    a_proper = (G_NEWTON_SI * mass_kg) / ((r_near**2) * redshift)
    T_U_local = (HBAR_SI * a_proper) / (2.0 * math.pi * C_LIGHT_SI * K_BOLTZMANN_SI)
    T_U_redshifted = redshift * T_U_local
    tolman_rel_err = abs(T_U_redshifted - T_H) / T_H

    verified = (
        T_H > 0.0
        and S_BH > 0.0
        and T_U > 0.0
        and unruh_hawking_rel_err < 1e-14
        and first_law_rel_err < 1e-11
        and tolman_rel_err < 1e-7
    )

    return {
        "verified": bool(verified),
        "bh_mass_kg": mass_kg,
        "bh_mass_solar": mass_kg / SOLAR_MASS_KG,
        "schwarzschild_radius_m": r_s,
        "horizon_area_m2": area_m2,
        "surface_gravity_kappa_m_s2": kappa,
        "planck_length_m": planck_len_m,
        "hawking_temperature_K": T_H,
        "bekenstein_hawking_entropy_J_K": S_BH,
        "bekenstein_hawking_entropy_bits": S_BH_bits,
        "unruh_accel_m_s2": accel_m_s2,
        "unruh_temperature_K": T_U,
        "unruh_at_surface_gravity_K": T_U_at_kappa,
        "unruh_hawking_identity_rel_err": unruh_hawking_rel_err,
        "first_law_T_dS_dM_vs_c2_rel_err": first_law_rel_err,
        "tolman_near_horizon_rel_err": tolman_rel_err,
    }


def _bell_chsh_analysis(
    angles: Sequence[float] | None = None, werner_p: float = 1.0
) -> dict[str, Any]:
    """Exact Bell-CHSH Tsirelson bound 2*sqrt(2), Landau operator proof & exhaustive 16-vertex LHV<=2."""
    sigma_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    def spin_op(theta: float) -> np.ndarray:
        return math.cos(theta) * sigma_z + math.sin(theta) * sigma_x

    if angles is None:
        a0, a1, b0, b1 = 0.0, 0.5 * math.pi, 0.25 * math.pi, -0.25 * math.pi
    else:
        if len(angles) != 4:
            raise ValueError("chsh_angles must be a 4-tuple [a0, a1, b0, b1] in radians")
        a0, a1, b0, b1 = [float(x) for x in angles]

    A0, A1 = spin_op(a0), spin_op(a1)
    B0, B1 = spin_op(b0), spin_op(b1)

    # Bell state |Phi^+> = (|00> + |11>) / sqrt(2) and Werner state rho_W(p) = p |Phi^+><Phi^+| + (1-p) I/4
    phi_plus = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    rho_bell = np.outer(phi_plus, phi_plus.conj())
    rho_werner = werner_p * rho_bell + (1.0 - werner_p) * 0.25 * np.eye(4, dtype=np.complex128)

    E00 = float(np.real(np.trace(rho_werner @ np.kron(A0, B0))))
    E01 = float(np.real(np.trace(rho_werner @ np.kron(A0, B1))))
    E10 = float(np.real(np.trace(rho_werner @ np.kron(A1, B0))))
    E11 = float(np.real(np.trace(rho_werner @ np.kron(A1, B1))))
    S_quantum = E00 + E01 + E10 - E11

    # Bell operator B and Landau's identity B^2 = 4 I - [A0, A1] kron [B0, B1]
    B_op = np.kron(A0, B0) + np.kron(A0, B1) + np.kron(A1, B0) - np.kron(A1, B1)
    comm_A = A0 @ A1 - A1 @ A0
    comm_B = B0 @ B1 - B1 @ B0
    landau_rhs = 4.0 * np.eye(4, dtype=np.complex128) - np.kron(comm_A, comm_B)
    landau_err = float(np.linalg.norm(B_op @ B_op - landau_rhs))
    B_eigs = np.linalg.eigvalsh(B_op)
    op_norm_B = float(np.max(np.abs(B_eigs)))

    # Optimal angle Tsirelson evaluation
    tsirelson = 2.0 * math.sqrt(2.0)
    A0_opt, A1_opt = spin_op(0.0), spin_op(0.5 * math.pi)
    B0_opt, B1_opt = spin_op(0.25 * math.pi), spin_op(-0.25 * math.pi)
    B_opt = (
        np.kron(A0_opt, B0_opt)
        + np.kron(A0_opt, B1_opt)
        + np.kron(A1_opt, B0_opt)
        - np.kron(A1_opt, B1_opt)
    )
    S_opt_bell = float(np.real(np.vdot(phi_plus, B_opt @ phi_plus)))
    tsirelson_err = abs(S_opt_bell - tsirelson)

    # Sweep 64 random angle quadruples to verify ||B||_op <= 2*sqrt(2) universally
    rng_b = np.random.default_rng(96)
    max_sweep_norm = op_norm_B
    for _ in range(64):
        th = rng_b.uniform(0.0, 2.0 * math.pi, size=4)
        a_0, a_1, b_0, b_1 = spin_op(float(th[0])), spin_op(float(th[1])), spin_op(float(th[2])), spin_op(float(th[3]))
        Bm = np.kron(a_0, b_0) + np.kron(a_0, b_1) + np.kron(a_1, b_0) - np.kron(a_1, b_1)
        max_sweep_norm = max(max_sweep_norm, float(np.max(np.abs(np.linalg.eigvalsh(Bm)))))

    # Exhaustive proof of Classical LHV bound: enumerate all 2^4 = 16 extreme deterministic vertices
    lhv_values: list[int] = []
    for va0 in (-1, 1):
        for va1 in (-1, 1):
            for vb0 in (-1, 1):
                for vb1 in (-1, 1):
                    s_det = va0 * vb0 + va0 * vb1 + va1 * vb0 - va1 * vb1
                    lhv_values.append(abs(s_det))
    classical_lhv_max = max(lhv_values)
    all_vertices_le_2 = all(v <= 2 for v in lhv_values)

    verified = (
        tsirelson_err < 1e-14
        and landau_err < 1e-14
        and max_sweep_norm <= tsirelson + 1e-13
        and classical_lhv_max == 2
        and all_vertices_le_2
        and S_opt_bell > float(classical_lhv_max)
    )

    return {
        "verified": bool(verified),
        "angles_rad": [a0, a1, b0, b1],
        "werner_visibility": werner_p,
        "werner_critical_visibility": 1.0 / math.sqrt(2.0),
        "correlators": {"E00": E00, "E01": E01, "E10": E10, "E11": E11},
        "S_quantum": S_quantum,
        "S_optimal_bell_state": S_opt_bell,
        "tsirelson_bound": tsirelson,
        "tsirelson_err": tsirelson_err,
        "bell_operator_eigenvalues": B_eigs.tolist(),
        "bell_operator_norm": op_norm_B,
        "landau_identity_err": landau_err,
        "angle_sweep_max_operator_norm": max_sweep_norm,
        "classical_lhv_vertices_checked": len(lhv_values),
        "classical_lhv_max_bound": classical_lhv_max,
        "violates_classical_bell_inequality": bool(abs(S_quantum) > 2.0 + 1e-12),
    }


def steane_713_code_suite(
    logical_theta: float = 0.73, logical_phi: float = 1.19
) -> dict[str, Any]:
    """Exact 7-qubit Steane [[7,1,3]] CSS Quantum Error Correction Code in C^128."""
    # [7,4,3] Hamming parity-check matrix H with columns 1..7 (binary LSB..MSB)
    H = np.array(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.int64,
    )
    css_self_orthogonal = bool(np.all((H @ H.T) % 2 == 0))

    pauli_1q = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        "Y": np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
        "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    }

    def op_7q(labels: Sequence[str]) -> np.ndarray:
        op = np.array([[1.0 + 0.0j]], dtype=np.complex128)
        for ch in labels:
            op = np.kron(op, pauli_1q[ch])
        return op

    SX = [op_7q(["X" if H[r, q] else "I" for q in range(7)]) for r in range(3)]
    SZ = [op_7q(["Z" if H[r, q] else "I" for q in range(7)]) for r in range(3)]
    stabilizers = SX + SZ
    X_bar = op_7q(["X"] * 7)
    Z_bar = op_7q(["Z"] * 7)

    # 1. Exact stabilizer commutation [S_i, S_j] = 0, Hermiticity, and involution S_i^2 = I
    max_comm = 0.0
    max_herm = 0.0
    max_invol = 0.0
    I128 = np.eye(128, dtype=np.complex128)
    for i, Si in enumerate(stabilizers):
        max_herm = max(max_herm, float(np.linalg.norm(Si - Si.conj().T)))
        max_invol = max(max_invol, float(np.linalg.norm(Si @ Si - I128)))
        for j in range(i + 1, len(stabilizers)):
            Sj = stabilizers[j]
            max_comm = max(max_comm, float(np.linalg.norm(Si @ Sj - Sj @ Si)))

    # Logical operator algebra: [X_bar, S_i] = 0, [Z_bar, S_i] = 0, {X_bar, Z_bar} = 0
    max_logical_stab_comm = max(
        max(float(np.linalg.norm(X_bar @ S - S @ X_bar)), float(np.linalg.norm(Z_bar @ S - S @ Z_bar)))
        for S in stabilizers
    )
    logical_anticomm_err = float(np.linalg.norm(X_bar @ Z_bar + Z_bar @ X_bar))

    # 2. Construct exact logical codewords |0_L>, |1_L> in C^128
    ket0_L = np.zeros(128, dtype=np.complex128)
    ket1_L = np.zeros(128, dtype=np.complex128)
    inv_sqrt8 = 1.0 / math.sqrt(8.0)
    for a0 in (0, 1):
        for a1 in (0, 1):
            for a2 in (0, 1):
                cw = (a0 * H[0] + a1 * H[1] + a2 * H[2]) % 2
                idx0 = sum(int(cw[q]) << (6 - q) for q in range(7))
                idx1 = idx0 ^ 127
                ket0_L[idx0] = inv_sqrt8
                ket1_L[idx1] = inv_sqrt8

    # Verify code-space stabilization & orthonormality
    max_stab_eig_err = max(
        max(float(np.linalg.norm(S @ ket0_L - ket0_L)), float(np.linalg.norm(S @ ket1_L - ket1_L)))
        for S in stabilizers
    )
    ortho_err = abs(complex(np.vdot(ket0_L, ket1_L)))
    z_bar_0 = float(np.real(np.vdot(ket0_L, Z_bar @ ket0_L)))
    z_bar_1 = float(np.real(np.vdot(ket1_L, Z_bar @ ket1_L)))
    x_bar_flip_err = float(np.linalg.norm(X_bar @ ket0_L - ket1_L))

    # 3. Encode arbitrary superposed logical state |psi_L> = cos(theta/2)|0_L> + e^{i phi} sin(theta/2)|1_L>
    alpha = math.cos(0.5 * logical_theta)
    beta = complex(math.cos(logical_phi), math.sin(logical_phi)) * math.sin(0.5 * logical_theta)
    psi_L = alpha * ket0_L + beta * ket1_L

    # 4. Exhaustively inject & decode ALL 21 single-qubit Pauli errors (7 X, 7 Z, 7 Y) + I
    decoded_count = 0
    max_recovery_state_err = 0.0
    min_recovery_fidelity = 1.0
    syndrome_table: list[dict[str, Any]] = []
    seen_syndromes: set[tuple[int, int]] = set()

    for q in range(7):
        for p in ("X", "Z", "Y"):
            err_op = op_7q([p if i == q else "I" for i in range(7)])
            psi_err = err_op @ psi_L
            # Measure 3 Z-stabilizers -> 3-bit X-error locator jx in 0..7
            sz_vals = [float(np.real(np.vdot(psi_err, SZ[k] @ psi_err))) for k in range(3)]
            # Measure 3 X-stabilizers -> 3-bit Z-error locator jz in 0..7
            sx_vals = [float(np.real(np.vdot(psi_err, SX[k] @ psi_err))) for k in range(3)]
            jx = sum((1 if sz_vals[k] < 0.0 else 0) << k for k in range(3))
            jz = sum((1 if sx_vals[k] < 0.0 else 0) << k for k in range(3))
            seen_syndromes.add((jx, jz))

            if jx > 0 and jz == 0:
                rec_p, rec_q = "X", jx - 1
            elif jz > 0 and jx == 0:
                rec_p, rec_q = "Z", jz - 1
            elif jx > 0 and jz == jx:
                rec_p, rec_q = "Y", jx - 1
            else:
                rec_p, rec_q = "I", -1

            if rec_q >= 0:
                rec_op = op_7q([rec_p if i == rec_q else "I" for i in range(7)])
                psi_rec = rec_op @ psi_err
            else:
                psi_rec = psi_err

            state_err = float(np.linalg.norm(psi_rec - psi_L))
            fidelity = float(abs(np.vdot(psi_L, psi_rec)) ** 2)
            max_recovery_state_err = max(max_recovery_state_err, state_err)
            min_recovery_fidelity = min(min_recovery_fidelity, fidelity)

            ok_err = (rec_p == p) and (rec_q == q) and (state_err < 1e-13) and (abs(fidelity - 1.0) < 1e-13)
            if ok_err:
                decoded_count += 1
            syndrome_table.append(
                {
                    "injected": f"{p}_{q}",
                    "syndrome_jx_jz": [jx, jz],
                    "decoded": f"{rec_p}_{rec_q}",
                    "recovery_state_err": state_err,
                    "recovery_fidelity": fidelity,
                    "recovered": bool(ok_err),
                }
            )

    # 5. Verify distance d=3: check that a weight-3 logical representative X_0 X_1 X_2 commutes with stabilizers & flips |0_L>->|1_L>
    # Wait: check H @ [1,1,1,0,0,0,0]^T mod 2 = [1+0+1, 0+1+1, 0+0+0] = [0, 0, 0] mod 2!
    # So [1,1,1,0,0,0,0] IS a weight-3 codeword in C \ C^perp!
    X_w3 = op_7q(["X", "X", "X", "I", "I", "I", "I"])
    w3_comm_err = max(float(np.linalg.norm(X_w3 @ S - S @ X_w3)) for S in stabilizers)
    w3_flips_logical = float(np.linalg.norm(X_w3 @ ket0_L - ket1_L)) < 1e-13

    verified = (
        css_self_orthogonal
        and max_comm < 1e-14
        and max_herm < 1e-14
        and max_invol < 1e-14
        and max_logical_stab_comm < 1e-14
        and logical_anticomm_err < 1e-14
        and max_stab_eig_err < 1e-14
        and ortho_err < 1e-14
        and abs(z_bar_0 - 1.0) < 1e-14
        and abs(z_bar_1 + 1.0) < 1e-14
        and x_bar_flip_err < 1e-14
        and decoded_count == 21
        and len(seen_syndromes) == 21
        and max_recovery_state_err < 1e-13
        and w3_comm_err < 1e-14
        and w3_flips_logical
    )

    return {
        "verified": bool(verified),
        "code_parameters": "[[7,1,3]]",
        "hilbert_dim": 128,
        "css_self_orthogonal_HHT_zero_mod2": css_self_orthogonal,
        "max_stabilizer_commutator_norm": max_comm,
        "max_stabilizer_hermiticity_err": max_herm,
        "max_stabilizer_involution_err": max_invol,
        "max_logical_stabilizer_commutator": max_logical_stab_comm,
        "logical_XZ_anticommutator_err": logical_anticomm_err,
        "max_codespace_stabilization_err": max_stab_eig_err,
        "logical_orthonormality_err": ortho_err,
        "logical_Z_expectation_0L_1L": [z_bar_0, z_bar_1],
        "logical_X_flip_err": x_bar_flip_err,
        "single_qubit_errors_tested": 21,
        "single_qubit_errors_decoded": decoded_count,
        "distinct_nonzero_syndromes": len(seen_syndromes),
        "max_recovery_state_err": max_recovery_state_err,
        "min_recovery_fidelity": min_recovery_fidelity,
        "distance_3_weight3_logical_verified": bool(w3_comm_err < 1e-14 and w3_flips_logical),
        "syndrome_decoding_table": syndrome_table,
    }


def solve_casimir_bh_bell_qec(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Casimir QED, Black-Hole Thermodynamics/Unruh, Bell-CHSH & Steane [[7,1,3]] QEC."""
    t0 = time.perf_counter()
    submode = str(params.get("submode", "full")).strip().lower()
    d_m = _as_float(params.get("plate_separation_m", 1.0e-6), "plate_separation_m", min_val=1e-12, max_val=1.0)
    if "bh_mass_kg" in params:
        bh_mass_kg = _as_float(params["bh_mass_kg"], "bh_mass_kg", min_val=1e-8, max_val=1e50)
    else:
        bh_solar = _as_float(params.get("bh_mass_solar", 1.0), "bh_mass_solar", min_val=1e-20, max_val=1e15)
        bh_mass_kg = bh_solar * SOLAR_MASS_KG
    accel = _as_float(params.get("accel_m_s2", 9.80665), "accel_m_s2", min_val=1e-12, max_val=1e40)
    chsh_angles = params.get("chsh_angles", None)
    werner_p = _as_float(params.get("werner_visibility", 1.0), "werner_visibility", min_val=0.0, max_val=1.0)
    log_theta = _as_float(params.get("logical_theta", 0.73), "logical_theta", min_val=0.0, max_val=math.pi)
    log_phi = _as_float(params.get("logical_phi", 1.19), "logical_phi", min_val=-2.0 * math.pi, max_val=2.0 * math.pi)

    out: dict[str, Any] = {
        "ok": True,
        "mode": "casimir_bh_bell_qec",
        "action": "casimir_bh_bell_qec",
        "submode": submode,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
    }
    checks: list[bool] = []

    if submode in ("full", "casimir"):
        c_res = _casimir_qed_analysis(d_m)
        out["casimir_qed"] = c_res
        checks.append(c_res["verified"])
    if submode in ("full", "bh_unruh", "black_hole", "unruh"):
        bh_res = _black_hole_unruh_analysis(bh_mass_kg, accel)
        out["black_hole_and_unruh"] = bh_res
        checks.append(bh_res["verified"])
    if submode in ("full", "bell_chsh", "bell", "chsh"):
        b_res = _bell_chsh_analysis(chsh_angles, werner_p)
        out["bell_chsh"] = b_res
        checks.append(b_res["verified"])
    if submode in ("full", "steane_qec", "qec", "steane"):
        q_res = steane_713_code_suite(log_theta, log_phi)
        out["steane_713_qec"] = q_res
        checks.append(q_res["verified"])

    if not checks:
        raise ValueError(
            f"Unknown submode {submode!r}; expected one of "
            "['full', 'casimir', 'bh_unruh', 'bell_chsh', 'steane_qec']"
        )

    out["verified"] = bool(all(checks))
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result(out)


# ===========================================================================
# ENGINE 5: End-to-End Deterministic Certification & SHA-256 Receipt Sealing
# ===========================================================================
def solve_certify_gr_gauge_suite(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: End-to-end deterministic certification across all 4 engines (>= 15 invariants)."""
    t0 = time.perf_counter()
    write_cert = _as_bool(params.get("write_cert", False), "write_cert")
    out_path_raw = params.get("out_path", None)

    # 1. General Relativity 4D curvature tensors across all 5 built-in exact spacetimes
    schw = solve_gr_curvature_invariants({"metric": "schwarzschild", "M": 1.0, "coords": [0.0, 6.0, 1.1, 0.3]})
    rn = solve_gr_curvature_invariants({"metric": "reissner_nordstrom", "M": 1.0, "Q": 0.6, "coords": [0.0, 4.5, 1.2, 0.4]})
    kerr = solve_gr_curvature_invariants({"metric": "kerr", "M": 1.0, "a": 0.7, "coords": [0.0, 5.0, 1.1, 0.3]})
    flrw = solve_gr_curvature_invariants({"metric": "flrw", "flrw_model": "power_law", "flrw_p": 0.65, "k": 0.4, "coords": [2.5, 0.7, 1.1, 0.3]})
    ads4_g = solve_gr_curvature_invariants({"metric": "ads4", "ads_chart": "global", "L": 2.0, "coords": [0.0, 1.5, 1.1, 0.3]})
    ads4_p = solve_gr_curvature_invariants({"metric": "ads4", "ads_chart": "poincare", "L": 2.0, "coords": [0.0, 0.5, -0.3, 1.5]})

    # 2. Geodesics: photon sphere, Kerr BPT ISCO, light deflection, perihelion precession
    geo = solve_gr_geodesic_observables(
        {"submode": "full", "M": 1.0, "a": 0.7, "impact_b": 50.0, "semi_major_a": 200.0, "eccentricity": 0.2}
    )

    # 3. Lattice Yang-Mills SU(2) & SU(3) gauge invariance, Wilson loops/string tension, 2D topology
    lat = solve_lattice_gauge_wilson(
        {"submode": "full", "seed": 2026035, "lattice_size": 6, "lattice_dim": 2, "beta": 0.4, "beta_mc": 2.0, "beta_mc_su3": 4.0, "n_therm": 60, "n_meas": 250, "topo_L": 8, "target_Q": 2}
    )

    # 4. Casimir QED, Black-Hole Thermodynamics / Unruh, Bell-CHSH, Steane [[7,1,3]] QEC
    qec_suite = solve_casimir_bh_bell_qec(
        {"submode": "full", "plate_separation_m": 1.0e-6, "bh_mass_solar": 1.0, "accel_m_s2": 9.80665}
    )

    owner_block = _owner_sovereign_block()

    checks: dict[str, bool] = {
        "gr_schwarzschild_vacuum_and_kretschmann": bool(schw["verified"]),
        "gr_reissner_nordstrom_traceless_and_kretschmann": bool(rn["verified"]),
        "gr_kerr_boyer_lindquist_vacuum_and_kretschmann": bool(kerr["verified"]),
        "gr_flrw_friedmann_and_contracted_bianchi": bool(
            flrw["verified"]
            and flrw["contracted_bianchi"]["raw_partial_dG_max_abs"] > 0.1
            and flrw["contracted_bianchi"]["max_abs"] < 1e-8
        ),
        "gr_ads4_global_and_poincare_einstein_lambda": bool(ads4_g["verified"] and ads4_p["verified"]),
        "geodesic_photon_sphere_and_kerr_bpt_isco": bool(geo["photon_sphere_and_isco"]["verified"]),
        "geodesic_light_deflection_2pn_and_exact": bool(geo["light_deflection"]["verified"]),
        "geodesic_perihelion_precession_1pn_and_agm": bool(geo["perihelion_precession"]["verified"]),
        "lattice_su2_su3_haar_and_local_gauge_invariance": bool(
            lat["haar_and_gauge_invariance"]["SU(2)"]["verified"]
            and lat["haar_and_gauge_invariance"]["SU(3)"]["verified"]
        ),
        "lattice_wilson_loop_area_law_and_string_tension": bool(lat["wilson_loop_area_law"]["verified"]),
        "lattice_2d_topological_charge_winding_quantized": bool(lat["topological_charge_2d"]["verified"]),
        "casimir_qed_zeta_and_euler_maclaurin_cancellation": bool(qec_suite["casimir_qed"]["verified"]),
        "black_hole_hawking_bekenstein_unruh_identities": bool(qec_suite["black_hole_and_unruh"]["verified"]),
        "bell_chsh_tsirelson_2sqrt2_vs_classical_lhv_2": bool(qec_suite["bell_chsh"]["verified"]),
        "steane_713_css_stabilizer_and_21_of_21_qec": bool(qec_suite["steane_713_qec"]["verified"]),
        "owner_sovereign_base_weight_mutation_zero": bool(owner_block["base_weight_mutation"] == 0.0),
    }
    checks_passed = sum(1 for v in checks.values() if v)
    checks_total = len(checks)
    all_verified = checks_passed == checks_total

    summary: dict[str, Any] = {
        "base_weight_mutation": 0.0,
        "gr_schwarzschild_max_G": schw["exact_identity_checks"]["einstein_vacuum_max_abs_err"],
        "gr_schwarzschild_K_rel_err": schw["exact_identity_checks"]["kretschmann_rel_err"],
        "gr_rn_T_trace": rn["exact_identity_checks"]["stress_energy_trace_T_mu_mu"],
        "gr_rn_K_rel_err": rn["exact_identity_checks"]["kretschmann_rel_err"],
        "gr_kerr_max_G": kerr["exact_identity_checks"]["einstein_vacuum_max_abs_err"],
        "gr_kerr_K_rel_err": kerr["exact_identity_checks"]["kretschmann_rel_err"],
        "gr_kerr_1st_bianchi": kerr["symmetry_checks"]["first_bianchi_up_err"],
        "gr_flrw_contracted_bianchi_max": flrw["contracted_bianchi"]["max_abs"],
        "gr_flrw_raw_dG_max": flrw["contracted_bianchi"]["raw_partial_dG_max_abs"],
        "gr_ads4_global_eq_err": ads4_g["exact_identity_checks"]["ads_einstein_eq_max_abs_err"],
        "gr_ads4_poincare_R_err": ads4_p["exact_identity_checks"]["ricci_scalar_abs_err"],
        "geodesic_r_ph_schw": geo["photon_sphere_and_isco"]["schwarzschild_photon_sphere"]["r_ph"],
        "geodesic_r_isco_schw": geo["photon_sphere_and_isco"]["schwarzschild_isco"]["r_isco"],
        "geodesic_r_isco_kerr_prograde_a07": geo["photon_sphere_and_isco"]["kerr_isco_bpt"]["r_isco_prograde"],
        "geodesic_r_isco_kerr_retrograde_a07": geo["photon_sphere_and_isco"]["kerr_isco_bpt"]["r_isco_retrograde"],
        "geodesic_deflection_b50_rk4_err": geo["light_deflection"]["rk4_vs_exact_abs_err"],
        "geodesic_precession_a200_rk4_err": geo["perihelion_precession"]["rk4_vs_exact_abs_err"],
        "geodesic_max_conservation_err": max(
            geo["photon_sphere_and_isco"]["schwarzschild_photon_sphere"]["rk4_max_dNorm"],
            geo["photon_sphere_and_isco"]["kerr_eccentric_bound_orbit"]["rk4_max_dNorm"],
            geo["light_deflection"]["rk4_max_dNorm"],
            geo["perihelion_precession"]["rk4_max_dNorm"],
        ),
        "lattice_su2_det_err": lat["haar_and_gauge_invariance"]["SU(2)"]["max_det_err"],
        "lattice_su3_det_err": lat["haar_and_gauge_invariance"]["SU(3)"]["max_det_err"],
        "lattice_su2_gauge_delta_S": lat["haar_and_gauge_invariance"]["SU(2)"]["delta_S_W"],
        "lattice_su3_gauge_delta_S": lat["haar_and_gauge_invariance"]["SU(3)"]["delta_S_W"],
        "lattice_su2_sc_sigma_rel_err": lat["wilson_loop_area_law"]["su2_strong_coupling"]["lo_rel_err"],
        "lattice_su2_mc_sigma_rel_err": lat["wilson_loop_area_law"]["su2_2d_heatbath_mc"]["sigma_rel_err"],
        "lattice_su3_mc_sigma_rel_err": lat["wilson_loop_area_law"]["su3_2d_cabibbo_marinari_mc"]["sigma_rel_err"],
        "lattice_topo_Q_max_err": max(s["max_err"] for s in lat["topological_charge_2d"]["winding_sectors"]),
        "casimir_zeta_m3_err": qec_suite["casimir_qed"]["zeta_minus_3_err"],
        "casimir_euler_maclaurin_err": qec_suite["casimir_qed"]["euler_maclaurin_finest_err"],
        "casimir_pressure_1um_Pa": qec_suite["casimir_qed"]["pressure_Pa"],
        "bh_solar_T_H_K": qec_suite["black_hole_and_unruh"]["hawking_temperature_K"],
        "bh_unruh_hawking_rel_err": qec_suite["black_hole_and_unruh"]["unruh_hawking_identity_rel_err"],
        "bh_first_law_rel_err": qec_suite["black_hole_and_unruh"]["first_law_T_dS_dM_vs_c2_rel_err"],
        "bell_chsh_S_quantum": qec_suite["bell_chsh"]["S_optimal_bell_state"],
        "bell_chsh_tsirelson_err": qec_suite["bell_chsh"]["tsirelson_err"],
        "bell_chsh_classical_lhv_max": qec_suite["bell_chsh"]["classical_lhv_max_bound"],
        "steane_713_max_comm": qec_suite["steane_713_qec"]["max_stabilizer_commutator_norm"],
        "steane_713_decoded": qec_suite["steane_713_qec"]["single_qubit_errors_decoded"],
        "steane_713_total_errors": qec_suite["steane_713_qec"]["single_qubit_errors_tested"],
        "steane_713_max_state_err": qec_suite["steane_713_qec"]["max_recovery_state_err"],
    }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    payload: dict[str, Any] = {
        "ok": True,
        "verified": all_verified,
        "all_verified": all_verified,
        "mode": "certify_gr_gauge_suite",
        "action": "certify_gr_gauge_suite",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "base_weight_mutation": 0.0,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "checks": checks,
        "summary": summary,
        "elapsed_ms": elapsed_ms,
    }

    receipt = _seal_receipt(payload)
    out: dict[str, Any] = dict(payload)
    out["payload_sha256"] = receipt["payload_sha256"]
    out["receipt_sha256"] = receipt["receipt_sha256"]
    out["receipt"] = receipt

    if write_cert:
        cert_path = _resolve_safe_cert_path(out_path_raw)
        cert_path.parent.mkdir(parents=True, exist_ok=True)
        cert_text = _strict_dumps(receipt, indent=2, sort_keys=True) + "\n"
        cert_path.write_text(cert_text, encoding="utf-8")
        out["cert_path"] = str(cert_path)
        out["cert_bytes"] = len(cert_text.encode("utf-8"))
        out["cert_file_sha256"] = hashlib.sha256(cert_text.encode("utf-8")).hexdigest()

    return _finalize_result(out)


# ===========================================================================
# Canonical Dispatchers, Tool Entrypoints & CLI
# ===========================================================================
_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "gr_curvature_invariants": solve_gr_curvature_invariants,
    "gr_geodesic_observables": solve_gr_geodesic_observables,
    "lattice_gauge_wilson": solve_lattice_gauge_wilson,
    "casimir_bh_bell_qec": solve_casimir_bh_bell_qec,
    "certify_gr_gauge_suite": solve_certify_gr_gauge_suite,
}


def tool_quantum_gravity_gr_tensor_and_gauge_field_oracle(
    mode: str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Two-argument fail-closed entrypoint `(mode_or_action, params)`."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return _fail("Argument 'mode'/'action' must be a non-empty string")
        clean_mode = mode.strip()
        if clean_mode not in _ACTION_HANDLERS:
            return _fail(
                f"Unknown action {clean_mode!r}; supported actions: {list(SUPPORTED_ACTIONS)}",
                mode=clean_mode,
                error_code="UNKNOWN_ACTION",
            )
        if params is None:
            clean_params: dict[str, Any] = {}
        elif isinstance(params, Mapping):
            clean_params = dict(params)
        else:
            return _fail(
                f"'params' must be a mapping/dict, got {type(params).__name__}",
                mode=clean_mode,
                error_code="INVALID_PARAMS",
            )

        _check_input_tree(clean_params)
        _validate_generic_caps(clean_params)
        return _ACTION_HANDLERS[clean_mode](clean_params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}", mode=mode if isinstance(mode, str) else None)


def dispatch_quantum_gravity_gauge(arguments: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical single-argument fail-closed dispatcher accepting dict or JSON string."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload: dict[str, Any] = parsed
        elif isinstance(arguments, Mapping):
            payload = dict(arguments)
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(arguments).__name__}")

        _check_input_tree(payload)

        raw_mode = payload.get("mode")
        raw_action = payload.get("action")
        if raw_mode is not None and raw_action is not None:
            if not isinstance(raw_mode, str) or not isinstance(raw_action, str):
                return _fail("Arguments 'mode' and 'action' must be strings")
            if raw_mode.strip() != raw_action.strip():
                return _fail(f"Conflicting 'mode' ({raw_mode!r}) and 'action' ({raw_action!r}) provided")
            chosen_mode = raw_action
        elif raw_action is not None:
            chosen_mode = raw_action
        elif raw_mode is not None:
            chosen_mode = raw_mode
        else:
            return _fail("Missing required string argument 'action' (or 'mode')")

        if not isinstance(chosen_mode, str) or not chosen_mode.strip():
            return _fail("Invalid required string argument 'action'")
        if len(chosen_mode) > 128:
            return _fail("Argument 'action' exceeds maximum length (128)")
        mode = chosen_mode.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)", mode=mode)
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}", mode=mode)
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k not in ("mode", "action")}

        return tool_quantum_gravity_gr_tensor_and_gauge_field_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


dispatch_quantum_gravity_gr_tensor_and_gauge_field_oracle = dispatch_quantum_gravity_gauge
dispatch = dispatch_quantum_gravity_gauge
run_quantum_gravity_gauge = dispatch_quantum_gravity_gauge


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical standalone tool entrypoint for Tool #96."""
    return dispatch_quantum_gravity_gauge(args)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(dict_or_json)` or `(action, params)`."""
    if isinstance(arguments, str) and params is not None:
        return dispatch_quantum_gravity_gauge({"action": arguments, "params": dict(params)})
    return dispatch_quantum_gravity_gauge(arguments)


def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic certification suite across all 4 physics engines without writing disk."""
    res = solve_certify_gr_gauge_suite({"write_cert": False})
    return _finalize_result({k: v for k, v in res.items() if k != "receipt"})


def certify_oracle(out_path: Path | None = None) -> dict[str, Any]:
    """Run full certification suite and seal tamper-evident SHA-256 receipt."""
    target = out_path if out_path is not None else (LAB_ROOT / DEFAULT_CERT_REL_PATH)
    res = solve_certify_gr_gauge_suite({"write_cert": True, "out_path": str(target)})
    return res["receipt"]


run_certification = certify_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--verify-receipt`, `--schema`, `--demo`, `run`)
# ---------------------------------------------------------------------------
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave-35D Tool #96: General Relativity Curvature Tensor, Geodesic, Lattice Gauge "
            "Theory (SU(2)/SU(3)), Casimir QED, BH Thermodynamics, Bell-CHSH & Steane [[7,1,3]] QEC Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("demo", "schema", "run", "certify", "verify-receipt"),
        default=None,
        help="Subcommand: demo, schema, run, certify, or verify-receipt.",
    )
    parser.add_argument("--certify", action="store_true", help="Run full certification and seal SHA-256 receipt.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA as strict JSON.")
    parser.add_argument("--demo", action="store_true", help="Run deterministic verification demo.")
    parser.add_argument("--action", "--mode", dest="mode", type=str, default="", help="Oracle action/mode for `run`.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of action parameters.")
    parser.add_argument("--json", action="store_true", help="Emit full strict JSON output for demo.")
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help=f"Output path for --certify receipt (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--verify-receipt", type=str, default="", help="Verify SHA-256 integrity of a receipt JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt or args.command == "verify-receipt":
        target = args.verify_receipt or args.out
        verdict = verify_gr_gauge_receipt(Path(target))
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.certify or args.command == "certify":
        out_p = _resolve_safe_cert_path(args.out)
        receipt = certify_oracle(out_path=out_p)
        verdict = verify_gr_gauge_receipt(out_p)
        summary = {
            "schema_version": receipt["schema_version"],
            "oracle": receipt["oracle"],
            "tool_number": receipt["tool_number"],
            "wave": receipt["wave"],
            "out_path": str(out_p),
            "all_verified": receipt["payload"]["all_verified"],
            "checks_passed": receipt["payload"]["checks_passed"],
            "checks_total": receipt["payload"]["checks_total"],
            "base_weight_mutation": receipt["owner_sovereign"]["base_weight_mutation"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
            "elapsed_ms": receipt["payload"]["elapsed_ms"],
            "summary": receipt["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (receipt["payload"]["all_verified"] and verdict["valid"]) else 1

    if args.mode or args.command == "run":
        if not args.mode:
            print(_strict_dumps(_fail("Missing --action/--mode for run command"), indent=2))
            return 1
        res = dispatch_quantum_gravity_gauge({"action": args.mode, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(_strict_dumps(res, indent=2))
        else:
            s = res["summary"]
            print(
                f"[Wave-35D Tool #96 GR / Lattice Gauge / Casimir / QEC Oracle DEMO] "
                f"Kerr|G|={s['gr_kerr_max_G']:.1e} KerrK_rel={s['gr_kerr_K_rel_err']:.1e} "
                f"FLRW_divG={s['gr_flrw_contracted_bianchi_max']:.1e} | "
                f"Geo_dN={s['geodesic_max_conservation_err']:.1e} "
                f"KerrISCO={s['geodesic_r_isco_kerr_prograde_a07']:.4f}M/{s['geodesic_r_isco_kerr_retrograde_a07']:.4f}M | "
                f"SU2/SU3_dS={s['lattice_su2_gauge_delta_S']:.1e}/{s['lattice_su3_gauge_delta_S']:.1e} "
                f"TopoQ_err={s['lattice_topo_Q_max_err']:.1e} | "
                f"CasimirEM={s['casimir_euler_maclaurin_err']:.1e} "
                f"CHSH={s['bell_chsh_S_quantum']:.6f}(LHV<={s['bell_chsh_classical_lhv_max']}) "
                f"Steane={s['steane_713_decoded']}/{s['steane_713_total_errors']} "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    parser.print_help()
    return 0


__all__ = [
    "ORACLE_NAME",
    "MODULE_NAME",
    "ORACLE_VERSION",
    "TOOL_NUMBER",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "QUANTUM_GRAVITY_GAUGE_TOOL_SCHEMA",
    "QUANTUM_GRAVITY_GR_TENSOR_AND_GAUGE_FIELD_ORACLE_TOOL_SCHEMA",
    "OPENAI_QUANTUM_GRAVITY_GAUGE_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "compute_gr_curvature_tensors",
    "kerr_isco_bpt",
    "kerr_photon_orbit_eq",
    "haar_sample_su2",
    "haar_sample_sun",
    "steane_713_code_suite",
    "solve_gr_curvature_invariants",
    "solve_gr_geodesic_observables",
    "solve_lattice_gauge_wilson",
    "solve_casimir_bh_bell_qec",
    "solve_certify_gr_gauge_suite",
    "tool_quantum_gravity_gr_tensor_and_gauge_field_oracle",
    "dispatch_quantum_gravity_gauge",
    "dispatch_quantum_gravity_gr_tensor_and_gauge_field_oracle",
    "dispatch",
    "run_quantum_gravity_gauge",
    "run_tool",
    "execute_tool",
    "verify_gr_gauge_receipt",
    "verify_receipt",
    "run_canonical_demo",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
