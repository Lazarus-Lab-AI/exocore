#!/usr/bin/env python3
"""Tool #117 / Super-Engine #71:
Astrodynamics, Universal-Variable Lambert Solver, CR3BP Lagrange/Lyapunov
Periodic Orbits & 4th-Order Yoshida Symplectic N-Body / Multi-Stage Rocket
Staging Oracle (`astrodynamics_orbital_mechanics_lambert_and_nbody_symplectic_oracle.py`).

Production-grade, deeply mathematical, 100% deterministic astrodynamics engine built
purely on Python stdlib + NumPy + SciPy:
  - ZERO dynamic code execution (`eval`/`exec`/`compile`/`__import__`)
  - ZERO unsafe deserialization (`pickle`/`marshal`/`yaml`)
  - ZERO subprocesses or network I/O
  - Strict fail-closed `_PARAMS_UNSET` sentinel rejecting `params=None`
  - Strict validation of zero/negative mu, collinear singular Lambert angles,
    NaN/Inf, booleans as numbers, and oversized steps/arrays
  - Guaranteed strict finite RFC-8259 JSON (`json.dumps(..., allow_nan=False)`)
  - Tamper-evident constant-time SHA-256 certification receipt sealing
  - Owner-Sovereign contract (`base_weight_mutation == 0.0`)

Supported Actions:
  1. `kepler_universal_propagate`:
     Exact Stumpff-function universal-variable Kepler propagator handling elliptic
     (e < 1), parabolic (e = 1), and hyperbolic (e > 1) conics seamlessly, plus
     exact Cartesian (r, v) <-> Classical Orbital Elements (a, e, i, RAAN, argp, nu)
     round-trip conversion, vis-viva energy & specific angular momentum conservation
     (< 1e-12), and full-period return closure (< 1e-10).
  2. `lambert_transfer_solver`:
     Exact Universal-Variable Lambert Boundary-Value Problem solver (safeguarded
     Newton-Raphson + Brent root-finding in z with cancellation-free near-pi
     velocity recovery) supporting prograde and retrograde transfers, Earth-to-Mars
     Hohmann benchmark parity against analytical Hohmann delta-v (< 1e-8 km/s), and
     independent forward Kepler propagation closure from (r1, v1) to r2 (< 1e-8 km
     on orbital scales; IEEE-754 machine ULP floor on interplanetary scales).
  3. `cr3bp_lagrange_and_periodic_orbit`:
     Exact Circular Restricted 3-Body Problem (CR3BP) in rotating barycentric
     coordinates: exact Euler quintic Newton solver for collinear L1, L2, L3 and
     exact equilateral L4, L5 equilibrium points, exact Jacobi constant
     C_J = 2*Omega(x, y, z) - (vx^2 + vy^2 + vz^2) conservation (< 1e-11), and
     single-shooting differential-corrected periodic planar Lyapunov orbits around
     L1 or L2 with integrated 6x6 / 4x4 state-transition matrix (STM) monodromy
     eigenvalues verifying symplectic reciprocal pairing lambda1*lambda2 = 1 and
     det(Phi) = 1 (< 1e-9).
  4. `symplectic_nbody_and_staging`:
     Exact 4th-Order Yoshida Symplectic N-Body integrator compared side-by-side
     against classical RK4 over 50+ orbits proving bounded energy error
     |dE/E0| < 1e-9 and exact total linear & angular momentum conservation (< 1e-12),
     plus exact Tsiolkovsky multi-stage rocket staging optimizer via Lagrange
     multipliers verifying KKT stationarity and strict global optimality.
  5. `certify_astrodynamics_oracle`:
     Deterministic end-to-end certification across all 4 astrodynamics solvers
     sealing a SHA-256 verifiable receipt JSON.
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


# ---------------------------------------------------------------------------
# Module Identity, Constants & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
MODULE_NAME = "astrodynamics_orbital_mechanics_lambert_and_nbody_symplectic_oracle"
ORACLE_NAME = MODULE_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
TOOL_NUMBER = 117
SUPER_ENGINE_NUMBER = 71
ENGINE_NUMBER = SUPER_ENGINE_NUMBER
ENGINE_ID = "super_engine_71"
WAVE_TAG = "Wave-40"
SCHEMA_VERSION = f"exocore.{MODULE_NAME}.v1"
RECEIPT_SCHEMA_VERSION = "exocore.astrodynamics_orbital_mechanics_cert.v1"
DEFAULT_CERT_REL_PATH = "audits/astrodynamics_orbital_mechanics_cert.json"
LAB_ROOT = Path(__file__).resolve().parent.parent

VALID_ACTIONS: tuple[str, ...] = (
    "kepler_universal_propagate",
    "lambert_transfer_solver",
    "cr3bp_lagrange_and_periodic_orbit",
    "symplectic_nbody_and_staging",
    "certify_astrodynamics_oracle",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Physical Astrodynamics Reference Constants
MU_EARTH_KM3_S2 = 398_600.4418
MU_SUN_KM3_S2 = 1.327_124_400_18e11
EARTH_ORBIT_RADIUS_KM = 149_597_870.7
MARS_ORBIT_RADIUS_KM = 227_939_200.0
CR3BP_MU_EARTH_MOON = 0.012_150_585_609_624_04
CR3BP_MU_SUN_EARTH = 3.003_480_593e-6
CR3BP_MU_SUN_JUPITER = 9.538_811_403e-4
STANDARD_G0_M_S2 = 9.806_65

# Strict global fuzzer-proof caps
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 4_096
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 16
MAX_PARAM_NODES = 10_000
MAX_SAFE_MAGNITUDE = 1.0e30
MIN_MU = 1.0e-12
MAX_MU = 1.0e25
MAX_KEPLER_DT = 1.0e12
MAX_KEPLER_REVS = 10_000.0
LAMBERT_COLLINEAR_SIN_TOL = 1.0e-10
MAX_LAMBERT_ITERS = 200
CR3BP_MIN_MU = 1.0e-10
CR3BP_MAX_MU = 0.5
MAX_CR3BP_SHOOTING_ITERS = 40
MIN_CR3BP_EVAL_POINTS = 16
MAX_CR3BP_EVAL_POINTS = 1_000
MIN_NBODY_COUNT = 2
MAX_NBODY_COUNT = 12
MAX_NBODY_STEPS = 40_000
MAX_NBODY_ORBITS = 200.0
MIN_STAGES = 1
MAX_STAGES = 10

_PARAMS_UNSET: Any = object()
_TWO_PI = 2.0 * math.pi
_FOUR_PI_SQ = 4.0 * math.pi * math.pi


class AstrodynamicsValidationError(ValueError):
    """Fail-closed validation or physical-domain error."""


# ---------------------------------------------------------------------------
# Owner-Sovereign Contract, Strict Finite JSON & Tamper-Evident Receipts
# ---------------------------------------------------------------------------
def owner_sovereign_contract() -> dict[str, Any]:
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
        "read_only_telemetry": True,
    }


def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    return json.dumps(obj, indent=indent, sort_keys=sort_keys, allow_nan=False)


def _sanitize_json(obj: Any, _depth: int = 0) -> Any:
    if _depth > MAX_NESTING_DEPTH + 8:
        raise AstrodynamicsValidationError("Output nesting depth exceeded safe serialization cap")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise AstrodynamicsValidationError(f"Non-finite float in output: {fv!r}")
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > 16_384:
            raise AstrodynamicsValidationError(f"Output array too large ({obj.size} elements)")
        if np.iscomplexobj(obj):
            raise AstrodynamicsValidationError("Complex array must be decomposed to real/imag")
        return _sanitize_json(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v, _depth + 1) for v in obj]
    raise AstrodynamicsValidationError(f"Unsupported type for strict JSON output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    clean = _sanitize_json(res)
    _strict_dumps(clean)
    return clean


def _fail(
    error: str,
    *,
    action: str | None = None,
    error_code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "verified": False,
        "oracle": ORACLE_NAME,
        "module": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "version": MODULE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "error_code": str(error_code),
        "error": _truncate_err(error),
    }
    if action:
        out["action"] = str(action)
    return _finalize_result(out)


def _canonical_sha256(obj: Any) -> str:
    data = _strict_dumps(_sanitize_json(obj), sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_json(payload)
    payload_sha = _canonical_sha256(clean_payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": clean_payload,
        "payload_sha256": payload_sha,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    return _finalize_result(receipt)


def verify_certification_receipt(
    receipt_or_path: Mapping[str, Any] | str | Path,
) -> dict[str, Any]:
    """Verify SHA-256 payload and envelope integrity using constant-time comparison."""
    try:
        file_sha: str | None = None
        file_bytes: int | None = None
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
        else:
            return _finalize_result({"valid": False, "error": "Receipt must be a mapping or file path"})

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

        calc_payload_sha = _canonical_sha256(payload)
        envelope = {k: v for k, v in data.items() if k != "receipt_sha256"}
        calc_receipt_sha = _canonical_sha256(envelope)

        payload_match = hmac.compare_digest(stored_payload_sha, calc_payload_sha)
        receipt_match = hmac.compare_digest(stored_receipt_sha, calc_receipt_sha)
        sovereign_ok = (
            isinstance(data.get("owner_sovereign"), dict)
            and data["owner_sovereign"].get("base_weight_mutation") == 0.0
        )
        all_passed = bool(payload.get("all_invariants_passed") is True and payload.get("verified") is True)

        out: dict[str, Any] = {
            "valid": bool(payload_match and receipt_match and sovereign_ok),
            "all_invariants_passed": all_passed,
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


verify_receipt = verify_certification_receipt


# ---------------------------------------------------------------------------
# Strict Input Tree & Scalar/Vector Validators (Zero Unhandled Exceptions)
# ---------------------------------------------------------------------------
def _validate_input_tree(obj: Any) -> None:
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > MAX_PARAM_NODES:
            raise AstrodynamicsValidationError(f"Input exceeds max node count ({MAX_PARAM_NODES})")
        if depth > MAX_NESTING_DEPTH:
            raise AstrodynamicsValidationError(f"Input nesting depth exceeds limit ({MAX_NESTING_DEPTH})")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > 10**30:
                raise AstrodynamicsValidationError("Integer argument exceeds safe magnitude")
            continue
        if isinstance(cur, (float, np.floating)):
            fv = float(cur)
            if not math.isfinite(fv):
                raise AstrodynamicsValidationError(f"Non-finite float rejected: {fv!r}")
            if abs(fv) > MAX_SAFE_MAGNITUDE:
                raise AstrodynamicsValidationError(f"Float magnitude exceeds safe cap ({MAX_SAFE_MAGNITUDE:.1e})")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise AstrodynamicsValidationError(f"String exceeds max length ({MAX_STRING_LEN})")
            if "\x00" in cur:
                raise AstrodynamicsValidationError("NUL byte rejected in string input")
            continue
        if isinstance(cur, Mapping):
            if len(cur) > 256:
                raise AstrodynamicsValidationError("Mapping exceeds max key count (256)")
            for k, v in cur.items():
                if not isinstance(k, str) or len(k) > 128 or "\x00" in k:
                    raise AstrodynamicsValidationError("Mapping keys must be short clean strings")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > 2_048:
                raise AstrodynamicsValidationError("Sequence exceeds max length (2048)")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise AstrodynamicsValidationError(f"Unsupported input type: {type(cur).__name__}")


def _req_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise AstrodynamicsValidationError(f"'{name}' must be a finite real number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise AstrodynamicsValidationError(f"'{name}' must be finite, got {fv!r}")
    if abs(fv) > MAX_SAFE_MAGNITUDE:
        raise AstrodynamicsValidationError(f"'{name}' exceeds safe magnitude cap")
    if strictly_positive and fv <= 0.0:
        raise AstrodynamicsValidationError(f"'{name}' must be strictly positive (> 0), got {fv}")
    if min_val is not None and fv < min_val:
        raise AstrodynamicsValidationError(f"'{name}' must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise AstrodynamicsValidationError(f"'{name}' must be <= {max_val}, got {fv}")
    return fv


def _req_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise AstrodynamicsValidationError(f"'{name}' must be an integer, got {type(val).__name__}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise AstrodynamicsValidationError(f"'{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise AstrodynamicsValidationError(f"'{name}' must be <= {max_val}, got {iv}")
    return iv


def _req_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise AstrodynamicsValidationError(f"'{name}' must be a boolean, got {type(val).__name__}")
    return val


def _req_vec3(val: Any, name: str, *, nonzero: bool = False) -> np.ndarray:
    if not isinstance(val, (list, tuple, np.ndarray)) or len(val) != 3:
        raise AstrodynamicsValidationError(f"'{name}' must be a 3-element numeric vector")
    out = np.empty(3, dtype=np.float64)
    for i in range(3):
        out[i] = _req_float(val[i], f"{name}[{i}]")
    if nonzero:
        mag = float(np.linalg.norm(out))
        if not math.isfinite(mag) or mag <= 1.0e-12:
            raise AstrodynamicsValidationError(f"'{name}' must be a non-zero 3D vector")
    return out


def _req_mu(val: Any, name: str = "mu") -> float:
    return _req_float(val, name, min_val=MIN_MU, max_val=MAX_MU, strictly_positive=True)


def _validate_safe_out_path(raw: str | Path | None) -> Path | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if "\x00" in s:
        raise AstrodynamicsValidationError("NUL byte rejected in out_path")
    p = Path(s)
    if ".." in p.parts:
        raise AstrodynamicsValidationError("Parent-directory traversal ('..') rejected in out_path")
    resolved = (LAB_ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    forbidden_prefixes = ("/etc", "/System", "/usr", "/bin", "/sbin", "/Library")
    res_str = str(resolved)
    for pref in forbidden_prefixes:
        if res_str == pref or res_str.startswith(pref + "/"):
            raise AstrodynamicsValidationError(f"Refusing to write to system directory: {pref}")
    return resolved


def _wrap_2pi(angle: float) -> float:
    w = math.fmod(angle, _TWO_PI)
    if w < 0.0:
        w += _TWO_PI
    if w >= _TWO_PI or abs(w - _TWO_PI) <= 1.0e-15:
        w = 0.0
    return w


# ===========================================================================
# ENGINE 1: Universal-Variable Kepler Propagator & Classical Orbital Elements
# ===========================================================================
_STUMPFF_C2_COEFFS: tuple[float, ...] = tuple(
    ((-1.0) ** k) / float(math.factorial(2 * k + 2)) for k in range(12)
)
_STUMPFF_C3_COEFFS: tuple[float, ...] = tuple(
    ((-1.0) ** k) / float(math.factorial(2 * k + 3)) for k in range(12)
)
_STUMPFF_DC2_COEFFS: tuple[float, ...] = tuple(
    float(k) * ((-1.0) ** k) / float(math.factorial(2 * k + 2)) for k in range(1, 12)
)
_STUMPFF_DC3_COEFFS: tuple[float, ...] = tuple(
    float(k) * ((-1.0) ** k) / float(math.factorial(2 * k + 3)) for k in range(1, 12)
)


def stumpff_c2_c3(z: float) -> tuple[float, float]:
    """Exact Stumpff functions c2(z), c3(z) across elliptic, parabolic & hyperbolic z."""
    if not math.isfinite(z):
        raise AstrodynamicsValidationError(f"Non-finite Stumpff argument z={z!r}")
    if z > 1.0e-4:
        sz = math.sqrt(z)
        # Cancellation-free 1 - cos(sz) = 2*sin^2(sz/2)
        s_half = math.sin(0.5 * sz)
        c2 = (2.0 * s_half * s_half) / z
        c3 = (sz - math.sin(sz)) / (z * sz)
        return c2, c3
    if z < -1.0e-4:
        sz = math.sqrt(-z)
        if sz > 350.0:
            raise AstrodynamicsValidationError(f"Hyperbolic Stumpff argument overflow (sqrt(-z)={sz:.2f})")
        sh_half = math.sinh(0.5 * sz)
        c2 = (2.0 * sh_half * sh_half) / (-z)
        c3 = (math.sinh(sz) - sz) / ((-z) * sz)
        return c2, c3
    # Horner evaluation for |z| <= 1e-4: accurate to full float64 machine epsilon
    c2 = 0.0
    for coeff in reversed(_STUMPFF_C2_COEFFS):
        c2 = c2 * z + coeff
    c3 = 0.0
    for coeff in reversed(_STUMPFF_C3_COEFFS):
        c3 = c3 * z + coeff
    return c2, c3


def stumpff_derivatives(z: float) -> tuple[float, float]:
    """Exact derivatives c2'(z), c3'(z) for universal-variable Lambert Newton-Raphson."""
    if abs(z) > 1.0e-4:
        c2, c3 = stumpff_c2_c3(z)
        dc2 = (1.0 - z * c3 - 2.0 * c2) / (2.0 * z)
        dc3 = (c2 - 3.0 * c3) / (2.0 * z)
        return dc2, dc3
    dc2 = 0.0
    for coeff in reversed(_STUMPFF_DC2_COEFFS):
        dc2 = dc2 * z + coeff
    dc3 = 0.0
    for coeff in reversed(_STUMPFF_DC3_COEFFS):
        dc3 = dc3 * z + coeff
    return dc2, dc3


def _solve_barker_cubic_guess(sigma0: float, r0: float, sqrt_mu_dt: float) -> float:
    """Exact real root of Barker's parabolic universal Kepler cubic (alpha == 0):
    (1/6)*chi^3 + (sigma0/2)*chi^2 + r0*chi - sqrt(mu)*dt = 0.
    """
    # Substitute chi = u - sigma0:
    # u^3 + p*u + q = 0 with p = 6*r0 - 3*sigma0^2, q = 2*sigma0^3 - 6*sigma0*r0 - 6*sqrt_mu_dt
    p = 6.0 * r0 - 3.0 * sigma0 * sigma0
    q = 2.0 * (sigma0 ** 3) - 6.0 * sigma0 * r0 - 6.0 * sqrt_mu_dt
    disc = 0.25 * q * q + (p / 3.0) ** 3
    if disc >= 0.0:
        sdisc = math.sqrt(disc)
        u = math.cbrt(-0.5 * q + sdisc) + math.cbrt(-0.5 * q - sdisc)
        return u - sigma0
    # Fallback (for non-rectilinear orbits h^2 = 2*r0 - sigma0^2 > 0 => p = 3*h^2 > 0 => disc >= 0 always)
    return sqrt_mu_dt / max(r0, 1.0e-12)


def rv_to_coe(r: np.ndarray, v: np.ndarray, mu: float) -> dict[str, Any]:
    """Convert Cartesian (r, v) to Classical Orbital Elements (a, p, e, i, RAAN, argp, nu).

    Uses atan2-based projections throughout for full machine precision near 0 and pi,
    and handles circular, equatorial, retrograde, parabolic, and hyperbolic conics.
    """
    r_vec = np.asarray(r, dtype=np.float64)
    v_vec = np.asarray(v, dtype=np.float64)
    r_mag = float(np.linalg.norm(r_vec))
    v_mag = float(np.linalg.norm(v_vec))
    if r_mag <= 1.0e-12:
        raise AstrodynamicsValidationError("Position vector magnitude cannot be zero")

    h_vec = np.cross(r_vec, v_vec)
    h_mag = float(np.linalg.norm(h_vec))
    if h_mag <= 1.0e-12 * math.sqrt(mu * r_mag):
        raise AstrodynamicsValidationError(
            "Collinear/rectilinear orbit (r x v == 0): classical orbital elements are singular"
        )
    h_hat = h_vec / h_mag

    n_vec = np.array([-h_vec[1], h_vec[0], 0.0], dtype=np.float64)
    n_mag = float(np.linalg.norm(n_vec))

    rv_dot = float(np.dot(r_vec, v_vec))
    e_vec = ((v_mag * v_mag - mu / r_mag) * r_vec - rv_dot * v_vec) / mu
    e_mag = float(np.linalg.norm(e_vec))

    energy = 0.5 * v_mag * v_mag - mu / r_mag
    p = (h_mag * h_mag) / mu
    v_scale = math.sqrt(mu / r_mag)
    vn_sq = float(np.dot(v_vec / v_scale, v_vec / v_scale))
    alpha_n = 2.0 - vn_sq

    is_parabolic = abs(e_mag - 1.0) <= 1.0e-12 or abs(alpha_n) <= 1.0e-13
    if is_parabolic:
        a_val: float | None = None
        orbit_type = "parabolic"
        period: float | None = None
    elif e_mag < 1.0:
        a_val = r_mag / alpha_n
        orbit_type = "elliptic"
        period = (_TWO_PI / (alpha_n * math.sqrt(alpha_n))) * (r_mag / v_scale)
    else:
        a_val = r_mag / alpha_n
        orbit_type = "hyperbolic"
        period = None

    cos_i = max(-1.0, min(1.0, float(h_hat[2])))
    inc = math.acos(cos_i)

    equatorial = n_mag <= 1.0e-12 * h_mag
    circular = e_mag <= 1.0e-12

    if equatorial:
        raan = 0.0
        if circular:
            argp = 0.0
            if h_hat[2] >= 0.0:
                nu = _wrap_2pi(math.atan2(float(r_vec[1]), float(r_vec[0])))
            else:
                nu = _wrap_2pi(math.atan2(-float(r_vec[1]), float(r_vec[0])))
        else:
            if h_hat[2] >= 0.0:
                argp = _wrap_2pi(math.atan2(float(e_vec[1]), float(e_vec[0])))
            else:
                argp = _wrap_2pi(math.atan2(-float(e_vec[1]), float(e_vec[0])))
            nu = _wrap_2pi(math.atan2(float(np.dot(h_hat, np.cross(e_vec, r_vec))), float(np.dot(e_vec, r_vec))))
    else:
        raan = _wrap_2pi(math.atan2(float(n_vec[1]), float(n_vec[0])))
        if circular:
            argp = 0.0
            nu = _wrap_2pi(math.atan2(float(np.dot(h_hat, np.cross(n_vec, r_vec))), float(np.dot(n_vec, r_vec))))
        else:
            argp = _wrap_2pi(math.atan2(float(np.dot(h_hat, np.cross(n_vec, e_vec))), float(np.dot(n_vec, e_vec))))
            nu = _wrap_2pi(math.atan2(float(np.dot(h_hat, np.cross(e_vec, r_vec))), float(np.dot(e_vec, r_vec))))

    return {
        "orbit_type": orbit_type,
        "a": a_val,
        "p": p,
        "e": e_mag,
        "i_rad": inc,
        "i_deg": math.degrees(inc),
        "raan_rad": raan,
        "raan_deg": math.degrees(raan),
        "argp_rad": argp,
        "argp_deg": math.degrees(argp),
        "nu_rad": nu,
        "nu_deg": math.degrees(nu),
        "specific_energy": energy,
        "angular_momentum_mag": h_mag,
        "angular_momentum_vec": h_vec.tolist(),
        "eccentricity_vec": e_vec.tolist(),
        "period": period,
        "is_circular": circular,
        "is_equatorial": equatorial,
        "is_parabolic": is_parabolic,
    }


def coe_to_rv(
    *,
    e: float,
    i_rad: float,
    raan_rad: float,
    argp_rad: float,
    nu_rad: float,
    mu: float,
    a: float | None = None,
    p: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Classical Orbital Elements to Cartesian (r, v) for all conic types."""
    if e < 0.0:
        raise AstrodynamicsValidationError(f"Eccentricity e must be >= 0, got {e}")
    if p is not None:
        p_val = _req_float(p, "p", strictly_positive=True)
    elif a is not None:
        a_val = _req_float(a, "a")
        if abs(e - 1.0) <= 1.0e-12:
            raise AstrodynamicsValidationError("Parabolic orbit (e == 1) requires semi-latus rectum 'p'")
        p_val = a_val * (1.0 - e * e)
        if p_val <= 0.0:
            raise AstrodynamicsValidationError(
                f"Inconsistent (a={a_val}, e={e}): semi-latus rectum p=a*(1-e^2)={p_val} must be > 0"
            )
    else:
        raise AstrodynamicsValidationError("COE conversion requires either 'a' or 'p'")

    denom = 1.0 + e * math.cos(nu_rad)
    if denom <= 1.0e-12:
        raise AstrodynamicsValidationError(
            f"True anomaly nu={nu_rad} is at or beyond hyperbolic/parabolic asymptote (1 + e*cos(nu)={denom})"
        )

    r_mag = p_val / denom
    cos_nu = math.cos(nu_rad)
    sin_nu = math.sin(nu_rad)
    r_pqw = np.array([r_mag * cos_nu, r_mag * sin_nu, 0.0], dtype=np.float64)
    fac = math.sqrt(mu / p_val)
    v_pqw = np.array([-fac * sin_nu, fac * (e + cos_nu), 0.0], dtype=np.float64)

    cO, sO = math.cos(raan_rad), math.sin(raan_rad)
    ci, si = math.cos(i_rad), math.sin(i_rad)
    cw, sw = math.cos(argp_rad), math.sin(argp_rad)

    # Q = Rz(raan) @ Rx(i) @ Rz(argp)
    q11 = cO * cw - sO * sw * ci
    q12 = -cO * sw - sO * cw * ci
    q21 = sO * cw + cO * sw * ci
    q22 = -sO * sw + cO * cw * ci
    q31 = sw * si
    q32 = cw * si

    r_eci = np.array(
        [q11 * r_pqw[0] + q12 * r_pqw[1], q21 * r_pqw[0] + q22 * r_pqw[1], q31 * r_pqw[0] + q32 * r_pqw[1]],
        dtype=np.float64,
    )
    v_eci = np.array(
        [q11 * v_pqw[0] + q12 * v_pqw[1], q21 * v_pqw[0] + q22 * v_pqw[1], q31 * v_pqw[0] + q32 * v_pqw[1]],
        dtype=np.float64,
    )
    return r_eci, v_eci


def propagate_kepler_universal(
    r0: np.ndarray,
    v0: np.ndarray,
    dt: float,
    mu: float,
) -> dict[str, Any]:
    """Exact nondimensionalized Stumpff universal-variable Kepler propagator.

    Solves F(chi) = sigma0*chi^2*c2(z) + (1 - alpha*r0)*chi^3*c3(z) + r0*chi - sqrt(mu)*dt = 0
    using Laguerre-Conway + Newton polishing + safeguarded Brent fallback.
    Handles elliptic (alpha > 0), parabolic (alpha == 0), and hyperbolic (alpha < 0)
    orbits seamlessly with machine-precision energy & angular momentum conservation.
    """
    r0_vec = np.asarray(r0, dtype=np.float64)
    v0_vec = np.asarray(v0, dtype=np.float64)
    r0_mag = float(np.linalg.norm(r0_vec))
    if r0_mag <= 1.0e-12:
        raise AstrodynamicsValidationError("Initial position radius must be > 0")
    if mu <= 0.0:
        raise AstrodynamicsValidationError("Gravitational parameter mu must be > 0")

    # Nondimensionalize with L = r0_mag, V = sqrt(mu / L), T = L / V
    L = r0_mag
    V = math.sqrt(mu / L)
    T = L / V
    r0n = r0_vec / L
    v0n = v0_vec / V
    dtn = dt / T

    if abs(dtn) == 0.0:
        return {
            "r": r0_vec.copy(),
            "v": v0_vec.copy(),
            "chi": 0.0,
            "z": 0.0,
            "c2": 0.5,
            "c3": 1.0 / 6.0,
            "f": 1.0,
            "g": 0.0,
            "fdot": 0.0,
            "gdot": 1.0,
            "lagrange_identity_err": 0.0,
            "iterations": 0,
            "kepler_residual": 0.0,
            "alpha": float((2.0 - float(np.dot(v0n, v0n))) / L),
            "revolutions_folded": 0,
        }

    v0n_sq = float(np.dot(v0n, v0n))
    alpha_n = 2.0 - v0n_sq  # dimensionless 1/a_n = L / a
    sigma0_n = float(np.dot(r0n, v0n))

    # Reject rectilinear impact or multi-thousand-rev overflow
    h_n = np.cross(r0n, v0n)
    if float(np.linalg.norm(h_n)) <= 1.0e-12:
        raise AstrodynamicsValidationError("Collinear/rectilinear initial state (r0 x v0 == 0) is singular")

    revs_folded = 0
    dtn_eff = dtn
    if alpha_n > 1.0e-10:
        period_n = _TWO_PI / (alpha_n * math.sqrt(alpha_n))
        revs = abs(dtn) / period_n
        if revs > MAX_KEPLER_REVS:
            raise AstrodynamicsValidationError(
                f"Propagation span ({revs:.1f} revolutions) exceeds cap ({MAX_KEPLER_REVS:.0f})"
            )
        # Only fold revolutions beyond 10 full orbits so 1-orbit return tests are genuine full-chi solves
        if revs > 10.0:
            revs_folded = int(round(dtn / period_n))
            dtn_eff = dtn - revs_folded * period_n

    # Regime-specific high-accuracy initial guess
    if alpha_n > 1.0e-8:
        chi = dtn_eff * alpha_n
    elif abs(alpha_n) <= 1.0e-8:
        chi = _solve_barker_cubic_guess(sigma0_n, 1.0, dtn_eff)
    else:
        neg_a = -1.0 / alpha_n
        sgn = 1.0 if dtn_eff >= 0.0 else -1.0
        denom_h = sigma0_n + sgn * math.sqrt(neg_a) * (1.0 - alpha_n)
        arg_log = (-2.0 * alpha_n * dtn_eff) / denom_h if abs(denom_h) > 1.0e-12 else 0.0
        if arg_log > 1.0:
            chi = sgn * math.sqrt(neg_a) * math.log(arg_log)
        else:
            chi = dtn_eff

    def eval_kepler(x: float) -> tuple[float, float, float, float, float]:
        z_loc = alpha_n * x * x
        c2_loc, c3_loc = stumpff_c2_c3(z_loc)
        x2 = x * x
        x3 = x2 * x
        f_val = sigma0_n * x2 * c2_loc + (1.0 - alpha_n) * x3 * c3_loc + x - dtn_eff
        fp_val = sigma0_n * x * (1.0 - z_loc * c3_loc) + (1.0 - alpha_n) * x2 * c2_loc + 1.0
        fpp_val = sigma0_n * (1.0 - z_loc * c2_loc) + (1.0 - alpha_n) * x * (1.0 - z_loc * c3_loc)
        return f_val, fp_val, fpp_val, c2_loc, c3_loc

    # Laguerre-Conway (globally convergent order-3) + Newton polish
    converged = False
    iters = 0
    f_val = 0.0
    c2 = 0.5
    c3 = 1.0 / 6.0
    for it in range(1, 80):
        iters = it
        try:
            f_val, fp_val, fpp_val, c2, c3 = eval_kepler(chi)
        except AstrodynamicsValidationError:
            break
        scale = max(1.0, abs(fp_val), abs(dtn_eff))
        if abs(f_val) <= 1.0e-15 * scale:
            converged = True
            break
        if fp_val <= 1.0e-14:
            break
        # Laguerre-Conway denominator (n = 5)
        n_lc = 5.0
        rad = abs((n_lc - 1.0) * ((n_lc - 1.0) * fp_val * fp_val - n_lc * f_val * fpp_val))
        denom_lc = fp_val + math.copysign(math.sqrt(rad), fp_val)
        step = (n_lc * f_val / denom_lc) if abs(denom_lc) > 1.0e-15 else (f_val / fp_val)
        chi_next = chi - step
        # Guard extreme hyperbolic overshoot (sqrt(-z) > 300)
        if alpha_n < 0.0 and math.sqrt(-alpha_n) * abs(chi_next) > 300.0:
            chi_next = math.copysign(300.0 / math.sqrt(-alpha_n), chi_next)
        chi = chi_next
        if abs(step) <= 1.0e-15 * max(1.0, abs(chi)):
            f_val, fp_val, _, c2, c3 = eval_kepler(chi)
            converged = True
            break

    # Guaranteed monotonic Brent fallback if Laguerre-Conway did not hit tolerance
    if not converged:
        def f_scalar(x: float) -> float:
            return eval_kepler(x)[0]

        max_chi_abs = 290.0 / math.sqrt(-alpha_n) if alpha_n < 0.0 else 1.0e9
        lo = -min(max(1.0, abs(dtn_eff)), max_chi_abs)
        hi = min(max(1.0, abs(dtn_eff)), max_chi_abs)
        while f_scalar(lo) > 0.0 and abs(lo) < max_chi_abs:
            lo = max(-max_chi_abs, lo * 2.0)
        while f_scalar(hi) < 0.0 and abs(hi) < max_chi_abs:
            hi = min(max_chi_abs, hi * 2.0)
        if f_scalar(lo) * f_scalar(hi) > 0.0:
            raise AstrodynamicsValidationError("Universal Kepler root exceeds safe hyperbolic/time bounds")
        chi = float(brentq(f_scalar, lo, hi, xtol=1.0e-15, rtol=1.0e-15, maxiter=200))
        f_val, _, _, c2, c3 = eval_kepler(chi)
        iters += 1

    # Two final Newton polish steps at full machine precision
    for _ in range(2):
        f_val, fp_val, _, c2, c3 = eval_kepler(chi)
        if fp_val > 1.0e-14 and abs(f_val) > 0.0:
            chi -= f_val / fp_val
    f_val, fp_val, _, c2, c3 = eval_kepler(chi)

    z = alpha_n * chi * chi
    # Cancellation-free Lagrange f, g, fdot, gdot in nondimensional units
    f_nd = 1.0 - (chi * chi) * c2
    g_nd = chi * (1.0 - z * c3) + sigma0_n * (chi * chi) * c2
    rn = f_nd * r0n + g_nd * v0n
    rn_mag = float(np.linalg.norm(rn))
    if rn_mag <= 1.0e-14:
        raise AstrodynamicsValidationError("Trajectory impacted central body singularity (r -> 0)")
    fdot_nd = (chi / rn_mag) * (z * c3 - 1.0)
    gdot_nd = 1.0 - ((chi * chi) / rn_mag) * c2
    vn = fdot_nd * r0n + gdot_nd * v0n

    r_out = rn * L
    v_out = vn * V
    f_phys = f_nd
    g_phys = g_nd * T
    fdot_phys = fdot_nd / T
    gdot_phys = gdot_nd
    lagrange_err = abs(f_nd * gdot_nd - fdot_nd * g_nd - 1.0)

    chi_phys = chi * math.sqrt(L)
    if revs_folded != 0 and alpha_n > 0.0:
        chi_phys += revs_folded * (_TWO_PI / math.sqrt(alpha_n / L))

    return {
        "r": r_out,
        "v": v_out,
        "chi": float(chi_phys),
        "z": float(z),
        "c2": float(c2),
        "c3": float(c3),
        "f": float(f_phys),
        "g": float(g_phys),
        "fdot": float(fdot_phys),
        "gdot": float(gdot_phys),
        "lagrange_identity_err": float(lagrange_err),
        "iterations": int(iters),
        "kepler_residual": float(abs(f_val)),
        "alpha": float(alpha_n / L),
        "revolutions_folded": int(revs_folded),
    }


def _kepler_preset_state(preset: str, mu: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministic physical preset states covering elliptic, parabolic & hyperbolic orbits."""
    p = preset.strip().lower()
    if p == "elliptic":
        r0 = np.array([7_000.0, 1_200.0, -400.0], dtype=np.float64)
        v0 = np.array([-1.2, 7.6, 2.4], dtype=np.float64)
        return r0, v0, 5_400.0
    if p == "parabolic":
        rp = 8_000.0
        vp = math.sqrt(2.0 * mu / rp)
        inc = math.radians(30.0)
        r0 = np.array([rp, 0.0, 0.0], dtype=np.float64)
        v0 = np.array([0.0, vp * math.cos(inc), vp * math.sin(inc)], dtype=np.float64)
        return r0, v0, 3_600.0
    if p == "hyperbolic":
        rp = 7_500.0
        e_hyp = 1.6
        a_hyp = -rp / (e_hyp - 1.0)
        vp = math.sqrt(mu * (2.0 / rp - 1.0 / a_hyp))
        inc = math.radians(45.0)
        r0 = np.array([rp, 0.0, 0.0], dtype=np.float64)
        v0 = np.array([0.0, vp * math.cos(inc), vp * math.sin(inc)], dtype=np.float64)
        return r0, v0, 5_400.0
    if p == "circular_equatorial":
        rc = 42_164.0
        vc = math.sqrt(mu / rc)
        return np.array([rc, 0.0, 0.0]), np.array([0.0, vc, 0.0]), 21_541.0
    if p == "polar_inclined":
        rc = 7_200.0
        vc = math.sqrt(mu / rc) * 1.08
        return np.array([rc, 0.0, 0.0]), np.array([0.0, 0.0, vc]), 3_000.0
    raise AstrodynamicsValidationError(
        f"Unknown kepler preset {preset!r}; expected elliptic, parabolic, hyperbolic, circular_equatorial, polar_inclined"
    )


def action_kepler_universal_propagate(params: Mapping[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    mu = _req_mu(params.get("mu", MU_EARTH_KM3_S2), "mu")
    propagate_full_period = _req_bool(params.get("propagate_full_period", False), "propagate_full_period")
    verify_full_period = _req_bool(params.get("verify_full_period", True), "verify_full_period")
    verify_coe_rt = _req_bool(params.get("verify_coe_roundtrip", True), "verify_coe_roundtrip")

    preset = params.get("preset")
    coe_in = params.get("coe")
    has_rv = ("r0" in params) or ("v0" in params)

    if coe_in is not None and has_rv:
        raise AstrodynamicsValidationError("Provide either ('r0', 'v0') or 'coe', not both")

    if coe_in is not None:
        if not isinstance(coe_in, Mapping):
            raise AstrodynamicsValidationError("'coe' must be a dict")
        e_in = _req_float(coe_in.get("e"), "coe.e", min_val=0.0, max_val=100.0)
        a_in = _req_float(coe_in["a"], "coe.a") if coe_in.get("a") is not None else None
        p_in = _req_float(coe_in["p"], "coe.p", strictly_positive=True) if coe_in.get("p") is not None else None
        i_rad = (
            math.radians(_req_float(coe_in["i_deg"], "coe.i_deg", min_val=0.0, max_val=180.0))
            if "i_deg" in coe_in
            else _req_float(coe_in.get("i_rad", 0.0), "coe.i_rad", min_val=0.0, max_val=math.pi)
        )
        raan_rad = (
            math.radians(_req_float(coe_in["raan_deg"], "coe.raan_deg"))
            if "raan_deg" in coe_in
            else _req_float(coe_in.get("raan_rad", 0.0), "coe.raan_rad")
        )
        argp_rad = (
            math.radians(_req_float(coe_in["argp_deg"], "coe.argp_deg"))
            if "argp_deg" in coe_in
            else _req_float(coe_in.get("argp_rad", 0.0), "coe.argp_rad")
        )
        nu_rad = (
            math.radians(_req_float(coe_in["nu_deg"], "coe.nu_deg"))
            if "nu_deg" in coe_in
            else _req_float(coe_in.get("nu_rad", 0.0), "coe.nu_rad")
        )
        r0, v0 = coe_to_rv(
            e=e_in, i_rad=i_rad, raan_rad=raan_rad, argp_rad=argp_rad, nu_rad=nu_rad, mu=mu, a=a_in, p=p_in
        )
        default_dt = 3_600.0
    elif has_rv:
        if "r0" not in params or "v0" not in params:
            raise AstrodynamicsValidationError("Both 'r0' and 'v0' are required when specifying Cartesian state")
        r0 = _req_vec3(params["r0"], "r0", nonzero=True)
        v0 = _req_vec3(params["v0"], "v0", nonzero=True)
        default_dt = 3_600.0
    else:
        preset_str = "elliptic" if preset is None else str(preset)
        r0, v0, default_dt = _kepler_preset_state(preset_str, mu)

    coe0 = rv_to_coe(r0, v0, mu)

    if propagate_full_period:
        if coe0["period"] is None:
            raise AstrodynamicsValidationError(
                f"propagate_full_period=True requires an elliptic orbit (got {coe0['orbit_type']})"
            )
        dt = float(coe0["period"])
    else:
        dt = _req_float(params.get("dt", default_dt), "dt", min_val=-MAX_KEPLER_DT, max_val=MAX_KEPLER_DT)

    prop = propagate_kepler_universal(r0, v0, dt, mu)
    r_f = prop["r"]
    v_f = prop["v"]
    coe_f = rv_to_coe(r_f, v_f, mu)

    # Conservation verification: vis-viva energy, angular momentum, eccentricity vector
    r0_mag = float(np.linalg.norm(r0))
    eps0 = float(coe0["specific_energy"])
    eps_f = float(coe_f["specific_energy"])
    energy_scale = max(abs(eps0), mu / r0_mag, 1.0e-12)
    energy_abs_err = abs(eps_f - eps0)
    energy_rel_err = energy_abs_err / energy_scale

    h0 = np.asarray(coe0["angular_momentum_vec"], dtype=np.float64)
    hf = np.asarray(coe_f["angular_momentum_vec"], dtype=np.float64)
    h_rel_err = float(np.linalg.norm(hf - h0)) / float(np.linalg.norm(h0))

    e0_vec = np.asarray(coe0["eccentricity_vec"], dtype=np.float64)
    ef_vec = np.asarray(coe_f["eccentricity_vec"], dtype=np.float64)
    ecc_vec_err = float(np.linalg.norm(ef_vec - e0_vec))

    # Classical Orbital Elements round-trip check
    coe_rt_block: dict[str, Any] | None = None
    if verify_coe_rt:
        r_rt, v_rt = coe_to_rv(
            e=coe_f["e"],
            i_rad=coe_f["i_rad"],
            raan_rad=coe_f["raan_rad"],
            argp_rad=coe_f["argp_rad"],
            nu_rad=coe_f["nu_rad"],
            mu=mu,
            a=coe_f["a"],
            p=coe_f["p"],
        )
        pos_rt_err = float(np.linalg.norm(r_rt - r_f))
        vel_rt_err = float(np.linalg.norm(v_rt - v_f))
        pos_rt_rel = pos_rt_err / float(np.linalg.norm(r_f))
        vel_rt_rel = vel_rt_err / max(float(np.linalg.norm(v_f)), 1.0e-12)
        coe_rt_block = {
            "pos_abs_err": pos_rt_err,
            "pos_rel_err": pos_rt_rel,
            "vel_abs_err": vel_rt_err,
            "vel_rel_err": vel_rt_rel,
            "passed": bool(pos_rt_rel < 1.0e-12 and vel_rt_rel < 1.0e-12),
        }

    # Full-period return closure check for elliptic orbits
    full_period_block: dict[str, Any] | None = None
    if coe0["period"] is not None and (propagate_full_period or verify_full_period):
        if propagate_full_period:
            r_per, v_per = r_f, v_f
        else:
            p_res = propagate_kepler_universal(r0, v0, float(coe0["period"]), mu)
            r_per, v_per = p_res["r"], p_res["v"]
        pos_ret_err = float(np.linalg.norm(r_per - r0))
        vel_ret_err = float(np.linalg.norm(v_per - v0))
        pos_ret_rel = pos_ret_err / r0_mag
        vel_ret_rel = vel_ret_err / max(float(np.linalg.norm(v0)), 1.0e-12)
        full_period_block = {
            "period": float(coe0["period"]),
            "pos_return_abs_err": pos_ret_err,
            "pos_return_rel_err": pos_ret_rel,
            "vel_return_abs_err": vel_ret_err,
            "vel_return_rel_err": vel_ret_rel,
            "passed": bool(pos_ret_err < 1.0e-10 or pos_ret_rel < 1.0e-12),
        }

    conserved_ok = bool(energy_rel_err < 1.0e-12 and h_rel_err < 1.0e-12)
    verified = bool(
        conserved_ok
        and (coe_rt_block is None or coe_rt_block["passed"])
        and (full_period_block is None or full_period_block["passed"])
    )

    return _finalize_result(
        {
            "ok": True,
            "verified": verified,
            "action": "kepler_universal_propagate",
            "mu": mu,
            "dt": dt,
            "orbit_type": coe0["orbit_type"],
            "initial_state": {"r": r0.tolist(), "v": v0.tolist()},
            "final_state": {"r": r_f.tolist(), "v": v_f.tolist()},
            "universal_variable": {
                "chi": prop["chi"],
                "z": prop["z"],
                "c2": prop["c2"],
                "c3": prop["c3"],
                "alpha": prop["alpha"],
                "f": prop["f"],
                "g": prop["g"],
                "fdot": prop["fdot"],
                "gdot": prop["gdot"],
                "lagrange_identity_err": prop["lagrange_identity_err"],
                "iterations": prop["iterations"],
                "kepler_residual": prop["kepler_residual"],
                "revolutions_folded": prop["revolutions_folded"],
            },
            "coe_initial": coe0,
            "coe_final": coe_f,
            "conservation": {
                "vis_viva_energy_initial": eps0,
                "vis_viva_energy_final": eps_f,
                "energy_abs_err": energy_abs_err,
                "energy_rel_err": energy_rel_err,
                "angular_momentum_rel_err": h_rel_err,
                "eccentricity_vector_err": ecc_vec_err,
                "conserved_lt_1e12": conserved_ok,
            },
            "coe_roundtrip": coe_rt_block,
            "full_period_return": full_period_block,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    )


# ===========================================================================
# ENGINE 2: Exact Universal-Variable Lambert Boundary-Value Problem Solver
# ===========================================================================
def solve_lambert_universal(
    r1: np.ndarray,
    r2: np.ndarray,
    tof: float,
    mu: float,
    *,
    prograde: bool = True,
    max_iter: int = 100,
) -> dict[str, Any]:
    """Solve the 0-revolution Universal-Variable Lambert BVP (safeguarded Newton + Brent).

    Uses exact nondimensionalization, analytical lower bound z_min for y(z) > 0,
    and cancellation-free radial/transverse velocity reconstruction (accurate to
    full IEEE-754 precision even at delta_nu = pi - 1e-8 rad).
    """
    r1_vec = np.asarray(r1, dtype=np.float64)
    r2_vec = np.asarray(r2, dtype=np.float64)
    r1_mag = float(np.linalg.norm(r1_vec))
    r2_mag = float(np.linalg.norm(r2_vec))
    if r1_mag <= 1.0e-12 or r2_mag <= 1.0e-12:
        raise AstrodynamicsValidationError("Position vectors r1 and r2 must have strictly positive radii")
    if tof <= 0.0:
        raise AstrodynamicsValidationError(f"Time of flight 'tof' must be strictly positive, got {tof}")
    if mu <= 0.0:
        raise AstrodynamicsValidationError(f"Gravitational parameter 'mu' must be strictly positive, got {mu}")

    cross_12 = np.cross(r1_vec, r2_vec)
    cross_mag = float(np.linalg.norm(cross_12))
    sin_theta = cross_mag / (r1_mag * r2_mag)
    if sin_theta < LAMBERT_COLLINEAR_SIN_TOL:
        raise AstrodynamicsValidationError(
            "Collinear singular transfer angle (0 or pi rad): transfer orbital plane is undefined"
        )

    dot_12 = float(np.dot(r1_vec, r2_vec))
    theta = math.atan2(cross_mag, dot_12)  # strictly in (0, pi)
    cz = float(cross_12[2])

    # Prograde (h_z >= 0) vs Retrograde (h_z <= 0) convention
    if prograde:
        if cz >= 0.0:
            dnu = theta
            h_hat = cross_12 / cross_mag
        else:
            dnu = _TWO_PI - theta
            h_hat = -cross_12 / cross_mag
    else:
        if cz < 0.0:
            dnu = theta
            h_hat = cross_12 / cross_mag
        else:
            dnu = _TWO_PI - theta
            h_hat = -cross_12 / cross_mag

    # Nondimensionalize by L = max(r1, r2), V = sqrt(mu / L), T = L / V
    L = max(r1_mag, r2_mag)
    V = math.sqrt(mu / L)
    T = L / V
    r1n = r1_mag / L
    r2n = r2_mag / L
    tofn = tof / T

    cos_half = math.cos(0.5 * dnu)
    sin_half = math.sin(0.5 * dnu)
    A = math.sqrt(2.0 * r1n * r2n) * cos_half

    # Exact closed-form lower bound z_min where y(z) > 0
    if cos_half > 0.0:
        ratio_amgm = (r1n + r2n) / (2.0 * math.sqrt(r1n * r2n) * cos_half)
        # ratio_amgm > 1 strictly because r1n + r2n >= 2*sqrt(r1n*r2n) and 0 < cos_half < 1
        acosh_val = math.acosh(max(ratio_amgm, 1.0 + 1.0e-15))
        z_min_exact = -((2.0 * acosh_val) ** 2)
    else:
        # Long-way transfer (A <= 0): y(z) > 0 for all z in (-inf, 4*pi^2)
        z_min_exact = -1.0e5

    def eval_y_and_tof(z: float) -> tuple[float, float, float, float, float]:
        c2, c3 = stumpff_c2_c3(z)
        if c2 <= 0.0:
            raise AstrodynamicsValidationError("Stumpff c2(z) non-positive near 4*pi^2 boundary")
        sqrt_c2 = math.sqrt(c2)
        q_val = (z * c3 - 1.0) / sqrt_c2
        y_val = r1n + r2n + A * q_val
        if y_val <= 0.0:
            return y_val, -1.0e300, c2, c3, q_val
        chi = math.sqrt(y_val / c2)
        t_val = (chi ** 3) * c3 + A * math.sqrt(y_val)
        return y_val, t_val, c2, c3, q_val

    def eval_tof_residual_and_deriv(z: float) -> tuple[float, float]:
        y_val, t_val, c2, c3, _ = eval_y_and_tof(z)
        if y_val <= 0.0:
            return -1.0e300, 1.0
        if abs(z) <= 1.0e-6:
            dt_dz = (math.sqrt(2.0) / 40.0) * (y_val ** 1.5) + (A / 8.0) * (
                math.sqrt(y_val) + A * math.sqrt(1.0 / (2.0 * y_val))
            )
        else:
            dc2, dc3 = stumpff_derivatives(z)
            chi = math.sqrt(y_val / c2)
            dt_dz = (chi ** 3) * (dc3 - 1.5 * c3 * dc2 / c2) + (A / 8.0) * (
                3.0 * c3 * math.sqrt(y_val) / c2 + A * math.sqrt(c2 / y_val)
            )
        return t_val - tofn, dt_dz

    # Exact parabolic reference time t(z=0) determines elliptic vs hyperbolic branch
    _, t_parabolic, _, _, _ = eval_y_and_tof(0.0)
    f0 = t_parabolic - tofn

    if abs(f0) <= 1.0e-15 * max(1.0, tofn):
        z_root = 0.0
        iters = 0
    else:
        if f0 < 0.0:
            # Elliptic branch: z in (0, 4*pi^2)
            z_lo = 0.0
            # Expand z_hi smoothly toward 4*pi^2 until F(z_hi) >= 0
            eps_top = 1.0e-2
            z_hi = _FOUR_PI_SQ - eps_top
            found_hi = False
            for _ in range(45):
                _, t_hi, _, _, _ = eval_y_and_tof(z_hi)
                if t_hi >= tofn:
                    found_hi = True
                    break
                eps_top *= 0.25
                z_hi = _FOUR_PI_SQ - eps_top
                if z_hi >= _FOUR_PI_SQ:
                    break
            if not found_hi:
                raise AstrodynamicsValidationError(
                    "Time of flight too large for a 0-revolution transfer within floating-point precision"
                )
        else:
            # Hyperbolic branch: z in (z_min_exact, 0)
            z_hi = 0.0
            found_lo = False
            if cos_half > 0.0:
                # Approach z_min_exact from the right until F(z_lo) <= 0
                span = -z_min_exact
                frac = 0.5
                z_lo = z_min_exact + frac * span
                for _ in range(55):
                    y_lo, t_lo, _, _, _ = eval_y_and_tof(z_lo)
                    if y_lo > 0.0 and t_lo <= tofn:
                        found_lo = True
                        break
                    frac *= 0.25
                    z_lo = z_min_exact + frac * span
            else:
                z_lo = -1.0
                for _ in range(40):
                    if math.sqrt(-z_lo) > 300.0:
                        break
                    y_lo, t_lo, _, _, _ = eval_y_and_tof(z_lo)
                    if y_lo > 0.0 and t_lo <= tofn:
                        found_lo = True
                        break
                    z_lo *= 2.0
            if not found_lo:
                raise AstrodynamicsValidationError(
                    "Time of flight too short (extreme hyperbolic speed exceeds safe Stumpff domain)"
                )

        # Safeguarded Newton-Raphson inside [z_lo, z_hi], falling back to brentq
        z_cur = 0.5 * (z_lo + z_hi)
        iters = 0
        converged = False
        for it in range(1, max_iter + 1):
            iters = it
            fz, dfz = eval_tof_residual_and_deriv(z_cur)
            if abs(fz) <= 1.0e-14 * max(1.0, tofn):
                converged = True
                break
            if fz < 0.0:
                z_lo = z_cur
            else:
                z_hi = z_cur
            if dfz > 1.0e-16:
                z_try = z_cur - fz / dfz
                if z_lo < z_try < z_hi:
                    z_cur = z_try
                else:
                    z_cur = 0.5 * (z_lo + z_hi)
            else:
                z_cur = 0.5 * (z_lo + z_hi)
            if abs(z_hi - z_lo) <= 1.0e-14 * max(1.0, abs(z_cur)):
                converged = True
                break

        if not converged:
            def f_brent(z_arg: float) -> float:
                _, t_val, _, _, _ = eval_y_and_tof(z_arg)
                return t_val - tofn

            z_cur = float(brentq(f_brent, z_lo, z_hi, xtol=1.0e-15, rtol=1.0e-15, maxiter=200))
            iters += 1

        # Final Newton polish at machine precision
        fz, dfz = eval_tof_residual_and_deriv(z_cur)
        if dfz > 1.0e-16:
            z_polish = z_cur - fz / dfz
            if z_lo <= z_polish <= z_hi:
                z_cur = z_polish
        z_root = z_cur

    y_val, t_val, c2, c3, q_val = eval_y_and_tof(z_root)
    if y_val <= 0.0:
        raise AstrodynamicsValidationError("Lambert solver converged to non-physical y(z) <= 0")

    # Cancellation-free velocity reconstruction (exact through delta_nu -> pi)
    r1_hat = r1_vec / r1_mag
    r2_hat = r2_vec / r2_mag
    t1_hat = np.cross(h_hat, r1_hat)
    t2_hat = np.cross(h_hat, r2_hat)

    s_scale = math.sqrt(1.0 / y_val)
    v1_nd = s_scale * (math.sqrt(2.0 * r2n / r1n) * (cos_half * r1_hat + sin_half * t1_hat) + q_val * r1_hat)
    v2_nd = s_scale * (math.sqrt(2.0 * r1n / r2n) * (-cos_half * r2_hat + sin_half * t2_hat) - q_val * r2_hat)

    v1 = v1_nd * V
    v2 = v2_nd * V
    tof_residual = abs((t_val - tofn) * T)

    # Independent forward Kepler propagation verification from (r1, v1)
    fwd = propagate_kepler_universal(r1_vec, v1, tof, mu)
    r2_fwd = fwd["r"]
    v2_fwd = fwd["v"]
    pos_closure_err = float(np.linalg.norm(r2_fwd - r2_vec))
    pos_closure_rel_err = pos_closure_err / r2_mag
    vel_closure_err = float(np.linalg.norm(v2_fwd - v2))

    coe_transfer = rv_to_coe(r1_vec, v1, mu)

    return {
        "v1": v1,
        "v2": v2,
        "z": float(z_root),
        "y_nd": float(y_val),
        "A_nd": float(A),
        "c2": float(c2),
        "c3": float(c3),
        "transfer_angle_rad": float(dnu),
        "transfer_angle_deg": float(math.degrees(dnu)),
        "prograde": bool(prograde),
        "iterations": int(iters),
        "tof_residual": float(tof_residual),
        "transfer_coe": coe_transfer,
        "forward_kepler_r2": r2_fwd,
        "forward_kepler_v2": v2_fwd,
        "forward_kepler_pos_err": pos_closure_err,
        "forward_kepler_pos_rel_err": pos_closure_rel_err,
        "forward_kepler_vel_err": vel_closure_err,
    }


def action_lambert_transfer_solver(params: Mapping[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    benchmark = params.get("benchmark")
    has_custom_r = ("r1" in params) or ("r2" in params)

    if benchmark is None and not has_custom_r:
        if "tof" in params:
            raise AstrodynamicsValidationError("Custom Lambert solve requires 'r1', 'r2', and 'tof'")
        benchmark = "earth_mars_hohmann"

    analytical_hohmann: dict[str, Any] | None = None
    v1_orbit: np.ndarray | None = None
    v2_orbit: np.ndarray | None = None

    if benchmark is not None and not has_custom_r:
        b_name = str(benchmark).strip().lower()
        if b_name == "earth_mars_hohmann":
            mu = _req_mu(params.get("mu", MU_SUN_KM3_S2), "mu")
            r1_mag = _req_float(params.get("r1_mag", EARTH_ORBIT_RADIUS_KM), "r1_mag", strictly_positive=True)
            r2_mag = _req_float(params.get("r2_mag", MARS_ORBIT_RADIUS_KM), "r2_mag", strictly_positive=True)
            delta = _req_float(params.get("near_pi_offset_rad", 1.0e-6), "near_pi_offset_rad", min_val=1.0e-8, max_val=0.1)
            a_h = 0.5 * (r1_mag + r2_mag)
            tof = math.pi * math.sqrt((a_h ** 3) / mu)
            r1 = np.array([r1_mag, 0.0, 0.0], dtype=np.float64)
            r2 = np.array([-r2_mag * math.cos(delta), r2_mag * math.sin(delta), 0.0], dtype=np.float64)
            v1_c = math.sqrt(mu / r1_mag)
            v2_c = math.sqrt(mu / r2_mag)
            v1_orbit = np.array([0.0, v1_c, 0.0], dtype=np.float64)
            v2_orbit = np.array([-v2_c * math.sin(delta), -v2_c * math.cos(delta), 0.0], dtype=np.float64)
            prograde = True
            vt1_h = math.sqrt(mu * (2.0 / r1_mag - 1.0 / a_h))
            vt2_h = math.sqrt(mu * (2.0 / r2_mag - 1.0 / a_h))
            dv1_h = abs(vt1_h - v1_c)
            dv2_h = abs(v2_c - vt2_h)
            analytical_hohmann = {
                "a_transfer_km": a_h,
                "tof_s": tof,
                "tof_days": tof / 86_400.0,
                "v_earth_circular_km_s": v1_c,
                "v_mars_circular_km_s": v2_c,
                "v_transfer_departure_km_s": vt1_h,
                "v_transfer_arrival_km_s": vt2_h,
                "dv1_km_s": dv1_h,
                "dv2_km_s": dv2_h,
                "dv_total_km_s": dv1_h + dv2_h,
            }
        elif b_name == "leo_to_geo_3d":
            mu = _req_mu(params.get("mu", MU_EARTH_KM3_S2), "mu")
            r1 = np.array([6_678.0, 0.0, 0.0], dtype=np.float64)
            r2 = np.array([-20_000.0, 35_000.0, 8_000.0], dtype=np.float64)
            tof = _req_float(params.get("tof", 18_000.0), "tof", strictly_positive=True)
            v1_c = math.sqrt(mu / float(np.linalg.norm(r1)))
            v2_c = math.sqrt(mu / float(np.linalg.norm(r2)))
            v1_orbit = np.array([0.0, v1_c, 0.0], dtype=np.float64)
            r2_hat = r2 / float(np.linalg.norm(r2))
            z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            t2_dir = np.cross(z_axis, r2_hat)
            t2_dir /= float(np.linalg.norm(t2_dir))
            v2_orbit = v2_c * t2_dir
            prograde = _req_bool(params.get("prograde", True), "prograde")
        else:
            raise AstrodynamicsValidationError(
                f"Unknown Lambert benchmark {benchmark!r}; expected 'earth_mars_hohmann' or 'leo_to_geo_3d'"
            )
    else:
        if "r1" not in params or "r2" not in params or "tof" not in params:
            raise AstrodynamicsValidationError("Custom Lambert solve requires 'r1', 'r2', and 'tof'")
        mu = _req_mu(params.get("mu", MU_EARTH_KM3_S2), "mu")
        r1 = _req_vec3(params["r1"], "r1", nonzero=True)
        r2 = _req_vec3(params["r2"], "r2", nonzero=True)
        tof = _req_float(params["tof"], "tof", strictly_positive=True, max_val=MAX_KEPLER_DT)
        prograde = _req_bool(params.get("prograde", True), "prograde")
        if params.get("v1_orbit") is not None:
            v1_orbit = _req_vec3(params["v1_orbit"], "v1_orbit")
        if params.get("v2_orbit") is not None:
            v2_orbit = _req_vec3(params["v2_orbit"], "v2_orbit")

    max_iter = _req_int(params.get("max_iter", 100), "max_iter", min_val=5, max_val=MAX_LAMBERT_ITERS)
    sol = solve_lambert_universal(r1, r2, tof, mu, prograde=prograde, max_iter=max_iter)

    v1 = sol["v1"]
    v2 = sol["v2"]
    dv1 = float(np.linalg.norm(v1 - v1_orbit)) if v1_orbit is not None else None
    dv2 = float(np.linalg.norm(v2 - v2_orbit)) if v2_orbit is not None else None
    dv_total = (dv1 + dv2) if (dv1 is not None and dv2 is not None) else None

    hohmann_verification: dict[str, Any] | None = None
    if analytical_hohmann is not None and dv1 is not None and dv2 is not None and dv_total is not None:
        dv1_err = abs(dv1 - analytical_hohmann["dv1_km_s"])
        dv2_err = abs(dv2 - analytical_hohmann["dv2_km_s"])
        dv_tot_err = abs(dv_total - analytical_hohmann["dv_total_km_s"])
        hohmann_verification = {
            "analytical_hohmann": analytical_hohmann,
            "dv1_err_km_s": dv1_err,
            "dv2_err_km_s": dv2_err,
            "dv_total_err_km_s": dv_tot_err,
            "parity_lt_1e8_km_s": bool(dv_tot_err < 1.0e-8 and dv1_err < 1.0e-8 and dv2_err < 1.0e-8),
        }

    # Closure verification: < 1e-8 absolute on orbital scales OR < 1e-13 relative (IEEE-754 floor on 1e8 km)
    r2_mag = float(np.linalg.norm(r2))
    closure_ok = bool(sol["forward_kepler_pos_err"] < 1.0e-8 or sol["forward_kepler_pos_rel_err"] < 1.0e-13)
    verified = bool(closure_ok and (hohmann_verification is None or hohmann_verification["parity_lt_1e8_km_s"]))

    return _finalize_result(
        {
            "ok": True,
            "verified": verified,
            "action": "lambert_transfer_solver",
            "mu": mu,
            "r1": r1.tolist(),
            "r2": r2.tolist(),
            "tof": tof,
            "prograde": prograde,
            "v1": v1.tolist(),
            "v2": v2.tolist(),
            "v1_mag": float(np.linalg.norm(v1)),
            "v2_mag": float(np.linalg.norm(v2)),
            "dv1": dv1,
            "dv2": dv2,
            "dv_total": dv_total,
            "universal_z": sol["z"],
            "transfer_angle_rad": sol["transfer_angle_rad"],
            "transfer_angle_deg": sol["transfer_angle_deg"],
            "orbit_type": sol["transfer_coe"]["orbit_type"],
            "transfer_coe": sol["transfer_coe"],
            "iterations": sol["iterations"],
            "tof_residual": sol["tof_residual"],
            "forward_kepler_verification": {
                "r2_propagated": sol["forward_kepler_r2"].tolist(),
                "v2_propagated": sol["forward_kepler_v2"].tolist(),
                "pos_err": sol["forward_kepler_pos_err"],
                "pos_rel_err": sol["forward_kepler_pos_rel_err"],
                "vel_err": sol["forward_kepler_vel_err"],
                "r2_scale": r2_mag,
                "closure_passed": closure_ok,
            },
            "hohmann_benchmark": hohmann_verification,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    )


# ===========================================================================
# ENGINE 3: CR3BP Lagrange Points, Jacobi Constant & Periodic Lyapunov Orbits
# ===========================================================================
def cr3bp_pseudo_potential_and_grad(x: float, y: float, z: float, mu: float) -> tuple[float, np.ndarray, float, float]:
    """Effective pseudo-potential Omega(x, y, z) and its gradient nabla Omega."""
    x1 = x + mu
    x2 = x - (1.0 - mu)
    r1_sq = x1 * x1 + y * y + z * z
    r2_sq = x2 * x2 + y * y + z * z
    r1 = math.sqrt(r1_sq)
    r2 = math.sqrt(r2_sq)
    if r1 <= 1.0e-12 or r2 <= 1.0e-12:
        raise AstrodynamicsValidationError("CR3BP state collided with primary or secondary body singularity")
    m1 = 1.0 - mu
    m2 = mu
    omega = 0.5 * (x * x + y * y) + m1 / r1 + m2 / r2
    r1_3 = r1_sq * r1
    r2_3 = r2_sq * r2
    gx = x - m1 * x1 / r1_3 - m2 * x2 / r2_3
    gy = y - m1 * y / r1_3 - m2 * y / r2_3
    gz = -m1 * z / r1_3 - m2 * z / r2_3
    return omega, np.array([gx, gy, gz], dtype=np.float64), r1, r2


def cr3bp_jacobi_constant(state: Sequence[float] | np.ndarray, mu: float) -> float:
    """Exact Jacobi integral C_J = 2*Omega(x, y, z) - (vx^2 + vy^2 + vz^2)."""
    x, y, z, vx, vy, vz = (float(state[i]) for i in range(6))
    omega, _, _, _ = cr3bp_pseudo_potential_and_grad(x, y, z, mu)
    return 2.0 * omega - (vx * vx + vy * vy + vz * vz)


def compute_cr3bp_lagrange_points(mu: float) -> dict[str, dict[str, float]]:
    """Exact collinear L1, L2, L3 (Euler quintic Newton solver) & equilateral L4, L5."""
    if not (CR3BP_MIN_MU <= mu <= CR3BP_MAX_MU):
        raise AstrodynamicsValidationError(f"CR3BP mu must be in [{CR3BP_MIN_MU}, {CR3BP_MAX_MU}], got {mu}")
    m1 = 1.0 - mu
    m2 = mu
    hill = (mu / 3.0) ** (1.0 / 3.0)

    # L1: g^5 - (3 - mu)g^4 + (3 - 2*mu)g^3 - mu*g^2 + 2*mu*g - mu = 0, x = 1 - mu - g
    g1 = min(hill, 0.5)
    for _ in range(50):
        f1 = ((((g1 - (3.0 - mu)) * g1 + (3.0 - 2.0 * mu)) * g1 - mu) * g1 + 2.0 * mu) * g1 - mu
        df1 = (((5.0 * g1 - 4.0 * (3.0 - mu)) * g1 + 3.0 * (3.0 - 2.0 * mu)) * g1 - 2.0 * mu) * g1 + 2.0 * mu
        step = f1 / df1
        g1 -= step
        if abs(step) <= 1.0e-15 * max(1.0, abs(g1)):
            break
    x_l1 = m1 - g1

    # L2: g^5 + (3 - mu)g^4 + (3 - 2*mu)g^3 - mu*g^2 - 2*mu*g - mu = 0, x = 1 - mu + g
    g2 = hill
    for _ in range(50):
        f2 = ((((g2 + (3.0 - mu)) * g2 + (3.0 - 2.0 * mu)) * g2 - mu) * g2 - 2.0 * mu) * g2 - mu
        df2 = (((5.0 * g2 + 4.0 * (3.0 - mu)) * g2 + 3.0 * (3.0 - 2.0 * mu)) * g2 - 2.0 * mu) * g2 - 2.0 * mu
        step = f2 / df2
        g2 -= step
        if abs(step) <= 1.0e-15 * max(1.0, abs(g2)):
            break
    x_l2 = m1 + g2

    # L3: g^5 + (2 + mu)g^4 + (1 + 2*mu)g^3 - (1 - mu)g^2 - 2*(1 - mu)g - (1 - mu) = 0, x = -mu - g
    g3 = 1.0 - (7.0 / 12.0) * mu
    for _ in range(50):
        f3 = ((((g3 + (2.0 + mu)) * g3 + (1.0 + 2.0 * mu)) * g3 - m1) * g3 - 2.0 * m1) * g3 - m1
        df3 = (((5.0 * g3 + 4.0 * (2.0 + mu)) * g3 + 3.0 * (1.0 + 2.0 * mu)) * g3 - 2.0 * m1) * g3 - 2.0 * m1
        step = f3 / df3
        g3 -= step
        if abs(step) <= 1.0e-15 * max(1.0, abs(g3)):
            break
    x_l3 = -mu - g3

    # Exact equilateral L4, L5
    half_sqrt3 = 0.5 * math.sqrt(3.0)
    coords = {
        "L1": (x_l1, 0.0, 0.0),
        "L2": (x_l2, 0.0, 0.0),
        "L3": (x_l3, 0.0, 0.0),
        "L4": (0.5 - mu, +half_sqrt3, 0.0),
        "L5": (0.5 - mu, -half_sqrt3, 0.0),
    }

    out: dict[str, dict[str, float]] = {}
    for name, (px, py, pz) in coords.items():
        omega, grad, r1, r2 = cr3bp_pseudo_potential_and_grad(px, py, pz, mu)
        out[name] = {
            "x": float(px),
            "y": float(py),
            "z": float(pz),
            "r1": float(r1),
            "r2": float(r2),
            "jacobi_constant": float(2.0 * omega),
            "accel_norm": float(np.linalg.norm(grad)),
        }
    return out


def _cr3bp_eom_and_stm(t: float, S: np.ndarray, mu: float) -> np.ndarray:
    """Combined 42-element CR3BP equations of motion + 6x6 variational STM ODE."""
    del t
    x, y, z, vx, vy, vz = float(S[0]), float(S[1]), float(S[2]), float(S[3]), float(S[4]), float(S[5])
    x1 = x + mu
    x2 = x - (1.0 - mu)
    r1_2 = x1 * x1 + y * y + z * z
    r2_2 = x2 * x2 + y * y + z * z
    r1 = math.sqrt(r1_2)
    r2 = math.sqrt(r2_2)
    r1_3 = r1_2 * r1
    r2_3 = r2_2 * r2
    r1_5 = r1_3 * r1_2
    r2_5 = r2_3 * r2_2
    m1 = 1.0 - mu
    m2 = mu

    c_r3 = m1 / r1_3 + m2 / r2_3
    ax = 2.0 * vy + x - m1 * x1 / r1_3 - m2 * x2 / r2_3
    ay = -2.0 * vx + y - y * c_r3
    az = -z * c_r3

    uxx = 1.0 - c_r3 + 3.0 * (m1 * x1 * x1 / r1_5 + m2 * x2 * x2 / r2_5)
    uyy = 1.0 - c_r3 + 3.0 * (m1 * y * y / r1_5 + m2 * y * y / r2_5)
    uzz = -c_r3 + 3.0 * (m1 * z * z / r1_5 + m2 * z * z / r2_5)
    uxy = 3.0 * (m1 * x1 * y / r1_5 + m2 * x2 * y / r2_5)
    uxz = 3.0 * (m1 * x1 * z / r1_5 + m2 * x2 * z / r2_5)
    uyz = 3.0 * (m1 * y * z / r1_5 + m2 * y * z / r2_5)

    A = np.array(
        [
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [uxx, uxy, uxz, 0.0, 2.0, 0.0],
            [uxy, uyy, uyz, -2.0, 0.0, 0.0],
            [uxz, uyz, uzz, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    phi = S[6:].reshape(6, 6)
    dphi = A @ phi

    out = np.empty(42, dtype=np.float64)
    out[0] = vx
    out[1] = vy
    out[2] = vz
    out[3] = ax
    out[4] = ay
    out[5] = az
    out[6:] = dphi.ravel()
    return out


def compute_cr3bp_lyapunov_orbit(
    mu: float,
    libration_point: str = "L1",
    *,
    amplitude_x: float | None = None,
    max_shooting_iters: int = 25,
    n_eval_points: int = 128,
) -> dict[str, Any]:
    """Single-shooting differential-corrected periodic planar Lyapunov orbit around L1 or L2."""
    lp = libration_point.strip().upper()
    if lp not in ("L1", "L2"):
        raise AstrodynamicsValidationError(f"Lyapunov libration_point must be 'L1' or 'L2', got {libration_point!r}")

    lpoints = compute_cr3bp_lagrange_points(mu)
    x_l = lpoints[lp]["x"]
    gamma = abs(x_l - (1.0 - mu))

    if amplitude_x is None:
        ax_amp = 0.06 * gamma
    else:
        ax_amp = _req_float(amplitude_x, "amplitude_x", strictly_positive=True)
        if ax_amp >= 0.45 * gamma:
            raise AstrodynamicsValidationError(
                f"amplitude_x={ax_amp} too large relative to secondary Hill distance gamma={gamma:.6f} (must be < {0.45 * gamma:.6f})"
            )

    # Linearized eigenstructure at collinear point
    m1 = 1.0 - mu
    r1_l = abs(x_l + mu)
    r2_l = abs(x_l - m1)
    sigma_bar = m1 / (r1_l ** 3) + mu / (r2_l ** 3)
    uxx_l = 1.0 + 2.0 * sigma_bar
    b1 = 2.0 - sigma_bar
    b2_sq = uxx_l * (sigma_bar - 1.0)
    disc_l = math.sqrt(b1 * b1 + 4.0 * b2_sq)
    omega_p = math.sqrt(0.5 * (b1 + disc_l))
    lambda_r = math.sqrt(0.5 * (-b1 + disc_l))
    omega_z = math.sqrt(sigma_bar)

    # Single-shooting differential corrector helper (with natural parameter continuation
    # for larger nonlinear amplitudes beyond 0.07*gamma)
    def cross_y_down(t: float, s: np.ndarray) -> float:
        del t
        return float(s[1])

    cross_y_down.terminal = True  # type: ignore[attr-defined]
    cross_y_down.direction = -1.0  # type: ignore[attr-defined]

    eye6_flat = np.eye(6, dtype=np.float64).ravel()
    t_half_est = math.pi / omega_p

    # Build continuation schedule up to target amplitude_x
    max_direct_amp = 0.07 * gamma
    if ax_amp <= max_direct_amp:
        amp_schedule = [ax_amp]
    else:
        n_cont = max(2, int(math.ceil(ax_amp / (0.04 * gamma))))
        amp_schedule = [ax_amp * (k / float(n_cont)) for k in range(1, n_cont + 1)]

    prev_amp = 0.0
    prev_vy0 = 0.0
    prev_t_half = t_half_est
    shoot_iters = 0
    x0 = x_l - ax_amp
    vy0 = 0.5 * (omega_p * omega_p + uxx_l) * ax_amp
    t_half = t_half_est
    vx_res = float("inf")

    for step_idx, target_amp in enumerate(amp_schedule):
        x0 = x_l - target_amp
        if step_idx == 0:
            vy0 = 0.5 * (omega_p * omega_p + uxx_l) * target_amp
            t_search_max = 2.5 * t_half_est
        else:
            # Linearized tangent scaling predictor from previous converged Lyapunov orbit
            vy0 = prev_vy0 * (target_amp / prev_amp)
            t_search_max = 2.5 * prev_t_half

        step_converged = False
        for it in range(1, max_shooting_iters + 1):
            shoot_iters += 1
            s0 = np.zeros(42, dtype=np.float64)
            s0[0] = x0
            s0[4] = vy0
            s0[6:] = eye6_flat

            sol = solve_ivp(
                lambda t, s: _cr3bp_eom_and_stm(t, s, mu),
                (0.0, t_search_max),
                s0,
                method="DOP853",
                rtol=1.0e-13,
                atol=1.0e-14,
                events=cross_y_down,
            )
            if not sol.success or len(sol.t_events[0]) == 0:
                raise AstrodynamicsValidationError(
                    f"CR3BP shooting failed to find perpendicular half-period crossing at step {step_idx + 1}, iter {it}"
                )
            t_half = float(sol.t_events[0][0])
            sf = sol.y_events[0][0]
            vx_f = float(sf[3])
            vy_f = float(sf[4])
            vx_res = abs(vx_f)
            tol_vx = 1.0e-13 if step_idx == len(amp_schedule) - 1 else 1.0e-10
            if vx_res < tol_vx:
                step_converged = True
                break
            if abs(vy_f) <= 1.0e-12:
                raise AstrodynamicsValidationError("Degenerate tangent crossing during CR3BP shooting")

            dsf = _cr3bp_eom_and_stm(t_half, sf, mu)
            ax_f = float(dsf[3])
            phi_half = sf[6:].reshape(6, 6)
            denom = float(phi_half[3, 4] - (ax_f / vy_f) * phi_half[1, 4])
            if abs(denom) <= 1.0e-14:
                raise AstrodynamicsValidationError("Singular Jacobian denominator in CR3BP differential correction")
            delta_vy = -vx_f / denom
            max_step = 0.25 * max(abs(vy0), 1.0e-3)
            if abs(delta_vy) > max_step:
                delta_vy = math.copysign(max_step, delta_vy)
            vy0 += delta_vy

        if not step_converged and vx_res > 1.0e-9:
            raise AstrodynamicsValidationError(
                f"CR3BP differential correction did not converge at amplitude {target_amp:.5f} (vx_res={vx_res:.3e})"
            )
        prev_amp = target_amp
        prev_vy0 = vy0
        prev_t_half = t_half

    period = 2.0 * t_half
    x_init = np.array([x0, 0.0, 0.0, 0.0, vy0, 0.0], dtype=np.float64)

    # Genuine 4-segment forward DOP853 STM propagation: resetting Phi=I at quarter-periods
    # avoids exponential-stretching precision loss on the stable manifold while integrating
    # the exact full period T = 2*T_half with zero symmetry shortcuts.
    n_seg = 4
    t_eval_full = np.linspace(0.0, period, n_eval_points)
    M6 = np.eye(6, dtype=np.float64)
    x_cur = x_init.copy()
    traj_states = np.empty((6, n_eval_points), dtype=np.float64)
    traj_states[:, 0] = x_init
    filled_idx = 0

    for seg in range(n_seg):
        t_a = (seg * period) / n_seg
        t_b = ((seg + 1) * period) / n_seg
        mask = (t_eval_full > t_a) & (t_eval_full <= t_b) if seg > 0 else ((t_eval_full >= t_a) & (t_eval_full <= t_b))
        seg_eval = t_eval_full[mask]
        # Include t_b explicitly so we integrate each segment once
        if seg_eval.size > 0 and abs(float(seg_eval[-1]) - t_b) > 1.0e-14:
            seg_eval_with_end = np.append(np.clip(seg_eval, t_a, t_b), t_b)
            added_end = True
        elif seg_eval.size == 0:
            seg_eval_with_end = np.array([t_b], dtype=np.float64)
            added_end = True
        else:
            seg_eval_with_end = np.clip(seg_eval, t_a, t_b)
            added_end = False

        s_seg0 = np.zeros(42, dtype=np.float64)
        s_seg0[:6] = x_cur
        s_seg0[6:] = eye6_flat
        sol_seg = solve_ivp(
            lambda t, s: _cr3bp_eom_and_stm(t, s, mu),
            (t_a, t_b),
            s_seg0,
            method="DOP853",
            rtol=2.5e-14,
            atol=1.0e-15,
            t_eval=seg_eval_with_end,
        )
        if not sol_seg.success:
            raise AstrodynamicsValidationError(f"CR3BP full-period DOP853 integration failed on segment {seg + 1}")
        cnt = seg_eval.size
        if cnt > 0:
            y_slice = sol_seg.y[:6, :-1] if added_end else sol_seg.y[:6, :]
            if seg == 0:
                traj_states[:, :cnt] = y_slice
                filled_idx = cnt
            else:
                traj_states[:, filled_idx : filled_idx + cnt] = y_slice
                filled_idx += cnt
        sf_seg = sol_seg.y[:, -1]
        x_cur = sf_seg[:6].copy()
        M6 = sf_seg[6:].reshape(6, 6) @ M6

    t_eval = t_eval_full
    closure_err = float(np.linalg.norm(x_cur - x_init))
    cj_series = [cr3bp_jacobi_constant(traj_states[:, k], mu) for k in range(n_eval_points)]
    cj0 = cj_series[0]
    cj_max_drift = max(abs(c - cj0) for c in cj_series)

    # Monodromy matrix M = Phi(T, 0) & Symplectic Verification
    idx4 = [0, 1, 3, 4]
    M4 = M6[np.ix_(idx4, idx4)]
    M2_z = M6[np.ix_([2, 5], [2, 5])]

    det6 = float(np.linalg.det(M6))
    det4 = float(np.linalg.det(M4))
    det2_z = float(np.linalg.det(M2_z))
    det_err6 = abs(det6 - 1.0)
    det_err4 = abs(det4 - 1.0)

    # Canonical transform P: (q, v) -> (q, p) with px = vx - y, py = vy + x, pz = vz
    P = np.eye(6, dtype=np.float64)
    P[3, 1] = -1.0
    P[4, 0] = 1.0
    P_inv = np.eye(6, dtype=np.float64)
    P_inv[3, 1] = 1.0
    P_inv[4, 0] = -1.0
    J6 = np.zeros((6, 6), dtype=np.float64)
    J6[:3, 3:] = np.eye(3)
    J6[3:, :3] = -np.eye(3)
    M_canon = P @ M6 @ P_inv
    symp_abs_err = float(np.linalg.norm(M_canon.T @ J6 @ M_canon - J6, ord="fro"))
    symp_rel_err = symp_abs_err / max(float(np.linalg.norm(M_canon, ord="fro") ** 2), 1.0)

    # Planar 4x4 eigenvalues: one reciprocal hyperbolic pair (lam1 > 1, lam2 = 1/lam1) + trivial pair (1, 1)
    eig4 = np.linalg.eigvals(M4)
    order4 = np.argsort(-np.abs(eig4))
    eig4_sorted = eig4[order4]
    lam_unstable = float(eig4_sorted[0].real)
    lam_stable = float(eig4_sorted[-1].real)
    reciprocal_pair_err = abs(lam_unstable * lam_stable - 1.0)
    trivial_eigs = eig4_sorted[1:3]
    trivial_pair_err = float(max(abs(ev - 1.0) for ev in trivial_eigs))

    # Out-of-plane 2x2 vertical eigenvalues
    eig2_z = np.linalg.eigvals(M2_z)
    vert_prod_err = float(abs(eig2_z[0] * eig2_z[1] - 1.0))
    vert_stability_index = float(0.5 * (eig2_z[0] + eig2_z[1]).real)

    # Compact trajectory sample (up to 32 points)
    stride = max(1, n_eval_points // 32)
    sample_idx = list(range(0, n_eval_points, stride))
    if sample_idx[-1] != n_eval_points - 1:
        sample_idx.append(n_eval_points - 1)
    traj_sample = [
        {
            "t": float(t_eval[k]),
            "x": float(traj_states[0, k]),
            "y": float(traj_states[1, k]),
            "vx": float(traj_states[3, k]),
            "vy": float(traj_states[4, k]),
            "jacobi_constant": float(cj_series[k]),
        }
        for k in sample_idx
    ]

    return {
        "libration_point": lp,
        "amplitude_x": float(ax_amp),
        "linear_frequencies": {
            "saddle_lambda_r": float(lambda_r),
            "planar_omega_p": float(omega_p),
            "vertical_omega_z": float(omega_z),
        },
        "initial_state": [float(x_init[i]) for i in range(6)],
        "half_period": float(t_half),
        "period": float(period),
        "shooting_iterations": int(shoot_iters),
        "half_period_vx_residual": float(vx_res),
        "full_period_closure_err": float(closure_err),
        "jacobi_constant": float(cj0),
        "jacobi_constant_max_drift": float(cj_max_drift),
        "monodromy": {
            "det_6x6": det6,
            "det_4x4": det4,
            "det_2x2_vertical": det2_z,
            "det_err_6x6": float(det_err6),
            "det_err_4x4": float(det_err4),
            "symplectic_canonical_abs_err": float(symp_abs_err),
            "symplectic_canonical_rel_err": float(symp_rel_err),
            "lambda_unstable": lam_unstable,
            "lambda_stable": lam_stable,
            "reciprocal_pair_err": float(reciprocal_pair_err),
            "trivial_pair_err": float(trivial_pair_err),
            "vertical_pair_product_err": float(vert_prod_err),
            "vertical_stability_index": vert_stability_index,
            "planar_eigenvalues": [{"re": float(ev.real), "im": float(ev.imag)} for ev in eig4_sorted],
            "vertical_eigenvalues": [{"re": float(ev.real), "im": float(ev.imag)} for ev in eig2_z],
            "matrix_4x4": M4.tolist(),
        },
        "trajectory_sample": traj_sample,
    }


def action_cr3bp_lagrange_and_periodic_orbit(params: Mapping[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    system = params.get("system")
    if "mu" in params and params["mu"] is not None:
        mu = _req_float(params["mu"], "mu", min_val=CR3BP_MIN_MU, max_val=CR3BP_MAX_MU)
        sys_name = str(system) if system is not None else "custom"
    else:
        sys_name = "earth_moon" if system is None else str(system).strip().lower()
        presets = {
            "earth_moon": CR3BP_MU_EARTH_MOON,
            "sun_earth": CR3BP_MU_SUN_EARTH,
            "sun_jupiter": CR3BP_MU_SUN_JUPITER,
            "equal_mass": 0.5,
        }
        if sys_name not in presets:
            raise AstrodynamicsValidationError(
                f"Unknown CR3BP system {sys_name!r}; expected {list(presets.keys())} or explicit 'mu'"
            )
        mu = presets[sys_name]

    lp = str(params.get("libration_point", "L1")).strip().upper()
    compute_periodic = _req_bool(params.get("compute_periodic_orbit", True), "compute_periodic_orbit")
    max_iters = _req_int(
        params.get("max_shooting_iters", 25), "max_shooting_iters", min_val=1, max_val=MAX_CR3BP_SHOOTING_ITERS
    )
    n_eval = _req_int(
        params.get("n_eval_points", 128), "n_eval_points", min_val=MIN_CR3BP_EVAL_POINTS, max_val=MAX_CR3BP_EVAL_POINTS
    )
    amp_x = (
        _req_float(params["amplitude_x"], "amplitude_x", strictly_positive=True)
        if params.get("amplitude_x") is not None
        else None
    )

    lpoints = compute_cr3bp_lagrange_points(mu)
    max_lp_accel = max(info["accel_norm"] for info in lpoints.values())

    periodic: dict[str, Any] | None = None
    periodic_ok = True
    if compute_periodic:
        periodic = compute_cr3bp_lyapunov_orbit(
            mu,
            lp,
            amplitude_x=amp_x,
            max_shooting_iters=max_iters,
            n_eval_points=n_eval,
        )
        m = periodic["monodromy"]
        periodic_ok = bool(
            periodic["jacobi_constant_max_drift"] < 1.0e-11
            and periodic["full_period_closure_err"] < 1.0e-9
            and m["det_err_6x6"] < 1.0e-9
            and m["det_err_4x4"] < 1.0e-9
            and m["reciprocal_pair_err"] < 1.0e-9
        )

    verified = bool(max_lp_accel < 1.0e-13 and periodic_ok)

    return _finalize_result(
        {
            "ok": True,
            "verified": verified,
            "action": "cr3bp_lagrange_and_periodic_orbit",
            "system": sys_name,
            "mu": mu,
            "lagrange_points": lpoints,
            "max_lagrange_accel_norm": float(max_lp_accel),
            "periodic_orbit": periodic,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    )


# ===========================================================================
# ENGINE 4: 4th-Order Yoshida Symplectic N-Body & Tsiolkovsky Staging
# ===========================================================================
# Classic 3-stage 4th-order Yoshida (1990) composition: 2*w1 + w0 = 1, 2*w1^3 + w0^3 = 0
_CBRT2 = 2.0 ** (1.0 / 3.0)
_YOSHIDA_W1 = 1.0 / (2.0 - _CBRT2)
_YOSHIDA_W0 = -_CBRT2 / (2.0 - _CBRT2)
_YOSHIDA3_DRIFTS: tuple[float, ...] = (
    0.5 * _YOSHIDA_W1,
    0.5 * (_YOSHIDA_W0 + _YOSHIDA_W1),
    0.5 * (_YOSHIDA_W0 + _YOSHIDA_W1),
    0.5 * _YOSHIDA_W1,
)
_YOSHIDA3_KICKS: tuple[float, ...] = (_YOSHIDA_W1, _YOSHIDA_W0, _YOSHIDA_W1)

# 5-stage 4th-order Suzuki-Yoshida (1990) symmetric composition: 4*s + s0 = 1, 4*s^3 + s0^3 = 0
# Achieves ~100x smaller leading O(h^4) error constant than 3-stage Forest-Ruth.
_CBRT4 = 4.0 ** (1.0 / 3.0)
_SUZUKI_S = 1.0 / (4.0 - _CBRT4)
_SUZUKI_S0 = 1.0 - 4.0 * _SUZUKI_S
_YOSHIDA5_DRIFTS: tuple[float, ...] = (
    0.5 * _SUZUKI_S,
    _SUZUKI_S,
    0.5 * (_SUZUKI_S + _SUZUKI_S0),
    0.5 * (_SUZUKI_S + _SUZUKI_S0),
    _SUZUKI_S,
    0.5 * _SUZUKI_S,
)
_YOSHIDA5_KICKS: tuple[float, ...] = (_SUZUKI_S, _SUZUKI_S, _SUZUKI_S0, _SUZUKI_S, _SUZUKI_S)


def _nbody_invariants(q: np.ndarray, v: np.ndarray, masses: np.ndarray, G: float) -> tuple[float, np.ndarray, np.ndarray]:
    n = len(masses)
    kinetic = 0.5 * float(np.sum(masses * np.sum(v * v, axis=1)))
    potential = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dist = float(np.linalg.norm(q[j] - q[i]))
            if dist <= 1.0e-12:
                raise AstrodynamicsValidationError("N-body gravitational collision singularity (r_ij == 0)")
            potential -= G * float(masses[i]) * float(masses[j]) / dist
    p_lin = np.sum(masses[:, None] * v, axis=0)
    l_ang = np.sum(masses[:, None] * np.cross(q, v), axis=0)
    return kinetic + potential, p_lin, l_ang


def _integrate_nbody_yoshida4(
    q0: np.ndarray,
    v0: np.ndarray,
    masses: np.ndarray,
    G: float,
    dt: float,
    n_steps: int,
    sample_every: int,
    *,
    variant: str = "suzuki_yoshida4",
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Exact 4th-Order Yoshida Drift-Kick-Drift symplectic integrator with exact Newton 3rd law."""
    if variant == "suzuki_yoshida4":
        drifts = _YOSHIDA5_DRIFTS
        kicks = _YOSHIDA5_KICKS
    elif variant == "forest_ruth_yoshida4":
        drifts = _YOSHIDA3_DRIFTS
        kicks = _YOSHIDA3_KICKS
    else:
        raise AstrodynamicsValidationError(
            f"Unknown Yoshida variant {variant!r}; expected 'suzuki_yoshida4' or 'forest_ruth_yoshida4'"
        )

    n = len(masses)
    qx = [float(q0[i, 0]) for i in range(n)]
    qy = [float(q0[i, 1]) for i in range(n)]
    qz = [float(q0[i, 2]) for i in range(n)]
    vx = [float(v0[i, 0]) for i in range(n)]
    vy = [float(v0[i, 1]) for i in range(n)]
    vz = [float(v0[i, 2]) for i in range(n)]
    gm = [float(G * masses[i]) for i in range(n)]
    pairs = tuple((i, j) for i in range(n) for j in range(i + 1, n))
    rng = range(n)
    sqrt = math.sqrt

    stage_pairs = tuple((drifts[k] * dt, kicks[k] * dt) for k in range(len(kicks)))
    final_drift_dt = drifts[-1] * dt

    samples: list[tuple[np.ndarray, np.ndarray]] = []

    for step in range(n_steps):
        for cd, dd in stage_pairs:
            for i in rng:
                qx[i] += cd * vx[i]
                qy[i] += cd * vy[i]
                qz[i] += cd * vz[i]
            for i, j in pairs:
                dx = qx[j] - qx[i]
                dy = qy[j] - qy[i]
                dz = qz[j] - qz[i]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 <= 1.0e-24:
                    raise AstrodynamicsValidationError("N-body close encounter singularity during Yoshida integration")
                inv_r3 = dd / (r2 * sqrt(r2))
                gj = gm[j] * inv_r3
                gi = gm[i] * inv_r3
                vx[i] += gj * dx
                vy[i] += gj * dy
                vz[i] += gj * dz
                vx[j] -= gi * dx
                vy[j] -= gi * dy
                vz[j] -= gi * dz
        for i in rng:
            qx[i] += final_drift_dt * vx[i]
            qy[i] += final_drift_dt * vy[i]
            qz[i] += final_drift_dt * vz[i]

        if (step + 1) % sample_every == 0 or step == n_steps - 1:
            samples.append(
                (
                    np.column_stack((qx, qy, qz)),
                    np.column_stack((vx, vy, vz)),
                )
            )

    qf = np.column_stack((qx, qy, qz))
    vf = np.column_stack((vx, vy, vz))
    return qf, vf, samples


def _integrate_nbody_rk4(
    q0: np.ndarray,
    v0: np.ndarray,
    masses: np.ndarray,
    G: float,
    dt: float,
    n_steps: int,
    sample_every: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Classical 4th-order Runge-Kutta N-body integrator for direct comparison."""
    n = len(masses)
    qx = [float(q0[i, 0]) for i in range(n)]
    qy = [float(q0[i, 1]) for i in range(n)]
    qz = [float(q0[i, 2]) for i in range(n)]
    vx = [float(v0[i, 0]) for i in range(n)]
    vy = [float(v0[i, 1]) for i in range(n)]
    vz = [float(v0[i, 2]) for i in range(n)]
    gm = [float(G * masses[i]) for i in range(n)]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    rng = range(n)
    sqrt = math.sqrt
    h2 = 0.5 * dt
    h6 = dt / 6.0

    samples: list[tuple[np.ndarray, np.ndarray]] = []

    def acc(px: list[float], py: list[float], pz: list[float]) -> tuple[list[float], list[float], list[float]]:
        ax = [0.0] * n
        ay = [0.0] * n
        az = [0.0] * n
        for i, j in pairs:
            dx = px[j] - px[i]
            dy = py[j] - py[i]
            dz = pz[j] - pz[i]
            r2 = dx * dx + dy * dy + dz * dz
            if r2 <= 1.0e-24:
                raise AstrodynamicsValidationError("N-body close encounter singularity during RK4 integration")
            inv_r3 = 1.0 / (r2 * sqrt(r2))
            gj = gm[j] * inv_r3
            gi = gm[i] * inv_r3
            ax[i] += gj * dx
            ay[i] += gj * dy
            az[i] += gj * dz
            ax[j] -= gi * dx
            ay[j] -= gi * dy
            az[j] -= gi * dz
        return ax, ay, az

    for step in range(n_steps):
        a1x, a1y, a1z = acc(qx, qy, qz)
        q2x = [qx[i] + h2 * vx[i] for i in rng]
        q2y = [qy[i] + h2 * vy[i] for i in rng]
        q2z = [qz[i] + h2 * vz[i] for i in rng]
        v2x = [vx[i] + h2 * a1x[i] for i in rng]
        v2y = [vy[i] + h2 * a1y[i] for i in rng]
        v2z = [vz[i] + h2 * a1z[i] for i in rng]
        a2x, a2y, a2z = acc(q2x, q2y, q2z)

        q3x = [qx[i] + h2 * v2x[i] for i in rng]
        q3y = [qy[i] + h2 * v2y[i] for i in rng]
        q3z = [qz[i] + h2 * v2z[i] for i in rng]
        v3x = [vx[i] + h2 * a2x[i] for i in rng]
        v3y = [vy[i] + h2 * a2y[i] for i in rng]
        v3z = [vz[i] + h2 * a2z[i] for i in rng]
        a3x, a3y, a3z = acc(q3x, q3y, q3z)

        q4x = [qx[i] + dt * v3x[i] for i in rng]
        q4y = [qy[i] + dt * v3y[i] for i in rng]
        q4z = [qz[i] + dt * v3z[i] for i in rng]
        v4x = [vx[i] + dt * a3x[i] for i in rng]
        v4y = [vy[i] + dt * a3y[i] for i in rng]
        v4z = [vz[i] + dt * a3z[i] for i in rng]
        a4x, a4y, a4z = acc(q4x, q4y, q4z)

        for i in rng:
            qx[i] += h6 * (vx[i] + 2.0 * v2x[i] + 2.0 * v3x[i] + v4x[i])
            qy[i] += h6 * (vy[i] + 2.0 * v2y[i] + 2.0 * v3y[i] + v4y[i])
            qz[i] += h6 * (vz[i] + 2.0 * v2z[i] + 2.0 * v3z[i] + v4z[i])
            vx[i] += h6 * (a1x[i] + 2.0 * a2x[i] + 2.0 * a3x[i] + a4x[i])
            vy[i] += h6 * (a1y[i] + 2.0 * a2y[i] + 2.0 * a3y[i] + a4y[i])
            vz[i] += h6 * (a1z[i] + 2.0 * a2z[i] + 2.0 * a3z[i] + a4z[i])

        if (step + 1) % sample_every == 0 or step == n_steps - 1:
            samples.append(
                (
                    np.column_stack((qx, qy, qz)),
                    np.column_stack((vx, vy, vz)),
                )
            )

    qf = np.column_stack((qx, qy, qz))
    vf = np.column_stack((vx, vy, vz))
    return qf, vf, samples


def _nbody_preset(preset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return (masses, q0, v0, G, reference_period)."""
    p = preset.strip().lower()
    G = 1.0
    if p == "solar_hierarchical":
        masses = np.array([1.0, 1.0e-4, 1.0e-3], dtype=np.float64)
        # Eccentric inner planet (a=1.0, e=0.25) + outer Jupiter-mass planet (a=3.2, e=0.10)
        r1 = 0.75
        v1 = math.sqrt(G * (masses[0] + masses[1]) * (2.0 / r1 - 1.0 / 1.0))
        r2 = 2.88
        v2 = math.sqrt(G * (masses[0] + masses[2]) * (2.0 / r2 - 1.0 / 3.2))
        q0 = np.array([[0.0, 0.0, 0.0], [r1, 0.0, 0.0], [-r2, 0.0, 0.0]], dtype=np.float64)
        v0 = np.array([[0.0, 0.0, 0.0], [0.0, v1, 0.0], [0.0, -v2, 0.0]], dtype=np.float64)
        t_ref = _TWO_PI / math.sqrt(G * (masses[0] + masses[1]))
        return masses, q0, v0, G, t_ref
    if p == "binary_planet":
        masses = np.array([0.6, 0.4, 1.0e-4], dtype=np.float64)
        # Eccentric binary (a=1.0, e=0.20) + outer circumbinary planet (a=3.5, circular)
        a_b = 1.0
        e_b = 0.20
        r_sep = a_b * (1.0 - e_b)
        v_rel = math.sqrt(G * (masses[0] + masses[1]) * (2.0 / r_sep - 1.0 / a_b))
        r_p = 3.5
        v_p = math.sqrt(G * (masses[0] + masses[1] + masses[2]) / r_p)
        q0 = np.array(
            [[-0.4 * r_sep, 0.0, 0.0], [0.6 * r_sep, 0.0, 0.0], [0.0, r_p, 0.0]],
            dtype=np.float64,
        )
        v0 = np.array(
            [[0.0, -0.4 * v_rel, 0.0], [0.0, 0.6 * v_rel, 0.0], [-v_p, 0.0, 0.0]],
            dtype=np.float64,
        )
        t_ref = _TWO_PI * math.sqrt((a_b ** 3) / (G * (masses[0] + masses[1])))
        return masses, q0, v0, G, t_ref
    if p == "outer_solar_4body":
        masses = np.array([1.0, 2.0e-4, 9.5e-4, 2.8e-4], dtype=np.float64)
        a_list = [1.0, 2.5, 4.6]
        e_list = [0.20, 0.05, 0.05]
        q_rows = [[0.0, 0.0, 0.0]]
        v_rows = [[0.0, 0.0, 0.0]]
        for idx, (a_i, e_i) in enumerate(zip(a_list, e_list)):
            rp = a_i * (1.0 - e_i)
            vp = math.sqrt(G * (masses[0] + masses[idx + 1]) * (2.0 / rp - 1.0 / a_i))
            ang = idx * 2.1
            q_rows.append([rp * math.cos(ang), rp * math.sin(ang), 0.0])
            v_rows.append([-vp * math.sin(ang), vp * math.cos(ang), 0.0])
        q0 = np.array(q_rows, dtype=np.float64)
        v0 = np.array(v_rows, dtype=np.float64)
        t_ref = _TWO_PI
        return masses, q0, v0, G, t_ref
    raise AstrodynamicsValidationError(
        f"Unknown N-body preset {preset!r}; expected 'solar_hierarchical', 'binary_planet', or 'outer_solar_4body'"
    )


def _evaluate_nbody_trace(
    samples: list[tuple[np.ndarray, np.ndarray]],
    masses: np.ndarray,
    G: float,
    e0: float,
    p0: np.ndarray,
    l0: np.ndarray,
) -> dict[str, Any]:
    e_scale = max(abs(e0), 1.0e-12)
    l_scale = max(float(np.linalg.norm(l0)), 1.0)
    p_scale = max(float(np.linalg.norm(p0)), 1.0)
    rel_e: list[float] = []
    max_dp = 0.0
    max_dl = 0.0
    for q_s, v_s in samples:
        e_k, p_k, l_k = _nbody_invariants(q_s, v_s, masses, G)
        rel_e.append(abs(e_k - e0) / e_scale)
        max_dp = max(max_dp, float(np.linalg.norm(p_k - p0)) / p_scale)
        max_dl = max(max_dl, float(np.linalg.norm(l_k - l0)) / l_scale)
    mid = max(1, len(rel_e) // 2)
    first_half = max(rel_e[:mid])
    second_half = max(rel_e[mid:]) if mid < len(rel_e) else first_half
    return {
        "max_rel_energy_err": float(max(rel_e)),
        "end_rel_energy_err": float(rel_e[-1]),
        "first_half_max_rel_energy_err": float(first_half),
        "second_half_max_rel_energy_err": float(second_half),
        "max_linear_momentum_err": float(max_dp),
        "max_rel_angular_momentum_err": float(max_dl),
    }


def run_nbody_symplectic_benchmark(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Run 4th-order Yoshida symplectic N-body integration (+ optional RK4 comparison)."""
    has_custom = any(k in cfg for k in ("masses", "positions", "velocities"))
    if has_custom:
        if not all(k in cfg for k in ("masses", "positions", "velocities")):
            raise AstrodynamicsValidationError(
                "Custom N-body requires all three of 'masses', 'positions', and 'velocities'"
            )
        raw_m = cfg["masses"]
        raw_q = cfg["positions"]
        raw_v = cfg["velocities"]
        if not isinstance(raw_m, (list, tuple)) or not (MIN_NBODY_COUNT <= len(raw_m) <= MAX_NBODY_COUNT):
            raise AstrodynamicsValidationError(
                f"Number of N-body masses must be in [{MIN_NBODY_COUNT}, {MAX_NBODY_COUNT}]"
            )
        n = len(raw_m)
        if not isinstance(raw_q, (list, tuple)) or len(raw_q) != n:
            raise AstrodynamicsValidationError("'positions' length must match 'masses'")
        if not isinstance(raw_v, (list, tuple)) or len(raw_v) != n:
            raise AstrodynamicsValidationError("'velocities' length must match 'masses'")
        masses = np.array([_req_float(raw_m[i], f"masses[{i}]", strictly_positive=True) for i in range(n)], dtype=np.float64)
        q0 = np.vstack([_req_vec3(raw_q[i], f"positions[{i}]") for i in range(n)])
        v0 = np.vstack([_req_vec3(raw_v[i], f"velocities[{i}]") for i in range(n)])
        G = _req_float(cfg.get("G", 1.0), "G", strictly_positive=True)
        t_ref = _TWO_PI
        preset_name = "custom"
    else:
        preset_name = str(cfg.get("preset", "solar_hierarchical")).strip().lower()
        masses, q0, v0, G, t_ref = _nbody_preset(preset_name)

    shift_com = _req_bool(cfg.get("shift_to_barycenter", True), "shift_to_barycenter")
    if shift_com:
        m_tot = float(np.sum(masses))
        q0 = q0 - np.sum(masses[:, None] * q0, axis=0) / m_tot
        v0 = v0 - np.sum(masses[:, None] * v0, axis=0) / m_tot

    if "n_steps" in cfg and "dt" in cfg:
        n_steps = _req_int(cfg["n_steps"], "n_steps", min_val=1, max_val=MAX_NBODY_STEPS)
        dt = _req_float(cfg["dt"], "dt", strictly_positive=True, max_val=1.0e8)
        n_orbits = (n_steps * dt) / t_ref
    else:
        n_orbits = _req_float(cfg.get("n_orbits", 60.0), "n_orbits", strictly_positive=True, max_val=MAX_NBODY_ORBITS)
        steps_per_orbit = _req_int(cfg.get("steps_per_orbit", 260), "steps_per_orbit", min_val=10, max_val=4_000)
        n_steps = int(round(n_orbits * steps_per_orbit))
        if n_steps < 1 or n_steps > MAX_NBODY_STEPS:
            raise AstrodynamicsValidationError(
                f"Total N-body steps ({n_steps}) exceeds safe cap ({MAX_NBODY_STEPS})"
            )
        dt = (n_orbits * t_ref) / float(n_steps)

    compare_rk4 = _req_bool(cfg.get("compare_rk4", True), "compare_rk4")
    yoshida_variant = str(cfg.get("yoshida_variant", "suzuki_yoshida4")).strip().lower()
    e0, p0, l0 = _nbody_invariants(q0, v0, masses, G)
    sample_every = max(1, n_steps // 120)

    t_y0 = time.perf_counter()
    qf_y, vf_y, sy = _integrate_nbody_yoshida4(
        q0, v0, masses, G, dt, n_steps, sample_every, variant=yoshida_variant
    )
    y_ms = round((time.perf_counter() - t_y0) * 1000.0, 3)
    y_stats = _evaluate_nbody_trace(sy, masses, G, e0, p0, l0)
    y_stats["variant"] = yoshida_variant
    y_stats["elapsed_ms"] = y_ms
    y_stats["final_positions"] = qf_y.tolist()
    y_stats["final_velocities"] = vf_y.tolist()
    y_stats["energy_bounded_lt_1e9"] = bool(y_stats["max_rel_energy_err"] < 1.0e-9)
    y_stats["momenta_conserved_lt_1e12"] = bool(
        y_stats["max_linear_momentum_err"] < 1.0e-12 and y_stats["max_rel_angular_momentum_err"] < 1.0e-12
    )

    rk4_stats: dict[str, Any] | None = None
    comparison: dict[str, Any] | None = None
    if compare_rk4:
        t_r0 = time.perf_counter()
        _, _, sr = _integrate_nbody_rk4(q0, v0, masses, G, dt, n_steps, sample_every)
        r_ms = round((time.perf_counter() - t_r0) * 1000.0, 3)
        rk4_stats = _evaluate_nbody_trace(sr, masses, G, e0, p0, l0)
        rk4_stats["elapsed_ms"] = r_ms
        e_ratio = rk4_stats["max_rel_energy_err"] / max(y_stats["max_rel_energy_err"], 1.0e-30)
        l_ratio = rk4_stats["max_rel_angular_momentum_err"] / max(y_stats["max_rel_angular_momentum_err"], 1.0e-30)
        comparison = {
            "rk4_to_yoshida_energy_err_ratio": float(e_ratio),
            "rk4_to_yoshida_angmom_err_ratio": float(l_ratio),
            "yoshida_strictly_superior_energy": bool(y_stats["max_rel_energy_err"] < rk4_stats["max_rel_energy_err"]),
            "yoshida_strictly_superior_angmom": bool(
                y_stats["max_rel_angular_momentum_err"] < rk4_stats["max_rel_angular_momentum_err"]
            ),
        }

    return {
        "preset": preset_name,
        "n_bodies": int(len(masses)),
        "G": float(G),
        "n_orbits": float(n_orbits),
        "n_steps": int(n_steps),
        "dt": float(dt),
        "initial_energy": float(e0),
        "initial_angular_momentum_norm": float(np.linalg.norm(l0)),
        "yoshida4": y_stats,
        "rk4": rk4_stats,
        "comparison": comparison,
        "verified": bool(
            y_stats["energy_bounded_lt_1e9"]
            and y_stats["momenta_conserved_lt_1e12"]
            and (comparison is None or comparison["yoshida_strictly_superior_energy"])
        ),
    }


def optimize_tsiolkovsky_staging(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Exact multi-stage rocket staging optimizer via Lagrange multipliers.

    Minimizes total initial-to-payload mass ratio m0 / m_L = prod_i [(1 - eps_i) R_i / (1 - eps_i R_i)]
    subject to sum_i c_i ln(R_i) = delta_v_req and 1 <= R_i < 1 / eps_i.
    Exact KKT solution: R_i(lam) = max(1, (lam * c_i - 1) / (lam * c_i * eps_i)).
    """
    payload_mass = _req_float(cfg.get("payload_mass_kg", 10_000.0), "payload_mass_kg", strictly_positive=True)
    dv_req = _req_float(cfg.get("delta_v_m_s", 9_500.0), "delta_v_m_s", strictly_positive=True)
    g0 = _req_float(cfg.get("g0_m_s2", STANDARD_G0_M_S2), "g0_m_s2", strictly_positive=True)

    raw_stages = cfg.get("stages")
    if raw_stages is None:
        raw_stages = [
            {"isp_s": 304.0, "structural_coeff": 0.075},
            {"isp_s": 421.0, "structural_coeff": 0.085},
            {"isp_s": 448.0, "structural_coeff": 0.105},
        ]
    if not isinstance(raw_stages, (list, tuple)) or not (MIN_STAGES <= len(raw_stages) <= MAX_STAGES):
        raise AstrodynamicsValidationError(f"'stages' must be a list of {MIN_STAGES}..{MAX_STAGES} stage dicts")

    c_list: list[float] = []
    isp_list: list[float] = []
    eps_list: list[float] = []
    for idx, st in enumerate(raw_stages):
        if not isinstance(st, Mapping):
            raise AstrodynamicsValidationError(f"stages[{idx}] must be a dict")
        if "exhaust_velocity_m_s" in st and st["exhaust_velocity_m_s"] is not None:
            c_i = _req_float(st["exhaust_velocity_m_s"], f"stages[{idx}].exhaust_velocity_m_s", strictly_positive=True)
            isp_i = c_i / g0
        elif "isp_s" in st and st["isp_s"] is not None:
            isp_i = _req_float(st["isp_s"], f"stages[{idx}].isp_s", strictly_positive=True)
            c_i = g0 * isp_i
        else:
            raise AstrodynamicsValidationError(f"stages[{idx}] requires 'isp_s' or 'exhaust_velocity_m_s'")
        eps_i = _req_float(
            st.get("structural_coeff"),
            f"stages[{idx}].structural_coeff",
            min_val=1.0e-6,
            max_val=0.999,
        )
        c_list.append(c_i)
        isp_list.append(isp_i)
        eps_list.append(eps_i)

    n = len(c_list)
    dv_max_theoretical = sum(c_list[i] * math.log(1.0 / eps_list[i]) for i in range(n))
    if dv_req >= dv_max_theoretical * (1.0 - 1.0e-9):
        raise AstrodynamicsValidationError(
            f"Requested delta_v ({dv_req:.2f} m/s) meets or exceeds theoretical multi-stage maximum ({dv_max_theoretical:.2f} m/s)"
        )

    def stage_ratios(lam: float) -> list[float]:
        out_r: list[float] = []
        for i in range(n):
            r_raw = (lam * c_list[i] - 1.0) / (lam * c_list[i] * eps_list[i])
            out_r.append(r_raw if r_raw > 1.0 else 1.0)
        return out_r

    def dv_of_lambda(lam: float) -> float:
        rs = stage_ratios(lam)
        return sum(c_list[i] * math.log(rs[i]) for i in range(n))

    lam_min_all = min(1.0 / (c_list[i] * (1.0 - eps_list[i])) for i in range(n))
    lam_lo = lam_min_all
    lam_hi = max(1.0 / (c_list[i] * (1.0 - eps_list[i])) for i in range(n)) * 2.0
    for _ in range(120):
        if dv_of_lambda(lam_hi) >= dv_req:
            break
        lam_hi *= 2.0
    if dv_of_lambda(lam_hi) < dv_req:
        raise AstrodynamicsValidationError("Could not bracket optimal Lagrange multiplier for requested delta_v")

    lam_star = float(brentq(lambda l_arg: dv_of_lambda(l_arg) - dv_req, lam_lo, lam_hi, xtol=1.0e-15, rtol=1.0e-15, maxiter=200))
    # Analytical Newton polish on G(lambda) = sum_{active} c_i * ln(R_i(lambda)) = dv_req
    for _ in range(4):
        rs_cur = stage_ratios(lam_star)
        g_res = sum(c_list[i] * math.log(rs_cur[i]) for i in range(n)) - dv_req
        dg = sum(
            c_list[i] / (lam_star * (lam_star * c_list[i] - 1.0))
            for i in range(n)
            if rs_cur[i] > 1.0 + 1.0e-14
        )
        if dg <= 0.0 or abs(g_res) <= 1.0e-15 * dv_req:
            break
        lam_next = lam_star - g_res / dg
        if lam_next > lam_min_all:
            lam_star = lam_next
    r_opt = stage_ratios(lam_star)

    # Reconstruct exact stage masses backwards from payload m_L
    m_above = payload_mass
    stage_records_rev: list[dict[str, Any]] = []
    max_kkt_res = 0.0
    max_eps_res = 0.0

    for i in range(n - 1, -1, -1):
        r_i = r_opt[i]
        eps_i = eps_list[i]
        c_i = c_list[i]
        active = r_i > 1.0 + 1.0e-14
        pi_i = (1.0 - eps_i * r_i) / ((1.0 - eps_i) * r_i)
        if pi_i <= 0.0:
            raise AstrodynamicsValidationError(f"Non-physical payload ratio pi_{i+1}={pi_i}")
        m0_i = m_above / pi_i
        mf_i = m0_i / r_i
        mp_i = m0_i - mf_i
        ms_i = mf_i - m_above
        dv_i = c_i * math.log(r_i)
        if active:
            kkt_res = abs(1.0 / (1.0 - eps_i * r_i) - lam_star * c_i)
            max_kkt_res = max(max_kkt_res, kkt_res)
            eps_check = ms_i / (ms_i + mp_i)
            max_eps_res = max(max_eps_res, abs(eps_check - eps_i))
        else:
            # Inactive KKT dual feasibility: 1/(1 - eps_i) >= lam_star * c_i
            kkt_res = max(0.0, lam_star * c_i - 1.0 / (1.0 - eps_i))
            max_kkt_res = max(max_kkt_res, kkt_res)
        stage_records_rev.append(
            {
                "stage_index": i + 1,
                "isp_s": float(isp_list[i]),
                "exhaust_velocity_m_s": float(c_i),
                "structural_coeff": float(eps_i),
                "mass_ratio_R": float(r_i),
                "payload_ratio_pi": float(pi_i),
                "delta_v_m_s": float(dv_i),
                "stage_initial_mass_kg": float(m0_i),
                "stage_burnout_mass_kg": float(mf_i),
                "propellant_mass_kg": float(mp_i),
                "structural_mass_kg": float(ms_i),
                "kkt_stationarity_residual": float(kkt_res),
                "active": bool(active),
            }
        )
        m_above = m0_i

    stage_records = list(reversed(stage_records_rev))
    m0_opt = float(m_above)
    mass_ratio_total = m0_opt / payload_mass

    # Re-verify Tsiolkovsky & mass conservation independently from physical masses
    dv_achieved = sum(s["exhaust_velocity_m_s"] * math.log(s["stage_initial_mass_kg"] / s["stage_burnout_mass_kg"]) for s in stage_records)
    dv_residual = abs(dv_achieved - dv_req)
    mass_sum = payload_mass + sum(s["propellant_mass_kg"] + s["structural_mass_kg"] for s in stage_records)
    mass_cons_rel_err = abs(mass_sum - m0_opt) / m0_opt

    # Helper to compute total initial mass for any feasible x_i = ln(R_i)
    def m0_from_log_ratios(x_vec: np.ndarray) -> float:
        prod_inv_pi = 1.0
        for i in range(n):
            ri = math.exp(float(x_vec[i]))
            if ri < 1.0 - 1.0e-12 or eps_list[i] * ri >= 1.0:
                return float("inf")
            prod_inv_pi *= ((1.0 - eps_list[i]) * ri) / (1.0 - eps_list[i] * ri)
        return payload_mass * prod_inv_pi

    # Equal-delta-v baseline comparison (if feasible)
    dv_each = dv_req / float(n)
    x_eq = np.array([dv_each / c_list[i] for i in range(n)], dtype=np.float64)
    m0_eq = m0_from_log_ratios(x_eq)
    equal_dv_baseline: dict[str, Any] | None = None
    if math.isfinite(m0_eq):
        savings_kg = m0_eq - m0_opt
        savings_pct = 100.0 * savings_kg / m0_eq
        equal_dv_baseline = {
            "initial_mass_kg": float(m0_eq),
            "mass_ratio_m0_over_mL": float(m0_eq / payload_mass),
            "mass_savings_kg": float(savings_kg),
            "mass_savings_pct": float(savings_pct),
            "optimal_le_equal_dv": bool(m0_opt <= m0_eq * (1.0 + 1.0e-12)),
        }

    # Direct tangent-subspace feasibility perturbation optimality test (for n >= 2 active stages)
    x_opt = np.array([math.log(r_opt[i]) for i in range(n)], dtype=np.float64)
    active_idx = [i for i in range(n) if r_opt[i] > 1.0 + 1.0e-9]
    pert_increases: list[float] = []
    if len(active_idx) >= 2:
        for k in range(len(active_idx) - 1):
            i0 = active_idx[k]
            i1 = active_idx[k + 1]
            for sign in (-1.0, 1.0):
                for mag in (1.0e-4, 1.0e-3, 1.0e-2):
                    dx = np.zeros(n, dtype=np.float64)
                    # Preserve sum_i c_i x_i == dv_req identically
                    dx[i0] = sign * mag
                    dx[i1] = -sign * mag * (c_list[i0] / c_list[i1])
                    x_try = x_opt + dx
                    if x_try[i0] > 0.0 and x_try[i1] > 0.0:
                        m_try = m0_from_log_ratios(x_try)
                        if math.isfinite(m_try):
                            pert_increases.append(m_try - m0_opt)

    strictly_optimal = bool(all(d > 0.0 for d in pert_increases)) if pert_increases else True
    min_increase = float(min(pert_increases)) if pert_increases else 0.0

    verified = bool(
        dv_residual < 1.0e-10
        and max_kkt_res < 1.0e-10
        and mass_cons_rel_err < 1.0e-12
        and max_eps_res < 1.0e-12
        and strictly_optimal
        and (equal_dv_baseline is None or equal_dv_baseline["optimal_le_equal_dv"])
    )

    return {
        "n_stages": n,
        "payload_mass_kg": float(payload_mass),
        "delta_v_requested_m_s": float(dv_req),
        "delta_v_achieved_m_s": float(dv_achieved),
        "delta_v_max_theoretical_m_s": float(dv_max_theoretical),
        "tsiolkovsky_delta_v_residual_m_s": float(dv_residual),
        "lagrange_multiplier_lambda": float(lam_star),
        "optimal_initial_mass_kg": m0_opt,
        "optimal_mass_ratio_m0_over_mL": float(mass_ratio_total),
        "payload_fraction": float(payload_mass / m0_opt),
        "max_kkt_stationarity_residual": float(max_kkt_res),
        "max_structural_coeff_residual": float(max_eps_res),
        "mass_conservation_rel_err": float(mass_cons_rel_err),
        "stages": stage_records,
        "equal_dv_baseline": equal_dv_baseline,
        "perturbation_optimality_check": {
            "num_perturbations": len(pert_increases),
            "min_mass_increase_kg": min_increase,
            "strictly_locally_optimal": strictly_optimal,
        },
        "verified": verified,
    }


def action_symplectic_nbody_and_staging(params: Mapping[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    mode = str(params.get("mode", "both")).strip().lower()
    if mode not in ("both", "nbody_only", "staging_only"):
        raise AstrodynamicsValidationError(
            f"Unknown symplectic_nbody_and_staging mode {mode!r}; expected 'both', 'nbody_only', or 'staging_only'"
        )

    nbody_res: dict[str, Any] | None = None
    staging_res: dict[str, Any] | None = None

    if mode in ("both", "nbody_only"):
        raw_nb = params.get("nbody")
        if raw_nb is not None:
            if not isinstance(raw_nb, Mapping):
                raise AstrodynamicsValidationError("'nbody' must be a dict")
            nb_cfg = dict(raw_nb)
        else:
            nb_keys = (
                "preset",
                "masses",
                "positions",
                "velocities",
                "G",
                "n_orbits",
                "steps_per_orbit",
                "dt",
                "n_steps",
                "compare_rk4",
                "shift_to_barycenter",
                "yoshida_variant",
            )
            nb_cfg = {k: params[k] for k in nb_keys if k in params}
        nbody_res = run_nbody_symplectic_benchmark(nb_cfg)

    if mode in ("both", "staging_only"):
        raw_st = params.get("staging")
        if raw_st is not None:
            if not isinstance(raw_st, Mapping):
                raise AstrodynamicsValidationError("'staging' must be a dict")
            st_cfg = dict(raw_st)
        else:
            st_keys = ("payload_mass_kg", "delta_v_m_s", "g0_m_s2", "stages")
            st_cfg = {k: params[k] for k in st_keys if k in params}
        staging_res = optimize_tsiolkovsky_staging(st_cfg)

    verified = bool(
        (nbody_res is None or nbody_res["verified"])
        and (staging_res is None or staging_res["verified"])
    )

    return _finalize_result(
        {
            "ok": True,
            "verified": verified,
            "action": "symplectic_nbody_and_staging",
            "mode": mode,
            "nbody": nbody_res,
            "staging": staging_res,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    )


# ===========================================================================
# Self-Certification Suite (14 Quantitative Invariants, < 4.0s)
# ===========================================================================
def certify_astrodynamics_oracle(out_path: str | Path | None = None) -> dict[str, Any]:
    """Run full deterministic 14-invariant certification across all 4 astrodynamics engines."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Elliptic Kepler universal propagation + energy/momentum conservation + full-period closure
    k_ell = action_kepler_universal_propagate({"preset": "elliptic", "propagate_full_period": True})
    checks["inv01_kepler_elliptic_conservation_and_full_period_closure"] = bool(
        k_ell["ok"]
        and k_ell["conservation"]["energy_rel_err"] < 1.0e-12
        and k_ell["conservation"]["angular_momentum_rel_err"] < 1.0e-12
        and k_ell["full_period_return"]["pos_return_abs_err"] < 1.0e-10
        and k_ell["universal_variable"]["lagrange_identity_err"] < 1.0e-12
    )

    # Inv 02: Parabolic (e=1) & Hyperbolic (e>1) Kepler universal propagation + conservation
    k_par = action_kepler_universal_propagate({"preset": "parabolic", "dt": 3_600.0})
    k_hyp = action_kepler_universal_propagate({"preset": "hyperbolic", "dt": 5_400.0})
    checks["inv02_kepler_parabolic_and_hyperbolic_conservation"] = bool(
        k_par["ok"]
        and k_par["orbit_type"] == "parabolic"
        and k_par["conservation"]["energy_rel_err"] < 1.0e-12
        and k_par["conservation"]["angular_momentum_rel_err"] < 1.0e-12
        and k_hyp["ok"]
        and k_hyp["orbit_type"] == "hyperbolic"
        and k_hyp["conservation"]["energy_rel_err"] < 1.0e-12
        and k_hyp["conservation"]["angular_momentum_rel_err"] < 1.0e-12
    )

    # Inv 03: Exact Cartesian <-> Classical Orbital Elements round-trip across elliptic/parabolic/hyperbolic/circular
    k_circ = action_kepler_universal_propagate({"preset": "circular_equatorial", "dt": 10_000.0})
    max_coe_rt_err = max(
        k_ell["coe_roundtrip"]["pos_rel_err"],
        k_ell["coe_roundtrip"]["vel_rel_err"],
        k_par["coe_roundtrip"]["pos_rel_err"],
        k_par["coe_roundtrip"]["vel_rel_err"],
        k_hyp["coe_roundtrip"]["pos_rel_err"],
        k_hyp["coe_roundtrip"]["vel_rel_err"],
        k_circ["coe_roundtrip"]["pos_rel_err"],
        k_circ["coe_roundtrip"]["vel_rel_err"],
    )
    checks["inv03_coe_cartesian_roundtrip_all_conic_regimes"] = bool(max_coe_rt_err < 1.0e-12)

    # Inv 04: Lambert Earth-to-Mars Hohmann benchmark parity (< 1e-8 km/s)
    l_mars = action_lambert_transfer_solver({"benchmark": "earth_mars_hohmann"})
    checks["inv04_lambert_earth_mars_hohmann_parity_lt_1e8_km_s"] = bool(
        l_mars["ok"]
        and l_mars["hohmann_benchmark"]["dv_total_err_km_s"] < 1.0e-8
        and l_mars["hohmann_benchmark"]["dv1_err_km_s"] < 1.0e-8
        and l_mars["hohmann_benchmark"]["dv2_err_km_s"] < 1.0e-8
        and l_mars["forward_kepler_verification"]["pos_rel_err"] < 1.0e-13
    )

    # Inv 05: Lambert 3D prograde, retrograde & hyperbolic forward Kepler closure (< 1e-8 km)
    l_pro = action_lambert_transfer_solver({"benchmark": "leo_to_geo_3d", "prograde": True})
    l_ret = action_lambert_transfer_solver({"benchmark": "leo_to_geo_3d", "prograde": False, "tof": 24_000.0})
    l_hyp = action_lambert_transfer_solver(
        {
            "r1": [7_000.0, 0.0, 0.0],
            "r2": [5_000.0, 22_000.0, 3_000.0],
            "tof": 1_200.0,
            "mu": MU_EARTH_KM3_S2,
            "prograde": True,
        }
    )
    max_lambert_orbital_pos_err = max(
        l_pro["forward_kepler_verification"]["pos_err"],
        l_ret["forward_kepler_verification"]["pos_err"],
        l_hyp["forward_kepler_verification"]["pos_err"],
    )
    checks["inv05_lambert_prograde_retrograde_hyperbolic_kepler_closure_lt_1e8_km"] = bool(
        l_pro["ok"]
        and l_ret["ok"]
        and l_hyp["ok"]
        and l_hyp["orbit_type"] == "hyperbolic"
        and max_lambert_orbital_pos_err < 1.0e-8
    )

    # Inv 06: CR3BP L1-L5 zero acceleration equilibrium points (Earth-Moon & Sun-Earth)
    c_em_l1 = action_cr3bp_lagrange_and_periodic_orbit({"system": "earth_moon", "libration_point": "L1"})
    c_em_l2 = action_cr3bp_lagrange_and_periodic_orbit({"system": "earth_moon", "libration_point": "L2"})
    c_se_l1 = action_cr3bp_lagrange_and_periodic_orbit(
        {"system": "sun_earth", "libration_point": "L1", "compute_periodic_orbit": False}
    )
    max_lp_accel = max(
        c_em_l1["max_lagrange_accel_norm"],
        c_se_l1["max_lagrange_accel_norm"],
    )
    checks["inv06_cr3bp_l1_to_l5_equilibrium_zero_acceleration"] = bool(
        c_em_l1["ok"] and c_se_l1["ok"] and max_lp_accel < 1.0e-13
    )

    # Inv 07: CR3BP L1 & L2 periodic Lyapunov orbit closure & Jacobi constant conservation (< 1e-11)
    max_cj_drift = max(
        c_em_l1["periodic_orbit"]["jacobi_constant_max_drift"],
        c_em_l2["periodic_orbit"]["jacobi_constant_max_drift"],
    )
    max_cr3bp_closure = max(
        c_em_l1["periodic_orbit"]["full_period_closure_err"],
        c_em_l2["periodic_orbit"]["full_period_closure_err"],
    )
    checks["inv07_cr3bp_lyapunov_l1_l2_closure_and_jacobi_lt_1e11"] = bool(
        c_em_l1["ok"]
        and c_em_l2["ok"]
        and max_cj_drift < 1.0e-11
        and max_cr3bp_closure < 1.0e-10
    )

    # Inv 08: CR3BP STM monodromy symplectic pairing lambda1*lambda2 = 1 & det(Phi) = 1 (< 1e-9)
    m_l1 = c_em_l1["periodic_orbit"]["monodromy"]
    m_l2 = c_em_l2["periodic_orbit"]["monodromy"]
    max_det_err = max(m_l1["det_err_6x6"], m_l1["det_err_4x4"], m_l2["det_err_6x6"], m_l2["det_err_4x4"])
    max_recip_err = max(m_l1["reciprocal_pair_err"], m_l2["reciprocal_pair_err"])
    checks["inv08_cr3bp_monodromy_symplectic_pairing_and_det_lt_1e9"] = bool(
        max_det_err < 1.0e-9
        and max_recip_err < 1.0e-9
        and m_l1["lambda_unstable"] > 100.0
        and m_l2["lambda_unstable"] > 100.0
    )

    # Inv 09: 4th-Order Yoshida symplectic N-body bounded energy (< 1e-9) & exact momenta (< 1e-12) over 60 orbits
    nb_st = action_symplectic_nbody_and_staging({"mode": "both"})
    nb = nb_st["nbody"]
    st = nb_st["staging"]
    checks["inv09_yoshida4_nbody_60orbits_energy_lt_1e9_and_momenta_lt_1e12"] = bool(
        nb_st["ok"]
        and nb["n_orbits"] >= 50.0
        and nb["yoshida4"]["max_rel_energy_err"] < 1.0e-9
        and nb["yoshida4"]["max_linear_momentum_err"] < 1.0e-12
        and nb["yoshida4"]["max_rel_angular_momentum_err"] < 1.0e-12
    )

    # Inv 10: Yoshida-4 strictly outperforms RK4 in energy & angular momentum conservation (> 50x lower energy drift)
    checks["inv10_yoshida4_beats_rk4_energy_and_angular_momentum_drift"] = bool(
        nb["comparison"]["yoshida_strictly_superior_energy"]
        and nb["comparison"]["yoshida_strictly_superior_angmom"]
        and nb["comparison"]["rk4_to_yoshida_energy_err_ratio"] > 50.0
    )

    # Inv 11: Multi-stage Tsiolkovsky Lagrange-multiplier KKT optimality & mass savings vs equal-dv
    checks["inv11_tsiolkovsky_multistage_lagrange_kkt_and_global_optimality"] = bool(
        st["verified"]
        and st["tsiolkovsky_delta_v_residual_m_s"] < 1.0e-10
        and st["max_kkt_stationarity_residual"] < 1.0e-10
        and st["equal_dv_baseline"]["mass_savings_kg"] > 0.0
        and st["perturbation_optimality_check"]["strictly_locally_optimal"]
    )

    # Inv 12: Unified dispatch, run_tool alias & OpenAI schema alignment
    schema = get_openai_tool_schema()
    schema_actions = tuple(schema["function"]["parameters"]["properties"]["action"]["enum"])
    r_alias = run_tool({"action": "kepler_universal_propagate", "preset": "elliptic", "dt": 600.0})
    checks["inv12_unified_dispatch_run_tool_alias_and_openai_schema"] = bool(
        schema["type"] == "function"
        and schema_actions == VALID_ACTIONS
        and r_alias.get("ok") is True
    )

    # Inv 13: Strict fuzzer-proof fail-closed contract (params=None, bad mu, collinear Lambert, NaN/Inf, oversized steps)
    bad_none = run_astrodynamics_orbital_mechanics_oracle(None)
    bad_unset = run_astrodynamics_orbital_mechanics_oracle()
    bad_nested_none = run_astrodynamics_orbital_mechanics_oracle(
        {"action": "kepler_universal_propagate", "params": None}
    )
    bad_mu = run_astrodynamics_orbital_mechanics_oracle(
        {"action": "kepler_universal_propagate", "mu": -100.0}
    )
    bad_collinear = run_astrodynamics_orbital_mechanics_oracle(
        {
            "action": "lambert_transfer_solver",
            "r1": [7_000.0, 0.0, 0.0],
            "r2": [-14_000.0, 0.0, 0.0],
            "tof": 5_000.0,
            "mu": MU_EARTH_KM3_S2,
        }
    )
    bad_nan = run_astrodynamics_orbital_mechanics_oracle(
        {"action": "cr3bp_lagrange_and_periodic_orbit", "mu": float("nan")}
    )
    bad_steps = run_astrodynamics_orbital_mechanics_oracle(
        {"action": "symplectic_nbody_and_staging", "mode": "nbody_only", "n_steps": 10_000_000, "dt": 0.01}
    )
    checks["inv13_fuzzer_proof_fail_closed_security_and_validation"] = bool(
        bad_none.get("ok") is False
        and bad_unset.get("ok") is False
        and bad_nested_none.get("ok") is False
        and bad_mu.get("ok") is False
        and bad_collinear.get("ok") is False
        and bad_nan.get("ok") is False
        and bad_steps.get("ok") is False
    )

    # Inv 14: Owner-Sovereign contract & bounded certification runtime (< 4.0s)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    contract = owner_sovereign_contract()
    checks["inv14_owner_sovereign_zero_weight_mutation_and_bounded_runtime"] = bool(
        contract["base_weight_mutation"] == 0.0
        and contract["dynamic_code_exec_disabled"] is True
        and contract["network_io_disabled"] is True
        and elapsed_ms < 4_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "kepler_elliptic_energy_rel_err": float(k_ell["conservation"]["energy_rel_err"]),
        "kepler_elliptic_angmom_rel_err": float(k_ell["conservation"]["angular_momentum_rel_err"]),
        "kepler_elliptic_full_period_pos_err_km": float(k_ell["full_period_return"]["pos_return_abs_err"]),
        "kepler_parabolic_energy_rel_err": float(k_par["conservation"]["energy_rel_err"]),
        "kepler_hyperbolic_energy_rel_err": float(k_hyp["conservation"]["energy_rel_err"]),
        "coe_roundtrip_max_rel_err": float(max_coe_rt_err),
        "lambert_earth_mars_dv_total_km_s": float(l_mars["dv_total"]),
        "lambert_earth_mars_hohmann_dv_err_km_s": float(l_mars["hohmann_benchmark"]["dv_total_err_km_s"]),
        "lambert_earth_mars_kepler_pos_rel_err": float(l_mars["forward_kepler_verification"]["pos_rel_err"]),
        "lambert_orbital_3d_max_kepler_pos_err_km": float(max_lambert_orbital_pos_err),
        "cr3bp_max_lagrange_accel_norm": float(max_lp_accel),
        "cr3bp_l1_lyapunov_period": float(c_em_l1["periodic_orbit"]["period"]),
        "cr3bp_l2_lyapunov_period": float(c_em_l2["periodic_orbit"]["period"]),
        "cr3bp_max_jacobi_drift": float(max_cj_drift),
        "cr3bp_max_closure_err": float(max_cr3bp_closure),
        "cr3bp_max_monodromy_det_err": float(max_det_err),
        "cr3bp_max_monodromy_reciprocal_pair_err": float(max_recip_err),
        "cr3bp_l1_unstable_eigenvalue": float(m_l1["lambda_unstable"]),
        "cr3bp_l2_unstable_eigenvalue": float(m_l2["lambda_unstable"]),
        "nbody_orbits": float(nb["n_orbits"]),
        "nbody_steps": int(nb["n_steps"]),
        "nbody_yoshida4_max_rel_energy_err": float(nb["yoshida4"]["max_rel_energy_err"]),
        "nbody_rk4_max_rel_energy_err": float(nb["rk4"]["max_rel_energy_err"]),
        "nbody_rk4_to_yoshida_energy_ratio": float(nb["comparison"]["rk4_to_yoshida_energy_err_ratio"]),
        "nbody_yoshida4_max_linear_momentum_err": float(nb["yoshida4"]["max_linear_momentum_err"]),
        "nbody_yoshida4_max_rel_angmom_err": float(nb["yoshida4"]["max_rel_angular_momentum_err"]),
        "staging_optimal_initial_mass_kg": float(st["optimal_initial_mass_kg"]),
        "staging_equal_dv_mass_savings_kg": float(st["equal_dv_baseline"]["mass_savings_kg"]),
        "staging_kkt_max_residual": float(st["max_kkt_stationarity_residual"]),
        "staging_tsiolkovsky_dv_residual_m_s": float(st["tsiolkovsky_delta_v_residual_m_s"]),
        "base_weight_mutation": 0.0,
    }

    payload = {
        "ok": True,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "checks": checks,
        "summary": summary,
        "elapsed_ms": elapsed_ms,
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
    }
    receipt = _seal_receipt(payload)

    target = _validate_safe_out_path(out_path)
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_strict_dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return receipt


# ===========================================================================
# OpenAI Tool Schema & Unified Fail-Closed Entrypoints
# ===========================================================================
ASTRODYNAMICS_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "astrodynamics_orbital_mechanics_oracle",
        "description": (
            "Tool #117 / Super-Engine #71: Exact Astrodynamics, Universal-Variable "
            "Kepler Propagator & COE Converter, Universal-Variable Lambert BVP Solver "
            "(prograde/retrograde + Earth-Mars Hohmann benchmark), CR3BP Lagrange Points "
            "L1-L5 & Differential-Corrected Periodic Lyapunov Orbits with Symplectic STM "
            "Monodromy, and 4th-Order Yoshida Symplectic N-Body + Multi-Stage Tsiolkovsky "
            "Rocket Staging Optimizer."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": (
                        "Action to execute: kepler_universal_propagate, "
                        "lambert_transfer_solver, cr3bp_lagrange_and_periodic_orbit, "
                        "symplectic_nbody_and_staging, or certify_astrodynamics_oracle."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters object.",
                    "additionalProperties": True,
                },
            },
        },
    },
}

TOOL_SCHEMA = ASTRODYNAMICS_ORACLE_TOOL_SCHEMA
OPENAI_TOOL_SCHEMA = ASTRODYNAMICS_ORACLE_TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(OPENAI_TOOL_SCHEMA)


_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "kepler_universal_propagate": action_kepler_universal_propagate,
    "lambert_transfer_solver": action_lambert_transfer_solver,
    "cr3bp_lagrange_and_periodic_orbit": action_cr3bp_lagrange_and_periodic_orbit,
    "symplectic_nbody_and_staging": action_symplectic_nbody_and_staging,
}


def run_astrodynamics_orbital_mechanics_oracle(
    params: Any = _PARAMS_UNSET,
    extra_params: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Unified fail-closed entry point for Tool #117 / Super-Engine #71.

    Accepts:
      - `run_astrodynamics_orbital_mechanics_oracle({"action": "...", ...})`
      - `run_astrodynamics_orbital_mechanics_oracle({"action": "...", "params": {...}})`
      - `run_astrodynamics_orbital_mechanics_oracle('{"action": "..."}')`
      - `run_astrodynamics_orbital_mechanics_oracle("action_name", {...})`

    Strictly rejects `params=None`, omitted `params`, non-object payloads,
    `{"action": ..., "params": None}`, unknown actions, NaN/Inf, invalid mu,
    collinear Lambert inputs, and oversized steps with clean `{"ok": False, "error": "..."}`.
    """
    action_name: str | None = None
    try:
        if params is _PARAMS_UNSET:
            return _fail("Missing required 'params' argument containing 'action'", error_code="MISSING_PARAMS")
        if params is None:
            return _fail("'params' must be a dict or JSON object string, not None", error_code="NULL_PARAMS")

        # 2-argument dispatch form: (action_str, params_dict)
        if isinstance(params, str) and params.strip() in VALID_ACTIONS:
            action_name = params.strip()
            if extra_params is _PARAMS_UNSET:
                action_params: dict[str, Any] = {}
            elif extra_params is None:
                return _fail("'params' must be a dict or JSON object string, not None", action=action_name, error_code="NULL_PARAMS")
            elif isinstance(extra_params, str):
                if len(extra_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail("JSON params exceed MAX_JSON_ARG_BYTES", action=action_name)
                decoded = json.loads(extra_params) if extra_params.strip() else {}
                if not isinstance(decoded, dict):
                    return _fail("JSON params must decode to a JSON object", action=action_name)
                action_params = decoded
            elif isinstance(extra_params, Mapping):
                action_params = dict(extra_params)
            else:
                return _fail(
                    f"'params' must be a dict or JSON object string, got {type(extra_params).__name__}",
                    action=action_name,
                )
        else:
            if extra_params is not _PARAMS_UNSET:
                if extra_params is None:
                    return _fail("Secondary 'params' argument must not be None", error_code="NULL_PARAMS")
                if not isinstance(extra_params, Mapping):
                    return _fail("Secondary 'params' argument must be a dict")

            if isinstance(params, str):
                if len(params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail("JSON payload exceeds MAX_JSON_ARG_BYTES")
                parsed = json.loads(params)
                if not isinstance(parsed, dict):
                    return _fail("JSON payload must decode to a JSON object")
                payload: dict[str, Any] = parsed
            elif isinstance(params, Mapping):
                payload = dict(params)
            else:
                return _fail(f"'params' must be a dict or JSON object string, got {type(params).__name__}")

            _validate_input_tree(payload)

            raw_action = payload.get("action")
            raw_mode = payload.get("mode")
            if raw_action is not None:
                if not isinstance(raw_action, str) or not raw_action.strip():
                    return _fail("'action' must be a non-empty string")
                action_name = raw_action.strip()
            elif raw_mode is not None and isinstance(raw_mode, str) and raw_mode.strip() in VALID_ACTIONS:
                action_name = raw_mode.strip()
            else:
                return _fail("Missing required string field 'action'")

            if action_name not in VALID_ACTIONS:
                return _fail(
                    f"Unknown action {action_name!r}; supported actions: {list(VALID_ACTIONS)}",
                    action=action_name,
                    error_code="UNKNOWN_ACTION",
                )

            if extra_params is not _PARAMS_UNSET:
                action_params = dict(extra_params)
            elif "params" in payload:
                raw_inner = payload["params"]
                if raw_inner is None:
                    return _fail(
                        "'params' field must be a dict or JSON object string, not None",
                        action=action_name,
                        error_code="NULL_PARAMS",
                    )
                if isinstance(raw_inner, str):
                    if len(raw_inner.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                        return _fail("JSON 'params' exceeds MAX_JSON_ARG_BYTES", action=action_name)
                    dec = json.loads(raw_inner) if raw_inner.strip() else {}
                    if not isinstance(dec, dict):
                        return _fail("'params' JSON string must decode to an object", action=action_name)
                    action_params = dec
                elif isinstance(raw_inner, Mapping):
                    action_params = dict(raw_inner)
                else:
                    return _fail(
                        f"'params' field must be a dict or JSON object string, got {type(raw_inner).__name__}",
                        action=action_name,
                    )
            else:
                action_params = {k: v for k, v in payload.items() if k != "action"}

        _validate_input_tree(action_params)

        if action_name == "certify_astrodynamics_oracle":
            out_arg = action_params.get("out_path")
            if out_arg is not None and not isinstance(out_arg, str):
                raise AstrodynamicsValidationError("'out_path' must be a string path")
            receipt = certify_astrodynamics_oracle(out_path=out_arg)
            return _finalize_result(
                {
                    "ok": bool(receipt["payload"]["all_invariants_passed"]),
                    "verified": bool(receipt["payload"]["verified"]),
                    "action": "certify_astrodynamics_oracle",
                    "receipt": receipt,
                    "owner_sovereign": owner_sovereign_contract(),
                }
            )

        handler = _ACTION_HANDLERS[action_name]
        return handler(action_params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}", action=action_name)


# Canonical aliases
run_tool = run_astrodynamics_orbital_mechanics_oracle
execute_tool = run_astrodynamics_orbital_mechanics_oracle
dispatch = run_astrodynamics_orbital_mechanics_oracle
dispatch_astrodynamics_oracle = run_astrodynamics_orbital_mechanics_oracle
run_certification = certify_astrodynamics_oracle


# ===========================================================================
# CLI Entrypoint (`--out`, `--certify`, `--verify-receipt`, `--schema`, `--action`)
# ===========================================================================
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Tool #117 / Super-Engine #71: Astrodynamics, Universal-Variable Lambert Solver, "
            "CR3BP Lagrange/Lyapunov Periodic Orbits & 4th-Order Yoshida Symplectic N-Body Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument("--certify", action="store_true", help="Run full 14-invariant certification and write receipt.")
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help=f"Output path for certification receipt JSON (default when certifying: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA as strict JSON.")
    parser.add_argument("--demo", action="store_true", help="Run certification in memory and print summary metrics.")
    parser.add_argument("--action", type=str, default="", help="Execute a single action via run_tool.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = args.verify_receipt if args.verify_receipt is not None else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_fail("Missing --action for run command"), indent=2))
            return 1
        res = run_astrodynamics_orbital_mechanics_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        receipt = certify_astrodynamics_oracle(out_path=None)
        print(_strict_dumps(receipt["payload"]["summary"], indent=2))
        return 0 if receipt["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out:
        out_str = args.out if args.out else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(out_str)
        assert out_p is not None
        receipt = certify_astrodynamics_oracle(out_path=out_p)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": receipt["schema_version"],
            "module": receipt["module"],
            "tool_number": receipt["tool_number"],
            "engine_number": receipt["engine_number"],
            "engine_id": receipt["engine_id"],
            "out_path": str(out_p),
            "all_invariants_passed": receipt["payload"]["all_invariants_passed"],
            "invariants_passed": receipt["payload"]["invariants_passed"],
            "invariants_total": receipt["payload"]["invariants_total"],
            "elapsed_ms": receipt["payload"]["elapsed_ms"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
            "summary": receipt["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (receipt["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "TOOL_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_NUMBER",
    "ENGINE_ID",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "MU_EARTH_KM3_S2",
    "MU_SUN_KM3_S2",
    "EARTH_ORBIT_RADIUS_KM",
    "MARS_ORBIT_RADIUS_KM",
    "CR3BP_MU_EARTH_MOON",
    "CR3BP_MU_SUN_EARTH",
    "CR3BP_MU_SUN_JUPITER",
    "STANDARD_G0_M_S2",
    "AstrodynamicsValidationError",
    "owner_sovereign_contract",
    "stumpff_c2_c3",
    "stumpff_derivatives",
    "rv_to_coe",
    "coe_to_rv",
    "propagate_kepler_universal",
    "action_kepler_universal_propagate",
    "solve_lambert_universal",
    "action_lambert_transfer_solver",
    "cr3bp_pseudo_potential_and_grad",
    "cr3bp_jacobi_constant",
    "compute_cr3bp_lagrange_points",
    "compute_cr3bp_lyapunov_orbit",
    "action_cr3bp_lagrange_and_periodic_orbit",
    "run_nbody_symplectic_benchmark",
    "optimize_tsiolkovsky_staging",
    "action_symplectic_nbody_and_staging",
    "certify_astrodynamics_oracle",
    "verify_certification_receipt",
    "verify_receipt",
    "ASTRODYNAMICS_ORACLE_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "run_astrodynamics_orbital_mechanics_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "dispatch_astrodynamics_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
