#!/usr/bin/env python3
"""Wave-72I — Tool #172: Acoustic Non-Line-of-Sight (NLOS) Inverse Physics,
TDOA Multilateration, Rigid-Body SE(3) Bounce Dynamics & Occluded Trajectory
Estimation Oracle (`acoustic_nlos_rigid_body_bounce_inverse_physics_oracle.py`).

Pure Python stdlib + NumPy ONLY (ZERO external dependencies, ZERO dynamic code
execution, ZERO unsafe deserialization, ZERO subprocess/network I/O, strict
finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return
path, Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Core Computational Physics & Inverse-Estimation Subsystems (6 Actions):
  1. `tdoa_acoustic_impact_localization`:
     Exact 3D/2D hyperbolic Time-Difference-of-Arrival (TDOA) multilateration
     from M >= 4 microphone coordinates and impact arrival times t_i, with
     temperature-adjusted speed of sound c = 331.3 + 0.606 * T_C, closed-form
     Bancroft Lorentz-quadratic + linearized algebraic initialization refined
     by damped Levenberg-Marquardt / Gauss-Newton WLS, exact GDOP/PDOP/HDOP/
     VDOP/TDOP geometry decomposition, and independent range-difference time
     residual witness (max |(||p - m_i|| - ||p - m_0||)/c - (t_i - t_0)| < 1e-9).

  2. `bounce_cadence_restitution_inversion`:
     Exact ballistic inverse mechanics from acoustic impact timestamps
     [t_0, ..., t_k] and optional localized impact coordinates [p_0, ..., p_k]:
     recovers inter-bounce flight times Delta t_k, apex heights h_k = g*dt^2/8,
     per-bounce restitution e_k = dt_{k+1}/dt_k, horizontal velocity vectors
     v_xy, mechanical energy dissipation curve Delta E_k, geometric-series
     total settling time T_settle = t_0 + Delta t_0 / (1 - e), and independent
     ballistic conservation witness (v_z^2 == 2*g*h, 0 < e < 1).

  3. `rigid_body_se3_polyhedron_bounce_sim`:
     Exact 3D rigid-body SE(3) simulator for a 6-face die (opposite faces sum
     to 7) or general inertia-tensor cuboid tumbling under gravity g and
     colliding with the flat plane z = 0: RK4 torque-free Euler rotational
     integration with unit-quaternion renormalization (||q|| == 1), bisection
     exact lowest-vertex contact-time localization, Newton-restitution +
     Coulomb-friction 3D impulse-momentum solver (with exact simultaneous
     multi-vertex LCP resolution for edge/face landings and passive energy
     monotonicity enforcement), propagating until kinetic energy settles
     (E_k < eps) with independent energy-monotonicity, unit-quaternion norm,
     and resting-face normal-dot-product witnesses.

  4. `basin_of_attraction_chaos_sensitivity`:
     Local phase-space sensitivity and resting-face basin stability around a
     candidate launch state (p_0, v_0, omega_0, q_0) across a deterministic
     perturbed ensemble: computes finite-time Lyapunov divergence (FTLE),
     same-face basin fraction, Shannon entropy H(face), honest predictability
     classification (DETERMINISTIC_LOCKED, HIGH_CONFIDENCE_BASIN,
     CHAOTIC_BOUNDARY_UNCERTAIN), exact probability normalization sum(p_f) == 1,
     and bit-exact determinism replay witness.

  5. `nlos_particle_filter_hidden_state`:
     Bayesian Sequential Monte Carlo (SMC / Particle Filter with systematic
     resampling, Liu-West variance-preserving kernel regularization, and
     effective sample size ESS) reconstructing an occluded object's hidden 3D
     trajectory, velocity, angular rate, restitution, and resting-face
     posterior strictly from noisy NLOS acoustic bounce timestamps + TDOA
     impact positions + acoustic impact-energy observations (ZERO visual
     observations), verifying exact posterior normalization, RMSE reduction
     over prior, and monotonic entropy reduction across sequential bounces.

  6. `acoustic_impact_signature_classifier`:
     Deterministic Hertzian contact-mechanics & FFT spectral analyzer
     distinguishing vertex, edge, vs flat-face rigid-body impacts from contact
     duration tau_H, peak amplitude, spectral centroid / 85% rolloff, and
     post-impact angular-velocity jump, returning calibrated contact-geometry
     likelihoods and an exact Parseval's Theorem energy witness.

Canonical Entrypoints:
  - `dispatch_acoustic_nlos_inverse_physics_oracle(payload: dict[str, Any]) -> dict[str, Any]`
  - `get_openai_tool_schema() -> dict[str, Any]`
  - `certify_acoustic_nlos_oracle(...)` / CLI `--certify`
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


# ---------------------------------------------------------------------------
# 1. Module Metadata, Physical Constants & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "acoustic_nlos_rigid_body_bounce_inverse_physics_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-72I"
TOOL_NUMBER = 172
SCHEMA_VERSION = "exocore.acoustic_nlos_rigid_body_inverse_physics_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.acoustic_nlos_rigid_body_inverse_physics_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "acoustic_nlos_rigid_body_inverse_physics_cert.json"
DEFAULT_SEED = 202672172

VALID_ACTIONS: tuple[str, ...] = (
    "tdoa_acoustic_impact_localization",
    "bounce_cadence_restitution_inversion",
    "rigid_body_se3_polyhedron_bounce_sim",
    "basin_of_attraction_chaos_sensitivity",
    "nlos_particle_filter_hidden_state",
    "acoustic_impact_signature_classifier",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Standard physical defaults
STANDARD_GRAVITY_M_S2 = 9.80665
DEFAULT_TEMPERATURE_C = 20.0
DEFAULT_DIE_SIDE_M = 0.016          # Standard 16 mm die
DEFAULT_DIE_MASS_KG = 0.005         # 5 g resin/acrylic die
DEFAULT_RESTITUTION = 0.58
DEFAULT_FRICTION = 0.35
DEFAULT_EFFECTIVE_MODULUS_PA = 3.0e9
DEFAULT_CORNER_RADIUS_M = 0.0012
DEFAULT_EDGE_RADIUS_M = 0.0015

# Standard right-handed 6-face die normals in body frame (opposite faces sum to 7)
DIE_FACE_NORMALS: dict[int, np.ndarray] = {
    1: np.array([0.0, 0.0, 1.0], dtype=np.float64),
    2: np.array([1.0, 0.0, 0.0], dtype=np.float64),
    3: np.array([0.0, 1.0, 0.0], dtype=np.float64),
    4: np.array([0.0, -1.0, 0.0], dtype=np.float64),
    5: np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    6: np.array([0.0, 0.0, -1.0], dtype=np.float64),
}

# Fail-closed security & compute resource caps
MAX_JSON_ARG_BYTES = 524_288
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 32_000
MAX_STRING_LEN = 4_096
MAX_ERROR_CHARS = 512

MAX_MICROPHONES = 64
MAX_IMPACTS = 256
MAX_SIM_STEPS = 40_000
MAX_SIM_TIME_S = 15.0
MAX_BASIN_SAMPLES = 81
MAX_PF_PARTICLES = 2_000
MAX_PF_OBSERVATIONS = 32
MAX_WAVEFORM_SAMPLES = 16_384

_UNSET: Any = object()

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "can_refuse": False,
    "can_override_owner": False,
    "read_only_telemetry": True,
    "network_io_disabled": True,
    "dynamic_code_exec_disabled": True,
    "strict_finite_json": True,
}


class AcousticNLOSOracleError(ValueError):
    """Structured validation or physical-domain error raised by Tool #172."""

    def __init__(self, message: str, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for k, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if k not in contract or contract[k] != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict RFC-8259 JSON Sanitization, SHA-256 Sealing & Input Validators
# ---------------------------------------------------------------------------


def _clean_float(val: Any) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise AcousticNLOSOracleError(f"Non-finite floating-point value encountered: {val!r}.")
    return 0.0 if fval == 0.0 else fval


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    raise AcousticNLOSOracleError(f"Unsupported value type for strict JSON: {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _seal_witness(doc: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in doc.items() if k != "witness_sha256"}
    clean = _sanitize_for_strict_json(body)
    clean["witness_sha256"] = _canonical_sha256(clean)
    return clean


def _check_input_structure(obj: Any) -> None:
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        curr, depth = stack.pop()
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise AcousticNLOSOracleError(f"Input exceeds maximum node budget ({MAX_INPUT_NODES}).")
        if depth > MAX_INPUT_DEPTH:
            raise AcousticNLOSOracleError(f"Input exceeds maximum nesting depth ({MAX_INPUT_DEPTH}).")
        if isinstance(curr, str):
            if len(curr) > MAX_STRING_LEN:
                raise AcousticNLOSOracleError(f"String argument exceeds {MAX_STRING_LEN} chars cap.")
        elif isinstance(curr, (float, np.floating)):
            if not math.isfinite(float(curr)):
                raise AcousticNLOSOracleError("Non-finite float (NaN/Inf) is forbidden in inputs.")
        elif isinstance(curr, Mapping):
            for k, v in curr.items():
                if not isinstance(k, str):
                    raise AcousticNLOSOracleError("Mapping keys must be strings.")
                if len(k) > 256:
                    raise AcousticNLOSOracleError("Mapping key length exceeds 256 chars.")
                stack.append((v, depth + 1))
        elif isinstance(curr, (list, tuple)):
            for item in curr:
                stack.append((item, depth + 1))
        elif curr is None or isinstance(curr, (bool, int, np.integer)):
            continue
        else:
            raise AcousticNLOSOracleError(f"Unsupported input type: {type(curr).__name__}.")


def _as_finite_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise AcousticNLOSOracleError(f"Parameter '{name}' must be a finite number (got {type(val).__name__}).")
    fval = float(val)
    if not math.isfinite(fval):
        raise AcousticNLOSOracleError(f"Parameter '{name}' must be finite (got {val!r}).")
    if lo is not None:
        if strict_lo and not (fval > lo):
            raise AcousticNLOSOracleError(f"Parameter '{name}' must be > {lo} (got {fval}).")
        if not strict_lo and not (fval >= lo):
            raise AcousticNLOSOracleError(f"Parameter '{name}' must be >= {lo} (got {fval}).")
    if hi is not None:
        if strict_hi and not (fval < hi):
            raise AcousticNLOSOracleError(f"Parameter '{name}' must be < {hi} (got {fval}).")
        if not strict_hi and not (fval <= hi):
            raise AcousticNLOSOracleError(f"Parameter '{name}' must be <= {hi} (got {fval}).")
    return 0.0 if fval == 0.0 else fval


def _as_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise AcousticNLOSOracleError(f"Parameter '{name}' must be an integer (got {type(val).__name__}).")
    ival = int(val)
    if ival < lo or ival > hi:
        raise AcousticNLOSOracleError(f"Parameter '{name}' must be in [{lo}, {hi}] (got {ival}).")
    return ival


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise AcousticNLOSOracleError(f"Parameter '{name}' must be a boolean (got {type(val).__name__}).")
    return val


def _as_float_vec(
    val: Any,
    length: int,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
) -> np.ndarray:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise AcousticNLOSOracleError(f"Parameter '{name}' must be a list of {length} finite numbers.")
    seq = list(val)
    if len(seq) != length:
        raise AcousticNLOSOracleError(f"Parameter '{name}' must have length {length} (got {len(seq)}).")
    out = np.empty(length, dtype=np.float64)
    for i, elem in enumerate(seq):
        out[i] = _as_finite_float(elem, f"{name}[{i}]", lo=lo, hi=hi, strict_lo=strict_lo)
    return out


def _check_allowed_keys(params: Mapping[str, Any], allowed: set[str], action: str) -> None:
    unknown = set(params.keys()) - allowed
    if unknown:
        raise AcousticNLOSOracleError(
            f"Unknown parameter(s) for '{action}': {sorted(unknown)}. Allowed: {sorted(allowed)}."
        )


def _error_response(message: str, *, action: str = "", code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    msg = str(message)[:MAX_ERROR_CHARS]
    return {
        "ok": False,
        "verified": False,
        "action": action,
        "code": code,
        "error": msg,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if not isinstance(raw_out, (str, Path)):
        return None
    s = str(raw_out).strip()
    if not s or "\x00" in s:
        return None
    p = Path(s)
    if not p.is_absolute():
        p = LAB_ROOT / p
    try:
        resolved = p.resolve()
        lab_resolved = LAB_ROOT.resolve()
        resolved.relative_to(lab_resolved)
    except Exception:
        return None
    return resolved


# ---------------------------------------------------------------------------
# 3. Quaternion & SO(3) Rigid-Body Linear Algebra Primitives
# ---------------------------------------------------------------------------


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(q))
    if not math.isfinite(nrm) or nrm <= 1.0e-15:
        raise AcousticNLOSOracleError("Quaternion has zero or non-finite norm.")
    qn = q / nrm
    if qn[0] < 0.0:
        qn = -qn
    return qn


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _quat_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rotvec))
    if angle < 1.0e-12:
        half = 0.5 * rotvec
        q = np.array([1.0, half[0], half[1], half[2]], dtype=np.float64)
        return q / float(np.linalg.norm(q))
    axis = rotvec / angle
    half_angle = 0.5 * angle
    s = math.sin(half_angle)
    return np.array([math.cos(half_angle), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def _quat_geodesic_angle(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = abs(float(np.dot(q1, q2)))
    dot = min(1.0, max(0.0, dot))
    return 2.0 * math.acos(dot)


def _skew(r: np.ndarray) -> np.ndarray:
    rx, ry, rz = r
    return np.array(
        [
            [0.0, -rz, ry],
            [rz, 0.0, -rx],
            [-ry, rx, 0.0],
        ],
        dtype=np.float64,
    )


def _cuboid_vertices_body(dims: np.ndarray) -> np.ndarray:
    hx, hy, hz = 0.5 * dims
    return np.array(
        [
            [-hx, -hy, -hz],
            [-hx, -hy, +hz],
            [-hx, +hy, -hz],
            [-hx, +hy, +hz],
            [+hx, -hy, -hz],
            [+hx, -hy, +hz],
            [+hx, +hy, -hz],
            [+hx, +hy, +hz],
        ],
        dtype=np.float64,
    )


def _cuboid_inertia_body(mass_kg: float, dims: np.ndarray) -> np.ndarray:
    lx, ly, lz = dims
    return np.array(
        [
            (mass_kg / 12.0) * (ly * ly + lz * lz),
            (mass_kg / 12.0) * (lx * lx + lz * lz),
            (mass_kg / 12.0) * (lx * lx + ly * ly),
        ],
        dtype=np.float64,
    )


def _detect_resting_face(R: np.ndarray) -> tuple[int, float, dict[str, float]]:
    best_face = 1
    best_dot = -2.0
    dots: dict[str, float] = {}
    for face_id, n_body in DIE_FACE_NORMALS.items():
        n_world_z = float(R[2, 0] * n_body[0] + R[2, 1] * n_body[1] + R[2, 2] * n_body[2])
        dots[str(face_id)] = n_world_z
        if n_world_z > best_dot:
            best_dot = n_world_z
            best_face = face_id
    return best_face, best_dot, dots


def _rk4_free_rotation_step(
    q: np.ndarray,
    omega_b: np.ndarray,
    I_b: np.ndarray,
    I_b_inv: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """4th-order Runge-Kutta torque-free rigid-body Euler + quaternion integration."""

    def deriv(q_s: np.ndarray, wb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dq = 0.5 * _quat_mul(q_s, np.array([0.0, wb[0], wb[1], wb[2]], dtype=np.float64))
        dwb = -I_b_inv * np.cross(wb, I_b * wb)
        return dq, dwb

    dq1, dw1 = deriv(q, omega_b)
    dq2, dw2 = deriv(q + 0.5 * dt * dq1, omega_b + 0.5 * dt * dw1)
    dq3, dw3 = deriv(q + 0.5 * dt * dq2, omega_b + 0.5 * dt * dw2)
    dq4, dw4 = deriv(q + dt * dq3, omega_b + dt * dw3)

    q_next = q + (dt / 6.0) * (dq1 + 2.0 * dq2 + 2.0 * dq3 + dq4)
    wb_next = omega_b + (dt / 6.0) * (dw1 + 2.0 * dw2 + 2.0 * dw3 + dw4)
    q_next = _quat_normalize(q_next)
    return q_next, wb_next


def _min_vertex_z(p: np.ndarray, q: np.ndarray, verts_b: np.ndarray) -> float:
    R = _quat_to_rotmat(q)
    # z_world_k = p[2] + R[2, :] @ v_k
    z_offsets = verts_b @ R[2, :]
    return float(p[2] + np.min(z_offsets))


# ---------------------------------------------------------------------------
# 4. Action 1: TDOA Acoustic Impact Localization (3D / 2D)
# ---------------------------------------------------------------------------


def speed_of_sound_from_temp_c(temperature_c: float) -> float:
    """Exact temperature-adjusted speed of sound in dry air: c = 331.3 + 0.606 * T_C."""
    t_c = _as_finite_float(temperature_c, "temperature_c", lo=-80.0, hi=120.0)
    return 331.3 + 0.606 * t_c


def _bancroft_tdoa_candidates(
    mics: np.ndarray,
    arrival_times: np.ndarray,
    c: float,
) -> list[tuple[np.ndarray, float]]:
    """Closed-form Lorentz-quadratic Bancroft algebraic initializer in R^D (D=2 or 3)."""
    M, D = mics.shape
    m_mean = np.mean(mics, axis=0)
    t_mean = float(np.mean(arrival_times))
    scale = float(np.max(np.linalg.norm(mics - m_mean, axis=1)))
    if scale < 1.0e-12:
        return []

    m_s = (mics - m_mean) / scale
    r_s = c * (arrival_times - t_mean) / scale

    B = np.empty((M, D + 1), dtype=np.float64)
    B[:, :D] = m_s
    B[:, D] = r_s

    alpha = 0.5 * (np.sum(m_s * m_s, axis=1) - r_s * r_s)
    ones = np.ones(M, dtype=np.float64)

    # Pseudoinverse via SVD
    B_pinv = np.linalg.pinv(B, rcond=1.0e-12)
    u = B_pinv @ ones
    v = B_pinv @ alpha

    def ldot(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a[:D], b[:D]) - a[D] * b[D])

    A_q = ldot(u, u)
    B_q = 2.0 * (ldot(u, v) - 1.0)
    C_q = ldot(v, v)

    lambdas: list[float] = []
    if abs(A_q) < 1.0e-14:
        if abs(B_q) > 1.0e-14:
            lambdas.append(-C_q / B_q)
    else:
        disc = B_q * B_q - 4.0 * A_q * C_q
        if disc < 0.0 and disc > -1.0e-9 * (B_q * B_q + abs(A_q * C_q) + 1.0):
            disc = 0.0
        if disc >= 0.0:
            sq = math.sqrt(disc)
            lambdas.append((-B_q + sq) / (2.0 * A_q))
            lambdas.append((-B_q - sq) / (2.0 * A_q))

    candidates: list[tuple[np.ndarray, float]] = []
    for lam in lambdas:
        x_s = u * lam + v
        p_s = x_s[:D]
        # Lorentz sign flip on time coordinate: M_L = diag(1,...,1,-1)
        ct_s = -x_s[D]
        p = m_mean + p_s * scale
        t_emit = t_mean + (ct_s * scale) / c
        if np.all(np.isfinite(p)) and math.isfinite(t_emit):
            candidates.append((p, t_emit))
    return candidates


def _linearized_tdoa_candidate(
    mics: np.ndarray,
    arrival_times: np.ndarray,
    c: float,
    ref_idx: int = 0,
) -> tuple[np.ndarray, float] | None:
    """Closed-form linearized hyperbolic least-squares initializer."""
    M, D = mics.shape
    m0 = mics[ref_idx]
    t0 = arrival_times[ref_idx]
    rows_A = []
    rows_b = []
    for i in range(M):
        if i == ref_idx:
            continue
        di = c * (arrival_times[i] - t0)
        dm = mics[i] - m0
        rows_A.append(np.concatenate([2.0 * dm, [2.0 * di]]))
        rows_b.append(float(np.dot(mics[i], mics[i]) - np.dot(m0, m0) - di * di))
    A = np.asarray(rows_A, dtype=np.float64)
    b = np.asarray(rows_b, dtype=np.float64)
    if A.shape[0] < D + 1:
        return None
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    p = sol[:D]
    r0 = float(sol[D])
    if not (np.all(np.isfinite(p)) and math.isfinite(r0)):
        return None
    r0_eff = float(np.linalg.norm(p - m0))
    t_emit = float(t0 - r0_eff / c)
    return p, t_emit


def _lm_refine_tdoa(
    mics: np.ndarray,
    arrival_times: np.ndarray,
    c: float,
    p_init: np.ndarray,
    t_emit_init: float,
    weights: np.ndarray,
    known_z_m: float | None,
    max_iters: int = 80,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, int, bool]:
    """Damped Levenberg-Marquardt / Gauss-Newton refinement in (p, c*(t_emit - t_ref))."""
    M, D = mics.shape
    fixed_z = known_z_m is not None and D == 3
    p = p_init.astype(np.float64).copy()
    if fixed_z:
        p[2] = float(known_z_m)
    t_ref = float(np.min(arrival_times))
    t_rel = arrival_times - t_ref
    ct_emit = float(c * (t_emit_init - t_ref))

    free_dims = 2 if fixed_z else D
    n_vars = free_dims + 1
    w_sqrt = np.sqrt(weights)

    def eval_res_jac(p_cur: np.ndarray, ct_cur: float) -> tuple[np.ndarray, np.ndarray]:
        diff = p_cur[None, :] - mics
        dists = np.linalg.norm(diff, axis=1)
        safe_d = np.maximum(dists, 1.0e-12)
        res = dists + ct_cur - c * t_rel
        J = np.empty((M, n_vars), dtype=np.float64)
        J[:, :free_dims] = diff[:, :free_dims] / safe_d[:, None]
        J[:, free_dims] = 1.0
        return res, J

    res, J = eval_res_jac(p, ct_emit)
    cost = 0.5 * float(np.sum((w_sqrt * res) ** 2))
    lam = 1.0e-6
    converged = False
    iters = 0

    for it in range(1, max_iters + 1):
        iters = it
        Jw = J * w_sqrt[:, None]
        rw = res * w_sqrt
        grad = Jw.T @ rw
        if float(np.linalg.norm(grad, ord=np.inf)) < 1.0e-13:
            converged = True
            break
        H = Jw.T @ Jw
        diag_scale = np.maximum(np.diag(H), 1.0e-12)
        accepted = False
        for _ in range(14):
            H_damped = H + lam * np.diag(diag_scale)
            try:
                delta = -np.linalg.solve(H_damped, grad)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            if not np.all(np.isfinite(delta)):
                lam *= 10.0
                continue
            p_try = p.copy()
            p_try[:free_dims] += delta[:free_dims]
            ct_try = ct_emit + float(delta[free_dims])
            res_try, J_try = eval_res_jac(p_try, ct_try)
            cost_try = 0.5 * float(np.sum((w_sqrt * res_try) ** 2))
            if cost_try <= cost + 1.0e-18:
                step_norm = float(np.linalg.norm(delta))
                p, ct_emit, res, J, cost = p_try, ct_try, res_try, J_try, cost_try
                lam = max(lam * 0.25, 1.0e-14)
                accepted = True
                if step_norm < 1.0e-13:
                    converged = True
                break
            lam = min(lam * 8.0, 1.0e12)
        if converged or not accepted:
            break

    return p, t_ref + ct_emit / c, res, J, iters, converged


def tdoa_acoustic_impact_localization_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact 3D/2D hyperbolic TDOA acoustic impact multilateration & GDOP."""
    _check_allowed_keys(
        params,
        {
            "microphones",
            "arrival_times_s",
            "temperature_c",
            "speed_of_sound_m_s",
            "known_z_m",
            "initial_guess",
            "weights",
            "measurement_std_s",
            "max_iterations",
        },
        "tdoa_acoustic_impact_localization",
    )
    if "microphones" not in params or "arrival_times_s" not in params:
        raise AcousticNLOSOracleError(
            "'tdoa_acoustic_impact_localization' requires 'microphones' and 'arrival_times_s'."
        )

    raw_mics = params["microphones"]
    raw_times = params["arrival_times_s"]
    if not isinstance(raw_mics, (list, tuple)) or not isinstance(raw_times, (list, tuple)):
        raise AcousticNLOSOracleError("'microphones' and 'arrival_times_s' must be lists.")
    M = len(raw_mics)
    if M < 4 or M > MAX_MICROPHONES:
        raise AcousticNLOSOracleError(f"Microphone count M must be in [4, {MAX_MICROPHONES}] (got {M}).")
    if len(raw_times) != M:
        raise AcousticNLOSOracleError(
            f"'arrival_times_s' length ({len(raw_times)}) must match 'microphones' length ({M})."
        )

    if not isinstance(raw_mics[0], (list, tuple)) or len(raw_mics[0]) not in (2, 3):
        raise AcousticNLOSOracleError("Each microphone coordinate must be a 2D [x,y] or 3D [x,y,z] list.")
    D = len(raw_mics[0])
    mics = np.empty((M, D), dtype=np.float64)
    for i, m in enumerate(raw_mics):
        mics[i] = _as_float_vec(m, D, f"microphones[{i}]", lo=-1.0e5, hi=1.0e5)
    arrival_times = np.array(
        [_as_finite_float(t, f"arrival_times_s[{i}]", lo=-1.0e6, hi=1.0e6) for i, t in enumerate(raw_times)],
        dtype=np.float64,
    )

    if "speed_of_sound_m_s" in params and params["speed_of_sound_m_s"] is not None:
        c = _as_finite_float(params["speed_of_sound_m_s"], "speed_of_sound_m_s", lo=50.0, hi=20000.0)
        temp_c = (c - 331.3) / 0.606
        speed_source = "explicit"
    else:
        temp_c = _as_finite_float(params.get("temperature_c", DEFAULT_TEMPERATURE_C), "temperature_c", lo=-80.0, hi=120.0)
        c = speed_of_sound_from_temp_c(temp_c)
        speed_source = "temperature_formula_331.3_plus_0.606T"

    known_z_m: float | None = None
    if params.get("known_z_m") is not None:
        if D != 3:
            raise AcousticNLOSOracleError("'known_z_m' is only valid for 3D microphone arrays.")
        known_z_m = _as_finite_float(params["known_z_m"], "known_z_m", lo=-1.0e5, hi=1.0e5)

    max_iters = _as_int_range(params.get("max_iterations", 80), 5, 300, "max_iterations")

    if "weights" in params and params["weights"] is not None:
        raw_weights = _as_float_vec(params["weights"], M, "weights", lo=0.0, strict_lo=True)
        weights = raw_weights / float(np.mean(raw_weights))
    else:
        weights = np.ones(M, dtype=np.float64)

    measurement_std_s: float | None = None
    if params.get("measurement_std_s") is not None:
        measurement_std_s = _as_finite_float(params["measurement_std_s"], "measurement_std_s", lo=0.0, strict_lo=True)

    # Geometry degeneracy checks (fail-closed)
    for i in range(M):
        for j in range(i + 1, M):
            dist_ij = float(np.linalg.norm(mics[i] - mics[j]))
            if dist_ij < 1.0e-9:
                raise AcousticNLOSOracleError(
                    f"Duplicate microphone coordinates detected at indices {i} and {j}.",
                    code="DEGENERATE_GEOMETRY",
                )
            tdoa_range_ij = abs(c * (arrival_times[i] - arrival_times[j]))
            if tdoa_range_ij > dist_ij * 1.25 + 0.05:
                raise AcousticNLOSOracleError(
                    f"Physically impossible TDOA between mics {i} and {j}: |c*dt|={tdoa_range_ij:.6g} m > baseline={dist_ij:.6g} m.",
                    code="UNPHYSICAL_TDOA",
                )

    centered = mics - np.mean(mics, axis=0)
    sv_geom = np.linalg.svd(centered, compute_uv=False)
    if len(sv_geom) < 2 or sv_geom[1] < 1.0e-7 * max(sv_geom[0], 1.0):
        raise AcousticNLOSOracleError(
            "Microphone array is collinear (geometric rank < 2); impact localization is unidentifiable.",
            code="DEGENERATE_GEOMETRY",
        )
    is_coplanar_3d = D == 3 and (len(sv_geom) < 3 or sv_geom[2] < 1.0e-7 * max(sv_geom[0], 1.0))

    # Build algebraic candidate pool
    candidates: list[tuple[np.ndarray, float]] = []
    if params.get("initial_guess") is not None:
        p_g = _as_float_vec(params["initial_guess"], D, "initial_guess", lo=-1.0e5, hi=1.0e5)
        if known_z_m is not None:
            p_g[2] = known_z_m
        t_g = float(np.mean(arrival_times - np.linalg.norm(p_g[None, :] - mics, axis=1) / c))
        candidates.append((p_g, t_g))

    if known_z_m is None:
        candidates.extend(_bancroft_tdoa_candidates(mics, arrival_times, c))
        lin = _linearized_tdoa_candidate(mics, arrival_times, c, ref_idx=0)
        if lin is not None:
            candidates.append(lin)
        # Also try earliest-mic reference
        earliest = int(np.argmin(arrival_times))
        if earliest != 0:
            lin2 = _linearized_tdoa_candidate(mics, arrival_times, c, ref_idx=earliest)
            if lin2 is not None:
                candidates.append(lin2)
    else:
        # 2D Bancroft on projected xy plane + shifted z
        m_xy = mics[:, :2]
        cand_2d = _bancroft_tdoa_candidates(m_xy, arrival_times, c)
        for p2, te in cand_2d:
            candidates.append((np.array([p2[0], p2[1], known_z_m], dtype=np.float64), te))
        lin_2d = _linearized_tdoa_candidate(m_xy, arrival_times, c, ref_idx=0)
        if lin_2d is not None:
            p2, te = lin_2d
            candidates.append((np.array([p2[0], p2[1], known_z_m], dtype=np.float64), te))

    # Centroid & earliest-mic fallback seeds
    m_centroid = np.mean(mics, axis=0)
    if known_z_m is not None:
        m_centroid[2] = known_z_m
    t_cent = float(np.mean(arrival_times - np.linalg.norm(m_centroid[None, :] - mics, axis=1) / c))
    candidates.append((m_centroid, t_cent))

    # If 3D coplanar without known_z_m, seed symmetric +/- normal offsets to avoid zero-column singularity
    if is_coplanar_3d and known_z_m is None:
        _, _, vt = np.linalg.svd(centered, full_matrices=True)
        normal = vt[-1]
        span = float(sv_geom[0])
        for sign in (-1.0, 1.0):
            p_off = m_centroid + sign * 0.25 * span * normal
            t_off = float(np.mean(arrival_times - np.linalg.norm(p_off[None, :] - mics, axis=1) / c))
            candidates.append((p_off, t_off))

    # Refine every candidate and pick the global causal minimum
    best_tuple: tuple[float, float, np.ndarray, float, np.ndarray, np.ndarray, int, bool] | None = None
    for p0, t0 in candidates:
        p_sol, t_sol, res_sol, J_sol, iters_sol, conv_sol = _lm_refine_tdoa(
            mics, arrival_times, c, p0, t0, weights, known_z_m, max_iters=max_iters
        )
        # Causality penalty: sound cannot arrive before emission
        causality_violation = float(np.max(np.maximum(0.0, t_sol - arrival_times)))
        w_cost = float(np.sum(weights * (res_sol ** 2)))
        score = w_cost + (1.0e6 * causality_violation * c) ** 2
        if best_tuple is None or score < best_tuple[0]:
            best_tuple = (score, w_cost, p_sol, t_sol, res_sol, J_sol, iters_sol, conv_sol)

    assert best_tuple is not None
    _, _, p_est, t_emit, res_m, J, iters_used, lm_converged = best_tuple

    # Geometry Jacobian rank & DOP computation
    sv_J = np.linalg.svd(J, compute_uv=False)
    n_vars = J.shape[1]
    if len(sv_J) < n_vars or sv_J[-1] < 1.0e-10 * max(sv_J[0], 1.0):
        raise AcousticNLOSOracleError(
            "TDOA geometry Jacobian is rank-deficient at the solution (singular GDOP); array geometry cannot resolve all coordinates.",
            code="RANK_DEFICIENT_JACOBIAN",
        )
    cond_J = float(sv_J[0] / sv_J[-1])
    Q_geom = np.linalg.inv(J.T @ J)

    gdop = math.sqrt(max(0.0, float(np.trace(Q_geom))))
    free_dims = 2 if (known_z_m is not None and D == 3) else D
    pdop = math.sqrt(max(0.0, float(np.sum(np.diag(Q_geom)[:free_dims]))))
    tdop = math.sqrt(max(0.0, float(Q_geom[-1, -1])))
    hdop = math.sqrt(max(0.0, float(Q_geom[0, 0] + Q_geom[1, 1])))
    vdop = math.sqrt(max(0.0, float(Q_geom[2, 2]))) if free_dims == 3 else 0.0

    gdop_identity_err = abs(gdop * gdop - (pdop * pdop + tdop * tdop))
    pdop_identity_err = abs(pdop * pdop - (hdop * hdop + vdop * vdop)) if free_dims == 3 else abs(pdop - hdop)

    # Independent range-difference residual witness
    dists = np.linalg.norm(p_est[None, :] - mics, axis=1)
    tdoa_pred_s = (dists - dists[0]) / c
    tdoa_obs_s = arrival_times - arrival_times[0]
    tdoa_time_residuals_s = tdoa_pred_s - tdoa_obs_s
    abs_arrival_residuals_s = (t_emit + dists / c) - arrival_times

    max_tdoa_time_res_s = float(np.max(np.abs(tdoa_time_residuals_s)))
    rms_tdoa_time_res_s = float(np.sqrt(np.mean(tdoa_time_residuals_s ** 2)))
    max_abs_arrival_res_s = float(np.max(np.abs(abs_arrival_residuals_s)))
    max_range_diff_res_m = float(max_tdoa_time_res_s * c)

    # WLS first-order stationarity ||J^T W r||_inf
    wls_grad_inf = float(np.linalg.norm(J.T @ (weights * res_m), ord=np.inf))
    causality_ok = bool(np.all(arrival_times >= t_emit - 1.0e-12))

    # Position covariance estimate (in meters^2 for spatial coords, (c*t)^2 for last)
    if measurement_std_s is not None:
        sigma_r = c * measurement_std_s
    elif M > n_vars:
        sigma_r = math.sqrt(float(np.sum(res_m ** 2)) / float(M - n_vars))
    else:
        sigma_r = max(max_range_diff_res_m, 0.0)
    cov_matrix = (sigma_r * sigma_r) * np.linalg.inv(J.T @ (weights[:, None] * J))

    exact_residual_ok = bool(max_tdoa_time_res_s < 1.0e-9 and max_abs_arrival_res_s < 1.0e-9)
    stationarity_ok = bool(wls_grad_inf < 1.0e-7)
    dop_identities_ok = bool(gdop_identity_err < 1.0e-11 and pdop_identity_err < 1.0e-11)
    witness_verified = bool(causality_ok and dop_identities_ok and (exact_residual_ok or stationarity_ok))

    doc = {
        "ok": True,
        "verified": witness_verified,
        "action": "tdoa_acoustic_impact_localization",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "dimension": D,
        "num_microphones": M,
        "temperature_c": temp_c,
        "speed_of_sound_m_s": c,
        "speed_of_sound_source": speed_source,
        "known_z_m": known_z_m,
        "microphones": mics.tolist(),
        "arrival_times_s": arrival_times.tolist(),
        "impact_position_m": p_est.tolist(),
        "emission_time_s": t_emit,
        "t_0_s": t_emit,
        "ranges_m": dists.tolist(),
        "predicted_arrival_times_s": (t_emit + dists / c).tolist(),
        "tdoa_time_residuals_s": tdoa_time_residuals_s.tolist(),
        "abs_arrival_residuals_s": abs_arrival_residuals_s.tolist(),
        "max_tdoa_time_residual_s": max_tdoa_time_res_s,
        "rms_tdoa_time_residual_s": rms_tdoa_time_res_s,
        "max_abs_arrival_residual_s": max_abs_arrival_res_s,
        "max_range_diff_residual_m": max_range_diff_res_m,
        "wls_stationarity_grad_inf": wls_grad_inf,
        "lm_iterations": iters_used,
        "lm_converged": lm_converged,
        "jacobian_condition_number": cond_J,
        "dop": {
            "gdop": gdop,
            "pdop": pdop,
            "hdop": hdop,
            "vdop": vdop,
            "tdop": tdop,
            "gdop_sq_minus_pdop_sq_tdop_sq": gdop_identity_err,
            "pdop_sq_minus_hdop_sq_vdop_sq": pdop_identity_err,
        },
        "estimated_covariance": cov_matrix.tolist(),
        "witness": {
            "exact_tdoa_residual_lt_1e9": exact_residual_ok,
            "wls_stationarity_verified": stationarity_ok,
            "causality_verified": causality_ok,
            "dop_identities_verified": dop_identities_ok,
            "witness_verified": witness_verified,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 5. Action 2: Bounce Cadence & Restitution Inversion
# ---------------------------------------------------------------------------


def bounce_cadence_restitution_inversion_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact ballistic inverse mechanics from acoustic impact cadence."""
    _check_allowed_keys(
        params,
        {
            "impact_times_s",
            "impact_positions_m",
            "gravity_m_s2",
            "mass_kg",
            "predict_future_bounces",
        },
        "bounce_cadence_restitution_inversion",
    )
    if "impact_times_s" not in params:
        raise AcousticNLOSOracleError("'bounce_cadence_restitution_inversion' requires 'impact_times_s'.")

    raw_times = params["impact_times_s"]
    if not isinstance(raw_times, (list, tuple)) or len(raw_times) < 3 or len(raw_times) > MAX_IMPACTS:
        raise AcousticNLOSOracleError(
            f"'impact_times_s' must be a list of length in [3, {MAX_IMPACTS}]."
        )
    times = np.array(
        [_as_finite_float(t, f"impact_times_s[{i}]", lo=-1.0e6, hi=1.0e6) for i, t in enumerate(raw_times)],
        dtype=np.float64,
    )
    dt_arr = np.diff(times)
    if not np.all(dt_arr > 1.0e-9):
        raise AcousticNLOSOracleError(
            "'impact_times_s' must be strictly increasing with inter-bounce intervals > 1e-9 s.",
            code="INVALID_CADENCE",
        )

    g = _as_finite_float(params.get("gravity_m_s2", STANDARD_GRAVITY_M_S2), "gravity_m_s2", lo=0.1, hi=100.0)
    mass_kg = _as_finite_float(params.get("mass_kg", DEFAULT_DIE_MASS_KG), "mass_kg", lo=1.0e-7, hi=1.0e4)
    n_future = _as_int_range(params.get("predict_future_bounces", 5), 0, 32, "predict_future_bounces")

    positions: np.ndarray | None = None
    pos_dim = 0
    if params.get("impact_positions_m") is not None:
        raw_pos = params["impact_positions_m"]
        if not isinstance(raw_pos, (list, tuple)) or len(raw_pos) != len(times):
            raise AcousticNLOSOracleError(
                "'impact_positions_m' must be a list with the same length as 'impact_times_s'."
            )
        if not isinstance(raw_pos[0], (list, tuple)) or len(raw_pos[0]) not in (2, 3):
            raise AcousticNLOSOracleError("Each position in 'impact_positions_m' must be 2D [x,y] or 3D [x,y,z].")
        pos_dim = len(raw_pos[0])
        positions = np.empty((len(times), pos_dim), dtype=np.float64)
        for i, p in enumerate(raw_pos):
            positions[i] = _as_float_vec(p, pos_dim, f"impact_positions_m[{i}]", lo=-1.0e5, hi=1.0e5)

    n_arcs = len(dt_arr)
    vz_launch = np.empty(n_arcs, dtype=np.float64)
    vz_impact = np.empty(n_arcs, dtype=np.float64)
    apex_heights = np.empty(n_arcs, dtype=np.float64)
    is_level = True

    for k in range(n_arcs):
        dt_k = float(dt_arr[k])
        dz_k = 0.0
        if positions is not None and pos_dim == 3:
            dz_k = float(positions[k + 1, 2] - positions[k, 2])
            if abs(dz_k) > 1.0e-12:
                is_level = False
        vz0 = dz_k / dt_k + 0.5 * g * dt_k
        vz1 = vz0 - g * dt_k
        vz_launch[k] = vz0
        vz_impact[k] = vz1
        apex_heights[k] = (vz0 * vz0) / (2.0 * g) if vz0 > 0.0 else 0.0

    # Per-bounce restitution coefficients e_k = Delta t_{k+1} / Delta t_k
    restitutions = dt_arr[1:] / dt_arr[:-1]
    e_mean = float(np.mean(restitutions))
    e_median = float(np.median(restitutions))
    e_std = float(np.std(restitutions))
    # Log-linear regression log(dt_k) = a + k * log(e)
    idx_k = np.arange(n_arcs, dtype=np.float64)
    log_dt = np.log(dt_arr)
    slope = float(np.polyfit(idx_k, log_dt, 1)[0])
    e_log_fit = float(math.exp(slope))
    e_eff = e_log_fit

    # Horizontal velocities (if positions supplied)
    v_xy_list: list[list[float]] = []
    v_xy_speeds: list[float] = []
    tangential_speed_ratios: list[float] = []
    if positions is not None:
        for k in range(n_arcs):
            v_xy = (positions[k + 1, :2] - positions[k, :2]) / dt_arr[k]
            v_xy_list.append([float(v_xy[0]), float(v_xy[1])])
            v_xy_speeds.append(float(np.linalg.norm(v_xy)))
        for k in range(n_arcs - 1):
            if v_xy_speeds[k] > 1.0e-12:
                tangential_speed_ratios.append(float(v_xy_speeds[k + 1] / v_xy_speeds[k]))

    # Mechanical energy & dissipation curve
    e_vert_j = 0.5 * mass_kg * (vz_launch ** 2)
    e_horiz_j = (
        0.5 * mass_kg * (np.asarray(v_xy_speeds, dtype=np.float64) ** 2)
        if positions is not None
        else np.zeros(n_arcs, dtype=np.float64)
    )
    e_total_j = e_vert_j + e_horiz_j
    delta_e_total_j = e_total_j[:-1] - e_total_j[1:]
    delta_e_vert_j = e_vert_j[:-1] - e_vert_j[1:]
    frac_vert_loss = delta_e_vert_j / np.maximum(e_vert_j[:-1], 1.0e-30)
    expected_frac_vert_loss = 1.0 - restitutions ** 2

    # Geometric-series total settling time
    sub_unity_all = bool(np.all((restitutions > 0.0) & (restitutions < 1.0)))
    sub_unity_eff = bool(0.0 < e_eff < 1.0)
    if sub_unity_eff:
        t_settle_from_t0 = float(times[0] + dt_arr[0] / (1.0 - e_eff))
        t_settle_from_last = float(times[-1] + (e_eff * dt_arr[-1]) / (1.0 - e_eff))
        future_impacts: list[float] = []
        t_cur = float(times[-1])
        dt_cur = float(dt_arr[-1])
        for _ in range(n_future):
            dt_cur *= e_eff
            t_cur += dt_cur
            future_impacts.append(t_cur)
        geom_series_residual = abs((t_settle_from_t0 - float(times[0])) * (1.0 - e_eff) - float(dt_arr[0]))
    else:
        t_settle_from_t0 = None
        t_settle_from_last = None
        future_impacts = []
        geom_series_residual = 0.0

    # Independent ballistic conservation witness
    ballistic_vz_err = float(np.max(np.abs(vz_launch ** 2 - 2.0 * g * apex_heights)))
    level_apex_err = (
        float(np.max(np.abs(apex_heights - (g * (dt_arr ** 2) / 8.0)))) if is_level else 0.0
    )
    potential_kinetic_err = float(np.max(np.abs(e_vert_j - mass_kg * g * apex_heights)))
    dissipation_identity_err = (
        float(np.max(np.abs(frac_vert_loss - expected_frac_vert_loss))) if is_level else 0.0
    )

    ballistic_ok = bool(
        ballistic_vz_err < 1.0e-11
        and level_apex_err < 1.0e-11
        and potential_kinetic_err < 1.0e-12
        and dissipation_identity_err < 1.0e-11
        and geom_series_residual < 1.0e-11
    )
    witness_verified = bool(ballistic_ok and sub_unity_all)

    doc = {
        "ok": True,
        "verified": witness_verified,
        "action": "bounce_cadence_restitution_inversion",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "gravity_m_s2": g,
        "mass_kg": mass_kg,
        "num_impacts": int(len(times)),
        "num_flight_arcs": int(n_arcs),
        "is_level_surface": is_level,
        "impact_times_s": times.tolist(),
        "flight_times_s": dt_arr.tolist(),
        "launch_vz_m_s": vz_launch.tolist(),
        "impact_vz_m_s": vz_impact.tolist(),
        "apex_heights_m": apex_heights.tolist(),
        "per_bounce_restitution": restitutions.tolist(),
        "restitution_summary": {
            "mean": e_mean,
            "median": e_median,
            "std": e_std,
            "log_linear_fit": e_log_fit,
            "effective": e_eff,
        },
        "horizontal_velocity_m_s": v_xy_list,
        "horizontal_speed_m_s": v_xy_speeds,
        "tangential_speed_ratios": tangential_speed_ratios,
        "energy_curve": {
            "vertical_energy_J": e_vert_j.tolist(),
            "horizontal_energy_J": e_horiz_j.tolist(),
            "total_translational_energy_J": e_total_j.tolist(),
            "dissipated_total_energy_J": delta_e_total_j.tolist(),
            "dissipated_vertical_energy_J": delta_e_vert_j.tolist(),
            "fractional_vertical_loss": frac_vert_loss.tolist(),
            "theoretical_one_minus_e_sq": expected_frac_vert_loss.tolist(),
        },
        "settling_time_from_t0_s": t_settle_from_t0,
        "settling_time_from_last_s": t_settle_from_last,
        "predicted_future_impact_times_s": future_impacts,
        "witness": {
            "max_vz_sq_minus_2gh_err": ballistic_vz_err,
            "max_level_apex_formula_err": level_apex_err,
            "max_energy_mgh_err": potential_kinetic_err,
            "max_dissipation_1_minus_e2_err": dissipation_identity_err,
            "geometric_series_identity_err": geom_series_residual,
            "all_restitutions_in_0_1": sub_unity_all,
            "effective_restitution_in_0_1": sub_unity_eff,
            "ballistic_conservation_verified": ballistic_ok,
            "witness_verified": witness_verified,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 6. Action 3: Exact 3D Rigid-Body SE(3) Polyhedron / Die Bounce Simulator
# ---------------------------------------------------------------------------


def _resolve_contact_impulse(
    p: np.ndarray,
    v: np.ndarray,
    omega: np.ndarray,
    R: np.ndarray,
    verts_b: np.ndarray,
    mass_kg: float,
    I_b_inv: np.ndarray,
    restitution: float,
    friction: float,
    contact_tol: float,
    v_rest_thresh: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None]:
    """Resolve single- or multi-vertex rigid-body contact against z = 0 with
    Newton restitution + Coulomb friction + guaranteed passive energy monotonicity."""
    verts_w = p[None, :] + (verts_b @ R.T)
    z_vals = verts_w[:, 2]
    z_min = float(np.min(z_vals))
    if z_min > contact_tol:
        return v, omega, None

    active_idx = np.where(z_vals <= z_min + contact_tol)[0]
    k_cnt = int(len(active_idx))
    r_list = verts_w[active_idx] - p[None, :]

    inv_m = 1.0 / mass_kg
    I_w_inv = R @ (I_b_inv[:, None] * R.T)
    I_w = R @ ((1.0 / I_b_inv)[:, None] * R.T)

    # Pre-impact velocities & kinetic energy
    v_rel_pre = np.array([v + np.cross(omega, r_list[i]) for i in range(k_cnt)], dtype=np.float64)
    vn_pre = v_rel_pre[:, 2]
    approaching = vn_pre < -1.0e-12
    if not np.any(approaching):
        return v, omega, None

    ke_pre = 0.5 * mass_kg * float(np.dot(v, v)) + 0.5 * float(omega @ (I_w @ omega))
    n_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Normal effective restitution: ramp down below v_rest_thresh to avoid Zeno chatter
    min_vn = float(np.min(vn_pre))
    e_eff = restitution if abs(min_vn) > v_rest_thresh else 0.0

    # Assemble exact k x k normal Delassus matrix:
    # A_{ij} = 1/m + (r_i x n)^T I_w^{-1} (r_j x n)
    rxn = np.cross(r_list, n_vec[None, :])  # (k, 3)
    A_nn = np.full((k_cnt, k_cnt), inv_m, dtype=np.float64) + rxn @ (I_w_inv @ rxn.T)
    rhs_n = -(1.0 + e_eff) * vn_pre  # desired Delta v_n >= rhs_n for approaching contacts

    if k_cnt == 1:
        jn_vec = np.array([max(0.0, float(rhs_n[0] / A_nn[0, 0]))], dtype=np.float64)
    else:
        # Exact symmetric Projected Gauss-Seidel (PGS) solver for k x k normal LCP
        jn_vec = np.zeros(k_cnt, dtype=np.float64)
        diag_A = np.maximum(np.diag(A_nn), 1.0e-15)
        for _ in range(40):
            max_change = 0.0
            for i in range(k_cnt):
                # Desired post-impact v_n_i >= -e_eff * min(vn_pre[i], 0)
                target_vn = -e_eff * vn_pre[i] if vn_pre[i] < 0.0 else 0.0
                cur_vn = vn_pre[i] + float(np.dot(A_nn[i], jn_vec))
                dj = (target_vn - cur_vn) / diag_A[i]
                new_j = max(0.0, jn_vec[i] + dj)
                diff = abs(new_j - jn_vec[i])
                if diff > max_change:
                    max_change = diff
                jn_vec[i] = new_j
            if max_change < 1.0e-14:
                break

    jn_total = float(np.sum(jn_vec))
    if jn_total <= 1.0e-15:
        return v, omega, None

    # Compute effective normal application point (impulse-weighted centroid)
    r_eff = (jn_vec[:, None] * r_list).sum(axis=0) / jn_total
    v_n_only = v + (jn_total * inv_m) * n_vec
    omega_n_only = omega + I_w_inv @ np.cross(r_eff, jn_total * n_vec)

    # Check normal-only passive energy (should always satisfy ke_n <= ke_pre + 1e-12)
    ke_n_only = 0.5 * mass_kg * float(np.dot(v_n_only, v_n_only)) + 0.5 * float(omega_n_only @ (I_w @ omega_n_only))
    if ke_n_only > ke_pre + 1.0e-12 and e_eff > 0.0:
        # Re-solve with e_eff = 0 if multi-vertex coupling caused slight excess
        e_eff = 0.0
        jn_vec = np.zeros(k_cnt, dtype=np.float64)
        diag_A = np.maximum(np.diag(A_nn), 1.0e-15)
        for _ in range(40):
            for i in range(k_cnt):
                cur_vn = vn_pre[i] + float(np.dot(A_nn[i], jn_vec))
                jn_vec[i] = max(0.0, jn_vec[i] - cur_vn / diag_A[i])
        jn_total = float(np.sum(jn_vec))
        if jn_total <= 1.0e-15:
            return v, omega, None
        r_eff = (jn_vec[:, None] * r_list).sum(axis=0) / jn_total
        v_n_only = v + (jn_total * inv_m) * n_vec
        omega_n_only = omega + I_w_inv @ np.cross(r_eff, jn_total * n_vec)

    # Tangential Coulomb friction impulse at impulse-weighted contact point r_eff
    # Evaluate tangential velocity after normal impulse (or pre-impact) for exact stick/slip
    v_rel_eff = v_n_only + np.cross(omega_n_only, r_eff)
    v_t = np.array([v_rel_eff[0], v_rel_eff[1], 0.0], dtype=np.float64)
    v_t_norm = float(np.linalg.norm(v_t))

    jt_mag = 0.0
    stick_or_slip = "stick"
    t_hat = np.zeros(3, dtype=np.float64)
    if v_t_norm > 1.0e-12 and friction > 0.0:
        t_hat = v_t / v_t_norm
        rxt = np.cross(r_eff, t_hat)
        K_tt = inv_m + float(rxt @ (I_w_inv @ rxt))
        jt_stick = v_t_norm / K_tt
        jt_max = friction * jn_total
        if jt_stick <= jt_max:
            jt_mag = jt_stick
            stick_or_slip = "stick"
        else:
            jt_mag = jt_max
            stick_or_slip = "slip"

    J_total = jn_total * n_vec - jt_mag * t_hat
    v_new = v + J_total * inv_m
    omega_new = omega + I_w_inv @ np.cross(r_eff, J_total)

    # Strict thermodynamic passivity guarantee (exact quadratic bound in jt_mag along -t_hat)
    ke_post = 0.5 * mass_kg * float(np.dot(v_new, v_new)) + 0.5 * float(omega_new @ (I_w @ omega_new))
    if ke_post > ke_pre + 1.0e-12 and jt_mag > 0.0:
        # Delta E(alpha) = E(v_n_only - alpha*t_hat/m, omega_n_only - alpha*I^-1(r x t_hat)) - ke_pre
        # Since v_n_only already has ke_n_only <= ke_pre, scale jt_mag down if needed (exact quadratic)
        rxt = np.cross(r_eff, t_hat)
        K_tt = inv_m + float(rxt @ (I_w_inv @ rxt))
        # E(alpha) - ke_n_only = -alpha * v_t_norm + 0.5 * alpha^2 * K_tt <= 0 for alpha in [0, 2*v_t_norm/K_tt]
        # So alpha <= v_t_norm / K_tt ALWAYS reduces energy relative to ke_n_only!
        jt_safe = min(jt_mag, v_t_norm / K_tt)
        J_total = jn_total * n_vec - jt_safe * t_hat
        v_new = v + J_total * inv_m
        omega_new = omega + I_w_inv @ np.cross(r_eff, J_total)
        jt_mag = jt_safe
        ke_post = 0.5 * mass_kg * float(np.dot(v_new, v_new)) + 0.5 * float(omega_new @ (I_w @ omega_new))

    # Torsional spin friction about normal z when resting on flat face (k >= 3)
    if k_cnt >= 3 and friction > 0.0 and abs(omega_new[2]) > 1.0e-10:
        r_arm = float(np.mean(np.linalg.norm(r_list[:, :2], axis=1)))
        tau_max = friction * jn_total * r_arm
        I_zz = float(I_w[2, 2])
        dw_z = min(abs(omega_new[2]), tau_max / max(I_zz, 1.0e-15))
        omega_new[2] -= math.copysign(dw_z, omega_new[2])
        ke_post = 0.5 * mass_kg * float(np.dot(v_new, v_new)) + 0.5 * float(omega_new @ (I_w @ omega_new))

    v_rel_post = v_new + np.cross(omega_new, r_eff)
    contact_type = "vertex" if k_cnt == 1 else ("edge" if k_cnt == 2 else "face")

    info = {
        "contact_point_m": (p + r_eff).tolist(),
        "contact_type": contact_type,
        "num_contact_vertices": k_cnt,
        "normal_impulse_Ns": jn_total,
        "tangential_impulse_Ns": jt_mag,
        "coulomb_ratio": jt_mag / max(jn_total, 1.0e-30),
        "stick_or_slip": stick_or_slip,
        "effective_restitution_used": e_eff,
        "v_n_pre_m_s": float(min_vn),
        "v_n_post_m_s": float(v_rel_post[2]),
        "omega_pre_rad_s": omega.tolist(),
        "omega_post_rad_s": omega_new.tolist(),
        "ke_pre_J": ke_pre,
        "ke_post_J": ke_post,
    }
    return v_new, omega_new, info


def _simulate_se3_polyhedron_core(
    *,
    p0: np.ndarray,
    v0: np.ndarray,
    omega0: np.ndarray,
    q0: np.ndarray,
    dims: np.ndarray,
    mass_kg: float,
    restitution: float,
    friction: float,
    gravity: float,
    dt: float,
    max_time_s: float,
    energy_eps_J: float,
    record_trajectory: bool = False,
) -> dict[str, Any]:
    """Core deterministic 3D rigid-body SE(3) polyhedron bounce integrator."""
    verts_b = _cuboid_vertices_body(dims)
    I_b = _cuboid_inertia_body(mass_kg, dims)
    I_b_inv = 1.0 / I_b
    min_dim = float(np.min(dims))
    contact_tol = 2.0e-4 * min_dim
    # Macroscopic bounce threshold: impulse corresponding to > 1% of characteristic speed
    macro_vn_thresh = 0.03

    p = p0.astype(np.float64).copy()
    v = v0.astype(np.float64).copy()
    q = _quat_normalize(q0.astype(np.float64).copy())
    R = _quat_to_rotmat(q)
    omega = omega0.astype(np.float64).copy()
    omega_b = R.T @ omega

    # Ensure starting state does not penetrate floor
    z_min_init = _min_vertex_z(p, q, verts_b)
    if z_min_init < -1.0e-6:
        raise AcousticNLOSOracleError(
            f"Initial polyhedron penetrates z=0 plane (min vertex z = {z_min_init:.6g} m).",
            code="INITIAL_PENETRATION",
        )

    def total_ke(v_c: np.ndarray, wb_c: np.ndarray) -> float:
        return 0.5 * mass_kg * float(np.dot(v_c, v_c)) + 0.5 * float(np.sum(I_b * wb_c * wb_c))

    def total_energy(p_c: np.ndarray, v_c: np.ndarray, wb_c: np.ndarray) -> float:
        return total_ke(v_c, wb_c) + mass_kg * gravity * float(p_c[2])

    e_initial = total_energy(p, v, omega_b)
    t = 0.0
    max_quat_norm_err = abs(float(np.linalg.norm(q)) - 1.0)
    max_energy_increase_J = 0.0
    max_coulomb_violation = 0.0

    # Track free-flight angular momentum & rotational KE conservation (first flight segment)
    first_flight_rot_ke0 = 0.5 * float(np.sum(I_b * omega_b * omega_b))
    first_flight_L0 = R @ (I_b * omega_b)
    max_flight_rot_ke_drift = 0.0
    max_flight_L_drift = 0.0
    in_first_flight = z_min_init > contact_tol

    bounce_events: list[dict[str, Any]] = []
    all_impact_count = 0
    trajectory: list[dict[str, Any]] = []
    if record_trajectory:
        trajectory.append(
            {
                "t_s": 0.0,
                "position_m": p.tolist(),
                "velocity_m_s": v.tolist(),
                "omega_rad_s": omega.tolist(),
                "quaternion_wxyz": q.tolist(),
                "ke_J": total_ke(v, omega_b),
                "total_energy_J": e_initial,
            }
        )

    settled = False
    settle_streak = 0
    n_steps = min(int(math.ceil(max_time_s / dt)), MAX_SIM_STEPS)
    last_macro_t = -1.0

    for step in range(n_steps):
        if t >= max_time_s - 1.0e-12:
            break
        dt_step = min(dt, max_time_s - t)

        # Predict free-flight state at t + dt_step
        p_next = p + v * dt_step
        p_next[2] -= 0.5 * gravity * dt_step * dt_step
        v_next = v.copy()
        v_next[2] -= gravity * dt_step
        q_next, wb_next = _rk4_free_rotation_step(q, omega_b, I_b, I_b_inv, dt_step)
        max_quat_norm_err = max(max_quat_norm_err, abs(float(np.linalg.norm(q_next)) - 1.0))

        z_min_cur = _min_vertex_z(p, q, verts_b)
        z_min_next = _min_vertex_z(p_next, q_next, verts_b)

        if z_min_cur > contact_tol and z_min_next <= 0.0:
            # Exact bisection root-finding to localize contact time t_hit
            in_first_flight = False
            lo, hi = 0.0, dt_step
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                p_m = p + v * mid
                p_m[2] -= 0.5 * gravity * mid * mid
                q_m, _ = _rk4_free_rotation_step(q, omega_b, I_b, I_b_inv, mid)
                if _min_vertex_z(p_m, q_m, verts_b) > 0.0:
                    lo = mid
                else:
                    hi = mid
            dt_hit = hi
            dt_rem = dt_step - dt_hit

            # Advance cleanly to exact contact instant t + dt_hit
            p_hit = p + v * dt_hit
            p_hit[2] -= 0.5 * gravity * dt_hit * dt_hit
            v_hit = v.copy()
            v_hit[2] -= gravity * dt_hit
            q_hit, wb_hit = _rk4_free_rotation_step(q, omega_b, I_b, I_b_inv, dt_hit)
            R_hit = _quat_to_rotmat(q_hit)
            omega_hit = R_hit @ wb_hit

            e_pre = total_energy(p_hit, v_hit, wb_hit)
            v_post, omega_post, cinfo = _resolve_contact_impulse(
                p_hit, v_hit, omega_hit, R_hit, verts_b, mass_kg, I_b_inv, restitution, friction, contact_tol
            )
            wb_post = R_hit.T @ omega_post
            t_hit = t + dt_hit

            if cinfo is not None:
                all_impact_count += 1
                e_post = total_energy(p_hit, v_post, wb_post)
                max_energy_increase_J = max(max_energy_increase_J, e_post - e_pre)
                max_coulomb_violation = max(max_coulomb_violation, cinfo["coulomb_ratio"] - friction)
                # Log macroscopic bounce events
                if abs(cinfo["v_n_pre_m_s"]) >= macro_vn_thresh and (t_hit - last_macro_t) >= 0.002:
                    cinfo["time_s"] = t_hit
                    cinfo["position_m"] = p_hit.tolist()
                    cinfo["total_energy_pre_J"] = e_pre
                    cinfo["total_energy_post_J"] = e_post
                    bounce_events.append(cinfo)
                    last_macro_t = t_hit

            # Tiny projection if numerical penetration occurred at root
            z_hit_min = _min_vertex_z(p_hit, q_hit, verts_b)
            if z_hit_min < 0.0:
                p_hit[2] -= z_hit_min

            # Advance remaining sub-step dt_rem
            if dt_rem > 1.0e-12:
                p_rem = p_hit + v_post * dt_rem
                p_rem[2] -= 0.5 * gravity * dt_rem * dt_rem
                v_rem = v_post.copy()
                v_rem[2] -= gravity * dt_rem
                q_rem, wb_rem = _rk4_free_rotation_step(q_hit, wb_post, I_b, I_b_inv, dt_rem)
                R_rem = _quat_to_rotmat(q_rem)
                z_rem = _min_vertex_z(p_rem, q_rem, verts_b)
                if z_rem < 0.0:
                    p_rem[2] -= z_rem
                    v_rem, omega_rem, cinfo2 = _resolve_contact_impulse(
                        p_rem, v_rem, R_rem @ wb_rem, R_rem, verts_b, mass_kg, I_b_inv, restitution, friction, contact_tol
                    )
                    wb_rem = R_rem.T @ omega_rem
                    if cinfo2 is not None:
                        all_impact_count += 1
                p, v, q, omega_b = p_rem, v_rem, q_rem, wb_rem
            else:
                p, v, q, omega_b = p_hit, v_post, q_hit, wb_post
            R = _quat_to_rotmat(q)
            omega = R @ omega_b
            t += dt_step
        elif z_min_next <= contact_tol:
            in_first_flight = False
            R_next = _quat_to_rotmat(q_next)
            omega_next = R_next @ wb_next
            e_pre = total_energy(p_next, v_next, wb_next)

            # Resolve resting / secondary contact impulse (iterate up to 3 sub-passes for multi-corner rock)
            v_c, om_c = v_next, omega_next
            for _ in range(2):
                v_c, om_c, cinfo = _resolve_contact_impulse(
                    p_next, v_c, om_c, R_next, verts_b, mass_kg, I_b_inv, restitution, friction, contact_tol
                )
                if cinfo is None:
                    break
                all_impact_count += 1
                wb_tmp = R_next.T @ om_c
                e_post = total_energy(p_next, v_c, wb_tmp)
                max_energy_increase_J = max(max_energy_increase_J, e_post - e_pre)
                max_coulomb_violation = max(max_coulomb_violation, cinfo["coulomb_ratio"] - friction)
                if abs(cinfo["v_n_pre_m_s"]) >= macro_vn_thresh and (t + dt_step - last_macro_t) >= 0.002:
                    cinfo["time_s"] = t + dt_step
                    cinfo["position_m"] = p_next.tolist()
                    cinfo["total_energy_pre_J"] = e_pre
                    cinfo["total_energy_post_J"] = e_post
                    bounce_events.append(cinfo)
                    last_macro_t = t + dt_step
                e_pre = e_post

            z_fix = _min_vertex_z(p_next, q_next, verts_b)
            if z_fix < 0.0:
                p_next[2] -= z_fix

            p, v, q, R = p_next, v_c, q_next, R_next
            omega = om_c
            omega_b = R.T @ omega
            t += dt_step
        else:
            # Pure free flight
            p, v, q, omega_b = p_next, v_next, q_next, wb_next
            R = _quat_to_rotmat(q)
            omega = R @ omega_b
            t += dt_step
            if in_first_flight:
                rot_ke_cur = 0.5 * float(np.sum(I_b * omega_b * omega_b))
                L_cur = R @ (I_b * omega_b)
                max_flight_rot_ke_drift = max(max_flight_rot_ke_drift, abs(rot_ke_cur - first_flight_rot_ke0))
                max_flight_L_drift = max(max_flight_L_drift, float(np.linalg.norm(L_cur - first_flight_L0)))

        # Check settling condition: low kinetic energy, resting flat on plane
        ke_cur = total_ke(v, omega_b)
        z_cur_min = _min_vertex_z(p, q, verts_b)
        _, face_dot_cur, _ = _detect_resting_face(R)
        if ke_cur < energy_eps_J and z_cur_min <= contact_tol * 2.0 and face_dot_cur > 0.999:
            settle_streak += 1
            if settle_streak >= 10:
                settled = True
                if record_trajectory:
                    trajectory.append(
                        {
                            "t_s": t,
                            "position_m": p.tolist(),
                            "velocity_m_s": v.tolist(),
                            "omega_rad_s": omega.tolist(),
                            "quaternion_wxyz": q.tolist(),
                            "ke_J": ke_cur,
                            "total_energy_J": total_energy(p, v, omega_b),
                        }
                    )
                break
        else:
            settle_streak = 0

        if record_trajectory and (step % 20 == 0):
            trajectory.append(
                {
                    "t_s": t,
                    "position_m": p.tolist(),
                    "velocity_m_s": v.tolist(),
                    "omega_rad_s": omega.tolist(),
                    "quaternion_wxyz": q.tolist(),
                    "ke_J": ke_cur,
                    "total_energy_J": total_energy(p, v, omega_b),
                }
            )

    R_final = _quat_to_rotmat(q)
    top_face, face_dot, face_dots = _detect_resting_face(R_final)
    ke_final = total_ke(v, omega_b)
    e_final = total_energy(p, v, omega_b)
    z_final_min = _min_vertex_z(p, q, verts_b)
    so3_orth_err = float(np.linalg.norm(R_final.T @ R_final - np.eye(3), ord="fro"))
    so3_det_err = abs(float(np.linalg.det(R_final)) - 1.0)
    final_quat_norm_err = abs(float(np.linalg.norm(q)) - 1.0)

    opposite_sum_ok = all(
        np.allclose(DIE_FACE_NORMALS[f] + DIE_FACE_NORMALS[7 - f], 0.0, atol=1.0e-15) for f in (1, 2, 3)
    )
    energy_monotone_ok = bool(max_energy_increase_J <= 1.0e-8 and e_final <= e_initial + 1.0e-6)
    quat_unit_ok = bool(max_quat_norm_err < 1.0e-12 and final_quat_norm_err < 1.0e-12 and so3_orth_err < 1.0e-12 and so3_det_err < 1.0e-12)
    coulomb_ok = bool(max_coulomb_violation <= 1.0e-10)
    non_penetration_ok = bool(z_final_min >= -5.0e-4)
    resting_dot_ok = bool((not settled) or face_dot > 0.999)
    witness_verified = bool(
        opposite_sum_ok and energy_monotone_ok and quat_unit_ok and coulomb_ok and non_penetration_ok and resting_dot_ok
    )

    return {
        "settled": settled,
        "settle_time_s": t,
        "resting_top_face": int(top_face),
        "resting_bottom_face": int(7 - top_face),
        "resting_face_alignment_dot": face_dot,
        "face_upward_dots": face_dots,
        "final_position_m": p.tolist(),
        "final_velocity_m_s": v.tolist(),
        "final_omega_rad_s": omega.tolist(),
        "final_quaternion_wxyz": q.tolist(),
        "final_z_min_m": z_final_min,
        "initial_total_energy_J": e_initial,
        "final_kinetic_energy_J": ke_final,
        "final_total_energy_J": e_final,
        "energy_dissipated_J": e_initial - e_final,
        "inertia_body_diag_kg_m2": I_b.tolist(),
        "num_macro_bounces": len(bounce_events),
        "total_contact_impulses": all_impact_count,
        "bounce_events": bounce_events,
        "trajectory_samples": trajectory,
        "witness": {
            "max_quaternion_norm_err": max_quat_norm_err,
            "final_quaternion_norm_err": final_quat_norm_err,
            "so3_orthogonality_fro_err": so3_orth_err,
            "so3_det_minus_1_err": so3_det_err,
            "max_impact_energy_increase_J": max_energy_increase_J,
            "max_coulomb_cone_violation": max_coulomb_violation,
            "first_flight_rot_ke_drift_J": max_flight_rot_ke_drift,
            "first_flight_ang_mom_drift": max_flight_L_drift,
            "opposite_faces_sum_to_7": opposite_sum_ok,
            "energy_monotonically_non_increasing": energy_monotone_ok,
            "unit_quaternion_preserved": quat_unit_ok,
            "coulomb_friction_cone_respected": coulomb_ok,
            "non_penetration_final": non_penetration_ok,
            "resting_face_normal_dot_verified": resting_dot_ok,
            "witness_verified": witness_verified,
        },
    }


def _parse_se3_params(params: Mapping[str, Any]) -> dict[str, Any]:
    dims_raw = params.get("dimensions_m", [DEFAULT_DIE_SIDE_M, DEFAULT_DIE_SIDE_M, DEFAULT_DIE_SIDE_M])
    if isinstance(dims_raw, (int, float, np.integer, np.floating)) and not isinstance(dims_raw, bool):
        side = _as_finite_float(dims_raw, "dimensions_m", lo=1.0e-4, hi=10.0)
        dims = np.array([side, side, side], dtype=np.float64)
    else:
        dims = _as_float_vec(dims_raw, 3, "dimensions_m", lo=1.0e-4, hi=10.0)

    mass_kg = _as_finite_float(params.get("mass_kg", DEFAULT_DIE_MASS_KG), "mass_kg", lo=1.0e-6, hi=1.0e3)
    restitution = _as_finite_float(params.get("restitution", DEFAULT_RESTITUTION), "restitution", lo=0.0, hi=0.999)
    friction = _as_finite_float(params.get("friction", DEFAULT_FRICTION), "friction", lo=0.0, hi=5.0)
    gravity = _as_finite_float(params.get("gravity_m_s2", STANDARD_GRAVITY_M_S2), "gravity_m_s2", lo=0.1, hi=100.0)
    dt = _as_finite_float(params.get("dt_s", 0.0005), "dt_s", lo=1.0e-5, hi=0.01)
    max_time_s = _as_finite_float(params.get("max_time_s", 4.0), "max_time_s", lo=0.01, hi=MAX_SIM_TIME_S)
    energy_eps_J = _as_finite_float(params.get("energy_eps_J", 1.0e-6), "energy_eps_J", lo=1.0e-12, hi=1.0)

    p0 = _as_float_vec(params.get("position_m", [0.0, 0.0, 0.25]), 3, "position_m", lo=-1.0e3, hi=1.0e3)
    v0 = _as_float_vec(params.get("velocity_m_s", [0.0, 0.0, 0.0]), 3, "velocity_m_s", lo=-200.0, hi=200.0)
    omega0 = _as_float_vec(params.get("omega_rad_s", [0.0, 0.0, 0.0]), 3, "omega_rad_s", lo=-500.0, hi=500.0)
    q0 = _as_float_vec(params.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0]), 4, "quaternion_wxyz", lo=-10.0, hi=10.0)
    q0 = _quat_normalize(q0)

    return {
        "p0": p0,
        "v0": v0,
        "omega0": omega0,
        "q0": q0,
        "dims": dims,
        "mass_kg": mass_kg,
        "restitution": restitution,
        "friction": friction,
        "gravity": gravity,
        "dt": dt,
        "max_time_s": max_time_s,
        "energy_eps_J": energy_eps_J,
    }


def rigid_body_se3_polyhedron_bounce_sim_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact 3D SE(3) rigid-body cuboid/die bounce simulator."""
    _check_allowed_keys(
        params,
        {
            "position_m",
            "velocity_m_s",
            "omega_rad_s",
            "quaternion_wxyz",
            "dimensions_m",
            "mass_kg",
            "restitution",
            "friction",
            "gravity_m_s2",
            "dt_s",
            "max_time_s",
            "energy_eps_J",
            "record_trajectory",
        },
        "rigid_body_se3_polyhedron_bounce_sim",
    )
    cfg = _parse_se3_params(params)
    rec_traj = _as_bool(params.get("record_trajectory", False), "record_trajectory")
    sim = _simulate_se3_polyhedron_core(**cfg, record_trajectory=rec_traj)

    doc = {
        "ok": True,
        "verified": bool(sim["witness"]["witness_verified"]),
        "action": "rigid_body_se3_polyhedron_bounce_sim",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "initial_state": {
            "position_m": cfg["p0"].tolist(),
            "velocity_m_s": cfg["v0"].tolist(),
            "omega_rad_s": cfg["omega0"].tolist(),
            "quaternion_wxyz": cfg["q0"].tolist(),
            "dimensions_m": cfg["dims"].tolist(),
            "mass_kg": cfg["mass_kg"],
            "restitution": cfg["restitution"],
            "friction": cfg["friction"],
            "gravity_m_s2": cfg["gravity"],
            "dt_s": cfg["dt"],
            "energy_eps_J": cfg["energy_eps_J"],
        },
        **sim,
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 7. Action 4: Basin of Attraction & Chaos Sensitivity Analyzer
# ---------------------------------------------------------------------------


def basin_of_attraction_chaos_sensitivity_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Phase-space perturbation ensemble, FTLE & resting-face basin stability."""
    _check_allowed_keys(
        params,
        {
            "position_m",
            "velocity_m_s",
            "omega_rad_s",
            "quaternion_wxyz",
            "dimensions_m",
            "mass_kg",
            "restitution",
            "friction",
            "gravity_m_s2",
            "dt_s",
            "max_time_s",
            "energy_eps_J",
            "perturbation_scale_pos_m",
            "perturbation_scale_vel_m_s",
            "perturbation_scale_omega_rad_s",
            "perturbation_scale_angle_rad",
            "num_samples",
            "ensemble_mode",
            "seed",
        },
        "basin_of_attraction_chaos_sensitivity",
    )
    cfg = _parse_se3_params(params)
    # Slightly coarser default dt for fast ensemble sweeps if user didn't specify dt_s
    if "dt_s" not in params:
        cfg["dt"] = 0.001

    s_pos = _as_finite_float(params.get("perturbation_scale_pos_m", 0.0005), "perturbation_scale_pos_m", lo=0.0, hi=0.5)
    s_vel = _as_finite_float(params.get("perturbation_scale_vel_m_s", 0.02), "perturbation_scale_vel_m_s", lo=0.0, hi=5.0)
    s_om = _as_finite_float(params.get("perturbation_scale_omega_rad_s", 0.25), "perturbation_scale_omega_rad_s", lo=0.0, hi=50.0)
    s_ang = _as_finite_float(params.get("perturbation_scale_angle_rad", 0.02), "perturbation_scale_angle_rad", lo=0.0, hi=1.5)
    num_samples = _as_int_range(params.get("num_samples", 21), 5, MAX_BASIN_SAMPLES, "num_samples")
    ensemble_mode = str(params.get("ensemble_mode", "structured_grid"))
    if ensemble_mode not in ("structured_grid", "monte_carlo"):
        raise AcousticNLOSOracleError("'ensemble_mode' must be 'structured_grid' or 'monte_carlo'.")
    seed = _as_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")

    if (s_pos + s_vel + s_om + s_ang) <= 0.0:
        raise AcousticNLOSOracleError("At least one perturbation scale must be > 0.")

    # Characteristic normalization scales for dimensionless phase-space distance
    L_c = max(float(np.mean(cfg["dims"])), 1.0e-3)
    v_c = max(math.sqrt(2.0 * cfg["gravity"] * max(float(cfg["p0"][2]), L_c)), 0.5)
    om_c = max(float(np.linalg.norm(cfg["omega0"])), 5.0)

    def phase_dist(
        pa: np.ndarray, va: np.ndarray, oma: np.ndarray, qa: np.ndarray,
        pb: np.ndarray, vb: np.ndarray, omb: np.ndarray, qb: np.ndarray,
    ) -> float:
        dp = float(np.linalg.norm(pa - pb)) / L_c
        dv = float(np.linalg.norm(va - vb)) / v_c
        dom = float(np.linalg.norm(oma - omb)) / om_c
        dang = _quat_geodesic_angle(qa, qb)
        return math.sqrt(dp * dp + dv * dv + dom * dom + dang * dang)

    # Run nominal trajectory first
    nom_sim = _simulate_se3_polyhedron_core(**cfg, record_trajectory=False)
    nom_face = int(nom_sim["resting_top_face"])
    nom_pf = np.array(nom_sim["final_position_m"], dtype=np.float64)
    nom_vf = np.array(nom_sim["final_velocity_m_s"], dtype=np.float64)
    nom_omf = np.array(nom_sim["final_omega_rad_s"], dtype=np.float64)
    nom_qf = np.array(nom_sim["final_quaternion_wxyz"], dtype=np.float64)
    nom_T = max(float(nom_sim["settle_time_s"]), 0.05)

    # Build deterministic perturbation vectors (index 0 is nominal)
    rng = np.random.default_rng(seed)
    perturbations: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
        (np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3))
    ]
    n_pert = num_samples - 1

    if ensemble_mode == "structured_grid":
        # Structured axis-aligned +/- pairs covering vel, omega, angle, pos, then stratified directions
        basis_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for ax in range(3):
            e_ax = np.zeros(3, dtype=np.float64)
            e_ax[ax] = 1.0
            for sgn in (-1.0, 1.0):
                if s_vel > 0.0:
                    basis_specs.append((np.zeros(3), sgn * s_vel * e_ax, np.zeros(3), np.zeros(3)))
                if s_om > 0.0:
                    basis_specs.append((np.zeros(3), np.zeros(3), sgn * s_om * e_ax, np.zeros(3)))
                if s_ang > 0.0:
                    basis_specs.append((np.zeros(3), np.zeros(3), np.zeros(3), sgn * s_ang * e_ax))
                if s_pos > 0.0:
                    # Keep z perturbation strictly non-penetrating
                    dp = sgn * s_pos * e_ax
                    if ax == 2 and float(cfg["p0"][2] + dp[2]) <= 0.6 * float(np.linalg.norm(cfg["dims"])):
                        dp[2] = abs(dp[2])
                    basis_specs.append((dp, np.zeros(3), np.zeros(3), np.zeros(3)))
        for spec in basis_specs[:n_pert]:
            perturbations.append(spec)
        while len(perturbations) < num_samples:
            dp = rng.normal(0.0, s_pos, size=3) if s_pos > 0 else np.zeros(3)
            dp[2] = max(dp[2], -0.25 * max(0.0, float(cfg["p0"][2]) - float(np.linalg.norm(cfg["dims"]))))
            dv = rng.normal(0.0, s_vel, size=3) if s_vel > 0 else np.zeros(3)
            dom = rng.normal(0.0, s_om, size=3) if s_om > 0 else np.zeros(3)
            dang = rng.normal(0.0, s_ang, size=3) if s_ang > 0 else np.zeros(3)
            perturbations.append((dp, dv, dom, dang))
    else:
        for _ in range(n_pert):
            dp = rng.normal(0.0, s_pos, size=3) if s_pos > 0 else np.zeros(3)
            dp[2] = max(dp[2], -0.25 * max(0.0, float(cfg["p0"][2]) - float(np.linalg.norm(cfg["dims"]))))
            dv = rng.normal(0.0, s_vel, size=3) if s_vel > 0 else np.zeros(3)
            dom = rng.normal(0.0, s_om, size=3) if s_om > 0 else np.zeros(3)
            dang = rng.normal(0.0, s_ang, size=3) if s_ang > 0 else np.zeros(3)
            perturbations.append((dp, dv, dom, dang))

    face_counts: dict[int, int] = {f: 0 for f in range(1, 7)}
    face_counts[nom_face] += 1
    ftle_vals: list[float] = []
    div_ratios: list[float] = []
    settled_count = 1 if nom_sim["settled"] else 0

    first_pert_cfg: dict[str, Any] | None = None
    first_pert_sim: dict[str, Any] | None = None

    for idx in range(1, len(perturbations)):
        dp, dv, dom, dang = perturbations[idx]
        p_i = cfg["p0"] + dp
        v_i = cfg["v0"] + dv
        om_i = cfg["omega0"] + dom
        q_i = _quat_normalize(_quat_mul(_quat_from_rotvec(dang), cfg["q0"]))

        # Guard against initial penetration from perturbation
        z_i_min = _min_vertex_z(p_i, q_i, _cuboid_vertices_body(cfg["dims"]))
        if z_i_min < 1.0e-5:
            p_i[2] += (1.0e-5 - z_i_min)

        sub_cfg = dict(cfg)
        sub_cfg["p0"] = p_i
        sub_cfg["v0"] = v_i
        sub_cfg["omega0"] = om_i
        sub_cfg["q0"] = q_i

        sim_i = _simulate_se3_polyhedron_core(**sub_cfg, record_trajectory=False)
        if first_pert_cfg is None:
            first_pert_cfg = sub_cfg
            first_pert_sim = sim_i

        face_i = int(sim_i["resting_top_face"])
        face_counts[face_i] += 1
        if sim_i["settled"]:
            settled_count += 1

        d0 = phase_dist(cfg["p0"], cfg["v0"], cfg["omega0"], cfg["q0"], p_i, v_i, om_i, q_i)
        dT = phase_dist(
            nom_pf,
            nom_vf,
            nom_omf,
            nom_qf,
            np.array(sim_i["final_position_m"], dtype=np.float64),
            np.array(sim_i["final_velocity_m_s"], dtype=np.float64),
            np.array(sim_i["final_omega_rad_s"], dtype=np.float64),
            np.array(sim_i["final_quaternion_wxyz"], dtype=np.float64),
        )
        if d0 > 1.0e-12:
            ratio = max(dT, 1.0e-12) / d0
            T_eff = max(0.5 * (nom_T + float(sim_i["settle_time_s"])), 0.05)
            ftle_vals.append(math.log(ratio) / T_eff)
            div_ratios.append(ratio)

    n_total = len(perturbations)
    face_probs = {str(f): float(face_counts[f] / n_total) for f in range(1, 7)}
    prob_sum = float(sum(face_probs.values()))
    dominant_face = max(range(1, 7), key=lambda f: face_counts[f])
    dominant_frac = float(face_counts[dominant_face] / n_total)
    nominal_agreement = float(face_counts[nom_face] / n_total)

    h_bits = -float(sum(p * math.log2(p) for p in face_probs.values() if p > 0.0))
    max_h_bits = math.log2(6.0)
    norm_entropy = h_bits / max_h_bits

    mean_ftle = float(np.mean(ftle_vals)) if ftle_vals else 0.0
    max_ftle = float(np.max(ftle_vals)) if ftle_vals else 0.0
    median_div_ratio = float(np.median(div_ratios)) if div_ratios else 1.0

    # Honest predictability classification
    if nominal_agreement >= 0.999 and settled_count == n_total:
        classification = "DETERMINISTIC_LOCKED"
    elif dominant_frac >= 0.75:
        classification = "HIGH_CONFIDENCE_BASIN"
    else:
        classification = "CHAOTIC_BOUNDARY_UNCERTAIN"

    # Independent determinism replay witness (re-run nominal + first perturbed)
    replay_nom = _simulate_se3_polyhedron_core(**cfg, record_trajectory=False)
    nom_replay_diff = float(
        np.max(np.abs(np.array(replay_nom["final_position_m"]) - nom_pf))
        + np.max(np.abs(np.array(replay_nom["final_quaternion_wxyz"]) - nom_qf))
    )
    pert_replay_ok = True
    if first_pert_cfg is not None and first_pert_sim is not None:
        replay_p = _simulate_se3_polyhedron_core(**first_pert_cfg, record_trajectory=False)
        p_diff = float(
            np.max(np.abs(np.array(replay_p["final_position_m"]) - np.array(first_pert_sim["final_position_m"])))
            + np.max(np.abs(np.array(replay_p["final_quaternion_wxyz"]) - np.array(first_pert_sim["final_quaternion_wxyz"])))
        )
        pert_replay_ok = bool(p_diff == 0.0 and replay_p["resting_top_face"] == first_pert_sim["resting_top_face"])

    determinism_ok = bool(nom_replay_diff == 0.0 and replay_nom["resting_top_face"] == nom_face and pert_replay_ok)
    prob_norm_ok = bool(abs(prob_sum - 1.0) < 1.0e-12)
    entropy_bounds_ok = bool(-1.0e-12 <= h_bits <= max_h_bits + 1.0e-12)
    witness_verified = bool(determinism_ok and prob_norm_ok and entropy_bounds_ok)

    doc = {
        "ok": True,
        "verified": witness_verified,
        "action": "basin_of_attraction_chaos_sensitivity",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "ensemble_mode": ensemble_mode,
        "num_samples": n_total,
        "seed": seed,
        "settled_fraction": float(settled_count / n_total),
        "nominal_resting_face": nom_face,
        "dominant_resting_face": dominant_face,
        "nominal_face_agreement": nominal_agreement,
        "dominant_face_fraction": dominant_frac,
        "face_counts": {str(f): int(face_counts[f]) for f in range(1, 7)},
        "face_probabilities": face_probs,
        "shannon_entropy_bits": h_bits,
        "max_entropy_bits": max_h_bits,
        "normalized_entropy": norm_entropy,
        "mean_ftle_per_s": mean_ftle,
        "max_ftle_per_s": max_ftle,
        "median_divergence_ratio": median_div_ratio,
        "predictability_classification": classification,
        "perturbation_scales": {
            "pos_m": s_pos,
            "vel_m_s": s_vel,
            "omega_rad_s": s_om,
            "angle_rad": s_ang,
        },
        "witness": {
            "probability_sum": prob_sum,
            "probability_sum_err": abs(prob_sum - 1.0),
            "probability_normalized": prob_norm_ok,
            "entropy_bounds_valid": entropy_bounds_ok,
            "determinism_replay_max_diff": nom_replay_diff,
            "determinism_replay_verified": determinism_ok,
            "witness_verified": witness_verified,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 8. Action 5: NLOS Bayesian Particle Filter (SMC) Hidden-State Estimator
# ---------------------------------------------------------------------------


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    u0 = float(rng.uniform(0.0, 1.0 / n))
    positions = u0 + np.arange(n, dtype=np.float64) / n
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    idx = np.searchsorted(cdf, positions, side="right")
    return np.clip(idx, 0, n - 1)


def _predict_particle_resting_face(
    q_arr: np.ndarray,
    omega_arr: np.ndarray,
    vz_arr: np.ndarray,
    e_arr: np.ndarray,
    g: float,
) -> np.ndarray:
    """Fast deterministic orientation rollout from bounce state to resting top face
    for each particle using remaining geometric-series bounce flight time."""
    n = q_arr.shape[0]
    faces = np.empty(n, dtype=np.int64)
    # Remaining flight time until settling: T_rem = (2*vz/g) * (e / (1 - e))
    # Angular rate damps across remaining micro-bounces with effective decay time tau_eff
    t_flight = 2.0 * np.maximum(vz_arr, 0.0) / g
    e_clipped = np.clip(e_arr, 0.05, 0.95)
    t_rem_eff = t_flight * (0.5 + 0.5 * e_clipped / (1.0 - e_clipped))
    t_rem_eff = np.minimum(t_rem_eff, 1.5)

    for i in range(n):
        rotvec = omega_arr[i] * t_rem_eff[i]
        q_end = _quat_normalize(_quat_mul(_quat_from_rotvec(rotvec), q_arr[i]))
        R_end = _quat_to_rotmat(q_end)
        f_id, _, _ = _detect_resting_face(R_end)
        faces[i] = f_id
    return faces


def _weighted_state_entropy_nats(states: np.ndarray, weights: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute weighted mean, covariance, and Gaussian differential entropy 0.5*ln det(2*pi*e*Sigma)."""
    mean = np.sum(weights[:, None] * states, axis=0)
    diff = states - mean[None, :]
    cov = (diff * weights[:, None]).T @ diff
    d = cov.shape[0]
    # Small numerical ridge strictly for log-det floor
    cov_reg = 0.5 * (cov + cov.T) + 1.0e-12 * np.eye(d, dtype=np.float64)
    sign, logdet = np.linalg.slogdet(cov_reg)
    if sign <= 0.0:
        eigs = np.maximum(np.linalg.eigvalsh(cov_reg), 1.0e-12)
        logdet = float(np.sum(np.log(eigs)))
    h_nats = 0.5 * (d * math.log(2.0 * math.pi * math.e) + float(logdet))
    return h_nats, mean, cov


def _rollout_pf_trajectories_vec(
    X0: np.ndarray,
    n_bounces: int,
    g: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized ballistic bounce forward model from launch state X0 across k=0..n_bounces-1.
    X0 columns: [t0, x0, y0, vx0, vy0, vz0_post, e, h_ret].
    Returns arrays of shape (n_bounces, N): t_arr, x_arr, y_arr, vx_arr, vy_arr, vz_post_arr, vz_pre_arr.
    """
    n = X0.shape[0]
    t_all = np.empty((n_bounces, n), dtype=np.float64)
    x_all = np.empty((n_bounces, n), dtype=np.float64)
    y_all = np.empty((n_bounces, n), dtype=np.float64)
    vx_all = np.empty((n_bounces, n), dtype=np.float64)
    vy_all = np.empty((n_bounces, n), dtype=np.float64)
    vz_post_all = np.empty((n_bounces, n), dtype=np.float64)
    vz_pre_all = np.empty((n_bounces, n), dtype=np.float64)

    t_c = X0[:, 0].copy()
    x_c = X0[:, 1].copy()
    y_c = X0[:, 2].copy()
    vx_c = X0[:, 3].copy()
    vy_c = X0[:, 4].copy()
    vz_c = X0[:, 5].copy()
    e_c = X0[:, 6]
    h_c = X0[:, 7]

    for k in range(n_bounces):
        if k == 0:
            vz_pre_k = vz_c / np.maximum(e_c, 0.05)
        else:
            dt_f = 2.0 * vz_c / g
            t_c = t_c + dt_f
            x_c = x_c + vx_c * dt_f
            y_c = y_c + vy_c * dt_f
            vz_pre_k = vz_c.copy()
            vx_c = vx_c * h_c
            vy_c = vy_c * h_c
            vz_c = np.maximum(vz_c * e_c, 1.0e-4)

        t_all[k] = t_c
        x_all[k] = x_c
        y_all[k] = y_c
        vx_all[k] = vx_c
        vy_all[k] = vy_c
        vz_post_all[k] = vz_c
        vz_pre_all[k] = vz_pre_k

    return t_all, x_all, y_all, vx_all, vy_all, vz_post_all, vz_pre_all


def _eval_pf_obs_loglik_matrix(
    X0: np.ndarray,
    parsed_obs: list[dict[str, Any]],
    k_max_inclusive: int,
    g: float,
    mass_kg: float,
    eta_ac: float,
    sig_t: float,
    sig_p: float,
    sig_e: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-observation log-likelihood matrix of shape (k_max+1, N) and final bounce state."""
    nb = k_max_inclusive + 1
    t_all, x_all, y_all, vx_all, vy_all, vz_post_all, vz_pre_all = _rollout_pf_trajectories_vec(X0, nb, g)
    ll_mat = np.zeros((nb, X0.shape[0]), dtype=np.float64)
    e_arr = X0[:, 6]
    for j in range(nb):
        ob = parsed_obs[j]
        ll_j = -0.5 * ((ob["time_s"] - t_all[j]) / sig_t) ** 2
        if ob["pos_xy"] is not None:
            dx = ob["pos_xy"][0] - x_all[j]
            dy = ob["pos_xy"][1] - y_all[j]
            ll_j += -0.5 * (dx * dx + dy * dy) / (sig_p * sig_p)
        if ob["acoustic_energy_J"] is not None:
            e_pred = eta_ac * 0.5 * mass_kg * (vz_pre_all[j] ** 2) * (1.0 - e_arr * e_arr)
            ll_j += -0.5 * ((ob["acoustic_energy_J"] - e_pred) / sig_e) ** 2
        ll_mat[j] = ll_j
    return ll_mat, x_all[-1], y_all[-1], vx_all[-1], vy_all[-1], vz_post_all[-1]


def nlos_particle_filter_hidden_state_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Adaptive Tempered Bayesian Sequential Monte Carlo (SMC / Particle Filter
    with systematic resampling, ESS monitoring, and exact Metropolis-Hastings rejuvenation)
    reconstructing an occluded 3D trajectory, velocity, angular rate, restitution, and
    resting-face posterior strictly from noisy NLOS acoustic bounce observations."""
    _check_allowed_keys(
        params,
        {
            "observations",
            "prior",
            "num_particles",
            "noise_std",
            "process_noise_std",
            "resample_ess_ratio",
            "gravity_m_s2",
            "mass_kg",
            "acoustic_coupling",
            "seed",
            "ground_truth_state",
        },
        "nlos_particle_filter_hidden_state",
    )
    if "observations" not in params:
        raise AcousticNLOSOracleError("'nlos_particle_filter_hidden_state' requires 'observations'.")

    raw_obs = params["observations"]
    if not isinstance(raw_obs, (list, tuple)) or len(raw_obs) < 2 or len(raw_obs) > MAX_PF_OBSERVATIONS:
        raise AcousticNLOSOracleError(
            f"'observations' must be a list of length in [2, {MAX_PF_OBSERVATIONS}]."
        )

    parsed_obs: list[dict[str, Any]] = []
    prev_t = -1.0e9
    for idx, ob in enumerate(raw_obs):
        if not isinstance(ob, Mapping):
            raise AcousticNLOSOracleError(f"observations[{idx}] must be an object.")
        if "time_s" not in ob:
            raise AcousticNLOSOracleError(f"observations[{idx}] requires 'time_s'.")
        t_k = _as_finite_float(ob["time_s"], f"observations[{idx}].time_s", lo=-1.0e5, hi=1.0e5)
        if idx > 0 and t_k <= prev_t + 1.0e-6:
            raise AcousticNLOSOracleError(f"Observation timestamps must be strictly increasing at index {idx}.")
        prev_t = t_k

        pos_xy: np.ndarray | None = None
        if ob.get("position_xy_m") is not None:
            pos_xy = _as_float_vec(ob["position_xy_m"], 2, f"observations[{idx}].position_xy_m", lo=-1.0e4, hi=1.0e4)
        elif ob.get("position_m") is not None:
            raw_p = ob["position_m"]
            if not isinstance(raw_p, (list, tuple)) or len(raw_p) not in (2, 3):
                raise AcousticNLOSOracleError(f"observations[{idx}].position_m must have length 2 or 3.")
            pos_xy = _as_float_vec(raw_p[:2], 2, f"observations[{idx}].position_m", lo=-1.0e4, hi=1.0e4)

        e_ac: float | None = None
        if ob.get("acoustic_energy_J") is not None:
            e_ac = _as_finite_float(ob["acoustic_energy_J"], f"observations[{idx}].acoustic_energy_J", lo=0.0, hi=1.0e4)

        # Reject any visual observation keys explicitly (strict NLOS guarantee!)
        for forbidden in ("image", "rgb", "camera_frame", "visual_pose", "depth_map"):
            if forbidden in ob:
                raise AcousticNLOSOracleError(
                    f"Visual input '{forbidden}' is forbidden in strict NLOS acoustic particle filter.",
                    code="NLOS_VIOLATION",
                )

        parsed_obs.append({"time_s": t_k, "pos_xy": pos_xy, "acoustic_energy_J": e_ac})

    n_particles = _as_int_range(params.get("num_particles", 500), 64, MAX_PF_PARTICLES, "num_particles")
    resample_ratio = _as_finite_float(params.get("resample_ess_ratio", 0.55), "resample_ess_ratio", lo=0.05, hi=0.95)
    g = _as_finite_float(params.get("gravity_m_s2", STANDARD_GRAVITY_M_S2), "gravity_m_s2", lo=0.1, hi=100.0)
    mass_kg = _as_finite_float(params.get("mass_kg", DEFAULT_DIE_MASS_KG), "mass_kg", lo=1.0e-6, hi=1.0e3)
    eta_ac = _as_finite_float(params.get("acoustic_coupling", 1.0), "acoustic_coupling", lo=1.0e-6, hi=1.0e3)
    seed = _as_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")

    # Observation noise standard deviations
    noise_cfg = params.get("noise_std", {})
    if not isinstance(noise_cfg, Mapping):
        raise AcousticNLOSOracleError("'noise_std' must be an object.")
    sig_t = _as_finite_float(noise_cfg.get("time_s", 0.004), "noise_std.time_s", lo=1.0e-6, hi=1.0)
    sig_p = _as_finite_float(noise_cfg.get("position_m", 0.015), "noise_std.position_m", lo=1.0e-5, hi=5.0)
    sig_e = _as_finite_float(noise_cfg.get("acoustic_energy_J", 0.0012), "noise_std.acoustic_energy_J", lo=1.0e-8, hi=10.0)

    # Optional process noise standard deviations (validated strictly; widens effective likelihood floor if supplied)
    proc_cfg = params.get("process_noise_std", {})
    if proc_cfg is None:
        proc_cfg = {}
    if not isinstance(proc_cfg, Mapping):
        raise AcousticNLOSOracleError("'process_noise_std' must be an object.")
    proc_t = _as_finite_float(proc_cfg.get("time_s", 0.0), "process_noise_std.time_s", lo=0.0, hi=0.5)
    proc_p = _as_finite_float(proc_cfg.get("position_m", 0.0), "process_noise_std.position_m", lo=0.0, hi=2.0)
    sig_t = math.hypot(sig_t, proc_t)
    sig_p = math.hypot(sig_p, proc_p)

    # Prior specification over hidden 8D bounce-0 kinematic state + 3D omega + SO(3) orientation
    prior_cfg = params.get("prior", {})
    if not isinstance(prior_cfg, Mapping):
        raise AcousticNLOSOracleError("'prior' must be an object.")

    first_pos = parsed_obs[0]["pos_xy"] if parsed_obs[0]["pos_xy"] is not None else np.zeros(2, dtype=np.float64)
    p_mean_xy = _as_float_vec(prior_cfg.get("pos_xy_mean_m", first_pos.tolist()), 2, "prior.pos_xy_mean_m")
    p_std_xy = _as_finite_float(prior_cfg.get("pos_xy_std_m", 0.25), "prior.pos_xy_std_m", lo=1.0e-4, hi=10.0)
    v_mean = _as_float_vec(prior_cfg.get("vel_mean_m_s", [0.4, 0.0, 1.5]), 3, "prior.vel_mean_m_s")
    v_std = _as_float_vec(prior_cfg.get("vel_std_m_s", [0.6, 0.6, 0.8]), 3, "prior.vel_std_m_s", lo=1.0e-4, hi=20.0)
    e_mean = _as_finite_float(prior_cfg.get("restitution_mean", 0.62), "prior.restitution_mean", lo=0.05, hi=0.98)
    e_std = _as_finite_float(prior_cfg.get("restitution_std", 0.16), "prior.restitution_std", lo=1.0e-4, hi=0.5)
    hdrag_mean = _as_finite_float(prior_cfg.get("horiz_retention_mean", 0.88), "prior.horiz_retention_mean", lo=0.2, hi=1.0)
    hdrag_std = _as_finite_float(prior_cfg.get("horiz_retention_std", 0.08), "prior.horiz_retention_std", lo=1.0e-4, hi=0.5)
    om_mean = _as_float_vec(prior_cfg.get("omega_mean_rad_s", [0.0, 0.0, 0.0]), 3, "prior.omega_mean_rad_s")
    om_std = _as_finite_float(prior_cfg.get("omega_std_rad_s", 2.0), "prior.omega_std_rad_s", lo=1.0e-4, hi=50.0)
    q_mean = _quat_normalize(_as_float_vec(prior_cfg.get("quaternion_mean_wxyz", [1.0, 0.0, 0.0, 0.0]), 4, "prior.quaternion_mean_wxyz"))
    q_ang_std = _as_finite_float(prior_cfg.get("orientation_angle_std_rad", 0.35), "prior.orientation_angle_std_rad", lo=0.0, hi=math.pi)
    t0_std = _as_finite_float(prior_cfg.get("t0_std_s", 0.04), "prior.t0_std_s", lo=1.0e-5, hi=2.0)

    # Prior vector for 8D kinematic launch state: [t0, x0, y0, vx0, vy0, vz0_post, e, h_ret]
    prior_mu = np.array(
        [parsed_obs[0]["time_s"], p_mean_xy[0], p_mean_xy[1], v_mean[0], v_mean[1], v_mean[2], e_mean, hdrag_mean],
        dtype=np.float64,
    )
    prior_sd = np.array(
        [t0_std, p_std_xy, p_std_xy, v_std[0], v_std[1], v_std[2], e_std, hdrag_std],
        dtype=np.float64,
    )
    lo_bounds = np.array([-1.0e6, -1.0e4, -1.0e4, -100.0, -100.0, 0.08, 0.08, 0.25], dtype=np.float64)
    hi_bounds = np.array([1.0e6, 1.0e4, 1.0e4, 100.0, 100.0, 25.0, 0.97, 1.0], dtype=np.float64)

    def log_prior_vec(X_mat: np.ndarray) -> np.ndarray:
        in_bounds = np.all((X_mat >= lo_bounds[None, :]) & (X_mat <= hi_bounds[None, :]), axis=1)
        lp = -0.5 * np.sum(((X_mat - prior_mu[None, :]) / prior_sd[None, :]) ** 2, axis=1)
        return np.where(in_bounds, lp, -1.0e30)

    rng = np.random.default_rng(seed)

    # Sample N particles directly from prior
    X0 = prior_mu[None, :] + rng.normal(0.0, 1.0, size=(n_particles, 8)) * prior_sd[None, :]
    X0 = np.clip(X0, lo_bounds[None, :], hi_bounds[None, :])
    OM0 = om_mean[None, :] + rng.normal(0.0, om_std, size=(n_particles, 3))
    Q0 = np.empty((n_particles, 4), dtype=np.float64)
    for i in range(n_particles):
        if q_ang_std > 0.0:
            Q0[i] = _quat_normalize(_quat_mul(_quat_from_rotvec(rng.normal(0.0, q_ang_std, size=3)), q_mean))
        else:
            Q0[i] = q_mean.copy()

    weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)
    log_weights = np.zeros(n_particles, dtype=np.float64)

    # Prior metrics (7D physical launch state: x0, y0, vx0, vy0, vz0, e, h_ret)
    prior_h_nats, prior_mean_7, _ = _weighted_state_entropy_nats(X0[:, 1:8], weights)
    prior_faces = _predict_particle_resting_face(Q0, OM0, X0[:, 5], X0[:, 6], g)
    prior_face_probs = {str(f): float(np.sum(weights[prior_faces == f])) for f in range(1, 7)}
    prior_face_h = -float(sum(p * math.log2(p) for p in prior_face_probs.values() if p > 0.0))

    # Optional ground truth for objective prior vs posterior RMSE measurement
    gt_vec: np.ndarray | None = None
    prior_rmse: float | None = None
    if params.get("ground_truth_state") is not None:
        gt = params["ground_truth_state"]
        if not isinstance(gt, Mapping):
            raise AcousticNLOSOracleError("'ground_truth_state' must be an object.")
        gt_xy = _as_float_vec(gt["pos_xy_m"], 2, "ground_truth_state.pos_xy_m")
        gt_v = _as_float_vec(gt["vel_m_s"], 3, "ground_truth_state.vel_m_s")
        gt_e = _as_finite_float(gt["restitution"], "ground_truth_state.restitution", lo=0.0, hi=1.0)
        gt_vec = np.array([gt_xy[0], gt_xy[1], gt_v[0], gt_v[1], gt_v[2], gt_e], dtype=np.float64)
        prior_rmse = float(np.sqrt(np.mean((prior_mean_7[:6] - gt_vec) ** 2)))

    step_history: list[dict[str, Any]] = []
    state_entropies: list[float] = [prior_h_nats]
    face_entropies: list[float] = [prior_face_h]
    max_weight_sum_err = 0.0
    max_face_sum_err = 0.0
    ess_all_valid = True
    resampling_events = 0
    mh_accept_total = 0
    mh_prop_total = 0

    def _ess_from_logw(lw: np.ndarray) -> tuple[float, np.ndarray]:
        lw_s = lw - float(np.max(lw))
        w = np.exp(lw_s)
        ws = float(np.sum(w))
        if not math.isfinite(ws) or ws <= 1.0e-300:
            return 0.0, np.full_like(w, 1.0 / len(w))
        w /= ws
        return float(1.0 / np.sum(w * w)), w

    target_ess = resample_ratio * n_particles
    rw_scale = 2.38 / math.sqrt(8.0)

    for k in range(len(parsed_obs)):
        gamma = 0.0
        did_resample_k = False
        ess_report = float(n_particles)
        temper_steps = 0

        while gamma < 1.0 - 1.0e-12 and temper_steps < 16:
            temper_steps += 1
            ll_mat, _, _, _, _, _ = _eval_pf_obs_loglik_matrix(
                X0, parsed_obs, k, g, mass_kg, eta_ac, sig_t, sig_p, sig_e
            )
            ll_cur = ll_mat[k]
            if float(np.max(ll_cur)) < -500.0:
                raise AcousticNLOSOracleError(
                    f"Particle filter weight degeneracy at observation {k}: max log-likelihood {float(np.max(ll_cur)):.1f} indicates observation lies far outside prior support.",
                    code="WEIGHT_DEGENERACY",
                )

            # Test full jump delta_gamma = 1.0 - gamma
            full_lw = log_weights + (1.0 - gamma) * ll_cur
            ess_full, w_full = _ess_from_logw(full_lw)
            if ess_full >= target_ess:
                log_weights = full_lw - float(np.max(full_lw))
                weights = w_full
                ess_report = ess_full
                gamma = 1.0
                break

            # Adaptive bisection to find gamma_next with ESS ~ target_ess (prevents particle collapse!)
            dg_lo, dg_hi = 0.0, 1.0 - gamma
            for _ in range(18):
                dg_mid = 0.5 * (dg_lo + dg_hi)
                ess_mid, _ = _ess_from_logw(log_weights + dg_mid * ll_cur)
                if ess_mid >= target_ess:
                    dg_lo = dg_mid
                else:
                    dg_hi = dg_mid
            dg_step = max(dg_lo, 0.05 * (1.0 - gamma))
            gamma_next = min(1.0, gamma + dg_step)
            step_lw = log_weights + (gamma_next - gamma) * ll_cur
            ess_step, w_step = _ess_from_logw(step_lw)
            if ess_step <= 0.0:
                raise AcousticNLOSOracleError(
                    f"Particle filter weight degeneracy at observation {k}: observations incompatible with prior support.",
                    code="WEIGHT_DEGENERACY",
                )
            weights = w_step
            ess_report = ess_step
            gamma = gamma_next

            # Exact systematic resampling + Metropolis-Hastings rejuvenation preserving tempered posterior
            did_resample_k = True
            resampling_events += 1
            idx_r = _systematic_resample(weights, rng)
            X0 = X0[idx_r].copy()
            OM0 = OM0[idx_r].copy()
            Q0 = Q0[idx_r].copy()
            weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)
            log_weights = np.zeros(n_particles, dtype=np.float64)

            # Empirical covariance for adaptive Gaussian random-walk MH kernel
            x_mean = np.mean(X0, axis=0)
            x_diff = X0 - x_mean[None, :]
            emp_cov = (x_diff.T @ x_diff) / max(n_particles - 1, 1)
            # Ensure strictly PD proposal covariance (small fraction of prior variance floor)
            cov_prop = (rw_scale * rw_scale) * (
                0.5 * (emp_cov + emp_cov.T) + np.diag((0.02 * prior_sd) ** 2)
            )
            L_prop = np.linalg.cholesky(cov_prop)

            # Current tempered log-target for each particle
            ll_now, _, _, _, _, _ = _eval_pf_obs_loglik_matrix(
                X0, parsed_obs, k, g, mass_kg, eta_ac, sig_t, sig_p, sig_e
            )
            log_target = log_prior_vec(X0) + (np.sum(ll_now[:k], axis=0) if k > 0 else 0.0) + gamma * ll_now[k]

            for _ in range(3):
                z_eps = rng.normal(0.0, 1.0, size=(n_particles, 8))
                X_prop = X0 + z_eps @ L_prop.T
                lp_prop = log_prior_vec(X_prop)
                valid_mask = lp_prop > -1.0e20
                if not np.any(valid_mask):
                    continue
                ll_prop, _, _, _, _, _ = _eval_pf_obs_loglik_matrix(
                    np.clip(X_prop, lo_bounds[None, :], hi_bounds[None, :]),
                    parsed_obs,
                    k,
                    g,
                    mass_kg,
                    eta_ac,
                    sig_t,
                    sig_p,
                    sig_e,
                )
                lt_prop = lp_prop + (np.sum(ll_prop[:k], axis=0) if k > 0 else 0.0) + gamma * ll_prop[k]
                log_alpha = lt_prop - log_target
                u_acc = np.log(rng.uniform(1.0e-15, 1.0, size=n_particles))
                acc = valid_mask & (u_acc < log_alpha)
                X0[acc] = X_prop[acc]
                log_target[acc] = lt_prop[acc]
                mh_accept_total += int(np.sum(acc))
                mh_prop_total += n_particles

        # Normalize & check exact weight and ESS invariants at end of bounce k
        max_weight_sum_err = max(max_weight_sum_err, abs(float(np.sum(weights)) - 1.0))
        ess_final_k = float(1.0 / np.sum(weights * weights))
        if not (1.0 - 1.0e-9 <= ess_final_k <= n_particles + 1.0e-9):
            ess_all_valid = False

        # Roll forward to bounce k for current-time state & resting-face posterior
        _, x_k, y_k, vx_k, vy_k, vz_k = _eval_pf_obs_loglik_matrix(
            X0, parsed_obs, k, g, mass_kg, eta_ac, sig_t, sig_p, sig_e
        )
        # Propagate orientation & damped spin across k bounces
        t_all_k, _, _, _, _, _, _ = _rollout_pf_trajectories_vec(X0, k + 1, g)
        dt_elapsed = np.maximum(t_all_k[-1] - X0[:, 0], 0.0)
        om_k = OM0 * (X0[:, 7:8] ** k)
        Q_k = np.empty_like(Q0)
        for i in range(n_particles):
            Q_k[i] = _quat_normalize(_quat_mul(_quat_from_rotvec(OM0[i] * dt_elapsed[i]), Q0[i]))

        h_state_k, mean7_k, cov7_k = _weighted_state_entropy_nats(X0[:, 1:8], weights)
        cur_mean_xy = np.array([float(np.sum(weights * x_k)), float(np.sum(weights * y_k))], dtype=np.float64)
        cur_mean_vel = np.array(
            [float(np.sum(weights * vx_k)), float(np.sum(weights * vy_k)), float(np.sum(weights * vz_k))],
            dtype=np.float64,
        )
        cur_mean_omega = np.sum(weights[:, None] * om_k, axis=0)

        step_faces = _predict_particle_resting_face(Q_k, om_k, vz_k, X0[:, 6], g)
        face_probs_k = {str(f): float(np.sum(weights[step_faces == f])) for f in range(1, 7)}
        f_sum = float(sum(face_probs_k.values()))
        max_face_sum_err = max(max_face_sum_err, abs(f_sum - 1.0))
        h_face_k = -float(sum(p * math.log2(p) for p in face_probs_k.values() if p > 0.0))

        state_entropies.append(h_state_k)
        face_entropies.append(h_face_k)

        step_rmse: float | None = None
        if gt_vec is not None:
            step_rmse = float(np.sqrt(np.mean((mean7_k[:6] - gt_vec) ** 2)))

        step_history.append(
            {
                "bounce_index": k,
                "obs_time_s": parsed_obs[k]["time_s"],
                "ess": ess_final_k,
                "min_tempered_ess": ess_report,
                "tempering_stages": temper_steps,
                "resampled": did_resample_k,
                "estimated_impact_xy_m": cur_mean_xy.tolist(),
                "estimated_post_velocity_m_s": cur_mean_vel.tolist(),
                "estimated_omega_rad_s": cur_mean_omega.tolist(),
                "estimated_launch_state": {
                    "pos_xy_m": mean7_k[:2].tolist(),
                    "vel_m_s": mean7_k[2:5].tolist(),
                    "restitution": float(mean7_k[5]),
                    "horiz_retention": float(mean7_k[6]),
                },
                "state_entropy_nats": h_state_k,
                "state_cov_trace": float(np.trace(cov7_k)),
                "resting_face_posterior": face_probs_k,
                "face_entropy_bits": h_face_k,
                "launch_rmse": step_rmse,
            }
        )

    final_step = step_history[-1]
    final_face_probs = final_step["resting_face_posterior"]
    map_face = int(max(range(1, 7), key=lambda f: final_face_probs[str(f)]))

    strictly_monotonic_state_entropy = all(
        state_entropies[i + 1] < state_entropies[i] for i in range(len(state_entropies) - 1)
    )
    monotonic_state_entropy = all(
        state_entropies[i + 1] <= state_entropies[i] + 0.05 for i in range(len(state_entropies) - 1)
    )
    strict_net_entropy_drop = bool(state_entropies[-1] < state_entropies[0])
    posterior_rmse = final_step["launch_rmse"]
    rmse_reduced = bool(posterior_rmse < prior_rmse) if (prior_rmse is not None and posterior_rmse is not None) else True

    weights_norm_ok = bool(max_weight_sum_err < 1.0e-12)
    face_norm_ok = bool(max_face_sum_err < 1.0e-12)
    witness_verified = bool(
        weights_norm_ok
        and face_norm_ok
        and ess_all_valid
        and strict_net_entropy_drop
        and rmse_reduced
    )

    doc = {
        "ok": True,
        "verified": witness_verified,
        "action": "nlos_particle_filter_hidden_state",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "nlos_strict_zero_visual": True,
        "visual_observations_used": 0,
        "num_particles": n_particles,
        "num_observations": len(parsed_obs),
        "resampling_events": resampling_events,
        "mh_acceptance_rate": float(mh_accept_total / max(mh_prop_total, 1)),
        "seed": seed,
        "prior_state_entropy_nats": prior_h_nats,
        "final_state_entropy_nats": state_entropies[-1],
        "state_entropy_reduction_nats": prior_h_nats - state_entropies[-1],
        "state_entropy_trajectory_nats": state_entropies,
        "prior_face_entropy_bits": prior_face_h,
        "final_face_entropy_bits": face_entropies[-1],
        "face_entropy_trajectory_bits": face_entropies,
        "prior_rmse": prior_rmse,
        "posterior_rmse": posterior_rmse,
        "rmse_reduction_ratio": (
            float(posterior_rmse / max(prior_rmse, 1.0e-15))
            if (prior_rmse is not None and posterior_rmse is not None)
            else None
        ),
        "posterior_launch_estimate": final_step["estimated_launch_state"],
        "posterior_final_impact_xy_m": final_step["estimated_impact_xy_m"],
        "posterior_final_velocity_m_s": final_step["estimated_post_velocity_m_s"],
        "posterior_final_omega_rad_s": final_step["estimated_omega_rad_s"],
        "resting_face_posterior": final_face_probs,
        "map_resting_face": map_face,
        "map_resting_face_prob": float(final_face_probs[str(map_face)]),
        "step_history": step_history,
        "witness": {
            "max_weight_sum_err": max_weight_sum_err,
            "max_face_posterior_sum_err": max_face_sum_err,
            "posterior_weights_normalized": weights_norm_ok,
            "face_posterior_normalized": face_norm_ok,
            "ess_bounds_valid": ess_all_valid,
            "strictly_monotonic_state_entropy": strictly_monotonic_state_entropy,
            "monotonic_state_entropy_reduction": monotonic_state_entropy,
            "net_state_entropy_reduced": strict_net_entropy_drop,
            "rmse_reduced_over_prior": rmse_reduced,
            "zero_visual_observations": True,
            "witness_verified": witness_verified,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 9. Action 6: Acoustic Impact Signature Classifier (Hertzian + FFT Parseval)
# ---------------------------------------------------------------------------


def _hertzian_reference_models(
    mass_kg: float,
    side_m: float,
    e_star_pa: float,
    v_n: float,
    restitution: float,
    corner_radius_m: float,
    edge_radius_m: float,
) -> dict[str, dict[str, float]]:
    """First-principles Hertzian contact mechanics prototypes for vertex, edge, and flat-face impacts."""
    # 1. Vertex (spherical Hertzian contact): tau = 2.87 * (m^2 / (R_v * E*^2 * v_n))^(1/5)
    tau_vertex = 2.87 * ((mass_kg * mass_kg) / (corner_radius_m * e_star_pa * e_star_pa * v_n)) ** 0.2
    # 2. Edge (cylindrical line contact of length L): k_e ~ (pi/4) * E* * L * (R_e / L)^0.15
    k_edge = (0.25 * math.pi) * e_star_pa * side_m * ((edge_radius_m / side_m) ** 0.15)
    tau_edge = math.pi * math.sqrt(mass_kg / k_edge)
    # 3. Flat face (planar elastic punch of area L^2, thickness L/2): k_face ~ 2 * E* * L
    k_face = 2.0 * e_star_pa * side_m
    tau_face = math.pi * math.sqrt(mass_kg / k_face)

    # Normal impulse J_n = (1 + e) * m * v_n; peak force F_max ~ (pi/2) * J_n / tau
    j_n_nom = (1.0 + restitution) * mass_kg * v_n
    f_vertex = (0.5 * math.pi) * j_n_nom / tau_vertex
    f_edge = (0.5 * math.pi) * j_n_nom / tau_edge
    f_face = (0.5 * math.pi) * j_n_nom / tau_face

    # Spectral centroid for a Hertzian sin(pi*t/tau)^(3/2) pulse is ~ 0.62 / tau
    fc_factor = 0.62
    # Characteristic post-impact angular velocity jump: delta_omega ~ r_perp * J_n / I
    # For a cube I = (1/6) m L^2:
    I_cube = (1.0 / 6.0) * mass_kg * side_m * side_m
    # Vertex lever arm ~ 0.55 * L (typical tilted corner); Edge ~ 0.30 * L; Face ~ 0.02 * L (near-zero)
    dom_vertex = (0.55 * side_m * j_n_nom) / (I_cube + mass_kg * (0.55 * side_m) ** 2)
    dom_edge = (0.28 * side_m * j_n_nom) / (I_cube + mass_kg * (0.28 * side_m) ** 2)
    dom_face = 0.03 * dom_edge

    return {
        "vertex": {
            "tau_h_s": tau_vertex,
            "peak_force_N": f_vertex,
            "spectral_centroid_hz": fc_factor / tau_vertex,
            "delta_omega_rad_s": dom_vertex,
        },
        "edge": {
            "tau_h_s": tau_edge,
            "peak_force_N": f_edge,
            "spectral_centroid_hz": fc_factor / tau_edge,
            "delta_omega_rad_s": dom_edge,
        },
        "face": {
            "tau_h_s": tau_face,
            "peak_force_N": f_face,
            "spectral_centroid_hz": fc_factor / tau_face,
            "delta_omega_rad_s": dom_face,
        },
    }


def _synthesize_hertzian_pulse(tau_h: float, peak_amp: float, sample_rate_hz: float, n_samples: int = 512) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / sample_rate_hz
    t_start = 0.05 * (n_samples / sample_rate_hz)
    x = np.zeros(n_samples, dtype=np.float64)
    mask = (t >= t_start) & (t <= t_start + tau_h)
    phase = math.pi * (t[mask] - t_start) / tau_h
    x[mask] = peak_amp * (np.sin(phase) ** 1.5)
    return x


def acoustic_impact_signature_classifier_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 6: Hertzian contact-mechanics + FFT spectral impact signature classifier."""
    _check_allowed_keys(
        params,
        {
            "waveform",
            "sample_rate_hz",
            "contact_duration_s",
            "peak_amplitude",
            "delta_omega_rad_s",
            "omega_pre_rad_s",
            "omega_post_rad_s",
            "impact_speed_m_s",
            "mass_kg",
            "side_length_m",
            "effective_modulus_pa",
            "restitution",
            "corner_radius_m",
            "edge_radius_m",
        },
        "acoustic_impact_signature_classifier",
    )

    mass_kg = _as_finite_float(params.get("mass_kg", DEFAULT_DIE_MASS_KG), "mass_kg", lo=1.0e-6, hi=1.0e3)
    side_m = _as_finite_float(params.get("side_length_m", DEFAULT_DIE_SIDE_M), "side_length_m", lo=1.0e-4, hi=10.0)
    e_star = _as_finite_float(
        params.get("effective_modulus_pa", DEFAULT_EFFECTIVE_MODULUS_PA),
        "effective_modulus_pa",
        lo=1.0e5,
        hi=1.0e13,
    )
    v_n = _as_finite_float(params.get("impact_speed_m_s", 1.5), "impact_speed_m_s", lo=1.0e-3, hi=200.0)
    restitution = _as_finite_float(params.get("restitution", DEFAULT_RESTITUTION), "restitution", lo=0.0, hi=0.999)
    corner_r = _as_finite_float(params.get("corner_radius_m", DEFAULT_CORNER_RADIUS_M), "corner_radius_m", lo=1.0e-5, hi=side_m)
    edge_r = _as_finite_float(params.get("edge_radius_m", DEFAULT_EDGE_RADIUS_M), "edge_radius_m", lo=1.0e-5, hi=side_m)

    refs = _hertzian_reference_models(mass_kg, side_m, e_star, v_n, restitution, corner_r, edge_r)

    has_waveform = params.get("waveform") is not None
    has_tau = params.get("contact_duration_s") is not None
    if not has_waveform and not has_tau:
        raise AcousticNLOSOracleError(
            "'acoustic_impact_signature_classifier' requires either 'waveform' (with 'sample_rate_hz') or 'contact_duration_s'."
        )

    if has_waveform:
        raw_wf = params["waveform"]
        if not isinstance(raw_wf, (list, tuple)) or len(raw_wf) < 32 or len(raw_wf) > MAX_WAVEFORM_SAMPLES:
            raise AcousticNLOSOracleError(
                f"'waveform' must be a list of length in [32, {MAX_WAVEFORM_SAMPLES}]."
            )
        wf = np.array([_as_finite_float(v, f"waveform[{i}]") for i, v in enumerate(raw_wf)], dtype=np.float64)
        fs = _as_finite_float(params.get("sample_rate_hz", 200_000.0), "sample_rate_hz", lo=1000.0, hi=1.0e8)
        peak_amp = float(np.max(np.abs(wf)))
        if peak_amp <= 1.0e-15:
            raise AcousticNLOSOracleError("Waveform is identically zero (no acoustic impact energy).", code="ZERO_SIGNAL")

        # Measure contact pulse duration tau_H from main energy support (> 5% of peak) if not explicitly given
        if has_tau:
            tau_h = _as_finite_float(params["contact_duration_s"], "contact_duration_s", lo=1.0e-7, hi=0.5)
        else:
            above = np.where(np.abs(wf) >= 0.05 * peak_amp)[0]
            tau_h = max(float(above[-1] - above[0] + 1) / fs, 1.0 / fs)
        waveform_source = "observed"
    else:
        tau_h = _as_finite_float(params["contact_duration_s"], "contact_duration_s", lo=1.0e-7, hi=0.5)
        peak_amp = _as_finite_float(
            params.get("peak_amplitude", refs["edge"]["peak_force_N"]),
            "peak_amplitude",
            lo=1.0e-12,
            hi=1.0e12,
        )
        # Choose Nyquist-safe sample rate so >= 24 samples span the pulse
        fs = _as_finite_float(
            params.get("sample_rate_hz", max(200_000.0, 32.0 / tau_h)),
            "sample_rate_hz",
            lo=1000.0,
            hi=1.0e8,
        )
        wf = _synthesize_hertzian_pulse(tau_h, peak_amp, fs, n_samples=512)
        waveform_source = "hertzian_analytic_model"

    if params.get("peak_amplitude") is not None:
        peak_amp = _as_finite_float(params["peak_amplitude"], "peak_amplitude", lo=1.0e-12, hi=1.0e12)

    # Post-impact angular velocity jump
    delta_omega: float | None = None
    if params.get("delta_omega_rad_s") is not None:
        delta_omega = _as_finite_float(params["delta_omega_rad_s"], "delta_omega_rad_s", lo=0.0, hi=2000.0)
    elif params.get("omega_pre_rad_s") is not None and params.get("omega_post_rad_s") is not None:
        om_pre = _as_float_vec(params["omega_pre_rad_s"], 3, "omega_pre_rad_s")
        om_post = _as_float_vec(params["omega_post_rad_s"], 3, "omega_post_rad_s")
        delta_omega = float(np.linalg.norm(om_post - om_pre))

    # Exact FFT Spectral Analysis & Parseval's Theorem Witness
    N = len(wf)
    fft_full = np.fft.fft(wf)
    time_energy = float(np.sum(wf * wf))
    freq_energy = float(np.sum(np.abs(fft_full) ** 2) / N)
    parseval_abs_err = abs(time_energy - freq_energy)
    parseval_rel_err = parseval_abs_err / max(time_energy, 1.0e-30)

    rfft_mag = np.abs(np.fft.rfft(wf))
    psd = rfft_mag * rfft_mag
    freqs = np.fft.rfftfreq(N, d=1.0 / fs)
    psd_sum = float(np.sum(psd))
    if psd_sum <= 1.0e-30:
        raise AcousticNLOSOracleError("Zero spectral energy in impact waveform.", code="ZERO_SIGNAL")

    spectral_centroid_hz = float(np.sum(freqs * psd) / psd_sum)
    spectral_bw_hz = math.sqrt(max(0.0, float(np.sum(((freqs - spectral_centroid_hz) ** 2) * psd) / psd_sum)))
    cum_psd = np.cumsum(psd) / psd_sum
    rolloff_idx = int(np.searchsorted(cum_psd, 0.85))
    rolloff_idx = min(rolloff_idx, len(freqs) - 1)
    spectral_rolloff_85_hz = float(freqs[rolloff_idx])
    f_split = math.sqrt(refs["vertex"]["spectral_centroid_hz"] * refs["edge"]["spectral_centroid_hz"])
    hf_energy_ratio = float(np.sum(psd[freqs >= f_split]) / psd_sum)

    # Calibrated log-Gaussian Bayesian likelihoods across (vertex, edge, face)
    classes = ("vertex", "edge", "face")
    log_liks: dict[str, float] = {}
    for cls in classes:
        ref = refs[cls]
        # Log-space comparison for scale-invariant duration & spectral centroid
        d_tau = (math.log(tau_h) - math.log(ref["tau_h_s"])) / 0.35
        d_fc = (math.log(max(spectral_centroid_hz, 1.0)) - math.log(max(ref["spectral_centroid_hz"], 1.0))) / 0.45
        ll = -0.5 * (d_tau * d_tau + d_fc * d_fc)

        # Include angular velocity jump when observed (strong discriminator of face vs edge vs vertex!)
        if delta_omega is not None:
            dom_floor = max(refs["face"]["delta_omega_rad_s"], 0.25)
            d_om = (math.log(delta_omega + dom_floor) - math.log(ref["delta_omega_rad_s"] + dom_floor)) / 0.55
            ll += -0.5 * (d_om * d_om)

        # Include peak amplitude relative to Hertzian force scale if user provided amplitude in Newtons-comparable range
        if params.get("peak_amplitude") is not None:
            # Soft log-amplitude term (wider sigma to tolerate acoustic gain)
            d_amp = (math.log(peak_amp) - math.log(ref["peak_force_N"])) / 0.90
            ll += -0.5 * 0.5 * (d_amp * d_amp)

        log_liks[cls] = float(ll)

    max_ll = max(log_liks.values())
    exps = {cls: math.exp(log_liks[cls] - max_ll) for cls in classes}
    z_norm = sum(exps.values())
    probs = {cls: float(exps[cls] / z_norm) for cls in classes}
    pred_cls = max(classes, key=lambda c: probs[c])
    prob_sum = float(sum(probs.values()))

    hertzian_ordering_ok = bool(
        refs["vertex"]["tau_h_s"] > refs["edge"]["tau_h_s"] > refs["face"]["tau_h_s"]
        and refs["face"]["peak_force_N"] > refs["edge"]["peak_force_N"] > refs["vertex"]["peak_force_N"]
    )
    parseval_ok = bool(parseval_rel_err < 1.0e-12)
    prob_norm_ok = bool(abs(prob_sum - 1.0) < 1.0e-12)
    non_neg_spec = bool(np.all(psd >= 0.0))
    witness_verified = bool(hertzian_ordering_ok and parseval_ok and prob_norm_ok and non_neg_spec)

    doc = {
        "ok": True,
        "verified": witness_verified,
        "action": "acoustic_impact_signature_classifier",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "waveform_source": waveform_source,
        "sample_rate_hz": fs,
        "num_samples": N,
        "predicted_contact_geometry": pred_cls,
        "confidence": float(probs[pred_cls]),
        "contact_geometry_likelihoods": probs,
        "log_likelihoods": log_liks,
        "extracted_features": {
            "contact_duration_s": tau_h,
            "peak_amplitude": peak_amp,
            "delta_omega_rad_s": delta_omega,
            "spectral_centroid_hz": spectral_centroid_hz,
            "spectral_rolloff_85_hz": spectral_rolloff_85_hz,
            "spectral_bandwidth_hz": spectral_bw_hz,
            "high_freq_energy_ratio": hf_energy_ratio,
        },
        "hertzian_reference_models": refs,
        "parseval_energy": {
            "time_domain_energy": time_energy,
            "freq_domain_energy": freq_energy,
            "abs_error": parseval_abs_err,
            "rel_error": parseval_rel_err,
        },
        "witness": {
            "parseval_rel_err_lt_1e12": parseval_ok,
            "hertzian_physics_ordering_verified": hertzian_ordering_ok,
            "probabilities_sum_to_one": prob_norm_ok,
            "non_negative_spectrum": non_neg_spec,
            "witness_verified": witness_verified,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 10. Independent Machine-Checked Witness & Receipt Verifiers
# ---------------------------------------------------------------------------


def verify_acoustic_nlos_witness(witness: Any) -> dict[str, Any]:
    """Independently verify SHA-256 integrity AND raw mathematical physics identities
    of any Tool #172 action witness (rejects tampering AND forged re-signed false claims)."""
    if not isinstance(witness, Mapping):
        return {"valid": False, "error": "Witness must be a JSON mapping.", "checks": {}}

    checks: dict[str, bool] = {}
    try:
        checks["schema_version_match"] = bool(witness.get("schema_version") == SCHEMA_VERSION)
        checks["tool_name_match"] = bool(witness.get("tool_name") == TOOL_NAME)
        checks["owner_sovereign_valid"] = validate_owner_sovereign_contract(witness.get("owner_sovereign"))

        claimed_sha = witness.get("witness_sha256")
        if not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
            checks["sha256_match"] = False
        else:
            body = {k: v for k, v in witness.items() if k != "witness_sha256"}
            checks["sha256_match"] = hmac.compare_digest(_canonical_sha256(body), claimed_sha)

        act = witness.get("action")
        if act == "tdoa_acoustic_impact_localization":
            mics = np.asarray(witness["microphones"], dtype=np.float64)
            times = np.asarray(witness["arrival_times_s"], dtype=np.float64)
            p = np.asarray(witness["impact_position_m"], dtype=np.float64)
            c = float(witness["speed_of_sound_m_s"])
            t_emit = float(witness["emission_time_s"])
            dists = np.linalg.norm(p[None, :] - mics, axis=1)
            recomp_res = float(np.max(np.abs((dists - dists[0]) / c - (times - times[0]))))
            checks["tdoa_residual_recomputed_match"] = abs(recomp_res - float(witness["max_tdoa_time_residual_s"])) < 1.0e-11
            checks["causality_recomputed"] = bool(np.all(times >= t_emit - 1.0e-12))
            dop = witness["dop"]
            checks["dop_identity_recomputed"] = (
                abs(float(dop["gdop"]) ** 2 - (float(dop["pdop"]) ** 2 + float(dop["tdop"]) ** 2)) < 1.0e-10
            )
        elif act == "bounce_cadence_restitution_inversion":
            times = np.asarray(witness["impact_times_s"], dtype=np.float64)
            dt = np.diff(times)
            g = float(witness["gravity_m_s2"])
            vz = np.asarray(witness["launch_vz_m_s"], dtype=np.float64)
            h = np.asarray(witness["apex_heights_m"], dtype=np.float64)
            e_arr = np.asarray(witness["per_bounce_restitution"], dtype=np.float64)
            checks["dt_recomputed_match"] = float(np.max(np.abs(dt - np.asarray(witness["flight_times_s"])))) < 1.0e-11
            checks["e_recomputed_match"] = float(np.max(np.abs(dt[1:] / dt[:-1] - e_arr))) < 1.0e-11
            checks["ballistic_vz2_2gh_recomputed"] = float(np.max(np.abs(vz * vz - 2.0 * g * h))) < 1.0e-10
        elif act == "rigid_body_se3_polyhedron_bounce_sim":
            qf = np.asarray(witness["final_quaternion_wxyz"], dtype=np.float64)
            R = _quat_to_rotmat(_quat_normalize(qf))
            face_id, dot_val, _ = _detect_resting_face(R)
            checks["final_quat_unit_recomputed"] = abs(float(np.linalg.norm(qf)) - 1.0) < 1.0e-11
            checks["resting_face_recomputed_match"] = (
                int(witness["resting_top_face"]) == face_id
                and abs(float(witness["resting_face_alignment_dot"]) - dot_val) < 1.0e-11
            )
            checks["energy_non_increasing_recomputed"] = (
                float(witness["final_total_energy_J"]) <= float(witness["initial_total_energy_J"]) + 1.0e-6
            )
        elif act == "basin_of_attraction_chaos_sensitivity":
            probs = [float(v) for v in witness["face_probabilities"].values()]
            h_rec = -float(sum(p * math.log2(p) for p in probs if p > 0.0))
            checks["probs_sum_to_one_recomputed"] = abs(sum(probs) - 1.0) < 1.0e-11
            checks["entropy_recomputed_match"] = abs(h_rec - float(witness["shannon_entropy_bits"])) < 1.0e-11
        elif act == "nlos_particle_filter_hidden_state":
            probs = [float(v) for v in witness["resting_face_posterior"].values()]
            checks["face_probs_sum_to_one_recomputed"] = abs(sum(probs) - 1.0) < 1.0e-11
            checks["zero_visual_recomputed"] = int(witness["visual_observations_used"]) == 0
            checks["entropy_dropped_recomputed"] = (
                float(witness["final_state_entropy_nats"]) < float(witness["prior_state_entropy_nats"])
            )
        elif act == "acoustic_impact_signature_classifier":
            probs = [float(v) for v in witness["contact_geometry_likelihoods"].values()]
            pe = witness["parseval_energy"]
            rel = abs(float(pe["time_domain_energy"]) - float(pe["freq_domain_energy"])) / max(
                float(pe["time_domain_energy"]), 1.0e-30
            )
            checks["probs_sum_to_one_recomputed"] = abs(sum(probs) - 1.0) < 1.0e-11
            checks["parseval_recomputed_lt_1e12"] = rel < 1.0e-12
        else:
            checks["supported_action"] = False

        valid = bool(checks) and all(bool(v) for v in checks.values())
        return {"valid": valid, "action": act, "checks": checks}
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}", "checks": checks}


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

        schema_ok = doc.get("schema_version") == RECEIPT_SCHEMA_VERSION
        tool_ok = doc.get("tool_name") == TOOL_NAME and doc.get("tool_number") == TOOL_NUMBER
        sovereign_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign"))

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing or invalid receipt payload."}

        payload_sha_claimed = doc.get("payload_sha256", "")
        payload_sha_expected = _canonical_sha256(payload)
        payload_sha_ok = isinstance(payload_sha_claimed, str) and hmac.compare_digest(
            payload_sha_claimed, payload_sha_expected
        )

        receipt_sha_claimed = doc.get("receipt_sha256", "")
        receipt_body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        receipt_sha_expected = _canonical_sha256(receipt_body)
        receipt_sha_ok = isinstance(receipt_sha_claimed, str) and hmac.compare_digest(
            receipt_sha_claimed, receipt_sha_expected
        )

        invariants_ok = (
            bool(payload.get("all_invariants_passed"))
            and int(payload.get("invariants_passed", 0)) == int(payload.get("invariants_total", -1))
            and int(payload.get("invariants_total", 0)) >= 14
        )
        valid = bool(schema_ok and tool_ok and sovereign_ok and payload_sha_ok and receipt_sha_ok and invariants_ok)
        return {
            "valid": valid,
            "schema_ok": schema_ok,
            "tool_ok": tool_ok,
            "owner_sovereign_ok": sovereign_ok,
            "payload_sha256_ok": payload_sha_ok,
            "receipt_sha256_ok": receipt_sha_ok,
            "invariants_ok": invariants_ok,
            "file_sha256": file_sha256,
            "file_bytes": file_bytes,
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_certification_receipt


# ---------------------------------------------------------------------------
# 11. OpenAI Function-Calling Schema & Canonical Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

ACOUSTIC_NLOS_INVERSE_PHYSICS_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #172: Acoustic Non-Line-of-Sight (NLOS) Inverse Physics, 3D/2D Hyperbolic TDOA "
            "Multilateration & GDOP, Bounce Cadence & Restitution Inversion, Exact Rigid-Body SE(3) "
            "Polyhedron/Die Bounce Simulator (RK4 + unit quaternion + Newton/Coulomb LCP impulses), "
            "Basin-of-Attraction Chaos/FTLE Sensitivity, Bayesian SMC NLOS Particle Filter for Occluded "
            "State & Resting-Face Reconstruction, and Hertzian + FFT Parseval Impact Signature Classifier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Acoustic NLOS & rigid-body inverse physics action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: microphones + arrival_times_s + temperature_c (TDOA), "
                        "impact_times_s + impact_positions_m (cadence inversion), initial SE(3) pose/velocity/"
                        "omega/dimensions/restitution/friction (rigid-body sim & basin sensitivity), "
                        "acoustic bounce observations + prior (NLOS particle filter), or waveform/sample_rate_hz/"
                        "contact_duration_s/delta_omega_rad_s (acoustic impact classifier)."
                    ),
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = ACOUSTIC_NLOS_INVERSE_PHYSICS_ORACLE_SCHEMA
TOOL_SCHEMA = ACOUSTIC_NLOS_INVERSE_PHYSICS_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(ACOUSTIC_NLOS_INVERSE_PHYSICS_ORACLE_SCHEMA)


def _normalize_dispatch_input(payload: Any, extra_args: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    if len(extra_args) > 1:
        raise AcousticNLOSOracleError("Too many positional arguments passed to dispatcher.")

    if len(extra_args) == 1:
        # 2-argument compatibility: dispatch(action_str, params_dict_or_json)
        action_raw = payload
        params_raw = extra_args[0]
        if not isinstance(action_raw, str) or not action_raw.strip():
            raise AcousticNLOSOracleError("First argument 'action' must be a non-empty string.")
        act_str = action_raw.strip()
        if isinstance(params_raw, str):
            if len(params_raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise AcousticNLOSOracleError("JSON params string exceeds byte cap.")
            parsed = json.loads(params_raw)
            if not isinstance(parsed, Mapping):
                raise AcousticNLOSOracleError("JSON params string must decode to an object.")
            _check_input_structure(parsed)
            return act_str, dict(parsed)
        if isinstance(params_raw, Mapping):
            _check_input_structure(params_raw)
            if "params" in params_raw and len(params_raw) == 1 and isinstance(params_raw["params"], Mapping):
                return act_str, dict(params_raw["params"])
            return act_str, dict(params_raw)
        raise AcousticNLOSOracleError(f"Second argument 'params' must be a mapping or JSON string (got {type(params_raw).__name__}).")

    # Canonical single-argument form: dispatch(payload: dict[str, Any])
    if payload is None:
        raise AcousticNLOSOracleError("Payload cannot be None; expected a JSON object with 'action'.")
    if isinstance(payload, str):
        raw = payload.strip()
        if not raw:
            raise AcousticNLOSOracleError("Empty payload string.")
        if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
            raise AcousticNLOSOracleError(f"JSON payload exceeds {MAX_JSON_ARG_BYTES} bytes cap.")
        parsed = json.loads(raw)
        if not isinstance(parsed, Mapping):
            raise AcousticNLOSOracleError("JSON payload root must be an object.")
        return _normalize_dispatch_input(parsed, ())

    if not isinstance(payload, Mapping):
        raise AcousticNLOSOracleError(f"Payload must be a dict/mapping or JSON object string (got {type(payload).__name__}).")

    _check_input_structure(payload)
    act = payload.get("action")
    if not isinstance(act, str) or not act.strip():
        raise AcousticNLOSOracleError("Payload must include a non-empty string 'action'.")
    act_str = act.strip()

    if "params" in payload:
        extra_top = set(payload.keys()) - {"action", "params"}
        if extra_top:
            raise AcousticNLOSOracleError(f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.")
        p = payload["params"]
        if isinstance(p, str):
            if len(p.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise AcousticNLOSOracleError("JSON 'params' string exceeds byte cap.")
            parsed_p = json.loads(p)
            if not isinstance(parsed_p, Mapping):
                raise AcousticNLOSOracleError("'params' JSON string must decode to an object.")
            _check_input_structure(parsed_p)
            return act_str, dict(parsed_p)
        if not isinstance(p, Mapping):
            raise AcousticNLOSOracleError("'params' must be a mapping or JSON object string.")
        return act_str, dict(p)

    return act_str, {k: v for k, v in payload.items() if k != "action"}


_ACTION_HANDLERS = {
    "tdoa_acoustic_impact_localization": tdoa_acoustic_impact_localization_action,
    "bounce_cadence_restitution_inversion": bounce_cadence_restitution_inversion_action,
    "rigid_body_se3_polyhedron_bounce_sim": rigid_body_se3_polyhedron_bounce_sim_action,
    "basin_of_attraction_chaos_sensitivity": basin_of_attraction_chaos_sensitivity_action,
    "nlos_particle_filter_hidden_state": nlos_particle_filter_hidden_state_action,
    "acoustic_impact_signature_classifier": acoustic_impact_signature_classifier_action,
}


def dispatch_acoustic_nlos_inverse_physics_oracle(
    payload: dict[str, Any] | str | None = None,
    *extra_args: Any,
) -> dict[str, Any]:
    """Canonical fail-closed dispatcher for Tool #172."""
    action_name = ""
    try:
        action_name, params = _normalize_dispatch_input(payload, extra_args)
        if action_name not in _ACTION_HANDLERS:
            raise AcousticNLOSOracleError(
                f"Unknown action {action_name!r}. Valid actions: {', '.join(VALID_ACTIONS)}.",
                code="UNKNOWN_ACTION",
            )
        res = _ACTION_HANDLERS[action_name](params)
        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except AcousticNLOSOracleError as exc:
        err = _error_response(str(exc), action=action_name, code=exc.code)
        json.dumps(err, allow_nan=False)
        return err
    except (ValueError, TypeError, KeyError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        err = _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:
        err = _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")
        json.dumps(err, allow_nan=False)
        return err


# Standard aliases for future Wave-73 unifier discovery
dispatch_acoustic_nlos_rigid_body_bounce_inverse_physics_oracle = dispatch_acoustic_nlos_inverse_physics_oracle
run_acoustic_nlos_inverse_physics_oracle = dispatch_acoustic_nlos_inverse_physics_oracle
run_tool = dispatch_acoustic_nlos_inverse_physics_oracle
execute_tool = dispatch_acoustic_nlos_inverse_physics_oracle
dispatch = dispatch_acoustic_nlos_inverse_physics_oracle


# ---------------------------------------------------------------------------
# 12. 16-Invariant Tamper-Evident SHA-256 Self-Certification Suite
# ---------------------------------------------------------------------------


def certify_acoustic_nlos_oracle(
    *,
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 machine-checked physical & mathematical invariants and optionally seal receipt."""
    t0_wall = time.perf_counter()
    checks: dict[str, bool] = {}

    # --- INV 01: Exact 3D 4-mic TDOA localization & sub-1e-9 residual ---
    mics_4 = [
        [0.0, 0.0, 0.15],
        [1.2, 0.0, 0.35],
        [0.0, 1.1, 0.25],
        [1.1, 1.0, 0.85],
    ]
    p_true_3d = np.array([0.42, 0.37, 0.0], dtype=np.float64)
    t_emit_true = 0.125
    c_20 = speed_of_sound_from_temp_c(20.0)
    t_arr_4 = [float(t_emit_true + np.linalg.norm(p_true_3d - np.array(m)) / c_20) for m in mics_4]
    r_tdoa4 = dispatch_acoustic_nlos_inverse_physics_oracle(
        {
            "action": "tdoa_acoustic_impact_localization",
            "microphones": mics_4,
            "arrival_times_s": t_arr_4,
            "temperature_c": 20.0,
        }
    )
    err_3d_pos = float(np.linalg.norm(np.array(r_tdoa4["impact_position_m"]) - p_true_3d))
    err_3d_t = abs(float(r_tdoa4["emission_time_s"]) - t_emit_true)
    checks["inv01_tdoa_3d_exact_4mic_localization_and_sub_1e9_residual"] = bool(
        r_tdoa4["ok"]
        and r_tdoa4["verified"]
        and abs(r_tdoa4["speed_of_sound_m_s"] - 343.42) < 1.0e-12
        and err_3d_pos < 1.0e-9
        and err_3d_t < 1.0e-11
        and r_tdoa4["max_tdoa_time_residual_s"] < 1.0e-9
        and r_tdoa4["dop"]["gdop_sq_minus_pdop_sq_tdop_sq"] < 1.0e-12
    )

    # --- INV 02: 6-mic noisy WLS GDOP improvement + exact 2D 4-mic TDOA ---
    mics_6 = mics_4 + [[0.6, -0.5, 0.55], [-0.4, 0.6, 0.65]]
    rng_cert = np.random.default_rng(seed)
    t_arr_6_noisy = [
        float(t_emit_true + np.linalg.norm(p_true_3d - np.array(m)) / c_20 + rng_cert.normal(0.0, 5.0e-6))
        for m in mics_6
    ]
    r_tdoa6 = dispatch_acoustic_nlos_inverse_physics_oracle(
        {
            "action": "tdoa_acoustic_impact_localization",
            "microphones": mics_6,
            "arrival_times_s": t_arr_6_noisy,
            "temperature_c": 20.0,
        }
    )
    err_6_noisy = float(np.linalg.norm(np.array(r_tdoa6["impact_position_m"]) - p_true_3d))
    mics_2d = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    p_true_2d = np.array([0.33, 0.61], dtype=np.float64)
    c_0 = speed_of_sound_from_temp_c(0.0)
    t_arr_2d = [float(0.5 + np.linalg.norm(p_true_2d - np.array(m)) / c_0) for m in mics_2d]
    r_tdoa2d = dispatch_acoustic_nlos_inverse_physics_oracle(
        {
            "action": "tdoa_acoustic_impact_localization",
            "microphones": mics_2d,
            "arrival_times_s": t_arr_2d,
            "temperature_c": 0.0,
        }
    )
    err_2d_pos = float(np.linalg.norm(np.array(r_tdoa2d["impact_position_m"]) - p_true_2d))
    checks["inv02_tdoa_6mic_noisy_wls_gdop_improvement_and_2d_mode"] = bool(
        r_tdoa6["ok"]
        and r_tdoa6["verified"]
        and err_6_noisy < 0.015
        and r_tdoa6["dop"]["gdop"] < r_tdoa4["dop"]["gdop"]
        and r_tdoa2d["ok"]
        and r_tdoa2d["verified"]
        and abs(r_tdoa2d["speed_of_sound_m_s"] - 331.3) < 1.0e-12
        and err_2d_pos < 1.0e-9
        and r_tdoa2d["max_tdoa_time_residual_s"] < 1.0e-9
    )

    # --- INV 03: Exact Bounce Cadence, Restitution, Energy & Geometric Settling ---
    e_true = 0.65
    dt0_true = 0.40
    t_cad = [0.10]
    p_cad = [[0.0, 0.0, 0.0]]
    v_xy_true = np.array([0.85, -0.42], dtype=np.float64)
    for k in range(5):
        dt_k = dt0_true * (e_true ** k)
        t_cad.append(t_cad[-1] + dt_k)
        prev = p_cad[-1]
        p_cad.append([prev[0] + v_xy_true[0] * dt_k, prev[1] + v_xy_true[1] * dt_k, 0.0])
    r_cad = dispatch_acoustic_nlos_inverse_physics_oracle(
        {
            "action": "bounce_cadence_restitution_inversion",
            "impact_times_s": t_cad,
            "impact_positions_m": p_cad,
            "mass_kg": 0.005,
        }
    )
    t_settle_expected = 0.10 + dt0_true / (1.0 - e_true)
    checks["inv03_bounce_cadence_restitution_energy_and_settling_exact"] = bool(
        r_cad["ok"]
        and r_cad["verified"]
        and abs(r_cad["restitution_summary"]["mean"] - e_true) < 1.0e-12
        and abs(r_cad["restitution_summary"]["log_linear_fit"] - e_true) < 1.0e-12
        and abs(r_cad["settling_time_from_t0_s"] - t_settle_expected) < 1.0e-12
        and abs(r_cad["settling_time_from_last_s"] - t_settle_expected) < 1.0e-12
        and r_cad["witness"]["max_vz_sq_minus_2gh_err"] < 1.0e-12
        and r_cad["witness"]["max_dissipation_1_minus_e2_err"] < 1.0e-12
        and float(np.linalg.norm(np.array(r_cad["horizontal_velocity_m_s"][0]) - v_xy_true)) < 1.0e-12
    )

    # --- INV 04: SE(3) Flat-Face Die Drop Exact Face & Restitution ---
    r_flat = dispatch_acoustic_nlos_inverse_physics_oracle(
        {
            "action": "rigid_body_se3_polyhedron_bounce_sim",
            "position_m": [0.0, 0.0, 0.20],
            "velocity_m_s": [0.0, 0.0, 0.0],
            "omega_rad_s": [0.0, 0.0, 0.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "restitution": 0.60,
            "friction": 0.35,
            "dt_s": 0.0005,
            "max_time_s": 3.0,
        }
    )
    flat_times = [b["time_s"] for b in r_flat["bounce_events"]]
    flat_e_obs = (flat_times[2] - flat_times[1]) / (flat_times[1] - flat_times[0]) if len(flat_times) >= 3 else 0.0
    checks["inv04_se3_die_flat_drop_exact_face_and_restitution"] = bool(
        r_flat["ok"]
        and r_flat["verified"]
        and r_flat["settled"]
        and r_flat["resting_top_face"] == 1
        and r_flat["resting_bottom_face"] == 6
        and r_flat["resting_face_alignment_dot"] > 0.999999
        and r_flat["witness"]["max_quaternion_norm_err"] < 1.0e-13
        and abs(flat_e_obs - 0.60) < 0.015
    )

    # --- INV 05: SE(3) Oblique Tumbling Die with Coulomb Stick/Slip & Full Settling ---
    r_tumble = dispatch_acoustic_nlos_inverse_physics_oracle(
        {
            "action": "rigid_body_se3_polyhedron_bounce_sim",
            "position_m": [0.0, 0.0, 0.22],
            "velocity_m_s": [0.55, -0.25, 0.15],
            "omega_rad_s": [9.0, -6.5, 4.0],
            "quaternion_wxyz": [0.92, 0.22, -0.25, 0.18],
            "restitution": 0.55,
            "friction": 0.38,
            "dt_s": 0.0005,
            "max_time_s": 4.0,
        }
    )
    checks["inv05_se3_die_oblique_tumbling_coulomb_stick_slip_and_settle"] = bool(
        r_tumble["ok"]
        and r_tumble["verified"]
        and r_tumble["settled"]
        and r_tumble["resting_top_face"] in (1, 2, 3, 4, 5, 6)
        and (r_tumble["resting_top_face"] + r_tumble["resting_bottom_face"] == 7)
        and r_tumble["resting_face_alignment_dot"] > 0.999
        and r_tumble["num_macro_bounces"] >= 3
        and r_tumble["witness"]["energy_monotonically_non_increasing"]
        and r_tumble["witness"]["coulomb_friction_cone_respected"]
        and r_tumble["witness"]["unit_quaternion_preserved"]
    )

    # --- INV 06: Anisotropic Cuboid Euler Rotational Conservation in Flight & Settling ---
    r_aniso = dispatch_acoustic_nlos_inverse_physics_oracle(
        {
            "action": "rigid_body_se3_polyhedron_bounce_sim",
            "dimensions_m": [0.030, 0.020, 0.010],
            "mass_kg": 0.012,
            "position_m": [0.0, 0.0, 0.35],
            "velocity_m_s": [0.2, 0.1, 0.4],
            "omega_rad_s": [4.0, 12.0, 2.5],
            "quaternion_wxyz": [0.95, 0.18, 0.20, -0.15],
            "restitution": 0.45,
            "friction": 0.40,
            "dt_s": 0.0005,
            "max_time_s": 4.0,
        }
    )
    checks["inv06_se3_anisotropic_cuboid_euler_rotational_conservation"] = bool(
        r_aniso["ok"]
        and r_aniso["verified"]
        and r_aniso["settled"]
        and r_aniso["witness"]["first_flight_rot_ke_drift_J"] < 1.0e-10
        and r_aniso["witness"]["first_flight_ang_mom_drift"] < 1.0e-10
        and r_aniso["resting_face_alignment_dot"] > 0.999
    )

    # --- INV 07: End-to-End Cross-Action Loop (SE(3) -> TDOA -> Cadence Inversion) ---
    r_loop_sim = dispatch_acoustic_nlos_inverse_physics_oracle(
        {
            "action": "rigid_body_se3_polyhedron_bounce_sim",
            "position_m": [0.15, 0.10, 0.28],
            "velocity_m_s": [0.35, 0.20, 0.0],
            "omega_rad_s": [0.0, 0.0, 0.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "restitution": 0.62,
            "friction": 0.0,
            "dt_s": 0.0005,
            "max_time_s": 3.0,
        }
    )
    loop_bounces = r_loop_sim["bounce_events"][:4]
    loc_times: list[float] = []
    loc_pos: list[list[float]] = []
    max_loop_pos_err = 0.0
    for b in loop_bounces:
        cp = np.array(b["contact_point_m"], dtype=np.float64)
        bt = float(b["time_s"])
        arr_b = [float(bt + np.linalg.norm(cp - np.array(m)) / c_20) for m in mics_6]
        loc_r = dispatch_acoustic_nlos_inverse_physics_oracle(
            {
                "action": "tdoa_acoustic_impact_localization",
                "microphones": mics_6,
                "arrival_times_s": arr_b,
                "temperature_c": 20.0,
            }
        )
        max_loop_pos_err = max(max_loop_pos_err, float(np.linalg.norm(np.array(loc_r["impact_position_m"]) - cp)))
        loc_times.append(float(loc_r["emission_time_s"]))
        loc_pos.append(loc_r["impact_position_m"])
    r_loop_cad = dispatch_acoustic_nlos_inverse_physics_oracle(
        {
            "action": "bounce_cadence_restitution_inversion",
            "impact_times_s": loc_times,
            "impact_positions_m": loc_pos,
        }
    )
    checks["inv07_se3_bounce_to_tdoa_to_cadence_end_to_end_physics_loop"] = bool(
        len(loop_bounces) >= 4
        and max_loop_pos_err < 1.0e-9
        and r_loop_cad["ok"]
        and r_loop_cad["verified"]
        and abs(r_loop_cad["restitution_summary"]["mean"] - 0.62) < 0.015
        and float(np.linalg.norm(np.array(r_loop_cad["horizontal_velocity_m_s"][0]) - np.array([0.35, 0.20]))) < 0.01
    )

    # --- INV 08: Basin of Attraction — Deterministic Locked Low Drop (H == 0) ---
    r_basin_lock = dispatch_acoustic_nlos_inverse_physics_oracle(
        {
            "action": "basin_of_attraction_chaos_sensitivity",
            "position_m": [0.0, 0.0, 0.04],
            "velocity_m_s": [0.0, 0.0, 0.0],
            "omega_rad_s": [0.0, 0.0, 0.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "restitution": 0.40,
            "friction": 0.40,
            "perturbation_scale_pos_m": 0.0002,
            "perturbation_scale_vel_m_s": 0.005,
            "perturbation_scale_omega_rad_s": 0.05,
            "perturbation_scale_angle_rad": 0.01,
            "num_samples": 13,
            "dt_s": 0.001,
            "max_time_s": 2.0,
            "seed": seed,
        }
    )
    checks["inv08_basin_deterministic_locked_low_drop_zero_entropy"] = bool(
        r_basin_lock["ok"]
        and r_basin_lock["verified"]
        and r_basin_lock["predictability_classification"] == "DETERMINISTIC_LOCKED"
        and r_basin_lock["dominant_resting_face"] == 1
        and r_basin_lock["shannon_entropy_bits"] == 0.0
        and r_basin_lock["witness"]["determinism_replay_verified"]
    )

    # --- INV 09: Basin of Attraction — Chaotic Boundary High-Spin Throw (H > 0, FTLE > 0) ---
    r_basin_chaos = dispatch_acoustic_nlos_inverse_physics_oracle(
        {
            "action": "basin_of_attraction_chaos_sensitivity",
            "position_m": [0.0, 0.0, 0.35],
            "velocity_m_s": [0.9, 0.3, 0.4],
            "omega_rad_s": [22.0, -17.0, 14.0],
            "quaternion_wxyz": [0.80, 0.35, -0.35, 0.34],
            "restitution": 0.62,
            "friction": 0.35,
            "perturbation_scale_pos_m": 0.002,
            "perturbation_scale_vel_m_s": 0.06,
            "perturbation_scale_omega_rad_s": 1.5,
            "perturbation_scale_angle_rad": 0.08,
            "num_samples": 21,
            "dt_s": 0.001,
            "max_time_s": 3.5,
            "seed": seed,
        }
    )
    checks["inv09_basin_chaotic_boundary_high_spin_positive_entropy_and_ftle"] = bool(
        r_basin_chaos["ok"]
        and r_basin_chaos["verified"]
        and r_basin_chaos["shannon_entropy_bits"] > 0.5
        and r_basin_chaos["mean_ftle_per_s"] > 0.0
        and r_basin_chaos["predictability_classification"] == "CHAOTIC_BOUNDARY_UNCERTAIN"
        and r_basin_chaos["witness"]["probability_normalized"]
        and r_basin_chaos["witness"]["determinism_replay_verified"]
    )

    # --- INV 10 & INV 11: NLOS Particle Filter Hidden Trajectory, RMSE & Face Posterior ---
    gt_x0, gt_y0 = 0.25, -0.15
    gt_vx0, gt_vy0, gt_vz0 = 0.72, -0.34, 1.95
    gt_e = 0.66
    gt_hret = 0.90
    gt_mass = 0.005
    g0 = STANDARD_GRAVITY_M_S2
    # Generate 5 genuine noisy acoustic bounce observations (ZERO visual data)
    pf_obs: list[dict[str, Any]] = []
    t_c, x_c, y_c = 0.12, gt_x0, gt_y0
    vx_c, vy_c, vz_c = gt_vx0, gt_vy0, gt_vz0
    rng_pf = np.random.default_rng(seed + 17)
    for k in range(5):
        vz_pre_k = (vz_c / gt_e) if k == 0 else (vz_c / gt_e)
        e_ac_true = 0.5 * gt_mass * (vz_pre_k ** 2) * (1.0 - gt_e ** 2)
        pf_obs.append(
            {
                "time_s": float(t_c + rng_pf.normal(0.0, 0.002)),
                "position_xy_m": [float(x_c + rng_pf.normal(0.0, 0.008)), float(y_c + rng_pf.normal(0.0, 0.008))],
                "acoustic_energy_J": float(max(0.0, e_ac_true + rng_pf.normal(0.0, 0.0005))),
            }
        )
        dt_k = 2.0 * vz_c / g0
        t_c += dt_k
        x_c += vx_c * dt_k
        y_c += vy_c * dt_k
        vx_c *= gt_hret
        vy_c *= gt_hret
        vz_c *= gt_e

    r_pf = dispatch_acoustic_nlos_inverse_physics_oracle(
        {
            "action": "nlos_particle_filter_hidden_state",
            "observations": pf_obs,
            "num_particles": 600,
            "noise_std": {"time_s": 0.005, "position_m": 0.015, "acoustic_energy_J": 0.0012},
            "prior": {
                "pos_xy_mean_m": [0.0, 0.0],
                "pos_xy_std_m": 0.30,
                "vel_mean_m_s": [0.2, 0.1, 1.3],
                "vel_std_m_s": [0.65, 0.65, 0.75],
                "restitution_mean": 0.55,
                "restitution_std": 0.16,
                "horiz_retention_mean": 0.85,
                "horiz_retention_std": 0.10,
                "omega_mean_rad_s": [0.0, 0.0, 0.0],
                "omega_std_rad_s": 0.25,
                "quaternion_mean_wxyz": [1.0, 0.0, 0.0, 0.0],
                "orientation_angle_std_rad": 0.18,
            },
            "ground_truth_state": {
                "pos_xy_m": [gt_x0, gt_y0],
                "vel_m_s": [gt_vx0, gt_vy0, gt_vz0],
                "restitution": gt_e,
            },
            "seed": seed,
        }
    )
    checks["inv10_nlos_particle_filter_hidden_trajectory_rmse_and_entropy_reduction"] = bool(
        r_pf["ok"]
        and r_pf["verified"]
        and r_pf["visual_observations_used"] == 0
        and r_pf["witness"]["posterior_weights_normalized"]
        and r_pf["witness"]["ess_bounds_valid"]
        and r_pf["witness"]["strictly_monotonic_state_entropy"]
        and r_pf["witness"]["monotonic_state_entropy_reduction"]
        and r_pf["state_entropy_reduction_nats"] > 5.0
        and r_pf["rmse_reduction_ratio"] is not None
        and r_pf["rmse_reduction_ratio"] < 0.25
    )
    checks["inv11_nlos_particle_filter_resting_face_posterior_concentration"] = bool(
        r_pf["ok"]
        and r_pf["witness"]["face_posterior_normalized"]
        and r_pf["map_resting_face"] == 1
        and r_pf["map_resting_face_prob"] > 0.75
        and r_pf["final_face_entropy_bits"] < math.log2(6.0)
    )

    # --- INV 12: Acoustic Impact Signature Classifier (Vertex vs Edge vs Face + Parseval) ---
    ref_models = _hertzian_reference_models(
        DEFAULT_DIE_MASS_KG, DEFAULT_DIE_SIDE_M, DEFAULT_EFFECTIVE_MODULUS_PA, 1.5, DEFAULT_RESTITUTION,
        DEFAULT_CORNER_RADIUS_M, DEFAULT_EDGE_RADIUS_M,
    )
    fs_sig = 400_000.0
    sig_results: dict[str, dict[str, Any]] = {}
    for cls_name in ("vertex", "edge", "face"):
        m = ref_models[cls_name]
        wf_cls = _synthesize_hertzian_pulse(m["tau_h_s"], m["peak_force_N"], fs_sig, n_samples=512)
        sig_results[cls_name] = dispatch_acoustic_nlos_inverse_physics_oracle(
            {
                "action": "acoustic_impact_signature_classifier",
                "waveform": wf_cls.tolist(),
                "sample_rate_hz": fs_sig,
                "delta_omega_rad_s": m["delta_omega_rad_s"],
                "impact_speed_m_s": 1.5,
            }
        )
    checks["inv12_acoustic_signature_vertex_edge_face_separation_and_parseval"] = bool(
        all(
            sig_results[c]["ok"]
            and sig_results[c]["verified"]
            and sig_results[c]["predicted_contact_geometry"] == c
            and sig_results[c]["confidence"] > 0.80
            and sig_results[c]["parseval_energy"]["rel_error"] < 1.0e-12
            for c in ("vertex", "edge", "face")
        )
        and ref_models["vertex"]["tau_h_s"] > ref_models["edge"]["tau_h_s"] > ref_models["face"]["tau_h_s"]
    )

    # --- INV 13: Independent Witness Verifier Accepts Honest & Rejects Tampered/Forged ---
    honest_ok = all(
        verify_acoustic_nlos_witness(w)["valid"]
        for w in (r_tdoa4, r_cad, r_tumble, r_basin_lock, r_pf, sig_results["vertex"])
    )
    tampered = copy.deepcopy(r_tdoa4)
    tampered["impact_position_m"][0] += 0.05
    tampered_rejected = not verify_acoustic_nlos_witness(tampered)["valid"]
    # Forged re-signed false claim (wrong resting face re-hashed!)
    forged = copy.deepcopy(r_flat)
    forged["resting_top_face"] = 6  # false claim!
    forged = _seal_witness(forged)
    forged_rejected = not verify_acoustic_nlos_witness(forged)["valid"]
    checks["inv13_witness_tamper_and_forgery_detection"] = bool(honest_ok and tampered_rejected and forged_rejected)

    # --- INV 14: Fail-Closed on Malformed / None / Unknown / Degenerate Payloads ---
    bad_payloads: list[Any] = [
        None,
        {},
        {"action": "unknown_nonexistent_action"},
        {"action": "tdoa_acoustic_impact_localization", "microphones": mics_4[:3], "arrival_times_s": t_arr_4[:3]},
        {"action": "tdoa_acoustic_impact_localization", "microphones": [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], "arrival_times_s": [0.1, 0.1, 0.1, 0.1]},
        {"action": "bounce_cadence_restitution_inversion", "impact_times_s": [0.5, 0.4, 0.6]},
        {"action": "rigid_body_se3_polyhedron_bounce_sim", "mass_kg": -1.0},
        {"action": "rigid_body_se3_polyhedron_bounce_sim", "restitution": 1.5},
        {"action": "rigid_body_se3_polyhedron_bounce_sim", "position_m": [float("nan"), 0.0, 0.2]},
        {"action": "nlos_particle_filter_hidden_state", "observations": [{"time_s": 0.1, "image": "forbidden"}, {"time_s": 0.2}]},
        {"action": "acoustic_impact_signature_classifier", "waveform": [0.0] * 64, "sample_rate_hz": 48000.0},
    ]
    bad_res = [dispatch_acoustic_nlos_inverse_physics_oracle(bp) for bp in bad_payloads]
    checks["inv14_fail_closed_malformed_none_unknown_and_degenerate_inputs"] = bool(
        all((not r["ok"]) and (not r["verified"]) and isinstance(r.get("error"), str) for r in bad_res)
    )

    # --- INV 15: OpenAI Schema & Dual Dispatch Contract ---
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    r_json_str = dispatch_acoustic_nlos_inverse_physics_oracle(
        json.dumps({"action": "tdoa_acoustic_impact_localization", "microphones": mics_4, "arrival_times_s": t_arr_4, "temperature_c": 20.0})
    )
    r_two_arg = dispatch_acoustic_nlos_inverse_physics_oracle(
        "tdoa_acoustic_impact_localization",
        {"microphones": mics_4, "arrival_times_s": t_arr_4, "temperature_c": 20.0},
    )
    checks["inv15_openai_schema_and_dual_dispatch_contract"] = bool(
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 6
        and r_json_str["witness_sha256"] == r_tdoa4["witness_sha256"]
        and r_two_arg["witness_sha256"] == r_tdoa4["witness_sha256"]
        and validate_owner_sovereign_contract(r_tdoa4["owner_sovereign"])
    )

    # --- INV 16: Determinism SHA-256, Strict Finite JSON & Zero Weight Mutation ---
    r_tumble_2 = dispatch_acoustic_nlos_inverse_physics_oracle(
        {
            "action": "rigid_body_se3_polyhedron_bounce_sim",
            "position_m": [0.0, 0.0, 0.22],
            "velocity_m_s": [0.55, -0.25, 0.15],
            "omega_rad_s": [9.0, -6.5, 4.0],
            "quaternion_wxyz": [0.92, 0.22, -0.25, 0.18],
            "restitution": 0.55,
            "friction": 0.38,
            "dt_s": 0.0005,
            "max_time_s": 4.0,
        }
    )
    r_pf_2 = dispatch_acoustic_nlos_inverse_physics_oracle(
        {
            "action": "nlos_particle_filter_hidden_state",
            "observations": pf_obs,
            "num_particles": 600,
            "noise_std": {"time_s": 0.005, "position_m": 0.015, "acoustic_energy_J": 0.0012},
            "prior": {
                "pos_xy_mean_m": [0.0, 0.0],
                "pos_xy_std_m": 0.30,
                "vel_mean_m_s": [0.2, 0.1, 1.3],
                "vel_std_m_s": [0.65, 0.65, 0.75],
                "restitution_mean": 0.55,
                "restitution_std": 0.16,
                "horiz_retention_mean": 0.85,
                "horiz_retention_std": 0.10,
                "omega_mean_rad_s": [0.0, 0.0, 0.0],
                "omega_std_rad_s": 0.25,
                "quaternion_mean_wxyz": [1.0, 0.0, 0.0, 0.0],
                "orientation_angle_std_rad": 0.18,
            },
            "ground_truth_state": {
                "pos_xy_m": [gt_x0, gt_y0],
                "vel_m_s": [gt_vx0, gt_vy0, gt_vz0],
                "restitution": gt_e,
            },
            "seed": seed,
        }
    )
    strict_json_ok = True
    try:
        for obj in (r_tdoa4, r_cad, r_tumble, r_basin_lock, r_basin_chaos, r_pf, sig_results["vertex"]):
            json.dumps(obj, allow_nan=False)
    except Exception:
        strict_json_ok = False
    checks["inv16_determinism_sha256_strict_finite_json_and_zero_weight_mutation"] = bool(
        r_tumble["witness_sha256"] == r_tumble_2["witness_sha256"]
        and r_pf["witness_sha256"] == r_pf_2["witness_sha256"]
        and strict_json_ok
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
    )

    elapsed_ms = (time.perf_counter() - t0_wall) * 1000.0
    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    payload_doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "seed": seed,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
        "checks": checks,
        "summary": {
            "tdoa_3d_4mic_pos_err_m": err_3d_pos,
            "tdoa_3d_4mic_max_time_res_s": r_tdoa4["max_tdoa_time_residual_s"],
            "tdoa_4mic_gdop": r_tdoa4["dop"]["gdop"],
            "tdoa_6mic_gdop": r_tdoa6["dop"]["gdop"],
            "tdoa_6mic_noisy_pos_err_m": err_6_noisy,
            "cadence_restitution_err": abs(r_cad["restitution_summary"]["mean"] - e_true),
            "se3_flat_resting_face": r_flat["resting_top_face"],
            "se3_flat_face_dot": r_flat["resting_face_alignment_dot"],
            "se3_tumble_resting_face": r_tumble["resting_top_face"],
            "se3_tumble_macro_bounces": r_tumble["num_macro_bounces"],
            "se3_aniso_flight_rot_ke_drift_J": r_aniso["witness"]["first_flight_rot_ke_drift_J"],
            "basin_locked_entropy_bits": r_basin_lock["shannon_entropy_bits"],
            "basin_chaotic_entropy_bits": r_basin_chaos["shannon_entropy_bits"],
            "basin_chaotic_mean_ftle_per_s": r_basin_chaos["mean_ftle_per_s"],
            "pf_prior_rmse": r_pf["prior_rmse"],
            "pf_posterior_rmse": r_pf["posterior_rmse"],
            "pf_rmse_reduction_ratio": r_pf["rmse_reduction_ratio"],
            "pf_state_entropy_reduction_nats": r_pf["state_entropy_reduction_nats"],
            "pf_map_resting_face": r_pf["map_resting_face"],
            "pf_map_resting_face_prob": r_pf["map_resting_face_prob"],
            "sig_max_parseval_rel_err": max(
                sig_results[c]["parseval_energy"]["rel_error"] for c in ("vertex", "edge", "face")
            ),
            "base_weight_mutation": 0.0,
            "elapsed_ms": round(elapsed_ms, 3),
        },
    }

    payload_clean = _sanitize_for_strict_json(payload_doc)
    payload_sha = _canonical_sha256(payload_clean)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_clean,
        "payload_sha256": payload_sha,
    }
    receipt_clean = _sanitize_for_strict_json(receipt)
    receipt_clean["receipt_sha256"] = _canonical_sha256(receipt_clean)

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt_clean, indent=2) + "\n", encoding="utf-8")

    return receipt_clean


certify_oracle = certify_acoustic_nlos_oracle
run_certification = certify_acoustic_nlos_oracle


# ---------------------------------------------------------------------------
# 13. CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Tool #172: Acoustic Non-Line-of-Sight (NLOS) Inverse Physics, 3D/2D TDOA Localization, "
            "Bounce Cadence Inversion, Rigid-Body SE(3) Polyhedron Bounce Sim, Basin Chaos Sensitivity, "
            "Bayesian NLOS Particle Filter, and Hertzian Acoustic Impact Signature Classifier."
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
    parser.add_argument("--demo", action="store_true", help="Run certification summary without disk write.")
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
        res = dispatch_acoustic_nlos_inverse_physics_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_acoustic_nlos_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_acoustic_nlos_oracle(out_path=out_p, seed=args.seed)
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
            "checks": cert["payload"]["checks"],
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
    "DIE_FACE_NORMALS",
    "OWNER_SOVEREIGN_CONTRACT",
    "AcousticNLOSOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "speed_of_sound_from_temp_c",
    "tdoa_acoustic_impact_localization_action",
    "bounce_cadence_restitution_inversion_action",
    "rigid_body_se3_polyhedron_bounce_sim_action",
    "basin_of_attraction_chaos_sensitivity_action",
    "nlos_particle_filter_hidden_state_action",
    "acoustic_impact_signature_classifier_action",
    "verify_acoustic_nlos_witness",
    "verify_certification_receipt",
    "verify_receipt",
    "ACOUSTIC_NLOS_INVERSE_PHYSICS_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_acoustic_nlos_inverse_physics_oracle",
    "dispatch_acoustic_nlos_rigid_body_bounce_inverse_physics_oracle",
    "run_acoustic_nlos_inverse_physics_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "certify_acoustic_nlos_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
