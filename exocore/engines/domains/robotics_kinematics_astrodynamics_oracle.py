#!/usr/bin/env python3
"""Tool #27: Deterministic Robotics SE(3)/DH Inverse Kinematics, Orbital Astrodynamics & 3D Rigid-Body Dynamics Oracle.

100% deterministic, zero-fabrication 3D kinematics, robotics manipulator IK, orbital astrodynamics,
and 3D rigid-body rotational dynamics verification engine built purely on Python stdlib + NumPy
(ZERO SciPy dependency, ZERO SymPy, ZERO eval/exec/compile/__import__, strict resource/iteration caps,
guaranteed finite JSON-serializable responses without NaN/Inf).

Modes:
  1. `se3_quaternion_kinematics`:
     - Exact unit-quaternion (`[w, x, y, z]`) algebra: Hamilton product, conjugate, inverse,
       3D vector rotation, Shepperd rotation-matrix conversion, and shortest-arc SLERP with
       exact antipodal sign alignment & precision-preserving small-angle evaluation.
     - Exact SO(3) Rodrigues exponential & logarithmic maps (`exp_so3`, `log_so3`) with
       small-angle Taylor series and near-pi Shepperd extraction.
     - Exact SE(3) twist exponential & logarithmic maps (`exp_se3`, `log_se3`) using closed-form
       SO(3) left Jacobian `V(theta)` and half-angle inverse `V_inv(theta)`, plus `Ad_T` & `T_inv`.
     - Exact rotation-matrix <-> ZYX Euler (yaw-pitch-roll) conversion with gimbal-lock
       singularity detection (`|cos(pitch)| < 1e-6`), verifying `R^T R = I` and `det(R) = +1`.

  2. `manipulator_dh_ik`:
     - Standard & Modified (Craig) Denavit-Hartenberg forward kinematics for arbitrary n-DOF
       revolute/prismatic manipulators (plus built-in presets `planar_2r`, `planar_3r`, `ur5`,
       `puma560`).
     - Exact 6xN geometric Jacobian `J(q)` automatically cross-checked against central finite
       differences, Yoshikawa manipulability `w(q) = sqrt(det(J J^T))`, singular values,
       condition number, and singularity detection.
     - Adaptive Levenberg-Marquardt Damped Least-Squares Inverse Kinematics (`solve_ik`) for
       position-only or full SE(3) target pose with joint-limit projection and deterministic
       multi-start fallback, returning converged `q`, `pos_error`, `rot_error`, and verified FK pose.

  3. `orbital_astrodynamics`:
     - Exact Kepler equation solver (`M = E - e sin E` elliptical, `M = e sinh H - H` hyperbolic,
       Barker parabolic) solved via safeguarded Halley/Newton to `< 1e-13`.
     - Exact Classical Orbital Elements `(a, e, inc_rad, raan_rad, argp_rad, nu_rad) <-> ECI (r_vec, v_vec)`
       bidirectional converter handling general, circular, equatorial, and hyperbolic orbits to `< 1e-10`.
     - Hohmann vs. Bi-Elliptic orbital transfer Delta-v & time-of-flight comparison (with exact
       numerically solved `r2/r1 > 11.9388` bi-elliptic win crossover) + combined & optimally split
       inclination plane-change Delta-v.
     - Exact Universal-Variable Lambert Problem Solver (Stumpff `C(z)`, `S(z)` with cancellation-free
       hyperbolic evaluation and safeguarded Newton/bisection): solves `(r1, r2, tof, mu, prograde)` for
       `(v1, v2)` and independently verifies by propagating `(r1, v1)` forward by `tof` via Lagrange
       `f, g` universal-variable propagation to hit `r2` within `< 1e-6`.

  4. `rigid_body_euler_dynamics`:
     - Pure-NumPy adaptive Dormand-Prince RK45 integrator for 3D Euler rigid-body equations
       (`I omega_dot + omega x (I omega) = tau`) coupled with unit-quaternion attitude kinematics
       (`q_dot = 0.5 * q (*) [0, omega]`).
     - Verifies torque-free rotational kinetic energy `T = 0.5 omega^T I omega`, body angular
       momentum magnitude `||L||`, inertial angular momentum vector `R(q) I omega`, and unit
       quaternion norm conservation (`< 1e-8` drift).
     - Quantifies the Dzhanibekov / Tennis-Racket intermediate-axis spin flip vs. stable major
       and minor principal-axis spin (including linearized Floquet/Euler growth rates, flip counts,
       flip timestamps, and side-by-side 3-axis comparison op).
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Strict Physical Constants & Resource / Safety Caps
# ---------------------------------------------------------------------------
_MU_EARTH_KM3_S2 = 398600.4418
_R_EARTH_KM = 6378.137
_BODY_MU_KM3_S2: dict[str, float] = {
    "earth": 398600.4418,
    "sun": 132712440018.0,
    "moon": 4902.800066,
    "mars": 42828.375214,
    "jupiter": 126686534.0,
    "venus": 324858.592,
    "saturn": 37931187.0,
}

_MAX_MANIPULATOR_DOF = 24
_MAX_IK_ITERS = 1_000
_MAX_IK_RESTARTS = 32
_MAX_SLERP_SAMPLES = 2_000
_MAX_KEPLER_ITERS = 200
_MAX_LAMBERT_ITERS = 250
_MAX_RK45_STEPS = 100_000
_MAX_TRAJECTORY_SAMPLES = 2_000
_GIMBAL_LOCK_TOL = 1e-6


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
ROBOTICS_ASTRO_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "robotics_kinematics_astrodynamics_oracle",
        "description": (
            "100% deterministic, zero-fabrication Robotics SE(3)/DH Inverse Kinematics, Orbital "
            "Astrodynamics & 3D Rigid-Body Dynamics Oracle (pure Python stdlib + NumPy; zero SciPy, "
            "zero eval/exec). Modes: "
            "`se3_quaternion_kinematics` (ops: `quaternion_algebra`, `slerp`, `exp_so3`, `log_so3`, "
            "`exp_se3`, `log_se3`, `euler_conversion`, `verify_so3_se3`: unit-quaternion [w,x,y,z] "
            "Hamilton product/conjugate/inverse/shortest-arc SLERP, exact SO(3)/SE(3) exp & log with "
            "closed-form left Jacobian V(theta), ZYX Euler conversion with gimbal-lock detection "
            "|cos(pitch)| < 1e-6, and R^T R = I / det(R) = +1 checks), "
            "`manipulator_dh_ik` (ops: `fk_and_jacobian`, `solve_ik`: Standard & Modified DH forward "
            "kinematics for arbitrary n-DOF revolute/prismatic manipulators or presets `planar_2r`, "
            "`planar_3r`, `ur5`, `puma560`; exact 6xN geometric Jacobian cross-checked vs finite "
            "differences, Yoshikawa manipulability, condition number & singularity detection; "
            "Damped Least-Squares Levenberg-Marquardt IK with joint limits), "
            "`orbital_astrodynamics` (ops: `kepler`, `coe_to_rv`, `rv_to_coe`, `transfer_analysis`, "
            "`lambert`, `kepler_propagate`: exact elliptical/hyperbolic Kepler solver <1e-13, "
            "bidirectional COE<->ECI <1e-10, Hohmann vs Bi-Elliptic Delta-v & exact r2/r1>11.9388 "
            "crossover + inclination plane change, and Universal-Variable Lambert solver with "
            "Stumpff C(z)/S(z) verified via Lagrange f,g forward propagation <1e-6), "
            "`rigid_body_euler_dynamics` (ops: `integrate`, `dzhanibekov_comparison`: adaptive "
            "Dormand-Prince RK45 3D Euler rigid-body + unit-quaternion attitude integrator verifying "
            "torque-free energy & angular momentum conservation <1e-8 and quantifying the Dzhanibekov "
            "intermediate-axis spin flip vs stable minor/major axis spin)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "se3_quaternion_kinematics",
                        "manipulator_dh_ik",
                        "orbital_astrodynamics",
                        "rigid_body_euler_dynamics",
                    ],
                    "description": "Robotics kinematics, orbital astrodynamics, or rigid-body dynamics mode.",
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific structured parameters including `op` selector.",
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Shared Validation, Parsing & JSON Serialization Helpers
# ---------------------------------------------------------------------------
def _as_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    return x


def _as_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Parameter '{name}' must be an integer")
        return int(s, 10)
    if isinstance(val, (float, np.floating)) and float(val).is_integer() and math.isfinite(float(val)):
        return int(val)
    raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")


def _parse_vector(raw: Any, name: str, expected_len: int | None = None, max_len: int = 100) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise ValueError(f"Vector '{name}' must be 1D, got shape {raw.shape}")
        items = raw.tolist()
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        raise ValueError(f"Vector '{name}' must be a list of numbers, got {type(raw).__name__}")
    if len(items) == 0:
        raise ValueError(f"Vector '{name}' must be non-empty")
    if len(items) > max_len:
        raise ValueError(f"Vector '{name}' length {len(items)} exceeds cap {max_len}")
    if expected_len is not None and len(items) != expected_len:
        raise ValueError(f"Vector '{name}' must have length {expected_len}, got {len(items)}")
    vals = [_as_finite_float(v, f"{name}[{i}]") for i, v in enumerate(items)]
    return np.asarray(vals, dtype=np.float64)


def _parse_matrix(
    raw: Any,
    name: str,
    expected_shape: tuple[int, int] | None = None,
    max_dim: int = 24,
) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 2:
            raise ValueError(f"Matrix '{name}' must be 2D, got shape {raw.shape}")
        rows_raw = raw.tolist()
    elif isinstance(raw, (list, tuple)):
        rows_raw = list(raw)
    else:
        raise ValueError(f"Matrix '{name}' must be a 2D list, got {type(raw).__name__}")
    if len(rows_raw) == 0 or len(rows_raw) > max_dim:
        raise ValueError(f"Matrix '{name}' row count {len(rows_raw)} out of range [1, {max_dim}]")
    rows: list[list[float]] = []
    ncols: int | None = None
    for i, r in enumerate(rows_raw):
        if not isinstance(r, (list, tuple)) or len(r) == 0:
            raise ValueError(f"Matrix '{name}' row {i} must be a non-empty list")
        if ncols is None:
            ncols = len(r)
            if ncols > max_dim:
                raise ValueError(f"Matrix '{name}' col count {ncols} exceeds cap {max_dim}")
        elif len(r) != ncols:
            raise ValueError(f"Matrix '{name}' has ragged rows")
        rows.append([_as_finite_float(v, f"{name}[{i}][{j}]") for j, v in enumerate(r)])
    mat = np.asarray(rows, dtype=np.float64)
    if expected_shape is not None and mat.shape != expected_shape:
        raise ValueError(f"Matrix '{name}' must have shape {expected_shape}, got {mat.shape}")
    return mat


def _clean_float(x: float) -> float:
    xf = float(x)
    if not math.isfinite(xf):
        raise ValueError(f"Non-finite floating-point value encountered: {xf!r}")
    return 0.0 if xf == 0.0 else xf


def _to_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(float(obj))
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON-serializable")


# ===========================================================================
# MODE 1: SE(3) & Unit-Quaternion Kinematics
# ===========================================================================
def skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric hat matrix [v]_x in so(3) for v in R^3."""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )


def vee(M: np.ndarray) -> np.ndarray:
    """Inverse hat operator extracting R^3 from a 3x3 skew-symmetric matrix."""
    return np.array(
        [
            0.5 * (M[2, 1] - M[1, 2]),
            0.5 * (M[0, 2] - M[2, 0]),
            0.5 * (M[1, 0] - M[0, 1]),
        ],
        dtype=np.float64,
    )


def verify_so3(R: np.ndarray, tol: float = 1e-6) -> dict[str, Any]:
    """Verify R^T R = I and det(R) = +1."""
    eye3 = np.eye(3, dtype=np.float64)
    ortho_err_mat = R.T @ R - eye3
    ortho_max_err = float(np.max(np.abs(ortho_err_mat)))
    ortho_frob_err = float(np.linalg.norm(ortho_err_mat, ord="fro"))
    det_r = float(np.linalg.det(R))
    det_err = abs(det_r - 1.0)
    return {
        "orthogonality_max_residual": ortho_max_err,
        "orthogonality_frobenius_residual": ortho_frob_err,
        "det_R": det_r,
        "det_residual": det_err,
        "is_so3": (ortho_max_err <= tol) and (det_err <= tol),
    }


def quat_normalize(q: np.ndarray, canonical: bool = False) -> np.ndarray:
    """Normalize scalar-first quaternion [w, x, y, z]."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    nrm = float(np.linalg.norm(arr))
    if nrm < 1e-15:
        raise ValueError("Quaternion has near-zero norm and cannot be normalized")
    u = arr / nrm
    if canonical:
        for c in u:
            if abs(c) > 1e-15:
                if c < 0.0:
                    u = -u
                break
    return u


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Exact Hamilton product q1 (*) q2 for [w, x, y, z] quaternions."""
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_inverse(q: np.ndarray) -> np.ndarray:
    n2 = float(np.dot(q, q))
    if n2 < 1e-30:
        raise ValueError("Cannot invert zero-norm quaternion")
    return quat_conjugate(q) / n2


def quat_rotate_vector(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector v by unit quaternion q = [w, x, y, z]."""
    qu = quat_normalize(q)
    w = float(qu[0])
    u = qu[1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Convert scalar-first unit quaternion [w, x, y, z] to 3x3 SO(3) rotation matrix."""
    qu = quat_normalize(q)
    w, x, y, z = float(qu[0]), float(qu[1]), float(qu[2]), float(qu[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """Shepperd's numerically optimal conversion from SO(3) matrix R to unit quaternion [w, x, y, z]."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr >= R[0, 0] and tr >= R[1, 1] and tr >= R[2, 2] and tr > -1.0:
        s = math.sqrt(max(0.0, 1.0 + tr)) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] >= R[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + R[1, 1] - R[0, 0] - R[2, 2])) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(max(0.0, 1.0 + R[2, 2] - R[0, 0] - R[1, 1])) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return quat_normalize(np.array([w, x, y, z], dtype=np.float64), canonical=True)


def quat_slerp(
    q1: np.ndarray,
    q2: np.ndarray,
    t: float,
    shortest_path: bool = True,
) -> tuple[np.ndarray, bool, float]:
    """Exact SLERP between unit quaternions q1, q2 with antipodal shortest-arc sign alignment.

    Returns (q_interp, antipodal_flipped, geodesic_angle_rad).
    """
    u1 = quat_normalize(q1)
    u2 = quat_normalize(q2)
    dot = float(np.dot(u1, u2))
    flipped = False
    if shortest_path and dot < 0.0:
        u2 = -u2
        dot = -dot
        flipped = True

    # Precision-preserving half-angle: omega = 2 * atan2(||u2 - u1||, ||u2 + u1||)
    omega = 2.0 * math.atan2(float(np.linalg.norm(u2 - u1)), float(np.linalg.norm(u2 + u1)))
    if omega < 1e-7:
        # Taylor expansion of sin(a*omega)/sin(omega) avoids 0/0 cancellation
        a0 = 1.0 - t
        a1 = t
        w2 = omega * omega
        w4 = w2 * w2
        c0 = a0 * (1.0 + (1.0 - a0 * a0) * w2 / 6.0 + (7.0 - 10.0 * a0 * a0 + 3.0 * a0 ** 4) * w4 / 360.0)
        c1 = a1 * (1.0 + (1.0 - a1 * a1) * w2 / 6.0 + (7.0 - 10.0 * a1 * a1 + 3.0 * a1 ** 4) * w4 / 360.0)
        q_out = quat_normalize(c0 * u1 + c1 * u2)
    else:
        sin_om = math.sin(omega)
        c0 = math.sin((1.0 - t) * omega) / sin_om
        c1 = math.sin(t * omega) / sin_om
        q_out = quat_normalize(c0 * u1 + c1 * u2)

    # Physical 3D geodesic rotation angle is 2 * omega (in [0, pi] for shortest path)
    return q_out, flipped, 2.0 * omega


def exp_so3(omega: np.ndarray) -> np.ndarray:
    """Exact Rodrigues exponential map exp([omega]_x) in SO(3)."""
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    W = skew(w)
    W2 = W @ W
    if theta < 1e-6:
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        A = 1.0 - t2 / 6.0 + t4 / 120.0 - t6 / 5040.0
        B = 0.5 - t2 / 24.0 + t4 / 720.0 - t6 / 40320.0
    else:
        A = math.sin(theta) / theta
        B = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3, dtype=np.float64) + A * W + B * W2


def log_so3(R: np.ndarray) -> np.ndarray:
    """Exact logarithmic map SO(3) -> so(3) returning rotation vector omega in R^3."""
    Rm = np.asarray(R, dtype=np.float64).reshape(3, 3)
    v = vee(Rm)
    sin_theta = float(np.linalg.norm(v))
    cos_theta = 0.5 * (float(np.trace(Rm)) - 1.0)
    theta = math.atan2(sin_theta, cos_theta)

    if theta < 1e-6:
        t2 = theta * theta
        t4 = t2 * t2
        scale = 1.0 + t2 / 6.0 + 7.0 * t4 / 360.0
        return scale * v
    if math.pi - theta < 1e-4:
        # Near pi, R - R^T loses precision; extract via Shepperd unit quaternion
        q = rot_to_quat(Rm)
        vec = q[1:]
        vec_nrm = float(np.linalg.norm(vec))
        if vec_nrm < 1e-15:
            return np.zeros(3, dtype=np.float64)
        ang = 2.0 * math.atan2(vec_nrm, float(q[0]))
        return (ang / vec_nrm) * vec
    return (theta / sin_theta) * v


def so3_left_jacobian(omega: np.ndarray) -> np.ndarray:
    """Closed-form SO(3) left Jacobian V(omega)."""
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    W = skew(w)
    W2 = W @ W
    if theta < 1e-5:
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        B = 0.5 - t2 / 24.0 + t4 / 720.0 - t6 / 40320.0
        C = 1.0 / 6.0 - t2 / 120.0 + t4 / 5040.0 - t6 / 362880.0
    else:
        t2 = theta * theta
        B = (1.0 - math.cos(theta)) / t2
        C = (theta - math.sin(theta)) / (t2 * theta)
    return np.eye(3, dtype=np.float64) + B * W + C * W2


def so3_left_jacobian_inv(omega: np.ndarray) -> np.ndarray:
    """Exact closed-form inverse SO(3) left Jacobian V^{-1}(omega), singularity-free at pi."""
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    W = skew(w)
    W2 = W @ W
    if theta < 1e-5:
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        D = 1.0 / 12.0 + t2 / 720.0 + t4 / 30240.0 + t6 / 1209600.0
    else:
        half = 0.5 * theta
        # Exact half-angle form: (1 - (theta/2)*cot(theta/2)) / theta^2; well-behaved at theta = pi!
        cot_half = math.cos(half) / math.sin(half)
        D = (1.0 - half * cot_half) / (theta * theta)
    return np.eye(3, dtype=np.float64) - 0.5 * W + D * W2


def exp_se3(xi: np.ndarray, twist_order: str = "omega_v") -> tuple[np.ndarray, np.ndarray]:
    """Exact SE(3) exponential map returning (T_4x4, V_left_jacobian_3x3).

    twist_order='omega_v' -> xi = [wx, wy, wz, vx, vy, vz] (Modern Robotics convention)
    twist_order='v_omega' -> xi = [vx, vy, vz, wx, wy, wz] (Sophus/Lie convention)
    """
    vec = np.asarray(xi, dtype=np.float64).reshape(6)
    if twist_order == "omega_v":
        omega, v = vec[:3], vec[3:]
    elif twist_order == "v_omega":
        v, omega = vec[:3], vec[3:]
    else:
        raise ValueError(f"Unknown twist_order '{twist_order}'; use 'omega_v' or 'v_omega'")
    R = exp_so3(omega)
    V = so3_left_jacobian(omega)
    p = V @ v
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return T, V


def log_se3(T: np.ndarray, twist_order: str = "omega_v") -> tuple[np.ndarray, np.ndarray]:
    """Exact SE(3) logarithmic map returning (xi_6, V_inv_3x3)."""
    Tm = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = Tm[:3, :3]
    p = Tm[:3, 3]
    omega = log_so3(R)
    V_inv = so3_left_jacobian_inv(omega)
    v = V_inv @ p
    if twist_order == "omega_v":
        xi = np.concatenate([omega, v])
    elif twist_order == "v_omega":
        xi = np.concatenate([v, omega])
    else:
        raise ValueError(f"Unknown twist_order '{twist_order}'; use 'omega_v' or 'v_omega'")
    return xi, V_inv


def euler_zyx_to_rot(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Intrinsic Z-Y'-X'' (yaw-pitch-roll) rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def rot_to_euler_zyx(R: np.ndarray) -> dict[str, Any]:
    """Convert SO(3) matrix R to intrinsic ZYX Euler angles [yaw, pitch, roll] with gimbal-lock check."""
    cos_pitch = math.hypot(float(R[0, 0]), float(R[1, 0]))
    pitch = math.atan2(-float(R[2, 0]), cos_pitch)
    gimbal_lock = abs(cos_pitch) < _GIMBAL_LOCK_TOL
    warnings: list[str] = []

    if abs(cos_pitch) < 1e-12:
        roll = 0.0
        yaw = math.atan2(-float(R[0, 1]), float(R[1, 1]))
    else:
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))

    if gimbal_lock:
        sign_lbl = "+pi/2" if pitch >= 0.0 else "-pi/2"
        warnings.append(
            f"Gimbal lock singularity detected: |cos(pitch)| = {abs(cos_pitch):.3e} < 1e-6 "
            f"(pitch near {sign_lbl}); ZYX yaw-roll axes are nearly collinear."
        )

    R_recon = euler_zyx_to_rot(yaw, pitch, roll)
    recon_err = float(np.max(np.abs(R_recon - R)))
    return {
        "euler_zyx_rad": [yaw, pitch, roll],
        "euler_zyx_deg": [math.degrees(yaw), math.degrees(pitch), math.degrees(roll)],
        "yaw_rad": yaw,
        "pitch_rad": pitch,
        "roll_rad": roll,
        "cos_pitch": cos_pitch,
        "gimbal_lock": gimbal_lock,
        "gimbal_lock_warning": warnings[0] if warnings else None,
        "warnings": warnings,
        "reconstruction_max_error": recon_err,
    }


def solve_se3_quaternion_kinematics(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "quaternion_algebra")).lower().strip()
    twist_order = str(params.get("twist_order", "omega_v")).lower().strip()

    if op in ("quaternion_algebra", "quat_ops", "quaternion"):
        if "q1" in params or "q" in params:
            q1_raw = _parse_vector(params.get("q1", params.get("q")), "q1", expected_len=4)
        else:
            return {"ok": False, "error": "quaternion_algebra requires 'q' or 'q1' ([w, x, y, z])"}
        q1 = quat_normalize(q1_raw)
        q1_conj = quat_conjugate(q1)
        q1_inv = quat_inverse(q1_raw)
        ident_check = quat_multiply(q1_raw, q1_inv)
        R1 = quat_to_rot(q1)
        so3_chk = verify_so3(R1)
        euler1 = rot_to_euler_zyx(R1)
        omega1 = log_so3(R1)

        out: dict[str, Any] = {
            "ok": True,
            "mode": "se3_quaternion_kinematics",
            "op": "quaternion_algebra",
            "q1_input_norm": float(np.linalg.norm(q1_raw)),
            "q1_unit": q1.tolist(),
            "q1_conjugate": q1_conj.tolist(),
            "q1_inverse": q1_inv.tolist(),
            "q1_times_inverse_residual": float(np.linalg.norm(ident_check - np.array([1.0, 0.0, 0.0, 0.0]))),
            "rotation_matrix": R1.tolist(),
            "so3_verification": so3_chk,
            "axis_angle_vector": omega1.tolist(),
            "rotation_angle_rad": float(np.linalg.norm(omega1)),
            "euler_zyx": euler1,
        }
        if "q2" in params and params["q2"] is not None:
            q2_raw = _parse_vector(params["q2"], "q2", expected_len=4)
            q2 = quat_normalize(q2_raw)
            q_prod = quat_multiply(q1, q2)
            R2 = quat_to_rot(q2)
            R_prod_quat = quat_to_rot(q_prod)
            R_prod_mat = R1 @ R2
            out["q2_unit"] = q2.tolist()
            out["hamilton_product"] = q_prod.tolist()
            out["hamilton_product_norm"] = float(np.linalg.norm(q_prod))
            out["rotation_composition_residual"] = float(np.max(np.abs(R_prod_quat - R_prod_mat)))
            out["composed_rotation_matrix"] = R_prod_quat.tolist()
            out["composed_so3_verification"] = verify_so3(R_prod_quat)
        if "vector" in params or "v" in params:
            v = _parse_vector(params.get("vector", params.get("v")), "vector", expected_len=3)
            v_rot_q = quat_rotate_vector(q1, v)
            v_rot_R = R1 @ v
            out["rotated_vector"] = v_rot_q.tolist()
            out["vector_rotation_consistency_residual"] = float(np.linalg.norm(v_rot_q - v_rot_R))
        return out

    if op == "slerp":
        if "q1" not in params or "q2" not in params:
            return {"ok": False, "error": "slerp requires 'q1' and 'q2' ([w, x, y, z])"}
        q1 = _parse_vector(params["q1"], "q1", expected_len=4)
        q2 = _parse_vector(params["q2"], "q2", expected_len=4)
        shortest = bool(params.get("shortest_path", True))

        if "t_values" in params and params["t_values"] is not None:
            t_arr = _parse_vector(params["t_values"], "t_values", max_len=_MAX_SLERP_SAMPLES)
            quats = []
            rots = []
            max_norm_err = 0.0
            flipped = False
            geo_ang = 0.0
            for tv in t_arr:
                qi, fl, ga = quat_slerp(q1, q2, float(tv), shortest_path=shortest)
                flipped = fl
                geo_ang = ga
                quats.append(qi.tolist())
                rots.append(quat_to_rot(qi).tolist())
                max_norm_err = max(max_norm_err, abs(float(np.linalg.norm(qi)) - 1.0))
            return {
                "ok": True,
                "mode": "se3_quaternion_kinematics",
                "op": "slerp",
                "t_values": t_arr.tolist(),
                "quaternions": quats,
                "rotation_matrices": rots,
                "antipodal_flipped": flipped,
                "geodesic_angle_rad": geo_ang,
                "max_unit_norm_residual": max_norm_err,
            }
        t_val = _as_finite_float(params.get("t", 0.5), "t")
        qt, flipped, geo_ang = quat_slerp(q1, q2, t_val, shortest_path=shortest)
        Rt = quat_to_rot(qt)
        R1 = quat_to_rot(q1)
        R2 = quat_to_rot(q2)
        d1 = float(np.linalg.norm(log_so3(R1.T @ Rt)))
        d2 = float(np.linalg.norm(log_so3(Rt.T @ R2)))
        return {
            "ok": True,
            "mode": "se3_quaternion_kinematics",
            "op": "slerp",
            "t": t_val,
            "q_interp": qt.tolist(),
            "q_interp_norm": float(np.linalg.norm(qt)),
            "rotation_matrix": Rt.tolist(),
            "so3_verification": verify_so3(Rt),
            "antipodal_flipped": flipped,
            "geodesic_angle_rad": geo_ang,
            "angle_from_q1_rad": d1,
            "angle_to_q2_rad": d2,
            "geodesic_partition_residual": abs((d1 + d2) - geo_ang) if 0.0 <= t_val <= 1.0 else 0.0,
        }

    if op == "exp_so3":
        omega = _parse_vector(params.get("omega", params.get("rotvec")), "omega", expected_len=3)
        R = exp_so3(omega)
        so3_chk = verify_so3(R)
        q = rot_to_quat(R)
        omega_back = log_so3(R)
        R_back = exp_so3(omega_back)
        return {
            "ok": True,
            "mode": "se3_quaternion_kinematics",
            "op": "exp_so3",
            "omega": omega.tolist(),
            "theta_rad": float(np.linalg.norm(omega)),
            "R": R.tolist(),
            "quaternion": q.tolist(),
            "euler_zyx": rot_to_euler_zyx(R),
            "so3_verification": so3_chk,
            "log_round_trip_omega": omega_back.tolist(),
            "log_exp_matrix_residual": float(np.max(np.abs(R_back - R))),
            "log_exp_vector_residual": float(np.linalg.norm(omega_back - omega)),
        }

    if op == "log_so3":
        R = _parse_matrix(params.get("R", params.get("rotation_matrix")), "R", expected_shape=(3, 3))
        so3_chk = verify_so3(R)
        if not so3_chk["is_so3"]:
            return {
                "ok": False,
                "error": (
                    f"Input matrix R is not in SO(3): ortho_err={so3_chk['orthogonality_max_residual']:.3e}, "
                    f"det(R)={so3_chk['det_R']:.6f}"
                ),
                "so3_verification": so3_chk,
            }
        omega = log_so3(R)
        theta = float(np.linalg.norm(omega))
        axis = (omega / theta).tolist() if theta > 1e-15 else [0.0, 0.0, 0.0]
        R_recon = exp_so3(omega)
        return {
            "ok": True,
            "mode": "se3_quaternion_kinematics",
            "op": "log_so3",
            "omega": omega.tolist(),
            "skew_omega": skew(omega).tolist(),
            "theta_rad": theta,
            "axis": axis,
            "so3_verification": so3_chk,
            "exp_log_matrix_residual": float(np.max(np.abs(R_recon - R))),
        }

    if op == "exp_se3":
        if "xi" in params:
            xi = _parse_vector(params["xi"], "xi", expected_len=6)
        elif "omega" in params and "v" in params:
            om = _parse_vector(params["omega"], "omega", expected_len=3)
            vv = _parse_vector(params["v"], "v", expected_len=3)
            xi = np.concatenate([om, vv]) if twist_order == "omega_v" else np.concatenate([vv, om])
        else:
            return {"ok": False, "error": "exp_se3 requires 6-vector 'xi' or ('omega' and 'v')"}

        T, V = exp_se3(xi, twist_order=twist_order)
        R = T[:3, :3]
        p = T[:3, 3]
        so3_chk = verify_so3(R)
        omega = xi[:3] if twist_order == "omega_v" else xi[3:]
        v = xi[3:] if twist_order == "omega_v" else xi[:3]
        V_inv = so3_left_jacobian_inv(omega)
        xi_back, _ = log_se3(T, twist_order=twist_order)
        T_back, _ = exp_se3(xi_back, twist_order=twist_order)
        T_inv = np.eye(4, dtype=np.float64)
        T_inv[:3, :3] = R.T
        T_inv[:3, 3] = -R.T @ p
        adj = np.zeros((6, 6), dtype=np.float64)
        if twist_order == "omega_v":
            adj[:3, :3] = R
            adj[3:, :3] = skew(p) @ R
            adj[3:, 3:] = R
        else:
            adj[:3, :3] = R
            adj[:3, 3:] = skew(p) @ R
            adj[3:, 3:] = R
        return {
            "ok": True,
            "mode": "se3_quaternion_kinematics",
            "op": "exp_se3",
            "twist_order": twist_order,
            "xi": xi.tolist(),
            "omega": omega.tolist(),
            "v": v.tolist(),
            "theta_rad": float(np.linalg.norm(omega)),
            "T": T.tolist(),
            "R": R.tolist(),
            "p": p.tolist(),
            "V_left_jacobian": V.tolist(),
            "V_inv_left_jacobian": V_inv.tolist(),
            "V_times_V_inv_residual": float(np.max(np.abs(V @ V_inv - np.eye(3)))),
            "T_inv": T_inv.tolist(),
            "adjoint_Ad_T": adj.tolist(),
            "so3_verification": so3_chk,
            "log_round_trip_xi": xi_back.tolist(),
            "log_exp_xi_residual": float(np.linalg.norm(xi_back - xi)),
            "log_exp_T_residual": float(np.max(np.abs(T_back - T))),
        }

    if op == "log_se3":
        T = _parse_matrix(params.get("T", params.get("pose")), "T", expected_shape=(4, 4))
        bottom_err = float(np.max(np.abs(T[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
        R = T[:3, :3]
        so3_chk = verify_so3(R)
        if bottom_err > 1e-6 or not so3_chk["is_so3"]:
            return {
                "ok": False,
                "error": (
                    f"Input matrix T is not in SE(3): bottom_row_err={bottom_err:.3e}, "
                    f"ortho_err={so3_chk['orthogonality_max_residual']:.3e}, det(R)={so3_chk['det_R']:.6f}"
                ),
                "so3_verification": so3_chk,
            }
        xi, V_inv = log_se3(T, twist_order=twist_order)
        T_recon, V = exp_se3(xi, twist_order=twist_order)
        omega = xi[:3] if twist_order == "omega_v" else xi[3:]
        v = xi[3:] if twist_order == "omega_v" else xi[:3]
        xi_hat = np.zeros((4, 4), dtype=np.float64)
        xi_hat[:3, :3] = skew(omega)
        xi_hat[:3, 3] = v
        return {
            "ok": True,
            "mode": "se3_quaternion_kinematics",
            "op": "log_se3",
            "twist_order": twist_order,
            "xi": xi.tolist(),
            "omega": omega.tolist(),
            "v": v.tolist(),
            "xi_hat": xi_hat.tolist(),
            "V_left_jacobian": V.tolist(),
            "V_inv_left_jacobian": V_inv.tolist(),
            "V_times_V_inv_residual": float(np.max(np.abs(V @ V_inv - np.eye(3)))),
            "so3_verification": so3_chk,
            "exp_log_T_residual": float(np.max(np.abs(T_recon - T))),
        }

    if op in ("euler_conversion", "euler_zyx", "rot_to_euler", "euler_to_rot"):
        if "R" in params or "rotation_matrix" in params:
            R = _parse_matrix(params.get("R", params.get("rotation_matrix")), "R", expected_shape=(3, 3))
            so3_chk = verify_so3(R)
            if not so3_chk["is_so3"]:
                return {
                    "ok": False,
                    "error": "Input rotation matrix R fails SO(3) check",
                    "so3_verification": so3_chk,
                }
            euler_info = rot_to_euler_zyx(R)
            q = rot_to_quat(R)
            return {
                "ok": True,
                "mode": "se3_quaternion_kinematics",
                "op": "euler_conversion",
                "direction": "rot_to_euler_zyx",
                "R": R.tolist(),
                "quaternion": q.tolist(),
                "so3_verification": so3_chk,
                **euler_info,
            }
        if "quaternion" in params or "q" in params:
            q = quat_normalize(_parse_vector(params.get("quaternion", params.get("q")), "q", expected_len=4))
            R = quat_to_rot(q)
            so3_chk = verify_so3(R)
            euler_info = rot_to_euler_zyx(R)
            return {
                "ok": True,
                "mode": "se3_quaternion_kinematics",
                "op": "euler_conversion",
                "direction": "quat_to_euler_zyx",
                "R": R.tolist(),
                "quaternion": q.tolist(),
                "so3_verification": so3_chk,
                **euler_info,
            }
        degrees = bool(params.get("degrees", False))
        if "euler_zyx" in params:
            ang = _parse_vector(params["euler_zyx"], "euler_zyx", expected_len=3)
            yaw, pitch, roll = float(ang[0]), float(ang[1]), float(ang[2])
        elif "yaw" in params or "pitch" in params or "roll" in params:
            yaw = _as_finite_float(params.get("yaw", 0.0), "yaw")
            pitch = _as_finite_float(params.get("pitch", 0.0), "pitch")
            roll = _as_finite_float(params.get("roll", 0.0), "roll")
        else:
            return {
                "ok": False,
                "error": "euler_conversion requires 'R', 'q'/'quaternion', 'euler_zyx', or ('yaw','pitch','roll')",
            }
        if degrees:
            yaw, pitch, roll = math.radians(yaw), math.radians(pitch), math.radians(roll)
        R = euler_zyx_to_rot(yaw, pitch, roll)
        so3_chk = verify_so3(R)
        extracted = rot_to_euler_zyx(R)
        q = rot_to_quat(R)
        return {
            "ok": True,
            "mode": "se3_quaternion_kinematics",
            "op": "euler_conversion",
            "direction": "euler_zyx_to_rot",
            "input_euler_zyx_rad": [yaw, pitch, roll],
            "R": R.tolist(),
            "quaternion": q.tolist(),
            "so3_verification": so3_chk,
            **extracted,
        }

    if op in ("verify_so3_se3", "verify"):
        if "T" in params:
            T = _parse_matrix(params["T"], "T", expected_shape=(4, 4))
            R = T[:3, :3]
            so3_chk = verify_so3(R)
            bottom_err = float(np.max(np.abs(T[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
            is_se3 = so3_chk["is_so3"] and (bottom_err <= 1e-6)
            out = {
                "ok": True,
                "mode": "se3_quaternion_kinematics",
                "op": "verify_so3_se3",
                "is_se3": is_se3,
                "bottom_row_residual": bottom_err,
                "so3_verification": so3_chk,
            }
            if is_se3:
                out["quaternion"] = rot_to_quat(R).tolist()
                out["euler_zyx"] = rot_to_euler_zyx(R)
                xi, _ = log_se3(T, twist_order=twist_order)
                out["log_se3_xi"] = xi.tolist()
            return out
        if "R" in params:
            R = _parse_matrix(params["R"], "R", expected_shape=(3, 3))
            so3_chk = verify_so3(R)
            U, _, Vt = np.linalg.svd(R)
            d = np.linalg.det(U @ Vt)
            R_proj = U @ np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0]) @ Vt
            out = {
                "ok": True,
                "mode": "se3_quaternion_kinematics",
                "op": "verify_so3_se3",
                "so3_verification": so3_chk,
                "nearest_so3": R_proj.tolist(),
                "projection_distance_fro": float(np.linalg.norm(R - R_proj, ord="fro")),
            }
            if so3_chk["is_so3"]:
                out["quaternion"] = rot_to_quat(R).tolist()
                out["euler_zyx"] = rot_to_euler_zyx(R)
                out["log_so3_omega"] = log_so3(R).tolist()
            return out
        return {"ok": False, "error": "verify_so3_se3 requires 'R' (3x3) or 'T' (4x4)"}

    return {
        "ok": False,
        "error": (
            f"Unknown se3_quaternion_kinematics op '{op}'; use quaternion_algebra, slerp, "
            "exp_so3, log_so3, exp_se3, log_se3, euler_conversion, or verify_so3_se3"
        ),
    }


# ===========================================================================
# MODE 2: Manipulator Denavit-Hartenberg Forward Kinematics, Jacobian & IK
# ===========================================================================
def _builtin_dh_preset(name: str, params: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    key = name.lower().strip()
    if key == "planar_2r":
        l1 = _as_finite_float(params.get("l1", 1.0), "l1")
        l2 = _as_finite_float(params.get("l2", 1.0), "l2")
        return [
            {"a": l1, "alpha": 0.0, "d": 0.0, "theta": 0.0, "joint_type": "R"},
            {"a": l2, "alpha": 0.0, "d": 0.0, "theta": 0.0, "joint_type": "R"},
        ], "standard"
    if key == "planar_3r":
        l1 = _as_finite_float(params.get("l1", 1.0), "l1")
        l2 = _as_finite_float(params.get("l2", 0.8), "l2")
        l3 = _as_finite_float(params.get("l3", 0.5), "l3")
        return [
            {"a": l1, "alpha": 0.0, "d": 0.0, "theta": 0.0, "joint_type": "R"},
            {"a": l2, "alpha": 0.0, "d": 0.0, "theta": 0.0, "joint_type": "R"},
            {"a": l3, "alpha": 0.0, "d": 0.0, "theta": 0.0, "joint_type": "R"},
        ], "standard"
    if key in ("ur5", "ur5_like"):
        return [
            {"a": 0.0, "alpha": math.pi / 2.0, "d": 0.089159, "theta": 0.0, "joint_type": "R"},
            {"a": -0.425, "alpha": 0.0, "d": 0.0, "theta": 0.0, "joint_type": "R"},
            {"a": -0.39225, "alpha": 0.0, "d": 0.0, "theta": 0.0, "joint_type": "R"},
            {"a": 0.0, "alpha": math.pi / 2.0, "d": 0.10915, "theta": 0.0, "joint_type": "R"},
            {"a": 0.0, "alpha": -math.pi / 2.0, "d": 0.09465, "theta": 0.0, "joint_type": "R"},
            {"a": 0.0, "alpha": 0.0, "d": 0.0823, "theta": 0.0, "joint_type": "R"},
        ], "standard"
    if key in ("puma560", "puma_560"):
        return [
            {"a": 0.0, "alpha": math.pi / 2.0, "d": 0.0, "theta": 0.0, "joint_type": "R"},
            {"a": 0.4318, "alpha": 0.0, "d": 0.0, "theta": 0.0, "joint_type": "R"},
            {"a": 0.0203, "alpha": -math.pi / 2.0, "d": 0.15005, "theta": 0.0, "joint_type": "R"},
            {"a": 0.0, "alpha": math.pi / 2.0, "d": 0.4318, "theta": 0.0, "joint_type": "R"},
            {"a": 0.0, "alpha": -math.pi / 2.0, "d": 0.0, "theta": 0.0, "joint_type": "R"},
            {"a": 0.0, "alpha": 0.0, "d": 0.0, "theta": 0.0, "joint_type": "R"},
        ], "standard"
    raise ValueError(f"Unknown manipulator preset '{name}'; use planar_2r, planar_3r, ur5, or puma560")


def _parse_dh_model(params: dict[str, Any]) -> tuple[list[dict[str, Any]], str, np.ndarray, np.ndarray]:
    if "dh_table" in params or "links" in params:
        raw_links = params.get("dh_table", params.get("links"))
        if not isinstance(raw_links, list) or len(raw_links) == 0:
            raise ValueError("'dh_table'/'links' must be a non-empty list")
        if len(raw_links) > _MAX_MANIPULATOR_DOF:
            raise ValueError(f"Manipulator DOF {len(raw_links)} exceeds cap {_MAX_MANIPULATOR_DOF}")
        convention = str(params.get("convention", params.get("dh_convention", "standard"))).lower().strip()
        links: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_links):
            if not isinstance(item, dict):
                raise ValueError(f"DH link[{idx}] must be an object")
            jtype_raw = str(item.get("joint_type", item.get("type", "R"))).upper().strip()
            if jtype_raw in ("R", "REVOLUTE"):
                jtype = "R"
            elif jtype_raw in ("P", "PRISMATIC"):
                jtype = "P"
            else:
                raise ValueError(f"DH link[{idx}] invalid joint_type '{jtype_raw}'; use 'R' or 'P'")
            a_val = _as_finite_float(item.get("a", 0.0), f"links[{idx}].a")
            alpha_val = _as_finite_float(item.get("alpha", 0.0), f"links[{idx}].alpha")
            d_val = _as_finite_float(item.get("d", 0.0), f"links[{idx}].d")
            theta_val = _as_finite_float(item.get("theta", 0.0), f"links[{idx}].theta")
            offset_val = _as_finite_float(item.get("offset", 0.0), f"links[{idx}].offset")
            q_min: float | None = None
            q_max: float | None = None
            if "limits" in item and item["limits"] is not None:
                lim = _parse_vector(item["limits"], f"links[{idx}].limits", expected_len=2)
                q_min, q_max = float(lim[0]), float(lim[1])
            if "q_min" in item and item["q_min"] is not None:
                q_min = _as_finite_float(item["q_min"], f"links[{idx}].q_min")
            if "q_max" in item and item["q_max"] is not None:
                q_max = _as_finite_float(item["q_max"], f"links[{idx}].q_max")
            if q_min is not None and q_max is not None and q_min > q_max:
                raise ValueError(f"DH link[{idx}] q_min ({q_min}) > q_max ({q_max})")
            links.append(
                {
                    "a": a_val,
                    "alpha": alpha_val,
                    "d": d_val,
                    "theta": theta_val,
                    "offset": offset_val,
                    "joint_type": jtype,
                    "q_min": q_min,
                    "q_max": q_max,
                }
            )
    elif "preset" in params or "robot" in params:
        raw_preset, default_conv = _builtin_dh_preset(str(params.get("preset", params.get("robot"))), params)
        convention = str(params.get("convention", params.get("dh_convention", default_conv))).lower().strip()
        links = [
            {
                "a": float(lk["a"]),
                "alpha": float(lk["alpha"]),
                "d": float(lk["d"]),
                "theta": float(lk["theta"]),
                "offset": float(lk.get("offset", 0.0)),
                "joint_type": str(lk["joint_type"]),
                "q_min": lk.get("q_min"),
                "q_max": lk.get("q_max"),
            }
            for lk in raw_preset
        ]
    else:
        raise ValueError("Manipulator requires 'dh_table'/'links' or 'preset'/'robot'")

    if convention not in ("standard", "modified", "craig"):
        raise ValueError(f"Unknown DH convention '{convention}'; use 'standard' or 'modified'")
    if convention == "craig":
        convention = "modified"

    # Optional global joint_limits array [[min_i, max_i], ...]
    if "joint_limits" in params and params["joint_limits"] is not None:
        raw_lims = params["joint_limits"]
        if not isinstance(raw_lims, list) or len(raw_lims) != len(links):
            raise ValueError(f"'joint_limits' must be a list of length {len(links)}")
        for i, pair in enumerate(raw_lims):
            if pair is None:
                continue
            lim = _parse_vector(pair, f"joint_limits[{i}]", expected_len=2)
            if lim[0] > lim[1]:
                raise ValueError(f"joint_limits[{i}] min > max")
            links[i]["q_min"] = float(lim[0])
            links[i]["q_max"] = float(lim[1])

    T_base = (
        _parse_matrix(params["T_base"], "T_base", expected_shape=(4, 4))
        if params.get("T_base") is not None
        else np.eye(4, dtype=np.float64)
    )
    T_tool = (
        _parse_matrix(params["T_tool"], "T_tool", expected_shape=(4, 4))
        if params.get("T_tool") is not None
        else np.eye(4, dtype=np.float64)
    )
    return links, convention, T_base, T_tool


def dh_link_transform(a: float, alpha: float, d: float, theta: float, convention: str = "standard") -> np.ndarray:
    """Single-link homogeneous transformation matrix in Standard or Modified (Craig) DH."""
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    if convention == "standard":
        return np.array(
            [
                [ct, -st * ca, st * sa, a * ct],
                [st, ct * ca, -ct * sa, a * st],
                [0.0, sa, ca, d],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    if convention == "modified":
        return np.array(
            [
                [ct, -st, 0.0, a],
                [st * ca, ct * ca, -sa, -d * sa],
                [st * sa, ct * sa, ca, d * ca],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    raise ValueError(f"Unknown DH convention '{convention}'")


def dh_forward_kinematics(
    links: list[dict[str, Any]],
    q: np.ndarray,
    convention: str = "standard",
    T_base: np.ndarray | None = None,
    T_tool: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Compute forward kinematics T_ee and all intermediate frame transforms [T_0, T_1, ..., T_n]."""
    n = len(links)
    qv = np.asarray(q, dtype=np.float64).reshape(n)
    T_curr = np.eye(4, dtype=np.float64) if T_base is None else np.asarray(T_base, dtype=np.float64).copy()
    frames = [T_curr.copy()]
    for i, lk in enumerate(links):
        if lk["joint_type"] == "R":
            theta = lk["theta"] + lk["offset"] + float(qv[i])
            d = lk["d"]
        else:
            theta = lk["theta"]
            d = lk["d"] + lk["offset"] + float(qv[i])
        Ai = dh_link_transform(lk["a"], lk["alpha"], d, theta, convention=convention)
        T_curr = T_curr @ Ai
        frames.append(T_curr.copy())
    T_ee = T_curr if T_tool is None else (T_curr @ np.asarray(T_tool, dtype=np.float64))
    return T_ee, frames


def dh_geometric_jacobian(
    links: list[dict[str, Any]],
    q: np.ndarray,
    convention: str = "standard",
    T_base: np.ndarray | None = None,
    T_tool: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 6xN geometric Jacobian J(q) = [J_v; J_omega] in base frame, plus T_ee."""
    T_ee, frames = dh_forward_kinematics(links, q, convention=convention, T_base=T_base, T_tool=T_tool)
    n = len(links)
    p_e = T_ee[:3, 3]
    J = np.zeros((6, n), dtype=np.float64)
    for i, lk in enumerate(links):
        # Standard DH: joint i actuates about z_{i-1} at o_{i-1} (frames[i])
        # Modified DH: joint i actuates about z_i at o_i (frames[i + 1])
        T_joint = frames[i] if convention == "standard" else frames[i + 1]
        z_i = T_joint[:3, 2]
        o_i = T_joint[:3, 3]
        if lk["joint_type"] == "R":
            J[:3, i] = np.cross(z_i, p_e - o_i)
            J[3:, i] = z_i
        else:
            J[:3, i] = z_i
            J[3:, i] = 0.0
    return J, T_ee


def dh_numerical_jacobian(
    links: list[dict[str, Any]],
    q: np.ndarray,
    convention: str = "standard",
    T_base: np.ndarray | None = None,
    T_tool: np.ndarray | None = None,
    eps: float = 1e-7,
) -> np.ndarray:
    """Central finite-difference 6xN geometric Jacobian for independent verification."""
    n = len(links)
    qv = np.asarray(q, dtype=np.float64).reshape(n)
    J_fd = np.zeros((6, n), dtype=np.float64)
    for i in range(n):
        dq = np.zeros(n, dtype=np.float64)
        dq[i] = eps
        Tp, _ = dh_forward_kinematics(links, qv + dq, convention=convention, T_base=T_base, T_tool=T_tool)
        Tm, _ = dh_forward_kinematics(links, qv - dq, convention=convention, T_base=T_base, T_tool=T_tool)
        J_fd[:3, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2.0 * eps)
        # Spatial angular velocity in base frame: log(R(q+eps) R(q-eps)^T) / (2 eps)
        J_fd[3:, i] = log_so3(Tp[:3, :3] @ Tm[:3, :3].T) / (2.0 * eps)
    return J_fd


def _analyze_jacobian(
    J: np.ndarray,
    task_space: str = "auto",
    singularity_tol: float = 1e-4,
) -> dict[str, Any]:
    n = J.shape[1]
    J_v = J[:3, :]
    J_xy = J[:2, :]

    if task_space == "position":
        J_active = J_v
        active_name = "position_3d"
    elif task_space == "planar_xy":
        J_active = J_xy
        active_name = "planar_xy_2d"
    elif task_space == "planar_xy_yaw":
        J_active = np.vstack([J[:2, :], J[5:6, :]])
        active_name = "planar_xy_yaw_3d"
    elif task_space == "full":
        J_active = J
        active_name = "full_se3_6d"
    else:
        # auto: use full 6D if n >= 6, else detect planar vs spatial
        if n >= 6:
            J_active = J
            active_name = "full_se3_6d"
        else:
            # Check if arm moves purely in XY plane (J_z == 0 and J_wx == J_wy == 0)
            is_planar = float(np.max(np.abs(J[[2, 3, 4], :]))) < 1e-12
            if is_planar and n == 2:
                J_active = J_xy
                active_name = "planar_xy_2d"
            elif is_planar and n >= 3:
                J_active = np.vstack([J[:2, :], J[5:6, :]])
                active_name = "planar_xy_yaw_3d"
            else:
                J_active = J_v
                active_name = "position_3d"

    sv_full = np.linalg.svd(J, compute_uv=False)
    sv_active = np.linalg.svd(J_active, compute_uv=False)
    det_jjt_6d = float(np.linalg.det(J @ J.T))
    w_6d = math.sqrt(max(0.0, det_jjt_6d))
    det_jjt_pos = float(np.linalg.det(J_v @ J_v.T))
    w_pos = math.sqrt(max(0.0, det_jjt_pos))
    det_jjt_active = float(np.linalg.det(J_active @ J_active.T))
    w_active = math.sqrt(max(0.0, det_jjt_active))

    s_max = float(sv_active[0]) if len(sv_active) > 0 else 0.0
    s_min = float(sv_active[-1]) if len(sv_active) > 0 else 0.0
    is_singular = (s_min < singularity_tol) or (J_active.shape[1] < J_active.shape[0])
    cond: float | None = None if s_min < 1e-14 else (s_max / s_min)

    return {
        "active_task_space": active_name,
        "singular_values_6d": sv_full.tolist(),
        "singular_values_active": sv_active.tolist(),
        "min_singular_value": s_min,
        "max_singular_value": s_max,
        "yoshikawa_manipulability": w_active,
        "yoshikawa_manipulability_6d": w_6d,
        "yoshikawa_manipulability_position": w_pos,
        "condition_number": cond,
        "is_singular": is_singular,
        "singularity_tol": singularity_tol,
    }


def _clip_joint_limits(q: np.ndarray, links: list[dict[str, Any]]) -> np.ndarray:
    out = q.copy()
    for i, lk in enumerate(links):
        if lk["q_min"] is not None:
            out[i] = max(float(lk["q_min"]), out[i])
        if lk["q_max"] is not None:
            out[i] = min(float(lk["q_max"]), out[i])
    return out


def _within_joint_limits(q: np.ndarray, links: list[dict[str, Any]], tol: float = 1e-9) -> bool:
    for i, lk in enumerate(links):
        if lk["q_min"] is not None and q[i] < float(lk["q_min"]) - tol:
            return False
        if lk["q_max"] is not None and q[i] > float(lk["q_max"]) + tol:
            return False
    return True


def _wrap_revolute_q(q: np.ndarray, links: list[dict[str, Any]]) -> np.ndarray:
    out = q.copy()
    for i, lk in enumerate(links):
        if lk["joint_type"] == "R":
            wrapped = (out[i] + math.pi) % (2.0 * math.pi) - math.pi
            q_min, q_max = lk["q_min"], lk["q_max"]
            if (q_min is None or wrapped >= q_min - 1e-12) and (q_max is None or wrapped <= q_max + 1e-12):
                out[i] = wrapped
    return out


def solve_ik(
    links: list[dict[str, Any]],
    target_position: np.ndarray,
    target_rotation: np.ndarray | None = None,
    convention: str = "standard",
    T_base: np.ndarray | None = None,
    T_tool: np.ndarray | None = None,
    q_init: np.ndarray | None = None,
    max_iters: int = 300,
    pos_tol: float = 1e-8,
    rot_tol: float = 1e-7,
    damping_init: float = 1e-2,
    rot_weight: float = 1.0,
    num_restarts: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Adaptive Levenberg-Marquardt Damped Least-Squares IK solver with joint-limit projection."""
    n = len(links)
    p_target = np.asarray(target_position, dtype=np.float64).reshape(3)
    full_pose = target_rotation is not None
    R_target = None if target_rotation is None else np.asarray(target_rotation, dtype=np.float64).reshape(3, 3)

    if q_init is not None:
        q0 = _clip_joint_limits(np.asarray(q_init, dtype=np.float64).reshape(n), links)
    else:
        q0 = np.zeros(n, dtype=np.float64)
        for i, lk in enumerate(links):
            if lk["q_min"] is not None and lk["q_max"] is not None:
                q0[i] = 0.5 * (float(lk["q_min"]) + float(lk["q_max"]))
        q0 = _clip_joint_limits(q0, links)

    def _eval_err(qv: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray]:
        T_cur, _ = dh_forward_kinematics(links, qv, convention=convention, T_base=T_base, T_tool=T_tool)
        ep = p_target - T_cur[:3, 3]
        p_err = float(np.linalg.norm(ep))
        if full_pose and R_target is not None:
            er = log_so3(R_target @ T_cur[:3, :3].T)
            r_err = float(np.linalg.norm(er))
            err_vec = np.concatenate([ep, rot_weight * er])
        else:
            r_err = 0.0
            err_vec = ep
        return err_vec, p_err, r_err, T_cur

    def _run_single(q_start: np.ndarray) -> tuple[np.ndarray, float, float, int, bool]:
        q = _clip_joint_limits(q_start.copy(), links)
        lam = max(1e-8, float(damping_init))
        err_vec, p_err, r_err, _ = _eval_err(q)
        cost = 0.5 * float(np.dot(err_vec, err_vec))
        iters = 0

        for it in range(1, max_iters + 1):
            iters = it
            if p_err <= pos_tol and (not full_pose or r_err <= rot_tol):
                return q, p_err, r_err, iters, True

            J_full, _ = dh_geometric_jacobian(links, q, convention=convention, T_base=T_base, T_tool=T_tool)
            if full_pose:
                J_use = np.vstack([J_full[:3, :], rot_weight * J_full[3:, :]])
            else:
                J_use = J_full[:3, :]

            JT = J_use.T
            H = JT @ J_use
            g = JT @ err_vec
            eye_n = np.eye(n, dtype=np.float64)

            accepted = False
            for _ in range(12):
                try:
                    dq = np.linalg.solve(H + (lam * lam) * eye_n, g)
                except np.linalg.LinAlgError:
                    lam = min(1e4, lam * 10.0)
                    continue

                max_step = float(np.max(np.abs(dq)))
                if max_step > 0.6:
                    dq = dq * (0.6 / max_step)

                q_trial = _clip_joint_limits(q + dq, links)
                if float(np.linalg.norm(q_trial - q)) < 1e-14:
                    break
                err_t, p_t, r_t, _ = _eval_err(q_trial)
                cost_t = 0.5 * float(np.dot(err_t, err_t))
                if cost_t < cost:
                    q = q_trial
                    err_vec, p_err, r_err, cost = err_t, p_t, r_t, cost_t
                    lam = max(1e-9, lam / 3.0)
                    accepted = True
                    break
                lam = min(1e4, lam * 5.0)

            if not accepted:
                break

        conv = p_err <= pos_tol and (not full_pose or r_err <= rot_tol)
        return q, p_err, r_err, iters, conv

    best_q, best_p, best_r, best_iters, best_conv = _run_single(q0)
    best_score = best_p + (best_r if full_pose else 0.0)
    restarts_used = 0

    if not best_conv and num_restarts > 0:
        rng = np.random.default_rng(seed)
        for rs in range(1, num_restarts + 1):
            restarts_used = rs
            q_seed = np.zeros(n, dtype=np.float64)
            for i, lk in enumerate(links):
                lo = -math.pi if lk["q_min"] is None else float(lk["q_min"])
                hi = math.pi if lk["q_max"] is None else float(lk["q_max"])
                if lk["joint_type"] == "P" and lk["q_min"] is None and lk["q_max"] is None:
                    lo, hi = -1.0, 1.0
                q_seed[i] = float(rng.uniform(lo, hi))
            q_try, p_try, r_try, it_try, conv_try = _run_single(q_seed)
            score_try = p_try + (r_try if full_pose else 0.0)
            if (conv_try and not best_conv) or (conv_try == best_conv and score_try < best_score):
                best_q, best_p, best_r, best_iters, best_conv = q_try, p_try, r_try, it_try, conv_try
                best_score = score_try
            if best_conv:
                break

    best_q = _wrap_revolute_q(best_q, links)
    J_sol, T_sol = dh_geometric_jacobian(links, best_q, convention=convention, T_base=T_base, T_tool=T_tool)
    ep_final = p_target - T_sol[:3, 3]
    pos_err_final = float(np.linalg.norm(ep_final))
    rot_err_final = (
        float(np.linalg.norm(log_so3(R_target @ T_sol[:3, :3].T)))
        if (full_pose and R_target is not None)
        else 0.0
    )
    converged = pos_err_final <= pos_tol and (not full_pose or rot_err_final <= rot_tol)

    return {
        "converged": converged,
        "q": best_q.tolist(),
        "pos_error": pos_err_final,
        "rot_error": rot_err_final,
        "iterations": best_iters,
        "restarts_used": restarts_used,
        "within_joint_limits": _within_joint_limits(best_q, links),
        "fk_pose": T_sol.tolist(),
        "fk_position": T_sol[:3, 3].tolist(),
        "fk_rotation": T_sol[:3, :3].tolist(),
        "fk_quaternion": rot_to_quat(T_sol[:3, :3]).tolist(),
        "so3_verification": verify_so3(T_sol[:3, :3]),
        "jacobian_analysis": _analyze_jacobian(J_sol, task_space="full" if full_pose else "position"),
    }


def solve_manipulator_dh_ik(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "fk_and_jacobian")).lower().strip()
    links, convention, T_base, T_tool = _parse_dh_model(params)
    n = len(links)

    if op in ("fk_and_jacobian", "fk", "forward_kinematics", "jacobian"):
        if "q" in params:
            q = _parse_vector(params["q"], "q", expected_len=n)
        else:
            q = np.zeros(n, dtype=np.float64)
        J, T_ee = dh_geometric_jacobian(links, q, convention=convention, T_base=T_base, T_tool=T_tool)
        _, frames = dh_forward_kinematics(links, q, convention=convention, T_base=T_base, T_tool=T_tool)
        J_fd = dh_numerical_jacobian(links, q, convention=convention, T_base=T_base, T_tool=T_tool)
        j_fd_max_err = float(np.max(np.abs(J - J_fd)))
        task_space = str(params.get("task_space", "auto")).lower().strip()
        sing_tol = _as_finite_float(params.get("singularity_tol", 1e-4), "singularity_tol")
        j_analysis = _analyze_jacobian(J, task_space=task_space, singularity_tol=sing_tol)

        return {
            "ok": True,
            "mode": "manipulator_dh_ik",
            "op": "fk_and_jacobian",
            "convention": convention,
            "dof": n,
            "q": q.tolist(),
            "within_joint_limits": _within_joint_limits(q, links),
            "T_ee": T_ee.tolist(),
            "position": T_ee[:3, 3].tolist(),
            "rotation": T_ee[:3, :3].tolist(),
            "quaternion": rot_to_quat(T_ee[:3, :3]).tolist(),
            "euler_zyx": rot_to_euler_zyx(T_ee[:3, :3]),
            "so3_verification": verify_so3(T_ee[:3, :3]),
            "joint_positions": [f[:3, 3].tolist() for f in frames],
            "jacobian": J.tolist(),
            "jacobian_fd": J_fd.tolist(),
            "jacobian_fd_max_error": j_fd_max_err,
            "jacobian_verified": j_fd_max_err < 1e-6,
            **j_analysis,
        }

    if op in ("solve_ik", "ik", "inverse_kinematics"):
        target_rot: np.ndarray | None = None
        if "target_pose" in params or "target_T" in params:
            T_tgt = _parse_matrix(params.get("target_pose", params.get("target_T")), "target_pose", expected_shape=(4, 4))
            so3_chk = verify_so3(T_tgt[:3, :3])
            if not so3_chk["is_so3"]:
                return {"ok": False, "error": "target_pose rotation block fails SO(3) verification", "so3_verification": so3_chk}
            target_pos = T_tgt[:3, 3]
            target_rot = T_tgt[:3, :3]
        elif "target_position" in params:
            target_pos = _parse_vector(params["target_position"], "target_position", expected_len=3)
            if params.get("target_rotation") is not None:
                target_rot = _parse_matrix(params["target_rotation"], "target_rotation", expected_shape=(3, 3))
                so3_chk = verify_so3(target_rot)
                if not so3_chk["is_so3"]:
                    return {"ok": False, "error": "target_rotation fails SO(3) verification"}
            elif params.get("target_quaternion") is not None:
                target_rot = quat_to_rot(_parse_vector(params["target_quaternion"], "target_quaternion", expected_len=4))
            elif params.get("target_euler_zyx") is not None:
                eul = _parse_vector(params["target_euler_zyx"], "target_euler_zyx", expected_len=3)
                target_rot = euler_zyx_to_rot(float(eul[0]), float(eul[1]), float(eul[2]))
        else:
            return {"ok": False, "error": "solve_ik requires 'target_pose'/'target_T' or 'target_position'"}

        q_init = _parse_vector(params["q_init"], "q_init", expected_len=n) if params.get("q_init") is not None else None
        max_iters = _as_strict_int(params.get("max_iters", 300), "max_iters")
        if max_iters < 1 or max_iters > _MAX_IK_ITERS:
            return {"ok": False, "error": f"max_iters must be in [1, {_MAX_IK_ITERS}]"}
        num_restarts = _as_strict_int(params.get("num_restarts", 8), "num_restarts")
        if num_restarts < 0 or num_restarts > _MAX_IK_RESTARTS:
            return {"ok": False, "error": f"num_restarts must be in [0, {_MAX_IK_RESTARTS}]"}
        pos_tol = _as_finite_float(params.get("pos_tol", 1e-8), "pos_tol")
        rot_tol = _as_finite_float(params.get("rot_tol", 1e-7), "rot_tol")
        damping = _as_finite_float(params.get("damping", 1e-2), "damping")
        rot_weight = _as_finite_float(params.get("rot_weight", 1.0), "rot_weight")
        seed = _as_strict_int(params.get("seed", 42), "seed")

        ik_res = solve_ik(
            links=links,
            target_position=target_pos,
            target_rotation=target_rot,
            convention=convention,
            T_base=T_base,
            T_tool=T_tool,
            q_init=q_init,
            max_iters=max_iters,
            pos_tol=pos_tol,
            rot_tol=rot_tol,
            damping_init=damping,
            rot_weight=rot_weight,
            num_restarts=num_restarts,
            seed=seed,
        )
        return {
            "ok": True,
            "mode": "manipulator_dh_ik",
            "op": "solve_ik",
            "convention": convention,
            "dof": n,
            "pose_mode": "full_se3" if target_rot is not None else "position_only",
            "target_position": target_pos.tolist(),
            "target_rotation": target_rot.tolist() if target_rot is not None else None,
            **ik_res,
        }

    return {
        "ok": False,
        "error": f"Unknown manipulator_dh_ik op '{op}'; use fk_and_jacobian or solve_ik",
    }


# ===========================================================================
# MODE 3: Orbital Astrodynamics (Kepler, COE<->ECI, Transfers, Lambert)
# ===========================================================================
def _resolve_mu(params: dict[str, Any]) -> float:
    if "mu" in params and params["mu"] is not None:
        mu = _as_finite_float(params["mu"], "mu")
        if mu <= 0.0:
            raise ValueError("Gravitational parameter 'mu' must be strictly positive")
        return mu
    body = str(params.get("body", "earth")).lower().strip()
    if body in _BODY_MU_KM3_S2:
        return _BODY_MU_KM3_S2[body]
    raise ValueError(f"Unknown celestial body '{body}'; specify numeric 'mu' or one of {sorted(_BODY_MU_KM3_S2)}")


def solve_kepler(mean_anomaly_rad: float, eccentricity: float, tol: float = 1e-14) -> dict[str, Any]:
    """Solve elliptical (M = E - e sin E), hyperbolic (M = e sinh H - H), or parabolic Kepler equation."""
    M = _as_finite_float(mean_anomaly_rad, "mean_anomaly_rad")
    e = _as_finite_float(eccentricity, "eccentricity")
    if e < 0.0:
        raise ValueError(f"Eccentricity must be >= 0, got {e}")

    # Elliptical: 0 <= e < 1
    if e < 1.0 - 1e-12:
        # Reduce M into [-pi, pi] while tracking revolutions for exact unwrapped residual
        k_rev = round(M / (2.0 * math.pi))
        M0 = M - 2.0 * math.pi * k_rev
        if abs(M0) < 1e-15:
            E0 = 0.0
            iters = 0
        else:
            lo = -math.pi if M0 < 0.0 else 0.0
            hi = 0.0 if M0 < 0.0 else math.pi
            if e < 0.8:
                E0 = M0 + e * math.sin(M0) + 0.5 * e * e * math.sin(2.0 * M0)
            else:
                E0 = math.copysign(min(math.pi, (6.0 * abs(M0)) ** (1.0 / 3.0)), M0)
            E0 = max(lo, min(hi, E0))
            iters = 0
            for it in range(1, _MAX_KEPLER_ITERS + 1):
                iters = it
                sE = math.sin(E0)
                cE = math.cos(E0)
                f = E0 - e * sE - M0
                if abs(f) <= tol * max(1.0, abs(M0)):
                    break
                if f < 0.0:
                    lo = E0
                else:
                    hi = E0
                fp = 1.0 - e * cE
                fpp = e * sE
                # Halley cubic step
                denom = fp - 0.5 * f * fpp / fp
                E_new = E0 - (f / denom if abs(denom) > 1e-15 else f / fp)
                if not (lo < E_new < hi):
                    E_new = 0.5 * (lo + hi)
                if abs(E_new - E0) <= tol * max(1.0, abs(E0)):
                    E0 = E_new
                    break
                E0 = E_new

        E_unwrapped = E0 + 2.0 * math.pi * k_rev
        E_principal = E_unwrapped % (2.0 * math.pi)
        nu = 2.0 * math.atan2(math.sqrt(1.0 + e) * math.sin(0.5 * E0), math.sqrt(1.0 - e) * math.cos(0.5 * E0))
        nu_mod = nu % (2.0 * math.pi)
        res = abs((E_unwrapped - e * math.sin(E_unwrapped)) - M)
        return {
            "orbit_type": "circular" if e < 1e-12 else "elliptical",
            "mean_anomaly_rad": M,
            "eccentricity": e,
            "eccentric_anomaly_rad": E_unwrapped,
            "eccentric_anomaly_principal_rad": E_principal,
            "true_anomaly_rad": nu_mod,
            "true_anomaly_signed_rad": nu,
            "residual": res,
            "iterations": iters,
            "verified": res < 1e-13,
        }

    # Parabolic: |e - 1| <= 1e-12 (Barker's equation: M = D + D^3/3, D = tan(nu/2))
    if abs(e - 1.0) <= 1e-12:
        w = 1.5 * M
        y = (abs(w) + math.hypot(1.0, w)) ** (1.0 / 3.0)
        D = math.copysign(y - 1.0 / y, w) if w != 0.0 else 0.0
        nu = 2.0 * math.atan(D)
        res = abs((D + (D ** 3) / 3.0) - M)
        return {
            "orbit_type": "parabolic",
            "mean_anomaly_rad": M,
            "eccentricity": 1.0,
            "parabolic_anomaly_D": D,
            "true_anomaly_rad": nu,
            "true_anomaly_signed_rad": nu,
            "residual": res,
            "iterations": 0,
            "verified": res < 1e-13,
        }

    # Hyperbolic: e > 1 (M = e sinh H - H)
    if abs(M) < 1e-15:
        H = 0.0
        iters = 0
    else:
        sgn = 1.0 if M > 0.0 else -1.0
        Ma = abs(M)
        # Strict positive bracket [0, hi] for Ma > 0
        if Ma < 1.0:
            H = min(math.asinh(Ma / (e - 1.0)), (6.0 * Ma / e) ** (1.0 / 3.0))
        else:
            H = math.log(2.0 * Ma / e + 1.8)
        lo = 0.0
        hi = max(H * 2.0 + 1.0, math.asinh(Ma / max(e - 1.0, 1e-12)) + 1.0)
        while e * math.sinh(min(hi, 700.0)) - hi < Ma and hi < 700.0:
            hi = min(700.0, hi * 2.0)
        H = max(lo, min(hi, H))
        iters = 0
        for it in range(1, _MAX_KEPLER_ITERS + 1):
            iters = it
            sh = math.sinh(H)
            ch = math.cosh(H)
            f = e * sh - H - Ma
            if abs(f) <= tol * max(1.0, Ma):
                break
            if f < 0.0:
                lo = H
            else:
                hi = H
            fp = e * ch - 1.0
            fpp = e * sh
            denom = fp - 0.5 * f * fpp / fp
            H_new = H - (f / denom if abs(denom) > 1e-15 else f / fp)
            if not (lo < H_new < hi):
                H_new = 0.5 * (lo + hi)
            if abs(H_new - H) <= tol * max(1.0, abs(H)):
                H = H_new
                break
            H = H_new
        H *= sgn

    nu = 2.0 * math.atan2(math.sqrt(e + 1.0) * math.sinh(0.5 * H), math.sqrt(e - 1.0) * math.cosh(0.5 * H))
    res = abs((e * math.sinh(H) - H) - M)
    rel_res = res / max(1.0, abs(M))
    return {
        "orbit_type": "hyperbolic",
        "mean_anomaly_rad": M,
        "eccentricity": e,
        "hyperbolic_anomaly_rad": H,
        "true_anomaly_rad": nu,
        "true_anomaly_signed_rad": nu,
        "residual": res,
        "relative_residual": rel_res,
        "iterations": iters,
        "verified": rel_res < 1e-13,
    }


def _rot_z(ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_x(ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def coe_to_rv(
    a: float | None,
    e: float,
    inc_rad: float,
    raan_rad: float,
    argp_rad: float,
    nu_rad: float,
    mu: float = _MU_EARTH_KM3_S2,
    p_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Classical Orbital Elements -> ECI state vectors (r_vec, v_vec, Q_pqw_to_eci)."""
    if e < 0.0:
        raise ValueError(f"Eccentricity must be >= 0, got {e}")
    if mu <= 0.0:
        raise ValueError(f"mu must be > 0, got {mu}")

    if p_override is not None:
        p = float(p_override)
    else:
        if a is None:
            raise ValueError("Must provide semi-major axis 'a' (or semi-latus rectum 'p' for parabolic)")
        if e < 1.0 - 1e-12 and a <= 0.0:
            raise ValueError(f"Elliptical orbit (e={e}) requires a > 0, got {a}")
        if e > 1.0 + 1e-12 and a >= 0.0:
            raise ValueError(f"Hyperbolic orbit (e={e}) requires a < 0, got {a}")
        p = a * (1.0 - e * e)

    if p <= 0.0:
        raise ValueError(f"Semi-latus rectum p must be > 0, got {p}")

    c_nu = math.cos(nu_rad)
    s_nu = math.sin(nu_rad)
    denom = 1.0 + e * c_nu
    if denom <= 1e-12:
        raise ValueError(f"True anomaly nu={nu_rad} lies at or beyond hyperbolic asymptote (1 + e cos nu = {denom})")

    r_mag = p / denom
    r_pqw = np.array([r_mag * c_nu, r_mag * s_nu, 0.0], dtype=np.float64)
    fac = math.sqrt(mu / p)
    v_pqw = np.array([-fac * s_nu, fac * (e + c_nu), 0.0], dtype=np.float64)

    Q = _rot_z(raan_rad) @ _rot_x(inc_rad) @ _rot_z(argp_rad)
    return Q @ r_pqw, Q @ v_pqw, Q


def rv_to_coe(r_vec: np.ndarray, v_vec: np.ndarray, mu: float = _MU_EARTH_KM3_S2) -> dict[str, Any]:
    """Exact ECI (r_vec, v_vec) -> Classical Orbital Elements with special-case handling."""
    rv = np.asarray(r_vec, dtype=np.float64).reshape(3)
    vv = np.asarray(v_vec, dtype=np.float64).reshape(3)
    r = float(np.linalg.norm(rv))
    v = float(np.linalg.norm(vv))
    if r < 1e-12:
        raise ValueError("Position vector r_vec has near-zero magnitude")
    if mu <= 0.0:
        raise ValueError("mu must be > 0")

    h = np.cross(rv, vv)
    h_mag = float(np.linalg.norm(h))
    if h_mag < 1e-12:
        raise ValueError("Rectilinear/degenerate trajectory: specific angular momentum ||r x v|| ~ 0")
    h_hat = h / h_mag

    n_vec = np.array([-h[1], h[0], 0.0], dtype=np.float64)
    n_mag = float(np.linalg.norm(n_vec))

    e_vec = ((v * v - mu / r) * rv - float(np.dot(rv, vv)) * vv) / mu
    e = float(np.linalg.norm(e_vec))

    energy = 0.5 * v * v - mu / r
    p = (h_mag * h_mag) / mu
    inc = math.atan2(math.hypot(float(h[0]), float(h[1])), float(h[2]))

    is_equatorial = n_mag < 1e-10 * h_mag
    is_circular = e < 1e-10

    if not is_equatorial and not is_circular:
        n_hat = n_vec / n_mag
        e_hat = e_vec / e
        raan = math.atan2(float(n_vec[1]), float(n_vec[0])) % (2.0 * math.pi)
        argp = math.atan2(float(np.dot(e_vec, np.cross(h_hat, n_hat))), float(np.dot(e_vec, n_hat))) % (2.0 * math.pi)
        nu_signed = math.atan2(float(np.dot(rv, np.cross(h_hat, e_hat))), float(np.dot(rv, e_hat)))
    elif is_equatorial and not is_circular:
        raan = 0.0
        e_hat = e_vec / e
        # Retrograde equatorial (i ~ pi) flips y-sign under R_x(pi)
        argp = (
            math.atan2(float(e_vec[1]), float(e_vec[0]))
            if h[2] >= 0.0
            else math.atan2(-float(e_vec[1]), float(e_vec[0]))
        ) % (2.0 * math.pi)
        nu_signed = math.atan2(float(np.dot(rv, np.cross(h_hat, e_hat))), float(np.dot(rv, e_hat)))
    elif not is_equatorial and is_circular:
        n_hat = n_vec / n_mag
        raan = math.atan2(float(n_vec[1]), float(n_vec[0])) % (2.0 * math.pi)
        argp = 0.0
        nu_signed = math.atan2(float(np.dot(rv, np.cross(h_hat, n_hat))), float(np.dot(rv, n_hat)))
    else:
        raan = 0.0
        argp = 0.0
        nu_signed = (
            math.atan2(float(rv[1]), float(rv[0]))
            if h[2] >= 0.0
            else math.atan2(-float(rv[1]), float(rv[0]))
        )

    if e < 1.0 - 1e-10:
        orbit_type = "circular" if is_circular else "elliptical"
        a: float | None = -mu / (2.0 * energy)
        nu = nu_signed % (2.0 * math.pi)
        E_anom = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(0.5 * nu), math.sqrt(1.0 + e) * math.cos(0.5 * nu))
        E_anom = E_anom % (2.0 * math.pi)
        M_anom = (E_anom - e * math.sin(E_anom)) % (2.0 * math.pi)
        period: float | None = 2.0 * math.pi * math.sqrt((a ** 3) / mu)
        rp = a * (1.0 - e)
        ra: float | None = a * (1.0 + e)
    elif e > 1.0 + 1e-10:
        orbit_type = "hyperbolic"
        a = -mu / (2.0 * energy)
        nu = nu_signed
        H_anom = 2.0 * math.atanh(math.sqrt((e - 1.0) / (e + 1.0)) * math.tan(0.5 * nu))
        M_anom = e * math.sinh(H_anom) - H_anom
        E_anom = H_anom
        period = None
        rp = a * (1.0 - e)
        ra = None
    else:
        orbit_type = "parabolic"
        a = None
        nu = nu_signed
        D = math.tan(0.5 * nu)
        E_anom = D
        M_anom = D + (D ** 3) / 3.0
        period = None
        rp = 0.5 * p
        ra = None

    return {
        "orbit_type": orbit_type,
        "a": a,
        "p": p,
        "e": e,
        "inc_rad": inc,
        "raan_rad": raan,
        "argp_rad": argp,
        "nu_rad": nu,
        "nu_signed_rad": nu_signed,
        "eccentric_or_hyperbolic_anomaly_rad": E_anom,
        "mean_anomaly_rad": M_anom,
        "specific_energy": energy,
        "angular_momentum_vec": h.tolist(),
        "angular_momentum_mag": h_mag,
        "eccentricity_vec": e_vec.tolist(),
        "periapsis_radius": rp,
        "apoapsis_radius": ra,
        "period_s": period,
        "is_equatorial": is_equatorial,
        "is_circular": is_circular,
    }


def _stumpff_c_s(z: float) -> tuple[float, float]:
    """Exact Stumpff functions C(z) and S(z) across elliptical, parabolic, and hyperbolic regimes."""
    if abs(z) <= 1e-3:
        # 9-term power series: < 1e-16 truncation error on |z| <= 1e-3
        c_val = 0.0
        s_val = 0.0
        term = 1.0
        for k in range(9):
            c_val += term / math.factorial(2 * k + 2)
            s_val += term / math.factorial(2 * k + 3)
            term *= -z
        return c_val, s_val
    if z > 0.0:
        sq = math.sqrt(z)
        return (1.0 - math.cos(sq)) / z, (sq - math.sin(sq)) / (z * sq)
    sq = math.sqrt(-z)
    if sq > 650.0:
        raise OverflowError(f"Stumpff argument z={z} too negative for float64")
    return (math.cosh(sq) - 1.0) / (-z), (math.sinh(sq) - sq) / ((-z) * sq)


def propagate_kepler_fg(
    r0: np.ndarray,
    v0: np.ndarray,
    dt: float,
    mu: float = _MU_EARTH_KM3_S2,
    tol: float = 1e-13,
) -> dict[str, Any]:
    """Universal-variable Kepler forward propagation via Lagrange f, g, f_dot, g_dot."""
    r0v = np.asarray(r0, dtype=np.float64).reshape(3)
    v0v = np.asarray(v0, dtype=np.float64).reshape(3)
    r0_mag = float(np.linalg.norm(r0v))
    v0_mag = float(np.linalg.norm(v0v))
    if r0_mag < 1e-12:
        raise ValueError("Initial position r0 has near-zero magnitude")
    if mu <= 0.0:
        raise ValueError("mu must be > 0")
    if abs(dt) < 1e-15:
        return {
            "r_vec": r0v.tolist(),
            "v_vec": v0v.tolist(),
            "chi": 0.0,
            "f": 1.0,
            "g": 0.0,
            "f_dot": 0.0,
            "g_dot": 1.0,
            "fg_identity_residual": 0.0,
            "time_residual": 0.0,
            "iterations": 0,
        }

    sqrt_mu = math.sqrt(mu)
    vr0 = float(np.dot(r0v, v0v)) / r0_mag
    alpha = 2.0 / r0_mag - (v0_mag * v0_mag) / mu  # 1/a

    # Initial guess for universal anomaly chi (Curtis / Vallado)
    if alpha > 1e-12:
        chi = sqrt_mu * abs(alpha) * dt
    elif alpha < -1e-12:
        a_hyp = 1.0 / alpha  # negative
        sgn = 1.0 if dt >= 0.0 else -1.0
        arg = max(
            1.0,
            (-2.0 * mu * alpha * dt)
            / (float(np.dot(r0v, v0v)) + sgn * math.sqrt(-mu * a_hyp) * (1.0 - r0_mag * alpha)),
        )
        chi = sgn * math.sqrt(-a_hyp) * math.log(arg)
    else:
        chi = sqrt_mu * dt / r0_mag

    def _f_and_df(x: float) -> tuple[float, float, float, float]:
        z = alpha * x * x
        C, S = _stumpff_c_s(z)
        x2 = x * x
        x3 = x2 * x
        F = (r0_mag * vr0 / sqrt_mu) * x2 * C + (1.0 - alpha * r0_mag) * x3 * S + r0_mag * x - sqrt_mu * dt
        dF = (r0_mag * vr0 / sqrt_mu) * x * (1.0 - z * S) + (1.0 - alpha * r0_mag) * x2 * C + r0_mag
        return F, dF, C, S

    # Since dF/dchi = r(chi) > 0 everywhere, F(chi) is strictly monotonically increasing!
    # Establish a guaranteed bracket if Newton tries to wander
    lo: float | None = None
    hi: float | None = None
    F, dF, C, S = _f_and_df(chi)
    iters = 0
    for it in range(1, _MAX_KEPLER_ITERS + 1):
        iters = it
        if abs(F) <= tol * max(1.0, sqrt_mu * abs(dt)):
            break
        if F < 0.0:
            lo = chi if (lo is None or chi > lo) else lo
        else:
            hi = chi if (hi is None or chi < hi) else hi

        step = F / dF if abs(dF) > 1e-15 else 0.0
        chi_new = chi - step
        # Clamp hyperbolic z to prevent Stumpff overflow
        if alpha < 0.0 and abs(alpha) * chi_new * chi_new > 300.0 * 300.0:
            chi_new = math.copysign(300.0 / math.sqrt(-alpha), chi_new)
        if lo is not None and hi is not None and not (lo < chi_new < hi):
            chi_new = 0.5 * (lo + hi)
        try:
            F_new, dF_new, C_new, S_new = _f_and_df(chi_new)
        except OverflowError:
            if lo is not None and hi is not None:
                chi_new = 0.5 * (lo + hi)
            else:
                chi_new = 0.5 * chi
            F_new, dF_new, C_new, S_new = _f_and_df(chi_new)

        if abs(chi_new - chi) <= tol * max(1.0, abs(chi)):
            chi, F, dF, C, S = chi_new, F_new, dF_new, C_new, S_new
            break
        chi, F, dF, C, S = chi_new, F_new, dF_new, C_new, S_new

    z = alpha * chi * chi
    C, S = _stumpff_c_s(z)
    f = 1.0 - (chi * chi / r0_mag) * C
    g = dt - (chi ** 3 / sqrt_mu) * S
    r_vec = f * r0v + g * v0v
    r_mag = float(np.linalg.norm(r_vec))
    f_dot = (sqrt_mu / (r_mag * r0_mag)) * (alpha * (chi ** 3) * S - chi)
    g_dot = 1.0 - (chi * chi / r_mag) * C
    v_vec = f_dot * r0v + g_dot * v0v

    return {
        "r_vec": r_vec.tolist(),
        "v_vec": v_vec.tolist(),
        "chi": chi,
        "z": z,
        "f": f,
        "g": g,
        "f_dot": f_dot,
        "g_dot": g_dot,
        "fg_identity_residual": abs((f * g_dot - f_dot * g) - 1.0),
        "time_residual": abs(F) / sqrt_mu,
        "iterations": iters,
    }


def solve_lambert(
    r1_vec: np.ndarray,
    r2_vec: np.ndarray,
    tof: float,
    mu: float = _MU_EARTH_KM3_S2,
    prograde: bool = True,
    long_way: bool | None = None,
    tol: float = 1e-13,
) -> dict[str, Any]:
    """Exact Universal-Variable Lambert Problem Solver with Stumpff C(z), S(z) & Lagrange f,g verification."""
    r1v = np.asarray(r1_vec, dtype=np.float64).reshape(3)
    r2v = np.asarray(r2_vec, dtype=np.float64).reshape(3)
    r1 = float(np.linalg.norm(r1v))
    r2 = float(np.linalg.norm(r2v))
    if r1 < 1e-12 or r2 < 1e-12:
        raise ValueError("r1 and r2 must have strictly positive magnitudes")
    if tof <= 0.0:
        raise ValueError(f"Time of flight 'tof' must be > 0, got {tof}")
    if mu <= 0.0:
        raise ValueError(f"Gravitational parameter 'mu' must be > 0, got {mu}")

    cross_12 = np.cross(r1v, r2v)
    dot_12 = float(np.dot(r1v, r2v))
    theta0 = math.atan2(float(np.linalg.norm(cross_12)), dot_12)  # in [0, pi]

    if long_way is not None:
        dnu = (2.0 * math.pi - theta0) if long_way else theta0
    else:
        if prograde:
            dnu = theta0 if cross_12[2] >= 0.0 else (2.0 * math.pi - theta0)
        else:
            dnu = theta0 if cross_12[2] < 0.0 else (2.0 * math.pi - theta0)

    if abs(dnu) < 1e-10 or abs(dnu - math.pi) < 1e-10 or abs(dnu - 2.0 * math.pi) < 1e-10:
        raise ValueError(
            f"Singular transfer angle delta_nu={dnu:.6f} rad (0 or pi); orbital transfer plane is undefined"
        )

    cos_dnu = math.cos(dnu)
    sin_dnu = math.sin(dnu)
    A = math.copysign(math.sqrt(max(0.0, r1 * r2 * (1.0 + cos_dnu))), sin_dnu)
    if abs(A) < 1e-14:
        raise ValueError("Lambert geometry constant A is zero (180-degree singular transfer)")

    sqrt_mu = math.sqrt(mu)
    z_max_bound = 4.0 * math.pi * math.pi  # 0-revolution upper asymptote

    def _eval_y_t_dt(z: float) -> tuple[float, float, float, float, float]:
        C, S = _stumpff_c_s(z)
        sqrt_C = math.sqrt(C)
        y = r1 + r2 + A * (z * S - 1.0) / sqrt_C
        if y <= 0.0:
            return y, -1.0, 0.0, C, S

        # Cancellation-free time-of-flight evaluation for extreme negative z with A < 0
        if z < -1.0 and A < 0.0:
            sq = math.sqrt(-z)
            ch_m1 = math.cosh(sq) - 1.0
            sh = math.sinh(sq)
            bracket_term = (r1 + r2) * (S / (C * sqrt_C)) + A * ((sq * sh - 2.0 * ch_m1) / (ch_m1 * ch_m1))
            t_val = (math.sqrt(y) / sqrt_mu) * bracket_term
        else:
            chi = math.sqrt(y / C)
            t_val = ((chi ** 3) * S + A * math.sqrt(y)) / sqrt_mu

        # Exact derivative dt/dz
        if abs(z) < 1e-5:
            dt_dz = (
                (math.sqrt(2.0) / 40.0) * (y ** 1.5)
                + (A / 8.0) * (math.sqrt(y) + A * math.sqrt(0.5 / y))
            ) / sqrt_mu
        else:
            dt_dz = (
                ((y / C) ** 1.5) * ((1.0 / (2.0 * z)) * (C - 1.5 * S / C) + 0.75 * (S * S) / C)
                + (A / 8.0) * (3.0 * (S / C) * math.sqrt(y) + A * math.sqrt(C / y))
            ) / sqrt_mu
        return y, t_val, dt_dz, C, S

    # Step 1: Establish guaranteed strict bracket [z_lo, z_hi] with y > 0 and t(z_lo) <= tof <= t(z_hi)
    y0, t0, _, _, _ = _eval_y_t_dt(0.0)
    if y0 <= 0.0:
        raise ValueError("Unexpected negative y(0) in Lambert problem")

    if abs(t0 - tof) <= tol * tof:
        z_sol = 0.0
        iters = 0
    else:
        if t0 < tof:
            # Elliptical transfer: root in (0, 4 pi^2)
            z_lo = 0.0
            delta = 1.0
            z_hi = z_max_bound - delta
            while True:
                _, t_hi, _, _, _ = _eval_y_t_dt(z_hi)
                if t_hi >= tof or delta < 1e-13:
                    break
                z_lo = z_hi
                delta *= 0.25
                z_hi = z_max_bound - delta
            if t_hi < tof:
                raise ValueError("Requested time of flight exceeds 0-revolution Lambert numerical range")
            z = 0.5 * (z_lo + z_hi)
        else:
            # Hyperbolic transfer: root in (z_min, 0)
            z_hi = 0.0
            z_probe = -1.0
            z_invalid: float | None = None
            z_lo = -1.0
            found_bracket = False
            for _ in range(80):
                try:
                    yp, tp, _, _, _ = _eval_y_t_dt(z_probe)
                except OverflowError:
                    z_invalid = z_probe
                    break
                if yp <= 0.0:
                    z_invalid = z_probe
                    break
                if tp <= tof:
                    z_lo = z_probe
                    found_bracket = True
                    break
                z_hi = z_probe
                z_probe *= 2.0

            if not found_bracket and z_invalid is not None:
                # Bisect between z_invalid (y<=0 or overflow) and z_hi (y>0, t>tof) until y>0 & t<=tof
                a_b, b_b = z_invalid, z_hi
                for _ in range(120):
                    mid = 0.5 * (a_b + b_b)
                    try:
                        ym, tm, _, _, _ = _eval_y_t_dt(mid)
                    except OverflowError:
                        a_b = mid
                        continue
                    if ym <= 0.0:
                        a_b = mid
                    elif tm <= tof:
                        z_lo = mid
                        z_hi = b_b
                        found_bracket = True
                        break
                    else:
                        b_b = mid
            if not found_bracket:
                raise ValueError("Failed to bracket hyperbolic Lambert transfer for requested time of flight")
            z = 0.5 * (z_lo + z_hi)

        # Step 2: Safeguarded Newton-Raphson + bisection
        iters = 0
        z_sol = z
        for it in range(1, _MAX_LAMBERT_ITERS + 1):
            iters = it
            yz, tz, dtdz, _, _ = _eval_y_t_dt(z)
            if yz <= 0.0:
                z_lo = z
                z = 0.5 * (z_lo + z_hi)
                continue
            F = tz - tof
            if abs(F) <= tol * tof or abs(z_hi - z_lo) <= 1e-14 * max(1.0, abs(z)):
                z_sol = z
                break
            if F < 0.0:
                z_lo = z
            else:
                z_hi = z

            # Newton step when derivative is positive and reliable
            if dtdz > 1e-15:
                z_new = z - F / dtdz
            else:
                z_new = 0.5 * (z_lo + z_hi)

            if not (z_lo < z_new < z_hi):
                z_new = 0.5 * (z_lo + z_hi)
            else:
                y_chk, _, _, _, _ = _eval_y_t_dt(z_new)
                if y_chk <= 0.0:
                    z_new = 0.5 * (z_lo + z_hi)
            z = z_new
            z_sol = z

    y_sol, t_sol, _, C_sol, S_sol = _eval_y_t_dt(z_sol)
    f = 1.0 - y_sol / r1
    g = A * math.sqrt(y_sol / mu)
    g_dot = 1.0 - y_sol / r2
    f_dot = (sqrt_mu / (r1 * r2)) * math.sqrt(y_sol / C_sol) * (z_sol * S_sol - 1.0)

    v1_vec = (r2v - f * r1v) / g
    v2_vec = (g_dot * r2v - r1v) / g

    # Independent forward propagation check via Lagrange f, g universal Kepler propagator
    prop = propagate_kepler_fg(r1v, v1_vec, tof, mu=mu)
    r2_prop = np.asarray(prop["r_vec"], dtype=np.float64)
    v2_prop = np.asarray(prop["v_vec"], dtype=np.float64)
    pos_err = float(np.linalg.norm(r2_prop - r2v))
    rel_pos_err = pos_err / r2
    vel_err = float(np.linalg.norm(v2_prop - v2_vec))

    transfer_coe = rv_to_coe(r1v, v1_vec, mu=mu)
    return {
        "v1_vec": v1_vec.tolist(),
        "v2_vec": v2_vec.tolist(),
        "v1_mag": float(np.linalg.norm(v1_vec)),
        "v2_mag": float(np.linalg.norm(v2_vec)),
        "delta_nu_rad": dnu,
        "delta_nu_deg": math.degrees(dnu),
        "prograde": prograde,
        "z": z_sol,
        "y": y_sol,
        "stumpff_C": C_sol,
        "stumpff_S": S_sol,
        "f": f,
        "g": g,
        "f_dot": f_dot,
        "g_dot": g_dot,
        "fg_identity_residual": abs((f * g_dot - f_dot * g) - 1.0),
        "tof_residual": abs(t_sol - tof),
        "iterations": iters,
        "transfer_orbit_coe": transfer_coe,
        "propagation_verification": {
            "propagated_r2": r2_prop.tolist(),
            "propagated_v2": v2_prop.tolist(),
            "pos_error": pos_err,
            "rel_pos_error": rel_pos_err,
            "vel_error": vel_err,
            "verified": (pos_err < 1e-6) or (rel_pos_err < 1e-11),
        },
    }


def _solve_bi_elliptic_crossover_ratio() -> float:
    """Numerically solve exact asymptotic bi-parabolic vs Hohmann crossover r2/r1 ~ 11.93876547."""
    def _diff(rho: float) -> float:
        # Normalized by v_c1 = 1: dv_hohmann - dv_biparabolic
        dv_h = (math.sqrt(2.0 * rho / (1.0 + rho)) - 1.0) + (1.0 / math.sqrt(rho)) * (
            1.0 - math.sqrt(2.0 / (1.0 + rho))
        )
        dv_bp = (math.sqrt(2.0) - 1.0) * (1.0 + 1.0 / math.sqrt(rho))
        return dv_h - dv_bp

    lo, hi = 10.0, 14.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _diff(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def solve_transfer_analysis(params: dict[str, Any]) -> dict[str, Any]:
    """Hohmann vs Bi-Elliptic transfer Delta-v & TOF + inclination plane-change analysis."""
    mu = _resolve_mu(params)
    r1 = _as_finite_float(params["r1"], "r1")
    r2 = _as_finite_float(params["r2"], "r2")
    if r1 <= 0.0 or r2 <= 0.0:
        raise ValueError("Orbital radii r1 and r2 must be strictly positive")

    vc1 = math.sqrt(mu / r1)
    vc2 = math.sqrt(mu / r2)
    a_h = 0.5 * (r1 + r2)
    vt1_h = math.sqrt(mu * (2.0 / r1 - 1.0 / a_h))
    vt2_h = math.sqrt(mu * (2.0 / r2 - 1.0 / a_h))
    dv1_h = abs(vt1_h - vc1)
    dv2_h = abs(vc2 - vt2_h)
    dv_h = dv1_h + dv2_h
    tof_h = math.pi * math.sqrt((a_h ** 3) / mu)

    r_max = max(r1, r2)
    r_b = _as_finite_float(params.get("r_b", params.get("r_bi", r_max * 3.0)), "r_b")
    if r_b < r_max:
        raise ValueError(f"Bi-elliptic intermediate radius r_b ({r_b}) must be >= max(r1, r2) ({r_max})")

    a1_b = 0.5 * (r1 + r_b)
    a2_b = 0.5 * (r_b + r2)
    v1_t1 = math.sqrt(mu * (2.0 / r1 - 1.0 / a1_b))
    vb_t1 = math.sqrt(mu * (2.0 / r_b - 1.0 / a1_b))
    vb_t2 = math.sqrt(mu * (2.0 / r_b - 1.0 / a2_b))
    v2_t2 = math.sqrt(mu * (2.0 / r2 - 1.0 / a2_b))
    dv1_b = abs(v1_t1 - vc1)
    dv2_b = abs(vb_t2 - vb_t1)
    dv3_b = abs(vc2 - v2_t2)
    dv_b = dv1_b + dv2_b + dv3_b
    tof_b = math.pi * math.sqrt((a1_b ** 3) / mu) + math.pi * math.sqrt((a2_b ** 3) / mu)

    # Bi-parabolic limit (r_b -> infinity)
    dv_biparabolic = (math.sqrt(2.0) - 1.0) * (vc1 + vc2)
    ratio = max(r1, r2) / min(r1, r2)
    exact_crossover = _solve_bi_elliptic_crossover_ratio()

    out: dict[str, Any] = {
        "ok": True,
        "mode": "orbital_astrodynamics",
        "op": "transfer_analysis",
        "mu": mu,
        "r1": r1,
        "r2": r2,
        "radius_ratio": ratio,
        "r_b": r_b,
        "v_circ_1": vc1,
        "v_circ_2": vc2,
        "hohmann": {
            "a_transfer": a_h,
            "v_transfer_1": vt1_h,
            "v_transfer_2": vt2_h,
            "dv1": dv1_h,
            "dv2": dv2_h,
            "total_dv": dv_h,
            "tof_s": tof_h,
            "tof_hours": tof_h / 3600.0,
        },
        "bi_elliptic": {
            "r_b": r_b,
            "a1": a1_b,
            "a2": a2_b,
            "dv1": dv1_b,
            "dv2": dv2_b,
            "dv3": dv3_b,
            "total_dv": dv_b,
            "tof_s": tof_b,
            "tof_hours": tof_b / 3600.0,
            "bi_parabolic_limit_dv": dv_biparabolic,
        },
        "comparison": {
            "exact_bi_elliptic_crossover_ratio": exact_crossover,
            "ratio_exceeds_crossover": ratio > exact_crossover,
            "bi_elliptic_beats_hohmann": dv_b < dv_h,
            "dv_savings_bi_elliptic_over_hohmann": dv_h - dv_b,
            "tof_ratio_bi_to_hohmann": tof_b / tof_h,
        },
    }

    # Optional inclination plane change (separate, combined at r2, and optimal split between r1 and r2)
    di_rad: float | None = None
    if params.get("delta_inc_rad") is not None:
        di_rad = abs(_as_finite_float(params["delta_inc_rad"], "delta_inc_rad"))
    elif params.get("delta_inc_deg") is not None:
        di_rad = abs(math.radians(_as_finite_float(params["delta_inc_deg"], "delta_inc_deg")))

    if di_rad is not None:
        dv_pure_inc_r2 = 2.0 * vc2 * math.sin(0.5 * di_rad)
        dv_separate = dv_h + dv_pure_inc_r2
        dv2_combined = math.sqrt(vt2_h * vt2_h + vc2 * vc2 - 2.0 * vt2_h * vc2 * math.cos(di_rad))
        dv_combined_at_r2 = dv1_h + dv2_combined

        # Golden-section search for optimal plane-change split di1 in [0, di_rad]
        def _split_dv(di1: float) -> float:
            di2 = di_rad - di1
            b1 = math.sqrt(vc1 * vc1 + vt1_h * vt1_h - 2.0 * vc1 * vt1_h * math.cos(di1))
            b2 = math.sqrt(vt2_h * vt2_h + vc2 * vc2 - 2.0 * vt2_h * vc2 * math.cos(di2))
            return b1 + b2

        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        lo_g, hi_g = 0.0, di_rad
        c_g = hi_g - phi * (hi_g - lo_g)
        d_g = lo_g + phi * (hi_g - lo_g)
        fc, fd = _split_dv(c_g), _split_dv(d_g)
        for _ in range(80):
            if fc < fd:
                hi_g = d_g
                d_g, fd = c_g, fc
                c_g = hi_g - phi * (hi_g - lo_g)
                fc = _split_dv(c_g)
            else:
                lo_g = c_g
                c_g, fc = d_g, fd
                d_g = lo_g + phi * (hi_g - lo_g)
                fd = _split_dv(d_g)
        di1_opt = 0.5 * (lo_g + hi_g)
        dv_opt_split = _split_dv(di1_opt)
        out["plane_change"] = {
            "delta_inc_rad": di_rad,
            "delta_inc_deg": math.degrees(di_rad),
            "pure_plane_change_dv_at_r2": dv_pure_inc_r2,
            "separate_hohmann_plus_plane_change_dv": dv_separate,
            "combined_burn_at_r2_total_dv": dv_combined_at_r2,
            "combined_burn_savings_vs_separate": dv_separate - dv_combined_at_r2,
            "optimal_split_di1_rad": di1_opt,
            "optimal_split_di2_rad": di_rad - di1_opt,
            "optimal_split_total_dv": dv_opt_split,
            "optimal_split_savings_vs_combined_r2": dv_combined_at_r2 - dv_opt_split,
        }
    return out


def solve_orbital_astrodynamics(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "kepler")).lower().strip()

    if op in ("kepler", "solve_kepler"):
        M = _as_finite_float(params.get("mean_anomaly_rad", params.get("M")), "mean_anomaly_rad")
        e = _as_finite_float(params.get("eccentricity", params.get("e")), "eccentricity")
        res = solve_kepler(M, e)
        return {"ok": True, "mode": "orbital_astrodynamics", "op": "kepler", **res}

    if op == "coe_to_rv":
        mu = _resolve_mu(params)
        e = _as_finite_float(params["e"], "e")
        a = None if params.get("a") is None else _as_finite_float(params["a"], "a")
        p_ov = None if params.get("p") is None else _as_finite_float(params["p"], "p")
        inc = _as_finite_float(params.get("inc_rad", 0.0), "inc_rad")
        raan = _as_finite_float(params.get("raan_rad", 0.0), "raan_rad")
        argp = _as_finite_float(params.get("argp_rad", 0.0), "argp_rad")
        nu = _as_finite_float(params.get("nu_rad", 0.0), "nu_rad")
        r_vec, v_vec, Q = coe_to_rv(a, e, inc, raan, argp, nu, mu=mu, p_override=p_ov)
        coe_back = rv_to_coe(r_vec, v_vec, mu=mu)
        return {
            "ok": True,
            "mode": "orbital_astrodynamics",
            "op": "coe_to_rv",
            "mu": mu,
            "r_vec": r_vec.tolist(),
            "v_vec": v_vec.tolist(),
            "r_mag": float(np.linalg.norm(r_vec)),
            "v_mag": float(np.linalg.norm(v_vec)),
            "Q_pqw_to_eci": Q.tolist(),
            "so3_verification": verify_so3(Q),
            "round_trip_coe": coe_back,
        }

    if op == "rv_to_coe":
        mu = _resolve_mu(params)
        r_vec = _parse_vector(params["r_vec"], "r_vec", expected_len=3)
        v_vec = _parse_vector(params["v_vec"], "v_vec", expected_len=3)
        coe = rv_to_coe(r_vec, v_vec, mu=mu)
        r_back, v_back, _ = coe_to_rv(
            coe["a"],
            coe["e"],
            coe["inc_rad"],
            coe["raan_rad"],
            coe["argp_rad"],
            coe["nu_rad"],
            mu=mu,
            p_override=coe["p"] if coe["orbit_type"] == "parabolic" else None,
        )
        r_err = float(np.linalg.norm(r_back - r_vec))
        v_err = float(np.linalg.norm(v_back - v_vec))
        return {
            "ok": True,
            "mode": "orbital_astrodynamics",
            "op": "rv_to_coe",
            "mu": mu,
            **coe,
            "round_trip_r_error": r_err,
            "round_trip_v_error": v_err,
            "round_trip_verified": (r_err / float(np.linalg.norm(r_vec)) < 1e-10)
            and (v_err / max(1e-12, float(np.linalg.norm(v_vec))) < 1e-10),
        }

    if op in ("transfer_analysis", "hohmann_bi_elliptic", "transfers"):
        return solve_transfer_analysis(params)

    if op in ("lambert", "solve_lambert"):
        mu = _resolve_mu(params)
        r1 = _parse_vector(params["r1"], "r1", expected_len=3)
        r2 = _parse_vector(params["r2"], "r2", expected_len=3)
        tof = _as_finite_float(params["tof"], "tof")
        prograde = bool(params.get("prograde", True))
        long_way = None if params.get("long_way") is None else bool(params["long_way"])
        res = solve_lambert(r1, r2, tof, mu=mu, prograde=prograde, long_way=long_way)
        if params.get("v1_init") is not None and params.get("v2_target") is not None:
            v1_i = _parse_vector(params["v1_init"], "v1_init", expected_len=3)
            v2_t = _parse_vector(params["v2_target"], "v2_target", expected_len=3)
            dv1 = float(np.linalg.norm(np.asarray(res["v1_vec"]) - v1_i))
            dv2 = float(np.linalg.norm(v2_t - np.asarray(res["v2_vec"])))
            res["dv1_departure"] = dv1
            res["dv2_arrival"] = dv2
            res["total_transfer_dv"] = dv1 + dv2
        return {"ok": True, "mode": "orbital_astrodynamics", "op": "lambert", "mu": mu, **res}

    if op in ("kepler_propagate", "propagate"):
        mu = _resolve_mu(params)
        r0 = _parse_vector(params.get("r0", params.get("r_vec")), "r0", expected_len=3)
        v0 = _parse_vector(params.get("v0", params.get("v_vec")), "v0", expected_len=3)
        dt = _as_finite_float(params.get("dt", params.get("tof")), "dt")
        prop = propagate_kepler_fg(r0, v0, dt, mu=mu)
        return {"ok": True, "mode": "orbital_astrodynamics", "op": "kepler_propagate", "mu": mu, "dt": dt, **prop}

    return {
        "ok": False,
        "error": (
            f"Unknown orbital_astrodynamics op '{op}'; use kepler, coe_to_rv, rv_to_coe, "
            "transfer_analysis, lambert, or kepler_propagate"
        ),
    }


# ===========================================================================
# MODE 4: 3D Rigid-Body Euler Dynamics & Dzhanibekov Effect (Dormand-Prince RK45)
# ===========================================================================
def _parse_inertia_tensor(raw: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse principal moments [I1, I2, I3] or symmetric positive-definite 3x3 matrix I.

    Returns (I_3x3, I_inv_3x3, eigvals_sorted, eigvecs_sorted_cols).
    """
    if isinstance(raw, (list, tuple)) and len(raw) == 3 and not isinstance(raw[0], (list, tuple)):
        diag = _parse_vector(raw, "inertia", expected_len=3)
        I_mat = np.diag(diag)
    else:
        I_mat = _parse_matrix(raw, "inertia", expected_shape=(3, 3))
        if float(np.max(np.abs(I_mat - I_mat.T))) > 1e-8:
            raise ValueError("Inertia tensor must be symmetric (|I - I^T| <= 1e-8)")
        I_mat = 0.5 * (I_mat + I_mat.T)

    eigvals, eigvecs = np.linalg.eigh(I_mat)
    if float(eigvals[0]) <= 0.0:
        raise ValueError(f"Inertia tensor must be strictly positive definite, min eigenvalue={eigvals[0]:.3e}")
    # Ensure right-handed principal-axis frame det(V) = +1
    if float(np.linalg.det(eigvecs)) < 0.0:
        eigvecs[:, 2] *= -1.0
    I_inv = eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T
    return I_mat, I_inv, eigvals, eigvecs


def _rk45_dormand_prince_rigid_body(
    I_mat: np.ndarray,
    I_inv: np.ndarray,
    omega0: np.ndarray,
    q0: np.ndarray,
    t0: float,
    t1: float,
    torque_body: np.ndarray,
    torque_inertial: np.ndarray | None,
    viscous_damping: float,
    rtol: float,
    atol: float,
    n_samples: int,
    max_steps: int,
) -> dict[str, Any]:
    """Pure-NumPy adaptive Dormand-Prince RK45 solver for Euler rigid-body + unit-quaternion ODE."""
    # Dormand-Prince 5(4) Butcher tableau
    a21 = 1.0 / 5.0
    a31, a32 = 3.0 / 40.0, 9.0 / 40.0
    a41, a42, a43 = 44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0
    a51, a52, a53, a54 = 19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0
    a61, a62, a63, a64, a65 = 9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0
    b1, b3, b4, b5, b6 = 35.0 / 384.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0
    e1 = 71.0 / 57600.0
    e3 = -71.0 / 16695.0
    e4 = 71.0 / 1920.0
    e5 = -17253.0 / 339200.0
    e6 = 22.0 / 525.0
    e7 = -1.0 / 40.0

    def _rhs(y: np.ndarray) -> np.ndarray:
        w = y[:3]
        q = y[3:]
        Iw = I_mat @ w
        tau = torque_body
        if torque_inertial is not None:
            Rq = quat_to_rot(q)
            tau = tau + Rq.T @ torque_inertial
        if viscous_damping != 0.0:
            tau = tau - viscous_damping * w
        w_dot = I_inv @ (tau - np.cross(w, Iw))
        # q_dot = 0.5 * q (*) [0, wx, wy, wz]
        qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
        q_dot = 0.5 * np.array(
            [
                -qx * wx - qy * wy - qz * wz,
                qw * wx + qy * wz - qz * wy,
                qw * wy - qx * wz + qz * wx,
                qw * wz + qx * wy - qy * wx,
            ],
            dtype=np.float64,
        )
        return np.concatenate([w_dot, q_dot])

    q_init_u = quat_normalize(q0)
    y = np.concatenate([omega0, q_init_u])
    t = float(t0)
    duration = float(t1 - t0)
    if duration <= 0.0:
        raise ValueError("Integration duration t1 - t0 must be > 0")

    t_eval = np.linspace(t0, t1, n_samples)
    eval_idx = 1
    out_t = [t0]
    out_w = [omega0.copy()]
    out_q = [q_init_u.copy()]

    # Initial step size heuristic
    k1 = _rhs(y)
    rate_scale = float(np.linalg.norm(k1))
    h = min(duration * 0.05, 0.01 / max(1.0, rate_scale))
    h = max(h, 1e-8)
    h_min = 1e-12 * max(1.0, duration)
    h_max = duration / max(10.0, float(n_samples - 1))

    accepted_steps = 0
    rejected_steps = 0
    max_raw_quat_drift = 0.0

    # Conservation trackers across ALL accepted steps (not just sampled points)
    T0 = 0.5 * float(omega0 @ (I_mat @ omega0))
    L0_body = I_mat @ omega0
    L0_mag = float(np.linalg.norm(L0_body))
    L0_inertial = quat_to_rot(q_init_u) @ L0_body

    max_T_abs = 0.0
    max_L_mag_abs = 0.0
    max_L_inert_abs = 0.0

    for _ in range(max_steps):
        if t >= t1 - 1e-14 * max(1.0, abs(t1)):
            break
        if t + h > t1:
            h = t1 - t

        k2 = _rhs(y + h * (a21 * k1))
        k3 = _rhs(y + h * (a31 * k1 + a32 * k2))
        k4 = _rhs(y + h * (a41 * k1 + a42 * k2 + a43 * k3))
        k5 = _rhs(y + h * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4))
        k6 = _rhs(y + h * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5))
        y_next = y + h * (b1 * k1 + b3 * k3 + b4 * k4 + b5 * k5 + b6 * k6)
        k7 = _rhs(y_next)

        err_vec = h * (e1 * k1 + e3 * k3 + e4 * k4 + e5 * k5 + e6 * k6 + e7 * k7)
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_next))
        err_norm = float(np.sqrt(np.mean((err_vec / scale) ** 2)))

        if err_norm <= 1.0 or h <= h_min:
            # Interpolate any requested sample timestamps inside (t, t + h] using cubic Hermite
            t_new = t + h
            raw_q_nrm = float(np.linalg.norm(y_next[3:]))
            max_raw_quat_drift = max(max_raw_quat_drift, abs(raw_q_nrm - 1.0))
            y_next_norm = y_next.copy()
            y_next_norm[3:] = y_next_norm[3:] / raw_q_nrm

            while eval_idx < n_samples and t_eval[eval_idx] <= t_new + 1e-14 * max(1.0, abs(t1)):
                ts = float(t_eval[eval_idx])
                s = max(0.0, min(1.0, (ts - t) / h))
                h00 = (2.0 * s - 3.0) * s * s + 1.0
                h10 = ((s - 2.0) * s + 1.0) * s
                h01 = (-2.0 * s + 3.0) * s * s
                h11 = (s - 1.0) * s * s
                ys = h00 * y + h10 * h * k1 + h01 * y_next + h11 * h * k7
                out_t.append(ts)
                out_w.append(ys[:3].copy())
                out_q.append(quat_normalize(ys[3:]))
                eval_idx += 1

            t = t_new
            y = y_next_norm
            k1 = _rhs(y)
            accepted_steps += 1

            # Update invariant drift monitors
            w_cur = y[:3]
            q_cur = y[3:]
            L_cur = I_mat @ w_cur
            T_cur = 0.5 * float(w_cur @ L_cur)
            L_mag_cur = float(np.linalg.norm(L_cur))
            L_inert_cur = quat_to_rot(q_cur) @ L_cur
            max_T_abs = max(max_T_abs, abs(T_cur - T0))
            max_L_mag_abs = max(max_L_mag_abs, abs(L_mag_cur - L0_mag))
            max_L_inert_abs = max(max_L_inert_abs, float(np.linalg.norm(L_inert_cur - L0_inertial)))

            fac = 5.0 if err_norm < 1e-16 else min(5.0, max(0.2, 0.9 * (err_norm ** -0.2)))
            h = min(h_max, max(h_min, h * fac))
        else:
            rejected_steps += 1
            fac = max(0.1, min(0.5, 0.9 * (err_norm ** -0.25)))
            h = max(h_min, h * fac)

    if t < t1 - 1e-9 * max(1.0, duration):
        raise RuntimeError(f"RK45 hit max_steps={max_steps} at t={t:.6f} before t1={t1:.6f}")

    # Guarantee final point matches t1 if rounding missed last eval_idx
    while eval_idx < n_samples:
        out_t.append(float(t_eval[eval_idx]))
        out_w.append(y[:3].copy())
        out_q.append(y[3:].copy())
        eval_idx += 1

    return {
        "times": np.asarray(out_t, dtype=np.float64),
        "omega_traj": np.asarray(out_w, dtype=np.float64),
        "quat_traj": np.asarray(out_q, dtype=np.float64),
        "accepted_steps": accepted_steps,
        "rejected_steps": rejected_steps,
        "initial_energy": T0,
        "final_energy": 0.5 * float(y[:3] @ (I_mat @ y[:3])),
        "energy_max_abs_drift": max_T_abs,
        "energy_max_rel_drift": max_T_abs / max(1e-15, abs(T0)),
        "initial_ang_mom_mag": L0_mag,
        "final_ang_mom_mag": float(np.linalg.norm(I_mat @ y[:3])),
        "ang_mom_mag_max_abs_drift": max_L_mag_abs,
        "ang_mom_mag_max_rel_drift": max_L_mag_abs / max(1e-15, L0_mag),
        "initial_inertial_ang_mom": L0_inertial.tolist(),
        "final_inertial_ang_mom": (quat_to_rot(y[3:]) @ (I_mat @ y[:3])).tolist(),
        "inertial_ang_mom_vec_max_abs_drift": max_L_inert_abs,
        "inertial_ang_mom_vec_max_rel_drift": max_L_inert_abs / max(1e-15, L0_mag),
        "max_raw_quat_norm_drift": max_raw_quat_drift,
    }


def _analyze_dzhanibekov(
    times: np.ndarray,
    omega_traj: np.ndarray,
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    is_torque_free: bool,
) -> dict[str, Any]:
    """Quantify principal-axis stability and Dzhanibekov intermediate-axis spin flips."""
    # Principal-axis projections: columns of eigvecs correspond to I1 <= I2 <= I3 (minor, intermediate, major)
    omega_p = omega_traj @ eigvecs  # shape (N, 3)
    w0_p = omega_p[0]
    w0_abs = np.abs(w0_p)
    dom_idx = int(np.argmax(w0_abs))
    axis_names = ["minor", "intermediate", "major"]
    dom_name = axis_names[dom_idx]

    I1, I2, I3 = float(eigvals[0]), float(eigvals[1]), float(eigvals[2])
    distinct_inertia = (I2 - I1 > 1e-9 * I3) and (I3 - I2 > 1e-9 * I3)

    comp = omega_p[:, dom_idx]
    c0 = float(comp[0])
    c_min = float(np.min(comp))
    c_max = float(np.max(comp))
    w_norms = np.linalg.norm(omega_p, axis=1)
    safe_norms = np.maximum(w_norms, 1e-15)
    cos_dev = np.clip(np.abs(comp) / safe_norms, -1.0, 1.0)
    dev_angles_rad = np.arccos(cos_dev)
    max_dev_rad = float(np.max(dev_angles_rad))

    # Count full sign flips of dominant spin component (with hysteresis threshold 0.5 * |c0|)
    thresh = 0.5 * abs(c0)
    flip_times: list[float] = []
    if thresh > 1e-12:
        current_sign = 1 if c0 >= 0.0 else -1
        for idx in range(1, len(comp)):
            val = float(comp[idx])
            if current_sign > 0 and val <= -thresh:
                # Find nearest zero-crossing time backward
                t_flip = float(times[idx])
                for j in range(idx, 0, -1):
                    if comp[j - 1] >= 0.0 and comp[j] < 0.0:
                        denom = float(comp[j - 1] - comp[j])
                        frac = float(comp[j - 1]) / denom if abs(denom) > 1e-15 else 0.0
                        t_flip = float(times[j - 1] + frac * (times[j] - times[j - 1]))
                        break
                flip_times.append(t_flip)
                current_sign = -1
            elif current_sign < 0 and val >= thresh:
                t_flip = float(times[idx])
                for j in range(idx, 0, -1):
                    if comp[j - 1] <= 0.0 and comp[j] > 0.0:
                        denom = float(comp[j] - comp[j - 1])
                        frac = float(-comp[j - 1]) / denom if abs(denom) > 1e-15 else 0.0
                        t_flip = float(times[j - 1] + frac * (times[j] - times[j - 1]))
                        break
                flip_times.append(t_flip)
                current_sign = 1

    # Linearized Euler stability eigenvalue squared: lambda^2 = -((Ik - Ii)(Ik - Ij)/(Ii Ij)) * w0^2
    others = [k for k in range(3) if k != dom_idx]
    Ik, Ii, Ij = float(eigvals[dom_idx]), float(eigvals[others[0]]), float(eigvals[others[1]])
    lam_sq = -((Ik - Ii) * (Ik - Ij) / (Ii * Ij)) * (c0 * c0)
    linearly_unstable = lam_sq > 1e-15
    growth_rate = math.sqrt(lam_sq) if linearly_unstable else 0.0
    osc_freq = math.sqrt(-lam_sq) if lam_sq < -1e-15 else 0.0

    if not distinct_inertia:
        classification = "degenerate_symmetric_or_spherical_top"
    elif dom_name == "intermediate":
        classification = (
            "unstable_intermediate_axis_flip"
            if len(flip_times) >= 1
            else "unstable_intermediate_axis_no_flip_in_window"
        )
    elif dom_name == "minor":
        classification = "stable_minor_axis"
    else:
        classification = "stable_major_axis"

    return {
        "principal_moments_sorted": [I1, I2, I3],
        "distinct_principal_moments": distinct_inertia,
        "dominant_axis_initial": dom_name,
        "dominant_axis_index": dom_idx,
        "spin_component_initial": c0,
        "spin_component_min": c_min,
        "spin_component_max": c_max,
        "sign_flips": len(flip_times),
        "flip_times": flip_times,
        "dzhanibekov_flip_detected": (dom_name == "intermediate") and (len(flip_times) >= 1),
        "max_transverse_deviation_rad": max_dev_rad,
        "max_transverse_deviation_deg": math.degrees(max_dev_rad),
        "linearized_eigenvalue_sq": lam_sq,
        "linearly_unstable": linearly_unstable,
        "instability_growth_rate_rad_s": growth_rate,
        "polhode_oscillation_freq_rad_s": osc_freq,
        "stability_classification": classification,
        "torque_free": is_torque_free,
    }


def solve_rigid_body_euler_dynamics(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "integrate")).lower().strip()
    if "inertia" not in params:
        return {"ok": False, "error": "rigid_body_euler_dynamics requires 'inertia' ([I1,I2,I3] or 3x3 SPD matrix)"}
    I_mat, I_inv, eigvals, eigvecs = _parse_inertia_tensor(params["inertia"])

    rtol = _as_finite_float(params.get("rtol", 1e-11), "rtol")
    atol = _as_finite_float(params.get("atol", 1e-13), "atol")
    if rtol <= 0.0 or atol <= 0.0:
        return {"ok": False, "error": "rtol and atol must be strictly positive"}
    max_steps = _as_strict_int(params.get("max_steps", 50_000), "max_steps")
    if max_steps < 10 or max_steps > _MAX_RK45_STEPS:
        return {"ok": False, "error": f"max_steps must be in [10, {_MAX_RK45_STEPS}]"}
    n_samples = _as_strict_int(params.get("n_samples", 401), "n_samples")
    if n_samples < 2 or n_samples > _MAX_TRAJECTORY_SAMPLES:
        return {"ok": False, "error": f"n_samples must be in [2, {_MAX_TRAJECTORY_SAMPLES}]"}

    if op in ("integrate", "simulate", "euler_rk45"):
        omega0 = _parse_vector(params.get("omega0", params.get("omega_init")), "omega0", expected_len=3)
        q0 = (
            quat_normalize(_parse_vector(params["q0"], "q0", expected_len=4))
            if params.get("q0") is not None
            else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        )
        if "t_span" in params:
            ts = _parse_vector(params["t_span"], "t_span", expected_len=2)
            t0, t1 = float(ts[0]), float(ts[1])
        else:
            t0 = _as_finite_float(params.get("t0", 0.0), "t0")
            t1 = _as_finite_float(params.get("t1", params.get("duration", 10.0)), "t1")

        torque_body = (
            _parse_vector(params["torque"], "torque", expected_len=3)
            if params.get("torque") is not None
            else np.zeros(3, dtype=np.float64)
        )
        torque_inertial = (
            _parse_vector(params["torque_inertial"], "torque_inertial", expected_len=3)
            if params.get("torque_inertial") is not None
            else None
        )
        viscous_damping = _as_finite_float(params.get("viscous_damping", 0.0), "viscous_damping")
        if viscous_damping < 0.0:
            return {"ok": False, "error": "viscous_damping must be >= 0"}

        is_torque_free = (
            float(np.linalg.norm(torque_body)) == 0.0
            and (torque_inertial is None or float(np.linalg.norm(torque_inertial)) == 0.0)
            and viscous_damping == 0.0
        )

        sim = _rk45_dormand_prince_rigid_body(
            I_mat=I_mat,
            I_inv=I_inv,
            omega0=omega0,
            q0=q0,
            t0=t0,
            t1=t1,
            torque_body=torque_body,
            torque_inertial=torque_inertial,
            viscous_damping=viscous_damping,
            rtol=rtol,
            atol=atol,
            n_samples=n_samples,
            max_steps=max_steps,
        )
        dzh = _analyze_dzhanibekov(sim["times"], sim["omega_traj"], eigvals, eigvecs, is_torque_free)
        include_traj = bool(params.get("include_trajectory", True))
        conservation_verified = (
            is_torque_free
            and sim["energy_max_rel_drift"] < 1e-8
            and sim["ang_mom_mag_max_rel_drift"] < 1e-8
            and sim["inertial_ang_mom_vec_max_rel_drift"] < 1e-8
        )

        out: dict[str, Any] = {
            "ok": True,
            "mode": "rigid_body_euler_dynamics",
            "op": "integrate",
            "inertia": I_mat.tolist(),
            "t_span": [t0, t1],
            "torque_free": is_torque_free,
            "accepted_steps": sim["accepted_steps"],
            "rejected_steps": sim["rejected_steps"],
            "omega_initial": omega0.tolist(),
            "omega_final": sim["omega_traj"][-1].tolist(),
            "q_initial": q0.tolist(),
            "q_final": sim["quat_traj"][-1].tolist(),
            "final_rotation_matrix": quat_to_rot(sim["quat_traj"][-1]).tolist(),
            "conservation": {
                "initial_energy": sim["initial_energy"],
                "final_energy": sim["final_energy"],
                "energy_max_abs_drift": sim["energy_max_abs_drift"],
                "energy_max_rel_drift": sim["energy_max_rel_drift"],
                "initial_ang_mom_mag": sim["initial_ang_mom_mag"],
                "final_ang_mom_mag": sim["final_ang_mom_mag"],
                "ang_mom_mag_max_abs_drift": sim["ang_mom_mag_max_abs_drift"],
                "ang_mom_mag_max_rel_drift": sim["ang_mom_mag_max_rel_drift"],
                "initial_inertial_ang_mom": sim["initial_inertial_ang_mom"],
                "final_inertial_ang_mom": sim["final_inertial_ang_mom"],
                "inertial_ang_mom_vec_max_abs_drift": sim["inertial_ang_mom_vec_max_abs_drift"],
                "inertial_ang_mom_vec_max_rel_drift": sim["inertial_ang_mom_vec_max_rel_drift"],
                "max_raw_quat_norm_drift": sim["max_raw_quat_norm_drift"],
                "conservation_verified": conservation_verified,
            },
            "dzhanibekov_analysis": dzh,
        }
        if include_traj:
            out["times"] = sim["times"].tolist()
            out["omega_trajectory"] = sim["omega_traj"].tolist()
            out["quaternion_trajectory"] = sim["quat_traj"].tolist()
        return out

    if op in ("dzhanibekov_comparison", "tennis_racket", "stability_comparison"):
        spin_rate = _as_finite_float(params.get("spin_rate", 10.0), "spin_rate")
        if abs(spin_rate) < 1e-9:
            return {"ok": False, "error": "spin_rate must be non-zero"}
        perturbation = _as_finite_float(params.get("perturbation", 0.05), "perturbation")
        duration = _as_finite_float(params.get("duration", 15.0), "duration")
        if duration <= 0.0:
            return {"ok": False, "error": "duration must be > 0"}

        q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        zero_tau = np.zeros(3, dtype=np.float64)
        axis_names = ["minor", "intermediate", "major"]
        results: dict[str, Any] = {}

        for idx, name in enumerate(axis_names):
            # Spin primarily about principal axis idx, with small transverse perturbation on other axes
            w_p0 = np.full(3, perturbation, dtype=np.float64)
            w_p0[idx] = spin_rate
            w_body0 = eigvecs @ w_p0
            sim = _rk45_dormand_prince_rigid_body(
                I_mat=I_mat,
                I_inv=I_inv,
                omega0=w_body0,
                q0=q0,
                t0=0.0,
                t1=duration,
                torque_body=zero_tau,
                torque_inertial=None,
                viscous_damping=0.0,
                rtol=rtol,
                atol=atol,
                n_samples=n_samples,
                max_steps=max_steps,
            )
            dzh = _analyze_dzhanibekov(sim["times"], sim["omega_traj"], eigvals, eigvecs, True)
            results[name] = {
                "principal_moment": float(eigvals[idx]),
                "omega_initial": w_body0.tolist(),
                "omega_final": sim["omega_traj"][-1].tolist(),
                "energy_max_rel_drift": sim["energy_max_rel_drift"],
                "ang_mom_mag_max_rel_drift": sim["ang_mom_mag_max_rel_drift"],
                "inertial_ang_mom_vec_max_rel_drift": sim["inertial_ang_mom_vec_max_rel_drift"],
                "conservation_verified": (
                    sim["energy_max_rel_drift"] < 1e-8
                    and sim["ang_mom_mag_max_rel_drift"] < 1e-8
                    and sim["inertial_ang_mom_vec_max_rel_drift"] < 1e-8
                ),
                **dzh,
            }

        tennis_racket_verified = (
            results["minor"]["sign_flips"] == 0
            and results["major"]["sign_flips"] == 0
            and results["intermediate"]["sign_flips"] >= 1
            and results["minor"]["conservation_verified"]
            and results["intermediate"]["conservation_verified"]
            and results["major"]["conservation_verified"]
        )
        return {
            "ok": True,
            "mode": "rigid_body_euler_dynamics",
            "op": "dzhanibekov_comparison",
            "principal_moments_sorted": eigvals.tolist(),
            "spin_rate": spin_rate,
            "perturbation": perturbation,
            "duration": duration,
            "axes": results,
            "tennis_racket_theorem_verified": tennis_racket_verified,
        }

    return {
        "ok": False,
        "error": f"Unknown rigid_body_euler_dynamics op '{op}'; use integrate or dzhanibekov_comparison",
    }


# ---------------------------------------------------------------------------
# Unified Dispatchers
# ---------------------------------------------------------------------------
def tool_robotics_kinematics_astrodynamics_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher returning guaranteed finite JSON-clean dictionaries."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "se3_quaternion_kinematics":
            return _to_json_safe(solve_se3_quaternion_kinematics(params))
        if m == "manipulator_dh_ik":
            return _to_json_safe(solve_manipulator_dh_ik(params))
        if m == "orbital_astrodynamics":
            return _to_json_safe(solve_orbital_astrodynamics(params))
        if m == "rigid_body_euler_dynamics":
            return _to_json_safe(solve_rigid_body_euler_dynamics(params))
        return {
            "ok": False,
            "error": (
                f"Unknown robotics_kinematics_astrodynamics_oracle mode '{mode}'; expected one of: "
                "se3_quaternion_kinematics, manipulator_dh_ik, orbital_astrodynamics, rigid_body_euler_dynamics"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_robotics_kinematics_astrodynamics_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "JSON arguments must decode to an object"}
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return {"ok": False, "error": "Arguments must be a dict or JSON string"}

        mode = str(payload.get("mode", "")).strip()
        if not mode:
            return {"ok": False, "error": "Missing required argument 'mode'"}

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return {"ok": False, "error": "'params' must be a JSON object"}
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_robotics_kinematics_astrodynamics_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
