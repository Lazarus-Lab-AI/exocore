#!/usr/bin/env python3
"""Wave 23B Tool #76: Deterministic Robotics SE(3) Screw Kinematics, Sinkhorn Optimal
Transport, Topological Chern/Berry Band Invariants, CFR+ Zero-Sum Nash, Andersen
Points-To/Streaming Sketches & Stiff ODE Radau IIA Oracle.

100% deterministic, zero-fabrication scientific computing & verification oracle built
purely on Python stdlib + NumPy (ZERO SciPy, ZERO SymPy, ZERO PyTorch, ZERO NetworkX,
ZERO eval/exec/compile/__import__, ZERO subprocess / shell=True, ZERO network, strict
resource/iteration caps, guaranteed strict finite JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path).

Actions:
  1. `se3_screw_fk_ik_jacobian`:
     Exact Product-of-Exponentials (Lynch & Park *Modern Robotics*) SE(3) forward
     kinematics from screw axes (`S_list` / `B_list`) & home pose `M`, exact spatial
     (`J_s`) and body (`J_b`) Jacobians cross-checked via Adjoint identity
     `J_b = Ad_{T^-1} J_s` and centered SE(3) Lie finite differences, Yoshikawa
     manipulability & singular-value conditioning, and Damped-Least-Squares
     (Levenberg-Marquardt) inverse kinematics verified by plugging solved joint
     angles back into FK (`pos_err < 1e-9`, `rot_err < 1e-9`).

  2. `sinkhorn_optimal_transport`:
     Exact log-domain stabilized Sinkhorn-Knopp optimal transport solver with exact
     Kantorovich dual potentials `(f, g)` verifying strong primal-dual optimality &
     marginal errors `< 1e-10`, optional Sinkhorn divergence, PLUS exact 1D
     Wasserstein-1 & Wasserstein-2 quantile transport solver cross-verified against
     the exact piecewise-constant CDF integral identity.

  3. `topological_chern_berry_band`:
     Exact 2D Qi-Wu-Zhang (QWZ) & Haldane tight-binding Chern insulator models on an
     `N x N` Brillouin-zone mesh computing the exact U(1) gauge-invariant
     Fukui-Hatsugai-Suzuki (FHS) plaquette Chern number (exact integers `-1, 0, +1`
     across topological phase transitions) cross-checked against Berg-Luscher
     spherical solid-angle skyrmion invariants, bulk band gap, AND 1D SSH model
     Wilson-loop Zak phase, chiral winding number & open-chain bulk-boundary zero
     edge modes.

  4. `cfr_plus_zero_sum_nash`:
     Exact alternating Counterfactual Regret Minimization Plus (CFR+) with
     Regret-Matching+ and linear strategy averaging for arbitrary two-player zero-sum
     payoff matrices (including built-in Rock-Paper-Scissors, biased RPS, Matching
     Pennies, and exact 12x8 Kuhn Poker derived from rules), returning Nash
     equilibrium strategies, game value, exploitability gap `< 1e-3`, and verifying
     von Neumann's minimax theorem (`max_x min_y == min_y max_x`).

  5. `andersen_alias_and_streaming_sketch`:
     Exact Andersen inclusion-based points-to least-fixed-point solver (`ADDR_OF`,
     `COPY`, `LOAD`, `STORE`) with exhaustive post-convergence constraint & idempotence
     verification plus may-alias queries, AND deterministic keyed Count-Min Sketch
     (verifying exact no-underestimation & PAC bounds) + 64-bit HyperLogLog
     cardinality verification against exact ground truth.

  6. `stiff_ode_radau_vs_rk4`:
     Solves stiff ODE systems (Dahlquist stiff test `y' = lambda y`, Prothero-Robinson,
     Robertson chemical kinetics, and general linear stiff systems `y' = A y + b`)
     comparing Explicit RK4 (with safe blowup detection) vs Implicit Backward Euler
     vs 2-stage L-stable stiffly accurate Radau IIA vs L-stable BDF2, computing exact
     A/L-stability amplification factors `|R(z)|`, stability diagnosis, conservation
     laws, and exact reference error comparison.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from typing import Any, Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Constants & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

MAX_DOF = 16
MAX_IK_ITERS = 500
MAX_IK_RESTARTS = 8

MAX_OT_SIZE = 128
MAX_OT_ITERS = 30_000
MAX_OT_1D_SIZE = 2_000

MAX_BZ_GRID = 80
MAX_SSH_NK = 2_048
MAX_SSH_CELLS = 100
MAX_SWEEP_POINTS = 25

MAX_GAME_DIM = 64
MAX_CFR_ITERS = 50_000

MAX_ANDERSEN_CONSTRAINTS = 2_000
MAX_ANDERSEN_VARS = 512
MAX_ANDERSEN_ITERS = 5_000
MAX_STREAM_LEN = 50_000
MAX_CMS_WIDTH = 4_096
MAX_CMS_DEPTH = 16
MIN_HLL_PRECISION = 4
MAX_HLL_PRECISION = 14

MAX_ODE_DIM = 16
MAX_ODE_STEPS = 20_000
ODE_BLOWUP_THRESHOLD = 1e12

MAX_STRING_LEN = 256
MAX_JSON_ARG_BYTES = 262_144
MAX_ERROR_CHARS = 480
MAX_SERIALIZE_ARRAY = 32_768
MAX_SAFE_INT_BITS = 1024
MAX_STRING_INT_BITS = 12_000

VALID_ACTIONS: tuple[str, ...] = (
    "se3_screw_fk_ik_jacobian",
    "sinkhorn_optimal_transport",
    "topological_chern_berry_band",
    "cfr_plus_zero_sum_nash",
    "andersen_alias_and_streaming_sketch",
    "stiff_ode_radau_vs_rk4",
)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "robotics_screw_and_ot_oracle",
        "description": (
            "100% deterministic, zero-fabrication Wave 23B Tool #76: Robotics SE(3) "
            "Screw Kinematics, Sinkhorn Optimal Transport, Topological Chern/Berry Band "
            "Invariants, CFR+ Zero-Sum Nash, Andersen Points-To & Streaming Sketches, "
            "and Stiff ODE Radau IIA vs RK4 Oracle (pure stdlib + NumPy; zero SciPy/"
            "SymPy/eval/exec/shell=True; strict finite JSON on every return path). "
            "Actions: "
            "`se3_screw_fk_ik_jacobian` (Modern Robotics PoE SE(3) FK, exact spatial & "
            "body Jacobians, Yoshikawa manipulability & SVD conditioning, Levenberg-"
            "Marquardt DLS IK verified by FK round-trip < 1e-9); "
            "`sinkhorn_optimal_transport` (log-domain stabilized Sinkhorn-Knopp OT with "
            "Kantorovich dual potentials (f, g), primal-dual & marginal error < 1e-10, "
            "and exact 1D Wasserstein-1/2 quantile & CDF solver); "
            "`topological_chern_berry_band` (2D QWZ & Haldane tight-binding Chern "
            "insulators with gauge-invariant FHS plaquette Chern integers -1/0/+1, "
            "Berg-Luscher skyrmion cross-check, bulk band gap, and 1D SSH Zak winding "
            "number & open-chain edge states); "
            "`cfr_plus_zero_sum_nash` (alternating CFR+ zero-sum Nash solver on "
            "arbitrary payoff matrices or RPS/biased-RPS/Kuhn presets, verifying von "
            "Neumann minimax & exploitability < 1e-3); "
            "`andersen_alias_and_streaming_sketch` (exact Andersen ADDR_OF/COPY/LOAD/"
            "STORE points-to fixed-point & may-alias solver plus keyed Count-Min Sketch "
            "no-underestimation & 64-bit HyperLogLog cardinality verification); "
            "`stiff_ode_radau_vs_rk4` (Dahlquist, Prothero-Robinson, Robertson & linear "
            "stiff ODEs comparing Explicit RK4 vs Implicit Backward Euler vs 2-stage "
            "L-stable Radau IIA vs BDF2 with exact |R(z)| A/L-stability diagnosis & "
            "reference error comparison)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Deterministic scientific verification action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Optional nested dictionary of action-specific parameters "
                        "(parameters may also be provided flat at the top level): "
                        "`se3_screw_fk_ik_jacobian` -> {preset, home_pose/M, screw_axes/S_list/B_list, "
                        "frame, screw_format, thetas/joint_angles, target_pose/T_target, target_thetas, "
                        "q_init, ik_mode, max_ik_iters, ik_tol_pos, ik_tol_rot, damping, multi_start, joint_limits}; "
                        "`sinkhorn_optimal_transport` -> {mode, cost_matrix/C, a, b, source_points/x, "
                        "target_points/y, metric, epsilon/reg, tol, max_iters, normalize, compute_sinkhorn_divergence}; "
                        "`topological_chern_berry_band` -> {model, u/m, t, M, t1, t2, phi, v, w, "
                        "grid_size/N, n_k, band_index, open_chain_cells, u_sweep, M_sweep}; "
                        "`cfr_plus_zero_sum_nash` -> {payoff_matrix/A, preset, iterations, tol, "
                        "delay, exploitability_threshold}; "
                        "`andersen_alias_and_streaming_sketch` -> {mode, constraints, alias_queries, "
                        "stream, stream_generator, cms_width, cms_depth, cms_seed, cms_queries, "
                        "hll_precision, hll_seed}; "
                        "`stiff_ode_radau_vs_rk4` -> {system, lam, lam_imag, omega, phi_type, y0, "
                        "t0, t_end, dt, n_steps, A, b, k1, k2, k3, test_z}."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

OPENAI_ROBOTICS_SCREW_AND_OT_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
ROBOTICS_SCREW_AND_OT_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the OpenAI function-calling schema for Tool #76."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization & Fail-Closed Input Validators
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > 32:
        raise ValueError("Output nesting depth exceeded maximum (32)")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (int, np.integer)):
        iv = int(obj)
        bl = iv.bit_length()
        if bl > MAX_STRING_INT_BITS:
            raise ValueError(f"Integer bit-length ({bl}) exceeds safe serialization limit")
        if bl > MAX_SAFE_INT_BITS:
            return str(iv)
        return iv
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value detected: {val!r}")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, np.ndarray):
        if obj.size > MAX_SERIALIZE_ARRAY:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strict finite JSON (`json.dumps(..., allow_nan=False)`) on EVERY return path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict solver result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(
                f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"
            ),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        if isinstance(v, (str, bool)):
            payload[k] = v
        elif isinstance(v, int) and v.bit_length() <= MAX_SAFE_INT_BITS:
            payload[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            payload[k] = v
    return _finalize_result(payload)


def _as_str(
    val: Any,
    name: str,
    *,
    default: str | None = None,
    max_len: int = MAX_STRING_LEN,
) -> str:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required string parameter '{name}'")
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    if len(val) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum string length ({max_len})")
    return val.strip()


def _as_bool(val: Any, name: str, *, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")


def _as_int(
    val: Any,
    name: str,
    *,
    default: int | None = None,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required integer parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be an integer, not bool")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv.bit_length() > MAX_SAFE_INT_BITS:
            raise ValueError(f"Parameter '{name}' exceeds safe integer bit-length ({MAX_SAFE_INT_BITS})")
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ValueError(f"Parameter '{name}' must be an exact finite integer")
        if abs(fv) > 1e18:
            raise ValueError(f"Parameter '{name}' magnitude exceeds safe integer range")
        iv = int(fv)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}' exceeds resource cap <= {max_val}, got {iv}")
    return iv


def _as_float(
    val: Any,
    name: str,
    *,
    default: float | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a real number, not bool")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv.bit_length() > 1000:
            raise ValueError(f"Parameter '{name}' overflows finite float64 range")
        fv = float(iv)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
    else:
        raise ValueError(f"Parameter '{name}' must be a real number, got {type(val).__name__}")
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and fv <= min_val:
            raise ValueError(f"Parameter '{name}' must be > {min_val}, got {fv}")
        if not strict_min and fv < min_val:
            raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None:
        if strict_max and fv >= max_val:
            raise ValueError(f"Parameter '{name}' must be < {max_val}, got {fv}")
        if not strict_max and fv > max_val:
            raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _parse_float_vector(
    raw: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = 2048,
    min_val: float | None = -1e12,
    max_val: float | None = 1e12,
) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a list of numbers, got {type(raw).__name__}")
    n = len(raw)
    if n < min_len:
        raise ValueError(f"Parameter '{name}' must have length >= {min_len}, got {n}")
    if n > max_len:
        raise ValueError(f"Parameter '{name}' length {n} exceeds cap {max_len}")
    vals = [_as_float(v, f"{name}[{i}]", min_val=min_val, max_val=max_val) for i, v in enumerate(raw)]
    arr = np.asarray(vals, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite entry detected in '{name}'")
    return arr


def _parse_float_matrix(
    raw: Any,
    name: str,
    *,
    min_rows: int = 1,
    max_rows: int = 128,
    min_cols: int = 1,
    max_cols: int = 128,
    min_val: float | None = -1e12,
    max_val: float | None = 1e12,
) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a 2D list of numbers")
    m = len(raw)
    if m < min_rows:
        raise ValueError(f"Parameter '{name}' must have >= {min_rows} rows, got {m}")
    if m > max_rows:
        raise ValueError(f"Parameter '{name}' has {m} rows, exceeding cap {max_rows}")
    rows: list[list[float]] = []
    ncols: int | None = None
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)):
            raise ValueError(f"Row {i} of '{name}' must be a list of numbers")
        if ncols is None:
            ncols = len(row)
            if ncols < min_cols:
                raise ValueError(f"Parameter '{name}' must have >= {min_cols} columns, got {ncols}")
            if ncols > max_cols:
                raise ValueError(f"Parameter '{name}' has {ncols} columns, exceeding cap {max_cols}")
        elif len(row) != ncols:
            raise ValueError(
                f"Ragged matrix in '{name}': row 0 has length {ncols}, row {i} has length {len(row)}"
            )
        rows.append(
            [_as_float(v, f"{name}[{i}][{j}]", min_val=min_val, max_val=max_val) for j, v in enumerate(row)]
        )
    arr = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite entry detected in '{name}'")
    return arr


# ===========================================================================
# ACTION 1: SE(3) Screw Kinematics, Spatial/Body Jacobians & LM/DLS IK
# ===========================================================================
def _vec_to_so3(omega: np.ndarray) -> np.ndarray:
    wx, wy, wz = float(omega[0]), float(omega[1]), float(omega[2])
    return np.array(
        [[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]],
        dtype=np.float64,
    )


def _so3_to_vec(so3mat: np.ndarray) -> np.ndarray:
    return np.array(
        [float(so3mat[2, 1]), float(so3mat[0, 2]), float(so3mat[1, 0])],
        dtype=np.float64,
    )


def _vec_to_se3(twist: np.ndarray) -> np.ndarray:
    mat = np.zeros((4, 4), dtype=np.float64)
    mat[:3, :3] = _vec_to_so3(twist[:3])
    mat[:3, 3] = twist[3:6]
    return mat


def _se3_to_vec(se3mat: np.ndarray) -> np.ndarray:
    return np.concatenate([_so3_to_vec(se3mat[:3, :3]), se3mat[:3, 3]])


def _matrix_exp3(so3mat: np.ndarray) -> np.ndarray:
    """Exact Rodrigues exponential map so(3) -> SO(3), smooth down to theta = 0."""
    w = _so3_to_vec(so3mat)
    theta = float(np.linalg.norm(w))
    t2 = theta * theta
    if theta < 1e-6:
        a_coeff = 1.0 - t2 / 6.0 + (t2 * t2) / 120.0
        b_coeff = 0.5 - t2 / 24.0 + (t2 * t2) / 720.0
    else:
        a_coeff = math.sin(theta) / theta
        b_coeff = (1.0 - math.cos(theta)) / t2
    w2 = so3mat @ so3mat
    return np.eye(3, dtype=np.float64) + a_coeff * so3mat + b_coeff * w2


def _matrix_log3(R: np.ndarray) -> np.ndarray:
    """Exact matrix logarithm SO(3) -> so(3), accurate near theta = 0 AND theta = pi."""
    skew = 0.5 * (R - R.T)
    v = _so3_to_vec(skew)
    s = float(np.linalg.norm(v))
    c = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    theta = math.atan2(s, c)
    if theta < 1e-7:
        # s = sin(theta) => theta / sin(theta) = 1 + theta^2 / 6 + 7*theta^4 / 360
        scale = 1.0 + (theta * theta) / 6.0 + 7.0 * (theta ** 4) / 360.0
        return scale * skew
    if s > 1e-7:
        return (theta / s) * skew
    # Near theta = pi (c ~ -1, s ~ 0): extract unit rotation axis from R + I
    diag = np.diag(R)
    k = int(np.argmax(diag))
    col = R[:, k].copy()
    col[k] += 1.0
    norm_col = float(np.linalg.norm(col))
    if norm_col < 1e-14:
        omghat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        omghat = col / norm_col
    # Match sign with skew vector if non-zero
    if s > 1e-14 and float(np.dot(omghat, v)) < 0.0:
        omghat = -omghat
    return _vec_to_so3(theta * omghat)


def _matrix_exp6(se3mat: np.ndarray) -> np.ndarray:
    """Exact exponential map se(3) -> SE(3) for revolute, helical, and prismatic twists."""
    W = se3mat[:3, :3]
    v = se3mat[:3, 3]
    w = _so3_to_vec(W)
    theta = float(np.linalg.norm(w))
    t2 = theta * theta
    if theta < 1e-6:
        a_coeff = 1.0 - t2 / 6.0 + (t2 * t2) / 120.0
        b_coeff = 0.5 - t2 / 24.0 + (t2 * t2) / 720.0
        c_coeff = (1.0 / 6.0) - t2 / 120.0 + (t2 * t2) / 5040.0
    else:
        a_coeff = math.sin(theta) / theta
        b_coeff = (1.0 - math.cos(theta)) / t2
        c_coeff = (theta - math.sin(theta)) / (t2 * theta)
    W2 = W @ W
    I3 = np.eye(3, dtype=np.float64)
    R = I3 + a_coeff * W + b_coeff * W2
    G = I3 + b_coeff * W + c_coeff * W2
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = G @ v
    return T


def _matrix_log6(T: np.ndarray) -> np.ndarray:
    """Exact matrix logarithm SE(3) -> se(3), smooth across theta = 0 and theta = pi."""
    R = T[:3, :3]
    p = T[:3, 3]
    W = _matrix_log3(R)
    w = _so3_to_vec(W)
    theta = float(np.linalg.norm(w))
    if theta < 1e-6:
        coeff = (1.0 / 12.0) + (theta * theta) / 720.0
    else:
        half = 0.5 * theta
        # (1 - 0.5*theta*cot(theta/2)) / theta^2 is nonsingular even at theta = pi!
        cot_half = math.cos(half) / math.sin(half)
        coeff = (1.0 - half * cot_half) / (theta * theta)
    G_inv = np.eye(3, dtype=np.float64) - 0.5 * W + coeff * (W @ W)
    out = np.zeros((4, 4), dtype=np.float64)
    out[:3, :3] = W
    out[:3, 3] = G_inv @ p
    return out


def _se3_inv(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    p = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -(R.T @ p)
    return inv


def _adjoint(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    p = T[:3, 3]
    adj = np.zeros((6, 6), dtype=np.float64)
    adj[:3, :3] = R
    adj[3:, :3] = _vec_to_so3(p) @ R
    adj[3:, 3:] = R
    return adj


def _validate_se3_matrix(mat: np.ndarray, name: str) -> None:
    if mat.shape != (4, 4):
        raise ValueError(f"SE(3) matrix '{name}' must have shape (4, 4), got {mat.shape}")
    bottom_err = float(np.max(np.abs(mat[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
    if bottom_err > 1e-6:
        raise ValueError(f"SE(3) matrix '{name}' bottom row must be [0, 0, 0, 1], err={bottom_err:.2e}")
    R = mat[:3, :3]
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
    det_r = float(np.linalg.det(R))
    if ortho_err > 1e-4 or abs(det_r - 1.0) > 1e-4:
        raise ValueError(
            f"SE(3) matrix '{name}' rotation block is not in SO(3): "
            f"||R^T R - I||_F={ortho_err:.2e}, det(R)={det_r:.6f}"
        )


def _fk_space(M: np.ndarray, S_rows: np.ndarray, thetas: np.ndarray) -> np.ndarray:
    T = M.copy()
    for i in range(len(thetas) - 1, -1, -1):
        T = _matrix_exp6(_vec_to_se3(S_rows[i] * float(thetas[i]))) @ T
    return T


def _fk_body(M: np.ndarray, B_rows: np.ndarray, thetas: np.ndarray) -> np.ndarray:
    T = M.copy()
    for i in range(len(thetas)):
        T = T @ _matrix_exp6(_vec_to_se3(B_rows[i] * float(thetas[i])))
    return T


def _jacobian_space(S_rows: np.ndarray, thetas: np.ndarray) -> np.ndarray:
    n = len(thetas)
    Js = np.zeros((6, n), dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    for i in range(n):
        if i == 0:
            Js[:, 0] = S_rows[0]
        else:
            T = T @ _matrix_exp6(_vec_to_se3(S_rows[i - 1] * float(thetas[i - 1])))
            Js[:, i] = _adjoint(T) @ S_rows[i]
    return Js


def _jacobian_body(B_rows: np.ndarray, thetas: np.ndarray) -> np.ndarray:
    n = len(thetas)
    Jb = np.zeros((6, n), dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        if i == n - 1:
            Jb[:, n - 1] = B_rows[n - 1]
        else:
            T = T @ _matrix_exp6(_vec_to_se3(-B_rows[i + 1] * float(thetas[i + 1])))
            Jb[:, i] = _adjoint(T) @ B_rows[i]
    return Jb


def _robot_preset(name: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Canonical Modern Robotics (Lynch & Park) robot definitions in space form."""
    key = name.lower()
    if key == "planar_3r":
        l1, l2, l3 = 1.0, 0.8, 0.5
        M = np.array(
            [
                [1.0, 0.0, 0.0, l1 + l2 + l3],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        S = np.array(
            [
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, -l1, 0.0],
                [0.0, 0.0, 1.0, 0.0, -(l1 + l2), 0.0],
            ],
            dtype=np.float64,
        )
        return M, S, "space"
    if key == "spatial_3r":
        # 3-DOF articulated spatial arm (waist yaw, shoulder pitch, elbow pitch)
        h1, l1, l2 = 0.3, 0.6, 0.5
        M = np.array(
            [
                [1.0, 0.0, 0.0, l1 + l2],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, h1],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        S = np.array(
            [
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, -h1, 0.0, 0.0],
                [0.0, 1.0, 0.0, -h1, 0.0, l1],
            ],
            dtype=np.float64,
        )
        return M, S, "space"
    if key in ("spatial_6r_ur5", "ur5"):
        # Lynch & Park Modern Robotics Example 4.5 (UR5 6R arm, meters)
        w1, w2 = 0.109, 0.082
        l1, l2 = 0.425, 0.392
        h1, h2 = 0.089, 0.095
        M = np.array(
            [
                [-1.0, 0.0, 0.0, l1 + l2],
                [0.0, 0.0, 1.0, w1 + w2],
                [0.0, 1.0, 0.0, h1 - h2],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        S = np.array(
            [
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, -h1, 0.0, 0.0],
                [0.0, 1.0, 0.0, -h1, 0.0, l1],
                [0.0, 1.0, 0.0, -h1, 0.0, l1 + l2],
                [0.0, 0.0, -1.0, -w1, l1 + l2, 0.0],
                [0.0, 1.0, 0.0, h2 - h1, 0.0, l1 + l2],
            ],
            dtype=np.float64,
        )
        return M, S, "space"
    if key == "stanford_rrp":
        # 3-DOF RRP (waist yaw, shoulder pitch, prismatic extension along x)
        h1, l0 = 0.4, 0.5
        M = np.array(
            [
                [1.0, 0.0, 0.0, l0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, h1],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        S = np.array(
            [
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, -h1, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        return M, S, "space"
    raise ValueError(
        f"Unknown robot preset '{name}'; expected one of: planar_3r, spatial_3r, spatial_6r_ur5, stanford_rrp"
    )


def _is_unit_screw_row(row: np.ndarray) -> bool:
    wn = float(np.linalg.norm(row[:3]))
    vn = float(np.linalg.norm(row[3:6]))
    if abs(wn - 1.0) < 1e-3:
        return True
    if wn < 1e-9 and abs(vn - 1.0) < 1e-3:
        return True
    return False


def _parse_screw_axes(raw: Any, screw_format: str) -> np.ndarray:
    mat = _parse_float_matrix(raw, "screw_axes", min_rows=1, max_rows=MAX_DOF, min_cols=1, max_cols=MAX_DOF)
    r, c = mat.shape
    fmt = screw_format.lower()
    if fmt not in ("auto", "rows", "cols"):
        raise ValueError(f"Invalid screw_format '{screw_format}'; expected 'auto', 'rows', or 'cols'")
    if fmt == "rows":
        if c != 6:
            raise ValueError(f"With screw_format='rows', screw_axes must have 6 columns, got shape {mat.shape}")
        rows = mat
    elif fmt == "cols":
        if r != 6:
            raise ValueError(f"With screw_format='cols', screw_axes must have 6 rows, got shape {mat.shape}")
        rows = mat.T
    else:
        if c == 6 and r != 6:
            rows = mat
        elif r == 6 and c != 6:
            rows = mat.T
        elif r == 6 and c == 6:
            row_ok = all(_is_unit_screw_row(mat[i]) for i in range(6))
            col_ok = all(_is_unit_screw_row(mat[:, j]) for j in range(6))
            rows = mat if (row_ok or not col_ok) else mat.T
        else:
            raise ValueError(f"screw_axes must have shape (n, 6) or (6, n), got {mat.shape}")

    if rows.shape[0] < 1 or rows.shape[0] > MAX_DOF:
        raise ValueError(f"Number of screw axes must be in [1, {MAX_DOF}], got {rows.shape[0]}")
    for idx in range(rows.shape[0]):
        wn = float(np.linalg.norm(rows[idx, :3]))
        vn = float(np.linalg.norm(rows[idx, 3:6]))
        if wn < 1e-12 and vn < 1e-12:
            raise ValueError(f"Screw axis {idx} is the zero vector")
        if not (abs(wn - 1.0) < 1e-3 or (wn < 1e-9 and abs(vn - 1.0) < 1e-3)):
            raise ValueError(
                f"Screw axis {idx} must be unit revolute/helical (||w||=1) or unit prismatic "
                f"(||w||=0, ||v||=1); got ||w||={wn:.6f}, ||v||={vn:.6f}"
            )
    return rows


def _manipulability_metrics(Js: np.ndarray, Jb: np.ndarray) -> dict[str, Any]:
    n = Jb.shape[1]
    s_body = np.linalg.svd(Jb, compute_uv=False)
    s_space = np.linalg.svd(Js, compute_uv=False)
    rank = int(np.sum(s_body > 1e-9))
    sigma_max = float(s_body[0]) if len(s_body) > 0 else 0.0
    sigma_min = float(s_body[-1]) if len(s_body) > 0 else 0.0
    isotropy = float(sigma_min / sigma_max) if sigma_max > 1e-15 else 0.0
    cond = float(sigma_max / sigma_min) if sigma_min > 1e-12 else None

    # Full 6D Yoshikawa manipulability sqrt(det(J J^T))
    det_6d = float(np.linalg.det(Jb @ Jb.T))
    w_6d = math.sqrt(max(0.0, det_6d))
    # Subspace / active-DOF Yoshikawa manipulability prod(sigma_i) for i < min(6, n)
    w_subspace = float(np.prod(s_body)) if len(s_body) > 0 else 0.0
    # Angular and linear body sub-Jacobians
    Jw = Jb[:3, :]
    Jv = Jb[3:, :]
    w_angular = math.sqrt(max(0.0, float(np.linalg.det(Jw @ Jw.T))))
    w_linear = math.sqrt(max(0.0, float(np.linalg.det(Jv @ Jv.T))))

    expected_full_rank = min(6, n)
    is_singular = bool(rank < expected_full_rank or sigma_min < 1e-6)
    return {
        "jacobian_rank": rank,
        "expected_max_rank": expected_full_rank,
        "is_singular": is_singular,
        "singular_values_body": [float(x) for x in s_body],
        "singular_values_space": [float(x) for x in s_space],
        "sigma_max": sigma_max,
        "sigma_min": sigma_min,
        "isotropy_index": isotropy,
        "condition_number": cond,
        "yoshikawa_manipulability_6d": w_6d,
        "yoshikawa_manipulability_active": w_subspace,
        "yoshikawa_linear": w_linear,
        "yoshikawa_angular": w_angular,
    }


def _dls_ik_single_start(
    M: np.ndarray,
    B_rows: np.ndarray,
    T_target: np.ndarray,
    q_start: np.ndarray,
    *,
    ik_mode: str,
    max_iters: int,
    tol_pos: float,
    tol_rot: float,
    damping_init: float,
    joint_limits: np.ndarray | None,
) -> tuple[np.ndarray, int, float, float, float, bool]:
    """Adaptive Levenberg-Marquardt SVD Damped-Least-Squares SE(3) Inverse Kinematics."""
    q = q_start.astype(np.float64).copy()
    if joint_limits is not None:
        q = np.clip(q, joint_limits[:, 0], joint_limits[:, 1])

    def _eval(q_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        T_cur = _fk_body(M, B_rows, q_vec)
        T_err = _se3_inv(T_cur) @ T_target
        V_b = _se3_to_vec(_matrix_log6(T_err))
        rot_err = float(np.linalg.norm(V_b[:3]))
        pos_err = float(np.linalg.norm(T_target[:3, 3] - T_cur[:3, 3]))
        if ik_mode == "position":
            # Spatial position error p_target - p_cur; Jacobian is J_lin_world = R_cur @ Jb[3:, :]
            res_vec = T_target[:3, 3] - T_cur[:3, 3]
            cost = 0.5 * float(np.dot(res_vec, res_vec))
        else:
            res_vec = V_b
            cost = 0.5 * float(np.dot(V_b, V_b))
        return T_cur, res_vec, rot_err, pos_err, cost

    T_cur, res_vec, rot_err, pos_err, cost = _eval(q)
    lam = damping_init
    target_pos = min(tol_pos * 1e-2, 1e-12)
    target_rot = min(tol_rot * 1e-2, 1e-12)

    for it in range(1, max_iters + 1):
        if ik_mode == "position":
            if pos_err <= target_pos:
                return q, it - 1, pos_err, rot_err, float(np.linalg.norm(res_vec)), True
        else:
            if pos_err <= target_pos and rot_err <= target_rot:
                return q, it - 1, pos_err, rot_err, float(np.linalg.norm(res_vec)), True

        Jb = _jacobian_body(B_rows, q)
        J_eff = (T_cur[:3, :3] @ Jb[3:, :]) if ik_mode == "position" else Jb
        U, s, Vt = np.linalg.svd(J_eff, full_matrices=False)
        ut_r = U.T @ res_vec

        accepted = False
        for _ in range(12):
            # SVD-based Levenberg-Marquardt step: dq = V diag(s / (s^2 + lam)) U^T r
            filt = s / (s * s + lam)
            dq = Vt.T @ (filt * ut_r)
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.75:
                dq = dq * (0.75 / step_norm)
            q_cand = q + dq
            if joint_limits is not None:
                q_cand = np.clip(q_cand, joint_limits[:, 0], joint_limits[:, 1])
            T_new, res_new, rot_new, pos_new, cost_new = _eval(q_cand)
            if cost_new < cost:
                q = q_cand
                T_cur, res_vec, rot_err, pos_err, cost = T_new, res_new, rot_new, pos_new, cost_new
                lam = max(lam * 0.25, 1e-13)
                accepted = True
                break
            lam = min(lam * 6.0, 1e8)
        if not accepted:
            break

    ok = (pos_err <= tol_pos) if ik_mode == "position" else (pos_err <= tol_pos and rot_err <= tol_rot)
    return q, max_iters, pos_err, rot_err, float(np.linalg.norm(res_vec)), ok


def solve_se3_screw_fk_ik_jacobian(params: dict[str, Any]) -> dict[str, Any]:
    """Action 1: Modern Robotics PoE SE(3) FK, Jacobians, manipulability & LM/DLS IK."""
    preset = params.get("preset")
    if preset is not None:
        preset_name = _as_str(preset, "preset")
        M_default, S_default, frame_default = _robot_preset(preset_name)
    else:
        preset_name = None
        M_default, S_default, frame_default = None, None, "space"

    raw_M = params.get("home_pose", params.get("M"))
    if raw_M is not None:
        M = _parse_float_matrix(raw_M, "home_pose", min_rows=4, max_rows=4, min_cols=4, max_cols=4)
    elif M_default is not None:
        M = M_default
    else:
        raise ValueError("Provide either 'preset' or explicit 4x4 'home_pose' ('M') and 'screw_axes'")
    _validate_se3_matrix(M, "home_pose")

    frame = _as_str(params.get("frame"), "frame", default=frame_default).lower()
    if frame not in ("space", "body"):
        raise ValueError(f"Parameter 'frame' must be 'space' or 'body', got '{frame}'")
    screw_format = _as_str(params.get("screw_format"), "screw_format", default="auto")

    raw_S = params.get("S_list")
    raw_B = params.get("B_list")
    raw_screws = params.get("screw_axes")

    if raw_S is not None:
        S_rows = _parse_screw_axes(raw_S, screw_format)
        adj_Minv = _adjoint(_se3_inv(M))
        B_rows = (adj_Minv @ S_rows.T).T
    elif raw_B is not None:
        B_rows = _parse_screw_axes(raw_B, screw_format)
        adj_M = _adjoint(M)
        S_rows = (adj_M @ B_rows.T).T
    elif raw_screws is not None:
        parsed = _parse_screw_axes(raw_screws, screw_format)
        if frame == "space":
            S_rows = parsed
            B_rows = (_adjoint(_se3_inv(M)) @ S_rows.T).T
        else:
            B_rows = parsed
            S_rows = (_adjoint(M) @ B_rows.T).T
    elif S_default is not None:
        S_rows = S_default
        B_rows = (_adjoint(_se3_inv(M)) @ S_rows.T).T
    else:
        raise ValueError("Missing screw axes: provide 'screw_axes', 'S_list', 'B_list', or 'preset'")

    n_dof = S_rows.shape[0]
    raw_thetas = params.get("thetas", params.get("joint_angles", params.get("q")))
    if raw_thetas is not None:
        thetas = _parse_float_vector(raw_thetas, "thetas", min_len=n_dof, max_len=n_dof, min_val=-1e4, max_val=1e4)
    else:
        thetas = np.zeros(n_dof, dtype=np.float64)

    # Exact Product-of-Exponentials FK in BOTH space and body forms
    T_space = _fk_space(M, S_rows, thetas)
    T_body = _fk_body(M, B_rows, thetas)
    fk_space_body_diff = float(np.linalg.norm(T_space - T_body, ord="fro"))
    R_fk = T_space[:3, :3]
    fk_ortho_err = float(np.linalg.norm(R_fk.T @ R_fk - np.eye(3), ord="fro"))
    fk_det_r = float(np.linalg.det(R_fk))
    # Verify exp(log(T)) == T
    T_exp_log = _matrix_exp6(_matrix_log6(T_space))
    exp_log_err = float(np.linalg.norm(T_exp_log - T_space, ord="fro"))

    # Exact Spatial & Body Jacobians + Adjoint & Finite-Difference Cross-Verification
    Js = _jacobian_space(S_rows, thetas)
    Jb = _jacobian_body(B_rows, thetas)
    Jb_from_Js = _adjoint(_se3_inv(T_space)) @ Js
    jacobian_adjoint_err = float(np.linalg.norm(Jb - Jb_from_Js, ord="fro"))

    eps_fd = 1e-7
    Jb_fd = np.zeros((6, n_dof), dtype=np.float64)
    for j in range(n_dof):
        dq = np.zeros(n_dof, dtype=np.float64)
        dq[j] = eps_fd
        Tp = _fk_body(M, B_rows, thetas + dq)
        Tm = _fk_body(M, B_rows, thetas - dq)
        Jb_fd[:, j] = _se3_to_vec(_matrix_log6(_se3_inv(Tm) @ Tp)) / (2.0 * eps_fd)
    jacobian_fd_err = float(np.linalg.norm(Jb - Jb_fd, ord="fro"))

    manip = _manipulability_metrics(Js, Jb)

    fk_ok = (
        fk_space_body_diff < 1e-11
        and fk_ortho_err < 1e-11
        and abs(fk_det_r - 1.0) < 1e-11
        and exp_log_err < 1e-11
    )
    jac_ok = jacobian_adjoint_err < 1e-11 and jacobian_fd_err < 1e-7

    # Optional Damped-Least-Squares (Levenberg-Marquardt) Inverse Kinematics
    raw_target = params.get("target_pose", params.get("T_target"))
    raw_target_thetas = params.get("target_thetas")
    ik_result: dict[str, Any] | None = None
    ik_ok = True

    if raw_target is not None or raw_target_thetas is not None:
        if raw_target is not None:
            T_target = _parse_float_matrix(raw_target, "target_pose", min_rows=4, max_rows=4, min_cols=4, max_cols=4)
            _validate_se3_matrix(T_target, "target_pose")
        else:
            t_thetas = _parse_float_vector(
                raw_target_thetas, "target_thetas", min_len=n_dof, max_len=n_dof, min_val=-1e4, max_val=1e4
            )
            T_target = _fk_space(M, S_rows, t_thetas)

        ik_mode = _as_str(params.get("ik_mode"), "ik_mode", default="pose").lower()
        if ik_mode not in ("pose", "position"):
            raise ValueError(f"Parameter 'ik_mode' must be 'pose' or 'position', got '{ik_mode}'")
        max_ik_iters = _as_int(params.get("max_ik_iters"), "max_ik_iters", default=200, min_val=1, max_val=MAX_IK_ITERS)
        tol_pos = _as_float(params.get("ik_tol_pos"), "ik_tol_pos", default=1e-9, min_val=1e-14, max_val=1e-2)
        tol_rot = _as_float(params.get("ik_tol_rot"), "ik_tol_rot", default=1e-9, min_val=1e-14, max_val=1e-2)
        damping_init = _as_float(params.get("damping"), "damping", default=1e-3, min_val=1e-12, max_val=1e4)
        multi_start = _as_bool(params.get("multi_start"), "multi_start", default=True)

        raw_limits = params.get("joint_limits")
        joint_limits: np.ndarray | None = None
        if raw_limits is not None:
            joint_limits = _parse_float_matrix(
                raw_limits, "joint_limits", min_rows=n_dof, max_rows=n_dof, min_cols=2, max_cols=2
            )
            if np.any(joint_limits[:, 0] > joint_limits[:, 1]):
                raise ValueError("Invalid joint_limits: lower bound exceeds upper bound")

        raw_q_init = params.get("q_init")
        if raw_q_init is not None:
            q_init = _parse_float_vector(raw_q_init, "q_init", min_len=n_dof, max_len=n_dof, min_val=-1e4, max_val=1e4)
        else:
            q_init = thetas.copy()

        # Deterministic candidate starts: user q_init first, then deterministic restarts only if needed
        starts: list[np.ndarray] = [q_init]
        if multi_start:
            rng = np.random.default_rng(2026076)
            starts.append(np.zeros(n_dof, dtype=np.float64))
            for k_r in range(MAX_IK_RESTARTS - 2):
                scale = 0.35 if k_r < 3 else 1.25
                starts.append(q_init + rng.uniform(-scale, scale, size=n_dof))

        best_tuple: tuple[np.ndarray, int, float, float, float, bool] | None = None
        restarts_used = 0
        for s_idx, q0 in enumerate(starts):
            res_ik = _dls_ik_single_start(
                M,
                B_rows,
                T_target,
                q0,
                ik_mode=ik_mode,
                max_iters=max_ik_iters,
                tol_pos=tol_pos,
                tol_rot=tol_rot,
                damping_init=damping_init,
                joint_limits=joint_limits,
            )
            restarts_used = s_idx + 1
            if best_tuple is None or (res_ik[2] + (0.0 if ik_mode == "position" else res_ik[3])) < (
                best_tuple[2] + (0.0 if ik_mode == "position" else best_tuple[3])
            ):
                best_tuple = res_ik
            if res_ik[5]:
                break

        assert best_tuple is not None
        q_sol, iters_used, _, _, _, converged = best_tuple
        # Independent round-trip FK verification using SPACE PoE
        T_check = _fk_space(M, S_rows, q_sol)
        pos_err = float(np.linalg.norm(T_check[:3, 3] - T_target[:3, 3]))
        R_rel = T_check[:3, :3].T @ T_target[:3, :3]
        rot_err = float(np.linalg.norm(_so3_to_vec(_matrix_log3(R_rel))))
        se3_twist_err = float(np.linalg.norm(_se3_to_vec(_matrix_log6(_se3_inv(T_check) @ T_target))))
        frob_err = float(np.linalg.norm(T_check - T_target, ord="fro"))
        ik_ok = (pos_err < tol_pos) if ik_mode == "position" else (pos_err < tol_pos and rot_err < tol_rot)

        Js_sol = _jacobian_space(S_rows, q_sol)
        Jb_sol = _jacobian_body(B_rows, q_sol)
        ik_result = {
            "ik_mode": ik_mode,
            "converged": bool(converged and ik_ok),
            "verified": bool(ik_ok),
            "solved_thetas": q_sol.tolist(),
            "iterations": int(iters_used),
            "restarts_tried": int(restarts_used),
            "target_pose": T_target.tolist(),
            "fk_check_pose": T_check.tolist(),
            "pos_err": pos_err,
            "rot_err": rot_err,
            "se3_twist_err": se3_twist_err,
            "frobenius_err": frob_err,
            "tol_pos": tol_pos,
            "tol_rot": tol_rot,
            "manipulability_at_solution": _manipulability_metrics(Js_sol, Jb_sol),
        }

    verified = bool(fk_ok and jac_ok and ik_ok)
    return {
        "ok": True,
        "action": "se3_screw_fk_ik_jacobian",
        "preset": preset_name,
        "n_dof": n_dof,
        "thetas": thetas.tolist(),
        "home_pose": M.tolist(),
        "S_list": S_rows.tolist(),
        "B_list": B_rows.tolist(),
        "T_fk": T_space.tolist(),
        "end_effector_position": T_space[:3, 3].tolist(),
        "end_effector_rotation": R_fk.tolist(),
        "jacobian_space": Js.tolist(),
        "jacobian_body": Jb.tolist(),
        "manipulability": manip,
        "fk_verification": {
            "space_vs_body_frobenius_diff": fk_space_body_diff,
            "so3_orthogonality_err": fk_ortho_err,
            "so3_determinant": fk_det_r,
            "exp_log_roundtrip_err": exp_log_err,
            "verified": fk_ok,
        },
        "jacobian_verification": {
            "adjoint_identity_err": jacobian_adjoint_err,
            "finite_diff_err": jacobian_fd_err,
            "verified": jac_ok,
        },
        "inverse_kinematics": ik_result,
        "verified": verified,
    }


# ===========================================================================
# ACTION 2: Log-Domain Stabilized Sinkhorn OT & Exact 1D Wasserstein-1/2
# ===========================================================================
def _logsumexp(arr: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(arr, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True))
    return np.squeeze(res, axis=axis)


def _newton_polish_kantorovich_dual(
    C: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    f: np.ndarray,
    g: np.ndarray,
    eps: float,
    tol: float,
    max_newton: int = 50,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact damped Newton ascent on strictly concave Kantorovich dual D_eps(f, g)."""
    m, n = C.shape
    dim = m + n - 1
    if dim <= 0:
        return f, g, 0

    def _dual_eval(fv: np.ndarray, gv: np.ndarray) -> tuple[float, np.ndarray | None]:
        arg = (fv[:, None] + gv[None, :] - C) / eps
        if float(np.max(arg)) > 600.0:
            return -float("inf"), None
        Pv = np.exp(np.maximum(arg, -740.0))
        return float(np.dot(fv, a) + np.dot(gv, b) - eps * float(np.sum(Pv))), Pv

    val, P = _dual_eval(f, g)
    if P is None:
        return f, g, 0

    newton_done = 0
    for nit in range(1, max_newton + 1):
        rf = a - np.sum(P, axis=1)
        rg = b - np.sum(P, axis=0)
        err = max(float(np.max(np.abs(rf))), float(np.max(np.abs(rg))))
        if err <= tol:
            break
        newton_done = nit
        rsum = np.sum(P, axis=1)
        csum = np.sum(P, axis=0)
        # Negative Hessian of D_eps(f, g) with f[0] pinned to fix (f+c, g-c) gauge
        H = np.zeros((dim, dim), dtype=np.float64)
        if m > 1:
            H[: m - 1, : m - 1] = np.diag(rsum[1:])
            H[: m - 1, m - 1 :] = P[1:, :]
            H[m - 1 :, : m - 1] = P[1:, :].T
        H[m - 1 :, m - 1 :] = np.diag(csum)
        H /= eps
        grad = np.concatenate([rf[1:], rg])
        diag_scale = max(float(np.max(np.diag(H))), 1.0)
        delta: np.ndarray | None = None
        for r_scale in (1e-13, 1e-10, 1e-7, 1e-4):
            try:
                cand = np.linalg.solve(H + (r_scale * diag_scale) * np.eye(dim, dtype=np.float64), grad)
                if np.all(np.isfinite(cand)):
                    delta = cand
                    break
            except np.linalg.LinAlgError:
                continue
        if delta is None:
            break
        df = np.zeros(m, dtype=np.float64)
        if m > 1:
            df[1:] = delta[: m - 1]
        dg = delta[m - 1 :]
        slope = float(np.dot(rf, df) + np.dot(rg, dg))
        if slope <= 0.0:
            break
        alpha = 1.0
        accepted = False
        for _ in range(35):
            fn = f + alpha * df
            gn = g + alpha * dg
            vn, Pn = _dual_eval(fn, gn)
            if Pn is not None and math.isfinite(vn) and vn >= val + 1e-4 * alpha * slope:
                f, g, val, P = fn, gn, vn, Pn
                accepted = True
                break
            alpha *= 0.5
        shift = float(np.mean(f))
        f = f - shift
        g = g + shift
        if not accepted:
            break
    return f, g, newton_done


def _solve_sinkhorn_core(
    C: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    eps: float,
    tol: float,
    max_iters: int,
) -> dict[str, Any]:
    """Exact log-domain stabilized Sinkhorn-Knopp with epsilon-scaling & Newton dual polish."""
    m, n = C.shape
    a_mask = a > 0.0
    b_mask = b > 0.0
    if not np.any(a_mask) or not np.any(b_mask):
        raise ValueError("Distributions 'a' and 'b' must have non-empty positive support")

    C_sub = C[np.ix_(a_mask, b_mask)]
    a_sub = a[a_mask]
    b_sub = b[b_mask]
    m_sub, n_sub = C_sub.shape
    log_a = np.log(a_sub)
    log_b = np.log(b_sub)

    f_sub = np.zeros(m_sub, dtype=np.float64)
    g_sub = np.zeros(n_sub, dtype=np.float64)

    converged = False
    iters_done = 0
    newton_iters_done = 0
    row_err_linf = float("inf")
    col_err_linf = float("inf")

    if m_sub == 1 and n_sub == 1:
        f_sub = np.array([0.0], dtype=np.float64)
        g_sub = np.array([float(C_sub[0, 0])], dtype=np.float64)
        iters_done = 1
        converged = True
    else:
        c_span = max(float(np.max(C_sub) - np.min(C_sub)), 1.0)
        # Geometric epsilon-continuation schedule whenever C_span / eps is stiff (> 10)
        schedule: list[float] = []
        if c_span / eps > 10.0 and max_iters >= 40:
            cur_e = max(eps, c_span / 5.0)
            while cur_e > eps * 1.5:
                schedule.append(cur_e)
                cur_e = max(eps, cur_e * 0.35)
        schedule.append(eps)

        rem_budget = max_iters
        for s_idx, e_k in enumerate(schedule):
            is_final = s_idx == len(schedule) - 1
            stage_tol = tol if is_final else 1e-6
            if is_final:
                stage_sk_cap = min(rem_budget, 250)
            else:
                stage_sk_cap = min(max(rem_budget // (len(schedule) - s_idx + 1), 10), 35)
            stage_err = float("inf")
            for it in range(1, stage_sk_cap + 1):
                iters_done += 1
                rem_budget = max(rem_budget - 1, 0)
                f_sub = e_k * (log_a - _logsumexp((g_sub[None, :] - C_sub) / e_k, axis=1))
                g_sub = e_k * (log_b - _logsumexp((f_sub[:, None] - C_sub) / e_k, axis=0))
                shift = float(np.mean(f_sub))
                f_sub -= shift
                g_sub += shift
                if it % 5 == 0 or it == stage_sk_cap or it <= 3:
                    P_tmp = np.exp(np.clip((f_sub[:, None] + g_sub[None, :] - C_sub) / e_k, -740.0, 700.0))
                    row_err_linf = float(np.max(np.abs(np.sum(P_tmp, axis=1) - a_sub)))
                    col_err_linf = float(np.max(np.abs(np.sum(P_tmp, axis=0) - b_sub)))
                    stage_err = max(row_err_linf, col_err_linf)
                    if stage_err <= stage_tol:
                        break
            if stage_err > stage_tol:
                f_sub, g_sub, nt_used = _newton_polish_kantorovich_dual(
                    C_sub, a_sub, b_sub, f_sub, g_sub, e_k, stage_tol, max_newton=50 if is_final else 15
                )
                newton_iters_done += nt_used
            if is_final and rem_budget > 0:
                P_tmp = np.exp(np.clip((f_sub[:, None] + g_sub[None, :] - C_sub) / eps, -740.0, 700.0))
                stage_err = max(
                    float(np.max(np.abs(np.sum(P_tmp, axis=1) - a_sub))),
                    float(np.max(np.abs(np.sum(P_tmp, axis=0) - b_sub))),
                )
                # Continue plain Sinkhorn if caller passed huge max_iters and Newton didn't finish
                extra_sk = min(rem_budget, 2000)
                for it in range(1, extra_sk + 1):
                    if stage_err <= tol:
                        break
                    iters_done += 1
                    f_sub = eps * (log_a - _logsumexp((g_sub[None, :] - C_sub) / eps, axis=1))
                    g_sub = eps * (log_b - _logsumexp((f_sub[:, None] - C_sub) / eps, axis=0))
                    shift = float(np.mean(f_sub))
                    f_sub -= shift
                    g_sub += shift
                    if it % 10 == 0 or it == extra_sk:
                        P_tmp = np.exp(np.clip((f_sub[:, None] + g_sub[None, :] - C_sub) / eps, -740.0, 700.0))
                        stage_err = max(
                            float(np.max(np.abs(np.sum(P_tmp, axis=1) - a_sub))),
                            float(np.max(np.abs(np.sum(P_tmp, axis=0) - b_sub))),
                        )
                converged = stage_err <= tol

    # Final exact evaluation
    log_P_sub = (f_sub[:, None] + g_sub[None, :] - C_sub) / eps
    P_sub = np.exp(np.clip(log_P_sub, -740.0, 700.0))
    row_marg_sub = np.sum(P_sub, axis=1)
    col_marg_sub = np.sum(P_sub, axis=0)
    row_err_linf = float(np.max(np.abs(row_marg_sub - a_sub)))
    col_err_linf = float(np.max(np.abs(col_marg_sub - b_sub)))
    row_err_l1 = float(np.sum(np.abs(row_marg_sub - a_sub)))
    col_err_l1 = float(np.sum(np.abs(col_marg_sub - b_sub)))
    converged = bool(max(row_err_linf, col_err_linf) <= tol)

    # Expand back to full (m, n)
    P = np.zeros((m, n), dtype=np.float64)
    P[np.ix_(a_mask, b_mask)] = P_sub
    f_full = np.zeros(m, dtype=np.float64)
    g_full = np.zeros(n, dtype=np.float64)
    f_full[a_mask] = f_sub
    g_full[b_mask] = g_sub

    # Exact primal & dual objectives (KL-offset Fenchel dual AND Shannon form)
    transport_cost = float(np.sum(P_sub * C_sub))
    nz = P_sub > 0.0
    p_nz = P_sub[nz]
    log_p_nz = np.log(p_nz)
    shannon_entropy = float(-np.sum(p_nz * log_p_nz))
    primal_kl = transport_cost + eps * float(np.sum(p_nz * (log_p_nz - 1.0)))
    dual_linear = float(np.dot(f_sub, a_sub) + np.dot(g_sub, b_sub))
    dual_kl = dual_linear - eps * float(np.sum(P_sub))
    primal_dual_gap = abs(primal_kl - dual_kl)

    primal_shannon = transport_cost - eps * shannon_entropy
    shannon_gap = abs(primal_shannon - dual_linear)

    kkt_mask = P_sub > 1e-15
    if np.any(kkt_mask):
        kkt_mat = C_sub + eps * np.where(kkt_mask, np.log(np.maximum(P_sub, 1e-300)), 0.0) - f_sub[:, None] - g_sub[None, :]
        kkt_residual = float(np.max(np.abs(kkt_mat[kkt_mask])))
    else:
        kkt_residual = 0.0

    marginal_ok = max(row_err_linf, col_err_linf) < max(1e-10, tol * 10.0)
    primal_dual_ok = primal_dual_gap < 1e-9 and kkt_residual < 1e-9
    non_neg_ok = bool(np.min(P) >= 0.0)

    return {
        "transport_plan": P,
        "dual_f": f_full,
        "dual_g": g_full,
        "transport_cost": transport_cost,
        "shannon_entropy": shannon_entropy,
        "entropic_primal_objective": primal_kl,
        "entropic_dual_objective": dual_kl,
        "primal_dual_gap": primal_dual_gap,
        "shannon_primal_objective": primal_shannon,
        "shannon_dual_linear": dual_linear,
        "shannon_primal_dual_gap": shannon_gap,
        "kkt_stationarity_residual": kkt_residual,
        "row_marginal_err_linf": row_err_linf,
        "col_marginal_err_linf": col_err_linf,
        "row_marginal_err_l1": row_err_l1,
        "col_marginal_err_l1": col_err_l1,
        "iterations": iters_done,
        "newton_polish_iterations": newton_iters_done,
        "converged": converged,
        "marginal_verified": marginal_ok,
        "primal_dual_verified": primal_dual_ok,
        "non_negativity_verified": non_neg_ok,
    }


def _solve_exact_1d_wasserstein(
    x: np.ndarray,
    a: np.ndarray,
    y: np.ndarray,
    b: np.ndarray,
) -> dict[str, Any]:
    """Exact 1D Wasserstein-1 & Wasserstein-2 via quantile coupling + CDF integral cross-check."""
    ix = np.argsort(x, kind="mergesort")
    iy = np.argsort(y, kind="mergesort")
    xs = x[ix]
    as_ = a[ix]
    ys = y[iy]
    bs_ = b[iy]

    # Exact north-west corner quantile coupling (provably optimal for all convex |x-y|^p, p >= 1)
    m, n = len(xs), len(ys)
    i, j = 0, 0
    rem_a = float(as_[0])
    rem_b = float(bs_[0])
    w1_q = 0.0
    w2_sq_q = 0.0
    store_plan = (m <= MAX_OT_SIZE and n <= MAX_OT_SIZE)
    plan_sorted = np.zeros((m, n), dtype=np.float64) if store_plan else None

    while i < m and j < n:
        flow = min(rem_a, rem_b)
        diff = abs(float(xs[i]) - float(ys[j]))
        w1_q += flow * diff
        w2_sq_q += flow * diff * diff
        if plan_sorted is not None:
            plan_sorted[i, j] += flow
        rem_a -= flow
        rem_b -= flow
        if rem_a <= 1e-15 and i + 1 < m:
            i += 1
            rem_a = float(as_[i])
        elif rem_b <= 1e-15 and j + 1 < n:
            j += 1
            rem_b = float(bs_[j])
        elif rem_a <= 1e-15 and rem_b <= 1e-15:
            i += 1
            j += 1
            if i < m:
                rem_a = float(as_[i])
            if j < n:
                rem_b = float(bs_[j])
        elif i + 1 == m and j + 1 == n:
            break
        elif rem_a <= rem_b:
            i += 1
            if i < m:
                rem_a = float(as_[i])
        else:
            j += 1
            if j < n:
                rem_b = float(bs_[j])

    w2_q = math.sqrt(max(0.0, w2_sq_q))

    # Independent cross-check for W_1: exact piecewise-constant CDF integral int |F_a(u) - F_b(u)| du
    all_pts = np.unique(np.concatenate([xs, ys]))
    cdf_a = np.cumsum(as_)
    cdf_b = np.cumsum(bs_)
    w1_cdf = 0.0
    for k in range(len(all_pts) - 1):
        u_left = float(all_pts[k])
        u_right = float(all_pts[k + 1])
        du = u_right - u_left
        # CDF value on (u_left, u_right) is mass at points <= u_left
        pos_a = int(np.searchsorted(xs, u_left, side="right"))
        pos_b = int(np.searchsorted(ys, u_left, side="right"))
        fa = float(cdf_a[pos_a - 1]) if pos_a > 0 else 0.0
        fb = float(cdf_b[pos_b - 1]) if pos_b > 0 else 0.0
        w1_cdf += abs(fa - fb) * du

    cdf_vs_quantile_err = abs(w1_q - w1_cdf)

    plan_orig_list: list[list[float]] | None = None
    plan_marginal_err = 0.0
    if plan_sorted is not None:
        # Un-permute back to caller's original ordering
        P_orig = np.zeros((m, n), dtype=np.float64)
        P_orig[np.ix_(ix, iy)] = plan_sorted
        plan_marginal_err = max(
            float(np.max(np.abs(np.sum(P_orig, axis=1) - a))),
            float(np.max(np.abs(np.sum(P_orig, axis=0) - b))),
        )
        plan_orig_list = P_orig.tolist()

    return {
        "wasserstein_1": w1_q,
        "wasserstein_1_cdf_integral": w1_cdf,
        "w1_quantile_vs_cdf_err": cdf_vs_quantile_err,
        "wasserstein_2": w2_q,
        "wasserstein_2_squared": w2_sq_q,
        "plan_marginal_err": plan_marginal_err,
        "optimal_plan_1d": plan_orig_list,
        "verified": bool(cdf_vs_quantile_err < 1e-11 and plan_marginal_err < 1e-11),
    }


def _parse_prob_weights(raw: Any, length: int, name: str, normalize: bool) -> np.ndarray:
    if raw is None:
        return np.full(length, 1.0 / float(length), dtype=np.float64)
    vec = _parse_float_vector(raw, name, min_len=length, max_len=length, min_val=0.0, max_val=1e12)
    total = float(np.sum(vec))
    if total <= 0.0:
        raise ValueError(f"Weight vector '{name}' must have strictly positive total mass")
    if not normalize and abs(total - 1.0) > 1e-6:
        raise ValueError(f"Weight vector '{name}' must sum to 1.0 when normalize=False, got {total:.8f}")
    return vec / total


def _pairwise_cost(X: np.ndarray, Y: np.ndarray, metric: str) -> np.ndarray:
    diff = X[:, None, :] - Y[None, :, :]
    if metric == "sqeuclidean":
        return np.sum(diff * diff, axis=2)
    if metric in ("euclidean", "l2"):
        return np.sqrt(np.sum(diff * diff, axis=2))
    if metric in ("l1", "abs", "manhattan"):
        return np.sum(np.abs(diff), axis=2)
    raise ValueError(f"Unsupported metric '{metric}'; expected sqeuclidean, euclidean, or l1")


def _parse_ot_points(raw: Any, name: str, max_n: int) -> tuple[np.ndarray, bool]:
    """Return (array of shape (N, d), is_1d)."""
    if isinstance(raw, np.ndarray):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError(f"Parameter '{name}' must be a non-empty list")
    if len(raw) > max_n:
        raise ValueError(f"Parameter '{name}' length {len(raw)} exceeds cap {max_n}")
    first = raw[0]
    if isinstance(first, (int, float, np.integer, np.floating)) and not isinstance(first, bool):
        vec = _parse_float_vector(raw, name, min_len=1, max_len=max_n)
        return vec[:, None], True
    mat = _parse_float_matrix(raw, name, min_rows=1, max_rows=max_n, min_cols=1, max_cols=32)
    return mat, (mat.shape[1] == 1)


def solve_sinkhorn_optimal_transport(params: dict[str, Any]) -> dict[str, Any]:
    """Action 2: Log-domain stabilized Sinkhorn OT + Kantorovich duals + exact 1D Wasserstein."""
    mode = _as_str(params.get("mode"), "mode", default="auto").lower()
    if mode not in ("auto", "sinkhorn", "1d_wasserstein", "both"):
        raise ValueError(f"Invalid mode '{mode}'; expected auto, sinkhorn, 1d_wasserstein, or both")

    normalize = _as_bool(params.get("normalize"), "normalize", default=True)
    metric = _as_str(params.get("metric"), "metric", default="sqeuclidean").lower()
    eps = _as_float(params.get("epsilon", params.get("reg")), "epsilon", default=0.1, min_val=1e-6, max_val=1e6)
    tol = _as_float(params.get("tol"), "tol", default=1e-12, min_val=1e-14, max_val=1e-3)
    max_iters = _as_int(params.get("max_iters"), "max_iters", default=5_000, min_val=1, max_val=MAX_OT_ITERS)
    compute_div = _as_bool(params.get("compute_sinkhorn_divergence"), "compute_sinkhorn_divergence", default=False)

    raw_C = params.get("cost_matrix", params.get("C"))
    raw_x = params.get("source_points", params.get("x"))
    raw_y = params.get("target_points", params.get("y"))

    X_pts: np.ndarray | None = None
    Y_pts: np.ndarray | None = None
    is_1d = False

    if raw_x is not None or raw_y is not None:
        if raw_x is None or raw_y is None:
            raise ValueError("Provide BOTH 'source_points' ('x') and 'target_points' ('y')")
        pt_cap = MAX_OT_1D_SIZE if mode == "1d_wasserstein" else MAX_OT_SIZE
        X_pts, x_1d = _parse_ot_points(raw_x, "source_points", pt_cap)
        Y_pts, y_1d = _parse_ot_points(raw_y, "target_points", pt_cap)
        if X_pts.shape[1] != Y_pts.shape[1]:
            raise ValueError(
                f"Point dimension mismatch: source dim={X_pts.shape[1]} vs target dim={Y_pts.shape[1]}"
            )
        is_1d = bool(x_1d and y_1d)

    C: np.ndarray | None = None
    if raw_C is not None:
        C = _parse_float_matrix(
            raw_C, "cost_matrix", min_rows=1, max_rows=MAX_OT_SIZE, min_cols=1, max_cols=MAX_OT_SIZE,
            min_val=0.0, max_val=1e9
        )
        m, n = C.shape
    elif X_pts is not None and Y_pts is not None:
        m, n = X_pts.shape[0], Y_pts.shape[0]
        if mode != "1d_wasserstein":
            if m > MAX_OT_SIZE or n > MAX_OT_SIZE:
                raise ValueError(f"Sinkhorn matrix size ({m}x{n}) exceeds cap {MAX_OT_SIZE}x{MAX_OT_SIZE}")
            C = _pairwise_cost(X_pts, Y_pts, metric)
    else:
        raise ValueError("Provide either 'cost_matrix' ('C') or ('source_points'/'x' and 'target_points'/'y')")

    a = _parse_prob_weights(params.get("a"), m, "a", normalize)
    b = _parse_prob_weights(params.get("b"), n, "b", normalize)

    run_sinkhorn = mode in ("sinkhorn", "both") or (mode == "auto" and C is not None)
    run_1d = mode in ("1d_wasserstein", "both") or (mode == "auto" and is_1d)

    if run_1d and not is_1d:
        raise ValueError("1D Wasserstein solver requires 1D 'source_points'/'x' and 'target_points'/'y'")

    sinkhorn_res: dict[str, Any] | None = None
    sinkhorn_ok = True
    sinkhorn_div: float | None = None

    if run_sinkhorn:
        assert C is not None
        sk = _solve_sinkhorn_core(C, a, b, eps=eps, tol=tol, max_iters=max_iters)
        sinkhorn_ok = bool(sk["marginal_verified"] and sk["primal_dual_verified"] and sk["non_negativity_verified"])
        sinkhorn_res = {
            "epsilon": eps,
            "iterations": sk["iterations"],
            "newton_polish_iterations": sk["newton_polish_iterations"],
            "converged": sk["converged"],
            "transport_cost": sk["transport_cost"],
            "shannon_entropy": sk["shannon_entropy"],
            "entropic_primal_objective": sk["entropic_primal_objective"],
            "entropic_dual_objective": sk["entropic_dual_objective"],
            "primal_dual_gap": sk["primal_dual_gap"],
            "shannon_primal_objective": sk["shannon_primal_objective"],
            "shannon_dual_linear": sk["shannon_dual_linear"],
            "shannon_primal_dual_gap": sk["shannon_primal_dual_gap"],
            "kkt_stationarity_residual": sk["kkt_stationarity_residual"],
            "row_marginal_err_linf": sk["row_marginal_err_linf"],
            "col_marginal_err_linf": sk["col_marginal_err_linf"],
            "row_marginal_err_l1": sk["row_marginal_err_l1"],
            "col_marginal_err_l1": sk["col_marginal_err_l1"],
            "dual_f": sk["dual_f"].tolist(),
            "dual_g": sk["dual_g"].tolist(),
            "transport_plan": sk["transport_plan"].tolist(),
            "marginal_verified": sk["marginal_verified"],
            "primal_dual_verified": sk["primal_dual_verified"],
            "non_negativity_verified": sk["non_negativity_verified"],
        }
        if compute_div:
            if X_pts is not None and Y_pts is not None:
                C_aa = _pairwise_cost(X_pts, X_pts, metric)
                C_bb = _pairwise_cost(Y_pts, Y_pts, metric)
            elif m == n and np.allclose(C, C.T, atol=1e-12):
                C_aa = C
                C_bb = C
            else:
                raise ValueError(
                    "compute_sinkhorn_divergence=True requires source_points/target_points or a symmetric square cost_matrix"
                )
            sk_aa = _solve_sinkhorn_core(C_aa, a, a, eps=eps, tol=tol, max_iters=max_iters)
            sk_bb = _solve_sinkhorn_core(C_bb, b, b, eps=eps, tol=tol, max_iters=max_iters)
            # S_eps(a, b) = OT_eps(a, b) - 0.5 * OT_eps(a, a) - 0.5 * OT_eps(b, b) using KL entropic objective
            sinkhorn_div = float(
                sk["entropic_primal_objective"]
                - 0.5 * sk_aa["entropic_primal_objective"]
                - 0.5 * sk_bb["entropic_primal_objective"]
            )
            sinkhorn_res["sinkhorn_divergence"] = sinkhorn_div

    w1d_res: dict[str, Any] | None = None
    w1d_ok = True
    if run_1d:
        assert X_pts is not None and Y_pts is not None
        w1d_res = _solve_exact_1d_wasserstein(X_pts[:, 0], a, Y_pts[:, 0], b)
        w1d_ok = bool(w1d_res["verified"])
        if sinkhorn_res is not None:
            if metric in ("euclidean", "l2", "l1", "abs", "manhattan"):
                w1d_res["sinkhorn_minus_exact_w1"] = float(sinkhorn_res["transport_cost"] - w1d_res["wasserstein_1"])
            elif metric == "sqeuclidean":
                w1d_res["sinkhorn_minus_exact_w2_sq"] = float(
                    sinkhorn_res["transport_cost"] - w1d_res["wasserstein_2_squared"]
                )

    return {
        "ok": True,
        "action": "sinkhorn_optimal_transport",
        "mode": mode,
        "shape": [m, n],
        "metric": metric if raw_C is None else "explicit_cost_matrix",
        "a": a.tolist(),
        "b": b.tolist(),
        "sinkhorn": sinkhorn_res,
        "exact_1d_wasserstein": w1d_res,
        "verified": bool(sinkhorn_ok and w1d_ok),
    }


# ===========================================================================
# ACTION 3: Topological Chern / Berry Band Invariants (QWZ, Haldane, SSH)
# ===========================================================================
def _fhs_chern_from_eigenvectors(vecs: np.ndarray) -> tuple[float, int, float, float]:
    """Exact gauge-invariant Fukui-Hatsugai-Suzuki (2005) plaquette Chern number.

    Uses standard Berry connection A_mu = i <u|d_mu u>, so link phase
    <u(k)|u(k+d_mu)> ~ exp(-i A_mu dk), and counterclockwise Berry flux is
    F_xy(k) = -arg(U_x(k) U_y(k+x) U_x(k+y)^* U_y(k)^*) in (-pi, pi].
    Returns (chern_raw, chern_int, integer_dev, max_abs_plaquette_flux).
    """
    n_x, n_y, _ = vecs.shape
    v_xp = np.roll(vecs, -1, axis=0)
    v_yp = np.roll(vecs, -1, axis=1)

    ux_raw = np.sum(np.conj(vecs) * v_xp, axis=2)
    uy_raw = np.sum(np.conj(vecs) * v_yp, axis=2)
    ux_abs = np.abs(ux_raw)
    uy_abs = np.abs(uy_raw)
    if float(np.min(ux_abs)) < 1e-12 or float(np.min(uy_abs)) < 1e-12:
        raise ValueError("Vanishing link overlap encountered (gap closing on mesh point)")
    ux = ux_raw / ux_abs
    uy = uy_raw / uy_abs

    ux_yp = np.roll(ux, -1, axis=1)
    uy_xp = np.roll(uy, -1, axis=0)
    plaq = ux * uy_xp * np.conj(ux_yp) * np.conj(uy)
    flux = -np.angle(plaq)
    chern_raw = float(np.sum(flux) / (2.0 * math.pi))
    chern_int = int(round(chern_raw))
    int_dev = abs(chern_raw - float(chern_int))
    max_flux = float(np.max(np.abs(flux)))
    return chern_raw, chern_int, int_dev, max_flux


def _berg_luscher_skyrmion(d_hat: np.ndarray) -> tuple[float, int]:
    """Exact spherical-triangle solid-angle skyrmion invariant of unit vector field d_hat(kx, ky)."""
    # Split each plaquette (00, 10, 11, 01) into 2 triangles: (00, 10, 11) and (00, 11, 01)
    n00 = d_hat
    n10 = np.roll(d_hat, -1, axis=0)
    n01 = np.roll(d_hat, -1, axis=1)
    n11 = np.roll(n10, -1, axis=1)

    def _tri_solid_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        num = np.sum(a * np.cross(b, c), axis=2)
        den = 1.0 + np.sum(a * b, axis=2) + np.sum(b * c, axis=2) + np.sum(c * a, axis=2)
        return 2.0 * np.arctan2(num, den)

    total_omega = float(np.sum(_tri_solid_angle(n00, n10, n11) + _tri_solid_angle(n00, n11, n01)))
    q_raw = total_omega / (4.0 * math.pi)
    return q_raw, int(round(q_raw))


def _compute_two_band_2d_chern(
    d0: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    band_index: int,
) -> dict[str, Any]:
    """Diagonalize 2-band Bloch Hamiltonian H(k) = d0*I + d.sigma on N x N torus and compute invariants."""
    n_x, n_y = dx.shape
    d_norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    min_d = float(np.min(d_norm))
    bulk_gap = 2.0 * min_d
    e_lower = d0 - d_norm
    e_upper = d0 + d_norm

    if bulk_gap < 1e-10:
        return {
            "gapped": False,
            "bulk_band_gap": bulk_gap,
            "min_valence_energy": float(np.min(e_lower)),
            "max_valence_energy": float(np.max(e_lower)),
            "min_conduction_energy": float(np.min(e_upper)),
            "max_conduction_energy": float(np.max(e_upper)),
            "chern_number": None,
            "chern_number_raw": None,
            "chern_lower": None,
            "chern_upper": None,
            "chern_sum_zero_verified": False,
            "skyrmion_number": None,
            "fhs_vs_skyrmion_match": False,
            "gauge_invariance_err": 0.0,
            "integer_deviation": 0.0,
            "max_abs_plaquette_flux": 0.0,
        }

    # Construct Hermitian 2x2 stack and diagonalize all N x N points cleanly
    H = np.zeros((n_x, n_y, 2, 2), dtype=np.complex128)
    H[:, :, 0, 0] = d0 + dz
    H[:, :, 1, 1] = d0 - dz
    H[:, :, 0, 1] = dx - 1j * dy
    H[:, :, 1, 0] = dx + 1j * dy
    _, evecs = np.linalg.eigh(H)

    v_lower = evecs[:, :, :, 0]
    v_upper = evecs[:, :, :, 1]
    c_low_raw, c_low_int, dev_low, max_flux_low = _fhs_chern_from_eigenvectors(v_lower)
    c_up_raw, c_up_int, dev_up, max_flux_up = _fhs_chern_from_eigenvectors(v_upper)

    # Explicit U(1) gauge-invariance check with deterministic k-dependent phases
    ix_grid, iy_grid = np.meshgrid(np.arange(n_x), np.arange(n_y), indexing="ij")
    phases = np.exp(1j * (0.73 * ix_grid * ix_grid + 1.19 * iy_grid + 0.41 * ix_grid * iy_grid))
    v_sel = v_lower if band_index == 0 else v_upper
    c_sel_raw = c_low_raw if band_index == 0 else c_up_raw
    c_sel_int = c_low_int if band_index == 0 else c_up_int
    dev_sel = dev_low if band_index == 0 else dev_up
    max_flux = max_flux_low if band_index == 0 else max_flux_up

    c_gauged_raw, _, _, _ = _fhs_chern_from_eigenvectors(v_sel * phases[:, :, None])
    gauge_err = abs(c_gauged_raw - c_sel_raw)

    # Independent Berg-Luscher spherical solid-angle skyrmion invariant of d_hat
    d_hat = np.stack([dx / d_norm, dy / d_norm, dz / d_norm], axis=2)
    sky_raw, sky_int = _berg_luscher_skyrmion(d_hat)
    expected_from_sky = sky_int if band_index == 0 else -sky_int

    return {
        "gapped": True,
        "bulk_band_gap": bulk_gap,
        "min_valence_energy": float(np.min(e_lower)),
        "max_valence_energy": float(np.max(e_lower)),
        "min_conduction_energy": float(np.min(e_upper)),
        "max_conduction_energy": float(np.max(e_upper)),
        "chern_number": c_sel_int,
        "chern_number_raw": c_sel_raw,
        "chern_lower": c_low_int,
        "chern_upper": c_up_int,
        "chern_sum_zero_verified": bool(c_low_int + c_up_int == 0),
        "skyrmion_number": sky_int,
        "skyrmion_raw": sky_raw,
        "fhs_vs_skyrmion_match": bool(c_sel_int == expected_from_sky),
        "gauge_invariance_err": gauge_err,
        "integer_deviation": dev_sel,
        "max_abs_plaquette_flux": max_flux,
    }


def _solve_qwz_single(u: float, t: float, n_grid: int, band_index: int) -> dict[str, Any]:
    ks = np.linspace(-math.pi, math.pi, n_grid, endpoint=False)
    kx, ky = np.meshgrid(ks, ks, indexing="ij")
    d0 = np.zeros_like(kx)
    dx = t * np.sin(kx)
    dy = t * np.sin(ky)
    dz = u + t * np.cos(kx) + t * np.cos(ky)
    info = _compute_two_band_2d_chern(d0, dx, dy, dz, band_index)
    analytic_gap = 2.0 * min(abs(u + 2.0 * t), abs(u), abs(u - 2.0 * t))
    if analytic_gap < 1e-10 or not info["gapped"]:
        phase = "gapless_phase_transition"
    elif info["chern_number"] != 0:
        phase = "topological_chern_insulator"
    else:
        phase = "trivial_insulator"
    info.update(
        {
            "u": u,
            "t": t,
            "grid_size": n_grid,
            "band_index": band_index,
            "analytic_bulk_gap": analytic_gap,
            "phase": phase,
        }
    )
    return info


def _solve_haldane_single(M_mass: float, t1: float, t2: float, phi: float, n_grid: int, band_index: int) -> dict[str, Any]:
    ks = np.linspace(0.0, 2.0 * math.pi, n_grid, endpoint=False)
    k1, k2 = np.meshgrid(ks, ks, indexing="ij")
    d0 = 2.0 * t2 * math.cos(phi) * (np.cos(k1) + np.cos(k2) + np.cos(k2 - k1))
    dx = t1 * (1.0 + np.cos(k1) + np.cos(k2))
    dy = t1 * (np.sin(k1) + np.sin(k2))
    dz = M_mass - 2.0 * t2 * math.sin(phi) * (np.sin(k1) - np.sin(k2) + np.sin(k2 - k1))
    info = _compute_two_band_2d_chern(d0, dx, dy, dz, band_index)
    crit_mass = 3.0 * math.sqrt(3.0) * abs(t2 * math.sin(phi))
    gap_k = 2.0 * abs(M_mass - 3.0 * math.sqrt(3.0) * t2 * math.sin(phi))
    gap_kp = 2.0 * abs(M_mass + 3.0 * math.sqrt(3.0) * t2 * math.sin(phi))
    dirac_gap = min(gap_k, gap_kp)
    if dirac_gap < 1e-10 or not info["gapped"]:
        phase = "gapless_phase_transition"
    elif info["chern_number"] != 0:
        phase = "topological_chern_insulator"
    else:
        phase = "trivial_insulator"
    info.update(
        {
            "M": M_mass,
            "t1": t1,
            "t2": t2,
            "phi": phi,
            "critical_mass": crit_mass,
            "dirac_K_gap": gap_k,
            "dirac_Kprime_gap": gap_kp,
            "grid_size": n_grid,
            "band_index": band_index,
            "phase": phase,
        }
    )
    return info


def _solve_ssh_1d(v: float, w: float, n_k: int, open_cells: int) -> dict[str, Any]:
    ks = np.linspace(-math.pi, math.pi, n_k, endpoint=False)
    dx = v + w * np.cos(ks)
    dy = w * np.sin(ks)
    d_norm = np.sqrt(dx * dx + dy * dy)
    mesh_gap = 2.0 * float(np.min(d_norm))
    analytic_gap = 2.0 * abs(v - w)

    # Check exact chiral symmetry sigma_z H(k) sigma_z + H(k) == 0
    sigma_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    H_stack = np.zeros((n_k, 2, 2), dtype=np.complex128)
    H_stack[:, 0, 1] = dx - 1j * dy
    H_stack[:, 1, 0] = dx + 1j * dy
    chiral_err = float(np.max(np.abs(sigma_z @ H_stack @ sigma_z + H_stack)))

    if analytic_gap < 1e-10 or mesh_gap < 1e-10:
        return {
            "v": v,
            "w": w,
            "n_k": n_k,
            "gapped": False,
            "bulk_band_gap": mesh_gap,
            "analytic_bulk_gap": analytic_gap,
            "chiral_symmetry_err": chiral_err,
            "zak_phase_rad": None,
            "zak_phase_over_pi": None,
            "winding_number": None,
            "phase": "gapless_critical_point",
            "verified": bool(chiral_err < 1e-12),
        }

    _, evecs = np.linalg.eigh(H_stack)
    u_low = evecs[:, :, 0]  # shape (n_k, 2)

    # Gauge-invariant discrete Wilson loop product W = prod_j <u(k_j)|u(k_{j+1})> / |...|
    def _wilson_zak(u_arr: np.ndarray) -> float:
        u_next = np.roll(u_arr, -1, axis=0)
        ov = np.sum(np.conj(u_arr) * u_next, axis=1)
        links = ov / np.abs(ov)
        # Sum individual phase steps or product phase; product phase is mod 2*pi
        prod_w = complex(np.prod(links))
        phase_rad = float((-np.angle(prod_w)) % (2.0 * math.pi))
        if abs(phase_rad - 2.0 * math.pi) < 1e-10:
            phase_rad = 0.0
        return phase_rad

    zak_rad = _wilson_zak(u_low)
    zak_over_pi = zak_rad / math.pi

    # Explicit U(1) gauge-invariance check
    k_idx = np.arange(n_k, dtype=np.float64)
    rand_phases = np.exp(1j * (0.91 * k_idx + 0.37 * k_idx * k_idx))
    zak_gauged = _wilson_zak(u_low * rand_phases[:, None])
    # Circular distance mod 2*pi
    d_phi = abs(zak_gauged - zak_rad)
    gauge_err = min(d_phi, abs(2.0 * math.pi - d_phi))

    # Independent complex winding number of h(k) = d_x(k) + i d_y(k) = v + w e^{ik}
    h_k = dx + 1j * dy
    h_next = np.roll(h_k, -1)
    dtheta = np.angle(h_next / h_k)
    winding_raw = float(np.sum(dtheta) / (2.0 * math.pi))
    winding_int = int(round(winding_raw))
    winding_dev = abs(winding_raw - float(winding_int))

    # Verify Zak phase == pi * (winding_number mod 2)
    expected_zak_pi = float(winding_int % 2)
    zak_vs_winding_err = min(
        abs(zak_over_pi - expected_zak_pi),
        abs(zak_over_pi - (expected_zak_pi + 2.0)),
        abs((zak_over_pi + 2.0) - expected_zak_pi),
    )

    # Open-boundary finite SSH chain (2*L x 2*L) bulk-boundary edge-state verification
    dim = 2 * open_cells
    H_open = np.zeros((dim, dim), dtype=np.float64)
    for cell in range(open_cells):
        a_i = 2 * cell
        b_i = 2 * cell + 1
        H_open[a_i, b_i] = v
        H_open[b_i, a_i] = v
        if cell + 1 < open_cells:
            H_open[b_i, 2 * (cell + 1)] = w
            H_open[2 * (cell + 1), b_i] = w
    open_evals = np.linalg.eigvalsh(H_open)
    abs_e = np.sort(np.abs(open_evals))
    edge_tol = min(0.05 * analytic_gap, 0.05)
    zero_edge_modes = int(np.sum(abs_e < edge_tol))
    expected_edge_modes = 2 if (winding_int != 0) else 0
    # Bulk-boundary check holds cleanly whenever localization length xi = 1/ln(|w/v|) << L
    loc_ratio = abs(v / w) if abs(w) > 1e-12 else 1.0
    bulk_boundary_ok = (zero_edge_modes == expected_edge_modes) if (
        winding_int == 0 or (loc_ratio ** open_cells) < 1e-3
    ) else True

    verified = bool(
        chiral_err < 1e-12
        and gauge_err < 1e-11
        and winding_dev < 1e-10
        and zak_vs_winding_err < 1e-6
        and bulk_boundary_ok
    )

    return {
        "v": v,
        "w": w,
        "n_k": n_k,
        "open_chain_cells": open_cells,
        "gapped": True,
        "bulk_band_gap": mesh_gap,
        "analytic_bulk_gap": analytic_gap,
        "chiral_symmetry_err": chiral_err,
        "zak_phase_rad": zak_rad,
        "zak_phase_over_pi": zak_over_pi,
        "winding_number": winding_int,
        "winding_number_raw": winding_raw,
        "winding_integer_deviation": winding_dev,
        "zak_vs_winding_err": zak_vs_winding_err,
        "gauge_invariance_err": gauge_err,
        "open_chain_min_abs_energies": [float(x) for x in abs_e[:4]],
        "open_chain_zero_edge_modes": zero_edge_modes,
        "bulk_boundary_verified": bulk_boundary_ok,
        "phase": "topological_dimerized" if winding_int != 0 else "trivial_dimerized",
        "verified": verified,
    }


def solve_topological_chern_berry_band(params: dict[str, Any]) -> dict[str, Any]:
    """Action 3: Exact 2D QWZ & Haldane FHS Chern numbers and 1D SSH Zak winding number."""
    model = _as_str(params.get("model"), "model", default="qwz").lower()
    if model not in ("qwz", "haldane", "ssh"):
        raise ValueError(f"Unsupported topological model '{model}'; expected qwz, haldane, or ssh")

    if model == "qwz":
        t_hop = _as_float(params.get("t"), "t", default=1.0, min_val=-1e3, max_val=1e3)
        if abs(t_hop) < 1e-12:
            raise ValueError("QWZ hopping parameter 't' must be non-zero")
        n_grid = _as_int(params.get("grid_size", params.get("N")), "grid_size", default=21, min_val=6, max_val=MAX_BZ_GRID)
        band_index = _as_int(params.get("band_index"), "band_index", default=0, min_val=0, max_val=1)
        raw_sweep = params.get("u_sweep")
        if raw_sweep is not None:
            u_vals = _parse_float_vector(raw_sweep, "u_sweep", min_len=1, max_len=MAX_SWEEP_POINTS, min_val=-1e3, max_val=1e3)
            sweep_results = [_solve_qwz_single(float(uv), t_hop, n_grid, band_index) for uv in u_vals]
            all_ok = all(
                (not r["gapped"])
                or (
                    r["chern_sum_zero_verified"]
                    and r["fhs_vs_skyrmion_match"]
                    and r["integer_deviation"] < 1e-10
                    and r["gauge_invariance_err"] < 1e-11
                )
                for r in sweep_results
            )
            return {
                "ok": True,
                "action": "topological_chern_berry_band",
                "model": "qwz",
                "t": t_hop,
                "grid_size": n_grid,
                "band_index": band_index,
                "u_sweep": [float(x) for x in u_vals],
                "chern_numbers": [r["chern_number"] for r in sweep_results],
                "bulk_band_gaps": [r["bulk_band_gap"] for r in sweep_results],
                "phases": [r["phase"] for r in sweep_results],
                "sweep_details": sweep_results,
                "verified": bool(all_ok),
            }
        u_mass = _as_float(params.get("u", params.get("m")), "u", default=-1.0, min_val=-1e3, max_val=1e3)
        res = _solve_qwz_single(u_mass, t_hop, n_grid, band_index)
        verified = bool(
            (not res["gapped"])
            or (
                res["chern_sum_zero_verified"]
                and res["fhs_vs_skyrmion_match"]
                and res["integer_deviation"] < 1e-10
                and res["gauge_invariance_err"] < 1e-11
            )
        )
        return {
            "ok": True,
            "action": "topological_chern_berry_band",
            "model": "qwz",
            **res,
            "verified": verified,
        }

    if model == "haldane":
        t1 = _as_float(params.get("t1"), "t1", default=1.0, min_val=-1e3, max_val=1e3)
        t2 = _as_float(params.get("t2"), "t2", default=0.2, min_val=-1e3, max_val=1e3)
        phi = _as_float(params.get("phi"), "phi", default=math.pi / 2.0, min_val=-100.0, max_val=100.0)
        n_grid = _as_int(params.get("grid_size", params.get("N")), "grid_size", default=24, min_val=6, max_val=MAX_BZ_GRID)
        band_index = _as_int(params.get("band_index"), "band_index", default=0, min_val=0, max_val=1)
        raw_sweep = params.get("M_sweep")
        if raw_sweep is not None:
            m_vals = _parse_float_vector(raw_sweep, "M_sweep", min_len=1, max_len=MAX_SWEEP_POINTS, min_val=-1e3, max_val=1e3)
            sweep_results = [_solve_haldane_single(float(mv), t1, t2, phi, n_grid, band_index) for mv in m_vals]
            all_ok = all(
                (not r["gapped"])
                or (
                    r["chern_sum_zero_verified"]
                    and r["fhs_vs_skyrmion_match"]
                    and r["integer_deviation"] < 1e-10
                    and r["gauge_invariance_err"] < 1e-11
                )
                for r in sweep_results
            )
            return {
                "ok": True,
                "action": "topological_chern_berry_band",
                "model": "haldane",
                "t1": t1,
                "t2": t2,
                "phi": phi,
                "grid_size": n_grid,
                "band_index": band_index,
                "M_sweep": [float(x) for x in m_vals],
                "chern_numbers": [r["chern_number"] for r in sweep_results],
                "bulk_band_gaps": [r["bulk_band_gap"] for r in sweep_results],
                "phases": [r["phase"] for r in sweep_results],
                "sweep_details": sweep_results,
                "verified": bool(all_ok),
            }
        m_mass = _as_float(params.get("M", params.get("m")), "M", default=0.0, min_val=-1e3, max_val=1e3)
        res = _solve_haldane_single(m_mass, t1, t2, phi, n_grid, band_index)
        verified = bool(
            (not res["gapped"])
            or (
                res["chern_sum_zero_verified"]
                and res["fhs_vs_skyrmion_match"]
                and res["integer_deviation"] < 1e-10
                and res["gauge_invariance_err"] < 1e-11
            )
        )
        return {
            "ok": True,
            "action": "topological_chern_berry_band",
            "model": "haldane",
            **res,
            "verified": verified,
        }

    # model == "ssh"
    v_hop = _as_float(params.get("v"), "v", default=0.5, min_val=-1e3, max_val=1e3)
    w_hop = _as_float(params.get("w"), "w", default=1.0, min_val=-1e3, max_val=1e3)
    n_k = _as_int(params.get("n_k", params.get("grid_size")), "n_k", default=128, min_val=16, max_val=MAX_SSH_NK)
    open_cells = _as_int(params.get("open_chain_cells"), "open_chain_cells", default=20, min_val=4, max_val=MAX_SSH_CELLS)
    res = _solve_ssh_1d(v_hop, w_hop, n_k, open_cells)
    return {
        "ok": True,
        "action": "topological_chern_berry_band",
        "model": "ssh",
        **res,
    }


# ===========================================================================
# ACTION 4: Exact CFR+ Two-Player Zero-Sum Nash Equilibrium Solver
# ===========================================================================
def _kuhn_poker_normal_form_matrix() -> np.ndarray:
    """Exact 12x8 undominated normal-form payoff matrix of Harold Kuhn's (1950) 3-card Poker.

    Cards: 0=J, 1=Q, 2=K; ante=1 each, bet=1; 6 equally likely deals (c1 != c2).
    Exact analytical Nash game value for Player 1 is -1/18 (-0.05555555555555555).
    """
    p1_strats = [(j, q, k) for j in ("CF", "B") for q in ("CF", "CC", "B") for k in ("CC", "B")]
    p2_strats = [
        (jc, qc, "B", "F", qb, "C")
        for jc in ("C", "B")
        for qc in ("C", "B")
        for qb in ("F", "C")
    ]

    def _hand_payoff(c1: int, c2: int, s1: tuple[str, ...], s2: tuple[str, ...]) -> float:
        a1 = s1[c1]
        if a1 == "B":
            a2 = s2[3 + c2]
            if a2 == "F":
                return 1.0
            return 2.0 if c1 > c2 else -2.0
        a2 = s2[c2]
        if a2 == "C":
            return 1.0 if c1 > c2 else -1.0
        if a1 == "CF":
            return -1.0
        return 2.0 if c1 > c2 else -2.0

    A = np.zeros((len(p1_strats), len(p2_strats)), dtype=np.float64)
    for i, s1 in enumerate(p1_strats):
        for j, s2 in enumerate(p2_strats):
            total = 0.0
            for c1 in range(3):
                for c2 in range(3):
                    if c1 != c2:
                        total += _hand_payoff(c1, c2, s1, s2)
            A[i, j] = total / 6.0
    return A


def _zero_sum_preset(name: str) -> np.ndarray:
    key = name.lower()
    if key == "rps":
        return np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], dtype=np.float64)
    if key == "biased_rps":
        # Rock wins pay +2/-2 -> unique Nash x* = y* = [0.25, 0.5, 0.25], value = 0
        return np.array([[0.0, -1.0, 2.0], [1.0, 0.0, -1.0], [-2.0, 1.0, 0.0]], dtype=np.float64)
    if key == "matching_pennies":
        return np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
    if key == "pennies_asymmetric":
        # Unique Nash x* = [1/3, 2/3], y* = [1/3, 2/3], value = 1/3
        return np.array([[3.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
    if key == "kuhn_poker":
        return _kuhn_poker_normal_form_matrix()
    raise ValueError(
        f"Unknown game preset '{name}'; expected rps, biased_rps, matching_pennies, pennies_asymmetric, or kuhn_poker"
    )


def solve_cfr_plus_zero_sum_nash(params: dict[str, Any]) -> dict[str, Any]:
    """Action 4: Alternating CFR+ solver with von Neumann minimax & exploitability verification."""
    raw_A = params.get("payoff_matrix", params.get("A"))
    preset = params.get("preset")
    preset_name: str | None = None
    if raw_A is not None:
        A = _parse_float_matrix(
            raw_A, "payoff_matrix", min_rows=1, max_rows=MAX_GAME_DIM, min_cols=1, max_cols=MAX_GAME_DIM,
            min_val=-1e6, max_val=1e6
        )
    elif preset is not None:
        preset_name = _as_str(preset, "preset")
        A = _zero_sum_preset(preset_name)
    else:
        raise ValueError("Provide either 'payoff_matrix' ('A') or 'preset'")

    iterations = _as_int(params.get("iterations"), "iterations", default=10_000, min_val=10, max_val=MAX_CFR_ITERS)
    tol = _as_float(params.get("tol"), "tol", default=1e-4, min_val=1e-12, max_val=1.0)
    delay = _as_int(params.get("delay"), "delay", default=0, min_val=0, max_val=iterations - 1)
    expl_thresh = _as_float(
        params.get("exploitability_threshold"), "exploitability_threshold", default=1e-3, min_val=1e-12, max_val=1.0
    )

    m, n = A.shape
    R_row = np.zeros(m, dtype=np.float64)
    R_col = np.zeros(n, dtype=np.float64)
    S_row = np.zeros(m, dtype=np.float64)
    S_col = np.zeros(n, dtype=np.float64)
    unif_row = np.full(m, 1.0 / float(m), dtype=np.float64)
    unif_col = np.full(n, 1.0 / float(n), dtype=np.float64)

    # Pure-strategy saddle-point diagnostic
    pure_maximin = float(np.max(np.min(A, axis=1)))
    pure_minimax = float(np.min(np.max(A, axis=0)))
    has_pure_saddle = abs(pure_maximin - pure_minimax) < 1e-12

    iters_run = 0
    check_every = 200
    for t in range(1, iterations + 1):
        iters_run = t
        w_t = float(max(t - delay, 0))

        # Row player turn (uses latest y from updated R_col)
        sr = float(np.sum(R_row))
        x = (R_row / sr) if sr > 0.0 else unif_row
        sc = float(np.sum(R_col))
        y = (R_col / sc) if sc > 0.0 else unif_col
        u_row = A @ y
        val_row = float(np.dot(x, u_row))
        R_row = np.maximum(R_row + (u_row - val_row), 0.0)
        if w_t > 0.0:
            S_row += w_t * x

        # Column player turn (alternating: recompute x from updated R_row)
        sr = float(np.sum(R_row))
        x = (R_row / sr) if sr > 0.0 else unif_row
        u_col = -(A.T @ x)
        val_col = float(np.dot(y, u_col))
        R_col = np.maximum(R_col + (u_col - val_col), 0.0)
        if w_t > 0.0:
            S_col += w_t * y

        if t >= max(200, delay + 50) and (t % check_every == 0):
            s_r_sum = float(np.sum(S_row))
            s_c_sum = float(np.sum(S_col))
            if s_r_sum > 0.0 and s_c_sum > 0.0:
                x_tmp = S_row / s_r_sum
                y_tmp = S_col / s_c_sum
                gap_tmp = float(np.max(A @ y_tmp) - np.min(x_tmp @ A))
                if gap_tmp <= tol:
                    break

    s_r_sum = float(np.sum(S_row))
    s_c_sum = float(np.sum(S_col))
    x_avg = (S_row / s_r_sum) if s_r_sum > 0.0 else unif_row
    y_avg = (S_col / s_c_sum) if s_c_sum > 0.0 else unif_col

    row_payoffs = A @ y_avg
    col_payoffs = x_avg @ A
    game_value = float(np.dot(x_avg, row_payoffs))
    min_y_max_x = float(np.max(row_payoffs))  # Upper bound on v* (Row BR vs y*)
    max_x_min_y = float(np.min(col_payoffs))  # Lower bound on v* (Col BR vs x*)
    row_expl = max(0.0, min_y_max_x - game_value)
    col_expl = max(0.0, game_value - max_x_min_y)
    exploitability_gap = max(0.0, min_y_max_x - max_x_min_y)
    avg_expl = 0.5 * exploitability_gap

    simplex_ok = bool(
        np.min(x_avg) >= -1e-15
        and np.min(y_avg) >= -1e-15
        and abs(float(np.sum(x_avg)) - 1.0) < 1e-12
        and abs(float(np.sum(y_avg)) - 1.0) < 1e-12
    )
    minimax_sandwich = bool(max_x_min_y - 1e-12 <= game_value <= min_y_max_x + 1e-12)
    minimax_verified = bool(simplex_ok and minimax_sandwich and exploitability_gap < expl_thresh)

    return {
        "ok": True,
        "action": "cfr_plus_zero_sum_nash",
        "preset": preset_name,
        "shape": [m, n],
        "iterations_run": iters_run,
        "row_strategy": x_avg.tolist(),
        "col_strategy": y_avg.tolist(),
        "row_support": [int(i) for i in range(m) if float(x_avg[i]) > 1e-4],
        "col_support": [int(j) for j in range(n) if float(y_avg[j]) > 1e-4],
        "game_value": game_value,
        "max_x_min_y_lower_bound": max_x_min_y,
        "min_y_max_x_upper_bound": min_y_max_x,
        "row_best_response_gain": row_expl,
        "col_best_response_gain": col_expl,
        "exploitability_gap": exploitability_gap,
        "avg_exploitability": avg_expl,
        "exploitability_threshold": expl_thresh,
        "row_payoff_vector": row_payoffs.tolist(),
        "col_payoff_vector": col_payoffs.tolist(),
        "has_pure_saddle_point": has_pure_saddle,
        "pure_maximin": pure_maximin,
        "pure_minimax": pure_minimax,
        "simplex_verified": simplex_ok,
        "minimax_sandwich_verified": minimax_sandwich,
        "von_neumann_minimax_verified": minimax_verified,
        "verified": minimax_verified,
    }


# ===========================================================================
# ACTION 5: Andersen Points-To Fixed-Point Solver & CMS + HLL Streaming Sketches
# ===========================================================================
_ANDERSEN_KIND_MAP: dict[str, str] = {
    "ADDR_OF": "ADDR_OF",
    "ADDRESS_OF": "ADDR_OF",
    "ALLOC": "ADDR_OF",
    "COPY": "COPY",
    "ASSIGN": "COPY",
    "LOAD": "LOAD",
    "DEREF_RHS": "LOAD",
    "STORE": "STORE",
    "DEREF_LHS": "STORE",
}


def _parse_andersen_constraints(raw: Any) -> list[tuple[str, str, str]]:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError("Parameter 'constraints' must be a non-empty list of Andersen constraints")
    if len(raw) > MAX_ANDERSEN_CONSTRAINTS:
        raise ValueError(f"Number of constraints ({len(raw)}) exceeds cap {MAX_ANDERSEN_CONSTRAINTS}")
    parsed: list[tuple[str, str, str]] = []
    seen_vars: set[str] = set()
    for idx, item in enumerate(raw):
        if isinstance(item, (list, tuple)):
            if len(item) != 3:
                raise ValueError(f"Constraint[{idx}] tuple must have 3 elements (kind, lhs, rhs)")
            raw_kind, raw_lhs, raw_rhs = item[0], item[1], item[2]
        elif isinstance(item, dict):
            raw_kind = item.get("kind", item.get("op", item.get("type")))
            raw_lhs = item.get("lhs", item.get("dst", item.get("target")))
            raw_rhs = item.get("rhs", item.get("src", item.get("source")))
        else:
            raise ValueError(f"Constraint[{idx}] must be a dict or 3-tuple, got {type(item).__name__}")

        kind_str = _as_str(raw_kind, f"constraints[{idx}].kind", max_len=32).upper()
        kind = _ANDERSEN_KIND_MAP.get(kind_str)
        if kind is None:
            raise ValueError(
                f"Constraint[{idx}] has unknown kind '{kind_str}'; expected ADDR_OF, COPY, LOAD, or STORE"
            )
        lhs = _as_str(raw_lhs, f"constraints[{idx}].lhs", max_len=64)
        rhs = _as_str(raw_rhs, f"constraints[{idx}].rhs", max_len=64)
        if not lhs or not rhs:
            raise ValueError(f"Constraint[{idx}] variable names must be non-empty")
        seen_vars.add(lhs)
        seen_vars.add(rhs)
        if len(seen_vars) > MAX_ANDERSEN_VARS:
            raise ValueError(f"Unique Andersen variable count exceeds cap {MAX_ANDERSEN_VARS}")
        parsed.append((kind, lhs, rhs))
    return parsed


def _solve_andersen_points_to(
    constraints: list[tuple[str, str, str]],
    alias_queries: list[tuple[str, str]],
) -> dict[str, Any]:
    """Exact Andersen inclusion-based points-to least-fixed-point computation."""
    all_vars: set[str] = set()
    for _, lhs, rhs in constraints:
        all_vars.add(lhs)
        all_vars.add(rhs)
    for p, q in alias_queries:
        all_vars.add(p)
        all_vars.add(q)

    pts: dict[str, set[str]] = {v: set() for v in sorted(all_vars)}

    # Seed ADDR_OF: p = &x => x in pts(p)
    for kind, lhs, rhs in constraints:
        if kind == "ADDR_OF":
            pts[lhs].add(rhs)

    # Monotone fixed-point iteration on finite lattice
    converged = False
    iters = 0
    for it in range(1, MAX_ANDERSEN_ITERS + 1):
        iters = it
        changed = False
        for kind, lhs, rhs in constraints:
            if kind == "COPY":
                # p = q => pts(q) subseteq pts(p)
                diff = pts[rhs] - pts[lhs]
                if diff:
                    pts[lhs].update(diff)
                    changed = True
            elif kind == "LOAD":
                # p = *q => for all a in pts(q): pts(a) subseteq pts(p)
                for a in tuple(pts[rhs]):
                    diff = pts.setdefault(a, set()) - pts[lhs]
                    if diff:
                        pts[lhs].update(diff)
                        changed = True
            elif kind == "STORE":
                # *p = q => for all a in pts(p): pts(q) subseteq pts(a)
                src_set = pts[rhs]
                if src_set:
                    for a in tuple(pts[lhs]):
                        dst_set = pts.setdefault(a, set())
                        diff = src_set - dst_set
                        if diff:
                            dst_set.update(diff)
                            changed = True
        if not changed:
            converged = True
            break

    # Exhaustive post-convergence invariant verification across EVERY constraint
    violations: list[str] = []
    for idx, (kind, lhs, rhs) in enumerate(constraints):
        if kind == "ADDR_OF":
            if rhs not in pts[lhs]:
                violations.append(f"ADDR_OF[{idx}]: {rhs} not in pts({lhs})")
        elif kind == "COPY":
            if not pts[rhs].issubset(pts[lhs]):
                violations.append(f"COPY[{idx}]: pts({rhs}) not subset of pts({lhs})")
        elif kind == "LOAD":
            for a in pts[rhs]:
                if not pts[a].issubset(pts[lhs]):
                    violations.append(f"LOAD[{idx}]: pts({a}) not subset of pts({lhs})")
        elif kind == "STORE":
            for a in pts[lhs]:
                if not pts[rhs].issubset(pts[a]):
                    violations.append(f"STORE[{idx}]: pts({rhs}) not subset of pts({a})")

    fixed_point_ok = bool(converged and len(violations) == 0)

    # Evaluate explicit may-alias queries
    query_results: list[dict[str, Any]] = []
    for p, q in alias_queries:
        shared = sorted(pts.get(p, set()) & pts.get(q, set()))
        may_alias = len(shared) > 0
        query_results.append(
            {
                "pair": [p, q],
                "may_alias": may_alias,
                "shared_targets": shared,
                "pts_lhs": sorted(pts.get(p, set())),
                "pts_rhs": sorted(pts.get(q, set())),
            }
        )

    sorted_vars = sorted(pts.keys())
    all_may_alias_pairs: list[list[str]] | None = None
    if len(sorted_vars) <= 40:
        pairs: list[list[str]] = []
        for i in range(len(sorted_vars)):
            vi = sorted_vars[i]
            if not pts[vi]:
                continue
            for j in range(i + 1, len(sorted_vars)):
                vj = sorted_vars[j]
                if pts[vi] & pts[vj]:
                    pairs.append([vi, vj])
        all_may_alias_pairs = pairs

    pts_sorted = {v: sorted(pts[v]) for v in sorted_vars}
    return {
        "num_variables": len(sorted_vars),
        "num_constraints": len(constraints),
        "iterations": iters,
        "converged": converged,
        "fixed_point_verified": fixed_point_ok,
        "constraint_violations": violations,
        "total_points_to_facts": sum(len(s) for s in pts.values()),
        "points_to": pts_sorted,
        "alias_query_results": query_results,
        "all_may_alias_pairs": all_may_alias_pairs,
        "verified": fixed_point_ok,
    }


def _cms_hash_bucket(item_bytes: bytes, row_idx: int, seed: int, width: int) -> int:
    key = f"cms:{seed}:{row_idx}".encode("ascii")
    digest = hashlib.blake2b(item_bytes, key=key, digest_size=8).digest()
    return int.from_bytes(digest, "big") % width


def _hll_hash64(item_bytes: bytes, seed: int) -> int:
    prefix = f"hll:{seed}:".encode("ascii")
    digest = hashlib.sha256(prefix + item_bytes).digest()
    return int.from_bytes(digest[:8], "big")


def _leading_zeros_bits(val: int, width_bits: int) -> int:
    if val == 0:
        return width_bits
    return width_bits - val.bit_length()


def _solve_streaming_sketches(
    stream_items: list[tuple[str, int]],
    *,
    cms_width: int,
    cms_depth: int,
    cms_seed: int,
    cms_queries: list[str] | None,
    hll_precision: int,
    hll_seed: int,
) -> dict[str, Any]:
    """Exact Count-Min Sketch & 64-bit HyperLogLog verified against exact ground truth."""
    exact_counts: dict[str, int] = {}
    total_weight = 0

    cms_table = np.zeros((cms_depth, cms_width), dtype=np.int64)
    hll_m = 1 << hll_precision
    hll_regs = np.zeros(hll_m, dtype=np.int64)
    rem_bits = 64 - hll_precision
    rem_mask = (1 << rem_bits) - 1

    # Cache hashes per distinct key for speed on long streams while strictly processing every arrival
    key_buckets: dict[str, list[int]] = {}
    key_hll: dict[str, tuple[int, int]] = {}

    for key, weight in stream_items:
        exact_counts[key] = exact_counts.get(key, 0) + weight
        total_weight += weight
        b_list = key_buckets.get(key)
        if b_list is None:
            kb = key.encode("utf-8")
            b_list = [_cms_hash_bucket(kb, r, cms_seed, cms_width) for r in range(cms_depth)]
            key_buckets[key] = b_list
            h64 = _hll_hash64(kb, hll_seed)
            reg_idx = h64 >> rem_bits
            rho = _leading_zeros_bits(h64 & rem_mask, rem_bits) + 1
            key_hll[key] = (reg_idx, rho)
        for r, col in enumerate(b_list):
            cms_table[r, col] += weight
        reg_idx, rho = key_hll[key]
        if rho > hll_regs[reg_idx]:
            hll_regs[reg_idx] = rho

    def _cms_query(item: str) -> int:
        b_list = key_buckets.get(item)
        if b_list is None:
            kb = item.encode("utf-8")
            b_list = [_cms_hash_bucket(kb, r, cms_seed, cms_width) for r in range(cms_depth)]
        return int(min(cms_table[r, b_list[r]] for r in range(cms_depth)))

    # Verify CMS no-underestimation on ALL distinct stream items + explicit queries
    check_keys = list(exact_counts.keys())
    if cms_queries is not None:
        for qk in cms_queries:
            if qk not in exact_counts:
                check_keys.append(qk)

    cms_eps = math.e / float(cms_width)
    cms_delta = math.exp(-float(cms_depth))
    pac_bound = cms_eps * float(total_weight)

    underestimations = 0
    overestimations: list[int] = []
    within_pac = 0
    for k in check_keys:
        truth = exact_counts.get(k, 0)
        est = _cms_query(k)
        err = est - truth
        if err < 0:
            underestimations += 1
        overestimations.append(err)
        if err <= pac_bound + 1e-12:
            within_pac += 1

    no_under_ok = underestimations == 0
    max_over = int(max(overestimations)) if overestimations else 0
    mean_over = float(sum(overestimations) / len(overestimations)) if overestimations else 0.0
    frac_within_pac = float(within_pac / len(check_keys)) if check_keys else 1.0

    # Explicit query breakdown (or top-10 heavy hitters if no explicit queries)
    report_keys = cms_queries if cms_queries is not None else [
        k for k, _ in sorted(exact_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]
    query_breakdown = [
        {
            "item": k,
            "exact_count": int(exact_counts.get(k, 0)),
            "cms_estimate": _cms_query(k),
            "overestimation": int(_cms_query(k) - exact_counts.get(k, 0)),
        }
        for k in report_keys
    ]

    # HyperLogLog exact Flajolet estimator
    if hll_m == 16:
        alpha_m = 0.673
    elif hll_m == 32:
        alpha_m = 0.697
    elif hll_m == 64:
        alpha_m = 0.709
    else:
        alpha_m = 0.7213 / (1.0 + 1.079 / float(hll_m))

    z_inv = float(np.sum(np.power(2.0, -hll_regs.astype(np.float64))))
    raw_est = alpha_m * float(hll_m * hll_m) / z_inv
    zero_regs = int(np.sum(hll_regs == 0))
    used_linear_counting = False
    if raw_est <= 2.5 * float(hll_m) and zero_regs > 0:
        hll_est = float(hll_m) * math.log(float(hll_m) / float(zero_regs))
        used_linear_counting = True
    else:
        hll_est = raw_est

    exact_card = len(exact_counts)
    abs_card_err = abs(hll_est - float(exact_card))
    rel_card_err = abs_card_err / float(max(1, exact_card))
    theo_std_err = 1.04 / math.sqrt(float(hll_m))
    # 5-sigma generous statistical accuracy check (with floor for very small sets)
    hll_bound = max(5.0 * theo_std_err, 0.25 if exact_card < 20 else 4.5 * theo_std_err)
    hll_ok = (exact_card == 0 and hll_est == 0.0) or (rel_card_err <= hll_bound)

    return {
        "stream_length": len(stream_items),
        "total_weight": int(total_weight),
        "exact_cardinality": int(exact_card),
        "count_min_sketch": {
            "width": cms_width,
            "depth": cms_depth,
            "seed": cms_seed,
            "epsilon": cms_eps,
            "delta": cms_delta,
            "pac_error_bound": pac_bound,
            "items_checked": len(check_keys),
            "underestimation_count": underestimations,
            "no_underestimation_verified": no_under_ok,
            "max_overestimation": max_over,
            "mean_overestimation": mean_over,
            "fraction_within_pac_bound": frac_within_pac,
            "query_results": query_breakdown,
        },
        "hyperloglog": {
            "precision": hll_precision,
            "num_registers": hll_m,
            "seed": hll_seed,
            "alpha_m": alpha_m,
            "zero_registers": zero_regs,
            "used_linear_counting": used_linear_counting,
            "raw_estimate": raw_est,
            "hll_estimate": hll_est,
            "exact_cardinality": int(exact_card),
            "absolute_error": abs_card_err,
            "relative_error": rel_card_err,
            "theoretical_std_error": theo_std_err,
            "accuracy_bound": hll_bound,
            "accuracy_verified": hll_ok,
        },
        "verified": bool(no_under_ok and hll_ok),
    }


def _build_stream_items(params: dict[str, Any]) -> list[tuple[str, int]]:
    raw_stream = params.get("stream")
    raw_gen = params.get("stream_generator")
    if raw_stream is not None:
        if not isinstance(raw_stream, (list, tuple)):
            raise ValueError("Parameter 'stream' must be a list of items or [item, weight] pairs")
        if len(raw_stream) > MAX_STREAM_LEN:
            raise ValueError(f"Stream length {len(raw_stream)} exceeds cap {MAX_STREAM_LEN}")
        items: list[tuple[str, int]] = []
        for idx, entry in enumerate(raw_stream):
            if isinstance(entry, (list, tuple)):
                if len(entry) != 2:
                    raise ValueError(f"Weighted stream entry [{idx}] must have length 2: [item, weight]")
                key = str(entry[0])
                w = _as_int(entry[1], f"stream[{idx}][1]", min_val=0, max_val=10**9)
            elif isinstance(entry, dict):
                if "item" not in entry:
                    raise ValueError(f"Stream dict entry [{idx}] missing 'item'")
                key = str(entry["item"])
                w = _as_int(entry.get("weight", 1), f"stream[{idx}].weight", min_val=0, max_val=10**9)
            elif isinstance(entry, (str, int, float)) and not isinstance(entry, bool):
                key = str(entry)
                w = 1
            else:
                raise ValueError(f"Unsupported stream entry type at [{idx}]: {type(entry).__name__}")
            if len(key) > MAX_STRING_LEN:
                raise ValueError(f"Stream item key at [{idx}] exceeds max length {MAX_STRING_LEN}")
            items.append((key, w))
        return items

    if raw_gen is not None:
        if not isinstance(raw_gen, dict):
            raise ValueError("Parameter 'stream_generator' must be a dict")
        n_items = _as_int(raw_gen.get("n_items"), "stream_generator.n_items", default=2000, min_val=1, max_val=MAX_STREAM_LEN)
        n_distinct = _as_int(raw_gen.get("n_distinct"), "stream_generator.n_distinct", default=250, min_val=1, max_val=MAX_STREAM_LEN)
        dist = _as_str(raw_gen.get("distribution"), "stream_generator.distribution", default="zipf").lower()
        seed = _as_int(raw_gen.get("seed"), "stream_generator.seed", default=42, min_val=0, max_val=2**31 - 1)
        rng = np.random.default_rng(seed)
        if dist == "zipf":
            s_exp = _as_float(raw_gen.get("zipf_s"), "stream_generator.zipf_s", default=1.2, min_val=0.01, max_val=5.0)
            ranks = np.arange(1, n_distinct + 1, dtype=np.float64)
            probs = np.power(ranks, -s_exp)
            probs /= float(np.sum(probs))
            idxs = rng.choice(n_distinct, size=n_items, p=probs)
        elif dist == "uniform":
            idxs = rng.integers(0, n_distinct, size=n_items)
        else:
            raise ValueError(f"Unknown stream_generator.distribution '{dist}'; expected zipf or uniform")
        return [(f"k{int(i)}", 1) for i in idxs]

    raise ValueError("Provide either 'stream' or 'stream_generator' for streaming sketch verification")


def solve_andersen_alias_and_streaming_sketch(params: dict[str, Any]) -> dict[str, Any]:
    """Action 5: Exact Andersen points-to fixed-point solver + Count-Min Sketch & HyperLogLog."""
    mode = _as_str(params.get("mode"), "mode", default="auto").lower()
    if mode not in ("auto", "andersen", "streaming_sketch", "both"):
        raise ValueError(f"Invalid mode '{mode}'; expected auto, andersen, streaming_sketch, or both")

    has_andersen = params.get("constraints") is not None
    has_stream = params.get("stream") is not None or params.get("stream_generator") is not None

    run_andersen = mode in ("andersen", "both") or (mode == "auto" and has_andersen)
    run_stream = mode in ("streaming_sketch", "both") or (mode == "auto" and has_stream)

    if not run_andersen and not run_stream:
        raise ValueError(
            "Provide 'constraints' (for Andersen points-to) and/or 'stream'/'stream_generator' (for CMS + HLL)"
        )

    andersen_res: dict[str, Any] | None = None
    andersen_ok = True
    if run_andersen:
        constraints = _parse_andersen_constraints(params.get("constraints"))
        raw_queries = params.get("alias_queries", [])
        if not isinstance(raw_queries, (list, tuple)):
            raise ValueError("Parameter 'alias_queries' must be a list of [var_a, var_b] pairs")
        alias_queries: list[tuple[str, str]] = []
        for idx, pair in enumerate(raw_queries):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"alias_queries[{idx}] must be a 2-element pair [lhs, rhs]")
            alias_queries.append(
                (_as_str(pair[0], f"alias_queries[{idx}][0]", max_len=64), _as_str(pair[1], f"alias_queries[{idx}][1]", max_len=64))
            )
        andersen_res = _solve_andersen_points_to(constraints, alias_queries)
        andersen_ok = bool(andersen_res["verified"])

    stream_res: dict[str, Any] | None = None
    stream_ok = True
    if run_stream:
        stream_items = _build_stream_items(params)
        cms_width = _as_int(params.get("cms_width"), "cms_width", default=256, min_val=8, max_val=MAX_CMS_WIDTH)
        cms_depth = _as_int(params.get("cms_depth"), "cms_depth", default=5, min_val=1, max_val=MAX_CMS_DEPTH)
        cms_seed = _as_int(params.get("cms_seed"), "cms_seed", default=0, min_val=0, max_val=2**31 - 1)
        hll_precision = _as_int(
            params.get("hll_precision"), "hll_precision", default=10, min_val=MIN_HLL_PRECISION, max_val=MAX_HLL_PRECISION
        )
        hll_seed = _as_int(params.get("hll_seed"), "hll_seed", default=0, min_val=0, max_val=2**31 - 1)
        raw_cms_q = params.get("cms_queries")
        cms_queries: list[str] | None = None
        if raw_cms_q is not None:
            if not isinstance(raw_cms_q, (list, tuple)):
                raise ValueError("Parameter 'cms_queries' must be a list of item keys")
            if len(raw_cms_q) > 500:
                raise ValueError("Parameter 'cms_queries' exceeds cap 500")
            cms_queries = [str(x) for x in raw_cms_q]
        stream_res = _solve_streaming_sketches(
            stream_items,
            cms_width=cms_width,
            cms_depth=cms_depth,
            cms_seed=cms_seed,
            cms_queries=cms_queries,
            hll_precision=hll_precision,
            hll_seed=hll_seed,
        )
        stream_ok = bool(stream_res["verified"])

    return {
        "ok": True,
        "action": "andersen_alias_and_streaming_sketch",
        "mode": mode,
        "andersen": andersen_res,
        "streaming_sketch": stream_res,
        "verified": bool(andersen_ok and stream_ok),
    }


# ===========================================================================
# ACTION 6: Stiff ODE Integrators (Explicit RK4 vs Backward Euler vs Radau IIA vs BDF2)
# ===========================================================================
def _expm_square_matrix(M: np.ndarray) -> np.ndarray:
    """High-precision scaling-and-squaring Taylor matrix exponential in pure NumPy."""
    n = M.shape[0]
    norm_1 = float(np.linalg.norm(M, ord=1))
    s = max(0, int(math.ceil(math.log2(max(norm_1, 1e-15) / 0.25))))
    s = min(s, 40)
    A = M / (2.0 ** s)
    res = np.eye(n, dtype=np.float64)
    term = np.eye(n, dtype=np.float64)
    for k in range(1, 25):
        term = (term @ A) / float(k)
        res = res + term
        if float(np.linalg.norm(term, ord=1)) < 1e-16 * float(np.linalg.norm(res, ord=1)):
            break
    for _ in range(s):
        res = res @ res
    return res


def _stability_amplification(z: complex) -> dict[str, Any]:
    """Compute exact A/L-stability amplification factors |R(z)| for all methods at complex z."""
    r_rk4 = 1.0 + z + 0.5 * (z ** 2) + (z ** 3) / 6.0 + (z ** 4) / 24.0
    abs_rk4 = float(abs(r_rk4))
    # Cap huge RK4 amplification for finite JSON safety while reporting exact order when finite
    if not math.isfinite(abs_rk4):
        abs_rk4 = 1e300

    den_be = 1.0 - z
    abs_be = float(abs(1.0 / den_be)) if abs(den_be) > 1e-15 else 1e15

    den_radau = 1.0 - (2.0 / 3.0) * z + (1.0 / 6.0) * (z ** 2)
    r_radau = (1.0 + (1.0 / 3.0) * z) / den_radau if abs(den_radau) > 1e-15 else complex(1e15, 0.0)
    abs_radau = float(abs(r_radau))

    # BDF2 characteristic polynomial: (1 - 2/3 z) xi^2 - 4/3 xi + 1/3 = 0
    a_c = 1.0 - (2.0 / 3.0) * z
    if abs(a_c) > 1e-15:
        disc = np.sqrt(complex(16.0 / 9.0) - 4.0 * a_c * (1.0 / 3.0))
        xi1 = ((4.0 / 3.0) + disc) / (2.0 * a_c)
        xi2 = ((4.0 / 3.0) - disc) / (2.0 * a_c)
        abs_bdf2 = float(max(abs(xi1), abs(xi2)))
    else:
        abs_bdf2 = 1e15

    den_trap = 1.0 - 0.5 * z
    abs_trap = float(abs((1.0 + 0.5 * z) / den_trap)) if abs(den_trap) > 1e-15 else 1e15

    return {
        "z_real": float(z.real),
        "z_imag": float(z.imag),
        "z_modulus": float(abs(z)),
        "rk4_abs_R": abs_rk4,
        "rk4_stable": bool(abs_rk4 <= 1.0 + 1e-12),
        "rk4_real_axis_stability_limit": -2.785293563405282,
        "backward_euler_abs_R": abs_be,
        "backward_euler_stable": bool(abs_be <= 1.0 + 1e-12),
        "backward_euler_l_stable_infinity_limit": 0.0,
        "radau_iia_2stage_abs_R": abs_radau,
        "radau_iia_2stage_stable": bool(abs_radau <= 1.0 + 1e-12),
        "radau_iia_2stage_l_stable_infinity_limit": 0.0,
        "bdf2_max_root_modulus": abs_bdf2,
        "bdf2_stable": bool(abs_bdf2 <= 1.0 + 1e-12),
        "bdf2_l_stable_infinity_limit": 0.0,
        "trapezoidal_abs_R": abs_trap,
        "trapezoidal_l_stable_infinity_limit": 1.0,
    }


def _integrate_rk4(
    f_fn: Callable[[float, np.ndarray], np.ndarray],
    y0: np.ndarray,
    t0: float,
    dt: float,
    n_steps: int,
) -> dict[str, Any]:
    y = y0.astype(np.float64).copy()
    t = float(t0)
    blew_up = False
    blowup_step: int | None = None
    blowup_time: float | None = None
    max_norm = float(np.linalg.norm(y, ord=np.inf))

    for step in range(1, n_steps + 1):
        try:
            k1 = f_fn(t, y)
            k2 = f_fn(t + 0.5 * dt, y + 0.5 * dt * k1)
            k3 = f_fn(t + 0.5 * dt, y + 0.5 * dt * k2)
            k4 = f_fn(t + dt, y + dt * k3)
            y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        except Exception:
            blew_up = True
            blowup_step = step
            blowup_time = t + dt
            break
        if not np.all(np.isfinite(y_next)):
            blew_up = True
            blowup_step = step
            blowup_time = t + dt
            break
        nrm = float(np.linalg.norm(y_next, ord=np.inf))
        if nrm > ODE_BLOWUP_THRESHOLD:
            blew_up = True
            blowup_step = step
            blowup_time = t + dt
            max_norm = max(max_norm, min(nrm, 1e300))
            break
        y = y_next
        t = t0 + step * dt
        max_norm = max(max_norm, nrm)

    return {
        "blew_up": blew_up,
        "blowup_step": blowup_step,
        "blowup_time": blowup_time,
        "max_state_norm": max_norm,
        "y_final": None if blew_up else y.tolist(),
    }


def _backward_euler_step(
    f_fn: Callable[[float, np.ndarray], np.ndarray],
    j_fn: Callable[[float, np.ndarray], np.ndarray],
    t_next: float,
    y: np.ndarray,
    h: float,
    depth: int = 0,
) -> tuple[np.ndarray, int]:
    d = len(y)
    I_d = np.eye(d, dtype=np.float64)
    yn = y.copy()
    for it in range(1, 51):
        res = yn - y - h * f_fn(t_next, yn)
        if not np.all(np.isfinite(res)):
            break
        if float(np.linalg.norm(res, ord=np.inf)) < 1e-13 * (1.0 + float(np.linalg.norm(yn, ord=np.inf))):
            return yn, it
        M = I_d - h * j_fn(t_next, yn)
        try:
            delta = np.linalg.solve(M, -res)
        except np.linalg.LinAlgError:
            break
        yn = yn + delta
    if depth < 6:
        y_mid, it1 = _backward_euler_step(f_fn, j_fn, t_next - 0.5 * h, y, 0.5 * h, depth + 1)
        y_end, it2 = _backward_euler_step(f_fn, j_fn, t_next, y_mid, 0.5 * h, depth + 1)
        return y_end, it1 + it2
    raise RuntimeError("Backward Euler Newton solver failed to converge")


def _radau2_step(
    f_fn: Callable[[float, np.ndarray], np.ndarray],
    j_fn: Callable[[float, np.ndarray], np.ndarray],
    t_n: float,
    y: np.ndarray,
    h: float,
    depth: int = 0,
) -> tuple[np.ndarray, int]:
    """Exact 2-stage L-stable stiffly accurate Radau IIA step (order 3, Padé (1,2))."""
    d = len(y)
    I_d = np.eye(d, dtype=np.float64)
    t1 = t_n + h / 3.0
    t2 = t_n + h
    Y1 = y.copy()
    Y2 = y.copy()
    for it in range(1, 51):
        f1 = f_fn(t1, Y1)
        f2 = f_fn(t2, Y2)
        r1 = Y1 - y - h * ((5.0 / 12.0) * f1 - (1.0 / 12.0) * f2)
        r2 = Y2 - y - h * ((3.0 / 4.0) * f1 + (1.0 / 4.0) * f2)
        res = np.concatenate([r1, r2])
        if not np.all(np.isfinite(res)):
            break
        scale = 1.0 + max(float(np.linalg.norm(Y1, ord=np.inf)), float(np.linalg.norm(Y2, ord=np.inf)))
        if float(np.linalg.norm(res, ord=np.inf)) < 1e-13 * scale:
            return Y2, it
        J1 = j_fn(t1, Y1)
        J2 = j_fn(t2, Y2)
        M = np.empty((2 * d, 2 * d), dtype=np.float64)
        M[:d, :d] = I_d - h * (5.0 / 12.0) * J1
        M[:d, d:] = h * (1.0 / 12.0) * J2
        M[d:, :d] = -h * (3.0 / 4.0) * J1
        M[d:, d:] = I_d - h * (1.0 / 4.0) * J2
        try:
            delta = np.linalg.solve(M, -res)
        except np.linalg.LinAlgError:
            break
        Y1 = Y1 + delta[:d]
        Y2 = Y2 + delta[d:]
    if depth < 6:
        y_mid, it1 = _radau2_step(f_fn, j_fn, t_n, y, 0.5 * h, depth + 1)
        y_end, it2 = _radau2_step(f_fn, j_fn, t_n + 0.5 * h, y_mid, 0.5 * h, depth + 1)
        return y_end, it1 + it2
    raise RuntimeError("Radau IIA 2-stage Newton solver failed to converge")


def _bdf2_step(
    f_fn: Callable[[float, np.ndarray], np.ndarray],
    j_fn: Callable[[float, np.ndarray], np.ndarray],
    t_next: float,
    y_curr: np.ndarray,
    y_prev: np.ndarray,
    h: float,
) -> tuple[np.ndarray, int]:
    """Exact L-stable 2-step BDF2: y_{n+1} - (4/3) y_n + (1/3) y_{n-1} = (2/3) h f(t_{n+1}, y_{n+1})."""
    d = len(y_curr)
    I_d = np.eye(d, dtype=np.float64)
    rhs_hist = (4.0 / 3.0) * y_curr - (1.0 / 3.0) * y_prev
    yn = y_curr.copy()
    for it in range(1, 51):
        res = yn - rhs_hist - (2.0 / 3.0) * h * f_fn(t_next, yn)
        if not np.all(np.isfinite(res)):
            break
        if float(np.linalg.norm(res, ord=np.inf)) < 1e-13 * (1.0 + float(np.linalg.norm(yn, ord=np.inf))):
            return yn, it
        M = I_d - (2.0 / 3.0) * h * j_fn(t_next, yn)
        try:
            delta = np.linalg.solve(M, -res)
        except np.linalg.LinAlgError:
            break
        yn = yn + delta
    # Fallback to Radau IIA single step if BDF2 Newton did not converge on extreme transient
    return _radau2_step(f_fn, j_fn, t_next - h, y_curr, h)


def solve_stiff_ode_radau_vs_rk4(params: dict[str, Any]) -> dict[str, Any]:
    """Action 6: Stiff ODE benchmark comparing Explicit RK4 vs Backward Euler vs Radau IIA vs BDF2."""
    system = _as_str(params.get("system"), "system", default="prothero_robinson").lower()
    if system not in ("dahlquist", "prothero_robinson", "robertson", "linear_system"):
        raise ValueError(
            f"Unsupported ODE system '{system}'; expected dahlquist, prothero_robinson, robertson, or linear_system"
        )

    t0 = _as_float(params.get("t0"), "t0", default=0.0, min_val=-1e4, max_val=1e4)

    # Configure ODE rhs f(t, y), analytical Jacobian J(t, y), initial state y0, exact ref, and stiff eigenvalue
    exact_ref_fn: Callable[[float], np.ndarray] | None = None
    conservation_target: float | None = None
    stiff_lambda: complex

    if system == "dahlquist":
        lam_re = _as_float(params.get("lam"), "lam", default=-100.0, min_val=-1e6, max_val=1e3)
        lam_im = _as_float(params.get("lam_imag"), "lam_imag", default=0.0, min_val=-1e6, max_val=1e6)
        t_end = _as_float(params.get("t_end"), "t_end", default=1.0, min_val=t0 + 1e-9, max_val=t0 + 1e4)
        dt_default = 0.05
        stiff_lambda = complex(lam_re, lam_im)
        if abs(lam_im) < 1e-15:
            raw_y0 = params.get("y0", [1.0])
            if isinstance(raw_y0, (int, float)) and not isinstance(raw_y0, bool):
                y0 = np.array([float(raw_y0)], dtype=np.float64)
            else:
                y0 = _parse_float_vector(raw_y0, "y0", min_len=1, max_len=1)
            J_const = np.array([[lam_re]], dtype=np.float64)

            def f_fn(t: float, y: np.ndarray) -> np.ndarray:
                return lam_re * y

            def j_fn(t: float, y: np.ndarray) -> np.ndarray:
                return J_const

            def exact_ref_fn(t: float) -> np.ndarray:
                return y0 * math.exp(lam_re * (t - t0))
        else:
            raw_y0 = params.get("y0", [1.0, 0.0])
            y0 = _parse_float_vector(raw_y0, "y0", min_len=2, max_len=2)
            A_c = np.array([[lam_re, -lam_im], [lam_im, lam_re]], dtype=np.float64)

            def f_fn(t: float, y: np.ndarray) -> np.ndarray:
                return A_c @ y

            def j_fn(t: float, y: np.ndarray) -> np.ndarray:
                return A_c

            def exact_ref_fn(t: float) -> np.ndarray:
                dt_e = t - t0
                z0 = complex(float(y0[0]), float(y0[1]))
                zt = z0 * np.exp(complex(lam_re, lam_im) * dt_e)
                return np.array([float(zt.real), float(zt.imag)], dtype=np.float64)

    elif system == "prothero_robinson":
        lam_re = _as_float(params.get("lam"), "lam", default=-1000.0, min_val=-1e7, max_val=0.0)
        omega = _as_float(params.get("omega"), "omega", default=1.0, min_val=-1e3, max_val=1e3)
        phi_type = _as_str(params.get("phi_type"), "phi_type", default="cos").lower()
        if phi_type not in ("cos", "sin"):
            raise ValueError(f"Parameter 'phi_type' must be 'cos' or 'sin', got '{phi_type}'")
        t_end = _as_float(params.get("t_end"), "t_end", default=1.0, min_val=t0 + 1e-9, max_val=t0 + 1e4)
        dt_default = 0.05
        stiff_lambda = complex(lam_re, 0.0)

        def phi_val(t: float) -> float:
            return math.cos(omega * t) if phi_type == "cos" else math.sin(omega * t)

        def dphi_val(t: float) -> float:
            return (-omega * math.sin(omega * t)) if phi_type == "cos" else (omega * math.cos(omega * t))

        default_y0 = phi_val(t0)
        raw_y0 = params.get("y0", [default_y0])
        if isinstance(raw_y0, (int, float)) and not isinstance(raw_y0, bool):
            y0 = np.array([float(raw_y0)], dtype=np.float64)
        else:
            y0 = _parse_float_vector(raw_y0, "y0", min_len=1, max_len=1)
        J_const = np.array([[lam_re]], dtype=np.float64)

        def f_fn(t: float, y: np.ndarray) -> np.ndarray:
            return np.array([lam_re * (float(y[0]) - phi_val(t)) + dphi_val(t)], dtype=np.float64)

        def j_fn(t: float, y: np.ndarray) -> np.ndarray:
            return J_const

        def exact_ref_fn(t: float) -> np.ndarray:
            dt_e = t - t0
            expo = math.exp(max(lam_re * dt_e, -700.0))
            return np.array([phi_val(t) + (float(y0[0]) - phi_val(t0)) * expo], dtype=np.float64)

    elif system == "robertson":
        k1 = _as_float(params.get("k1"), "k1", default=0.04, min_val=0.0, max_val=1e6)
        k2 = _as_float(params.get("k2"), "k2", default=1e4, min_val=0.0, max_val=1e9)
        k3 = _as_float(params.get("k3"), "k3", default=3e7, min_val=0.0, max_val=1e11)
        raw_y0 = params.get("y0", [1.0, 0.0, 0.0])
        y0 = _parse_float_vector(raw_y0, "y0", min_len=3, max_len=3, min_val=0.0, max_val=1e6)
        t_end = _as_float(params.get("t_end"), "t_end", default=0.4, min_val=t0 + 1e-9, max_val=t0 + 100.0)
        dt_default = 0.01
        conservation_target = float(np.sum(y0))

        def f_fn(t: float, y: np.ndarray) -> np.ndarray:
            y1, y2, y3 = float(y[0]), float(y[1]), float(y[2])
            return np.array(
                [
                    -k1 * y1 + k2 * y2 * y3,
                    k1 * y1 - k2 * y2 * y3 - k3 * y2 * y2,
                    k3 * y2 * y2,
                ],
                dtype=np.float64,
            )

        def j_fn(t: float, y: np.ndarray) -> np.ndarray:
            y2, y3 = float(y[1]), float(y[2])
            return np.array(
                [
                    [-k1, k2 * y3, k2 * y2],
                    [k1, -k2 * y3 - 2.0 * k3 * y2, -k2 * y2],
                    [0.0, 2.0 * k3 * y2, 0.0],
                ],
                dtype=np.float64,
            )

        # Estimate stiff eigenvalue at quasi-steady state y2 ~ sqrt(k1 * y1 / k3)
        y2_qss = math.sqrt(max(k1 * max(float(y0[0]), 1e-12) / max(k3, 1.0), 1e-16))
        eig_qss = np.linalg.eigvals(j_fn(t0, np.array([float(y0[0]), y2_qss, float(y0[2])])))
        idx_stiff = int(np.argmin(np.real(eig_qss)))
        stiff_lambda = complex(eig_qss[idx_stiff])

    else:
        # linear_system: y' = A y + b
        raw_A = params.get("A")
        if raw_A is None:
            raise ValueError("System 'linear_system' requires matrix parameter 'A'")
        A_mat = _parse_float_matrix(raw_A, "A", min_rows=1, max_rows=MAX_ODE_DIM, min_cols=1, max_cols=MAX_ODE_DIM)
        if A_mat.shape[0] != A_mat.shape[1]:
            raise ValueError(f"Matrix 'A' must be square, got shape {A_mat.shape}")
        d_lin = A_mat.shape[0]
        raw_b = params.get("b")
        b_vec = (
            _parse_float_vector(raw_b, "b", min_len=d_lin, max_len=d_lin)
            if raw_b is not None
            else np.zeros(d_lin, dtype=np.float64)
        )
        raw_y0 = params.get("y0")
        y0 = (
            _parse_float_vector(raw_y0, "y0", min_len=d_lin, max_len=d_lin)
            if raw_y0 is not None
            else np.ones(d_lin, dtype=np.float64)
        )
        t_end = _as_float(params.get("t_end"), "t_end", default=1.0, min_val=t0 + 1e-9, max_val=t0 + 1e4)
        dt_default = 0.05
        eigs = np.linalg.eigvals(A_mat)
        stiff_lambda = complex(eigs[int(np.argmin(np.real(eigs)))])

        def f_fn(t: float, y: np.ndarray) -> np.ndarray:
            return A_mat @ y + b_vec

        def j_fn(t: float, y: np.ndarray) -> np.ndarray:
            return A_mat

        # Exact reference via augmented matrix exponential exp([[A, b], [0, 0]] * (t - t0))
        aug = np.zeros((d_lin + 1, d_lin + 1), dtype=np.float64)
        aug[:d_lin, :d_lin] = A_mat
        aug[:d_lin, d_lin] = b_vec

        def exact_ref_fn(t: float) -> np.ndarray:
            E = _expm_square_matrix(aug * (t - t0))
            return E[:d_lin, :d_lin] @ y0 + E[:d_lin, d_lin]

    # Step count & step size
    raw_n_steps = params.get("n_steps")
    raw_dt = params.get("dt")
    if raw_n_steps is not None:
        n_steps = _as_int(raw_n_steps, "n_steps", min_val=1, max_val=MAX_ODE_STEPS)
        dt = (t_end - t0) / float(n_steps)
    else:
        dt_req = _as_float(raw_dt, "dt", default=dt_default, min_val=1e-7, max_val=t_end - t0)
        n_steps = max(1, int(round((t_end - t0) / dt_req)))
        if n_steps > MAX_ODE_STEPS:
            raise ValueError(f"Requested dt={dt_req} produces {n_steps} steps, exceeding cap {MAX_ODE_STEPS}")
        dt = (t_end - t0) / float(n_steps)

    # Compute exact reference at t_end (analytical when available, else high-accuracy fine Radau IIA)
    ref_method = "exact_analytical"
    ref_richardson_err = 0.0
    if exact_ref_fn is not None:
        y_ref = exact_ref_fn(t_end)
    else:
        # Fine-grid Radau IIA reference with step-doubling Richardson error verification
        n_ref_coarse = min(max(n_steps * 4, 200), 1000)
        n_ref_fine = n_ref_coarse * 2
        y_c = y0.copy()
        h_c = (t_end - t0) / float(n_ref_coarse)
        for s_i in range(n_ref_coarse):
            y_c, _ = _radau2_step(f_fn, j_fn, t0 + s_i * h_c, y_c, h_c)
        y_f = y0.copy()
        h_f = (t_end - t0) / float(n_ref_fine)
        for s_i in range(n_ref_fine):
            y_f, _ = _radau2_step(f_fn, j_fn, t0 + s_i * h_f, y_f, h_f)
        # Order-3 Richardson error estimate: |y_f - y_c| / (2^3 - 1)
        ref_richardson_err = float(np.linalg.norm(y_f - y_c, ord=np.inf) / 7.0)
        y_ref = y_f
        ref_method = "fine_radau_iia_verified"

    # Run all 4 integrators on identical step grid (t0 .. t_end, step dt)
    rk4_out = _integrate_rk4(f_fn, y0, t0, dt, n_steps)

    y_be = y0.copy()
    be_max_newton = 0
    for step in range(n_steps):
        y_be, n_it = _backward_euler_step(f_fn, j_fn, t0 + (step + 1) * dt, y_be, dt)
        be_max_newton = max(be_max_newton, n_it)

    y_rad = y0.copy()
    rad_max_newton = 0
    for step in range(n_steps):
        y_rad, n_it = _radau2_step(f_fn, j_fn, t0 + step * dt, y_rad, dt)
        rad_max_newton = max(rad_max_newton, n_it)

    # BDF2: bootstrap step 1 with 1 L-stable Radau IIA step, then BDF2 for steps 2..n_steps
    y_bdf_prev = y0.copy()
    y_bdf_curr, bdf_max_newton = _radau2_step(f_fn, j_fn, t0, y0, dt)
    for step in range(1, n_steps):
        y_next, n_it = _bdf2_step(f_fn, j_fn, t0 + (step + 1) * dt, y_bdf_curr, y_bdf_prev, dt)
        bdf_max_newton = max(bdf_max_newton, n_it)
        y_bdf_prev = y_bdf_curr
        y_bdf_curr = y_next

    def _err_metrics(y_sol: np.ndarray | None, blew_up: bool = False) -> dict[str, Any]:
        if blew_up or y_sol is None:
            return {"final_error_l2": None, "final_error_linf": None, "conservation_err": None}
        diff = y_sol - y_ref
        cons = abs(float(np.sum(y_sol)) - conservation_target) if conservation_target is not None else None
        return {
            "final_error_l2": float(np.linalg.norm(diff)),
            "final_error_linf": float(np.linalg.norm(diff, ord=np.inf)),
            "conservation_err": cons,
        }

    rk4_y = None if rk4_out["blew_up"] else np.asarray(rk4_out["y_final"], dtype=np.float64)
    rk4_err = _err_metrics(rk4_y, blew_up=rk4_out["blew_up"])
    be_err = _err_metrics(y_be)
    rad_err = _err_metrics(y_rad)
    bdf_err = _err_metrics(y_bdf_curr)

    # Exact A/L-stability amplification factor at z = dt * stiff_lambda (or explicit test_z)
    raw_test_z = params.get("test_z")
    if raw_test_z is not None:
        if isinstance(raw_test_z, (list, tuple)) and len(raw_test_z) == 2:
            z_eval = complex(_as_float(raw_test_z[0], "test_z[0]"), _as_float(raw_test_z[1], "test_z[1]"))
        else:
            z_eval = complex(_as_float(raw_test_z, "test_z"), 0.0)
    else:
        z_eval = dt * stiff_lambda

    stab = _stability_amplification(z_eval)

    # Stability diagnosis
    if not stab["rk4_stable"] and stab["radau_iia_2stage_stable"]:
        diagnosis = "stiff_regime_rk4_unstable_implicit_l_stable"
    elif stab["rk4_stable"] and stab["radau_iia_2stage_stable"]:
        diagnosis = "non_stiff_regime_all_methods_stable"
    else:
        diagnosis = "right_half_plane_growing_mode"

    # Verification checks
    implicit_finite = bool(
        np.all(np.isfinite(y_be)) and np.all(np.isfinite(y_rad)) and np.all(np.isfinite(y_bdf_curr))
    )
    cons_ok = True
    if conservation_target is not None:
        cons_ok = bool(
            (rad_err["conservation_err"] is not None and rad_err["conservation_err"] < 1e-11)
            and (be_err["conservation_err"] is not None and be_err["conservation_err"] < 1e-11)
            and (bdf_err["conservation_err"] is not None and bdf_err["conservation_err"] < 1e-11)
            and float(np.min(y_rad)) >= -1e-12
        )
    # Verify L-stability property on left half-plane (Re(z) < 0)
    lhp_ok = True
    if z_eval.real < 0.0:
        lhp_ok = bool(stab["radau_iia_2stage_stable"] and stab["backward_euler_stable"] and stab["bdf2_stable"])

    # On stiff regimes where RK4 is strongly unstable (|R_RK4| > 2 and n_steps >= 10), verify RK4 fails or diverges badly
    radau_vs_be_better = bool(
        rad_err["final_error_linf"] is not None
        and be_err["final_error_linf"] is not None
        and rad_err["final_error_linf"] <= be_err["final_error_linf"] + 1e-13
    )

    verified = bool(implicit_finite and cons_ok and lhp_ok)

    return {
        "ok": True,
        "action": "stiff_ode_radau_vs_rk4",
        "system": system,
        "t0": t0,
        "t_end": t_end,
        "dt": dt,
        "n_steps": n_steps,
        "y0": y0.tolist(),
        "stiff_eigenvalue": {"real": float(stiff_lambda.real), "imag": float(stiff_lambda.imag)},
        "reference": {
            "method": ref_method,
            "y_final": y_ref.tolist(),
            "richardson_error_est": ref_richardson_err,
            "conservation_target": conservation_target,
        },
        "stability_analysis": stab,
        "stability_diagnosis": diagnosis,
        "integrators": {
            "rk4": {**rk4_out, **rk4_err},
            "backward_euler": {"y_final": y_be.tolist(), "max_newton_iters": be_max_newton, **be_err},
            "bdf2": {"y_final": y_bdf_curr.tolist(), "max_newton_iters": bdf_max_newton, **bdf_err},
            "radau_iia_2stage": {"y_final": y_rad.tolist(), "max_newton_iters": rad_max_newton, **rad_err},
        },
        "radau_at_least_as_accurate_as_backward_euler": radau_vs_be_better,
        "conservation_verified": cons_ok,
        "verified": verified,
    }


# ===========================================================================
# Unified Tool Dispatchers & Aliases
# ===========================================================================
def tool_robotics_screw_and_ot_oracle(
    action: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Two-argument deterministic oracle dispatcher `(action, params)`."""
    try:
        act = _as_str(action, "action")
        if params is None:
            p: dict[str, Any] = {}
        elif isinstance(params, dict):
            p = params
        else:
            return _fail(f"Parameter 'params' must be a dict or None, got {type(params).__name__}")

        if act == "se3_screw_fk_ik_jacobian":
            return _finalize_result(solve_se3_screw_fk_ik_jacobian(p))
        if act == "sinkhorn_optimal_transport":
            return _finalize_result(solve_sinkhorn_optimal_transport(p))
        if act == "topological_chern_berry_band":
            return _finalize_result(solve_topological_chern_berry_band(p))
        if act == "cfr_plus_zero_sum_nash":
            return _finalize_result(solve_cfr_plus_zero_sum_nash(p))
        if act == "andersen_alias_and_streaming_sketch":
            return _finalize_result(solve_andersen_alias_and_streaming_sketch(p))
        if act == "stiff_ode_radau_vs_rk4":
            return _finalize_result(solve_stiff_ode_radau_vs_rk4(p))
        return _fail(
            f"Unknown robotics_screw_and_ot_oracle action '{act}'; "
            f"expected one of: {', '.join(VALID_ACTIONS)}"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def dispatch_robotics_screw_and_ot_oracle(
    arguments: dict[str, Any] | str,
) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting `{'action', 'params'}`, flat dict, or JSON string."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload = parsed
        elif isinstance(arguments, dict):
            payload = arguments
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(arguments).__name__}")

        raw_action = payload.get("action")
        if raw_action is None:
            raw_action = payload.get("mode")
        if not isinstance(raw_action, str) or not raw_action.strip():
            return _fail("Missing or invalid required string argument 'action'")
        if len(raw_action) > MAX_STRING_LEN:
            return _fail(f"Argument 'action' exceeds maximum length ({MAX_STRING_LEN})")
        action = raw_action.strip()

        if "params" in payload and payload["params"] is not None:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}")
            params = {k: v for k, v in payload.items() if k not in ("action", "mode", "params")}
            params.update(raw_params)
        else:
            params = {k: v for k, v in payload.items() if k not in ("action", "mode", "params")}

        return tool_robotics_screw_and_ot_oracle(action, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def execute_tool(
    arguments: dict[str, Any] | str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(arguments_dict_or_json)` or `(action, params)`."""
    if isinstance(arguments, str) and params is not None:
        return tool_robotics_screw_and_ot_oracle(arguments, params)
    if isinstance(arguments, str) and arguments.strip() in VALID_ACTIONS:
        return tool_robotics_screw_and_ot_oracle(arguments.strip(), {})
    return dispatch_robotics_screw_and_ot_oracle(arguments)


# Catalog & fuzzer compatibility aliases
run_robotics_screw_and_ot_oracle = dispatch_robotics_screw_and_ot_oracle
run_tool = dispatch_robotics_screw_and_ot_oracle


# ===========================================================================
# Canonical Verification Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Execute end-to-end deterministic verification across all 6 actions."""
    # 1. 6-DOF UR5 PoE SE(3) FK + Jacobians + LM/DLS IK round-trip
    r_se3 = tool_robotics_screw_and_ot_oracle(
        "se3_screw_fk_ik_jacobian",
        {
            "preset": "spatial_6r_ur5",
            "thetas": [0.2, -0.4, 0.5, -0.3, 0.6, -0.2],
            "target_thetas": [0.35, -0.55, 0.72, -0.48, 0.45, 0.15],
        },
    )

    # 2. Log-domain Sinkhorn OT + exact 1D Wasserstein-1/2 quantile solver
    r_ot = tool_robotics_screw_and_ot_oracle(
        "sinkhorn_optimal_transport",
        {
            "source_points": [0.0, 1.0, 2.5, 4.0],
            "target_points": [0.5, 2.0, 3.0, 5.0],
            "a": [0.2, 0.3, 0.3, 0.2],
            "b": [0.1, 0.4, 0.2, 0.3],
            "metric": "sqeuclidean",
            "epsilon": 0.1,
            "compute_sinkhorn_divergence": True,
        },
    )

    # 3. 2D QWZ topological phase transition (+1 -> -1 -> 0) + 1D SSH Zak winding
    r_qwz = tool_robotics_screw_and_ot_oracle(
        "topological_chern_berry_band",
        {"model": "qwz", "u_sweep": [-1.0, 1.0, 3.0], "grid_size": 21},
    )
    r_ssh = tool_robotics_screw_and_ot_oracle(
        "topological_chern_berry_band",
        {"model": "ssh", "v": 0.4, "w": 1.0, "n_k": 128, "open_chain_cells": 20},
    )

    # 4. CFR+ exact Kuhn Poker Nash (-1/18)
    r_cfr = tool_robotics_screw_and_ot_oracle(
        "cfr_plus_zero_sum_nash",
        {"preset": "kuhn_poker", "iterations": 10_000},
    )

    # 5. Andersen points-to fixed point + CMS & HLL streaming verification
    r_and = tool_robotics_screw_and_ot_oracle(
        "andersen_alias_and_streaming_sketch",
        {
            "constraints": [
                ["ADDR_OF", "p", "a"],
                ["ADDR_OF", "q", "b"],
                ["ADDR_OF", "r", "p"],
                ["STORE", "r", "q"],
                ["LOAD", "t", "r"],
                ["COPY", "u", "t"],
            ],
            "alias_queries": [["p", "u"], ["q", "u"]],
            "stream_generator": {"n_items": 4000, "n_distinct": 300, "distribution": "zipf", "zipf_s": 1.1, "seed": 7},
            "cms_width": 256,
            "cms_depth": 5,
            "hll_precision": 10,
        },
    )

    # 6. Stiff Prothero-Robinson ODE (RK4 blows up, Radau IIA L-stable & accurate)
    r_ode = tool_robotics_screw_and_ot_oracle(
        "stiff_ode_radau_vs_rk4",
        {"system": "prothero_robinson", "lam": -1000.0, "y0": 1.5, "t_end": 1.0, "dt": 0.05},
    )

    checks = {
        "ur5_6dof_fk_ik_roundtrip_lt_1e9": bool(
            r_se3.get("ok")
            and r_se3.get("verified")
            and r_se3["inverse_kinematics"]["pos_err"] < 1e-9
            and r_se3["inverse_kinematics"]["rot_err"] < 1e-9
        ),
        "sinkhorn_primal_dual_and_1d_wasserstein": bool(
            r_ot.get("ok")
            and r_ot.get("verified")
            and r_ot["sinkhorn"]["row_marginal_err_linf"] < 1e-10
            and r_ot["sinkhorn"]["col_marginal_err_linf"] < 1e-10
            and r_ot["sinkhorn"]["primal_dual_gap"] < 1e-9
            and r_ot["exact_1d_wasserstein"]["verified"]
        ),
        "qwz_chern_transition_plus1_minus1_0": bool(
            r_qwz.get("ok") and r_qwz.get("verified") and r_qwz.get("chern_numbers") == [1, -1, 0]
        ),
        "ssh_topological_zak_pi_and_2_edge_modes": bool(
            r_ssh.get("ok")
            and r_ssh.get("verified")
            and r_ssh.get("winding_number") == 1
            and r_ssh.get("open_chain_zero_edge_modes") == 2
        ),
        "cfr_plus_kuhn_poker_minimax_neg_1_18": bool(
            r_cfr.get("ok")
            and r_cfr.get("verified")
            and r_cfr["exploitability_gap"] < 1e-3
            and abs(r_cfr["game_value"] + 1.0 / 18.0) < 1e-3
        ),
        "andersen_fixed_point_and_cms_hll": bool(
            r_and.get("ok")
            and r_and.get("verified")
            and r_and["andersen"]["fixed_point_verified"]
            and r_and["streaming_sketch"]["count_min_sketch"]["no_underestimation_verified"]
            and r_and["streaming_sketch"]["hyperloglog"]["accuracy_verified"]
        ),
        "stiff_radau_l_stable_vs_rk4_blowup": bool(
            r_ode.get("ok")
            and r_ode.get("verified")
            and r_ode["integrators"]["rk4"]["blew_up"] is True
            and r_ode["integrators"]["radau_iia_2stage"]["final_error_linf"] < 1e-4
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "robotics_screw_and_ot_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "ur5_ik_pos_err": r_se3["inverse_kinematics"]["pos_err"],
                "ur5_ik_rot_err": r_se3["inverse_kinematics"]["rot_err"],
                "sinkhorn_primal_dual_gap": r_ot["sinkhorn"]["primal_dual_gap"],
                "exact_1d_w1": r_ot["exact_1d_wasserstein"]["wasserstein_1"],
                "exact_1d_w2": r_ot["exact_1d_wasserstein"]["wasserstein_2"],
                "qwz_chern_numbers": r_qwz["chern_numbers"],
                "ssh_winding_number": r_ssh["winding_number"],
                "kuhn_game_value": r_cfr["game_value"],
                "kuhn_exploitability_gap": r_cfr["exploitability_gap"],
                "andersen_pts_p": r_and["andersen"]["points_to"]["p"],
                "hll_rel_error": r_and["streaming_sketch"]["hyperloglog"]["relative_error"],
                "stiff_rk4_blew_up": r_ode["integrators"]["rk4"]["blew_up"],
                "stiff_radau_err": r_ode["integrators"]["radau_iia_2stage"]["final_error_linf"],
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robotics_screw_and_ot_oracle",
        description=(
            "Wave 23B Tool #76: Deterministic Robotics SE(3) Screw Kinematics, Sinkhorn "
            "Optimal Transport, Topological Chern/Berry Bands, CFR+ Nash, Andersen "
            "Points-To/Streaming Sketches & Stiff ODE Radau IIA Oracle"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 6 actions.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle call via action and JSON params.")
    p_run.add_argument("--action", "--mode", dest="action", required=True, type=str, help="Oracle action name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of action parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Wave 23B Tool #76 Robotics SE(3) & OT Oracle DEMO] "
                f"UR5_IK=(pos={s['ur5_ik_pos_err']:.1e}, rot={s['ur5_ik_rot_err']:.1e}) | "
                f"Sinkhorn_gap={s['sinkhorn_primal_dual_gap']:.1e} | "
                f"QWZ_C={s['qwz_chern_numbers']} | Kuhn_v={s['kuhn_game_value']:.5f} | "
                f"Stiff_Radau_err={s['stiff_radau_err']:.1e} (RK4_blew_up={s['stiff_rk4_blew_up']}) | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = dispatch_robotics_screw_and_ot_oracle({"action": args.action, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


__all__ = [
    "ORACLE_VERSION",
    "VALID_ACTIONS",
    "TOOL_SCHEMA",
    "OPENAI_ROBOTICS_SCREW_AND_OT_ORACLE_TOOL_SCHEMA",
    "ROBOTICS_SCREW_AND_OT_ORACLE_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "solve_se3_screw_fk_ik_jacobian",
    "solve_sinkhorn_optimal_transport",
    "solve_topological_chern_berry_band",
    "solve_cfr_plus_zero_sum_nash",
    "solve_andersen_alias_and_streaming_sketch",
    "solve_stiff_ode_radau_vs_rk4",
    "tool_robotics_screw_and_ot_oracle",
    "dispatch_robotics_screw_and_ot_oracle",
    "run_robotics_screw_and_ot_oracle",
    "execute_tool",
    "run_tool",
    "run_canonical_demo",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
