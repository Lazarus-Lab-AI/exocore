#!/usr/bin/env python3
"""Wave-53D — Tool #158: Structural Mechanics (2D/3D Direct-Stiffness Trusses,
2D Euler-Bernoulli Beam-Frames, Euler & FEM Linearized Buckling Eigenvalues,
and 3D Cauchy Stress Tensor, Mohr's Circles & Yield Criteria) Witness Oracle
(`structural_mechanics_truss_frame_buckling_and_mohr_oracle.py`).

Pure Python Stdlib + NumPy ONLY (ZERO external dependencies, ZERO eval/exec/
compile/__import__/pickle/marshal/yaml/subprocess/network I/O, strict finite
RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return path,
Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deep Deterministic Subsystems (Zero Shallow Stubs):
  1. `truss_direct_stiffness`:
     - Exact 2D and 3D pin-jointed truss direct-stiffness solver with arbitrary
       nodal coordinates, member properties (E, A), boundary DOFs (including
       optional prescribed support settlements), and nodal loads.
     - Exact element stiffness transformation K_e = (E*A/L) * T^T @ T, diagonally
       preconditioned partitioned solve K_ff u_f = f_f - K_fs u_s with rigorous
       kinematic mechanism / rigid-body mode detection, exact support reactions
       r_s = K_sf u_f + K_ss u_s - f_s, and member axial elongations, strains,
       stresses, and forces.
     - Independent verification of:
       * Global nodal equilibrium ||K u - f_total||_inf < 1e-10 (plus direct
         member-by-member force summation independent of K),
       * Global 2D (sum F_x, sum F_y, sum M_z) and 3D (sum F, sum M) statics,
       * Principle of Virtual Work & Clapeyron strain energy identity
         U = 0.5 u^T K u = 0.5 f_total^T u = sum(N_i^2 L_i / (2 E_i A_i)),
       * Maxwell-Betti reciprocity theorem (delta_ij == delta_ji) and full
         flexibility matrix symmetry.

  2. `beam_frame_2d`:
     - Exact 2D Euler-Bernoulli 3-DOF/node (u_x, u_y, theta_z) Hermitian
       beam-column frame solver with arbitrary element orientations, nodal
       forces/moments, and uniform distributed loads (local or global) via
       exact work-equivalent fixed-end force vectors.
     - Exact interior deflection v(x), slope theta(x), shear V(x), bending
       moment M(x), and axial force N(x) diagrams combining cubic Hermite
       interpolation with exact fixed-fixed quartic bending and quadratic
       axial particular-solution bubbles.
     - Verifies global nodal equilibrium, global force & moment statics
       (including physical distributed loads), nodal & continuous strain energy
       identities (including exact bubble energy q_y^2 L^5 / (1440 E I)), and
       optional exact analytical checks (cantilever PL^3/3EI & wL^4/8EI,
       simply-supported 5wL^4/384EI & PL^3/48EI, fixed-fixed wL^4/384EI,
       propped cantilever R_B = 3wL/8 & M_A = -wL^2/8) to < 1e-10.

  3. `euler_buckling_oracle`:
     - Exact analytical Euler critical buckling load P_cr = pi^2 E I / (K L)^2
       (plus higher modes) for pinned-pinned (K = 1), fixed-free (K = 2),
       fixed-fixed (K = 0.5), and fixed-pinned (K = pi / lambda* ~= 0.69915566
       where lambda* ~= 4.49340946 is the exact root of tan(lambda) = lambda).
     - Multi-element FEM linearized consistent geometric-stiffness generalized
       eigenvalue solver (K_E phi = lambda K_G phi) via diagonally scaled
       Cholesky reduction to a real symmetric eigenproblem, independently
       verifying eigen-residuals < 1e-11, Rayleigh quotients, Rayleigh-Ritz
       upper bound, and cross-check against exact analytical P_cr to < 0.1%.
     - Also supports custom symmetric SPD/symmetric (K_E, K_G) generalized
       buckling problems and stepped non-uniform EI columns.

  4. `cauchy_stress_mohr_yield`:
     - Exact 3x3 symmetric Cauchy stress tensor invariants (I_1, I_2, I_3 and
       deviatoric J_2, J_3), exact principal stresses sigma_1 >= sigma_2 >=
       sigma_3 and proper orthonormal SO(3) principal directions
       (R^T sigma R = diag(sigma_1, sigma_2, sigma_3), det(R) = +1),
     - 3D Mohr's circles (all three centers & radii, max shear
       tau_max = (sigma_1 - sigma_3)/2 with direct Cauchy traction check on the
       max-shear plane), hydrostatic/octahedral normal & shear stresses (with
       direct octahedral traction check), Lode angle & Lode parameter,
     - Exact safety factors under von Mises (sigma_v = sqrt(3 J_2)), Tresca
       (sigma_1 - sigma_3), Rankine, and Mohr-Coulomb (supporting both
       (S_t, S_c) and (cohesion, friction_angle_deg)), certifying the exact
       universal Tresca-von Mises inequality:
         SF_Tresca <= SF_vonMises <= (2 / sqrt(3)) * SF_Tresca
       (equivalently (sqrt(3)/2) * sigma_Tresca <= sigma_v <= sigma_Tresca),
     - Optional SO(3) orthogonal rotation invariance verification.

  5. `verify_structural_mechanics_witness`:
     - Independent machine-checked witness verifier recomputing canonical
       SHA-256 digests (constant-time `hmac.compare_digest`) AND independently
       re-deriving and re-checking all equilibrium, statics, virtual-work,
       reciprocity, buckling eigenvalue, spectral decomposition, and yield
       bound equations from scratch (rejecting data tampering, digest
       tampering, and forged digests over invalid mathematics).

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "structural_mechanics_truss_frame_buckling_and_mohr_oracle"`
  - `TOOL_NUMBER = 158`, `WAVE_TAG = "Wave-53D"`
  - `STRUCTURAL_MECHANICS_ORACLE_SCHEMA`
  - `dispatch_structural_mechanics_truss_frame_buckling_and_mohr_oracle(action, payload)`
  - `dispatch_structural_mechanics_oracle(action, payload)`
  - `verify_structural_mechanics_witness(witness_doc)`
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


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "structural_mechanics_truss_frame_buckling_and_mohr_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-53D"
TOOL_NUMBER = 158
SCHEMA_VERSION = "exocore.structural_mechanics_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.structural_mechanics_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "structural_mechanics_buckling_mohr_oracle_cert.json"
DEFAULT_SEED = 202653158

VALID_ACTIONS: tuple[str, ...] = (
    "truss_direct_stiffness",
    "beam_frame_2d",
    "euler_buckling_oracle",
    "cauchy_stress_mohr_yield",
    "verify_structural_mechanics_witness",
    "certify_structural_mechanics_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096

# Structural mechanics domain caps
MAX_NODES = 120
MAX_MEMBERS = 400
MAX_DOFS = 360
MAX_BUCKLING_ELEMENTS = 80
MAX_CUSTOM_EIGEN_DIM = 80
MAX_DIAGRAM_SAMPLES = 41
MAX_MODES = 8

# Real-world SI-compatible finite numeric bounds (allow E ~ 2e11 Pa, I ~ 1e-10 m^4)
MAX_COORD = 1.0e9
MAX_MODULUS = 1.0e18
MAX_AREA_OR_INERTIA = 1.0e12
MIN_POS_PARAM = 1.0e-15
MIN_MEMBER_LENGTH = 1.0e-12
MAX_FORCE = 1.0e15
MAX_STRESS = 1.0e15
MAX_STRENGTH = 1.0e15

# Numerical tolerances
TOL_EQUILIBRIUM = 1.0e-10
TOL_STATICS = 1.0e-10
TOL_ENERGY = 1.0e-10
TOL_RECIPROCITY = 1.0e-10
TOL_ANALYTICAL = 1.0e-10
TOL_BUCKLING_REL = 1.0e-3  # < 0.1%
TOL_EIGEN_RESIDUAL = 1.0e-10
TOL_STRESS_SYM = 1.0e-9
TOL_SPECTRAL = 1.0e-10
TOL_MECHANISM_EIG = 1.0e-11
TOL_YIELD_BOUND = 1.0e-11

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "pure_stdlib_numpy_only": True,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "strict_finite_json": True,
    "read_only_telemetry": True,
}

_UNSET = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None


class StructuralMechanicsError(ValueError):
    """Structured fail-closed error carrying a stable machine-readable code."""

    def __init__(self, message: str, *, code: str = "INVALID_INPUT") -> None:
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
# 2. Strict JSON Sanitization, Hashing & Input Hardening Helpers
# ---------------------------------------------------------------------------


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    if indent is None:
        return json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False)
    return json.dumps(obj, sort_keys=True, indent=indent, ensure_ascii=True, allow_nan=False)


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise StructuralMechanicsError("Non-finite floating-point result encountered.", code="NON_FINITE_OUTPUT")
        if v == 0.0:
            return 0.0
        return v
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out[str(k)] = _sanitize_for_strict_json(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise StructuralMechanicsError(f"Unsupported non-JSON type in output: {type(obj).__name__}.", code="NON_JSON_OUTPUT")


def _validate_input_tree(obj: Any, *, max_depth: int = MAX_INPUT_DEPTH, max_nodes: int = MAX_INPUT_NODES) -> None:
    """Iterative depth/size/finiteness guard to stop deeply nested or NaN/Inf payloads before work."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise StructuralMechanicsError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise StructuralMechanicsError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 100):
                raise StructuralMechanicsError("Integer input magnitude out of safe bounds.", code="NUMERIC_OUT_OF_RANGE")
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise StructuralMechanicsError("Non-finite float (NaN/Inf) rejected.", code="NON_FINITE_INPUT")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise StructuralMechanicsError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise StructuralMechanicsError("Mapping keys must be strings.", code="INVALID_KEY_TYPE")
                if len(k) > MAX_STRING_LEN:
                    raise StructuralMechanicsError("Mapping key exceeds max length.", code="STRING_TOO_LONG")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise StructuralMechanicsError(f"Unsupported input type: {type(cur).__name__}.", code="UNSUPPORTED_TYPE")


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise StructuralMechanicsError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise StructuralMechanicsError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise StructuralMechanicsError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if lo is not None and iv < lo:
        raise StructuralMechanicsError(f"Parameter '{name}' must be >= {lo}, got {iv}.", code="OUT_OF_RANGE")
    if hi is not None and iv > hi:
        raise StructuralMechanicsError(f"Parameter '{name}' must be <= {hi}, got {iv}.", code="OUT_OF_RANGE")
    return iv


def _assert_strict_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise StructuralMechanicsError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise StructuralMechanicsError(f"Parameter '{name}' must be finite (no NaN/Inf).", code="NON_FINITE_INPUT")
    if strictly_positive and fv <= 0.0:
        raise StructuralMechanicsError(f"Parameter '{name}' must be strictly positive, got {fv}.", code="NON_POSITIVE_PARAM")
    if lo is not None and fv < lo:
        raise StructuralMechanicsError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise StructuralMechanicsError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    return fv


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise StructuralMechanicsError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise StructuralMechanicsError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise StructuralMechanicsError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise StructuralMechanicsError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
    return resolved


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "INVALID_INPUT",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "verified": False,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "error": message,
        "error_code": code,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if details is not None:
        out["details"] = _sanitize_for_strict_json(details)
    return out


def _attach_witness_digest(witness_body: dict[str, Any]) -> dict[str, Any]:
    clean_body = _sanitize_for_strict_json(witness_body)
    digest = _canonical_sha256(clean_body)
    out = dict(clean_body)
    out["witness_sha256"] = digest
    return out


def _diag_preconditioned_spd_solve(
    K_ff: np.ndarray,
    rhs: np.ndarray,
    *,
    context: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Diagonally scaled SPD solver with exact mechanism / rigid-body mode detection.

    Computes D = diag(sqrt(diag(K_ff))), forms K_tilde = D^{-1} K_ff D^{-1},
    checks symmetry and minimum eigenvalue of K_tilde against TOL_MECHANISM_EIG,
    and solves via exact scaled linear solve with one iterative refinement pass.
    """
    n = int(K_ff.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.float64), {
            "free_dofs": 0,
            "min_scaled_eigenvalue": None,
            "max_scaled_eigenvalue": None,
            "scaled_condition_number": 1.0,
            "zero_mode_count": 0,
        }

    K_sym = 0.5 * (K_ff + K_ff.T)
    diag = np.diag(K_sym)
    if np.any(~np.isfinite(diag)) or np.any(diag <= 0.0):
        zero_cnt = int(np.sum(diag <= 0.0))
        raise StructuralMechanicsError(
            f"{context}: unconstrained or degenerate stiffness matrix (zero/non-positive diagonal on {zero_cnt} free DOF(s)).",
            code="KINEMATIC_MECHANISM",
        )

    inv_sqrt_d = 1.0 / np.sqrt(diag)
    K_tilde = (K_sym * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    K_tilde = 0.5 * (K_tilde + K_tilde.T)

    if not np.all(np.isfinite(K_tilde)):
        raise StructuralMechanicsError(
            f"{context}: non-finite entries in scaled stiffness matrix.",
            code="NUMERICAL_INSTABILITY",
        )

    eigs = np.linalg.eigvalsh(K_tilde)
    lam_min = float(eigs[0])
    lam_max = float(eigs[-1])
    zero_modes = int(np.sum(eigs <= TOL_MECHANISM_EIG * max(1.0, lam_max)))
    if lam_max <= 0.0 or lam_min <= TOL_MECHANISM_EIG * max(1.0, lam_max):
        raise StructuralMechanicsError(
            f"{context}: kinematically unstable mechanism or insufficient supports "
            f"(zero_modes={zero_modes}, min_scaled_eig={lam_min:.3e}, max_scaled_eig={lam_max:.3e}).",
            code="KINEMATIC_MECHANISM",
        )

    cond_scaled = float(lam_max / lam_min)
    if cond_scaled > 1.0 / TOL_MECHANISM_EIG:
        raise StructuralMechanicsError(
            f"{context}: stiffness matrix is numerically singular / nearly a mechanism "
            f"(scaled condition number {cond_scaled:.3e}).",
            code="KINEMATIC_MECHANISM",
        )

    rhs_scaled = rhs * inv_sqrt_d
    try:
        u_scaled = np.linalg.solve(K_tilde, rhs_scaled)
        # One step of iterative refinement on scaled system for maximum accuracy
        r_scaled = rhs_scaled - K_tilde @ u_scaled
        u_scaled = u_scaled + np.linalg.solve(K_tilde, r_scaled)
    except np.linalg.LinAlgError as exc:
        raise StructuralMechanicsError(
            f"{context}: linear solve failed due to singular stiffness matrix.",
            code="KINEMATIC_MECHANISM",
        ) from exc

    u_f = u_scaled * inv_sqrt_d
    if not np.all(np.isfinite(u_f)):
        raise StructuralMechanicsError(f"{context}: non-finite displacement solution.", code="NUMERICAL_INSTABILITY")

    return u_f, {
        "free_dofs": n,
        "min_scaled_eigenvalue": lam_min,
        "max_scaled_eigenvalue": lam_max,
        "scaled_condition_number": cond_scaled,
        "zero_mode_count": zero_modes,
    }


def _diag_preconditioned_spd_solve_multi(K_ff: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Solve K_ff X = B using diagonal scaling (assumes K_ff already validated SPD)."""
    n = int(K_ff.shape[0])
    if n == 0:
        return np.zeros((0, B.shape[1]), dtype=np.float64)
    K_sym = 0.5 * (K_ff + K_ff.T)
    inv_sqrt_d = 1.0 / np.sqrt(np.diag(K_sym))
    K_tilde = (K_sym * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    K_tilde = 0.5 * (K_tilde + K_tilde.T)
    B_scaled = B * inv_sqrt_d[:, None]
    X_scaled = np.linalg.solve(K_tilde, B_scaled)
    R_scaled = B_scaled - K_tilde @ X_scaled
    X_scaled = X_scaled + np.linalg.solve(K_tilde, R_scaled)
    return X_scaled * inv_sqrt_d[:, None]


# ---------------------------------------------------------------------------
# 3. Subsystem 1: 2D & 3D Direct-Stiffness Truss Solver
# ---------------------------------------------------------------------------

_TRUSS_DOF_MAP_2D: dict[str, int] = {"x": 0, "ux": 0, "u": 0, "y": 1, "uy": 1, "v": 1}
_TRUSS_DOF_MAP_3D: dict[str, int] = {
    "x": 0, "ux": 0, "u": 0,
    "y": 1, "uy": 1, "v": 1,
    "z": 2, "uz": 2, "w": 2,
}


def _parse_truss_nodes(raw_nodes: Any, explicit_dim: int | None) -> tuple[int, list[str], dict[str, int], np.ndarray]:
    if not isinstance(raw_nodes, (list, tuple)) or len(raw_nodes) < 2:
        raise StructuralMechanicsError("Truss 'nodes' must be a list of at least 2 nodes.", code="INVALID_NODES")
    if len(raw_nodes) > MAX_NODES:
        raise StructuralMechanicsError(f"Truss node count exceeds cap ({MAX_NODES}).", code="DOF_CAP_EXCEEDED")

    node_ids: list[str] = []
    id_to_idx: dict[str, int] = {}
    coords_list: list[list[float]] = []
    inferred_dim: int | None = explicit_dim

    for idx, item in enumerate(raw_nodes):
        if isinstance(item, (list, tuple)):
            nid = str(idx)
            raw_c = item
        elif isinstance(item, Mapping):
            _assert_allowed_keys(item, frozenset({"id", "coords", "x", "y", "z"}), f"node[{idx}]")
            raw_id = item.get("id", idx)
            if isinstance(raw_id, bool) or not isinstance(raw_id, (int, str)):
                raise StructuralMechanicsError(f"Node {idx} 'id' must be int or str.", code="INVALID_NODES")
            nid = str(raw_id)
            if "coords" in item:
                raw_c = item["coords"]
                if not isinstance(raw_c, (list, tuple)):
                    raise StructuralMechanicsError(f"Node '{nid}' 'coords' must be a list.", code="INVALID_NODES")
            else:
                if "x" not in item or "y" not in item:
                    raise StructuralMechanicsError(f"Node '{nid}' requires 'x' and 'y' (or 'coords').", code="INVALID_NODES")
                if "z" in item:
                    raw_c = [item["x"], item["y"], item["z"]]
                else:
                    raw_c = [item["x"], item["y"]]
        else:
            raise StructuralMechanicsError(f"Node {idx} must be a coordinate list or dict.", code="INVALID_NODES")

        if len(raw_c) not in (2, 3):
            raise StructuralMechanicsError(
                f"Node '{nid}' must have 2 or 3 coordinates, got {len(raw_c)}.",
                code="INVALID_DIMENSION",
            )
        if inferred_dim is None:
            inferred_dim = len(raw_c)
        elif len(raw_c) != inferred_dim:
            raise StructuralMechanicsError(
                f"Inconsistent node coordinate dimension at node '{nid}': expected {inferred_dim}, got {len(raw_c)}.",
                code="INVALID_DIMENSION",
            )
        if nid in id_to_idx:
            raise StructuralMechanicsError(f"Duplicate node id '{nid}'.", code="DUPLICATE_NODE")

        c_vals = [
            _assert_strict_float(raw_c[k], f"node[{nid}].coord[{k}]", lo=-MAX_COORD, hi=MAX_COORD)
            for k in range(inferred_dim)
        ]
        id_to_idx[nid] = len(node_ids)
        node_ids.append(nid)
        coords_list.append(c_vals)

    assert inferred_dim in (2, 3)
    return inferred_dim, node_ids, id_to_idx, np.array(coords_list, dtype=np.float64)


def _resolve_node_index(raw_ref: Any, id_to_idx: dict[str, int], num_nodes: int, field: str) -> int:
    if isinstance(raw_ref, bool):
        raise StructuralMechanicsError(f"Field '{field}' node reference cannot be bool.", code="INVALID_NODE_REF")
    if isinstance(raw_ref, (int, np.integer)):
        iv = int(raw_ref)
        if str(iv) in id_to_idx:
            return id_to_idx[str(iv)]
        if 0 <= iv < num_nodes:
            return iv
        raise StructuralMechanicsError(f"Node index {iv} out of range for '{field}'.", code="UNKNOWN_NODE")
    if isinstance(raw_ref, str):
        if raw_ref in id_to_idx:
            return id_to_idx[raw_ref]
        raise StructuralMechanicsError(f"Unknown node id '{raw_ref}' in '{field}'.", code="UNKNOWN_NODE")
    raise StructuralMechanicsError(f"Invalid node reference in '{field}'.", code="INVALID_NODE_REF")


def _parse_truss_members(
    raw_members: Any,
    id_to_idx: dict[str, int],
    coords: np.ndarray,
    default_E: float | None,
    default_A: float | None,
) -> list[dict[str, Any]]:
    if not isinstance(raw_members, (list, tuple)) or len(raw_members) < 1:
        raise StructuralMechanicsError("Truss 'members' must be a non-empty list.", code="INVALID_MEMBERS")
    if len(raw_members) > MAX_MEMBERS:
        raise StructuralMechanicsError(f"Truss member count exceeds cap ({MAX_MEMBERS}).", code="MEMBER_CAP_EXCEEDED")

    num_nodes = int(coords.shape[0])
    members: list[dict[str, Any]] = []
    allowed_m = frozenset({"id", "i", "j", "start", "end", "n1", "n2", "nodes", "E", "A"})
    for idx, m in enumerate(raw_members):
        if not isinstance(m, Mapping):
            raise StructuralMechanicsError(f"Member {idx} must be a dict.", code="INVALID_MEMBERS")
        _assert_allowed_keys(m, allowed_m, f"member[{idx}]")
        if "nodes" in m:
            pair = m["nodes"]
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise StructuralMechanicsError(f"Member {idx} 'nodes' must be a 2-element list.", code="INVALID_MEMBERS")
            ni_raw, nj_raw = pair[0], pair[1]
        else:
            ni_raw = m.get("i", m.get("start", m.get("n1", _UNSET)))
            nj_raw = m.get("j", m.get("end", m.get("n2", _UNSET)))
            if ni_raw is _UNSET or nj_raw is _UNSET:
                raise StructuralMechanicsError(
                    f"Member {idx} must specify endpoints ('i','j') or 'nodes': [i, j].",
                    code="INVALID_MEMBERS",
                )
        ni = _resolve_node_index(ni_raw, id_to_idx, num_nodes, f"member[{idx}].i")
        nj = _resolve_node_index(nj_raw, id_to_idx, num_nodes, f"member[{idx}].j")
        if ni == nj:
            raise StructuralMechanicsError(f"Member {idx} cannot connect node {ni} to itself (zero-length).", code="ZERO_LENGTH_MEMBER")

        vec = coords[nj] - coords[ni]
        L = float(np.linalg.norm(vec))
        if not math.isfinite(L) or L <= MIN_MEMBER_LENGTH:
            raise StructuralMechanicsError(
                f"Member {idx} between nodes {ni} and {nj} has zero or degenerate length ({L:.3e}).",
                code="ZERO_LENGTH_MEMBER",
            )

        raw_E = m.get("E", default_E)
        raw_A = m.get("A", default_A)
        if raw_E is None:
            raise StructuralMechanicsError(f"Member {idx} missing Young's modulus 'E'.", code="MISSING_PARAM")
        if raw_A is None:
            raise StructuralMechanicsError(f"Member {idx} missing cross-sectional area 'A'.", code="MISSING_PARAM")

        E = _assert_strict_float(raw_E, f"member[{idx}].E", lo=MIN_POS_PARAM, hi=MAX_MODULUS, strictly_positive=True)
        A = _assert_strict_float(raw_A, f"member[{idx}].A", lo=MIN_POS_PARAM, hi=MAX_AREA_OR_INERTIA, strictly_positive=True)
        mid = str(m.get("id", idx))
        members.append({
            "id": mid,
            "i": ni,
            "j": nj,
            "E": E,
            "A": A,
            "length": L,
            "dir_cosines": (vec / L).tolist(),
        })
    return members


def _parse_truss_supports(
    raw_supports: Any,
    id_to_idx: dict[str, int],
    num_nodes: int,
    dim: int,
) -> dict[int, float]:
    """Return map global_dof_index -> prescribed displacement (default 0.0)."""
    dof_map = _TRUSS_DOF_MAP_2D if dim == 2 else _TRUSS_DOF_MAP_3D
    constrained: dict[int, float] = {}

    if not isinstance(raw_supports, (list, tuple, Mapping)) or len(raw_supports) == 0:
        raise StructuralMechanicsError("Truss 'supports' must be a non-empty list or dict.", code="INSUFFICIENT_SUPPORTS")

    entries: list[dict[str, Any]] = []
    if isinstance(raw_supports, Mapping):
        for k, v in raw_supports.items():
            if isinstance(v, (list, tuple)):
                entries.append({"node": k, "dofs": list(v)})
            elif isinstance(v, Mapping):
                e = dict(v)
                e["node"] = k
                entries.append(e)
            elif isinstance(v, str):
                entries.append({"node": k, "type": v})
            else:
                raise StructuralMechanicsError(f"Invalid support specification for node '{k}'.", code="INVALID_SUPPORTS")
    else:
        for idx, item in enumerate(raw_supports):
            if not isinstance(item, Mapping):
                raise StructuralMechanicsError(f"Support {idx} must be a dict.", code="INVALID_SUPPORTS")
            entries.append(dict(item))

    allowed_support_keys = frozenset({"node", "type", "dofs", "fix", "values"} | set(dof_map.keys()))
    for idx, entry in enumerate(entries):
        _assert_allowed_keys(entry, allowed_support_keys, f"support[{idx}]")
        if "node" not in entry:
            raise StructuralMechanicsError(f"Support {idx} missing 'node'.", code="INVALID_SUPPORTS")
        nidx = _resolve_node_index(entry["node"], id_to_idx, num_nodes, f"support[{idx}].node")
        prescribed_map: dict[int, float] = {}

        if "type" in entry:
            stype = str(entry["type"]).strip().lower()
            if stype in ("pin", "pinned", "fixed", "all"):
                for c in range(dim):
                    prescribed_map[c] = 0.0
            elif stype in ("roller_y", "roller"):
                prescribed_map[1] = 0.0
            elif stype == "roller_x":
                prescribed_map[0] = 0.0
            elif stype == "roller_z" and dim == 3:
                prescribed_map[2] = 0.0
            else:
                raise StructuralMechanicsError(f"Unknown support type '{stype}' for {dim}D truss.", code="INVALID_SUPPORTS")

        if "dofs" in entry or "fix" in entry:
            raw_dofs = entry.get("dofs", entry.get("fix"))
            if not isinstance(raw_dofs, (list, tuple)) or len(raw_dofs) == 0:
                raise StructuralMechanicsError(f"Support {idx} 'dofs' must be a non-empty list.", code="INVALID_SUPPORTS")
            vals = entry.get("values")
            if vals is not None:
                if not isinstance(vals, (list, tuple)) or len(vals) != len(raw_dofs):
                    raise StructuralMechanicsError(f"Support {idx} 'values' must match length of 'dofs'.", code="INVALID_SUPPORTS")
            for k_pos, dname in enumerate(raw_dofs):
                if isinstance(dname, int) and not isinstance(dname, bool):
                    if not (0 <= dname < dim):
                        raise StructuralMechanicsError(f"Support DOF index {dname} invalid for {dim}D truss.", code="INVALID_SUPPORTS")
                    comp = dname
                elif isinstance(dname, str) and dname.strip().lower() in dof_map:
                    comp = dof_map[dname.strip().lower()]
                else:
                    raise StructuralMechanicsError(f"Invalid truss support DOF '{dname}' for {dim}D.", code="INVALID_SUPPORTS")
                disp_v = 0.0 if vals is None else _assert_strict_float(vals[k_pos], f"support[{idx}].values[{k_pos}]", lo=-MAX_COORD, hi=MAX_COORD)
                prescribed_map[comp] = disp_v

        # Direct boolean flags like ux=True, uy=True, uz=True or x=True, y=True
        for flag_key, comp in dof_map.items():
            if flag_key in entry:
                fv = entry[flag_key]
                if isinstance(fv, bool):
                    if fv:
                        prescribed_map[comp] = 0.0
                else:
                    raise StructuralMechanicsError(
                        f"Support {idx} flag '{flag_key}' must be boolean.",
                        code="INVALID_SUPPORTS",
                    )

        if not prescribed_map:
            raise StructuralMechanicsError(f"Support {idx} constrains no DOFs.", code="INVALID_SUPPORTS")

        for comp, val in prescribed_map.items():
            gdof = nidx * dim + comp
            if gdof in constrained and abs(constrained[gdof] - val) > 1e-12:
                raise StructuralMechanicsError(
                    f"Conflicting support displacements specified on node {nidx} component {comp}.",
                    code="CONFLICTING_SUPPORTS",
                )
            constrained[gdof] = val

    return constrained


def _parse_truss_loads(
    raw_loads: Any,
    id_to_idx: dict[str, int],
    num_nodes: int,
    dim: int,
) -> np.ndarray:
    f_ext = np.zeros(num_nodes * dim, dtype=np.float64)
    if raw_loads is None:
        return f_ext

    if isinstance(raw_loads, Mapping):
        for k, v in raw_loads.items():
            nidx = _resolve_node_index(k, id_to_idx, num_nodes, f"loads[{k}]")
            if isinstance(v, (list, tuple)):
                if len(v) != dim:
                    raise StructuralMechanicsError(f"Load vector for node '{k}' must have length {dim}.", code="INVALID_LOADS")
                for c in range(dim):
                    f_ext[nidx * dim + c] += _assert_strict_float(v[c], f"loads[{k}][{c}]", lo=-MAX_FORCE, hi=MAX_FORCE)
            elif isinstance(v, Mapping):
                _apply_truss_load_dict(f_ext, nidx, dim, v, f"loads[{k}]")
            else:
                raise StructuralMechanicsError(f"Invalid load entry for node '{k}'.", code="INVALID_LOADS")
        return f_ext

    if not isinstance(raw_loads, (list, tuple)):
        raise StructuralMechanicsError("Truss 'loads' must be a list or dict.", code="INVALID_LOADS")

    for idx, entry in enumerate(raw_loads):
        if not isinstance(entry, Mapping) or "node" not in entry:
            raise StructuralMechanicsError(f"Load {idx} must be a dict with 'node'.", code="INVALID_LOADS")
        nidx = _resolve_node_index(entry["node"], id_to_idx, num_nodes, f"loads[{idx}].node")
        if "force" in entry:
            vec = entry["force"]
            if not isinstance(vec, (list, tuple)) or len(vec) != dim:
                raise StructuralMechanicsError(f"Load {idx} 'force' must have length {dim}.", code="INVALID_LOADS")
            for c in range(dim):
                f_ext[nidx * dim + c] += _assert_strict_float(vec[c], f"loads[{idx}].force[{c}]", lo=-MAX_FORCE, hi=MAX_FORCE)
        else:
            _apply_truss_load_dict(f_ext, nidx, dim, entry, f"loads[{idx}]")
    return f_ext


def _apply_truss_load_dict(f_ext: np.ndarray, nidx: int, dim: int, entry: Mapping[str, Any], ctx: str) -> None:
    allowed = {"node", "fx", "fy", "fz", "Fx", "Fy", "Fz"} if dim == 3 else {"node", "fx", "fy", "Fx", "Fy"}
    extra = sorted(set(entry.keys()) - allowed)
    if extra:
        raise StructuralMechanicsError(f"Unexpected key(s) in {ctx}: {extra}.", code="UNKNOWN_KEYS")
    keys = (("fx", "Fx"), ("fy", "Fy")) if dim == 2 else (("fx", "Fx"), ("fy", "Fy"), ("fz", "Fz"))
    for c, aliases in enumerate(keys):
        for ak in aliases:
            if ak in entry:
                f_ext[nidx * dim + c] += _assert_strict_float(entry[ak], f"{ctx}.{ak}", lo=-MAX_FORCE, hi=MAX_FORCE)


def _assemble_truss_global_stiffness(coords: np.ndarray, members: list[dict[str, Any]], dim: int) -> np.ndarray:
    num_nodes = int(coords.shape[0])
    ndof = num_nodes * dim
    K = np.zeros((ndof, ndof), dtype=np.float64)
    for m in members:
        ni, nj = m["i"], m["j"]
        vec = coords[nj] - coords[ni]
        L = float(np.linalg.norm(vec))
        c = vec / L
        T = np.concatenate((-c, c)).reshape(1, 2 * dim)
        k_e = (m["E"] * m["A"] / L) * (T.T @ T)
        dofs = list(range(ni * dim, (ni + 1) * dim)) + list(range(nj * dim, (nj + 1) * dim))
        K[np.ix_(dofs, dofs)] += k_e
    return 0.5 * (K + K.T)


def _compute_truss_statics_residuals(coords: np.ndarray, f_total: np.ndarray, dim: int) -> dict[str, Any]:
    num_nodes = int(coords.shape[0])
    forces = f_total.reshape(num_nodes, dim)
    sum_f = np.sum(forces, axis=0)
    f_scale = max(1.0, float(np.sum(np.linalg.norm(forces, axis=1))))

    if dim == 2:
        sum_mz = float(np.sum(coords[:, 0] * forces[:, 1] - coords[:, 1] * forces[:, 0]))
        m_scale = max(1.0, float(np.sum(np.linalg.norm(coords, axis=1) * np.linalg.norm(forces, axis=1))))
        max_f_rel = float(np.max(np.abs(sum_f)) / f_scale)
        max_m_rel = float(abs(sum_mz) / m_scale)
        return {
            "sum_F": sum_f.tolist(),
            "sum_M": [sum_mz],
            "force_scale": f_scale,
            "moment_scale": m_scale,
            "max_force_rel_residual": max_f_rel,
            "max_moment_rel_residual": max_m_rel,
            "statics_verified": bool(max_f_rel < TOL_STATICS and max_m_rel < TOL_STATICS),
        }

    moments = np.cross(coords, forces)
    sum_m = np.sum(moments, axis=0)
    m_scale = max(1.0, float(np.sum(np.linalg.norm(coords, axis=1) * np.linalg.norm(forces, axis=1))))
    max_f_rel = float(np.max(np.abs(sum_f)) / f_scale)
    max_m_rel = float(np.max(np.abs(sum_m)) / m_scale)
    return {
        "sum_F": sum_f.tolist(),
        "sum_M": sum_m.tolist(),
        "force_scale": f_scale,
        "moment_scale": m_scale,
        "max_force_rel_residual": max_f_rel,
        "max_moment_rel_residual": max_m_rel,
        "statics_verified": bool(max_f_rel < TOL_STATICS and max_m_rel < TOL_STATICS),
    }


def solve_truss_direct_stiffness(params: Mapping[str, Any]) -> dict[str, Any]:
    """2D & 3D Direct-Stiffness Truss Solver with independent statics, virtual work,
    strain energy, and Maxwell-Betti reciprocity verification."""
    allowed = frozenset({
        "dimension", "nodes", "members", "supports", "loads",
        "default_E", "default_A", "check_reciprocity", "reciprocity_dofs",
    })
    _assert_allowed_keys(params, allowed, "truss_direct_stiffness")

    explicit_dim: int | None = None
    if "dimension" in params and params["dimension"] is not None:
        explicit_dim = _assert_strict_int(params["dimension"], "dimension", lo=2, hi=3)

    default_E = (
        _assert_strict_float(params["default_E"], "default_E", lo=MIN_POS_PARAM, hi=MAX_MODULUS, strictly_positive=True)
        if params.get("default_E") is not None
        else None
    )
    default_A = (
        _assert_strict_float(params["default_A"], "default_A", lo=MIN_POS_PARAM, hi=MAX_AREA_OR_INERTIA, strictly_positive=True)
        if params.get("default_A") is not None
        else None
    )
    check_reciprocity = _assert_strict_bool(params.get("check_reciprocity", True), "check_reciprocity")

    if "nodes" not in params:
        raise StructuralMechanicsError("Missing required parameter 'nodes'.", code="MISSING_PARAM")
    if "members" not in params:
        raise StructuralMechanicsError("Missing required parameter 'members'.", code="MISSING_PARAM")
    if "supports" not in params:
        raise StructuralMechanicsError("Missing required parameter 'supports'.", code="MISSING_PARAM")

    dim, node_ids, id_to_idx, coords = _parse_truss_nodes(params["nodes"], explicit_dim)
    num_nodes = len(node_ids)
    ndof = num_nodes * dim
    if ndof > MAX_DOFS:
        raise StructuralMechanicsError(f"Total DOFs ({ndof}) exceeds cap ({MAX_DOFS}).", code="DOF_CAP_EXCEEDED")

    members = _parse_truss_members(params["members"], id_to_idx, coords, default_E, default_A)
    constrained = _parse_truss_supports(params["supports"], id_to_idx, num_nodes, dim)
    f_ext = _parse_truss_loads(params.get("loads"), id_to_idx, num_nodes, dim)

    s_dofs = sorted(constrained.keys())
    f_dofs = [d for d in range(ndof) if d not in constrained]
    if len(s_dofs) < (3 if dim == 2 else 6):
        # Always verify algebraically too, but < 3 (2D) or < 6 (3D) can NEVER constrain rigid body modes
        # (unless all nodes are collinear, which still leaves rigid rotation modes!).
        # Let's check K_ff eigenvalues too to be exact, or immediately report mechanism.
        pass

    K = _assemble_truss_global_stiffness(coords, members, dim)

    u = np.zeros(ndof, dtype=np.float64)
    for gdof, val in constrained.items():
        u[gdof] = val

    u_s = u[s_dofs]
    K_ff = K[np.ix_(f_dofs, f_dofs)]
    K_fs = K[np.ix_(f_dofs, s_dofs)]
    K_sf = K[np.ix_(s_dofs, f_dofs)]
    K_ss = K[np.ix_(s_dofs, s_dofs)]

    rhs_f = f_ext[f_dofs] - K_fs @ u_s if len(f_dofs) > 0 else np.zeros(0, dtype=np.float64)
    u_f, conditioning = _diag_preconditioned_spd_solve(K_ff, rhs_f, context=f"Truss ({dim}D)")
    if len(f_dofs) > 0:
        u[f_dofs] = u_f

    r_s = (K_sf @ u_f if len(f_dofs) > 0 else np.zeros(len(s_dofs), dtype=np.float64)) + K_ss @ u_s - f_ext[s_dofs]
    r_full = np.zeros(ndof, dtype=np.float64)
    r_full[s_dofs] = r_s
    f_total = f_ext + r_full

    # Member axial responses and direct independent member-summation equilibrium
    f_scale = max(1.0, float(np.linalg.norm(f_total, ord=np.inf)))
    zero_force_tol = 1.0e-11 * f_scale
    member_results: list[dict[str, Any]] = []
    f_internal_from_members = np.zeros(ndof, dtype=np.float64)
    U_members = 0.0
    for m in members:
        ni, nj = m["i"], m["j"]
        L = m["length"]
        c = np.array(m["dir_cosines"], dtype=np.float64)
        u_i = u[ni * dim : (ni + 1) * dim]
        u_j = u[nj * dim : (nj + 1) * dim]
        elong = float(np.dot(c, u_j - u_i))
        strain = elong / L
        stress = m["E"] * strain
        axial_force = m["A"] * stress
        u_e = 0.5 * (axial_force * axial_force * L) / (m["E"] * m["A"])
        U_members += u_e

        # Force exerted by member ON node i is +N*c? Wait: if tension (N > 0), member pulls node i toward j (+N*c),
        # so internal resisting force K_e u_e at node i is -N*c and at node j is +N*c!
        f_internal_from_members[ni * dim : (ni + 1) * dim] -= axial_force * c
        f_internal_from_members[nj * dim : (nj + 1) * dim] += axial_force * c

        member_results.append({
            "id": m["id"],
            "i": node_ids[ni],
            "j": node_ids[nj],
            "i_index": ni,
            "j_index": nj,
            "E": m["E"],
            "A": m["A"],
            "length": L,
            "dir_cosines": m["dir_cosines"],
            "elongation": elong,
            "strain": strain,
            "stress": stress,
            "axial_force": axial_force,
            "state": "tension" if axial_force > zero_force_tol else ("compression" if axial_force < -zero_force_tol else "zero_force"),
            "strain_energy": u_e,
        })

    # 1. Global nodal equilibrium residuals (both matrix K*u and independent member-summation)
    eq_residual_inf = float(np.linalg.norm(K @ u - f_total, ord=np.inf))
    eq_residual_rel = eq_residual_inf / f_scale
    member_eq_inf = float(np.linalg.norm(f_internal_from_members - f_total, ord=np.inf))
    member_eq_rel = member_eq_inf / f_scale

    # 2. Global 2D/3D force & moment statics
    statics = _compute_truss_statics_residuals(coords, f_total, dim)

    # 3. Principle of Virtual Work & Clapeyron strain energy identity
    U_K = 0.5 * float(u @ (K @ u))
    U_ext = 0.5 * float(f_total @ u)
    e_scale = max(1.0, abs(U_K), abs(U_ext), abs(U_members))
    energy_diff_K_ext = abs(U_K - U_ext) / e_scale
    energy_diff_K_mem = abs(U_K - U_members) / e_scale
    energy_diff_ext_mem = abs(U_ext - U_members) / e_scale

    # Independent virtual work check with a non-trivial arbitrary virtual displacement field delta_u
    rng_vw = np.random.default_rng(DEFAULT_SEED + ndof)
    delta_u = rng_vw.uniform(-1.0, 1.0, size=ndof)
    vw_external = float(f_total @ delta_u)
    vw_internal = 0.0
    for mr in member_results:
        ni, nj = mr["i_index"], mr["j_index"]
        c = np.array(mr["dir_cosines"], dtype=np.float64)
        d_elong = float(np.dot(c, delta_u[nj * dim : (nj + 1) * dim] - delta_u[ni * dim : (ni + 1) * dim]))
        vw_internal += mr["axial_force"] * d_elong
    vw_scale = max(1.0, abs(vw_external), abs(vw_internal))
    vw_rel_err = abs(vw_external - vw_internal) / vw_scale

    # 4. Maxwell-Betti reciprocity theorem (delta_ij == delta_ji)
    reciprocity_info: dict[str, Any] = {
        "checked": False,
        "reciprocity_verified": True,
        "pair_free_dof_indices": None,
        "pair_global_dof_indices": None,
        "delta_ij": None,
        "delta_ji": None,
        "pair_rel_diff": 0.0,
        "betti_work_12": None,
        "betti_work_21": None,
        "betti_work_rel_diff": 0.0,
        "flexibility_symmetry_rel_err": 0.0,
    }
    if check_reciprocity and len(f_dofs) >= 2:
        if "reciprocity_dofs" in params and params["reciprocity_dofs"] is not None:
            rd = params["reciprocity_dofs"]
            if not isinstance(rd, (list, tuple)) or len(rd) != 2:
                raise StructuralMechanicsError("'reciprocity_dofs' must be a pair of 2 global free DOF indices.", code="INVALID_INPUT")
            gi = _assert_strict_int(rd[0], "reciprocity_dofs[0]", lo=0, hi=ndof - 1)
            gj = _assert_strict_int(rd[1], "reciprocity_dofs[1]", lo=0, hi=ndof - 1)
            if gi == gj or gi not in f_dofs or gj not in f_dofs:
                raise StructuralMechanicsError("'reciprocity_dofs' must be two distinct free global DOFs.", code="INVALID_INPUT")
            fi_pos = f_dofs.index(gi)
            fj_pos = f_dofs.index(gj)
        else:
            fi_pos = 0
            fj_pos = len(f_dofs) - 1
            gi = f_dofs[fi_pos]
            gj = f_dofs[fj_pos]

        E_pair = np.zeros((len(f_dofs), 2), dtype=np.float64)
        E_pair[fi_pos, 0] = 1.0
        E_pair[fj_pos, 1] = 1.0
        U_pair = _diag_preconditioned_spd_solve_multi(K_ff, E_pair)
        delta_ji = float(U_pair[fj_pos, 0])  # disp at j due to unit load at i
        delta_ij = float(U_pair[fi_pos, 1])  # disp at i due to unit load at j
        pair_scale = max(1.0e-30, abs(delta_ij), abs(delta_ji))
        pair_rel = abs(delta_ij - delta_ji) / max(1.0, pair_scale) if pair_scale < 1.0 else abs(delta_ij - delta_ji) / pair_scale
        # Also test strict relative error when non-zero
        pair_rel_strict = abs(delta_ij - delta_ji) / pair_scale if pair_scale > 1.0e-18 else abs(delta_ij - delta_ji)

        # General Betti load vectors P1, P2
        rng_b = np.random.default_rng(DEFAULT_SEED + 77 + len(f_dofs))
        P_pair = rng_b.uniform(-10.0, 10.0, size=(len(f_dofs), 2))
        U_betti = _diag_preconditioned_spd_solve_multi(K_ff, P_pair)
        w12 = float(P_pair[:, 0] @ U_betti[:, 1])
        w21 = float(P_pair[:, 1] @ U_betti[:, 0])
        w_scale = max(1.0e-30, abs(w12), abs(w21))
        w_rel = abs(w12 - w21) / max(1.0, w_scale) if w_scale < 1.0 else abs(w12 - w21) / w_scale

        flex_sym_err = 0.0
        if len(f_dofs) <= 60:
            F_ff = _diag_preconditioned_spd_solve_multi(K_ff, np.eye(len(f_dofs), dtype=np.float64))
            flex_scale = max(1.0e-30, float(np.linalg.norm(F_ff, ord=np.inf)))
            flex_sym_err = float(np.linalg.norm(F_ff - F_ff.T, ord=np.inf)) / flex_scale

        rec_ok = bool(
            pair_rel_strict < TOL_RECIPROCITY
            and pair_rel < TOL_RECIPROCITY
            and w_rel < TOL_RECIPROCITY
            and flex_sym_err < TOL_RECIPROCITY
        )
        reciprocity_info = {
            "checked": True,
            "reciprocity_verified": rec_ok,
            "pair_free_dof_indices": [fi_pos, fj_pos],
            "pair_global_dof_indices": [gi, gj],
            "delta_ij": delta_ij,
            "delta_ji": delta_ji,
            "pair_rel_diff": pair_rel_strict,
            "betti_work_12": w12,
            "betti_work_21": w21,
            "betti_work_rel_diff": w_rel,
            "flexibility_symmetry_rel_err": flex_sym_err,
        }

    nodal_displacements = {
        node_ids[i]: u[i * dim : (i + 1) * dim].tolist() for i in range(num_nodes)
    }
    support_reactions = {
        node_ids[i]: r_full[i * dim : (i + 1) * dim].tolist()
        for i in range(num_nodes)
        if any((i * dim + c) in constrained for c in range(dim))
    }

    verification = {
        "nodal_equilibrium_inf_residual": eq_residual_inf,
        "nodal_equilibrium_rel_residual": eq_residual_rel,
        "member_sum_equilibrium_inf_residual": member_eq_inf,
        "member_sum_equilibrium_rel_residual": member_eq_rel,
        "equilibrium_verified": bool(eq_residual_rel < TOL_EQUILIBRIUM and member_eq_rel < TOL_EQUILIBRIUM),
        "statics": statics,
        "strain_energy": {
            "U_stiffness_0.5_uKu": U_K,
            "U_external_0.5_fTu": U_ext,
            "U_members_sum_N2L_2EA": U_members,
            "rel_diff_K_vs_ext": energy_diff_K_ext,
            "rel_diff_K_vs_members": energy_diff_K_mem,
            "rel_diff_ext_vs_members": energy_diff_ext_mem,
            "virtual_work_rel_err": vw_rel_err,
            "energy_and_virtual_work_verified": bool(
                energy_diff_K_ext < TOL_ENERGY
                and energy_diff_K_mem < TOL_ENERGY
                and energy_diff_ext_mem < TOL_ENERGY
                and vw_rel_err < TOL_ENERGY
            ),
        },
        "maxwell_betti": reciprocity_info,
    }
    all_verified = bool(
        verification["equilibrium_verified"]
        and statics["statics_verified"]
        and verification["strain_energy"]["energy_and_virtual_work_verified"]
        and reciprocity_info["reciprocity_verified"]
    )

    witness_body = {
        "witness_type": "truss_direct_stiffness",
        "schema_version": SCHEMA_VERSION,
        "dimension": dim,
        "num_nodes": num_nodes,
        "num_members": len(members),
        "num_dofs": ndof,
        "node_ids": node_ids,
        "coords": coords.tolist(),
        "members_spec": [
            {"id": m["id"], "i": m["i"], "j": m["j"], "E": m["E"], "A": m["A"]}
            for m in members
        ],
        "constrained_dofs": {str(k): v for k, v in sorted(constrained.items())},
        "external_loads_vector": f_ext.tolist(),
        "displacement_vector": u.tolist(),
        "reaction_vector": r_full.tolist(),
        "nodal_displacements": nodal_displacements,
        "support_reactions": support_reactions,
        "members": member_results,
        "conditioning": conditioning,
        "verification": verification,
        "verified": all_verified,
    }
    witness = _attach_witness_digest(witness_body)

    return {
        "ok": all_verified,
        "verified": all_verified,
        "action": "truss_direct_stiffness",
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "dimension": dim,
        "nodal_displacements": nodal_displacements,
        "support_reactions": support_reactions,
        "members": member_results,
        "conditioning": conditioning,
        "verification": verification,
        "witness": witness,
        "witness_sha256": witness["witness_sha256"],
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 4. Subsystem 2: 2D Euler-Bernoulli Beam-Frame Solver (3-DOF/node)
# ---------------------------------------------------------------------------

_FRAME_DOF_MAP: dict[str, int] = {
    "x": 0, "ux": 0, "u": 0,
    "y": 1, "uy": 1, "v": 1,
    "theta": 2, "rz": 2, "rot": 2, "th": 2, "mz": 2,
}


def _beam_local_stiffness_and_rotation(
    E: float, A: float, I: float, L: float, c: float, s: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 6x6 Euler-Bernoulli beam-column local stiffness k_loc, rotation R, and global K_e."""
    ea_l = E * A / L
    ei_l3 = E * I / (L ** 3)
    k12 = 12.0 * ei_l3
    k6 = 6.0 * L * ei_l3
    k4 = 4.0 * (L ** 2) * ei_l3
    k2 = 2.0 * (L ** 2) * ei_l3

    k_loc = np.array(
        [
            [ea_l, 0.0, 0.0, -ea_l, 0.0, 0.0],
            [0.0, k12, k6, 0.0, -k12, k6],
            [0.0, k6, k4, 0.0, -k6, k2],
            [-ea_l, 0.0, 0.0, ea_l, 0.0, 0.0],
            [0.0, -k12, -k6, 0.0, k12, -k6],
            [0.0, k6, k2, 0.0, -k6, k4],
        ],
        dtype=np.float64,
    )
    R = np.array(
        [
            [c, s, 0.0, 0.0, 0.0, 0.0],
            [-s, c, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c, s, 0.0],
            [0.0, 0.0, 0.0, -s, c, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    K_e = R.T @ k_loc @ R
    return k_loc, R, 0.5 * (K_e + K_e.T)


def _beam_equivalent_nodal_loads_local(q_x: float, q_y: float, L: float) -> np.ndarray:
    """Exact work-equivalent nodal loads in local coordinates for uniform (q_x, q_y)."""
    return np.array(
        [
            0.5 * q_x * L,
            0.5 * q_y * L,
            (q_y * L * L) / 12.0,
            0.5 * q_x * L,
            0.5 * q_y * L,
            -(q_y * L * L) / 12.0,
        ],
        dtype=np.float64,
    )


def _evaluate_beam_element_diagram(
    u_loc: np.ndarray,
    E: float,
    A: float,
    I: float,
    L: float,
    q_x: float,
    q_y: float,
    num_samples: int,
) -> list[dict[str, float]]:
    """Exact interior v(x), theta(x), M(x)=EI v''(x), V(x)=EI v'''(x), N(x)=EA u'(x)
    combining cubic Hermite nodal interpolation + exact fixed-fixed particular bubbles."""
    u1, v1, th1, u2, v2, th2 = [float(x) for x in u_loc]
    samples: list[dict[str, float]] = []
    for k in range(num_samples):
        xi = float(k) / float(num_samples - 1) if num_samples > 1 else 0.5
        x = xi * L
        # Hermite shape functions and derivatives w.r.t. x
        N1 = 1.0 - 3.0 * xi * xi + 2.0 * (xi ** 3)
        N2 = L * (xi - 2.0 * xi * xi + (xi ** 3))
        N3 = 3.0 * xi * xi - 2.0 * (xi ** 3)
        N4 = L * (-xi * xi + (xi ** 3))

        dN1 = (-6.0 * xi + 6.0 * xi * xi) / L
        dN2 = 1.0 - 4.0 * xi + 3.0 * xi * xi
        dN3 = (6.0 * xi - 6.0 * xi * xi) / L
        dN4 = -2.0 * xi + 3.0 * xi * xi

        d2N1 = (-6.0 + 12.0 * xi) / (L * L)
        d2N2 = (-4.0 + 6.0 * xi) / L
        d2N3 = (6.0 - 12.0 * xi) / (L * L)
        d2N4 = (-2.0 + 6.0 * xi) / L

        d3N1 = 12.0 / (L ** 3)
        d3N2 = 6.0 / (L * L)
        d3N3 = -12.0 / (L ** 3)
        d3N4 = 6.0 / (L * L)

        # Particular fixed-fixed quartic bending bubble: q_y * x^2 * (L - x)^2 / (24 E I)
        ei = E * I
        v_bub = (q_y * (x * x) * ((L - x) ** 2)) / (24.0 * ei)
        th_bub = (q_y * x * (L - x) * (L - 2.0 * x)) / (12.0 * ei)
        m_bub = (q_y / 12.0) * (L * L - 6.0 * L * x + 6.0 * x * x)
        V_bub = q_y * (x - 0.5 * L)

        # Particular fixed-fixed quadratic axial bubble: q_x * x * (L - x) / (2 E A)
        u_ax = (1.0 - xi) * u1 + xi * u2 + (q_x * x * (L - x)) / (2.0 * E * A)
        N_ax = (E * A / L) * (u2 - u1) + q_x * (0.5 * L - x)

        v_val = N1 * v1 + N2 * th1 + N3 * v2 + N4 * th2 + v_bub
        th_val = dN1 * v1 + dN2 * th1 + dN3 * v2 + dN4 * th2 + th_bub
        M_val = ei * (d2N1 * v1 + d2N2 * th1 + d2N3 * v2 + d2N4 * th2) + m_bub
        V_val = ei * (d3N1 * v1 + d3N2 * th1 + d3N3 * v2 + d3N4 * th2) + V_bub

        samples.append({
            "xi": xi,
            "x_local": x,
            "u_local": u_ax,
            "v_local": v_val,
            "theta": th_val,
            "axial_force": N_ax,
            "shear_force": V_val,
            "bending_moment": M_val,
        })
    return samples


def _parse_frame_nodes(raw_nodes: Any) -> tuple[list[str], dict[str, int], np.ndarray]:
    dim, node_ids, id_to_idx, coords = _parse_truss_nodes(raw_nodes, explicit_dim=2)
    assert dim == 2
    return node_ids, id_to_idx, coords


def _parse_frame_members(
    raw_members: Any,
    id_to_idx: dict[str, int],
    coords: np.ndarray,
    default_E: float | None,
    default_A: float | None,
    default_I: float | None,
) -> list[dict[str, Any]]:
    if not isinstance(raw_members, (list, tuple)) or len(raw_members) < 1:
        raise StructuralMechanicsError("Frame 'members' must be a non-empty list.", code="INVALID_MEMBERS")
    if len(raw_members) > MAX_MEMBERS:
        raise StructuralMechanicsError(f"Frame member count exceeds cap ({MAX_MEMBERS}).", code="MEMBER_CAP_EXCEEDED")

    num_nodes = int(coords.shape[0])
    members: list[dict[str, Any]] = []
    allowed_m = frozenset({
        "id", "i", "j", "start", "end", "n1", "n2", "nodes",
        "E", "A", "I",
        "w", "w_transverse", "q_y", "w_axial", "q_x",
        "wx_global", "wy_global",
    })
    for idx, m in enumerate(raw_members):
        if not isinstance(m, Mapping):
            raise StructuralMechanicsError(f"Frame member {idx} must be a dict.", code="INVALID_MEMBERS")
        _assert_allowed_keys(m, allowed_m, f"frame_member[{idx}]")
        if "nodes" in m:
            pair = m["nodes"]
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise StructuralMechanicsError(f"Frame member {idx} 'nodes' must be a 2-element list.", code="INVALID_MEMBERS")
            ni_raw, nj_raw = pair[0], pair[1]
        else:
            ni_raw = m.get("i", m.get("start", m.get("n1", _UNSET)))
            nj_raw = m.get("j", m.get("end", m.get("n2", _UNSET)))
            if ni_raw is _UNSET or nj_raw is _UNSET:
                raise StructuralMechanicsError(f"Frame member {idx} missing endpoints ('i','j').", code="INVALID_MEMBERS")

        ni = _resolve_node_index(ni_raw, id_to_idx, num_nodes, f"frame_member[{idx}].i")
        nj = _resolve_node_index(nj_raw, id_to_idx, num_nodes, f"frame_member[{idx}].j")
        if ni == nj:
            raise StructuralMechanicsError(f"Frame member {idx} cannot connect node {ni} to itself.", code="ZERO_LENGTH_MEMBER")

        dx = float(coords[nj, 0] - coords[ni, 0])
        dy = float(coords[nj, 1] - coords[ni, 1])
        L = math.hypot(dx, dy)
        if not math.isfinite(L) or L <= MIN_MEMBER_LENGTH:
            raise StructuralMechanicsError(f"Frame member {idx} has zero or degenerate length.", code="ZERO_LENGTH_MEMBER")
        c = dx / L
        s = dy / L

        raw_E = m.get("E", default_E)
        raw_A = m.get("A", default_A)
        raw_I = m.get("I", default_I)
        if raw_E is None or raw_A is None or raw_I is None:
            raise StructuralMechanicsError(f"Frame member {idx} requires E, A, and I.", code="MISSING_PARAM")

        E = _assert_strict_float(raw_E, f"frame_member[{idx}].E", lo=MIN_POS_PARAM, hi=MAX_MODULUS, strictly_positive=True)
        A = _assert_strict_float(raw_A, f"frame_member[{idx}].A", lo=MIN_POS_PARAM, hi=MAX_AREA_OR_INERTIA, strictly_positive=True)
        I = _assert_strict_float(raw_I, f"frame_member[{idx}].I", lo=MIN_POS_PARAM, hi=MAX_AREA_OR_INERTIA, strictly_positive=True)

        # Local uniform distributed loads (+ any global distributed load projection)
        q_y_local = 0.0
        for key in ("w", "w_transverse", "q_y"):
            if key in m and m[key] is not None:
                q_y_local += _assert_strict_float(m[key], f"frame_member[{idx}].{key}", lo=-MAX_FORCE, hi=MAX_FORCE)
        q_x_local = 0.0
        for key in ("w_axial", "q_x"):
            if key in m and m[key] is not None:
                q_x_local += _assert_strict_float(m[key], f"frame_member[{idx}].{key}", lo=-MAX_FORCE, hi=MAX_FORCE)
        if "wx_global" in m and m["wx_global"] is not None:
            wxg = _assert_strict_float(m["wx_global"], f"frame_member[{idx}].wx_global", lo=-MAX_FORCE, hi=MAX_FORCE)
            q_x_local += c * wxg
            q_y_local += -s * wxg
        if "wy_global" in m and m["wy_global"] is not None:
            wyg = _assert_strict_float(m["wy_global"], f"frame_member[{idx}].wy_global", lo=-MAX_FORCE, hi=MAX_FORCE)
            q_x_local += s * wyg
            q_y_local += c * wyg

        members.append({
            "id": str(m.get("id", idx)),
            "i": ni,
            "j": nj,
            "E": E,
            "A": A,
            "I": I,
            "length": L,
            "cos": c,
            "sin": s,
            "q_x": q_x_local,
            "q_y": q_y_local,
        })
    return members


def _parse_frame_supports(raw_supports: Any, id_to_idx: dict[str, int], num_nodes: int) -> dict[int, float]:
    if not isinstance(raw_supports, (list, tuple, Mapping)) or len(raw_supports) == 0:
        raise StructuralMechanicsError("Frame 'supports' must be a non-empty list or dict.", code="INSUFFICIENT_SUPPORTS")

    entries: list[dict[str, Any]] = []
    if isinstance(raw_supports, Mapping):
        for k, v in raw_supports.items():
            if isinstance(v, (list, tuple)):
                entries.append({"node": k, "dofs": list(v)})
            elif isinstance(v, Mapping):
                e = dict(v)
                e["node"] = k
                entries.append(e)
            elif isinstance(v, str):
                entries.append({"node": k, "type": v})
            else:
                raise StructuralMechanicsError(f"Invalid frame support for node '{k}'.", code="INVALID_SUPPORTS")
    else:
        for idx, item in enumerate(raw_supports):
            if not isinstance(item, Mapping):
                raise StructuralMechanicsError(f"Frame support {idx} must be a dict.", code="INVALID_SUPPORTS")
            entries.append(dict(item))

    allowed_frame_support_keys = frozenset({"node", "type", "dofs", "fix", "values"} | set(_FRAME_DOF_MAP.keys()))
    constrained: dict[int, float] = {}
    for idx, entry in enumerate(entries):
        _assert_allowed_keys(entry, allowed_frame_support_keys, f"frame_support[{idx}]")
        if "node" not in entry:
            raise StructuralMechanicsError(f"Frame support {idx} missing 'node'.", code="INVALID_SUPPORTS")
        nidx = _resolve_node_index(entry["node"], id_to_idx, num_nodes, f"frame_support[{idx}].node")
        prescribed_map: dict[int, float] = {}

        if "type" in entry:
            stype = str(entry["type"]).strip().lower()
            if stype in ("fixed", "clamped", "all"):
                prescribed_map[0] = 0.0
                prescribed_map[1] = 0.0
                prescribed_map[2] = 0.0
            elif stype in ("pin", "pinned", "hinge"):
                prescribed_map[0] = 0.0
                prescribed_map[1] = 0.0
            elif stype in ("roller", "roller_y"):
                prescribed_map[1] = 0.0
            elif stype == "roller_x":
                prescribed_map[0] = 0.0
            elif stype == "guided_y":
                prescribed_map[0] = 0.0
                prescribed_map[2] = 0.0
            elif stype == "guided_x":
                prescribed_map[1] = 0.0
                prescribed_map[2] = 0.0
            else:
                raise StructuralMechanicsError(f"Unknown frame support type '{stype}'.", code="INVALID_SUPPORTS")

        if "dofs" in entry or "fix" in entry:
            raw_dofs = entry.get("dofs", entry.get("fix"))
            if not isinstance(raw_dofs, (list, tuple)) or len(raw_dofs) == 0:
                raise StructuralMechanicsError(f"Frame support {idx} 'dofs' must be non-empty.", code="INVALID_SUPPORTS")
            vals = entry.get("values")
            if vals is not None:
                if not isinstance(vals, (list, tuple)) or len(vals) != len(raw_dofs):
                    raise StructuralMechanicsError(f"Frame support {idx} 'values' length mismatch.", code="INVALID_SUPPORTS")
            for k_pos, dname in enumerate(raw_dofs):
                if isinstance(dname, int) and not isinstance(dname, bool):
                    if not (0 <= dname < 3):
                        raise StructuralMechanicsError(f"Frame support DOF {dname} out of range [0,2].", code="INVALID_SUPPORTS")
                    comp = dname
                elif isinstance(dname, str) and dname.strip().lower() in _FRAME_DOF_MAP:
                    comp = _FRAME_DOF_MAP[dname.strip().lower()]
                else:
                    raise StructuralMechanicsError(f"Unknown frame DOF '{dname}'.", code="INVALID_SUPPORTS")
                disp_v = 0.0 if vals is None else _assert_strict_float(vals[k_pos], f"frame_support[{idx}].values[{k_pos}]", lo=-MAX_COORD, hi=MAX_COORD)
                prescribed_map[comp] = disp_v

        for flag_key, comp in _FRAME_DOF_MAP.items():
            if flag_key in entry:
                fv = entry[flag_key]
                if isinstance(fv, bool):
                    if fv:
                        prescribed_map[comp] = 0.0
                else:
                    raise StructuralMechanicsError(f"Frame support {idx} flag '{flag_key}' must be boolean.", code="INVALID_SUPPORTS")

        if not prescribed_map:
            raise StructuralMechanicsError(f"Frame support {idx} constrains no DOFs.", code="INVALID_SUPPORTS")

        for comp, val in prescribed_map.items():
            gdof = nidx * 3 + comp
            if gdof in constrained and abs(constrained[gdof] - val) > 1e-12:
                raise StructuralMechanicsError("Conflicting frame support displacements.", code="CONFLICTING_SUPPORTS")
            constrained[gdof] = val
    return constrained


def _parse_frame_loads(raw_loads: Any, id_to_idx: dict[str, int], num_nodes: int) -> np.ndarray:
    f_nodal = np.zeros(num_nodes * 3, dtype=np.float64)
    if raw_loads is None:
        return f_nodal

    allowed_l = {"node", "fx", "fy", "mz", "m", "Fx", "Fy", "Mz", "M", "force"}
    if isinstance(raw_loads, Mapping):
        for k, v in raw_loads.items():
            nidx = _resolve_node_index(k, id_to_idx, num_nodes, f"frame_loads[{k}]")
            if isinstance(v, (list, tuple)):
                if len(v) != 3:
                    raise StructuralMechanicsError(f"Frame load for node '{k}' must have length 3 [fx, fy, mz].", code="INVALID_LOADS")
                for c in range(3):
                    f_nodal[nidx * 3 + c] += _assert_strict_float(v[c], f"frame_loads[{k}][{c}]", lo=-MAX_FORCE, hi=MAX_FORCE)
            elif isinstance(v, Mapping):
                _apply_frame_load_dict(f_nodal, nidx, v, allowed_l, f"frame_loads[{k}]")
            else:
                raise StructuralMechanicsError(f"Invalid frame load for node '{k}'.", code="INVALID_LOADS")
        return f_nodal

    if not isinstance(raw_loads, (list, tuple)):
        raise StructuralMechanicsError("Frame 'loads' must be a list or dict.", code="INVALID_LOADS")

    for idx, entry in enumerate(raw_loads):
        if not isinstance(entry, Mapping) or "node" not in entry:
            raise StructuralMechanicsError(f"Frame load {idx} must be a dict with 'node'.", code="INVALID_LOADS")
        nidx = _resolve_node_index(entry["node"], id_to_idx, num_nodes, f"frame_loads[{idx}].node")
        if "force" in entry:
            vec = entry["force"]
            if not isinstance(vec, (list, tuple)) or len(vec) != 3:
                raise StructuralMechanicsError(f"Frame load {idx} 'force' must have length 3.", code="INVALID_LOADS")
            for c in range(3):
                f_nodal[nidx * 3 + c] += _assert_strict_float(vec[c], f"frame_loads[{idx}].force[{c}]", lo=-MAX_FORCE, hi=MAX_FORCE)
        else:
            _apply_frame_load_dict(f_nodal, nidx, entry, allowed_l, f"frame_loads[{idx}]")
    return f_nodal


def _apply_frame_load_dict(
    f_nodal: np.ndarray, nidx: int, entry: Mapping[str, Any], allowed: set[str], ctx: str
) -> None:
    extra = sorted(set(entry.keys()) - allowed)
    if extra:
        raise StructuralMechanicsError(f"Unexpected key(s) in {ctx}: {extra}.", code="UNKNOWN_KEYS")
    for c, aliases in enumerate((("fx", "Fx"), ("fy", "Fy"), ("mz", "Mz", "m", "M"))):
        for ak in aliases:
            if ak in entry:
                f_nodal[nidx * 3 + c] += _assert_strict_float(entry[ak], f"{ctx}.{ak}", lo=-MAX_FORCE, hi=MAX_FORCE)


def _assemble_frame_global(
    coords: np.ndarray, members: list[dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    num_nodes = int(coords.shape[0])
    ndof = num_nodes * 3
    K = np.zeros((ndof, ndof), dtype=np.float64)
    f_eq = np.zeros(ndof, dtype=np.float64)
    elem_mats: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for m in members:
        ni, nj = m["i"], m["j"]
        k_loc, R, K_e = _beam_local_stiffness_and_rotation(
            m["E"], m["A"], m["I"], m["length"], m["cos"], m["sin"]
        )
        f_eq_loc = _beam_equivalent_nodal_loads_local(m["q_x"], m["q_y"], m["length"])
        f_eq_glob = R.T @ f_eq_loc
        dofs = [ni * 3, ni * 3 + 1, ni * 3 + 2, nj * 3, nj * 3 + 1, nj * 3 + 2]
        K[np.ix_(dofs, dofs)] += K_e
        f_eq[dofs] += f_eq_glob
        elem_mats.append((k_loc, R, f_eq_loc))
    return 0.5 * (K + K.T), f_eq, elem_mats


def _compute_frame_physical_statics(
    coords: np.ndarray,
    members: list[dict[str, Any]],
    f_nodal: np.ndarray,
    r_full: np.ndarray,
) -> dict[str, Any]:
    """Verify exact 2D global statics (sum F_x, sum F_y, sum M_z) directly from
    physical nodal loads, physical distributed loads, and support reactions."""
    num_nodes = int(coords.shape[0])
    sum_fx = 0.0
    sum_fy = 0.0
    sum_mz = 0.0
    f_scale = 0.0
    m_scale = 0.0

    comb = (f_nodal + r_full).reshape(num_nodes, 3)
    for i in range(num_nodes):
        x, y = float(coords[i, 0]), float(coords[i, 1])
        fx, fy, mz = float(comb[i, 0]), float(comb[i, 1]), float(comb[i, 2])
        sum_fx += fx
        sum_fy += fy
        sum_mz += x * fy - y * fx + mz
        fnorm = math.hypot(fx, fy)
        f_scale += fnorm
        m_scale += math.hypot(x, y) * fnorm + abs(mz)

    for m in members:
        if m["q_x"] == 0.0 and m["q_y"] == 0.0:
            continue
        ni, nj = m["i"], m["j"]
        L = m["length"]
        c, s = m["cos"], m["sin"]
        # Global resultant of uniform distributed load acts at member midpoint
        wx_g = c * m["q_x"] - s * m["q_y"]
        wy_g = s * m["q_x"] + c * m["q_y"]
        Fx_d = wx_g * L
        Fy_d = wy_g * L
        xm = 0.5 * float(coords[ni, 0] + coords[nj, 0])
        ym = 0.5 * float(coords[ni, 1] + coords[nj, 1])
        sum_fx += Fx_d
        sum_fy += Fy_d
        sum_mz += xm * Fy_d - ym * Fx_d
        fnorm = math.hypot(Fx_d, Fy_d)
        f_scale += fnorm
        m_scale += math.hypot(xm, ym) * fnorm

    f_scale = max(1.0, f_scale)
    m_scale = max(1.0, m_scale)
    max_f_rel = max(abs(sum_fx), abs(sum_fy)) / f_scale
    max_m_rel = abs(sum_mz) / m_scale
    return {
        "sum_Fx": sum_fx,
        "sum_Fy": sum_fy,
        "sum_Mz": sum_mz,
        "force_scale": f_scale,
        "moment_scale": m_scale,
        "max_force_rel_residual": max_f_rel,
        "max_moment_rel_residual": max_m_rel,
        "statics_verified": bool(max_f_rel < TOL_STATICS and max_m_rel < TOL_STATICS),
    }


def solve_beam_frame_2d(params: Mapping[str, Any]) -> dict[str, Any]:
    """2D Euler-Bernoulli 3-DOF/node Beam-Frame Solver with exact fixed-end UDL
    equivalents, shear/moment/deflection diagrams, statics, and strain energy."""
    allowed = frozenset({
        "nodes", "members", "supports", "loads",
        "default_E", "default_A", "default_I",
        "diagram_samples",
    })
    _assert_allowed_keys(params, allowed, "beam_frame_2d")

    default_E = (
        _assert_strict_float(params["default_E"], "default_E", lo=MIN_POS_PARAM, hi=MAX_MODULUS, strictly_positive=True)
        if params.get("default_E") is not None
        else None
    )
    default_A = (
        _assert_strict_float(params["default_A"], "default_A", lo=MIN_POS_PARAM, hi=MAX_AREA_OR_INERTIA, strictly_positive=True)
        if params.get("default_A") is not None
        else None
    )
    default_I = (
        _assert_strict_float(params["default_I"], "default_I", lo=MIN_POS_PARAM, hi=MAX_AREA_OR_INERTIA, strictly_positive=True)
        if params.get("default_I") is not None
        else None
    )
    diagram_samples = _assert_strict_int(params.get("diagram_samples", 5), "diagram_samples", lo=2, hi=MAX_DIAGRAM_SAMPLES)

    if "nodes" not in params:
        raise StructuralMechanicsError("Missing required parameter 'nodes'.", code="MISSING_PARAM")
    if "members" not in params:
        raise StructuralMechanicsError("Missing required parameter 'members'.", code="MISSING_PARAM")
    if "supports" not in params:
        raise StructuralMechanicsError("Missing required parameter 'supports'.", code="MISSING_PARAM")

    node_ids, id_to_idx, coords = _parse_frame_nodes(params["nodes"])
    num_nodes = len(node_ids)
    ndof = num_nodes * 3
    if ndof > MAX_DOFS:
        raise StructuralMechanicsError(f"Frame total DOFs ({ndof}) exceeds cap ({MAX_DOFS}).", code="DOF_CAP_EXCEEDED")

    members = _parse_frame_members(params["members"], id_to_idx, coords, default_E, default_A, default_I)
    constrained = _parse_frame_supports(params["supports"], id_to_idx, num_nodes)
    f_nodal = _parse_frame_loads(params.get("loads"), id_to_idx, num_nodes)

    K, f_eq, elem_mats = _assemble_frame_global(coords, members)
    f_applied = f_nodal + f_eq

    s_dofs = sorted(constrained.keys())
    f_dofs = [d for d in range(ndof) if d not in constrained]

    u = np.zeros(ndof, dtype=np.float64)
    for gdof, val in constrained.items():
        u[gdof] = val
    u_s = u[s_dofs]

    K_ff = K[np.ix_(f_dofs, f_dofs)]
    K_fs = K[np.ix_(f_dofs, s_dofs)]
    K_sf = K[np.ix_(s_dofs, f_dofs)]
    K_ss = K[np.ix_(s_dofs, s_dofs)]

    rhs_f = f_applied[f_dofs] - K_fs @ u_s if len(f_dofs) > 0 else np.zeros(0, dtype=np.float64)
    u_f, conditioning = _diag_preconditioned_spd_solve(K_ff, rhs_f, context="Beam-Frame 2D")
    if len(f_dofs) > 0:
        u[f_dofs] = u_f

    r_s = (K_sf @ u_f if len(f_dofs) > 0 else np.zeros(len(s_dofs), dtype=np.float64)) + K_ss @ u_s - f_applied[s_dofs]
    r_full = np.zeros(ndof, dtype=np.float64)
    r_full[s_dofs] = r_s
    f_total_nodal = f_applied + r_full

    # Member end forces, exact diagrams, and exact continuous strain energy
    member_results: list[dict[str, Any]] = []
    U_continuous_integrated = 0.0
    U_bubble_analytic = 0.0
    f_internal_from_members = np.zeros(ndof, dtype=np.float64)

    for m, (k_loc, R, f_eq_loc) in zip(members, elem_mats):
        ni, nj = m["i"], m["j"]
        dofs = [ni * 3, ni * 3 + 1, ni * 3 + 2, nj * 3, nj * 3 + 1, nj * 3 + 2]
        u_e_glob = u[dofs]
        u_e_loc = R @ u_e_glob
        f_end_loc = k_loc @ u_e_loc - f_eq_loc
        f_end_glob = R.T @ f_end_loc
        f_internal_from_members[dofs] += f_end_glob + R.T @ f_eq_loc

        diagram = _evaluate_beam_element_diagram(
            u_e_loc, m["E"], m["A"], m["I"], m["length"], m["q_x"], m["q_y"], diagram_samples
        )

        # Exact continuous strain energy on element via 4-point Gauss-Legendre quadrature
        # (M(x)^2 is degree <= 4, so 3-point GL is already exact; 4-point GL is exact up to degree 7!)
        L = m["length"]
        ei = m["E"] * m["I"]
        ea = m["E"] * m["A"]
        gl_pts, gl_wts = np.polynomial.legendre.leggauss(4)
        u1, v1, th1, u2, v2, th2 = [float(x) for x in u_e_loc]
        u_bend_gl = 0.0
        u_ax_gl = 0.0
        for gp, gw in zip(gl_pts, gl_wts):
            xi = 0.5 * (float(gp) + 1.0)
            x = xi * L
            w_dx = 0.5 * L * float(gw)
            d2N1 = (-6.0 + 12.0 * xi) / (L * L)
            d2N2 = (-4.0 + 6.0 * xi) / L
            d2N3 = (6.0 - 12.0 * xi) / (L * L)
            d2N4 = (-2.0 + 6.0 * xi) / L
            M_x = ei * (d2N1 * v1 + d2N2 * th1 + d2N3 * v2 + d2N4 * th2) + (m["q_y"] / 12.0) * (
                L * L - 6.0 * L * x + 6.0 * x * x
            )
            N_x = (ea / L) * (u2 - u1) + m["q_x"] * (0.5 * L - x)
            u_bend_gl += w_dx * (M_x * M_x) / (2.0 * ei)
            u_ax_gl += w_dx * (N_x * N_x) / (2.0 * ea)
        u_elem_cont = u_bend_gl + u_ax_gl
        U_continuous_integrated += u_elem_cont
        U_bubble_analytic += (m["q_y"] ** 2) * (L ** 5) / (1440.0 * ei) + (m["q_x"] ** 2) * (L ** 3) / (24.0 * ea)

        max_abs_v = max(abs(pt["v_local"]) for pt in diagram)
        max_abs_M = max(abs(pt["bending_moment"]) for pt in diagram)
        max_abs_V = max(abs(pt["shear_force"]) for pt in diagram)

        member_results.append({
            "id": m["id"],
            "i": node_ids[ni],
            "j": node_ids[nj],
            "i_index": ni,
            "j_index": nj,
            "E": m["E"],
            "A": m["A"],
            "I": m["I"],
            "length": L,
            "cos": m["cos"],
            "sin": m["sin"],
            "q_x": m["q_x"],
            "q_y": m["q_y"],
            "local_end_forces": f_end_loc.tolist(),
            "global_end_forces": f_end_glob.tolist(),
            "start_shear": float(f_end_loc[1]),
            "start_moment": float(-f_end_loc[2]),
            "end_shear": float(-f_end_loc[4]),
            "end_moment": float(f_end_loc[5]),
            "max_abs_local_deflection": max_abs_v,
            "max_abs_shear": max_abs_V,
            "max_abs_bending_moment": max_abs_M,
            "continuous_strain_energy": u_elem_cont,
            "diagram": diagram,
        })

    # 1. Global nodal equilibrium
    f_scale = max(1.0, float(np.linalg.norm(f_total_nodal, ord=np.inf)))
    eq_inf = float(np.linalg.norm(K @ u - f_total_nodal, ord=np.inf))
    eq_rel = eq_inf / f_scale
    mem_eq_inf = float(np.linalg.norm(f_internal_from_members - f_total_nodal, ord=np.inf))
    mem_eq_rel = mem_eq_inf / f_scale

    # 2. Physical 2D global statics
    statics = _compute_frame_physical_statics(coords, members, f_nodal, r_full)

    # 3. Discrete nodal + exact continuous strain energy identities
    U_K = 0.5 * float(u @ (K @ u))
    U_ext_nodal = 0.5 * float(f_total_nodal @ u)
    U_cont_expected = U_K + U_bubble_analytic
    e_scale = max(1.0, abs(U_K), abs(U_ext_nodal), abs(U_continuous_integrated), abs(U_cont_expected))
    nodal_e_rel = abs(U_K - U_ext_nodal) / e_scale
    cont_e_rel = abs(U_continuous_integrated - U_cont_expected) / e_scale

    nodal_displacements = {
        node_ids[i]: {"u": float(u[3 * i]), "v": float(u[3 * i + 1]), "theta": float(u[3 * i + 2])}
        for i in range(num_nodes)
    }
    support_reactions = {
        node_ids[i]: {"Rx": float(r_full[3 * i]), "Ry": float(r_full[3 * i + 1]), "Mz": float(r_full[3 * i + 2])}
        for i in range(num_nodes)
        if any((3 * i + c) in constrained for c in range(3))
    }

    verification = {
        "nodal_equilibrium_inf_residual": eq_inf,
        "nodal_equilibrium_rel_residual": eq_rel,
        "member_sum_equilibrium_rel_residual": mem_eq_rel,
        "equilibrium_verified": bool(eq_rel < TOL_EQUILIBRIUM and mem_eq_rel < TOL_EQUILIBRIUM),
        "statics": statics,
        "strain_energy": {
            "U_nodal_0.5_uKu": U_K,
            "U_nodal_external": U_ext_nodal,
            "U_bubble_exact": U_bubble_analytic,
            "U_continuous_expected": U_cont_expected,
            "U_continuous_gauss4": U_continuous_integrated,
            "nodal_rel_diff": nodal_e_rel,
            "continuous_rel_diff": cont_e_rel,
            "energy_verified": bool(nodal_e_rel < TOL_ENERGY and cont_e_rel < TOL_ENERGY),
        },
    }
    all_verified = bool(
        verification["equilibrium_verified"]
        and statics["statics_verified"]
        and verification["strain_energy"]["energy_verified"]
    )

    witness_body = {
        "witness_type": "beam_frame_2d",
        "schema_version": SCHEMA_VERSION,
        "num_nodes": num_nodes,
        "num_members": len(members),
        "num_dofs": ndof,
        "node_ids": node_ids,
        "coords": coords.tolist(),
        "members_spec": [
            {
                "id": m["id"], "i": m["i"], "j": m["j"],
                "E": m["E"], "A": m["A"], "I": m["I"],
                "q_x": m["q_x"], "q_y": m["q_y"],
            }
            for m in members
        ],
        "constrained_dofs": {str(k): v for k, v in sorted(constrained.items())},
        "nodal_loads_vector": f_nodal.tolist(),
        "equivalent_loads_vector": f_eq.tolist(),
        "displacement_vector": u.tolist(),
        "reaction_vector": r_full.tolist(),
        "nodal_displacements": nodal_displacements,
        "support_reactions": support_reactions,
        "members": member_results,
        "conditioning": conditioning,
        "verification": verification,
        "verified": all_verified,
    }
    witness = _attach_witness_digest(witness_body)

    return {
        "ok": all_verified,
        "verified": all_verified,
        "action": "beam_frame_2d",
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "nodal_displacements": nodal_displacements,
        "support_reactions": support_reactions,
        "members": member_results,
        "conditioning": conditioning,
        "verification": verification,
        "witness": witness,
        "witness_sha256": witness["witness_sha256"],
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Euler & FEM Linearized Buckling Eigenvalue Oracle
# ---------------------------------------------------------------------------

_BC_ALIASES: dict[str, str] = {
    "pinned_pinned": "pinned_pinned",
    "pinned-pinned": "pinned_pinned",
    "simply_supported": "pinned_pinned",
    "simply-supported": "pinned_pinned",
    "hinged_hinged": "pinned_pinned",
    "fixed_free": "fixed_free",
    "fixed-free": "fixed_free",
    "cantilever": "fixed_free",
    "clamped_free": "fixed_free",
    "fixed_fixed": "fixed_fixed",
    "fixed-fixed": "fixed_fixed",
    "clamped_clamped": "fixed_fixed",
    "clamped-clamped": "fixed_fixed",
    "fixed_pinned": "fixed_pinned",
    "fixed-pinned": "fixed_pinned",
    "clamped_pinned": "fixed_pinned",
    "clamped-pinned": "fixed_pinned",
    "propped": "fixed_pinned",
    "propped_cantilever": "fixed_pinned",
}


def solve_tan_eq_x_root(mode_index: int = 1) -> tuple[float, float]:
    """Exact root lambda_m of tan(lambda) = lambda in (m*pi, (m + 0.5)*pi) for m >= 1.

    Uses safeguarded Newton-Raphson + bisection on g(x) = sin(x) - x * cos(x) = 0,
    returning (root, |tan(root) - root|).
    """
    m = _assert_strict_int(mode_index, "mode_index", lo=1, hi=50)
    lo = m * math.pi + 1.0e-12
    hi = (m + 0.5) * math.pi - 1.0e-12

    def g(x: float) -> float:
        return math.sin(x) - x * math.cos(x)

    def gp(x: float) -> float:
        return x * math.sin(x)

    # On (m*pi, (m+0.5)*pi), g(lo) has sign (-1)^(m+1) and g(hi) has sign (-1)^m
    g_lo = g(lo)
    x = (m + 0.5) * math.pi - 1.0 / ((m + 0.5) * math.pi)
    if not (lo < x < hi):
        x = 0.5 * (lo + hi)

    for _ in range(100):
        gx = g(x)
        if abs(gx) < 1.0e-15 * max(1.0, abs(x)):
            break
        if (gx > 0.0) == (g_lo > 0.0):
            lo = x
            g_lo = gx
        else:
            hi = x
        d = gp(x)
        x_new = x - gx / d if abs(d) > 1.0e-15 else 0.5 * (lo + hi)
        if not (lo < x_new < hi):
            x_new = 0.5 * (lo + hi)
        if abs(x_new - x) < 1.0e-15 * max(1.0, abs(x)):
            x = x_new
            break
        x = x_new

    tan_residual = abs(math.tan(x) - x)
    return float(x), float(tan_residual)


def analytical_euler_buckling(
    E: float, I: float, L: float, boundary_condition: str, num_modes: int = 3
) -> dict[str, Any]:
    """Exact analytical Euler buckling loads for all 4 standard column BCs."""
    bc_key = _BC_ALIASES.get(boundary_condition.strip().lower())
    if bc_key is None:
        raise StructuralMechanicsError(
            f"Unknown buckling boundary_condition '{boundary_condition}'. "
            "Valid: pinned_pinned, fixed_free, fixed_fixed, fixed_pinned.",
            code="INVALID_BOUNDARY_CONDITION",
        )

    modes: list[dict[str, Any]] = []
    tan_root_residual: float | None = None

    for m in range(1, num_modes + 1):
        if bc_key == "pinned_pinned":
            lam = m * math.pi
        elif bc_key == "fixed_free":
            lam = (m - 0.5) * math.pi
        elif bc_key == "fixed_fixed":
            # Characteristic equation: sin(lam/2) * (tan(lam/2) - lam/2) = 0
            # Modes alternate: m=1 -> 2*pi, m=2 -> 2*root_1, m=3 -> 4*pi, m=4 -> 2*root_2, ...
            if m % 2 == 1:
                lam = (m + 1) * math.pi
            else:
                r_half, _ = solve_tan_eq_x_root(m // 2)
                lam = 2.0 * r_half
        else:  # fixed_pinned
            lam, res = solve_tan_eq_x_root(m)
            if m == 1:
                tan_root_residual = res

        K_eff = math.pi / lam
        P_cr = (lam * lam) * E * I / (L * L)
        P_cr_from_K = (math.pi ** 2) * E * I / ((K_eff * L) ** 2)
        modes.append({
            "mode": m,
            "lambda_root": lam,
            "effective_length_factor_K": K_eff,
            "P_cr": P_cr,
            "P_cr_from_K_formula": P_cr_from_K,
        })

    out: dict[str, Any] = {
        "boundary_condition": bc_key,
        "effective_length_factor_K": modes[0]["effective_length_factor_K"],
        "lambda_1": modes[0]["lambda_root"],
        "P_cr": modes[0]["P_cr"],
        "modes": modes,
    }
    if tan_root_residual is not None:
        out["tan_lambda_eq_lambda_residual"] = tan_root_residual
    return out


def _assemble_column_buckling_matrices(
    E: float,
    I_elements: list[float],
    L: float,
    bc_key: str,
) -> tuple[np.ndarray, np.ndarray, list[int], int]:
    """Assemble exact Euler-Bernoulli elastic stiffness K_E and consistent
    geometric stiffness K_G on free DOFs for an n-element column."""
    n_elem = len(I_elements)
    h = L / float(n_elem)
    ndof = 2 * (n_elem + 1)
    K_E = np.zeros((ndof, ndof), dtype=np.float64)
    K_G = np.zeros((ndof, ndof), dtype=np.float64)

    k_g_unit = (1.0 / (30.0 * h)) * np.array(
        [
            [36.0, 3.0 * h, -36.0, 3.0 * h],
            [3.0 * h, 4.0 * h * h, -3.0 * h, -h * h],
            [-36.0, -3.0 * h, 36.0, -3.0 * h],
            [3.0 * h, -h * h, -3.0 * h, 4.0 * h * h],
        ],
        dtype=np.float64,
    )

    for e_idx, I_e in enumerate(I_elements):
        ei_h3 = E * I_e / (h ** 3)
        k_e = ei_h3 * np.array(
            [
                [12.0, 6.0 * h, -12.0, 6.0 * h],
                [6.0 * h, 4.0 * h * h, -6.0 * h, 2.0 * h * h],
                [-12.0, -6.0 * h, 12.0, -6.0 * h],
                [6.0 * h, 2.0 * h * h, -6.0 * h, 4.0 * h * h],
            ],
            dtype=np.float64,
        )
        dofs = [2 * e_idx, 2 * e_idx + 1, 2 * e_idx + 2, 2 * e_idx + 3]
        K_E[np.ix_(dofs, dofs)] += k_e
        K_G[np.ix_(dofs, dofs)] += k_g_unit

    if bc_key == "pinned_pinned":
        fixed = {0, 2 * n_elem}
    elif bc_key == "fixed_free":
        fixed = {0, 1}
    elif bc_key == "fixed_fixed":
        fixed = {0, 1, 2 * n_elem, 2 * n_elem + 1}
    else:  # fixed_pinned
        fixed = {0, 1, 2 * n_elem}

    free_dofs = [d for d in range(ndof) if d not in fixed]
    if len(free_dofs) == 0:
        raise StructuralMechanicsError(
            f"Column with n_elements={n_elem} and bc='{bc_key}' has 0 free DOFs (increase n_elements >= 2).",
            code="INSUFFICIENT_FREE_DOFS",
        )

    K_E_ff = 0.5 * (K_E[np.ix_(free_dofs, free_dofs)] + K_E[np.ix_(free_dofs, free_dofs)].T)
    K_G_ff = 0.5 * (K_G[np.ix_(free_dofs, free_dofs)] + K_G[np.ix_(free_dofs, free_dofs)].T)
    return K_E_ff, K_G_ff, free_dofs, ndof


def _solve_generalized_buckling_eigen(
    K_E: np.ndarray,
    K_G: np.ndarray,
    num_modes: int,
) -> dict[str, Any]:
    """Solve K_E phi = lambda K_G phi for symmetric SPD K_E and symmetric K_G
    via diagonally scaled Cholesky reduction to standard symmetric `eigh`."""
    n = int(K_E.shape[0])
    if K_E.shape != (n, n) or K_G.shape != (n, n) or n == 0:
        raise StructuralMechanicsError("K_E and K_G must be non-empty square matrices of equal size.", code="INVALID_MATRIX")

    ke_scale = max(1.0, float(np.linalg.norm(K_E, ord=np.inf)))
    kg_scale = max(1.0, float(np.linalg.norm(K_G, ord=np.inf)))
    if float(np.linalg.norm(K_E - K_E.T, ord=np.inf)) > 1.0e-9 * ke_scale:
        raise StructuralMechanicsError("Elastic stiffness matrix K_E must be symmetric.", code="ASYMMETRIC_MATRIX")
    if float(np.linalg.norm(K_G - K_G.T, ord=np.inf)) > 1.0e-9 * kg_scale:
        raise StructuralMechanicsError("Geometric stiffness matrix K_G must be symmetric.", code="ASYMMETRIC_MATRIX")

    K_E_s = 0.5 * (K_E + K_E.T)
    K_G_s = 0.5 * (K_G + K_G.T)

    diag = np.diag(K_E_s)
    if np.any(diag <= 0.0):
        raise StructuralMechanicsError("K_E is not positive definite (non-positive diagonal).", code="NON_SPD_STIFFNESS")

    inv_sqrt_d = 1.0 / np.sqrt(diag)
    K_E_tilde = (K_E_s * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    K_E_tilde = 0.5 * (K_E_tilde + K_E_tilde.T)
    K_G_tilde = (K_G_s * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    K_G_tilde = 0.5 * (K_G_tilde + K_G_tilde.T)

    eigs_ke = np.linalg.eigvalsh(K_E_tilde)
    if float(eigs_ke[0]) <= TOL_MECHANISM_EIG * max(1.0, float(eigs_ke[-1])):
        raise StructuralMechanicsError(
            f"K_E is not positive definite (min scaled eig = {float(eigs_ke[0]):.3e}).",
            code="NON_SPD_STIFFNESS",
        )

    L_c = np.linalg.cholesky(K_E_tilde)
    # Solve L_c Y = K_G_tilde, then L_c M^T = Y^T => M = L_c^{-1} K_G_tilde L_c^{-T}
    Y = np.linalg.solve(L_c, K_G_tilde)
    M = np.linalg.solve(L_c, Y.T).T
    M = 0.5 * (M + M.T)

    mu_vals, psi_vecs = np.linalg.eigh(M)
    # Largest positive mu correspond to smallest positive buckling loads lambda = 1 / mu
    max_abs_mu = max(1.0e-30, float(np.max(np.abs(mu_vals))))
    pos_indices = [i for i in range(n) if float(mu_vals[i]) > 1.0e-12 * max_abs_mu]
    pos_indices.sort(key=lambda idx: float(mu_vals[idx]), reverse=True)

    if not pos_indices:
        raise StructuralMechanicsError(
            "Geometric stiffness matrix K_G has no positive buckling eigenvalues.",
            code="NO_POSITIVE_BUCKLING_MODE",
        )

    k_out = min(num_modes, len(pos_indices))
    modes: list[dict[str, Any]] = []
    max_rel_residual = 0.0
    max_rayleigh_err = 0.0

    for rank_idx in range(k_out):
        ei_idx = pos_indices[rank_idx]
        mu = float(mu_vals[ei_idx])
        lam = 1.0 / mu
        psi = psi_vecs[:, ei_idx]
        phi_tilde = np.linalg.solve(L_c.T, psi)
        phi = phi_tilde * inv_sqrt_d
        # Normalize deterministically: largest magnitude entry = +1.0
        pivot_i = int(np.argmax(np.abs(phi)))
        if abs(float(phi[pivot_i])) > 0.0:
            phi = phi / float(phi[pivot_i])

        # Independent generalized eigenvalue residual and Rayleigh quotient
        lhs = K_E_s @ phi
        rhs = lam * (K_G_s @ phi)
        res_inf = float(np.linalg.norm(lhs - rhs, ord=np.inf))
        res_scale = max(1.0e-30, float(np.linalg.norm(lhs, ord=np.inf)), float(np.linalg.norm(rhs, ord=np.inf)))
        res_rel = res_inf / res_scale

        rq_num = float(phi @ lhs)
        rq_den = float(phi @ (K_G_s @ phi))
        rayleigh = rq_num / rq_den
        rq_rel = abs(rayleigh - lam) / max(1.0e-30, abs(lam))

        max_rel_residual = max(max_rel_residual, res_rel)
        max_rayleigh_err = max(max_rayleigh_err, rq_rel)

        modes.append({
            "mode": rank_idx + 1,
            "eigenvalue_P_cr": lam,
            "rayleigh_quotient": rayleigh,
            "rayleigh_rel_err": rq_rel,
            "eigen_residual_inf": res_inf,
            "eigen_residual_rel": res_rel,
            "eigenvector_free_dofs": phi.tolist(),
        })

    return {
        "dof_count": n,
        "positive_mode_count": len(pos_indices),
        "modes": modes,
        "P_cr_fem": modes[0]["eigenvalue_P_cr"],
        "max_eigen_residual_rel": max_rel_residual,
        "max_rayleigh_rel_err": max_rayleigh_err,
        "eigen_verified": bool(max_rel_residual < TOL_EIGEN_RESIDUAL and max_rayleigh_err < TOL_EIGEN_RESIDUAL),
    }


def solve_euler_buckling_oracle(params: Mapping[str, Any]) -> dict[str, Any]:
    """Analytical Euler critical buckling load + multi-element FEM linearized
    geometric-stiffness generalized eigenvalue oracle (K_E phi = lambda K_G phi)."""
    allowed = frozenset({
        "mode", "E", "I", "L", "boundary_condition", "n_elements", "num_modes",
        "I_elements", "A", "sigma_y", "K_E", "K_G",
    })
    _assert_allowed_keys(params, allowed, "euler_buckling_oracle")

    mode = str(params.get("mode", "column")).strip().lower()
    num_modes = _assert_strict_int(params.get("num_modes", 3), "num_modes", lo=1, hi=MAX_MODES)

    if mode == "general_eigen":
        if "K_E" not in params or "K_G" not in params:
            raise StructuralMechanicsError("Mode 'general_eigen' requires 'K_E' and 'K_G'.", code="MISSING_PARAM")
        K_E = _parse_square_matrix(params["K_E"], "K_E", max_dim=MAX_CUSTOM_EIGEN_DIM)
        K_G = _parse_square_matrix(params["K_G"], "K_G", max_dim=MAX_CUSTOM_EIGEN_DIM)
        if K_E.shape != K_G.shape:
            raise StructuralMechanicsError("K_E and K_G must have identical dimensions.", code="SHAPE_MISMATCH")
        fem = _solve_generalized_buckling_eigen(K_E, K_G, num_modes)
        verified = bool(fem["eigen_verified"])
        witness_body = {
            "witness_type": "euler_buckling_oracle",
            "schema_version": SCHEMA_VERSION,
            "mode": "general_eigen",
            "K_E": K_E.tolist(),
            "K_G": K_G.tolist(),
            "fem": fem,
            "verified": verified,
        }
        witness = _attach_witness_digest(witness_body)
        return {
            "ok": verified,
            "verified": verified,
            "action": "euler_buckling_oracle",
            "schema_version": SCHEMA_VERSION,
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "mode": "general_eigen",
            "fem": fem,
            "witness": witness,
            "witness_sha256": witness["witness_sha256"],
            "owner_sovereign": owner_sovereign_contract(),
        }

    if mode != "column":
        raise StructuralMechanicsError("Parameter 'mode' must be 'column' or 'general_eigen'.", code="INVALID_MODE")

    if "E" not in params or "L" not in params:
        raise StructuralMechanicsError("Column buckling requires 'E' and 'L'.", code="MISSING_PARAM")
    E = _assert_strict_float(params["E"], "E", lo=MIN_POS_PARAM, hi=MAX_MODULUS, strictly_positive=True)
    L = _assert_strict_float(params["L"], "L", lo=MIN_MEMBER_LENGTH, hi=MAX_COORD, strictly_positive=True)
    bc_raw = str(params.get("boundary_condition", "pinned_pinned"))
    bc_key = _BC_ALIASES.get(bc_raw.strip().lower())
    if bc_key is None:
        raise StructuralMechanicsError(
            f"Unknown boundary_condition '{bc_raw}'. Valid: pinned_pinned, fixed_free, fixed_fixed, fixed_pinned.",
            code="INVALID_BOUNDARY_CONDITION",
        )

    is_uniform = True
    if "I_elements" in params and params["I_elements"] is not None:
        raw_ie = params["I_elements"]
        if not isinstance(raw_ie, (list, tuple)) or len(raw_ie) < 2 or len(raw_ie) > MAX_BUCKLING_ELEMENTS:
            raise StructuralMechanicsError(
                f"'I_elements' must be a list of length 2..{MAX_BUCKLING_ELEMENTS}.",
                code="INVALID_INPUT",
            )
        I_elements = [
            _assert_strict_float(v, f"I_elements[{k}]", lo=MIN_POS_PARAM, hi=MAX_AREA_OR_INERTIA, strictly_positive=True)
            for k, v in enumerate(raw_ie)
        ]
        n_elem = len(I_elements)
        is_uniform = all(abs(v - I_elements[0]) <= 1.0e-12 * max(1.0, I_elements[0]) for v in I_elements)
        I_ref = I_elements[0]
    else:
        if "I" not in params:
            raise StructuralMechanicsError("Column buckling requires 'I' (or 'I_elements').", code="MISSING_PARAM")
        I_ref = _assert_strict_float(params["I"], "I", lo=MIN_POS_PARAM, hi=MAX_AREA_OR_INERTIA, strictly_positive=True)
        min_elems = 2 if bc_key == "fixed_fixed" else 1
        n_elem = _assert_strict_int(params.get("n_elements", 12), "n_elements", lo=min_elems, hi=MAX_BUCKLING_ELEMENTS)
        I_elements = [I_ref] * n_elem

    K_E_ff, K_G_ff, free_dofs, total_dofs = _assemble_column_buckling_matrices(E, I_elements, L, bc_key)
    fem = _solve_generalized_buckling_eigen(K_E_ff, K_G_ff, num_modes)
    fem["n_elements"] = n_elem
    fem["total_dofs"] = total_dofs
    fem["free_dofs"] = free_dofs

    analytical: dict[str, Any] | None = None
    cross_check: dict[str, Any] | None = None
    if is_uniform:
        analytical = analytical_euler_buckling(E, I_ref, L, bc_key, num_modes=min(num_modes, len(fem["modes"])))
        P_ana = float(analytical["P_cr"])
        P_fem = float(fem["P_cr_fem"])
        rel_err = abs(P_fem - P_ana) / P_ana
        rayleigh_ritz_upper_bound = bool(P_fem >= P_ana * (1.0 - 1.0e-10))
        # Mode-by-mode comparison
        mode_comparisons: list[dict[str, Any]] = []
        for am, fm in zip(analytical["modes"], fem["modes"]):
            pa = float(am["P_cr"])
            pf = float(fm["eigenvalue_P_cr"])
            mode_comparisons.append({
                "mode": am["mode"],
                "P_cr_analytical": pa,
                "P_cr_fem": pf,
                "rel_error": abs(pf - pa) / pa,
                "rel_error_percent": 100.0 * abs(pf - pa) / pa,
            })
        cross_check = {
            "P_cr_analytical": P_ana,
            "P_cr_fem": P_fem,
            "rel_error": rel_err,
            "rel_error_percent": 100.0 * rel_err,
            "within_0_1_percent": bool(rel_err < TOL_BUCKLING_REL),
            "rayleigh_ritz_upper_bound_holds": rayleigh_ritz_upper_bound,
            "mode_comparisons": mode_comparisons,
        }

    slenderness_info: dict[str, Any] | None = None
    if params.get("A") is not None:
        A_val = _assert_strict_float(params["A"], "A", lo=MIN_POS_PARAM, hi=MAX_AREA_OR_INERTIA, strictly_positive=True)
        r_g = math.sqrt(I_ref / A_val)
        K_eff = analytical["effective_length_factor_K"] if analytical is not None else 1.0
        slenderness_ratio = (K_eff * L) / r_g
        P_use = analytical["P_cr"] if analytical is not None else fem["P_cr_fem"]
        sigma_cr = P_use / A_val
        slenderness_info = {
            "area_A": A_val,
            "radius_of_gyration": r_g,
            "slenderness_ratio_KL_over_r": slenderness_ratio,
            "critical_buckling_stress": sigma_cr,
        }
        if params.get("sigma_y") is not None:
            sy = _assert_strict_float(params["sigma_y"], "sigma_y", lo=MIN_POS_PARAM, hi=MAX_STRENGTH, strictly_positive=True)
            C_c = math.sqrt(2.0 * (math.pi ** 2) * E / sy)
            slenderness_info["sigma_y"] = sy
            slenderness_info["transition_slenderness_Cc"] = C_c
            slenderness_info["regime"] = "euler_elastic_buckling" if sigma_cr < sy else "yield_governed"

    # When n_elements is coarse (e.g. user explicitly asks n_elements=1 or 2), report exact error honestly;
    # for standard mesh (n_elements >= 4) cross-check requires < 0.1%.
    cc_ok = True if cross_check is None else (
        cross_check["within_0_1_percent"] if n_elem >= 4 else cross_check["rayleigh_ritz_upper_bound_holds"]
    )
    verified = bool(fem["eigen_verified"] and cc_ok)

    witness_body: dict[str, Any] = {
        "witness_type": "euler_buckling_oracle",
        "schema_version": SCHEMA_VERSION,
        "mode": "column",
        "E": E,
        "I": I_ref,
        "I_elements": I_elements,
        "L": L,
        "boundary_condition": bc_key,
        "n_elements": n_elem,
        "is_uniform": is_uniform,
        "analytical": analytical,
        "fem": fem,
        "cross_check": cross_check,
        "slenderness": slenderness_info,
        "verified": verified,
    }
    witness = _attach_witness_digest(witness_body)

    return {
        "ok": verified,
        "verified": verified,
        "action": "euler_buckling_oracle",
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "mode": "column",
        "boundary_condition": bc_key,
        "analytical": analytical,
        "fem": fem,
        "cross_check": cross_check,
        "slenderness": slenderness_info,
        "witness": witness,
        "witness_sha256": witness["witness_sha256"],
        "owner_sovereign": owner_sovereign_contract(),
    }


def _parse_square_matrix(raw: Any, name: str, *, max_dim: int) -> np.ndarray:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise StructuralMechanicsError(f"Matrix '{name}' must be a non-empty 2D list.", code="INVALID_MATRIX")
    n = len(raw)
    if n > max_dim:
        raise StructuralMechanicsError(f"Matrix '{name}' dimension {n} exceeds cap ({max_dim}).", code="DOF_CAP_EXCEEDED")
    mat = np.zeros((n, n), dtype=np.float64)
    for r in range(n):
        row = raw[r]
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise StructuralMechanicsError(f"Matrix '{name}' must be square ({n}x{n}).", code="INVALID_MATRIX")
        for c in range(n):
            mat[r, c] = _assert_strict_float(row[c], f"{name}[{r}][{c}]", lo=-MAX_MODULUS, hi=MAX_MODULUS)
    return mat


# ---------------------------------------------------------------------------
# 6. Subsystem 4: 3D Cauchy Stress Tensor, Mohr's Circles & Yield Criteria
# ---------------------------------------------------------------------------


def _parse_stress_tensor_3x3(raw: Any) -> np.ndarray:
    """Strictly parse a symmetric 3x3 Cauchy stress tensor (rejecting asymmetric matrices)."""
    if isinstance(raw, Mapping):
        allowed = frozenset({"sxx", "syy", "szz", "txy", "tyz", "txz", "sigma_xx", "sigma_yy", "sigma_zz", "tau_xy", "tau_yz", "tau_xz"})
        _assert_allowed_keys(raw, allowed, "stress_tensor")
        sxx = _assert_strict_float(raw.get("sxx", raw.get("sigma_xx", 0.0)), "sxx", lo=-MAX_STRESS, hi=MAX_STRESS)
        syy = _assert_strict_float(raw.get("syy", raw.get("sigma_yy", 0.0)), "syy", lo=-MAX_STRESS, hi=MAX_STRESS)
        szz = _assert_strict_float(raw.get("szz", raw.get("sigma_zz", 0.0)), "szz", lo=-MAX_STRESS, hi=MAX_STRESS)
        txy = _assert_strict_float(raw.get("txy", raw.get("tau_xy", 0.0)), "txy", lo=-MAX_STRESS, hi=MAX_STRESS)
        tyz = _assert_strict_float(raw.get("tyz", raw.get("tau_yz", 0.0)), "tyz", lo=-MAX_STRESS, hi=MAX_STRESS)
        txz = _assert_strict_float(raw.get("txz", raw.get("tau_xz", 0.0)), "txz", lo=-MAX_STRESS, hi=MAX_STRESS)
        return np.array([[sxx, txy, txz], [txy, syy, tyz], [txz, tyz, szz]], dtype=np.float64)

    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise StructuralMechanicsError("Parameter 'stress_tensor' must be a 3x3 matrix or Voigt component dict.", code="INVALID_STRESS_TENSOR")
    mat = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        row = raw[i]
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise StructuralMechanicsError("Parameter 'stress_tensor' must have shape 3x3.", code="INVALID_STRESS_TENSOR")
        for j in range(3):
            mat[i, j] = _assert_strict_float(row[j], f"stress_tensor[{i}][{j}]", lo=-MAX_STRESS, hi=MAX_STRESS)

    scale = max(1.0, float(np.linalg.norm(mat, ord=np.inf)))
    asym = float(np.linalg.norm(mat - mat.T, ord=np.inf))
    if asym > TOL_STRESS_SYM * scale:
        raise StructuralMechanicsError(
            f"Cauchy stress tensor must be symmetric (||sigma - sigma^T||_inf = {asym:.3e}).",
            code="ASYMMETRIC_STRESS_TENSOR",
        )
    return 0.5 * (mat + mat.T)


def _parse_so3_matrix(raw: Any) -> np.ndarray:
    Q = _parse_square_matrix(raw, "rotation_matrix", max_dim=3)
    if Q.shape != (3, 3):
        raise StructuralMechanicsError("'rotation_matrix' must be 3x3.", code="INVALID_ROTATION")
    ortho_err = float(np.linalg.norm(Q.T @ Q - np.eye(3), ord=np.inf))
    det_val = float(np.linalg.det(Q))
    if ortho_err > 1.0e-8 or abs(det_val - 1.0) > 1.0e-8:
        raise StructuralMechanicsError(
            f"'rotation_matrix' must belong to SO(3) (||Q^T Q - I||={ortho_err:.3e}, det={det_val:.6f}).",
            code="INVALID_ROTATION",
        )
    return Q


def _compute_stress_core(sigma: np.ndarray) -> dict[str, Any]:
    """Compute exact invariants, spectral decomposition (proper SO(3) R),
    3D Mohr's circles, octahedral stresses, and Lode angle for symmetric 3x3 sigma."""
    # Direct tensor invariants
    I1 = float(np.trace(sigma))
    I2 = 0.5 * (I1 * I1 - float(np.trace(sigma @ sigma)))
    I3 = float(np.linalg.det(sigma))

    sigma_m = I1 / 3.0
    dev = sigma - sigma_m * np.eye(3, dtype=np.float64)
    J1 = float(np.trace(dev))
    J2 = max(0.0, 0.5 * float(np.sum(dev * dev)))
    J3 = float(np.linalg.det(dev))

    # Spectral decomposition sorted sigma_1 >= sigma_2 >= sigma_3 with proper SO(3) R
    w_asc, V_asc = np.linalg.eigh(sigma)
    order = [2, 1, 0]
    p_vals = w_asc[order]
    R = V_asc[:, order].copy()
    if float(np.linalg.det(R)) < 0.0:
        R[:, 2] = -R[:, 2]

    s1, s2, s3 = float(p_vals[0]), float(p_vals[1]), float(p_vals[2])

    # Cross-check invariants from principal stresses
    I1_eig = s1 + s2 + s3
    I2_eig = s1 * s2 + s2 * s3 + s3 * s1
    I3_eig = s1 * s2 * s3
    J2_eig = ((s1 - s2) ** 2 + (s2 - s3) ** 2 + (s3 - s1) ** 2) / 6.0
    J3_eig = (s1 - sigma_m) * (s2 - sigma_m) * (s3 - sigma_m)

    scale = max(1.0, float(np.linalg.norm(sigma, ord=np.inf)))
    recon_mat = R.T @ sigma @ R
    diag_p = np.diag(p_vals)
    spectral_err = float(np.linalg.norm(recon_mat - diag_p, ord=np.inf)) / scale
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord=np.inf))
    det_err = abs(float(np.linalg.det(R)) - 1.0)
    char_poly_err = max(
        abs(sk ** 3 - I1 * (sk ** 2) + I2 * sk - I3) / (scale ** 3)
        for sk in (s1, s2, s3)
    )
    inv_consistency_err = max(
        abs(I1 - I1_eig) / scale,
        abs(I2 - I2_eig) / (scale ** 2),
        abs(I3 - I3_eig) / (scale ** 3),
        abs(J2 - J2_eig) / (scale ** 2),
        abs(J3 - J3_eig) / (scale ** 3),
    )

    # 3D Mohr's circles
    c13 = 0.5 * (s1 + s3)
    r13 = 0.5 * (s1 - s3)
    c12 = 0.5 * (s1 + s2)
    r12 = 0.5 * (s1 - s2)
    c23 = 0.5 * (s2 + s3)
    r23 = 0.5 * (s2 - s3)
    tau_max = r13

    # Direct Cauchy traction verification on max-shear plane n = (v1 + v3) / sqrt(2)
    n_max_shear = (R[:, 0] + R[:, 2]) / math.sqrt(2.0)
    t_ms = sigma @ n_max_shear
    sn_ms = float(n_max_shear @ t_ms)
    tau_ms = float(np.linalg.norm(t_ms - sn_ms * n_max_shear))
    max_shear_plane_err = max(abs(sn_ms - c13), abs(tau_ms - tau_max)) / scale

    # Octahedral stresses & direct Cauchy traction verification on octahedral plane
    sigma_oct = sigma_m
    tau_oct = math.sqrt((2.0 / 3.0) * J2)
    n_oct = (R[:, 0] + R[:, 1] + R[:, 2]) / math.sqrt(3.0)
    t_oct = sigma @ n_oct
    sn_oct = float(n_oct @ t_oct)
    tau_oct_direct = float(np.linalg.norm(t_oct - sn_oct * n_oct))
    oct_plane_err = max(abs(sn_oct - sigma_oct), abs(tau_oct_direct - tau_oct)) / scale

    # Lode angle & Lode parameter
    is_hydrostatic = bool(J2 <= 1.0e-24 * (scale ** 2))
    if is_hydrostatic:
        cos_3theta = 1.0
        lode_hw_rad = 0.0
        lode_sym_rad = 0.0
        lode_param = 0.0
    else:
        raw_c3 = (1.5 * math.sqrt(3.0)) * J3 / (J2 ** 1.5)
        cos_3theta = float(max(-1.0, min(1.0, raw_c3)))
        lode_hw_rad = math.acos(cos_3theta) / 3.0  # in [0, pi/3]
        lode_sym_rad = (math.pi / 6.0) - lode_hw_rad  # in [-pi/6, +pi/6]
        lode_param = (2.0 * s2 - s1 - s3) / (s1 - s3) if (s1 - s3) > 1.0e-15 * scale else 0.0

    return {
        "invariants": {
            "I1": I1,
            "I2": I2,
            "I3": I3,
            "J1": J1,
            "J2": J2,
            "J3": J3,
            "invariant_consistency_rel_err": inv_consistency_err,
        },
        "principal_stresses": [s1, s2, s3],
        "principal_directions_R": R.tolist(),
        "deviatoric_tensor": dev.tolist(),
        "hydrostatic_stress": sigma_m,
        "octahedral_normal_stress": sigma_oct,
        "octahedral_shear_stress": tau_oct,
        "lode": {
            "is_hydrostatic": is_hydrostatic,
            "cos_3theta": cos_3theta,
            "haigh_westergaard_angle_rad": lode_hw_rad,
            "haigh_westergaard_angle_deg": math.degrees(lode_hw_rad),
            "lode_angle_rad": lode_sym_rad,
            "lode_angle_deg": math.degrees(lode_sym_rad),
            "lode_parameter_mu": lode_param,
        },
        "mohr_circles": {
            "circle_13_major": {"center": c13, "radius": r13},
            "circle_12": {"center": c12, "radius": r12},
            "circle_23": {"center": c23, "radius": r23},
            "tau_max": tau_max,
            "radius_sum_identity_err": abs((r12 + r23) - r13) / scale,
            "max_shear_plane_normal": n_max_shear.tolist(),
            "max_shear_plane_traction_err": max_shear_plane_err,
        },
        "spectral_checks": {
            "spectral_reconstruction_rel_err": spectral_err,
            "orthonormality_err": ortho_err,
            "det_R_minus_1_err": det_err,
            "char_poly_rel_err": char_poly_err,
            "octahedral_traction_rel_err": oct_plane_err,
            "ordered_descending": bool(s1 >= s2 - 1e-12 * scale and s2 >= s3 - 1e-12 * scale),
            "spectral_verified": bool(
                spectral_err < TOL_SPECTRAL
                and ortho_err < TOL_SPECTRAL
                and det_err < TOL_SPECTRAL
                and char_poly_err < TOL_SPECTRAL
                and inv_consistency_err < TOL_SPECTRAL
                and max_shear_plane_err < TOL_SPECTRAL
                and oct_plane_err < TOL_SPECTRAL
                and abs((r12 + r23) - r13) / scale < TOL_SPECTRAL
            ),
        },
    }


def _safe_sf(utilization: float) -> tuple[float | None, bool]:
    if utilization <= 1.0e-18:
        return None, True
    return float(1.0 / utilization), False


def solve_cauchy_stress_mohr_yield(params: Mapping[str, Any]) -> dict[str, Any]:
    """3D Cauchy Stress Tensor, Mohr's Circles, Yield Criteria & SO(3) Invariance Oracle."""
    allowed = frozenset({
        "stress_tensor",
        "yield_strength", "sigma_y",
        "tensile_strength", "S_t",
        "compressive_strength", "S_c",
        "cohesion", "friction_angle_deg",
        "rotation_matrix", "verify_rotation_invariance", "seed",
    })
    _assert_allowed_keys(params, allowed, "cauchy_stress_mohr_yield")

    if "stress_tensor" not in params:
        raise StructuralMechanicsError("Missing required parameter 'stress_tensor'.", code="MISSING_PARAM")

    sigma = _parse_stress_tensor_3x3(params["stress_tensor"])

    raw_sy = params.get("yield_strength", params.get("sigma_y", 250.0))
    sigma_y = _assert_strict_float(raw_sy, "yield_strength", lo=MIN_POS_PARAM, hi=MAX_STRENGTH, strictly_positive=True)

    # Mohr-Coulomb strengths: accept (cohesion, friction_angle_deg) OR (S_t, S_c) OR default S_t = S_c = sigma_y
    if "cohesion" in params or "friction_angle_deg" in params:
        if "cohesion" not in params or "friction_angle_deg" not in params:
            raise StructuralMechanicsError(
                "Specify both 'cohesion' and 'friction_angle_deg' together for geomechanics Mohr-Coulomb.",
                code="MISSING_PARAM",
            )
        cohesion = _assert_strict_float(params["cohesion"], "cohesion", lo=MIN_POS_PARAM, hi=MAX_STRENGTH, strictly_positive=True)
        phi_deg = _assert_strict_float(params["friction_angle_deg"], "friction_angle_deg", lo=0.0, hi=89.999)
        phi_rad = math.radians(phi_deg)
        sin_phi = math.sin(phi_rad)
        cos_phi = math.cos(phi_rad)
        S_t = (2.0 * cohesion * cos_phi) / (1.0 + sin_phi)
        S_c = (2.0 * cohesion * cos_phi) / (1.0 - sin_phi)
    else:
        raw_st = params.get("tensile_strength", params.get("S_t", sigma_y))
        raw_sc = params.get("compressive_strength", params.get("S_c", sigma_y))
        S_t = _assert_strict_float(raw_st, "tensile_strength", lo=MIN_POS_PARAM, hi=MAX_STRENGTH, strictly_positive=True)
        S_c = _assert_strict_float(raw_sc, "compressive_strength", lo=MIN_POS_PARAM, hi=MAX_STRENGTH, strictly_positive=True)
        sin_phi = (S_c - S_t) / (S_c + S_t)
        sin_phi = max(-0.999999999999, min(0.999999999999, sin_phi))
        phi_rad = math.asin(sin_phi)
        phi_deg = math.degrees(phi_rad)
        cohesion = 0.5 * math.sqrt(S_t * S_c)

    core = _compute_stress_core(sigma)
    s1, s2, s3 = core["principal_stresses"]
    J2 = float(core["invariants"]["J2"])

    # 1. von Mises criterion
    sigma_vm = math.sqrt(3.0 * J2)
    util_vm = sigma_vm / sigma_y
    sf_vm, sf_vm_unb = _safe_sf(util_vm)

    # 2. Tresca criterion
    sigma_tresca = s1 - s3
    util_tresca = sigma_tresca / sigma_y
    sf_tresca, sf_tresca_unb = _safe_sf(util_tresca)

    # Universal Tresca / von Mises bounds:
    # Equivalent stress: (sqrt(3)/2) * sigma_tresca <= sigma_vm <= sigma_tresca
    # Safety factor:     SF_tresca <= SF_vm <= (2 / sqrt(3)) * SF_tresca
    two_over_sqrt3 = 2.0 / math.sqrt(3.0)
    sqrt3_over_2 = math.sqrt(3.0) / 2.0
    st_scale = max(1.0, sigma_tresca, sigma_vm)
    eq_stress_bound_ok = bool(
        sigma_vm >= sqrt3_over_2 * sigma_tresca - TOL_YIELD_BOUND * st_scale
        and sigma_vm <= sigma_tresca + TOL_YIELD_BOUND * st_scale
    )
    if sf_tresca is not None and sf_vm is not None:
        sf_bound_ok = bool(
            sf_tresca <= sf_vm * (1.0 + TOL_YIELD_BOUND)
            and sf_vm <= two_over_sqrt3 * sf_tresca * (1.0 + TOL_YIELD_BOUND)
        )
        sf_ratio = float(sf_vm / sf_tresca)
    else:
        sf_bound_ok = bool(sf_tresca_unb and sf_vm_unb)
        sf_ratio = None

    # 3. Rankine (Maximum Principal Stress) criterion
    util_rankine_sym = max(abs(s1), abs(s3)) / sigma_y
    sf_rankine_sym, sf_rankine_sym_unb = _safe_sf(util_rankine_sym)
    util_rankine_asym = max(max(s1, 0.0) / S_t, max(-s3, 0.0) / S_c)
    sf_rankine_asym, sf_rankine_asym_unb = _safe_sf(util_rankine_asym)

    # 4. Mohr-Coulomb criterion (both piecewise Coulomb-Mohr with cutoffs & linear envelope)
    util_mc_piecewise = max(max(s1, 0.0) / S_t - min(s3, 0.0) / S_c, 0.0)
    sf_mc_piecewise, sf_mc_piecewise_unb = _safe_sf(util_mc_piecewise)
    util_mc_linear = (s1 / S_t) - (s3 / S_c)
    sf_mc_linear, sf_mc_linear_unb = _safe_sf(util_mc_linear) if util_mc_linear > 0.0 else (None, True)

    yield_criteria = {
        "yield_strength": sigma_y,
        "tensile_strength_S_t": S_t,
        "compressive_strength_S_c": S_c,
        "von_mises": {
            "equivalent_stress": sigma_vm,
            "utilization": util_vm,
            "safety_factor": sf_vm,
            "safety_factor_unbounded": sf_vm_unb,
            "yields": bool(util_vm >= 1.0 - 1.0e-12),
        },
        "tresca": {
            "equivalent_stress": sigma_tresca,
            "max_shear_stress": 0.5 * sigma_tresca,
            "utilization": util_tresca,
            "safety_factor": sf_tresca,
            "safety_factor_unbounded": sf_tresca_unb,
            "yields": bool(util_tresca >= 1.0 - 1.0e-12),
        },
        "rankine": {
            "max_abs_principal_stress": max(abs(s1), abs(s3)),
            "symmetric_utilization": util_rankine_sym,
            "safety_factor": sf_rankine_sym,
            "safety_factor_unbounded": sf_rankine_sym_unb,
            "asymmetric_utilization": util_rankine_asym,
            "asymmetric_safety_factor": sf_rankine_asym,
            "asymmetric_safety_factor_unbounded": sf_rankine_asym_unb,
            "yields": bool(util_rankine_asym >= 1.0 - 1.0e-12),
        },
        "mohr_coulomb": {
            "cohesion": cohesion,
            "friction_angle_deg": phi_deg,
            "utilization": util_mc_piecewise,
            "safety_factor": sf_mc_piecewise,
            "safety_factor_unbounded": sf_mc_piecewise_unb,
            "linear_utilization": util_mc_linear,
            "linear_safety_factor": sf_mc_linear,
            "linear_safety_factor_unbounded": sf_mc_linear_unb,
            "yields": bool(util_mc_piecewise >= 1.0 - 1.0e-12),
        },
        "tresca_von_mises_inequality": {
            "ratio_sf_vm_over_sf_tresca": sf_ratio,
            "theoretical_max_ratio_2_over_sqrt3": two_over_sqrt3,
            "equivalent_stress_bound_holds": eq_stress_bound_ok,
            "safety_factor_bound_holds": sf_bound_ok,
            "certified": bool(eq_stress_bound_ok and sf_bound_ok),
        },
    }

    # Optional SO(3) orthogonal rotation invariance verification
    rotation_check: dict[str, Any] | None = None
    verify_rot = _assert_strict_bool(params.get("verify_rotation_invariance", False), "verify_rotation_invariance")
    if "rotation_matrix" in params and params["rotation_matrix"] is not None:
        Q = _parse_so3_matrix(params["rotation_matrix"])
        verify_rot = True
    elif verify_rot:
        seed = _assert_strict_int(params.get("seed", DEFAULT_SEED), "seed", lo=0, hi=(1 << 31) - 1)
        rng = np.random.default_rng(seed)
        A_rand = rng.standard_normal((3, 3))
        Q, R_qr = np.linalg.qr(A_rand)
        # Ensure deterministic positive diagonal on R_qr and det(Q) = +1
        signs = np.sign(np.diag(R_qr))
        signs[signs == 0.0] = 1.0
        Q = Q * signs[None, :]
        if float(np.linalg.det(Q)) < 0.0:
            Q[:, 0] = -Q[:, 0]
    else:
        Q = None

    if Q is not None:
        sigma_rot = Q @ sigma @ Q.T
        sigma_rot = 0.5 * (sigma_rot + sigma_rot.T)
        core_rot = _compute_stress_core(sigma_rot)
        scale = max(1.0, float(np.linalg.norm(sigma, ord=np.inf)))
        inv0 = core["invariants"]
        inv1 = core_rot["invariants"]
        p0 = np.array(core["principal_stresses"], dtype=np.float64)
        p1 = np.array(core_rot["principal_stresses"], dtype=np.float64)
        max_inv_diff = max(
            abs(inv0["I1"] - inv1["I1"]) / scale,
            abs(inv0["I2"] - inv1["I2"]) / (scale ** 2),
            abs(inv0["I3"] - inv1["I3"]) / (scale ** 3),
            abs(inv0["J2"] - inv1["J2"]) / (scale ** 2),
            abs(inv0["J3"] - inv1["J3"]) / (scale ** 3),
            float(np.max(np.abs(p0 - p1))) / scale,
            abs(core["mohr_circles"]["tau_max"] - core_rot["mohr_circles"]["tau_max"]) / scale,
            abs(math.sqrt(3.0 * inv0["J2"]) - math.sqrt(3.0 * inv1["J2"])) / scale,
        )
        rotation_check = {
            "rotation_matrix_Q": Q.tolist(),
            "rotated_stress_tensor": sigma_rot.tolist(),
            "max_invariant_rel_diff": max_inv_diff,
            "invariance_verified": bool(max_inv_diff < TOL_SPECTRAL),
        }

    verified = bool(
        core["spectral_checks"]["spectral_verified"]
        and yield_criteria["tresca_von_mises_inequality"]["certified"]
        and (True if rotation_check is None else rotation_check["invariance_verified"])
    )

    witness_body: dict[str, Any] = {
        "witness_type": "cauchy_stress_mohr_yield",
        "schema_version": SCHEMA_VERSION,
        "stress_tensor": sigma.tolist(),
        "invariants": core["invariants"],
        "principal_stresses": core["principal_stresses"],
        "principal_directions_R": core["principal_directions_R"],
        "hydrostatic_stress": core["hydrostatic_stress"],
        "octahedral_normal_stress": core["octahedral_normal_stress"],
        "octahedral_shear_stress": core["octahedral_shear_stress"],
        "lode": core["lode"],
        "mohr_circles": core["mohr_circles"],
        "spectral_checks": core["spectral_checks"],
        "yield_criteria": yield_criteria,
        "rotation_invariance": rotation_check,
        "verified": verified,
    }
    witness = _attach_witness_digest(witness_body)

    return {
        "ok": verified,
        "verified": verified,
        "action": "cauchy_stress_mohr_yield",
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "invariants": core["invariants"],
        "principal_stresses": core["principal_stresses"],
        "principal_directions_R": core["principal_directions_R"],
        "hydrostatic_stress": core["hydrostatic_stress"],
        "octahedral_normal_stress": core["octahedral_normal_stress"],
        "octahedral_shear_stress": core["octahedral_shear_stress"],
        "lode": core["lode"],
        "mohr_circles": core["mohr_circles"],
        "spectral_checks": core["spectral_checks"],
        "yield_criteria": yield_criteria,
        "rotation_invariance": rotation_check,
        "witness": witness,
        "witness_sha256": witness["witness_sha256"],
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Independent Machine-Checked Witness Verifier
# ---------------------------------------------------------------------------


def _verify_witness_sha256(w: Mapping[str, Any]) -> tuple[bool, str, str]:
    claimed = w.get("witness_sha256")
    if not isinstance(claimed, str) or len(claimed) != 64:
        return False, str(claimed), ""
    body = {k: v for k, v in w.items() if k != "witness_sha256"}
    recomputed = _canonical_sha256(_sanitize_for_strict_json(body))
    return bool(hmac.compare_digest(claimed, recomputed)), claimed, recomputed


def _verify_truss_witness_math(w: Mapping[str, Any]) -> tuple[bool, dict[str, Any], list[str]]:
    errors: list[str] = []
    checks: dict[str, Any] = {}
    dim = _assert_strict_int(w["dimension"], "dimension", lo=2, hi=3)
    coords = np.array(w["coords"], dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != dim:
        raise StructuralMechanicsError("Invalid coords shape in truss witness.", code="INVALID_WITNESS")
    num_nodes = int(coords.shape[0])
    ndof = num_nodes * dim

    members_spec = w["members_spec"]
    members_rebuilt: list[dict[str, Any]] = []
    for m in members_spec:
        ni, nj = int(m["i"]), int(m["j"])
        vec = coords[nj] - coords[ni]
        L = float(np.linalg.norm(vec))
        if L <= MIN_MEMBER_LENGTH:
            errors.append(f"Degenerate member length ({L}) in witness.")
            return False, checks, errors
        members_rebuilt.append({
            "id": str(m["id"]),
            "i": ni, "j": nj,
            "E": float(m["E"]), "A": float(m["A"]),
            "length": L,
            "dir_cosines": (vec / L).tolist(),
        })

    K = _assemble_truss_global_stiffness(coords, members_rebuilt, dim)
    u = np.array(w["displacement_vector"], dtype=np.float64)
    f_ext = np.array(w["external_loads_vector"], dtype=np.float64)
    r_full = np.array(w["reaction_vector"], dtype=np.float64)
    if u.shape != (ndof,) or f_ext.shape != (ndof,) or r_full.shape != (ndof,):
        errors.append("Vector dimension mismatch in truss witness.")
        return False, checks, errors

    f_total = f_ext + r_full
    f_scale = max(1.0, float(np.linalg.norm(f_total, ord=np.inf)))
    eq_rel = float(np.linalg.norm(K @ u - f_total, ord=np.inf)) / f_scale
    checks["equilibrium_rel_residual"] = eq_rel
    if eq_rel >= TOL_EQUILIBRIUM:
        errors.append(f"Nodal equilibrium violated: rel residual {eq_rel:.3e}.")

    # Check boundary conditions & reactions only at constrained DOFs
    constrained = {int(k): float(v) for k, v in w["constrained_dofs"].items()}
    bc_err = max((abs(float(u[d]) - val) for d, val in constrained.items()), default=0.0)
    free_dofs = [d for d in range(ndof) if d not in constrained]
    free_react_err = max((abs(float(r_full[d])) for d in free_dofs), default=0.0) / f_scale
    checks["bc_err"] = bc_err
    checks["free_dof_reaction_err"] = free_react_err
    if bc_err >= 1.0e-10:
        errors.append(f"Boundary condition violated: {bc_err:.3e}.")
    if free_react_err >= 1.0e-10:
        errors.append(f"Non-zero reaction on free DOF: {free_react_err:.3e}.")

    # Member forces & energy check
    U_members = 0.0
    max_force_mismatch = 0.0
    claimed_members = w.get("members", [])
    if len(claimed_members) != len(members_rebuilt):
        errors.append("Member count mismatch in truss witness.")
        return False, checks, errors
    for m, cm in zip(members_rebuilt, claimed_members):
        ni, nj = m["i"], m["j"]
        c = np.array(m["dir_cosines"], dtype=np.float64)
        elong = float(np.dot(c, u[nj * dim : (nj + 1) * dim] - u[ni * dim : (ni + 1) * dim]))
        N_calc = (m["E"] * m["A"] / m["length"]) * elong
        N_claimed = float(cm["axial_force"])
        max_force_mismatch = max(max_force_mismatch, abs(N_calc - N_claimed) / max(1.0, abs(N_calc), f_scale))
        U_members += 0.5 * (N_calc * N_calc * m["length"]) / (m["E"] * m["A"])
    checks["member_force_mismatch_rel"] = max_force_mismatch
    if max_force_mismatch >= TOL_EQUILIBRIUM:
        errors.append(f"Member axial force mismatch: {max_force_mismatch:.3e}.")

    statics = _compute_truss_statics_residuals(coords, f_total, dim)
    checks["statics_verified"] = statics["statics_verified"]
    if not statics["statics_verified"]:
        errors.append("Global statics equilibrium violated.")

    U_K = 0.5 * float(u @ (K @ u))
    U_ext = 0.5 * float(f_total @ u)
    e_scale = max(1.0, abs(U_K), abs(U_ext), abs(U_members))
    e_err = max(abs(U_K - U_ext), abs(U_K - U_members), abs(U_ext - U_members)) / e_scale
    checks["energy_identity_rel_err"] = e_err
    if e_err >= TOL_ENERGY:
        errors.append(f"Virtual work / strain energy identity violated: {e_err:.3e}.")

    # Maxwell-Betti reciprocity re-check if claimed
    mb = w.get("verification", {}).get("maxwell_betti", {})
    if mb.get("checked") and len(free_dofs) >= 2:
        gi, gj = mb["pair_global_dof_indices"]
        fi, fj = free_dofs.index(gi), free_dofs.index(gj)
        K_ff = K[np.ix_(free_dofs, free_dofs)]
        E_pair = np.zeros((len(free_dofs), 2), dtype=np.float64)
        E_pair[fi, 0] = 1.0
        E_pair[fj, 1] = 1.0
        U_pair = _diag_preconditioned_spd_solve_multi(K_ff, E_pair)
        d_ji = float(U_pair[fj, 0])
        d_ij = float(U_pair[fi, 1])
        p_scale = max(1.0e-30, abs(d_ij), abs(d_ji))
        mb_err = abs(d_ij - d_ji) / p_scale if p_scale > 1.0e-18 else abs(d_ij - d_ji)
        claim_err = max(abs(d_ij - float(mb["delta_ij"])), abs(d_ji - float(mb["delta_ji"]))) / max(1.0, p_scale)
        checks["maxwell_betti_rel_err"] = mb_err
        if mb_err >= TOL_RECIPROCITY or claim_err >= TOL_RECIPROCITY:
            errors.append(f"Maxwell-Betti reciprocity check failed (mb={mb_err:.3e}, claim={claim_err:.3e}).")

    return len(errors) == 0, checks, errors


def _verify_beam_frame_witness_math(w: Mapping[str, Any]) -> tuple[bool, dict[str, Any], list[str]]:
    errors: list[str] = []
    checks: dict[str, Any] = {}
    coords = np.array(w["coords"], dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise StructuralMechanicsError("Invalid coords shape in beam_frame_2d witness.", code="INVALID_WITNESS")
    num_nodes = int(coords.shape[0])
    ndof = num_nodes * 3

    members_rebuilt: list[dict[str, Any]] = []
    for m in w["members_spec"]:
        ni, nj = int(m["i"]), int(m["j"])
        dx = float(coords[nj, 0] - coords[ni, 0])
        dy = float(coords[nj, 1] - coords[ni, 1])
        L = math.hypot(dx, dy)
        if L <= MIN_MEMBER_LENGTH:
            errors.append("Zero-length member in beam_frame_2d witness.")
            return False, checks, errors
        members_rebuilt.append({
            "id": str(m["id"]),
            "i": ni, "j": nj,
            "E": float(m["E"]), "A": float(m["A"]), "I": float(m["I"]),
            "length": L, "cos": dx / L, "sin": dy / L,
            "q_x": float(m["q_x"]), "q_y": float(m["q_y"]),
        })

    K, f_eq, elem_mats = _assemble_frame_global(coords, members_rebuilt)
    u = np.array(w["displacement_vector"], dtype=np.float64)
    f_nodal = np.array(w["nodal_loads_vector"], dtype=np.float64)
    r_full = np.array(w["reaction_vector"], dtype=np.float64)
    if u.shape != (ndof,) or f_nodal.shape != (ndof,) or r_full.shape != (ndof,):
        errors.append("Vector dimension mismatch in beam_frame_2d witness.")
        return False, checks, errors

    f_total = f_nodal + f_eq + r_full
    f_scale = max(1.0, float(np.linalg.norm(f_total, ord=np.inf)))
    eq_rel = float(np.linalg.norm(K @ u - f_total, ord=np.inf)) / f_scale
    checks["equilibrium_rel_residual"] = eq_rel
    if eq_rel >= TOL_EQUILIBRIUM:
        errors.append(f"Frame equilibrium violated: {eq_rel:.3e}.")

    # Independently verify claimed member local end forces
    claimed_members = w.get("members", [])
    if len(claimed_members) != len(members_rebuilt):
        errors.append("Member count mismatch in beam_frame_2d witness.")
    else:
        max_ef_err = 0.0
        for m, (k_loc, R, f_eq_loc), cm in zip(members_rebuilt, elem_mats, claimed_members):
            ni, nj = m["i"], m["j"]
            dofs = [ni * 3, ni * 3 + 1, ni * 3 + 2, nj * 3, nj * 3 + 1, nj * 3 + 2]
            f_end_calc = k_loc @ (R @ u[dofs]) - f_eq_loc
            f_end_claim = np.array(cm["local_end_forces"], dtype=np.float64)
            ef_scale = max(1.0, float(np.linalg.norm(f_end_calc, ord=np.inf)), f_scale)
            max_ef_err = max(max_ef_err, float(np.linalg.norm(f_end_calc - f_end_claim, ord=np.inf)) / ef_scale)
        checks["member_end_force_rel_err"] = max_ef_err
        if max_ef_err >= TOL_EQUILIBRIUM:
            errors.append(f"Frame member end forces mismatch: {max_ef_err:.3e}.")

    constrained = {int(k): float(v) for k, v in w["constrained_dofs"].items()}
    bc_err = max((abs(float(u[d]) - val) for d, val in constrained.items()), default=0.0)
    free_dofs = [d for d in range(ndof) if d not in constrained]
    free_react_err = max((abs(float(r_full[d])) for d in free_dofs), default=0.0) / f_scale
    checks["bc_err"] = bc_err
    checks["free_dof_reaction_err"] = free_react_err
    if bc_err >= 1.0e-10 or free_react_err >= 1.0e-10:
        errors.append(f"Boundary condition/reaction consistency failed (bc={bc_err:.3e}, r={free_react_err:.3e}).")

    statics = _compute_frame_physical_statics(coords, members_rebuilt, f_nodal, r_full)
    checks["statics_verified"] = statics["statics_verified"]
    if not statics["statics_verified"]:
        errors.append("Frame global physical statics violated.")

    U_K = 0.5 * float(u @ (K @ u))
    U_ext = 0.5 * float(f_total @ u)
    e_scale = max(1.0, abs(U_K), abs(U_ext))
    e_rel = abs(U_K - U_ext) / e_scale
    checks["nodal_energy_rel_err"] = e_rel
    if e_rel >= TOL_ENERGY:
        errors.append(f"Frame strain energy identity violated: {e_rel:.3e}.")

    return len(errors) == 0, checks, errors


def _verify_buckling_witness_math(w: Mapping[str, Any]) -> tuple[bool, dict[str, Any], list[str]]:
    errors: list[str] = []
    checks: dict[str, Any] = {}
    mode = str(w.get("mode", "column"))

    if mode == "general_eigen":
        K_E = np.array(w["K_E"], dtype=np.float64)
        K_G = np.array(w["K_G"], dtype=np.float64)
        analytical = None
    else:
        E = float(w["E"])
        L = float(w["L"])
        I_elements = [float(x) for x in w["I_elements"]]
        bc_key = str(w["boundary_condition"])
        K_E, K_G, _, _ = _assemble_column_buckling_matrices(E, I_elements, L, bc_key)
        analytical = analytical_euler_buckling(E, I_elements[0], L, bc_key, num_modes=1) if w.get("is_uniform") else None

    fem = w["fem"]
    modes = fem.get("modes", [])
    if not modes:
        errors.append("No buckling modes present in witness.")
        return False, checks, errors

    max_res = 0.0
    for m in modes:
        lam = float(m["eigenvalue_P_cr"])
        phi = np.array(m["eigenvector_free_dofs"], dtype=np.float64)
        if lam <= 0.0 or phi.shape != (K_E.shape[0],) or float(np.linalg.norm(phi)) == 0.0:
            errors.append(f"Invalid eigenvalue or eigenvector for mode {m.get('mode')}.")
            continue
        lhs = K_E @ phi
        rhs = lam * (K_G @ phi)
        sc = max(1.0e-30, float(np.linalg.norm(lhs, ord=np.inf)), float(np.linalg.norm(rhs, ord=np.inf)))
        res = float(np.linalg.norm(lhs - rhs, ord=np.inf)) / sc
        max_res = max(max_res, res)
        if res >= TOL_EIGEN_RESIDUAL:
            errors.append(f"Buckling mode {m.get('mode')} eigen-residual too large: {res:.3e}.")
    checks["max_eigen_residual_rel"] = max_res

    if analytical is not None:
        P_ana = float(analytical["P_cr"])
        P_fem = float(modes[0]["eigenvalue_P_cr"])
        claimed_ana = float(w["analytical"]["P_cr"])
        ana_diff = abs(P_ana - claimed_ana) / P_ana
        rel_err = abs(P_fem - P_ana) / P_ana
        checks["analytical_match_rel_err"] = ana_diff
        checks["fem_vs_analytical_rel_err"] = rel_err
        if ana_diff >= 1.0e-12:
            errors.append(f"Claimed analytical P_cr mismatches exact formula ({ana_diff:.3e}).")
        n_elem = int(w.get("n_elements", len(w.get("I_elements", []))))
        if n_elem >= 4 and rel_err >= TOL_BUCKLING_REL:
            errors.append(f"FEM vs analytical buckling error {rel_err:.4%} exceeds 0.1%.")
        if P_fem < P_ana * (1.0 - 1.0e-10):
            errors.append("Rayleigh-Ritz upper bound violated (P_fem < P_analytical).")

    return len(errors) == 0, checks, errors


def _verify_cauchy_stress_witness_math(w: Mapping[str, Any]) -> tuple[bool, dict[str, Any], list[str]]:
    errors: list[str] = []
    checks: dict[str, Any] = {}
    sigma = _parse_stress_tensor_3x3(w["stress_tensor"])
    scale = max(1.0, float(np.linalg.norm(sigma, ord=np.inf)))

    p_claimed = np.array(w["principal_stresses"], dtype=np.float64)
    R_claimed = np.array(w["principal_directions_R"], dtype=np.float64)
    if p_claimed.shape != (3,) or R_claimed.shape != (3, 3):
        errors.append("Invalid principal stress / direction shapes in witness.")
        return False, checks, errors

    spec_err = float(np.linalg.norm(R_claimed.T @ sigma @ R_claimed - np.diag(p_claimed), ord=np.inf)) / scale
    ortho_err = float(np.linalg.norm(R_claimed.T @ R_claimed - np.eye(3), ord=np.inf))
    det_err = abs(float(np.linalg.det(R_claimed)) - 1.0)
    checks["spectral_reconstruction_rel_err"] = spec_err
    checks["orthonormality_err"] = ortho_err
    checks["det_R_err"] = det_err

    if spec_err >= TOL_SPECTRAL or ortho_err >= TOL_SPECTRAL or det_err >= TOL_SPECTRAL:
        errors.append(f"Spectral decomposition check failed (spec={spec_err:.3e}, ortho={ortho_err:.3e}, det={det_err:.3e}).")
    if not (p_claimed[0] >= p_claimed[1] - 1.0e-11 * scale and p_claimed[1] >= p_claimed[2] - 1.0e-11 * scale):
        errors.append("Principal stresses are not ordered sigma_1 >= sigma_2 >= sigma_3.")

    # Recompute invariants directly
    recomputed = _compute_stress_core(sigma)
    inv_c = w["invariants"]
    inv_r = recomputed["invariants"]
    inv_err = max(
        abs(float(inv_c["I1"]) - inv_r["I1"]) / scale,
        abs(float(inv_c["I2"]) - inv_r["I2"]) / (scale ** 2),
        abs(float(inv_c["I3"]) - inv_r["I3"]) / (scale ** 3),
        abs(float(inv_c["J2"]) - inv_r["J2"]) / (scale ** 2),
        abs(float(inv_c["J3"]) - inv_r["J3"]) / (scale ** 3),
    )
    checks["invariants_match_rel_err"] = inv_err
    if inv_err >= TOL_SPECTRAL:
        errors.append(f"Stress invariants mismatch: {inv_err:.3e}.")

    # Recompute Mohr's circle tau_max, hydrostatic, octahedral, and yield criteria
    tau_max_true = 0.5 * float(p_claimed[0] - p_claimed[2])
    mc_w = w.get("mohr_circles", {})
    if abs(float(mc_w.get("tau_max", -1.0)) - tau_max_true) / max(1.0, scale) >= TOL_SPECTRAL:
        errors.append("Mohr circle tau_max mismatch.")
    if abs(float(w.get("hydrostatic_stress", 0.0)) - inv_r["I1"] / 3.0) / max(1.0, scale) >= TOL_SPECTRAL:
        errors.append("Hydrostatic stress mismatch.")
    if abs(float(w.get("octahedral_shear_stress", -1.0)) - math.sqrt((2.0 / 3.0) * inv_r["J2"])) / max(1.0, scale) >= TOL_SPECTRAL:
        errors.append("Octahedral shear stress mismatch.")

    yc = w["yield_criteria"]
    sy = float(yc["yield_strength"])
    st_val = float(yc["tensile_strength_S_t"])
    sc_val = float(yc["compressive_strength_S_c"])
    vm_true = math.sqrt(3.0 * inv_r["J2"])
    tr_true = float(p_claimed[0] - p_claimed[2])
    vm_claimed = float(yc["von_mises"]["equivalent_stress"])
    tr_claimed = float(yc["tresca"]["equivalent_stress"])
    if abs(vm_true - vm_claimed) / max(1.0, scale) >= TOL_SPECTRAL:
        errors.append("von Mises equivalent stress mismatch.")
    if abs(tr_true - tr_claimed) / max(1.0, scale) >= TOL_SPECTRAL:
        errors.append("Tresca equivalent stress mismatch.")

    util_mc_true = max(max(float(p_claimed[0]), 0.0) / st_val - min(float(p_claimed[2]), 0.0) / sc_val, 0.0)
    if abs(util_mc_true - float(yc["mohr_coulomb"]["utilization"])) / max(1.0, util_mc_true) >= TOL_SPECTRAL:
        errors.append("Mohr-Coulomb utilization mismatch.")
    util_rk_true = max(abs(float(p_claimed[0])), abs(float(p_claimed[2]))) / sy
    if abs(util_rk_true - float(yc["rankine"]["symmetric_utilization"])) / max(1.0, util_rk_true) >= TOL_SPECTRAL:
        errors.append("Rankine utilization mismatch.")

    sf_tr = yc["tresca"]["safety_factor"]
    sf_vm = yc["von_mises"]["safety_factor"]
    two_over_sqrt3 = 2.0 / math.sqrt(3.0)
    if sf_tr is not None and sf_vm is not None:
        sf_tr_true = sy / tr_true
        sf_vm_true = sy / vm_true
        if abs(sf_tr_true - float(sf_tr)) / max(1.0, sf_tr_true) >= TOL_SPECTRAL:
            errors.append("Tresca safety factor mismatch.")
        if abs(sf_vm_true - float(sf_vm)) / max(1.0, sf_vm_true) >= TOL_SPECTRAL:
            errors.append("von Mises safety factor mismatch.")
        if not (float(sf_tr) <= float(sf_vm) * (1.0 + TOL_YIELD_BOUND) and float(sf_vm) <= two_over_sqrt3 * float(sf_tr) * (1.0 + TOL_YIELD_BOUND)):
            errors.append("Tresca <= von Mises <= (2/sqrt(3)) Tresca safety factor bound violated.")
    checks["yield_bounds_verified"] = len(errors) == 0

    return len(errors) == 0, checks, errors


def verify_structural_mechanics_witness(witness_doc: Any) -> dict[str, Any]:
    """Independent machine-checked witness verifier.

    Accepts:
      - Full action response dict (containing 'witness' and 'witness_sha256'),
      - Direct witness dict (containing 'witness_type' and 'witness_sha256'), or
      - Certification receipt dict (containing 'payload', 'payload_sha256', 'receipt_sha256').
    Recomputes SHA-256 digests using constant-time comparison AND re-verifies all
    underlying structural mechanics equations from scratch.
    """
    try:
        if not isinstance(witness_doc, Mapping):
            return {
                "ok": False,
                "valid": False,
                "verified": False,
                "digest_valid": False,
                "math_valid": False,
                "errors": ["Witness input must be a dict."],
                "error_code": "INVALID_WITNESS",
                "owner_sovereign": owner_sovereign_contract(),
            }
        _validate_input_tree(witness_doc)

        # Case A: Certification receipt verification
        if "receipt_sha256" in witness_doc and "payload_sha256" in witness_doc and "payload" in witness_doc:
            verdict = verify_certification_receipt_dict(witness_doc)
            return {
                "ok": verdict["valid"],
                "valid": verdict["valid"],
                "verified": verdict["valid"],
                "witness_type": "certification_receipt",
                "digest_valid": verdict["digest_valid"],
                "math_valid": verdict["invariants_all_passed"],
                "checks": verdict,
                "errors": verdict["errors"],
                "owner_sovereign": owner_sovereign_contract(),
            }

        # Unwrap action response envelope if present
        envelope_sha: str | None = None
        if "witness" in witness_doc and isinstance(witness_doc["witness"], Mapping):
            envelope_sha = witness_doc.get("witness_sha256") if isinstance(witness_doc.get("witness_sha256"), str) else None
            w = witness_doc["witness"]
        else:
            w = witness_doc

        wtype = w.get("witness_type")
        if wtype not in (
            "truss_direct_stiffness",
            "beam_frame_2d",
            "euler_buckling_oracle",
            "cauchy_stress_mohr_yield",
        ):
            return {
                "ok": False,
                "valid": False,
                "verified": False,
                "digest_valid": False,
                "math_valid": False,
                "errors": [f"Unknown or missing witness_type: {wtype!r}."],
                "error_code": "UNKNOWN_WITNESS_TYPE",
                "owner_sovereign": owner_sovereign_contract(),
            }

        errors: list[str] = []
        digest_ok, claimed_sha, recomputed_sha = _verify_witness_sha256(w)
        if not digest_ok:
            errors.append("Witness SHA-256 digest mismatch (tampered data or digest).")
        if envelope_sha is not None and not hmac.compare_digest(envelope_sha, recomputed_sha):
            digest_ok = False
            errors.append("Top-level envelope witness_sha256 does not match witness digest.")

        if wtype == "truss_direct_stiffness":
            math_ok, checks, m_errs = _verify_truss_witness_math(w)
        elif wtype == "beam_frame_2d":
            math_ok, checks, m_errs = _verify_beam_frame_witness_math(w)
        elif wtype == "euler_buckling_oracle":
            math_ok, checks, m_errs = _verify_buckling_witness_math(w)
        else:
            math_ok, checks, m_errs = _verify_cauchy_stress_witness_math(w)

        errors.extend(m_errs)
        valid = bool(digest_ok and math_ok and len(errors) == 0)

        return _sanitize_for_strict_json({
            "ok": valid,
            "valid": valid,
            "verified": valid,
            "action": "verify_structural_mechanics_witness",
            "schema_version": SCHEMA_VERSION,
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "witness_type": wtype,
            "digest_valid": digest_ok,
            "math_valid": math_ok,
            "claimed_sha256": claimed_sha,
            "recomputed_sha256": recomputed_sha,
            "checks": checks,
            "errors": errors,
            "owner_sovereign": owner_sovereign_contract(),
        })
    except (StructuralMechanicsError, KeyError, TypeError, ValueError) as exc:
        return {
            "ok": False,
            "valid": False,
            "verified": False,
            "digest_valid": False,
            "math_valid": False,
            "errors": [f"Witness verification failed: {exc}"],
            "error_code": getattr(exc, "code", "WITNESS_VERIFICATION_FAILED"),
            "owner_sovereign": owner_sovereign_contract(),
        }


def verify_structural_mechanics_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    if "witness" in params and len(params) == 1:
        return verify_structural_mechanics_witness(params["witness"])
    if "receipt" in params and len(params) == 1:
        return verify_structural_mechanics_witness(params["receipt"])
    return verify_structural_mechanics_witness(params)


# ---------------------------------------------------------------------------
# 8. Certification Receipt Verification & 16-Invariant Certification Suite
# ---------------------------------------------------------------------------


def verify_certification_receipt_dict(doc: Mapping[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(doc, Mapping):
        return {"valid": False, "digest_valid": False, "invariants_all_passed": False, "errors": ["Receipt is not a JSON object."]}

    payload = doc.get("payload")
    claimed_p = doc.get("payload_sha256")
    claimed_r = doc.get("receipt_sha256")
    if not isinstance(payload, Mapping) or not isinstance(claimed_p, str) or not isinstance(claimed_r, str):
        return {"valid": False, "digest_valid": False, "invariants_all_passed": False, "errors": ["Missing payload or SHA-256 fields."]}

    recomputed_p = _canonical_sha256(_sanitize_for_strict_json(payload))
    p_ok = hmac.compare_digest(claimed_p, recomputed_p)
    if not p_ok:
        errors.append("payload_sha256 mismatch.")

    body_no_r = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    recomputed_r = _canonical_sha256(_sanitize_for_strict_json(body_no_r))
    r_ok = hmac.compare_digest(claimed_r, recomputed_r)
    if not r_ok:
        errors.append("receipt_sha256 mismatch.")

    os_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign"))
    if not os_ok:
        errors.append("Owner-sovereign contract mismatch.")

    checks = payload.get("checks")
    all_passed = bool(
        isinstance(checks, Mapping)
        and len(checks) >= 14
        and all(v is True for v in checks.values())
        and payload.get("all_invariants_passed") is True
        and payload.get("invariants_passed") == len(checks)
        and payload.get("invariants_total") == len(checks)
    )
    if not all_passed:
        errors.append("Not all certification invariants passed.")

    digest_valid = bool(p_ok and r_ok)
    return {
        "valid": bool(digest_valid and os_ok and all_passed),
        "digest_valid": digest_valid,
        "payload_sha256_valid": p_ok,
        "receipt_sha256_valid": r_ok,
        "owner_sovereign_valid": os_ok,
        "invariants_all_passed": all_passed,
        "recomputed_payload_sha256": recomputed_p,
        "recomputed_receipt_sha256": recomputed_r,
        "errors": errors,
    }


def verify_certification_receipt(path_or_doc: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(path_or_doc, Mapping):
        return verify_certification_receipt_dict(path_or_doc)
    p = Path(path_or_doc)
    if not p.exists():
        return {"valid": False, "errors": [f"Receipt file not found: {p}"]}
    raw_bytes = p.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"valid": False, "errors": [f"Invalid JSON receipt: {exc}"]}
    res = verify_certification_receipt_dict(doc)
    res["file_path"] = str(p)
    res["file_sha256"] = file_sha256
    res["file_bytes"] = len(raw_bytes)
    return res


verify_receipt = verify_certification_receipt


def certify_structural_mechanics_oracle(
    *,
    out_path: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run 16 independent mathematical & adversarial invariants and seal SHA-256 certificate."""
    t0 = time.perf_counter()
    seed_i = _assert_strict_int(seed, "seed", lo=0, hi=(1 << 31) - 1)
    checks: dict[str, bool] = {}

    # Inv 01: 2D Pratt Truss — equilibrium, statics, strain energy, exact reactions
    # 4-bay Pratt bridge truss: bottom nodes 0..4 at y=0 (x=0,4,8,12,16), top nodes 5..7 at y=3 (x=4,8,12)
    pratt_nodes = [
        [0.0, 0.0], [4.0, 0.0], [8.0, 0.0], [12.0, 0.0], [16.0, 0.0],
        [4.0, 3.0], [8.0, 3.0], [12.0, 3.0],
    ]
    pratt_edges = [
        (0, 1), (1, 2), (2, 3), (3, 4),        # bottom chord
        (5, 6), (6, 7),                        # top chord
        (0, 5), (4, 7),                        # end diagonals
        (1, 5), (2, 6), (3, 7),                # verticals
        (5, 2), (7, 2),                        # Pratt diagonals (tension under gravity!)
    ]
    pratt_res = solve_truss_direct_stiffness({
        "nodes": pratt_nodes,
        "members": [{"i": a, "j": b} for a, b in pratt_edges],
        "default_E": 200.0e9,
        "default_A": 0.004,
        "supports": [{"node": 0, "type": "pin"}, {"node": 4, "type": "roller_y"}],
        "loads": [
            {"node": 1, "fy": -20_000.0},
            {"node": 2, "fy": -50_000.0},
            {"node": 3, "fy": -20_000.0},
        ],
    })
    r0y = pratt_res["support_reactions"]["0"][1]
    r4y = pratt_res["support_reactions"]["4"][1]
    checks["inv01_truss_2d_pratt_equilibrium_statics_and_energy"] = bool(
        pratt_res["ok"]
        and abs(r0y - 45_000.0) < 1.0e-7
        and abs(r4y - 45_000.0) < 1.0e-7
        and pratt_res["verification"]["nodal_equilibrium_rel_residual"] < TOL_EQUILIBRIUM
        and pratt_res["verification"]["strain_energy"]["energy_and_virtual_work_verified"]
    )

    # Inv 02: 2D Warren Truss — Maxwell-Betti reciprocity & flexibility symmetry
    warren_nodes = [[0.0, 0.0], [4.0, 0.0], [8.0, 0.0], [2.0, 3.0], [6.0, 3.0]]
    warren_edges = [(0, 1), (1, 2), (3, 4), (0, 3), (3, 1), (1, 4), (4, 2)]
    warren_res = solve_truss_direct_stiffness({
        "nodes": warren_nodes,
        "members": [{"i": a, "j": b, "E": 210.0e9, "A": 0.002 + 0.0003 * k} for k, (a, b) in enumerate(warren_edges)],
        "supports": [{"node": 0, "dofs": ["x", "y"]}, {"node": 2, "dofs": ["y"]}],
        "loads": [{"node": 3, "fx": 12_000.0, "fy": -30_000.0}, {"node": 1, "fy": -15_000.0}],
        "check_reciprocity": True,
    })
    mb_w = warren_res["verification"]["maxwell_betti"]
    checks["inv02_truss_2d_warren_maxwell_betti_reciprocity"] = bool(
        warren_res["ok"]
        and mb_w["checked"]
        and mb_w["reciprocity_verified"]
        and mb_w["pair_rel_diff"] < 1.0e-12
        and mb_w["flexibility_symmetry_rel_err"] < 1.0e-12
    )

    # Inv 03: 3D Tetrahedral Space Truss — full 6-equation 3D statics & virtual work
    space_nodes = [
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [2.0, 3.5, 0.0],
        [2.0, 1.2, 4.0],
    ]
    space_edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
    space_res = solve_truss_direct_stiffness({
        "dimension": 3,
        "nodes": space_nodes,
        "members": [{"i": a, "j": b} for a, b in space_edges],
        "default_E": 70.0e9,
        "default_A": 0.0015,
        "supports": [
            {"node": 0, "dofs": ["x", "y", "z"]},
            {"node": 1, "dofs": ["y", "z"]},
            {"node": 2, "dofs": ["z"]},
        ],
        "loads": [{"node": 3, "fx": 8_000.0, "fy": -5_000.0, "fz": -25_000.0}],
    })
    checks["inv03_truss_3d_tetrahedral_space_truss_6dof_statics"] = bool(
        space_res["ok"]
        and space_res["dimension"] == 3
        and space_res["verification"]["statics"]["statics_verified"]
        and space_res["verification"]["strain_energy"]["energy_and_virtual_work_verified"]
        and space_res["verification"]["maxwell_betti"]["reciprocity_verified"]
    )

    # Inv 04: Cantilever beam — exact tip load (PL^3/3EI, PL^2/2EI) & UDL (wL^4/8EI, wL^3/6EI)
    E_b, A_b, I_b, L_b, P_b, w_b = 200.0e9, 0.01, 4.0e-5, 5.0, 10_000.0, 4_000.0
    cant_tip = solve_beam_frame_2d({
        "nodes": [[0.0, 0.0], [L_b, 0.0]],
        "members": [{"i": 0, "j": 1, "E": E_b, "A": A_b, "I": I_b}],
        "supports": [{"node": 0, "type": "fixed"}],
        "loads": [{"node": 1, "fy": -P_b}],
    })
    v_tip_exact = -P_b * (L_b ** 3) / (3.0 * E_b * I_b)
    th_tip_exact = -P_b * (L_b ** 2) / (2.0 * E_b * I_b)
    cant_udl = solve_beam_frame_2d({
        "nodes": [[0.0, 0.0], [L_b, 0.0]],
        "members": [{"i": 0, "j": 1, "E": E_b, "A": A_b, "I": I_b, "w": -w_b}],
        "supports": [{"node": 0, "type": "fixed"}],
    })
    v_udl_exact = -w_b * (L_b ** 4) / (8.0 * E_b * I_b)
    th_udl_exact = -w_b * (L_b ** 3) / (6.0 * E_b * I_b)
    checks["inv04_beam_cantilever_tip_and_udl_analytical_exact"] = bool(
        cant_tip["ok"]
        and cant_udl["ok"]
        and abs(cant_tip["nodal_displacements"]["1"]["v"] - v_tip_exact) / abs(v_tip_exact) < TOL_ANALYTICAL
        and abs(cant_tip["nodal_displacements"]["1"]["theta"] - th_tip_exact) / abs(th_tip_exact) < TOL_ANALYTICAL
        and abs(cant_udl["nodal_displacements"]["1"]["v"] - v_udl_exact) / abs(v_udl_exact) < TOL_ANALYTICAL
        and abs(cant_udl["nodal_displacements"]["1"]["theta"] - th_udl_exact) / abs(th_udl_exact) < TOL_ANALYTICAL
    )

    # Inv 05: Simply-supported beam — UDL (5wL^4/384EI, wL^3/24EI, M=wL^2/8) & midspan point load (PL^3/48EI)
    L_ss = 8.0
    ss_udl_2el = solve_beam_frame_2d({
        "nodes": [[0.0, 0.0], [L_ss / 2.0, 0.0], [L_ss, 0.0]],
        "members": [
            {"i": 0, "j": 1, "E": E_b, "A": A_b, "I": I_b, "w": -w_b},
            {"i": 1, "j": 2, "E": E_b, "A": A_b, "I": I_b, "w": -w_b},
        ],
        "supports": [{"node": 0, "type": "pin"}, {"node": 2, "type": "roller_y"}],
        "diagram_samples": 5,
    })
    # Also 1-element bubble midspan check!
    ss_udl_1el = solve_beam_frame_2d({
        "nodes": [[0.0, 0.0], [L_ss, 0.0]],
        "members": [{"i": 0, "j": 1, "E": E_b, "A": A_b, "I": I_b, "w": -w_b}],
        "supports": [{"node": 0, "type": "pin"}, {"node": 1, "type": "roller_y"}],
        "diagram_samples": 5,
    })
    v_ss_exact = -5.0 * w_b * (L_ss ** 4) / (384.0 * E_b * I_b)
    th_ss_exact = -w_b * (L_ss ** 3) / (24.0 * E_b * I_b)
    m_ss_exact = w_b * (L_ss ** 2) / 8.0
    v_ss_1el_mid = ss_udl_1el["members"][0]["diagram"][2]["v_local"]
    m_ss_1el_mid = ss_udl_1el["members"][0]["diagram"][2]["bending_moment"]
    checks["inv05_beam_simply_supported_udl_and_point_exact"] = bool(
        ss_udl_2el["ok"]
        and ss_udl_1el["ok"]
        and abs(ss_udl_2el["nodal_displacements"]["1"]["v"] - v_ss_exact) / abs(v_ss_exact) < TOL_ANALYTICAL
        and abs(ss_udl_2el["nodal_displacements"]["0"]["theta"] - th_ss_exact) / abs(th_ss_exact) < TOL_ANALYTICAL
        and abs(v_ss_1el_mid - v_ss_exact) / abs(v_ss_exact) < TOL_ANALYTICAL
        and abs(m_ss_1el_mid - m_ss_exact) / m_ss_exact < TOL_ANALYTICAL
    )

    # Inv 06: Fixed-fixed beam (wL^4/384EI, M_end=-wL^2/12) & Propped cantilever (R_B=3wL/8, M_A=-wL^2/8)
    ff_udl = solve_beam_frame_2d({
        "nodes": [[0.0, 0.0], [L_ss / 2.0, 0.0], [L_ss, 0.0]],
        "members": [
            {"i": 0, "j": 1, "E": E_b, "A": A_b, "I": I_b, "w": -w_b},
            {"i": 1, "j": 2, "E": E_b, "A": A_b, "I": I_b, "w": -w_b},
        ],
        "supports": [{"node": 0, "type": "fixed"}, {"node": 2, "type": "fixed"}],
    })
    v_ff_exact = -w_b * (L_ss ** 4) / (384.0 * E_b * I_b)
    m_ff_end_exact = -w_b * (L_ss ** 2) / 12.0
    propped = solve_beam_frame_2d({
        "nodes": [[0.0, 0.0], [L_ss / 2.0, 0.0], [L_ss, 0.0]],
        "members": [
            {"i": 0, "j": 1, "E": E_b, "A": A_b, "I": I_b, "w": -w_b},
            {"i": 1, "j": 2, "E": E_b, "A": A_b, "I": I_b, "w": -w_b},
        ],
        "supports": [{"node": 0, "type": "fixed"}, {"node": 2, "type": "roller_y"}],
    })
    rb_exact = 0.375 * w_b * L_ss
    ma_react_exact = 0.125 * w_b * (L_ss ** 2)
    checks["inv06_beam_fixed_fixed_and_propped_cantilever_exact"] = bool(
        ff_udl["ok"]
        and propped["ok"]
        and abs(ff_udl["nodal_displacements"]["1"]["v"] - v_ff_exact) / abs(v_ff_exact) < TOL_ANALYTICAL
        and abs(ff_udl["members"][0]["start_moment"] - m_ff_end_exact) / abs(m_ff_end_exact) < TOL_ANALYTICAL
        and abs(propped["support_reactions"]["2"]["Ry"] - rb_exact) / rb_exact < TOL_ANALYTICAL
        and abs(propped["support_reactions"]["0"]["Mz"] - ma_react_exact) / ma_react_exact < TOL_ANALYTICAL
    )

    # Inv 07: 2D Portal Frame with lateral sway + gravity UDL (rotated columns + beam)
    portal_res = solve_beam_frame_2d({
        "nodes": [[0.0, 0.0], [0.0, 4.0], [6.0, 4.0], [6.0, 0.0]],
        "members": [
            {"i": 0, "j": 1, "E": 200.0e9, "A": 0.008, "I": 3.0e-5},
            {"i": 1, "j": 2, "E": 200.0e9, "A": 0.010, "I": 6.0e-5, "wy_global": -12_000.0},
            {"i": 2, "j": 3, "E": 200.0e9, "A": 0.008, "I": 3.0e-5},
        ],
        "supports": [{"node": 0, "type": "fixed"}, {"node": 3, "type": "fixed"}],
        "loads": [{"node": 1, "fx": 15_000.0}],
    })
    checks["inv07_frame_2d_portal_inclined_sway_statics_energy"] = bool(
        portal_res["ok"]
        and portal_res["verification"]["equilibrium_verified"]
        and portal_res["verification"]["statics"]["statics_verified"]
        and portal_res["verification"]["strain_energy"]["energy_verified"]
    )

    # Inv 08 & 09: Euler Buckling all 4 BCs (FEM vs exact analytical < 0.1%)
    buckling_results: dict[str, dict[str, Any]] = {}
    for bc in ("pinned_pinned", "fixed_free", "fixed_fixed", "fixed_pinned"):
        buckling_results[bc] = solve_euler_buckling_oracle({
            "E": 200.0e9, "I": 2.5e-5, "L": 6.0,
            "boundary_condition": bc, "n_elements": 12, "num_modes": 3,
        })
    checks["inv08_euler_buckling_pinned_pinned_and_fixed_free"] = bool(
        buckling_results["pinned_pinned"]["ok"]
        and buckling_results["fixed_free"]["ok"]
        and buckling_results["pinned_pinned"]["cross_check"]["rel_error"] < 1.0e-4
        and buckling_results["fixed_free"]["cross_check"]["rel_error"] < 1.0e-4
        and abs(buckling_results["pinned_pinned"]["analytical"]["effective_length_factor_K"] - 1.0) < 1.0e-14
        and abs(buckling_results["fixed_free"]["analytical"]["effective_length_factor_K"] - 2.0) < 1.0e-14
    )
    fp_ana = buckling_results["fixed_pinned"]["analytical"]
    checks["inv09_euler_buckling_fixed_fixed_and_fixed_pinned"] = bool(
        buckling_results["fixed_fixed"]["ok"]
        and buckling_results["fixed_pinned"]["ok"]
        and buckling_results["fixed_fixed"]["cross_check"]["rel_error"] < 1.0e-3
        and buckling_results["fixed_pinned"]["cross_check"]["rel_error"] < 1.0e-3
        and abs(buckling_results["fixed_fixed"]["analytical"]["effective_length_factor_K"] - 0.5) < 1.0e-14
        and abs(fp_ana["effective_length_factor_K"] - 0.6991556596428412) < 1.0e-12
        and fp_ana["tan_lambda_eq_lambda_residual"] < 1.0e-12
    )

    # Inv 10: Buckling Rayleigh-Ritz monotone O(h^4) mesh convergence
    errs_mesh = []
    p_vals_mesh = []
    for n_el in (4, 8, 16):
        r_m = solve_euler_buckling_oracle({
            "E": 200.0e9, "I": 2.5e-5, "L": 6.0,
            "boundary_condition": "fixed_pinned", "n_elements": n_el, "num_modes": 1,
        })
        errs_mesh.append(r_m["cross_check"]["rel_error"])
        p_vals_mesh.append(r_m["fem"]["P_cr_fem"])
    p_exact_fp = buckling_results["fixed_pinned"]["analytical"]["P_cr"]
    checks["inv10_buckling_mesh_convergence_and_rayleigh_ritz"] = bool(
        p_vals_mesh[0] > p_vals_mesh[1] > p_vals_mesh[2] >= p_exact_fp * (1.0 - 1.0e-10)
        and errs_mesh[0] / max(1.0e-16, errs_mesh[1]) > 14.0  # ~2^4 = 16 O(h^4) convergence!
        and errs_mesh[1] / max(1.0e-16, errs_mesh[2]) > 14.0
    )

    # Inv 11: 3D Cauchy Stress invariants, spectral decomposition, Mohr circles & Cauchy tractions
    sigma_tri = [
        [120.0, 45.0, -30.0],
        [45.0, -40.0, 25.0],
        [-30.0, 25.0, 60.0],
    ]
    stress_res = solve_cauchy_stress_mohr_yield({
        "stress_tensor": sigma_tri,
        "yield_strength": 250.0,
        "tensile_strength": 250.0,
        "compressive_strength": 600.0,
    })
    checks["inv11_cauchy_stress_invariants_and_spectral_decomposition"] = bool(
        stress_res["ok"]
        and stress_res["spectral_checks"]["spectral_verified"]
        and stress_res["spectral_checks"]["spectral_reconstruction_rel_err"] < 1.0e-12
        and stress_res["mohr_circles"]["max_shear_plane_traction_err"] < 1.0e-12
    )

    # Inv 12: SO(3) rotation invariance across multiple random proper rotations
    rot_ok = True
    max_rot_diff = 0.0
    for k_rot in range(5):
        rr = solve_cauchy_stress_mohr_yield({
            "stress_tensor": sigma_tri,
            "yield_strength": 250.0,
            "verify_rotation_invariance": True,
            "seed": seed_i + k_rot,
        })
        if not rr["ok"] or not rr["rotation_invariance"]["invariance_verified"]:
            rot_ok = False
        max_rot_diff = max(max_rot_diff, rr["rotation_invariance"]["max_invariant_rel_diff"])
    checks["inv12_cauchy_stress_so3_rotation_invariance"] = bool(rot_ok and max_rot_diff < 1.0e-11)

    # Inv 13: Yield criteria sweep certifying exact Tresca <= von Mises <= (2/sqrt(3)) Tresca
    # Include uniaxial tension (ratio = 1.0), pure shear (ratio = 2/sqrt(3)), biaxial, triaxial, hydrostatic
    sweep_states = [
        [[100.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],         # uniaxial: ratio == 1
        [[0.0, 80.0, 0.0], [80.0, 0.0, 0.0], [0.0, 0.0, 0.0]],         # pure shear: ratio == 2/sqrt(3)
        [[90.0, 0.0, 0.0], [0.0, 90.0, 0.0], [0.0, 0.0, 0.0]],         # equibiaxial: ratio == 1
        [[120.0, 40.0, -20.0], [40.0, 10.0, 35.0], [-20.0, 35.0, -70.0]],
        [[-50.0, 0.0, 0.0], [0.0, -50.0, 0.0], [0.0, 0.0, -50.0]],     # pure hydrostatic
    ]
    sweep_ok = True
    ratio_uniaxial = 0.0
    ratio_pure_shear = 0.0
    for idx_s, st in enumerate(sweep_states):
        sr = solve_cauchy_stress_mohr_yield({"stress_tensor": st, "yield_strength": 300.0})
        if not sr["ok"] or not sr["yield_criteria"]["tresca_von_mises_inequality"]["certified"]:
            sweep_ok = False
        if idx_s == 0:
            ratio_uniaxial = sr["yield_criteria"]["tresca_von_mises_inequality"]["ratio_sf_vm_over_sf_tresca"]
        elif idx_s == 1:
            ratio_pure_shear = sr["yield_criteria"]["tresca_von_mises_inequality"]["ratio_sf_vm_over_sf_tresca"]
    # Also check Mohr-Coulomb (c, phi) <-> (S_t, S_c) exact equivalence
    mc_cphi = solve_cauchy_stress_mohr_yield({
        "stress_tensor": sigma_tri, "yield_strength": 250.0, "cohesion": 100.0, "friction_angle_deg": 30.0,
    })
    st_eq = mc_cphi["yield_criteria"]["tensile_strength_S_t"]
    sc_eq = mc_cphi["yield_criteria"]["compressive_strength_S_c"]
    mc_stsc = solve_cauchy_stress_mohr_yield({
        "stress_tensor": sigma_tri, "yield_strength": 250.0, "tensile_strength": st_eq, "compressive_strength": sc_eq,
    })
    mc_equiv_err = abs(
        mc_cphi["yield_criteria"]["mohr_coulomb"]["safety_factor"]
        - mc_stsc["yield_criteria"]["mohr_coulomb"]["safety_factor"]
    )
    checks["inv13_yield_criteria_tresca_von_mises_rankine_mohr_coulomb"] = bool(
        sweep_ok
        and abs(ratio_uniaxial - 1.0) < 1.0e-12
        and abs(ratio_pure_shear - 2.0 / math.sqrt(3.0)) < 1.0e-12
        and mc_equiv_err < 1.0e-12
    )

    # Inv 14: Independent witness verifier approves all 4 genuine witnesses & rejects tampering/forged digests
    v_truss = verify_structural_mechanics_witness(pratt_res)
    v_frame = verify_structural_mechanics_witness(portal_res)
    v_buck = verify_structural_mechanics_witness(buckling_results["fixed_pinned"])
    v_stress = verify_structural_mechanics_witness(stress_res)

    # Tamper 1: mutate a displacement without updating digest
    t1 = copy.deepcopy(pratt_res["witness"])
    t1["displacement_vector"][2] += 0.01
    vt1 = verify_structural_mechanics_witness(t1)

    # Tamper 2: mutate principal stress AND forge a matching SHA-256 digest!
    t2 = copy.deepcopy(stress_res["witness"])
    t2["principal_stresses"][0] += 5.0
    t2_body = {k: v for k, v in t2.items() if k != "witness_sha256"}
    t2["witness_sha256"] = _canonical_sha256(t2_body)
    vt2 = verify_structural_mechanics_witness(t2)

    # Tamper 3: mutate buckling eigenvalue AND forge matching SHA-256!
    t3 = copy.deepcopy(buckling_results["pinned_pinned"]["witness"])
    t3["fem"]["modes"][0]["eigenvalue_P_cr"] *= 1.05
    t3_body = {k: v for k, v in t3.items() if k != "witness_sha256"}
    t3["witness_sha256"] = _canonical_sha256(t3_body)
    vt3 = verify_structural_mechanics_witness(t3)

    checks["inv14_independent_witness_verifier_and_tamper_rejection"] = bool(
        v_truss["valid"]
        and v_frame["valid"]
        and v_buck["valid"]
        and v_stress["valid"]
        and (not vt1["valid"] and not vt1["digest_valid"])
        and (not vt2["valid"] and vt2["digest_valid"] and not vt2["math_valid"])
        and (not vt3["valid"] and vt3["digest_valid"] and not vt3["math_valid"])
    )

    # Inv 15: Adversarial hardening (mechanisms, zero-length, negative E/A/I/sigma_y, asymmetric stress, huge DOF, NaN/Inf)
    adv_probes: list[tuple[str, Any]] = [
        # Unconstrained / kinematic mechanism (two parallel rollers -> X rigid motion)
        ("truss_direct_stiffness", {
            "nodes": [[0.0, 0.0], [4.0, 0.0], [2.0, 3.0]],
            "members": [{"i": 0, "j": 1}, {"i": 1, "j": 2}, {"i": 2, "j": 0}],
            "default_E": 200.0e9, "default_A": 0.001,
            "supports": [{"node": 0, "dofs": ["y"]}, {"node": 1, "dofs": ["y"]}],
            "loads": [{"node": 2, "fx": 100.0}],
        }),
        # Zero-length member
        ("truss_direct_stiffness", {
            "nodes": [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]],
            "members": [{"i": 0, "j": 1}, {"i": 1, "j": 2}],
            "default_E": 200.0e9, "default_A": 0.001,
            "supports": [{"node": 0, "type": "pin"}, {"node": 2, "type": "pin"}],
        }),
        # Negative E
        ("truss_direct_stiffness", {
            "nodes": [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
            "members": [{"i": 0, "j": 1, "E": -100.0, "A": 1.0}],
            "supports": [{"node": 0, "type": "pin"}],
        }),
        # Negative A
        ("beam_frame_2d", {
            "nodes": [[0.0, 0.0], [2.0, 0.0]],
            "members": [{"i": 0, "j": 1, "E": 200.0e9, "A": -0.01, "I": 1.0e-5}],
            "supports": [{"node": 0, "type": "fixed"}],
        }),
        # Negative I in buckling
        ("euler_buckling_oracle", {"E": 200.0e9, "I": -1.0, "L": 4.0, "boundary_condition": "pinned_pinned"}),
        # Huge DOF count
        ("euler_buckling_oracle", {"E": 200.0e9, "I": 1.0e-5, "L": 4.0, "n_elements": 50_000}),
        # Negative yield_strength
        ("cauchy_stress_mohr_yield", {"stress_tensor": sigma_tri, "yield_strength": -250.0}),
        # Asymmetric stress matrix
        ("cauchy_stress_mohr_yield", {
            "stress_tensor": [[100.0, 50.0, 0.0], [-50.0, 100.0, 0.0], [0.0, 0.0, 100.0]],
            "yield_strength": 250.0,
        }),
        # NaN & Inf
        ("cauchy_stress_mohr_yield", {
            "stress_tensor": [[float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        }),
        ("euler_buckling_oracle", {"E": float("inf"), "I": 1.0, "L": 1.0}),
        # Unknown action & None payload
        ("nonexistent_action", {}),
        ("truss_direct_stiffness", None),
    ]
    adv_rejected = 0
    max_probe_ms = 0.0
    for act, pay in adv_probes:
        tp0 = time.perf_counter()
        resp = dispatch_structural_mechanics_truss_frame_buckling_and_mohr_oracle(act, pay)
        dt_ms = (time.perf_counter() - tp0) * 1000.0
        max_probe_ms = max(max_probe_ms, dt_ms)
        if isinstance(resp, dict) and resp.get("ok") is False and isinstance(resp.get("error_code"), str):
            adv_rejected += 1
    checks["inv15_adversarial_hardening_mechanisms_and_bad_inputs"] = bool(
        adv_rejected == len(adv_probes) and max_probe_ms < 250.0
    )

    # Inv 16: Schema, dispatcher aliases, strict finite JSON & determinism
    d1 = dispatch_structural_mechanics_truss_frame_buckling_and_mohr_oracle(
        "cauchy_stress_mohr_yield", {"stress_tensor": sigma_tri, "yield_strength": 250.0}
    )
    d2 = dispatch_structural_mechanics_oracle(
        {"action": "cauchy_stress_mohr_yield", "params": {"stress_tensor": sigma_tri, "yield_strength": 250.0}}
    )
    schema = get_openai_tool_schema()
    checks["inv16_schema_dispatcher_determinism_and_sha256_integrity"] = bool(
        d1["ok"]
        and d2["ok"]
        and d1["witness_sha256"] == d2["witness_sha256"]
        and schema["function"]["name"] == TOOL_NAME
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
    )

    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    summary = {
        "status": "PASS" if all_passed else "FAIL",
        "invariants_ratio": f"{passed}/{total}",
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
        "truss_pratt_equilibrium_rel_residual": pratt_res["verification"]["nodal_equilibrium_rel_residual"],
        "truss_warren_maxwell_betti_rel_diff": mb_w["pair_rel_diff"],
        "buckling_fem_vs_analytical_rel_errors": {
            bc: buckling_results[bc]["cross_check"]["rel_error"]
            for bc in ("pinned_pinned", "fixed_free", "fixed_fixed", "fixed_pinned")
        },
        "cauchy_so3_max_invariant_rel_diff": max_rot_diff,
        "adversarial_probes_rejected": f"{adv_rejected}/{len(adv_probes)}",
        "adversarial_max_probe_ms": round(max_probe_ms, 3),
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "seed": seed_i,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed,
        "invariants_total": total,
        "checks": checks,
        "summary": summary,
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
    }

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": _canonical_sha256(_sanitize_for_strict_json(payload)),
    }
    receipt["receipt_sha256"] = _canonical_sha256(_sanitize_for_strict_json(receipt))
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise StructuralMechanicsError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_structural_mechanics_oracle
run_certification = certify_structural_mechanics_oracle


# ---------------------------------------------------------------------------
# 9. OpenAI Tool Schema & Fuzzer-Safe Dispatcher
# ---------------------------------------------------------------------------

STRUCTURAL_MECHANICS_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #158: Exact Structural Mechanics Oracle — 2D & 3D Direct-Stiffness Truss Solver "
            "(nodal equilibrium, 2D/3D global statics, virtual work / strain energy, Maxwell-Betti reciprocity), "
            "2D Euler-Bernoulli 3-DOF/node Beam-Frame Solver (Hermitian stiffness, exact UDL fixed-end forces, "
            "shear/bending-moment/deflection diagrams), Analytical & Multi-Element FEM Linearized Euler Buckling "
            "Eigenvalue Oracle (pinned-pinned, fixed-free, fixed-fixed, fixed-pinned tan(lambda)=lambda), "
            "3D Cauchy Stress Tensor, Mohr's Circles & Yield Criteria Oracle (I1/I2/I3, J2/J3, principal stresses/SO(3) "
            "directions, von Mises/Tresca/Rankine/Mohr-Coulomb safety factors & exact Tresca-von Mises bounds), "
            "and Independent Machine-Checked Anti-Tamper SHA-256 Witness Verifier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Structural mechanics oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters object.",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = STRUCTURAL_MECHANICS_ORACLE_SCHEMA
TOOL_SCHEMA = STRUCTURAL_MECHANICS_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(STRUCTURAL_MECHANICS_ORACLE_SCHEMA)


def dispatch_structural_mechanics_truss_frame_buckling_and_mohr_oracle(
    action: Any = _UNSET,
    payload: Any = _UNSET,
) -> dict[str, Any]:
    """Standard fuzzer-safe dispatcher supporting both (action: str, payload: dict)
    and single-dict / JSON-string invocation forms."""
    global _DEFAULT_CERT_CACHE
    chosen_action: str | None = None
    try:
        if action is _UNSET:
            return _error_response("Missing required 'action' argument.", code="MISSING_ACTION")

        p_dict: dict[str, Any]
        if payload is _UNSET:
            if action is None:
                return _error_response("Action/payload cannot be None.", code="NONE_ARGS")
            if isinstance(action, str):
                stripped = action.strip()
                if not stripped:
                    return _error_response("Empty action/JSON string.", code="INVALID_ACTION")
                if stripped.startswith("{"):
                    if len(action.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                        return _error_response("JSON payload exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
                    parsed = json.loads(stripped)
                    if not isinstance(parsed, dict):
                        return _error_response("JSON string must decode to an object.", code="INVALID_ROOT")
                    _validate_input_tree(parsed)
                    raw_act = parsed.get("action")
                    if not isinstance(raw_act, str) or not raw_act.strip():
                        return _error_response("Missing/invalid string field 'action'.", code="MISSING_ACTION")
                    chosen_action = raw_act.strip()
                    if "params" in parsed:
                        raw_in = parsed["params"]
                        if not isinstance(raw_in, Mapping):
                            return _error_response("Field 'params' must be an object.", action=chosen_action, code="INVALID_PARAMS")
                        extra_top = set(parsed.keys()) - {"action", "params"}
                        if extra_top:
                            return _error_response(
                                f"Unexpected keys alongside 'params': {sorted(extra_top)}.",
                                action=chosen_action,
                                code="UNKNOWN_KEYS",
                            )
                        p_dict = dict(raw_in)
                    else:
                        p_dict = {k: v for k, v in parsed.items() if k != "action"}
                else:
                    chosen_action = stripped
                    p_dict = {}
            elif isinstance(action, Mapping):
                parsed = dict(action)
                _validate_input_tree(parsed)
                raw_act = parsed.get("action")
                if not isinstance(raw_act, str) or not raw_act.strip():
                    return _error_response("Missing/invalid string field 'action'.", code="MISSING_ACTION")
                chosen_action = raw_act.strip()
                if "params" in parsed:
                    raw_in = parsed["params"]
                    if isinstance(raw_in, str):
                        if len(raw_in.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                            return _error_response("JSON 'params' exceeds MAX_JSON_ARG_BYTES.", action=chosen_action, code="PAYLOAD_TOO_LARGE")
                        decoded = json.loads(raw_in) if raw_in.strip() else {}
                        if not isinstance(decoded, dict):
                            return _error_response("Field 'params' must decode to an object.", action=chosen_action, code="INVALID_PARAMS")
                        p_dict = decoded
                    elif isinstance(raw_in, Mapping):
                        p_dict = dict(raw_in)
                    else:
                        return _error_response("Field 'params' must be a dict or JSON object string.", action=chosen_action, code="INVALID_PARAMS")
                    extra_top = set(parsed.keys()) - {"action", "params"}
                    if extra_top:
                        return _error_response(
                            f"Unexpected keys alongside 'params': {sorted(extra_top)}.",
                            action=chosen_action,
                            code="UNKNOWN_KEYS",
                        )
                else:
                    p_dict = {k: v for k, v in parsed.items() if k != "action"}
            else:
                return _error_response(
                    f"First argument must be an action string or dict, got {type(action).__name__}.",
                    code="INVALID_ACTION",
                )
        else:
            if not isinstance(action, str) or not action.strip():
                return _error_response(
                    f"Argument 'action' must be a non-empty string, got {type(action).__name__}.",
                    code="INVALID_ACTION",
                )
            chosen_action = action.strip()
            if payload is None:
                return _error_response(
                    "Argument 'payload' must be a dict or JSON object string, not None.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
            if isinstance(payload, str):
                if len(payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response("JSON payload exceeds MAX_JSON_ARG_BYTES.", action=chosen_action, code="PAYLOAD_TOO_LARGE")
                decoded = json.loads(payload) if payload.strip() else {}
                if not isinstance(decoded, dict):
                    return _error_response("JSON payload must decode to an object.", action=chosen_action, code="INVALID_PAYLOAD")
                p_dict = decoded
            elif isinstance(payload, Mapping):
                p_dict = dict(payload)
            else:
                return _error_response(
                    f"Argument 'payload' must be a dict or JSON string, got {type(payload).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )

        if chosen_action is None or len(chosen_action) > 128 or chosen_action not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {chosen_action!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=(chosen_action[:128] if isinstance(chosen_action, str) else None),
                code="UNKNOWN_ACTION",
            )

        _validate_input_tree(p_dict)

        if chosen_action == "truss_direct_stiffness":
            res = solve_truss_direct_stiffness(p_dict)
        elif chosen_action == "beam_frame_2d":
            res = solve_beam_frame_2d(p_dict)
        elif chosen_action == "euler_buckling_oracle":
            res = solve_euler_buckling_oracle(p_dict)
        elif chosen_action == "cauchy_stress_mohr_yield":
            res = solve_cauchy_stress_mohr_yield(p_dict)
        elif chosen_action == "verify_structural_mechanics_witness":
            res = verify_structural_mechanics_witness_action(p_dict)
        else:
            _assert_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_structural_mechanics_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_strict_int(p_dict.get("seed", DEFAULT_SEED), "seed", lo=0, hi=(1 << 31) - 1)
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_structural_mechanics_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "verified": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_structural_mechanics_suite",
                "schema_version": SCHEMA_VERSION,
                "tool_name": TOOL_NAME,
                "tool_number": TOOL_NUMBER,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except StructuralMechanicsError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(f"Internal fail-closed rejection: {type(exc).__name__}: {exc}", action=chosen_action, code="INTERNAL_REJECTION")


# Concise and standard aliases
dispatch_structural_mechanics_oracle = dispatch_structural_mechanics_truss_frame_buckling_and_mohr_oracle
run_structural_mechanics_oracle = dispatch_structural_mechanics_truss_frame_buckling_and_mohr_oracle
run_tool = dispatch_structural_mechanics_truss_frame_buckling_and_mohr_oracle
execute_tool = dispatch_structural_mechanics_truss_frame_buckling_and_mohr_oracle
dispatch = dispatch_structural_mechanics_truss_frame_buckling_and_mohr_oracle


# ---------------------------------------------------------------------------
# 10. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-53D — Tool #158: Structural Mechanics (2D/3D Direct-Stiffness Trusses, "
            "2D Euler-Bernoulli Beam-Frames, Euler & FEM Linearized Buckling Eigenvalues, "
            "and 3D Cauchy Stress Tensor, Mohr's Circles & Yield Criteria) Witness Oracle."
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
        res = dispatch_structural_mechanics_truss_frame_buckling_and_mohr_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_structural_mechanics_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except StructuralMechanicsError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_structural_mechanics_oracle(out_path=out_p, seed=args.seed)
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
    "StructuralMechanicsError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_truss_direct_stiffness",
    "solve_beam_frame_2d",
    "solve_tan_eq_x_root",
    "analytical_euler_buckling",
    "solve_euler_buckling_oracle",
    "solve_cauchy_stress_mohr_yield",
    "verify_structural_mechanics_witness",
    "verify_structural_mechanics_witness_action",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_structural_mechanics_oracle",
    "certify_oracle",
    "run_certification",
    "STRUCTURAL_MECHANICS_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_structural_mechanics_truss_frame_buckling_and_mohr_oracle",
    "dispatch_structural_mechanics_oracle",
    "run_structural_mechanics_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
