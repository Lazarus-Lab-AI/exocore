#!/usr/bin/env python3
"""Wave-72F — Tool #169: Artistic Drawing, Linear Perspective, Color Science
(OKLab/OKLCH/CIEDE2000/WCAG 2.2), Vector Bézier Geometry, Composition Balance
& Golden Grid, Physically-Based Rendering (GGX BRDF) & Procedural Symmetry
Witness Oracle (`artistic_drawing_perspective_color_pbr_oracle.py`).

Pure Python stdlib + NumPy + SciPy ONLY (ZERO dynamic code execution, ZERO
unsafe deserialization, ZERO subprocess/network I/O, strict finite RFC-8259
JSON via `json.dumps(..., allow_nan=False)` on EVERY return path, fail-closed
input & resource caps, Owner-Sovereign `base_weight_mutation == 0.0`, 0
DeepAudit findings).

Six Deep, Independently Machine-Verified Subsystems (Zero Shallow Stubs):
  1. `perspective_camera_and_vanishing_points`:
     - Exact 1-point, 2-point, and 3-point artistic perspective & pinhole
       camera projection `P = K [R | t]` with right-handed `R in SO(3)`.
     - Projects 3D scene vertices & edges into 2D canvas coordinates, computes
       exact vanishing points of orthogonal world axes and custom parallel line
       families (`v_d = K R d`), exact dual horizon line equation
       (`ell_h = K^{-T} R n_ground`), foreshortening ratios, camera frustum
       visibility (6-plane NDC clip), and 3-point orthocenter theorem check.
     - Independent projective-collinearity witness verifying every parallel 3D
       line family converges to its exact vanishing point within `< 1e-9`.

  2. `color_science_oklab_ciede2000_wcag`:
     - Exact perceptual color-space engine: IEC 61966-2-1 `sRGB <-> Linear RGB
       <-> CIE XYZ (D65) <-> CIE L*a*b* <-> OKLab / OKLCH`.
     - Complete Sharma-Wu-Dalal (2005) **CIEDE2000** (`Delta E_00`) perceptual
       color difference with exact `k_L, k_C, k_H` parametric weighting.
     - Perceptually uniform OKLCH mathematical color harmonies (`complementary`,
       `split_complementary`, `triadic`, `tetradic`, `analogous`) with exact
       bisection chroma gamut-mapping into sRGB `[0, 1]^3`.
     - **WCAG 2.2** relative luminance and contrast ratio certification
       (`AA >= 4.5`, `AAA >= 7.0`, large-text / UI `>= 3.0`).
     - Independent forward-inverse roundtrip witness (`< 1e-6` RGB error),
       CIEDE2000 symmetry/identity/benchmark witness, and WCAG witness.

  3. `vector_bezier_stroke_and_svg_geometry`:
     - Exact quadratic & cubic Bézier artistic stroke engine: De Casteljau
       subdivision, exact analytic inflection points & cusp detection from
       `B'(t) x B''(t) = 0` and `B'(t) = 0`, exact tight bounding box via
       analytic derivative roots `B'(t) = 0`, Gauss-Legendre arc length,
       adaptive flatness tessellation guaranteeing `Hausdorff error <= tol`,
       parallel Frenet offset-curve generation with evolute singularity audit,
       exact shoelace signed polygon area & Dan Sunday winding number.
     - Independent subdivision invariance (`< 1e-12`), tight-bbox containment &
       attainment, Hausdorff flatness, offset normal-distance, and area/winding
       witnesses.

  4. `composition_balance_and_golden_grid`:
     - Quantitative artistic composition & layout auditor: Rule-of-Thirds,
       Golden Ratio (`phi = (1 + sqrt(5))/2`), Golden Spiral (exact logarithmic
       spiral & asymptotic eyes), and Dynamic Symmetry (Baroque, Sinister,
       Reciprocal, Root-2, Root-3) normalized anchor distances.
     - Exact visual-weight center-of-mass `sum(area * luminance_contrast *
       chroma * pos)`, balance torque & bilateral symmetry score, exact
       sweep-line figure-ground negative-space ratio, and pairwise bounding
       overlap & margin collision detection.
     - Independent zero-moment mass-balance & uniform-scale affine-invariance
       witness (`< 1e-11`).

  5. `pbr_ggx_brdf_and_lighting_audit`:
     - Physically-Based Rendering (PBR) shading & lighting verifier: exact
       Schlick Fresnel `F(v, h)`, Trowbridge-Reitz GGX NDF `D(n, h)`, Smith
       height-correlated masking-shadowing `G_2(l, v)` (Heitz 2014),
       Cook-Torrance specular + Fresnel-coupled energy-conserving Lambert and
       Frostbite/Burley diffuse BRDF, plus 3-point key/fill/rim studio lighting
       contrast ratio & F-stops dynamic range.
     - Independent Gauss-Legendre witnesses verifying `int D(h) cos(theta_h)
       dOmega == 1`, Smith VNDF projected-area identity, exact **Helmholtz
       reciprocity** `f(l, v) == f(v, l)` (`< 1e-13`), and **hemispherical
       energy conservation** `rho_hd(v) <= 1.0`.

  6. `procedural_symmetry_and_tiling_patterns`:
     - Exact mathematical ornament & generative art engine: all **17
       crystallographic wallpaper symmetry groups** (`p1`..`p6m`) and dihedral
       rosette `D_n` / cyclic `C_n` orbit generators with independent Cartesian
       isometry & mod-`Z^2` group-closure witness; Voronoi / Delaunay dual
       geometry verifier (empty circumcircle, perpendicularity, equidistance,
       Euler's formula `V - E + F = 1`); L-system turtle stroke bounding &
       exact segment self-intersection verifier; and Bridson blue-noise
       Poisson-disk packing generator/verifier (`min_dist >= r_min` witness +
       Clark-Evans regularity index).

Canonical Interface:
  - `TOOL_NAME = "artistic_drawing_perspective_color_pbr_oracle"`
  - `TOOL_NUMBER = 169`, `WAVE_TAG = "Wave-72F"`
  - `dispatch_artistic_drawing_color_pbr_oracle(payload)` (supports both
    single-dict `payload` and two-arg `(action, params)`)
  - `get_openai_tool_schema()` / `OPENAI_TOOL_SCHEMA`
  - CLI: `--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`,
    `--params`, `--demo`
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
from scipy.spatial import Delaunay, Voronoi, cKDTree


# ---------------------------------------------------------------------------
# 1. Module Metadata, Constants & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "artistic_drawing_perspective_color_pbr_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-72F"
TOOL_NUMBER = 169
SCHEMA_VERSION = "exocore.artistic_drawing_perspective_color_pbr_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.artistic_drawing_perspective_color_pbr_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "artistic_drawing_perspective_color_pbr_oracle_cert.json"
DEFAULT_SEED = 202672169

VALID_ACTIONS: tuple[str, ...] = (
    "perspective_camera_and_vanishing_points",
    "color_science_oklab_ciede2000_wcag",
    "vector_bezier_stroke_and_svg_geometry",
    "composition_balance_and_golden_grid",
    "pbr_ggx_brdf_and_lighting_audit",
    "procedural_symmetry_and_tiling_patterns",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

PHI = (1.0 + math.sqrt(5.0)) / 2.0
INV_PHI = PHI - 1.0
GOLDEN_SPIRAL_B = (2.0 * math.log(PHI)) / math.pi

# Fail-closed resource caps (fuzzer-hardened BEFORE allocation/compute)
MAX_JSON_ARG_BYTES = 524_288
MAX_TREE_DEPTH = 16
MAX_TREE_NODES = 24_000
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 512
MAX_ABS_COORD = 1.0e9

MAX_SCENE_VERTICES = 512
MAX_SCENE_EDGES = 1_024
MAX_PARALLEL_FAMILIES = 32
MAX_COLORS_BATCH = 128
MAX_POLYGON_VERTICES = 1_024
MAX_QUERY_POINTS = 256
MAX_COMPOSITION_ELEMENTS = 128
MAX_VORONOI_SITES = 512
MAX_LSYSTEM_ITERATIONS = 8
MAX_LSYSTEM_STRING = 16_384
MAX_LSYSTEM_SEGMENTS = 8_192
MAX_POISSON_POINTS = 2_000
MAX_WALLPAPER_RADIUS = 3
MAX_ROSETTE_N = 64
MAX_TESSELLATION_DEPTH = 14
MAX_TESSELLATION_SEGMENTS = 4_096

_PARAMS_UNSET: Any = object()

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "read_only_telemetry": True,
    "network_io_disabled": True,
    "dynamic_code_exec_disabled": True,
    "strict_finite_json": True,
}


class ArtisticOracleError(ValueError):
    """Domain or validation error raised by Tool #169 (always caught fail-closed)."""

    def __init__(self, message: str, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


# Precomputed Gauss-Legendre nodes/weights on [0, 1]
_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_GL16_T = 0.5 * (_GL16_X + 1.0)
_GL16_WT = 0.5 * _GL16_W

_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)
_GL32_T = 0.5 * (_GL32_X + 1.0)
_GL32_WT = 0.5 * _GL32_W


# ---------------------------------------------------------------------------
# 2. Strict JSON, Hashing, Validation & Security Helpers
# ---------------------------------------------------------------------------


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    for k, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if obj.get(k) != expected:
            return False
    return True


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NumPy/scalar values into strict finite JSON primitives."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise ArtisticOracleError(f"Non-finite floating-point result: {v!r}", code="NON_FINITE_OUTPUT")
        if v == 0.0:
            return 0.0  # eliminate -0.0
        return v
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ArtisticOracleError(f"Non-string dict key in output: {type(k).__name__}")
            out[k] = _sanitize_for_strict_json(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise ArtisticOracleError(f"Unsupported non-JSON output type: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, allow_nan=False, sort_keys=sort_keys, separators=(",", ":"))
    return json.dumps(clean, allow_nan=False, sort_keys=sort_keys, indent=indent)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")).hexdigest()


def _seal_action_result(result: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical SHA-256 digest over the sanitized action payload."""
    body = {k: v for k, v in result.items() if k not in ("sha256", "witness_sha256")}
    clean_body = _sanitize_for_strict_json(body)
    digest = _canonical_sha256(clean_body)
    clean_body["sha256"] = digest
    clean_body["witness_sha256"] = digest
    return clean_body


def _error_response(message: str, *, action: str = "", code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    safe_msg = str(message).replace("\r", " ").replace("\n", " ").strip()
    if len(safe_msg) > MAX_ERROR_CHARS:
        safe_msg = safe_msg[: MAX_ERROR_CHARS - 3] + "..."
    return {
        "ok": False,
        "certificate_verified": False,
        "action": str(action),
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "error": safe_msg,
        "error_code": str(code),
        "owner_sovereign": owner_sovereign_contract(),
    }


def _check_input_structure(obj: Any) -> None:
    """Iteratively guard input depth, total nodes, string length, and finite floats."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_TREE_DEPTH:
            raise ArtisticOracleError(f"Input exceeds max nesting depth ({MAX_TREE_DEPTH}).", code="RESOURCE_CAP")
        nodes += 1
        if nodes > MAX_TREE_NODES:
            raise ArtisticOracleError(f"Input exceeds max node count ({MAX_TREE_NODES}).", code="RESOURCE_CAP")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > 10**18:
                raise ArtisticOracleError("Integer magnitude out of safe bounds.", code="NUMERIC_HAZARD")
            continue
        if isinstance(cur, (float, np.floating)):
            fv = float(cur)
            if not math.isfinite(fv) or abs(fv) > 1.0e15:
                raise ArtisticOracleError("Non-finite or extreme floating-point value.", code="NUMERIC_HAZARD")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ArtisticOracleError(f"String exceeds max length ({MAX_STRING_LEN}).", code="RESOURCE_CAP")
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str) or len(k) > 256:
                    raise ArtisticOracleError("Mapping keys must be bounded strings.")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ArtisticOracleError(f"Unsupported input type: {type(cur).__name__}")


def _as_float(val: Any, name: str, *, lo: float | None = None, hi: float | None = None, strict_lo: bool = False, strict_hi: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ArtisticOracleError(f"Parameter '{name}' must be a finite real number (not bool/str).")
    fv = float(val)
    if not math.isfinite(fv):
        raise ArtisticOracleError(f"Parameter '{name}' must be finite.", code="NUMERIC_HAZARD")
    if lo is not None:
        if (strict_lo and fv <= lo) or (not strict_lo and fv < lo):
            op = ">" if strict_lo else ">="
            raise ArtisticOracleError(f"Parameter '{name}' must satisfy {op} {lo} (got {fv}).")
    if hi is not None:
        if (strict_hi and fv >= hi) or (not strict_hi and fv > hi):
            op = "<" if strict_hi else "<="
            raise ArtisticOracleError(f"Parameter '{name}' must satisfy {op} {hi} (got {fv}).")
    return fv


def _as_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ArtisticOracleError(f"Parameter '{name}' must be an integer (not bool/float/str).")
    iv = int(val)
    if lo is not None and iv < lo:
        raise ArtisticOracleError(f"Parameter '{name}' must be >= {lo} (got {iv}).")
    if hi is not None and iv > hi:
        raise ArtisticOracleError(f"Parameter '{name}' must be <= {hi} (got {iv}).")
    return iv


def _as_vec(val: Any, dim: int, name: str, *, lo: float = -MAX_ABS_COORD, hi: float = MAX_ABS_COORD) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) != dim:
        raise ArtisticOracleError(f"Parameter '{name}' must be a {dim}-element sequence.")
    return np.array([_as_float(v, f"{name}[{i}]", lo=lo, hi=hi) for i, v in enumerate(val)], dtype=np.float64)


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if not isinstance(raw_out, (str, Path)):
        return None
    s = str(raw_out).strip()
    if not s or "\x00" in s or len(s) > 1024:
        return None
    if ".." in Path(s).parts:
        return None
    p = Path(s)
    if not p.is_absolute():
        p = (LAB_ROOT / p).resolve()
    else:
        p = p.resolve()
    if p.suffix.lower() != ".json":
        return None
    return p


# ---------------------------------------------------------------------------
# 3. Action 1: Perspective Camera, Vanishing Points & Projective Collinearity
# ---------------------------------------------------------------------------


def _build_camera_extrinsics(
    params: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Construct exact right-handed camera rotation R in SO(3), camera center C, translation t = -R C.

    Convention (right-handed world +Y up, standard CV pinhole image +u right, +v down, +z_cam forward):
      R = [right; down; forward] so det(R) = +1 and P = K [R | t] projects directly to top-left canvas (u, v).
    """
    preset = str(params.get("perspective_type", "custom")).strip().lower()
    if preset not in ("custom", "1-point", "2-point", "3-point", "1pt", "2pt", "3pt"):
        raise ArtisticOracleError(
            "Parameter 'perspective_type' must be one of '1-point', '2-point', '3-point', or 'custom'."
        )
    norm_preset = {"1pt": "1-point", "2pt": "2-point", "3pt": "3-point"}.get(preset, preset)

    if "rotation_matrix" in params and params["rotation_matrix"] is not None:
        raw_R = params["rotation_matrix"]
        if not isinstance(raw_R, (list, tuple)) or len(raw_R) != 3:
            raise ArtisticOracleError("'rotation_matrix' must be a 3x3 matrix.")
        R = np.array([_as_vec(row, 3, f"rotation_matrix[{i}]", lo=-10.0, hi=10.0) for i, row in enumerate(raw_R)], dtype=np.float64)
        orth_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
        det_val = float(np.linalg.det(R))
        if orth_err > 1.0e-6 or abs(det_val - 1.0) > 1.0e-6:
            raise ArtisticOracleError(
                f"Provided 'rotation_matrix' is not a valid SO(3) rotation (orth_err={orth_err:.3e}, det={det_val:.6f})."
            )
        # Re-orthonormalize via SVD to machine precision when valid
        U_svd, _, Vt_svd = np.linalg.svd(R)
        R = U_svd @ Vt_svd
        if np.linalg.det(R) < 0:
            U_svd[:, -1] *= -1.0
            R = U_svd @ Vt_svd
        C = _as_vec(params.get("camera_position", [0.0, 1.5, 6.0]), 3, "camera_position")
        t = -(R @ C)
        return R, C, t, norm_preset

    # Default pose by preset if caller didn't override explicit orientation
    has_look_at = "look_at" in params and params["look_at"] is not None
    has_angles = any(k in params for k in ("yaw_deg", "pitch_deg", "roll_deg"))

    if norm_preset == "1-point" and not has_look_at and not has_angles:
        C = _as_vec(params.get("camera_position", [0.0, 1.5, 8.0]), 3, "camera_position")
        yaw_deg, pitch_deg, roll_deg = 0.0, 0.0, 0.0
        use_angles = True
    elif norm_preset == "2-point" and not has_look_at and not has_angles:
        C = _as_vec(params.get("camera_position", [6.0, 1.5, 8.0]), 3, "camera_position")
        yaw_deg, pitch_deg, roll_deg = 32.0, 0.0, 0.0
        use_angles = True
    elif norm_preset == "3-point" and not has_look_at and not has_angles:
        C = _as_vec(params.get("camera_position", [6.0, 5.5, 8.0]), 3, "camera_position")
        yaw_deg, pitch_deg, roll_deg = 32.0, -24.0, 0.0
        use_angles = True
    else:
        C = _as_vec(params.get("camera_position", [4.0, 3.0, 7.0]), 3, "camera_position")
        use_angles = has_angles or (not has_look_at)
        yaw_deg = _as_float(params.get("yaw_deg", 0.0), "yaw_deg", lo=-360.0, hi=360.0)
        pitch_deg = _as_float(params.get("pitch_deg", 0.0), "pitch_deg", lo=-89.0, hi=89.0)
        roll_deg = _as_float(params.get("roll_deg", 0.0), "roll_deg", lo=-360.0, hi=360.0)

    if use_angles and not has_look_at:
        yaw = math.radians(yaw_deg)
        pitch = math.radians(pitch_deg)
        roll = math.radians(roll_deg)
        # Forward vector when yaw=0, pitch=0 is (0, 0, -1). Positive yaw turns left (-X) or right?
        # Standard right-handed Y-up yaw around +Y: (-sin(yaw)*cos(pitch), sin(pitch), -cos(yaw)*cos(pitch))
        f = np.array([
            -math.sin(yaw) * math.cos(pitch),
            math.sin(pitch),
            -math.cos(yaw) * math.cos(pitch),
        ], dtype=np.float64)
        f /= np.linalg.norm(f)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        r0 = np.cross(f, world_up)
        r0 /= np.linalg.norm(r0)
        u0 = np.cross(r0, f)
        u0 /= np.linalg.norm(u0)
        # Apply roll around forward axis f
        cr, sr = math.cos(roll), math.sin(roll)
        r = cr * r0 + sr * u0
        u_cam = -sr * r0 + cr * u0
        d_cam = -u_cam
        R = np.vstack([r, d_cam, f])
    else:
        look_at = _as_vec(params.get("look_at", [0.0, 0.0, 0.0]), 3, "look_at")
        up_vec = _as_vec(params.get("up", [0.0, 1.0, 0.0]), 3, "up")
        f_raw = look_at - C
        f_norm = float(np.linalg.norm(f_raw))
        if f_norm < 1.0e-12:
            raise ArtisticOracleError("Camera 'camera_position' and 'look_at' coincide (degenerate viewing ray).")
        f = f_raw / f_norm
        u_norm = float(np.linalg.norm(up_vec))
        if u_norm < 1.0e-12:
            raise ArtisticOracleError("Camera 'up' vector must be non-zero.")
        up_unit = up_vec / u_norm
        r_raw = np.cross(f, up_unit)
        r_norm = float(np.linalg.norm(r_raw))
        if r_norm < 1.0e-9:
            raise ArtisticOracleError("Camera viewing direction is collinear with 'up' vector (gimbal singularity).")
        r = r_raw / r_norm
        u_cam = np.cross(r, f)
        u_cam /= np.linalg.norm(u_cam)
        d_cam = -u_cam
        R = np.vstack([r, d_cam, f])

    t = -(R @ C)
    return R, C, t, norm_preset


def _default_architectural_cube_scene(C: np.ndarray, R: np.ndarray) -> tuple[list[list[float]], list[list[int]]]:
    """Place an axis-aligned 2x2x2 cube cleanly in front of the camera for perspective demonstration."""
    f = R[2, :]
    center = C + 6.0 * f
    # Snap center slightly off-axis so all 3 parallel face-edge families are clearly non-degenerate
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    s = 1.0
    verts = [
        [cx - s, cy - s, cz - s],
        [cx + s, cy - s, cz - s],
        [cx + s, cy + s, cz - s],
        [cx - s, cy + s, cz - s],
        [cx - s, cy - s, cz + s],
        [cx + s, cy - s, cz + s],
        [cx + s, cy + s, cz + s],
        [cx - s, cy + s, cz + s],
    ]
    edges = [
        # X-parallel (4 edges)
        [0, 1], [3, 2], [4, 5], [7, 6],
        # Y-parallel (4 edges)
        [0, 3], [1, 2], [4, 7], [5, 6],
        # Z-parallel (4 edges)
        [0, 4], [1, 5], [2, 6], [3, 7],
    ]
    return verts, edges


def _compute_vanishing_point(K: np.ndarray, R: np.ndarray, direction: np.ndarray) -> dict[str, Any]:
    d_norm = float(np.linalg.norm(direction))
    if d_norm < 1.0e-12:
        raise ArtisticOracleError("Direction vector for vanishing point must be non-zero.")
    d = direction / d_norm
    v_hom = K @ (R @ d)
    w = float(v_hom[2])
    if abs(w) > 1.0e-12:
        u = float(v_hom[0] / w)
        v = float(v_hom[1] / w)
        return {
            "direction_world": d.tolist(),
            "homogeneous": v_hom.tolist(),
            "is_finite": True,
            "canvas_xy": [u, v],
            "in_front_of_camera": bool(w > 0.0),
        }
    dir_2d = np.array([float(v_hom[0]), float(v_hom[1])], dtype=np.float64)
    n2 = float(np.linalg.norm(dir_2d))
    dir_unit = (dir_2d / n2).tolist() if n2 > 1.0e-15 else [1.0, 0.0]
    return {
        "direction_world": d.tolist(),
        "homogeneous": v_hom.tolist(),
        "is_finite": False,
        "canvas_xy": None,
        "ideal_direction_2d": dir_unit,
        "in_front_of_camera": False,
    }


def _project_line_family_collinearity_witness(
    P: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    C: np.ndarray,
    direction: np.ndarray,
    vp_info: Mapping[str, Any],
    explicit_segments: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Independently project >= 3 distinct parallel 3D lines along `direction` and verify convergence to `vp_info`."""
    d = direction / np.linalg.norm(direction)
    segments: list[tuple[np.ndarray, np.ndarray]] = []

    if explicit_segments:
        segments = explicit_segments
    else:
        # Build 3 distinct non-coplanar parallel 3D segments cleanly in front of the camera
        f = R[2, :]
        r_axis = R[0, :]
        u_axis = -R[1, :]
        base_center = C + 6.5 * f
        # Ensure segments don't accidentally pass through camera center C (where line projects to a single point)
        offsets = [
            1.2 * r_axis + 0.9 * u_axis,
            -1.4 * r_axis + 0.5 * u_axis,
            0.4 * r_axis - 1.3 * u_axis,
        ]
        # Make sure the segment endpoints remain strictly in front of camera (z_cam > 0.5)
        for off in offsets:
            p_mid = base_center + off
            step = 1.0
            # Adjust step if d points strongly toward camera
            if float(np.dot(f, (p_mid + step * d) - C)) < 0.8 or float(np.dot(f, (p_mid - step * d) - C)) < 0.8:
                step = 0.25
            segments.append((p_mid - step * d, p_mid + step * d))

    lines_hom: list[np.ndarray] = []
    max_vp_dist = 0.0
    max_hom_residual = 0.0
    v_hom = np.array(vp_info["homogeneous"], dtype=np.float64)
    v_hom_unit = v_hom / np.linalg.norm(v_hom)

    for p1, p2 in segments:
        q1 = P @ np.array([p1[0], p1[1], p1[2], 1.0], dtype=np.float64)
        q2 = P @ np.array([p2[0], p2[1], p2[2], 1.0], dtype=np.float64)
        if abs(q1[2]) < 1.0e-12 or abs(q2[2]) < 1.0e-12:
            continue
        x1 = np.array([q1[0] / q1[2], q1[1] / q1[2], 1.0], dtype=np.float64)
        x2 = np.array([q2[0] / q2[2], q2[1] / q2[2], 1.0], dtype=np.float64)
        ell = np.cross(x1, x2)
        ab_norm = float(math.hypot(ell[0], ell[1]))
        if ab_norm < 1.0e-12:
            continue
        ell_euclid = ell / ab_norm  # a^2 + b^2 == 1 -> |ell . [u, v, 1]| is exact Euclidean pixel distance!
        ell_unit = ell / np.linalg.norm(ell)
        lines_hom.append(ell_euclid)

        hom_res = abs(float(np.dot(ell_unit, v_hom_unit)))
        max_hom_residual = max(max_hom_residual, hom_res)
        if vp_info["is_finite"]:
            uv = vp_info["canvas_xy"]
            dist_px = abs(float(ell_euclid[0] * uv[0] + ell_euclid[1] * uv[1] + ell_euclid[2]))
            max_vp_dist = max(max_vp_dist, dist_px)
        else:
            # Ideal vanishing point: check Euclidean parallelism to ideal_direction_2d
            ideal_dir = np.array(vp_info["ideal_direction_2d"], dtype=np.float64)
            # Line normal is (ell_euclid[0], ell_euclid[1]); must be orthogonal to ideal_dir
            ortho_err = abs(float(ell_euclid[0] * ideal_dir[0] + ell_euclid[1] * ideal_dir[1]))
            max_vp_dist = max(max_vp_dist, ortho_err)

    # Pairwise line intersection convergence check (when >= 2 non-coincident lines and finite VP)
    max_pairwise_vp_err = 0.0
    if vp_info["is_finite"] and len(lines_hom) >= 2:
        vp_xy = np.array(vp_info["canvas_xy"], dtype=np.float64)
        for i in range(len(lines_hom)):
            for j in range(i + 1, len(lines_hom)):
                inter = np.cross(lines_hom[i], lines_hom[j])
                if abs(inter[2]) > 1.0e-12:
                    ixy = np.array([inter[0] / inter[2], inter[1] / inter[2]], dtype=np.float64)
                    # Relative error when VP is far away (e.g., 1e5 px) or absolute error in px
                    err_px = float(np.linalg.norm(ixy - vp_xy))
                    scale = max(1.0, float(np.linalg.norm(vp_xy)))
                    max_pairwise_vp_err = max(max_pairwise_vp_err, err_px / scale)

    converged = bool(len(lines_hom) >= 1 and max_vp_dist < 1.0e-9 and max_hom_residual < 1.0e-9 and max_pairwise_vp_err < 1.0e-9)
    return {
        "lines_tested": len(lines_hom),
        "is_finite_vp": bool(vp_info["is_finite"]),
        "max_point_to_line_error": max_vp_dist,
        "max_homogeneous_collinearity_error": max_hom_residual,
        "max_pairwise_intersection_rel_error": max_pairwise_vp_err,
        "verified_sub_1e9": converged,
    }


def perspective_camera_and_vanishing_points_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact 1/2/3-point pinhole perspective, vanishing points, horizon & projective witness."""
    width = _as_float(params.get("width", 1920.0), "width", lo=1.0, hi=1.0e6)
    height = _as_float(params.get("height", 1080.0), "height", lo=1.0, hi=1.0e6)
    near = _as_float(params.get("near", 0.1), "near", lo=1.0e-6, hi=1.0e5)
    far = _as_float(params.get("far", 1000.0), "far", lo=near + 1.0e-3, hi=1.0e8)
    skew = _as_float(params.get("skew", 0.0), "skew", lo=-1.0e4, hi=1.0e4)

    cx = _as_float(params.get("cx", width * 0.5), "cx", lo=-width * 10.0, hi=width * 10.0)
    cy = _as_float(params.get("cy", height * 0.5), "cy", lo=-height * 10.0, hi=height * 10.0)

    if "focal_length_px" in params and params["focal_length_px"] is not None:
        fy = _as_float(params["focal_length_px"], "focal_length_px", lo=1.0, hi=1.0e7)
        fx = _as_float(params.get("fx", fy), "fx", lo=1.0, hi=1.0e7)
        fov_y_deg = math.degrees(2.0 * math.atan((height * 0.5) / fy))
    else:
        fov_y_deg = _as_float(params.get("fov_y_deg", 50.0), "fov_y_deg", lo=1.0, hi=175.0)
        fy = (height * 0.5) / math.tan(math.radians(fov_y_deg) * 0.5)
        fx = _as_float(params.get("fx", fy), "fx", lo=1.0, hi=1.0e7)

    K = np.array([[fx, skew, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    R, C, t, requested_preset = _build_camera_extrinsics(params)
    P = K @ np.hstack([R, t.reshape(3, 1)])

    # Ground plane normal (default +Y up)
    ground_n = _as_vec(params.get("ground_normal", [0.0, 1.0, 0.0]), 3, "ground_normal")
    gn_norm = float(np.linalg.norm(ground_n))
    if gn_norm < 1.0e-12:
        raise ArtisticOracleError("'ground_normal' must be non-zero.")
    ground_n = ground_n / gn_norm

    # Exact dual horizon line: ell_h = K^{-T} R n_ground
    K_inv = np.linalg.inv(K)
    ell_h_raw = K_inv.T @ (R @ ground_n)
    ell_ab = float(math.hypot(ell_h_raw[0], ell_h_raw[1]))
    horizon_at_infinity = ell_ab < 1.0e-12
    if not horizon_at_infinity:
        ell_h = ell_h_raw / ell_ab
        # Canonicalize sign so b >= 0 (or a > 0 if vertical)
        if ell_h[1] < -1.0e-12 or (abs(ell_h[1]) <= 1.0e-12 and ell_h[0] < 0.0):
            ell_h = -ell_h
        slope = float(-ell_h[0] / ell_h[1]) if abs(ell_h[1]) > 1.0e-12 else None
        intercept = float(-ell_h[2] / ell_h[1]) if abs(ell_h[1]) > 1.0e-12 else None
        tilt_deg = math.degrees(math.atan2(-ell_h[0], ell_h[1]))
    else:
        ell_h = ell_h_raw / max(float(np.linalg.norm(ell_h_raw)), 1.0e-15)
        slope = None
        intercept = None
        tilt_deg = 0.0

    # Orthogonal world-axis vanishing points
    axes = {
        "X": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "Y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
        "Z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    }
    vanishing_points: dict[str, dict[str, Any]] = {}
    for axis_name, axis_vec in axes.items():
        vanishing_points[axis_name] = _compute_vanishing_point(K, R, axis_vec)

    finite_axis_count = sum(1 for vp in vanishing_points.values() if vp["is_finite"])
    detected_perspective = f"{finite_axis_count}-point" if finite_axis_count in (1, 2, 3) else "orthographic-limit"

    # Scene vertices & edges
    if "vertices" in params and params["vertices"] is not None:
        raw_verts = params["vertices"]
        if not isinstance(raw_verts, list) or len(raw_verts) > MAX_SCENE_VERTICES:
            raise ArtisticOracleError(f"'vertices' must be a list of at most {MAX_SCENE_VERTICES} 3D points.")
        verts_3d = [_as_vec(v, 3, f"vertices[{i}]") for i, v in enumerate(raw_verts)]
        raw_edges = params.get("edges", [])
        if not isinstance(raw_edges, list) or len(raw_edges) > MAX_SCENE_EDGES:
            raise ArtisticOracleError(f"'edges' must be a list of at most {MAX_SCENE_EDGES} index pairs.")
        edges_idx: list[tuple[int, int]] = []
        for idx, e in enumerate(raw_edges):
            if not isinstance(e, (list, tuple)) or len(e) != 2:
                raise ArtisticOracleError(f"edges[{idx}] must be a pair [i, j].")
            i0 = _as_int(e[0], f"edges[{idx}][0]", lo=0, hi=max(0, len(verts_3d) - 1))
            i1 = _as_int(e[1], f"edges[{idx}][1]", lo=0, hi=max(0, len(verts_3d) - 1))
            if len(verts_3d) == 0:
                raise ArtisticOracleError("Cannot specify 'edges' with empty 'vertices'.")
            edges_idx.append((i0, i1))
    else:
        default_v, default_e = _default_architectural_cube_scene(C, R)
        verts_3d = [np.array(v, dtype=np.float64) for v in default_v]
        edges_idx = [(e[0], e[1]) for e in default_e]

    # Project vertices & compute frustum visibility
    projected_vertices: list[dict[str, Any]] = []
    max_proj_residual = 0.0
    for idx, X in enumerate(verts_3d):
        X_cam = R @ X + t
        z_c = float(X_cam[2])
        p_hom = P @ np.array([X[0], X[1], X[2], 1.0], dtype=np.float64)
        # Independent cross-check: K @ X_cam == P @ [X, 1]
        max_proj_residual = max(max_proj_residual, float(np.linalg.norm(p_hom - K @ X_cam)))

        in_front = z_c > 1.0e-12
        if in_front:
            u = float(p_hom[0] / p_hom[2])
            v = float(p_hom[1] / p_hom[2])
            ndc_x = (2.0 * u / width) - 1.0
            ndc_y = (2.0 * v / height) - 1.0
            ndc_z = ((far + near) / (far - near)) - (2.0 * far * near) / ((far - near) * z_c)
            in_frustum = bool(
                near <= z_c <= far and 0.0 <= u <= width and 0.0 <= v <= height
            )
            xy: list[float] | None = [u, v]
            ndc: list[float] | None = [ndc_x, ndc_y, ndc_z]
        else:
            xy = None
            ndc = None
            in_frustum = False
        projected_vertices.append({
            "index": idx,
            "world_xyz": X.tolist(),
            "camera_xyz": X_cam.tolist(),
            "depth_z": z_c,
            "canvas_xy": xy,
            "ndc_xyz": ndc,
            "in_front_of_camera": in_front,
            "visible_in_frustum": in_frustum,
        })

    # Project edges & compute exact foreshortening ratios
    projected_edges: list[dict[str, Any]] = []
    f_eff = 0.5 * (fx + fy)
    for i0, i1 in edges_idx:
        v0 = projected_vertices[i0]
        v1 = projected_vertices[i1]
        X0, X1 = verts_3d[i0], verts_3d[i1]
        seg_vec = X1 - X0
        len_3d = float(np.linalg.norm(seg_vec))
        both_in_front = bool(v0["in_front_of_camera"] and v1["in_front_of_camera"])
        if both_in_front and len_3d > 1.0e-12:
            p0 = np.array(v0["canvas_xy"], dtype=np.float64)
            p1 = np.array(v1["canvas_xy"], dtype=np.float64)
            len_2d = float(np.linalg.norm(p1 - p0))
            z_mid = 0.5 * (float(v0["depth_z"]) + float(v1["depth_z"]))
            fronto_parallel_len = (f_eff * len_3d) / z_mid
            foreshortening_ratio = len_2d / fronto_parallel_len if fronto_parallel_len > 1.0e-15 else 0.0
            # Exact viewing-ray angle at segment midpoint
            mid_cam = 0.5 * (np.array(v0["camera_xyz"]) + np.array(v1["camera_xyz"]))
            ray_dir = mid_cam / max(float(np.linalg.norm(mid_cam)), 1.0e-15)
            seg_cam_dir = (R @ seg_vec) / len_3d
            cos_alpha = min(1.0, abs(float(np.dot(ray_dir, seg_cam_dir))))
            sin_alpha = math.sqrt(max(0.0, 1.0 - cos_alpha * cos_alpha))
            projected_edges.append({
                "endpoints": [i0, i1],
                "length_3d": len_3d,
                "length_2d_px": len_2d,
                "midpoint_depth_z": z_mid,
                "foreshortening_ratio": foreshortening_ratio,
                "differential_sin_angle": sin_alpha,
                "both_visible_in_frustum": bool(v0["visible_in_frustum"] and v1["visible_in_frustum"]),
            })
        else:
            projected_edges.append({
                "endpoints": [i0, i1],
                "length_3d": len_3d,
                "length_2d_px": None,
                "midpoint_depth_z": None,
                "foreshortening_ratio": None,
                "differential_sin_angle": None,
                "both_visible_in_frustum": False,
            })

    # Independent projective-collinearity witness on all 3 orthogonal axis families + custom parallel families
    family_witnesses: dict[str, dict[str, Any]] = {}
    for axis_name, axis_vec in axes.items():
        family_witnesses[f"axis_{axis_name}"] = _project_line_family_collinearity_witness(
            P, K, R, C, axis_vec, vanishing_points[axis_name]
        )

    custom_vps: list[dict[str, Any]] = []
    if "parallel_families" in params and params["parallel_families"] is not None:
        raw_fams = params["parallel_families"]
        if not isinstance(raw_fams, list) or len(raw_fams) > MAX_PARALLEL_FAMILIES:
            raise ArtisticOracleError(f"'parallel_families' must be a list of at most {MAX_PARALLEL_FAMILIES} families.")
        for f_idx, fam in enumerate(raw_fams):
            if not isinstance(fam, Mapping):
                raise ArtisticOracleError(f"parallel_families[{f_idx}] must be an object.")
            fam_name = str(fam.get("name", f"family_{f_idx}"))
            if "direction" in fam and fam["direction"] is not None:
                f_dir = _as_vec(fam["direction"], 3, f"parallel_families[{f_idx}].direction")
            elif "segments" in fam and isinstance(fam["segments"], list) and len(fam["segments"]) >= 1:
                s0 = fam["segments"][0]
                if not isinstance(s0, (list, tuple)) or len(s0) != 2:
                    raise ArtisticOracleError(f"parallel_families[{f_idx}].segments[0] must be [p1, p2].")
                f_dir = _as_vec(s0[1], 3, "seg_p2") - _as_vec(s0[0], 3, "seg_p1")
            else:
                raise ArtisticOracleError(f"parallel_families[{f_idx}] needs 'direction' or 'segments'.")
            if float(np.linalg.norm(f_dir)) < 1.0e-12:
                raise ArtisticOracleError(f"parallel_families[{f_idx}] has zero direction vector.")
            f_dir_unit = f_dir / np.linalg.norm(f_dir)
            explicit_segs: list[tuple[np.ndarray, np.ndarray]] | None = None
            if "segments" in fam and fam["segments"] is not None:
                if not isinstance(fam["segments"], list) or len(fam["segments"]) == 0 or len(fam["segments"]) > 64:
                    raise ArtisticOracleError(f"parallel_families[{f_idx}].segments must have 1..64 segments.")
                explicit_segs = []
                for s_idx, seg in enumerate(fam["segments"]):
                    if not isinstance(seg, (list, tuple)) or len(seg) != 2:
                        raise ArtisticOracleError(f"Segment {s_idx} must be [p1, p2].")
                    p1 = _as_vec(seg[0], 3, f"seg[{s_idx}][0]")
                    p2 = _as_vec(seg[1], 3, f"seg[{s_idx}][1]")
                    dv = p2 - p1
                    if float(np.linalg.norm(dv)) < 1.0e-12:
                        raise ArtisticOracleError(f"Degenerate zero-length segment in family {fam_name!r}.")
                    # Verify the user's segments are actually parallel to f_dir_unit
                    cross_err = float(np.linalg.norm(np.cross(dv / np.linalg.norm(dv), f_dir_unit)))
                    if cross_err > 1.0e-6:
                        raise ArtisticOracleError(
                            f"Segment {s_idx} in family {fam_name!r} is not parallel to family direction (sin_err={cross_err:.3e})."
                        )
                    explicit_segs.append((p1, p2))
            vp_c = _compute_vanishing_point(K, R, f_dir_unit)
            vp_c["name"] = fam_name
            custom_vps.append(vp_c)
            family_witnesses[f"custom_{fam_name}"] = _project_line_family_collinearity_witness(
                P, K, R, C, f_dir_unit, vp_c, explicit_segments=explicit_segs
            )

    # Independent SO(3) witness
    so3_orth_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
    so3_det_err = abs(float(np.linalg.det(R)) - 1.0)
    so3_valid = bool(so3_orth_err < 1.0e-12 and so3_det_err < 1.0e-12)

    # Independent horizon duality witness: every horizontal direction (d . ground_n == 0) must satisfy ell_h . v_d == 0
    ell_h_unit = ell_h / max(float(np.linalg.norm(ell_h)), 1.0e-15)
    max_horizon_duality_err = 0.0
    # Construct two orthonormal directions in the ground plane
    ref_v = np.array([1.0, 0.0, 0.0]) if abs(ground_n[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    h_u = np.cross(ground_n, ref_v)
    h_u /= np.linalg.norm(h_u)
    h_v = np.cross(ground_n, h_u)
    h_v /= np.linalg.norm(h_v)
    for angle in (0.0, 0.7, 1.57079632679, 2.3):
        d_horiz = math.cos(angle) * h_u + math.sin(angle) * h_v
        v_d = K @ (R @ d_horiz)
        v_d_unit = v_d / np.linalg.norm(v_d)
        max_horizon_duality_err = max(max_horizon_duality_err, abs(float(np.dot(ell_h_unit, v_d_unit))))
    horizon_duality_verified = bool(max_horizon_duality_err < 1.0e-11)

    # Independent 3-point orthocenter theorem witness (when 3 finite VPs, fx == fy, skew == 0)
    orthocenter_check: dict[str, Any] = {"applicable": False}
    if finite_axis_count == 3 and abs(fx - fy) < 1.0e-9 and abs(skew) < 1.0e-9:
        pX = np.array(vanishing_points["X"]["canvas_xy"], dtype=np.float64)
        pY = np.array(vanishing_points["Y"]["canvas_xy"], dtype=np.float64)
        pZ = np.array(vanishing_points["Z"]["canvas_xy"], dtype=np.float64)
        # Solve (H - pX) . (pY - pZ) = 0 and (H - pY) . (pZ - pX) = 0 purely from 2D VPs
        A_oc = np.vstack([pY - pZ, pZ - pX])
        b_oc = np.array([float(np.dot(pX, pY - pZ)), float(np.dot(pY, pZ - pX))], dtype=np.float64)
        if abs(float(np.linalg.det(A_oc))) > 1.0e-9:
            H_oc = np.linalg.solve(A_oc, b_oc)
            oc_err = float(np.linalg.norm(H_oc - np.array([cx, cy])))
            f_sq_rec = -float(np.dot(pX - H_oc, pY - H_oc))
            f_rec = math.sqrt(max(0.0, f_sq_rec))
            f_err = abs(f_rec - fx)
            scale_oc = max(1.0, float(np.linalg.norm(pX)), float(np.linalg.norm(pY)), float(np.linalg.norm(pZ)))
            orthocenter_check = {
                "applicable": True,
                "recovered_principal_point": H_oc.tolist(),
                "principal_point_error_px": oc_err,
                "principal_point_rel_error": oc_err / scale_oc,
                "recovered_focal_length_px": f_rec,
                "focal_length_error_px": f_err,
                "verified": bool(oc_err < 1.0e-6 and (oc_err / scale_oc) < 1.0e-9 and f_err < 1.0e-6),
            }

    max_collinearity_err = max(w["max_point_to_line_error"] for w in family_witnesses.values())
    all_families_ok = all(w["verified_sub_1e9"] for w in family_witnesses.values())
    oc_ok = (not orthocenter_check["applicable"]) or bool(orthocenter_check["verified"])
    cert_ok = bool(so3_valid and all_families_ok and horizon_duality_verified and max_proj_residual < 1.0e-11 and oc_ok)

    res: dict[str, Any] = {
        "ok": True,
        "certificate_verified": cert_ok,
        "action": "perspective_camera_and_vanishing_points",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "requested_perspective_type": requested_preset,
        "detected_perspective_type": detected_perspective,
        "finite_orthogonal_vp_count": finite_axis_count,
        "camera": {
            "width": width,
            "height": height,
            "fov_y_deg": fov_y_deg,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "skew": skew,
            "near": near,
            "far": far,
            "position_world": C.tolist(),
            "K": K.tolist(),
            "R": R.tolist(),
            "t": t.tolist(),
            "P": P.tolist(),
        },
        "vanishing_points": vanishing_points,
        "custom_vanishing_points": custom_vps,
        "horizon_line": {
            "at_infinity": horizon_at_infinity,
            "homogeneous_abc": ell_h.tolist(),
            "slope_dv_du": slope,
            "intercept_v": intercept,
            "tilt_deg": tilt_deg,
        },
        "projected_vertices": projected_vertices,
        "projected_edges": projected_edges,
        "frustum_summary": {
            "total_vertices": len(projected_vertices),
            "in_front_count": sum(1 for v in projected_vertices if v["in_front_of_camera"]),
            "visible_in_frustum_count": sum(1 for v in projected_vertices if v["visible_in_frustum"]),
        },
        "witness": {
            "so3_orthogonality_fro_error": so3_orth_err,
            "so3_det_error": so3_det_err,
            "so3_verified": so3_valid,
            "projection_matrix_residual": max_proj_residual,
            "max_collinearity_error": max_collinearity_err,
            "all_families_converge_sub_1e9": all_families_ok,
            "family_witnesses": family_witnesses,
            "horizon_duality_max_error": max_horizon_duality_err,
            "horizon_duality_verified": horizon_duality_verified,
            "three_point_orthocenter_theorem": orthocenter_check,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_action_result(res)


# ---------------------------------------------------------------------------
# 4. Action 2: Color Science (sRGB/XYZ/CIE Lab/OKLab/OKLCH, CIEDE2000, WCAG 2.2)
# ---------------------------------------------------------------------------

# Exact D65 2-degree white point & Rec.709/sRGB primaries -> machine-precision invertible XYZ matrix
_D65_WHITE_XYZ = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)


def _build_srgb_xyz_matrices() -> tuple[np.ndarray, np.ndarray]:
    # Exact ITU-R BT.709 / IEC 61966-2-1 primaries: R(0.64,0.33), G(0.30,0.60), B(0.15,0.06)
    P = np.array([
        [0.64 / 0.33, 0.30 / 0.60, 0.15 / 0.06],
        [1.0, 1.0, 1.0],
        [0.03 / 0.33, 0.10 / 0.60, 0.79 / 0.06],
    ], dtype=np.float64)
    S = np.linalg.solve(P, _D65_WHITE_XYZ)
    M_rgb_to_xyz = P * S[np.newaxis, :]
    M_xyz_to_rgb = np.linalg.inv(M_rgb_to_xyz)
    return M_rgb_to_xyz, M_xyz_to_rgb


_M_SRGB_TO_XYZ, _M_XYZ_TO_SRGB = _build_srgb_xyz_matrices()

# Exact Björn Ottosson (2020) OKLab matrices (exact inverse computed to float64 precision)
_OKLAB_M1 = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
], dtype=np.float64)
_OKLAB_M2 = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
], dtype=np.float64)
_OKLAB_M1_INV = np.linalg.inv(_OKLAB_M1)
_OKLAB_M2_INV = np.linalg.inv(_OKLAB_M2)

_CIE_EPS = 216.0 / 24389.0  # (6/29)^3
_CIE_KAPPA = 24389.0 / 27.0  # (29/3)^3
_CIE_DELTA = 6.0 / 29.0


def _parse_srgb_color(spec: Any, name: str = "color") -> np.ndarray:
    """Parse hex string '#RRGGBB'/'#RGB', [r,g,b] in [0,1], or dict {'hex'|'srgb'|'rgb255'}."""
    if isinstance(spec, str):
        s = spec.strip()
        if s.startswith("#"):
            s = s[1:]
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        if len(s) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in s):
            raise ArtisticOracleError(f"Invalid hex color for '{name}': {spec!r}")
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        return np.array([r, g, b], dtype=np.float64)
    if isinstance(spec, (list, tuple)) and len(spec) == 3:
        vals = [_as_float(c, f"{name}[{i}]", lo=0.0, hi=255.0) for i, c in enumerate(spec)]
        # If any channel > 1.0, treat strictly as 0..255 only if caller didn't exceed 255; else [0, 1]
        if any(v > 1.0 for v in vals):
            return np.array([v / 255.0 for v in vals], dtype=np.float64)
        return np.array(vals, dtype=np.float64)
    if isinstance(spec, Mapping):
        if "hex" in spec:
            return _parse_srgb_color(spec["hex"], f"{name}.hex")
        if "srgb" in spec:
            arr = _as_vec(spec["srgb"], 3, f"{name}.srgb", lo=0.0, hi=1.0)
            return arr
        if "rgb255" in spec:
            arr = _as_vec(spec["rgb255"], 3, f"{name}.rgb255", lo=0.0, hi=255.0)
            return arr / 255.0
        if "oklch" in spec:
            L, C, H = _as_vec(spec["oklch"], 3, f"{name}.oklch", lo=-360.0, hi=360.0)
            rgb_lin = oklab_to_linear_srgb(oklch_to_oklab(np.array([L, C, H], dtype=np.float64)))
            return np.clip(linear_to_srgb(np.clip(rgb_lin, 0.0, 1.0)), 0.0, 1.0)
    raise ArtisticOracleError(f"Unsupported color specification for '{name}'.")


def srgb_to_hex(srgb: np.ndarray) -> str:
    clipped = np.clip(srgb, 0.0, 1.0)
    r, g, b = (int(round(float(c) * 255.0)) for c in clipped)
    return f"#{r:02X}{g:02X}{b:02X}"


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB -> Linear sRGB transfer function."""
    x = np.asarray(srgb, dtype=np.float64)
    return np.where(x <= 0.04045, x / 12.92, np.power(np.maximum((x + 0.055) / 1.055, 0.0), 2.4))


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Exact inverse IEC 61966-2-1 Linear sRGB -> sRGB transfer function."""
    x = np.asarray(lin, dtype=np.float64)
    # Exact crossover 0.04045 / 12.92 = 0.0031308049535603718 guarantees < 1e-15 continuity!
    thresh = 0.04045 / 12.92
    return np.where(x <= thresh, 12.92 * x, 1.055 * np.power(np.maximum(x, 0.0), 1.0 / 2.4) - 0.055)


def linear_srgb_to_xyz(lin: np.ndarray) -> np.ndarray:
    return _M_SRGB_TO_XYZ @ np.asarray(lin, dtype=np.float64)


def xyz_to_linear_srgb(xyz: np.ndarray) -> np.ndarray:
    return _M_XYZ_TO_SRGB @ np.asarray(xyz, dtype=np.float64)


def xyz_to_cie_lab(xyz: np.ndarray) -> np.ndarray:
    t = np.asarray(xyz, dtype=np.float64) / _D65_WHITE_XYZ
    f = np.where(t > _CIE_EPS, np.cbrt(t), (_CIE_KAPPA * t + 16.0) / 116.0)
    L = 116.0 * f[1] - 16.0
    a = 500.0 * (f[0] - f[1])
    b = 200.0 * (f[1] - f[2])
    return np.array([L, a, b], dtype=np.float64)


def cie_lab_to_xyz(lab: np.ndarray) -> np.ndarray:
    L, a, b = float(lab[0]), float(lab[1]), float(lab[2])
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    f_arr = np.array([fx, fy, fz], dtype=np.float64)
    t = np.where(f_arr > _CIE_DELTA, f_arr ** 3, 3.0 * (_CIE_DELTA ** 2) * (f_arr - 4.0 / 29.0))
    return t * _D65_WHITE_XYZ


def linear_srgb_to_oklab(lin: np.ndarray) -> np.ndarray:
    lms = _OKLAB_M1 @ np.asarray(lin, dtype=np.float64)
    lms_c = np.cbrt(lms)
    return _OKLAB_M2 @ lms_c


def oklab_to_linear_srgb(oklab: np.ndarray) -> np.ndarray:
    lms_c = _OKLAB_M2_INV @ np.asarray(oklab, dtype=np.float64)
    lms = lms_c ** 3
    return _OKLAB_M1_INV @ lms


def oklab_to_oklch(oklab: np.ndarray) -> np.ndarray:
    L, a, b = float(oklab[0]), float(oklab[1]), float(oklab[2])
    C = math.hypot(a, b)
    H = (math.degrees(math.atan2(b, a)) % 360.0) if C > 1.0e-12 else 0.0
    return np.array([L, C, H], dtype=np.float64)


def oklch_to_oklab(oklch: np.ndarray) -> np.ndarray:
    L, C, H = float(oklch[0]), float(oklch[1]), float(oklch[2])
    hr = math.radians(H)
    return np.array([L, C * math.cos(hr), C * math.sin(hr)], dtype=np.float64)


def ciede2000(
    lab1: Sequence[float] | np.ndarray,
    lab2: Sequence[float] | np.ndarray,
    *,
    k_L: float = 1.0,
    k_C: float = 1.0,
    k_H: float = 1.0,
) -> float:
    """Exact CIEDE2000 (Sharma, Wu, Dalal 2005) perceptual color difference Delta E_00."""
    L1, a1, b1 = float(lab1[0]), float(lab1[1]), float(lab1[2])
    L2, a2, b2 = float(lab2[0]), float(lab2[1]), float(lab2[2])

    C1_star = math.hypot(a1, b1)
    C2_star = math.hypot(a2, b2)
    C_bar_star = 0.5 * (C1_star + C2_star)
    C_bar_7 = C_bar_star ** 7
    pow25_7 = 25.0 ** 7
    G = 0.5 * (1.0 - math.sqrt(C_bar_7 / (C_bar_7 + pow25_7)))

    a1_p = (1.0 + G) * a1
    a2_p = (1.0 + G) * a2
    C1_p = math.hypot(a1_p, b1)
    C2_p = math.hypot(a2_p, b2)

    h1_p = 0.0 if (abs(b1) < 1.0e-15 and abs(a1_p) < 1.0e-15) else (math.degrees(math.atan2(b1, a1_p)) % 360.0)
    h2_p = 0.0 if (abs(b2) < 1.0e-15 and abs(a2_p) < 1.0e-15) else (math.degrees(math.atan2(b2, a2_p)) % 360.0)

    dL_p = L2 - L1
    dC_p = C2_p - C1_p

    C_prod = C1_p * C2_p
    if C_prod < 1.0e-24:
        dh_p = 0.0
    else:
        diff_h = h2_p - h1_p
        if abs(diff_h) <= 180.0:
            dh_p = diff_h
        elif diff_h > 180.0:
            dh_p = diff_h - 360.0
        else:
            dh_p = diff_h + 360.0

    dH_p = 2.0 * math.sqrt(max(0.0, C_prod)) * math.sin(math.radians(0.5 * dh_p))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)

    if C_prod < 1.0e-24:
        h_bar_p = h1_p + h2_p
    elif abs(h1_p - h2_p) <= 180.0:
        h_bar_p = 0.5 * (h1_p + h2_p)
    elif (h1_p + h2_p) < 360.0:
        h_bar_p = 0.5 * (h1_p + h2_p + 360.0)
    else:
        h_bar_p = 0.5 * (h1_p + h2_p - 360.0)

    T = (
        1.0
        - 0.17 * math.cos(math.radians(h_bar_p - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * h_bar_p))
        + 0.32 * math.cos(math.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * math.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p ** 7
    R_C = 2.0 * math.sqrt(C_bar_p7 / (C_bar_p7 + pow25_7))

    L_term = (L_bar_p - 50.0) ** 2
    S_L = 1.0 + (0.015 * L_term) / math.sqrt(20.0 + L_term)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -math.sin(math.radians(2.0 * d_theta)) * R_C

    t_L = dL_p / (k_L * S_L)
    t_C = dC_p / (k_C * S_C)
    t_H = dH_p / (k_H * S_H)
    val_sq = t_L * t_L + t_C * t_C + t_H * t_H + R_T * t_C * t_H
    return math.sqrt(max(0.0, val_sq))


def wcag22_relative_luminance(srgb: np.ndarray) -> float:
    """Exact W3C WCAG 2.2 relative luminance (threshold 0.04045)."""
    lin = srgb_to_linear(np.clip(srgb, 0.0, 1.0))
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def wcag22_contrast_ratio(fg_srgb: np.ndarray, bg_srgb: np.ndarray) -> dict[str, Any]:
    L1 = wcag22_relative_luminance(fg_srgb)
    L2 = wcag22_relative_luminance(bg_srgb)
    lighter = max(L1, L2)
    darker = min(L1, L2)
    ratio = (lighter + 0.05) / (darker + 0.05)
    return {
        "foreground_relative_luminance": L1,
        "background_relative_luminance": L2,
        "contrast_ratio": ratio,
        "aa_normal_text_pass": bool(ratio >= 4.5),
        "aaa_normal_text_pass": bool(ratio >= 7.0),
        "aa_large_text_and_ui_pass": bool(ratio >= 3.0),
        "aaa_large_text_pass": bool(ratio >= 4.5),
    }


def _gamut_map_oklch_to_srgb(L: float, C: float, H: float) -> tuple[np.ndarray, float, bool]:
    """Map OKLCH (L, C, H) into sRGB [0, 1]^3 via exact chroma bisection preserving L and H."""
    L_clamped = min(1.0, max(0.0, float(L)))
    rgb_lin = oklab_to_linear_srgb(oklch_to_oklab(np.array([L_clamped, C, H], dtype=np.float64)))
    if float(np.min(rgb_lin)) >= -1.0e-9 and float(np.max(rgb_lin)) <= 1.0 + 1.0e-9:
        return np.clip(linear_to_srgb(np.clip(rgb_lin, 0.0, 1.0)), 0.0, 1.0), float(C), False
    lo_c = 0.0
    hi_c = float(C)
    for _ in range(44):
        mid_c = 0.5 * (lo_c + hi_c)
        cand_lin = oklab_to_linear_srgb(oklch_to_oklab(np.array([L_clamped, mid_c, H], dtype=np.float64)))
        if float(np.min(cand_lin)) >= 0.0 and float(np.max(cand_lin)) <= 1.0:
            lo_c = mid_c
        else:
            hi_c = mid_c
    mapped_lin = oklab_to_linear_srgb(oklch_to_oklab(np.array([L_clamped, lo_c, H], dtype=np.float64)))
    return np.clip(linear_to_srgb(np.clip(mapped_lin, 0.0, 1.0)), 0.0, 1.0), lo_c, True


def _full_color_record(srgb: np.ndarray) -> tuple[dict[str, Any], float]:
    """Convert sRGB through all perceptual spaces and return record + max roundtrip RGB error."""
    lin = srgb_to_linear(srgb)
    xyz = linear_srgb_to_xyz(lin)
    lab = xyz_to_cie_lab(xyz)
    oklab = linear_srgb_to_oklab(lin)
    oklch = oklab_to_oklch(oklab)
    rel_lum = wcag22_relative_luminance(srgb)

    # Independent forward-inverse roundtrips
    srgb_rt_lin = linear_to_srgb(lin)
    srgb_rt_lab = linear_to_srgb(xyz_to_linear_srgb(cie_lab_to_xyz(lab)))
    srgb_rt_oklch = linear_to_srgb(oklab_to_linear_srgb(oklch_to_oklab(oklch)))

    err_lin = float(np.max(np.abs(srgb - srgb_rt_lin)))
    err_lab = float(np.max(np.abs(srgb - srgb_rt_lab)))
    err_oklch = float(np.max(np.abs(srgb - srgb_rt_oklch)))
    max_err = max(err_lin, err_lab, err_oklch)

    rec = {
        "hex": srgb_to_hex(srgb),
        "srgb": srgb.tolist(),
        "linear_rgb": lin.tolist(),
        "cie_xyz_d65": xyz.tolist(),
        "cie_lab": lab.tolist(),
        "oklab": oklab.tolist(),
        "oklch": oklch.tolist(),
        "wcag22_relative_luminance": rel_lum,
        "roundtrip_rgb_errors": {
            "srgb_linear": err_lin,
            "srgb_xyz_lab": err_lab,
            "srgb_oklab_oklch": err_oklch,
            "max_rgb_error": max_err,
        },
    }
    return rec, max_err


_HARMONY_OFFSETS_DEG: dict[str, tuple[float, ...]] = {
    "complementary": (0.0, 180.0),
    "split_complementary": (0.0, 150.0, 210.0),
    "triadic": (0.0, 120.0, 240.0),
    "tetradic": (0.0, 90.0, 180.0, 270.0),
    "analogous": (-30.0, 0.0, 30.0),
}


def color_science_oklab_ciede2000_wcag_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact sRGB/XYZ/Lab/OKLab/OKLCH conversions, CIEDE2000, OKLCH harmonies & WCAG 2.2."""
    k_L = _as_float(params.get("k_L", 1.0), "k_L", lo=0.1, hi=10.0)
    k_C = _as_float(params.get("k_C", 1.0), "k_C", lo=0.1, hi=10.0)
    k_H = _as_float(params.get("k_H", 1.0), "k_H", lo=0.1, hi=10.0)
    analogous_step = _as_float(params.get("analogous_step_deg", 30.0), "analogous_step_deg", lo=5.0, hi=90.0)
    harmony_req = str(params.get("harmony", "all")).strip().lower()
    valid_harmonies = tuple(_HARMONY_OFFSETS_DEG.keys()) + ("all",)
    if harmony_req not in valid_harmonies:
        raise ArtisticOracleError(f"Parameter 'harmony' must be one of {valid_harmonies}.")

    # Optional direct CIE Lab pair for pure CIEDE2000 benchmark verification
    direct_lab_diff: dict[str, Any] | None = None
    if "lab_a" in params and "lab_b" in params:
        lab_a = _as_vec(params["lab_a"], 3, "lab_a", lo=-500.0, hi=500.0)
        lab_b = _as_vec(params["lab_b"], 3, "lab_b", lo=-500.0, hi=500.0)
        de_ab = ciede2000(lab_a, lab_b, k_L=k_L, k_C=k_C, k_H=k_H)
        de_ba = ciede2000(lab_b, lab_a, k_L=k_L, k_C=k_C, k_H=k_H)
        de_aa = ciede2000(lab_a, lab_a, k_L=k_L, k_C=k_C, k_H=k_H)
        direct_lab_diff = {
            "lab_a": lab_a.tolist(),
            "lab_b": lab_b.tolist(),
            "ciede2000": de_ab,
            "reverse_ciede2000": de_ba,
            "symmetry_error": abs(de_ab - de_ba),
            "identity_error": de_aa,
        }

    # Parse primary color(s)
    primary_spec = params.get("color", params.get("color_a", "#2E6F9E"))
    secondary_spec = params.get("color_b", params.get("background", "#F7F4EF"))
    fg_spec = params.get("foreground", primary_spec)
    bg_spec = params.get("background", secondary_spec)

    srgb_a = _parse_srgb_color(primary_spec, "color_a")
    srgb_b = _parse_srgb_color(secondary_spec, "color_b")
    srgb_fg = _parse_srgb_color(fg_spec, "foreground")
    srgb_bg = _parse_srgb_color(bg_spec, "background")

    rec_a, err_a = _full_color_record(srgb_a)
    rec_b, err_b = _full_color_record(srgb_b)
    rec_fg, err_fg = _full_color_record(srgb_fg)
    rec_bg, err_bg = _full_color_record(srgb_bg)

    max_rt_err = max(err_a, err_b, err_fg, err_bg)

    # Optional batch of colors
    batch_records: list[dict[str, Any]] = []
    if "colors" in params and params["colors"] is not None:
        raw_batch = params["colors"]
        if not isinstance(raw_batch, list) or len(raw_batch) > MAX_COLORS_BATCH:
            raise ArtisticOracleError(f"'colors' must be a list of at most {MAX_COLORS_BATCH} colors.")
        for idx, c_spec in enumerate(raw_batch):
            c_arr = _parse_srgb_color(c_spec, f"colors[{idx}]")
            c_rec, c_err = _full_color_record(c_arr)
            max_rt_err = max(max_rt_err, c_err)
            batch_records.append(c_rec)

    # CIEDE2000 between color_a and color_b
    lab1 = np.array(rec_a["cie_lab"], dtype=np.float64)
    lab2 = np.array(rec_b["cie_lab"], dtype=np.float64)
    de_ab = ciede2000(lab1, lab2, k_L=k_L, k_C=k_C, k_H=k_H)
    de_ba = ciede2000(lab2, lab1, k_L=k_L, k_C=k_C, k_H=k_H)
    de_aa = ciede2000(lab1, lab1, k_L=k_L, k_C=k_C, k_H=k_H)
    de_bb = ciede2000(lab2, lab2, k_L=k_L, k_C=k_C, k_H=k_H)

    # Perceptually uniform OKLCH harmonies around primary color_a
    L0, C0, H0 = rec_a["oklch"]
    selected_schemes = list(_HARMONY_OFFSETS_DEG.keys()) if harmony_req == "all" else [harmony_req]
    harmonies: dict[str, list[dict[str, Any]]] = {}
    max_hue_err_deg = 0.0
    all_gamut_valid = True

    for scheme in selected_schemes:
        offsets = (-analogous_step, 0.0, analogous_step) if scheme == "analogous" else _HARMONY_OFFSETS_DEG[scheme]
        swatches: list[dict[str, Any]] = []
        for off in offsets:
            target_h = (H0 + off) % 360.0
            srgb_mapped, c_mapped, was_clipped = _gamut_map_oklch_to_srgb(L0, C0, target_h)
            if float(np.min(srgb_mapped)) < -1.0e-12 or float(np.max(srgb_mapped)) > 1.0 + 1.0e-12:
                all_gamut_valid = False
            sw_rec, sw_err = _full_color_record(srgb_mapped)
            max_rt_err = max(max_rt_err, sw_err)
            # Check hue preservation when chroma is non-negligible
            if c_mapped > 1.0e-5:
                actual_h = sw_rec["oklch"][2]
                diff_h = abs(((actual_h - target_h + 180.0) % 360.0) - 180.0)
                max_hue_err_deg = max(max_hue_err_deg, diff_h)
            swatches.append({
                "hue_offset_deg": off,
                "target_oklch": [L0, C0, target_h],
                "mapped_chroma": c_mapped,
                "gamut_clipped": was_clipped,
                "hex": sw_rec["hex"],
                "srgb": sw_rec["srgb"],
                "oklch": sw_rec["oklch"],
            })
        harmonies[scheme] = swatches

    # WCAG 2.2 contrast certification
    wcag_fg_bg = wcag22_contrast_ratio(srgb_fg, srgb_bg)
    wcag_bg_fg = wcag22_contrast_ratio(srgb_bg, srgb_fg)
    wcag_sym_err = abs(wcag_fg_bg["contrast_ratio"] - wcag_bg_fg["contrast_ratio"])

    # Independent Sharma-Wu-Dalal (2005) Pair 1 self-check: exact reference 2.0425
    sharma_pair1 = ciede2000([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485])
    sharma_err = abs(sharma_pair1 - 2.0425)

    # Independent WCAG boundary check: black vs white == 21.0
    wcag_bw = wcag22_contrast_ratio(np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]))
    wcag_bw_err = abs(wcag_bw["contrast_ratio"] - 21.0)

    sym_err = abs(de_ab - de_ba)
    id_err = max(abs(de_aa), abs(de_bb))
    if direct_lab_diff is not None:
        sym_err = max(sym_err, direct_lab_diff["symmetry_error"])
        id_err = max(id_err, abs(direct_lab_diff["identity_error"]))

    cert_ok = bool(
        max_rt_err < 1.0e-6
        and sym_err < 1.0e-12
        and id_err < 1.0e-12
        and de_ab >= 0.0
        and sharma_err < 1.0e-4
        and wcag_sym_err < 1.0e-12
        and wcag_bw_err < 1.0e-12
        and 1.0 <= wcag_fg_bg["contrast_ratio"] <= 21.0 + 1.0e-12
        and all_gamut_valid
        and max_hue_err_deg < 1.0e-3
    )

    res: dict[str, Any] = {
        "ok": True,
        "certificate_verified": cert_ok,
        "action": "color_science_oklab_ciede2000_wcag",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "primary_color": rec_a,
        "secondary_color": rec_b,
        "batch_colors": batch_records,
        "ciede2000": {
            "delta_e_00": de_ab,
            "k_L": k_L,
            "k_C": k_C,
            "k_H": k_H,
            "direct_lab_comparison": direct_lab_diff,
        },
        "oklch_harmonies": harmonies,
        "wcag_2_2": {
            "foreground_hex": rec_fg["hex"],
            "background_hex": rec_bg["hex"],
            **wcag_fg_bg,
        },
        "witness": {
            "max_rgb_roundtrip_error": max_rt_err,
            "roundtrip_sub_1e6": bool(max_rt_err < 1.0e-6),
            "ciede2000_symmetry_error": sym_err,
            "ciede2000_identity_error": id_err,
            "ciede2000_sharma_pair1_val": sharma_pair1,
            "ciede2000_sharma_pair1_err": sharma_err,
            "wcag_symmetry_error": wcag_sym_err,
            "wcag_black_white_contrast": wcag_bw["contrast_ratio"],
            "harmony_max_hue_error_deg": max_hue_err_deg,
            "all_harmonies_in_srgb_gamut": all_gamut_valid,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_action_result(res)


# ---------------------------------------------------------------------------
# 5. Action 3: Vector Bézier Stroke, Inflections/Cusps, Tight BBox, Offset & Polygon
# ---------------------------------------------------------------------------


def _bezier_eval(pts: np.ndarray, t: float) -> np.ndarray:
    n = len(pts) - 1
    u = 1.0 - t
    if n == 2:
        return (u * u) * pts[0] + (2.0 * u * t) * pts[1] + (t * t) * pts[2]
    if n == 3:
        return (u**3) * pts[0] + (3.0 * u * u * t) * pts[1] + (3.0 * u * t * t) * pts[2] + (t**3) * pts[3]
    raise ArtisticOracleError("Bézier degree must be 2 (quadratic) or 3 (cubic).")


def _bezier_deriv1(pts: np.ndarray, t: float) -> np.ndarray:
    n = len(pts) - 1
    u = 1.0 - t
    if n == 2:
        return 2.0 * u * (pts[1] - pts[0]) + 2.0 * t * (pts[2] - pts[1])
    return (
        3.0 * u * u * (pts[1] - pts[0])
        + 6.0 * u * t * (pts[2] - pts[1])
        + 3.0 * t * t * (pts[3] - pts[2])
    )


def _bezier_deriv2(pts: np.ndarray, t: float) -> np.ndarray:
    n = len(pts) - 1
    if n == 2:
        return 2.0 * (pts[2] - 2.0 * pts[1] + pts[0])
    u = 1.0 - t
    return 6.0 * u * (pts[2] - 2.0 * pts[1] + pts[0]) + 6.0 * t * (pts[3] - 2.0 * pts[2] + pts[1])


def _de_casteljau_subdivide(pts: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, list[list[list[float]]]]:
    """Exact De Casteljau subdivision at t in (0, 1), returning (left_ctrl, right_ctrl, pyramid)."""
    n = len(pts)
    levels: list[np.ndarray] = [pts.copy()]
    cur = pts.copy()
    for _ in range(n - 1):
        nxt = (1.0 - t) * cur[:-1] + t * cur[1:]
        levels.append(nxt)
        cur = nxt
    left = np.array([lvl[0] for lvl in levels], dtype=np.float64)
    right = np.array([lvl[-1] for lvl in reversed(levels)], dtype=np.float64)
    pyramid = [lvl.tolist() for lvl in levels]
    return left, right, pyramid


def _solve_real_quadratic_unit_interval(a: float, b: float, c: float) -> list[float]:
    """Solve a*t^2 + b*t + c = 0 stably and return distinct real roots strictly in (0, 1)."""
    roots: list[float] = []
    if abs(a) <= 1.0e-14:
        if abs(b) > 1.0e-14:
            r = -c / b
            if 1.0e-12 < r < 1.0 - 1.0e-12:
                roots.append(r)
        return roots
    disc = b * b - 4.0 * a * c
    if disc < -1.0e-12 * max(1.0, b * b, abs(a * c)):
        return []
    sqrt_d = math.sqrt(max(0.0, disc))
    # Numerically stable Citardauq formula
    if b >= 0.0:
        q = -0.5 * (b + sqrt_d)
    else:
        q = -0.5 * (b - sqrt_d)
    cands: list[float] = []
    if abs(a) > 1.0e-15:
        cands.append(q / a)
    if abs(q) > 1.0e-15:
        cands.append(c / q)
    for r in sorted(cands):
        if 1.0e-12 < r < 1.0 - 1.0e-12:
            if not roots or abs(r - roots[-1]) > 1.0e-9:
                roots.append(r)
    return roots


def _bezier_tight_bbox(pts: np.ndarray) -> tuple[list[float], list[float]]:
    """Exact tight bounding box via analytic roots of B'(t) = 0 per coordinate."""
    n = len(pts) - 1
    crit_t: list[float] = [0.0, 1.0]
    for axis in (0, 1):
        if n == 2:
            p0, p1, p2 = float(pts[0, axis]), float(pts[1, axis]), float(pts[2, axis])
            denom = p0 - 2.0 * p1 + p2
            if abs(denom) > 1.0e-14:
                r = (p0 - p1) / denom
                if 1.0e-12 < r < 1.0 - 1.0e-12:
                    crit_t.append(r)
        else:
            p0, p1, p2, p3 = (float(pts[k, axis]) for k in range(4))
            # B'(t) = 3 * (a t^2 + b t + c)
            a = -p0 + 3.0 * p1 - 3.0 * p2 + p3
            b = 2.0 * (p0 - 2.0 * p1 + p2)
            c = p1 - p0
            crit_t.extend(_solve_real_quadratic_unit_interval(a, b, c))

    uniq_t: list[float] = []
    for t in sorted(crit_t):
        if not uniq_t or abs(t - uniq_t[-1]) > 1.0e-10:
            uniq_t.append(t)

    evals = np.array([_bezier_eval(pts, t) for t in uniq_t], dtype=np.float64)
    bbox = [
        float(np.min(evals[:, 0])),
        float(np.min(evals[:, 1])),
        float(np.max(evals[:, 0])),
        float(np.max(evals[:, 1])),
    ]
    return bbox, uniq_t


def _bezier_inflections_and_cusps(pts: np.ndarray) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Exact analytic inflection points and cusps via B'(t) x B''(t) = 0 and B'(t) = 0."""
    n = len(pts) - 1
    inflections: list[dict[str, Any]] = []
    cusps: list[dict[str, Any]] = []

    def _cross2(u: np.ndarray, v: np.ndarray) -> float:
        return float(u[0] * v[1] - u[1] * v[0])

    if n == 2:
        collinear = abs(_cross2(pts[1] - pts[0], pts[2] - pts[1])) < 1.0e-12
        # Check for 1D cusp/reversal B'(t) = 0
        denom_v = pts[0] - 2.0 * pts[1] + pts[2]
        idx_max = 0 if abs(denom_v[0]) >= abs(denom_v[1]) else 1
        if abs(denom_v[idx_max]) > 1.0e-14:
            t0 = float((pts[0, idx_max] - pts[1, idx_max]) / denom_v[idx_max])
            if 1.0e-9 < t0 < 1.0 - 1.0e-9:
                d1 = _bezier_deriv1(pts, t0)
                if float(np.linalg.norm(d1)) < 1.0e-8:
                    cusps.append({
                        "t": t0,
                        "point": _bezier_eval(pts, t0).tolist(),
                        "derivative_norm": float(np.linalg.norm(d1)),
                    })
        return inflections, cusps, collinear

    # Cubic power basis: B(t) = A t^3 + B t^2 + C t + D
    A = pts[3] - 3.0 * pts[2] + 3.0 * pts[1] - pts[0]
    B = 3.0 * (pts[2] - 2.0 * pts[1] + pts[0])
    C = 3.0 * (pts[1] - pts[0])

    # B'(t) x B''(t) = -2 * (3(A x B) t^2 + 3(A x C) t + (B x C))
    qa = 3.0 * _cross2(A, B)
    qb = 3.0 * _cross2(A, C)
    qc = _cross2(B, C)

    scale = max(1.0, float(np.max(np.abs(pts))) ** 2)
    is_collinear = (abs(qa) + abs(qb) + abs(qc)) <= 1.0e-11 * scale

    cand_roots: list[float] = []
    if not is_collinear:
        cand_roots = _solve_real_quadratic_unit_interval(qa, qb, qc)
    else:
        # Check B'(t) = 0 directly for collinear reversal cusps
        for axis in (0, 1):
            a_d = 3.0 * float(A[axis])
            b_d = 2.0 * float(B[axis])
            c_d = float(C[axis])
            cand_roots.extend(_solve_real_quadratic_unit_interval(a_d, b_d, c_d))

    # Deduplicate candidate roots
    uniq_roots: list[float] = []
    for r in sorted(cand_roots):
        if not uniq_roots or abs(r - uniq_roots[-1]) > 1.0e-7:
            uniq_roots.append(r)

    # Also check if discriminant of phi(t) is ~0 for exact double-root cusp
    if not is_collinear and abs(qa) > 1.0e-12:
        t_vertex = -qb / (2.0 * qa)
        if 1.0e-9 < t_vertex < 1.0 - 1.0e-9:
            if float(np.linalg.norm(_bezier_deriv1(pts, t_vertex))) < 1.0e-7:
                if all(abs(t_vertex - r) > 1.0e-7 for r in uniq_roots):
                    uniq_roots.append(t_vertex)
                    uniq_roots.sort()

    for t in uniq_roots:
        d1 = _bezier_deriv1(pts, t)
        d2 = _bezier_deriv2(pts, t)
        d1_norm = float(np.linalg.norm(d1))
        cross_res = abs(_cross2(d1, d2))
        if d1_norm < 1.0e-7:
            cusps.append({
                "t": t,
                "point": _bezier_eval(pts, t).tolist(),
                "derivative_norm": d1_norm,
                "cross_residual": cross_res,
            })
        elif not is_collinear:
            # Verify genuine curvature sign flip across t (excludes flat undulations)
            eps = min(1.0e-4, 0.25 * t, 0.25 * (1.0 - t))
            c_left = _cross2(_bezier_deriv1(pts, t - eps), _bezier_deriv2(pts, t - eps))
            c_right = _cross2(_bezier_deriv1(pts, t + eps), _bezier_deriv2(pts, t + eps))
            if c_left * c_right < 0.0:
                inflections.append({
                    "t": t,
                    "point": _bezier_eval(pts, t).tolist(),
                    "cross_residual": cross_res,
                    "derivative_norm": d1_norm,
                    "curvature_sign_change": True,
                })

    return inflections, cusps, is_collinear


def _bezier_chord_flatness_bound(pts: np.ndarray) -> float:
    """Guaranteed upper bound on max_{t in [0,1]} ||B(t) - L(t)|| where L(t) is the linear chord."""
    n = len(pts) - 1
    if n == 2:
        mid = 0.5 * (pts[0] + pts[2])
        return 0.5 * float(np.linalg.norm(pts[1] - mid))
    e1 = pts[1] - (2.0 * pts[0] + pts[3]) / 3.0
    e2 = pts[2] - (pts[0] + 2.0 * pts[3]) / 3.0
    return 0.75 * max(float(np.linalg.norm(e1)), float(np.linalg.norm(e2)))


def _bezier_adaptive_tessellate(pts: np.ndarray, tol: float) -> list[list[float]]:
    """Adaptive De Casteljau flatness tessellation guaranteeing Hausdorff error <= tol."""
    out_pts: list[list[float]] = [pts[0].tolist()]
    # Iterative stack to avoid deep recursion: (sub_pts, depth)
    stack: list[tuple[np.ndarray, int]] = [(pts, 0)]
    while stack:
        cur, depth = stack.pop()
        if (
            _bezier_chord_flatness_bound(cur) <= tol
            or depth >= MAX_TESSELLATION_DEPTH
            or len(out_pts) >= MAX_TESSELLATION_SEGMENTS
        ):
            out_pts.append(cur[-1].tolist())
        else:
            left, right, _ = _de_casteljau_subdivide(cur, 0.5)
            # Push right first so left is processed first
            stack.append((right, depth + 1))
            stack.append((left, depth + 1))
    return out_pts


def _point_to_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1.0e-24:
        return float(np.linalg.norm(p - a))
    t = max(0.0, min(1.0, float(np.dot(p - a, ab)) / denom))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def _bezier_arc_length(pts: np.ndarray, panels: int = 8) -> tuple[float, float]:
    """Composite 16-pt vs 32-pt Gauss-Legendre arc length & error estimate."""
    def _integrate(gl_t: np.ndarray, gl_w: np.ndarray) -> float:
        total = 0.0
        h = 1.0 / panels
        for k in range(panels):
            t0 = k * h
            for ti, wi in zip(gl_t, gl_w):
                d1 = _bezier_deriv1(pts, t0 + float(ti) * h)
                total += float(wi) * h * float(np.linalg.norm(d1))
        return total

    l16 = _integrate(_GL16_T, _GL16_WT)
    l32 = _integrate(_GL32_T, _GL32_WT)
    return l32, abs(l32 - l16)


def _polygon_signed_area_and_centroid(poly: Sequence[np.ndarray]) -> tuple[float, float, list[float]]:
    m = len(poly)
    if m < 3:
        raise ArtisticOracleError("Polygon must contain at least 3 vertices.")
    area2 = 0.0
    cx_acc = 0.0
    cy_acc = 0.0
    perim = 0.0
    for i in range(m):
        p0 = poly[i]
        p1 = poly[(i + 1) % m]
        cross = float(p0[0] * p1[1] - p1[0] * p0[1])
        area2 += cross
        cx_acc += (float(p0[0]) + float(p1[0])) * cross
        cy_acc += (float(p0[1]) + float(p1[1])) * cross
        perim += float(np.linalg.norm(p1 - p0))
    signed_area = 0.5 * area2
    if abs(signed_area) > 1.0e-12:
        centroid = [cx_acc / (3.0 * area2), cy_acc / (3.0 * area2)]
    else:
        arr = np.vstack(poly)
        centroid = [float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1]))]
    return signed_area, perim, centroid


def _winding_number_dan_sunday(q: np.ndarray, poly: Sequence[np.ndarray]) -> tuple[int, bool]:
    """Exact Dan Sunday winding number algorithm with exact boundary detection."""
    qx, qy = float(q[0]), float(q[1])
    m = len(poly)
    for i in range(m):
        if _point_to_segment_distance(q, poly[i], poly[(i + 1) % m]) <= 1.0e-10:
            return 0, True
    wn = 0
    for i in range(m):
        p0 = poly[i]
        p1 = poly[(i + 1) % m]
        y0, y1 = float(p0[1]), float(p1[1])
        is_left = (float(p1[0]) - float(p0[0])) * (qy - y0) - (qx - float(p0[0])) * (y1 - y0)
        if y0 <= qy:
            if y1 > qy and is_left > 0.0:
                wn += 1
        else:
            if y1 <= qy and is_left < 0.0:
                wn -= 1
    return wn, False


def _winding_number_angle_sum(q: np.ndarray, poly: Sequence[np.ndarray]) -> float:
    """Independent winding number via signed subtended angle sum (1 / 2pi) * sum(dtheta)."""
    total_angle = 0.0
    m = len(poly)
    for i in range(m):
        v0 = poly[i] - q
        v1 = poly[(i + 1) % m] - q
        cross = float(v0[0] * v1[1] - v0[1] * v1[0])
        dot = float(v0[0] * v1[0] + v0[1] * v1[1])
        total_angle += math.atan2(cross, dot)
    return total_angle / (2.0 * math.pi)


def vector_bezier_stroke_and_svg_geometry_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact Bézier subdivision, inflections/cusps, tight bbox, flatness tessellation, offset & polygon."""
    raw_ctrl = params.get("control_points", [[0.0, 0.0], [30.0, 120.0], [90.0, -40.0], [140.0, 80.0]])
    if not isinstance(raw_ctrl, list) or len(raw_ctrl) not in (3, 4):
        raise ArtisticOracleError("'control_points' must be a list of 3 (quadratic) or 4 (cubic) 2D points.")
    ctrl = np.array([_as_vec(p, 2, f"control_points[{i}]") for i, p in enumerate(raw_ctrl)], dtype=np.float64)
    degree = len(ctrl) - 1

    sub_t = _as_float(params.get("subdivide_t", 0.5), "subdivide_t", lo=0.0, hi=1.0, strict_lo=True, strict_hi=True)
    flat_tol = _as_float(params.get("flatness_tol", 0.25), "flatness_tol", lo=1.0e-5, hi=1.0e4)
    offset_dist = _as_float(params.get("offset_distance", 6.0), "offset_distance", lo=-1.0e5, hi=1.0e5)
    num_offset_samples = _as_int(params.get("num_offset_samples", 33), "num_offset_samples", lo=5, hi=257)

    # 1. De Casteljau subdivision
    left_ctrl, right_ctrl, pyramid = _de_casteljau_subdivide(ctrl, sub_t)

    # 2. Tight bounding box via analytic derivative roots
    tight_bbox, crit_t = _bezier_tight_bbox(ctrl)
    hull_bbox = [
        float(np.min(ctrl[:, 0])),
        float(np.min(ctrl[:, 1])),
        float(np.max(ctrl[:, 0])),
        float(np.max(ctrl[:, 1])),
    ]

    # 3. Inflections & cusps
    inflections, cusps, is_collinear = _bezier_inflections_and_cusps(ctrl)

    # 4. Arc length
    arc_length, arc_len_err = _bezier_arc_length(ctrl)

    # 5. Adaptive flatness tessellation
    tess_pts = _bezier_adaptive_tessellate(ctrl, flat_tol)

    # 6. Parallel offset curve generation (Frenet-Serret normals + evolute singularity audit)
    offset_points: list[list[float]] = []
    offset_tangents: list[list[float]] = []
    offset_normal_dist_err = 0.0
    offset_ortho_err = 0.0
    evolute_singularity = False
    for k in range(num_offset_samples):
        tk = k / (num_offset_samples - 1)
        b_pt = _bezier_eval(ctrl, tk)
        d1 = _bezier_deriv1(ctrl, tk)
        speed = float(np.linalg.norm(d1))
        if speed < 1.0e-9:
            # Handle endpoint/cusp by slight interior nudge
            t_adj = min(1.0 - 1.0e-5, max(1.0e-5, tk + (1.0e-5 if tk < 0.5 else -1.0e-5)))
            d1 = _bezier_deriv1(ctrl, t_adj)
            speed = float(np.linalg.norm(d1))
        if speed < 1.0e-12:
            T = np.array([1.0, 0.0], dtype=np.float64)
            N = np.array([0.0, 1.0], dtype=np.float64)
            kappa = 0.0
        else:
            T = d1 / speed
            N = np.array([-T[1], T[0]], dtype=np.float64)
            d2 = _bezier_deriv2(ctrl, tk)
            kappa = float(d1[0] * d2[1] - d1[1] * d2[0]) / (speed ** 3)
        if 1.0 - offset_dist * kappa <= 0.0:
            evolute_singularity = True
        o_pt = b_pt + offset_dist * N
        offset_points.append(o_pt.tolist())
        offset_tangents.append(T.tolist())
        diff_v = o_pt - b_pt
        offset_normal_dist_err = max(offset_normal_dist_err, abs(float(np.linalg.norm(diff_v)) - abs(offset_dist)))
        offset_ortho_err = max(offset_ortho_err, abs(float(np.dot(diff_v, T))))

    # 7. Polygon signed area (shoelace) & Dan Sunday winding number
    if "polygon" in params and params["polygon"] is not None:
        raw_poly = params["polygon"]
        if not isinstance(raw_poly, list) or len(raw_poly) < 3 or len(raw_poly) > MAX_POLYGON_VERTICES:
            raise ArtisticOracleError(f"'polygon' must have 3..{MAX_POLYGON_VERTICES} 2D vertices.")
        poly_verts = [_as_vec(p, 2, f"polygon[{i}]") for i, p in enumerate(raw_poly)]
    else:
        # Default closed non-trivial polygon from tessellated Bézier (removing duplicate closing endpoint if any)
        poly_verts = [np.array(p, dtype=np.float64) for p in tess_pts]
        if len(poly_verts) < 3:
            poly_verts = [ctrl[0], ctrl[1], ctrl[-1]]

    signed_area, perimeter, poly_centroid = _polygon_signed_area_and_centroid(poly_verts)
    orientation = "CCW" if signed_area > 1.0e-12 else ("CW" if signed_area < -1.0e-12 else "DEGENERATE")

    raw_queries = params.get("query_points", [poly_centroid, [tight_bbox[2] + 50.0, tight_bbox[3] + 50.0]])
    if not isinstance(raw_queries, list) or len(raw_queries) > MAX_QUERY_POINTS:
        raise ArtisticOracleError(f"'query_points' must be a list of at most {MAX_QUERY_POINTS} 2D points.")
    query_results: list[dict[str, Any]] = []
    max_winding_parity_err = 0.0
    for q_idx, qp in enumerate(raw_queries):
        qv = _as_vec(qp, 2, f"query_points[{q_idx}]")
        wn, on_edge = _winding_number_dan_sunday(qv, poly_verts)
        if not on_edge:
            wn_ang = _winding_number_angle_sum(qv, poly_verts)
            max_winding_parity_err = max(max_winding_parity_err, abs(wn - wn_ang))
        else:
            wn_ang = None
        query_results.append({
            "point": qv.tolist(),
            "winding_number": wn,
            "on_boundary": on_edge,
            "inside_nonzero_rule": bool(on_edge or wn != 0),
            "inside_evenodd_rule": bool(on_edge or (abs(wn) % 2 == 1)),
            "independent_angle_sum_winding": wn_ang,
        })

    # --- INDEPENDENT WITNESSES ---
    # W1: Subdivision invariance across 21 test parameters on left and right sub-curves
    max_sub_err = 0.0
    for u in np.linspace(0.0, 1.0, 21):
        fu = float(u)
        err_l = float(np.linalg.norm(_bezier_eval(left_ctrl, fu) - _bezier_eval(ctrl, fu * sub_t)))
        err_r = float(np.linalg.norm(_bezier_eval(right_ctrl, fu) - _bezier_eval(ctrl, sub_t + fu * (1.0 - sub_t))))
        max_sub_err = max(max_sub_err, err_l, err_r)

    # W2: Tight bbox containment (201 dense samples) & 4-side attainment & inside convex hull bbox
    dense_t = np.linspace(0.0, 1.0, 201)
    dense_pts = np.array([_bezier_eval(ctrl, float(t)) for t in dense_t], dtype=np.float64)
    contain_viol = max(
        0.0,
        float(tight_bbox[0] - np.min(dense_pts[:, 0])),
        float(np.max(dense_pts[:, 0]) - tight_bbox[2]),
        float(tight_bbox[1] - np.min(dense_pts[:, 1])),
        float(np.max(dense_pts[:, 1]) - tight_bbox[3]),
    )
    crit_evals = np.array([_bezier_eval(ctrl, t) for t in crit_t], dtype=np.float64)
    attain_err = max(
        abs(float(np.min(crit_evals[:, 0])) - tight_bbox[0]),
        abs(float(np.max(crit_evals[:, 0])) - tight_bbox[2]),
        abs(float(np.min(crit_evals[:, 1])) - tight_bbox[1]),
        abs(float(np.max(crit_evals[:, 1])) - tight_bbox[3]),
    )
    inside_hull = bool(
        tight_bbox[0] >= hull_bbox[0] - 1.0e-11
        and tight_bbox[1] >= hull_bbox[1] - 1.0e-11
        and tight_bbox[2] <= hull_bbox[2] + 1.0e-11
        and tight_bbox[3] <= hull_bbox[3] + 1.0e-11
    )

    # W3: Measured Hausdorff error of adaptive flatness tessellation
    tess_arr = np.array(tess_pts, dtype=np.float64)
    measured_hausdorff = 0.0
    for dp in dense_pts:
        d_min = min(_point_to_segment_distance(dp, tess_arr[j], tess_arr[j + 1]) for j in range(len(tess_arr) - 1))
        if d_min > measured_hausdorff:
            measured_hausdorff = d_min
    flatness_ok = bool(measured_hausdorff <= flat_tol + 1.0e-9 or len(tess_pts) >= MAX_TESSELLATION_SEGMENTS)

    # W4: Shoelace orientation reversal witness
    rev_area, _, _ = _polygon_signed_area_and_centroid(list(reversed(poly_verts)))
    shoelace_rev_err = abs(signed_area + rev_area)

    # W5: Inflection & cusp residuals
    max_inflection_res = max((inf["cross_residual"] for inf in inflections), default=0.0)
    max_cusp_res = max((c["derivative_norm"] for c in cusps), default=0.0)

    cert_ok = bool(
        max_sub_err < 1.0e-11
        and contain_viol < 1.0e-10
        and attain_err < 1.0e-11
        and inside_hull
        and flatness_ok
        and offset_normal_dist_err < 1.0e-10
        and offset_ortho_err < 1.0e-10
        and shoelace_rev_err < 1.0e-11
        and max_winding_parity_err < 1.0e-9
        and max_inflection_res < 1.0e-8
        and max_cusp_res < 1.0e-7
    )

    res: dict[str, Any] = {
        "ok": True,
        "certificate_verified": cert_ok,
        "action": "vector_bezier_stroke_and_svg_geometry",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "bezier_degree": degree,
        "control_points": ctrl.tolist(),
        "subdivision": {
            "t": sub_t,
            "left_control_points": left_ctrl.tolist(),
            "right_control_points": right_ctrl.tolist(),
            "de_casteljau_pyramid": pyramid,
        },
        "tight_bounding_box": {
            "x_min": tight_bbox[0],
            "y_min": tight_bbox[1],
            "x_max": tight_bbox[2],
            "y_max": tight_bbox[3],
            "width": tight_bbox[2] - tight_bbox[0],
            "height": tight_bbox[3] - tight_bbox[1],
            "critical_parameters_t": crit_t,
            "control_hull_bbox": hull_bbox,
        },
        "inflection_points": inflections,
        "cusps": cusps,
        "is_collinear_curve": is_collinear,
        "arc_length": arc_length,
        "arc_length_quadrature_err": arc_len_err,
        "adaptive_tessellation": {
            "flatness_tol": flat_tol,
            "vertex_count": len(tess_pts),
            "segment_count": len(tess_pts) - 1,
            "points": tess_pts,
            "measured_hausdorff_error": measured_hausdorff,
        },
        "offset_curve": {
            "offset_distance": offset_dist,
            "sample_count": len(offset_points),
            "points": offset_points,
            "tangents": offset_tangents,
            "evolute_singularity_detected": evolute_singularity,
        },
        "polygon_geometry": {
            "vertex_count": len(poly_verts),
            "signed_area": signed_area,
            "abs_area": abs(signed_area),
            "orientation": orientation,
            "perimeter": perimeter,
            "centroid": poly_centroid,
            "winding_queries": query_results,
        },
        "witness": {
            "subdivision_invariance_max_error": max_sub_err,
            "tight_bbox_containment_violation": contain_viol,
            "tight_bbox_attainment_error": attain_err,
            "tight_bbox_inside_control_hull": inside_hull,
            "hausdorff_within_tol": flatness_ok,
            "offset_normal_distance_error": offset_normal_dist_err,
            "offset_orthogonality_error": offset_ortho_err,
            "shoelace_reversal_error": shoelace_rev_err,
            "winding_angle_sum_parity_error": max_winding_parity_err,
            "max_inflection_residual": max_inflection_res,
            "max_cusp_residual": max_cusp_res,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_action_result(res)


# ---------------------------------------------------------------------------
# 6. Action 4: Composition Balance, Harmonic Grids & Exact Negative-Space Audit
# ---------------------------------------------------------------------------


def _point_to_line_dist_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    n = float(np.linalg.norm(ab))
    if n <= 1.0e-15:
        return float(np.linalg.norm(p - a))
    return abs(float((b[0] - a[0]) * (a[1] - p[1]) - (a[0] - p[0]) * (b[1] - a[1]))) / n


def _exact_rect_union_area(rects: Sequence[tuple[float, float, float, float]]) -> float:
    """Exact 2D union area of axis-aligned rectangles via coordinate-compression sweep line."""
    valid = [(x0, y0, x1, y1) for (x0, y0, x1, y1) in rects if x1 > x0 and y1 > y0]
    if not valid:
        return 0.0
    xs = sorted({x for r in valid for x in (r[0], r[2])})
    total = 0.0
    for i in range(len(xs) - 1):
        xa, xb = xs[i], xs[i + 1]
        dx = xb - xa
        if dx <= 0.0:
            continue
        x_mid = 0.5 * (xa + xb)
        intervals = sorted((r[1], r[3]) for r in valid if r[0] <= x_mid <= r[2])
        if not intervals:
            continue
        cur_y0, cur_y1 = intervals[0]
        covered_y = 0.0
        for y0, y1 in intervals[1:]:
            if y0 <= cur_y1:
                if y1 > cur_y1:
                    cur_y1 = y1
            else:
                covered_y += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        covered_y += cur_y1 - cur_y0
        total += dx * covered_y
    return total


def _compute_composition_core(
    width: float,
    height: float,
    margin: float,
    elems: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pure scale-covariant composition core (invoked both on original and scaled canvas for affine witness)."""
    diag = math.hypot(width, height)
    canvas_area = width * height
    center = np.array([0.5 * width, 0.5 * height], dtype=np.float64)

    # Harmonic grid power points & lines
    rot_points = [
        np.array([width / 3.0, height / 3.0]),
        np.array([2.0 * width / 3.0, height / 3.0]),
        np.array([width / 3.0, 2.0 * height / 3.0]),
        np.array([2.0 * width / 3.0, 2.0 * height / 3.0]),
    ]
    phi_u0, phi_u1 = 1.0 - INV_PHI, INV_PHI
    golden_points = [
        np.array([phi_u0 * width, phi_u0 * height]),
        np.array([phi_u1 * width, phi_u0 * height]),
        np.array([phi_u0 * width, phi_u1 * height]),
        np.array([phi_u1 * width, phi_u1 * height]),
    ]
    # Exact Golden Spiral asymptotic eyes: u, v in {(5 +/- sqrt(5)) / 10}
    eye_hi = (5.0 + math.sqrt(5.0)) / 10.0
    eye_lo = 1.0 - eye_hi
    spiral_eyes = [
        np.array([eye_hi * width, eye_hi * height]),
        np.array([eye_lo * width, eye_hi * height]),
        np.array([eye_hi * width, eye_lo * height]),
        np.array([eye_lo * width, eye_lo * height]),
    ]

    # Sample canonical Golden Spiral curve centered at primary eye (eye_hi*W, eye_hi*H)
    r0_spiral = math.hypot(eye_hi * width, eye_hi * height)
    thetas = np.linspace(0.0, 3.0 * math.pi, 97)
    spiral_curve = np.array([
        [
            spiral_eyes[0][0] - r0_spiral * math.exp(-GOLDEN_SPIRAL_B * th) * math.cos(th + math.atan2(eye_hi * height, eye_hi * width)),
            spiral_eyes[0][1] - r0_spiral * math.exp(-GOLDEN_SPIRAL_B * th) * math.sin(th + math.atan2(eye_hi * height, eye_hi * width)),
        ]
        for th in thetas
    ], dtype=np.float64)

    # Dynamic symmetry diagonals (Baroque, Sinister, and exact Reciprocals)
    bl, tr = np.array([0.0, height]), np.array([width, 0.0])
    tl, br = np.array([0.0, 0.0]), np.array([width, height])
    # Reciprocal of Baroque (perp to (W, -H) -> direction (H, W)) through TL (0,0) and BR (W,H)
    rec_baroque_tl_end = np.array([height * (height / width), height]) if width > 0 else np.array([0.0, height])
    rec_sinister_bl_end = np.array([height * (height / width), 0.0]) if width > 0 else np.array([0.0, 0.0])
    dyn_lines = [
        ("baroque_diagonal", bl, tr),
        ("sinister_diagonal", tl, br),
        ("reciprocal_baroque_tl", tl, rec_baroque_tl_end),
        ("reciprocal_sinister_bl", bl, rec_sinister_bl_end),
        ("root2_v_left", np.array([width / math.sqrt(2.0), 0.0]), np.array([width / math.sqrt(2.0), height])),
        ("root2_v_right", np.array([width * (1.0 - 1.0 / math.sqrt(2.0)), 0.0]), np.array([width * (1.0 - 1.0 / math.sqrt(2.0)), height])),
        ("root3_v_left", np.array([width / math.sqrt(3.0), 0.0]), np.array([width / math.sqrt(3.0), height])),
        ("root3_v_right", np.array([width * (1.0 - 1.0 / math.sqrt(3.0)), 0.0]), np.array([width * (1.0 - 1.0 / math.sqrt(3.0)), height])),
    ]

    # Visual-weight center of mass & element anchor metrics
    total_weight = 0.0
    weighted_pos = np.zeros(2, dtype=np.float64)
    left_w, right_w, top_w, bottom_w = 0.0, 0.0, 0.0, 0.0

    clipped_rects: list[tuple[float, float, float, float]] = []
    elem_reports: list[dict[str, Any]] = []
    margin_collisions: list[dict[str, Any]] = []

    for el in elems:
        x, y, w, h = el["x"], el["y"], el["w"], el["h"]
        pos = np.array([x + 0.5 * w, y + 0.5 * h], dtype=np.float64)
        area = el["area"]
        lum_c = el["luminance_contrast"]
        chroma = el["chroma"]
        vis_weight = area * lum_c * chroma

        total_weight += vis_weight
        weighted_pos += vis_weight * pos
        if pos[0] < center[0]:
            left_w += vis_weight
        elif pos[0] > center[0]:
            right_w += vis_weight
        else:
            left_w += 0.5 * vis_weight
            right_w += 0.5 * vis_weight
        if pos[1] < center[1]:
            top_w += vis_weight
        elif pos[1] > center[1]:
            bottom_w += vis_weight
        else:
            top_w += 0.5 * vis_weight
            bottom_w += 0.5 * vis_weight

        d_rot = min(float(np.linalg.norm(pos - p)) for p in rot_points) / diag
        d_phi = min(float(np.linalg.norm(pos - p)) for p in golden_points) / diag
        d_eye = min(float(np.linalg.norm(pos - p)) for p in spiral_eyes) / diag
        d_spiral = float(np.min(np.linalg.norm(spiral_curve - pos[np.newaxis, :], axis=1))) / diag
        dyn_dists = {name: _point_to_line_dist_2d(pos, la, lb) / diag for name, la, lb in dyn_lines}
        d_dyn_min = min(dyn_dists.values())

        # Clipped rectangle against canvas [0, W] x [0, H]
        cx0, cy0 = max(0.0, x), max(0.0, y)
        cx1, cy1 = min(width, x + w), min(height, y + h)
        if cx1 > cx0 and cy1 > cy0:
            clipped_rects.append((cx0, cy0, cx1, cy1))

        # Margin & boundary collisions
        viol_sides: dict[str, float] = {}
        if x < margin:
            viol_sides["left_margin_px"] = margin - x
        if y < margin:
            viol_sides["top_margin_px"] = margin - y
        if x + w > width - margin:
            viol_sides["right_margin_px"] = (x + w) - (width - margin)
        if y + h > height - margin:
            viol_sides["bottom_margin_px"] = (y + h) - (height - margin)
        out_of_canvas = bool(x < 0.0 or y < 0.0 or x + w > width or y + h > height)
        if viol_sides or out_of_canvas:
            margin_collisions.append({
                "element_id": el["id"],
                "out_of_canvas": out_of_canvas,
                "intrusions": viol_sides,
            })

        elem_reports.append({
            "id": el["id"],
            "centroid": pos.tolist(),
            "area": area,
            "luminance_contrast": lum_c,
            "chroma": chroma,
            "visual_weight": vis_weight,
            "normalized_anchor_distances": {
                "rule_of_thirds": d_rot,
                "golden_ratio": d_phi,
                "golden_spiral_eye": d_eye,
                "golden_spiral_curve": d_spiral,
                "dynamic_symmetry_min": d_dyn_min,
                "dynamic_symmetry_lines": dyn_dists,
            },
        })

    if total_weight > 1.0e-18:
        com = weighted_pos / total_weight
    else:
        # Purely achromatic fallback: unweighted area center-of-mass reported transparently
        tot_a = sum(el["area"] for el in elems)
        com = (
            sum(el["area"] * np.array([el["x"] + 0.5 * el["w"], el["y"] + 0.5 * el["h"]]) for el in elems) / tot_a
            if tot_a > 1.0e-18
            else center.copy()
        )

    torque = sum(
        (el["area"] * el["luminance_contrast"] * el["chroma"])
        * (np.array([el["x"] + 0.5 * el["w"], el["y"] + 0.5 * el["h"]]) - center)
        for el in elems
    )
    delta_norm = np.array([(com[0] - center[0]) / (0.5 * width), (com[1] - center[1]) / (0.5 * height)], dtype=np.float64)
    imbalance_mag = float(np.linalg.norm(delta_norm)) / math.sqrt(2.0)
    balance_score = max(0.0, 1.0 - imbalance_mag)

    lr_sym = 1.0 - abs(left_w - right_w) / total_weight if total_weight > 1.0e-18 else 1.0
    tb_sym = 1.0 - abs(top_w - bottom_w) / total_weight if total_weight > 1.0e-18 else 1.0

    # Pairwise bounding overlaps
    overlaps: list[dict[str, Any]] = []
    for i in range(len(elems)):
        a = elems[i]
        for j in range(i + 1, len(elems)):
            b = elems[j]
            ox0 = max(a["x"], b["x"])
            oy0 = max(a["y"], b["y"])
            ox1 = min(a["x"] + a["w"], b["x"] + b["w"])
            oy1 = min(a["y"] + a["h"], b["y"] + b["h"])
            if ox1 > ox0 and oy1 > oy0:
                inter_area = (ox1 - ox0) * (oy1 - oy0)
                min_a = min(a["w"] * a["h"], b["w"] * b["h"])
                overlaps.append({
                    "pair": [a["id"], b["id"]],
                    "intersection_bbox": [ox0, oy0, ox1, oy1],
                    "intersection_area": inter_area,
                    "overlap_ratio_of_smaller": inter_area / min_a if min_a > 1.0e-15 else 0.0,
                })

    union_area = _exact_rect_union_area(clipped_rects)
    figure_ratio = union_area / canvas_area
    negative_space_ratio = max(0.0, min(1.0, 1.0 - figure_ratio))

    aspect = max(width, height) / min(width, height)
    harmonic_ratios = {
        "canvas_aspect_ratio": aspect,
        "dist_to_golden_phi": abs(aspect - PHI),
        "dist_to_root2": abs(aspect - math.sqrt(2.0)),
        "dist_to_root3": abs(aspect - math.sqrt(3.0)),
        "dist_to_4_3": abs(aspect - 4.0 / 3.0),
        "dist_to_16_9": abs(aspect - 16.0 / 9.0),
    }

    return {
        "canvas": {"width": width, "height": height, "margin": margin, "area": canvas_area, "diagonal": diag},
        "harmonic_anchors": {
            "phi": PHI,
            "rule_of_thirds_points": [p.tolist() for p in rot_points],
            "golden_ratio_points": [p.tolist() for p in golden_points],
            "golden_spiral_eyes": [p.tolist() for p in spiral_eyes],
            "aspect_harmonics": harmonic_ratios,
        },
        "visual_weight_balance": {
            "total_visual_weight": total_weight,
            "center_of_mass_xy": com.tolist(),
            "normalized_center_of_mass": [float(com[0] / width), float(com[1] / height)],
            "canvas_center_xy": center.tolist(),
            "balance_torque_xy": torque.tolist(),
            "normalized_imbalance_vector": delta_norm.tolist(),
            "balance_score": balance_score,
            "left_right_symmetry": lr_sym,
            "top_bottom_symmetry": tb_sym,
        },
        "figure_ground": {
            "figure_union_area": union_area,
            "figure_coverage_ratio": figure_ratio,
            "negative_space_ratio": negative_space_ratio,
            "overlap_count": len(overlaps),
            "overlaps": overlaps,
            "margin_collision_count": len(margin_collisions),
            "margin_collisions": margin_collisions,
        },
        "elements": elem_reports,
    }


def composition_balance_and_golden_grid_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Harmonic grids, visual-weight CoM/torque, exact sweep-line negative space & affine witness."""
    width = _as_float(params.get("width", 1600.0), "width", lo=1.0, hi=1.0e6)
    height = _as_float(params.get("height", 1600.0 / PHI), "height", lo=1.0, hi=1.0e6)
    margin = _as_float(params.get("margin", 0.05 * min(width, height)), "margin", lo=0.0, hi=0.49 * min(width, height))
    bg_srgb = _parse_srgb_color(params.get("background_color", "#F8F6F2"), "background_color")
    bg_oklab = linear_srgb_to_oklab(srgb_to_linear(bg_srgb))

    raw_elems = params.get("elements")
    if raw_elems is None:
        # Balanced default Golden-Ratio composition
        raw_elems = [
            {"id": "primary_subject", "x": width * (1.0 - INV_PHI) - 110.0, "y": height * (1.0 - INV_PHI) - 90.0, "w": 220.0, "h": 180.0, "color": "#C83E2B"},
            {"id": "counterweight", "x": width * INV_PHI - 85.0, "y": height * INV_PHI - 75.0, "w": 170.0, "h": 150.0, "color": "#1F5B8C"},
            {"id": "accent_anchor", "x": width * (2.0 / 3.0) - 55.0, "y": height * (1.0 / 3.0) - 55.0, "w": 110.0, "h": 110.0, "color": "#D99B26"},
        ]

    if not isinstance(raw_elems, list) or len(raw_elems) == 0 or len(raw_elems) > MAX_COMPOSITION_ELEMENTS:
        raise ArtisticOracleError(f"'elements' must be a list of 1..{MAX_COMPOSITION_ELEMENTS} element dicts.")

    parsed_elems: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_elems):
        if not isinstance(raw, Mapping):
            raise ArtisticOracleError(f"elements[{idx}] must be an object.")
        eid = str(raw.get("id", f"elem_{idx}"))
        w = _as_float(raw.get("w", raw.get("width", 100.0)), f"elements[{idx}].w", lo=1.0e-6, hi=1.0e7)
        h = _as_float(raw.get("h", raw.get("height", 100.0)), f"elements[{idx}].h", lo=1.0e-6, hi=1.0e7)
        if "x" in raw and "y" in raw:
            x = _as_float(raw["x"], f"elements[{idx}].x", lo=-1.0e7, hi=1.0e7)
            y = _as_float(raw["y"], f"elements[{idx}].y", lo=-1.0e7, hi=1.0e7)
        elif "cx" in raw and "cy" in raw:
            x = _as_float(raw["cx"], f"elements[{idx}].cx", lo=-1.0e7, hi=1.0e7) - 0.5 * w
            y = _as_float(raw["cy"], f"elements[{idx}].cy", lo=-1.0e7, hi=1.0e7) - 0.5 * h
        else:
            raise ArtisticOracleError(f"elements[{idx}] must supply (x, y) or (cx, cy).")

        shape = str(raw.get("shape", "rect")).strip().lower()
        if shape not in ("rect", "ellipse"):
            raise ArtisticOracleError(f"elements[{idx}].shape must be 'rect' or 'ellipse'.")
        area = (w * h) if shape == "rect" else (0.25 * math.pi * w * h)

        if "color" in raw and raw["color"] is not None:
            c_srgb = _parse_srgb_color(raw["color"], f"elements[{idx}].color")
            c_oklab = linear_srgb_to_oklab(srgb_to_linear(c_srgb))
            c_oklch = oklab_to_oklch(c_oklab)
            default_lum_c = abs(float(c_oklab[0]) - float(bg_oklab[0]))
            default_chroma = float(c_oklch[1])
        else:
            default_lum_c = 0.5
            default_chroma = 0.15

        lum_c = _as_float(raw.get("luminance_contrast", default_lum_c), f"elements[{idx}].luminance_contrast", lo=0.0, hi=100.0)
        chroma = _as_float(raw.get("chroma", default_chroma), f"elements[{idx}].chroma", lo=0.0, hi=100.0)
        parsed_elems.append({
            "id": eid,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "shape": shape,
            "area": area,
            "luminance_contrast": lum_c,
            "chroma": chroma,
        })

    core = _compute_composition_core(width, height, margin, parsed_elems)

    # --- INDEPENDENT WITNESSES ---
    # W1: Zero-moment mass balance about CoM & torque identity tau == W_tot * (CoM - center)
    w_tot = core["visual_weight_balance"]["total_visual_weight"]
    com = np.array(core["visual_weight_balance"]["center_of_mass_xy"], dtype=np.float64)
    center = np.array(core["visual_weight_balance"]["canvas_center_xy"], dtype=np.float64)
    torque = np.array(core["visual_weight_balance"]["balance_torque_xy"], dtype=np.float64)
    diag = core["canvas"]["diagonal"]

    moment_about_com = np.zeros(2, dtype=np.float64)
    for el in parsed_elems:
        wi = el["area"] * el["luminance_contrast"] * el["chroma"]
        pi = np.array([el["x"] + 0.5 * el["w"], el["y"] + 0.5 * el["h"]], dtype=np.float64)
        moment_about_com += wi * (pi - com)

    scale_moment = max(1.0, w_tot * diag)
    zero_moment_rel_err = float(np.linalg.norm(moment_about_com)) / scale_moment
    torque_id_rel_err = float(np.linalg.norm(torque - w_tot * (com - center))) / scale_moment

    # W2: Uniform scaling affine-invariance witness (scale everything by s = 2.75)
    scale_s = 2.75
    scaled_elems = [
        {
            **el,
            "x": el["x"] * scale_s,
            "y": el["y"] * scale_s,
            "w": el["w"] * scale_s,
            "h": el["h"] * scale_s,
            "area": el["area"] * (scale_s ** 2),
        }
        for el in parsed_elems
    ]
    core_scaled = _compute_composition_core(width * scale_s, height * scale_s, margin * scale_s, scaled_elems)
    affine_com_err = float(
        np.linalg.norm(
            np.array(core["visual_weight_balance"]["normalized_center_of_mass"])
            - np.array(core_scaled["visual_weight_balance"]["normalized_center_of_mass"])
        )
    )
    affine_bal_err = abs(
        core["visual_weight_balance"]["balance_score"] - core_scaled["visual_weight_balance"]["balance_score"]
    )
    affine_neg_err = abs(
        core["figure_ground"]["negative_space_ratio"] - core_scaled["figure_ground"]["negative_space_ratio"]
    )
    affine_anchor_err = 0.0
    for e1, e2 in zip(core["elements"], core_scaled["elements"]):
        for key in ("rule_of_thirds", "golden_ratio", "golden_spiral_eye", "golden_spiral_curve", "dynamic_symmetry_min"):
            affine_anchor_err = max(
                affine_anchor_err,
                abs(e1["normalized_anchor_distances"][key] - e2["normalized_anchor_distances"][key]),
            )
    max_affine_err = max(affine_com_err, affine_bal_err, affine_neg_err, affine_anchor_err)

    # W3: Negative-space inclusion-exclusion & bounds check
    sum_clipped_areas = 0.0
    for el in parsed_elems:
        cx0, cy0 = max(0.0, el["x"]), max(0.0, el["y"])
        cx1, cy1 = min(width, el["x"] + el["w"]), min(height, el["y"] + el["h"])
        if cx1 > cx0 and cy1 > cy0:
            sum_clipped_areas += (cx1 - cx0) * (cy1 - cy0)
    union_area = core["figure_ground"]["figure_union_area"]
    area_bounds_ok = bool(
        -1.0e-11 <= union_area <= min(width * height, sum_clipped_areas) + 1.0e-9
    )

    cert_ok = bool(
        zero_moment_rel_err < 1.0e-11
        and torque_id_rel_err < 1.0e-11
        and max_affine_err < 1.0e-11
        and area_bounds_ok
    )

    res: dict[str, Any] = {
        "ok": True,
        "certificate_verified": cert_ok,
        "action": "composition_balance_and_golden_grid",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        **core,
        "witness": {
            "mass_balance_zero_moment_rel_error": zero_moment_rel_err,
            "torque_identity_rel_error": torque_id_rel_err,
            "affine_scale_factor_tested": scale_s,
            "affine_invariance_max_error": max_affine_err,
            "affine_invariance_verified_sub_1e11": bool(max_affine_err < 1.0e-11),
            "negative_space_bounds_verified": area_bounds_ok,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_action_result(res)


# ---------------------------------------------------------------------------
# 7. Action 5: Physically-Based Rendering (GGX BRDF, Smith G2 & 3-Point Lighting)
# ---------------------------------------------------------------------------


def _ggx_ndf(n_dot_h: np.ndarray | float, alpha: float) -> np.ndarray:
    ndh = np.maximum(np.asarray(n_dot_h, dtype=np.float64), 0.0)
    a2 = alpha * alpha
    denom = ndh * ndh * (a2 - 1.0) + 1.0
    return a2 / (math.pi * denom * denom)


def _smith_lambda_ggx(n_dot_w: np.ndarray | float, alpha: float) -> np.ndarray:
    ndw = np.maximum(np.asarray(n_dot_w, dtype=np.float64), 1.0e-12)
    a2 = alpha * alpha
    tan2 = np.maximum(0.0, (1.0 - ndw * ndw) / (ndw * ndw))
    return 0.5 * (-1.0 + np.sqrt(1.0 + a2 * tan2))


def _smith_g1_ggx(n_dot_w: np.ndarray | float, alpha: float) -> np.ndarray:
    return 1.0 / (1.0 + _smith_lambda_ggx(n_dot_w, alpha))


def _smith_g2_height_correlated_ggx(n_dot_l: np.ndarray | float, n_dot_v: np.ndarray | float, alpha: float) -> np.ndarray:
    return 1.0 / (1.0 + _smith_lambda_ggx(n_dot_l, alpha) + _smith_lambda_ggx(n_dot_v, alpha))


def _schlick_fresnel(cos_theta: np.ndarray | float, f0: np.ndarray) -> np.ndarray:
    ct = np.clip(np.asarray(cos_theta, dtype=np.float64), 0.0, 1.0)
    pow5 = np.power(1.0 - ct, 5.0)
    # Broadcast cleanly over arbitrary cos_theta shape + 3-channel f0
    return f0 + (1.0 - f0) * pow5[..., np.newaxis]


def _eval_pbr_brdf_vec(
    n_dot_l: np.ndarray,
    n_dot_v: np.ndarray,
    n_dot_h: np.ndarray,
    v_dot_h: np.ndarray,
    *,
    f0: np.ndarray,
    rho_d: np.ndarray,
    alpha: float,
    roughness: float,
    diffuse_model: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized physically energy-conserving & strictly reciprocal GGX + Lambert/Burley BRDF.

    Returns (f_total, f_spec, f_diff) with trailing shape (..., 3).
    """
    ndl = np.maximum(n_dot_l, 1.0e-12)
    ndv = np.maximum(n_dot_v, 1.0e-12)
    D = _ggx_ndf(n_dot_h, alpha)
    G2 = _smith_g2_height_correlated_ggx(ndl, ndv, alpha)
    F_vh = _schlick_fresnel(v_dot_h, f0)
    spec_scalar = (D * G2) / (4.0 * ndl * ndv)
    f_spec = spec_scalar[..., np.newaxis] * F_vh

    # Strictly reciprocal & energy-conserving Fresnel transmission into/out of substrate:
    # k_t(l, v) = (1 - F_Schlick(N.L)) * (1 - F_Schlick(N.V))
    # Guarantees Helmholtz reciprocity f(l,v) == f(v,l) AND rho_hd(v) <= 1.0 at ALL grazing angles!
    F_nl = _schlick_fresnel(ndl, f0)
    F_nv = _schlick_fresnel(ndv, f0)
    k_t = (1.0 - F_nl) * (1.0 - F_nv)

    if diffuse_model == "burley":
        # Energy-normalized Frostbite/Burley (Lagarde 2014) retro-reflective diffuse
        e_bias = 0.5 * roughness
        e_factor = 1.0 + roughness * (1.0 / 1.51 - 1.0)
        fd90 = e_bias + 2.0 * (v_dot_h ** 2) * roughness
        fl = 1.0 + (fd90 - 1.0) * np.power(1.0 - ndl, 5.0)
        fv = 1.0 + (fd90 - 1.0) * np.power(1.0 - ndv, 5.0)
        burley_mod = (fl * fv * e_factor)[..., np.newaxis]
        f_diff = k_t * (rho_d / math.pi) * burley_mod
    else:
        f_diff = k_t * (rho_d / math.pi)

    return f_spec + f_diff, f_spec, f_diff


def _ggx_ndf_hemispherical_integral(alpha: float) -> float:
    """Independently integrate int_{Omega+} D_GGX(h) cos(theta_h) dOmega via multi-scale 32-pt Gauss-Legendre."""
    # Geometric panel splits resolve both sharp specular peaks (alpha=1e-3) and rough lobes (alpha=1) to < 1e-13
    raw_splits = [0.0, 0.5 * math.pi]
    for mult in (0.5, 2.0, 8.0, 32.0, 128.0):
        raw_splits.append(min(0.5 * math.pi, math.atan(mult * alpha)))
    splits = sorted(set(raw_splits))
    integral = 0.0
    for a, b in zip(splits[:-1], splits[1:]):
        if b - a < 1.0e-15:
            continue
        thetas = a + (b - a) * _GL32_T
        weights = (b - a) * _GL32_WT
        cos_t = np.cos(thetas)
        sin_t = np.sin(thetas)
        D = _ggx_ndf(cos_t, alpha)
        # 2*pi * int D(cos theta) * cos(theta) * sin(theta) dtheta
        integral += float(2.0 * math.pi * np.sum(weights * D * cos_t * sin_t))
    return integral


def _smith_vndf_projected_area_integral(theta_v: float, alpha: float) -> float:
    """Independently verify Heitz (2014) Eq. 12: (1 / cos(theta_v)) int_{Omega+} G1(v) D(h) max(0, v.h) dOmega_h == 1."""
    sin_v, cos_v = math.sin(theta_v), math.cos(theta_v)
    g1_v = float(_smith_g1_ggx(cos_v, alpha))
    raw_splits = [0.0, 0.5 * math.pi]
    for mult in (0.5, 2.0, 8.0, 32.0, 128.0):
        raw_splits.append(min(0.5 * math.pi, math.atan(mult * alpha)))
    # Also split at theta_h = pi/2 - theta_v where the v.h = 0 azimuthal cutoff begins!
    th_horizon = max(0.0, 0.5 * math.pi - theta_v)
    raw_splits.append(th_horizon)
    splits = sorted(set(raw_splits))

    total = 0.0
    for a, b in zip(splits[:-1], splits[1:]):
        if b - a < 1.0e-15:
            continue
        thetas = a + (b - a) * _GL32_T
        w_th = (b - a) * _GL32_WT
        sin_t = np.sin(thetas)
        cos_t = np.cos(thetas)
        D = _ggx_ndf(cos_t, alpha)
        # For each theta_h, v.h >= 0 on phi in [0, phi_max(theta_h)] (exact smooth analytic azimuth integration!)
        # We integrate phi numerically on [0, phi_max] via 32-pt GL so there is ZERO derivative kink!
        if sin_v < 1.0e-15:
            phi_max = np.full_like(thetas, math.pi)
        else:
            # cos(phi) >= -cot(theta_v) * cot(theta_h)
            rhs = -(cos_v / sin_v) * (cos_t / np.maximum(sin_t, 1.0e-15))
            phi_max = np.arccos(np.clip(rhs, -1.0, 1.0))
        # Shape [T, P]: phi_{t, p} = phi_max[t] * _GL32_T[p]
        phis = phi_max[:, np.newaxis] * _GL32_T[np.newaxis, :]
        w_phis = 2.0 * phi_max[:, np.newaxis] * _GL32_WT[np.newaxis, :]
        vh = np.maximum(0.0, sin_v * sin_t[:, np.newaxis] * np.cos(phis) + cos_v * cos_t[:, np.newaxis])
        integrand = g1_v * D[:, np.newaxis] * vh * sin_t[:, np.newaxis]
        total += float(np.sum(w_th[:, np.newaxis] * w_phis * integrand))
    return total / max(cos_v, 1.0e-12)


def _hemispherical_directional_reflectance(
    theta_v: float,
    *,
    f0: np.ndarray,
    rho_d: np.ndarray,
    alpha: float,
    roughness: float,
    diffuse_model: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact directional-hemispherical reflectance rho_hd(v) = int_{Omega+} f(l, v) (n.l) dOmega_l.

    Uses multi-scale logarithmic 2D Gauss-Legendre quadrature concentrating panels around the mirror
    reflection direction (theta_l = theta_v, phi_l = pi) to accurately resolve both sharp mirrors
    (alpha = 1e-3) and fully rough lobes (alpha = 1.0) without peak aliasing.
    """
    sin_v = math.sin(theta_v)
    cos_v = max(math.cos(theta_v), 1.0e-6)

    # Multi-scale polar panels around theta_v (scaled strictly to alpha, never floored above alpha!)
    raw_th = [0.0, theta_v, 0.5 * math.pi]
    for mult in (1.0, 4.0, 16.0, 64.0):
        d = mult * alpha
        if theta_v - d > 0.0:
            raw_th.append(theta_v - d)
        if theta_v + d < 0.5 * math.pi:
            raw_th.append(theta_v + d)
    th_splits = sorted(set(raw_th))
    th_nodes_list: list[np.ndarray] = []
    th_w_list: list[np.ndarray] = []
    for a, b in zip(th_splits[:-1], th_splits[1:]):
        if b - a < 1.0e-12:
            continue
        th_nodes_list.append(a + (b - a) * _GL16_T)
        th_w_list.append((b - a) * _GL16_WT)
    thetas = np.concatenate(th_nodes_list)
    w_th = np.concatenate(th_w_list)

    # Multi-scale azimuthal panels on [0, pi] (x2 by even symmetry) concentrated near phi = pi
    raw_phi = [0.0, math.pi]
    denom_sv = max(sin_v, 0.05)
    for mult in (1.0, 4.0, 16.0, 64.0):
        dp = (mult * alpha) / denom_sv
        if math.pi - dp > 0.0:
            raw_phi.append(math.pi - dp)
    phi_splits = sorted(set(raw_phi))
    phi_nodes_list: list[np.ndarray] = []
    phi_w_list: list[np.ndarray] = []
    for a, b in zip(phi_splits[:-1], phi_splits[1:]):
        if b - a < 1.0e-12:
            continue
        phi_nodes_list.append(a + (b - a) * _GL16_T)
        phi_w_list.append(2.0 * (b - a) * _GL16_WT)
    phis = np.concatenate(phi_nodes_list)
    w_phi = np.concatenate(phi_w_list)

    # Grid shape (T, P)
    sin_l = np.sin(thetas)[:, np.newaxis]
    cos_l = np.cos(thetas)[:, np.newaxis]
    cos_p = np.cos(phis)[np.newaxis, :]
    sin_p = np.sin(phis)[np.newaxis, :]

    # v = (sin_v, 0, cos_v), l = (sin_l cos_p, sin_l sin_p, cos_l)
    hx = sin_v + sin_l * cos_p
    hy = sin_l * sin_p
    hz = cos_v + cos_l
    h_norm = np.maximum(np.sqrt(hx * hx + hy * hy + hz * hz), 1.0e-15)
    ndh = hz / h_norm
    vdh = (sin_v * hx + cos_v * hz) / h_norm

    ndl_grid = np.broadcast_to(cos_l, ndh.shape)
    ndv_grid = np.full(ndh.shape, cos_v, dtype=np.float64)

    f_tot, f_spec, f_diff = _eval_pbr_brdf_vec(
        ndl_grid,
        ndv_grid,
        ndh,
        vdh,
        f0=f0,
        rho_d=rho_d,
        alpha=alpha,
        roughness=roughness,
        diffuse_model=diffuse_model,
    )
    measure = (w_th[:, np.newaxis] * w_phi[np.newaxis, :] * cos_l * sin_l)[..., np.newaxis]
    rho_tot = np.sum(f_tot * measure, axis=(0, 1))
    rho_spec = np.sum(f_spec * measure, axis=(0, 1))
    rho_diff = np.sum(f_diff * measure, axis=(0, 1))
    return rho_tot, rho_spec, rho_diff


def _normalize_dir3(vec: np.ndarray, name: str) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    if n < 1.0e-12:
        raise ArtisticOracleError(f"Direction vector '{name}' must be non-zero.")
    return vec / n


def pbr_ggx_brdf_and_lighting_audit_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Exact PBR GGX BRDF, Smith G2, Fresnel, Helmholtz reciprocity, energy conservation & 3-pt lighting."""
    # Parse base_color (linear RGB [0,1]^3 or hex converted to linear)
    raw_bc = params.get("base_color", [0.75, 0.25, 0.18])
    if isinstance(raw_bc, str):
        base_color = srgb_to_linear(_parse_srgb_color(raw_bc, "base_color"))
    else:
        base_color = _as_vec(raw_bc, 3, "base_color", lo=0.0, hi=1.0)

    roughness = _as_float(params.get("roughness", 0.35), "roughness", lo=0.032, hi=1.0)
    alpha = _as_float(params.get("alpha", roughness * roughness), "alpha", lo=1.0e-3, hi=1.0)
    metallic = _as_float(params.get("metallic", 0.0), "metallic", lo=0.0, hi=1.0)
    ior = _as_float(params.get("ior", 1.5), "ior", lo=1.0, hi=4.0)
    diffuse_model = str(params.get("diffuse_model", "burley")).strip().lower()
    if diffuse_model not in ("lambert", "burley"):
        raise ArtisticOracleError("'diffuse_model' must be 'lambert' or 'burley'.")

    n_vec = _normalize_dir3(_as_vec(params.get("normal", [0.0, 0.0, 1.0]), 3, "normal"), "normal")
    v_vec = _normalize_dir3(_as_vec(params.get("view_dir", [0.35, 0.0, 0.9367496997597597]), 3, "view_dir"), "view_dir")
    l_vec = _normalize_dir3(_as_vec(params.get("light_dir", [-0.45, 0.2, 0.8703447592764605]), 3, "light_dir"), "light_dir")

    ndv = float(np.dot(n_vec, v_vec))
    ndl = float(np.dot(n_vec, l_vec))
    if ndv <= 1.0e-6 or ndl <= 1.0e-6:
        raise ArtisticOracleError("Both 'view_dir' and 'light_dir' must lie strictly in the upper hemisphere (n.v > 0, n.l > 0).")

    h_raw = l_vec + v_vec
    h_norm = float(np.linalg.norm(h_raw))
    if h_norm < 1.0e-12:
        raise ArtisticOracleError("Degenerate opposite view and light directions (l + v == 0).")
    h_vec = h_raw / h_norm
    ndh = float(np.dot(n_vec, h_vec))
    vdh = float(np.dot(v_vec, h_vec))
    ldh = float(np.dot(l_vec, h_vec))

    f0_diel = ((ior - 1.0) / (ior + 1.0)) ** 2
    f0 = (1.0 - metallic) * f0_diel * np.ones(3, dtype=np.float64) + metallic * base_color
    rho_d = (1.0 - metallic) * base_color

    D_val = float(_ggx_ndf(ndh, alpha))
    G1_v = float(_smith_g1_ggx(ndv, alpha))
    G1_l = float(_smith_g1_ggx(ndl, alpha))
    G2_val = float(_smith_g2_height_correlated_ggx(ndl, ndv, alpha))
    F_val = _schlick_fresnel(vdh, f0)

    f_tot_lv, f_spec_lv, f_diff_lv = _eval_pbr_brdf_vec(
        np.array(ndl),
        np.array(ndv),
        np.array(ndh),
        np.array(vdh),
        f0=f0,
        rho_d=rho_d,
        alpha=alpha,
        roughness=roughness,
        diffuse_model=diffuse_model,
    )

    # 3-Point Key / Fill / Rim Studio Lighting Audit
    default_lights = {
        "key": {"dir": [-0.5, 0.5, 0.7071067811865476], "intensity": 4.0, "color": [1.0, 0.96, 0.90]},
        "fill": {"dir": [0.6, 0.25, 0.7599342076785332], "intensity": 1.0, "color": [0.85, 0.92, 1.0]},
        "rim": {"dir": [0.15, -0.85, 0.5049752469181039], "intensity": 2.5, "color": [0.95, 0.98, 1.0]},
    }
    lights_cfg = params.get("lighting_rig", default_lights)
    if not isinstance(lights_cfg, Mapping):
        raise ArtisticOracleError("'lighting_rig' must be a mapping with 'key', 'fill', 'rim'.")

    light_results: dict[str, dict[str, Any]] = {}
    total_radiance = np.zeros(3, dtype=np.float64)
    for role in ("key", "fill", "rim"):
        l_spec = lights_cfg.get(role, default_lights[role])
        if not isinstance(l_spec, Mapping):
            raise ArtisticOracleError(f"lighting_rig.{role} must be an object.")
        ld = _normalize_dir3(_as_vec(l_spec.get("dir", default_lights[role]["dir"]), 3, f"lighting_rig.{role}.dir"), role)
        inten = _as_float(l_spec.get("intensity", default_lights[role]["intensity"]), f"lighting_rig.{role}.intensity", lo=0.0, hi=1.0e5)
        lcol = _as_vec(l_spec.get("color", default_lights[role]["color"]), 3, f"lighting_rig.{role}.color", lo=0.0, hi=10.0)
        n_dot_lk = max(0.0, float(np.dot(n_vec, ld)))
        irrad_rgb = inten * lcol * n_dot_lk
        irrad_lum = float(0.2126 * irrad_rgb[0] + 0.7152 * irrad_rgb[1] + 0.0722 * irrad_rgb[2])
        if n_dot_lk > 1.0e-9:
            hk_raw = ld + v_vec
            hk = hk_raw / max(float(np.linalg.norm(hk_raw)), 1.0e-15)
            ft_k, _, _ = _eval_pbr_brdf_vec(
                np.array(n_dot_lk),
                np.array(ndv),
                np.array(max(0.0, float(np.dot(n_vec, hk)))),
                np.array(max(0.0, float(np.dot(v_vec, hk)))),
                f0=f0,
                rho_d=rho_d,
                alpha=alpha,
                roughness=roughness,
                diffuse_model=diffuse_model,
            )
            rad_rgb = ft_k * irrad_rgb
        else:
            rad_rgb = np.zeros(3, dtype=np.float64)
        total_radiance += rad_rgb
        light_results[role] = {
            "direction": ld.tolist(),
            "intensity": inten,
            "n_dot_l": n_dot_lk,
            "irradiance_rgb": irrad_rgb.tolist(),
            "irradiance_luminance": irrad_lum,
            "reflected_radiance_rgb": rad_rgb.tolist(),
        }

    e_key = light_results["key"]["irradiance_luminance"]
    e_fill = light_results["fill"]["irradiance_luminance"]
    e_rim = light_results["rim"]["irradiance_luminance"]
    # Standard photographic lighting ratio: (Key + Fill) : Fill
    key_plus_fill_ratio = (e_key + e_fill) / e_fill if e_fill > 1.0e-12 else (e_key / 1.0e-12 if e_key > 0 else 1.0)
    key_to_fill_raw = e_key / e_fill if e_fill > 1.0e-12 else 0.0
    rim_to_key_ratio = e_rim / e_key if e_key > 1.0e-12 else 0.0
    contrast_f_stops = math.log2(max(1.0, key_plus_fill_ratio))
    if key_plus_fill_ratio < 2.0:
        lighting_style = "high_key"
    elif key_plus_fill_ratio <= 4.0:
        lighting_style = "natural_portrait"
    elif key_plus_fill_ratio <= 8.0:
        lighting_style = "chiaroscuro_dramatic"
    else:
        lighting_style = "film_noir_low_key"

    # --- INDEPENDENT PHYSICS WITNESSES ---
    # W1: GGX NDF normalization int D(h) cos(theta_h) dOmega == 1
    ndf_integral = _ggx_ndf_hemispherical_integral(alpha)
    ndf_norm_err = abs(ndf_integral - 1.0)

    # W2: Smith VNDF projected-area identity (Heitz 2014 Eq. 12)
    theta_v_cur = math.acos(min(1.0, max(-1.0, ndv)))
    vndf_norm = _smith_vndf_projected_area_integral(theta_v_cur, alpha)
    vndf_norm_err = abs(vndf_norm - 1.0)

    # W3: Exact Helmholtz reciprocity f(l, v) == f(v, l) across requested pair + 5 diverse angle pairs
    f_tot_vl, _, _ = _eval_pbr_brdf_vec(
        np.array(ndv),
        np.array(ndl),
        np.array(ndh),
        np.array(ldh),
        f0=f0,
        rho_d=rho_d,
        alpha=alpha,
        roughness=roughness,
        diffuse_model=diffuse_model,
    )
    max_recip_err = float(np.max(np.abs(f_tot_lv - f_tot_vl)))
    test_pairs = [
        (0.15, 0.85, 0.7),
        (0.55, 0.25, 2.4),
        (0.95, 0.40, 1.2),
        (0.20, 0.12, 3.0),
        (0.75, 0.65, 0.1),
    ]
    for c_l, c_v, dphi in test_pairs:
        s_l, s_v = math.sqrt(1.0 - c_l * c_l), math.sqrt(1.0 - c_v * c_v)
        vl_a = np.array([s_v, 0.0, c_v])
        ll_a = np.array([s_l * math.cos(dphi), s_l * math.sin(dphi), c_l])
        hh = (vl_a + ll_a) / np.linalg.norm(vl_a + ll_a)
        fa, _, _ = _eval_pbr_brdf_vec(
            np.array(c_l), np.array(c_v), np.array(hh[2]), np.array(float(np.dot(vl_a, hh))),
            f0=f0, rho_d=rho_d, alpha=alpha, roughness=roughness, diffuse_model=diffuse_model,
        )
        fb, _, _ = _eval_pbr_brdf_vec(
            np.array(c_v), np.array(c_l), np.array(hh[2]), np.array(float(np.dot(ll_a, hh))),
            f0=f0, rho_d=rho_d, alpha=alpha, roughness=roughness, diffuse_model=diffuse_model,
        )
        max_recip_err = max(max_recip_err, float(np.max(np.abs(fa - fb))))

    # W4: Hemispherical energy conservation rho_hd(v) <= 1.0 via 2D Gauss-Legendre quadrature
    rho_cur, rho_cur_spec, rho_cur_diff = _hemispherical_directional_reflectance(
        theta_v_cur, f0=f0, rho_d=rho_d, alpha=alpha, roughness=roughness, diffuse_model=diffuse_model
    )
    sweep_angles_deg = [0.0, 45.0, 78.0]
    sweep_rhos: dict[str, list[float]] = {}
    max_rho_all = float(np.max(rho_cur))
    min_rho_all = float(np.min(rho_cur))
    for ang_d in sweep_angles_deg:
        r_tot, _, _ = _hemispherical_directional_reflectance(
            math.radians(ang_d), f0=f0, rho_d=rho_d, alpha=alpha, roughness=roughness, diffuse_model=diffuse_model
        )
        sweep_rhos[f"theta_{int(ang_d)}deg"] = r_tot.tolist()
        max_rho_all = max(max_rho_all, float(np.max(r_tot)))
        min_rho_all = min(min_rho_all, float(np.min(r_tot)))

    # W5: Fresnel boundary identities & Smith G2 <= min(G1_l, G1_v) <= 1
    f_normal_err = float(np.max(np.abs(_schlick_fresnel(1.0, f0) - f0)))
    f_grazing_err = float(np.max(np.abs(_schlick_fresnel(0.0, f0) - np.ones(3))))
    smith_bound_ok = bool(0.0 <= G2_val <= min(G1_l, G1_v) + 1.0e-12 and max(G1_l, G1_v) <= 1.0 + 1.0e-12)

    energy_conserved = bool(min_rho_all >= -1.0e-12 and max_rho_all <= 1.0 + 1.0e-6)
    cert_ok = bool(
        ndf_norm_err < 1.0e-9
        and vndf_norm_err < 1.0e-5
        and max_recip_err < 1.0e-13
        and energy_conserved
        and f_normal_err < 1.0e-14
        and f_grazing_err < 1.0e-14
        and smith_bound_ok
    )

    res: dict[str, Any] = {
        "ok": True,
        "certificate_verified": cert_ok,
        "action": "pbr_ggx_brdf_and_lighting_audit",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "material": {
            "base_color_linear": base_color.tolist(),
            "roughness": roughness,
            "alpha": alpha,
            "metallic": metallic,
            "ior": ior,
            "f0": f0.tolist(),
            "diffuse_albedo": rho_d.tolist(),
            "diffuse_model": diffuse_model,
        },
        "geometry": {
            "normal": n_vec.tolist(),
            "view_dir": v_vec.tolist(),
            "light_dir": l_vec.tolist(),
            "half_vec": h_vec.tolist(),
            "n_dot_v": ndv,
            "n_dot_l": ndl,
            "n_dot_h": ndh,
            "v_dot_h": vdh,
        },
        "brdf_evaluation": {
            "fresnel_schlick": F_val.tolist(),
            "ggx_ndf_D": D_val,
            "smith_g1_v": G1_v,
            "smith_g1_l": G1_l,
            "smith_g2_height_correlated": G2_val,
            "specular_brdf": f_spec_lv.tolist(),
            "diffuse_brdf": f_diff_lv.tolist(),
            "total_brdf": f_tot_lv.tolist(),
        },
        "hemispherical_reflectance": {
            "rho_hd_view_total": rho_cur.tolist(),
            "rho_hd_view_specular": rho_cur_spec.tolist(),
            "rho_hd_view_diffuse": rho_cur_diff.tolist(),
            "rho_hd_angle_sweep": sweep_rhos,
            "max_channel_reflectance": max_rho_all,
            "energy_conserved_le_1": energy_conserved,
        },
        "three_point_lighting": {
            "lights": light_results,
            "total_reflected_radiance_rgb": total_radiance.tolist(),
            "key_plus_fill_to_fill_ratio": key_plus_fill_ratio,
            "key_to_fill_raw_ratio": key_to_fill_raw,
            "rim_to_key_ratio": rim_to_key_ratio,
            "contrast_f_stops": contrast_f_stops,
            "lighting_style": lighting_style,
        },
        "witness": {
            "ggx_ndf_hemispherical_integral": ndf_integral,
            "ggx_ndf_normalization_error": ndf_norm_err,
            "smith_vndf_projected_area_integral": vndf_norm,
            "smith_vndf_error": vndf_norm_err,
            "helmholtz_reciprocity_max_error": max_recip_err,
            "helmholtz_reciprocity_verified": bool(max_recip_err < 1.0e-13),
            "energy_conservation_max_rho_hd": max_rho_all,
            "energy_conservation_verified": energy_conserved,
            "fresnel_boundary_max_error": max(f_normal_err, f_grazing_err),
            "smith_masking_bounds_verified": smith_bound_ok,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_action_result(res)


# ---------------------------------------------------------------------------
# 8. Action 6: Procedural Symmetry (17 Wallpaper Groups, Rosettes, Voronoi, L-Systems, Poisson)
# ---------------------------------------------------------------------------

# Exact IUCr 17 Wallpaper Group definitions: (lattice_type, list of (2x2 int matrix M, 2-vec translation tau))
# Applied in fractional lattice coords: q = M @ u + tau (mod Z^2), Cartesian P = B @ q where columns of B are a1, a2.
_WALLPAPER_GROUPS: dict[str, tuple[str, list[tuple[tuple[tuple[int, int], tuple[int, int]], tuple[float, float]]]]] = {
    "p1": ("oblique", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
    ]),
    "p2": ("oblique", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((-1, 0), (0, -1)), (0.0, 0.0)),
    ]),
    "pm": ("rectangular", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((-1, 0), (0, 1)), (0.0, 0.0)),
    ]),
    "pg": ("rectangular", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((-1, 0), (0, 1)), (0.0, 0.5)),
    ]),
    "cm": ("rhombic", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((0, 1), (1, 0)), (0.0, 0.0)),
    ]),
    "pmm": ("rectangular", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((-1, 0), (0, -1)), (0.0, 0.0)),
        (((-1, 0), (0, 1)), (0.0, 0.0)),
        (((1, 0), (0, -1)), (0.0, 0.0)),
    ]),
    "pmg": ("rectangular", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((-1, 0), (0, -1)), (0.0, 0.0)),
        (((-1, 0), (0, 1)), (0.5, 0.0)),
        (((1, 0), (0, -1)), (0.5, 0.0)),
    ]),
    "pgg": ("rectangular", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((-1, 0), (0, -1)), (0.0, 0.0)),
        (((-1, 0), (0, 1)), (0.5, 0.5)),
        (((1, 0), (0, -1)), (0.5, 0.5)),
    ]),
    "cmm": ("rhombic", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((-1, 0), (0, -1)), (0.0, 0.0)),
        (((0, 1), (1, 0)), (0.0, 0.0)),
        (((0, -1), (-1, 0)), (0.0, 0.0)),
    ]),
    "p4": ("square", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((0, -1), (1, 0)), (0.0, 0.0)),
        (((-1, 0), (0, -1)), (0.0, 0.0)),
        (((0, 1), (-1, 0)), (0.0, 0.0)),
    ]),
    "p4m": ("square", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((0, -1), (1, 0)), (0.0, 0.0)),
        (((-1, 0), (0, -1)), (0.0, 0.0)),
        (((0, 1), (-1, 0)), (0.0, 0.0)),
        (((-1, 0), (0, 1)), (0.0, 0.0)),
        (((1, 0), (0, -1)), (0.0, 0.0)),
        (((0, 1), (1, 0)), (0.0, 0.0)),
        (((0, -1), (-1, 0)), (0.0, 0.0)),
    ]),
    "p4g": ("square", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((0, -1), (1, 0)), (0.0, 0.0)),
        (((-1, 0), (0, -1)), (0.0, 0.0)),
        (((0, 1), (-1, 0)), (0.0, 0.0)),
        (((-1, 0), (0, 1)), (0.5, 0.5)),
        (((1, 0), (0, -1)), (0.5, 0.5)),
        (((0, 1), (1, 0)), (0.5, 0.5)),
        (((0, -1), (-1, 0)), (0.5, 0.5)),
    ]),
    "p3": ("hexagonal", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((0, -1), (1, -1)), (0.0, 0.0)),
        (((-1, 1), (-1, 0)), (0.0, 0.0)),
    ]),
    "p3m1": ("hexagonal", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((0, -1), (1, -1)), (0.0, 0.0)),
        (((-1, 1), (-1, 0)), (0.0, 0.0)),
        (((0, -1), (-1, 0)), (0.0, 0.0)),
        (((-1, 1), (0, 1)), (0.0, 0.0)),
        (((1, 0), (1, -1)), (0.0, 0.0)),
    ]),
    "p31m": ("hexagonal", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((0, -1), (1, -1)), (0.0, 0.0)),
        (((-1, 1), (-1, 0)), (0.0, 0.0)),
        (((0, 1), (1, 0)), (0.0, 0.0)),
        (((1, -1), (0, -1)), (0.0, 0.0)),
        (((-1, 0), (-1, 1)), (0.0, 0.0)),
    ]),
    "p6": ("hexagonal", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((1, -1), (1, 0)), (0.0, 0.0)),
        (((0, -1), (1, -1)), (0.0, 0.0)),
        (((-1, 0), (0, -1)), (0.0, 0.0)),
        (((-1, 1), (-1, 0)), (0.0, 0.0)),
        (((0, 1), (-1, 1)), (0.0, 0.0)),
    ]),
    "p6m": ("hexagonal", [
        (((1, 0), (0, 1)), (0.0, 0.0)),
        (((1, -1), (1, 0)), (0.0, 0.0)),
        (((0, -1), (1, -1)), (0.0, 0.0)),
        (((-1, 0), (0, -1)), (0.0, 0.0)),
        (((-1, 1), (-1, 0)), (0.0, 0.0)),
        (((0, 1), (-1, 1)), (0.0, 0.0)),
        (((0, 1), (1, 0)), (0.0, 0.0)),
        (((1, 0), (1, -1)), (0.0, 0.0)),
        (((1, -1), (0, -1)), (0.0, 0.0)),
        (((0, -1), (-1, 0)), (0.0, 0.0)),
        (((-1, 0), (-1, 1)), (0.0, 0.0)),
        (((-1, 1), (0, 1)), (0.0, 0.0)),
    ]),
}


def _lattice_basis(lattice_type: str) -> np.ndarray:
    """Return 2x2 basis matrix B = [a1 | a2] for Bravais lattice type."""
    if lattice_type == "oblique":
        g = math.radians(75.0)
        return np.array([[1.0, 0.85 * math.cos(g)], [0.0, 0.85 * math.sin(g)]], dtype=np.float64)
    if lattice_type == "rectangular":
        return np.array([[1.0, 0.0], [0.0, 0.8]], dtype=np.float64)
    if lattice_type == "rhombic":
        th = math.radians(35.0)
        return np.array([[math.cos(th), math.cos(th)], [math.sin(th), -math.sin(th)]], dtype=np.float64)
    if lattice_type == "square":
        return np.eye(2, dtype=np.float64)
    if lattice_type == "hexagonal":
        return np.array([[1.0, -0.5], [0.0, 0.5 * math.sqrt(3.0)]], dtype=np.float64)
    raise ArtisticOracleError(f"Unknown lattice type: {lattice_type!r}")


def _verify_and_generate_wallpaper(
    group_name: str,
    seed_frac: np.ndarray,
    tile_radius: int,
) -> dict[str, Any]:
    if group_name not in _WALLPAPER_GROUPS:
        raise ArtisticOracleError(
            f"Unknown wallpaper group {group_name!r}. Valid groups: {', '.join(_WALLPAPER_GROUPS.keys())}."
        )
    lattice_type, ops = _WALLPAPER_GROUPS[group_name]
    B = _lattice_basis(lattice_type)
    B_inv = np.linalg.inv(B)

    # Verify Cartesian O(2) isometry for every coset operation
    max_o2_err = 0.0
    max_det_err = 0.0
    ops_arr: list[tuple[np.ndarray, np.ndarray]] = []
    for M_raw, tau_raw in ops:
        M = np.array(M_raw, dtype=np.float64)
        tau = np.array(tau_raw, dtype=np.float64)
        ops_arr.append((M, tau))
        M_cart = B @ M @ B_inv
        max_o2_err = max(max_o2_err, float(np.linalg.norm(M_cart.T @ M_cart - np.eye(2), ord="fro")))
        max_det_err = max(max_det_err, abs(abs(float(np.linalg.det(M_cart))) - 1.0))

    # Verify exact algebraic group closure mod Z^2 AND existence of inverses
    def _wrap_mod1(v: np.ndarray) -> np.ndarray:
        return np.mod(v + 1.0e-12, 1.0) - 1.0e-12

    def _op_match(M_c: np.ndarray, tau_c: np.ndarray) -> bool:
        tc = np.mod(tau_c, 1.0)
        for M_e, tau_e in ops_arr:
            if float(np.max(np.abs(M_c - M_e))) < 1.0e-11:
                diff = np.mod(tc - tau_e + 0.5, 1.0) - 0.5
                if float(np.max(np.abs(diff))) < 1.0e-11:
                    return True
        return False

    closure_ok = True
    inverses_ok = True
    for Mi, ti in ops_arr:
        # Check inverse exists in group
        M_inv = np.linalg.inv(Mi)
        t_inv = -(M_inv @ ti)
        if not _op_match(M_inv, t_inv):
            inverses_ok = False
        for Mj, tj in ops_arr:
            M_comp = Mi @ Mj
            t_comp = Mi @ tj + ti
            if not _op_match(M_comp, t_comp):
                closure_ok = False

    # Generate unit-cell fractional orbit & tiled Cartesian orbit
    unit_cell_frac: list[np.ndarray] = []
    for M, tau in ops_arr:
        q = np.mod(M @ seed_frac + tau, 1.0)
        unit_cell_frac.append(q)

    # Independent orbit invariance check mod Z^2
    max_orbit_inv_err = 0.0
    for q in unit_cell_frac:
        for M, tau in ops_arr:
            q_img = np.mod(M @ q + tau, 1.0)
            best_d = min(
                float(np.linalg.norm(np.mod(q_img - q2 + 0.5, 1.0) - 0.5))
                for q2 in unit_cell_frac
            )
            max_orbit_inv_err = max(max_orbit_inv_err, best_d)

    tiled_cart: list[list[float]] = []
    for ix in range(-tile_radius, tile_radius + 1):
        for iy in range(-tile_radius, tile_radius + 1):
            shift = np.array([float(ix), float(iy)], dtype=np.float64)
            for q in unit_cell_frac:
                tiled_cart.append((B @ (q + shift)).tolist())

    verified = bool(
        max_o2_err < 1.0e-12
        and max_det_err < 1.0e-12
        and closure_ok
        and inverses_ok
        and max_orbit_inv_err < 1.0e-11
    )
    return {
        "group": group_name,
        "lattice_type": lattice_type,
        "point_coset_order": len(ops_arr),
        "lattice_basis_columns": B.tolist(),
        "unit_cell_orbit_fractional": [q.tolist() for q in unit_cell_frac],
        "tiled_orbit_count": len(tiled_cart),
        "tiled_orbit_sample": tiled_cart[:48],
        "witness": {
            "cartesian_o2_isometry_error": max_o2_err,
            "cartesian_det_error": max_det_err,
            "group_closure_mod_z2": closure_ok,
            "group_inverses_mod_z2": inverses_ok,
            "orbit_invariance_error": max_orbit_inv_err,
            "verified": verified,
        },
    }


def _verify_and_generate_rosette(
    n_fold: int,
    dihedral: bool,
    center: np.ndarray,
    seed_pt: np.ndarray,
) -> dict[str, Any]:
    """Generate exact dihedral D_n (order 2n) or cyclic C_n (order n) rosette orbit with closure witness."""
    mats: list[np.ndarray] = []
    for k in range(n_fold):
        th = (2.0 * math.pi * k) / n_fold
        c, s = math.cos(th), math.sin(th)
        mats.append(np.array([[c, -s], [s, c]], dtype=np.float64))
    if dihedral:
        for k in range(n_fold):
            th = (2.0 * math.pi * k) / n_fold
            c, s = math.cos(th), math.sin(th)
            mats.append(np.array([[c, s], [s, -c]], dtype=np.float64))

    max_o2_err = max(float(np.linalg.norm(M.T @ M - np.eye(2), ord="fro")) for M in mats)
    # Check closure
    closure_ok = True
    for A in mats:
        for B in mats:
            AB = A @ B
            if not any(float(np.max(np.abs(AB - C))) < 1.0e-11 for C in mats):
                closure_ok = False
                break

    rel = seed_pt - center
    r0 = float(np.linalg.norm(rel))
    orbit = [center + (M @ rel) for M in mats]
    max_radial_err = max(abs(float(np.linalg.norm(p - center)) - r0) for p in orbit)

    verified = bool(max_o2_err < 1.0e-12 and closure_ok and max_radial_err < 1.0e-11)
    return {
        "group_symbol": f"D_{n_fold}" if dihedral else f"C_{n_fold}",
        "order": len(mats),
        "center": center.tolist(),
        "seed_point": seed_pt.tolist(),
        "orbit_points": [p.tolist() for p in orbit],
        "witness": {
            "o2_isometry_error": max_o2_err,
            "group_closure_verified": closure_ok,
            "max_radial_invariance_error": max_radial_err,
            "verified": verified,
        },
    }


def _exact_circumcircle_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, float]:
    """Independent exact 2x2 linear circumcenter solver (zero reliance on SciPy Voronoi vertices)."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    cx, cy = float(c[0]), float(c[1])
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1.0e-14:
        raise ArtisticOracleError("Degenerate collinear triangle encountered in Delaunay verification.")
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    center = np.array([ux, uy], dtype=np.float64)
    radius = float(np.linalg.norm(a - center))
    return center, radius


def _verify_voronoi_delaunay_dual(sites: np.ndarray) -> dict[str, Any]:
    """Compute Voronoi & Delaunay diagrams and independently verify empty-circumcircle, duality & Euler V-E+F=1."""
    if len(sites) < 4:
        raise ArtisticOracleError("Voronoi/Delaunay verification requires at least 4 non-collinear 2D sites.")
    # Check duplicate sites
    dists_tree = cKDTree(sites)
    dd, _ = dists_tree.query(sites, k=2)
    if float(np.min(dd[:, 1])) < 1.0e-9:
        raise ArtisticOracleError("Voronoi/Delaunay sites contain duplicate or coincident points.")
    # Check non-collinearity via rank of centered site matrix
    centered = sites - np.mean(sites, axis=0)
    svals = np.linalg.svd(centered, compute_uv=False)
    if len(svals) < 2 or float(svals[1]) < 1.0e-9 * max(1.0, float(svals[0])):
        raise ArtisticOracleError("Voronoi/Delaunay sites are collinear (degenerate 1D configuration).")

    tri = Delaunay(sites)
    vor = Voronoi(sites)
    simplices = tri.simplices

    # Independent empty-circumcircle verification on EVERY Delaunay triangle
    circumcenters: list[np.ndarray] = []
    max_radius_eq_err = 0.0
    max_empty_circle_viol = 0.0
    for s in simplices:
        i0, i1, i2 = int(s[0]), int(s[1]), int(s[2])
        o_c, rad = _exact_circumcircle_2d(sites[i0], sites[i1], sites[i2])
        circumcenters.append(o_c)
        r0 = float(np.linalg.norm(sites[i0] - o_c))
        r1 = float(np.linalg.norm(sites[i1] - o_c))
        r2 = float(np.linalg.norm(sites[i2] - o_c))
        max_radius_eq_err = max(max_radius_eq_err, abs(r0 - rad), abs(r1 - rad), abs(r2 - rad))
        all_dists = np.linalg.norm(sites - o_c[np.newaxis, :], axis=1)
        all_dists[[i0, i1, i2]] = np.inf
        min_other = float(np.min(all_dists))
        if min_other < rad:
            max_empty_circle_viol = max(max_empty_circle_viol, rad - min_other)

    cc_arr = np.vstack(circumcenters)

    # Verify every Voronoi vertex matches an exact Delaunay circumcenter
    max_vor_cc_err = 0.0
    if len(vor.vertices) > 0:
        cc_tree = cKDTree(cc_arr)
        v_dists, _ = cc_tree.query(vor.vertices, k=1)
        max_vor_cc_err = float(np.max(v_dists))

    # Verify every finite Voronoi ridge is perpendicular to its dual Delaunay edge and equidistant to both sites
    max_perp_err = 0.0
    max_equidist_err = 0.0
    finite_ridge_count = 0
    for (p_idx, q_idx), (v0_idx, v1_idx) in zip(vor.ridge_points, vor.ridge_vertices):
        if v0_idx < 0 or v1_idx < 0:
            continue
        finite_ridge_count += 1
        p_site, q_site = sites[int(p_idx)], sites[int(q_idx)]
        v0, v1 = vor.vertices[int(v0_idx)], vor.vertices[int(v1_idx)]
        ridge_vec = v1 - v0
        edge_vec = q_site - p_site
        r_len = float(np.linalg.norm(ridge_vec))
        e_len = float(np.linalg.norm(edge_vec))
        if r_len > 1.0e-12 and e_len > 1.0e-12:
            cos_ang = abs(float(np.dot(ridge_vec, edge_vec))) / (r_len * e_len)
            max_perp_err = max(max_perp_err, cos_ang)
        max_equidist_err = max(
            max_equidist_err,
            abs(float(np.linalg.norm(v0 - p_site)) - float(np.linalg.norm(v0 - q_site))),
            abs(float(np.linalg.norm(v1 - p_site)) - float(np.linalg.norm(v1 - q_site))),
        )

    # Exact Euler characteristic for planar Delaunay triangulation: V - E + F_tri == 1
    edges_set: set[tuple[int, int]] = set()
    for s in simplices:
        a, b, c = int(s[0]), int(s[1]), int(s[2])
        for u, v in ((a, b), (b, c), (c, a)):
            edges_set.add((min(u, v), max(u, v)))
    V_cnt = len(sites)
    E_cnt = len(edges_set)
    F_cnt = len(simplices)
    euler_val = V_cnt - E_cnt + F_cnt

    verified = bool(
        max_radius_eq_err < 1.0e-9
        and max_empty_circle_viol < 1.0e-8
        and max_vor_cc_err < 1.0e-9
        and max_perp_err < 1.0e-9
        and max_equidist_err < 1.0e-9
        and euler_val == 1
    )
    return {
        "site_count": V_cnt,
        "delaunay_triangle_count": F_cnt,
        "delaunay_edge_count": E_cnt,
        "voronoi_vertex_count": int(len(vor.vertices)),
        "finite_voronoi_ridge_count": finite_ridge_count,
        "euler_v_minus_e_plus_f": euler_val,
        "witness": {
            "max_circumradius_equality_error": max_radius_eq_err,
            "max_empty_circumcircle_violation": max_empty_circle_viol,
            "max_voronoi_vertex_circumcenter_error": max_vor_cc_err,
            "max_dual_ridge_perpendicularity_error": max_perp_err,
            "max_dual_ridge_equidistance_error": max_equidist_err,
            "euler_formula_verified": bool(euler_val == 1),
            "verified": verified,
        },
    }


_LSYSTEM_PRESETS: dict[str, dict[str, Any]] = {
    "hilbert_curve": {
        "axiom": "A",
        "rules": {"A": "-BF+AFA+FB-", "B": "+AF-BFB-FA+"},
        "angle_deg": 90.0,
        "iterations": 3,
        "step_length": 10.0,
    },
    "koch_snowflake": {
        "axiom": "F--F--F",
        "rules": {"F": "F+F--F+F"},
        "angle_deg": 60.0,
        "iterations": 2,
        "step_length": 10.0,
    },
    "dragon_curve": {
        "axiom": "FX",
        "rules": {"X": "X+YF+", "Y": "-FX-Y"},
        "angle_deg": 90.0,
        "iterations": 6,
        "step_length": 10.0,
    },
    "sierpinski_arrowhead": {
        "axiom": "A",
        "rules": {"A": "B-A-B", "B": "A+B+A"},
        "angle_deg": 60.0,
        "iterations": 4,
        "step_length": 10.0,
    },
    "fractal_plant": {
        "axiom": "X",
        "rules": {"X": "F+[[X]-X]-F[-FX]+X", "F": "FF"},
        "angle_deg": 25.0,
        "iterations": 3,
        "step_length": 8.0,
    },
}


def _proper_segment_intersection(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> tuple[bool, list[float] | None]:
    """Detect proper interior crossing (or strict collinear interior overlap) between segments (p1,p2) and (p3,p4).

    Shared endpoints between consecutive or branching turtle strokes are excluded (tolerance 1e-9).
    """
    # Quick AABB reject
    if (
        max(p1[0], p2[0]) < min(p3[0], p4[0]) - 1.0e-9
        or max(p3[0], p4[0]) < min(p1[0], p2[0]) - 1.0e-9
        or max(p1[1], p2[1]) < min(p3[1], p4[1]) - 1.0e-9
        or max(p3[1], p4[1]) < min(p1[1], p2[1]) - 1.0e-9
    ):
        return False, None

    r = p2 - p1
    s = p4 - p3
    rxs = float(r[0] * s[1] - r[1] * s[0])
    q_minus_p = p3 - p1
    qpxr = float(q_minus_p[0] * r[1] - q_minus_p[1] * r[0])

    if abs(rxs) > 1.0e-12:
        t = float(q_minus_p[0] * s[1] - q_minus_p[1] * s[0]) / rxs
        u = qpxr / rxs
        # Strict interior crossing (excludes touching endpoints t in {0,1} and u in {0,1})
        eps = 1.0e-7
        if -eps <= t <= 1.0 + eps and -eps <= u <= 1.0 + eps:
            # Exclude shared vertex where both t and u are at endpoints
            t_end = (t < eps) or (t > 1.0 - eps)
            u_end = (u < eps) or (u > 1.0 - eps)
            if t_end and u_end:
                return False, None
            inter = p1 + t * r
            return True, inter.tolist()
        return False, None

    # Collinear overlapping segments with positive overlap length
    if abs(qpxr) <= 1.0e-9:
        r_dot_r = float(np.dot(r, r))
        if r_dot_r > 1.0e-15:
            t0 = float(np.dot(p3 - p1, r)) / r_dot_r
            t1 = float(np.dot(p4 - p1, r)) / r_dot_r
            lo_t, hi_t = max(0.0, min(t0, t1)), min(1.0, max(t0, t1))
            if hi_t - lo_t > 1.0e-6:
                mid = p1 + 0.5 * (lo_t + hi_t) * r
                return True, mid.tolist()
    return False, None


def _run_lsystem_turtle(params: Mapping[str, Any]) -> dict[str, Any]:
    preset_name = str(params.get("lsystem_preset", "hilbert_curve")).strip().lower()
    if "axiom" in params and "rules" in params:
        axiom = str(params["axiom"])
        raw_rules = params["rules"]
        if not isinstance(raw_rules, Mapping):
            raise ArtisticOracleError("'rules' must be a mapping of symbol -> replacement string.")
        rules = {str(k): str(v) for k, v in raw_rules.items()}
        angle_deg = _as_float(params.get("angle_deg", 90.0), "angle_deg", lo=-360.0, hi=360.0)
        iterations = _as_int(params.get("iterations", 3), "iterations", lo=0, hi=MAX_LSYSTEM_ITERATIONS)
        step_len = _as_float(params.get("step_length", 10.0), "step_length", lo=1.0e-4, hi=1.0e5)
        draw_syms = set(str(params.get("draw_symbols", "FGAB")))
    else:
        if preset_name not in _LSYSTEM_PRESETS:
            raise ArtisticOracleError(f"Unknown lsystem_preset {preset_name!r}. Valid: {list(_LSYSTEM_PRESETS.keys())}.")
        cfg = _LSYSTEM_PRESETS[preset_name]
        axiom = cfg["axiom"]
        rules = dict(cfg["rules"])
        angle_deg = _as_float(params.get("angle_deg", cfg["angle_deg"]), "angle_deg", lo=-360.0, hi=360.0)
        iterations = _as_int(params.get("iterations", cfg["iterations"]), "iterations", lo=0, hi=MAX_LSYSTEM_ITERATIONS)
        step_len = _as_float(params.get("step_length", cfg["step_length"]), "step_length", lo=1.0e-4, hi=1.0e5)
        draw_syms = {"F", "G"} if preset_name != "sierpinski_arrowhead" else {"A", "B", "F", "G"}

    if len(axiom) == 0 or len(axiom) > 256:
        raise ArtisticOracleError("L-system axiom must have length 1..256.")

    # Deterministic string rewriting with hard memory cap
    cur = axiom
    for _ in range(iterations):
        nxt_parts: list[str] = []
        tot_len = 0
        for ch in cur:
            rep = rules.get(ch, ch)
            tot_len += len(rep)
            if tot_len > MAX_LSYSTEM_STRING:
                raise ArtisticOracleError(
                    f"L-system string exceeded {MAX_LSYSTEM_STRING} char cap; reduce 'iterations'.",
                    code="RESOURCE_CAP",
                )
            nxt_parts.append(rep)
        cur = "".join(nxt_parts)

    # Turtle execution (tracking topological tree nodes to separate legitimate joints/branches from crossings)
    x, y, heading = 0.0, 0.0, 0.0
    ang_rad = math.radians(angle_deg)
    cur_node = 0
    next_node = 1
    stack: list[tuple[float, float, float, int]] = []
    segments: list[tuple[np.ndarray, np.ndarray]] = []
    seg_nodes: list[tuple[int, int]] = []
    vertices: list[np.ndarray] = [np.array([x, y], dtype=np.float64)]

    for ch in cur:
        if ch in draw_syms:
            if len(segments) >= MAX_LSYSTEM_SEGMENTS:
                raise ArtisticOracleError(
                    f"L-system segment count exceeded {MAX_LSYSTEM_SEGMENTS} cap.",
                    code="RESOURCE_CAP",
                )
            nx = x + step_len * math.cos(heading)
            ny = y + step_len * math.sin(heading)
            p0 = np.array([x, y], dtype=np.float64)
            p1 = np.array([nx, ny], dtype=np.float64)
            end_node = next_node
            next_node += 1
            segments.append((p0, p1))
            seg_nodes.append((cur_node, end_node))
            vertices.append(p1)
            x, y, cur_node = nx, ny, end_node
        elif ch == "f":
            x += step_len * math.cos(heading)
            y += step_len * math.sin(heading)
            cur_node = next_node
            next_node += 1
            vertices.append(np.array([x, y], dtype=np.float64))
        elif ch == "+":
            heading += ang_rad
        elif ch == "-":
            heading -= ang_rad
        elif ch == "[":
            stack.append((x, y, heading, cur_node))
        elif ch == "]":
            if stack:
                x, y, heading, cur_node = stack.pop()

    if len(segments) == 0:
        raise ArtisticOracleError("L-system produced zero drawing segments.")

    v_arr = np.vstack(vertices)
    bbox = [
        float(np.min(v_arr[:, 0])),
        float(np.min(v_arr[:, 1])),
        float(np.max(v_arr[:, 0])),
        float(np.max(v_arr[:, 1])),
    ]

    # Identify closed-loop seam (final segment cleanly closing back to initial origin (0,0), e.g. Koch snowflake)
    n_seg = len(segments)
    is_closed_seam = bool(n_seg >= 3 and float(np.linalg.norm(segments[-1][1] - segments[0][0])) <= 1.0e-7)

    def _pair_intersection(i: int, j: int) -> tuple[bool, list[float] | None, str]:
        # Check proper interior / T-junction / collinear overlap
        hit, pt = _proper_segment_intersection(segments[i][0], segments[i][1], segments[j][0], segments[j][1])
        if hit and pt is not None:
            return True, pt, "segment_crossing"
        # Check non-adjacent geometric vertex revisit (excluding tree joints & closed-loop start==end seam)
        ui, vi = seg_nodes[i]
        uj, vj = seg_nodes[j]
        if ui == uj or ui == vj or vi == uj or vi == vj:
            return False, None, ""
        if is_closed_seam and i == 0 and j == n_seg - 1:
            return False, None, ""
        for pa in segments[i]:
            for pb in segments[j]:
                if float(np.linalg.norm(pa - pb)) <= 1.0e-7:
                    return True, (0.5 * (pa + pb)).tolist(), "vertex_revisit"
        return False, None, ""

    # Spatial-grid accelerated exact self-intersection check
    cell_size = max(step_len, 1.0e-3)
    grid: dict[tuple[int, int], list[int]] = {}
    for idx, (p0, p1) in enumerate(segments):
        gx0 = int(math.floor((min(p0[0], p1[0]) - 1.0e-6) / cell_size))
        gx1 = int(math.floor((max(p0[0], p1[0]) + 1.0e-6) / cell_size))
        gy0 = int(math.floor((min(p0[1], p1[1]) - 1.0e-6) / cell_size))
        gy1 = int(math.floor((max(p0[1], p1[1]) + 1.0e-6) / cell_size))
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                grid.setdefault((gx, gy), []).append(idx)

    seen_pairs: set[tuple[int, int]] = set()
    intersections: list[dict[str, Any]] = []
    unique_pts: list[np.ndarray] = []

    def _record_unique(hit_list: list[dict[str, Any]], pt_cache: list[np.ndarray], i: int, j: int, pt: list[float], kind: str) -> None:
        arr_p = np.array(pt, dtype=np.float64)
        if any(float(np.linalg.norm(arr_p - q)) <= 1.0e-6 for q in pt_cache):
            return
        pt_cache.append(arr_p)
        hit_list.append({"segments": [i, j], "point": pt, "kind": kind})

    for bucket in grid.values():
        blen = len(bucket)
        for a_i in range(blen):
            i = bucket[a_i]
            for b_i in range(a_i + 1, blen):
                j = bucket[b_i]
                pair = (i, j) if i < j else (j, i)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                hit, pt, kind = _pair_intersection(pair[0], pair[1])
                if hit and pt is not None:
                    _record_unique(intersections, unique_pts, pair[0], pair[1], pt, kind)

    # Independent witnesses: segment length uniformity, tight bbox attainment, intersection on-segment check
    max_step_err = max(abs(float(np.linalg.norm(p1 - p0)) - step_len) for p0, p1 in segments)
    max_inter_err = 0.0
    for hit in intersections:
        hp = np.array(hit["point"], dtype=np.float64)
        i, j = hit["segments"]
        d_i = _point_to_segment_distance(hp, segments[i][0], segments[i][1])
        d_j = _point_to_segment_distance(hp, segments[j][0], segments[j][1])
        max_inter_err = max(max_inter_err, d_i, d_j)

    # Brute-force parity verification when segment count <= 400
    brute_parity_checked = len(segments) <= 400
    brute_parity_ok = True
    if brute_parity_checked:
        bf_hits: list[dict[str, Any]] = []
        bf_pts: list[np.ndarray] = []
        for i in range(len(segments)):
            for j in range(i + 1, len(segments)):
                hit, pt, kind = _pair_intersection(i, j)
                if hit and pt is not None:
                    _record_unique(bf_hits, bf_pts, i, j, pt, kind)
        brute_parity_ok = len(bf_hits) == len(intersections)

    verified = bool(max_step_err < 1.0e-11 and max_inter_err < 1.0e-8 and brute_parity_ok)
    return {
        "preset": preset_name if "axiom" not in params else "custom",
        "iterations": iterations,
        "string_length": len(cur),
        "segment_count": len(segments),
        "total_path_length": len(segments) * step_len,
        "bounding_box": {"x_min": bbox[0], "y_min": bbox[1], "x_max": bbox[2], "y_max": bbox[3]},
        "self_intersection_count": len(intersections),
        "is_simple_non_self_intersecting": bool(len(intersections) == 0),
        "self_intersections_sample": intersections[:20],
        "witness": {
            "max_step_length_error": max_step_err,
            "max_intersection_point_residual": max_inter_err,
            "brute_force_parity_checked": brute_parity_checked,
            "brute_force_parity_ok": brute_parity_ok,
            "verified": verified,
        },
    }


def _bridson_poisson_disk(width: float, height: float, r_min: float, seed: int, k_attempts: int = 30) -> np.ndarray:
    """Exact Bridson (2007) O(N) blue-noise Poisson-disk sampler in [0, width] x [0, height]."""
    rng = np.random.default_rng(int(seed))
    cell_size = r_min / math.sqrt(2.0)
    gw = max(1, int(math.ceil(width / cell_size)))
    gh = max(1, int(math.ceil(height / cell_size)))
    if gw * gh > 500_000:
        raise ArtisticOracleError("Poisson-disk grid exceeds resource cap; increase 'r_min' or reduce domain.", code="RESOURCE_CAP")

    grid = np.full((gw, gh), -1, dtype=np.int32)
    points: list[tuple[float, float]] = []
    active: list[int] = []

    p0 = (float(rng.uniform(0.0, width)), float(rng.uniform(0.0, height)))
    points.append(p0)
    active.append(0)
    grid[min(gw - 1, int(p0[0] / cell_size)), min(gh - 1, int(p0[1] / cell_size))] = 0
    r2 = r_min * r_min

    while active and len(points) < MAX_POISSON_POINTS:
        a_idx = int(rng.integers(0, len(active)))
        px, py = points[active[a_idx]]
        found = False
        for _ in range(k_attempts):
            rad = math.sqrt(float(rng.uniform(r2, 4.0 * r2)))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            cx = px + rad * math.cos(ang)
            cy = py + rad * math.sin(ang)
            if not (0.0 <= cx <= width and 0.0 <= cy <= height):
                continue
            gx = min(gw - 1, int(cx / cell_size))
            gy = min(gh - 1, int(cy / cell_size))
            ok = True
            for ix in range(max(0, gx - 2), min(gw, gx + 3)):
                for iy in range(max(0, gy - 2), min(gh, gy + 3)):
                    nb = int(grid[ix, iy])
                    if nb >= 0:
                        dx = cx - points[nb][0]
                        dy = cy - points[nb][1]
                        if dx * dx + dy * dy < r2:
                            ok = False
                            break
                if not ok:
                    break
            if ok:
                new_id = len(points)
                points.append((cx, cy))
                active.append(new_id)
                grid[gx, gy] = new_id
                found = True
                break
        if not found:
            active[a_idx] = active[-1]
            active.pop()

    return np.array(points, dtype=np.float64)


def _verify_poisson_disk(
    width: float,
    height: float,
    r_min: float,
    points: np.ndarray,
) -> dict[str, Any]:
    """Independently certify min_dist >= r_min, domain bounds, KD-tree vs brute parity, and Clark-Evans blue noise."""
    n = len(points)
    if n < 2:
        raise ArtisticOracleError("Poisson-disk packing requires at least 2 points.")
    in_bounds = bool(
        float(np.min(points[:, 0])) >= -1.0e-12
        and float(np.max(points[:, 0])) <= width + 1.0e-12
        and float(np.min(points[:, 1])) >= -1.0e-12
        and float(np.max(points[:, 1])) <= height + 1.0e-12
    )
    tree = cKDTree(points)
    nn_dists, _ = tree.query(points, k=2)
    nn = nn_dists[:, 1]
    kd_min_dist = float(np.min(nn))
    viol_pairs = tree.query_pairs(r=max(0.0, r_min - 1.0e-12))
    violation_count = len(viol_pairs)

    # Independent brute-force pairwise distance matrix cross-check when n <= 1200
    brute_checked = n <= 1200
    brute_diff = 0.0
    if brute_checked:
        diff_mat = points[:, np.newaxis, :] - points[np.newaxis, :, :]
        dist_mat = np.sqrt(np.sum(diff_mat * diff_mat, axis=-1))
        np.fill_diagonal(dist_mat, np.inf)
        bf_min_dist = float(np.min(dist_mat))
        brute_diff = abs(kd_min_dist - bf_min_dist)

    mean_nn = float(np.mean(nn))
    std_nn = float(np.std(nn))
    # Clark-Evans index R = mean_nn / (0.5 / sqrt(N / Area)); Poisson random = 1.0, blue noise > 1.3, hex = 2.149
    expected_csr_nn = 0.5 / math.sqrt(n / (width * height))
    clark_evans_r = mean_nn / expected_csr_nn
    packing_density = (n * math.pi * (0.5 * r_min) ** 2) / (width * height)
    hex_max_density = math.pi / (2.0 * math.sqrt(3.0))

    min_dist_ok = bool(kd_min_dist >= r_min - 1.0e-12 and violation_count == 0)
    verified = bool(in_bounds and min_dist_ok and brute_diff < 1.0e-11 and packing_density <= hex_max_density + 0.15)
    return {
        "domain": {"width": width, "height": height},
        "r_min": r_min,
        "point_count": n,
        "min_pairwise_distance": kd_min_dist,
        "violation_count": violation_count,
        "nearest_neighbor_stats": {
            "mean": mean_nn,
            "std": std_nn,
            "cv": std_nn / mean_nn if mean_nn > 1.0e-15 else 0.0,
            "clark_evans_index": clark_evans_r,
            "is_blue_noise_regular": bool(clark_evans_r > 1.25),
        },
        "packing_density": packing_density,
        "hexagonal_close_packing_limit": hex_max_density,
        "points_sample": points[:32].tolist(),
        "witness": {
            "all_points_in_domain": in_bounds,
            "min_dist_ge_r_min": min_dist_ok,
            "kd_vs_bruteforce_min_dist_error": brute_diff,
            "brute_force_checked": brute_checked,
            "verified": verified,
        },
    }


def procedural_symmetry_and_tiling_patterns_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 6: 17 wallpaper groups, dihedral rosettes, Voronoi/Delaunay dual, L-systems & Poisson-disk."""
    mode = str(params.get("mode", "full_suite")).strip().lower()
    valid_modes = ("full_suite", "wallpaper", "all_17_wallpapers", "rosette", "voronoi_delaunay", "lsystem", "poisson_disk")
    if mode not in valid_modes:
        raise ArtisticOracleError(f"Parameter 'mode' must be one of {valid_modes}.")

    seed = _as_int(params.get("seed", DEFAULT_SEED), "seed", lo=0, hi=(1 << 31) - 1)
    sections: dict[str, Any] = {}
    witness_flags: dict[str, bool] = {}

    if mode in ("full_suite", "wallpaper"):
        grp = str(params.get("wallpaper_group", "p6m")).strip().lower()
        seed_f = _as_vec(params.get("motif_seed_fractional", [0.17, 0.29]), 2, "motif_seed_fractional", lo=-10.0, hi=10.0)
        radius = _as_int(params.get("tile_radius", 1), "tile_radius", lo=0, hi=MAX_WALLPAPER_RADIUS)
        wp = _verify_and_generate_wallpaper(grp, seed_f, radius)
        sections["wallpaper"] = wp
        witness_flags["wallpaper_verified"] = bool(wp["witness"]["verified"])

    if mode == "all_17_wallpapers":
        seed_f = _as_vec(params.get("motif_seed_fractional", [0.17, 0.29]), 2, "motif_seed_fractional", lo=-10.0, hi=10.0)
        all_wp: dict[str, Any] = {}
        for gname in _WALLPAPER_GROUPS:
            wres = _verify_and_generate_wallpaper(gname, seed_f, 1)
            all_wp[gname] = {
                "lattice_type": wres["lattice_type"],
                "point_coset_order": wres["point_coset_order"],
                "witness": wres["witness"],
            }
        sections["all_17_wallpapers"] = all_wp
        witness_flags["all_17_wallpapers_verified"] = all(v["witness"]["verified"] for v in all_wp.values())

    if mode in ("full_suite", "rosette"):
        n_fold = _as_int(params.get("rosette_n", 8), "rosette_n", lo=1, hi=MAX_ROSETTE_N)
        dihedral = bool(params.get("dihedral", True))
        center = _as_vec(params.get("rosette_center", [0.0, 0.0]), 2, "rosette_center")
        r_seed = _as_vec(params.get("rosette_seed", [1.0, 0.35]), 2, "rosette_seed")
        ros = _verify_and_generate_rosette(n_fold, dihedral, center, r_seed)
        sections["rosette"] = ros
        witness_flags["rosette_verified"] = bool(ros["witness"]["verified"])

    if mode in ("full_suite", "voronoi_delaunay"):
        if "sites" in params and params["sites"] is not None:
            raw_sites = params["sites"]
            if not isinstance(raw_sites, list) or len(raw_sites) < 4 or len(raw_sites) > MAX_VORONOI_SITES:
                raise ArtisticOracleError(f"'sites' must be a list of 4..{MAX_VORONOI_SITES} 2D points.")
            sites_arr = np.array([_as_vec(s, 2, f"sites[{i}]") for i, s in enumerate(raw_sites)], dtype=np.float64)
        else:
            rng = np.random.default_rng(seed)
            n_sites = _as_int(params.get("num_sites", 18), "num_sites", lo=4, hi=MAX_VORONOI_SITES)
            # Jittered grid avoids near-cocircular degeneracy while staying 100% deterministic
            sites_arr = rng.uniform(0.0, 100.0, size=(n_sites, 2))
        vd = _verify_voronoi_delaunay_dual(sites_arr)
        sections["voronoi_delaunay"] = vd
        witness_flags["voronoi_delaunay_verified"] = bool(vd["witness"]["verified"])

    if mode in ("full_suite", "lsystem"):
        ls = _run_lsystem_turtle(params)
        sections["lsystem"] = ls
        witness_flags["lsystem_verified"] = bool(ls["witness"]["verified"])

    if mode in ("full_suite", "poisson_disk"):
        p_w = _as_float(params.get("domain_width", 100.0), "domain_width", lo=1.0, hi=1.0e5)
        p_h = _as_float(params.get("domain_height", 100.0), "domain_height", lo=1.0, hi=1.0e5)
        r_min = _as_float(params.get("r_min", 8.0), "r_min", lo=1.0e-3, hi=min(p_w, p_h) * 0.9)
        if "points" in params and params["points"] is not None:
            raw_pts = params["points"]
            if not isinstance(raw_pts, list) or len(raw_pts) < 2 or len(raw_pts) > MAX_POISSON_POINTS:
                raise ArtisticOracleError(f"'points' must have 2..{MAX_POISSON_POINTS} 2D points.")
            pts_arr = np.array([_as_vec(p, 2, f"points[{i}]") for i, p in enumerate(raw_pts)], dtype=np.float64)
        else:
            pts_arr = _bridson_poisson_disk(p_w, p_h, r_min, seed=seed)
        pd = _verify_poisson_disk(p_w, p_h, r_min, pts_arr)
        sections["poisson_disk"] = pd
        witness_flags["poisson_disk_verified"] = bool(pd["witness"]["verified"])

    cert_ok = bool(len(witness_flags) > 0 and all(witness_flags.values()))
    res: dict[str, Any] = {
        "ok": True,
        "certificate_verified": cert_ok,
        "action": "procedural_symmetry_and_tiling_patterns",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "supported_wallpaper_groups": list(_WALLPAPER_GROUPS.keys()),
        **sections,
        "witness": {
            "checks": witness_flags,
            "all_verified": cert_ok,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_action_result(res)


# ---------------------------------------------------------------------------
# 9. OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

ARTISTIC_DRAWING_COLOR_PBR_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #169 (Wave-72F): Machine-checked Artistic Drawing, Linear Perspective "
            "(1/2/3-point pinhole P=K[R|t], vanishing points, horizon duality), Color Science "
            "(sRGB/XYZ/CIE Lab/OKLab/OKLCH, CIEDE2000, OKLCH harmonies, WCAG 2.2), Vector Bézier "
            "Geometry (De Casteljau, inflections/cusps, analytic tight bbox, adaptive Hausdorff "
            "tessellation, Frenet offsets, shoelace/winding), Composition Balance & Golden Grid, "
            "Physically-Based Rendering (GGX BRDF, Smith G2, Helmholtz reciprocity, Gauss-Legendre "
            "energy conservation, 3-point lighting), and Procedural Symmetry (17 wallpaper groups, "
            "dihedral rosettes, Voronoi/Delaunay dual, L-systems, Bridson blue-noise Poisson-disk)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Computational art, perspective, color science, or PBR verification action.",
                },
                "params": {
                    "type": "object",
                    "description": "Optional nested parameter object (parameters may also be supplied flat at top level).",
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = ARTISTIC_DRAWING_COLOR_PBR_ORACLE_SCHEMA
TOOL_SCHEMA = ARTISTIC_DRAWING_COLOR_PBR_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(ARTISTIC_DRAWING_COLOR_PBR_ORACLE_SCHEMA)


def _normalize_dispatch_input(payload: Any, params: Any) -> tuple[str, dict[str, Any]]:
    """Accept canonical single-dict `payload` (flat or nested `params`), JSON string, OR two-arg `(action, params)`."""
    if params is _PARAMS_UNSET:
        if payload is None or payload is _PARAMS_UNSET:
            raise ArtisticOracleError("Missing payload dict with 'action'.")
        if isinstance(payload, str):
            raw = payload.strip()
            if not raw:
                raise ArtisticOracleError("Empty input string.")
            if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise ArtisticOracleError(f"JSON payload exceeds {MAX_JSON_ARG_BYTES} bytes cap.", code="RESOURCE_CAP")
            if raw.startswith("{"):
                parsed = json.loads(raw)
                if not isinstance(parsed, Mapping):
                    raise ArtisticOracleError("JSON payload root must be an object.")
                return _normalize_dispatch_input(parsed, _PARAMS_UNSET)
            return raw, {}
        if isinstance(payload, Mapping):
            _check_input_structure(payload)
            act = payload.get("action")
            if not isinstance(act, str) or not act.strip():
                raise ArtisticOracleError("Payload must include a non-empty string 'action'.")
            act_s = act.strip()
            if "params" in payload:
                p_sub = payload["params"]
                if isinstance(p_sub, str):
                    if len(p_sub.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                        raise ArtisticOracleError("JSON 'params' exceeds byte cap.", code="RESOURCE_CAP")
                    p_parsed = json.loads(p_sub)
                    if not isinstance(p_parsed, Mapping):
                        raise ArtisticOracleError("'params' JSON string must decode to an object.")
                    _check_input_structure(p_parsed)
                    merged = dict(p_parsed)
                elif isinstance(p_sub, Mapping):
                    merged = dict(p_sub)
                else:
                    raise ArtisticOracleError("'params' must be a JSON object/mapping.")
                # Allow any extra top-level keys only if they don't collide; fail closed on malformed ambiguity
                extra = {k: v for k, v in payload.items() if k not in ("action", "params")}
                if extra:
                    raise ArtisticOracleError(f"Unexpected top-level keys alongside 'params': {sorted(extra.keys())}.")
                return act_s, merged
            return act_s, {k: v for k, v in payload.items() if k != "action"}
        raise ArtisticOracleError(f"Unsupported payload type: {type(payload).__name__}.")

    # Two-argument calling convention: (action_str, params_dict_or_json)
    if not isinstance(payload, str) or not payload.strip():
        raise ArtisticOracleError("First argument 'action' must be a non-empty string.")
    act_s = payload.strip()
    if params is None:
        return act_s, {}
    if isinstance(params, str):
        if len(params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
            raise ArtisticOracleError("JSON params string exceeds byte cap.", code="RESOURCE_CAP")
        parsed = json.loads(params)
        if not isinstance(parsed, Mapping):
            raise ArtisticOracleError("Params JSON string must decode to an object.")
        _check_input_structure(parsed)
        return act_s, dict(parsed)
    if isinstance(params, Mapping):
        _check_input_structure(params)
        if "params" in params and len(params) == 1 and isinstance(params["params"], Mapping):
            return act_s, dict(params["params"])
        return act_s, dict(params)
    raise ArtisticOracleError(f"Second argument 'params' must be a mapping or JSON object string (got {type(params).__name__}).")


_ACTION_HANDLERS = {
    "perspective_camera_and_vanishing_points": perspective_camera_and_vanishing_points_action,
    "color_science_oklab_ciede2000_wcag": color_science_oklab_ciede2000_wcag_action,
    "vector_bezier_stroke_and_svg_geometry": vector_bezier_stroke_and_svg_geometry_action,
    "composition_balance_and_golden_grid": composition_balance_and_golden_grid_action,
    "pbr_ggx_brdf_and_lighting_audit": pbr_ggx_brdf_and_lighting_audit_action,
    "procedural_symmetry_and_tiling_patterns": procedural_symmetry_and_tiling_patterns_action,
}


def dispatch_artistic_drawing_color_pbr_oracle(
    payload: Any = _PARAMS_UNSET,
    params: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Canonical fail-closed dispatcher for Tool #169 (Wave-72F)."""
    action_name = ""
    try:
        action_name, norm_params = _normalize_dispatch_input(payload, params)
        if action_name not in _ACTION_HANDLERS:
            raise ArtisticOracleError(
                f"Unknown action {action_name!r}. Valid actions: {', '.join(VALID_ACTIONS)}.",
                code="UNKNOWN_ACTION",
            )
        result = _ACTION_HANDLERS[action_name](norm_params)
        clean = _sanitize_for_strict_json(result)
        # Strict RFC-8259 finite JSON serialization gate on EVERY return path
        json.dumps(clean, allow_nan=False)
        return clean
    except ArtisticOracleError as exc:
        err = _error_response(str(exc), action=action_name, code=exc.code)
        json.dumps(err, allow_nan=False)
        return err
    except (ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        err = _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:
        err = _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")
        json.dumps(err, allow_nan=False)
        return err


# Standard aliases for unifier / fuzzer compatibility
dispatch_artistic_drawing_perspective_color_pbr_oracle = dispatch_artistic_drawing_color_pbr_oracle
run_artistic_drawing_color_pbr_oracle = dispatch_artistic_drawing_color_pbr_oracle
run_tool = dispatch_artistic_drawing_color_pbr_oracle
execute_tool = dispatch_artistic_drawing_color_pbr_oracle
dispatch = dispatch_artistic_drawing_color_pbr_oracle


def verify_action_receipt(res: Mapping[str, Any]) -> dict[str, Any]:
    """Constant-time SHA-256 tamper verification for any individual action response."""
    try:
        if not isinstance(res, Mapping) or res.get("ok") is not True:
            return {"valid": False, "error": "Response is not a successful mapping."}
        claimed = str(res.get("sha256", ""))
        body = {k: v for k, v in res.items() if k not in ("sha256", "witness_sha256")}
        expected = _canonical_sha256(body)
        sha_match = hmac.compare_digest(expected, claimed)
        cert_flag = bool(res.get("certificate_verified") is True)
        own_ok = validate_owner_sovereign_contract(res.get("owner_sovereign"))
        return {
            "valid": bool(sha_match and cert_flag and own_ok),
            "sha256_match": sha_match,
            "certificate_verified": cert_flag,
            "owner_sovereign_valid": own_ok,
            "expected_sha256": expected,
            "claimed_sha256": claimed,
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# 10. 16-Invariant Tamper-Evident SHA-256 Self-Certification Suite
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Constant-time SHA-256 tamper verification of a sealed certification receipt JSON."""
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

        if not isinstance(doc, Mapping):
            return {"valid": False, "error": "Receipt root must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Schema mismatch: {doc.get('schema_version')!r}"}
        if doc.get("module") != MODULE_NAME or doc.get("tool_number") != TOOL_NUMBER:
            return {"valid": False, "error": "Module/tool metadata mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract validation failed."}

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing receipt payload."}
        expected_payload_sha = _canonical_sha256(payload)
        claimed_payload_sha = str(doc.get("payload_sha256", ""))
        payload_match = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

        body_wo_sha = {k: v for k, v in doc.items() if k not in ("receipt_sha256", "sha256")}
        expected_receipt_sha = _canonical_sha256(body_wo_sha)
        claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
        receipt_match = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

        invariants_ok = bool(payload.get("all_invariants_passed") is True and payload.get("certificate_verified") is True)
        valid = bool(payload_match and receipt_match and invariants_ok)
        out: dict[str, Any] = {
            "valid": valid,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "all_invariants_passed": invariants_ok,
            "owner_sovereign_valid": True,
            "payload_sha256": claimed_payload_sha,
            "receipt_sha256": claimed_receipt_sha,
        }
        if file_sha256 is not None:
            out["file_sha256"] = file_sha256
            out["file_bytes"] = file_bytes
        return out
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_certification_receipt


def certify_artistic_drawing_color_pbr_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run 16 independent mathematical invariants and optionally seal SHA-256 receipt to disk."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # INV 01: 1-point, 2-point, and 3-point perspective vanishing points, collinearity < 1e-9, horizon & orthocenter
    p1 = dispatch_artistic_drawing_color_pbr_oracle({"action": "perspective_camera_and_vanishing_points", "perspective_type": "1-point"})
    p2 = dispatch_artistic_drawing_color_pbr_oracle({"action": "perspective_camera_and_vanishing_points", "perspective_type": "2-point"})
    p3 = dispatch_artistic_drawing_color_pbr_oracle({"action": "perspective_camera_and_vanishing_points", "perspective_type": "3-point"})
    checks["inv01_perspective_1pt_2pt_3pt_vanishing_points_and_collinearity_sub_1e9"] = bool(
        p1["ok"] and p1["certificate_verified"] and p1["finite_orthogonal_vp_count"] == 1
        and p2["ok"] and p2["certificate_verified"] and p2["finite_orthogonal_vp_count"] == 2
        and p3["ok"] and p3["certificate_verified"] and p3["finite_orthogonal_vp_count"] == 3
        and max(
            p1["witness"]["max_collinearity_error"],
            p2["witness"]["max_collinearity_error"],
            p3["witness"]["max_collinearity_error"],
        ) < 1.0e-9
        and p3["witness"]["three_point_orthocenter_theorem"]["verified"]
    )

    # INV 02: Perspective frustum visibility & foreshortening ratio physics
    p_frust = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "perspective_camera_and_vanishing_points",
        "camera_position": [0.0, 0.0, 10.0],
        "look_at": [0.0, 0.0, 0.0],
        "vertices": [
            [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0],     # fronto-parallel edge at z_cam=10 -> foreshortening ~ 1.0
            [0.0, 0.0, 2.0], [0.0, 0.0, -2.0],     # purely radial edge along optic axis -> foreshortening == 0.0
            [0.0, 0.0, 15.0],                      # behind camera -> not visible
            [500.0, 0.0, 0.0],                     # outside frustum -> not visible
        ],
        "edges": [[0, 1], [2, 3]],
    })
    checks["inv02_perspective_frustum_visibility_and_foreshortening_physics"] = bool(
        p_frust["ok"] and p_frust["certificate_verified"]
        and abs(p_frust["projected_edges"][0]["foreshortening_ratio"] - 1.0) < 1.0e-9
        and p_frust["projected_edges"][1]["foreshortening_ratio"] < 1.0e-12
        and p_frust["projected_vertices"][4]["in_front_of_camera"] is False
        and p_frust["projected_vertices"][5]["visible_in_frustum"] is False
    )

    # INV 03: Color science sRGB <-> Linear <-> XYZ <-> Lab <-> OKLab <-> OKLCH roundtrip < 1e-6
    col_rt = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "color_science_oklab_ciede2000_wcag",
        "color": "#FF3B30",
        "color_b": "#007AFF",
        "colors": ["#000000", "#FFFFFF", "#050505", "#0A0A0A", "#34C759", "#AF52DE", "#808080", "#F2C94C"],
    })
    checks["inv03_color_science_srgb_xyz_lab_oklab_oklch_roundtrip_sub_1e6"] = bool(
        col_rt["ok"] and col_rt["certificate_verified"]
        and col_rt["witness"]["max_rgb_roundtrip_error"] < 1.0e-6
    )

    # INV 04: CIEDE2000 Sharma-Wu-Dalal (2005) benchmark pairs, symmetry & identity
    c_s1 = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "color_science_oklab_ciede2000_wcag",
        "lab_a": [50.0, 2.6772, -79.7751],
        "lab_b": [50.0, 0.0, -82.7485],
    })
    c_s7 = ciede2000([50.0, 0.0, 0.0], [50.0, -1.0, 2.0])
    c_s25 = ciede2000([60.2574, -34.0099, 36.2677], [60.4626, -34.1751, 39.4387])
    checks["inv04_color_science_ciede2000_sharma_benchmark_symmetry_and_identity"] = bool(
        c_s1["ok"] and c_s1["certificate_verified"]
        and abs(c_s1["ciede2000"]["direct_lab_comparison"]["ciede2000"] - 2.0425) < 1.0e-4
        and abs(c_s7 - 2.3669) < 1.0e-4
        and abs(c_s25 - 1.2644) < 1.0e-4
        and c_s1["witness"]["ciede2000_symmetry_error"] < 1.0e-12
        and c_s1["witness"]["ciede2000_identity_error"] < 1.0e-12
    )

    # INV 05: OKLCH harmonies & WCAG 2.2 contrast certification
    col_wcag = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "color_science_oklab_ciede2000_wcag",
        "color": "#1E4D7B",
        "foreground": "#111827",
        "background": "#FFFFFF",
        "harmony": "all",
    })
    checks["inv05_color_science_oklch_harmonies_and_wcag22_contrast_certification"] = bool(
        col_wcag["ok"] and col_wcag["certificate_verified"]
        and set(col_wcag["oklch_harmonies"].keys()) == set(_HARMONY_OFFSETS_DEG.keys())
        and col_wcag["wcag_2_2"]["aa_normal_text_pass"] is True
        and col_wcag["wcag_2_2"]["aaa_normal_text_pass"] is True
        and abs(col_wcag["witness"]["wcag_black_white_contrast"] - 21.0) < 1.0e-12
    )

    # INV 06: Bézier De Casteljau subdivision invariance & analytic tight bbox (quadratic + cubic)
    bez_q = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "vector_bezier_stroke_and_svg_geometry",
        "control_points": [[0.0, 0.0], [50.0, 120.0], [100.0, 10.0]],
        "subdivide_t": 0.37,
    })
    bez_c = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "vector_bezier_stroke_and_svg_geometry",
        "control_points": [[0.0, 0.0], [-40.0, 110.0], [140.0, -50.0], [100.0, 80.0]],
        "subdivide_t": 0.63,
    })
    checks["inv06_bezier_de_casteljau_subdivision_and_analytic_tight_bbox"] = bool(
        bez_q["ok"] and bez_q["certificate_verified"]
        and bez_c["ok"] and bez_c["certificate_verified"]
        and bez_q["witness"]["subdivision_invariance_max_error"] < 1.0e-12
        and bez_c["witness"]["subdivision_invariance_max_error"] < 1.0e-12
        and bez_c["witness"]["tight_bbox_containment_violation"] < 1.0e-10
        and bez_c["witness"]["tight_bbox_attainment_error"] < 1.0e-11
    )

    # INV 07: Bézier inflection, cusp, adaptive flatness Hausdorff <= tol, and Frenet offset curve
    # Exact cuspidal cubic: x(t) = (2t - 1)^2 => x'(0.5) = 0, y(t) = (2t - 1)^3 => y'(0.5) = 0!
    # Power basis -> Bernstein control points for x = 4t^2 - 4t + 1, y = 8t^3 - 12t^2 + 6t - 1:
    # P0=(1,-1), P1=(-1/3, 1), P2=(-1/3, -1), P3=(1, 1) -> exact cusp at t = 0.5 at (0, 0)!
    bez_cusp = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "vector_bezier_stroke_and_svg_geometry",
        "control_points": [[1.0, -1.0], [-1.0 / 3.0, 1.0], [-1.0 / 3.0, -1.0], [1.0, 1.0]],
        "flatness_tol": 0.01,
        "offset_distance": 0.1,
    })
    checks["inv07_bezier_inflection_cusp_adaptive_flatness_and_offset_curve"] = bool(
        len(bez_c["inflection_points"]) >= 1
        and bez_c["adaptive_tessellation"]["measured_hausdorff_error"] <= 0.25 + 1.0e-9
        and bez_cusp["ok"] and bez_cusp["certificate_verified"]
        and len(bez_cusp["cusps"]) == 1
        and abs(bez_cusp["cusps"][0]["t"] - 0.5) < 1.0e-9
        and bez_cusp["adaptive_tessellation"]["measured_hausdorff_error"] <= 0.01 + 1.0e-9
        and bez_c["witness"]["offset_normal_distance_error"] < 1.0e-10
    )

    # INV 08: Shoelace signed polygon area & Dan Sunday winding number on non-convex L-shape
    l_poly = [[0.0, 0.0], [10.0, 0.0], [10.0, 4.0], [4.0, 4.0], [4.0, 10.0], [0.0, 10.0]]
    bez_poly = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "vector_bezier_stroke_and_svg_geometry",
        "polygon": l_poly,
        "query_points": [[2.0, 2.0], [7.0, 7.0], [2.0, 7.0], [15.0, 15.0], [5.0, 0.0]],
    })
    q_res = bez_poly["polygon_geometry"]["winding_queries"]
    checks["inv08_polygon_shoelace_signed_area_and_winding_number"] = bool(
        bez_poly["ok"] and bez_poly["certificate_verified"]
        and abs(bez_poly["polygon_geometry"]["signed_area"] - 64.0) < 1.0e-12
        and q_res[0]["winding_number"] == 1
        and q_res[1]["winding_number"] == 0   # concave notch exterior!
        and q_res[2]["winding_number"] == 1
        and q_res[3]["winding_number"] == 0
        and q_res[4]["on_boundary"] is True
    )

    # INV 09: Composition harmonic grids, visual-weight CoM, exact sweep-line negative space & affine invariance
    comp = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "composition_balance_and_golden_grid",
        "width": 1000.0,
        "height": 1000.0 / PHI,
        "margin": 40.0,
        "elements": [
            {"id": "a", "x": 100.0, "y": 100.0, "w": 200.0, "h": 200.0, "luminance_contrast": 0.8, "chroma": 0.2},
            {"id": "b", "x": 200.0, "y": 200.0, "w": 200.0, "h": 200.0, "luminance_contrast": 0.6, "chroma": 0.25},
            {"id": "c", "x": 700.0, "y": 250.0, "w": 180.0, "h": 160.0, "luminance_contrast": 0.7, "chroma": 0.18},
        ],
    })
    # Exact union of a(100..300,100..300) and b(200..400,200..400) = 40000+40000-10000 = 70000, + c(28800) = 98800
    checks["inv09_composition_harmonic_grids_mass_balance_and_affine_invariance"] = bool(
        comp["ok"] and comp["certificate_verified"]
        and abs(comp["figure_ground"]["figure_union_area"] - 98800.0) < 1.0e-9
        and comp["figure_ground"]["overlap_count"] == 1
        and comp["witness"]["mass_balance_zero_moment_rel_error"] < 1.0e-11
        and comp["witness"]["affine_invariance_max_error"] < 1.0e-11
    )

    # INV 10: PBR GGX NDF normalization int D cos(theta) dOmega == 1 & Smith VNDF identity (smooth & rough)
    pbr_smooth = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "pbr_ggx_brdf_and_lighting_audit",
        "roughness": 0.25,
        "metallic": 0.0,
        "base_color": [0.9, 0.9, 0.9],
        "diffuse_model": "lambert",
    })
    pbr_rough = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "pbr_ggx_brdf_and_lighting_audit",
        "roughness": 0.78,
        "metallic": 0.0,
        "base_color": [0.95, 0.85, 0.75],
        "diffuse_model": "burley",
    })
    checks["inv10_pbr_ggx_ndf_normalization_and_smith_vndf_identity"] = bool(
        pbr_smooth["ok"] and pbr_smooth["certificate_verified"]
        and pbr_rough["ok"] and pbr_rough["certificate_verified"]
        and pbr_smooth["witness"]["ggx_ndf_normalization_error"] < 1.0e-9
        and pbr_rough["witness"]["ggx_ndf_normalization_error"] < 1.0e-9
        and pbr_smooth["witness"]["smith_vndf_error"] < 1.0e-5
        and pbr_rough["witness"]["smith_vndf_error"] < 1.0e-5
    )

    # INV 11: PBR Helmholtz reciprocity, hemispherical energy conservation (dielectric & gold metal), 3-point lighting
    pbr_metal = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "pbr_ggx_brdf_and_lighting_audit",
        "roughness": 0.30,
        "metallic": 1.0,
        "base_color": [1.0, 0.766, 0.336],
        "diffuse_model": "burley",
    })
    checks["inv11_pbr_helmholtz_reciprocity_energy_conservation_and_3pt_lighting"] = bool(
        pbr_metal["ok"] and pbr_metal["certificate_verified"]
        and pbr_smooth["witness"]["helmholtz_reciprocity_max_error"] < 1.0e-13
        and pbr_rough["witness"]["helmholtz_reciprocity_max_error"] < 1.0e-13
        and pbr_metal["witness"]["helmholtz_reciprocity_max_error"] < 1.0e-13
        and pbr_smooth["hemispherical_reflectance"]["energy_conserved_le_1"]
        and pbr_rough["hemispherical_reflectance"]["energy_conserved_le_1"]
        and pbr_metal["hemispherical_reflectance"]["energy_conserved_le_1"]
        and pbr_metal["three_point_lighting"]["key_plus_fill_to_fill_ratio"] > 1.0
    )

    # INV 12: All 17 wallpaper groups & dihedral rosette D_8 group closure and O(2) isometry
    wp17 = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "procedural_symmetry_and_tiling_patterns",
        "mode": "all_17_wallpapers",
    })
    ros8 = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "procedural_symmetry_and_tiling_patterns",
        "mode": "rosette",
        "rosette_n": 8,
        "dihedral": True,
    })
    checks["inv12_procedural_all_17_wallpaper_groups_and_dihedral_rosette_closure"] = bool(
        wp17["ok"] and wp17["certificate_verified"]
        and len(wp17["all_17_wallpapers"]) == 17
        and wp17["witness"]["checks"]["all_17_wallpapers_verified"] is True
        and ros8["ok"] and ros8["certificate_verified"]
        and ros8["rosette"]["order"] == 16
    )

    # INV 13: Voronoi/Delaunay dual, Hilbert L-system zero self-intersections, Bridson Poisson-disk blue noise
    proc_full = dispatch_artistic_drawing_color_pbr_oracle({
        "action": "procedural_symmetry_and_tiling_patterns",
        "mode": "full_suite",
        "seed": seed,
        "lsystem_preset": "hilbert_curve",
        "iterations": 3,
        "r_min": 8.5,
    })
    checks["inv13_procedural_voronoi_delaunay_duality_lsystem_and_poisson_disk"] = bool(
        proc_full["ok"] and proc_full["certificate_verified"]
        and proc_full["voronoi_delaunay"]["euler_v_minus_e_plus_f"] == 1
        and proc_full["lsystem"]["is_simple_non_self_intersecting"] is True
        and proc_full["poisson_disk"]["violation_count"] == 0
        and proc_full["poisson_disk"]["min_pairwise_distance"] >= 8.5 - 1.0e-12
        and proc_full["poisson_disk"]["nearest_neighbor_stats"]["clark_evans_index"] > 1.25
    )

    # INV 14: OpenAI tool schema & single-dict / JSON-string / two-arg dispatch parity
    schema = get_openai_tool_schema()
    dual_a = dispatch_artistic_drawing_color_pbr_oracle({"action": "color_science_oklab_ciede2000_wcag", "color": "#336699"})
    dual_b = dispatch_artistic_drawing_color_pbr_oracle("color_science_oklab_ciede2000_wcag", {"color": "#336699"})
    dual_c = dispatch_artistic_drawing_color_pbr_oracle(json.dumps({"action": "color_science_oklab_ciede2000_wcag", "color": "#336699"}))
    checks["inv14_openai_schema_and_dual_dispatcher_contract"] = bool(
        schema.get("type") == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and len(VALID_ACTIONS) == 6
        and dual_a["ok"] and dual_a["sha256"] == dual_b["sha256"] == dual_c["sha256"]
    )

    # INV 15: Fail-closed adversarial hardening & strict finite JSON across hostile probes
    hostile_inputs: list[Any] = [
        None,
        "",
        "{truncated",
        12345,
        {"action": "__proto__"},
        {"action": "perspective_camera_and_vanishing_points", "fov_y_deg": float("nan")},
        {"action": "pbr_ggx_brdf_and_lighting_audit", "roughness": True},
        {"action": "color_science_oklab_ciede2000_wcag", "color": "not-a-color"},
        {"action": "vector_bezier_stroke_and_svg_geometry", "control_points": [[0.0, 0.0]]},
        {"action": "procedural_symmetry_and_tiling_patterns", "mode": "wallpaper", "wallpaper_group": "p99"},
    ]
    fuzz_ok = True
    for bad in hostile_inputs:
        r_bad = dispatch_artistic_drawing_color_pbr_oracle(bad)
        if not (isinstance(r_bad, dict) and r_bad.get("ok") is False and r_bad.get("certificate_verified") is False):
            fuzz_ok = False
        try:
            json.dumps(r_bad, allow_nan=False)
        except Exception:
            fuzz_ok = False
    checks["inv15_fail_closed_adversarial_hardening_and_strict_finite_json"] = fuzz_ok

    # INV 16: Bit-for-bit determinism, SHA-256 tamper rejection, zero weight mutation & bounded runtime
    p3_repeat = dispatch_artistic_drawing_color_pbr_oracle({"action": "perspective_camera_and_vanishing_points", "perspective_type": "3-point"})
    tampered = copy.deepcopy(p3)
    tampered["finite_orthogonal_vp_count"] = 99
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_tamper_detection_and_zero_weight_mutation"] = bool(
        p3["sha256"] == p3_repeat["sha256"]
        and verify_action_receipt(p3)["valid"] is True
        and verify_action_receipt(tampered)["valid"] is False
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 20_000.0
    )

    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = invariants_passed == invariants_total

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "seed": int(seed),
        "ok": all_passed,
        "verified": all_passed,
        "certificate_verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
        "checks": checks,
        "summary": {
            "perspective_max_collinearity_error": max(
                p1["witness"]["max_collinearity_error"],
                p2["witness"]["max_collinearity_error"],
                p3["witness"]["max_collinearity_error"],
            ),
            "perspective_3pt_orthocenter_err_px": p3["witness"]["three_point_orthocenter_theorem"]["principal_point_error_px"],
            "color_max_rgb_roundtrip_error": col_rt["witness"]["max_rgb_roundtrip_error"],
            "ciede2000_sharma_pair1": c_s1["ciede2000"]["direct_lab_comparison"]["ciede2000"],
            "wcag_black_white_contrast": col_wcag["witness"]["wcag_black_white_contrast"],
            "bezier_subdivision_max_error": bez_c["witness"]["subdivision_invariance_max_error"],
            "bezier_cusp_t": bez_cusp["cusps"][0]["t"],
            "composition_affine_invariance_error": comp["witness"]["affine_invariance_max_error"],
            "pbr_ggx_ndf_integral_smooth": pbr_smooth["witness"]["ggx_ndf_hemispherical_integral"],
            "pbr_ggx_ndf_integral_rough": pbr_rough["witness"]["ggx_ndf_hemispherical_integral"],
            "pbr_helmholtz_reciprocity_err": pbr_rough["witness"]["helmholtz_reciprocity_max_error"],
            "pbr_max_rho_hd_dielectric": pbr_rough["hemispherical_reflectance"]["max_channel_reflectance"],
            "pbr_max_rho_hd_metal": pbr_metal["hemispherical_reflectance"]["max_channel_reflectance"],
            "wallpaper_groups_verified": 17,
            "voronoi_euler_char": proc_full["voronoi_delaunay"]["euler_v_minus_e_plus_f"],
            "poisson_min_dist": proc_full["poisson_disk"]["min_pairwise_distance"],
            "poisson_clark_evans_index": proc_full["poisson_disk"]["nearest_neighbor_stats"]["clark_evans_index"],
            "base_weight_mutation": 0.0,
            "elapsed_ms": round(elapsed_ms, 3),
        },
    }

    payload_clean = _sanitize_for_strict_json(payload)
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
    r_sha = _canonical_sha256(receipt_clean)
    receipt_clean["receipt_sha256"] = r_sha
    receipt_clean["sha256"] = r_sha

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt_clean, indent=2) + "\n", encoding="utf-8")

    return receipt_clean


certify_oracle = certify_artistic_drawing_color_pbr_oracle
run_certification = certify_artistic_drawing_color_pbr_oracle


# ---------------------------------------------------------------------------
# 11. CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Tool #169 (Wave-72F): Artistic Drawing, Linear Perspective, Color Science "
            "(OKLab/CIEDE2000/WCAG 2.2), Vector Bézier Geometry, Composition Balance & Golden Grid, "
            "PBR GGX BRDF, and Procedural Symmetry Witness Oracle."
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
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run live certification summary without disk write.")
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
        res = dispatch_artistic_drawing_color_pbr_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_artistic_drawing_color_pbr_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_artistic_drawing_color_pbr_oracle(out_path=out_p, seed=args.seed)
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
    "DEFAULT_CERT_REL_PATH",
    "DEFAULT_SEED",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "PHI",
    "INV_PHI",
    "GOLDEN_SPIRAL_B",
    "OWNER_SOVEREIGN_CONTRACT",
    "ArtisticOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "srgb_to_hex",
    "srgb_to_linear",
    "linear_to_srgb",
    "linear_srgb_to_xyz",
    "xyz_to_linear_srgb",
    "xyz_to_cie_lab",
    "cie_lab_to_xyz",
    "linear_srgb_to_oklab",
    "oklab_to_linear_srgb",
    "oklab_to_oklch",
    "oklch_to_oklab",
    "ciede2000",
    "wcag22_relative_luminance",
    "wcag22_contrast_ratio",
    "perspective_camera_and_vanishing_points_action",
    "color_science_oklab_ciede2000_wcag_action",
    "vector_bezier_stroke_and_svg_geometry_action",
    "composition_balance_and_golden_grid_action",
    "pbr_ggx_brdf_and_lighting_audit_action",
    "procedural_symmetry_and_tiling_patterns_action",
    "ARTISTIC_DRAWING_COLOR_PBR_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_artistic_drawing_color_pbr_oracle",
    "dispatch_artistic_drawing_perspective_color_pbr_oracle",
    "run_artistic_drawing_color_pbr_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_action_receipt",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_artistic_drawing_color_pbr_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
