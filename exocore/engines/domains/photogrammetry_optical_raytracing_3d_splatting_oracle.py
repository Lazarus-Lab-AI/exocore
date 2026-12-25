#!/usr/bin/env python3
"""Wave-81 — Tool #200: Photogrammetry, Multi-View Geometry, Optical Raytracing,
Radiometry, Colorimetry & 3D Gaussian Splatting Machine-Checked Witness Oracle
(`photogrammetry_optical_raytracing_3d_splatting_oracle.py`).

Pure Python 3.13 Stdlib + NumPy ONLY (ZERO eval/exec/compile/__import__/
pickle/marshal/yaml/subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, constant-time
`hmac.compare_digest` SHA-256 certificates, Owner-Sovereign
`base_weight_mutation == 0.0`, and 0 DeepAudit findings).

Eight Deep Deterministic 3D Vision, Optics, Radiometry & Splatting Subsystems
with Independent Machine-Checked Geometry/Physics Witness Certificates:
  1. `epipolar_and_triangulation`:
     - Normalized 8-point Fundamental matrix F (Hartley isotropic normalization +
       rank-2 SVD projection verifying x'^T F x ~= 0, Sampson & symmetric epipolar
       residuals, left/right epipoles).
     - Essential matrix E = K'^T F K projected onto the Essential manifold
       (verifying Demazure cubic E E^T E - 0.5 tr(E E^T) E == 0) with exact 4-pose
       SVD decomposition and cheirality disambiguation (positive depth in both views).
     - Linear DLT + exact closest-ray midpoint + nonlinear Gauss-Newton/LM 3D
       triangulation with analytical projection Jacobians & sub-pixel RMSE witness.
     - Stereo disparity-to-depth Z = f*B/d and first-order depth uncertainty sigma_Z.

  2. `pnp_and_homography_calibration`:
     - Normalized DLT 2D homography H + nonlinear Levenberg-Marquardt transfer-error
       refinement with condition number & per-point residuals.
     - Zhang planar camera calibration from >= 3 planar homographies (solving V b = 0
       for the image of the absolute conic B = K^{-T} K^{-1}, extracting intrinsics K
       and per-view SO(3) extrinsics + optional joint LM refinement).
     - Brown-Conrady radial (k1, k2, k3) & tangential (p1, p2) lens distortion forward
       model and exact 2D Newton-Raphson undistortion using analytical distortion
       Jacobians (round-trip residual < 1e-12).
     - PnP camera pose estimation (normalized 3D-2D DLT / planar homography init +
       manifold Gauss-Newton/LM refinement on SO(3) x R^3 via Rodrigues exponential
       map) verifying R^T R = I, det(R) = +1, cheirality, and FD Jacobian parity.

  3. `gaussian_splatting_3dgs`:
     - Exact Zwicker EWA / Kerbl et al. 3D Gaussian Splatting forward & alpha-compositing
       engine: quaternion-to-R + scale S covariance Sigma = R S S^T R^T, exact
       perspective Jacobian J, 2D projected covariance Sigma' = J W Sigma W^T J^T + eps*I,
       conic inverse, eigenvalues & 3-sigma bounding radius.
     - Degree-0/1/2 real Spherical Harmonics RGB evaluation along viewing direction.
     - Front-to-back transmittance T_i = prod_{j<i}(1 - alpha_j) alpha-blending with
       exact analytical gradients dC/dalpha_i, dC/dc_i, dL/do_i, dL/dmu'_i verified
       against central finite differences to < 1e-7.

  4. `optical_raytracing_abcd_and_snell`:
     - Paraxial ABCD ray-transfer matrix cascade (free space, thin lens, thick lens,
       curved mirror, flat/spherical dielectric interfaces, radial GRIN lens) verifying
       unimodularity det(M) = n_in / n_out, effective focal length, principal planes,
       f-number, hyperfocal distance & depth of field.
     - Exact 3D vector Snell refraction + specular reflection + Fresnel TE/TM (s/p)
       reflectance/transmittance verifying R_s + T_s = 1, R_p + T_p = 1, exact
       Brewster angle R_p(theta_B) = 0, and Total Internal Reflection (TIR) critical angle.

  5. `seidel_aberrations_and_psf`:
     - Diffraction-limited Airy disk radius (exact j_{1,1}/pi * lambda * N), Rayleigh
       & Sparrow limits, Abbe diffraction limit, high-precision Bessel J_0/J_1 Airy PSF
       & encircled energy, and circular-aperture incoherent MTF(u).
     - Orthonormal Zernike polynomial wavefront analysis (up to radial order 4 covering
       Seidel defocus, astigmatism, coma & spherical aberration), Parseval vs pupil-grid
       RMS WFE parity, Maréchal Strehl approximation vs exact coherent pupil-integral Strehl.
     - Chromatic aberration Abbe V-number achromatic doublet solver verifying exact
       power sum and primary axial color cancellation (f_F == f_C).

  6. `pbr_brdf_and_radiometry`:
     - Cook-Torrance microfacet PBR BRDF (GGX/Trowbridge-Reitz NDF D, Smith-GGX
       height-correlated/separable geometry G, Schlick Fresnel F, energy-conserving
       diffuse) verifying exact Helmholtz reciprocity, GGX NDF normalization, and
       hemispherical directional reflectance energy conservation (rho_hd <= 1).
     - Radiometric solid angle, inverse-square irradiance, Lambertian pi*L exitance,
       normalized Phong BRDF, CMOS/CCD photon-to-electron SNR, quantum efficiency,
       dynamic range (dB & stops), and EV100 exposure triangle invariance.

  7. `drone_photogrammetry_gsd_and_bundle`:
     - Aerial photogrammetry GSD, ground footprint, forward/side overlap airbase &
       flight-line spacing, base-to-height (B/H) ratio, horizontal & vertical accuracy
       (sigma_XY, sigma_Z), and survey grid photo count.
     - Sparse Schur-complement Levenberg-Marquardt Bundle Adjustment jointly optimizing
       camera poses on SO(3) x R^3 and 3D landmarks with exact gauge fixing, analytical
       camera/point Jacobians, monotonic cost reduction, and before/after RMSE certificate.

  8. `colorimetry_and_tonemapping`:
     - Exact CIE 1931 XYZ <-> Linear RGB <-> sRGB (D65) <-> CIELAB (L*a*b*) round-trip
       conversions plus exact Sharma-Wu-Dalal CIEDE2000 Delta-E_00 perceptual difference.
     - Planckian blackbody spectrum integrated against the CIE 1931 2-deg observer,
       McCamy CCT & exact CIE 1960 UCS (u, v) Planckian-locus CCT + signed Duv solver.
     - ACES Filmic (Narkowicz rational) & Reinhard (simple & extended white-point)
       tone-mapping curves with strict monotonicity derivative & analytical inverse proofs.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "photogrammetry_optical_raytracing_3d_splatting_oracle"`
  - `TOOL_NUMBER = 200`, `WAVE_TAG = "Wave-81"`
  - `dispatch(...)` / `dispatch_photogrammetry_optical_raytracing_3d_splatting_oracle(...)`
  - `run_self_certification(out_path=...)`
  - `verify_oracle_response_certificate(response)` & `verify_certification_receipt(path)`
  - CLI (`--self-cert`, `--out-json` / `--out`, `--verify-receipt`, `--dispatch`,
         `--action`, `--params`, `--schema`, `--demo`)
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
# 1. Module Metadata, Contracts, Physical Constants & Security Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "photogrammetry_optical_raytracing_3d_splatting_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-81"
TOOL_NUMBER = 200
SCHEMA_VERSION = "exocore.photogrammetry_optical_raytracing_3d_splatting_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.photogrammetry_optical_raytracing_3d_splatting_oracle_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "photogrammetry_optical_raytracing_3d_splatting_oracle_cert.json"
DEFAULT_SEED = 202681200

VALID_ACTIONS: tuple[str, ...] = (
    "epipolar_and_triangulation",
    "pnp_and_homography_calibration",
    "gaussian_splatting_3dgs",
    "optical_raytracing_abcd_and_snell",
    "seidel_aberrations_and_psf",
    "pbr_brdf_and_radiometry",
    "drone_photogrammetry_gsd_and_bundle",
    "colorimetry_and_tonemapping",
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
    "pure_stdlib_numpy_only": True,
}

# Physical & optical constants (SI, CODATA 2018 exact)
PLANCK_H_J_S = 6.62607015e-34
SPEED_OF_LIGHT_M_S = 299792458.0
BOLTZMANN_K_J_K = 1.380649e-23
AIRY_FIRST_ZERO_X = 3.8317059702075125  # First positive root of J_1(x)
AIRY_FACTOR = AIRY_FIRST_ZERO_X / math.pi  # 1.2196698912665045

# Real Spherical Harmonics normalization constants (Kerbl et al. / Sloan)
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)

# Standard CIE D65 reference white (CIE 1931 2-deg observer, Y_n = 1.0)
CIE_D65_WHITE_XYZ = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

# Exact Rec.709 / sRGB primaries -> linear RGB to CIE XYZ (derived analytically from
# primaries R(0.64,0.33), G(0.30,0.60), B(0.15,0.06) and D65 whitepoint above so
# M_RGB_TO_XYZ @ [1,1,1] == CIE_D65_WHITE_XYZ to machine precision)
def _build_srgb_xyz_matrices() -> tuple[np.ndarray, np.ndarray]:
    prim = np.array(
        [
            [0.64, 0.30, 0.15],
            [0.33, 0.60, 0.06],
            [0.03, 0.10, 0.79],
        ],
        dtype=np.float64,
    )
    scales = np.linalg.solve(prim, CIE_D65_WHITE_XYZ)
    m_fwd = prim * scales[np.newaxis, :]
    m_inv = np.linalg.inv(m_fwd)
    return m_fwd, m_inv


SRGB_TO_XYZ_MAT, XYZ_TO_SRGB_MAT = _build_srgb_xyz_matrices()

# CIE 1931 2-degree standard observer color matching functions (380..780 nm, 10 nm steps)
_CIE1931_WAVELENGTHS_NM = np.arange(380.0, 781.0, 10.0, dtype=np.float64)
_CIE1931_X_BAR = np.array(
    [
        0.001368, 0.004243, 0.014310, 0.043510, 0.134380, 0.283900, 0.348280, 0.336200,
        0.290800, 0.195360, 0.095640, 0.032010, 0.004900, 0.009300, 0.063270, 0.165500,
        0.290400, 0.433450, 0.594500, 0.762100, 0.916300, 1.026300, 1.062200, 1.002600,
        0.854450, 0.642400, 0.447900, 0.283500, 0.164900, 0.087400, 0.046770, 0.022700,
        0.011359, 0.005790, 0.002899, 0.001440, 0.000690, 0.000332, 0.000166, 0.000083,
        0.000042,
    ],
    dtype=np.float64,
)
_CIE1931_Y_BAR = np.array(
    [
        0.000039, 0.000120, 0.000396, 0.001210, 0.004000, 0.011600, 0.023000, 0.038000,
        0.060000, 0.090980, 0.139020, 0.208020, 0.323000, 0.503000, 0.710000, 0.862000,
        0.954000, 0.994950, 0.995000, 0.952000, 0.870000, 0.757000, 0.631000, 0.503000,
        0.381000, 0.265000, 0.175000, 0.107000, 0.061000, 0.032000, 0.017000, 0.008210,
        0.004102, 0.002091, 0.001047, 0.000520, 0.000249, 0.000120, 0.000060, 0.000030,
        0.000015,
    ],
    dtype=np.float64,
)
_CIE1931_Z_BAR = np.array(
    [
        0.006450, 0.020050, 0.067850, 0.207400, 0.645600, 1.385600, 1.747060, 1.772110,
        1.669200, 1.287640, 0.812950, 0.465180, 0.272000, 0.158200, 0.078250, 0.042160,
        0.020300, 0.008750, 0.003900, 0.002100, 0.001650, 0.001100, 0.000800, 0.000340,
        0.000190, 0.000050, 0.000020, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
        0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
        0.000000,
    ],
    dtype=np.float64,
)

# Strict resource & input caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_CORRESPONDENCES = 500
MAX_GAUSSIANS = 200
MAX_QUERY_PIXELS = 256
MAX_ABCD_ELEMENTS = 128
MAX_BA_CAMERAS = 30
MAX_BA_POINTS = 250
MAX_BA_OBSERVATIONS = 2_000
MAX_COLORS = 128

_UNSET = object()


class PhotogrammetryOracleError(ValueError):
    """Structured fail-closed validation or geometry/optics computation error."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for k, v in OWNER_SOVEREIGN_CONTRACT.items():
        if contract.get(k) != v or type(contract.get(k)) is not type(v):
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict JSON, SHA-256 Sealing, Path Guards & Input Validators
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
            raise PhotogrammetryOracleError(
                f"Non-finite floating value ({fv!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise PhotogrammetryOracleError(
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
            raise PhotogrammetryOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise PhotogrammetryOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > (1 << 100):
                raise PhotogrammetryOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise PhotogrammetryOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise PhotogrammetryOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise PhotogrammetryOracleError("Mapping keys must be strings.", code="INVALID_KEY_TYPE")
                if len(k) > MAX_STRING_LEN:
                    raise PhotogrammetryOracleError("Mapping key exceeds maximum length.", code="STRING_TOO_LONG")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise PhotogrammetryOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _decode_json_object_str(raw: str, name: str) -> dict[str, Any]:
    if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
        raise PhotogrammetryOracleError(
            f"JSON string '{name}' exceeds {MAX_JSON_ARG_BYTES} bytes.",
            code="PAYLOAD_TOO_LARGE",
        )

    def _reject_constant(token: str) -> Any:
        raise PhotogrammetryOracleError(
            f"Non-finite JSON constant {token!r} rejected in '{name}'.",
            code="NON_FINITE_INPUT",
        )

    obj = json.loads(raw, parse_constant=_reject_constant)
    if not isinstance(obj, dict):
        raise PhotogrammetryOracleError(
            f"JSON string '{name}' must decode to a JSON object.",
            code="INVALID_PAYLOAD",
        )
    return obj


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise PhotogrammetryOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strictly_gt: float | None = None,
    strictly_lt: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise PhotogrammetryOracleError(
            f"Parameter '{name}' must be a finite number, got {type(val).__name__}.",
            code="INVALID_TYPE",
        )
    fv = float(val)
    if not math.isfinite(fv):
        raise PhotogrammetryOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise PhotogrammetryOracleError(f"Parameter '{name}'={fv} must be >= {lo}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise PhotogrammetryOracleError(f"Parameter '{name}'={fv} must be <= {hi}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and fv <= strictly_gt:
        raise PhotogrammetryOracleError(f"Parameter '{name}'={fv} must be > {strictly_gt}.", code="OUT_OF_RANGE")
    if strictly_lt is not None and fv >= strictly_lt:
        raise PhotogrammetryOracleError(f"Parameter '{name}'={fv} must be < {strictly_lt}.", code="OUT_OF_RANGE")
    return 0.0 if fv == 0.0 else fv


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise PhotogrammetryOracleError(
            f"Parameter '{name}' must be an integer, got {type(val).__name__}.",
            code="INVALID_TYPE",
        )
    if lo is not None and val < lo:
        raise PhotogrammetryOracleError(f"Parameter '{name}'={val} must be >= {lo}.", code="OUT_OF_RANGE")
    if hi is not None and val > hi:
        raise PhotogrammetryOracleError(f"Parameter '{name}'={val} must be <= {hi}.", code="OUT_OF_RANGE")
    return int(val)


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise PhotogrammetryOracleError(
            f"Parameter '{name}' must be a boolean, got {type(val).__name__}.",
            code="INVALID_TYPE",
        )
    return val


def _assert_strict_str(
    val: Any,
    name: str,
    *,
    choices: Sequence[str] | None = None,
    lower: bool = False,
) -> str:
    if not isinstance(val, str) or not val.strip():
        raise PhotogrammetryOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    if choices is not None and s not in choices:
        raise PhotogrammetryOracleError(
            f"Parameter '{name}'={s!r} not in allowed choices {list(choices)}.",
            code="INVALID_CHOICE",
        )
    return s


def _assert_float_vector(
    val: Any,
    name: str,
    *,
    length: int | None = None,
    min_len: int | None = None,
    max_len: int | None = None,
    lo: float | None = None,
    hi: float | None = None,
    strictly_gt: float | None = None,
) -> list[float]:
    if not isinstance(val, (list, tuple)):
        raise PhotogrammetryOracleError(f"Parameter '{name}' must be a list of numbers.", code="INVALID_TYPE")
    if length is not None and len(val) != length:
        raise PhotogrammetryOracleError(
            f"Parameter '{name}' must have length {length}, got {len(val)}.",
            code="INVALID_SHAPE",
        )
    if min_len is not None and len(val) < min_len:
        raise PhotogrammetryOracleError(
            f"Parameter '{name}' must have length >= {min_len}, got {len(val)}.",
            code="INVALID_SHAPE",
        )
    if max_len is not None and len(val) > max_len:
        raise PhotogrammetryOracleError(
            f"Parameter '{name}' must have length <= {max_len}, got {len(val)}.",
            code="INVALID_SHAPE",
        )
    return [
        _assert_strict_float(v, f"{name}[{i}]", lo=lo, hi=hi, strictly_gt=strictly_gt)
        for i, v in enumerate(val)
    ]


def _assert_float_matrix(
    val: Any,
    name: str,
    rows: int | None = None,
    cols: int | None = None,
    *,
    min_rows: int | None = None,
    max_rows: int | None = None,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) == 0:
        raise PhotogrammetryOracleError(f"Parameter '{name}' must be a non-empty 2D list.", code="INVALID_SHAPE")
    if rows is not None and len(val) != rows:
        raise PhotogrammetryOracleError(
            f"Parameter '{name}' must have {rows} rows, got {len(val)}.",
            code="INVALID_SHAPE",
        )
    if min_rows is not None and len(val) < min_rows:
        raise PhotogrammetryOracleError(
            f"Parameter '{name}' must have >= {min_rows} rows, got {len(val)}.",
            code="INVALID_SHAPE",
        )
    if max_rows is not None and len(val) > max_rows:
        raise PhotogrammetryOracleError(
            f"Parameter '{name}' must have <= {max_rows} rows, got {len(val)}.",
            code="INVALID_SHAPE",
        )
    parsed: list[list[float]] = []
    expected_cols = cols
    for r_idx, row in enumerate(val):
        rv = _assert_float_vector(row, f"{name}[{r_idx}]", length=expected_cols)
        if expected_cols is None:
            expected_cols = len(rv)
            if expected_cols == 0:
                raise PhotogrammetryOracleError(f"Parameter '{name}' rows cannot be empty.", code="INVALID_SHAPE")
        parsed.append(rv)
    return np.array(parsed, dtype=np.float64)


def _assert_intrinsics_matrix(val: Any, name: str) -> np.ndarray:
    K = _assert_float_matrix(val, name, 3, 3)
    if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
        raise PhotogrammetryOracleError(f"Intrinsics '{name}' focal lengths fx, fy must be > 0.", code="INVALID_INTRINSICS")
    if abs(K[1, 0]) > 1.0e-9 or abs(K[2, 0]) > 1.0e-9 or abs(K[2, 1]) > 1.0e-9 or abs(K[2, 2] - 1.0) > 1.0e-9:
        raise PhotogrammetryOracleError(
            f"Intrinsics '{name}' must be upper-triangular with bottom row [0, 0, 1].",
            code="INVALID_INTRINSICS",
        )
    return K


def _assert_rotation_matrix(val: Any, name: str, tol: float = 1.0e-6) -> np.ndarray:
    R = _assert_float_matrix(val, name, 3, 3)
    orth_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
    det_r = float(np.linalg.det(R))
    if orth_err > tol or abs(det_r - 1.0) > tol:
        raise PhotogrammetryOracleError(
            f"Matrix '{name}' is not in SO(3) (orth_err={orth_err:.3e}, det={det_r:.6f}).",
            code="INVALID_SO3",
        )
    return R


def _validate_safe_out_path(raw_path: str | None) -> Path | None:
    if raw_path is None:
        return None
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise PhotogrammetryOracleError("Output path must be a non-empty string.", code="INVALID_OUT_PATH")
    p_raw = Path(raw_path.strip())
    if ".." in p_raw.parts:
        raise PhotogrammetryOracleError("Path traversal ('..') rejected in output path.", code="PATH_TRAVERSAL")
    p = p_raw if p_raw.is_absolute() else (LAB_ROOT / p_raw)
    resolved = p.resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise PhotogrammetryOracleError(
            f"Output path must reside inside lab root ({lab_resolved}).",
            code="PATH_TRAVERSAL",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise PhotogrammetryOracleError("Certification receipt output path must end in '.json'.", code="INVALID_OUT_PATH")
    return resolved


def _error_response(message: str, *, action: str | None = None, code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    err_body = {
        "ok": False,
        "certificate_verified": False,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "action": action,
        "error": {"code": code, "message": str(message)},
        "owner_sovereign": owner_sovereign_contract(),
    }
    err_body["sha256"] = _canonical_sha256(err_body)
    return err_body


def _seal_action_response(
    action: str,
    normalized_inputs: Mapping[str, Any],
    result: Mapping[str, Any],
    checks: Mapping[str, bool],
    residuals: Mapping[str, Any],
) -> dict[str, Any]:
    clean_inputs = _sanitize_for_strict_json(normalized_inputs)
    clean_result = _sanitize_for_strict_json(result)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_passed = bool(clean_checks) and all(clean_checks.values())

    inputs_sha = _canonical_sha256(clean_inputs)
    result_sha = _canonical_sha256(clean_result)
    seal_body = {
        "action": action,
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "inputs_sha256": inputs_sha,
        "result_sha256": result_sha,
        "checks": clean_checks,
        "residuals": clean_residuals,
        "all_checks_passed": all_passed,
    }
    cert_sha = _canonical_sha256(seal_body)
    certificate = dict(seal_body)
    certificate["sha256"] = cert_sha

    return {
        "ok": all_passed,
        "certificate_verified": all_passed,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "action": action,
        "inputs": clean_inputs,
        "result": clean_result,
        "certificate": certificate,
        "sha256": cert_sha,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 3. Core Geometric, Lie-Group SO(3), Distortion & Special-Function Primitives
# ---------------------------------------------------------------------------


def _skew(v: np.ndarray) -> np.ndarray:
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0.0, -vz, vy], [vz, 0.0, -vx], [-vy, vx, 0.0]], dtype=np.float64)


def _so3_exp(w: np.ndarray) -> np.ndarray:
    """Exact Rodrigues exponential map so(3) -> SO(3)."""
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    theta2 = wx * wx + wy * wy + wz * wz
    W = _skew(w)
    if theta2 < 1.0e-12:
        a = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0
        b = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0
    else:
        theta = math.sqrt(theta2)
        a = math.sin(theta) / theta
        b = (1.0 - math.cos(theta)) / theta2
    return np.eye(3, dtype=np.float64) + a * W + b * (W @ W)


def _so3_log(R: np.ndarray) -> np.ndarray:
    """Exact inverse Rodrigues map SO(3) -> so(3) with full float64 precision near 0 and pi."""
    tr = float(np.trace(R))
    vee = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    vee_norm = float(np.linalg.norm(vee))
    # 0.5*||vee|| == sin(theta) >= 0 and 0.5*(tr - 1) == cos(theta) => exact atan2 across [0, pi]!
    theta = math.atan2(0.5 * vee_norm, 0.5 * (tr - 1.0))
    if theta < 1.0e-7:
        factor = 0.5 * (1.0 + (theta * theta) / 6.0)
        return factor * vee
    if math.pi - theta < 1.0e-5:
        diag = 0.5 * (np.diag(R) + 1.0)
        k = int(np.argmax(diag))
        axis = np.zeros(3, dtype=np.float64)
        axis[k] = math.sqrt(max(0.0, float(diag[k])))
        for j in range(3):
            if j != k:
                axis[j] = 0.5 * (R[k, j] + R[j, k]) / max(axis[k], 1.0e-12)
        nrm = float(np.linalg.norm(axis))
        if nrm > 0.0:
            axis /= nrm
        if float(np.dot(axis, vee)) < 0.0:
            axis = -axis
        return theta * axis
    return (theta / (2.0 * math.sin(theta))) * vee


def _project_so3(M: np.ndarray) -> np.ndarray:
    """Nearest proper rotation R in SO(3) in Frobenius norm via SVD."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if float(np.linalg.det(R)) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def _quat_to_rot(q: Sequence[float]) -> np.ndarray:
    """Unit quaternion (w, x, y, z) -> SO(3) rotation matrix."""
    qv = np.asarray(q, dtype=np.float64)
    nrm = float(np.linalg.norm(qv))
    if nrm < 1.0e-12:
        raise PhotogrammetryOracleError("Quaternion norm cannot be zero.", code="DEGENERATE_QUATERNION")
    w, x, y, z = (qv / nrm).tolist()
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _hartley_normalize_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic Hartley normalization of Nx2 points: centroid=0, mean dist=sqrt(2)."""
    centroid = np.mean(pts, axis=0)
    shifted = pts - centroid
    mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    if mean_dist < 1.0e-12:
        raise PhotogrammetryOracleError("Degenerate coincident 2D point set.", code="DEGENERATE_POINTS")
    s = math.sqrt(2.0) / mean_dist
    T = np.array(
        [
            [s, 0.0, -s * centroid[0]],
            [0.0, s, -s * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_h = np.column_stack([pts, np.ones(pts.shape[0], dtype=np.float64)])
    pts_norm = (T @ pts_h.T).T
    return pts_norm[:, :2], T


def _hartley_normalize_3d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic Hartley normalization of Nx3 points: centroid=0, mean dist=sqrt(3)."""
    centroid = np.mean(pts, axis=0)
    shifted = pts - centroid
    mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    if mean_dist < 1.0e-12:
        raise PhotogrammetryOracleError("Degenerate coincident 3D point set.", code="DEGENERATE_POINTS")
    s = math.sqrt(3.0) / mean_dist
    T = np.array(
        [
            [s, 0.0, 0.0, -s * centroid[0]],
            [0.0, s, 0.0, -s * centroid[1]],
            [0.0, 0.0, s, -s * centroid[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_h = np.column_stack([pts, np.ones(pts.shape[0], dtype=np.float64)])
    pts_norm = (T @ pts_h.T).T
    return pts_norm[:, :3], T


def _brown_conrady_distort_norm(
    x: float,
    y: float,
    k1: float,
    k2: float,
    p1: float,
    p2: float,
    k3: float = 0.0,
) -> tuple[float, float, np.ndarray]:
    """Exact Brown-Conrady forward distortion on normalized coords + 2x2 Jacobian."""
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    drad_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4

    xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y

    dxd_dx = rad + 2.0 * x * x * drad_dr2 + 2.0 * p1 * y + 6.0 * p2 * x
    dxd_dy = 2.0 * x * y * drad_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
    dyd_dx = 2.0 * x * y * drad_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
    dyd_dy = rad + 2.0 * y * y * drad_dr2 + 6.0 * p1 * y + 2.0 * p2 * x
    J = np.array([[dxd_dx, dxd_dy], [dyd_dx, dyd_dy]], dtype=np.float64)
    return xd, yd, J


def _brown_conrady_undistort_norm(
    xd_target: float,
    yd_target: float,
    k1: float,
    k2: float,
    p1: float,
    p2: float,
    k3: float = 0.0,
    max_iters: int = 30,
) -> tuple[float, float, int, float]:
    """Exact 2D Newton-Raphson inversion of Brown-Conrady distortion."""
    x, y = xd_target, yd_target
    res = 0.0
    for it in range(1, max_iters + 1):
        xd, yd, J = _brown_conrady_distort_norm(x, y, k1, k2, p1, p2, k3)
        ex = xd - xd_target
        ey = yd - yd_target
        res = math.hypot(ex, ey)
        if res < 1.0e-14:
            return x, y, it - 1, res
        det_j = float(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])
        if abs(det_j) < 1.0e-12:
            raise PhotogrammetryOracleError(
                "Singular distortion Jacobian during undistortion (fold-over region).",
                code="SINGULAR_DISTORTION",
            )
        dx = (J[1, 1] * ex - J[0, 1] * ey) / det_j
        dy = (-J[1, 0] * ex + J[0, 0] * ey) / det_j
        # Backtracking damping if needed
        step = 1.0
        for _ in range(8):
            xn, yn = x - step * dx, y - step * dy
            xdn, ydn, _ = _brown_conrady_distort_norm(xn, yn, k1, k2, p1, p2, k3)
            rn = math.hypot(xdn - xd_target, ydn - yd_target)
            if rn < res or rn < 1.0e-14:
                x, y, res = xn, yn, rn
                break
            step *= 0.5
        else:
            x -= step * dx
            y -= step * dy
        if res < 1.0e-14:
            return x, y, it, res
    xd, yd, _ = _brown_conrady_distort_norm(x, y, k1, k2, p1, p2, k3)
    res = math.hypot(xd - xd_target, yd - yd_target)
    return x, y, max_iters, res


def _project_point_with_dist(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    X: np.ndarray,
    dist: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D world point X -> 2D pixel uv and camera-frame Xc = R X + t."""
    Xc = R @ X + t
    zc = float(Xc[2])
    if abs(zc) < 1.0e-12:
        raise PhotogrammetryOracleError("3D point lies on camera principal plane (Z_c == 0).", code="DEGENERATE_DEPTH")
    xn = float(Xc[0]) / zc
    yn = float(Xc[1]) / zc
    if dist is not None and any(abs(float(c)) > 0.0 for c in dist):
        k1, k2, p1, p2, k3 = (float(dist[0]), float(dist[1]), float(dist[2]), float(dist[3]), float(dist[4]))
        xd, yd, _ = _brown_conrady_distort_norm(xn, yn, k1, k2, p1, p2, k3)
    else:
        xd, yd = xn, yn
    u = float(K[0, 0] * xd + K[0, 1] * yd + K[0, 2])
    v = float(K[1, 1] * yd + K[1, 2])
    return np.array([u, v], dtype=np.float64), Xc


def _bessel_j0_j1(x: float) -> tuple[float, float]:
    """High-precision Bessel J_0(x) and J_1(x) for x >= 0 (pure stdlib, < 1e-15 err)."""
    ax = abs(x)
    if ax == 0.0:
        return 1.0, 0.0
    if ax <= 15.0:
        # Power series J_n(x) = sum_{k=0}^inf (-1)^k (x/2)^{2k+n} / (k! (k+n)!)
        half = 0.5 * ax
        h2 = half * half
        term0 = 1.0
        sum0 = 1.0
        term1 = half
        sum1 = half
        for k in range(1, 60):
            term0 *= -h2 / (k * k)
            sum0 += term0
            term1 *= -h2 / (k * (k + 1))
            sum1 += term1
            if abs(term0) < 1.0e-17 * max(1.0, abs(sum0)) and abs(term1) < 1.0e-17 * max(1.0, abs(sum1)):
                break
        return sum0, (sum1 if x >= 0.0 else -sum1)

    # Exact Hankel asymptotic expansion for ax > 15 (accurate to < 1e-15):
    # a_m(nu) = prod_{j=1}^m (4 nu^2 - (2j-1)^2) / (m! 8^m)
    def _hankel(nu: float) -> float:
        mu = 4.0 * nu * nu
        P = 1.0
        Q = 0.0
        a = 1.0
        prev_abs = float("inf")
        for m in range(1, 25):
            a *= (mu - (2 * m - 1) ** 2) / (m * 8.0 * ax)
            cur_abs = abs(a)
            if cur_abs > prev_abs and m > 6:
                break
            prev_abs = cur_abs
            if m % 2 == 0:
                sign = 1.0 if ((m // 2) % 2 == 0) else -1.0
                P += sign * a
            else:
                sign = 1.0 if (((m - 1) // 2) % 2 == 0) else -1.0
                Q += sign * a
            if cur_abs < 1.0e-17:
                break
        chi = ax - (0.5 * nu + 0.25) * math.pi
        return math.sqrt(2.0 / (math.pi * ax)) * (P * math.cos(chi) - Q * math.sin(chi))

    j0 = _hankel(0.0)
    j1 = _hankel(1.0)
    return j0, (j1 if x >= 0.0 else -j1)


# ---------------------------------------------------------------------------
# 4. Subsystem 1: Epipolar Geometry, Essential 4-Pose & 3D Triangulation
# ---------------------------------------------------------------------------


def _default_epipolar_problem() -> dict[str, Any]:
    """Deterministic calibrated stereo benchmark with 16 well-conditioned 3D points."""
    K1 = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    K2 = np.array([[820.0, 0.0, 330.0], [0.0, 820.0, 235.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_gt = _so3_exp(np.array([0.06, -0.22, 0.04], dtype=np.float64))
    t_gt = np.array([-0.85, 0.08, 0.14], dtype=np.float64)
    pts3d = np.array(
        [
            [-1.2, -0.9, 4.2],
            [0.8, -1.1, 5.1],
            [1.5, 0.6, 4.6],
            [-0.9, 1.1, 5.8],
            [0.1, 0.2, 3.9],
            [-1.7, 0.4, 6.2],
            [1.9, -0.5, 6.5],
            [0.4, 1.4, 4.8],
            [-0.5, -1.3, 5.4],
            [1.1, 1.0, 7.1],
            [-1.4, -0.2, 4.9],
            [0.6, -0.4, 3.7],
            [-0.2, 0.8, 6.0],
            [1.3, -1.2, 5.9],
            [-1.0, 0.9, 4.3],
            [0.9, 0.3, 5.2],
        ],
        dtype=np.float64,
    )
    I3 = np.eye(3, dtype=np.float64)
    z3 = np.zeros(3, dtype=np.float64)
    pts1 = [_project_point_with_dist(K1, I3, z3, X)[0].tolist() for X in pts3d]
    pts2 = [_project_point_with_dist(K2, R_gt, t_gt, X)[0].tolist() for X in pts3d]
    return {
        "pts1": pts1,
        "pts2": pts2,
        "K1": K1.tolist(),
        "K2": K2.tolist(),
        "stereo": {"baseline_m": 0.25, "focal_px": 800.0, "disparity_px": 40.0, "sigma_disparity_px": 0.25},
    }


def _normalized_8point_fundamental(pts1: np.ndarray, pts2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hartley normalized 8-point algorithm with exact rank-2 SVD enforcement."""
    n1, T1 = _hartley_normalize_2d(pts1)
    n2, T2 = _hartley_normalize_2d(pts2)
    N = pts1.shape[0]
    A = np.empty((N, 9), dtype=np.float64)
    for i in range(N):
        x1, y1 = float(n1[i, 0]), float(n1[i, 1])
        x2, y2 = float(n2[i, 0]), float(n2[i, 1])
        A[i] = [x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1.0]
    _, _, Vt = np.linalg.svd(A)
    F_hat = Vt[-1].reshape(3, 3)
    # Enforce rank-2 singularity constraint
    Uf, Sf, Vtf = np.linalg.svd(F_hat)
    Sf_r2 = np.array([Sf[0], Sf[1], 0.0], dtype=np.float64)
    F_hat_r2 = Uf @ np.diag(Sf_r2) @ Vtf
    F = T2.T @ F_hat_r2 @ T1
    # Re-enforce exact rank-2 after denormalization to eliminate float roundoff
    Uf2, Sf2, Vtf2 = np.linalg.svd(F)
    F = Uf2 @ np.diag([Sf2[0], Sf2[1], 0.0]) @ Vtf2
    nrm = float(np.linalg.norm(F, ord="fro"))
    if nrm < 1.0e-15:
        raise PhotogrammetryOracleError("Degenerate zero Fundamental matrix.", code="DEGENERATE_GEOMETRY")
    F /= nrm
    # Deterministic sign convention: largest magnitude element positive
    flat = F.ravel()
    if flat[int(np.argmax(np.abs(flat)))] < 0.0:
        F = -F
    return F, T1, T2


def _epipolar_metrics(F: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> dict[str, Any]:
    N = pts1.shape[0]
    p1h = np.column_stack([pts1, np.ones(N, dtype=np.float64)])
    p2h = np.column_stack([pts2, np.ones(N, dtype=np.float64)])
    Fp1 = (F @ p1h.T).T  # Nx3
    Ftp2 = (F.T @ p2h.T).T  # Nx3
    alg = np.sum(p2h * Fp1, axis=1)
    alg_abs = np.abs(alg)
    denom_sampson = Fp1[:, 0] ** 2 + Fp1[:, 1] ** 2 + Ftp2[:, 0] ** 2 + Ftp2[:, 1] ** 2
    sampson_sq = (alg ** 2) / np.maximum(denom_sampson, 1.0e-30)
    d1 = alg_abs / np.sqrt(np.maximum(Fp1[:, 0] ** 2 + Fp1[:, 1] ** 2, 1.0e-30))
    d2 = alg_abs / np.sqrt(np.maximum(Ftp2[:, 0] ** 2 + Ftp2[:, 1] ** 2, 1.0e-30))
    sym_dist = 0.5 * (d1 + d2)

    U, S, Vt = np.linalg.svd(F)
    e1 = Vt[-1]
    e2 = U[:, -1]
    e1_norm = (e1 / e1[2]).tolist() if abs(e1[2]) > 1.0e-12 else e1.tolist()
    e2_norm = (e2 / e2[2]).tolist() if abs(e2[2]) > 1.0e-12 else e2.tolist()
    return {
        "max_algebraic_error": float(np.max(alg_abs)),
        "rms_algebraic_error": float(np.sqrt(np.mean(alg ** 2))),
        "rms_sampson_error_px": float(np.sqrt(np.mean(sampson_sq))),
        "max_sampson_error_px": float(np.sqrt(np.max(sampson_sq))),
        "rms_symmetric_epipolar_px": float(np.sqrt(np.mean(sym_dist ** 2))),
        "singular_values": S.tolist(),
        "det_F": float(np.linalg.det(F)),
        "rank2_ratio_s3_over_s1": float(S[2] / max(S[0], 1.0e-30)),
        "right_epipole_e1": e1_norm,
        "left_epipole_e2": e2_norm,
    }


def _triangulate_dlt_single(Ps: Sequence[np.ndarray], uvs: Sequence[np.ndarray]) -> np.ndarray:
    """Linear DLT 3D triangulation from M >= 2 camera projection matrices P_m."""
    rows: list[np.ndarray] = []
    for P, uv in zip(Ps, uvs):
        u, v = float(uv[0]), float(uv[1])
        r1 = u * P[2, :] - P[0, :]
        r2 = v * P[2, :] - P[1, :]
        n1 = float(np.linalg.norm(r1))
        n2 = float(np.linalg.norm(r2))
        if n1 > 1.0e-15:
            r1 = r1 / n1
        if n2 > 1.0e-15:
            r2 = r2 / n2
        rows.append(r1)
        rows.append(r2)
    A = np.vstack(rows)
    _, _, Vt = np.linalg.svd(A)
    Xh = Vt[-1]
    if abs(float(Xh[3])) < 1.0e-14:
        raise PhotogrammetryOracleError("Triangulated point lies at infinity.", code="DEGENERATE_TRIANGULATION")
    return Xh[:3] / Xh[3]


def _triangulate_midpoint_two_view(
    K1: np.ndarray,
    R1: np.ndarray,
    t1: np.ndarray,
    K2: np.ndarray,
    R2: np.ndarray,
    t2: np.ndarray,
    uv1: np.ndarray,
    uv2: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Exact closest-point midpoint between two backprojected camera rays."""
    o1 = -R1.T @ t1
    o2 = -R2.T @ t2
    K1_inv = np.linalg.inv(K1)
    K2_inv = np.linalg.inv(K2)
    d1 = R1.T @ (K1_inv @ np.array([uv1[0], uv1[1], 1.0], dtype=np.float64))
    d2 = R2.T @ (K2_inv @ np.array([uv2[0], uv2[1], 1.0], dtype=np.float64))
    d1 /= max(float(np.linalg.norm(d1)), 1.0e-15)
    d2 /= max(float(np.linalg.norm(d2)), 1.0e-15)

    w0 = o1 - o2
    b = float(np.dot(d1, d2))
    denom = 1.0 - b * b
    if abs(denom) < 1.0e-12:
        # Parallel rays fallback
        return 0.5 * (o1 + o2), float(np.linalg.norm(np.cross(w0, d1)))
    d_val = float(np.dot(d1, w0))
    e_val = float(np.dot(d2, w0))
    lam1 = (b * e_val - d_val) / denom
    lam2 = (e_val - b * d_val) / denom
    p1 = o1 + lam1 * d1
    p2 = o2 + lam2 * d2
    return 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2))


def _triangulate_gauss_newton_single(
    Ks: Sequence[np.ndarray],
    Rs: Sequence[np.ndarray],
    ts: Sequence[np.ndarray],
    uvs: Sequence[np.ndarray],
    X_init: np.ndarray,
    max_iters: int = 30,
) -> tuple[np.ndarray, float, float, int]:
    """Nonlinear LM/Gauss-Newton 3D triangulation minimizing exact 2D reprojection error."""
    X = X_init.astype(np.float64).copy()
    lam = 1.0e-6

    def _eval(Xp: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        res_list: list[float] = []
        J_list: list[np.ndarray] = []
        for K, R, t, uv in zip(Ks, Rs, ts, uvs):
            Xc = R @ Xp + t
            zc = float(Xc[2])
            if abs(zc) < 1.0e-12:
                return np.array([]), np.array([]), float("inf")
            inv_z = 1.0 / zc
            xn = float(Xc[0]) * inv_z
            yn = float(Xc[1]) * inv_z
            u_hat = float(K[0, 0] * xn + K[0, 1] * yn + K[0, 2])
            v_hat = float(K[1, 1] * yn + K[1, 2])
            res_list.append(u_hat - float(uv[0]))
            res_list.append(v_hat - float(uv[1]))
            # d[xn, yn]/dXc
            J_proj = np.array(
                [
                    [inv_z, 0.0, -xn * inv_z],
                    [0.0, inv_z, -yn * inv_z],
                ],
                dtype=np.float64,
            )
            J_k = np.array([[K[0, 0], K[0, 1]], [0.0, K[1, 1]]], dtype=np.float64)
            J_list.append((J_k @ J_proj) @ R)
        r_vec = np.array(res_list, dtype=np.float64)
        J_mat = np.vstack(J_list)
        return r_vec, J_mat, 0.5 * float(np.dot(r_vec, r_vec))

    r, J, cost = _eval(X)
    iters = 0
    for it in range(1, max_iters + 1):
        g = J.T @ r
        if float(np.linalg.norm(g)) < 1.0e-12:
            break
        H = J.T @ J
        diag_h = np.maximum(np.diag(H), 1.0e-8)
        accepted = False
        for _ in range(12):
            H_d = H + lam * np.diag(diag_h)
            try:
                dx = -np.linalg.solve(H_d, g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            X_new = X + dx
            r_new, J_new, cost_new = _eval(X_new)
            g_norm_cur = float(np.linalg.norm(g))
            g_norm_new = float(np.linalg.norm(J_new.T @ r_new)) if J_new.size > 0 else float("inf")
            if cost_new < cost or (cost_new <= cost + 1.0e-13 * max(1.0, cost) and g_norm_new < g_norm_cur):
                X, r, J, cost = X_new, r_new, J_new, cost_new
                lam = max(lam * 0.3, 1.0e-12)
                iters = it
                accepted = True
                if float(np.linalg.norm(dx)) < 1.0e-12 or g_norm_new < 1.0e-12:
                    return X, math.sqrt(2.0 * cost / len(Ks)), g_norm_new, iters
                break
            lam *= 5.0
        if not accepted:
            break
    g_final = float(np.linalg.norm(J.T @ r)) if J.size > 0 else 0.0
    rmse_px = math.sqrt(2.0 * cost / len(Ks))
    return X, rmse_px, g_final, iters


def _essential_and_cheirality(
    F: np.ndarray,
    K1: np.ndarray,
    K2: np.ndarray,
    pts1: np.ndarray,
    pts2: np.ndarray,
) -> dict[str, Any]:
    """Essential matrix E = K2^T F K1, 4-pose SVD decomposition, and cheirality selection."""
    E_raw = K2.T @ F @ K1
    Ue, Se, Vte = np.linalg.svd(E_raw)
    if float(np.linalg.det(Ue)) < 0.0:
        Ue[:, -1] *= -1.0
    if float(np.linalg.det(Vte)) < 0.0:
        Vte[-1, :] *= -1.0
    # Canonical Essential manifold projection: singular values (1, 1, 0)
    E = Ue @ np.diag([1.0, 1.0, 0.0]) @ Vte

    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    u3 = Ue[:, 2]
    R_a = Ue @ W @ Vte
    R_b = Ue @ W.T @ Vte
    if float(np.linalg.det(R_a)) < 0.0:
        R_a = -R_a
    if float(np.linalg.det(R_b)) < 0.0:
        R_b = -R_b

    candidates_raw = [
        ("R1_+t", R_a, u3),
        ("R1_-t", R_a, -u3),
        ("R2_+t", R_b, u3),
        ("R2_-t", R_b, -u3),
    ]
    I3 = np.eye(3, dtype=np.float64)
    z3 = np.zeros(3, dtype=np.float64)
    P1 = K1 @ np.hstack([I3, z3[:, np.newaxis]])

    cand_summaries: list[dict[str, Any]] = []
    best_idx = 0
    best_count = -1
    best_reproj = float("inf")
    best_pts_dlt: list[np.ndarray] = []

    for idx, (label, Rc, tc) in enumerate(candidates_raw):
        tc_u = tc / max(float(np.linalg.norm(tc)), 1.0e-15)
        P2 = K2 @ np.hstack([Rc, tc_u[:, np.newaxis]])
        pos_both = 0
        reproj_sq_sum = 0.0
        tri_pts: list[np.ndarray] = []
        for i in range(pts1.shape[0]):
            try:
                Xi = _triangulate_dlt_single([P1, P2], [pts1[i], pts2[i]])
            except PhotogrammetryOracleError:
                tri_pts.append(np.array([0.0, 0.0, -1.0], dtype=np.float64))
                continue
            tri_pts.append(Xi)
            z1 = float(Xi[2])
            Xc2 = Rc @ Xi + tc_u
            z2 = float(Xc2[2])
            if z1 > 0.0 and z2 > 0.0:
                pos_both += 1
                uv1_h, _ = _project_point_with_dist(K1, I3, z3, Xi)
                uv2_h, _ = _project_point_with_dist(K2, Rc, tc_u, Xi)
                reproj_sq_sum += float(np.sum((uv1_h - pts1[i]) ** 2) + np.sum((uv2_h - pts2[i]) ** 2))
        mean_reproj = math.sqrt(reproj_sq_sum / max(2 * pos_both, 1)) if pos_both > 0 else 1.0e9
        cand_summaries.append(
            {
                "candidate_id": label,
                "positive_depth_count": pos_both,
                "total_points": int(pts1.shape[0]),
                "det_R": float(np.linalg.det(Rc)),
                "orthogonality_err": float(np.linalg.norm(Rc.T @ Rc - I3, ord="fro")),
            }
        )
        if pos_both > best_count or (pos_both == best_count and mean_reproj < best_reproj):
            best_idx = idx
            best_count = pos_both
            best_reproj = mean_reproj
            best_pts_dlt = tri_pts

    best_label, R_best, t_best = candidates_raw[best_idx]
    t_best = t_best / max(float(np.linalg.norm(t_best)), 1.0e-15)

    # Demazure cubic constraint: E E^T E - 0.5 tr(E E^T) E == 0
    demazure = E @ E.T @ E - 0.5 * float(np.trace(E @ E.T)) * E
    E_from_pose = _skew(t_best) @ R_best
    # Sign-aligned Frobenius distance between E and [t]_x R
    pose_align_err = min(
        float(np.linalg.norm(E - E_from_pose, ord="fro")),
        float(np.linalg.norm(E + E_from_pose, ord="fro")),
    )
    return {
        "E": E,
        "E_raw_singular_values": Se.tolist(),
        "E_singular_values": np.linalg.svd(E, compute_uv=False).tolist(),
        "demazure_cubic_frob_err": float(np.linalg.norm(demazure, ord="fro")),
        "candidates": cand_summaries,
        "selected_candidate": best_label,
        "R": R_best,
        "t_unit": t_best,
        "cheirality_positive_count": best_count,
        "pose_essential_alignment_err": pose_align_err,
        "dlt_points_3d": best_pts_dlt,
    }


def _verify_epipolar_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    pts1 = np.asarray(inputs["pts1"], dtype=np.float64)
    pts2 = np.asarray(inputs["pts2"], dtype=np.float64)
    F = np.asarray(result["fundamental"]["F"], dtype=np.float64)
    N = pts1.shape[0]
    p1h = np.column_stack([pts1, np.ones(N, dtype=np.float64)])
    p2h = np.column_stack([pts2, np.ones(N, dtype=np.float64)])
    Fp1 = (F @ p1h.T).T
    Ftp2 = (F.T @ p2h.T).T
    alg_signed = np.sum(p2h * Fp1, axis=1)
    alg = np.abs(alg_signed)
    max_alg = float(np.max(alg))
    denom_sampson = Fp1[:, 0] ** 2 + Fp1[:, 1] ** 2 + Ftp2[:, 0] ** 2 + Ftp2[:, 1] ** 2
    rms_sampson = float(np.sqrt(np.mean((alg_signed ** 2) / np.maximum(denom_sampson, 1.0e-30))))
    s_F = np.linalg.svd(F, compute_uv=False)
    rank2_ratio = float(s_F[2] / max(s_F[0], 1.0e-30))
    det_F = abs(float(np.linalg.det(F)))
    frob_F_err = abs(float(np.linalg.norm(F, ord="fro")) - 1.0)
    alg_parity = abs(max_alg - float(result["fundamental"]["max_algebraic_error"]))
    sampson_parity = abs(rms_sampson - float(result["fundamental"]["rms_sampson_error_px"]))

    checks: dict[str, bool] = {
        "fundamental_unit_frobenius": frob_F_err < 1.0e-12,
        "fundamental_rank2_enforced": rank2_ratio < 1.0e-12 and det_F < 1.0e-12,
        "fundamental_epipolar_consistency": alg_parity < 1.0e-11 and sampson_parity < 1.0e-11 and max_alg < 0.5,
    }
    residuals: dict[str, Any] = {
        "fundamental_max_algebraic_err": max_alg,
        "fundamental_rms_sampson_px": rms_sampson,
        "fundamental_alg_parity_err": alg_parity,
        "fundamental_rank2_s3_over_s1": rank2_ratio,
        "fundamental_det_abs": det_F,
    }

    if inputs.get("K1") is not None:
        K1 = np.asarray(inputs["K1"], dtype=np.float64)
        K2 = np.asarray(inputs["K2"], dtype=np.float64)
        ess = result["essential_and_pose"]
        E = np.asarray(ess["E"], dtype=np.float64)
        R = np.asarray(ess["R"], dtype=np.float64)
        t_u = np.asarray(ess["t_unit"], dtype=np.float64)
        demazure_err = float(np.linalg.norm(E @ E.T @ E - 0.5 * float(np.trace(E @ E.T)) * E, ord="fro"))
        s_E = np.linalg.svd(E, compute_uv=False)
        ess_sv_err = max(abs(float(s_E[0]) - 1.0), abs(float(s_E[1]) - 1.0), abs(float(s_E[2])))
        orth_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
        det_R_err = abs(float(np.linalg.det(R)) - 1.0)
        t_norm_err = abs(float(np.linalg.norm(t_u)) - 1.0)
        E_pose = _skew(t_u) @ R
        pose_align = min(
            float(np.linalg.norm(E - E_pose, ord="fro")),
            float(np.linalg.norm(E + E_pose, ord="fro")),
        )

        # Recompute triangulated reprojection error independently
        tri = result["triangulation"]
        X_gn = np.asarray(tri["points_3d_gauss_newton"], dtype=np.float64)
        X_dlt = np.asarray(tri["points_3d_dlt"], dtype=np.float64)
        I3 = np.eye(3, dtype=np.float64)
        z3 = np.zeros(3, dtype=np.float64)
        sq_gn = 0.0
        sq_dlt = 0.0
        pos_cnt = 0
        for i in range(N):
            uv1_g, c1_g = _project_point_with_dist(K1, I3, z3, X_gn[i])
            uv2_g, c2_g = _project_point_with_dist(K2, R, t_u, X_gn[i])
            if c1_g[2] > 0.0 and c2_g[2] > 0.0:
                pos_cnt += 1
            sq_gn += float(np.sum((uv1_g - pts1[i]) ** 2) + np.sum((uv2_g - pts2[i]) ** 2))
            uv1_d, _ = _project_point_with_dist(K1, I3, z3, X_dlt[i])
            uv2_d, _ = _project_point_with_dist(K2, R, t_u, X_dlt[i])
            sq_dlt += float(np.sum((uv1_d - pts1[i]) ** 2) + np.sum((uv2_d - pts2[i]) ** 2))
        rmse_gn_re = math.sqrt(sq_gn / (2 * N))
        rmse_dlt_re = math.sqrt(sq_dlt / (2 * N))
        reproj_parity = abs(rmse_gn_re - float(tri["rmse_gauss_newton_px"]))
        gn_improves = rmse_gn_re <= rmse_dlt_re + 1.0e-10

        checks["essential_demazure_cubic_and_sv"] = demazure_err < 1.0e-12 and ess_sv_err < 1.0e-12
        checks["essential_pose_so3_and_alignment"] = (
            orth_err < 1.0e-12 and det_R_err < 1.0e-12 and t_norm_err < 1.0e-12 and pose_align < 1.0e-11
        )
        checks["cheirality_majority_positive_depth"] = pos_cnt == int(ess["cheirality_positive_count"]) and pos_cnt > 0
        checks["triangulation_reprojection_parity_and_gn_refinement"] = reproj_parity < 1.0e-9 and gn_improves

        residuals["essential_demazure_frob_err"] = demazure_err
        residuals["pose_so3_orth_err"] = orth_err
        residuals["pose_essential_align_err"] = pose_align
        residuals["triangulation_dlt_rmse_px"] = rmse_dlt_re
        residuals["triangulation_gn_rmse_px"] = rmse_gn_re
        residuals["triangulation_reproj_parity_err"] = reproj_parity

    if inputs.get("stereo") is not None:
        st_in = inputs["stereo"]
        st_out = result["stereo_depth"]
        B = float(st_in["baseline_m"])
        f = float(st_in["focal_px"])
        d = float(st_in["disparity_px"])
        sd = float(st_in["sigma_disparity_px"])
        z_exp = (f * B) / d
        sz_exp = (z_exp * z_exp / (f * B)) * sd
        st_err = max(abs(z_exp - float(st_out["depth_m"])), abs(sz_exp - float(st_out["sigma_depth_m"])))
        checks["stereo_depth_and_uncertainty_exact"] = st_err < 1.0e-12
        residuals["stereo_depth_parity_err"] = st_err

    return checks, residuals


def solve_epipolar_and_triangulation(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 1: Normalized 8-pt F, Essential 4-pose + cheirality, DLT/Midpoint/GN triangulation & stereo depth."""
    allowed = frozenset({"pts1", "pts2", "K1", "K2", "stereo"})
    _assert_allowed_keys(params, allowed, "epipolar_and_triangulation")

    defaults = _default_epipolar_problem()
    use_default_pts = params.get("pts1") is None and params.get("pts2") is None
    if use_default_pts:
        pts1 = np.asarray(defaults["pts1"], dtype=np.float64)
        pts2 = np.asarray(defaults["pts2"], dtype=np.float64)
    else:
        pts1 = _assert_float_matrix(params.get("pts1"), "pts1", cols=2, min_rows=8, max_rows=MAX_CORRESPONDENCES)
        pts2 = _assert_float_matrix(params.get("pts2"), "pts2", cols=2, min_rows=8, max_rows=MAX_CORRESPONDENCES)
        if pts1.shape[0] != pts2.shape[0]:
            raise PhotogrammetryOracleError("pts1 and pts2 must have the same number of correspondences.", code="INVALID_SHAPE")

    K1: np.ndarray | None = None
    K2: np.ndarray | None = None
    if params.get("K1") is not None:
        K1 = _assert_intrinsics_matrix(params["K1"], "K1")
        K2 = _assert_intrinsics_matrix(params["K2"], "K2") if params.get("K2") is not None else K1.copy()
    elif use_default_pts:
        K1 = np.asarray(defaults["K1"], dtype=np.float64)
        K2 = np.asarray(defaults["K2"], dtype=np.float64)

    stereo_in: dict[str, float] | None = None
    if params.get("stereo") is not None:
        raw_st = params["stereo"]
        if not isinstance(raw_st, Mapping):
            raise PhotogrammetryOracleError("Parameter 'stereo' must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_st, frozenset({"baseline_m", "focal_px", "disparity_px", "sigma_disparity_px"}), "stereo")
        stereo_in = {
            "baseline_m": _assert_strict_float(raw_st.get("baseline_m", 0.25), "stereo.baseline_m", strictly_gt=0.0, hi=1e5),
            "focal_px": _assert_strict_float(raw_st.get("focal_px", 800.0), "stereo.focal_px", strictly_gt=0.0, hi=1e7),
            "disparity_px": _assert_strict_float(raw_st.get("disparity_px", 40.0), "stereo.disparity_px", strictly_gt=0.0, hi=1e6),
            "sigma_disparity_px": _assert_strict_float(raw_st.get("sigma_disparity_px", 0.25), "stereo.sigma_disparity_px", lo=0.0, hi=1e4),
        }
    elif use_default_pts:
        stereo_in = dict(defaults["stereo"])

    F, T1, T2 = _normalized_8point_fundamental(pts1, pts2)
    f_metrics = _epipolar_metrics(F, pts1, pts2)

    result: dict[str, Any] = {
        "num_correspondences": int(pts1.shape[0]),
        "fundamental": {
            "F": F.tolist(),
            "T1_hartley": T1.tolist(),
            "T2_hartley": T2.tolist(),
            **f_metrics,
        },
        "essential_and_pose": None,
        "triangulation": None,
        "stereo_depth": None,
    }

    if K1 is not None and K2 is not None:
        ess = _essential_and_cheirality(F, K1, K2, pts1, pts2)
        R_est = ess["R"]
        t_est = ess["t_unit"]
        I3 = np.eye(3, dtype=np.float64)
        z3 = np.zeros(3, dtype=np.float64)
        pts_dlt: list[list[float]] = []
        pts_mid: list[list[float]] = []
        pts_gn: list[list[float]] = []
        ray_skews: list[float] = []
        sq_dlt = 0.0
        sq_mid = 0.0
        sq_gn = 0.0
        max_gn_grad = 0.0
        for i in range(pts1.shape[0]):
            Xd = ess["dlt_points_3d"][i]
            Xm, skew_d = _triangulate_midpoint_two_view(K1, I3, z3, K2, R_est, t_est, pts1[i], pts2[i])
            Xg, _, gnorm, _ = _triangulate_gauss_newton_single([K1, K2], [I3, R_est], [z3, t_est], [pts1[i], pts2[i]], Xd)
            pts_dlt.append(Xd.tolist())
            pts_mid.append(Xm.tolist())
            pts_gn.append(Xg.tolist())
            ray_skews.append(skew_d)
            max_gn_grad = max(max_gn_grad, gnorm)
            for acc_name, Xp in (("dlt", Xd), ("mid", Xm), ("gn", Xg)):
                u1, _ = _project_point_with_dist(K1, I3, z3, Xp)
                u2, _ = _project_point_with_dist(K2, R_est, t_est, Xp)
                e2 = float(np.sum((u1 - pts1[i]) ** 2) + np.sum((u2 - pts2[i]) ** 2))
                if acc_name == "dlt":
                    sq_dlt += e2
                elif acc_name == "mid":
                    sq_mid += e2
                else:
                    sq_gn += e2

        N = pts1.shape[0]
        result["essential_and_pose"] = {
            "E": ess["E"].tolist(),
            "E_raw_singular_values": ess["E_raw_singular_values"],
            "E_singular_values": ess["E_singular_values"],
            "demazure_cubic_frob_err": ess["demazure_cubic_frob_err"],
            "candidates": ess["candidates"],
            "selected_candidate": ess["selected_candidate"],
            "R": R_est.tolist(),
            "t_unit": t_est.tolist(),
            "cheirality_positive_count": ess["cheirality_positive_count"],
            "pose_essential_alignment_err": ess["pose_essential_alignment_err"],
        }
        result["triangulation"] = {
            "points_3d_dlt": pts_dlt,
            "points_3d_midpoint": pts_mid,
            "points_3d_gauss_newton": pts_gn,
            "rmse_dlt_px": math.sqrt(sq_dlt / (2 * N)),
            "rmse_midpoint_px": math.sqrt(sq_mid / (2 * N)),
            "rmse_gauss_newton_px": math.sqrt(sq_gn / (2 * N)),
            "max_ray_skew_distance": max(ray_skews),
            "max_gn_grad_norm": max_gn_grad,
        }

    if stereo_in is not None:
        B = stereo_in["baseline_m"]
        f = stereo_in["focal_px"]
        d = stereo_in["disparity_px"]
        sd = stereo_in["sigma_disparity_px"]
        Z = (f * B) / d
        sigma_Z = (Z * Z / (f * B)) * sd
        delta_Z_1px = (Z * Z) / (f * B)
        result["stereo_depth"] = {
            "depth_m": Z,
            "sigma_depth_m": sigma_Z,
            "relative_uncertainty": sigma_Z / Z,
            "depth_resolution_per_px_m": delta_Z_1px,
        }

    normalized_inputs = {
        "pts1": pts1.tolist(),
        "pts2": pts2.tolist(),
        "K1": K1.tolist() if K1 is not None else None,
        "K2": K2.tolist() if K2 is not None else None,
        "stereo": stereo_in,
    }
    checks, residuals = _verify_epipolar_witness(normalized_inputs, result)
    return _seal_action_response("epipolar_and_triangulation", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 5. Subsystem 2: Homography, Zhang Calibration, Brown-Conrady & Manifold PnP
# ---------------------------------------------------------------------------


def _normalized_dlt_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Normalized DLT 2D homography dst ~ H @ src with LM transfer-error refinement."""
    ns, Ts = _hartley_normalize_2d(src)
    nd, Td = _hartley_normalize_2d(dst)
    N = src.shape[0]
    A = np.zeros((2 * N, 9), dtype=np.float64)
    for i in range(N):
        xs, ys = float(ns[i, 0]), float(ns[i, 1])
        xd, yd = float(nd[i, 0]), float(nd[i, 1])
        A[2 * i] = [0.0, 0.0, 0.0, -xs, -ys, -1.0, yd * xs, yd * ys, yd]
        A[2 * i + 1] = [xs, ys, 1.0, 0.0, 0.0, 0.0, -xd * xs, -xd * ys, -xd]
    _, _, Vt = np.linalg.svd(A)
    H_hat = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H_hat @ Ts
    if abs(float(H[2, 2])) > 1.0e-12:
        H = H / H[2, 2]
    else:
        H = H / max(float(np.linalg.norm(H, ord="fro")), 1.0e-15)
    return H


def _refine_homography_lm(H_init: np.ndarray, src: np.ndarray, dst: np.ndarray, max_iters: int = 30) -> np.ndarray:
    """Levenberg-Marquardt refinement of 2D homography (8 DOF with h_22 fixed if nonzero)."""
    if abs(float(H_init[2, 2])) < 1.0e-10:
        return H_init.copy()
    h = (H_init / H_init[2, 2]).ravel()[:8].copy()
    N = src.shape[0]
    lam = 1.0e-5

    def _res_jac(hv: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        H = np.array([[hv[0], hv[1], hv[2]], [hv[3], hv[4], hv[5]], [hv[6], hv[7], 1.0]], dtype=np.float64)
        r = np.empty(2 * N, dtype=np.float64)
        J = np.zeros((2 * N, 8), dtype=np.float64)
        for i in range(N):
            x, y = float(src[i, 0]), float(src[i, 1])
            u_num = H[0, 0] * x + H[0, 1] * y + H[0, 2]
            v_num = H[1, 0] * x + H[1, 1] * y + H[1, 2]
            w = H[2, 0] * x + H[2, 1] * y + 1.0
            if abs(w) < 1.0e-12:
                return np.array([]), np.array([]), float("inf")
            inv_w = 1.0 / w
            u_hat = u_num * inv_w
            v_hat = v_num * inv_w
            r[2 * i] = u_hat - float(dst[i, 0])
            r[2 * i + 1] = v_hat - float(dst[i, 1])
            J[2 * i] = [x * inv_w, y * inv_w, inv_w, 0.0, 0.0, 0.0, -u_hat * x * inv_w, -u_hat * y * inv_w]
            J[2 * i + 1] = [0.0, 0.0, 0.0, x * inv_w, y * inv_w, inv_w, -v_hat * x * inv_w, -v_hat * y * inv_w]
        return r, J, 0.5 * float(np.dot(r, r))

    r, J, cost = _res_jac(h)
    for _ in range(max_iters):
        g = J.T @ r
        if float(np.linalg.norm(g)) < 1.0e-12:
            break
        H_mat = J.T @ J
        diag_h = np.maximum(np.diag(H_mat), 1.0e-8)
        accepted = False
        for _ in range(10):
            try:
                dh = -np.linalg.solve(H_mat + lam * np.diag(diag_h), g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            r_n, J_n, c_n = _res_jac(h + dh)
            if c_n < cost:
                h, r, J, cost = h + dh, r_n, J_n, c_n
                lam = max(lam * 0.3, 1.0e-12)
                accepted = True
                if float(np.linalg.norm(dh)) < 1.0e-12:
                    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=np.float64)
                break
            lam *= 5.0
        if not accepted:
            break
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=np.float64)


def _zhang_v_ij(H: np.ndarray, i: int, j: int) -> np.ndarray:
    hi = H[:, i]
    hj = H[:, j]
    return np.array(
        [
            hi[0] * hj[0],
            hi[0] * hj[1] + hi[1] * hj[0],
            hi[1] * hj[1],
            hi[2] * hj[0] + hi[0] * hj[2],
            hi[2] * hj[1] + hi[1] * hj[2],
            hi[2] * hj[2],
        ],
        dtype=np.float64,
    )


def _zhang_planar_calibration(
    model_pts_2d: np.ndarray,
    views_image_pts: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Closed-form Zhang (2000) planar camera calibration from >= 3 views."""
    homographies: list[np.ndarray] = []
    V_rows: list[np.ndarray] = []
    for img_pts in views_image_pts:
        H0 = _normalized_dlt_homography(model_pts_2d, img_pts)
        H = _refine_homography_lm(H0, model_pts_2d, img_pts)
        homographies.append(H)
        V_rows.append(_zhang_v_ij(H, 0, 1))
        V_rows.append(_zhang_v_ij(H, 0, 0) - _zhang_v_ij(H, 1, 1))

    V = np.vstack(V_rows)
    _, _, Vt = np.linalg.svd(V)
    b = Vt[-1]
    B11, B12, B22, B13, B23, B33 = [float(x) for x in b]
    B = np.array([[B11, B12, B13], [B12, B22, B23], [B13, B23, B33]], dtype=np.float64)
    # Ensure B is positive definite
    if B[0, 0] < 0.0:
        B = -B
        b = -b
        B11, B12, B22, B13, B23, B33 = [float(x) for x in b]
    eigs_B = np.linalg.eigvalsh(B)
    if float(eigs_B[0]) <= 0.0:
        raise PhotogrammetryOracleError(
            "Zhang calibration IAC matrix B is not positive definite (views may be degenerate/coplanar-pose).",
            code="DEGENERATE_CALIBRATION",
        )

    denom = B11 * B22 - B12 * B12
    v0 = (B12 * B13 - B11 * B23) / denom
    lam_z = B33 - (B13 * B13 + v0 * (B12 * B13 - B11 * B23)) / B11
    if lam_z <= 0.0 or B11 <= 0.0:
        raise PhotogrammetryOracleError("Zhang calibration produced invalid intrinsic scale.", code="DEGENERATE_CALIBRATION")
    alpha = math.sqrt(lam_z / B11)
    beta = math.sqrt(lam_z * B11 / denom)
    gamma = -B12 * alpha * alpha * beta / lam_z
    u0 = gamma * v0 / beta - B13 * alpha * alpha / lam_z

    K = np.array([[alpha, gamma, u0], [0.0, beta, v0], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.linalg.inv(K)

    extrinsics: list[dict[str, Any]] = []
    sq_err = 0.0
    total_obs = 0
    for H, img_pts in zip(homographies, views_image_pts):
        h1, h2, h3 = H[:, 0], H[:, 1], H[:, 2]
        k1 = K_inv @ h1
        k2 = K_inv @ h2
        k3 = K_inv @ h3
        sc = 1.0 / (0.5 * (float(np.linalg.norm(k1)) + float(np.linalg.norm(k2))))
        r1 = sc * k1
        r2 = sc * k2
        t = sc * k3
        if t[2] < 0.0:
            r1 = -r1
            r2 = -r2
            t = -t
        r3 = np.cross(r1, r2)
        R = _project_so3(np.column_stack([r1, r2, r3]))
        extrinsics.append({"R": R.tolist(), "t": t.tolist()})
        for j in range(model_pts_2d.shape[0]):
            X3 = np.array([model_pts_2d[j, 0], model_pts_2d[j, 1], 0.0], dtype=np.float64)
            uv_h, _ = _project_point_with_dist(K, R, t, X3)
            sq_err += float(np.sum((uv_h - img_pts[j]) ** 2))
            total_obs += 1

    # Verify IAC constraint residual ||V b||
    Vb_norm = float(np.linalg.norm(V @ (b / max(float(np.linalg.norm(b)), 1.0e-15))))
    return {
        "K": K.tolist(),
        "fx": alpha,
        "fy": beta,
        "skew": gamma,
        "cx": u0,
        "cy": v0,
        "B_iac": B.tolist(),
        "zhang_constraint_residual": Vb_norm,
        "view_extrinsics": extrinsics,
        "reprojection_rmse_px": math.sqrt(sq_err / max(total_obs, 1)),
    }


def _pnp_dlt_init(world_pts: np.ndarray, norm_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalized 3D-2D DLT PnP initialization returning (R in SO(3), t in R^3)."""
    N = world_pts.shape[0]
    # Check if world points are planar (Z nearly constant) -> homography init
    centered = world_pts - np.mean(world_pts, axis=0)
    _, sv_pts, _ = np.linalg.svd(centered, full_matrices=False)
    if float(sv_pts[2]) < 1.0e-8 * max(float(sv_pts[0]), 1.0):
        # Planar PnP via homography in plane frame
        H = _normalized_dlt_homography(world_pts[:, :2], norm_pts)
        h1, h2, h3 = H[:, 0], H[:, 1], H[:, 2]
        sc = 1.0 / (0.5 * (float(np.linalg.norm(h1)) + float(np.linalg.norm(h2))))
        r1, r2, t = sc * h1, sc * h2, sc * h3
        if t[2] < 0.0:
            r1, r2, t = -r1, -r2, -t
        R = _project_so3(np.column_stack([r1, r2, np.cross(r1, r2)]))
        return R, t

    Xn, T3 = _hartley_normalize_3d(world_pts)
    A = np.zeros((2 * N, 12), dtype=np.float64)
    for i in range(N):
        X, Y, Z = float(Xn[i, 0]), float(Xn[i, 1]), float(Xn[i, 2])
        u, v = float(norm_pts[i, 0]), float(norm_pts[i, 1])
        A[2 * i] = [X, Y, Z, 1.0, 0.0, 0.0, 0.0, 0.0, -u * X, -u * Y, -u * Z, -u]
        A[2 * i + 1] = [0.0, 0.0, 0.0, 0.0, X, Y, Z, 1.0, -v * X, -v * Y, -v * Z, -v]
    _, _, Vt = np.linalg.svd(A)
    P_norm = Vt[-1].reshape(3, 4)
    P = P_norm @ T3
    M = P[:, :3]
    p4 = P[:, 3]
    # Ensure positive determinant of M (right-handed camera)
    if float(np.linalg.det(M)) < 0.0:
        M = -M
        p4 = -p4
    R = _project_so3(M)
    # Optimal isotropic scale alpha minimizing ||alpha R - M||_F => alpha = tr(R^T M) / 3
    alpha = float(np.trace(R.T @ M)) / 3.0
    if abs(alpha) < 1.0e-12:
        raise PhotogrammetryOracleError("Degenerate PnP DLT scale.", code="DEGENERATE_PNP")
    t = p4 / alpha
    # Check cheirality; if mean depth < 0, flip
    depths = (R @ world_pts.T + t[:, np.newaxis])[2, :]
    if float(np.mean(depths)) < 0.0:
        # Try sign flip if determinant allowed, otherwise keep best sign
        t = -t
    return R, t


def _pnp_residual_and_jacobian(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    world_pts: np.ndarray,
    image_pts: np.ndarray,
    dist: Sequence[float] | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact residual and analytical 2N x 6 Jacobian w.r.t. left-perturbed (d_omega, d_t)."""
    N = world_pts.shape[0]
    r = np.empty(2 * N, dtype=np.float64)
    J = np.empty((2 * N, 6), dtype=np.float64)
    has_dist = dist is not None and any(abs(float(c)) > 0.0 for c in dist)
    if has_dist:
        k1, k2, p1, p2, k3 = (float(dist[0]), float(dist[1]), float(dist[2]), float(dist[3]), float(dist[4]))
    else:
        k1 = k2 = p1 = p2 = k3 = 0.0
    J_k = np.array([[K[0, 0], K[0, 1]], [0.0, K[1, 1]]], dtype=np.float64)

    for i in range(N):
        Rx = R @ world_pts[i]
        Xc = Rx + t
        zc = float(Xc[2])
        if abs(zc) < 1.0e-12:
            return np.array([]), np.array([]), float("inf")
        inv_z = 1.0 / zc
        xn = float(Xc[0]) * inv_z
        yn = float(Xc[1]) * inv_z
        if has_dist:
            xd, yd, J_d = _brown_conrady_distort_norm(xn, yn, k1, k2, p1, p2, k3)
        else:
            xd, yd = xn, yn
            J_d = np.eye(2, dtype=np.float64)
        u_hat = float(K[0, 0] * xd + K[0, 1] * yd + K[0, 2])
        v_hat = float(K[1, 1] * yd + K[1, 2])
        r[2 * i] = u_hat - float(image_pts[i, 0])
        r[2 * i + 1] = v_hat - float(image_pts[i, 1])

        J_proj = np.array([[inv_z, 0.0, -xn * inv_z], [0.0, inv_z, -yn * inv_z]], dtype=np.float64)
        # Xc(d_omega, d_t) = exp([d_omega]_x) R X + t + d_t ~= Xc - [Rx]_x d_omega + d_t
        dXc_dpose = np.hstack([-_skew(Rx), np.eye(3, dtype=np.float64)])
        J[2 * i : 2 * i + 2, :] = (J_k @ J_d @ J_proj) @ dXc_dpose
    return r, J, 0.5 * float(np.dot(r, r))


def _pnp_refine_so3_lm(
    K: np.ndarray,
    R_init: np.ndarray,
    t_init: np.ndarray,
    world_pts: np.ndarray,
    image_pts: np.ndarray,
    dist: Sequence[float] | None = None,
    max_iters: int = 40,
) -> tuple[np.ndarray, np.ndarray, float, float, int]:
    """Manifold Gauss-Newton / LM PnP refinement on SO(3) x R^3 via Rodrigues exp map."""
    R = R_init.copy()
    t = t_init.copy()
    lam = 1.0e-6
    r, J, cost = _pnp_residual_and_jacobian(K, R, t, world_pts, image_pts, dist)
    iters = 0
    for it in range(1, max_iters + 1):
        g = J.T @ r
        if float(np.linalg.norm(g)) < 1.0e-12:
            break
        H = J.T @ J
        diag_h = np.maximum(np.diag(H), 1.0e-8)
        accepted = False
        for _ in range(12):
            try:
                delta = -np.linalg.solve(H + lam * np.diag(diag_h), g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            R_n = _so3_exp(delta[:3]) @ R
            t_n = t + delta[3:]
            r_n, J_n, c_n = _pnp_residual_and_jacobian(K, R_n, t_n, world_pts, image_pts, dist)
            if c_n < cost:
                R, t, r, J, cost = _project_so3(R_n), t_n, r_n, J_n, c_n
                lam = max(lam * 0.3, 1.0e-12)
                iters = it
                accepted = True
                if float(np.linalg.norm(delta)) < 1.0e-12:
                    g_f = float(np.linalg.norm(J.T @ r))
                    return R, t, math.sqrt(2.0 * cost / world_pts.shape[0]), g_f, iters
                break
            lam *= 5.0
        if not accepted:
            break
    g_f = float(np.linalg.norm(J.T @ r)) if J.size > 0 else 0.0
    return R, t, math.sqrt(2.0 * cost / world_pts.shape[0]), g_f, iters


def _default_pnp_homography_problem() -> dict[str, Any]:
    K = np.array([[850.0, 0.0, 320.0], [0.0, 860.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = [-0.18, 0.06, 0.0015, -0.0012, -0.015]
    # 1. Planar homography + Zhang 4-view checkerboard
    grid_2d = np.array([[float(x), float(y)] for y in range(4) for x in range(4)], dtype=np.float64) * 0.05
    view_poses = [
        (_so3_exp(np.array([0.25, -0.15, 0.08])), np.array([-0.08, -0.06, 0.65])),
        (_so3_exp(np.array([-0.22, 0.30, -0.12])), np.array([-0.05, -0.07, 0.72])),
        (_so3_exp(np.array([0.10, 0.28, 0.35])), np.array([-0.09, -0.04, 0.68])),
        (_so3_exp(np.array([-0.30, -0.20, 0.18])), np.array([-0.06, -0.08, 0.75])),
    ]
    views_img: list[list[list[float]]] = []
    for Rv, tv in view_poses:
        v_pts = [
            _project_point_with_dist(K, Rv, tv, np.array([pt[0], pt[1], 0.0], dtype=np.float64))[0].tolist()
            for pt in grid_2d
        ]
        views_img.append(v_pts)

    # 2. PnP 10 non-coplanar 3D points with active Brown-Conrady distortion
    R_pnp = _so3_exp(np.array([0.18, -0.26, 0.12], dtype=np.float64))
    t_pnp = np.array([0.15, -0.10, 3.20], dtype=np.float64)
    world_3d = np.array(
        [
            [-0.8, -0.6, 0.0],
            [0.7, -0.5, 0.3],
            [0.6, 0.7, -0.2],
            [-0.7, 0.6, 0.4],
            [0.0, 0.0, 0.8],
            [-0.4, 0.2, -0.5],
            [0.5, -0.2, 0.6],
            [-0.2, -0.7, 0.2],
            [0.3, 0.5, 0.5],
            [-0.6, -0.1, -0.3],
        ],
        dtype=np.float64,
    )
    img_pnp = [_project_point_with_dist(K, R_pnp, t_pnp, X, dist)[0].tolist() for X in world_3d]

    return {
        "homography": {"src_pts": grid_2d.tolist(), "dst_pts": views_img[0]},
        "zhang_calibration": {"model_pts_2d": grid_2d.tolist(), "views_image_pts": views_img},
        "distortion_test": {
            "K": K.tolist(),
            "dist_coeffs": dist,
            "undistorted_pixels": [[180.0, 120.0], [490.0, 360.0], [320.0, 240.0], [110.0, 410.0]],
        },
        "pnp": {
            "K": K.tolist(),
            "dist_coeffs": dist,
            "world_pts_3d": world_3d.tolist(),
            "image_pts_2d": img_pnp,
        },
    }


def _verify_pnp_homography_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, Any] = {}

    if inputs.get("homography") is not None:
        h_in = inputs["homography"]
        src = np.asarray(h_in["src_pts"], dtype=np.float64)
        dst = np.asarray(h_in["dst_pts"], dtype=np.float64)
        H = np.asarray(result["homography"]["H"], dtype=np.float64)
        sh = np.column_stack([src, np.ones(src.shape[0], dtype=np.float64)])
        proj = (H @ sh.T).T
        uv_h = proj[:, :2] / proj[:, 2:3]
        rmse_re = float(np.sqrt(np.mean(np.sum((uv_h - dst) ** 2, axis=1))))
        parity = abs(rmse_re - float(result["homography"]["rmse_px"]))
        checks["homography_transfer_parity"] = parity < 1.0e-10 and rmse_re <= float(result["homography"]["rmse_dlt_px"]) + 1.0e-10
        residuals["homography_rmse_px"] = rmse_re
        residuals["homography_parity_err"] = parity

    if inputs.get("zhang_calibration") is not None:
        z_in = inputs["zhang_calibration"]
        z_out = result["zhang_calibration"]
        K_est = np.asarray(z_out["K"], dtype=np.float64)
        B_est = np.asarray(z_out["B_iac"], dtype=np.float64)
        K_inv_T_K_inv = np.linalg.inv(K_est).T @ np.linalg.inv(K_est)
        # Scale B_est to match K^{-T} K^{-1} at (2,2)
        B_scaled = B_est * (K_inv_T_K_inv[2, 2] / B_est[2, 2])
        iac_err = float(np.linalg.norm(B_scaled - K_inv_T_K_inv, ord="fro")) / max(float(np.linalg.norm(K_inv_T_K_inv, ord="fro")), 1.0)
        m2d = np.asarray(z_in["model_pts_2d"], dtype=np.float64)
        sq = 0.0
        cnt = 0
        max_orth = 0.0
        for ext, v_pts in zip(z_out["view_extrinsics"], z_in["views_image_pts"]):
            Rv = np.asarray(ext["R"], dtype=np.float64)
            tv = np.asarray(ext["t"], dtype=np.float64)
            max_orth = max(max_orth, float(np.linalg.norm(Rv.T @ Rv - np.eye(3), ord="fro")), abs(float(np.linalg.det(Rv)) - 1.0))
            vp = np.asarray(v_pts, dtype=np.float64)
            for j in range(m2d.shape[0]):
                uv, _ = _project_point_with_dist(K_est, Rv, tv, np.array([m2d[j, 0], m2d[j, 1], 0.0]))
                sq += float(np.sum((uv - vp[j]) ** 2))
                cnt += 1
        z_rmse = math.sqrt(sq / max(cnt, 1))
        z_parity = abs(z_rmse - float(z_out["reprojection_rmse_px"]))
        checks["zhang_iac_consistency_and_so3_views"] = iac_err < 1.0e-10 and max_orth < 1.0e-12 and z_parity < 1.0e-9
        residuals["zhang_iac_rel_err"] = iac_err
        residuals["zhang_reproj_rmse_px"] = z_rmse

    if inputs.get("distortion_test") is not None:
        d_in = inputs["distortion_test"]
        d_out = result["distortion"]
        K = np.asarray(d_in["K"], dtype=np.float64)
        dc = [float(c) for c in d_in["dist_coeffs"]]
        K_inv = np.linalg.inv(K)
        max_rt = 0.0
        for u_orig, u_dist, u_rec in zip(
            d_in["undistorted_pixels"], d_out["distorted_pixels"], d_out["recovered_undistorted_pixels"]
        ):
            p_n = K_inv @ np.array([u_orig[0], u_orig[1], 1.0], dtype=np.float64)
            xd, yd, _ = _brown_conrady_distort_norm(float(p_n[0]), float(p_n[1]), dc[0], dc[1], dc[2], dc[3], dc[4])
            u_d_exp = float(K[0, 0] * xd + K[0, 1] * yd + K[0, 2])
            v_d_exp = float(K[1, 1] * yd + K[1, 2])
            fwd_err = math.hypot(u_d_exp - float(u_dist[0]), v_d_exp - float(u_dist[1]))
            rt_err = math.hypot(float(u_orig[0]) - float(u_rec[0]), float(u_orig[1]) - float(u_rec[1]))
            max_rt = max(max_rt, fwd_err, rt_err)
        checks["brown_conrady_forward_and_newton_undistort_roundtrip"] = max_rt < 1.0e-10
        residuals["distortion_max_roundtrip_px"] = max_rt

    if inputs.get("pnp") is not None:
        p_in = inputs["pnp"]
        p_out = result["pnp"]
        K = np.asarray(p_in["K"], dtype=np.float64)
        dc = p_in["dist_coeffs"]
        w3 = np.asarray(p_in["world_pts_3d"], dtype=np.float64)
        i2 = np.asarray(p_in["image_pts_2d"], dtype=np.float64)
        R = np.asarray(p_out["R"], dtype=np.float64)
        t = np.asarray(p_out["t"], dtype=np.float64)
        orth = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
        det_err = abs(float(np.linalg.det(R)) - 1.0)
        r_vec, J_an, cost = _pnp_residual_and_jacobian(K, R, t, w3, i2, dc)
        rmse_re = math.sqrt(2.0 * cost / w3.shape[0])
        parity = abs(rmse_re - float(p_out["rmse_px"]))
        # Finite-difference Jacobian parity check
        eps = 1.0e-7
        J_fd = np.zeros_like(J_an)
        for k in range(6):
            dp = np.zeros(6, dtype=np.float64)
            dp[k] = eps
            Rp = _so3_exp(dp[:3]) @ R
            tp = t + dp[3:]
            Rm = _so3_exp(-dp[:3]) @ R
            tm = t - dp[3:]
            rp, _, _ = _pnp_residual_and_jacobian(K, Rp, tp, w3, i2, dc)
            rm, _, _ = _pnp_residual_and_jacobian(K, Rm, tm, w3, i2, dc)
            J_fd[:, k] = (rp - rm) / (2.0 * eps)
        jac_rel = float(np.linalg.norm(J_an - J_fd, ord="fro")) / max(float(np.linalg.norm(J_an, ord="fro")), 1.0)
        depths = (R @ w3.T + t[:, np.newaxis])[2, :]
        all_pos = bool(np.all(depths > 0.0))
        checks["pnp_so3_orthogonality_and_det"] = orth < 1.0e-12 and det_err < 1.0e-12
        checks["pnp_reprojection_parity_and_cheirality"] = parity < 1.0e-9 and all_pos
        checks["pnp_analytical_vs_fd_jacobian_parity"] = jac_rel < 1.0e-6
        residuals["pnp_so3_orth_err"] = orth
        residuals["pnp_det_err"] = det_err
        residuals["pnp_rmse_px"] = rmse_re
        residuals["pnp_jacobian_fd_rel_err"] = jac_rel

    return checks, residuals


def solve_pnp_and_homography_calibration(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 2: Normalized DLT+LM Homography, Zhang Calibration, Brown-Conrady & Manifold PnP."""
    allowed = frozenset({"homography", "zhang_calibration", "distortion_test", "pnp"})
    _assert_allowed_keys(params, allowed, "pnp_and_homography_calibration")

    defaults = _default_pnp_homography_problem()
    use_all_defaults = all(params.get(k) is None for k in allowed)

    norm_in: dict[str, Any] = {
        "homography": None,
        "zhang_calibration": None,
        "distortion_test": None,
        "pnp": None,
    }
    res: dict[str, Any] = {
        "homography": None,
        "zhang_calibration": None,
        "distortion": None,
        "pnp": None,
    }

    # 1. Homography
    raw_h = defaults["homography"] if use_all_defaults else params.get("homography")
    if raw_h is not None:
        if not isinstance(raw_h, Mapping):
            raise PhotogrammetryOracleError("homography must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_h, frozenset({"src_pts", "dst_pts"}), "homography")
        src = _assert_float_matrix(raw_h.get("src_pts"), "homography.src_pts", cols=2, min_rows=4, max_rows=MAX_CORRESPONDENCES)
        dst = _assert_float_matrix(raw_h.get("dst_pts"), "homography.dst_pts", cols=2, min_rows=4, max_rows=MAX_CORRESPONDENCES)
        if src.shape[0] != dst.shape[0]:
            raise PhotogrammetryOracleError("homography src_pts and dst_pts must have equal length.", code="INVALID_SHAPE")
        H_dlt = _normalized_dlt_homography(src, dst)
        H_opt = _refine_homography_lm(H_dlt, src, dst)
        sh = np.column_stack([src, np.ones(src.shape[0], dtype=np.float64)])
        p_dlt = (H_dlt @ sh.T).T
        p_opt = (H_opt @ sh.T).T
        e_dlt = np.linalg.norm(p_dlt[:, :2] / p_dlt[:, 2:3] - dst, axis=1)
        e_opt = np.linalg.norm(p_opt[:, :2] / p_opt[:, 2:3] - dst, axis=1)
        sv_h = np.linalg.svd(H_opt, compute_uv=False)
        norm_in["homography"] = {"src_pts": src.tolist(), "dst_pts": dst.tolist()}
        res["homography"] = {
            "H": H_opt.tolist(),
            "H_dlt": H_dlt.tolist(),
            "rmse_dlt_px": float(np.sqrt(np.mean(e_dlt ** 2))),
            "rmse_px": float(np.sqrt(np.mean(e_opt ** 2))),
            "max_error_px": float(np.max(e_opt)),
            "condition_number": float(sv_h[0] / max(sv_h[-1], 1.0e-15)),
        }

    # 2. Zhang Planar Calibration
    raw_z = defaults["zhang_calibration"] if use_all_defaults else params.get("zhang_calibration")
    if raw_z is not None:
        if not isinstance(raw_z, Mapping):
            raise PhotogrammetryOracleError("zhang_calibration must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_z, frozenset({"model_pts_2d", "views_image_pts"}), "zhang_calibration")
        m2d = _assert_float_matrix(raw_z.get("model_pts_2d"), "zhang_calibration.model_pts_2d", cols=2, min_rows=4, max_rows=MAX_CORRESPONDENCES)
        raw_views = raw_z.get("views_image_pts")
        if not isinstance(raw_views, (list, tuple)) or not (3 <= len(raw_views) <= 32):
            raise PhotogrammetryOracleError("zhang_calibration requires between 3 and 32 views.", code="INVALID_SHAPE")
        views_arr = [
            _assert_float_matrix(v, f"zhang_calibration.views_image_pts[{idx}]", rows=m2d.shape[0], cols=2)
            for idx, v in enumerate(raw_views)
        ]
        norm_in["zhang_calibration"] = {
            "model_pts_2d": m2d.tolist(),
            "views_image_pts": [v.tolist() for v in views_arr],
        }
        res["zhang_calibration"] = _zhang_planar_calibration(m2d, views_arr)

    # 3. Brown-Conrady Distortion Forward + Newton Undistortion
    raw_d = defaults["distortion_test"] if use_all_defaults else params.get("distortion_test")
    if raw_d is not None:
        if not isinstance(raw_d, Mapping):
            raise PhotogrammetryOracleError("distortion_test must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_d, frozenset({"K", "dist_coeffs", "undistorted_pixels"}), "distortion_test")
        Kd = _assert_intrinsics_matrix(raw_d.get("K"), "distortion_test.K")
        dc_raw = _assert_float_vector(raw_d.get("dist_coeffs"), "distortion_test.dist_coeffs", min_len=4, max_len=5)
        dc = dc_raw + ([0.0] if len(dc_raw) == 4 else [])
        pix = _assert_float_matrix(raw_d.get("undistorted_pixels"), "distortion_test.undistorted_pixels", cols=2, min_rows=1, max_rows=MAX_CORRESPONDENCES)
        Kd_inv = np.linalg.inv(Kd)
        dist_pix: list[list[float]] = []
        rec_pix: list[list[float]] = []
        max_rt = 0.0
        max_it = 0
        for i in range(pix.shape[0]):
            pn = Kd_inv @ np.array([pix[i, 0], pix[i, 1], 1.0], dtype=np.float64)
            xd, yd, _ = _brown_conrady_distort_norm(float(pn[0]), float(pn[1]), dc[0], dc[1], dc[2], dc[3], dc[4])
            ud = float(Kd[0, 0] * xd + Kd[0, 1] * yd + Kd[0, 2])
            vd = float(Kd[1, 1] * yd + Kd[1, 2])
            dist_pix.append([ud, vd])
            # Now invert from distorted pixel back to undistorted pixel
            pdn = Kd_inv @ np.array([ud, vd, 1.0], dtype=np.float64)
            xu, yu, iters, _ = _brown_conrady_undistort_norm(float(pdn[0]), float(pdn[1]), dc[0], dc[1], dc[2], dc[3], dc[4])
            ur = float(Kd[0, 0] * xu + Kd[0, 1] * yu + Kd[0, 2])
            vr = float(Kd[1, 1] * yu + Kd[1, 2])
            rec_pix.append([ur, vr])
            max_rt = max(max_rt, math.hypot(ur - float(pix[i, 0]), vr - float(pix[i, 1])))
            max_it = max(max_it, iters)
        norm_in["distortion_test"] = {"K": Kd.tolist(), "dist_coeffs": dc, "undistorted_pixels": pix.tolist()}
        res["distortion"] = {
            "dist_coeffs": {"k1": dc[0], "k2": dc[1], "p1": dc[2], "p2": dc[3], "k3": dc[4]},
            "distorted_pixels": dist_pix,
            "recovered_undistorted_pixels": rec_pix,
            "max_roundtrip_error_px": max_rt,
            "max_newton_iters": max_it,
        }

    # 4. PnP Camera Pose Estimation (DLT + Manifold LM on SO(3) x R^3)
    raw_pnp = defaults["pnp"] if use_all_defaults else params.get("pnp")
    if raw_pnp is not None:
        if not isinstance(raw_pnp, Mapping):
            raise PhotogrammetryOracleError("pnp must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_pnp, frozenset({"K", "dist_coeffs", "world_pts_3d", "image_pts_2d"}), "pnp")
        Kp = _assert_intrinsics_matrix(raw_pnp.get("K"), "pnp.K")
        dc_raw = _assert_float_vector(raw_pnp.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]), "pnp.dist_coeffs", min_len=4, max_len=5)
        dc = dc_raw + ([0.0] if len(dc_raw) == 4 else [])
        w3 = _assert_float_matrix(raw_pnp.get("world_pts_3d"), "pnp.world_pts_3d", cols=3, min_rows=6, max_rows=MAX_CORRESPONDENCES)
        i2 = _assert_float_matrix(raw_pnp.get("image_pts_2d"), "pnp.image_pts_2d", rows=w3.shape[0], cols=2)

        Kp_inv = np.linalg.inv(Kp)
        norm_pts = np.zeros((w3.shape[0], 2), dtype=np.float64)
        has_dist = any(abs(c) > 0.0 for c in dc)
        for i in range(w3.shape[0]):
            pn = Kp_inv @ np.array([i2[i, 0], i2[i, 1], 1.0], dtype=np.float64)
            if has_dist:
                xu, yu, _, _ = _brown_conrady_undistort_norm(float(pn[0]), float(pn[1]), dc[0], dc[1], dc[2], dc[3], dc[4])
                norm_pts[i] = [xu, yu]
            else:
                norm_pts[i] = [float(pn[0]), float(pn[1])]

        R0, t0 = _pnp_dlt_init(w3, norm_pts)
        _, _, c0 = _pnp_residual_and_jacobian(Kp, R0, t0, w3, i2, dc)
        rmse0 = math.sqrt(2.0 * c0 / w3.shape[0])
        R_opt, t_opt, rmse_opt, g_norm, iters = _pnp_refine_so3_lm(Kp, R0, t0, w3, i2, dc)
        cam_center = -R_opt.T @ t_opt
        norm_in["pnp"] = {
            "K": Kp.tolist(),
            "dist_coeffs": dc,
            "world_pts_3d": w3.tolist(),
            "image_pts_2d": i2.tolist(),
        }
        res["pnp"] = {
            "R": R_opt.tolist(),
            "t": t_opt.tolist(),
            "camera_center_world": cam_center.tolist(),
            "rodrigues_rad": _so3_log(R_opt).tolist(),
            "det_R": float(np.linalg.det(R_opt)),
            "orthogonality_err": float(np.linalg.norm(R_opt.T @ R_opt - np.eye(3), ord="fro")),
            "rmse_init_px": rmse0,
            "rmse_px": rmse_opt,
            "final_grad_norm": g_norm,
            "lm_iterations": iters,
        }

    checks, residuals = _verify_pnp_homography_witness(norm_in, res)
    return _seal_action_response("pnp_and_homography_calibration", norm_in, res, checks, residuals)


# ---------------------------------------------------------------------------
# 6. Subsystem 3: Exact Zwicker EWA 3D Gaussian Splatting & Analytical Grads
# ---------------------------------------------------------------------------


def _eval_sh_basis_deg2(direction: np.ndarray) -> np.ndarray:
    """Real Spherical Harmonics basis [Y_00, Y_1,-1..1, Y_2,-2..2] on unit vector d."""
    nrm = float(np.linalg.norm(direction))
    if nrm < 1.0e-12:
        raise PhotogrammetryOracleError("Viewing direction cannot be zero.", code="DEGENERATE_DIRECTION")
    x, y, z = (direction / nrm).tolist()
    return np.array(
        [
            SH_C0,
            -SH_C1 * y,
            SH_C1 * z,
            -SH_C1 * x,
            SH_C2[0] * x * y,
            SH_C2[1] * y * z,
            SH_C2[2] * (2.0 * z * z - x * x - y * y),
            SH_C2[3] * x * z,
            SH_C2[4] * (x * x - y * y),
        ],
        dtype=np.float64,
    )


def _eval_sh_rgb(sh_coeffs: np.ndarray, direction: np.ndarray, clamp_nonneg: bool = True) -> np.ndarray:
    """Evaluate degree-0 (1x3), degree-1 (4x3), or degree-2 (9x3) SH RGB color."""
    basis = _eval_sh_basis_deg2(direction)
    n_c = sh_coeffs.shape[0]
    rgb = basis[:n_c] @ sh_coeffs + 0.5
    if clamp_nonneg:
        rgb = np.maximum(rgb, 0.0)
    return rgb


def _alpha_composite_and_grads(
    alphas: np.ndarray,
    colors: np.ndarray,
    bg_color: np.ndarray,
    target_color: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact front-to-back 3DGS alpha compositing + analytical dC/dalpha_i & dC/dc_i."""
    M = len(alphas)
    T = np.empty(M, dtype=np.float64)
    running_T = 1.0
    C = np.zeros(3, dtype=np.float64)
    for i in range(M):
        T[i] = running_T
        C += running_T * alphas[i] * colors[i]
        running_T *= 1.0 - alphas[i]
    T_final = running_T
    C += T_final * bg_color

    # Exact back-to-front suffix color C_behind[i] = color strictly behind splat i (if T_{i+1} = 1)
    # Then dC / d(alpha_i) = T_i * (c_i - C_behind[i]) — exact and division-free even at alpha_i == 1!
    dC_dalpha = np.empty((M, 3), dtype=np.float64)
    dC_dc_scalar = T * alphas  # dC_ch / dc_{i,ch} = T_i * alpha_i
    C_behind = bg_color.copy()
    for i in range(M - 1, -1, -1):
        dC_dalpha[i] = T[i] * (colors[i] - C_behind)
        C_behind = alphas[i] * colors[i] + (1.0 - alphas[i]) * C_behind

    loss_val: float | None = None
    dL_dalpha: np.ndarray | None = None
    dL_dc: np.ndarray | None = None
    if target_color is not None:
        diff = C - target_color
        loss_val = 0.5 * float(np.dot(diff, diff))
        dL_dalpha = dC_dalpha @ diff
        dL_dc = dC_dc_scalar[:, np.newaxis] * diff[np.newaxis, :]

    return {
        "color_rgb": C,
        "transmittances": T,
        "T_final": T_final,
        "dC_dalpha": dC_dalpha,
        "dC_dc_scalar": dC_dc_scalar,
        "loss": loss_val,
        "dL_dalpha": dL_dalpha,
        "dL_dc": dL_dc,
    }


def _default_3dgs_problem() -> dict[str, Any]:
    return {
        "camera": {
            "fx": 600.0,
            "fy": 600.0,
            "cx": 320.0,
            "cy": 240.0,
            "W": np.eye(3, dtype=np.float64).tolist(),
            "t": [0.0, 0.0, 0.0],
        },
        "low_pass_eps": 0.3,
        "background_rgb": [0.05, 0.05, 0.08],
        "target_rgb": [0.55, 0.42, 0.38],
        "query_pixels": [[320.0, 240.0], [326.0, 244.0]],
        "gaussians": [
            {
                "id": "g0",
                "mean": [0.02, -0.01, 3.2],
                "quaternion_wxyz": [0.96, 0.14, -0.20, 0.13],
                "scale": [0.12, 0.08, 0.05],
                "opacity": 0.65,
                "sh_coeffs": [
                    [1.10, -0.45, -0.60],
                    [0.12, 0.05, -0.04],
                    [-0.08, 0.10, 0.06],
                    [0.05, -0.07, 0.09],
                    [0.04, 0.02, -0.03],
                    [-0.02, 0.04, 0.01],
                    [0.06, -0.03, 0.02],
                    [0.03, 0.01, -0.05],
                    [-0.04, 0.05, 0.02],
                ],
            },
            {
                "id": "g1",
                "mean": [0.05, 0.03, 4.0],
                "quaternion_wxyz": [0.90, -0.22, 0.31, -0.21],
                "scale": [0.16, 0.11, 0.07],
                "opacity": 0.55,
                "sh_coeffs": [
                    [-0.50, 1.05, -0.35],
                    [-0.09, 0.14, 0.03],
                    [0.07, -0.06, 0.11],
                    [-0.04, 0.08, -0.05],
                ],
            },
            {
                "id": "g2",
                "mean": [-0.03, 0.02, 5.1],
                "quaternion_wxyz": [0.85, 0.35, 0.25, 0.30],
                "scale": [0.22, 0.15, 0.10],
                "opacity": 0.80,
                "rgb": [0.20, 0.45, 0.92],
            },
        ],
    }


def _project_single_gaussian_3dgs(
    g: Mapping[str, Any],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    W: np.ndarray,
    t_cam: np.ndarray,
    low_pass_eps: float,
) -> dict[str, Any]:
    mu = np.asarray(g["mean"], dtype=np.float64)
    R = _quat_to_rot(g["quaternion_wxyz"])
    s = np.asarray(g["scale"], dtype=np.float64)
    M = R * s[np.newaxis, :]
    Sigma3D = M @ M.T
    Sigma3D = 0.5 * (Sigma3D + Sigma3D.T)

    tc = W @ mu + t_cam
    tx, ty, tz = float(tc[0]), float(tc[1]), float(tc[2])
    if tz <= 1.0e-6:
        raise PhotogrammetryOracleError(f"Gaussian '{g['id']}' is behind/on camera plane (z_c={tz}).", code="NEGATIVE_DEPTH")

    J = np.array(
        [
            [fx / tz, 0.0, -(fx * tx) / (tz * tz)],
            [0.0, fy / tz, -(fy * ty) / (tz * tz)],
        ],
        dtype=np.float64,
    )
    JW = J @ W
    Sigma2D = JW @ Sigma3D @ JW.T + low_pass_eps * np.eye(2, dtype=np.float64)
    Sigma2D = 0.5 * (Sigma2D + Sigma2D.T)
    eigs2 = np.linalg.eigvalsh(Sigma2D)
    if float(eigs2[0]) <= 1.0e-14:
        raise PhotogrammetryOracleError(f"Projected 2D covariance for '{g['id']}' is singular.", code="SINGULAR_COVARIANCE")
    conic = np.linalg.inv(Sigma2D)
    radius_3sigma = float(3.0 * math.sqrt(float(eigs2[1])))
    mean_2d = np.array([fx * tx / tz + cx, fy * ty / tz + cy], dtype=np.float64)

    cam_center_world = -W.T @ t_cam
    view_dir = mu - cam_center_world
    view_dir /= max(float(np.linalg.norm(view_dir)), 1.0e-15)
    if g.get("sh_coeffs") is not None:
        sh_arr = np.asarray(g["sh_coeffs"], dtype=np.float64)
        rgb = _eval_sh_rgb(sh_arr, view_dir, clamp_nonneg=True)
        sh_deg = 0 if sh_arr.shape[0] == 1 else (1 if sh_arr.shape[0] == 4 else 2)
    else:
        rgb = np.asarray(g["rgb"], dtype=np.float64)
        sh_deg = -1

    return {
        "id": g["id"],
        "depth_cam_z": tz,
        "cam_pos": tc,
        "R": R,
        "Sigma3D": Sigma3D,
        "J_perspective": J,
        "Sigma2D": Sigma2D,
        "conic_inv": conic,
        "eigenvalues_2d": eigs2,
        "radius_3sigma_px": radius_3sigma,
        "mean_2d": mean_2d,
        "opacity": float(g["opacity"]),
        "rgb": rgb,
        "sh_degree": sh_deg,
        "view_dir": view_dir,
    }


def _verify_3dgs_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    cam = inputs["camera"]
    fx, fy, cx, cy = float(cam["fx"]), float(cam["fy"]), float(cam["cx"]), float(cam["cy"])
    W = np.asarray(cam["W"], dtype=np.float64)
    t_cam = np.asarray(cam["t"], dtype=np.float64)
    eps_lp = float(inputs["low_pass_eps"])
    bg = np.asarray(inputs["background_rgb"], dtype=np.float64)
    tgt = np.asarray(inputs["target_rgb"], dtype=np.float64)

    # 1. Verify covariance SPD, SO(3), perspective Jacobian FD parity, and 2D projection parity
    max_cov_err = 0.0
    max_j_fd_err = 0.0
    min_eig_3d = float("inf")
    min_eig_2d = float("inf")
    proj_map: dict[str, dict[str, Any]] = {}
    for g in inputs["gaussians"]:
        pr = _project_single_gaussian_3dgs(g, fx, fy, cx, cy, W, t_cam, eps_lp)
        proj_map[g["id"]] = pr
        min_eig_3d = min(min_eig_3d, float(np.linalg.eigvalsh(pr["Sigma3D"])[0]))
        min_eig_2d = min(min_eig_2d, float(pr["eigenvalues_2d"][0]))
        # Central finite-difference check of perspective Jacobian J at camera point tc
        tc = pr["cam_pos"]
        h = 1.0e-6
        J_fd = np.zeros((2, 3), dtype=np.float64)
        for k in range(3):
            tp = tc.copy()
            tm = tc.copy()
            tp[k] += h
            tm[k] -= h
            up = np.array([fx * tp[0] / tp[2] + cx, fy * tp[1] / tp[2] + cy])
            um = np.array([fx * tm[0] / tm[2] + cx, fy * tm[1] / tm[2] + cy])
            J_fd[:, k] = (up - um) / (2.0 * h)
        rel_j = float(np.linalg.norm(pr["J_perspective"] - J_fd, ord="fro")) / max(float(np.linalg.norm(pr["J_perspective"], ord="fro")), 1.0)
        max_j_fd_err = max(max_j_fd_err, rel_j)

    splats_out = result["sorted_splats"]
    depths = [float(s["depth_cam_z"]) for s in splats_out]
    depth_sorted = all(depths[i] <= depths[i + 1] + 1.0e-12 for i in range(len(depths) - 1))
    for s_out in splats_out:
        pr = proj_map[s_out["id"]]
        s3_err = float(np.linalg.norm(pr["Sigma3D"] - np.asarray(s_out["sigma_3d"], dtype=np.float64), ord="fro"))
        s2_err = float(np.linalg.norm(pr["Sigma2D"] - np.asarray(s_out["sigma_2d"], dtype=np.float64), ord="fro"))
        c_err = float(np.linalg.norm(pr["rgb"] - np.asarray(s_out["color_rgb"], dtype=np.float64)))
        max_cov_err = max(max_cov_err, s3_err, s2_err, c_err)

    # 2. Verify alpha compositing, partition of unity, AND central finite-difference gradients < 1e-7!
    max_part_unity_err = 0.0
    max_comp_parity_err = 0.0
    max_grad_alpha_fd_err = 0.0
    max_grad_color_fd_err = 0.0
    max_grad_mu_fd_err = 0.0
    h_fd = 1.0e-6

    for pix_res in result["pixel_evaluations"]:
        uv = np.asarray(pix_res["pixel"], dtype=np.float64)
        # Recompute effective alphas and composited RGB directly from raw inputs
        re_alphas = np.empty(len(splats_out), dtype=np.float64)
        for idx_s, s_out in enumerate(splats_out):
            pr = proj_map[s_out["id"]]
            d_xy = uv - pr["mean_2d"]
            re_alphas[idx_s] = pr["opacity"] * math.exp(-0.5 * float(d_xy @ (pr["conic_inv"] @ d_xy)))
        colors = np.array([proj_map[s["id"]]["rgb"] for s in splats_out], dtype=np.float64)
        comp_re = _alpha_composite_and_grads(re_alphas, colors, bg, tgt)
        max_comp_parity_err = max(
            max_comp_parity_err,
            float(np.max(np.abs(re_alphas - np.asarray(pix_res["effective_alphas"], dtype=np.float64)))),
            float(np.max(np.abs(comp_re["color_rgb"] - np.asarray(pix_res["composited_rgb"], dtype=np.float64)))),
        )
        alphas = re_alphas
        T_arr = comp_re["transmittances"]
        T_fin = float(comp_re["T_final"])
        part_sum = float(np.sum(T_arr * alphas) + T_fin)
        max_part_unity_err = max(max_part_unity_err, abs(part_sum - 1.0))

        dC_da_rep = np.asarray(pix_res["dC_dalpha"], dtype=np.float64)
        dC_dc_rep = np.asarray(pix_res["dC_dc_scalar"], dtype=np.float64)

        # Central FD for dC/dalpha_i and dC/dc_i
        for i in range(len(alphas)):
            ap = alphas.copy()
            am = alphas.copy()
            ap[i] += h_fd
            am[i] -= h_fd
            Cp = _alpha_composite_and_grads(ap, colors, bg)["color_rgb"]
            Cm = _alpha_composite_and_grads(am, colors, bg)["color_rgb"]
            fd_da = (Cp - Cm) / (2.0 * h_fd)
            max_grad_alpha_fd_err = max(max_grad_alpha_fd_err, float(np.max(np.abs(dC_da_rep[i] - fd_da))))

            for ch in range(3):
                cp_m = colors.copy()
                cm_m = colors.copy()
                cp_m[i, ch] += h_fd
                cm_m[i, ch] -= h_fd
                Ccp = _alpha_composite_and_grads(alphas, cp_m, bg)["color_rgb"]
                Ccm = _alpha_composite_and_grads(alphas, cm_m, bg)["color_rgb"]
                fd_dc = (Ccp[ch] - Ccm[ch]) / (2.0 * h_fd)
                max_grad_color_fd_err = max(max_grad_color_fd_err, abs(float(dC_dc_rep[i]) - float(fd_dc)))

        # Central FD for dL/dmu'_i
        dL_dmu_rep = np.asarray(pix_res["dL_dmean_2d"], dtype=np.float64)
        opacities = np.array([proj_map[s["id"]]["opacity"] for s in splats_out], dtype=np.float64)
        means_2d = np.array([proj_map[s["id"]]["mean_2d"] for s in splats_out], dtype=np.float64)
        conics = [proj_map[s["id"]]["conic_inv"] for s in splats_out]

        def _loss_from_means(m2_mat: np.ndarray) -> float:
            al = np.empty(len(splats_out), dtype=np.float64)
            for idx_s in range(len(splats_out)):
                d_xy = uv - m2_mat[idx_s]
                q_val = float(d_xy @ (conics[idx_s] @ d_xy))
                al[idx_s] = opacities[idx_s] * math.exp(-0.5 * q_val)
            comp = _alpha_composite_and_grads(al, colors, bg, tgt)
            return float(comp["loss"])

        for i in range(len(splats_out)):
            for k in range(2):
                mp = means_2d.copy()
                mm = means_2d.copy()
                mp[i, k] += h_fd
                mm[i, k] -= h_fd
                fd_m = (_loss_from_means(mp) - _loss_from_means(mm)) / (2.0 * h_fd)
                max_grad_mu_fd_err = max(max_grad_mu_fd_err, abs(float(dL_dmu_rep[i, k]) - fd_m))

    checks = {
        "covariance_3d_and_2d_spd": min_eig_3d > 0.0 and min_eig_2d > 0.0,
        "projection_and_sh_recomputation_parity": max_cov_err < 1.0e-11 and max_comp_parity_err < 1.0e-11 and depth_sorted,
        "perspective_jacobian_fd_parity": max_j_fd_err < 1.0e-7,
        "transmittance_partition_of_unity": max_part_unity_err < 1.0e-13,
        "analytical_dC_dalpha_fd_parity": max_grad_alpha_fd_err < 1.0e-7,
        "analytical_dC_dc_fd_parity": max_grad_color_fd_err < 1.0e-7,
        "analytical_dL_dmean2d_fd_parity": max_grad_mu_fd_err < 1.0e-7,
    }
    residuals = {
        "min_eig_sigma3d": min_eig_3d,
        "min_eig_sigma2d": min_eig_2d,
        "projection_sh_parity_err": max_cov_err,
        "compositing_parity_err": max_comp_parity_err,
        "perspective_jacobian_fd_rel_err": max_j_fd_err,
        "transmittance_partition_unity_err": max_part_unity_err,
        "dC_dalpha_fd_max_err": max_grad_alpha_fd_err,
        "dC_dc_fd_max_err": max_grad_color_fd_err,
        "dL_dmean2d_fd_max_err": max_grad_mu_fd_err,
    }
    return checks, residuals


def solve_gaussian_splatting_3dgs(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 3: Exact Zwicker EWA 3DGS forward projection, SH RGB, alpha-compositing & analytical gradients."""
    allowed = frozenset({"camera", "gaussians", "query_pixels", "low_pass_eps", "background_rgb", "target_rgb"})
    _assert_allowed_keys(params, allowed, "gaussian_splatting_3dgs")

    defaults = _default_3dgs_problem()
    raw_cam = params.get("camera", defaults["camera"])
    if not isinstance(raw_cam, Mapping):
        raise PhotogrammetryOracleError("camera must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(raw_cam, frozenset({"fx", "fy", "cx", "cy", "W", "t"}), "camera")
    fx = _assert_strict_float(raw_cam.get("fx", 600.0), "camera.fx", strictly_gt=0.0, hi=1e7)
    fy = _assert_strict_float(raw_cam.get("fy", fx), "camera.fy", strictly_gt=0.0, hi=1e7)
    cx = _assert_strict_float(raw_cam.get("cx", 320.0), "camera.cx", lo=-1e6, hi=1e6)
    cy = _assert_strict_float(raw_cam.get("cy", 240.0), "camera.cy", lo=-1e6, hi=1e6)
    W = _assert_rotation_matrix(raw_cam.get("W", np.eye(3).tolist()), "camera.W")
    t_cam = np.array(_assert_float_vector(raw_cam.get("t", [0.0, 0.0, 0.0]), "camera.t", length=3), dtype=np.float64)

    low_pass_eps = _assert_strict_float(params.get("low_pass_eps", 0.3), "low_pass_eps", lo=0.0, hi=100.0)
    bg_rgb = np.array(_assert_float_vector(params.get("background_rgb", defaults["background_rgb"]), "background_rgb", length=3, lo=0.0, hi=1.0), dtype=np.float64)
    tgt_rgb = np.array(_assert_float_vector(params.get("target_rgb", defaults["target_rgb"]), "target_rgb", length=3, lo=0.0, hi=1.0), dtype=np.float64)

    raw_gs = params.get("gaussians", defaults["gaussians"])
    if not isinstance(raw_gs, (list, tuple)) or not (1 <= len(raw_gs) <= MAX_GAUSSIANS):
        raise PhotogrammetryOracleError(f"gaussians must contain 1..{MAX_GAUSSIANS} entries.", code="INVALID_SHAPE")

    norm_gs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    g_allowed = frozenset({"id", "mean", "quaternion_wxyz", "scale", "opacity", "rgb", "sh_coeffs"})
    for idx, rg in enumerate(raw_gs):
        if not isinstance(rg, Mapping):
            raise PhotogrammetryOracleError(f"gaussians[{idx}] must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(rg, g_allowed, f"gaussians[{idx}]")
        gid = _assert_strict_str(rg.get("id", f"g{idx}"), f"gaussians[{idx}].id")
        if gid in seen_ids:
            raise PhotogrammetryOracleError(f"Duplicate Gaussian id '{gid}'.", code="DUPLICATE_ID")
        seen_ids.add(gid)
        mean = _assert_float_vector(rg.get("mean"), f"gaussians[{idx}].mean", length=3)
        quat = _assert_float_vector(rg.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0]), f"gaussians[{idx}].quaternion_wxyz", length=4)
        scale = _assert_float_vector(rg.get("scale"), f"gaussians[{idx}].scale", length=3, strictly_gt=0.0, hi=1e4)
        opacity = _assert_strict_float(rg.get("opacity", 0.5), f"gaussians[{idx}].opacity", lo=0.0, hi=1.0)
        sh_coeffs: list[list[float]] | None = None
        rgb_in: list[float] | None = None
        if rg.get("sh_coeffs") is not None:
            sh_mat = _assert_float_matrix(rg["sh_coeffs"], f"gaussians[{idx}].sh_coeffs", cols=3)
            if sh_mat.shape[0] not in (1, 4, 9):
                raise PhotogrammetryOracleError(
                    f"gaussians[{idx}].sh_coeffs must have 1 (deg-0), 4 (deg-1), or 9 (deg-2) rows.",
                    code="INVALID_SHAPE",
                )
            sh_coeffs = sh_mat.tolist()
        else:
            rgb_in = _assert_float_vector(rg.get("rgb", [0.8, 0.5, 0.3]), f"gaussians[{idx}].rgb", length=3, lo=0.0, hi=10.0)
        norm_gs.append(
            {
                "id": gid,
                "mean": mean,
                "quaternion_wxyz": quat,
                "scale": scale,
                "opacity": opacity,
                "rgb": rgb_in,
                "sh_coeffs": sh_coeffs,
            }
        )

    raw_pix = params.get("query_pixels", defaults["query_pixels"])
    q_pix = _assert_float_matrix(raw_pix, "query_pixels", cols=2, min_rows=1, max_rows=MAX_QUERY_PIXELS)

    # Project and depth-sort front-to-back
    projected = [_project_single_gaussian_3dgs(g, fx, fy, cx, cy, W, t_cam, low_pass_eps) for g in norm_gs]
    projected.sort(key=lambda item: (item["depth_cam_z"], item["id"]))

    sorted_splats_out = [
        {
            "id": p["id"],
            "depth_cam_z": p["depth_cam_z"],
            "mean_2d": p["mean_2d"].tolist(),
            "sigma_3d": p["Sigma3D"].tolist(),
            "jacobian_perspective_2x3": p["J_perspective"].tolist(),
            "sigma_2d": p["Sigma2D"].tolist(),
            "conic_inv_2x2": p["conic_inv"].tolist(),
            "eigenvalues_2d": p["eigenvalues_2d"].tolist(),
            "radius_3sigma_px": p["radius_3sigma_px"],
            "opacity": p["opacity"],
            "color_rgb": p["rgb"].tolist(),
            "sh_degree": p["sh_degree"],
        }
        for p in projected
    ]

    colors_mat = np.array([p["rgb"] for p in projected], dtype=np.float64)
    pixel_evals: list[dict[str, Any]] = []
    for pidx in range(q_pix.shape[0]):
        uv = q_pix[pidx]
        weights = np.empty(len(projected), dtype=np.float64)
        alphas = np.empty(len(projected), dtype=np.float64)
        for i, p in enumerate(projected):
            d_xy = uv - p["mean_2d"]
            mahal_sq = float(d_xy @ (p["conic_inv"] @ d_xy))
            g_w = math.exp(-0.5 * mahal_sq)
            weights[i] = g_w
            alphas[i] = p["opacity"] * g_w
        comp = _alpha_composite_and_grads(alphas, colors_mat, bg_rgb, tgt_rgb)
        dL_da = comp["dL_dalpha"]
        dL_do = dL_da * weights
        dL_dmu = np.zeros((len(projected), 2), dtype=np.float64)
        for i, p in enumerate(projected):
            # alpha_i = o_i * exp(-0.5 (uv - mu_i)^T conic (uv - mu_i))
            # d(alpha_i)/d(mu_i) = alpha_i * conic @ (uv - mu_i)
            dL_dmu[i] = float(dL_da[i]) * alphas[i] * (p["conic_inv"] @ (uv - p["mean_2d"]))

        pixel_evals.append(
            {
                "pixel": uv.tolist(),
                "gaussian_weights": weights.tolist(),
                "effective_alphas": alphas.tolist(),
                "transmittances": comp["transmittances"].tolist(),
                "final_transmittance": comp["T_final"],
                "composited_rgb": comp["color_rgb"].tolist(),
                "l2_loss_vs_target": comp["loss"],
                "dC_dalpha": comp["dC_dalpha"].tolist(),
                "dC_dc_scalar": comp["dC_dc_scalar"].tolist(),
                "dL_dalpha": dL_da.tolist(),
                "dL_dc": comp["dL_dc"].tolist(),
                "dL_dopacity": dL_do.tolist(),
                "dL_dmean_2d": dL_dmu.tolist(),
            }
        )

    normalized_inputs = {
        "camera": {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "W": W.tolist(), "t": t_cam.tolist()},
        "low_pass_eps": low_pass_eps,
        "background_rgb": bg_rgb.tolist(),
        "target_rgb": tgt_rgb.tolist(),
        "query_pixels": q_pix.tolist(),
        "gaussians": norm_gs,
    }
    result = {
        "num_gaussians": len(projected),
        "sorted_splats": sorted_splats_out,
        "pixel_evaluations": pixel_evals,
    }
    checks, residuals = _verify_3dgs_witness(normalized_inputs, result)
    return _seal_action_response("gaussian_splatting_3dgs", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 7. Subsystem 4: Paraxial ABCD Ray-Transfer Matrices, DoF, 3D Snell & Fresnel
# ---------------------------------------------------------------------------


def _abcd_element_matrix(el: Mapping[str, Any]) -> tuple[np.ndarray, float, float]:
    """Return (2x2 ABCD matrix, n_in, n_out) for one paraxial optical element."""
    kind = str(el["type"])
    if kind == "free_space":
        d = float(el["d"])
        n = float(el.get("n", 1.0))
        return np.array([[1.0, d], [0.0, 1.0]], dtype=np.float64), n, n
    if kind == "thin_lens":
        f = float(el["f"])
        return np.array([[1.0, 0.0], [-1.0 / f, 1.0]], dtype=np.float64), 1.0, 1.0
    if kind == "curved_mirror":
        R = float(el["R"])
        return np.array([[1.0, 0.0], [-2.0 / R, 1.0]], dtype=np.float64), 1.0, 1.0
    if kind == "flat_interface":
        n1, n2 = float(el["n1"]), float(el["n2"])
        return np.array([[1.0, 0.0], [0.0, n1 / n2]], dtype=np.float64), n1, n2
    if kind == "spherical_interface":
        n1, n2, R = float(el["n1"]), float(el["n2"]), float(el["R"])
        return np.array([[1.0, 0.0], [(n1 - n2) / (n2 * R), n1 / n2]], dtype=np.float64), n1, n2
    if kind == "thick_lens":
        n_l = float(el["n_lens"])
        n_m = float(el.get("n_med", 1.0))
        R1, R2, d = float(el["R1"]), float(el["R2"]), float(el["d"])
        M1 = np.array([[1.0, 0.0], [(n_m - n_l) / (n_l * R1), n_m / n_l]], dtype=np.float64)
        Md = np.array([[1.0, d], [0.0, 1.0]], dtype=np.float64)
        M2 = np.array([[1.0, 0.0], [(n_l - n_m) / (n_m * R2), n_l / n_m]], dtype=np.float64)
        return M2 @ Md @ M1, n_m, n_m
    if kind == "grin":
        g, L = float(el["g"]), float(el["L"])
        n0 = float(el.get("n0", 1.5))
        cg, sg = math.cos(g * L), math.sin(g * L)
        return np.array([[cg, sg / g], [-g * sg, cg]], dtype=np.float64), n0, n0
    raise PhotogrammetryOracleError(f"Unsupported ABCD element type: {kind!r}.", code="INVALID_CHOICE")


def _snell_fresnel_3d(
    d_in: np.ndarray,
    normal: np.ndarray,
    n1: float,
    n2: float,
) -> dict[str, Any]:
    """Exact 3D vector reflection, Snell refraction & TE/TM Fresnel reflectance/transmittance."""
    di = d_in / max(float(np.linalg.norm(d_in)), 1.0e-15)
    n = normal / max(float(np.linalg.norm(normal)), 1.0e-15)
    cos_i = -float(np.dot(di, n))
    if cos_i < 0.0:
        n = -n
        cos_i = -cos_i
    cos_i = min(1.0, max(0.0, cos_i))
    sin_i = math.sqrt(max(0.0, 1.0 - cos_i * cos_i))
    theta_i = math.acos(cos_i)

    # Specular reflection
    d_refl = di + 2.0 * cos_i * n
    d_refl /= max(float(np.linalg.norm(d_refl)), 1.0e-15)

    brewster_rad = math.atan2(n2, n1)
    tir_critical_rad = math.asin(n2 / n1) if n1 > n2 else None

    eta = n1 / n2
    sin_t_sq = (eta * sin_i) ** 2
    tir = sin_t_sq > 1.0 + 1.0e-15

    if tir:
        d_refr = None
        theta_t = None
        cos_t = 0.0
        Rs = Rp = R_unpol = 1.0
        Ts = Tp = T_unpol = 0.0
    else:
        cos_t = math.sqrt(max(0.0, 1.0 - sin_t_sq))
        theta_t = math.acos(min(1.0, cos_t))
        d_refr_v = eta * di + (eta * cos_i - cos_t) * n
        d_refr_v /= max(float(np.linalg.norm(d_refr_v)), 1.0e-15)
        d_refr = d_refr_v.tolist()

        denom_s = n1 * cos_i + n2 * cos_t
        denom_p = n2 * cos_i + n1 * cos_t
        rs = (n1 * cos_i - n2 * cos_t) / denom_s
        rp = (n2 * cos_i - n1 * cos_t) / denom_p
        ts = (2.0 * n1 * cos_i) / denom_s
        tp = (2.0 * n1 * cos_i) / denom_p
        Rs = rs * rs
        Rp = rp * rp
        factor = (n2 * cos_t) / max(n1 * cos_i, 1.0e-30) if cos_i > 1.0e-15 else 0.0
        Ts = factor * ts * ts
        Tp = factor * tp * tp
        R_unpol = 0.5 * (Rs + Rp)
        T_unpol = 0.5 * (Ts + Tp)

    return {
        "incident_dir": di.tolist(),
        "surface_normal": n.tolist(),
        "n1": n1,
        "n2": n2,
        "theta_i_rad": theta_i,
        "theta_i_deg": math.degrees(theta_i),
        "theta_t_rad": theta_t,
        "theta_t_deg": math.degrees(theta_t) if theta_t is not None else None,
        "reflected_dir": d_refl.tolist(),
        "refracted_dir": d_refr,
        "total_internal_reflection": tir,
        "brewster_angle_rad": brewster_rad,
        "brewster_angle_deg": math.degrees(brewster_rad),
        "tir_critical_angle_rad": tir_critical_rad,
        "tir_critical_angle_deg": math.degrees(tir_critical_rad) if tir_critical_rad is not None else None,
        "R_s_TE": Rs,
        "T_s_TE": Ts,
        "R_p_TM": Rp,
        "T_p_TM": Tp,
        "R_unpolarized": R_unpol,
        "T_unpolarized": T_unpol,
    }


def _default_abcd_snell_problem() -> dict[str, Any]:
    return {
        "abcd_elements": [
            {"type": "free_space", "d": 20.0},
            {"type": "thick_lens", "n_lens": 1.5168, "n_med": 1.0, "R1": 60.0, "R2": -80.0, "d": 8.0},
            {"type": "free_space", "d": 15.0},
        ],
        "input_ray": [5.0, 0.02],
        "dof_params": {
            "focal_length_mm": 50.0,
            "aperture_diameter_mm": 17.857142857142858,  # f/2.8
            "focus_distance_mm": 3000.0,
            "coc_mm": 0.03,
        },
        "snell_fresnel": {
            "incident_dir": [0.5, 0.0, -math.sqrt(0.75)],
            "surface_normal": [0.0, 0.0, 1.0],
            "n1": 1.0,
            "n2": 1.5168,
        },
    }


def _verify_abcd_snell_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, Any] = {}

    if inputs.get("abcd_elements") is not None:
        M_acc = np.eye(2, dtype=np.float64)
        n_in_sys = 1.0
        n_out_sys = 1.0
        for idx, el in enumerate(inputs["abcd_elements"]):
            Me, n1_e, n2_e = _abcd_element_matrix(el)
            if idx == 0:
                n_in_sys = n1_e
            n_out_sys = n2_e
            M_acc = Me @ M_acc
        M_rep = np.asarray(result["abcd"]["M_system"], dtype=np.float64)
        mat_err = float(np.linalg.norm(M_acc - M_rep, ord="fro"))
        det_m = float(M_rep[0, 0] * M_rep[1, 1] - M_rep[0, 1] * M_rep[1, 0])
        expected_det = float(result["abcd"]["expected_det_n1_over_n2"])
        unimod_err = abs(det_m - expected_det)
        ray_in = np.asarray(inputs["input_ray"], dtype=np.float64)
        ray_out_re = M_acc @ ray_in
        ray_err = float(np.linalg.norm(ray_out_re - np.asarray(result["abcd"]["output_ray"], dtype=np.float64)))
        checks["abcd_cascade_and_unimodularity"] = mat_err < 1.0e-12 and unimod_err < 1.0e-12 and ray_err < 1.0e-12
        residuals["abcd_det_err"] = unimod_err
        residuals["abcd_matrix_parity_err"] = mat_err

    if inputs.get("dof_params") is not None:
        dp = inputs["dof_params"]
        dout = result["depth_of_field"]
        f = float(dp["focal_length_mm"])
        D = float(dp["aperture_diameter_mm"])
        s = float(dp["focus_distance_mm"])
        c = float(dp["coc_mm"])
        N_exp = f / D
        H_exp = (f * f) / (N_exp * c) + f
        Dn_exp = (s * (H_exp - f)) / (H_exp + s - 2.0 * f)
        dof_err = max(abs(N_exp - float(dout["f_number"])), abs(H_exp - float(dout["hyperfocal_mm"])), abs(Dn_exp - float(dout["near_limit_mm"])))
        if s < H_exp:
            Df_exp = (s * (H_exp - f)) / (H_exp - s)
            dof_err = max(dof_err, abs(Df_exp - float(dout["far_limit_mm"])))
        checks["dof_and_hyperfocal_exact"] = dof_err < 1.0e-10
        residuals["dof_formula_err"] = dof_err

    if inputs.get("snell_fresnel") is not None:
        sf_in = inputs["snell_fresnel"]
        sf_out = result["snell_fresnel"]
        n1, n2 = float(sf_in["n1"]), float(sf_in["n2"])
        di = np.asarray(sf_out["incident_dir"], dtype=np.float64)
        nv = np.asarray(sf_out["surface_normal"], dtype=np.float64)
        dr = np.asarray(sf_out["reflected_dir"], dtype=np.float64)
        refl_norm_err = abs(float(np.linalg.norm(dr)) - 1.0)
        refl_angle_err = abs(float(np.dot(dr, nv)) - (-float(np.dot(di, nv))))

        energy_s_err = abs(float(sf_out["R_s_TE"]) + float(sf_out["T_s_TE"]) - 1.0)
        energy_p_err = abs(float(sf_out["R_p_TM"]) + float(sf_out["T_p_TM"]) - 1.0)

        # Independently check Brewster Rp == 0 at exact Brewster angle
        th_b = math.atan2(n2, n1)
        di_b = np.array([math.sin(th_b), 0.0, -math.cos(th_b)], dtype=np.float64)
        sf_b = _snell_fresnel_3d(di_b, np.array([0.0, 0.0, 1.0]), n1, n2)
        brewster_rp = float(sf_b["R_p_TM"])

        snell_law_err = 0.0
        coplanarity_err = 0.0
        refr_norm_err = 0.0
        if not sf_out["total_internal_reflection"]:
            dt = np.asarray(sf_out["refracted_dir"], dtype=np.float64)
            refr_norm_err = abs(float(np.linalg.norm(dt)) - 1.0)
            sin_i = float(np.linalg.norm(np.cross(di, nv)))
            sin_t = float(np.linalg.norm(np.cross(dt, nv)))
            snell_law_err = abs(n1 * sin_i - n2 * sin_t)
            coplanarity_err = abs(float(np.linalg.det(np.column_stack([di, nv, dt]))))

        sf_re = _snell_fresnel_3d(
            np.asarray(sf_in["incident_dir"], dtype=np.float64),
            np.asarray(sf_in["surface_normal"], dtype=np.float64),
            n1,
            n2,
        )
        sf_parity = max(
            abs(float(sf_re["R_s_TE"]) - float(sf_out["R_s_TE"])),
            abs(float(sf_re["T_s_TE"]) - float(sf_out["T_s_TE"])),
            abs(float(sf_re["R_p_TM"]) - float(sf_out["R_p_TM"])),
            abs(float(sf_re["T_p_TM"]) - float(sf_out["T_p_TM"])),
        )
        checks["snell_vector_law_and_coplanarity"] = (
            refl_norm_err < 1.0e-12
            and refl_angle_err < 1.0e-12
            and refr_norm_err < 1.0e-12
            and snell_law_err < 1.0e-12
            and coplanarity_err < 1.0e-12
            and bool(sf_re["total_internal_reflection"]) == bool(sf_out["total_internal_reflection"])
        )
        checks["fresnel_energy_conservation_and_brewster_zero"] = (
            energy_s_err < 1.0e-13 and energy_p_err < 1.0e-13 and brewster_rp < 1.0e-14 and sf_parity < 1.0e-12
        )
        residuals["snell_law_err"] = snell_law_err
        residuals["snell_coplanarity_err"] = coplanarity_err
        residuals["fresnel_Rs_plus_Ts_err"] = energy_s_err
        residuals["fresnel_Rp_plus_Tp_err"] = energy_p_err
        residuals["fresnel_recompute_parity_err"] = sf_parity
        residuals["brewster_Rp_residual"] = brewster_rp

    return checks, residuals


def solve_optical_raytracing_abcd_and_snell(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 4: Paraxial ABCD cascade, focal/principal planes, DoF, 3D Snell & Fresnel."""
    allowed = frozenset({"abcd_elements", "input_ray", "dof_params", "snell_fresnel"})
    _assert_allowed_keys(params, allowed, "optical_raytracing_abcd_and_snell")

    defaults = _default_abcd_snell_problem()
    use_defaults = all(params.get(k) is None for k in allowed)

    norm_in: dict[str, Any] = {
        "abcd_elements": None,
        "input_ray": None,
        "dof_params": None,
        "snell_fresnel": None,
    }
    res: dict[str, Any] = {
        "abcd": None,
        "depth_of_field": None,
        "snell_fresnel": None,
    }

    # 1. ABCD cascade
    raw_els = defaults["abcd_elements"] if use_defaults else params.get("abcd_elements")
    if raw_els is not None:
        if not isinstance(raw_els, (list, tuple)) or not (1 <= len(raw_els) <= MAX_ABCD_ELEMENTS):
            raise PhotogrammetryOracleError(f"abcd_elements must contain 1..{MAX_ABCD_ELEMENTS} elements.", code="INVALID_SHAPE")
        parsed_els: list[dict[str, Any]] = []
        M_sys = np.eye(2, dtype=np.float64)
        det_prod = 1.0
        for idx, rel in enumerate(raw_els):
            if not isinstance(rel, Mapping):
                raise PhotogrammetryOracleError(f"abcd_elements[{idx}] must be a dict.", code="INVALID_TYPE")
            el_type = _assert_strict_str(
                rel.get("type"),
                f"abcd_elements[{idx}].type",
                choices=("free_space", "thin_lens", "curved_mirror", "flat_interface", "spherical_interface", "thick_lens", "grin"),
                lower=True,
            )
            pel: dict[str, Any] = {"type": el_type}
            if el_type == "free_space":
                _assert_allowed_keys(rel, frozenset({"type", "d", "n"}), f"abcd_elements[{idx}]")
                pel["d"] = _assert_strict_float(rel.get("d"), f"abcd_elements[{idx}].d", lo=0.0, hi=1e7)
                if "n" in rel:
                    pel["n"] = _assert_strict_float(rel["n"], f"abcd_elements[{idx}].n", strictly_gt=0.0, hi=10.0)
            elif el_type == "thin_lens":
                _assert_allowed_keys(rel, frozenset({"type", "f"}), f"abcd_elements[{idx}]")
                f_val = _assert_strict_float(rel.get("f"), f"abcd_elements[{idx}].f", lo=-1e7, hi=1e7)
                if abs(f_val) < 1.0e-12:
                    raise PhotogrammetryOracleError("thin_lens focal length f cannot be zero.", code="OUT_OF_RANGE")
                pel["f"] = f_val
            elif el_type == "curved_mirror":
                _assert_allowed_keys(rel, frozenset({"type", "R"}), f"abcd_elements[{idx}]")
                R_val = _assert_strict_float(rel.get("R"), f"abcd_elements[{idx}].R", lo=-1e7, hi=1e7)
                if abs(R_val) < 1.0e-12:
                    raise PhotogrammetryOracleError("curved_mirror radius R cannot be zero.", code="OUT_OF_RANGE")
                pel["R"] = R_val
            elif el_type == "flat_interface":
                _assert_allowed_keys(rel, frozenset({"type", "n1", "n2"}), f"abcd_elements[{idx}]")
                pel["n1"] = _assert_strict_float(rel.get("n1"), f"abcd_elements[{idx}].n1", strictly_gt=0.0, hi=10.0)
                pel["n2"] = _assert_strict_float(rel.get("n2"), f"abcd_elements[{idx}].n2", strictly_gt=0.0, hi=10.0)
            elif el_type == "spherical_interface":
                _assert_allowed_keys(rel, frozenset({"type", "n1", "n2", "R"}), f"abcd_elements[{idx}]")
                pel["n1"] = _assert_strict_float(rel.get("n1"), f"abcd_elements[{idx}].n1", strictly_gt=0.0, hi=10.0)
                pel["n2"] = _assert_strict_float(rel.get("n2"), f"abcd_elements[{idx}].n2", strictly_gt=0.0, hi=10.0)
                R_val = _assert_strict_float(rel.get("R"), f"abcd_elements[{idx}].R", lo=-1e7, hi=1e7)
                if abs(R_val) < 1.0e-12:
                    raise PhotogrammetryOracleError("spherical_interface radius R cannot be zero.", code="OUT_OF_RANGE")
                pel["R"] = R_val
            elif el_type == "thick_lens":
                _assert_allowed_keys(rel, frozenset({"type", "n_lens", "n_med", "R1", "R2", "d"}), f"abcd_elements[{idx}]")
                pel["n_lens"] = _assert_strict_float(rel.get("n_lens"), f"abcd_elements[{idx}].n_lens", strictly_gt=0.0, hi=10.0)
                pel["n_med"] = _assert_strict_float(rel.get("n_med", 1.0), f"abcd_elements[{idx}].n_med", strictly_gt=0.0, hi=10.0)
                R1 = _assert_strict_float(rel.get("R1"), f"abcd_elements[{idx}].R1", lo=-1e7, hi=1e7)
                R2 = _assert_strict_float(rel.get("R2"), f"abcd_elements[{idx}].R2", lo=-1e7, hi=1e7)
                if abs(R1) < 1.0e-12 or abs(R2) < 1.0e-12:
                    raise PhotogrammetryOracleError("thick_lens radii R1, R2 cannot be zero.", code="OUT_OF_RANGE")
                pel["R1"] = R1
                pel["R2"] = R2
                pel["d"] = _assert_strict_float(rel.get("d"), f"abcd_elements[{idx}].d", lo=0.0, hi=1e6)
            elif el_type == "grin":
                _assert_allowed_keys(rel, frozenset({"type", "g", "L", "n0"}), f"abcd_elements[{idx}]")
                pel["g"] = _assert_strict_float(rel.get("g"), f"abcd_elements[{idx}].g", strictly_gt=0.0, hi=1e4)
                pel["L"] = _assert_strict_float(rel.get("L"), f"abcd_elements[{idx}].L", lo=0.0, hi=1e6)
                pel["n0"] = _assert_strict_float(rel.get("n0", 1.5), f"abcd_elements[{idx}].n0", strictly_gt=0.0, hi=10.0)

            Me, n1_e, n2_e = _abcd_element_matrix(pel)
            det_prod *= n1_e / n2_e
            M_sys = Me @ M_sys
            parsed_els.append(pel)

        ray_in = np.array(_assert_float_vector(params.get("input_ray", defaults["input_ray"]), "input_ray", length=2), dtype=np.float64)
        ray_out = M_sys @ ray_in
        A, B, C, D = float(M_sys[0, 0]), float(M_sys[0, 1]), float(M_sys[1, 0]), float(M_sys[1, 1])
        det_m = A * D - B * C
        afocal = abs(C) < 1.0e-12
        cardinals: dict[str, Any]
        if afocal:
            cardinals = {
                "afocal": True,
                "angular_magnification": D,
                "transverse_magnification": A,
                "effective_focal_length": None,
                "back_focal_length": None,
                "front_focal_length": None,
                "principal_plane_H1_offset": None,
                "principal_plane_H2_offset": None,
            }
        else:
            cardinals = {
                "afocal": False,
                "effective_focal_length": -1.0 / C,
                "front_effective_focal_length": -det_prod / C,
                "back_focal_length": -A / C,
                "front_focal_length": -D / C,
                "principal_plane_H1_offset": (D - det_prod) / C,
                "principal_plane_H2_offset": (1.0 - A) / C,
            }
        norm_in["abcd_elements"] = parsed_els
        norm_in["input_ray"] = ray_in.tolist()
        res["abcd"] = {
            "M_system": M_sys.tolist(),
            "A": A,
            "B": B,
            "C": C,
            "D": D,
            "det_M": det_m,
            "expected_det_n1_over_n2": det_prod,
            "unimodularity_err": abs(det_m - det_prod),
            "output_ray": ray_out.tolist(),
            "cardinal_points": cardinals,
        }

    # 2. Depth of Field & Hyperfocal Distance
    raw_dof = defaults["dof_params"] if use_defaults else params.get("dof_params")
    if raw_dof is not None:
        if not isinstance(raw_dof, Mapping):
            raise PhotogrammetryOracleError("dof_params must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_dof, frozenset({"focal_length_mm", "aperture_diameter_mm", "f_number", "focus_distance_mm", "coc_mm"}), "dof_params")
        f_mm = _assert_strict_float(raw_dof.get("focal_length_mm", 50.0), "dof_params.focal_length_mm", strictly_gt=0.0, hi=1e6)
        if raw_dof.get("aperture_diameter_mm") is not None:
            D_mm = _assert_strict_float(raw_dof["aperture_diameter_mm"], "dof_params.aperture_diameter_mm", strictly_gt=0.0, hi=1e6)
            N_f = f_mm / D_mm
        else:
            N_f = _assert_strict_float(raw_dof.get("f_number", 2.8), "dof_params.f_number", strictly_gt=0.0, hi=1e4)
            D_mm = f_mm / N_f
        s_mm = _assert_strict_float(raw_dof.get("focus_distance_mm", 3000.0), "dof_params.focus_distance_mm", strictly_gt=f_mm, hi=1e10)
        coc_mm = _assert_strict_float(raw_dof.get("coc_mm", 0.03), "dof_params.coc_mm", strictly_gt=0.0, hi=100.0)

        H_mm = (f_mm * f_mm) / (N_f * coc_mm) + f_mm
        Dn_mm = (s_mm * (H_mm - f_mm)) / (H_mm + s_mm - 2.0 * f_mm)
        far_inf = s_mm >= H_mm
        Df_mm = None if far_inf else (s_mm * (H_mm - f_mm)) / (H_mm - s_mm)
        total_dof = None if far_inf else (Df_mm - Dn_mm)
        norm_in["dof_params"] = {
            "focal_length_mm": f_mm,
            "aperture_diameter_mm": D_mm,
            "focus_distance_mm": s_mm,
            "coc_mm": coc_mm,
        }
        res["depth_of_field"] = {
            "f_number": N_f,
            "aperture_diameter_mm": D_mm,
            "hyperfocal_mm": H_mm,
            "near_limit_mm": Dn_mm,
            "far_limit_mm": Df_mm,
            "far_limit_infinite": far_inf,
            "total_dof_mm": total_dof,
        }

    # 3. 3D Vector Snell & Fresnel
    raw_sf = defaults["snell_fresnel"] if use_defaults else params.get("snell_fresnel")
    if raw_sf is not None:
        if not isinstance(raw_sf, Mapping):
            raise PhotogrammetryOracleError("snell_fresnel must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_sf, frozenset({"incident_dir", "surface_normal", "n1", "n2"}), "snell_fresnel")
        d_in = np.array(_assert_float_vector(raw_sf.get("incident_dir"), "snell_fresnel.incident_dir", length=3), dtype=np.float64)
        n_vec = np.array(_assert_float_vector(raw_sf.get("surface_normal"), "snell_fresnel.surface_normal", length=3), dtype=np.float64)
        if float(np.linalg.norm(d_in)) < 1.0e-12 or float(np.linalg.norm(n_vec)) < 1.0e-12:
            raise PhotogrammetryOracleError("incident_dir and surface_normal must be non-zero.", code="DEGENERATE_VECTOR")
        n1 = _assert_strict_float(raw_sf.get("n1"), "snell_fresnel.n1", strictly_gt=0.0, hi=20.0)
        n2 = _assert_strict_float(raw_sf.get("n2"), "snell_fresnel.n2", strictly_gt=0.0, hi=20.0)
        norm_in["snell_fresnel"] = {"incident_dir": d_in.tolist(), "surface_normal": n_vec.tolist(), "n1": n1, "n2": n2}
        res["snell_fresnel"] = _snell_fresnel_3d(d_in, n_vec, n1, n2)

    checks, residuals = _verify_abcd_snell_witness(norm_in, res)
    return _seal_action_response("optical_raytracing_abcd_and_snell", norm_in, res, checks, residuals)


# ---------------------------------------------------------------------------
# 8. Subsystem 5: Seidel Aberrations, Airy PSF, MTF, Zernike & Achromatic Doublet
# ---------------------------------------------------------------------------

# Standard orthonormal Zernike polynomials (Noll ordering j = 1..15, radial order n <= 4)
_ZERNIKE_NAMES: dict[int, str] = {
    1: "piston_Z0_0",
    2: "tip_x_Z1_1",
    3: "tilt_y_Z1_-1",
    4: "defocus_Z2_0",
    5: "oblique_astigmatism_Z2_-2",
    6: "vertical_astigmatism_Z2_2",
    7: "vertical_coma_Z3_-1",
    8: "horizontal_coma_Z3_1",
    9: "vertical_trefoil_Z3_-3",
    10: "oblique_trefoil_Z3_3",
    11: "primary_spherical_Z4_0",
    12: "secondary_astigmatism_0_Z4_2",
    13: "secondary_astigmatism_45_Z4_-2",
    14: "vertical_quadrafoil_Z4_4",
    15: "oblique_quadrafoil_Z4_-4",
}


def _eval_zernike_noll(j: int, rho: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Evaluate orthonormal Noll Zernike polynomial Z_j(rho, theta) on unit disk."""
    r2 = rho * rho
    r3 = r2 * rho
    r4 = r2 * r2
    if j == 1:
        return np.ones_like(rho)
    if j == 2:
        return 2.0 * rho * np.cos(theta)
    if j == 3:
        return 2.0 * rho * np.sin(theta)
    if j == 4:
        return math.sqrt(3.0) * (2.0 * r2 - 1.0)
    if j == 5:
        return math.sqrt(6.0) * r2 * np.sin(2.0 * theta)
    if j == 6:
        return math.sqrt(6.0) * r2 * np.cos(2.0 * theta)
    if j == 7:
        return math.sqrt(8.0) * (3.0 * r3 - 2.0 * rho) * np.sin(theta)
    if j == 8:
        return math.sqrt(8.0) * (3.0 * r3 - 2.0 * rho) * np.cos(theta)
    if j == 9:
        return math.sqrt(8.0) * r3 * np.sin(3.0 * theta)
    if j == 10:
        return math.sqrt(8.0) * r3 * np.cos(3.0 * theta)
    if j == 11:
        return math.sqrt(5.0) * (6.0 * r4 - 6.0 * r2 + 1.0)
    if j == 12:
        return math.sqrt(10.0) * (4.0 * r4 - 3.0 * r2) * np.cos(2.0 * theta)
    if j == 13:
        return math.sqrt(10.0) * (4.0 * r4 - 3.0 * r2) * np.sin(2.0 * theta)
    if j == 14:
        return math.sqrt(10.0) * r4 * np.cos(4.0 * theta)
    if j == 15:
        return math.sqrt(10.0) * r4 * np.sin(4.0 * theta)
    raise PhotogrammetryOracleError(f"Unsupported Noll Zernike index j={j} (supported 1..15).", code="OUT_OF_RANGE")


def _pupil_quadrature_zernike(coeffs_waves: Mapping[int, float]) -> dict[str, Any]:
    """High-order Gauss-Legendre radial + uniform angular quadrature over the unit disk.
    Change of variable u = rho^2 in [0, 1] => (1/pi) int_0^{2pi} int_0^1 f(rho, theta) rho drho dtheta
    = (1 / 2pi) int_0^{2pi} int_0^1 f(sqrt(u), theta) du dtheta (exact for polynomials up to degree 2*n_r-1!)."""
    n_r = 16
    n_th = 32
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_r)
    u = 0.5 * (gl_x + 1.0)
    w_u = 0.5 * gl_w  # sums to 1
    rho = np.sqrt(u)
    theta = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    w_th = np.full(n_th, 1.0 / n_th, dtype=np.float64)

    RHO, TH = np.meshgrid(rho, theta, indexing="ij")
    W_grid = np.outer(w_u, w_th)

    W_wave = np.zeros_like(RHO)
    for j, cj in coeffs_waves.items():
        W_wave += float(cj) * _eval_zernike_noll(int(j), RHO, TH)

    mean_w = float(np.sum(W_grid * W_wave))
    var_w = float(np.sum(W_grid * (W_wave - mean_w) ** 2))
    rms_quad = math.sqrt(max(0.0, var_w))
    pv_waves = float(np.max(W_wave) - np.min(W_wave))

    # Exact coherent pupil-integral Strehl ratio: |(1/pi) int int exp(i 2pi W) rho drho dtheta|^2
    phase = 2.0 * math.pi * (W_wave - mean_w)
    re_amp = float(np.sum(W_grid * np.cos(phase)))
    im_amp = float(np.sum(W_grid * np.sin(phase)))
    strehl_exact = re_amp * re_amp + im_amp * im_amp

    # Verify orthonormality Gram matrix over active modes (or all 1..11)
    active_modes = sorted(set(coeffs_waves.keys()) | {1, 4, 6, 8, 11})
    basis_vals = [_eval_zernike_noll(m, RHO, TH) for m in active_modes]
    max_orth_err = 0.0
    for a in range(len(active_modes)):
        for b in range(a, len(active_modes)):
            ip = float(np.sum(W_grid * basis_vals[a] * basis_vals[b]))
            target = 1.0 if a == b else 0.0
            max_orth_err = max(max_orth_err, abs(ip - target))

    return {
        "mean_wavefront_waves": mean_w,
        "rms_quadrature_waves": rms_quad,
        "peak_to_valley_waves": pv_waves,
        "strehl_exact_pupil_integral": strehl_exact,
        "zernike_orthonormality_max_err": max_orth_err,
    }


def _circular_mtf(u: float) -> float:
    if u <= 0.0:
        return 1.0
    if u >= 1.0:
        return 0.0
    return (2.0 / math.pi) * (math.acos(u) - u * math.sqrt(max(0.0, 1.0 - u * u)))


def _default_seidel_psf_problem() -> dict[str, Any]:
    return {
        "wavelength_nm": 550.0,
        "aperture_diameter_mm": 25.0,
        "focal_length_mm": 100.0,
        "n_medium": 1.0,
        "mtf_normalized_freqs": [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0],
        "zernike_coeffs_waves": {
            "4": 0.025,   # defocus
            "6": -0.020,  # vertical astigmatism
            "8": 0.030,   # horizontal coma
            "11": -0.035, # primary spherical aberration
        },
        "achromatic_doublet": {
            "focal_length_mm": 200.0,
            "glass1_name": "N-BK7",
            "glass2_name": "N-SF2",
            "n_d1": 1.51680,
            "n_F1": 1.52238,
            "n_C1": 1.51432,
            "n_d2": 1.64769,
            "n_F2": 1.66122,
            "n_C2": 1.64210,
        },
    }


def _verify_seidel_psf_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    lam_mm = float(inputs["wavelength_nm"]) * 1.0e-6
    D_mm = float(inputs["aperture_diameter_mm"])
    f_mm = float(inputs["focal_length_mm"])
    n_med = float(inputs["n_medium"])
    N_f = f_mm / D_mm
    # Exact NA = n * sin(atan(D / (2 f)))
    na_exp = n_med * math.sin(math.atan2(D_mm, 2.0 * f_mm))

    diff_out = result["diffraction"]
    r_airy_exp_mm = AIRY_FACTOR * lam_mm * N_f
    abbe_exp_mm = lam_mm / (2.0 * na_exp)
    _, j1_zero = _bessel_j0_j1(AIRY_FIRST_ZERO_X)
    airy_err = max(
        abs(r_airy_exp_mm - float(diff_out["airy_radius_mm"])),
        abs(abbe_exp_mm - float(diff_out["abbe_limit_mm"])),
    )

    mtf_out = result["mtf"]
    freqs = [float(u) for u in inputs["mtf_normalized_freqs"]]
    mtf_vals = [float(v) for v in mtf_out["mtf_diffraction_limited"]]
    mtf_err = max(abs(_circular_mtf(u) - v) for u, v in zip(freqs, mtf_vals))
    # Monotonicity on sorted normalized freqs
    pairs = sorted(zip(freqs, mtf_vals), key=lambda p: p[0])
    mtf_mono = all(pairs[i + 1][1] <= pairs[i][1] + 1.0e-12 for i in range(len(pairs) - 1))

    # Zernike Parseval vs pupil quadrature
    z_in = {int(k): float(v) for k, v in inputs["zernike_coeffs_waves"].items()}
    rms_parseval = math.sqrt(sum(v * v for k, v in z_in.items() if k != 1))
    z_quad = _pupil_quadrature_zernike(z_in)
    z_out = result["zernike_wavefront"]
    rms_parity = abs(rms_parseval - z_quad["rms_quadrature_waves"])
    marechal_exp = math.exp(-((2.0 * math.pi * rms_parseval) ** 2))
    marechal_err = abs(marechal_exp - float(z_out["strehl_marechal_exp"]))
    strehl_exact = float(z_out["strehl_exact_pupil_integral"])
    strehl_exact_parity = abs(z_quad["strehl_exact_pupil_integral"] - strehl_exact)
    rms_out_parity = abs(rms_parseval - float(z_out["rms_wfe_waves"]))

    checks: dict[str, bool] = {
        "airy_first_zero_and_abbe_exact": abs(j1_zero) < 1.0e-14 and airy_err < 1.0e-12,
        "mtf_formula_and_monotonicity": mtf_err < 1.0e-13 and mtf_mono,
        "zernike_orthonormality_and_parseval_rms_parity": (
            z_quad["zernike_orthonormality_max_err"] < 1.0e-12 and rms_parity < 1.0e-12 and rms_out_parity < 1.0e-12
        ),
        "marechal_and_exact_pupil_strehl_bounds": (
            marechal_err < 1.0e-13 and strehl_exact_parity < 1.0e-12 and 0.0 <= strehl_exact <= 1.0 + 1.0e-12
        ),
    }
    residuals: dict[str, Any] = {
        "bessel_J1_at_airy_zero": abs(j1_zero),
        "airy_abbe_parity_err_mm": airy_err,
        "mtf_max_err": mtf_err,
        "zernike_orthonormality_err": z_quad["zernike_orthonormality_max_err"],
        "zernike_parseval_vs_quad_rms_err": rms_parity,
        "strehl_marechal_vs_exact_diff": abs(marechal_exp - strehl_exact),
    }

    if inputs.get("achromatic_doublet") is not None:
        ad_in = inputs["achromatic_doublet"]
        ad_out = result["achromatic_doublet"]
        f_sys = float(ad_in["focal_length_mm"])
        phi_sys = 1.0 / f_sys
        phi1 = float(ad_out["phi1_inv_mm"])
        phi2 = float(ad_out["phi2_inv_mm"])
        V1 = float(ad_out["V1_abbe"])
        V2 = float(ad_out["V2_abbe"])
        power_err = abs((phi1 + phi2) - phi_sys)
        chrom_err = abs(phi1 / V1 + phi2 / V2)
        fF_fC_err = abs(float(ad_out["f_F_mm"]) - float(ad_out["f_C_mm"])) if ad_out.get("f_F_mm") is not None else 0.0
        checks["achromatic_doublet_power_and_zero_axial_color"] = (
            power_err < 1.0e-13 and chrom_err < 1.0e-13 and fF_fC_err < 1.0e-9
        )
        residuals["achromatic_power_sum_err"] = power_err
        residuals["achromatic_dispersion_sum_err"] = chrom_err
        residuals["achromatic_fF_minus_fC_mm"] = fF_fC_err

    return checks, residuals


def solve_seidel_aberrations_and_psf(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 5: Airy PSF, Rayleigh/Abbe limits, circular MTF, Zernike WFE/Strehl & achromatic doublet."""
    allowed = frozenset(
        {
            "wavelength_nm",
            "aperture_diameter_mm",
            "focal_length_mm",
            "n_medium",
            "mtf_normalized_freqs",
            "zernike_coeffs_waves",
            "achromatic_doublet",
        }
    )
    _assert_allowed_keys(params, allowed, "seidel_aberrations_and_psf")
    defaults = _default_seidel_psf_problem()

    lam_nm = _assert_strict_float(params.get("wavelength_nm", defaults["wavelength_nm"]), "wavelength_nm", strictly_gt=10.0, hi=1e6)
    D_mm = _assert_strict_float(params.get("aperture_diameter_mm", defaults["aperture_diameter_mm"]), "aperture_diameter_mm", strictly_gt=0.0, hi=1e6)
    f_mm = _assert_strict_float(params.get("focal_length_mm", defaults["focal_length_mm"]), "focal_length_mm", strictly_gt=0.0, hi=1e7)
    n_med = _assert_strict_float(params.get("n_medium", defaults["n_medium"]), "n_medium", strictly_gt=0.0, hi=5.0)
    mtf_freqs = _assert_float_vector(
        params.get("mtf_normalized_freqs", defaults["mtf_normalized_freqs"]),
        "mtf_normalized_freqs",
        min_len=2,
        max_len=128,
        lo=0.0,
        hi=2.0,
    )

    raw_z = params.get("zernike_coeffs_waves", defaults["zernike_coeffs_waves"])
    if not isinstance(raw_z, Mapping):
        raise PhotogrammetryOracleError("zernike_coeffs_waves must be a dict mapping Noll index 1..15 to waves.", code="INVALID_TYPE")
    z_coeffs: dict[int, float] = {}
    for k_str, v_val in raw_z.items():
        try:
            j_idx = int(k_str)
        except ValueError as exc:
            raise PhotogrammetryOracleError(f"Invalid Zernike Noll index {k_str!r}.", code="INVALID_KEY") from exc
        if not (1 <= j_idx <= 15):
            raise PhotogrammetryOracleError(f"Zernike Noll index {j_idx} out of supported range 1..15.", code="OUT_OF_RANGE")
        z_coeffs[j_idx] = _assert_strict_float(v_val, f"zernike_coeffs_waves[{j_idx}]", lo=-50.0, hi=50.0)

    lam_mm = lam_nm * 1.0e-6
    N_f = f_mm / D_mm
    half_angle = math.atan2(D_mm, 2.0 * f_mm)
    NA = n_med * math.sin(half_angle)
    r_airy_mm = AIRY_FACTOR * lam_mm * N_f
    rayleigh_rad = AIRY_FACTOR * lam_mm / D_mm
    sparrow_rad = 0.9467 * lam_mm / D_mm
    abbe_mm = lam_mm / (2.0 * NA)
    cutoff_lpmm = 1.0 / (lam_mm * N_f)

    # Airy PSF profile & encircled energy at multiples of Airy radius
    airy_samples: list[dict[str, float]] = []
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        x = frac * AIRY_FIRST_ZERO_X
        j0, j1 = _bessel_j0_j1(x)
        psf_val = 1.0 if x == 0.0 else (2.0 * j1 / x) ** 2
        ee_val = 1.0 - j0 * j0 - j1 * j1
        airy_samples.append(
            {
                "r_over_r_airy": frac,
                "r_um": frac * r_airy_mm * 1000.0,
                "psf_normalized": psf_val,
                "encircled_energy": ee_val,
            }
        )

    # Zernike WFE & Strehl
    rms_parseval = math.sqrt(sum(v * v for k, v in z_coeffs.items() if k != 1))
    z_quad = _pupil_quadrature_zernike(z_coeffs)
    strehl_mar_exp = math.exp(-((2.0 * math.pi * rms_parseval) ** 2))
    strehl_mar_lin = max(0.0, 1.0 - (2.0 * math.pi * rms_parseval) ** 2)
    mtf_dl = [_circular_mtf(u) for u in mtf_freqs]
    mtf_aberrated_est = [v * strehl_mar_exp for v in mtf_dl]

    # Achromatic doublet
    raw_ad = defaults["achromatic_doublet"] if ("achromatic_doublet" not in params) else params.get("achromatic_doublet")
    ad_norm: dict[str, Any] | None = None
    ad_res: dict[str, Any] | None = None
    if raw_ad is not None:
        if not isinstance(raw_ad, Mapping):
            raise PhotogrammetryOracleError("achromatic_doublet must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(
            raw_ad,
            frozenset({"focal_length_mm", "V1", "V2", "glass1_name", "glass2_name", "n_d1", "n_F1", "n_C1", "n_d2", "n_F2", "n_C2"}),
            "achromatic_doublet",
        )
        f_sys = _assert_strict_float(raw_ad.get("focal_length_mm", 200.0), "achromatic_doublet.focal_length_mm", lo=-1e7, hi=1e7)
        if abs(f_sys) < 1.0e-12:
            raise PhotogrammetryOracleError("achromatic_doublet focal_length_mm cannot be zero.", code="OUT_OF_RANGE")
        has_indices = all(raw_ad.get(k) is not None for k in ("n_d1", "n_F1", "n_C1", "n_d2", "n_F2", "n_C2"))
        if has_indices:
            nd1 = _assert_strict_float(raw_ad["n_d1"], "n_d1", strictly_gt=1.0, hi=5.0)
            nF1 = _assert_strict_float(raw_ad["n_F1"], "n_F1", strictly_gt=1.0, hi=5.0)
            nC1 = _assert_strict_float(raw_ad["n_C1"], "n_C1", strictly_gt=1.0, hi=5.0)
            nd2 = _assert_strict_float(raw_ad["n_d2"], "n_d2", strictly_gt=1.0, hi=5.0)
            nF2 = _assert_strict_float(raw_ad["n_F2"], "n_F2", strictly_gt=1.0, hi=5.0)
            nC2 = _assert_strict_float(raw_ad["n_C2"], "n_C2", strictly_gt=1.0, hi=5.0)
            if abs(nF1 - nC1) < 1.0e-12 or abs(nF2 - nC2) < 1.0e-12:
                raise PhotogrammetryOracleError("Glass dispersion n_F - n_C cannot be zero.", code="DEGENERATE_GLASS")
            V1 = (nd1 - 1.0) / (nF1 - nC1)
            V2 = (nd2 - 1.0) / (nF2 - nC2)
            ad_norm = {
                "focal_length_mm": f_sys,
                "n_d1": nd1, "n_F1": nF1, "n_C1": nC1,
                "n_d2": nd2, "n_F2": nF2, "n_C2": nC2,
            }
        else:
            V1 = _assert_strict_float(raw_ad.get("V1", 64.17), "V1", strictly_gt=1.0, hi=500.0)
            V2 = _assert_strict_float(raw_ad.get("V2", 33.85), "V2", strictly_gt=1.0, hi=500.0)
            ad_norm = {"focal_length_mm": f_sys, "V1": V1, "V2": V2}
        if abs(V1 - V2) < 1.0e-6:
            raise PhotogrammetryOracleError("Achromatic doublet requires distinct Abbe V-numbers (V1 != V2).", code="DEGENERATE_GLASS")

        phi_sys = 1.0 / f_sys
        phi1 = (V1 / (V1 - V2)) * phi_sys
        phi2 = (-V2 / (V1 - V2)) * phi_sys
        ad_res = {
            "glass1_name": str(raw_ad.get("glass1_name", "Crown")),
            "glass2_name": str(raw_ad.get("glass2_name", "Flint")),
            "V1_abbe": V1,
            "V2_abbe": V2,
            "phi1_inv_mm": phi1,
            "phi2_inv_mm": phi2,
            "f1_mm": 1.0 / phi1,
            "f2_mm": 1.0 / phi2,
            "power_sum_residual": abs((phi1 + phi2) - phi_sys),
            "chromatic_sum_residual": abs(phi1 / V1 + phi2 / V2),
            "f_F_mm": None,
            "f_C_mm": None,
            "longitudinal_color_F_minus_C_mm": None,
        }
        if has_indices:
            # Thin-lens shape factors K1 = phi1 / (nd1 - 1), K2 = phi2 / (nd2 - 1)
            K1_c = phi1 / (nd1 - 1.0)
            K2_c = phi2 / (nd2 - 1.0)
            phi_F = K1_c * (nF1 - 1.0) + K2_c * (nF2 - 1.0)
            phi_C = K1_c * (nC1 - 1.0) + K2_c * (nC2 - 1.0)
            ad_res["f_F_mm"] = 1.0 / phi_F
            ad_res["f_C_mm"] = 1.0 / phi_C
            ad_res["longitudinal_color_F_minus_C_mm"] = (1.0 / phi_F) - (1.0 / phi_C)

    normalized_inputs = {
        "wavelength_nm": lam_nm,
        "aperture_diameter_mm": D_mm,
        "focal_length_mm": f_mm,
        "n_medium": n_med,
        "mtf_normalized_freqs": mtf_freqs,
        "zernike_coeffs_waves": {str(k): v for k, v in sorted(z_coeffs.items())},
        "achromatic_doublet": ad_norm,
    }
    result = {
        "diffraction": {
            "f_number": N_f,
            "numerical_aperture": NA,
            "airy_radius_mm": r_airy_mm,
            "airy_radius_um": r_airy_mm * 1000.0,
            "rayleigh_angular_rad": rayleigh_rad,
            "rayleigh_angular_arcsec": rayleigh_rad * (180.0 / math.pi) * 3600.0,
            "sparrow_angular_rad": sparrow_rad,
            "abbe_limit_mm": abbe_mm,
            "abbe_limit_um": abbe_mm * 1000.0,
            "cutoff_freq_lpmm": cutoff_lpmm,
            "airy_psf_samples": airy_samples,
        },
        "mtf": {
            "normalized_freqs": mtf_freqs,
            "spatial_freqs_lpmm": [u * cutoff_lpmm for u in mtf_freqs],
            "mtf_diffraction_limited": mtf_dl,
            "mtf_aberrated_strehl_est": mtf_aberrated_est,
        },
        "zernike_wavefront": {
            "modes": [
                {"noll_index": k, "name": _ZERNIKE_NAMES[k], "coeff_waves": v}
                for k, v in sorted(z_coeffs.items())
            ],
            "rms_wfe_waves": rms_parseval,
            "rms_wfe_nm": rms_parseval * lam_nm,
            "rms_quadrature_waves": z_quad["rms_quadrature_waves"],
            "peak_to_valley_waves": z_quad["peak_to_valley_waves"],
            "diffraction_limited_marechal": rms_parseval <= (1.0 / 14.0),
            "strehl_marechal_exp": strehl_mar_exp,
            "strehl_marechal_linear": strehl_mar_lin,
            "strehl_exact_pupil_integral": z_quad["strehl_exact_pupil_integral"],
            "zernike_orthonormality_max_err": z_quad["zernike_orthonormality_max_err"],
        },
        "achromatic_doublet": ad_res,
    }
    checks, residuals = _verify_seidel_psf_witness(normalized_inputs, result)
    return _seal_action_response("seidel_aberrations_and_psf", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 9. Subsystem 6: Cook-Torrance GGX PBR BRDF, Radiometry, Sensor SNR & EV100
# ---------------------------------------------------------------------------


def _ggx_lambda(cos_theta: float, alpha: float) -> float:
    ct = max(min(cos_theta, 1.0), 1.0e-12)
    tan2 = max(0.0, (1.0 - ct * ct) / (ct * ct))
    return 0.5 * (-1.0 + math.sqrt(1.0 + alpha * alpha * tan2))


def _eval_cook_torrance_brdf(
    l_dir: np.ndarray,
    v_dir: np.ndarray,
    n_dir: np.ndarray,
    roughness_alpha: float,
    metallic: float,
    albedo: np.ndarray,
    f0_dielectric: float = 0.04,
    geometry_mode: str = "smith_height_correlated",
) -> dict[str, Any]:
    """Exact Cook-Torrance GGX/Smith/Schlick microfacet BRDF + energy-conserving diffuse."""
    l = l_dir / max(float(np.linalg.norm(l_dir)), 1.0e-15)
    v = v_dir / max(float(np.linalg.norm(v_dir)), 1.0e-15)
    n = n_dir / max(float(np.linalg.norm(n_dir)), 1.0e-15)
    nl = float(np.dot(n, l))
    nv = float(np.dot(n, v))
    if nl <= 0.0 or nv <= 0.0:
        raise PhotogrammetryOracleError("Light and view directions must lie in upper hemisphere (n.l > 0, n.v > 0).", code="LOWER_HEMISPHERE")

    h = l + v
    h_nrm = float(np.linalg.norm(h))
    if h_nrm < 1.0e-12:
        raise PhotogrammetryOracleError("Degenerate opposite light/view half-vector.", code="DEGENERATE_VECTOR")
    h /= h_nrm
    nh = max(0.0, float(np.dot(n, h)))
    vh = max(0.0, float(np.dot(v, h)))

    a2 = roughness_alpha * roughness_alpha
    denom_d = nh * nh * (a2 - 1.0) + 1.0
    D = a2 / (math.pi * denom_d * denom_d)

    lam_l = _ggx_lambda(nl, roughness_alpha)
    lam_v = _ggx_lambda(nv, roughness_alpha)
    if geometry_mode == "smith_separable":
        G = (1.0 / (1.0 + lam_l)) * (1.0 / (1.0 + lam_v))
    else:
        G = 1.0 / (1.0 + lam_l + lam_v)

    F0 = (1.0 - metallic) * np.full(3, f0_dielectric, dtype=np.float64) + metallic * albedo
    F = F0 + (1.0 - F0) * ((1.0 - vh) ** 5)

    spec = (D * G / (4.0 * nl * nv)) * F
    diff = (1.0 - metallic) * (1.0 - F) * (albedo / math.pi)
    total = spec + diff
    return {
        "n_dot_l": nl,
        "n_dot_v": nv,
        "n_dot_h": nh,
        "v_dot_h": vh,
        "D_ggx": D,
        "G_smith": G,
        "F0_rgb": F0.tolist(),
        "F_schlick_rgb": F.tolist(),
        "f_specular_rgb": spec.tolist(),
        "f_diffuse_rgb": diff.tolist(),
        "f_total_rgb": total.tolist(),
    }


def _hemisphere_quadrature_brdf_checks(
    v_dir: np.ndarray,
    n_dir: np.ndarray,
    roughness_alpha: float,
    metallic: float,
    albedo: np.ndarray,
    f0_dielectric: float,
    geometry_mode: str,
) -> tuple[float, np.ndarray]:
    """Gauss-Legendre hemispherical integration verifying:
      1) int_{Omega_+} D(h) (n.h) domega_h == 1
      2) Directional hemispherical reflectance rho_hd(v) = int_{Omega_+} f(l, v) (n.l) domega_l <= 1."""
    # Build orthonormal frame (t1, t2, n)
    n = n_dir / max(float(np.linalg.norm(n_dir)), 1.0e-15)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n, ref)
    t1 /= float(np.linalg.norm(t1))
    t2 = np.cross(n, t1)

    v = v_dir / max(float(np.linalg.norm(v_dir)), 1.0e-15)
    # 1. Exact 1D Gauss-Legendre for azimuthally symmetric GGX NDF normalization:
    # int_0^{2pi} dphi int_0^1 D(cos_theta) cos_theta d(cos_theta) = 2*pi * int_0^1 D(mu) mu dmu
    # Use substitution s = tan^2(theta) / alpha^2? Or 64-pt GL on mu in [0, 1] (or u = atan(tan_th / alpha)!)
    # Substitution: mu = 1 / sqrt(1 + a^2 tan^2(phi_u)) => exact analytic Jacobian makes quadrature 1e-14 even for tiny alpha!
    gl_x, gl_w = np.polynomial.legendre.leggauss(48)
    # Map [-1, 1] -> t in [0, pi/2] where tan(theta) = alpha * tan(t)
    t_ang = 0.25 * math.pi * (gl_x + 1.0)
    wt = 0.25 * math.pi * gl_w
    a2 = roughness_alpha * roughness_alpha
    tan_t = np.tan(t_ang)
    sec2_t = 1.0 / (np.cos(t_ang) ** 2)
    tan_th = roughness_alpha * tan_t
    cos_th = 1.0 / np.sqrt(1.0 + tan_th * tan_th)
    sin_th = tan_th * cos_th
    # d(theta) = (alpha * sec^2(t) / (1 + a^2 tan^2(t))) dt
    dtheta_dt = roughness_alpha * sec2_t / (1.0 + a2 * tan_t * tan_t)
    denom_d = cos_th * cos_th * (a2 - 1.0) + 1.0
    D_vals = a2 / (math.pi * denom_d * denom_d)
    ndf_integral = float(2.0 * math.pi * np.sum(wt * D_vals * cos_th * sin_th * dtheta_dt))

    # 2. 2D Gauss-Legendre (mu = n.l in [0, 1]) x uniform azimuth for rho_hd(v)
    gl_mu_x, gl_mu_w = np.polynomial.legendre.leggauss(24)
    mus = 0.5 * (gl_mu_x + 1.0)
    w_mu = 0.5 * gl_mu_w
    n_phi = 32
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    dphi = 2.0 * math.pi / n_phi

    nv = float(np.dot(n, v))
    lam_v = _ggx_lambda(nv, roughness_alpha)
    F0 = (1.0 - metallic) * np.full(3, f0_dielectric, dtype=np.float64) + metallic * albedo
    rho_hd = np.zeros(3, dtype=np.float64)
    for mu, wm in zip(mus, w_mu):
        st = math.sqrt(max(0.0, 1.0 - mu * mu))
        lam_l = _ggx_lambda(float(mu), roughness_alpha)
        G = (1.0 / (1.0 + lam_l)) * (1.0 / (1.0 + lam_v)) if geometry_mode == "smith_separable" else 1.0 / (1.0 + lam_l + lam_v)
        for phi in phis:
            l = st * math.cos(phi) * t1 + st * math.sin(phi) * t2 + float(mu) * n
            h = l + v
            hn = float(np.linalg.norm(h))
            if hn < 1.0e-12:
                continue
            h /= hn
            nh = max(0.0, float(np.dot(n, h)))
            vh = max(0.0, float(np.dot(v, h)))
            dd = nh * nh * (a2 - 1.0) + 1.0
            D_val = a2 / (math.pi * dd * dd)
            F = F0 + (1.0 - F0) * ((1.0 - vh) ** 5)
            spec = (D_val * G / (4.0 * float(mu) * nv)) * F
            diff = (1.0 - metallic) * (1.0 - F) * (albedo / math.pi)
            rho_hd += (spec + diff) * float(mu) * float(wm) * dphi

    return ndf_integral, rho_hd


def _default_pbr_radiometry_problem() -> dict[str, Any]:
    return {
        "brdf": {
            "light_dir": [0.45, 0.25, math.sqrt(1.0 - 0.45 ** 2 - 0.25 ** 2)],
            "view_dir": [-0.30, 0.40, math.sqrt(1.0 - 0.30 ** 2 - 0.40 ** 2)],
            "normal": [0.0, 0.0, 1.0],
            "roughness": 0.35,
            "metallic": 0.25,
            "albedo_rgb": [0.75, 0.45, 0.25],
            "f0_dielectric": 0.04,
            "geometry_mode": "smith_height_correlated",
            "phong_exponent": 32.0,
        },
        "radiometry": {
            "cone_half_angle_deg": 30.0,
            "radiant_intensity_W_sr": 120.0,
            "distance_m": 2.5,
            "incidence_angle_deg": 20.0,
            "lambertian_radiance_W_m2_sr": 15.0,
        },
        "sensor": {
            "pixel_pitch_um": 3.76,
            "quantum_efficiency": 0.72,
            "wavelength_nm": 550.0,
            "irradiance_W_m2": 0.08,
            "exposure_time_s": 0.01,
            "full_well_e": 50_000.0,
            "read_noise_e": 2.1,
            "dark_current_e_s": 0.15,
            "f_number": 2.8,
            "iso": 200.0,
        },
    }


def _verify_pbr_radiometry_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    b_in = inputs["brdf"]
    b_out = result["cook_torrance_brdf"]
    l = np.asarray(b_in["light_dir"], dtype=np.float64)
    v = np.asarray(b_in["view_dir"], dtype=np.float64)
    n = np.asarray(b_in["normal"], dtype=np.float64)
    alpha = float(b_in["roughness"])
    metal = float(b_in["metallic"])
    albedo = np.asarray(b_in["albedo_rgb"], dtype=np.float64)
    f0_d = float(b_in["f0_dielectric"])
    gmode = str(b_in["geometry_mode"])

    ev_lv = _eval_cook_torrance_brdf(l, v, n, alpha, metal, albedo, f0_d, gmode)
    ev_vl = _eval_cook_torrance_brdf(v, l, n, alpha, metal, albedo, f0_d, gmode)
    reciprocity_err = float(np.max(np.abs(np.asarray(ev_lv["f_total_rgb"]) - np.asarray(ev_vl["f_total_rgb"]))))
    brdf_parity_err = float(np.max(np.abs(np.asarray(ev_lv["f_total_rgb"]) - np.asarray(b_out["f_total_rgb"]))))

    ndf_int, rho_hd = _hemisphere_quadrature_brdf_checks(v, n, alpha, metal, albedo, f0_d, gmode)
    ndf_norm_err = abs(ndf_int - 1.0)
    max_rho_hd = float(np.max(rho_hd))

    # Radiometry checks
    r_in = inputs["radiometry"]
    r_out = result["radiometry"]
    th_c = math.radians(float(r_in["cone_half_angle_deg"]))
    omega_exp = 2.0 * math.pi * (1.0 - math.cos(th_c))
    E_exp = float(r_in["radiant_intensity_W_sr"]) * math.cos(math.radians(float(r_in["incidence_angle_deg"]))) / (float(r_in["distance_m"]) ** 2)
    M_exp = math.pi * float(r_in["lambertian_radiance_W_m2_sr"])
    rad_err = max(
        abs(omega_exp - float(r_out["cone_solid_angle_sr"])),
        abs(E_exp - float(r_out["irradiance_W_m2"])),
        abs(M_exp - float(r_out["lambertian_exitance_W_m2"])),
    )

    # Sensor SNR & EV100 checks
    s_in = inputs["sensor"]
    s_out = result["sensor"]
    N_f = float(s_in["f_number"])
    t_s = float(s_in["exposure_time_s"])
    iso = float(s_in["iso"])
    ev100_exp = math.log2((N_f * N_f) / t_s) - math.log2(iso / 100.0)
    # Check 1-stop exposure reciprocity: N*sqrt(2) & t*2 & same ISO => identical EV100!
    ev100_shift = math.log2(((N_f * math.sqrt(2.0)) ** 2) / (2.0 * t_s)) - math.log2(iso / 100.0)
    ev_err = max(abs(ev100_exp - float(s_out["ev100"])), abs(ev100_exp - ev100_shift))

    # Recompute photon-to-electron SNR
    E_ph = PLANCK_H_J_S * SPEED_OF_LIGHT_M_S / (float(s_in["wavelength_nm"]) * 1.0e-9)
    A_pix = (float(s_in["pixel_pitch_um"]) * 1.0e-6) ** 2
    n_ph = float(s_in["irradiance_W_m2"]) * A_pix * t_s / E_ph
    sig_e = min(float(s_in["full_well_e"]), float(s_in["quantum_efficiency"]) * n_ph)
    tot_n = math.sqrt(sig_e + float(s_in["dark_current_e_s"]) * t_s + float(s_in["read_noise_e"]) ** 2)
    snr_lin = sig_e / tot_n
    snr_err = abs(snr_lin - float(s_out["snr_linear"])) / max(snr_lin, 1.0)

    checks = {
        "cook_torrance_helmholtz_reciprocity": reciprocity_err < 1.0e-13 and brdf_parity_err < 1.0e-13,
        "ggx_ndf_normalization_unity": ndf_norm_err < 1.0e-8,
        "brdf_hemispherical_energy_conservation": max_rho_hd <= 1.0 + 1.0e-4,
        "radiometry_solid_angle_and_lambertian_exact": rad_err < 1.0e-12,
        "sensor_snr_and_ev100_reciprocity": snr_err < 1.0e-12 and ev_err < 1.0e-12,
    }
    residuals = {
        "helmholtz_reciprocity_err": reciprocity_err,
        "ggx_ndf_integral_err": ndf_norm_err,
        "max_hemispherical_reflectance": max_rho_hd,
        "radiometry_parity_err": rad_err,
        "sensor_snr_rel_err": snr_err,
        "ev100_reciprocity_err": ev_err,
    }
    return checks, residuals


def solve_pbr_brdf_and_radiometry(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 6: Cook-Torrance GGX PBR BRDF, Radiometry, Sensor SNR/QE/DR & EV100."""
    allowed = frozenset({"brdf", "radiometry", "sensor"})
    _assert_allowed_keys(params, allowed, "pbr_brdf_and_radiometry")
    defaults = _default_pbr_radiometry_problem()

    raw_b = params.get("brdf", defaults["brdf"])
    if not isinstance(raw_b, Mapping):
        raise PhotogrammetryOracleError("brdf must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_b,
        frozenset({"light_dir", "view_dir", "normal", "roughness", "metallic", "albedo_rgb", "f0_dielectric", "geometry_mode", "phong_exponent"}),
        "brdf",
    )
    l = np.array(_assert_float_vector(raw_b.get("light_dir", defaults["brdf"]["light_dir"]), "brdf.light_dir", length=3), dtype=np.float64)
    v = np.array(_assert_float_vector(raw_b.get("view_dir", defaults["brdf"]["view_dir"]), "brdf.view_dir", length=3), dtype=np.float64)
    n = np.array(_assert_float_vector(raw_b.get("normal", defaults["brdf"]["normal"]), "brdf.normal", length=3), dtype=np.float64)
    rough = _assert_strict_float(raw_b.get("roughness", 0.35), "brdf.roughness", strictly_gt=0.005, hi=1.0)
    metal = _assert_strict_float(raw_b.get("metallic", 0.25), "brdf.metallic", lo=0.0, hi=1.0)
    albedo = np.array(_assert_float_vector(raw_b.get("albedo_rgb", [0.75, 0.45, 0.25]), "brdf.albedo_rgb", length=3, lo=0.0, hi=1.0), dtype=np.float64)
    f0_d = _assert_strict_float(raw_b.get("f0_dielectric", 0.04), "brdf.f0_dielectric", lo=0.0, hi=1.0)
    gmode = _assert_strict_str(raw_b.get("geometry_mode", "smith_height_correlated"), "brdf.geometry_mode", choices=("smith_height_correlated", "smith_separable"), lower=True)
    phong_n = _assert_strict_float(raw_b.get("phong_exponent", 32.0), "brdf.phong_exponent", strictly_gt=0.0, hi=1e5)

    ct_lv = _eval_cook_torrance_brdf(l, v, n, rough, metal, albedo, f0_d, gmode)
    ct_vl = _eval_cook_torrance_brdf(v, l, n, rough, metal, albedo, f0_d, gmode)
    recip_err = float(np.max(np.abs(np.asarray(ct_lv["f_total_rgb"]) - np.asarray(ct_vl["f_total_rgb"]))))
    ndf_int, rho_hd = _hemisphere_quadrature_brdf_checks(v, n, rough, metal, albedo, f0_d, gmode)

    # Normalized Phong BRDF comparison
    lu = l / float(np.linalg.norm(l))
    vu = v / float(np.linalg.norm(v))
    nu = n / float(np.linalg.norm(n))
    r_refl = 2.0 * float(np.dot(nu, lu)) * nu - lu
    rv_pos = max(0.0, float(np.dot(r_refl, vu)))
    phong_brdf = ((phong_n + 2.0) / (2.0 * math.pi)) * (rv_pos ** phong_n)

    # Radiometry
    raw_r = params.get("radiometry", defaults["radiometry"])
    if not isinstance(raw_r, Mapping):
        raise PhotogrammetryOracleError("radiometry must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_r,
        frozenset({"cone_half_angle_deg", "radiant_intensity_W_sr", "distance_m", "incidence_angle_deg", "lambertian_radiance_W_m2_sr"}),
        "radiometry",
    )
    cone_deg = _assert_strict_float(raw_r.get("cone_half_angle_deg", 30.0), "radiometry.cone_half_angle_deg", lo=0.0, hi=180.0)
    I_rad = _assert_strict_float(raw_r.get("radiant_intensity_W_sr", 120.0), "radiometry.radiant_intensity_W_sr", lo=0.0, hi=1e12)
    dist_m = _assert_strict_float(raw_r.get("distance_m", 2.5), "radiometry.distance_m", strictly_gt=0.0, hi=1e12)
    inc_deg = _assert_strict_float(raw_r.get("incidence_angle_deg", 20.0), "radiometry.incidence_angle_deg", lo=0.0, hi=90.0)
    L_lamb = _assert_strict_float(raw_r.get("lambertian_radiance_W_m2_sr", 15.0), "radiometry.lambertian_radiance_W_m2_sr", lo=0.0, hi=1e12)

    omega_sr = 2.0 * math.pi * (1.0 - math.cos(math.radians(cone_deg)))
    irrad = I_rad * math.cos(math.radians(inc_deg)) / (dist_m * dist_m)
    M_lamb = math.pi * L_lamb

    # Sensor SNR / QE / DR / EV100
    raw_s = params.get("sensor", defaults["sensor"])
    if not isinstance(raw_s, Mapping):
        raise PhotogrammetryOracleError("sensor must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_s,
        frozenset({"pixel_pitch_um", "quantum_efficiency", "wavelength_nm", "irradiance_W_m2", "exposure_time_s", "full_well_e", "read_noise_e", "dark_current_e_s", "f_number", "iso"}),
        "sensor",
    )
    pitch_um = _assert_strict_float(raw_s.get("pixel_pitch_um", 3.76), "sensor.pixel_pitch_um", strictly_gt=0.0, hi=1e4)
    qe = _assert_strict_float(raw_s.get("quantum_efficiency", 0.72), "sensor.quantum_efficiency", strictly_gt=0.0, hi=1.0)
    lam_nm = _assert_strict_float(raw_s.get("wavelength_nm", 550.0), "sensor.wavelength_nm", strictly_gt=10.0, hi=1e6)
    irr_s = _assert_strict_float(raw_s.get("irradiance_W_m2", 0.08), "sensor.irradiance_W_m2", lo=0.0, hi=1e9)
    t_exp = _assert_strict_float(raw_s.get("exposure_time_s", 0.01), "sensor.exposure_time_s", strictly_gt=0.0, hi=1e6)
    fwc = _assert_strict_float(raw_s.get("full_well_e", 50_000.0), "sensor.full_well_e", strictly_gt=1.0, hi=1e12)
    rn = _assert_strict_float(raw_s.get("read_noise_e", 2.1), "sensor.read_noise_e", strictly_gt=0.0, hi=1e6)
    dc_e = _assert_strict_float(raw_s.get("dark_current_e_s", 0.15), "sensor.dark_current_e_s", lo=0.0, hi=1e9)
    f_num = _assert_strict_float(raw_s.get("f_number", 2.8), "sensor.f_number", strictly_gt=0.0, hi=1e4)
    iso = _assert_strict_float(raw_s.get("iso", 200.0), "sensor.iso", strictly_gt=0.0, hi=1e8)

    E_photon = PLANCK_H_J_S * SPEED_OF_LIGHT_M_S / (lam_nm * 1.0e-9)
    A_pix = (pitch_um * 1.0e-6) ** 2
    n_photons = (irr_s * A_pix * t_exp) / E_photon
    raw_e = qe * n_photons
    saturated = raw_e >= fwc
    signal_e = min(fwc, raw_e)
    dark_e = dc_e * t_exp
    noise_floor = math.sqrt(rn * rn + dark_e)
    total_noise = math.sqrt(signal_e + dark_e + rn * rn)
    snr_lin = signal_e / total_noise
    snr_db = 20.0 * math.log10(snr_lin) if snr_lin > 0.0 else -300.0
    dr_lin = fwc / noise_floor
    dr_db = 20.0 * math.log10(dr_lin)
    dr_stops = math.log2(dr_lin)
    ev100 = math.log2((f_num * f_num) / t_exp) - math.log2(iso / 100.0)

    normalized_inputs = {
        "brdf": {
            "light_dir": l.tolist(),
            "view_dir": v.tolist(),
            "normal": n.tolist(),
            "roughness": rough,
            "metallic": metal,
            "albedo_rgb": albedo.tolist(),
            "f0_dielectric": f0_d,
            "geometry_mode": gmode,
            "phong_exponent": phong_n,
        },
        "radiometry": {
            "cone_half_angle_deg": cone_deg,
            "radiant_intensity_W_sr": I_rad,
            "distance_m": dist_m,
            "incidence_angle_deg": inc_deg,
            "lambertian_radiance_W_m2_sr": L_lamb,
        },
        "sensor": {
            "pixel_pitch_um": pitch_um,
            "quantum_efficiency": qe,
            "wavelength_nm": lam_nm,
            "irradiance_W_m2": irr_s,
            "exposure_time_s": t_exp,
            "full_well_e": fwc,
            "read_noise_e": rn,
            "dark_current_e_s": dc_e,
            "f_number": f_num,
            "iso": iso,
        },
    }
    result = {
        "cook_torrance_brdf": {
            **ct_lv,
            "helmholtz_reciprocity_err": recip_err,
            "ggx_ndf_hemisphere_integral": ndf_int,
            "hemispherical_reflectance_rgb": rho_hd.tolist(),
            "energy_conserving": bool(np.all(rho_hd <= 1.0 + 1.0e-4)),
            "normalized_phong_specular": phong_brdf,
        },
        "radiometry": {
            "cone_solid_angle_sr": omega_sr,
            "irradiance_W_m2": irrad,
            "lambertian_exitance_W_m2": M_lamb,
        },
        "sensor": {
            "photon_energy_J": E_photon,
            "incident_photons": n_photons,
            "signal_electrons": signal_e,
            "saturated": saturated,
            "shot_noise_e": math.sqrt(signal_e),
            "dark_electrons": dark_e,
            "noise_floor_e": noise_floor,
            "total_noise_e": total_noise,
            "snr_linear": snr_lin,
            "snr_db": snr_db,
            "dynamic_range_db": dr_db,
            "dynamic_range_stops": dr_stops,
            "ev100": ev100,
        },
    }
    checks, residuals = _verify_pbr_radiometry_witness(normalized_inputs, result)
    return _seal_action_response("pbr_brdf_and_radiometry", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 10. Subsystem 7: Drone Photogrammetry GSD & Sparse Schur-Complement LM BA
# ---------------------------------------------------------------------------


def _ba_evaluate_and_blocks(
    Ks: Sequence[np.ndarray],
    Rs: Sequence[np.ndarray],
    ts: Sequence[np.ndarray],
    points: np.ndarray,
    observations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assemble exact BA reprojection residuals, cost, and block Hessian (U, V, W, gc, gp)."""
    C = len(Rs)
    P = points.shape[0]
    U = [np.zeros((6, 6), dtype=np.float64) for _ in range(C)]
    V = [np.zeros((3, 3), dtype=np.float64) for _ in range(P)]
    W_blocks: dict[tuple[int, int], np.ndarray] = {}
    gc = [np.zeros(6, dtype=np.float64) for _ in range(C)]
    gp = [np.zeros(3, dtype=np.float64) for _ in range(P)]

    sq_sum = 0.0
    max_err = 0.0
    for obs in observations:
        ci = int(obs["camera_idx"])
        pi = int(obs["point_idx"])
        uv = np.asarray(obs["uv"], dtype=np.float64)
        K = Ks[ci]
        R = Rs[ci]
        t = ts[ci]
        X = points[pi]

        Rx = R @ X
        Xc = Rx + t
        zc = float(Xc[2])
        if zc <= 1.0e-8:
            return {"valid": False, "cost": float("inf")}
        inv_z = 1.0 / zc
        xn = float(Xc[0]) * inv_z
        yn = float(Xc[1]) * inv_z
        u_hat = float(K[0, 0] * xn + K[0, 1] * yn + K[0, 2])
        v_hat = float(K[1, 1] * yn + K[1, 2])
        e = np.array([u_hat - float(uv[0]), v_hat - float(uv[1])], dtype=np.float64)
        en2 = float(np.dot(e, e))
        sq_sum += en2
        max_err = max(max_err, math.sqrt(en2))

        J_k = np.array([[K[0, 0], K[0, 1]], [0.0, K[1, 1]]], dtype=np.float64)
        J_proj = np.array([[inv_z, 0.0, -xn * inv_z], [0.0, inv_z, -yn * inv_z]], dtype=np.float64)
        J_xc = J_k @ J_proj  # 2x3
        J_c = J_xc @ np.hstack([-_skew(Rx), np.eye(3, dtype=np.float64)])  # 2x6
        J_p = J_xc @ R  # 2x3

        U[ci] += J_c.T @ J_c
        V[pi] += J_p.T @ J_p
        key = (ci, pi)
        if key in W_blocks:
            W_blocks[key] += J_c.T @ J_p
        else:
            W_blocks[key] = J_c.T @ J_p
        gc[ci] += J_c.T @ e
        gp[pi] += J_p.T @ e

    n_obs = len(observations)
    return {
        "valid": True,
        "cost": 0.5 * sq_sum,
        "rmse_px": math.sqrt(sq_sum / max(n_obs, 1)),
        "max_err_px": max_err,
        "U": U,
        "V": V,
        "W": W_blocks,
        "gc": gc,
        "gp": gp,
    }


def _solve_sparse_schur_ba(
    Ks: Sequence[np.ndarray],
    Rs_init: Sequence[np.ndarray],
    ts_init: Sequence[np.ndarray],
    pts_init: np.ndarray,
    observations: Sequence[Mapping[str, Any]],
    fixed_cameras: Sequence[int],
    fixed_points: Sequence[int],
    max_iters: int = 50,
) -> dict[str, Any]:
    """Sparse Schur-complement Levenberg-Marquardt Bundle Adjustment on SO(3)^C x R^{3C+3P}."""
    C = len(Rs_init)
    P = pts_init.shape[0]
    Rs = [R.copy() for R in Rs_init]
    ts = [t.copy() for t in ts_init]
    pts = pts_init.copy()

    fixed_cam_set = set(int(c) for c in fixed_cameras)
    fixed_pt_set = set(int(p) for p in fixed_points)

    # Determine free camera scalar DOFs (6 per camera, with gauge scale lock if only 1 camera & 0 points fixed)
    scale_lock_cam: int | None = None
    scale_lock_axis: int | None = None
    if len(fixed_cam_set) == 1 and len(fixed_pt_set) == 0 and C >= 2:
        # Lock largest-magnitude translation axis of first free camera to eliminate the 1-DOF similarity scale gauge!
        anchor_c = min(fixed_cam_set)
        first_free = next(c for c in range(C) if c not in fixed_cam_set)
        diff_t = ts[first_free] - ts[anchor_c]
        scale_lock_cam = first_free
        scale_lock_axis = int(np.argmax(np.abs(diff_t)))

    free_cam_dofs: list[int] = []
    for c in range(C):
        if c in fixed_cam_set:
            continue
        for k in range(6):
            if c == scale_lock_cam and k == (3 + scale_lock_axis):
                continue
            free_cam_dofs.append(6 * c + k)
    free_pts = [p for p in range(P) if p not in fixed_pt_set]

    state = _ba_evaluate_and_blocks(Ks, Rs, ts, pts, observations)
    if not state["valid"]:
        raise PhotogrammetryOracleError("Initial BA configuration has points behind camera.", code="NEGATIVE_DEPTH")

    rmse_before = state["rmse_px"]
    max_err_before = state["max_err_px"]
    cost_history = [state["cost"]]
    lam = 1.0e-3
    iters_done = 0
    converged = False

    def _free_grad_norm(st: Mapping[str, Any]) -> float:
        g_all_c = np.concatenate(st["gc"]) if C > 0 else np.array([])
        g_fc = g_all_c[free_cam_dofs] if free_cam_dofs else np.array([])
        g_fp = np.concatenate([st["gp"][p] for p in free_pts]) if free_pts else np.array([])
        return float(math.hypot(float(np.linalg.norm(g_fc)), float(np.linalg.norm(g_fp))))

    for it in range(1, max_iters + 1):
        gn = _free_grad_norm(state)
        if gn < 1.0e-9:
            converged = True
            break

        # Full camera U & g_c assembled; eliminate every free 3x3 point block via Schur complement
        accepted = False
        for _ in range(12):
            U_full = np.zeros((6 * C, 6 * C), dtype=np.float64)
            gc_full = np.concatenate(state["gc"])
            for c in range(C):
                Uc = state["U"][c]
                d_u = np.maximum(np.diag(Uc), 1.0e-6)
                U_full[6 * c : 6 * c + 6, 6 * c : 6 * c + 6] = Uc + lam * np.diag(d_u)

            # Group W blocks by point index for fast O(P) Schur elimination
            pt_obs_cams: dict[int, list[tuple[int, np.ndarray]]] = {p: [] for p in free_pts}
            for (ci, pi), Wcp in state["W"].items():
                if pi in pt_obs_cams:
                    pt_obs_cams[pi].append((ci, Wcp))

            V_inv_map: dict[int, np.ndarray] = {}
            S_full = U_full.copy()
            b_full = -gc_full.copy()
            schur_ok = True
            for p in free_pts:
                Vp = state["V"][p]
                d_v = np.maximum(np.diag(Vp), 1.0e-6)
                Vp_d = Vp + lam * np.diag(d_v)
                try:
                    Vp_inv = np.linalg.inv(Vp_d)
                except np.linalg.LinAlgError:
                    schur_ok = False
                    break
                V_inv_map[p] = Vp_inv
                gp_p = state["gp"][p]
                obs_list = pt_obs_cams[p]
                for ci, W_ci in obs_list:
                    Y_ci = W_ci @ Vp_inv  # 6x3
                    b_full[6 * ci : 6 * ci + 6] += Y_ci @ gp_p
                    for cj, W_cj in obs_list:
                        S_full[6 * ci : 6 * ci + 6, 6 * cj : 6 * cj + 6] -= Y_ci @ W_cj.T
            if not schur_ok:
                lam *= 10.0
                continue

            dc_full = np.zeros(6 * C, dtype=np.float64)
            if free_cam_dofs:
                idx = np.array(free_cam_dofs, dtype=int)
                S_red = S_full[np.ix_(idx, idx)]
                b_red = b_full[idx]
                try:
                    dc_red = np.linalg.solve(S_red, b_red)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                dc_full[idx] = dc_red

            # Back-substitute point updates
            dpts = np.zeros((P, 3), dtype=np.float64)
            for p in free_pts:
                rhs_p = -state["gp"][p].copy()
                for ci, W_ci in pt_obs_cams[p]:
                    rhs_p -= W_ci.T @ dc_full[6 * ci : 6 * ci + 6]
                dpts[p] = V_inv_map[p] @ rhs_p

            # Trial update on SO(3) x R^3
            Rs_new = [
                _project_so3(_so3_exp(dc_full[6 * c : 6 * c + 3]) @ Rs[c]) if c not in fixed_cam_set else Rs[c].copy()
                for c in range(C)
            ]
            ts_new = [ts[c] + dc_full[6 * c + 3 : 6 * c + 6] for c in range(C)]
            pts_new = pts + dpts

            new_state = _ba_evaluate_and_blocks(Ks, Rs_new, ts_new, pts_new, observations)
            if new_state["valid"] and new_state["cost"] < state["cost"]:
                step_norm = math.hypot(float(np.linalg.norm(dc_full)), float(np.linalg.norm(dpts)))
                Rs, ts, pts, state = Rs_new, ts_new, pts_new, new_state
                cost_history.append(state["cost"])
                lam = max(lam * 0.35, 1.0e-12)
                iters_done = it
                accepted = True
                if step_norm < 1.0e-11:
                    converged = True
                break
            lam *= 5.0

        if not accepted or converged:
            if _free_grad_norm(state) < 1.0e-7:
                converged = True
            break

    return {
        "rmse_before_px": rmse_before,
        "rmse_after_px": state["rmse_px"],
        "max_error_before_px": max_err_before,
        "max_error_after_px": state["max_err_px"],
        "cost_before": cost_history[0],
        "cost_after": state["cost"],
        "cost_history": cost_history,
        "iterations": iters_done,
        "converged": converged,
        "final_free_grad_norm": _free_grad_norm(state),
        "scale_lock_camera": scale_lock_cam,
        "scale_lock_axis": scale_lock_axis,
        "optimized_cameras": [{"R": Rs[c].tolist(), "t": ts[c].tolist()} for c in range(C)],
        "optimized_points_3d": pts.tolist(),
    }


def _default_drone_ba_problem() -> dict[str, Any]:
    K = np.array([[900.0, 0.0, 400.0], [0.0, 900.0, 300.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # 4 aerial-style cameras observing a 16-point 3D terrain block
    gt_cams = [
        (_so3_exp(np.array([0.0, 0.0, 0.0])), np.array([0.0, 0.0, 0.0])),
        (_so3_exp(np.array([0.02, -0.08, 0.01])), np.array([-1.5, 0.05, 0.10])),
        (_so3_exp(np.array([-0.03, 0.07, -0.02])), np.array([0.05, -1.4, 0.08])),
        (_so3_exp(np.array([0.04, -0.05, 0.03])), np.array([-1.45, -1.35, 0.15])),
    ]
    gt_pts: list[list[float]] = []
    for ix in range(4):
        for iy in range(4):
            x = -0.6 + 0.85 * ix
            y = -0.5 + 0.80 * iy
            z = 7.5 + 0.45 * math.sin(1.3 * ix + 0.9 * iy) + 0.25 * math.cos(0.7 * ix - 1.1 * iy)
            gt_pts.append([x, y, z])
    gt_pts_arr = np.array(gt_pts, dtype=np.float64)

    observations: list[dict[str, Any]] = []
    for ci, (Rc, tc) in enumerate(gt_cams):
        for pi in range(len(gt_pts)):
            uv, _ = _project_point_with_dist(K, Rc, tc, gt_pts_arr[pi])
            observations.append({"camera_idx": ci, "point_idx": pi, "uv": uv.tolist()})

    # Deterministic perturbation of free cameras (1,2,3) and all 3D landmarks
    init_cams: list[dict[str, Any]] = []
    for ci, (Rc, tc) in enumerate(gt_cams):
        if ci == 0:
            init_cams.append({"K": K.tolist(), "R": Rc.tolist(), "t": tc.tolist()})
        else:
            dw = np.array([0.018 * ((-1) ** ci), -0.015 * ci * 0.5, 0.012], dtype=np.float64)
            dt = np.array([0.08 * ((-1) ** ci), 0.06 * (ci - 1.5), -0.07], dtype=np.float64)
            if ci == 1:
                dt[0] = 0.0  # preserve exact gauge scale on camera 1's dominant x-baseline
            init_cams.append({"K": K.tolist(), "R": (_so3_exp(dw) @ Rc).tolist(), "t": (tc + dt).tolist()})

    init_pts: list[list[float]] = []
    for pi, p in enumerate(gt_pts):
        dx = 0.09 * math.sin(pi + 1.0)
        dy = 0.08 * math.cos(2.0 * pi + 0.5)
        dz = 0.14 * math.sin(0.7 * pi - 0.3)
        init_pts.append([p[0] + dx, p[1] + dy, p[2] + dz])

    return {
        "mission": {
            "sensor_width_mm": 13.2,
            "sensor_height_mm": 8.8,
            "image_width_px": 5472,
            "image_height_px": 3648,
            "focal_length_mm": 8.8,
            "altitude_agl_m": 100.0,
            "forward_overlap": 0.80,
            "side_overlap": 0.70,
            "sigma_pixel_px": 0.5,
            "cruise_speed_m_s": 10.0,
            "survey_length_m": 500.0,
            "survey_width_m": 300.0,
        },
        "bundle_adjustment": {
            "cameras": init_cams,
            "points_3d": init_pts,
            "observations": observations,
            "fixed_cameras": [0],
            "fixed_points": [],
            "max_iters": 40,
        },
    }


def _verify_drone_ba_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, Any] = {}

    if inputs.get("mission") is not None:
        m_in = inputs["mission"]
        m_out = result["mission"]
        H = float(m_in["altitude_agl_m"])
        f = float(m_in["focal_length_mm"])
        sw, sh = float(m_in["sensor_width_mm"]), float(m_in["sensor_height_mm"])
        iw, ih = int(m_in["image_width_px"]), int(m_in["image_height_px"])
        pf, ps = float(m_in["forward_overlap"]), float(m_in["side_overlap"])
        spx = float(m_in["sigma_pixel_px"])
        gsd_x = (H * sw) / (f * iw)
        gsd_y = (H * sh) / (f * ih)
        Wg = gsd_x * iw
        Hg = gsd_y * ih
        B = Hg * (1.0 - pf)
        Dl = Wg * (1.0 - ps)
        bh = B / H
        sig_z = (spx * max(gsd_x, gsd_y)) / bh
        m_err = max(
            abs(gsd_x - float(m_out["gsd_x_m_px"])),
            abs(B - float(m_out["airbase_m"])),
            abs(Dl - float(m_out["flight_line_spacing_m"])),
            abs(bh - float(m_out["base_to_height_ratio"])),
            abs(sig_z - float(m_out["sigma_z_vertical_m"])),
        )
        checks["drone_gsd_overlap_and_bh_accuracy_exact"] = m_err < 1.0e-12
        residuals["drone_mission_formula_err"] = m_err

    if inputs.get("bundle_adjustment") is not None:
        ba_in = inputs["bundle_adjustment"]
        ba_out = result["bundle_adjustment"]
        Ks = [np.asarray(c["K"], dtype=np.float64) for c in ba_in["cameras"]]
        Rs0 = [np.asarray(c["R"], dtype=np.float64) for c in ba_in["cameras"]]
        ts0 = [np.asarray(c["t"], dtype=np.float64) for c in ba_in["cameras"]]
        pts0 = np.asarray(ba_in["points_3d"], dtype=np.float64)
        obs = ba_in["observations"]

        Rs_opt = [np.asarray(c["R"], dtype=np.float64) for c in ba_out["optimized_cameras"]]
        ts_opt = [np.asarray(c["t"], dtype=np.float64) for c in ba_out["optimized_cameras"]]
        pts_opt = np.asarray(ba_out["optimized_points_3d"], dtype=np.float64)

        st0 = _ba_evaluate_and_blocks(Ks, Rs0, ts0, pts0, obs)
        st1 = _ba_evaluate_and_blocks(Ks, Rs_opt, ts_opt, pts_opt, obs)
        rmse_parity = max(
            abs(st0["rmse_px"] - float(ba_out["rmse_before_px"])),
            abs(st1["rmse_px"] - float(ba_out["rmse_after_px"])),
        )
        hist = [float(c) for c in ba_out["cost_history"]]
        mono = all(hist[i + 1] <= hist[i] + 1.0e-12 for i in range(len(hist) - 1))
        improved = st1["rmse_px"] <= st0["rmse_px"] + 1.0e-12
        max_orth = max(
            max(float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro")), abs(float(np.linalg.det(R)) - 1.0))
            for R in Rs_opt
        )
        gauge_err = 0.0
        for fc in ba_in["fixed_cameras"]:
            gauge_err = max(
                gauge_err,
                float(np.linalg.norm(Rs_opt[fc] - Rs0[fc], ord="fro")),
                float(np.linalg.norm(ts_opt[fc] - ts0[fc])),
            )
        for fp in ba_in["fixed_points"]:
            gauge_err = max(gauge_err, float(np.linalg.norm(pts_opt[fp] - pts0[fp])))

        # Independent finite-difference verification of BA camera & point Jacobians on sample observations
        eps_ba = 1.0e-7
        max_ba_jac_err = 0.0
        for sample_obs in obs[: min(6, len(obs))]:
            ci = int(sample_obs["camera_idx"])
            pi = int(sample_obs["point_idx"])
            K_s, R_s, t_s, X_s = Ks[ci], Rs_opt[ci], ts_opt[ci], pts_opt[pi]
            Rx = R_s @ X_s
            Xc = Rx + t_s
            inv_z = 1.0 / float(Xc[2])
            xn, yn = float(Xc[0]) * inv_z, float(Xc[1]) * inv_z
            J_k = np.array([[K_s[0, 0], K_s[0, 1]], [0.0, K_s[1, 1]]], dtype=np.float64)
            J_proj = np.array([[inv_z, 0.0, -xn * inv_z], [0.0, inv_z, -yn * inv_z]], dtype=np.float64)
            J_xc = J_k @ J_proj
            J_c_an = J_xc @ np.hstack([-_skew(Rx), np.eye(3, dtype=np.float64)])
            J_p_an = J_xc @ R_s

            J_c_fd = np.zeros((2, 6), dtype=np.float64)
            for k in range(6):
                dp = np.zeros(6, dtype=np.float64)
                dp[k] = eps_ba
                up, _ = _project_point_with_dist(K_s, _so3_exp(dp[:3]) @ R_s, t_s + dp[3:], X_s)
                um, _ = _project_point_with_dist(K_s, _so3_exp(-dp[:3]) @ R_s, t_s - dp[3:], X_s)
                J_c_fd[:, k] = (up - um) / (2.0 * eps_ba)
            J_p_fd = np.zeros((2, 3), dtype=np.float64)
            for k in range(3):
                dx = np.zeros(3, dtype=np.float64)
                dx[k] = eps_ba
                up, _ = _project_point_with_dist(K_s, R_s, t_s, X_s + dx)
                um, _ = _project_point_with_dist(K_s, R_s, t_s, X_s - dx)
                J_p_fd[:, k] = (up - um) / (2.0 * eps_ba)
            rc_err = float(np.linalg.norm(J_c_an - J_c_fd, ord="fro")) / max(float(np.linalg.norm(J_c_an, ord="fro")), 1.0)
            rp_err = float(np.linalg.norm(J_p_an - J_p_fd, ord="fro")) / max(float(np.linalg.norm(J_p_an, ord="fro")), 1.0)
            max_ba_jac_err = max(max_ba_jac_err, rc_err, rp_err)

        checks["bundle_adjustment_rmse_parity_and_monotonic_reduction"] = rmse_parity < 1.0e-9 and mono and improved
        checks["bundle_adjustment_so3_and_gauge_invariance"] = max_orth < 1.0e-12 and gauge_err < 1.0e-13
        checks["bundle_adjustment_jacobian_fd_parity"] = max_ba_jac_err < 1.0e-6
        residuals["ba_rmse_before_px"] = st0["rmse_px"]
        residuals["ba_rmse_after_px"] = st1["rmse_px"]
        residuals["ba_rmse_parity_err"] = rmse_parity
        residuals["ba_max_so3_err"] = max_orth
        residuals["ba_gauge_err"] = gauge_err
        residuals["ba_jacobian_fd_rel_err"] = max_ba_jac_err

    return checks, residuals


def solve_drone_photogrammetry_gsd_and_bundle(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 7: Drone Photogrammetry GSD/Overlap/B-H & Sparse Schur-Complement LM Bundle Adjustment."""
    allowed = frozenset({"mission", "bundle_adjustment"})
    _assert_allowed_keys(params, allowed, "drone_photogrammetry_gsd_and_bundle")
    defaults = _default_drone_ba_problem()
    use_defaults = params.get("mission") is None and params.get("bundle_adjustment") is None

    norm_in: dict[str, Any] = {"mission": None, "bundle_adjustment": None}
    res: dict[str, Any] = {"mission": None, "bundle_adjustment": None}

    raw_m = defaults["mission"] if use_defaults else params.get("mission")
    if raw_m is not None:
        if not isinstance(raw_m, Mapping):
            raise PhotogrammetryOracleError("mission must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(
            raw_m,
            frozenset(
                {
                    "sensor_width_mm",
                    "sensor_height_mm",
                    "image_width_px",
                    "image_height_px",
                    "focal_length_mm",
                    "altitude_agl_m",
                    "forward_overlap",
                    "side_overlap",
                    "sigma_pixel_px",
                    "cruise_speed_m_s",
                    "survey_length_m",
                    "survey_width_m",
                }
            ),
            "mission",
        )
        sw = _assert_strict_float(raw_m.get("sensor_width_mm", 13.2), "mission.sensor_width_mm", strictly_gt=0.0, hi=500.0)
        sh = _assert_strict_float(raw_m.get("sensor_height_mm", 8.8), "mission.sensor_height_mm", strictly_gt=0.0, hi=500.0)
        iw = _assert_strict_int(raw_m.get("image_width_px", 5472), "mission.image_width_px", lo=16, hi=100_000)
        ih = _assert_strict_int(raw_m.get("image_height_px", 3648), "mission.image_height_px", lo=16, hi=100_000)
        f_mm = _assert_strict_float(raw_m.get("focal_length_mm", 8.8), "mission.focal_length_mm", strictly_gt=0.0, hi=10_000.0)
        H_agl = _assert_strict_float(raw_m.get("altitude_agl_m", 100.0), "mission.altitude_agl_m", strictly_gt=0.0, hi=50_000.0)
        pf = _assert_strict_float(raw_m.get("forward_overlap", 0.80), "mission.forward_overlap", lo=0.01, hi=0.98)
        ps = _assert_strict_float(raw_m.get("side_overlap", 0.70), "mission.side_overlap", lo=0.01, hi=0.98)
        spx = _assert_strict_float(raw_m.get("sigma_pixel_px", 0.5), "mission.sigma_pixel_px", strictly_gt=0.0, hi=50.0)
        speed = _assert_strict_float(raw_m.get("cruise_speed_m_s", 10.0), "mission.cruise_speed_m_s", strictly_gt=0.0, hi=500.0)
        s_len = _assert_strict_float(raw_m.get("survey_length_m", 500.0), "mission.survey_length_m", strictly_gt=0.0, hi=1e6)
        s_wid = _assert_strict_float(raw_m.get("survey_width_m", 300.0), "mission.survey_width_m", strictly_gt=0.0, hi=1e6)

        gsd_x = (H_agl * sw) / (f_mm * iw)
        gsd_y = (H_agl * sh) / (f_mm * ih)
        gsd = max(gsd_x, gsd_y)
        Wg = gsd_x * iw
        Hg = gsd_y * ih
        airbase = Hg * (1.0 - pf)
        line_spacing = Wg * (1.0 - ps)
        bh_ratio = airbase / H_agl
        sigma_xy = spx * gsd
        sigma_z = sigma_xy / bh_ratio
        n_lines = max(1, math.ceil(s_wid / line_spacing) + 1)
        n_photos_line = max(1, math.ceil(s_len / airbase) + 1)
        trigger_s = airbase / speed

        norm_in["mission"] = {
            "sensor_width_mm": sw,
            "sensor_height_mm": sh,
            "image_width_px": iw,
            "image_height_px": ih,
            "focal_length_mm": f_mm,
            "altitude_agl_m": H_agl,
            "forward_overlap": pf,
            "side_overlap": ps,
            "sigma_pixel_px": spx,
            "cruise_speed_m_s": speed,
            "survey_length_m": s_len,
            "survey_width_m": s_wid,
        }
        res["mission"] = {
            "pixel_pitch_um": (sw / iw) * 1000.0,
            "gsd_x_m_px": gsd_x,
            "gsd_y_m_px": gsd_y,
            "gsd_cm_px": gsd * 100.0,
            "ground_footprint_width_m": Wg,
            "ground_footprint_height_m": Hg,
            "airbase_m": airbase,
            "flight_line_spacing_m": line_spacing,
            "base_to_height_ratio": bh_ratio,
            "sigma_xy_horizontal_m": sigma_xy,
            "sigma_z_vertical_m": sigma_z,
            "trigger_interval_s": trigger_s,
            "num_flight_lines": n_lines,
            "photos_per_line": n_photos_line,
            "total_photos_estimate": n_lines * n_photos_line,
        }

    raw_ba = defaults["bundle_adjustment"] if use_defaults else params.get("bundle_adjustment")
    if raw_ba is not None:
        if not isinstance(raw_ba, Mapping):
            raise PhotogrammetryOracleError("bundle_adjustment must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(
            raw_ba,
            frozenset({"cameras", "points_3d", "observations", "fixed_cameras", "fixed_points", "max_iters"}),
            "bundle_adjustment",
        )
        raw_cams = raw_ba.get("cameras")
        if not isinstance(raw_cams, (list, tuple)) or not (2 <= len(raw_cams) <= MAX_BA_CAMERAS):
            raise PhotogrammetryOracleError(f"bundle_adjustment requires 2..{MAX_BA_CAMERAS} cameras.", code="INVALID_SHAPE")
        Ks: list[np.ndarray] = []
        Rs: list[np.ndarray] = []
        ts: list[np.ndarray] = []
        norm_cams: list[dict[str, Any]] = []
        for idx, rc in enumerate(raw_cams):
            if not isinstance(rc, Mapping):
                raise PhotogrammetryOracleError(f"cameras[{idx}] must be a dict.", code="INVALID_TYPE")
            _assert_allowed_keys(rc, frozenset({"K", "R", "t"}), f"cameras[{idx}]")
            Kc = _assert_intrinsics_matrix(rc.get("K"), f"cameras[{idx}].K")
            Rc = _assert_rotation_matrix(rc.get("R"), f"cameras[{idx}].R")
            tc = np.array(_assert_float_vector(rc.get("t"), f"cameras[{idx}].t", length=3), dtype=np.float64)
            Ks.append(Kc)
            Rs.append(Rc)
            ts.append(tc)
            norm_cams.append({"K": Kc.tolist(), "R": Rc.tolist(), "t": tc.tolist()})

        pts_arr = _assert_float_matrix(raw_ba.get("points_3d"), "bundle_adjustment.points_3d", cols=3, min_rows=4, max_rows=MAX_BA_POINTS)
        C = len(Ks)
        P = pts_arr.shape[0]

        raw_obs = raw_ba.get("observations")
        if not isinstance(raw_obs, (list, tuple)) or not (2 * P <= len(raw_obs) <= MAX_BA_OBSERVATIONS):
            raise PhotogrammetryOracleError(
                f"bundle_adjustment observations must contain between {2 * P} and {MAX_BA_OBSERVATIONS} items.",
                code="INVALID_SHAPE",
            )
        norm_obs: list[dict[str, Any]] = []
        for idx, ro in enumerate(raw_obs):
            if not isinstance(ro, Mapping):
                raise PhotogrammetryOracleError(f"observations[{idx}] must be a dict.", code="INVALID_TYPE")
            _assert_allowed_keys(ro, frozenset({"camera_idx", "point_idx", "uv"}), f"observations[{idx}]")
            ci = _assert_strict_int(ro.get("camera_idx"), f"observations[{idx}].camera_idx", lo=0, hi=C - 1)
            pi = _assert_strict_int(ro.get("point_idx"), f"observations[{idx}].point_idx", lo=0, hi=P - 1)
            uv = _assert_float_vector(ro.get("uv"), f"observations[{idx}].uv", length=2)
            norm_obs.append({"camera_idx": ci, "point_idx": pi, "uv": uv})

        raw_fc = raw_ba.get("fixed_cameras", [0])
        if not isinstance(raw_fc, (list, tuple)):
            raise PhotogrammetryOracleError("fixed_cameras must be a list of ints.", code="INVALID_TYPE")
        fixed_cams = sorted({_assert_strict_int(x, "fixed_cameras[]", lo=0, hi=C - 1) for x in raw_fc})
        if not fixed_cams:
            fixed_cams = [0]
        raw_fp = raw_ba.get("fixed_points", [])
        if not isinstance(raw_fp, (list, tuple)):
            raise PhotogrammetryOracleError("fixed_points must be a list of ints.", code="INVALID_TYPE")
        fixed_pts = sorted({_assert_strict_int(x, "fixed_points[]", lo=0, hi=P - 1) for x in raw_fp})
        max_iters = _assert_strict_int(raw_ba.get("max_iters", 40), "bundle_adjustment.max_iters", lo=1, hi=200)

        norm_in["bundle_adjustment"] = {
            "cameras": norm_cams,
            "points_3d": pts_arr.tolist(),
            "observations": norm_obs,
            "fixed_cameras": fixed_cams,
            "fixed_points": fixed_pts,
            "max_iters": max_iters,
        }
        res["bundle_adjustment"] = _solve_sparse_schur_ba(Ks, Rs, ts, pts_arr, norm_obs, fixed_cams, fixed_pts, max_iters)

    checks, residuals = _verify_drone_ba_witness(norm_in, res)
    return _seal_action_response("drone_photogrammetry_gsd_and_bundle", norm_in, res, checks, residuals)


# ---------------------------------------------------------------------------
# 11. Subsystem 8: CIE XYZ <-> sRGB <-> CIELAB, CIEDE2000, CCT & Tone-Mapping
# ---------------------------------------------------------------------------


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c_pos = np.maximum(c, 0.0)
    return np.where(c_pos <= 0.0031308, 12.92 * c_pos, 1.055 * (c_pos ** (1.0 / 2.4)) - 0.055)


def _xyz_to_lab(xyz: np.ndarray, white: np.ndarray = CIE_D65_WHITE_XYZ) -> np.ndarray:
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    r = xyz / white
    f = np.where(r > eps, np.cbrt(r), (kappa * r + 16.0) / 116.0)
    L = 116.0 * float(f[1]) - 16.0
    a = 500.0 * (float(f[0]) - float(f[1]))
    b = 200.0 * (float(f[1]) - float(f[2]))
    return np.array([L, a, b], dtype=np.float64)


def _lab_to_xyz(lab: np.ndarray, white: np.ndarray = CIE_D65_WHITE_XYZ) -> np.ndarray:
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    L, a, b = float(lab[0]), float(lab[1]), float(lab[2])
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    xr = fx ** 3 if (fx ** 3) > eps else (116.0 * fx - 16.0) / kappa
    yr = ((L + 16.0) / 116.0) ** 3 if L > kappa * eps else L / kappa
    zr = fz ** 3 if (fz ** 3) > eps else (116.0 * fz - 16.0) / kappa
    return np.array([xr * white[0], yr * white[1], zr * white[2]], dtype=np.float64)


def _ciede2000(
    lab1: Sequence[float],
    lab2: Sequence[float],
    kL: float = 1.0,
    kC: float = 1.0,
    kH: float = 1.0,
) -> float:
    """Exact Sharma, Wu & Dalal (2005) CIEDE2000 perceptual color difference Delta-E_00."""
    L1, a1, b1 = float(lab1[0]), float(lab1[1]), float(lab1[2])
    L2, a2, b2 = float(lab2[0]), float(lab2[1]), float(lab2[2])

    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - math.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = math.hypot(a1p, b1)
    C2p = math.hypot(a2p, b2)

    def _hue_deg(ap: float, bp: float) -> float:
        if abs(ap) < 1.0e-15 and abs(bp) < 1.0e-15:
            return 0.0
        deg = math.degrees(math.atan2(bp, ap))
        return deg + 360.0 if deg < 0.0 else deg

    h1p = _hue_deg(a1p, b1)
    h2p = _hue_deg(a2p, b2)

    dLp = L2 - L1
    dCp = C2p - C1p
    if C1p * C2p == 0.0:
        dhp = 0.0
    else:
        diff_h = h2p - h1p
        if abs(diff_h) <= 180.0:
            dhp = diff_h
        elif diff_h > 180.0:
            dhp = diff_h - 360.0
        else:
            dhp = diff_h + 360.0
    dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(0.5 * dhp))

    Lp_bar = 0.5 * (L1 + L2)
    Cp_bar = 0.5 * (C1p + C2p)
    if C1p * C2p == 0.0:
        hp_bar = h1p + h2p
    else:
        abs_dh = abs(h1p - h2p)
        if abs_dh <= 180.0:
            hp_bar = 0.5 * (h1p + h2p)
        elif (h1p + h2p) < 360.0:
            hp_bar = 0.5 * (h1p + h2p + 360.0)
        else:
            hp_bar = 0.5 * (h1p + h2p - 360.0)

    T = (
        1.0
        - 0.17 * math.cos(math.radians(hp_bar - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * hp_bar))
        + 0.32 * math.cos(math.radians(3.0 * hp_bar + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * hp_bar - 63.0))
    )
    d_theta = 30.0 * math.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    Cp_bar7 = Cp_bar ** 7
    RC = 2.0 * math.sqrt(Cp_bar7 / (Cp_bar7 + 25.0 ** 7))
    Lp_m50_sq = (Lp_bar - 50.0) ** 2
    SL = 1.0 + (0.015 * Lp_m50_sq) / math.sqrt(20.0 + Lp_m50_sq)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -math.sin(math.radians(2.0 * d_theta)) * RC

    tL = dLp / (kL * SL)
    tC = dCp / (kC * SC)
    tH = dHp / (kH * SH)
    return math.sqrt(max(0.0, tL * tL + tC * tC + tH * tH + RT * tC * tH))


def _planckian_xy_uv(temp_k: float) -> tuple[float, float, float, float]:
    """Exact Planck blackbody CIE 1931 (x, y) and CIE 1960 UCS (u, v) at temperature T (K)."""
    lam_m = _CIE1931_WAVELENGTHS_NM * 1.0e-9
    # Relative spectral radiance (c1 cancels in chromaticity normalization)
    c2 = PLANCK_H_J_S * SPEED_OF_LIGHT_M_S / BOLTZMANN_K_J_K
    exponent = np.minimum(c2 / (lam_m * temp_k), 700.0)
    spd = 1.0 / ((lam_m ** 5) * np.expm1(exponent))
    X = float(np.dot(spd, _CIE1931_X_BAR))
    Y = float(np.dot(spd, _CIE1931_Y_BAR))
    Z = float(np.dot(spd, _CIE1931_Z_BAR))
    s = X + Y + Z
    x, y = X / s, Y / s
    denom_uv = -2.0 * x + 12.0 * y + 3.0
    u = 4.0 * x / denom_uv
    v = 6.0 * y / denom_uv
    return x, y, u, v


def _xy_to_cct_duv(x: float, y: float) -> dict[str, float]:
    """McCamy cubic approximation + exact Planckian-locus CIE 1960 UCS (u, v) CCT & signed Duv."""
    # McCamy (1992)
    n_mc = (x - 0.3320) / (0.1858 - y) if abs(0.1858 - y) > 1.0e-12 else 0.0
    cct_mccamy = 449.0 * (n_mc ** 3) + 3525.0 * (n_mc ** 2) + 6823.3 * n_mc + 5520.33

    denom = -2.0 * x + 12.0 * y + 3.0
    u_tgt = 4.0 * x / denom
    v_tgt = 6.0 * y / denom

    # Coarse log-spaced scan over [1000, 40000] K then golden-section refinement in mireds (1e6 / T)
    mired_grid = np.linspace(1.0e6 / 40_000.0, 1.0e6 / 1_000.0, 200)
    best_idx = 0
    best_d2 = float("inf")
    for idx, mr in enumerate(mired_grid):
        _, _, u_t, v_t = _planckian_xy_uv(1.0e6 / float(mr))
        d2 = (u_t - u_tgt) ** 2 + (v_t - v_tgt) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_idx = idx

    lo_m = float(mired_grid[max(0, best_idx - 1)])
    hi_m = float(mired_grid[min(len(mired_grid) - 1, best_idx + 1)])
    phi = 0.5 * (math.sqrt(5.0) - 1.0)

    def _dist2_mired(mr: float) -> float:
        _, _, u_t, v_t = _planckian_xy_uv(1.0e6 / mr)
        return (u_t - u_tgt) ** 2 + (v_t - v_tgt) ** 2

    c_m = hi_m - phi * (hi_m - lo_m)
    d_m = lo_m + phi * (hi_m - lo_m)
    fc, fd = _dist2_mired(c_m), _dist2_mired(d_m)
    for _ in range(70):
        if fc < fd:
            hi_m = d_m
            d_m, fd = c_m, fc
            c_m = hi_m - phi * (hi_m - lo_m)
            fc = _dist2_mired(c_m)
        else:
            lo_m = c_m
            c_m, fc = d_m, fd
            d_m = lo_m + phi * (hi_m - lo_m)
            fd = _dist2_mired(d_m)
        if abs(hi_m - lo_m) < 1.0e-12:
            break

    m_star = 0.5 * (lo_m + hi_m)
    T_star = 1.0e6 / m_star
    x_p, y_p, u_p, v_p = _planckian_xy_uv(T_star)
    duv_mag = math.hypot(u_tgt - u_p, v_tgt - v_p)
    # Sign of Duv: positive above Planckian locus (higher v)
    duv_signed = duv_mag if v_tgt >= v_p else -duv_mag
    return {
        "cct_planckian_K": T_star,
        "cct_mccamy_K": cct_mccamy,
        "duv_cie1960": duv_signed,
        "locus_x": x_p,
        "locus_y": y_p,
        "target_u": u_tgt,
        "target_v": v_tgt,
    }


# ACES Filmic (Narkowicz 2015 rational curve) & Reinhard forward, derivative, and exact analytical inverse
_ACES_A = 2.51
_ACES_B = 0.03
_ACES_C = 2.43
_ACES_D = 0.59
_ACES_E = 0.14


def _aces_forward(x: float) -> tuple[float, float]:
    num = x * (_ACES_A * x + _ACES_B)
    den = x * (_ACES_C * x + _ACES_D) + _ACES_E
    y = num / den
    # Exact derivative dy/dx = ((a*d - b*c)*x^2 + 2*a*e*x + b*e) / den^2
    dy = ((_ACES_A * _ACES_D - _ACES_B * _ACES_C) * x * x + 2.0 * _ACES_A * _ACES_E * x + _ACES_B * _ACES_E) / (den * den)
    return y, dy


def _aces_inverse(y: float) -> float:
    # (a - c*y)*x^2 + (b - d*y)*x - e*y = 0
    qa = _ACES_A - _ACES_C * y
    qb = _ACES_B - _ACES_D * y
    qc = -_ACES_E * y
    if qa <= 1.0e-14:
        raise PhotogrammetryOracleError("ACES inverse y exceeds curve asymptote a/c.", code="OUT_OF_RANGE")
    disc = max(0.0, qb * qb - 4.0 * qa * qc)
    return (-qb + math.sqrt(disc)) / (2.0 * qa)


def _reinhard_forward(x: float, white_point: float | None = None) -> tuple[float, float]:
    if white_point is None:
        y = x / (1.0 + x)
        dy = 1.0 / ((1.0 + x) ** 2)
        return y, dy
    inv_lw2 = 1.0 / (white_point * white_point)
    y = (x * (1.0 + x * inv_lw2)) / (1.0 + x)
    # y = (x + inv_lw2*x^2)/(1+x) => dy = ((1 + 2*inv_lw2*x)*(1+x) - (x + inv_lw2*x^2)) / (1+x)^2
    dy = (1.0 + 2.0 * inv_lw2 * x + inv_lw2 * x * x) / ((1.0 + x) ** 2)
    return y, dy


def _reinhard_inverse(y: float, white_point: float | None = None) -> float:
    if white_point is None:
        if y >= 1.0 - 1.0e-14:
            raise PhotogrammetryOracleError("Simple Reinhard inverse requires y < 1.", code="OUT_OF_RANGE")
        return y / (1.0 - y)
    inv_lw2 = 1.0 / (white_point * white_point)
    # inv_lw2 * x^2 + (1 - y) * x - y = 0
    qb = 1.0 - y
    disc = max(0.0, qb * qb + 4.0 * inv_lw2 * y)
    return (-qb + math.sqrt(disc)) / (2.0 * inv_lw2)


def _default_colorimetry_problem() -> dict[str, Any]:
    return {
        "srgb_samples": [
            [0.85, 0.32, 0.18],
            [0.20, 0.65, 0.78],
            [0.95, 0.92, 0.88],
            [0.02, 0.05, 0.12],
        ],
        "ciede2000_pair": {
            # Sharma, Wu & Dalal (2005) Table 1 Pair #1 -> exact ground truth Delta-E_00 = 2.0425
            "lab1": [50.0, 2.6772, -79.7751],
            "lab2": [50.0, 0.0, -82.7485],
            "kL": 1.0,
            "kC": 1.0,
            "kH": 1.0,
        },
        "blackbody_temp_K": 6504.0,
        "tonemap_hdr_values": [0.0, 0.05, 0.18, 0.5, 1.0, 2.5, 6.0, 12.0],
        "reinhard_white_point": 8.0,
    }


def _verify_colorimetry_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    # 1. Verify sRGB <-> XYZ <-> Lab forward parity AND exact round-trip
    max_srgb_rt = 0.0
    max_xyz_rt = 0.0
    for s_in, conv in zip(inputs["srgb_samples"], result["color_conversions"]):
        s_orig = np.asarray(s_in, dtype=np.float64)
        xyz_exp = SRGB_TO_XYZ_MAT @ _srgb_to_linear(s_orig)
        lab_exp = _xyz_to_lab(xyz_exp)
        xyz = np.asarray(conv["xyz_d65"], dtype=np.float64)
        lab = np.asarray(conv["cielab_d65"], dtype=np.float64)
        xyz_re = _lab_to_xyz(lab)
        lin_re = XYZ_TO_SRGB_MAT @ xyz_re
        srgb_re = _linear_to_srgb(lin_re)
        max_xyz_rt = max(
            max_xyz_rt,
            float(np.max(np.abs(xyz - xyz_exp))),
            float(np.max(np.abs(lab - lab_exp))),
            float(np.max(np.abs(xyz - xyz_re))),
        )
        max_srgb_rt = max(max_srgb_rt, float(np.max(np.abs(s_orig - srgb_re))))

    # 2. Verify CIEDE2000 recomputation, symmetry & identity
    cp = inputs["ciede2000_pair"]
    de_ab = _ciede2000(cp["lab1"], cp["lab2"], cp["kL"], cp["kC"], cp["kH"])
    de_ba = _ciede2000(cp["lab2"], cp["lab1"], cp["kL"], cp["kC"], cp["kH"])
    de_aa = _ciede2000(cp["lab1"], cp["lab1"], cp["kL"], cp["kC"], cp["kH"])
    de_parity = abs(de_ab - float(result["ciede2000"]["delta_e_00"]))
    de_sym = abs(de_ab - de_ba)

    # 3. Verify Planckian blackbody CCT round-trip
    T0 = float(inputs["blackbody_temp_K"])
    bb = result["blackbody_cct"]
    x0, y0, _, _ = _planckian_xy_uv(T0)
    cct_inv = _xy_to_cct_duv(x0, y0)
    cct_rt_err = abs(cct_inv["cct_planckian_K"] - T0)
    duv_err = abs(cct_inv["duv_cie1960"])
    cct_parity = abs(cct_inv["cct_planckian_K"] - float(bb["recovered_cct_planckian_K"]))

    # 4. Verify ACES & Reinhard strict monotonicity and forward/inverse roundtrip
    xs = [float(v) for v in inputs["tonemap_hdr_values"]]
    Lw = float(inputs["reinhard_white_point"])
    tm = result["tonemapping"]
    max_aces_rt = 0.0
    max_rein_rt = 0.0
    max_rein_ext_rt = 0.0
    all_derivs_pos = True
    for row in tm["curve_samples"]:
        x = float(row["hdr_x"])
        ya, dya = _aces_forward(x)
        xa_rec = _aces_inverse(ya)
        yr, dyr = _reinhard_forward(x, None)
        xr_rec = _reinhard_inverse(yr, None)
        yre, dyre = _reinhard_forward(x, Lw)
        xre_rec = _reinhard_inverse(yre, Lw)
        if dya <= 0.0 or dyr <= 0.0 or dyre <= 0.0:
            all_derivs_pos = False
        max_aces_rt = max(max_aces_rt, abs(xa_rec - x), abs(ya - float(row["aces_unclamped"])))
        max_rein_rt = max(max_rein_rt, abs(xr_rec - x), abs(yr - float(row["reinhard_simple"])))
        max_rein_ext_rt = max(max_rein_ext_rt, abs(xre_rec - x), abs(yre - float(row["reinhard_extended"])))

    # Strict monotonicity across sorted distinct HDR inputs
    sorted_pairs = sorted(tm["curve_samples"], key=lambda r: float(r["hdr_x"]))
    strictly_mono = True
    for i in range(len(sorted_pairs) - 1):
        if float(sorted_pairs[i + 1]["hdr_x"]) > float(sorted_pairs[i]["hdr_x"]):
            if not (
                float(sorted_pairs[i + 1]["aces_unclamped"]) > float(sorted_pairs[i]["aces_unclamped"])
                and float(sorted_pairs[i + 1]["reinhard_simple"]) > float(sorted_pairs[i]["reinhard_simple"])
                and float(sorted_pairs[i + 1]["reinhard_extended"]) > float(sorted_pairs[i]["reinhard_extended"])
            ):
                strictly_mono = False

    checks = {
        "srgb_xyz_cielab_roundtrip_exact": max_srgb_rt < 1.0e-11 and max_xyz_rt < 1.0e-12,
        "ciede2000_symmetry_identity_and_parity": de_parity < 1.0e-13 and de_sym < 1.0e-13 and de_aa == 0.0,
        "planckian_blackbody_cct_and_duv_roundtrip": cct_rt_err < 0.05 and duv_err < 1.0e-9 and cct_parity < 1.0e-9,
        "tonemapping_strict_monotonicity_and_analytical_inverse": (
            all_derivs_pos and strictly_mono and max_aces_rt < 1.0e-10 and max_rein_rt < 1.0e-10 and max_rein_ext_rt < 1.0e-10
        ),
    }
    residuals = {
        "srgb_xyz_lab_max_roundtrip_err": max_srgb_rt,
        "ciede2000_symmetry_err": de_sym,
        "planckian_cct_roundtrip_err_K": cct_rt_err,
        "planckian_locus_duv_err": duv_err,
        "aces_inverse_max_err": max_aces_rt,
        "reinhard_inverse_max_err": max_rein_rt,
        "reinhard_ext_inverse_max_err": max_rein_ext_rt,
    }
    return checks, residuals


def solve_colorimetry_and_tonemapping(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 8: CIE XYZ <-> sRGB <-> CIELAB, CIEDE2000, Planckian CCT & ACES/Reinhard tone-mapping."""
    allowed = frozenset({"srgb_samples", "ciede2000_pair", "blackbody_temp_K", "chromaticity_xy", "tonemap_hdr_values", "reinhard_white_point"})
    _assert_allowed_keys(params, allowed, "colorimetry_and_tonemapping")
    defaults = _default_colorimetry_problem()

    srgb_mat = _assert_float_matrix(params.get("srgb_samples", defaults["srgb_samples"]), "srgb_samples", cols=3, min_rows=1, max_rows=MAX_COLORS)
    if float(np.min(srgb_mat)) < 0.0 or float(np.max(srgb_mat)) > 1.0:
        raise PhotogrammetryOracleError("srgb_samples channels must lie in [0, 1].", code="OUT_OF_RANGE")

    raw_cp = params.get("ciede2000_pair", defaults["ciede2000_pair"])
    if not isinstance(raw_cp, Mapping):
        raise PhotogrammetryOracleError("ciede2000_pair must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(raw_cp, frozenset({"lab1", "lab2", "kL", "kC", "kH"}), "ciede2000_pair")
    lab1 = _assert_float_vector(raw_cp.get("lab1"), "ciede2000_pair.lab1", length=3)
    lab2 = _assert_float_vector(raw_cp.get("lab2"), "ciede2000_pair.lab2", length=3)
    kL = _assert_strict_float(raw_cp.get("kL", 1.0), "ciede2000_pair.kL", strictly_gt=0.0, hi=100.0)
    kC = _assert_strict_float(raw_cp.get("kC", 1.0), "ciede2000_pair.kC", strictly_gt=0.0, hi=100.0)
    kH = _assert_strict_float(raw_cp.get("kH", 1.0), "ciede2000_pair.kH", strictly_gt=0.0, hi=100.0)

    T_bb = _assert_strict_float(params.get("blackbody_temp_K", defaults["blackbody_temp_K"]), "blackbody_temp_K", lo=1200.0, hi=35_000.0)
    raw_xy = params.get("chromaticity_xy")
    xy_query: list[float] | None = None
    if raw_xy is not None:
        xy_query = _assert_float_vector(raw_xy, "chromaticity_xy", length=2, strictly_gt=0.0, hi=1.0)
        if xy_query[0] + xy_query[1] >= 1.0:
            raise PhotogrammetryOracleError("chromaticity_xy must satisfy x + y < 1.", code="OUT_OF_RANGE")

    hdr_vals = _assert_float_vector(
        params.get("tonemap_hdr_values", defaults["tonemap_hdr_values"]),
        "tonemap_hdr_values",
        min_len=2,
        max_len=128,
        lo=0.0,
        hi=1e5,
    )
    Lw = _assert_strict_float(params.get("reinhard_white_point", defaults["reinhard_white_point"]), "reinhard_white_point", strictly_gt=0.1, hi=1e6)

    conversions: list[dict[str, Any]] = []
    for i in range(srgb_mat.shape[0]):
        srgb = srgb_mat[i]
        lin = _srgb_to_linear(srgb)
        xyz = SRGB_TO_XYZ_MAT @ lin
        lab = _xyz_to_lab(xyz)
        xyz_rt = _lab_to_xyz(lab)
        srgb_rt = _linear_to_srgb(XYZ_TO_SRGB_MAT @ xyz_rt)
        s_sum = float(np.sum(xyz))
        xy_c = [float(xyz[0] / s_sum), float(xyz[1] / s_sum)] if s_sum > 1.0e-15 else [0.31271, 0.32902]
        conversions.append(
            {
                "srgb": srgb.tolist(),
                "linear_rgb": lin.tolist(),
                "xyz_d65": xyz.tolist(),
                "cie_xy": xy_c,
                "cielab_d65": lab.tolist(),
                "roundtrip_srgb": srgb_rt.tolist(),
                "roundtrip_max_err": float(np.max(np.abs(srgb - srgb_rt))),
            }
        )

    de00 = _ciede2000(lab1, lab2, kL, kC, kH)
    de00_rev = _ciede2000(lab2, lab1, kL, kC, kH)

    x_bb, y_bb, u_bb, v_bb = _planckian_xy_uv(T_bb)
    cct_bb = _xy_to_cct_duv(x_bb, y_bb)
    cct_custom = _xy_to_cct_duv(xy_query[0], xy_query[1]) if xy_query is not None else None

    tm_samples: list[dict[str, float]] = []
    for x in hdr_vals:
        ya, dya = _aces_forward(x)
        xa_inv = _aces_inverse(ya)
        yr, dyr = _reinhard_forward(x, None)
        xr_inv = _reinhard_inverse(yr, None)
        yre, dyre = _reinhard_forward(x, Lw)
        xre_inv = _reinhard_inverse(yre, Lw)
        tm_samples.append(
            {
                "hdr_x": x,
                "aces_unclamped": ya,
                "aces_clamped": max(0.0, min(1.0, ya)),
                "aces_derivative": dya,
                "aces_inverse_x": xa_inv,
                "reinhard_simple": yr,
                "reinhard_simple_derivative": dyr,
                "reinhard_simple_inverse_x": xr_inv,
                "reinhard_extended": yre,
                "reinhard_extended_derivative": dyre,
                "reinhard_extended_inverse_x": xre_inv,
            }
        )

    normalized_inputs = {
        "srgb_samples": srgb_mat.tolist(),
        "ciede2000_pair": {"lab1": lab1, "lab2": lab2, "kL": kL, "kC": kC, "kH": kH},
        "blackbody_temp_K": T_bb,
        "chromaticity_xy": xy_query,
        "tonemap_hdr_values": hdr_vals,
        "reinhard_white_point": Lw,
    }
    result = {
        "color_conversions": conversions,
        "ciede2000": {
            "delta_e_00": de00,
            "delta_e_00_reversed": de00_rev,
            "symmetry_err": abs(de00 - de00_rev),
        },
        "blackbody_cct": {
            "input_temp_K": T_bb,
            "planckian_xy": [x_bb, y_bb],
            "planckian_uv_1960": [u_bb, v_bb],
            "recovered_cct_planckian_K": cct_bb["cct_planckian_K"],
            "recovered_cct_mccamy_K": cct_bb["cct_mccamy_K"],
            "recovered_duv_cie1960": cct_bb["duv_cie1960"],
            "custom_chromaticity_cct": cct_custom,
        },
        "tonemapping": {
            "reinhard_white_point": Lw,
            "aces_asymptote": _ACES_A / _ACES_C,
            "curve_samples": tm_samples,
        },
    }
    checks, residuals = _verify_colorimetry_witness(normalized_inputs, result)
    return _seal_action_response("colorimetry_and_tonemapping", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 12. OpenAI Tool Schema, Anti-Tamper Certificate Verifier & Multi-Form Dispatch
# ---------------------------------------------------------------------------

_ACTION_HANDLERS: dict[str, Any] = {
    "epipolar_and_triangulation": solve_epipolar_and_triangulation,
    "pnp_and_homography_calibration": solve_pnp_and_homography_calibration,
    "gaussian_splatting_3dgs": solve_gaussian_splatting_3dgs,
    "optical_raytracing_abcd_and_snell": solve_optical_raytracing_abcd_and_snell,
    "seidel_aberrations_and_psf": solve_seidel_aberrations_and_psf,
    "pbr_brdf_and_radiometry": solve_pbr_brdf_and_radiometry,
    "drone_photogrammetry_gsd_and_bundle": solve_drone_photogrammetry_gsd_and_bundle,
    "colorimetry_and_tonemapping": solve_colorimetry_and_tonemapping,
}

_DOMAIN_VERIFIERS: dict[str, Any] = {
    "epipolar_and_triangulation": _verify_epipolar_witness,
    "pnp_and_homography_calibration": _verify_pnp_homography_witness,
    "gaussian_splatting_3dgs": _verify_3dgs_witness,
    "optical_raytracing_abcd_and_snell": _verify_abcd_snell_witness,
    "seidel_aberrations_and_psf": _verify_seidel_psf_witness,
    "pbr_brdf_and_radiometry": _verify_pbr_radiometry_witness,
    "drone_photogrammetry_gsd_and_bundle": _verify_drone_ba_witness,
    "colorimetry_and_tonemapping": _verify_colorimetry_witness,
}


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Wave-81 Tool #200 — Machine-checked Photogrammetry, Multi-View Geometry "
                "(8-pt Fundamental/Essential/4-pose cheirality/DLT+GN triangulation, Homography, "
                "Zhang calibration, Brown-Conrady distortion, SO(3) manifold PnP, Sparse Schur LM "
                "Bundle Adjustment), Zwicker EWA 3D Gaussian Splatting (SH RGB + analytical gradients), "
                "Optical Raytracing (ABCD matrices, 3D Snell & Fresnel, Seidel/Zernike/Airy/MTF/achromatic), "
                "Cook-Torrance GGX PBR BRDF, Radiometry/Sensor SNR/EV100, and CIE Colorimetry/CIEDE2000/ACES "
                "Tone-Mapping witness oracle with independent SHA-256 certificates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Photogrammetry, optics, radiometry, or 3DGS engine to invoke.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional nested parameter object for the selected action (top-level keys also accepted).",
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


PHOTOGRAMMETRY_OPTICAL_RAYTRACING_3D_SPLATTING_ORACLE_SCHEMA = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA = PHOTOGRAMMETRY_OPTICAL_RAYTRACING_3D_SPLATTING_ORACLE_SCHEMA
TOOL_SCHEMA = PHOTOGRAMMETRY_OPTICAL_RAYTRACING_3D_SPLATTING_ORACLE_SCHEMA


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Independently re-verify constant-time SHA-256 digests AND mathematical domain invariants."""
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "reasons": ["Response must be a JSON object."]}

    if response.get("ok") is not True or response.get("certificate_verified") is not True:
        reasons.append("Response ok/certificate_verified flag is not True.")
    if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
        reasons.append("Owner-sovereign contract missing or mutated.")

    action = response.get("action")
    if action not in _DOMAIN_VERIFIERS:
        return {"valid": False, "reasons": [f"Unknown or missing action: {action!r}."]}

    cert = response.get("certificate")
    inputs = response.get("inputs")
    result = response.get("result")
    if not isinstance(cert, Mapping) or not isinstance(inputs, Mapping) or not isinstance(result, Mapping):
        return {"valid": False, "reasons": ["Response missing 'certificate', 'inputs', or 'result' object."]}

    try:
        clean_in = _sanitize_for_strict_json(inputs)
        clean_res = _sanitize_for_strict_json(result)
        exp_in_sha = _canonical_sha256(clean_in)
        exp_res_sha = _canonical_sha256(clean_res)
    except Exception as exc:
        return {"valid": False, "reasons": [f"Non-finite or invalid JSON in response: {exc}"]}

    if not hmac.compare_digest(exp_in_sha, str(cert.get("inputs_sha256", ""))):
        reasons.append("certificate.inputs_sha256 mismatch.")
    if not hmac.compare_digest(exp_res_sha, str(cert.get("result_sha256", ""))):
        reasons.append("certificate.result_sha256 mismatch.")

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
    got_cert_sha = str(cert.get("sha256", ""))
    got_top_sha = str(response.get("sha256", ""))
    if not hmac.compare_digest(exp_cert_sha, got_cert_sha):
        reasons.append("certificate.sha256 mismatch.")
    if not hmac.compare_digest(exp_cert_sha, got_top_sha):
        reasons.append("top-level response.sha256 mismatch.")
    if cert.get("action") != action:
        reasons.append("certificate.action does not match response.action.")
    if cert.get("all_checks_passed") is not True:
        reasons.append("certificate.all_checks_passed is not True.")

    # Independent domain mathematical re-verification (defeats full-rehash forgery!)
    re_checks: dict[str, bool] = {}
    re_residuals: dict[str, Any] = {}
    try:
        re_checks, re_residuals = _DOMAIN_VERIFIERS[action](clean_in, clean_res)
    except Exception as exc:
        reasons.append(f"Domain independent verifier threw error: {type(exc).__name__}: {exc}")
    else:
        failed_re = [k for k, v in re_checks.items() if v is not True]
        if failed_re:
            reasons.append(f"Independent domain re-verification failed checks: {failed_re}.")

    return {
        "valid": len(reasons) == 0,
        "action": action,
        "reasons": reasons,
        "reverified_checks": re_checks,
        "reverified_residuals": re_residuals,
        "sha256": exp_cert_sha,
    }


def dispatch_photogrammetry_optical_raytracing_3d_splatting_oracle(
    payload: Any = _UNSET,
    params: Any = _UNSET,
    *,
    action: str | None = None,
) -> dict[str, Any]:
    """Unified fail-closed entry point for all 8 Wave-81 Photogrammetry/Optics/3DGS engines."""
    chosen_action: str | None = None
    try:
        if action is not None:
            chosen_action = _assert_strict_str(action, "action")
            if payload is _UNSET or payload is None:
                p_dict: dict[str, Any] = {}
            elif isinstance(payload, str):
                p_dict = _decode_json_object_str(payload, "payload")
            elif isinstance(payload, Mapping):
                p_dict = dict(payload)
            else:
                return _error_response(
                    f"When 'action' kwarg is provided, 'payload' must be a dict or JSON object string, got {type(payload).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        elif params is not _UNSET:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response("First argument must be a non-empty action name string.", code="INVALID_ACTION")
            chosen_action = payload.strip()
            if params is None:
                return _error_response("Second argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(params, str):
                p_dict = _decode_json_object_str(params, "params")
            elif isinstance(params, Mapping):
                p_dict = dict(params)
            else:
                return _error_response(
                    f"Second argument 'params' must be a dict or JSON object string, got {type(params).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        else:
            if payload is _UNSET or payload is None:
                return _error_response("Payload cannot be None or omitted.", code="NONE_ARGS")
            if isinstance(payload, str):
                stripped = payload.strip()
                if not stripped or not stripped.startswith("{"):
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
    except PhotogrammetryOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch = dispatch_photogrammetry_optical_raytracing_3d_splatting_oracle
run_tool = dispatch_photogrammetry_optical_raytracing_3d_splatting_oracle
execute_tool = dispatch_photogrammetry_optical_raytracing_3d_splatting_oracle
run_photogrammetry_optical_raytracing_3d_splatting_oracle = dispatch_photogrammetry_optical_raytracing_3d_splatting_oracle


# ---------------------------------------------------------------------------
# 13. 16-Invariant Self-Certification Suite & Constant-Time Receipt Verifier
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

    if not validate_owner_sovereign_contract(receipt.get("owner_sovereign")):
        reasons.append("owner_sovereign contract invalid.")
    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) != 16 or not all(v is True for v in checks.values()):
        reasons.append("Invariants check map incomplete (expected 16/16 True).")

    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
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
        return {"valid": False, "reasons": [f"Invalid JSON in receipt: {exc}"], "file_sha256": file_sha}
    verdict = verify_certification_receipt_dict(doc)
    verdict["file_sha256"] = file_sha
    verdict["file_bytes"] = len(raw_bytes)
    verdict["path"] = str(p)
    return verdict


verify_receipt = verify_certification_receipt


def run_self_certification(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute all 16 machine-checked photogrammetry, optics & 3DGS invariants."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Normalized 8-pt F (rank-2 + x'^T F x ~= 0), Essential Demazure cubic & 4-pose cheirality recovery
    r_epi = dispatch({"action": "epipolar_and_triangulation"})
    R_gt_epi = _so3_exp(np.array([0.06, -0.22, 0.04], dtype=np.float64))
    t_gt_epi = np.array([-0.85, 0.08, 0.14], dtype=np.float64)
    t_gt_u = t_gt_epi / float(np.linalg.norm(t_gt_epi))
    R_est_epi = np.asarray(r_epi["result"]["essential_and_pose"]["R"], dtype=np.float64)
    t_est_epi = np.asarray(r_epi["result"]["essential_and_pose"]["t_unit"], dtype=np.float64)
    checks["inv01_epipolar_8pt_fundamental_essential_4pose_cheirality"] = bool(
        r_epi.get("ok")
        and r_epi.get("certificate_verified")
        and r_epi["result"]["fundamental"]["max_algebraic_error"] < 1.0e-9
        and r_epi["result"]["fundamental"]["rank2_ratio_s3_over_s1"] < 1.0e-12
        and r_epi["result"]["essential_and_pose"]["demazure_cubic_frob_err"] < 1.0e-12
        and r_epi["result"]["essential_and_pose"]["cheirality_positive_count"] == 16
        and float(np.linalg.norm(R_est_epi - R_gt_epi, ord="fro")) < 1.0e-9
        and float(np.linalg.norm(t_est_epi - t_gt_u)) < 1.0e-9
    )

    # Inv 02: DLT + Midpoint + Gauss-Newton 3D triangulation (noiseless + noisy GN gain) & stereo depth uncertainty
    rng = np.random.default_rng(seed)
    epi_def = _default_epipolar_problem()
    pts1_noisy = (np.asarray(epi_def["pts1"]) + rng.normal(0.0, 0.15, size=(16, 2))).tolist()
    pts2_noisy = (np.asarray(epi_def["pts2"]) + rng.normal(0.0, 0.15, size=(16, 2))).tolist()
    r_epi_noisy = dispatch(
        {
            "action": "epipolar_and_triangulation",
            "pts1": pts1_noisy,
            "pts2": pts2_noisy,
            "K1": epi_def["K1"],
            "K2": epi_def["K2"],
            "stereo": epi_def["stereo"],
        }
    )
    st_res = r_epi["result"]["stereo_depth"]
    checks["inv02_triangulation_dlt_midpoint_gn_and_stereo_uncertainty"] = bool(
        r_epi["result"]["triangulation"]["rmse_gauss_newton_px"] < 1.0e-9
        and r_epi_noisy.get("ok")
        and r_epi_noisy.get("certificate_verified")
        and r_epi_noisy["result"]["triangulation"]["rmse_gauss_newton_px"]
        < r_epi_noisy["result"]["triangulation"]["rmse_dlt_px"]
        and r_epi_noisy["result"]["triangulation"]["rmse_gauss_newton_px"] < 1.0
        and abs(st_res["depth_m"] - 5.0) < 1.0e-12
        and abs(st_res["sigma_depth_m"] - (25.0 / 200.0) * 0.25) < 1.0e-12
    )

    # Inv 03: Normalized DLT+LM Homography, Zhang 4-view planar calibration & Brown-Conrady Newton undistortion
    r_pnp = dispatch({"action": "pnp_and_homography_calibration"})
    zh = r_pnp["result"]["zhang_calibration"]
    checks["inv03_homography_zhang_calibration_and_brown_conrady"] = bool(
        r_pnp.get("ok")
        and r_pnp.get("certificate_verified")
        and r_pnp["result"]["homography"]["rmse_px"] < 1.0e-10
        and abs(zh["fx"] - 850.0) < 1.0e-7
        and abs(zh["fy"] - 860.0) < 1.0e-7
        and abs(zh["cx"] - 320.0) < 1.0e-7
        and abs(zh["cy"] - 240.0) < 1.0e-7
        and r_pnp["result"]["distortion"]["max_roundtrip_error_px"] < 1.0e-11
    )

    # Inv 04: PnP DLT + SO(3) manifold Gauss-Newton refinement with active lens distortion
    R_pnp_gt = _so3_exp(np.array([0.18, -0.26, 0.12], dtype=np.float64))
    t_pnp_gt = np.array([0.15, -0.10, 3.20], dtype=np.float64)
    pnp_out = r_pnp["result"]["pnp"]
    checks["inv04_pnp_dlt_gauss_newton_so3_manifold"] = bool(
        pnp_out["orthogonality_err"] < 1.0e-12
        and abs(pnp_out["det_R"] - 1.0) < 1.0e-12
        and pnp_out["rmse_px"] < 1.0e-9
        and float(np.linalg.norm(np.asarray(pnp_out["R"]) - R_pnp_gt, ord="fro")) < 1.0e-9
        and float(np.linalg.norm(np.asarray(pnp_out["t"]) - t_pnp_gt)) < 1.0e-9
        and r_pnp["certificate"]["residuals"]["pnp_jacobian_fd_rel_err"] < 1.0e-6
    )

    # Inv 05: 3DGS Zwicker EWA covariance, perspective Jacobian J & deg-0/1/2 Spherical Harmonics RGB
    r_3dgs = dispatch({"action": "gaussian_splatting_3dgs"})
    res_3dgs = r_3dgs["certificate"]["residuals"]
    checks["inv05_3dgs_zwicker_ewa_projection_and_sh_rgb"] = bool(
        r_3dgs.get("ok")
        and r_3dgs.get("certificate_verified")
        and res_3dgs["min_eig_sigma3d"] > 0.0
        and res_3dgs["min_eig_sigma2d"] >= 0.3
        and res_3dgs["perspective_jacobian_fd_rel_err"] < 1.0e-8
        and r_3dgs["result"]["sorted_splats"][0]["sh_degree"] == 2
        and r_3dgs["result"]["sorted_splats"][1]["sh_degree"] == 1
    )

    # Inv 06: 3DGS front-to-back alpha compositing + analytical gradients vs central FD < 1e-7
    checks["inv06_3dgs_alpha_compositing_and_analytical_gradients"] = bool(
        res_3dgs["transmittance_partition_unity_err"] < 1.0e-13
        and res_3dgs["dC_dalpha_fd_max_err"] < 1.0e-8
        and res_3dgs["dC_dc_fd_max_err"] < 1.0e-8
        and res_3dgs["dL_dmean2d_fd_max_err"] < 1.0e-8
    )

    # Inv 07: Paraxial ABCD cascade unimodularity (including GRIN + thick lens + dielectric interface) & DoF
    r_abcd = dispatch({"action": "optical_raytracing_abcd_and_snell"})
    r_abcd_multi = dispatch(
        {
            "action": "optical_raytracing_abcd_and_snell",
            "abcd_elements": [
                {"type": "free_space", "d": 10.0, "n": 1.0},
                {"type": "spherical_interface", "n1": 1.0, "n2": 1.5, "R": 50.0},
                {"type": "grin", "g": 0.05, "L": 12.0, "n0": 1.5},
                {"type": "curved_mirror", "R": 120.0},
            ],
            "input_ray": [2.0, 0.01],
        }
    )
    checks["inv07_abcd_ray_transfer_unimodularity_thick_lens_and_dof"] = bool(
        r_abcd.get("ok")
        and r_abcd.get("certificate_verified")
        and r_abcd["result"]["abcd"]["unimodularity_err"] < 1.0e-13
        and r_abcd["result"]["depth_of_field"]["hyperfocal_mm"] > 29_000.0
        and r_abcd_multi.get("ok")
        and r_abcd_multi.get("certificate_verified")
        and abs(r_abcd_multi["result"]["abcd"]["det_M"] - (1.0 / 1.5)) < 1.0e-13
    )

    # Inv 08: Exact 3D vector Snell + Fresnel TE/TM (R+T=1), Brewster Rp == 0, and TIR
    th_b = math.atan2(1.5168, 1.0)
    r_brew = dispatch(
        {
            "action": "optical_raytracing_abcd_and_snell",
            "snell_fresnel": {
                "incident_dir": [math.sin(th_b), 0.0, -math.cos(th_b)],
                "surface_normal": [0.0, 0.0, 1.0],
                "n1": 1.0,
                "n2": 1.5168,
            },
        }
    )
    r_tir = dispatch(
        {
            "action": "optical_raytracing_abcd_and_snell",
            "snell_fresnel": {
                "incident_dir": [math.sin(math.radians(55.0)), 0.0, -math.cos(math.radians(55.0))],
                "surface_normal": [0.0, 0.0, 1.0],
                "n1": 1.5168,
                "n2": 1.0,
            },
        }
    )
    checks["inv08_3d_vector_snell_fresnel_brewster_and_tir"] = bool(
        r_abcd["certificate"]["residuals"]["fresnel_Rs_plus_Ts_err"] < 1.0e-13
        and r_abcd["certificate"]["residuals"]["fresnel_Rp_plus_Tp_err"] < 1.0e-13
        and r_brew.get("ok")
        and r_brew["result"]["snell_fresnel"]["R_p_TM"] < 1.0e-14
        and r_tir.get("ok")
        and r_tir["result"]["snell_fresnel"]["total_internal_reflection"] is True
        and r_tir["result"]["snell_fresnel"]["R_s_TE"] == 1.0
        and r_tir["result"]["snell_fresnel"]["T_s_TE"] == 0.0
    )

    # Inv 09: Airy disk PSF, Bessel J_1 zero, encircled energy ~83.78%, Abbe limit & circular MTF
    r_seid = dispatch({"action": "seidel_aberrations_and_psf"})
    ee_first_zero = next(
        s["encircled_energy"] for s in r_seid["result"]["diffraction"]["airy_psf_samples"] if s["r_over_r_airy"] == 1.0
    )
    checks["inv09_seidel_airy_psf_abbe_and_mtf"] = bool(
        r_seid.get("ok")
        and r_seid.get("certificate_verified")
        and abs(ee_first_zero - 0.837785) < 1.0e-5
        and r_seid["result"]["mtf"]["mtf_diffraction_limited"][0] == 1.0
        and r_seid["result"]["mtf"]["mtf_diffraction_limited"][-1] == 0.0
        and r_seid["certificate"]["residuals"]["bessel_J1_at_airy_zero"] < 1.0e-14
    )

    # Inv 10: Zernike Parseval RMS vs pupil quadrature, Maréchal Strehl & achromatic doublet f_F == f_C
    ad_res = r_seid["result"]["achromatic_doublet"]
    checks["inv10_zernike_wavefront_marechal_strehl_and_achromatic_doublet"] = bool(
        r_seid["certificate"]["residuals"]["zernike_orthonormality_err"] < 1.0e-12
        and r_seid["certificate"]["residuals"]["zernike_parseval_vs_quad_rms_err"] < 1.0e-12
        and r_seid["result"]["zernike_wavefront"]["diffraction_limited_marechal"] is True
        and abs(ad_res["f_F_mm"] - ad_res["f_C_mm"]) < 1.0e-9
        and ad_res["chromatic_sum_residual"] < 1.0e-13
    )

    # Inv 11: Cook-Torrance GGX PBR BRDF Helmholtz reciprocity, NDF norm == 1, energy conservation <= 1
    r_pbr = dispatch({"action": "pbr_brdf_and_radiometry"})
    r_pbr_metal = dispatch(
        {
            "action": "pbr_brdf_and_radiometry",
            "brdf": {
                "light_dir": [0.2, 0.1, math.sqrt(0.95)],
                "view_dir": [-0.6, 0.3, math.sqrt(0.55)],
                "normal": [0.0, 0.0, 1.0],
                "roughness": 0.15,
                "metallic": 1.0,
                "albedo_rgb": [0.98, 0.82, 0.54],
            },
        }
    )
    checks["inv11_cook_torrance_ggx_reciprocity_and_energy_conservation"] = bool(
        r_pbr.get("ok")
        and r_pbr.get("certificate_verified")
        and r_pbr["result"]["cook_torrance_brdf"]["helmholtz_reciprocity_err"] < 1.0e-13
        and r_pbr["certificate"]["residuals"]["ggx_ndf_integral_err"] < 1.0e-8
        and r_pbr["result"]["cook_torrance_brdf"]["energy_conserving"] is True
        and r_pbr_metal.get("ok")
        and r_pbr_metal["result"]["cook_torrance_brdf"]["energy_conserving"] is True
    )

    # Inv 12: Radiometry solid angle, Lambertian pi*L, CMOS SNR/DR & EV100 exposure triangle
    checks["inv12_radiometry_sensor_snr_dr_and_ev100_triangle"] = bool(
        r_pbr["certificate"]["residuals"]["radiometry_parity_err"] < 1.0e-12
        and r_pbr["certificate"]["residuals"]["sensor_snr_rel_err"] < 1.0e-12
        and r_pbr["certificate"]["residuals"]["ev100_reciprocity_err"] < 1.0e-12
        and r_pbr["result"]["sensor"]["dynamic_range_stops"] > 12.0
    )

    # Inv 13: Drone GSD / overlap / B-H vertical accuracy & Sparse Schur-Complement LM Bundle Adjustment
    r_ba = dispatch({"action": "drone_photogrammetry_gsd_and_bundle"})
    ba_out = r_ba["result"]["bundle_adjustment"]
    checks["inv13_drone_gsd_flight_planning_and_sparse_lm_bundle_adjustment"] = bool(
        r_ba.get("ok")
        and r_ba.get("certificate_verified")
        and r_ba["result"]["mission"]["gsd_cm_px"] > 2.5
        and ba_out["converged"] is True
        and ba_out["rmse_before_px"] > 5.0
        and ba_out["rmse_after_px"] < 1.0e-7
        and ba_out["rmse_after_px"] < 1.0e-6 * ba_out["rmse_before_px"]
    )

    # Inv 14: CIE XYZ <-> sRGB <-> CIELAB, Sharma CIEDE2000 pair #1 (2.0425), Planckian CCT & ACES/Reinhard
    r_col = dispatch({"action": "colorimetry_and_tonemapping"})
    checks["inv14_colorimetry_xyz_srgb_lab_ciede2000_cct_and_tonemapping"] = bool(
        r_col.get("ok")
        and r_col.get("certificate_verified")
        and r_col["certificate"]["residuals"]["srgb_xyz_lab_max_roundtrip_err"] < 1.0e-11
        and abs(r_col["result"]["ciede2000"]["delta_e_00"] - 2.0425) < 1.0e-4
        and r_col["certificate"]["residuals"]["planckian_cct_roundtrip_err_K"] < 0.05
        and r_col["certificate"]["residuals"]["aces_inverse_max_err"] < 1.0e-10
        and r_col["certificate"]["residuals"]["reinhard_ext_inverse_max_err"] < 1.0e-10
    )

    # Inv 15: Anti-tamper verifier accepts honest, rejects mutated + full-rehash forged, & 5-form dispatch + schema
    honest_all = [r_epi, r_pnp, r_3dgs, r_abcd, r_seid, r_pbr, r_ba, r_col]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_all)

    tampered_val = copy.deepcopy(r_col)
    tampered_val["result"]["ciede2000"]["delta_e_00"] += 0.5
    reject_mut = not verify_oracle_response_certificate(tampered_val)["valid"]

    # Forge ALL SHA-256 digests over mathematically falsified ACES output -> domain verifier MUST catch!
    forged = copy.deepcopy(r_col)
    forged["result"]["ciede2000"]["delta_e_00"] = 99.0
    forged["certificate"]["result_sha256"] = _canonical_sha256(forged["result"])
    seal_f = {
        "action": forged["certificate"]["action"],
        "verifier_version": forged["certificate"]["verifier_version"],
        "inputs_sha256": forged["certificate"]["inputs_sha256"],
        "result_sha256": forged["certificate"]["result_sha256"],
        "checks": forged["certificate"]["checks"],
        "residuals": forged["certificate"]["residuals"],
        "all_checks_passed": True,
    }
    f_sha = _canonical_sha256(seal_f)
    forged["certificate"]["sha256"] = f_sha
    forged["sha256"] = f_sha
    reject_forged = not verify_oracle_response_certificate(forged)["valid"]

    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    p_pay = {"action": "colorimetry_and_tonemapping", "blackbody_temp_K": 5500.0}
    p_in = {"blackbody_temp_K": 5500.0}
    d1 = dispatch(p_pay)
    d2 = dispatch("colorimetry_and_tonemapping", p_in)
    d3 = dispatch(_strict_dumps(p_pay))
    d4 = dispatch({"action": "colorimetry_and_tonemapping", "params": p_in})
    d5 = dispatch(action="colorimetry_and_tonemapping", payload=p_in)
    checks["inv15_anti_tamper_verifier_and_multiform_dispatcher_schema"] = bool(
        honest_ok
        and reject_mut
        and reject_forged
        and schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 8
        and d1["sha256"] == d2["sha256"] == d3["sha256"] == d4["sha256"] == d5["sha256"]
    )

    # Inv 16: Adversarial fail-closed strict JSON, path-traversal guard, determinism & bounded runtime
    deep_obj: dict[str, Any] = {"x": 1}
    for _ in range(22):
        deep_obj = {"x": deep_obj}
    bad_inputs: list[Any] = [
        None,
        {},
        {"action": "nonexistent_optics_action"},
        {"action": "colorimetry_and_tonemapping", "blackbody_temp_K": float("nan")},
        {"action": "colorimetry_and_tonemapping", "blackbody_temp_K": float("inf")},
        {"action": "colorimetry_and_tonemapping", "blackbody_temp_K": True},
        {"action": "epipolar_and_triangulation", "pts1": [[0.0, 0.0]], "pts2": [[0.0, 0.0]]},
        {"action": "gaussian_splatting_3dgs", "gaussians": []},
        {"action": "optical_raytracing_abcd_and_snell", "params": deep_obj},
        "{not-json",
        12345,
        ["bad"],
    ]
    adv_ok = True
    for bad in bad_inputs:
        rb = dispatch(bad)
        if rb.get("ok") is not False or rb.get("certificate_verified") is not False or not _strict_dumps(rb):
            adv_ok = False
            break
    path_blocked = False
    try:
        _validate_safe_out_path("../escape_cert.json")
    except PhotogrammetryOracleError:
        path_blocked = True

    r_3dgs_rep = dispatch({"action": "gaussian_splatting_3dgs"})
    r_ba_rep = dispatch({"action": "drone_photogrammetry_gsd_and_bundle"})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_adversarial_fail_closed_strict_json_determinism_and_runtime"] = bool(
        adv_ok
        and path_blocked
        and r_3dgs["sha256"] == r_3dgs_rep["sha256"]
        and r_ba["sha256"] == r_ba_rep["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 20_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "epipolar_max_alg_err": r_epi["result"]["fundamental"]["max_algebraic_error"],
        "epipolar_triangulation_gn_rmse_px": r_epi["result"]["triangulation"]["rmse_gauss_newton_px"],
        "zhang_fx": zh["fx"],
        "pnp_rmse_px": pnp_out["rmse_px"],
        "3dgs_dC_dalpha_fd_max_err": res_3dgs["dC_dalpha_fd_max_err"],
        "3dgs_dC_dc_fd_max_err": res_3dgs["dC_dc_fd_max_err"],
        "abcd_unimodularity_err": r_abcd["result"]["abcd"]["unimodularity_err"],
        "brewster_Rp": r_brew["result"]["snell_fresnel"]["R_p_TM"],
        "airy_radius_um": r_seid["result"]["diffraction"]["airy_radius_um"],
        "achromatic_fF_minus_fC_mm": ad_res["longitudinal_color_F_minus_C_mm"],
        "brdf_reciprocity_err": r_pbr["result"]["cook_torrance_brdf"]["helmholtz_reciprocity_err"],
        "sensor_snr_db": r_pbr["result"]["sensor"]["snr_db"],
        "drone_gsd_cm_px": r_ba["result"]["mission"]["gsd_cm_px"],
        "ba_rmse_before_px": ba_out["rmse_before_px"],
        "ba_rmse_after_px": ba_out["rmse_after_px"],
        "ciede2000_sharma_pair1": r_col["result"]["ciede2000"]["delta_e_00"],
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
            raise PhotogrammetryOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_photogrammetry_optical_raytracing_3d_splatting_oracle = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 14. CLI Entrypoint (`--self-cert`, `--out-json`/`--out`, `--verify-receipt`, ...)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-81 — Tool #200: Photogrammetry, Multi-View Geometry, Optical Raytracing, "
            "Radiometry, Colorimetry & 3D Gaussian Splatting Witness Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("self-cert", "certify", "verify-receipt", "dispatch", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--self-cert",
        "--certify",
        dest="self_cert",
        action="store_true",
        help=f"Run full 16-invariant self-certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        "--out-json",
        dest="out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run live 16-invariant demo without disk write.")
    parser.add_argument("--dispatch", type=str, default=None, help="Execute a JSON payload object directly.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify constant-time SHA-256 integrity of a certification receipt JSON file.",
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

    if args.dispatch is not None or args.command == "dispatch":
        if args.dispatch is None:
            print(_strict_dumps(_error_response("Missing --dispatch JSON payload."), indent=2))
            return 1
        res = dispatch(args.dispatch)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = dispatch(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = run_self_certification(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.self_cert or args.command in ("self-cert", "certify") or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except PhotogrammetryOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = run_self_certification(out_path=out_p, seed=args.seed)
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
    "PhotogrammetryOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_epipolar_and_triangulation",
    "solve_pnp_and_homography_calibration",
    "solve_gaussian_splatting_3dgs",
    "solve_optical_raytracing_abcd_and_snell",
    "solve_seidel_aberrations_and_psf",
    "solve_pbr_brdf_and_radiometry",
    "solve_drone_photogrammetry_gsd_and_bundle",
    "solve_colorimetry_and_tonemapping",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_photogrammetry_optical_raytracing_3d_splatting_oracle",
    "certify_oracle",
    "run_certification",
    "PHOTOGRAMMETRY_OPTICAL_RAYTRACING_3D_SPLATTING_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_photogrammetry_optical_raytracing_3d_splatting_oracle",
    "run_photogrammetry_optical_raytracing_3d_splatting_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
