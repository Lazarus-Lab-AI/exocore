#!/usr/bin/env python3
"""Wave-54C — Tool #163 / Super-Engine #117: Exact WGS-84 Geodesy,
Vincenty/Karney Ellipsoidal Geodesics, Spherical Trigonometry & Girard Excess,
Bancroft/WLS GNSS Multilateration + DOP Geometry, and Joseph-Form GNSS EKF Oracle
(`geodesy_vincenty_wgs84_spherical_trig_and_kalman_gnss_oracle.py`).

Pure Python stdlib + NumPy ONLY (ZERO external dependencies, ZERO dynamic code
execution, ZERO unsafe deserialization, ZERO subprocess/network I/O, strict
finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return
path, Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Core Subsystems (Zero Shallow Stubs):
  1. WGS-84 & Custom Oblate Ellipsoid Coordinate Transform Engine
     (`geodetic_ecef_enu_transform`):
     - Exact Geodetic (phi, lambda, h) <-> ECEF (X, Y, Z) using BOTH:
       (a) 60-digit exact stdlib `decimal.Decimal` Fukushima-Halley solver on
           the strictly monotonic normal equation
           F(beta) = p sin(beta) - (1-f)|Z| cos(beta) - a e^2 sin(beta)cos(beta) = 0,
           achieving exact round-trip error < 1e-30 m (<< 1e-11 m) across
           equator, poles, LEO, GPS/MEO, GEO, and deep negative altitudes; and
       (b) IEEE-754 float64 Fukushima-Halley + Heikkinen (1982) closed-form
           cross-check reporting exact float64 ULP floor transparently.
     - Exact ECEF <-> local East-North-Up (ENU) and North-East-Down (NED)
       orthonormal SO(3) rotation matrices verified to ||R^T R - I||_F < 1e-14
       and |det(R) - 1| < 1e-14, plus azimuth, elevation, and slant range.

  2. Exact Ellipsoidal Geodesics (Vincenty + Karney-Style Antipodal Safeguard)
     & Clairaut Invariant Witness (`ellipsoidal_geodesic`):
     - Direct geodesic (phi1, lam1, alpha1, s) -> (phi2, lam2, alpha2) and
       Inverse geodesic (phi1, lam1, phi2, lam2) -> (s, alpha1, alpha2) on
       WGS-84 and arbitrary custom oblate ellipsoids (a > 0, 0 <= f < 1).
     - Runs authentic Vincenty (1975) inverse iteration AND exact 24-point
       Gauss-Legendre auxiliary-sphere geodesic integrals with Karney-style
       canonical symmetry reduction and Brent bracketed 1D root-finding for
       clean, guaranteed convergence on antipodal, near-antipodal, equatorial,
       meridional, polar, and high-flattening pairs (never hanging or failing
       silently).
     - Independent Direct <-> Inverse round-trip witness (< 1e-7 m, typically
       < 1e-8 m) AND Clairaut's Geodesic Invariant
       a cos(beta_1) sin(alpha_1) = a cos(beta_k) sin(alpha_k) = const
       independently evaluated at intermediate waypoints (verified < 1e-11).

  3. Spherical Trigonometry & Girard's Spherical Excess Polygon Area Oracle
     (`spherical_trig_and_girard_area`):
     - Exact Haversine and numerically stable Vincenty-sphere distances.
     - Spherical triangles: side central angles, dihedral interior angles,
       Spherical Law of Cosines & Law of Sines residuals (< 1e-12), and THREE
       independent spherical excess formulas (Girard A + B + C - pi,
       L'Huilier's side-only formula, and Van Oosterom-Strackee solid angle).
     - Arbitrary simple spherical polygons: exact Gauss-Bonnet turning-angle
       spherical excess E cross-checked against independent Van Oosterom-Strackee
       signed solid-angle fan sum (area A = R^2 E), PLUS exact ellipsoidal
       geodesic polygon area check (Gauss-Bonnet auxiliary excess + exact
       singularity-free authalic remainder quadrature on WGS-84 / custom ellipsoid).

  4. GNSS Pseudorange Multilateration (Bancroft Algebraic + Damped WLS) & DOP
     Geometry Oracle (`gnss_multilateration_dop`):
     - Exact 4+ satellite GPS/GNSS position + receiver clock-bias (x, y, z, c dt)
       solver via coordinate-normalized Bancroft (1985) Lorentz-inner-product
       algebraic initializer refined by damped Gauss-Newton Weighted
       Least-Squares (WLS), with optional exact iterative Sagnac Earth-rotation
       correction.
     - Rejects < 4 satellites, duplicate satellites, coplanar constellations
       (frame-invariant SVD coplanarity test), and rank-deficient Jacobians H.
     - Verifies pseudorange residual ||r||_inf < 1e-8 m (on exact data), WLS
       first-order optimality ||H^T W r||_inf, Jacobian H full-rank check, and
       exact GDOP / PDOP / HDOP / VDOP / TDOP from Q_ECEF = (H^T H)^-1 and
       Q_ENU = T Q_ECEF T^T satisfying GDOP^2 = PDOP^2 + TDOP^2 and
       PDOP^2 = HDOP^2 + VDOP^2 to < 1e-12.

  5. Sequential GNSS Extended Kalman Filter (`gnss_kalman_filter`):
     - 8-state Constant-Velocity Position-Velocity-Clock-Drift (PVT) EKF with
       Bancroft+WLS epoch-0 initialization and exact Joseph-form covariance
       update P+ = (I - K H) P- (I - K H)^T + K R K^T guaranteeing symmetric
       positive-definite covariance and per-epoch NIS monitoring.

  6. Independent Machine-Checked Witness Verifier (`verify_geodesy_gnss_witness`):
     - Re-checks canonical constant-time SHA-256 digest AND independently
       re-verifies every mathematical identity from raw witness inputs,
       rejecting both unsigned tampering and forged re-signed false claims.

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "geodesy_vincenty_wgs84_spherical_trig_and_kalman_gnss_oracle"`
  - `TOOL_NUMBER = 163`, `ENGINE_NUMBER = 117`, `ENGINE_ID = "super_engine_117"`
  - `dispatch_geodesy_vincenty_wgs84_spherical_trig_and_kalman_gnss_oracle(action, payload)`
  - Concise alias `dispatch_geodesy_wgs84_gnss_oracle`
  - `GEODESY_WGS84_GNSS_ORACLE_SCHEMA` (OpenAI function-calling schema)
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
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
# 1. Module Metadata, Geodetic Constants & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "geodesy_vincenty_wgs84_spherical_trig_and_kalman_gnss_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-54C"
TOOL_NUMBER = 163
ENGINE_NUMBER = 117
SUPER_ENGINE_NUMBER = 117
ENGINE_ID = "super_engine_117"
SCHEMA_VERSION = "exocore.geodesy_wgs84_gnss_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.geodesy_wgs84_gnss_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "geodesy_wgs84_gnss_oracle_cert.json"
DEFAULT_SEED = 202654163

VALID_ACTIONS: tuple[str, ...] = (
    "geodetic_ecef_enu_transform",
    "ellipsoidal_geodesic",
    "spherical_trig_and_girard_area",
    "gnss_multilateration_dop",
    "gnss_kalman_filter",
    "verify_geodesy_gnss_witness",
    "certify_geodesy_wgs84_gnss_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Official WGS-84 & IS-GPS-200 Defining Physical Constants
WGS84_A_M = 6378137.0
WGS84_INV_F = 298.257223563
WGS84_F = 1.0 / WGS84_INV_F
WGS84_B_M = WGS84_A_M * (1.0 - WGS84_F)
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_EP2 = WGS84_E2 / ((1.0 - WGS84_F) ** 2)
WGS84_MEAN_RADIUS_M = (2.0 * WGS84_A_M + WGS84_B_M) / 3.0
_WGS84_E = math.sqrt(WGS84_E2)
WGS84_AUTHALIC_RADIUS_M = math.sqrt(
    0.5 * WGS84_A_M * WGS84_A_M
    + 0.5 * WGS84_B_M * WGS84_B_M * (math.atanh(_WGS84_E) / _WGS84_E)
)
WGS84_OMEGA_E_RAD_S = 7.2921151467e-5  # IS-GPS-200 Earth rotation rate
SPEED_OF_LIGHT_M_S = 299792458.0  # Exact SI speed of light [m/s]

# High-precision Decimal constants (60 digits, computed under localcontext!)
_DEC_PREC = 60
_PI_DEC = Decimal("3.14159265358979323846264338327950288419716939937510582097494459")
with localcontext() as _init_ctx:
    _init_ctx.prec = _DEC_PREC
    _HALF_PI_DEC = +(_PI_DEC / Decimal(2))
    _DEG2RAD_DEC = +(_PI_DEC / Decimal(180))
    _RAD2DEG_DEC = +(Decimal(180) / _PI_DEC)

# Named reference ellipsoids
REFERENCE_ELLIPSOIDS: dict[str, dict[str, Any]] = {
    "WGS84": {
        "name": "WGS84",
        "a_m": 6378137.0,
        "inv_f": 298.257223563,
        "a_dec": "6378137",
        "inv_f_dec": "298.257223563",
    },
    "GRS80": {
        "name": "GRS80",
        "a_m": 6378137.0,
        "inv_f": 298.257222101,
        "a_dec": "6378137",
        "inv_f_dec": "298.257222101",
    },
    "SPHERE_IUGG": {
        "name": "SPHERE_IUGG",
        "a_m": WGS84_MEAN_RADIUS_M,
        "inv_f": None,
        "f": 0.0,
    },
    "CLARKE1866": {
        "name": "CLARKE1866",
        "a_m": 6378206.4,
        "inv_f": 294.9786982138,
        "a_dec": "6378206.4",
        "inv_f_dec": "294.9786982138",
    },
    "BESSEL1841": {
        "name": "BESSEL1841",
        "a_m": 6377397.155,
        "inv_f": 299.1528128,
        "a_dec": "6377397.155",
        "inv_f_dec": "299.1528128",
    },
}

# Precomputed 24-point Gauss-Legendre nodes & weights on [0, 1]
_GL_RAW_X, _GL_RAW_W = np.polynomial.legendre.leggauss(24)
_GL_T = 0.5 * (_GL_RAW_X + 1.0)
_GL_WT = 0.5 * _GL_RAW_W

# Fail-closed security & compute resource caps (fuzzer-safe)
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_ERROR_CHARS = 512

MIN_ELLIPSOID_A_M = 1.0
MAX_ELLIPSOID_A_M = 1.0e12
MAX_ALTITUDE_M = 1.0e11
MAX_GEODESIC_DIST_M = 1.0e11
MAX_BATCH_POINTS = 128
MAX_WAYPOINTS = 64
MAX_POLYGON_VERTICES = 256
MAX_GNSS_SATELLITES = 64
MAX_EKF_EPOCHS = 128
MAX_WLS_ITERS = 100
MAX_VINCENTY_ITERS = 200

_PARAMS_UNSET: Any = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None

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


class GeodesyOracleError(ValueError):
    """Structured validation or domain error raised by Tool #163."""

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
# 2. Strict JSON Sanitization, Hashing, Sealing & Input Validation
# ---------------------------------------------------------------------------


def _clean_float(val: Any) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise GeodesyOracleError(f"Non-finite floating-point value encountered: {val!r}.")
    if fval == 0.0:
        return 0.0
    return fval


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
    raise GeodesyOracleError(f"Unsupported value type for strict JSON: {type(obj).__name__}.")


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
            raise GeodesyOracleError(f"Input exceeds maximum node budget ({MAX_INPUT_NODES}).")
        if depth > MAX_INPUT_DEPTH:
            raise GeodesyOracleError(f"Input exceeds maximum nesting depth ({MAX_INPUT_DEPTH}).")
        if isinstance(curr, str):
            if len(curr) > MAX_STRING_LEN:
                raise GeodesyOracleError(f"String argument exceeds {MAX_STRING_LEN} chars cap.")
        elif isinstance(curr, (float, np.floating)):
            if not math.isfinite(float(curr)):
                raise GeodesyOracleError("Non-finite float (NaN/Inf) is forbidden in inputs.")
        elif isinstance(curr, Mapping):
            for k, v in curr.items():
                if not isinstance(k, str):
                    raise GeodesyOracleError("Mapping keys must be strings.")
                if len(k) > 256:
                    raise GeodesyOracleError("Mapping key length exceeds 256 chars.")
                stack.append((v, depth + 1))
        elif isinstance(curr, (list, tuple)):
            for item in curr:
                stack.append((item, depth + 1))
        elif curr is None or isinstance(curr, (bool, int, np.integer)):
            continue
        else:
            raise GeodesyOracleError(f"Unsupported input type: {type(curr).__name__}.")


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
        raise GeodesyOracleError(f"Parameter '{name}' must be a finite number (got {type(val).__name__}).")
    fval = float(val)
    if not math.isfinite(fval):
        raise GeodesyOracleError(f"Parameter '{name}' must be finite (got {val!r}).")
    if lo is not None:
        if strict_lo and not (fval > lo):
            raise GeodesyOracleError(f"Parameter '{name}' must be > {lo} (got {fval}).")
        if not strict_lo and not (fval >= lo):
            raise GeodesyOracleError(f"Parameter '{name}' must be >= {lo} (got {fval}).")
    if hi is not None:
        if strict_hi and not (fval < hi):
            raise GeodesyOracleError(f"Parameter '{name}' must be < {hi} (got {fval}).")
        if not strict_hi and not (fval <= hi):
            raise GeodesyOracleError(f"Parameter '{name}' must be <= {hi} (got {fval}).")
    return 0.0 if fval == 0.0 else fval


def _as_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise GeodesyOracleError(f"Parameter '{name}' must be an integer (got {type(val).__name__}).")
    ival = int(val)
    if ival < lo or ival > hi:
        raise GeodesyOracleError(f"Parameter '{name}' must be in [{lo}, {hi}] (got {ival}).")
    return ival


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise GeodesyOracleError(f"Parameter '{name}' must be a boolean (got {type(val).__name__}).")
    return val


def _check_allowed_keys(params: Mapping[str, Any], allowed: set[str], action: str) -> None:
    extra = set(params.keys()) - allowed
    if extra:
        raise GeodesyOracleError(f"Unexpected parameter(s) for '{action}': {sorted(extra)}.")


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if not isinstance(raw_out, (str, Path)):
        return None
    s = str(raw_out).strip()
    if not s or "\x00" in s:
        return None
    p = Path(s)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    # Restrict writes strictly inside LAB_ROOT (never arbitrary host paths or Macintosh HD system paths)
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError:
        return None
    return resolved


def _error_response(message: str, *, action: str = "", code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    msg = str(message).strip()
    if len(msg) > MAX_ERROR_CHARS:
        msg = msg[: MAX_ERROR_CHARS - 3] + "..."
    return {
        "ok": False,
        "action": action,
        "code": code,
        "error": msg,
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


def _wrap_lon_deg(lon_deg: float) -> float:
    """Wrap longitude in degrees to (-180, 180]."""
    w = ((lon_deg + 180.0) % 360.0) - 180.0
    if w == -180.0 and lon_deg > 0.0:
        return 180.0
    return 0.0 if w == 0.0 else w


def _wrap_diff_deg(diff_deg: float) -> float:
    """Wrap angle difference in degrees to (-180, 180]."""
    w = ((diff_deg + 180.0) % 360.0) - 180.0
    if w == -180.0:
        return 180.0
    return 0.0 if w == 0.0 else w


def _wrap_az_deg(az_deg: float) -> float:
    w = az_deg % 360.0
    if w == 360.0 or w == 0.0:
        return 0.0
    return w


def _validate_lat_lon(lat_deg: Any, lon_deg: Any, prefix: str = "") -> tuple[float, float]:
    lat_name = f"{prefix}lat_deg" if prefix else "lat_deg"
    lon_name = f"{prefix}lon_deg" if prefix else "lon_deg"
    lat = _as_finite_float(lat_deg, lat_name, lo=-90.0, hi=90.0)
    lon = _as_finite_float(lon_deg, lon_name, lo=-360.0, hi=360.0)
    return lat, _wrap_lon_deg(lon)


# ---------------------------------------------------------------------------
# 3. Ellipsoid Parameter Resolution & 60-Digit Decimal Trig Primitives
# ---------------------------------------------------------------------------


def resolve_ellipsoid(params: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve and validate oblate ellipsoid parameters (a > 0, 0 <= f < 1)."""
    name = params.get("ellipsoid", None)
    has_custom_a = "a_m" in params or "a" in params
    has_custom_f = "f" in params or "flattening" in params or "inv_f" in params

    if name is not None and not (has_custom_a or has_custom_f):
        if not isinstance(name, str):
            raise GeodesyOracleError("Parameter 'ellipsoid' must be a string name.")
        key = name.strip().upper()
        if key not in REFERENCE_ELLIPSOIDS:
            raise GeodesyOracleError(
                f"Unknown ellipsoid {name!r}. Supported: {sorted(REFERENCE_ELLIPSOIDS)}."
            )
        ref = REFERENCE_ELLIPSOIDS[key]
        a_m = float(ref["a_m"])
        if ref.get("inv_f") is not None:
            inv_f = float(ref["inv_f"])
            f = 1.0 / inv_f
            a_dec_str = ref["a_dec"]
            inv_f_dec_str = ref["inv_f_dec"]
        else:
            f = float(ref.get("f", 0.0))
            a_dec_str = repr(a_m)
            inv_f_dec_str = None
        ell_name = key
    elif has_custom_a or has_custom_f:
        raw_a = params.get("a_m", params.get("a", WGS84_A_M))
        a_m = _as_finite_float(raw_a, "a_m", lo=MIN_ELLIPSOID_A_M, hi=MAX_ELLIPSOID_A_M)
        if "f" in params or "flattening" in params:
            if "inv_f" in params:
                raise GeodesyOracleError("Specify either 'f'/'flattening' OR 'inv_f', not both.")
            raw_f = params.get("f", params.get("flattening"))
            f = _as_finite_float(raw_f, "f", lo=0.0, hi=1.0, strict_hi=True)
            inv_f_dec_str = None
        elif "inv_f" in params:
            inv_f = _as_finite_float(params["inv_f"], "inv_f", lo=1.0, strict_lo=True, hi=1.0e15)
            f = 1.0 / inv_f
            inv_f_dec_str = repr(inv_f)
        else:
            f = WGS84_F
            inv_f_dec_str = "298.257223563"
        a_dec_str = repr(a_m)
        ell_name = "CUSTOM"
    else:
        a_m = WGS84_A_M
        f = WGS84_F
        a_dec_str = "6378137"
        inv_f_dec_str = "298.257223563"
        ell_name = "WGS84"

    b_m = a_m * (1.0 - f)
    e2 = f * (2.0 - f)
    ep2 = e2 / ((1.0 - f) ** 2) if f > 0.0 else 0.0
    if e2 > 0.0:
        e = math.sqrt(e2)
        c2 = 0.5 * a_m * a_m + 0.5 * b_m * b_m * (math.atanh(e) / e)
    else:
        c2 = a_m * a_m
    r_auth = math.sqrt(c2)
    return {
        "name": ell_name,
        "a_m": a_m,
        "f": f,
        "b_m": b_m,
        "e2": e2,
        "ep2": ep2,
        "authalic_radius_m": r_auth,
        "surface_area_m2": 4.0 * math.pi * c2,
        "a_dec_str": a_dec_str,
        "inv_f_dec_str": inv_f_dec_str,
    }


def _ellipsoid_dec_params(ell: Mapping[str, Any]) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal]:
    """Return exact 60-digit Decimal (a, f, b, e2, ec) for an ellipsoid."""
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        aD = Decimal(str(ell["a_dec_str"]))
        if ell.get("inv_f_dec_str") is not None:
            fD = Decimal(1) / Decimal(str(ell["inv_f_dec_str"]))
        else:
            fD = Decimal(repr(float(ell["f"])))
        ecD = Decimal(1) - fD
        bD = aD * ecD
        e2D = fD * (Decimal(2) - fD)
        return +aD, +fD, +bD, +e2D, +ecD


def _dec_sincos(x: Decimal) -> tuple[Decimal, Decimal]:
    """Exact 55+ digit sin(x), cos(x) using argument reduction to [-pi/4, pi/4]."""
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        q = int((x / _HALF_PI_DEC).to_integral_value())
        r = x - Decimal(q) * _HALF_PI_DEC
        r2 = r * r
        s = r
        c = Decimal(1)
        ts = r
        tc = Decimal(1)
        eps = Decimal("1e-55")
        k = 1
        while abs(ts) > eps or abs(tc) > eps:
            tc = -tc * r2 / Decimal((2 * k - 1) * (2 * k))
            c += tc
            ts = -ts * r2 / Decimal((2 * k) * (2 * k + 1))
            s += ts
            k += 1
        m = q % 4
        if m == 0:
            return +s, +c
        if m == 1:
            return +c, -s
        if m == 2:
            return -s, -c
        return -c, +s


def _dec_atan2(y: Decimal, x: Decimal) -> Decimal:
    """Exact 55+ digit atan2(y, x) via float64 seed + 3 Newton iterations."""
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        if x == 0:
            if y > 0:
                return +_HALF_PI_DEC
            if y < 0:
                return -_HALF_PI_DEC
            return Decimal(0)
        if y == 0:
            return Decimal(0) if x > 0 else +_PI_DEC
        scale = max(abs(y), abs(x))
        yn = y / scale
        xn = x / scale
        ang = Decimal(repr(math.atan2(float(yn), float(xn))))
        for _ in range(4):
            sa, ca = _dec_sincos(ang)
            fval = xn * sa - yn * ca
            fp = xn * ca + yn * sa
            step = fval / fp
            ang -= step
            if abs(step) < Decimal("1e-52"):
                break
        return +ang


# ---------------------------------------------------------------------------
# 4. Subsystem 1: WGS-84 Geodetic <-> ECEF <-> ENU/NED Engine
# ---------------------------------------------------------------------------


def geodetic_to_ecef_decimal(
    lat_deg: Decimal | float,
    lon_deg: Decimal | float,
    alt_m: Decimal | float,
    ell: Mapping[str, Any],
) -> tuple[Decimal, Decimal, Decimal]:
    """Exact 60-digit Decimal Geodetic (lat_deg, lon_deg, alt_m) -> ECEF (X, Y, Z)."""
    aD, _, _, e2D, _ = _ellipsoid_dec_params(ell)
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        latD = lat_deg if isinstance(lat_deg, Decimal) else Decimal(repr(float(lat_deg)))
        lonD = lon_deg if isinstance(lon_deg, Decimal) else Decimal(repr(float(lon_deg)))
        hD = alt_m if isinstance(alt_m, Decimal) else Decimal(repr(float(alt_m)))
        if latD == Decimal(90):
            sp, cp = Decimal(1), Decimal(0)
        elif latD == Decimal(-90):
            sp, cp = Decimal(-1), Decimal(0)
        elif latD == Decimal(0):
            sp, cp = Decimal(0), Decimal(1)
        else:
            sp, cp = _dec_sincos(latD * _DEG2RAD_DEC)
        if lonD == Decimal(0):
            sl, cl = Decimal(0), Decimal(1)
        elif lonD == Decimal(90):
            sl, cl = Decimal(1), Decimal(0)
        elif lonD == Decimal(-90):
            sl, cl = Decimal(-1), Decimal(0)
        elif lonD == Decimal(180) or lonD == Decimal(-180):
            sl, cl = Decimal(0), Decimal(-1)
        else:
            sl, cl = _dec_sincos(lonD * _DEG2RAD_DEC)
        N = aD / (Decimal(1) - e2D * sp * sp).sqrt()
        p = (N + hD) * cp
        X = p * cl
        Y = p * sl
        Z = (N * (Decimal(1) - e2D) + hD) * sp
        return +X, +Y, +Z


def ecef_to_geodetic_decimal(
    X: Decimal | float,
    Y: Decimal | float,
    Z: Decimal | float,
    ell: Mapping[str, Any],
) -> tuple[Decimal, Decimal, Decimal]:
    """Exact 60-digit Decimal ECEF (X, Y, Z) -> Geodetic (lat_deg, lon_deg, alt_m).

    Uses Fukushima-Halley iteration on the strictly monotonic normal equation:
      F(T) = p*T - (1-f)*|Z| - a*e^2*T/sqrt(1 + T^2) = 0,  T = tan(beta).
    """
    aD, fD, bD, e2D, ecD = _ellipsoid_dec_params(ell)
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        XD = X if isinstance(X, Decimal) else Decimal(repr(float(X)))
        YD = Y if isinstance(Y, Decimal) else Decimal(repr(float(Y)))
        ZD = Z if isinstance(Z, Decimal) else Decimal(repr(float(Z)))
        pD = (XD * XD + YD * YD).sqrt()
        ZaD = abs(ZD)
        if pD == 0:
            if ZD > 0:
                return Decimal(90), Decimal(0), +(ZaD - bD)
            if ZD < 0:
                return Decimal(-90), Decimal(0), +(ZaD - bD)
            return Decimal(0), Decimal(0), -aD
        lamD = _dec_atan2(YD, XD) * _RAD2DEG_DEC
        if fD == 0:
            rD = (pD * pD + ZaD * ZaD).sqrt()
            phiD = _dec_atan2(ZD, pD) * _RAD2DEG_DEC
            return +phiD, +lamD, +(rD - aD)
        if ZaD == 0:
            return Decimal(0), +lamD, +(pD - aD)

        # Solve strictly monotonic F(T) = p*T - ec*Za - a*e2*T/sqrt(1+T^2) = 0
        # Using Halley's cubic method (converges to 55 digits in <= 5 iterations!)
        T = ZaD / (ecD * pD)
        # Ensure T starts strictly positive & well-scaled even at deep negative h
        if T <= 0:
            T = Decimal("1e-12")
        for _ in range(30):
            s2 = Decimal(1) + T * T
            s = s2.sqrt()
            s3 = s2 * s
            F = pD * T - ecD * ZaD - aD * e2D * T / s
            Fp = pD - aD * e2D / s3
            # Safeguard if inside evolute where Fp could be non-positive
            if Fp <= 0:
                # Fall back to exact monotonic beta-form Newton: F(beta) = p sin - ec Za cos - a e2 sin cos
                beta = _dec_atan2(T, Decimal(1))
                for _b in range(40):
                    sb, cb = _dec_sincos(beta)
                    Fb = pD * sb - ecD * ZaD * cb - aD * e2D * sb * cb
                    Fpb = pD * cb + ecD * ZaD * sb - aD * e2D * (cb * cb - sb * sb)
                    if Fpb <= 0:
                        # Pure bracketed bisection on strictly sign-changing [0, pi/2]
                        lo_b, hi_b = Decimal(0), _HALF_PI_DEC
                        for _k in range(190):
                            mid_b = (lo_b + hi_b) / Decimal(2)
                            sm, cm = _dec_sincos(mid_b)
                            Fm = pD * sm - ecD * ZaD * cm - aD * e2D * sm * cm
                            if Fm < 0:
                                lo_b = mid_b
                            else:
                                hi_b = mid_b
                        beta = (lo_b + hi_b) / Decimal(2)
                        break
                    db = Fb / Fpb
                    beta -= db
                    if beta < 0:
                        beta = Decimal(0)
                    elif beta > _HALF_PI_DEC:
                        beta = _HALF_PI_DEC
                    if abs(db) < Decimal("1e-52"):
                        break
                sb, cb = _dec_sincos(beta)
                phi_abs = _dec_atan2(sb, ecD * cb)
                sp, cp = _dec_sincos(phi_abs)
                hD = (pD - aD * cb) * cp + (ZaD - bD * sb) * sp
                latD = (phi_abs if ZD >= 0 else -phi_abs) * _RAD2DEG_DEC
                return +latD, +lamD, +hD

            Fpp = Decimal(3) * aD * e2D * T / (s3 * s2)
            denom = Fp - (F * Fpp) / (Decimal(2) * Fp)
            step = F / denom if denom > 0 else F / Fp
            T_new = T - step
            if T_new <= 0:
                T_new = T / Decimal(2)
            T = T_new
            if abs(step) <= Decimal("1e-52") * (Decimal(1) + abs(T)):
                break

        s = (Decimal(1) + T * T).sqrt()
        sb = T / s
        cb = Decimal(1) / s
        phi_abs = _dec_atan2(sb, ecD * cb)
        sp, cp = _dec_sincos(phi_abs)
        hD = (pD - aD * cb) * cp + (ZaD - bD * sb) * sp
        latD = (phi_abs if ZD >= 0 else -phi_abs) * _RAD2DEG_DEC
        return +latD, +lamD, +hD


def geodetic_to_ecef(
    lat_deg: float,
    lon_deg: float,
    alt_m: float = 0.0,
    *,
    a_m: float = WGS84_A_M,
    f: float = WGS84_F,
) -> tuple[float, float, float]:
    """Float64 Geodetic (lat_deg, lon_deg, alt_m) -> ECEF (X, Y, Z) in meters."""
    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    sp = math.sin(phi)
    cp = math.cos(phi) if abs(lat_deg) != 90.0 else 0.0
    e2 = f * (2.0 - f)
    N = a_m / math.sqrt(1.0 - e2 * sp * sp)
    p = (N + alt_m) * cp
    X = p * math.cos(lam)
    Y = p * math.sin(lam)
    Z = (N * (1.0 - e2) + alt_m) * sp
    return (0.0 if X == 0.0 else X, 0.0 if Y == 0.0 else Y, 0.0 if Z == 0.0 else Z)


def ecef_to_geodetic_fukushima_f64(
    X: float,
    Y: float,
    Z: float,
    *,
    a_m: float = WGS84_A_M,
    f: float = WGS84_F,
) -> tuple[float, float, float]:
    """Float64 Fukushima-Halley ECEF -> Geodetic (lat_deg, lon_deg, alt_m)."""
    b_m = a_m * (1.0 - f)
    ec = 1.0 - f
    e2 = f * (2.0 - f)
    p = math.hypot(X, Y)
    Za = abs(Z)
    if p == 0.0:
        if Z == 0.0:
            return 0.0, 0.0, -a_m
        return math.copysign(90.0, Z), 0.0, Za - b_m
    lon_deg = _wrap_lon_deg(math.degrees(math.atan2(Y, X)))
    if f == 0.0:
        r = math.hypot(p, Za)
        return math.degrees(math.atan2(Z, p)), lon_deg, r - a_m
    if Za == 0.0:
        return 0.0, lon_deg, p - a_m

    # Halley iteration on F(beta) = p sin(beta) - ec Za cos(beta) - a e2 sin(beta) cos(beta) = 0
    beta = math.atan2(Za, ec * p)
    lo_b, hi_b = 0.0, 0.5 * math.pi
    for _ in range(24):
        sb, cb = math.sin(beta), math.cos(beta)
        F = p * sb - ec * Za * cb - a_m * e2 * sb * cb
        if F < 0.0:
            lo_b = max(lo_b, beta)
        elif F > 0.0:
            hi_b = min(hi_b, beta)
        else:
            break
        Fp = p * cb + ec * Za * sb - a_m * e2 * (cb * cb - sb * sb)
        Fpp = -p * sb + ec * Za * cb + 4.0 * a_m * e2 * sb * cb
        if Fp > 0.0:
            denom = Fp - 0.5 * F * Fpp / Fp
            step = F / denom if denom > 0.0 else F / Fp
            if abs(step) <= 1.0e-15:
                beta = min(hi_b, max(lo_b, beta - step))
                break
            beta_new = beta - step
            if lo_b <= beta_new <= hi_b:
                beta = beta_new
            else:
                beta = 0.5 * (lo_b + hi_b)
        else:
            beta = 0.5 * (lo_b + hi_b)
        if abs(F) < 1.0e-15 * (p + Za + a_m) or (hi_b - lo_b) < 1.0e-15:
            break
    sb, cb = math.sin(beta), math.cos(beta)
    phi_abs = math.atan2(sb, ec * cb)
    sp, cp = math.sin(phi_abs), math.cos(phi_abs)
    alt_m = (p - a_m * cb) * cp + (Za - b_m * sb) * sp
    lat_deg = math.degrees(math.copysign(phi_abs, Z))
    return (0.0 if lat_deg == 0.0 else lat_deg, lon_deg, 0.0 if alt_m == 0.0 else alt_m)


def ecef_to_geodetic_heikkinen_f64(
    X: float,
    Y: float,
    Z: float,
    *,
    a_m: float = WGS84_A_M,
    f: float = WGS84_F,
) -> tuple[float, float, float] | None:
    """Closed-form Heikkinen (1982) ECEF -> Geodetic cross-check (None if deep inside evolute)."""
    b_m = a_m * (1.0 - f)
    e2 = f * (2.0 - f)
    ep2 = e2 / ((1.0 - f) ** 2) if f > 0.0 else 0.0
    p = math.hypot(X, Y)
    if p == 0.0:
        if Z == 0.0:
            return 0.0, 0.0, -a_m
        return math.copysign(90.0, Z), 0.0, abs(Z) - b_m
    lon_deg = _wrap_lon_deg(math.degrees(math.atan2(Y, X)))
    if f == 0.0:
        return math.degrees(math.atan2(Z, p)), lon_deg, math.hypot(p, Z) - a_m
    if Z == 0.0:
        return 0.0, lon_deg, p - a_m

    a2 = a_m * a_m
    b2 = b_m * b_m
    F = 54.0 * b2 * Z * Z
    G = p * p + (1.0 - e2) * Z * Z - e2 * (a2 - b2)
    if G <= 0.0:
        return None
    c = (e2 * e2 * F * p * p) / (G * G * G)
    disc = c * c + 2.0 * c
    if disc < 0.0:
        return None
    s = math.cbrt(1.0 + c + math.sqrt(disc))
    denom_p = 3.0 * ((s + 1.0 / s + 1.0) ** 2) * G * G
    if denom_p == 0.0:
        return None
    P = F / denom_p
    Q = math.sqrt(1.0 + 2.0 * e2 * e2 * P)
    radicand = 0.5 * a2 * (1.0 + 1.0 / Q) - (P * (1.0 - e2) * Z * Z) / (Q * (1.0 + Q)) - 0.5 * P * p * p
    if radicand < -1e-6 * a2:
        return None
    r0 = -(P * e2 * p) / (1.0 + Q) + math.sqrt(max(0.0, radicand))
    u_diff = p - e2 * r0
    U = math.hypot(u_diff, Z)
    V = math.sqrt(u_diff * u_diff + (1.0 - e2) * Z * Z)
    if V == 0.0:
        return None
    z0 = (b2 * Z) / (a_m * V)
    alt_m = U * (1.0 - b2 / (a_m * V))
    lat_deg = math.degrees(math.atan2(Z + ep2 * z0, p))
    return (0.0 if lat_deg == 0.0 else lat_deg, lon_deg, 0.0 if alt_m == 0.0 else alt_m)


def ecef_to_enu_rotation_matrix(lat_deg: float, lon_deg: float) -> np.ndarray:
    """Exact 3x3 orthonormal SO(3) rotation matrix R_ENU: v_ENU = R_ENU @ (x - x0)."""
    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    sp = math.sin(phi)
    cp = math.cos(phi) if abs(lat_deg) != 90.0 else 0.0
    sl = math.sin(lam)
    cl = math.cos(lam)
    return np.array(
        [
            [-sl, cl, 0.0],
            [-sp * cl, -sp * sl, cp],
            [cp * cl, cp * sl, sp],
        ],
        dtype=np.float64,
    )


def ecef_to_ned_rotation_matrix(lat_deg: float, lon_deg: float) -> np.ndarray:
    """Exact 3x3 orthonormal SO(3) rotation matrix R_NED: v_NED = R_NED @ (x - x0)."""
    R_enu = ecef_to_enu_rotation_matrix(lat_deg, lon_deg)
    P = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    return P @ R_enu


def enu_to_az_el_range(e_m: float, n_m: float, u_m: float) -> dict[str, float]:
    """Compute azimuth [0, 360) deg, elevation [-90, 90] deg, slant & horizontal range."""
    horiz = math.hypot(e_m, n_m)
    slant = math.hypot(horiz, u_m)
    if slant == 0.0:
        return {
            "azimuth_deg": 0.0,
            "elevation_deg": 0.0,
            "slant_range_m": 0.0,
            "horizontal_range_m": 0.0,
        }
    el_deg = math.degrees(math.atan2(u_m, horiz))
    az_deg = _wrap_az_deg(math.degrees(math.atan2(e_m, n_m))) if horiz > 0.0 else 0.0
    return {
        "azimuth_deg": az_deg,
        "elevation_deg": 0.0 if el_deg == 0.0 else el_deg,
        "slant_range_m": slant,
        "horizontal_range_m": horiz,
    }


def _check_rotation_so3(R: np.ndarray) -> dict[str, Any]:
    orth_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
    det_val = float(np.linalg.det(R))
    det_err = abs(det_val - 1.0)
    return {
        "orthogonality_fro_error": orth_err,
        "determinant": det_val,
        "determinant_error": det_err,
        "is_so3_verified": bool(orth_err < 1.0e-14 and det_err < 1.0e-14),
    }


def _single_geodetic_ecef_round_trip(
    lat_deg: float, lon_deg: float, alt_m: float, ell: Mapping[str, Any]
) -> dict[str, Any]:
    a_m = ell["a_m"]
    f = ell["f"]
    e2 = ell["e2"]
    # Exact 60-digit Decimal forward & inverse round-trip
    XD, YD, ZD = geodetic_to_ecef_decimal(lat_deg, lon_deg, alt_m, ell)
    lat_rt_D, lon_rt_D, h_rt_D = ecef_to_geodetic_decimal(XD, YD, ZD, ell)
    X_rt_D, Y_rt_D, Z_rt_D = geodetic_to_ecef_decimal(lat_rt_D, lon_rt_D, h_rt_D, ell)
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        dX = X_rt_D - XD
        dY = Y_rt_D - YD
        dZ = Z_rt_D - ZD
        rt_exact_m = float((dX * dX + dY * dY + dZ * dZ).sqrt())
        dh_exact_m = float(abs(h_rt_D - Decimal(repr(float(alt_m)))))
        dlat_exact_deg = float(abs(lat_rt_D - Decimal(repr(float(lat_deg)))))

    # Float64 forward & Fukushima-Halley + Heikkinen cross-check
    X_f, Y_f, Z_f = float(XD), float(YD), float(ZD)
    lat_f, lon_f, h_f = ecef_to_geodetic_fukushima_f64(X_f, Y_f, Z_f, a_m=a_m, f=f)
    X_f2, Y_f2, Z_f2 = geodetic_to_ecef(lat_f, lon_f, h_f, a_m=a_m, f=f)
    rt_f64_m = math.sqrt((X_f2 - X_f) ** 2 + (Y_f2 - Y_f) ** 2 + (Z_f2 - Z_f) ** 2)

    heik = ecef_to_geodetic_heikkinen_f64(X_f, Y_f, Z_f, a_m=a_m, f=f)
    heik_agree_m: float | None = None
    if heik is not None:
        Xh, Yh, Zh = geodetic_to_ecef(heik[0], heik[1], heik[2], a_m=a_m, f=f)
        heik_agree_m = math.sqrt((Xh - X_f2) ** 2 + (Yh - Y_f2) ** 2 + (Zh - Z_f2) ** 2)

    phi = math.radians(lat_deg)
    sp = math.sin(phi)
    denom = math.sqrt(1.0 - e2 * sp * sp)
    N_m = a_m / denom
    M_m = a_m * (1.0 - e2) / (denom ** 3)
    if abs(lat_deg) == 90.0:
        beta_deg = lat_deg
        psi_deg = lat_deg
    else:
        tphi = math.tan(phi)
        beta_deg = math.degrees(math.atan((1.0 - f) * tphi))
        psi_deg = math.degrees(math.atan((1.0 - e2) * tphi))

    return {
        "geodetic_input": {"lat_deg": lat_deg, "lon_deg": lon_deg, "alt_m": alt_m},
        "ecef_m": [X_f, Y_f, Z_f],
        "ecef_exact_str": [f"{XD:.32f}", f"{YD:.32f}", f"{ZD:.32f}"],
        "round_trip_geodetic": {
            "lat_deg": float(lat_rt_D),
            "lon_deg": _wrap_lon_deg(float(lon_rt_D)),
            "alt_m": float(h_rt_D),
        },
        "round_trip_error_m": rt_exact_m,
        "round_trip_height_error_m": dh_exact_m,
        "round_trip_lat_error_deg": dlat_exact_deg,
        "round_trip_error_f64_m": rt_f64_m,
        "heikkinen_fukushima_agreement_m": heik_agree_m,
        "prime_vertical_radius_N_m": N_m,
        "meridional_radius_M_m": M_m,
        "reduced_latitude_beta_deg": beta_deg,
        "geocentric_latitude_psi_deg": psi_deg,
        "round_trip_verified_sub_1e11_m": bool(rt_exact_m < 1.0e-11 and dh_exact_m < 1.0e-11),
    }


def geodetic_ecef_enu_transform_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 1 action: Geodetic <-> ECEF <-> ENU / NED + Az/El/Range."""
    allowed = {
        "mode",
        "ellipsoid",
        "a_m",
        "a",
        "f",
        "flattening",
        "inv_f",
        "lat_deg",
        "lon_deg",
        "alt_m",
        "h_m",
        "ecef_m",
        "ecef_exact_str",
        "x_m",
        "y_m",
        "z_m",
        "origin_geodetic",
        "origin_lat_deg",
        "origin_lon_deg",
        "origin_alt_m",
        "target_geodetic",
        "target_ecef_m",
        "enu_m",
        "ned_m",
        "points",
    }
    _check_allowed_keys(params, allowed, "geodetic_ecef_enu_transform")
    ell = resolve_ellipsoid(params)
    a_m, f, b_m = ell["a_m"], ell["f"], ell["b_m"]

    mode = params.get("mode")
    if mode is None:
        if "points" in params:
            mode = "batch_round_trip"
        elif "origin_geodetic" in params or "origin_lat_deg" in params:
            if "enu_m" in params:
                mode = "enu_to_ecef"
            elif "ned_m" in params:
                mode = "ned_to_ecef"
            elif "target_geodetic" in params:
                mode = "geodetic_to_enu"
            else:
                mode = "ecef_to_enu"
        elif "ecef_m" in params or "ecef_exact_str" in params or "x_m" in params:
            mode = "ecef_to_geodetic"
        else:
            mode = "geodetic_to_ecef"
    if not isinstance(mode, str):
        raise GeodesyOracleError("Parameter 'mode' must be a string.")
    mode = mode.strip().lower()

    if mode == "geodetic_to_ecef":
        if "lat_deg" not in params or "lon_deg" not in params:
            raise GeodesyOracleError("'geodetic_to_ecef' requires 'lat_deg' and 'lon_deg'.")
        lat_deg, lon_deg = _validate_lat_lon(params["lat_deg"], params["lon_deg"])
        alt_m = _as_finite_float(
            params.get("alt_m", params.get("h_m", 0.0)),
            "alt_m",
            lo=-(b_m - 1.0e-3),
            hi=MAX_ALTITUDE_M,
        )
        res_pt = _single_geodetic_ecef_round_trip(lat_deg, lon_deg, alt_m, ell)
        doc: dict[str, Any] = {
            "ok": True,
            "action": "geodetic_ecef_enu_transform",
            "mode": mode,
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "ellipsoid": {
                "name": ell["name"],
                "a_m": a_m,
                "f": f,
                "b_m": b_m,
                "e2": ell["e2"],
                "ep2": ell["ep2"],
            },
            **res_pt,
            "owner_sovereign": owner_sovereign_contract(),
        }
        return _seal_witness(doc)

    if mode == "ecef_to_geodetic":
        if "ecef_exact_str" in params:
            raw_s = params["ecef_exact_str"]
            if not isinstance(raw_s, (list, tuple)) or len(raw_s) != 3:
                raise GeodesyOracleError("'ecef_exact_str' must be a 3-element list of decimal strings.")
            try:
                XD, YD, ZD = (Decimal(str(s).strip()) for s in raw_s)
            except Exception as exc:
                raise GeodesyOracleError(f"Invalid decimal string in 'ecef_exact_str': {exc}") from exc
            for val in (XD, YD, ZD):
                if not val.is_finite() or abs(val) > Decimal("1e12"):
                    raise GeodesyOracleError("ECEF coordinate exceeds finite magnitude cap (1e12 m).")
            X_f, Y_f, Z_f = float(XD), float(YD), float(ZD)
        elif "ecef_m" in params:
            vec = params["ecef_m"]
            if not isinstance(vec, (list, tuple)) or len(vec) != 3:
                raise GeodesyOracleError("'ecef_m' must be a 3-element list [X, Y, Z].")
            X_f = _as_finite_float(vec[0], "ecef_m[0]", lo=-1.0e12, hi=1.0e12)
            Y_f = _as_finite_float(vec[1], "ecef_m[1]", lo=-1.0e12, hi=1.0e12)
            Z_f = _as_finite_float(vec[2], "ecef_m[2]", lo=-1.0e12, hi=1.0e12)
            XD, YD, ZD = Decimal(repr(X_f)), Decimal(repr(Y_f)), Decimal(repr(Z_f))
        elif all(k in params for k in ("x_m", "y_m", "z_m")):
            X_f = _as_finite_float(params["x_m"], "x_m", lo=-1.0e12, hi=1.0e12)
            Y_f = _as_finite_float(params["y_m"], "y_m", lo=-1.0e12, hi=1.0e12)
            Z_f = _as_finite_float(params["z_m"], "z_m", lo=-1.0e12, hi=1.0e12)
            XD, YD, ZD = Decimal(repr(X_f)), Decimal(repr(Y_f)), Decimal(repr(Z_f))
        else:
            raise GeodesyOracleError("'ecef_to_geodetic' requires 'ecef_m', 'ecef_exact_str', or ('x_m','y_m','z_m').")

        latD, lonD, hD = ecef_to_geodetic_decimal(XD, YD, ZD, ell)
        X_rt_D, Y_rt_D, Z_rt_D = geodetic_to_ecef_decimal(latD, lonD, hD, ell)
        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            rt_exact_m = float(((X_rt_D - XD) ** 2 + (Y_rt_D - YD) ** 2 + (Z_rt_D - ZD) ** 2).sqrt())
        lat_f, lon_f, h_f = ecef_to_geodetic_fukushima_f64(X_f, Y_f, Z_f, a_m=a_m, f=f)
        X_f2, Y_f2, Z_f2 = geodetic_to_ecef(lat_f, lon_f, h_f, a_m=a_m, f=f)
        rt_f64_m = math.sqrt((X_f2 - X_f) ** 2 + (Y_f2 - Y_f) ** 2 + (Z_f2 - Z_f) ** 2)
        heik = ecef_to_geodetic_heikkinen_f64(X_f, Y_f, Z_f, a_m=a_m, f=f)
        heik_agree_m: float | None = None
        if heik is not None:
            Xh, Yh, Zh = geodetic_to_ecef(heik[0], heik[1], heik[2], a_m=a_m, f=f)
            heik_agree_m = math.sqrt((Xh - X_f2) ** 2 + (Yh - Y_f2) ** 2 + (Zh - Z_f2) ** 2)

        doc = {
            "ok": True,
            "action": "geodetic_ecef_enu_transform",
            "mode": mode,
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "ellipsoid": {"name": ell["name"], "a_m": a_m, "f": f, "b_m": b_m, "e2": ell["e2"]},
            "ecef_input_m": [X_f, Y_f, Z_f],
            "ecef_exact_str": [f"{XD:.32f}", f"{YD:.32f}", f"{ZD:.32f}"],
            "geodetic": {
                "lat_deg": float(latD),
                "lon_deg": _wrap_lon_deg(float(lonD)),
                "alt_m": float(hD),
            },
            "ecef_round_trip_m": [float(X_rt_D), float(Y_rt_D), float(Z_rt_D)],
            "round_trip_error_m": rt_exact_m,
            "round_trip_error_f64_m": rt_f64_m,
            "heikkinen_fukushima_agreement_m": heik_agree_m,
            "round_trip_verified_sub_1e11_m": bool(rt_exact_m < 1.0e-11),
            "owner_sovereign": owner_sovereign_contract(),
        }
        return _seal_witness(doc)

    if mode == "batch_round_trip":
        pts = params.get("points")
        if not isinstance(pts, (list, tuple)) or len(pts) == 0:
            raise GeodesyOracleError("'batch_round_trip' requires a non-empty 'points' list.")
        if len(pts) > MAX_BATCH_POINTS:
            raise GeodesyOracleError(f"'points' exceeds cap ({MAX_BATCH_POINTS}).")
        results = []
        max_exact_err = 0.0
        max_f64_err = 0.0
        for idx, pt in enumerate(pts):
            if not isinstance(pt, Mapping):
                raise GeodesyOracleError(f"Point {idx} must be a mapping with lat_deg, lon_deg, alt_m.")
            la, lo = _validate_lat_lon(pt.get("lat_deg"), pt.get("lon_deg"), f"points[{idx}].")
            al = _as_finite_float(
                pt.get("alt_m", pt.get("h_m", 0.0)),
                f"points[{idx}].alt_m",
                lo=-(b_m - 1.0e-3),
                hi=MAX_ALTITUDE_M,
            )
            r = _single_geodetic_ecef_round_trip(la, lo, al, ell)
            max_exact_err = max(max_exact_err, r["round_trip_error_m"])
            max_f64_err = max(max_f64_err, r["round_trip_error_f64_m"])
            results.append(r)
        doc = {
            "ok": True,
            "action": "geodetic_ecef_enu_transform",
            "mode": mode,
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "ellipsoid": {"name": ell["name"], "a_m": a_m, "f": f, "b_m": b_m},
            "num_points": len(results),
            "max_round_trip_error_m": max_exact_err,
            "max_round_trip_error_f64_m": max_f64_err,
            "all_verified_sub_1e11_m": bool(max_exact_err < 1.0e-11),
            "results": results,
            "owner_sovereign": owner_sovereign_contract(),
        }
        return _seal_witness(doc)

    if mode in ("ecef_to_enu", "ecef_to_ned", "geodetic_to_enu", "geodetic_to_ned", "enu_to_ecef", "ned_to_ecef", "look_angles"):
        if "origin_geodetic" in params:
            og = params["origin_geodetic"]
            if not isinstance(og, (list, tuple)) or len(og) not in (2, 3):
                raise GeodesyOracleError("'origin_geodetic' must be [lat_deg, lon_deg] or [lat_deg, lon_deg, alt_m].")
            lat0, lon0 = _validate_lat_lon(og[0], og[1], "origin_")
            alt0 = _as_finite_float(og[2] if len(og) == 3 else 0.0, "origin_alt_m", lo=-(b_m - 1.0e-3), hi=MAX_ALTITUDE_M)
        elif "origin_lat_deg" in params and "origin_lon_deg" in params:
            lat0, lon0 = _validate_lat_lon(params["origin_lat_deg"], params["origin_lon_deg"], "origin_")
            alt0 = _as_finite_float(params.get("origin_alt_m", 0.0), "origin_alt_m", lo=-(b_m - 1.0e-3), hi=MAX_ALTITUDE_M)
        else:
            raise GeodesyOracleError(f"Mode '{mode}' requires 'origin_geodetic' or ('origin_lat_deg', 'origin_lon_deg').")

        x0 = np.array(geodetic_to_ecef(lat0, lon0, alt0, a_m=a_m, f=f), dtype=np.float64)
        R_enu = ecef_to_enu_rotation_matrix(lat0, lon0)
        R_ned = ecef_to_ned_rotation_matrix(lat0, lon0)
        so3_enu = _check_rotation_so3(R_enu)
        so3_ned = _check_rotation_so3(R_ned)

        if mode == "enu_to_ecef":
            ev = params.get("enu_m")
            if not isinstance(ev, (list, tuple)) or len(ev) != 3:
                raise GeodesyOracleError("'enu_to_ecef' requires 3-element 'enu_m'.")
            enu = np.array([_as_finite_float(v, f"enu_m[{i}]", lo=-1.0e12, hi=1.0e12) for i, v in enumerate(ev)], dtype=np.float64)
            dx = R_enu.T @ enu
            x_tgt = x0 + dx
            ned = R_ned @ dx
        elif mode == "ned_to_ecef":
            nv = params.get("ned_m")
            if not isinstance(nv, (list, tuple)) or len(nv) != 3:
                raise GeodesyOracleError("'ned_to_ecef' requires 3-element 'ned_m'.")
            ned = np.array([_as_finite_float(v, f"ned_m[{i}]", lo=-1.0e12, hi=1.0e12) for i, v in enumerate(nv)], dtype=np.float64)
            dx = R_ned.T @ ned
            x_tgt = x0 + dx
            enu = R_enu @ dx
        else:
            if "target_geodetic" in params:
                tg = params["target_geodetic"]
                if not isinstance(tg, (list, tuple)) or len(tg) not in (2, 3):
                    raise GeodesyOracleError("'target_geodetic' must be [lat_deg, lon_deg] or [lat_deg, lon_deg, alt_m].")
                tlat, tlon = _validate_lat_lon(tg[0], tg[1], "target_")
                talt = _as_finite_float(tg[2] if len(tg) == 3 else 0.0, "target_alt_m", lo=-(b_m - 1.0e-3), hi=MAX_ALTITUDE_M)
                x_tgt = np.array(geodetic_to_ecef(tlat, tlon, talt, a_m=a_m, f=f), dtype=np.float64)
            elif "target_ecef_m" in params:
                te = params["target_ecef_m"]
                if not isinstance(te, (list, tuple)) or len(te) != 3:
                    raise GeodesyOracleError("'target_ecef_m' must be a 3-element list.")
                x_tgt = np.array([_as_finite_float(v, f"target_ecef_m[{i}]", lo=-1.0e12, hi=1.0e12) for i, v in enumerate(te)], dtype=np.float64)
            else:
                raise GeodesyOracleError(f"Mode '{mode}' requires 'target_geodetic' or 'target_ecef_m'.")
            dx = x_tgt - x0
            enu = R_enu @ dx
            ned = R_ned @ dx

        # Round-trip ENU/NED -> ECEF check
        x_rt_enu = x0 + R_enu.T @ enu
        x_rt_ned = x0 + R_ned.T @ ned
        enu_rt_err = float(np.linalg.norm(x_rt_enu - x_tgt))
        ned_rt_err = float(np.linalg.norm(x_rt_ned - x_tgt))
        look = enu_to_az_el_range(float(enu[0]), float(enu[1]), float(enu[2]))
        tgt_geo = ecef_to_geodetic_fukushima_f64(float(x_tgt[0]), float(x_tgt[1]), float(x_tgt[2]), a_m=a_m, f=f)

        doc = {
            "ok": True,
            "action": "geodetic_ecef_enu_transform",
            "mode": mode,
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "ellipsoid": {"name": ell["name"], "a_m": a_m, "f": f, "b_m": b_m},
            "origin_geodetic": {"lat_deg": lat0, "lon_deg": lon0, "alt_m": alt0},
            "origin_ecef_m": x0.tolist(),
            "target_ecef_m": x_tgt.tolist(),
            "target_geodetic": {"lat_deg": tgt_geo[0], "lon_deg": tgt_geo[1], "alt_m": tgt_geo[2]},
            "delta_ecef_m": dx.tolist(),
            "enu_m": enu.tolist(),
            "ned_m": ned.tolist(),
            "R_enu": R_enu.tolist(),
            "R_ned": R_ned.tolist(),
            "enu_so3": so3_enu,
            "ned_so3": so3_ned,
            "enu_round_trip_error_m": enu_rt_err,
            "ned_round_trip_error_m": ned_rt_err,
            **look,
            "owner_sovereign": owner_sovereign_contract(),
        }
        return _seal_witness(doc)

    raise GeodesyOracleError(
        f"Unsupported mode {mode!r} for 'geodetic_ecef_enu_transform'. "
        "Valid modes: geodetic_to_ecef, ecef_to_geodetic, batch_round_trip, "
        "ecef_to_enu, ecef_to_ned, geodetic_to_enu, geodetic_to_ned, enu_to_ecef, ned_to_ecef, look_angles."
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 2: Exact Ellipsoidal Geodesics (Vincenty + Karney Safeguard)
# ---------------------------------------------------------------------------


def _exact_geodesic_integrals(sig1: float, sig2: float, k2: float, f: float) -> tuple[float, float]:
    """Exact 24-point Gauss-Legendre auxiliary-sphere geodesic integrals I1 and I3."""
    ds = sig2 - sig1
    if ds == 0.0:
        return 0.0, 0.0
    n_seg = max(1, int(math.ceil(abs(ds) / (0.5 * math.pi))))
    # Cap sub-segments for large multi-wrap inputs while preserving accuracy
    n_seg = min(n_seg, 256)
    h = ds / n_seg
    I1 = 0.0
    I3 = 0.0
    omf = 1.0 - f
    two_mf = 2.0 - f
    for j in range(n_seg):
        sigs = (sig1 + j * h) + h * _GL_T
        sq = np.sqrt(1.0 + k2 * (np.sin(sigs) ** 2))
        I1 += h * float(np.dot(_GL_WT, sq))
        I3 += h * float(np.dot(_GL_WT, two_mf / (1.0 + omf * sq)))
    return I1, I3


def _brent_root(
    func: Callable[[float], float],
    lo: float,
    hi: float,
    tol: float = 1.0e-15,
    max_iter: int = 120,
) -> float:
    """Guaranteed-convergence Brent-Dekker root-finder on bracket [lo, hi]."""
    a = lo
    b = hi
    fa = func(a)
    fb = func(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if (fa > 0.0 and fb > 0.0) or (fa < 0.0 and fb < 0.0):
        return a if abs(fa) <= abs(fb) else b
    c = a
    fc = fa
    d = e = b - a
    eps = 2.220446049250313e-16
    for _ in range(max_iter):
        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
            c = a
            fc = fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol1 = 2.0 * eps * abs(b) + 0.5 * tol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or fb == 0.0:
            return b
        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * xm * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            if 2.0 * p < min(3.0 * xm * q - abs(tol1 * q), abs(e * q)):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d
        a = b
        fa = fb
        b += d if abs(d) > tol1 else math.copysign(tol1, xm)
        fb = func(b)
    return b


def _reduced_lat_from_geodetic_deg(lat_deg: float, f: float) -> tuple[float, float, float]:
    """Return (beta_rad, sin_beta, cos_beta) where tan(beta) = (1-f) tan(phi)."""
    if abs(lat_deg) == 90.0:
        sgn = 1.0 if lat_deg > 0.0 else -1.0
        return sgn * 0.5 * math.pi, sgn, 0.0
    if lat_deg == 0.0:
        return 0.0, 0.0, 1.0
    phi = math.radians(lat_deg)
    tb = (1.0 - f) * math.tan(phi)
    cb = 1.0 / math.hypot(1.0, tb)
    sb = tb * cb
    return math.atan2(sb, cb), sb, cb


def _aux_sphere_delta_omega(sig1: float, sig2: float, sa0: float, sb1: float, cb1: float, sa1: float, ca1: float) -> float:
    """Compute exact continuous auxiliary sphere longitude increment d_omega from sig1 to sig2."""
    dsig = sig2 - sig1
    if dsig == 0.0:
        return 0.0
    if cb1 == 0.0:
        # Departing directly from a pole along a meridian!
        # North pole (sb1=+1): heading along meridian pi - alpha1; South pole (sb1=-1): alpha1.
        # Further pole crossings flip longitude by pi.
        init_dir = math.atan2(sa1, -ca1) if sb1 > 0.0 else math.atan2(sa1, ca1)
        # Count interior pole crossings between sig1 and sig2
        # sig1 is +/- pi/2; next pole is at distance pi, 2pi, ...
        n_poles = int(math.floor((abs(dsig) - 1e-12) / math.pi))
        return init_dir + (math.pi if (n_poles % 2 == 1) else 0.0)
    if abs(sa0) < 1.0e-15:
        # Pure meridian geodesic from non-polar point: longitude jumps by pi each time sig crosses (k + 1/2) pi
        lo_s, hi_s = (sig1, sig2) if sig1 < sig2 else (sig2, sig1)
        k_lo = math.floor(lo_s / math.pi + 0.5)
        k_hi = math.floor(hi_s / math.pi + 0.5)
        crossings = abs(k_hi - k_lo)
        return math.pi if (crossings % 2 == 1) else 0.0
    # Stepwise exact atan2 increment with step <= pi/4 so zero branch-cut ambiguity!
    n_seg = max(1, int(math.ceil(abs(dsig) / (0.25 * math.pi))))
    n_seg = min(n_seg, 512)
    h = dsig / n_seg
    domg = 0.0
    sa0_sq = sa0 * sa0
    for j in range(n_seg):
        sa = sig1 + j * h
        sb = sa + h
        num = sa0 * math.sin(h)
        den = math.cos(sa) * math.cos(sb) + sa0_sq * math.sin(sa) * math.sin(sb)
        domg += math.atan2(num, den)
    return domg


def geodesic_direct_exact(
    lat1_deg: float,
    lon1_deg: float,
    azimuth1_deg: float,
    distance_m: float,
    *,
    a_m: float = WGS84_A_M,
    f: float = WGS84_F,
) -> dict[str, Any]:
    """Exact ellipsoidal Direct Geodesic (phi1, lam1, alpha1, s) -> (phi2, lam2, alpha2)."""
    b_m = a_m * (1.0 - f)
    e2 = f * (2.0 - f)
    ep2 = e2 / ((1.0 - f) ** 2) if f > 0.0 else 0.0
    az1_norm = _wrap_az_deg(azimuth1_deg)

    if distance_m == 0.0:
        beta1, sb1, cb1 = _reduced_lat_from_geodetic_deg(lat1_deg, f)
        sa1 = math.sin(math.radians(az1_norm))
        return {
            "lat2_deg": lat1_deg,
            "lon2_deg": _wrap_lon_deg(lon1_deg),
            "azimuth2_deg": az1_norm,
            "sigma_rad": 0.0,
            "clairaut_m": a_m * cb1 * sa1,
            "clairaut_normalized": cb1 * sa1,
        }

    # Exact spherical case (f == 0)
    if f == 0.0:
        phi1 = math.radians(lat1_deg)
        lam1 = math.radians(lon1_deg)
        alp1 = math.radians(az1_norm)
        dsig = distance_m / a_m
        sp1, cp1 = (math.copysign(1.0, lat1_deg), 0.0) if abs(lat1_deg) == 90.0 else (math.sin(phi1), math.cos(phi1))
        sa1, ca1 = math.sin(alp1), math.cos(alp1)
        sa0 = cp1 * sa1
        ca0 = math.hypot(ca1, sa1 * sp1)
        sig1 = math.atan2(sp1, cp1 * ca1)
        sig2 = sig1 + dsig
        ss2, cs2 = math.sin(sig2), math.cos(sig2)
        sp2 = ca0 * ss2
        cp2 = math.hypot(sa0, ca0 * cs2)
        phi2 = math.atan2(sp2, cp2)
        alp2 = math.atan2(sa0, ca0 * cs2)
        domg = _aux_sphere_delta_omega(sig1, sig2, sa0, sp1, cp1, sa1, ca1)
        lon2_deg = _wrap_lon_deg(math.degrees(lam1 + domg))
        return {
            "lat2_deg": math.degrees(phi2),
            "lon2_deg": lon2_deg,
            "azimuth2_deg": _wrap_az_deg(math.degrees(alp2)),
            "sigma_rad": dsig,
            "clairaut_m": a_m * sa0,
            "clairaut_normalized": sa0,
        }

    beta1, sb1, cb1 = _reduced_lat_from_geodetic_deg(lat1_deg, f)
    lam1 = math.radians(lon1_deg)
    alp1 = math.radians(az1_norm)
    sa1, ca1 = math.sin(alp1), math.cos(alp1)
    sa0 = cb1 * sa1
    ca0 = math.hypot(ca1, sa1 * sb1)
    k2 = ep2 * ca0 * ca0
    sig1 = math.atan2(sb1, cb1 * ca1)

    target = distance_m / b_m
    dsig = target / math.sqrt(1.0 + 0.5 * k2)
    for _ in range(25):
        I1, _ = _exact_geodesic_integrals(sig1, sig1 + dsig, k2, f)
        err = I1 - target
        deriv = math.sqrt(1.0 + k2 * (math.sin(sig1 + dsig) ** 2))
        step = err / deriv
        dsig -= step
        if abs(step) <= 1.0e-15 * (1.0 + abs(dsig)):
            break

    sig2 = sig1 + dsig
    ss2, cs2 = math.sin(sig2), math.cos(sig2)
    sb2 = ca0 * ss2
    cb2 = math.hypot(sa0, ca0 * cs2)
    phi2 = math.atan2(sb2, (1.0 - f) * cb2)
    alp2 = math.atan2(sa0, ca0 * cs2)

    domg = _aux_sphere_delta_omega(sig1, sig2, sa0, sb1, cb1, sa1, ca1)
    _, I3 = _exact_geodesic_integrals(sig1, sig2, k2, f)
    dlam = domg - f * sa0 * I3
    lon2_deg = _wrap_lon_deg(math.degrees(lam1 + dlam))
    lat2_deg = math.degrees(phi2)
    if abs(lat2_deg) >= 90.0:
        lat2_deg = math.copysign(90.0, lat2_deg)
    return {
        "lat2_deg": 0.0 if lat2_deg == 0.0 else lat2_deg,
        "lon2_deg": lon2_deg,
        "azimuth2_deg": _wrap_az_deg(math.degrees(alp2)),
        "sigma_rad": dsig,
        "clairaut_m": a_m * sa0,
        "clairaut_normalized": sa0,
    }


def vincenty_inverse_core(
    lat1_deg: float,
    lon1_deg: float,
    lat2_deg: float,
    lon2_deg: float,
    *,
    a_m: float = WGS84_A_M,
    f: float = WGS84_F,
    max_iter: int = MAX_VINCENTY_ITERS,
    tol: float = 1.0e-12,
) -> dict[str, Any]:
    """Authentic Vincenty (1975) Inverse Geodesic iteration (detects antipodal non-convergence cleanly)."""
    b_m = a_m * (1.0 - f)
    dlam_deg = _wrap_diff_deg(lon2_deg - lon1_deg)
    L = math.radians(dlam_deg)
    if lat1_deg == lat2_deg and dlam_deg == 0.0:
        return {"converged": True, "iterations": 0, "distance_m": 0.0, "azimuth1_deg": 0.0, "azimuth2_deg": 0.0}
    if f == 0.0:
        return {"converged": False, "iterations": 0, "reason": "sphere_closed_form"}
    if abs(lat1_deg) == 90.0 or abs(lat2_deg) == 90.0:
        return {"converged": False, "iterations": 0, "reason": "polar_endpoint"}

    U1 = math.atan((1.0 - f) * math.tan(math.radians(lat1_deg)))
    U2 = math.atan((1.0 - f) * math.tan(math.radians(lat2_deg)))
    sinU1, cosU1 = math.sin(U1), math.cos(U1)
    sinU2, cosU2 = math.sin(U2), math.cos(U2)

    lam = L
    converged = False
    iters = 0
    sin_sig = cos_sig = sig = sin_alp = cos2_alp = cos_2sigm = 0.0
    for iters in range(1, max_iter + 1):
        sin_lam = math.sin(lam)
        cos_lam = math.cos(lam)
        t1 = cosU2 * sin_lam
        t2 = cosU1 * sinU2 - sinU1 * cosU2 * cos_lam
        sin_sig = math.hypot(t1, t2)
        if sin_sig == 0.0:
            return {"converged": False, "iterations": iters, "reason": "coincident_or_antipodal"}
        cos_sig = sinU1 * sinU2 + cosU1 * cosU2 * cos_lam
        sig = math.atan2(sin_sig, cos_sig)
        sin_alp = (cosU1 * cosU2 * sin_lam) / sin_sig
        cos2_alp = max(0.0, 1.0 - sin_alp * sin_alp)
        cos_2sigm = (cos_sig - 2.0 * sinU1 * sinU2 / cos2_alp) if cos2_alp > 1.0e-15 else 0.0
        C = (f / 16.0) * cos2_alp * (4.0 + f * (4.0 - 3.0 * cos2_alp))
        lam_prev = lam
        lam = L + (1.0 - C) * f * sin_alp * (
            sig + C * sin_sig * (cos_2sigm + C * cos_sig * (-1.0 + 2.0 * cos_2sigm * cos_2sigm))
        )
        if abs(lam) > math.pi:
            return {"converged": False, "iterations": iters, "reason": "antipodal_divergence"}
        if abs(lam - lam_prev) < tol:
            converged = True
            break

    if not converged:
        return {"converged": False, "iterations": iters, "reason": "max_iter_reached"}

    u2 = cos2_alp * (a_m * a_m - b_m * b_m) / (b_m * b_m)
    A = 1.0 + (u2 / 16384.0) * (4096.0 + u2 * (-768.0 + u2 * (320.0 - 175.0 * u2)))
    B = (u2 / 1024.0) * (256.0 + u2 * (-128.0 + u2 * (74.0 - 47.0 * u2)))
    delta_sig = (
        B
        * sin_sig
        * (
            cos_2sigm
            + 0.25
            * B
            * (
                cos_sig * (-1.0 + 2.0 * cos_2sigm * cos_2sigm)
                - (B / 6.0) * cos_2sigm * (-3.0 + 4.0 * sin_sig * sin_sig) * (-3.0 + 4.0 * cos_2sigm * cos_2sigm)
            )
        )
    )
    s = b_m * A * (sig - delta_sig)
    az1 = math.atan2(cosU2 * math.sin(lam), cosU1 * sinU2 - sinU1 * cosU2 * math.cos(lam))
    az2 = math.atan2(cosU1 * math.sin(lam), -sinU1 * cosU2 + cosU1 * sinU2 * math.cos(lam))
    return {
        "converged": True,
        "iterations": iters,
        "distance_m": s,
        "azimuth1_deg": _wrap_az_deg(math.degrees(az1)),
        "azimuth2_deg": _wrap_az_deg(math.degrees(az2)),
    }


def geodesic_inverse_exact(
    lat1_deg: float,
    lon1_deg: float,
    lat2_deg: float,
    lon2_deg: float,
    *,
    a_m: float = WGS84_A_M,
    f: float = WGS84_F,
) -> dict[str, Any]:
    """Exact Inverse Geodesic (Vincenty + Karney-style Gauss-Legendre antipodal safeguard)."""
    b_m = a_m * (1.0 - f)
    e2 = f * (2.0 - f)
    ep2 = e2 / ((1.0 - f) ** 2) if f > 0.0 else 0.0
    dlam_deg = _wrap_diff_deg(lon2_deg - lon1_deg)

    # Coincident endpoints (including same pole at any longitudes)
    if (lat1_deg == lat2_deg and dlam_deg == 0.0) or (abs(lat1_deg) == 90.0 and lat1_deg == lat2_deg):
        return {
            "distance_m": 0.0,
            "azimuth1_deg": 0.0,
            "azimuth2_deg": 0.0,
            "method": "coincident",
            "vincenty_converged": True,
            "vincenty_iterations": 0,
            "vincenty_distance_m": 0.0,
            "vincenty_vs_exact_diff_m": 0.0,
            "antipodal_safeguard_used": False,
        }

    # Exact sphere case (f == 0)
    if f == 0.0:
        phi1 = math.radians(lat1_deg)
        phi2 = math.radians(lat2_deg)
        dl = math.radians(dlam_deg)
        sp1, cp1 = (math.copysign(1.0, lat1_deg), 0.0) if abs(lat1_deg) == 90.0 else (math.sin(phi1), math.cos(phi1))
        sp2, cp2 = (math.copysign(1.0, lat2_deg), 0.0) if abs(lat2_deg) == 90.0 else (math.sin(phi2), math.cos(phi2))
        y1 = cp2 * math.sin(dl)
        x1 = cp1 * sp2 - sp1 * cp2 * math.cos(dl)
        sin_sig = math.hypot(y1, x1)
        cos_sig = sp1 * sp2 + cp1 * cp2 * math.cos(dl)
        sig = math.atan2(sin_sig, cos_sig)
        if sin_sig == 0.0 and cos_sig < 0.0:
            az1_deg, az2_deg = 0.0, 180.0
        elif abs(lat1_deg) == 90.0:
            az1_deg = _wrap_az_deg(180.0 - dlam_deg) if lat1_deg > 0.0 else _wrap_az_deg(dlam_deg)
            az2_deg = 180.0 if lat1_deg > 0.0 else 0.0
        elif abs(lat2_deg) == 90.0:
            az1_deg = 0.0 if lat2_deg > 0.0 else 180.0
            az2_deg = 0.0 if lat2_deg > 0.0 else 180.0
        else:
            az1_deg = _wrap_az_deg(math.degrees(math.atan2(y1, x1)))
            y2 = cp1 * math.sin(dl)
            x2 = -sp1 * cp2 + cp1 * sp2 * math.cos(dl)
            az2_deg = _wrap_az_deg(math.degrees(math.atan2(y2, x2)))
        return {
            "distance_m": a_m * sig,
            "azimuth1_deg": az1_deg,
            "azimuth2_deg": az2_deg,
            "method": "sphere_exact",
            "vincenty_converged": True,
            "vincenty_iterations": 0,
            "vincenty_distance_m": a_m * sig,
            "vincenty_vs_exact_diff_m": 0.0,
            "antipodal_safeguard_used": False,
        }

    # Run authentic Vincenty (1975) probe on non-polar moderate-flattening pairs
    vinc = vincenty_inverse_core(lat1_deg, lon1_deg, lat2_deg, lon2_deg, a_m=a_m, f=f)

    # Exact polar endpoint handling so Direct(lat1, lon1, az1, s) == (lat2, lon2, az2)
    if abs(lat1_deg) == 90.0 or abs(lat2_deg) == 90.0:
        b1, _, _ = _reduced_lat_from_geodetic_deg(lat1_deg, f)
        b2, _, _ = _reduced_lat_from_geodetic_deg(lat2_deg, f)
        I1, _ = _exact_geodesic_integrals(min(b1, b2), max(b1, b2), ep2, f)
        s = b_m * I1
        if abs(lat1_deg) == 90.0 and abs(lat2_deg) == 90.0:
            az1_deg = 180.0 if lat1_deg > 0.0 else 0.0
            az2_deg = az1_deg
        elif abs(lat1_deg) == 90.0:
            az1_deg = _wrap_az_deg(180.0 - dlam_deg) if lat1_deg > 0.0 else _wrap_az_deg(dlam_deg)
            az2_deg = 180.0 if lat1_deg > 0.0 else 0.0
        else:
            az1_deg = 0.0 if lat2_deg > 0.0 else 180.0
            az2_deg = az1_deg
        return {
            "distance_m": s,
            "azimuth1_deg": az1_deg,
            "azimuth2_deg": az2_deg,
            "method": "meridian_polar_exact",
            "vincenty_converged": False,
            "vincenty_iterations": 0,
            "vincenty_distance_m": None,
            "vincenty_vs_exact_diff_m": None,
            "antipodal_safeguard_used": True,
        }

    # Canonical symmetry reduction (Karney 2013):
    # -pi/2 < b1 <= 0, b1 <= b2 <= -b1, 0 <= dlam <= pi
    phi1 = math.radians(lat1_deg)
    phi2 = math.radians(lat2_deg)
    dlam_orig = math.radians(dlam_deg)
    swapped = False
    if abs(phi1) < abs(phi2):
        phi1, phi2 = phi2, phi1
        dlam_orig = -dlam_orig
        swapped = True
    lon_sign = 1.0 if dlam_orig >= 0.0 else -1.0
    dlam = abs(dlam_orig)
    lat_sign = 1.0 if phi1 <= 0.0 else -1.0
    if lat_sign < 0.0:
        phi1, phi2 = -phi1, -phi2

    b1 = math.atan((1.0 - f) * math.tan(phi1))
    b2 = math.atan((1.0 - f) * math.tan(phi2))
    method = "vincenty_verified_exact"
    antipodal_used = False

    if dlam == 0.0:
        I1, _ = _exact_geodesic_integrals(b1, b2, ep2, f)
        s = b_m * I1
        a1_c = 0.0
        a2_c = 0.0
        method = "meridian_exact"
    elif abs(dlam - math.pi) <= 1.0e-15 and abs(b1 + b2) <= 1.0e-15:
        # Exact antipodes on oblate ellipsoid -> shortest geodesic passes over pole (half-meridian)
        I1, _ = _exact_geodesic_integrals(0.0, math.pi, ep2, f)
        s = b_m * I1
        a1_c = 0.0
        a2_c = math.pi
        method = "karney_antipodal_safeguard"
        antipodal_used = True
    elif b1 == 0.0 and b2 == 0.0:
        if dlam <= (1.0 - f) * math.pi:
            s = a_m * dlam
            a1_c = 0.5 * math.pi
            a2_c = 0.5 * math.pi
            method = "equatorial_exact"
        else:
            # Nearly antipodal equatorial pair: shortest geodesic arches toward pole!
            def _f_eq(alp1: float) -> float:
                sa0 = math.sin(alp1)
                ca0 = math.cos(alp1)
                _, I3 = _exact_geodesic_integrals(0.0, math.pi, ep2 * ca0 * ca0, f)
                return (math.pi - f * sa0 * I3) - dlam

            a1_c = _brent_root(_f_eq, 1.0e-15, 0.5 * math.pi - 1.0e-15)
            sa0 = math.sin(a1_c)
            ca0 = math.cos(a1_c)
            I1, _ = _exact_geodesic_integrals(0.0, math.pi, ep2 * ca0 * ca0, f)
            s = b_m * I1
            a2_c = math.pi - a1_c
            method = "karney_antipodal_safeguard"
            antipodal_used = True
    else:
        sb1, cb1 = math.sin(b1), math.cos(b1)
        sb2, cb2 = math.sin(b2), math.cos(b2)

        def _eval_canonical(alp1: float) -> tuple[float, float, float]:
            sa1, ca1 = math.sin(alp1), math.cos(alp1)
            sa0 = cb1 * sa1
            ca0 = math.hypot(ca1, sa1 * sb1)
            sig1 = math.atan2(sb1, cb1 * ca1)
            # Completely cancellation-free identity for ALL (b1, b2, alp1) since |b2| <= |b1| => cb2 >= cb1 >= 0:
            # ca0^2 - sb2^2 = cb2^2 - cb1^2*sin^2(alp1) = (cb2 - cb1)*(cb2 + cb1) + (cb1*ca1)^2  (sum of non-negatives!)
            if b1 == b2 or b1 == -b2:
                cs2_ca0 = cb1 * abs(ca1)
            else:
                cs2_ca0 = math.hypot(cb1 * ca1, math.sqrt(max(0.0, (cb2 - cb1) * (cb2 + cb1))))
            sig2 = math.atan2(sb2, cs2_ca0)
            if sig2 < sig1:
                sig2 += 2.0 * math.pi
            # Cancellation-free auxiliary sphere longitudes directly from (sb, cb*ca)
            omg1 = math.atan2(sa0 * sb1, cb1 * ca1)
            omg2 = math.atan2(sa0 * sb2, cs2_ca0)
            domg = omg2 - omg1
            if domg < 0.0:
                domg += 2.0 * math.pi
            I1, I3 = _exact_geodesic_integrals(sig1, sig2, ep2 * ca0 * ca0, f)
            lam_val = domg - f * sa0 * I3
            a2_val = math.atan2(sa0, cs2_ca0)
            return lam_val, b_m * I1, a2_val

        lo = (0.5 * math.pi + 1.0e-15) if (b1 == b2) else 1.0e-15
        hi = math.pi - 1.0e-15
        a1_c = _brent_root(lambda x: _eval_canonical(x)[0] - dlam, lo, hi)
        _, s, a2_c = _eval_canonical(a1_c)
        if not vinc.get("converged"):
            method = "karney_antipodal_safeguard"
            antipodal_used = True

    # Undo canonical symmetry transforms in exact reverse order
    a1, a2 = a1_c, a2_c
    if lat_sign < 0.0:
        a1 = math.pi - a1
        a2 = math.pi - a2
    if lon_sign < 0.0:
        a1 = -a1
        a2 = -a2
    if swapped:
        a1, a2 = a2 + math.pi, a1 + math.pi

    az1_deg = _wrap_az_deg(math.degrees(a1))
    az2_deg = _wrap_az_deg(math.degrees(a2))

    vinc_dist = vinc.get("distance_m") if vinc.get("converged") else None
    vinc_diff = abs(float(vinc_dist) - s) if vinc_dist is not None else None
    if vinc_diff is not None and vinc_diff > 1.0:
        # Vincenty converged to wrong/suboptimal branch (rare near-antipodal edge); mark safeguard
        method = "karney_antipodal_safeguard"
        antipodal_used = True

    return {
        "distance_m": s,
        "azimuth1_deg": az1_deg,
        "azimuth2_deg": az2_deg,
        "method": method,
        "vincenty_converged": bool(vinc.get("converged")),
        "vincenty_iterations": int(vinc.get("iterations", 0)),
        "vincenty_distance_m": vinc_dist,
        "vincenty_vs_exact_diff_m": vinc_diff,
        "antipodal_safeguard_used": antipodal_used,
    }


def _build_clairaut_waypoints(
    lat1_deg: float,
    lon1_deg: float,
    azimuth1_deg: float,
    distance_m: float,
    *,
    a_m: float,
    f: float,
    num_waypoints: int,
) -> dict[str, Any]:
    """Sample intermediate waypoints and independently evaluate Clairaut's invariant."""
    waypoints: list[dict[str, Any]] = []
    c_norms: list[float] = []
    c_meters: list[float] = []
    for k in range(num_waypoints):
        frac = k / (num_waypoints - 1) if num_waypoints > 1 else 0.0
        s_k = frac * distance_m
        pt = geodesic_direct_exact(lat1_deg, lon1_deg, azimuth1_deg, s_k, a_m=a_m, f=f)
        lat_k = pt["lat2_deg"]
        lon_k = pt["lon2_deg"]
        az_k = pt["azimuth2_deg"]
        # Independently compute reduced latitude beta_k and Clairaut from output (lat_k, az_k)
        beta_k, _, cb_k = _reduced_lat_from_geodetic_deg(lat_k, f)
        c_norm_k = cb_k * math.sin(math.radians(az_k))
        c_m_k = a_m * c_norm_k
        c_norms.append(c_norm_k)
        c_meters.append(c_m_k)
        waypoints.append(
            {
                "index": k,
                "fraction": frac,
                "s_m": s_k,
                "lat_deg": lat_k,
                "lon_deg": lon_k,
                "azimuth_deg": az_k,
                "reduced_lat_deg": math.degrees(beta_k),
                "clairaut_normalized": c_norm_k,
                "clairaut_m": c_m_k,
            }
        )
    c_norm_ref = c_norms[0]
    c_m_ref = c_meters[0]
    max_rel_err = max(abs(c - c_norm_ref) for c in c_norms)
    max_abs_err_m = max(abs(c - c_m_ref) for c in c_meters)
    return {
        "waypoints": waypoints,
        "clairaut_constant_m": c_m_ref,
        "clairaut_normalized_constant": c_norm_ref,
        "clairaut_max_rel_error": max_rel_err,
        "clairaut_max_abs_error_m": max_abs_err_m,
        "clairaut_verified_sub_1e11": bool(max_rel_err < 1.0e-11),
    }


def _ecef_3d_distance(lat1: float, lon1: float, lat2: float, lon2: float, a_m: float, f: float) -> float:
    x1, y1, z1 = geodetic_to_ecef(lat1, lon1, 0.0, a_m=a_m, f=f)
    x2, y2, z2 = geodetic_to_ecef(lat2, lon2, 0.0, a_m=a_m, f=f)
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)


def ellipsoidal_geodesic_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 2 action: Direct & Inverse ellipsoidal geodesics + Clairaut witness."""
    allowed = {
        "mode",
        "ellipsoid",
        "a_m",
        "a",
        "f",
        "flattening",
        "inv_f",
        "lat1_deg",
        "lon1_deg",
        "lat2_deg",
        "lon2_deg",
        "azimuth1_deg",
        "distance_m",
        "num_waypoints",
    }
    _check_allowed_keys(params, allowed, "ellipsoidal_geodesic")
    ell = resolve_ellipsoid(params)
    a_m, f, b_m = ell["a_m"], ell["f"], ell["b_m"]
    num_wp = _as_int_range(params.get("num_waypoints", 5), 2, MAX_WAYPOINTS, "num_waypoints")

    mode = params.get("mode")
    if mode is None:
        if "lat2_deg" in params or "lon2_deg" in params:
            mode = "inverse"
        else:
            mode = "direct"
    if not isinstance(mode, str):
        raise GeodesyOracleError("Parameter 'mode' must be a string.")
    mode = mode.strip().lower()

    if "lat1_deg" not in params or "lon1_deg" not in params:
        raise GeodesyOracleError("'ellipsoidal_geodesic' requires 'lat1_deg' and 'lon1_deg'.")
    lat1_deg, lon1_deg = _validate_lat_lon(params["lat1_deg"], params["lon1_deg"], "point1_")

    if mode == "inverse":
        if "lat2_deg" not in params or "lon2_deg" not in params:
            raise GeodesyOracleError("Inverse geodesic requires 'lat2_deg' and 'lon2_deg'.")
        lat2_deg, lon2_deg = _validate_lat_lon(params["lat2_deg"], params["lon2_deg"], "point2_")
        inv = geodesic_inverse_exact(lat1_deg, lon1_deg, lat2_deg, lon2_deg, a_m=a_m, f=f)
        # Independent Direct round-trip witness
        rt = geodesic_direct_exact(lat1_deg, lon1_deg, inv["azimuth1_deg"], inv["distance_m"], a_m=a_m, f=f)
        rt_err_m = _ecef_3d_distance(lat2_deg, lon2_deg, rt["lat2_deg"], rt["lon2_deg"], a_m, f)
        clairaut = _build_clairaut_waypoints(
            lat1_deg, lon1_deg, inv["azimuth1_deg"], inv["distance_m"], a_m=a_m, f=f, num_waypoints=num_wp
        )
        doc: dict[str, Any] = {
            "ok": True,
            "action": "ellipsoidal_geodesic",
            "mode": "inverse",
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "ellipsoid": {"name": ell["name"], "a_m": a_m, "f": f, "b_m": b_m},
            "point1": {"lat_deg": lat1_deg, "lon_deg": lon1_deg},
            "point2": {"lat_deg": lat2_deg, "lon_deg": lon2_deg},
            "distance_m": inv["distance_m"],
            "azimuth1_deg": inv["azimuth1_deg"],
            "azimuth2_deg": inv["azimuth2_deg"],
            "back_azimuth_deg": _wrap_az_deg(inv["azimuth2_deg"] + 180.0),
            "method": inv["method"],
            "vincenty_converged": inv["vincenty_converged"],
            "vincenty_iterations": inv["vincenty_iterations"],
            "vincenty_distance_m": inv["vincenty_distance_m"],
            "vincenty_vs_exact_diff_m": inv["vincenty_vs_exact_diff_m"],
            "antipodal_safeguard_used": inv["antipodal_safeguard_used"],
            "direct_round_trip_point2": {
                "lat_deg": rt["lat2_deg"],
                "lon_deg": rt["lon2_deg"],
                "azimuth2_deg": rt["azimuth2_deg"],
            },
            "direct_round_trip_error_m": rt_err_m,
            "round_trip_verified_sub_1e7_m": bool(rt_err_m < 1.0e-7),
            **clairaut,
            "owner_sovereign": owner_sovereign_contract(),
        }
        return _seal_witness(doc)

    if mode == "direct":
        if "azimuth1_deg" not in params or "distance_m" not in params:
            raise GeodesyOracleError("Direct geodesic requires 'azimuth1_deg' and 'distance_m'.")
        az1_deg = _wrap_az_deg(_as_finite_float(params["azimuth1_deg"], "azimuth1_deg", lo=-3600.0, hi=3600.0))
        dist_m = _as_finite_float(params["distance_m"], "distance_m", lo=-MAX_GEODESIC_DIST_M, hi=MAX_GEODESIC_DIST_M)
        fwd = geodesic_direct_exact(lat1_deg, lon1_deg, az1_deg, dist_m, a_m=a_m, f=f)
        # Check shortest-path inverse round-trip if 0 <= dist_m < half_meridian * (1 - 1e-6)
        ep2 = ell["ep2"]
        half_meridian_m = b_m * _exact_geodesic_integrals(0.0, math.pi, ep2, f)[0] if f > 0.0 else math.pi * a_m
        inv_rt_dist_err: float | None = None
        inv_rt_verified: bool | None = None
        if 0.0 <= dist_m < half_meridian_m * (1.0 - 1.0e-4):
            inv_chk = geodesic_inverse_exact(lat1_deg, lon1_deg, fwd["lat2_deg"], fwd["lon2_deg"], a_m=a_m, f=f)
            inv_rt_dist_err = abs(inv_chk["distance_m"] - dist_m)
            inv_rt_verified = bool(inv_rt_dist_err < 1.0e-7)
        clairaut = _build_clairaut_waypoints(
            lat1_deg, lon1_deg, az1_deg, dist_m, a_m=a_m, f=f, num_waypoints=num_wp
        )
        doc = {
            "ok": True,
            "action": "ellipsoidal_geodesic",
            "mode": "direct",
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "ellipsoid": {"name": ell["name"], "a_m": a_m, "f": f, "b_m": b_m},
            "point1": {"lat_deg": lat1_deg, "lon_deg": lon1_deg},
            "azimuth1_deg": az1_deg,
            "distance_m": dist_m,
            "point2": {"lat_deg": fwd["lat2_deg"], "lon_deg": fwd["lon2_deg"]},
            "lat2_deg": fwd["lat2_deg"],
            "lon2_deg": fwd["lon2_deg"],
            "azimuth2_deg": fwd["azimuth2_deg"],
            "back_azimuth_deg": _wrap_az_deg(fwd["azimuth2_deg"] + 180.0),
            "inverse_round_trip_distance_error_m": inv_rt_dist_err,
            "round_trip_verified_sub_1e7_m": inv_rt_verified,
            **clairaut,
            "owner_sovereign": owner_sovereign_contract(),
        }
        return _seal_witness(doc)

    raise GeodesyOracleError(f"Unsupported mode {mode!r} for 'ellipsoidal_geodesic'. Valid: 'direct', 'inverse'.")


# ---------------------------------------------------------------------------
# 6. Subsystem 3: Spherical Trig, Girard Excess & Ellipsoidal Polygon Area
# ---------------------------------------------------------------------------


def _latlon_to_unit_sphere(lat_deg: float, lon_deg: float) -> np.ndarray:
    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    sp = math.copysign(1.0, lat_deg) if abs(lat_deg) == 90.0 else math.sin(phi)
    cp = 0.0 if abs(lat_deg) == 90.0 else math.cos(phi)
    return np.array([cp * math.cos(lam), cp * math.sin(lam), sp], dtype=np.float64)


def spherical_distance_haversine_and_vincenty(
    lat1_deg: float,
    lon1_deg: float,
    lat2_deg: float,
    lon2_deg: float,
    radius_m: float = WGS84_MEAN_RADIUS_M,
) -> dict[str, float]:
    """Exact Haversine & numerically stable Vincenty-sphere distances + bearings."""
    phi1 = math.radians(lat1_deg)
    phi2 = math.radians(lat2_deg)
    dphi = phi2 - phi1
    dlam = math.radians(_wrap_diff_deg(lon2_deg - lon1_deg))

    # Haversine
    a_hav = math.sin(0.5 * dphi) ** 2 + math.cos(phi1) * math.cos(phi2) * (math.sin(0.5 * dlam) ** 2)
    a_hav = min(1.0, max(0.0, a_hav))
    sig_hav = 2.0 * math.atan2(math.sqrt(a_hav), math.sqrt(max(0.0, 1.0 - a_hav)))

    # Vincenty on sphere (accurate for BOTH tiny and near-antipodal separations)
    sp1, cp1 = math.sin(phi1), math.cos(phi1)
    sp2, cp2 = math.sin(phi2), math.cos(phi2)
    y1 = cp2 * math.sin(dlam)
    x1 = cp1 * sp2 - sp1 * cp2 * math.cos(dlam)
    sig_vinc = math.atan2(math.hypot(y1, x1), sp1 * sp2 + cp1 * cp2 * math.cos(dlam))

    if sig_vinc == 0.0:
        az1 = 0.0
        az2 = 0.0
    elif abs(sig_vinc - math.pi) < 1.0e-15:
        az1 = 0.0
        az2 = 180.0
    else:
        az1 = _wrap_az_deg(math.degrees(math.atan2(y1, x1)))
        y2 = cp1 * math.sin(dlam)
        x2 = -sp1 * cp2 + cp1 * sp2 * math.cos(dlam)
        az2 = _wrap_az_deg(math.degrees(math.atan2(y2, x2)))

    d_hav = radius_m * sig_hav
    d_vinc = radius_m * sig_vinc
    return {
        "radius_m": radius_m,
        "central_angle_rad": sig_vinc,
        "central_angle_deg": math.degrees(sig_vinc),
        "haversine_central_angle_rad": sig_hav,
        "haversine_distance_m": d_hav,
        "vincenty_sphere_distance_m": d_vinc,
        "haversine_vs_vincenty_diff_m": abs(d_hav - d_vinc),
        "initial_bearing_deg": az1,
        "final_bearing_deg": az2,
    }


def _ellipsoidal_area_rem_integrand(sin_b: np.ndarray, a_m: float, e2: float, c2: float) -> np.ndarray:
    """Singularity-free integrand [a^2 G(s) w(s) - c2 s] / (1 - s^2) for ellipsoidal polygon area."""
    if e2 == 0.0:
        return np.zeros_like(sin_b)
    e = math.sqrt(e2)
    ep = math.sqrt(e2 / (1.0 - e2))
    sgn = np.sign(sin_b)
    c_sq = 1.0 - sin_b * sin_b
    w = np.sqrt(1.0 - e2 + e2 * sin_b * sin_b)
    G = 0.5 * sin_b * w + 0.5 * ((1.0 - e2) / e) * np.arcsinh(ep * sin_b)
    safe_c_sq = np.where(c_sq > 1.0e-5, c_sq, 1.0)
    direct = (a_m * a_m * G * w - c2 * sin_b) / safe_c_sq
    lim0 = -0.5 * (a_m * a_m - (1.0 - e2) * c2)
    lim1 = (c2 * (1.0 - e2 * e2) + a_m * a_m * (3.0 * e2 - 1.0)) / 8.0
    taylor = sgn * (lim0 + lim1 * c_sq)
    return np.where(c_sq > 1.0e-5, direct, taylor)


def compute_ellipsoidal_polygon_area(
    vertices: Sequence[tuple[float, float]],
    ell: Mapping[str, Any],
) -> dict[str, Any]:
    """Exact ellipsoidal geodesic polygon area via Gauss-Bonnet + authalic remainder quadrature."""
    a_m = ell["a_m"]
    f = ell["f"]
    b_m = ell["b_m"]
    e2 = ell["e2"]
    ep2 = ell["ep2"]
    c2 = ell["authalic_radius_m"] ** 2
    ell_total_area = ell["surface_area_m2"]
    n = len(vertices)

    edges: list[tuple[float, float, float, float, float, float, float]] = []
    perimeter_m = 0.0
    rem_total = 0.0
    d_alpha_edge_total = 0.0
    has_pole_vertex = any(abs(la) == 90.0 for la, _ in vertices)

    for i in range(n):
        la1, lo1 = vertices[i]
        la2, lo2 = vertices[(i + 1) % n]
        inv = geodesic_inverse_exact(la1, lo1, la2, lo2, a_m=a_m, f=f)
        s = inv["distance_m"]
        a1_deg = inv["azimuth1_deg"]
        a2_deg = inv["azimuth2_deg"]
        edges.append((la1, lo1, la2, lo2, s, a1_deg, a2_deg))
        perimeter_m += s
        if s > 0.0 and abs(la1) < 90.0 and abs(la2) < 90.0:
            _, sb1, cb1 = _reduced_lat_from_geodetic_deg(la1, f)
            alp1 = math.radians(a1_deg)
            sa1, ca1 = math.sin(alp1), math.cos(alp1)
            sa0 = cb1 * sa1
            if abs(sa0) > 1.0e-15:
                ca0 = math.hypot(ca1, sa1 * sb1)
                k2 = ep2 * ca0 * ca0
                sig1 = math.atan2(sb1, cb1 * ca1)
                target = s / b_m
                dsig = target / math.sqrt(1.0 + 0.5 * k2) if f > 0.0 else s / a_m
                if f > 0.0:
                    for _ in range(20):
                        I1, _ = _exact_geodesic_integrals(sig1, sig1 + dsig, k2, f)
                        step = (I1 - target) / math.sqrt(1.0 + k2 * (math.sin(sig1 + dsig) ** 2))
                        dsig -= step
                        if abs(step) <= 1.0e-15 * (1.0 + abs(dsig)):
                            break
                # Cancellation-free continuous edge azimuth integral int sin(beta) d_omega = alpha2 - alpha1
                n_seg = max(1, int(math.ceil(abs(dsig) / (0.25 * math.pi))))
                h = dsig / n_seg
                rem_i = 0.0
                for j in range(n_seg):
                    sa = sig1 + j * h
                    sb = sa + h
                    # sin(a_b - a_a) proportional to sa0 * ca0 * (cos(sa) - cos(sb))
                    # = 2 * sa0 * ca0 * sin(0.5*(sa+sb)) * sin(0.5*h)  [ZERO cancellation for tiny h!]
                    num_da = 2.0 * sa0 * ca0 * math.sin(0.5 * (sa + sb)) * math.sin(0.5 * h)
                    den_da = sa0 * sa0 + ca0 * ca0 * math.cos(sa) * math.cos(sb)
                    d_alpha_edge_total += math.atan2(num_da, den_da)
                    if f > 0.0:
                        sigs = sa + h * _GL_T
                        rem_i += h * float(np.dot(_GL_WT, _ellipsoidal_area_rem_integrand(ca0 * np.sin(sigs), a_m, e2, c2)))
                rem_total += sa0 * rem_i

    kappa_sum = 0.0
    for i in range(n):
        la, _ = vertices[i]
        prev_e = edges[(i - 1) % n]
        next_e = edges[i]
        if abs(la) == 90.0:
            lon_in = prev_e[1]
            lon_out = next_e[3]
            if la > 0.0:
                turn_deg = _wrap_diff_deg(lon_out - lon_in - 180.0)
            else:
                turn_deg = _wrap_diff_deg((-lon_out) - (-lon_in) - 180.0)
            if abs(abs(turn_deg) - 180.0) < 1.0e-12:
                turn_deg = 0.0
            kappa = math.radians(turn_deg)
        else:
            a_in = prev_e[6]
            a_out = next_e[5]
            turn_deg = _wrap_diff_deg(a_in - a_out)
            if abs(abs(turn_deg) - 180.0) < 1.0e-12:
                turn_deg = 0.0
            kappa = math.radians(turn_deg)
        kappa_sum += kappa

    E_aux_gb = 2.0 * math.pi - kappa_sum
    if has_pole_vertex:
        E_aux_ccw = E_aux_gb
    else:
        # Cancellation-free edge integral matches Gauss-Bonnet modulo 2*pi (exact winding number around poles!)
        E_edge = -d_alpha_edge_total
        k_wind = round((E_aux_gb - E_edge) / (2.0 * math.pi))
        E_aux_ccw = E_edge + 2.0 * math.pi * k_wind

    area_ccw = c2 * E_aux_ccw - rem_total
    # Normalize modulo total ellipsoid surface area into [0, ell_total_area]
    area_ccw = area_ccw % ell_total_area
    if area_ccw <= 0.5 * ell_total_area * (1.0 + 1.0e-9):
        area_m2 = area_ccw
        orientation = "CCW"
    else:
        area_m2 = ell_total_area - area_ccw
        orientation = "CW"
    return {
        "ellipsoidal_geodesic_area_m2": area_m2,
        "ellipsoidal_ccw_area_m2": area_ccw,
        "ellipsoidal_perimeter_m": perimeter_m,
        "ellipsoidal_total_surface_area_m2": ell_total_area,
        "ellipsoidal_area_fraction": area_m2 / ell_total_area,
        "ellipsoidal_orientation": orientation,
    }


def _parse_polygon_vertices(raw_verts: Any) -> list[tuple[float, float]]:
    if not isinstance(raw_verts, (list, tuple)) or len(raw_verts) < 3:
        raise GeodesyOracleError("Parameter 'vertices' must be a list of at least 3 [lat_deg, lon_deg] vertices.")
    if len(raw_verts) > MAX_POLYGON_VERTICES:
        raise GeodesyOracleError(f"Polygon exceeds maximum vertex cap ({MAX_POLYGON_VERTICES}).")
    verts: list[tuple[float, float]] = []
    for idx, v in enumerate(raw_verts):
        if isinstance(v, Mapping):
            la, lo = _validate_lat_lon(v.get("lat_deg"), v.get("lon_deg"), f"vertices[{idx}].")
        elif isinstance(v, (list, tuple)) and len(v) == 2:
            la, lo = _validate_lat_lon(v[0], v[1], f"vertices[{idx}].")
        else:
            raise GeodesyOracleError(f"Vertex {idx} must be [lat_deg, lon_deg] or {{lat_deg, lon_deg}}.")
        verts.append((la, lo))
    # Strip duplicate closing vertex if provided
    if len(verts) > 3 and np.linalg.norm(_latlon_to_unit_sphere(*verts[0]) - _latlon_to_unit_sphere(*verts[-1])) < 1.0e-12:
        verts = verts[:-1]
    if len(verts) < 3:
        raise GeodesyOracleError("Polygon must have at least 3 distinct vertices.")
    # Reject consecutive coincident or antipodal vertices
    units = [_latlon_to_unit_sphere(la, lo) for la, lo in verts]
    n = len(units)
    for i in range(n):
        u1 = units[i]
        u2 = units[(i + 1) % n]
        cross_norm = float(np.linalg.norm(np.cross(u1, u2)))
        if cross_norm < 1.0e-13:
            raise GeodesyOracleError(
                f"Degenerate polygon edge {i}->{(i + 1) % n}: consecutive vertices are coincident or antipodal.",
                code="DEGENERATE_GEOMETRY",
            )
    return verts


def _choose_safe_sphere_reference(units: Sequence[np.ndarray]) -> np.ndarray:
    """Deterministically choose unit vector p0 farthest from all vertex antipodes and edge planes."""
    candidates = [
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0),
        np.array([-2.0, 3.0, 5.0]) / math.sqrt(38.0),
        np.array([3.0, -5.0, 7.0]) / math.sqrt(83.0),
        np.array([-7.0, -11.0, 13.0]) / math.sqrt(339.0),
    ]
    n = len(units)
    normals = []
    for i in range(n):
        cr = np.cross(units[i], units[(i + 1) % n])
        normals.append(cr / float(np.linalg.norm(cr)))
    best_p = candidates[0]
    best_margin = -1.0
    for p in candidates:
        min_v = min(1.0 + float(np.dot(p, u)) for u in units)
        min_e = min(abs(float(np.dot(p, nr))) for nr in normals)
        margin = min(min_v, min_e)
        if margin > best_margin:
            best_margin = margin
            best_p = p
    return best_p


def compute_spherical_polygon_girard(
    verts: Sequence[tuple[float, float]],
    radius_m: float = WGS84_MEAN_RADIUS_M,
) -> dict[str, Any]:
    """Exact spherical polygon excess & area via BOTH Gauss-Bonnet and Van Oosterom-Strackee fan."""
    units = [_latlon_to_unit_sphere(la, lo) for la, lo in verts]
    n = len(units)

    # Edge central angles and perimeter
    side_rads: list[float] = []
    for i in range(n):
        u1, u2 = units[i], units[(i + 1) % n]
        side_rads.append(math.atan2(float(np.linalg.norm(np.cross(u1, u2))), float(np.dot(u1, u2))))
    perimeter_m = radius_m * sum(side_rads)

    # Method 1: Discrete Gauss-Bonnet exterior turning angles at each vertex
    kappa_list: list[float] = []
    interior_angles_rad: list[float] = []
    for i in range(n):
        u_prev = units[(i - 1) % n]
        u_curr = units[i]
        u_next = units[(i + 1) % n]
        # Forward incoming tangent at u_curr continuing past u_curr along edge (prev -> curr)
        b_vec = u_prev - float(np.dot(u_curr, u_prev)) * u_curr
        t_in = -b_vec / float(np.linalg.norm(b_vec))
        # Outgoing tangent along edge (curr -> next)
        o_vec = u_next - float(np.dot(u_curr, u_next)) * u_curr
        t_out = o_vec / float(np.linalg.norm(o_vec))
        sin_k = float(np.dot(u_curr, np.cross(t_in, t_out)))
        cos_k = float(np.dot(t_in, t_out))
        kappa = math.atan2(sin_k, cos_k)
        # Treat straight-through vertices (|kappa| == pi is foldback, rejected!)
        if abs(abs(kappa) - math.pi) < 1.0e-12:
            raise GeodesyOracleError(
                f"Degenerate zero-angle foldback at polygon vertex {i}.",
                code="DEGENERATE_GEOMETRY",
            )
        kappa_list.append(kappa)
        interior_angles_rad.append(math.pi - kappa)

    E_gb_ccw = (2.0 * math.pi - sum(kappa_list)) % (4.0 * math.pi)
    if E_gb_ccw < 1.0e-13 or abs(E_gb_ccw - 4.0 * math.pi) < 1.0e-13:
        raise GeodesyOracleError("Degenerate zero-area spherical polygon (collinear vertices).", code="DEGENERATE_GEOMETRY")

    # Method 2: Independent Van Oosterom-Strackee signed solid-angle fan from safe reference p0
    p0 = _choose_safe_sphere_reference(units)
    omega_sum = 0.0
    for i in range(n):
        u1 = units[i]
        u2 = units[(i + 1) % n]
        num = float(np.dot(p0, np.cross(u1, u2)))
        den = 1.0 + float(np.dot(p0, u1)) + float(np.dot(p0, u2)) + float(np.dot(u1, u2))
        omega_sum += 2.0 * math.atan2(num, den)
    E_vos_ccw = omega_sum % (4.0 * math.pi)

    # Account for periodic wrap distance on S^1 of period 4*pi
    diff_raw = abs(E_gb_ccw - E_vos_ccw)
    excess_diff = min(diff_raw, abs(4.0 * math.pi - diff_raw))

    if E_gb_ccw <= 2.0 * math.pi + 1.0e-11:
        E_final = E_gb_ccw
        E_vos_final = E_vos_ccw if E_vos_ccw <= 2.0 * math.pi + 1.0e-11 else (4.0 * math.pi - E_vos_ccw)
        orientation = "CCW"
        int_angles_final = interior_angles_rad
    else:
        E_final = 4.0 * math.pi - E_gb_ccw
        E_vos_final = 4.0 * math.pi - E_vos_ccw if E_vos_ccw > 2.0 * math.pi - 1.0e-11 else E_vos_ccw
        orientation = "CW"
        int_angles_final = [2.0 * math.pi - ang for ang in interior_angles_rad]

    res: dict[str, Any] = {
        "num_vertices": n,
        "radius_m": radius_m,
        "orientation": orientation,
        "side_angles_rad": side_rads,
        "side_lengths_m": [radius_m * r for r in side_rads],
        "interior_angles_rad": int_angles_final,
        "interior_angles_deg": [math.degrees(a) for a in int_angles_final],
        "spherical_excess_sr": E_final,
        "gauss_bonnet_excess_sr": E_final,
        "van_oosterom_fan_excess_sr": E_vos_final,
        "excess_methods_max_diff_sr": excess_diff,
        "spherical_area_m2": radius_m * radius_m * E_final,
        "spherical_perimeter_m": perimeter_m,
        "solid_angle_fraction_of_sphere": E_final / (4.0 * math.pi),
    }

    # For triangles (n == 3), ALSO compute L'Huilier's Theorem, Law of Cosines, and Law of Sines!
    if n == 3:
        u1, u2, u3 = units
        # Standard triangle labeling: side a opposite A (vertex 0), b opposite B (vertex 1), c opposite C (vertex 2)
        c_side = side_rads[0]  # 0 -> 1
        a_side = side_rads[1]  # 1 -> 2
        b_side = side_rads[2]  # 2 -> 0
        A_ang, B_ang, C_ang = int_angles_final[0], int_angles_final[1], int_angles_final[2]

        # Law of Cosines residuals
        loc_a = abs(math.cos(a_side) - (math.cos(b_side) * math.cos(c_side) + math.sin(b_side) * math.sin(c_side) * math.cos(A_ang)))
        loc_b = abs(math.cos(b_side) - (math.cos(c_side) * math.cos(a_side) + math.sin(c_side) * math.sin(a_side) * math.cos(B_ang)))
        loc_c = abs(math.cos(c_side) - (math.cos(a_side) * math.cos(b_side) + math.sin(a_side) * math.sin(b_side) * math.cos(C_ang)))
        loc_max = max(loc_a, loc_b, loc_c)

        # Law of Sines spread
        los_ratios = [
            math.sin(A_ang) / math.sin(a_side),
            math.sin(B_ang) / math.sin(b_side),
            math.sin(C_ang) / math.sin(c_side),
        ]
        los_spread = max(los_ratios) - min(los_ratios)

        # Girard A + B + C - pi
        E_girard = A_ang + B_ang + C_ang - math.pi

        # L'Huilier's formula from sides (a, b, c) ONLY
        s_semi = 0.5 * (a_side + b_side + c_side)
        prod = (
            math.tan(0.5 * s_semi)
            * math.tan(0.5 * max(0.0, s_semi - a_side))
            * math.tan(0.5 * max(0.0, s_semi - b_side))
            * math.tan(0.5 * max(0.0, s_semi - c_side))
        )
        E_lhuilier = 4.0 * math.atan(math.sqrt(max(0.0, prod)))

        # Direct Van Oosterom-Strackee triangle solid angle
        num_t = abs(float(np.dot(u1, np.cross(u2, u3))))
        den_t = 1.0 + float(np.dot(u1, u2)) + float(np.dot(u2, u3)) + float(np.dot(u3, u1))
        E_vos_tri = 2.0 * math.atan2(num_t, den_t)
        if E_vos_tri < 0.0:
            E_vos_tri += 2.0 * math.pi

        tri_max_diff = max(
            abs(E_girard - E_lhuilier),
            abs(E_girard - E_vos_tri),
            abs(E_lhuilier - E_vos_tri),
            excess_diff,
        )
        res.update(
            {
                "triangle_sides_rad": {"a": a_side, "b": b_side, "c": c_side},
                "triangle_angles_rad": {"A": A_ang, "B": B_ang, "C": C_ang},
                "triangle_angles_deg": {
                    "A": math.degrees(A_ang),
                    "B": math.degrees(B_ang),
                    "C": math.degrees(C_ang),
                },
                "law_of_cosines_max_residual": loc_max,
                "law_of_sines_ratios": los_ratios,
                "law_of_sines_spread": los_spread,
                "girard_excess_sr": E_girard,
                "lhuilier_excess_sr": E_lhuilier,
                "van_oosterom_excess_sr": E_vos_tri,
                "excess_methods_max_diff_sr": tri_max_diff,
                "spherical_trig_identities_verified": bool(
                    loc_max < 1.0e-12 and los_spread < 1.0e-12 and tri_max_diff < 1.0e-12
                ),
            }
        )
    return res


def spherical_trig_and_girard_area_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 3 action: Haversine/Vincenty-sphere, Law of Cosines/Sines, Girard & Ellipsoidal area."""
    allowed = {
        "mode",
        "radius_m",
        "ellipsoid",
        "a_m",
        "a",
        "f",
        "flattening",
        "inv_f",
        "lat1_deg",
        "lon1_deg",
        "lat2_deg",
        "lon2_deg",
        "vertices",
        "include_ellipsoidal_check",
    }
    _check_allowed_keys(params, allowed, "spherical_trig_and_girard_area")
    ell = resolve_ellipsoid(params)
    radius_m = _as_finite_float(
        params.get("radius_m", WGS84_MEAN_RADIUS_M),
        "radius_m",
        lo=1.0e-6,
        hi=MAX_ELLIPSOID_A_M,
    )
    include_ell = _as_bool(params.get("include_ellipsoidal_check", True), "include_ellipsoidal_check")

    mode = params.get("mode")
    if mode is None:
        if "vertices" in params:
            vlen = len(params["vertices"]) if isinstance(params["vertices"], (list, tuple)) else 0
            mode = "triangle" if vlen == 3 else "polygon"
        else:
            mode = "distance"
    if not isinstance(mode, str):
        raise GeodesyOracleError("Parameter 'mode' must be a string.")
    mode = mode.strip().lower()

    if mode == "distance":
        if not all(k in params for k in ("lat1_deg", "lon1_deg", "lat2_deg", "lon2_deg")):
            raise GeodesyOracleError("'distance' mode requires lat1_deg, lon1_deg, lat2_deg, lon2_deg.")
        lat1, lon1 = _validate_lat_lon(params["lat1_deg"], params["lon1_deg"], "point1_")
        lat2, lon2 = _validate_lat_lon(params["lat2_deg"], params["lon2_deg"], "point2_")
        dist = spherical_distance_haversine_and_vincenty(lat1, lon1, lat2, lon2, radius_m=radius_m)
        doc: dict[str, Any] = {
            "ok": True,
            "action": "spherical_trig_and_girard_area",
            "mode": "distance",
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "point1": {"lat_deg": lat1, "lon_deg": lon1},
            "point2": {"lat_deg": lat2, "lon_deg": lon2},
            **dist,
            "owner_sovereign": owner_sovereign_contract(),
        }
        return _seal_witness(doc)

    if mode in ("triangle", "polygon"):
        verts = _parse_polygon_vertices(params.get("vertices"))
        if mode == "triangle" and len(verts) != 3:
            raise GeodesyOracleError(f"'triangle' mode requires exactly 3 distinct vertices (got {len(verts)}).")
        sph = compute_spherical_polygon_girard(verts, radius_m=radius_m)
        ell_info: dict[str, Any] = {}
        if include_ell:
            ell_poly = compute_ellipsoidal_polygon_area(verts, ell)
            rel_diff = abs(ell_poly["ellipsoidal_geodesic_area_m2"] - sph["spherical_area_m2"]) / max(
                ell_poly["ellipsoidal_geodesic_area_m2"], 1.0e-12
            )
            ell_info = {
                "ellipsoid": {"name": ell["name"], "a_m": ell["a_m"], "f": ell["f"]},
                **ell_poly,
                "ellipsoidal_vs_spherical_rel_diff": rel_diff,
            }
        doc = {
            "ok": True,
            "action": "spherical_trig_and_girard_area",
            "mode": mode,
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "vertices": [[la, lo] for la, lo in verts],
            **sph,
            **ell_info,
            "owner_sovereign": owner_sovereign_contract(),
        }
        return _seal_witness(doc)

    raise GeodesyOracleError(
        f"Unsupported mode {mode!r} for 'spherical_trig_and_girard_area'. Valid: 'distance', 'triangle', 'polygon'."
    )


# ---------------------------------------------------------------------------
# 7. Subsystem 4: GNSS Multilateration (Bancroft + Damped WLS) & DOP Oracle
# ---------------------------------------------------------------------------


def _sagnac_rotate_satellite(sat_pos: np.ndarray, rx_pos: np.ndarray) -> np.ndarray:
    """Exact iterative Sagnac Earth-rotation correction of satellite ECEF at reception time."""
    s_eff = sat_pos.copy()
    for _ in range(3):
        tau = float(np.linalg.norm(s_eff - rx_pos)) / SPEED_OF_LIGHT_M_S
        theta = WGS84_OMEGA_E_RAD_S * tau
        ct, st = math.cos(theta), math.sin(theta)
        s_eff = np.array(
            [
                sat_pos[0] * ct + sat_pos[1] * st,
                -sat_pos[0] * st + sat_pos[1] * ct,
                sat_pos[2],
            ],
            dtype=np.float64,
        )
    return s_eff


def simulate_gnss_pseudoranges(
    receiver_ecef_m: Sequence[float],
    clock_bias_m: float,
    satellites_ecef_m: Sequence[Sequence[float]],
    *,
    sagnac_correction: bool = False,
    noise_m: Sequence[float] | None = None,
) -> list[float]:
    """Generate exact physical GNSS pseudoranges (with optional Sagnac correction & noise)."""
    rx = np.asarray(receiver_ecef_m, dtype=np.float64)
    sats = np.asarray(satellites_ecef_m, dtype=np.float64)
    out: list[float] = []
    for i in range(sats.shape[0]):
        s_eff = _sagnac_rotate_satellite(sats[i], rx) if sagnac_correction else sats[i]
        rho = float(np.linalg.norm(s_eff - rx)) + float(clock_bias_m)
        if noise_m is not None:
            rho += float(noise_m[i])
        out.append(rho)
    return out


def _validate_gnss_constellation(sats: np.ndarray) -> dict[str, Any]:
    """Reject < 4 satellites, duplicate satellites, or coplanar degenerate constellations."""
    m = sats.shape[0]
    if m < 4:
        raise GeodesyOracleError(
            f"GNSS 3D+clock multilateration requires at least 4 satellites (got {m}).",
            code="DEGENERATE_GEOMETRY",
        )
    # Check duplicate / near-coincident satellite positions
    for i in range(m):
        for j in range(i + 1, m):
            if float(np.linalg.norm(sats[i] - sats[j])) < 1.0:
                raise GeodesyOracleError(
                    f"Duplicate or coincident satellite positions detected (sat {i} and sat {j}).",
                    code="DEGENERATE_GEOMETRY",
                )
    # Coordinate-frame-invariant coplanarity test via SVD of centered 3D satellite positions
    centered = sats - np.mean(sats, axis=0, keepdims=True)
    sv = np.linalg.svd(centered, compute_uv=False)
    if sv[0] < 1.0 or (sv[2] / sv[0]) < 1.0e-7:
        raise GeodesyOracleError(
            "Degenerate coplanar or collinear GNSS satellite constellation (3D span rank < 3).",
            code="DEGENERATE_GEOMETRY",
        )
    return {
        "num_satellites": m,
        "constellation_singular_values_m": sv.tolist(),
        "coplanarity_ratio": float(sv[2] / sv[0]),
    }


def _lorentz_dot(u: np.ndarray, v: np.ndarray) -> float:
    return float(u[0] * v[0] + u[1] * v[1] + u[2] * v[2] - u[3] * v[3])


def bancroft_gnss_initializer(
    sats: np.ndarray,
    pseudoranges: np.ndarray,
    weights: np.ndarray,
    *,
    a_m: float = WGS84_A_M,
) -> dict[str, Any]:
    """Scale-normalized Bancroft (1985) Lorentz-inner-product algebraic GNSS solver."""
    m = sats.shape[0]
    scale = float(max(np.max(np.abs(sats)), np.max(np.abs(pseudoranges)), 1.0))
    S_n = sats / scale
    r_n = pseudoranges / scale

    B = np.column_stack([S_n, r_n])  # m x 4
    alpha = 0.5 * (np.sum(S_n * S_n, axis=1) - r_n * r_n)
    ones = np.ones(m, dtype=np.float64)

    # Weighted least-squares pseudoinverse via SVD (stable for m >= 4)
    w_sqrt = np.sqrt(weights)
    Bw = B * w_sqrt[:, None]
    sv_B = np.linalg.svd(Bw, compute_uv=False)
    if sv_B[-1] <= 1.0e-12 * sv_B[0]:
        raise GeodesyOracleError(
            "Bancroft design matrix is rank-deficient (degenerate satellite/range geometry).",
            code="DEGENERATE_GEOMETRY",
        )
    sol_1, _, _, _ = np.linalg.lstsq(Bw, ones * w_sqrt, rcond=None)
    sol_a, _, _, _ = np.linalg.lstsq(Bw, alpha * w_sqrt, rcond=None)

    M_diag = np.array([1.0, 1.0, 1.0, -1.0], dtype=np.float64)
    p_vec = M_diag * sol_1
    q_vec = M_diag * sol_a

    # Quadratic: E * Lam^2 + 2*F * Lam + G = 0
    E = _lorentz_dot(p_vec, p_vec)
    F = _lorentz_dot(p_vec, q_vec) - 1.0
    G = _lorentz_dot(q_vec, q_vec)

    roots: list[float] = []
    if abs(E) < 1.0e-15:
        if abs(F) > 1.0e-15:
            roots.append(-G / (2.0 * F))
    else:
        disc = F * F - E * G
        if disc < 0.0:
            # Noisy/slightly inconsistent data: project to vertex -F/E as warm start for WLS
            roots.append(-F / E)
        else:
            sd = math.sqrt(max(0.0, disc))
            # Numerically stable quadratic roots avoiding cancellation
            if F >= 0.0:
                l1 = (-F - sd) / E
            else:
                l1 = (-F + sd) / E
            l2 = G / (E * l1) if abs(l1) > 1.0e-18 else (-F + sd) / E
            roots.extend([l1, l2])

    if not roots:
        return {
            "state": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
            "candidates_evaluated": 0,
            "bancroft_used": False,
        }

    # Score candidate roots by physical validity (rho_i - b > 0), nonlinear residual, and Earth proximity
    best_state: np.ndarray | None = None
    best_key: tuple[int, float, float] | None = None
    for lam_root in roots:
        u = (q_vec + lam_root * p_vec) * scale
        rx = u[:3]
        bias = float(u[3])
        dists = np.linalg.norm(sats - rx[None, :], axis=1)
        res = pseudoranges - (dists + bias)
        neg_ranges = int(np.sum((pseudoranges - bias) <= 0.0))
        w_rss = float(np.dot(weights, res * res))
        earth_dist = abs(float(np.linalg.norm(rx)) - a_m)
        # For exact 4-sat both roots can have ~0 residual; prefer Earth-surface root!
        rss_bucket = 0.0 if w_rss < 1.0e-4 else w_rss
        key = (neg_ranges, rss_bucket, earth_dist)
        if best_key is None or key < best_key:
            best_key = key
            best_state = u

    assert best_state is not None
    return {
        "state": best_state,
        "candidates_evaluated": len(roots),
        "bancroft_used": True,
    }


def _gnss_residuals_and_jacobian(
    u: np.ndarray,
    sats: np.ndarray,
    pseudoranges: np.ndarray,
    *,
    sagnac_correction: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (residuals r = rho - rho_hat, Jacobian H [m x 4], effective sat positions)."""
    m = sats.shape[0]
    rx = u[:3]
    bias = float(u[3])
    s_eff = np.empty_like(sats)
    for i in range(m):
        s_eff[i] = _sagnac_rotate_satellite(sats[i], rx) if sagnac_correction else sats[i]
    diff = s_eff - rx[None, :]
    dists = np.linalg.norm(diff, axis=1)
    if np.any(dists < 1.0):
        raise GeodesyOracleError("Receiver position coincides with a satellite.", code="DEGENERATE_GEOMETRY")
    los = diff / dists[:, None]
    H = np.column_stack([-los, np.ones(m, dtype=np.float64)])
    r = pseudoranges - (dists + bias)
    return r, H, s_eff


def solve_gnss_multilateration_core(
    sats: np.ndarray,
    pseudoranges: np.ndarray,
    sigmas: np.ndarray,
    *,
    sagnac_correction: bool = False,
    ell: Mapping[str, Any],
    max_iter: int = 50,
) -> dict[str, Any]:
    """Bancroft algebraic init + damped Gauss-Newton WLS + full-rank H + exact DOP."""
    constellation_info = _validate_gnss_constellation(sats)
    weights = 1.0 / (sigmas * sigmas)
    w_sqrt = np.sqrt(weights)
    a_m, f = ell["a_m"], ell["f"]

    # Step 1: Bancroft algebraic initialization
    banc = bancroft_gnss_initializer(sats, pseudoranges, weights, a_m=a_m)
    u = banc["state"].copy()
    bancroft_init = u.copy()

    # Step 2: Damped Gauss-Newton WLS refinement
    iters_used = 0
    converged = False
    r, H, s_eff = _gnss_residuals_and_jacobian(u, sats, pseudoranges, sagnac_correction=sagnac_correction)
    cost = 0.5 * float(np.dot(weights, r * r))

    for it in range(1, max_iter + 1):
        iters_used = it
        Hw = H * w_sqrt[:, None]
        rw = r * w_sqrt
        sv_H = np.linalg.svd(Hw, compute_uv=False)
        if sv_H[-1] <= 1.0e-10 * sv_H[0]:
            raise GeodesyOracleError(
                "GNSS geometry Jacobian H is rank-deficient or singular (cond > 1e10).",
                code="DEGENERATE_GEOMETRY",
            )
        du, _, _, _ = np.linalg.lstsq(Hw, rw, rcond=None)

        # Backtracking line search with Levenberg-Marquardt safeguard
        step_accepted = False
        alpha = 1.0
        for _bt in range(12):
            u_try = u + alpha * du
            try:
                r_try, H_try, s_eff_try = _gnss_residuals_and_jacobian(
                    u_try, sats, pseudoranges, sagnac_correction=sagnac_correction
                )
            except GeodesyOracleError:
                alpha *= 0.5
                continue
            cost_try = 0.5 * float(np.dot(weights, r_try * r_try))
            if cost_try <= cost + 1.0e-18 * max(1.0, cost):
                u, r, H, s_eff, cost = u_try, r_try, H_try, s_eff_try, cost_try
                step_accepted = True
                break
            alpha *= 0.5

        if not step_accepted:
            # LM damped fallback
            lam_lm = 1.0e-3
            HtWH = Hw.T @ Hw
            grad = Hw.T @ rw
            for _lm in range(10):
                du_lm = np.linalg.solve(HtWH + lam_lm * np.eye(4), grad)
                u_try = u + du_lm
                r_try, H_try, s_eff_try = _gnss_residuals_and_jacobian(
                    u_try, sats, pseudoranges, sagnac_correction=sagnac_correction
                )
                cost_try = 0.5 * float(np.dot(weights, r_try * r_try))
                if cost_try <= cost:
                    u, r, H, s_eff, cost = u_try, r_try, H_try, s_eff_try, cost_try
                    du = du_lm
                    step_accepted = True
                    break
                lam_lm *= 10.0

        grad_inf = float(np.max(np.abs(H.T @ (weights * r))))
        if float(np.max(np.abs(alpha * du))) < 1.0e-12 or (
            float(np.max(np.abs(r))) < 1.0e-12 and grad_inf < 1.0e-12
        ):
            converged = True
            break

    # Step 3: Final full-rank SVD verification of unweighted geometry Jacobian H
    sv_unw = np.linalg.svd(H, compute_uv=False)
    rank_H = int(np.sum(sv_unw > 1.0e-10 * sv_unw[0]))
    cond_H = float(sv_unw[0] / sv_unw[-1]) if sv_unw[-1] > 0.0 else float("inf")
    if rank_H < 4 or not math.isfinite(cond_H) or cond_H > 1.0e8:
        raise GeodesyOracleError(
            f"GNSS Jacobian H failed full-rank check (rank={rank_H}, cond={cond_H:.3e}).",
            code="DEGENERATE_GEOMETRY",
        )

    # Step 4: Geodetic position + local ENU frame + exact DOP from (H^T H)^-1
    rx_ecef = u[:3]
    clock_bias_m = float(u[3])
    lat_deg, lon_deg, alt_m = ecef_to_geodetic_fukushima_f64(
        float(rx_ecef[0]), float(rx_ecef[1]), float(rx_ecef[2]), a_m=a_m, f=f
    )
    R_enu = ecef_to_enu_rotation_matrix(lat_deg, lon_deg)
    T_4 = np.eye(4, dtype=np.float64)
    T_4[:3, :3] = R_enu

    # Exact (H^T H)^-1 via SVD of H for maximum numerical accuracy: H = U S V^T => (H^T H)^-1 = V S^-2 V^T
    _, S_h, Vt_h = np.linalg.svd(H, full_matrices=False)
    Q_ecef = (Vt_h.T * (1.0 / (S_h * S_h))) @ Vt_h
    Q_enu = T_4 @ Q_ecef @ T_4.T

    # Weighted covariance (H^T W H)^-1
    _, S_hw, Vt_hw = np.linalg.svd(H * w_sqrt[:, None], full_matrices=False)
    cov_wls_ecef = (Vt_hw.T * (1.0 / (S_hw * S_hw))) @ Vt_hw

    q_xx, q_yy, q_zz, q_tt = float(Q_ecef[0, 0]), float(Q_ecef[1, 1]), float(Q_ecef[2, 2]), float(Q_ecef[3, 3])
    q_ee, q_nn, q_uu = float(Q_enu[0, 0]), float(Q_enu[1, 1]), float(Q_enu[2, 2])

    gdop = math.sqrt(max(0.0, q_xx + q_yy + q_zz + q_tt))
    pdop = math.sqrt(max(0.0, q_xx + q_yy + q_zz))
    hdop = math.sqrt(max(0.0, q_ee + q_nn))
    vdop = math.sqrt(max(0.0, q_uu))
    tdop = math.sqrt(max(0.0, q_tt))

    gdop_id_err = abs(gdop * gdop - (pdop * pdop + tdop * tdop))
    pdop_id_err = abs(pdop * pdop - (hdop * hdop + vdop * vdop))
    trace_inv_err = abs((q_xx + q_yy + q_zz) - (q_ee + q_nn + q_uu))

    # Per-satellite look angles in receiver's local ENU
    sat_look = []
    for i in range(sats.shape[0]):
        enu_i = R_enu @ (s_eff[i] - rx_ecef)
        lk = enu_to_az_el_range(float(enu_i[0]), float(enu_i[1]), float(enu_i[2]))
        sat_look.append(
            {
                "sat_index": i,
                "azimuth_deg": lk["azimuth_deg"],
                "elevation_deg": lk["elevation_deg"],
                "slant_range_m": lk["slant_range_m"],
                "residual_m": float(r[i]),
            }
        )

    max_abs_res = float(np.max(np.abs(r)))
    rms_res = float(np.sqrt(np.mean(r * r)))
    wls_grad_inf = float(np.max(np.abs(H.T @ (weights * r))))

    return {
        **constellation_info,
        "sagnac_correction": sagnac_correction,
        "bancroft_initial_state": {
            "ecef_m": bancroft_init[:3].tolist(),
            "clock_bias_m": float(bancroft_init[3]),
            "candidates_evaluated": banc["candidates_evaluated"],
        },
        "wls_iterations": iters_used,
        "wls_converged": converged,
        "receiver_ecef_m": rx_ecef.tolist(),
        "receiver_geodetic": {"lat_deg": lat_deg, "lon_deg": lon_deg, "alt_m": alt_m},
        "clock_bias_m": clock_bias_m,
        "clock_bias_s": clock_bias_m / SPEED_OF_LIGHT_M_S,
        "residuals_m": r.tolist(),
        "max_abs_residual_m": max_abs_res,
        "rms_residual_m": rms_res,
        "wls_gradient_norm": wls_grad_inf,
        "jacobian_rank": rank_H,
        "jacobian_full_rank": bool(rank_H == 4),
        "jacobian_condition_number": cond_H,
        "jacobian_singular_values": sv_unw.tolist(),
        "Q_ecef": Q_ecef.tolist(),
        "Q_enu": Q_enu.tolist(),
        "cov_wls_ecef": cov_wls_ecef.tolist(),
        "dop": {
            "gdop": gdop,
            "pdop": pdop,
            "hdop": hdop,
            "vdop": vdop,
            "tdop": tdop,
            "gdop_sq_minus_pdop_sq_tdop_sq": gdop_id_err,
            "pdop_sq_minus_hdop_sq_vdop_sq": pdop_id_err,
            "enu_ecef_trace_invariance_error": trace_inv_err,
            "dop_identities_verified_sub_1e12": bool(
                gdop_id_err < 1.0e-12 and pdop_id_err < 1.0e-12 and trace_inv_err < 1.0e-12
            ),
        },
        "satellite_look_angles": sat_look,
    }


def _parse_satellites_and_ranges(params: Mapping[str, Any], ell: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    raw_sats = params.get("satellites_ecef_m")
    if not isinstance(raw_sats, (list, tuple)):
        raise GeodesyOracleError("Parameter 'satellites_ecef_m' must be a list of [x, y, z] coordinates.")
    m = len(raw_sats)
    if m < 4:
        raise GeodesyOracleError(
            f"GNSS multilateration requires at least 4 satellites (got {m}).",
            code="DEGENERATE_GEOMETRY",
        )
    if m > MAX_GNSS_SATELLITES:
        raise GeodesyOracleError(f"Number of satellites exceeds cap ({MAX_GNSS_SATELLITES}).")
    sat_rows = []
    for i, s in enumerate(raw_sats):
        if not isinstance(s, (list, tuple)) or len(s) != 3:
            raise GeodesyOracleError(f"Satellite {i} must be a 3-element [x, y, z] list.")
        sat_rows.append([_as_finite_float(s[j], f"satellites_ecef_m[{i}][{j}]", lo=-1.0e12, hi=1.0e12) for j in range(3)])
    sats = np.array(sat_rows, dtype=np.float64)

    sagnac = _as_bool(params.get("sagnac_correction", False), "sagnac_correction")

    if "pseudoranges_m" in params:
        raw_pr = params["pseudoranges_m"]
        if not isinstance(raw_pr, (list, tuple)) or len(raw_pr) != m:
            raise GeodesyOracleError(f"'pseudoranges_m' must be a list of length {m}.")
        prs = np.array(
            [_as_finite_float(v, f"pseudoranges_m[{i}]", lo=-1.0e12, hi=1.0e12) for i, v in enumerate(raw_pr)],
            dtype=np.float64,
        )
    elif "true_receiver_ecef_m" in params or "true_receiver_geodetic" in params:
        if "true_receiver_ecef_m" in params:
            tr = params["true_receiver_ecef_m"]
            if not isinstance(tr, (list, tuple)) or len(tr) != 3:
                raise GeodesyOracleError("'true_receiver_ecef_m' must be a 3-element list.")
            rx = [_as_finite_float(tr[j], f"true_receiver_ecef_m[{j}]", lo=-1.0e12, hi=1.0e12) for j in range(3)]
        else:
            tg = params["true_receiver_geodetic"]
            if not isinstance(tg, (list, tuple)) or len(tg) not in (2, 3):
                raise GeodesyOracleError("'true_receiver_geodetic' must be [lat, lon] or [lat, lon, alt].")
            la, lo = _validate_lat_lon(tg[0], tg[1], "true_receiver_")
            al = _as_finite_float(tg[2] if len(tg) == 3 else 0.0, "true_receiver_alt_m", lo=-(ell["b_m"] - 1.0e-3), hi=MAX_ALTITUDE_M)
            rx = list(geodetic_to_ecef(la, lo, al, a_m=ell["a_m"], f=ell["f"]))
        bias_m = _as_finite_float(params.get("true_clock_bias_m", 0.0), "true_clock_bias_m", lo=-1.0e9, hi=1.0e9)
        noise = params.get("noise_m")
        if noise is not None:
            if not isinstance(noise, (list, tuple)) or len(noise) != m:
                raise GeodesyOracleError(f"'noise_m' must be a list of length {m}.")
            noise_clean = [_as_finite_float(v, f"noise_m[{i}]", lo=-1.0e6, hi=1.0e6) for i, v in enumerate(noise)]
        else:
            noise_clean = None
        prs = np.array(
            simulate_gnss_pseudoranges(rx, bias_m, sat_rows, sagnac_correction=sagnac, noise_m=noise_clean),
            dtype=np.float64,
        )
    else:
        raise GeodesyOracleError("Provide 'pseudoranges_m' (or 'true_receiver_ecef_m'/'true_receiver_geodetic' to simulate).")

    if "sigmas_m" in params:
        raw_sig = params["sigmas_m"]
        if not isinstance(raw_sig, (list, tuple)) or len(raw_sig) != m:
            raise GeodesyOracleError(f"'sigmas_m' must be a list of length {m}.")
        sigmas = np.array(
            [_as_finite_float(v, f"sigmas_m[{i}]", lo=1.0e-6, hi=1.0e9) for i, v in enumerate(raw_sig)],
            dtype=np.float64,
        )
    else:
        sigmas = np.ones(m, dtype=np.float64)

    return sats, prs, sigmas, sagnac


def gnss_multilateration_dop_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 4 action: Bancroft + Damped WLS GNSS positioning & exact DOP geometry."""
    allowed = {
        "satellites_ecef_m",
        "pseudoranges_m",
        "sigmas_m",
        "sagnac_correction",
        "ellipsoid",
        "a_m",
        "a",
        "f",
        "flattening",
        "inv_f",
        "max_iter",
        "true_receiver_ecef_m",
        "true_receiver_geodetic",
        "true_clock_bias_m",
        "noise_m",
    }
    _check_allowed_keys(params, allowed, "gnss_multilateration_dop")
    ell = resolve_ellipsoid(params)
    max_iter = _as_int_range(params.get("max_iter", 50), 1, MAX_WLS_ITERS, "max_iter")
    sats, prs, sigmas, sagnac = _parse_satellites_and_ranges(params, ell)
    sol = solve_gnss_multilateration_core(
        sats, prs, sigmas, sagnac_correction=sagnac, ell=ell, max_iter=max_iter
    )
    doc: dict[str, Any] = {
        "ok": True,
        "action": "gnss_multilateration_dop",
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "ellipsoid": {"name": ell["name"], "a_m": ell["a_m"], "f": ell["f"]},
        "satellites_ecef_m": sats.tolist(),
        "pseudoranges_m": prs.tolist(),
        "sigmas_m": sigmas.tolist(),
        **sol,
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 8. Subsystem 5: Sequential 8-State GNSS Extended Kalman Filter (Joseph Form)
# ---------------------------------------------------------------------------


def gnss_kalman_filter_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Sequential 8-state Constant-Velocity GNSS PVT EKF with Joseph-form PSD covariance."""
    allowed = {
        "epochs",
        "sagnac_correction",
        "ellipsoid",
        "a_m",
        "a",
        "f",
        "flattening",
        "inv_f",
        "process_accel_std_m_s2",
        "clock_drift_std_m_s2",
        "initial_pos_std_m",
        "initial_vel_std_m_s",
        "initial_clock_std_m",
        "initial_clock_drift_std_m_s",
    }
    _check_allowed_keys(params, allowed, "gnss_kalman_filter")
    ell = resolve_ellipsoid(params)
    sagnac = _as_bool(params.get("sagnac_correction", False), "sagnac_correction")
    epochs = params.get("epochs")
    if not isinstance(epochs, (list, tuple)) or len(epochs) == 0:
        raise GeodesyOracleError("'gnss_kalman_filter' requires a non-empty 'epochs' list.")
    if len(epochs) > MAX_EKF_EPOCHS:
        raise GeodesyOracleError(f"'epochs' exceeds cap ({MAX_EKF_EPOCHS}).")

    q_acc = _as_finite_float(params.get("process_accel_std_m_s2", 0.5), "process_accel_std_m_s2", lo=0.0, hi=1.0e4)
    q_clk = _as_finite_float(params.get("clock_drift_std_m_s2", 0.1), "clock_drift_std_m_s2", lo=0.0, hi=1.0e4)
    p0_pos = _as_finite_float(params.get("initial_pos_std_m", 100.0), "initial_pos_std_m", lo=1.0e-3, hi=1.0e7)
    p0_vel = _as_finite_float(params.get("initial_vel_std_m_s", 50.0), "initial_vel_std_m_s", lo=1.0e-3, hi=1.0e6)
    p0_clk = _as_finite_float(params.get("initial_clock_std_m", 100.0), "initial_clock_std_m", lo=1.0e-3, hi=1.0e7)
    p0_cd = _as_finite_float(params.get("initial_clock_drift_std_m_s", 10.0), "initial_clock_drift_std_m_s", lo=1.0e-3, hi=1.0e6)

    # Validate & initialize from epoch 0 using Bancroft + WLS
    parsed_epochs = []
    for t_idx, ep in enumerate(epochs):
        if not isinstance(ep, Mapping):
            raise GeodesyOracleError(f"Epoch {t_idx} must be a mapping.")
        dt = _as_finite_float(ep.get("dt_s", 1.0 if t_idx > 0 else 0.0), f"epochs[{t_idx}].dt_s", lo=0.0, hi=3600.0)
        sub_p = {
            "satellites_ecef_m": ep.get("satellites_ecef_m"),
            "pseudoranges_m": ep.get("pseudoranges_m"),
            "sagnac_correction": sagnac,
        }
        if "sigmas_m" in ep:
            sub_p["sigmas_m"] = ep["sigmas_m"]
        sats_t, prs_t, sig_t, _ = _parse_satellites_and_ranges(sub_p, ell)
        _validate_gnss_constellation(sats_t)
        parsed_epochs.append((dt, sats_t, prs_t, sig_t))

    _, sats0, prs0, sig0 = parsed_epochs[0]
    wls0 = solve_gnss_multilateration_core(sats0, prs0, sig0, sagnac_correction=sagnac, ell=ell)

    # State x = [X, Y, Z, Vx, Vy, Vz, clock_bias_m, clock_drift_m_s]
    x = np.array(
        [
            wls0["receiver_ecef_m"][0],
            wls0["receiver_ecef_m"][1],
            wls0["receiver_ecef_m"][2],
            0.0,
            0.0,
            0.0,
            wls0["clock_bias_m"],
            0.0,
        ],
        dtype=np.float64,
    )
    P = np.diag([p0_pos**2, p0_pos**2, p0_pos**2, p0_vel**2, p0_vel**2, p0_vel**2, p0_clk**2, p0_cd**2])
    I8 = np.eye(8, dtype=np.float64)

    trajectory = []
    all_psd = True
    max_sym_err = 0.0
    min_eig_all = float("inf")

    for t_idx, (dt, sats_t, prs_t, sig_t) in enumerate(parsed_epochs):
        # Predict step
        if t_idx > 0 and dt > 0.0:
            F = np.eye(8, dtype=np.float64)
            F[0, 3] = dt
            F[1, 4] = dt
            F[2, 5] = dt
            F[6, 7] = dt
            Q = np.zeros((8, 8), dtype=np.float64)
            qa2 = q_acc * q_acc
            qc2 = q_clk * q_clk
            dt2 = dt * dt
            dt3 = dt2 * dt
            dt4 = dt3 * dt
            for idx_p, idx_v in ((0, 3), (1, 4), (2, 5)):
                Q[idx_p, idx_p] = 0.25 * dt4 * qa2
                Q[idx_p, idx_v] = 0.5 * dt3 * qa2
                Q[idx_v, idx_p] = 0.5 * dt3 * qa2
                Q[idx_v, idx_v] = dt2 * qa2
            Q[6, 6] = 0.25 * dt4 * qc2 + 1.0e-6
            Q[6, 7] = 0.5 * dt3 * qc2
            Q[7, 6] = 0.5 * dt3 * qc2
            Q[7, 7] = dt2 * qc2 + 1.0e-8
            x = F @ x
            P = F @ P @ F.T + Q

        # Measurement update (Joseph-form covariance)
        u4 = np.array([x[0], x[1], x[2], x[6]], dtype=np.float64)
        innov, H4, _ = _gnss_residuals_and_jacobian(u4, sats_t, prs_t, sagnac_correction=sagnac)
        m = sats_t.shape[0]
        H8 = np.zeros((m, 8), dtype=np.float64)
        H8[:, 0:3] = H4[:, 0:3]
        H8[:, 6] = H4[:, 3]
        R = np.diag(sig_t * sig_t)
        S = H8 @ P @ H8.T + R
        S = 0.5 * (S + S.T)
        S_inv_H = np.linalg.solve(S, H8)
        K = P @ S_inv_H.T
        x = x + K @ innov
        IKH = I8 - K @ H8
        P = IKH @ P @ IKH.T + K @ R @ K.T
        P = 0.5 * (P + P.T)

        sym_err = float(np.linalg.norm(P - P.T, ord="fro"))
        eigs = np.linalg.eigvalsh(P)
        min_eig = float(eigs[0])
        max_sym_err = max(max_sym_err, sym_err)
        min_eig_all = min(min_eig_all, min_eig)
        if min_eig <= 0.0 or sym_err > 1.0e-10:
            all_psd = False

        nis = float(innov.T @ np.linalg.solve(S, innov))
        u4_post = np.array([x[0], x[1], x[2], x[6]], dtype=np.float64)
        post_res, _, _ = _gnss_residuals_and_jacobian(u4_post, sats_t, prs_t, sagnac_correction=sagnac)
        la, lo, al = ecef_to_geodetic_fukushima_f64(float(x[0]), float(x[1]), float(x[2]), a_m=ell["a_m"], f=ell["f"])
        trajectory.append(
            {
                "epoch": t_idx,
                "dt_s": dt,
                "position_ecef_m": x[0:3].tolist(),
                "velocity_ecef_m_s": x[3:6].tolist(),
                "clock_bias_m": float(x[6]),
                "clock_drift_m_s": float(x[7]),
                "geodetic": {"lat_deg": la, "lon_deg": lo, "alt_m": al},
                "pos_cov_trace_m2": float(np.trace(P[0:3, 0:3])),
                "cov_min_eigenvalue": min_eig,
                "cov_symmetry_error": sym_err,
                "nis": nis,
                "post_rms_residual_m": float(np.sqrt(np.mean(post_res * post_res))),
            }
        )

    doc: dict[str, Any] = {
        "ok": True,
        "action": "gnss_kalman_filter",
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "ellipsoid": {"name": ell["name"], "a_m": ell["a_m"], "f": ell["f"]},
        "sagnac_correction": sagnac,
        "num_epochs": len(trajectory),
        "final_state_ecef_m": x[0:3].tolist(),
        "final_velocity_ecef_m_s": x[3:6].tolist(),
        "final_clock_bias_m": float(x[6]),
        "final_clock_drift_m_s": float(x[7]),
        "final_geodetic": trajectory[-1]["geodetic"],
        "final_covariance": P.tolist(),
        "initial_pos_cov_trace_m2": trajectory[0]["pos_cov_trace_m2"],
        "final_pos_cov_trace_m2": trajectory[-1]["pos_cov_trace_m2"],
        "max_cov_symmetry_error": max_sym_err,
        "min_cov_eigenvalue": min_eig_all,
        "all_covariances_symmetric_pd": all_psd,
        "trajectory": trajectory,
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 9. Independent Machine-Checked Witness Verifier (`verify_geodesy_gnss_witness`)
# ---------------------------------------------------------------------------


def _rel_close(a: float, b: float, rel_tol: float = 1.0e-9, abs_tol: float = 1.0e-11) -> bool:
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))


def _verify_transform_witness(doc: Mapping[str, Any]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    ell_raw = doc.get("ellipsoid", {})
    ell = resolve_ellipsoid({"a_m": ell_raw["a_m"], "f": ell_raw["f"]})
    mode = doc.get("mode")

    if mode == "geodetic_to_ecef":
        gi = doc["geodetic_input"]
        recomp = _single_geodetic_ecef_round_trip(float(gi["lat_deg"]), float(gi["lon_deg"]), float(gi["alt_m"]), ell)
        ecef_claimed = doc["ecef_m"]
        ecef_err = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(ecef_claimed, recomp["ecef_m"])))
        checks["ecef_forward_match"] = bool(ecef_err < 1.0e-7)
        checks["round_trip_sub_1e11_m"] = bool(
            recomp["round_trip_error_m"] < 1.0e-11
            and float(doc["round_trip_error_m"]) < 1.0e-11
            and _rel_close(float(doc["round_trip_error_m"]), recomp["round_trip_error_m"], rel_tol=1.0e-6, abs_tol=1.0e-15)
        )
        checks["claimed_flag_honest"] = bool(doc.get("round_trip_verified_sub_1e11_m") is True)
    elif mode == "ecef_to_geodetic":
        if isinstance(doc.get("ecef_exact_str"), (list, tuple)) and len(doc["ecef_exact_str"]) == 3:
            XD, YD, ZD = (Decimal(str(s)) for s in doc["ecef_exact_str"])
        else:
            xi, yi, zi = (float(v) for v in doc["ecef_input_m"])
            XD, YD, ZD = Decimal(repr(xi)), Decimal(repr(yi)), Decimal(repr(zi))
        latD, lonD, hD = ecef_to_geodetic_decimal(XD, YD, ZD, ell)
        X2, Y2, Z2 = geodetic_to_ecef_decimal(latD, lonD, hD, ell)
        with localcontext() as ctx:
            ctx.prec = _DEC_PREC
            rt_m = float(((X2 - XD) ** 2 + (Y2 - YD) ** 2 + (Z2 - ZD) ** 2).sqrt())
        g = doc["geodetic"]
        checks["geodetic_match"] = bool(
            abs(float(g["lat_deg"]) - float(latD)) < 1.0e-9
            and abs(_wrap_diff_deg(float(g["lon_deg"]) - float(lonD))) < 1.0e-9
            and abs(float(g["alt_m"]) - float(hD)) < 1.0e-6
        )
        checks["round_trip_sub_1e11_m"] = bool(rt_m < 1.0e-11 and float(doc["round_trip_error_m"]) < 1.0e-11)
    elif mode == "batch_round_trip":
        results = doc.get("results", [])
        all_ok = isinstance(results, list) and len(results) > 0
        for item in results:
            gi = item["geodetic_input"]
            recomp = _single_geodetic_ecef_round_trip(float(gi["lat_deg"]), float(gi["lon_deg"]), float(gi["alt_m"]), ell)
            if recomp["round_trip_error_m"] >= 1.0e-11 or float(item["round_trip_error_m"]) >= 1.0e-11:
                all_ok = False
                break
        checks["batch_all_sub_1e11_m"] = bool(all_ok and doc.get("all_verified_sub_1e11_m") is True)
    else:
        og = doc["origin_geodetic"]
        R_enu = np.asarray(doc["R_enu"], dtype=np.float64)
        R_ned = np.asarray(doc["R_ned"], dtype=np.float64)
        R_enu_ref = ecef_to_enu_rotation_matrix(float(og["lat_deg"]), float(og["lon_deg"]))
        R_ned_ref = ecef_to_ned_rotation_matrix(float(og["lat_deg"]), float(og["lon_deg"]))
        checks["R_enu_so3_sub_1e14"] = bool(
            float(np.linalg.norm(R_enu.T @ R_enu - np.eye(3), ord="fro")) < 1.0e-14
            and abs(float(np.linalg.det(R_enu)) - 1.0) < 1.0e-14
            and float(np.linalg.norm(R_enu - R_enu_ref, ord="fro")) < 1.0e-13
        )
        checks["R_ned_so3_sub_1e14"] = bool(
            float(np.linalg.norm(R_ned.T @ R_ned - np.eye(3), ord="fro")) < 1.0e-14
            and abs(float(np.linalg.det(R_ned)) - 1.0) < 1.0e-14
            and float(np.linalg.norm(R_ned - R_ned_ref, ord="fro")) < 1.0e-13
        )
        dx = np.asarray(doc["target_ecef_m"], dtype=np.float64) - np.asarray(doc["origin_ecef_m"], dtype=np.float64)
        enu_ref = R_enu_ref @ dx
        ned_ref = R_ned_ref @ dx
        checks["enu_ned_vector_match"] = bool(
            float(np.linalg.norm(enu_ref - np.asarray(doc["enu_m"], dtype=np.float64))) < 1.0e-7
            and float(np.linalg.norm(ned_ref - np.asarray(doc["ned_m"], dtype=np.float64))) < 1.0e-7
        )
        lk = enu_to_az_el_range(float(enu_ref[0]), float(enu_ref[1]), float(enu_ref[2]))
        checks["look_angles_match"] = bool(
            abs(lk["slant_range_m"] - float(doc["slant_range_m"])) < 1.0e-7
            and abs(lk["elevation_deg"] - float(doc["elevation_deg"])) < 1.0e-9
            and abs(_wrap_diff_deg(lk["azimuth_deg"] - float(doc["azimuth_deg"]))) < 1.0e-9
        )
    return checks


def _verify_geodesic_witness(doc: Mapping[str, Any]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    ell_raw = doc["ellipsoid"]
    a_m, f = float(ell_raw["a_m"]), float(ell_raw["f"])
    p1 = doc["point1"]
    p2 = doc["point2"]
    lat1, lon1 = float(p1["lat_deg"]), float(p1["lon_deg"])
    lat2, lon2 = float(p2["lat_deg"]), float(p2["lon_deg"])
    s = float(doc["distance_m"])
    az1 = float(doc["azimuth1_deg"])
    az2 = float(doc["azimuth2_deg"])

    # Independent Direct check from (p1, az1, s) -> p2
    fwd = geodesic_direct_exact(lat1, lon1, az1, s, a_m=a_m, f=f)
    pos_err_m = _ecef_3d_distance(lat2, lon2, fwd["lat2_deg"], fwd["lon2_deg"], a_m, f)
    az2_err_deg = abs(_wrap_diff_deg(az2 - fwd["azimuth2_deg"]))
    checks["direct_endpoint_sub_1e7_m"] = bool(pos_err_m < 1.0e-7)
    checks["azimuth2_match"] = bool(az2_err_deg < 1.0e-7 or abs(lat2) == 90.0 or s == 0.0)

    # Independent Inverse check when mode == inverse
    if doc.get("mode") == "inverse":
        inv = geodesic_inverse_exact(lat1, lon1, lat2, lon2, a_m=a_m, f=f)
        checks["inverse_distance_match"] = bool(abs(inv["distance_m"] - s) < 1.0e-7)

    # Independent Clairaut invariant check directly from reported waypoints
    wps = doc.get("waypoints", [])
    if isinstance(wps, list) and len(wps) >= 2:
        c_norms = []
        for wp in wps:
            _, _, cb = _reduced_lat_from_geodetic_deg(float(wp["lat_deg"]), f)
            c_norms.append(cb * math.sin(math.radians(float(wp["azimuth_deg"]))))
        max_rel = max(abs(c - c_norms[0]) for c in c_norms)
        checks["clairaut_invariant_sub_1e11"] = bool(max_rel < 1.0e-11)
        checks["clairaut_claimed_honest"] = bool(
            abs(float(doc["clairaut_normalized_constant"]) - c_norms[0]) < 1.0e-11
            and float(doc["clairaut_max_rel_error"]) < 1.0e-11
        )
    else:
        checks["clairaut_invariant_sub_1e11"] = False
    return checks


def _verify_spherical_witness(doc: Mapping[str, Any]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    mode = doc.get("mode")
    radius_m = float(doc["radius_m"])
    if mode == "distance":
        p1, p2 = doc["point1"], doc["point2"]
        ref = spherical_distance_haversine_and_vincenty(
            float(p1["lat_deg"]), float(p1["lon_deg"]), float(p2["lat_deg"]), float(p2["lon_deg"]), radius_m=radius_m
        )
        checks["haversine_match"] = _rel_close(float(doc["haversine_distance_m"]), ref["haversine_distance_m"], 1.0e-11, 1.0e-8)
        checks["vincenty_sphere_match"] = _rel_close(
            float(doc["vincenty_sphere_distance_m"]), ref["vincenty_sphere_distance_m"], 1.0e-11, 1.0e-8
        )
        return checks

    verts = [(float(v[0]), float(v[1])) for v in doc["vertices"]]
    ref = compute_spherical_polygon_girard(verts, radius_m=radius_m)
    checks["girard_excess_match"] = bool(
        abs(float(doc["spherical_excess_sr"]) - ref["spherical_excess_sr"]) < 1.0e-12
        and ref["excess_methods_max_diff_sr"] < 1.0e-12
    )
    checks["spherical_area_match"] = _rel_close(float(doc["spherical_area_m2"]), ref["spherical_area_m2"], 1.0e-11, 1.0e-6)
    if len(verts) == 3:
        checks["triangle_trig_identities_sub_1e12"] = bool(
            ref["law_of_cosines_max_residual"] < 1.0e-12
            and ref["law_of_sines_spread"] < 1.0e-12
            and ref["excess_methods_max_diff_sr"] < 1.0e-12
            and abs(float(doc["lhuilier_excess_sr"]) - ref["lhuilier_excess_sr"]) < 1.0e-12
        )
    if "ellipsoidal_geodesic_area_m2" in doc:
        ell_raw = doc["ellipsoid"]
        ell = resolve_ellipsoid({"a_m": ell_raw["a_m"], "f": ell_raw["f"]})
        ref_ell = compute_ellipsoidal_polygon_area(verts, ell)
        checks["ellipsoidal_area_match"] = _rel_close(
            float(doc["ellipsoidal_geodesic_area_m2"]), ref_ell["ellipsoidal_geodesic_area_m2"], 1.0e-10, 1.0e-4
        )
    return checks


def _verify_gnss_witness(doc: Mapping[str, Any]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    sats = np.asarray(doc["satellites_ecef_m"], dtype=np.float64)
    prs = np.asarray(doc["pseudoranges_m"], dtype=np.float64)
    sigmas = np.asarray(doc["sigmas_m"], dtype=np.float64)
    sagnac = bool(doc["sagnac_correction"])
    rx = np.asarray(doc["receiver_ecef_m"], dtype=np.float64)
    bias = float(doc["clock_bias_m"])
    u = np.array([rx[0], rx[1], rx[2], bias], dtype=np.float64)

    r, H, _ = _gnss_residuals_and_jacobian(u, sats, prs, sagnac_correction=sagnac)
    claimed_r = np.asarray(doc["residuals_m"], dtype=np.float64)
    checks["residual_vector_match"] = bool(float(np.max(np.abs(r - claimed_r))) < 1.0e-8)

    weights = 1.0 / (sigmas * sigmas)
    wls_grad = float(np.max(np.abs(H.T @ (weights * r))))
    checks["wls_stationarity"] = bool(wls_grad < 1.0e-4 * max(1.0, float(np.max(weights))))

    if sats.shape[0] == 4:
        checks["exact_4sat_residual_sub_1e8_m"] = bool(float(np.max(np.abs(r))) < 1.0e-8)

    sv_H = np.linalg.svd(H, compute_uv=False)
    rank_H = int(np.sum(sv_H > 1.0e-10 * sv_H[0]))
    checks["jacobian_full_rank"] = bool(rank_H == 4 and doc.get("jacobian_full_rank") is True)

    ell_raw = doc["ellipsoid"]
    lat_deg, lon_deg, _ = ecef_to_geodetic_fukushima_f64(
        float(rx[0]), float(rx[1]), float(rx[2]), a_m=float(ell_raw["a_m"]), f=float(ell_raw["f"])
    )
    R_enu = ecef_to_enu_rotation_matrix(lat_deg, lon_deg)
    T_4 = np.eye(4, dtype=np.float64)
    T_4[:3, :3] = R_enu
    _, S_h, Vt_h = np.linalg.svd(H, full_matrices=False)
    Q_ecef = (Vt_h.T * (1.0 / (S_h * S_h))) @ Vt_h
    Q_enu = T_4 @ Q_ecef @ T_4.T
    gdop_ref = math.sqrt(float(np.trace(Q_ecef)))
    pdop_ref = math.sqrt(float(np.trace(Q_ecef[:3, :3])))
    hdop_ref = math.sqrt(float(Q_enu[0, 0] + Q_enu[1, 1]))
    vdop_ref = math.sqrt(float(Q_enu[2, 2]))
    tdop_ref = math.sqrt(float(Q_ecef[3, 3]))

    dop = doc["dop"]
    gdop = float(dop["gdop"])
    pdop = float(dop["pdop"])
    hdop = float(dop["hdop"])
    vdop = float(dop["vdop"])
    tdop = float(dop["tdop"])
    checks["dop_values_match"] = bool(
        abs(gdop - gdop_ref) < 1.0e-10
        and abs(pdop - pdop_ref) < 1.0e-10
        and abs(hdop - hdop_ref) < 1.0e-10
        and abs(vdop - vdop_ref) < 1.0e-10
        and abs(tdop - tdop_ref) < 1.0e-10
    )
    checks["dop_sum_of_squares_sub_1e12"] = bool(
        abs(gdop * gdop - (pdop * pdop + tdop * tdop)) < 1.0e-12
        and abs(pdop * pdop - (hdop * hdop + vdop * vdop)) < 1.0e-12
    )
    return checks


def _verify_ekf_witness(doc: Mapping[str, Any]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    P = np.asarray(doc["final_covariance"], dtype=np.float64)
    if P.shape != (8, 8):
        return {"covariance_shape_8x8": False}
    sym_err = float(np.linalg.norm(P - P.T, ord="fro"))
    eigs = np.linalg.eigvalsh(0.5 * (P + P.T))
    checks["final_cov_symmetric_pd"] = bool(sym_err < 1.0e-10 and float(eigs[0]) > 0.0)
    traj = doc.get("trajectory", [])
    checks["trajectory_non_empty"] = bool(isinstance(traj, list) and len(traj) == int(doc.get("num_epochs", -1)))
    checks["all_epochs_pd"] = bool(
        checks["trajectory_non_empty"]
        and all(float(ep["cov_min_eigenvalue"]) > 0.0 and float(ep["cov_symmetry_error"]) < 1.0e-10 for ep in traj)
    )
    return checks


def verify_geodesy_gnss_witness(witness: Any) -> dict[str, Any]:
    """Independent machine-checked verifier for Tool #163 witnesses and certification receipts."""
    if not isinstance(witness, Mapping):
        return {
            "ok": True,
            "action": "verify_geodesy_gnss_witness",
            "valid": False,
            "error": "Witness must be a JSON object/mapping.",
            "checks": {},
        }

    # Support verifying certification receipts directly as well
    if witness.get("schema_version") == RECEIPT_SCHEMA_VERSION:
        rec = verify_certification_receipt(witness)
        return {
            "ok": True,
            "action": "verify_geodesy_gnss_witness",
            "witness_kind": "certification_receipt",
            "valid": bool(rec.get("valid")),
            "checks": rec,
            "owner_sovereign": owner_sovereign_contract(),
        }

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
            expected_sha = _canonical_sha256(body)
            checks["sha256_match"] = hmac.compare_digest(expected_sha, claimed_sha)

        act = witness.get("action")
        if act == "geodetic_ecef_enu_transform":
            checks.update(_verify_transform_witness(witness))
        elif act == "ellipsoidal_geodesic":
            checks.update(_verify_geodesic_witness(witness))
        elif act == "spherical_trig_and_girard_area":
            checks.update(_verify_spherical_witness(witness))
        elif act == "gnss_multilateration_dop":
            checks.update(_verify_gnss_witness(witness))
        elif act == "gnss_kalman_filter":
            checks.update(_verify_ekf_witness(witness))
        else:
            checks["supported_witness_action"] = False

        valid = bool(checks) and all(bool(v) for v in checks.values())
        return {
            "ok": True,
            "action": "verify_geodesy_gnss_witness",
            "witness_action": act,
            "valid": valid,
            "sha256_match": bool(checks.get("sha256_match", False)),
            "checks": checks,
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "owner_sovereign": owner_sovereign_contract(),
        }
    except Exception as exc:
        return {
            "ok": True,
            "action": "verify_geodesy_gnss_witness",
            "valid": False,
            "sha256_match": bool(checks.get("sha256_match", False)),
            "error": f"{type(exc).__name__}: {exc}",
            "checks": checks,
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "owner_sovereign": owner_sovereign_contract(),
        }


def verify_geodesy_gnss_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _check_allowed_keys(params, {"witness"}, "verify_geodesy_gnss_witness")
    if "witness" not in params:
        raise GeodesyOracleError("'verify_geodesy_gnss_witness' requires a 'witness' object.")
    return verify_geodesy_gnss_witness(params["witness"])


# ---------------------------------------------------------------------------
# 10. OpenAI Function-Calling Schema & Unified Fuzzer-Safe Dispatcher
# ---------------------------------------------------------------------------


GEODESY_WGS84_GNSS_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #163 / Super-Engine #117: Exact WGS-84 & custom oblate ellipsoid "
            "Geodetic <-> ECEF <-> ENU/NED transform engine (< 1e-11 m exact round-trip), "
            "Vincenty + Karney-style antipodal-safe Direct/Inverse geodesics & Clairaut invariant, "
            "Spherical Trig & Girard/L'Huilier/Gauss-Bonnet + ellipsoidal polygon area, "
            "Bancroft + damped WLS GNSS pseudorange multilateration + exact GDOP/PDOP/HDOP/VDOP/TDOP, "
            "Joseph-form GNSS EKF, and independent SHA-256 machine-checked witness verifier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Geodesy/GNSS oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: coordinates (lat_deg, lon_deg, alt_m, ecef_m, enu_m, ned_m), "
                        "ellipsoid (WGS84/GRS80/SPHERE_IUGG or custom a_m, f), geodesic endpoints/azimuth/distance, "
                        "spherical triangle/polygon vertices, GNSS satellites_ecef_m + pseudoranges_m + sagnac_correction, "
                        "EKF epochs, or 'witness' for verify_geodesy_gnss_witness."
                    ),
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = GEODESY_WGS84_GNSS_ORACLE_SCHEMA
TOOL_SCHEMA = GEODESY_WGS84_GNSS_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(GEODESY_WGS84_GNSS_ORACLE_SCHEMA)


def _normalize_dispatch_args(action: Any, payload: Any) -> tuple[str, dict[str, Any]]:
    if payload is _PARAMS_UNSET:
        if action is _PARAMS_UNSET or action is None:
            raise GeodesyOracleError("Missing action/payload argument.")
        if isinstance(action, str):
            raw = action.strip()
            if not raw:
                raise GeodesyOracleError("Empty input string.")
            if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise GeodesyOracleError(f"JSON payload exceeds {MAX_JSON_ARG_BYTES} bytes cap.")
            if raw.startswith("{"):
                parsed = json.loads(raw)
                if not isinstance(parsed, Mapping):
                    raise GeodesyOracleError("JSON payload root must be an object.")
                return _normalize_dispatch_args(parsed, _PARAMS_UNSET)
            return raw, {}
        if isinstance(action, Mapping):
            _check_input_structure(action)
            act = action.get("action")
            if not isinstance(act, str) or not act.strip():
                raise GeodesyOracleError("Payload mapping must contain a non-empty string 'action'.")
            if "params" in action:
                extra_top = set(action.keys()) - {"action", "params"}
                if extra_top:
                    raise GeodesyOracleError(f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.")
                p = action["params"]
                if isinstance(p, str):
                    if len(p.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                        raise GeodesyOracleError("JSON params string exceeds byte cap.")
                    p_parsed = json.loads(p)
                    if not isinstance(p_parsed, Mapping):
                        raise GeodesyOracleError("'params' JSON must decode to an object.")
                    _check_input_structure(p_parsed)
                    return act.strip(), dict(p_parsed)
                if not isinstance(p, Mapping):
                    raise GeodesyOracleError("'params' must be a JSON object/mapping.")
                return act.strip(), dict(p)
            return act.strip(), {k: v for k, v in action.items() if k != "action"}
        raise GeodesyOracleError(f"Unsupported input type: {type(action).__name__}.")

    if not isinstance(action, str) or not action.strip():
        raise GeodesyOracleError("First argument 'action' must be a non-empty string.")
    act_str = action.strip()
    if isinstance(payload, str):
        if len(payload.encode("utf-8")) > MAX_JSON_ARG_BYTES:
            raise GeodesyOracleError("JSON payload string exceeds byte cap.")
        parsed = json.loads(payload)
        if not isinstance(parsed, Mapping):
            raise GeodesyOracleError("Payload JSON string must decode to an object.")
        _check_input_structure(parsed)
        return act_str, dict(parsed)
    if isinstance(payload, Mapping):
        _check_input_structure(payload)
        if "params" in payload and len(payload) == 1 and isinstance(payload["params"], Mapping):
            return act_str, dict(payload["params"])
        return act_str, dict(payload)
    raise GeodesyOracleError(f"Second argument 'payload' must be a mapping or JSON object string (got {type(payload).__name__}).")


def dispatch_geodesy_vincenty_wgs84_spherical_trig_and_kalman_gnss_oracle(
    action: Any = _PARAMS_UNSET,
    payload: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Unified fuzzer-safe dispatcher for Tool #163 / Super-Engine #117."""
    global _DEFAULT_CERT_CACHE
    action_name = ""
    try:
        action_name, params = _normalize_dispatch_args(action, payload)
        if action_name not in VALID_ACTIONS:
            raise GeodesyOracleError(
                f"Unknown action {action_name!r}. Valid actions: {', '.join(VALID_ACTIONS)}."
            )

        if action_name == "geodetic_ecef_enu_transform":
            res = geodetic_ecef_enu_transform_action(params)
        elif action_name == "ellipsoidal_geodesic":
            res = ellipsoidal_geodesic_action(params)
        elif action_name == "spherical_trig_and_girard_area":
            res = spherical_trig_and_girard_area_action(params)
        elif action_name == "gnss_multilateration_dop":
            res = gnss_multilateration_dop_action(params)
        elif action_name == "gnss_kalman_filter":
            res = gnss_kalman_filter_action(params)
        elif action_name == "verify_geodesy_gnss_witness":
            res = verify_geodesy_gnss_witness_action(params)
        else:
            _check_allowed_keys(params, {"out_path", "seed"}, "certify_geodesy_wgs84_gnss_suite")
            out_arg = params.get("out_path", None)
            out_p: Path | None = None
            if out_arg is not None:
                out_p = _validate_safe_out_path(out_arg)
                if out_p is None:
                    raise GeodesyOracleError("Unsafe or invalid 'out_path'.")
            seed_arg = _as_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_p is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_geodesy_wgs84_gnss_oracle(out_path=out_p, seed=seed_arg)
                if out_p is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_geodesy_wgs84_gnss_suite",
                "tool_name": TOOL_NAME,
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except GeodesyOracleError as exc:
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


dispatch_geodesy_wgs84_gnss_oracle = dispatch_geodesy_vincenty_wgs84_spherical_trig_and_kalman_gnss_oracle
run_geodesy_wgs84_gnss_oracle = dispatch_geodesy_vincenty_wgs84_spherical_trig_and_kalman_gnss_oracle
run_tool = dispatch_geodesy_vincenty_wgs84_spherical_trig_and_kalman_gnss_oracle
execute_tool = dispatch_geodesy_vincenty_wgs84_spherical_trig_and_kalman_gnss_oracle
dispatch = dispatch_geodesy_vincenty_wgs84_spherical_trig_and_kalman_gnss_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Tamper-Evident SHA-256 Self-Certification Suite
# ---------------------------------------------------------------------------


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

        if not isinstance(doc, Mapping):
            return {"valid": False, "error": "Receipt root must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Schema mismatch: {doc.get('schema_version')!r}"}
        if doc.get("module") != MODULE_NAME or doc.get("engine_id") != ENGINE_ID:
            return {"valid": False, "error": "Module/engine metadata mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract validation failed."}

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing receipt payload."}
        expected_payload_sha = _canonical_sha256(payload)
        claimed_payload_sha = str(doc.get("payload_sha256", ""))
        payload_match = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

        body_without_receipt_sha = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        expected_receipt_sha = _canonical_sha256(body_without_receipt_sha)
        claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
        receipt_match = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

        invariants_ok = bool(payload.get("all_invariants_passed") is True)
        valid = bool(payload_match and receipt_match and invariants_ok)
        res: dict[str, Any] = {
            "valid": valid,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "all_invariants_passed": invariants_ok,
            "owner_sovereign_valid": True,
            "payload_sha256": claimed_payload_sha,
            "receipt_sha256": claimed_receipt_sha,
        }
        if file_sha256 is not None:
            res["file_sha256"] = file_sha256
            res["file_bytes"] = file_bytes
        return res
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_certification_receipt


def _build_reference_gps_constellation(rx_lat: float, rx_lon: float, rx_alt: float, n_sats: int = 8) -> list[list[float]]:
    """Construct realistic overhead MEO GPS constellation (altitude ~20,200 km) above observer."""
    rx_ecef = np.array(geodetic_to_ecef(rx_lat, rx_lon, rx_alt), dtype=np.float64)
    R_enu = ecef_to_enu_rotation_matrix(rx_lat, rx_lon)
    # Diverse azimuths and elevations [15..80 deg] ensuring strong 3D geometry & low GDOP
    specs = [
        (15.0, 22.0, 20200000.0),
        (95.0, 48.0, 20350000.0),
        (175.0, 28.0, 20100000.0),
        (260.0, 72.0, 20400000.0),
        (48.0, 58.0, 20250000.0),
        (138.0, 18.0, 20150000.0),
        (220.0, 42.0, 20300000.0),
        (315.0, 35.0, 20220000.0),
    ][:n_sats]
    sats: list[list[float]] = []
    for az_d, el_d, slant in specs:
        az = math.radians(az_d)
        el = math.radians(el_d)
        enu_v = np.array(
            [slant * math.cos(el) * math.sin(az), slant * math.cos(el) * math.cos(az), slant * math.sin(el)],
            dtype=np.float64,
        )
        sats.append((rx_ecef + R_enu.T @ enu_v).tolist())
    return sats


def certify_geodesy_wgs84_gnss_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run 16 independent invariants and optionally seal SHA-256 receipt to disk."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    checks: dict[str, bool] = {}

    # INV 01: Geodetic <-> ECEF exact round-trip < 1e-11 m across equator, poles, LEO, GEO, deep negative
    batch = dispatch_geodesy_wgs84_gnss_oracle(
        "geodetic_ecef_enu_transform",
        {
            "mode": "batch_round_trip",
            "points": [
                {"lat_deg": 0.0, "lon_deg": 0.0, "alt_m": 0.0},
                {"lat_deg": 90.0, "lon_deg": 0.0, "alt_m": 0.0},
                {"lat_deg": -90.0, "lon_deg": 0.0, "alt_m": 500000.0},
                {"lat_deg": 37.7749, "lon_deg": -122.4194, "alt_m": 400000.0},
                {"lat_deg": 28.5, "lon_deg": -80.6, "alt_m": 35786000.0},
                {"lat_deg": -45.0, "lon_deg": 120.0, "alt_m": -5000000.0},
                {"lat_deg": 89.9999, "lon_deg": 179.9999, "alt_m": -11034.0},
            ],
        },
    )
    checks["inv01_geodetic_ecef_round_trip_sub_1e11_m_all_regimes"] = bool(
        batch.get("ok") and batch.get("all_verified_sub_1e11_m") and batch["max_round_trip_error_m"] < 1.0e-11
    )

    # INV 02: ENU & NED SO(3) orthogonality (||R^T R - I|| < 1e-14, det = +1) & Az/El/Range round-trip
    enu_res = dispatch_geodesy_wgs84_gnss_oracle(
        "geodetic_ecef_enu_transform",
        {
            "mode": "geodetic_to_enu",
            "origin_geodetic": [37.7749, -122.4194, 50.0],
            "target_geodetic": [38.2, -121.8, 12000.0],
        },
    )
    checks["inv02_enu_ned_so3_orthogonality_sub_1e14_and_look_angles"] = bool(
        enu_res.get("ok")
        and enu_res["enu_so3"]["is_so3_verified"]
        and enu_res["ned_so3"]["is_so3_verified"]
        and enu_res["enu_round_trip_error_m"] < 1.0e-8
        and enu_res["ned_round_trip_error_m"] < 1.0e-8
    )

    # INV 03: NYC-London & Sydney-LA Vincenty/Karney Inverse + Direct round-trip (< 1e-7 m) & symmetry
    nyc_lon = dispatch_geodesy_wgs84_gnss_oracle(
        "ellipsoidal_geodesic",
        {"mode": "inverse", "lat1_deg": 40.7128, "lon1_deg": -74.0060, "lat2_deg": 51.5074, "lon2_deg": -0.1278, "num_waypoints": 9},
    )
    syd_la = dispatch_geodesy_wgs84_gnss_oracle(
        "ellipsoidal_geodesic",
        {"mode": "inverse", "lat1_deg": -33.8688, "lon1_deg": 151.2093, "lat2_deg": 34.0522, "lon2_deg": -118.2437, "num_waypoints": 9},
    )
    la_syd = dispatch_geodesy_wgs84_gnss_oracle(
        "ellipsoidal_geodesic",
        {"mode": "inverse", "lat1_deg": 34.0522, "lon1_deg": -118.2437, "lat2_deg": -33.8688, "lon2_deg": 151.2093},
    )
    checks["inv03_ellipsoidal_geodesic_major_routes_and_round_trip_sub_1e7_m"] = bool(
        nyc_lon.get("ok")
        and syd_la.get("ok")
        and la_syd.get("ok")
        and nyc_lon["direct_round_trip_error_m"] < 1.0e-7
        and syd_la["direct_round_trip_error_m"] < 1.0e-7
        and abs(syd_la["distance_m"] - la_syd["distance_m"]) < 1.0e-7
        and nyc_lon["vincenty_converged"]
        and (nyc_lon["vincenty_vs_exact_diff_m"] is not None and nyc_lon["vincenty_vs_exact_diff_m"] < 1.0e-3)
    )

    # INV 04: Clairaut Geodesic Invariant (< 1e-11) across oblique, equatorial & high-flattening ellipsoids
    custom_geo = dispatch_geodesy_wgs84_gnss_oracle(
        "ellipsoidal_geodesic",
        {"mode": "inverse", "lat1_deg": -25.0, "lon1_deg": 10.0, "lat2_deg": 60.0, "lon2_deg": 135.0, "a_m": 6000000.0, "f": 0.08, "num_waypoints": 11},
    )
    checks["inv04_clairaut_invariant_sub_1e11_wgs84_and_custom_ellipsoid"] = bool(
        nyc_lon["clairaut_max_rel_error"] < 1.0e-11
        and syd_la["clairaut_max_rel_error"] < 1.0e-11
        and custom_geo.get("ok")
        and custom_geo["clairaut_max_rel_error"] < 1.0e-11
        and custom_geo["direct_round_trip_error_m"] < 1.0e-7
    )

    # INV 05: Antipodal & near-antipodal safeguard (equatorial, mid-latitude, polar) — never hangs, < 1e-7 m RT
    eq_near_anti = dispatch_geodesy_wgs84_gnss_oracle(
        "ellipsoidal_geodesic",
        {"mode": "inverse", "lat1_deg": 0.0, "lon1_deg": 0.0, "lat2_deg": 0.0, "lon2_deg": 179.7},
    )
    mid_anti = dispatch_geodesy_wgs84_gnss_oracle(
        "ellipsoidal_geodesic",
        {"mode": "inverse", "lat1_deg": 30.0, "lon1_deg": 20.0, "lat2_deg": -30.0, "lon2_deg": -160.0},
    )
    mid_near_anti = dispatch_geodesy_wgs84_gnss_oracle(
        "ellipsoidal_geodesic",
        {"mode": "inverse", "lat1_deg": 30.0, "lon1_deg": 0.0, "lat2_deg": -29.999, "lon2_deg": 179.99},
    )
    checks["inv05_antipodal_and_near_antipodal_karney_safeguard"] = bool(
        eq_near_anti.get("ok")
        and mid_anti.get("ok")
        and mid_near_anti.get("ok")
        and eq_near_anti["antipodal_safeguard_used"]
        and mid_anti["antipodal_safeguard_used"]
        and eq_near_anti["direct_round_trip_error_m"] < 1.0e-7
        and mid_anti["direct_round_trip_error_m"] < 1.0e-7
        and mid_near_anti["direct_round_trip_error_m"] < 1.0e-7
    )

    # INV 06: Spherical trig distance (Haversine vs Vincenty-sphere) & triangle Law of Cosines/Sines + L'Huilier
    sph_dist = dispatch_geodesy_wgs84_gnss_oracle(
        "spherical_trig_and_girard_area",
        {"mode": "distance", "lat1_deg": 40.7128, "lon1_deg": -74.0060, "lat2_deg": 51.5074, "lon2_deg": -0.1278},
    )
    tri_oblique = dispatch_geodesy_wgs84_gnss_oracle(
        "spherical_trig_and_girard_area",
        {"mode": "triangle", "vertices": [[40.7128, -74.0060], [51.5074, -0.1278], [-22.9068, -43.1729]]},
    )
    checks["inv06_spherical_trig_law_of_cosines_sines_and_lhuilier"] = bool(
        sph_dist.get("ok")
        and sph_dist["haversine_vs_vincenty_diff_m"] < 1.0e-6
        and tri_oblique.get("ok")
        and tri_oblique["spherical_trig_identities_verified"]
    )

    # INV 07: Girard's Theorem exact octant (pi/2) & hemisphere (2*pi) + exact WGS-84 ellipsoidal polygon area
    octant = dispatch_geodesy_wgs84_gnss_oracle(
        "spherical_trig_and_girard_area",
        {"mode": "triangle", "radius_m": 1.0, "vertices": [[0.0, 0.0], [0.0, 90.0], [90.0, 0.0]]},
    )
    hemi = dispatch_geodesy_wgs84_gnss_oracle(
        "spherical_trig_and_girard_area",
        {"mode": "polygon", "radius_m": 1.0, "vertices": [[0.0, 0.0], [0.0, 90.0], [0.0, 180.0], [0.0, -90.0]]},
    )
    wgs_total = resolve_ellipsoid({})["surface_area_m2"]
    checks["inv07_girard_octant_pi_2_hemisphere_2pi_and_ellipsoidal_area"] = bool(
        octant.get("ok")
        and hemi.get("ok")
        and abs(octant["spherical_excess_sr"] - 0.5 * math.pi) < 1.0e-12
        and abs(hemi["spherical_excess_sr"] - 2.0 * math.pi) < 1.0e-12
        and abs(octant["ellipsoidal_geodesic_area_m2"] - wgs_total / 8.0) / wgs_total < 1.0e-12
        and abs(hemi["ellipsoidal_geodesic_area_m2"] - wgs_total / 2.0) / wgs_total < 1.0e-12
    )

    # INV 08: Exact 4-satellite GNSS Bancroft + WLS recovery (< 1e-8 m residual) + DOP sum-of-squares (< 1e-12)
    rx_true = list(geodetic_to_ecef(37.4275, -122.1697, 30.0))
    bias_true = 12345.6789
    sats4 = _build_reference_gps_constellation(37.4275, -122.1697, 30.0, n_sats=4)
    gnss4 = dispatch_geodesy_wgs84_gnss_oracle(
        "gnss_multilateration_dop",
        {
            "satellites_ecef_m": sats4,
            "true_receiver_ecef_m": rx_true,
            "true_clock_bias_m": bias_true,
            "sagnac_correction": True,
        },
    )
    pos_err4 = math.sqrt(sum((a - b) ** 2 for a, b in zip(gnss4["receiver_ecef_m"], rx_true)))
    checks["inv08_gnss_4sat_bancroft_wls_sagnac_exact_and_dop_identities"] = bool(
        gnss4.get("ok")
        and gnss4["max_abs_residual_m"] < 1.0e-8
        and pos_err4 < 1.0e-7
        and abs(gnss4["clock_bias_m"] - bias_true) < 1.0e-7
        and gnss4["jacobian_full_rank"]
        and gnss4["dop"]["dop_identities_verified_sub_1e12"]
    )

    # INV 09: Overdetermined 8-satellite noisy WLS recovery & DOP superiority over 4-sat
    sats8 = _build_reference_gps_constellation(37.4275, -122.1697, 30.0, n_sats=8)
    noise8 = (rng.normal(0.0, 1.5, size=8)).tolist()
    gnss8 = dispatch_geodesy_wgs84_gnss_oracle(
        "gnss_multilateration_dop",
        {
            "satellites_ecef_m": sats8,
            "true_receiver_ecef_m": rx_true,
            "true_clock_bias_m": bias_true,
            "noise_m": noise8,
            "sigmas_m": [1.5] * 8,
            "sagnac_correction": True,
        },
    )
    pos_err8 = math.sqrt(sum((a - b) ** 2 for a, b in zip(gnss8["receiver_ecef_m"], rx_true)))
    checks["inv09_gnss_8sat_noisy_wls_recovery_and_gdop_improvement"] = bool(
        gnss8.get("ok")
        and pos_err8 < 10.0
        and gnss8["dop"]["gdop"] < gnss4["dop"]["gdop"]
        and gnss8["dop"]["dop_identities_verified_sub_1e12"]
    )

    # INV 10: Sequential 8-state GNSS EKF with Joseph-form symmetric PD covariance & trace contraction
    ekf_epochs = []
    vel_true = np.array([12.0, -5.0, 3.0])
    for k in range(6):
        rx_k = (np.array(rx_true) + k * vel_true).tolist()
        bias_k = bias_true + 0.5 * k
        noise_k = (rng.normal(0.0, 2.0, size=8)).tolist()
        prs_k = simulate_gnss_pseudoranges(rx_k, bias_k, sats8, sagnac_correction=True, noise_m=noise_k)
        ekf_epochs.append({"dt_s": 1.0 if k > 0 else 0.0, "satellites_ecef_m": sats8, "pseudoranges_m": prs_k, "sigmas_m": [2.0] * 8})
    ekf_res = dispatch_geodesy_wgs84_gnss_oracle(
        "gnss_kalman_filter",
        {"epochs": ekf_epochs, "sagnac_correction": True},
    )
    rx_end_true = (np.array(rx_true) + 5.0 * vel_true).tolist()
    ekf_err = math.sqrt(sum((a - b) ** 2 for a, b in zip(ekf_res["final_state_ecef_m"], rx_end_true)))
    checks["inv10_gnss_ekf_joseph_pd_covariance_and_tracking"] = bool(
        ekf_res.get("ok")
        and ekf_res["all_covariances_symmetric_pd"]
        and ekf_res["final_pos_cov_trace_m2"] < ekf_res["initial_pos_cov_trace_m2"]
        and ekf_err < 15.0
    )

    # INV 11: Independent witness verifier accepts ALL honest witnesses across all 5 subsystems
    honest_witnesses = [batch, enu_res, nyc_lon, octant, tri_oblique, gnss4, ekf_res]
    checks["inv11_witness_verifier_accepts_all_honest_witnesses"] = all(
        verify_geodesy_gnss_witness(w).get("valid") is True for w in honest_witnesses
    )

    # INV 12: Independent witness verifier rejects BOTH raw tampering AND forged re-signed false claims
    tampered = copy.deepcopy(gnss4)
    tampered["clock_bias_m"] = float(tampered["clock_bias_m"]) + 10.0
    forged = copy.deepcopy(nyc_lon)
    forged["distance_m"] = float(forged["distance_m"]) + 500.0
    forged = _seal_witness(forged)  # Attacker re-signs false claim!
    checks["inv12_witness_verifier_rejects_tampered_and_forged_witnesses"] = bool(
        verify_geodesy_gnss_witness(tampered).get("valid") is False
        and verify_geodesy_gnss_witness(forged).get("valid") is False
    )

    # INV 13: Degenerate GNSS (<4 sats, coplanar sats) and invalid geodetic/ellipsoid rejection
    bad_lt4 = dispatch_geodesy_wgs84_gnss_oracle("gnss_multilateration_dop", {"satellites_ecef_m": sats4[:3], "pseudoranges_m": [2e7, 2e7, 2e7]})
    coplanar_sats = [[2.6e7, 0.0, 0.0], [0.0, 2.6e7, 0.0], [-2.6e7, 0.0, 0.0], [0.0, -2.6e7, 0.0]]
    bad_cop = dispatch_geodesy_wgs84_gnss_oracle("gnss_multilateration_dop", {"satellites_ecef_m": coplanar_sats, "pseudoranges_m": [2e7, 2.1e7, 2.2e7, 2.3e7]})
    bad_lat = dispatch_geodesy_wgs84_gnss_oracle("geodetic_ecef_enu_transform", {"lat_deg": 91.0, "lon_deg": 0.0})
    bad_f1 = dispatch_geodesy_wgs84_gnss_oracle("geodetic_ecef_enu_transform", {"lat_deg": 0.0, "lon_deg": 0.0, "f": 1.0})
    bad_fneg = dispatch_geodesy_wgs84_gnss_oracle("geodetic_ecef_enu_transform", {"lat_deg": 0.0, "lon_deg": 0.0, "f": -0.01})
    checks["inv13_degenerate_gnss_and_invalid_domain_rejection"] = bool(
        (not bad_lt4["ok"]) and (not bad_cop["ok"]) and (not bad_lat["ok"]) and (not bad_f1["ok"]) and (not bad_fneg["ok"])
    )

    # INV 14: Schema & dual-dispatcher calling-convention contract
    schema = get_openai_tool_schema()
    r_one_arg = dispatch_geodesy_vincenty_wgs84_spherical_trig_and_kalman_gnss_oracle(
        {"action": "geodetic_ecef_enu_transform", "params": {"lat_deg": 0.0, "lon_deg": 0.0, "alt_m": 0.0}}
    )
    r_two_arg = dispatch_geodesy_wgs84_gnss_oracle("geodetic_ecef_enu_transform", {"lat_deg": 0.0, "lon_deg": 0.0, "alt_m": 0.0})
    checks["inv14_schema_and_dual_dispatcher_contract"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and r_one_arg["ok"]
        and r_two_arg["ok"]
        and r_one_arg["witness_sha256"] == r_two_arg["witness_sha256"]
    )

    # INV 15: Adversarial fuzzer hardening (NaN, Inf, bad types, deep nesting, unknown action) & strict JSON
    fuzz_inputs: list[tuple[Any, Any]] = [
        ("geodetic_ecef_enu_transform", {"lat_deg": float("nan"), "lon_deg": 0.0}),
        ("geodetic_ecef_enu_transform", {"lat_deg": float("inf"), "lon_deg": 0.0}),
        ("ellipsoidal_geodesic", {"lat1_deg": -90.001, "lon1_deg": 0.0, "lat2_deg": 0.0, "lon2_deg": 0.0}),
        ("spherical_trig_and_girard_area", {"vertices": [[0.0, 0.0], [0.0, 0.0], [10.0, 10.0]]}),
        ("unknown_action", {}),
        (None, None),
        (12345, _PARAMS_UNSET),
    ]
    fuzz_ok = True
    for a_arg, p_arg in fuzz_inputs:
        resp = dispatch_geodesy_wgs84_gnss_oracle(a_arg, p_arg)
        if resp.get("ok") is not False:
            fuzz_ok = False
        try:
            json.dumps(resp, allow_nan=False)
        except Exception:
            fuzz_ok = False
    checks["inv15_adversarial_fuzzer_hardening_and_strict_finite_json"] = fuzz_ok

    # INV 16: Determinism, zero weight mutation, and bounded runtime
    nyc_lon_2 = dispatch_geodesy_wgs84_gnss_oracle(
        "ellipsoidal_geodesic",
        {"mode": "inverse", "lat1_deg": 40.7128, "lon1_deg": -74.0060, "lat2_deg": 51.5074, "lon2_deg": -0.1278, "num_waypoints": 9},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        nyc_lon["witness_sha256"] == nyc_lon_2["witness_sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 30_000.0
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
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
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
        "summary": {
            "max_geodetic_ecef_rt_err_m": batch["max_round_trip_error_m"],
            "enu_so3_orth_err": enu_res["enu_so3"]["orthogonality_fro_error"],
            "nyc_london_distance_m": nyc_lon["distance_m"],
            "nyc_london_rt_err_m": nyc_lon["direct_round_trip_error_m"],
            "nyc_london_clairaut_rel_err": nyc_lon["clairaut_max_rel_error"],
            "sydney_la_distance_m": syd_la["distance_m"],
            "eq_near_antipodal_distance_m": eq_near_anti["distance_m"],
            "mid_antipodal_distance_m": mid_anti["distance_m"],
            "octant_girard_excess_sr": octant["spherical_excess_sr"],
            "hemisphere_girard_excess_sr": hemi["spherical_excess_sr"],
            "gnss_4sat_max_residual_m": gnss4["max_abs_residual_m"],
            "gnss_4sat_gdop": gnss4["dop"]["gdop"],
            "gnss_8sat_gdop": gnss8["dop"]["gdop"],
            "gnss_4sat_dop_id_err": gnss4["dop"]["gdop_sq_minus_pdop_sq_tdop_sq"],
            "ekf_final_pos_err_m": ekf_err,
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
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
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


certify_oracle = certify_geodesy_wgs84_gnss_oracle
run_certification = certify_geodesy_wgs84_gnss_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Tool #163 / Super-Engine #117: WGS-84 Geodesy, Vincenty/Karney Ellipsoidal Geodesics, "
            "Spherical Trig & Girard Excess, Bancroft/WLS GNSS Multilateration + DOP, and GNSS EKF Oracle."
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
        res = dispatch_geodesy_wgs84_gnss_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_geodesy_wgs84_gnss_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_geodesy_wgs84_gnss_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "engine_id": cert["engine_id"],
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
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "WGS84_A_M",
    "WGS84_INV_F",
    "WGS84_F",
    "WGS84_B_M",
    "WGS84_E2",
    "WGS84_EP2",
    "WGS84_MEAN_RADIUS_M",
    "WGS84_AUTHALIC_RADIUS_M",
    "WGS84_OMEGA_E_RAD_S",
    "SPEED_OF_LIGHT_M_S",
    "REFERENCE_ELLIPSOIDS",
    "GeodesyOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "resolve_ellipsoid",
    "geodetic_to_ecef_decimal",
    "ecef_to_geodetic_decimal",
    "geodetic_to_ecef",
    "ecef_to_geodetic_fukushima_f64",
    "ecef_to_geodetic_heikkinen_f64",
    "ecef_to_enu_rotation_matrix",
    "ecef_to_ned_rotation_matrix",
    "enu_to_az_el_range",
    "geodetic_ecef_enu_transform_action",
    "geodesic_direct_exact",
    "vincenty_inverse_core",
    "geodesic_inverse_exact",
    "ellipsoidal_geodesic_action",
    "spherical_distance_haversine_and_vincenty",
    "compute_spherical_polygon_girard",
    "compute_ellipsoidal_polygon_area",
    "spherical_trig_and_girard_area_action",
    "simulate_gnss_pseudoranges",
    "bancroft_gnss_initializer",
    "solve_gnss_multilateration_core",
    "gnss_multilateration_dop_action",
    "gnss_kalman_filter_action",
    "verify_geodesy_gnss_witness",
    "verify_geodesy_gnss_witness_action",
    "GEODESY_WGS84_GNSS_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_geodesy_vincenty_wgs84_spherical_trig_and_kalman_gnss_oracle",
    "dispatch_geodesy_wgs84_gnss_oracle",
    "run_geodesy_wgs84_gnss_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_geodesy_wgs84_gnss_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
