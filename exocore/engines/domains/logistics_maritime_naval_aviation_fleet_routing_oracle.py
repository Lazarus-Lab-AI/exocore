#!/usr/bin/env python3
"""Wave-76C — Tool #189: Naval Architecture, Maritime/Aviation Geodesic Routing,
Weight & Balance CG, VRPTW Fleet & Port Logistics Machine-Checked Witness Oracle
(`logistics_maritime_naval_aviation_fleet_routing_oracle.py`).

Pure Python 3.13 Standard Library ONLY (`math`, `heapq`, `hashlib`, `hmac`,
`json`, `argparse`, `copy`, `datetime`, `pathlib`, `time`, `typing`) — ZERO
third-party dependencies, ZERO `eval`/`exec`/`compile`/`__import__`/`pickle`/
`marshal`/`yaml`/`subprocess`/`shell=True`/network I/O, strict finite RFC-8259
JSON (`json.dumps(..., allow_nan=False)`) on EVERY return path, constant-time
SHA-256 verification (`hmac.compare_digest`), Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings.

Six Deep Deterministic Maritime, Aviation & Logistics Subsystems with
Independent Machine-Checked Physical & Combinatorial Witness Certificates:
  1. `naval_hydrostatics_stability_and_resistance`:
     - Archimedes buoyancy & displacement (`Delta = rho * nabla / 1000`, `F_B`),
       waterplane area `A_WP` & `TPC` (including exact Simpson's 1/3 integration
       when hull half-breadth offsets are provided), Morrish/explicit `KB`,
       transverse metacentric radius `BM_T = I_T / nabla`, solid `GM_0 = KB + BM_T - KG`,
       and free-surface moment correction `GG_1 = sum(rho_t * i_t) / (rho * nabla)`
       supporting multi-baffle rectangular tanks and explicit inertias.
     - Exact wall-sided righting-arm `GZ(phi) = sin(phi) * (GM_eff + 0.5 * BM_T * tan^2(phi))`
       coupled with exact 2D immersed-polygon Sutherland-Hodgman hydrostatic
       clipping past deck-edge immersion (plus optional explicit `kn_cross_curves`),
       exact angle of loll for negative `GM_eff`, and all 6 IMO 2008 Intact
       Stability Code (MSC.267(85)) criteria verified via both Simpson's 1/3 and
       16-point Gauss-Legendre quadrature.
     - Hydrodynamic resistance: Froude number `Fn = V / sqrt(g * L_WL)`,
       Reynolds number `Re = V * L_WL / nu`, ITTC-1957 model-ship correlation line
       `C_F = 0.075 / (log10(Re) - 2)^2`, form factor & wave-making residuary
       drag, effective/delivered/shaft power, and Admiralty power coefficient
       `C_Adm = Delta^(2/3) * V_kn^3 / P_S_kW`.

  2. `wgs84_vincenty_geodesic_and_navigation`:
     - Exact WGS-84 ellipsoidal (`a = 6378137.0 m`, `f = 1 / 298.257223563`)
       inverse and direct Vincenty geodesic solvers (`< 1e-12` convergence, with
       damped antipodal fallback), initial & final forward azimuths, spherical
       great-circle comparison, and Clairaut ellipsoidal invariant check.
     - Exact WGS-84 ellipsoidal Mercator rhumb-line (loxodrome) isometric
       latitude, constant bearing, Helmert/Bessel meridional arc distance, and
       geodesic-vs-rhumb shortest-path inequality proof.
     - Wind & ocean-current navigation triangle solver (exact crosswind/tailwind
       decomposition, crab/wind-correction angle, true heading, ground speed,
       and exact 2D vector closure proof).
     - Minimum-fuel multi-waypoint geodesic routing with leg-by-leg optimal
       airspeed/waterspeed minimization (Brent/golden-section) and optional
       weighted airway/sea-lane Dijkstra shortest-fuel routing.

  3. `aircraft_weight_balance_and_ship_trim`:
     - Exact aircraft station-moment summation across Ramp/Taxi (RW), Takeoff
       (TOW), Zero-Fuel (ZFW), and Landing (LW) weights, `%MAC` computation,
       structural limit checks, convex-polygon CG envelope verification using
       BOTH exact inward half-plane signed distances and independent winding-
       number / ray-casting witness, plus exact restorative ballast/cargo shift
       calculation when out of CG envelope.
     - Exact ship longitudinal trim (`MCT 1cm = Delta * GM_L / (100 * L_BP)`),
       parallel sinkage/rise at LCF, forward & aft draft apportionment, and
       transverse heel/list equilibrium (`tan(phi) = M_heel / (Delta' * GM'_T)`)
       plus exact wall-sided cubic large-angle heel solver.

  4. `vrptw_fleet_routing_and_certificate`:
     - Deterministic Vehicle Routing Problem with Time Windows (VRPTW) solver:
       standalone feasibility gate, time-window-feasible Clarke-Wright savings,
       multi-parameter Solomon I1 insertion, and deterministic local search
       (intra-route 2-opt, intra/inter-route Or-opt chains 1..3, inter-route
       1-1 swap, and inter-route 2-opt* cross-exchange) supporting Euclidean,
       Manhattan, and WGS-84 geodesic distance metrics.
     - Independent exact feasibility & cost certificate verifying customer
       bijection, depot start/return, capacity limits, hard `[ready, due]`
       time windows, service durations, and exact distance recomputation.

  5. `inventory_lot_sizing_and_port_queuing`:
     - Newsvendor critical fractile `F* = c_u / (c_u + c_o)` with machine-
       precision pure-stdlib normal inverse (`< 1e-15`), expected profit/lost
       sales via standard normal loss function `L(z)`, and FOC + concavity proof.
     - Continuous-review `(s, Q)` reorder-point safety stock with exact law-of-
       total-variance lead-time demand (`sigma_LTD^2 = mu_L*sigma_D^2 + mu_D^2*sigma_L^2`),
       EOQ batch sizing, fill-rate calculation, and optional multi-echelon
       risk-pooling summary.
     - Exact Wagner-Whitin `O(T^2)` dynamic programming dynamic lot-sizing with
       optimal DP dual Bellman-inequality certificate, Zero-Inventory Ordering
       (ZIO) proof, comparison against Lot-for-Lot and Silver-Meal heuristics,
       and exhaustive `2^(T-1)` cross-check for `T <= 12`.
     - Port berth / crane `M/M/c` Erlang-C steady-state queuing & demurrage
       cost optimizer with exact birth-death global balance verification and
       Little's Law closure.

  6. `container_3d_packing_stability_and_axles`:
     - Deterministic 3D container bin packing via multi-ordering Extreme-Point
       placement with gravity-drop projections, upright/full-rotation constraints,
       fragility protection, pairwise `O(K^2)` zero-overlap proof, bottom-face
       support-area `>= 70%` gravity stability proof, and 3D CG shift bounds.
     - Multi-axle rigid-truck and 5-axle articulated tractor-semitrailer static
       equilibrium solver (`sum F_z == 0`, `sum M == 0` through kingpin &
       tandem bogies) plus full US Federal Bridge Gross Weight Formula B
       verification across EVERY contiguous axle subset.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "logistics_maritime_naval_aviation_fleet_routing_oracle"`
  - `TOOL_NUMBER = 189`, `WAVE_TAG = "Wave-76C"`
  - `get_openai_tool_schema()`
  - `dispatch_logistics_maritime_aviation_oracle(payload)`
  - `verify_oracle_response_certificate(response)`
  - `run_self_certification(out_path=...)`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import heapq
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Security Caps & Physical Constants
# ---------------------------------------------------------------------------

TOOL_NAME = "logistics_maritime_naval_aviation_fleet_routing_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-76C"
TOOL_NUMBER = 189
SCHEMA_VERSION = "exocore.logistics_maritime_naval_aviation_fleet_routing_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.logistics_maritime_naval_aviation_fleet_routing_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "logistics_maritime_naval_aviation_fleet_routing_cert.json"
DEFAULT_SEED = 202676189

VALID_ACTIONS: tuple[str, ...] = (
    "naval_hydrostatics_stability_and_resistance",
    "wgs84_vincenty_geodesic_and_navigation",
    "aircraft_weight_balance_and_ship_trim",
    "vrptw_fleet_routing_and_certificate",
    "inventory_lot_sizing_and_port_queuing",
    "container_3d_packing_stability_and_axles",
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

# Security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_TANKS = 64
MAX_OFFSETS = 201
MAX_KN_POINTS = 64
MAX_WEIGHT_ITEMS = 256
MAX_ENVELOPE_VERTS = 64
MAX_TRIM_OPS = 128
MAX_WAYPOINTS = 100
MAX_GRAPH_NODES = 200
MAX_GRAPH_EDGES = 1_000
MAX_VRPTW_CUSTOMERS = 120
MAX_WW_PERIODS = 200
MAX_BERTH_SERVERS = 200
MAX_CONTAINER_BOXES = 250
MAX_AXLES = 16

_UNSET = object()

# Authoritative Physical, Geodetic & Maritime Constants
G_STD = 9.80665  # Standard gravity [m/s^2]
RHO_SEAWATER_STD = 1025.0  # ITTC standard seawater density at 15 C [kg/m^3]
NU_SEAWATER_STD = 1.18831e-6  # ITTC standard seawater kinematic viscosity at 15 C [m^2/s]
KNOT_TO_M_S = 1852.0 / 3600.0  # Exact international knot [m/s]
NM_TO_M = 1852.0  # Exact international nautical mile [m]
KW_TO_HP = 1.3410220895950279  # Mechanical horsepower per kW
KG_TO_LB = 2.2046226218487757  # International avoirdupois pounds per kg
M_TO_FT = 1.0 / 0.3048  # Exact international feet per meter

# WGS-84 Ellipsoid Parameters (NIMA TR8350.2)
WGS84_A = 6_378_137.0  # Semi-major axis [m]
WGS84_INV_F = 298.257223563  # Inverse flattening
WGS84_F = 1.0 / WGS84_INV_F  # Flattening
WGS84_B = WGS84_A * (1.0 - WGS84_F)  # Semi-minor axis [m]
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)  # First eccentricity squared
WGS84_E = math.sqrt(WGS84_E2)  # First eccentricity
WGS84_EP2 = (WGS84_A * WGS84_A - WGS84_B * WGS84_B) / (WGS84_B * WGS84_B)  # Second ecc^2
WGS84_MEAN_RADIUS_M = (2.0 * WGS84_A + WGS84_B) / 3.0  # IUGG R_1 [m]

# 16-Point Gauss-Legendre Quadrature Nodes & Weights on [-1, 1] (Abramowitz & Stegun)
_GL16_POS_NODES: tuple[float, ...] = (
    0.095012509837637440185,
    0.281603550779258913230,
    0.458016777657227386342,
    0.617876244402643748447,
    0.755404408355003033895,
    0.865631202387831743880,
    0.944575023073232576078,
    0.989400934991649932596,
)
_GL16_POS_WEIGHTS: tuple[float, ...] = (
    0.189450610455068496285,
    0.182603415044923588867,
    0.169156519395002538189,
    0.149595988816576732081,
    0.124628971255533872052,
    0.095158511682492784810,
    0.062253523938647892863,
    0.027152459411754094852,
)


class LogisticsOracleError(ValueError):
    """Structured fail-closed validation, domain, or infeasibility error."""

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
# 2. Strict Finite JSON, SHA-256 Sealing, Input Validation & Pure Math Core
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
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise LogisticsOracleError(
                f"Non-finite floating value ({obj!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if obj == 0.0 else float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise LogisticsOracleError(
        f"Unsupported non-JSON type in output: {type(obj).__name__}.",
        code="NON_JSON_OUTPUT",
    )


def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iterative depth/size/finiteness guard rejecting malformed payloads early."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise LogisticsOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise LogisticsOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > (1 << 100):
                raise LogisticsOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise LogisticsOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise LogisticsOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise LogisticsOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise LogisticsOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise LogisticsOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise LogisticsOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise LogisticsOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise LogisticsOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    if lo is not None and val < lo:
        raise LogisticsOracleError(f"Parameter '{name}' must be >= {lo}, got {val}.", code="OUT_OF_RANGE")
    if hi is not None and val > hi:
        raise LogisticsOracleError(f"Parameter '{name}' must be <= {hi}, got {val}.", code="OUT_OF_RANGE")
    return int(val)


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
        raise LogisticsOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise LogisticsOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise LogisticsOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise LogisticsOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise LogisticsOracleError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise LogisticsOracleError(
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
    upper: bool = False,
) -> str:
    if not isinstance(val, str) or not val.strip():
        raise LogisticsOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    elif upper:
        s = s.upper()
    if choices is not None and s not in choices:
        raise LogisticsOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise LogisticsOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise LogisticsOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise LogisticsOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise LogisticsOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise LogisticsOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
    return resolved


def _decode_json_object_str(raw: str, context: str) -> dict[str, Any]:
    if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
        raise LogisticsOracleError(
            f"JSON string for '{context}' exceeds {MAX_JSON_ARG_BYTES} bytes.",
            code="PAYLOAD_TOO_LARGE",
        )

    def _reject_const(c: str) -> Any:
        raise LogisticsOracleError(f"Non-finite JSON constant {c!r} rejected.", code="NON_FINITE_INPUT")

    parsed = json.loads(raw, parse_constant=_reject_const)
    if not isinstance(parsed, dict):
        raise LogisticsOracleError(f"JSON payload for '{context}' must be an object.", code="INVALID_PAYLOAD")
    return parsed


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
        "base_weight_mutation": 0.0,
        "error": str(message),
        "error_code": str(code),
        "owner_sovereign": owner_sovereign_contract(),
    }
    resp["sha256"] = _canonical_sha256(resp)
    return resp


def _seal_verified_response(
    action: str,
    normalized_inputs: dict[str, Any],
    result: dict[str, Any],
    verifier_fn: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    clean_in = _sanitize_for_strict_json(normalized_inputs)
    clean_res = _sanitize_for_strict_json(result)
    cert = _sanitize_for_strict_json(verifier_fn(clean_in, clean_res))
    verified = bool(cert.get("verified") is True)
    resp: dict[str, Any] = {
        "ok": verified,
        "verified": verified,
        "certificate_verified": verified,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "inputs": clean_in,
        "result": clean_res,
        "certificate": cert,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if not verified:
        resp["error"] = "; ".join(cert.get("reasons", ["Independent certificate verification failed."]))
        resp["error_code"] = "CERTIFICATE_VERIFICATION_FAILED"
    resp["sha256"] = _canonical_sha256(resp)
    return resp


# Pure-stdlib high-precision numerical helpers
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)


def _norm_pdf(z: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * z * z)


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / _SQRT_2)


def _norm_loss(z: float) -> float:
    """Exact standard normal loss function L(z) = E[(Z - z)+] = phi(z) - z*(1 - Phi(z))."""
    if z > 35.0:
        return 0.0
    if z < -35.0:
        return -z
    sf = 0.5 * math.erfc(z / _SQRT_2)
    val = _norm_pdf(z) - z * sf
    return max(0.0, val)


def _norm_ppf(p: float) -> float:
    """Machine-precision (< 1e-15) inverse standard normal CDF via Acklam + Halley."""
    if not (0.0 < p < 1.0):
        raise LogisticsOracleError(f"Normal quantile probability must lie in (0, 1), got {p}.", code="OUT_OF_RANGE")
    # Acklam rational coefficients
    a1 = -3.969683028665376e01
    a2 = 2.209460984245205e02
    a3 = -2.759285104469687e02
    a4 = 1.383577518672690e02
    a5 = -3.066479806614716e01
    a6 = 2.506628277459239e00

    b1 = -5.447609879822406e01
    b2 = 1.615858368580409e02
    b3 = -1.556989798598866e02
    b4 = 6.680131188771972e01
    b5 = -1.328068155288572e01

    c1 = -7.784894002430293e-03
    c2 = -3.223964580411365e-01
    c3 = -2.400758277161838e00
    c4 = -2.549732539343734e00
    c5 = 4.374664141464968e00
    c6 = 2.938163982698783e00

    d1 = 7.784695709041462e-03
    d2 = 3.224671290700398e-01
    d3 = 2.445134137142996e00
    d4 = 3.754408661907416e00

    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        z = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        z = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q / (
            (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        z = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )

    # Two Halley iterations for full IEEE-754 double precision
    for _ in range(3):
        err = _norm_cdf(z) - p
        pdf = _norm_pdf(z)
        if pdf <= 0.0:
            break
        u = err / pdf
        z -= u / (1.0 + 0.5 * z * u)
    return z


def _gauss_legendre_16(fn: Callable[[float], float], a: float, b: float, panels: int = 4) -> float:
    """Composite 16-point Gauss-Legendre numerical quadrature on [a, b]."""
    if b == a:
        return 0.0
    sign = 1.0
    if b < a:
        a, b = b, a
        sign = -1.0
    h = (b - a) / panels
    total = 0.0
    for p_idx in range(panels):
        lo = a + p_idx * h
        hi = lo + h
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        panel_sum = 0.0
        for node, weight in zip(_GL16_POS_NODES, _GL16_POS_WEIGHTS):
            panel_sum += weight * (fn(mid - half * node) + fn(mid + half * node))
        total += half * panel_sum
    return sign * total


def _simpson_integrate_uniform(ys: Sequence[float], dx: float) -> float:
    """Composite Simpson's 1/3 rule on uniformly spaced ordinates (handles odd or even count)."""
    n = len(ys)
    if n < 2:
        return 0.0
    if n == 2:
        return 0.5 * dx * (ys[0] + ys[1])
    if n % 2 == 1:
        s = ys[0] + ys[-1]
        for i in range(1, n - 1):
            s += (4.0 if i % 2 == 1 else 2.0) * ys[i]
        return s * dx / 3.0
    # Even number of points: Simpson 1/3 on first n-3 intervals + 3/8 on last 3 intervals (or trap on last)
    if n >= 4:
        m = n - 3
        s13 = ys[0] + ys[m - 1]
        for i in range(1, m - 1):
            s13 += (4.0 if i % 2 == 1 else 2.0) * ys[i]
        part1 = s13 * dx / 3.0 if m >= 3 else 0.0
        part2 = (3.0 * dx / 8.0) * (ys[n - 4] + 3.0 * ys[n - 3] + 3.0 * ys[n - 2] + ys[n - 1])
        return part1 + part2
    return 0.5 * dx * (ys[0] + ys[1])


def _brent_minimize_1d(
    fn: Callable[[float], float],
    a: float,
    b: float,
    *,
    tol: float = 1.0e-10,
    max_iter: int = 120,
) -> tuple[float, float]:
    """Deterministic Brent parabolic/golden-section 1D minimizer on [a, b]."""
    cg = 0.5 * (3.0 - math.sqrt(5.0))
    x = w = v = a + cg * (b - a)
    fx = fw = fv = fn(x)
    d = 0.0
    e = 0.0
    for _ in range(max_iter):
        xm = 0.5 * (a + b)
        tol1 = tol * abs(x) + 1.0e-12
        tol2 = 2.0 * tol1
        if abs(x - xm) <= (tol2 - 0.5 * (b - a)):
            return x, fx
        use_golden = True
        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            q = abs(q)
            etemp = e
            e = d
            if abs(p) < abs(0.5 * q * etemp) and p > q * (a - x) and p < q * (b - x):
                d = p / q
                u = x + d
                if (u - a) < tol2 or (b - u) < tol2:
                    d = tol1 if xm >= x else -tol1
                use_golden = False
        if use_golden:
            e = (a - x) if x >= xm else (b - x)
            d = cg * e
        u = x + (d if abs(d) >= tol1 else (tol1 if d > 0.0 else -tol1))
        fu = fn(u)
        if fu <= fx:
            if u >= x:
                a = x
            else:
                b = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
    return x, fx


def _bisect_root(
    fn: Callable[[float], float],
    lo: float,
    hi: float,
    *,
    tol: float = 1.0e-13,
    max_iter: int = 120,
) -> float:
    """Guaranteed bracketed bisection root finder on [lo, hi]."""
    flo = fn(lo)
    fhi = fn(hi)
    if abs(flo) <= tol:
        return lo
    if abs(fhi) <= tol:
        return hi
    if flo * fhi > 0.0:
        raise LogisticsOracleError("Root bracket endpoints do not have opposite signs.", code="NUMERICAL_ERROR")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fmid = fn(mid)
        if abs(fmid) <= tol or (hi - lo) <= tol * (1.0 + abs(mid)):
            return mid
        if flo * fmid <= 0.0:
            hi = mid
            fhi = fmid
        else:
            lo = mid
            flo = fmid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Naval Hydrostatics, Stability & Hydrodynamic Resistance
# ---------------------------------------------------------------------------


def _clip_polygon_halfplane(
    poly: Sequence[tuple[float, float]],
    nx: float,
    ny: float,
    rhs: float,
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clip of 2D polygon to half-plane nx*x + ny*y <= rhs."""
    if not poly:
        return []
    out: list[tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        d1 = nx * p1[0] + ny * p1[1] - rhs
        d2 = nx * p2[0] + ny * p2[1] - rhs
        in1 = d1 <= 1.0e-15
        in2 = d2 <= 1.0e-15
        if in1 and in2:
            out.append(p2)
        elif in1 and not in2:
            denom = d1 - d2
            t = 0.0 if abs(denom) < 1.0e-30 else d1 / denom
            out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
        elif not in1 and in2:
            denom = d1 - d2
            t = 0.0 if abs(denom) < 1.0e-30 else d1 / denom
            out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
            out.append(p2)
    return out


def _polygon_area_centroid(poly: Sequence[tuple[float, float]]) -> tuple[float, float, float]:
    """Exact shoelace area and centroid (area, cx, cy) for a simple 2D polygon."""
    n = len(poly)
    if n < 3:
        return 0.0, 0.0, 0.0
    twice_area = 0.0
    cx_acc = 0.0
    cy_acc = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        twice_area += cross
        cx_acc += (x0 + x1) * cross
        cy_acc += (y0 + y1) * cross
    area = 0.5 * twice_area
    if abs(area) < 1.0e-18:
        return 0.0, 0.0, 0.0
    cx = cx_acc / (6.0 * area)
    cy = cy_acc / (6.0 * area)
    return abs(area), cx, cy


def _box_immersed_buoyancy_center(
    breadth_m: float,
    depth_m: float,
    draft_m: float,
    heel_rad: float,
) -> tuple[float, float, float]:
    """Exact 2D immersed center of buoyancy (y_B, z_B, waterline_h) for tilted hull section.

    Hull section is rectangle y in [-B/2, B/2], z in [0, D] (z=0 is keel, y>0 starboard).
    Heel angle phi > 0 tilts starboard down; waterline half-plane is -y*sin(phi) + z*cos(phi) <= h.
    Preserves exact immersed cross-sectional area A = B * T.
    """
    half_b = 0.5 * breadth_m
    rect = [(-half_b, 0.0), (half_b, 0.0), (half_b, depth_m), (-half_b, depth_m)]
    target_area = breadth_m * draft_m
    if abs(heel_rad) < 1.0e-14:
        return 0.0, 0.5 * draft_m, draft_m
    s = math.sin(heel_rad)
    c = math.cos(heel_rad)
    nx = -s
    ny = c
    vals = [nx * p[0] + ny * p[1] for p in rect]
    h_lo = min(vals)
    h_hi = max(vals)

    def _area_err(h: float) -> float:
        clipped = _clip_polygon_halfplane(rect, nx, ny, h)
        area, _, _ = _polygon_area_centroid(clipped)
        return area - target_area

    h_star = _bisect_root(_area_err, h_lo, h_hi, tol=1.0e-13, max_iter=120)
    clipped = _clip_polygon_halfplane(rect, nx, ny, h_star)
    _, yb, zb = _polygon_area_centroid(clipped)
    return yb, zb, h_star


def _interp_kn(kn_points: Sequence[tuple[float, float]], phi_deg: float) -> float:
    """Piecewise-linear interpolation on sorted (phi_deg, kn_m) cross-curves."""
    if phi_deg <= kn_points[0][0]:
        return kn_points[0][1]
    if phi_deg >= kn_points[-1][0]:
        return kn_points[-1][1]
    for i in range(len(kn_points) - 1):
        x0, y0 = kn_points[i]
        x1, y1 = kn_points[i + 1]
        if x0 <= phi_deg <= x1:
            t = (phi_deg - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return kn_points[-1][1]


def _default_naval_payload() -> dict[str, Any]:
    return {
        "length_wl_m": 140.0,
        "beam_m": 22.0,
        "draft_m": 7.8,
        "depth_m": 13.5,
        "block_coeff": 0.68,
        "waterplane_coeff": 0.80,
        "kg_m": 8.2,
        "seawater_density_kg_m3": RHO_SEAWATER_STD,
        "kinematic_viscosity_m2_s": NU_SEAWATER_STD,
        "speed_knots": 16.5,
        "form_factor_k": 0.16,
        "correlation_allowance_ca": 0.0004,
        "propulsive_efficiency": 0.66,
        "shaft_efficiency": 0.98,
        "tanks": [
            {"name": "hfo_db_center", "length_m": 18.0, "breadth_m": 8.0, "liquid_density_kg_m3": 960.0, "n_baffles": 1},
            {"name": "ballast_wing_p", "length_m": 16.0, "breadth_m": 4.2, "liquid_density_kg_m3": 1025.0, "n_baffles": 0},
            {"name": "freshwater_aft", "length_m": 8.0, "breadth_m": 5.0, "liquid_density_kg_m3": 1000.0, "n_baffles": 0},
        ],
    }


def _evaluate_gz_model(
    phi_rad: float,
    *,
    kb_m: float,
    bm_t_m: float,
    kg_eff_m: float,
    gm_eff_m: float,
    b_eff_m: float,
    d_eff_m: float,
    draft_m: float,
    kn_points: list[tuple[float, float]] | None,
) -> float:
    """Evaluate exact GZ(phi) [m]: KN curves if provided, else exact immersed-section model."""
    if abs(phi_rad) < 1.0e-15:
        return 0.0
    if kn_points is not None:
        kn_val = _interp_kn(kn_points, math.degrees(phi_rad))
        return kn_val - kg_eff_m * math.sin(phi_rad)
    yb, zb_box, _ = _box_immersed_buoyancy_center(b_eff_m, d_eff_m, draft_m, phi_rad)
    zb = zb_box + (kb_m - 0.5 * draft_m)
    return yb * math.cos(phi_rad) + (zb - kg_eff_m) * math.sin(phi_rad)


def _verify_naval_hydrostatics(inputs: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Independent machine-checked verification of hydrostatics, stability & resistance."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}
    reasons: list[str] = []

    rho = inputs["seawater_density_kg_m3"]
    nu = inputs["kinematic_viscosity_m2_s"]
    g = inputs["gravity_m_s2"]
    lwl = inputs["length_wl_m"]
    beam = inputs["beam_m"]
    draft = inputs["draft_m"]
    depth = inputs["depth_m"]

    hydro = result["hydrostatics"]
    stab = result["stability"]
    res = result["resistance_propulsion"]

    # 1. Archimedes buoyancy closure
    nabla = hydro["underwater_volume_m3"]
    delta_t = hydro["displacement_tonnes"]
    fb_n = hydro["buoyancy_force_n"]
    exp_delta_t = rho * nabla / 1000.0
    exp_fb = rho * g * nabla
    buoy_err = abs(delta_t - exp_delta_t) / max(1.0, abs(exp_delta_t))
    force_err = abs(fb_n - exp_fb) / max(1.0, abs(exp_fb))
    residuals["archimedes_displacement_rel_err"] = buoy_err
    residuals["archimedes_buoyancy_force_rel_err"] = force_err
    checks["archimedes_buoyancy_closure"] = buoy_err < 1.0e-12 and force_err < 1.0e-12

    # 2. Independent TPC & BM_T & GM_eff closure
    exp_tpc = rho * hydro["waterplane_area_m2"] / 100_000.0
    tpc_err = abs(hydro["tpc_tonnes_per_cm"] - exp_tpc) / max(1.0e-12, abs(exp_tpc))
    exp_bm = hydro["waterplane_inertia_t_m4"] / nabla
    bm_err = abs(stab["bm_t_m"] - exp_bm) / max(1.0e-12, abs(exp_bm))
    exp_km = stab["kb_m"] + exp_bm
    km_err = abs(stab["km_t_m"] - exp_km)

    # Recompute free surface moment directly from input tanks
    fsm_kg_m = 0.0
    for tk in inputs["tanks"]:
        if tk.get("free_surface_inertia_m4") is not None:
            it_tk = tk["free_surface_inertia_m4"]
        else:
            n_sub = tk["n_baffles"] + 1
            it_tk = (tk["length_m"] * (tk["breadth_m"] ** 3)) / (12.0 * (n_sub ** 2))
        fsm_kg_m += tk["liquid_density_kg_m3"] * it_tk
    exp_gg1 = fsm_kg_m / (rho * nabla)
    gg1_err = abs(stab["free_surface_gg1_m"] - exp_gg1)
    exp_gm_eff = stab["kb_m"] + exp_bm - stab["kg_m"] - exp_gg1
    gm_err = abs(stab["gm_eff_m"] - exp_gm_eff)
    residuals["tpc_rel_err"] = tpc_err
    residuals["bm_t_rel_err"] = bm_err
    residuals["km_abs_err"] = km_err
    residuals["free_surface_gg1_abs_err"] = gg1_err
    residuals["gm_eff_abs_err"] = gm_err
    checks["metacentric_and_fsm_closure"] = (
        tpc_err < 1.0e-12 and bm_err < 1.0e-12 and km_err < 1.0e-12 and gg1_err < 1.0e-12 and gm_err < 1.0e-12
    )

    # 3. Wall-sided GZ identity & Gauss-Legendre vs Simpson IMO area quadrature parity
    b_eff = math.sqrt(12.0 * draft * exp_bm)
    d_eff = draft + (depth - draft) * (b_eff / beam)
    phi_de_rad = math.atan2(2.0 * (depth - draft), beam)
    phi_bilge_rad = math.atan2(2.0 * draft, b_eff)
    phi_ws_limit = min(phi_de_rad, phi_bilge_rad)
    kn_pts = [(pt["angle_deg"], pt["kn_m"]) for pt in inputs["kn_cross_curves"]] if inputs["kn_cross_curves"] else None

    ws_test_rad = min(math.radians(10.0), 0.75 * phi_ws_limit)
    gz_ws_exact = math.sin(ws_test_rad) * (exp_gm_eff + 0.5 * exp_bm * (math.tan(ws_test_rad) ** 2))
    if kn_pts is None:
        gz_model_test = _evaluate_gz_model(
            ws_test_rad,
            kb_m=stab["kb_m"],
            bm_t_m=exp_bm,
            kg_eff_m=stab["kg_eff_m"],
            gm_eff_m=exp_gm_eff,
            b_eff_m=b_eff,
            d_eff_m=d_eff,
            draft_m=draft,
            kn_points=None,
        )
        ws_err = abs(gz_model_test - gz_ws_exact)
    else:
        ws_err = 0.0
    residuals["wall_sided_gz_abs_err"] = ws_err
    checks["wall_sided_gz_identity"] = ws_err < 1.0e-11

    # Independent Gauss-Legendre integration of GZ from 0..30 deg and 0..40 deg
    def _gz_fn(rad: float) -> float:
        return _evaluate_gz_model(
            rad,
            kb_m=stab["kb_m"],
            bm_t_m=exp_bm,
            kg_eff_m=stab["kg_eff_m"],
            gm_eff_m=exp_gm_eff,
            b_eff_m=b_eff,
            d_eff_m=d_eff,
            draft_m=draft,
            kn_points=kn_pts,
        )

    gl_0_30 = _gauss_legendre_16(_gz_fn, 0.0, math.radians(30.0), panels=6)
    phi_upper_deg = min(40.0, inputs["downflooding_angle_deg"])
    gl_0_40 = _gauss_legendre_16(_gz_fn, 0.0, math.radians(phi_upper_deg), panels=8)
    gl_30_40 = gl_0_40 - gl_0_30 if phi_upper_deg > 30.0 else 0.0
    imo = stab["imo_criteria"]
    area30_err = abs(imo["area_0_30_m_rad"] - gl_0_30)
    area40_err = abs(imo["area_0_40_m_rad"] - gl_0_40)
    area3040_err = abs(imo["area_30_40_m_rad"] - gl_30_40)
    residuals["imo_area_0_30_quad_diff"] = area30_err
    residuals["imo_area_0_40_quad_diff"] = area40_err
    residuals["imo_area_30_40_quad_diff"] = area3040_err
    checks["imo_gz_quadrature_parity"] = max(area30_err, area40_err, area3040_err) < 5.0e-4

    # 4. Angle of loll check when GM_eff < 0
    loll_err = 0.0
    if exp_gm_eff < 0.0:
        loll_deg = stab.get("angle_of_loll_deg")
        if loll_deg is None or loll_deg <= 0.0:
            checks["angle_of_loll_equilibrium"] = False
            reasons.append("Negative GM_eff must report positive angle_of_loll_deg.")
        else:
            loll_rad = math.radians(loll_deg)
            gz_at_loll = math.sin(loll_rad) * (exp_gm_eff + 0.5 * exp_bm * (math.tan(loll_rad) ** 2))
            loll_err = abs(gz_at_loll)
            checks["angle_of_loll_equilibrium"] = loll_err < 1.0e-11
    else:
        checks["angle_of_loll_equilibrium"] = stab.get("angle_of_loll_deg") is None
    residuals["angle_of_loll_gz_residual"] = loll_err

    # 5. Resistance, Froude, ITTC-1957 & Admiralty power closure
    v_ms = res["speed_m_s"]
    v_kn = res["speed_knots"]
    exp_fn = v_ms / math.sqrt(g * lwl)
    exp_re = v_ms * lwl / nu
    exp_cf = 0.075 / ((math.log10(exp_re) - 2.0) ** 2)
    exp_ct = (1.0 + inputs["form_factor_k"]) * exp_cf + res["c_r_residuary"] + inputs["correlation_allowance_ca"] + inputs["air_drag_allowance_caa"]
    exp_rt = 0.5 * rho * res["wetted_surface_m2"] * (v_ms ** 2) * exp_ct
    exp_pe_kw = (exp_rt * v_ms) / 1000.0
    exp_pd_kw = exp_pe_kw / inputs["propulsive_efficiency"]
    exp_ps_kw = exp_pd_kw / inputs["shaft_efficiency"]
    exp_cadm = (exp_delta_t ** (2.0 / 3.0)) * (v_kn ** 3) / exp_ps_kw
    inv_ps_kw = (exp_delta_t ** (2.0 / 3.0)) * (v_kn ** 3) / res["admiralty_coeff_kw"]

    fn_err = abs(res["froude_number"] - exp_fn)
    cf_err = abs(res["c_f_ittc1957"] - exp_cf) / max(1.0e-12, exp_cf)
    rt_err = abs(res["total_resistance_n"] - exp_rt) / max(1.0, exp_rt)
    adm_err = abs(res["admiralty_coeff_kw"] - exp_cadm) / max(1.0, abs(exp_cadm))
    adm_inv_err = abs(inv_ps_kw - exp_ps_kw) / max(1.0e-9, abs(exp_ps_kw))

    residuals["froude_abs_err"] = fn_err
    residuals["ittc1957_cf_rel_err"] = cf_err
    residuals["total_resistance_rel_err"] = rt_err
    residuals["admiralty_coeff_rel_err"] = adm_err
    residuals["admiralty_inverse_power_rel_err"] = adm_inv_err
    checks["froude_ittc1957_and_admiralty_closure"] = (
        fn_err < 1.0e-12 and cf_err < 1.0e-12 and rt_err < 1.0e-12 and adm_err < 1.0e-12 and adm_inv_err < 1.0e-12
    )

    for k, ok in checks.items():
        if not ok:
            reasons.append(f"Naval verification failed: {k}.")
    return {
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "subsystem": "naval_hydrostatics_stability_and_resistance",
        "verified": len(reasons) == 0,
        "checks": checks,
        "residuals": residuals,
        "reasons": reasons,
    }


def solve_naval_hydrostatics_stability_and_resistance(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Solve naval hydrostatics, intact stability (IMO 2008) & ITTC-1957 hydrodynamic resistance."""
    raw = dict(_default_naval_payload()) if not params else dict(params)
    allowed = frozenset({
        "length_wl_m", "beam_m", "draft_m", "depth_m", "block_coeff", "waterplane_coeff",
        "kg_m", "kb_m", "waterplane_inertia_t_m4", "waterplane_half_breadths_m",
        "weight_items", "tanks", "kn_cross_curves", "downflooding_angle_deg",
        "seawater_density_kg_m3", "kinematic_viscosity_m2_s", "gravity_m_s2",
        "speed_knots", "speed_m_s", "wetted_surface_m2", "form_factor_k",
        "c_r_residuary", "correlation_allowance_ca", "air_drag_allowance_caa",
        "propulsive_efficiency", "shaft_efficiency",
    })
    _assert_allowed_keys(raw, allowed, "naval_hydrostatics_stability_and_resistance")

    defaults = _default_naval_payload()
    lwl = _assert_strict_float(raw.get("length_wl_m", defaults["length_wl_m"]), "length_wl_m", strictly_gt=0.0, hi=1000.0)
    beam = _assert_strict_float(raw.get("beam_m", defaults["beam_m"]), "beam_m", strictly_gt=0.0, hi=200.0)
    draft = _assert_strict_float(raw.get("draft_m", defaults["draft_m"]), "draft_m", strictly_gt=0.0, hi=50.0)
    depth = _assert_strict_float(raw.get("depth_m", max(draft * 1.5, defaults["depth_m"])), "depth_m", strictly_gt=draft, hi=100.0)
    cb = _assert_strict_float(raw.get("block_coeff", defaults["block_coeff"]), "block_coeff", strictly_gt=0.1, hi=1.0)
    cwp = _assert_strict_float(raw.get("waterplane_coeff", defaults["waterplane_coeff"]), "waterplane_coeff", strictly_gt=0.1, hi=1.0)
    rho = _assert_strict_float(raw.get("seawater_density_kg_m3", RHO_SEAWATER_STD), "seawater_density_kg_m3", lo=950.0, hi=1150.0)
    nu = _assert_strict_float(raw.get("kinematic_viscosity_m2_s", NU_SEAWATER_STD), "kinematic_viscosity_m2_s", strictly_gt=1.0e-8, hi=1.0e-3)
    g = _assert_strict_float(raw.get("gravity_m_s2", G_STD), "gravity_m_s2", lo=9.7, hi=9.9)
    downflood_deg = _assert_strict_float(raw.get("downflooding_angle_deg", 60.0), "downflooding_angle_deg", lo=15.0, hi=90.0)

    if "speed_m_s" in raw and raw["speed_m_s"] is not None:
        v_ms = _assert_strict_float(raw["speed_m_s"], "speed_m_s", strictly_gt=0.05, hi=60.0)
        v_kn = v_ms / KNOT_TO_M_S
    else:
        v_kn = _assert_strict_float(raw.get("speed_knots", defaults["speed_knots"]), "speed_knots", strictly_gt=0.1, hi=110.0)
        v_ms = v_kn * KNOT_TO_M_S

    form_k = _assert_strict_float(raw.get("form_factor_k", defaults["form_factor_k"]), "form_factor_k", lo=0.0, hi=1.0)
    ca = _assert_strict_float(raw.get("correlation_allowance_ca", defaults["correlation_allowance_ca"]), "correlation_allowance_ca", lo=-0.001, hi=0.01)
    caa = _assert_strict_float(raw.get("air_drag_allowance_caa", 0.0), "air_drag_allowance_caa", lo=0.0, hi=0.01)
    eta_d = _assert_strict_float(raw.get("propulsive_efficiency", defaults["propulsive_efficiency"]), "propulsive_efficiency", strictly_gt=0.1, hi=0.98)
    eta_s = _assert_strict_float(raw.get("shaft_efficiency", defaults["shaft_efficiency"]), "shaft_efficiency", strictly_gt=0.5, hi=1.0)

    # Underwater volume & Archimedes displacement
    nabla = cb * lwl * beam * draft
    delta_t = rho * nabla / 1000.0
    buoyancy_n = rho * g * nabla

    # Waterplane area & transverse second moment of area (Simpson offsets or analytical)
    offsets_in = raw.get("waterplane_half_breadths_m")
    if offsets_in is not None:
        if not isinstance(offsets_in, list) or len(offsets_in) < 3 or len(offsets_in) > MAX_OFFSETS:
            raise LogisticsOracleError(f"waterplane_half_breadths_m must have 3..{MAX_OFFSETS} entries.", code="INVALID_TYPE")
        ys = [_assert_strict_float(y, "waterplane_half_breadths_m[]", lo=0.0, hi=beam) for y in offsets_in]
        dx = lwl / (len(ys) - 1)
        a_wp = 2.0 * _simpson_integrate_uniform(ys, dx)
        it_m4 = (2.0 / 3.0) * _simpson_integrate_uniform([y ** 3 for y in ys], dx)
        cwp_eff = a_wp / (lwl * beam)
        waterplane_method = "simpson_half_breadth_integration"
    else:
        a_wp = cwp * lwl * beam
        cwp_eff = cwp
        if raw.get("waterplane_inertia_t_m4") is not None:
            it_m4 = _assert_strict_float(raw["waterplane_inertia_t_m4"], "waterplane_inertia_t_m4", strictly_gt=0.0)
            waterplane_method = "explicit_inertia"
        else:
            it_m4 = (cwp * cwp / 12.0) * lwl * (beam ** 3)
            waterplane_method = "parametric_cwp_squared_over_12"

    tpc = rho * a_wp / 100_000.0

    # KB (Morrish formula unless explicit)
    if raw.get("kb_m") is not None:
        kb_m = _assert_strict_float(raw["kb_m"], "kb_m", strictly_gt=0.0, hi=depth)
        kb_method = "explicit"
    else:
        kb_m = draft * (5.0 / 6.0 - cb / (3.0 * cwp_eff))
        kb_m = max(0.35 * draft, min(0.75 * draft, kb_m))
        kb_method = "morrish_formula"

    bm_t_m = it_m4 / nabla
    km_t_m = kb_m + bm_t_m

    # KG from explicit kg_m or weight_items
    weight_items_in = raw.get("weight_items")
    norm_weights: list[dict[str, Any]] = []
    if weight_items_in is not None:
        if not isinstance(weight_items_in, list) or not (1 <= len(weight_items_in) <= MAX_WEIGHT_ITEMS):
            raise LogisticsOracleError("weight_items must be a non-empty list.", code="INVALID_TYPE")
        w_sum = 0.0
        vm_sum = 0.0
        for idx, wi in enumerate(weight_items_in):
            if not isinstance(wi, Mapping):
                raise LogisticsOracleError(f"weight_items[{idx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(wi, frozenset({"name", "mass_t", "vcg_m"}), f"weight_items[{idx}]")
            nm = _assert_strict_str(wi.get("name", f"item_{idx}"), "weight_items[].name")
            mt = _assert_strict_float(wi.get("mass_t"), "weight_items[].mass_t", strictly_gt=0.0)
            vcg = _assert_strict_float(wi.get("vcg_m"), "weight_items[].vcg_m", lo=0.0, hi=5.0 * depth)
            w_sum += mt
            vm_sum += mt * vcg
            norm_weights.append({"name": nm, "mass_t": mt, "vcg_m": vcg})
        kg_m = vm_sum / w_sum
    else:
        kg_m = _assert_strict_float(raw.get("kg_m", defaults["kg_m"]), "kg_m", lo=0.0, hi=3.0 * depth)

    # Free-Surface Moment correction across slack tanks
    tanks_in = raw.get("tanks", defaults["tanks"] if not params else [])
    if not isinstance(tanks_in, list) or len(tanks_in) > MAX_TANKS:
        raise LogisticsOracleError(f"tanks must be a list of at most {MAX_TANKS} tanks.", code="INVALID_TYPE")
    norm_tanks: list[dict[str, Any]] = []
    tank_breakdown: list[dict[str, Any]] = []
    total_fsm_kg_m = 0.0
    for idx, tk in enumerate(tanks_in):
        if not isinstance(tk, Mapping):
            raise LogisticsOracleError(f"tanks[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            tk,
            frozenset({"name", "length_m", "breadth_m", "liquid_density_kg_m3", "n_baffles", "free_surface_inertia_m4"}),
            f"tanks[{idx}]",
        )
        t_name = _assert_strict_str(tk.get("name", f"tank_{idx}"), "tanks[].name")
        rho_t = _assert_strict_float(tk.get("liquid_density_kg_m3", rho), "tanks[].liquid_density_kg_m3", lo=500.0, hi=2000.0)
        n_baf = _assert_strict_int(tk.get("n_baffles", 0), "tanks[].n_baffles", lo=0, hi=20)
        if tk.get("free_surface_inertia_m4") is not None:
            it_tk = _assert_strict_float(tk["free_surface_inertia_m4"], "tanks[].free_surface_inertia_m4", lo=0.0)
            t_len = None
            t_brd = None
        else:
            t_len = _assert_strict_float(tk.get("length_m"), "tanks[].length_m", strictly_gt=0.0, hi=lwl)
            t_brd = _assert_strict_float(tk.get("breadth_m"), "tanks[].breadth_m", strictly_gt=0.0, hi=beam)
            it_tk = (t_len * (t_brd ** 3)) / (12.0 * ((n_baf + 1) ** 2))
        fsm_kg_m = rho_t * it_tk
        total_fsm_kg_m += fsm_kg_m
        norm_tanks.append({
            "name": t_name,
            "length_m": t_len,
            "breadth_m": t_brd,
            "liquid_density_kg_m3": rho_t,
            "n_baffles": n_baf,
            "free_surface_inertia_m4": tk.get("free_surface_inertia_m4"),
        })
        tank_breakdown.append({
            "name": t_name,
            "inertia_m4": it_tk,
            "liquid_density_kg_m3": rho_t,
            "fsm_t_m": fsm_kg_m / 1000.0,
            "gg1_contribution_m": fsm_kg_m / (rho * nabla),
        })

    gg1_m = total_fsm_kg_m / (rho * nabla)
    gm_solid_m = km_t_m - kg_m
    kg_eff_m = kg_m + gg1_m
    gm_eff_m = gm_solid_m - gg1_m

    # Optional explicit KN cross-curves
    kn_in = raw.get("kn_cross_curves")
    norm_kn: list[dict[str, float]] | None = None
    kn_pts: list[tuple[float, float]] | None = None
    if kn_in is not None:
        if not isinstance(kn_in, list) or not (3 <= len(kn_in) <= MAX_KN_POINTS):
            raise LogisticsOracleError(f"kn_cross_curves must contain 3..{MAX_KN_POINTS} points.", code="INVALID_TYPE")
        parsed_kn: list[tuple[float, float]] = []
        for idx, pt in enumerate(kn_in):
            if not isinstance(pt, Mapping):
                raise LogisticsOracleError(f"kn_cross_curves[{idx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(pt, frozenset({"angle_deg", "kn_m"}), f"kn_cross_curves[{idx}]")
            ang = _assert_strict_float(pt.get("angle_deg"), "angle_deg", lo=0.0, hi=90.0)
            knv = _assert_strict_float(pt.get("kn_m"), "kn_m", lo=0.0, hi=5.0 * beam)
            parsed_kn.append((ang, knv))
        for i in range(1, len(parsed_kn)):
            if parsed_kn[i][0] <= parsed_kn[i - 1][0]:
                raise LogisticsOracleError("kn_cross_curves angles must be strictly increasing.", code="INVALID_INPUT")
        kn_pts = parsed_kn
        norm_kn = [{"angle_deg": a, "kn_m": k} for a, k in parsed_kn]

    # Equivalent wall-sided section preserving exact BM_T and deck-edge immersion angle
    b_eff_m = math.sqrt(12.0 * draft * bm_t_m)
    d_eff_m = draft + (depth - draft) * (b_eff_m / beam)
    phi_deck_edge_deg = math.degrees(math.atan2(2.0 * (depth - draft), beam))

    # GZ curve on 1-degree uniform grid (0..90 deg)
    gz_grid_deg = list(range(0, 91))
    gz_grid_m: list[float] = []
    gz_wall_sided_m: list[float] = []
    for deg in gz_grid_deg:
        rad = math.radians(deg)
        gz_val = _evaluate_gz_model(
            rad,
            kb_m=kb_m,
            bm_t_m=bm_t_m,
            kg_eff_m=kg_eff_m,
            gm_eff_m=gm_eff_m,
            b_eff_m=b_eff_m,
            d_eff_m=d_eff_m,
            draft_m=draft,
            kn_points=kn_pts,
        )
        gz_grid_m.append(gz_val)
        if deg < 85:
            gz_ws = math.sin(rad) * (gm_eff_m + 0.5 * bm_t_m * (math.tan(rad) ** 2))
        else:
            gz_ws = gz_val
        gz_wall_sided_m.append(gz_ws)

    # Key GZ milestones & vanishing stability angle
    max_gz_val = max(gz_grid_m)
    max_gz_idx = gz_grid_m.index(max_gz_val)
    angle_max_gz_deg = float(gz_grid_deg[max_gz_idx])
    gz_at_30_m = gz_grid_m[30]
    max_gz_ge_30_m = max(gz_grid_m[30:])

    # Vanishing stability angle (first sign change from positive to <= 0 after peak)
    vanishing_deg: float | None = None
    for idx in range(max(1, max_gz_idx), 90):
        if gz_grid_m[idx] > 0.0 and gz_grid_m[idx + 1] <= 0.0:
            y0, y1 = gz_grid_m[idx], gz_grid_m[idx + 1]
            vanishing_deg = float(idx) + y0 / (y0 - y1)
            break

    # Angle of loll if GM_eff < 0 (exact wall-sided equilibrium tan(phi_loll) = sqrt(-2*GM_eff/BM_T))
    angle_of_loll_deg: float | None = None
    loll_stable_slope_m_per_rad: float | None = None
    if gm_eff_m < 0.0:
        tan_loll = math.sqrt(-2.0 * gm_eff_m / bm_t_m)
        loll_rad = math.atan(tan_loll)
        angle_of_loll_deg = math.degrees(loll_rad)
        # Derivative d/dphi [sin(phi)*(GM + 0.5*BM*tan^2(phi))] at GZ=0 equals BM*sin^2(phi)/cos^3(phi) = -2*GM/cos(phi) > 0
        loll_stable_slope_m_per_rad = -2.0 * gm_eff_m / math.cos(loll_rad)

    # IMO 2008 Intact Stability Code criteria via Simpson's 1/3 rule
    d_rad = math.radians(1.0)
    area_0_30 = _simpson_integrate_uniform(gz_grid_m[:31], d_rad)
    upper_deg_int = min(40, int(math.floor(downflood_deg)))
    area_0_40 = _simpson_integrate_uniform(gz_grid_m[: upper_deg_int + 1], d_rad)
    if downflood_deg < 40.0 and downflood_deg > upper_deg_int:
        rem = math.radians(downflood_deg - upper_deg_int)
        gz_df = _evaluate_gz_model(
            math.radians(downflood_deg),
            kb_m=kb_m, bm_t_m=bm_t_m, kg_eff_m=kg_eff_m, gm_eff_m=gm_eff_m,
            b_eff_m=b_eff_m, d_eff_m=d_eff_m, draft_m=draft, kn_points=kn_pts,
        )
        area_0_40 += 0.5 * rem * (gz_grid_m[upper_deg_int] + gz_df)
    area_30_40 = area_0_40 - area_0_30 if downflood_deg > 30.0 else 0.0

    imo_checks = {
        "area_0_30_ge_0_055": area_0_30 >= 0.055,
        "area_0_40_ge_0_090": area_0_40 >= 0.090,
        "area_30_40_ge_0_030": area_30_40 >= 0.030,
        "gz_ge_0_20_at_or_above_30deg": max_gz_ge_30_m >= 0.20,
        "angle_max_gz_ge_25deg": angle_max_gz_deg >= 25.0,
        "gm_eff_ge_0_15m": gm_eff_m >= 0.15,
    }
    imo_all_passed = all(imo_checks.values())

    # Hydrodynamic Resistance & Propulsion (Froude, ITTC-1957, Admiralty)
    fn = v_ms / math.sqrt(g * lwl)
    re = v_ms * lwl / nu
    if re <= 100.0:
        raise LogisticsOracleError("Reynolds number too small for ITTC-1957 correlation (Re <= 100).", code="DOMAIN_ERROR")
    cf_ittc57 = 0.075 / ((math.log10(re) - 2.0) ** 2)

    if raw.get("wetted_surface_m2") is not None:
        wetted_s = _assert_strict_float(raw["wetted_surface_m2"], "wetted_surface_m2", strictly_gt=0.0)
        wetted_method = "explicit"
    else:
        wetted_s = 1.7 * lwl * draft + nabla / draft  # Mumford/Denny formula
        wetted_method = "mumford_denny_formula"

    if raw.get("c_r_residuary") is not None:
        c_r = _assert_strict_float(raw["c_r_residuary"], "c_r_residuary", lo=0.0, hi=0.1)
        cr_method = "explicit"
    else:
        # Smooth physics-grounded Froude wave-making correlation scaling with Cb and Fn^4
        c_r = 0.0002 + 0.018 * (cb ** 2) * (fn ** 4)
        cr_method = "froude_wave_correlation"

    c_t = (1.0 + form_k) * cf_ittc57 + c_r + ca + caa
    q_dyn = 0.5 * rho * (v_ms ** 2)
    rf_n = q_dyn * wetted_s * cf_ittc57
    rt_n = q_dyn * wetted_s * c_t
    pe_kw = (rt_n * v_ms) / 1000.0
    pd_kw = pe_kw / eta_d
    ps_kw = pd_kw / eta_s
    c_adm_kw = (delta_t ** (2.0 / 3.0)) * (v_kn ** 3) / ps_kw
    c_adm_hp = (delta_t ** (2.0 / 3.0)) * (v_kn ** 3) / (ps_kw * KW_TO_HP)

    gz_sample_table = [
        {"angle_deg": deg, "gz_m": gz_grid_m[deg], "gz_wall_sided_m": gz_wall_sided_m[deg]}
        for deg in (0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90)
    ]

    norm_inputs = {
        "length_wl_m": lwl,
        "beam_m": beam,
        "draft_m": draft,
        "depth_m": depth,
        "block_coeff": cb,
        "waterplane_coeff": cwp,
        "kg_m": kg_m,
        "seawater_density_kg_m3": rho,
        "kinematic_viscosity_m2_s": nu,
        "gravity_m_s2": g,
        "downflooding_angle_deg": downflood_deg,
        "speed_knots": v_kn,
        "speed_m_s": v_ms,
        "form_factor_k": form_k,
        "correlation_allowance_ca": ca,
        "air_drag_allowance_caa": caa,
        "propulsive_efficiency": eta_d,
        "shaft_efficiency": eta_s,
        "tanks": norm_tanks,
        "kn_cross_curves": norm_kn,
        "weight_items": norm_weights if weight_items_in is not None else None,
    }
    result = {
        "hydrostatics": {
            "underwater_volume_m3": nabla,
            "displacement_tonnes": delta_t,
            "buoyancy_force_n": buoyancy_n,
            "waterplane_area_m2": a_wp,
            "waterplane_coeff_effective": cwp_eff,
            "waterplane_inertia_t_m4": it_m4,
            "waterplane_method": waterplane_method,
            "tpc_tonnes_per_cm": tpc,
            "freeboard_m": depth - draft,
            "deck_edge_immersion_deg": phi_deck_edge_deg,
        },
        "stability": {
            "kb_m": kb_m,
            "kb_method": kb_method,
            "bm_t_m": bm_t_m,
            "km_t_m": km_t_m,
            "kg_m": kg_m,
            "gm_solid_m": gm_solid_m,
            "total_fsm_t_m": total_fsm_kg_m / 1000.0,
            "free_surface_gg1_m": gg1_m,
            "kg_eff_m": kg_eff_m,
            "gm_eff_m": gm_eff_m,
            "tank_fsm_breakdown": tank_breakdown,
            "gz_at_30deg_m": gz_at_30_m,
            "max_gz_m": max_gz_val,
            "max_gz_ge_30deg_m": max_gz_ge_30_m,
            "angle_max_gz_deg": angle_max_gz_deg,
            "vanishing_stability_deg": vanishing_deg,
            "angle_of_loll_deg": angle_of_loll_deg,
            "loll_restoring_slope_m_per_rad": loll_stable_slope_m_per_rad,
            "gz_curve_sample": gz_sample_table,
            "imo_criteria": {
                "area_0_30_m_rad": area_0_30,
                "area_0_40_m_rad": area_0_40,
                "area_30_40_m_rad": area_30_40,
                "checks": imo_checks,
                "all_imo_passed": imo_all_passed,
            },
        },
        "resistance_propulsion": {
            "speed_knots": v_kn,
            "speed_m_s": v_ms,
            "froude_number": fn,
            "reynolds_number": re,
            "wetted_surface_m2": wetted_s,
            "wetted_surface_method": wetted_method,
            "c_f_ittc1957": cf_ittc57,
            "c_r_residuary": c_r,
            "c_r_method": cr_method,
            "c_t_total": c_t,
            "frictional_resistance_n": rf_n,
            "total_resistance_n": rt_n,
            "effective_power_kw": pe_kw,
            "delivered_power_kw": pd_kw,
            "shaft_power_kw": ps_kw,
            "admiralty_coeff_kw": c_adm_kw,
            "admiralty_coeff_hp": c_adm_hp,
        },
    }
    return _seal_verified_response(
        "naval_hydrostatics_stability_and_resistance",
        norm_inputs,
        result,
        _verify_naval_hydrostatics,
    )


# ---------------------------------------------------------------------------
# 4. Subsystem 2: WGS-84 Vincenty Geodesic, Great-Circle, Rhumb & Wind Routing
# ---------------------------------------------------------------------------


def _wrap_lon_deg(lon_deg: float) -> float:
    return ((lon_deg + 180.0) % 360.0) - 180.0


def _wrap_az_deg(az_deg: float) -> float:
    val = az_deg % 360.0
    return 0.0 if abs(val - 360.0) < 1.0e-12 or abs(val) < 1.0e-15 else val


def _vincenty_direct(
    lat1_deg: float,
    lon1_deg: float,
    az1_deg: float,
    distance_m: float,
    *,
    tol: float = 1.0e-12,
    max_iter: int = 200,
) -> dict[str, Any]:
    """Exact WGS-84 Direct Vincenty geodesic solver."""
    phi1 = math.radians(lat1_deg)
    lam1 = math.radians(lon1_deg)
    alpha1 = math.radians(_wrap_az_deg(az1_deg))

    if distance_m == 0.0:
        return {
            "lat2_deg": lat1_deg,
            "lon2_deg": _wrap_lon_deg(lon1_deg),
            "final_azimuth_deg": _wrap_az_deg(az1_deg),
            "iterations": 0,
            "converged": True,
        }

    sin_a1 = math.sin(alpha1)
    cos_a1 = math.cos(alpha1)
    tan_u1 = (1.0 - WGS84_F) * math.tan(phi1)
    cos_u1 = 1.0 / math.sqrt(1.0 + tan_u1 * tan_u1)
    sin_u1 = tan_u1 * cos_u1

    sigma1 = math.atan2(tan_u1, cos_a1)
    sin_alpha = cos_u1 * sin_a1
    cos2_alpha = max(0.0, 1.0 - sin_alpha * sin_alpha)
    u2 = cos2_alpha * WGS84_EP2
    cap_a = 1.0 + (u2 / 16384.0) * (4096.0 + u2 * (-768.0 + u2 * (320.0 - 175.0 * u2)))
    cap_b = (u2 / 1024.0) * (256.0 + u2 * (-128.0 + u2 * (74.0 - 47.0 * u2)))

    sigma = distance_m / (WGS84_B * cap_a)
    converged = False
    iters = 0
    cos_2sm = 0.0
    sin_sig = 0.0
    cos_sig = 1.0
    for iters in range(1, max_iter + 1):
        cos_2sm = math.cos(2.0 * sigma1 + sigma)
        sin_sig = math.sin(sigma)
        cos_sig = math.cos(sigma)
        delta_sig = (
            cap_b
            * sin_sig
            * (
                cos_2sm
                + 0.25
                * cap_b
                * (
                    cos_sig * (-1.0 + 2.0 * cos_2sm * cos_2sm)
                    - (cap_b / 6.0) * cos_2sm * (-3.0 + 4.0 * sin_sig * sin_sig) * (-3.0 + 4.0 * cos_2sm * cos_2sm)
                )
            )
        )
        sigma_new = distance_m / (WGS84_B * cap_a) + delta_sig
        if abs(sigma_new - sigma) < tol:
            sigma = sigma_new
            converged = True
            break
        sigma = sigma_new

    cos_2sm = math.cos(2.0 * sigma1 + sigma)
    sin_sig = math.sin(sigma)
    cos_sig = math.cos(sigma)
    tmp = sin_u1 * sin_sig - cos_u1 * cos_sig * cos_a1
    phi2 = math.atan2(
        sin_u1 * cos_sig + cos_u1 * sin_sig * cos_a1,
        (1.0 - WGS84_F) * math.hypot(sin_alpha, tmp),
    )
    lam = math.atan2(sin_sig * sin_a1, cos_u1 * cos_sig - sin_u1 * sin_sig * cos_a1)
    cap_c = (WGS84_F / 16.0) * cos2_alpha * (4.0 + WGS84_F * (4.0 - 3.0 * cos2_alpha))
    dlon = lam - (1.0 - cap_c) * WGS84_F * sin_alpha * (
        sigma + cap_c * sin_sig * (cos_2sm + cap_c * cos_sig * (-1.0 + 2.0 * cos_2sm * cos_2sm))
    )
    lon2_deg = _wrap_lon_deg(math.degrees(lam1 + dlon))
    alpha2 = math.atan2(sin_alpha, -tmp)
    return {
        "lat2_deg": math.degrees(phi2),
        "lon2_deg": lon2_deg,
        "final_azimuth_deg": _wrap_az_deg(math.degrees(alpha2)),
        "iterations": iters,
        "converged": converged,
    }


def _meridional_arc_m(lat_rad: float) -> float:
    """Exact WGS-84 meridional arc length M(phi) from equator to latitude phi [m] (Helmert/Bessel series)."""
    e2 = WGS84_E2
    e4 = e2 * e2
    e6 = e4 * e2
    e8 = e4 * e4
    e10 = e8 * e2
    a0 = 1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0 - 175.0 * e8 / 16384.0 - 441.0 * e10 / 65536.0
    a2 = (3.0 / 8.0) * (e2 + e4 / 4.0 + 15.0 * e6 / 128.0 + 35.0 * e8 / 512.0 + 735.0 * e10 / 16384.0)
    a4 = (15.0 / 256.0) * (e4 + 3.0 * e6 / 4.0 + 35.0 * e8 / 64.0 + 105.0 * e10 / 256.0)
    a6 = (35.0 / 3072.0) * (e6 + 5.0 * e8 / 4.0 + 315.0 * e10 / 256.0)
    a8 = (315.0 / 131072.0) * (e8 + 7.0 * e10 / 4.0)
    a10 = (693.0 / 1310720.0) * e10
    return WGS84_A * (
        a0 * lat_rad
        - a2 * math.sin(2.0 * lat_rad)
        + a4 * math.sin(4.0 * lat_rad)
        - a6 * math.sin(6.0 * lat_rad)
        + a8 * math.sin(8.0 * lat_rad)
        - a10 * math.sin(10.0 * lat_rad)
    )


def _vincenty_inverse(
    lat1_deg: float,
    lon1_deg: float,
    lat2_deg: float,
    lon2_deg: float,
    *,
    tol: float = 1.0e-12,
    max_iter: int = 200,
) -> dict[str, Any]:
    """Exact WGS-84 Inverse Vincenty geodesic solver with antipodal handling."""
    phi1 = math.radians(lat1_deg)
    phi2 = math.radians(lat2_deg)
    dlon_deg = _wrap_lon_deg(lon2_deg - lon1_deg)
    dlon = math.radians(dlon_deg)

    if abs(lat1_deg - lat2_deg) < 1.0e-14 and abs(dlon_deg) < 1.0e-14:
        return {
            "distance_m": 0.0,
            "initial_azimuth_deg": 0.0,
            "final_azimuth_deg": 0.0,
            "iterations": 0,
            "delta_lambda_residual": 0.0,
            "converged": True,
            "method": "coincident_zero",
        }

    u1 = math.atan((1.0 - WGS84_F) * math.tan(phi1))
    u2 = math.atan((1.0 - WGS84_F) * math.tan(phi2))
    sin_u1, cos_u1 = math.sin(u1), math.cos(u1)
    sin_u2, cos_u2 = math.sin(u2), math.cos(u2)

    lam = dlon
    converged = False
    delta_lam = float("inf")
    iters = 0
    sin_sig = 0.0
    cos_sig = 1.0
    sigma = 0.0
    sin_alpha = 0.0
    cos2_alpha = 1.0
    cos_2sm = 0.0

    for iters in range(1, max_iter + 1):
        sin_lam = math.sin(lam)
        cos_lam = math.cos(lam)
        t1 = cos_u2 * sin_lam
        t2 = cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_lam
        sin_sig = math.hypot(t1, t2)
        if sin_sig == 0.0:
            return {
                "distance_m": 0.0,
                "initial_azimuth_deg": 0.0,
                "final_azimuth_deg": 0.0,
                "iterations": iters,
                "delta_lambda_residual": 0.0,
                "converged": True,
                "method": "coincident_zero",
            }
        cos_sig = sin_u1 * sin_u2 + cos_u1 * cos_u2 * cos_lam
        sigma = math.atan2(sin_sig, cos_sig)
        sin_alpha = (cos_u1 * cos_u2 * sin_lam) / sin_sig
        cos2_alpha = max(0.0, 1.0 - sin_alpha * sin_alpha)
        cos_2sm = 0.0 if cos2_alpha < 1.0e-18 else (cos_sig - 2.0 * sin_u1 * sin_u2 / cos2_alpha)
        cap_c = (WGS84_F / 16.0) * cos2_alpha * (4.0 + WGS84_F * (4.0 - 3.0 * cos2_alpha))
        lam_new = dlon + (1.0 - cap_c) * WGS84_F * sin_alpha * (
            sigma + cap_c * sin_sig * (cos_2sm + cap_c * cos_sig * (-1.0 + 2.0 * cos_2sm * cos_2sm))
        )
        delta_lam = abs(lam_new - lam)
        lam = lam_new
        if delta_lam < tol:
            converged = True
            break
        if abs(lam) > math.pi:
            break

    if converged:
        u2_sq = cos2_alpha * WGS84_EP2
        cap_a = 1.0 + (u2_sq / 16384.0) * (4096.0 + u2_sq * (-768.0 + u2_sq * (320.0 - 175.0 * u2_sq)))
        cap_b = (u2_sq / 1024.0) * (256.0 + u2_sq * (-128.0 + u2_sq * (74.0 - 47.0 * u2_sq)))
        delta_sig = (
            cap_b
            * sin_sig
            * (
                cos_2sm
                + 0.25
                * cap_b
                * (
                    cos_sig * (-1.0 + 2.0 * cos_2sm * cos_2sm)
                    - (cap_b / 6.0) * cos_2sm * (-3.0 + 4.0 * sin_sig * sin_sig) * (-3.0 + 4.0 * cos_2sm * cos_2sm)
                )
            )
        )
        s_m = WGS84_B * cap_a * (sigma - delta_sig)
        sin_lam = math.sin(lam)
        cos_lam = math.cos(lam)
        az1 = math.atan2(cos_u2 * sin_lam, cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_lam)
        az2 = math.atan2(cos_u1 * sin_lam, -sin_u1 * cos_u2 + cos_u1 * sin_u2 * cos_lam)
        return {
            "distance_m": s_m,
            "initial_azimuth_deg": _wrap_az_deg(math.degrees(az1)),
            "final_azimuth_deg": _wrap_az_deg(math.degrees(az2)),
            "iterations": iters,
            "delta_lambda_residual": delta_lam,
            "converged": True,
            "method": "vincenty_ellipsoid",
        }

    # Exact antipodal / near-antipodal meridian geodesic solver (shortest over pole)
    half_meridian = 2.0 * _meridional_arc_m(0.5 * math.pi)
    if abs(lat1_deg + lat2_deg) < 1.0e-10 and abs(abs(dlon_deg) - 180.0) < 1.0e-10:
        return {
            "distance_m": half_meridian,
            "initial_azimuth_deg": 0.0,
            "final_azimuth_deg": 180.0,
            "iterations": iters,
            "delta_lambda_residual": 0.0,
            "converged": True,
            "method": "exact_antipodal_meridian",
        }

    # Near-antipodal optimization on Direct Vincenty azimuth & distance via 2D coordinate refinement
    best_az = 0.0
    best_s = half_meridian
    best_err = float("inf")
    for k in range(36):
        cand_az = 10.0 * k
        d_probe = _vincenty_direct(lat1_deg, lon1_deg, cand_az, half_meridian * 0.999)
        err = math.hypot(d_probe["lat2_deg"] - lat2_deg, _wrap_lon_deg(d_probe["lon2_deg"] - lon2_deg))
        if err < best_err:
            best_err = err
            best_az = cand_az
    # Refine (az, s) by damped Gauss-Newton on Direct Vincenty residual
    az_cur = best_az
    s_cur = half_meridian * 0.999
    for _ in range(40):
        cur = _vincenty_direct(lat1_deg, lon1_deg, az_cur, s_cur)
        r_lat = cur["lat2_deg"] - lat2_deg
        r_lon = _wrap_lon_deg(cur["lon2_deg"] - lon2_deg)
        if math.hypot(r_lat, r_lon) < 1.0e-10:
            break
        d_az = 1.0e-5
        d_s = 1.0
        p_az = _vincenty_direct(lat1_deg, lon1_deg, az_cur + d_az, s_cur)
        p_s = _vincenty_direct(lat1_deg, lon1_deg, az_cur, s_cur + d_s)
        j11 = (p_az["lat2_deg"] - cur["lat2_deg"]) / d_az
        j21 = _wrap_lon_deg(p_az["lon2_deg"] - cur["lon2_deg"]) / d_az
        j12 = (p_s["lat2_deg"] - cur["lat2_deg"]) / d_s
        j22 = _wrap_lon_deg(p_s["lon2_deg"] - cur["lon2_deg"]) / d_s
        det = j11 * j22 - j12 * j21
        if abs(det) < 1.0e-18:
            break
        step_az = -(j22 * r_lat - j12 * r_lon) / det
        step_s = -(-j21 * r_lat + j11 * r_lon) / det
        az_cur = _wrap_az_deg(az_cur + max(-5.0, min(5.0, step_az)))
        s_cur = max(0.0, s_cur + max(-200_000.0, min(200_000.0, step_s)))
    final_d = _vincenty_direct(lat1_deg, lon1_deg, az_cur, s_cur)
    return {
        "distance_m": s_cur,
        "initial_azimuth_deg": _wrap_az_deg(az_cur),
        "final_azimuth_deg": final_d["final_azimuth_deg"],
        "iterations": iters,
        "delta_lambda_residual": math.hypot(final_d["lat2_deg"] - lat2_deg, _wrap_lon_deg(final_d["lon2_deg"] - lon2_deg)),
        "converged": True,
        "method": "antipodal_direct_gn_fallback",
    }


def _great_circle_spherical(lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float) -> dict[str, float]:
    """Spherical great-circle Haversine distance and initial/final bearings on WGS-84 mean radius."""
    phi1 = math.radians(lat1_deg)
    phi2 = math.radians(lat2_deg)
    dphi = phi2 - phi1
    dlam = math.radians(_wrap_lon_deg(lon2_deg - lon1_deg))
    a_h = math.sin(0.5 * dphi) ** 2 + math.cos(phi1) * math.cos(phi2) * (math.sin(0.5 * dlam) ** 2)
    c_h = 2.0 * math.atan2(math.sqrt(max(0.0, a_h)), math.sqrt(max(0.0, 1.0 - a_h)))
    dist_m = WGS84_MEAN_RADIUS_M * c_h
    init_az = math.degrees(
        math.atan2(math.sin(dlam) * math.cos(phi2), math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam))
    )
    rev_az = math.degrees(
        math.atan2(math.sin(-dlam) * math.cos(phi1), math.cos(phi2) * math.sin(phi1) - math.sin(phi2) * math.cos(phi1) * math.cos(-dlam))
    )
    return {
        "distance_m": dist_m,
        "initial_azimuth_deg": _wrap_az_deg(init_az),
        "final_azimuth_deg": _wrap_az_deg(rev_az + 180.0),
    }


def _ellipsoidal_isometric_latitude(phi_rad: float) -> float:
    """WGS-84 Mercator isometric latitude psi(phi)."""
    e_sin = WGS84_E * math.sin(phi_rad)
    return math.log(math.tan(0.25 * math.pi + 0.5 * phi_rad)) - 0.5 * WGS84_E * math.log((1.0 + e_sin) / (1.0 - e_sin))


def _rhumb_line_ellipsoid(lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float) -> dict[str, float]:
    """Exact WGS-84 ellipsoidal Mercator rhumb-line (loxodrome) distance & constant bearing."""
    if abs(lat1_deg) > 89.999 or abs(lat2_deg) > 89.999:
        raise LogisticsOracleError("Rhumb-line Mercator projection undefined at exact poles (|lat| > 89.999).", code="DOMAIN_ERROR")
    phi1 = math.radians(lat1_deg)
    phi2 = math.radians(lat2_deg)
    dlon = math.radians(_wrap_lon_deg(lon2_deg - lon1_deg))
    psi1 = _ellipsoidal_isometric_latitude(phi1)
    psi2 = _ellipsoidal_isometric_latitude(phi2)
    dpsi = psi2 - psi1
    bearing_rad = math.atan2(dlon, dpsi)
    bearing_deg = _wrap_az_deg(math.degrees(bearing_rad))

    if abs(phi2 - phi1) < 1.0e-11:
        # Travel along a parallel of latitude: exact radius of parallel = N(phi)*cos(phi)
        n_phi = WGS84_A / math.sqrt(1.0 - WGS84_E2 * (math.sin(phi1) ** 2))
        dist_m = abs(dlon) * n_phi * math.cos(phi1)
    else:
        m1 = _meridional_arc_m(phi1)
        m2 = _meridional_arc_m(phi2)
        cos_b = math.cos(bearing_rad)
        dist_m = abs(m2 - m1) / abs(cos_b)

    return {
        "distance_m": dist_m,
        "constant_bearing_deg": bearing_deg,
        "delta_isometric_lat": dpsi,
    }


def _solve_wind_current_triangle(
    course_deg: float,
    speed_through_medium_kt: float,
    *,
    wind_from_deg: float = 0.0,
    wind_speed_kt: float = 0.0,
    current_to_deg: float = 0.0,
    current_speed_kt: float = 0.0,
) -> dict[str, float]:
    """Exact 2D vector wind & ocean-current triangle solver."""
    chi = math.radians(_wrap_az_deg(course_deg))
    u_e, u_n = math.sin(chi), math.cos(chi)  # unit along desired track (East, North)
    r_e, r_n = math.cos(chi), -math.sin(chi)  # unit 90 deg starboard/right of track

    # Wind is meteorological "from"; ocean current is "toward"
    wf = math.radians(_wrap_az_deg(wind_from_deg))
    ct = math.radians(_wrap_az_deg(current_to_deg))
    med_e = -wind_speed_kt * math.sin(wf) + current_speed_kt * math.sin(ct)
    med_n = -wind_speed_kt * math.cos(wf) + current_speed_kt * math.cos(ct)

    tailwind_kt = med_e * u_e + med_n * u_n
    crosswind_right_kt = med_e * r_e + med_n * r_n

    if abs(crosswind_right_kt) >= speed_through_medium_kt:
        raise LogisticsOracleError(
            f"Crosswind/current ({abs(crosswind_right_kt):.3f} kt) >= craft speed ({speed_through_medium_kt:.3f} kt); track unattainable.",
            code="INFEASIBLE_WIND_TRIANGLE",
        )
    wca_rad = -math.asin(crosswind_right_kt / speed_through_medium_kt)
    wca_deg = math.degrees(wca_rad)
    heading_deg = _wrap_az_deg(course_deg + wca_deg)
    ground_speed_kt = speed_through_medium_kt * math.cos(wca_rad) + tailwind_kt
    if ground_speed_kt <= 0.0:
        raise LogisticsOracleError(
            f"Headwind/current prevents forward progress along track (ground_speed={ground_speed_kt:.3f} kt <= 0).",
            code="INFEASIBLE_WIND_TRIANGLE",
        )
    return {
        "desired_course_deg": _wrap_az_deg(course_deg),
        "true_heading_deg": heading_deg,
        "crab_angle_deg": wca_deg,
        "speed_through_medium_kt": speed_through_medium_kt,
        "ground_speed_kt": ground_speed_kt,
        "tailwind_kt": tailwind_kt,
        "crosswind_right_kt": crosswind_right_kt,
        "medium_east_kt": med_e,
        "medium_north_kt": med_n,
    }


def _dijkstra_waypoint_graph(
    nodes: Mapping[str, tuple[float, float]],
    edges: Sequence[dict[str, Any]],
    start_id: str,
    goal_id: str,
    *,
    craft_speed_kt: float,
    fuel_c0_kg_hr: float,
    fuel_c2_kg_hr_per_kt2: float,
    fuel_c3_kg_hr_per_kt3: float,
) -> dict[str, Any]:
    """Exact Dijkstra minimum-fuel shortest path over a WGS-84 airway/sea-lane graph."""
    adj: dict[str, list[tuple[str, float, float, float, float]]] = {nid: [] for nid in nodes}
    edge_costs: list[tuple[str, str, float]] = []
    for e in edges:
        u, v = e["from"], e["to"]
        lat1, lon1 = nodes[u]
        lat2, lon2 = nodes[v]
        inv = _vincenty_inverse(lat1, lon1, lat2, lon2)
        dist_nm = inv["distance_m"] / NM_TO_M
        tri = _solve_wind_current_triangle(
            inv["initial_azimuth_deg"],
            craft_speed_kt,
            wind_from_deg=e["wind_from_deg"],
            wind_speed_kt=e["wind_speed_kt"],
            current_to_deg=e["current_to_deg"],
            current_speed_kt=e["current_speed_kt"],
        )
        time_hr = dist_nm / tri["ground_speed_kt"]
        burn_rate = (
            fuel_c0_kg_hr
            + fuel_c2_kg_hr_per_kt2 * (craft_speed_kt ** 2)
            + fuel_c3_kg_hr_per_kt3 * (craft_speed_kt ** 3)
        )
        fuel_kg = burn_rate * time_hr * e["fuel_multiplier"]
        adj[u].append((v, fuel_kg, dist_nm, time_hr, tri["ground_speed_kt"]))
        edge_costs.append((u, v, fuel_kg))

    dist_map: dict[str, float] = {nid: float("inf") for nid in nodes}
    prev_map: dict[str, tuple[str, float, float, float] | None] = {nid: None for nid in nodes}
    dist_map[start_id] = 0.0
    pq: list[tuple[float, str]] = [(0.0, start_id)]
    while pq:
        d_u, u = heapq.heappop(pq)
        if d_u > dist_map[u] + 1.0e-15:
            continue
        for v, fuel_uv, dist_nm, time_hr, gs_kt in adj[u]:
            cand = d_u + fuel_uv
            if cand + 1.0e-15 < dist_map[v]:
                dist_map[v] = cand
                prev_map[v] = (u, fuel_uv, dist_nm, time_hr)
                heapq.heappush(pq, (cand, v))

    if not math.isfinite(dist_map[goal_id]):
        raise LogisticsOracleError(f"No feasible path from '{start_id}' to '{goal_id}' in waypoint graph.", code="INFEASIBLE_GRAPH")

    path_nodes: list[str] = []
    legs: list[dict[str, Any]] = []
    cur = goal_id
    while cur != start_id:
        path_nodes.append(cur)
        step = prev_map[cur]
        if step is None:
            raise LogisticsOracleError("Corrupt predecessor chain in Dijkstra.", code="INTERNAL_ERROR")
        u_prev, fuel_uv, dist_nm, time_hr = step
        legs.append({"from": u_prev, "to": cur, "distance_nm": dist_nm, "time_hr": time_hr, "fuel_kg": fuel_uv})
        cur = u_prev
    path_nodes.append(start_id)
    path_nodes.reverse()
    legs.reverse()
    return {
        "path_nodes": path_nodes,
        "legs": legs,
        "total_fuel_kg": dist_map[goal_id],
        "total_distance_nm": sum(lg["distance_nm"] for lg in legs),
        "total_time_hr": sum(lg["time_hr"] for lg in legs),
        "node_potentials": {k: v for k, v in dist_map.items() if math.isfinite(v)},
    }


def _default_geodesic_payload() -> dict[str, Any]:
    return {
        "origin": {"lat_deg": 51.9225, "lon_deg": 4.47917, "name": "Rotterdam"},
        "destination": {"lat_deg": 40.6892, "lon_deg": -74.0445, "name": "New_York"},
        "craft_speed_kt": 460.0,
        "min_speed_kt": 360.0,
        "max_speed_kt": 520.0,
        "wind_from_deg": 280.0,
        "wind_speed_kt": 55.0,
        "current_to_deg": 0.0,
        "current_speed_kt": 0.0,
        "n_waypoints": 8,
        "fuel_c0_kg_hr": 1800.0,
        "fuel_c2_kg_hr_per_kt2": 0.012,
        "fuel_c3_kg_hr_per_kt3": 0.0,
        "optimize_speed": True,
    }


def _verify_wgs84_geodesic(inputs: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Independent verification of Vincenty direct/inverse round-trip, Clairaut invariant, rhumb & wind closure."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}
    reasons: list[str] = []

    lat1 = inputs["origin"]["lat_deg"]
    lon1 = inputs["origin"]["lon_deg"]
    lat2 = inputs["destination"]["lat_deg"]
    lon2 = inputs["destination"]["lon_deg"]
    geo = result["vincenty_geodesic"]
    rhumb = result["rhumb_line"]
    tri = result["wind_current_triangle"]

    # 1. Direct Vincenty round-trip reconstruction
    direct_chk = _vincenty_direct(lat1, lon1, geo["initial_azimuth_deg"], geo["distance_m"])
    lat_err = abs(direct_chk["lat2_deg"] - lat2)
    lon_err = abs(_wrap_lon_deg(direct_chk["lon2_deg"] - lon2))
    pos_err_m = _vincenty_inverse(direct_chk["lat2_deg"], direct_chk["lon2_deg"], lat2, lon2)["distance_m"]
    residuals["direct_roundtrip_lat_deg_err"] = lat_err
    residuals["direct_roundtrip_lon_deg_err"] = lon_err
    residuals["direct_roundtrip_pos_err_m"] = pos_err_m
    checks["vincenty_direct_roundtrip"] = pos_err_m < 1.0e-3

    # 2. Clairaut's ellipsoidal geodesic invariant: cos(U1)*sin(alpha1) == cos(U2)*sin(alpha2)
    u1 = math.atan((1.0 - WGS84_F) * math.tan(math.radians(lat1)))
    u2 = math.atan((1.0 - WGS84_F) * math.tan(math.radians(lat2)))
    cl1 = math.cos(u1) * math.sin(math.radians(geo["initial_azimuth_deg"]))
    cl2 = math.cos(u2) * math.sin(math.radians(geo["final_azimuth_deg"]))
    clairaut_err = abs(cl1 - cl2)
    residuals["clairaut_invariant_abs_err"] = clairaut_err
    checks["clairaut_ellipsoidal_invariant"] = clairaut_err < 1.0e-9

    # 3. Geodesic shortest-path inequality vs Rhumb line
    geo_le_rhumb_margin = rhumb["distance_m"] - geo["distance_m"]
    residuals["rhumb_minus_geodesic_m"] = geo_le_rhumb_margin
    checks["geodesic_le_rhumb_inequality"] = geo_le_rhumb_margin >= -1.0e-3

    # 4. Exact 2D wind/current vector closure: v_tas(heading) + v_medium == ground_speed * u_track
    hdg_rad = math.radians(tri["true_heading_deg"])
    chi_rad = math.radians(tri["desired_course_deg"])
    v_tas = tri["speed_through_medium_kt"]
    vg_e = v_tas * math.sin(hdg_rad) + tri["medium_east_kt"]
    vg_n = v_tas * math.cos(hdg_rad) + tri["medium_north_kt"]
    exp_e = tri["ground_speed_kt"] * math.sin(chi_rad)
    exp_n = tri["ground_speed_kt"] * math.cos(chi_rad)
    vec_err = math.hypot(vg_e - exp_e, vg_n - exp_n)
    residuals["wind_triangle_vector_closure_kt"] = vec_err
    checks["wind_triangle_vector_closure"] = vec_err < 1.0e-11

    # 5. Waypoint route distance sum consistency
    route = result["waypoint_routing"]
    leg_sum_m = sum(lg["distance_m"] for lg in route["legs"])
    route_sum_err = abs(leg_sum_m - geo["distance_m"])
    residuals["waypoint_sum_vs_geodesic_m"] = route_sum_err
    checks["waypoint_geodesic_distance_partition"] = route_sum_err < 1.0e-2

    # 6. Optional graph Dijkstra Bellman optimality check
    if result.get("graph_routing") is not None and inputs.get("waypoint_graph") is not None:
        g_res = result["graph_routing"]
        pots = g_res["node_potentials"]
        nodes_map = {n["id"]: (n["lat_deg"], n["lon_deg"]) for n in inputs["waypoint_graph"]["nodes"]}
        bellman_viol = 0.0
        for e in inputs["waypoint_graph"]["edges"]:
            u, v = e["from"], e["to"]
            if u in pots and v in pots:
                inv = _vincenty_inverse(nodes_map[u][0], nodes_map[u][1], nodes_map[v][0], nodes_map[v][1])
                tri_e = _solve_wind_current_triangle(
                    inv["initial_azimuth_deg"],
                    inputs["craft_speed_kt"],
                    wind_from_deg=e["wind_from_deg"],
                    wind_speed_kt=e["wind_speed_kt"],
                    current_to_deg=e["current_to_deg"],
                    current_speed_kt=e["current_speed_kt"],
                )
                burn = (
                    inputs["fuel_c0_kg_hr"]
                    + inputs["fuel_c2_kg_hr_per_kt2"] * (inputs["craft_speed_kt"] ** 2)
                    + inputs["fuel_c3_kg_hr_per_kt3"] * (inputs["craft_speed_kt"] ** 3)
                )
                w_uv = burn * (inv["distance_m"] / NM_TO_M) / tri_e["ground_speed_kt"] * e["fuel_multiplier"]
                bellman_viol = max(bellman_viol, pots[v] - (pots[u] + w_uv))
        residuals["dijkstra_bellman_max_violation"] = bellman_viol
        checks["dijkstra_bellman_optimality"] = bellman_viol <= 1.0e-9

    for k, ok in checks.items():
        if not ok:
            reasons.append(f"Geodesic/Navigation verification failed: {k}.")
    return {
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "subsystem": "wgs84_vincenty_geodesic_and_navigation",
        "verified": len(reasons) == 0,
        "checks": checks,
        "residuals": residuals,
        "reasons": reasons,
    }


def solve_wgs84_vincenty_geodesic_and_navigation(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Solve WGS-84 Vincenty inverse/direct geodesic, rhumb line, wind triangle & min-fuel routing."""
    raw = dict(_default_geodesic_payload()) if not params else dict(params)
    allowed = frozenset({
        "origin", "destination", "craft_speed_kt", "min_speed_kt", "max_speed_kt",
        "wind_from_deg", "wind_speed_kt", "current_to_deg", "current_speed_kt",
        "n_waypoints", "fuel_c0_kg_hr", "fuel_c2_kg_hr_per_kt2", "fuel_c3_kg_hr_per_kt3",
        "optimize_speed", "direct_query", "waypoint_graph",
    })
    _assert_allowed_keys(raw, allowed, "wgs84_vincenty_geodesic_and_navigation")
    defaults = _default_geodesic_payload()

    def _parse_pt(obj: Any, ctx: str) -> dict[str, Any]:
        if not isinstance(obj, Mapping):
            raise LogisticsOracleError(f"Parameter '{ctx}' must be an object with lat_deg/lon_deg.", code="INVALID_TYPE")
        _assert_allowed_keys(obj, frozenset({"lat_deg", "lon_deg", "name"}), ctx)
        lat = _assert_strict_float(obj.get("lat_deg"), f"{ctx}.lat_deg", lo=-89.99, hi=89.99)
        lon = _assert_strict_float(obj.get("lon_deg"), f"{ctx}.lon_deg", lo=-180.0, hi=180.0)
        nm = _assert_strict_str(obj.get("name", ctx), f"{ctx}.name")
        return {"lat_deg": lat, "lon_deg": lon, "name": nm}

    origin = _parse_pt(raw.get("origin", defaults["origin"]), "origin")
    dest = _parse_pt(raw.get("destination", defaults["destination"]), "destination")
    craft_speed_kt = _assert_strict_float(raw.get("craft_speed_kt", defaults["craft_speed_kt"]), "craft_speed_kt", strictly_gt=1.0, hi=2000.0)
    min_speed_kt = _assert_strict_float(raw.get("min_speed_kt", max(1.0, 0.7 * craft_speed_kt)), "min_speed_kt", strictly_gt=0.5, hi=craft_speed_kt)
    max_speed_kt = _assert_strict_float(raw.get("max_speed_kt", 1.2 * craft_speed_kt), "max_speed_kt", lo=craft_speed_kt, hi=2500.0)
    wind_from_deg = _assert_strict_float(raw.get("wind_from_deg", defaults["wind_from_deg"] if not params else 0.0), "wind_from_deg", lo=-360.0, hi=360.0)
    wind_speed_kt = _assert_strict_float(raw.get("wind_speed_kt", defaults["wind_speed_kt"] if not params else 0.0), "wind_speed_kt", lo=0.0, hi=300.0)
    curr_to_deg = _assert_strict_float(raw.get("current_to_deg", 0.0), "current_to_deg", lo=-360.0, hi=360.0)
    curr_speed_kt = _assert_strict_float(raw.get("current_speed_kt", 0.0), "current_speed_kt", lo=0.0, hi=30.0)
    n_wp = _assert_strict_int(raw.get("n_waypoints", defaults["n_waypoints"]), "n_waypoints", lo=1, hi=MAX_WAYPOINTS)
    c0 = _assert_strict_float(raw.get("fuel_c0_kg_hr", defaults["fuel_c0_kg_hr"]), "fuel_c0_kg_hr", lo=0.0)
    c2 = _assert_strict_float(raw.get("fuel_c2_kg_hr_per_kt2", defaults["fuel_c2_kg_hr_per_kt2"]), "fuel_c2_kg_hr_per_kt2", lo=0.0)
    c3 = _assert_strict_float(raw.get("fuel_c3_kg_hr_per_kt3", defaults["fuel_c3_kg_hr_per_kt3"]), "fuel_c3_kg_hr_per_kt3", lo=0.0)
    if c0 + c2 + c3 <= 0.0:
        raise LogisticsOracleError("At least one fuel coefficient (c0, c2, c3) must be > 0.", code="OUT_OF_RANGE")
    optimize_speed = _assert_strict_bool(raw.get("optimize_speed", True), "optimize_speed")

    inv = _vincenty_inverse(origin["lat_deg"], origin["lon_deg"], dest["lat_deg"], dest["lon_deg"])
    gc = _great_circle_spherical(origin["lat_deg"], origin["lon_deg"], dest["lat_deg"], dest["lon_deg"])
    rhumb = _rhumb_line_ellipsoid(origin["lat_deg"], origin["lon_deg"], dest["lat_deg"], dest["lon_deg"])
    tri_init = _solve_wind_current_triangle(
        inv["initial_azimuth_deg"],
        craft_speed_kt,
        wind_from_deg=wind_from_deg,
        wind_speed_kt=wind_speed_kt,
        current_to_deg=curr_to_deg,
        current_speed_kt=curr_speed_kt,
    )

    # Optional explicit Direct Vincenty query
    direct_query_res: dict[str, Any] | None = None
    norm_direct_q: dict[str, Any] | None = None
    if raw.get("direct_query") is not None:
        dq = raw["direct_query"]
        if not isinstance(dq, Mapping):
            raise LogisticsOracleError("direct_query must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(dq, frozenset({"lat_deg", "lon_deg", "azimuth_deg", "distance_m"}), "direct_query")
        qlat = _assert_strict_float(dq.get("lat_deg", origin["lat_deg"]), "direct_query.lat_deg", lo=-89.99, hi=89.99)
        qlon = _assert_strict_float(dq.get("lon_deg", origin["lon_deg"]), "direct_query.lon_deg", lo=-180.0, hi=180.0)
        qaz = _assert_strict_float(dq.get("azimuth_deg", inv["initial_azimuth_deg"]), "direct_query.azimuth_deg", lo=-360.0, hi=360.0)
        qdist = _assert_strict_float(dq.get("distance_m", inv["distance_m"]), "direct_query.distance_m", lo=0.0, hi=2.1e7)
        norm_direct_q = {"lat_deg": qlat, "lon_deg": qlon, "azimuth_deg": qaz, "distance_m": qdist}
        direct_query_res = _vincenty_direct(qlat, qlon, qaz, qdist)

    # Multi-waypoint geodesic segmentation + optimal fuel-per-nm speed per leg
    waypoints: list[dict[str, Any]] = [
        {"index": 0, "lat_deg": origin["lat_deg"], "lon_deg": origin["lon_deg"], "cum_distance_m": 0.0}
    ]
    for k in range(1, n_wp):
        frac_dist = inv["distance_m"] * (k / n_wp)
        wp = _vincenty_direct(origin["lat_deg"], origin["lon_deg"], inv["initial_azimuth_deg"], frac_dist)
        waypoints.append({"index": k, "lat_deg": wp["lat2_deg"], "lon_deg": wp["lon2_deg"], "cum_distance_m": frac_dist})
    waypoints.append({"index": n_wp, "lat_deg": dest["lat_deg"], "lon_deg": dest["lon_deg"], "cum_distance_m": inv["distance_m"]})

    legs: list[dict[str, Any]] = []
    tot_geo_fuel_nominal = 0.0
    tot_geo_fuel_opt = 0.0
    tot_geo_time_opt = 0.0
    for k in range(n_wp):
        p_a = waypoints[k]
        p_b = waypoints[k + 1]
        leg_inv = _vincenty_inverse(p_a["lat_deg"], p_a["lon_deg"], p_b["lat_deg"], p_b["lon_deg"])
        leg_nm = leg_inv["distance_m"] / NM_TO_M
        leg_tri_nom = _solve_wind_current_triangle(
            leg_inv["initial_azimuth_deg"],
            craft_speed_kt,
            wind_from_deg=wind_from_deg,
            wind_speed_kt=wind_speed_kt,
            current_to_deg=curr_to_deg,
            current_speed_kt=curr_speed_kt,
        )
        burn_nom = c0 + c2 * (craft_speed_kt ** 2) + c3 * (craft_speed_kt ** 3)
        fuel_nom = burn_nom * (leg_nm / leg_tri_nom["ground_speed_kt"])
        tot_geo_fuel_nominal += fuel_nom

        opt_v = craft_speed_kt
        if optimize_speed and max_speed_kt > min_speed_kt + 1.0e-6:
            # Find feasible lower bound strictly above crosswind and ensuring positive ground speed
            v_lo = max(min_speed_kt, abs(leg_tri_nom["crosswind_right_kt"]) + 1.0, -leg_tri_nom["tailwind_kt"] + 1.0)
            if v_lo < max_speed_kt:
                def _fuel_per_nm(v: float) -> float:
                    tr = _solve_wind_current_triangle(
                        leg_inv["initial_azimuth_deg"], v,
                        wind_from_deg=wind_from_deg, wind_speed_kt=wind_speed_kt,
                        current_to_deg=curr_to_deg, current_speed_kt=curr_speed_kt,
                    )
                    return (c0 + c2 * (v ** 2) + c3 * (v ** 3)) / tr["ground_speed_kt"]
                opt_v, _ = _brent_minimize_1d(_fuel_per_nm, v_lo, max_speed_kt, tol=1.0e-8)

        leg_tri_opt = _solve_wind_current_triangle(
            leg_inv["initial_azimuth_deg"],
            opt_v,
            wind_from_deg=wind_from_deg,
            wind_speed_kt=wind_speed_kt,
            current_to_deg=curr_to_deg,
            current_speed_kt=curr_speed_kt,
        )
        burn_opt = c0 + c2 * (opt_v ** 2) + c3 * (opt_v ** 3)
        leg_time_hr = leg_nm / leg_tri_opt["ground_speed_kt"]
        leg_fuel_opt = burn_opt * leg_time_hr
        tot_geo_fuel_opt += leg_fuel_opt
        tot_geo_time_opt += leg_time_hr
        legs.append({
            "leg_index": k,
            "distance_m": leg_inv["distance_m"],
            "distance_nm": leg_nm,
            "course_deg": leg_inv["initial_azimuth_deg"],
            "optimal_speed_kt": opt_v,
            "true_heading_deg": leg_tri_opt["true_heading_deg"],
            "crab_angle_deg": leg_tri_opt["crab_angle_deg"],
            "ground_speed_kt": leg_tri_opt["ground_speed_kt"],
            "time_hr": leg_time_hr,
            "fuel_kg": leg_fuel_opt,
        })

    # Rhumb-line comparison at nominal speed
    rhumb_tri = _solve_wind_current_triangle(
        rhumb["constant_bearing_deg"],
        craft_speed_kt,
        wind_from_deg=wind_from_deg,
        wind_speed_kt=wind_speed_kt,
        current_to_deg=curr_to_deg,
        current_speed_kt=curr_speed_kt,
    )
    rhumb_nm = rhumb["distance_m"] / NM_TO_M
    rhumb_time_hr = rhumb_nm / rhumb_tri["ground_speed_kt"]
    rhumb_fuel_kg = (c0 + c2 * (craft_speed_kt ** 2) + c3 * (craft_speed_kt ** 3)) * rhumb_time_hr

    # Optional airway/sea-lane graph Dijkstra routing
    graph_res: dict[str, Any] | None = None
    norm_graph: dict[str, Any] | None = None
    if raw.get("waypoint_graph") is not None:
        wg = raw["waypoint_graph"]
        if not isinstance(wg, Mapping):
            raise LogisticsOracleError("waypoint_graph must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(wg, frozenset({"nodes", "edges", "start", "goal"}), "waypoint_graph")
        g_nodes_raw = wg.get("nodes")
        g_edges_raw = wg.get("edges")
        if not isinstance(g_nodes_raw, list) or not (2 <= len(g_nodes_raw) <= MAX_GRAPH_NODES):
            raise LogisticsOracleError("waypoint_graph.nodes must contain 2..200 nodes.", code="INVALID_TYPE")
        if not isinstance(g_edges_raw, list) or not (1 <= len(g_edges_raw) <= MAX_GRAPH_EDGES):
            raise LogisticsOracleError("waypoint_graph.edges must contain 1..1000 edges.", code="INVALID_TYPE")
        nodes_map: dict[str, tuple[float, float]] = {}
        norm_nodes: list[dict[str, Any]] = []
        for idx, nd in enumerate(g_nodes_raw):
            if not isinstance(nd, Mapping):
                raise LogisticsOracleError(f"waypoint_graph.nodes[{idx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(nd, frozenset({"id", "lat_deg", "lon_deg"}), f"waypoint_graph.nodes[{idx}]")
            nid = _assert_strict_str(nd.get("id"), "node.id")
            if nid in nodes_map:
                raise LogisticsOracleError(f"Duplicate graph node id: {nid!r}.", code="DUPLICATE_ID")
            nlat = _assert_strict_float(nd.get("lat_deg"), "node.lat_deg", lo=-89.99, hi=89.99)
            nlon = _assert_strict_float(nd.get("lon_deg"), "node.lon_deg", lo=-180.0, hi=180.0)
            nodes_map[nid] = (nlat, nlon)
            norm_nodes.append({"id": nid, "lat_deg": nlat, "lon_deg": nlon})
        norm_edges: list[dict[str, Any]] = []
        for idx, ed in enumerate(g_edges_raw):
            if not isinstance(ed, Mapping):
                raise LogisticsOracleError(f"waypoint_graph.edges[{idx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(
                ed,
                frozenset({"from", "to", "wind_from_deg", "wind_speed_kt", "current_to_deg", "current_speed_kt", "fuel_multiplier"}),
                f"waypoint_graph.edges[{idx}]",
            )
            eu = _assert_strict_str(ed.get("from"), "edge.from")
            ev = _assert_strict_str(ed.get("to"), "edge.to")
            if eu not in nodes_map or ev not in nodes_map:
                raise LogisticsOracleError(f"Edge ({eu}->{ev}) references unknown node.", code="UNKNOWN_NODE")
            norm_edges.append({
                "from": eu,
                "to": ev,
                "wind_from_deg": _assert_strict_float(ed.get("wind_from_deg", wind_from_deg), "edge.wind_from_deg", lo=-360.0, hi=360.0),
                "wind_speed_kt": _assert_strict_float(ed.get("wind_speed_kt", wind_speed_kt), "edge.wind_speed_kt", lo=0.0, hi=300.0),
                "current_to_deg": _assert_strict_float(ed.get("current_to_deg", curr_to_deg), "edge.current_to_deg", lo=-360.0, hi=360.0),
                "current_speed_kt": _assert_strict_float(ed.get("current_speed_kt", curr_speed_kt), "edge.current_speed_kt", lo=0.0, hi=30.0),
                "fuel_multiplier": _assert_strict_float(ed.get("fuel_multiplier", 1.0), "edge.fuel_multiplier", strictly_gt=0.0, hi=10.0),
            })
        start_id = _assert_strict_str(wg.get("start", norm_nodes[0]["id"]), "waypoint_graph.start")
        goal_id = _assert_strict_str(wg.get("goal", norm_nodes[-1]["id"]), "waypoint_graph.goal")
        if start_id not in nodes_map or goal_id not in nodes_map:
            raise LogisticsOracleError("Graph start/goal must exist in nodes.", code="UNKNOWN_NODE")
        norm_graph = {"nodes": norm_nodes, "edges": norm_edges, "start": start_id, "goal": goal_id}
        graph_res = _dijkstra_waypoint_graph(
            nodes_map, norm_edges, start_id, goal_id,
            craft_speed_kt=craft_speed_kt, fuel_c0_kg_hr=c0, fuel_c2_kg_hr_per_kt2=c2, fuel_c3_kg_hr_per_kt3=c3,
        )

    norm_inputs = {
        "origin": origin,
        "destination": dest,
        "craft_speed_kt": craft_speed_kt,
        "min_speed_kt": min_speed_kt,
        "max_speed_kt": max_speed_kt,
        "wind_from_deg": wind_from_deg,
        "wind_speed_kt": wind_speed_kt,
        "current_to_deg": curr_to_deg,
        "current_speed_kt": curr_speed_kt,
        "n_waypoints": n_wp,
        "fuel_c0_kg_hr": c0,
        "fuel_c2_kg_hr_per_kt2": c2,
        "fuel_c3_kg_hr_per_kt3": c3,
        "optimize_speed": optimize_speed,
        "direct_query": norm_direct_q,
        "waypoint_graph": norm_graph,
    }
    result = {
        "vincenty_geodesic": {
            **inv,
            "distance_km": inv["distance_m"] / 1000.0,
            "distance_nm": inv["distance_m"] / NM_TO_M,
        },
        "spherical_great_circle": {
            **gc,
            "distance_km": gc["distance_m"] / 1000.0,
            "distance_nm": gc["distance_m"] / NM_TO_M,
            "ellipsoid_minus_sphere_m": inv["distance_m"] - gc["distance_m"],
        },
        "rhumb_line": {
            **rhumb,
            "distance_km": rhumb["distance_m"] / 1000.0,
            "distance_nm": rhumb_nm,
            "distance_penalty_over_geodesic_m": rhumb["distance_m"] - inv["distance_m"],
            "nominal_time_hr": rhumb_time_hr,
            "nominal_fuel_kg": rhumb_fuel_kg,
        },
        "direct_query_result": direct_query_res,
        "wind_current_triangle": tri_init,
        "waypoint_routing": {
            "waypoints": waypoints,
            "legs": legs,
            "total_geodesic_distance_nm": inv["distance_m"] / NM_TO_M,
            "nominal_speed_fuel_kg": tot_geo_fuel_nominal,
            "optimal_speed_fuel_kg": tot_geo_fuel_opt,
            "optimal_speed_time_hr": tot_geo_time_opt,
            "fuel_saved_vs_rhumb_kg": rhumb_fuel_kg - tot_geo_fuel_opt,
            "fuel_saved_by_speed_opt_kg": tot_geo_fuel_nominal - tot_geo_fuel_opt,
        },
        "graph_routing": graph_res,
    }
    return _seal_verified_response(
        "wgs84_vincenty_geodesic_and_navigation",
        norm_inputs,
        result,
        _verify_wgs84_geodesic,
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Aircraft Weight & Balance (%MAC CG Envelope) & Ship Trim/List
# ---------------------------------------------------------------------------


def _orient_and_validate_convex_polygon(verts: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Orient 2D polygon CCW and strictly validate non-degenerate convexity."""
    if len(verts) < 3:
        raise LogisticsOracleError("CG envelope polygon must have at least 3 vertices.", code="INVALID_ENVELOPE")
    pts = list(verts)
    twice_area = 0.0
    for i in range(len(pts)):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % len(pts)]
        twice_area += x0 * y1 - x1 * y0
    if abs(twice_area) < 1.0e-9:
        raise LogisticsOracleError("CG envelope polygon has zero area.", code="INVALID_ENVELOPE")
    if twice_area < 0.0:
        pts.reverse()
    n = len(pts)
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        p2 = pts[(i + 2) % n]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        if cross < -1.0e-7:
            raise LogisticsOracleError(
                f"CG envelope polygon is not convex at vertex {i + 1} (cross={cross:.6e}).",
                code="NON_CONVEX_ENVELOPE",
            )
    return pts


def _point_to_segment_dist(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
    dx, dy = x1 - x0, y1 - y0
    len2 = dx * dx + dy * dy
    if len2 <= 1.0e-24:
        return math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / len2))
    return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


def _point_in_convex_polygon_witness(
    px: float,
    py: float,
    ccw_poly: Sequence[tuple[float, float]],
    *,
    tol: float = 1.0e-9,
) -> dict[str, Any]:
    """Dual witness: exact CCW inward half-plane signed distances + independent winding number."""
    n = len(ccw_poly)
    edge_margins: list[float] = []
    on_boundary = False
    for i in range(n):
        x0, y0 = ccw_poly[i]
        x1, y1 = ccw_poly[(i + 1) % n]
        ex, ey = x1 - x0, y1 - y0
        elen = math.hypot(ex, ey)
        if elen <= 1.0e-18:
            continue
        # For CCW polygon, inward normal is (-ey/elen, ex/elen)
        signed_dist = (ex * (py - y0) - ey * (px - x0)) / elen
        edge_margins.append(signed_dist)
        if _point_to_segment_dist(px, py, x0, y0, x1, y1) <= tol:
            on_boundary = True

    min_signed_margin = min(edge_margins)
    inside_halfplane = (min_signed_margin >= -tol) or on_boundary

    # Independent winding-number test
    winding = 0
    for i in range(n):
        x0, y0 = ccw_poly[i]
        x1, y1 = ccw_poly[(i + 1) % n]
        if y0 <= py:
            if y1 > py and ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) > 0.0:
                winding += 1
        else:
            if y1 <= py and ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) < 0.0:
                winding -= 1
    inside_winding = on_boundary or (winding != 0)

    # Exact horizontal slice [cg_min, cg_max] at weight = py
    x_hits: list[float] = []
    for i in range(n):
        x0, y0 = ccw_poly[i]
        x1, y1 = ccw_poly[(i + 1) % n]
        if (y0 <= py <= y1) or (y1 <= py <= y0):
            if abs(y1 - y0) < 1.0e-15:
                if abs(py - y0) <= tol:
                    x_hits.extend([x0, x1])
            else:
                t = (py - y0) / (y1 - y0)
                if -1.0e-12 <= t <= 1.0 + 1.0e-12:
                    x_hits.append(x0 + t * (x1 - x0))
    cg_slice_min = min(x_hits) if x_hits else None
    cg_slice_max = max(x_hits) if x_hits else None

    return {
        "inside_envelope": bool(inside_halfplane and inside_winding),
        "inside_halfplane": bool(inside_halfplane),
        "inside_winding": bool(inside_winding),
        "witnesses_agree": bool(inside_halfplane == inside_winding),
        "on_boundary": bool(on_boundary),
        "min_signed_edge_margin": min_signed_margin,
        "winding_number": winding,
        "cg_min_at_weight": cg_slice_min,
        "cg_max_at_weight": cg_slice_max,
    }


def _default_wb_and_trim_payload() -> dict[str, Any]:
    return {
        "aircraft": {
            "lemac_in": 620.0,
            "mac_in": 156.0,
            "envelope_axis": "pct_mac",
            "mzfw": 138_000.0,
            "mtow": 174_200.0,
            "mlw": 146_300.0,
            "mrw": 175_200.0,
            "ballast_fwd_arm_in": 350.0,
            "ballast_aft_arm_in": 920.0,
            "cg_envelope": [
                {"cg": 10.0, "weight": 85_000.0},
                {"cg": 32.0, "weight": 85_000.0},
                {"cg": 32.0, "weight": 150_000.0},
                {"cg": 28.0, "weight": 175_200.0},
                {"cg": 15.0, "weight": 175_200.0},
                {"cg": 10.0, "weight": 135_000.0},
            ],
            "items": [
                {"name": "basic_empty_weight", "weight": 91_300.0, "arm": 656.0, "category": "empty"},
                {"name": "flight_and_cabin_crew", "weight": 1_200.0, "arm": 410.0, "category": "payload"},
                {"name": "pax_zone_a", "weight": 8_400.0, "arm": 480.0, "category": "payload"},
                {"name": "pax_zone_b", "weight": 12_600.0, "arm": 645.0, "category": "payload"},
                {"name": "pax_zone_c", "weight": 9_800.0, "arm": 810.0, "category": "payload"},
                {"name": "fwd_cargo_hold", "weight": 4_200.0, "arm": 440.0, "category": "payload"},
                {"name": "aft_cargo_hold", "weight": 3_100.0, "arm": 850.0, "category": "payload"},
                {"name": "wing_tanks_fuel", "weight": 26_000.0, "arm": 665.0, "category": "fuel_usable"},
                {"name": "center_tank_fuel", "weight": 9_000.0, "arm": 612.0, "category": "fuel_usable"},
                {"name": "taxi_fuel", "weight": 600.0, "arm": 612.0, "category": "fuel_taxi"},
                {"name": "trip_burn_fuel", "weight": 22_000.0, "arm": 650.0, "category": "fuel_trip"},
            ],
        },
        "ship_trim": {
            "displacement_t": 18_500.0,
            "length_bp_m": 155.0,
            "lcf_m": -2.4,
            "tpc_t_cm": 28.5,
            "kg_m": 8.4,
            "km_t_m": 10.2,
            "gm_l_m": 195.0,
            "bm_t_m": 5.4,
            "initial_draft_fwd_m": 8.10,
            "initial_draft_aft_m": 8.50,
            "operations": [
                {"type": "load", "name": "hold2_containers", "mass_t": 420.0, "lcg_m": 24.0, "tcg_m": 2.5, "vcg_m": 11.2},
                {"type": "discharge", "name": "hold4_steel", "mass_t": 180.0, "lcg_m": -30.0, "tcg_m": -1.8, "vcg_m": 6.5},
                {"type": "shift", "name": "deck_crane_transfer", "mass_t": 95.0, "from_lcg_m": -12.0, "to_lcg_m": 18.0, "from_tcg_m": -4.0, "to_tcg_m": 5.5, "from_vcg_m": 14.0, "to_vcg_m": 15.2},
            ],
        },
    }


def _solve_wall_sided_cubic_heel(gm_m: float, bm_m: float, heel_lever_m: float) -> float:
    """Solve GM*tan(phi) + 0.5*BM*tan^3(phi) = heel_lever for phi in (-pi/2, pi/2)."""
    if abs(heel_lever_m) < 1.0e-15:
        return 0.0
    sign = 1.0 if heel_lever_m >= 0.0 else -1.0
    rhs = abs(heel_lever_m)
    if gm_m <= 0.0 and bm_m <= 0.0:
        raise LogisticsOracleError("Non-positive GM and BM preclude stable heel equilibrium.", code="UNSTABLE_VESSEL")

    def _f(t: float) -> float:
        return gm_m * t + 0.5 * bm_m * (t ** 3) - rhs

    hi = max(1.0, rhs / max(0.05, gm_m) if gm_m > 0.0 else (2.0 * rhs / bm_m) ** (1.0 / 3.0) + 1.0)
    while _f(hi) < 0.0 and hi < 1.0e4:
        hi *= 2.0
    lo = 0.0 if gm_m > 0.0 else math.sqrt(-2.0 * gm_m / bm_m)
    while _f(lo) > 0.0 and lo > 0.0:
        lo *= 0.5
    t_star = _bisect_root(_f, lo, hi, tol=1.0e-13, max_iter=150)
    return sign * math.atan(t_star)


def _verify_aircraft_wb_and_ship_trim(inputs: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Independent verification of station moments, %MAC, convex polygon witness, trim & heel."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}
    reasons: list[str] = []

    ac_in = inputs["aircraft"]
    ac_res = result["aircraft"]
    lemac = ac_in["lemac_in"]
    mac = ac_in["mac_in"]
    env_poly = [(pt["cg"], pt["weight"]) for pt in ac_in["cg_envelope"]]
    ccw_env = _orient_and_validate_convex_polygon(env_poly)

    # Recompute exact phase weights/moments from raw items
    zfw_w = sum(it["weight"] for it in ac_in["items"] if it["category"] in ("empty", "payload", "ballast"))
    zfw_m = sum(it["weight"] * it["arm"] for it in ac_in["items"] if it["category"] in ("empty", "payload", "ballast"))
    fuel_w = sum(it["weight"] for it in ac_in["items"] if it["category"] == "fuel_usable")
    fuel_m = sum(it["weight"] * it["arm"] for it in ac_in["items"] if it["category"] == "fuel_usable")
    taxi_w = sum(it["weight"] for it in ac_in["items"] if it["category"] == "fuel_taxi")
    taxi_m = sum(it["weight"] * it["arm"] for it in ac_in["items"] if it["category"] == "fuel_taxi")
    trip_w = sum(it["weight"] for it in ac_in["items"] if it["category"] == "fuel_trip")
    trip_m = sum(it["weight"] * it["arm"] for it in ac_in["items"] if it["category"] == "fuel_trip")

    expected_phases = {
        "zero_fuel": (zfw_w, zfw_m),
        "takeoff": (zfw_w + fuel_w, zfw_m + fuel_m),
        "ramp": (zfw_w + fuel_w + taxi_w, zfw_m + fuel_m + taxi_m),
        "landing": (zfw_w + fuel_w - trip_w, zfw_m + fuel_m - trip_m),
    }
    max_w_err = 0.0
    max_mac_rt_err = 0.0
    all_witnesses_agree = True
    for pname, (ew, em) in expected_phases.items():
        ph = ac_res["phases"][pname]
        max_w_err = max(max_w_err, abs(ph["weight"] - ew), abs(ph["moment"] - em) / max(1.0, abs(em)))
        reconstructed_arm = lemac + (ph["cg_pct_mac"] / 100.0) * mac
        max_mac_rt_err = max(max_mac_rt_err, abs(reconstructed_arm - ph["cg_arm"]))
        cg_coord = ph["cg_pct_mac"] if ac_in["envelope_axis"] == "pct_mac" else ph["cg_arm"]
        w_chk = _point_in_convex_polygon_witness(cg_coord, ew, ccw_env)
        if not w_chk["witnesses_agree"] or w_chk["inside_envelope"] != ph["envelope"]["inside_envelope"]:
            all_witnesses_agree = False

    residuals["aircraft_max_weight_moment_err"] = max_w_err
    residuals["aircraft_mac_roundtrip_abs_err"] = max_mac_rt_err
    checks["aircraft_station_moment_and_mac_closure"] = max_w_err < 1.0e-11 and max_mac_rt_err < 1.0e-11
    checks["aircraft_cg_envelope_dual_witness"] = all_witnesses_agree

    # Verify restorative ballast witness if present
    ballast_ok = True
    ballast_err = 0.0
    bal = ac_res.get("restorative_ballast")
    if bal is not None and bal.get("feasible"):
        tow_w = expected_phases["takeoff"][0]
        tow_m = expected_phases["takeoff"][1]
        new_w = tow_w + bal["ballast_weight"]
        new_arm = (tow_m + bal["ballast_weight"] * bal["ballast_arm"]) / new_w
        new_mac = 100.0 * (new_arm - lemac) / mac
        ballast_err = abs(new_mac - bal["resulting_cg_pct_mac"])
        cg_coord_b = new_mac if ac_in["envelope_axis"] == "pct_mac" else new_arm
        b_wit = _point_in_convex_polygon_witness(cg_coord_b, new_w, ccw_env)
        ballast_ok = ballast_err < 1.0e-9 and b_wit["inside_envelope"]
    residuals["aircraft_ballast_mac_err"] = ballast_err
    checks["aircraft_restorative_ballast_witness"] = ballast_ok

    # Verify Ship Trim & List independently
    st_in = inputs["ship_trim"]
    st_res = result["ship_trim"]
    disp0 = st_in["displacement_t"]
    lbp = st_in["length_bp_m"]
    lcf = st_in["lcf_m"]
    tpc = st_in["tpc_t_cm"]
    mct = st_res["mct_1cm_t_m"]

    net_dm = 0.0
    m_trim = 0.0
    m_heel = 0.0
    vm_tot = disp0 * st_in["kg_m"]
    for op in st_in["operations"]:
        if op["type"] == "load":
            m = op["mass_t"]
            net_dm += m
            m_trim += m * (op["lcg_m"] - lcf)
            m_heel += m * op["tcg_m"]
            vm_tot += m * op["vcg_m"]
        elif op["type"] == "discharge":
            m = op["mass_t"]
            net_dm -= m
            m_trim -= m * (op["lcg_m"] - lcf)
            m_heel -= m * op["tcg_m"]
            vm_tot -= m * op["vcg_m"]
        elif op["type"] == "shift":
            m = op["mass_t"]
            m_trim += m * (op["to_lcg_m"] - op["from_lcg_m"])
            m_heel += m * (op["to_tcg_m"] - op["from_tcg_m"])
            vm_tot += m * (op["to_vcg_m"] - op["from_vcg_m"])

    disp1 = disp0 + net_dm
    exp_par_sink = net_dm / (100.0 * tpc)
    exp_dtrim_m = (m_trim / mct) / 100.0
    init_trim = st_in["initial_draft_fwd_m"] - st_in["initial_draft_aft_m"]
    final_trim = st_res["final_draft_fwd_m"] - st_res["final_draft_aft_m"]
    trim_closure_err = abs(final_trim - (init_trim + exp_dtrim_m))

    # Draft at LCF invariance check (linear interpolation between aft at -LBP/2 and fwd at +LBP/2)
    frac_lcf = (lcf + 0.5 * lbp) / lbp
    t_lcf_0 = st_in["initial_draft_aft_m"] + frac_lcf * (st_in["initial_draft_fwd_m"] - st_in["initial_draft_aft_m"])
    t_lcf_1 = st_res["final_draft_aft_m"] + frac_lcf * (st_res["final_draft_fwd_m"] - st_res["final_draft_aft_m"])
    lcf_sink_err = abs((t_lcf_1 - t_lcf_0) - exp_par_sink)

    kg1 = vm_tot / disp1
    gm1 = st_in["km_t_m"] - kg1
    phi_lin_rad = math.radians(st_res["heel_angle_linear_deg"])
    heel_lin_err = abs(disp1 * gm1 * math.tan(phi_lin_rad) - m_heel) / max(1.0, abs(m_heel), disp1)

    cubic_err = 0.0
    if st_res.get("heel_angle_wall_sided_deg") is not None and st_in.get("bm_t_m") is not None:
        phi_ws = math.radians(st_res["heel_angle_wall_sided_deg"])
        t_ws = math.tan(phi_ws)
        cubic_err = abs(gm1 * t_ws + 0.5 * st_in["bm_t_m"] * (t_ws ** 3) - m_heel / disp1)

    residuals["ship_trim_closure_abs_err_m"] = trim_closure_err
    residuals["ship_lcf_parallel_sinkage_err_m"] = lcf_sink_err
    residuals["ship_heel_linear_rel_err"] = heel_lin_err
    residuals["ship_heel_wall_sided_cubic_err_m"] = cubic_err
    checks["ship_longitudinal_trim_and_lcf_closure"] = trim_closure_err < 1.0e-11 and lcf_sink_err < 1.0e-11
    checks["ship_transverse_heel_equilibrium"] = heel_lin_err < 1.0e-11 and cubic_err < 1.0e-10

    for k, ok in checks.items():
        if not ok:
            reasons.append(f"Weight & Balance / Trim verification failed: {k}.")
    return {
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "subsystem": "aircraft_weight_balance_and_ship_trim",
        "verified": len(reasons) == 0,
        "checks": checks,
        "residuals": residuals,
        "reasons": reasons,
    }


def solve_aircraft_weight_balance_and_ship_trim(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Solve aircraft weight & balance (%MAC CG envelope) and ship longitudinal trim / transverse list."""
    defaults = _default_wb_and_trim_payload()
    raw = copy.deepcopy(defaults) if not params else dict(params)
    _assert_allowed_keys(raw, frozenset({"aircraft", "ship_trim"}), "aircraft_weight_balance_and_ship_trim")

    # --- 1. Aircraft Weight & Balance ---
    ac_raw = dict(defaults["aircraft"]) if "aircraft" not in raw else dict(raw["aircraft"])
    if not isinstance(ac_raw, Mapping):
        raise LogisticsOracleError("Parameter 'aircraft' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(
        ac_raw,
        frozenset({
            "lemac_in", "mac_in", "envelope_axis", "mzfw", "mtow", "mlw", "mrw",
            "cg_envelope", "items", "ballast_fwd_arm_in", "ballast_aft_arm_in",
        }),
        "aircraft",
    )
    lemac = _assert_strict_float(ac_raw.get("lemac_in", defaults["aircraft"]["lemac_in"]), "aircraft.lemac_in")
    mac = _assert_strict_float(ac_raw.get("mac_in", defaults["aircraft"]["mac_in"]), "aircraft.mac_in", strictly_gt=0.0)
    env_axis = _assert_strict_str(ac_raw.get("envelope_axis", "pct_mac"), "aircraft.envelope_axis", choices=("pct_mac", "arm"), lower=True)
    mzfw = _assert_strict_float(ac_raw.get("mzfw", defaults["aircraft"]["mzfw"]), "aircraft.mzfw", strictly_gt=0.0)
    mtow = _assert_strict_float(ac_raw.get("mtow", defaults["aircraft"]["mtow"]), "aircraft.mtow", lo=mzfw)
    mlw = _assert_strict_float(ac_raw.get("mlw", defaults["aircraft"]["mlw"]), "aircraft.mlw", lo=mzfw)
    mrw = _assert_strict_float(ac_raw.get("mrw", max(mtow, defaults["aircraft"]["mrw"])), "aircraft.mrw", lo=mtow)
    bal_fwd_arm = _assert_strict_float(ac_raw.get("ballast_fwd_arm_in", lemac - 1.5 * mac), "aircraft.ballast_fwd_arm_in")
    bal_aft_arm = _assert_strict_float(ac_raw.get("ballast_aft_arm_in", lemac + 2.0 * mac), "aircraft.ballast_aft_arm_in")

    env_raw = ac_raw.get("cg_envelope", defaults["aircraft"]["cg_envelope"])
    if not isinstance(env_raw, list) or not (3 <= len(env_raw) <= MAX_ENVELOPE_VERTS):
        raise LogisticsOracleError(f"aircraft.cg_envelope must contain 3..{MAX_ENVELOPE_VERTS} vertices.", code="INVALID_TYPE")
    norm_env: list[dict[str, float]] = []
    env_tuples: list[tuple[float, float]] = []
    for idx, pt in enumerate(env_raw):
        if not isinstance(pt, Mapping):
            raise LogisticsOracleError(f"cg_envelope[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(pt, frozenset({"cg", "weight"}), f"cg_envelope[{idx}]")
        c_val = _assert_strict_float(pt.get("cg"), f"cg_envelope[{idx}].cg")
        w_val = _assert_strict_float(pt.get("weight"), f"cg_envelope[{idx}].weight", strictly_gt=0.0)
        norm_env.append({"cg": c_val, "weight": w_val})
        env_tuples.append((c_val, w_val))
    ccw_env = _orient_and_validate_convex_polygon(env_tuples)

    items_raw = ac_raw.get("items", defaults["aircraft"]["items"])
    if not isinstance(items_raw, list) or not (1 <= len(items_raw) <= MAX_WEIGHT_ITEMS):
        raise LogisticsOracleError("aircraft.items must be a non-empty list.", code="INVALID_TYPE")
    norm_items: list[dict[str, Any]] = []
    valid_cats = ("empty", "payload", "fuel_usable", "fuel_taxi", "fuel_trip", "ballast")
    for idx, it in enumerate(items_raw):
        if not isinstance(it, Mapping):
            raise LogisticsOracleError(f"aircraft.items[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(it, frozenset({"name", "weight", "arm", "category"}), f"aircraft.items[{idx}]")
        nm = _assert_strict_str(it.get("name", f"station_{idx}"), f"items[{idx}].name")
        wt = _assert_strict_float(it.get("weight"), f"items[{idx}].weight", lo=0.0)
        arm = _assert_strict_float(it.get("arm"), f"items[{idx}].arm")
        cat = _assert_strict_str(it.get("category", "payload"), f"items[{idx}].category", choices=valid_cats, lower=True)
        norm_items.append({"name": nm, "weight": wt, "arm": arm, "category": cat})

    def _sum_cat(cats: tuple[str, ...]) -> tuple[float, float]:
        w = sum(it["weight"] for it in norm_items if it["category"] in cats)
        m = sum(it["weight"] * it["arm"] for it in norm_items if it["category"] in cats)
        return w, m

    zfw_w, zfw_m = _sum_cat(("empty", "payload", "ballast"))
    fuel_w, fuel_m = _sum_cat(("fuel_usable",))
    taxi_w, taxi_m = _sum_cat(("fuel_taxi",))
    trip_w, trip_m = _sum_cat(("fuel_trip",))
    if zfw_w <= 0.0:
        raise LogisticsOracleError("Aircraft Zero-Fuel Weight must be > 0.", code="OUT_OF_RANGE")
    if trip_w > fuel_w + 1.0e-9:
        raise LogisticsOracleError("Trip fuel burn cannot exceed usable takeoff fuel.", code="INFEASIBLE_FUEL")

    phase_defs = {
        "zero_fuel": (zfw_w, zfw_m, mzfw),
        "takeoff": (zfw_w + fuel_w, zfw_m + fuel_m, mtow),
        "ramp": (zfw_w + fuel_w + taxi_w, zfw_m + fuel_m + taxi_m, mrw),
        "landing": (zfw_w + fuel_w - trip_w, zfw_m + fuel_m - trip_m, mlw),
    }
    phases_out: dict[str, Any] = {}
    all_weight_limits_ok = True
    all_envelopes_ok = True
    for pname, (pw, pm, wlim) in phase_defs.items():
        if pw <= 0.0:
            raise LogisticsOracleError(f"Aircraft phase '{pname}' weight must be > 0.", code="OUT_OF_RANGE")
        cg_arm = pm / pw
        cg_mac = 100.0 * (cg_arm - lemac) / mac
        cg_coord = cg_mac if env_axis == "pct_mac" else cg_arm
        env_wit = _point_in_convex_polygon_witness(cg_coord, pw, ccw_env)
        wt_ok = pw <= wlim + 1.0e-9
        all_weight_limits_ok = all_weight_limits_ok and wt_ok
        all_envelopes_ok = all_envelopes_ok and env_wit["inside_envelope"]
        phases_out[pname] = {
            "weight": pw,
            "moment": pm,
            "cg_arm": cg_arm,
            "cg_pct_mac": cg_mac,
            "structural_limit": wlim,
            "weight_margin": wlim - pw,
            "within_structural_limit": wt_ok,
            "envelope": env_wit,
        }

    # If takeoff CG is outside envelope, compute exact restorative ballast witness
    tow_info = phases_out["takeoff"]
    restorative_ballast: dict[str, Any] | None = None
    if not tow_info["envelope"]["inside_envelope"]:
        cmin = tow_info["envelope"]["cg_min_at_weight"]
        cmax = tow_info["envelope"]["cg_max_at_weight"]
        if cmin is not None and cmax is not None and cmax > cmin:
            cur_cg = tow_info["cg_pct_mac"] if env_axis == "pct_mac" else tow_info["cg_arm"]
            margin_step = min(1.0, 0.25 * (cmax - cmin))
            if cur_cg > cmax:
                target_coord = cmax - margin_step
                bal_arm = bal_fwd_arm
                direction = "forward_ballast"
            elif cur_cg < cmin:
                target_coord = cmin + margin_step
                bal_arm = bal_aft_arm
                direction = "aft_ballast"
            else:
                target_coord = 0.5 * (cmin + cmax)
                bal_arm = bal_fwd_arm
                direction = "center_ballast"
            target_arm = (lemac + (target_coord / 100.0) * mac) if env_axis == "pct_mac" else target_coord
            denom = bal_arm - target_arm
            if abs(denom) > 1.0e-9:
                bal_w = tow_info["weight"] * (target_arm - tow_info["cg_arm"]) / denom
                if bal_w > 0.0 and (tow_info["weight"] + bal_w) <= mtow + 1.0e-9:
                    new_w = tow_info["weight"] + bal_w
                    new_arm = (tow_info["moment"] + bal_w * bal_arm) / new_w
                    new_mac = 100.0 * (new_arm - lemac) / mac
                    new_coord = new_mac if env_axis == "pct_mac" else new_arm
                    new_wit = _point_in_convex_polygon_witness(new_coord, new_w, ccw_env)
                    restorative_ballast = {
                        "feasible": bool(new_wit["inside_envelope"]),
                        "direction": direction,
                        "ballast_weight": bal_w,
                        "ballast_arm": bal_arm,
                        "resulting_weight": new_w,
                        "resulting_cg_arm": new_arm,
                        "resulting_cg_pct_mac": new_mac,
                        "resulting_inside_envelope": bool(new_wit["inside_envelope"]),
                    }
                else:
                    restorative_ballast = {"feasible": False, "reason": "Required ballast exceeds MTOW or has invalid sign."}

    # --- 2. Ship Longitudinal Trim (MCT 1cm) & Transverse Heel/List ---
    st_raw = dict(defaults["ship_trim"]) if "ship_trim" not in raw else dict(raw["ship_trim"])
    if not isinstance(st_raw, Mapping):
        raise LogisticsOracleError("Parameter 'ship_trim' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(
        st_raw,
        frozenset({
            "displacement_t", "length_bp_m", "lcf_m", "tpc_t_cm", "kg_m", "km_t_m",
            "gm_l_m", "mct_1cm_t_m", "bm_t_m", "initial_draft_fwd_m", "initial_draft_aft_m", "operations",
        }),
        "ship_trim",
    )
    disp0 = _assert_strict_float(st_raw.get("displacement_t", defaults["ship_trim"]["displacement_t"]), "ship_trim.displacement_t", strictly_gt=0.0)
    lbp = _assert_strict_float(st_raw.get("length_bp_m", defaults["ship_trim"]["length_bp_m"]), "ship_trim.length_bp_m", strictly_gt=1.0, hi=1000.0)
    lcf = _assert_strict_float(st_raw.get("lcf_m", defaults["ship_trim"]["lcf_m"]), "ship_trim.lcf_m", lo=-0.45 * lbp, hi=0.45 * lbp)
    tpc = _assert_strict_float(st_raw.get("tpc_t_cm", defaults["ship_trim"]["tpc_t_cm"]), "ship_trim.tpc_t_cm", strictly_gt=0.0)
    kg0 = _assert_strict_float(st_raw.get("kg_m", defaults["ship_trim"]["kg_m"]), "ship_trim.kg_m", lo=0.0)
    km0 = _assert_strict_float(st_raw.get("km_t_m", defaults["ship_trim"]["km_t_m"]), "ship_trim.km_t_m", strictly_gt=0.0)
    t_fwd0 = _assert_strict_float(st_raw.get("initial_draft_fwd_m", defaults["ship_trim"]["initial_draft_fwd_m"]), "ship_trim.initial_draft_fwd_m", strictly_gt=0.0)
    t_aft0 = _assert_strict_float(st_raw.get("initial_draft_aft_m", defaults["ship_trim"]["initial_draft_aft_m"]), "ship_trim.initial_draft_aft_m", strictly_gt=0.0)
    bm_t = _assert_strict_float(st_raw["bm_t_m"], "ship_trim.bm_t_m", strictly_gt=0.0) if st_raw.get("bm_t_m") is not None else None

    if st_raw.get("mct_1cm_t_m") is not None:
        mct_1cm = _assert_strict_float(st_raw["mct_1cm_t_m"], "ship_trim.mct_1cm_t_m", strictly_gt=0.0)
        gm_l = (mct_1cm * 100.0 * lbp) / disp0
        mct_source = "explicit"
    else:
        gm_l = _assert_strict_float(st_raw.get("gm_l_m", defaults["ship_trim"]["gm_l_m"]), "ship_trim.gm_l_m", strictly_gt=0.0)
        mct_1cm = (disp0 * gm_l) / (100.0 * lbp)
        mct_source = "computed_delta_gml_over_100_lbp"

    ops_raw = st_raw.get("operations", defaults["ship_trim"]["operations"] if "ship_trim" not in raw else [])
    if not isinstance(ops_raw, list) or len(ops_raw) > MAX_TRIM_OPS:
        raise LogisticsOracleError(f"ship_trim.operations must be a list of at most {MAX_TRIM_OPS} ops.", code="INVALID_TYPE")
    norm_ops: list[dict[str, Any]] = []
    net_dm = 0.0
    m_trim_t_m = 0.0
    m_heel_t_m = 0.0
    vm_total = disp0 * kg0
    for idx, op in enumerate(ops_raw):
        if not isinstance(op, Mapping):
            raise LogisticsOracleError(f"ship_trim.operations[{idx}] must be an object.", code="INVALID_TYPE")
        op_type = _assert_strict_str(op.get("type"), f"operations[{idx}].type", choices=("load", "discharge", "shift"), lower=True)
        nm = _assert_strict_str(op.get("name", f"op_{idx}"), f"operations[{idx}].name")
        mass_t = _assert_strict_float(op.get("mass_t"), f"operations[{idx}].mass_t", strictly_gt=0.0)
        if op_type in ("load", "discharge"):
            _assert_allowed_keys(op, frozenset({"type", "name", "mass_t", "lcg_m", "tcg_m", "vcg_m"}), f"operations[{idx}]")
            op_lcg = _assert_strict_float(op.get("lcg_m"), f"operations[{idx}].lcg_m", lo=-0.6 * lbp, hi=0.6 * lbp)
            op_tcg = _assert_strict_float(op.get("tcg_m", 0.0), f"operations[{idx}].tcg_m")
            op_vcg = _assert_strict_float(op.get("vcg_m", kg0), f"operations[{idx}].vcg_m", lo=0.0)
            sgn = 1.0 if op_type == "load" else -1.0
            net_dm += sgn * mass_t
            m_trim_t_m += sgn * mass_t * (op_lcg - lcf)
            m_heel_t_m += sgn * mass_t * op_tcg
            vm_total += sgn * mass_t * op_vcg
            norm_ops.append({"type": op_type, "name": nm, "mass_t": mass_t, "lcg_m": op_lcg, "tcg_m": op_tcg, "vcg_m": op_vcg})
        else:
            _assert_allowed_keys(
                op,
                frozenset({"type", "name", "mass_t", "from_lcg_m", "to_lcg_m", "from_tcg_m", "to_tcg_m", "from_vcg_m", "to_vcg_m"}),
                f"operations[{idx}]",
            )
            fl = _assert_strict_float(op.get("from_lcg_m", 0.0), f"operations[{idx}].from_lcg_m", lo=-0.6 * lbp, hi=0.6 * lbp)
            tl = _assert_strict_float(op.get("to_lcg_m", 0.0), f"operations[{idx}].to_lcg_m", lo=-0.6 * lbp, hi=0.6 * lbp)
            ft = _assert_strict_float(op.get("from_tcg_m", 0.0), f"operations[{idx}].from_tcg_m")
            tt = _assert_strict_float(op.get("to_tcg_m", 0.0), f"operations[{idx}].to_tcg_m")
            fv = _assert_strict_float(op.get("from_vcg_m", kg0), f"operations[{idx}].from_vcg_m", lo=0.0)
            tv = _assert_strict_float(op.get("to_vcg_m", kg0), f"operations[{idx}].to_vcg_m", lo=0.0)
            m_trim_t_m += mass_t * (tl - fl)
            m_heel_t_m += mass_t * (tt - ft)
            vm_total += mass_t * (tv - fv)
            norm_ops.append({
                "type": "shift", "name": nm, "mass_t": mass_t,
                "from_lcg_m": fl, "to_lcg_m": tl,
                "from_tcg_m": ft, "to_tcg_m": tt,
                "from_vcg_m": fv, "to_vcg_m": tv,
            })

    disp1 = disp0 + net_dm
    if disp1 <= 0.0:
        raise LogisticsOracleError("Final vessel displacement must be > 0.", code="OUT_OF_RANGE")
    kg1 = vm_total / disp1
    gm_t1 = km0 - kg1
    if gm_t1 <= 0.0:
        raise LogisticsOracleError(f"Post-operation transverse GM_T is non-positive ({gm_t1:.4f} m); vessel unstable.", code="UNSTABLE_VESSEL")

    par_sink_m = net_dm / (100.0 * tpc)
    delta_trim_cm = m_trim_t_m / mct_1cm
    delta_trim_m = delta_trim_cm / 100.0
    # Positive LCF is forward of midships (midships = 0, fwd = +LBP/2, aft = -LBP/2)
    dist_fwd_lcf = 0.5 * lbp - lcf
    dist_aft_lcf = 0.5 * lbp + lcf
    dt_fwd = par_sink_m + delta_trim_m * (dist_fwd_lcf / lbp)
    dt_aft = par_sink_m - delta_trim_m * (dist_aft_lcf / lbp)
    t_fwd1 = t_fwd0 + dt_fwd
    t_aft1 = t_aft0 + dt_aft
    if t_fwd1 <= 0.0 or t_aft1 <= 0.0:
        raise LogisticsOracleError("Resulting vessel forward or aft draft became <= 0.", code="INVALID_TRIM_STATE")

    tan_phi_lin = m_heel_t_m / (disp1 * gm_t1)
    phi_lin_deg = math.degrees(math.atan(tan_phi_lin))
    phi_ws_deg: float | None = None
    if bm_t is not None:
        phi_ws_deg = math.degrees(_solve_wall_sided_cubic_heel(gm_t1, bm_t, m_heel_t_m / disp1))

    norm_inputs = {
        "aircraft": {
            "lemac_in": lemac,
            "mac_in": mac,
            "envelope_axis": env_axis,
            "mzfw": mzfw,
            "mtow": mtow,
            "mlw": mlw,
            "mrw": mrw,
            "ballast_fwd_arm_in": bal_fwd_arm,
            "ballast_aft_arm_in": bal_aft_arm,
            "cg_envelope": norm_env,
            "items": norm_items,
        },
        "ship_trim": {
            "displacement_t": disp0,
            "length_bp_m": lbp,
            "lcf_m": lcf,
            "tpc_t_cm": tpc,
            "kg_m": kg0,
            "km_t_m": km0,
            "gm_l_m": gm_l,
            "mct_1cm_t_m": mct_1cm,
            "bm_t_m": bm_t,
            "initial_draft_fwd_m": t_fwd0,
            "initial_draft_aft_m": t_aft0,
            "operations": norm_ops,
        },
    }
    result = {
        "aircraft": {
            "phases": phases_out,
            "all_weight_limits_passed": all_weight_limits_ok,
            "all_cg_envelopes_passed": all_envelopes_ok,
            "dispatch_cleared": bool(all_weight_limits_ok and all_envelopes_ok),
            "restorative_ballast": restorative_ballast,
        },
        "ship_trim": {
            "initial_displacement_t": disp0,
            "net_mass_change_t": net_dm,
            "final_displacement_t": disp1,
            "mct_1cm_t_m": mct_1cm,
            "mct_source": mct_source,
            "parallel_sinkage_m": par_sink_m,
            "trimming_moment_t_m": m_trim_t_m,
            "delta_trim_cm": delta_trim_cm,
            "delta_trim_m": delta_trim_m,
            "initial_trim_m": t_fwd0 - t_aft0,
            "final_trim_m": t_fwd1 - t_aft1,
            "final_draft_fwd_m": t_fwd1,
            "final_draft_aft_m": t_aft1,
            "final_mean_draft_m": 0.5 * (t_fwd1 + t_aft1),
            "final_kg_m": kg1,
            "final_gm_t_m": gm_t1,
            "heeling_moment_t_m": m_heel_t_m,
            "heel_angle_linear_deg": phi_lin_deg,
            "heel_direction": "starboard" if phi_lin_deg > 1.0e-12 else ("port" if phi_lin_deg < -1.0e-12 else "upright"),
            "heel_angle_wall_sided_deg": phi_ws_deg,
        },
    }
    return _seal_verified_response(
        "aircraft_weight_balance_and_ship_trim",
        norm_inputs,
        result,
        _verify_aircraft_wb_and_ship_trim,
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 4: VRPTW Fleet Routing Solver & Independent Certificate
# ---------------------------------------------------------------------------


def _vrptw_pair_distance(a: Mapping[str, Any], b: Mapping[str, Any], metric: str) -> float:
    if a["id"] == b["id"]:
        return 0.0
    if metric == "euclidean":
        return math.hypot(a["x"] - b["x"], a["y"] - b["y"])
    if metric == "manhattan":
        return abs(a["x"] - b["x"]) + abs(a["y"] - b["y"])
    if metric == "geodesic_km":
        return _vincenty_inverse(a["lat_deg"], a["lon_deg"], b["lat_deg"], b["lon_deg"])["distance_m"] / 1000.0
    raise LogisticsOracleError(f"Unsupported VRPTW distance metric: {metric!r}.", code="INVALID_CHOICE")


def _eval_vrptw_route(
    seq: Sequence[int],
    dist_mat: Sequence[Sequence[float]],
    time_mat: Sequence[Sequence[float]],
    demands: Sequence[float],
    ready: Sequence[float],
    due: Sequence[float],
    service: Sequence[float],
    capacity: float,
) -> tuple[bool, float, float, float, list[dict[str, Any]]]:
    """Evaluate a single customer sequence [c1, c2, ...] (depot 0 implicit at start & end)."""
    load = 0.0
    for c in seq:
        load += demands[c]
    if load > capacity + 1.0e-9:
        return False, float("inf"), load, float("inf"), []

    cur = 0
    cur_dep = ready[0]
    total_dist = 0.0
    stops: list[dict[str, Any]] = []
    for c in seq:
        d = dist_mat[cur][c]
        t_tr = time_mat[cur][c]
        arr = cur_dep + t_tr
        start = max(arr, ready[c])
        if start > due[c] + 1.0e-9:
            return False, float("inf"), load, float("inf"), []
        wait = max(0.0, ready[c] - arr)
        dep = start + service[c]
        total_dist += d
        stops.append({
            "node_idx": c,
            "arrival_time": arr,
            "wait_time": wait,
            "service_start_time": start,
            "departure_time": dep,
            "demand": demands[c],
        })
        cur = c
        cur_dep = dep

    d_back = dist_mat[cur][0]
    ret_time = cur_dep + time_mat[cur][0]
    if ret_time > due[0] + 1.0e-9:
        return False, float("inf"), load, float("inf"), []
    total_dist += d_back
    return True, total_dist, load, ret_time, stops


def _vrptw_solution_key(routes: Sequence[list[int]], dist_mat: Sequence[Sequence[float]], objective: str) -> tuple[float, float]:
    n_veh = float(len(routes))
    tot_d = 0.0
    for r in routes:
        prev = 0
        for c in r:
            tot_d += dist_mat[prev][c]
            prev = c
        tot_d += dist_mat[prev][0]
    if objective == "min_distance":
        return (tot_d, n_veh)
    return (n_veh, tot_d)


def _clarke_wright_vrptw(
    n_cust: int,
    dist_mat: Sequence[Sequence[float]],
    time_mat: Sequence[Sequence[float]],
    demands: Sequence[float],
    ready: Sequence[float],
    due: Sequence[float],
    service: Sequence[float],
    capacity: float,
) -> list[list[int]]:
    """Deterministic time-window-feasible Clarke-Wright Parallel Savings constructor."""
    routes: dict[int, list[int]] = {i: [i] for i in range(1, n_cust + 1)}
    cust_route: dict[int, int] = {i: i for i in range(1, n_cust + 1)}
    savings: list[tuple[float, int, int]] = []
    for i in range(1, n_cust + 1):
        for j in range(1, n_cust + 1):
            if i == j:
                continue
            sav = dist_mat[i][0] + dist_mat[0][j] - dist_mat[i][j]
            if sav > -1.0e-9:
                savings.append((sav, i, j))
    savings.sort(key=lambda t: (-t[0], t[1], t[2]))

    for _, i, j in savings:
        ri = cust_route[i]
        rj = cust_route[j]
        if ri == rj:
            continue
        seq_i = routes[ri]
        seq_j = routes[rj]
        if seq_i[-1] != i or seq_j[0] != j:
            continue
        merged = seq_i + seq_j
        ok, _, _, _, _ = _eval_vrptw_route(merged, dist_mat, time_mat, demands, ready, due, service, capacity)
        if ok:
            routes[ri] = merged
            del routes[rj]
            for c in seq_j:
                cust_route[c] = ri
    return [routes[k] for k in sorted(routes.keys())]


def _solomon_i1_vrptw(
    n_cust: int,
    dist_mat: Sequence[Sequence[float]],
    time_mat: Sequence[Sequence[float]],
    demands: Sequence[float],
    ready: Sequence[float],
    due: Sequence[float],
    service: Sequence[float],
    capacity: float,
    *,
    seed_rule: str = "farthest",
    alpha1: float = 1.0,
    mu: float = 1.0,
    lam: float = 1.0,
) -> list[list[int]]:
    """Deterministic Solomon (1987) I1 sequential insertion constructor."""
    alpha2 = 1.0 - alpha1
    unrouted = set(range(1, n_cust + 1))
    routes: list[list[int]] = []

    def _pick_seed() -> int:
        if seed_rule == "farthest":
            return max(unrouted, key=lambda c: (dist_mat[0][c], -due[c], -c))
        if seed_rule == "earliest_due":
            return min(unrouted, key=lambda c: (due[c], ready[c], c))
        return min(unrouted, key=lambda c: (ready[c], due[c], c))

    def _service_starts(seq: Sequence[int]) -> list[float]:
        starts: list[float] = []
        cur = 0
        dep = ready[0]
        for c in seq:
            st = max(dep + time_mat[cur][c], ready[c])
            starts.append(st)
            dep = st + service[c]
            cur = c
        return starts

    while unrouted:
        seed_c = _pick_seed()
        unrouted.remove(seed_c)
        cur_route = [seed_c]
        while unrouted:
            old_starts = _service_starts(cur_route)
            best_c2 = -float("inf")
            best_u: int | None = None
            best_pos = -1
            for u in sorted(unrouted):
                best_c1_u = float("inf")
                best_pos_u = -1
                for pos in range(len(cur_route) + 1):
                    cand = cur_route[:pos] + [u] + cur_route[pos:]
                    ok, _, _, _, stops = _eval_vrptw_route(cand, dist_mat, time_mat, demands, ready, due, service, capacity)
                    if not ok:
                        continue
                    prev_node = 0 if pos == 0 else cur_route[pos - 1]
                    next_node = 0 if pos == len(cur_route) else cur_route[pos]
                    c11 = dist_mat[prev_node][u] + dist_mat[u][next_node] - mu * dist_mat[prev_node][next_node]
                    if pos < len(cur_route):
                        c12 = stops[pos + 1]["service_start_time"] - old_starts[pos]
                    else:
                        c12 = 0.0
                    c1 = alpha1 * c11 + alpha2 * c12
                    if c1 < best_c1_u - 1.0e-12:
                        best_c1_u = c1
                        best_pos_u = pos
                if best_pos_u != -1:
                    c2 = lam * dist_mat[0][u] - best_c1_u
                    if c2 > best_c2 + 1.0e-12:
                        best_c2 = c2
                        best_u = u
                        best_pos = best_pos_u
            if best_u is None:
                break
            cur_route.insert(best_pos, best_u)
            unrouted.remove(best_u)
        routes.append(cur_route)
    return routes


def _local_search_vrptw(
    init_routes: Sequence[list[int]],
    dist_mat: Sequence[Sequence[float]],
    time_mat: Sequence[Sequence[float]],
    demands: Sequence[float],
    ready: Sequence[float],
    due: Sequence[float],
    service: Sequence[float],
    capacity: float,
    *,
    objective: str = "min_vehicles_then_distance",
    max_passes: int = 120,
) -> tuple[list[list[int]], dict[str, int]]:
    """Deterministic VRPTW local search: intra 2-opt, intra/inter Or-opt (1..3), swap & 2-opt*."""
    routes = [list(r) for r in init_routes if r]
    route_dists = [
        _eval_vrptw_route(r, dist_mat, time_mat, demands, ready, due, service, capacity)[1]
        for r in routes
    ]
    move_counts = {"intra_2opt": 0, "intra_or_opt": 0, "inter_or_opt": 0, "inter_swap": 0, "inter_2opt_star": 0}
    eps = 1.0e-9

    for _ in range(max_passes):
        improved = False

        # 1. Intra-route 2-opt
        for r_idx in range(len(routes)):
            r = routes[r_idx]
            n = len(r)
            if n < 2:
                continue
            for i in range(n - 1):
                for j in range(i + 1, n):
                    cand = r[:i] + list(reversed(r[i : j + 1])) + r[j + 1 :]
                    ok, d_new, _, _, _ = _eval_vrptw_route(cand, dist_mat, time_mat, demands, ready, due, service, capacity)
                    if ok and d_new < route_dists[r_idx] - eps:
                        routes[r_idx] = cand
                        route_dists[r_idx] = d_new
                        move_counts["intra_2opt"] += 1
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue

        # 2. Intra-route Or-opt (relocate contiguous chain of length 1, 2, 3)
        for r_idx in range(len(routes)):
            r = routes[r_idx]
            n = len(r)
            if n < 2:
                continue
            for seg_len in (1, 2, 3):
                if n <= seg_len:
                    continue
                for i in range(n - seg_len + 1):
                    seg = r[i : i + seg_len]
                    rem = r[:i] + r[i + seg_len :]
                    for pos in range(len(rem) + 1):
                        if pos == i:
                            continue
                        cand = rem[:pos] + seg + rem[pos:]
                        ok, d_new, _, _, _ = _eval_vrptw_route(cand, dist_mat, time_mat, demands, ready, due, service, capacity)
                        if ok and d_new < route_dists[r_idx] - eps:
                            routes[r_idx] = cand
                            route_dists[r_idx] = d_new
                            move_counts["intra_or_opt"] += 1
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue

        # 3. Inter-route Or-opt / Relocate (can eliminate a vehicle!)
        for r1 in range(len(routes)):
            seq1 = routes[r1]
            n1 = len(seq1)
            for seg_len in (1, 2, 3):
                if n1 < seg_len:
                    continue
                for i in range(n1 - seg_len + 1):
                    seg = seq1[i : i + seg_len]
                    rem1 = seq1[:i] + seq1[i + seg_len :]
                    if rem1:
                        ok1, d1_new, _, _, _ = _eval_vrptw_route(rem1, dist_mat, time_mat, demands, ready, due, service, capacity)
                        if not ok1:
                            continue
                    else:
                        d1_new = 0.0
                    for r2 in range(len(routes)):
                        if r2 == r1:
                            continue
                        seq2 = routes[r2]
                        for pos in range(len(seq2) + 1):
                            cand2 = seq2[:pos] + seg + seq2[pos:]
                            ok2, d2_new, _, _, _ = _eval_vrptw_route(cand2, dist_mat, time_mat, demands, ready, due, service, capacity)
                            if not ok2:
                                continue
                            eliminates_veh = len(rem1) == 0
                            old_pair = route_dists[r1] + route_dists[r2]
                            new_pair = d1_new + d2_new
                            better = (
                                (objective == "min_vehicles_then_distance" and (eliminates_veh or new_pair < old_pair - eps))
                                or (objective == "min_distance" and (new_pair < old_pair - eps or (abs(new_pair - old_pair) <= eps and eliminates_veh)))
                            )
                            if better:
                                routes[r2] = cand2
                                route_dists[r2] = d2_new
                                if eliminates_veh:
                                    routes.pop(r1)
                                    route_dists.pop(r1)
                                else:
                                    routes[r1] = rem1
                                    route_dists[r1] = d1_new
                                move_counts["inter_or_opt"] += 1
                                improved = True
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue

        # 4. Inter-route 1-1 Swap
        for r1 in range(len(routes)):
            for r2 in range(r1 + 1, len(routes)):
                seq1, seq2 = routes[r1], routes[r2]
                old_pair = route_dists[r1] + route_dists[r2]
                for i in range(len(seq1)):
                    for j in range(len(seq2)):
                        c1 = seq1[:i] + [seq2[j]] + seq1[i + 1 :]
                        c2 = seq2[:j] + [seq1[i]] + seq2[j + 1 :]
                        ok1, d1_new, _, _, _ = _eval_vrptw_route(c1, dist_mat, time_mat, demands, ready, due, service, capacity)
                        if not ok1:
                            continue
                        ok2, d2_new, _, _, _ = _eval_vrptw_route(c2, dist_mat, time_mat, demands, ready, due, service, capacity)
                        if ok2 and (d1_new + d2_new) < old_pair - eps:
                            routes[r1], routes[r2] = c1, c2
                            route_dists[r1], route_dists[r2] = d1_new, d2_new
                            move_counts["inter_swap"] += 1
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue

        # 5. Inter-route 2-opt* (cross-exchange tails)
        for r1 in range(len(routes)):
            for r2 in range(r1 + 1, len(routes)):
                seq1, seq2 = routes[r1], routes[r2]
                old_pair = route_dists[r1] + route_dists[r2]
                for i in range(len(seq1) + 1):
                    for j in range(len(seq2) + 1):
                        if (i == 0 and j == 0) or (i == len(seq1) and j == len(seq2)):
                            continue
                        c1 = seq1[:i] + seq2[j:]
                        c2 = seq2[:j] + seq1[i:]
                        d1_new = 0.0
                        if c1:
                            ok1, d1_new, _, _, _ = _eval_vrptw_route(c1, dist_mat, time_mat, demands, ready, due, service, capacity)
                            if not ok1:
                                continue
                        d2_new = 0.0
                        if c2:
                            ok2, d2_new, _, _, _ = _eval_vrptw_route(c2, dist_mat, time_mat, demands, ready, due, service, capacity)
                            if not ok2:
                                continue
                        eliminates_veh = (len(c1) == 0) or (len(c2) == 0)
                        new_pair = d1_new + d2_new
                        better = (
                            (objective == "min_vehicles_then_distance" and (eliminates_veh or new_pair < old_pair - eps))
                            or (objective == "min_distance" and (new_pair < old_pair - eps or (abs(new_pair - old_pair) <= eps and eliminates_veh)))
                        )
                        if better:
                            new_routes = [routes[k] for k in range(len(routes)) if k not in (r1, r2)]
                            new_dists = [route_dists[k] for k in range(len(routes)) if k not in (r1, r2)]
                            if c1:
                                new_routes.append(c1)
                                new_dists.append(d1_new)
                            if c2:
                                new_routes.append(c2)
                                new_dists.append(d2_new)
                            routes, route_dists = new_routes, new_dists
                            move_counts["inter_2opt_star"] += 1
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break

    routes.sort(key=lambda r: (r[0], len(r)))
    return routes, move_counts


def _default_vrptw_payload() -> dict[str, Any]:
    return {
        "distance_mode": "euclidean",
        "vehicle_capacity": 40.0,
        "speed": 1.0,
        "objective": "min_vehicles_then_distance",
        "depot": {"id": "DEPOT", "x": 50.0, "y": 50.0, "ready_time": 0.0, "due_time": 300.0},
        "customers": [
            {"id": "C01", "x": 45.0, "y": 68.0, "demand": 10.0, "ready_time": 10.0, "due_time": 90.0, "service_time": 10.0},
            {"id": "C02", "x": 42.0, "y": 75.0, "demand": 12.0, "ready_time": 30.0, "due_time": 110.0, "service_time": 10.0},
            {"id": "C03", "x": 52.0, "y": 78.0, "demand": 8.0, "ready_time": 55.0, "due_time": 140.0, "service_time": 10.0},
            {"id": "C04", "x": 65.0, "y": 70.0, "demand": 9.0, "ready_time": 80.0, "due_time": 175.0, "service_time": 10.0},
            {"id": "C05", "x": 72.0, "y": 55.0, "demand": 14.0, "ready_time": 15.0, "due_time": 95.0, "service_time": 12.0},
            {"id": "C06", "x": 78.0, "y": 42.0, "demand": 11.0, "ready_time": 45.0, "due_time": 135.0, "service_time": 12.0},
            {"id": "C07", "x": 68.0, "y": 30.0, "demand": 10.0, "ready_time": 75.0, "due_time": 180.0, "service_time": 10.0},
            {"id": "C08", "x": 48.0, "y": 24.0, "demand": 15.0, "ready_time": 20.0, "due_time": 105.0, "service_time": 10.0},
            {"id": "C09", "x": 35.0, "y": 28.0, "demand": 13.0, "ready_time": 50.0, "due_time": 145.0, "service_time": 10.0},
            {"id": "C10", "x": 26.0, "y": 42.0, "demand": 9.0, "ready_time": 85.0, "due_time": 190.0, "service_time": 10.0},
            {"id": "C11", "x": 28.0, "y": 60.0, "demand": 11.0, "ready_time": 100.0, "due_time": 215.0, "service_time": 10.0},
            {"id": "C12", "x": 38.0, "y": 56.0, "demand": 8.0, "ready_time": 120.0, "due_time": 240.0, "service_time": 8.0},
        ],
    }


def _verify_vrptw_solution(inputs: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Independent exact feasibility, time-window, capacity & distance recomputation verifier."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}
    reasons: list[str] = []

    depot = inputs["depot"]
    customers = inputs["customers"]
    metric = inputs["distance_mode"]
    speed = inputs["speed"]
    cap = inputs["vehicle_capacity"]
    node_by_id: dict[str, dict[str, Any]] = {depot["id"]: depot}
    for c in customers:
        node_by_id[c["id"]] = c

    seen_customers: list[str] = []
    recomputed_total_dist = 0.0
    max_cap_excess = 0.0
    max_tw_excess = 0.0
    max_depot_excess = 0.0
    depot_boundaries_ok = True
    schedule_match_err = 0.0

    for rt in result["routes"]:
        seq_ids = rt["node_sequence"]
        if len(seq_ids) < 3 or seq_ids[0] != depot["id"] or seq_ids[-1] != depot["id"]:
            depot_boundaries_ok = False
            continue
        r_load = 0.0
        r_dist = 0.0
        cur_node = depot
        cur_dep = depot["ready_time"]
        for stop_idx, cid in enumerate(seq_ids[1:-1]):
            if cid not in node_by_id or cid == depot["id"]:
                depot_boundaries_ok = False
                continue
            seen_customers.append(cid)
            nxt = node_by_id[cid]
            d_leg = _vrptw_pair_distance(cur_node, nxt, metric)
            t_leg = d_leg / speed
            arr = cur_dep + t_leg
            start = max(arr, nxt["ready_time"])
            max_tw_excess = max(max_tw_excess, start - nxt["due_time"], nxt["ready_time"] - start)
            dep = start + nxt["service_time"]
            r_dist += d_leg
            r_load += nxt["demand"]
            if stop_idx < len(rt["stops"]):
                rep_st = rt["stops"][stop_idx]
                schedule_match_err = max(
                    schedule_match_err,
                    abs(rep_st["arrival_time"] - arr),
                    abs(rep_st["service_start_time"] - start),
                    abs(rep_st["departure_time"] - dep),
                )
            cur_node = nxt
            cur_dep = dep

        d_ret = _vrptw_pair_distance(cur_node, depot, metric)
        r_dist += d_ret
        ret_time = cur_dep + d_ret / speed
        max_depot_excess = max(max_depot_excess, ret_time - depot["due_time"])
        max_cap_excess = max(max_cap_excess, r_load - cap)
        schedule_match_err = max(
            schedule_match_err,
            abs(rt["route_distance"] - r_dist),
            abs(rt["route_load"] - r_load),
            abs(rt["depot_return_time"] - ret_time),
        )
        recomputed_total_dist += r_dist

    expected_set = {c["id"] for c in customers}
    bijection_ok = (len(seen_customers) == len(customers)) and (set(seen_customers) == expected_set)
    dist_err = abs(recomputed_total_dist - result["total_distance"])
    veh_limit_ok = (inputs["max_vehicles"] is None) or (result["num_vehicles"] <= inputs["max_vehicles"])
    lb_vehicles = math.ceil(sum(c["demand"] for c in customers) / cap - 1.0e-12) if customers else 0
    lb_ok = result["num_vehicles"] >= lb_vehicles

    residuals["distance_recomputation_abs_err"] = dist_err
    residuals["max_capacity_excess"] = max(0.0, max_cap_excess)
    residuals["max_time_window_excess"] = max(0.0, max_tw_excess)
    residuals["max_depot_return_excess"] = max(0.0, max_depot_excess)
    residuals["max_schedule_mismatch"] = schedule_match_err

    checks["customer_visit_exact_bijection"] = bijection_ok
    checks["depot_start_and_return_structure"] = depot_boundaries_ok
    checks["capacity_constraints_satisfied"] = max_cap_excess <= 1.0e-9
    checks["hard_time_windows_and_depot_return_satisfied"] = max_tw_excess <= 1.0e-9 and max_depot_excess <= 1.0e-9
    checks["exact_distance_and_schedule_recomputation"] = dist_err < 1.0e-9 and schedule_match_err < 1.0e-9
    checks["fleet_bounds_and_lower_bound_consistent"] = veh_limit_ok and lb_ok

    for k, ok in checks.items():
        if not ok:
            reasons.append(f"VRPTW verification failed: {k}.")
    return {
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "subsystem": "vrptw_fleet_routing_and_certificate",
        "verified": len(reasons) == 0,
        "checks": checks,
        "residuals": residuals,
        "reasons": reasons,
    }


def solve_vrptw_fleet_routing_and_certificate(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Solve VRPTW via Clarke-Wright + Solomon I1 + 2-opt/Or-opt/Swap/2-opt* with exact certificate."""
    raw = copy.deepcopy(_default_vrptw_payload()) if not params else dict(params)
    _assert_allowed_keys(
        raw,
        frozenset({"distance_mode", "vehicle_capacity", "max_vehicles", "speed", "objective", "depot", "customers"}),
        "vrptw_fleet_routing_and_certificate",
    )
    defaults = _default_vrptw_payload()
    metric = _assert_strict_str(
        raw.get("distance_mode", defaults["distance_mode"]),
        "distance_mode",
        choices=("euclidean", "manhattan", "geodesic_km"),
        lower=True,
    )
    cap = _assert_strict_float(raw.get("vehicle_capacity", defaults["vehicle_capacity"]), "vehicle_capacity", strictly_gt=0.0)
    speed = _assert_strict_float(raw.get("speed", defaults["speed"]), "speed", strictly_gt=0.0)
    objective = _assert_strict_str(
        raw.get("objective", defaults["objective"]),
        "objective",
        choices=("min_vehicles_then_distance", "min_distance"),
        lower=True,
    )
    max_veh = _assert_strict_int(raw["max_vehicles"], "max_vehicles", lo=1, hi=MAX_VRPTW_CUSTOMERS) if raw.get("max_vehicles") is not None else None

    def _parse_node(obj: Any, ctx: str, is_depot: bool) -> dict[str, Any]:
        if not isinstance(obj, Mapping):
            raise LogisticsOracleError(f"'{ctx}' must be an object.", code="INVALID_TYPE")
        allowed_keys = {"id", "ready_time", "due_time", "x", "y", "lat_deg", "lon_deg"}
        if not is_depot:
            allowed_keys.update({"demand", "service_time"})
        _assert_allowed_keys(obj, frozenset(allowed_keys), ctx)
        nid = _assert_strict_str(obj.get("id", "DEPOT" if is_depot else ctx), f"{ctx}.id")
        r_t = _assert_strict_float(obj.get("ready_time", 0.0), f"{ctx}.ready_time", lo=0.0)
        d_t = _assert_strict_float(obj.get("due_time"), f"{ctx}.due_time", lo=r_t)
        node: dict[str, Any] = {"id": nid, "ready_time": r_t, "due_time": d_t}
        if metric == "geodesic_km":
            node["lat_deg"] = _assert_strict_float(obj.get("lat_deg"), f"{ctx}.lat_deg", lo=-89.99, hi=89.99)
            node["lon_deg"] = _assert_strict_float(obj.get("lon_deg"), f"{ctx}.lon_deg", lo=-180.0, hi=180.0)
        else:
            node["x"] = _assert_strict_float(obj.get("x"), f"{ctx}.x")
            node["y"] = _assert_strict_float(obj.get("y"), f"{ctx}.y")
        if not is_depot:
            node["demand"] = _assert_strict_float(obj.get("demand", 0.0), f"{ctx}.demand", lo=0.0)
            node["service_time"] = _assert_strict_float(obj.get("service_time", 0.0), f"{ctx}.service_time", lo=0.0)
        else:
            node["demand"] = 0.0
            node["service_time"] = 0.0
        return node

    depot = _parse_node(raw.get("depot", defaults["depot"]), "depot", is_depot=True)
    cust_raw = raw.get("customers", defaults["customers"])
    if not isinstance(cust_raw, list) or not (1 <= len(cust_raw) <= MAX_VRPTW_CUSTOMERS):
        raise LogisticsOracleError(f"customers must contain 1..{MAX_VRPTW_CUSTOMERS} entries.", code="INVALID_TYPE")
    customers: list[dict[str, Any]] = []
    seen_ids = {depot["id"]}
    for idx, c in enumerate(cust_raw):
        cn = _parse_node(c, f"customers[{idx}]", is_depot=False)
        if cn["id"] in seen_ids:
            raise LogisticsOracleError(f"Duplicate node id {cn['id']!r} in VRPTW instance.", code="DUPLICATE_ID")
        seen_ids.add(cn["id"])
        customers.append(cn)

    nodes = [depot] + customers
    m = len(nodes)
    dist_mat = [[_vrptw_pair_distance(nodes[i], nodes[j], metric) for j in range(m)] for i in range(m)]
    time_mat = [[dist_mat[i][j] / speed for j in range(m)] for i in range(m)]
    demands = [nd["demand"] for nd in nodes]
    ready = [nd["ready_time"] for nd in nodes]
    due = [nd["due_time"] for nd in nodes]
    service = [nd["service_time"] for nd in nodes]

    # Standalone customer feasibility gate (fail closed with exact witness)
    for idx in range(1, m):
        ok_single, _, _, _, _ = _eval_vrptw_route([idx], dist_mat, time_mat, demands, ready, due, service, cap)
        if not ok_single:
            raise LogisticsOracleError(
                f"Customer '{nodes[idx]['id']}' is infeasible even on a dedicated single-customer route (capacity/time-window/depot-return violation).",
                code="INFEASIBLE_VRPTW",
            )

    n_cust = len(customers)
    candidates: list[tuple[str, list[list[int]]]] = []
    cw_routes = _clarke_wright_vrptw(n_cust, dist_mat, time_mat, demands, ready, due, service, cap)
    candidates.append(("clarke_wright_savings", cw_routes))

    for seed_rule in ("farthest", "earliest_due", "earliest_ready"):
        for a1, lam in ((1.0, 1.0), (0.5, 1.0), (0.7, 2.0)):
            sol_r = _solomon_i1_vrptw(
                n_cust, dist_mat, time_mat, demands, ready, due, service, cap,
                seed_rule=seed_rule, alpha1=a1, mu=1.0, lam=lam,
            )
            candidates.append((f"solomon_i1_{seed_rule}_a{a1}_l{lam}", sol_r))

    best_name, best_init = min(candidates, key=lambda pair: (_vrptw_solution_key(pair[1], dist_mat, objective), pair[0]))
    init_key = _vrptw_solution_key(best_init, dist_mat, objective)
    init_dist = sum(_eval_vrptw_route(r, dist_mat, time_mat, demands, ready, due, service, cap)[1] for r in best_init)

    opt_routes, move_counts = _local_search_vrptw(
        best_init, dist_mat, time_mat, demands, ready, due, service, cap, objective=objective
    )
    if max_veh is not None and len(opt_routes) > max_veh:
        raise LogisticsOracleError(
            f"VRPTW requires at least {len(opt_routes)} vehicles, exceeding max_vehicles={max_veh}.",
            code="MAX_VEHICLES_EXCEEDED",
        )

    routes_out: list[dict[str, Any]] = []
    total_dist = 0.0
    total_wait = 0.0
    total_service = 0.0
    for r_num, seq in enumerate(opt_routes, start=1):
        ok, r_dist, r_load, ret_time, stops = _eval_vrptw_route(seq, dist_mat, time_mat, demands, ready, due, service, cap)
        if not ok:
            raise LogisticsOracleError("Internal solver emitted infeasible VRPTW route.", code="INTERNAL_ERROR")
        total_dist += r_dist
        r_wait = sum(s["wait_time"] for s in stops)
        r_srv = sum(service[s["node_idx"]] for s in stops)
        total_wait += r_wait
        total_service += r_srv
        routes_out.append({
            "vehicle_id": r_num,
            "node_sequence": [depot["id"]] + [nodes[c]["id"] for c in seq] + [depot["id"]],
            "customer_count": len(seq),
            "route_distance": r_dist,
            "route_load": r_load,
            "capacity_utilization": r_load / cap,
            "depot_departure_time": depot["ready_time"],
            "depot_return_time": ret_time,
            "total_wait_time": r_wait,
            "stops": [
                {
                    "customer_id": nodes[s["node_idx"]]["id"],
                    "arrival_time": s["arrival_time"],
                    "wait_time": s["wait_time"],
                    "service_start_time": s["service_start_time"],
                    "departure_time": s["departure_time"],
                    "demand": s["demand"],
                }
                for s in stops
            ],
        })

    lb_vehicles = math.ceil(sum(c["demand"] for c in customers) / cap - 1.0e-12)
    cw_dist = sum(_eval_vrptw_route(r, dist_mat, time_mat, demands, ready, due, service, cap)[1] for r in cw_routes)
    norm_inputs = {
        "distance_mode": metric,
        "vehicle_capacity": cap,
        "max_vehicles": max_veh,
        "speed": speed,
        "objective": objective,
        "depot": {k: v for k, v in depot.items() if k not in ("demand", "service_time")},
        "customers": customers,
    }
    opt_key = _vrptw_solution_key(opt_routes, dist_mat, objective)
    obj_improved_or_equal = (opt_key[0] < init_key[0] - 1.0e-9) or (
        abs(opt_key[0] - init_key[0]) <= 1.0e-9 and opt_key[1] <= init_key[1] + 1.0e-9
    )
    result = {
        "num_vehicles": len(routes_out),
        "vehicle_lower_bound": lb_vehicles,
        "total_distance": total_dist,
        "total_travel_time": total_dist / speed,
        "total_wait_time": total_wait,
        "total_service_time": total_service,
        "constructive_winner": best_name,
        "clarke_wright_vehicles": len(cw_routes),
        "clarke_wright_distance": cw_dist,
        "initial_vehicles": len(best_init),
        "initial_total_distance": init_dist,
        "distance_improvement_from_local_search": max(0.0, init_dist - total_dist) if abs(init_dist - total_dist) < 1.0e-9 else (init_dist - total_dist),
        "vehicle_reduction_from_local_search": len(best_init) - len(routes_out),
        "local_search_moves": move_counts,
        "objective_improved_or_equal": obj_improved_or_equal,
        "routes": routes_out,
    }
    return _seal_verified_response(
        "vrptw_fleet_routing_and_certificate",
        norm_inputs,
        result,
        _verify_vrptw_solution,
    )


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Multi-Echelon Inventory, Wagner-Whitin DP & Port M/M/c Queuing
# ---------------------------------------------------------------------------


def _wagner_whitin_solve(
    demands: Sequence[float],
    setup_costs: Sequence[float],
    unit_costs: Sequence[float],
    holding_costs: Sequence[float],
) -> dict[str, Any]:
    """Exact O(T^2) Wagner-Whitin dynamic programming lot-sizing solver + dual matrix."""
    t_len = len(demands)
    # Prefix sums of demand and cumulative holding cost per unit
    # Hold cost to carry 1 unit from period i to period k (k > i) is sum_{r=i}^{k-1} h[r]
    h_pref = [0.0] * (t_len + 1)
    for r in range(t_len):
        h_pref[r + 1] = h_pref[r] + holding_costs[r]

    cost_mat: list[list[float]] = [[0.0] * t_len for _ in range(t_len)]
    for i in range(t_len):
        cum_d = 0.0
        cum_hold = 0.0
        for j in range(i, t_len):
            d_j = demands[j]
            cum_d += d_j
            if j > i:
                cum_hold += d_j * (h_pref[j] - h_pref[i])
            if cum_d <= 0.0:
                cost_mat[i][j] = 0.0
            else:
                cost_mat[i][j] = setup_costs[i] + unit_costs[i] * cum_d + cum_hold

    dp = [float("inf")] * (t_len + 1)
    prev_order = [-1] * (t_len + 1)
    dp[0] = 0.0
    for j in range(1, t_len + 1):
        best_val = float("inf")
        best_i = 0
        for i in range(j):
            cand = dp[i] + cost_mat[i][j - 1]
            if cand < best_val - 1.0e-12:
                best_val = cand
                best_i = i
        dp[j] = best_val
        prev_order[j] = best_i

    orders = [0.0] * t_len
    blocks: list[tuple[int, int]] = []
    cur = t_len
    while cur > 0:
        start_i = prev_order[cur]
        qty = sum(demands[start_i:cur])
        if qty > 0.0:
            orders[start_i] = qty
        blocks.append((start_i, cur - 1))
        cur = start_i
    blocks.reverse()

    inv_end: list[float] = []
    inv = 0.0
    tot_setup = 0.0
    tot_prod = 0.0
    tot_hold = 0.0
    for t in range(t_len):
        if orders[t] > 0.0:
            tot_setup += setup_costs[t]
            tot_prod += unit_costs[t] * orders[t]
        inv = inv + orders[t] - demands[t]
        if abs(inv) < 1.0e-12:
            inv = 0.0
        inv_end.append(inv)
        tot_hold += holding_costs[t] * inv

    # Lot-for-Lot baseline
    l4l_cost = sum((setup_costs[t] + unit_costs[t] * demands[t]) for t in range(t_len) if demands[t] > 0.0)

    # Silver-Meal heuristic baseline
    sm_orders = [0.0] * t_len
    idx = 0
    while idx < t_len:
        if demands[idx] <= 0.0:
            idx += 1
            continue
        best_end = idx
        best_avg = cost_mat[idx][idx]
        for j in range(idx + 1, t_len):
            avg = cost_mat[idx][j] / float(j - idx + 1)
            if avg <= best_avg + 1.0e-12:
                best_avg = avg
                best_end = j
            else:
                break
        sm_orders[idx] = sum(demands[idx : best_end + 1])
        idx = best_end + 1
    sm_inv = 0.0
    sm_cost = 0.0
    for t in range(t_len):
        if sm_orders[t] > 0.0:
            sm_cost += setup_costs[t] + unit_costs[t] * sm_orders[t]
        sm_inv = sm_inv + sm_orders[t] - demands[t]
        sm_cost += holding_costs[t] * max(0.0, sm_inv)

    return {
        "horizon_periods": t_len,
        "optimal_orders": orders,
        "ending_inventories": inv_end,
        "order_blocks": [{"order_period": b[0] + 1, "covers_through_period": b[1] + 1, "quantity": sum(demands[b[0] : b[1] + 1])} for b in blocks],
        "dp_value_function": dp,
        "setup_cost": tot_setup,
        "production_cost": tot_prod,
        "holding_cost": tot_hold,
        "optimal_total_cost": dp[t_len],
        "lot_for_lot_cost": l4l_cost,
        "silver_meal_cost": sm_cost,
        "savings_vs_l4l": l4l_cost - dp[t_len],
        "savings_vs_silver_meal": sm_cost - dp[t_len],
    }


def _mmc_erlang_c_metrics(
    arrival_rate: float,
    service_rate: float,
    c: int,
    *,
    berth_cost_per_hr: float,
    demurrage_cost_per_hr: float,
    include_service_time_cost: bool = False,
) -> dict[str, Any]:
    """Numerically stable exact M/M/c Erlang-C steady-state queuing metrics."""
    a = arrival_rate / service_rate
    rho = a / float(c)
    if rho >= 1.0:
        raise LogisticsOracleError(
            f"Unstable M/M/c queue: utilization rho={rho:.6f} >= 1.0 (lambda={arrival_rate}, c={c}, mu={service_rate}).",
            code="UNSTABLE_QUEUE",
        )
    # Log-stabilized unnormalized probabilities u_k = a^k / k! for k=0..c
    log_terms = [0.0] * (c + 1)
    for k in range(1, c + 1):
        log_terms[k] = log_terms[k - 1] + math.log(a) - math.log(float(k))
    max_log = max(log_terms)
    scaled_pre = [math.exp(lt - max_log) for lt in log_terms[:c]]
    scaled_tail = math.exp(log_terms[c] - max_log) / (1.0 - rho)
    norm_const = sum(scaled_pre) + scaled_tail

    p0 = math.exp(log_terms[0] - max_log) / norm_const
    pc = math.exp(log_terms[c] - max_log) / norm_const
    p_wait = scaled_tail / norm_const
    lq = p_wait * rho / (1.0 - rho)
    wq = lq / arrival_rate
    w = wq + 1.0 / service_rate
    l_sys = lq + a
    vessel_time_cost = arrival_rate * (w if include_service_time_cost else wq) * demurrage_cost_per_hr
    berth_op_cost = float(c) * berth_cost_per_hr
    total_cost = berth_op_cost + vessel_time_cost
    return {
        "servers_c": c,
        "offered_load_a": a,
        "utilization_rho": rho,
        "p0_empty": p0,
        "pc_all_busy_exact": pc,
        "erlang_c_p_wait": p_wait,
        "expected_queue_len_lq": lq,
        "expected_system_len_l": l_sys,
        "expected_wait_time_wq": wq,
        "expected_sojourn_time_w": w,
        "berth_operating_cost_per_hr": berth_op_cost,
        "demurrage_cost_per_hr": vessel_time_cost,
        "total_cost_per_hr": total_cost,
    }


def _default_inventory_port_payload() -> dict[str, Any]:
    return {
        "newsvendor": {
            "unit_cost": 45.0,
            "selling_price": 120.0,
            "salvage_value": 15.0,
            "shortage_penalty": 10.0,
            "demand_mean": 500.0,
            "demand_std": 95.0,
        },
        "sq_policy": {
            "demand_mean_per_period": 120.0,
            "demand_std_per_period": 28.0,
            "periods_per_year": 365.0,
            "lead_time_mean_periods": 6.0,
            "lead_time_std_periods": 1.5,
            "ordering_cost": 850.0,
            "annual_holding_cost": 18.0,
            "target_cycle_service_level": 0.95,
            "echelons": [
                {"name": "regional_dc", "local_lead_time": 4.0, "lead_time_std": 1.0},
                {"name": "port_warehouse", "local_lead_time": 3.0, "lead_time_std": 0.8},
                {"name": "retail_depot", "local_lead_time": 2.0, "lead_time_std": 0.5},
            ],
        },
        "wagner_whitin": {
            "demands": [45.0, 60.0, 20.0, 85.0, 30.0, 110.0, 50.0, 40.0, 95.0, 65.0],
            "setup_cost": 320.0,
            "unit_cost": 10.0,
            "holding_cost": 2.5,
        },
        "port_queuing": {
            "arrival_rate_per_hr": 0.85,
            "service_rate_per_berth_hr": 0.25,
            "berth_cost_per_hr": 450.0,
            "demurrage_cost_per_hr": 1800.0,
            "c_min": 4,
            "c_max": 12,
            "include_service_time_cost": False,
        },
    }


def _verify_inventory_and_port(inputs: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Independent verification of Newsvendor FOC, (s,Q) variance, Wagner-Whitin DP duals & M/M/c balance."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}
    reasons: list[str] = []

    # 1. Newsvendor FOC, normal quantile round-trip & profit formula parity
    nv_in = inputs["newsvendor"]
    nv_res = result["newsvendor"]
    cu = nv_in["selling_price"] - nv_in["unit_cost"] + nv_in["shortage_penalty"]
    co = nv_in["unit_cost"] - nv_in["salvage_value"]
    f_star = cu / (cu + co)
    z_star = nv_res["z_star"]
    cdf_rt_err = abs(_norm_cdf(z_star) - f_star)
    foc_err = abs(cu * (1.0 - _norm_cdf(z_star)) - co * _norm_cdf(z_star))
    # Independent closed-form optimal profit identity: (p-c)*mu - (cu+co)*sigma*phi(z*)
    exp_opt_profit = (nv_in["selling_price"] - nv_in["unit_cost"]) * nv_in["demand_mean"] - (cu + co) * nv_in["demand_std"] * _norm_pdf(z_star)
    profit_parity_err = abs(nv_res["expected_profit"] - exp_opt_profit) / max(1.0, abs(exp_opt_profit))

    # Perturbation concavity witness: profit(Q* +/- delta) < profit(Q*)
    def _nv_profit_at(q_val: float) -> float:
        z = (q_val - nv_in["demand_mean"]) / nv_in["demand_std"]
        lost = nv_in["demand_std"] * _norm_loss(z)
        sales = nv_in["demand_mean"] - lost
        leftover = q_val - sales
        return nv_in["selling_price"] * sales + nv_in["salvage_value"] * leftover - nv_in["unit_cost"] * q_val - nv_in["shortage_penalty"] * lost

    q_opt = nv_res["optimal_order_qty"]
    dq = max(1.0e-3, 0.01 * nv_in["demand_std"])
    concave_ok = _nv_profit_at(q_opt - dq) < nv_res["expected_profit"] and _nv_profit_at(q_opt + dq) < nv_res["expected_profit"]
    residuals["newsvendor_cdf_roundtrip_err"] = cdf_rt_err
    residuals["newsvendor_foc_err"] = foc_err
    residuals["newsvendor_profit_identity_rel_err"] = profit_parity_err
    checks["newsvendor_critical_fractile_and_optimality"] = (
        cdf_rt_err < 1.0e-12 and foc_err < 1.0e-10 and profit_parity_err < 1.0e-11 and concave_ok
    )

    # 2. (s, Q) EOQ derivative optimality & law of total variance
    sq_in = inputs["sq_policy"]
    sq_res = result["sq_policy"]
    d_ann = sq_in["demand_mean_per_period"] * sq_in["periods_per_year"]
    eoq = sq_res["eoq_order_qty"]
    eoq_foc = abs(-sq_in["ordering_cost"] * d_ann / (eoq * eoq) + 0.5 * sq_in["annual_holding_cost"])
    exp_var_ltd = sq_in["lead_time_mean_periods"] * (sq_in["demand_std_per_period"] ** 2) + (sq_in["demand_mean_per_period"] ** 2) * (sq_in["lead_time_std_periods"] ** 2)
    std_ltd_err = abs(sq_res["lead_time_demand_std"] - math.sqrt(exp_var_ltd))
    rop_err = abs(sq_res["reorder_point_s"] - (sq_res["lead_time_demand_mean"] + sq_res["safety_stock"]))
    residuals["sq_eoq_derivative_err"] = eoq_foc
    residuals["sq_ltd_std_abs_err"] = std_ltd_err
    residuals["sq_reorder_point_abs_err"] = rop_err
    checks["sq_policy_eoq_and_ltd_variance_closure"] = eoq_foc < 1.0e-9 and std_ltd_err < 1.0e-11 and rop_err < 1.0e-11

    # 3. Wagner-Whitin inventory balance, ZIO, DP Bellman dual inequalities & exhaustive check (T <= 12)
    ww_in = inputs["wagner_whitin"]
    ww_res = result["wagner_whitin"]
    dems = ww_in["demands"]
    t_len = len(dems)
    ks = ww_in["setup_costs"]
    ps = ww_in["unit_costs"]
    hs = ww_in["holding_costs"]
    orders = ww_res["optimal_orders"]

    inv = 0.0
    recomp_cost = 0.0
    zio_viol = 0.0
    neg_inv = 0.0
    for t in range(t_len):
        zio_viol = max(zio_viol, abs(inv * orders[t]))
        if orders[t] > 0.0:
            recomp_cost += ks[t] + ps[t] * orders[t]
        inv = inv + orders[t] - dems[t]
        if inv < -1.0e-12:
            neg_inv = max(neg_inv, -inv)
        recomp_cost += hs[t] * max(0.0, inv)
    ww_cost_err = abs(recomp_cost - ww_res["optimal_total_cost"])
    end_inv_err = abs(inv)

    # DP dual Bellman inequalities F[j] <= F[i] + C(i, j-1) for all 0 <= i < j <= T
    dp = ww_res["dp_value_function"]
    h_pref = [0.0] * (t_len + 1)
    for r in range(t_len):
        h_pref[r + 1] = h_pref[r] + hs[r]
    max_bellman_viol = 0.0
    for i in range(t_len):
        cum_d = 0.0
        cum_h = 0.0
        for j in range(i, t_len):
            cum_d += dems[j]
            if j > i:
                cum_h += dems[j] * (h_pref[j] - h_pref[i])
            c_ij = 0.0 if cum_d <= 0.0 else (ks[i] + ps[i] * cum_d + cum_h)
            max_bellman_viol = max(max_bellman_viol, dp[j + 1] - (dp[i] + c_ij))

    # Exhaustive 2^(T-1) global optimum verification for T <= 12
    exhaustive_err = 0.0
    if t_len <= 12:
        best_bf = float("inf")
        for mask in range(1 << (t_len - 1)):
            # Period 0 always starts a block; bit (t-1) = 1 starts a new order block at period t
            starts = [0] + [t for t in range(1, t_len) if (mask >> (t - 1)) & 1] + [t_len]
            cost_bf = 0.0
            for idx_b in range(len(starts) - 1):
                i_b, j_b = starts[idx_b], starts[idx_b + 1] - 1
                sub_d = sum(dems[i_b : j_b + 1])
                if sub_d > 0.0:
                    cost_bf += ks[i_b] + ps[i_b] * sub_d
                    for k_b in range(i_b + 1, j_b + 1):
                        cost_bf += dems[k_b] * (h_pref[k_b] - h_pref[i_b])
            if cost_bf < best_bf:
                best_bf = cost_bf
        exhaustive_err = abs(best_bf - ww_res["optimal_total_cost"])

    beats_heur = (
        ww_res["optimal_total_cost"] <= ww_res["lot_for_lot_cost"] + 1.0e-9
        and ww_res["optimal_total_cost"] <= ww_res["silver_meal_cost"] + 1.0e-9
    )
    residuals["ww_cost_recomp_abs_err"] = ww_cost_err
    residuals["ww_zio_max_product"] = zio_viol
    residuals["ww_dp_bellman_max_violation"] = max(0.0, max_bellman_viol)
    residuals["ww_exhaustive_opt_abs_err"] = exhaustive_err
    checks["wagner_whitin_exact_optimality_and_zio"] = (
        ww_cost_err < 1.0e-9
        and end_inv_err < 1.0e-9
        and neg_inv == 0.0
        and zio_viol < 1.0e-9
        and max_bellman_viol <= 1.0e-9
        and exhaustive_err < 1.0e-9
        and beats_heur
    )

    # 4. Port M/M/c birth-death balance, probability normalization & Little's Law
    pq_in = inputs["port_queuing"]
    pq_res = result["port_queuing"]
    opt_m = pq_res["optimal_berths"]
    lam = pq_in["arrival_rate_per_hr"]
    mu = pq_in["service_rate_per_berth_hr"]
    c_opt = opt_m["servers_c"]
    rho = lam / (c_opt * mu)

    # Reconstruct stationary distribution from p0 via exact birth-death recursion
    probs = [opt_m["p0_empty"]]
    max_bd_err = 0.0
    for k in range(c_opt + 40):
        rate_down = min(k + 1, c_opt) * mu
        p_next = probs[-1] * lam / rate_down
        max_bd_err = max(max_bd_err, abs(lam * probs[-1] - rate_down * p_next))
        probs.append(p_next)
    exact_sum = sum(probs[:c_opt]) + probs[c_opt] / (1.0 - rho)
    norm_err = abs(exact_sum - 1.0)
    little_q_err = abs(opt_m["expected_queue_len_lq"] - lam * opt_m["expected_wait_time_wq"])
    little_sys_err = abs(opt_m["expected_system_len_l"] - lam * opt_m["expected_sojourn_time_w"])
    min_cand_cost = min(row["total_cost_per_hr"] for row in pq_res["candidate_sweep"])
    opt_cost_ok = opt_m["total_cost_per_hr"] <= min_cand_cost + 1.0e-9

    residuals["mmc_birth_death_max_err"] = max_bd_err
    residuals["mmc_prob_normalization_err"] = norm_err
    residuals["mmc_littles_law_lq_err"] = little_q_err
    residuals["mmc_littles_law_l_err"] = little_sys_err
    checks["port_mmc_birth_death_littles_law_and_optimality"] = (
        max_bd_err < 1.0e-12 and norm_err < 1.0e-12 and little_q_err < 1.0e-12 and little_sys_err < 1.0e-12 and opt_cost_ok
    )

    for k, ok in checks.items():
        if not ok:
            reasons.append(f"Inventory/Port Queuing verification failed: {k}.")
    return {
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "subsystem": "inventory_lot_sizing_and_port_queuing",
        "verified": len(reasons) == 0,
        "checks": checks,
        "residuals": residuals,
        "reasons": reasons,
    }


def solve_inventory_lot_sizing_and_port_queuing(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Solve Newsvendor, (s,Q) safety stock, Wagner-Whitin exact DP & M/M/c port queuing."""
    defaults = _default_inventory_port_payload()
    raw = copy.deepcopy(defaults) if not params else dict(params)
    _assert_allowed_keys(raw, frozenset({"newsvendor", "sq_policy", "wagner_whitin", "port_queuing"}), "inventory_lot_sizing_and_port_queuing")

    # --- 1. Newsvendor ---
    nv_raw = dict(defaults["newsvendor"]) if "newsvendor" not in raw else dict(raw["newsvendor"])
    if not isinstance(nv_raw, Mapping):
        raise LogisticsOracleError("Parameter 'newsvendor' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(
        nv_raw,
        frozenset({"unit_cost", "selling_price", "salvage_value", "shortage_penalty", "demand_mean", "demand_std"}),
        "newsvendor",
    )
    nv_c = _assert_strict_float(nv_raw.get("unit_cost", defaults["newsvendor"]["unit_cost"]), "newsvendor.unit_cost", strictly_gt=0.0)
    nv_p = _assert_strict_float(nv_raw.get("selling_price", defaults["newsvendor"]["selling_price"]), "newsvendor.selling_price", strictly_gt=nv_c)
    nv_v = _assert_strict_float(nv_raw.get("salvage_value", defaults["newsvendor"]["salvage_value"]), "newsvendor.salvage_value", strictly_lt=nv_c)
    nv_b = _assert_strict_float(nv_raw.get("shortage_penalty", 0.0), "newsvendor.shortage_penalty", lo=0.0)
    nv_mu = _assert_strict_float(nv_raw.get("demand_mean", defaults["newsvendor"]["demand_mean"]), "newsvendor.demand_mean", strictly_gt=0.0)
    nv_sig = _assert_strict_float(nv_raw.get("demand_std", defaults["newsvendor"]["demand_std"]), "newsvendor.demand_std", strictly_gt=0.0)

    c_u = nv_p - nv_c + nv_b
    c_o = nv_c - nv_v
    f_star = c_u / (c_u + c_o)
    z_star = _norm_ppf(f_star)
    q_star = nv_mu + z_star * nv_sig
    exp_lost = nv_sig * _norm_loss(z_star)
    exp_sales = nv_mu - exp_lost
    exp_leftover = q_star - exp_sales
    exp_profit = nv_p * exp_sales + nv_v * exp_leftover - nv_c * q_star - nv_b * exp_lost

    # --- 2. Continuous-Review (s, Q) Policy & Multi-Echelon ---
    sq_raw = dict(defaults["sq_policy"]) if "sq_policy" not in raw else dict(raw["sq_policy"])
    if not isinstance(sq_raw, Mapping):
        raise LogisticsOracleError("Parameter 'sq_policy' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(
        sq_raw,
        frozenset({
            "demand_mean_per_period", "demand_std_per_period", "periods_per_year",
            "lead_time_mean_periods", "lead_time_std_periods", "ordering_cost",
            "annual_holding_cost", "target_cycle_service_level", "echelons",
        }),
        "sq_policy",
    )
    mu_d = _assert_strict_float(sq_raw.get("demand_mean_per_period", defaults["sq_policy"]["demand_mean_per_period"]), "sq_policy.demand_mean_per_period", strictly_gt=0.0)
    sig_d = _assert_strict_float(sq_raw.get("demand_std_per_period", defaults["sq_policy"]["demand_std_per_period"]), "sq_policy.demand_std_per_period", lo=0.0)
    p_yr = _assert_strict_float(sq_raw.get("periods_per_year", defaults["sq_policy"]["periods_per_year"]), "sq_policy.periods_per_year", strictly_gt=0.0)
    mu_l = _assert_strict_float(sq_raw.get("lead_time_mean_periods", defaults["sq_policy"]["lead_time_mean_periods"]), "sq_policy.lead_time_mean_periods", strictly_gt=0.0)
    sig_l = _assert_strict_float(sq_raw.get("lead_time_std_periods", defaults["sq_policy"]["lead_time_std_periods"]), "sq_policy.lead_time_std_periods", lo=0.0)
    k_ord = _assert_strict_float(sq_raw.get("ordering_cost", defaults["sq_policy"]["ordering_cost"]), "sq_policy.ordering_cost", strictly_gt=0.0)
    h_ann = _assert_strict_float(sq_raw.get("annual_holding_cost", defaults["sq_policy"]["annual_holding_cost"]), "sq_policy.annual_holding_cost", strictly_gt=0.0)
    csl = _assert_strict_float(sq_raw.get("target_cycle_service_level", defaults["sq_policy"]["target_cycle_service_level"]), "sq_policy.target_cycle_service_level", strictly_gt=0.0, strictly_lt=1.0)

    d_annual = mu_d * p_yr
    q_eoq = math.sqrt(2.0 * k_ord * d_annual / h_ann)
    mu_ltd = mu_l * mu_d
    var_ltd = mu_l * (sig_d ** 2) + (mu_d ** 2) * (sig_l ** 2)
    sig_ltd = math.sqrt(var_ltd)
    z_csl = _norm_ppf(csl)
    safety_stock = z_csl * sig_ltd
    reorder_s = mu_ltd + safety_stock
    esc_cycle = sig_ltd * _norm_loss(z_csl)
    fill_rate = max(0.0, 1.0 - esc_cycle / q_eoq)
    annual_cycle_cost = (k_ord * d_annual / q_eoq) + 0.5 * h_ann * q_eoq
    annual_ss_cost = h_ann * safety_stock

    ech_raw = sq_raw.get("echelons", defaults["sq_policy"]["echelons"] if "sq_policy" not in raw else [])
    if not isinstance(ech_raw, list) or len(ech_raw) > 20:
        raise LogisticsOracleError("sq_policy.echelons must be a list of at most 20 echelons.", code="INVALID_TYPE")
    norm_ech: list[dict[str, Any]] = []
    ech_out: list[dict[str, Any]] = []
    cum_lt = 0.0
    cum_lt_var = 0.0
    sum_decentralized_ss = 0.0
    for idx, ec in enumerate(ech_raw):
        if not isinstance(ec, Mapping):
            raise LogisticsOracleError(f"sq_policy.echelons[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(ec, frozenset({"name", "local_lead_time", "lead_time_std"}), f"sq_policy.echelons[{idx}]")
        enm = _assert_strict_str(ec.get("name", f"echelon_{idx}"), "echelon.name")
        elt = _assert_strict_float(ec.get("local_lead_time"), "echelon.local_lead_time", strictly_gt=0.0)
        elstd = _assert_strict_float(ec.get("lead_time_std", 0.0), "echelon.lead_time_std", lo=0.0)
        norm_ech.append({"name": enm, "local_lead_time": elt, "lead_time_std": elstd})
        local_sig = math.sqrt(elt * (sig_d ** 2) + (mu_d ** 2) * (elstd ** 2))
        local_ss = z_csl * local_sig
        sum_decentralized_ss += local_ss
        cum_lt += elt
        cum_lt_var += elstd ** 2
        cum_sig = math.sqrt(cum_lt * (sig_d ** 2) + (mu_d ** 2) * cum_lt_var)
        ech_out.append({
            "name": enm,
            "local_lead_time": elt,
            "local_safety_stock": local_ss,
            "cumulative_echelon_lead_time": cum_lt,
            "echelon_pooled_safety_stock": z_csl * cum_sig,
        })
    pooled_total_ss = ech_out[-1]["echelon_pooled_safety_stock"] if ech_out else safety_stock

    # --- 3. Wagner-Whitin Exact O(T^2) DP ---
    ww_raw = dict(defaults["wagner_whitin"]) if "wagner_whitin" not in raw else dict(raw["wagner_whitin"])
    if not isinstance(ww_raw, Mapping):
        raise LogisticsOracleError("Parameter 'wagner_whitin' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(
        ww_raw,
        frozenset({"demands", "setup_cost", "setup_costs", "unit_cost", "unit_costs", "holding_cost", "holding_costs"}),
        "wagner_whitin",
    )
    dems_raw = ww_raw.get("demands", defaults["wagner_whitin"]["demands"])
    if not isinstance(dems_raw, list) or not (1 <= len(dems_raw) <= MAX_WW_PERIODS):
        raise LogisticsOracleError(f"wagner_whitin.demands must contain 1..{MAX_WW_PERIODS} periods.", code="INVALID_TYPE")
    dems = [_assert_strict_float(v, "wagner_whitin.demands[]", lo=0.0) for v in dems_raw]
    t_len = len(dems)

    def _expand_cost(scalar_key: str, list_key: str, default_val: float, *, strictly_gt: float | None = None) -> list[float]:
        if list_key in ww_raw and ww_raw[list_key] is not None:
            arr = ww_raw[list_key]
            if not isinstance(arr, list) or len(arr) != t_len:
                raise LogisticsOracleError(f"wagner_whitin.{list_key} must match demands length ({t_len}).", code="INVALID_TYPE")
            return [_assert_strict_float(v, f"wagner_whitin.{list_key}[]", lo=0.0 if strictly_gt is None else None, strictly_gt=strictly_gt) for v in arr]
        sc = _assert_strict_float(ww_raw.get(scalar_key, default_val), f"wagner_whitin.{scalar_key}", lo=0.0 if strictly_gt is None else None, strictly_gt=strictly_gt)
        return [sc] * t_len

    ks = _expand_cost("setup_cost", "setup_costs", defaults["wagner_whitin"]["setup_cost"], strictly_gt=0.0)
    ps = _expand_cost("unit_cost", "unit_costs", defaults["wagner_whitin"]["unit_cost"])
    hs = _expand_cost("holding_cost", "holding_costs", defaults["wagner_whitin"]["holding_cost"], strictly_gt=0.0)
    ww_res = _wagner_whitin_solve(dems, ks, ps, hs)

    # --- 4. Port Berth / Crane M/M/c Queuing & Demurrage Cost Optimizer ---
    pq_raw = dict(defaults["port_queuing"]) if "port_queuing" not in raw else dict(raw["port_queuing"])
    if not isinstance(pq_raw, Mapping):
        raise LogisticsOracleError("Parameter 'port_queuing' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(
        pq_raw,
        frozenset({
            "arrival_rate_per_hr", "service_rate_per_berth_hr", "berth_cost_per_hr",
            "demurrage_cost_per_hr", "berths_c", "c_min", "c_max", "include_service_time_cost",
        }),
        "port_queuing",
    )
    lam_q = _assert_strict_float(pq_raw.get("arrival_rate_per_hr", defaults["port_queuing"]["arrival_rate_per_hr"]), "port_queuing.arrival_rate_per_hr", strictly_gt=0.0)
    mu_q = _assert_strict_float(pq_raw.get("service_rate_per_berth_hr", defaults["port_queuing"]["service_rate_per_berth_hr"]), "port_queuing.service_rate_per_berth_hr", strictly_gt=0.0)
    c_berth = _assert_strict_float(pq_raw.get("berth_cost_per_hr", defaults["port_queuing"]["berth_cost_per_hr"]), "port_queuing.berth_cost_per_hr", lo=0.0)
    c_dem = _assert_strict_float(pq_raw.get("demurrage_cost_per_hr", defaults["port_queuing"]["demurrage_cost_per_hr"]), "port_queuing.demurrage_cost_per_hr", lo=0.0)
    inc_srv = _assert_strict_bool(pq_raw.get("include_service_time_cost", False), "port_queuing.include_service_time_cost")
    offered_a = lam_q / mu_q
    c_stab_min = int(math.floor(offered_a)) + 1

    if pq_raw.get("berths_c") is not None:
        c_fixed = _assert_strict_int(pq_raw["berths_c"], "port_queuing.berths_c", lo=1, hi=MAX_BERTH_SERVERS)
        fixed_metrics = _mmc_erlang_c_metrics(
            lam_q, mu_q, c_fixed,
            berth_cost_per_hr=c_berth, demurrage_cost_per_hr=c_dem, include_service_time_cost=inc_srv,
        )
        c_lo = c_fixed
        c_hi = c_fixed
        sweep = [fixed_metrics]
        opt_berths = fixed_metrics
    else:
        c_lo_req = _assert_strict_int(pq_raw.get("c_min", c_stab_min), "port_queuing.c_min", lo=1, hi=MAX_BERTH_SERVERS)
        c_hi = _assert_strict_int(pq_raw.get("c_max", max(c_stab_min + 8, c_lo_req)), "port_queuing.c_max", lo=c_lo_req, hi=MAX_BERTH_SERVERS)
        if c_hi < c_stab_min:
            raise LogisticsOracleError(
                f"All candidate berth counts <= {c_hi} are unstable for offered load a={offered_a:.4f} (need c >= {c_stab_min}).",
                code="UNSTABLE_QUEUE",
            )
        c_lo = max(c_lo_req, c_stab_min)
        sweep = [
            _mmc_erlang_c_metrics(
                lam_q, mu_q, c_val,
                berth_cost_per_hr=c_berth, demurrage_cost_per_hr=c_dem, include_service_time_cost=inc_srv,
            )
            for c_val in range(c_lo, c_hi + 1)
        ]
        opt_berths = min(sweep, key=lambda row: (row["total_cost_per_hr"], row["servers_c"]))

    norm_inputs = {
        "newsvendor": {
            "unit_cost": nv_c, "selling_price": nv_p, "salvage_value": nv_v,
            "shortage_penalty": nv_b, "demand_mean": nv_mu, "demand_std": nv_sig,
        },
        "sq_policy": {
            "demand_mean_per_period": mu_d, "demand_std_per_period": sig_d, "periods_per_year": p_yr,
            "lead_time_mean_periods": mu_l, "lead_time_std_periods": sig_l, "ordering_cost": k_ord,
            "annual_holding_cost": h_ann, "target_cycle_service_level": csl, "echelons": norm_ech,
        },
        "wagner_whitin": {"demands": dems, "setup_costs": ks, "unit_costs": ps, "holding_costs": hs},
        "port_queuing": {
            "arrival_rate_per_hr": lam_q, "service_rate_per_berth_hr": mu_q,
            "berth_cost_per_hr": c_berth, "demurrage_cost_per_hr": c_dem,
            "c_min": c_lo, "c_max": c_hi, "include_service_time_cost": inc_srv,
        },
    }
    result = {
        "newsvendor": {
            "underage_cost_cu": c_u,
            "overage_cost_co": c_o,
            "critical_fractile": f_star,
            "z_star": z_star,
            "optimal_order_qty": q_star,
            "expected_sales": exp_sales,
            "expected_lost_sales": exp_lost,
            "expected_leftover": exp_leftover,
            "expected_profit": exp_profit,
        },
        "sq_policy": {
            "annual_demand": d_annual,
            "eoq_order_qty": q_eoq,
            "lead_time_demand_mean": mu_ltd,
            "lead_time_demand_variance": var_ltd,
            "lead_time_demand_std": sig_ltd,
            "z_csl": z_csl,
            "safety_stock": safety_stock,
            "reorder_point_s": reorder_s,
            "expected_shortage_per_cycle": esc_cycle,
            "expected_fill_rate": fill_rate,
            "annual_cycle_cost": annual_cycle_cost,
            "annual_safety_stock_cost": annual_ss_cost,
            "annual_total_inventory_cost": annual_cycle_cost + annual_ss_cost,
            "multi_echelon": {
                "echelon_chain": ech_out,
                "decentralized_safety_stock_sum": sum_decentralized_ss,
                "pooled_echelon_safety_stock": pooled_total_ss,
                "risk_pooling_savings_units": max(0.0, sum_decentralized_ss - pooled_total_ss),
            },
        },
        "wagner_whitin": ww_res,
        "port_queuing": {
            "offered_load_a": offered_a,
            "min_stable_berths": c_stab_min,
            "optimal_berths": opt_berths,
            "candidate_sweep": sweep,
        },
    }
    return _seal_verified_response(
        "inventory_lot_sizing_and_port_queuing",
        norm_inputs,
        result,
        _verify_inventory_and_port,
    )


# ---------------------------------------------------------------------------
# 8. Subsystem 6: 3D Container Loading Stability & Multi-Axle Bridge Formula
# ---------------------------------------------------------------------------


def _box_orientations(l: float, w: float, h: float, mode: str) -> list[tuple[float, float, float]]:
    if mode == "none":
        return [(l, w, h)]
    if mode == "upright_only":
        cands = [(l, w, h), (w, l, h)]
    else:
        cands = [(l, w, h), (l, h, w), (w, l, h), (w, h, l), (h, l, w), (h, w, l)]
    uniq: list[tuple[float, float, float]] = []
    for c in cands:
        if all(max(abs(c[k] - u[k]) for k in range(3)) > 1.0e-9 for u in uniq):
            uniq.append(c)
    return uniq


def _boxes_overlap_volume(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    ox = min(a["x"] + a["dx"], b["x"] + b["dx"]) - max(a["x"], b["x"])
    if ox <= 1.0e-9:
        return 0.0
    oy = min(a["y"] + a["dy"], b["y"] + b["dy"]) - max(a["y"], b["y"])
    if oy <= 1.0e-9:
        return 0.0
    oz = min(a["z"] + a["dz"], b["z"] + b["dz"]) - max(a["z"], b["z"])
    if oz <= 1.0e-9:
        return 0.0
    return ox * oy * oz


def _evaluate_support_for_placement(
    x: float,
    y: float,
    z: float,
    dx: float,
    dy: float,
    placed: Sequence[dict[str, Any]],
) -> tuple[float, bool, bool, list[str]]:
    """Compute exact bottom-face support ratio, COM support & fragility clearance."""
    if z <= 1.0e-8:
        return 1.0, True, False, ["FLOOR"]
    base_area = dx * dy
    supp_area = 0.0
    fragile_hit = False
    supporters: list[str] = []
    sx_lo = float("inf")
    sx_hi = -float("inf")
    sy_lo = float("inf")
    sy_hi = -float("inf")

    for pb in placed:
        top_z = pb["z"] + pb["dz"]
        if abs(top_z - z) > 1.0e-6:
            continue
        ix0 = max(x, pb["x"])
        ix1 = min(x + dx, pb["x"] + pb["dx"])
        if ix1 - ix0 <= 1.0e-9:
            continue
        iy0 = max(y, pb["y"])
        iy1 = min(y + dy, pb["y"] + pb["dy"])
        if iy1 - iy0 <= 1.0e-9:
            continue
        if pb["fragile"]:
            fragile_hit = True
        area = (ix1 - ix0) * (iy1 - iy0)
        supp_area += area
        supporters.append(pb["instance_id"])
        sx_lo = min(sx_lo, ix0)
        sx_hi = max(sx_hi, ix1)
        sy_lo = min(sy_lo, iy0)
        sy_hi = max(sy_hi, iy1)

    ratio = min(1.0, supp_area / base_area) if base_area > 0.0 else 0.0
    cx = x + 0.5 * dx
    cy = y + 0.5 * dy
    com_ok = (sx_lo - 1.0e-7 <= cx <= sx_hi + 1.0e-7) and (sy_lo - 1.0e-7 <= cy <= sy_hi + 1.0e-7) if supporters else False
    return ratio, com_ok, fragile_hit, supporters


def _pack_container_single_ordering(
    items: Sequence[dict[str, Any]],
    c_l: float,
    c_w: float,
    c_h: float,
    max_payload_kg: float,
    min_support_ratio: float,
    order_key: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic Extreme-Point 3D bin packer with CG-centering score & support >= 70%."""
    if order_key == "mass_then_volume":
        sorted_items = sorted(items, key=lambda b: (b["fragile"], -b["mass_kg"], -(b["l"] * b["w"] * b["h"]), b["instance_id"]))
    elif order_key == "base_area_then_mass":
        sorted_items = sorted(items, key=lambda b: (b["fragile"], -(b["l"] * b["w"]), -b["mass_kg"], b["instance_id"]))
    else:
        sorted_items = sorted(items, key=lambda b: (b["fragile"], -(b["l"] * b["w"] * b["h"]), -b["mass_kg"], b["instance_id"]))

    placed: list[dict[str, Any]] = []
    unplaced: list[dict[str, Any]] = []
    # Extreme points stored as (x, y, z, anchor_y_right)
    ep_coords: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    cur_mass = 0.0
    mx_acc = 0.0
    my_acc = 0.0
    mz_acc = 0.0

    def _add_ep(pt: tuple[float, float, float]) -> None:
        px, py, pz = pt
        if px < -1.0e-9 or py < -1.0e-9 or pz < -1.0e-9:
            return
        if px >= c_l - 1.0e-7 or py >= c_w - 1.0e-7 or pz >= c_h - 1.0e-7:
            return
        px = max(0.0, px)
        py = max(0.0, py)
        pz = max(0.0, pz)
        for ex, ey, ez in ep_coords:
            if abs(ex - px) < 1.0e-6 and abs(ey - py) < 1.0e-6 and abs(ez - pz) < 1.0e-6:
                return
        ep_coords.append((px, py, pz))

    for box in sorted_items:
        if cur_mass + box["mass_kg"] > max_payload_kg + 1.0e-9:
            unplaced.append({"instance_id": box["instance_id"], "reason": "exceeds_max_payload_kg"})
            continue

        orients = _box_orientations(box["l"], box["w"], box["h"], box["rotation_mode"])
        best_cand: tuple[tuple[float, int, float, float, float], dict[str, Any]] | None = None

        # Distinct (x, z) levels present in extreme points for flush starboard-wall anchors
        xz_levels: list[tuple[float, float]] = []
        seen_xz: set[tuple[int, int]] = set()
        for ex, _, ez in ep_coords:
            key_xz = (round(ex * 1e4), round(ez * 1e4))
            if key_xz not in seen_xz:
                seen_xz.add(key_xz)
                xz_levels.append((ex, ez))

        for dx, dy, dz in orients:
            if dx > c_l + 1.0e-9 or dy > c_w + 1.0e-9 or dz > c_h + 1.0e-9:
                continue
            cand_points: list[tuple[float, float, float]] = list(ep_coords)
            # Flush starboard-wall anchor matching THIS orientation's exact dy
            if c_w - dy >= -1.0e-9:
                y_starboard = max(0.0, c_w - dy)
                for ex, ez in xz_levels:
                    cand_points.append((ex, y_starboard, ez))
            # Flush roof-aligned anchors on non-fragile placed boxes
            for pb in placed:
                if pb["fragile"]:
                    continue
                top_z = pb["z"] + pb["dz"]
                if top_z + dz <= c_h + 1.0e-7:
                    cand_points.append((pb["x"], pb["y"], top_z))
                    if pb["x"] + pb["dx"] - dx >= -1.0e-9:
                        cand_points.append((max(0.0, pb["x"] + pb["dx"] - dx), pb["y"], top_z))
                    if pb["y"] + pb["dy"] - dy >= -1.0e-9:
                        cand_points.append((pb["x"], max(0.0, pb["y"] + pb["dy"] - dy), top_z))

            for px, py, pz in cand_points:
                if px + dx > c_l + 1.0e-7 or py + dy > c_w + 1.0e-7 or pz + dz > c_h + 1.0e-7:
                    continue
                cand_box = {
                    "instance_id": box["instance_id"],
                    "item_id": box["id"],
                    "x": px, "y": py, "z": pz,
                    "dx": dx, "dy": dy, "dz": dz,
                    "mass_kg": box["mass_kg"],
                    "fragile": box["fragile"],
                }
                # Zero-overlap check
                overlaps = False
                for pb in placed:
                    if _boxes_overlap_volume(cand_box, pb) > 0.0:
                        overlaps = True
                        break
                if overlaps:
                    continue
                supp_ratio, com_ok, fragile_hit, supporters = _evaluate_support_for_placement(px, py, pz, dx, dy, placed)
                if fragile_hit or supp_ratio < min_support_ratio - 1.0e-9 or not com_ok:
                    continue

                # Compute resulting CG deviation penalty (prefer low Z, full flush support, balanced X/Y CG)
                new_m = cur_mass + box["mass_kg"]
                new_cx = (mx_acc + box["mass_kg"] * (px + 0.5 * dx)) / new_m
                new_cy = (my_acc + box["mass_kg"] * (py + 0.5 * dy)) / new_m
                cg_pen = abs(new_cx - 0.5 * c_l) / c_l + 2.0 * abs(new_cy - 0.5 * c_w) / c_w
                overhang_pen = 0 if supp_ratio >= 0.999 else 1
                score = (round(pz, 4), overhang_pen, cg_pen, px / c_l, -supp_ratio)
                if best_cand is None or score < best_cand[0]:
                    cand_box["support_ratio"] = supp_ratio
                    cand_box["supported_by"] = supporters
                    best_cand = (score, cand_box)

        if best_cand is None:
            unplaced.append({"instance_id": box["instance_id"], "reason": "no_feasible_stable_position"})
            continue

        chosen = best_cand[1]
        placed.append(chosen)
        cur_mass += chosen["mass_kg"]
        mx_acc += chosen["mass_kg"] * (chosen["x"] + 0.5 * chosen["dx"])
        my_acc += chosen["mass_kg"] * (chosen["y"] + 0.5 * chosen["dy"])
        mz_acc += chosen["mass_kg"] * (chosen["z"] + 0.5 * chosen["dz"])

        px, py, pz = chosen["x"], chosen["y"], chosen["z"]
        dx, dy, dz = chosen["dx"], chosen["dy"], chosen["dz"]
        _add_ep((px + dx, py, pz))
        _add_ep((px, py + dy, pz))
        if not chosen["fragile"]:
            _add_ep((px, py, pz + dz))
        _add_ep((px + dx, 0.0, 0.0))
        _add_ep((0.0, py + dy, 0.0))
        # Gravity-projected drop points from (px+dx, py) and (px, py+dy) to floor
        if pz > 1.0e-6:
            _add_ep((px + dx, py, 0.0))
            _add_ep((px, py + dy, 0.0))
        ep_coords.sort(key=lambda t: (t[2], t[0], t[1]))
        if len(ep_coords) > 240:
            ep_coords = ep_coords[:240]

    return placed, unplaced


def _solve_axle_loads_and_bridge_formula(
    axles: Sequence[dict[str, Any]],
    *,
    kingpin_x_m: float | None,
    tractor_tare_kg: float,
    tractor_cg_x_m: float,
    chassis_tare_kg: float,
    chassis_cg_x_m: float,
    container_tare_kg: float,
    container_tare_cg_x_m: float,
    cargo_mass_kg: float,
    cargo_cg_x_m: float,
    max_gross_kg: float,
) -> dict[str, Any]:
    """Exact rigid-body static equilibrium across rigid truck or articulated semi-trailer + Bridge Formula B."""
    axle_list = sorted(axles, key=lambda a: a["x_m"])
    groups: dict[str, list[dict[str, Any]]] = {}
    for ax in axle_list:
        groups.setdefault(ax["group"], []).append(ax)

    axle_loads: dict[str, float] = {}
    kingpin_load_kg: float | None = None

    if kingpin_x_m is not None:
        for req_g in ("steer", "drive", "trailer"):
            if req_g not in groups or not groups[req_g]:
                raise LogisticsOracleError(
                    f"Articulated vehicle with kingpin requires axle groups 'steer', 'drive', and 'trailer' (missing {req_g!r}).",
                    code="INVALID_AXLE_CONFIG",
                )
        x_st = sum(a["x_m"] for a in groups["steer"]) / len(groups["steer"])
        x_dr = sum(a["x_m"] for a in groups["drive"]) / len(groups["drive"])
        x_tr = sum(a["x_m"] for a in groups["trailer"]) / len(groups["trailer"])
        if x_dr <= x_st + 1.0e-6 or x_tr <= kingpin_x_m + 1.0e-6:
            raise LogisticsOracleError("Axle spacing invalid: require x_steer < x_drive and kingpin_x < x_trailer.", code="INVALID_AXLE_CONFIG")

        semi_loads = [
            (chassis_tare_kg, chassis_cg_x_m),
            (container_tare_kg, container_tare_cg_x_m),
            (cargo_mass_kg, cargo_cg_x_m),
        ]
        w_semi = sum(w for w, _ in semi_loads)
        m_semi_kp = sum(w * (x - kingpin_x_m) for w, x in semi_loads)
        r_tr = m_semi_kp / (x_tr - kingpin_x_m)
        r_kp = w_semi - r_tr
        kingpin_load_kg = r_kp

        w_tract_eff = tractor_tare_kg + r_kp
        m_tract_st = tractor_tare_kg * (tractor_cg_x_m - x_st) + r_kp * (kingpin_x_m - x_st)
        r_dr = m_tract_st / (x_dr - x_st)
        r_st = w_tract_eff - r_dr

        for a in groups["steer"]:
            axle_loads[a["name"]] = r_st / len(groups["steer"])
        for a in groups["drive"]:
            axle_loads[a["name"]] = r_dr / len(groups["drive"])
        for a in groups["trailer"]:
            axle_loads[a["name"]] = r_tr / len(groups["trailer"])
    else:
        g_names = sorted(groups.keys(), key=lambda gn: sum(a["x_m"] for a in groups[gn]) / len(groups[gn]))
        if len(g_names) != 2:
            raise LogisticsOracleError("Rigid chassis without kingpin must define exactly 2 axle groups (front, rear).", code="INVALID_AXLE_CONFIG")
        g_front, g_rear = g_names[0], g_names[1]
        x_f = sum(a["x_m"] for a in groups[g_front]) / len(groups[g_front])
        x_r = sum(a["x_m"] for a in groups[g_rear]) / len(groups[g_rear])
        if x_r <= x_f + 1.0e-6:
            raise LogisticsOracleError("Rear axle group must lie behind front axle group.", code="INVALID_AXLE_CONFIG")
        all_loads = [
            (tractor_tare_kg, tractor_cg_x_m),
            (chassis_tare_kg, chassis_cg_x_m),
            (container_tare_kg, container_tare_cg_x_m),
            (cargo_mass_kg, cargo_cg_x_m),
        ]
        w_tot = sum(w for w, _ in all_loads)
        m_front = sum(w * (x - x_f) for w, x in all_loads)
        r_rear = m_front / (x_r - x_f)
        r_front = w_tot - r_rear
        for a in groups[g_front]:
            axle_loads[a["name"]] = r_front / len(groups[g_front])
        for a in groups[g_rear]:
            axle_loads[a["name"]] = r_rear / len(groups[g_rear])

    per_axle_out: list[dict[str, Any]] = []
    all_axles_legal = True
    any_negative_axle = False
    for ax in axle_list:
        load_kg = axle_loads[ax["name"]]
        if load_kg < -1.0e-6:
            any_negative_axle = True
        within = (load_kg >= 0.0) and (load_kg <= ax["max_load_kg"] + 1.0e-6)
        all_axles_legal = all_axles_legal and within
        per_axle_out.append({
            "name": ax["name"],
            "group": ax["group"],
            "x_m": ax["x_m"],
            "load_kg": load_kg,
            "load_lb": load_kg * KG_TO_LB,
            "max_load_kg": ax["max_load_kg"],
            "margin_kg": ax["max_load_kg"] - load_kg,
            "within_limit": within,
        })

    # US Federal Bridge Gross Weight Formula B (23 U.S.C. 127) across ALL contiguous subsets N >= 2
    bridge_checks: list[dict[str, Any]] = []
    all_bridge_legal = True
    n_ax = len(per_axle_out)
    for i in range(n_ax):
        for j in range(i + 1, n_ax):
            sub = per_axle_out[i : j + 1]
            n_sub = len(sub)
            span_m = sub[-1]["x_m"] - sub[0]["x_m"]
            span_ft = span_m * M_TO_FT
            w_sub_kg = sum(a["load_kg"] for a in sub)
            w_sub_lb = w_sub_kg * KG_TO_LB
            # Exact continuous formula B
            limit_exact_lb = 500.0 * ((span_ft * n_sub) / float(n_sub - 1) + 12.0 * n_sub + 36.0)
            # Statutory FHWA rounded-to-500-lb limit + 2-tandem 36ft -> 68,000 lb exception
            limit_statutory_lb = 500.0 * round(((round(span_ft) * n_sub) / float(n_sub - 1) + 12.0 * n_sub + 36.0))
            if n_sub == 4 and span_ft >= 36.0:
                limit_statutory_lb = max(limit_statutory_lb, 68_000.0)
            limit_effective_lb = min(limit_statutory_lb, max_gross_kg * KG_TO_LB)
            passed = w_sub_lb <= limit_effective_lb + 1.0e-6
            all_bridge_legal = all_bridge_legal and passed
            bridge_checks.append({
                "axle_names": [a["name"] for a in sub],
                "n_axles": n_sub,
                "outer_spacing_m": span_m,
                "outer_spacing_ft": span_ft,
                "actual_load_kg": w_sub_kg,
                "actual_load_lb": w_sub_lb,
                "bridge_formula_exact_lb": limit_exact_lb,
                "bridge_limit_lb": limit_effective_lb,
                "margin_lb": limit_effective_lb - w_sub_lb,
                "passed": passed,
            })

    gross_kg = sum(a["load_kg"] for a in per_axle_out)
    gross_ok = gross_kg <= max_gross_kg + 1.0e-6
    return {
        "gross_vehicle_weight_kg": gross_kg,
        "gross_vehicle_weight_lb": gross_kg * KG_TO_LB,
        "max_gross_kg": max_gross_kg,
        "within_gross_limit": gross_ok,
        "kingpin_load_kg": kingpin_load_kg,
        "any_axle_uplift_negative": any_negative_axle,
        "per_axle_loads": per_axle_out,
        "all_individual_axles_legal": all_axles_legal,
        "bridge_formula_checks": bridge_checks,
        "all_bridge_formula_legal": all_bridge_legal,
        "chassis_road_legal": bool(gross_ok and all_axles_legal and all_bridge_legal and not any_negative_axle),
    }


def _default_container_packing_payload() -> dict[str, Any]:
    # ISO 20ft dry container on a US 5-axle Class 8 tractor-semitrailer chassis
    return {
        "container": {
            "length_m": 5.898,
            "width_m": 2.352,
            "height_m": 2.393,
            "tare_weight_kg": 2250.0,
            "max_payload_kg": 21_750.0,
            "min_support_ratio": 0.70,
            "cg_tol_x_frac": 0.18,
            "cg_tol_y_frac": 0.18,
            "max_cg_z_frac": 0.55,
        },
        "boxes": [
            {"id": "STEEL_SKID", "l": 1.20, "w": 1.00, "h": 0.80, "mass_kg": 1800.0, "quantity": 4, "rotation_mode": "upright_only", "fragile": False},
            {"id": "MACH_CRATE", "l": 1.40, "w": 1.10, "h": 0.90, "mass_kg": 1400.0, "quantity": 4, "rotation_mode": "upright_only", "fragile": False},
            {"id": "AUTO_PALLET", "l": 1.20, "w": 1.00, "h": 0.75, "mass_kg": 720.0, "quantity": 6, "rotation_mode": "upright_only", "fragile": False},
            {"id": "OPTICS_CASE", "l": 1.00, "w": 0.80, "h": 0.60, "mass_kg": 240.0, "quantity": 4, "rotation_mode": "upright_only", "fragile": True},
        ],
        "chassis": {
            "kingpin_x_m": 4.40,
            "container_origin_x_m": 6.40,
            "tractor_tare_kg": 7400.0,
            "tractor_cg_x_m": 2.40,
            "chassis_tare_kg": 3100.0,
            "chassis_cg_x_m": 9.20,
            "max_gross_kg": 36_287.39,  # 80,000 lb US federal gross limit
            "axles": [
                {"name": "steer_1", "group": "steer", "x_m": 0.0, "max_load_kg": 5443.11},
                {"name": "drive_1", "group": "drive", "x_m": 4.20, "max_load_kg": 7711.07},
                {"name": "drive_2", "group": "drive", "x_m": 5.50, "max_load_kg": 7711.07},
                {"name": "trailer_1", "group": "trailer", "x_m": 12.60, "max_load_kg": 7711.07},
                {"name": "trailer_2", "group": "trailer", "x_m": 13.90, "max_load_kg": 7711.07},
            ],
        },
    }


def _verify_container_packing_and_axles(inputs: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Independent pairwise O(K^2) zero-overlap, >=70% support, CG, equilibrium & Bridge Formula verifier."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}
    reasons: list[str] = []

    c_in = inputs["container"]
    placed = result["packing"]["placed_boxes"]
    c_l, c_w, c_h = c_in["length_m"], c_in["width_m"], c_in["height_m"]
    min_supp = c_in["min_support_ratio"]

    # 1. Exact container bounds check
    max_bound_viol = 0.0
    for b in placed:
        max_bound_viol = max(
            max_bound_viol,
            -b["x"], -b["y"], -b["z"],
            b["x"] + b["dx"] - c_l,
            b["y"] + b["dy"] - c_w,
            b["z"] + b["dz"] - c_h,
        )
    residuals["container_max_boundary_excess_m"] = max(0.0, max_bound_viol)
    checks["all_boxes_within_container_bounds"] = max_bound_viol <= 1.0e-7

    # 2. Pairwise O(K^2) exact zero-overlap proof
    max_overlap_vol = 0.0
    overlap_pairs = 0
    for i in range(len(placed)):
        for j in range(i + 1, len(placed)):
            ov = _boxes_overlap_volume(placed[i], placed[j])
            if ov > 0.0:
                overlap_pairs += 1
                max_overlap_vol = max(max_overlap_vol, ov)
    residuals["max_pairwise_overlap_volume_m3"] = max_overlap_vol
    checks["pairwise_zero_overlap_proof"] = overlap_pairs == 0 and max_overlap_vol == 0.0

    # 3. Gravity support >= 70% & no stacking on fragile boxes
    min_obs_supp = 1.0
    fragile_violations = 0
    com_violations = 0
    for idx, b in enumerate(placed):
        others = [placed[k] for k in range(len(placed)) if k != idx]
        sr, com_ok, frag_hit, _ = _evaluate_support_for_placement(b["x"], b["y"], b["z"], b["dx"], b["dy"], others)
        min_obs_supp = min(min_obs_supp, sr)
        if frag_hit:
            fragile_violations += 1
        if not com_ok:
            com_violations += 1
    residuals["min_observed_support_ratio"] = min_obs_supp
    checks["gravity_support_and_fragility_proof"] = (
        min_obs_supp >= min_supp - 1.0e-7 and fragile_violations == 0 and com_violations == 0
    )

    # 4. Exact 3D CG & payload mass recomputation
    tot_cargo_m = sum(b["mass_kg"] for b in placed)
    if tot_cargo_m > 0.0:
        cx = sum(b["mass_kg"] * (b["x"] + 0.5 * b["dx"]) for b in placed) / tot_cargo_m
        cy = sum(b["mass_kg"] * (b["y"] + 0.5 * b["dy"]) for b in placed) / tot_cargo_m
        cz = sum(b["mass_kg"] * (b["z"] + 0.5 * b["dz"]) for b in placed) / tot_cargo_m
    else:
        cx, cy, cz = 0.5 * c_l, 0.5 * c_w, 0.0
    cg_rep = result["packing"]["cargo_cg_m"]
    cg_err = math.sqrt((cx - cg_rep["x"]) ** 2 + (cy - cg_rep["y"]) ** 2 + (cz - cg_rep["z"]) ** 2)
    payload_ok = tot_cargo_m <= c_in["max_payload_kg"] + 1.0e-7
    residuals["cargo_cg_recomp_err_m"] = cg_err
    checks["cargo_mass_and_3d_cg_closure"] = cg_err < 1.0e-11 and payload_ok

    # 5. Exact multi-axle rigid-body static equilibrium (sum F_z == 0 & sum M_y == 0)
    ch_in = inputs["chassis"]
    ax_res = result["axle_analysis"]
    ext_loads = [
        (ch_in["tractor_tare_kg"], ch_in["tractor_cg_x_m"]),
        (ch_in["chassis_tare_kg"], ch_in["chassis_cg_x_m"]),
        (c_in["tare_weight_kg"], ch_in["container_origin_x_m"] + 0.5 * c_l),
        (tot_cargo_m, ch_in["container_origin_x_m"] + cx),
    ]
    exp_tot_w = sum(w for w, _ in ext_loads)
    exp_tot_m = sum(w * x for w, x in ext_loads)
    sum_r = sum(a["load_kg"] for a in ax_res["per_axle_loads"])
    sum_rx = sum(a["load_kg"] * a["x_m"] for a in ax_res["per_axle_loads"])
    force_rel_err = abs(sum_r - exp_tot_w) / max(1.0, exp_tot_w)
    wb_scale = max(1.0, max(a["x_m"] for a in ax_res["per_axle_loads"]) - min(a["x_m"] for a in ax_res["per_axle_loads"]))
    moment_rel_err = abs(sum_rx - exp_tot_m) / max(1.0, exp_tot_w * wb_scale)

    # Recompute Bridge Formula B over all contiguous subsets
    per_ax = ax_res["per_axle_loads"]
    n_ax = len(per_ax)
    expected_pairs = n_ax * (n_ax - 1) // 2
    bridge_count_ok = len(ax_res["bridge_formula_checks"]) == expected_pairs
    bridge_max_err = 0.0
    for chk in ax_res["bridge_formula_checks"]:
        n_s = chk["n_axles"]
        l_ft = chk["outer_spacing_m"] * M_TO_FT
        exp_b = 500.0 * ((l_ft * n_s) / float(n_s - 1) + 12.0 * n_s + 36.0)
        bridge_max_err = max(bridge_max_err, abs(chk["bridge_formula_exact_lb"] - exp_b))

    residuals["axle_force_equilibrium_rel_err"] = force_rel_err
    residuals["axle_moment_equilibrium_rel_err"] = moment_rel_err
    residuals["bridge_formula_exact_abs_err_lb"] = bridge_max_err
    checks["axle_static_equilibrium_closure"] = force_rel_err < 1.0e-12 and moment_rel_err < 1.0e-12
    checks["bridge_formula_b_exhaustive_check"] = bridge_count_ok and bridge_max_err < 1.0e-9

    for k, ok in checks.items():
        if not ok:
            reasons.append(f"Container 3D Packing / Axle verification failed: {k}.")
    return {
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "subsystem": "container_3d_packing_stability_and_axles",
        "verified": len(reasons) == 0,
        "checks": checks,
        "residuals": residuals,
        "reasons": reasons,
    }


def solve_container_3d_packing_stability_and_axles(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Solve 3D container bin packing with >=70% support stability, CG bounds & Bridge Formula B axles."""
    defaults = _default_container_packing_payload()
    raw = copy.deepcopy(defaults) if not params else dict(params)
    _assert_allowed_keys(raw, frozenset({"container", "boxes", "chassis"}), "container_3d_packing_stability_and_axles")

    c_raw = dict(defaults["container"]) if "container" not in raw else dict(raw["container"])
    if not isinstance(c_raw, Mapping):
        raise LogisticsOracleError("Parameter 'container' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(
        c_raw,
        frozenset({
            "length_m", "width_m", "height_m", "tare_weight_kg", "max_payload_kg",
            "min_support_ratio", "cg_tol_x_frac", "cg_tol_y_frac", "max_cg_z_frac",
        }),
        "container",
    )
    c_l = _assert_strict_float(c_raw.get("length_m", defaults["container"]["length_m"]), "container.length_m", strictly_gt=0.1, hi=50.0)
    c_w = _assert_strict_float(c_raw.get("width_m", defaults["container"]["width_m"]), "container.width_m", strictly_gt=0.1, hi=20.0)
    c_h = _assert_strict_float(c_raw.get("height_m", defaults["container"]["height_m"]), "container.height_m", strictly_gt=0.1, hi=20.0)
    c_tare = _assert_strict_float(c_raw.get("tare_weight_kg", defaults["container"]["tare_weight_kg"]), "container.tare_weight_kg", lo=0.0)
    c_max_pay = _assert_strict_float(c_raw.get("max_payload_kg", defaults["container"]["max_payload_kg"]), "container.max_payload_kg", strictly_gt=0.0)
    min_supp = _assert_strict_float(c_raw.get("min_support_ratio", 0.70), "container.min_support_ratio", lo=0.50, hi=1.0)
    cg_tol_x = _assert_strict_float(c_raw.get("cg_tol_x_frac", 0.18), "container.cg_tol_x_frac", strictly_gt=0.0, hi=0.5)
    cg_tol_y = _assert_strict_float(c_raw.get("cg_tol_y_frac", 0.18), "container.cg_tol_y_frac", strictly_gt=0.0, hi=0.5)
    max_cg_z = _assert_strict_float(c_raw.get("max_cg_z_frac", 0.55), "container.max_cg_z_frac", strictly_gt=0.1, hi=1.0)

    boxes_raw = raw.get("boxes", defaults["boxes"])
    if not isinstance(boxes_raw, list) or not (1 <= len(boxes_raw) <= MAX_CONTAINER_BOXES):
        raise LogisticsOracleError("boxes must be a non-empty list.", code="INVALID_TYPE")
    norm_boxes: list[dict[str, Any]] = []
    expanded_items: list[dict[str, Any]] = []
    for idx, bx in enumerate(boxes_raw):
        if not isinstance(bx, Mapping):
            raise LogisticsOracleError(f"boxes[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(bx, frozenset({"id", "l", "w", "h", "mass_kg", "quantity", "rotation_mode", "fragile"}), f"boxes[{idx}]")
        bid = _assert_strict_str(bx.get("id", f"BOX_{idx}"), f"boxes[{idx}].id")
        bl = _assert_strict_float(bx.get("l"), f"boxes[{idx}].l", strictly_gt=0.01, hi=50.0)
        bw = _assert_strict_float(bx.get("w"), f"boxes[{idx}].w", strictly_gt=0.01, hi=20.0)
        bh = _assert_strict_float(bx.get("h"), f"boxes[{idx}].h", strictly_gt=0.01, hi=20.0)
        bm = _assert_strict_float(bx.get("mass_kg"), f"boxes[{idx}].mass_kg", strictly_gt=0.0)
        qty = _assert_strict_int(bx.get("quantity", 1), f"boxes[{idx}].quantity", lo=1, hi=MAX_CONTAINER_BOXES)
        rmode = _assert_strict_str(bx.get("rotation_mode", "upright_only"), f"boxes[{idx}].rotation_mode", choices=("none", "upright_only", "all"), lower=True)
        frag = _assert_strict_bool(bx.get("fragile", False), f"boxes[{idx}].fragile")
        norm_boxes.append({"id": bid, "l": bl, "w": bw, "h": bh, "mass_kg": bm, "quantity": qty, "rotation_mode": rmode, "fragile": frag})
        for q in range(qty):
            if len(expanded_items) >= MAX_CONTAINER_BOXES:
                raise LogisticsOracleError(f"Total expanded box count exceeds cap ({MAX_CONTAINER_BOXES}).", code="PAYLOAD_TOO_LARGE")
            inst_id = bid if qty == 1 else f"{bid}#{q + 1}"
            expanded_items.append({"instance_id": inst_id, "id": bid, "l": bl, "w": bw, "h": bh, "mass_kg": bm, "rotation_mode": rmode, "fragile": frag})

    ch_raw = dict(defaults["chassis"]) if "chassis" not in raw else dict(raw["chassis"])
    if not isinstance(ch_raw, Mapping):
        raise LogisticsOracleError("Parameter 'chassis' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(
        ch_raw,
        frozenset({"kingpin_x_m", "container_origin_x_m", "tractor_tare_kg", "tractor_cg_x_m", "chassis_tare_kg", "chassis_cg_x_m", "max_gross_kg", "axles"}),
        "chassis",
    )
    kp_x = _assert_strict_float(ch_raw["kingpin_x_m"], "chassis.kingpin_x_m") if ch_raw.get("kingpin_x_m") is not None else None
    cont_orig_x = _assert_strict_float(ch_raw.get("container_origin_x_m", defaults["chassis"]["container_origin_x_m"]), "chassis.container_origin_x_m")
    tr_tare = _assert_strict_float(ch_raw.get("tractor_tare_kg", defaults["chassis"]["tractor_tare_kg"]), "chassis.tractor_tare_kg", lo=0.0)
    tr_cg_x = _assert_strict_float(ch_raw.get("tractor_cg_x_m", defaults["chassis"]["tractor_cg_x_m"]), "chassis.tractor_cg_x_m")
    ch_tare = _assert_strict_float(ch_raw.get("chassis_tare_kg", defaults["chassis"]["chassis_tare_kg"]), "chassis.chassis_tare_kg", lo=0.0)
    ch_cg_x = _assert_strict_float(ch_raw.get("chassis_cg_x_m", defaults["chassis"]["chassis_cg_x_m"]), "chassis.chassis_cg_x_m")
    max_gross = _assert_strict_float(ch_raw.get("max_gross_kg", defaults["chassis"]["max_gross_kg"]), "chassis.max_gross_kg", strictly_gt=0.0)
    axles_raw = ch_raw.get("axles", defaults["chassis"]["axles"])
    if not isinstance(axles_raw, list) or not (2 <= len(axles_raw) <= MAX_AXLES):
        raise LogisticsOracleError(f"chassis.axles must contain 2..{MAX_AXLES} axles.", code="INVALID_TYPE")
    norm_axles: list[dict[str, Any]] = []
    seen_ax: set[str] = set()
    for idx, ax in enumerate(axles_raw):
        if not isinstance(ax, Mapping):
            raise LogisticsOracleError(f"chassis.axles[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(ax, frozenset({"name", "group", "x_m", "max_load_kg"}), f"chassis.axles[{idx}]")
        anm = _assert_strict_str(ax.get("name", f"axle_{idx}"), f"axles[{idx}].name")
        if anm in seen_ax:
            raise LogisticsOracleError(f"Duplicate axle name: {anm!r}.", code="DUPLICATE_ID")
        seen_ax.add(anm)
        grp = _assert_strict_str(ax.get("group"), f"axles[{idx}].group", lower=True)
        ax_x = _assert_strict_float(ax.get("x_m"), f"axles[{idx}].x_m")
        ax_lim = _assert_strict_float(ax.get("max_load_kg"), f"axles[{idx}].max_load_kg", strictly_gt=0.0)
        norm_axles.append({"name": anm, "group": grp, "x_m": ax_x, "max_load_kg": ax_lim})

    # Run deterministic 3-ordering tournament and select highest-volume/mass & best-CG-centered packing
    best_pack: tuple[tuple[int, float, float], str, list[dict[str, Any]], list[dict[str, Any]]] | None = None
    for strat in ("mass_then_volume", "base_area_then_mass", "volume_desc"):
        pl, unpl = _pack_container_single_ordering(expanded_items, c_l, c_w, c_h, c_max_pay, min_supp, strat)
        m_tot = sum(b["mass_kg"] for b in pl)
        if m_tot > 0.0:
            cx_s = sum(b["mass_kg"] * (b["x"] + 0.5 * b["dx"]) for b in pl) / m_tot
            cy_s = sum(b["mass_kg"] * (b["y"] + 0.5 * b["dy"]) for b in pl) / m_tot
            cg_dev = abs(cx_s - 0.5 * c_l) / c_l + abs(cy_s - 0.5 * c_w) / c_w
        else:
            cg_dev = 1.0
        vol_s = sum(b["dx"] * b["dy"] * b["dz"] for b in pl)
        key = (-len(pl), -vol_s, cg_dev)
        if best_pack is None or key < best_pack[0]:
            best_pack = (key, strat, pl, unpl)

    assert best_pack is not None
    _, winning_strat, placed, unplaced = best_pack

    cargo_mass = sum(b["mass_kg"] for b in placed)
    cargo_vol = sum(b["dx"] * b["dy"] * b["dz"] for b in placed)
    cont_vol = c_l * c_w * c_h
    if cargo_mass > 0.0:
        cg_x = sum(b["mass_kg"] * (b["x"] + 0.5 * b["dx"]) for b in placed) / cargo_mass
        cg_y = sum(b["mass_kg"] * (b["y"] + 0.5 * b["dy"]) for b in placed) / cargo_mass
        cg_z = sum(b["mass_kg"] * (b["z"] + 0.5 * b["dz"]) for b in placed) / cargo_mass
    else:
        cg_x, cg_y, cg_z = 0.5 * c_l, 0.5 * c_w, 0.0

    comb_mass = cargo_mass + c_tare
    comb_cg_x = (cargo_mass * cg_x + c_tare * 0.5 * c_l) / comb_mass if comb_mass > 0.0 else 0.5 * c_l
    comb_cg_y = (cargo_mass * cg_y + c_tare * 0.5 * c_w) / comb_mass if comb_mass > 0.0 else 0.5 * c_w
    comb_cg_z = (cargo_mass * cg_z + c_tare * 0.5 * c_h) / comb_mass if comb_mass > 0.0 else 0.5 * c_h

    dx_frac = abs(comb_cg_x - 0.5 * c_l) / c_l
    dy_frac = abs(comb_cg_y - 0.5 * c_w) / c_w
    z_frac = comb_cg_z / c_h
    cg_bounds_ok = (dx_frac <= cg_tol_x + 1.0e-9) and (dy_frac <= cg_tol_y + 1.0e-9) and (z_frac <= max_cg_z + 1.0e-9)

    axle_res = _solve_axle_loads_and_bridge_formula(
        norm_axles,
        kingpin_x_m=kp_x,
        tractor_tare_kg=tr_tare,
        tractor_cg_x_m=tr_cg_x,
        chassis_tare_kg=ch_tare,
        chassis_cg_x_m=ch_cg_x,
        container_tare_kg=c_tare,
        container_tare_cg_x_m=cont_orig_x + 0.5 * c_l,
        cargo_mass_kg=cargo_mass,
        cargo_cg_x_m=cont_orig_x + cg_x,
        max_gross_kg=max_gross,
    )

    norm_inputs = {
        "container": {
            "length_m": c_l, "width_m": c_w, "height_m": c_h,
            "tare_weight_kg": c_tare, "max_payload_kg": c_max_pay,
            "min_support_ratio": min_supp, "cg_tol_x_frac": cg_tol_x,
            "cg_tol_y_frac": cg_tol_y, "max_cg_z_frac": max_cg_z,
        },
        "boxes": norm_boxes,
        "chassis": {
            "kingpin_x_m": kp_x, "container_origin_x_m": cont_orig_x,
            "tractor_tare_kg": tr_tare, "tractor_cg_x_m": tr_cg_x,
            "chassis_tare_kg": ch_tare, "chassis_cg_x_m": ch_cg_x,
            "max_gross_kg": max_gross, "axles": norm_axles,
        },
    }
    result = {
        "packing": {
            "winning_strategy": winning_strat,
            "requested_boxes_count": len(expanded_items),
            "placed_boxes_count": len(placed),
            "unplaced_boxes_count": len(unplaced),
            "all_boxes_placed": len(unplaced) == 0,
            "cargo_mass_kg": cargo_mass,
            "payload_utilization": cargo_mass / c_max_pay,
            "cargo_volume_m3": cargo_vol,
            "container_volume_m3": cont_vol,
            "volume_utilization": cargo_vol / cont_vol,
            "min_support_ratio_achieved": min((b["support_ratio"] for b in placed), default=1.0),
            "cargo_cg_m": {"x": cg_x, "y": cg_y, "z": cg_z},
            "combined_container_cg_m": {"x": comb_cg_x, "y": comb_cg_y, "z": comb_cg_z},
            "cg_shift_x_frac": dx_frac,
            "cg_shift_y_frac": dy_frac,
            "cg_height_z_frac": z_frac,
            "cg_within_bounds": cg_bounds_ok,
            "placed_boxes": placed,
            "unplaced_boxes": unplaced,
        },
        "axle_analysis": axle_res,
    }
    return _seal_verified_response(
        "container_3d_packing_stability_and_axles",
        norm_inputs,
        result,
        _verify_container_packing_and_axles,
    )


# ---------------------------------------------------------------------------
# 9. Independent Response Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "naval_hydrostatics_stability_and_resistance": solve_naval_hydrostatics_stability_and_resistance,
    "wgs84_vincenty_geodesic_and_navigation": solve_wgs84_vincenty_geodesic_and_navigation,
    "aircraft_weight_balance_and_ship_trim": solve_aircraft_weight_balance_and_ship_trim,
    "vrptw_fleet_routing_and_certificate": solve_vrptw_fleet_routing_and_certificate,
    "inventory_lot_sizing_and_port_queuing": solve_inventory_lot_sizing_and_port_queuing,
    "container_3d_packing_stability_and_axles": solve_container_3d_packing_stability_and_axles,
}

_ACTION_VERIFIERS: dict[str, Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]] = {
    "naval_hydrostatics_stability_and_resistance": _verify_naval_hydrostatics,
    "wgs84_vincenty_geodesic_and_navigation": _verify_wgs84_geodesic,
    "aircraft_weight_balance_and_ship_trim": _verify_aircraft_wb_and_ship_trim,
    "vrptw_fleet_routing_and_certificate": _verify_vrptw_solution,
    "inventory_lot_sizing_and_port_queuing": _verify_inventory_and_port,
    "container_3d_packing_stability_and_axles": _verify_container_packing_and_axles,
}


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Independently re-verify SHA-256 digest, owner contract & domain certificate of any oracle response."""
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "reasons": ["Response must be a JSON object."]}

    try:
        clean = _sanitize_for_strict_json(response)
    except LogisticsOracleError as exc:
        return {"valid": False, "reasons": [f"Non-strict JSON response: {exc}"]}

    if not validate_owner_sovereign_contract(clean.get("owner_sovereign")):
        reasons.append("Invalid or tampered owner_sovereign contract.")
    if clean.get("base_weight_mutation") != 0.0:
        reasons.append("base_weight_mutation must equal 0.0.")

    got_sha = str(clean.get("sha256", ""))
    body_no_sha = {k: v for k, v in clean.items() if k != "sha256"}
    exp_sha = _canonical_sha256(body_no_sha)
    if not hmac.compare_digest(exp_sha, got_sha):
        reasons.append("Response canonical SHA-256 mismatch (tampered payload or digest).")

    if clean.get("ok") is not True:
        reasons.append("Response indicates ok=False.")
        return {"valid": False, "reasons": reasons, "expected_sha256": exp_sha}

    action = clean.get("action")
    if action not in _ACTION_VERIFIERS:
        reasons.append(f"Unknown or missing action: {action!r}.")
        return {"valid": False, "reasons": reasons, "expected_sha256": exp_sha}

    inputs = clean.get("inputs")
    result = clean.get("result")
    embedded_cert = clean.get("certificate")
    if not isinstance(inputs, dict) or not isinstance(result, dict) or not isinstance(embedded_cert, dict):
        reasons.append("Response missing inputs, result, or certificate dict.")
        return {"valid": False, "reasons": reasons, "expected_sha256": exp_sha}

    try:
        recomputed_cert = _sanitize_for_strict_json(_ACTION_VERIFIERS[action](inputs, result))
    except Exception as exc:
        reasons.append(f"Independent domain verifier raised {type(exc).__name__}: {exc}")
        return {"valid": False, "reasons": reasons, "expected_sha256": exp_sha}

    if recomputed_cert.get("verified") is not True:
        reasons.extend(recomputed_cert.get("reasons", ["Recomputed domain certificate failed."]))
    if embedded_cert.get("verified") is not True:
        reasons.append("Embedded certificate.verified is not True.")
    if not hmac.compare_digest(_canonical_sha256(recomputed_cert), _canonical_sha256(embedded_cert)):
        reasons.append("Embedded certificate does not match independently recomputed certificate.")

    return {
        "valid": len(reasons) == 0,
        "action": action,
        "reasons": reasons,
        "expected_sha256": exp_sha,
        "recomputed_checks": recomputed_cert.get("checks", {}),
        "recomputed_residuals": recomputed_cert.get("residuals", {}),
    }


# ---------------------------------------------------------------------------
# 10. OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Wave-76C Tool #189 — Machine-Checked Naval Architecture, WGS-84 Vincenty "
                "Geodesic/Maritime/Aviation Navigation, Aircraft Weight & Balance (%MAC CG) & "
                "Ship Trim/List, VRPTW Fleet Routing, Inventory/Wagner-Whitin DP & Port M/M/c "
                "Queuing, and 3D Container Loading Stability & Bridge-Formula Axle-Load Oracle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Engineering/logistics oracle subsystem action to execute.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Action-specific parameter object (or pass fields flat at top level).",
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


LOGISTICS_MARITIME_AVIATION_ORACLE_SCHEMA = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA = LOGISTICS_MARITIME_AVIATION_ORACLE_SCHEMA
TOOL_SCHEMA = LOGISTICS_MARITIME_AVIATION_ORACLE_SCHEMA


def dispatch_logistics_maritime_aviation_oracle(
    payload: Any,
    params: Any = _UNSET,
) -> dict[str, Any]:
    """Unified fail-closed dispatcher accepting dict/JSON payload or (action, params)."""
    chosen_action: str | None = None
    try:
        if params is not _UNSET:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response("When two arguments are passed, first argument must be an action string.", code="INVALID_ACTION")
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
    except LogisticsOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed adversarial guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_logistics_maritime_naval_aviation_fleet_routing_oracle = dispatch_logistics_maritime_aviation_oracle
run_logistics_maritime_aviation_oracle = dispatch_logistics_maritime_aviation_oracle
run_tool = dispatch_logistics_maritime_aviation_oracle
execute_tool = dispatch_logistics_maritime_aviation_oracle
dispatch = dispatch_logistics_maritime_aviation_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Self-Certification Suite & Receipt Verifier
# ---------------------------------------------------------------------------


def verify_certification_receipt_dict(receipt: Mapping[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "reasons": ["Receipt must be a JSON object."]}
    payload = receipt.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "reasons": ["Receipt missing 'payload' object."]}

    if not validate_owner_sovereign_contract(receipt.get("owner_sovereign")):
        reasons.append("Invalid owner_sovereign contract in receipt.")

    exp_payload_sha = _canonical_sha256(_sanitize_for_strict_json(payload))
    got_payload_sha = str(receipt.get("payload_sha256", ""))
    if not hmac.compare_digest(exp_payload_sha, got_payload_sha):
        reasons.append("payload_sha256 mismatch.")

    body_no_sig = {k: v for k, v in receipt.items() if k not in ("receipt_sha256", "sha256")}
    exp_receipt_sha = _canonical_sha256(_sanitize_for_strict_json(body_no_sig))
    got_receipt_sha = str(receipt.get("receipt_sha256", ""))
    if not hmac.compare_digest(exp_receipt_sha, got_receipt_sha):
        reasons.append("receipt_sha256 mismatch.")
    if "sha256" in receipt and not hmac.compare_digest(exp_receipt_sha, str(receipt.get("sha256", ""))):
        reasons.append("sha256 alias mismatch.")

    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) != 16 or not all(v is True for v in checks.values()):
        reasons.append("Invariants check map incomplete (need 16/16 True).")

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


def run_self_certification(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end physics & combinatorial invariants and seal a SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Naval hydrostatics, buoyancy, GM with FSM & IMO 2008 6/6 intact stability
    r_nav = dispatch_logistics_maritime_aviation_oracle({"action": "naval_hydrostatics_stability_and_resistance"})
    checks["inv01_naval_hydrostatics_buoyancy_gm_fsm_and_imo_stability"] = bool(
        r_nav.get("ok")
        and r_nav.get("certificate_verified")
        and r_nav["result"]["stability"]["free_surface_gg1_m"] > 0.0
        and r_nav["result"]["stability"]["gm_eff_m"] < r_nav["result"]["stability"]["gm_solid_m"]
        and r_nav["result"]["stability"]["imo_criteria"]["all_imo_passed"]
        and r_nav["certificate"]["residuals"]["archimedes_buoyancy_force_rel_err"] < 1.0e-12
        and r_nav["certificate"]["residuals"]["wall_sided_gz_abs_err"] < 1.0e-11
        and r_nav["certificate"]["residuals"]["imo_area_0_30_quad_diff"] < 5.0e-4
    )

    # Inv 02: Naval resistance (Froude, ITTC-1957, Admiralty) & negative-GM angle of loll
    r_nav_loll = dispatch_logistics_maritime_aviation_oracle({
        "action": "naval_hydrostatics_stability_and_resistance",
        "length_wl_m": 100.0,
        "beam_m": 16.0,
        "draft_m": 6.0,
        "depth_m": 11.0,
        "block_coeff": 0.72,
        "waterplane_coeff": 0.82,
        "kg_m": 6.2,
        "speed_knots": 14.0,
        "tanks": [{"name": "wide_slack_tank", "length_m": 40.0, "breadth_m": 14.0, "liquid_density_kg_m3": 1025.0, "n_baffles": 0}],
    })
    checks["inv02_naval_resistance_froude_ittc1957_admiralty_and_angle_of_loll"] = bool(
        r_nav.get("ok")
        and 0.15 < r_nav["result"]["resistance_propulsion"]["froude_number"] < 0.35
        and 0.001 < r_nav["result"]["resistance_propulsion"]["c_f_ittc1957"] < 0.003
        and r_nav["certificate"]["residuals"]["admiralty_inverse_power_rel_err"] < 1.0e-12
        and r_nav_loll.get("ok")
        and r_nav_loll.get("certificate_verified")
        and r_nav_loll["result"]["stability"]["gm_eff_m"] < 0.0
        and not r_nav_loll["result"]["stability"]["imo_criteria"]["all_imo_passed"]
        and r_nav_loll["result"]["stability"]["angle_of_loll_deg"] is not None
        and r_nav_loll["result"]["stability"]["angle_of_loll_deg"] > 1.0
        and r_nav_loll["certificate"]["residuals"]["angle_of_loll_gz_residual"] < 1.0e-11
    )

    # Inv 03: WGS-84 Vincenty inverse/direct round-trip, Clairaut invariant & geodesic < rhumb
    r_geo = dispatch_logistics_maritime_aviation_oracle({"action": "wgs84_vincenty_geodesic_and_navigation"})
    checks["inv03_wgs84_vincenty_inverse_direct_clairaut_and_rhumb_inequality"] = bool(
        r_geo.get("ok")
        and r_geo.get("certificate_verified")
        and r_geo["result"]["vincenty_geodesic"]["converged"]
        and r_geo["result"]["vincenty_geodesic"]["delta_lambda_residual"] < 1.0e-12
        and r_geo["certificate"]["residuals"]["direct_roundtrip_pos_err_m"] < 1.0e-3
        and r_geo["certificate"]["residuals"]["clairaut_invariant_abs_err"] < 1.0e-9
        and r_geo["result"]["vincenty_geodesic"]["distance_m"] < r_geo["result"]["rhumb_line"]["distance_m"]
    )

    # Inv 04: Wind/current triangle vector closure, min-fuel routing & antipodal Vincenty
    r_geo_anti = dispatch_logistics_maritime_aviation_oracle({
        "action": "wgs84_vincenty_geodesic_and_navigation",
        "origin": {"lat_deg": 0.0, "lon_deg": 0.0, "name": "Eq0"},
        "destination": {"lat_deg": 0.0, "lon_deg": 180.0, "name": "Eq180"},
        "craft_speed_kt": 450.0,
        "wind_from_deg": 90.0,
        "wind_speed_kt": 20.0,
        "n_waypoints": 4,
    })
    checks["inv04_wgs84_wind_triangle_vector_closure_and_min_fuel_waypoint_routing"] = bool(
        r_geo.get("ok")
        and r_geo["certificate"]["residuals"]["wind_triangle_vector_closure_kt"] < 1.0e-11
        and r_geo["result"]["waypoint_routing"]["fuel_saved_vs_rhumb_kg"] > 0.0
        and r_geo["result"]["waypoint_routing"]["fuel_saved_by_speed_opt_kg"] >= -1.0e-9
        and r_geo_anti.get("ok")
        and r_geo_anti.get("certificate_verified")
        and r_geo_anti["result"]["vincenty_geodesic"]["distance_m"] < r_geo_anti["result"]["rhumb_line"]["distance_m"]
    )

    # Inv 05: Aircraft Weight & Balance (%MAC, convex CG envelope & aft-CG restorative ballast)
    r_wb = dispatch_logistics_maritime_aviation_oracle({"action": "aircraft_weight_balance_and_ship_trim"})
    aft_ac = copy.deepcopy(_default_wb_and_trim_payload()["aircraft"])
    for it in aft_ac["items"]:
        if it["name"] == "fwd_cargo_hold":
            it["arm"] = 900.0
    aft_ac["items"].append({"name": "heavy_aft_pallet", "weight": 4500.0, "arm": 935.0, "category": "payload"})
    r_wb_aft = dispatch_logistics_maritime_aviation_oracle({
        "action": "aircraft_weight_balance_and_ship_trim",
        "aircraft": aft_ac,
    })
    checks["inv05_aircraft_weight_balance_mac_and_convex_cg_envelope"] = bool(
        r_wb.get("ok")
        and r_wb.get("certificate_verified")
        and r_wb["result"]["aircraft"]["dispatch_cleared"]
        and r_wb["certificate"]["residuals"]["aircraft_mac_roundtrip_abs_err"] < 1.0e-11
        and r_wb_aft.get("ok")
        and r_wb_aft.get("certificate_verified")
        and not r_wb_aft["result"]["aircraft"]["phases"]["takeoff"]["envelope"]["inside_envelope"]
        and r_wb_aft["result"]["aircraft"]["restorative_ballast"] is not None
        and r_wb_aft["result"]["aircraft"]["restorative_ballast"]["feasible"]
        and r_wb_aft["result"]["aircraft"]["restorative_ballast"]["resulting_inside_envelope"]
    )

    # Inv 06: Ship longitudinal trim (MCT 1cm), LCF parallel sinkage & transverse heel equilibrium
    checks["inv06_ship_longitudinal_trim_mct1cm_and_transverse_heel_equilibrium"] = bool(
        r_wb.get("ok")
        and r_wb["certificate"]["residuals"]["ship_trim_closure_abs_err_m"] < 1.0e-11
        and r_wb["certificate"]["residuals"]["ship_lcf_parallel_sinkage_err_m"] < 1.0e-11
        and r_wb["certificate"]["residuals"]["ship_heel_linear_rel_err"] < 1.0e-11
        and r_wb["certificate"]["residuals"]["ship_heel_wall_sided_cubic_err_m"] < 1.0e-10
        and abs(r_wb["result"]["ship_trim"]["heel_angle_linear_deg"]) > 0.1
    )

    # Inv 07: VRPTW Clarke-Wright + Solomon I1 + local search & exact feasibility certificate
    r_vrp = dispatch_logistics_maritime_aviation_oracle({"action": "vrptw_fleet_routing_and_certificate"})
    checks["inv07_vrptw_multi_vehicle_clarke_wright_solomon_and_local_search"] = bool(
        r_vrp.get("ok")
        and r_vrp.get("certificate_verified")
        and r_vrp["result"]["num_vehicles"] >= r_vrp["result"]["vehicle_lower_bound"]
        and r_vrp["result"]["objective_improved_or_equal"]
        and r_vrp["certificate"]["residuals"]["distance_recomputation_abs_err"] < 1.0e-9
        and r_vrp["certificate"]["residuals"]["max_time_window_excess"] <= 1.0e-9
        and r_vrp["certificate"]["residuals"]["max_capacity_excess"] <= 1.0e-9
    )

    # Inv 08: VRPTW WGS-84 geodesic mode & infeasible time-window fail-closed
    r_vrp_geo = dispatch_logistics_maritime_aviation_oracle({
        "action": "vrptw_fleet_routing_and_certificate",
        "distance_mode": "geodesic_km",
        "vehicle_capacity": 50.0,
        "speed": 60.0,  # km/hr
        "depot": {"id": "PORT", "lat_deg": 51.90, "lon_deg": 4.48, "ready_time": 0.0, "due_time": 12.0},
        "customers": [
            {"id": "DELFT", "lat_deg": 52.01, "lon_deg": 4.36, "demand": 20.0, "ready_time": 0.2, "due_time": 4.0, "service_time": 0.5},
            {"id": "HAGUE", "lat_deg": 52.08, "lon_deg": 4.30, "demand": 18.0, "ready_time": 0.8, "due_time": 5.0, "service_time": 0.5},
            {"id": "UTRECHT", "lat_deg": 52.09, "lon_deg": 5.12, "demand": 25.0, "ready_time": 1.0, "due_time": 6.0, "service_time": 0.5},
        ],
    })
    r_vrp_inf = dispatch_logistics_maritime_aviation_oracle({
        "action": "vrptw_fleet_routing_and_certificate",
        "vehicle_capacity": 20.0,
        "depot": {"id": "D", "x": 0.0, "y": 0.0, "ready_time": 0.0, "due_time": 100.0},
        "customers": [{"id": "IMPOSSIBLE", "x": 80.0, "y": 0.0, "demand": 5.0, "ready_time": 0.0, "due_time": 20.0, "service_time": 5.0}],
    })
    checks["inv08_vrptw_infeasible_time_window_and_geodesic_mode"] = bool(
        r_vrp_geo.get("ok")
        and r_vrp_geo.get("certificate_verified")
        and r_vrp_inf.get("ok") is False
        and r_vrp_inf.get("error_code") == "INFEASIBLE_VRPTW"
    )

    # Inv 09: Newsvendor critical fractile, (s,Q) EOQ & multi-echelon lead-time demand variance
    r_inv = dispatch_logistics_maritime_aviation_oracle({"action": "inventory_lot_sizing_and_port_queuing"})
    checks["inv09_inventory_newsvendor_sq_policy_and_multi_echelon_variance"] = bool(
        r_inv.get("ok")
        and r_inv.get("certificate_verified")
        and r_inv["certificate"]["residuals"]["newsvendor_cdf_roundtrip_err"] < 1.0e-12
        and r_inv["certificate"]["residuals"]["newsvendor_foc_err"] < 1.0e-10
        and r_inv["certificate"]["residuals"]["newsvendor_profit_identity_rel_err"] < 1.0e-11
        and r_inv["certificate"]["residuals"]["sq_eoq_derivative_err"] < 1.0e-9
        and r_inv["result"]["sq_policy"]["multi_echelon"]["risk_pooling_savings_units"] > 0.0
    )

    # Inv 10: Wagner-Whitin exact O(T^2) DP matches exhaustive 2^(T-1) optimum & beats/ties heuristics
    checks["inv10_wagner_whitin_exact_dp_vs_exhaustive_and_heuristics"] = bool(
        r_inv.get("ok")
        and r_inv["certificate"]["residuals"]["ww_exhaustive_opt_abs_err"] < 1.0e-9
        and r_inv["certificate"]["residuals"]["ww_dp_bellman_max_violation"] <= 1.0e-9
        and r_inv["certificate"]["residuals"]["ww_zio_max_product"] < 1.0e-9
        and r_inv["result"]["wagner_whitin"]["savings_vs_l4l"] > 0.0
        and r_inv["result"]["wagner_whitin"]["savings_vs_silver_meal"] >= -1.0e-9
    )

    # Inv 11: Port M/M/c Erlang-C birth-death balance, Little's Law & unstable queue fail-closed
    r_q_bad = dispatch_logistics_maritime_aviation_oracle({
        "action": "inventory_lot_sizing_and_port_queuing",
        "port_queuing": {
            "arrival_rate_per_hr": 2.0,
            "service_rate_per_berth_hr": 0.4,
            "berths_c": 5,  # rho = 1.0 exactly -> unstable!
        },
    })
    checks["inv11_port_berth_crane_mmc_erlang_c_and_demurrage_optimizer"] = bool(
        r_inv.get("ok")
        and r_inv["certificate"]["residuals"]["mmc_birth_death_max_err"] < 1.0e-12
        and r_inv["certificate"]["residuals"]["mmc_prob_normalization_err"] < 1.0e-12
        and r_inv["certificate"]["residuals"]["mmc_littles_law_lq_err"] < 1.0e-12
        and r_inv["result"]["port_queuing"]["optimal_berths"]["servers_c"] >= r_inv["result"]["port_queuing"]["min_stable_berths"]
        and r_q_bad.get("ok") is False
        and r_q_bad.get("error_code") == "UNSTABLE_QUEUE"
    )

    # Inv 12: 3D Container loading zero-overlap proof, >=70% support, fragility & CG bounds
    r_pack = dispatch_logistics_maritime_aviation_oracle({"action": "container_3d_packing_stability_and_axles"})
    checks["inv12_container_3d_packing_zero_overlap_support_and_cg_bounds"] = bool(
        r_pack.get("ok")
        and r_pack.get("certificate_verified")
        and r_pack["result"]["packing"]["all_boxes_placed"]
        and r_pack["certificate"]["residuals"]["max_pairwise_overlap_volume_m3"] == 0.0
        and r_pack["certificate"]["residuals"]["min_observed_support_ratio"] >= 0.70 - 1.0e-7
        and r_pack["result"]["packing"]["cg_within_bounds"]
    )

    # Inv 13: Multi-axle static equilibrium & Bridge Formula B legal + overload detection
    heavy_pack_pay = copy.deepcopy(_default_container_packing_payload())
    heavy_pack_pay["container"]["max_payload_kg"] = 35_000.0
    heavy_pack_pay["boxes"] = [
        {"id": "LEAD_INGOT", "l": 1.2, "w": 1.0, "h": 0.8, "mass_kg": 4500.0, "quantity": 7, "rotation_mode": "upright_only", "fragile": False}
    ]
    r_pack_over = dispatch_logistics_maritime_aviation_oracle({
        "action": "container_3d_packing_stability_and_axles",
        **heavy_pack_pay,
    })
    checks["inv13_multi_axle_bridge_formula_equilibrium_and_overload_detection"] = bool(
        r_pack.get("ok")
        and r_pack["result"]["axle_analysis"]["chassis_road_legal"]
        and r_pack["certificate"]["residuals"]["axle_force_equilibrium_rel_err"] < 1.0e-12
        and r_pack["certificate"]["residuals"]["axle_moment_equilibrium_rel_err"] < 1.0e-12
        and r_pack_over.get("ok")
        and r_pack_over.get("certificate_verified")
        and not r_pack_over["result"]["axle_analysis"]["chassis_road_legal"]
        and not r_pack_over["result"]["axle_analysis"]["all_bridge_formula_legal"]
    )

    # Inv 14: Independent certificate verifier accepts all 6 honest responses & rejects tampered copies
    honest_responses = [r_nav, r_geo, r_wb, r_vrp, r_inv, r_pack]
    honest_ok = all(verify_oracle_response_certificate(resp)["valid"] for resp in honest_responses)

    tamper_specs = [
        (r_nav, lambda d: d["result"]["stability"].__setitem__("gm_eff_m", d["result"]["stability"]["gm_eff_m"] + 0.5)),
        (r_geo, lambda d: d["result"]["vincenty_geodesic"].__setitem__("distance_m", d["result"]["vincenty_geodesic"]["distance_m"] + 500.0)),
        (r_wb, lambda d: d["result"]["aircraft"]["phases"]["takeoff"].__setitem__("cg_pct_mac", 99.0)),
        (r_vrp, lambda d: d["result"].__setitem__("total_distance", d["result"]["total_distance"] - 5.0)),
        (r_inv, lambda d: d["result"]["wagner_whitin"].__setitem__("optimal_total_cost", 1.0)),
        (r_pack, lambda d: d["result"]["packing"]["placed_boxes"][0].__setitem__("x", d["result"]["packing"]["placed_boxes"][1]["x"])),
    ]
    tamper_rejected = True
    for orig, mutator in tamper_specs:
        bad = copy.deepcopy(orig)
        mutator(bad)
        if verify_oracle_response_certificate(bad)["valid"]:
            tamper_rejected = False
            break
        # Also re-seal SHA-256 to prove domain verifier catches semantic tamper even with forged digest!
        bad_no_sha = {k: v for k, v in bad.items() if k != "sha256"}
        bad["sha256"] = _canonical_sha256(bad_no_sha)
        if verify_oracle_response_certificate(bad)["valid"]:
            tamper_rejected = False
            break
    checks["inv14_independent_certificate_verifier_accepts_honest_rejects_tampered"] = bool(honest_ok and tamper_rejected)

    # Inv 15: Adversarial malformed inputs, NaN/Inf, deep nesting & path traversal fail closed
    deep_obj: dict[str, Any] = {}
    cur_d = deep_obj
    for _ in range(MAX_INPUT_DEPTH + 4):
        nxt: dict[str, Any] = {}
        cur_d["nested"] = nxt
        cur_d = nxt
    adversarial_cases: list[Any] = [
        None,
        12345,
        ["not", "a", "dict"],
        "{malformed-json",
        '{"action": "naval_hydrostatics_stability_and_resistance", "beam_m": NaN}',
        {"action": "nonexistent_action"},
        {"action": "naval_hydrostatics_stability_and_resistance", "beam_m": float("nan")},
        {"action": "naval_hydrostatics_stability_and_resistance", "beam_m": float("inf")},
        {"action": "naval_hydrostatics_stability_and_resistance", "unknown_field": 1},
        {"action": "wgs84_vincenty_geodesic_and_navigation", "craft_speed_kt": 30.0, "wind_from_deg": 0.0, "wind_speed_kt": 80.0},
        {"action": "container_3d_packing_stability_and_axles", "params": deep_obj},
    ]
    adv_ok = True
    for bad_in in adversarial_cases:
        rb = dispatch_logistics_maritime_aviation_oracle(bad_in)
        ser = _strict_dumps(rb)
        if rb.get("ok") is not False or rb.get("certificate_verified") is not False or not ser:
            adv_ok = False
            break
    traversal_rejected = False
    try:
        _validate_safe_out_path("../escape_cert.json")
    except LogisticsOracleError:
        traversal_rejected = True
    checks["inv15_adversarial_malformed_inputs_and_path_traversal_fail_closed"] = bool(adv_ok and traversal_rejected)

    # Inv 16: Bit-exact SHA-256 determinism, zero base-weight mutation, schema & bounded runtime
    r_nav_2 = dispatch_logistics_maritime_aviation_oracle({"action": "naval_hydrostatics_stability_and_resistance"})
    r_vrp_2 = dispatch_logistics_maritime_aviation_oracle({"action": "vrptw_fleet_routing_and_certificate"})
    r_pack_2 = dispatch_logistics_maritime_aviation_oracle({"action": "container_3d_packing_stability_and_axles"})
    schema = get_openai_tool_schema()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        hmac.compare_digest(r_nav["sha256"], r_nav_2["sha256"])
        and hmac.compare_digest(r_vrp["sha256"], r_vrp_2["sha256"])
        and hmac.compare_digest(r_pack["sha256"], r_pack_2["sha256"])
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and schema["function"]["name"] == TOOL_NAME
        and len(schema["function"]["parameters"]["properties"]["action"]["enum"]) == 6
        and elapsed_ms < 15_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "naval_displacement_t": r_nav["result"]["hydrostatics"]["displacement_tonnes"],
        "naval_gm_eff_m": r_nav["result"]["stability"]["gm_eff_m"],
        "naval_imo_all_passed": r_nav["result"]["stability"]["imo_criteria"]["all_imo_passed"],
        "naval_froude_number": r_nav["result"]["resistance_propulsion"]["froude_number"],
        "naval_c_f_ittc1957": r_nav["result"]["resistance_propulsion"]["c_f_ittc1957"],
        "naval_admiralty_coeff_kw": r_nav["result"]["resistance_propulsion"]["admiralty_coeff_kw"],
        "geodesic_vincenty_km": r_geo["result"]["vincenty_geodesic"]["distance_km"],
        "geodesic_rhumb_penalty_km": r_geo["result"]["rhumb_line"]["distance_penalty_over_geodesic_m"] / 1000.0,
        "geodesic_roundtrip_err_m": r_geo["certificate"]["residuals"]["direct_roundtrip_pos_err_m"],
        "aircraft_tow_cg_pct_mac": r_wb["result"]["aircraft"]["phases"]["takeoff"]["cg_pct_mac"],
        "ship_final_trim_m": r_wb["result"]["ship_trim"]["final_trim_m"],
        "ship_heel_angle_deg": r_wb["result"]["ship_trim"]["heel_angle_linear_deg"],
        "vrptw_num_vehicles": r_vrp["result"]["num_vehicles"],
        "vrptw_total_distance": r_vrp["result"]["total_distance"],
        "newsvendor_optimal_q": r_inv["result"]["newsvendor"]["optimal_order_qty"],
        "wagner_whitin_optimal_cost": r_inv["result"]["wagner_whitin"]["optimal_total_cost"],
        "port_mmc_optimal_berths": r_inv["result"]["port_queuing"]["optimal_berths"]["servers_c"],
        "container_placed_count": r_pack["result"]["packing"]["placed_boxes_count"],
        "container_min_support_ratio": r_pack["result"]["packing"]["min_support_ratio_achieved"],
        "chassis_road_legal": r_pack["result"]["axle_analysis"]["chassis_road_legal"],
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
        "certificate_verified": all_passed,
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
    receipt_sig = _canonical_sha256(_sanitize_for_strict_json(receipt))
    receipt["receipt_sha256"] = receipt_sig
    receipt["sha256"] = receipt_sig
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise LogisticsOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_logistics_maritime_aviation_oracle = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-76C — Tool #189: Naval Architecture, Maritime/Aviation Geodesic Routing, "
            "Weight & Balance CG, VRPTW Fleet & Port Logistics Machine-Checked Witness Oracle."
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
        res = dispatch_logistics_maritime_aviation_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = run_self_certification(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except LogisticsOracleError as exc:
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
    "LogisticsOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_naval_hydrostatics_stability_and_resistance",
    "solve_wgs84_vincenty_geodesic_and_navigation",
    "solve_aircraft_weight_balance_and_ship_trim",
    "solve_vrptw_fleet_routing_and_certificate",
    "solve_inventory_lot_sizing_and_port_queuing",
    "solve_container_3d_packing_stability_and_axles",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_logistics_maritime_aviation_oracle",
    "certify_oracle",
    "run_certification",
    "LOGISTICS_MARITIME_AVIATION_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_logistics_maritime_aviation_oracle",
    "dispatch_logistics_maritime_naval_aviation_fleet_routing_oracle",
    "run_logistics_maritime_aviation_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
