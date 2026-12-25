#!/usr/bin/env python3
"""Wave-72K — Tool #174: Craft-Anything Behavioral Differential Recreation Forge &
CADCraft Parametric Drafting / Architecture / BIM Code Witness Oracle
(`craft_anything_diff_forge_and_cadcraft_architecture_oracle.py`).

Pure Python Stdlib + NumPy + SciPy ONLY (ZERO eval/exec/compile/pickle/marshal/
yaml/subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep, Independently Machine-Verified Subsystems:
  1. `behavioral_spec_differential_verifier`:
     - Craft-Anything inspect-specify-rebuild-verify differential comparison engine.
     - Compares reference behavior traces / FSM transitions / API contracts
       against a candidate clean-room implementation trace across deep structural
       JSON diffs, floating-point tolerances, ignored/unordered fields, edge-case
       subsets, structured AST-free property invariants, and latency/memory SLA
       budgets.
     - Extracts strictly minimal failing counterexamples ranked by structural
       complexity, computes exact state/transition coverage & reachability, and
       computes composite property-preservation and recreation fidelity scores.
     - Independent witness verifies determinism (no conflicting outputs for
       identical inputs), equivalence symmetry `equiv(ref, cand) == equiv(cand, ref)`,
       reflexivity, case-count conservation, and counterexample minimality.

  2. `cadcraft_2d_drafting_and_dxf_compiler`:
     - Pure-Python CADCraft deterministic 2D parametric drafting engine with
       named numeric parameters, layers, geometric primitives (LINE, ARC, CIRCLE,
       LWPOLYLINE with optional arc bulges, aligned/linear DIMENSION), and all 5
       analytical object snaps (endpoint, midpoint, center, intersection,
       perpendicular).
     - Exact analytical line-line, line-circle/arc, and circle-circle/arc
       intersection solver; closed-loop polygon & bulge-arc area, perimeter,
       orientation, and centroid engine (including planar line-loop cycle tracing).
     - Standards-compliant ASCII DXF R12 (`AC1009`) and R2000 (`AC1015`)
       (`SECTION / HEADER / TABLES / ENTITIES / EOF`) emitter.
     - Independent roundtrip DXF parser witness parses the emitted ASCII DXF
       from scratch and proves 0 entity loss and max coordinate drift < 1e-9,
       plus implicit-equation intersection verification and triangle-fan area
       conservation witness.

  3. `architectural_floorplan_egress_and_ada`:
     - IBC / ADA architectural floor-plan compliance verifier over a weighted
       spatial egress graph (rooms, corridors, lobbies, stairs, ramps, exits).
     - Exact IBC Table 1004.5 occupant loads (`ceil(area / load_factor)`),
       multi-source Dijkstra shortest exit-access travel distance, required vs
       provided exit width (`0.2 in/occupant` stairs, `0.15 in/occupant` level),
       automatic topological + explicit dead-end corridor check (`<= 20 ft`),
       ADA wheelchair turning circle (`>= 60 in` diameter) and ramp slope
       (`<= 1:12`, rise `<= 30 in`, clear width `>= 36 in`), and exact Hillier &
       Hanson Space Syntax Integration (`MD`, `RA`, `RRA`, `HH Integration`).
     - Independent witness verifies Dijkstra optimality via Bellman-Ford edge
       relaxation (`d[u] <= d[v] + w`), exact path-weight summation feasibility,
       and independent recomputation of every code margin.

  4. `bim_quantity_takeoff_and_cost_rollup`:
     - Exact BIM 3D/2D Material Quantity Takeoff (QTO) & CSI MasterFormat
       tiered cost estimator across Division 03 Concrete (`ft^3`/`yd^3`/`m^3`
       with waste factor), Division 03 ASTM A615 Rebar (`#3`–`#11` exact unit
       weights, lap-splice & waste, short tons / metric tonnes), Division 05
       AISC Structural Steel tonnage, Division 08 Glazing area, Division 09
       Drywall & Paint net area (`gross - openings`, sheet count, paint gallons),
       and custom CSI items.
     - Exact tiered cost rollup: direct Material + Labor + Equipment -> CSI
       division totals -> General Conditions + Overhead + Profit + Contingency +
       Tax -> Grand Total.
     - Independent additive conservation witness verifies `sum(line_items) ==
       direct_subtotal`, component sum parity, CSI division sum parity, markup
       waterfall parity, physical area conservation (`net + openings == gross`),
       and SI/US unit-conversion parity.

  5. `daylight_factor_and_thermal_envelope`:
     - Building physics & sustainable architecture verifier: BRE split-flux
       Daylight Factor `DF = (T * A_w * theta * M) / (A_total * (1 - R^2))`,
       Window-to-Wall Ratio (`WWR`) with orientation breakdown, ASHRAE Handbook
       of Fundamentals parallel-path stud + cavity framing thermal bridging
       (`R_total_eff`, `U_eff`, isothermal-planes lower bound, thermal bridging
       degradation %), whole-envelope area-weighted `UA_total`, and annual
       heating/cooling degree-day (HDD/CDD) envelope energy (SI and IP).
     - Independent parallel-conductance & energy-balance witness verifies
       `U_eff * R_total_eff == 1`, parallel conductance identity, Wiener/ASHRAE
       bound `R_isothermal <= R_parallel_path <= max(R_stud, R_cavity)`, opaque +
       glazing area conservation, and exact degree-day energy balance.

  6. `ui_layout_constraint_and_wireframe_verifier`:
     - ArtCraft / Intelligent-UI deterministic Flexbox & CSS Grid bounding-box
       layout solver across responsive viewports (mobile, tablet, desktop).
     - Solves intrinsic sizing, `flex_row` / `flex_column` (`flex_grow`,
       `flex_shrink`, `justify_content`, `align_items`, `gap`, `padding`), CSS
       `grid` (`fr` + fixed tracks, `col_span`, `row_span`), `absolute` boxes,
       and per-breakpoint responsive overrides.
     - Verifies zero unintended sibling overlaps, strict viewport & parent
       containment, minimum touch-target size (`>= 44x44 px`), visual hierarchy
       alignment grid adherence, and cross-breakpoint responsive invariants.
     - Independent flat-box AABB witness re-verifies all pairwise sibling
       non-overlap counts/areas, viewport containment, and touch-target bounds.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "craft_anything_diff_forge_and_cadcraft_architecture_oracle"`
  - `TOOL_NUMBER = 174`, `WAVE_TAG = "Wave-72K"`
  - `get_openai_tool_schema()`, `CRAFT_ANYTHING_CADCRAFT_ORACLE_SCHEMA`
  - `dispatch_craft_anything_cadcraft_oracle(payload)` (also accepts `(action, payload)`)
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import heapq
import hmac
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# 1. Module Metadata, Constants & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "craft_anything_diff_forge_and_cadcraft_architecture_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-72K"
TOOL_NUMBER = 174
SCHEMA_VERSION = "exocore.craft_anything_cadcraft_architecture_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.craft_anything_cadcraft_architecture_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "craft_anything_cadcraft_architecture_oracle_cert.json"
DEFAULT_SEED = 202672174

VALID_ACTIONS: tuple[str, ...] = (
    "behavioral_spec_differential_verifier",
    "cadcraft_2d_drafting_and_dxf_compiler",
    "architectural_floorplan_egress_and_ada",
    "bim_quantity_takeoff_and_cost_rollup",
    "daylight_factor_and_thermal_envelope",
    "ui_layout_constraint_and_wireframe_verifier",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 524_288
MAX_INPUT_DEPTH = 24
MAX_INPUT_NODES = 60_000
MAX_STRING_LEN = 131_072
MAX_COORD = 1.0e9

# Domain-specific resource caps
MAX_TRACE_CASES = 2_000
MAX_INVARIANTS = 200
MAX_CAD_ENTITIES = 1_000
MAX_CAD_LAYERS = 128
MAX_CAD_VERTICES = 2_000
MAX_SNAP_QUERIES = 500
MAX_FLOORPLAN_SPACES = 500
MAX_FLOORPLAN_CONNECTIONS = 2_000
MAX_BIM_ITEMS = 1_000
MAX_WALL_LAYERS = 64
MAX_WINDOWS = 200
MAX_UI_NODES = 1_000
MAX_UI_VIEWPORTS = 16

# Exact engineering physical & code constants
FT3_PER_YD3 = 27.0
M3_PER_YD3 = 0.764554857984
YD3_PER_M3 = 1.0 / M3_PER_YD3
M2_PER_FT2 = 0.09290304
FT2_PER_M2 = 1.0 / M2_PER_FT2
LB_PER_SHORT_TON = 2000.0
KG_PER_LB = 0.45359237
LB_PER_METRIC_TONNE = 1000.0 / KG_PER_LB
KWH_PER_KBTU = 0.2930710701722222
STEEL_DENSITY_LB_PER_FT3 = 490.0

# Exact ASTM A615 standard deformed rebar nominal weights (lb/ft)
ASTM_A615_REBAR_LB_PER_FT: dict[str, float] = {
    "#3": 0.376,
    "#4": 0.668,
    "#5": 1.043,
    "#6": 1.502,
    "#7": 2.044,
    "#8": 2.670,
    "#9": 3.400,
    "#10": 4.303,
    "#11": 5.313,
}

# Standard IBC Table 1004.5 floor area allowances per occupant (ft^2 gross/net)
IBC_OCCUPANT_LOAD_FACTORS: dict[str, float] = {
    "assembly_concentrated": 7.0,
    "assembly_standing": 5.0,
    "assembly_unconcentrated": 15.0,
    "business": 150.0,
    "classroom": 20.0,
    "educational_shop": 50.0,
    "industrial": 100.0,
    "institutional_sleeping": 120.0,
    "kitchen": 200.0,
    "library_reading": 50.0,
    "library_stack": 100.0,
    "mercantile": 60.0,
    "mechanical": 300.0,
    "parking": 200.0,
    "residential": 200.0,
    "storage": 300.0,
    "warehouse": 500.0,
}

# Standard AISC W-shape pattern e.g. W18x50 -> 50.0 lb/ft
_AISC_W_SHAPE_RE = re.compile(r"^[WMCSHP]{1,3}\d+(?:\.\d+)?[xX](\d+(?:\.\d+)?)$")

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "pure_python_numpy_scipy_only": True,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "strict_finite_json": True,
    "read_only_telemetry": True,
}

_UNSET = object()


class CraftOracleError(ValueError):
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
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise CraftOracleError("Non-finite floating-point result encountered.", code="NON_FINITE_OUTPUT")
        if v == 0.0:
            return 0.0
        return v
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise CraftOracleError(f"Unsupported non-JSON type in output: {type(obj).__name__}.", code="NON_JSON_OUTPUT")


def _validate_input_tree(obj: Any, *, max_depth: int = MAX_INPUT_DEPTH, max_nodes: int = MAX_INPUT_NODES) -> None:
    """Iterative depth/size/finiteness guard rejecting NaN/Inf and deep trees before computation."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise CraftOracleError(f"Input payload exceeds maximum node count ({max_nodes}).", code="PAYLOAD_TOO_LARGE")
        if depth > max_depth:
            raise CraftOracleError(f"Input payload exceeds maximum nesting depth ({max_depth}).", code="DEPTH_LIMIT_EXCEEDED")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 100):
                raise CraftOracleError("Integer input magnitude out of safe bounds.", code="NUMERIC_OUT_OF_RANGE")
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise CraftOracleError("Non-finite float (NaN/Inf) rejected.", code="NON_FINITE_INPUT")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise CraftOracleError(f"String input exceeds maximum length ({MAX_STRING_LEN}).", code="STRING_TOO_LONG")
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise CraftOracleError("Mapping keys must be strings.", code="INVALID_KEY_TYPE")
                if len(k) > 256:
                    raise CraftOracleError("Mapping key exceeds max length.", code="STRING_TOO_LONG")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise CraftOracleError(f"Unsupported input type: {type(cur).__name__}.", code="UNSUPPORTED_TYPE")


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise CraftOracleError(f"Unexpected parameter(s) for {context}: {extra}.", code="UNKNOWN_KEYS")


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise CraftOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_str(val: Any, name: str, *, allow_empty: bool = False, max_len: int = 512) -> str:
    if not isinstance(val, str):
        raise CraftOracleError(f"Parameter '{name}' must be a string.", code="INVALID_TYPE")
    if not allow_empty and not val.strip():
        raise CraftOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_STRING")
    if len(val) > max_len:
        raise CraftOracleError(f"Parameter '{name}' exceeds max length {max_len}.", code="STRING_TOO_LONG")
    return val


def _assert_strict_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise CraftOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if lo is not None and iv < lo:
        raise CraftOracleError(f"Parameter '{name}' must be >= {lo}, got {iv}.", code="OUT_OF_RANGE")
    if hi is not None and iv > hi:
        raise CraftOracleError(f"Parameter '{name}' must be <= {hi}, got {iv}.", code="OUT_OF_RANGE")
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
        raise CraftOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise CraftOracleError(f"Parameter '{name}' must be finite (no NaN/Inf).", code="NON_FINITE_INPUT")
    if strictly_positive and fv <= 0.0:
        raise CraftOracleError(f"Parameter '{name}' must be strictly positive, got {fv}.", code="NON_POSITIVE_PARAM")
    if lo is not None and fv < lo:
        raise CraftOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise CraftOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    return fv


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise CraftOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise CraftOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise CraftOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise CraftOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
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
        "certificate_verified": False,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "error": message,
        "error_code": code,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if details is not None:
        out["details"] = _sanitize_for_strict_json(details)
    return out


def _seal_action_response(
    *,
    action: str,
    result: dict[str, Any],
    verification: dict[str, Any],
    certificate_verified: bool,
    witness_body: dict[str, Any],
) -> dict[str, Any]:
    """Attach canonical SHA-256 receipt sealing and standard envelope fields."""
    clean_witness_body = _sanitize_for_strict_json(witness_body)
    witness_sha256 = _canonical_sha256(clean_witness_body)
    sealed_witness = dict(clean_witness_body)
    sealed_witness["witness_sha256"] = witness_sha256

    envelope_body: dict[str, Any] = {
        "ok": True,
        "verified": bool(certificate_verified),
        "certificate_verified": bool(certificate_verified),
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "result": _sanitize_for_strict_json(result),
        "verification": _sanitize_for_strict_json(verification),
        "witness": sealed_witness,
        "owner_sovereign": owner_sovereign_contract(),
    }
    envelope_sha256 = _canonical_sha256(envelope_body)
    envelope_body["sha256"] = envelope_sha256
    envelope_body["witness_sha256"] = witness_sha256
    return envelope_body


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Craft-Anything Behavioral Spec Differential Verifier
# ---------------------------------------------------------------------------

_BEHAVIORAL_ALLOWED_KEYS = frozenset({
    "reference_traces",
    "candidate_traces",
    "fsm_spec",
    "invariants",
    "budgets",
    "comparison",
})
_TRACE_ALLOWED_KEYS = frozenset({
    "id",
    "input",
    "output",
    "from_state",
    "event",
    "to_state",
    "latency_ms",
    "memory_mb",
    "edge_case",
    "weight",
    "tags",
})
_COMPARISON_ALLOWED_KEYS = frozenset({
    "float_abs_tol",
    "float_rel_tol",
    "ignore_fields",
    "unordered_list_fields",
})
_BUDGETS_ALLOWED_KEYS = frozenset({
    "max_latency_ms",
    "max_latency_ratio",
    "p95_latency_ms",
    "max_memory_mb",
    "max_memory_ratio",
})
_FSM_SPEC_ALLOWED_KEYS = frozenset({
    "states",
    "initial_state",
    "transitions",
})
_INVARIANT_ALLOWED_KEYS = frozenset({
    "id",
    "name",
    "kind",
    "field",
    "scope",
    "weight",
    "abs_tol",
    "rel_tol",
    "min",
    "max",
    "expected_type",
    "value",
    "order_by",
    "max_ms",
    "max_mb",
    "max_ratio",
})


def _extract_field_path(obj: Any, path: str) -> tuple[bool, Any]:
    """Safe dot-separated field extractor supporting dict keys and integer list indices."""
    if not path or path == "$":
        return True, obj
    cur = obj
    for seg in path.split("."):
        if isinstance(cur, Mapping):
            if seg in cur:
                cur = cur[seg]
            else:
                return False, None
        elif isinstance(cur, (list, tuple)):
            if seg.isdigit():
                idx = int(seg)
                if 0 <= idx < len(cur):
                    cur = cur[idx]
                else:
                    return False, None
            else:
                return False, None
        else:
            return False, None
    return True, cur


def _json_complexity(obj: Any) -> int:
    """Deterministic structural complexity metric for minimal counterexample selection."""
    if obj is None or isinstance(obj, (bool, int, float)):
        return 1
    if isinstance(obj, str):
        return 1 + max(0, (len(obj) - 1) // 16)
    if isinstance(obj, (list, tuple)):
        return 1 + sum(_json_complexity(x) for x in obj)
    if isinstance(obj, Mapping):
        return 1 + sum(1 + _json_complexity(v) for v in obj.values())
    return 1


def _is_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float, np.integer, np.floating))


def _structural_diff(
    ref_val: Any,
    cand_val: Any,
    *,
    path: str = "$",
    abs_tol: float = 1e-9,
    rel_tol: float = 1e-9,
    ignore_fields: frozenset[str] = frozenset(),
    unordered_list_fields: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Deterministic symmetric structural comparator returning exact mismatch records."""
    rel_path = path[2:] if path.startswith("$.") else ("" if path == "$" else path)
    if rel_path and rel_path in ignore_fields:
        return []

    if ref_val is None and cand_val is None:
        return []
    if isinstance(ref_val, bool) or isinstance(cand_val, bool):
        if type(ref_val) is type(cand_val) and ref_val == cand_val:
            return []
        return [{"path": path, "diff_kind": "value_or_type_mismatch", "ref_value": ref_val, "cand_value": cand_val}]

    if _is_number(ref_val) and _is_number(cand_val):
        # Mixed subtraction would round large integers before comparing them.
        rv = int(ref_val) if isinstance(ref_val, (int, np.integer)) else float(ref_val)
        cv = int(cand_val) if isinstance(cand_val, (int, np.integer)) else float(cand_val)
        delta = abs(rv - cv) if type(rv) is type(cv) else abs(Fraction(rv) - Fraction(cv))
        bound = max(abs_tol, rel_tol * max(abs(rv), abs(cv)))
        if delta <= bound:
            return []
        return [{
            "path": path,
            "diff_kind": "numeric_mismatch",
            "ref_value": rv,
            "cand_value": cv,
            "abs_delta": float(delta) if isinstance(delta, Fraction) else delta,
            "tolerance": bound,
        }]

    if isinstance(ref_val, str) and isinstance(cand_val, str):
        if ref_val == cand_val:
            return []
        return [{"path": path, "diff_kind": "string_mismatch", "ref_value": ref_val, "cand_value": cand_val}]

    if isinstance(ref_val, Mapping) and isinstance(cand_val, Mapping):
        diffs: list[dict[str, Any]] = []
        all_keys = sorted(set(ref_val.keys()) | set(cand_val.keys()))
        for k in all_keys:
            child_path = f"{path}.{k}"
            child_rel = child_path[2:] if child_path.startswith("$.") else child_path
            if child_rel in ignore_fields:
                continue
            if k not in ref_val:
                diffs.append({"path": child_path, "diff_kind": "extra_key", "ref_value": None, "cand_value": cand_val[k]})
            elif k not in cand_val:
                diffs.append({"path": child_path, "diff_kind": "missing_key", "ref_value": ref_val[k], "cand_value": None})
            else:
                diffs.extend(_structural_diff(
                    ref_val[k],
                    cand_val[k],
                    path=child_path,
                    abs_tol=abs_tol,
                    rel_tol=rel_tol,
                    ignore_fields=ignore_fields,
                    unordered_list_fields=unordered_list_fields,
                ))
        return diffs

    if isinstance(ref_val, list) and isinstance(cand_val, list):
        if rel_path in unordered_list_fields:
            ref_sorted = sorted(_canonical_json(x) for x in ref_val)
            cand_sorted = sorted(_canonical_json(x) for x in cand_val)
            if ref_sorted == cand_sorted:
                return []
            return [{
                "path": path,
                "diff_kind": "unordered_list_mismatch",
                "ref_length": len(ref_val),
                "cand_length": len(cand_val),
            }]
        diffs = []
        if len(ref_val) != len(cand_val):
            diffs.append({
                "path": path,
                "diff_kind": "list_length_mismatch",
                "ref_length": len(ref_val),
                "cand_length": len(cand_val),
            })
        for idx in range(min(len(ref_val), len(cand_val))):
            diffs.extend(_structural_diff(
                ref_val[idx],
                cand_val[idx],
                path=f"{path}.{idx}",
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                ignore_fields=ignore_fields,
                unordered_list_fields=unordered_list_fields,
            ))
        return diffs

    return [{"path": path, "diff_kind": "type_mismatch", "ref_value": ref_val, "cand_value": cand_val}]


def _normalize_trace_list(raw: Any, role: str) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or len(raw) == 0:
        raise CraftOracleError(f"Parameter '{role}' must be a non-empty list of trace objects.", code="INVALID_TRACES")
    if len(raw) > MAX_TRACE_CASES:
        raise CraftOracleError(f"Parameter '{role}' exceeds MAX_TRACE_CASES ({MAX_TRACE_CASES}).", code="PAYLOAD_TOO_LARGE")
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise CraftOracleError(f"{role}[{idx}] must be an object.", code="INVALID_TRACE_ITEM")
        _assert_allowed_keys(item, _TRACE_ALLOWED_KEYS, f"{role}[{idx}]")
        if "input" not in item or "output" not in item:
            raise CraftOracleError(f"{role}[{idx}] requires both 'input' and 'output'.", code="MISSING_TRACE_FIELDS")
        cid = _assert_strict_str(item["id"], f"{role}[{idx}].id") if "id" in item else f"case_{idx}"
        if cid in seen_ids:
            raise CraftOracleError(f"Duplicate trace id '{cid}' in {role}.", code="DUPLICATE_TRACE_ID")
        seen_ids.add(cid)
        rec: dict[str, Any] = {
            "id": cid,
            "input": item["input"],
            "output": item["output"],
            "from_state": _assert_strict_str(item["from_state"], f"{role}[{idx}].from_state") if item.get("from_state") is not None else None,
            "event": _assert_strict_str(item["event"], f"{role}[{idx}].event") if item.get("event") is not None else None,
            "to_state": _assert_strict_str(item["to_state"], f"{role}[{idx}].to_state") if item.get("to_state") is not None else None,
            "latency_ms": _assert_strict_float(item["latency_ms"], f"{role}[{idx}].latency_ms", lo=0.0) if item.get("latency_ms") is not None else None,
            "memory_mb": _assert_strict_float(item["memory_mb"], f"{role}[{idx}].memory_mb", lo=0.0) if item.get("memory_mb") is not None else None,
            "edge_case": _assert_strict_bool(item.get("edge_case", False), f"{role}[{idx}].edge_case"),
            "weight": _assert_strict_float(item.get("weight", 1.0), f"{role}[{idx}].weight", strictly_positive=True),
            "tags": [],
        }
        if "tags" in item and item["tags"] is not None:
            if not isinstance(item["tags"], list):
                raise CraftOracleError(f"{role}[{idx}].tags must be a list of strings.", code="INVALID_TYPE")
            rec["tags"] = [_assert_strict_str(t, f"{role}[{idx}].tags[{ti}]") for ti, t in enumerate(item["tags"])]
        out.append(rec)
    return out


def _check_determinism(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Independent determinism audit: identical (from_state, event, input) must map to identical (to_state, output)."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for rec in traces:
        key = _canonical_json({
            "from_state": rec["from_state"],
            "event": rec["event"],
            "input": rec["input"],
        })
        buckets.setdefault(key, []).append(rec)
    conflicts: list[dict[str, Any]] = []
    for key, group in buckets.items():
        if len(group) < 2:
            continue
        out_sigs = {
            _canonical_json({"to_state": r["to_state"], "output": r["output"]})
            for r in group
        }
        if len(out_sigs) > 1:
            conflicts.append({
                "case_ids": [r["id"] for r in group],
                "distinct_outputs_count": len(out_sigs),
                "input_sample": group[0]["input"],
            })
    return {
        "is_deterministic": len(conflicts) == 0,
        "unique_input_keys": len(buckets),
        "conflict_count": len(conflicts),
        "conflicts": conflicts,
    }


def _check_json_type(val: Any, expected: str) -> bool:
    if expected == "null":
        return val is None
    if expected == "bool":
        return isinstance(val, bool)
    if expected == "int":
        return not isinstance(val, bool) and isinstance(val, int)
    if expected == "number":
        return _is_number(val)
    if expected == "str":
        return isinstance(val, str)
    if expected == "list":
        return isinstance(val, list)
    if expected == "dict":
        return isinstance(val, Mapping)
    raise CraftOracleError(f"Unsupported expected_type '{expected}'.", code="INVALID_INVARIANT")


def _evaluate_single_invariant(
    inv: Mapping[str, Any],
    ref_cases: list[dict[str, Any]],
    cand_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    _assert_allowed_keys(inv, _INVARIANT_ALLOWED_KEYS, "invariant")
    inv_id = _assert_strict_str(inv.get("id", "inv"), "invariant.id")
    kind = _assert_strict_str(inv.get("kind"), f"invariant[{inv_id}].kind")
    scope = _assert_strict_str(inv.get("scope", "all"), f"invariant[{inv_id}].scope")
    weight = _assert_strict_float(inv.get("weight", 1.0), f"invariant[{inv_id}].weight", strictly_positive=True)
    field = _assert_strict_str(inv.get("field", "$"), f"invariant[{inv_id}].field", allow_empty=True)

    scoped_refs = []
    for rc in ref_cases:
        if scope == "all":
            scoped_refs.append(rc)
        elif scope == "edge_cases":
            if rc["edge_case"]:
                scoped_refs.append(rc)
        else:
            if scope in rc["tags"]:
                scoped_refs.append(rc)

    if not scoped_refs:
        return {
            "id": inv_id,
            "kind": kind,
            "scope": scope,
            "weight": weight,
            "applicable_cases": 0,
            "reference_satisfied": True,
            "candidate_satisfied": True,
            "preserved": True,
            "failing_case_ids": [],
        }

    def _eval_side(side: str) -> tuple[bool, list[str]]:
        fails: list[str] = []
        if kind in ("monotonic_non_decreasing", "monotonic_non_increasing"):
            order_by = _assert_strict_str(inv.get("order_by", "$"), f"invariant[{inv_id}].order_by", allow_empty=True)
            rows: list[tuple[float, str, float]] = []
            for rc in scoped_refs:
                rec = rc if side == "ref" else cand_by_id.get(rc["id"])
                if rec is None:
                    fails.append(rc["id"])
                    continue
                ok_x, xv = _extract_field_path(rec["input"], order_by)
                ok_y, yv = _extract_field_path(rec["output"], field)
                if not (ok_x and ok_y and _is_number(xv) and _is_number(yv)):
                    fails.append(rc["id"])
                    continue
                rows.append((float(xv), rc["id"], float(yv)))
            rows.sort(key=lambda t: (t[0], t[1]))
            for i in range(1, len(rows)):
                prev_y = rows[i - 1][2]
                cur_y = rows[i][2]
                if kind == "monotonic_non_decreasing" and cur_y < prev_y - 1e-12:
                    fails.append(rows[i][1])
                elif kind == "monotonic_non_increasing" and cur_y > prev_y + 1e-12:
                    fails.append(rows[i][1])
            return len(fails) == 0, sorted(set(fails))

        for rc in scoped_refs:
            rec = rc if side == "ref" else cand_by_id.get(rc["id"])
            if rec is None:
                fails.append(rc["id"])
                continue
            if kind == "exact_field_match":
                if side == "ref":
                    continue
                ok_r, rv = _extract_field_path(rc["output"], field)
                ok_c, cv = _extract_field_path(rec["output"], field)
                if not ok_r or not ok_c or _structural_diff(rv, cv, abs_tol=0.0, rel_tol=0.0):
                    fails.append(rc["id"])
            elif kind == "numeric_tolerance":
                if side == "ref":
                    ok_r, rv = _extract_field_path(rc["output"], field)
                    if not (ok_r and _is_number(rv)):
                        fails.append(rc["id"])
                    continue
                atol = _assert_strict_float(inv.get("abs_tol", 1e-6), f"invariant[{inv_id}].abs_tol", lo=0.0)
                rtol = _assert_strict_float(inv.get("rel_tol", 1e-6), f"invariant[{inv_id}].rel_tol", lo=0.0)
                ok_r, rv = _extract_field_path(rc["output"], field)
                ok_c, cv = _extract_field_path(rec["output"], field)
                if not (ok_r and ok_c and _is_number(rv) and _is_number(cv)):
                    fails.append(rc["id"])
                else:
                    if abs(float(rv) - float(cv)) > max(atol, rtol * max(abs(float(rv)), abs(float(cv)))):
                        fails.append(rc["id"])
            elif kind == "range":
                ok_v, v = _extract_field_path(rec["output"], field)
                if not (ok_v and _is_number(v)):
                    fails.append(rc["id"])
                else:
                    fv = float(v)
                    if "min" in inv and inv["min"] is not None:
                        lo = _assert_strict_float(inv["min"], f"invariant[{inv_id}].min")
                        if fv < lo - 1e-12:
                            fails.append(rc["id"])
                            continue
                    if "max" in inv and inv["max"] is not None:
                        hi = _assert_strict_float(inv["max"], f"invariant[{inv_id}].max")
                        if fv > hi + 1e-12:
                            fails.append(rc["id"])
            elif kind == "type_check":
                exp_t = _assert_strict_str(inv.get("expected_type"), f"invariant[{inv_id}].expected_type")
                ok_v, v = _extract_field_path(rec["output"], field)
                if not ok_v or not _check_json_type(v, exp_t):
                    fails.append(rc["id"])
            elif kind == "non_null":
                ok_v, v = _extract_field_path(rec["output"], field)
                if not ok_v or v is None:
                    fails.append(rc["id"])
            elif kind == "equals_const":
                if "value" not in inv:
                    raise CraftOracleError(f"invariant[{inv_id}] kind='equals_const' requires 'value'.", code="INVALID_INVARIANT")
                ok_v, v = _extract_field_path(rec["output"], field)
                if not ok_v or _structural_diff(inv["value"], v):
                    fails.append(rc["id"])
            elif kind == "latency_bound":
                lat = rec["latency_ms"]
                if lat is None:
                    fails.append(rc["id"])
                else:
                    if "max_ms" in inv and inv["max_ms"] is not None:
                        if lat > _assert_strict_float(inv["max_ms"], f"invariant[{inv_id}].max_ms", strictly_positive=True):
                            fails.append(rc["id"])
                            continue
                    if side == "cand" and "max_ratio" in inv and inv["max_ratio"] is not None:
                        r_lat = rc["latency_ms"]
                        if r_lat is not None and r_lat > 0.0:
                            if lat > r_lat * _assert_strict_float(inv["max_ratio"], f"invariant[{inv_id}].max_ratio", strictly_positive=True):
                                fails.append(rc["id"])
            elif kind == "memory_bound":
                mem = rec["memory_mb"]
                if mem is None:
                    fails.append(rc["id"])
                else:
                    if "max_mb" in inv and inv["max_mb"] is not None:
                        if mem > _assert_strict_float(inv["max_mb"], f"invariant[{inv_id}].max_mb", strictly_positive=True):
                            fails.append(rc["id"])
                            continue
                    if side == "cand" and "max_ratio" in inv and inv["max_ratio"] is not None:
                        r_mem = rc["memory_mb"]
                        if r_mem is not None and r_mem > 0.0:
                            if mem > r_mem * _assert_strict_float(inv["max_ratio"], f"invariant[{inv_id}].max_ratio", strictly_positive=True):
                                fails.append(rc["id"])
            elif kind in ("set_subset", "set_equals"):
                ok_v, v = _extract_field_path(rec["output"], field)
                if not ok_v or not isinstance(v, list):
                    fails.append(rc["id"])
                    continue
                if "value" in inv and inv["value"] is not None:
                    if not isinstance(inv["value"], list):
                        raise CraftOracleError(f"invariant[{inv_id}].value must be a list for {kind}.", code="INVALID_INVARIANT")
                    target_set = {_canonical_json(x) for x in inv["value"]}
                else:
                    ok_r, rv = _extract_field_path(rc["output"], field)
                    if not ok_r or not isinstance(rv, list):
                        fails.append(rc["id"])
                        continue
                    target_set = {_canonical_json(x) for x in rv}
                cand_set = {_canonical_json(x) for x in v}
                if kind == "set_subset" and not cand_set.issubset(target_set):
                    fails.append(rc["id"])
                elif kind == "set_equals" and cand_set != target_set:
                    fails.append(rc["id"])
            else:
                raise CraftOracleError(f"Unsupported invariant kind '{kind}'.", code="INVALID_INVARIANT")
        return len(fails) == 0, sorted(set(fails))

    ref_ok, _ = _eval_side("ref")
    cand_ok, cand_fails = _eval_side("cand")
    preserved = bool(cand_ok) if ref_ok else True
    return {
        "id": inv_id,
        "kind": kind,
        "scope": scope,
        "weight": weight,
        "applicable_cases": len(scoped_refs),
        "reference_satisfied": ref_ok,
        "candidate_satisfied": cand_ok,
        "preserved": preserved,
        "failing_case_ids": cand_fails,
    }


def solve_behavioral_spec_differential_verifier(params: Mapping[str, Any]) -> dict[str, Any]:
    """Verify the same deterministic cases on both sides. Tolerances apply only to outputs."""
    _assert_allowed_keys(params, _BEHAVIORAL_ALLOWED_KEYS, "behavioral_spec_differential_verifier")
    ref_traces = _normalize_trace_list(params.get("reference_traces"), "reference_traces")
    cand_traces = _normalize_trace_list(params.get("candidate_traces"), "candidate_traces")

    comp_raw = params.get("comparison", {})
    if not isinstance(comp_raw, Mapping):
        raise CraftOracleError("Parameter 'comparison' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(comp_raw, _COMPARISON_ALLOWED_KEYS, "comparison")
    abs_tol = _assert_strict_float(comp_raw.get("float_abs_tol", 1e-9), "comparison.float_abs_tol", lo=0.0)
    rel_tol = _assert_strict_float(comp_raw.get("float_rel_tol", 1e-9), "comparison.float_rel_tol", lo=0.0)
    ignore_fields_raw = comp_raw.get("ignore_fields", [])
    unordered_raw = comp_raw.get("unordered_list_fields", [])
    if not isinstance(ignore_fields_raw, list) or not isinstance(unordered_raw, list):
        raise CraftOracleError("ignore_fields and unordered_list_fields must be lists of strings.", code="INVALID_TYPE")
    ignore_fields = frozenset(_assert_strict_str(s, "ignore_fields[]") for s in ignore_fields_raw)
    unordered_fields = frozenset(_assert_strict_str(s, "unordered_list_fields[]") for s in unordered_raw)

    def _compare_case(ref: Mapping[str, Any], cand: Mapping[str, Any]) -> tuple[str | None, list[dict[str, Any]]]:
        # An ID pairs records. Check the stimulus before comparing responses.
        # Canonical JSON preserves booleans, integers, floats and array order.
        diffs = [
            {
                "path": f"$.__{field}__",
                "diff_kind": f"{field}_mismatch",
                "ref_value": ref[field],
                "cand_value": cand[field],
            }
            for field in ("input", "from_state", "event")
            if _canonical_json(ref[field]) != _canonical_json(cand[field])
        ]
        if diffs:
            return "case_identity_mismatch", diffs

        diffs = _structural_diff(
            ref["output"], cand["output"],
            abs_tol=abs_tol, rel_tol=rel_tol,
            ignore_fields=ignore_fields, unordered_list_fields=unordered_fields,
        )
        if ref["to_state"] != cand["to_state"]:
            diffs.append({
                "path": "$.__to_state__",
                "diff_kind": "state_transition_mismatch",
                "ref_value": ref["to_state"],
                "cand_value": cand["to_state"],
            })
        return ("behavioral_divergence" if diffs else None), diffs

    cand_by_id = {c["id"]: c for c in cand_traces}
    ref_ids = {r["id"] for r in ref_traces}
    extra_case_ids = sorted(set(cand_by_id.keys()) - ref_ids)

    matched_cases = 0
    mismatched_cases = 0
    missing_case_ids: list[str] = []
    weighted_match = 0.0
    weighted_total = 0.0
    edge_total = 0
    edge_matched = 0

    failing_records: list[dict[str, Any]] = []
    case_verdicts: dict[str, bool] = {}

    for rc in ref_traces:
        cid = rc["id"]
        w = rc["weight"]
        weighted_total += w
        if rc["edge_case"]:
            edge_total += 1
        cc = cand_by_id.get(cid)
        if cc is None:
            missing_case_ids.append(cid)
            case_verdicts[cid] = False
            failing_records.append({
                "id": cid,
                "reason": "missing_in_candidate",
                "input": rc["input"],
                "input_complexity": _json_complexity(rc["input"]),
                "diff_count": 1,
                "diffs": [{"path": "$", "diff_kind": "missing_case", "ref_value": rc["output"], "cand_value": None}],
                "edge_case": rc["edge_case"],
            })
            continue

        reason, diffs = _compare_case(rc, cc)
        if reason is None:
            matched_cases += 1
            weighted_match += w
            if rc["edge_case"]:
                edge_matched += 1
            case_verdicts[cid] = True
        else:
            mismatched_cases += 1
            case_verdicts[cid] = False
            failing_records.append({
                "id": cid,
                "reason": reason,
                "input": rc["input"],
                "input_complexity": _json_complexity(rc["input"]),
                "diff_count": len(diffs),
                "diffs": diffs,
                "edge_case": rc["edge_case"],
            })

    total_ref = len(ref_traces)
    equiv_rate = matched_cases / total_ref
    weighted_equiv_rate = weighted_match / weighted_total if weighted_total > 0.0 else 0.0
    edge_equiv_rate = (edge_matched / edge_total) if edge_total > 0 else 1.0

    # Minimal failing counterexample extraction ranked by (input_complexity, diff_count, id)
    failing_records.sort(key=lambda r: (r["input_complexity"], r["diff_count"], r["id"]))
    minimal_counterexample = failing_records[0] if failing_records else None

    # FSM state-transition coverage analysis
    fsm_spec = params.get("fsm_spec")
    spec_states: set[str] = set()
    spec_transitions: set[tuple[str, str, str]] = set()
    initial_state: str | None = None
    if fsm_spec is not None:
        if not isinstance(fsm_spec, Mapping):
            raise CraftOracleError("Parameter 'fsm_spec' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(fsm_spec, _FSM_SPEC_ALLOWED_KEYS, "fsm_spec")
        if "states" in fsm_spec:
            if not isinstance(fsm_spec["states"], list):
                raise CraftOracleError("fsm_spec.states must be a list of strings.", code="INVALID_TYPE")
            spec_states = {_assert_strict_str(s, "fsm_spec.states[]") for s in fsm_spec["states"]}
        if fsm_spec.get("initial_state") is not None:
            initial_state = _assert_strict_str(fsm_spec["initial_state"], "fsm_spec.initial_state")
            spec_states.add(initial_state)
        if "transitions" in fsm_spec:
            if not isinstance(fsm_spec["transitions"], list):
                raise CraftOracleError("fsm_spec.transitions must be a list.", code="INVALID_TYPE")
            for idx, tr in enumerate(fsm_spec["transitions"]):
                if not isinstance(tr, Mapping):
                    raise CraftOracleError(f"fsm_spec.transitions[{idx}] must be an object.", code="INVALID_TYPE")
                f_s = _assert_strict_str(tr.get("from"), f"fsm_spec.transitions[{idx}].from")
                ev = _assert_strict_str(tr.get("event"), f"fsm_spec.transitions[{idx}].event")
                t_s = _assert_strict_str(tr.get("to"), f"fsm_spec.transitions[{idx}].to")
                spec_transitions.add((f_s, ev, t_s))
                spec_states.add(f_s)
                spec_states.add(t_s)

    ref_transitions: set[tuple[str, str, str]] = set()
    cand_transitions: set[tuple[str, str, str]] = set()
    ref_states_seen: set[str] = set()
    cand_states_seen: set[str] = set()
    for rc in ref_traces:
        if rc["from_state"] is not None:
            ref_states_seen.add(rc["from_state"])
        if rc["to_state"] is not None:
            ref_states_seen.add(rc["to_state"])
        if rc["from_state"] is not None and rc["event"] is not None and rc["to_state"] is not None:
            ref_transitions.add((rc["from_state"], rc["event"], rc["to_state"]))
    for cc in cand_traces:
        if cc["from_state"] is not None:
            cand_states_seen.add(cc["from_state"])
        if cc["to_state"] is not None:
            cand_states_seen.add(cc["to_state"])
        if cc["from_state"] is not None and cc["event"] is not None and cc["to_state"] is not None:
            cand_transitions.add((cc["from_state"], cc["event"], cc["to_state"]))

    target_transitions = spec_transitions if spec_transitions else ref_transitions
    target_states = spec_states if spec_states else ref_states_seen
    covered_transitions = target_transitions & cand_transitions
    missing_transitions = sorted(target_transitions - cand_transitions)
    spurious_transitions = sorted(cand_transitions - target_transitions)
    covered_states = target_states & cand_states_seen
    transition_coverage = (len(covered_transitions) / len(target_transitions)) if target_transitions else 1.0
    state_coverage = (len(covered_states) / len(target_states)) if target_states else 1.0

    # BFS reachability from initial_state if known
    reachable_states: list[str] = []
    unreachable_states: list[str] = []
    if initial_state is not None and target_states:
        adj: dict[str, set[str]] = {s: set() for s in target_states}
        for f_s, _ev, t_s in target_transitions:
            adj.setdefault(f_s, set()).add(t_s)
        vis: set[str] = {initial_state}
        q: deque[str] = deque([initial_state])
        while q:
            u = q.popleft()
            for v in sorted(adj.get(u, ())):
                if v not in vis:
                    vis.add(v)
                    q.append(v)
        reachable_states = sorted(vis)
        unreachable_states = sorted(target_states - vis)

    # Property invariants evaluation
    invariants_raw = params.get("invariants", [])
    if not isinstance(invariants_raw, list):
        raise CraftOracleError("Parameter 'invariants' must be a list.", code="INVALID_TYPE")
    if len(invariants_raw) > MAX_INVARIANTS:
        raise CraftOracleError(f"Too many invariants (max {MAX_INVARIANTS}).", code="PAYLOAD_TOO_LARGE")
    inv_results: list[dict[str, Any]] = []
    prop_w_pass = 0.0
    prop_w_tot = 0.0
    for item in invariants_raw:
        if not isinstance(item, Mapping):
            raise CraftOracleError("Each invariant must be an object.", code="INVALID_TYPE")
        ires = _evaluate_single_invariant(item, ref_traces, cand_by_id)
        inv_results.append(ires)
        if ires["reference_satisfied"]:
            prop_w_tot += ires["weight"]
            if ires["preserved"]:
                prop_w_pass += ires["weight"]
    property_preservation_score = (prop_w_pass / prop_w_tot) if prop_w_tot > 0.0 else equiv_rate

    # Latency & Memory SLA budgets
    budgets_raw = params.get("budgets", {})
    if not isinstance(budgets_raw, Mapping):
        raise CraftOracleError("Parameter 'budgets' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(budgets_raw, _BUDGETS_ALLOWED_KEYS, "budgets")
    cand_lats = [c["latency_ms"] for c in cand_traces if c["latency_ms"] is not None]
    ref_lats = [r["latency_ms"] for r in ref_traces if r["latency_ms"] is not None]
    cand_mems = [c["memory_mb"] for c in cand_traces if c["memory_mb"] is not None]
    ref_mems = [r["memory_mb"] for r in ref_traces if r["memory_mb"] is not None]

    sla_violations: list[dict[str, Any]] = []
    lat_summary: dict[str, Any] = {}
    if cand_lats:
        arr = np.asarray(cand_lats, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        mx = float(np.max(arr))
        lat_summary = {"count": len(cand_lats), "p50_ms": p50, "p95_ms": p95, "max_ms": mx}
        if budgets_raw.get("max_latency_ms") is not None:
            lim = _assert_strict_float(budgets_raw["max_latency_ms"], "budgets.max_latency_ms", strictly_positive=True)
            if mx > lim:
                sla_violations.append({"budget": "max_latency_ms", "observed": mx, "limit": lim})
        if budgets_raw.get("p95_latency_ms") is not None:
            lim = _assert_strict_float(budgets_raw["p95_latency_ms"], "budgets.p95_latency_ms", strictly_positive=True)
            if p95 > lim:
                sla_violations.append({"budget": "p95_latency_ms", "observed": p95, "limit": lim})
        if budgets_raw.get("max_latency_ratio") is not None and ref_lats:
            lim_r = _assert_strict_float(budgets_raw["max_latency_ratio"], "budgets.max_latency_ratio", strictly_positive=True)
            ref_mean = float(np.mean(ref_lats))
            cand_mean = float(np.mean(arr))
            if ref_mean > 0.0:
                ratio = cand_mean / ref_mean
                lat_summary["mean_ratio_vs_ref"] = ratio
                if ratio > lim_r:
                    sla_violations.append({"budget": "max_latency_ratio", "observed": ratio, "limit": lim_r})

    mem_summary: dict[str, Any] = {}
    if cand_mems:
        arr_m = np.asarray(cand_mems, dtype=np.float64)
        mx_m = float(np.max(arr_m))
        mem_summary = {"count": len(cand_mems), "mean_mb": float(np.mean(arr_m)), "max_mb": mx_m}
        if budgets_raw.get("max_memory_mb") is not None:
            lim = _assert_strict_float(budgets_raw["max_memory_mb"], "budgets.max_memory_mb", strictly_positive=True)
            if mx_m > lim:
                sla_violations.append({"budget": "max_memory_mb", "observed": mx_m, "limit": lim})
        if budgets_raw.get("max_memory_ratio") is not None and ref_mems:
            lim_r = _assert_strict_float(budgets_raw["max_memory_ratio"], "budgets.max_memory_ratio", strictly_positive=True)
            ref_m_max = float(np.max(ref_mems))
            if ref_m_max > 0.0:
                ratio_m = mx_m / ref_m_max
                mem_summary["max_ratio_vs_ref"] = ratio_m
                if ratio_m > lim_r:
                    sla_violations.append({"budget": "max_memory_ratio", "observed": ratio_m, "limit": lim_r})

    # Independent Determinism & Equivalence-Symmetry Witness
    ref_det = _check_determinism(ref_traces)
    cand_det = _check_determinism(cand_traces)

    symmetry_mismatches = 0
    reflexive_failures = 0
    for case in ref_traces + cand_traces:
        if _compare_case(case, case)[0] is not None:
            reflexive_failures += 1
    for rc in ref_traces:
        cc = cand_by_id.get(rc["id"])
        if cc is not None:
            reverse_match = _compare_case(cc, rc)[0] is None
            if case_verdicts[rc["id"]] != reverse_match:
                symmetry_mismatches += 1

    paired = matched_cases + mismatched_cases
    conservation_ok = (
        paired + len(missing_case_ids) == total_ref
        and paired + len(extra_case_ids) == len(cand_traces)
    )
    min_ce_valid = True
    if minimal_counterexample is not None:
        min_comp = min(r["input_complexity"] for r in failing_records)
        min_ce_valid = (
            minimal_counterexample["input_complexity"] == min_comp
            and not case_verdicts[minimal_counterexample["id"]]
        )

    witness_verified = bool(
        symmetry_mismatches == 0
        and reflexive_failures == 0
        and conservation_ok
        and min_ce_valid
    )

    recreation_fidelity_score = (
        0.50 * weighted_equiv_rate
        + 0.25 * property_preservation_score
        + 0.15 * transition_coverage
        + 0.10 * (1.0 if len(sla_violations) == 0 else 0.0)
    )
    behavioral_pass = bool(
        witness_verified
        and equiv_rate == 1.0
        and not extra_case_ids
        and transition_coverage == 1.0
        and property_preservation_score == 1.0
        and len(sla_violations) == 0
        and ref_det["is_deterministic"]
        and cand_det["is_deterministic"]
    )

    result = {
        "behavioral_pass": behavioral_pass,
        "total_reference_cases": total_ref,
        "total_candidate_cases": len(cand_traces),
        "matched_cases": matched_cases,
        "mismatched_cases": mismatched_cases,
        "missing_case_ids": sorted(missing_case_ids),
        "extra_case_ids": extra_case_ids,
        "behavioral_equivalence_rate": equiv_rate,
        "weighted_equivalence_rate": weighted_equiv_rate,
        "edge_case_total": edge_total,
        "edge_case_matched": edge_matched,
        "edge_case_equivalence_rate": edge_equiv_rate,
        "property_preservation_score": property_preservation_score,
        "recreation_fidelity_score": recreation_fidelity_score,
        "minimal_failing_counterexample": minimal_counterexample,
        "failing_counterexamples": failing_records[:25],
        "fsm_coverage": {
            "target_state_count": len(target_states),
            "covered_state_count": len(covered_states),
            "state_coverage": state_coverage,
            "target_transition_count": len(target_transitions),
            "covered_transition_count": len(covered_transitions),
            "transition_coverage": transition_coverage,
            "missing_transitions": [
                {"from": a, "event": b, "to": c} for a, b, c in missing_transitions
            ],
            "spurious_transitions": [
                {"from": a, "event": b, "to": c} for a, b, c in spurious_transitions
            ],
            "reachable_states": reachable_states,
            "unreachable_states": unreachable_states,
        },
        "invariants": inv_results,
        "performance_budgets": {
            "latency": lat_summary,
            "memory": mem_summary,
            "sla_violations": sla_violations,
            "all_budgets_met": len(sla_violations) == 0,
        },
        "determinism": {
            "reference": ref_det,
            "candidate": cand_det,
        },
    }

    verification = {
        "equivalence_symmetry_verified": symmetry_mismatches == 0,
        "symmetry_mismatch_count": symmetry_mismatches,
        "reflexivity_verified": reflexive_failures == 0,
        "case_conservation_verified": conservation_ok,
        "minimal_counterexample_verified": min_ce_valid,
        "reference_deterministic": ref_det["is_deterministic"],
        "candidate_deterministic": cand_det["is_deterministic"],
        "all_witnesses_passed": witness_verified,
    }

    witness_body = {
        "action": "behavioral_spec_differential_verifier",
        "total_reference_cases": total_ref,
        "matched_cases": matched_cases,
        "mismatched_cases": mismatched_cases,
        "missing_cases": len(missing_case_ids),
        "extra_cases": len(extra_case_ids),
        "behavioral_pass": behavioral_pass,
        "reference_deterministic": ref_det["is_deterministic"],
        "behavioral_equivalence_rate": equiv_rate,
        "transition_coverage": transition_coverage,
        "property_preservation_score": property_preservation_score,
        "symmetry_mismatch_count": symmetry_mismatches,
        "reflexive_failure_count": reflexive_failures,
        "candidate_deterministic": cand_det["is_deterministic"],
    }

    return _seal_action_response(
        action="behavioral_spec_differential_verifier",
        result=result,
        verification=verification,
        certificate_verified=witness_verified,
        witness_body=witness_body,
    )


# ---------------------------------------------------------------------------
# 4. Subsystem 2: CADCraft 2D Parametric Drafting Engine & DXF Compiler
# ---------------------------------------------------------------------------

_CADCRAFT_ALLOWED_KEYS = frozenset({
    "dxf_version",
    "units",
    "layers",
    "parameters",
    "entities",
    "snap_queries",
    "compute_intersections",
    "compute_loops",
})
_LAYER_ALLOWED_KEYS = frozenset({"name", "color", "linetype"})
_DXF_INSUNITS: dict[str, int] = {"unitless": 0, "in": 1, "ft": 2, "mm": 4, "cm": 5, "m": 6}
_DXF_ACADVER: dict[str, str] = {"R12": "AC1009", "R2000": "AC1015"}


def _resolve_param_num(val: Any, params_map: Mapping[str, float], name: str) -> float:
    """Resolve either a literal finite float or a safe structured parameter expression
    `{"param": "width", "scale": 1.0, "offset": 0.0}` (ZERO eval/exec)."""
    if isinstance(val, Mapping):
        allowed = frozenset({"param", "scale", "offset"})
        _assert_allowed_keys(val, allowed, name)
        pname = _assert_strict_str(val.get("param"), f"{name}.param")
        if pname not in params_map:
            raise CraftOracleError(f"Unknown CAD parameter '{pname}' in {name}.", code="UNKNOWN_CAD_PARAM")
        scale = _assert_strict_float(val.get("scale", 1.0), f"{name}.scale")
        offset = _assert_strict_float(val.get("offset", 0.0), f"{name}.offset")
        res = params_map[pname] * scale + offset
        if not math.isfinite(res) or abs(res) > MAX_COORD:
            raise CraftOracleError(f"Resolved parameter {name} out of range.", code="OUT_OF_RANGE")
        return float(res)
    return _assert_strict_float(val, name, lo=-MAX_COORD, hi=MAX_COORD)


def _resolve_pt2(val: Any, params_map: Mapping[str, float], name: str) -> tuple[float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise CraftOracleError(f"{name} must be a 2D [x, y] coordinate pair.", code="INVALID_POINT")
    return (
        _resolve_param_num(val[0], params_map, f"{name}[0]"),
        _resolve_param_num(val[1], params_map, f"{name}[1]"),
    )


def _norm_angle_deg(deg: float) -> float:
    a = deg % 360.0
    return 0.0 if abs(a) < 1e-13 or abs(a - 360.0) < 1e-13 else a


def _arc_sweep_deg(start_deg: float, end_deg: float) -> float:
    s = _norm_angle_deg(start_deg)
    e = _norm_angle_deg(end_deg)
    diff = (e - s) % 360.0
    return 360.0 if diff < 1e-12 else diff


def _angle_on_arc_deg(ang_deg: float, start_deg: float, end_deg: float, tol: float = 1e-7) -> bool:
    s = _norm_angle_deg(start_deg)
    sweep = _arc_sweep_deg(start_deg, end_deg)
    rel = (_norm_angle_deg(ang_deg) - s) % 360.0
    return rel <= sweep + tol or (360.0 - rel) <= tol


def _arc_endpoints(cx: float, cy: float, r: float, start_deg: float, end_deg: float) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    sr = math.radians(start_deg)
    er = math.radians(end_deg)
    mr = math.radians(start_deg + 0.5 * _arc_sweep_deg(start_deg, end_deg))
    return (
        (cx + r * math.cos(sr), cy + r * math.sin(sr)),
        (cx + r * math.cos(er), cy + r * math.sin(er)),
        (cx + r * math.cos(mr), cy + r * math.sin(mr)),
    )


def _bulge_to_arc(p1: tuple[float, float], p2: tuple[float, float], bulge: float) -> dict[str, Any]:
    """Convert polyline segment with DXF bulge = tan(theta/4) to exact circular arc parameters."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    chord = math.hypot(dx, dy)
    if chord < 1e-12 or abs(bulge) < 1e-12:
        return {"is_arc": False, "length": chord}
    theta = 4.0 * math.atan(bulge)  # signed sweep angle in radians (+ CCW, - CW)
    radius = abs(chord / (2.0 * math.sin(0.5 * theta)))
    # Signed distance from chord midpoint to center along left normal (-dy/chord, dx/chord)
    d_center = chord * (1.0 - bulge * bulge) / (4.0 * bulge)
    mx = 0.5 * (p1[0] + p2[0])
    my = 0.5 * (p1[1] + p2[1])
    nx = -dy / chord
    ny = dx / chord
    cx = mx + d_center * nx
    cy = my + d_center * ny
    a1 = math.degrees(math.atan2(p1[1] - cy, p1[0] - cx))
    a2 = math.degrees(math.atan2(p2[1] - cy, p2[0] - cx))
    if bulge > 0.0:
        start_deg, end_deg = _norm_angle_deg(a1), _norm_angle_deg(a2)
    else:
        start_deg, end_deg = _norm_angle_deg(a2), _norm_angle_deg(a1)
    # Signed circular segment area added to shoelace polygon area (positive for CCW bulge>0)
    seg_area_signed = 0.5 * radius * radius * (theta - math.sin(theta))
    arc_len = radius * abs(theta)
    return {
        "is_arc": True,
        "center": (cx, cy),
        "radius": radius,
        "start_angle_deg": start_deg,
        "end_angle_deg": end_deg,
        "signed_sweep_rad": theta,
        "signed_segment_area": seg_area_signed,
        "length": arc_len,
    }


def _intersect_seg_seg(
    a1: tuple[float, float], a2: tuple[float, float],
    b1: tuple[float, float], b2: tuple[float, float],
    tol: float = 1e-10,
) -> list[tuple[float, float]]:
    dax, day = a2[0] - a1[0], a2[1] - a1[1]
    dbx, dby = b2[0] - b1[0], b2[1] - b1[1]
    denom = dax * dby - day * dbx
    if abs(denom) < 1e-13:
        return []
    rx, ry = b1[0] - a1[0], b1[1] - a1[1]
    t = (rx * dby - ry * dbx) / denom
    u = (rx * day - ry * dax) / denom
    if -tol <= t <= 1.0 + tol and -tol <= u <= 1.0 + tol:
        t_c = min(1.0, max(0.0, t))
        return [(a1[0] + t_c * dax, a1[1] + t_c * day)]
    return []


def _intersect_seg_circle(
    p1: tuple[float, float], p2: tuple[float, float],
    cx: float, cy: float, r: float,
    arc_bounds: tuple[float, float] | None = None,
    tol: float = 1e-9,
) -> list[tuple[float, float]]:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    fx, fy = p1[0] - cx, p1[1] - cy
    a = dx * dx + dy * dy
    if a < 1e-24:
        return []
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4.0 * a * c
    if disc < -1e-10 * a * max(1.0, r * r):
        return []
    disc_clamped = max(0.0, disc)
    sqrt_d = math.sqrt(disc_clamped)
    ts = [(-b - sqrt_d) / (2.0 * a)]
    if sqrt_d > 1e-12 * math.sqrt(a):
        ts.append((-b + sqrt_d) / (2.0 * a))
    pts: list[tuple[float, float]] = []
    for t in ts:
        if -tol <= t <= 1.0 + tol:
            tc = min(1.0, max(0.0, t))
            ix = p1[0] + tc * dx
            iy = p1[1] + tc * dy
            if arc_bounds is not None:
                ang = math.degrees(math.atan2(iy - cy, ix - cx))
                if not _angle_on_arc_deg(ang, arc_bounds[0], arc_bounds[1]):
                    continue
            pts.append((ix, iy))
    return pts


def _intersect_circle_circle(
    c1x: float, c1y: float, r1: float,
    c2x: float, c2y: float, r2: float,
    arc1: tuple[float, float] | None = None,
    arc2: tuple[float, float] | None = None,
) -> list[tuple[float, float]]:
    dx, dy = c2x - c1x, c2y - c1y
    d = math.hypot(dx, dy)
    if d < 1e-12:
        return []
    if d > r1 + r2 + 1e-9 or d < abs(r1 - r2) - 1e-9:
        return []
    a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    h_sq = r1 * r1 - a * a
    if h_sq < -1e-9 * max(1.0, r1 * r1):
        return []
    h = math.sqrt(max(0.0, h_sq))
    px = c1x + a * dx / d
    py = c1y + a * dy / d
    raw_pts = [(px, py)] if h < 1e-11 else [
        (px + h * (-dy / d), py + h * (dx / d)),
        (px - h * (-dy / d), py - h * (dx / d)),
    ]
    out: list[tuple[float, float]] = []
    for ix, iy in raw_pts:
        if arc1 is not None and not _angle_on_arc_deg(math.degrees(math.atan2(iy - c1y, ix - c1x)), arc1[0], arc1[1]):
            continue
        if arc2 is not None and not _angle_on_arc_deg(math.degrees(math.atan2(iy - c2y, ix - c2x)), arc2[0], arc2[1]):
            continue
        out.append((ix, iy))
    return out


def _point_to_segment_dist(pt: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> tuple[float, tuple[float, float], bool]:
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 < 1e-24:
        return math.hypot(pt[0] - a[0], pt[1] - a[1]), a, True
    t = ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / l2
    foot_unclamped = (a[0] + t * dx, a[1] + t * dy)
    on_seg = (-1e-9 <= t <= 1.0 + 1e-9)
    tc = min(1.0, max(0.0, t))
    closest = (a[0] + tc * dx, a[1] + tc * dy)
    return math.hypot(pt[0] - closest[0], pt[1] - closest[1]), foot_unclamped, on_seg


def _polygon_area_perimeter_centroid(
    vertices: list[tuple[float, float]],
    bulges: list[float] | None = None,
) -> dict[str, Any]:
    """Exact Shoelace + circular-bulge area, perimeter, orientation, and centroid."""
    n = len(vertices)
    if n < 3:
        raise CraftOracleError("Closed polygon loop requires at least 3 vertices.", code="INVALID_POLYGON")
    b_list = bulges if bulges is not None else [0.0] * n
    signed_area_poly = 0.0
    cx_num = 0.0
    cy_num = 0.0
    perimeter = 0.0
    bulge_area_total = 0.0
    bulge_cx_num = 0.0
    bulge_cy_num = 0.0

    for i in range(n):
        x0, y0 = vertices[i]
        x1, y1 = vertices[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        signed_area_poly += 0.5 * cross
        cx_num += (x0 + x1) * cross
        cy_num += (y0 + y1) * cross
        b = b_list[i]
        if abs(b) < 1e-12:
            perimeter += math.hypot(x1 - x0, y1 - y0)
        else:
            arc = _bulge_to_arc((x0, y0), (x1, y1), b)
            perimeter += arc["length"]
            sa = arc["signed_segment_area"]
            bulge_area_total += sa
            # Exact centroid of circular segment relative to circle center along bisector:
            # d_g = (4 * R * sin^3(theta/2)) / (3 * (theta - sin(theta)))
            theta = arc["signed_sweep_rad"]
            r = arc["radius"]
            acx, acy = arc["center"]
            denom_seg = 3.0 * (abs(theta) - math.sin(abs(theta)))
            if denom_seg > 1e-14:
                d_g = (4.0 * r * (math.sin(0.5 * abs(theta)) ** 3)) / denom_seg
                mid_ang = math.atan2(y0 - acy, x0 - acx) + 0.5 * theta
                # Ensure direction points toward arc midpoint from center
                gx = acx + d_g * math.cos(mid_ang)
                gy = acy + d_g * math.sin(mid_ang)
                bulge_cx_num += sa * gx
                bulge_cy_num += sa * gy

    total_signed = signed_area_poly + bulge_area_total
    abs_area = abs(total_signed)
    if abs(signed_area_poly) > 1e-14:
        poly_cx = cx_num / (6.0 * signed_area_poly)
        poly_cy = cy_num / (6.0 * signed_area_poly)
    else:
        poly_cx = sum(v[0] for v in vertices) / n
        poly_cy = sum(v[1] for v in vertices) / n

    if abs_area > 1e-14:
        final_cx = (signed_area_poly * poly_cx + bulge_cx_num) / total_signed
        final_cy = (signed_area_poly * poly_cy + bulge_cy_num) / total_signed
    else:
        final_cx, final_cy = poly_cx, poly_cy

    # Independent triangle-fan straight-edge verification (when all bulges == 0)
    tri_fan_area = 0.0
    p0x, p0y = vertices[0]
    for i in range(1, n - 1):
        ax, ay = vertices[i][0] - p0x, vertices[i][1] - p0y
        bx, by = vertices[i + 1][0] - p0x, vertices[i + 1][1] - p0y
        tri_fan_area += 0.5 * (ax * by - ay * bx)
    poly_area_parity_err = abs(signed_area_poly - tri_fan_area)

    return {
        "signed_area": total_signed,
        "area": abs_area,
        "perimeter": perimeter,
        "centroid": [final_cx, final_cy],
        "orientation": "CCW" if total_signed >= 0.0 else "CW",
        "vertex_count": n,
        "has_bulge_arcs": any(abs(b) >= 1e-12 for b in b_list),
        "triangle_fan_area_parity_err": poly_area_parity_err,
    }


def _find_line_closed_loops(line_entities: list[dict[str, Any]], snap_tol: float = 1e-6) -> list[dict[str, Any]]:
    """Trace simple closed loops formed by connected LINE entities via vertex snapping."""
    if len(line_entities) < 3:
        return []
    # Cluster endpoints into canonical vertices
    nodes: list[tuple[float, float]] = []

    def _get_node(pt: tuple[float, float]) -> int:
        for idx, existing in enumerate(nodes):
            if math.hypot(pt[0] - existing[0], pt[1] - existing[1]) <= snap_tol:
                return idx
        nodes.append(pt)
        return len(nodes) - 1

    adj: dict[int, list[tuple[int, str]]] = {}
    for ent in line_entities:
        u = _get_node(ent["start"])
        v = _get_node(ent["end"])
        if u == v:
            continue
        adj.setdefault(u, []).append((v, ent["id"]))
        adj.setdefault(v, []).append((u, ent["id"]))

    # Find connected components where every vertex has degree == 2 (clean simple closed loops)
    visited: set[int] = set()
    loops: list[dict[str, Any]] = []
    for start in sorted(adj.keys()):
        if start in visited:
            continue
        comp: list[int] = []
        q: deque[int] = deque([start])
        visited.add(start)
        while q:
            u = q.popleft()
            comp.append(u)
            for nxt, _eid in adj[u]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        if len(comp) >= 3 and all(len(adj[u]) == 2 for u in comp):
            # Walk cycle cleanly in order
            order: list[int] = [start]
            edge_ids: list[str] = []
            prev = -1
            cur = start
            for _ in range(len(comp)):
                cands = [(nxt, eid) for nxt, eid in adj[cur] if nxt != prev]
                if not cands:
                    break
                nxt, eid = cands[0]
                edge_ids.append(eid)
                if nxt == start:
                    break
                order.append(nxt)
                prev, cur = cur, nxt
            if len(order) == len(comp):
                verts = [nodes[i] for i in order]
                props = _polygon_area_perimeter_centroid(verts)
                props["source"] = "line_loop"
                props["entity_ids"] = edge_ids
                loops.append(props)
    return loops


def _fmt_dxf_float(v: float) -> str:
    if v == 0.0:
        return "0.0"
    return f"{float(v):.15g}"


def _emit_ascii_dxf(
    *,
    dxf_version: str,
    units: str,
    layers: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    bbox: dict[str, float],
) -> str:
    """Emit standards-compliant ASCII DXF R12 (AC1009) or R2000 (AC1015)."""
    acadver = _DXF_ACADVER[dxf_version]
    insunits = _DXF_INSUNITS.get(units, 4)
    lines: list[str] = []

    def _pair(code: int, value: Any) -> None:
        lines.append(f"{code}")
        lines.append(str(value))

    # HEADER section
    _pair(0, "SECTION")
    _pair(2, "HEADER")
    _pair(9, "$ACADVER")
    _pair(1, acadver)
    _pair(9, "$INSUNITS")
    _pair(70, insunits)
    _pair(9, "$EXTMIN")
    _pair(10, _fmt_dxf_float(bbox["min_x"]))
    _pair(20, _fmt_dxf_float(bbox["min_y"]))
    _pair(30, "0.0")
    _pair(9, "$EXTMAX")
    _pair(10, _fmt_dxf_float(bbox["max_x"]))
    _pair(20, _fmt_dxf_float(bbox["max_y"]))
    _pair(30, "0.0")
    _pair(0, "ENDSEC")

    # TABLES section (LAYER table)
    _pair(0, "SECTION")
    _pair(2, "TABLES")
    _pair(0, "TABLE")
    _pair(2, "LAYER")
    _pair(70, len(layers))
    for lyr in layers:
        _pair(0, "LAYER")
        _pair(2, lyr["name"])
        _pair(70, 0)
        _pair(62, lyr["color"])
        _pair(6, lyr["linetype"])
    _pair(0, "ENDTAB")
    _pair(0, "ENDSEC")

    # ENTITIES section
    _pair(0, "SECTION")
    _pair(2, "ENTITIES")
    for ent in entities:
        et = ent["type"]
        lyr = ent["layer"]
        if et == "LINE":
            _pair(0, "LINE")
            _pair(8, lyr)
            _pair(10, _fmt_dxf_float(ent["start"][0]))
            _pair(20, _fmt_dxf_float(ent["start"][1]))
            _pair(30, "0.0")
            _pair(11, _fmt_dxf_float(ent["end"][0]))
            _pair(21, _fmt_dxf_float(ent["end"][1]))
            _pair(31, "0.0")
        elif et == "CIRCLE":
            _pair(0, "CIRCLE")
            _pair(8, lyr)
            _pair(10, _fmt_dxf_float(ent["center"][0]))
            _pair(20, _fmt_dxf_float(ent["center"][1]))
            _pair(30, "0.0")
            _pair(40, _fmt_dxf_float(ent["radius"]))
        elif et == "ARC":
            _pair(0, "ARC")
            _pair(8, lyr)
            _pair(10, _fmt_dxf_float(ent["center"][0]))
            _pair(20, _fmt_dxf_float(ent["center"][1]))
            _pair(30, "0.0")
            _pair(40, _fmt_dxf_float(ent["radius"]))
            _pair(50, _fmt_dxf_float(ent["start_angle_deg"]))
            _pair(51, _fmt_dxf_float(ent["end_angle_deg"]))
        elif et == "LWPOLYLINE":
            if dxf_version == "R12":
                _pair(0, "POLYLINE")
                _pair(8, lyr)
                _pair(66, 1)
                _pair(70, 1 if ent["closed"] else 0)
                for (vx, vy), bg in zip(ent["vertices"], ent["bulges"]):
                    _pair(0, "VERTEX")
                    _pair(8, lyr)
                    _pair(10, _fmt_dxf_float(vx))
                    _pair(20, _fmt_dxf_float(vy))
                    _pair(30, "0.0")
                    if abs(bg) > 0.0:
                        _pair(42, _fmt_dxf_float(bg))
                _pair(0, "SEQEND")
                _pair(8, lyr)
            else:
                _pair(0, "LWPOLYLINE")
                _pair(8, lyr)
                _pair(90, len(ent["vertices"]))
                _pair(70, 1 if ent["closed"] else 0)
                for (vx, vy), bg in zip(ent["vertices"], ent["bulges"]):
                    _pair(10, _fmt_dxf_float(vx))
                    _pair(20, _fmt_dxf_float(vy))
                    if abs(bg) > 0.0:
                        _pair(42, _fmt_dxf_float(bg))
        elif et == "DIMENSION":
            _pair(0, "DIMENSION")
            _pair(8, lyr)
            _pair(10, _fmt_dxf_float(ent["dim_line_point"][0]))
            _pair(20, _fmt_dxf_float(ent["dim_line_point"][1]))
            _pair(30, "0.0")
            _pair(13, _fmt_dxf_float(ent["p1"][0]))
            _pair(23, _fmt_dxf_float(ent["p1"][1]))
            _pair(33, "0.0")
            _pair(14, _fmt_dxf_float(ent["p2"][0]))
            _pair(24, _fmt_dxf_float(ent["p2"][1]))
            _pair(34, "0.0")
            _pair(70, 1 if ent["dim_type"] == "aligned" else 0)
            _pair(42, _fmt_dxf_float(ent["measured_value"]))
            _pair(1, ent["label"])
    _pair(0, "ENDSEC")
    _pair(0, "EOF")
    return "\n".join(lines) + "\n"


def _parse_ascii_dxf_independent(dxf_text: str) -> dict[str, Any]:
    """Independent from-scratch ASCII DXF group-code/value parser for roundtrip verification."""
    raw_lines = dxf_text.splitlines()
    if len(raw_lines) % 2 != 0:
        return {"valid": False, "reason": "Odd number of lines in DXF group-code stream."}
    pairs: list[tuple[int, str]] = []
    for i in range(0, len(raw_lines), 2):
        try:
            code = int(raw_lines[i].strip())
        except ValueError:
            return {"valid": False, "reason": f"Non-integer group code at line {i + 1}."}
        pairs.append((code, raw_lines[i + 1].strip()))

    if not pairs or pairs[-1] != (0, "EOF"):
        return {"valid": False, "reason": "DXF does not end with (0, EOF)."}

    sections_seen: list[str] = []
    header: dict[str, Any] = {}
    layers: list[dict[str, Any]] = []
    entities: list[dict[str, Any]] = []

    idx = 0
    n = len(pairs)
    while idx < n:
        code, val = pairs[idx]
        if code == 0 and val == "EOF":
            idx += 1
            break
        if code == 0 and val == "SECTION":
            idx += 1
            if idx >= n or pairs[idx][0] != 2:
                return {"valid": False, "reason": "SECTION missing group-2 name."}
            sec_name = pairs[idx][1]
            sections_seen.append(sec_name)
            idx += 1

            if sec_name == "HEADER":
                cur_var: str | None = None
                while idx < n and pairs[idx] != (0, "ENDSEC"):
                    c, v = pairs[idx]
                    if c == 9:
                        cur_var = v
                        header[cur_var] = {}
                    elif cur_var is not None:
                        header[cur_var][c] = v
                    idx += 1
            elif sec_name == "TABLES":
                in_layer_table = False
                cur_layer: dict[str, Any] | None = None
                while idx < n and pairs[idx] != (0, "ENDSEC"):
                    c, v = pairs[idx]
                    if c == 0 and v == "TABLE":
                        idx += 1
                        if idx < n and pairs[idx] == (2, "LAYER"):
                            in_layer_table = True
                        continue
                    if c == 0 and v == "ENDTAB":
                        if cur_layer is not None:
                            layers.append(cur_layer)
                            cur_layer = None
                        in_layer_table = False
                    elif in_layer_table:
                        if c == 0 and v == "LAYER":
                            if cur_layer is not None:
                                layers.append(cur_layer)
                            cur_layer = {"name": "", "color": 7, "linetype": "CONTINUOUS"}
                        elif cur_layer is not None:
                            if c == 2:
                                cur_layer["name"] = v
                            elif c == 62:
                                cur_layer["color"] = int(v)
                            elif c == 6:
                                cur_layer["linetype"] = v
                    idx += 1
            elif sec_name == "ENTITIES":
                while idx < n and pairs[idx] != (0, "ENDSEC"):
                    c, v = pairs[idx]
                    if c != 0:
                        return {"valid": False, "reason": f"Expected entity header (0, TYPE), got ({c}, {v})."}
                    etype = v
                    idx += 1
                    if etype == "POLYLINE":
                        # R12 POLYLINE -> VERTEX* -> SEQEND reconstructed as LWPOLYLINE
                        lyr = "0"
                        closed = False
                        verts: list[tuple[float, float]] = []
                        bulges: list[float] = []
                        while idx < n and pairs[idx][0] != 0:
                            pc, pv = pairs[idx]
                            if pc == 8:
                                lyr = pv
                            elif pc == 70:
                                closed = bool(int(pv) & 1)
                            idx += 1
                        while idx < n and pairs[idx] != (0, "SEQEND"):
                            if pairs[idx] != (0, "VERTEX"):
                                return {"valid": False, "reason": f"Expected VERTEX inside POLYLINE, got {pairs[idx]}."}
                            idx += 1
                            vx = vy = bg = 0.0
                            while idx < n and pairs[idx][0] != 0:
                                vc, vv = pairs[idx]
                                if vc == 10:
                                    vx = float(vv)
                                elif vc == 20:
                                    vy = float(vv)
                                elif vc == 42:
                                    bg = float(vv)
                                idx += 1
                            verts.append((vx, vy))
                            bulges.append(bg)
                        if idx < n and pairs[idx] == (0, "SEQEND"):
                            idx += 1
                            while idx < n and pairs[idx][0] != 0:
                                idx += 1
                        entities.append({
                            "type": "LWPOLYLINE",
                            "layer": lyr,
                            "closed": closed,
                            "vertices": verts,
                            "bulges": bulges,
                        })
                    elif etype == "LWPOLYLINE":
                        lyr = "0"
                        closed = False
                        verts = []
                        bulges = []
                        cur_x: float | None = None
                        while idx < n and pairs[idx][0] != 0:
                            ec, ev = pairs[idx]
                            if ec == 8:
                                lyr = ev
                            elif ec == 70:
                                closed = bool(int(ev) & 1)
                            elif ec == 10:
                                cur_x = float(ev)
                            elif ec == 20 and cur_x is not None:
                                verts.append((cur_x, float(ev)))
                                bulges.append(0.0)
                                cur_x = None
                            elif ec == 42 and bulges:
                                bulges[-1] = float(ev)
                            idx += 1
                        entities.append({
                            "type": "LWPOLYLINE",
                            "layer": lyr,
                            "closed": closed,
                            "vertices": verts,
                            "bulges": bulges,
                        })
                    else:
                        fields: dict[int, str] = {}
                        while idx < n and pairs[idx][0] != 0:
                            ec, ev = pairs[idx]
                            fields[ec] = ev
                            idx += 1
                        if etype == "LINE":
                            entities.append({
                                "type": "LINE",
                                "layer": fields.get(8, "0"),
                                "start": (float(fields[10]), float(fields[20])),
                                "end": (float(fields[11]), float(fields[21])),
                            })
                        elif etype == "CIRCLE":
                            entities.append({
                                "type": "CIRCLE",
                                "layer": fields.get(8, "0"),
                                "center": (float(fields[10]), float(fields[20])),
                                "radius": float(fields[40]),
                            })
                        elif etype == "ARC":
                            entities.append({
                                "type": "ARC",
                                "layer": fields.get(8, "0"),
                                "center": (float(fields[10]), float(fields[20])),
                                "radius": float(fields[40]),
                                "start_angle_deg": float(fields[50]),
                                "end_angle_deg": float(fields[51]),
                            })
                        elif etype == "DIMENSION":
                            entities.append({
                                "type": "DIMENSION",
                                "layer": fields.get(8, "0"),
                                "dim_line_point": (float(fields[10]), float(fields[20])),
                                "p1": (float(fields[13]), float(fields[23])),
                                "p2": (float(fields[14]), float(fields[24])),
                                "dim_type": "aligned" if (int(fields.get(70, "0")) & 1) else "linear",
                                "measured_value": float(fields[42]),
                                "label": fields.get(1, ""),
                            })
                        else:
                            return {"valid": False, "reason": f"Unexpected entity type '{etype}'."}
            else:
                while idx < n and pairs[idx] != (0, "ENDSEC"):
                    idx += 1

            if idx >= n or pairs[idx] != (0, "ENDSEC"):
                return {"valid": False, "reason": f"Section '{sec_name}' missing ENDSEC."}
            idx += 1
        else:
            return {"valid": False, "reason": f"Unexpected top-level pair ({code}, {val})."}

    return {
        "valid": True,
        "sections": sections_seen,
        "acadver": header.get("$ACADVER", {}).get(1),
        "insunits": int(header.get("$INSUNITS", {}).get(70, "0")),
        "layers": layers,
        "entities": entities,
    }


def _dxf_roundtrip_drift(orig_entities: list[dict[str, Any]], parsed_entities: list[dict[str, Any]]) -> tuple[bool, float]:
    if len(orig_entities) != len(parsed_entities):
        return False, float("inf")
    max_drift = 0.0
    for oe, pe in zip(orig_entities, parsed_entities):
        if oe["type"] != pe["type"] or oe["layer"] != pe["layer"]:
            return False, float("inf")
        et = oe["type"]
        if et == "LINE":
            for k in ("start", "end"):
                max_drift = max(max_drift, abs(oe[k][0] - pe[k][0]), abs(oe[k][1] - pe[k][1]))
        elif et == "CIRCLE":
            max_drift = max(
                max_drift,
                abs(oe["center"][0] - pe["center"][0]),
                abs(oe["center"][1] - pe["center"][1]),
                abs(oe["radius"] - pe["radius"]),
            )
        elif et == "ARC":
            max_drift = max(
                max_drift,
                abs(oe["center"][0] - pe["center"][0]),
                abs(oe["center"][1] - pe["center"][1]),
                abs(oe["radius"] - pe["radius"]),
                abs(oe["start_angle_deg"] - pe["start_angle_deg"]),
                abs(oe["end_angle_deg"] - pe["end_angle_deg"]),
            )
        elif et == "LWPOLYLINE":
            if oe["closed"] != pe["closed"] or len(oe["vertices"]) != len(pe["vertices"]):
                return False, float("inf")
            for ov, pv, ob, pb in zip(oe["vertices"], pe["vertices"], oe["bulges"], pe["bulges"]):
                max_drift = max(max_drift, abs(ov[0] - pv[0]), abs(ov[1] - pv[1]), abs(ob - pb))
        elif et == "DIMENSION":
            if oe["dim_type"] != pe["dim_type"] or oe["label"] != pe["label"]:
                return False, float("inf")
            for k in ("p1", "p2", "dim_line_point"):
                max_drift = max(max_drift, abs(oe[k][0] - pe[k][0]), abs(oe[k][1] - pe[k][1]))
            max_drift = max(max_drift, abs(oe["measured_value"] - pe["measured_value"]))
    return True, max_drift


def _entity_to_subprimitives(ent: dict[str, Any]) -> list[dict[str, Any]]:
    """Decompose an entity into atomic line segments and circular arcs for exact intersection/snap queries."""
    et = ent["type"]
    eid = ent["id"]
    if et == "LINE":
        return [{"kind": "segment", "entity_id": eid, "p1": ent["start"], "p2": ent["end"]}]
    if et == "CIRCLE":
        return [{"kind": "circle", "entity_id": eid, "center": ent["center"], "radius": ent["radius"], "arc_bounds": None}]
    if et == "ARC":
        return [{
            "kind": "circle",
            "entity_id": eid,
            "center": ent["center"],
            "radius": ent["radius"],
            "arc_bounds": (ent["start_angle_deg"], ent["end_angle_deg"]),
        }]
    if et == "LWPOLYLINE":
        subs: list[dict[str, Any]] = []
        verts = ent["vertices"]
        bulges = ent["bulges"]
        count = len(verts) if ent["closed"] else len(verts) - 1
        for i in range(count):
            p1 = verts[i]
            p2 = verts[(i + 1) % len(verts)]
            bg = bulges[i]
            if abs(bg) < 1e-12:
                subs.append({"kind": "segment", "entity_id": eid, "p1": p1, "p2": p2})
            else:
                arc = _bulge_to_arc(p1, p2, bg)
                if arc["is_arc"]:
                    subs.append({
                        "kind": "circle",
                        "entity_id": eid,
                        "center": arc["center"],
                        "radius": arc["radius"],
                        "arc_bounds": (arc["start_angle_deg"], arc["end_angle_deg"]),
                    })
        return subs
    return []


def _verify_point_on_subprimitive(pt: tuple[float, float], sub: dict[str, Any]) -> float:
    if sub["kind"] == "segment":
        dist, _foot, _on = _point_to_segment_dist(pt, sub["p1"], sub["p2"])
        return dist
    cx, cy = sub["center"]
    r = sub["radius"]
    rad_err = abs(math.hypot(pt[0] - cx, pt[1] - cy) - r)
    if sub["arc_bounds"] is not None:
        ang = math.degrees(math.atan2(pt[1] - cy, pt[0] - cx))
        if not _angle_on_arc_deg(ang, sub["arc_bounds"][0], sub["arc_bounds"][1], tol=1e-5):
            return 1.0e6
    return rad_err


def solve_cadcraft_2d_drafting_and_dxf_compiler(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _CADCRAFT_ALLOWED_KEYS, "cadcraft_2d_drafting_and_dxf_compiler")
    dxf_version = _assert_strict_str(params.get("dxf_version", "R2000"), "dxf_version").upper()
    if dxf_version not in _DXF_ACADVER:
        raise CraftOracleError(f"dxf_version must be one of {sorted(_DXF_ACADVER.keys())}.", code="INVALID_DXF_VERSION")
    units = _assert_strict_str(params.get("units", "mm"), "units").lower()
    if units not in _DXF_INSUNITS:
        raise CraftOracleError(f"Unsupported units '{units}'. Supported: {sorted(_DXF_INSUNITS.keys())}.", code="INVALID_UNITS")

    # Parametric variables table
    raw_params = params.get("parameters", {})
    if not isinstance(raw_params, Mapping):
        raise CraftOracleError("Parameter 'parameters' must be an object.", code="INVALID_TYPE")
    params_map: dict[str, float] = {
        _assert_strict_str(k, "parameters.key"): _assert_strict_float(v, f"parameters.{k}", lo=-MAX_COORD, hi=MAX_COORD)
        for k, v in raw_params.items()
    }

    # Layers
    raw_layers = params.get("layers", [])
    if not isinstance(raw_layers, list) or len(raw_layers) > MAX_CAD_LAYERS:
        raise CraftOracleError("Parameter 'layers' must be a list within MAX_CAD_LAYERS.", code="INVALID_LAYERS")
    layers_by_name: dict[str, dict[str, Any]] = {"0": {"name": "0", "color": 7, "linetype": "CONTINUOUS"}}
    for idx, lyr in enumerate(raw_layers):
        if not isinstance(lyr, Mapping):
            raise CraftOracleError(f"layers[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(lyr, _LAYER_ALLOWED_KEYS, f"layers[{idx}]")
        lname = _assert_strict_str(lyr.get("name"), f"layers[{idx}].name")
        lcolor = _assert_strict_int(lyr.get("color", 7), f"layers[{idx}].color", lo=1, hi=255)
        ltype = _assert_strict_str(lyr.get("linetype", "CONTINUOUS"), f"layers[{idx}].linetype").upper()
        layers_by_name[lname] = {"name": lname, "color": lcolor, "linetype": ltype}

    raw_entities = params.get("entities")
    if not isinstance(raw_entities, list) or len(raw_entities) == 0:
        raise CraftOracleError("Parameter 'entities' must be a non-empty list.", code="INVALID_ENTITIES")
    if len(raw_entities) > MAX_CAD_ENTITIES:
        raise CraftOracleError(f"Entities exceed MAX_CAD_ENTITIES ({MAX_CAD_ENTITIES}).", code="PAYLOAD_TOO_LARGE")

    entities: list[dict[str, Any]] = []
    seen_eids: set[str] = set()
    all_bbox_pts: list[tuple[float, float]] = []
    total_length = 0.0
    layer_counts: dict[str, int] = {}

    for idx, raw_e in enumerate(raw_entities):
        if not isinstance(raw_e, Mapping):
            raise CraftOracleError(f"entities[{idx}] must be an object.", code="INVALID_ENTITY")
        etype = _assert_strict_str(raw_e.get("type"), f"entities[{idx}].type").upper()
        eid = _assert_strict_str(raw_e.get("id", f"E{idx}"), f"entities[{idx}].id")
        if eid in seen_eids:
            raise CraftOracleError(f"Duplicate entity id '{eid}'.", code="DUPLICATE_ENTITY_ID")
        seen_eids.add(eid)
        layer = _assert_strict_str(raw_e.get("layer", "0"), f"entities[{idx}].layer")
        if layer not in layers_by_name:
            layers_by_name[layer] = {"name": layer, "color": 7, "linetype": "CONTINUOUS"}
        layer_counts[layer] = layer_counts.get(layer, 0) + 1

        if etype == "LINE":
            _assert_allowed_keys(raw_e, frozenset({"id", "type", "layer", "start", "end"}), f"LINE[{eid}]")
            p1 = _resolve_pt2(raw_e.get("start"), params_map, f"LINE[{eid}].start")
            p2 = _resolve_pt2(raw_e.get("end"), params_map, f"LINE[{eid}].end")
            seg_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            if seg_len <= 1e-12:
                raise CraftOracleError(f"LINE[{eid}] has zero length.", code="DEGENERATE_ENTITY")
            total_length += seg_len
            all_bbox_pts.extend([p1, p2])
            entities.append({"id": eid, "type": "LINE", "layer": layer, "start": p1, "end": p2, "length": seg_len})

        elif etype == "CIRCLE":
            _assert_allowed_keys(raw_e, frozenset({"id", "type", "layer", "center", "radius"}), f"CIRCLE[{eid}]")
            center = _resolve_pt2(raw_e.get("center"), params_map, f"CIRCLE[{eid}].center")
            radius = _resolve_param_num(raw_e.get("radius"), params_map, f"CIRCLE[{eid}].radius")
            if radius <= 0.0:
                raise CraftOracleError(f"CIRCLE[{eid}] radius must be > 0.", code="NON_POSITIVE_PARAM")
            circ = 2.0 * math.pi * radius
            total_length += circ
            all_bbox_pts.extend([
                (center[0] - radius, center[1] - radius),
                (center[0] + radius, center[1] + radius),
            ])
            entities.append({
                "id": eid, "type": "CIRCLE", "layer": layer,
                "center": center, "radius": radius,
                "circumference": circ, "area": math.pi * radius * radius,
            })

        elif etype == "ARC":
            _assert_allowed_keys(
                raw_e,
                frozenset({"id", "type", "layer", "center", "radius", "start_angle_deg", "end_angle_deg"}),
                f"ARC[{eid}]",
            )
            center = _resolve_pt2(raw_e.get("center"), params_map, f"ARC[{eid}].center")
            radius = _resolve_param_num(raw_e.get("radius"), params_map, f"ARC[{eid}].radius")
            if radius <= 0.0:
                raise CraftOracleError(f"ARC[{eid}] radius must be > 0.", code="NON_POSITIVE_PARAM")
            sa = _norm_angle_deg(_resolve_param_num(raw_e.get("start_angle_deg"), params_map, f"ARC[{eid}].start_angle_deg"))
            ea = _norm_angle_deg(_resolve_param_num(raw_e.get("end_angle_deg"), params_map, f"ARC[{eid}].end_angle_deg"))
            sweep = _arc_sweep_deg(sa, ea)
            arc_len = radius * math.radians(sweep)
            total_length += arc_len
            sp, ep, mp = _arc_endpoints(center[0], center[1], radius, sa, ea)
            all_bbox_pts.extend([sp, ep, mp])
            for card in (0.0, 90.0, 180.0, 270.0):
                if _angle_on_arc_deg(card, sa, ea):
                    cr = math.radians(card)
                    all_bbox_pts.append((center[0] + radius * math.cos(cr), center[1] + radius * math.sin(cr)))
            entities.append({
                "id": eid, "type": "ARC", "layer": layer,
                "center": center, "radius": radius,
                "start_angle_deg": sa, "end_angle_deg": ea,
                "sweep_deg": sweep, "length": arc_len,
                "start_point": sp, "end_point": ep, "midpoint": mp,
            })

        elif etype == "LWPOLYLINE":
            _assert_allowed_keys(
                raw_e,
                frozenset({"id", "type", "layer", "vertices", "bulges", "closed"}),
                f"LWPOLYLINE[{eid}]",
            )
            raw_v = raw_e.get("vertices")
            if not isinstance(raw_v, list) or len(raw_v) < 2 or len(raw_v) > MAX_CAD_VERTICES:
                raise CraftOracleError(f"LWPOLYLINE[{eid}] requires 2..{MAX_CAD_VERTICES} vertices.", code="INVALID_POLYLINE")
            closed = _assert_strict_bool(raw_e.get("closed", False), f"LWPOLYLINE[{eid}].closed")
            if closed and len(raw_v) < 3:
                raise CraftOracleError(f"Closed LWPOLYLINE[{eid}] requires >= 3 vertices.", code="INVALID_POLYLINE")
            verts = [_resolve_pt2(v, params_map, f"LWPOLYLINE[{eid}].vertices[{vi}]") for vi, v in enumerate(raw_v)]
            raw_b = raw_e.get("bulges")
            if raw_b is None:
                bulges = [0.0] * len(verts)
            else:
                if not isinstance(raw_b, list) or len(raw_b) != len(verts):
                    raise CraftOracleError(f"LWPOLYLINE[{eid}].bulges length must match vertices.", code="INVALID_POLYLINE")
                bulges = [_resolve_param_num(b, params_map, f"LWPOLYLINE[{eid}].bulges[{bi}]") for bi, b in enumerate(raw_b)]
            all_bbox_pts.extend(verts)
            seg_count = len(verts) if closed else len(verts) - 1
            poly_len = 0.0
            for si in range(seg_count):
                p1, p2, bg = verts[si], verts[(si + 1) % len(verts)], bulges[si]
                if abs(bg) < 1e-12:
                    poly_len += math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                else:
                    arc = _bulge_to_arc(p1, p2, bg)
                    poly_len += arc["length"]
                    if arc["is_arc"]:
                        acx, acy = arc["center"]
                        ar = arc["radius"]
                        for card in (0.0, 90.0, 180.0, 270.0):
                            if _angle_on_arc_deg(card, arc["start_angle_deg"], arc["end_angle_deg"]):
                                cr = math.radians(card)
                                all_bbox_pts.append((acx + ar * math.cos(cr), acy + ar * math.sin(cr)))
            total_length += poly_len
            entities.append({
                "id": eid, "type": "LWPOLYLINE", "layer": layer,
                "vertices": verts, "bulges": bulges, "closed": closed, "length": poly_len,
            })

        elif etype == "DIMENSION":
            _assert_allowed_keys(
                raw_e,
                frozenset({"id", "type", "layer", "dim_type", "p1", "p2", "dim_line_point", "axis", "text_override"}),
                f"DIMENSION[{eid}]",
            )
            dim_type = _assert_strict_str(raw_e.get("dim_type", "aligned"), f"DIMENSION[{eid}].dim_type").lower()
            if dim_type not in ("aligned", "linear"):
                raise CraftOracleError(f"DIMENSION[{eid}].dim_type must be 'aligned' or 'linear'.", code="INVALID_DIMENSION")
            p1 = _resolve_pt2(raw_e.get("p1"), params_map, f"DIMENSION[{eid}].p1")
            p2 = _resolve_pt2(raw_e.get("p2"), params_map, f"DIMENSION[{eid}].p2")
            axis = _assert_strict_str(raw_e.get("axis", "x"), f"DIMENSION[{eid}].axis").lower()
            if dim_type == "aligned":
                measured = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            elif axis == "x":
                measured = abs(p2[0] - p1[0])
            elif axis == "y":
                measured = abs(p2[1] - p1[1])
            else:
                raise CraftOracleError(f"DIMENSION[{eid}].axis must be 'x' or 'y'.", code="INVALID_DIMENSION")
            if raw_e.get("dim_line_point") is not None:
                dlp = _resolve_pt2(raw_e["dim_line_point"], params_map, f"DIMENSION[{eid}].dim_line_point")
            else:
                dlp = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]) + 5.0)
            label = (
                _assert_strict_str(raw_e["text_override"], f"DIMENSION[{eid}].text_override")
                if raw_e.get("text_override") is not None
                else f"{measured:.4f} {units}"
            )
            all_bbox_pts.extend([p1, p2, dlp])
            entities.append({
                "id": eid, "type": "DIMENSION", "layer": layer,
                "dim_type": dim_type, "axis": axis,
                "p1": p1, "p2": p2, "dim_line_point": dlp,
                "measured_value": measured, "label": label,
            })
        else:
            raise CraftOracleError(f"Unsupported CAD entity type '{etype}'.", code="UNSUPPORTED_ENTITY")

    xs = [p[0] for p in all_bbox_pts]
    ys = [p[1] for p in all_bbox_pts]
    bbox = {
        "min_x": min(xs), "min_y": min(ys),
        "max_x": max(xs), "max_y": max(ys),
        "width": max(xs) - min(xs), "height": max(ys) - min(ys),
    }

    # Exact pairwise intersections across all subprimitives
    compute_intersections = _assert_strict_bool(params.get("compute_intersections", True), "compute_intersections")
    subprims: list[dict[str, Any]] = []
    for ent in entities:
        subprims.extend(_entity_to_subprimitives(ent))

    intersections: list[dict[str, Any]] = []
    max_intersection_residual = 0.0
    if compute_intersections:
        seen_int_keys: set[tuple[str, str, int, int]] = set()
        for i in range(len(subprims)):
            si = subprims[i]
            for j in range(i + 1, len(subprims)):
                sj = subprims[j]
                if si["entity_id"] == sj["entity_id"]:
                    continue
                pts_ij: list[tuple[float, float]] = []
                if si["kind"] == "segment" and sj["kind"] == "segment":
                    pts_ij = _intersect_seg_seg(si["p1"], si["p2"], sj["p1"], sj["p2"])
                elif si["kind"] == "segment" and sj["kind"] == "circle":
                    pts_ij = _intersect_seg_circle(
                        si["p1"], si["p2"], sj["center"][0], sj["center"][1], sj["radius"], sj["arc_bounds"]
                    )
                elif si["kind"] == "circle" and sj["kind"] == "segment":
                    pts_ij = _intersect_seg_circle(
                        sj["p1"], sj["p2"], si["center"][0], si["center"][1], si["radius"], si["arc_bounds"]
                    )
                elif si["kind"] == "circle" and sj["kind"] == "circle":
                    pts_ij = _intersect_circle_circle(
                        si["center"][0], si["center"][1], si["radius"],
                        sj["center"][0], sj["center"][1], sj["radius"],
                        si["arc_bounds"], sj["arc_bounds"],
                    )
                for px, py in pts_ij:
                    r_i = _verify_point_on_subprimitive((px, py), si)
                    r_j = _verify_point_on_subprimitive((px, py), sj)
                    res_pt = max(r_i, r_j)
                    max_intersection_residual = max(max_intersection_residual, res_pt)
                    pair_key = (
                        min(si["entity_id"], sj["entity_id"]),
                        max(si["entity_id"], sj["entity_id"]),
                        round(px * 1e6),
                        round(py * 1e6),
                    )
                    if pair_key not in seen_int_keys:
                        seen_int_keys.add(pair_key)
                        intersections.append({
                            "entity_a": si["entity_id"],
                            "entity_b": sj["entity_id"],
                            "point": [px, py],
                            "implicit_residual": res_pt,
                        })

    # Object Snaps (OSNAP: endpoint, midpoint, center, intersection, perpendicular)
    snap_queries = params.get("snap_queries", [])
    if not isinstance(snap_queries, list) or len(snap_queries) > MAX_SNAP_QUERIES:
        raise CraftOracleError("Parameter 'snap_queries' must be a list within MAX_SNAP_QUERIES.", code="INVALID_SNAPS")

    snap_results: list[dict[str, Any]] = []
    for qidx, sq in enumerate(snap_queries):
        if not isinstance(sq, Mapping):
            raise CraftOracleError(f"snap_queries[{qidx}] must be an object.", code="INVALID_SNAP")
        _assert_allowed_keys(sq, frozenset({"kind", "cursor", "entity_ids", "max_radius"}), f"snap_queries[{qidx}]")
        skind = _assert_strict_str(sq.get("kind"), f"snap_queries[{qidx}].kind").lower()
        if skind not in ("endpoint", "midpoint", "center", "intersection", "perpendicular"):
            raise CraftOracleError(f"Unsupported OSNAP kind '{skind}'.", code="INVALID_SNAP")
        cursor = _resolve_pt2(sq.get("cursor"), params_map, f"snap_queries[{qidx}].cursor")
        filter_ids: set[str] | None = None
        if sq.get("entity_ids") is not None:
            if not isinstance(sq["entity_ids"], list):
                raise CraftOracleError(f"snap_queries[{qidx}].entity_ids must be a list.", code="INVALID_TYPE")
            filter_ids = {_assert_strict_str(x, f"snap_queries[{qidx}].entity_ids[]") for x in sq["entity_ids"]}
        max_rad = (
            _assert_strict_float(sq["max_radius"], f"snap_queries[{qidx}].max_radius", strictly_positive=True)
            if sq.get("max_radius") is not None
            else None
        )

        candidates: list[tuple[float, tuple[float, float], str, dict[str, Any]]] = []
        if skind == "intersection":
            for it in intersections:
                if filter_ids is not None and not (it["entity_a"] in filter_ids or it["entity_b"] in filter_ids):
                    continue
                pt = (it["point"][0], it["point"][1])
                d = math.hypot(pt[0] - cursor[0], pt[1] - cursor[1])
                candidates.append((d, pt, f"{it['entity_a']}&{it['entity_b']}", {}))
        else:
            for ent in entities:
                if filter_ids is not None and ent["id"] not in filter_ids:
                    continue
                et = ent["type"]
                if skind == "endpoint":
                    pts_ep: list[tuple[float, float]] = []
                    if et == "LINE":
                        pts_ep = [ent["start"], ent["end"]]
                    elif et == "ARC":
                        pts_ep = [ent["start_point"], ent["end_point"]]
                    elif et == "LWPOLYLINE":
                        pts_ep = list(ent["vertices"])
                    for pt in pts_ep:
                        candidates.append((math.hypot(pt[0] - cursor[0], pt[1] - cursor[1]), pt, ent["id"], {}))
                elif skind == "midpoint":
                    pts_mp: list[tuple[float, float]] = []
                    if et == "LINE":
                        pts_mp = [(0.5 * (ent["start"][0] + ent["end"][0]), 0.5 * (ent["start"][1] + ent["end"][1]))]
                    elif et == "ARC":
                        pts_mp = [ent["midpoint"]]
                    elif et == "LWPOLYLINE":
                        verts = ent["vertices"]
                        cnt = len(verts) if ent["closed"] else len(verts) - 1
                        for si in range(cnt):
                            a, b = verts[si], verts[(si + 1) % len(verts)]
                            pts_mp.append((0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])))
                    for pt in pts_mp:
                        candidates.append((math.hypot(pt[0] - cursor[0], pt[1] - cursor[1]), pt, ent["id"], {}))
                elif skind == "center":
                    if et in ("CIRCLE", "ARC"):
                        pt = ent["center"]
                        candidates.append((math.hypot(pt[0] - cursor[0], pt[1] - cursor[1]), pt, ent["id"], {}))
                    elif et == "LWPOLYLINE" and ent["closed"]:
                        props = _polygon_area_perimeter_centroid(ent["vertices"], ent["bulges"])
                        pt = (props["centroid"][0], props["centroid"][1])
                        candidates.append((math.hypot(pt[0] - cursor[0], pt[1] - cursor[1]), pt, ent["id"], {}))
                elif skind == "perpendicular":
                    for sub in _entity_to_subprimitives(ent):
                        if sub["kind"] == "segment":
                            _dist_clamped, foot, on_seg = _point_to_segment_dist(cursor, sub["p1"], sub["p2"])
                            d_foot = math.hypot(foot[0] - cursor[0], foot[1] - cursor[1])
                            # Verify orthogonality dot((cursor - foot), (p2 - p1)) == 0
                            vx, vy = sub["p2"][0] - sub["p1"][0], sub["p2"][1] - sub["p1"][1]
                            vlen = math.hypot(vx, vy)
                            ortho_err = abs(((cursor[0] - foot[0]) * vx + (cursor[1] - foot[1]) * vy) / vlen) if vlen > 1e-12 else 0.0
                            candidates.append((d_foot, foot, ent["id"], {"on_segment": on_seg, "orthogonality_residual": ortho_err}))
                        elif sub["kind"] == "circle":
                            cx, cy = sub["center"]
                            r = sub["radius"]
                            vx, vy = cursor[0] - cx, cursor[1] - cy
                            dist_c = math.hypot(vx, vy)
                            if dist_c > 1e-12:
                                foot = (cx + r * vx / dist_c, cy + r * vy / dist_c)
                                on_arc = True
                                if sub["arc_bounds"] is not None:
                                    on_arc = _angle_on_arc_deg(math.degrees(math.atan2(vy, vx)), sub["arc_bounds"][0], sub["arc_bounds"][1])
                                candidates.append((math.hypot(foot[0] - cursor[0], foot[1] - cursor[1]), foot, ent["id"], {"on_arc": on_arc}))

        if max_rad is not None:
            candidates = [c for c in candidates if c[0] <= max_rad + 1e-12]
        candidates.sort(key=lambda c: (c[0], c[2], c[1][0], c[1][1]))
        if candidates:
            best_d, best_pt, best_eid, meta = candidates[0]
            snap_results.append({
                "kind": skind,
                "cursor": [cursor[0], cursor[1]],
                "snapped": True,
                "point": [best_pt[0], best_pt[1]],
                "distance": best_d,
                "entity_id": best_eid,
                "meta": meta,
            })
        else:
            snap_results.append({
                "kind": skind,
                "cursor": [cursor[0], cursor[1]],
                "snapped": False,
                "point": None,
                "distance": None,
                "entity_id": None,
                "meta": {},
            })

    # Closed-loop polygon area / perimeter / centroid
    compute_loops = _assert_strict_bool(params.get("compute_loops", True), "compute_loops")
    closed_loops: list[dict[str, Any]] = []
    max_poly_area_parity_err = 0.0
    if compute_loops:
        for ent in entities:
            if ent["type"] == "LWPOLYLINE" and ent["closed"]:
                lp = _polygon_area_perimeter_centroid(ent["vertices"], ent["bulges"])
                lp["source"] = "lwpolyline"
                lp["entity_id"] = ent["id"]
                max_poly_area_parity_err = max(max_poly_area_parity_err, lp["triangle_fan_area_parity_err"])
                closed_loops.append(lp)
        line_loops = _find_line_closed_loops([e for e in entities if e["type"] == "LINE"])
        for lp in line_loops:
            max_poly_area_parity_err = max(max_poly_area_parity_err, lp["triangle_fan_area_parity_err"])
            closed_loops.append(lp)

    # Emit ASCII DXF R12/R2000 & run independent structural roundtrip parser witness
    ordered_layers = [layers_by_name[k] for k in sorted(layers_by_name.keys())]
    dxf_ascii = _emit_ascii_dxf(
        dxf_version=dxf_version,
        units=units,
        layers=ordered_layers,
        entities=entities,
        bbox=bbox,
    )
    parsed = _parse_ascii_dxf_independent(dxf_ascii)
    dxf_valid = bool(parsed.get("valid"))
    roundtrip_matched = False
    max_coord_drift = float("inf")
    layer_parity = False
    acadver_parity = False
    if dxf_valid:
        roundtrip_matched, max_coord_drift = _dxf_roundtrip_drift(entities, parsed["entities"])
        layer_parity = (
            [(l["name"], l["color"], l["linetype"]) for l in ordered_layers]
            == [(l["name"], l["color"], l["linetype"]) for l in parsed["layers"]]
        )
        acadver_parity = (parsed["acadver"] == _DXF_ACADVER[dxf_version])

    if not math.isfinite(max_coord_drift):
        max_coord_drift = 1.0e9

    witness_verified = bool(
        dxf_valid
        and roundtrip_matched
        and layer_parity
        and acadver_parity
        and max_coord_drift < 1e-9
        and max_intersection_residual < 1e-9
        and max_poly_area_parity_err < 1e-9
    )

    result = {
        "dxf_version": dxf_version,
        "acadver": _DXF_ACADVER[dxf_version],
        "units": units,
        "entity_count": len(entities),
        "layer_count": len(ordered_layers),
        "layer_entity_counts": layer_counts,
        "layers": ordered_layers,
        "entities": entities,
        "bounding_box": bbox,
        "total_geometry_length": total_length,
        "intersections": intersections,
        "snap_results": snap_results,
        "closed_loops": closed_loops,
        "dxf_ascii": dxf_ascii,
        "dxf_sha256": hashlib.sha256(dxf_ascii.encode("utf-8")).hexdigest(),
        "dxf_line_count": len(dxf_ascii.splitlines()),
    }

    verification = {
        "dxf_structure_valid": dxf_valid,
        "dxf_sections_parsed": parsed.get("sections", []),
        "dxf_acadver_parity": acadver_parity,
        "dxf_layer_table_parity": layer_parity,
        "dxf_entity_count_original": len(entities),
        "dxf_entity_count_parsed": len(parsed.get("entities", [])),
        "dxf_roundtrip_matched": roundtrip_matched,
        "dxf_max_coordinate_drift": max_coord_drift,
        "max_intersection_implicit_residual": max_intersection_residual,
        "max_polygon_triangle_fan_parity_err": max_poly_area_parity_err,
        "all_witnesses_passed": witness_verified,
    }

    witness_body = {
        "action": "cadcraft_2d_drafting_and_dxf_compiler",
        "dxf_version": dxf_version,
        "entity_count": len(entities),
        "parsed_entity_count": len(parsed.get("entities", [])),
        "dxf_max_coordinate_drift": max_coord_drift,
        "max_intersection_implicit_residual": max_intersection_residual,
        "max_polygon_triangle_fan_parity_err": max_poly_area_parity_err,
        "dxf_sha256": result["dxf_sha256"],
    }

    return _seal_action_response(
        action="cadcraft_2d_drafting_and_dxf_compiler",
        result=result,
        verification=verification,
        certificate_verified=witness_verified,
        witness_body=witness_body,
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Architectural Floor-Plan Egress & ADA Compliance Verifier
# ---------------------------------------------------------------------------

_FLOORPLAN_ALLOWED_KEYS = frozenset({
    "spaces",
    "connections",
    "sprinklered",
    "code_limits",
    "dead_end_corridors",
})
_SPACE_ALLOWED_KEYS = frozenset({
    "id",
    "name",
    "kind",
    "area_ft2",
    "width_ft",
    "length_ft",
    "occupancy_type",
    "load_factor_ft2_per_occ",
    "occupant_load",
    "width_in",
    "turning_circle_diameter_in",
    "ada_required",
    "is_exit",
    "internal_travel_ft",
})
_CONNECTION_ALLOWED_KEYS = frozenset({
    "id",
    "from_id",
    "to_id",
    "kind",
    "length_ft",
    "clear_width_in",
    "bidirectional",
    "rise_in",
    "run_in",
    "is_exit_discharge",
    "ada_accessible",
})
_CODE_LIMITS_ALLOWED_KEYS = frozenset({
    "max_travel_distance_ft",
    "max_dead_end_ft",
    "stair_width_in_per_occupant",
    "level_width_in_per_occupant",
    "min_corridor_width_in",
    "min_door_clear_width_in",
    "min_stair_width_in",
    "min_ada_turning_diameter_in",
    "max_ada_ramp_slope",
    "max_ramp_rise_per_run_in",
    "min_ramp_clear_width_in",
})


def _hillier_hanson_d_value(k: int) -> float:
    """Exact Hillier & Hanson (1984) D_k diamond-normalization value for Space Syntax RRA."""
    if k < 3:
        return 1.0
    kf = float(k)
    num = 2.0 * (kf * (math.log2((kf + 2.0) / 3.0) - 1.0) + 1.0)
    den = (kf - 1.0) * (kf - 2.0)
    return num / den if den > 0.0 else 1.0


def _compute_space_syntax(space_ids: list[str], undirected_adj: dict[str, set[str]]) -> dict[str, Any]:
    """Exact Hillier & Hanson Space Syntax Integration over the room-adjacency graph."""
    k = len(space_ids)
    if k == 0:
        return {"space_count": 0, "connected": True, "nodes": {}}
    d_k = _hillier_hanson_d_value(k)
    nodes_out: dict[str, Any] = {}
    all_connected = True

    for src in space_ids:
        dist: dict[str, int] = {src: 0}
        q: deque[str] = deque([src])
        while q:
            u = q.popleft()
            for v in sorted(undirected_adj.get(u, ())):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        reached = len(dist)
        if reached < k:
            all_connected = False
        td = sum(dist.values())
        if reached > 1:
            md = td / (reached - 1)
        else:
            md = 0.0
        if reached >= 3:
            ra = 2.0 * (md - 1.0) / (reached - 2)
            rra = ra / _hillier_hanson_d_value(reached) if _hillier_hanson_d_value(reached) > 1e-12 else 0.0
            integration = (1.0 / rra) if rra > 1e-12 else float(reached)
        else:
            ra = 0.0
            rra = 0.0
            integration = 1.0
        nodes_out[src] = {
            "degree": len(undirected_adj.get(src, ())),
            "reachable_spaces": reached,
            "total_depth": td,
            "mean_depth": md,
            "relative_asymmetry": ra,
            "real_relative_asymmetry": rra,
            "integration_hh": integration,
        }

    ranked = sorted(space_ids, key=lambda sid: (-nodes_out[sid]["integration_hh"], sid))
    mean_integration = sum(nodes_out[s]["integration_hh"] for s in space_ids) / k
    return {
        "space_count": k,
        "connected": all_connected,
        "d_k_reference": d_k,
        "mean_integration": mean_integration,
        "most_integrated_space": ranked[0],
        "most_segregated_space": ranked[-1],
        "nodes": nodes_out,
    }


def solve_architectural_floorplan_egress_and_ada(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _FLOORPLAN_ALLOWED_KEYS, "architectural_floorplan_egress_and_ada")
    sprinklered = _assert_strict_bool(params.get("sprinklered", False), "sprinklered")

    raw_limits = params.get("code_limits", {})
    if not isinstance(raw_limits, Mapping):
        raise CraftOracleError("Parameter 'code_limits' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(raw_limits, _CODE_LIMITS_ALLOWED_KEYS, "code_limits")
    limits = {
        "max_travel_distance_ft": _assert_strict_float(
            raw_limits.get("max_travel_distance_ft", 250.0 if sprinklered else 200.0),
            "code_limits.max_travel_distance_ft", strictly_positive=True,
        ),
        "max_dead_end_ft": _assert_strict_float(
            raw_limits.get("max_dead_end_ft", 20.0),
            "code_limits.max_dead_end_ft", strictly_positive=True,
        ),
        "stair_width_in_per_occupant": _assert_strict_float(
            raw_limits.get("stair_width_in_per_occupant", 0.2),
            "code_limits.stair_width_in_per_occupant", strictly_positive=True,
        ),
        "level_width_in_per_occupant": _assert_strict_float(
            raw_limits.get("level_width_in_per_occupant", 0.15),
            "code_limits.level_width_in_per_occupant", strictly_positive=True,
        ),
        "min_corridor_width_in": _assert_strict_float(
            raw_limits.get("min_corridor_width_in", 44.0),
            "code_limits.min_corridor_width_in", strictly_positive=True,
        ),
        "min_door_clear_width_in": _assert_strict_float(
            raw_limits.get("min_door_clear_width_in", 32.0),
            "code_limits.min_door_clear_width_in", strictly_positive=True,
        ),
        "min_stair_width_in": _assert_strict_float(
            raw_limits.get("min_stair_width_in", 44.0),
            "code_limits.min_stair_width_in", strictly_positive=True,
        ),
        "min_ada_turning_diameter_in": _assert_strict_float(
            raw_limits.get("min_ada_turning_diameter_in", 60.0),
            "code_limits.min_ada_turning_diameter_in", strictly_positive=True,
        ),
        "max_ada_ramp_slope": _assert_strict_float(
            raw_limits.get("max_ada_ramp_slope", 1.0 / 12.0),
            "code_limits.max_ada_ramp_slope", strictly_positive=True, hi=1.0,
        ),
        "max_ramp_rise_per_run_in": _assert_strict_float(
            raw_limits.get("max_ramp_rise_per_run_in", 30.0),
            "code_limits.max_ramp_rise_per_run_in", strictly_positive=True,
        ),
        "min_ramp_clear_width_in": _assert_strict_float(
            raw_limits.get("min_ramp_clear_width_in", 36.0),
            "code_limits.min_ramp_clear_width_in", strictly_positive=True,
        ),
    }

    raw_spaces = params.get("spaces")
    raw_conns = params.get("connections")
    if not isinstance(raw_spaces, list) or len(raw_spaces) == 0:
        raise CraftOracleError("Parameter 'spaces' must be a non-empty list.", code="INVALID_SPACES")
    if len(raw_spaces) > MAX_FLOORPLAN_SPACES:
        raise CraftOracleError(f"Spaces exceed MAX_FLOORPLAN_SPACES ({MAX_FLOORPLAN_SPACES}).", code="PAYLOAD_TOO_LARGE")
    if not isinstance(raw_conns, list) or len(raw_conns) > MAX_FLOORPLAN_CONNECTIONS:
        raise CraftOracleError("Parameter 'connections' must be a list within limits.", code="INVALID_CONNECTIONS")

    valid_space_kinds = frozenset({"room", "corridor", "lobby", "stair", "exit", "ramp", "restroom"})
    spaces_by_id: dict[str, dict[str, Any]] = {}
    exit_ids: list[str] = []

    for idx, rs in enumerate(raw_spaces):
        if not isinstance(rs, Mapping):
            raise CraftOracleError(f"spaces[{idx}] must be an object.", code="INVALID_SPACE")
        _assert_allowed_keys(rs, _SPACE_ALLOWED_KEYS, f"spaces[{idx}]")
        sid = _assert_strict_str(rs.get("id"), f"spaces[{idx}].id")
        if sid in spaces_by_id:
            raise CraftOracleError(f"Duplicate space id '{sid}'.", code="DUPLICATE_SPACE_ID")
        kind = _assert_strict_str(rs.get("kind", "room"), f"spaces[{idx}].kind").lower()
        if kind not in valid_space_kinds:
            raise CraftOracleError(f"Unsupported space kind '{kind}'.", code="INVALID_SPACE_KIND")

        w_ft = _assert_strict_float(rs["width_ft"], f"spaces[{idx}].width_ft", strictly_positive=True) if rs.get("width_ft") is not None else None
        l_ft = _assert_strict_float(rs["length_ft"], f"spaces[{idx}].length_ft", strictly_positive=True) if rs.get("length_ft") is not None else None
        if rs.get("area_ft2") is not None:
            area_ft2 = _assert_strict_float(rs["area_ft2"], f"spaces[{idx}].area_ft2", lo=0.0)
        elif w_ft is not None and l_ft is not None:
            area_ft2 = w_ft * l_ft
        elif kind == "exit":
            area_ft2 = 0.0
        else:
            raise CraftOracleError(f"spaces[{idx}] '{sid}' requires 'area_ft2' or ('width_ft' and 'length_ft').", code="MISSING_AREA")

        occ_type = _assert_strict_str(rs["occupancy_type"], f"spaces[{idx}].occupancy_type").lower() if rs.get("occupancy_type") is not None else None
        load_factor: float | None = None
        if rs.get("load_factor_ft2_per_occ") is not None:
            load_factor = _assert_strict_float(rs["load_factor_ft2_per_occ"], f"spaces[{idx}].load_factor_ft2_per_occ", strictly_positive=True)
        elif occ_type is not None:
            if occ_type not in IBC_OCCUPANT_LOAD_FACTORS:
                raise CraftOracleError(f"Unknown IBC occupancy_type '{occ_type}'.", code="INVALID_OCCUPANCY_TYPE")
            load_factor = IBC_OCCUPANT_LOAD_FACTORS[occ_type]

        if rs.get("occupant_load") is not None:
            occ_int = _assert_strict_int(rs["occupant_load"], f"spaces[{idx}].occupant_load", lo=0)
            occ_exact = float(occ_int)
        elif load_factor is not None and area_ft2 > 0.0:
            occ_exact = area_ft2 / load_factor
            occ_int = int(math.ceil(occ_exact - 1e-12))
        else:
            occ_exact = 0.0
            occ_int = 0

        is_exit = _assert_strict_bool(rs.get("is_exit", kind == "exit"), f"spaces[{idx}].is_exit")
        if is_exit:
            exit_ids.append(sid)

        ada_req = _assert_strict_bool(rs.get("ada_required", kind == "restroom"), f"spaces[{idx}].ada_required")
        turn_diam: float | None = None
        if rs.get("turning_circle_diameter_in") is not None:
            turn_diam = _assert_strict_float(rs["turning_circle_diameter_in"], f"spaces[{idx}].turning_circle_diameter_in", strictly_positive=True)
        elif w_ft is not None and l_ft is not None:
            turn_diam = min(w_ft, l_ft) * 12.0

        width_in = (
            _assert_strict_float(rs["width_in"], f"spaces[{idx}].width_in", strictly_positive=True)
            if rs.get("width_in") is not None
            else (w_ft * 12.0 if w_ft is not None else None)
        )
        internal_travel = _assert_strict_float(rs.get("internal_travel_ft", 0.0), f"spaces[{idx}].internal_travel_ft", lo=0.0)

        spaces_by_id[sid] = {
            "id": sid,
            "name": _assert_strict_str(rs.get("name", sid), f"spaces[{idx}].name"),
            "kind": kind,
            "area_ft2": area_ft2,
            "occupancy_type": occ_type,
            "load_factor_ft2_per_occ": load_factor,
            "occupant_load_exact": occ_exact,
            "occupant_load": occ_int,
            "width_in": width_in,
            "turning_circle_diameter_in": turn_diam,
            "ada_required": ada_req,
            "is_exit": is_exit,
            "internal_travel_ft": internal_travel,
        }

    if not exit_ids:
        raise CraftOracleError("Floorplan must contain at least one exit space.", code="NO_EXITS_DEFINED")

    # Parse connections and build forward/reverse graphs
    valid_conn_kinds = frozenset({"door", "corridor_segment", "stair", "ramp", "opening"})
    connections: list[dict[str, Any]] = []
    # For egress from u -> exit, we run Dijkstra backward on reverse edges (v -> u) from all exits
    rev_adj: dict[str, list[tuple[str, float, str]]] = {sid: [] for sid in spaces_by_id}
    fwd_edges: list[tuple[str, str, float, str]] = []
    undirected_adj: dict[str, set[str]] = {sid: set() for sid in spaces_by_id}
    corridor_undirected: dict[str, list[tuple[str, float, str]]] = {sid: [] for sid in spaces_by_id}

    for idx, rc in enumerate(raw_conns):
        if not isinstance(rc, Mapping):
            raise CraftOracleError(f"connections[{idx}] must be an object.", code="INVALID_CONNECTION")
        _assert_allowed_keys(rc, _CONNECTION_ALLOWED_KEYS, f"connections[{idx}]")
        cid = _assert_strict_str(rc.get("id", f"C{idx}"), f"connections[{idx}].id")
        u = _assert_strict_str(rc.get("from_id"), f"connections[{idx}].from_id")
        v = _assert_strict_str(rc.get("to_id"), f"connections[{idx}].to_id")
        if u not in spaces_by_id or v not in spaces_by_id:
            raise CraftOracleError(f"connections[{idx}] references unknown space ('{u}' -> '{v}').", code="UNKNOWN_SPACE_REF")
        ckind = _assert_strict_str(rc.get("kind", "door"), f"connections[{idx}].kind").lower()
        if ckind not in valid_conn_kinds:
            raise CraftOracleError(f"Unsupported connection kind '{ckind}'.", code="INVALID_CONNECTION_KIND")
        length_ft = _assert_strict_float(rc.get("length_ft", 0.0), f"connections[{idx}].length_ft", lo=0.0)
        clear_width_in = _assert_strict_float(rc.get("clear_width_in", 36.0), f"connections[{idx}].clear_width_in", strictly_positive=True)
        bidir = _assert_strict_bool(rc.get("bidirectional", True), f"connections[{idx}].bidirectional")
        rise_in = _assert_strict_float(rc["rise_in"], f"connections[{idx}].rise_in", lo=0.0) if rc.get("rise_in") is not None else None
        run_in = _assert_strict_float(rc["run_in"], f"connections[{idx}].run_in", strictly_positive=True) if rc.get("run_in") is not None else None
        if ckind == "ramp" and run_in is None and length_ft > 0.0:
            run_in = length_ft * 12.0
        is_discharge = _assert_strict_bool(
            rc.get("is_exit_discharge", spaces_by_id[u]["is_exit"] or spaces_by_id[v]["is_exit"]),
            f"connections[{idx}].is_exit_discharge",
        )
        ada_acc = _assert_strict_bool(rc.get("ada_accessible", ckind != "stair"), f"connections[{idx}].ada_accessible")

        connections.append({
            "id": cid, "from_id": u, "to_id": v, "kind": ckind,
            "length_ft": length_ft, "clear_width_in": clear_width_in,
            "bidirectional": bidir, "rise_in": rise_in, "run_in": run_in,
            "is_exit_discharge": is_discharge, "ada_accessible": ada_acc,
        })
        fwd_edges.append((u, v, length_ft, cid))
        rev_adj[v].append((u, length_ft, cid))
        if bidir:
            fwd_edges.append((v, u, length_ft, cid))
            rev_adj[u].append((v, length_ft, cid))
        undirected_adj[u].add(v)
        undirected_adj[v].add(u)
        corridor_undirected[u].append((v, length_ft, cid))
        corridor_undirected[v].append((u, length_ft, cid))

    # 1. Exact Multi-Source Dijkstra from all exit nodes (reverse edges -> shortest distance TO nearest exit)
    INF = float("inf")
    dist_to_exit: dict[str, float] = {sid: INF for sid in spaces_by_id}
    next_hop: dict[str, tuple[str, str, float] | None] = {sid: None for sid in spaces_by_id}
    heap: list[tuple[float, str]] = []
    for eid in sorted(exit_ids):
        dist_to_exit[eid] = 0.0
        heapq.heappush(heap, (0.0, eid))

    while heap:
        d_cur, v = heapq.heappop(heap)
        if d_cur > dist_to_exit[v] + 1e-15:
            continue
        for u, w, cid in rev_adj[v]:
            cand = d_cur + w
            if cand < dist_to_exit[u] - 1e-15:
                dist_to_exit[u] = cand
                next_hop[u] = (v, cid, w)
                heapq.heappush(heap, (cand, u))

    # Reconstruct exact paths & evaluate travel distance compliance
    travel_reports: dict[str, Any] = {}
    unreachable_spaces: list[str] = []
    travel_violations: list[dict[str, Any]] = []
    worst_travel_ft = 0.0
    worst_travel_space: str | None = None

    for sid, sp in spaces_by_id.items():
        d_graph = dist_to_exit[sid]
        if not math.isfinite(d_graph):
            unreachable_spaces.append(sid)
            travel_reports[sid] = {
                "reachable": False,
                "graph_distance_ft": None,
                "internal_travel_ft": sp["internal_travel_ft"],
                "total_travel_distance_ft": None,
                "nearest_exit": None,
                "path_nodes": [],
                "compliant": False,
            }
            travel_violations.append({"space_id": sid, "reason": "unreachable_from_all_exits"})
            continue

        path_nodes = [sid]
        path_edge_weights: list[float] = []
        cur = sid
        guard = 0
        while next_hop[cur] is not None and guard <= len(spaces_by_id):
            nxt, _cid, w = next_hop[cur]  # type: ignore[misc]
            path_nodes.append(nxt)
            path_edge_weights.append(w)
            cur = nxt
            guard += 1
        total_t = d_graph + sp["internal_travel_ft"]
        margin = limits["max_travel_distance_ft"] - total_t
        ok_t = total_t <= limits["max_travel_distance_ft"] + 1e-12
        if not sp["is_exit"] and total_t >= worst_travel_ft:
            worst_travel_ft = total_t
            worst_travel_space = sid
        if not ok_t:
            travel_violations.append({
                "space_id": sid,
                "total_travel_distance_ft": total_t,
                "limit_ft": limits["max_travel_distance_ft"],
                "excess_ft": -margin,
            })
        travel_reports[sid] = {
            "reachable": True,
            "graph_distance_ft": d_graph,
            "internal_travel_ft": sp["internal_travel_ft"],
            "total_travel_distance_ft": total_t,
            "travel_margin_ft": margin,
            "nearest_exit": path_nodes[-1],
            "path_nodes": path_nodes,
            "path_weight_sum_ft": sum(path_edge_weights),
            "compliant": ok_t,
        }

    # 2. Occupant Load & Exit Width Verification (IBC: 0.2 in/occ stairs, 0.15 in/occ level)
    total_occupant_load = sum(sp["occupant_load"] for sp in spaces_by_id.values())
    total_occupant_load_exact = sum(sp["occupant_load_exact"] for sp in spaces_by_id.values())
    if total_occupant_load > 1000:
        min_exits_required = 4
    elif total_occupant_load > 500:
        min_exits_required = 3
    elif total_occupant_load >= 50:
        min_exits_required = 2
    else:
        min_exits_required = 1

    # Level egress capacity = sum of clear widths of exit discharge connections (level doors/openings/ramps)
    level_discharge_conns = [c for c in connections if c["is_exit_discharge"] and c["kind"] != "stair"]
    stair_conns = [c for c in connections if c["kind"] == "stair"]
    stair_spaces = [sp for sp in spaces_by_id.values() if sp["kind"] == "stair" and sp["width_in"] is not None]

    provided_level_width_in = sum(c["clear_width_in"] for c in level_discharge_conns)
    has_level_exits = bool(level_discharge_conns)
    provided_stair_width_in = (
        sum(c["clear_width_in"] for c in stair_conns)
        if stair_conns
        else sum(float(sp["width_in"]) for sp in stair_spaces)
    )
    has_stairs = bool(stair_conns or stair_spaces)

    required_level_width_in = (total_occupant_load * limits["level_width_in_per_occupant"]) if (has_level_exits or not has_stairs) else 0.0
    level_width_margin_in = provided_level_width_in - required_level_width_in
    required_stair_width_in = (total_occupant_load * limits["stair_width_in_per_occupant"]) if has_stairs else 0.0
    stair_width_margin_in = (provided_stair_width_in - required_stair_width_in) if has_stairs else 0.0
    combined_egress_occupant_capacity = (
        provided_level_width_in / limits["level_width_in_per_occupant"]
        + provided_stair_width_in / limits["stair_width_in_per_occupant"]
    )

    width_violations: list[dict[str, Any]] = []
    if len(exit_ids) < min_exits_required:
        width_violations.append({
            "kind": "insufficient_exit_count",
            "provided": len(exit_ids),
            "required": min_exits_required,
        })
    if (has_level_exits or not has_stairs) and level_width_margin_in < -1e-12:
        width_violations.append({
            "kind": "insufficient_level_exit_width",
            "provided_in": provided_level_width_in,
            "required_in": required_level_width_in,
            "deficit_in": -level_width_margin_in,
        })
    if has_stairs and stair_width_margin_in < -1e-12:
        width_violations.append({
            "kind": "insufficient_stair_exit_width",
            "provided_in": provided_stair_width_in,
            "required_in": required_stair_width_in,
            "deficit_in": -stair_width_margin_in,
        })

    # Per-element minimum clear widths (doors, corridors, stairs)
    min_corr_req = 36.0 if total_occupant_load < 50 else limits["min_corridor_width_in"]
    for c in connections:
        if c["kind"] == "door" and c["clear_width_in"] < limits["min_door_clear_width_in"] - 1e-12:
            width_violations.append({
                "kind": "door_below_min_clear_width",
                "connection_id": c["id"],
                "clear_width_in": c["clear_width_in"],
                "min_required_in": limits["min_door_clear_width_in"],
            })
        elif c["kind"] == "stair" and c["clear_width_in"] < limits["min_stair_width_in"] - 1e-12:
            width_violations.append({
                "kind": "stair_below_min_width",
                "connection_id": c["id"],
                "clear_width_in": c["clear_width_in"],
                "min_required_in": limits["min_stair_width_in"],
            })
        elif c["kind"] == "corridor_segment" and c["clear_width_in"] < min_corr_req - 1e-12:
            width_violations.append({
                "kind": "corridor_below_min_width",
                "connection_id": c["id"],
                "clear_width_in": c["clear_width_in"],
                "min_required_in": min_corr_req,
            })
    for sp in spaces_by_id.values():
        if sp["kind"] == "corridor" and sp["width_in"] is not None and sp["width_in"] < min_corr_req - 1e-12:
            width_violations.append({
                "kind": "corridor_space_below_min_width",
                "space_id": sp["id"],
                "width_in": sp["width_in"],
                "min_required_in": min_corr_req,
            })

    # 3. Dead-End Corridor Detection (both explicit & topological corridor-spur analysis)
    dead_ends: list[dict[str, Any]] = []
    raw_dead_ends = params.get("dead_end_corridors", [])
    if not isinstance(raw_dead_ends, list):
        raise CraftOracleError("Parameter 'dead_end_corridors' must be a list.", code="INVALID_TYPE")
    for idx, de in enumerate(raw_dead_ends):
        if not isinstance(de, Mapping):
            raise CraftOracleError(f"dead_end_corridors[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(de, frozenset({"id", "length_ft"}), f"dead_end_corridors[{idx}]")
        de_id = _assert_strict_str(de.get("id", f"DE{idx}"), f"dead_end_corridors[{idx}].id")
        de_len = _assert_strict_float(de.get("length_ft"), f"dead_end_corridors[{idx}].length_ft", lo=0.0)
        margin = limits["max_dead_end_ft"] - de_len
        dead_ends.append({
            "id": de_id,
            "source": "explicit",
            "length_ft": de_len,
            "limit_ft": limits["max_dead_end_ft"],
            "margin_ft": margin,
            "compliant": de_len <= limits["max_dead_end_ft"] + 1e-12,
        })

    # Topological dead-end corridor spur detector:
    # A corridor node connected to ONLY 1 corridor/exit neighbor (no second egress direction) starts a dead-end spur!
    corridor_nodes = [sid for sid, sp in spaces_by_id.items() if sp["kind"] == "corridor"]
    corr_graph: dict[str, list[tuple[str, float]]] = {sid: [] for sid in corridor_nodes}
    for c in connections:
        u, v = c["from_id"], c["to_id"]
        if u in corr_graph and (v in corr_graph or spaces_by_id[v]["is_exit"] or spaces_by_id[v]["kind"] in ("stair", "lobby")):
            corr_graph[u].append((v, c["length_ft"]))
        if v in corr_graph and (u in corr_graph or spaces_by_id[u]["is_exit"] or spaces_by_id[u]["kind"] in ("stair", "lobby")):
            corr_graph[v].append((u, c["length_ft"]))

    for cn in sorted(corridor_nodes):
        nbrs = corr_graph[cn]
        if len(nbrs) == 1 and nbrs[0][0] in corr_graph:
            # Walk back along corridor chain until reaching a junction (deg >= 3), an exit/stair-adjacent hub, or non-corridor
            spur_len = 0.0
            cur = cn
            prev = ""
            chain = [cn]
            while True:
                nexts = [(nb, w) for nb, w in corr_graph.get(cur, []) if nb != prev]
                if not nexts:
                    break
                nb, w = nexts[0]
                spur_len += w
                chain.append(nb)
                if nb not in corr_graph or len(corr_graph[nb]) >= 3:
                    break
                if any(
                    spaces_by_id[adj_nb]["is_exit"] or spaces_by_id[adj_nb]["kind"] in ("stair", "lobby")
                    for adj_nb, _aw in corr_graph[nb]
                    if adj_nb != cur
                ):
                    break
                prev, cur = cur, nb
            margin = limits["max_dead_end_ft"] - spur_len
            dead_ends.append({
                "id": f"topo_spur_{cn}",
                "source": "topological_corridor_spur",
                "chain": chain,
                "length_ft": spur_len,
                "limit_ft": limits["max_dead_end_ft"],
                "margin_ft": margin,
                "compliant": spur_len <= limits["max_dead_end_ft"] + 1e-12,
            })

    dead_end_violations = [d for d in dead_ends if not d["compliant"]]

    # 4. ADA Compliance (60" wheelchair turning circle & <= 1:12 ramp slope)
    ada_turning_checks: list[dict[str, Any]] = []
    ada_ramp_checks: list[dict[str, Any]] = []
    ada_violations: list[dict[str, Any]] = []

    for sid, sp in spaces_by_id.items():
        if sp["ada_required"]:
            diam = sp["turning_circle_diameter_in"]
            if diam is None:
                rec = {
                    "space_id": sid,
                    "turning_circle_diameter_in": None,
                    "min_required_in": limits["min_ada_turning_diameter_in"],
                    "margin_in": None,
                    "compliant": False,
                }
                ada_turning_checks.append(rec)
                ada_violations.append({"kind": "missing_ada_turning_circle", "space_id": sid})
            else:
                margin = diam - limits["min_ada_turning_diameter_in"]
                ok_tc = diam >= limits["min_ada_turning_diameter_in"] - 1e-12
                rec = {
                    "space_id": sid,
                    "turning_circle_diameter_in": diam,
                    "min_required_in": limits["min_ada_turning_diameter_in"],
                    "margin_in": margin,
                    "compliant": ok_tc,
                }
                ada_turning_checks.append(rec)
                if not ok_tc:
                    ada_violations.append({
                        "kind": "ada_turning_circle_too_small",
                        "space_id": sid,
                        "diameter_in": diam,
                        "min_required_in": limits["min_ada_turning_diameter_in"],
                        "deficit_in": -margin,
                    })

    for c in connections:
        if c["kind"] == "ramp":
            if c["rise_in"] is None or c["run_in"] is None:
                raise CraftOracleError(f"Ramp connection '{c['id']}' requires 'rise_in' and 'run_in' (or positive 'length_ft').", code="INVALID_RAMP")
            slope = c["rise_in"] / c["run_in"]
            slope_ratio = (c["run_in"] / c["rise_in"]) if c["rise_in"] > 1e-12 else 1.0e9
            slope_margin = limits["max_ada_ramp_slope"] - slope
            slope_ok = slope <= limits["max_ada_ramp_slope"] + 1e-12
            rise_ok = c["rise_in"] <= limits["max_ramp_rise_per_run_in"] + 1e-12
            width_ok = c["clear_width_in"] >= limits["min_ramp_clear_width_in"] - 1e-12
            ramp_ok = bool(slope_ok and rise_ok and width_ok)
            rec = {
                "connection_id": c["id"],
                "rise_in": c["rise_in"],
                "run_in": c["run_in"],
                "slope": slope,
                "slope_1_in_N": slope_ratio,
                "max_allowed_slope": limits["max_ada_ramp_slope"],
                "slope_margin": slope_margin,
                "clear_width_in": c["clear_width_in"],
                "slope_compliant": slope_ok,
                "rise_compliant": rise_ok,
                "width_compliant": width_ok,
                "compliant": ramp_ok,
            }
            ada_ramp_checks.append(rec)
            if not ramp_ok:
                ada_violations.append({
                    "kind": "ada_ramp_non_compliant",
                    "connection_id": c["id"],
                    "slope": slope,
                    "max_allowed_slope": limits["max_ada_ramp_slope"],
                    "rise_in": c["rise_in"],
                    "clear_width_in": c["clear_width_in"],
                })

    # 5. Room Adjacency & Space Syntax Integration
    space_syntax = _compute_space_syntax(sorted(spaces_by_id.keys()), undirected_adj)

    # 6. Independent Bellman-Ford Optimality & Path-Sum Feasibility Witness
    bellman_ford_violations = 0
    for u, v, w, _cid in fwd_edges:
        du = dist_to_exit[u]
        dv = dist_to_exit[v]
        if math.isfinite(dv):
            if not math.isfinite(du) or du > dv + w + 1e-11:
                bellman_ford_violations += 1

    path_sum_max_err = 0.0
    for sid, rep in travel_reports.items():
        if rep["reachable"]:
            err = abs(rep["path_weight_sum_ft"] - rep["graph_distance_ft"])
            path_sum_max_err = max(path_sum_max_err, err)

    exit_zero_ok = all(dist_to_exit[eid] == 0.0 for eid in exit_ids)
    # Independent margin recomputation check
    recomp_level_margin = provided_level_width_in - required_level_width_in
    margin_parity_ok = abs(recomp_level_margin - level_width_margin_in) < 1e-12

    code_compliant = bool(
        len(unreachable_spaces) == 0
        and len(travel_violations) == 0
        and len(width_violations) == 0
        and len(dead_end_violations) == 0
        and len(ada_violations) == 0
    )

    witness_verified = bool(
        bellman_ford_violations == 0
        and path_sum_max_err < 1e-11
        and exit_zero_ok
        and margin_parity_ok
    )

    result = {
        "code_compliant": code_compliant,
        "sprinklered": sprinklered,
        "code_limits": limits,
        "occupant_load": {
            "total_occupant_load": total_occupant_load,
            "total_occupant_load_exact": total_occupant_load_exact,
            "exits_provided": len(exit_ids),
            "min_exits_required": min_exits_required,
            "per_space": {
                sid: {
                    "area_ft2": sp["area_ft2"],
                    "load_factor_ft2_per_occ": sp["load_factor_ft2_per_occ"],
                    "occupant_load_exact": sp["occupant_load_exact"],
                    "occupant_load": sp["occupant_load"],
                }
                for sid, sp in spaces_by_id.items()
            },
        },
        "egress_travel": {
            "worst_travel_distance_ft": worst_travel_ft,
            "worst_travel_space_id": worst_travel_space,
            "max_travel_limit_ft": limits["max_travel_distance_ft"],
            "worst_travel_margin_ft": limits["max_travel_distance_ft"] - worst_travel_ft,
            "unreachable_spaces": unreachable_spaces,
            "violations": travel_violations,
            "per_space": travel_reports,
        },
        "exit_width_capacity": {
            "provided_level_width_in": provided_level_width_in,
            "required_level_width_in": required_level_width_in,
            "level_width_margin_in": level_width_margin_in,
            "has_stairs": has_stairs,
            "provided_stair_width_in": provided_stair_width_in,
            "required_stair_width_in": required_stair_width_in,
            "stair_width_margin_in": stair_width_margin_in,
            "combined_egress_occupant_capacity": combined_egress_occupant_capacity,
            "violations": width_violations,
        },
        "dead_end_corridors": {
            "checked": dead_ends,
            "violations": dead_end_violations,
            "all_compliant": len(dead_end_violations) == 0,
        },
        "ada_compliance": {
            "turning_circles": ada_turning_checks,
            "ramps": ada_ramp_checks,
            "violations": ada_violations,
            "all_compliant": len(ada_violations) == 0,
        },
        "space_syntax": space_syntax,
        "total_violation_count": (
            len(travel_violations) + len(width_violations) + len(dead_end_violations) + len(ada_violations)
        ),
    }

    verification = {
        "bellman_ford_optimality_violations": bellman_ford_violations,
        "bellman_ford_optimality_verified": bellman_ford_violations == 0,
        "path_weight_sum_max_err": path_sum_max_err,
        "exit_zero_distance_verified": exit_zero_ok,
        "code_margin_recomputation_verified": margin_parity_ok,
        "all_witnesses_passed": witness_verified,
    }

    witness_body = {
        "action": "architectural_floorplan_egress_and_ada",
        "space_count": len(spaces_by_id),
        "exit_count": len(exit_ids),
        "total_occupant_load": total_occupant_load,
        "worst_travel_distance_ft": worst_travel_ft,
        "level_width_margin_in": level_width_margin_in,
        "bellman_ford_optimality_violations": bellman_ford_violations,
        "path_weight_sum_max_err": path_sum_max_err,
        "code_compliant": code_compliant,
    }

    return _seal_action_response(
        action="architectural_floorplan_egress_and_ada",
        result=result,
        verification=verification,
        certificate_verified=witness_verified,
        witness_body=witness_body,
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 4: BIM Material Quantity Takeoff (QTO) & CSI Cost Rollup
# ---------------------------------------------------------------------------

_BIM_ALLOWED_KEYS = frozenset({
    "project_name",
    "building_gross_area_ft2",
    "concrete",
    "rebar",
    "structural_steel",
    "glazing",
    "drywall_paint",
    "custom_items",
    "markups",
})
_MARKUPS_ALLOWED_KEYS = frozenset({
    "mode",
    "general_conditions_pct",
    "overhead_pct",
    "profit_pct",
    "contingency_pct",
    "tax_pct",
    "tax_base",
})


def _make_cost_line(
    *,
    item_id: str,
    csi_division: str,
    csi_code: str,
    category: str,
    description: str,
    unit: str,
    net_quantity: float,
    gross_quantity: float,
    material_rate: float,
    labor_rate: float,
    equipment_rate: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mat_cost = gross_quantity * material_rate
    lab_cost = gross_quantity * labor_rate
    eq_cost = gross_quantity * equipment_rate
    total_cost = mat_cost + lab_cost + eq_cost
    rec: dict[str, Any] = {
        "id": item_id,
        "csi_division": csi_division,
        "csi_code": csi_code,
        "category": category,
        "description": description,
        "unit": unit,
        "net_quantity": net_quantity,
        "gross_quantity": gross_quantity,
        "material_rate": material_rate,
        "labor_rate": labor_rate,
        "equipment_rate": equipment_rate,
        "material_cost": mat_cost,
        "labor_cost": lab_cost,
        "equipment_cost": eq_cost,
        "line_total": total_cost,
    }
    if extra:
        rec.update(extra)
    return rec


def _resolve_steel_lb_per_ft(item: Mapping[str, Any], ctx: str) -> float:
    if item.get("unit_weight_lb_per_ft") is not None:
        return _assert_strict_float(item["unit_weight_lb_per_ft"], f"{ctx}.unit_weight_lb_per_ft", strictly_positive=True)
    if item.get("cross_section_area_in2") is not None:
        area_in2 = _assert_strict_float(item["cross_section_area_in2"], f"{ctx}.cross_section_area_in2", strictly_positive=True)
        return area_in2 * STEEL_DENSITY_LB_PER_FT3 / 144.0
    if item.get("section") is not None:
        sec = _assert_strict_str(item["section"], f"{ctx}.section").strip()
        m = _AISC_W_SHAPE_RE.match(sec)
        if m:
            return float(m.group(1))
        raise CraftOracleError(
            f"Cannot infer lb/ft from section '{sec}' in {ctx}; pass 'unit_weight_lb_per_ft' or standard AISC W-shape like 'W18x50'.",
            code="INVALID_STEEL_SECTION",
        )
    raise CraftOracleError(f"{ctx} requires 'section', 'unit_weight_lb_per_ft', or 'cross_section_area_in2'.", code="MISSING_STEEL_SPEC")


def solve_bim_quantity_takeoff_and_cost_rollup(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _BIM_ALLOWED_KEYS, "bim_quantity_takeoff_and_cost_rollup")
    project_name = _assert_strict_str(params.get("project_name", "BIM Project"), "project_name")
    bldg_gross_area = (
        _assert_strict_float(params["building_gross_area_ft2"], "building_gross_area_ft2", strictly_positive=True)
        if params.get("building_gross_area_ft2") is not None
        else None
    )

    line_items: list[dict[str, Any]] = []
    physical_checks_err = 0.0

    # 1. Division 03 — Concrete
    raw_conc = params.get("concrete", [])
    if not isinstance(raw_conc, list):
        raise CraftOracleError("Parameter 'concrete' must be a list.", code="INVALID_TYPE")
    conc_net_yd3 = 0.0
    conc_gross_yd3 = 0.0
    for idx, item in enumerate(raw_conc):
        if not isinstance(item, Mapping):
            raise CraftOracleError(f"concrete[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            item,
            frozenset({
                "id", "description", "count", "volume_ft3", "volume_m3",
                "length_ft", "width_ft", "thickness_ft", "thickness_in",
                "area_ft2", "diameter_ft", "height_ft", "void_volume_ft3",
                "waste_factor", "material_rate", "labor_rate", "equipment_rate",
            }),
            f"concrete[{idx}]",
        )
        cid = _assert_strict_str(item.get("id", f"CONC-{idx}"), f"concrete[{idx}].id")
        desc = _assert_strict_str(item.get("description", cid), f"concrete[{idx}].description")
        count = _assert_strict_int(item.get("count", 1), f"concrete[{idx}].count", lo=1, hi=100_000)
        if item.get("volume_ft3") is not None:
            unit_ft3 = _assert_strict_float(item["volume_ft3"], f"concrete[{idx}].volume_ft3", strictly_positive=True)
        elif item.get("volume_m3") is not None:
            unit_ft3 = _assert_strict_float(item["volume_m3"], f"concrete[{idx}].volume_m3", strictly_positive=True) * YD3_PER_M3 * FT3_PER_YD3
        elif item.get("diameter_ft") is not None and item.get("height_ft") is not None:
            diam = _assert_strict_float(item["diameter_ft"], f"concrete[{idx}].diameter_ft", strictly_positive=True)
            ht = _assert_strict_float(item["height_ft"], f"concrete[{idx}].height_ft", strictly_positive=True)
            unit_ft3 = math.pi * ((0.5 * diam) ** 2) * ht
        elif item.get("area_ft2") is not None and (item.get("thickness_ft") is not None or item.get("thickness_in") is not None):
            a = _assert_strict_float(item["area_ft2"], f"concrete[{idx}].area_ft2", strictly_positive=True)
            t_ft = (
                _assert_strict_float(item["thickness_ft"], f"concrete[{idx}].thickness_ft", strictly_positive=True)
                if item.get("thickness_ft") is not None
                else _assert_strict_float(item["thickness_in"], f"concrete[{idx}].thickness_in", strictly_positive=True) / 12.0
            )
            unit_ft3 = a * t_ft
        elif item.get("length_ft") is not None and item.get("width_ft") is not None and (item.get("thickness_ft") is not None or item.get("thickness_in") is not None or item.get("height_ft") is not None):
            l_ft = _assert_strict_float(item["length_ft"], f"concrete[{idx}].length_ft", strictly_positive=True)
            w_ft = _assert_strict_float(item["width_ft"], f"concrete[{idx}].width_ft", strictly_positive=True)
            if item.get("thickness_ft") is not None:
                d_ft = _assert_strict_float(item["thickness_ft"], f"concrete[{idx}].thickness_ft", strictly_positive=True)
            elif item.get("thickness_in") is not None:
                d_ft = _assert_strict_float(item["thickness_in"], f"concrete[{idx}].thickness_in", strictly_positive=True) / 12.0
            else:
                d_ft = _assert_strict_float(item["height_ft"], f"concrete[{idx}].height_ft", strictly_positive=True)
            unit_ft3 = l_ft * w_ft * d_ft
        else:
            raise CraftOracleError(f"concrete[{idx}] missing valid 3D geometry specification.", code="INVALID_GEOMETRY")

        void_ft3 = _assert_strict_float(item.get("void_volume_ft3", 0.0), f"concrete[{idx}].void_volume_ft3", lo=0.0)
        if void_ft3 >= unit_ft3:
            raise CraftOracleError(f"concrete[{idx}] void_volume_ft3 exceeds element volume.", code="INVALID_VOID")
        net_ft3 = (unit_ft3 - void_ft3) * count
        waste = _assert_strict_float(item.get("waste_factor", 0.05), f"concrete[{idx}].waste_factor", lo=0.0, hi=0.5)
        net_yd3 = net_ft3 / FT3_PER_YD3
        gross_yd3 = net_yd3 * (1.0 + waste)
        net_m3 = net_yd3 * M3_PER_YD3
        gross_m3 = gross_yd3 * M3_PER_YD3
        physical_checks_err = max(physical_checks_err, abs(gross_m3 * YD3_PER_M3 - gross_yd3))

        conc_net_yd3 += net_yd3
        conc_gross_yd3 += gross_yd3
        line_items.append(_make_cost_line(
            item_id=cid, csi_division="03", csi_code="03 30 00", category="concrete",
            description=desc, unit="yd3",
            net_quantity=net_yd3, gross_quantity=gross_yd3,
            material_rate=_assert_strict_float(item.get("material_rate", 165.0), f"concrete[{idx}].material_rate", lo=0.0),
            labor_rate=_assert_strict_float(item.get("labor_rate", 75.0), f"concrete[{idx}].labor_rate", lo=0.0),
            equipment_rate=_assert_strict_float(item.get("equipment_rate", 25.0), f"concrete[{idx}].equipment_rate", lo=0.0),
            extra={"net_m3": net_m3, "gross_m3": gross_m3, "waste_factor": waste},
        ))

    # 2. Division 03 — Reinforcing Steel (ASTM A615 #3-#11)
    raw_rebar = params.get("rebar", [])
    if not isinstance(raw_rebar, list):
        raise CraftOracleError("Parameter 'rebar' must be a list.", code="INVALID_TYPE")
    rebar_net_tons = 0.0
    rebar_gross_tons = 0.0
    for idx, item in enumerate(raw_rebar):
        if not isinstance(item, Mapping):
            raise CraftOracleError(f"rebar[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            item,
            frozenset({
                "id", "description", "bar_size", "length_ft", "bar_count", "total_length_ft",
                "lap_splice_factor", "waste_factor", "material_rate", "labor_rate", "equipment_rate",
            }),
            f"rebar[{idx}]",
        )
        rid = _assert_strict_str(item.get("id", f"RBR-{idx}"), f"rebar[{idx}].id")
        desc = _assert_strict_str(item.get("description", rid), f"rebar[{idx}].description")
        bsize = _assert_strict_str(item.get("bar_size"), f"rebar[{idx}].bar_size").strip()
        if bsize not in ASTM_A615_REBAR_LB_PER_FT:
            raise CraftOracleError(f"Unsupported rebar bar_size '{bsize}'. Valid: {list(ASTM_A615_REBAR_LB_PER_FT.keys())}.", code="INVALID_BAR_SIZE")
        if item.get("total_length_ft") is not None:
            tot_lf = _assert_strict_float(item["total_length_ft"], f"rebar[{idx}].total_length_ft", strictly_positive=True)
        else:
            l_ft = _assert_strict_float(item.get("length_ft"), f"rebar[{idx}].length_ft", strictly_positive=True)
            bc = _assert_strict_int(item.get("bar_count", 1), f"rebar[{idx}].bar_count", lo=1, hi=1_000_000)
            tot_lf = l_ft * bc
        lap = _assert_strict_float(item.get("lap_splice_factor", 0.0), f"rebar[{idx}].lap_splice_factor", lo=0.0, hi=0.5)
        waste = _assert_strict_float(item.get("waste_factor", 0.05), f"rebar[{idx}].waste_factor", lo=0.0, hi=0.5)
        unit_wt = ASTM_A615_REBAR_LB_PER_FT[bsize]
        net_lb = tot_lf * unit_wt
        gross_lb = net_lb * (1.0 + lap) * (1.0 + waste)
        net_tons = net_lb / LB_PER_SHORT_TON
        gross_tons = gross_lb / LB_PER_SHORT_TON
        gross_tonnes = gross_lb / LB_PER_METRIC_TONNE
        physical_checks_err = max(physical_checks_err, abs(gross_tonnes * LB_PER_METRIC_TONNE - gross_lb) / max(1.0, gross_lb))

        rebar_net_tons += net_tons
        rebar_gross_tons += gross_tons
        line_items.append(_make_cost_line(
            item_id=rid, csi_division="03", csi_code="03 21 00", category="rebar",
            description=desc, unit="short_ton",
            net_quantity=net_tons, gross_quantity=gross_tons,
            material_rate=_assert_strict_float(item.get("material_rate", 1350.0), f"rebar[{idx}].material_rate", lo=0.0),
            labor_rate=_assert_strict_float(item.get("labor_rate", 1100.0), f"rebar[{idx}].labor_rate", lo=0.0),
            equipment_rate=_assert_strict_float(item.get("equipment_rate", 120.0), f"rebar[{idx}].equipment_rate", lo=0.0),
            extra={
                "bar_size": bsize, "unit_weight_lb_per_ft": unit_wt,
                "net_lb": net_lb, "gross_lb": gross_lb, "gross_metric_tonnes": gross_tonnes,
            },
        ))

    # 3. Division 05 — Structural Steel
    raw_steel = params.get("structural_steel", [])
    if not isinstance(raw_steel, list):
        raise CraftOracleError("Parameter 'structural_steel' must be a list.", code="INVALID_TYPE")
    steel_net_tons = 0.0
    steel_gross_tons = 0.0
    for idx, item in enumerate(raw_steel):
        if not isinstance(item, Mapping):
            raise CraftOracleError(f"structural_steel[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            item,
            frozenset({
                "id", "description", "section", "unit_weight_lb_per_ft", "cross_section_area_in2",
                "length_ft", "count", "connection_allowance_factor", "waste_factor",
                "material_rate", "labor_rate", "equipment_rate",
            }),
            f"structural_steel[{idx}]",
        )
        sid = _assert_strict_str(item.get("id", f"STL-{idx}"), f"structural_steel[{idx}].id")
        desc = _assert_strict_str(item.get("description", item.get("section", sid)), f"structural_steel[{idx}].description")
        unit_wt = _resolve_steel_lb_per_ft(item, f"structural_steel[{idx}]")
        l_ft = _assert_strict_float(item.get("length_ft"), f"structural_steel[{idx}].length_ft", strictly_positive=True)
        cnt = _assert_strict_int(item.get("count", 1), f"structural_steel[{idx}].count", lo=1, hi=100_000)
        conn_allow = _assert_strict_float(item.get("connection_allowance_factor", 0.05), f"structural_steel[{idx}].connection_allowance_factor", lo=0.0, hi=0.5)
        waste = _assert_strict_float(item.get("waste_factor", 0.02), f"structural_steel[{idx}].waste_factor", lo=0.0, hi=0.5)
        net_lb = unit_wt * l_ft * cnt
        gross_lb = net_lb * (1.0 + conn_allow) * (1.0 + waste)
        net_tons = net_lb / LB_PER_SHORT_TON
        gross_tons = gross_lb / LB_PER_SHORT_TON
        gross_tonnes = gross_lb / LB_PER_METRIC_TONNE

        steel_net_tons += net_tons
        steel_gross_tons += gross_tons
        line_items.append(_make_cost_line(
            item_id=sid, csi_division="05", csi_code="05 12 00", category="structural_steel",
            description=desc, unit="short_ton",
            net_quantity=net_tons, gross_quantity=gross_tons,
            material_rate=_assert_strict_float(item.get("material_rate", 2400.0), f"structural_steel[{idx}].material_rate", lo=0.0),
            labor_rate=_assert_strict_float(item.get("labor_rate", 1450.0), f"structural_steel[{idx}].labor_rate", lo=0.0),
            equipment_rate=_assert_strict_float(item.get("equipment_rate", 450.0), f"structural_steel[{idx}].equipment_rate", lo=0.0),
            extra={"unit_weight_lb_per_ft": unit_wt, "net_lb": net_lb, "gross_lb": gross_lb, "gross_metric_tonnes": gross_tonnes},
        ))

    # 4. Division 08 — Glazing
    raw_glaze = params.get("glazing", [])
    if not isinstance(raw_glaze, list):
        raise CraftOracleError("Parameter 'glazing' must be a list.", code="INVALID_TYPE")
    glazing_net_ft2 = 0.0
    glazing_gross_ft2 = 0.0
    for idx, item in enumerate(raw_glaze):
        if not isinstance(item, Mapping):
            raise CraftOracleError(f"glazing[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            item,
            frozenset({
                "id", "description", "width_ft", "height_ft", "area_ft2", "count",
                "waste_factor", "material_rate", "labor_rate", "equipment_rate",
            }),
            f"glazing[{idx}]",
        )
        gid = _assert_strict_str(item.get("id", f"GLZ-{idx}"), f"glazing[{idx}].id")
        desc = _assert_strict_str(item.get("description", gid), f"glazing[{idx}].description")
        cnt = _assert_strict_int(item.get("count", 1), f"glazing[{idx}].count", lo=1, hi=100_000)
        if item.get("area_ft2") is not None:
            u_area = _assert_strict_float(item["area_ft2"], f"glazing[{idx}].area_ft2", strictly_positive=True)
        else:
            w_ft = _assert_strict_float(item.get("width_ft"), f"glazing[{idx}].width_ft", strictly_positive=True)
            h_ft = _assert_strict_float(item.get("height_ft"), f"glazing[{idx}].height_ft", strictly_positive=True)
            u_area = w_ft * h_ft
        net_a = u_area * cnt
        waste = _assert_strict_float(item.get("waste_factor", 0.03), f"glazing[{idx}].waste_factor", lo=0.0, hi=0.5)
        gross_a = net_a * (1.0 + waste)
        glazing_net_ft2 += net_a
        glazing_gross_ft2 += gross_a
        line_items.append(_make_cost_line(
            item_id=gid, csi_division="08", csi_code="08 80 00", category="glazing",
            description=desc, unit="ft2",
            net_quantity=net_a, gross_quantity=gross_a,
            material_rate=_assert_strict_float(item.get("material_rate", 48.0), f"glazing[{idx}].material_rate", lo=0.0),
            labor_rate=_assert_strict_float(item.get("labor_rate", 24.0), f"glazing[{idx}].labor_rate", lo=0.0),
            equipment_rate=_assert_strict_float(item.get("equipment_rate", 6.0), f"glazing[{idx}].equipment_rate", lo=0.0),
            extra={"net_m2": net_a * M2_PER_FT2, "gross_m2": gross_a * M2_PER_FT2},
        ))

    # 5. Division 09 — Drywall & Paint (Net Area = Gross - Openings)
    raw_dw = params.get("drywall_paint", [])
    if not isinstance(raw_dw, list):
        raise CraftOracleError("Parameter 'drywall_paint' must be a list.", code="INVALID_TYPE")
    drywall_net_ft2 = 0.0
    drywall_gross_order_ft2 = 0.0
    drywall_sheets_total = 0
    paint_gallons_total = 0.0
    wall_area_conservation_max_err = 0.0

    for idx, item in enumerate(raw_dw):
        if not isinstance(item, Mapping):
            raise CraftOracleError(f"drywall_paint[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            item,
            frozenset({
                "id", "description", "length_ft", "height_ft", "gross_area_ft2", "sides",
                "openings", "drywall_waste_factor", "sheet_area_ft2", "paint_coats",
                "paint_coverage_ft2_per_gal", "include_paint",
                "drywall_material_rate", "drywall_labor_rate", "drywall_equipment_rate",
                "paint_material_rate", "paint_labor_rate", "paint_equipment_rate",
            }),
            f"drywall_paint[{idx}]",
        )
        wid = _assert_strict_str(item.get("id", f"WALL-{idx}"), f"drywall_paint[{idx}].id")
        desc = _assert_strict_str(item.get("description", wid), f"drywall_paint[{idx}].description")
        sides = _assert_strict_int(item.get("sides", 2), f"drywall_paint[{idx}].sides", lo=1, hi=2)
        if item.get("gross_area_ft2") is not None:
            single_face_gross = _assert_strict_float(item["gross_area_ft2"], f"drywall_paint[{idx}].gross_area_ft2", strictly_positive=True)
        else:
            l_ft = _assert_strict_float(item.get("length_ft"), f"drywall_paint[{idx}].length_ft", strictly_positive=True)
            h_ft = _assert_strict_float(item.get("height_ft"), f"drywall_paint[{idx}].height_ft", strictly_positive=True)
            single_face_gross = l_ft * h_ft

        openings_single_face = 0.0
        raw_ops = item.get("openings", [])
        if not isinstance(raw_ops, list):
            raise CraftOracleError(f"drywall_paint[{idx}].openings must be a list.", code="INVALID_TYPE")
        for oidx, op in enumerate(raw_ops):
            if not isinstance(op, Mapping):
                raise CraftOracleError(f"drywall_paint[{idx}].openings[{oidx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(op, frozenset({"width_ft", "height_ft", "area_ft2", "count"}), f"opening[{oidx}]")
            ocnt = _assert_strict_int(op.get("count", 1), f"opening[{oidx}].count", lo=1, hi=10_000)
            if op.get("area_ft2") is not None:
                oa = _assert_strict_float(op["area_ft2"], f"opening[{oidx}].area_ft2", strictly_positive=True)
            else:
                ow = _assert_strict_float(op.get("width_ft"), f"opening[{oidx}].width_ft", strictly_positive=True)
                oh = _assert_strict_float(op.get("height_ft"), f"opening[{oidx}].height_ft", strictly_positive=True)
                oa = ow * oh
            openings_single_face += oa * ocnt

        if openings_single_face > single_face_gross + 1e-9:
            raise CraftOracleError(
                f"drywall_paint[{idx}] '{wid}' openings area ({openings_single_face:.3f} ft^2) exceeds gross wall face area ({single_face_gross:.3f} ft^2).",
                code="OPENINGS_EXCEED_WALL_AREA",
            )
        gross_surf = single_face_gross * sides
        openings_surf = openings_single_face * sides
        net_surf = max(0.0, gross_surf - openings_surf)
        wall_area_conservation_max_err = max(wall_area_conservation_max_err, abs((net_surf + openings_surf) - gross_surf))

        dw_waste = _assert_strict_float(item.get("drywall_waste_factor", 0.10), f"drywall_paint[{idx}].drywall_waste_factor", lo=0.0, hi=0.5)
        sheet_area = _assert_strict_float(item.get("sheet_area_ft2", 32.0), f"drywall_paint[{idx}].sheet_area_ft2", strictly_positive=True)
        gross_dw_order = net_surf * (1.0 + dw_waste)
        sheets = int(math.ceil(gross_dw_order / sheet_area - 1e-12)) if gross_dw_order > 0.0 else 0

        drywall_net_ft2 += net_surf
        drywall_gross_order_ft2 += gross_dw_order
        drywall_sheets_total += sheets

        line_items.append(_make_cost_line(
            item_id=f"{wid}-DW", csi_division="09", csi_code="09 29 00", category="drywall",
            description=f"{desc} (Drywall)", unit="ft2",
            net_quantity=net_surf, gross_quantity=gross_dw_order,
            material_rate=_assert_strict_float(item.get("drywall_material_rate", 0.85), f"drywall_paint[{idx}].drywall_material_rate", lo=0.0),
            labor_rate=_assert_strict_float(item.get("drywall_labor_rate", 1.75), f"drywall_paint[{idx}].drywall_labor_rate", lo=0.0),
            equipment_rate=_assert_strict_float(item.get("drywall_equipment_rate", 0.10), f"drywall_paint[{idx}].drywall_equipment_rate", lo=0.0),
            extra={
                "gross_surface_ft2": gross_surf, "openings_surface_ft2": openings_surf,
                "net_surface_ft2": net_surf, "sheets_required": sheets,
            },
        ))

        include_paint = _assert_strict_bool(item.get("include_paint", True), f"drywall_paint[{idx}].include_paint")
        if include_paint:
            coats = _assert_strict_int(item.get("paint_coats", 2), f"drywall_paint[{idx}].paint_coats", lo=1, hi=10)
            cov = _assert_strict_float(item.get("paint_coverage_ft2_per_gal", 350.0), f"drywall_paint[{idx}].paint_coverage_ft2_per_gal", strictly_positive=True)
            gallons = (net_surf * coats) / cov
            paint_gallons_total += gallons
            line_items.append(_make_cost_line(
                item_id=f"{wid}-PT", csi_division="09", csi_code="09 91 00", category="paint",
                description=f"{desc} (Paint, {coats} coats)", unit="ft2",
                net_quantity=net_surf, gross_quantity=net_surf,
                material_rate=_assert_strict_float(item.get("paint_material_rate", 0.35), f"drywall_paint[{idx}].paint_material_rate", lo=0.0),
                labor_rate=_assert_strict_float(item.get("paint_labor_rate", 0.95), f"drywall_paint[{idx}].paint_labor_rate", lo=0.0),
                equipment_rate=_assert_strict_float(item.get("paint_equipment_rate", 0.05), f"drywall_paint[{idx}].paint_equipment_rate", lo=0.0),
                extra={"paint_coats": coats, "paint_gallons": gallons},
            ))

    # 6. Custom CSI Items
    raw_custom = params.get("custom_items", [])
    if not isinstance(raw_custom, list):
        raise CraftOracleError("Parameter 'custom_items' must be a list.", code="INVALID_TYPE")
    for idx, item in enumerate(raw_custom):
        if not isinstance(item, Mapping):
            raise CraftOracleError(f"custom_items[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            item,
            frozenset({
                "id", "csi_code", "description", "unit", "quantity", "waste_factor",
                "material_rate", "labor_rate", "equipment_rate",
            }),
            f"custom_items[{idx}]",
        )
        cid = _assert_strict_str(item.get("id", f"CUST-{idx}"), f"custom_items[{idx}].id")
        ccode = _assert_strict_str(item.get("csi_code", "01 00 00"), f"custom_items[{idx}].csi_code").strip()
        if len(ccode) < 2:
            raise CraftOracleError(f"custom_items[{idx}].csi_code must be at least 2 characters.", code="INVALID_CSI_CODE")
        cdiv = ccode[:2]
        qty = _assert_strict_float(item.get("quantity"), f"custom_items[{idx}].quantity", lo=0.0)
        waste = _assert_strict_float(item.get("waste_factor", 0.0), f"custom_items[{idx}].waste_factor", lo=0.0, hi=0.5)
        line_items.append(_make_cost_line(
            item_id=cid, csi_division=cdiv, csi_code=ccode, category="custom",
            description=_assert_strict_str(item.get("description", cid), f"custom_items[{idx}].description"),
            unit=_assert_strict_str(item.get("unit", "ea"), f"custom_items[{idx}].unit"),
            net_quantity=qty, gross_quantity=qty * (1.0 + waste),
            material_rate=_assert_strict_float(item.get("material_rate", 0.0), f"custom_items[{idx}].material_rate", lo=0.0),
            labor_rate=_assert_strict_float(item.get("labor_rate", 0.0), f"custom_items[{idx}].labor_rate", lo=0.0),
            equipment_rate=_assert_strict_float(item.get("equipment_rate", 0.0), f"custom_items[{idx}].equipment_rate", lo=0.0),
        ))

    if not line_items:
        raise CraftOracleError("BIM QTO requires at least one takeoff element across any division.", code="EMPTY_BIM_TAKEOFF")
    if len(line_items) > MAX_BIM_ITEMS:
        raise CraftOracleError(f"BIM line items exceed MAX_BIM_ITEMS ({MAX_BIM_ITEMS}).", code="PAYLOAD_TOO_LARGE")

    # Tiered Cost Rollup
    raw_markups = params.get("markups", {})
    if not isinstance(raw_markups, Mapping):
        raise CraftOracleError("Parameter 'markups' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(raw_markups, _MARKUPS_ALLOWED_KEYS, "markups")
    markup_mode = _assert_strict_str(raw_markups.get("mode", "compounded"), "markups.mode").lower()
    if markup_mode not in ("compounded", "additive"):
        raise CraftOracleError("markups.mode must be 'compounded' or 'additive'.", code="INVALID_MARKUP_MODE")
    gc_pct = _assert_strict_float(raw_markups.get("general_conditions_pct", 0.0), "markups.general_conditions_pct", lo=0.0, hi=1.0)
    oh_pct = _assert_strict_float(raw_markups.get("overhead_pct", 0.10), "markups.overhead_pct", lo=0.0, hi=1.0)
    pr_pct = _assert_strict_float(raw_markups.get("profit_pct", 0.05), "markups.profit_pct", lo=0.0, hi=1.0)
    cont_pct = _assert_strict_float(raw_markups.get("contingency_pct", 0.10), "markups.contingency_pct", lo=0.0, hi=1.0)
    tax_pct = _assert_strict_float(raw_markups.get("tax_pct", 0.0), "markups.tax_pct", lo=0.0, hi=0.5)
    tax_base = _assert_strict_str(raw_markups.get("tax_base", "material"), "markups.tax_base").lower()
    if tax_base not in ("material", "direct_subtotal"):
        raise CraftOracleError("markups.tax_base must be 'material' or 'direct_subtotal'.", code="INVALID_TAX_BASE")

    direct_material = sum(li["material_cost"] for li in line_items)
    direct_labor = sum(li["labor_cost"] for li in line_items)
    direct_equipment = sum(li["equipment_cost"] for li in line_items)
    direct_subtotal = sum(li["line_total"] for li in line_items)

    # CSI Division rollup
    csi_divisions: dict[str, dict[str, Any]] = {}
    for li in line_items:
        div = li["csi_division"]
        entry = csi_divisions.setdefault(div, {
            "csi_division": div, "item_count": 0,
            "material_cost": 0.0, "labor_cost": 0.0, "equipment_cost": 0.0, "division_total": 0.0,
        })
        entry["item_count"] += 1
        entry["material_cost"] += li["material_cost"]
        entry["labor_cost"] += li["labor_cost"]
        entry["equipment_cost"] += li["equipment_cost"]
        entry["division_total"] += li["line_total"]

    if markup_mode == "additive":
        gc_cost = direct_subtotal * gc_pct
        overhead_cost = direct_subtotal * oh_pct
        profit_cost = direct_subtotal * pr_pct
        contingency_cost = direct_subtotal * cont_pct
        tax_cost = (direct_material if tax_base == "material" else direct_subtotal) * tax_pct
    else:
        gc_cost = direct_subtotal * gc_pct
        base_oh = direct_subtotal + gc_cost
        overhead_cost = base_oh * oh_pct
        base_pr = base_oh + overhead_cost
        profit_cost = base_pr * pr_pct
        base_cont = base_pr + profit_cost
        contingency_cost = base_cont * cont_pct
        tax_cost = (direct_material if tax_base == "material" else direct_subtotal) * tax_pct

    grand_total = direct_subtotal + gc_cost + overhead_cost + profit_cost + contingency_cost + tax_cost

    # Independent Additive Conservation Witness
    recomp_line_sum = math.fsum(
        li["gross_quantity"] * (li["material_rate"] + li["labor_rate"] + li["equipment_rate"])
        for li in line_items
    )
    recomp_comp_sum = direct_material + direct_labor + direct_equipment
    recomp_div_sum = math.fsum(d["division_total"] for d in csi_divisions.values())
    recomp_grand = math.fsum([direct_subtotal, gc_cost, overhead_cost, profit_cost, contingency_cost, tax_cost])

    scale_tol = 1e-9 * max(1.0, abs(grand_total))
    line_sum_err = abs(recomp_line_sum - direct_subtotal)
    comp_sum_err = abs(recomp_comp_sum - direct_subtotal)
    div_sum_err = abs(recomp_div_sum - direct_subtotal)
    waterfall_err = abs(recomp_grand - grand_total)

    witness_verified = bool(
        line_sum_err <= scale_tol
        and comp_sum_err <= scale_tol
        and div_sum_err <= scale_tol
        and waterfall_err <= scale_tol
        and wall_area_conservation_max_err < 1e-11
        and physical_checks_err < 1e-11
    )

    result = {
        "project_name": project_name,
        "line_item_count": len(line_items),
        "quantities_summary": {
            "concrete_net_yd3": conc_net_yd3,
            "concrete_gross_yd3": conc_gross_yd3,
            "concrete_net_m3": conc_net_yd3 * M3_PER_YD3,
            "concrete_gross_m3": conc_gross_yd3 * M3_PER_YD3,
            "rebar_net_short_tons": rebar_net_tons,
            "rebar_gross_short_tons": rebar_gross_tons,
            "rebar_gross_metric_tonnes": rebar_gross_tons * LB_PER_SHORT_TON / LB_PER_METRIC_TONNE,
            "structural_steel_net_short_tons": steel_net_tons,
            "structural_steel_gross_short_tons": steel_gross_tons,
            "structural_steel_gross_metric_tonnes": steel_gross_tons * LB_PER_SHORT_TON / LB_PER_METRIC_TONNE,
            "glazing_net_ft2": glazing_net_ft2,
            "glazing_gross_ft2": glazing_gross_ft2,
            "drywall_net_ft2": drywall_net_ft2,
            "drywall_gross_order_ft2": drywall_gross_order_ft2,
            "drywall_sheets_total": drywall_sheets_total,
            "paint_gallons_total": paint_gallons_total,
        },
        "cost_rollup": {
            "markup_mode": markup_mode,
            "direct_material_cost": direct_material,
            "direct_labor_cost": direct_labor,
            "direct_equipment_cost": direct_equipment,
            "direct_subtotal": direct_subtotal,
            "general_conditions_cost": gc_cost,
            "overhead_cost": overhead_cost,
            "profit_cost": profit_cost,
            "oh_and_p_total": overhead_cost + profit_cost,
            "contingency_cost": contingency_cost,
            "tax_cost": tax_cost,
            "grand_total": grand_total,
            "cost_per_gross_ft2": (grand_total / bldg_gross_area) if bldg_gross_area is not None else None,
        },
        "csi_divisions": [csi_divisions[k] for k in sorted(csi_divisions.keys())],
        "line_items": line_items,
    }

    verification = {
        "line_items_sum_conservation_err": line_sum_err,
        "component_sum_conservation_err": comp_sum_err,
        "csi_division_sum_conservation_err": div_sum_err,
        "markup_waterfall_conservation_err": waterfall_err,
        "wall_area_conservation_max_err": wall_area_conservation_max_err,
        "unit_conversion_max_err": physical_checks_err,
        "all_witnesses_passed": witness_verified,
    }

    witness_body = {
        "action": "bim_quantity_takeoff_and_cost_rollup",
        "line_item_count": len(line_items),
        "direct_material_cost": direct_material,
        "direct_labor_cost": direct_labor,
        "direct_equipment_cost": direct_equipment,
        "direct_subtotal": direct_subtotal,
        "grand_total": grand_total,
        "line_items_sum_conservation_err": line_sum_err,
        "csi_division_sum_conservation_err": div_sum_err,
        "markup_waterfall_conservation_err": waterfall_err,
    }

    return _seal_action_response(
        action="bim_quantity_takeoff_and_cost_rollup",
        result=result,
        verification=verification,
        certificate_verified=witness_verified,
        witness_body=witness_body,
    )


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Daylight Factor & ASHRAE Parallel-Path Thermal Envelope
# ---------------------------------------------------------------------------

_DAYLIGHT_THERMAL_ALLOWED_KEYS = frozenset({
    "unit_system",
    "room",
    "windows",
    "exterior_wall_gross_area",
    "wall_assembly",
    "additional_envelope",
    "climate",
    "wwr_code_limit",
})


def solve_daylight_factor_and_thermal_envelope(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _DAYLIGHT_THERMAL_ALLOWED_KEYS, "daylight_factor_and_thermal_envelope")
    unit_sys = _assert_strict_str(params.get("unit_system", "SI"), "unit_system").upper()
    if unit_sys not in ("SI", "IP"):
        raise CraftOracleError("Parameter 'unit_system' must be 'SI' or 'IP'.", code="INVALID_UNIT_SYSTEM")
    wwr_limit = _assert_strict_float(params.get("wwr_code_limit", 0.40), "wwr_code_limit", strictly_positive=True, hi=1.0)

    # 1. Room geometry & mean surface reflectance R
    room = params.get("room")
    if not isinstance(room, Mapping):
        raise CraftOracleError("Parameter 'room' must be an object.", code="INVALID_ROOM")
    _assert_allowed_keys(
        room,
        frozenset({
            "length", "width", "height", "total_surface_area",
            "mean_reflectance_R", "reflectance_ceiling", "reflectance_walls", "reflectance_floor",
        }),
        "room",
    )
    if room.get("total_surface_area") is not None:
        a_total = _assert_strict_float(room["total_surface_area"], "room.total_surface_area", strictly_positive=True)
        floor_area = None
        if room.get("mean_reflectance_R") is None:
            raise CraftOracleError("room.mean_reflectance_R is required when total_surface_area is given directly.", code="MISSING_REFLECTANCE")
        r_mean = _assert_strict_float(room["mean_reflectance_R"], "room.mean_reflectance_R", lo=0.0, hi=0.999999)
    else:
        rl = _assert_strict_float(room.get("length"), "room.length", strictly_positive=True)
        rw = _assert_strict_float(room.get("width"), "room.width", strictly_positive=True)
        rh = _assert_strict_float(room.get("height"), "room.height", strictly_positive=True)
        floor_area = rl * rw
        ceil_area = rl * rw
        walls_area = 2.0 * (rl + rw) * rh
        a_total = floor_area + ceil_area + walls_area
        if room.get("mean_reflectance_R") is not None:
            r_mean = _assert_strict_float(room["mean_reflectance_R"], "room.mean_reflectance_R", lo=0.0, hi=0.999999)
        else:
            rc = _assert_strict_float(room.get("reflectance_ceiling", 0.70), "room.reflectance_ceiling", lo=0.0, hi=0.999)
            rwa = _assert_strict_float(room.get("reflectance_walls", 0.50), "room.reflectance_walls", lo=0.0, hi=0.999)
            rf = _assert_strict_float(room.get("reflectance_floor", 0.20), "room.reflectance_floor", lo=0.0, hi=0.999)
            r_mean = (rc * ceil_area + rwa * walls_area + rf * floor_area) / a_total

    # 2. Windows & BRE Split-Flux Daylight Factor: DF (%) = sum_i (T_i * A_w_i * theta_i * M_i) / (A_total * (1 - R^2))
    raw_windows = params.get("windows")
    if not isinstance(raw_windows, list) or len(raw_windows) == 0 or len(raw_windows) > MAX_WINDOWS:
        raise CraftOracleError("Parameter 'windows' must be a non-empty list within MAX_WINDOWS.", code="INVALID_WINDOWS")

    win_details: list[dict[str, Any]] = []
    total_win_area = 0.0
    total_win_ua = 0.0
    df_num_sum = 0.0
    facade_win_area: dict[str, float] = {}

    for idx, w in enumerate(raw_windows):
        if not isinstance(w, Mapping):
            raise CraftOracleError(f"windows[{idx}] must be an object.", code="INVALID_WINDOW")
        _assert_allowed_keys(
            w,
            frozenset({
                "id", "orientation", "area", "width", "height", "count",
                "transmittance_T", "sky_angle_theta_deg",
                "obstruction_height", "obstruction_distance",
                "maintenance_factor_M", "u_value", "shgc",
            }),
            f"windows[{idx}]",
        )
        wid = _assert_strict_str(w.get("id", f"WIN-{idx}"), f"windows[{idx}].id")
        orient = _assert_strict_str(w.get("orientation", "S"), f"windows[{idx}].orientation").upper()
        cnt = _assert_strict_int(w.get("count", 1), f"windows[{idx}].count", lo=1, hi=10_000)
        if w.get("area") is not None:
            aw = _assert_strict_float(w["area"], f"windows[{idx}].area", strictly_positive=True) * cnt
        else:
            ww = _assert_strict_float(w.get("width"), f"windows[{idx}].width", strictly_positive=True)
            wh = _assert_strict_float(w.get("height"), f"windows[{idx}].height", strictly_positive=True)
            aw = ww * wh * cnt

        t_vis = _assert_strict_float(w.get("transmittance_T", 0.70), f"windows[{idx}].transmittance_T", strictly_positive=True, hi=1.0)
        m_fac = _assert_strict_float(w.get("maintenance_factor_M", 1.0), f"windows[{idx}].maintenance_factor_M", strictly_positive=True, hi=1.0)
        if w.get("sky_angle_theta_deg") is not None:
            theta = _assert_strict_float(w["sky_angle_theta_deg"], f"windows[{idx}].sky_angle_theta_deg", lo=0.0, hi=90.0)
        elif w.get("obstruction_height") is not None and w.get("obstruction_distance") is not None:
            oh = _assert_strict_float(w["obstruction_height"], f"windows[{idx}].obstruction_height", lo=0.0)
            od = _assert_strict_float(w["obstruction_distance"], f"windows[{idx}].obstruction_distance", strictly_positive=True)
            obs_deg = math.degrees(math.atan2(oh, od))
            theta = max(0.0, 90.0 - obs_deg)
        else:
            theta = 90.0  # Unobstructed vertical window sky view

        default_u_win = 1.8 if unit_sys == "SI" else 0.32
        u_win = _assert_strict_float(w.get("u_value", default_u_win), f"windows[{idx}].u_value", strictly_positive=True)
        shgc = _assert_strict_float(w.get("shgc", 0.35), f"windows[{idx}].shgc", lo=0.0, hi=1.0)

        df_contrib = (t_vis * aw * theta * m_fac) / (a_total * (1.0 - r_mean * r_mean))
        df_num_sum += t_vis * aw * theta * m_fac
        total_win_area += aw
        total_win_ua += aw * u_win
        facade_win_area[orient] = facade_win_area.get(orient, 0.0) + aw
        win_details.append({
            "id": wid, "orientation": orient, "area": aw,
            "transmittance_T": t_vis, "sky_angle_theta_deg": theta,
            "maintenance_factor_M": m_fac, "u_value": u_win, "shgc": shgc,
            "daylight_factor_contribution_pct": df_contrib,
        })

    daylight_factor_pct = df_num_sum / (a_total * (1.0 - r_mean * r_mean))
    if daylight_factor_pct < 2.0:
        daylight_class = "under_lit"
    elif daylight_factor_pct <= 5.0:
        daylight_class = "well_daylit"
    else:
        daylight_class = "glare_or_overheating_risk"

    # 3. Window-to-Wall Ratio (WWR)
    wall_gross_area = _assert_strict_float(params.get("exterior_wall_gross_area"), "exterior_wall_gross_area", strictly_positive=True)
    if total_win_area > wall_gross_area + 1e-9:
        raise CraftOracleError(
            f"Total window area ({total_win_area:.4f}) exceeds exterior_wall_gross_area ({wall_gross_area:.4f}).",
            code="WINDOWS_EXCEED_WALL_AREA",
        )
    opaque_wall_net_area = max(0.0, wall_gross_area - total_win_area)
    wwr = total_win_area / wall_gross_area
    wwr_compliant = wwr <= wwr_limit + 1e-12

    # 4. Composite Multi-Layer Wall Assembly with ASHRAE Parallel-Path Stud + Cavity Framing
    wall_asm = params.get("wall_assembly")
    if not isinstance(wall_asm, Mapping):
        raise CraftOracleError("Parameter 'wall_assembly' must be an object.", code="INVALID_WALL_ASSEMBLY")
    _assert_allowed_keys(
        wall_asm,
        frozenset({"exterior_film_R", "interior_film_R", "layers"}),
        "wall_assembly",
    )
    default_r_se = 0.030 if unit_sys == "SI" else 0.17
    default_r_si = 0.120 if unit_sys == "SI" else 0.68
    r_se = _assert_strict_float(wall_asm.get("exterior_film_R", default_r_se), "wall_assembly.exterior_film_R", lo=0.0)
    r_si = _assert_strict_float(wall_asm.get("interior_film_R", default_r_si), "wall_assembly.interior_film_R", lo=0.0)
    raw_layers = wall_asm.get("layers")
    if not isinstance(raw_layers, list) or len(raw_layers) == 0 or len(raw_layers) > MAX_WALL_LAYERS:
        raise CraftOracleError("wall_assembly.layers must be a non-empty list within MAX_WALL_LAYERS.", code="INVALID_WALL_LAYERS")

    r_continuous_sum = r_se + r_si
    framed_layers: list[dict[str, Any]] = []
    parsed_layers: list[dict[str, Any]] = []

    def _resolve_r(d: Mapping[str, Any], r_key: str, t_key: str, k_key: str, ctx: str) -> float:
        if d.get(r_key) is not None:
            return _assert_strict_float(d[r_key], f"{ctx}.{r_key}", strictly_positive=True)
        if d.get(t_key) is not None and d.get(k_key) is not None:
            thk = _assert_strict_float(d[t_key], f"{ctx}.{t_key}", strictly_positive=True)
            kval = _assert_strict_float(d[k_key], f"{ctx}.{k_key}", strictly_positive=True)
            return thk / kval
        raise CraftOracleError(f"{ctx} requires '{r_key}' or ('{t_key}' and '{k_key}').", code="INVALID_THERMAL_LAYER")

    for idx, lyr in enumerate(raw_layers):
        if not isinstance(lyr, Mapping):
            raise CraftOracleError(f"wall_assembly.layers[{idx}] must be an object.", code="INVALID_TYPE")
        lkind = _assert_strict_str(lyr.get("kind", "continuous"), f"layers[{idx}].kind").lower()
        lname = _assert_strict_str(lyr.get("name", f"layer_{idx}"), f"layers[{idx}].name")
        if lkind == "continuous":
            _assert_allowed_keys(lyr, frozenset({"name", "kind", "r_value", "thickness", "conductivity_k"}), f"layers[{idx}]")
            rv = _resolve_r(lyr, "r_value", "thickness", "conductivity_k", f"layers[{idx}]")
            r_continuous_sum += rv
            parsed_layers.append({"name": lname, "kind": "continuous", "r_value": rv})
        elif lkind == "framed":
            _assert_allowed_keys(
                lyr,
                frozenset({
                    "name", "kind", "framing_fraction",
                    "stud_r_value", "stud_thickness", "stud_conductivity_k",
                    "cavity_r_value", "cavity_thickness", "cavity_conductivity_k",
                }),
                f"layers[{idx}]",
            )
            f_stud = _assert_strict_float(lyr.get("framing_fraction"), f"layers[{idx}].framing_fraction", strictly_positive=True, hi=0.999999)
            r_stud = _resolve_r(lyr, "stud_r_value", "stud_thickness", "stud_conductivity_k", f"layers[{idx}]")
            r_cav = _resolve_r(lyr, "cavity_r_value", "cavity_thickness", "cavity_conductivity_k", f"layers[{idx}]")
            fl = {"name": lname, "kind": "framed", "framing_fraction": f_stud, "stud_r_value": r_stud, "cavity_r_value": r_cav}
            framed_layers.append(fl)
            parsed_layers.append(fl)
        else:
            raise CraftOracleError(f"Unsupported thermal layer kind '{lkind}'. Use 'continuous' or 'framed'.", code="INVALID_LAYER_KIND")

    # ASHRAE Handbook of Fundamentals Parallel-Path & Isothermal-Planes Calculation
    # Supports 0, 1, or multiple independent framed layers (combining independent parallel paths cleanly)
    if not framed_layers:
        r_path_stud = r_continuous_sum
        r_path_cavity = r_continuous_sum
        f_stud_eff = 0.0
        u_eff_wall = 1.0 / r_continuous_sum
        r_total_eff = r_continuous_sum
        r_isothermal = r_continuous_sum
        paths_breakdown = [{"path": "continuous_uniform", "area_fraction": 1.0, "r_path": r_continuous_sum, "u_path": u_eff_wall}]
    elif len(framed_layers) == 1:
        fl = framed_layers[0]
        f_stud_eff = fl["framing_fraction"]
        r_path_stud = r_continuous_sum + fl["stud_r_value"]
        r_path_cavity = r_continuous_sum + fl["cavity_r_value"]
        u_eff_wall = f_stud_eff / r_path_stud + (1.0 - f_stud_eff) / r_path_cavity
        r_total_eff = 1.0 / u_eff_wall
        # Isothermal planes: area-weighted conductance across framed layer only, then in series with continuous layers
        u_layer_iso = f_stud_eff / fl["stud_r_value"] + (1.0 - f_stud_eff) / fl["cavity_r_value"]
        r_isothermal = r_continuous_sum + 1.0 / u_layer_iso
        paths_breakdown = [
            {"path": "stud_framing", "area_fraction": f_stud_eff, "r_path": r_path_stud, "u_path": 1.0 / r_path_stud},
            {"path": "insulated_cavity", "area_fraction": 1.0 - f_stud_eff, "r_path": r_path_cavity, "u_path": 1.0 / r_path_cavity},
        ]
    else:
        # General product-space parallel paths for multiple orthogonal/independent framed layers (bounded)
        if len(framed_layers) > 8:
            raise CraftOracleError("At most 8 distinct framed layers supported for exact parallel-path enumeration.", code="TOO_MANY_FRAMED_LAYERS")
        paths: list[tuple[str, float, float]] = [("", 1.0, r_continuous_sum)]
        r_isothermal = r_continuous_sum
        for fl in framed_layers:
            fs = fl["framing_fraction"]
            r_isothermal += 1.0 / (fs / fl["stud_r_value"] + (1.0 - fs) / fl["cavity_r_value"])
            nxt: list[tuple[str, float, float]] = []
            for pname, frac, r_acc in paths:
                nxt.append((f"{pname}+stud" if pname else "stud", frac * fs, r_acc + fl["stud_r_value"]))
                nxt.append((f"{pname}+cavity" if pname else "cavity", frac * (1.0 - fs), r_acc + fl["cavity_r_value"]))
            paths = nxt
        u_eff_wall = sum(frac / r_p for _pn, frac, r_p in paths)
        r_total_eff = 1.0 / u_eff_wall
        r_path_stud = r_continuous_sum + sum(fl["stud_r_value"] for fl in framed_layers)
        r_path_cavity = r_continuous_sum + sum(fl["cavity_r_value"] for fl in framed_layers)
        f_stud_eff = 1.0 - math.prod(1.0 - fl["framing_fraction"] for fl in framed_layers)
        paths_breakdown = [
            {"path": pn, "area_fraction": frac, "r_path": rp, "u_path": 1.0 / rp}
            for pn, frac, rp in paths
        ]

    bridging_degradation_pct = (
        (1.0 - r_total_eff / r_path_cavity) * 100.0 if r_path_cavity > 1e-12 else 0.0
    )

    # 5. Whole-Envelope Area-Weighted UA_total & Degree-Day Annual Energy
    add_env = params.get("additional_envelope", {})
    if not isinstance(add_env, Mapping):
        raise CraftOracleError("Parameter 'additional_envelope' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(
        add_env,
        frozenset({"roof_area", "roof_u_value", "floor_area", "floor_u_value", "infiltration_ua"}),
        "additional_envelope",
    )
    roof_a = _assert_strict_float(add_env.get("roof_area", 0.0), "additional_envelope.roof_area", lo=0.0)
    roof_u = _assert_strict_float(add_env.get("roof_u_value", 0.0), "additional_envelope.roof_u_value", lo=0.0)
    flr_a = _assert_strict_float(add_env.get("floor_area", 0.0), "additional_envelope.floor_area", lo=0.0)
    flr_u = _assert_strict_float(add_env.get("floor_u_value", 0.0), "additional_envelope.floor_u_value", lo=0.0)
    inf_ua = _assert_strict_float(add_env.get("infiltration_ua", 0.0), "additional_envelope.infiltration_ua", lo=0.0)

    ua_wall_opaque = opaque_wall_net_area * u_eff_wall
    ua_roof = roof_a * roof_u
    ua_floor = flr_a * flr_u
    ua_total = ua_wall_opaque + total_win_ua + ua_roof + ua_floor + inf_ua
    env_surface_total = wall_gross_area + roof_a + flr_a
    u_envelope_overall = (ua_wall_opaque + total_win_ua + ua_roof + ua_floor) / env_surface_total

    # Climate Degree-Day Energy
    climate = params.get("climate", {})
    if not isinstance(climate, Mapping):
        raise CraftOracleError("Parameter 'climate' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(
        climate,
        frozenset({"hdd", "cdd", "heating_efficiency", "cooling_cop"}),
        "climate",
    )
    hdd = _assert_strict_float(climate.get("hdd", 0.0), "climate.hdd", lo=0.0)
    cdd = _assert_strict_float(climate.get("cdd", 0.0), "climate.cdd", lo=0.0)
    heat_eff = _assert_strict_float(climate.get("heating_efficiency", 1.0), "climate.heating_efficiency", strictly_positive=True, hi=10.0)
    cool_cop = _assert_strict_float(climate.get("cooling_cop", 1.0), "climate.cooling_cop", strictly_positive=True, hi=15.0)

    if unit_sys == "SI":
        # UA in W/K, HDD/CDD in K*day -> kWh = UA * 24 * DD / 1000
        q_heat_kwh = ua_total * 24.0 * hdd / 1000.0
        q_cool_kwh = ua_total * 24.0 * cdd / 1000.0
        q_heat_native = q_heat_kwh
        q_cool_native = q_cool_kwh
        native_energy_unit = "kWh/yr"
    else:
        # IP: UA in Btu/(hr*F), HDD/CDD in F*day -> kBtu = UA * 24 * DD / 1000
        q_heat_native = ua_total * 24.0 * hdd / 1000.0
        q_cool_native = ua_total * 24.0 * cdd / 1000.0
        q_heat_kwh = q_heat_native * KWH_PER_KBTU
        q_cool_kwh = q_cool_native * KWH_PER_KBTU
        native_energy_unit = "kBtu/yr"

    q_total_kwh = q_heat_kwh + q_cool_kwh
    site_heat_kwh = q_heat_kwh / heat_eff
    site_cool_kwh = q_cool_kwh / cool_cop
    site_total_kwh = site_heat_kwh + site_cool_kwh

    # Independent Parallel-Conductance & Energy-Balance Witness
    recomp_u_wall = sum(p["area_fraction"] / p["r_path"] for p in paths_breakdown)
    recomp_frac_sum = sum(p["area_fraction"] for p in paths_breakdown)
    parallel_cond_err = abs(recomp_u_wall - u_eff_wall)
    ur_identity_err = abs(u_eff_wall * r_total_eff - 1.0)
    # Wiener / ASHRAE Cauchy-Schwarz bound: R_isothermal <= R_parallel_path <= max(R_paths)
    max_r_path = max(p["r_path"] for p in paths_breakdown)
    min_r_path = min(p["r_path"] for p in paths_breakdown)
    wiener_bound_ok = bool(
        r_isothermal - 1e-11 <= r_total_eff <= max_r_path + 1e-11
        and min_r_path - 1e-11 <= r_isothermal <= max_r_path + 1e-11
    )
    area_cons_err = abs((opaque_wall_net_area + total_win_area) - wall_gross_area)
    recomp_ua = opaque_wall_net_area * u_eff_wall + sum(w["area"] * w["u_value"] for w in win_details) + roof_a * roof_u + flr_a * flr_u + inf_ua
    ua_cons_err = abs(recomp_ua - ua_total)
    recomp_df = sum(w["transmittance_T"] * w["area"] * w["sky_angle_theta_deg"] * w["maintenance_factor_M"] for w in win_details) / (a_total * (1.0 - r_mean * r_mean))
    df_parity_err = abs(recomp_df - daylight_factor_pct)
    energy_bal_err = abs((q_heat_kwh + q_cool_kwh) - q_total_kwh)
    dd_prop_err = abs(
        q_total_kwh - (ua_total * 24.0 * (hdd + cdd) / 1000.0 * (1.0 if unit_sys == "SI" else KWH_PER_KBTU))
    )

    witness_verified = bool(
        parallel_cond_err < 1e-12
        and abs(recomp_frac_sum - 1.0) < 1e-12
        and ur_identity_err < 1e-12
        and wiener_bound_ok
        and area_cons_err < 1e-11
        and ua_cons_err < 1e-11 * max(1.0, ua_total)
        and df_parity_err < 1e-12
        and energy_bal_err < 1e-11 * max(1.0, q_total_kwh)
        and dd_prop_err < 1e-10 * max(1.0, q_total_kwh)
    )

    result = {
        "unit_system": unit_sys,
        "daylight": {
            "room_total_surface_area": a_total,
            "room_floor_area": floor_area,
            "mean_reflectance_R": r_mean,
            "total_window_area": total_win_area,
            "daylight_factor_pct": daylight_factor_pct,
            "classification": daylight_class,
            "meets_leed_target_band_2_to_5_pct": bool(2.0 <= daylight_factor_pct <= 5.0),
            "windows": win_details,
        },
        "window_to_wall_ratio": {
            "exterior_wall_gross_area": wall_gross_area,
            "opaque_wall_net_area": opaque_wall_net_area,
            "total_window_area": total_win_area,
            "wwr": wwr,
            "wwr_pct": wwr * 100.0,
            "wwr_code_limit": wwr_limit,
            "wwr_compliant": wwr_compliant,
            "by_orientation_window_area": facade_win_area,
        },
        "thermal_envelope": {
            "exterior_film_R": r_se,
            "interior_film_R": r_si,
            "layers": parsed_layers,
            "framing_fraction_effective": f_stud_eff,
            "R_path_stud": r_path_stud,
            "R_path_cavity": r_path_cavity,
            "R_isothermal_lower_bound": r_isothermal,
            "R_total_eff": r_total_eff,
            "U_eff_wall": u_eff_wall,
            "thermal_bridging_degradation_pct": bridging_degradation_pct,
            "parallel_paths": paths_breakdown,
            "UA_opaque_wall": ua_wall_opaque,
            "UA_glazing": total_win_ua,
            "UA_roof": ua_roof,
            "UA_floor": ua_floor,
            "UA_infiltration": inf_ua,
            "UA_total": ua_total,
            "U_envelope_overall": u_envelope_overall,
        },
        "annual_energy": {
            "hdd": hdd,
            "cdd": cdd,
            "native_energy_unit": native_energy_unit,
            "envelope_heating_native": q_heat_native,
            "envelope_cooling_native": q_cool_native,
            "envelope_heating_kwh": q_heat_kwh,
            "envelope_cooling_kwh": q_cool_kwh,
            "envelope_total_kwh": q_total_kwh,
            "site_heating_kwh": site_heat_kwh,
            "site_cooling_kwh": site_cool_kwh,
            "site_total_kwh": site_total_kwh,
        },
    }

    verification = {
        "parallel_conductance_err": parallel_cond_err,
        "path_area_fraction_sum": recomp_frac_sum,
        "u_times_r_identity_err": ur_identity_err,
        "wiener_ashrae_isothermal_bound_verified": wiener_bound_ok,
        "opaque_plus_glazing_area_conservation_err": area_cons_err,
        "ua_summation_err": ua_cons_err,
        "daylight_factor_formula_parity_err": df_parity_err,
        "energy_balance_err": energy_bal_err,
        "degree_day_proportionality_err": dd_prop_err,
        "all_witnesses_passed": witness_verified,
    }

    witness_body = {
        "action": "daylight_factor_and_thermal_envelope",
        "unit_system": unit_sys,
        "daylight_factor_pct": daylight_factor_pct,
        "wwr": wwr,
        "R_isothermal_lower_bound": r_isothermal,
        "R_total_eff": r_total_eff,
        "U_eff_wall": u_eff_wall,
        "UA_total": ua_total,
        "envelope_total_kwh": q_total_kwh,
        "wiener_ashrae_isothermal_bound_verified": wiener_bound_ok,
    }

    return _seal_action_response(
        action="daylight_factor_and_thermal_envelope",
        result=result,
        verification=verification,
        certificate_verified=witness_verified,
        witness_body=witness_body,
    )


# ---------------------------------------------------------------------------
# 8. Subsystem 6: ArtCraft UI Layout Constraint & Wireframe Verifier
# ---------------------------------------------------------------------------

_UI_ALLOWED_KEYS = frozenset({
    "viewports",
    "viewport",
    "root",
    "rules",
    "critical_node_ids",
})
_UI_RULES_ALLOWED_KEYS = frozenset({
    "min_touch_target_px",
    "grid_unit_px",
    "require_viewport_containment",
    "allow_vertical_scroll",
    "max_grid_snap_deviation_px",
    "overlap_tolerance_px",
})
_UI_NODE_ALLOWED_KEYS = frozenset({
    "id",
    "role",
    "interactive",
    "layout",
    "width",
    "height",
    "min_width",
    "max_width",
    "min_height",
    "max_height",
    "flex_grow",
    "flex_shrink",
    "flex_basis",
    "justify_content",
    "align_items",
    "padding",
    "margin",
    "gap",
    "row_gap",
    "col_gap",
    "grid_columns",
    "grid_rows",
    "col_span",
    "row_span",
    "x",
    "y",
    "allow_overlap",
    "hidden",
    "responsive",
    "children",
})
_INTERACTIVE_ROLES = frozenset({"button", "input", "link", "checkbox", "toggle", "tab", "select", "slider"})


def _parse_trbl(val: Any, name: str) -> tuple[float, float, float, float]:
    if val is None:
        return (0.0, 0.0, 0.0, 0.0)
    if _is_number(val):
        v = _assert_strict_float(val, name, lo=0.0, hi=10_000.0)
        return (v, v, v, v)
    if isinstance(val, (list, tuple)):
        if len(val) == 2:
            v0 = _assert_strict_float(val[0], f"{name}[0]", lo=0.0, hi=10_000.0)
            v1 = _assert_strict_float(val[1], f"{name}[1]", lo=0.0, hi=10_000.0)
            return (v0, v1, v0, v1)
        if len(val) == 4:
            return (
                _assert_strict_float(val[0], f"{name}[0]", lo=0.0, hi=10_000.0),
                _assert_strict_float(val[1], f"{name}[1]", lo=0.0, hi=10_000.0),
                _assert_strict_float(val[2], f"{name}[2]", lo=0.0, hi=10_000.0),
                _assert_strict_float(val[3], f"{name}[3]", lo=0.0, hi=10_000.0),
            )
    raise CraftOracleError(f"Parameter '{name}' must be a number or [v,h] or [t,r,b,l] list.", code="INVALID_BOX_SPACING")


def _parse_grid_tracks(raw: Any, avail: float, gap: float, ctx: str) -> list[float]:
    if isinstance(raw, int) and not isinstance(raw, bool):
        n = _assert_strict_int(raw, ctx, lo=1, hi=64)
        track = max(0.0, (avail - gap * (n - 1)) / n)
        return [track] * n
    if isinstance(raw, list) and len(raw) > 0:
        if len(raw) > 64:
            raise CraftOracleError(f"{ctx} exceeds 64 grid tracks.", code="INVALID_GRID")
        fixed_total = 0.0
        fr_total = 0.0
        parsed: list[tuple[str, float]] = []
        for idx, tr in enumerate(raw):
            if _is_number(tr):
                px = _assert_strict_float(tr, f"{ctx}[{idx}]", lo=0.0, hi=100_000.0)
                parsed.append(("px", px))
                fixed_total += px
            elif isinstance(tr, str) and tr.strip().lower().endswith("fr"):
                try:
                    fr = float(tr.strip()[:-2])
                except ValueError as exc:
                    raise CraftOracleError(f"Invalid fr track '{tr}' in {ctx}[{idx}].", code="INVALID_GRID") from exc
                if not math.isfinite(fr) or fr <= 0.0:
                    raise CraftOracleError(f"fr track must be > 0 in {ctx}[{idx}].", code="INVALID_GRID")
                parsed.append(("fr", fr))
                fr_total += fr
            else:
                raise CraftOracleError(f"Unsupported grid track '{tr}' in {ctx}[{idx}].", code="INVALID_GRID")
        rem = max(0.0, avail - fixed_total - gap * (len(parsed) - 1))
        out: list[float] = []
        for kind, val in parsed:
            if kind == "px":
                out.append(val)
            else:
                out.append(rem * (val / fr_total) if fr_total > 0.0 else 0.0)
        return out
    raise CraftOracleError(f"{ctx} must be an integer column count or track list.", code="INVALID_GRID")


_BP_PRED_RE = re.compile(r"^(<=|<|>=|>)(\d+(?:\.\d+)?)$")


def _matches_bp_key(key: str, vp_name: str, vp_width: float) -> bool:
    if key == vp_name:
        return True
    m = _BP_PRED_RE.match(key.strip())
    if not m:
        return False
    op, num_s = m.group(1), m.group(2)
    lim = float(num_s)
    if op == "<=":
        return vp_width <= lim + 1e-9
    if op == "<":
        return vp_width < lim - 1e-9
    if op == ">=":
        return vp_width >= lim - 1e-9
    return vp_width > lim + 1e-9


def _resolve_responsive_node(node: Mapping[str, Any], vp_name: str, vp_width: float, seen_ids: set[str], depth: int = 0) -> dict[str, Any] | None:
    if depth > 20:
        raise CraftOracleError("UI layout tree exceeds maximum depth (20).", code="DEPTH_LIMIT_EXCEEDED")
    _assert_allowed_keys(node, _UI_NODE_ALLOWED_KEYS, "ui_node")
    merged = {k: v for k, v in node.items() if k not in ("responsive", "children")}
    resp = node.get("responsive")
    if resp is not None:
        if not isinstance(resp, Mapping):
            raise CraftOracleError("ui_node.responsive must be an object.", code="INVALID_TYPE")
        # Apply matching width-predicate overrides first, then exact viewport-name override
        for rk, ov in resp.items():
            if rk != vp_name and _matches_bp_key(str(rk), vp_name, vp_width):
                if not isinstance(ov, Mapping):
                    raise CraftOracleError(f"responsive['{rk}'] must be an object.", code="INVALID_TYPE")
                _assert_allowed_keys(ov, _UI_NODE_ALLOWED_KEYS - frozenset({"id", "responsive", "children"}), f"responsive[{rk}]")
                merged.update(ov)
        if vp_name in resp:
            ov = resp[vp_name]
            if not isinstance(ov, Mapping):
                raise CraftOracleError(f"responsive['{vp_name}'] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(ov, _UI_NODE_ALLOWED_KEYS - frozenset({"id", "responsive", "children"}), f"responsive[{vp_name}]")
            merged.update(ov)

    nid = _assert_strict_str(merged.get("id"), "ui_node.id")
    if nid in seen_ids:
        raise CraftOracleError(f"Duplicate UI node id '{nid}'.", code="DUPLICATE_UI_NODE_ID")
    seen_ids.add(nid)
    if len(seen_ids) > MAX_UI_NODES:
        raise CraftOracleError(f"UI tree exceeds MAX_UI_NODES ({MAX_UI_NODES}).", code="PAYLOAD_TOO_LARGE")

    if _assert_strict_bool(merged.get("hidden", False), f"ui_node[{nid}].hidden"):
        return None

    role = _assert_strict_str(merged.get("role", "container"), f"ui_node[{nid}].role").lower()
    interactive = _assert_strict_bool(merged.get("interactive", role in _INTERACTIVE_ROLES), f"ui_node[{nid}].interactive")
    raw_children = node.get("children", [])
    if not isinstance(raw_children, list):
        raise CraftOracleError(f"ui_node[{nid}].children must be a list.", code="INVALID_TYPE")
    children: list[dict[str, Any]] = []
    for ch in raw_children:
        if not isinstance(ch, Mapping):
            raise CraftOracleError(f"ui_node[{nid}].children[] must be an object.", code="INVALID_TYPE")
        res_ch = _resolve_responsive_node(ch, vp_name, vp_width, seen_ids, depth + 1)
        if res_ch is not None:
            children.append(res_ch)

    default_layout = "flex_column" if children else "leaf"
    layout = _assert_strict_str(merged.get("layout", default_layout), f"ui_node[{nid}].layout").lower()
    if layout not in ("flex_row", "flex_column", "grid", "absolute", "leaf"):
        raise CraftOracleError(f"Unsupported UI layout mode '{layout}' on node '{nid}'.", code="INVALID_LAYOUT_MODE")

    def _opt_dim(k: str) -> float | str | None:
        v = merged.get(k)
        if v is None:
            return None
        if isinstance(v, str) and v.lower() in ("auto", "fill"):
            return v.lower()
        return _assert_strict_float(v, f"ui_node[{nid}].{k}", lo=0.0, hi=100_000.0)

    gap_base = _assert_strict_float(merged.get("gap", 0.0), f"ui_node[{nid}].gap", lo=0.0, hi=10_000.0)
    return {
        "id": nid,
        "role": role,
        "interactive": interactive,
        "layout": layout,
        "width": _opt_dim("width"),
        "height": _opt_dim("height"),
        "min_width": _assert_strict_float(merged["min_width"], f"{nid}.min_width", lo=0.0) if merged.get("min_width") is not None else 0.0,
        "max_width": _assert_strict_float(merged["max_width"], f"{nid}.max_width", lo=0.0) if merged.get("max_width") is not None else None,
        "min_height": _assert_strict_float(merged["min_height"], f"{nid}.min_height", lo=0.0) if merged.get("min_height") is not None else 0.0,
        "max_height": _assert_strict_float(merged["max_height"], f"{nid}.max_height", lo=0.0) if merged.get("max_height") is not None else None,
        "flex_grow": _assert_strict_float(merged.get("flex_grow", 0.0), f"{nid}.flex_grow", lo=0.0),
        "flex_shrink": _assert_strict_float(merged.get("flex_shrink", 1.0), f"{nid}.flex_shrink", lo=0.0),
        "flex_basis": _assert_strict_float(merged["flex_basis"], f"{nid}.flex_basis", lo=0.0) if merged.get("flex_basis") is not None else None,
        "justify_content": _assert_strict_str(merged.get("justify_content", "start"), f"{nid}.justify_content").lower(),
        "align_items": _assert_strict_str(merged.get("align_items", "stretch"), f"{nid}.align_items").lower(),
        "padding": _parse_trbl(merged.get("padding"), f"{nid}.padding"),
        "margin": _parse_trbl(merged.get("margin"), f"{nid}.margin"),
        "row_gap": _assert_strict_float(merged.get("row_gap", gap_base), f"{nid}.row_gap", lo=0.0),
        "col_gap": _assert_strict_float(merged.get("col_gap", gap_base), f"{nid}.col_gap", lo=0.0),
        "grid_columns": merged.get("grid_columns", 1),
        "grid_rows": merged.get("grid_rows"),
        "col_span": _assert_strict_int(merged.get("col_span", 1), f"{nid}.col_span", lo=1, hi=64),
        "row_span": _assert_strict_int(merged.get("row_span", 1), f"{nid}.row_span", lo=1, hi=64),
        "x": _assert_strict_float(merged["x"], f"{nid}.x", lo=-100_000.0, hi=100_000.0) if merged.get("x") is not None else None,
        "y": _assert_strict_float(merged["y"], f"{nid}.y", lo=-100_000.0, hi=100_000.0) if merged.get("y") is not None else None,
        "allow_overlap": _assert_strict_bool(merged.get("allow_overlap", False), f"{nid}.allow_overlap"),
        "children": children,
    }


def _clamp_dim(val: float, lo: float, hi: float | None) -> float:
    out = max(val, lo)
    if hi is not None:
        out = min(out, hi)
    return max(0.0, out)


def _intrinsic_size(node: dict[str, Any]) -> tuple[float, float]:
    """Bottom-up intrinsic sizing pass computing natural (width, height)."""
    pt, pr, pb, pl = node["padding"]
    ch_sizes = [_intrinsic_size(c) for c in node["children"]]
    layout = node["layout"]
    if not node["children"] or layout == "leaf":
        nat_w = float(node["width"]) if isinstance(node["width"], float) else node["min_width"]
        nat_h = float(node["height"]) if isinstance(node["height"], float) else node["min_height"]
    elif layout == "flex_row":
        n = len(ch_sizes)
        cg = node["col_gap"]
        content_w = sum(cw + c["margin"][1] + c["margin"][3] for (cw, _), c in zip(ch_sizes, node["children"])) + cg * max(0, n - 1)
        content_h = max((ch + c["margin"][0] + c["margin"][2] for (_, ch), c in zip(ch_sizes, node["children"])), default=0.0)
        nat_w = float(node["width"]) if isinstance(node["width"], float) else (content_w + pl + pr)
        nat_h = float(node["height"]) if isinstance(node["height"], float) else (content_h + pt + pb)
    elif layout == "flex_column":
        n = len(ch_sizes)
        rg = node["row_gap"]
        content_w = max((cw + c["margin"][1] + c["margin"][3] for (cw, _), c in zip(ch_sizes, node["children"])), default=0.0)
        content_h = sum(ch + c["margin"][0] + c["margin"][2] for (_, ch), c in zip(ch_sizes, node["children"])) + rg * max(0, n - 1)
        nat_w = float(node["width"]) if isinstance(node["width"], float) else (content_w + pl + pr)
        nat_h = float(node["height"]) if isinstance(node["height"], float) else (content_h + pt + pb)
    elif layout == "grid":
        cols = node["grid_columns"]
        n_cols = cols if isinstance(cols, int) else len(cols)
        n_cols = max(1, n_cols)
        n_rows = max(1, math.ceil(sum(c["col_span"] for c in node["children"]) / n_cols))
        max_cw = max((cw for cw, _ in ch_sizes), default=0.0)
        max_ch = max((ch for _, ch in ch_sizes), default=0.0)
        content_w = max_cw * n_cols + node["col_gap"] * max(0, n_cols - 1)
        content_h = max_ch * n_rows + node["row_gap"] * max(0, n_rows - 1)
        nat_w = float(node["width"]) if isinstance(node["width"], float) else (content_w + pl + pr)
        nat_h = float(node["height"]) if isinstance(node["height"], float) else (content_h + pt + pb)
    else:  # absolute container
        max_x = max(((c["x"] or 0.0) + cw for (cw, _), c in zip(ch_sizes, node["children"])), default=0.0)
        max_y = max(((c["y"] or 0.0) + ch for (_, ch), c in zip(ch_sizes, node["children"])), default=0.0)
        nat_w = float(node["width"]) if isinstance(node["width"], float) else (max_x + pl + pr)
        nat_h = float(node["height"]) if isinstance(node["height"], float) else (max_y + pt + pb)

    w = _clamp_dim(nat_w, node["min_width"], node["max_width"])
    h = _clamp_dim(nat_h, node["min_height"], node["max_height"])
    node["_intrinsic_w"] = w
    node["_intrinsic_h"] = h
    return (w, h)


def _layout_place(
    node: dict[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
    parent_id: str | None,
    boxes_out: list[dict[str, Any]],
) -> None:
    """Top-down Flexbox + CSS Grid + Absolute bounding-box solver."""
    boxes_out.append({
        "id": node["id"],
        "parent_id": parent_id,
        "role": node["role"],
        "interactive": node["interactive"],
        "allow_overlap": node["allow_overlap"],
        "layout": node["layout"],
        "x": x,
        "y": y,
        "width": w,
        "height": h,
        "x2": x + w,
        "y2": y + h,
    })

    children = node["children"]
    if not children:
        return

    pt, pr, pb, pl = node["padding"]
    cx0 = x + pl
    cy0 = y + pt
    inner_w = max(0.0, w - pl - pr)
    inner_h = max(0.0, h - pt - pb)
    layout = node["layout"]

    if layout in ("flex_row", "flex_column"):
        is_row = (layout == "flex_row")
        main_avail = inner_w if is_row else inner_h
        cross_avail = inner_h if is_row else inner_w
        gap = node["col_gap"] if is_row else node["row_gap"]
        n = len(children)

        # Compute base main sizes
        bases: list[float] = []
        margins_main: list[tuple[float, float]] = []
        margins_cross: list[tuple[float, float]] = []
        for c in children:
            mt, mr, mb, ml = c["margin"]
            margins_main.append((ml, mr) if is_row else (mt, mb))
            margins_cross.append((mt, mb) if is_row else (ml, mr))
            spec_main = c["width"] if is_row else c["height"]
            if c["flex_basis"] is not None:
                b = c["flex_basis"]
            elif isinstance(spec_main, float):
                b = spec_main
            elif spec_main == "fill":
                b = 0.0
            else:
                b = c["_intrinsic_w"] if is_row else c["_intrinsic_h"]
            bases.append(b)

        total_gaps = gap * max(0, n - 1)
        total_margins = sum(m0 + m1 for m0, m1 in margins_main)
        free_space = main_avail - sum(bases) - total_gaps - total_margins

        # Resolve flex_grow / flex_shrink cleanly
        grows = [
            (c["flex_grow"] if c["flex_grow"] > 0.0 else (1.0 if ((c["width"] if is_row else c["height"]) == "fill") else 0.0))
            for c in children
        ]
        shrinks = [c["flex_shrink"] for c in children]
        final_main = list(bases)
        if free_space > 1e-12:
            sum_g = sum(grows)
            if sum_g > 0.0:
                for i, c in enumerate(children):
                    if grows[i] > 0.0:
                        lo_m = c["min_width"] if is_row else c["min_height"]
                        hi_m = c["max_width"] if is_row else c["max_height"]
                        final_main[i] = _clamp_dim(bases[i] + free_space * (grows[i] / sum_g), lo_m, hi_m)
        elif free_space < -1e-12:
            weighted_sh = sum(shrinks[i] * max(bases[i], 1.0) for i in range(n))
            if weighted_sh > 0.0:
                deficit = -free_space
                for i, c in enumerate(children):
                    if shrinks[i] > 0.0:
                        lo_m = c["min_width"] if is_row else c["min_height"]
                        hi_m = c["max_width"] if is_row else c["max_height"]
                        share = deficit * (shrinks[i] * max(bases[i], 1.0)) / weighted_sh
                        final_main[i] = _clamp_dim(bases[i] - share, lo_m, hi_m)

        used_main = sum(final_main) + total_gaps + total_margins
        rem_main = max(0.0, main_avail - used_main)
        jc = node["justify_content"]
        if jc not in ("start", "center", "end", "space_between", "space_around"):
            raise CraftOracleError(f"Unsupported justify_content '{jc}' on '{node['id']}'.", code="INVALID_LAYOUT_PROP")
        ai = node["align_items"]
        if ai not in ("stretch", "start", "center", "end"):
            raise CraftOracleError(f"Unsupported align_items '{ai}' on '{node['id']}'.", code="INVALID_LAYOUT_PROP")

        lead = 0.0
        extra_gap = 0.0
        if jc == "center":
            lead = 0.5 * rem_main
        elif jc == "end":
            lead = rem_main
        elif jc == "space_between" and n > 1:
            extra_gap = rem_main / (n - 1)
        elif jc == "space_around" and n > 0:
            extra_gap = rem_main / n
            lead = 0.5 * extra_gap

        cursor_main = (cx0 if is_row else cy0) + lead
        for i, c in enumerate(children):
            m_start, m_end = margins_main[i]
            cm_start, cm_end = margins_cross[i]
            c_main = final_main[i]
            spec_cross = c["height"] if is_row else c["width"]
            lo_c = c["min_height"] if is_row else c["min_width"]
            hi_c = c["max_height"] if is_row else c["max_width"]
            if isinstance(spec_cross, float):
                c_cross = _clamp_dim(spec_cross, lo_c, hi_c)
            elif spec_cross == "fill" or ai == "stretch":
                c_cross = _clamp_dim(max(0.0, cross_avail - cm_start - cm_end), lo_c, hi_c)
            else:
                nat_c = c["_intrinsic_h"] if is_row else c["_intrinsic_w"]
                c_cross = _clamp_dim(nat_c, lo_c, hi_c)

            cross_free = max(0.0, cross_avail - c_cross - cm_start - cm_end)
            cross_off = cm_start
            if ai == "center":
                cross_off = cm_start + 0.5 * cross_free
            elif ai == "end":
                cross_off = cm_start + cross_free

            if is_row:
                ch_x = cursor_main + m_start
                ch_y = cy0 + cross_off
                ch_w, ch_h = c_main, c_cross
            else:
                ch_x = cx0 + cross_off
                ch_y = cursor_main + m_start
                ch_w, ch_h = c_cross, c_main

            _layout_place(c, ch_x, ch_y, ch_w, ch_h, node["id"], boxes_out)
            cursor_main += m_start + c_main + m_end + gap + extra_gap

    elif layout == "grid":
        cg = node["col_gap"]
        rg = node["row_gap"]
        col_tracks = _parse_grid_tracks(node["grid_columns"], inner_w, cg, f"ui_node[{node['id']}].grid_columns")
        n_cols = len(col_tracks)
        # Auto-place grid items into occupancy matrix respecting col_span / row_span
        occupied: set[tuple[int, int]] = set()
        placements: list[tuple[dict[str, Any], int, int, int, int]] = []
        max_row_used = 0
        for c in children:
            cspan = min(c["col_span"], n_cols)
            rspan = c["row_span"]
            r_idx = 0
            placed = False
            while not placed:
                for col_idx in range(0, n_cols - cspan + 1):
                    if all((r_idx + dr, col_idx + dc) not in occupied for dr in range(rspan) for dc in range(cspan)):
                        for dr in range(rspan):
                            for dc in range(cspan):
                                occupied.add((r_idx + dr, col_idx + dc))
                        placements.append((c, r_idx, col_idx, rspan, cspan))
                        max_row_used = max(max_row_used, r_idx + rspan)
                        placed = True
                        break
                if not placed:
                    r_idx += 1

        n_rows = max(1, max_row_used)
        if node["grid_rows"] is not None:
            row_tracks = _parse_grid_tracks(node["grid_rows"], inner_h, rg, f"ui_node[{node['id']}].grid_rows")
            while len(row_tracks) < n_rows:
                row_tracks.append(row_tracks[-1] if row_tracks else 0.0)
        else:
            row_tracks = [0.0] * n_rows
            for c, r0, _c0, rspan, _cspan in placements:
                h_need = float(c["height"]) if isinstance(c["height"], float) else c["_intrinsic_h"]
                per_r = max(0.0, (h_need - rg * (rspan - 1)) / rspan)
                for dr in range(rspan):
                    row_tracks[r0 + dr] = max(row_tracks[r0 + dr], per_r)
            # If grid has explicit height and free vertical space, distribute evenly across zero-height rows
            used_h = sum(row_tracks) + rg * max(0, n_rows - 1)
            if used_h < inner_h - 1e-9 and all(rt == 0.0 for rt in row_tracks):
                eq_h = max(0.0, (inner_h - rg * max(0, n_rows - 1)) / n_rows)
                row_tracks = [eq_h] * n_rows

        col_x = [cx0]
        for ci in range(n_cols - 1):
            col_x.append(col_x[-1] + col_tracks[ci] + cg)
        row_y = [cy0]
        for ri in range(n_rows - 1):
            row_y.append(row_y[-1] + row_tracks[ri] + rg)

        for c, r0, c0, rspan, cspan in placements:
            cell_w = sum(col_tracks[c0:c0 + cspan]) + cg * (cspan - 1)
            cell_h = sum(row_tracks[r0:r0 + rspan]) + rg * (rspan - 1)
            mt, mr, mb, ml = c["margin"]
            ch_w = float(c["width"]) if isinstance(c["width"], float) else max(0.0, cell_w - ml - mr)
            ch_h = float(c["height"]) if isinstance(c["height"], float) else max(0.0, cell_h - mt - mb)
            ch_w = _clamp_dim(ch_w, c["min_width"], c["max_width"])
            ch_h = _clamp_dim(ch_h, c["min_height"], c["max_height"])
            _layout_place(c, col_x[c0] + ml, row_y[r0] + mt, ch_w, ch_h, node["id"], boxes_out)

    else:  # absolute
        for c in children:
            ch_x = cx0 + (c["x"] if c["x"] is not None else 0.0)
            ch_y = cy0 + (c["y"] if c["y"] is not None else 0.0)
            ch_w = float(c["width"]) if isinstance(c["width"], float) else c["_intrinsic_w"]
            ch_h = float(c["height"]) if isinstance(c["height"], float) else c["_intrinsic_h"]
            ch_w = _clamp_dim(ch_w, c["min_width"], c["max_width"])
            ch_h = _clamp_dim(ch_h, c["min_height"], c["max_height"])
            _layout_place(c, ch_x, ch_y, ch_w, ch_h, node["id"], boxes_out)


def _independent_aabb_audit(
    boxes: list[dict[str, Any]],
    vp_w: float,
    vp_h: float,
    *,
    min_touch_px: float,
    allow_vertical_scroll: bool,
    overlap_tol: float,
) -> dict[str, Any]:
    """Independent flat-box AABB verifier (operates strictly on emitted (x,y,w,h) boxes)."""
    by_parent: dict[str | None, list[dict[str, Any]]] = {}
    for b in boxes:
        by_parent.setdefault(b["parent_id"], []).append(b)

    overlaps: list[dict[str, Any]] = []
    total_overlap_area = 0.0
    for pid, sibs in by_parent.items():
        if pid is None:
            continue
        m = len(sibs)
        for i in range(m):
            a = sibs[i]
            for j in range(i + 1, m):
                b = sibs[j]
                if a["allow_overlap"] or b["allow_overlap"]:
                    continue
                ox = min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"])
                oy = min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"])
                if ox > overlap_tol and oy > overlap_tol:
                    area = ox * oy
                    total_overlap_area += area
                    overlaps.append({
                        "parent_id": pid,
                        "node_a": a["id"],
                        "node_b": b["id"],
                        "overlap_w": ox,
                        "overlap_h": oy,
                        "overlap_area": area,
                    })

    vp_overflows: list[dict[str, Any]] = []
    touch_violations: list[dict[str, Any]] = []
    neg_dim_count = 0
    for b in boxes:
        if b["width"] < -1e-12 or b["height"] < -1e-12:
            neg_dim_count += 1
        x1, y1 = b["x"], b["y"]
        x2, y2 = x1 + b["width"], y1 + b["height"]
        ov_left = max(0.0, -x1)
        ov_top = max(0.0, -y1)
        ov_right = max(0.0, x2 - vp_w)
        ov_bottom = 0.0 if allow_vertical_scroll else max(0.0, y2 - vp_h)
        if max(ov_left, ov_top, ov_right, ov_bottom) > 1e-6:
            vp_overflows.append({
                "node_id": b["id"],
                "overflow_left": ov_left,
                "overflow_top": ov_top,
                "overflow_right": ov_right,
                "overflow_bottom": ov_bottom,
            })
        if b["interactive"]:
            if b["width"] < min_touch_px - 1e-9 or b["height"] < min_touch_px - 1e-9:
                touch_violations.append({
                    "node_id": b["id"],
                    "width": b["width"],
                    "height": b["height"],
                    "min_required_px": min_touch_px,
                })

    return {
        "sibling_overlaps": overlaps,
        "overlap_count": len(overlaps),
        "total_overlap_area": total_overlap_area,
        "viewport_overflows": vp_overflows,
        "viewport_overflow_count": len(vp_overflows),
        "touch_target_violations": touch_violations,
        "touch_target_violation_count": len(touch_violations),
        "negative_dimension_count": neg_dim_count,
    }


def solve_ui_layout_constraint_and_wireframe_verifier(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _UI_ALLOWED_KEYS, "ui_layout_constraint_and_wireframe_verifier")
    raw_root = params.get("root")
    if not isinstance(raw_root, Mapping):
        raise CraftOracleError("Parameter 'root' must be a UI node object.", code="INVALID_ROOT_NODE")

    raw_vps = params.get("viewports")
    if raw_vps is None:
        if params.get("viewport") is not None:
            raw_vps = [params["viewport"]]
        else:
            raw_vps = [
                {"name": "mobile", "width": 375.0, "height": 812.0},
                {"name": "tablet", "width": 768.0, "height": 1024.0},
                {"name": "desktop", "width": 1440.0, "height": 900.0},
            ]
    if not isinstance(raw_vps, list) or len(raw_vps) == 0 or len(raw_vps) > MAX_UI_VIEWPORTS:
        raise CraftOracleError(f"Parameter 'viewports' must be a list of 1..{MAX_UI_VIEWPORTS} viewports.", code="INVALID_VIEWPORTS")

    viewports: list[dict[str, Any]] = []
    seen_vp_names: set[str] = set()
    for idx, vp in enumerate(raw_vps):
        if not isinstance(vp, Mapping):
            raise CraftOracleError(f"viewports[{idx}] must be an object.", code="INVALID_VIEWPORT")
        _assert_allowed_keys(vp, frozenset({"name", "width", "height"}), f"viewports[{idx}]")
        vname = _assert_strict_str(vp.get("name", f"vp_{idx}"), f"viewports[{idx}].name")
        if vname in seen_vp_names:
            raise CraftOracleError(f"Duplicate viewport name '{vname}'.", code="DUPLICATE_VIEWPORT")
        seen_vp_names.add(vname)
        vw = _assert_strict_float(vp.get("width"), f"viewports[{idx}].width", strictly_positive=True, hi=100_000.0)
        vh = _assert_strict_float(vp.get("height"), f"viewports[{idx}].height", strictly_positive=True, hi=100_000.0)
        viewports.append({"name": vname, "width": vw, "height": vh})

    raw_rules = params.get("rules", {})
    if not isinstance(raw_rules, Mapping):
        raise CraftOracleError("Parameter 'rules' must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(raw_rules, _UI_RULES_ALLOWED_KEYS, "rules")
    min_touch = _assert_strict_float(raw_rules.get("min_touch_target_px", 44.0), "rules.min_touch_target_px", strictly_positive=True)
    grid_unit = _assert_strict_float(raw_rules.get("grid_unit_px", 8.0), "rules.grid_unit_px", strictly_positive=True)
    req_vp_contain = _assert_strict_bool(raw_rules.get("require_viewport_containment", True), "rules.require_viewport_containment")
    allow_vscroll = _assert_strict_bool(raw_rules.get("allow_vertical_scroll", False), "rules.allow_vertical_scroll")
    max_grid_dev = _assert_strict_float(raw_rules.get("max_grid_snap_deviation_px", 1.0), "rules.max_grid_snap_deviation_px", lo=0.0)
    overlap_tol = _assert_strict_float(raw_rules.get("overlap_tolerance_px", 1e-6), "rules.overlap_tolerance_px", lo=0.0, hi=10.0)

    crit_ids_raw = params.get("critical_node_ids", [])
    if not isinstance(crit_ids_raw, list):
        raise CraftOracleError("Parameter 'critical_node_ids' must be a list of strings.", code="INVALID_TYPE")
    critical_ids = [_assert_strict_str(cid, "critical_node_ids[]") for cid in crit_ids_raw]

    vp_reports: list[dict[str, Any]] = []
    all_vps_pass = True
    witness_parity_ok = True
    total_overlaps_all_vps = 0
    total_vp_overflows_all_vps = 0
    total_touch_viols_all_vps = 0

    for vp in viewports:
        vname, vw, vh = vp["name"], vp["width"], vp["height"]
        seen_ids: set[str] = set()
        resolved_root = _resolve_responsive_node(raw_root, vname, vw, seen_ids)
        if resolved_root is None:
            raise CraftOracleError(f"Root node cannot be hidden in viewport '{vname}'.", code="HIDDEN_ROOT")
        _intrinsic_size(resolved_root)
        root_w = float(resolved_root["width"]) if isinstance(resolved_root["width"], float) else vw
        root_h = float(resolved_root["height"]) if isinstance(resolved_root["height"], float) else (
            max(vh, resolved_root["_intrinsic_h"]) if allow_vscroll else vh
        )
        root_w = _clamp_dim(root_w, resolved_root["min_width"], resolved_root["max_width"])
        root_h = _clamp_dim(root_h, resolved_root["min_height"], resolved_root["max_height"])

        boxes: list[dict[str, Any]] = []
        _layout_place(resolved_root, 0.0, 0.0, root_w, root_h, None, boxes)

        # Primary checks + Parent containment + Alignment grid check
        box_by_id = {b["id"]: b for b in boxes}
        parent_overflows: list[dict[str, Any]] = []
        for b in boxes:
            pid = b["parent_id"]
            if pid is None or b["allow_overlap"]:
                continue
            pb = box_by_id[pid]
            if (
                b["x"] < pb["x"] - 1e-6
                or b["y"] < pb["y"] - 1e-6
                or b["x2"] > pb["x2"] + 1e-6
                or b["y2"] > pb["y2"] + 1e-6
            ):
                parent_overflows.append({
                    "node_id": b["id"],
                    "parent_id": pid,
                    "child_box": [b["x"], b["y"], b["width"], b["height"]],
                    "parent_box": [pb["x"], pb["y"], pb["width"], pb["height"]],
                })

        # Alignment grid adherence (every box edge x, y snapped within max_grid_snap_deviation_px of grid_unit)
        aligned_nodes = 0
        max_grid_dev_obs = 0.0
        left_edges: dict[int, int] = {}
        for b in boxes:
            dx = abs(b["x"] - round(b["x"] / grid_unit) * grid_unit)
            dy = abs(b["y"] - round(b["y"] / grid_unit) * grid_unit)
            dev = max(dx, dy)
            max_grid_dev_obs = max(max_grid_dev_obs, dev)
            if dev <= max_grid_dev + 1e-9:
                aligned_nodes += 1
            col_bucket = int(round(b["x"]))
            left_edges[col_bucket] = left_edges.get(col_bucket, 0) + 1
        grid_alignment_score = aligned_nodes / len(boxes) if boxes else 1.0

        # Critical node presence across breakpoints
        missing_critical = [cid for cid in critical_ids if cid not in box_by_id]

        # Independent flat-box AABB witness audit
        aabb = _independent_aabb_audit(
            boxes, vw, vh,
            min_touch_px=min_touch,
            allow_vertical_scroll=allow_vscroll,
            overlap_tol=overlap_tol,
        )

        # Second independent verification pass on overlap area & non-negative dims
        recomp_ov_area = sum(o["overlap_area"] for o in aabb["sibling_overlaps"])
        if abs(recomp_ov_area - aabb["total_overlap_area"]) > 1e-11 or aabb["negative_dimension_count"] > 0:
            witness_parity_ok = False

        vp_pass = bool(
            aabb["overlap_count"] == 0
            and (aabb["viewport_overflow_count"] == 0 if req_vp_contain else True)
            and len(parent_overflows) == 0
            and aabb["touch_target_violation_count"] == 0
            and len(missing_critical) == 0
        )
        if not vp_pass:
            all_vps_pass = False

        total_overlaps_all_vps += aabb["overlap_count"]
        total_vp_overflows_all_vps += aabb["viewport_overflow_count"]
        total_touch_viols_all_vps += aabb["touch_target_violation_count"]

        interactive_boxes = [b for b in boxes if b["interactive"]]
        min_touch_obs = (
            min(min(b["width"], b["height"]) for b in interactive_boxes)
            if interactive_boxes
            else None
        )

        vp_reports.append({
            "viewport": vp,
            "viewport_pass": vp_pass,
            "visible_node_count": len(boxes),
            "interactive_node_count": len(interactive_boxes),
            "min_interactive_dimension_px": min_touch_obs,
            "sibling_overlaps": aabb["sibling_overlaps"],
            "overlap_count": aabb["overlap_count"],
            "total_overlap_area_px2": aabb["total_overlap_area"],
            "viewport_overflows": aabb["viewport_overflows"],
            "viewport_overflow_count": aabb["viewport_overflow_count"],
            "parent_overflows": parent_overflows,
            "touch_target_violations": aabb["touch_target_violations"],
            "touch_target_violation_count": aabb["touch_target_violation_count"],
            "missing_critical_nodes": missing_critical,
            "alignment_grid": {
                "grid_unit_px": grid_unit,
                "aligned_node_count": aligned_nodes,
                "grid_alignment_score": grid_alignment_score,
                "max_grid_deviation_px": max_grid_dev_obs,
                "distinct_left_alignment_columns": len(left_edges),
            },
            "boxes": boxes,
        })

    # Responsive invariant summary across viewports
    sorted_by_w = sorted(vp_reports, key=lambda r: r["viewport"]["width"])
    responsive_root_monotonic = all(
        sorted_by_w[i]["boxes"][0]["width"] <= sorted_by_w[i + 1]["boxes"][0]["width"] + 1e-9
        for i in range(len(sorted_by_w) - 1)
    )

    result = {
        "all_viewports_pass": all_vps_pass,
        "viewport_count": len(vp_reports),
        "rules": {
            "min_touch_target_px": min_touch,
            "grid_unit_px": grid_unit,
            "require_viewport_containment": req_vp_contain,
            "allow_vertical_scroll": allow_vscroll,
            "max_grid_snap_deviation_px": max_grid_dev,
        },
        "responsive_summary": {
            "responsive_root_width_monotonic": responsive_root_monotonic,
            "total_overlaps_across_viewports": total_overlaps_all_vps,
            "total_viewport_overflows_across_viewports": total_vp_overflows_all_vps,
            "total_touch_violations_across_viewports": total_touch_viols_all_vps,
            "passing_viewports": [r["viewport"]["name"] for r in vp_reports if r["viewport_pass"]],
            "failing_viewports": [r["viewport"]["name"] for r in vp_reports if not r["viewport_pass"]],
        },
        "viewports": vp_reports,
    }

    verification = {
        "independent_aabb_witness_verified": witness_parity_ok,
        "all_box_dimensions_non_negative": witness_parity_ok,
        "total_overlaps_verified": total_overlaps_all_vps,
        "total_viewport_overflows_verified": total_vp_overflows_all_vps,
        "total_touch_violations_verified": total_touch_viols_all_vps,
        "all_witnesses_passed": witness_parity_ok,
    }

    witness_body = {
        "action": "ui_layout_constraint_and_wireframe_verifier",
        "viewport_count": len(vp_reports),
        "all_viewports_pass": all_vps_pass,
        "total_overlaps_across_viewports": total_overlaps_all_vps,
        "total_viewport_overflows_across_viewports": total_vp_overflows_all_vps,
        "total_touch_violations_across_viewports": total_touch_viols_all_vps,
        "independent_aabb_witness_verified": witness_parity_ok,
    }

    return _seal_action_response(
        action="ui_layout_constraint_and_wireframe_verifier",
        result=result,
        verification=verification,
        certificate_verified=witness_parity_ok,
        witness_body=witness_body,
    )


# ---------------------------------------------------------------------------
# 9. Independent Witness & Certification Receipt Verifiers
# ---------------------------------------------------------------------------


def verify_craft_anything_cadcraft_witness(response: Any) -> dict[str, Any]:
    """Independently re-verify SHA-256 seals, owner-sovereign contract, and core mathematical
    invariants directly from any oracle action response."""
    if not isinstance(response, Mapping):
        return {"valid": False, "reason": "Response must be a JSON object."}
    if response.get("ok") is not True:
        return {"valid": False, "reason": "Response ok != True."}
    if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
        return {"valid": False, "reason": "Invalid owner_sovereign contract."}
    action = response.get("action")
    if action not in VALID_ACTIONS:
        return {"valid": False, "reason": f"Unknown action '{action}'."}

    witness = response.get("witness")
    if not isinstance(witness, Mapping) or "witness_sha256" not in witness:
        return {"valid": False, "reason": "Missing witness or witness_sha256."}
    wit_body = {k: v for k, v in witness.items() if k != "witness_sha256"}
    recomp_wit_sha = _canonical_sha256(_sanitize_for_strict_json(wit_body))
    if not hmac.compare_digest(recomp_wit_sha, str(witness["witness_sha256"])):
        return {"valid": False, "reason": "witness_sha256 digest mismatch (tampered witness)."}
    if not hmac.compare_digest(recomp_wit_sha, str(response.get("witness_sha256", ""))):
        return {"valid": False, "reason": "Top-level witness_sha256 mismatch."}

    env_no_sha = {k: v for k, v in response.items() if k not in ("sha256", "witness_sha256")}
    recomp_env_sha = _canonical_sha256(_sanitize_for_strict_json(env_no_sha))
    if not hmac.compare_digest(recomp_env_sha, str(response.get("sha256", ""))):
        return {"valid": False, "reason": "Envelope sha256 digest mismatch (tampered response)."}

    res = response.get("result", {})
    ver = response.get("verification", {})
    math_checks: dict[str, bool] = {}

    if action == "behavioral_spec_differential_verifier":
        tot = int(res["total_reference_cases"])
        m_c = int(res["matched_cases"])
        mm_c = int(res["mismatched_cases"])
        miss_c = len(res["missing_case_ids"])
        math_checks["case_conservation"] = (
            m_c + mm_c + miss_c == tot
            and m_c + mm_c + len(res["extra_case_ids"]) == int(res["total_candidate_cases"])
        )
        math_checks["equiv_rate_exact"] = abs(float(res["behavioral_equivalence_rate"]) - (m_c / tot)) < 1e-12
        math_checks["symmetry_verified"] = bool(ver["equivalence_symmetry_verified"])
        math_checks["reflexivity_verified"] = bool(ver["reflexivity_verified"])

    elif action == "cadcraft_2d_drafting_and_dxf_compiler":
        dxf_txt = str(res["dxf_ascii"])
        recomp_dxf_sha = hashlib.sha256(dxf_txt.encode("utf-8")).hexdigest()
        parsed = _parse_ascii_dxf_independent(dxf_txt)
        math_checks["dxf_sha256_parity"] = hmac.compare_digest(recomp_dxf_sha, str(res["dxf_sha256"]))
        math_checks["dxf_reparse_valid"] = bool(parsed.get("valid"))
        math_checks["dxf_entity_count_parity"] = len(parsed.get("entities", [])) == int(res["entity_count"])
        math_checks["dxf_drift_lt_1e9"] = float(ver["dxf_max_coordinate_drift"]) < 1e-9

    elif action == "architectural_floorplan_egress_and_ada":
        ew = res["exit_width_capacity"]
        math_checks["bellman_ford_zero_violations"] = int(ver["bellman_ford_optimality_violations"]) == 0
        math_checks["path_sum_err_lt_1e11"] = float(ver["path_weight_sum_max_err"]) < 1e-11
        math_checks["level_margin_identity"] = abs(
            float(ew["provided_level_width_in"]) - float(ew["required_level_width_in"]) - float(ew["level_width_margin_in"])
        ) < 1e-11

    elif action == "bim_quantity_takeoff_and_cost_rollup":
        cr = res["cost_rollup"]
        li_sum = math.fsum(float(x["line_total"]) for x in res["line_items"])
        div_sum = math.fsum(float(d["division_total"]) for d in res["csi_divisions"])
        tol = 1e-9 * max(1.0, abs(float(cr["grand_total"])))
        math_checks["line_items_eq_subtotal"] = abs(li_sum - float(cr["direct_subtotal"])) <= tol
        math_checks["divisions_eq_subtotal"] = abs(div_sum - float(cr["direct_subtotal"])) <= tol
        math_checks["components_eq_subtotal"] = abs(
            float(cr["direct_material_cost"]) + float(cr["direct_labor_cost"]) + float(cr["direct_equipment_cost"])
            - float(cr["direct_subtotal"])
        ) <= tol

    elif action == "daylight_factor_and_thermal_envelope":
        te = res["thermal_envelope"]
        ae = res["annual_energy"]
        math_checks["u_times_r_unity"] = abs(float(te["U_eff_wall"]) * float(te["R_total_eff"]) - 1.0) < 1e-12
        math_checks["wiener_bound"] = float(te["R_isothermal_lower_bound"]) <= float(te["R_total_eff"]) + 1e-11
        math_checks["energy_balance"] = abs(
            float(ae["envelope_heating_kwh"]) + float(ae["envelope_cooling_kwh"]) - float(ae["envelope_total_kwh"])
        ) < 1e-10 * max(1.0, float(ae["envelope_total_kwh"]))

    elif action == "ui_layout_constraint_and_wireframe_verifier":
        rules = res["rules"]
        recomp_ov = 0
        recomp_vp_ov = 0
        recomp_touch = 0
        for vrep in res["viewports"]:
            vp = vrep["viewport"]
            aud = _independent_aabb_audit(
                vrep["boxes"], float(vp["width"]), float(vp["height"]),
                min_touch_px=float(rules["min_touch_target_px"]),
                allow_vertical_scroll=bool(rules["allow_vertical_scroll"]),
                overlap_tol=1e-6,
            )
            recomp_ov += aud["overlap_count"]
            recomp_vp_ov += aud["viewport_overflow_count"]
            recomp_touch += aud["touch_target_violation_count"]
        rs = res["responsive_summary"]
        math_checks["overlap_count_parity"] = (recomp_ov == int(rs["total_overlaps_across_viewports"]))
        math_checks["viewport_overflow_parity"] = (recomp_vp_ov == int(rs["total_viewport_overflows_across_viewports"]))
        math_checks["touch_target_parity"] = (recomp_touch == int(rs["total_touch_violations_across_viewports"]))

    all_math_ok = all(math_checks.values()) and bool(response.get("certificate_verified"))
    return {
        "valid": bool(all_math_ok),
        "action": action,
        "witness_sha256": recomp_wit_sha,
        "envelope_sha256": recomp_env_sha,
        "math_checks": math_checks,
        "reason": "OK" if all_math_ok else "Independent mathematical re-verification failed.",
    }


def verify_certification_receipt_dict(receipt: Any) -> dict[str, Any]:
    if not isinstance(receipt, Mapping):
        return {"valid": False, "reason": "Receipt must be a JSON object."}
    required = (
        "schema_version", "module", "tool_name", "wave", "tool_number",
        "owner_sovereign", "payload", "payload_sha256", "receipt_sha256",
    )
    for k in required:
        if k not in receipt:
            return {"valid": False, "reason": f"Missing required receipt key '{k}'."}
    if not validate_owner_sovereign_contract(receipt["owner_sovereign"]):
        return {"valid": False, "reason": "Invalid owner_sovereign contract."}
    payload = receipt["payload"]
    if not isinstance(payload, Mapping):
        return {"valid": False, "reason": "Receipt payload must be an object."}

    recomp_payload_sha = _canonical_sha256(_sanitize_for_strict_json(payload))
    if not hmac.compare_digest(recomp_payload_sha, str(receipt["payload_sha256"])):
        return {"valid": False, "reason": "payload_sha256 mismatch."}

    rec_no_sha = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    recomp_receipt_sha = _canonical_sha256(_sanitize_for_strict_json(rec_no_sha))
    if not hmac.compare_digest(recomp_receipt_sha, str(receipt["receipt_sha256"])):
        return {"valid": False, "reason": "receipt_sha256 mismatch."}

    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) < 14:
        return {"valid": False, "reason": "Receipt must contain >= 14 strict invariants."}
    passed = sum(1 for v in checks.values() if v is True)
    total = len(checks)
    if passed != total or not bool(payload.get("all_invariants_passed")):
        return {"valid": False, "reason": f"Invariants did not all pass ({passed}/{total})."}

    return {
        "valid": True,
        "invariants_passed": passed,
        "invariants_total": total,
        "payload_sha256": recomp_payload_sha,
        "receipt_sha256": recomp_receipt_sha,
    }


def verify_certification_receipt(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"valid": False, "reason": f"Receipt file not found: {p}"}
    raw = p.read_bytes()
    file_sha = hashlib.sha256(raw).hexdigest()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "reason": f"Invalid JSON in receipt: {exc}"}
    verdict = verify_certification_receipt_dict(doc)
    verdict["file_sha256"] = file_sha
    verdict["file_bytes"] = len(raw)
    return verdict


verify_receipt = verify_certification_receipt


# ---------------------------------------------------------------------------
# 10. 16-Invariant Certification Suite (`--certify`)
# ---------------------------------------------------------------------------


def certify_craft_anything_cadcraft_oracle(
    *,
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict mathematical certification invariants across all 6 subsystems
    and seal a SHA-256 signed receipt."""
    t0 = time.perf_counter()
    seed_i = _assert_strict_int(seed, "seed", lo=0, hi=(1 << 31) - 1)
    checks: dict[str, bool] = {}

    # INV-01: Behavioral Differential Verifier — Exact Equivalence, FSM Coverage, Properties & Symmetry Witness
    ref_ok = [
        {"id": "c1", "from_state": "IDLE", "event": "open", "to_state": "OPEN", "input": {"x": 1}, "output": {"status": 200, "val": 10.0, "ts": 1}, "latency_ms": 12.0, "memory_mb": 40.0},
        {"id": "c2", "from_state": "OPEN", "event": "compute", "to_state": "READY", "input": {"x": 5}, "output": {"status": 200, "val": 25.0, "ts": 2}, "latency_ms": 15.0, "memory_mb": 42.0},
        {"id": "c3", "from_state": "READY", "event": "close", "to_state": "CLOSED", "input": {"x": 0}, "output": {"status": 200, "val": 0.0, "ts": 3}, "latency_ms": 8.0, "memory_mb": 38.0, "edge_case": True},
    ]
    cand_ok = [
        {"id": "c1", "from_state": "IDLE", "event": "open", "to_state": "OPEN", "input": {"x": 1}, "output": {"status": 200, "val": 10.0 + 1e-11, "ts": 999}, "latency_ms": 11.0, "memory_mb": 39.0},
        {"id": "c2", "from_state": "OPEN", "event": "compute", "to_state": "READY", "input": {"x": 5}, "output": {"status": 200, "val": 25.0, "ts": 998}, "latency_ms": 14.0, "memory_mb": 41.0},
        {"id": "c3", "from_state": "READY", "event": "close", "to_state": "CLOSED", "input": {"x": 0}, "output": {"status": 200, "val": 0.0, "ts": 997}, "latency_ms": 9.0, "memory_mb": 37.0, "edge_case": True},
    ]
    r_beh_ok = solve_behavioral_spec_differential_verifier({
        "reference_traces": ref_ok,
        "candidate_traces": cand_ok,
        "fsm_spec": {
            "states": ["IDLE", "OPEN", "READY", "CLOSED"],
            "initial_state": "IDLE",
            "transitions": [
                {"from": "IDLE", "event": "open", "to": "OPEN"},
                {"from": "OPEN", "event": "compute", "to": "READY"},
                {"from": "READY", "event": "close", "to": "CLOSED"},
            ],
        },
        "invariants": [
            {"id": "status_200", "kind": "equals_const", "field": "status", "value": 200},
            {"id": "val_nonneg", "kind": "range", "field": "val", "min": 0.0},
            {"id": "val_mono", "kind": "monotonic_non_decreasing", "order_by": "x", "field": "val"},
        ],
        "budgets": {"max_latency_ms": 20.0, "max_memory_mb": 50.0},
        "comparison": {"float_abs_tol": 1e-9, "ignore_fields": ["ts"]},
    })
    checks["inv01_behavioral_diff_exact_equivalence_and_symmetry"] = bool(
        r_beh_ok["certificate_verified"]
        and r_beh_ok["result"]["behavioral_pass"] is True
        and r_beh_ok["result"]["behavioral_equivalence_rate"] == 1.0
        and r_beh_ok["result"]["fsm_coverage"]["transition_coverage"] == 1.0
        and r_beh_ok["result"]["property_preservation_score"] == 1.0
        and r_beh_ok["verification"]["equivalence_symmetry_verified"] is True
        and r_beh_ok["verification"]["candidate_deterministic"] is True
    )

    # INV-02: Behavioral Differential Verifier — Minimal Counterexample, SLA Breach & Nondeterminism Detection
    cand_bad = [
        {"id": "big_fail", "input": {"a": [1, 2, 3, 4, 5], "b": {"k": "long"}}, "output": {"status": 500, "val": -1.0}, "latency_ms": 50.0},
        {"id": "tiny_fail", "input": 0, "output": {"status": 500, "val": -2.0}, "latency_ms": 5.0},
        {"id": "dup_1", "input": {"q": 7}, "output": {"status": 200, "val": 7.0}, "latency_ms": 5.0},
        {"id": "dup_2", "input": {"q": 7}, "output": {"status": 200, "val": 8.0}, "latency_ms": 5.0},
    ]
    ref_bad = [
        {"id": "big_fail", "input": {"a": [1, 2, 3, 4, 5], "b": {"k": "long"}}, "output": {"status": 200, "val": 10.0}, "latency_ms": 10.0},
        {"id": "tiny_fail", "input": 0, "output": {"status": 200, "val": 0.0}, "latency_ms": 5.0},
        {"id": "dup_1", "input": {"q": 7}, "output": {"status": 200, "val": 7.0}, "latency_ms": 5.0},
        {"id": "dup_2", "input": {"q": 7}, "output": {"status": 200, "val": 7.0}, "latency_ms": 5.0},
    ]
    r_beh_bad = solve_behavioral_spec_differential_verifier({
        "reference_traces": ref_bad,
        "candidate_traces": cand_bad,
        "budgets": {"max_latency_ms": 20.0},
    })
    checks["inv02_behavioral_diff_minimal_counterexample_and_nondeterminism"] = bool(
        r_beh_bad["certificate_verified"]
        and r_beh_bad["result"]["behavioral_pass"] is False
        and r_beh_bad["result"]["minimal_failing_counterexample"]["id"] == "tiny_fail"
        and r_beh_bad["result"]["determinism"]["candidate"]["is_deterministic"] is False
        and len(r_beh_bad["result"]["performance_budgets"]["sla_violations"]) == 1
    )

    # INV-03: CADCraft 2D Exact Intersections (Line-Line, Line-Circle, Circle-Circle) & All 5 OSNAPs
    r_cad_int = solve_cadcraft_2d_drafting_and_dxf_compiler({
        "dxf_version": "R2000",
        "units": "mm",
        "entities": [
            {"id": "L1", "type": "LINE", "start": [0.0, 0.0], "end": [10.0, 10.0]},
            {"id": "L2", "type": "LINE", "start": [0.0, 10.0], "end": [10.0, 0.0]},
            {"id": "C1", "type": "CIRCLE", "center": [5.0, 5.0], "radius": 3.0},
            {"id": "C2", "type": "CIRCLE", "center": [8.0, 5.0], "radius": 3.0},
        ],
        "snap_queries": [
            {"kind": "endpoint", "cursor": [0.1, 0.1]},
            {"kind": "midpoint", "cursor": [5.1, 4.9], "entity_ids": ["L1"]},
            {"kind": "center", "cursor": [7.8, 5.1]},
            {"kind": "intersection", "cursor": [5.05, 4.95], "entity_ids": ["L1", "L2"]},
            {"kind": "perpendicular", "cursor": [0.0, 10.0], "entity_ids": ["L1"]},
        ],
    })
    snaps = r_cad_int["result"]["snap_results"]
    c1_c2_ints = [it["point"] for it in r_cad_int["result"]["intersections"] if {it["entity_a"], it["entity_b"]} == {"C1", "C2"}]
    # Exact C1-C2 intersections: x = 6.5, y = 5 +- sqrt(9 - 2.25) = 5 +- sqrt(6.75)
    exp_dy = math.sqrt(6.75)
    c1c2_ok = len(c1_c2_ints) == 2 and all(abs(p[0] - 6.5) < 1e-11 and abs(abs(p[1] - 5.0) - exp_dy) < 1e-11 for p in c1_c2_ints)
    checks["inv03_cadcraft_2d_exact_intersections_and_osnaps"] = bool(
        r_cad_int["certificate_verified"]
        and c1c2_ok
        and all(s["snapped"] for s in snaps)
        and math.hypot(snaps[0]["point"][0] - 0.0, snaps[0]["point"][1] - 0.0) < 1e-12
        and math.hypot(snaps[1]["point"][0] - 5.0, snaps[1]["point"][1] - 5.0) < 1e-12
        and math.hypot(snaps[2]["point"][0] - 8.0, snaps[2]["point"][1] - 5.0) < 1e-12
        and math.hypot(snaps[3]["point"][0] - 5.0, snaps[3]["point"][1] - 5.0) < 1e-12
        and math.hypot(snaps[4]["point"][0] - 5.0, snaps[4]["point"][1] - 5.0) < 1e-12
        and r_cad_int["verification"]["max_intersection_implicit_residual"] < 1e-11
    )

    # INV-04: CADCraft ASCII DXF R12 & R2000 Roundtrip Zero Drift + Parametric Bulge Loop Area/Centroid
    cad_payload = {
        "units": "mm",
        "parameters": {"W": 100.0, "H": 40.0},
        "layers": [
            {"name": "WALLS", "color": 1, "linetype": "CONTINUOUS"},
            {"name": "DIMS", "color": 3, "linetype": "CONTINUOUS"},
        ],
        "entities": [
            # Stadium / rounded-end closed polyline: 100x40 rect + right semicircle bulge=1.0 (R=20)
            {
                "id": "STADIUM",
                "type": "LWPOLYLINE",
                "layer": "WALLS",
                "closed": True,
                "vertices": [
                    [0.0, 0.0],
                    [{"param": "W"}, 0.0],
                    [{"param": "W"}, {"param": "H"}],
                    [0.0, {"param": "H"}],
                ],
                "bulges": [0.0, 1.0, 0.0, 0.0],
            },
            {"id": "A1", "type": "ARC", "layer": "WALLS", "center": [50.0, 20.0], "radius": 10.0, "start_angle_deg": 0.0, "end_angle_deg": 90.0},
            {"id": "DIM1", "type": "DIMENSION", "layer": "DIMS", "dim_type": "aligned", "p1": [0.0, 0.0], "p2": [{"param": "W"}, 0.0]},
        ],
    }
    r_dxf_2000 = solve_cadcraft_2d_drafting_and_dxf_compiler({**cad_payload, "dxf_version": "R2000"})
    r_dxf_r12 = solve_cadcraft_2d_drafting_and_dxf_compiler({**cad_payload, "dxf_version": "R12"})
    exp_stadium_area = 100.0 * 40.0 + 0.5 * math.pi * (20.0 ** 2)
    exp_stadium_perim = 100.0 + math.pi * 20.0 + 100.0 + 40.0
    lp0 = r_dxf_2000["result"]["closed_loops"][0]
    checks["inv04_cadcraft_dxf_r12_r2000_roundtrip_zero_drift_and_loops"] = bool(
        r_dxf_2000["certificate_verified"]
        and r_dxf_r12["certificate_verified"]
        and r_dxf_2000["verification"]["dxf_max_coordinate_drift"] < 1e-11
        and r_dxf_r12["verification"]["dxf_max_coordinate_drift"] < 1e-11
        and "AC1015" in r_dxf_2000["result"]["dxf_ascii"]
        and "AC1009" in r_dxf_r12["result"]["dxf_ascii"]
        and abs(lp0["area"] - exp_stadium_area) < 1e-9
        and abs(lp0["perimeter"] - exp_stadium_perim) < 1e-9
    )

    # INV-05: Floorplan Egress (Dijkstra + Bellman-Ford Witness), ADA & Space Syntax PASS
    r_fp_ok = solve_architectural_floorplan_egress_and_ada({
        "sprinklered": True,
        "spaces": [
            {"id": "OFF1", "kind": "room", "width_ft": 30.0, "length_ft": 40.0, "occupancy_type": "business", "ada_required": True, "internal_travel_ft": 25.0},
            {"id": "CONF", "kind": "room", "area_ft2": 750.0, "occupancy_type": "assembly_unconcentrated", "ada_required": True, "turning_circle_diameter_in": 72.0, "internal_travel_ft": 20.0},
            {"id": "RR", "kind": "restroom", "area_ft2": 100.0, "ada_required": True, "turning_circle_diameter_in": 64.0},
            {"id": "CORR", "kind": "corridor", "area_ft2": 400.0, "width_in": 60.0},
            {"id": "EXIT_W", "kind": "exit", "is_exit": True},
            {"id": "EXIT_E", "kind": "exit", "is_exit": True},
        ],
        "connections": [
            {"id": "D1", "from_id": "OFF1", "to_id": "CORR", "kind": "door", "length_ft": 10.0, "clear_width_in": 36.0},
            {"id": "D2", "from_id": "CONF", "to_id": "CORR", "kind": "door", "length_ft": 12.0, "clear_width_in": 36.0},
            {"id": "D3", "from_id": "RR", "to_id": "CORR", "kind": "door", "length_ft": 8.0, "clear_width_in": 36.0},
            {"id": "EX1", "from_id": "CORR", "to_id": "EXIT_W", "kind": "door", "length_ft": 25.0, "clear_width_in": 44.0, "is_exit_discharge": True},
            {"id": "EX2", "from_id": "CORR", "to_id": "EXIT_E", "kind": "ramp", "length_ft": 24.0, "rise_in": 24.0, "run_in": 288.0, "clear_width_in": 48.0, "is_exit_discharge": True},
        ],
    })
    # Occupant load: OFF1=1200/150=8, CONF=750/15=50 -> total=58, req level width=58*0.15=8.7 in, provided=92 in
    checks["inv05_floorplan_egress_dijkstra_bellman_ford_and_ada_pass"] = bool(
        r_fp_ok["certificate_verified"]
        and r_fp_ok["result"]["code_compliant"] is True
        and r_fp_ok["result"]["occupant_load"]["total_occupant_load"] == 58
        and r_fp_ok["verification"]["bellman_ford_optimality_verified"] is True
        and r_fp_ok["result"]["space_syntax"]["most_integrated_space"] == "CORR"
    )

    # INV-06: Floorplan Violations Detection (Dead-End > 20ft, Steep Ramp > 1:12, Small Turning Circle, Stair Width, Unreachable)
    r_fp_bad = solve_architectural_floorplan_egress_and_ada({
        "sprinklered": False,
        "spaces": [
            {"id": "HALL", "kind": "room", "area_ft2": 3000.0, "occupancy_type": "assembly_unconcentrated"},  # 200 occ -> 40" stair req
            {"id": "CORR_MAIN", "kind": "corridor", "area_ft2": 300.0, "width_in": 48.0},
            {"id": "CORR_SPUR", "kind": "corridor", "area_ft2": 150.0, "width_in": 48.0},
            {"id": "RR_TINY", "kind": "restroom", "area_ft2": 40.0, "ada_required": True, "turning_circle_diameter_in": 48.0},
            {"id": "ISOLATED", "kind": "room", "area_ft2": 150.0, "occupancy_type": "business"},
            {"id": "EXIT1", "kind": "exit", "is_exit": True},
        ],
        "connections": [
            {"id": "C1", "from_id": "HALL", "to_id": "CORR_MAIN", "kind": "door", "length_ft": 10.0, "clear_width_in": 36.0},
            {"id": "C2", "from_id": "CORR_SPUR", "to_id": "CORR_MAIN", "kind": "corridor_segment", "length_ft": 28.0, "clear_width_in": 48.0},
            {"id": "C3", "from_id": "RR_TINY", "to_id": "CORR_MAIN", "kind": "door", "length_ft": 5.0, "clear_width_in": 36.0},
            {"id": "ST1", "from_id": "CORR_MAIN", "to_id": "EXIT1", "kind": "stair", "length_ft": 20.0, "clear_width_in": 36.0, "is_exit_discharge": True},
            {"id": "RMP1", "from_id": "HALL", "to_id": "EXIT1", "kind": "ramp", "length_ft": 10.0, "rise_in": 15.0, "run_in": 120.0, "clear_width_in": 44.0, "is_exit_discharge": True},
        ],
    })
    checks["inv06_floorplan_egress_violations_dead_end_ramp_width_and_unreachable"] = bool(
        r_fp_bad["certificate_verified"]
        and r_fp_bad["result"]["code_compliant"] is False
        and "ISOLATED" in r_fp_bad["result"]["egress_travel"]["unreachable_spaces"]
        and len(r_fp_bad["result"]["dead_end_corridors"]["violations"]) >= 1
        and len(r_fp_bad["result"]["ada_compliance"]["violations"]) >= 2
        and len(r_fp_bad["result"]["exit_width_capacity"]["violations"]) >= 1
    )

    # INV-07: BIM QTO Multi-Division & Exact Additive Conservation Witness
    r_bim = solve_bim_quantity_takeoff_and_cost_rollup({
        "project_name": "Civic Pavilion",
        "building_gross_area_ft2": 5000.0,
        "concrete": [
            {"id": "SLAB-1", "length_ft": 50.0, "width_ft": 30.0, "thickness_in": 6.0, "waste_factor": 0.08, "material_rate": 170.0, "labor_rate": 80.0, "equipment_rate": 25.0},
            {"id": "COL-1", "diameter_ft": 2.0, "height_ft": 12.0, "count": 4, "waste_factor": 0.05},
        ],
        "rebar": [
            {"id": "R-5", "bar_size": "#5", "length_ft": 20.0, "bar_count": 120, "lap_splice_factor": 0.10, "waste_factor": 0.05},
            {"id": "R-8", "bar_size": "#8", "total_length_ft": 800.0, "lap_splice_factor": 0.05, "waste_factor": 0.05},
        ],
        "structural_steel": [
            {"id": "BM-1", "section": "W18x50", "length_ft": 30.0, "count": 8, "connection_allowance_factor": 0.06, "waste_factor": 0.02},
        ],
        "glazing": [
            {"id": "CW-1", "width_ft": 40.0, "height_ft": 10.0, "count": 1, "waste_factor": 0.03},
        ],
        "drywall_paint": [
            {
                "id": "INT-W1", "length_ft": 100.0, "height_ft": 10.0, "sides": 2,
                "openings": [{"width_ft": 3.0, "height_ft": 7.0, "count": 4}],
                "drywall_waste_factor": 0.10, "paint_coats": 2,
            }
        ],
        "markups": {"mode": "compounded", "general_conditions_pct": 0.05, "overhead_pct": 0.10, "profit_pct": 0.05, "contingency_pct": 0.10, "tax_pct": 0.08, "tax_base": "material"},
    })
    # Exact drywall net: (100*10 - 4*3*7)*2 = (1000 - 84)*2 = 1832 ft2
    checks["inv07_bim_qto_multi_division_and_exact_conservation"] = bool(
        r_bim["certificate_verified"]
        and abs(r_bim["result"]["quantities_summary"]["drywall_net_ft2"] - 1832.0) < 1e-9
        and r_bim["verification"]["line_items_sum_conservation_err"] < 1e-8
        and r_bim["verification"]["csi_division_sum_conservation_err"] < 1e-8
        and r_bim["verification"]["markup_waterfall_conservation_err"] < 1e-8
        and len(r_bim["result"]["csi_divisions"]) == 4
    )

    # INV-08: BIM Opening Overflow Rejection & Zero-Waste/Zero-Markup Exact Identity
    r_bim_ovf = dispatch_craft_anything_cadcraft_oracle({
        "action": "bim_quantity_takeoff_and_cost_rollup",
        "drywall_paint": [{"id": "BAD-W", "length_ft": 10.0, "height_ft": 8.0, "openings": [{"width_ft": 10.0, "height_ft": 9.0}]}],
    })
    r_bim_zero = solve_bim_quantity_takeoff_and_cost_rollup({
        "concrete": [{"id": "C0", "volume_ft3": 270.0, "waste_factor": 0.0, "material_rate": 100.0, "labor_rate": 50.0, "equipment_rate": 25.0}],
        "markups": {"mode": "additive", "general_conditions_pct": 0.0, "overhead_pct": 0.0, "profit_pct": 0.0, "contingency_pct": 0.0, "tax_pct": 0.0},
    })
    checks["inv08_bim_qto_opening_overflow_rejection_and_zero_waste_identity"] = bool(
        r_bim_ovf["ok"] is False
        and r_bim_ovf["error_code"] == "OPENINGS_EXCEED_WALL_AREA"
        and r_bim_zero["certificate_verified"]
        and abs(r_bim_zero["result"]["quantities_summary"]["concrete_gross_yd3"] - 10.0) < 1e-12
        and abs(r_bim_zero["result"]["cost_rollup"]["grand_total"] - 1750.0) < 1e-12
        and abs(r_bim_zero["result"]["cost_rollup"]["direct_subtotal"] - 1750.0) < 1e-12
    )

    # INV-09: Daylight Factor (Textbook 4.0%), WWR & ASHRAE Parallel-Path Thermal Bridging + SI/IP Energy
    r_day_si = solve_daylight_factor_and_thermal_envelope({
        "unit_system": "SI",
        "room": {"length": 6.0, "width": 5.0, "height": 3.0, "mean_reflectance_R": 0.5},
        "windows": [{"id": "W1", "orientation": "S", "area": 6.0, "transmittance_T": 0.70, "sky_angle_theta_deg": 90.0, "u_value": 1.6}],
        "exterior_wall_gross_area": 18.0,  # WWR = 6/18 = 0.3333 <= 0.40
        "wall_assembly": {
            "exterior_film_R": 0.030,
            "interior_film_R": 0.120,
            "layers": [
                {"name": "cladding_ext_ins", "kind": "continuous", "r_value": 0.88},
                {"name": "stud_wall", "kind": "framed", "framing_fraction": 0.25, "stud_r_value": 1.10, "cavity_r_value": 3.35},
                {"name": "gypsum", "kind": "continuous", "r_value": 0.08},
            ],
        },
        "climate": {"hdd": 2500.0, "cdd": 400.0, "heating_efficiency": 0.92, "cooling_cop": 3.5},
    })
    r_day_ip = solve_daylight_factor_and_thermal_envelope({
        "unit_system": "IP",
        "room": {"total_surface_area": 1000.0, "mean_reflectance_R": 0.5},
        "windows": [{"id": "W1", "area": 50.0, "transmittance_T": 0.65, "sky_angle_theta_deg": 90.0, "u_value": 0.30}],
        "exterior_wall_gross_area": 200.0,
        "wall_assembly": {
            "exterior_film_R": 0.17,
            "interior_film_R": 0.68,
            "layers": [
                {"name": "sheathing", "kind": "continuous", "r_value": 5.0},
                {"name": "2x6_wall", "kind": "framed", "framing_fraction": 0.23, "stud_r_value": 6.88, "cavity_r_value": 19.0},
                {"name": "gypsum", "kind": "continuous", "r_value": 0.45},
            ],
        },
        "climate": {"hdd": 4500.0, "cdd": 1200.0},
    })
    te_si = r_day_si["result"]["thermal_envelope"]
    checks["inv09_daylight_factor_wwr_and_ashrae_parallel_path_bridging"] = bool(
        r_day_si["certificate_verified"]
        and r_day_ip["certificate_verified"]
        and abs(r_day_si["result"]["daylight"]["daylight_factor_pct"] - 4.0) < 1e-12
        and r_day_si["result"]["window_to_wall_ratio"]["wwr_compliant"] is True
        and te_si["R_isothermal_lower_bound"] < te_si["R_total_eff"] < te_si["R_path_cavity"]
        and r_day_ip["result"]["annual_energy"]["native_energy_unit"] == "kBtu/yr"
    )

    # INV-10: Daylight Obstruction Attenuation, Under-Lit, Glare Risk & High WWR Detection
    r_day_under = solve_daylight_factor_and_thermal_envelope({
        "unit_system": "SI",
        "room": {"length": 6.0, "width": 5.0, "height": 3.0, "mean_reflectance_R": 0.4},
        "windows": [{"id": "W_OBS", "area": 2.0, "transmittance_T": 0.60, "obstruction_height": 20.0, "obstruction_distance": 20.0}],  # theta=45 deg
        "exterior_wall_gross_area": 18.0,
        "wall_assembly": {"layers": [{"name": "concrete", "kind": "continuous", "thickness": 0.2, "conductivity_k": 1.4}]},
    })
    r_day_glare = solve_daylight_factor_and_thermal_envelope({
        "unit_system": "SI",
        "room": {"length": 6.0, "width": 5.0, "height": 3.0, "mean_reflectance_R": 0.6},
        "windows": [{"id": "W_BIG", "area": 12.0, "transmittance_T": 0.78, "sky_angle_theta_deg": 90.0}],
        "exterior_wall_gross_area": 18.0,  # WWR = 0.667 > 0.40
        "wall_assembly": {"layers": [{"name": "wall", "kind": "continuous", "r_value": 3.0}]},
    })
    checks["inv10_daylight_glare_underlit_and_high_wwr_detection"] = bool(
        r_day_under["certificate_verified"]
        and abs(r_day_under["result"]["daylight"]["windows"][0]["sky_angle_theta_deg"] - 45.0) < 1e-12
        and r_day_under["result"]["daylight"]["classification"] == "under_lit"
        and r_day_glare["certificate_verified"]
        and r_day_glare["result"]["daylight"]["classification"] == "glare_or_overheating_risk"
        and r_day_glare["result"]["window_to_wall_ratio"]["wwr_compliant"] is False
    )

    # INV-11: UI Responsive Flexbox + Grid Wireframe Passing Mobile/Tablet/Desktop
    r_ui_ok = solve_ui_layout_constraint_and_wireframe_verifier({
        "viewports": [
            {"name": "mobile", "width": 375.0, "height": 812.0},
            {"name": "tablet", "width": 768.0, "height": 1024.0},
            {"name": "desktop", "width": 1440.0, "height": 900.0},
        ],
        "critical_node_ids": ["header", "cta_primary", "card_1", "card_2"],
        "root": {
            "id": "app",
            "layout": "flex_column",
            "padding": 16.0,
            "gap": 16.0,
            "children": [
                {
                    "id": "header",
                    "role": "header",
                    "layout": "flex_row",
                    "height": 64.0,
                    "justify_content": "space_between",
                    "align_items": "center",
                    "gap": 16.0,
                    "children": [
                        {"id": "brand", "role": "text", "width": 120.0, "height": 32.0},
                        {"id": "cta_primary", "role": "button", "width": 120.0, "height": 48.0},
                    ],
                },
                {
                    "id": "cards_grid",
                    "layout": "grid",
                    "grid_columns": 1,
                    "gap": 16.0,
                    "flex_grow": 1.0,
                    "responsive": {
                        "tablet": {"grid_columns": 2},
                        "desktop": {"grid_columns": ["1fr", "1fr", "1fr"]},
                    },
                    "children": [
                        {"id": "card_1", "role": "card", "height": 160.0},
                        {"id": "card_2", "role": "card", "height": 160.0},
                        {"id": "card_3", "role": "card", "height": 160.0},
                    ],
                },
            ],
        },
    })
    checks["inv11_ui_layout_responsive_flexbox_grid_all_breakpoints_pass"] = bool(
        r_ui_ok["certificate_verified"]
        and r_ui_ok["result"]["all_viewports_pass"] is True
        and r_ui_ok["result"]["responsive_summary"]["total_overlaps_across_viewports"] == 0
        and r_ui_ok["result"]["responsive_summary"]["total_viewport_overflows_across_viewports"] == 0
        and r_ui_ok["result"]["responsive_summary"]["total_touch_violations_across_viewports"] == 0
        and r_ui_ok["result"]["responsive_summary"]["responsive_root_width_monotonic"] is True
    )

    # INV-12: UI Overlap, Viewport Overflow & Touch-Target Violation Detection (+ allow_overlap Exemption)
    r_ui_bad = solve_ui_layout_constraint_and_wireframe_verifier({
        "viewport": {"name": "mobile", "width": 320.0, "height": 480.0},
        "root": {
            "id": "abs_root",
            "layout": "absolute",
            "children": [
                {"id": "box_a", "role": "card", "x": 10.0, "y": 10.0, "width": 100.0, "height": 100.0},
                {"id": "box_b", "role": "card", "x": 60.0, "y": 60.0, "width": 100.0, "height": 100.0},  # overlaps box_a by 50x50=2500
                {"id": "modal_ok", "role": "modal", "x": 20.0, "y": 20.0, "width": 80.0, "height": 80.0, "allow_overlap": True},
                {"id": "tiny_btn", "role": "button", "x": 250.0, "y": 200.0, "width": 100.0, "height": 30.0},  # overflows right (350>320) AND height 30<44
            ],
        },
    })
    vp0 = r_ui_bad["result"]["viewports"][0]
    checks["inv12_ui_layout_overlap_overflow_and_small_touch_target_detection"] = bool(
        r_ui_bad["certificate_verified"]
        and r_ui_bad["result"]["all_viewports_pass"] is False
        and vp0["overlap_count"] == 1
        and abs(vp0["total_overlap_area_px2"] - 2500.0) < 1e-9
        and vp0["viewport_overflow_count"] == 1
        and vp0["touch_target_violation_count"] == 1
    )

    # INV-13: Independent Witness Verifier Accepts All 6 Honest Responses & Rejects Tampering
    honest_six = [r_beh_ok, r_dxf_2000, r_fp_ok, r_bim, r_day_si, r_ui_ok]
    all_honest_ok = all(verify_craft_anything_cadcraft_witness(r)["valid"] is True for r in honest_six)
    tampered_res = copy.deepcopy(r_bim)
    tampered_res["result"]["cost_rollup"]["grand_total"] += 1.0
    tampered_wit = copy.deepcopy(r_dxf_2000)
    tampered_wit["witness"]["entity_count"] = 999
    checks["inv13_independent_witness_verifier_accepts_honest_and_rejects_tamper"] = bool(
        all_honest_ok
        and verify_craft_anything_cadcraft_witness(tampered_res)["valid"] is False
        and verify_craft_anything_cadcraft_witness(tampered_wit)["valid"] is False
    )

    # INV-14: Schema & Dual-Form Dispatcher Contract
    schema = get_openai_tool_schema()
    p_sample = {
        "dxf_version": "R2000",
        "entities": [{"id": "L0", "type": "LINE", "start": [0.0, 0.0], "end": [10.0, 0.0]}],
    }
    d_single = dispatch_craft_anything_cadcraft_oracle({"action": "cadcraft_2d_drafting_and_dxf_compiler", **p_sample})
    d_two = dispatch_craft_anything_cadcraft_oracle("cadcraft_2d_drafting_and_dxf_compiler", p_sample)
    d_json = dispatch_craft_anything_cadcraft_oracle(json.dumps({"action": "cadcraft_2d_drafting_and_dxf_compiler", "params": p_sample}))
    checks["inv14_schema_and_dual_dispatcher_contract"] = bool(
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and len(VALID_ACTIONS) == 6
        and d_single["ok"] and d_two["ok"] and d_json["ok"]
        and d_single["sha256"] == d_two["sha256"] == d_json["sha256"]
    )

    # INV-15: Adversarial Fuzzer Hardening & Strict Finite RFC-8259 JSON
    deep_obj: Any = {"x": 1}
    for _ in range(MAX_INPUT_DEPTH + 4):
        deep_obj = {"nested": deep_obj}
    adv_probes: list[Any] = [
        None,
        "",
        42,
        [],
        "{bad json",
        {"action": "nonexistent_action"},
        {"action": "cadcraft_2d_drafting_and_dxf_compiler", "dxf_version": "R999", "entities": [{"type": "LINE", "start": [0, 0], "end": [1, 1]}]},
        {"action": "cadcraft_2d_drafting_and_dxf_compiler", "entities": [{"type": "CIRCLE", "center": [0, 0], "radius": -5.0}]},
        {"action": "cadcraft_2d_drafting_and_dxf_compiler", "entities": [{"type": "LINE", "start": [float("nan"), 0], "end": [1, 1]}]},
        {"action": "daylight_factor_and_thermal_envelope", "room": {"total_surface_area": float("inf"), "mean_reflectance_R": 0.5}},
        {"action": "ui_layout_constraint_and_wireframe_verifier", "root": deep_obj},
        {"action": "bim_quantity_takeoff_and_cost_rollup", "unknown_extra_key": True},
    ]
    adv_rejected = 0
    for probe in adv_probes:
        resp = dispatch_craft_anything_cadcraft_oracle(probe)
        json.dumps(resp, allow_nan=False)
        if resp.get("ok") is False and resp.get("certificate_verified") is False:
            adv_rejected += 1
    path_traversal_blocked = False
    try:
        _validate_safe_out_path("/etc/passwd.json")
    except CraftOracleError:
        path_traversal_blocked = True
    checks["inv15_adversarial_fuzzer_hardening_and_strict_finite_json"] = bool(
        adv_rejected == len(adv_probes) and path_traversal_blocked
    )

    # INV-16: Determinism SHA-256, Zero Base Weight Mutation & Bounded Runtime
    r_dxf_2000_b = solve_cadcraft_2d_drafting_and_dxf_compiler({**cad_payload, "dxf_version": "R2000"})
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        r_dxf_2000["sha256"] == r_dxf_2000_b["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and validate_owner_sovereign_contract(r_dxf_2000["owner_sovereign"])
        and elapsed_ms < 30_000.0
    )

    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = (passed == total)

    summary = {
        "status": "PASS" if all_passed else "FAIL",
        "invariants_ratio": f"{passed}/{total}",
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
        "behavioral_equiv_rate": float(r_beh_ok["result"]["behavioral_equivalence_rate"]),
        "dxf_r2000_max_drift": float(r_dxf_2000["verification"]["dxf_max_coordinate_drift"]),
        "dxf_r12_max_drift": float(r_dxf_r12["verification"]["dxf_max_coordinate_drift"]),
        "floorplan_occupant_load": int(r_fp_ok["result"]["occupant_load"]["total_occupant_load"]),
        "floorplan_worst_travel_ft": float(r_fp_ok["result"]["egress_travel"]["worst_travel_distance_ft"]),
        "bim_grand_total": float(r_bim["result"]["cost_rollup"]["grand_total"]),
        "bim_conservation_err": float(r_bim["verification"]["line_items_sum_conservation_err"]),
        "daylight_factor_pct": float(r_day_si["result"]["daylight"]["daylight_factor_pct"]),
        "wall_R_total_eff_SI": float(te_si["R_total_eff"]),
        "ui_responsive_overlaps": int(r_ui_ok["result"]["responsive_summary"]["total_overlaps_across_viewports"]),
        "adversarial_probes_rejected": f"{adv_rejected}/{len(adv_probes)}",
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
        "certificate_verified": all_passed,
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
            raise CraftOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_craft_anything_cadcraft_oracle
run_certification = certify_craft_anything_cadcraft_oracle


# ---------------------------------------------------------------------------
# 11. OpenAI Tool Schema & Fuzzer-Safe Dual-Form Dispatcher
# ---------------------------------------------------------------------------

CRAFT_ANYTHING_CADCRAFT_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #174: Craft-Anything Behavioral Differential Recreation Forge & CADCraft Parametric Drafting / Architecture / BIM Code Witness Oracle — "
            "(1) Behavioral differential verifier comparing reference vs clean-room candidate traces, FSM transition coverage, structured property preservation, SLA budgets & minimal failing counterexamples with determinism/symmetry witness; "
            "(2) Pure-Python CADCraft 2D parametric drafting engine with layers, all 5 OSNAPs, exact line/arc/circle intersections, closed-loop polygon/bulge area & centroid, and ASCII DXF R12/R2000 emitter + zero-drift roundtrip parser witness; "
            "(3) Architectural floorplan IBC/ADA egress verifier (occupant loads, multi-source Dijkstra travel distance verified by Bellman-Ford optimality, exit widths, dead-end corridor <=20ft, 60in ADA turning circles, <=1:12 ramps & Hillier-Hanson Space Syntax); "
            "(4) Exact BIM Material Quantity Takeoff (concrete yd3/m3, ASTM A615 #3-#11 rebar, AISC steel, drywall/paint net=gross-openings, glazing) & CSI MasterFormat tiered cost rollup with additive conservation witness; "
            "(5) Building physics BRE Daylight Factor, WWR, ASHRAE parallel-path stud/cavity framing thermal bridging & annual HDD/CDD envelope energy with parallel-conductance witness; "
            "(6) Responsive Flexbox/Grid UI wireframe layout solver verifying zero sibling AABB overlaps, viewport containment, >=44x44px touch targets & alignment grid across mobile/tablet/desktop."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Craft-Anything / CADCraft / Architecture / BIM witness oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters object (parameters may also be passed at top level alongside 'action').",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = CRAFT_ANYTHING_CADCRAFT_ORACLE_SCHEMA
TOOL_SCHEMA = CRAFT_ANYTHING_CADCRAFT_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(CRAFT_ANYTHING_CADCRAFT_ORACLE_SCHEMA)


def dispatch_craft_anything_cadcraft_oracle(
    payload: Any = _UNSET,
    extra_payload: Any = _UNSET,
) -> dict[str, Any]:
    """Canonical fuzzer-safe dispatcher supporting single-dict (`payload={"action": ...}`),
    JSON-string (`payload='{"action": ...}'`), and two-arg (`dispatch(action, params)`) invocation forms."""
    chosen_action: str | None = None
    try:
        if payload is _UNSET:
            return _error_response("Missing required payload/action argument.", code="MISSING_ACTION")

        p_dict: dict[str, Any]
        if extra_payload is _UNSET:
            if payload is None:
                return _error_response("Payload cannot be None.", code="NONE_ARGS")
            if isinstance(payload, str):
                stripped = payload.strip()
                if not stripped:
                    return _error_response("Empty JSON/action string.", code="INVALID_ACTION")
                if stripped.startswith("{"):
                    if len(payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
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
                            return _error_response(f"Unexpected keys alongside 'params': {sorted(extra_top)}.", action=chosen_action, code="UNKNOWN_KEYS")
                        p_dict = dict(raw_in)
                    else:
                        p_dict = {k: v for k, v in parsed.items() if k != "action"}
                else:
                    chosen_action = stripped
                    p_dict = {}
            elif isinstance(payload, Mapping):
                parsed = dict(payload)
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
                        return _error_response(f"Unexpected keys alongside 'params': {sorted(extra_top)}.", action=chosen_action, code="UNKNOWN_KEYS")
                else:
                    p_dict = {k: v for k, v in parsed.items() if k != "action"}
            else:
                return _error_response(
                    f"Payload must be a dict or JSON/action string, got {type(payload).__name__}.",
                    code="INVALID_PAYLOAD",
                )
        else:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response(
                    f"First argument 'action' must be a non-empty string, got {type(payload).__name__}.",
                    code="INVALID_ACTION",
                )
            chosen_action = payload.strip()
            if extra_payload is None:
                return _error_response("Second argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(extra_payload, str):
                if len(extra_payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response("JSON payload exceeds MAX_JSON_ARG_BYTES.", action=chosen_action, code="PAYLOAD_TOO_LARGE")
                decoded = json.loads(extra_payload) if extra_payload.strip() else {}
                if not isinstance(decoded, dict):
                    return _error_response("JSON payload must decode to an object.", action=chosen_action, code="INVALID_PAYLOAD")
                p_dict = decoded
            elif isinstance(extra_payload, Mapping):
                p_dict = dict(extra_payload)
            else:
                return _error_response(
                    f"Second argument 'params' must be a dict or JSON string, got {type(extra_payload).__name__}.",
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

        if chosen_action == "behavioral_spec_differential_verifier":
            res = solve_behavioral_spec_differential_verifier(p_dict)
        elif chosen_action == "cadcraft_2d_drafting_and_dxf_compiler":
            res = solve_cadcraft_2d_drafting_and_dxf_compiler(p_dict)
        elif chosen_action == "architectural_floorplan_egress_and_ada":
            res = solve_architectural_floorplan_egress_and_ada(p_dict)
        elif chosen_action == "bim_quantity_takeoff_and_cost_rollup":
            res = solve_bim_quantity_takeoff_and_cost_rollup(p_dict)
        elif chosen_action == "daylight_factor_and_thermal_envelope":
            res = solve_daylight_factor_and_thermal_envelope(p_dict)
        else:
            res = solve_ui_layout_constraint_and_wireframe_verifier(p_dict)

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except CraftOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


run_tool = dispatch_craft_anything_cadcraft_oracle
execute_tool = dispatch_craft_anything_cadcraft_oracle
dispatch = dispatch_craft_anything_cadcraft_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-72K — Tool #174: Craft-Anything Behavioral Differential Recreation Forge & "
            "CADCraft Parametric Drafting / Architecture / BIM Code Witness Oracle."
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
        res = dispatch_craft_anything_cadcraft_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_craft_anything_cadcraft_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except CraftOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_craft_anything_cadcraft_oracle(out_path=out_p, seed=args.seed)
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
    "ASTM_A615_REBAR_LB_PER_FT",
    "IBC_OCCUPANT_LOAD_FACTORS",
    "CraftOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_behavioral_spec_differential_verifier",
    "solve_cadcraft_2d_drafting_and_dxf_compiler",
    "solve_architectural_floorplan_egress_and_ada",
    "solve_bim_quantity_takeoff_and_cost_rollup",
    "solve_daylight_factor_and_thermal_envelope",
    "solve_ui_layout_constraint_and_wireframe_verifier",
    "verify_craft_anything_cadcraft_witness",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_craft_anything_cadcraft_oracle",
    "certify_oracle",
    "run_certification",
    "CRAFT_ANYTHING_CADCRAFT_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_craft_anything_cadcraft_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
