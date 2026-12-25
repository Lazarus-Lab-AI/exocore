#!/usr/bin/env python3
"""Wave-51E — Tool #147 / Super-Engine #101:
Exact Graph Treewidth Decomposition, Planarity Embedding & Explicit K_5 / K_{3,3}
Kuratowski Subdivision Witness Oracle
(`graph_treewidth_robertson_seymour_planar_kuratowski_oracle.py`).

100% deterministic, zero-fabrication structural graph theory oracle built purely on
Python stdlib + NumPy ONLY (ZERO SciPy, ZERO NetworkX, ZERO eval/exec/compile/
__import__/pickle/marshal/yaml/subprocess/network; strict fail-closed input & resource
caps; constant-time SHA-256 receipt sealing; strict RFC-8259 finite JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path; Owner-Sovereign
`base_weight_mutation == 0.0`).

Five Deep Deterministic Actions (Zero Stubs):
  1. `exact_treewidth_and_decomposition`:
     - Exact treewidth solver for graphs (or biconnected components) with n <= 16 via
       branch-and-bound / memoized elimination ordering with safe simplicial & degree-<=2
       reductions + MMD+ contraction pruning.
     - Tight Min-Degree, Min-Fill, and MCS triangulation upper bounds PLUS exact
       degeneracy, MMD+ (`least-c` & `min-d` edge-contraction), and clique lower bounds
       for graphs of any size up to cap.
     - Emits a valid Robertson-Seymour tree decomposition (T, {B_t}) and independently
       verifies ALL THREE axioms:
         (1) Vertex cover: union_t B_t == V
         (2) Edge cover: for every (u, v) in E, exists t with {u, v} <= B_t
         (3) Running intersection: for every v in V, {t : v in B_t} induces a
             connected subtree of T.

  2. `planarity_embedding_or_kuratowski_witness`:
     - Exact Demoucron-Malgrange-Pertuiset (DMP) planarity tester & facial embedding
       constructor on every biconnected component, glued across articulation points and
       connected components into a complete combinatorial rotation system.
     - ALWAYS produces an independently verified certificate:
       * PLANAR: explicit clockwise combinatorial rotation system around every vertex,
         independently verified by tracing every single directed half-edge face cycle
         and verifying exact per-component genus 0 AND global Euler's formula
         V - E + F == 1 + c!
       * NON-PLANAR: exact edge-minimal non-planar subgraph extraction yielding an
         independently verified explicit Kuratowski subdivision witness (K_5 or K_{3,3}:
         exact branch vertices + pairwise internally vertex-disjoint paths in G!).

  3. `chordal_peo_and_max_clique_mcs`:
     - Exact LexBFS and Maximum Cardinality Search (MCS) chordal recognition.
     - If CHORDAL: emits a verified Perfect Elimination Ordering (PEO), proving every
       vertex's later neighbors form a clique, plus exact maximum clique omega(G),
       exact optimal proper coloring proving chi(G) == omega(G), and exact treewidth
       tw(G) == omega(G) - 1.
     - If NON-CHORDAL: extracts and independently verifies an explicit induced
       chordless cycle (hole) C_k (k >= 4) with ZERO chords!

  4. `treewidth_dp_exact_mwis_and_3coloring`:
     - Converts a valid tree decomposition into an exact width-preserving Nice Tree
       Decomposition (LEAF, INTRODUCE, FORGET, JOIN) and independently verifies BOTH
       nice-structure axioms and all 3 Robertson-Seymour axioms.
     - Runs exact O(2^tw * n) dynamic programming for Maximum Weight Independent Set
       (MWIS) in exact rational (`Fraction`) arithmetic and exact O(k^(tw+1) * n)
       dynamic programming for k-coloring (decision, witness proper coloring, AND
       exact chromatic polynomial count P(G, k)!).
     - Cross-checks 100% against independent brute force on small graphs!

  5. `minor_contraction_and_biconnected_block_cut`:
     - Exact Tarjan biconnected components, articulation points (cut vertices), bridges
       (cut edges), and block-cut forest, independently verified by brute-force vertex
       and edge removal connectivity checks!
     - Exact edge-contraction / branch-set Robertson-Seymour graph-minor verifier
       (including optional isomorphism certification against target minors such as
       K_5, K_{3,3}, K_4, or arbitrary target graphs — verifying Petersen -> K_5 via
       the exact 5-edge spoke matching contraction!).
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "graph_treewidth_robertson_seymour_planar_kuratowski_oracle"
ORACLE_NAME = TOOL_NAME
MODULE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-51E"
TOOL_NUMBER = 147
ENGINE_NUMBER = 101
SUPER_ENGINE_NUMBER = 101
ENGINE_ID = "super_engine_101"
SCHEMA_VERSION = "exocore.graph_treewidth_planar_kuratowski.v1"
RECEIPT_SCHEMA_VERSION = "exocore.graph_treewidth_planar_kuratowski_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "graph_treewidth_planar_kuratowski_cert.json"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "exact_treewidth_and_decomposition",
    "planarity_embedding_or_kuratowski_witness",
    "chordal_peo_and_max_clique_mcs",
    "treewidth_dp_exact_mwis_and_3coloring",
    "minor_contraction_and_biconnected_block_cut",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 20
MAX_TOTAL_PARAM_NODES = 40_000
MAX_SAFE_MAGNITUDE = 1.0e12
MAX_SAFE_INT = 1_000_000_000

# Per-action combinatorial caps so fuzzer never hangs or OOMs
MAX_TREEWIDTH_NODES = 80
MAX_TREEWIDTH_EXACT_NODES = 16
MAX_TREEWIDTH_EDGES = 1_500
MAX_EXACT_TW_EXPANSIONS = 120_000

MAX_PLANAR_NODES = 120
MAX_PLANAR_EDGES = 2_000

MAX_CHORDAL_NODES = 200
MAX_CHORDAL_EDGES = 4_000

MAX_TW_DP_NODES = 60
MAX_TW_DP_EDGES = 1_000
MAX_TW_DP_MWIS_WIDTH = 14
MAX_TW_DP_MAX_K = 8
MAX_TW_DP_COLOR_STATES = 200_000

MAX_MINOR_NODES = 150
MAX_MINOR_EDGES = 3_000

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "base_weight_mutation": 0.0,
    "read_only_telemetry": True,
    "network_io_disabled": True,
    "dynamic_code_exec_disabled": True,
    "strict_finite_json": True,
}

_SENSITIVE_PATH_FRAGMENTS: tuple[str, ...] = (
    "/etc/",
    "/proc/",
    "/sys/",
    "/dev/",
    "/var/root",
    "/private/etc",
    "/.ssh/",
)


class GraphOracleError(ValueError):
    """Fail-closed validation or combinatorial cap error."""


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------

GRAPH_TREEWIDTH_PLANAR_KURATOWSKI_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave-51E Tool #147 / Super-Engine #101: "
            "Exact Graph Treewidth Decomposition (Robertson-Seymour 3-axiom verified), "
            "Exact Planarity Combinatorial Rotation System (Euler V-E+F=1+c half-edge verified) "
            "& Explicit Kuratowski K_5/K_{3,3} Subdivision Witness Extractor, "
            "LexBFS/MCS Chordal PEO & Induced Hole Refutation, "
            "Exact Nice-Tree-Decomposition DP for MWIS & k-Coloring / Chromatic Count, "
            "and Exact Tarjan Biconnected Block-Cut & Graph-Minor Contraction Verifier "
            "(pure stdlib + NumPy ONLY; strict finite allow_nan=False JSON; "
            "Owner-Sovereign base_weight_mutation == 0.0)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Structural graph theory oracle action to execute (alias: `mode`).",
                },
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Alias for `action`.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: "
                        "`exact_treewidth_and_decomposition` -> {preset?, num_nodes?, edges?, exact_cutoff?}; "
                        "`planarity_embedding_or_kuratowski_witness` -> {preset?, num_nodes?, edges?}; "
                        "`chordal_peo_and_max_clique_mcs` -> {preset?, num_nodes?, edges?, algorithm?}; "
                        "`treewidth_dp_exact_mwis_and_3coloring` -> {preset?, num_nodes?, edges?, weights?, "
                        "k?, solve_mwis?, solve_coloring?, verify_brute_force?}; "
                        "`minor_contraction_and_biconnected_block_cut` -> {preset?, num_nodes?, edges?, "
                        "contraction_edges?, delete_edges?, delete_vertices?, branch_sets?, target_minor?}."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

TOOL_SCHEMA = GRAPH_TREEWIDTH_PLANAR_KURATOWSKI_SCHEMA
OPENAI_TOOL_SCHEMA = GRAPH_TREEWIDTH_PLANAR_KURATOWSKI_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(GRAPH_TREEWIDTH_PLANAR_KURATOWSKI_SCHEMA)


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


# ---------------------------------------------------------------------------
# Strict Finite JSON, Exact Fraction Helpers & Fail-Closed Input Guards
# ---------------------------------------------------------------------------

def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _sanitize_strict_json(obj: Any, _depth: int = 0) -> Any:
    if _depth > 32:
        raise GraphOracleError("Output exceeded maximum JSON nesting depth.")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, Fraction):
        val = float(obj)
        if not math.isfinite(val):
            raise GraphOracleError("Non-finite Fraction conversion in output.")
        return val
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise GraphOracleError(f"Non-finite float {val!r} rejected for strict JSON.")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_strict_json(x, _depth + 1) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_sanitize_strict_json(x, _depth + 1) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return [_sanitize_strict_json(x, _depth + 1) for x in sorted(obj)]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out[str(k)] = _sanitize_strict_json(v, _depth + 1)
        return out
    raise GraphOracleError(f"Unsupported type in strict JSON output: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_strict_json(obj)
    return json.dumps(clean, sort_keys=True, allow_nan=False, indent=indent)


def _check_input_tree(obj: Any) -> None:
    """Iterative fail-closed structural & finiteness guard against deep/huge/NaN payloads."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_NESTING_DEPTH:
            raise GraphOracleError(f"Input nesting depth exceeded {MAX_NESTING_DEPTH}.")
        nodes += 1
        if nodes > MAX_TOTAL_PARAM_NODES:
            raise GraphOracleError(f"Input node count exceeded {MAX_TOTAL_PARAM_NODES}.")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > MAX_SAFE_INT:
                raise GraphOracleError(f"Integer magnitude exceeded {MAX_SAFE_INT}.")
            continue
        if isinstance(cur, (float, np.floating)):
            fv = float(cur)
            if not math.isfinite(fv):
                raise GraphOracleError("Non-finite float (NaN/Inf) rejected.")
            if abs(fv) > MAX_SAFE_MAGNITUDE:
                raise GraphOracleError(f"Float magnitude exceeded {MAX_SAFE_MAGNITUDE}.")
            continue
        if isinstance(cur, str):
            if "\x00" in cur:
                raise GraphOracleError("NUL byte in string rejected.")
            if len(cur) > MAX_STRING_LEN:
                raise GraphOracleError(f"String length exceeded {MAX_STRING_LEN}.")
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_TOTAL_PARAM_NODES:
                raise GraphOracleError("Sequence exceeds maximum allowed length.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_TOTAL_PARAM_NODES:
                raise GraphOracleError("Mapping exceeds maximum allowed size.")
            for k, v in cur.items():
                if not isinstance(k, (str, int)):
                    raise GraphOracleError(f"Invalid mapping key type: {type(k).__name__}")
                stack.append((k, depth + 1))
                stack.append((v, depth + 1))
            continue
        raise GraphOracleError(f"Unsupported input type: {type(cur).__name__}")


def _to_exact_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise GraphOracleError(f"'{name}' must be an integer, got {type(val).__name__}.")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise GraphOracleError(f"'{name}' must be >= {min_val}, got {iv}.")
    if max_val is not None and iv > max_val:
        raise GraphOracleError(f"'{name}' must be <= {max_val}, got {iv}.")
    return iv


def _to_exact_fraction(val: Any, name: str) -> Fraction:
    if isinstance(val, bool):
        raise GraphOracleError(f"'{name}' must be numeric/rational, got bool.")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if abs(iv) > MAX_SAFE_INT:
            raise GraphOracleError(f"'{name}' integer magnitude exceeded {MAX_SAFE_INT}.")
        return Fraction(iv, 1)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            raise GraphOracleError(f"'{name}' must be finite, got {fv!r}.")
        if abs(fv) > MAX_SAFE_MAGNITUDE:
            raise GraphOracleError(f"'{name}' magnitude exceeded {MAX_SAFE_MAGNITUDE}.")
        return Fraction(fv).limit_denominator(1_000_000)
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 64:
            raise GraphOracleError(f"'{name}' invalid rational string.")
        try:
            f = Fraction(s)
        except (ValueError, ZeroDivisionError) as exc:
            raise GraphOracleError(f"'{name}' invalid rational literal {s!r}: {exc}") from exc
        if abs(float(f)) > MAX_SAFE_MAGNITUDE:
            raise GraphOracleError(f"'{name}' magnitude exceeded {MAX_SAFE_MAGNITUDE}.")
        return f
    raise GraphOracleError(f"'{name}' must be numeric/rational, got {type(val).__name__}.")


def _frac_str(f: Fraction) -> str:
    return f"{f.numerator}" if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _validate_safe_out_path(path: Path) -> Path:
    s = str(path)
    if "\x00" in s:
        raise GraphOracleError("NUL byte in output path rejected.")
    resolved = path.resolve()
    rs = str(resolved)
    for frag in _SENSITIVE_PATH_FRAGMENTS:
        if frag in rs:
            raise GraphOracleError(f"Refusing to write to sensitive path fragment: {frag}")
    return resolved


def _finalize_ok(action: str, body: dict[str, Any], start_t: float) -> dict[str, Any]:
    elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 4)
    out: dict[str, Any] = {
        "ok": True,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "mode": action,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "elapsed_ms": elapsed_ms,
    }
    out.update(body)
    clean = _sanitize_strict_json(out)
    json.dumps(clean, sort_keys=True, allow_nan=False)
    return clean


def _finalize_error(
    message: str,
    *,
    action: str | None = None,
    error_code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "mode": action,
        "error_code": error_code,
        "error": _truncate_err(message),
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    clean = _sanitize_strict_json(out)
    json.dumps(clean, sort_keys=True, allow_nan=False)
    return clean


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_strict_json(payload)
    payload_bytes = json.dumps(clean_payload, sort_keys=True, allow_nan=False).encode("utf-8")
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_name": TOOL_NAME,
        "module": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "version": MODULE_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": clean_payload,
        "payload_sha256": payload_sha256,
    }
    receipt_body = json.dumps(receipt, sort_keys=True, allow_nan=False).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(receipt_body).hexdigest()
    return _sanitize_strict_json(receipt)


def verify_graph_treewidth_planar_kuratowski_receipt(
    path_or_doc: Path | str | Mapping[str, Any],
) -> dict[str, Any]:
    """Verify tamper-evident canonical SHA-256 hashes of a certification receipt."""
    try:
        if isinstance(path_or_doc, Mapping):
            doc = dict(path_or_doc)
        else:
            p = Path(path_or_doc)
            if not p.is_file():
                return {"valid": False, "error": f"Receipt file not found: {p}"}
            doc = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return {"valid": False, "error": "Receipt root must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {
                "valid": False,
                "error": f"Unexpected receipt schema_version: {doc.get('schema_version')!r}",
            }
        payload = doc.get("payload")
        if not isinstance(payload, dict):
            return {"valid": False, "error": "Receipt missing payload object."}
        stored_payload_sha = str(doc.get("payload_sha256", ""))
        stored_receipt_sha = str(doc.get("receipt_sha256", ""))

        recomputed_payload_sha = hashlib.sha256(
            json.dumps(_sanitize_strict_json(payload), sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest()
        doc_no_sig = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        recomputed_receipt_sha = hashlib.sha256(
            json.dumps(_sanitize_strict_json(doc_no_sig), sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest()

        payload_match = hmac.compare_digest(stored_payload_sha, recomputed_payload_sha)
        receipt_match = hmac.compare_digest(stored_receipt_sha, recomputed_receipt_sha)
        return {
            "valid": bool(payload_match and receipt_match),
            "payload_sha256_match": bool(payload_match),
            "receipt_sha256_match": bool(receipt_match),
            "payload_sha256": recomputed_payload_sha,
            "receipt_sha256": recomputed_receipt_sha,
            "all_invariants_passed": bool(payload.get("all_invariants_passed", False)),
            "invariants_passed": payload.get("invariants_passed"),
            "invariants_total": payload.get("invariants_total"),
        }
    except Exception as exc:
        return {"valid": False, "error": _truncate_err(f"{type(exc).__name__}: {exc}")}


# ---------------------------------------------------------------------------
# Graph Normalization & Canonical Presets
# ---------------------------------------------------------------------------

def _parse_undirected_graph(
    num_nodes_raw: Any,
    edges_raw: Any,
    *,
    max_nodes: int,
    max_edges: int,
) -> tuple[int, list[tuple[int, int]], list[list[int]], dict[str, int]]:
    num_nodes = _to_exact_int(num_nodes_raw, "num_nodes", min_val=1, max_val=max_nodes)
    if edges_raw is None:
        edges_raw = []
    if not isinstance(edges_raw, (list, tuple)):
        raise GraphOracleError("'edges' must be a list of [u, v] pairs or {u, v} objects.")
    if len(edges_raw) > max_edges:
        raise GraphOracleError(f"Edge count {len(edges_raw)} exceeds cap {max_edges}.")

    seen: set[tuple[int, int]] = set()
    self_loops = 0
    duplicates = 0
    for idx, item in enumerate(edges_raw):
        if isinstance(item, Mapping):
            u = _to_exact_int(item.get("u"), f"edges[{idx}].u", min_val=0, max_val=num_nodes - 1)
            v = _to_exact_int(item.get("v"), f"edges[{idx}].v", min_val=0, max_val=num_nodes - 1)
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            u = _to_exact_int(item[0], f"edges[{idx}][0]", min_val=0, max_val=num_nodes - 1)
            v = _to_exact_int(item[1], f"edges[{idx}][1]", min_val=0, max_val=num_nodes - 1)
        else:
            raise GraphOracleError(f"edges[{idx}] must be [u, v] or {{u, v}}.")
        if u == v:
            self_loops += 1
            continue
        e = (u, v) if u < v else (v, u)
        if e in seen:
            duplicates += 1
            continue
        seen.add(e)

    edges = sorted(seen)
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    meta = {
        "self_loops_removed": self_loops,
        "parallel_edges_removed": duplicates,
    }
    return num_nodes, edges, adj, meta


def _connected_components(num_nodes: int, adj: Sequence[Sequence[int]]) -> list[list[int]]:
    visited = [False] * num_nodes
    comps: list[list[int]] = []
    for s in range(num_nodes):
        if visited[s]:
            continue
        comp: list[int] = []
        q: deque[int] = deque([s])
        visited[s] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comp.sort()
        comps.append(comp)
    return comps


def _build_grid_edges(rows: int, cols: int) -> tuple[int, list[list[int]]]:
    edges: list[list[int]] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                edges.append([u, u + 1])
            if r + 1 < rows:
                edges.append([u, u + cols])
    return rows * cols, edges


def _build_complete_edges(n: int) -> list[list[int]]:
    return [[i, j] for i in range(n) for j in range(i + 1, n)]


def _build_petersen_edges() -> list[list[int]]:
    # Outer 5-cycle 0-1-2-3-4-0, inner 5-star 5-7-9-6-8-5, spokes (i, i+5)
    edges: list[list[int]] = []
    for i in range(5):
        edges.append([i, (i + 1) % 5])
        edges.append([5 + i, 5 + (i + 2) % 5])
        edges.append([i, 5 + i])
    return edges


def _build_icosahedron_edges() -> list[list[int]]:
    # Standard 12-vertex, 30-edge icosahedron:
    # North pole 0, upper ring 1..5, lower ring 6..10, south pole 11
    edges: list[list[int]] = []
    for i in range(5):
        u_up = 1 + i
        u_up_next = 1 + (i + 1) % 5
        u_lo = 6 + i
        u_lo_next = 6 + (i + 1) % 5
        edges.append([0, u_up])
        edges.append([u_up, u_up_next])
        edges.append([u_up, u_lo])
        edges.append([u_up_next, u_lo])
        edges.append([u_lo, u_lo_next])
        edges.append([11, u_lo])
    return edges


def _build_dodecahedron_edges() -> list[list[int]]:
    # Standard 20-vertex, 30-edge dodecahedron:
    # Outer 5-cycle 0..4, spokes to 5..9, alternating 10-cycle 5-10-6-11-7-12-8-13-9-14-5,
    # spokes 10..14 to inner 5-cycle 15..19
    edges: list[list[int]] = []
    for i in range(5):
        edges.append([i, (i + 1) % 5])
        edges.append([i, 5 + i])
        edges.append([5 + i, 10 + i])
        edges.append([10 + i, 5 + (i + 1) % 5])
        edges.append([10 + i, 15 + i])
        edges.append([15 + i, 15 + (i + 1) % 5])
    return edges


def _canonical_graph_presets() -> dict[str, dict[str, Any]]:
    g3_n, g3_e = _build_grid_edges(3, 3)
    g4_n, g4_e = _build_grid_edges(4, 4)
    g5_n, g5_e = _build_grid_edges(5, 5)
    return {
        "tree_8": {
            "num_nodes": 8,
            "edges": [[0, 1], [0, 2], [1, 3], [1, 4], [2, 5], [2, 6], [6, 7]],
            "weights": [5, 3, 4, 6, 2, 7, 1, 8],
        },
        "cycle_5": {
            "num_nodes": 5,
            "edges": [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]],
            "weights": [4, 7, 3, 6, 5],
        },
        "cycle_6": {
            "num_nodes": 6,
            "edges": [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]],
            "weights": [2, 5, 3, 8, 4, 6],
        },
        "k4": {
            "num_nodes": 4,
            "edges": _build_complete_edges(4),
            "weights": [3, 9, 4, 7],
        },
        "k5": {
            "num_nodes": 5,
            "edges": _build_complete_edges(5),
            "weights": [2, 5, 11, 3, 7],
        },
        "k6": {
            "num_nodes": 6,
            "edges": _build_complete_edges(6),
            "weights": [1, 2, 3, 4, 5, 6],
        },
        "k33": {
            "num_nodes": 6,
            "edges": [[i, 3 + j] for i in range(3) for j in range(3)],
            "weights": [4, 5, 6, 3, 8, 2],
        },
        "grid_3x3": {
            "num_nodes": g3_n,
            "edges": g3_e,
            "weights": [5, 2, 6, 3, 9, 4, 7, 1, 8],
        },
        "grid_4x4": {
            "num_nodes": g4_n,
            "edges": g4_e,
        },
        "grid_5x5": {
            "num_nodes": g5_n,
            "edges": g5_e,
        },
        "petersen": {
            "num_nodes": 10,
            "edges": _build_petersen_edges(),
            "weights": [6, 3, 5, 4, 7, 8, 2, 9, 1, 5],
            "contraction_edges": [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]],
            "target_minor": "K5",
        },
        "cube": {
            "num_nodes": 8,
            "edges": [
                [0, 1], [1, 2], [2, 3], [3, 0],
                [4, 5], [5, 6], [6, 7], [7, 4],
                [0, 4], [1, 5], [2, 6], [3, 7],
            ],
            "weights": [3, 5, 2, 7, 6, 1, 8, 4],
        },
        "octahedron": {
            "num_nodes": 6,
            "edges": [
                [0, 2], [0, 3], [0, 4], [0, 5],
                [1, 2], [1, 3], [1, 4], [1, 5],
                [2, 3], [3, 4], [4, 5], [5, 2],
            ],
            "weights": [5, 4, 7, 2, 8, 3],
        },
        "icosahedron": {
            "num_nodes": 12,
            "edges": _build_icosahedron_edges(),
        },
        "dodecahedron": {
            "num_nodes": 20,
            "edges": _build_dodecahedron_edges(),
        },
        "subdivided_k33": {
            "num_nodes": 11,
            "edges": [
                # K_{3,3} on {0,1,2} x {3,4,5} with 3 edges subdivided + 2 extra planar ears
                [0, 6], [6, 3],
                [0, 4],
                [0, 5],
                [1, 3],
                [1, 7], [7, 8], [8, 4],
                [1, 5],
                [2, 3],
                [2, 4],
                [2, 9], [9, 5],
                [0, 10], [10, 6],  # extra planar triangle attached to subdivided edge
            ],
        },
        "subdivided_k5": {
            "num_nodes": 10,
            "edges": [
                # K_5 on {0,1,2,3,4} with 3 edges subdivided + 2 extra ear edges
                [0, 5], [5, 1],
                [0, 2], [0, 3], [0, 4],
                [1, 2],
                [1, 6], [6, 7], [7, 3],
                [1, 4],
                [2, 3],
                [2, 8], [8, 4],
                [3, 4],
                [4, 9], [9, 8],
            ],
        },
        "chordal_triangulated_9": {
            "num_nodes": 9,
            "edges": [
                # Central K_4 {0,1,2,3}, attached K_3 {1,2,4}, {2,3,5}, {0,3,6},
                # and simplicial leaves {4,7}, {5,8}, {4,5}? No, keep strictly chordal!
                [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3],
                [1, 4], [2, 4],
                [2, 5], [3, 5],
                [0, 6], [3, 6],
                [1, 7], [4, 7],
                [5, 8],
            ],
            "weights": [4, 3, 5, 2, 7, 8, 6, 9, 5],
        },
        "articulated_blocks_11": {
            "num_nodes": 11,
            "edges": [
                # Block 0: K_4 on {0,1,2,3}
                [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3],
                # Block 1: bridge (3, 4)
                [3, 4],
                # Block 2: 4-cycle {4, 5, 6, 7}
                [4, 5], [5, 6], [6, 7], [7, 4],
                # Block 3: triangle {6, 8, 9}
                [6, 8], [8, 9], [9, 6],
                # Block 4: bridge (9, 10)
                [9, 10],
            ],
            "weights": [5, 3, 4, 2, -1, 7, 6, 8, 4, 3, 9],
        },
        "disconnected_planar_10": {
            "num_nodes": 10,
            "edges": [
                # Comp 0: K_4 on {0,1,2,3}
                [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3],
                # Comp 1: triangle {4,5,6} + bridge (6,7) + pendant (7,8)
                [4, 5], [5, 6], [6, 4], [6, 7], [7, 8],
                # Comp 2: isolated vertex 9
            ],
        },
    }


# ===========================================================================
# CORE PRIMITIVE: TARJAN BICONNECTED COMPONENTS, ARTICULATION POINTS & BRIDGES
# ===========================================================================

def compute_biconnected_components(
    num_nodes: int,
    adj: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Exact Tarjan biconnected components, articulation points, bridges & block-cut tree."""
    disc = [-1] * num_nodes
    low = [0] * num_nodes
    parent = [-1] * num_nodes
    timer = 0
    edge_stack: list[tuple[int, int]] = []
    raw_blocks: list[list[tuple[int, int]]] = []
    art_points_set: set[int] = set()
    bridges_set: set[tuple[int, int]] = set()

    # Iterative DFS to avoid Python recursion limits on long paths
    for start in range(num_nodes):
        if disc[start] != -1:
            continue
        disc[start] = low[start] = timer
        timer += 1
        root_children = 0
        # Stack frames: (u, iter_index)
        stack: list[list[int]] = [[start, 0]]
        while stack:
            frame = stack[-1]
            u = frame[0]
            idx = frame[1]
            nbrs = adj[u]
            if idx < len(nbrs):
                v = nbrs[idx]
                frame[1] = idx + 1
                if disc[v] == -1:
                    parent[v] = u
                    if u == start:
                        root_children += 1
                    disc[v] = low[v] = timer
                    timer += 1
                    e = (u, v) if u < v else (v, u)
                    edge_stack.append(e)
                    stack.append([v, 0])
                elif v != parent[u] and disc[v] < disc[u]:
                    low[u] = min(low[u], disc[v])
                    e = (u, v) if u < v else (v, u)
                    edge_stack.append(e)
            else:
                stack.pop()
                p = parent[u]
                if p != -1:
                    low[p] = min(low[p], low[u])
                    if low[u] > disc[p]:
                        be = (p, u) if p < u else (u, p)
                        bridges_set.add(be)
                    if (p != start and low[u] >= disc[p]) or (p == start and root_children >= 2):
                        if p != start:
                            art_points_set.add(p)
                    if low[u] >= disc[p]:
                        target_e = (p, u) if p < u else (u, p)
                        blk: list[tuple[int, int]] = []
                        while edge_stack:
                            top_e = edge_stack.pop()
                            blk.append(top_e)
                            if top_e == target_e:
                                break
                        raw_blocks.append(sorted(blk))
                else:
                    if root_children >= 2:
                        art_points_set.add(start)

    # Sort blocks deterministically
    blocks_info: list[dict[str, Any]] = []
    parsed_blocks: list[tuple[list[int], list[tuple[int, int]]]] = []
    for blk_edges in raw_blocks:
        verts_set: set[int] = set()
        for u, v in blk_edges:
            verts_set.add(u)
            verts_set.add(v)
        parsed_blocks.append((sorted(verts_set), sorted(blk_edges)))
    parsed_blocks.sort(key=lambda item: (item[0], item[1]))

    for bid, (verts, bedges) in enumerate(parsed_blocks):
        blocks_info.append({
            "block_id": bid,
            "vertices": verts,
            "edges": [[u, v] for u, v in bedges],
            "num_vertices": len(verts),
            "num_edges": len(bedges),
            "is_bridge": len(bedges) == 1,
        })

    art_points = sorted(art_points_set)
    bridges = [[u, v] for u, v in sorted(bridges_set)]

    # Build block-cut forest: edges between ("B", bid) and ("A", v)
    block_cut_edges: list[dict[str, Any]] = []
    art_lookup = set(art_points)
    for blk in blocks_info:
        bid = blk["block_id"]
        for v in blk["vertices"]:
            if v in art_lookup:
                block_cut_edges.append({"block_id": bid, "articulation_vertex": v})

    isolated_vertices = [v for v in range(num_nodes) if len(adj[v]) == 0]
    comps = _connected_components(num_nodes, adj)

    return {
        "connected_components": comps,
        "num_connected_components": len(comps),
        "isolated_vertices": isolated_vertices,
        "biconnected_components": blocks_info,
        "num_biconnected_components": len(blocks_info),
        "articulation_points": art_points,
        "bridges": bridges,
        "block_cut_tree_edges": block_cut_edges,
    }


def verify_tarjan_biconnected_outputs(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    adj: Sequence[Sequence[int]],
    tarjan_res: Mapping[str, Any],
) -> dict[str, Any]:
    """Independently verify articulation points, bridges, edge partition, and block-cut acyclicity."""
    base_comps = len(_connected_components(num_nodes, adj))

    # 1. Brute-force verify every vertex for articulation status
    verified_art: list[int] = []
    for removed in range(num_nodes):
        if len(adj[removed]) < 2:
            continue
        visited = [False] * num_nodes
        visited[removed] = True
        c_cnt = 0
        for s in range(num_nodes):
            if visited[s]:
                continue
            c_cnt += 1
            q: deque[int] = deque([s])
            visited[s] = True
            while q:
                u = q.popleft()
                for w in adj[u]:
                    if not visited[w]:
                        visited[w] = True
                        q.append(w)
        if c_cnt > base_comps:
            verified_art.append(removed)
    art_exact_match = verified_art == list(tarjan_res["articulation_points"])

    # 2. Brute-force verify every edge for bridge status
    verified_bridges: list[list[int]] = []
    for eu, ev in edges:
        visited = [False] * num_nodes
        visited[eu] = True
        q = deque([eu])
        reached = False
        while q:
            u = q.popleft()
            if u == ev:
                reached = True
                break
            for w in adj[u]:
                if (u == eu and w == ev) or (u == ev and w == eu):
                    continue
                if not visited[w]:
                    visited[w] = True
                    q.append(w)
        if not reached:
            verified_bridges.append([eu, ev])
    bridges_exact_match = verified_bridges == list(tarjan_res["bridges"])

    # 3. Verify exact partition of edges across biconnected components & internal 2-connectivity
    edge_counts: dict[tuple[int, int], int] = {e: 0 for e in edges}
    all_blocks_2connected = True
    for blk in tarjan_res["biconnected_components"]:
        bverts = blk["vertices"]
        bedges = [(int(e[0]), int(e[1])) for e in blk["edges"]]
        for e in bedges:
            ce = (e[0], e[1]) if e[0] < e[1] else (e[1], e[0])
            if ce not in edge_counts:
                all_blocks_2connected = False
            else:
                edge_counts[ce] += 1
        if len(bverts) >= 3:
            idx_map = {v: i for i, v in enumerate(bverts)}
            bn = len(bverts)
            badj: list[list[int]] = [[] for _ in range(bn)]
            for u, v in bedges:
                badj[idx_map[u]].append(idx_map[v])
                badj[idx_map[v]].append(idx_map[u])
            # Check no cut vertex inside block
            for rem in range(bn):
                vis = [False] * bn
                vis[rem] = True
                st = 0 if rem != 0 else 1
                q = deque([st])
                vis[st] = True
                seen_n = 1
                while q:
                    x = q.popleft()
                    for y in badj[x]:
                        if not vis[y]:
                            vis[y] = True
                            seen_n += 1
                            q.append(y)
                if seen_n != bn - 1:
                    all_blocks_2connected = False
                    break
    edge_partition_exact = all(c == 1 for c in edge_counts.values())

    # 4. Verify block-cut graph is acyclic (a forest)
    bc_adj: dict[str, list[str]] = {}
    for bce in tarjan_res["block_cut_tree_edges"]:
        bn_id = f"B{bce['block_id']}"
        an_id = f"A{bce['articulation_vertex']}"
        bc_adj.setdefault(bn_id, []).append(an_id)
        bc_adj.setdefault(an_id, []).append(bn_id)
    bc_acyclic = True
    bc_vis: set[str] = set()
    for node in bc_adj:
        if node in bc_vis:
            continue
        q_bc: deque[tuple[str, str | None]] = deque([(node, None)])
        bc_vis.add(node)
        while q_bc:
            cur, par = q_bc.popleft()
            for nxt in bc_adj[cur]:
                if nxt == par:
                    continue
                if nxt in bc_vis:
                    bc_acyclic = False
                    break
                bc_vis.add(nxt)
                q_bc.append((nxt, cur))
            if not bc_acyclic:
                break

    all_ok = bool(art_exact_match and bridges_exact_match and edge_partition_exact and all_blocks_2connected and bc_acyclic)
    return {
        "articulation_points_brute_force_verified": art_exact_match,
        "bridges_brute_force_verified": bridges_exact_match,
        "edge_partition_exact": edge_partition_exact,
        "all_blocks_internally_2connected": all_blocks_2connected,
        "block_cut_graph_is_forest": bc_acyclic,
        "verified": all_ok,
    }


# ===========================================================================
# ACTION 1: EXACT TREEWIDTH & ROBERTSON-SEYMOUR TREE DECOMPOSITION
# ===========================================================================

def verify_tree_decomposition(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    bags: Sequence[Sequence[int]],
    tree_edges: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    """Independently verify ALL THREE Robertson-Seymour axioms + tree structure + exact width."""
    num_bags = len(bags)
    if num_bags == 0:
        return {
            "is_valid_tree": False,
            "axiom1_vertex_cover": False,
            "axiom2_edge_cover": False,
            "axiom3_running_intersection": False,
            "all_axioms_verified": False,
            "verified_width": -1,
        }

    # Check tree structure (connected, acyclic, |E(T)| == |V(T)| - 1)
    t_adj: list[list[int]] = [[] for _ in range(num_bags)]
    seen_te: set[tuple[int, int]] = set()
    tree_ok = len(tree_edges) == num_bags - 1
    for a, b in tree_edges:
        if not (0 <= a < num_bags and 0 <= b < num_bags) or a == b:
            tree_ok = False
            break
        ke = (a, b) if a < b else (b, a)
        if ke in seen_te:
            tree_ok = False
            break
        seen_te.add(ke)
        t_adj[a].append(b)
        t_adj[b].append(a)

    if tree_ok:
        vis = [False] * num_bags
        q: deque[int] = deque([0])
        vis[0] = True
        cnt = 0
        while q:
            u = q.popleft()
            cnt += 1
            for w in t_adj[u]:
                if not vis[w]:
                    vis[w] = True
                    q.append(w)
        if cnt != num_bags:
            tree_ok = False

    # Build bag sets and vertex -> bag list
    bag_sets: list[set[int]] = []
    vertex_bags: list[list[int]] = [[] for _ in range(num_nodes)]
    valid_vertices = True
    for tid, bag in enumerate(bags):
        bset: set[int] = set()
        for v in bag:
            if not (0 <= v < num_nodes):
                valid_vertices = False
            else:
                bset.add(v)
        bag_sets.append(bset)
        for v in bset:
            vertex_bags[v].append(tid)

    # Axiom 1: Vertex cover union_t B_t == V
    covered_vertices = set().union(*bag_sets) if bag_sets else set()
    axiom1 = bool(valid_vertices and covered_vertices == set(range(num_nodes)))

    # Axiom 2: Edge cover
    missing_edges: list[list[int]] = []
    for u, v in edges:
        found = False
        # Iterate over bags of smaller occurrence list
        cand_bags = vertex_bags[u] if len(vertex_bags[u]) <= len(vertex_bags[v]) else vertex_bags[v]
        for tid in cand_bags:
            if u in bag_sets[tid] and v in bag_sets[tid]:
                found = True
                break
        if not found:
            missing_edges.append([u, v])
    axiom2 = len(missing_edges) == 0

    # Axiom 3: Running intersection property (every T_v is a connected subtree of T)
    disconnected_vertices: list[int] = []
    if tree_ok and axiom1:
        for v in range(num_nodes):
            tv = vertex_bags[v]
            if not tv:
                disconnected_vertices.append(v)
                continue
            tv_set = set(tv)
            q_v: deque[int] = deque([tv[0]])
            seen_v = {tv[0]}
            while q_v:
                cur = q_v.popleft()
                for nxt in t_adj[cur]:
                    if nxt in tv_set and nxt not in seen_v:
                        seen_v.add(nxt)
                        q_v.append(nxt)
            if len(seen_v) != len(tv_set):
                disconnected_vertices.append(v)
    axiom3 = bool(tree_ok and axiom1 and len(disconnected_vertices) == 0)

    width = max((len(bs) for bs in bag_sets), default=0) - 1
    if width < 0:
        width = 0

    return {
        "is_valid_tree": tree_ok,
        "axiom1_vertex_cover": axiom1,
        "axiom2_edge_cover": axiom2,
        "axiom3_running_intersection": axiom3,
        "missing_edges_count": len(missing_edges),
        "disconnected_running_intersection_vertices": disconnected_vertices,
        "verified_width": width,
        "num_bags": num_bags,
        "all_axioms_verified": bool(tree_ok and axiom1 and axiom2 and axiom3),
    }


def _tree_decomposition_from_elimination_order(
    num_nodes: int,
    adj: Sequence[Sequence[int]],
    order: Sequence[int],
    *,
    prune_redundant: bool = True,
) -> tuple[list[list[int]], list[tuple[int, int]], int]:
    """Build a valid Robertson-Seymour tree decomposition from an elimination ordering."""
    n = num_nodes
    pos = [0] * n
    for idx, v in enumerate(order):
        pos[v] = idx

    # Simulate elimination using bitmasks
    cur_adj = [0] * n
    for u in range(n):
        m = 0
        for v in adj[u]:
            m |= 1 << v
        cur_adj[u] = m

    raw_bags: list[set[int]] = []
    parent_bag: list[int] = [-1] * n
    remaining = (1 << n) - 1

    for idx, v in enumerate(order):
        remaining &= ~(1 << v)
        nbrs_mask = cur_adj[v] & remaining
        bag_set = {v}
        # Collect neighbors and fill clique
        nbr_list: list[int] = []
        mm = nbrs_mask
        while mm:
            lsb = mm & -mm
            w = lsb.bit_length() - 1
            nbr_list.append(w)
            bag_set.add(w)
            mm ^= lsb
        for w in nbr_list:
            cur_adj[w] = (cur_adj[w] | (nbrs_mask & ~(1 << w))) & ~(1 << v)
        raw_bags.append(bag_set)
        if nbr_list:
            earliest_idx = min(pos[w] for w in nbr_list)
            parent_bag[idx] = earliest_idx
        else:
            parent_bag[idx] = -1

    # Connect root bags of disconnected components into a single tree
    roots = [i for i in range(n) if parent_bag[i] == -1]
    for r_idx in range(len(roots) - 1):
        parent_bag[roots[r_idx]] = roots[-1]

    # Build adjacency of the elimination bag tree
    t_adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for i in range(n):
        p = parent_bag[i]
        if p != -1:
            t_adj[i].add(p)
            t_adj[p].add(i)

    active_bags: dict[int, set[int]] = {i: raw_bags[i] for i in range(n)}

    # Contract redundant bags B_a <= B_b along tree edges
    if prune_redundant and n > 1:
        changed = True
        while changed and len(active_bags) > 1:
            changed = False
            for a in list(active_bags.keys()):
                if a not in active_bags:
                    continue
                for b in list(t_adj[a]):
                    if b in active_bags and active_bags[a].issubset(active_bags[b]):
                        # Contract a into b
                        for nb in list(t_adj[a]):
                            if nb == b:
                                continue
                            t_adj[nb].discard(a)
                            t_adj[nb].add(b)
                            t_adj[b].add(nb)
                        t_adj[b].discard(a)
                        del t_adj[a]
                        del active_bags[a]
                        changed = True
                        break

    # Relabel surviving bags 0..k-1
    surviving = sorted(active_bags.keys())
    remap = {old: new for new, old in enumerate(surviving)}
    bags = [sorted(active_bags[old]) for old in surviving]
    tree_edges_set: set[tuple[int, int]] = set()
    for old_u in surviving:
        nu = remap[old_u]
        for old_v in t_adj[old_u]:
            if old_v in remap:
                nv = remap[old_v]
                if nu < nv:
                    tree_edges_set.add((nu, nv))
    tree_edges = sorted(tree_edges_set)
    width = max((len(b) for b in bags), default=1) - 1
    return bags, tree_edges, width


def _elimination_order_width(num_nodes: int, adj_masks: Sequence[int], order: Sequence[int]) -> int:
    cur = list(adj_masks)
    rem = (1 << num_nodes) - 1
    max_deg = 0
    for v in order:
        rem &= ~(1 << v)
        nbrs = cur[v] & rem
        deg = nbrs.bit_count()
        if deg > max_deg:
            max_deg = deg
        mm = nbrs
        while mm:
            lsb = mm & -mm
            w = lsb.bit_length() - 1
            cur[w] = (cur[w] | (nbrs & ~(1 << w))) & ~(1 << v)
            mm ^= lsb
    return max_deg


def _heuristic_min_degree_order(num_nodes: int, adj_masks: Sequence[int]) -> tuple[list[int], int]:
    cur = list(adj_masks)
    rem = (1 << num_nodes) - 1
    order: list[int] = []
    max_deg = 0
    for _ in range(num_nodes):
        best_v = -1
        best_deg = num_nodes + 1
        mm = rem
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            d = (cur[v] & rem).bit_count()
            if d < best_deg:
                best_deg = d
                best_v = v
            mm ^= lsb
        order.append(best_v)
        if best_deg > max_deg:
            max_deg = best_deg
        rem &= ~(1 << best_v)
        nbrs = cur[best_v] & rem
        nn = nbrs
        while nn:
            lsb = nn & -nn
            w = lsb.bit_length() - 1
            cur[w] = (cur[w] | (nbrs & ~(1 << w))) & ~(1 << best_v)
            nn ^= lsb
    return order, max_deg


def _heuristic_min_fill_order(num_nodes: int, adj_masks: Sequence[int]) -> tuple[list[int], int]:
    cur = list(adj_masks)
    rem = (1 << num_nodes) - 1
    order: list[int] = []
    max_deg = 0
    for _ in range(num_nodes):
        best_v = -1
        best_key = (num_nodes * num_nodes + 1, num_nodes + 1, num_nodes + 1)
        mm = rem
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            nbrs = cur[v] & rem
            deg = nbrs.bit_count()
            fill = 0
            nn = nbrs
            while nn:
                l2 = nn & -nn
                u = l2.bit_length() - 1
                # Missing edges among nbrs after u
                after = nn ^ l2
                fill += (after & ~cur[u]).bit_count()
                nn = after
            key = (fill, deg, v)
            if key < best_key:
                best_key = key
                best_v = v
            mm ^= lsb
        order.append(best_v)
        nbrs = cur[best_v] & rem
        deg = nbrs.bit_count()
        if deg > max_deg:
            max_deg = deg
        rem &= ~(1 << best_v)
        nn = nbrs
        while nn:
            lsb = nn & -nn
            w = lsb.bit_length() - 1
            cur[w] = (cur[w] | (nbrs & ~(1 << w))) & ~(1 << best_v)
            nn ^= lsb
    return order, max_deg


def _mcs_ordering(num_nodes: int, adj: Sequence[Sequence[int]]) -> list[int]:
    """Maximum Cardinality Search returning PEO candidate (reverse of MCS visit order)."""
    weight = [0] * num_nodes
    visited = [False] * num_nodes
    sigma: list[int] = []
    for _ in range(num_nodes):
        best_v = -1
        best_w = -1
        for v in range(num_nodes):
            if not visited[v] and weight[v] > best_w:
                best_w = weight[v]
                best_v = v
        visited[best_v] = True
        sigma.append(best_v)
        for u in adj[best_v]:
            if not visited[u]:
                weight[u] += 1
    sigma.reverse()
    return sigma


def _degeneracy_lower_bound(rem: int, adj_masks: Sequence[int]) -> int:
    """Exact graph degeneracy delta_D(H) <= tw(H) in O(n^2) bitmask ops."""
    cur_rem = rem
    lb = 0
    while cur_rem:
        best_v = -1
        best_d = 1_000_000
        mm = cur_rem
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            d = (adj_masks[v] & cur_rem).bit_count()
            if d < best_d:
                best_d = d
                best_v = v
            mm ^= lsb
        if best_d > lb:
            lb = best_d
        cur_rem &= ~(1 << best_v)
    return lb


def _mmd_plus_contraction_lb(rem: int, adj_masks: Sequence[int], *, strategy: str = "least-c") -> int:
    """MMD+ edge-contraction minor lower bound (Bodlaender-Koster-Wolle 2004)."""
    cur_rem = rem
    cur_adj = list(adj_masks)
    lb = 0
    while cur_rem:
        best_v = -1
        best_d = 1_000_000
        mm = cur_rem
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            d = (cur_adj[v] & cur_rem).bit_count()
            if d < best_d:
                best_d = d
                best_v = v
            mm ^= lsb
        if best_d > lb:
            lb = best_d
        if best_d == 0:
            cur_rem &= ~(1 << best_v)
            continue
        nbrs_v = cur_adj[best_v] & cur_rem
        # Choose neighbor u to contract best_v into
        chosen_u = -1
        best_score = (1_000_000, 1_000_000, 1_000_000)
        nn = nbrs_v
        while nn:
            lsb = nn & -nn
            u = lsb.bit_length() - 1
            nbrs_u = cur_adj[u] & cur_rem
            common = (nbrs_v & nbrs_u).bit_count()
            du = nbrs_u.bit_count()
            if strategy == "least-c":
                score = (common, du, u)
            elif strategy == "min-d":
                score = (du, common, u)
            else:
                score = (-du, common, u)
            if score < best_score:
                best_score = score
                chosen_u = u
            nn ^= lsb

        # Contract edge (best_v, chosen_u): merge best_v's neighbors into chosen_u
        cur_rem &= ~(1 << best_v)
        added = nbrs_v & ~(1 << chosen_u)
        cur_adj[chosen_u] = (cur_adj[chosen_u] | added) & cur_rem & ~(1 << chosen_u)
        mm2 = added
        while mm2:
            lsb = mm2 & -mm2
            w = lsb.bit_length() - 1
            cur_adj[w] = ((cur_adj[w] | (1 << chosen_u)) & ~(1 << best_v)) & cur_rem
            mm2 ^= lsb
        cur_adj[best_v] = 0
    return lb


def _max_clique_bron_kerbosch_size(num_nodes: int, adj_masks: Sequence[int]) -> int:
    """Exact maximum clique size for small graphs (n <= 32) via pivoted Bron-Kerbosch."""
    best = 0

    def bk(r_size: int, p_mask: int, x_mask: int) -> None:
        nonlocal best
        if p_mask == 0 and x_mask == 0:
            if r_size > best:
                best = r_size
            return
        if r_size + p_mask.bit_count() <= best:
            return
        # Pivot u in P union X maximizing |N(u) cap P|
        px = p_mask | x_mask
        pivot = -1
        max_deg = -1
        mm = px
        while mm:
            lsb = mm & -mm
            u = lsb.bit_length() - 1
            d = (adj_masks[u] & p_mask).bit_count()
            if d > max_deg:
                max_deg = d
                pivot = u
            mm ^= lsb
        cand = p_mask & ~adj_masks[pivot]
        while cand:
            lsb = cand & -cand
            v = lsb.bit_length() - 1
            bk(r_size + 1, p_mask & adj_masks[v], x_mask & adj_masks[v])
            p_mask &= ~lsb
            x_mask |= lsb
            cand ^= lsb

    bk(0, (1 << num_nodes) - 1, 0)
    return best


def _exact_treewidth_decision(
    num_nodes: int,
    adj_masks: Sequence[int],
    k: int,
    *,
    max_expansions: int = MAX_EXACT_TW_EXPANSIONS,
) -> tuple[list[int] | None, bool]:
    """Exact decision solver: returns (elimination_order, completed_without_cutoff) for tw(G) <= k."""
    failed: set[int] = set()
    expansions = 0
    hit_budget = False

    def eliminate_vertex(rem: int, adj: list[int], v: int) -> tuple[int, list[int]]:
        new_rem = rem & ~(1 << v)
        nbrs = adj[v] & new_rem
        new_adj = list(adj)
        new_adj[v] = 0
        mm = nbrs
        while mm:
            lsb = mm & -mm
            w = lsb.bit_length() - 1
            new_adj[w] = (new_adj[w] | (nbrs & ~(1 << w))) & ~(1 << v)
            mm ^= lsb
        return new_rem, new_adj

    def is_simplicial(rem: int, adj: list[int], v: int) -> bool:
        nbrs = adj[v] & rem
        mm = nbrs
        while mm:
            lsb = mm & -mm
            u = lsb.bit_length() - 1
            if (nbrs & ~lsb) & ~adj[u]:
                return False
            mm ^= lsb
        return True

    def solve(rem: int, adj: list[int]) -> list[int] | None:
        nonlocal expansions, hit_budget
        prefix: list[int] = []
        cur_rem = rem
        cur_adj = adj

        # Safe reduction loop (degree <= 1, degree == 2 when k >= 2, simplicial with deg <= k)
        while True:
            rcnt = cur_rem.bit_count()
            if rcnt <= k + 1:
                tail: list[int] = []
                mm = cur_rem
                while mm:
                    lsb = mm & -mm
                    tail.append(lsb.bit_length() - 1)
                    mm ^= lsb
                return prefix + tail

            min_deg = num_nodes + 1
            min_v = -1
            safe_v = -1
            mm = cur_rem
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                d = (cur_adj[v] & cur_rem).bit_count()
                if d < min_deg:
                    min_deg = d
                    min_v = v
                if d == 0 or (d == 1 and k >= 1) or (d == 2 and k >= 2):
                    safe_v = v
                    break
                if d <= k and safe_v == -1 and is_simplicial(cur_rem, cur_adj, v):
                    safe_v = v
                mm ^= lsb

            if min_deg > k:
                return None

            if safe_v != -1:
                prefix.append(safe_v)
                cur_rem, cur_adj = eliminate_vertex(cur_rem, cur_adj, safe_v)
                continue
            break

        if cur_rem in failed:
            return None

        # Lower bound pruning via degeneracy & MMD+
        if _degeneracy_lower_bound(cur_rem, cur_adj) > k:
            failed.add(cur_rem)
            return None
        if _mmd_plus_contraction_lb(cur_rem, cur_adj, strategy="least-c") > k:
            failed.add(cur_rem)
            return None

        expansions += 1
        if expansions > max_expansions:
            hit_budget = True
            return None

        # Order branching candidates (deg <= k) by (fill, deg, v)
        candidates: list[tuple[int, int, int]] = []
        mm = cur_rem
        while mm:
            lsb = mm & -mm
            v = lsb.bit_length() - 1
            nbrs = cur_adj[v] & cur_rem
            d = nbrs.bit_count()
            if d <= k:
                fill = 0
                nn = nbrs
                while nn:
                    l2 = nn & -nn
                    u = l2.bit_length() - 1
                    after = nn ^ l2
                    fill += (after & ~cur_adj[u]).bit_count()
                    nn = after
                candidates.append((fill, d, v))
            mm ^= lsb
        candidates.sort()

        for _, _, v in candidates:
            new_rem, new_adj = eliminate_vertex(cur_rem, cur_adj, v)
            sub = solve(new_rem, new_adj)
            if sub is not None:
                return prefix + [v] + sub
            if hit_budget:
                return None

        failed.add(cur_rem)
        return None

    ans = solve((1 << num_nodes) - 1, list(adj_masks))
    return ans, (not hit_budget)


def _exact_treewidth_on_subproblem(
    n_sub: int,
    edges_sub: Sequence[tuple[int, int]],
    *,
    exact_cutoff: int = MAX_TREEWIDTH_EXACT_NODES,
) -> dict[str, Any]:
    """Compute bounds and (if n_sub <= exact_cutoff) exact treewidth on a subgraph 0..n_sub-1."""
    adj_list: list[list[int]] = [[] for _ in range(n_sub)]
    adj_masks = [0] * n_sub
    for u, v in edges_sub:
        adj_list[u].append(v)
        adj_list[v].append(u)
        adj_masks[u] |= 1 << v
        adj_masks[v] |= 1 << u

    if not edges_sub:
        return {
            "exact": True,
            "treewidth": 0,
            "lower_bound": 0,
            "upper_bound": 0,
            "order": list(range(n_sub)),
            "lb_degeneracy": 0,
            "lb_mmd_plus_least_c": 0,
            "lb_mmd_plus_min_d": 0,
            "lb_clique": 0,
            "ub_min_degree": 0,
            "ub_min_fill": 0,
            "ub_mcs": 0,
        }

    all_mask = (1 << n_sub) - 1
    lb_deg = _degeneracy_lower_bound(all_mask, adj_masks)
    lb_mmd_lc = _mmd_plus_contraction_lb(all_mask, adj_masks, strategy="least-c")
    lb_mmd_md = _mmd_plus_contraction_lb(all_mask, adj_masks, strategy="min-d")
    lb_clique = (_max_clique_bron_kerbosch_size(n_sub, adj_masks) - 1) if n_sub <= 32 else 0
    lb = max(lb_deg, lb_mmd_lc, lb_mmd_md, lb_clique)

    ord_md, ub_md = _heuristic_min_degree_order(n_sub, adj_masks)
    ord_mf, ub_mf = _heuristic_min_fill_order(n_sub, adj_masks)
    ord_mcs = _mcs_ordering(n_sub, adj_list)
    ub_mcs = _elimination_order_width(n_sub, adj_masks, ord_mcs)

    best_ub, best_order = min(
        [(ub_mf, ord_mf), (ub_md, ord_md), (ub_mcs, ord_mcs)],
        key=lambda x: x[0],
    )

    if lb >= best_ub:
        return {
            "exact": True,
            "treewidth": best_ub,
            "lower_bound": best_ub,
            "upper_bound": best_ub,
            "order": best_order,
            "lb_degeneracy": lb_deg,
            "lb_mmd_plus_least_c": lb_mmd_lc,
            "lb_mmd_plus_min_d": lb_mmd_md,
            "lb_clique": lb_clique,
            "ub_min_degree": ub_md,
            "ub_min_fill": ub_mf,
            "ub_mcs": ub_mcs,
        }

    is_exact = False
    cur_ub = best_ub
    cur_lb = lb
    cur_order = best_order

    if n_sub <= exact_cutoff:
        # Downward exact search from cur_ub - 1 down to cur_lb
        completed_all = True
        while cur_ub > cur_lb:
            test_k = cur_ub - 1
            cand_order, completed = _exact_treewidth_decision(n_sub, adj_masks, test_k)
            if cand_order is not None:
                w_cand = _elimination_order_width(n_sub, adj_masks, cand_order)
                cur_ub = w_cand
                cur_order = cand_order
            else:
                if completed:
                    cur_lb = test_k + 1
                else:
                    completed_all = False
                break
        is_exact = bool(completed_all and cur_lb == cur_ub)

    return {
        "exact": is_exact,
        "treewidth": cur_ub if is_exact else None,
        "lower_bound": cur_lb,
        "upper_bound": cur_ub,
        "order": cur_order,
        "lb_degeneracy": lb_deg,
        "lb_mmd_plus_least_c": lb_mmd_lc,
        "lb_mmd_plus_min_d": lb_mmd_md,
        "lb_clique": lb_clique,
        "ub_min_degree": ub_md,
        "ub_min_fill": ub_mf,
        "ub_mcs": ub_mcs,
    }


def solve_exact_treewidth_and_decomposition(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    adj: Sequence[Sequence[int]],
    *,
    exact_cutoff: int = MAX_TREEWIDTH_EXACT_NODES,
) -> dict[str, Any]:
    """Compute exact (when blocks <= exact_cutoff or lb==ub) treewidth & verified RS tree decomposition."""
    # Global heuristic & lower bounds for reporting
    adj_masks = [0] * num_nodes
    for u, v in edges:
        adj_masks[u] |= 1 << v
        adj_masks[v] |= 1 << u

    all_mask = (1 << num_nodes) - 1
    global_lb_deg = _degeneracy_lower_bound(all_mask, adj_masks) if edges else 0
    global_lb_mmd_lc = _mmd_plus_contraction_lb(all_mask, adj_masks, strategy="least-c") if edges else 0
    global_lb_mmd_md = _mmd_plus_contraction_lb(all_mask, adj_masks, strategy="min-d") if edges else 0
    global_lb_clique = (_max_clique_bron_kerbosch_size(num_nodes, adj_masks) - 1) if (edges and num_nodes <= 32) else 0
    _, global_ub_md = _heuristic_min_degree_order(num_nodes, adj_masks)
    _, global_ub_mf = _heuristic_min_fill_order(num_nodes, adj_masks)
    ord_mcs = _mcs_ordering(num_nodes, adj)
    global_ub_mcs = _elimination_order_width(num_nodes, adj_masks, ord_mcs)

    if not edges:
        bags = [[v] for v in range(num_nodes)]
        tree_edges = [(i, i + 1) for i in range(num_nodes - 1)]
        ver = verify_tree_decomposition(num_nodes, edges, bags, tree_edges)
        return {
            "num_nodes": num_nodes,
            "num_edges": 0,
            "is_exact": True,
            "exact_treewidth": 0,
            "treewidth": 0,
            "lower_bound": 0,
            "upper_bound": 0,
            "decomposition_width": ver["verified_width"],
            "bounds": {
                "lb_degeneracy": 0,
                "lb_mmd_plus_least_c": 0,
                "lb_mmd_plus_min_d": 0,
                "lb_clique": 0,
                "ub_min_degree": 0,
                "ub_min_fill": 0,
                "ub_mcs": 0,
            },
            "tree_decomposition": {
                "bags": bags,
                "tree_edges": [[a, b] for a, b in tree_edges],
                "num_bags": len(bags),
                "width": ver["verified_width"],
            },
            "robertson_seymour_verification": ver,
            "certificate_verified": ver["all_axioms_verified"],
        }

    # Decompose by biconnected components! tw(G) == max_{block B} tw(B)
    tarjan = compute_biconnected_components(num_nodes, adj)
    blocks = tarjan["biconnected_components"]

    all_bags: list[list[int]] = []
    all_tree_edges: list[tuple[int, int]] = []
    vertex_anchor_bag: dict[int, int] = {}

    overall_lb = max(global_lb_deg, global_lb_mmd_lc, global_lb_mmd_md, global_lb_clique)
    overall_ub = 0
    all_blocks_exact = True
    block_summaries: list[dict[str, Any]] = []

    # Process blocks in BFS order over the block-cut forest so gluing forms a clean tree
    # First build adjacency between blocks sharing an articulation vertex
    art_to_blocks: dict[int, list[int]] = {}
    for binfo in blocks:
        bid = binfo["block_id"]
        for v in binfo["vertices"]:
            art_to_blocks.setdefault(v, []).append(bid)

    block_visited = [False] * len(blocks)
    component_root_bags: list[int] = []

    for start_bid in range(len(blocks)):
        if block_visited[start_bid]:
            continue
        q_blk: deque[tuple[int, int | None]] = deque([(start_bid, None)])
        block_visited[start_bid] = True
        first_bag_in_comp: int | None = None

        while q_blk:
            bid, shared_v = q_blk.popleft()
            binfo = blocks[bid]
            bverts: list[int] = binfo["vertices"]
            bedges_orig = [(int(e[0]), int(e[1])) for e in binfo["edges"]]
            v_to_local = {v: i for i, v in enumerate(bverts)}
            bedges_local = [(v_to_local[u], v_to_local[v]) for u, v in bedges_orig]
            badj_local: list[list[int]] = [[] for _ in range(len(bverts))]
            for lu, lv in bedges_local:
                badj_local[lu].append(lv)
                badj_local[lv].append(lu)

            sub_res = _exact_treewidth_on_subproblem(
                len(bverts),
                bedges_local,
                exact_cutoff=exact_cutoff,
            )
            overall_lb = max(overall_lb, int(sub_res["lower_bound"]))
            overall_ub = max(overall_ub, int(sub_res["upper_bound"]))
            if not sub_res["exact"]:
                all_blocks_exact = False

            block_summaries.append({
                "block_id": bid,
                "num_vertices": len(bverts),
                "num_edges": len(bedges_orig),
                "is_exact": bool(sub_res["exact"]),
                "lower_bound": int(sub_res["lower_bound"]),
                "upper_bound": int(sub_res["upper_bound"]),
            })

            b_bags_local, b_te_local, _ = _tree_decomposition_from_elimination_order(
                len(bverts),
                badj_local,
                sub_res["order"],
                prune_redundant=True,
            )
            offset = len(all_bags)
            for lbag in b_bags_local:
                gbag = sorted(bverts[idx] for idx in lbag)
                all_bags.append(gbag)
            for a, b in b_te_local:
                all_tree_edges.append((offset + a, offset + b))

            # Glue to parent block via shared articulation vertex
            if shared_v is not None and shared_v in vertex_anchor_bag:
                # Find a bag in this block containing shared_v
                attach_local = next(
                    offset + idx for idx, lbag in enumerate(b_bags_local) if v_to_local[shared_v] in lbag
                )
                all_tree_edges.append((vertex_anchor_bag[shared_v], attach_local))
            elif first_bag_in_comp is None:
                first_bag_in_comp = offset

            # Record anchor bag for every vertex in this block
            for idx, lbag in enumerate(b_bags_local):
                for lv in lbag:
                    gv = bverts[lv]
                    if gv not in vertex_anchor_bag:
                        vertex_anchor_bag[gv] = offset + idx

            # Enqueue neighboring blocks
            for gv in bverts:
                for nb_bid in art_to_blocks.get(gv, []):
                    if not block_visited[nb_bid]:
                        block_visited[nb_bid] = True
                        q_blk.append((nb_bid, gv))

        if first_bag_in_comp is not None:
            component_root_bags.append(first_bag_in_comp)

    # Add isolated vertices as singleton bags
    for iso_v in tarjan["isolated_vertices"]:
        iso_bag_id = len(all_bags)
        all_bags.append([iso_v])
        component_root_bags.append(iso_bag_id)

    # Connect disconnected component trees into a single tree
    for idx in range(len(component_root_bags) - 1):
        all_tree_edges.append((component_root_bags[idx], component_root_bags[idx + 1]))

    ver = verify_tree_decomposition(num_nodes, edges, all_bags, all_tree_edges)
    decomp_width = int(ver["verified_width"])
    is_exact = bool(all_blocks_exact or (overall_lb == decomp_width))
    exact_tw = decomp_width if is_exact else None

    return {
        "num_nodes": num_nodes,
        "num_edges": len(edges),
        "is_exact": is_exact,
        "exact_treewidth": exact_tw,
        "treewidth": decomp_width,
        "lower_bound": overall_lb if not is_exact else decomp_width,
        "upper_bound": decomp_width,
        "decomposition_width": decomp_width,
        "bounds": {
            "lb_degeneracy": global_lb_deg,
            "lb_mmd_plus_least_c": global_lb_mmd_lc,
            "lb_mmd_plus_min_d": global_lb_mmd_md,
            "lb_clique": global_lb_clique,
            "ub_min_degree": global_ub_md,
            "ub_min_fill": global_ub_mf,
            "ub_mcs": global_ub_mcs,
        },
        "block_treewidth_breakdown": block_summaries,
        "tree_decomposition": {
            "bags": all_bags,
            "tree_edges": [[a, b] for a, b in sorted(all_tree_edges)],
            "num_bags": len(all_bags),
            "width": decomp_width,
        },
        "robertson_seymour_verification": ver,
        "certificate_verified": bool(ver["all_axioms_verified"] and overall_lb <= decomp_width),
    }


# ===========================================================================
# ACTION 2: EXACT PLANARITY (DMP) ROTATION SYSTEM & KURATOWSKI WITNESS
# ===========================================================================

def _dmp_embed_biconnected(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
) -> tuple[bool, dict[int, list[int]] | None, list[list[int]] | None]:
    """Exact Demoucron-Malgrange-Pertuiset planarity test & facial embedding on a biconnected graph."""
    n = num_nodes
    m = len(edges)
    if n <= 2:
        rot: dict[int, list[int]] = {v: [] for v in range(n)}
        for u, v in edges:
            rot[u].append(v)
            rot[v].append(u)
        faces = [[0, 1]] if m == 1 else []
        return True, rot, faces
    if m > 3 * n - 6:
        return False, None, None

    adj: list[list[int]] = [[] for _ in range(n)]
    edge_set: set[tuple[int, int]] = set()
    for u, v in edges:
        e = (u, v) if u < v else (v, u)
        edge_set.add(e)
        adj[u].append(v)
        adj[v].append(u)
    for u in range(n):
        adj[u].sort()

    # Find an initial simple cycle via BFS from adj[0][0] to 0 avoiding edge (0, adj[0][0])
    v0 = 0
    v1 = adj[v0][0]
    parent = [-1] * n
    parent[v1] = v1
    q: deque[int] = deque([v1])
    while q:
        u = q.popleft()
        if u == v0:
            break
        for w in adj[u]:
            if u == v1 and w == v0:
                continue
            if parent[w] == -1:
                parent[w] = u
                q.append(w)
    if parent[v0] == -1:
        return False, None, None

    cycle: list[int] = []
    cur = v0
    while cur != v1:
        cycle.append(cur)
        cur = parent[cur]
    cycle.append(v1)
    cycle.reverse()  # [v1, ..., v0]

    h_verts: set[int] = set(cycle)
    h_edges: set[tuple[int, int]] = set()
    for i in range(len(cycle)):
        a, b = cycle[i], cycle[(i + 1) % len(cycle)]
        h_edges.add((a, b) if a < b else (b, a))

    # Maintain faces as CCW/CW directed vertex cycles
    faces: list[list[int]] = [list(cycle), list(reversed(cycle))]
    face_vsets: list[set[int]] = [set(cycle), set(cycle)]

    while len(h_edges) < len(edge_set):
        # Compute all fragments (bridges) of G relative to H:
        # Each fragment is (attachments_set, path_type, payload)
        fragments: list[tuple[set[int], bool, Any]] = []

        # 1. Chord fragments: single edge in E(G) \ E(H) with both endpoints in V(H)
        for u, v in edges:
            e = (u, v) if u < v else (v, u)
            if e not in h_edges and u in h_verts and v in h_verts:
                fragments.append(({u, v}, True, e))

        # 2. Component fragments: connected components of G - V(H)
        vis_ext: set[int] = set()
        for v in range(n):
            if v in h_verts or v in vis_ext:
                continue
            comp: set[int] = set()
            attachments: set[int] = set()
            q_c: deque[int] = deque([v])
            vis_ext.add(v)
            while q_c:
                x = q_c.popleft()
                comp.add(x)
                for y in adj[x]:
                    if y in h_verts:
                        attachments.add(y)
                    elif y not in vis_ext:
                        vis_ext.add(y)
                        q_c.append(y)
            fragments.append((attachments, False, comp))

        # Determine admissible faces for each fragment
        chosen_frag: tuple[set[int], bool, Any] | None = None
        chosen_face_idx = -1
        for frag in fragments:
            att = frag[0]
            admissible = [fi for fi, fvset in enumerate(face_vsets) if att.issubset(fvset)]
            if not admissible:
                return False, None, None
            if len(admissible) == 1:
                chosen_frag = frag
                chosen_face_idx = admissible[0]
                break
            if chosen_frag is None:
                chosen_frag = frag
                chosen_face_idx = admissible[0]

        if chosen_frag is None or chosen_face_idx < 0:
            return False, None, None

        att_set, is_chord, payload = chosen_frag
        if is_chord:
            a0, a1 = payload
            path = [a0, a1]
        else:
            comp_verts: set[int] = payload
            att_sorted = sorted(att_set)
            a0, a1 = att_sorted[0], att_sorted[1]
            # BFS inside comp_verts from neighbors of a0 to neighbors of a1
            targets = {w for w in adj[a1] if w in comp_verts}
            par_p: dict[int, int] = {}
            q_p: deque[int] = deque()
            for w in adj[a0]:
                if w in comp_verts:
                    par_p[w] = a0
                    q_p.append(w)
            hit = -1
            while q_p:
                u = q_p.popleft()
                if u in targets:
                    hit = u
                    break
                for w in adj[u]:
                    if w in comp_verts and w not in par_p:
                        par_p[w] = u
                        q_p.append(w)
            if hit == -1:
                return False, None, None
            mid: list[int] = []
            cur = hit
            while cur != a0:
                mid.append(cur)
                cur = par_p[cur]
            mid.reverse()
            path = [a0] + mid + [a1]

        # Embed path into face `chosen_face_idx`, splitting it into 2 faces
        face = faces[chosen_face_idx]
        L = len(face)
        idx0 = face.index(path[0])
        idx1 = face.index(path[-1])

        # Arc 1: idx0 -> ... -> idx1
        arc1: list[int] = []
        k = idx0
        while True:
            arc1.append(face[k])
            if k == idx1:
                break
            k = (k + 1) % L

        # Arc 2: idx1 -> ... -> idx0
        arc2: list[int] = []
        k = idx1
        while True:
            arc2.append(face[k])
            if k == idx0:
                break
            k = (k + 1) % L

        internal = path[1:-1]
        new_f1 = arc1 + list(reversed(internal))
        new_f2 = arc2 + list(internal)

        faces[chosen_face_idx] = new_f1
        face_vsets[chosen_face_idx] = set(new_f1)
        faces.append(new_f2)
        face_vsets.append(set(new_f2))

        for v in path:
            h_verts.add(v)
        for i in range(len(path) - 1):
            a, b = path[i], path[i + 1]
            h_edges.add((a, b) if a < b else (b, a))

    # Extract exact clockwise rotation system from directed face corners:
    # In face cycle ..., a -> u -> b, ...: next_cw[u][a] = b.
    next_cw: list[dict[int, int]] = [{} for _ in range(n)]
    for face in faces:
        L = len(face)
        for i in range(L):
            a = face[(i - 1) % L]
            u = face[i]
            b = face[(i + 1) % L]
            next_cw[u][a] = b

    rotation: dict[int, list[int]] = {}
    for u in range(n):
        if not adj[u]:
            rotation[u] = []
            continue
        start_nb = min(adj[u])
        order: list[int] = [start_nb]
        cur = next_cw[u][start_nb]
        while cur != start_nb:
            order.append(cur)
            cur = next_cw[u][cur]
        rotation[u] = order

    return True, rotation, faces


def _is_graph_planar_fast(num_nodes: int, edges: Sequence[tuple[int, int]]) -> tuple[bool, list[tuple[int, int]] | None]:
    """Return (is_planar, first_nonplanar_block_edges)."""
    if len(edges) < 9:
        return True, None
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    tarjan = compute_biconnected_components(num_nodes, adj)
    for blk in tarjan["biconnected_components"]:
        bverts: list[int] = blk["vertices"]
        bedges_orig = [(int(e[0]), int(e[1])) for e in blk["edges"]]
        bn = len(bverts)
        bm = len(bedges_orig)
        if bn < 5 or bm < 9:
            continue
        if bm > 3 * bn - 6:
            return False, bedges_orig
        v_map = {v: i for i, v in enumerate(bverts)}
        local_edges = [(v_map[u], v_map[v]) for u, v in bedges_orig]
        ok, _, _ = _dmp_embed_biconnected(bn, local_edges)
        if not ok:
            return False, bedges_orig
    return True, None


def verify_planar_rotation_system(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    adj: Sequence[Sequence[int]],
    rotation_system: Mapping[int, Sequence[int]],
) -> dict[str, Any]:
    """Independently trace every directed half-edge face cycle & verify Euler V - E + F = 1 + c."""
    # 1. Verify exact adjacency permutation at every vertex
    adj_bijection_ok = True
    next_cw_map: list[dict[int, int]] = [{} for _ in range(num_nodes)]
    for u in range(num_nodes):
        if u not in rotation_system:
            adj_bijection_ok = False
            break
        rot_u = list(rotation_system[u])
        if sorted(rot_u) != sorted(adj[u]):
            adj_bijection_ok = False
            break
        deg = len(rot_u)
        for i in range(deg):
            next_cw_map[u][rot_u[i]] = rot_u[(i + 1) % deg]

    if not adj_bijection_ok:
        return {
            "adjacency_bijection_verified": False,
            "all_half_edges_traced": False,
            "euler_formula_verified": False,
            "per_component_genus_zero": False,
            "verified": False,
        }

    # 2. Trace all directed half-edge face cycles
    all_darts: list[tuple[int, int]] = []
    for u, v in edges:
        all_darts.append((u, v))
        all_darts.append((v, u))

    visited_darts: set[tuple[int, int]] = set()
    face_cycles: list[list[int]] = []
    for start_dart in all_darts:
        if start_dart in visited_darts:
            continue
        cycle_verts: list[int] = []
        cur = start_dart
        while cur not in visited_darts:
            visited_darts.add(cur)
            a, u = cur
            cycle_verts.append(a)
            nxt_v = next_cw_map[u][a]
            cur = (u, nxt_v)
        face_cycles.append(cycle_verts)

    all_darts_traced = len(visited_darts) == 2 * len(edges)

    # 3. Verify per-component genus 0 AND global Euler V - E + F = 1 + c
    comps = _connected_components(num_nodes, adj)
    v_to_comp = [0] * num_nodes
    for cid, comp in enumerate(comps):
        for v in comp:
            v_to_comp[v] = cid

    comp_edges = [0] * len(comps)
    for u, v in edges:
        comp_edges[v_to_comp[u]] += 1

    comp_face_cycles = [0] * len(comps)
    faces_component_consistent = True
    for fc in face_cycles:
        cid = v_to_comp[fc[0]]
        if any(v_to_comp[v] != cid for v in fc):
            faces_component_consistent = False
        comp_face_cycles[cid] += 1

    per_comp_details: list[dict[str, Any]] = []
    per_comp_genus_zero = True
    isolated_comp_count = 0
    for cid, comp in enumerate(comps):
        vi = len(comp)
        ei = comp_edges[cid]
        if ei == 0:
            fi = 1
            isolated_comp_count += 1
        else:
            fi = comp_face_cycles[cid]
        euler_i = vi - ei + fi
        genus_ok = euler_i == 2
        if not genus_ok:
            per_comp_genus_zero = False
        per_comp_details.append({
            "component_id": cid,
            "V": vi,
            "E": ei,
            "F_component": fi,
            "V_minus_E_plus_F": euler_i,
            "genus_zero": genus_ok,
        })

    c = len(comps)
    f_plane = len(face_cycles) + isolated_comp_count - c + 1
    v_total = num_nodes
    e_total = len(edges)
    euler_lhs = v_total - e_total + f_plane
    euler_rhs = 1 + c
    euler_ok = bool(euler_lhs == euler_rhs and per_comp_genus_zero and faces_component_consistent)

    return {
        "adjacency_bijection_verified": adj_bijection_ok,
        "all_half_edges_traced": all_darts_traced,
        "half_edges_traced_count": len(visited_darts),
        "expected_half_edges_count": 2 * len(edges),
        "num_half_edge_face_cycles": len(face_cycles),
        "face_cycles": face_cycles,
        "V": v_total,
        "E": e_total,
        "F": f_plane,
        "c": c,
        "euler_lhs_V_minus_E_plus_F": euler_lhs,
        "euler_rhs_1_plus_c": euler_rhs,
        "euler_formula_verified": euler_ok,
        "per_component_genus_zero": per_comp_genus_zero,
        "per_component_euler": per_comp_details,
        "verified": bool(adj_bijection_ok and all_darts_traced and euler_ok),
    }


def verify_kuratowski_subdivision(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    witness: Mapping[str, Any],
) -> dict[str, Any]:
    """Independently verify an explicit K_5 or K_{3,3} subdivision witness in G."""
    ktype = str(witness.get("kuratowski_type", ""))
    edge_set = {(u, v) if u < v else (v, u) for u, v in edges}
    paths = witness.get("paths", [])
    branch_vertices = list(witness.get("branch_vertices", []))

    if ktype not in ("K5", "K3,3"):
        return {"verified": False, "error": f"Unknown Kuratowski type {ktype!r}"}

    if len(set(branch_vertices)) != len(branch_vertices):
        return {"verified": False, "error": "Duplicate branch vertices."}
    if any(not (0 <= v < num_nodes) for v in branch_vertices):
        return {"verified": False, "error": "Branch vertex out of bounds."}

    branch_set = set(branch_vertices)
    if ktype == "K5":
        if len(branch_vertices) != 5:
            return {"verified": False, "error": "K5 requires exactly 5 branch vertices."}
        expected_pairs = {
            (min(branch_vertices[i], branch_vertices[j]), max(branch_vertices[i], branch_vertices[j]))
            for i in range(5)
            for j in range(i + 1, 5)
        }
    else:
        part_a = list(witness.get("part_a", []))
        part_b = list(witness.get("part_b", []))
        if len(part_a) != 3 or len(part_b) != 3:
            return {"verified": False, "error": "K3,3 requires two partitions of size 3."}
        if set(part_a) & set(part_b) or set(part_a) | set(part_b) != branch_set:
            return {"verified": False, "error": "K3,3 partitions do not partition branch vertices."}
        expected_pairs = {(min(a, b), max(a, b)) for a in part_a for b in part_b}

    seen_pairs: set[tuple[int, int]] = set()
    used_internal: set[int] = set()
    used_edges: set[tuple[int, int]] = set()

    for p in paths:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            return {"verified": False, "error": "Invalid path length."}
        if len(set(p)) != len(p):
            return {"verified": False, "error": "Path is not simple (contains repeated vertex)."}
        if any(not (0 <= v < num_nodes) for v in p):
            return {"verified": False, "error": "Path vertex out of bounds."}
        u0, u1 = int(p[0]), int(p[-1])
        pair = (u0, u1) if u0 < u1 else (u1, u0)
        if pair not in expected_pairs:
            return {"verified": False, "error": f"Path endpoints {pair} not in expected {ktype} pairs."}
        if pair in seen_pairs:
            return {"verified": False, "error": f"Duplicate path for pair {pair}."}
        seen_pairs.add(pair)

        # Internal vertices must not be branch vertices and must be pairwise disjoint across paths
        for iv in p[1:-1]:
            if iv in branch_set:
                return {"verified": False, "error": f"Internal vertex {iv} is a branch vertex."}
            if iv in used_internal:
                return {"verified": False, "error": f"Internal vertex {iv} shared between two paths."}
            used_internal.add(iv)

        # Every path edge must exist in G and be unused
        for i in range(len(p) - 1):
            a, b = int(p[i]), int(p[i + 1])
            e = (a, b) if a < b else (b, a)
            if e not in edge_set:
                return {"verified": False, "error": f"Path edge {e} does not exist in G."}
            if e in used_edges:
                return {"verified": False, "error": f"Edge {e} reused across paths."}
            used_edges.add(e)

    all_pairs_covered = seen_pairs == expected_pairs
    return {
        "kuratowski_type": ktype,
        "branch_vertex_count": len(branch_vertices),
        "path_count": len(paths),
        "expected_path_count": len(expected_pairs),
        "all_pairs_connected": all_pairs_covered,
        "all_edges_exist_in_G": True,
        "pairwise_internally_vertex_disjoint": True,
        "subdivision_vertices_count": len(used_internal),
        "subdivision_edges_count": len(used_edges),
        "verified": bool(all_pairs_covered),
    }


def _extract_kuratowski_subdivision(
    num_nodes: int,
    initial_nonplanar_edges: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    """Reduce a non-planar block to an exact edge-minimal Kuratowski K_5 or K_{3,3} subdivision."""
    cur_edges = sorted({(u, v) if u < v else (v, u) for u, v in initial_nonplanar_edges})

    # Immediate Euler density trim: any simple graph on n_act >= 5 vertices with 3*n_act - 5 edges is non-planar!
    active_v = {v for e in cur_edges for v in e}
    if len(active_v) >= 5 and len(cur_edges) > 3 * len(active_v) - 5:
        cur_edges = cur_edges[: 3 * len(active_v) - 5]
        _, nb = _is_graph_planar_fast(num_nodes, cur_edges)
        if nb is not None:
            cur_edges = sorted(nb)

    # Chunked delta-debugging reduction for large graphs
    granularity = 2
    while len(cur_edges) > 18 and granularity <= len(cur_edges):
        chunk_size = max(1, len(cur_edges) // granularity)
        reduced = False
        for start in range(0, len(cur_edges), chunk_size):
            end = min(len(cur_edges), start + chunk_size)
            cand = cur_edges[:start] + cur_edges[end:]
            if len(cand) < 9:
                continue
            is_pl, nb = _is_graph_planar_fast(num_nodes, cand)
            if not is_pl and nb is not None:
                cur_edges = sorted(nb)
                reduced = True
                granularity = max(2, granularity - 1)
                break
        if not reduced:
            if chunk_size == 1:
                break
            granularity *= 2

    # Exact single-edge minimality sweep -> guaranteed exact K_5 or K_{3,3} subdivision!
    snapshot = list(cur_edges)
    cur_set = set(cur_edges)
    for e in snapshot:
        if e not in cur_set:
            continue
        if len(cur_set) <= 9:
            break
        cand = sorted(cur_set - {e})
        is_pl, nb = _is_graph_planar_fast(num_nodes, cand)
        if not is_pl and nb is not None:
            cur_set = set(nb)

    min_edges = sorted(cur_set)
    sub_adj: dict[int, list[int]] = {}
    for u, v in min_edges:
        sub_adj.setdefault(u, []).append(v)
        sub_adj.setdefault(v, []).append(u)
    for u in sub_adj:
        sub_adj[u].sort()

    branch_vertices = sorted(v for v, nbrs in sub_adj.items() if len(nbrs) >= 3)
    subdiv_vertices = sorted(v for v, nbrs in sub_adj.items() if len(nbrs) == 2)
    branch_set = set(branch_vertices)

    # Trace maximal subdivision paths between branch vertices
    paths: list[list[int]] = []
    seen_path_keys: set[tuple[int, int, tuple[int, ...]]] = set()
    for b in branch_vertices:
        for nxt in sub_adj[b]:
            path = [b, nxt]
            prev, cur = b, nxt
            while cur not in branch_set:
                nbrs = sub_adj[cur]
                nxt2 = nbrs[0] if nbrs[1] == prev else nbrs[1]
                path.append(nxt2)
                prev, cur = cur, nxt2
            if path[0] > path[-1]:
                path.reverse()
            key = (path[0], path[-1], tuple(path))
            if key not in seen_path_keys:
                seen_path_keys.add(key)
                paths.append(path)
    paths.sort(key=lambda p: (p[0], p[-1], len(p)))

    if len(branch_vertices) == 5 and all(len(sub_adj[v]) == 4 for v in branch_vertices):
        return {
            "kuratowski_type": "K5",
            "branch_vertices": branch_vertices,
            "subdivision_vertices": subdiv_vertices,
            "paths": paths,
            "minimal_nonplanar_edges": [[u, v] for u, v in min_edges],
        }

    if len(branch_vertices) == 6 and all(len(sub_adj[v]) == 3 for v in branch_vertices):
        # 2-color the 6 branch vertices along the 9 subdivision paths to recover bipartition (A, B)
        b_adj: dict[int, list[int]] = {v: [] for v in branch_vertices}
        for p in paths:
            b_adj[p[0]].append(p[-1])
            b_adj[p[-1]].append(p[0])
        color: dict[int, int] = {branch_vertices[0]: 0}
        q_b: deque[int] = deque([branch_vertices[0]])
        while q_b:
            u = q_b.popleft()
            for w in b_adj[u]:
                if w not in color:
                    color[w] = 1 - color[u]
                    q_b.append(w)
        part_a = sorted(v for v, c in color.items() if c == 0)
        part_b = sorted(v for v, c in color.items() if c == 1)
        return {
            "kuratowski_type": "K3,3",
            "branch_vertices": branch_vertices,
            "part_a": part_a,
            "part_b": part_b,
            "subdivision_vertices": subdiv_vertices,
            "paths": paths,
            "minimal_nonplanar_edges": [[u, v] for u, v in min_edges],
        }

    raise GraphOracleError("Internal Kuratowski reduction invariant violated.")


def solve_planarity_or_kuratowski(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    adj: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Exact planarity test returning verified rotation system (Euler) OR verified Kuratowski witness."""
    tarjan = compute_biconnected_components(num_nodes, adj)
    blocks = tarjan["biconnected_components"]

    # Embed every biconnected component; if any fails, extract explicit Kuratowski witness
    block_rotations: list[dict[int, list[int]]] = []
    for blk in blocks:
        bverts: list[int] = blk["vertices"]
        bedges_orig = [(int(e[0]), int(e[1])) for e in blk["edges"]]
        bn = len(bverts)
        v_map = {v: i for i, v in enumerate(bverts)}
        local_edges = [(v_map[u], v_map[v]) for u, v in bedges_orig]
        is_pl, local_rot, _ = _dmp_embed_biconnected(bn, local_edges)
        if not is_pl or local_rot is None:
            witness = _extract_kuratowski_subdivision(num_nodes, bedges_orig)
            kver = verify_kuratowski_subdivision(num_nodes, edges, witness)
            return {
                "num_nodes": num_nodes,
                "num_edges": len(edges),
                "is_planar": False,
                "certificate_type": "kuratowski_subdivision",
                "kuratowski_type": witness["kuratowski_type"],
                "kuratowski_witness": witness,
                "kuratowski_verification": kver,
                "certificate_verified": bool(kver["verified"]),
            }
        # Map local rotation back to global vertex IDs
        g_rot = {bverts[lu]: [bverts[lv] for lv in lnbrs] for lu, lnbrs in local_rot.items()}
        block_rotations.append(g_rot)

    # Glue per-block rotations by concatenating cyclic orders at articulation points (genus-0 preserving!)
    rotation_system: dict[int, list[int]] = {v: [] for v in range(num_nodes)}
    for g_rot in block_rotations:
        for v, nbrs in g_rot.items():
            rotation_system[v].extend(nbrs)

    pver = verify_planar_rotation_system(num_nodes, edges, adj, rotation_system)
    return {
        "num_nodes": num_nodes,
        "num_edges": len(edges),
        "is_planar": True,
        "certificate_type": "planar_combinatorial_rotation_system",
        "rotation_system": {str(v): rotation_system[v] for v in range(num_nodes)},
        "euler_verification": pver,
        "certificate_verified": bool(pver["verified"]),
    }


# ===========================================================================
# ACTION 3: CHORDAL RECOGNITION (LexBFS / MCS) PEO vs INDUCED HOLE C_k
# ===========================================================================

def _lexbfs_peo_candidate(num_nodes: int, adj: Sequence[Sequence[int]]) -> list[int]:
    """Exact Lexicographic Breadth-First Search returning candidate PEO (reverse of LexBFS order)."""
    # Partition refinement LexBFS in O(n + m)
    classes: list[list[int]] = [list(range(num_nodes))]
    in_queue = [True] * num_nodes
    sigma: list[int] = []

    while classes:
        head = classes[0]
        v = head.pop(0)
        if not head:
            classes.pop(0)
        in_queue[v] = False
        sigma.append(v)

        nbrs = {u for u in adj[v] if in_queue[u]}
        if not nbrs:
            continue
        new_classes: list[list[int]] = []
        for cls in classes:
            yes = [u for u in cls if u in nbrs]
            no = [u for u in cls if u not in nbrs]
            if yes:
                new_classes.append(yes)
            if no:
                new_classes.append(no)
        classes = new_classes

    sigma.reverse()
    return sigma


def verify_peo_ordering(
    num_nodes: int,
    adj: Sequence[Sequence[int]],
    peo: Sequence[int],
) -> tuple[bool, tuple[int, int, int] | None, list[list[int]]]:
    """Check whether `peo` is a valid Perfect Elimination Ordering.

    Returns (is_valid, first_violation_triple_from_end, later_cliques).
    """
    if len(peo) != num_nodes or set(peo) != set(range(num_nodes)):
        return False, None, []
    pos = [0] * num_nodes
    for i, v in enumerate(peo):
        pos[v] = i
    adj_sets = [set(nbrs) for nbrs in adj]

    later_cliques: list[list[int]] = []
    violation: tuple[int, int, int] | None = None
    # Check from end backwards so we catch the latest violation (ideal for induced hole extraction!)
    for i in range(num_nodes - 1, -1, -1):
        v = peo[i]
        later = sorted((u for u in adj[v] if pos[u] > i), key=lambda u: pos[u])
        later_cliques.append([v] + later)
        if violation is None:
            for a_idx in range(len(later)):
                x = later[a_idx]
                for b_idx in range(a_idx + 1, len(later)):
                    y = later[b_idx]
                    if y not in adj_sets[x]:
                        violation = (v, x, y)
                        break
                if violation is not None:
                    break
    later_cliques.reverse()
    return (violation is None), violation, later_cliques


def verify_induced_cycle(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    cycle: Sequence[int],
) -> dict[str, Any]:
    """Independently verify that `cycle` is an induced chordless cycle C_k with k >= 4."""
    k = len(cycle)
    edge_set = {(u, v) if u < v else (v, u) for u, v in edges}
    if k < 4:
        return {"verified": False, "length": k, "reason": "Cycle length < 4."}
    if len(set(cycle)) != k or any(not (0 <= v < num_nodes) for v in cycle):
        return {"verified": False, "length": k, "reason": "Vertices not distinct or out of range."}

    missing_cycle_edges = 0
    chords_found: list[list[int]] = []
    for i in range(k):
        for j in range(i + 1, k):
            u, v = cycle[i], cycle[j]
            e = (u, v) if u < v else (v, u)
            is_adj_in_cycle = (j == i + 1) or (i == 0 and j == k - 1)
            in_g = e in edge_set
            if is_adj_in_cycle and not in_g:
                missing_cycle_edges += 1
            elif (not is_adj_in_cycle) and in_g:
                chords_found.append([u, v])

    ok = (missing_cycle_edges == 0) and (len(chords_found) == 0)
    return {
        "verified": ok,
        "length": k,
        "missing_cycle_edges": missing_cycle_edges,
        "chords_count": len(chords_found),
        "chords_found": chords_found,
    }


def _find_induced_hole_from_triple(
    num_nodes: int,
    adj: Sequence[Sequence[int]],
    v: int,
    x: int,
    y: int,
) -> list[int] | None:
    """Given induced P_3 (x - v - y), find shortest path x..y avoiding {v} union (N(v) \\ {x, y})."""
    forbidden = set(adj[v])
    forbidden.add(v)
    forbidden.discard(x)
    forbidden.discard(y)

    parent = [-1] * num_nodes
    parent[x] = x
    q: deque[int] = deque([x])
    while q:
        u = q.popleft()
        if u == y:
            path: list[int] = []
            cur = y
            while cur != x:
                path.append(cur)
                cur = parent[cur]
            path.append(x)
            path.reverse()
            return [v] + path
        for w in adj[u]:
            if w in forbidden or parent[w] != -1:
                continue
            parent[w] = u
            q.append(w)
    return None


def _extract_induced_hole(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    adj: Sequence[Sequence[int]],
    hint_triple: tuple[int, int, int] | None,
) -> list[int]:
    """Guaranteed extraction of an induced chordless cycle C_k (k >= 4) in any non-chordal graph."""
    if hint_triple is not None:
        v, x, y = hint_triple
        cyc = _find_induced_hole_from_triple(num_nodes, adj, v, x, y)
        if cyc is not None and verify_induced_cycle(num_nodes, edges, cyc)["verified"]:
            return cyc

    adj_sets = [set(nbrs) for nbrs in adj]
    for v in range(num_nodes):
        nbrs = adj[v]
        for i in range(len(nbrs)):
            x = nbrs[i]
            for j in range(i + 1, len(nbrs)):
                y = nbrs[j]
                if y not in adj_sets[x]:
                    cyc = _find_induced_hole_from_triple(num_nodes, adj, v, x, y)
                    if cyc is not None and verify_induced_cycle(num_nodes, edges, cyc)["verified"]:
                        return cyc
    raise GraphOracleError("Internal chordal refutation error: non-chordal graph without induced hole.")


def solve_chordal_peo_and_max_clique(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    adj: Sequence[Sequence[int]],
    *,
    algorithm: str = "lexbfs",
) -> dict[str, Any]:
    """Exact LexBFS & MCS chordal recognition emitting verified PEO + max clique OR induced hole C_k."""
    if algorithm not in ("lexbfs", "mcs", "both"):
        raise GraphOracleError(f"Unsupported chordal algorithm {algorithm!r}; choose 'lexbfs', 'mcs', or 'both'.")

    peo_lex = _lexbfs_peo_candidate(num_nodes, adj)
    peo_mcs = _mcs_ordering(num_nodes, adj)

    ok_lex, viol_lex, cliques_lex = verify_peo_ordering(num_nodes, adj, peo_lex)
    ok_mcs, viol_mcs, cliques_mcs = verify_peo_ordering(num_nodes, adj, peo_mcs)

    if ok_lex != ok_mcs:
        raise GraphOracleError("Internal consistency error: LexBFS and MCS disagreed on chordality.")

    chosen_peo = peo_mcs if algorithm == "mcs" else peo_lex
    chosen_cliques = cliques_mcs if algorithm == "mcs" else cliques_lex
    chosen_viol = viol_mcs if algorithm == "mcs" else viol_lex

    if ok_lex:
        # Exact maximum clique from PEO later-neighborhoods
        max_clique = sorted(max(chosen_cliques, key=len))
        omega = len(max_clique)

        # Verify max_clique is indeed a clique in G
        edge_set = {(u, v) if u < v else (v, u) for u, v in edges}
        clique_verified = all(
            (min(max_clique[i], max_clique[j]), max(max_clique[i], max_clique[j])) in edge_set
            for i in range(omega)
            for j in range(i + 1, omega)
        )

        # Exact optimal coloring via reverse-PEO greedy coloring -> proves chi(G) == omega(G)!
        colors = [-1] * num_nodes
        for v in reversed(chosen_peo):
            used = {colors[u] for u in adj[v] if colors[u] != -1}
            c = 0
            while c in used:
                c += 1
            colors[v] = c
        num_colors_used = (max(colors) + 1) if colors else 0
        coloring_proper = all(colors[u] != colors[v] for u, v in edges) and all(0 <= c < omega for c in colors)
        chi_equals_omega = bool(coloring_proper and num_colors_used == omega)

        return {
            "num_nodes": num_nodes,
            "num_edges": len(edges),
            "is_chordal": True,
            "algorithm": algorithm,
            "lexbfs_mcs_agreement": True,
            "certificate_type": "perfect_elimination_ordering",
            "peo": chosen_peo,
            "lexbfs_peo": peo_lex,
            "mcs_peo": peo_mcs,
            "peo_verified": True,
            "max_clique": max_clique,
            "clique_number_omega": omega,
            "chromatic_number_chi": num_colors_used,
            "exact_treewidth": omega - 1,
            "optimal_coloring": colors,
            "clique_verified": clique_verified,
            "coloring_proper_verified": coloring_proper,
            "perfect_graph_chi_equals_omega": chi_equals_omega,
            "certificate_verified": bool(clique_verified and chi_equals_omega),
        }

    hole = _extract_induced_hole(num_nodes, edges, adj, chosen_viol)
    hole_ver = verify_induced_cycle(num_nodes, edges, hole)
    return {
        "num_nodes": num_nodes,
        "num_edges": len(edges),
        "is_chordal": False,
        "algorithm": algorithm,
        "lexbfs_mcs_agreement": True,
        "certificate_type": "induced_chordless_cycle",
        "induced_cycle": hole,
        "induced_cycle_length": len(hole),
        "induced_cycle_verification": hole_ver,
        "certificate_verified": bool(hole_ver["verified"]),
    }


# ===========================================================================
# ACTION 4: NICE TREE DECOMPOSITION & EXACT DP (MWIS + k-COLORING)
# ===========================================================================

def build_nice_tree_decomposition(
    bags: Sequence[Sequence[int]],
    tree_edges: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    """Convert any valid tree decomposition into a width-preserving Nice Tree Decomposition."""
    num_orig = len(bags)
    t_adj: list[list[int]] = [[] for _ in range(num_orig)]
    for a, b in tree_edges:
        t_adj[a].append(b)
        t_adj[b].append(a)

    # Root the original tree at bag 0
    children_orig: list[list[int]] = [[] for _ in range(num_orig)]
    visited = [False] * num_orig
    visited[0] = True
    q: deque[int] = deque([0])
    while q:
        u = q.popleft()
        for w in sorted(t_adj[u]):
            if not visited[w]:
                visited[w] = True
                children_orig[u].append(w)
                q.append(w)

    nodes: list[dict[str, Any]] = []

    def add_node(ntype: str, bag: list[int], children: list[int], vertex: int | None = None) -> int:
        nid = len(nodes)
        nodes.append({
            "id": nid,
            "type": ntype,
            "bag": sorted(bag),
            "children": list(children),
            "vertex": vertex,
        })
        return nid

    def chain_transition(child_id: int, target_bag: set[int]) -> int:
        """Transform child's bag to target_bag: ALWAYS FORGET FIRST, THEN INTRODUCE (preserves width!)."""
        cur_id = child_id
        cur_set = set(nodes[cur_id]["bag"])
        # 1. Forget vertices in cur_set \ target_bag
        for v in sorted(cur_set - target_bag):
            cur_set = cur_set - {v}
            cur_id = add_node("FORGET", sorted(cur_set), [cur_id], vertex=v)
        # 2. Introduce vertices in target_bag \ cur_set
        for v in sorted(target_bag - cur_set):
            cur_set = cur_set | {v}
            cur_id = add_node("INTRODUCE", sorted(cur_set), [cur_id], vertex=v)
        return cur_id

    def convert(orig_u: int) -> int:
        b_u = set(bags[orig_u])
        kids = children_orig[orig_u]
        if not kids:
            leaf_id = add_node("LEAF", [], [])
            return chain_transition(leaf_id, b_u)
        if len(kids) == 1:
            kid_nid = convert(kids[0])
            return chain_transition(kid_nid, b_u)

        # >= 2 children: binarize via JOIN nodes with identical bag b_u
        acc = chain_transition(convert(kids[0]), b_u)
        for k_orig in kids[1:]:
            rhs = chain_transition(convert(k_orig), b_u)
            acc = add_node("JOIN", sorted(b_u), [acc, rhs])
        return acc

    top_after_orig_root = convert(0)
    # Forget all vertices at the top so root bag is empty
    root_id = chain_transition(top_after_orig_root, set())

    nice_bags = [nd["bag"] for nd in nodes]
    nice_tree_edges: list[tuple[int, int]] = []
    for nd in nodes:
        for ch in nd["children"]:
            nice_tree_edges.append((nd["id"], ch))

    return {
        "root_id": root_id,
        "nodes": nodes,
        "bags": nice_bags,
        "tree_edges": nice_tree_edges,
        "num_nodes": len(nodes),
        "width": max((len(b) for b in nice_bags), default=1) - 1,
    }


def verify_nice_tree_decomposition(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    nice_td: Mapping[str, Any],
) -> dict[str, Any]:
    """Independently verify both Nice Tree Decomposition node rules AND all 3 RS axioms."""
    nodes = nice_td["nodes"]
    root_id = nice_td["root_id"]
    nice_rules_ok = bool(nodes[root_id]["bag"] == [])

    for nd in nodes:
        t = nd["type"]
        b = set(nd["bag"])
        ch = nd["children"]
        v = nd["vertex"]
        if t == "LEAF":
            if len(ch) != 0 or len(b) != 0:
                nice_rules_ok = False
        elif t == "INTRODUCE":
            if len(ch) != 1 or v is None:
                nice_rules_ok = False
            else:
                cb = set(nodes[ch[0]]["bag"])
                if v in cb or b != (cb | {v}):
                    nice_rules_ok = False
        elif t == "FORGET":
            if len(ch) != 1 or v is None:
                nice_rules_ok = False
            else:
                cb = set(nodes[ch[0]]["bag"])
                if v not in cb or b != (cb - {v}):
                    nice_rules_ok = False
        elif t == "JOIN":
            if len(ch) != 2:
                nice_rules_ok = False
            else:
                cb1 = set(nodes[ch[0]]["bag"])
                cb2 = set(nodes[ch[1]]["bag"])
                if not (b == cb1 == cb2):
                    nice_rules_ok = False
        else:
            nice_rules_ok = False

    rs_ver = verify_tree_decomposition(num_nodes, edges, nice_td["bags"], nice_td["tree_edges"])
    return {
        "nice_rules_verified": nice_rules_ok,
        "robertson_seymour_verified": rs_ver["all_axioms_verified"],
        "verified_width": rs_ver["verified_width"],
        "verified": bool(nice_rules_ok and rs_ver["all_axioms_verified"]),
    }


def _solve_mwis_nice_td(
    num_nodes: int,
    adj_sets: Sequence[set[int]],
    weights: Sequence[Fraction],
    nice_td: Mapping[str, Any],
) -> dict[str, Any]:
    """Exact O(2^tw * n) MWIS DP over a Nice Tree Decomposition in exact Fraction arithmetic."""
    nodes = nice_td["nodes"]
    root_id = int(nice_td["root_id"])
    # Post-order traversal (iterative)
    post_order: list[int] = []
    stack: list[tuple[int, bool]] = [(root_id, False)]
    while stack:
        nid, expanded = stack.pop()
        if expanded:
            post_order.append(nid)
        else:
            stack.append((nid, True))
            for ch in nodes[nid]["children"]:
                stack.append((ch, False))

    dp: list[dict[int, Fraction]] = [{} for _ in range(len(nodes))]
    # For FORGET nodes: choice[nid][mask_t] -> bool (whether forgotten vertex v was chosen)
    forget_choice: dict[int, dict[int, bool]] = {}
    total_states_processed = 0

    for nid in post_order:
        nd = nodes[nid]
        ntype = nd["type"]
        bag: list[int] = nd["bag"]

        if ntype == "LEAF":
            dp[nid] = {0: Fraction(0)}
            total_states_processed += 1

        elif ntype == "INTRODUCE":
            cid = nd["children"][0]
            cbag: list[int] = nodes[cid]["bag"]
            v = int(nd["vertex"])
            v_pos = bag.index(v)
            # Map bit positions from cbag -> bag
            c_to_b_pos = [bag.index(u) for u in cbag]
            # Bitmask of neighbors of v within cbag
            v_nbr_cmask = 0
            for ci, u in enumerate(cbag):
                if u in adj_sets[v]:
                    v_nbr_cmask |= 1 << ci
            wv = weights[v]
            table: dict[int, Fraction] = {}
            for cmask, cval in dp[cid].items():
                # Map cmask to bag bit positions
                bmask0 = 0
                mm = cmask
                while mm:
                    lsb = mm & -mm
                    ci = lsb.bit_length() - 1
                    bmask0 |= 1 << c_to_b_pos[ci]
                    mm ^= lsb
                table[bmask0] = cval
                if (cmask & v_nbr_cmask) == 0:
                    bmask1 = bmask0 | (1 << v_pos)
                    table[bmask1] = cval + wv
            dp[nid] = table
            total_states_processed += len(table)

        elif ntype == "FORGET":
            cid = nd["children"][0]
            cbag = nodes[cid]["bag"]
            v = int(nd["vertex"])
            v_cpos = cbag.index(v)
            # Map positions in cbag (excluding v_cpos) -> bag
            low_mask = (1 << v_cpos) - 1
            table = {}
            choices: dict[int, bool] = {}
            for cmask, cval in dp[cid].items():
                took_v = bool((cmask >> v_cpos) & 1)
                bmask = (cmask & low_mask) | ((cmask >> (v_cpos + 1)) << v_cpos)
                prev = table.get(bmask)
                if prev is None or cval > prev:
                    table[bmask] = cval
                    choices[bmask] = took_v
            dp[nid] = table
            forget_choice[nid] = choices
            total_states_processed += len(table)

        elif ntype == "JOIN":
            c1, c2 = nd["children"]
            t1, t2 = dp[c1], dp[c2]
            bag_weights = [weights[u] for u in bag]
            table = {}
            # Iterate over smaller dict
            small, big = (t1, t2) if len(t1) <= len(t2) else (t2, t1)
            for mask, v1 in small.items():
                v2 = big.get(mask)
                if v2 is not None:
                    overlap_w = Fraction(0)
                    mm = mask
                    while mm:
                        lsb = mm & -mm
                        bi = lsb.bit_length() - 1
                        overlap_w += bag_weights[bi]
                        mm ^= lsb
                    table[mask] = v1 + v2 - overlap_w
            dp[nid] = table
            total_states_processed += len(table)

    opt_val = dp[root_id][0]

    # Top-down exact witness reconstruction
    chosen_set: set[int] = set()
    rec_stack: list[tuple[int, int]] = [(root_id, 0)]
    while rec_stack:
        nid, bmask = rec_stack.pop()
        nd = nodes[nid]
        ntype = nd["type"]
        bag = nd["bag"]
        if ntype == "LEAF":
            continue
        elif ntype == "INTRODUCE":
            cid = nd["children"][0]
            cbag = nodes[cid]["bag"]
            v = int(nd["vertex"])
            v_pos = bag.index(v)
            low_mask = (1 << v_pos) - 1
            cmask = (bmask & low_mask) | ((bmask >> (v_pos + 1)) << v_pos)
            rec_stack.append((cid, cmask))
        elif ntype == "FORGET":
            cid = nd["children"][0]
            cbag = nodes[cid]["bag"]
            v = int(nd["vertex"])
            v_cpos = cbag.index(v)
            took_v = forget_choice[nid][bmask]
            if took_v:
                chosen_set.add(v)
            low_mask = (1 << v_cpos) - 1
            cmask = (bmask & low_mask) | ((bmask >> v_cpos) << (v_cpos + 1))
            if took_v:
                cmask |= 1 << v_cpos
            rec_stack.append((cid, cmask))
        elif ntype == "JOIN":
            c1, c2 = nd["children"]
            rec_stack.append((c1, bmask))
            rec_stack.append((c2, bmask))

    independent_set = sorted(chosen_set)
    # Independently verify independence & exact weight sum
    is_independent = True
    for i in range(len(independent_set)):
        u = independent_set[i]
        for j in range(i + 1, len(independent_set)):
            if independent_set[j] in adj_sets[u]:
                is_independent = False
                break
        if not is_independent:
            break
    recomputed_weight = sum((weights[v] for v in independent_set), Fraction(0))
    weight_matches = recomputed_weight == opt_val

    return {
        "optimal_weight": float(opt_val),
        "optimal_weight_rational": _frac_str(opt_val),
        "independent_set": independent_set,
        "independent_set_size": len(independent_set),
        "dp_states_processed": total_states_processed,
        "is_independent_verified": is_independent,
        "weight_sum_verified": weight_matches,
        "verified": bool(is_independent and weight_matches),
    }


def _solve_k_coloring_nice_td(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    adj_sets: Sequence[set[int]],
    k: int,
    nice_td: Mapping[str, Any],
) -> dict[str, Any]:
    """Exact O(k^(tw+1) * n) k-coloring decision, chromatic count P(G, k), and witness coloring."""
    nodes = nice_td["nodes"]
    root_id = int(nice_td["root_id"])

    post_order: list[int] = []
    stack: list[tuple[int, bool]] = [(root_id, False)]
    while stack:
        nid, expanded = stack.pop()
        if expanded:
            post_order.append(nid)
        else:
            stack.append((nid, True))
            for ch in nodes[nid]["children"]:
                stack.append((ch, False))

    cnt: list[dict[tuple[int, ...], int]] = [{} for _ in range(len(nodes))]
    forget_witness: dict[int, dict[tuple[int, ...], int]] = {}
    max_table_size = 0
    total_states_processed = 0

    for nid in post_order:
        nd = nodes[nid]
        ntype = nd["type"]
        bag: list[int] = nd["bag"]

        if ntype == "LEAF":
            cnt[nid] = {(): 1}
            total_states_processed += 1

        elif ntype == "INTRODUCE":
            cid = nd["children"][0]
            cbag: list[int] = nodes[cid]["bag"]
            v = int(nd["vertex"])
            v_pos = bag.index(v)
            nbr_cindices = [ci for ci, u in enumerate(cbag) if u in adj_sets[v]]
            table: dict[tuple[int, ...], int] = {}
            for col_c, ways in cnt[cid].items():
                forbidden_colors = {col_c[ci] for ci in nbr_cindices}
                prefix = col_c[:v_pos]
                suffix = col_c[v_pos:]
                for clr in range(k):
                    if clr not in forbidden_colors:
                        new_col = prefix + (clr,) + suffix
                        table[new_col] = ways
                        if len(table) > MAX_TW_DP_COLOR_STATES:
                            raise GraphOracleError(
                                f"k-coloring DP state table exceeded cap ({MAX_TW_DP_COLOR_STATES})."
                            )
            cnt[nid] = table
            if len(table) > max_table_size:
                max_table_size = len(table)
            total_states_processed += len(table)

        elif ntype == "FORGET":
            cid = nd["children"][0]
            cbag = nodes[cid]["bag"]
            v = int(nd["vertex"])
            v_cpos = cbag.index(v)
            table = {}
            wit: dict[tuple[int, ...], int] = {}
            for col_c, ways in cnt[cid].items():
                bcol = col_c[:v_cpos] + col_c[v_cpos + 1 :]
                if bcol not in table:
                    table[bcol] = ways
                    wit[bcol] = col_c[v_cpos]
                else:
                    table[bcol] += ways
            cnt[nid] = table
            forget_witness[nid] = wit
            if len(table) > max_table_size:
                max_table_size = len(table)
            total_states_processed += len(table)

        elif ntype == "JOIN":
            c1, c2 = nd["children"]
            t1, t2 = cnt[c1], cnt[c2]
            small, big = (t1, t2) if len(t1) <= len(t2) else (t2, t1)
            table = {}
            for col, w1 in small.items():
                w2 = big.get(col)
                if w2 is not None:
                    table[col] = w1 * w2
            cnt[nid] = table
            if len(table) > max_table_size:
                max_table_size = len(table)
            total_states_processed += len(table)

    total_colorings = cnt[root_id].get((), 0)
    is_colorable = total_colorings > 0

    coloring: list[int] | None = None
    coloring_verified = True
    if is_colorable:
        colors = [-1] * num_nodes
        rec_stack: list[tuple[int, tuple[int, ...]]] = [(root_id, ())]
        while rec_stack:
            nid, bcol = rec_stack.pop()
            nd = nodes[nid]
            ntype = nd["type"]
            bag = nd["bag"]
            if ntype == "LEAF":
                continue
            elif ntype == "INTRODUCE":
                cid = nd["children"][0]
                v = int(nd["vertex"])
                v_pos = bag.index(v)
                ccol = bcol[:v_pos] + bcol[v_pos + 1 :]
                rec_stack.append((cid, ccol))
            elif ntype == "FORGET":
                cid = nd["children"][0]
                cbag = nodes[cid]["bag"]
                v = int(nd["vertex"])
                v_cpos = cbag.index(v)
                v_clr = forget_witness[nid][bcol]
                colors[v] = v_clr
                ccol = bcol[:v_cpos] + (v_clr,) + bcol[v_cpos:]
                rec_stack.append((cid, ccol))
            elif ntype == "JOIN":
                c1, c2 = nd["children"]
                rec_stack.append((c1, bcol))
                rec_stack.append((c2, bcol))
        coloring = colors
        coloring_verified = (
            all(0 <= c < k for c in coloring)
            and all(coloring[u] != coloring[v] for u, v in edges)
        )

    # Exact integer may exceed float64 precision on large graphs -> always report as exact string too!
    count_int_safe = total_colorings if total_colorings <= (1 << 53) else None
    return {
        "k": k,
        "is_k_colorable": is_colorable,
        "num_proper_k_colorings": count_int_safe,
        "num_proper_k_colorings_exact_str": str(total_colorings),
        "coloring": coloring,
        "coloring_proper_verified": bool(coloring_verified) if is_colorable else True,
        "max_dp_table_size": max_table_size,
        "dp_states_processed": total_states_processed,
        "verified": bool(coloring_verified),
    }


def _brute_force_mwis(
    num_nodes: int,
    adj_masks: Sequence[int],
    weights: Sequence[Fraction],
) -> tuple[Fraction, list[int]]:
    """Independent exact branch-and-bound / exhaustive MWIS reference for cross-checking small graphs."""
    best_w = Fraction(0)
    best_mask = 0
    # Precompute positive suffix sum upper bound for pruning
    pos_suffix = [Fraction(0)] * (num_nodes + 1)
    for i in range(num_nodes - 1, -1, -1):
        pos_suffix[i] = pos_suffix[i + 1] + (weights[i] if weights[i] > 0 else Fraction(0))

    def dfs(idx: int, cur_mask: int, cur_w: Fraction) -> None:
        nonlocal best_w, best_mask
        if cur_w + pos_suffix[idx] <= best_w:
            return
        if idx == num_nodes:
            if cur_w > best_w:
                best_w = cur_w
                best_mask = cur_mask
            return
        # Branch 1: include idx if independent of cur_mask
        if (cur_mask & adj_masks[idx]) == 0 and weights[idx] > 0:
            dfs(idx + 1, cur_mask | (1 << idx), cur_w + weights[idx])
        # Branch 2: exclude idx
        dfs(idx + 1, cur_mask, cur_w)

    dfs(0, 0, Fraction(0))
    chosen = [v for v in range(num_nodes) if (best_mask >> v) & 1]
    return best_w, chosen


def _brute_force_k_coloring_count(
    num_nodes: int,
    adj: Sequence[Sequence[int]],
    k: int,
) -> int:
    """Independent exact backtracking count of all proper k-colorings for small graphs."""
    colors = [-1] * num_nodes
    # Only consider neighbors with smaller index for fast incremental feasibility check
    prev_nbrs = [[u for u in adj[v] if u < v] for v in range(num_nodes)]

    def bt(v: int) -> int:
        if v == num_nodes:
            return 1
        used = {colors[u] for u in prev_nbrs[v]}
        total = 0
        for c in range(k):
            if c not in used:
                colors[v] = c
                total += bt(v + 1)
        colors[v] = -1
        return total

    return bt(0)


def solve_treewidth_dp_mwis_and_coloring(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    adj: Sequence[Sequence[int]],
    *,
    weights: Sequence[Fraction] | None = None,
    k: int = 3,
    solve_mwis: bool = True,
    solve_coloring: bool = True,
    verify_brute_force: bool = True,
) -> dict[str, Any]:
    """Build nice tree decomposition, run exact MWIS & k-coloring DP, and cross-check vs brute force."""
    if not (1 <= k <= MAX_TW_DP_MAX_K):
        raise GraphOracleError(f"'k' must be between 1 and {MAX_TW_DP_MAX_K}, got {k}.")
    if weights is None:
        w_fracs = [Fraction(1) for _ in range(num_nodes)]
    else:
        if len(weights) != num_nodes:
            raise GraphOracleError(f"'weights' length {len(weights)} must equal num_nodes {num_nodes}.")
        w_fracs = list(weights)

    tw_res = solve_exact_treewidth_and_decomposition(num_nodes, edges, adj)
    td = tw_res["tree_decomposition"]
    decomp_width = int(td["width"])
    orig_bags = td["bags"]
    orig_te = [(int(e[0]), int(e[1])) for e in td["tree_edges"]]

    nice_td = build_nice_tree_decomposition(orig_bags, orig_te)
    nice_ver = verify_nice_tree_decomposition(num_nodes, edges, nice_td)

    adj_sets = [set(nbrs) for nbrs in adj]
    adj_masks = [0] * num_nodes
    for u, v in edges:
        adj_masks[u] |= 1 << v
        adj_masks[v] |= 1 << u

    mwis_res: dict[str, Any] | None = None
    mwis_bf: dict[str, Any] | None = None
    if solve_mwis:
        if decomp_width > MAX_TW_DP_MWIS_WIDTH:
            raise GraphOracleError(
                f"Decomposition width {decomp_width} exceeds MWIS DP cap {MAX_TW_DP_MWIS_WIDTH}."
            )
        mwis_res = _solve_mwis_nice_td(num_nodes, adj_sets, w_fracs, nice_td)
        if verify_brute_force and num_nodes <= 18:
            bf_w, bf_set = _brute_force_mwis(num_nodes, adj_masks, w_fracs)
            exact_match = _frac_str(bf_w) == mwis_res["optimal_weight_rational"]
            mwis_bf = {
                "executed": True,
                "brute_force_weight": float(bf_w),
                "brute_force_weight_rational": _frac_str(bf_w),
                "brute_force_sample_set": bf_set,
                "matches_treewidth_dp_exact": exact_match,
            }
        else:
            mwis_bf = {"executed": False, "reason": "Graph exceeds brute-force cross-check cutoff."}

    coloring_res: dict[str, Any] | None = None
    coloring_bf: dict[str, Any] | None = None
    if solve_coloring:
        coloring_res = _solve_k_coloring_nice_td(num_nodes, edges, adj_sets, k, nice_td)
        if verify_brute_force and num_nodes <= 11 and (k ** num_nodes) <= 250_000:
            bf_cnt = _brute_force_k_coloring_count(num_nodes, adj, k)
            cnt_match = str(bf_cnt) == coloring_res["num_proper_k_colorings_exact_str"]
            dec_match = (bf_cnt > 0) == bool(coloring_res["is_k_colorable"])
            coloring_bf = {
                "executed": True,
                "brute_force_count": bf_cnt,
                "decision_matches_treewidth_dp": dec_match,
                "count_matches_treewidth_dp_exact": cnt_match,
            }
        else:
            coloring_bf = {"executed": False, "reason": "Graph exceeds brute-force k-coloring cutoff."}

    cert_ok = bool(nice_ver["verified"])
    if mwis_res is not None:
        cert_ok = cert_ok and bool(mwis_res["verified"])
        if mwis_bf and mwis_bf.get("executed"):
            cert_ok = cert_ok and bool(mwis_bf["matches_treewidth_dp_exact"])
    if coloring_res is not None:
        cert_ok = cert_ok and bool(coloring_res["verified"])
        if coloring_bf and coloring_bf.get("executed"):
            cert_ok = cert_ok and bool(
                coloring_bf["decision_matches_treewidth_dp"]
                and coloring_bf["count_matches_treewidth_dp_exact"]
            )

    return {
        "num_nodes": num_nodes,
        "num_edges": len(edges),
        "treewidth_upper_bound": decomp_width,
        "treewidth_is_exact": bool(tw_res["is_exact"]),
        "nice_tree_decomposition": {
            "num_nice_nodes": nice_td["num_nodes"],
            "root_id": nice_td["root_id"],
            "width": nice_td["width"],
            "verification": nice_ver,
        },
        "mwis": mwis_res,
        "mwis_brute_force_crosscheck": mwis_bf,
        "k_coloring": coloring_res,
        "k_coloring_brute_force_crosscheck": coloring_bf,
        "certificate_verified": cert_ok,
    }


# ===========================================================================
# ACTION 5: MINOR CONTRACTION & BICONNECTED BLOCK-CUT VERIFIER
# ===========================================================================

def _named_target_minor(name: str) -> tuple[int, list[tuple[int, int]]]:
    key = name.strip().upper().replace("_", "").replace(",", "")
    if key == "K5":
        return 5, [(i, j) for i in range(5) for j in range(i + 1, 5)]
    if key == "K4":
        return 4, [(i, j) for i in range(4) for j in range(i + 1, 4)]
    if key == "K3":
        return 3, [(0, 1), (1, 2), (0, 2)]
    if key == "K33":
        return 6, [(i, 3 + j) for i in range(3) for j in range(3)]
    raise GraphOracleError(f"Unknown named target_minor {name!r}; supported: 'K3', 'K4', 'K5', 'K3,3', or custom dict.")


def _find_graph_isomorphism(
    n1: int,
    edges1: Sequence[tuple[int, int]],
    n2: int,
    edges2: Sequence[tuple[int, int]],
) -> tuple[bool, list[int] | None]:
    """Exact graph isomorphism check for small minor graphs (n <= 10) returning bijection 1 -> 2."""
    if n1 != n2 or len(edges1) != len(edges2):
        return False, None
    adj1 = [set() for _ in range(n1)]
    adj2 = [set() for _ in range(n2)]
    for u, v in edges1:
        adj1[u].add(v)
        adj1[v].add(u)
    for u, v in edges2:
        adj2[u].add(v)
        adj2[v].add(u)
    deg1 = sorted(len(s) for s in adj1)
    deg2 = sorted(len(s) for s in adj2)
    if deg1 != deg2:
        return False, None
    # Complete graph shortcut (exact!)
    if len(edges1) == n1 * (n1 - 1) // 2:
        return True, list(range(n1))
    if n1 > 10:
        raise GraphOracleError(f"Exact minor isomorphism verification capped at 10 vertices, got {n1}.")

    mapping = [-1] * n1
    used = [False] * n2
    order = sorted(range(n1), key=lambda u: -len(adj1[u]))

    def bt(pos: int) -> bool:
        if pos == n1:
            return True
        u = order[pos]
        du = len(adj1[u])
        for cand in range(n2):
            if used[cand] or len(adj2[cand]) != du:
                continue
            ok = True
            for prev_idx in range(pos):
                pu = order[prev_idx]
                pv = mapping[pu]
                if (pu in adj1[u]) != (pv in adj2[cand]):
                    ok = False
                    break
            if ok:
                mapping[u] = cand
                used[cand] = True
                if bt(pos + 1):
                    return True
                mapping[u] = -1
                used[cand] = False
        return False

    if bt(0):
        return True, mapping
    return False, None


def verify_and_contract_minor(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    adj: Sequence[Sequence[int]],
    *,
    contraction_edges: Sequence[tuple[int, int]] | None = None,
    delete_edges: Sequence[tuple[int, int]] | None = None,
    delete_vertices: Sequence[int] | None = None,
    branch_sets: Sequence[Sequence[int]] | None = None,
    target_minor: str | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply edge contractions / branch sets and independently verify Robertson-Seymour minor model."""
    edge_set = {(u, v) if u < v else (v, u) for u, v in edges}
    adj_sets = [set(nbrs) for nbrs in adj]

    del_v_set: set[int] = set()
    if delete_vertices is not None:
        for v in delete_vertices:
            if not (0 <= v < num_nodes):
                raise GraphOracleError(f"delete_vertices contains out-of-range vertex {v}.")
            del_v_set.add(v)

    del_e_set: set[tuple[int, int]] = set()
    if delete_edges is not None:
        for u, v in delete_edges:
            e = (u, v) if u < v else (v, u)
            if e not in edge_set:
                raise GraphOracleError(f"delete_edges contains non-existent edge {list(e)}.")
            del_e_set.add(e)

    surviving_edges = {
        e for e in edge_set if e not in del_e_set and e[0] not in del_v_set and e[1] not in del_v_set
    }

    computed_branch_sets: list[list[int]] = []
    contracted_edges_list: list[list[int]] = []

    if branch_sets is not None:
        if contraction_edges is not None:
            raise GraphOracleError("Provide either 'contraction_edges' or 'branch_sets', not both.")
        for idx, bs in enumerate(branch_sets):
            if not bs:
                raise GraphOracleError(f"branch_sets[{idx}] must be non-empty.")
            cleaned = sorted(set(bs))
            for v in cleaned:
                if not (0 <= v < num_nodes):
                    raise GraphOracleError(f"branch_sets[{idx}] vertex {v} out of range.")
                if v in del_v_set:
                    raise GraphOracleError(f"branch_sets[{idx}] uses deleted vertex {v}.")
            computed_branch_sets.append(cleaned)
    else:
        ce_list = list(contraction_edges) if contraction_edges is not None else []
        ce_adj: dict[int, list[int]] = {v: [] for v in range(num_nodes) if v not in del_v_set}
        for u, v in ce_list:
            e = (u, v) if u < v else (v, u)
            if e not in surviving_edges:
                raise GraphOracleError(
                    f"Contraction edge {list(e)} does not exist in surviving graph E(G)."
                )
            ce_adj[e[0]].append(e[1])
            ce_adj[e[1]].append(e[0])
            contracted_edges_list.append([e[0], e[1]])

        # Connected components of contracted edges form exact branch sets!
        vis: set[int] = set()
        for v in sorted(ce_adj.keys()):
            if v in vis:
                continue
            comp: list[int] = []
            q: deque[int] = deque([v])
            vis.add(v)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nxt in ce_adj[cur]:
                    if nxt not in vis:
                        vis.add(nxt)
                        q.append(nxt)
            comp.sort()
            computed_branch_sets.append(comp)

    # Independent Robertson-Seymour minor model verification:
    # 1. Pairwise disjointness
    seen_vs: set[int] = set()
    pairwise_disjoint = True
    for bs in computed_branch_sets:
        for v in bs:
            if v in seen_vs:
                pairwise_disjoint = False
            seen_vs.add(v)

    # 2. Every branch set induces a connected subgraph in surviving G
    all_branch_sets_connected = True
    for bs in computed_branch_sets:
        bset = set(bs)
        q_b: deque[int] = deque([bs[0]])
        vis_b = {bs[0]}
        while q_b:
            cur = q_b.popleft()
            for nxt in adj_sets[cur]:
                if nxt in bset and nxt not in vis_b:
                    e = (cur, nxt) if cur < nxt else (nxt, cur)
                    if e in surviving_edges:
                        vis_b.add(nxt)
                        q_b.append(nxt)
        if len(vis_b) != len(bset):
            all_branch_sets_connected = False
            break

    # 3. Construct contracted minor graph H with explicit witnessing edges in G
    v_to_bs: dict[int, int] = {}
    for bid, bs in enumerate(computed_branch_sets):
        for v in bs:
            v_to_bs[v] = bid

    minor_edge_witnesses: dict[tuple[int, int], list[int]] = {}
    for u, v in sorted(surviving_edges):
        bu = v_to_bs.get(u)
        bv = v_to_bs.get(v)
        if bu is not None and bv is not None and bu != bv:
            me = (bu, bv) if bu < bv else (bv, bu)
            if me not in minor_edge_witnesses:
                minor_edge_witnesses[me] = [u, v]

    minor_edges = sorted(minor_edge_witnesses.keys())
    num_minor_nodes = len(computed_branch_sets)
    witness_edges_valid = all(
        (min(w[0], w[1]), max(w[0], w[1])) in surviving_edges
        and {v_to_bs[w[0]], v_to_bs[w[1]]} == {me[0], me[1]}
        for me, w in minor_edge_witnesses.items()
    )

    minor_model_valid = bool(pairwise_disjoint and all_branch_sets_connected and witness_edges_valid)

    # 4. Optional exact isomorphism / containment check against target_minor
    target_check: dict[str, Any] | None = None
    if target_minor is not None:
        if isinstance(target_minor, str):
            tn, tedges = _named_target_minor(target_minor)
            tlabel = target_minor
        elif isinstance(target_minor, Mapping):
            tn, tedges, _, _ = _parse_undirected_graph(
                target_minor.get("num_nodes"),
                target_minor.get("edges", []),
                max_nodes=10,
                max_edges=45,
            )
            tlabel = str(target_minor.get("name", "custom_target"))
        else:
            raise GraphOracleError("'target_minor' must be a string ('K5', 'K3,3', 'K4', 'K3') or graph dict.")

        iso_exact, iso_map = _find_graph_isomorphism(num_minor_nodes, minor_edges, tn, tedges)
        # Independently verify isomorphism bijection if found
        iso_verified = False
        if iso_exact and iso_map is not None:
            t_set = {(min(a, b), max(a, b)) for a, b in tedges}
            mapped_set = {(min(iso_map[a], iso_map[b]), max(iso_map[a], iso_map[b])) for a, b in minor_edges}
            iso_verified = (len(set(iso_map)) == tn) and (mapped_set == t_set)

        target_check = {
            "target_name": tlabel,
            "target_num_nodes": tn,
            "target_num_edges": len(tedges),
            "is_exact_isomorphic": bool(iso_exact and iso_verified),
            "isomorphism_map_minor_to_target": iso_map,
            "verified": bool(iso_exact and iso_verified),
        }

    return {
        "minor_num_nodes": num_minor_nodes,
        "minor_num_edges": len(minor_edges),
        "minor_edges": [[a, b] for a, b in minor_edges],
        "branch_sets": computed_branch_sets,
        "contracted_edges": contracted_edges_list,
        "minor_edge_witnesses": {f"{a}-{b}": w for (a, b), w in minor_edge_witnesses.items()},
        "pairwise_disjoint_verified": pairwise_disjoint,
        "all_branch_sets_connected_verified": all_branch_sets_connected,
        "witness_edges_verified": witness_edges_valid,
        "is_valid_minor_model": minor_model_valid,
        "target_minor_check": target_check,
        "verified": bool(
            minor_model_valid and (target_check["verified"] if target_check is not None else True)
        ),
    }


# ===========================================================================
# ACTION ENTRYPOINTS
# ===========================================================================

def _merge_preset_params(
    params: Mapping[str, Any],
    default_preset: str,
) -> tuple[dict[str, Any], str | None]:
    presets = _canonical_graph_presets()
    preset_name = params.get("preset")
    if preset_name is not None:
        if not isinstance(preset_name, str) or preset_name not in presets:
            raise GraphOracleError(
                f"Unknown preset {preset_name!r}; valid presets: {sorted(presets.keys())}."
            )
        merged = copy.deepcopy(presets[preset_name])
        for k, v in params.items():
            if k != "preset":
                merged[k] = v
        return merged, preset_name
    if "num_nodes" not in params and "edges" not in params:
        merged = copy.deepcopy(presets[default_preset])
        for k, v in params.items():
            merged[k] = v
        return merged, default_preset
    return dict(params), None


def action_exact_treewidth_and_decomposition(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    merged, preset_name = _merge_preset_params(params, "petersen")
    num_nodes, edges, adj, meta = _parse_undirected_graph(
        merged.get("num_nodes"),
        merged.get("edges", []),
        max_nodes=MAX_TREEWIDTH_NODES,
        max_edges=MAX_TREEWIDTH_EDGES,
    )
    exact_cutoff = _to_exact_int(
        merged.get("exact_cutoff", MAX_TREEWIDTH_EXACT_NODES),
        "exact_cutoff",
        min_val=1,
        max_val=MAX_TREEWIDTH_EXACT_NODES,
    )
    res = solve_exact_treewidth_and_decomposition(num_nodes, edges, adj, exact_cutoff=exact_cutoff)
    res["preset"] = preset_name
    res["graph_normalization"] = meta
    return _finalize_ok("exact_treewidth_and_decomposition", res, start_t)


def action_planarity_embedding_or_kuratowski(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    merged, preset_name = _merge_preset_params(params, "petersen")
    num_nodes, edges, adj, meta = _parse_undirected_graph(
        merged.get("num_nodes"),
        merged.get("edges", []),
        max_nodes=MAX_PLANAR_NODES,
        max_edges=MAX_PLANAR_EDGES,
    )
    res = solve_planarity_or_kuratowski(num_nodes, edges, adj)
    res["preset"] = preset_name
    res["graph_normalization"] = meta
    return _finalize_ok("planarity_embedding_or_kuratowski_witness", res, start_t)


def action_chordal_peo_and_max_clique(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    merged, preset_name = _merge_preset_params(params, "chordal_triangulated_9")
    num_nodes, edges, adj, meta = _parse_undirected_graph(
        merged.get("num_nodes"),
        merged.get("edges", []),
        max_nodes=MAX_CHORDAL_NODES,
        max_edges=MAX_CHORDAL_EDGES,
    )
    algorithm = str(merged.get("algorithm", "lexbfs")).strip().lower()
    res = solve_chordal_peo_and_max_clique(num_nodes, edges, adj, algorithm=algorithm)
    res["preset"] = preset_name
    res["graph_normalization"] = meta
    return _finalize_ok("chordal_peo_and_max_clique_mcs", res, start_t)


def action_treewidth_dp_mwis_and_coloring(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    merged, preset_name = _merge_preset_params(params, "petersen")
    num_nodes, edges, adj, meta = _parse_undirected_graph(
        merged.get("num_nodes"),
        merged.get("edges", []),
        max_nodes=MAX_TW_DP_NODES,
        max_edges=MAX_TW_DP_EDGES,
    )
    raw_weights = merged.get("weights")
    weights: list[Fraction] | None = None
    if raw_weights is not None:
        if not isinstance(raw_weights, (list, tuple)):
            raise GraphOracleError("'weights' must be a list of numbers/rationals.")
        if len(raw_weights) != num_nodes:
            raise GraphOracleError(f"'weights' length {len(raw_weights)} != num_nodes {num_nodes}.")
        weights = [_to_exact_fraction(w, f"weights[{i}]") for i, w in enumerate(raw_weights)]

    k = _to_exact_int(merged.get("k", 3), "k", min_val=1, max_val=MAX_TW_DP_MAX_K)
    solve_mwis = bool(merged.get("solve_mwis", True))
    solve_coloring = bool(merged.get("solve_coloring", True))
    verify_bf = bool(merged.get("verify_brute_force", True))

    res = solve_treewidth_dp_mwis_and_coloring(
        num_nodes,
        edges,
        adj,
        weights=weights,
        k=k,
        solve_mwis=solve_mwis,
        solve_coloring=solve_coloring,
        verify_brute_force=verify_bf,
    )
    res["preset"] = preset_name
    res["graph_normalization"] = meta
    return _finalize_ok("treewidth_dp_exact_mwis_and_3coloring", res, start_t)


def action_minor_contraction_and_block_cut(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    merged, preset_name = _merge_preset_params(params, "petersen")
    num_nodes, edges, adj, meta = _parse_undirected_graph(
        merged.get("num_nodes"),
        merged.get("edges", []),
        max_nodes=MAX_MINOR_NODES,
        max_edges=MAX_MINOR_EDGES,
    )
    tarjan = compute_biconnected_components(num_nodes, adj)
    tarjan_ver = verify_tarjan_biconnected_outputs(num_nodes, edges, adj, tarjan)

    raw_ce = merged.get("contraction_edges")
    ce_parsed: list[tuple[int, int]] | None = None
    if raw_ce is not None:
        if not isinstance(raw_ce, (list, tuple)):
            raise GraphOracleError("'contraction_edges' must be a list of [u, v] pairs.")
        ce_parsed = []
        for idx, item in enumerate(raw_ce):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise GraphOracleError(f"contraction_edges[{idx}] must be [u, v].")
            u = _to_exact_int(item[0], f"contraction_edges[{idx}][0]", min_val=0, max_val=num_nodes - 1)
            v = _to_exact_int(item[1], f"contraction_edges[{idx}][1]", min_val=0, max_val=num_nodes - 1)
            ce_parsed.append((u, v))

    raw_de = merged.get("delete_edges")
    de_parsed: list[tuple[int, int]] | None = None
    if raw_de is not None:
        if not isinstance(raw_de, (list, tuple)):
            raise GraphOracleError("'delete_edges' must be a list of [u, v] pairs.")
        de_parsed = []
        for idx, item in enumerate(raw_de):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise GraphOracleError(f"delete_edges[{idx}] must be [u, v].")
            u = _to_exact_int(item[0], f"delete_edges[{idx}][0]", min_val=0, max_val=num_nodes - 1)
            v = _to_exact_int(item[1], f"delete_edges[{idx}][1]", min_val=0, max_val=num_nodes - 1)
            de_parsed.append((u, v))

    raw_dv = merged.get("delete_vertices")
    dv_parsed: list[int] | None = None
    if raw_dv is not None:
        if not isinstance(raw_dv, (list, tuple)):
            raise GraphOracleError("'delete_vertices' must be a list of vertex integers.")
        dv_parsed = [_to_exact_int(v, f"delete_vertices[{i}]", min_val=0, max_val=num_nodes - 1) for i, v in enumerate(raw_dv)]

    raw_bs = merged.get("branch_sets")
    bs_parsed: list[list[int]] | None = None
    if raw_bs is not None:
        if not isinstance(raw_bs, (list, tuple)):
            raise GraphOracleError("'branch_sets' must be a list of vertex lists.")
        bs_parsed = []
        for bi, b in enumerate(raw_bs):
            if not isinstance(b, (list, tuple)):
                raise GraphOracleError(f"branch_sets[{bi}] must be a list of vertex integers.")
            bs_parsed.append([_to_exact_int(v, f"branch_sets[{bi}][{j}]", min_val=0, max_val=num_nodes - 1) for j, v in enumerate(b)])

    target_minor = merged.get("target_minor")
    minor_res: dict[str, Any] | None = None
    if ce_parsed is not None or bs_parsed is not None or de_parsed is not None or dv_parsed is not None or target_minor is not None:
        minor_res = verify_and_contract_minor(
            num_nodes,
            edges,
            adj,
            contraction_edges=ce_parsed,
            delete_edges=de_parsed,
            delete_vertices=dv_parsed,
            branch_sets=bs_parsed,
            target_minor=target_minor,
        )

    cert_ok = bool(tarjan_ver["verified"] and (minor_res["verified"] if minor_res is not None else True))
    res = {
        "num_nodes": num_nodes,
        "num_edges": len(edges),
        "preset": preset_name,
        "graph_normalization": meta,
        "biconnected_analysis": tarjan,
        "biconnected_verification": tarjan_ver,
        "minor_contraction": minor_res,
        "certificate_verified": cert_ok,
    }
    return _finalize_ok("minor_contraction_and_biconnected_block_cut", res, start_t)


# ===========================================================================
# UNIFIED FUZZER-PROOF DISPATCHER
# ===========================================================================

_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "exact_treewidth_and_decomposition": action_exact_treewidth_and_decomposition,
    "planarity_embedding_or_kuratowski_witness": action_planarity_embedding_or_kuratowski,
    "chordal_peo_and_max_clique_mcs": action_chordal_peo_and_max_clique,
    "treewidth_dp_exact_mwis_and_3coloring": action_treewidth_dp_mwis_and_coloring,
    "minor_contraction_and_biconnected_block_cut": action_minor_contraction_and_block_cut,
}


def dispatch_graph_treewidth_planar_kuratowski_oracle(payload: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical single-argument fail-closed dispatcher accepting dict or JSON string."""
    action_name: str | None = None
    try:
        if isinstance(payload, str):
            if len(payload.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _finalize_error(f"JSON payload exceeds cap ({MAX_JSON_ARG_BYTES} bytes).")
            parsed = json.loads(payload)
            if not isinstance(parsed, dict):
                return _finalize_error("JSON payload must decode to a JSON object.")
            data: dict[str, Any] = parsed
        elif isinstance(payload, Mapping):
            data = dict(payload)
        else:
            return _finalize_error(f"Payload must be a dict or JSON string, got {type(payload).__name__}.")

        _check_input_tree(data)

        raw_action = data.get("action")
        raw_mode = data.get("mode")
        if raw_action is not None and raw_mode is not None:
            if not isinstance(raw_action, str) or not isinstance(raw_mode, str):
                return _finalize_error("'action' and 'mode' must be strings.")
            if raw_action.strip() != raw_mode.strip():
                return _finalize_error(f"Conflicting 'action' ({raw_action!r}) and 'mode' ({raw_mode!r}).")
            chosen = raw_action
        elif raw_action is not None:
            chosen = raw_action
        elif raw_mode is not None:
            chosen = raw_mode
        else:
            return _finalize_error("Missing required string argument 'action' (or 'mode').")

        if not isinstance(chosen, str) or not chosen.strip():
            return _finalize_error("Invalid empty/non-string 'action'.")
        if len(chosen) > 128:
            return _finalize_error("Argument 'action' exceeds maximum length (128).")
        action_name = chosen.strip()

        if action_name not in _ACTION_HANDLERS:
            return _finalize_error(
                f"Unknown action {action_name!r}; supported actions: {list(SUPPORTED_ACTIONS)}.",
                action=action_name,
                error_code="UNKNOWN_ACTION",
            )

        if "params" in data:
            raw_params = data["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _finalize_error(
                        f"JSON 'params' exceeds cap ({MAX_JSON_ARG_BYTES} bytes).",
                        action=action_name,
                    )
                raw_params = json.loads(raw_params)
            if raw_params is None:
                params: dict[str, Any] = {}
            elif isinstance(raw_params, Mapping):
                params = dict(raw_params)
            else:
                return _finalize_error(
                    f"'params' must be a JSON object, got {type(raw_params).__name__}.",
                    action=action_name,
                    error_code="INVALID_PARAMS",
                )
            _check_input_tree(params)
        else:
            params = {k: v for k, v in data.items() if k not in ("action", "mode")}

        return _ACTION_HANDLERS[action_name](params)
    except GraphOracleError as exc:
        return _finalize_error(str(exc), action=action_name, error_code="VALIDATION_ERROR")
    except Exception as exc:
        return _finalize_error(f"{type(exc).__name__}: {exc}", action=action_name, error_code="INTERNAL_GUARD_ERROR")


dispatch = dispatch_graph_treewidth_planar_kuratowski_oracle


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical standalone tool entrypoint for Tool #147 / Super-Engine #101."""
    return dispatch_graph_treewidth_planar_kuratowski_oracle(args)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(dict_or_json)` or `(action, params)`."""
    if isinstance(arguments, str) and params is not None:
        return dispatch_graph_treewidth_planar_kuratowski_oracle({"action": arguments, "params": dict(params)})
    return dispatch_graph_treewidth_planar_kuratowski_oracle(arguments)


# ===========================================================================
# 14-INVARIANT DETERMINISTIC CERTIFICATION SUITE (`--certify`)
# ===========================================================================

def certify_graph_treewidth_planar_kuratowski_oracle(
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run all 14 quantitative graph-theoretic & security invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    summary: dict[str, Any] = {}

    # INV 01: Exact treewidth on tree (1), cycle (2), K_5 (4) + 3-axiom Robertson-Seymour proof
    r1_tree = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "exact_treewidth_and_decomposition",
        "params": {"preset": "tree_8"},
    })
    r1_cyc = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "exact_treewidth_and_decomposition",
        "params": {"preset": "cycle_6"},
    })
    r1_k5 = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "exact_treewidth_and_decomposition",
        "params": {"preset": "k5"},
    })
    checks["inv01_exact_treewidth_tree_cycle_k5_and_3axioms"] = bool(
        r1_tree.get("ok") and r1_tree.get("is_exact") is True and r1_tree.get("exact_treewidth") == 1
        and r1_tree.get("certificate_verified") is True
        and r1_cyc.get("ok") and r1_cyc.get("is_exact") is True and r1_cyc.get("exact_treewidth") == 2
        and r1_cyc.get("certificate_verified") is True
        and r1_k5.get("ok") and r1_k5.get("is_exact") is True and r1_k5.get("exact_treewidth") == 4
        and r1_k5.get("certificate_verified") is True
    )
    summary["tw_tree_cycle_k5"] = [
        r1_tree.get("exact_treewidth"),
        r1_cyc.get("exact_treewidth"),
        r1_k5.get("exact_treewidth"),
    ]

    # INV 02: Exact treewidth of grid_3x3 == 3 + 3-axiom RS proof
    r2 = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "exact_treewidth_and_decomposition",
        "params": {"preset": "grid_3x3"},
    })
    checks["inv02_exact_treewidth_grid3x3_equals_3"] = bool(
        r2.get("ok")
        and r2.get("is_exact") is True
        and r2.get("exact_treewidth") == 3
        and r2.get("lower_bound") == 3
        and r2.get("upper_bound") == 3
        and r2.get("certificate_verified") is True
    )
    summary["tw_grid_3x3"] = r2.get("exact_treewidth")

    # INV 03: Exact treewidth of Petersen == 4 + 3-axiom RS proof
    r3 = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "exact_treewidth_and_decomposition",
        "params": {"preset": "petersen"},
    })
    checks["inv03_exact_treewidth_petersen_equals_4"] = bool(
        r3.get("ok")
        and r3.get("is_exact") is True
        and r3.get("exact_treewidth") == 4
        and r3.get("lower_bound") == 4
        and r3.get("upper_bound") == 4
        and r3.get("certificate_verified") is True
    )
    summary["tw_petersen"] = r3.get("exact_treewidth")

    # INV 04: Larger graphs (dodecahedron n=20, grid_5x5 n=25) bounds + valid 3-axiom decomposition
    r4_dod = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "exact_treewidth_and_decomposition",
        "params": {"preset": "dodecahedron"},
    })
    r4_g5 = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "exact_treewidth_and_decomposition",
        "params": {"preset": "grid_5x5"},
    })
    checks["inv04_large_graph_treewidth_bounds_and_3axiom_decomposition"] = bool(
        r4_dod.get("ok")
        and r4_dod.get("certificate_verified") is True
        and 4 <= int(r4_dod.get("lower_bound", 0)) <= int(r4_dod.get("upper_bound", 0)) <= 7
        and r4_g5.get("ok")
        and r4_g5.get("certificate_verified") is True
        and 3 <= int(r4_g5.get("lower_bound", 0)) <= 5 <= int(r4_g5.get("upper_bound", 0)) <= 7
    )
    summary["dodecahedron_tw_bounds"] = [r4_dod.get("lower_bound"), r4_dod.get("upper_bound")]
    summary["grid_5x5_tw_bounds"] = [r4_g5.get("lower_bound"), r4_g5.get("upper_bound")]

    # INV 05: Planar combinatorial rotation systems & Euler V - E + F = 1 + c on all 5 Platonic solids
    platonic_expected_f = {"k4": 4, "cube": 6, "octahedron": 8, "icosahedron": 20, "dodecahedron": 12}
    platonic_ok = True
    platonic_faces: dict[str, int] = {}
    for pname, exp_f in platonic_expected_f.items():
        rp = dispatch_graph_treewidth_planar_kuratowski_oracle({
            "action": "planarity_embedding_or_kuratowski_witness",
            "params": {"preset": pname},
        })
        ev = rp.get("euler_verification", {})
        platonic_faces[pname] = int(ev.get("F", -1))
        if not (
            rp.get("ok")
            and rp.get("is_planar") is True
            and rp.get("certificate_verified") is True
            and ev.get("euler_formula_verified") is True
            and ev.get("F") == exp_f
        ):
            platonic_ok = False
    checks["inv05_planar_rotation_system_euler_all_5_platonic_solids"] = platonic_ok
    summary["platonic_solid_faces"] = platonic_faces

    # INV 06: Disconnected + articulated planar graph Euler V - E + F = 1 + c
    r6 = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "planarity_embedding_or_kuratowski_witness",
        "params": {"preset": "disconnected_planar_10"},
    })
    ev6 = r6.get("euler_verification", {})
    checks["inv06_planar_disconnected_articulated_euler_exact"] = bool(
        r6.get("ok")
        and r6.get("is_planar") is True
        and r6.get("certificate_verified") is True
        and ev6.get("c") == 3
        and ev6.get("euler_lhs_V_minus_E_plus_F") == 4
        and ev6.get("euler_rhs_1_plus_c") == 4
        and ev6.get("per_component_genus_zero") is True
    )
    summary["disconnected_planar_V_E_F_c"] = [ev6.get("V"), ev6.get("E"), ev6.get("F"), ev6.get("c")]

    # INV 07: Non-planar K_5, K_6, and subdivided K_5 -> explicit verified K_5 Kuratowski witness
    k5_ok = True
    k5_types: dict[str, str] = {}
    for pname in ("k5", "k6", "subdivided_k5"):
        rk = dispatch_graph_treewidth_planar_kuratowski_oracle({
            "action": "planarity_embedding_or_kuratowski_witness",
            "params": {"preset": pname},
        })
        k5_types[pname] = str(rk.get("kuratowski_type", ""))
        if not (
            rk.get("ok")
            and rk.get("is_planar") is False
            and rk.get("certificate_verified") is True
            and rk.get("kuratowski_type") in ("K5", "K3,3")
            and (pname != "k5" or rk.get("kuratowski_type") == "K5")
            and (pname != "subdivided_k5" or rk.get("kuratowski_type") == "K5")
        ):
            k5_ok = False
    checks["inv07_kuratowski_witness_k5_k6_and_subdivided_k5"] = k5_ok
    summary["kuratowski_k5_suite"] = k5_types

    # INV 08: Non-planar K_{3,3}, Petersen, and subdivided K_{3,3} -> explicit verified K_{3,3} witness
    k33_ok = True
    k33_types: dict[str, str] = {}
    for pname in ("k33", "petersen", "subdivided_k33"):
        rk = dispatch_graph_treewidth_planar_kuratowski_oracle({
            "action": "planarity_embedding_or_kuratowski_witness",
            "params": {"preset": pname},
        })
        k33_types[pname] = str(rk.get("kuratowski_type", ""))
        if not (
            rk.get("ok")
            and rk.get("is_planar") is False
            and rk.get("certificate_verified") is True
            and rk.get("kuratowski_type") == "K3,3"
        ):
            k33_ok = False
    checks["inv08_kuratowski_witness_k33_petersen_and_subdivided_k33"] = k33_ok
    summary["kuratowski_k33_suite"] = k33_types

    # INV 09: Chordal recognition (LexBFS & MCS) -> verified PEO, exact max clique omega == chi
    r9_lex = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "chordal_peo_and_max_clique_mcs",
        "params": {"preset": "chordal_triangulated_9", "algorithm": "lexbfs"},
    })
    r9_mcs = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "chordal_peo_and_max_clique_mcs",
        "params": {"preset": "chordal_triangulated_9", "algorithm": "mcs"},
    })
    checks["inv09_chordal_lexbfs_mcs_peo_and_omega_equals_chi"] = bool(
        r9_lex.get("ok")
        and r9_lex.get("is_chordal") is True
        and r9_lex.get("clique_number_omega") == 4
        and r9_lex.get("chromatic_number_chi") == 4
        and r9_lex.get("perfect_graph_chi_equals_omega") is True
        and r9_lex.get("certificate_verified") is True
        and r9_mcs.get("ok")
        and r9_mcs.get("is_chordal") is True
        and r9_mcs.get("clique_number_omega") == 4
        and r9_mcs.get("certificate_verified") is True
    )
    summary["chordal_triangulated_omega"] = r9_lex.get("clique_number_omega")

    # INV 10: Non-chordal refutation -> explicit verified induced chordless cycle C_k (k >= 4)
    hole_ok = True
    hole_lens: dict[str, int] = {}
    for pname, min_len in (("cycle_6", 6), ("grid_3x3", 4), ("petersen", 5)):
        rh = dispatch_graph_treewidth_planar_kuratowski_oracle({
            "action": "chordal_peo_and_max_clique_mcs",
            "params": {"preset": pname},
        })
        hole_lens[pname] = int(rh.get("induced_cycle_length", 0))
        if not (
            rh.get("ok")
            and rh.get("is_chordal") is False
            and rh.get("certificate_verified") is True
            and int(rh.get("induced_cycle_length", 0)) >= min_len
        ):
            hole_ok = False
    checks["inv10_non_chordal_explicit_induced_hole_witness"] = hole_ok
    summary["induced_hole_lengths"] = hole_lens

    # INV 11: Exact treewidth-DP MWIS matching brute force 100% (including negative weights!)
    r11_pet = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "treewidth_dp_exact_mwis_and_3coloring",
        "params": {"preset": "petersen", "k": 3},
    })
    r11_art = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "treewidth_dp_exact_mwis_and_3coloring",
        "params": {"preset": "articulated_blocks_11", "k": 4},
    })
    checks["inv11_treewidth_dp_mwis_exact_vs_brute_force"] = bool(
        r11_pet.get("ok")
        and r11_pet.get("certificate_verified") is True
        and r11_pet.get("mwis_brute_force_crosscheck", {}).get("matches_treewidth_dp_exact") is True
        and r11_art.get("ok")
        and r11_art.get("certificate_verified") is True
        and r11_art.get("mwis_brute_force_crosscheck", {}).get("matches_treewidth_dp_exact") is True
    )
    summary["petersen_mwis_opt"] = r11_pet.get("mwis", {}).get("optimal_weight")
    summary["articulated_mwis_opt"] = r11_art.get("mwis", {}).get("optimal_weight")

    # INV 12: Exact treewidth-DP k-coloring & chromatic polynomial P(G, k) vs brute force
    r12_c5 = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "treewidth_dp_exact_mwis_and_3coloring",
        "params": {"preset": "cycle_5", "k": 3},
    })
    r12_k4_3 = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "treewidth_dp_exact_mwis_and_3coloring",
        "params": {"preset": "k4", "k": 3},
    })
    r12_k4_4 = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "treewidth_dp_exact_mwis_and_3coloring",
        "params": {"preset": "k4", "k": 4},
    })
    checks["inv12_treewidth_dp_k_coloring_and_chromatic_count_vs_brute_force"] = bool(
        r11_pet.get("k_coloring", {}).get("is_k_colorable") is True
        and r11_pet.get("k_coloring", {}).get("num_proper_k_colorings") == 120
        and r11_pet.get("k_coloring_brute_force_crosscheck", {}).get("count_matches_treewidth_dp_exact") is True
        and r12_c5.get("k_coloring", {}).get("num_proper_k_colorings") == 30
        and r12_c5.get("k_coloring_brute_force_crosscheck", {}).get("count_matches_treewidth_dp_exact") is True
        and r12_k4_3.get("k_coloring", {}).get("is_k_colorable") is False
        and r12_k4_3.get("k_coloring", {}).get("num_proper_k_colorings") == 0
        and r12_k4_4.get("k_coloring", {}).get("is_k_colorable") is True
        and r12_k4_4.get("k_coloring", {}).get("num_proper_k_colorings") == 24
    )
    summary["petersen_P_G_3"] = r11_pet.get("k_coloring", {}).get("num_proper_k_colorings")
    summary["cycle5_P_G_3"] = r12_c5.get("k_coloring", {}).get("num_proper_k_colorings")

    # INV 13: Exact Tarjan block-cut verification AND Petersen -> K_5 5-edge matching minor contraction
    r13_blk = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "minor_contraction_and_biconnected_block_cut",
        "params": {"preset": "articulated_blocks_11"},
    })
    r13_pet = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "minor_contraction_and_biconnected_block_cut",
        "params": {"preset": "petersen"},
    })
    checks["inv13_tarjan_block_cut_and_petersen_to_k5_minor_contraction"] = bool(
        r13_blk.get("ok")
        and r13_blk.get("certificate_verified") is True
        and r13_blk.get("biconnected_analysis", {}).get("articulation_points") == [3, 4, 6, 9]
        and r13_blk.get("biconnected_analysis", {}).get("bridges") == [[3, 4], [9, 10]]
        and r13_blk.get("biconnected_analysis", {}).get("num_biconnected_components") == 5
        and r13_pet.get("ok")
        and r13_pet.get("certificate_verified") is True
        and r13_pet.get("minor_contraction", {}).get("minor_num_nodes") == 5
        and r13_pet.get("minor_contraction", {}).get("minor_num_edges") == 10
        and r13_pet.get("minor_contraction", {}).get("target_minor_check", {}).get("is_exact_isomorphic") is True
    )
    summary["petersen_minor_is_K5"] = bool(
        r13_pet.get("minor_contraction", {}).get("target_minor_check", {}).get("is_exact_isomorphic")
    )

    # INV 14: Owner-Sovereign contract, schema identity, strict JSON, and fuzzer fail-closed guards
    f_nan = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "treewidth_dp_exact_mwis_and_3coloring",
        "params": {"num_nodes": 2, "edges": [[0, 1]], "weights": [1.0, float("nan")]},
    })
    f_huge = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "exact_treewidth_and_decomposition",
        "params": {"num_nodes": 10_000, "edges": []},
    })
    f_bad_act = dispatch_graph_treewidth_planar_kuratowski_oracle({"action": "nonexistent_graph_action"})
    f_bad_ce = dispatch_graph_treewidth_planar_kuratowski_oracle({
        "action": "minor_contraction_and_biconnected_block_cut",
        "params": {"num_nodes": 3, "edges": [[0, 1]], "contraction_edges": [[0, 2]]},
    })
    schema_obj = get_openai_tool_schema()
    checks["inv14_owner_sovereign_schema_strict_json_and_fuzzer_fail_closed"] = bool(
        f_nan.get("ok") is False
        and f_huge.get("ok") is False
        and f_bad_act.get("ok") is False
        and f_bad_ce.get("ok") is False
        and schema_obj["function"]["name"] == TOOL_NAME
        and len(schema_obj["function"]["parameters"]["properties"]["action"]["enum"]) == 5
        and TOOL_NUMBER == 147
        and ENGINE_NUMBER == 101
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["can_refuse"] is False
        and OWNER_SOVEREIGN_CONTRACT["can_override_owner"] is False
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = invariants_passed == invariants_total
    summary["base_weight_mutation"] = 0.0
    summary["elapsed_ms"] = elapsed_ms

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_name": TOOL_NAME,
        "module": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "version": MODULE_VERSION,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "summary": summary,
    }
    receipt = _seal_receipt(payload)

    if out_path is not None:
        p = Path(out_path)
        if not p.is_absolute():
            p = LAB_ROOT / p
        p = _validate_safe_out_path(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


certify_oracle = certify_graph_treewidth_planar_kuratowski_oracle


# ===========================================================================
# CLI ENTRYPOINT
# ===========================================================================

def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-51E Tool #147 / Super-Engine #101: Exact Graph Treewidth Decomposition, "
            "Planarity Embedding & Explicit K_5 / K_{3,3} Kuratowski Subdivision Witness Oracle."
        ),
    )
    parser.add_argument("--certify", action="store_true", help="Run full 14-invariant certification.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run deterministic certification demo without writing disk.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None:
        p = Path(args.verify_receipt)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_graph_treewidth_planar_kuratowski_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action:
        res = dispatch_graph_treewidth_planar_kuratowski_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo:
        cert = certify_graph_treewidth_planar_kuratowski_oracle(out_path=None)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.out is not None:
        out_str = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(out_str)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_graph_treewidth_planar_kuratowski_oracle(out_path=out_p)
        verdict = verify_graph_treewidth_planar_kuratowski_receipt(out_p)
        out_summary = {
            "schema_version": cert["schema_version"],
            "tool": cert["tool"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "elapsed_ms": cert["payload"]["elapsed_ms"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(out_summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "ORACLE_NAME",
    "MODULE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "GRAPH_TREEWIDTH_PLANAR_KURATOWSKI_SCHEMA",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "GraphOracleError",
    "owner_sovereign_contract",
    "get_openai_tool_schema",
    "compute_biconnected_components",
    "verify_tarjan_biconnected_outputs",
    "verify_tree_decomposition",
    "solve_exact_treewidth_and_decomposition",
    "verify_planar_rotation_system",
    "verify_kuratowski_subdivision",
    "solve_planarity_or_kuratowski",
    "verify_peo_ordering",
    "verify_induced_cycle",
    "solve_chordal_peo_and_max_clique",
    "build_nice_tree_decomposition",
    "verify_nice_tree_decomposition",
    "solve_treewidth_dp_mwis_and_coloring",
    "verify_and_contract_minor",
    "dispatch_graph_treewidth_planar_kuratowski_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "certify_graph_treewidth_planar_kuratowski_oracle",
    "certify_oracle",
    "verify_graph_treewidth_planar_kuratowski_receipt",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
