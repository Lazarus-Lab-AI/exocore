#!/usr/bin/env python3
"""Tool #52: Deterministic Database Internals, MVCC/SSI Anomaly Detector,
Selinger Query Optimizer, BCNF Normalizer & Safe SQL Relational Algebra Oracle.

100% deterministic, zero-fabrication database-systems verification engine built
strictly on the Python standard library (ZERO third-party dependencies, ZERO
sqlite3, ZERO eval/exec/compile/__import__, ZERO subprocess/shell=True, strict
resource caps, guaranteed strict-finite JSON via `json.dumps(..., allow_nan=False)`
on EVERY return path).

Modes:
  1. `mvcc_ssi_conflict_graph`:
     - Real Adya Direct Serialization Graph (DSG) engine analyzing multi-transaction
       schedules (`BEGIN`, `R(k)`, `W(k)`, `PRED_READ`, `COMMIT`, `ABORT`) under
       `read_uncommitted`, `read_committed`, `repeatable_read`, `snapshot_isolation`
       (`ssi`), or `serializable` (plus optional explicit `reads_from` /
       `version_order`).
     - Builds exact `ww` (write-write), `wr` (write-read), and `rw` (item &
       predicate antidependency) edges to detect exact Dirty Write (`G0` & `P0`),
       Dirty Read (`G1a` Aborted Read, `G1b` Intermediate Read, `G1c` Circular
       Information Flow), Non-Repeatable Read (`P2`), Lost Update (`P4`),
       Read Skew (`G-single`), and SSI Write-Skew / Read-Only Anomaly
       (`G2-item` / `G2` and Cahill/Fekete dangerous structures
       `T1 --rw--> T2 --rw--> T3`) with exact BFS minimal cycle witnesses and
       topological equivalent serial order when acyclic.

  2. `selinger_join_optimizer`:
     - Exact System-R / Selinger dynamic-programming join-order optimizer over
       N <= 10 tables with base cardinalities, single-table filter selectivities,
       join graph edges (selectivity or NDV formula), and Hash-Join vs Block/Index
       Nested-Loop vs Sort-Merge Join I/O + CPU cost models (including Grace hash
       spill, external merge sort passes, and pre-sorted interesting orders).
     - Outputs optimal left-deep AND optimal bushy join trees, exact cost breakdown,
       bushy-vs-left-deep invariant verification, and exact cost reduction vs naive
       join order.

  3. `fd_closure_and_bcnf`:
     - Exact relational schema normalization engine computing attribute closure X+
       (with derivation trace), minimal/canonical cover F_c (verified equivalent to
       F), ALL candidate keys via Lucchesi-Osborn exact superkey minimization,
       prime/non-prime attributes, exact highest normal form (`1NF`/`2NF`/`3NF`/
       `BCNF`) with explicit violation witnesses, exact lossless-join BCNF
       decomposition with independent Aho-Beeri-Ullman Tableau Chase proof,
       polynomial-time dependency-preservation check (listing lost FDs), and 3NF
       Bernstein synthesis.

  4. `lsm_vs_btree_rum_cost`:
     - Exact RUM Conjecture storage-engine analytical cost model comparing B+Tree
       (internal fanout, leaf capacity, height, cascading page-split write overhead,
       Yao fill factor) vs Leveled & Size-Tiered LSM-Trees (size ratio T, levels L,
       Bloom-filter bits-per-key false-positive rate `exp(-b * (ln 2)^2)` and
       Dayan/Monkey optimal level-wise Bloom water-filling), computing exact Read,
       Write, and Space Amplification (`R/W/S`), range-scan costs, and workload-
       optimal engine recommendation.

  5. `sql_relational_algebra_exec`:
     - Pure-stdlib safe in-memory SQL subset lexer, recursive-descent AST parser,
       relational-algebra planner (`sigma`/`pi`/`join`/`gamma`/`delta`/`tau`/`lambda`),
       and exact SQL 3-valued-logic (`TRUE`/`FALSE`/`UNKNOWN`) evaluator supporting
       `SELECT [DISTINCT]`, `FROM`, `INNER/LEFT/RIGHT/FULL/CROSS JOIN ... ON/USING`,
       subqueries, `WHERE`, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT/OFFSET`,
       `UNION/INTERSECT/EXCEPT`, `CASE WHEN`, `IN`, `BETWEEN`, `LIKE` (DP-safe),
       aggregates (`COUNT/SUM/AVG/MIN/MAX`), and scalar functions — ZERO `sqlite3`
       and ZERO `eval`.
     - Compares two SQL queries for exact ordered, multiset (bag), and set result
       equivalence over single or multiple JSON database instances with concrete
       row-level counterexample witnesses.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass, field
import hashlib
import heapq
import json
import math
import re
import sys
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Version & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

# Mode 1 caps (MVCC/SSI)
MAX_SCHEDULE_EVENTS = 500
MAX_TRANSACTIONS = 64
MAX_KEYS = 256

# Mode 2 caps (Selinger DP)
MAX_TABLES_SELIN = 10
MAX_JOINS_SELIN = 64

# Mode 3 caps (FD / BCNF)
MAX_ATTRIBUTES = 16
MAX_BCNF_EXACT_ATTRS = 14
MAX_FDS = 128
MAX_CANDIDATE_KEYS = 2048
MAX_PROJECTION_SUBSETS = 32_768

# Mode 4 caps (LSM vs B+Tree)
MAX_ENTRIES_RUM = 10**15
MAX_BLOOM_BITS = 256.0
MAX_LSM_LEVELS = 64

# Mode 5 caps (Safe SQL / Relational Algebra)
MAX_SQL_LEN = 8192
MAX_SQL_ITEMS = 1024
MAX_AST_DEPTH = 48
MAX_DB_TABLES = 32
MAX_ROWS_PER_TABLE = 5000
MAX_INTERMEDIATE_ROWS = 50_000
MAX_DIFF_WITNESSES = 20
MAX_TEST_INSTANCES = 32
MAX_JSON_ARG_BYTES = 262_144
MAX_ERROR_CHARS = 512

_LN2 = math.log(2.0)
_LN2_SQ = _LN2 * _LN2


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_DATABASE_INTERNALS_AND_SQL_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "database_internals_and_sql_oracle",
        "description": (
            "100% deterministic, pure-stdlib Database Internals, MVCC/SSI Anomaly Detector, "
            "Selinger Query Optimizer, BCNF Normalizer & Safe SQL Relational Algebra Oracle "
            "(zero sqlite3, zero eval/exec, strict resource caps, guaranteed strict-finite "
            "JSON on every return path). Modes: "
            "`mvcc_ssi_conflict_graph` (real Adya Direct Serialization Graph DSG engine over "
            "multi-transaction schedules across Read Uncommitted / Read Committed / Repeatable "
            "Read / Snapshot Isolation / SSI building ww, wr, and rw edges to detect exact "
            "Dirty Write G0/P0, Dirty Read G1a/G1b/G1c, Non-Repeatable Read, Lost Update, "
            "Read Skew G-single, and SSI Write-Skew / Read-Only Anomaly G2-item/G2 dangerous "
            "structures T1--rw-->T2--rw-->T3 with exact minimal BFS cycle witnesses), "
            "`selinger_join_optimizer` (exact System-R / Selinger DP join-order optimizer over "
            "N<=10 tables with cardinalities, predicate selectivities, join graph edges, and "
            "Hash-Join vs Nested-Loop vs Merge-Join I/O+CPU cost models outputting optimal "
            "left-deep & bushy join trees and exact cost reduction vs naive order), "
            "`fd_closure_and_bcnf` (exact attribute closure X+, canonical/minimal FD cover, "
            "ALL candidate keys via Lucchesi-Osborn superkey minimization, highest normal form "
            "1NF/2NF/3NF/BCNF, exact lossless-join BCNF decomposition verified by Tableau Chase, "
            "dependency-preservation check, and 3NF Bernstein synthesis), "
            "`lsm_vs_btree_rum_cost` (exact RUM Conjecture analytical cost model comparing "
            "B+Tree fanout/height/split overhead vs Leveled & Tiered LSM-Tree size ratio T, "
            "levels L, Bloom FPR exp(-b*(ln 2)^2), Monkey optimal Bloom allocation, and exact "
            "Read/Write/Space Amplification R/W/S), "
            "`sql_relational_algebra_exec` (pure-stdlib safe AST interpreter executing SELECT / "
            "FROM / JOIN / WHERE / GROUP BY / HAVING / ORDER BY / LIMIT / set ops over JSON "
            "tables with SQL 3-valued logic and exact ordered/multiset/set query equivalence "
            "verification with concrete diff witnesses)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "mvcc_ssi_conflict_graph",
                        "selinger_join_optimizer",
                        "fd_closure_and_bcnf",
                        "lsm_vs_btree_rum_cost",
                        "sql_relational_algebra_exec",
                    ],
                    "description": "Database internals or SQL verification mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. "
                        "`mvcc_ssi_conflict_graph`: {events|schedule, isolation_level, enforce_fcw, "
                        "version_order, initial_values}. "
                        "`selinger_join_optimizer`: {tables, joins|edges, cost_params, naive_order, "
                        "allow_cartesian}. "
                        "`fd_closure_and_bcnf`: {attributes, fds|functional_dependencies, "
                        "query_closure, verify_decomposition, compute_3nf_synthesis}. "
                        "`lsm_vs_btree_rum_cost`: {num_entries, key_bytes, value_bytes, entry_bytes, "
                        "page_bytes, pointer_bytes, btree_fill_factor, btree_pinned_upper_levels, "
                        "size_ratio, memtable_bytes, levels, bloom_bits_per_key, "
                        "point_lookup_hit_ratio, range_scan_entries, workload}. "
                        "`sql_relational_algebra_exec`: {tables, query|sql, query_a, query_b, "
                        "semantics, check_order, ignore_column_names, test_instances}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Strict Finite JSON & Validation Helpers
# ---------------------------------------------------------------------------
class OracleValidationError(ValueError):
    """Fail-closed validation error converted cleanly into {'ok': False, 'error': ...}."""


def _check_finite_number(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise OracleValidationError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise OracleValidationError(f"Parameter '{name}' must be finite (no NaN/Inf)")
    return fval


def _check_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        if isinstance(val, float) and math.isfinite(val) and val.is_integer():
            ival = int(val)
        else:
            raise OracleValidationError(f"Parameter '{name}' must be an integer, got {val!r}")
    else:
        ival = val
    if lo is not None and ival < lo:
        raise OracleValidationError(f"Parameter '{name}' must be >= {lo}, got {ival}")
    if hi is not None and ival > hi:
        raise OracleValidationError(f"Parameter '{name}' must be <= {hi}, got {ival}")
    return ival


def _check_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
) -> float:
    fval = _check_finite_number(val, name)
    if lo is not None:
        if strict_lo and not (fval > lo):
            raise OracleValidationError(f"Parameter '{name}' must be > {lo}, got {fval}")
        if not strict_lo and fval < lo:
            raise OracleValidationError(f"Parameter '{name}' must be >= {lo}, got {fval}")
    if hi is not None and fval > hi:
        raise OracleValidationError(f"Parameter '{name}' must be <= {hi}, got {fval}")
    return fval


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > 64:
        raise OracleValidationError("Maximum JSON nesting depth exceeded")
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise OracleValidationError(f"Non-finite float encountered: {obj!r}")
        if obj == 0.0:
            return 0.0
        return obj
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    if isinstance(obj, (set, frozenset)):
        return [_to_json_safe(item, _depth + 1) for item in sorted(obj, key=lambda x: str(x))]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out[str(k)] = _to_json_safe(v, _depth + 1)
        return out
    raise OracleValidationError(f"Non-JSON-serializable value of type {type(obj).__name__}")


def _canonical_digest(payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "verification_digest"}
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _finalize_result(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        safe = _to_json_safe(payload)
        if isinstance(safe, dict) and safe.get("ok") is True:
            safe["verification_digest"] = _canonical_digest(safe)
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]
        return {"ok": False, "error": msg}


def _fail(msg: str, mode: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": False, "error": str(msg)[:MAX_ERROR_CHARS]}
    if mode:
        out["mode"] = mode
    return out


# ===========================================================================
# MODE 1: MVCC / SSI Adya Direct Serialization Graph (DSG) Anomaly Detector
# ===========================================================================
_ISO_ALIASES: dict[str, str] = {
    "ru": "read_uncommitted",
    "read_uncommitted": "read_uncommitted",
    "read-uncommitted": "read_uncommitted",
    "rc": "read_committed",
    "read_committed": "read_committed",
    "read-committed": "read_committed",
    "rr": "repeatable_read",
    "repeatable_read": "repeatable_read",
    "repeatable-read": "repeatable_read",
    "si": "snapshot_isolation",
    "ssi": "snapshot_isolation",
    "snapshot": "snapshot_isolation",
    "snapshot_isolation": "snapshot_isolation",
    "snapshot-isolation": "snapshot_isolation",
    "serializable_snapshot_isolation": "snapshot_isolation",
    "ser": "serializable",
    "serializable": "serializable",
}

_OP_ALIASES: dict[str, str] = {
    "B": "BEGIN",
    "BEGIN": "BEGIN",
    "START": "BEGIN",
    "R": "R",
    "READ": "R",
    "W": "W",
    "WRITE": "W",
    "C": "COMMIT",
    "COMMIT": "COMMIT",
    "A": "ABORT",
    "ABORT": "ABORT",
    "ROLLBACK": "ABORT",
    "PR": "PRED_READ",
    "PRED_READ": "PRED_READ",
    "RANGE_READ": "PRED_READ",
    "SCAN": "PRED_READ",
}

_COLON_EVENT_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*:\s*([A-Za-z_]+)\s*(?:\(([^)]*)\))?\s*(?:=\s*(.+?))?\s*$"
)
_COMPACT_EVENT_RE = re.compile(
    r"^\s*(PR|R|W|C|A|B)(\d+)\s*(?:\(([^)]*)\))?\s*(?:=\s*(.+?))?\s*$",
    re.IGNORECASE,
)


@dataclass
class _MvccEvent:
    step: int
    tx: str
    op: str
    key: str | None = None
    keys: tuple[str, ...] = ()
    value: Any = None
    reads_from: str | None = None
    reads_version: str | None = None
    predicate: str | None = None


@dataclass
class _Version:
    vid: str
    key: str
    writer: str
    write_step: int
    value: Any = None
    is_final_for_tx: bool = False
    status: str = "ACTIVE"  # ACTIVE, COMMITTED, ABORTED
    commit_step: int | None = None


@dataclass
class _ReadRecord:
    tx: str
    key: str
    version: _Version
    step: int
    explicit: bool = False


@dataclass
class _PredReadRecord:
    tx: str
    keys: tuple[str, ...]
    visible_versions: dict[str, _Version]
    step: int
    predicate: str | None = None


def _parse_mvcc_event(raw: Any, step: int) -> _MvccEvent:
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            raise OracleValidationError(f"Event at index {step} is an empty string")
        m = _COLON_EVENT_RE.match(s)
        if m:
            tx = m.group(1)
            raw_op = m.group(2).upper()
            arg_str = m.group(3)
            val_str = m.group(4)
        else:
            m2 = _COMPACT_EVENT_RE.match(s)
            if not m2:
                raise OracleValidationError(
                    f"Cannot parse schedule event string {s!r} at index {step}. "
                    "Use dict {'tx': 'T1', 'op': 'R', 'key': 'x'} or 'T1:R(x)' / 'R1(x)'."
                )
            raw_op = m2.group(1).upper()
            tx = f"T{m2.group(2)}"
            arg_str = m2.group(3)
            val_str = m2.group(4)
        op = _OP_ALIASES.get(raw_op)
        if op is None:
            raise OracleValidationError(f"Unknown operation {raw_op!r} at index {step}")
        key: str | None = None
        keys: tuple[str, ...] = ()
        value: Any = val_str.strip() if val_str is not None else None
        if op in ("R", "W"):
            if not arg_str or not arg_str.strip():
                raise OracleValidationError(f"Operation {op} for {tx} at index {step} requires a key")
            parts = [p.strip() for p in arg_str.split(",") if p.strip()]
            key = parts[0]
            if len(parts) > 1 and value is None:
                value = parts[1]
        elif op == "PRED_READ":
            if not arg_str or not arg_str.strip():
                raise OracleValidationError(f"PRED_READ for {tx} at index {step} requires keys")
            keys = tuple(p.strip() for p in arg_str.split(",") if p.strip())
        return _MvccEvent(step=step, tx=tx, op=op, key=key, keys=keys, value=value)

    if not isinstance(raw, dict):
        raise OracleValidationError(f"Event at index {step} must be a dict or string, got {type(raw).__name__}")

    tx_raw = raw.get("tx", raw.get("txn", raw.get("transaction")))
    if not isinstance(tx_raw, str) or not tx_raw.strip():
        raise OracleValidationError(f"Event at index {step} missing non-empty string 'tx'")
    tx = tx_raw.strip()
    if tx == "T0":
        raise OracleValidationError("Transaction id 'T0' is reserved for initial database state")

    op_raw = raw.get("op", raw.get("action", raw.get("type")))
    if not isinstance(op_raw, str) or not op_raw.strip():
        raise OracleValidationError(f"Event at index {step} missing non-empty string 'op'")
    op = _OP_ALIASES.get(op_raw.strip().upper())
    if op is None:
        raise OracleValidationError(f"Unknown op {op_raw!r} at index {step}")

    key_raw = raw.get("key", raw.get("item", raw.get("object")))
    key_out: str | None = None
    keys_out: tuple[str, ...] = ()

    if op in ("R", "W"):
        if not isinstance(key_raw, str) or not key_raw.strip():
            raise OracleValidationError(f"Event {step} ({tx}:{op}) requires non-empty string 'key'")
        key_out = key_raw.strip()
    elif op == "PRED_READ":
        raw_keys = raw.get("keys", raw.get("matched_keys", raw.get("scope_keys")))
        if isinstance(raw_keys, list) and raw_keys:
            parsed_ks: list[str] = []
            for k in raw_keys:
                if not isinstance(k, str) or not k.strip():
                    raise OracleValidationError(f"Event {step} PRED_READ keys must be non-empty strings")
                parsed_ks.append(k.strip())
            keys_out = tuple(parsed_ks)
        elif isinstance(key_raw, str) and key_raw.strip():
            keys_out = (key_raw.strip(),)
        else:
            raise OracleValidationError(f"Event {step} ({tx}:PRED_READ) requires non-empty 'keys' list")

    reads_from_raw = raw.get("reads_from")
    reads_from = str(reads_from_raw).strip() if reads_from_raw is not None else None
    reads_ver_raw = raw.get("reads_version")
    reads_version = str(reads_ver_raw).strip() if reads_ver_raw is not None else None
    predicate = str(raw["predicate"]).strip() if raw.get("predicate") is not None else None

    return _MvccEvent(
        step=step,
        tx=tx,
        op=op,
        key=key_out,
        keys=keys_out,
        value=raw.get("value"),
        reads_from=reads_from,
        reads_version=reads_version,
        predicate=predicate,
    )


def _canonicalize_cycle(nodes: list[str], edges: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    """Rotate a cycle (nodes[0..k-1], edges[0..k-1]) to start at the lexicographically smallest node."""
    k = len(edges)
    if k == 0:
        return [], []
    best_rot = 0
    best_key: tuple[Any, ...] | None = None
    for i in range(k):
        rot_nodes = nodes[i:] + nodes[:i]
        rot_edges = edges[i:] + edges[:i]
        cand_key = (
            tuple(rot_nodes),
            tuple((e["type"], e["key"], e["from"], e["to"]) for e in rot_edges),
        )
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            best_rot = i
    rot_nodes = nodes[best_rot:] + nodes[:best_rot]
    rot_edges = edges[best_rot:] + edges[:best_rot]
    return rot_nodes + [rot_nodes[0]], rot_edges


def _find_minimal_cycle_witness(
    nodes: list[str],
    allowed_edges: list[dict[str, Any]],
    required_edges: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Exact BFS shortest directed cycle using edges in `allowed_edges` containing >=1 edge in `required_edges`."""
    if not allowed_edges or not required_edges:
        return None
    adj: dict[str, list[dict[str, Any]]] = {n: [] for n in nodes}
    for e in sorted(allowed_edges, key=lambda x: (x["from"], x["to"], x["type"], x["key"], x.get("is_predicate", False))):
        adj.setdefault(e["from"], []).append(e)

    best_len: int | None = None
    best_canon: tuple[list[str], list[dict[str, Any]]] | None = None
    best_tie_key: tuple[Any, ...] | None = None

    req_sorted = sorted(
        required_edges,
        key=lambda x: (x["from"], x["to"], x["type"], x["key"], x.get("is_predicate", False)),
    )
    for req in req_sorted:
        src = req["from"]
        dst = req["to"]
        if src == dst:
            cyc_nodes, cyc_edges = _canonicalize_cycle([src], [req])
            tie = (1, tuple(cyc_nodes), tuple((e["type"], e["key"]) for e in cyc_edges))
            if best_len is None or 1 < best_len or (1 == best_len and (best_tie_key is None or tie < best_tie_key)):
                best_len = 1
                best_canon = (cyc_nodes, cyc_edges)
                best_tie_key = tie
            continue

        # BFS shortest path from dst back to src in allowed_edges
        parent_edge: dict[str, dict[str, Any]] = {}
        dist: dict[str, int] = {dst: 0}
        q: deque[str] = deque([dst])
        found = False
        while q:
            u = q.popleft()
            d = dist[u]
            if best_len is not None and d + 2 > best_len:
                break
            for e in adj.get(u, []):
                v = e["to"]
                if v == src:
                    parent_edge[src] = e
                    found = True
                    break
                if v not in dist:
                    dist[v] = d + 1
                    parent_edge[v] = e
                    q.append(v)
            if found:
                break

        if not found:
            continue

        # Reconstruct path dst -> ... -> src
        path_edges: list[dict[str, Any]] = []
        cur = src
        while cur != dst:
            pe = parent_edge[cur]
            path_edges.append(pe)
            cur = pe["from"]
        path_edges.reverse()

        full_edges = [req] + path_edges
        full_nodes = [e["from"] for e in full_edges]
        cyc_len = len(full_edges)
        cyc_nodes, cyc_edges = _canonicalize_cycle(full_nodes, full_edges)
        tie = (
            cyc_len,
            tuple(cyc_nodes),
            tuple((e["type"], e["key"], e["from"], e["to"]) for e in cyc_edges),
        )
        if best_len is None or cyc_len < best_len or (cyc_len == best_len and (best_tie_key is None or tie < best_tie_key)):
            best_len = cyc_len
            best_canon = (cyc_nodes, cyc_edges)
            best_tie_key = tie

    if best_canon is None:
        return None
    cyc_nodes, cyc_edges = best_canon
    pretty_parts: list[str] = []
    for e in cyc_edges:
        tag = f"{e['type']}-pred({e['key']})" if e.get("is_predicate") else f"{e['type']}({e['key']})"
        pretty_parts.append(f"{e['from']} --{tag}--> ")
    pretty = "".join(pretty_parts) + cyc_nodes[-1]
    return {
        "length": len(cyc_edges),
        "transactions": cyc_nodes,
        "edges": cyc_edges,
        "witness_notation": pretty,
    }


def _find_g_single_cycle(nodes: list[str], all_edges: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Find minimal cycle containing EXACTLY ONE rw edge (Adya G-single / Read Skew)."""
    non_rw = [e for e in all_edges if e["type"] in ("ww", "wr")]
    rw_edges = [e for e in all_edges if e["type"] == "rw"]
    if not rw_edges or not non_rw:
        return None
    adj: dict[str, list[dict[str, Any]]] = {n: [] for n in nodes}
    for e in sorted(non_rw, key=lambda x: (x["from"], x["to"], x["type"], x["key"])):
        adj.setdefault(e["from"], []).append(e)

    best_len: int | None = None
    best_canon: tuple[list[str], list[dict[str, Any]]] | None = None
    best_tie: tuple[Any, ...] | None = None

    for rw in sorted(rw_edges, key=lambda x: (x["from"], x["to"], x["key"])):
        src, dst = rw["from"], rw["to"]
        if src == dst:
            continue
        parent_edge: dict[str, dict[str, Any]] = {}
        dist: dict[str, int] = {dst: 0}
        q: deque[str] = deque([dst])
        found = False
        while q:
            u = q.popleft()
            d = dist[u]
            if best_len is not None and d + 2 > best_len:
                break
            for e in adj.get(u, []):
                v = e["to"]
                if v == src:
                    parent_edge[src] = e
                    found = True
                    break
                if v not in dist:
                    dist[v] = d + 1
                    parent_edge[v] = e
                    q.append(v)
            if found:
                break
        if not found:
            continue
        path_edges: list[dict[str, Any]] = []
        cur = src
        while cur != dst:
            pe = parent_edge[cur]
            path_edges.append(pe)
            cur = pe["from"]
        path_edges.reverse()
        full_edges = [rw] + path_edges
        full_nodes = [e["from"] for e in full_edges]
        cyc_len = len(full_edges)
        cyc_nodes, cyc_edges = _canonicalize_cycle(full_nodes, full_edges)
        tie = (cyc_len, tuple(cyc_nodes), tuple((e["type"], e["key"]) for e in cyc_edges))
        if best_len is None or cyc_len < best_len or (cyc_len == best_len and (best_tie is None or tie < best_tie)):
            best_len = cyc_len
            best_canon = (cyc_nodes, cyc_edges)
            best_tie = tie

    if best_canon is None:
        return None
    cyc_nodes, cyc_edges = best_canon
    pretty = "".join(f"{e['from']} --{e['type']}({e['key']})--> " for e in cyc_edges) + cyc_nodes[-1]
    return {
        "length": len(cyc_edges),
        "transactions": cyc_nodes,
        "edges": cyc_edges,
        "witness_notation": pretty,
    }


def _topological_sort_deterministic(nodes: list[str], edges: list[dict[str, Any]]) -> list[str] | None:
    """Deterministic lexicographic Kahn topological sort; returns None if graph has a cycle."""
    in_deg: dict[str, int] = {n: 0 for n in nodes}
    adj: dict[str, set[str]] = {n: set() for n in nodes}
    for e in edges:
        u, v = e["from"], e["to"]
        if u == v:
            return None
        if v not in adj[u]:
            adj[u].add(v)
            in_deg[v] = in_deg.get(v, 0) + 1
    heap: list[str] = [n for n in nodes if in_deg[n] == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in sorted(adj[u]):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                heapq.heappush(heap, v)
    return order if len(order) == len(nodes) else None


def _is_reachable(nodes: list[str], edges: list[dict[str, Any]], start: str, target: str) -> bool:
    if start == target:
        return True
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for e in edges:
        adj.setdefault(e["from"], []).append(e["to"])
    visited = {start}
    q: deque[str] = deque([start])
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v == target:
                return True
            if v not in visited:
                visited.add(v)
                q.append(v)
    return False


def solve_mvcc_ssi_conflict_graph(params: dict[str, Any]) -> dict[str, Any]:
    raw_events = params.get("events", params.get("schedule", params.get("operations")))
    if not isinstance(raw_events, list) or len(raw_events) == 0:
        raise OracleValidationError("Parameter 'events' (or 'schedule') must be a non-empty list")
    if len(raw_events) > MAX_SCHEDULE_EVENTS:
        raise OracleValidationError(
            f"Schedule has {len(raw_events)} events, exceeding MAX_SCHEDULE_EVENTS={MAX_SCHEDULE_EVENTS}"
        )

    iso_raw = str(params.get("isolation_level", "snapshot_isolation")).strip().lower()
    isolation_level = _ISO_ALIASES.get(iso_raw)
    if isolation_level is None:
        raise OracleValidationError(
            f"Unknown isolation_level {iso_raw!r}; expected one of: "
            "read_uncommitted, read_committed, repeatable_read, snapshot_isolation, serializable"
        )

    enforce_fcw = bool(params.get("enforce_fcw", False))
    read_own_writes = bool(params.get("read_own_writes", True))
    initial_values = params.get("initial_values", {})
    if not isinstance(initial_values, dict):
        raise OracleValidationError("'initial_values' must be a dict")
    explicit_version_order = params.get("version_order", {})
    if not isinstance(explicit_version_order, dict):
        raise OracleValidationError("'version_order' must be a dict mapping key -> list of tx ids")

    events = [_parse_mvcc_event(ev, i) for i, ev in enumerate(raw_events)]

    tx_order: list[str] = []
    tx_seen: set[str] = set()
    all_keys: set[str] = set(str(k) for k in initial_values.keys())
    for ev in events:
        if ev.tx not in tx_seen:
            tx_seen.add(ev.tx)
            tx_order.append(ev.tx)
        if ev.key is not None:
            all_keys.add(ev.key)
        for k in ev.keys:
            all_keys.add(k)

    if len(tx_order) > MAX_TRANSACTIONS:
        raise OracleValidationError(f"Too many transactions ({len(tx_order)} > {MAX_TRANSACTIONS})")
    if len(all_keys) > MAX_KEYS:
        raise OracleValidationError(f"Too many keys ({len(all_keys)} > {MAX_KEYS})")

    # Initialize version logs with T0 initial versions
    versions_by_key: dict[str, list[_Version]] = {}
    versions_by_id: dict[str, _Version] = {}
    version_seq_by_key: dict[str, int] = {}
    for k in sorted(all_keys):
        v0 = _Version(
            vid=f"{k}_0",
            key=k,
            writer="T0",
            write_step=-1,
            value=initial_values.get(k, 0),
            is_final_for_tx=True,
            status="COMMITTED",
            commit_step=-1,
        )
        versions_by_key[k] = [v0]
        versions_by_id[v0.vid] = v0
        version_seq_by_key[k] = 0

    tx_status: dict[str, str] = {}
    tx_start_step: dict[str, int] = {}
    tx_commit_step: dict[str, int] = {}
    tx_abort_step: dict[str, int] = {}
    tx_snapshot: dict[str, frozenset[str]] = {}
    tx_pinned_reads: dict[str, dict[str, _Version]] = {}
    tx_writes_by_key: dict[str, dict[str, list[_Version]]] = {}
    tx_read_keys: dict[str, set[str]] = {t: set() for t in tx_order}
    tx_write_keys: dict[str, set[str]] = {t: set() for t in tx_order}
    committed_so_far: set[str] = {"T0"}

    read_records: list[_ReadRecord] = []
    pred_read_records: list[_PredReadRecord] = []
    p0_dirty_writes: list[dict[str, Any]] = []
    fcw_conflicts: list[dict[str, Any]] = []
    execution_trace: list[dict[str, Any]] = []

    def _ensure_started(tx: str, step: int) -> None:
        if tx not in tx_status:
            tx_status[tx] = "ACTIVE"
            tx_start_step[tx] = step
            tx_snapshot[tx] = frozenset(committed_so_far)
            tx_pinned_reads[tx] = {}
            tx_writes_by_key[tx] = {}

    def _select_visible_version(
        tx: str,
        key: str,
        step: int,
        explicit_from: str | None = None,
        explicit_vid: str | None = None,
    ) -> tuple[_Version, bool]:
        vlist = versions_by_key[key]
        if explicit_vid is not None:
            if explicit_vid not in versions_by_id:
                raise OracleValidationError(f"Step {step}: unknown reads_version {explicit_vid!r}")
            v = versions_by_id[explicit_vid]
            if v.key != key:
                raise OracleValidationError(f"Step {step}: reads_version {explicit_vid!r} belongs to key {v.key!r}, not {key!r}")
            return v, True
        if explicit_from is not None:
            cands = [v for v in vlist if v.writer == explicit_from and v.write_step < step]
            if not cands:
                raise OracleValidationError(
                    f"Step {step}: {tx} requested reads_from={explicit_from!r} on {key!r}, "
                    "but no prior version by that transaction exists"
                )
            return cands[-1], True

        # Read-your-own-writes
        if read_own_writes and key in tx_writes_by_key[tx]:
            return tx_writes_by_key[tx][key][-1], False

        if isolation_level == "read_uncommitted":
            for v in reversed(vlist):
                if v.status != "ABORTED":
                    return v, False
            return vlist[0], False

        if isolation_level == "read_committed":
            for v in reversed(vlist):
                if v.status == "COMMITTED" and v.commit_step is not None and v.commit_step < step:
                    return v, False
            return vlist[0], False

        if isolation_level == "repeatable_read":
            if key in tx_pinned_reads[tx]:
                return tx_pinned_reads[tx][key], False
            chosen = vlist[0]
            for v in reversed(vlist):
                if v.status == "COMMITTED" and v.commit_step is not None and v.commit_step < step:
                    chosen = v
                    break
            tx_pinned_reads[tx][key] = chosen
            return chosen, False

        # snapshot_isolation / serializable (MVCC snapshot at BEGIN)
        snap = tx_snapshot[tx]
        for v in reversed(vlist):
            if v.writer in snap and v.status == "COMMITTED":
                return v, False
        return vlist[0], False

    for ev in events:
        tx = ev.tx
        if tx in tx_status and tx_status[tx] in ("COMMITTED", "ABORTED"):
            raise OracleValidationError(
                f"Step {ev.step}: transaction {tx} already {tx_status[tx]} before op {ev.op}"
            )
        _ensure_started(tx, ev.step)

        if ev.op == "BEGIN":
            execution_trace.append({"step": ev.step, "tx": tx, "op": "BEGIN", "snapshot": sorted(tx_snapshot[tx])})
            continue

        if ev.op == "R":
            assert ev.key is not None
            ver, is_exp = _select_visible_version(tx, ev.key, ev.step, ev.reads_from, ev.reads_version)
            read_records.append(_ReadRecord(tx=tx, key=ev.key, version=ver, step=ev.step, explicit=is_exp))
            tx_read_keys[tx].add(ev.key)
            execution_trace.append(
                {
                    "step": ev.step,
                    "tx": tx,
                    "op": "R",
                    "key": ev.key,
                    "read_version": ver.vid,
                    "read_from": ver.writer,
                }
            )
            continue

        if ev.op == "PRED_READ":
            vis: dict[str, _Version] = {}
            for k in ev.keys:
                v, _ = _select_visible_version(tx, k, ev.step)
                vis[k] = v
                tx_read_keys[tx].add(k)
            pred_read_records.append(
                _PredReadRecord(tx=tx, keys=ev.keys, visible_versions=vis, step=ev.step, predicate=ev.predicate)
            )
            execution_trace.append(
                {
                    "step": ev.step,
                    "tx": tx,
                    "op": "PRED_READ",
                    "keys": list(ev.keys),
                    "visible_versions": {k: v.vid for k, v in vis.items()},
                }
            )
            continue

        if ev.op == "W":
            assert ev.key is not None
            vlist = versions_by_key[ev.key]
            # Check P0 dirty write: overwriting another transaction's uncommitted write
            for prev_v in reversed(vlist):
                if prev_v.status == "ACTIVE" and prev_v.writer != tx:
                    p0_dirty_writes.append(
                        {
                            "step": ev.step,
                            "key": ev.key,
                            "overwritten_tx": prev_v.writer,
                            "overwritten_version": prev_v.vid,
                            "overwriting_tx": tx,
                            "detail": (
                                f"{tx} overwrote uncommitted version {prev_v.vid} of key '{ev.key}' "
                                f"written by active {prev_v.writer}"
                            ),
                        }
                    )
                    break
                if prev_v.status == "COMMITTED":
                    break

            version_seq_by_key[ev.key] += 1
            vid = f"{ev.key}_{version_seq_by_key[ev.key]}"
            new_v = _Version(
                vid=vid,
                key=ev.key,
                writer=tx,
                write_step=ev.step,
                value=ev.value if ev.value is not None else version_seq_by_key[ev.key],
                is_final_for_tx=False,
                status="ACTIVE",
            )
            vlist.append(new_v)
            versions_by_id[vid] = new_v
            tx_writes_by_key[tx].setdefault(ev.key, []).append(new_v)
            tx_write_keys[tx].add(ev.key)
            execution_trace.append(
                {"step": ev.step, "tx": tx, "op": "W", "key": ev.key, "created_version": vid}
            )
            continue

        if ev.op == "COMMIT":
            # Check First-Committer-Wins (FCW) conflict with concurrent already-committed writers
            tx_fcw_hits: list[dict[str, Any]] = []
            for k in sorted(tx_write_keys[tx]):
                for other_tx in sorted(committed_so_far):
                    if other_tx in ("T0", tx):
                        continue
                    if k in tx_write_keys.get(other_tx, set()):
                        other_cstep = tx_commit_step[other_tx]
                        if other_cstep > tx_start_step[tx]:
                            tx_fcw_hits.append(
                                {
                                    "key": k,
                                    "first_committer": other_tx,
                                    "second_committer": tx,
                                    "first_commit_step": other_cstep,
                                    "second_start_step": tx_start_step[tx],
                                    "second_commit_step": ev.step,
                                }
                            )
            if tx_fcw_hits:
                fcw_conflicts.extend(tx_fcw_hits)
                if enforce_fcw:
                    tx_status[tx] = "ABORTED"
                    tx_abort_step[tx] = ev.step
                    for k_vers in tx_writes_by_key[tx].values():
                        for v in k_vers:
                            v.status = "ABORTED"
                    execution_trace.append(
                        {"step": ev.step, "tx": tx, "op": "FCW_ABORT", "conflicts": tx_fcw_hits}
                    )
                    continue

            tx_status[tx] = "COMMITTED"
            tx_commit_step[tx] = ev.step
            committed_so_far.add(tx)
            for k_vers in tx_writes_by_key[tx].values():
                for idx, v in enumerate(k_vers):
                    v.status = "COMMITTED"
                    v.commit_step = ev.step
                    v.is_final_for_tx = idx == len(k_vers) - 1
            execution_trace.append({"step": ev.step, "tx": tx, "op": "COMMIT"})
            continue

        if ev.op == "ABORT":
            tx_status[tx] = "ABORTED"
            tx_abort_step[tx] = ev.step
            for k_vers in tx_writes_by_key[tx].values():
                for v in k_vers:
                    v.status = "ABORTED"
            execution_trace.append({"step": ev.step, "tx": tx, "op": "ABORT"})
            continue

    committed_txs = sorted(t for t in tx_order if tx_status.get(t) == "COMMITTED")
    aborted_txs = sorted(t for t in tx_order if tx_status.get(t) == "ABORTED")
    active_txs = sorted(t for t in tx_order if tx_status.get(t) == "ACTIVE")
    committed_set = set(committed_txs)

    # Committed version order per key (final version of each committed tx, ordered by write_step or explicit version_order)
    committed_version_order: dict[str, list[_Version]] = {}
    for k in sorted(all_keys):
        v0 = versions_by_key[k][0]
        final_committed = [
            v for v in versions_by_key[k][1:] if v.status == "COMMITTED" and v.is_final_for_tx
        ]
        if k in explicit_version_order:
            ord_list = explicit_version_order[k]
            if not isinstance(ord_list, list):
                raise OracleValidationError(f"version_order[{k!r}] must be a list of transaction ids")
            rank = {str(t): i for i, t in enumerate(ord_list)}
            final_committed.sort(key=lambda v: (rank.get(v.writer, len(rank)), v.write_step))
        else:
            final_committed.sort(key=lambda v: v.write_step)
        committed_version_order[k] = [v0] + final_committed

    # 1. Detect G1a (Aborted Read), Uncommitted Active Read, G1b (Intermediate Read)
    g1a_aborted_reads: list[dict[str, Any]] = []
    uncommitted_active_reads: list[dict[str, Any]] = []
    g1b_intermediate_reads: list[dict[str, Any]] = []

    for rr in read_records:
        if rr.tx not in committed_set:
            continue
        wtx = rr.version.writer
        if wtx == "T0" or wtx == rr.tx:
            continue
        w_status = tx_status.get(wtx, "ACTIVE")
        if w_status == "ABORTED":
            g1a_aborted_reads.append(
                {
                    "reader": rr.tx,
                    "aborted_writer": wtx,
                    "key": rr.key,
                    "version": rr.version.vid,
                    "read_step": rr.step,
                    "abort_step": tx_abort_step.get(wtx),
                }
            )
        elif w_status == "ACTIVE":
            uncommitted_active_reads.append(
                {
                    "reader": rr.tx,
                    "uncommitted_writer": wtx,
                    "key": rr.key,
                    "version": rr.version.vid,
                    "read_step": rr.step,
                }
            )
        elif w_status == "COMMITTED" and not rr.version.is_final_for_tx:
            g1b_intermediate_reads.append(
                {
                    "reader": rr.tx,
                    "writer": wtx,
                    "key": rr.key,
                    "intermediate_version": rr.version.vid,
                    "final_version": tx_writes_by_key[wtx][rr.key][-1].vid,
                    "read_step": rr.step,
                }
            )

    # 2. Detect Non-Repeatable Read (P2 / Fuzzy Read)
    non_repeatable_reads: list[dict[str, Any]] = []
    reads_by_tx_key: dict[tuple[str, str], list[_ReadRecord]] = {}
    for rr in read_records:
        if rr.tx in committed_set:
            reads_by_tx_key.setdefault((rr.tx, rr.key), []).append(rr)
    for (tx, key), rlist in sorted(reads_by_tx_key.items()):
        if len(rlist) < 2:
            continue
        own_write_steps = [v.write_step for v in tx_writes_by_key.get(tx, {}).get(key, [])]
        for i in range(len(rlist) - 1):
            r1, r2 = rlist[i], rlist[i + 1]
            if r1.version.vid != r2.version.vid:
                wrote_in_between = any(r1.step < ws < r2.step for ws in own_write_steps)
                if not wrote_in_between:
                    non_repeatable_reads.append(
                        {
                            "tx": tx,
                            "key": key,
                            "first_read": {"step": r1.step, "version": r1.version.vid, "writer": r1.version.writer},
                            "second_read": {"step": r2.step, "version": r2.version.vid, "writer": r2.version.writer},
                        }
                    )

    # 3. Detect Lost Update (P4): two committed txs read the same version of k prior to writing k
    lost_updates: list[dict[str, Any]] = []
    first_read_before_write: dict[tuple[str, str], _ReadRecord] = {}
    for (tx, key), rlist in reads_by_tx_key.items():
        wvers = tx_writes_by_key.get(tx, {}).get(key, [])
        if not wvers:
            continue
        first_w_step = wvers[0].write_step
        pre_reads = [r for r in rlist if r.step < first_w_step]
        if pre_reads:
            first_read_before_write[(tx, key)] = pre_reads[0]

    for k in sorted(all_keys):
        chain = committed_version_order[k]
        writers_in_order = [v.writer for v in chain[1:]]
        for i in range(len(writers_in_order)):
            for j in range(i + 1, len(writers_in_order)):
                t1, t2 = writers_in_order[i], writers_in_order[j]
                r1 = first_read_before_write.get((t1, k))
                r2 = first_read_before_write.get((t2, k))
                if r1 is not None and r2 is not None and r1.version.vid == r2.version.vid:
                    lost_updates.append(
                        {
                            "key": k,
                            "shared_read_version": r1.version.vid,
                            "first_writer": t1,
                            "overwriter": t2,
                            "detail": (
                                f"Both {t1} and {t2} read {r1.version.vid} of '{k}' and both committed writes "
                                f"({t2} clobbered {t1}'s update)"
                            ),
                        }
                    )

    # 4. Build Adya Direct Serialization Graph (DSG) edges over committed transactions
    edge_dedup: dict[tuple[str, str, str, str, bool], dict[str, Any]] = {}

    def _add_edge(
        u: str,
        v: str,
        etype: str,
        key: str,
        *,
        is_predicate: bool = False,
        detail: str = "",
    ) -> None:
        if u == v or u not in committed_set or v not in committed_set:
            return
        ek = (u, v, etype, key, is_predicate)
        if ek not in edge_dedup:
            edge_dedup[ek] = {
                "from": u,
                "to": v,
                "type": etype,
                "key": key,
                "is_predicate": is_predicate,
                "detail": detail,
            }

    # ww edges (consecutive committed versions)
    for k, chain in committed_version_order.items():
        for idx in range(1, len(chain) - 1):
            va, vb = chain[idx], chain[idx + 1]
            _add_edge(
                va.writer,
                vb.writer,
                "ww",
                k,
                detail=f"{va.writer} wrote {va.vid} before {vb.writer} wrote {vb.vid}",
            )

    # wr edges and item rw edges
    for rr in read_records:
        if rr.tx not in committed_set:
            continue
        k = rr.key
        v = rr.version
        if v.writer in committed_set and v.writer != rr.tx:
            _add_edge(
                v.writer,
                rr.tx,
                "wr",
                k,
                detail=f"{rr.tx} read {v.vid} written by {v.writer}",
            )

        chain = committed_version_order[k]
        vid_to_idx = {cv.vid: i for i, cv in enumerate(chain)}
        if v.vid in vid_to_idx:
            idx = vid_to_idx[v.vid]
            if idx + 1 < len(chain):
                v_next = chain[idx + 1]
                if v_next.writer != rr.tx:
                    _add_edge(
                        rr.tx,
                        v_next.writer,
                        "rw",
                        k,
                        is_predicate=False,
                        detail=f"{rr.tx} read {v.vid} before {v_next.writer} installed {v_next.vid}",
                    )
        elif v.writer in committed_set and not v.is_final_for_tx:
            # Intermediate read (G1b): reader missed writer's final committed version
            if v.writer != rr.tx:
                _add_edge(
                    rr.tx,
                    v.writer,
                    "rw",
                    k,
                    is_predicate=False,
                    detail=f"{rr.tx} read intermediate {v.vid} before {v.writer}'s final version of {k}",
                )

    # Predicate rw edges (G2)
    for pr in pred_read_records:
        if pr.tx not in committed_set:
            continue
        for k, vis_v in pr.visible_versions.items():
            chain = committed_version_order[k]
            vid_to_idx = {cv.vid: i for i, cv in enumerate(chain)}
            if vis_v.vid in vid_to_idx:
                idx = vid_to_idx[vis_v.vid]
                for later_v in chain[idx + 1 :]:
                    if later_v.writer != pr.tx:
                        _add_edge(
                            pr.tx,
                            later_v.writer,
                            "rw",
                            k,
                            is_predicate=True,
                            detail=(
                                f"{pr.tx} predicate-read {k} at {vis_v.vid} before "
                                f"{later_v.writer} installed {later_v.vid}"
                            ),
                        )
                        break

    dsg_edges = sorted(
        edge_dedup.values(),
        key=lambda e: (e["from"], e["to"], e["type"], e["key"], e["is_predicate"]),
    )

    # 5. Minimal Cycle Witnesses for Adya Anomaly Classes
    ww_edges = [e for e in dsg_edges if e["type"] == "ww"]
    wr_edges = [e for e in dsg_edges if e["type"] == "wr"]
    rw_item_edges = [e for e in dsg_edges if e["type"] == "rw" and not e["is_predicate"]]
    rw_all_edges = [e for e in dsg_edges if e["type"] == "rw"]
    item_edges = [e for e in dsg_edges if not e["is_predicate"]]

    g0_cycle = _find_minimal_cycle_witness(committed_txs, ww_edges, ww_edges)
    g1c_cycle = _find_minimal_cycle_witness(committed_txs, ww_edges + wr_edges, wr_edges)
    g_single_cycle = _find_g_single_cycle(committed_txs, dsg_edges)
    g2_item_cycle = _find_minimal_cycle_witness(committed_txs, item_edges, rw_item_edges)
    g2_cycle = _find_minimal_cycle_witness(committed_txs, dsg_edges, rw_all_edges)
    any_minimal_cycle = _find_minimal_cycle_witness(committed_txs, dsg_edges, dsg_edges)

    # 6. Cahill / Fekete SSI Dangerous Structures: T1 --rw--> T2 --rw--> T3 (concurrent pairs)
    def _are_concurrent(ta: str, tb: str) -> bool:
        if ta == tb:
            return False
        return tx_start_step[ta] < tx_commit_step[tb] and tx_start_step[tb] < tx_commit_step[ta]

    dangerous_structures: list[dict[str, Any]] = []
    seen_ds: set[tuple[str, str, str, str, str]] = set()
    for e1 in rw_all_edges:
        t1, t2 = e1["from"], e1["to"]
        if not _are_concurrent(t1, t2):
            continue
        for e2 in rw_all_edges:
            if e2["from"] != t2:
                continue
            t3 = e2["to"]
            if not _are_concurrent(t2, t3):
                continue
            ds_key = (t1, t2, t3, e1["key"], e2["key"])
            if ds_key in seen_ds:
                continue
            seen_ds.add(ds_key)
            closes_cycle = (t1 == t3) or _is_reachable(committed_txs, dsg_edges, t3, t1)
            cahill_t3_first = tx_commit_step[t3] < tx_commit_step[t2]
            dangerous_structures.append(
                {
                    "t1": t1,
                    "pivot_t2": t2,
                    "t3": t3,
                    "edge_1": e1,
                    "edge_2": e2,
                    "notation": f"{t1} --rw({e1['key']})--> {t2} --rw({e2['key']})--> {t3}",
                    "is_2_cycle_write_skew": t1 == t3,
                    "closes_dsg_cycle": closes_cycle,
                    "is_ssi_false_positive": not closes_cycle,
                    "cahill_t3_committed_before_pivot": cahill_t3_first,
                }
            )

    # Classify classic write-skew & read-only anomaly
    read_only_txs = sorted(t for t in committed_txs if len(tx_write_keys[t]) == 0 and len(tx_read_keys[t]) > 0)
    read_only_set = set(read_only_txs)

    ssi_write_skew_cycle: dict[str, Any] | None = None
    # Pure rw-cycle (e.g., Doctor-on-Call) or G2 cycle with dangerous structure
    pure_rw_cycle = _find_minimal_cycle_witness(committed_txs, rw_all_edges, rw_all_edges)
    if pure_rw_cycle is not None:
        ssi_write_skew_cycle = pure_rw_cycle
    elif g2_cycle is not None and any(ds["closes_dsg_cycle"] for ds in dangerous_structures):
        ssi_write_skew_cycle = g2_cycle

    read_only_anomaly_detected = bool(
        g2_cycle is not None
        and any(t in read_only_set for t in g2_cycle["transactions"])
        and any(ds["closes_dsg_cycle"] for ds in dangerous_structures)
    )

    equiv_serial = _topological_sort_deterministic(committed_txs, dsg_edges)
    is_dsg_acyclic = equiv_serial is not None

    # Anomaly booleans & summary
    anomalies = {
        "G0_dirty_write_cycle": g0_cycle is not None,
        "P0_dirty_write_uncommitted_overwrite": len(p0_dirty_writes) > 0,
        "dirty_write": (g0_cycle is not None) or (len(p0_dirty_writes) > 0),
        "G1a_aborted_read": len(g1a_aborted_reads) > 0,
        "uncommitted_active_read": len(uncommitted_active_reads) > 0,
        "G1b_intermediate_read": len(g1b_intermediate_reads) > 0,
        "G1c_circular_information_flow": g1c_cycle is not None,
        "dirty_read": (
            len(g1a_aborted_reads) > 0
            or len(uncommitted_active_reads) > 0
            or len(g1b_intermediate_reads) > 0
        ),
        "non_repeatable_read": len(non_repeatable_reads) > 0,
        "lost_update": len(lost_updates) > 0,
        "G_single_read_skew": g_single_cycle is not None,
        "G2_item_anti_dependency_cycle": g2_item_cycle is not None,
        "G2_anti_dependency_cycle": g2_cycle is not None,
        "ssi_dangerous_structure": len(dangerous_structures) > 0,
        "ssi_write_skew": ssi_write_skew_cycle is not None,
        "ssi_read_only_anomaly": read_only_anomaly_detected,
    }

    detected_codes: list[str] = []
    if anomalies["G0_dirty_write_cycle"]:
        detected_codes.append("G0")
    if anomalies["P0_dirty_write_uncommitted_overwrite"]:
        detected_codes.append("P0")
    if anomalies["G1a_aborted_read"]:
        detected_codes.append("G1a")
    if anomalies["G1b_intermediate_read"]:
        detected_codes.append("G1b")
    if anomalies["G1c_circular_information_flow"]:
        detected_codes.append("G1c")
    if anomalies["non_repeatable_read"]:
        detected_codes.append("NON_REPEATABLE_READ")
    if anomalies["lost_update"]:
        detected_codes.append("LOST_UPDATE")
    if anomalies["G_single_read_skew"]:
        detected_codes.append("G-single")
    if anomalies["G2_item_anti_dependency_cycle"]:
        detected_codes.append("G2-item")
    if anomalies["G2_anti_dependency_cycle"]:
        detected_codes.append("G2")
    if anomalies["ssi_write_skew"]:
        detected_codes.append("SSI_WRITE_SKEW")
    if anomalies["ssi_read_only_anomaly"]:
        detected_codes.append("SSI_READ_ONLY_ANOMALY")

    # Determine highest isolation guarantee satisfied by this execution
    has_g0_or_p0 = anomalies["dirty_write"]
    has_g1 = anomalies["dirty_read"] or anomalies["G1c_circular_information_flow"]
    has_nrr = anomalies["non_repeatable_read"]
    has_lu = anomalies["lost_update"]
    has_g2 = anomalies["G2_anti_dependency_cycle"]

    if is_dsg_acyclic and not (has_g0_or_p0 or has_g1 or has_nrr or has_lu or has_g2):
        satisfied_level = "SERIALIZABLE"
    elif not (has_g0_or_p0 or has_g1 or has_nrr or has_lu or anomalies["G_single_read_skew"] or len(fcw_conflicts) > 0):
        satisfied_level = "SNAPSHOT_ISOLATION"
    elif not (has_g0_or_p0 or has_g1 or has_nrr):
        satisfied_level = "REPEATABLE_READ"
    elif not (has_g0_or_p0 or has_g1):
        satisfied_level = "READ_COMMITTED"
    else:
        satisfied_level = "READ_UNCOMMITTED"

    return {
        "ok": True,
        "mode": "mvcc_ssi_conflict_graph",
        "isolation_level_simulated": isolation_level,
        "enforce_fcw": enforce_fcw,
        "transactions": {
            "all": tx_order,
            "committed": committed_txs,
            "aborted": aborted_txs,
            "active_uncommitted": active_txs,
            "read_only_committed": read_only_txs,
        },
        "version_order": {
            k: [{"vid": v.vid, "writer": v.writer, "write_step": v.write_step} for v in chain]
            for k, chain in committed_version_order.items()
        },
        "dsg": {
            "nodes": committed_txs,
            "edges": dsg_edges,
            "edge_counts": {
                "ww": len(ww_edges),
                "wr": len(wr_edges),
                "rw_item": len(rw_item_edges),
                "rw_predicate": len(rw_all_edges) - len(rw_item_edges),
                "total": len(dsg_edges),
            },
            "is_acyclic": is_dsg_acyclic,
            "equivalent_serial_order": equiv_serial,
        },
        "is_serializable": is_dsg_acyclic and not (has_g0_or_p0 or has_g1 or has_nrr or has_lu),
        "highest_satisfied_isolation_level": satisfied_level,
        "anomalies": anomalies,
        "detected_anomaly_codes": detected_codes,
        "minimal_cycle_witness": any_minimal_cycle,
        "cycle_witnesses": {
            "G0": g0_cycle,
            "G1c": g1c_cycle,
            "G_single": g_single_cycle,
            "G2_item": g2_item_cycle,
            "G2": g2_cycle,
            "ssi_write_skew": ssi_write_skew_cycle,
        },
        "dangerous_structures": dangerous_structures,
        "witness_details": {
            "P0_dirty_writes": p0_dirty_writes,
            "G1a_aborted_reads": g1a_aborted_reads,
            "uncommitted_active_reads": uncommitted_active_reads,
            "G1b_intermediate_reads": g1b_intermediate_reads,
            "non_repeatable_reads": non_repeatable_reads,
            "lost_updates": lost_updates,
            "fcw_conflicts": fcw_conflicts,
        },
        "execution_trace": execution_trace,
    }


# ===========================================================================
# MODE 2: Exact System-R / Selinger DP Join-Order Optimizer (N <= 10)
# ===========================================================================
@dataclass
class _TableSpec:
    idx: int
    name: str
    rows: float
    filter_selectivity: float
    eff_rows: float
    row_bytes: float
    base_pages: float
    eff_pages: float
    has_filter_index: bool
    indexed_columns: frozenset[str]
    sorted_on: frozenset[str]


@dataclass
class _JoinEdgeSpec:
    u: int
    v: int
    selectivity: float
    col_u: str | None
    col_v: str | None


@dataclass
class _CostParams:
    page_bytes: float = 8192.0
    seq_page_cost: float = 1.0
    random_page_cost: float = 4.0
    cpu_tuple_cost: float = 0.01
    cpu_hash_cost: float = 0.005
    cpu_sort_cost: float = 0.015
    buffer_pages: float = 128.0


@dataclass
class _PlanNode:
    mask: int
    operator: str
    total_cost: float
    io_cost: float
    cpu_cost: float
    cardinality: float
    pages: float
    left: _PlanNode | None = None
    right: _PlanNode | None = None
    table_name: str | None = None
    is_cartesian: bool = False
    join_selectivity: float = 1.0
    sorted_on: frozenset[str] = field(default_factory=frozenset)


def _plan_to_dict(node: _PlanNode) -> dict[str, Any]:
    if node.left is None and node.right is None:
        return {
            "operator": node.operator,
            "table": node.table_name,
            "cardinality": round(node.cardinality, 6),
            "pages": round(node.pages, 6),
            "io_cost": round(node.io_cost, 6),
            "cpu_cost": round(node.cpu_cost, 6),
            "total_cost": round(node.total_cost, 6),
        }
    assert node.left is not None and node.right is not None
    return {
        "operator": node.operator,
        "is_cartesian": node.is_cartesian,
        "join_selectivity": round(node.join_selectivity, 12),
        "cardinality": round(node.cardinality, 6),
        "pages": round(node.pages, 6),
        "io_cost": round(node.io_cost, 6),
        "cpu_cost": round(node.cpu_cost, 6),
        "total_cost": round(node.total_cost, 6),
        "left": _plan_to_dict(node.left),
        "right": _plan_to_dict(node.right),
    }


def _plan_notation(node: _PlanNode) -> str:
    if node.left is None and node.right is None:
        return str(node.table_name)
    assert node.left is not None and node.right is not None
    op_tag = {
        "hash_join": "HJ",
        "merge_join": "MJ",
        "nested_loop_join": "NLJ",
        "index_nested_loop_join": "INLJ",
    }.get(node.operator, node.operator)
    sym = "×" if node.is_cartesian else "⋈"
    return f"({_plan_notation(node.left)} {sym}[{op_tag}] {_plan_notation(node.right)})"


def _plan_leaf_order(node: _PlanNode) -> list[str]:
    if node.left is None and node.right is None:
        return [str(node.table_name)]
    assert node.left is not None and node.right is not None
    return _plan_leaf_order(node.left) + _plan_leaf_order(node.right)


def _plan_operators(node: _PlanNode) -> list[str]:
    if node.left is None and node.right is None:
        return [node.operator]
    assert node.left is not None and node.right is not None
    return [node.operator] + _plan_operators(node.left) + _plan_operators(node.right)


def _is_strictly_bushy(node: _PlanNode) -> bool:
    if node.left is None or node.right is None:
        return False
    left_tables = node.left.mask.bit_count()
    right_tables = node.right.mask.bit_count()
    if left_tables >= 2 and right_tables >= 2:
        return True
    return _is_strictly_bushy(node.left) or _is_strictly_bushy(node.right)


def _external_sort_cost(
    rows: float, pages: float, already_sorted: bool, cp: _CostParams
) -> tuple[float, float]:
    if already_sorted:
        return 0.0, 0.0
    cpu = rows * math.log2(max(2.0, rows)) * cp.cpu_sort_cost
    if pages <= cp.buffer_pages:
        return 0.0, cpu
    fanin = max(2.0, cp.buffer_pages - 1.0)
    passes = 1.0 + math.ceil(math.log(max(1.000001, pages / cp.buffer_pages), fanin))
    io = 2.0 * passes * pages * cp.seq_page_cost
    return io, cpu


def _best_join_node(
    left: _PlanNode,
    right: _PlanNode,
    out_mask: int,
    out_card: float,
    out_pages: float,
    connecting_edges: list[_JoinEdgeSpec],
    tables: list[_TableSpec],
    cp: _CostParams,
    *,
    force_operator: str | None = None,
) -> _PlanNode:
    has_equi = len(connecting_edges) > 0
    join_sel = 1.0
    for e in connecting_edges:
        join_sel *= e.selectivity

    candidates: list[_PlanNode] = []

    def _add_candidate(op: str, inc_io: float, inc_cpu: float, sorted_cols: frozenset[str]) -> None:
        tot_io = left.io_cost + right.io_cost + inc_io
        tot_cpu = left.cpu_cost + right.cpu_cost + inc_cpu
        tot_cost = tot_io + tot_cpu
        candidates.append(
            _PlanNode(
                mask=out_mask,
                operator=op,
                total_cost=tot_cost,
                io_cost=tot_io,
                cpu_cost=tot_cpu,
                cardinality=out_card,
                pages=out_pages,
                left=left,
                right=right,
                is_cartesian=not has_equi,
                join_selectivity=join_sel,
                sorted_on=sorted_cols,
            )
        )

    # 1. Block Nested-Loop Join (always valid, including Cartesian)
    if force_operator in (None, "nested_loop_join"):
        outer_blocks = math.ceil(left.pages / max(1.0, cp.buffer_pages - 2.0))
        nlj_io = max(0.0, outer_blocks - 1.0) * right.pages * cp.seq_page_cost
        nlj_cpu = (left.cardinality * right.cardinality + out_card) * cp.cpu_tuple_cost
        _add_candidate("nested_loop_join", nlj_io, nlj_cpu, left.sorted_on)

    if has_equi:
        # 2. Index Nested-Loop Join (when right is a single base table with an index on a connecting join key)
        if force_operator in (None, "index_nested_loop_join") and right.mask.bit_count() == 1:
            r_idx = (right.mask & -right.mask).bit_length() - 1
            r_tbl = tables[r_idx]
            has_idx = False
            for e in connecting_edges:
                r_col = e.col_u if e.u == r_idx else e.col_v
                if r_col is not None and r_col in r_tbl.indexed_columns:
                    has_idx = True
                    break
            if has_idx:
                tree_h = max(1.0, math.ceil(math.log(max(2.0, r_tbl.base_pages), 64.0)))
                pre_filter_out = out_card / max(1e-12, r_tbl.filter_selectivity)
                matches_per_outer = max(1.0, pre_filter_out / max(1.0, left.cardinality))
                pages_per_probe = min(
                    r_tbl.base_pages,
                    tree_h + math.ceil(matches_per_outer / max(1.0, cp.page_bytes / r_tbl.row_bytes)),
                )
                # Replace right's full scan cost with direct index probes!
                tot_io = left.io_cost + left.cardinality * pages_per_probe * cp.random_page_cost
                tot_cpu = left.cpu_cost + (left.cardinality * tree_h + pre_filter_out + out_card) * cp.cpu_tuple_cost
                candidates.append(
                    _PlanNode(
                        mask=out_mask,
                        operator="index_nested_loop_join",
                        total_cost=tot_io + tot_cpu,
                        io_cost=tot_io,
                        cpu_cost=tot_cpu,
                        cardinality=out_card,
                        pages=out_pages,
                        left=left,
                        right=right,
                        is_cartesian=False,
                        join_selectivity=join_sel,
                        sorted_on=left.sorted_on,
                    )
                )

        # 3. Hash Join (Grace / in-memory build on smaller side)
        if force_operator in (None, "hash_join"):
            build_pages = min(left.pages, right.pages)
            if build_pages <= cp.buffer_pages:
                hj_io = 0.0
            else:
                fanout = max(2.0, cp.buffer_pages - 1.0)
                passes = max(1.0, math.ceil(math.log(max(1.000001, build_pages / cp.buffer_pages), fanout)))
                hj_io = 2.0 * passes * (left.pages + right.pages) * cp.seq_page_cost
            hj_cpu = (left.cardinality + right.cardinality) * cp.cpu_hash_cost + out_card * cp.cpu_tuple_cost
            _add_candidate("hash_join", hj_io, hj_cpu, frozenset())

        # 4. Sort-Merge Join (exploits pre-sorted interesting orders on join keys)
        if force_operator in (None, "merge_join"):
            best_mj: tuple[float, float, frozenset[str]] | None = None
            for e in connecting_edges:
                u_in_left = bool(left.mask & (1 << e.u))
                l_key = f"{tables[e.u].name}.{e.col_u}" if (u_in_left and e.col_u) else (
                    f"{tables[e.v].name}.{e.col_v}" if (not u_in_left and e.col_v) else None
                )
                r_key = f"{tables[e.v].name}.{e.col_v}" if (u_in_left and e.col_v) else (
                    f"{tables[e.u].name}.{e.col_u}" if (not u_in_left and e.col_u) else None
                )
                l_sorted = l_key is not None and l_key in left.sorted_on
                r_sorted = r_key is not None and r_key in right.sorted_on
                lio, lcpu = _external_sort_cost(left.cardinality, left.pages, l_sorted, cp)
                rio, rcpu = _external_sort_cost(right.cardinality, right.pages, r_sorted, cp)
                m_io = lio + rio
                m_cpu = lcpu + rcpu + (left.cardinality + right.cardinality + out_card) * cp.cpu_tuple_cost
                out_sorted = frozenset(x for x in (l_key, r_key) if x is not None)
                if best_mj is None or (m_io + m_cpu) < (best_mj[0] + best_mj[1]):
                    best_mj = (m_io, m_cpu, out_sorted)
            if best_mj is not None:
                _add_candidate("merge_join", best_mj[0], best_mj[1], best_mj[2])

    if not candidates:
        raise OracleValidationError(f"No valid physical join operator available (force_operator={force_operator!r})")

    op_rank = {"hash_join": 0, "merge_join": 1, "index_nested_loop_join": 2, "nested_loop_join": 3}
    candidates.sort(key=lambda p: (round(p.total_cost, 9), op_rank.get(p.operator, 9)))
    return candidates[0]


def solve_selinger_join_optimizer(params: dict[str, Any]) -> dict[str, Any]:
    raw_tables = params.get("tables")
    if not isinstance(raw_tables, list) or len(raw_tables) == 0:
        raise OracleValidationError("Parameter 'tables' must be a non-empty list")
    if len(raw_tables) > MAX_TABLES_SELIN:
        raise OracleValidationError(
            f"Selinger DP supports at most N <= {MAX_TABLES_SELIN} tables, got {len(raw_tables)}"
        )

    raw_cp = params.get("cost_params", {})
    if not isinstance(raw_cp, dict):
        raise OracleValidationError("'cost_params' must be a dict")
    cp = _CostParams(
        page_bytes=_check_float(raw_cp.get("page_bytes", 8192.0), "cost_params.page_bytes", lo=64.0),
        seq_page_cost=_check_float(raw_cp.get("seq_page_cost", 1.0), "cost_params.seq_page_cost", lo=0.0, strict_lo=True),
        random_page_cost=_check_float(raw_cp.get("random_page_cost", 4.0), "cost_params.random_page_cost", lo=0.0, strict_lo=True),
        cpu_tuple_cost=_check_float(raw_cp.get("cpu_tuple_cost", 0.01), "cost_params.cpu_tuple_cost", lo=0.0),
        cpu_hash_cost=_check_float(raw_cp.get("cpu_hash_cost", 0.005), "cost_params.cpu_hash_cost", lo=0.0),
        cpu_sort_cost=_check_float(raw_cp.get("cpu_sort_cost", 0.015), "cost_params.cpu_sort_cost", lo=0.0),
        buffer_pages=_check_float(raw_cp.get("buffer_pages", 128.0), "cost_params.buffer_pages", lo=3.0),
    )

    tables: list[_TableSpec] = []
    name_to_idx: dict[str, int] = {}
    for idx, t in enumerate(raw_tables):
        if not isinstance(t, dict):
            raise OracleValidationError(f"tables[{idx}] must be a dict")
        name = str(t.get("name", "")).strip()
        if not name:
            raise OracleValidationError(f"tables[{idx}] missing non-empty 'name'")
        if name in name_to_idx:
            raise OracleValidationError(f"Duplicate table name {name!r}")
        rows = _check_float(t.get("rows", t.get("cardinality")), f"tables[{name}].rows", lo=0.0, strict_lo=True)
        fsel = _check_float(
            t.get("filter_selectivity", t.get("selectivity", 1.0)),
            f"tables[{name}].filter_selectivity",
            lo=0.0,
            hi=1.0,
            strict_lo=True,
        )
        row_bytes = _check_float(t.get("row_bytes", 100.0), f"tables[{name}].row_bytes", lo=1.0)
        if "pages" in t and t["pages"] is not None:
            base_pages = _check_float(t["pages"], f"tables[{name}].pages", lo=1.0)
        else:
            base_pages = max(1.0, math.ceil(rows * row_bytes / cp.page_bytes))
        eff_rows = max(1.0, rows * fsel)
        eff_pages = max(1.0, math.ceil(eff_rows * row_bytes / cp.page_bytes))
        has_filter_index = bool(t.get("has_filter_index", False))
        idx_cols = frozenset(str(c).strip() for c in t.get("indexed_columns", []) if str(c).strip())
        sorted_cols = frozenset(
            f"{name}.{str(c).strip()}" for c in t.get("sorted_on", []) if str(c).strip()
        )
        name_to_idx[name] = idx
        tables.append(
            _TableSpec(
                idx=idx,
                name=name,
                rows=rows,
                filter_selectivity=fsel,
                eff_rows=eff_rows,
                row_bytes=row_bytes,
                base_pages=base_pages,
                eff_pages=eff_pages,
                has_filter_index=has_filter_index,
                indexed_columns=idx_cols,
                sorted_on=sorted_cols,
            )
        )

    n = len(tables)
    raw_joins = params.get("joins", params.get("edges", params.get("join_edges", [])))
    if not isinstance(raw_joins, list):
        raise OracleValidationError("'joins' must be a list")
    if len(raw_joins) > MAX_JOINS_SELIN:
        raise OracleValidationError(f"Too many join edges ({len(raw_joins)} > {MAX_JOINS_SELIN})")

    edges: list[_JoinEdgeSpec] = []
    adj_bits: list[int] = [0] * n
    for j_idx, je in enumerate(raw_joins):
        if not isinstance(je, dict):
            raise OracleValidationError(f"joins[{j_idx}] must be a dict")
        lname = str(je.get("left", je.get("table_a", ""))).strip()
        rname = str(je.get("right", je.get("table_b", ""))).strip()
        if lname not in name_to_idx:
            raise OracleValidationError(f"joins[{j_idx}] references unknown left table {lname!r}")
        if rname not in name_to_idx:
            raise OracleValidationError(f"joins[{j_idx}] references unknown right table {rname!r}")
        u, v = name_to_idx[lname], name_to_idx[rname]
        if u == v:
            raise OracleValidationError(f"joins[{j_idx}] cannot self-join table {lname!r}")
        if "selectivity" in je and je["selectivity"] is not None:
            jsel = _check_float(je["selectivity"], f"joins[{j_idx}].selectivity", lo=0.0, hi=1.0, strict_lo=True)
        elif "ndv_left" in je and "ndv_right" in je:
            ndv_l = _check_float(je["ndv_left"], f"joins[{j_idx}].ndv_left", lo=1.0)
            ndv_r = _check_float(je["ndv_right"], f"joins[{j_idx}].ndv_right", lo=1.0)
            jsel = 1.0 / max(ndv_l, ndv_r)
        else:
            jsel = 0.1
        col_u = str(je["column_left"]).strip() if je.get("column_left") is not None else None
        col_v = str(je["column_right"]).strip() if je.get("column_right") is not None else None
        edges.append(_JoinEdgeSpec(u=u, v=v, selectivity=jsel, col_u=col_u, col_v=col_v))
        adj_bits[u] |= 1 << v
        adj_bits[v] |= 1 << u

    allow_cartesian = bool(params.get("allow_cartesian", False))

    # Check graph connectivity
    visited_mask = 1
    q_conn: deque[int] = deque([0])
    while q_conn:
        cur = q_conn.popleft()
        nb = adj_bits[cur] & ~visited_mask
        while nb:
            lsb = nb & -nb
            nxt = lsb.bit_length() - 1
            visited_mask |= lsb
            q_conn.append(nxt)
            nb ^= lsb
    full_mask = (1 << n) - 1
    connected_graph = visited_mask == full_mask

    # Precompute subset cardinalities, pages, and neighbor masks for all 2^N masks
    subset_card: list[float] = [1.0] * (1 << n)
    subset_pages: list[float] = [1.0] * (1 << n)
    subset_row_bytes: list[float] = [0.0] * (1 << n)
    subset_adj: list[int] = [0] * (1 << n)

    for mask in range(1, 1 << n):
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        prev = mask ^ lsb
        subset_row_bytes[mask] = subset_row_bytes[prev] + tables[i].row_bytes
        subset_adj[mask] = subset_adj[prev] | adj_bits[i]

        # Exact System-R cardinality
        card = 1.0
        tmp = mask
        while tmp:
            b = tmp & -tmp
            ti = b.bit_length() - 1
            card *= tables[ti].eff_rows
            tmp ^= b
        for e in edges:
            if (mask & (1 << e.u)) and (mask & (1 << e.v)):
                card *= e.selectivity
        card = max(1.0, card)
        subset_card[mask] = card
        subset_pages[mask] = max(1.0, math.ceil(card * subset_row_bytes[mask] / cp.page_bytes))

    def _connecting_edges(mask_a: int, mask_b: int) -> list[_JoinEdgeSpec]:
        out: list[_JoinEdgeSpec] = []
        for e in edges:
            if ((mask_a & (1 << e.u)) and (mask_b & (1 << e.v))) or (
                (mask_a & (1 << e.v)) and (mask_b & (1 << e.u))
            ):
                out.append(e)
        return out

    # Base scan plans (singletons)
    base_plans: dict[int, _PlanNode] = {}
    for t in tables:
        seq_io = t.base_pages * cp.seq_page_cost
        seq_cpu = t.rows * cp.cpu_tuple_cost
        seq_tot = seq_io + seq_cpu

        best_op = "seq_scan"
        best_io, best_cpu, best_tot = seq_io, seq_cpu, seq_tot
        if t.has_filter_index and t.filter_selectivity < 1.0:
            idx_io = max(1.0, math.ceil(t.base_pages * t.filter_selectivity)) * cp.random_page_cost
            idx_cpu = t.eff_rows * cp.cpu_tuple_cost
            if idx_io + idx_cpu < best_tot:
                best_op, best_io, best_cpu, best_tot = "index_scan", idx_io, idx_cpu, idx_io + idx_cpu

        m = 1 << t.idx
        base_plans[m] = _PlanNode(
            mask=m,
            operator=best_op,
            total_cost=best_tot,
            io_cost=best_io,
            cpu_cost=best_cpu,
            cardinality=t.eff_rows,
            pages=t.eff_pages,
            table_name=t.name,
            sorted_on=t.sorted_on,
        )

    # Group masks by popcount
    masks_by_size: dict[int, list[int]] = {s: [] for s in range(1, n + 1)}
    for mask in range(1, 1 << n):
        masks_by_size[mask.bit_count()].append(mask)

    # 1. Exact Left-Deep Selinger DP
    dp_left: dict[int, _PlanNode] = dict(base_plans)
    left_subsets_eval = n
    for size in range(2, n + 1):
        for mask in masks_by_size[size]:
            # First try connected extensions (avoiding Cartesian products when possible)
            best_plan: _PlanNode | None = None
            for phase_allow_cart in ((False,) if connected_graph and not allow_cartesian else (False, True)):
                tmp = mask
                while tmp:
                    lsb = tmp & -tmp
                    prev = mask ^ lsb
                    tmp ^= lsb
                    if prev not in dp_left:
                        continue
                    has_edge = bool(subset_adj[prev] & lsb)
                    if not has_edge and not phase_allow_cart:
                        continue
                    conn = _connecting_edges(prev, lsb) if has_edge else []
                    cand = _best_join_node(
                        dp_left[prev],
                        base_plans[lsb],
                        mask,
                        subset_card[mask],
                        subset_pages[mask],
                        conn,
                        tables,
                        cp,
                    )
                    if best_plan is None or cand.total_cost < best_plan.total_cost - 1e-12:
                        best_plan = cand
                if best_plan is not None and not allow_cartesian:
                    break
            if best_plan is not None:
                dp_left[mask] = best_plan
                left_subsets_eval += 1

    # 2. Exact Bushy Selinger DP (O(3^N))
    dp_bushy: dict[int, _PlanNode] = dict(base_plans)
    bushy_subsets_eval = n
    for size in range(2, n + 1):
        for mask in masks_by_size[size]:
            best_plan = None
            phases = (False,) if (connected_graph and not allow_cartesian) else (False, True)
            for phase_allow_cart in phases:
                sub = (mask - 1) & mask
                while sub > 0:
                    other = mask ^ sub
                    if sub in dp_bushy and other in dp_bushy:
                        has_edge = bool(subset_adj[sub] & other)
                        if has_edge or phase_allow_cart:
                            conn = _connecting_edges(sub, other) if has_edge else []
                            cand = _best_join_node(
                                dp_bushy[sub],
                                dp_bushy[other],
                                mask,
                                subset_card[mask],
                                subset_pages[mask],
                                conn,
                                tables,
                                cp,
                            )
                            if best_plan is None or cand.total_cost < best_plan.total_cost - 1e-12:
                                best_plan = cand
                    sub = (sub - 1) & mask
                if best_plan is not None and not allow_cartesian:
                    break
            if best_plan is not None:
                dp_bushy[mask] = best_plan
                bushy_subsets_eval += 1

    opt_left = dp_left[full_mask]
    opt_bushy = dp_bushy[full_mask]

    # 3. Naive Left-Deep Order Plan (input table order or explicit naive_order)
    if "naive_order" in params and params["naive_order"] is not None:
        raw_no = params["naive_order"]
        if not isinstance(raw_no, list) or len(raw_no) != n:
            raise OracleValidationError(f"'naive_order' must be a permutation of all {n} table names")
        naive_indices = []
        seen_no: set[str] = set()
        for nm in raw_no:
            nms = str(nm).strip()
            if nms not in name_to_idx or nms in seen_no:
                raise OracleValidationError(f"Invalid or duplicate table {nms!r} in 'naive_order'")
            seen_no.add(nms)
            naive_indices.append(name_to_idx[nms])
    else:
        naive_indices = list(range(n))

    def _eval_fixed_left_deep(order_indices: list[int], force_op: str | None = None) -> _PlanNode:
        cur = base_plans[1 << order_indices[0]]
        for nxt_i in order_indices[1:]:
            nxt_bit = 1 << nxt_i
            new_mask = cur.mask | nxt_bit
            conn = _connecting_edges(cur.mask, nxt_bit)
            cur = _best_join_node(
                cur,
                base_plans[nxt_bit],
                new_mask,
                subset_card[new_mask],
                subset_pages[new_mask],
                conn,
                tables,
                cp,
                force_operator=force_op,
            )
        return cur

    naive_best_op = _eval_fixed_left_deep(naive_indices, force_op=None)
    naive_nlj = _eval_fixed_left_deep(naive_indices, force_op="nested_loop_join")

    ld_speedup = naive_best_op.total_cost / max(1e-12, opt_left.total_cost)
    bushy_speedup = naive_best_op.total_cost / max(1e-12, opt_bushy.total_cost)
    bushy_vs_ld = opt_left.total_cost / max(1e-12, opt_bushy.total_cost)
    ld_saved_pct = 100.0 * (1.0 - opt_left.total_cost / max(1e-12, naive_best_op.total_cost))
    bushy_saved_pct = 100.0 * (1.0 - opt_bushy.total_cost / max(1e-12, naive_best_op.total_cost))

    return {
        "ok": True,
        "mode": "selinger_join_optimizer",
        "table_count": n,
        "join_edge_count": len(edges),
        "connected_join_graph": connected_graph,
        "allow_cartesian": allow_cartesian,
        "output_cardinality": round(subset_card[full_mask], 6),
        "optimal_left_deep": {
            "total_cost": round(opt_left.total_cost, 6),
            "io_cost": round(opt_left.io_cost, 6),
            "cpu_cost": round(opt_left.cpu_cost, 6),
            "join_order": _plan_leaf_order(opt_left),
            "plan_notation": _plan_notation(opt_left),
            "operators_used": _plan_operators(opt_left),
            "plan_tree": _plan_to_dict(opt_left),
        },
        "optimal_bushy": {
            "total_cost": round(opt_bushy.total_cost, 6),
            "io_cost": round(opt_bushy.io_cost, 6),
            "cpu_cost": round(opt_bushy.cpu_cost, 6),
            "is_strictly_bushy": _is_strictly_bushy(opt_bushy),
            "join_order": _plan_leaf_order(opt_bushy),
            "plan_notation": _plan_notation(opt_bushy),
            "operators_used": _plan_operators(opt_bushy),
            "plan_tree": _plan_to_dict(opt_bushy),
        },
        "naive_plan": {
            "total_cost": round(naive_best_op.total_cost, 6),
            "io_cost": round(naive_best_op.io_cost, 6),
            "cpu_cost": round(naive_best_op.cpu_cost, 6),
            "nlj_only_total_cost": round(naive_nlj.total_cost, 6),
            "join_order": _plan_leaf_order(naive_best_op),
            "plan_notation": _plan_notation(naive_best_op),
            "plan_tree": _plan_to_dict(naive_best_op),
        },
        "cost_reduction_vs_naive": {
            "left_deep_speedup": round(ld_speedup, 6),
            "bushy_speedup": round(bushy_speedup, 6),
            "bushy_vs_left_deep_speedup": round(bushy_vs_ld, 6),
            "left_deep_vs_naive_nlj_speedup": round(naive_nlj.total_cost / max(1e-12, opt_left.total_cost), 6),
            "bushy_vs_naive_nlj_speedup": round(naive_nlj.total_cost / max(1e-12, opt_bushy.total_cost), 6),
            "left_deep_cost_saved_pct": round(ld_saved_pct, 4),
            "bushy_cost_saved_pct": round(bushy_saved_pct, 4),
        },
        "invariants": {
            "bushy_le_left_deep": opt_bushy.total_cost <= opt_left.total_cost + 1e-9,
            "left_deep_le_naive": opt_left.total_cost <= naive_best_op.total_cost + 1e-9,
            "bushy_strictly_beats_left_deep": opt_bushy.total_cost < opt_left.total_cost - 1e-9,
        },
        "dp_stats": {
            "left_deep_subsets_evaluated": left_subsets_eval,
            "bushy_subsets_evaluated": bushy_subsets_eval,
        },
    }


# ===========================================================================
# MODE 3: FD Closure, Canonical Cover, Candidate Keys & Lossless BCNF Engine
# ===========================================================================
def _parse_attr_set(raw: Any, universe: frozenset[str], field_name: str) -> frozenset[str]:
    all_single_char = all(len(a) == 1 for a in universe)
    if isinstance(raw, (list, tuple, set, frozenset)):
        items = [str(x).strip() for x in raw if str(x).strip()]
    elif isinstance(raw, str):
        s = raw.strip()
        if not s:
            return frozenset()
        if "," in s:
            items = [p.strip() for p in s.split(",") if p.strip()]
        elif " " in s:
            items = [p.strip() for p in s.split() if p.strip()]
        elif s in universe:
            items = [s]
        elif all_single_char:
            items = list(s)
        else:
            items = [s]
    else:
        raise OracleValidationError(f"'{field_name}' must be a list or string of attributes")

    unknown = [a for a in items if a not in universe]
    if unknown:
        raise OracleValidationError(f"'{field_name}' contains undeclared attributes: {unknown}")
    return frozenset(items)


def _parse_fds(raw_fds: Any, universe: frozenset[str]) -> list[tuple[frozenset[str], frozenset[str]]]:
    if not isinstance(raw_fds, list):
        raise OracleValidationError("'fds' must be a list of functional dependencies")
    if len(raw_fds) > MAX_FDS:
        raise OracleValidationError(f"Too many functional dependencies ({len(raw_fds)} > {MAX_FDS})")
    fds: list[tuple[frozenset[str], frozenset[str]]] = []
    for idx, item in enumerate(raw_fds):
        if isinstance(item, str):
            if "->" not in item:
                raise OracleValidationError(f"fds[{idx}] string {item!r} must contain '->'")
            lhs_s, rhs_s = item.split("->", 1)
            lhs = _parse_attr_set(lhs_s, universe, f"fds[{idx}].lhs")
            rhs = _parse_attr_set(rhs_s, universe, f"fds[{idx}].rhs")
        elif isinstance(item, dict):
            raw_l = item.get("lhs", item.get("left", item.get("determinant")))
            raw_r = item.get("rhs", item.get("right", item.get("dependent")))
            if raw_l is None or raw_r is None:
                raise OracleValidationError(f"fds[{idx}] dict must specify 'lhs' and 'rhs'")
            lhs = _parse_attr_set(raw_l, universe, f"fds[{idx}].lhs")
            rhs = _parse_attr_set(raw_r, universe, f"fds[{idx}].rhs")
        else:
            raise OracleValidationError(f"fds[{idx}] must be a dict or string")
        if not lhs:
            raise OracleValidationError(f"fds[{idx}] has empty LHS")
        if not rhs:
            raise OracleValidationError(f"fds[{idx}] has empty RHS")
        fds.append((lhs, rhs))
    return fds


def _attribute_closure(
    seed: frozenset[str],
    fds: Sequence[tuple[frozenset[str], frozenset[str]]],
    *,
    record_trace: bool = False,
) -> tuple[frozenset[str], list[dict[str, Any]]]:
    closure = set(seed)
    trace: list[dict[str, Any]] = []
    changed = True
    while changed:
        changed = False
        for lhs, rhs in fds:
            if lhs.issubset(closure):
                added = rhs - closure
                if added:
                    closure |= added
                    changed = True
                    if record_trace:
                        trace.append(
                            {
                                "applied_fd": f"{','.join(sorted(lhs))} -> {','.join(sorted(rhs))}",
                                "added": sorted(added),
                                "closure_after": sorted(closure),
                            }
                        )
    return frozenset(closure), trace


def _fd_sort_key(fd: tuple[frozenset[str], str]) -> tuple[int, tuple[str, ...], str]:
    lhs, r = fd
    return (len(lhs), tuple(sorted(lhs)), r)


def _compute_canonical_cover(
    raw_fds: Sequence[tuple[frozenset[str], frozenset[str]]],
) -> tuple[list[tuple[frozenset[str], str]], list[tuple[frozenset[str], frozenset[str]]]]:
    """Exact 3-step textbook minimal/canonical cover algorithm."""
    # Step 1: Decompose RHS to singletons, drop trivial & duplicate FDs
    single_set: set[tuple[frozenset[str], str]] = set()
    for lhs, rhs in raw_fds:
        for a in rhs:
            if a not in lhs:
                single_set.add((lhs, a))
    fc_list = sorted(single_set, key=_fd_sort_key)

    # Step 2: Minimize LHS (remove extraneous attributes on LHS)
    changed = True
    while changed:
        changed = False
        fc_pairs = [(l, frozenset([r])) for l, r in fc_list]
        new_list: list[tuple[frozenset[str], str]] = []
        for idx, (lhs, r) in enumerate(fc_list):
            cur_lhs = lhs
            for a in sorted(cur_lhs):
                if len(cur_lhs) <= 1:
                    break
                reduced = cur_lhs - {a}
                cl, _ = _attribute_closure(reduced, fc_pairs)
                if r in cl:
                    cur_lhs = reduced
                    changed = True
                    fc_pairs[idx] = (cur_lhs, frozenset([r]))
            new_list.append((cur_lhs, r))
        fc_list = sorted(set(new_list), key=_fd_sort_key)

    # Step 3: Remove redundant FDs
    i = 0
    while i < len(fc_list):
        lhs, r = fc_list[i]
        others = [(l2, frozenset([r2])) for j, (l2, r2) in enumerate(fc_list) if j != i]
        cl, _ = _attribute_closure(lhs, others)
        if r in cl:
            fc_list.pop(i)
        else:
            i += 1

    fc_list.sort(key=_fd_sort_key)

    # Grouped canonical cover (union rule for equal LHS)
    grouped_map: dict[frozenset[str], set[str]] = {}
    for lhs, r in fc_list:
        grouped_map.setdefault(lhs, set()).add(r)
    grouped = [
        (lhs, frozenset(rhs_set))
        for lhs, rhs_set in sorted(grouped_map.items(), key=lambda kv: (len(kv[0]), tuple(sorted(kv[0]))))
    ]
    return fc_list, grouped


def _find_all_candidate_keys(
    universe: frozenset[str],
    fc_grouped: Sequence[tuple[frozenset[str], frozenset[str]]],
) -> list[frozenset[str]]:
    """Exact Lucchesi-Osborn (1978) algorithm finding ALL candidate keys."""
    if not universe:
        return [frozenset()]

    lhs_all: set[str] = set()
    rhs_all: set[str] = set()
    for lhs, rhs in fc_grouped:
        lhs_all |= lhs
        rhs_all |= rhs

    r_only = rhs_all - lhs_all
    core = universe - rhs_all  # L_only U N_neither (must be in EVERY candidate key)

    def _minimize_superkey(superkey: frozenset[str]) -> frozenset[str]:
        cur = set(superkey)
        for a in sorted(cur - core):
            trial = frozenset(cur - {a})
            cl, _ = _attribute_closure(trial, fc_grouped)
            if cl == universe:
                cur.remove(a)
        return frozenset(cur)

    # Quick check if core itself is already a superkey -> unique candidate key!
    cl_core, _ = _attribute_closure(core, fc_grouped)
    if cl_core == universe:
        return [core]

    # Initial candidate key K0 minimized from (U - R_only)
    k0 = _minimize_superkey(universe - r_only)
    keys: set[frozenset[str]] = {k0}
    queue: deque[frozenset[str]] = deque([k0])

    while queue:
        k = queue.popleft()
        for lhs, rhs in fc_grouped:
            # Lucchesi-Osborn step: S = L U (K - R) is guaranteed to be a superkey
            s = lhs | (k - rhs)
            if any(existing.issubset(s) for existing in keys):
                continue
            k_new = _minimize_superkey(s)
            if k_new not in keys:
                if len(keys) >= MAX_CANDIDATE_KEYS:
                    raise OracleValidationError(
                        f"Number of candidate keys exceeds cap MAX_CANDIDATE_KEYS={MAX_CANDIDATE_KEYS}"
                    )
                keys.add(k_new)
                queue.append(k_new)

    return sorted(keys, key=lambda k: (len(k), tuple(sorted(k))))


def _is_superkey(attr_set: frozenset[str], candidate_keys: Sequence[frozenset[str]]) -> bool:
    return any(ck.issubset(attr_set) for ck in candidate_keys)


def _format_fd(lhs: frozenset[str], rhs: frozenset[str] | str) -> dict[str, Any]:
    rhs_sorted = [rhs] if isinstance(rhs, str) else sorted(rhs)
    lhs_sorted = sorted(lhs)
    return {
        "lhs": lhs_sorted,
        "rhs": rhs_sorted,
        "notation": f"{', '.join(lhs_sorted)} -> {', '.join(rhs_sorted)}",
    }


def _project_fds_exact(
    sub_rel: frozenset[str],
    fc_grouped: Sequence[tuple[frozenset[str], frozenset[str]]],
) -> tuple[list[tuple[frozenset[str], str]], list[tuple[frozenset[str], frozenset[str]]]]:
    """Exact projection of F+ onto sub_rel via pruned subset BFS, reduced to canonical cover."""
    attrs = sorted(sub_rel)
    k = len(attrs)
    if k <= 1:
        return [], []
    if k > MAX_BCNF_EXACT_ATTRS:
        raise OracleValidationError(
            f"Exact FD projection for BCNF requires |R| <= {MAX_BCNF_EXACT_ATTRS}, got {k}"
        )

    raw_proj: list[tuple[frozenset[str], frozenset[str]]] = []
    # Enumerate subsets of sub_rel in increasing cardinality, pruning superkeys of sub_rel!
    superkeys_of_sub: list[frozenset[str]] = []
    visited = 0

    def _rec(start_idx: int, current: list[str], target_size: int) -> None:
        nonlocal visited
        if len(current) == target_size:
            visited += 1
            if visited > MAX_PROJECTION_SUBSETS:
                raise OracleValidationError("FD projection subset cap exceeded")
            x = frozenset(current)
            if any(sk.issubset(x) for sk in superkeys_of_sub):
                return
            cl, _ = _attribute_closure(x, fc_grouped)
            proj_cl = cl & sub_rel
            added = proj_cl - x
            if added:
                raw_proj.append((x, added))
            if proj_cl == sub_rel:
                superkeys_of_sub.append(x)
            return
        need = target_size - len(current)
        for i in range(start_idx, k - need + 1):
            current.append(attrs[i])
            _rec(i + 1, current, target_size)
            current.pop()

    for sz in range(1, k):
        _rec(0, [], sz)

    return _compute_canonical_cover(raw_proj)


def _find_bcnf_violation_in_relation(
    sub_rel: frozenset[str],
    fc_grouped: Sequence[tuple[frozenset[str], frozenset[str]]],
) -> tuple[frozenset[str], frozenset[str]] | None:
    """Find deterministic minimal BCNF violation X -> Y in sub_rel (Y = (X+ & sub_rel) - X)."""
    attrs = sorted(sub_rel)
    k = len(attrs)
    if k <= 2:
        # Every 2-attribute relation is ALWAYS in BCNF!
        return None
    if k > MAX_BCNF_EXACT_ATTRS:
        raise OracleValidationError(
            f"Exact BCNF decomposition requires |R| <= {MAX_BCNF_EXACT_ATTRS}, got {k}"
        )

    superkeys_of_sub: list[frozenset[str]] = []
    visited = 0

    def _search_size(start_idx: int, current: list[str], target_size: int) -> tuple[frozenset[str], frozenset[str]] | None:
        nonlocal visited
        if len(current) == target_size:
            visited += 1
            if visited > MAX_PROJECTION_SUBSETS:
                raise OracleValidationError("BCNF violation search subset cap exceeded")
            x = frozenset(current)
            if any(sk.issubset(x) for sk in superkeys_of_sub):
                return None
            cl, _ = _attribute_closure(x, fc_grouped)
            proj_cl = cl & sub_rel
            if proj_cl == sub_rel:
                superkeys_of_sub.append(x)
                return None
            added = proj_cl - x
            if added:
                return (x, added)
            return None
        need = target_size - len(current)
        for i in range(start_idx, k - need + 1):
            current.append(attrs[i])
            hit = _search_size(i + 1, current, target_size)
            current.pop()
            if hit is not None:
                return hit
        return None

    for sz in range(1, k - 1):
        hit = _search_size(0, [], sz)
        if hit is not None:
            return hit
    return None


def _check_dependency_preservation(
    relations: Sequence[frozenset[str]],
    fc_single: Sequence[tuple[frozenset[str], str]],
    fc_grouped: Sequence[tuple[frozenset[str], frozenset[str]]],
) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]]]:
    """Polynomial-time exact dependency preservation test (Ullman / Silberschatz Ch. 7)."""
    preserved: list[dict[str, Any]] = []
    lost: list[dict[str, Any]] = []
    for lhs, r in fc_single:
        res = set(lhs)
        changed = True
        while changed:
            changed = False
            for rel in relations:
                inter = frozenset(res) & rel
                if not inter:
                    continue
                cl, _ = _attribute_closure(inter, fc_grouped)
                t = cl & rel
                if not t.issubset(res):
                    res |= t
                    changed = True
        fd_obj = _format_fd(lhs, r)
        if r in res:
            preserved.append(fd_obj)
        else:
            lost.append(fd_obj)
    return len(lost) == 0, preserved, lost


def _chase_lossless_join(
    universe: frozenset[str],
    relations: Sequence[frozenset[str]],
    fc_single: Sequence[tuple[frozenset[str], str]],
) -> dict[str, Any]:
    """Exact Aho-Beeri-Ullman Tableau Chase lossless-join verification algorithm."""
    attrs = sorted(universe)
    col_idx = {a: i for i, a in enumerate(attrs)}
    m = len(relations)
    if m == 0:
        return {"lossless_join": False, "winning_row_index": None, "chase_steps": 0}
    union_attrs: set[str] = set()
    for rel in relations:
        union_attrs |= rel
    if frozenset(union_attrs) != universe:
        return {
            "lossless_join": False,
            "winning_row_index": None,
            "chase_steps": 0,
            "missing_attributes": sorted(universe - union_attrs),
        }

    # Distinguished symbol for col j is (0, j); non-distinguished for row i, col j is (1, i, j)
    tableau: list[list[tuple[int, ...]]] = []
    for i, rel in enumerate(relations):
        row = [(0, j) if attrs[j] in rel else (1, i, j) for j in range(len(attrs))]
        tableau.append(row)

    steps = 0
    changed = True
    while changed:
        changed = False
        for lhs, r in fc_single:
            lhs_cols = [col_idx[a] for a in sorted(lhs)]
            r_col = col_idx[r]
            # Group rows by their LHS tuple
            groups: dict[tuple[tuple[int, ...], ...], list[int]] = {}
            for i in range(m):
                key = tuple(tableau[i][c] for c in lhs_cols)
                groups.setdefault(key, []).append(i)
            for r_indices in groups.values():
                if len(r_indices) < 2:
                    continue
                # Pick smallest symbol (distinguished (0, j) always beats non-distinguished (1, i, j))
                target_sym = min(tableau[i][r_col] for i in r_indices)
                for i in r_indices:
                    if tableau[i][r_col] != target_sym:
                        tableau[i][r_col] = target_sym
                        changed = True
                        steps += 1

    winning_row: int | None = None
    for i, row in enumerate(tableau):
        if all(sym[0] == 0 for sym in row):
            winning_row = i
            break

    return {
        "lossless_join": winning_row is not None,
        "winning_row_index": winning_row,
        "chase_steps": steps,
    }


def solve_fd_closure_and_bcnf(params: dict[str, Any]) -> dict[str, Any]:
    raw_attrs = params.get("attributes")
    if isinstance(raw_attrs, str):
        if "," in raw_attrs:
            attr_list = [a.strip() for a in raw_attrs.split(",") if a.strip()]
        elif " " in raw_attrs.strip():
            attr_list = [a.strip() for a in raw_attrs.split() if a.strip()]
        else:
            attr_list = list(raw_attrs.strip())
    elif isinstance(raw_attrs, list):
        attr_list = [str(a).strip() for a in raw_attrs if str(a).strip()]
    else:
        raise OracleValidationError("'attributes' must be a non-empty list or string of attribute names")

    if not attr_list:
        raise OracleValidationError("'attributes' must be non-empty")
    if len(set(attr_list)) != len(attr_list):
        raise OracleValidationError("'attributes' contains duplicate attribute names")
    if len(attr_list) > MAX_ATTRIBUTES:
        raise OracleValidationError(
            f"Attribute count {len(attr_list)} exceeds MAX_ATTRIBUTES={MAX_ATTRIBUTES}"
        )

    universe = frozenset(attr_list)
    raw_fds = params.get("fds", params.get("functional_dependencies", []))
    parsed_fds = _parse_fds(raw_fds, universe)

    # 1. Canonical / Minimal Cover
    fc_single, fc_grouped = _compute_canonical_cover(parsed_fds)

    # Verify equivalence invariant: F |= F_c and F_c |= F
    fc_implies_orig = all(
        rhs.issubset(_attribute_closure(lhs, fc_grouped)[0]) for lhs, rhs in parsed_fds
    )
    orig_implies_fc = all(
        rhs.issubset(_attribute_closure(lhs, parsed_fds)[0]) for lhs, rhs in fc_grouped
    )

    # 2. Optional query_closure X+
    closure_result: dict[str, Any] | None = None
    if "query_closure" in params and params["query_closure"] is not None:
        qx = _parse_attr_set(params["query_closure"], universe, "query_closure")
        q_cl, q_trace = _attribute_closure(qx, fc_grouped, record_trace=True)
        closure_result = {
            "input_attributes": sorted(qx),
            "closure": sorted(q_cl),
            "is_superkey": q_cl == universe,
            "derivation_trace": q_trace,
        }

    # 3. ALL Candidate Keys via exact Lucchesi-Osborn
    candidate_keys = _find_all_candidate_keys(universe, fc_grouped)
    prime_attrs = frozenset().union(*candidate_keys) if candidate_keys else frozenset()
    non_prime_attrs = universe - prime_attrs

    # 4. Exact Normal Form Classification (1NF / 2NF / 3NF / BCNF)
    # 2NF violations: non-prime attribute A in (K - {k})+ for some candidate key K and k in K
    violations_2nf_map: dict[tuple[frozenset[str], str], dict[str, Any]] = {}
    for ck in candidate_keys:
        if len(ck) <= 1:
            continue
        for drop_a in sorted(ck):
            proper_sub = ck - {drop_a}
            cl_sub, _ = _attribute_closure(proper_sub, fc_grouped)
            for np_attr in sorted(cl_sub & non_prime_attrs):
                # Minimize proper_sub while keeping np_attr in closure
                min_sub = set(proper_sub)
                for m_a in sorted(min_sub):
                    if len(min_sub) <= 1:
                        break
                    trial = frozenset(min_sub - {m_a})
                    t_cl, _ = _attribute_closure(trial, fc_grouped)
                    if np_attr in t_cl:
                        min_sub.remove(m_a)
                min_fs = frozenset(min_sub)
                vkey = (min_fs, np_attr)
                if vkey not in violations_2nf_map:
                    violations_2nf_map[vkey] = {
                        **_format_fd(min_fs, np_attr),
                        "violated_candidate_key": sorted(ck),
                        "reason": (
                            f"Non-prime attribute '{np_attr}' is partially dependent on proper subset "
                            f"{sorted(min_fs)} of candidate key {sorted(ck)}"
                        ),
                    }
    violations_2nf = [
        violations_2nf_map[k]
        for k in sorted(violations_2nf_map.keys(), key=lambda x: (len(x[0]), tuple(sorted(x[0])), x[1]))
    ]

    # 3NF violations: non-trivial X -> A in Fc where X is NOT a superkey AND A is non-prime
    violations_3nf: list[dict[str, Any]] = []
    # BCNF violations: non-trivial X -> A in Fc where X is NOT a superkey
    violations_bcnf: list[dict[str, Any]] = []
    for lhs, r in fc_single:
        if not _is_superkey(lhs, candidate_keys):
            bcnf_v = {
                **_format_fd(lhs, r),
                "reason": f"LHS {sorted(lhs)} is not a superkey",
            }
            violations_bcnf.append(bcnf_v)
            if r in non_prime_attrs:
                violations_3nf.append(
                    {
                        **_format_fd(lhs, r),
                        "reason": f"LHS {sorted(lhs)} is not a superkey and RHS '{r}' is non-prime",
                    }
                )

    is_2nf = len(violations_2nf) == 0
    is_3nf = is_2nf and len(violations_3nf) == 0
    is_bcnf = is_3nf and len(violations_bcnf) == 0

    if is_bcnf:
        highest_nf = "BCNF"
    elif is_3nf:
        highest_nf = "3NF"
    elif is_2nf:
        highest_nf = "2NF"
    else:
        highest_nf = "1NF"

    # 5. Exact Lossless-Join BCNF Decomposition
    bcnf_rels: list[frozenset[str]] = [universe]
    bcnf_steps: list[dict[str, Any]] = []
    if not is_bcnf:
        changed = True
        while changed:
            changed = False
            bcnf_rels.sort(key=lambda r: (len(r), tuple(sorted(r))))
            for idx, rel in enumerate(bcnf_rels):
                viol = _find_bcnf_violation_in_relation(rel, fc_grouped)
                if viol is not None:
                    x, y = viol
                    r1 = x | y
                    r2 = rel - y
                    bcnf_steps.append(
                        {
                            "split_relation": sorted(rel),
                            "violating_fd": _format_fd(x, y),
                            "r1": sorted(r1),
                            "r2": sorted(r2),
                            "shared_key": sorted(r1 & r2),
                        }
                    )
                    bcnf_rels.pop(idx)
                    bcnf_rels.extend([r1, r2])
                    # Remove redundant subset relations
                    dedup: list[frozenset[str]] = []
                    for cand in sorted(bcnf_rels, key=lambda r: (-len(r), tuple(sorted(r)))):
                        if not any(cand.issubset(existing) for existing in dedup):
                            dedup.append(cand)
                    bcnf_rels = dedup
                    changed = True
                    break

    bcnf_rels.sort(key=lambda r: (tuple(sorted(r)), len(r)))

    # Inspect each decomposed relation: exact projected FDs, candidate keys, BCNF verification
    bcnf_rel_details: list[dict[str, Any]] = []
    all_decomposed_bcnf = True
    for idx, rel in enumerate(bcnf_rels):
        if rel == universe:
            p_single, p_grouped = fc_single, fc_grouped
            p_keys = candidate_keys
        else:
            p_single, p_grouped = _project_fds_exact(rel, fc_grouped)
            p_keys = _find_all_candidate_keys(rel, p_grouped)
        rel_is_bcnf = all(_is_superkey(lhs, p_keys) for lhs, _ in p_single)
        if not rel_is_bcnf:
            all_decomposed_bcnf = False
        bcnf_rel_details.append(
            {
                "name": f"R{idx + 1}",
                "attributes": sorted(rel),
                "projected_fds": [_format_fd(l, r) for l, r in p_grouped],
                "candidate_keys": [sorted(k) for k in p_keys],
                "is_bcnf": rel_is_bcnf,
            }
        )

    bcnf_chase = _chase_lossless_join(universe, bcnf_rels, fc_single)
    bcnf_dep_pres, bcnf_preserved_fds, bcnf_lost_fds = _check_dependency_preservation(
        bcnf_rels, fc_single, fc_grouped
    )

    # 6. Optional 3NF Bernstein Synthesis (always lossless AND dependency-preserving)
    synthesis_3nf: dict[str, Any] | None = None
    if bool(params.get("compute_3nf_synthesis", True)):
        syn_rels: list[frozenset[str]] = [lhs | rhs for lhs, rhs in fc_grouped]
        # Remove redundant subset schemas
        pruned_syn: list[frozenset[str]] = []
        for cand in sorted(syn_rels, key=lambda r: (-len(r), tuple(sorted(r)))):
            if not any(cand.issubset(existing) for existing in pruned_syn):
                pruned_syn.append(cand)
        # Ensure at least one relation contains a candidate key
        if not any(any(ck.issubset(rel) for ck in candidate_keys) for rel in pruned_syn):
            if candidate_keys:
                pruned_syn.append(candidate_keys[0])
        pruned_syn.sort(key=lambda r: (tuple(sorted(r)), len(r)))
        syn_chase = _chase_lossless_join(universe, pruned_syn, fc_single)
        syn_dep_pres, _, syn_lost = _check_dependency_preservation(pruned_syn, fc_single, fc_grouped)
        synthesis_3nf = {
            "relations": [sorted(r) for r in pruned_syn],
            "lossless_join_verified": syn_chase["lossless_join"],
            "dependency_preserving": syn_dep_pres,
            "lost_fds": syn_lost,
        }

    # 7. Optional user-supplied decomposition verification
    custom_decomp_check: dict[str, Any] | None = None
    if "verify_decomposition" in params and params["verify_decomposition"] is not None:
        raw_vd = params["verify_decomposition"]
        if not isinstance(raw_vd, list) or not raw_vd:
            raise OracleValidationError("'verify_decomposition' must be a non-empty list of attribute lists")
        vd_rels = [_parse_attr_set(r, universe, f"verify_decomposition[{i}]") for i, r in enumerate(raw_vd)]
        vd_chase = _chase_lossless_join(universe, vd_rels, fc_single)
        vd_dp, vd_pres, vd_lost = _check_dependency_preservation(vd_rels, fc_single, fc_grouped)
        custom_decomp_check = {
            "relations": [sorted(r) for r in vd_rels],
            "lossless_join_verified": vd_chase["lossless_join"],
            "chase": vd_chase,
            "dependency_preserving": vd_dp,
            "preserved_fds": vd_pres,
            "lost_fds": vd_lost,
        }

    return {
        "ok": True,
        "mode": "fd_closure_and_bcnf",
        "attributes": sorted(universe),
        "input_fd_count": len(parsed_fds),
        "canonical_cover": [_format_fd(l, r) for l, r in fc_grouped],
        "canonical_cover_singleton": [_format_fd(l, r) for l, r in fc_single],
        "canonical_cover_equivalence_verified": fc_implies_orig and orig_implies_fc,
        "query_closure_result": closure_result,
        "candidate_keys": [sorted(k) for k in candidate_keys],
        "candidate_key_count": len(candidate_keys),
        "prime_attributes": sorted(prime_attrs),
        "non_prime_attributes": sorted(non_prime_attrs),
        "normal_forms": {
            "highest_normal_form": highest_nf,
            "is_1nf": True,
            "is_2nf": is_2nf,
            "is_3nf": is_3nf,
            "is_bcnf": is_bcnf,
            "violations_2nf": violations_2nf,
            "violations_3nf": violations_3nf,
            "violations_bcnf": violations_bcnf,
        },
        "bcnf_decomposition": {
            "relations": bcnf_rel_details,
            "relation_schemas": [sorted(r) for r in bcnf_rels],
            "decomposition_steps": bcnf_steps,
            "all_relations_bcnf": all_decomposed_bcnf,
            "lossless_join_verified": bcnf_chase["lossless_join"],
            "chase_proof": bcnf_chase,
            "dependency_preserving": bcnf_dep_pres,
            "preserved_fds": bcnf_preserved_fds,
            "lost_fds": bcnf_lost_fds,
        },
        "synthesis_3nf": synthesis_3nf,
        "verify_decomposition_result": custom_decomp_check,
    }


# ===========================================================================
# MODE 4: LSM-Tree (Leveled & Tiered) vs B+Tree RUM Conjecture Cost Model
# ===========================================================================
def _monkey_optimal_bloom_allocation(
    levels: int, size_ratio: float, avg_bits_per_key: float
) -> dict[str, Any]:
    """Dayan/Idreos/Athanassoulis (SIGMOD 2017) Monkey optimal Bloom bits-per-level water-filling."""
    if levels <= 0:
        return {"bits_per_level": [], "fpr_per_level": [], "neg_read_amp": 0.0, "weighted_avg_bits": 0.0}
    if avg_bits_per_key <= 0.0:
        return {
            "bits_per_level": [0.0] * levels,
            "fpr_per_level": [1.0] * levels,
            "neg_read_amp": float(levels),
            "weighted_avg_bits": 0.0,
        }
    if levels == 1:
        fpr = math.exp(-avg_bits_per_key * _LN2_SQ)
        return {
            "bits_per_level": [round(avg_bits_per_key, 8)],
            "fpr_per_level": [fpr],
            "neg_read_amp": fpr,
            "weighted_avg_bits": avg_bits_per_key,
        }

    # Geometric level entry weights w_i proportional to T^(i-1)
    raw_w = [size_ratio ** i for i in range(levels)]
    total_w = sum(raw_w)
    weights = [w / total_w for w in raw_w]
    delta_b = math.log(size_ratio) / _LN2_SQ

    # Water-filling: active prefix 0..m-1 has b_i > 0, suffix m..L-1 has b_i = 0
    bits = [0.0] * levels
    for m in range(levels, 0, -1):
        w_sum = sum(weights[:m])
        offset_sum = sum(weights[i] * (m - 1 - i) * delta_b for i in range(m))
        b_m = (avg_bits_per_key - offset_sum) / w_sum
        if b_m >= 0.0 or m == 1:
            b_m = max(0.0, b_m)
            for i in range(m):
                bits[i] = b_m + (m - 1 - i) * delta_b
            for i in range(m, levels):
                bits[i] = 0.0
            break

    fprs = [1.0 if b <= 0.0 else math.exp(-b * _LN2_SQ) for b in bits]
    w_avg = sum(w * b for w, b in zip(weights, bits))
    return {
        "bits_per_level": [round(b, 8) for b in bits],
        "fpr_per_level": fprs,
        "neg_read_amp": sum(fprs),
        "weighted_avg_bits": round(w_avg, 8),
    }


def solve_lsm_vs_btree_rum_cost(params: dict[str, Any]) -> dict[str, Any]:
    num_entries = _check_int(params.get("num_entries", 10_000_000), "num_entries", lo=1, hi=MAX_ENTRIES_RUM)
    page_bytes = _check_int(params.get("page_bytes", 4096), "page_bytes", lo=64, hi=1024 * 1024)
    pointer_bytes = _check_int(params.get("pointer_bytes", 8), "pointer_bytes", lo=1, hi=64)

    if "entry_bytes" in params and params["entry_bytes"] is not None:
        entry_bytes = _check_int(params["entry_bytes"], "entry_bytes", lo=2, hi=page_bytes)
        key_bytes = _check_int(
            params.get("key_bytes", min(16, max(1, entry_bytes // 4))),
            "key_bytes",
            lo=1,
            hi=entry_bytes,
        )
        value_bytes = entry_bytes - key_bytes
    else:
        key_bytes = _check_int(params.get("key_bytes", 16), "key_bytes", lo=1, hi=page_bytes // 2)
        value_bytes = _check_int(params.get("value_bytes", 112), "value_bytes", lo=0, hi=page_bytes)
        entry_bytes = key_bytes + value_bytes

    if entry_bytes > page_bytes:
        raise OracleValidationError(f"entry_bytes ({entry_bytes}) cannot exceed page_bytes ({page_bytes})")

    btree_fill = _check_float(
        params.get("btree_fill_factor", _LN2),
        "btree_fill_factor",
        lo=0.1,
        hi=1.0,
    )
    pinned_levels = _check_int(params.get("btree_pinned_upper_levels", 0), "btree_pinned_upper_levels", lo=0, hi=20)
    size_ratio = _check_float(params.get("size_ratio", 10.0), "size_ratio", lo=2.0, hi=1024.0)
    memtable_bytes = _check_int(
        params.get("memtable_bytes", 4 * 1024 * 1024),
        "memtable_bytes",
        lo=page_bytes,
        hi=1024 * 1024 * 1024 * 1024,
    )
    bloom_b = _check_float(params.get("bloom_bits_per_key", 10.0), "bloom_bits_per_key", lo=0.0, hi=MAX_BLOOM_BITS)
    hit_ratio = _check_float(params.get("point_lookup_hit_ratio", 0.5), "point_lookup_hit_ratio", lo=0.0, hi=1.0)
    range_entries = _check_int(params.get("range_scan_entries", 100), "range_scan_entries", lo=1, hi=10**9)

    raw_workload = params.get("workload", {"point_reads": 0.5, "range_reads": 0.1, "writes": 0.4})
    if not isinstance(raw_workload, dict):
        raise OracleValidationError("'workload' must be a dict of weights")
    w_pt = _check_float(raw_workload.get("point_reads", 0.5), "workload.point_reads", lo=0.0)
    w_rg = _check_float(raw_workload.get("range_reads", 0.1), "workload.range_reads", lo=0.0)
    w_wr = _check_float(raw_workload.get("writes", 0.4), "workload.writes", lo=0.0)
    w_sum = w_pt + w_rg + w_wr
    if w_sum <= 0.0:
        raise OracleValidationError("'workload' weights must sum to > 0")
    w_pt, w_rg, w_wr = w_pt / w_sum, w_rg / w_sum, w_wr / w_sum

    dataset_bytes = float(num_entries) * float(entry_bytes)
    raw_pages = math.ceil(dataset_bytes / page_bytes)

    # -----------------------------------------------------------------------
    # 1. B+Tree Exact Analytical Model
    # -----------------------------------------------------------------------
    max_fanout = (page_bytes + key_bytes) // (key_bytes + pointer_bytes)
    if max_fanout < 2:
        raise OracleValidationError(
            f"B+Tree internal fanout < 2 for page_bytes={page_bytes}, key_bytes={key_bytes}, pointer_bytes={pointer_bytes}"
        )
    eff_fanout = max(2.0, btree_fill * float(max_fanout))

    leaf_capacity = max(1, page_bytes // entry_bytes)
    eff_leaf_entries = max(1.0, btree_fill * float(leaf_capacity))
    leaf_pages = max(1, math.ceil(num_entries / eff_leaf_entries))

    if leaf_pages == 1:
        btree_height = 1
        internal_pages = 0
    else:
        btree_height = 1 + math.ceil(math.log(leaf_pages, eff_fanout))
        internal_pages = 0
        cur_lvl = leaf_pages
        for _ in range(btree_height - 1):
            cur_lvl = max(1, math.ceil(cur_lvl / eff_fanout))
            internal_pages += cur_lvl

    total_btree_pages = leaf_pages + internal_pages
    btree_total_bytes = float(total_btree_pages) * float(page_bytes)
    btree_space_amp = btree_total_bytes / dataset_bytes

    # B+Tree random insert page-split write overhead
    leaf_split_prob = 2.0 / max(2.0, float(leaf_capacity))
    int_split_prob = 2.0 / max(2.0, float(max_fanout))
    cascade_extra = 0.0
    if btree_height >= 2:
        # Leaf split writes +1 sibling leaf +1 parent page (+2 pages); cascading internal splits add +2 * p_int^k
        cascade_extra = 2.0
        p_pow = int_split_prob
        for _ in range(btree_height - 2):
            cascade_extra += 2.0 * p_pow
            p_pow *= int_split_prob
    expected_pages_written_per_insert = 1.0 + leaf_split_prob * cascade_extra
    btree_write_amp = expected_pages_written_per_insert * (float(page_bytes) / float(entry_bytes))
    btree_write_amp_with_wal = btree_write_amp + 1.0

    # B+Tree read amplification (page I/Os)
    btree_point_io = float(max(1, btree_height - pinned_levels))
    btree_range_io = btree_point_io + max(0.0, math.ceil(range_entries / eff_leaf_entries) - 1.0)

    # -----------------------------------------------------------------------
    # 2. Bloom Filter Exact FPR & LSM Levels L
    # -----------------------------------------------------------------------
    bloom_fpr = 1.0 if bloom_b == 0.0 else math.exp(-bloom_b * _LN2_SQ)
    bloom_k_cont = bloom_b * _LN2
    bloom_k_int = 0 if bloom_b == 0.0 else max(1, round(bloom_k_cont))
    bloom_fpr_int_k = 1.0 if bloom_b == 0.0 else (1.0 - math.exp(-bloom_k_int / bloom_b)) ** bloom_k_int
    bloom_space_overhead = bloom_b / (8.0 * float(entry_bytes))

    if "levels" in params and params["levels"] is not None:
        levels = _check_int(params["levels"], "levels", lo=1, hi=MAX_LSM_LEVELS)
    else:
        # Exact geometric capacity: sum_{i=1..L} M0 * T^i >= D
        rhs = (dataset_bytes * (size_ratio - 1.0)) / (float(memtable_bytes) * size_ratio) + 1.0
        levels = max(1, math.ceil(math.log(max(1.0, rhs), size_ratio)))
        levels = min(levels, MAX_LSM_LEVELS)

    # -----------------------------------------------------------------------
    # 3. Leveled LSM-Tree (1 sorted run per level)
    # -----------------------------------------------------------------------
    leveled_write_amp = size_ratio * float(levels)
    leveled_write_amp_amortized = 0.5 * (size_ratio + 1.0) * float(levels)
    leveled_space_amp = 1.0 + (1.0 - size_ratio ** (-(levels - 1))) / (size_ratio - 1.0) + bloom_space_overhead
    leveled_neg_read_amp = float(levels) * bloom_fpr
    leveled_pos_read_amp = 1.0 + float(levels - 1) * bloom_fpr
    leveled_point_read_amp = hit_ratio * leveled_pos_read_amp + (1.0 - hit_ratio) * leveled_neg_read_amp
    leveled_range_io = float(levels) + math.ceil((float(range_entries) * float(entry_bytes)) / float(page_bytes))

    monkey = _monkey_optimal_bloom_allocation(levels, size_ratio, bloom_b)
    monkey_speedup = leveled_neg_read_amp / max(1e-18, monkey["neg_read_amp"]) if bloom_b > 0 else 1.0

    # -----------------------------------------------------------------------
    # 4. Size-Tiered LSM-Tree (T-1 resting sorted runs per level)
    # -----------------------------------------------------------------------
    tiered_runs_per_level = size_ratio - 1.0
    tiered_total_runs = float(levels) * tiered_runs_per_level
    tiered_write_amp = float(levels)
    tiered_space_amp = size_ratio + bloom_space_overhead
    tiered_space_amp_avg = 0.5 * (size_ratio + 1.0) + bloom_space_overhead
    tiered_neg_read_amp = tiered_total_runs * bloom_fpr
    tiered_pos_read_amp = 1.0 + max(0.0, tiered_total_runs - 1.0) * bloom_fpr
    tiered_point_read_amp = hit_ratio * tiered_pos_read_amp + (1.0 - hit_ratio) * tiered_neg_read_amp
    tiered_range_io = tiered_total_runs + math.ceil((float(range_entries) * float(entry_bytes)) / float(page_bytes))

    # -----------------------------------------------------------------------
    # 5. Workload-Weighted Cost Comparison & RUM Tradeoff Verification
    # -----------------------------------------------------------------------
    # Normalize writes to page-I/O equivalent: WA * (entry_bytes / page_bytes) = I/O pages per logical entry write!
    entry_to_page = float(entry_bytes) / float(page_bytes)
    btree_write_io_per_op = btree_write_amp * entry_to_page  # equals expected_pages_written_per_insert
    leveled_write_io_per_op = leveled_write_amp * entry_to_page
    tiered_write_io_per_op = tiered_write_amp * entry_to_page

    scores = {
        "btree": w_pt * btree_point_io + w_rg * btree_range_io + w_wr * btree_write_io_per_op,
        "leveled_lsm": w_pt * leveled_point_read_amp + w_rg * leveled_range_io + w_wr * leveled_write_io_per_op,
        "tiered_lsm": w_pt * tiered_point_read_amp + w_rg * tiered_range_io + w_wr * tiered_write_io_per_op,
    }
    recommended_engine = min(scores.keys(), key=lambda k: (round(scores[k], 9), k))

    rum_summary = {
        "btree": {
            "R_point_io": round(btree_point_io, 6),
            "R_range_io": round(btree_range_io, 6),
            "W_byte_amp": round(btree_write_amp, 6),
            "W_page_io_per_write": round(btree_write_io_per_op, 6),
            "S_space_amp": round(btree_space_amp, 6),
        },
        "leveled_lsm": {
            "R_point_io": round(leveled_point_read_amp, 6),
            "R_neg_io": round(leveled_neg_read_amp, 6),
            "R_pos_io": round(leveled_pos_read_amp, 6),
            "R_range_io": round(leveled_range_io, 6),
            "W_byte_amp": round(leveled_write_amp, 6),
            "W_byte_amp_amortized": round(leveled_write_amp_amortized, 6),
            "W_page_io_per_write": round(leveled_write_io_per_op, 6),
            "S_space_amp": round(leveled_space_amp, 6),
        },
        "tiered_lsm": {
            "R_point_io": round(tiered_point_read_amp, 6),
            "R_neg_io": round(tiered_neg_read_amp, 6),
            "R_pos_io": round(tiered_pos_read_amp, 6),
            "R_range_io": round(tiered_range_io, 6),
            "W_byte_amp": round(tiered_write_amp, 6),
            "W_page_io_per_write": round(tiered_write_io_per_op, 6),
            "S_space_amp": round(tiered_space_amp, 6),
            "S_space_amp_avg": round(tiered_space_amp_avg, 6),
        },
    }

    return {
        "ok": True,
        "mode": "lsm_vs_btree_rum_cost",
        "dataset": {
            "num_entries": num_entries,
            "key_bytes": key_bytes,
            "value_bytes": value_bytes,
            "entry_bytes": entry_bytes,
            "page_bytes": page_bytes,
            "raw_dataset_bytes": dataset_bytes,
            "raw_pages": raw_pages,
        },
        "bloom_filter": {
            "bits_per_key": bloom_b,
            "theoretical_fpr": bloom_fpr,
            "optimal_hash_functions_continuous": round(bloom_k_cont, 6),
            "optimal_hash_functions_int": bloom_k_int,
            "exact_int_k_fpr": bloom_fpr_int_k,
            "space_overhead_ratio": bloom_space_overhead,
        },
        "btree": {
            "fill_factor": round(btree_fill, 6),
            "max_internal_fanout": max_fanout,
            "effective_internal_fanout": round(eff_fanout, 6),
            "leaf_entry_capacity": leaf_capacity,
            "effective_leaf_entries": round(eff_leaf_entries, 6),
            "leaf_pages": leaf_pages,
            "internal_pages": internal_pages,
            "total_pages": total_btree_pages,
            "height": btree_height,
            "pinned_upper_levels": pinned_levels,
            "leaf_split_probability": round(leaf_split_prob, 8),
            "internal_split_probability": round(int_split_prob, 8),
            "expected_pages_written_per_random_insert": round(expected_pages_written_per_insert, 6),
            "read_amplification_point_io": round(btree_point_io, 6),
            "read_amplification_range_io": round(btree_range_io, 6),
            "write_amplification": round(btree_write_amp, 6),
            "write_amplification_with_wal": round(btree_write_amp_with_wal, 6),
            "space_amplification": round(btree_space_amp, 6),
        },
        "leveled_lsm": {
            "size_ratio_T": size_ratio,
            "memtable_bytes": memtable_bytes,
            "levels_L": levels,
            "total_runs": levels,
            "read_amplification_neg_io": leveled_neg_read_amp,
            "read_amplification_pos_io": leveled_pos_read_amp,
            "read_amplification_point_io": leveled_point_read_amp,
            "read_amplification_range_io": round(leveled_range_io, 6),
            "write_amplification": round(leveled_write_amp, 6),
            "write_amplification_amortized": round(leveled_write_amp_amortized, 6),
            "space_amplification": round(leveled_space_amp, 6),
            "monkey_optimal_bloom": {
                **monkey,
                "neg_read_speedup_vs_uniform": round(monkey_speedup, 6),
            },
        },
        "tiered_lsm": {
            "size_ratio_T": size_ratio,
            "memtable_bytes": memtable_bytes,
            "levels_L": levels,
            "runs_per_level": tiered_runs_per_level,
            "total_runs": tiered_total_runs,
            "read_amplification_neg_io": tiered_neg_read_amp,
            "read_amplification_pos_io": tiered_pos_read_amp,
            "read_amplification_point_io": tiered_point_read_amp,
            "read_amplification_range_io": round(tiered_range_io, 6),
            "write_amplification": round(tiered_write_amp, 6),
            "space_amplification": round(tiered_space_amp, 6),
            "space_amplification_avg": round(tiered_space_amp_avg, 6),
        },
        "rum_comparison": rum_summary,
        "tradeoff_checks": {
            "leveled_vs_tiered_write_amp_ratio": round(leveled_write_amp / max(1e-12, tiered_write_amp), 6),
            "tiered_vs_leveled_neg_read_ratio": round(
                tiered_neg_read_amp / max(1e-18, leveled_neg_read_amp), 6
            ) if leveled_neg_read_amp > 0 else 1.0,
            "leveled_beats_tiered_on_space": leveled_space_amp <= tiered_space_amp + 1e-12,
            "leveled_beats_tiered_on_read": leveled_neg_read_amp <= tiered_neg_read_amp + 1e-12,
            "tiered_beats_leveled_on_write": tiered_write_amp <= leveled_write_amp + 1e-12,
            "tiered_beats_btree_on_random_write": tiered_write_amp < btree_write_amp,
            "monkey_le_uniform_neg_read": monkey["neg_read_amp"] <= leveled_neg_read_amp + 1e-12,
        },
        "workload_evaluation": {
            "normalized_weights": {"point_reads": round(w_pt, 6), "range_reads": round(w_rg, 6), "writes": round(w_wr, 6)},
            "weighted_io_cost_per_op": {k: round(v, 6) for k, v in scores.items()},
            "recommended_engine": recommended_engine,
        },
    }


# ===========================================================================
# MODE 5: Pure-Stdlib Safe SQL Subset & Relational Algebra Verifier
# ===========================================================================
_SQL_FORBIDDEN_KW = frozenset({
    "DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "CREATE", "TRUNCATE",
    "ATTACH", "DETACH", "PRAGMA", "GRANT", "REVOKE", "REPLACE", "MERGE",
    "VACUUM", "CALL", "EXEC", "EXECUTE",
})

_SQL_KEYWORDS = frozenset({
    "SELECT", "DISTINCT", "ALL", "FROM", "WHERE", "JOIN", "INNER", "LEFT",
    "RIGHT", "FULL", "OUTER", "CROSS", "ON", "USING", "AS", "GROUP", "BY",
    "HAVING", "ORDER", "ASC", "DESC", "NULLS", "FIRST", "LAST", "LIMIT",
    "OFFSET", "AND", "OR", "NOT", "IS", "NULL", "TRUE", "FALSE", "IN",
    "BETWEEN", "LIKE", "CASE", "WHEN", "THEN", "ELSE", "END", "UNION",
    "INTERSECT", "EXCEPT",
})

_SQL_AGGREGATES = frozenset({"COUNT", "SUM", "AVG", "MIN", "MAX"})
_SQL_SCALARS = frozenset({"COALESCE", "NULLIF", "ABS", "ROUND", "LOWER", "UPPER", "LENGTH", "CONCAT"})


@dataclass
class _SqlLexeme:
    kind: str  # KW, IDENT, NUM, STR, OP, PUNCT, EOF
    val: str
    pos: int


def _tokenize_sql(sql: str) -> list[_SqlLexeme]:
    if not isinstance(sql, str) or not sql.strip():
        raise OracleValidationError("SQL query must be a non-empty string")
    if len(sql) > MAX_SQL_LEN:
        raise OracleValidationError(f"SQL length {len(sql)} exceeds MAX_SQL_LEN={MAX_SQL_LEN}")

    out: list[_SqlLexeme] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch.isspace():
            i += 1
            continue
        # Line comment --
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            nl = sql.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        # Block comment /* ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            if end == -1:
                raise OracleValidationError(f"Unterminated SQL block comment at offset {i}")
            i = end + 2
            continue
        # String literal '...'
        if ch == "'":
            start = i
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        buf.append("'")
                        i += 2
                    else:
                        i += 1
                        closed = True
                        break
                else:
                    buf.append(sql[i])
                    i += 1
            if not closed:
                raise OracleValidationError(f"Unterminated SQL string literal at offset {start}")
            out.append(_SqlLexeme("STR", "".join(buf), start))
        # Quoted identifier "..." or `...`
        elif ch in ('"', "`"):
            quote = ch
            start = i
            i += 1
            buf = []
            closed = False
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        buf.append(quote)
                        i += 2
                    else:
                        i += 1
                        closed = True
                        break
                else:
                    buf.append(sql[i])
                    i += 1
            if not closed or not buf:
                raise OracleValidationError(f"Invalid quoted identifier at offset {start}")
            out.append(_SqlLexeme("IDENT", "".join(buf), start))
        # Number literal
        elif ch.isdigit() or (ch == "." and i + 1 < n and sql[i + 1].isdigit()):
            start = i
            has_dot = False
            while i < n and (sql[i].isdigit() or (sql[i] == "." and not has_dot)):
                if sql[i] == ".":
                    has_dot = True
                i += 1
            out.append(_SqlLexeme("NUM", sql[start:i], start))
        # Identifier or keyword
        elif ch.isalpha() or ch == "_":
            start = i
            while i < n and (sql[i].isalnum() or sql[i] == "_"):
                i += 1
            word = sql[start:i]
            up = word.upper()
            if up in _SQL_FORBIDDEN_KW:
                raise OracleValidationError(
                    f"Disallowed SQL statement/keyword {up!r} at offset {start} (read-only SELECT subset only)"
                )
            if up in _SQL_KEYWORDS:
                out.append(_SqlLexeme("KW", up, start))
            else:
                out.append(_SqlLexeme("IDENT", word, start))
        # Multi-character operators
        elif sql[i : i + 2] in ("<=", ">=", "<>", "!=", "||"):
            out.append(_SqlLexeme("OP", sql[i : i + 2], i))
            i += 2
        elif ch in ("=", "<", ">", "+", "-", "*", "/", "%"):
            out.append(_SqlLexeme("OP", ch, i))
            i += 1
        elif ch in ("(", ")", ",", ".", ";"):
            out.append(_SqlLexeme("PUNCT", ch, i))
            i += 1
        else:
            raise OracleValidationError(f"Unexpected SQL character {ch!r} at offset {i}")

        if len(out) > MAX_SQL_ITEMS:
            raise OracleValidationError(f"SQL lexeme count exceeds MAX_SQL_ITEMS={MAX_SQL_ITEMS}")

    # Allow at most one trailing semicolon, disallow multi-statement injection
    if out and out[-1].kind == "PUNCT" and out[-1].val == ";":
        out.pop()
    for lx in out:
        if lx.kind == "PUNCT" and lx.val == ";":
            raise OracleValidationError("Multiple SQL statements separated by ';' are forbidden")

    out.append(_SqlLexeme("EOF", "", n))
    return out


class _SqlParser:
    """Safe recursive-descent SQL subset parser producing structured JSON-clean AST dicts."""

    def __init__(self, lexemes: list[_SqlLexeme]) -> None:
        self._lex = lexemes
        self._pos = 0
        self._depth = 0

    def _enter(self) -> None:
        self._depth += 1
        if self._depth > MAX_AST_DEPTH:
            raise OracleValidationError(f"SQL AST nesting depth exceeded MAX_AST_DEPTH={MAX_AST_DEPTH}")

    def _leave(self) -> None:
        self._depth -= 1

    def _peek(self, offset: int = 0) -> _SqlLexeme:
        idx = min(self._pos + offset, len(self._lex) - 1)
        return self._lex[idx]

    def _next(self) -> _SqlLexeme:
        lx = self._lex[self._pos]
        if self._pos < len(self._lex) - 1:
            self._pos += 1
        return lx

    def _match_kw(self, kw: str) -> bool:
        lx = self._peek()
        if lx.kind == "KW" and lx.val == kw:
            self._next()
            return True
        return False

    def _expect_kw(self, kw: str) -> None:
        if not self._match_kw(kw):
            lx = self._peek()
            raise OracleValidationError(f"Expected keyword {kw!r}, got {lx.val or lx.kind!r} at offset {lx.pos}")

    def _match_punct(self, p: str) -> bool:
        lx = self._peek()
        if lx.kind == "PUNCT" and lx.val == p:
            self._next()
            return True
        return False

    def _expect_punct(self, p: str) -> None:
        if not self._match_punct(p):
            lx = self._peek()
            raise OracleValidationError(f"Expected {p!r}, got {lx.val or lx.kind!r} at offset {lx.pos}")

    def _parse_ident(self) -> str:
        lx = self._peek()
        if lx.kind == "IDENT":
            self._next()
            return lx.val
        raise OracleValidationError(f"Expected identifier, got {lx.val or lx.kind!r} at offset {lx.pos}")

    def parse(self) -> dict[str, Any]:
        node = self._parse_query()
        if self._peek().kind != "EOF":
            lx = self._peek()
            raise OracleValidationError(f"Unexpected trailing SQL lexeme {lx.val!r} at offset {lx.pos}")
        return node

    def _parse_query(self) -> dict[str, Any]:
        self._enter()
        try:
            left = self._parse_select_core()
            while self._peek().kind == "KW" and self._peek().val in ("UNION", "INTERSECT", "EXCEPT"):
                op = self._next().val
                is_all = self._match_kw("ALL")
                if not is_all:
                    self._match_kw("DISTINCT")
                right = self._parse_select_core()
                left = {"node": "SetOp", "op": op, "all": is_all, "left": left, "right": right}

            # Optional outer ORDER BY / LIMIT after set op
            order_by = self._parse_order_by() if self._peek().kind == "KW" and self._peek().val == "ORDER" else None
            limit_val, offset_val = self._parse_limit_offset()
            if order_by is not None or limit_val is not None or offset_val is not None:
                if left["node"] == "Select" and left.get("order_by") is None and left.get("limit") is None:
                    left["order_by"] = order_by
                    left["limit"] = limit_val
                    left["offset"] = offset_val
                else:
                    left = {
                        "node": "QueryWrap",
                        "child": left,
                        "order_by": order_by,
                        "limit": limit_val,
                        "offset": offset_val,
                    }
            return left
        finally:
            self._leave()

    def _parse_select_core(self) -> dict[str, Any]:
        self._enter()
        try:
            if self._match_punct("("):
                sub = self._parse_query()
                self._expect_punct(")")
                return sub

            self._expect_kw("SELECT")
            distinct = False
            if self._match_kw("DISTINCT"):
                distinct = True
            else:
                self._match_kw("ALL")

            select_items = self._parse_select_list()
            from_clause = self._parse_from_clause() if self._match_kw("FROM") else None
            where_expr = self._parse_expr() if self._match_kw("WHERE") else None

            group_by: list[dict[str, Any]] | None = None
            if self._match_kw("GROUP"):
                self._expect_kw("BY")
                group_by = [self._parse_expr()]
                while self._match_punct(","):
                    group_by.append(self._parse_expr())

            having_expr = self._parse_expr() if self._match_kw("HAVING") else None

            return {
                "node": "Select",
                "distinct": distinct,
                "items": select_items,
                "from": from_clause,
                "where": where_expr,
                "group_by": group_by,
                "having": having_expr,
                "order_by": None,
                "limit": None,
                "offset": None,
            }
        finally:
            self._leave()

    def _parse_select_list(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        while True:
            if self._peek().kind == "OP" and self._peek().val == "*":
                self._next()
                items.append({"kind": "star", "table": None})
            elif (
                self._peek().kind == "IDENT"
                and self._peek(1).kind == "PUNCT"
                and self._peek(1).val == "."
                and self._peek(2).kind == "OP"
                and self._peek(2).val == "*"
            ):
                tname = self._next().val
                self._next()
                self._next()
                items.append({"kind": "star", "table": tname})
            else:
                expr = self._parse_expr()
                alias: str | None = None
                if self._match_kw("AS"):
                    alias = self._parse_ident()
                elif self._peek().kind == "IDENT":
                    alias = self._next().val
                items.append({"kind": "expr", "expr": expr, "alias": alias})
            if not self._match_punct(","):
                break
        return items

    def _parse_from_clause(self) -> dict[str, Any]:
        left = self._parse_table_factor()
        while True:
            if self._match_punct(","):
                right = self._parse_table_factor()
                left = {"node": "Join", "join_type": "CROSS", "left": left, "right": right, "on": None, "using": None}
                continue

            jtype: str | None = None
            lx = self._peek()
            if lx.kind == "KW" and lx.val == "JOIN":
                self._next()
                jtype = "INNER"
            elif lx.kind == "KW" and lx.val == "INNER":
                self._next()
                self._expect_kw("JOIN")
                jtype = "INNER"
            elif lx.kind == "KW" and lx.val == "LEFT":
                self._next()
                self._match_kw("OUTER")
                self._expect_kw("JOIN")
                jtype = "LEFT"
            elif lx.kind == "KW" and lx.val == "RIGHT":
                self._next()
                self._match_kw("OUTER")
                self._expect_kw("JOIN")
                jtype = "RIGHT"
            elif lx.kind == "KW" and lx.val == "FULL":
                self._next()
                self._match_kw("OUTER")
                self._expect_kw("JOIN")
                jtype = "FULL"
            elif lx.kind == "KW" and lx.val == "CROSS":
                self._next()
                self._expect_kw("JOIN")
                jtype = "CROSS"

            if jtype is None:
                break

            right = self._parse_table_factor()
            on_expr: dict[str, Any] | None = None
            using_cols: list[str] | None = None
            if jtype != "CROSS":
                if self._match_kw("ON"):
                    on_expr = self._parse_expr()
                elif self._match_kw("USING"):
                    self._expect_punct("(")
                    using_cols = [self._parse_ident()]
                    while self._match_punct(","):
                        using_cols.append(self._parse_ident())
                    self._expect_punct(")")
                else:
                    raise OracleValidationError(f"{jtype} JOIN requires an ON or USING clause")
            left = {
                "node": "Join",
                "join_type": jtype,
                "left": left,
                "right": right,
                "on": on_expr,
                "using": using_cols,
            }
        return left

    def _parse_table_factor(self) -> dict[str, Any]:
        if self._match_punct("("):
            if self._peek().kind == "KW" and self._peek().val == "SELECT":
                subq = self._parse_query()
                self._expect_punct(")")
                alias: str | None = None
                if self._match_kw("AS"):
                    alias = self._parse_ident()
                elif self._peek().kind == "IDENT":
                    alias = self._next().val
                return {"node": "SubqueryScan", "query": subq, "alias": alias}
            inner = self._parse_from_clause()
            self._expect_punct(")")
            return inner

        tname = self._parse_ident()
        alias = None
        if self._match_kw("AS"):
            alias = self._parse_ident()
        elif self._peek().kind == "IDENT":
            alias = self._next().val
        return {"node": "TableScan", "table": tname, "alias": alias or tname}

    def _parse_order_by(self) -> list[dict[str, Any]]:
        self._expect_kw("ORDER")
        self._expect_kw("BY")
        specs: list[dict[str, Any]] = []
        while True:
            expr = self._parse_expr()
            direction = "ASC"
            if self._match_kw("ASC"):
                direction = "ASC"
            elif self._match_kw("DESC"):
                direction = "DESC"
            nulls: str | None = None
            if self._match_kw("NULLS"):
                if self._match_kw("FIRST"):
                    nulls = "FIRST"
                elif self._match_kw("LAST"):
                    nulls = "LAST"
                else:
                    raise OracleValidationError("Expected FIRST or LAST after NULLS")
            specs.append({"expr": expr, "direction": direction, "nulls": nulls})
            if not self._match_punct(","):
                break
        return specs

    def _parse_limit_offset(self) -> tuple[int | None, int | None]:
        limit_val: int | None = None
        offset_val: int | None = None
        if self._match_kw("LIMIT"):
            lx = self._next()
            if lx.kind != "NUM" or "." in lx.val:
                raise OracleValidationError(f"LIMIT requires a non-negative integer, got {lx.val!r}")
            limit_val = int(lx.val)
            if self._match_kw("OFFSET"):
                lx2 = self._next()
                if lx2.kind != "NUM" or "." in lx2.val:
                    raise OracleValidationError(f"OFFSET requires a non-negative integer, got {lx2.val!r}")
                offset_val = int(lx2.val)
        elif self._match_kw("OFFSET"):
            lx2 = self._next()
            if lx2.kind != "NUM" or "." in lx2.val:
                raise OracleValidationError(f"OFFSET requires a non-negative integer, got {lx2.val!r}")
            offset_val = int(lx2.val)
        return limit_val, offset_val

    def _parse_expr(self) -> dict[str, Any]:
        return self._parse_or()

    def _parse_or(self) -> dict[str, Any]:
        self._enter()
        try:
            left = self._parse_and()
            while self._match_kw("OR"):
                right = self._parse_and()
                left = {"node": "BinOp", "op": "OR", "left": left, "right": right}
            return left
        finally:
            self._leave()

    def _parse_and(self) -> dict[str, Any]:
        left = self._parse_not()
        while self._match_kw("AND"):
            right = self._parse_not()
            left = {"node": "BinOp", "op": "AND", "left": left, "right": right}
        return left

    def _parse_not(self) -> dict[str, Any]:
        if self._match_kw("NOT"):
            return {"node": "UnaryOp", "op": "NOT", "operand": self._parse_not()}
        return self._parse_comparison()

    def _parse_comparison(self) -> dict[str, Any]:
        left = self._parse_add()

        # IS [NOT] NULL | IS [NOT] DISTINCT FROM
        if self._match_kw("IS"):
            neg = self._match_kw("NOT")
            if self._match_kw("NULL"):
                return {"node": "IsNull", "expr": left, "negated": neg}
            if self._match_kw("DISTINCT"):
                self._expect_kw("FROM")
                right = self._parse_add()
                return {"node": "IsDistinctFrom", "left": left, "right": right, "negated": neg}
            if self._match_kw("TRUE"):
                return {"node": "IsBool", "expr": left, "target": True, "negated": neg}
            if self._match_kw("FALSE"):
                return {"node": "IsBool", "expr": left, "target": False, "negated": neg}
            raise OracleValidationError("Expected NULL, TRUE, FALSE, or DISTINCT FROM after IS")

        # [NOT] IN / [NOT] BETWEEN / [NOT] LIKE
        neg_pred = False
        if self._peek().kind == "KW" and self._peek().val == "NOT":
            nxt = self._peek(1)
            if nxt.kind == "KW" and nxt.val in ("IN", "BETWEEN", "LIKE"):
                self._next()
                neg_pred = True

        if self._match_kw("IN"):
            self._expect_punct("(")
            if self._peek().kind == "KW" and self._peek().val == "SELECT":
                subq = self._parse_query()
                self._expect_punct(")")
                return {"node": "InSubquery", "expr": left, "query": subq, "negated": neg_pred}
            vals: list[dict[str, Any]] = [self._parse_expr()]
            while self._match_punct(","):
                vals.append(self._parse_expr())
            self._expect_punct(")")
            return {"node": "InList", "expr": left, "values": vals, "negated": neg_pred}

        if self._match_kw("BETWEEN"):
            low = self._parse_add()
            self._expect_kw("AND")
            high = self._parse_add()
            return {"node": "Between", "expr": left, "low": low, "high": high, "negated": neg_pred}

        if self._match_kw("LIKE"):
            pat = self._parse_add()
            return {"node": "Like", "expr": left, "pattern": pat, "negated": neg_pred}

        if self._peek().kind == "OP" and self._peek().val in ("=", "!=", "<>", "<", "<=", ">", ">="):
            op = self._next().val
            if op == "<>":
                op = "!="
            right = self._parse_add()
            return {"node": "BinOp", "op": op, "left": left, "right": right}

        return left

    def _parse_add(self) -> dict[str, Any]:
        left = self._parse_mul()
        while self._peek().kind == "OP" and self._peek().val in ("+", "-", "||"):
            op = self._next().val
            right = self._parse_mul()
            left = {"node": "BinOp", "op": op, "left": left, "right": right}
        return left

    def _parse_mul(self) -> dict[str, Any]:
        left = self._parse_unary()
        while self._peek().kind == "OP" and self._peek().val in ("*", "/", "%"):
            op = self._next().val
            right = self._parse_unary()
            left = {"node": "BinOp", "op": op, "left": left, "right": right}
        return left

    def _parse_unary(self) -> dict[str, Any]:
        if self._peek().kind == "OP" and self._peek().val in ("+", "-"):
            op = self._next().val
            return {"node": "UnaryOp", "op": op, "operand": self._parse_unary()}
        return self._parse_primary()

    def _parse_primary(self) -> dict[str, Any]:
        lx = self._peek()
        if lx.kind == "NUM":
            self._next()
            val: Any = float(lx.val) if "." in lx.val else int(lx.val)
            return {"node": "Literal", "value": val}
        if lx.kind == "STR":
            self._next()
            return {"node": "Literal", "value": lx.val}
        if lx.kind == "KW" and lx.val == "NULL":
            self._next()
            return {"node": "Literal", "value": None}
        if lx.kind == "KW" and lx.val == "TRUE":
            self._next()
            return {"node": "Literal", "value": True}
        if lx.kind == "KW" and lx.val == "FALSE":
            self._next()
            return {"node": "Literal", "value": False}

        if lx.kind == "KW" and lx.val == "CASE":
            return self._parse_case()

        if self._match_punct("("):
            if self._peek().kind == "KW" and self._peek().val == "SELECT":
                subq = self._parse_query()
                self._expect_punct(")")
                return {"node": "ScalarSubquery", "query": subq}
            inner = self._parse_expr()
            self._expect_punct(")")
            return inner

        if lx.kind == "IDENT":
            name = self._next().val
            # Function or aggregate call
            if self._match_punct("("):
                up = name.upper()
                if up in _SQL_AGGREGATES:
                    if up == "COUNT" and self._peek().kind == "OP" and self._peek().val == "*":
                        self._next()
                        self._expect_punct(")")
                        return {"node": "Aggregate", "func": "COUNT", "distinct": False, "arg": None, "star": True}
                    is_dist = self._match_kw("DISTINCT")
                    if not is_dist:
                        self._match_kw("ALL")
                    arg_expr = self._parse_expr()
                    self._expect_punct(")")
                    return {"node": "Aggregate", "func": up, "distinct": is_dist, "arg": arg_expr, "star": False}
                if up in _SQL_SCALARS:
                    args: list[dict[str, Any]] = []
                    if not self._match_punct(")"):
                        args.append(self._parse_expr())
                        while self._match_punct(","):
                            args.append(self._parse_expr())
                        self._expect_punct(")")
                    return {"node": "FuncCall", "func": up, "args": args}
                raise OracleValidationError(f"Unsupported SQL function {name!r}")

            if self._match_punct("."):
                col = self._parse_ident()
                return {"node": "ColRef", "table": name, "column": col}
            return {"node": "ColRef", "table": None, "column": name}

        raise OracleValidationError(f"Unexpected SQL lexeme {lx.val or lx.kind!r} at offset {lx.pos}")

    def _parse_case(self) -> dict[str, Any]:
        self._expect_kw("CASE")
        base_expr: dict[str, Any] | None = None
        if not (self._peek().kind == "KW" and self._peek().val == "WHEN"):
            base_expr = self._parse_expr()
        branches: list[dict[str, Any]] = []
        while self._match_kw("WHEN"):
            w = self._parse_expr()
            self._expect_kw("THEN")
            t = self._parse_expr()
            branches.append({"when": w, "then": t})
        if not branches:
            raise OracleValidationError("CASE expression requires at least one WHEN ... THEN branch")
        else_expr = self._parse_expr() if self._match_kw("ELSE") else None
        self._expect_kw("END")
        return {"node": "Case", "base": base_expr, "branches": branches, "else": else_expr}


# ---------------------------------------------------------------------------
# Safe Relational Algebra Planner & SQL 3-Valued Logic Evaluator
# ---------------------------------------------------------------------------
def _expr_contains_aggregate(expr: dict[str, Any] | None) -> bool:
    if expr is None:
        return False
    kind = expr.get("node")
    if kind == "Aggregate":
        return True
    if kind in ("Literal", "ColRef", "ScalarSubquery", "InSubquery"):
        return False
    if kind == "BinOp" or kind == "IsDistinctFrom":
        return _expr_contains_aggregate(expr["left"]) or _expr_contains_aggregate(expr["right"])
    if kind == "UnaryOp":
        return _expr_contains_aggregate(expr["operand"])
    if kind in ("IsNull", "IsBool"):
        return _expr_contains_aggregate(expr["expr"])
    if kind == "InList":
        return _expr_contains_aggregate(expr["expr"]) or any(_expr_contains_aggregate(v) for v in expr["values"])
    if kind == "Between":
        return (
            _expr_contains_aggregate(expr["expr"])
            or _expr_contains_aggregate(expr["low"])
            or _expr_contains_aggregate(expr["high"])
        )
    if kind == "Like":
        return _expr_contains_aggregate(expr["expr"]) or _expr_contains_aggregate(expr["pattern"])
    if kind == "FuncCall":
        return any(_expr_contains_aggregate(a) for a in expr["args"])
    if kind == "Case":
        return (
            _expr_contains_aggregate(expr.get("base"))
            or any(_expr_contains_aggregate(b["when"]) or _expr_contains_aggregate(b["then"]) for b in expr["branches"])
            or _expr_contains_aggregate(expr.get("else"))
        )
    return False


def _expr_to_str(expr: dict[str, Any]) -> str:
    k = expr["node"]
    if k == "Literal":
        v = expr["value"]
        if v is None:
            return "NULL"
        if isinstance(v, bool):
            return "TRUE" if v else "FALSE"
        if isinstance(v, str):
            return f"'{v}'"
        return str(v)
    if k == "ColRef":
        return f"{expr['table']}.{expr['column']}" if expr["table"] else expr["column"]
    if k == "BinOp":
        return f"({_expr_to_str(expr['left'])} {expr['op']} {_expr_to_str(expr['right'])})"
    if k == "UnaryOp":
        return f"({expr['op']} {_expr_to_str(expr['operand'])})"
    if k == "IsNull":
        return f"({_expr_to_str(expr['expr'])} IS {'NOT ' if expr['negated'] else ''}NULL)"
    if k == "IsDistinctFrom":
        return f"({_expr_to_str(expr['left'])} IS {'NOT ' if expr['negated'] else ''}DISTINCT FROM {_expr_to_str(expr['right'])})"
    if k == "IsBool":
        return f"({_expr_to_str(expr['expr'])} IS {'NOT ' if expr['negated'] else ''}{'TRUE' if expr['target'] else 'FALSE'})"
    if k == "InList":
        vs = ", ".join(_expr_to_str(v) for v in expr["values"])
        return f"({_expr_to_str(expr['expr'])} {'NOT ' if expr['negated'] else ''}IN ({vs}))"
    if k == "InSubquery":
        return f"({_expr_to_str(expr['expr'])} {'NOT ' if expr['negated'] else ''}IN (SUBQUERY))"
    if k == "Between":
        return f"({_expr_to_str(expr['expr'])} {'NOT ' if expr['negated'] else ''}BETWEEN {_expr_to_str(expr['low'])} AND {_expr_to_str(expr['high'])})"
    if k == "Like":
        return f"({_expr_to_str(expr['expr'])} {'NOT ' if expr['negated'] else ''}LIKE {_expr_to_str(expr['pattern'])})"
    if k == "Aggregate":
        if expr["star"]:
            return "COUNT(*)"
        d = "DISTINCT " if expr["distinct"] else ""
        return f"{expr['func']}({d}{_expr_to_str(expr['arg'])})"
    if k == "FuncCall":
        return f"{expr['func']}({', '.join(_expr_to_str(a) for a in expr['args'])})"
    if k == "Case":
        return "CASE(...)END"
    if k == "ScalarSubquery":
        return "(SUBQUERY)"
    return k


def _default_expr_alias(expr: dict[str, Any], idx: int) -> str:
    if expr["node"] == "ColRef":
        return str(expr["column"])
    if expr["node"] == "Aggregate":
        if expr["star"]:
            return "count_star"
        return f"{expr['func'].lower()}_{_default_expr_alias(expr['arg'], idx)}"
    return f"col_{idx + 1}"


def _build_ra_plan(ast_node: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Translate SQL AST into explicit Relational Algebra tree & algebraic string notation."""
    kind = ast_node["node"]
    if kind == "TableScan":
        alias = ast_node["alias"]
        tname = ast_node["table"]
        label = f"{tname}" if alias == tname else f"ρ[{alias}]({tname})"
        return {"op": "Scan", "table": tname, "alias": alias}, label
    if kind == "SubqueryScan":
        sub_p, sub_s = _build_ra_plan(ast_node["query"])
        alias = ast_node.get("alias") or "sub"
        return {"op": "Subquery", "alias": alias, "input": sub_p}, f"ρ[{alias}]({sub_s})"
    if kind == "Join":
        lp, ls = _build_ra_plan(ast_node["left"])
        rp, rs = _build_ra_plan(ast_node["right"])
        jt = ast_node["join_type"]
        sym = {"INNER": "⋈", "LEFT": "⟕", "RIGHT": "⟖", "FULL": "⟗", "CROSS": "×"}[jt]
        cond = _expr_to_str(ast_node["on"]) if ast_node.get("on") else (
            f"USING({','.join(ast_node['using'])})" if ast_node.get("using") else ""
        )
        cond_tag = f"[{cond}]" if cond else ""
        return (
            {"op": f"{jt.title()}Join", "condition": cond or None, "left": lp, "right": rp},
            f"({ls} {sym}{cond_tag} {rs})",
        )
    if kind == "SetOp":
        lp, ls = _build_ra_plan(ast_node["left"])
        rp, rs = _build_ra_plan(ast_node["right"])
        sym = {"UNION": "∪", "INTERSECT": "∩", "EXCEPT": "−"}[ast_node["op"]]
        tag = f"{ast_node['op']}{'_ALL' if ast_node['all'] else ''}"
        return {"op": tag, "left": lp, "right": rp}, f"({ls} {sym} {rs})"
    if kind == "QueryWrap":
        p, s = _build_ra_plan(ast_node["child"])
        if ast_node.get("order_by"):
            ob = ", ".join(f"{_expr_to_str(o['expr'])} {o['direction']}" for o in ast_node["order_by"])
            p = {"op": "Sort", "keys": ob, "input": p}
            s = f"τ[{ob}]({s})"
        if ast_node.get("limit") is not None or ast_node.get("offset") is not None:
            p = {"op": "Limit", "limit": ast_node.get("limit"), "offset": ast_node.get("offset"), "input": p}
            s = f"λ[{ast_node.get('limit')},{ast_node.get('offset') or 0}]({s})"
        return p, s

    # Select node
    if ast_node.get("from") is not None:
        plan, s = _build_ra_plan(ast_node["from"])
    else:
        plan, s = {"op": "Dual"}, "∅_1"

    if ast_node.get("where") is not None:
        w = _expr_to_str(ast_node["where"])
        plan = {"op": "Selection", "predicate": w, "input": plan}
        s = f"σ[{w}]({s})"

    has_agg = bool(ast_node.get("group_by")) or any(
        it["kind"] == "expr" and _expr_contains_aggregate(it["expr"]) for it in ast_node["items"]
    ) or _expr_contains_aggregate(ast_node.get("having"))

    if has_agg:
        gb_keys = [_expr_to_str(g) for g in (ast_node.get("group_by") or [])]
        plan = {"op": "Aggregate", "group_by": gb_keys, "input": plan}
        s = f"γ[{', '.join(gb_keys)}]({s})"

    if ast_node.get("having") is not None:
        h = _expr_to_str(ast_node["having"])
        plan = {"op": "Having", "predicate": h, "input": plan}
        s = f"σ_having[{h}]({s})"

    proj_labels: list[str] = []
    for it in ast_node["items"]:
        if it["kind"] == "star":
            proj_labels.append(f"{it['table']}.*" if it["table"] else "*")
        else:
            lbl = _expr_to_str(it["expr"])
            if it.get("alias"):
                lbl = f"{lbl} AS {it['alias']}"
            proj_labels.append(lbl)
    plan = {"op": "Projection", "columns": proj_labels, "input": plan}
    s = f"π[{', '.join(proj_labels)}]({s})"

    if ast_node.get("distinct"):
        plan = {"op": "Distinct", "input": plan}
        s = f"δ({s})"

    if ast_node.get("order_by"):
        ob = ", ".join(f"{_expr_to_str(o['expr'])} {o['direction']}" for o in ast_node["order_by"])
        plan = {"op": "Sort", "keys": ob, "input": plan}
        s = f"τ[{ob}]({s})"

    if ast_node.get("limit") is not None or ast_node.get("offset") is not None:
        plan = {"op": "Limit", "limit": ast_node.get("limit"), "offset": ast_node.get("offset"), "input": plan}
        s = f"λ[{ast_node.get('limit')},{ast_node.get('offset') or 0}]({s})"

    return plan, s


def _sql_like_match(text: str, pattern: str) -> bool:
    """Linear-space O(|text|*|pattern|) deterministic DP matcher for SQL LIKE (% and _). Zero regex ReDoS!"""
    n, m = len(text), len(pattern)
    dp = [False] * (m + 1)
    dp[0] = True
    for j in range(1, m + 1):
        if pattern[j - 1] == "%":
            dp[j] = dp[j - 1]
    for i in range(1, n + 1):
        new_dp = [False] * (m + 1)
        ch = text[i - 1]
        for j in range(1, m + 1):
            pc = pattern[j - 1]
            if pc == "%":
                new_dp[j] = new_dp[j - 1] or dp[j]
            elif pc == "_" or pc == ch:
                new_dp[j] = dp[j - 1]
        dp = new_dp
    return dp[m]


def _canonical_sql_val(v: Any) -> tuple[int, Any]:
    """Canonical hashable key preserving SQL equality (NULL==NULL for grouping/set ops; int==float; bool distinct)."""
    if v is None:
        return (0, None)
    if isinstance(v, bool):
        return (1, v)
    if isinstance(v, (int, float)):
        fv = float(v)
        if not math.isfinite(fv):
            raise OracleValidationError("Non-finite numeric value in SQL relation")
        # Normalize -0.0 and near-integer floats
        if fv == 0.0:
            return (2, 0.0)
        return (2, round(fv, 9))
    if isinstance(v, str):
        return (3, v)
    raise OracleValidationError(f"Unsupported SQL value type {type(v).__name__}")


def _sql_values_equal(a: Any, b: Any) -> bool | None:
    """SQL 3VL equality: returns None if either operand is NULL."""
    if a is None or b is None:
        return None
    if isinstance(a, bool) or isinstance(b, bool):
        if isinstance(a, bool) and isinstance(b, bool):
            return a == b
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9
    return type(a) is type(b) and a == b


def _sql_values_compare(a: Any, b: Any) -> int | None:
    """SQL 3VL ordering compare: returns -1, 0, +1, or None if either is NULL."""
    if a is None or b is None:
        return None
    if isinstance(a, bool) and isinstance(b, bool):
        return 0 if a == b else (-1 if not a else 1)
    if not isinstance(a, bool) and not isinstance(b, bool) and isinstance(a, (int, float)) and isinstance(b, (int, float)):
        diff = float(a) - float(b)
        if abs(diff) <= 1e-9:
            return 0
        return -1 if diff < 0 else 1
    if isinstance(a, str) and isinstance(b, str):
        return 0 if a == b else (-1 if a < b else 1)
    raise OracleValidationError(f"Cannot compare incompatible SQL types {type(a).__name__} and {type(b).__name__}")


def _sql_not(v: Any) -> bool | None:
    if v is None:
        return None
    return not bool(v)


def _sql_and(a: Any, b: Any) -> bool | None:
    ab = None if a is None else bool(a)
    bb = None if b is None else bool(b)
    if ab is False or bb is False:
        return False
    if ab is True and bb is True:
        return True
    return None


def _sql_or(a: Any, b: Any) -> bool | None:
    ab = None if a is None else bool(a)
    bb = None if b is None else bool(b)
    if ab is True or bb is True:
        return True
    if ab is False and bb is False:
        return False
    return None


@dataclass
class _RelationData:
    schema: list[tuple[str | None, str]]  # (table_alias_lower_or_None, col_name)
    rows: list[list[Any]]


class _SqlEvaluator:
    """Pure-Python in-memory relational algebra & SQL 3VL interpreter (zero sqlite3, zero eval)."""

    def __init__(self, tables: dict[str, _RelationData]) -> None:
        self._tables = tables

    def eval_query(self, node: dict[str, Any]) -> _RelationData:
        kind = node["node"]
        if kind == "Select":
            return self._eval_select(node)
        if kind == "SetOp":
            return self._eval_set_op(node)
        if kind == "QueryWrap":
            rel = self.eval_query(node["child"])
            if node.get("order_by"):
                rel = self._apply_order_by(rel, node["order_by"], output_aliases=[c for _, c in rel.schema])
            rel = self._apply_limit_offset(rel, node.get("limit"), node.get("offset"))
            return rel
        raise OracleValidationError(f"Unknown SQL query node {kind!r}")

    def _eval_set_op(self, node: dict[str, Any]) -> _RelationData:
        left = self.eval_query(node["left"])
        right = self.eval_query(node["right"])
        if len(left.schema) != len(right.schema):
            raise OracleValidationError(
                f"{node['op']} column count mismatch: left has {len(left.schema)}, right has {len(right.schema)}"
            )
        op = node["op"]
        is_all = node["all"]

        def _rkey(row: list[Any]) -> tuple[tuple[int, Any], ...]:
            return tuple(_canonical_sql_val(v) for v in row)

        if op == "UNION":
            combined = left.rows + right.rows
            if len(combined) > MAX_INTERMEDIATE_ROWS:
                raise OracleValidationError("Intermediate row cap exceeded during UNION")
            if is_all:
                return _RelationData(schema=left.schema, rows=combined)
            seen: set[tuple[tuple[int, Any], ...]] = set()
            out_rows: list[list[Any]] = []
            for r in combined:
                rk = _rkey(r)
                if rk not in seen:
                    seen.add(rk)
                    out_rows.append(r)
            return _RelationData(schema=left.schema, rows=out_rows)

        if op == "INTERSECT":
            rc = Counter(_rkey(r) for r in right.rows)
            out_rows = []
            seen = set()
            for r in left.rows:
                rk = _rkey(r)
                if rc[rk] > 0:
                    if is_all:
                        rc[rk] -= 1
                        out_rows.append(r)
                    elif rk not in seen:
                        seen.add(rk)
                        out_rows.append(r)
            return _RelationData(schema=left.schema, rows=out_rows)

        if op == "EXCEPT":
            rc = Counter(_rkey(r) for r in right.rows)
            out_rows = []
            seen = set()
            for r in left.rows:
                rk = _rkey(r)
                if is_all:
                    if rc[rk] > 0:
                        rc[rk] -= 1
                    else:
                        out_rows.append(r)
                else:
                    if rc[rk] == 0 and rk not in seen:
                        seen.add(rk)
                        out_rows.append(r)
            return _RelationData(schema=left.schema, rows=out_rows)

        raise OracleValidationError(f"Unsupported set op {op!r}")

    def _eval_from(self, node: dict[str, Any]) -> _RelationData:
        kind = node["node"]
        if kind == "TableScan":
            tkey = node["table"].lower()
            if tkey not in self._tables:
                raise OracleValidationError(f"Unknown table {node['table']!r}")
            base = self._tables[tkey]
            alias = (node["alias"] or node["table"]).lower()
            schema = [(alias, col) for _, col in base.schema]
            return _RelationData(schema=schema, rows=[list(r) for r in base.rows])

        if kind == "SubqueryScan":
            sub = self.eval_query(node["query"])
            alias = node["alias"].lower() if node.get("alias") else None
            schema = [(alias, col) for _, col in sub.schema]
            return _RelationData(schema=schema, rows=sub.rows)

        if kind == "Join":
            left = self._eval_from(node["left"])
            right = self._eval_from(node["right"])
            jtype = node["join_type"]

            # Handle USING (c1, c2)
            using_cols: list[str] | None = node.get("using")
            if using_cols is not None:
                l_idx_map: list[int] = []
                r_idx_map: list[int] = []
                r_drop: set[int] = set()
                for uc in using_cols:
                    ul = uc.lower()
                    lm = [i for i, (_, c) in enumerate(left.schema) if c.lower() == ul]
                    rm = [i for i, (_, c) in enumerate(right.schema) if c.lower() == ul]
                    if len(lm) != 1 or len(rm) != 1:
                        raise OracleValidationError(f"JOIN USING column {uc!r} must match uniquely in both sides")
                    l_idx_map.append(lm[0])
                    r_idx_map.append(rm[0])
                    r_drop.add(rm[0])

                merged_schema = list(left.schema) + [s for j, s in enumerate(right.schema) if j not in r_drop]
                # Coalesced USING columns become unqualified-accessible
                for li in l_idx_map:
                    merged_schema[li] = (None, merged_schema[li][1])

                out_rows: list[list[Any]] = []
                right_matched = [False] * len(right.rows)
                l_nulls = [None] * len(left.schema)
                r_keep = [j for j in range(len(right.schema)) if j not in r_drop]
                r_nulls_kept = [None] * len(r_keep)

                for lr in left.rows:
                    matched_l = False
                    for r_i, rr in enumerate(right.rows):
                        ok = True
                        for li, ri in zip(l_idx_map, r_idx_map):
                            if _sql_values_equal(lr[li], rr[ri]) is not True:
                                ok = False
                                break
                        if ok:
                            matched_l = True
                            right_matched[r_i] = True
                            out_rows.append(lr + [rr[j] for j in r_keep])
                            if len(out_rows) > MAX_INTERMEDIATE_ROWS:
                                raise OracleValidationError("Join intermediate row cap exceeded")
                    if not matched_l and jtype in ("LEFT", "FULL"):
                        out_rows.append(lr + list(r_nulls_kept))

                if jtype in ("RIGHT", "FULL"):
                    for r_i, rr in enumerate(right.rows):
                        if not right_matched[r_i]:
                            row_l = list(l_nulls)
                            for li, ri in zip(l_idx_map, r_idx_map):
                                row_l[li] = rr[ri]
                            out_rows.append(row_l + [rr[j] for j in r_keep])
                            if len(out_rows) > MAX_INTERMEDIATE_ROWS:
                                raise OracleValidationError("Join intermediate row cap exceeded")
                return _RelationData(schema=merged_schema, rows=out_rows)

            comb_schema = left.schema + right.schema
            on_expr = node.get("on")
            l_nulls = [None] * len(left.schema)
            r_nulls = [None] * len(right.schema)
            out_rows = []

            if jtype == "CROSS":
                if len(left.rows) * len(right.rows) > MAX_INTERMEDIATE_ROWS:
                    raise OracleValidationError("CROSS JOIN intermediate row cap exceeded")
                for lr in left.rows:
                    for rr in right.rows:
                        out_rows.append(lr + rr)
                return _RelationData(schema=comb_schema, rows=out_rows)

            right_matched = [False] * len(right.rows)
            for lr in left.rows:
                matched_l = False
                for r_i, rr in enumerate(right.rows):
                    comb_row = lr + rr
                    cond_val = self._eval_row_expr(on_expr, comb_schema, comb_row) if on_expr is not None else True
                    if cond_val is True:
                        matched_l = True
                        right_matched[r_i] = True
                        out_rows.append(comb_row)
                        if len(out_rows) > MAX_INTERMEDIATE_ROWS:
                            raise OracleValidationError("Join intermediate row cap exceeded")
                if not matched_l and jtype in ("LEFT", "FULL"):
                    out_rows.append(lr + r_nulls)
                    if len(out_rows) > MAX_INTERMEDIATE_ROWS:
                        raise OracleValidationError("Join intermediate row cap exceeded")

            if jtype in ("RIGHT", "FULL"):
                for r_i, rr in enumerate(right.rows):
                    if not right_matched[r_i]:
                        out_rows.append(l_nulls + rr)
                        if len(out_rows) > MAX_INTERMEDIATE_ROWS:
                            raise OracleValidationError("Join intermediate row cap exceeded")

            return _RelationData(schema=comb_schema, rows=out_rows)

        raise OracleValidationError(f"Unknown FROM node {kind!r}")

    def _resolve_col(self, schema: list[tuple[str | None, str]], table: str | None, col: str) -> int:
        c_low = col.lower()
        if table is not None:
            t_low = table.lower()
            matches = [i for i, (ta, cn) in enumerate(schema) if ta == t_low and cn.lower() == c_low]
            if not matches:
                raise OracleValidationError(f"Unknown column '{table}.{col}'")
            if len(matches) > 1:
                raise OracleValidationError(f"Ambiguous column '{table}.{col}'")
            return matches[0]
        matches = [i for i, (_, cn) in enumerate(schema) if cn.lower() == c_low]
        if not matches:
            raise OracleValidationError(f"Unknown column '{col}'")
        if len(matches) > 1:
            raise OracleValidationError(f"Ambiguous unqualified column '{col}'; qualify with table alias")
        return matches[0]

    def _eval_scalar_func(self, func: str, vals: list[Any]) -> Any:
        if func == "COALESCE":
            for v in vals:
                if v is not None:
                    return v
            return None
        if func == "NULLIF":
            if len(vals) != 2:
                raise OracleValidationError("NULLIF requires exactly 2 arguments")
            return None if _sql_values_equal(vals[0], vals[1]) is True else vals[0]
        if func == "ABS":
            if len(vals) != 1:
                raise OracleValidationError("ABS requires 1 argument")
            if vals[0] is None:
                return None
            if isinstance(vals[0], bool) or not isinstance(vals[0], (int, float)):
                raise OracleValidationError("ABS requires numeric argument")
            return abs(vals[0])
        if func == "ROUND":
            if len(vals) not in (1, 2):
                raise OracleValidationError("ROUND requires 1 or 2 arguments")
            if vals[0] is None:
                return None
            if isinstance(vals[0], bool) or not isinstance(vals[0], (int, float)):
                raise OracleValidationError("ROUND requires numeric argument")
            digits = 0 if len(vals) == 1 else int(vals[1] or 0)
            return round(float(vals[0]), digits)
        if func == "LOWER":
            if len(vals) != 1:
                raise OracleValidationError("LOWER requires 1 argument")
            return None if vals[0] is None else str(vals[0]).lower()
        if func == "UPPER":
            if len(vals) != 1:
                raise OracleValidationError("UPPER requires 1 argument")
            return None if vals[0] is None else str(vals[0]).upper()
        if func == "LENGTH":
            if len(vals) != 1:
                raise OracleValidationError("LENGTH requires 1 argument")
            return None if vals[0] is None else len(str(vals[0]))
        if func == "CONCAT":
            return "".join("" if v is None else str(v) for v in vals)
        raise OracleValidationError(f"Unsupported scalar function {func!r}")

    def _eval_row_expr(
        self,
        expr: dict[str, Any],
        schema: list[tuple[str | None, str]],
        row: list[Any],
        *,
        group_rows: list[list[Any]] | None = None,
        alias_map: dict[str, Any] | None = None,
    ) -> Any:
        kind = expr["node"]
        if kind == "Literal":
            return expr["value"]
        if kind == "ColRef":
            if expr["table"] is None and alias_map is not None and expr["column"].lower() in alias_map:
                return alias_map[expr["column"].lower()]
            idx = self._resolve_col(schema, expr["table"], expr["column"])
            return row[idx]
        if kind == "Aggregate":
            if group_rows is None:
                raise OracleValidationError("Aggregate function used outside grouped/aggregate context")
            return self._eval_aggregate(expr, schema, group_rows)
        if kind == "UnaryOp":
            op = expr["op"]
            v = self._eval_row_expr(expr["operand"], schema, row, group_rows=group_rows, alias_map=alias_map)
            if op == "NOT":
                return _sql_not(v)
            if v is None:
                return None
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise OracleValidationError(f"Unary {op} requires numeric operand")
            return -v if op == "-" else +v
        if kind == "BinOp":
            op = expr["op"]
            if op == "AND":
                lv = self._eval_row_expr(expr["left"], schema, row, group_rows=group_rows, alias_map=alias_map)
                if lv is False:
                    return False
                rv = self._eval_row_expr(expr["right"], schema, row, group_rows=group_rows, alias_map=alias_map)
                return _sql_and(lv, rv)
            if op == "OR":
                lv = self._eval_row_expr(expr["left"], schema, row, group_rows=group_rows, alias_map=alias_map)
                if lv is True:
                    return True
                rv = self._eval_row_expr(expr["right"], schema, row, group_rows=group_rows, alias_map=alias_map)
                return _sql_or(lv, rv)

            lv = self._eval_row_expr(expr["left"], schema, row, group_rows=group_rows, alias_map=alias_map)
            rv = self._eval_row_expr(expr["right"], schema, row, group_rows=group_rows, alias_map=alias_map)

            if op == "=":
                return _sql_values_equal(lv, rv)
            if op == "!=":
                eq = _sql_values_equal(lv, rv)
                return None if eq is None else not eq
            if op in ("<", "<=", ">", ">="):
                cmp_res = _sql_values_compare(lv, rv)
                if cmp_res is None:
                    return None
                if op == "<":
                    return cmp_res < 0
                if op == "<=":
                    return cmp_res <= 0
                if op == ">":
                    return cmp_res > 0
                return cmp_res >= 0
            if op == "||":
                if lv is None or rv is None:
                    return None
                return str(lv) + str(rv)
            if op in ("+", "-", "*", "/", "%"):
                if lv is None or rv is None:
                    return None
                if isinstance(lv, bool) or isinstance(rv, bool) or not isinstance(lv, (int, float)) or not isinstance(rv, (int, float)):
                    raise OracleValidationError(f"Arithmetic operator {op!r} requires numeric operands")
                if op == "+":
                    res = lv + rv
                elif op == "-":
                    res = lv - rv
                elif op == "*":
                    res = lv * rv
                elif op == "/":
                    if rv == 0:
                        raise OracleValidationError("SQL division by zero")
                    res = float(lv) / float(rv)
                else:
                    if rv == 0:
                        raise OracleValidationError("SQL modulo by zero")
                    res = lv % rv
                if isinstance(res, float) and not math.isfinite(res):
                    raise OracleValidationError("Non-finite SQL arithmetic result")
                return res
            raise OracleValidationError(f"Unknown binary operator {op!r}")

        if kind == "IsNull":
            v = self._eval_row_expr(expr["expr"], schema, row, group_rows=group_rows, alias_map=alias_map)
            return (v is not None) if expr["negated"] else (v is None)

        if kind == "IsDistinctFrom":
            lv = self._eval_row_expr(expr["left"], schema, row, group_rows=group_rows, alias_map=alias_map)
            rv = self._eval_row_expr(expr["right"], schema, row, group_rows=group_rows, alias_map=alias_map)
            if lv is None and rv is None:
                distinct = False
            elif lv is None or rv is None:
                distinct = True
            else:
                distinct = not bool(_sql_values_equal(lv, rv))
            return (not distinct) if expr["negated"] else distinct

        if kind == "IsBool":
            v = self._eval_row_expr(expr["expr"], schema, row, group_rows=group_rows, alias_map=alias_map)
            matched = (v is expr["target"])
            return (not matched) if expr["negated"] else matched

        if kind == "InList":
            lv = self._eval_row_expr(expr["expr"], schema, row, group_rows=group_rows, alias_map=alias_map)
            has_null = False
            found_true = False
            for ve in expr["values"]:
                rv = self._eval_row_expr(ve, schema, row, group_rows=group_rows, alias_map=alias_map)
                eq = _sql_values_equal(lv, rv)
                if eq is True:
                    found_true = True
                    break
                if eq is None:
                    has_null = True
            if found_true:
                res_in: bool | None = True
            elif has_null or lv is None:
                res_in = None
            else:
                res_in = False
            return _sql_not(res_in) if expr["negated"] else res_in

        if kind == "InSubquery":
            lv = self._eval_row_expr(expr["expr"], schema, row, group_rows=group_rows, alias_map=alias_map)
            sub_rel = self.eval_query(expr["query"])
            if len(sub_rel.schema) != 1:
                raise OracleValidationError("IN (SELECT ...) subquery must return exactly 1 column")
            has_null = False
            found_true = False
            for sr in sub_rel.rows:
                eq = _sql_values_equal(lv, sr[0])
                if eq is True:
                    found_true = True
                    break
                if eq is None:
                    has_null = True
            if found_true:
                res_sub: bool | None = True
            elif has_null:
                res_sub = None
            elif len(sub_rel.rows) == 0:
                res_sub = False
            elif lv is None:
                res_sub = None
            else:
                res_sub = False
            return _sql_not(res_sub) if expr["negated"] else res_sub

        if kind == "ScalarSubquery":
            sub_rel = self.eval_query(expr["query"])
            if len(sub_rel.schema) != 1:
                raise OracleValidationError("Scalar subquery must return exactly 1 column")
            if len(sub_rel.rows) == 0:
                return None
            if len(sub_rel.rows) > 1:
                raise OracleValidationError(f"Scalar subquery returned {len(sub_rel.rows)} rows (expected <= 1)")
            return sub_rel.rows[0][0]

        if kind == "Between":
            xv = self._eval_row_expr(expr["expr"], schema, row, group_rows=group_rows, alias_map=alias_map)
            lo = self._eval_row_expr(expr["low"], schema, row, group_rows=group_rows, alias_map=alias_map)
            hi = self._eval_row_expr(expr["high"], schema, row, group_rows=group_rows, alias_map=alias_map)
            c1 = _sql_values_compare(xv, lo)
            c2 = _sql_values_compare(xv, hi)
            ge_lo = None if c1 is None else (c1 >= 0)
            le_hi = None if c2 is None else (c2 <= 0)
            res_bt = _sql_and(ge_lo, le_hi)
            return _sql_not(res_bt) if expr["negated"] else res_bt

        if kind == "Like":
            xv = self._eval_row_expr(expr["expr"], schema, row, group_rows=group_rows, alias_map=alias_map)
            pv = self._eval_row_expr(expr["pattern"], schema, row, group_rows=group_rows, alias_map=alias_map)
            if xv is None or pv is None:
                return None
            matched = _sql_like_match(str(xv), str(pv))
            return (not matched) if expr["negated"] else matched

        if kind == "FuncCall":
            vals = [
                self._eval_row_expr(a, schema, row, group_rows=group_rows, alias_map=alias_map)
                for a in expr["args"]
            ]
            return self._eval_scalar_func(expr["func"], vals)

        if kind == "Case":
            base_expr = expr.get("base")
            base_val = (
                self._eval_row_expr(base_expr, schema, row, group_rows=group_rows, alias_map=alias_map)
                if base_expr is not None
                else None
            )
            for br in expr["branches"]:
                wv = self._eval_row_expr(br["when"], schema, row, group_rows=group_rows, alias_map=alias_map)
                cond = (_sql_values_equal(base_val, wv) is True) if base_expr is not None else (wv is True)
                if cond:
                    return self._eval_row_expr(br["then"], schema, row, group_rows=group_rows, alias_map=alias_map)
            if expr.get("else") is not None:
                return self._eval_row_expr(expr["else"], schema, row, group_rows=group_rows, alias_map=alias_map)
            return None

        raise OracleValidationError(f"Unknown expression node {kind!r}")

    def _eval_aggregate(
        self, expr: dict[str, Any], schema: list[tuple[str | None, str]], group_rows: list[list[Any]]
    ) -> Any:
        func = expr["func"]
        if expr["star"]:
            return len(group_rows)
        vals = [self._eval_row_expr(expr["arg"], schema, r) for r in group_rows]
        non_null = [v for v in vals if v is not None]
        if expr["distinct"]:
            seen: set[tuple[int, Any]] = set()
            dedup: list[Any] = []
            for v in non_null:
                ck = _canonical_sql_val(v)
                if ck not in seen:
                    seen.add(ck)
                    dedup.append(v)
            non_null = dedup

        if func == "COUNT":
            return len(non_null)
        if not non_null:
            return None
        if func == "SUM":
            total: float = 0.0
            all_int = True
            for v in non_null:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise OracleValidationError(f"SUM requires numeric values, got {type(v).__name__}")
                if isinstance(v, float):
                    all_int = False
                total += float(v)
            return int(total) if all_int and total.is_integer() else total
        if func == "AVG":
            total_f = 0.0
            for v in non_null:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise OracleValidationError(f"AVG requires numeric values, got {type(v).__name__}")
                total_f += float(v)
            return total_f / float(len(non_null))
        if func == "MIN":
            best = non_null[0]
            for v in non_null[1:]:
                if _sql_values_compare(v, best) == -1:
                    best = v
            return best
        if func == "MAX":
            best = non_null[0]
            for v in non_null[1:]:
                if _sql_values_compare(v, best) == 1:
                    best = v
            return best
        raise OracleValidationError(f"Unknown aggregate {func!r}")

    def _apply_order_by(
        self,
        rel: _RelationData,
        order_specs: list[dict[str, Any]],
        *,
        output_aliases: list[str],
        source_schema: list[tuple[str | None, str]] | None = None,
        source_rows: list[list[Any]] | None = None,
        source_groups: list[list[list[Any]]] | None = None,
    ) -> _RelationData:
        if not rel.rows:
            return rel

        n_rows = len(rel.rows)
        key_cols: list[list[Any]] = []
        for spec in order_specs:
            expr = spec["expr"]
            col_vals: list[Any] = []
            # Support 1-based positional integer in ORDER BY
            if expr["node"] == "Literal" and isinstance(expr["value"], int) and not isinstance(expr["value"], bool):
                pos = expr["value"]
                if pos < 1 or pos > len(rel.schema):
                    raise OracleValidationError(f"ORDER BY column position {pos} out of range 1..{len(rel.schema)}")
                col_vals = [r[pos - 1] for r in rel.rows]
            else:
                for idx in range(n_rows):
                    amap = {output_aliases[j].lower(): rel.rows[idx][j] for j in range(len(output_aliases))}
                    if source_schema is not None and source_rows is not None:
                        grp = source_groups[idx] if source_groups is not None else None
                        val = self._eval_row_expr(expr, source_schema, source_rows[idx], group_rows=grp, alias_map=amap)
                    else:
                        val = self._eval_row_expr(expr, rel.schema, rel.rows[idx], alias_map=amap)
                    col_vals.append(val)
            key_cols.append(col_vals)

        # Stable multi-key sort from least significant to most significant key
        order_indices = list(range(n_rows))
        for k_idx in range(len(order_specs) - 1, -1, -1):
            spec = order_specs[k_idx]
            desc = spec["direction"] == "DESC"
            nulls_first = (spec["nulls"] == "FIRST") if spec["nulls"] is not None else desc

            non_null_idxs = [i for i in order_indices if key_cols[k_idx][i] is not None]
            null_idxs = [i for i in order_indices if key_cols[k_idx][i] is None]

            def _sort_val_key(i: int) -> tuple[int, Any]:
                v = key_cols[k_idx][i]
                if isinstance(v, bool):
                    return (0, int(v))
                if isinstance(v, (int, float)):
                    return (1, float(v))
                return (2, str(v))

            non_null_idxs.sort(key=_sort_val_key, reverse=desc)
            order_indices = (null_idxs + non_null_idxs) if nulls_first else (non_null_idxs + null_idxs)

        return _RelationData(schema=rel.schema, rows=[rel.rows[i] for i in order_indices])

    def _apply_limit_offset(
        self, rel: _RelationData, limit: int | None, offset: int | None
    ) -> _RelationData:
        start = offset or 0
        if limit is None:
            return _RelationData(schema=rel.schema, rows=rel.rows[start:])
        return _RelationData(schema=rel.schema, rows=rel.rows[start : start + limit])

    def _eval_select(self, node: dict[str, Any]) -> _RelationData:
        if node["from"] is not None:
            rel = self._eval_from(node["from"])
        else:
            rel = _RelationData(schema=[], rows=[[]])

        # WHERE
        if node.get("where") is not None:
            w_expr = node["where"]
            if _expr_contains_aggregate(w_expr):
                raise OracleValidationError("Aggregate functions are not allowed in WHERE clause; use HAVING")
            filtered = [r for r in rel.rows if self._eval_row_expr(w_expr, rel.schema, r) is True]
            rel = _RelationData(schema=rel.schema, rows=filtered)

        group_by = node.get("group_by")
        has_agg = bool(group_by) or any(
            it["kind"] == "expr" and _expr_contains_aggregate(it["expr"]) for it in node["items"]
        ) or _expr_contains_aggregate(node.get("having"))

        # GROUP BY & HAVING & Projection
        out_schema: list[tuple[str | None, str]] = []
        out_rows: list[list[Any]] = []
        rep_rows_for_order: list[list[Any]] = []
        groups_for_order: list[list[list[Any]]] | None = None

        if has_agg:
            if any(it["kind"] == "star" for it in node["items"]):
                raise OracleValidationError("SELECT * cannot be combined with GROUP BY / aggregates")

            groups_map: dict[tuple[tuple[int, Any], ...], list[list[Any]]] = {}
            group_order: list[tuple[tuple[int, Any], ...]] = []
            if group_by:
                for r in rel.rows:
                    gk = tuple(_canonical_sql_val(self._eval_row_expr(ge, rel.schema, r)) for ge in group_by)
                    if gk not in groups_map:
                        groups_map[gk] = []
                        group_order.append(gk)
                    groups_map[gk].append(r)
            else:
                # Global aggregation: ALWAYS produces 1 group even if input has 0 rows!
                groups_map[()] = rel.rows
                group_order.append(())

            for idx, it in enumerate(node["items"]):
                alias = it.get("alias") or _default_expr_alias(it["expr"], idx)
                out_schema.append((None, alias))

            groups_for_order = []
            empty_rep = [None] * len(rel.schema)
            for gk in group_order:
                g_rows = groups_map[gk]
                rep = g_rows[0] if g_rows else empty_rep
                if node.get("having") is not None:
                    hv = self._eval_row_expr(node["having"], rel.schema, rep, group_rows=g_rows)
                    if hv is not True:
                        continue
                proj_row = [
                    self._eval_row_expr(it["expr"], rel.schema, rep, group_rows=g_rows)
                    for it in node["items"]
                ]
                out_rows.append(proj_row)
                rep_rows_for_order.append(rep)
                groups_for_order.append(g_rows)
        else:
            if node.get("having") is not None:
                raise OracleValidationError("HAVING clause requires GROUP BY or aggregate expressions")

            # Expand star items
            expanded_items: list[tuple[str, Any, str]] = []  # ("col", idx, col_name) or ("expr", expr, alias)
            for idx, it in enumerate(node["items"]):
                if it["kind"] == "star":
                    if it["table"] is None:
                        for c_idx, (_, cname) in enumerate(rel.schema):
                            expanded_items.append(("col", c_idx, cname))
                    else:
                        tl = it["table"].lower()
                        matched = [(c_idx, cname) for c_idx, (ta, cname) in enumerate(rel.schema) if ta == tl]
                        if not matched:
                            raise OracleValidationError(f"Unknown table alias {it['table']!r} in '{it['table']}.*'")
                        for c_idx, cname in matched:
                            expanded_items.append(("col", c_idx, cname))
                else:
                    alias = it.get("alias") or _default_expr_alias(it["expr"], idx)
                    expanded_items.append(("expr", it["expr"], alias))

            out_schema = [(None, name) for _, _, name in expanded_items]
            for r in rel.rows:
                proj_row = []
                for ekind, payload, _ in expanded_items:
                    if ekind == "col":
                        proj_row.append(r[payload])
                    else:
                        proj_row.append(self._eval_row_expr(payload, rel.schema, r))
                out_rows.append(proj_row)
                rep_rows_for_order.append(r)

        result = _RelationData(schema=out_schema, rows=out_rows)
        output_aliases = [c for _, c in out_schema]

        # DISTINCT (note: if ORDER BY references non-projected cols, apply ORDER BY before DISTINCT when not distinct,
        # else DISTINCT then ORDER BY on projected columns)
        if node.get("distinct"):
            seen: set[tuple[tuple[int, Any], ...]] = set()
            dedup_rows: list[list[Any]] = []
            dedup_reps: list[list[Any]] = []
            dedup_grps: list[list[list[Any]]] | None = [] if groups_for_order is not None else None
            for i, r in enumerate(result.rows):
                rk = tuple(_canonical_sql_val(v) for v in r)
                if rk not in seen:
                    seen.add(rk)
                    dedup_rows.append(r)
                    dedup_reps.append(rep_rows_for_order[i])
                    if dedup_grps is not None and groups_for_order is not None:
                        dedup_grps.append(groups_for_order[i])
            result = _RelationData(schema=out_schema, rows=dedup_rows)
            rep_rows_for_order = dedup_reps
            groups_for_order = dedup_grps

        if node.get("order_by"):
            result = self._apply_order_by(
                result,
                node["order_by"],
                output_aliases=output_aliases,
                source_schema=rel.schema,
                source_rows=rep_rows_for_order,
                source_groups=groups_for_order,
            )

        result = self._apply_limit_offset(result, node.get("limit"), node.get("offset"))
        return result


def _load_json_tables(raw_tables: Any) -> dict[str, _RelationData]:
    if not isinstance(raw_tables, dict):
        raise OracleValidationError("'tables' must be a dict mapping table_name -> list of row dicts or {columns, rows}")
    if len(raw_tables) > MAX_DB_TABLES:
        raise OracleValidationError(f"Too many tables ({len(raw_tables)} > {MAX_DB_TABLES})")

    db: dict[str, _RelationData] = {}
    for tname_raw, tval in raw_tables.items():
        tname = str(tname_raw).strip()
        if not tname:
            raise OracleValidationError("Table name cannot be empty")
        tkey = tname.lower()
        if tkey in db:
            raise OracleValidationError(f"Duplicate table name (case-insensitive): {tname!r}")

        cols: list[str] = []
        rows: list[list[Any]] = []

        if isinstance(tval, dict) and "columns" in tval and "rows" in tval:
            raw_cols = tval["columns"]
            raw_rows = tval["rows"]
            if not isinstance(raw_cols, list) or not all(isinstance(c, str) and c.strip() for c in raw_cols):
                raise OracleValidationError(f"Table {tname!r} 'columns' must be a list of non-empty strings")
            if not isinstance(raw_rows, list):
                raise OracleValidationError(f"Table {tname!r} 'rows' must be a list")
            if len(raw_rows) > MAX_ROWS_PER_TABLE:
                raise OracleValidationError(f"Table {tname!r} exceeds MAX_ROWS_PER_TABLE={MAX_ROWS_PER_TABLE}")
            cols = [c.strip() for c in raw_cols]
            for r_idx, r in enumerate(raw_rows):
                if isinstance(r, list):
                    if len(r) != len(cols):
                        raise OracleValidationError(f"Table {tname!r} row {r_idx} has {len(r)} values, expected {len(cols)}")
                    rows.append(list(r))
                elif isinstance(r, dict):
                    rows.append([r.get(c) for c in cols])
                else:
                    raise OracleValidationError(f"Table {tname!r} row {r_idx} must be a list or dict")
        elif isinstance(tval, list):
            if len(tval) > MAX_ROWS_PER_TABLE:
                raise OracleValidationError(f"Table {tname!r} exceeds MAX_ROWS_PER_TABLE={MAX_ROWS_PER_TABLE}")
            col_seen: set[str] = set()
            for r_idx, r in enumerate(tval):
                if not isinstance(r, dict):
                    raise OracleValidationError(f"Table {tname!r} row {r_idx} must be a dict")
                for k in r.keys():
                    ks = str(k).strip()
                    if ks not in col_seen:
                        col_seen.add(ks)
                        cols.append(ks)
            for r in tval:
                rows.append([r.get(c) for c in cols])
        else:
            raise OracleValidationError(
                f"Table {tname!r} must be a list of row dicts or {{'columns': [...], 'rows': [...]}}"
            )

        schema = [(tkey, c) for c in cols]
        db[tkey] = _RelationData(schema=schema, rows=rows)
    return db


def _run_parsed_sql(sql: str, db: dict[str, _RelationData]) -> dict[str, Any]:
    lexemes = _tokenize_sql(sql)
    ast_node = _SqlParser(lexemes).parse()
    ra_plan, ra_notation = _build_ra_plan(ast_node)
    rel = _SqlEvaluator(db).eval_query(ast_node)
    columns = [c for _, c in rel.schema]
    row_dicts = [{columns[i]: row[i] for i in range(len(columns))} for row in rel.rows]
    return {
        "sql": sql,
        "columns": columns,
        "row_count": len(rel.rows),
        "rows": row_dicts,
        "row_tuples": rel.rows,
        "relational_algebra_plan": ra_plan,
        "relational_algebra_notation": ra_notation,
    }


def _compare_query_results(
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    *,
    semantics: str = "multiset",
    check_order: bool = False,
    ignore_column_names: bool = False,
) -> dict[str, Any]:
    cols_a = res_a["columns"]
    cols_b = res_b["columns"]
    arity_equal = len(cols_a) == len(cols_b)
    columns_exact_equal = cols_a == cols_b
    columns_ci_equal = [c.lower() for c in cols_a] == [c.lower() for c in cols_b]

    keys_a = [tuple(_canonical_sql_val(v) for v in r) for r in res_a["row_tuples"]]
    keys_b = [tuple(_canonical_sql_val(v) for v in r) for r in res_b["row_tuples"]]

    ordered_equal = arity_equal and (keys_a == keys_b)
    cnt_a = Counter(keys_a)
    cnt_b = Counter(keys_b)
    multiset_equal = arity_equal and (cnt_a == cnt_b)
    set_equal = arity_equal and (set(cnt_a.keys()) == set(cnt_b.keys()))

    # Sample raw rows per canonical key for crisp counterexample witnesses
    sample_a: dict[tuple[tuple[int, Any], ...], dict[str, Any]] = {}
    for rk, rd in zip(keys_a, res_a["rows"]):
        sample_a.setdefault(rk, rd)
    sample_b: dict[tuple[tuple[int, Any], ...], dict[str, Any]] = {}
    for rk, rd in zip(keys_b, res_b["rows"]):
        sample_b.setdefault(rk, rd)

    only_in_a: list[dict[str, Any]] = []
    only_in_b: list[dict[str, Any]] = []
    for rk in sorted(set(cnt_a.keys()) | set(cnt_b.keys()), key=lambda x: str(x)):
        ca, cb = cnt_a[rk], cnt_b[rk]
        if ca > cb and len(only_in_a) < MAX_DIFF_WITNESSES:
            only_in_a.append({"row": sample_a[rk], "count_a": ca, "count_b": cb})
        elif cb > ca and len(only_in_b) < MAX_DIFF_WITNESSES:
            only_in_b.append({"row": sample_b[rk], "count_a": ca, "count_b": cb})

    cols_ok = arity_equal if ignore_column_names else columns_ci_equal
    if check_order:
        data_ok = ordered_equal
    elif semantics == "set":
        data_ok = set_equal
    else:
        data_ok = multiset_equal

    equivalent = cols_ok and data_ok
    reasons: list[str] = []
    if not arity_equal:
        reasons.append(f"Column arity differs: A has {len(cols_a)} cols, B has {len(cols_b)} cols")
    elif not ignore_column_names and not columns_ci_equal:
        reasons.append(f"Column names differ: A={cols_a}, B={cols_b}")
    if semantics == "set" and not set_equal:
        reasons.append("Distinct row sets differ")
    elif semantics == "multiset" and not multiset_equal:
        if set_equal:
            reasons.append("Distinct row sets match, but row multiplicities (duplicates) differ")
        else:
            reasons.append("Row multisets differ")
    if check_order and multiset_equal and not ordered_equal:
        reasons.append("Row multisets match, but row ordering differs")

    return {
        "equivalent": equivalent,
        "semantics": semantics,
        "check_order": check_order,
        "ignore_column_names": ignore_column_names,
        "arity_equal": arity_equal,
        "columns_exact_equal": columns_exact_equal,
        "columns_case_insensitive_equal": columns_ci_equal,
        "ordered_equal": ordered_equal,
        "multiset_equal": multiset_equal,
        "set_equal": set_equal,
        "row_count_a": res_a["row_count"],
        "row_count_b": res_b["row_count"],
        "only_in_a": only_in_a,
        "only_in_b": only_in_b,
        "mismatch_reasons": reasons,
    }


def solve_sql_relational_algebra_exec(params: dict[str, Any]) -> dict[str, Any]:
    raw_tables = params.get("tables", {})
    raw_instances = params.get("test_instances")

    q_a = params.get("query_a", params.get("sql_a"))
    q_b = params.get("query_b", params.get("sql_b", params.get("compare_query")))
    q_single = params.get("query", params.get("sql"))

    if q_a is None and q_single is not None and q_b is not None:
        q_a = q_single

    semantics = str(params.get("semantics", "multiset")).strip().lower()
    if semantics not in ("multiset", "set"):
        raise OracleValidationError(f"'semantics' must be 'multiset' or 'set', got {semantics!r}")
    check_order = bool(params.get("check_order", False))
    ignore_col_names = bool(params.get("ignore_column_names", False))

    # Multi-instance equivalence testing mode
    if raw_instances is not None:
        if q_a is None or q_b is None:
            raise OracleValidationError("'test_instances' requires both 'query_a' and 'query_b'")
        if not isinstance(raw_instances, list) or not raw_instances:
            raise OracleValidationError("'test_instances' must be a non-empty list of table dicts")
        if len(raw_instances) > MAX_TEST_INSTANCES:
            raise OracleValidationError(f"Too many test_instances ({len(raw_instances)} > {MAX_TEST_INSTANCES})")
        per_instance: list[dict[str, Any]] = []
        first_counterexample: dict[str, Any] | None = None
        all_equiv = True
        for idx, inst in enumerate(raw_instances):
            db = _load_json_tables(inst)
            ra = _run_parsed_sql(q_a, db)
            rb = _run_parsed_sql(q_b, db)
            cmp_d = _compare_query_results(
                ra, rb, semantics=semantics, check_order=check_order, ignore_column_names=ignore_col_names
            )
            entry = {"instance_index": idx, **cmp_d}
            per_instance.append(entry)
            if not cmp_d["equivalent"]:
                all_equiv = False
                if first_counterexample is None:
                    first_counterexample = {"instance_index": idx, "result_a": ra, "result_b": rb, "comparison": cmp_d}
        return {
            "ok": True,
            "mode": "sql_relational_algebra_exec",
            "operation": "multi_instance_equivalence",
            "all_instances_equivalent": all_equiv,
            "instances_tested": len(raw_instances),
            "per_instance_results": per_instance,
            "first_counterexample": first_counterexample,
        }

    db = _load_json_tables(raw_tables)

    # Two-query equivalence mode
    if q_a is not None and q_b is not None:
        ra = _run_parsed_sql(q_a, db)
        rb = _run_parsed_sql(q_b, db)
        cmp_d = _compare_query_results(
            ra, rb, semantics=semantics, check_order=check_order, ignore_column_names=ignore_col_names
        )
        return {
            "ok": True,
            "mode": "sql_relational_algebra_exec",
            "operation": "equivalence_check",
            "query_a": ra,
            "query_b": rb,
            "comparison": cmp_d,
            "equivalent": cmp_d["equivalent"],
            "multiset_equal": cmp_d["multiset_equal"],
            "set_equal": cmp_d["set_equal"],
            "ordered_equal": cmp_d["ordered_equal"],
        }

    # Single-query execution mode
    q = q_single if q_single is not None else q_a
    if q is None:
        raise OracleValidationError("Provide 'query'/'sql' (single execution) or 'query_a' and 'query_b' (equivalence)")
    res = _run_parsed_sql(q, db)
    return {
        "ok": True,
        "mode": "sql_relational_algebra_exec",
        "operation": "single_query",
        **res,
    }


# ===========================================================================
# Unified Dispatchers & OpenAI Tool-Call Contract
# ===========================================================================
_MODE_DISPATCH = {
    "mvcc_ssi_conflict_graph": solve_mvcc_ssi_conflict_graph,
    "selinger_join_optimizer": solve_selinger_join_optimizer,
    "fd_closure_and_bcnf": solve_fd_closure_and_bcnf,
    "lsm_vs_btree_rum_cost": solve_lsm_vs_btree_rum_cost,
    "sql_relational_algebra_exec": solve_sql_relational_algebra_exec,
}


def tool_database_internals_and_sql_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher returning strictly finite JSON-safe results."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return _fail("Parameter 'mode' must be a non-empty string")
        if not isinstance(params, dict):
            return _fail("Parameter 'params' must be a JSON object/dict", mode=mode.strip())
        m = mode.strip().lower()
        handler = _MODE_DISPATCH.get(m)
        if handler is None:
            valid = ", ".join(sorted(_MODE_DISPATCH.keys()))
            return _fail(f"Unknown database_internals_and_sql_oracle mode {mode!r}; expected one of: {valid}")
        return _finalize_result(handler(params))
    except OracleValidationError as exc:
        return _fail(str(exc), mode=str(mode).strip().lower() if isinstance(mode, str) else None)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}", mode=str(mode).strip().lower() if isinstance(mode, str) else None)


def run_database_internals_and_sql_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON argument payload exceeds {MAX_JSON_ARG_BYTES} bytes")
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to an object")
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return _fail("Arguments must be a dict or JSON string")

        mode = payload.get("mode")
        if not isinstance(mode, str) or not mode.strip():
            return _fail("Missing required string argument 'mode'")

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON params payload exceeds {MAX_JSON_ARG_BYTES} bytes", mode=mode)
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail("'params' must be a JSON object/dict", mode=mode)
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_database_internals_and_sql_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# ===========================================================================
# Canonical Demo & CLI Entrypoint
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run canonical end-to-end verification across all 5 database-systems modes."""
    # 1. Classic Cahill/Fekete Doctor-on-Call SSI Write Skew
    m1 = tool_database_internals_and_sql_oracle(
        "mvcc_ssi_conflict_graph",
        {
            "isolation_level": "snapshot_isolation",
            "events": [
                "T1:R(alice)", "T1:R(bob)",
                "T2:R(alice)", "T2:R(bob)",
                "T1:W(alice)=off", "T2:W(bob)=off",
                "T1:COMMIT", "T2:COMMIT",
            ],
        },
    )

    # 2. Selinger DP beating naive join order by >10x (star/chain with selective dimension & indexes)
    m2 = tool_database_internals_and_sql_oracle(
        "selinger_join_optimizer",
        {
            "tables": [
                {"name": "lineitem", "rows": 1_000_000, "row_bytes": 120, "indexed_columns": ["orderkey"]},
                {"name": "orders", "rows": 500_000, "row_bytes": 100, "indexed_columns": ["custkey"]},
                {"name": "customer", "rows": 50_000, "row_bytes": 100, "filter_selectivity": 0.002, "has_filter_index": True},
                {"name": "nation", "rows": 25, "row_bytes": 64, "filter_selectivity": 0.04},
            ],
            "joins": [
                {"left": "lineitem", "right": "orders", "selectivity": 0.00001, "column_left": "orderkey", "column_right": "orderkey"},
                {"left": "orders", "right": "customer", "selectivity": 0.00002, "column_left": "custkey", "column_right": "custkey"},
                {"left": "customer", "right": "nation", "selectivity": 0.04, "column_left": "nationkey", "column_right": "nationkey"},
            ],
        },
    )

    # 3. Canonical cover, ALL candidate keys & lossless BCNF decomposition (classic AB->C, C->B)
    m3 = tool_database_internals_and_sql_oracle(
        "fd_closure_and_bcnf",
        {
            "attributes": ["A", "B", "C"],
            "fds": ["A, B -> C", "C -> B"],
            "query_closure": ["A", "C"],
        },
    )

    # 4. B+Tree vs Leveled & Tiered LSM-Tree RUM cost model
    m4 = tool_database_internals_and_sql_oracle(
        "lsm_vs_btree_rum_cost",
        {
            "num_entries": 10_000_000,
            "key_bytes": 16,
            "value_bytes": 112,
            "page_bytes": 4096,
            "size_ratio": 10,
            "memtable_bytes": 4 * 1024 * 1024,
            "bloom_bits_per_key": 10.0,
        },
    )

    # 5. Safe SQL relational algebra catching LEFT JOIN vs INNER JOIN bug
    m5 = tool_database_internals_and_sql_oracle(
        "sql_relational_algebra_exec",
        {
            "tables": {
                "users": [
                    {"id": 1, "name": "Alice"},
                    {"id": 2, "name": "Bob"},
                    {"id": 3, "name": "Carol"},
                ],
                "orders": [
                    {"oid": 10, "user_id": 1, "amount": 50},
                    {"oid": 11, "user_id": 1, "amount": 75},
                    {"oid": 12, "user_id": 2, "amount": 20},
                ],
            },
            "query_a": "SELECT u.name, COUNT(o.oid) AS order_cnt FROM users u LEFT JOIN orders o ON u.id = o.user_id GROUP BY u.name",
            "query_b": "SELECT u.name, COUNT(o.oid) AS order_cnt FROM users u INNER JOIN orders o ON u.id = o.user_id GROUP BY u.name",
        },
    )

    checks = {
        "mvcc_write_skew_detected": bool(
            m1.get("ok")
            and m1["anomalies"]["ssi_write_skew"]
            and m1["anomalies"]["G2_item_anti_dependency_cycle"]
            and m1["minimal_cycle_witness"]["length"] == 2
        ),
        "selinger_beats_naive_10x": bool(
            m2.get("ok")
            and m2["cost_reduction_vs_naive"]["left_deep_speedup"] > 10.0
            and m2["invariants"]["bushy_le_left_deep"]
        ),
        "bcnf_lossless_and_3nf_dep_pres": bool(
            m3.get("ok")
            and m3["normal_forms"]["highest_normal_form"] == "3NF"
            and m3["candidate_key_count"] == 2
            and m3["bcnf_decomposition"]["lossless_join_verified"]
            and not m3["bcnf_decomposition"]["dependency_preserving"]
            and m3["synthesis_3nf"]["dependency_preserving"]
        ),
        "rum_tradeoffs_verified": bool(
            m4.get("ok")
            and m4["tradeoff_checks"]["leveled_beats_tiered_on_space"]
            and m4["tradeoff_checks"]["leveled_beats_tiered_on_read"]
            and m4["tradeoff_checks"]["tiered_beats_leveled_on_write"]
            and m4["tradeoff_checks"]["tiered_beats_btree_on_random_write"]
            and m4["tradeoff_checks"]["monkey_le_uniform_neg_read"]
        ),
        "sql_catches_left_vs_inner_bug": bool(
            m5.get("ok")
            and m5["equivalent"] is False
            and m5["comparison"]["row_count_a"] == 3
            and m5["comparison"]["row_count_b"] == 2
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "database_internals_and_sql_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "mvcc_witness": m1.get("minimal_cycle_witness", {}).get("witness_notation"),
                "selinger_speedup": m2.get("cost_reduction_vs_naive", {}).get("left_deep_speedup"),
                "bcnf_nf": m3.get("normal_forms", {}).get("highest_normal_form"),
                "bcnf_keys": m3.get("candidate_keys"),
                "rum_recommended": m4.get("workload_evaluation", {}).get("recommended_engine"),
                "sql_left_vs_inner_equiv": m5.get("equivalent"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="database_internals_and_sql_oracle",
        description="Tool #52: Deterministic Database Internals, MVCC/SSI, Selinger DP, BCNF & Safe SQL Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 5 modes.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle call via mode and JSON params.")
    p_run.add_argument("--mode", required=True, type=str, help="Oracle mode name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of mode parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(OPENAI_DATABASE_INTERNALS_AND_SQL_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #52 Database Internals & SQL Oracle DEMO] "
                f"MVCC={s['mvcc_witness']} | "
                f"Selinger={s['selinger_speedup']:.2f}x | "
                f"NF={s['bcnf_nf']} keys={s['bcnf_keys']} | "
                f"RUM_rec={s['rum_recommended']} | "
                f"SQL_left_vs_inner_eq={s['sql_left_vs_inner_equiv']} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_database_internals_and_sql_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
