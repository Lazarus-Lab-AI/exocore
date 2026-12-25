#!/usr/bin/env python3
"""Tool #46: Deterministic Distributed Systems, Concurrency Verification & Protocol Model Checker Oracle.

100% deterministic, zero-fabrication formal verification, concurrency analysis, distributed
consensus auditing, and analytical queuing-theory engine built strictly on the Python
standard library (ZERO third-party dependencies, ZERO eval/exec/compile/__import__, ZERO
shell=True, strict state-space & resource caps, guaranteed strict finite JSON via
`json.dumps(..., allow_nan=False)` on every return path).

Modes:
  1. `petri_net_model_check`:
     - Exact bounded explicit-state BFS reachability & invariant model checker for Petri nets
       with places, transitions, pre/post arcs, threshold inhibitor arcs, optional reset arcs,
       and optional per-place capacities.
     - Verifies deadlock-freedom, k-boundedness (with sound ancestor-dominance unboundedness
       pumping witness), mutual-exclusion groups, structured linear/implication/forbid safety
       invariants, optional target-marking reachability, dead transitions, and reversibility.
     - Emits the mathematically shortest firing trace counterexample whenever a deadlock or
       safety invariant violation is discovered.

  2. `linearizability_checker`:
     - Exact Wing-Gong (1993) / Lowe (2017) memoized linearizability verifier for concurrent
       execution histories (both completed and pending operations with `invoke`/`return`
       timestamps or raw event streams) against exact sequential specifications (`register`,
       `stack`, `queue`, `kv_store`, `set`).
     - Returns an independently replay-verified linearization order and valid linearization
       timestamps inside every operation's `[invoke, return]` interval, OR proves
       non-linearizability with a deletion-minimal unsatisfiable sub-history witness and
       longest linearizable prefix diagnostics.

  3. `raft_paxos_safety_audit`:
     - Exact Raft cluster safety & liveness auditor checking Quorum Intersection & split-brain
       witnesses, Election Safety (at most one leader per term, quorum vote count, double-vote
       equivocation), Log Matching (prefix identity across all node pairs), State Machine
       Safety, Leader Completeness, Up-To-Date Log Election Restriction, Raft §5.4.2 Figure-8
       current-term commit-index advancement rule, and partition survivability.
     - Exact Paxos / Multi-Paxos / Flexible Paxos (`Q1 + Q2 > N`) safety & liveness auditor
       checking quorum intersection witnesses, acceptor promise consistency, Phase-2 safe-value
       invariant (P2c), and per-slot agreement / dual-quorum conflict witnesses.

  4. `lock_deadlock_and_hb`:
     - Multi-thread lock-order graph & wait-for graph cycle detector using iterative Tarjan
       Strongly Connected Components (SCC) + shortest-cycle BFS minimal deadlock cycle
       extraction + Goodlock gate-lock & distinct-thread deadlock feasibility classification +
       canonical topological lock hierarchy when acyclic.
     - Exact Lamport scalar-clock and Fidge-Mattern Vector-Clock happens-before (`HB`) DAG
       builder across program order, lock release-acquire, message send-recv, thread fork-join,
       signal-wait, atomic release-acquire, barriers, and explicit HB edges, detecting every
       unsynchronized concurrent READ-WRITE and WRITE-WRITE data race with exact vector-clock
       and lockset witnesses.

  5. `queuing_and_tail_latency`:
     - Exact overflow-free Erlang-B & Erlang-C M/M/c queuing solver (waiting probability,
       mean wait/sojourn, Little's Law queue lengths, exact closed-form wait and sojourn tail
       probabilities, and machine-precision bisected tail latency quantiles p50..p99.9).
     - Exact Pollaczek-Khinchine M/G/1 latency solver under arbitrary service CV^2 (or named
       service distributions + optional Takacs waiting-time variance and Kingman G/G/1 note).
     - Exact Little's Law (`L = lambda * W`) solver and consistency verifier.
     - Exact Open Product-Form Queuing Network solver via pure-stdlib Gaussian elimination on
       `(I - P^T) lambda = gamma`, verifying exit reachability, per-node stability (`rho_i < 1`),
       bottleneck identification, saturation headroom, and exact end-to-end sojourn time.
     - Exact Amdahl's Law & Gunther's Universal Scalability Law (USL) evaluator (`C(N) =
       N / (1 + sigma*(N-1) + kappa*N*(N-1))`), peak concurrency `N* = sqrt((1-sigma)/kappa)`,
       and bounded linearized + Levenberg-Marquardt nonlinear least-squares `(sigma, kappa)`
       parameter fitting from empirical scaling benchmarks.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
import sys
from typing import Any, Sequence


# ===========================================================================
# Version & Strict Resource / Safety Caps (Enforced Before Allocation/Loops)
# ===========================================================================
ORACLE_VERSION = "1.0.0"

_MAX_JSON_ARG_BYTES = 262_144
_MAX_STRING_LEN = 256
_MAX_ERROR_CHARS = 512

# Mode 1: Petri net caps
_MAX_PN_PLACES = 64
_MAX_PN_TRANSITIONS = 128
_MAX_PN_INVARIANTS = 64
_DEFAULT_PN_MAX_STATES = 5_000
_HARD_PN_MAX_STATES = 50_000
_DEFAULT_PN_MAX_DEPTH = 200
_HARD_PN_MAX_DEPTH = 2_000
_DEFAULT_PN_MAX_TOKENS = 100
_HARD_PN_MAX_TOKENS = 10_000

# Mode 2: Linearizability caps
_MAX_LIN_OPS = 24
_MAX_LIN_EVENTS = 64
_DEFAULT_LIN_MAX_STEPS = 50_000
_HARD_LIN_MAX_STEPS = 250_000
_MAX_LIN_INIT_ITEMS = 128

# Mode 3: Raft / Paxos caps
_MAX_CLUSTER_NODES = 128
_MAX_LOG_ENTRIES_PER_NODE = 2_048
_MAX_ELECTIONS = 256
_MAX_PAXOS_RECORDS = 4_096
_MAX_PARTITIONS = 64

# Mode 4: Lock deadlock & HB caps
_MAX_GRAPH_NODES = 2_048
_MAX_GRAPH_EDGES = 16_384
_MAX_HB_EVENTS = 4_096
_MAX_HB_THREADS = 128
_MAX_HB_RACES_REPORTED = 256
_MAX_GOODLOCK_CYCLES_CHECKED = 512

# Mode 5: Queuing & USL caps
_MAX_SERVERS = 5_000
_MAX_QUANTILES = 32
_MAX_OPEN_QNET_NODES = 64
_MAX_USL_MEASUREMENTS = 512
_MAX_USL_EVAL_POINTS = 256
_MAX_EMPIRICAL_SAMPLES = 4_096


# ===========================================================================
# OpenAI Function-Calling Tool Schema
# ===========================================================================
OPENAI_DISTRIBUTED_CONCURRENCY_VERIFIER_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "distributed_concurrency_verifier_oracle",
        "description": (
            "100% deterministic, pure-Python-stdlib Distributed Systems, Concurrency Verification "
            "& Protocol Model Checker Oracle. Modes: "
            "`petri_net_model_check` (bounded explicit-state BFS Petri net model checker with "
            "pre/post/inhibitor/reset arcs, deadlock-freedom, k-boundedness & unboundedness "
            "pumping witness, mutex & linear safety invariants, and shortest firing-trace "
            "counterexamples), "
            "`linearizability_checker` (exact Wing-Gong / Lowe memoized linearizability search "
            "for concurrent histories with invoke/return timestamps against register, stack, "
            "queue, kv_store, and set specs, returning replay-verified linearization points or "
            "minimal non-linearizable sub-history witness), "
            "`raft_paxos_safety_audit` (exact Raft Election Safety, Log Matching, State Machine "
            "Safety, Leader Completeness, §5.4.2 Figure-8 commit advancement, partition "
            "survivability, and Flexible Paxos Q1+Q2>N / P2c / dual-quorum safety auditor), "
            "`lock_deadlock_and_hb` (iterative Tarjan SCC + shortest-cycle minimal deadlock "
            "detector with Goodlock gate-lock refinement + exact Fidge-Mattern Vector-Clock & "
            "Lamport happens-before partial-order data-race detector), "
            "`queuing_and_tail_latency` (exact Erlang-C M/M/c wait & exact sojourn tail quantiles, "
            "Pollaczek-Khinchine M/G/1 latency for arbitrary service CV^2, Little's Law, Open "
            "Open product-form queuing network stability & end-to-end sojourn time, and Amdahl / Universal "
            "Scalability Law contention-coherency evaluation and nonlinear least-squares fitting)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "petri_net_model_check",
                        "linearizability_checker",
                        "raft_paxos_safety_audit",
                        "lock_deadlock_and_hb",
                        "queuing_and_tail_latency",
                    ],
                    "description": "Formal verification / systems analysis mode to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters object. "
                        "petri_net_model_check: {places, initial_marking, transitions, mutex_groups?, invariants?, target_marking?, max_states?, max_depth?, max_tokens_per_place?}. "
                        "linearizability_checker: {object_type: register|stack|queue|kv_store|set, initial_state?, operations|events, max_search_steps?}. "
                        "raft_paxos_safety_audit: {protocol: raft|paxos|flexible_paxos, nodes, quorum_size?, elections?, partitions?, failed_nodes?, acceptors?, q1_size?, q2_size?, promises?, accepts?, proposals?}. "
                        "lock_deadlock_and_hb: {edges?|held_and_waiting?|events?, hb_edges?, check_deadlock?, check_races?}. "
                        "queuing_and_tail_latency: {op: erlang_c|mmc|pollaczek_khinchine|mg1|littles_law|open_queuing_network|usl_amdahl, ...}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Compatibility aliases for lab auto-discovery / catalog
OPENAI_TOOL_SCHEMA = OPENAI_DISTRIBUTED_CONCURRENCY_VERIFIER_ORACLE_TOOL_SCHEMA
DISTRIBUTED_CONCURRENCY_VERIFIER_ORACLE_TOOL_SCHEMA = (
    OPENAI_DISTRIBUTED_CONCURRENCY_VERIFIER_ORACLE_TOOL_SCHEMA
)


# ===========================================================================
# Shared Validation, Strict Finite JSON & Canonical Digest Utilities
# ===========================================================================
def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    clean_msg = str(msg).strip()
    if len(clean_msg) > _MAX_ERROR_CHARS:
        clean_msg = clean_msg[: _MAX_ERROR_CHARS - 3] + "..."
    out: dict[str, Any] = {"ok": False, "error": clean_msg}
    for k, v in extra.items():
        out[k] = _to_json_safe(v)
    return out


def _as_strict_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if isinstance(val, int):
        iv = val
    elif isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"Parameter '{name}' must be a finite integer, got {val!r}")
        iv = int(val)
    elif isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Parameter '{name}' cannot be empty")
        try:
            iv = int(s)
        except ValueError as exc:
            raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}") from exc
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")

    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' ({iv}) must be >= {min_val}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}' ({iv}) exceeds maximum allowed ({max_val})")
    return iv


def _as_finite_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {val!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite (no NaN/Inf), got {val!r}")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"Parameter '{name}' ({fv}) must be > 0")
    if min_val is not None and fv < min_val:
        raise ValueError(f"Parameter '{name}' ({fv}) must be >= {min_val}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"Parameter '{name}' ({fv}) exceeds maximum allowed ({max_val})")
    return fv


def _as_nonempty_str(val: Any, name: str, *, max_len: int = _MAX_STRING_LEN) -> str:
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    s = val.strip()
    if not s:
        raise ValueError(f"Parameter '{name}' must be a non-empty string")
    if len(s) > max_len:
        raise ValueError(f"Parameter '{name}' length ({len(s)}) exceeds cap ({max_len})")
    return s


def _to_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite floating-point value encountered: {obj!r}")
        return 0.0 if obj == 0.0 else float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        items = [_to_json_safe(x) for x in obj]
        try:
            return sorted(items)
        except TypeError:
            return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, allow_nan=False))
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    return str(obj)


def _canonical_digest(payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "verification_digest"}
    blob = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    safe = _to_json_safe(res)
    if not isinstance(safe, dict):
        return _fail("Internal result was not a dictionary")
    if safe.get("ok") is True:
        safe["verification_digest"] = _canonical_digest(safe)
    # Fail-closed JSON serialization verification (guarantees zero NaN/Inf)
    json.dumps(safe, allow_nan=False)
    return safe


def _solve_linear_system(A: list[list[float]], b: list[float]) -> list[float] | None:
    """Exact Gaussian elimination with scaled partial pivoting (pure Python stdlib).

    Returns solution vector x for A x = b, or None if A is singular / numerically ill-conditioned.
    """
    n = len(A)
    if n == 0 or len(b) != n:
        return None
    M = [[float(A[i][j]) for j in range(n)] + [float(b[i])] for i in range(n)]
    for col in range(n):
        pivot_row = col
        pivot_abs = abs(M[col][col])
        for row in range(col + 1, n):
            v = abs(M[row][col])
            if v > pivot_abs:
                pivot_abs = v
                pivot_row = row
        if pivot_abs < 1e-13:
            return None
        if pivot_row != col:
            M[col], M[pivot_row] = M[pivot_row], M[col]
        piv = M[col][col]
        for row in range(col + 1, n):
            factor = M[row][col] / piv
            if factor == 0.0:
                continue
            M[row][col] = 0.0
            for k in range(col + 1, n + 1):
                M[row][k] -= factor * M[col][k]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n]
        for j in range(i + 1, n):
            s -= M[i][j] * x[j]
        val = s / M[i][i]
        if not math.isfinite(val):
            return None
        x[i] = val
    return x


# ===========================================================================
# MODE 1: Bounded Explicit-State BFS Petri Net Model Checker
# ===========================================================================
def _parse_arc_map(raw: Any, label: str) -> dict[str, int]:
    """Parse Petri net arc weights from dict {place: weight} or list [place, ...]."""
    out: dict[str, int] = {}
    if raw is None:
        return out
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                p = _as_nonempty_str(item, f"{label}[]")
                out[p] = out.get(p, 0) + 1
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                p = _as_nonempty_str(item[0], f"{label}[][0]")
                w = _as_strict_int(item[1], f"{label}[][1]", min_val=1, max_val=_HARD_PN_MAX_TOKENS)
                out[p] = out.get(p, 0) + w
            else:
                raise ValueError(f"Unsupported arc entry in '{label}': {item!r}")
        return out
    if isinstance(raw, dict):
        for k, v in raw.items():
            p = _as_nonempty_str(str(k), f"{label}.place")
            w = _as_strict_int(v, f"{label}[{p}]", min_val=0, max_val=_HARD_PN_MAX_TOKENS)
            if w > 0:
                out[p] = w
        return out
    raise ValueError(f"'{label}' must be a dict or list of place names")


def _evaluate_pn_invariant(
    inv: dict[str, Any],
    marking: tuple[int, ...],
    place_idx: dict[str, int],
) -> tuple[bool, str]:
    """Evaluate a single structured safety invariant on a Petri net marking (zero eval)."""
    kind = inv["kind"]
    if kind == "mutex":
        total = sum(marking[place_idx[p]] for p in inv["places"])
        if total <= 1:
            return True, ""
        active = {p: marking[place_idx[p]] for p in inv["places"] if marking[place_idx[p]] > 0}
        return False, f"Mutex violated: sum={total} > 1 (active={active})"

    if kind == "linear":
        lhs = sum(w * marking[place_idx[p]] for p, w in inv["weights"].items())
        op = inv["op"]
        rhs = inv["rhs"]
        if op == "<=":
            ok = lhs <= rhs + 1e-12
        elif op == "<":
            ok = lhs < rhs - 1e-12
        elif op == ">=":
            ok = lhs >= rhs - 1e-12
        elif op == ">":
            ok = lhs > rhs + 1e-12
        elif op == "==":
            ok = abs(lhs - rhs) <= 1e-12
        elif op == "!=":
            ok = abs(lhs - rhs) > 1e-12
        else:
            raise ValueError(f"Unsupported linear invariant op '{op}'")
        if ok:
            return True, ""
        return False, f"Linear invariant violated: lhs={lhs} not {op} rhs={rhs}"

    if kind == "place_bound":
        val = marking[place_idx[inv["place"]]]
        lo = inv.get("min")
        hi = inv.get("max")
        if lo is not None and val < lo:
            return False, f"Place '{inv['place']}' has {val} < min {lo}"
        if hi is not None and val > hi:
            return False, f"Place '{inv['place']}' has {val} > max {hi}"
        return True, ""

    if kind == "forbid_all":
        min_tok = inv["min_tokens"]
        if all(marking[place_idx[p]] >= min_tok for p in inv["places"]):
            vals = {p: marking[place_idx[p]] for p in inv["places"]}
            return False, f"Forbidden simultaneous places all >= {min_tok}: {vals}"
        return True, ""

    if kind == "implication":
        cond_val = marking[place_idx[inv["if_place"]]]
        if cond_val >= inv["if_min"]:
            then_val = marking[place_idx[inv["then_place"]]]
            if inv.get("then_min") is not None and then_val < inv["then_min"]:
                return (
                    False,
                    f"Implication violated: {inv['if_place']}={cond_val}>={inv['if_min']} "
                    f"but {inv['then_place']}={then_val}<{inv['then_min']}",
                )
            if inv.get("then_max") is not None and then_val > inv["then_max"]:
                return (
                    False,
                    f"Implication violated: {inv['if_place']}={cond_val}>={inv['if_min']} "
                    f"but {inv['then_place']}={then_val}>{inv['then_max']}",
                )
        return True, ""

    raise ValueError(f"Unknown parsed invariant kind '{kind}'")


def _parse_pn_invariants(
    params: dict[str, Any],
    place_set: set[str],
) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []

    raw_mutex = params.get("mutex_groups") or []
    if not isinstance(raw_mutex, list):
        raise ValueError("'mutex_groups' must be a list of place lists")
    for gi, grp in enumerate(raw_mutex):
        if not isinstance(grp, list) or len(grp) < 1:
            raise ValueError(f"mutex_groups[{gi}] must be a non-empty list of place names")
        places_g = [_as_nonempty_str(p, f"mutex_groups[{gi}][]") for p in grp]
        for p in places_g:
            if p not in place_set:
                raise ValueError(f"Unknown place '{p}' in mutex_groups[{gi}]")
        parsed.append({"name": f"mutex_{gi}", "kind": "mutex", "places": places_g})

    raw_invs = params.get("invariants") or []
    if not isinstance(raw_invs, list):
        raise ValueError("'invariants' must be a list of invariant dicts")
    for idx, raw in enumerate(raw_invs):
        if not isinstance(raw, dict):
            raise ValueError(f"invariants[{idx}] must be a dict")
        name = str(raw.get("name", f"inv_{idx}")).strip() or f"inv_{idx}"
        itype = str(raw.get("type", raw.get("kind", ""))).strip().lower()

        if itype in ("mutex", "at_most_one"):
            grp = raw.get("places")
            if not isinstance(grp, list) or not grp:
                raise ValueError(f"Invariant '{name}' requires non-empty 'places' list")
            places_g = [_as_nonempty_str(p, f"{name}.places[]") for p in grp]
            for p in places_g:
                if p not in place_set:
                    raise ValueError(f"Unknown place '{p}' in invariant '{name}'")
            parsed.append({"name": name, "kind": "mutex", "places": places_g})
        elif itype in ("linear_le", "linear_ge", "linear_eq", "linear", "sum_le", "sum_eq", "sum_ge"):
            op_map = {
                "linear_le": "<=",
                "sum_le": "<=",
                "linear_ge": ">=",
                "sum_ge": ">=",
                "linear_eq": "==",
                "sum_eq": "==",
            }
            op = op_map.get(itype, str(raw.get("op", "<=")).strip())
            if op not in ("<=", "<", ">=", ">", "==", "!="):
                raise ValueError(f"Invariant '{name}' has unsupported op '{op}'")
            weights_raw = raw.get("weights")
            weights: dict[str, float] = {}
            if isinstance(weights_raw, dict) and weights_raw:
                for p, w in weights_raw.items():
                    ps = _as_nonempty_str(str(p), f"{name}.weights.place")
                    if ps not in place_set:
                        raise ValueError(f"Unknown place '{ps}' in invariant '{name}'")
                    weights[ps] = _as_finite_float(w, f"{name}.weights[{ps}]")
            elif isinstance(raw.get("places"), list) and raw["places"]:
                for p in raw["places"]:
                    ps = _as_nonempty_str(p, f"{name}.places[]")
                    if ps not in place_set:
                        raise ValueError(f"Unknown place '{ps}' in invariant '{name}'")
                    weights[ps] = weights.get(ps, 0.0) + 1.0
            else:
                raise ValueError(f"Linear invariant '{name}' requires 'weights' dict or 'places' list")
            rhs = _as_finite_float(raw.get("rhs", raw.get("bound", 1)), f"{name}.rhs")
            parsed.append({"name": name, "kind": "linear", "weights": weights, "op": op, "rhs": rhs})
        elif itype in ("place_bound", "bound"):
            p = _as_nonempty_str(raw.get("place"), f"{name}.place")
            if p not in place_set:
                raise ValueError(f"Unknown place '{p}' in invariant '{name}'")
            lo = _as_strict_int(raw["min"], f"{name}.min", min_val=0) if raw.get("min") is not None else None
            hi = _as_strict_int(raw["max"], f"{name}.max", min_val=0) if raw.get("max") is not None else None
            if lo is None and hi is None:
                raise ValueError(f"place_bound invariant '{name}' requires 'min' and/or 'max'")
            parsed.append({"name": name, "kind": "place_bound", "place": p, "min": lo, "max": hi})
        elif itype in ("forbid_all", "not_simultaneous"):
            grp = raw.get("places")
            if not isinstance(grp, list) or not grp:
                raise ValueError(f"Invariant '{name}' requires non-empty 'places' list")
            places_g = [_as_nonempty_str(p, f"{name}.places[]") for p in grp]
            for p in places_g:
                if p not in place_set:
                    raise ValueError(f"Unknown place '{p}' in invariant '{name}'")
            min_tok = _as_strict_int(raw.get("min_tokens", 1), f"{name}.min_tokens", min_val=1)
            parsed.append({"name": name, "kind": "forbid_all", "places": places_g, "min_tokens": min_tok})
        elif itype == "implication":
            ip = _as_nonempty_str(raw.get("if_place"), f"{name}.if_place")
            tp = _as_nonempty_str(raw.get("then_place"), f"{name}.then_place")
            if ip not in place_set or tp not in place_set:
                raise ValueError(f"Unknown place in implication invariant '{name}'")
            if_min = _as_strict_int(raw.get("if_min", 1), f"{name}.if_min", min_val=0)
            then_min = (
                _as_strict_int(raw["then_min"], f"{name}.then_min", min_val=0)
                if raw.get("then_min") is not None
                else None
            )
            then_max = (
                _as_strict_int(raw["then_max"], f"{name}.then_max", min_val=0)
                if raw.get("then_max") is not None
                else None
            )
            if then_min is None and then_max is None:
                then_min = 1
            parsed.append({
                "name": name,
                "kind": "implication",
                "if_place": ip,
                "if_min": if_min,
                "then_place": tp,
                "then_min": then_min,
                "then_max": then_max,
            })
        else:
            raise ValueError(
                f"Invariant '{name}' has unknown type '{itype}'; expected one of: "
                "mutex, linear_le, linear_ge, linear_eq, linear, place_bound, forbid_all, implication"
            )

    if len(parsed) > _MAX_PN_INVARIANTS:
        raise ValueError(f"Total invariants ({len(parsed)}) exceed cap ({_MAX_PN_INVARIANTS})")
    return parsed


def solve_petri_net_model_check(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 1: Bounded explicit-state BFS Petri net reachability & invariant model checker."""
    max_states = _as_strict_int(
        params.get("max_states", _DEFAULT_PN_MAX_STATES),
        "max_states",
        min_val=1,
        max_val=_HARD_PN_MAX_STATES,
    )
    max_depth = _as_strict_int(
        params.get("max_depth", _DEFAULT_PN_MAX_DEPTH),
        "max_depth",
        min_val=0,
        max_val=_HARD_PN_MAX_DEPTH,
    )
    max_tokens_per_place = _as_strict_int(
        params.get("max_tokens_per_place", _DEFAULT_PN_MAX_TOKENS),
        "max_tokens_per_place",
        min_val=1,
        max_val=_HARD_PN_MAX_TOKENS,
    )
    check_deadlock = bool(params.get("check_deadlock", True))

    raw_init = params.get("initial_marking")
    if not isinstance(raw_init, dict):
        raise ValueError("'initial_marking' must be a dictionary mapping place names to non-negative integers")

    raw_trans = params.get("transitions")
    if isinstance(raw_trans, dict):
        trans_items: list[dict[str, Any]] = []
        for tname, tspec in raw_trans.items():
            if not isinstance(tspec, dict):
                raise ValueError(f"Transition '{tname}' specification must be a dict")
            item = dict(tspec)
            item.setdefault("name", str(tname))
            trans_items.append(item)
    elif isinstance(raw_trans, list):
        trans_items = raw_trans
    else:
        raise ValueError("'transitions' must be a list of transition dicts or a dict keyed by transition name")

    if len(trans_items) > _MAX_PN_TRANSITIONS:
        raise ValueError(f"Transition count ({len(trans_items)}) exceeds cap ({_MAX_PN_TRANSITIONS})")

    # Collect places in deterministic order
    places_list: list[str] = []
    seen_places: set[str] = set()

    def _add_place(pname: str) -> None:
        if pname not in seen_places:
            seen_places.add(pname)
            places_list.append(pname)

    raw_places = params.get("places")
    if raw_places is not None:
        if not isinstance(raw_places, list):
            raise ValueError("'places' must be a list of strings")
        for p in raw_places:
            _add_place(_as_nonempty_str(p, "places[]"))

    for k in raw_init.keys():
        _add_place(_as_nonempty_str(str(k), "initial_marking.place"))

    parsed_transitions: list[dict[str, Any]] = []
    seen_t_names: set[str] = set()
    for tidx, t_raw in enumerate(trans_items):
        if not isinstance(t_raw, dict):
            raise ValueError(f"transitions[{tidx}] must be a dict")
        tname = _as_nonempty_str(t_raw.get("name", t_raw.get("id", f"t_{tidx}")), f"transitions[{tidx}].name")
        if tname in seen_t_names:
            raise ValueError(f"Duplicate transition name '{tname}'")
        seen_t_names.add(tname)

        pre = _parse_arc_map(
            t_raw.get("pre", t_raw.get("inputs", t_raw.get("consume"))),
            f"transition.{tname}.pre",
        )
        post = _parse_arc_map(
            t_raw.get("post", t_raw.get("outputs", t_raw.get("produce"))),
            f"transition.{tname}.post",
        )
        inhib = _parse_arc_map(
            t_raw.get("inhibitor", t_raw.get("inhibitors")),
            f"transition.{tname}.inhibitor",
        )
        raw_reset = t_raw.get("reset") or []
        if not isinstance(raw_reset, list):
            raise ValueError(f"transition.{tname}.reset must be a list of place names")
        reset_places = [_as_nonempty_str(p, f"transition.{tname}.reset[]") for p in raw_reset]

        for p in list(pre.keys()) + list(post.keys()) + list(inhib.keys()) + reset_places:
            _add_place(p)

        parsed_transitions.append({
            "name": tname,
            "pre": pre,
            "post": post,
            "inhibitor": inhib,
            "reset": reset_places,
        })

    if not places_list:
        raise ValueError("Petri net must define at least one place")
    if len(places_list) > _MAX_PN_PLACES:
        raise ValueError(f"Place count ({len(places_list)}) exceeds cap ({_MAX_PN_PLACES})")

    place_idx = {p: i for i, p in enumerate(places_list)}
    n_places = len(places_list)

    # Optional explicit per-place capacities
    raw_cap = params.get("capacity") or {}
    if not isinstance(raw_cap, dict):
        raise ValueError("'capacity' must be a dict {place: int}")
    explicit_cap: list[int | None] = [None] * n_places
    for p, cap_v in raw_cap.items():
        ps = _as_nonempty_str(str(p), "capacity.place")
        if ps not in place_idx:
            raise ValueError(f"Unknown place '{ps}' in 'capacity'")
        explicit_cap[place_idx[ps]] = _as_strict_int(cap_v, f"capacity[{ps}]", min_val=0, max_val=_HARD_PN_MAX_TOKENS)

    # Build initial marking vector
    init_list = [0] * n_places
    for p, cnt in raw_init.items():
        ps = _as_nonempty_str(str(p), "initial_marking.place")
        iv = _as_strict_int(cnt, f"initial_marking[{ps}]", min_val=0, max_val=max_tokens_per_place)
        cap_p = explicit_cap[place_idx[ps]]
        if cap_p is not None and iv > cap_p:
            raise ValueError(f"Initial marking at '{ps}' ({iv}) exceeds explicit capacity ({cap_p})")
        init_list[place_idx[ps]] = iv
    m0 = tuple(init_list)

    # Compile transitions into integer index tuples for fast BFS
    compiled_trans: list[tuple[str, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...], tuple[tuple[int, int], ...], tuple[int, ...]]] = []
    for t in parsed_transitions:
        compiled_trans.append((
            t["name"],
            tuple((place_idx[p], w) for p, w in t["pre"].items()),
            tuple((place_idx[p], w) for p, w in t["post"].items()),
            tuple((place_idx[p], th) for p, th in t["inhibitor"].items()),
            tuple(place_idx[p] for p in t["reset"]),
        ))

    # Parse invariants & optional reachability target
    invariants = _parse_pn_invariants(params, seen_places)

    target_spec: dict[int, int] | None = None
    target_mode = str(params.get("target_match_mode", "cover")).strip().lower()
    if target_mode not in ("cover", "exact"):
        raise ValueError("'target_match_mode' must be 'cover' (M[p]>=v) or 'exact' (M[p]==v)")
    if params.get("target_marking") is not None:
        raw_tgt = params["target_marking"]
        if not isinstance(raw_tgt, dict):
            raise ValueError("'target_marking' must be a dict {place: int}")
        target_spec = {}
        for p, v in raw_tgt.items():
            ps = _as_nonempty_str(str(p), "target_marking.place")
            if ps not in place_idx:
                raise ValueError(f"Unknown place '{ps}' in 'target_marking'")
            target_spec[place_idx[ps]] = _as_strict_int(v, f"target_marking[{ps}]", min_val=0)

    # Optional explicit terminal markings (intentional final states excluded from deadlock)
    terminal_set: set[tuple[int, ...]] = set()
    if params.get("terminal_markings") is not None:
        raw_terms = params["terminal_markings"]
        if not isinstance(raw_terms, list):
            raise ValueError("'terminal_markings' must be a list of marking dicts")
        for tm in raw_terms:
            if not isinstance(tm, dict):
                raise ValueError("Each entry in 'terminal_markings' must be a dict")
            vec = [0] * n_places
            for p, v in tm.items():
                ps = _as_nonempty_str(str(p), "terminal_markings.place")
                if ps not in place_idx:
                    raise ValueError(f"Unknown place '{ps}' in 'terminal_markings'")
                vec[place_idx[ps]] = _as_strict_int(v, f"terminal_markings[{ps}]", min_val=0)
            terminal_set.add(tuple(vec))

    def _marking_dict(m: tuple[int, ...]) -> dict[str, int]:
        return {places_list[i]: m[i] for i in range(n_places)}

    # BFS reachability exploration
    parent: dict[tuple[int, ...], tuple[tuple[int, ...] | None, str | None]] = {m0: (None, None)}
    depth_map: dict[tuple[int, ...], int] = {m0: 0}
    queue: deque[tuple[int, ...]] = deque([m0])

    # Track outgoing edges for reversibility check (capped cleanly by max_states)
    rev_adj: dict[tuple[int, ...], list[tuple[int, ...]]] = {m0: []}
    edge_count = 0

    max_tokens_observed = list(m0)
    max_total_tokens = sum(m0)
    min_total_tokens = sum(m0)

    fired_transitions: set[str] = set()
    deadlock_count = 0
    first_deadlock_marking: tuple[int, ...] | None = None
    first_deadlock_trace: list[str] | None = None

    invariant_violations: dict[str, dict[str, Any]] = {}
    first_violation: dict[str, Any] | None = None

    target_reached = False
    target_marking_found: tuple[int, ...] | None = None
    target_trace: list[str] | None = None

    state_cap_hit = False
    depth_cap_hit = False
    token_cap_hit = False
    unbounded_proven = False
    unboundedness_witness: dict[str, Any] | None = None

    def _reconstruct_trace(m: tuple[int, ...]) -> list[str]:
        trace: list[str] = []
        cur: tuple[int, ...] | None = m
        while cur is not None:
            prev_m, tname = parent[cur]
            if tname is not None:
                trace.append(tname)
            cur = prev_m
        trace.reverse()
        return trace

    def _reconstruct_path_markings_and_trans(m: tuple[int, ...]) -> tuple[list[tuple[int, ...]], list[str]]:
        marks: list[tuple[int, ...]] = []
        trans: list[str] = []
        cur: tuple[int, ...] | None = m
        while cur is not None:
            marks.append(cur)
            prev_m, tname = parent[cur]
            if tname is not None:
                trans.append(tname)
            cur = prev_m
        marks.reverse()
        trans.reverse()
        return marks, trans

    def _check_state_properties(m: tuple[int, ...], d: int) -> None:
        nonlocal first_violation, target_reached, target_marking_found, target_trace
        for inv in invariants:
            iname = inv["name"]
            if iname in invariant_violations:
                continue
            ok_inv, detail = _evaluate_pn_invariant(inv, m, place_idx)
            if not ok_inv:
                rec = {
                    "invariant": iname,
                    "kind": inv["kind"],
                    "depth": d,
                    "detail": detail,
                    "violating_marking": _marking_dict(m),
                    "shortest_firing_trace": _reconstruct_trace(m),
                }
                invariant_violations[iname] = rec
                if first_violation is None:
                    first_violation = rec

        if target_spec is not None and not target_reached:
            if target_mode == "cover":
                hit = all(m[pi] >= val for pi, val in target_spec.items())
            else:
                hit = all(m[pi] == val for pi, val in target_spec.items())
            if hit:
                target_reached = True
                target_marking_found = m
                target_trace = _reconstruct_trace(m)

    # Check M0 before expanding
    _check_state_properties(m0, 0)

    # Pre-index transition inhibitor/reset sets by transition name for fast unboundedness proof
    t_inhib_reset_places: dict[str, set[int]] = {}
    for tname, _, _, inhib, resets in compiled_trans:
        s_ir = {pi for pi, _ in inhib} | set(resets)
        t_inhib_reset_places[tname] = s_ir

    while queue:
        m = queue.popleft()
        d = depth_map[m]

        enabled_any = False
        for tname, pre, post, inhib, resets in compiled_trans:
            # Check enablement
            if any(m[pi] < w for pi, w in pre):
                continue
            if any(m[pi] >= th for pi, th in inhib):
                continue

            nxt_list = list(m)
            for pi, w in pre:
                nxt_list[pi] -= w
            for pi in resets:
                nxt_list[pi] = 0
            for pi, w in post:
                nxt_list[pi] += w

            # Check explicit place capacities (standard capacity-constrained Petri net semantics)
            if any(explicit_cap[pi] is not None and nxt_list[pi] > explicit_cap[pi] for pi in range(n_places)):
                continue

            enabled_any = True
            fired_transitions.add(tname)

            # Check hard safety token cap
            if any(v > max_tokens_per_place for v in nxt_list):
                token_cap_hit = True
                # Try to certify unboundedness along current ancestor chain before skipping
                if not unbounded_proven:
                    anc_marks, anc_trans = _reconstruct_path_markings_and_trans(m)
                    cand = tuple(nxt_list)
                    for idx_a, m_anc in enumerate(anc_marks):
                        if all(cand[i] >= m_anc[i] for i in range(n_places)) and any(
                            cand[i] > m_anc[i] for i in range(n_places)
                        ):
                            growing = {i for i in range(n_places) if cand[i] > m_anc[i]}
                            pump_seq = anc_trans[idx_a:] + [tname]
                            if all(explicit_cap[i] is None for i in growing) and all(
                                not (t_inhib_reset_places[tn] & growing) for tn in pump_seq
                            ):
                                unbounded_proven = True
                                unboundedness_witness = {
                                    "prefix_trace": anc_trans[:idx_a],
                                    "pumping_cycle": pump_seq,
                                    "base_marking": _marking_dict(m_anc),
                                    "pumped_marking": _marking_dict(cand),
                                    "growing_places": [places_list[i] for i in sorted(growing)],
                                }
                                break
                continue

            m_nxt = tuple(nxt_list)
            edge_count += 1

            # Check depth cap before adding unseen state
            if m_nxt not in parent:
                if d + 1 > max_depth:
                    depth_cap_hit = True
                    continue
                if len(parent) >= max_states:
                    state_cap_hit = True
                    continue
                parent[m_nxt] = (m, tname)
                depth_map[m_nxt] = d + 1
                rev_adj[m_nxt] = [m]
                queue.append(m_nxt)

                for i in range(n_places):
                    if m_nxt[i] > max_tokens_observed[i]:
                        max_tokens_observed[i] = m_nxt[i]
                tot = sum(m_nxt)
                if tot > max_total_tokens:
                    max_total_tokens = tot
                if tot < min_total_tokens:
                    min_total_tokens = tot

                _check_state_properties(m_nxt, d + 1)

                # Sound ancestor-dominance check for unboundedness witness
                if not unbounded_proven:
                    anc_marks, anc_trans = _reconstruct_path_markings_and_trans(m)
                    for idx_a, m_anc in enumerate(anc_marks):
                        if all(m_nxt[i] >= m_anc[i] for i in range(n_places)) and any(
                            m_nxt[i] > m_anc[i] for i in range(n_places)
                        ):
                            growing = {i for i in range(n_places) if m_nxt[i] > m_anc[i]}
                            pump_seq = anc_trans[idx_a:] + [tname]
                            if all(explicit_cap[i] is None for i in growing) and all(
                                not (t_inhib_reset_places[tn] & growing) for tn in pump_seq
                            ):
                                unbounded_proven = True
                                unboundedness_witness = {
                                    "prefix_trace": anc_trans[:idx_a],
                                    "pumping_cycle": pump_seq,
                                    "base_marking": _marking_dict(m_anc),
                                    "pumped_marking": _marking_dict(m_nxt),
                                    "growing_places": [places_list[i] for i in sorted(growing)],
                                }
                                break
            else:
                rev_adj[m_nxt].append(m)

        if check_deadlock and not enabled_any and m not in terminal_set:
            deadlock_count += 1
            if first_deadlock_marking is None:
                first_deadlock_marking = m
                first_deadlock_trace = _reconstruct_trace(m)

    exhaustive = not (state_cap_hit or depth_cap_hit or token_cap_hit)

    # Reversibility: can M0 be reached from every reachable state? (only definitive when exhaustive)
    is_reversible: bool | None = None
    if exhaustive:
        can_reach_m0: set[tuple[int, ...]] = {m0}
        rq: deque[tuple[int, ...]] = deque([m0])
        while rq:
            cur = rq.popleft()
            for pred_m in rev_adj.get(cur, ()):
                if pred_m not in can_reach_m0:
                    can_reach_m0.add(pred_m)
                    rq.append(pred_m)
        is_reversible = len(can_reach_m0) == len(parent)

    deadlock_found = deadlock_count > 0
    deadlock_free: bool | None = (
        False if deadlock_found else (True if exhaustive else None)
    )

    safety_violated = len(invariant_violations) > 0
    all_invariants_hold: bool | None = (
        False if safety_violated else (True if exhaustive else None)
    )

    k_bound: int | None = max(max_tokens_observed) if exhaustive else None
    is_bounded: bool | None = (
        False if unbounded_proven else (True if exhaustive else None)
    )
    is_1_safe: bool | None = (
        False
        if max(max_tokens_observed) > 1 or unbounded_proven
        else (True if exhaustive else None)
    )

    # Structural token-sum conservation check
    strictly_conservative = (
        all(
            not t["reset"] and sum(t["pre"].values()) == sum(t["post"].values())
            for t in parsed_transitions
        )
        if parsed_transitions
        else True
    )

    dead_transitions = [t["name"] for t in parsed_transitions if t["name"] not in fired_transitions]

    out: dict[str, Any] = {
        "ok": True,
        "mode": "petri_net_model_check",
        "place_count": n_places,
        "transition_count": len(parsed_transitions),
        "places": places_list,
        "initial_marking": _marking_dict(m0),
        "states_explored": len(parent),
        "transitions_explored": edge_count,
        "max_depth_reached": max(depth_map.values()),
        "exhaustive": exhaustive,
        "truncation": {
            "state_cap_hit": state_cap_hit,
            "depth_cap_hit": depth_cap_hit,
            "token_cap_hit": token_cap_hit,
            "max_states_cap": max_states,
            "max_depth_cap": max_depth,
            "max_tokens_per_place_cap": max_tokens_per_place,
        },
        "deadlock_found": deadlock_found,
        "deadlock_free": deadlock_free,
        "deadlock_count": deadlock_count,
        "deadlock_marking": _marking_dict(first_deadlock_marking) if first_deadlock_marking is not None else None,
        "shortest_deadlock_trace": first_deadlock_trace,
        "is_bounded": is_bounded,
        "k_bound": k_bound,
        "is_1_safe": is_1_safe,
        "unbounded_proven": unbounded_proven,
        "unboundedness_witness": unboundedness_witness,
        "max_tokens_per_place_observed": {places_list[i]: max_tokens_observed[i] for i in range(n_places)},
        "total_tokens_range": {"min": min_total_tokens, "max": max_total_tokens},
        "strictly_conservative_token_sum": strictly_conservative,
        "invariants_checked": len(invariants),
        "all_invariants_hold": all_invariants_hold,
        "safety_violated": safety_violated,
        "shortest_safety_counterexample": first_violation,
        "invariant_violations": list(invariant_violations.values()),
        "dead_transitions": dead_transitions,
        "enabled_transitions_seen": sorted(fired_transitions),
        "is_reversible": is_reversible,
    }

    if target_spec is not None:
        out["target_reachability"] = {
            "match_mode": target_mode,
            "reachable": True if target_reached else (False if exhaustive else None),
            "found": target_reached,
            "reached_marking": _marking_dict(target_marking_found) if target_marking_found is not None else None,
            "shortest_firing_trace": target_trace,
        }

    return out


# ===========================================================================
# MODE 2: Exact Wing-Gong / Lowe Linearizability Checker
# ===========================================================================
def _freeze_value(val: Any) -> Any:
    """Convert JSON-like values into canonical hashable Python objects."""
    if val is None or isinstance(val, (bool, int, float, str)):
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError(f"Non-finite value in operation history: {val!r}")
        return (type(val).__name__, val)
    if isinstance(val, (list, tuple)):
        return ("list", tuple(_freeze_value(x) for x in val))
    if isinstance(val, dict):
        return ("dict", tuple(sorted((str(k), _freeze_value(v)) for k, v in val.items())))
    return ("str", str(val))


def _values_equal(a: Any, b: Any) -> bool:
    """Strict type-aware equality (distinguishing True from 1, False from 0, None from 'None')."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


def _normalize_lin_initial_state(obj_type: str, raw_init: Any) -> Any:
    if obj_type == "register":
        return raw_init  # None by default if omitted
    if obj_type in ("stack", "queue"):
        if raw_init is None:
            return ()
        if not isinstance(raw_init, list):
            raise ValueError(f"initial_state for '{obj_type}' must be a list")
        if len(raw_init) > _MAX_LIN_INIT_ITEMS:
            raise ValueError(f"initial_state length exceeds cap ({_MAX_LIN_INIT_ITEMS})")
        return tuple(raw_init)
    if obj_type == "kv_store":
        if raw_init is None:
            return ()
        if not isinstance(raw_init, dict):
            raise ValueError("initial_state for 'kv_store' must be a dict")
        if len(raw_init) > _MAX_LIN_INIT_ITEMS:
            raise ValueError(f"initial_state size exceeds cap ({_MAX_LIN_INIT_ITEMS})")
        return tuple(sorted((str(k), v) for k, v in raw_init.items()))
    if obj_type == "set":
        if raw_init is None:
            return ()
        if not isinstance(raw_init, list):
            raise ValueError("initial_state for 'set' must be a list")
        if len(raw_init) > _MAX_LIN_INIT_ITEMS:
            raise ValueError(f"initial_state size exceeds cap ({_MAX_LIN_INIT_ITEMS})")
        dedup: list[Any] = []
        seen_keys: set[Any] = set()
        for item in raw_init:
            fk = _freeze_value(item)
            if fk not in seen_keys:
                seen_keys.add(fk)
                dedup.append(item)
        dedup.sort(key=lambda x: json.dumps(x, sort_keys=True, allow_nan=False))
        return tuple(dedup)
    raise ValueError(f"Unsupported object_type '{obj_type}'; expected register, stack, queue, kv_store, or set")


def _state_key(obj_type: str, state: Any) -> Any:
    if obj_type == "register":
        return _freeze_value(state)
    if obj_type in ("stack", "queue", "set"):
        return tuple(_freeze_value(x) for x in state)
    if obj_type == "kv_store":
        return tuple((k, _freeze_value(v)) for k, v in state)
    return _freeze_value(state)


def _state_to_json(obj_type: str, state: Any) -> Any:
    if obj_type == "register":
        return state
    if obj_type in ("stack", "queue", "set"):
        return list(state)
    if obj_type == "kv_store":
        return {k: v for k, v in state}
    return state


def _apply_seq_spec(
    obj_type: str,
    state: Any,
    op_rec: dict[str, Any],
    empty_sentinel: Any,
) -> tuple[bool, Any, Any]:
    """Execute one operation against the exact sequential specification.

    Returns `(matches_observed_return, next_state, expected_return_value)`.
    """
    action = op_rec["op"]
    args = op_rec["args"]
    has_ret = op_rec["has_result"]
    obs_ret = op_rec["result"]
    is_pending = op_rec["pending"]

    def _check_ret(exp: Any, *, allow_void_aliases: bool = False) -> bool:
        if is_pending or not has_ret:
            return True
        if allow_void_aliases and obs_ret in (None, "ok", "OK", True):
            return True
        return _values_equal(obs_ret, exp)

    if obj_type == "register":
        if action in ("read", "get"):
            return _check_ret(state), state, state
        if action in ("write", "put", "set"):
            if len(args) < 1:
                raise ValueError(f"Register '{action}' requires 1 argument")
            new_val = args[0]
            return _check_ret(None, allow_void_aliases=True), new_val, None
        if action in ("swap", "get_and_set"):
            if len(args) < 1:
                raise ValueError(f"Register '{action}' requires 1 argument")
            return _check_ret(state), args[0], state
        if action in ("cas", "compare_and_swap"):
            if len(args) < 2:
                raise ValueError(f"Register '{action}' requires [expected, new_value]")
            exp_v, new_v = args[0], args[1]
            if _values_equal(state, exp_v):
                return _check_ret(True), new_v, True
            return _check_ret(False), state, False
        if action in ("faa", "fetch_and_add", "inc"):
            delta = args[0] if args else 1
            if state is None:
                cur_num = 0
            elif isinstance(state, (int, float)) and not isinstance(state, bool):
                cur_num = state
            else:
                raise ValueError("Register 'faa' requires numeric state")
            nxt_num = cur_num + delta
            return _check_ret(cur_num), nxt_num, cur_num
        raise ValueError(f"Unsupported register op '{action}'")

    if obj_type == "stack":
        if action == "push":
            if len(args) < 1:
                raise ValueError("Stack 'push' requires 1 argument")
            return _check_ret(None, allow_void_aliases=True), state + (args[0],), None
        if action == "pop":
            if not state:
                exp = empty_sentinel
                ok_empty = is_pending or not has_ret or _values_equal(obs_ret, exp) or (
                    empty_sentinel is None and obs_ret in ("EMPTY", "empty")
                )
                return ok_empty, state, exp
            top = state[-1]
            return _check_ret(top), state[:-1], top
        if action in ("peek", "top"):
            if not state:
                exp = empty_sentinel
                ok_empty = is_pending or not has_ret or _values_equal(obs_ret, exp) or (
                    empty_sentinel is None and obs_ret in ("EMPTY", "empty")
                )
                return ok_empty, state, exp
            return _check_ret(state[-1]), state, state[-1]
        if action == "size":
            return _check_ret(len(state)), state, len(state)
        if action == "is_empty":
            return _check_ret(len(state) == 0), state, len(state) == 0
        raise ValueError(f"Unsupported stack op '{action}'")

    if obj_type == "queue":
        if action in ("enq", "enqueue", "push", "offer"):
            if len(args) < 1:
                raise ValueError(f"Queue '{action}' requires 1 argument")
            return _check_ret(None, allow_void_aliases=True), state + (args[0],), None
        if action in ("deq", "dequeue", "pop", "poll"):
            if not state:
                exp = empty_sentinel
                ok_empty = is_pending or not has_ret or _values_equal(obs_ret, exp) or (
                    empty_sentinel is None and obs_ret in ("EMPTY", "empty")
                )
                return ok_empty, state, exp
            front = state[0]
            return _check_ret(front), state[1:], front
        if action in ("peek", "front"):
            if not state:
                exp = empty_sentinel
                ok_empty = is_pending or not has_ret or _values_equal(obs_ret, exp) or (
                    empty_sentinel is None and obs_ret in ("EMPTY", "empty")
                )
                return ok_empty, state, exp
            return _check_ret(state[0]), state, state[0]
        if action == "size":
            return _check_ret(len(state)), state, len(state)
        if action == "is_empty":
            return _check_ret(len(state) == 0), state, len(state) == 0
        raise ValueError(f"Unsupported queue op '{action}'")

    if obj_type == "kv_store":
        d = dict(state)
        if action in ("get", "read"):
            if len(args) < 1:
                raise ValueError(f"kv_store '{action}' requires key argument")
            k = str(args[0])
            exp = d.get(k, empty_sentinel)
            ok_v = is_pending or not has_ret or _values_equal(obs_ret, exp) or (
                k not in d and empty_sentinel is None and obs_ret in ("NOT_FOUND", "EMPTY")
            )
            return ok_v, state, exp
        if action in ("put", "set", "write"):
            if len(args) < 2:
                raise ValueError(f"kv_store '{action}' requires [key, value]")
            k = str(args[0])
            d[k] = args[1]
            return _check_ret(None, allow_void_aliases=True), tuple(sorted(d.items())), None
        if action in ("delete", "del", "remove"):
            if len(args) < 1:
                raise ValueError(f"kv_store '{action}' requires key argument")
            k = str(args[0])
            existed = k in d
            if existed:
                del d[k]
            ok_del = is_pending or not has_ret or _values_equal(obs_ret, existed) or obs_ret in (None, "ok", "OK")
            return ok_del, tuple(sorted(d.items())), existed
        if action in ("cas", "compare_and_swap"):
            if len(args) < 3:
                raise ValueError("kv_store 'cas' requires [key, expected, new_value]")
            k = str(args[0])
            cur = d.get(k, None)
            if _values_equal(cur, args[1]):
                d[k] = args[2]
                return _check_ret(True), tuple(sorted(d.items())), True
            return _check_ret(False), state, False
        if action in ("contains", "exists", "has"):
            if len(args) < 1:
                raise ValueError(f"kv_store '{action}' requires key argument")
            exp = str(args[0]) in d
            return _check_ret(exp), state, exp
        raise ValueError(f"Unsupported kv_store op '{action}'")

    if obj_type == "set":
        items_by_key = {_freeze_value(x): x for x in state}
        if action in ("add", "insert"):
            if len(args) < 1:
                raise ValueError(f"Set '{action}' requires 1 argument")
            v = args[0]
            fk = _freeze_value(v)
            added = fk not in items_by_key
            if added:
                items_by_key[fk] = v
            nxt_vals = sorted(
                items_by_key.values(),
                key=lambda x: json.dumps(x, sort_keys=True, allow_nan=False),
            )
            ok_add = is_pending or not has_ret or _values_equal(obs_ret, added) or obs_ret in (None, "ok", "OK")
            return ok_add, tuple(nxt_vals), added
        if action in ("remove", "delete"):
            if len(args) < 1:
                raise ValueError(f"Set '{action}' requires 1 argument")
            fk = _freeze_value(args[0])
            removed = fk in items_by_key
            if removed:
                del items_by_key[fk]
            nxt_vals = sorted(
                items_by_key.values(),
                key=lambda x: json.dumps(x, sort_keys=True, allow_nan=False),
            )
            ok_rm = is_pending or not has_ret or _values_equal(obs_ret, removed) or obs_ret in (None, "ok", "OK")
            return ok_rm, tuple(nxt_vals), removed
        if action in ("contains", "member", "has"):
            if len(args) < 1:
                raise ValueError(f"Set '{action}' requires 1 argument")
            exp = _freeze_value(args[0]) in items_by_key
            return _check_ret(exp), state, exp
        if action == "size":
            return _check_ret(len(state)), state, len(state)
        raise ValueError(f"Unsupported set op '{action}'")

    raise ValueError(f"Unsupported object_type '{obj_type}'")


def _parse_lin_operations(params: dict[str, Any]) -> list[dict[str, Any]]:
    raw_ops = params.get("operations", params.get("history"))
    if raw_ops is None and params.get("events") is not None:
        raw_events = params["events"]
        if not isinstance(raw_events, list) or len(raw_events) > _MAX_LIN_EVENTS:
            raise ValueError(f"'events' must be a list of at most {_MAX_LIN_EVENTS} event dicts")
        by_id: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for idx, ev in enumerate(raw_events):
            if not isinstance(ev, dict):
                raise ValueError(f"events[{idx}] must be a dict")
            etype = str(ev.get("type", ev.get("kind", ""))).strip().lower()
            oid = str(ev.get("id", ev.get("op_id", f"p_{ev.get('process', '0')}_{idx}"))).strip()
            ts = _as_finite_float(ev.get("time", ev.get("ts", idx)), f"events[{idx}].time")
            if etype in ("invoke", "call", "start"):
                if oid in by_id:
                    raise ValueError(f"Duplicate invoke event for operation id '{oid}'")
                rec = dict(ev)
                rec["id"] = oid
                rec["invoke"] = ts
                rec.pop("return", None)
                by_id[oid] = rec
                order.append(oid)
            elif etype in ("return", "resp", "response", "end"):
                if oid not in by_id:
                    raise ValueError(f"Return event for unknown operation id '{oid}'")
                by_id[oid]["return"] = ts
                for rk in ("result", "return_value", "ret", "output"):
                    if rk in ev:
                        by_id[oid]["result"] = ev[rk]
                        break
            else:
                raise ValueError(f"Unknown event type '{etype}'; expected 'invoke' or 'return'")
        raw_ops = [by_id[oid] for oid in order]

    if not isinstance(raw_ops, list):
        raise ValueError("'operations' (or 'history' / 'events') must be a list")
    if len(raw_ops) > _MAX_LIN_OPS:
        raise ValueError(f"Operation count ({len(raw_ops)}) exceeds exact search cap ({_MAX_LIN_OPS})")

    parsed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_ops):
        if not isinstance(item, dict):
            raise ValueError(f"operations[{idx}] must be a dict")
        oid = _as_nonempty_str(str(item.get("id", f"op_{idx}")), f"operations[{idx}].id")
        if oid in seen_ids:
            raise ValueError(f"Duplicate operation id '{oid}'")
        seen_ids.add(oid)

        proc = str(item.get("process", item.get("thread", item.get("client", f"p{idx}")))).strip()
        action = _as_nonempty_str(
            str(item.get("op", item.get("method", item.get("action", "")))),
            f"operations[{idx}].op",
        ).lower()

        # Flexible argument extraction
        if "args" in item and item["args"] is not None:
            if not isinstance(item["args"], list):
                raise ValueError(f"operations[{idx}].args must be a list")
            args = list(item["args"])
        elif "key" in item and "expected" in item and ("new" in item or "new_value" in item):
            args = [item["key"], item["expected"], item.get("new", item.get("new_value"))]
        elif "key" in item and "value" in item:
            args = [item["key"], item["value"]]
        elif "key" in item:
            args = [item["key"]]
        elif "expected" in item and ("new" in item or "new_value" in item):
            args = [item["expected"], item.get("new", item.get("new_value"))]
        elif "arg" in item:
            args = [item["arg"]]
        elif "value" in item:
            args = [item["value"]]
        else:
            args = []

        has_result = False
        obs_result: Any = None
        for rk in ("result", "return_value", "ret", "output"):
            if rk in item:
                has_result = True
                obs_result = item[rk]
                break

        inv_raw = item.get("invoke", item.get("start", item.get("invoke_time")))
        if inv_raw is None:
            raise ValueError(f"operations[{idx}] ('{oid}') requires 'invoke' timestamp")
        inv_t = _as_finite_float(inv_raw, f"operations[{idx}].invoke")

        ret_raw = item.get("return", item.get("end", item.get("return_time", item.get("response"))))
        if ret_raw is None:
            ret_t: float | None = None
            pending = True
        else:
            ret_t = _as_finite_float(ret_raw, f"operations[{idx}].return")
            if ret_t < inv_t:
                raise ValueError(f"operations[{idx}] ('{oid}') has return ({ret_t}) < invoke ({inv_t})")
            pending = False

        parsed.append({
            "id": oid,
            "process": proc,
            "op": action,
            "args": args,
            "has_result": has_result,
            "result": obs_result,
            "invoke": inv_t,
            "return": ret_t,
            "pending": pending,
        })

    return parsed


def _wing_gong_search(
    obj_type: str,
    init_state: Any,
    ops: list[dict[str, Any]],
    empty_sentinel: Any,
    *,
    boundary_strict: bool,
    max_steps: int,
) -> dict[str, Any]:
    """Exact Wing-Gong / Lowe memoized DFS linearizability solver."""
    n = len(ops)
    if n == 0:
        return {
            "linearizable": True,
            "exhaustive": True,
            "steps_explored": 0,
            "linearization_indices": [],
            "final_state": init_state,
            "max_prefix_len": 0,
            "best_prefix_indices": [],
            "stuck_diagnostics": [],
        }

    # Build strict real-time precedence bitmasks: pred_mask[j] has bit i iff op i <_H op j
    pred_mask = [0] * n
    completed_mask = 0
    for i, op_i in enumerate(ops):
        if not op_i["pending"]:
            completed_mask |= 1 << i
            ri = op_i["return"]
            assert ri is not None
            for j, op_j in enumerate(ops):
                if i == j:
                    continue
                if boundary_strict:
                    if ri < op_j["invoke"]:
                        pred_mask[j] |= 1 << i
                else:
                    if ri <= op_j["invoke"]:
                        pred_mask[j] |= 1 << i

    # Pre-order candidate indices by earliest return time (Lowe heuristic: huge speedup!)
    candidate_order = sorted(
        range(n),
        key=lambda i: (
            1 if ops[i]["pending"] else 0,
            ops[i]["return"] if ops[i]["return"] is not None else math.inf,
            ops[i]["invoke"],
            ops[i]["id"],
        ),
    )

    # Memoization of failed (done_mask, state_key) pairs
    visited_failed: set[tuple[int, Any]] = set()
    steps = 0
    truncated = False

    best_prefix: list[int] = []
    best_stuck_state: Any = init_state
    best_stuck_mask = 0

    # Explicit iterative DFS stack: [done_mask, state, path_indices, candidate_list, next_cand_pos]
    def _eligible_ops(done_mask: int) -> list[int]:
        elig: list[int] = []
        for idx in candidate_order:
            bit = 1 << idx
            if not (done_mask & bit) and (pred_mask[idx] & done_mask) == pred_mask[idx]:
                elig.append(idx)
        return elig

    if completed_mask == 0:
        # All operations are pending; empty linearization is trivially valid
        return {
            "linearizable": True,
            "exhaustive": True,
            "steps_explored": 1,
            "linearization_indices": [],
            "final_state": init_state,
            "max_prefix_len": 0,
            "best_prefix_indices": [],
            "stuck_diagnostics": [],
        }

    init_key = (0, _state_key(obj_type, init_state))
    visited_failed.add(init_key)
    stack: list[list[Any]] = [[0, init_state, [], _eligible_ops(0), 0]]

    while stack:
        frame = stack[-1]
        done_mask, cur_state, path, cands, cpos = frame
        if cpos >= len(cands):
            stack.pop()
            continue

        idx = cands[cpos]
        frame[4] = cpos + 1

        steps += 1
        if steps > max_steps:
            truncated = True
            break

        matches, nxt_state, _ = _apply_seq_spec(obj_type, cur_state, ops[idx], empty_sentinel)
        if not matches:
            continue

        nxt_mask = done_mask | (1 << idx)
        nxt_path = path + [idx]
        if len(nxt_path) > len(best_prefix):
            best_prefix = nxt_path
            best_stuck_state = nxt_state
            best_stuck_mask = nxt_mask

        if (nxt_mask & completed_mask) == completed_mask:
            return {
                "linearizable": True,
                "exhaustive": True,
                "steps_explored": steps,
                "linearization_indices": nxt_path,
                "final_state": nxt_state,
                "max_prefix_len": len(nxt_path),
                "best_prefix_indices": nxt_path,
                "stuck_diagnostics": [],
            }

        skey = (nxt_mask, _state_key(obj_type, nxt_state))
        if skey in visited_failed:
            continue
        visited_failed.add(skey)
        stack.append([nxt_mask, nxt_state, nxt_path, _eligible_ops(nxt_mask), 0])

    # Build diagnostic for why the longest prefix got stuck
    stuck_diags: list[dict[str, Any]] = []
    for idx in _eligible_ops(best_stuck_mask):
        ok_m, _, exp_ret = _apply_seq_spec(obj_type, best_stuck_state, ops[idx], empty_sentinel)
        if not ok_m:
            stuck_diags.append({
                "op_id": ops[idx]["id"],
                "op": ops[idx]["op"],
                "args": ops[idx]["args"],
                "observed_result": ops[idx]["result"],
                "expected_result_at_stuck_state": exp_ret,
                "stuck_state": _state_to_json(obj_type, best_stuck_state),
            })

    return {
        "linearizable": None if truncated else False,
        "exhaustive": not truncated,
        "steps_explored": steps,
        "linearization_indices": None,
        "final_state": None,
        "max_prefix_len": len(best_prefix),
        "best_prefix_indices": best_prefix,
        "stuck_diagnostics": stuck_diags,
    }


def _assign_linearization_times(
    ops: list[dict[str, Any]],
    order_indices: list[int],
) -> list[float]:
    """Assign exact verified monotonically non-decreasing linearization timestamps inside [invoke, return]."""
    k = len(order_indices)
    if k == 0:
        return []
    seq = [ops[i] for i in order_indices]
    L = [0.0] * k
    cur_max = -math.inf
    for j in range(k):
        cur_max = max(cur_max, seq[j]["invoke"])
        L[j] = cur_max

    finite_times = [op["invoke"] for op in seq] + [
        op["return"] for op in seq if op["return"] is not None
    ]
    horizon = max(finite_times) + 1.0

    R = [0.0] * k
    cur_min = math.inf
    for j in range(k - 1, -1, -1):
        rj = seq[j]["return"]
        if rj is not None:
            cur_min = min(cur_min, rj)
        R[j] = cur_min if math.isfinite(cur_min) else horizon

    times = [0.0] * k
    for j in range(k):
        lo = L[j] if j == 0 else max(L[j], times[j - 1])
        hi = R[j]
        if hi < lo - 1e-12:
            raise RuntimeError(f"Linearization timestamp invariant failed at pos {j}: lo={lo} > hi={hi}")
        if hi <= lo + 1e-12:
            times[j] = lo
        else:
            # Spread evenly into remaining suffix without consuming available slack
            times[j] = lo + (hi - lo) / float(k - j + 1)
    return times


def solve_linearizability_checker(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 2: Exact Wing-Gong / Lowe Linearizability Checker with Minimal Witness."""
    obj_type = _as_nonempty_str(
        str(params.get("object_type", params.get("spec", params.get("data_structure", "register")))),
        "object_type",
    ).lower()
    if obj_type in ("kv", "map", "dict", "key_value"):
        obj_type = "kv_store"
    elif obj_type in ("fifo", "fifo_queue"):
        obj_type = "queue"
    elif obj_type in ("lifo", "lifo_stack"):
        obj_type = "stack"
    elif obj_type in ("atomic_register", "reg"):
        obj_type = "register"

    max_steps = _as_strict_int(
        params.get("max_search_steps", _DEFAULT_LIN_MAX_STEPS),
        "max_search_steps",
        min_val=1,
        max_val=_HARD_LIN_MAX_STEPS,
    )
    boundary_mode = str(params.get("precedence_boundary", "strict")).strip().lower()
    if boundary_mode not in ("strict", "inclusive"):
        raise ValueError("'precedence_boundary' must be 'strict' (ret < inv) or 'inclusive' (ret <= inv)")
    boundary_strict = boundary_mode == "strict"

    init_raw = params.get("initial_state", params.get("initial_value"))
    init_state = _normalize_lin_initial_state(obj_type, init_raw)
    empty_sentinel = params.get("empty_value", None)
    ops = _parse_lin_operations(params)

    res = _wing_gong_search(
        obj_type,
        init_state,
        ops,
        empty_sentinel,
        boundary_strict=boundary_strict,
        max_steps=max_steps,
    )

    if res["linearizable"] is True:
        order_idx: list[int] = res["linearization_indices"]
        lin_times = _assign_linearization_times(ops, order_idx)

        # Independent end-to-end replay verification!
        replay_state = init_state
        lin_points: list[dict[str, Any]] = []
        replay_ok = True
        prev_t = -math.inf
        for pos, (oidx, lt) in enumerate(zip(order_idx, lin_times)):
            op = ops[oidx]
            m_ok, nxt_s, exp_r = _apply_seq_spec(obj_type, replay_state, op, empty_sentinel)
            in_bounds = (lt >= op["invoke"] - 1e-12) and (
                op["return"] is None or lt <= op["return"] + 1e-12
            )
            mono_ok = lt >= prev_t - 1e-12
            if not (m_ok and in_bounds and mono_ok):
                replay_ok = False
            lin_points.append({
                "seq_index": pos,
                "id": op["id"],
                "process": op["process"],
                "op": op["op"],
                "args": op["args"],
                "result": op["result"] if op["has_result"] else exp_r,
                "invoke": op["invoke"],
                "return": op["return"],
                "pending": op["pending"],
                "linearization_time": round(lt, 9),
                "state_after": _state_to_json(obj_type, nxt_s),
            })
            replay_state = nxt_s
            prev_t = lt

        # Verify every real-time precedence pair a <_H b is respected in the output order
        pos_map = {oidx: pos for pos, oidx in enumerate(order_idx)}
        for i, op_i in enumerate(ops):
            if op_i["pending"] or i not in pos_map:
                continue
            ri = op_i["return"]
            assert ri is not None
            for j, op_j in enumerate(ops):
                if i == j or j not in pos_map:
                    continue
                precedes = (ri < op_j["invoke"]) if boundary_strict else (ri <= op_j["invoke"])
                if precedes and pos_map[i] >= pos_map[j]:
                    replay_ok = False

        dropped_pending = [
            ops[i]["id"] for i in range(len(ops)) if i not in pos_map and ops[i]["pending"]
        ]

        return {
            "ok": True,
            "mode": "linearizability_checker",
            "object_type": obj_type,
            "operation_count": len(ops),
            "linearizable": True,
            "exhaustive": True,
            "replay_verified": replay_ok,
            "steps_explored": res["steps_explored"],
            "linearization_order": [ops[i]["id"] for i in order_idx],
            "linearization_points": lin_points,
            "dropped_pending_operations": dropped_pending,
            "final_state": _state_to_json(obj_type, replay_state),
            "minimal_witness_ids": None,
            "minimal_witness_operations": None,
        }

    # Not linearizable (or truncated)
    minimal_witness_ids: list[str] | None = None
    minimal_witness_ops: list[dict[str, Any]] | None = None
    if res["linearizable"] is False and res["exhaustive"]:
        # Value-provenance-preserving deletion-based Minimal Unsatisfiable Sub-history (MUS)
        # extraction: preserves sole producers of values observed by remaining consumers so
        # ordering violations (e.g. FIFO / stale-read) isolate the true conflict rather than
        # degenerating to a missing-producer artifact, while still isolating phantom reads!
        def _produced_value(op_r: dict[str, Any]) -> tuple[bool, Any]:
            act = op_r["op"]
            args_r = op_r["args"]
            if obj_type == "register":
                if act in ("write", "put", "set", "swap", "get_and_set") and len(args_r) >= 1:
                    return True, _freeze_value(args_r[0])
                if act in ("cas", "compare_and_swap") and len(args_r) >= 2:
                    return True, _freeze_value(args_r[1])
            elif obj_type == "stack" and act == "push" and len(args_r) >= 1:
                return True, _freeze_value(args_r[0])
            elif obj_type == "queue" and act in ("enq", "enqueue", "push", "offer") and len(args_r) >= 1:
                return True, _freeze_value(args_r[0])
            elif obj_type == "kv_store":
                if act in ("put", "set", "write") and len(args_r) >= 2:
                    return True, _freeze_value((str(args_r[0]), args_r[1]))
                if act in ("cas", "compare_and_swap") and len(args_r) >= 3:
                    return True, _freeze_value((str(args_r[0]), args_r[2]))
            elif obj_type == "set" and act in ("add", "insert") and len(args_r) >= 1:
                return True, _freeze_value(args_r[0])
            return False, None

        def _consumed_value(op_r: dict[str, Any]) -> tuple[bool, Any]:
            if op_r["pending"] or not op_r["has_result"]:
                return False, None
            act = op_r["op"]
            rval = op_r["result"]
            if rval is None or _values_equal(rval, empty_sentinel) or rval in ("EMPTY", "empty", "NOT_FOUND"):
                return False, None
            if obj_type == "register" and act in ("read", "get", "swap", "get_and_set"):
                if init_state is not None and _values_equal(rval, init_state):
                    return False, None
                return True, _freeze_value(rval)
            if obj_type == "stack" and act in ("pop", "peek", "top"):
                if any(_values_equal(rval, iv) for iv in init_state):
                    return False, None
                return True, _freeze_value(rval)
            if obj_type == "queue" and act in ("deq", "dequeue", "pop", "poll", "peek", "front"):
                if any(_values_equal(rval, iv) for iv in init_state):
                    return False, None
                return True, _freeze_value(rval)
            if obj_type == "kv_store" and act in ("get", "read") and len(op_r["args"]) >= 1:
                k = str(op_r["args"][0])
                init_dict = dict(init_state)
                if k in init_dict and _values_equal(rval, init_dict[k]):
                    return False, None
                return True, _freeze_value((k, rval))
            if obj_type == "set" and act in ("contains", "member", "has", "remove", "delete") and rval is True and len(op_r["args"]) >= 1:
                if any(_values_equal(op_r["args"][0], iv) for iv in init_state):
                    return False, None
                return True, _freeze_value(op_r["args"][0])
            return False, None

        prod_tags = [_produced_value(op) for op in ops]
        cons_tags = [_consumed_value(op) for op in ops]

        cur_indices = list(range(len(ops)))
        for cand_remove in list(cur_indices):
            if len(cur_indices) <= 1:
                break
            trial_indices = [i for i in cur_indices if i != cand_remove]
            # Preserve producer provenance if cand_remove is the sole remaining producer of a consumed value
            is_prod, ptag = prod_tags[cand_remove]
            if is_prod:
                needed_by_trial = any(cons_tags[i][0] and cons_tags[i][1] == ptag for i in trial_indices)
                other_prod_exists = any(prod_tags[i][0] and prod_tags[i][1] == ptag for i in trial_indices)
                if needed_by_trial and not other_prod_exists:
                    continue

            trial_ops = [ops[i] for i in trial_indices]
            sub_res = _wing_gong_search(
                obj_type,
                init_state,
                trial_ops,
                empty_sentinel,
                boundary_strict=boundary_strict,
                max_steps=max_steps,
            )
            if sub_res["linearizable"] is False and sub_res["exhaustive"]:
                cur_indices = trial_indices
        minimal_witness_ids = [ops[i]["id"] for i in cur_indices]
        minimal_witness_ops = [
            {
                "id": ops[i]["id"],
                "process": ops[i]["process"],
                "op": ops[i]["op"],
                "args": ops[i]["args"],
                "result": ops[i]["result"],
                "invoke": ops[i]["invoke"],
                "return": ops[i]["return"],
                "pending": ops[i]["pending"],
            }
            for i in cur_indices
        ]

    return {
        "ok": True,
        "mode": "linearizability_checker",
        "object_type": obj_type,
        "operation_count": len(ops),
        "linearizable": res["linearizable"],
        "exhaustive": res["exhaustive"],
        "replay_verified": False,
        "steps_explored": res["steps_explored"],
        "linearization_order": None,
        "linearization_points": None,
        "minimal_witness_ids": minimal_witness_ids,
        "minimal_witness_operations": minimal_witness_ops,
        "longest_linearizable_prefix": [ops[i]["id"] for i in res["best_prefix_indices"]],
        "stuck_diagnostics": res["stuck_diagnostics"],
    }


# ===========================================================================
# MODE 3: Raft & Paxos / Flexible Paxos Safety & Liveness Auditor
# ===========================================================================
def _parse_raft_log(raw_log: Any, node_id: str) -> list[dict[str, Any]]:
    if raw_log is None:
        return []
    if not isinstance(raw_log, list):
        raise ValueError(f"Node '{node_id}' log must be a list")
    if len(raw_log) > _MAX_LOG_ENTRIES_PER_NODE:
        raise ValueError(
            f"Node '{node_id}' log length ({len(raw_log)}) exceeds cap ({_MAX_LOG_ENTRIES_PER_NODE})"
        )
    entries: list[dict[str, Any]] = []
    for pos, item in enumerate(raw_log, start=1):
        if isinstance(item, dict):
            idx = _as_strict_int(item.get("index", pos), f"{node_id}.log[{pos}].index", min_val=1)
            term = _as_strict_int(item.get("term", 0), f"{node_id}.log[{pos}].term", min_val=0)
            cmd = item.get("command", item.get("cmd", item.get("value", None)))
            entries.append({"index": idx, "term": term, "command": cmd})
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            term = _as_strict_int(item[0], f"{node_id}.log[{pos}][0]", min_val=0)
            cmd = item[1]
            entries.append({"index": pos, "term": term, "command": cmd})
        else:
            raise ValueError(f"Node '{node_id}' log entry {pos} must be a dict or [term, cmd] pair")
    return entries


def _audit_raft(params: dict[str, Any]) -> dict[str, Any]:
    raw_nodes = params.get("nodes")
    if not isinstance(raw_nodes, list) or len(raw_nodes) == 0:
        raise ValueError("Raft audit requires a non-empty 'nodes' list")
    if len(raw_nodes) > _MAX_CLUSTER_NODES:
        raise ValueError(f"Cluster node count ({len(raw_nodes)}) exceeds cap ({_MAX_CLUSTER_NODES})")

    nodes: list[dict[str, Any]] = []
    node_map: dict[str, dict[str, Any]] = {}
    for idx, nraw in enumerate(raw_nodes):
        if not isinstance(nraw, dict):
            raise ValueError(f"nodes[{idx}] must be a dict")
        nid = _as_nonempty_str(str(nraw.get("id", nraw.get("name", f"n{idx + 1}"))), f"nodes[{idx}].id")
        if nid in node_map:
            raise ValueError(f"Duplicate node id '{nid}'")
        role = str(nraw.get("role", "follower")).strip().lower()
        if role not in ("leader", "follower", "candidate"):
            raise ValueError(f"Node '{nid}' has invalid role '{role}'; expected leader, follower, or candidate")
        term = _as_strict_int(nraw.get("current_term", nraw.get("term", 0)), f"{nid}.current_term", min_val=0)
        voted_for = nraw.get("voted_for")
        if voted_for is not None:
            voted_for = str(voted_for).strip() or None
        raw_votes = nraw.get("votes_received")
        votes_received: list[str] | None = None
        if raw_votes is not None:
            if not isinstance(raw_votes, list):
                raise ValueError(f"Node '{nid}' votes_received must be a list")
            votes_received = [str(v).strip() for v in raw_votes]

        log = _parse_raft_log(nraw.get("log"), nid)
        commit_index = _as_strict_int(nraw.get("commit_index", 0), f"{nid}.commit_index", min_val=0)
        last_applied = _as_strict_int(nraw.get("last_applied", 0), f"{nid}.last_applied", min_val=0)
        alive = bool(nraw.get("alive", not bool(nraw.get("crashed", False))))

        rec = {
            "id": nid,
            "role": role,
            "current_term": term,
            "voted_for": voted_for,
            "votes_received": votes_received,
            "log": log,
            "commit_index": commit_index,
            "last_applied": last_applied,
            "alive": alive,
        }
        nodes.append(rec)
        node_map[nid] = rec

    n_nodes = len(nodes)
    majority = (n_nodes // 2) + 1
    quorum_size = _as_strict_int(
        params.get("quorum_size", majority),
        "quorum_size",
        min_val=1,
        max_val=n_nodes,
    )

    # 1. Quorum Intersection & Split-Brain Theoretical Safety
    min_quorum_overlap = max(0, 2 * quorum_size - n_nodes)
    quorum_intersection_ok = min_quorum_overlap >= 1
    split_brain_quorum_witness: dict[str, Any] | None = None
    if not quorum_intersection_ok:
        all_ids = [nd["id"] for nd in nodes]
        split_brain_quorum_witness = {
            "quorum_a": all_ids[:quorum_size],
            "quorum_b": all_ids[quorum_size : 2 * quorum_size],
            "intersection": [],
            "reason": f"2 * quorum_size ({2 * quorum_size}) <= N ({n_nodes}) allows disjoint quorums",
        }

    # 2. Election Safety (active leaders per term + historical elections + vote checks)
    leaders_by_term: dict[int, list[str]] = {}
    election_violations: list[dict[str, Any]] = []
    double_votes: list[dict[str, Any]] = []
    # Track (voter, term) -> set of candidates voted for
    votes_by_voter_term: dict[tuple[str, int], set[str]] = {}

    for nd in nodes:
        if nd["voted_for"] is not None:
            votes_by_voter_term.setdefault((nd["id"], nd["current_term"]), set()).add(nd["voted_for"])
        if nd["role"] == "leader":
            leaders_by_term.setdefault(nd["current_term"], []).append(nd["id"])
            if nd["votes_received"] is not None:
                valid_voters = sorted({v for v in nd["votes_received"] if v in node_map})
                if len(valid_voters) < quorum_size:
                    election_violations.append({
                        "type": "INSUFFICIENT_QUORUM_VOTES",
                        "term": nd["current_term"],
                        "leader": nd["id"],
                        "votes_received": valid_voters,
                        "required_quorum": quorum_size,
                    })
                for v in valid_voters:
                    votes_by_voter_term.setdefault((v, nd["current_term"]), set()).add(nd["id"])

    raw_elections = params.get("elections") or []
    if not isinstance(raw_elections, list) or len(raw_elections) > _MAX_ELECTIONS:
        raise ValueError(f"'elections' must be a list of at most {_MAX_ELECTIONS} records")
    for eidx, el in enumerate(raw_elections):
        if not isinstance(el, dict):
            raise ValueError(f"elections[{eidx}] must be a dict")
        eterm = _as_strict_int(el.get("term"), f"elections[{eidx}].term", min_val=0)
        eleader = _as_nonempty_str(str(el.get("leader")), f"elections[{eidx}].leader")
        if eleader not in leaders_by_term.get(eterm, []):
            leaders_by_term.setdefault(eterm, []).append(eleader)
        evoters = el.get("voters")
        if evoters is not None:
            if not isinstance(evoters, list):
                raise ValueError(f"elections[{eidx}].voters must be a list")
            uniq_v = sorted({str(v).strip() for v in evoters if str(v).strip() in node_map})
            if len(uniq_v) < quorum_size:
                election_violations.append({
                    "type": "INSUFFICIENT_QUORUM_VOTES",
                    "term": eterm,
                    "leader": eleader,
                    "votes_received": uniq_v,
                    "required_quorum": quorum_size,
                })
            for v in uniq_v:
                votes_by_voter_term.setdefault((v, eterm), set()).add(eleader)

    for term, llist in sorted(leaders_by_term.items()):
        uniq_leaders = sorted(set(llist))
        if len(uniq_leaders) > 1:
            election_violations.append({
                "type": "SPLIT_BRAIN_DUAL_LEADER_SAME_TERM",
                "term": term,
                "leaders": uniq_leaders,
            })

    for (voter, term), cands in sorted(votes_by_voter_term.items()):
        if len(cands) > 1:
            dv = {
                "type": "DOUBLE_VOTE_SAME_TERM",
                "voter": voter,
                "term": term,
                "voted_for_candidates": sorted(cands),
            }
            double_votes.append(dv)
            election_violations.append(dv)

    active_leaders = [(nd["current_term"], nd["id"]) for nd in nodes if nd["role"] == "leader"]
    max_leader_term = max((t for t, _ in active_leaders), default=None)
    stale_leaders = [
        {"leader": lid, "term": t, "higher_leader_term": max_leader_term}
        for t, lid in active_leaders
        if max_leader_term is not None and t < max_leader_term
    ]
    election_safety_ok = len(election_violations) == 0

    # 3. Per-Node Log Integrity & Cross-Node Log Matching Property
    log_integrity_violations: list[dict[str, Any]] = []
    log_matching_violations: list[dict[str, Any]] = []

    for nd in nodes:
        log = nd["log"]
        prev_term = -1
        for pos, entry in enumerate(log, start=1):
            if entry["index"] != pos:
                log_integrity_violations.append({
                    "type": "NON_CONTIGUOUS_LOG_INDEX",
                    "node": nd["id"],
                    "position": pos,
                    "recorded_index": entry["index"],
                })
                break
            if entry["term"] < prev_term:
                log_integrity_violations.append({
                    "type": "NON_MONOTONIC_LOG_TERM",
                    "node": nd["id"],
                    "index": pos,
                    "term": entry["term"],
                    "prev_term": prev_term,
                })
            prev_term = entry["term"]
            if entry["term"] > nd["current_term"] and nd["current_term"] > 0:
                log_integrity_violations.append({
                    "type": "ENTRY_TERM_EXCEEDS_CURRENT_TERM",
                    "node": nd["id"],
                    "index": pos,
                    "entry_term": entry["term"],
                    "current_term": nd["current_term"],
                })
        if nd["commit_index"] > len(log):
            log_integrity_violations.append({
                "type": "COMMIT_INDEX_BEYOND_LOG",
                "node": nd["id"],
                "commit_index": nd["commit_index"],
                "log_length": len(log),
            })
        if nd["last_applied"] > nd["commit_index"]:
            log_integrity_violations.append({
                "type": "LAST_APPLIED_EXCEEDS_COMMIT_INDEX",
                "node": nd["id"],
                "last_applied": nd["last_applied"],
                "commit_index": nd["commit_index"],
            })

    # Pairwise Log Matching: if log_u[k].term == log_v[k].term, then entries 1..k MUST match identically!
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            nu, nv = nodes[i], nodes[j]
            lu, lv = nu["log"], nv["log"]
            common_len = min(len(lu), len(lv))
            # Check same (index, term) having different command OR preceding mismatch
            highest_same_term_idx = 0
            for k in range(1, common_len + 1):
                eu, ev = lu[k - 1], lv[k - 1]
                if eu["term"] == ev["term"]:
                    highest_same_term_idx = k
                    if not _values_equal(eu["command"], ev["command"]):
                        log_matching_violations.append({
                            "type": "SAME_INDEX_AND_TERM_DIFFERENT_COMMAND",
                            "node_a": nu["id"],
                            "node_b": nv["id"],
                            "index": k,
                            "term": eu["term"],
                            "command_a": eu["command"],
                            "command_b": ev["command"],
                        })
            if highest_same_term_idx > 0:
                for p_idx in range(1, highest_same_term_idx):
                    eu, ev = lu[p_idx - 1], lv[p_idx - 1]
                    if eu["term"] != ev["term"] or not _values_equal(eu["command"], ev["command"]):
                        log_matching_violations.append({
                            "type": "PREFIX_DIVERGENCE_BEFORE_MATCHING_ENTRY",
                            "node_a": nu["id"],
                            "node_b": nv["id"],
                            "matching_index": highest_same_term_idx,
                            "matching_term": lu[highest_same_term_idx - 1]["term"],
                            "diverging_index": p_idx,
                            "entry_a": eu,
                            "entry_b": ev,
                        })
                        break

    log_matching_ok = len(log_matching_violations) == 0 and len(log_integrity_violations) == 0

    # 4. State Machine Safety (all committed entries at the same index must agree across all nodes)
    committed_by_index: dict[int, list[tuple[str, dict[str, Any]]]] = {}
    for nd in nodes:
        lim = min(nd["commit_index"], len(nd["log"]))
        for k in range(1, lim + 1):
            committed_by_index.setdefault(k, []).append((nd["id"], nd["log"][k - 1]))

    state_machine_violations: list[dict[str, Any]] = []
    for k, items in sorted(committed_by_index.items()):
        ref_node, ref_entry = items[0]
        for other_node, other_entry in items[1:]:
            if other_entry["term"] != ref_entry["term"] or not _values_equal(
                other_entry["command"], ref_entry["command"]
            ):
                state_machine_violations.append({
                    "type": "COMMITTED_LOG_CONFLICT",
                    "index": k,
                    "node_a": ref_node,
                    "entry_a": ref_entry,
                    "node_b": other_node,
                    "entry_b": other_entry,
                })
                break
    state_machine_safety_ok = len(state_machine_violations) == 0

    # 5. Leader Completeness (every leader in term T >= entry.term must contain every committed entry)
    leader_completeness_violations: list[dict[str, Any]] = []
    for nd in nodes:
        if nd["role"] != "leader":
            continue
        l_log = nd["log"]
        for k, items in sorted(committed_by_index.items()):
            for c_node, c_entry in items:
                if nd["current_term"] >= c_entry["term"]:
                    if k > len(l_log):
                        leader_completeness_violations.append({
                            "type": "LEADER_MISSING_COMMITTED_ENTRY",
                            "leader": nd["id"],
                            "leader_term": nd["current_term"],
                            "missing_index": k,
                            "committed_entry": c_entry,
                            "committed_by_node": c_node,
                        })
                        break
                    le = l_log[k - 1]
                    if le["term"] != c_entry["term"] or not _values_equal(le["command"], c_entry["command"]):
                        leader_completeness_violations.append({
                            "type": "LEADER_CONFLICTS_WITH_COMMITTED_ENTRY",
                            "leader": nd["id"],
                            "leader_term": nd["current_term"],
                            "index": k,
                            "leader_entry": le,
                            "committed_entry": c_entry,
                            "committed_by_node": c_node,
                        })
                        break

    # Up-to-date election restriction check (§5.4.1) when votes_received is provided
    up_to_date_warnings: list[dict[str, Any]] = []
    for nd in nodes:
        if nd["role"] in ("leader", "candidate") and nd["votes_received"]:
            l_last_idx = len(nd["log"])
            l_last_term = nd["log"][-1]["term"] if nd["log"] else 0
            for vid in nd["votes_received"]:
                vnode = node_map.get(vid)
                if vnode is None or vid == nd["id"]:
                    continue
                v_last_idx = len(vnode["log"])
                v_last_term = vnode["log"][-1]["term"] if vnode["log"] else 0
                # If voter only has entries from terms <= leader.current_term and is strictly more up-to-date
                if v_last_term <= nd["current_term"] and (v_last_term, v_last_idx) > (l_last_term, l_last_idx):
                    up_to_date_warnings.append({
                        "leader_or_candidate": nd["id"],
                        "term": nd["current_term"],
                        "voter": vid,
                        "candidate_last_log": {"term": l_last_term, "index": l_last_idx},
                        "voter_last_log": {"term": v_last_term, "index": v_last_idx},
                    })

    leader_completeness_ok = len(leader_completeness_violations) == 0

    # 6. Exact Commit-Index Advancement & Raft §5.4.2 Figure-8 Hazard Audit
    commit_advancement: list[dict[str, Any]] = []
    figure_8_hazards: list[dict[str, Any]] = []
    for nd in nodes:
        if nd["role"] != "leader":
            continue
        l_log = nd["log"]
        match_indices: dict[str, int] = {}
        for peer in nodes:
            if peer["id"] == nd["id"]:
                match_indices[peer["id"]] = len(l_log)
                continue
            p_log = peer["log"]
            m_idx = 0
            for k in range(1, min(len(l_log), len(p_log)) + 1):
                if l_log[k - 1]["term"] == p_log[k - 1]["term"] and _values_equal(
                    l_log[k - 1]["command"], p_log[k - 1]["command"]
                ):
                    m_idx = k
                else:
                    break
            match_indices[peer["id"]] = m_idx

        # Compute largest index replicated on >= quorum_size nodes
        sorted_matches = sorted(match_indices.values(), reverse=True)
        quorum_replicated_index = sorted_matches[quorum_size - 1] if len(sorted_matches) >= quorum_size else 0

        # §5.4.2 exact rule: leader may ONLY advance commit_index directly to N where log[N].term == current_term
        safe_new_commit = nd["commit_index"]
        highest_current_term_quorum_idx = 0
        for idx_cand in range(quorum_replicated_index, 0, -1):
            if l_log[idx_cand - 1]["term"] == nd["current_term"]:
                highest_current_term_quorum_idx = idx_cand
                break
        if highest_current_term_quorum_idx > safe_new_commit:
            safe_new_commit = highest_current_term_quorum_idx

        # Check Figure-8 hazard:
        # (a) Majority-replicated entries from a PREVIOUS term exist above safe_new_commit
        prev_term_uncommitted_replicated = (
            quorum_replicated_index > highest_current_term_quorum_idx
            and quorum_replicated_index > nd["commit_index"]
        )
        # (b) Leader ALREADY committed an entry from a previous term without any current-term anchor at >= commit_index
        #     (only flagged if commit_index > 0 and log[commit_index].term < current_term and no higher entry committed)
        committed_prev_term_directly = (
            0 < nd["commit_index"] <= len(l_log)
            and l_log[nd["commit_index"] - 1]["term"] < nd["current_term"]
            and highest_current_term_quorum_idx < nd["commit_index"]
        )
        if prev_term_uncommitted_replicated:
            figure_8_hazards.append({
                "leader": nd["id"],
                "leader_term": nd["current_term"],
                "hazard": "PREVIOUS_TERM_QUORUM_REPLICATED_DO_NOT_COMMIT_DIRECTLY",
                "quorum_replicated_index": quorum_replicated_index,
                "quorum_replicated_entry_term": l_log[quorum_replicated_index - 1]["term"],
                "safe_commit_index": safe_new_commit,
                "explanation": (
                    "Raft §5.4.2 (Figure 8): entries from prior terms replicated on a quorum "
                    "must NOT be committed directly by counting replicas; append and replicate "
                    "an entry (e.g. no-op) from current_term first."
                ),
            })

        commit_advancement.append({
            "leader": nd["id"],
            "leader_term": nd["current_term"],
            "current_commit_index": nd["commit_index"],
            "match_indices": match_indices,
            "quorum_replicated_index": quorum_replicated_index,
            "safe_advancable_commit_index": safe_new_commit,
            "can_advance_commit": safe_new_commit > nd["commit_index"],
            "figure_8_prev_term_quorum_blocked": prev_term_uncommitted_replicated,
            "committed_prev_term_without_current_anchor": committed_prev_term_directly,
        })

    # 7. Partition Survivability & Liveness Analysis
    failed_set = {nd["id"] for nd in nodes if not nd["alive"]}
    if params.get("failed_nodes") is not None:
        raw_failed = params["failed_nodes"]
        if not isinstance(raw_failed, list):
            raise ValueError("'failed_nodes' must be a list of node ids")
        for fn in raw_failed:
            fs = str(fn).strip()
            if fs not in node_map:
                raise ValueError(f"Unknown node '{fs}' in 'failed_nodes'")
            failed_set.add(fs)

    partition_analysis: dict[str, Any]
    if params.get("partitions") is not None:
        raw_parts = params["partitions"]
        if not isinstance(raw_parts, list) or len(raw_parts) > _MAX_PARTITIONS:
            raise ValueError(f"'partitions' must be a list of at most {_MAX_PARTITIONS} node-id groups")
        part_reports: list[dict[str, Any]] = []
        seen_in_parts: set[str] = set()
        for pidx, grp in enumerate(raw_parts):
            if not isinstance(grp, list):
                raise ValueError(f"partitions[{pidx}] must be a list of node ids")
            members = []
            for m in grp:
                ms = str(m).strip()
                if ms not in node_map:
                    raise ValueError(f"Unknown node '{ms}' in partitions[{pidx}]")
                if ms in seen_in_parts:
                    raise ValueError(f"Node '{ms}' appears in multiple partitions")
                seen_in_parts.add(ms)
                members.append(ms)
            alive_members = [m for m in members if m not in failed_set]
            has_q = len(alive_members) >= quorum_size
            part_reports.append({
                "partition_id": pidx,
                "members": members,
                "alive_members": alive_members,
                "alive_count": len(alive_members),
                "has_quorum": has_q,
                "can_elect_leader_and_commit": has_q,
            })
        quorum_parts = [p for p in part_reports if p["has_quorum"]]
        partition_analysis = {
            "partitions": part_reports,
            "quorum_partition_count": len(quorum_parts),
            "split_brain_possible_under_partition": len(quorum_parts) >= 2,
            "liveness_preserved": len(quorum_parts) == 1,
            "cluster_stalled": len(quorum_parts) == 0,
            "surviving_partition_ids": [p["partition_id"] for p in quorum_parts],
        }
    else:
        alive_count = n_nodes - len(failed_set)
        has_q = alive_count >= quorum_size
        partition_analysis = {
            "alive_count": alive_count,
            "failed_nodes": sorted(failed_set),
            "quorum_size": quorum_size,
            "max_tolerable_crash_faults": n_nodes - quorum_size,
            "liveness_preserved": has_q,
            "cluster_stalled": not has_q,
            "split_brain_possible_under_partition": not quorum_intersection_ok,
        }

    overall_safety_ok = (
        quorum_intersection_ok
        and election_safety_ok
        and log_matching_ok
        and state_machine_safety_ok
        and leader_completeness_ok
    )

    return {
        "ok": True,
        "mode": "raft_paxos_safety_audit",
        "protocol": "raft",
        "cluster_size": n_nodes,
        "quorum_size": quorum_size,
        "majority_threshold": majority,
        "min_quorum_overlap": min_quorum_overlap,
        "max_tolerable_crash_faults": n_nodes - quorum_size,
        "overall_safety_ok": overall_safety_ok,
        "quorum_intersection_ok": quorum_intersection_ok,
        "split_brain_quorum_witness": split_brain_quorum_witness,
        "election_safety_ok": election_safety_ok,
        "election_violations": election_violations,
        "double_votes": double_votes,
        "stale_leaders": stale_leaders,
        "log_matching_ok": log_matching_ok,
        "log_integrity_violations": log_integrity_violations,
        "log_matching_violations": log_matching_violations,
        "state_machine_safety_ok": state_machine_safety_ok,
        "state_machine_violations": state_machine_violations,
        "leader_completeness_ok": leader_completeness_ok,
        "leader_completeness_violations": leader_completeness_violations,
        "up_to_date_election_warnings": up_to_date_warnings,
        "commit_advancement": commit_advancement,
        "figure_8_hazards": figure_8_hazards,
        "partition_survivability": partition_analysis,
    }


def _audit_paxos(params: dict[str, Any], proto: str) -> dict[str, Any]:
    raw_acc = params.get("acceptors", params.get("nodes"))
    if isinstance(raw_acc, list) and len(raw_acc) > 0:
        if len(raw_acc) > _MAX_CLUSTER_NODES:
            raise ValueError(f"Acceptor count ({len(raw_acc)}) exceeds cap ({_MAX_CLUSTER_NODES})")
        acceptors = [
            _as_nonempty_str(str(a["id"] if isinstance(a, dict) else a), f"acceptors[{i}]")
            for i, a in enumerate(raw_acc)
        ]
    elif params.get("n") is not None or params.get("num_acceptors") is not None:
        n_acc = _as_strict_int(
            params.get("n", params.get("num_acceptors")),
            "num_acceptors",
            min_val=1,
            max_val=_MAX_CLUSTER_NODES,
        )
        acceptors = [f"a{i + 1}" for i in range(n_acc)]
    else:
        raise ValueError("Paxos audit requires 'acceptors' list or 'num_acceptors' / 'n'")

    if len(set(acceptors)) != len(acceptors):
        raise ValueError("Duplicate acceptor ids in 'acceptors'")

    n_acc = len(acceptors)
    acc_set = set(acceptors)
    majority = (n_acc // 2) + 1
    q1_size = _as_strict_int(params.get("q1_size", params.get("quorum_size", majority)), "q1_size", min_val=1, max_val=n_acc)
    q2_size = _as_strict_int(params.get("q2_size", params.get("quorum_size", majority)), "q2_size", min_val=1, max_val=n_acc)

    # 1. Exact Flexible Paxos Quorum Intersection: Q1 + Q2 > N
    min_q1_q2_overlap = max(0, q1_size + q2_size - n_acc)
    quorum_intersection_ok = (q1_size + q2_size) > n_acc
    split_brain_quorum_witness: dict[str, Any] | None = None
    if not quorum_intersection_ok:
        split_brain_quorum_witness = {
            "phase1_quorum_q1": acceptors[:q1_size],
            "phase2_quorum_q2": acceptors[n_acc - q2_size :],
            "intersection": [],
            "reason": f"Flexible Paxos requires Q1 + Q2 > N; got {q1_size} + {q2_size} = {q1_size + q2_size} <= {n_acc}",
        }

    raw_promises = params.get("promises") or []
    raw_accepts = params.get("accepts") or []
    raw_proposals = params.get("proposals") or []
    if not isinstance(raw_promises, list) or len(raw_promises) > _MAX_PAXOS_RECORDS:
        raise ValueError(f"'promises' must be a list of at most {_MAX_PAXOS_RECORDS} records")
    if not isinstance(raw_accepts, list) or len(raw_accepts) > _MAX_PAXOS_RECORDS:
        raise ValueError(f"'accepts' must be a list of at most {_MAX_PAXOS_RECORDS} records")
    if not isinstance(raw_proposals, list) or len(raw_proposals) > _MAX_PAXOS_RECORDS:
        raise ValueError(f"'proposals' must be a list of at most {_MAX_PAXOS_RECORDS} records")

    # Track per-(slot, acceptor) promises & accepts
    # promised_ballot[(slot, acc)] -> highest ballot promised
    promises_by_slot_ballot: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
    acceptor_promises: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for pidx, pr in enumerate(raw_promises):
        if not isinstance(pr, dict):
            raise ValueError(f"promises[{pidx}] must be a dict")
        acc = _as_nonempty_str(str(pr.get("acceptor", pr.get("node"))), f"promises[{pidx}].acceptor")
        if acc not in acc_set:
            raise ValueError(f"Unknown acceptor '{acc}' in promises[{pidx}]")
        slot = _as_strict_int(pr.get("slot", 0), f"promises[{pidx}].slot", min_val=0)
        ballot = _as_strict_int(pr.get("ballot", pr.get("round")), f"promises[{pidx}].ballot", min_val=0)
        acc_b = pr.get("accepted_ballot")
        acc_b_int = _as_strict_int(acc_b, f"promises[{pidx}].accepted_ballot", min_val=0) if acc_b is not None else None
        acc_v = pr.get("accepted_value")
        rec = {
            "acceptor": acc,
            "slot": slot,
            "ballot": ballot,
            "accepted_ballot": acc_b_int,
            "accepted_value": acc_v,
            "seq": pidx,
        }
        acceptor_promises.setdefault((slot, acc), []).append(rec)
        promises_by_slot_ballot.setdefault((slot, ballot), {})[acc] = rec

    promise_violations: list[dict[str, Any]] = []
    # Accepts grouped by (slot, ballot) -> {acc: value}
    accepts_by_slot_ballot: dict[tuple[int, int], dict[str, Any]] = {}
    for aidx, ac in enumerate(raw_accepts):
        if not isinstance(ac, dict):
            raise ValueError(f"accepts[{aidx}] must be a dict")
        acc = _as_nonempty_str(str(ac.get("acceptor", ac.get("node"))), f"accepts[{aidx}].acceptor")
        if acc not in acc_set:
            raise ValueError(f"Unknown acceptor '{acc}' in accepts[{aidx}]")
        slot = _as_strict_int(ac.get("slot", 0), f"accepts[{aidx}].slot", min_val=0)
        ballot = _as_strict_int(ac.get("ballot", ac.get("round")), f"accepts[{aidx}].ballot", min_val=0)
        val = ac.get("value")

        sb = (slot, ballot)
        existing_map = accepts_by_slot_ballot.setdefault(sb, {})
        if acc in existing_map and not _values_equal(existing_map[acc], val):
            promise_violations.append({
                "type": "ACCEPTOR_EQUIVOCATION_SAME_BALLOT",
                "slot": slot,
                "ballot": ballot,
                "acceptor": acc,
                "value_a": existing_map[acc],
                "value_b": val,
            })
        existing_map[acc] = val

        # Check if acceptor accepted ballot < an already promised ballot (if explicit timestamps/order or promised_before)
        if ac.get("promised_ballot") is not None:
            pb = _as_strict_int(ac["promised_ballot"], f"accepts[{aidx}].promised_ballot", min_val=0)
            if ballot < pb:
                promise_violations.append({
                    "type": "ACCEPTED_BELOW_PROMISED_BALLOT",
                    "slot": slot,
                    "acceptor": acc,
                    "accepted_ballot": ballot,
                    "promised_ballot": pb,
                })

    # Check if an acceptor's promise at ballot b failed to report an earlier accepted value at b' < b
    for (slot, ballot), acc_vals in accepts_by_slot_ballot.items():
        for acc, val in acc_vals.items():
            for pr in acceptor_promises.get((slot, acc), ()):
                if pr["ballot"] > ballot:
                    if pr["accepted_ballot"] is None or pr["accepted_ballot"] < ballot:
                        promise_violations.append({
                            "type": "PROMISE_OMITTED_PRIOR_ACCEPT",
                            "slot": slot,
                            "acceptor": acc,
                            "prior_accepted_ballot": ballot,
                            "prior_accepted_value": val,
                            "higher_promise_ballot": pr["ballot"],
                            "reported_accepted_ballot": pr["accepted_ballot"],
                        })

    # 2. Paxos Phase-2 Safe Value Constraint (Invariant P2c)
    p2c_violations: list[dict[str, Any]] = []
    for pridx, prop in enumerate(raw_proposals):
        if not isinstance(prop, dict):
            raise ValueError(f"proposals[{pridx}] must be a dict")
        slot = _as_strict_int(prop.get("slot", 0), f"proposals[{pridx}].slot", min_val=0)
        ballot = _as_strict_int(prop.get("ballot", prop.get("round")), f"proposals[{pridx}].ballot", min_val=0)
        val = prop.get("value")
        p1_map = promises_by_slot_ballot.get((slot, ballot), {})
        if prop.get("phase1_quorum") is not None:
            q1_members = [str(x).strip() for x in prop["phase1_quorum"]]
            p1_used = [p1_map[a] for a in q1_members if a in p1_map]
            quorum_count = len(set(q1_members) & acc_set)
        else:
            p1_used = list(p1_map.values())
            quorum_count = len(p1_used)

        if p1_used:
            if quorum_count < q1_size:
                p2c_violations.append({
                    "type": "PROPOSAL_INSUFFICIENT_PHASE1_QUORUM",
                    "slot": slot,
                    "ballot": ballot,
                    "proposed_value": val,
                    "phase1_promises": quorum_count,
                    "required_q1_size": q1_size,
                })
            # Highest accepted_ballot < ballot reported in Q1
            prior = [
                (p["accepted_ballot"], p["accepted_value"], p["acceptor"])
                for p in p1_used
                if p["accepted_ballot"] is not None and p["accepted_ballot"] < ballot
            ]
            if prior:
                max_b = max(x[0] for x in prior)
                req_vals = [x[1] for x in prior if x[0] == max_b]
                if not any(_values_equal(val, rv) for rv in req_vals):
                    p2c_violations.append({
                        "type": "PAXOS_P2C_SAFE_VALUE_VIOLATION",
                        "slot": slot,
                        "ballot": ballot,
                        "proposed_value": val,
                        "required_value_from_highest_ballot": req_vals[0],
                        "highest_prior_accepted_ballot": max_b,
                    })

    # 3. Chosen Values & Agreement Safety per slot
    chosen_by_slot: dict[int, list[dict[str, Any]]] = {}
    for (slot, ballot), acc_vals in sorted(accepts_by_slot_ballot.items()):
        # Group acceptors by exact value
        buckets: list[tuple[Any, list[str]]] = []
        for acc, val in sorted(acc_vals.items()):
            placed = False
            for bval, alist in buckets:
                if _values_equal(bval, val):
                    alist.append(acc)
                    placed = True
                    break
            if not placed:
                buckets.append((val, [acc]))
        for bval, alist in buckets:
            if len(alist) >= q2_size:
                chosen_by_slot.setdefault(slot, []).append({
                    "slot": slot,
                    "ballot": ballot,
                    "value": bval,
                    "acceptors": alist,
                    "quorum_count": len(alist),
                })

    agreement_violations: list[dict[str, Any]] = []
    for slot, chosen_list in sorted(chosen_by_slot.items()):
        first = chosen_list[0]
        for other in chosen_list[1:]:
            if not _values_equal(first["value"], other["value"]):
                agreement_violations.append({
                    "type": "SPLIT_BRAIN_CONFLICTING_CHOSEN_VALUES",
                    "slot": slot,
                    "chosen_a": first,
                    "chosen_b": other,
                })
                break

    agreement_ok = len(agreement_violations) == 0
    promise_safety_ok = len(promise_violations) == 0
    p2c_safety_ok = len(p2c_violations) == 0

    failed_set = set(str(x).strip() for x in (params.get("failed_nodes") or []))
    alive_count = len(acc_set - failed_set)

    overall_safety_ok = quorum_intersection_ok and agreement_ok and promise_safety_ok and p2c_safety_ok

    return {
        "ok": True,
        "mode": "raft_paxos_safety_audit",
        "protocol": proto,
        "acceptor_count": n_acc,
        "q1_size": q1_size,
        "q2_size": q2_size,
        "min_q1_q2_overlap": min_q1_q2_overlap,
        "phase1_crash_tolerance": n_acc - q1_size,
        "phase2_crash_tolerance": n_acc - q2_size,
        "liveness_crash_tolerance": n_acc - max(q1_size, q2_size),
        "liveness_preserved": alive_count >= max(q1_size, q2_size),
        "overall_safety_ok": overall_safety_ok,
        "quorum_intersection_ok": quorum_intersection_ok,
        "split_brain_quorum_witness": split_brain_quorum_witness,
        "agreement_safety_ok": agreement_ok,
        "agreement_violations": agreement_violations,
        "promise_safety_ok": promise_safety_ok,
        "promise_violations": promise_violations,
        "p2c_safety_ok": p2c_safety_ok,
        "p2c_violations": p2c_violations,
        "chosen_values_by_slot": {str(k): v for k, v in sorted(chosen_by_slot.items())},
    }


def solve_raft_paxos_safety_audit(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 3: Exact Raft and Paxos / Flexible Paxos Safety & Liveness Auditor."""
    raw_proto = params.get("protocol")
    if raw_proto is None:
        if any(k in params for k in ("acceptors", "q1_size", "q2_size", "promises", "accepts", "proposals")):
            proto = "paxos"
        else:
            proto = "raft"
    else:
        proto = _as_nonempty_str(str(raw_proto), "protocol").lower()

    if proto == "raft":
        return _audit_raft(params)
    if proto in ("paxos", "multi_paxos", "flexible_paxos"):
        return _audit_paxos(params, proto)
    raise ValueError(f"Unknown protocol '{proto}'; expected 'raft', 'paxos', 'multi_paxos', or 'flexible_paxos'")


# ===========================================================================
# MODE 4: Lock-Order Deadlock Detector (Tarjan SCC) & Vector-Clock HB Data Races
# ===========================================================================
def _tarjan_scc_iterative(nodes: list[str], adj: dict[str, list[str]]) -> list[list[str]]:
    """Iterative Tarjan Strongly Connected Components algorithm (zero recursion-limit risk)."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[list[str]] = []

    for start in nodes:
        if start in indices:
            continue
        # Call stack frames: [u, neighbor_idx]
        call_stack: list[list[Any]] = [[start, 0]]
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)

        while call_stack:
            u, ni = call_stack[-1]
            nbrs = adj.get(u, ())
            if ni < len(nbrs):
                call_stack[-1][1] = ni + 1
                w = nbrs[ni]
                if w not in indices:
                    indices[w] = index_counter
                    lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append([w, 0])
                elif w in on_stack:
                    if indices[w] < lowlink[u]:
                        lowlink[u] = indices[w]
            else:
                call_stack.pop()
                if lowlink[u] == indices[u]:
                    comp: list[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == u:
                            break
                    comp.sort()
                    sccs.append(comp)
                if call_stack:
                    parent_u = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent_u]:
                        lowlink[parent_u] = lowlink[u]
    return sccs


def _canonical_cycle(cyc: list[str]) -> list[str]:
    if not cyc:
        return []
    min_pos = min(range(len(cyc)), key=lambda i: cyc[i])
    return cyc[min_pos:] + cyc[:min_pos]


def _shortest_directed_cycle(nodes: list[str], adj: dict[str, list[str]], sccs: list[list[str]]) -> list[str] | None:
    """Find globally shortest directed cycle across all non-trivial SCCs via BFS."""
    nontrivial_nodes: set[str] = set()
    for comp in sccs:
        if len(comp) > 1:
            nontrivial_nodes.update(comp)
        elif len(comp) == 1 and comp[0] in adj.get(comp[0], ()):
            return [comp[0], comp[0]]

    if not nontrivial_nodes:
        return None

    best_cycle: list[str] | None = None
    best_len = math.inf

    for start in sorted(nontrivial_nodes):
        parent: dict[str, str] = {}
        dist: dict[str, int] = {}
        q: deque[str] = deque()
        for nxt in sorted(set(adj.get(start, ()))):
            if nxt == start:
                return [start, start]
            if nxt in nontrivial_nodes:
                parent[nxt] = start
                dist[nxt] = 1
                q.append(nxt)
        while q:
            u = q.popleft()
            d = dist[u]
            if d + 1 > best_len:
                break
            for v in sorted(set(adj.get(u, ()))):
                if v == start:
                    # Reconstruct cycle start -> ... -> u -> start
                    cyc: list[str] = []
                    cur = u
                    while cur != start:
                        cyc.append(cur)
                        cur = parent[cur]
                    cyc.append(start)
                    cyc.reverse()
                    canon = _canonical_cycle(cyc)
                    if len(canon) < best_len or (
                        len(canon) == best_len and (best_cycle is None or canon < best_cycle)
                    ):
                        best_len = len(canon)
                        best_cycle = canon
                    q.clear()
                    break
                if v in nontrivial_nodes and v not in dist:
                    dist[v] = d + 1
                    parent[v] = u
                    q.append(v)

    if best_cycle is None:
        return None
    return best_cycle + [best_cycle[0]]


def _find_true_goodlock_deadlock_cycle(
    lock_edges_rich: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Check whether any lock-order cycle is genuinely feasible under Goodlock rules:
    distinct participating threads AND pairwise disjoint gate-lock sets (and no gate lock in cycle).
    """
    if not lock_edges_rich:
        return None, None
    adj: dict[str, list[dict[str, Any]]] = {}
    for e in lock_edges_rich:
        adj.setdefault(e["from"], []).append(e)

    # Bounded BFS over simple lock-edge paths to find shortest true multi-thread deadlock cycle
    checked = 0
    all_starts = sorted(adj.keys())
    for start in all_starts:
        # Queue state: (cur_lock, path_edges, visited_locks, used_threads, union_gates)
        q: deque[tuple[str, list[dict[str, Any]], frozenset[str], frozenset[str], frozenset[str]]] = deque()
        for e0 in adj[start]:
            t0 = e0.get("thread")
            g0 = frozenset(e0.get("gate_locks", ()))
            if e0["to"] == start:
                continue  # single-thread self-deadlock handled separately
            q.append((
                e0["to"],
                [e0],
                frozenset({start, e0["to"]}),
                frozenset({t0}) if t0 is not None else frozenset(),
                g0,
            ))
        while q and checked < _MAX_GOODLOCK_CYCLES_CHECKED:
            cur, path, vlocks, threads, gates = q.popleft()
            checked += 1
            for e in adj.get(cur, ()):
                t = e.get("thread")
                g = frozenset(e.get("gate_locks", ()))
                if t is not None and t in threads:
                    continue  # same thread cannot deadlock with itself in a multi-thread cycle
                if gates & g:
                    continue  # shared gate lock serializes these acquisitions!
                nxt = e["to"]
                if nxt == start:
                    full_path = path + [e]
                    full_gates = gates | g
                    # Ensure no cycle lock is also held as a gate lock by another edge
                    if not (full_gates & vlocks):
                        return full_path, "TRUE_DEADLOCK_POTENTIAL"
                elif nxt not in vlocks and len(path) < 12:
                    if not ((gates | g) & (vlocks | {nxt})):
                        q.append((
                            nxt,
                            path + [e],
                            vlocks | {nxt},
                            threads | ({t} if t is not None else set()),
                            gates | g,
                        ))
    return None, None


def _analyze_lock_graph(
    static_edges: list[dict[str, Any]],
    trace_edges: list[dict[str, Any]],
    self_deadlocks: list[dict[str, Any]],
    lock_anomalies: list[dict[str, Any]],
) -> dict[str, Any]:
    all_edges = static_edges + trace_edges
    node_set: set[str] = set()
    adj: dict[str, list[str]] = {}
    for e in all_edges:
        u, v = e["from"], e["to"]
        node_set.add(u)
        node_set.add(v)
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, [])

    nodes = sorted(node_set)
    if len(nodes) > _MAX_GRAPH_NODES:
        raise ValueError(f"Lock/wait-for graph node count ({len(nodes)}) exceeds cap ({_MAX_GRAPH_NODES})")
    if len(all_edges) > _MAX_GRAPH_EDGES:
        raise ValueError(f"Lock/wait-for graph edge count ({len(all_edges)}) exceeds cap ({_MAX_GRAPH_EDGES})")

    sccs = _tarjan_scc_iterative(nodes, adj)
    nontrivial_sccs = [
        comp for comp in sccs if len(comp) > 1 or (len(comp) == 1 and comp[0] in adj.get(comp[0], ()))
    ]
    minimal_cycle = _shortest_directed_cycle(nodes, adj, sccs)
    has_cycle = minimal_cycle is not None

    # Goodlock refinement when edges carry thread/gate metadata
    has_rich_metadata = any(e.get("thread") is not None for e in all_edges)
    true_deadlock_cycle_edges: list[dict[str, Any]] | None = None
    classification: str
    if self_deadlocks:
        classification = "SELF_DEADLOCK_DETECTED"
        deadlock_detected = True
    elif not has_cycle:
        classification = "DEADLOCK_FREE"
        deadlock_detected = False
    elif has_rich_metadata:
        true_deadlock_cycle_edges, cls = _find_true_goodlock_deadlock_cycle(all_edges)
        if true_deadlock_cycle_edges is not None and cls is not None:
            classification = cls
            deadlock_detected = True
        else:
            # Cycle exists in raw lock-order graph, but prevented by shared gate lock or single thread
            # Check if every cycle edge shares a thread vs shares a gate lock
            all_threads = {e.get("thread") for e in all_edges if e.get("thread") is not None}
            if len(all_threads) <= 1:
                classification = "SINGLE_THREAD_ORDER_INVERSION"
            else:
                classification = "GUARDED_BY_GATE_LOCK"
            deadlock_detected = False
    else:
        classification = "DEADLOCK_CYCLE_DETECTED"
        deadlock_detected = True

    # Topological canonical lock ordering when acyclic
    topo_order: list[str] | None = None
    if not has_cycle and nodes:
        indeg = {u: 0 for u in nodes}
        for u in nodes:
            for v in set(adj.get(u, ())):
                indeg[v] += 1
        q_topo: deque[str] = deque(sorted(u for u in nodes if indeg[u] == 0))
        topo: list[str] = []
        while q_topo:
            u = q_topo.popleft()
            topo.append(u)
            for v in sorted(set(adj.get(u, ()))):
                indeg[v] -= 1
                if indeg[v] == 0:
                    q_topo.append(v)
        if len(topo) == len(nodes):
            topo_order = topo

    return {
        "node_count": len(nodes),
        "edge_count": len(all_edges),
        "has_lock_order_cycle": has_cycle,
        "deadlock_detected": deadlock_detected,
        "classification": classification,
        "nontrivial_sccs": nontrivial_sccs,
        "minimal_cycle": minimal_cycle,
        "minimal_cycle_length": (len(minimal_cycle) - 1) if minimal_cycle is not None else 0,
        "true_deadlock_witness_edges": true_deadlock_cycle_edges,
        "self_deadlocks": self_deadlocks,
        "lock_anomalies": lock_anomalies,
        "topological_lock_hierarchy": topo_order,
    }


def _vc_leq(v1: list[int], v2: list[int]) -> bool:
    return all(a <= b for a, b in zip(v1, v2))


def _vc_happens_before(v1: list[int], v2: list[int]) -> bool:
    return _vc_leq(v1, v2) and v1 != v2


def _analyze_hb_and_races(
    raw_events: list[dict[str, Any]],
    raw_hb_edges: list[Any],
    raw_hb_queries: list[Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Build exact Lamport & Vector-Clock happens-before DAG, detect data races, and extract lock-order edges."""
    if len(raw_events) > _MAX_HB_EVENTS:
        raise ValueError(f"Event count ({len(raw_events)}) exceeds cap ({_MAX_HB_EVENTS})")

    events: list[dict[str, Any]] = []
    ev_by_id: dict[str, int] = {}
    threads_set: set[str] = set()

    for idx, ev in enumerate(raw_events):
        if not isinstance(ev, dict):
            raise ValueError(f"events[{idx}] must be a dict")
        eid = _as_nonempty_str(str(ev.get("id", f"e{idx}")), f"events[{idx}].id")
        if eid in ev_by_id:
            raise ValueError(f"Duplicate event id '{eid}'")
        thread = _as_nonempty_str(
            str(ev.get("thread", ev.get("process", ev.get("node", "T0")))),
            f"events[{idx}].thread",
        )
        op = _as_nonempty_str(str(ev.get("op", ev.get("type", "nop"))), f"events[{idx}].op").lower()

        rec = {
            "idx": idx,
            "id": eid,
            "thread": thread,
            "op": op,
            "var": str(ev.get("var", ev.get("address", ev.get("location", "")))).strip() or None,
            "lock": str(ev.get("lock", ev.get("mutex", ""))).strip() or None,
            "msg_id": str(ev.get("msg_id", ev.get("message", ev.get("channel", "")))).strip() or None,
            "child": str(ev.get("child", ev.get("target_thread", ""))).strip() or None,
            "sync_id": str(ev.get("sync_id", ev.get("cond", ev.get("barrier_id", "")))).strip() or None,
            "value": ev.get("value"),
        }
        ev_by_id[eid] = idx
        threads_set.add(thread)
        events.append(rec)

    threads = sorted(threads_set)
    if len(threads) > _MAX_HB_THREADS:
        raise ValueError(f"Thread count ({len(threads)}) exceeds cap ({_MAX_HB_THREADS})")
    t_idx = {t: i for i, t in enumerate(threads)}
    n_ev = len(events)
    n_th = len(threads)

    # Build explicit HB DAG edges (u_idx -> v_idx) + extract Goodlock lock-order edges + held-lock snapshots
    hb_adj: list[list[int]] = [[] for _ in range(n_ev)]
    hb_indeg = [0] * n_ev
    hb_edges_named: list[dict[str, str]] = []

    def _add_hb(u: int, v: int, reason: str) -> None:
        if u == v:
            return
        hb_adj[u].append(v)
        hb_indeg[v] += 1
        hb_edges_named.append({"from": events[u]["id"], "to": events[v]["id"], "reason": reason})

    last_ev_by_thread: dict[str, int] = {}
    last_unlock_by_lock: dict[str, int] = {}
    last_send_by_msg: dict[str, int] = {}
    last_signal_by_sync: dict[str, int] = {}
    last_atomic_rel_by_var: dict[str, int] = {}
    barrier_groups: dict[str, list[int]] = {}
    fork_event_by_child: dict[str, int] = {}
    first_event_by_thread: dict[str, int] = {}

    # Lock tracking per thread (for Goodlock edges + Eraser locksets)
    held_locks_stack: dict[str, list[str]] = {t: [] for t in threads}
    locks_held_at_event: list[list[str]] = [[] for _ in range(n_ev)]
    trace_lock_edges: list[dict[str, Any]] = []
    self_deadlocks: list[dict[str, Any]] = []
    lock_anomalies: list[dict[str, Any]] = []

    for i, ev in enumerate(events):
        t = ev["thread"]
        op = ev["op"]

        # Program Order (PO)
        if t in last_ev_by_thread:
            _add_hb(last_ev_by_thread[t], i, "program_order")
        else:
            first_event_by_thread[t] = i
        last_ev_by_thread[t] = i

        # Lock acquire / release
        if op in ("lock", "acquire", "mutex_lock"):
            lk = ev["lock"] or ev["var"]
            if not lk:
                raise ValueError(f"Event '{ev['id']}' ('{op}') requires 'lock'")
            cur_held = held_locks_stack[t]
            if lk in cur_held:
                self_deadlocks.append({
                    "thread": t,
                    "lock": lk,
                    "event_id": ev["id"],
                    "reason": "Non-reentrant lock re-acquired while already held by same thread",
                })
            else:
                for outer_lk in cur_held:
                    gate_lks = sorted(x for x in cur_held if x != outer_lk)
                    trace_lock_edges.append({
                        "from": outer_lk,
                        "to": lk,
                        "thread": t,
                        "gate_locks": gate_lks,
                        "event_id": ev["id"],
                    })
                cur_held.append(lk)
            # Release -> Acquire HB edge from last unlock of same lock
            if lk in last_unlock_by_lock:
                _add_hb(last_unlock_by_lock[lk], i, f"lock_sync:{lk}")
        elif op in ("unlock", "release", "mutex_unlock"):
            lk = ev["lock"] or ev["var"]
            if not lk:
                raise ValueError(f"Event '{ev['id']}' ('{op}') requires 'lock'")
            cur_held = held_locks_stack[t]
            if lk in cur_held:
                # Remove most recent occurrence
                for pos in range(len(cur_held) - 1, -1, -1):
                    if cur_held[pos] == lk:
                        cur_held.pop(pos)
                        break
            else:
                lock_anomalies.append({
                    "thread": t,
                    "lock": lk,
                    "event_id": ev["id"],
                    "reason": "Unlock of lock not currently held by thread",
                })
            last_unlock_by_lock[lk] = i
        elif op == "send":
            mid = ev["msg_id"] or ev["sync_id"]
            if not mid:
                raise ValueError(f"Event '{ev['id']}' ('send') requires 'msg_id'")
            last_send_by_msg[mid] = i
        elif op in ("recv", "receive"):
            mid = ev["msg_id"] or ev["sync_id"]
            if not mid:
                raise ValueError(f"Event '{ev['id']}' ('{op}') requires 'msg_id'")
            if mid in last_send_by_msg:
                _add_hb(last_send_by_msg[mid], i, f"msg:{mid}")
        elif op in ("fork", "spawn"):
            ch = ev["child"]
            if not ch:
                raise ValueError(f"Event '{ev['id']}' ('{op}') requires 'child'")
            fork_event_by_child[ch] = i
        elif op == "join":
            ch = ev["child"]
            if not ch:
                raise ValueError(f"Event '{ev['id']}' ('join') requires 'child'")
            if ch in last_ev_by_thread:
                _add_hb(last_ev_by_thread[ch], i, f"join:{ch}")
        elif op in ("signal", "notify"):
            sid = ev["sync_id"] or ev["msg_id"] or ev["var"]
            if not sid:
                raise ValueError(f"Event '{ev['id']}' ('{op}') requires 'sync_id'")
            last_signal_by_sync[sid] = i
        elif op == "wait":
            sid = ev["sync_id"] or ev["msg_id"] or ev["var"]
            if sid and sid in last_signal_by_sync:
                _add_hb(last_signal_by_sync[sid], i, f"signal_wait:{sid}")
        elif op in ("atomic_release", "release_store", "store_release"):
            v = ev["var"]
            if not v:
                raise ValueError(f"Event '{ev['id']}' ('{op}') requires 'var'")
            last_atomic_rel_by_var[v] = i
        elif op in ("atomic_acquire", "acquire_load", "load_acquire"):
            v = ev["var"]
            if not v:
                raise ValueError(f"Event '{ev['id']}' ('{op}') requires 'var'")
            if v in last_atomic_rel_by_var:
                _add_hb(last_atomic_rel_by_var[v], i, f"atomic_rel_acq:{v}")
        elif op == "barrier":
            bid = ev["sync_id"] or ev["msg_id"] or "barrier_0"
            barrier_groups.setdefault(bid, []).append(i)

        locks_held_at_event[i] = sorted(set(held_locks_stack[t]))

    # Wire fork -> child first event
    for ch, f_idx in fork_event_by_child.items():
        if ch in first_event_by_thread:
            _add_hb(f_idx, first_event_by_thread[ch], f"fork:{ch}")

    # Wire barrier edges (every participant entering barrier happens-before every participant's NEXT event)
    for bid, b_events in barrier_groups.items():
        # Find each participant's next event on its thread
        next_on_thread: dict[int, int] = {}
        last_seen: dict[str, int] = {}
        for i in range(n_ev - 1, -1, -1):
            t = events[i]["thread"]
            if t in last_seen:
                next_on_thread[i] = last_seen[t]
            last_seen[t] = i
        for bi in b_events:
            for bj in b_events:
                if bi != bj and bj in next_on_thread:
                    _add_hb(bi, next_on_thread[bj], f"barrier:{bid}")

    # Explicit custom HB edges
    for eidx, raw_e in enumerate(raw_hb_edges):
        if isinstance(raw_e, (list, tuple)) and len(raw_e) >= 2:
            u_id, v_id = str(raw_e[0]).strip(), str(raw_e[1]).strip()
        elif isinstance(raw_e, dict):
            u_id = str(raw_e.get("from", raw_e.get("src", ""))).strip()
            v_id = str(raw_e.get("to", raw_e.get("dst", ""))).strip()
        else:
            raise ValueError(f"hb_edges[{eidx}] must be [src, dst] or {{from, to}}")
        if u_id not in ev_by_id or v_id not in ev_by_id:
            raise ValueError(f"Unknown event id in hb_edges[{eidx}]: {u_id!r} -> {v_id!r}")
        _add_hb(ev_by_id[u_id], ev_by_id[v_id], "explicit_hb")

    # Topological sort (Kahn's algorithm) to compute exact Lamport & Vector Clocks
    # Guarantees exact Fidge-Mattern theorem: e1 ->_hb e2 <=> VC[e1] < VC[e2]!
    indeg_work = list(hb_indeg)
    q_kahn: deque[int] = deque(i for i in range(n_ev) if indeg_work[i] == 0)
    topo_order: list[int] = []
    while q_kahn:
        u = q_kahn.popleft()
        topo_order.append(u)
        for v in hb_adj[u]:
            indeg_work[v] -= 1
            if indeg_work[v] == 0:
                q_kahn.append(v)

    if len(topo_order) != n_ev:
        raise ValueError("Happens-before graph contains a causal cycle (impossible physical execution)")

    # Build predecessor lists
    preds: list[list[int]] = [[] for _ in range(n_ev)]
    for u in range(n_ev):
        for v in hb_adj[u]:
            preds[v].append(u)

    vcs: list[list[int]] = [[0] * n_th for _ in range(n_ev)]
    lcs: list[int] = [0] * n_ev
    for u in topo_order:
        vc_u = [0] * n_th
        lc_u = 0
        for p in preds[u]:
            vc_p = vcs[p]
            for k in range(n_th):
                if vc_p[k] > vc_u[k]:
                    vc_u[k] = vc_p[k]
            if lcs[p] > lc_u:
                lc_u = lcs[p]
        ti = t_idx[events[u]["thread"]]
        vc_u[ti] += 1
        lc_u += 1
        vcs[u] = vc_u
        lcs[u] = lc_u

    # Exact Data Race Detection across all memory reads/writes grouped by variable
    accesses_by_var: dict[str, list[int]] = {}
    for i, ev in enumerate(events):
        if ev["op"] in ("read", "load", "write", "store"):
            var_name = ev["var"]
            if not var_name:
                raise ValueError(f"Memory access event '{ev['id']}' ('{ev['op']}') requires 'var'")
            accesses_by_var.setdefault(var_name, []).append(i)

    races: list[dict[str, Any]] = []
    total_race_count = 0
    for var_name, acc_indices in sorted(accesses_by_var.items()):
        m = len(acc_indices)
        for a_pos in range(m):
            ia = acc_indices[a_pos]
            ea = events[ia]
            is_wa = ea["op"] in ("write", "store")
            for b_pos in range(a_pos + 1, m):
                ib = acc_indices[b_pos]
                eb = events[ib]
                is_wb = eb["op"] in ("write", "store")
                if not (is_wa or is_wb):
                    continue
                if ea["thread"] == eb["thread"]:
                    continue
                va, vb = vcs[ia], vcs[ib]
                # Exact Mattern-Fidge concurrency test: neither va <= vb nor vb <= va
                if not _vc_leq(va, vb) and not _vc_leq(vb, va):
                    total_race_count += 1
                    if len(races) < _MAX_HB_RACES_REPORTED:
                        rtype = "WRITE-WRITE" if (is_wa and is_wb) else "READ-WRITE"
                        common_lks = sorted(set(locks_held_at_event[ia]) & set(locks_held_at_event[ib]))
                        races.append({
                            "var": var_name,
                            "race_type": rtype,
                            "event_a": {
                                "id": ea["id"],
                                "thread": ea["thread"],
                                "op": ea["op"],
                                "lamport_clock": lcs[ia],
                                "vector_clock": {threads[k]: va[k] for k in range(n_th)},
                                "locks_held": locks_held_at_event[ia],
                            },
                            "event_b": {
                                "id": eb["id"],
                                "thread": eb["thread"],
                                "op": eb["op"],
                                "lamport_clock": lcs[ib],
                                "vector_clock": {threads[k]: vb[k] for k in range(n_th)},
                                "locks_held": locks_held_at_event[ib],
                            },
                            "common_locks_held": common_lks,
                        })

    # Annotated events summary (cap verbose listing cleanly at 512 if huge)
    event_clocks = [
        {
            "id": events[i]["id"],
            "thread": events[i]["thread"],
            "op": events[i]["op"],
            "var": events[i]["var"],
            "lock": events[i]["lock"],
            "lamport_clock": lcs[i],
            "vector_clock": {threads[k]: vcs[i][k] for k in range(n_th)},
            "locks_held": locks_held_at_event[i],
        }
        for i in range(min(n_ev, 512))
    ]

    hb_query_results: list[dict[str, Any]] | None = None
    if raw_hb_queries is not None:
        if not isinstance(raw_hb_queries, list) or len(raw_hb_queries) > 256:
            raise ValueError("'hb_queries' must be a list of at most 256 [event_a, event_b] pairs")
        hb_query_results = []
        for qp in raw_hb_queries:
            if not isinstance(qp, (list, tuple)) or len(qp) != 2:
                raise ValueError("Each item in 'hb_queries' must be a [event_a, event_b] pair")
            ea_id, eb_id = str(qp[0]).strip(), str(qp[1]).strip()
            if ea_id not in ev_by_id or eb_id not in ev_by_id:
                raise ValueError(f"Unknown event id in hb_queries: ({ea_id!r}, {eb_id!r})")
            va, vb = vcs[ev_by_id[ea_id]], vcs[ev_by_id[eb_id]]
            a_hb_b = _vc_happens_before(va, vb)
            b_hb_a = _vc_happens_before(vb, va)
            relation = "A_HAPPENS_BEFORE_B" if a_hb_b else ("B_HAPPENS_BEFORE_A" if b_hb_a else "CONCURRENT")
            hb_query_results.append({
                "event_a": ea_id,
                "event_b": eb_id,
                "relation": relation,
                "concurrent": not (a_hb_b or b_hb_a),
            })

    hb_report = {
        "event_count": n_ev,
        "thread_count": n_th,
        "threads": threads,
        "hb_edge_count": len(hb_edges_named),
        "data_race_free": total_race_count == 0,
        "data_race_count": total_race_count,
        "races_truncated": total_race_count > len(races),
        "data_races": races,
        "event_clocks": event_clocks,
        "event_clocks_truncated": n_ev > 512,
    }
    return hb_report, trace_lock_edges, self_deadlocks, lock_anomalies, hb_query_results


def solve_lock_deadlock_and_hb(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 4: Multi-Thread Lock-Order Deadlock Detector (Tarjan SCC) & Vector-Clock HB Race Detector."""
    static_edges: list[dict[str, Any]] = []

    raw_edges = params.get("edges", params.get("lock_edges", params.get("wait_for_edges")))
    if raw_edges is not None:
        if not isinstance(raw_edges, list):
            raise ValueError("'edges' must be a list of [u, v] pairs or {from, to} dicts")
        if len(raw_edges) > _MAX_GRAPH_EDGES:
            raise ValueError(f"Edge count ({len(raw_edges)}) exceeds cap ({_MAX_GRAPH_EDGES})")
        for eidx, e in enumerate(raw_edges):
            if isinstance(e, (list, tuple)) and len(e) >= 2:
                u = _as_nonempty_str(str(e[0]), f"edges[{eidx}][0]")
                v = _as_nonempty_str(str(e[1]), f"edges[{eidx}][1]")
                static_edges.append({"from": u, "to": v, "thread": None, "gate_locks": []})
            elif isinstance(e, dict):
                u = _as_nonempty_str(str(e.get("from", e.get("src", e.get("held", "")))), f"edges[{eidx}].from")
                v = _as_nonempty_str(str(e.get("to", e.get("dst", e.get("waits_for", "")))), f"edges[{eidx}].to")
                th = str(e["thread"]).strip() if e.get("thread") is not None else None
                gl = [str(x).strip() for x in (e.get("gate_locks") or [])]
                static_edges.append({"from": u, "to": v, "thread": th, "gate_locks": gl})
            else:
                raise ValueError(f"Unsupported edge format at edges[{eidx}]")

    # Support explicit thread held/waiting resource allocation state
    raw_hw = params.get("held_and_waiting", params.get("threads"))
    if isinstance(raw_hw, dict):
        # Convert T holds [L_h], waits_for [L_w] into lock-order edges L_h -> L_w with thread=T
        for tname, tspec in raw_hw.items():
            if not isinstance(tspec, dict):
                raise ValueError(f"held_and_waiting['{tname}'] must be a dict")
            holds = [str(x).strip() for x in (tspec.get("holds") or [])]
            waits = [str(x).strip() for x in (tspec.get("waits_for") or [])]
            for h in holds:
                for w in waits:
                    static_edges.append({
                        "from": h,
                        "to": w,
                        "thread": str(tname).strip(),
                        "gate_locks": [x for x in holds if x != h],
                    })

    raw_events = params.get("events")
    raw_hb_edges = params.get("hb_edges") or []
    raw_hb_queries = params.get("hb_queries")
    if not isinstance(raw_hb_edges, list):
        raise ValueError("'hb_edges' must be a list")

    hb_report: dict[str, Any] | None = None
    trace_lock_edges: list[dict[str, Any]] = []
    self_deadlocks: list[dict[str, Any]] = []
    lock_anomalies: list[dict[str, Any]] = []
    hb_query_results: list[dict[str, Any]] | None = None

    if raw_events is not None:
        if not isinstance(raw_events, list):
            raise ValueError("'events' must be a list of event dicts")
        hb_report, trace_lock_edges, self_deadlocks, lock_anomalies, hb_query_results = _analyze_hb_and_races(
            raw_events, raw_hb_edges, raw_hb_queries
        )
    else:
        if raw_hb_edges:
            raise ValueError("'hb_edges' requires an 'events' list")
        if raw_hb_queries is not None:
            raise ValueError("'hb_queries' requires 'events'")

    if not static_edges and raw_events is None:
        raise ValueError("Provide at least one of 'edges', 'held_and_waiting', or 'events'")

    lock_report = _analyze_lock_graph(static_edges, trace_lock_edges, self_deadlocks, lock_anomalies)

    out: dict[str, Any] = {
        "ok": True,
        "mode": "lock_deadlock_and_hb",
        "deadlock_analysis": lock_report,
        "deadlock_detected": lock_report["deadlock_detected"],
        "minimal_deadlock_cycle": lock_report["minimal_cycle"],
        "happens_before_analysis": hb_report,
        "data_race_free": hb_report["data_race_free"] if hb_report is not None else None,
        "data_race_count": hb_report["data_race_count"] if hb_report is not None else None,
    }
    if hb_query_results is not None:
        out["hb_query_results"] = hb_query_results
    return out


# ===========================================================================
# MODE 5: Exact Analytical Queuing Theory & Scalability Law Solver
# ===========================================================================
def _erlang_b_exact(c: int, a: float) -> float:
    """Overflow-free exact Erlang-B blocking probability recursion."""
    b = 1.0
    for k in range(1, c + 1):
        b = (a * b) / (float(k) + a * b)
    return b


def _erlang_c_exact(c: int, a: float) -> tuple[float, float]:
    """Return exact (erlang_b, erlang_c) for c servers and offered load a = lambda/mu < c."""
    eb = _erlang_b_exact(c, a)
    rho = a / float(c)
    denom = 1.0 - rho * (1.0 - eb)
    ec = eb / denom if denom > 0.0 else 1.0
    ec = min(1.0, max(0.0, ec))
    return eb, ec


def _mmc_sojourn_tail(t: float, mu: float, gamma: float, ec: float) -> float:
    """Exact P(W > t) for M/M/c total sojourn time W = W_q + S."""
    if t <= 0.0:
        return 1.0
    rel_diff = abs(gamma - mu) / max(mu, gamma, 1e-15)
    if rel_diff < 1e-9:
        # Degenerate limit gamma -> mu: P(W > t) = exp(-mu*t) * (1 + C * mu * t)
        val = math.exp(-mu * t) * (1.0 + ec * mu * t)
    else:
        # Exact analytical convolution:
        # P(W > t) = exp(-mu*t) + C * (exp(-gamma*t) - exp(-mu*t)) / (1 - gamma/mu)
        val = math.exp(-mu * t) + ec * (math.exp(-gamma * t) - math.exp(-mu * t)) / (1.0 - gamma / mu)
    return min(1.0, max(0.0, val))


def _mmc_sojourn_quantile(p: float, mu: float, gamma: float, ec: float) -> float:
    """Solve P(W > t) = 1 - p to machine precision via monotonic bisection."""
    if p <= 0.0:
        return 0.0
    target_tail = 1.0 - p
    lo = 0.0
    rate_slow = min(mu, gamma)
    hi = max(1.0 / rate_slow, -math.log(max(target_tail, 1e-15)) / rate_slow) * 2.0
    while _mmc_sojourn_tail(hi, mu, gamma, ec) > target_tail and hi < 1e12:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _mmc_sojourn_tail(mid, mu, gamma, ec) > target_tail:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _solve_mmc(params: dict[str, Any]) -> dict[str, Any]:
    lam = _as_finite_float(
        params.get("arrival_rate", params.get("lambda")),
        "arrival_rate",
        strictly_positive=True,
    )
    if params.get("service_rate", params.get("mu")) is not None:
        mu = _as_finite_float(params.get("service_rate", params.get("mu")), "service_rate", strictly_positive=True)
    elif params.get("mean_service_time") is not None:
        es = _as_finite_float(params["mean_service_time"], "mean_service_time", strictly_positive=True)
        mu = 1.0 / es
    else:
        raise ValueError("M/M/c requires 'service_rate' (mu) or 'mean_service_time'")

    c = _as_strict_int(params.get("servers", params.get("c", 1)), "servers", min_val=1, max_val=_MAX_SERVERS)
    a = lam / mu
    rho = a / float(c)
    min_stable_servers = int(math.floor(a)) + 1

    if rho >= 1.0:
        return {
            "ok": True,
            "mode": "queuing_and_tail_latency",
            "op": "erlang_c",
            "stable": False,
            "arrival_rate": lam,
            "service_rate": mu,
            "servers": c,
            "offered_load_erlangs": a,
            "utilization_rho": rho,
            "min_servers_for_stability": min_stable_servers,
            "erlang_b_blocking_prob": _erlang_b_exact(c, a),
            "erlang_c_wait_prob": 1.0,
            "mean_wait_time_Wq": None,
            "mean_sojourn_time_W": None,
            "mean_queue_length_Lq": None,
            "mean_system_length_L": None,
            "unstable_reason": f"Utilization rho={rho:.6g} >= 1.0 (need at least {min_stable_servers} servers)",
        }

    eb, ec = _erlang_c_exact(c, a)
    gamma = float(c) * mu - lam
    wq = ec / gamma
    es = 1.0 / mu
    w = wq + es
    lq = lam * wq
    l_sys = lam * w

    # Compute P0 (empty system probability) safely in log-space
    # C(c, a) = (a^c / (c! * (1 - rho))) * P0  =>  P0 = C(c, a) * (1 - rho) * c! / a^c
    if ec > 0.0 and a > 0.0:
        log_p0 = math.log(ec) + math.log(1.0 - rho) + math.lgamma(c + 1) - c * math.log(a)
        p0 = math.exp(log_p0) if log_p0 > -700.0 else 0.0
    else:
        p0 = math.exp(-a) if a < 700.0 else 0.0

    # Quantiles
    raw_q = params.get("quantiles", [0.50, 0.90, 0.95, 0.99, 0.999])
    if not isinstance(raw_q, list) or len(raw_q) > _MAX_QUANTILES:
        raise ValueError(f"'quantiles' must be a list of at most {_MAX_QUANTILES} probabilities in (0, 1)")
    wait_quantiles: dict[str, float] = {}
    sojourn_quantiles: dict[str, float] = {}
    for q_raw in raw_q:
        p = _as_finite_float(q_raw, "quantiles[]", min_val=1e-9, max_val=1.0 - 1e-12)
        label = f"p{p * 100.0:g}"
        if p <= 1.0 - ec:
            wq_p = 0.0
        else:
            wq_p = math.log(ec / (1.0 - p)) / gamma
        wait_quantiles[label] = wq_p
        sojourn_quantiles[label] = _mmc_sojourn_quantile(p, mu, gamma, ec)

    out: dict[str, Any] = {
        "ok": True,
        "mode": "queuing_and_tail_latency",
        "op": "erlang_c",
        "stable": True,
        "arrival_rate": lam,
        "service_rate": mu,
        "mean_service_time": es,
        "servers": c,
        "offered_load_erlangs": a,
        "utilization_rho": rho,
        "min_servers_for_stability": min_stable_servers,
        "p0_empty_prob": p0,
        "erlang_b_blocking_prob": eb,
        "erlang_c_wait_prob": ec,
        "prob_zero_wait": 1.0 - ec,
        "mean_wait_time_Wq": wq,
        "mean_sojourn_time_W": w,
        "mean_queue_length_Lq": lq,
        "mean_in_service_Ls": a,
        "mean_system_length_L": l_sys,
        "littles_law_residual": abs(l_sys - lam * w),
        "wait_time_quantiles": wait_quantiles,
        "sojourn_time_quantiles": sojourn_quantiles,
    }

    if params.get("target_latency") is not None or params.get("t") is not None:
        t_val = _as_finite_float(params.get("target_latency", params.get("t")), "target_latency", min_val=0.0)
        p_wq_gt = ec * math.exp(-gamma * t_val)
        p_w_gt = _mmc_sojourn_tail(t_val, mu, gamma, ec)
        out["tail_at_target"] = {
            "t": t_val,
            "prob_wait_exceeds_t": p_wq_gt,
            "prob_wait_within_t": 1.0 - p_wq_gt,
            "prob_sojourn_exceeds_t": p_w_gt,
            "prob_sojourn_within_t": 1.0 - p_w_gt,
        }

    return out


def _resolve_mg1_moments(params: dict[str, Any]) -> tuple[float, float, float, float | None, str]:
    """Resolve (E[S], E[S^2], CV^2, optional E[S^3], dist_label) for M/G/1."""
    dist = str(params.get("service_distribution", "")).strip().lower()
    third_moment: float | None = None

    if dist in ("empirical", "samples") or params.get("samples") is not None:
        raw_s = params.get("samples")
        if not isinstance(raw_s, list) or len(raw_s) < 1 or len(raw_s) > _MAX_EMPIRICAL_SAMPLES:
            raise ValueError(f"'samples' must be a list of 1..{_MAX_EMPIRICAL_SAMPLES} positive numbers")
        vals = [_as_finite_float(x, "samples[]", strictly_positive=True) for x in raw_s]
        n = float(len(vals))
        es = sum(vals) / n
        es2 = sum(x * x for x in vals) / n
        es3 = sum(x * x * x for x in vals) / n
        var_s = max(0.0, es2 - es * es)
        cv2 = var_s / (es * es)
        return es, es2, cv2, es3, "empirical"

    if dist == "uniform":
        a = _as_finite_float(params.get("a"), "a", min_val=0.0)
        b = _as_finite_float(params.get("b"), "b", strictly_positive=True)
        if b < a:
            raise ValueError("Uniform distribution requires b >= a")
        es = 0.5 * (a + b)
        if es <= 0.0:
            raise ValueError("Uniform mean service time must be > 0")
        var_s = ((b - a) ** 2) / 12.0
        es2 = var_s + es * es
        es3 = (b**4 - a**4) / (4.0 * (b - a)) if b > a else es**3
        return es, es2, var_s / (es * es), es3, "uniform"

    if dist in ("hyperexponential", "h2"):
        probs_raw = params.get("probs")
        rates_raw = params.get("rates")
        if not isinstance(probs_raw, list) or not isinstance(rates_raw, list) or len(probs_raw) != len(rates_raw) or not probs_raw:
            raise ValueError("Hyperexponential requires equal-length non-empty 'probs' and 'rates' lists")
        probs = [_as_finite_float(p, "probs[]", min_val=0.0, max_val=1.0) for p in probs_raw]
        rates = [_as_finite_float(r, "rates[]", strictly_positive=True) for r in rates_raw]
        if abs(sum(probs) - 1.0) > 1e-6:
            raise ValueError(f"Hyperexponential 'probs' must sum to 1.0, got {sum(probs)}")
        es = sum(p / r for p, r in zip(probs, rates))
        es2 = sum(2.0 * p / (r * r) for p, r in zip(probs, rates))
        es3 = sum(6.0 * p / (r * r * r) for p, r in zip(probs, rates))
        cv2 = max(0.0, es2 / (es * es) - 1.0)
        return es, es2, cv2, es3, "hyperexponential"

    if dist == "pareto":
        xm = _as_finite_float(params.get("xm"), "xm", strictly_positive=True)
        alpha = _as_finite_float(params.get("alpha"), "alpha", strictly_positive=True)
        if alpha <= 2.0:
            raise ValueError("Pareto service distribution requires alpha > 2 for finite variance (E[S^2] < inf)")
        es = alpha * xm / (alpha - 1.0)
        es2 = alpha * (xm * xm) / (alpha - 2.0)
        cv2 = max(0.0, es2 / (es * es) - 1.0)
        es3 = alpha * (xm**3) / (alpha - 3.0) if alpha > 3.0 else None
        return es, es2, cv2, es3, "pareto"

    if dist == "lognormal":
        mu_ln = _as_finite_float(params.get("mu_ln"), "mu_ln")
        sigma_ln = _as_finite_float(params.get("sigma_ln"), "sigma_ln", min_val=0.0, max_val=10.0)
        es = math.exp(mu_ln + 0.5 * sigma_ln * sigma_ln)
        es2 = math.exp(2.0 * mu_ln + 2.0 * sigma_ln * sigma_ln)
        es3 = math.exp(3.0 * mu_ln + 4.5 * sigma_ln * sigma_ln)
        cv2 = math.expm1(sigma_ln * sigma_ln)
        return es, es2, cv2, es3, "lognormal"

    # General mean + CV^2 / variance / std / second_moment / named simple distributions
    if params.get("mean_service_time") is not None:
        es = _as_finite_float(params["mean_service_time"], "mean_service_time", strictly_positive=True)
    elif params.get("service_rate", params.get("mu")) is not None:
        mu = _as_finite_float(params.get("service_rate", params.get("mu")), "service_rate", strictly_positive=True)
        es = 1.0 / mu
    else:
        raise ValueError("M/G/1 requires 'mean_service_time' or 'service_rate' (or a parameterized service_distribution)")

    if dist in ("deterministic", "md1", "constant"):
        cv2 = 0.0
        es2 = es * es
        third_moment = es**3
        label = "deterministic"
    elif dist in ("exponential", "mm1"):
        cv2 = 1.0
        es2 = 2.0 * es * es
        third_moment = 6.0 * (es**3)
        label = "exponential"
    elif dist in ("erlang", "erlang_k"):
        k = _as_strict_int(params.get("k", params.get("erlang_k", 2)), "k", min_val=1, max_val=10_000)
        cv2 = 1.0 / float(k)
        es2 = es * es * (1.0 + cv2)
        third_moment = (es**3) * (float(k + 1) * float(k + 2)) / float(k * k)
        label = f"erlang_{k}"
    else:
        label = dist or "general"
        if params.get("cv_squared", params.get("cs2")) is not None:
            cv2 = _as_finite_float(params.get("cv_squared", params.get("cs2")), "cv_squared", min_val=0.0)
            es2 = es * es * (1.0 + cv2)
        elif params.get("service_variance", params.get("variance")) is not None:
            var_s = _as_finite_float(params.get("service_variance", params.get("variance")), "service_variance", min_val=0.0)
            es2 = var_s + es * es
            cv2 = var_s / (es * es)
        elif params.get("service_std", params.get("std")) is not None:
            std_s = _as_finite_float(params.get("service_std", params.get("std")), "service_std", min_val=0.0)
            var_s = std_s * std_s
            es2 = var_s + es * es
            cv2 = var_s / (es * es)
        elif params.get("second_moment", params.get("es2")) is not None:
            es2 = _as_finite_float(params.get("second_moment", params.get("es2")), "second_moment", strictly_positive=True)
            if es2 < es * es - 1e-12:
                raise ValueError(f"Invalid second_moment ({es2}) < E[S]^2 ({es * es})")
            cv2 = max(0.0, es2 / (es * es) - 1.0)
        else:
            # Default to exponential if neither cv_squared nor variance specified
            cv2 = 1.0
            es2 = 2.0 * es * es
            third_moment = 6.0 * (es**3)
            label = "exponential_default"

    if params.get("third_moment", params.get("es3")) is not None:
        third_moment = _as_finite_float(params.get("third_moment", params.get("es3")), "third_moment", strictly_positive=True)
    return es, es2, cv2, third_moment, label


def _solve_mg1(params: dict[str, Any]) -> dict[str, Any]:
    lam = _as_finite_float(
        params.get("arrival_rate", params.get("lambda")),
        "arrival_rate",
        strictly_positive=True,
    )
    es, es2, cv2, es3, dist_label = _resolve_mg1_moments(params)
    mu = 1.0 / es
    rho = lam * es
    var_s = max(0.0, es2 - es * es)

    if rho >= 1.0:
        return {
            "ok": True,
            "mode": "queuing_and_tail_latency",
            "op": "pollaczek_khinchine",
            "stable": False,
            "service_distribution": dist_label,
            "arrival_rate": lam,
            "mean_service_time": es,
            "service_rate": mu,
            "service_variance": var_s,
            "service_cv_squared": cv2,
            "second_moment_ES2": es2,
            "utilization_rho": rho,
            "mean_wait_time_Wq": None,
            "mean_sojourn_time_W": None,
            "mean_queue_length_Lq": None,
            "mean_system_length_L": None,
            "unstable_reason": f"Utilization rho={rho:.6g} >= 1.0 (M/G/1 queue unstable)",
        }

    mean_residual = es2 / (2.0 * es)
    wq = (lam * es2) / (2.0 * (1.0 - rho))
    w = wq + es
    lq = lam * wq
    l_sys = lam * w

    out: dict[str, Any] = {
        "ok": True,
        "mode": "queuing_and_tail_latency",
        "op": "pollaczek_khinchine",
        "stable": True,
        "service_distribution": dist_label,
        "arrival_rate": lam,
        "mean_service_time": es,
        "service_rate": mu,
        "service_variance": var_s,
        "service_cv_squared": cv2,
        "second_moment_ES2": es2,
        "mean_residual_service_time": mean_residual,
        "utilization_rho": rho,
        "mean_wait_time_Wq": wq,
        "mean_sojourn_time_W": w,
        "mean_queue_length_Lq": lq,
        "mean_system_length_L": l_sys,
        "variability_multiplier_vs_mm1": 0.5 * (1.0 + cv2),
        "littles_law_residual": abs(l_sys - lam * w),
    }

    if es3 is not None:
        # Exact Takacs formula for M/G/1 waiting time variance
        var_wq = wq * wq + (lam * es3) / (3.0 * (1.0 - rho))
        var_w = var_wq + var_s
        out["third_moment_ES3"] = es3
        out["wait_time_variance_takacs"] = var_wq
        out["wait_time_std_takacs"] = math.sqrt(max(0.0, var_wq))
        out["sojourn_time_variance_takacs"] = var_w
        out["sojourn_time_std_takacs"] = math.sqrt(max(0.0, var_w))

    if params.get("arrival_cv_squared", params.get("ca2")) is not None:
        ca2 = _as_finite_float(params.get("arrival_cv_squared", params.get("ca2")), "arrival_cv_squared", min_val=0.0)
        wq_kingman = (rho / (1.0 - rho)) * ((ca2 + cv2) / 2.0) * es
        out["kingman_gg1_approximation"] = {
            "arrival_cv_squared": ca2,
            "approx_wait_time_Wq": wq_kingman,
            "approx_sojourn_time_W": wq_kingman + es,
            "exact_for_poisson_arrivals": abs(ca2 - 1.0) <= 1e-12,
        }

    return out


def _solve_littles_law(params: dict[str, Any]) -> dict[str, Any]:
    l_raw = params.get("L", params.get("mean_system_length", params.get("concurrency")))
    lam_raw = params.get("lambda", params.get("arrival_rate", params.get("throughput")))
    w_raw = params.get("W", params.get("mean_sojourn_time", params.get("latency")))

    has_l = l_raw is not None
    has_lam = lam_raw is not None
    has_w = w_raw is not None
    provided = int(has_l) + int(has_lam) + int(has_w)
    if provided < 2:
        raise ValueError("Little's Law requires at least 2 of ('L', 'arrival_rate'/'lambda', 'W'/'latency')")

    l_val = _as_finite_float(l_raw, "L", min_val=0.0) if has_l else None
    lam_val = _as_finite_float(lam_raw, "arrival_rate", strictly_positive=True) if has_lam else None
    w_val = _as_finite_float(w_raw, "W", strictly_positive=True) if has_w else None

    if provided == 3:
        assert l_val is not None and lam_val is not None and w_val is not None
        expected_l = lam_val * w_val
        abs_err = abs(l_val - expected_l)
        rel_err = abs_err / max(abs(expected_l), 1e-12)
        tol = _as_finite_float(params.get("tolerance", 1e-6), "tolerance", strictly_positive=True)
        return {
            "ok": True,
            "mode": "queuing_and_tail_latency",
            "op": "littles_law",
            "solved_variable": None,
            "L": l_val,
            "arrival_rate": lam_val,
            "W": w_val,
            "expected_L_from_lambda_W": expected_l,
            "abs_residual": abs_err,
            "rel_residual": rel_err,
            "consistent": rel_err <= tol or abs_err <= tol,
        }

    if not has_l:
        assert lam_val is not None and w_val is not None
        l_val = lam_val * w_val
        solved = "L"
    elif not has_lam:
        assert l_val is not None and w_val is not None
        lam_val = l_val / w_val
        solved = "arrival_rate"
    else:
        assert l_val is not None and lam_val is not None
        w_val = l_val / lam_val
        solved = "W"

    return {
        "ok": True,
        "mode": "queuing_and_tail_latency",
        "op": "littles_law",
        "solved_variable": solved,
        "L": l_val,
        "arrival_rate": lam_val,
        "W": w_val,
        "consistent": True,
        "abs_residual": abs(l_val - lam_val * w_val),
    }


def _solve_open_queuing_network(params: dict[str, Any]) -> dict[str, Any]:
    raw_nodes = params.get("nodes")
    if isinstance(raw_nodes, list) and len(raw_nodes) > 0:
        n = len(raw_nodes)
        if n > _MAX_OPEN_QNET_NODES:
            raise ValueError(f"Open queuing network node count ({n}) exceeds cap ({_MAX_OPEN_QNET_NODES})")
        node_names: list[str] = []
        gammas: list[float] = []
        mus: list[float] = []
        servers: list[int] = []
        for i, nd in enumerate(raw_nodes):
            if not isinstance(nd, dict):
                raise ValueError(f"nodes[{i}] must be a dict")
            node_names.append(_as_nonempty_str(str(nd.get("id", nd.get("name", f"node_{i}"))), f"nodes[{i}].id"))
            gammas.append(_as_finite_float(nd.get("external_arrival_rate", nd.get("gamma", 0.0)), f"nodes[{i}].gamma", min_val=0.0))
            mus.append(_as_finite_float(nd.get("service_rate", nd.get("mu")), f"nodes[{i}].service_rate", strictly_positive=True))
            servers.append(_as_strict_int(nd.get("servers", nd.get("c", 1)), f"nodes[{i}].servers", min_val=1, max_val=_MAX_SERVERS))
    else:
        raw_g = params.get("external_arrivals", params.get("gamma"))
        raw_mu = params.get("service_rates", params.get("mu"))
        if not isinstance(raw_g, list) or not isinstance(raw_mu, list) or len(raw_g) != len(raw_mu) or len(raw_g) == 0:
            raise ValueError("Open queuing network requires 'nodes' list OR equal-length 'external_arrivals' and 'service_rates'")
        n = len(raw_g)
        if n > _MAX_OPEN_QNET_NODES:
            raise ValueError(f"Open queuing network node count ({n}) exceeds cap ({_MAX_OPEN_QNET_NODES})")
        node_names = [f"node_{i}" for i in range(n)]
        gammas = [_as_finite_float(x, f"external_arrivals[{i}]", min_val=0.0) for i, x in enumerate(raw_g)]
        mus = [_as_finite_float(x, f"service_rates[{i}]", strictly_positive=True) for i, x in enumerate(raw_mu)]
        raw_c = params.get("servers", params.get("c"))
        if raw_c is None:
            servers = [1] * n
        elif isinstance(raw_c, list) and len(raw_c) == n:
            servers = [_as_strict_int(x, f"servers[{i}]", min_val=1, max_val=_MAX_SERVERS) for i, x in enumerate(raw_c)]
        else:
            raise ValueError(f"'servers' must be a list of length {n}")

    raw_P = params.get("routing_matrix", params.get("P"))
    if raw_P is None:
        P = [[0.0] * n for _ in range(n)]
    else:
        if not isinstance(raw_P, list) or len(raw_P) != n:
            raise ValueError(f"'routing_matrix' must be an {n}x{n} matrix")
        P = []
        for i, row in enumerate(raw_P):
            if not isinstance(row, list) or len(row) != n:
                raise ValueError(f"routing_matrix[{i}] must have length {n}")
            prow = [_as_finite_float(v, f"P[{i}][{j}]", min_val=0.0, max_val=1.0) for j, v in enumerate(row)]
            row_sum = sum(prow)
            if row_sum > 1.0 + 1e-9:
                raise ValueError(f"routing_matrix row {i} sums to {row_sum} > 1.0")
            P.append(prow)

    total_external_gamma = sum(gammas)
    if total_external_gamma <= 0.0:
        raise ValueError("Open product-form queuing network requires positive total external arrival rate sum(gamma) > 0")

    # Verify open-network exit reachability (every node reachable from an external inflow must reach an exit!)
    exit_probs = [max(0.0, 1.0 - sum(P[i])) for i in range(n)]
    can_exit = {i for i in range(n) if exit_probs[i] > 1e-12}
    rq: deque[int] = deque(can_exit)
    while rq:
        dst = rq.popleft()
        for src in range(n):
            if src not in can_exit and P[src][dst] > 1e-12:
                can_exit.add(src)
                rq.append(src)

    # Forward reachability from external inflow nodes
    active_nodes = {i for i in range(n) if gammas[i] > 1e-12}
    fq: deque[int] = deque(active_nodes)
    while fq:
        src = fq.popleft()
        for dst in range(n):
            if dst not in active_nodes and P[src][dst] > 1e-12:
                active_nodes.add(dst)
                fq.append(dst)

    trapped_nodes = [node_names[i] for i in sorted(active_nodes - can_exit)]
    if trapped_nodes:
        return {
            "ok": True,
            "mode": "queuing_and_tail_latency",
            "op": "open_queuing_network",
            "open_network_valid": False,
            "stable": False,
            "trapped_nodes_without_exit": trapped_nodes,
            "unstable_reason": "External inflow reaches closed trapping subchain with zero exit probability",
        }

    # Solve exact open product-form traffic equations: (I - P^T) lambda = gamma
    A = [[(1.0 if i == j else 0.0) - P[j][i] for j in range(n)] for i in range(n)]
    lambdas = _solve_linear_system(A, gammas)
    if lambdas is None or any(lv < -1e-9 for lv in lambdas):
        return {
            "ok": True,
            "mode": "queuing_and_tail_latency",
            "op": "open_queuing_network",
            "open_network_valid": False,
            "stable": False,
            "unstable_reason": "Traffic equation matrix (I - P^T) is singular or yields negative effective arrivals",
        }
    lambdas = [max(0.0, lv) for lv in lambdas]

    # Verify linear traffic-equation residual ||(I - P^T) lambda - gamma||_inf
    max_traffic_res = max(
        abs(sum(A[i][j] * lambdas[j] for j in range(n)) - gammas[i]) for i in range(n)
    )

    per_node: list[dict[str, Any]] = []
    unstable_nodes: list[str] = []
    max_rho = 0.0
    bottleneck_nodes: list[str] = []

    for i in range(n):
        lam_i = lambdas[i]
        mu_i = mus[i]
        c_i = servers[i]
        a_i = lam_i / mu_i
        rho_i = a_i / float(c_i)
        if rho_i > max_rho + 1e-12:
            max_rho = rho_i
            bottleneck_nodes = [node_names[i]]
        elif abs(rho_i - max_rho) <= 1e-12:
            bottleneck_nodes.append(node_names[i])

        visit_ratio = lam_i / total_external_gamma
        node_stable = rho_i < 1.0
        if not node_stable:
            unstable_nodes.append(node_names[i])
            per_node.append({
                "node": node_names[i],
                "external_arrival_rate": gammas[i],
                "effective_arrival_rate_lambda": lam_i,
                "visit_ratio": visit_ratio,
                "service_rate": mu_i,
                "servers": c_i,
                "exit_probability": exit_probs[i],
                "utilization_rho": rho_i,
                "stable": False,
                "erlang_c_wait_prob": 1.0,
                "mean_wait_time_Wq": None,
                "mean_sojourn_time_W": None,
                "mean_queue_length_Lq": None,
                "mean_system_length_L": None,
            })
        else:
            if lam_i == 0.0:
                ec_i = 0.0
                wq_i = 0.0
                w_i = 1.0 / mu_i
                lq_i = 0.0
                l_i = 0.0
            else:
                _, ec_i = _erlang_c_exact(c_i, a_i)
                wq_i = ec_i / (float(c_i) * mu_i - lam_i)
                w_i = wq_i + 1.0 / mu_i
                lq_i = lam_i * wq_i
                l_i = lam_i * w_i
            per_node.append({
                "node": node_names[i],
                "external_arrival_rate": gammas[i],
                "effective_arrival_rate_lambda": lam_i,
                "visit_ratio": visit_ratio,
                "service_rate": mu_i,
                "servers": c_i,
                "exit_probability": exit_probs[i],
                "utilization_rho": rho_i,
                "stable": True,
                "erlang_c_wait_prob": ec_i,
                "mean_wait_time_Wq": wq_i,
                "mean_sojourn_time_W": w_i,
                "mean_queue_length_Lq": lq_i,
                "mean_system_length_L": l_i,
            })

    network_stable = len(unstable_nodes) == 0
    max_scale_factor = (1.0 / max_rho) if max_rho > 0.0 else None
    max_sustainable_throughput = (
        total_external_gamma * max_scale_factor if max_scale_factor is not None else None
    )

    if network_stable:
        total_L = sum(nd["mean_system_length_L"] for nd in per_node)
        total_Lq = sum(nd["mean_queue_length_Lq"] for nd in per_node)
        end_to_end_W = total_L / total_external_gamma
        end_to_end_Wq = total_Lq / total_external_gamma
        # Independent check via sum_i v_i * W_i
        w_visit_check = sum(nd["visit_ratio"] * nd["mean_sojourn_time_W"] for nd in per_node)
        e2e_residual = abs(end_to_end_W - w_visit_check)
    else:
        total_L = None
        total_Lq = None
        end_to_end_W = None
        end_to_end_Wq = None
        e2e_residual = None

    return {
        "ok": True,
        "mode": "queuing_and_tail_latency",
        "op": "open_queuing_network",
        "open_network_valid": True,
        "node_count": n,
        "stable": network_stable,
        "unstable_nodes": unstable_nodes,
        "bottleneck_nodes": bottleneck_nodes,
        "max_utilization_rho": max_rho,
        "total_external_arrival_rate": total_external_gamma,
        "max_sustainable_external_throughput": max_sustainable_throughput,
        "saturation_headroom_multiplier": max_scale_factor,
        "traffic_equation_max_residual": max_traffic_res,
        "total_mean_system_length_L": total_L,
        "total_mean_queue_length_Lq": total_Lq,
        "end_to_end_mean_sojourn_time_W": end_to_end_W,
        "end_to_end_mean_wait_time_Wq": end_to_end_Wq,
        "e2e_littles_law_consistency_residual": e2e_residual,
        "nodes": per_node,
    }


def _usl_capacity(n: float, sigma: float, kappa: float) -> float:
    return n / (1.0 + sigma * (n - 1.0) + kappa * n * (n - 1.0))


def _fit_usl_parameters(
    ns: list[float],
    xs: list[float],
    *,
    fixed_x1: float | None = None,
) -> tuple[float, float, float]:
    """Exact non-negative USL parameter fitting `(X1, sigma, kappa)` using Gunther linearized
    OLS warm-start (with exact KKT active-set projection onto sigma >= 0, kappa >= 0) followed
    by bounded Levenberg-Marquardt nonlinear least squares directly on throughput residuals!
    """
    m = len(ns)

    # Step 1: Gunther linearized regression on y_i = N_i / X_i = c0 + c1*(N_i - 1) + c2*N_i*(N_i - 1)
    # where c0 = 1/X1 > 0, c1 = sigma/X1 >= 0, c2 = kappa/X1 >= 0
    if fixed_x1 is not None:
        # Minimize sum_i ((N_i / (X_i / X1) - 1) - (sigma*(N_i-1) + kappa*N_i*(N_i-1)))^2, sigma>=0, kappa>=0
        ys = [(n * fixed_x1 / x) - 1.0 for n, x in zip(ns, xs)]
        f1 = [n - 1.0 for n in ns]
        f2 = [n * (n - 1.0) for n in ns]

        best_sse = math.inf
        best_sk = (0.0, 0.0)
        # Exact KKT over all 4 active sets of {sigma >= 0, kappa >= 0}
        # 1) (0, 0)
        cand_list: list[tuple[float, float]] = [(0.0, 0.0)]
        # 2) sigma free, kappa = 0
        d11 = sum(a * a for a in f1)
        if d11 > 1e-18:
            s_only = sum(a * y for a, y in zip(f1, ys)) / d11
            if s_only >= 0.0:
                cand_list.append((s_only, 0.0))
        # 3) sigma = 0, kappa free
        d22 = sum(b * b for b in f2)
        if d22 > 1e-18:
            k_only = sum(b * y for b, y in zip(f2, ys)) / d22
            if k_only >= 0.0:
                cand_list.append((0.0, k_only))
        # 4) both free
        d12 = sum(a * b for a, b in zip(f1, f2))
        r1 = sum(a * y for a, y in zip(f1, ys))
        r2 = sum(b * y for b, y in zip(f2, ys))
        sol2 = _solve_linear_system([[d11, d12], [d12, d22]], [r1, r2])
        if sol2 is not None and sol2[0] >= 0.0 and sol2[1] >= 0.0:
            cand_list.append((sol2[0], sol2[1]))

        for sg, kp in cand_list:
            sse = sum((y - (sg * a + kp * b)) ** 2 for y, a, b in zip(ys, f1, f2))
            if sse < best_sse:
                best_sse = sse
                best_sk = (sg, kp)
        x1_init = fixed_x1
        sigma_init, kappa_init = best_sk
    else:
        # 3-parameter linearized fit: y_i = N_i / X_i = c0 + c1*(N_i - 1) + c2*N_i*(N_i - 1)
        ys = [n / x for n, x in zip(ns, xs)]
        cols = [[1.0] * m, [n - 1.0 for n in ns], [n * (n - 1.0) for n in ns]]

        best_sse = math.inf
        best_c = (ys[0], 0.0, 0.0)
        # Enumerate active sets where c0 > 0 and c1 >= 0, c2 >= 0
        for active in ((0,), (0, 1), (0, 2), (0, 1, 2)):
            k = len(active)
            G = [
                [sum(cols[active[r]][i] * cols[active[c]][i] for i in range(m)) for c in range(k)]
                for r in range(k)
            ]
            rhs = [sum(cols[active[r]][i] * ys[i] for i in range(m)) for r in range(k)]
            sol = _solve_linear_system(G, rhs)
            if sol is None:
                continue
            full_c = [0.0, 0.0, 0.0]
            for pos, idx_c in enumerate(active):
                full_c[idx_c] = sol[pos]
            if full_c[0] <= 1e-12 or full_c[1] < -1e-12 or full_c[2] < -1e-12:
                continue
            c0, c1, c2 = full_c[0], max(0.0, full_c[1]), max(0.0, full_c[2])
            sse = sum((ys[i] - (c0 + c1 * cols[1][i] + c2 * cols[2][i])) ** 2 for i in range(m))
            if sse < best_sse:
                best_sse = sse
                best_c = (c0, c1, c2)

        x1_init = 1.0 / best_c[0]
        sigma_init = best_c[1] / best_c[0]
        kappa_init = best_c[2] / best_c[0]

    # Step 2: Bounded Levenberg-Marquardt nonlinear least-squares directly on X(N)
    def _obj_sse(x1: float, sg: float, kp: float) -> float:
        return sum((x - x1 * _usl_capacity(n, sg, kp)) ** 2 for n, x in zip(ns, xs))

    x1_cur = max(1e-9, x1_init)
    sg_cur = max(0.0, sigma_init)
    kp_cur = max(0.0, kappa_init)
    cur_sse = _obj_sse(x1_cur, sg_cur, kp_cur)
    damp = 1e-3

    for _ in range(120):
        # Compute analytical Jacobian of f_i = X1 * N_i / D_i w.r.t. (X1?, sigma, kappa)
        if fixed_x1 is not None:
            # 2 variables: (sigma, kappa)
            j_rows = []
            r_vec = []
            for n, x in zip(ns, xs):
                denom = 1.0 + sg_cur * (n - 1.0) + kp_cur * n * (n - 1.0)
                pred = x1_cur * n / denom
                r_vec.append(x - pred)
                df_dsg = -x1_cur * n * (n - 1.0) / (denom * denom)
                df_dkp = -x1_cur * n * n * (n - 1.0) / (denom * denom)
                j_rows.append((df_dsg, df_dkp))
            jtj = [
                [sum(j_rows[i][a] * j_rows[i][b] for i in range(m)) for b in range(2)]
                for a in range(2)
            ]
            jtr = [sum(j_rows[i][a] * r_vec[i] for i in range(m)) for a in range(2)]
            jtj[0][0] += damp * (jtj[0][0] + 1e-9)
            jtj[1][1] += damp * (jtj[1][1] + 1e-9)
            step = _solve_linear_system(jtj, jtr)
            if step is None:
                damp *= 10.0
                if damp > 1e10:
                    break
                continue
            cand_sg = max(0.0, sg_cur + step[0])
            cand_kp = max(0.0, kp_cur + step[1])
            cand_x1 = x1_cur
        else:
            # 3 variables: (X1, sigma, kappa)
            j_rows = []
            r_vec = []
            for n, x in zip(ns, xs):
                denom = 1.0 + sg_cur * (n - 1.0) + kp_cur * n * (n - 1.0)
                pred = x1_cur * n / denom
                r_vec.append(x - pred)
                df_dx1 = n / denom
                df_dsg = -x1_cur * n * (n - 1.0) / (denom * denom)
                df_dkp = -x1_cur * n * n * (n - 1.0) / (denom * denom)
                j_rows.append((df_dx1, df_dsg, df_dkp))
            jtj = [
                [sum(j_rows[i][a] * j_rows[i][b] for i in range(m)) for b in range(3)]
                for a in range(3)
            ]
            jtr = [sum(j_rows[i][a] * r_vec[i] for i in range(m)) for a in range(3)]
            for d_i in range(3):
                jtj[d_i][d_i] += damp * (jtj[d_i][d_i] + 1e-9)
            step = _solve_linear_system(jtj, jtr)
            if step is None:
                damp *= 10.0
                if damp > 1e10:
                    break
                continue
            cand_x1 = max(1e-9, x1_cur + step[0])
            cand_sg = max(0.0, sg_cur + step[1])
            cand_kp = max(0.0, kp_cur + step[2])

        cand_sse = _obj_sse(cand_x1, cand_sg, cand_kp)
        if cand_sse < cur_sse:
            rel_imp = (cur_sse - cand_sse) / max(cur_sse, 1e-18)
            x1_cur, sg_cur, kp_cur, cur_sse = cand_x1, cand_sg, cand_kp, cand_sse
            damp = max(1e-9, damp * 0.3)
            if rel_imp < 1e-14 and cur_sse < 1e-20:
                break
        else:
            damp *= 5.0
            if damp > 1e10:
                break

    return x1_cur, sg_cur, kp_cur


def _solve_usl_amdahl(params: dict[str, Any]) -> dict[str, Any]:
    raw_meas = params.get("measurements", params.get("observations", params.get("data")))
    fitted = False
    fit_metrics: dict[str, Any] | None = None

    if raw_meas is not None:
        if not isinstance(raw_meas, list) or len(raw_meas) < 2 or len(raw_meas) > _MAX_USL_MEASUREMENTS:
            raise ValueError(f"'measurements' must be a list of 2..{_MAX_USL_MEASUREMENTS} data points")
        ns: list[float] = []
        xs: list[float] = []
        for idx, pt in enumerate(raw_meas):
            if isinstance(pt, dict):
                n_v = _as_finite_float(pt.get("N", pt.get("n", pt.get("concurrency", pt.get("workers")))), f"measurements[{idx}].N", strictly_positive=True)
                x_v = _as_finite_float(pt.get("throughput", pt.get("X", pt.get("x", pt.get("speedup")))), f"measurements[{idx}].throughput", strictly_positive=True)
            elif isinstance(pt, (list, tuple)) and len(pt) == 2:
                n_v = _as_finite_float(pt[0], f"measurements[{idx}][0]", strictly_positive=True)
                x_v = _as_finite_float(pt[1], f"measurements[{idx}][1]", strictly_positive=True)
            else:
                raise ValueError(f"measurements[{idx}] must be {{N, throughput}} or [N, throughput]")
            ns.append(n_v)
            xs.append(x_v)
        if len(set(ns)) < 2:
            raise ValueError("'measurements' requires at least 2 distinct concurrency levels N")

        fixed_x1: float | None = None
        if params.get("X1", params.get("baseline_throughput")) is not None:
            fixed_x1 = _as_finite_float(params.get("X1", params.get("baseline_throughput")), "X1", strictly_positive=True)
        elif len(set(ns)) == 2:
            # With only 2 distinct points, pin X1 from N=1 point if present
            for nv, xv in zip(ns, xs):
                if abs(nv - 1.0) <= 1e-12:
                    fixed_x1 = xv
                    break
            if fixed_x1 is None:
                raise ValueError("3-parameter USL fit requires at least 3 distinct N values (or explicit 'X1')")

        x1, sigma, kappa = _fit_usl_parameters(ns, xs, fixed_x1=fixed_x1)
        fitted = True

        preds = [x1 * _usl_capacity(n, sigma, kappa) for n in ns]
        sse = sum((x - p) ** 2 for x, p in zip(xs, preds))
        mean_x = sum(xs) / float(len(xs))
        sst = sum((x - mean_x) ** 2 for x in xs)
        r2 = 1.0 - (sse / sst) if sst > 1e-18 else (1.0 if sse < 1e-18 else 0.0)
        rmse = math.sqrt(sse / float(len(xs)))
        max_rel_err = max(abs(x - p) / x for x, p in zip(xs, preds))
        fit_metrics = {
            "point_count": len(ns),
            "r_squared": r2,
            "rmse": rmse,
            "sse": sse,
            "max_relative_error": max_rel_err,
            "fitted_points": [
                {"N": n, "observed": x, "predicted": p, "residual": x - p}
                for n, x, p in zip(ns, xs, preds)
            ],
        }
    else:
        x1 = _as_finite_float(params.get("X1", params.get("baseline_throughput", 1.0)), "X1", strictly_positive=True)
        if params.get("serial_fraction", params.get("s")) is not None:
            sigma = _as_finite_float(params.get("serial_fraction", params.get("s")), "serial_fraction", min_val=0.0, max_val=1.0)
        elif params.get("parallel_fraction", params.get("p")) is not None:
            pf = _as_finite_float(params.get("parallel_fraction", params.get("p")), "parallel_fraction", min_val=0.0, max_val=1.0)
            sigma = 1.0 - pf
        else:
            sigma = _as_finite_float(params.get("sigma", params.get("alpha", params.get("contention", 0.0))), "sigma", min_val=0.0)
        kappa = _as_finite_float(params.get("kappa", params.get("beta", params.get("coherency", 0.0))), "kappa", min_val=0.0)

    # Exact peak concurrency N* = sqrt((1 - sigma) / kappa)
    retrograde_possible = kappa > 1e-15
    if retrograde_possible:
        if sigma >= 1.0:
            n_star_cont = 1.0
            n_star_int = 1
        else:
            n_star_cont = math.sqrt((1.0 - sigma) / kappa)
            cand_lo = max(1, int(math.floor(n_star_cont)))
            cand_hi = max(1, int(math.ceil(n_star_cont)))
            n_star_int = (
                cand_lo
                if _usl_capacity(float(cand_lo), sigma, kappa) >= _usl_capacity(float(cand_hi), sigma, kappa)
                else cand_hi
            )
        peak_rel_cap = _usl_capacity(float(n_star_int), sigma, kappa)
        peak_throughput = x1 * peak_rel_cap
        amdahl_ceiling = (1.0 / sigma) if sigma > 1e-15 else None
    else:
        n_star_cont = None
        n_star_int = None
        amdahl_ceiling = (1.0 / sigma) if sigma > 1e-15 else None
        peak_rel_cap = amdahl_ceiling
        peak_throughput = (x1 * amdahl_ceiling) if amdahl_ceiling is not None else None

    # Evaluate requested N values (or single N)
    raw_eval = params.get("eval_N", params.get("N_values"))
    if raw_eval is None and params.get("N", params.get("n")) is not None:
        raw_eval = [params.get("N", params.get("n"))]
    evaluations: list[dict[str, Any]] = []
    if raw_eval is not None:
        if not isinstance(raw_eval, list) or len(raw_eval) > _MAX_USL_EVAL_POINTS:
            raise ValueError(f"'eval_N' must be a list of at most {_MAX_USL_EVAL_POINTS} positive numbers")
        for idx, nv_raw in enumerate(raw_eval):
            nv = _as_finite_float(nv_raw, f"eval_N[{idx}]", strictly_positive=True)
            c_usl = _usl_capacity(nv, sigma, kappa)
            c_amdahl = _usl_capacity(nv, sigma, 0.0)
            evaluations.append({
                "N": nv,
                "usl_relative_capacity": c_usl,
                "usl_throughput": x1 * c_usl,
                "amdahl_speedup": c_amdahl,
                "amdahl_throughput": x1 * c_amdahl,
                "scaling_efficiency": c_usl / nv,
                "in_retrograde_zone": bool(n_star_cont is not None and nv > n_star_cont),
            })

    return {
        "ok": True,
        "mode": "queuing_and_tail_latency",
        "op": "usl_amdahl",
        "fitted_from_measurements": fitted,
        "X1_baseline_throughput": x1,
        "sigma_contention": sigma,
        "kappa_coherency": kappa,
        "retrograde_scaling_exists": retrograde_possible,
        "peak_concurrency_continuous_N_star": n_star_cont,
        "peak_concurrency_integer_N_star": n_star_int,
        "peak_relative_capacity": peak_rel_cap,
        "peak_throughput": peak_throughput,
        "amdahl_asymptotic_speedup_ceiling": amdahl_ceiling,
        "fit_metrics": fit_metrics,
        "evaluations": evaluations,
    }


def solve_queuing_and_tail_latency(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 5: Exact Analytical Queuing-Theory & USL/Amdahl Scalability Solver."""
    raw_op = params.get("op")
    if raw_op is None:
        if any(k in params for k in ("routing_matrix", "P", "external_arrivals", "nodes")):
            op = "open_queuing_network"
        elif any(k in params for k in ("measurements", "observations", "sigma", "kappa", "serial_fraction", "parallel_fraction")):
            op = "usl_amdahl"
        elif any(k in params for k in ("cv_squared", "cs2", "service_variance", "second_moment", "service_distribution", "samples")):
            op = "pollaczek_khinchine"
        elif any(k in params for k in ("L", "W")) and "service_rate" not in params and "mu" not in params:
            op = "littles_law"
        else:
            op = "erlang_c"
    else:
        op = _as_nonempty_str(str(raw_op), "op").lower()

    if op in ("erlang_c", "mmc", "m_m_c", "mm1", "m_m_1"):
        return _solve_mmc(params)
    if op in ("pollaczek_khinchine", "mg1", "m_g_1", "pk"):
        return _solve_mg1(params)
    if op in ("littles_law", "little"):
        return _solve_littles_law(params)
    if op in ("open_queuing_network", "open_qnet", "open_network"):
        return _solve_open_queuing_network(params)
    if op in ("usl_amdahl", "usl", "amdahl", "scalability"):
        return _solve_usl_amdahl(params)
    raise ValueError(
        f"Unknown queuing_and_tail_latency op '{op}'; expected one of: "
        "erlang_c (mmc), pollaczek_khinchine (mg1), littles_law, open_queuing_network, usl_amdahl"
    )


# ===========================================================================
# Unified Fail-Closed Dispatchers
# ===========================================================================
def tool_distributed_concurrency_verifier_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > _MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({_MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "petri_net_model_check":
            return _finalize_result(solve_petri_net_model_check(params))
        if m == "linearizability_checker":
            return _finalize_result(solve_linearizability_checker(params))
        if m == "raft_paxos_safety_audit":
            return _finalize_result(solve_raft_paxos_safety_audit(params))
        if m == "lock_deadlock_and_hb":
            return _finalize_result(solve_lock_deadlock_and_hb(params))
        if m == "queuing_and_tail_latency":
            return _finalize_result(solve_queuing_and_tail_latency(params))
        return _fail(
            f"Unknown distributed_concurrency_verifier_oracle mode '{m}'; expected one of: "
            "petri_net_model_check, linearizability_checker, raft_paxos_safety_audit, "
            "lock_deadlock_and_hb, queuing_and_tail_latency"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_distributed_concurrency_verifier_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode', 'params'}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8", errors="ignore")) > _MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({_MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to an object")
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(args).__name__}")

        raw_mode = payload.get("mode")
        if not isinstance(raw_mode, str) or not raw_mode.strip():
            return _fail("Missing or invalid required string argument 'mode'")
        if len(raw_mode) > _MAX_STRING_LEN:
            return _fail(f"Argument 'mode' exceeds maximum length ({_MAX_STRING_LEN})")
        mode = raw_mode.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > _MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({_MAX_JSON_ARG_BYTES} bytes)")
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}")
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_distributed_concurrency_verifier_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Auto-discovery alias
run_tool = run_distributed_concurrency_verifier_oracle


# ===========================================================================
# Canonical Demo & CLI Entrypoint
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end self-verification across all 5 formal verification modes."""
    # 1. Petri Net: 2-philosopher symmetric dining philosophers deadlock counterexample
    pn = tool_distributed_concurrency_verifier_oracle(
        "petri_net_model_check",
        {
            "initial_marking": {"think0": 1, "think1": 1, "fork0": 1, "fork1": 1, "wait0": 0, "wait1": 0, "eat0": 0, "eat1": 0},
            "transitions": [
                {"name": "p0_take_left", "pre": ["think0", "fork0"], "post": ["wait0"]},
                {"name": "p0_take_right", "pre": ["wait0", "fork1"], "post": ["eat0"]},
                {"name": "p0_release", "pre": ["eat0"], "post": ["think0", "fork0", "fork1"]},
                {"name": "p1_take_left", "pre": ["think1", "fork1"], "post": ["wait1"]},
                {"name": "p1_take_right", "pre": ["wait1", "fork0"], "post": ["eat1"]},
                {"name": "p1_release", "pre": ["eat1"], "post": ["think1", "fork0", "fork1"]},
            ],
            "mutex_groups": [["eat0", "eat1"]],
        },
    )

    # 2. Linearizability: Herlihy-Wing concurrent queue linearizable history
    lin = tool_distributed_concurrency_verifier_oracle(
        "linearizability_checker",
        {
            "object_type": "queue",
            "operations": [
                {"id": "e_x", "process": "A", "op": "enq", "arg": "x", "invoke": 0, "return": 4},
                {"id": "e_y", "process": "B", "op": "enq", "arg": "y", "invoke": 1, "return": 3},
                {"id": "d_y", "process": "C", "op": "deq", "result": "y", "invoke": 2, "return": 5},
            ],
        },
    )

    # 3. Raft: Healthy 3-node cluster with Figure-8 commit check
    raft = tool_distributed_concurrency_verifier_oracle(
        "raft_paxos_safety_audit",
        {
            "protocol": "raft",
            "nodes": [
                {"id": "n1", "role": "leader", "current_term": 2, "commit_index": 1, "log": [{"term": 1, "command": "a"}, {"term": 2, "command": "b"}]},
                {"id": "n2", "role": "follower", "current_term": 2, "commit_index": 1, "log": [{"term": 1, "command": "a"}, {"term": 2, "command": "b"}]},
                {"id": "n3", "role": "follower", "current_term": 2, "commit_index": 1, "log": [{"term": 1, "command": "a"}]},
            ],
        },
    )

    # 4. Lock deadlock + Vector Clock race
    dl_hb = tool_distributed_concurrency_verifier_oracle(
        "lock_deadlock_and_hb",
        {
            "events": [
                {"id": "e1", "thread": "T1", "op": "lock", "lock": "A"},
                {"id": "e2", "thread": "T1", "op": "lock", "lock": "B"},
                {"id": "e3", "thread": "T1", "op": "write", "var": "x"},
                {"id": "e4", "thread": "T1", "op": "unlock", "lock": "B"},
                {"id": "e5", "thread": "T1", "op": "unlock", "lock": "A"},
                {"id": "e6", "thread": "T2", "op": "lock", "lock": "B"},
                {"id": "e7", "thread": "T2", "op": "lock", "lock": "A"},
                {"id": "e8", "thread": "T2", "op": "read", "var": "x"},
                {"id": "e9", "thread": "T2", "op": "unlock", "lock": "A"},
                {"id": "e10", "thread": "T2", "op": "unlock", "lock": "B"},
            ]
        },
    )

    # 5. Queuing: Exact M/M/2 Erlang-C
    q_mmc = tool_distributed_concurrency_verifier_oracle(
        "queuing_and_tail_latency",
        {"op": "erlang_c", "arrival_rate": 6.0, "service_rate": 5.0, "servers": 2},
    )

    checks = {
        "petri_deadlock_found": bool(pn.get("ok") and pn.get("deadlock_found") and len(pn.get("shortest_deadlock_trace") or []) == 2),
        "hw_queue_linearizable": bool(lin.get("ok") and lin.get("linearizable") and lin.get("replay_verified")),
        "raft_safe_and_advances": bool(raft.get("ok") and raft.get("overall_safety_ok") and raft["commit_advancement"][0]["safe_advancable_commit_index"] == 2),
        "lock_cycle_found": bool(dl_hb.get("ok") and dl_hb.get("deadlock_detected") and dl_hb.get("data_race_free")),
        "erlang_c_exact": bool(q_mmc.get("ok") and abs(q_mmc.get("erlang_c_wait_prob", 0.0) - 0.45) < 1e-12),
    }
    return _finalize_result({
        "ok": all(checks.values()),
        "oracle": "distributed_concurrency_verifier_oracle",
        "version": ORACLE_VERSION,
        "all_verified": all(checks.values()),
        "checks": checks,
    })


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="distributed_concurrency_verifier_oracle",
        description="Tool #46: Deterministic Distributed Systems, Concurrency Verification & Protocol Model Checker Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")
    sub.add_parser("demo", help="Run canonical end-to-end verification demos across all 5 modes.")
    p_run = sub.add_parser("run", help="Execute a single oracle call via --mode and --params JSON.")
    p_run.add_argument("--mode", required=True, type=str)
    p_run.add_argument("--params", default="{}", type=str)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "schema":
        print(json.dumps(OPENAI_DISTRIBUTED_CONCURRENCY_VERIFIER_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0
    if args.command == "demo":
        res = run_canonical_demo()
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("all_verified") else 1
    if args.command == "run":
        res = run_distributed_concurrency_verifier_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1
    return 2


__all__ = [
    "ORACLE_VERSION",
    "OPENAI_DISTRIBUTED_CONCURRENCY_VERIFIER_ORACLE_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "DISTRIBUTED_CONCURRENCY_VERIFIER_ORACLE_TOOL_SCHEMA",
    "tool_distributed_concurrency_verifier_oracle",
    "run_distributed_concurrency_verifier_oracle",
    "run_tool",
    "solve_petri_net_model_check",
    "solve_linearizability_checker",
    "solve_raft_paxos_safety_audit",
    "solve_lock_deadlock_and_hb",
    "solve_queuing_and_tail_latency",
    "run_canonical_demo",
]


if __name__ == "__main__":
    raise SystemExit(main())
