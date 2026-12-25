#!/usr/bin/env python3
"""Wave 22B Tool #73: Deterministic Temporal Logic Model Checking, Formal Methods &
Distributed CRDT Verification Oracle.

100% deterministic, zero-fabrication formal methods, temporal model-checking,
distributed join-semilattice CRDT, category/monad theory, and SSA chordal register
allocation verification engine built purely on Python stdlib + NumPy (ZERO SciPy,
ZERO SymPy, ZERO eval/exec/compile/__import__, ZERO subprocess/shell=True, ZERO
network calls, strict resource/iteration caps, guaranteed strict finite JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path).

Actions:
  1. `ctl_kripke_model_check`:
     - Real recursive-descent CTL lexer/parser & exact Tarski fixed-point model
       checker over finite Kripke structures (`states`, `initial`, `transitions`,
       `labels`) supporting `TRUE`, `FALSE`, atomic propositions, `NOT`, `AND`,
       `OR`, `IMPLIES`, `IFF`, `EX`, `AX`, `EF`, `AF`, `EG`, `AG`, `E[p U q]`,
       and `A[p U q]`.
     - Returns exact satisfying state set, initial-state verdict, left-totality
       & deadlock detection, fixed-point iteration diagnostics, and shortest
       verified witness/counterexample trace (BFS path for `EF`/`AG`/`EU`/`EX`/`AX`,
       exact Tarjan-SCC lasso for `EG`/`AF`/`AU`).

  2. `petri_net_reachability_audit`:
     - Bounded BFS Petri-net marking-graph explorer + exact rational/integer
       linear algebra (`fractions.Fraction` RREF + Double Description / Farkas
       minimal semiflow enumeration) for P-invariants (`C^T x = 0`) and
       T-invariants (`C y = 0`).
     - Detects deadlocks (zero enabled transitions with shortest firing trace),
       boundedness (`k`-safe places, structural P-invariant boundedness proof,
       and Karp-Miller ancestor-domination unboundedness pump witness),
       mutual-exclusion safety violations (with shortest firing counterexample),
       and exact reachable marking counts.

  3. `tla_refinement_and_invariant`:
     - Finite state-machine safety invariant verification (`AG inv` over reachable
       states with shortest counterexample trace).
     - Exact inductive-invariant verification (`Init => Inv` AND universal
       consecution `Inv /\\ Next => Inv'` over the full state universe, distinguishing
       true safety invariants from genuinely inductive invariants!).
     - TLA+ refinement-mapping verification (`M_low <= M_high`): checks initial
       state simulation `h(Init_low) <= Init_high` and step simulation with
       optional stuttering (`h(s) == h(s')` or `(h(s), h(s')) in Next_high`),
       emitting exact failing concrete trace witnesses on violation.

  4. `crdt_semilattice_law_audit`:
     - Exhaustive algebraic verification of join-semilattice axioms
       (commutativity, associativity, idempotence, plus induced partial-order
       reflexivity, antisymmetry, transitivity, and least-upper-bound property)
       across G-Counter, PN-Counter, G-Set, 2P-Set, OR-Set (add-wins), and
       LWW-Element-Set, with injectable broken merge variants catching exact
       axiom counterexamples.
     - Deterministic PRNG network partition, out-of-order delivery, message drop,
       and duplicate-delivery simulation proving 100% Strong Eventual Consistency
       (SEC) replica convergence (and catching divergence on broken merges).

  5. `monad_functor_category_audit`:
     - Exact finite-category law checker verifying identity morphisms,
       composition typing/closure, left/right unit laws, and associativity across
       all composable triples.
     - Exact covariant/contravariant functor checker verifying `F(id_A) = id_{F(A)}`
       and `F(g o f) = F(g) o F(f)`.
     - Exact monad checker supporting BOTH categorical monads `(T, eta, mu)`
       (endofunctor + naturality of `eta` and `mu` + left/right unit triangles +
       associativity square) AND finite Kleisli `(return, bind)` monads (builtin
       canonical & buggy `maybe`, `either`, `list`, `powerset`, `writer`, `state`,
       plus custom finite tables), returning exact failing witnesses on violations.

  6. `chordal_ssa_register_alloc`:
     - Exact Maximum Cardinality Search (MCS) chordality & Perfect Elimination
       Ordering (PEO) verifier for SSA interference graphs (from edges, adjacency,
       or live-range intervals), emitting certified induced chordless cycles
       (holes of length >= 4) whenever non-chordal (`C_4`, `C_5`, etc.).
     - Optimal reverse-PEO greedy coloring achieving exact chromatic number
       `chi(G) == omega(G)` on chordal graphs (and exact DSATUR + Bron-Kerbosch
       for small non-chordal graphs), plus exact branch-and-bound minimum
       register-spill calculation (unweighted or weighted) when `k < chi(G)` with
       verified post-spill `k`-coloring.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from fractions import Fraction
import json
import math
import re
from typing import Any, Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Version & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

MAX_STRING_LEN = 512
MAX_JSON_ARG_BYTES = 524_288
MAX_ERROR_CHARS = 480
MAX_SERIALIZE_ARRAY = 16_384

# Action 1: CTL Kripke caps
MAX_KRIPKE_STATES = 2_048
MAX_KRIPKE_TRANSITIONS = 32_768
MAX_CTL_FORMULA_LEN = 2_048
MAX_CTL_TOKENS = 512
MAX_CTL_DEPTH = 64
MAX_CTL_FORMULAS_BATCH = 32

# Action 2: Petri Net caps
MAX_PN_PLACES = 128
MAX_PN_TRANSITIONS = 256
MAX_PN_MARKINGS = 20_000
MAX_PN_DEPTH = 1_000
MAX_PN_FARKAS_RAYS = 512
MAX_PN_WEIGHT = 10_000
MAX_PN_INITIAL_TOKENS = 10_000
MAX_PN_WITNESSES = 20

# Action 3: TLA Refinement & Invariant caps
MAX_TLA_STATES = 2_048
MAX_TLA_TRANSITIONS = 32_768
MAX_TLA_VIOLATIONS = 25

# Action 4: CRDT Semilattice & SEC caps
MAX_CRDT_ALGEBRA_STATES = 20
MAX_CRDT_REPLICAS = 16
MAX_CRDT_ROUNDS = 200
MAX_CRDT_TRIALS = 50
MAX_CRDT_ELEMENTS = 128

# Action 5: Category / Functor / Monad caps
MAX_CAT_OBJECTS = 32
MAX_CAT_MORPHISMS = 128
MAX_KLEISLI_VALUES = 16
MAX_KLEISLI_MONAD_VALUES = 64
MAX_KLEISLI_ARROWS = 24

# Action 6: Chordal SSA Register Alloc caps
MAX_SSA_NODES = 256
MAX_SSA_EDGES = 16_384
MAX_SPILL_BB_NODES = 150_000
MAX_EXACT_NONCHORDAL_NODES = 24

VALID_ACTIONS: tuple[str, ...] = (
    "ctl_kripke_model_check",
    "petri_net_reachability_audit",
    "tla_refinement_and_invariant",
    "crdt_semilattice_law_audit",
    "monad_functor_category_audit",
    "chordal_ssa_register_alloc",
)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "temporal_logic_and_crdt_oracle",
        "description": (
            "100% deterministic, zero-fabrication Wave 22B Tool #73: Temporal Logic Model "
            "Checking, Formal Methods & Distributed CRDT Verification Oracle (pure Python "
            "stdlib + NumPy; zero SciPy/SymPy/eval/exec/shell=True/network; guaranteed "
            "strict finite JSON on every return path). Actions: "
            "`ctl_kripke_model_check` (recursive CTL parser & exact Tarski fixed-point "
            "model checker over finite Kripke structures supporting TRUE/FALSE/atomic/"
            "NOT/AND/OR/IMPLIES/IFF/EX/AX/EF/AF/EG/AG/E[p U q]/A[p U q] with shortest "
            "BFS/lasso witness & counterexample traces); "
            "`petri_net_reachability_audit` (bounded BFS marking-graph explorer + exact "
            "rational/integer P-invariant C^T x=0 & T-invariant C y=0 linear algebra, "
            "deadlock discovery, k-boundedness & Karp-Miller unboundedness detection, "
            "and mutual-exclusion safety auditing); "
            "`tla_refinement_and_invariant` (finite state-machine safety invariant AG inv, "
            "inductive-invariant check Init=>Inv & Inv/\\Next=>Inv', and TLA+ stuttering "
            "refinement-mapping verification M_low <= M_high); "
            "`crdt_semilattice_law_audit` (exhaustive join-semilattice commutativity, "
            "associativity, idempotence, partial-order antisymmetry/LUB audit on "
            "G-Counter, PN-Counter, G-Set, 2P-Set, OR-Set, LWW-Element-Set + deterministic "
            "partition/reorder/duplicate SEC convergence simulation); "
            "`monad_functor_category_audit` (exact finite category identity/associativity "
            "checker, functor preservation F(g o f)=F(g) o F(f), and categorical/Kleisli "
            "monad unit & associativity verification with exact failing witnesses); "
            "`chordal_ssa_register_alloc` (exact Maximum Cardinality Search chordality & "
            "Perfect Elimination Ordering verifier, certified chordless-cycle witness on "
            "non-chordal graphs, optimal coloring achieving chi(G)==omega(G) on chordal "
            "SSA graphs, and minimum register-spill calculation when k < chi(G))."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Formal methods, model checking, CRDT, category, or SSA register-allocation action.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters (also accepted as top-level flat keys): "
                        "`ctl_kripke_model_check` -> {states, initial, transitions, labels, formula, formulas, totalize_deadlocks}; "
                        "`petri_net_reachability_audit` -> {places, transitions, initial_marking, max_markings, max_depth, k_bound, mutex_groups, place_invariants_to_verify, transition_invariants_to_verify}; "
                        "`tla_refinement_and_invariant` -> {states, initial, transitions, labels, state_vars, invariant_states, invariant_formula, invariant_predicates, low_machine, high_machine, refinement_map, allow_stuttering}; "
                        "`crdt_semilattice_law_audit` -> {crdt_type, merge_variant, states, lww_bias, run_sec_simulation, num_replicas, num_rounds, num_trials, seed, drop_prob, duplicate_prob, reorder_prob}; "
                        "`monad_functor_category_audit` -> {mode, category, target_category, functor, monad, unit, multiplication, kleisli_monad, domain, values, monad_values, return_map, arrows, bind_table}; "
                        "`chordal_ssa_register_alloc` -> {nodes, edges, adjacency, live_ranges, half_open, num_registers, k, spill_costs}."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

OPENAI_TEMPORAL_LOGIC_AND_CRDT_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
TEMPORAL_LOGIC_AND_CRDT_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the canonical OpenAI function-calling tool schema."""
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
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value detected: {val!r}")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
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
    """Guarantee strictly finite JSON serializability (`allow_nan=False`) on EVERY path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict oracle result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "oracle": "temporal_logic_and_crdt_oracle",
            "version": ORACLE_VERSION,
            "error": _truncate_err(
                f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"
            ),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": False,
        "oracle": "temporal_logic_and_crdt_oracle",
        "version": ORACLE_VERSION,
        "error": _truncate_err(msg),
    }
    for k, v in extra.items():
        if isinstance(v, (str, bool, int)):
            payload[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            payload[k] = v
    return _finalize_result(payload)


def _as_str(val: Any, name: str, *, default: str | None = None, max_len: int = MAX_STRING_LEN) -> str:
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
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ValueError(f"Parameter '{name}' must be an exact finite integer")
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
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a float, not bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be numeric, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {fv!r}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _normalize_id(val: Any, name: str) -> str:
    if isinstance(val, bool):
        raise ValueError(f"Identifier '{name}' cannot be a boolean")
    if isinstance(val, (int, np.integer)):
        s = str(int(val))
    elif isinstance(val, str):
        s = val.strip()
    else:
        raise ValueError(f"Identifier '{name}' must be a string or int, got {type(val).__name__}")
    if not s or len(s) > MAX_STRING_LEN:
        raise ValueError(f"Identifier '{name}' must be non-empty and <= {MAX_STRING_LEN} chars")
    return s


def _parse_finite_fsm(
    spec: dict[str, Any],
    *,
    prefix: str,
    max_states: int,
    max_transitions: int,
) -> dict[str, Any]:
    """Validate and normalize a finite state machine / Kripke transition system."""
    raw_states = spec.get("states")
    if not isinstance(raw_states, list) or len(raw_states) == 0:
        raise ValueError(f"{prefix}'states' must be a non-empty list")
    if len(raw_states) > max_states:
        raise ValueError(f"{prefix}'states' exceeds cap ({max_states}), got {len(raw_states)}")

    states: list[str] = []
    state_to_idx: dict[str, int] = {}
    for idx, rs in enumerate(raw_states):
        sid = _normalize_id(rs, f"{prefix}states[{idx}]")
        if sid in state_to_idx:
            raise ValueError(f"{prefix}duplicate state name '{sid}'")
        state_to_idx[sid] = len(states)
        states.append(sid)

    raw_init = spec.get("initial")
    if raw_init is None:
        raw_init = spec.get("initial_states")
    if isinstance(raw_init, (str, int)) and not isinstance(raw_init, bool):
        raw_init_list: list[Any] = [raw_init]
    elif isinstance(raw_init, list) and len(raw_init) > 0:
        raw_init_list = raw_init
    else:
        raise ValueError(f"{prefix}'initial' must be a non-empty list (or state id)")

    initial_indices: list[int] = []
    seen_init: set[int] = set()
    for idx, ri in enumerate(raw_init_list):
        sid = _normalize_id(ri, f"{prefix}initial[{idx}]")
        if sid not in state_to_idx:
            raise ValueError(f"{prefix}initial state '{sid}' is not in states")
        sidx = state_to_idx[sid]
        if sidx not in seen_init:
            seen_init.add(sidx)
            initial_indices.append(sidx)

    raw_trans = spec.get("transitions")
    if raw_trans is None:
        raw_trans = {}
    succ: list[set[int]] = [set() for _ in states]
    pre: list[set[int]] = [set() for _ in states]
    edge_count = 0

    if isinstance(raw_trans, dict):
        for raw_src, raw_dsts in raw_trans.items():
            src_id = _normalize_id(raw_src, f"{prefix}transitions key")
            if src_id not in state_to_idx:
                raise ValueError(f"{prefix}transition source '{src_id}' is not in states")
            u = state_to_idx[src_id]
            if not isinstance(raw_dsts, list):
                raise ValueError(f"{prefix}transitions['{src_id}'] must be a list of target states")
            for raw_dst in raw_dsts:
                dst_id = _normalize_id(raw_dst, f"{prefix}transitions['{src_id}']")
                if dst_id not in state_to_idx:
                    raise ValueError(f"{prefix}transition target '{dst_id}' is not in states")
                v = state_to_idx[dst_id]
                if v not in succ[u]:
                    edge_count += 1
                    if edge_count > max_transitions:
                        raise ValueError(f"{prefix}transitions exceed cap ({max_transitions})")
                    succ[u].add(v)
                    pre[v].add(u)
    elif isinstance(raw_trans, list):
        for idx, edge in enumerate(raw_trans):
            if isinstance(edge, (list, tuple)) and len(edge) == 2:
                raw_src, raw_dst = edge[0], edge[1]
            elif isinstance(edge, dict) and "from" in edge and "to" in edge:
                raw_src, raw_dst = edge["from"], edge["to"]
            else:
                raise ValueError(
                    f"{prefix}transitions[{idx}] must be [src, dst] or {{'from': src, 'to': dst}}"
                )
            src_id = _normalize_id(raw_src, f"{prefix}transitions[{idx}].from")
            dst_id = _normalize_id(raw_dst, f"{prefix}transitions[{idx}].to")
            if src_id not in state_to_idx:
                raise ValueError(f"{prefix}transition source '{src_id}' is not in states")
            if dst_id not in state_to_idx:
                raise ValueError(f"{prefix}transition target '{dst_id}' is not in states")
            u = state_to_idx[src_id]
            v = state_to_idx[dst_id]
            if v not in succ[u]:
                edge_count += 1
                if edge_count > max_transitions:
                    raise ValueError(f"{prefix}transitions exceed cap ({max_transitions})")
                succ[u].add(v)
                pre[v].add(u)
    else:
        raise ValueError(f"{prefix}'transitions' must be a dict or list of [src, dst] pairs")

    raw_labels = spec.get("labels")
    labels: list[set[str]] = [set() for _ in states]
    if raw_labels is not None:
        if not isinstance(raw_labels, dict):
            raise ValueError(f"{prefix}'labels' must be a dict mapping state -> list of propositions")
        for raw_st, props in raw_labels.items():
            sid = _normalize_id(raw_st, f"{prefix}labels key")
            if sid not in state_to_idx:
                raise ValueError(f"{prefix}label state '{sid}' is not in states")
            if not isinstance(props, list):
                raise ValueError(f"{prefix}labels['{sid}'] must be a list of strings")
            idx = state_to_idx[sid]
            for p_item in props:
                prop_name = _as_str(p_item, f"{prefix}labels['{sid}'] proposition")
                if not prop_name:
                    raise ValueError(f"{prefix}empty proposition name in labels['{sid}']")
                labels[idx].add(prop_name)

    return {
        "states": states,
        "state_to_idx": state_to_idx,
        "initial_indices": initial_indices,
        "succ": succ,
        "pre": pre,
        "edge_count": edge_count,
        "labels": labels,
    }


def _bfs_shortest_path(
    sources: set[int],
    targets: set[int],
    succ: list[set[int]],
    *,
    allowed_intermediate: set[int] | None = None,
) -> list[int] | None:
    """Deterministic BFS returning a shortest path [s0, ..., sk] with s0 in sources, sk in targets."""
    if not sources or not targets:
        return None
    for s in sorted(sources):
        if s in targets:
            return [s]

    parent: dict[int, int | None] = {}
    queue: deque[int] = deque()
    for s in sorted(sources):
        if allowed_intermediate is not None and s not in allowed_intermediate:
            continue
        parent[s] = None
        queue.append(s)

    while queue:
        u = queue.popleft()
        for v in sorted(succ[u]):
            if v in targets:
                path = [v]
                cur: int | None = u
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path
            if v not in parent:
                if allowed_intermediate is None or v in allowed_intermediate:
                    parent[v] = u
                    queue.append(v)
    return None


def _tarjan_sccs(nodes: set[int], succ: list[set[int]]) -> list[list[int]]:
    """Iterative Tarjan SCC over induced subgraph on `nodes` (no Python recursion limit risk)."""
    index_counter = 0
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    on_stack: set[int] = set()
    stack: list[int] = []
    sccs: list[list[int]] = []

    for start in sorted(nodes):
        if start in indices:
            continue
        call_stack: list[tuple[int, list[int], int]] = []
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)
        nbrs0 = sorted(v for v in succ[start] if v in nodes)
        call_stack.append((start, nbrs0, 0))

        while call_stack:
            u, nbrs, pos = call_stack[-1]
            if pos < len(nbrs):
                call_stack[-1] = (u, nbrs, pos + 1)
                w = nbrs[pos]
                if w not in indices:
                    indices[w] = index_counter
                    lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, sorted(x for x in succ[w] if x in nodes), 0))
                elif w in on_stack:
                    if indices[w] < lowlink[u]:
                        lowlink[u] = indices[w]
            else:
                call_stack.pop()
                if lowlink[u] == indices[u]:
                    comp: list[int] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == u:
                            break
                    sccs.append(comp)
                if call_stack:
                    parent_u = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent_u]:
                        lowlink[parent_u] = lowlink[u]
    return sccs


def _find_lasso_in_region(
    sources: set[int],
    region: set[int],
    succ: list[set[int]],
) -> tuple[list[int], list[int]] | None:
    """Find shortest verified lasso (stem, cycle) starting in `sources` and staying inside `region`."""
    valid_sources = sources & region
    if not valid_sources:
        return None
    sccs = _tarjan_sccs(region, succ)
    scc_of: dict[int, set[int]] = {}
    cycle_nodes: set[int] = set()
    for comp in sccs:
        cset = set(comp)
        is_nontrivial = len(comp) >= 2 or (len(comp) == 1 and comp[0] in succ[comp[0]])
        if is_nontrivial:
            for node in comp:
                scc_of[node] = cset
                cycle_nodes.add(node)
    if not cycle_nodes:
        return None

    stem = _bfs_shortest_path(valid_sources, cycle_nodes, succ, allowed_intermediate=region)
    if stem is None:
        return None
    anchor = stem[-1]
    cset = scc_of[anchor]
    if anchor in succ[anchor]:
        cycle = [anchor, anchor]
    else:
        first_hops = {v for v in succ[anchor] if v in cset}
        back_path = _bfs_shortest_path(first_hops, {anchor}, succ, allowed_intermediate=cset)
        if back_path is None:
            return None
        cycle = [anchor] + back_path
    return stem, cycle


# ===========================================================================
# ACTION 1: CTL Kripke Model Checker (`ctl_kripke_model_check`)
# ===========================================================================
_CTL_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.:]*")

_CTL_UNARY_TEMPORAL = {"EX", "AX", "EF", "AF", "EG", "AG"}


def _tokenize_ctl(formula: str) -> list[tuple[str, str]]:
    """Lex a CTL formula into deterministic (kind, text) tokens."""
    if not isinstance(formula, str):
        raise ValueError(f"CTL formula must be a string, got {type(formula).__name__}")
    if len(formula) > MAX_CTL_FORMULA_LEN:
        raise ValueError(f"CTL formula exceeds max length ({MAX_CTL_FORMULA_LEN})")
    s = formula.strip()
    if not s:
        raise ValueError("CTL formula must be non-empty")

    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if len(tokens) >= MAX_CTL_TOKENS:
            raise ValueError(f"CTL formula exceeds token cap ({MAX_CTL_TOKENS})")

        # Multi-char operators
        if s.startswith("<->", i) or s.startswith("<=>", i):
            tokens.append(("IFF", s[i : i + 3]))
            i += 3
            continue
        if s.startswith("->", i) or s.startswith("=>", i):
            tokens.append(("IMPLIES", s[i : i + 2]))
            i += 2
            continue
        if s.startswith("&&", i) or s.startswith("/\\", i):
            tokens.append(("AND", s[i : i + 2]))
            i += 2
            continue
        if s.startswith("||", i) or s.startswith("\\/", i):
            tokens.append(("OR", s[i : i + 2]))
            i += 2
            continue

        # Single-char punctuation & Unicode operators
        if ch == "(":
            tokens.append(("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(("RPAREN", ")"))
            i += 1
            continue
        if ch == "[":
            tokens.append(("LBRACK", "["))
            i += 1
            continue
        if ch == "]":
            tokens.append(("RBRACK", "]"))
            i += 1
            continue
        if ch in ("!", "~", "¬"):
            tokens.append(("NOT", ch))
            i += 1
            continue
        if ch in ("&", "∧"):
            tokens.append(("AND", ch))
            i += 1
            continue
        if ch in ("|", "∨"):
            tokens.append(("OR", ch))
            i += 1
            continue
        if ch == "→":
            tokens.append(("IMPLIES", ch))
            i += 1
            continue
        if ch == "↔":
            tokens.append(("IFF", ch))
            i += 1
            continue
        if ch == "⊤" or (ch == "1" and (i + 1 == n or not s[i + 1].isalnum())):
            tokens.append(("TRUE", ch))
            i += 1
            continue
        if ch == "⊥" or (ch == "0" and (i + 1 == n or not s[i + 1].isalnum())):
            tokens.append(("FALSE", ch))
            i += 1
            continue

        m = _CTL_IDENT_RE.match(s, i)
        if m is not None:
            word = m.group(0)
            i = m.end()
            upper = word.upper()
            if word in _CTL_UNARY_TEMPORAL:
                tokens.append((word, word))
            elif word in ("E", "A"):
                # Peek past whitespace to see if `[` follows for E[p U q] / A[p U q]
                j = i
                while j < n and s[j].isspace():
                    j += 1
                if j < n and s[j] == "[":
                    tokens.append((f"{word}_QUANT", word))
                else:
                    tokens.append(("ATOM", word))
            elif word == "U":
                tokens.append(("UNTIL", "U"))
            elif upper == "TRUE":
                tokens.append(("TRUE", "TRUE"))
            elif upper == "FALSE":
                tokens.append(("FALSE", "FALSE"))
            elif upper == "NOT":
                tokens.append(("NOT", "NOT"))
            elif upper == "AND":
                tokens.append(("AND", "AND"))
            elif upper == "OR":
                tokens.append(("OR", "OR"))
            elif upper == "IMPLIES":
                tokens.append(("IMPLIES", "IMPLIES"))
            elif upper == "IFF":
                tokens.append(("IFF", "IFF"))
            else:
                tokens.append(("ATOM", word))
            continue

        raise ValueError(f"Unexpected character {ch!r} at position {i} in CTL formula {formula!r}")

    tokens.append(("EOF", ""))
    return tokens


class _CTLParser:
    """Recursive-descent parser for full CTL with strict depth guard."""

    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _peek(self) -> tuple[str, str]:
        return self.tokens[self.pos]

    def _consume(self, expected_kind: str | None = None) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        if expected_kind is not None and tok[0] != expected_kind:
            raise ValueError(
                f"CTL parse error: expected {expected_kind}, got {tok[0]} ({tok[1]!r}) at token {self.pos}"
            )
        self.pos += 1
        return tok

    def parse(self) -> tuple[Any, ...]:
        node = self._parse_iff(0)
        if self._peek()[0] != "EOF":
            tok = self._peek()
            raise ValueError(
                f"CTL parse error: unexpected trailing token {tok[0]} ({tok[1]!r}) at token {self.pos}"
            )
        return node

    def _check_depth(self, depth: int) -> None:
        if depth > MAX_CTL_DEPTH:
            raise ValueError(f"CTL formula nesting depth exceeds cap ({MAX_CTL_DEPTH})")

    def _parse_iff(self, depth: int) -> tuple[Any, ...]:
        self._check_depth(depth)
        left = self._parse_implies(depth + 1)
        if self._peek()[0] == "IFF":
            self._consume("IFF")
            right = self._parse_iff(depth + 1)
            return ("IFF", left, right)
        return left

    def _parse_implies(self, depth: int) -> tuple[Any, ...]:
        self._check_depth(depth)
        left = self._parse_or(depth + 1)
        if self._peek()[0] == "IMPLIES":
            self._consume("IMPLIES")
            right = self._parse_implies(depth + 1)
            return ("IMPLIES", left, right)
        return left

    def _parse_or(self, depth: int) -> tuple[Any, ...]:
        self._check_depth(depth)
        node = self._parse_and(depth + 1)
        while self._peek()[0] == "OR":
            self._consume("OR")
            rhs = self._parse_and(depth + 1)
            node = ("OR", node, rhs)
        return node

    def _parse_and(self, depth: int) -> tuple[Any, ...]:
        self._check_depth(depth)
        node = self._parse_unary(depth + 1)
        while self._peek()[0] == "AND":
            self._consume("AND")
            rhs = self._parse_unary(depth + 1)
            node = ("AND", node, rhs)
        return node

    def _parse_unary(self, depth: int) -> tuple[Any, ...]:
        self._check_depth(depth)
        kind = self._peek()[0]
        if kind == "NOT":
            self._consume("NOT")
            return ("NOT", self._parse_unary(depth + 1))
        if kind in _CTL_UNARY_TEMPORAL:
            self._consume(kind)
            return (kind, self._parse_unary(depth + 1))
        return self._parse_primary(depth + 1)

    def _parse_primary(self, depth: int) -> tuple[Any, ...]:
        self._check_depth(depth)
        kind, text = self._peek()
        if kind == "TRUE":
            self._consume("TRUE")
            return ("TRUE",)
        if kind == "FALSE":
            self._consume("FALSE")
            return ("FALSE",)
        if kind == "ATOM":
            self._consume("ATOM")
            return ("ATOM", text)
        if kind == "LPAREN":
            self._consume("LPAREN")
            inner = self._parse_iff(depth + 1)
            self._consume("RPAREN")
            return inner
        if kind in ("E_QUANT", "A_QUANT"):
            quant = "EU" if kind == "E_QUANT" else "AU"
            self._consume(kind)
            self._consume("LBRACK")
            lhs = self._parse_iff(depth + 1)
            self._consume("UNTIL")
            rhs = self._parse_iff(depth + 1)
            self._consume("RBRACK")
            return (quant, lhs, rhs)
        raise ValueError(
            f"CTL parse error: unexpected token {kind} ({text!r}) at token {self.pos}"
        )


def _parse_ctl_formula(formula: str) -> tuple[Any, ...]:
    tokens = _tokenize_ctl(formula)
    return _CTLParser(tokens).parse()


def _format_ctl_ast(node: tuple[Any, ...]) -> str:
    op = node[0]
    if op in ("TRUE", "FALSE"):
        return op
    if op == "ATOM":
        return str(node[1])
    if op == "NOT":
        sub = node[1]
        sub_s = _format_ctl_ast(sub)
        return f"NOT {sub_s}" if sub[0] in ("TRUE", "FALSE", "ATOM", "EU", "AU") else f"NOT ({sub_s})"
    if op in _CTL_UNARY_TEMPORAL:
        sub = node[1]
        sub_s = _format_ctl_ast(sub)
        return f"{op} {sub_s}" if sub[0] in ("TRUE", "FALSE", "ATOM", "EU", "AU") else f"{op} ({sub_s})"
    if op == "EU":
        return f"E[{_format_ctl_ast(node[1])} U {_format_ctl_ast(node[2])}]"
    if op == "AU":
        return f"A[{_format_ctl_ast(node[1])} U {_format_ctl_ast(node[2])}]"
    if op in ("AND", "OR", "IMPLIES", "IFF"):
        return f"({_format_ctl_ast(node[1])} {op} {_format_ctl_ast(node[2])})"
    raise ValueError(f"Unknown CTL AST node operator: {op!r}")


def _ctl_ast_atoms(node: tuple[Any, ...], out: set[str]) -> None:
    op = node[0]
    if op == "ATOM":
        out.add(str(node[1]))
    elif len(node) == 2:
        _ctl_ast_atoms(node[1], out)
    elif len(node) == 3:
        _ctl_ast_atoms(node[1], out)
        _ctl_ast_atoms(node[2], out)


def _ctl_has_temporal(node: tuple[Any, ...]) -> bool:
    op = node[0]
    if op in _CTL_UNARY_TEMPORAL or op in ("EU", "AU"):
        return True
    if len(node) == 2:
        return _ctl_has_temporal(node[1])
    if len(node) == 3:
        return _ctl_has_temporal(node[1]) or _ctl_has_temporal(node[2])
    return False


def _evaluate_ctl_over_kripke(
    ast_node: tuple[Any, ...],
    *,
    states: list[str],
    initial_indices: list[int],
    succ: list[set[int]],
    pre: list[set[int]],
    labels: list[set[str]],
) -> dict[str, Any]:
    """Exact Tarski least/greatest fixed-point CTL model checker + shortest witness/counterexample."""
    n = len(states)
    all_states: set[int] = set(range(n))
    initial_set: set[int] = set(initial_indices)
    memo: dict[tuple[Any, ...], set[int]] = {}
    fp_diagnostics: list[dict[str, Any]] = []

    def pre_exists(target: set[int]) -> set[int]:
        res: set[int] = set()
        for t in target:
            res.update(pre[t])
        return res

    def pre_forall(target: set[int]) -> set[int]:
        # Exact dual S \ Pre_exists(S \ target): states whose EVERY successor lies in target
        return all_states - pre_exists(all_states - target)

    def sat(node: tuple[Any, ...]) -> set[int]:
        if node in memo:
            return memo[node]
        op = node[0]
        if op == "TRUE":
            ans = set(all_states)
        elif op == "FALSE":
            ans = set()
        elif op == "ATOM":
            prop = str(node[1])
            ans = {i for i in range(n) if prop in labels[i]}
        elif op == "NOT":
            ans = all_states - sat(node[1])
        elif op == "AND":
            ans = sat(node[1]) & sat(node[2])
        elif op == "OR":
            ans = sat(node[1]) | sat(node[2])
        elif op == "IMPLIES":
            ans = (all_states - sat(node[1])) | sat(node[2])
        elif op == "IFF":
            a = sat(node[1])
            b = sat(node[2])
            ans = (a & b) | ((all_states - a) & (all_states - b))
        elif op == "EX":
            ans = pre_exists(sat(node[1]))
        elif op == "AX":
            ans = pre_forall(sat(node[1]))
        elif op == "EF":
            # lfp Z. (phi | EX Z)
            z = set(sat(node[1]))
            init_sz = len(z)
            iters = 0
            while True:
                iters += 1
                z_next = z | pre_exists(z)
                if z_next == z:
                    break
                z = z_next
            fp_diagnostics.append({
                "operator": "EF",
                "subformula": _format_ctl_ast(node),
                "fixed_point": "least",
                "iterations": iters,
                "initial_set_size": init_sz,
                "final_set_size": len(z),
            })
            ans = z
        elif op == "AG":
            # gfp Z. (phi & AX Z)
            z = set(sat(node[1]))
            init_sz = len(z)
            iters = 0
            while True:
                iters += 1
                z_next = z & pre_forall(z)
                if z_next == z:
                    break
                z = z_next
            fp_diagnostics.append({
                "operator": "AG",
                "subformula": _format_ctl_ast(node),
                "fixed_point": "greatest",
                "iterations": iters,
                "initial_set_size": init_sz,
                "final_set_size": len(z),
            })
            ans = z
        elif op == "EG":
            # gfp Z. (phi & EX Z)
            z = set(sat(node[1]))
            init_sz = len(z)
            iters = 0
            while True:
                iters += 1
                z_next = z & pre_exists(z)
                if z_next == z:
                    break
                z = z_next
            fp_diagnostics.append({
                "operator": "EG",
                "subformula": _format_ctl_ast(node),
                "fixed_point": "greatest",
                "iterations": iters,
                "initial_set_size": init_sz,
                "final_set_size": len(z),
            })
            ans = z
        elif op == "AF":
            # lfp Z. (phi | AX Z)
            z = set(sat(node[1]))
            init_sz = len(z)
            iters = 0
            while True:
                iters += 1
                z_next = z | pre_forall(z)
                if z_next == z:
                    break
                z = z_next
            fp_diagnostics.append({
                "operator": "AF",
                "subformula": _format_ctl_ast(node),
                "fixed_point": "least",
                "iterations": iters,
                "initial_set_size": init_sz,
                "final_set_size": len(z),
            })
            ans = z
        elif op == "EU":
            # lfp Z. (psi | (phi & EX Z))
            p_set = sat(node[1])
            z = set(sat(node[2]))
            init_sz = len(z)
            iters = 0
            while True:
                iters += 1
                z_next = z | (p_set & pre_exists(z))
                if z_next == z:
                    break
                z = z_next
            fp_diagnostics.append({
                "operator": "EU",
                "subformula": _format_ctl_ast(node),
                "fixed_point": "least",
                "iterations": iters,
                "initial_set_size": init_sz,
                "final_set_size": len(z),
            })
            ans = z
        elif op == "AU":
            # lfp Z. (psi | (phi & AX Z))
            p_set = sat(node[1])
            z = set(sat(node[2]))
            init_sz = len(z)
            iters = 0
            while True:
                iters += 1
                z_next = z | (p_set & pre_forall(z))
                if z_next == z:
                    break
                z = z_next
            fp_diagnostics.append({
                "operator": "AU",
                "subformula": _format_ctl_ast(node),
                "fixed_point": "least",
                "iterations": iters,
                "initial_set_size": init_sz,
                "final_set_size": len(z),
            })
            ans = z
        else:
            raise ValueError(f"Unsupported CTL AST operator: {op!r}")

        memo[node] = ans
        return ans

    sat_root = sat(ast_node)
    all_init_sat = initial_set.issubset(sat_root)
    some_init_sat = bool(initial_set & sat_root)
    failing_init = sorted(states[i] for i in (initial_set - sat_root))
    sat_init = sorted(states[i] for i in (initial_set & sat_root))

    def _verify_path(idx_path: list[int]) -> bool:
        if not idx_path or idx_path[0] not in initial_set:
            return False
        for a, b in zip(idx_path, idx_path[1:]):
            if b not in succ[a]:
                return False
        return True

    # Synthesize exact shortest witness or counterexample trace
    trace_info: dict[str, Any] = {
        "kind": "none",
        "trace": None,
        "length": None,
        "cycle_start_index": None,
        "verified_valid_trace": True,
    }

    top_op = ast_node[0]
    if top_op == "EF" and some_init_sat:
        target = sat(ast_node[1])
        p_idx = _bfs_shortest_path(initial_set & sat_root, target, succ)
        if p_idx is not None:
            valid = _verify_path(p_idx) and (p_idx[-1] in target)
            trace_info = {
                "kind": "ef_witness",
                "trace": [states[i] for i in p_idx],
                "length": len(p_idx) - 1,
                "cycle_start_index": None,
                "verified_valid_trace": valid,
            }
    elif top_op == "AG" and not all_init_sat:
        bad = all_states - sat(ast_node[1])
        p_idx = _bfs_shortest_path(initial_set - sat_root, bad, succ)
        if p_idx is not None:
            valid = _verify_path(p_idx) and (p_idx[-1] in bad)
            trace_info = {
                "kind": "ag_counterexample",
                "trace": [states[i] for i in p_idx],
                "length": len(p_idx) - 1,
                "cycle_start_index": None,
                "verified_valid_trace": valid,
            }
    elif top_op == "NOT" and ast_node[1][0] == "EF" and not all_init_sat:
        target = sat(ast_node[1][1])
        p_idx = _bfs_shortest_path(initial_set - sat_root, target, succ)
        if p_idx is not None:
            valid = _verify_path(p_idx) and (p_idx[-1] in target)
            trace_info = {
                "kind": "not_ef_counterexample",
                "trace": [states[i] for i in p_idx],
                "length": len(p_idx) - 1,
                "cycle_start_index": None,
                "verified_valid_trace": valid,
            }
    elif top_op == "EU" and some_init_sat:
        p_set = sat(ast_node[1])
        q_set = sat(ast_node[2])
        p_idx = _bfs_shortest_path(initial_set & sat_root, q_set, succ, allowed_intermediate=p_set)
        if p_idx is not None:
            valid = (
                _verify_path(p_idx)
                and (p_idx[-1] in q_set)
                and all(x in p_set for x in p_idx[:-1])
            )
            trace_info = {
                "kind": "eu_witness",
                "trace": [states[i] for i in p_idx],
                "length": len(p_idx) - 1,
                "cycle_start_index": None,
                "verified_valid_trace": valid,
            }
    elif top_op == "EX" and some_init_sat:
        target = sat(ast_node[1])
        for s0 in sorted(initial_set & sat_root):
            cands = sorted(v for v in succ[s0] if v in target)
            if cands:
                p_idx = [s0, cands[0]]
                trace_info = {
                    "kind": "ex_witness",
                    "trace": [states[i] for i in p_idx],
                    "length": 1,
                    "cycle_start_index": None,
                    "verified_valid_trace": _verify_path(p_idx) and (cands[0] in target),
                }
                break
    elif top_op == "AX" and not all_init_sat:
        bad = all_states - sat(ast_node[1])
        for s0 in sorted(initial_set - sat_root):
            cands = sorted(v for v in succ[s0] if v in bad)
            if cands:
                p_idx = [s0, cands[0]]
                trace_info = {
                    "kind": "ax_counterexample",
                    "trace": [states[i] for i in p_idx],
                    "length": 1,
                    "cycle_start_index": None,
                    "verified_valid_trace": _verify_path(p_idx) and (cands[0] in bad),
                }
                break
    elif top_op == "EG" and some_init_sat:
        lasso = _find_lasso_in_region(initial_set & sat_root, sat_root, succ)
        if lasso is not None:
            stem, cycle = lasso
            full = stem + cycle[1:]
            valid = _verify_path(full) and all(x in sat(ast_node[1]) for x in full) and (full[-1] == stem[-1])
            trace_info = {
                "kind": "eg_lasso_witness",
                "trace": [states[i] for i in full],
                "stem": [states[i] for i in stem],
                "cycle": [states[i] for i in cycle],
                "length": len(full) - 1,
                "cycle_start_index": len(stem) - 1,
                "verified_valid_trace": valid,
            }
    elif top_op == "AF" and not all_init_sat:
        eg_not_phi = sat(("EG", ("NOT", ast_node[1])))
        lasso = _find_lasso_in_region(initial_set - sat_root, eg_not_phi, succ)
        if lasso is not None:
            stem, cycle = lasso
            full = stem + cycle[1:]
            not_phi = all_states - sat(ast_node[1])
            valid = _verify_path(full) and all(x in not_phi for x in full) and (full[-1] == stem[-1])
            trace_info = {
                "kind": "af_lasso_counterexample",
                "trace": [states[i] for i in full],
                "stem": [states[i] for i in stem],
                "cycle": [states[i] for i in cycle],
                "length": len(full) - 1,
                "cycle_start_index": len(stem) - 1,
                "verified_valid_trace": valid,
            }
    elif top_op == "AU" and not all_init_sat:
        p_set = sat(ast_node[1])
        q_set = sat(ast_node[2])
        not_q = all_states - q_set
        neither = (all_states - p_set) & not_q
        p_idx = _bfs_shortest_path(initial_set - sat_root, neither, succ, allowed_intermediate=not_q)
        if p_idx is not None:
            valid = (
                _verify_path(p_idx)
                and (p_idx[-1] in neither)
                and all(x in not_q for x in p_idx)
            )
            trace_info = {
                "kind": "au_finite_counterexample",
                "trace": [states[i] for i in p_idx],
                "length": len(p_idx) - 1,
                "cycle_start_index": None,
                "verified_valid_trace": valid,
            }
        else:
            eg_not_q = sat(("EG", ("NOT", ast_node[2])))
            lasso = _find_lasso_in_region(initial_set - sat_root, eg_not_q, succ)
            if lasso is not None:
                stem, cycle = lasso
                full = stem + cycle[1:]
                valid = _verify_path(full) and all(x in not_q for x in full) and (full[-1] == stem[-1])
                trace_info = {
                    "kind": "au_lasso_counterexample",
                    "trace": [states[i] for i in full],
                    "stem": [states[i] for i in stem],
                    "cycle": [states[i] for i in cycle],
                    "length": len(full) - 1,
                    "cycle_start_index": len(stem) - 1,
                    "verified_valid_trace": valid,
                }

    atoms: set[str] = set()
    _ctl_ast_atoms(ast_node, atoms)

    return {
        "canonical_formula": _format_ctl_ast(ast_node),
        "atomic_propositions_referenced": sorted(atoms),
        "satisfying_states": sorted(states[i] for i in sat_root),
        "satisfying_count": len(sat_root),
        "violating_states": sorted(states[i] for i in (all_states - sat_root)),
        "initial_verdict": all_init_sat,
        "all_initial_satisfy": all_init_sat,
        "some_initial_satisfies": some_init_sat,
        "satisfying_initial_states": sat_init,
        "failing_initial_states": failing_init,
        "fixed_point_diagnostics": fp_diagnostics,
        "witness_or_counterexample": trace_info,
        "trace": trace_info.get("trace"),
    }


def solve_ctl_kripke_model_check(params: dict[str, Any]) -> dict[str, Any]:
    """Action 1: Exact CTL recursive parser and Tarski fixed-point model checker."""
    fsm = _parse_finite_fsm(
        params,
        prefix="",
        max_states=MAX_KRIPKE_STATES,
        max_transitions=MAX_KRIPKE_TRANSITIONS,
    )
    states: list[str] = fsm["states"]
    initial_indices: list[int] = fsm["initial_indices"]
    succ: list[set[int]] = fsm["succ"]
    pre: list[set[int]] = fsm["pre"]
    labels: list[set[str]] = fsm["labels"]

    deadlock_indices = [i for i in range(len(states)) if len(succ[i]) == 0]
    deadlock_states = [states[i] for i in deadlock_indices]
    is_left_total = len(deadlock_indices) == 0

    totalize_deadlocks = _as_bool(params.get("totalize_deadlocks"), "totalize_deadlocks", default=False)
    if totalize_deadlocks and deadlock_indices:
        for i in deadlock_indices:
            succ[i].add(i)
            pre[i].add(i)

    raw_formula = params.get("formula")
    raw_formulas = params.get("formulas")
    if raw_formula is None and raw_formulas is None:
        raise ValueError("Missing required 'formula' (or 'formulas') parameter for CTL model checking")

    if raw_formula is not None:
        f_str = _as_str(raw_formula, "formula", max_len=MAX_CTL_FORMULA_LEN)
        ast_node = _parse_ctl_formula(f_str)
        eval_res = _evaluate_ctl_over_kripke(
            ast_node,
            states=states,
            initial_indices=initial_indices,
            succ=succ,
            pre=pre,
            labels=labels,
        )
        return {
            "ok": True,
            "action": "ctl_kripke_model_check",
            "oracle": "temporal_logic_and_crdt_oracle",
            "version": ORACLE_VERSION,
            "formula": f_str,
            "state_count": len(states),
            "transition_count": sum(len(s) for s in succ),
            "initial_states": [states[i] for i in initial_indices],
            "is_left_total": is_left_total,
            "deadlock_states": deadlock_states,
            "totalize_deadlocks_applied": bool(totalize_deadlocks and deadlock_indices),
            **eval_res,
            "verified": bool(eval_res["witness_or_counterexample"]["verified_valid_trace"]),
        }

    # Batch formula evaluation
    if not isinstance(raw_formulas, list) or len(raw_formulas) == 0:
        raise ValueError("'formulas' must be a non-empty list of CTL formula strings")
    if len(raw_formulas) > MAX_CTL_FORMULAS_BATCH:
        raise ValueError(f"'formulas' exceeds batch cap ({MAX_CTL_FORMULAS_BATCH})")

    batch_results: list[dict[str, Any]] = []
    for idx, rf in enumerate(raw_formulas):
        f_str = _as_str(rf, f"formulas[{idx}]", max_len=MAX_CTL_FORMULA_LEN)
        ast_node = _parse_ctl_formula(f_str)
        er = _evaluate_ctl_over_kripke(
            ast_node,
            states=states,
            initial_indices=initial_indices,
            succ=succ,
            pre=pre,
            labels=labels,
        )
        batch_results.append({"formula": f_str, **er})

    all_passed = all(r["initial_verdict"] for r in batch_results)
    all_traces_valid = all(r["witness_or_counterexample"]["verified_valid_trace"] for r in batch_results)
    return {
        "ok": True,
        "action": "ctl_kripke_model_check",
        "oracle": "temporal_logic_and_crdt_oracle",
        "version": ORACLE_VERSION,
        "state_count": len(states),
        "transition_count": sum(len(s) for s in succ),
        "initial_states": [states[i] for i in initial_indices],
        "is_left_total": is_left_total,
        "deadlock_states": deadlock_states,
        "totalize_deadlocks_applied": bool(totalize_deadlocks and deadlock_indices),
        "formula_count": len(batch_results),
        "all_formulas_hold": all_passed,
        "results": batch_results,
        "verified": bool(all_traces_valid),
    }


# ===========================================================================
# ACTION 2: Petri Net Reachability & P/T-Invariant Audit
# ===========================================================================
def _primitive_int_vector(fracs: Sequence[Fraction]) -> list[int]:
    """Scale a rational vector to a primitive integer vector with positive leading nonzero entry."""
    if all(f == 0 for f in fracs):
        return [0] * len(fracs)
    lcm_den = 1
    for f in fracs:
        lcm_den = math.lcm(lcm_den, f.denominator)
    ints = [int(f * lcm_den) for f in fracs]
    g = 0
    for v in ints:
        g = math.gcd(g, abs(v))
    if g > 1:
        ints = [v // g for v in ints]
    for v in ints:
        if v != 0:
            if v < 0:
                ints = [-x for x in ints]
            break
    return ints


def _exact_rational_nullspace(matrix_rows: list[list[int]], num_cols: int) -> tuple[int, list[list[int]]]:
    """Compute exact rank and primitive integer nullspace basis of M x = 0 via Fraction RREF."""
    if num_cols == 0:
        return 0, []
    if not matrix_rows:
        basis = [[1 if j == i else 0 for j in range(num_cols)] for i in range(num_cols)]
        return 0, basis

    mat: list[list[Fraction]] = [[Fraction(v) for v in row] for row in matrix_rows]
    m = len(mat)
    n = num_cols
    pivot_cols: list[int] = []
    r = 0

    for c in range(n):
        if r >= m:
            break
        piv = -1
        for i in range(r, m):
            if mat[i][c] != 0:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            mat[r], mat[piv] = mat[piv], mat[r]
        piv_val = mat[r][c]
        mat[r] = [v / piv_val for v in mat[r]]
        for i in range(m):
            if i != r and mat[i][c] != 0:
                factor = mat[i][c]
                mat[i] = [mat[i][j] - factor * mat[r][j] for j in range(n)]
        pivot_cols.append(c)
        r += 1

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n) if c not in pivot_set]
    basis: list[list[int]] = []
    for fc in free_cols:
        vec = [Fraction(0)] * n
        vec[fc] = Fraction(1)
        for row_idx, pc in enumerate(pivot_cols):
            vec[pc] = -mat[row_idx][fc]
        prim = _primitive_int_vector(vec)
        # Exact integer verification: M @ prim == 0
        for row in matrix_rows:
            if sum(a * b for a, b in zip(row, prim)) != 0:
                raise RuntimeError("Internal exact nullspace verification failed")
        basis.append(prim)

    return len(pivot_cols), basis


def _exact_minimal_semiflows(
    matrix_rows: list[list[int]],
    num_vars: int,
    max_rays: int = MAX_PN_FARKAS_RAYS,
) -> tuple[list[list[int]], bool]:
    """Exact Double Description / Farkas algorithm for minimal nonnegative integer solutions A x = 0, x >= 0.

    Uses the exact combinatorial adjacency criterion on the pointed cone K_k <= R^n_{>= 0}:
    two rays (x_p, x_n) are adjacent iff no third ray q has supp(x_q) <= supp(x_p) | supp(x_n).
    """
    if num_vars == 0:
        return [], True
    # Each ray: (x_tuple, supp_bitmask, residuals_list)
    num_eqs = len(matrix_rows)
    rays: list[tuple[tuple[int, ...], int, list[int]]] = []
    for j in range(num_vars):
        x = tuple(1 if k == j else 0 for k in range(num_vars))
        res = [matrix_rows[eq][j] for eq in range(num_eqs)]
        rays.append((x, 1 << j, res))

    remaining_eqs = list(range(num_eqs))
    complete = True

    while remaining_eqs:
        # Select equation minimizing |pos| * |neg| for minimum intermediate blowup
        best_eq = remaining_eqs[0]
        best_cost: int | None = None
        for eq in remaining_eqs:
            pos_c = sum(1 for _, _, r in rays if r[eq] > 0)
            neg_c = sum(1 for _, _, r in rays if r[eq] < 0)
            cost = pos_c * neg_c
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_eq = eq
        remaining_eqs.remove(best_eq)

        zero_idx: list[int] = []
        pos_idx: list[int] = []
        neg_idx: list[int] = []
        for idx, (_, _, r) in enumerate(rays):
            val = r[best_eq]
            if val == 0:
                zero_idx.append(idx)
            elif val > 0:
                pos_idx.append(idx)
            else:
                neg_idx.append(idx)

        all_masks = [m for _, m, _ in rays]
        next_rays: list[tuple[tuple[int, ...], int, list[int]]] = [rays[i] for i in zero_idx]

        for pi in pos_idx:
            xp, mp, rp = rays[pi]
            a = rp[best_eq]
            for ni in neg_idx:
                xn, mn, rn = rays[ni]
                union_m = mp | mn
                # Exact combinatorial adjacency test in pointed cone R^n_{>= 0} intersect H_{1..k}
                adjacent = True
                for q_idx, qm in enumerate(all_masks):
                    if q_idx != pi and q_idx != ni and (qm & union_m) == qm:
                        adjacent = False
                        break
                if not adjacent:
                    continue
                b = -rn[best_eq]
                g = math.gcd(a, b)
                ca = b // g
                cb = a // g
                new_x_list = [ca * xp[k] + cb * xn[k] for k in range(num_vars)]
                gx = 0
                for v in new_x_list:
                    gx = math.gcd(gx, v)
                if gx > 1:
                    new_x_list = [v // gx for v in new_x_list]
                new_res = [
                    (ca * rp[e] + cb * rn[e]) // (gx if gx > 1 else 1)
                    if e in remaining_eqs
                    else 0
                    for e in range(num_eqs)
                ]
                next_rays.append((tuple(new_x_list), union_m, new_res))
                if len(next_rays) > max_rays:
                    complete = False
                    break
            if not complete:
                break

        if not complete:
            # Keep only already-satisfied zero rays from next_rays if cap hit
            rays = [ray for ray in next_rays if all(ray[2][e] == 0 for e in remaining_eqs)]
            break
        rays = next_rays

    # Deduplicate and verify exact integer satisfaction A x == 0 and x >= 0, x != 0
    seen: set[tuple[int, ...]] = set()
    semiflows: list[list[int]] = []
    for x_tup, _, _ in rays:
        if x_tup in seen or not any(v > 0 for v in x_tup):
            continue
        if any(v < 0 for v in x_tup):
            continue
        if all(sum(row[k] * x_tup[k] for k in range(num_vars)) == 0 for row in matrix_rows):
            seen.add(x_tup)
            semiflows.append(list(x_tup))

    semiflows.sort(key=lambda v: (sum(1 for x in v if x > 0), sum(v), v))
    return semiflows, complete


def _format_invariant_dict(names: list[str], vec: list[int]) -> dict[str, int]:
    return {names[i]: int(vec[i]) for i in range(len(names)) if vec[i] != 0}


def solve_petri_net_reachability_audit(params: dict[str, Any]) -> dict[str, Any]:
    """Action 2: Bounded BFS Petri-net reachability, deadlock, mutex, boundedness & P/T-invariants."""
    raw_places = params.get("places")
    if not isinstance(raw_places, list) or len(raw_places) == 0:
        raise ValueError("Missing or invalid non-empty list 'places'")
    if len(raw_places) > MAX_PN_PLACES:
        raise ValueError(f"'places' exceeds cap ({MAX_PN_PLACES}), got {len(raw_places)}")

    places: list[str] = []
    place_to_idx: dict[str, int] = {}
    for idx, rp in enumerate(raw_places):
        pid = _normalize_id(rp, f"places[{idx}]")
        if pid in place_to_idx:
            raise ValueError(f"Duplicate place name '{pid}'")
        place_to_idx[pid] = len(places)
        places.append(pid)
    num_p = len(places)

    # Parse transitions (list of dicts or dict of name -> {pre, post})
    raw_trans = params.get("transitions")
    if raw_trans is None:
        raise ValueError("Missing required 'transitions'")
    trans_entries: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_trans, dict):
        for tk, tv in raw_trans.items():
            if not isinstance(tv, dict):
                raise ValueError(f"transitions['{tk}'] must be an object with 'pre'/'post'")
            trans_entries.append((_normalize_id(tk, "transition name"), tv))
    elif isinstance(raw_trans, list):
        for idx, tv in enumerate(raw_trans):
            if not isinstance(tv, dict):
                raise ValueError(f"transitions[{idx}] must be an object")
            raw_name = tv.get("name") if "name" in tv else tv.get("id")
            if raw_name is None:
                raise ValueError(f"transitions[{idx}] missing 'name' (or 'id')")
            trans_entries.append((_normalize_id(raw_name, f"transitions[{idx}].name"), tv))
    else:
        raise ValueError("'transitions' must be a list or dict")

    if len(trans_entries) > MAX_PN_TRANSITIONS:
        raise ValueError(f"'transitions' exceeds cap ({MAX_PN_TRANSITIONS})")

    trans_names: list[str] = []
    trans_to_idx: dict[str, int] = {}
    pre_vecs: list[tuple[int, ...]] = []
    post_vecs: list[tuple[int, ...]] = []
    is_pure = True

    for tname, tspec in trans_entries:
        if tname in trans_to_idx:
            raise ValueError(f"Duplicate transition name '{tname}'")
        trans_to_idx[tname] = len(trans_names)
        trans_names.append(tname)

        pre_raw = tspec.get("pre")
        if pre_raw is None:
            pre_raw = tspec.get("inputs", tspec.get("in", {}))
        post_raw = tspec.get("post")
        if post_raw is None:
            post_raw = tspec.get("outputs", tspec.get("out", {}))
        if not isinstance(pre_raw, dict) or not isinstance(post_raw, dict):
            raise ValueError(f"Transition '{tname}' pre/post must be dicts mapping place -> weight")

        pv = [0] * num_p
        qv = [0] * num_p
        for pk, w in pre_raw.items():
            pid = _normalize_id(pk, f"transition '{tname}' pre place")
            if pid not in place_to_idx:
                raise ValueError(f"Transition '{tname}' references unknown pre place '{pid}'")
            pv[place_to_idx[pid]] = _as_int(w, f"pre[{tname}][{pid}]", min_val=0, max_val=MAX_PN_WEIGHT)
        for pk, w in post_raw.items():
            pid = _normalize_id(pk, f"transition '{tname}' post place")
            if pid not in place_to_idx:
                raise ValueError(f"Transition '{tname}' references unknown post place '{pid}'")
            qv[place_to_idx[pid]] = _as_int(w, f"post[{tname}][{pid}]", min_val=0, max_val=MAX_PN_WEIGHT)
        for j in range(num_p):
            if pv[j] > 0 and qv[j] > 0:
                is_pure = False
        pre_vecs.append(tuple(pv))
        post_vecs.append(tuple(qv))

    num_t = len(trans_names)

    # Parse initial marking
    raw_m0 = params.get("initial_marking")
    if raw_m0 is None:
        raise ValueError("Missing required 'initial_marking'")
    m0_list = [0] * num_p
    if isinstance(raw_m0, dict):
        for pk, tok in raw_m0.items():
            pid = _normalize_id(pk, "initial_marking place")
            if pid not in place_to_idx:
                raise ValueError(f"initial_marking references unknown place '{pid}'")
            m0_list[place_to_idx[pid]] = _as_int(
                tok, f"initial_marking['{pid}']", min_val=0, max_val=MAX_PN_INITIAL_TOKENS
            )
    elif isinstance(raw_m0, list):
        if len(raw_m0) != num_p:
            raise ValueError(f"initial_marking list length {len(raw_m0)} != number of places {num_p}")
        for j, tok in enumerate(raw_m0):
            m0_list[j] = _as_int(tok, f"initial_marking[{j}]", min_val=0, max_val=MAX_PN_INITIAL_TOKENS)
    else:
        raise ValueError("'initial_marking' must be a dict or list of non-negative integers")
    m0 = tuple(m0_list)

    max_markings = _as_int(params.get("max_markings"), "max_markings", default=5_000, min_val=1, max_val=MAX_PN_MARKINGS)
    max_depth = _as_int(params.get("max_depth"), "max_depth", default=200, min_val=0, max_val=MAX_PN_DEPTH)
    k_bound_target = (
        _as_int(params.get("k_bound"), "k_bound", min_val=1, max_val=MAX_PN_INITIAL_TOKENS)
        if params.get("k_bound") is not None
        else None
    )

    # Parse optional mutual-exclusion place groups: sum(M[p] for p in group) <= 1
    raw_mutex = params.get("mutex_groups")
    mutex_groups: list[tuple[list[str], list[int]]] = []
    if raw_mutex is not None:
        if not isinstance(raw_mutex, list):
            raise ValueError("'mutex_groups' must be a list of place-name lists")
        for g_idx, grp in enumerate(raw_mutex):
            if not isinstance(grp, list) or len(grp) < 2:
                raise ValueError(f"mutex_groups[{g_idx}] must be a list of >= 2 place names")
            g_names: list[str] = []
            g_idxs: list[int] = []
            for p_item in grp:
                pid = _normalize_id(p_item, f"mutex_groups[{g_idx}]")
                if pid not in place_to_idx:
                    raise ValueError(f"mutex_groups[{g_idx}] references unknown place '{pid}'")
                if place_to_idx[pid] not in g_idxs:
                    g_names.append(pid)
                    g_idxs.append(place_to_idx[pid])
            mutex_groups.append((g_names, g_idxs))

    # Build exact integer incidence matrix C (num_p x num_t) and C^T (num_t x num_p)
    inc_c: list[list[int]] = [
        [post_vecs[t][p] - pre_vecs[t][p] for t in range(num_t)]
        for p in range(num_p)
    ]
    inc_ct: list[list[int]] = [
        [inc_c[p][t] for p in range(num_p)]
        for t in range(num_t)
    ]

    # Exact rational/integer P-invariants (C^T x = 0) and T-invariants (C y = 0)
    ct_rank, p_nullspace = _exact_rational_nullspace(inc_ct, num_p)
    c_rank, t_nullspace = _exact_rational_nullspace(inc_c, num_t)
    p_semiflows, p_semiflows_complete = _exact_minimal_semiflows(inc_ct, num_p)
    t_semiflows, t_semiflows_complete = _exact_minimal_semiflows(inc_c, num_t)

    # Structural boundedness proof via strictly positive P-invariant combination
    covered_places = [any(sf[p] > 0 for sf in p_semiflows) for p in range(num_p)]
    structurally_bounded_by_p_invariants = bool(p_semiflows) and all(covered_places)
    p_inv_place_upper_bounds: dict[str, int] = {}
    for p_idx in range(num_p):
        best_ub: int | None = None
        for sf in p_semiflows:
            if sf[p_idx] > 0:
                const_val = sum(sf[j] * m0[j] for j in range(num_p))
                ub = const_val // sf[p_idx]
                if best_ub is None or ub < best_ub:
                    best_ub = ub
        if best_ub is not None:
            p_inv_place_upper_bounds[places[p_idx]] = int(best_ub)

    # Bounded BFS Marking-Graph Exploration + Karp-Miller ancestor domination check
    parent_map: dict[tuple[int, ...], tuple[tuple[int, ...] | None, str | None, int]] = {
        m0: (None, None, 0)
    }
    queue: deque[tuple[int, ...]] = deque([m0])
    max_tokens = list(m0)
    deadlocks: list[dict[str, Any]] = []
    deadlock_total = 0
    mutex_violations: list[dict[str, Any]] = []
    mutex_violation_total = 0
    unbounded_witness: dict[str, Any] | None = None
    fired_edges = 0
    truncated_by_markings = False
    truncated_by_depth = False

    def _reconstruct_firing_seq(marking: tuple[int, ...]) -> list[str]:
        seq: list[str] = []
        cur: tuple[int, ...] | None = marking
        while cur is not None:
            prev_m, tname, _ = parent_map[cur]
            if tname is not None:
                seq.append(tname)
            cur = prev_m
        seq.reverse()
        return seq

    def _marking_dict(marking: tuple[int, ...]) -> dict[str, int]:
        return {places[j]: int(marking[j]) for j in range(num_p)}

    def _check_mutex(marking: tuple[int, ...]) -> None:
        nonlocal mutex_violation_total
        for g_names, g_idxs in mutex_groups:
            total = sum(marking[j] for j in g_idxs)
            if total > 1:
                mutex_violation_total += 1
                if len(mutex_violations) < MAX_PN_WITNESSES:
                    mutex_violations.append({
                        "mutex_group": g_names,
                        "token_sum": int(total),
                        "marking": _marking_dict(marking),
                        "firing_sequence": _reconstruct_firing_seq(marking),
                    })

    _check_mutex(m0)

    while queue:
        cur_m = queue.popleft()
        _, _, cur_depth = parent_map[cur_m]
        enabled_any = False

        for t_idx in range(num_t):
            pv = pre_vecs[t_idx]
            if all(cur_m[j] >= pv[j] for j in range(num_p)):
                enabled_any = True
                qv = post_vecs[t_idx]
                next_m = tuple(cur_m[j] - pv[j] + qv[j] for j in range(num_p))
                fired_edges += 1

                # Karp-Miller ancestor domination check (only needed if not structurally bounded)
                if unbounded_witness is None and not structurally_bounded_by_p_invariants:
                    anc: tuple[int, ...] | None = cur_m
                    pump_rev: list[str] = [trans_names[t_idx]]
                    while anc is not None:
                        if all(next_m[j] >= anc[j] for j in range(num_p)) and next_m != anc:
                            pump_seq = list(reversed(pump_rev))
                            stem_seq = _reconstruct_firing_seq(anc)
                            growing = [places[j] for j in range(num_p) if next_m[j] > anc[j]]
                            unbounded_witness = {
                                "dominated_marking": _marking_dict(anc),
                                "dominating_marking": _marking_dict(next_m),
                                "growing_places": growing,
                                "stem_firing_sequence": stem_seq,
                                "pump_firing_sequence": pump_seq,
                            }
                            break
                        prev_anc, prev_t, _ = parent_map[anc]
                        if prev_t is not None:
                            pump_rev.append(prev_t)
                        anc = prev_anc

                if next_m not in parent_map:
                    if cur_depth + 1 > max_depth:
                        truncated_by_depth = True
                        continue
                    if len(parent_map) >= max_markings:
                        truncated_by_markings = True
                        continue
                    parent_map[next_m] = (cur_m, trans_names[t_idx], cur_depth + 1)
                    for j in range(num_p):
                        if next_m[j] > max_tokens[j]:
                            max_tokens[j] = next_m[j]
                    _check_mutex(next_m)
                    queue.append(next_m)

        if not enabled_any:
            deadlock_total += 1
            if len(deadlocks) < MAX_PN_WITNESSES:
                deadlocks.append({
                    "marking": _marking_dict(cur_m),
                    "depth": int(cur_depth),
                    "firing_sequence": _reconstruct_firing_seq(cur_m),
                })

    explored_markings = list(parent_map.keys())
    exploration_complete = (not truncated_by_markings) and (not truncated_by_depth)

    # Verify every discovered P-invariant (both nullspace basis and semiflows) holds across ALL explored markings!
    p_inv_constants_verified = True
    for inv_vec in p_nullspace + p_semiflows:
        c0 = sum(inv_vec[j] * m0[j] for j in range(num_p))
        for mk in explored_markings:
            if sum(inv_vec[j] * mk[j] for j in range(num_p)) != c0:
                p_inv_constants_verified = False
                break
        if not p_inv_constants_verified:
            break

    # Optional user-supplied P-invariant and T-invariant candidate verification
    def _parse_candidate_vec(raw_vec: Any, names: list[str], name_to_idx: dict[str, int], label: str) -> list[int]:
        if isinstance(raw_vec, dict):
            vec = [0] * len(names)
            for k, w in raw_vec.items():
                kid = _normalize_id(k, label)
                if kid not in name_to_idx:
                    raise ValueError(f"{label} references unknown symbol '{kid}'")
                vec[name_to_idx[kid]] = _as_int(w, f"{label}['{kid}']", min_val=-MAX_PN_WEIGHT, max_val=MAX_PN_WEIGHT)
            return vec
        if isinstance(raw_vec, list) and len(raw_vec) == len(names):
            return [_as_int(v, f"{label}[{i}]", min_val=-MAX_PN_WEIGHT, max_val=MAX_PN_WEIGHT) for i, v in enumerate(raw_vec)]
        raise ValueError(f"{label} must be a dict or list of length {len(names)}")

    user_p_checks: list[dict[str, Any]] = []
    if params.get("place_invariants_to_verify") is not None:
        raw_p_list = params["place_invariants_to_verify"]
        if not isinstance(raw_p_list, list):
            raise ValueError("'place_invariants_to_verify' must be a list")
        for idx, cand in enumerate(raw_p_list):
            vec = _parse_candidate_vec(cand, places, place_to_idx, f"place_invariants_to_verify[{idx}]")
            residuals = [sum(inc_ct[t][p] * vec[p] for p in range(num_p)) for t in range(num_t)]
            is_valid_alg = all(r == 0 for r in residuals)
            c0 = sum(vec[p] * m0[p] for p in range(num_p))
            holds_all = all(sum(vec[p] * mk[p] for p in range(num_p)) == c0 for mk in explored_markings)
            user_p_checks.append({
                "vector": vec,
                "weights": _format_invariant_dict(places, vec),
                "satisfies_CT_x_eq_0": is_valid_alg,
                "failing_transitions": [trans_names[t] for t in range(num_t) if residuals[t] != 0],
                "initial_weighted_sum": int(c0),
                "constant_across_explored_markings": holds_all,
            })

    user_t_checks: list[dict[str, Any]] = []
    if params.get("transition_invariants_to_verify") is not None:
        raw_t_list = params["transition_invariants_to_verify"]
        if not isinstance(raw_t_list, list):
            raise ValueError("'transition_invariants_to_verify' must be a list")
        for idx, cand in enumerate(raw_t_list):
            vec = _parse_candidate_vec(cand, trans_names, trans_to_idx, f"transition_invariants_to_verify[{idx}]")
            residuals = [sum(inc_c[p][t] * vec[t] for t in range(num_t)) for p in range(num_p)]
            is_valid_alg = all(r == 0 for r in residuals)
            user_t_checks.append({
                "vector": vec,
                "weights": _format_invariant_dict(trans_names, vec),
                "satisfies_C_y_eq_0": is_valid_alg,
                "failing_places": [places[p] for p in range(num_p) if residuals[p] != 0],
            })

    observed_k_bound = max(max_tokens) if max_tokens else 0
    is_1_safe = (unbounded_witness is None) and exploration_complete and (observed_k_bound <= 1)
    is_k_bounded: bool | None = None
    if k_bound_target is not None:
        is_k_bounded = (
            (unbounded_witness is None)
            and exploration_complete
            and (observed_k_bound <= k_bound_target)
        )

    return {
        "ok": True,
        "action": "petri_net_reachability_audit",
        "oracle": "temporal_logic_and_crdt_oracle",
        "version": ORACLE_VERSION,
        "places": places,
        "transitions": trans_names,
        "is_pure": is_pure,
        "incidence_matrix_C": inc_c,
        "incidence_rank": c_rank,
        "reachable_marking_count": len(explored_markings),
        "fired_transition_edges": fired_edges,
        "exploration_complete": exploration_complete,
        "truncated_by_markings": truncated_by_markings,
        "truncated_by_depth": truncated_by_depth,
        "deadlock_free": deadlock_total == 0,
        "deadlock_count": deadlock_total,
        "deadlocks": deadlocks,
        "max_tokens_per_place": {places[j]: int(max_tokens[j]) for j in range(num_p)},
        "observed_k_bound": int(observed_k_bound),
        "is_1_safe": is_1_safe,
        "k_bound_checked": k_bound_target,
        "is_k_bounded": is_k_bounded,
        "unbounded_detected": unbounded_witness is not None,
        "unbounded_witness": unbounded_witness,
        "structurally_bounded_by_p_invariants": structurally_bounded_by_p_invariants,
        "p_invariant_place_upper_bounds": p_inv_place_upper_bounds,
        "mutex_safe": mutex_violation_total == 0,
        "mutex_violation_count": mutex_violation_total,
        "mutex_violations": mutex_violations,
        "p_invariants": {
            "matrix_CT_rank": ct_rank,
            "nullspace_dimension": len(p_nullspace),
            "nullspace_basis_vectors": p_nullspace,
            "nullspace_basis_named": [_format_invariant_dict(places, v) for v in p_nullspace],
            "minimal_semiflows": p_semiflows,
            "minimal_semiflows_named": [
                {
                    "weights": _format_invariant_dict(places, v),
                    "constant_sum": int(sum(v[j] * m0[j] for j in range(num_p))),
                }
                for v in p_semiflows
            ],
            "minimal_semiflows_complete": p_semiflows_complete,
            "all_verified_constant_on_reachable": p_inv_constants_verified,
            "user_checks": user_p_checks,
        },
        "t_invariants": {
            "matrix_C_rank": c_rank,
            "nullspace_dimension": len(t_nullspace),
            "nullspace_basis_vectors": t_nullspace,
            "nullspace_basis_named": [_format_invariant_dict(trans_names, v) for v in t_nullspace],
            "minimal_semiflows": t_semiflows,
            "minimal_semiflows_named": [_format_invariant_dict(trans_names, v) for v in t_semiflows],
            "minimal_semiflows_complete": t_semiflows_complete,
            "user_checks": user_t_checks,
        },
        "verified": bool(p_inv_constants_verified),
    }


# ===========================================================================
# ACTION 3: TLA+ Safety, Inductive Invariant & Stuttering Refinement Audit
# ===========================================================================
def _eval_state_predicate_list(
    predicates: list[dict[str, Any]],
    state_vars: dict[str, dict[str, Any]],
    states: list[str],
) -> set[int]:
    """Evaluate structured safe variable predicates (ZERO eval) over finite state_vars."""
    valid_ops = {"eq", "ne", "lt", "le", "gt", "ge", "in", "sum_le", "sum_eq", "sum_ge", "implies_eq"}
    sat_set: set[int] = set()
    for idx, st in enumerate(states):
        env = state_vars.get(st, {})
        holds = True
        for p_idx, pred in enumerate(predicates):
            if not isinstance(pred, dict):
                raise ValueError(f"invariant_predicates[{p_idx}] must be a dict")
            op = _as_str(pred.get("op"), f"invariant_predicates[{p_idx}].op")
            if op not in valid_ops:
                raise ValueError(f"Unsupported predicate op '{op}'; expected one of {sorted(valid_ops)}")
            if op in ("sum_le", "sum_eq", "sum_ge"):
                vnames = pred.get("vars")
                if not isinstance(vnames, list) or not vnames:
                    raise ValueError(f"Predicate '{op}' requires non-empty 'vars' list")
                total = 0.0
                for vn in vnames:
                    v_key = _as_str(vn, "predicate var")
                    if v_key not in env:
                        raise ValueError(f"State '{st}' missing variable '{v_key}'")
                    total += _as_float(env[v_key], f"state_vars['{st}']['{v_key}']")
                bound = _as_float(pred.get("value"), f"invariant_predicates[{p_idx}].value")
                if op == "sum_le" and not (total <= bound + 1e-12):
                    holds = False
                elif op == "sum_ge" and not (total >= bound - 1e-12):
                    holds = False
                elif op == "sum_eq" and not (abs(total - bound) <= 1e-12):
                    holds = False
            elif op == "implies_eq":
                if_var = _as_str(pred.get("if_var"), "if_var")
                then_var = _as_str(pred.get("then_var"), "then_var")
                if if_var not in env or then_var not in env:
                    raise ValueError(f"State '{st}' missing '{if_var}' or '{then_var}'")
                if env[if_var] == pred.get("if_val") and env[then_var] != pred.get("then_val"):
                    holds = False
            else:
                left_var = _as_str(pred.get("left"), f"invariant_predicates[{p_idx}].left")
                if left_var not in env:
                    raise ValueError(f"State '{st}' missing variable '{left_var}'")
                lval = env[left_var]
                if "right_var" in pred:
                    r_var = _as_str(pred.get("right_var"), "right_var")
                    if r_var not in env:
                        raise ValueError(f"State '{st}' missing variable '{r_var}'")
                    rval = env[r_var]
                else:
                    rval = pred.get("right")
                if op == "eq":
                    ok_p = lval == rval
                elif op == "ne":
                    ok_p = lval != rval
                elif op == "in":
                    if not isinstance(rval, list):
                        raise ValueError("Predicate 'in' requires 'right' to be a list")
                    ok_p = lval in rval
                else:
                    lf = _as_float(lval, f"{st}.{left_var}")
                    rf = _as_float(rval, "predicate right")
                    if op == "lt":
                        ok_p = lf < rf
                    elif op == "le":
                        ok_p = lf <= rf
                    elif op == "gt":
                        ok_p = lf > rf
                    else:
                        ok_p = lf >= rf
                if not ok_p:
                    holds = False
            if not holds:
                break
        if holds:
            sat_set.add(idx)
    return sat_set


def _compute_reachable_indices(initial_indices: list[int], succ: list[set[int]]) -> set[int]:
    visited: set[int] = set(initial_indices)
    queue: deque[int] = deque(initial_indices)
    while queue:
        u = queue.popleft()
        for v in sorted(succ[u]):
            if v not in visited:
                visited.add(v)
                queue.append(v)
    return visited


def solve_tla_refinement_and_invariant(params: dict[str, Any]) -> dict[str, Any]:
    """Action 3: TLA+ safety invariant, inductive invariant, and stuttering refinement-mapping audit."""
    low_spec = params.get("low_machine") if isinstance(params.get("low_machine"), dict) else params
    low_fsm = _parse_finite_fsm(
        low_spec,
        prefix="low_machine." if "low_machine" in params else "",
        max_states=MAX_TLA_STATES,
        max_transitions=MAX_TLA_TRANSITIONS,
    )
    low_states: list[str] = low_fsm["states"]
    low_idx: dict[str, int] = low_fsm["state_to_idx"]
    low_init: list[int] = low_fsm["initial_indices"]
    low_init_set = set(low_init)
    low_succ: list[set[int]] = low_fsm["succ"]
    low_pre: list[set[int]] = low_fsm["pre"]
    low_labels: list[set[str]] = low_fsm["labels"]

    reachable_low = _compute_reachable_indices(low_init, low_succ)
    unreachable_low = set(range(len(low_states))) - reachable_low

    # 1. Optional Invariant Verification (Safety AG inv + Inductive Init=>Inv & Inv/\Next=>Inv')
    has_inv = any(
        k in params and params[k] is not None
        for k in ("invariant_states", "invariant_formula", "invariant_predicates")
    )
    inv_report: dict[str, Any] | None = None
    if has_inv:
        inv_set: set[int] | None = None
        inv_source = ""
        if params.get("invariant_states") is not None:
            raw_inv = params["invariant_states"]
            if not isinstance(raw_inv, list):
                raise ValueError("'invariant_states' must be a list of state names")
            inv_set = set()
            for idx, st in enumerate(raw_inv):
                sid = _normalize_id(st, f"invariant_states[{idx}]")
                if sid not in low_idx:
                    raise ValueError(f"invariant_states contains unknown state '{sid}'")
                inv_set.add(low_idx[sid])
            inv_source = "explicit_states"
        elif params.get("invariant_formula") is not None:
            f_str = _as_str(params["invariant_formula"], "invariant_formula", max_len=MAX_CTL_FORMULA_LEN)
            ast_node = _parse_ctl_formula(f_str)
            if _ctl_has_temporal(ast_node):
                raise ValueError("'invariant_formula' must be a state predicate (propositional formula without temporal operators)")
            ev = _evaluate_ctl_over_kripke(
                ast_node,
                states=low_states,
                initial_indices=low_init,
                succ=low_succ,
                pre=low_pre,
                labels=low_labels,
            )
            inv_set = {low_idx[s] for s in ev["satisfying_states"]}
            inv_source = f"propositional_formula:{ev['canonical_formula']}"
        else:
            raw_preds = params["invariant_predicates"]
            if not isinstance(raw_preds, list) or not raw_preds:
                raise ValueError("'invariant_predicates' must be a non-empty list")
            raw_sv = params.get("state_vars")
            if raw_sv is None and isinstance(params.get("low_machine"), dict):
                raw_sv = params["low_machine"].get("state_vars")
            if not isinstance(raw_sv, dict):
                raise ValueError("'invariant_predicates' requires 'state_vars' dict mapping state -> var dict")
            norm_sv = {_normalize_id(k, "state_vars key"): v for k, v in raw_sv.items()}
            inv_set = _eval_state_predicate_list(raw_preds, norm_sv, low_states)
            inv_source = "structured_state_predicates"

        assert inv_set is not None
        failing_init = sorted(low_states[i] for i in (low_init_set - inv_set))
        init_implies_inv = len(failing_init) == 0

        violating_reachable = reachable_low - inv_set
        safety_holds = len(violating_reachable) == 0
        safety_cex: list[str] | None = None
        if not safety_holds:
            p_idx = _bfs_shortest_path(low_init_set, violating_reachable, low_succ)
            if p_idx is not None:
                safety_cex = [low_states[i] for i in p_idx]

        # Inductive consecution over ALL states in Inv (including unreachable states!)
        consecution_violations: list[dict[str, Any]] = []
        consecution_total = 0
        for u in sorted(inv_set):
            for v in sorted(low_succ[u]):
                if v not in inv_set:
                    consecution_total += 1
                    if len(consecution_violations) < MAX_TLA_VIOLATIONS:
                        consecution_violations.append({
                            "from": low_states[u],
                            "to": low_states[v],
                            "from_is_reachable": u in reachable_low,
                        })
        consecution_holds = consecution_total == 0
        inductive_holds = init_implies_inv and consecution_holds

        if inductive_holds:
            diagnosis = "inductive_and_safety_invariant_verified"
        elif safety_holds:
            diagnosis = "safety_holds_but_not_inductive_strengthen_invariant"
        else:
            diagnosis = "safety_invariant_violated"

        inv_report = {
            "invariant_source": inv_source,
            "invariant_state_count": len(inv_set),
            "init_implies_inv": init_implies_inv,
            "failing_initial_states": failing_init,
            "safety_invariant_holds": safety_holds,
            "violating_reachable_states": sorted(low_states[i] for i in violating_reachable),
            "safety_counterexample_trace": safety_cex,
            "consecution_holds": consecution_holds,
            "consecution_violation_count": consecution_total,
            "consecution_violations": consecution_violations,
            "inductive_invariant_holds": inductive_holds,
            "diagnosis": diagnosis,
        }

    # 2. Optional Refinement Mapping Audit (M_low <= M_high with TLA+ stuttering)
    has_ref = ("high_machine" in params and params["high_machine"] is not None) or (
        "refinement_map" in params and params["refinement_map"] is not None
    )
    ref_report: dict[str, Any] | None = None
    if has_ref:
        if not isinstance(params.get("high_machine"), dict):
            raise ValueError("Refinement audit requires 'high_machine' dict")
        if not isinstance(params.get("refinement_map"), dict):
            raise ValueError("Refinement audit requires 'refinement_map' dict mapping low_state -> high_state")

        high_fsm = _parse_finite_fsm(
            params["high_machine"],
            prefix="high_machine.",
            max_states=MAX_TLA_STATES,
            max_transitions=MAX_TLA_TRANSITIONS,
        )
        high_states: list[str] = high_fsm["states"]
        high_idx: dict[str, int] = high_fsm["state_to_idx"]
        high_init_set = set(high_fsm["initial_indices"])
        high_succ: list[set[int]] = high_fsm["succ"]
        reachable_high = _compute_reachable_indices(high_fsm["initial_indices"], high_succ)

        allow_stuttering = _as_bool(params.get("allow_stuttering"), "allow_stuttering", default=True)

        # Normalize refinement mapping h: S_low -> S_high
        h_map: dict[int, int] = {}
        for rk, rv in params["refinement_map"].items():
            lk = _normalize_id(rk, "refinement_map key")
            hv = _normalize_id(rv, f"refinement_map['{lk}']")
            if lk not in low_idx:
                raise ValueError(f"refinement_map key '{lk}' is not in low_machine states")
            if hv not in high_idx:
                raise ValueError(f"refinement_map['{lk}'] = '{hv}' is not in high_machine states")
            h_map[low_idx[lk]] = high_idx[hv]

        missing_reachable = [low_states[i] for i in sorted(reachable_low) if i not in h_map]
        if missing_reachable:
            raise ValueError(
                f"refinement_map missing reachable concrete states: {missing_reachable[:5]}"
            )
        unmapped_unreachable = [low_states[i] for i in sorted(unreachable_low) if i not in h_map]

        # Check initial simulation: h(Init_low) <= Init_high
        init_violations: list[dict[str, str]] = []
        for s0 in sorted(low_init_set):
            hs0 = h_map[s0]
            if hs0 not in high_init_set:
                init_violations.append({
                    "low_initial": low_states[s0],
                    "mapped_high": high_states[hs0],
                })
        init_sim_holds = len(init_violations) == 0

        # Check step simulation over all reachable concrete transitions
        stutter_steps = 0
        abstract_steps = 0
        step_violations: list[dict[str, Any]] = []
        step_violation_total = 0

        for u in sorted(reachable_low):
            hu = h_map[u]
            for v in sorted(low_succ[u]):
                hv = h_map[v]
                if hu == hv:
                    if allow_stuttering:
                        stutter_steps += 1
                    else:
                        step_violation_total += 1
                        if len(step_violations) < MAX_TLA_VIOLATIONS:
                            p_idx = _bfs_shortest_path(low_init_set, {u}, low_succ)
                            trace = ([low_states[x] for x in p_idx] + [low_states[v]]) if p_idx else [low_states[u], low_states[v]]
                            step_violations.append({
                                "reason": "stuttering_disallowed",
                                "low_from": low_states[u],
                                "low_to": low_states[v],
                                "high_from": high_states[hu],
                                "high_to": high_states[hv],
                                "concrete_trace": trace,
                            })
                elif hv in high_succ[hu]:
                    abstract_steps += 1
                else:
                    step_violation_total += 1
                    if len(step_violations) < MAX_TLA_VIOLATIONS:
                        p_idx = _bfs_shortest_path(low_init_set, {u}, low_succ)
                        trace = ([low_states[x] for x in p_idx] + [low_states[v]]) if p_idx else [low_states[u], low_states[v]]
                        step_violations.append({
                            "reason": "invalid_abstract_transition",
                            "low_from": low_states[u],
                            "low_to": low_states[v],
                            "high_from": high_states[hu],
                            "high_to": high_states[hv],
                            "concrete_trace": trace,
                        })

        # Also check all-state (inductive) step simulation across mapped states
        all_state_violations = 0
        for u in range(len(low_states)):
            if u not in h_map:
                continue
            hu = h_map[u]
            for v in low_succ[u]:
                if v not in h_map:
                    continue
                hv = h_map[v]
                ok_step = (hu == hv and allow_stuttering) or (hv in high_succ[hu])
                if not ok_step:
                    all_state_violations += 1

        step_sim_holds = step_violation_total == 0
        refinement_holds = init_sim_holds and step_sim_holds
        mapped_high_reached = {h_map[u] for u in reachable_low}

        ref_report = {
            "allow_stuttering": allow_stuttering,
            "high_state_count": len(high_states),
            "high_reachable_count": len(reachable_high),
            "high_states_covered_by_low": sorted(high_states[i] for i in mapped_high_reached),
            "unmapped_unreachable_low_states": unmapped_unreachable,
            "initial_simulation_holds": init_sim_holds,
            "initial_violations": init_violations,
            "step_simulation_holds": step_sim_holds,
            "stutter_step_count": stutter_steps,
            "abstract_step_count": abstract_steps,
            "step_violation_count": step_violation_total,
            "step_violations": step_violations,
            "all_state_step_simulation_holds": (all_state_violations == 0) and (len(unmapped_unreachable) == 0),
            "refinement_holds": refinement_holds,
        }

    if not has_inv and not has_ref:
        raise ValueError(
            "Provide invariant parameters ('invariant_states'/'invariant_formula'/'invariant_predicates') "
            "and/or refinement parameters ('high_machine' + 'refinement_map')"
        )

    verified_parts: list[bool] = []
    if inv_report is not None:
        verified_parts.append(bool(inv_report["safety_invariant_holds"]))
    if ref_report is not None:
        verified_parts.append(bool(ref_report["refinement_holds"]))

    return {
        "ok": True,
        "action": "tla_refinement_and_invariant",
        "oracle": "temporal_logic_and_crdt_oracle",
        "version": ORACLE_VERSION,
        "low_state_count": len(low_states),
        "low_reachable_count": len(reachable_low),
        "low_unreachable_count": len(unreachable_low),
        "invariant_audit": inv_report,
        "refinement_audit": ref_report,
        "safety_invariant_holds": inv_report["safety_invariant_holds"] if inv_report is not None else None,
        "inductive_invariant_holds": inv_report["inductive_invariant_holds"] if inv_report is not None else None,
        "refinement_holds": ref_report["refinement_holds"] if ref_report is not None else None,
        "verified": all(verified_parts),
    }


# ===========================================================================
# ACTION 4: CRDT Join-Semilattice Law Audit & SEC Simulation
# ===========================================================================
VALID_CRDT_TYPES: tuple[str, ...] = (
    "g_counter",
    "pn_counter",
    "g_set",
    "2p_set",
    "or_set",
    "lww_element_set",
)

VALID_MERGE_VARIANTS: tuple[str, ...] = (
    "canonical",
    "broken_sum",
    "broken_overwrite_left",
    "broken_overwrite_right",
    "broken_average",
    "broken_xor",
    "broken_remove_only_if_present",
    "broken_lww_min",
    "broken_lww_left_bias_tie",
)


def _norm_crdt_type(raw: str) -> str:
    s = raw.strip().lower().replace("-", "_")
    if s == "two_p_set":
        return "2p_set"
    if s not in VALID_CRDT_TYPES:
        raise ValueError(f"Unknown crdt_type '{raw}'; expected one of {VALID_CRDT_TYPES}")
    return s


def _norm_counter_dict(raw: Any, label: str) -> dict[str, int]:
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a dict mapping replica_id -> non-negative int")
    if len(raw) > MAX_CRDT_ELEMENTS:
        raise ValueError(f"{label} exceeds element cap ({MAX_CRDT_ELEMENTS})")
    out: dict[str, int] = {}
    for rk, rv in raw.items():
        rid = _normalize_id(rk, f"{label} replica")
        val = _as_int(rv, f"{label}['{rid}']", min_val=0, max_val=1_000_000_000)
        if val > 0:
            out[rid] = val
    return dict(sorted(out.items()))


def _norm_str_set(raw: Any, label: str) -> list[str]:
    if not isinstance(raw, list):
        raise ValueError(f"{label} must be a list of strings")
    if len(raw) > MAX_CRDT_ELEMENTS:
        raise ValueError(f"{label} exceeds element cap ({MAX_CRDT_ELEMENTS})")
    s = {_normalize_id(item, label) for item in raw}
    return sorted(s)


def _norm_or_pairs(raw: Any, label: str) -> list[list[str]]:
    pairs: set[tuple[str, str]] = set()
    if isinstance(raw, list):
        if len(raw) > MAX_CRDT_ELEMENTS * 4:
            raise ValueError(f"{label} exceeds pair cap")
        for idx, item in enumerate(raw):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"{label}[{idx}] must be [element, tag]")
            pairs.add((_normalize_id(item[0], f"{label}[{idx}][0]"), _normalize_id(item[1], f"{label}[{idx}][1]")))
    elif isinstance(raw, dict):
        for ek, tags in raw.items():
            eid = _normalize_id(ek, f"{label} element")
            if not isinstance(tags, list):
                raise ValueError(f"{label}['{eid}'] must be a list of tag strings")
            for tg in tags:
                pairs.add((eid, _normalize_id(tg, f"{label}['{eid}'] tag")))
    else:
        raise ValueError(f"{label} must be a list of [element, tag] pairs or dict {{element: [tags]}}")
    return [[e, t] for e, t in sorted(pairs)]


def _norm_lww_map(raw: Any, label: str) -> dict[str, list[Any]]:
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a dict mapping element -> timestamp or [timestamp, replica]")
    if len(raw) > MAX_CRDT_ELEMENTS:
        raise ValueError(f"{label} exceeds element cap ({MAX_CRDT_ELEMENTS})")
    out: dict[str, list[Any]] = {}
    for ek, tv in raw.items():
        eid = _normalize_id(ek, f"{label} element")
        if isinstance(tv, (list, tuple)) and len(tv) == 2:
            ts = _as_float(tv[0], f"{label}['{eid}'][0]")
            rep = _normalize_id(tv[1], f"{label}['{eid}'][1]") if tv[1] != "" else ""
            out[eid] = [ts, rep]
        else:
            ts = _as_float(tv, f"{label}['{eid}']")
            out[eid] = [ts, ""]
    return dict(sorted(out.items()))


def _normalize_crdt_state(crdt_type: str, raw: Any, label: str = "state") -> Any:
    if crdt_type == "g_counter":
        return _norm_counter_dict(raw, label)
    if crdt_type == "pn_counter":
        if not isinstance(raw, dict):
            raise ValueError(f"{label} for pn_counter must be {{'p': {{...}}, 'n': {{...}}}}")
        return {
            "p": _norm_counter_dict(raw.get("p", {}), f"{label}.p"),
            "n": _norm_counter_dict(raw.get("n", {}), f"{label}.n"),
        }
    if crdt_type == "g_set":
        return _norm_str_set(raw, label)
    if crdt_type == "2p_set":
        if not isinstance(raw, dict):
            raise ValueError(f"{label} for 2p_set must be {{'add': [...], 'remove': [...]}}")
        return {
            "add": _norm_str_set(raw.get("add", []), f"{label}.add"),
            "remove": _norm_str_set(raw.get("remove", []), f"{label}.remove"),
        }
    if crdt_type == "or_set":
        if not isinstance(raw, dict):
            raise ValueError(f"{label} for or_set must be {{'adds': [...], 'removes': [...]}}")
        return {
            "adds": _norm_or_pairs(raw.get("adds", []), f"{label}.adds"),
            "removes": _norm_or_pairs(raw.get("removes", []), f"{label}.removes"),
        }
    if crdt_type == "lww_element_set":
        if not isinstance(raw, dict):
            raise ValueError(f"{label} for lww_element_set must be {{'add': {{...}}, 'remove': {{...}}}}")
        return {
            "add": _norm_lww_map(raw.get("add", {}), f"{label}.add"),
            "remove": _norm_lww_map(raw.get("remove", {}), f"{label}.remove"),
        }
    raise ValueError(f"Unsupported crdt_type: {crdt_type}")


def _crdt_state_key(state: Any) -> str:
    return json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _crdt_query(crdt_type: str, state: Any, lww_bias: str = "add") -> Any:
    if crdt_type == "g_counter":
        return int(sum(state.values()))
    if crdt_type == "pn_counter":
        return int(sum(state["p"].values()) - sum(state["n"].values()))
    if crdt_type == "g_set":
        return list(state)
    if crdt_type == "2p_set":
        return sorted(set(state["add"]) - set(state["remove"]))
    if crdt_type == "or_set":
        rem = {(e, t) for e, t in state["removes"]}
        return sorted({e for e, t in state["adds"] if (e, t) not in rem})
    if crdt_type == "lww_element_set":
        add_m = state["add"]
        rem_m = state["remove"]
        present: list[str] = []
        for elem, a_ts in add_m.items():
            if elem not in rem_m:
                present.append(elem)
            else:
                r_ts = rem_m[elem]
                at = (float(a_ts[0]), str(a_ts[1]))
                rt = (float(r_ts[0]), str(r_ts[1]))
                if (at >= rt) if lww_bias == "add" else (at > rt):
                    present.append(elem)
        return sorted(present)
    raise ValueError(f"Unsupported crdt_type: {crdt_type}")


def _crdt_join(crdt_type: str, a: Any, b: Any, merge_variant: str = "canonical") -> Any:
    """Apply canonical or intentionally broken merge operator for semilattice auditing."""
    if merge_variant == "broken_overwrite_left":
        return copy.deepcopy(a)
    if merge_variant == "broken_overwrite_right":
        return copy.deepcopy(b)

    if crdt_type == "g_counter":
        keys = sorted(set(a.keys()) | set(b.keys()))
        out: dict[str, int] = {}
        for k in keys:
            va, vb = a.get(k, 0), b.get(k, 0)
            if merge_variant == "broken_sum":
                v = va + vb
            elif merge_variant == "broken_average":
                v = (va + vb) // 2
            else:
                v = max(va, vb)
            if v > 0:
                out[k] = v
        return out

    if crdt_type == "pn_counter":
        return {
            "p": _crdt_join("g_counter", a["p"], b["p"], merge_variant),
            "n": _crdt_join("g_counter", a["n"], b["n"], merge_variant),
        }

    if crdt_type == "g_set":
        sa, sb = set(a), set(b)
        if merge_variant == "broken_xor":
            return sorted(sa ^ sb)
        return sorted(sa | sb)

    if crdt_type == "2p_set":
        add_u = set(a["add"]) | set(b["add"])
        rem_u = set(a["remove"]) | set(b["remove"])
        if merge_variant == "broken_remove_only_if_present":
            rem_u = rem_u & add_u
        elif merge_variant == "broken_xor":
            add_u = set(a["add"]) ^ set(b["add"])
        return {"add": sorted(add_u), "remove": sorted(rem_u)}

    if crdt_type == "or_set":
        add_u = {(e, t) for e, t in a["adds"]} | {(e, t) for e, t in b["adds"]}
        rem_u = {(e, t) for e, t in a["removes"]} | {(e, t) for e, t in b["removes"]}
        if merge_variant == "broken_remove_only_if_present":
            rem_u = rem_u & add_u
        elif merge_variant == "broken_xor":
            add_u = {(e, t) for e, t in a["adds"]} ^ {(e, t) for e, t in b["adds"]}
        return {
            "adds": [[e, t] for e, t in sorted(add_u)],
            "removes": [[e, t] for e, t in sorted(rem_u)],
        }

    if crdt_type == "lww_element_set":
        def _merge_lww_dict(da: dict[str, list[Any]], db: dict[str, list[Any]]) -> dict[str, list[Any]]:
            res: dict[str, list[Any]] = {}
            for k in sorted(set(da.keys()) | set(db.keys())):
                if k in da and k in db:
                    ta = (float(da[k][0]), str(da[k][1]))
                    tb = (float(db[k][0]), str(db[k][1]))
                    if merge_variant == "broken_lww_min":
                        chosen = da[k] if ta <= tb else db[k]
                    elif merge_variant == "broken_lww_left_bias_tie":
                        # Breaks commutativity when timestamps equal but replica ids differ!
                        if float(da[k][0]) >= float(db[k][0]):
                            chosen = da[k]
                        else:
                            chosen = db[k]
                    else:
                        chosen = da[k] if ta >= tb else db[k]
                    res[k] = [float(chosen[0]), str(chosen[1])]
                elif k in da:
                    res[k] = [float(da[k][0]), str(da[k][1])]
                else:
                    res[k] = [float(db[k][0]), str(db[k][1])]
            return res

        return {
            "add": _merge_lww_dict(a["add"], b["add"]),
            "remove": _merge_lww_dict(a["remove"], b["remove"]),
        }

    raise ValueError(f"Unsupported crdt_type: {crdt_type}")


def _default_crdt_algebra_states(crdt_type: str) -> list[Any]:
    """Generate a rich, diverse set of canonical CRDT states covering empty, single, concurrent, tie, and tombstone cases."""
    if crdt_type == "g_counter":
        raw = [
            {},
            {"r0": 1},
            {"r1": 2},
            {"r0": 3, "r1": 1},
            {"r0": 1, "r1": 4, "r2": 2},
            {"r2": 5},
            {"r0": 3, "r1": 4, "r2": 5},
            {"r0": 2, "r2": 3},
        ]
    elif crdt_type == "pn_counter":
        raw = [
            {"p": {}, "n": {}},
            {"p": {"r0": 2}, "n": {}},
            {"p": {"r0": 1}, "n": {"r1": 3}},
            {"p": {"r1": 5}, "n": {"r0": 2}},
            {"p": {"r0": 4, "r2": 1}, "n": {"r1": 2, "r2": 4}},
            {"p": {"r2": 3}, "n": {"r2": 1}},
            {"p": {"r0": 4, "r1": 5, "r2": 3}, "n": {"r0": 2, "r1": 3, "r2": 4}},
        ]
    elif crdt_type == "g_set":
        raw = [[], ["a"], ["b"], ["a", "b"], ["b", "c"], ["a", "c", "d"], ["d"]]
    elif crdt_type == "2p_set":
        raw = [
            {"add": [], "remove": []},
            {"add": ["x"], "remove": []},
            {"add": [], "remove": ["x"]},
            {"add": ["x", "y"], "remove": ["y"]},
            {"add": ["y", "z"], "remove": ["x"]},
            {"add": ["x", "z"], "remove": ["z"]},
            {"add": ["x", "y", "z"], "remove": ["x", "y"]},
        ]
    elif crdt_type == "or_set":
        raw = [
            {"adds": [], "removes": []},
            {"adds": [["x", "r0:1"]], "removes": []},
            {"adds": [], "removes": [["x", "r0:1"]]},
            {"adds": [["x", "r0:1"], ["x", "r1:1"]], "removes": [["x", "r0:1"]]},
            {"adds": [["y", "r1:2"]], "removes": [["y", "r1:2"]]},
            {"adds": [["x", "r1:1"], ["y", "r2:1"]], "removes": []},
            {"adds": [["x", "r0:1"], ["y", "r2:1"]], "removes": [["x", "r0:1"], ["y", "r2:1"]]},
        ]
    else:  # lww_element_set
        raw = [
            {"add": {}, "remove": {}},
            {"add": {"x": [1.0, "r0"]}, "remove": {}},
            {"add": {"x": [1.0, "r1"]}, "remove": {}},
            {"add": {"x": [2.0, "r0"]}, "remove": {"x": [1.0, "r1"]}},
            {"add": {"y": [3.0, "r2"]}, "remove": {"x": [2.0, "r1"]}},
            {"add": {"x": [2.0, "r0"], "y": [1.0, "r0"]}, "remove": {"y": [3.0, "r1"]}},
            {"add": {"z": [5.0, "r1"]}, "remove": {"z": [5.0, "r1"]}},
        ]
    return [_normalize_crdt_state(crdt_type, st, f"default_state[{i}]") for i, st in enumerate(raw)]


def _empty_crdt_state(crdt_type: str) -> Any:
    if crdt_type == "g_counter":
        return {}
    if crdt_type == "pn_counter":
        return {"p": {}, "n": {}}
    if crdt_type == "g_set":
        return []
    if crdt_type == "2p_set":
        return {"add": [], "remove": []}
    if crdt_type == "or_set":
        return {"adds": [], "removes": []}
    if crdt_type == "lww_element_set":
        return {"add": {}, "remove": {}}
    raise ValueError(f"Unsupported crdt_type: {crdt_type}")


def _apply_local_crdt_op(
    crdt_type: str,
    state: Any,
    replica_id: str,
    seq: int,
    rng: np.random.Generator,
    element_pool: list[str],
) -> Any:
    """Apply a realistic local CRDT mutation on one replica."""
    st = copy.deepcopy(state)
    if crdt_type == "g_counter":
        delta = int(rng.integers(1, 5))
        st[replica_id] = st.get(replica_id, 0) + delta
        return dict(sorted(st.items()))

    if crdt_type == "pn_counter":
        delta = int(rng.integers(1, 5))
        branch = "p" if float(rng.random()) < 0.6 else "n"
        st[branch][replica_id] = st[branch].get(replica_id, 0) + delta
        st[branch] = dict(sorted(st[branch].items()))
        return st

    if crdt_type == "g_set":
        elem = element_pool[int(rng.integers(0, len(element_pool)))]
        return sorted(set(st) | {elem})

    if crdt_type == "2p_set":
        elem = element_pool[int(rng.integers(0, len(element_pool)))]
        if float(rng.random()) < 0.65:
            st["add"] = sorted(set(st["add"]) | {elem})
        else:
            st["remove"] = sorted(set(st["remove"]) | {elem})
        return st

    if crdt_type == "or_set":
        elem = element_pool[int(rng.integers(0, len(element_pool)))]
        if float(rng.random()) < 0.65 or not st["adds"]:
            tag = f"{replica_id}:{seq}"
            adds = {(e, t) for e, t in st["adds"]}
            adds.add((elem, tag))
            st["adds"] = [[e, t] for e, t in sorted(adds)]
        else:
            # Remove all currently observed tags for elem
            obs = [(e, t) for e, t in st["adds"] if e == elem]
            if not obs:
                # Or pick an element already present to trigger real concurrent add/remove races
                obs = [st["adds"][int(rng.integers(0, len(st["adds"])))]]
                target_e = obs[0][0]
                obs = [(e, t) for e, t in st["adds"] if e == target_e]
            rems = {(e, t) for e, t in st["removes"]} | set(obs)
            st["removes"] = [[e, t] for e, t in sorted(rems)]
        return st

    if crdt_type == "lww_element_set":
        elem = element_pool[int(rng.integers(0, len(element_pool)))]
        ts = float(seq + int(rng.integers(0, 3)))
        branch = "add" if float(rng.random()) < 0.6 else "remove"
        cur = st[branch].get(elem)
        if cur is None or (ts, replica_id) > (float(cur[0]), str(cur[1])):
            st[branch][elem] = [ts, replica_id]
        st[branch] = dict(sorted(st[branch].items()))
        return st

    raise ValueError(f"Unsupported crdt_type: {crdt_type}")


def solve_crdt_semilattice_law_audit(params: dict[str, Any]) -> dict[str, Any]:
    """Action 4: Exhaustive join-semilattice algebraic verification & partition/duplicate SEC simulation."""
    crdt_type = _norm_crdt_type(_as_str(params.get("crdt_type"), "crdt_type", default="g_counter"))
    merge_variant = _as_str(params.get("merge_variant"), "merge_variant", default="canonical")
    if merge_variant not in VALID_MERGE_VARIANTS:
        raise ValueError(f"Unknown merge_variant '{merge_variant}'; expected one of {VALID_MERGE_VARIANTS}")
    lww_bias = _as_str(params.get("lww_bias"), "lww_bias", default="add")
    if lww_bias not in ("add", "remove"):
        raise ValueError("'lww_bias' must be 'add' or 'remove'")

    raw_states = params.get("states")
    if raw_states is not None:
        if not isinstance(raw_states, list) or len(raw_states) == 0:
            raise ValueError("'states' must be a non-empty list of CRDT state objects")
        if len(raw_states) > MAX_CRDT_ALGEBRA_STATES:
            raise ValueError(f"'states' exceeds cap ({MAX_CRDT_ALGEBRA_STATES}), got {len(raw_states)}")
        states = [_normalize_crdt_state(crdt_type, st, f"states[{i}]") for i, st in enumerate(raw_states)]
    else:
        states = _default_crdt_algebra_states(crdt_type)

    n = len(states)
    keys = [_crdt_state_key(st) for st in states]

    # Precompute join table over S x S
    join_tbl: list[list[Any]] = [[None] * n for _ in range(n)]
    join_key: list[list[str]] = [[""] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            jv = _crdt_join(crdt_type, states[i], states[j], merge_variant)
            join_tbl[i][j] = jv
            join_key[i][j] = _crdt_state_key(jv)

    # 1. Idempotence: a |_| a == a
    idem_cex: dict[str, Any] | None = None
    idem_fail = 0
    for i in range(n):
        if join_key[i][i] != keys[i]:
            idem_fail += 1
            if idem_cex is None:
                idem_cex = {"a": states[i], "a_join_a": join_tbl[i][i]}

    # 2. Commutativity: a |_| b == b |_| a
    comm_cex: dict[str, Any] | None = None
    comm_fail = 0
    for i in range(n):
        for j in range(n):
            if join_key[i][j] != join_key[j][i]:
                comm_fail += 1
                if comm_cex is None:
                    comm_cex = {
                        "a": states[i],
                        "b": states[j],
                        "a_join_b": join_tbl[i][j],
                        "b_join_a": join_tbl[j][i],
                    }

    # 3. Associativity: (a |_| b) |_| c == a |_| (b |_| c)
    assoc_cex: dict[str, Any] | None = None
    assoc_fail = 0
    for i in range(n):
        for j in range(n):
            ab = join_tbl[i][j]
            for k in range(n):
                lhs = _crdt_join(crdt_type, ab, states[k], merge_variant)
                rhs = _crdt_join(crdt_type, states[i], join_tbl[j][k], merge_variant)
                if _crdt_state_key(lhs) != _crdt_state_key(rhs):
                    assoc_fail += 1
                    if assoc_cex is None:
                        assoc_cex = {
                            "a": states[i],
                            "b": states[j],
                            "c": states[k],
                            "lhs": lhs,
                            "rhs": rhs,
                        }

    # 4. Induced partial order: a <= b  iff  (a |_| b == b)
    le_mat = [[join_key[i][j] == keys[j] for j in range(n)] for i in range(n)]
    refl_fail = sum(1 for i in range(n) if not le_mat[i][i])

    antisym_cex: dict[str, Any] | None = None
    antisym_fail = 0
    for i in range(n):
        for j in range(n):
            if le_mat[i][j] and le_mat[j][i] and keys[i] != keys[j]:
                antisym_fail += 1
                if antisym_cex is None:
                    antisym_cex = {"a": states[i], "b": states[j]}

    trans_cex: dict[str, Any] | None = None
    trans_fail = 0
    for i in range(n):
        for j in range(n):
            if not le_mat[i][j]:
                continue
            for k in range(n):
                if le_mat[j][k] and not le_mat[i][k]:
                    trans_fail += 1
                    if trans_cex is None:
                        trans_cex = {"a": states[i], "b": states[j], "c": states[k]}

    # Least-upper-bound check: a <= u, b <= u, and (a <= c and b <= c) => u <= c
    lub_cex: dict[str, Any] | None = None
    lub_fail = 0
    for i in range(n):
        for j in range(n):
            u = join_tbl[i][j]
            uk = join_key[i][j]
            a_le_u = _crdt_state_key(_crdt_join(crdt_type, states[i], u, merge_variant)) == uk
            b_le_u = _crdt_state_key(_crdt_join(crdt_type, states[j], u, merge_variant)) == uk
            if not (a_le_u and b_le_u):
                lub_fail += 1
                if lub_cex is None:
                    lub_cex = {"reason": "join_not_upper_bound", "a": states[i], "b": states[j], "u": u}
                continue
            for k in range(n):
                if le_mat[i][k] and le_mat[j][k]:
                    u_le_c = _crdt_state_key(_crdt_join(crdt_type, u, states[k], merge_variant)) == keys[k]
                    if not u_le_c:
                        lub_fail += 1
                        if lub_cex is None:
                            lub_cex = {
                                "reason": "join_not_least_upper_bound",
                                "a": states[i],
                                "b": states[j],
                                "u": u,
                                "c": states[k],
                            }

    semilattice_axioms = {
        "state_sample_size": n,
        "idempotence_holds": idem_fail == 0,
        "idempotence_checked": n,
        "idempotence_failures": idem_fail,
        "idempotence_counterexample": idem_cex,
        "commutativity_holds": comm_fail == 0,
        "commutativity_checked": n * n,
        "commutativity_failures": comm_fail,
        "commutativity_counterexample": comm_cex,
        "associativity_holds": assoc_fail == 0,
        "associativity_checked": n * n * n,
        "associativity_failures": assoc_fail,
        "associativity_counterexample": assoc_cex,
        "partial_order_reflexivity_holds": refl_fail == 0,
        "partial_order_antisymmetry_holds": antisym_fail == 0,
        "partial_order_antisymmetry_failures": antisym_fail,
        "partial_order_antisymmetry_counterexample": antisym_cex,
        "partial_order_transitivity_holds": trans_fail == 0,
        "partial_order_transitivity_failures": trans_fail,
        "partial_order_transitivity_counterexample": trans_cex,
        "least_upper_bound_holds": lub_fail == 0,
        "least_upper_bound_failures": lub_fail,
        "least_upper_bound_counterexample": lub_cex,
        "is_valid_join_semilattice": (
            idem_fail == 0
            and comm_fail == 0
            and assoc_fail == 0
            and refl_fail == 0
            and antisym_fail == 0
            and trans_fail == 0
            and lub_fail == 0
        ),
    }

    # 5. Deterministic Partition / Reorder / Duplicate Message-Delivery SEC Simulation
    run_sim = _as_bool(params.get("run_sec_simulation"), "run_sec_simulation", default=True)
    sec_report: dict[str, Any] | None = None
    if run_sim:
        num_replicas = _as_int(params.get("num_replicas"), "num_replicas", default=5, min_val=2, max_val=MAX_CRDT_REPLICAS)
        num_rounds = _as_int(params.get("num_rounds"), "num_rounds", default=24, min_val=4, max_val=MAX_CRDT_ROUNDS)
        num_trials = _as_int(params.get("num_trials"), "num_trials", default=8, min_val=1, max_val=MAX_CRDT_TRIALS)
        seed = _as_int(params.get("seed"), "seed", default=20261219, min_val=0, max_val=2**31 - 1)
        drop_prob = _as_float(params.get("drop_prob"), "drop_prob", default=0.25, min_val=0.0, max_val=0.9)
        duplicate_prob = _as_float(params.get("duplicate_prob"), "duplicate_prob", default=0.35, min_val=0.0, max_val=1.0)
        reorder_prob = _as_float(params.get("reorder_prob"), "reorder_prob", default=0.50, min_val=0.0, max_val=1.0)

        rng = np.random.default_rng(seed)
        element_pool = [f"e{i}" for i in range(6)]
        replica_ids = [f"r{i}" for i in range(num_replicas)]

        converged_trials = 0
        total_sent = 0
        total_delivered = 0
        total_dropped = 0
        total_duplicated = 0
        total_reordered = 0
        first_divergence: dict[str, Any] | None = None

        for trial in range(num_trials):
            replicas = [_empty_crdt_state(crdt_type) for _ in range(num_replicas)]
            # Track pure canonical reference state across all local ops
            canonical_ref = _empty_crdt_state(crdt_type)
            seq_num = 1
            in_flight: list[tuple[int, Any]] = []  # (dst_idx, payload_state)

            # Phase 1: Network partition + local ops + intra-partition chaotic gossip
            split_pt = max(1, num_replicas // 2)
            part_rounds = max(2, num_rounds // 2)
            for _ in range(part_rounds):
                # Local mutations on random subset of replicas
                for r_idx in range(num_replicas):
                    if float(rng.random()) < 0.65:
                        mutated = _apply_local_crdt_op(
                            crdt_type, replicas[r_idx], replica_ids[r_idx], seq_num, rng, element_pool
                        )
                        seq_num += 1
                        replicas[r_idx] = mutated
                        canonical_ref = _crdt_join(crdt_type, canonical_ref, mutated, "canonical")

                # Intra-partition gossip with drops, duplicates, and out-of-order queueing
                for src in range(num_replicas):
                    dst = int(rng.integers(0, num_replicas))
                    if dst == src:
                        continue
                    same_partition = (src < split_pt and dst < split_pt) or (src >= split_pt and dst >= split_pt)
                    if not same_partition:
                        continue
                    total_sent += 1
                    if float(rng.random()) < drop_prob:
                        total_dropped += 1
                        continue
                    payload = copy.deepcopy(replicas[src])
                    in_flight.append((dst, payload))
                    if float(rng.random()) < duplicate_prob:
                        total_duplicated += 1
                        in_flight.append((dst, copy.deepcopy(payload)))

                if len(in_flight) > 1 and float(rng.random()) < reorder_prob:
                    total_reordered += 1
                    perm = rng.permutation(len(in_flight))
                    in_flight = [in_flight[int(p)] for p in perm]

                # Deliver a fraction of in-flight messages out of order
                deliver_n = len(in_flight) // 2
                for _ in range(deliver_n):
                    dst, payload = in_flight.pop(0)
                    replicas[dst] = _crdt_join(crdt_type, replicas[dst], payload, merge_variant)
                    total_delivered += 1

            # Phase 2: Partition heals -> snapshot all replica states and deliver EVERY peer's state
            # to EVERY other replica in randomized, reordered, duplicated order!
            heal_snapshots = [copy.deepcopy(st) for st in replicas]
            heal_queue: list[tuple[int, Any]] = list(in_flight)
            for src in range(num_replicas):
                for dst in range(num_replicas):
                    if src == dst:
                        continue
                    total_sent += 1
                    heal_queue.append((dst, copy.deepcopy(heal_snapshots[src])))
                    if float(rng.random()) < duplicate_prob:
                        total_duplicated += 1
                        heal_queue.append((dst, copy.deepcopy(heal_snapshots[src])))

            if len(heal_queue) > 1:
                total_reordered += 1
                perm = rng.permutation(len(heal_queue))
                heal_queue = [heal_queue[int(p)] for p in perm]

            for dst, payload in heal_queue:
                replicas[dst] = _crdt_join(crdt_type, replicas[dst], payload, merge_variant)
                total_delivered += 1

            final_keys = [_crdt_state_key(st) for st in replicas]
            ref_key = _crdt_state_key(canonical_ref)
            all_identical = len(set(final_keys)) == 1
            matches_ref = all(k == ref_key for k in final_keys)
            final_vals = [_crdt_query(crdt_type, st, lww_bias) for st in replicas]
            vals_identical = len({_crdt_state_key(v) for v in final_vals}) == 1

            if all_identical and matches_ref and vals_identical:
                converged_trials += 1
            elif first_divergence is None:
                first_divergence = {
                    "trial": trial,
                    "all_replicas_identical": all_identical,
                    "matches_canonical_reference_join": matches_ref,
                    "replica_0_state": replicas[0],
                    "replica_1_state": replicas[1],
                    "canonical_reference_state": canonical_ref,
                    "replica_values": final_vals,
                }

        sec_report = {
            "num_replicas": num_replicas,
            "num_rounds": num_rounds,
            "num_trials": num_trials,
            "seed": seed,
            "messages_sent": total_sent,
            "messages_delivered": total_delivered,
            "messages_dropped": total_dropped,
            "messages_duplicated": total_duplicated,
            "reordering_events": total_reordered,
            "converged_trials": converged_trials,
            "convergence_rate": float(converged_trials) / float(num_trials),
            "sec_100pct_converged": converged_trials == num_trials,
            "first_divergence_witness": first_divergence,
        }

    verified_all = bool(semilattice_axioms["is_valid_join_semilattice"]) and (
        sec_report is None or bool(sec_report["sec_100pct_converged"])
    )

    return {
        "ok": True,
        "action": "crdt_semilattice_law_audit",
        "oracle": "temporal_logic_and_crdt_oracle",
        "version": ORACLE_VERSION,
        "crdt_type": crdt_type,
        "merge_variant": merge_variant,
        "lww_bias": lww_bias if crdt_type == "lww_element_set" else None,
        "semilattice_axioms": semilattice_axioms,
        "sec_simulation": sec_report,
        "verified": verified_all,
    }


# ===========================================================================
# ACTION 5: Finite Category, Functor & Monad Law Checker
# ===========================================================================
def _parse_finite_category(raw_cat: Any, prefix: str = "category.") -> dict[str, Any]:
    if not isinstance(raw_cat, dict):
        raise ValueError(f"{prefix[:-1]} must be a dict")
    raw_objs = raw_cat.get("objects")
    if not isinstance(raw_objs, list) or len(raw_objs) == 0:
        raise ValueError(f"{prefix}objects must be a non-empty list")
    if len(raw_objs) > MAX_CAT_OBJECTS:
        raise ValueError(f"{prefix}objects exceeds cap ({MAX_CAT_OBJECTS})")

    objects: list[str] = []
    obj_set: set[str] = set()
    for i, ro in enumerate(raw_objs):
        oid = _normalize_id(ro, f"{prefix}objects[{i}]")
        if oid in obj_set:
            raise ValueError(f"{prefix}duplicate object '{oid}'")
        obj_set.add(oid)
        objects.append(oid)

    raw_morphs = raw_cat.get("morphisms")
    if raw_morphs is None:
        raise ValueError(f"{prefix}missing required 'morphisms'")
    morphisms: dict[str, tuple[str, str]] = {}
    if isinstance(raw_morphs, dict):
        if len(raw_morphs) > MAX_CAT_MORPHISMS:
            raise ValueError(f"{prefix}morphisms exceeds cap ({MAX_CAT_MORPHISMS})")
        for mk, mv in raw_morphs.items():
            mid = _normalize_id(mk, f"{prefix}morphism name")
            if isinstance(mv, dict) and "src" in mv and "dst" in mv:
                src = _normalize_id(mv["src"], f"{prefix}morphisms['{mid}'].src")
                dst = _normalize_id(mv["dst"], f"{prefix}morphisms['{mid}'].dst")
            elif isinstance(mv, (list, tuple)) and len(mv) == 2:
                src = _normalize_id(mv[0], f"{prefix}morphisms['{mid}'][0]")
                dst = _normalize_id(mv[1], f"{prefix}morphisms['{mid}'][1]")
            else:
                raise ValueError(f"{prefix}morphisms['{mid}'] must be {{'src': A, 'dst': B}} or [A, B]")
            morphisms[mid] = (src, dst)
    elif isinstance(raw_morphs, list):
        if len(raw_morphs) > MAX_CAT_MORPHISMS:
            raise ValueError(f"{prefix}morphisms exceeds cap ({MAX_CAT_MORPHISMS})")
        for i, mv in enumerate(raw_morphs):
            if not isinstance(mv, dict) or "name" not in mv or "src" not in mv or "dst" not in mv:
                raise ValueError(f"{prefix}morphisms[{i}] must have 'name', 'src', 'dst'")
            mid = _normalize_id(mv["name"], f"{prefix}morphisms[{i}].name")
            if mid in morphisms:
                raise ValueError(f"{prefix}duplicate morphism '{mid}'")
            morphisms[mid] = (
                _normalize_id(mv["src"], f"{prefix}morphisms[{i}].src"),
                _normalize_id(mv["dst"], f"{prefix}morphisms[{i}].dst"),
            )
    else:
        raise ValueError(f"{prefix}morphisms must be a dict or list")

    raw_ids = raw_cat.get("identities")
    if not isinstance(raw_ids, dict):
        raise ValueError(f"{prefix}identities must be a dict mapping object -> identity_morphism")
    identities: dict[str, str] = {}
    for ok_raw, mv_raw in raw_ids.items():
        identities[_normalize_id(ok_raw, f"{prefix}identities key")] = _normalize_id(
            mv_raw, f"{prefix}identities['{ok_raw}']"
        )

    raw_comp = raw_cat.get("composition")
    if raw_comp is None:
        raise ValueError(f"{prefix}missing required 'composition'")
    comp: dict[tuple[str, str], str] = {}
    if isinstance(raw_comp, dict):
        for k, v in raw_comp.items():
            if isinstance(v, dict):
                g_id = _normalize_id(k, f"{prefix}composition outer key")
                for fk, hv in v.items():
                    f_id = _normalize_id(fk, f"{prefix}composition['{g_id}'] key")
                    comp[(g_id, f_id)] = _normalize_id(hv, f"{prefix}composition['{g_id}']['{f_id}']")
            else:
                ks = _as_str(k, f"{prefix}composition key")
                if " o " in ks:
                    parts = ks.split(" o ", 1)
                elif "∘" in ks:
                    parts = ks.split("∘", 1)
                elif "," in ks:
                    parts = ks.split(",", 1)
                else:
                    raise ValueError(
                        f"{prefix}composition string key '{ks}' must use 'g o f', 'g∘f', or 'g,f'"
                    )
                g_id = _normalize_id(parts[0], f"{prefix}composition g")
                f_id = _normalize_id(parts[1], f"{prefix}composition f")
                comp[(g_id, f_id)] = _normalize_id(v, f"{prefix}composition['{ks}']")
    elif isinstance(raw_comp, list):
        for i, entry in enumerate(raw_comp):
            if not isinstance(entry, (list, tuple)) or len(entry) != 3:
                raise ValueError(f"{prefix}composition[{i}] must be [g, f, g_o_f]")
            comp[
                (_normalize_id(entry[0], f"{prefix}composition[{i}][0]"),
                 _normalize_id(entry[1], f"{prefix}composition[{i}][1]"))
            ] = _normalize_id(entry[2], f"{prefix}composition[{i}][2]")
    else:
        raise ValueError(f"{prefix}composition must be a dict or list of [g, f, h] triples")

    return {
        "objects": objects,
        "obj_set": obj_set,
        "morphisms": morphisms,
        "identities": identities,
        "comp": comp,
    }


def _audit_category_laws(cat: dict[str, Any]) -> dict[str, Any]:
    objects: list[str] = cat["objects"]
    obj_set: set[str] = cat["obj_set"]
    morphs: dict[str, tuple[str, str]] = cat["morphisms"]
    ids: dict[str, str] = cat["identities"]
    comp: dict[tuple[str, str], str] = cat["comp"]

    violations: list[dict[str, Any]] = []
    # 1. Morphism typing
    for m, (src, dst) in sorted(morphs.items()):
        if src not in obj_set or dst not in obj_set:
            violations.append({"law": "morphism_typing", "morphism": m, "src": src, "dst": dst})

    # 2. Identity existence & endomorphism typing
    id_typing_ok = True
    for obj in objects:
        if obj not in ids:
            id_typing_ok = False
            violations.append({"law": "identity_missing", "object": obj})
        else:
            idm = ids[obj]
            if idm not in morphs or morphs[idm] != (obj, obj):
                id_typing_ok = False
                violations.append({
                    "law": "identity_typing",
                    "object": obj,
                    "identity": idm,
                    "actual_type": list(morphs[idm]) if idm in morphs else None,
                })

    # 3. Composition totality & typing
    composable_pairs: list[tuple[str, str]] = []
    comp_typing_ok = True
    for g, (g_src, g_dst) in sorted(morphs.items()):
        for f, (f_src, f_dst) in sorted(morphs.items()):
            if f_dst == g_src:
                composable_pairs.append((g, f))
                if (g, f) not in comp:
                    comp_typing_ok = False
                    violations.append({"law": "composition_missing", "g": g, "f": f})
                else:
                    h = comp[(g, f)]
                    if h not in morphs or morphs[h] != (f_src, g_dst):
                        comp_typing_ok = False
                        violations.append({
                            "law": "composition_typing",
                            "g": g,
                            "f": f,
                            "result": h,
                            "expected_type": [f_src, g_dst],
                            "actual_type": list(morphs[h]) if h in morphs else None,
                        })

    # 4. Left & right identity laws
    left_id_ok = True
    right_id_ok = True
    for f, (src, dst) in sorted(morphs.items()):
        id_dst = ids.get(dst)
        if id_dst is not None and (id_dst, f) in comp:
            if comp[(id_dst, f)] != f:
                left_id_ok = False
                violations.append({
                    "law": "left_identity",
                    "f": f,
                    "id_dst": id_dst,
                    "lhs": comp[(id_dst, f)],
                    "rhs": f,
                })
        else:
            left_id_ok = False
        id_src = ids.get(src)
        if id_src is not None and (f, id_src) in comp:
            if comp[(f, id_src)] != f:
                right_id_ok = False
                violations.append({
                    "law": "right_identity",
                    "f": f,
                    "id_src": id_src,
                    "lhs": comp[(f, id_src)],
                    "rhs": f,
                })
        else:
            right_id_ok = False

    # 5. Associativity across ALL composable triples (h, g, f): (h o g) o f == h o (g o f)
    assoc_checked = 0
    assoc_ok = True
    for h, (h_src, _) in sorted(morphs.items()):
        for g, (g_src, g_dst) in sorted(morphs.items()):
            if g_dst != h_src:
                continue
            for f, (_, f_dst) in sorted(morphs.items()):
                if f_dst != g_src:
                    continue
                assoc_checked += 1
                hg = comp.get((h, g))
                gf = comp.get((g, f))
                lhs = comp.get((hg, f)) if hg is not None else None
                rhs = comp.get((h, gf)) if gf is not None else None
                if lhs is None or rhs is None or lhs != rhs:
                    assoc_ok = False
                    violations.append({
                        "law": "associativity",
                        "h": h,
                        "g": g,
                        "f": f,
                        "lhs_(h_o_g)_o_f": lhs,
                        "rhs_h_o_(g_o_f)": rhs,
                    })

    all_ok = len(violations) == 0 and id_typing_ok and comp_typing_ok and left_id_ok and right_id_ok and assoc_ok
    return {
        "object_count": len(objects),
        "morphism_count": len(morphs),
        "composable_pairs_checked": len(composable_pairs),
        "associativity_triples_checked": assoc_checked,
        "identity_typing_holds": id_typing_ok,
        "composition_typing_holds": comp_typing_ok,
        "left_identity_holds": left_id_ok,
        "right_identity_holds": right_id_ok,
        "associativity_holds": assoc_ok,
        "is_valid_category": all_ok,
        "violation_count": len(violations),
        "violations": violations[:20],
    }


def _audit_functor_laws(
    src_cat: dict[str, Any],
    dst_cat: dict[str, Any],
    raw_functor: Any,
    label: str = "functor",
) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    if not isinstance(raw_functor, dict):
        raise ValueError(f"'{label}' must be a dict with 'obj_map' and 'morph_map'")
    variance = _as_str(raw_functor.get("variance"), f"{label}.variance", default="covariant")
    if variance not in ("covariant", "contravariant"):
        raise ValueError(f"{label}.variance must be 'covariant' or 'contravariant'")

    raw_om = raw_functor.get("obj_map")
    raw_mm = raw_functor.get("morph_map")
    if not isinstance(raw_om, dict) or not isinstance(raw_mm, dict):
        raise ValueError(f"'{label}' requires dict 'obj_map' and dict 'morph_map'")

    obj_map = {_normalize_id(k, f"{label}.obj_map key"): _normalize_id(v, f"{label}.obj_map val") for k, v in raw_om.items()}
    morph_map = {_normalize_id(k, f"{label}.morph_map key"): _normalize_id(v, f"{label}.morph_map val") for k, v in raw_mm.items()}

    violations: list[dict[str, Any]] = []
    # Object mapping totality
    for obj in src_cat["objects"]:
        if obj not in obj_map or obj_map[obj] not in dst_cat["obj_set"]:
            violations.append({"law": "functor_object_mapping", "object": obj, "mapped": obj_map.get(obj)})

    # Morphism typing
    typing_ok = True
    for m, (src, dst) in sorted(src_cat["morphisms"].items()):
        fm = morph_map.get(m)
        if fm is None or fm not in dst_cat["morphisms"]:
            typing_ok = False
            violations.append({"law": "functor_morphism_missing", "morphism": m, "mapped": fm})
            continue
        if src in obj_map and dst in obj_map:
            exp = (obj_map[src], obj_map[dst]) if variance == "covariant" else (obj_map[dst], obj_map[src])
            if dst_cat["morphisms"][fm] != exp:
                typing_ok = False
                violations.append({
                    "law": "functor_morphism_typing",
                    "morphism": m,
                    "F_m": fm,
                    "expected_type": list(exp),
                    "actual_type": list(dst_cat["morphisms"][fm]),
                })

    # Identity preservation: F(id_A) == id_{F(A)}
    id_pres_ok = True
    for obj in src_cat["objects"]:
        id_a = src_cat["identities"].get(obj)
        fa = obj_map.get(obj)
        id_fa = dst_cat["identities"].get(fa) if fa is not None else None
        f_id_a = morph_map.get(id_a) if id_a is not None else None
        if f_id_a is None or id_fa is None or f_id_a != id_fa:
            id_pres_ok = False
            violations.append({
                "law": "functor_identity_preservation",
                "object": obj,
                "lhs_F_id_A": f_id_a,
                "rhs_id_F_A": id_fa,
            })

    # Composition preservation: F(g o f) == F(g) o F(f) [or F(f) o F(g) for contravariant]
    comp_pres_ok = True
    pairs_checked = 0
    for (g, f), gf in sorted(src_cat["comp"].items()):
        if g not in src_cat["morphisms"] or f not in src_cat["morphisms"]:
            continue
        if src_cat["morphisms"][f][1] != src_cat["morphisms"][g][0]:
            continue
        pairs_checked += 1
        lhs = morph_map.get(gf)
        fg = morph_map.get(g)
        ff = morph_map.get(f)
        if variance == "covariant":
            rhs = dst_cat["comp"].get((fg, ff)) if (fg is not None and ff is not None) else None
        else:
            rhs = dst_cat["comp"].get((ff, fg)) if (fg is not None and ff is not None) else None
        if lhs is None or rhs is None or lhs != rhs:
            comp_pres_ok = False
            violations.append({
                "law": "functor_composition_preservation",
                "g": g,
                "f": f,
                "g_o_f": gf,
                "lhs_F(g_o_f)": lhs,
                "rhs_F(g)_o_F(f)" if variance == "covariant" else "rhs_F(f)_o_F(g)": rhs,
            })

    report = {
        "variance": variance,
        "typing_holds": typing_ok,
        "identity_preservation_holds": id_pres_ok,
        "composition_preservation_holds": comp_pres_ok,
        "composable_pairs_checked": pairs_checked,
        "is_valid_functor": (len(violations) == 0) and typing_ok and id_pres_ok and comp_pres_ok,
        "violation_count": len(violations),
        "violations": violations[:20],
    }
    return report, obj_map, morph_map


def _audit_categorical_monad(
    cat: dict[str, Any],
    functor_spec: Any,
    raw_unit: Any,
    raw_mult: Any,
) -> dict[str, Any]:
    """Verify exact categorical monad (T, eta, mu): endofunctor, naturality, left/right unit, associativity."""
    t_report, t_obj, t_morph = _audit_functor_laws(cat, cat, functor_spec, label="monad.functor")
    if t_report["variance"] != "covariant":
        raise ValueError("Monad endofunctor T must be covariant")
    if not isinstance(raw_unit, dict) or not isinstance(raw_mult, dict):
        raise ValueError("Categorical monad requires dict 'unit' (eta) and dict 'multiplication' (mu)")

    eta = {_normalize_id(k, "unit key"): _normalize_id(v, "unit val") for k, v in raw_unit.items()}
    mu = {_normalize_id(k, "mult key"): _normalize_id(v, "mult val") for k, v in raw_mult.items()}

    morphs = cat["morphisms"]
    comp = cat["comp"]
    ids = cat["identities"]
    violations: list[dict[str, Any]] = []

    # 1. Typing of eta_A: A -> T(A) and mu_A: T(T(A)) -> T(A)
    eta_typing_ok = True
    mu_typing_ok = True
    for a in cat["objects"]:
        ta = t_obj.get(a)
        tta = t_obj.get(ta) if ta is not None else None
        ea = eta.get(a)
        if ea is None or ea not in morphs or ta is None or morphs[ea] != (a, ta):
            eta_typing_ok = False
            violations.append({
                "law": "unit_typing",
                "object": a,
                "eta_A": ea,
                "expected_type": [a, ta],
                "actual_type": list(morphs[ea]) if ea in morphs else None,
            })
        ma = mu.get(a)
        if ma is None or ma not in morphs or ta is None or tta is None or morphs[ma] != (tta, ta):
            mu_typing_ok = False
            violations.append({
                "law": "multiplication_typing",
                "object": a,
                "mu_A": ma,
                "expected_type": [tta, ta],
                "actual_type": list(morphs[ma]) if ma in morphs else None,
            })

    # 2. Naturality of eta: T(f) o eta_A == eta_B o f
    eta_nat_ok = True
    for f, (a, b) in sorted(morphs.items()):
        tf = t_morph.get(f)
        ea = eta.get(a)
        eb = eta.get(b)
        lhs = comp.get((tf, ea)) if (tf is not None and ea is not None) else None
        rhs = comp.get((eb, f)) if eb is not None else None
        if lhs is None or rhs is None or lhs != rhs:
            eta_nat_ok = False
            violations.append({
                "law": "eta_naturality",
                "f": f,
                "src": a,
                "dst": b,
                "lhs_Tf_o_etaA": lhs,
                "rhs_etaB_o_f": rhs,
            })

    # 3. Naturality of mu: T(f) o mu_A == mu_B o T(T(f))
    mu_nat_ok = True
    for f, (a, b) in sorted(morphs.items()):
        tf = t_morph.get(f)
        ttf = t_morph.get(tf) if tf is not None else None
        ma = mu.get(a)
        mb = mu.get(b)
        lhs = comp.get((tf, ma)) if (tf is not None and ma is not None) else None
        rhs = comp.get((mb, ttf)) if (mb is not None and ttf is not None) else None
        if lhs is None or rhs is None or lhs != rhs:
            mu_nat_ok = False
            violations.append({
                "law": "mu_naturality",
                "f": f,
                "src": a,
                "dst": b,
                "lhs_Tf_o_muA": lhs,
                "rhs_muB_o_TTf": rhs,
            })

    # 4. Left unit: mu_A o eta_{T(A)} == id_{T(A)}
    # 5. Right unit: mu_A o T(eta_A) == id_{T(A)}
    # 6. Associativity: mu_A o mu_{T(A)} == mu_A o T(mu_A)
    left_unit_ok = True
    right_unit_ok = True
    assoc_ok = True
    for a in cat["objects"]:
        ta = t_obj.get(a)
        ma = mu.get(a)
        ea = eta.get(a)
        id_ta = ids.get(ta) if ta is not None else None

        # Left unit
        eta_ta = eta.get(ta) if ta is not None else None
        lu_lhs = comp.get((ma, eta_ta)) if (ma is not None and eta_ta is not None) else None
        if lu_lhs is None or id_ta is None or lu_lhs != id_ta:
            left_unit_ok = False
            violations.append({
                "law": "monad_left_unit",
                "object": a,
                "lhs_muA_o_etaTA": lu_lhs,
                "rhs_idTA": id_ta,
            })

        # Right unit
        t_ea = t_morph.get(ea) if ea is not None else None
        ru_lhs = comp.get((ma, t_ea)) if (ma is not None and t_ea is not None) else None
        if ru_lhs is None or id_ta is None or ru_lhs != id_ta:
            right_unit_ok = False
            violations.append({
                "law": "monad_right_unit",
                "object": a,
                "lhs_muA_o_TetaA": ru_lhs,
                "rhs_idTA": id_ta,
            })

        # Associativity
        mu_ta = mu.get(ta) if ta is not None else None
        t_ma = t_morph.get(ma) if ma is not None else None
        as_lhs = comp.get((ma, mu_ta)) if (ma is not None and mu_ta is not None) else None
        as_rhs = comp.get((ma, t_ma)) if (ma is not None and t_ma is not None) else None
        if as_lhs is None or as_rhs is None or as_lhs != as_rhs:
            assoc_ok = False
            violations.append({
                "law": "monad_associativity",
                "object": a,
                "lhs_muA_o_muTA": as_lhs,
                "rhs_muA_o_TmuA": as_rhs,
            })

    is_valid = (
        t_report["is_valid_functor"]
        and eta_typing_ok
        and mu_typing_ok
        and eta_nat_ok
        and mu_nat_ok
        and left_unit_ok
        and right_unit_ok
        and assoc_ok
    )
    return {
        "endofunctor_audit": t_report,
        "unit_typing_holds": eta_typing_ok,
        "multiplication_typing_holds": mu_typing_ok,
        "eta_naturality_holds": eta_nat_ok,
        "mu_naturality_holds": mu_nat_ok,
        "left_unit_holds": left_unit_ok,
        "right_unit_holds": right_unit_ok,
        "associativity_holds": assoc_ok,
        "is_valid_monad": is_valid,
        "violation_count": len(violations),
        "violations": violations[:20],
    }


def _audit_kleisli_builtin_monad(monad_name: str, domain: list[int]) -> dict[str, Any]:
    """Exhaustive Kleisli monad law checker (left unit, right unit, associativity, functor laws)."""
    valid_names = {
        "maybe",
        "either",
        "list",
        "powerset",
        "writer",
        "state",
        "buggy_maybe_left_unit",
        "buggy_maybe_right_unit",
        "buggy_list_reverse_bind",
        "buggy_writer_sub_log",
        "buggy_powerset_intersect",
    }
    if monad_name not in valid_names:
        raise ValueError(f"Unknown kleisli_monad '{monad_name}'; expected one of {sorted(valid_names)}")

    dom = domain
    dom_mod = len(dom)

    # Pure endomorphisms on domain for functor checks
    def h_id(x: int) -> int:
        return x

    def h_inc(x: int) -> int:
        return dom[(dom.index(x) + 1) % dom_mod]

    def h_dbl(x: int) -> int:
        return dom[(dom.index(x) * 2) % dom_mod]

    # Build monad operations (ret, bind, test_m_values, arrows)
    ret_fn: Callable[[int], Any]
    bind_fn: Callable[[Any, Callable[[int], Any]], Any]
    m_values: list[Any]
    arrows: list[tuple[str, Callable[[int], Any]]]

    if monad_name in ("maybe", "buggy_maybe_left_unit", "buggy_maybe_right_unit"):
        def ret_maybe(x: int) -> Any:
            if monad_name == "buggy_maybe_left_unit":
                return None
            return ("Just", x)

        def bind_maybe(m: Any, f: Callable[[int], Any]) -> Any:
            if m is None:
                return None
            val = m[1]
            if monad_name == "buggy_maybe_right_unit" and val == dom[0]:
                return None
            return f(val)

        ret_fn, bind_fn = ret_maybe, bind_maybe
        m_values = [None] + [("Just", x) for x in dom]
        arrows = [
            ("f_even", lambda x: ("Just", h_inc(x)) if (x % 2 == 0) else None),
            ("f_nz", lambda x: None if x == dom[0] else ("Just", h_dbl(x))),
            ("f_just_inc", lambda x: ("Just", h_inc(x))),
            ("f_const_none", lambda x: None),
        ]
    elif monad_name == "either":
        def ret_either(x: int) -> Any:
            return ("Right", x)

        def bind_either(m: Any, f: Callable[[int], Any]) -> Any:
            return m if m[0] == "Left" else f(m[1])

        ret_fn, bind_fn = ret_either, bind_either
        m_values = [("Left", "errA"), ("Left", "errB")] + [("Right", x) for x in dom]
        arrows = [
            ("f_div", lambda x: ("Left", "zero") if x == dom[0] else ("Right", h_inc(x))),
            ("f_odd", lambda x: ("Left", "odd") if (x % 2 != 0) else ("Right", h_dbl(x))),
            ("f_ok", lambda x: ("Right", h_inc(x))),
        ]
    elif monad_name in ("list", "buggy_list_reverse_bind"):
        def ret_list(x: int) -> Any:
            return (x,)

        def bind_list(m: Any, f: Callable[[int], Any]) -> Any:
            out: list[int] = []
            for elem in m:
                out.extend(f(elem))
            if monad_name == "buggy_list_reverse_bind":
                out.reverse()
            return tuple(out)

        ret_fn, bind_fn = ret_list, bind_list
        m_values = [(), (dom[0],), (dom[0], dom[-1]), tuple(dom[: min(3, len(dom))])]
        arrows = [
            ("f_pair", lambda x: (x, h_inc(x))),
            ("f_empty_on_0", lambda x: () if x == dom[0] else (h_dbl(x), x)),
            ("f_single", lambda x: (h_inc(x),)),
        ]
    elif monad_name in ("powerset", "buggy_powerset_intersect"):
        def ret_ps(x: int) -> Any:
            return (x,)

        def bind_ps(m: Any, f: Callable[[int], Any]) -> Any:
            if monad_name == "buggy_powerset_intersect":
                if not m:
                    return ()
                acc = set(f(m[0]))
                for elem in m[1:]:
                    acc &= set(f(elem))
                return tuple(sorted(acc))
            acc_u: set[int] = set()
            for elem in m:
                acc_u.update(f(elem))
            return tuple(sorted(acc_u))

        ret_fn, bind_fn = ret_ps, bind_ps
        m_values = [(), (dom[0],), tuple(sorted({dom[0], dom[-1]})), tuple(sorted(set(dom[: min(3, len(dom))])))]
        arrows = [
            ("f_pair", lambda x: tuple(sorted({x, h_inc(x)}))),
            ("f_even_empty", lambda x: () if x == dom[0] else tuple(sorted({h_inc(x), h_dbl(x)}))),
            ("f_all_two", lambda x: tuple(sorted({dom[0], h_dbl(x)}))),
        ]
    elif monad_name in ("writer", "buggy_writer_sub_log"):
        def ret_writer(x: int) -> Any:
            return (x, 0)

        def bind_writer(m: Any, f: Callable[[int], Any]) -> Any:
            val, log1 = m
            val2, log2 = f(val)
            if monad_name == "buggy_writer_sub_log":
                return (val2, log1 - log2)
            return (val2, log1 + log2)

        ret_fn, bind_fn = ret_writer, bind_writer
        m_values = [(x, w) for x in dom for w in (0, 2, -1)]
        arrows = [
            ("f_log_plus", lambda x: (h_inc(x), x + 1)),
            ("f_log_dbl", lambda x: (h_dbl(x), 3)),
            ("f_log_zero", lambda x: (x, 0)),
        ]
    else:  # state over finite state space S = {0, 1}
        state_space = (0, 1)

        def ret_state(x: int) -> Any:
            return tuple((s, (x, s)) for s in state_space)

        def bind_state(m: Any, f: Callable[[int], Any]) -> Any:
            m_dict = dict(m)
            out = []
            for s in state_space:
                a, s1 = m_dict[s]
                f_dict = dict(f(a))
                out.append((s, f_dict[s1]))
            return tuple(out)

        ret_fn, bind_fn = ret_state, bind_state
        m_values = [
            ret_state(dom[0]),
            tuple((s, (h_inc(dom[0]), 1 - s)) for s in state_space),
            tuple((s, (dom[s % dom_mod], s)) for s in state_space),
        ]
        arrows = [
            ("f_flip", lambda x: tuple((s, (h_inc(x), 1 - s)) for s in state_space)),
            ("f_read_state", lambda x: tuple((s, (dom[(dom.index(x) + s) % dom_mod], s)) for s in state_space)),
            ("f_set_1", lambda x: tuple((s, (h_dbl(x), 1)) for s in state_space)),
        ]

    def _ser(v: Any) -> Any:
        if isinstance(v, tuple):
            return [_ser(x) for x in v]
        return v

    # 1. Left identity: bind(return(x), f) == f(x)
    left_cex: dict[str, Any] | None = None
    left_fail = 0
    left_checked = 0
    for x in dom:
        for fname, ffn in arrows:
            left_checked += 1
            lhs = bind_fn(ret_fn(x), ffn)
            rhs = ffn(x)
            if lhs != rhs:
                left_fail += 1
                if left_cex is None:
                    left_cex = {"x": x, "f": fname, "lhs": _ser(lhs), "rhs": _ser(rhs)}

    # 2. Right identity: bind(m, return) == m
    right_cex: dict[str, Any] | None = None
    right_fail = 0
    right_checked = 0
    for m in m_values:
        right_checked += 1
        lhs = bind_fn(m, ret_fn)
        if lhs != m:
            right_fail += 1
            if right_cex is None:
                right_cex = {"m": _ser(m), "lhs": _ser(lhs), "rhs": _ser(m)}

    # 3. Associativity: bind(bind(m, f), g) == bind(m, lambda x: bind(f(x), g))
    assoc_cex: dict[str, Any] | None = None
    assoc_fail = 0
    assoc_checked = 0
    for m in m_values:
        for fname, ffn in arrows:
            for gname, gfn in arrows:
                assoc_checked += 1
                lhs = bind_fn(bind_fn(m, ffn), gfn)
                rhs = bind_fn(m, lambda x, _f=ffn, _g=gfn: bind_fn(_f(x), _g))
                if lhs != rhs:
                    assoc_fail += 1
                    if assoc_cex is None:
                        assoc_cex = {
                            "m": _ser(m),
                            "f": fname,
                            "g": gname,
                            "lhs": _ser(lhs),
                            "rhs": _ser(rhs),
                        }

    # 4. Derived Functor laws: fmap(h, m) = bind(m, return o h)
    def fmap(h: Callable[[int], int], m: Any) -> Any:
        return bind_fn(m, lambda x: ret_fn(h(x)))

    fid_fail = 0
    fcomp_fail = 0
    fid_cex: dict[str, Any] | None = None
    fcomp_cex: dict[str, Any] | None = None
    for m in m_values:
        lhs_id = fmap(h_id, m)
        if lhs_id != m:
            fid_fail += 1
            if fid_cex is None:
                fid_cex = {"m": _ser(m), "fmap_id_m": _ser(lhs_id)}
        lhs_c = fmap(lambda x: h_dbl(h_inc(x)), m)
        rhs_c = fmap(h_dbl, fmap(h_inc, m))
        if lhs_c != rhs_c:
            fcomp_fail += 1
            if fcomp_cex is None:
                fcomp_cex = {"m": _ser(m), "lhs": _ser(lhs_c), "rhs": _ser(rhs_c)}

    all_ok = (left_fail == 0) and (right_fail == 0) and (assoc_fail == 0) and (fid_fail == 0) and (fcomp_fail == 0)
    return {
        "kleisli_monad": monad_name,
        "domain": dom,
        "left_identity_holds": left_fail == 0,
        "left_identity_checked": left_checked,
        "left_identity_failures": left_fail,
        "left_identity_counterexample": left_cex,
        "right_identity_holds": right_fail == 0,
        "right_identity_checked": right_checked,
        "right_identity_failures": right_fail,
        "right_identity_counterexample": right_cex,
        "associativity_holds": assoc_fail == 0,
        "associativity_checked": assoc_checked,
        "associativity_failures": assoc_fail,
        "associativity_counterexample": assoc_cex,
        "derived_functor_identity_holds": fid_fail == 0,
        "derived_functor_identity_counterexample": fid_cex,
        "derived_functor_composition_holds": fcomp_fail == 0,
        "derived_functor_composition_counterexample": fcomp_cex,
        "is_valid_monad": all_ok,
    }


def _audit_kleisli_custom_table(params: dict[str, Any]) -> dict[str, Any]:
    """Exhaustive Kleisli monad law checker on an explicit user-supplied finite (return_map, arrows, bind_table)."""
    raw_vals = params.get("values")
    raw_mvals = params.get("monad_values")
    raw_ret = params.get("return_map")
    raw_arrows = params.get("arrows")
    raw_bind = params.get("bind_table")
    if not (
        isinstance(raw_vals, list)
        and raw_vals
        and isinstance(raw_mvals, list)
        and raw_mvals
        and isinstance(raw_ret, dict)
        and isinstance(raw_arrows, dict)
        and isinstance(raw_bind, dict)
    ):
        raise ValueError(
            "Custom Kleisli audit requires non-empty 'values', 'monad_values', 'return_map', 'arrows', 'bind_table'"
        )
    if len(raw_vals) > MAX_KLEISLI_VALUES or len(raw_mvals) > MAX_KLEISLI_MONAD_VALUES or len(raw_arrows) > MAX_KLEISLI_ARROWS:
        raise ValueError("Custom Kleisli domain exceeds resource cap")

    vals = [_normalize_id(v, "values") for v in raw_vals]
    mvals = [_normalize_id(m, "monad_values") for m in raw_mvals]
    mval_set = set(mvals)
    ret_map = {_normalize_id(k, "return_map key"): _normalize_id(v, "return_map val") for k, v in raw_ret.items()}
    for v in vals:
        if v not in ret_map or ret_map[v] not in mval_set:
            raise ValueError(f"return_map missing or invalid target for value '{v}'")

    arrows: dict[str, dict[str, str]] = {}
    for aname, amap in raw_arrows.items():
        aid = _normalize_id(aname, "arrows key")
        if not isinstance(amap, dict):
            raise ValueError(f"arrows['{aid}'] must be a dict mapping value -> monad_value")
        norm_a = {_normalize_id(k, f"arrows['{aid}'] key"): _normalize_id(v, f"arrows['{aid}'] val") for k, v in amap.items()}
        for v in vals:
            if v not in norm_a or norm_a[v] not in mval_set:
                raise ValueError(f"arrows['{aid}'] missing or invalid target for value '{v}'")
        arrows[aid] = norm_a

    # bind_table maps monad_value -> {arrow_name (or "return"): monad_value}
    # For associativity we also allow composite arrows via bind_table lookup when arrow tables match an arrow name
    # OR explicit bind_fn encoded via monad_value -> {tuple_key: out}.
    # Here we match arrow_by_signature = {tuple(arrow[v] for v in vals): arrow_name} to resolve composite arrow `x -> bind(f(x), g)`.
    bind_tbl: dict[str, dict[str, str]] = {}
    for mk, row in raw_bind.items():
        mid = _normalize_id(mk, "bind_table key")
        if not isinstance(row, dict):
            raise ValueError(f"bind_table['{mid}'] must be a dict")
        bind_tbl[mid] = {_normalize_id(ak, f"bind_table['{mid}'] key"): _normalize_id(ov, f"bind_table['{mid}'] val") for ak, ov in row.items()}

    sig_to_arrow: dict[tuple[str, ...], str] = {
        tuple(amap[v] for v in vals): aid for aid, amap in arrows.items()
    }
    ret_sig = tuple(ret_map[v] for v in vals)
    if "return" not in arrows:
        sig_to_arrow.setdefault(ret_sig, "return")

    left_fail = 0
    left_cex = None
    for v in vals:
        rv = ret_map[v]
        for aid, amap in arrows.items():
            lhs = bind_tbl.get(rv, {}).get(aid)
            rhs = amap[v]
            if lhs != rhs:
                left_fail += 1
                if left_cex is None:
                    left_cex = {"x": v, "f": aid, "lhs": lhs, "rhs": rhs}

    right_fail = 0
    right_cex = None
    ret_key = "return" if any("return" in r for r in bind_tbl.values()) else sig_to_arrow.get(ret_sig, "return")
    for m in mvals:
        lhs = bind_tbl.get(m, {}).get(ret_key)
        if lhs != m:
            right_fail += 1
            if right_cex is None:
                right_cex = {"m": m, "lhs": lhs, "rhs": m}

    assoc_fail = 0
    assoc_checked = 0
    assoc_cex = None
    for m in mvals:
        for fid, fmap_tbl in arrows.items():
            mf = bind_tbl.get(m, {}).get(fid)
            for gid in arrows:
                comp_sig = tuple(bind_tbl.get(fmap_tbl[v], {}).get(gid, "__MISSING__") for v in vals)
                comp_aid = sig_to_arrow.get(comp_sig)
                if comp_aid is None:
                    continue
                assoc_checked += 1
                lhs = bind_tbl.get(mf, {}).get(gid) if mf is not None else None
                rhs = bind_tbl.get(m, {}).get(comp_aid)
                if lhs != rhs:
                    assoc_fail += 1
                    if assoc_cex is None:
                        assoc_cex = {"m": m, "f": fid, "g": gid, "lhs": lhs, "rhs": rhs}

    is_valid = (left_fail == 0) and (right_fail == 0) and (assoc_fail == 0)
    return {
        "kleisli_monad": "custom_finite_table",
        "left_identity_holds": left_fail == 0,
        "left_identity_failures": left_fail,
        "left_identity_counterexample": left_cex,
        "right_identity_holds": right_fail == 0,
        "right_identity_failures": right_fail,
        "right_identity_counterexample": right_cex,
        "associativity_holds": assoc_fail == 0,
        "associativity_checked": assoc_checked,
        "associativity_failures": assoc_fail,
        "associativity_counterexample": assoc_cex,
        "is_valid_monad": is_valid,
    }


def solve_monad_functor_category_audit(params: dict[str, Any]) -> dict[str, Any]:
    """Action 5: Exact finite category, functor, and categorical/Kleisli monad law checker."""
    mode = _as_str(params.get("mode"), "mode", default="auto")
    if mode not in ("auto", "category", "functor", "monad_categorical", "monad_kleisli"):
        raise ValueError(
            f"Unknown mode '{mode}'; expected one of auto/category/functor/monad_categorical/monad_kleisli"
        )

    is_kleisli = (
        mode == "monad_kleisli"
        or (mode == "auto" and ("kleisli_monad" in params or "return_map" in params))
    )
    if is_kleisli:
        if "kleisli_monad" in params and params["kleisli_monad"] is not None:
            mname = _as_str(params["kleisli_monad"], "kleisli_monad")
            raw_dom = params.get("domain", [0, 1, 2, 3])
            if not isinstance(raw_dom, list) or len(raw_dom) < 2 or len(raw_dom) > MAX_KLEISLI_VALUES:
                raise ValueError(f"'domain' must be a list of 2..{MAX_KLEISLI_VALUES} distinct integers")
            dom = [_as_int(x, f"domain[{i}]", min_val=-10_000, max_val=10_000) for i, x in enumerate(raw_dom)]
            if len(set(dom)) != len(dom):
                raise ValueError("'domain' entries must be distinct")
            k_res = _audit_kleisli_builtin_monad(mname, dom)
        else:
            k_res = _audit_kleisli_custom_table(params)
        return {
            "ok": True,
            "action": "monad_functor_category_audit",
            "oracle": "temporal_logic_and_crdt_oracle",
            "version": ORACLE_VERSION,
            "mode": "monad_kleisli",
            "kleisli_monad_audit": k_res,
            "verified": bool(k_res["is_valid_monad"]),
        }

    # Categorical mode: category (+ optional target_category, functor, monad)
    if "category" not in params or params["category"] is None:
        raise ValueError("Missing required 'category' dict (or provide 'kleisli_monad' for Kleisli mode)")

    cat = _parse_finite_category(params["category"], prefix="category.")
    cat_report = _audit_category_laws(cat)

    target_cat_report: dict[str, Any] | None = None
    dst_cat = cat
    if params.get("target_category") is not None:
        dst_cat = _parse_finite_category(params["target_category"], prefix="target_category.")
        target_cat_report = _audit_category_laws(dst_cat)

    functor_report: dict[str, Any] | None = None
    if params.get("functor") is not None:
        functor_report, _, _ = _audit_functor_laws(cat, dst_cat, params["functor"], label="functor")

    monad_report: dict[str, Any] | None = None
    if params.get("monad") is not None:
        mspec = params["monad"]
        if not isinstance(mspec, dict):
            raise ValueError("'monad' must be a dict with 'functor', 'unit', 'multiplication'")
        f_for_m = mspec.get("functor", params.get("functor"))
        if f_for_m is None:
            raise ValueError("'monad' requires 'functor'")
        monad_report = _audit_categorical_monad(cat, f_for_m, mspec.get("unit"), mspec.get("multiplication"))
    elif params.get("unit") is not None or params.get("multiplication") is not None:
        if params.get("functor") is None:
            raise ValueError("Top-level 'unit'/'multiplication' require 'functor'")
        monad_report = _audit_categorical_monad(cat, params["functor"], params.get("unit"), params.get("multiplication"))

    checks = [bool(cat_report["is_valid_category"])]
    if target_cat_report is not None:
        checks.append(bool(target_cat_report["is_valid_category"]))
    if functor_report is not None:
        checks.append(bool(functor_report["is_valid_functor"]))
    if monad_report is not None:
        checks.append(bool(monad_report["is_valid_monad"]))

    eff_mode = (
        "monad_categorical"
        if monad_report is not None
        else ("functor" if functor_report is not None else "category")
    )

    return {
        "ok": True,
        "action": "monad_functor_category_audit",
        "oracle": "temporal_logic_and_crdt_oracle",
        "version": ORACLE_VERSION,
        "mode": eff_mode,
        "category_audit": cat_report,
        "target_category_audit": target_cat_report,
        "functor_audit": functor_report,
        "monad_audit": monad_report,
        "verified": all(checks),
    }


# ===========================================================================
# ACTION 6: Chordal SSA Interference Graph & Optimal Register Allocation
# ===========================================================================
def _find_shortest_induced_hole(n: int, adj: list[set[int]]) -> list[int] | None:
    """Find a certified shortest induced chordless cycle (length >= 4) in a non-chordal graph."""
    best_cycle: list[int] | None = None
    for v in range(n):
        nbrs = sorted(adj[v])
        deg = len(nbrs)
        if deg < 2:
            continue
        nv = adj[v]
        for i in range(deg):
            x = nbrs[i]
            for j in range(i + 1, deg):
                y = nbrs[j]
                if y in adj[x]:
                    continue
                # Shortest path x -> y avoiding {v} and N(v) \ {x, y}
                forbidden = (nv | {v}) - {x, y}
                parent: dict[int, int | None] = {x: None}
                q: deque[int] = deque([x])
                found_path: list[int] | None = None
                while q:
                    u = q.popleft()
                    # Prune if cannot improve best_cycle
                    for w in sorted(adj[u]):
                        if w in forbidden or w in parent:
                            continue
                        if w == y:
                            path = [y]
                            cur: int | None = u
                            while cur is not None:
                                path.append(cur)
                                cur = parent[cur]
                            path.reverse()
                            found_path = path
                            break
                        parent[w] = u
                        q.append(w)
                    if found_path is not None:
                        break
                if found_path is not None and len(found_path) >= 3:
                    cyc = [v] + found_path
                    if best_cycle is None or len(cyc) < len(best_cycle):
                        best_cycle = cyc
                        if len(best_cycle) == 4:
                            return best_cycle
    return best_cycle


def _verify_induced_cycle(cycle: list[int], adj: list[set[int]]) -> bool:
    m = len(cycle)
    if m < 4 or len(set(cycle)) != m:
        return False
    for i in range(m):
        u = cycle[i]
        v_next = cycle[(i + 1) % m]
        if v_next not in adj[u]:
            return False
        for j in range(i + 2, m):
            if i == 0 and j == m - 1:
                continue
            if cycle[j] in adj[u]:
                return False
    return True


def _bron_kerbosch_max_clique(n: int, adj: list[set[int]]) -> list[int]:
    """Exact maximum clique via Bron-Kerbosch with Tomita pivoting (for small non-chordal graphs)."""
    best: list[int] = []

    def _bk(r: list[int], p: set[int], x: set[int]) -> None:
        nonlocal best
        if not p and not x:
            if len(r) > len(best):
                best = sorted(r)
            return
        if len(r) + len(p) <= len(best):
            return
        px = p | x
        pivot = max(px, key=lambda u: len(p & adj[u]))
        for v in sorted(p - adj[pivot]):
            _bk(r + [v], p & adj[v], x & adj[v])
            p = p - {v}
            x = x | {v}

    _bk([], set(range(n)), set())
    return best


def _dsatur_greedy_color(nodes: list[int], adj: list[set[int]]) -> tuple[int, dict[int, int]]:
    """Deterministic DSATUR heuristic coloring on an induced subset of nodes."""
    node_set = set(nodes)
    colors: dict[int, int] = {}
    sat_sets: dict[int, set[int]] = {u: set() for u in nodes}
    uncolored = set(nodes)

    while uncolored:
        v = max(
            uncolored,
            key=lambda u: (len(sat_sets[u]), len(adj[u] & node_set), -u),
        )
        used = sat_sets[v]
        c = 0
        while c in used:
            c += 1
        colors[v] = c
        uncolored.remove(v)
        for nb in adj[v]:
            if nb in uncolored:
                sat_sets[nb].add(c)
    num_c = (max(colors.values()) + 1) if colors else 0
    return num_c, colors


def _exact_dsatur_coloring(
    nodes: list[int],
    adj: list[set[int]],
    max_colors_cap: int | None = None,
) -> tuple[int, dict[int, int]] | None:
    """Exact DSATUR branch-and-bound optimal graph coloring (with symmetry breaking)."""
    if not nodes:
        return 0, {}
    node_set = set(nodes)
    ub_c, ub_coloring = _dsatur_greedy_color(nodes, adj)
    if max_colors_cap is not None and ub_c <= max_colors_cap:
        return ub_c, ub_coloring

    best_k = (max_colors_cap + 1) if max_colors_cap is not None else ub_c
    best_col: dict[int, int] | None = None if max_colors_cap is not None else dict(ub_coloring)

    # Seed lower bound using exact clique on induced subgraph
    sub_idx = {u: i for i, u in enumerate(nodes)}
    sub_adj = [{sub_idx[w] for w in adj[u] if w in node_set} for u in nodes]
    clique = _bron_kerbosch_max_clique(len(nodes), sub_adj)
    lb = len(clique)
    if max_colors_cap is not None and lb > max_colors_cap:
        return None
    if max_colors_cap is None and lb == best_k and best_col is not None:
        return best_k, best_col

    colors: dict[int, int] = {}
    # Pre-color the maximum clique with 0..lb-1 (symmetry breaking)
    for ci, sub_v in enumerate(clique):
        colors[nodes[sub_v]] = ci

    def _bt(max_used: int) -> bool:
        nonlocal best_k, best_col
        if len(colors) == len(nodes):
            k_used = max_used + 1
            if k_used < best_k:
                best_k = k_used
                best_col = dict(colors)
                if max_colors_cap is not None and best_k <= max_colors_cap:
                    return True
            return False

        # Pick uncolored vertex with max saturation degree
        uncolored = [u for u in nodes if u not in colors]
        best_v = uncolored[0]
        best_key = (-1, -1, 0)
        best_used: set[int] = set()
        for u in uncolored:
            used_u = {colors[w] for w in adj[u] if w in colors}
            key = (len(used_u), len(adj[u] & node_set), -u)
            if key > best_key:
                best_key = key
                best_v = u
                best_used = used_u

        limit = min(max_used + 1, best_k - 1)
        for c in range(limit + 1):
            if c in best_used:
                continue
            colors[best_v] = c
            found_cap = _bt(max(max_used, c))
            del colors[best_v]
            if found_cap:
                return True
        return False

    _bt(lb - 1)
    if best_col is None:
        return None
    return best_k, best_col


def _mcs_peo_and_chordal_coloring(
    n: int,
    adj: list[set[int]],
) -> dict[str, Any]:
    """Exact Maximum Cardinality Search (MCS), PEO check, maximal cliques & optimal reverse-PEO coloring."""
    weights = [0] * n
    numbered = [False] * n
    mcs_order: list[int] = []

    for _ in range(n):
        best_v = -1
        best_w = -1
        for v in range(n):
            if not numbered[v] and weights[v] > best_w:
                best_w = weights[v]
                best_v = v
        numbered[best_v] = True
        mcs_order.append(best_v)
        for u in adj[best_v]:
            if not numbered[u]:
                weights[u] += 1

    peo = list(reversed(mcs_order))
    pos = {v: i for i, v in enumerate(peo)}

    is_chordal = True
    peo_failure: dict[str, Any] | None = None
    higher_map: list[list[int]] = [[] for _ in range(n)]

    for i, v in enumerate(peo):
        higher = sorted(u for u in adj[v] if pos[u] > i)
        higher_map[v] = higher
        if is_chordal:
            # Verify higher neighbors form a clique
            for a_idx in range(len(higher)):
                x = higher[a_idx]
                for b_idx in range(a_idx + 1, len(higher)):
                    y = higher[b_idx]
                    if y not in adj[x]:
                        is_chordal = False
                        peo_failure = {
                            "vertex_idx": v,
                            "higher_neighbors_idx": higher,
                            "missing_edge_idx": [x, y],
                        }
                        break
                if not is_chordal:
                    break

    if not is_chordal:
        return {
            "is_chordal": False,
            "mcs_order": mcs_order,
            "peo": peo,
            "peo_failure": peo_failure,
        }

    # Exact optimal greedy coloring in reverse PEO (= mcs_order)
    coloring: dict[int, int] = {}
    for v in mcs_order:
        used = {coloring[u] for u in adj[v] if u in coloring}
        c = 0
        while c in used:
            c += 1
        coloring[v] = c
    chi = (max(coloring.values()) + 1) if coloring else 0

    # Extract ALL maximal cliques of chordal graph from {v} U N^+(v)
    cand_cliques = [frozenset([v] + higher_map[v]) for v in range(n)]
    unique_cands = sorted(set(cand_cliques), key=lambda s: (-len(s), sorted(s)))
    maximal_cliques: list[frozenset[int]] = []
    for clq in unique_cands:
        if not any(clq < existing for existing in maximal_cliques):
            maximal_cliques.append(clq)

    max_clique = sorted(maximal_cliques[0]) if maximal_cliques else []
    omega = len(max_clique)

    return {
        "is_chordal": True,
        "mcs_order": mcs_order,
        "peo": peo,
        "peo_failure": None,
        "coloring": coloring,
        "chi": chi,
        "omega": omega,
        "max_clique": max_clique,
        "maximal_cliques": [sorted(c) for c in maximal_cliques],
    }


def _solve_chordal_exact_min_spill(
    maximal_cliques: list[list[int]],
    k: int,
    costs: list[float],
) -> tuple[list[int], float, str]:
    """Exact branch-and-bound minimum-cost register spill over maximal cliques of a chordal graph.

    Since every induced subgraph of a chordal graph is chordal, G[V \\ S] is k-colorable
    iff |K \\ S| <= k for every maximal clique K, i.e., |K intersect S| >= |K| - k.
    """
    overfull = [set(clq) for clq in maximal_cliques if len(clq) > k]
    if not overfull:
        return [], 0.0, "exact_optimal"

    # Collect only vertices appearing in at least one overfull clique
    active_verts = sorted({v for clq in overfull for v in clq})
    vert_to_cliques: dict[int, list[int]] = {v: [] for v in active_verts}
    deficits = [len(clq) - k for clq in overfull]
    for ci, clq in enumerate(overfull):
        for v in clq:
            vert_to_cliques[v].append(ci)

    # Initial greedy upper bound (highest coverage / cost ratio)
    rem_def_g = list(deficits)
    greedy_spill: list[int] = []
    greedy_set: set[int] = set()
    while any(d > 0 for d in rem_def_g):
        best_v = -1
        best_score = -1.0
        for v in active_verts:
            if v in greedy_set:
                continue
            cov = sum(1 for ci in vert_to_cliques[v] if rem_def_g[ci] > 0)
            if cov == 0:
                continue
            score = cov / max(costs[v], 1e-12)
            if score > best_score:
                best_score = score
                best_v = v
        greedy_set.add(best_v)
        greedy_spill.append(best_v)
        for ci in vert_to_cliques[best_v]:
            if rem_def_g[ci] > 0:
                rem_def_g[ci] -= 1

    best_cost = sum(costs[v] for v in greedy_spill)
    best_spill = sorted(greedy_spill)
    bb_nodes = 0
    capped = False

    # State: decided_kept / decided_spilled tracked via undecided set per clique
    clq_undecided = [set(clq) for clq in overfull]
    cur_def = list(deficits)
    cur_spilled: list[int] = []

    def _lower_bound() -> float:
        # Admissible lower bound: max over unsatisfied cliques of sum of d_i cheapest undecided vertices,
        # boosted by greedy vertex-disjoint unsatisfied clique packing!
        unsat = [ci for ci, d in enumerate(cur_def) if d > 0]
        if not unsat:
            return 0.0
        # Sort by cheapest d_i sum descending for packing
        scored: list[tuple[float, int, list[int]]] = []
        max_single = 0.0
        for ci in unsat:
            d = cur_def[ci]
            u_sorted = sorted(clq_undecided[ci], key=lambda v: costs[v])
            if len(u_sorted) < d:
                return float("inf")
            c_sum = sum(costs[v] for v in u_sorted[:d])
            if c_sum > max_single:
                max_single = c_sum
            scored.append((c_sum, ci, u_sorted))
        scored.sort(key=lambda t: (-t[0], len(clq_undecided[t[1]])))
        used_v: set[int] = set()
        pack_lb = 0.0
        for c_sum, ci, _ in scored:
            if not (clq_undecided[ci] & used_v):
                pack_lb += c_sum
                used_v.update(clq_undecided[ci])
        return max(max_single, pack_lb)

    def _dfs(cur_cost: float) -> None:
        nonlocal best_cost, best_spill, bb_nodes, capped
        if capped:
            return
        bb_nodes += 1
        if bb_nodes > MAX_SPILL_BB_NODES:
            capped = True
            return

        if cur_cost >= best_cost - 1e-12:
            return

        lb = _lower_bound()
        if not math.isfinite(lb) or cur_cost + lb >= best_cost - 1e-12:
            return

        unsat = [ci for ci, d in enumerate(cur_def) if d > 0]
        if not unsat:
            best_cost = cur_cost
            best_spill = sorted(cur_spilled)
            return

        # Choose most constrained unsatisfied clique (minimum slack = |undecided| - deficit)
        target_ci = min(unsat, key=lambda ci: (len(clq_undecided[ci]) - cur_def[ci], -cur_def[ci], ci))
        # Choose best vertex in target_ci by coverage / cost
        cand_v = max(
            clq_undecided[target_ci],
            key=lambda v: (
                sum(1 for cj in vert_to_cliques[v] if cur_def[cj] > 0) / max(costs[v], 1e-12),
                -costs[v],
                -v,
            ),
        )

        # Remove cand_v from undecided sets of all its cliques
        touched = [cj for cj in vert_to_cliques[cand_v] if cand_v in clq_undecided[cj]]
        for cj in touched:
            clq_undecided[cj].remove(cand_v)

        # Branch 1: Spill cand_v
        dec_cliques = [cj for cj in touched if cur_def[cj] > 0]
        for cj in dec_cliques:
            cur_def[cj] -= 1
        cur_spilled.append(cand_v)
        _dfs(cur_cost + costs[cand_v])
        cur_spilled.pop()
        for cj in dec_cliques:
            cur_def[cj] += 1

        # Branch 2: Keep cand_v (only feasible if every touched clique still has >= deficit undecided)
        feasible_keep = all(len(clq_undecided[cj]) >= cur_def[cj] for cj in touched)
        if feasible_keep:
            _dfs(cur_cost)

        for cj in touched:
            clq_undecided[cj].add(cand_v)

    _dfs(0.0)
    status = "exact_optimal" if not capped else "heuristic_upper_bound"
    return best_spill, float(best_cost), status


def _solve_nonchordal_min_spill(
    n: int,
    adj: list[set[int]],
    k: int,
    costs: list[float],
) -> tuple[list[int], float, str]:
    """Minimum register spill for non-chordal interference graphs (exact B&B for small n, greedy fallback)."""
    all_nodes = list(range(n))
    if n <= 20:
        # Exact branch-and-bound over spill subsets, seeded with greedy upper bound
        rem = set(all_nodes)
        greedy_sp: list[int] = []
        while True:
            chk = _exact_dsatur_coloring(sorted(rem), adj, max_colors_cap=k)
            if chk is not None:
                break
            v_drop = max(rem, key=lambda u: (len(adj[u] & rem) / max(costs[u], 1e-12), -u))
            rem.remove(v_drop)
            greedy_sp.append(v_drop)

        best_sp = sorted(greedy_sp)
        best_cost = sum(costs[v] for v in best_sp)
        nodes_sorted = sorted(all_nodes, key=lambda u: (costs[u], -len(adj[u]), u))
        cur_rem = set(all_nodes)
        cur_sp: list[int] = []

        def _bt(idx: int, cur_cost: float) -> None:
            nonlocal best_sp, best_cost
            if cur_cost >= best_cost - 1e-12:
                return
            if _exact_dsatur_coloring(sorted(cur_rem), adj, max_colors_cap=k) is not None:
                best_cost = cur_cost
                best_sp = sorted(cur_sp)
                return
            if idx >= n:
                return
            v = nodes_sorted[idx]
            # Try spilling v
            cur_rem.remove(v)
            cur_sp.append(v)
            _bt(idx + 1, cur_cost + costs[v])
            cur_sp.pop()
            cur_rem.add(v)
            # Try keeping v
            _bt(idx + 1, cur_cost)

        _bt(0, 0.0)
        return best_sp, float(best_cost), "exact_optimal"

    # Greedy fallback for larger non-chordal graphs
    rem = set(all_nodes)
    spilled: list[int] = []
    while True:
        c_used, _ = _dsatur_greedy_color(sorted(rem), adj)
        if c_used <= k:
            break
        v_drop = max(rem, key=lambda u: (len(adj[u] & rem) / max(costs[u], 1e-12), -u))
        rem.remove(v_drop)
        spilled.append(v_drop)
    spilled.sort()
    return spilled, float(sum(costs[v] for v in spilled)), "heuristic_upper_bound"


def solve_chordal_ssa_register_alloc(params: dict[str, Any]) -> dict[str, Any]:
    """Action 6: Exact MCS chordality & PEO verifier, optimal SSA coloring, and min register-spill oracle."""
    raw_nodes = params.get("nodes")
    raw_edges = params.get("edges")
    raw_adj = params.get("adjacency")
    raw_live = params.get("live_ranges")

    if raw_edges is None and raw_adj is None and raw_live is None and raw_nodes is None:
        raise ValueError("Provide at least one of 'edges', 'adjacency', 'live_ranges', or 'nodes'")

    node_set: set[str] = set()
    edge_pairs: list[tuple[str, str]] = []

    if raw_nodes is not None:
        if not isinstance(raw_nodes, list) or len(raw_nodes) == 0:
            raise ValueError("'nodes' must be a non-empty list")
        if len(raw_nodes) > MAX_SSA_NODES:
            raise ValueError(f"'nodes' exceeds cap ({MAX_SSA_NODES})")
        for idx, rn in enumerate(raw_nodes):
            node_set.add(_normalize_id(rn, f"nodes[{idx}]"))

    if raw_live is not None:
        if not isinstance(raw_live, dict) or len(raw_live) == 0:
            raise ValueError("'live_ranges' must be a non-empty dict mapping var -> [start, end]")
        if len(raw_live) > MAX_SSA_NODES:
            raise ValueError(f"'live_ranges' exceeds cap ({MAX_SSA_NODES})")
        half_open = _as_bool(params.get("half_open"), "half_open", default=True)
        intervals: list[tuple[str, float, float]] = []
        for vk, rng_pair in raw_live.items():
            vid = _normalize_id(vk, "live_ranges key")
            if not isinstance(rng_pair, (list, tuple)) or len(rng_pair) != 2:
                raise ValueError(f"live_ranges['{vid}'] must be [start, end]")
            st_v = _as_float(rng_pair[0], f"live_ranges['{vid}'][0]")
            en_v = _as_float(rng_pair[1], f"live_ranges['{vid}'][1]")
            if half_open and not (st_v < en_v):
                raise ValueError(f"Half-open live range '{vid}' requires start < end, got [{st_v}, {en_v}]")
            if (not half_open) and not (st_v <= en_v):
                raise ValueError(f"Closed live range '{vid}' requires start <= end, got [{st_v}, {en_v}]")
            node_set.add(vid)
            intervals.append((vid, st_v, en_v))
        intervals.sort(key=lambda t: (t[1], t[2], t[0]))
        for i in range(len(intervals)):
            v1, s1, e1 = intervals[i]
            for j in range(i + 1, len(intervals)):
                v2, s2, e2 = intervals[j]
                overlaps = (s1 < e2 and s2 < e1) if half_open else (s1 <= e2 and s2 <= e1)
                if overlaps:
                    edge_pairs.append((v1, v2))

    if raw_edges is not None:
        if not isinstance(raw_edges, list):
            raise ValueError("'edges' must be a list of [u, v] pairs")
        if len(raw_edges) > MAX_SSA_EDGES:
            raise ValueError(f"'edges' exceeds cap ({MAX_SSA_EDGES})")
        for idx, e in enumerate(raw_edges):
            if not isinstance(e, (list, tuple)) or len(e) != 2:
                raise ValueError(f"edges[{idx}] must be a [u, v] pair")
            u_id = _normalize_id(e[0], f"edges[{idx}][0]")
            v_id = _normalize_id(e[1], f"edges[{idx}][1]")
            if u_id == v_id:
                raise ValueError(f"Self-loop interference edge ({u_id}, {v_id}) is invalid")
            node_set.add(u_id)
            node_set.add(v_id)
            edge_pairs.append((u_id, v_id))

    if raw_adj is not None:
        if not isinstance(raw_adj, dict):
            raise ValueError("'adjacency' must be a dict mapping node -> list of neighbors")
        for uk, nbrs in raw_adj.items():
            u_id = _normalize_id(uk, "adjacency key")
            node_set.add(u_id)
            if not isinstance(nbrs, list):
                raise ValueError(f"adjacency['{u_id}'] must be a list")
            for vn in nbrs:
                v_id = _normalize_id(vn, f"adjacency['{u_id}']")
                if u_id == v_id:
                    raise ValueError(f"Self-loop interference edge ({u_id}, {v_id}) is invalid")
                node_set.add(v_id)
                edge_pairs.append((u_id, v_id))

    if not node_set:
        raise ValueError("Interference graph must contain at least one variable/node")
    if len(node_set) > MAX_SSA_NODES:
        raise ValueError(f"Total graph nodes ({len(node_set)}) exceeds cap ({MAX_SSA_NODES})")

    nodes = sorted(node_set)
    n = len(nodes)
    node_to_idx = {v: i for i, v in enumerate(nodes)}
    adj: list[set[int]] = [set() for _ in range(n)]
    unique_edges: set[tuple[int, int]] = set()
    for u_s, v_s in edge_pairs:
        u, v = node_to_idx[u_s], node_to_idx[v_s]
        if u > v:
            u, v = v, u
        if (u, v) not in unique_edges:
            if len(unique_edges) >= MAX_SSA_EDGES:
                raise ValueError(f"Unique interference edges exceed cap ({MAX_SSA_EDGES})")
            unique_edges.add((u, v))
            adj[u].add(v)
            adj[v].add(u)

    # Parse optional spill costs
    costs = [1.0] * n
    raw_costs = params.get("spill_costs")
    if raw_costs is not None:
        if not isinstance(raw_costs, dict):
            raise ValueError("'spill_costs' must be a dict mapping variable -> positive float")
        for vk, cv in raw_costs.items():
            vid = _normalize_id(vk, "spill_costs key")
            if vid not in node_to_idx:
                raise ValueError(f"spill_costs references unknown variable '{vid}'")
            cval = _as_float(cv, f"spill_costs['{vid}']")
            if cval <= 0.0:
                raise ValueError(f"spill_costs['{vid}'] must be strictly > 0, got {cval}")
            costs[node_to_idx[vid]] = cval

    # Optional register budget k
    raw_k = params.get("num_registers") if "num_registers" in params else params.get("k")
    k_reg: int | None = (
        _as_int(raw_k, "num_registers", min_val=1, max_val=MAX_SSA_NODES)
        if raw_k is not None
        else None
    )

    # 1. Run exact MCS & PEO verification
    mcs_res = _mcs_peo_and_chordal_coloring(n, adj)
    is_chordal: bool = mcs_res["is_chordal"]
    mcs_order_names = [nodes[i] for i in mcs_res["mcs_order"]]
    peo_names = [nodes[i] for i in mcs_res["peo"]]

    peo_failure_named: dict[str, Any] | None = None
    hole_named: list[str] | None = None
    hole_verified = False

    if is_chordal:
        coloring_idx: dict[int, int] = mcs_res["coloring"]
        chi = int(mcs_res["chi"])
        omega = int(mcs_res["omega"])
        max_clique_idx: list[int] = mcs_res["max_clique"]
        maximal_cliques_idx: list[list[int]] = mcs_res["maximal_cliques"]
        chi_exact = True
        omega_exact = True
    else:
        pf = mcs_res["peo_failure"]
        peo_failure_named = {
            "vertex": nodes[pf["vertex_idx"]],
            "higher_neighbors": [nodes[i] for i in pf["higher_neighbors_idx"]],
            "missing_edge": [nodes[pf["missing_edge_idx"][0]], nodes[pf["missing_edge_idx"][1]]],
        }
        hole_idx = _find_shortest_induced_hole(n, adj)
        if hole_idx is not None:
            hole_verified = _verify_induced_cycle(hole_idx, adj)
            hole_named = [nodes[i] for i in hole_idx]

        maximal_cliques_idx = []
        if n <= MAX_EXACT_NONCHORDAL_NODES:
            max_clique_idx = _bron_kerbosch_max_clique(n, adj)
            omega = len(max_clique_idx)
            omega_exact = True
            exact_col = _exact_dsatur_coloring(list(range(n)), adj)
            assert exact_col is not None
            chi, coloring_idx = exact_col
            chi_exact = True
        else:
            chi, coloring_idx = _dsatur_greedy_color(list(range(n)), adj)
            chi_exact = False
            # Greedy clique lower bound
            best_c: list[int] = []
            for v in range(n):
                clq = [v]
                for u in sorted(adj[v], key=lambda x: -len(adj[x])):
                    if all(u in adj[w] for w in clq):
                        clq.append(u)
                if len(clq) > len(best_c):
                    best_c = sorted(clq)
            max_clique_idx = best_c
            omega = len(max_clique_idx)
            omega_exact = False

    # Independent verification of coloring validity & max clique validity
    coloring_valid = all(coloring_idx[u] != coloring_idx[v] for u, v in unique_edges)
    clique_valid = all(
        max_clique_idx[b] in adj[max_clique_idx[a]]
        for a in range(len(max_clique_idx))
        for b in range(a + 1, len(max_clique_idx))
    )
    chi_equals_omega = (chi == omega)

    # 2. Minimum Register-Spill Calculation when k is given
    spill_report: dict[str, Any] | None = None
    if k_reg is not None:
        if k_reg >= chi:
            spill_report = {
                "num_registers": k_reg,
                "spill_required": False,
                "min_spills": 0,
                "min_spill_cost": 0.0,
                "spilled_variables": [],
                "kept_variables": nodes,
                "spill_optimality": "exact_optimal" if chi_exact else "sufficient_for_coloring",
                "post_spill_num_colors": chi,
                "post_spill_register_assignment": {nodes[i]: int(coloring_idx[i]) for i in range(n)},
                "post_spill_coloring_valid": coloring_valid and (chi <= k_reg),
            }
        else:
            if is_chordal:
                spilled_idx, sp_cost, sp_status = _solve_chordal_exact_min_spill(
                    maximal_cliques_idx, k_reg, costs
                )
            else:
                spilled_idx, sp_cost, sp_status = _solve_nonchordal_min_spill(
                    n, adj, k_reg, costs
                )
            spilled_set = set(spilled_idx)
            kept_idx = [i for i in range(n) if i not in spilled_set]

            # Build induced subgraph on kept_idx and independently verify exact <= k coloring!
            if not kept_idx:
                post_colors_named: dict[str, int] = {}
                post_num_c = 0
                post_valid = True
            elif is_chordal:
                # Induced subgraph of chordal graph is chordal -> exact MCS/PEO optimal coloring!
                remap = {old: new for new, old in enumerate(kept_idx)}
                sub_adj = [{remap[w] for w in adj[old] if w in remap} for old in kept_idx]
                sub_mcs = _mcs_peo_and_chordal_coloring(len(kept_idx), sub_adj)
                if not sub_mcs["is_chordal"]:
                    raise RuntimeError("Induced subgraph of chordal graph unexpectedly non-chordal")
                post_num_c = int(sub_mcs["chi"])
                post_colors_named = {
                    nodes[kept_idx[new_i]]: int(sub_mcs["coloring"][new_i])
                    for new_i in range(len(kept_idx))
                }
                post_valid = (post_num_c <= k_reg) and all(
                    post_colors_named[nodes[u]] != post_colors_named[nodes[v]]
                    for u, v in unique_edges
                    if u not in spilled_set and v not in spilled_set
                )
            else:
                if len(kept_idx) <= MAX_EXACT_NONCHORDAL_NODES:
                    sub_col = _exact_dsatur_coloring(kept_idx, adj, max_colors_cap=k_reg)
                    assert sub_col is not None
                    post_num_c, raw_pc = sub_col
                else:
                    post_num_c, raw_pc = _dsatur_greedy_color(kept_idx, adj)
                post_colors_named = {nodes[i]: int(raw_pc[i]) for i in kept_idx}
                post_valid = (post_num_c <= k_reg) and all(
                    post_colors_named[nodes[u]] != post_colors_named[nodes[v]]
                    for u, v in unique_edges
                    if u not in spilled_set and v not in spilled_set
                )

            spill_report = {
                "num_registers": k_reg,
                "spill_required": True,
                "min_spills": len(spilled_idx),
                "min_spill_cost": float(sp_cost),
                "spilled_variables": [nodes[i] for i in spilled_idx],
                "kept_variables": [nodes[i] for i in kept_idx],
                "spill_optimality": sp_status,
                "post_spill_num_colors": int(post_num_c),
                "post_spill_register_assignment": post_colors_named,
                "post_spill_coloring_valid": bool(post_valid),
            }

    verified = (
        coloring_valid
        and clique_valid
        and (not is_chordal or chi_equals_omega)
        and (is_chordal or hole_verified)
        and (spill_report is None or bool(spill_report["post_spill_coloring_valid"]))
    )

    return {
        "ok": True,
        "action": "chordal_ssa_register_alloc",
        "oracle": "temporal_logic_and_crdt_oracle",
        "version": ORACLE_VERSION,
        "node_count": n,
        "edge_count": len(unique_edges),
        "is_chordal": is_chordal,
        "peo_valid": is_chordal,
        "mcs_order": mcs_order_names,
        "perfect_elimination_ordering": peo_names if is_chordal else None,
        "peo_candidate": peo_names,
        "peo_failure_witness": peo_failure_named,
        "induced_chordless_cycle": hole_named,
        "induced_chordless_cycle_verified": hole_verified if not is_chordal else None,
        "chromatic_number_chi": chi,
        "chromatic_number_exact": chi_exact,
        "clique_number_omega": omega,
        "clique_number_exact": omega_exact,
        "chi_equals_omega": chi_equals_omega,
        "max_clique": [nodes[i] for i in max_clique_idx],
        "maximal_cliques": [[nodes[i] for i in c] for c in maximal_cliques_idx] if is_chordal else None,
        "register_assignment": {nodes[i]: int(coloring_idx[i]) for i in range(n)},
        "coloring_valid": coloring_valid,
        "clique_valid": clique_valid,
        "spill_analysis": spill_report,
        "verified": bool(verified),
    }


# ===========================================================================
# Unified Fail-Closed Dispatchers
# ===========================================================================
_ACTION_HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "ctl_kripke_model_check": solve_ctl_kripke_model_check,
    "petri_net_reachability_audit": solve_petri_net_reachability_audit,
    "tla_refinement_and_invariant": solve_tla_refinement_and_invariant,
    "crdt_semilattice_law_audit": solve_crdt_semilattice_law_audit,
    "monad_functor_category_audit": solve_monad_functor_category_audit,
    "chordal_ssa_register_alloc": solve_chordal_ssa_register_alloc,
}


def tool_temporal_logic_and_crdt_oracle(
    action: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Two-argument deterministic formal-methods & CRDT oracle entry point."""
    try:
        if not isinstance(action, str) or not action.strip():
            return _fail("Missing or invalid required string argument 'action'")
        if len(action) > MAX_STRING_LEN:
            return _fail(f"Argument 'action' exceeds maximum length ({MAX_STRING_LEN})")
        act = action.strip()
        if params is None:
            p: dict[str, Any] = {}
        elif isinstance(params, dict):
            p = params
        else:
            return _fail(f"Argument 'params' must be a dict, got {type(params).__name__}")

        handler = _ACTION_HANDLERS.get(act)
        if handler is None:
            return _fail(
                f"Unknown temporal_logic_and_crdt_oracle action '{act}'; expected one of: "
                + ", ".join(VALID_ACTIONS)
            )
        return _finalize_result(handler(p))
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def dispatch_temporal_logic_and_crdt_oracle(arguments: dict[str, Any] | str) -> dict[str, Any]:
    """Canonical OpenAI tool-call dispatcher supporting nested `params`, flat dicts, `action`/`mode`, or JSON strings."""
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

        raw_action = payload.get("action") if "action" in payload else payload.get("mode")
        if not isinstance(raw_action, str) or not raw_action.strip():
            return _fail("Missing or invalid required string argument 'action' (or 'mode')")
        if len(raw_action) > MAX_STRING_LEN:
            return _fail(f"Argument 'action' exceeds maximum length ({MAX_STRING_LEN})")
        act = raw_action.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}")
            merged = {k: v for k, v in payload.items() if k not in ("action", "mode", "params")}
            merged.update(raw_params)
            params = merged
        else:
            params = {k: v for k, v in payload.items() if k not in ("action", "mode")}

        return tool_temporal_logic_and_crdt_oracle(act, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Standard discovery / registry aliases
execute_tool = dispatch_temporal_logic_and_crdt_oracle
run_temporal_logic_and_crdt_oracle = dispatch_temporal_logic_and_crdt_oracle
run_tool = dispatch_temporal_logic_and_crdt_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification across all 6 formal methods & CRDT actions."""
    # 1. CTL Model Checking: Exact 9-state Peterson 2-process mutual exclusion Kripke model
    ctl_res = tool_temporal_logic_and_crdt_oracle(
        "ctl_kripke_model_check",
        {
            "states": [
                "idle",
                "try0",
                "try1",
                "both_t0",
                "both_t1",
                "crit0",
                "crit1",
                "crit0_try1",
                "crit1_try0",
            ],
            "initial": ["idle"],
            "transitions": {
                "idle": ["try0", "try1"],
                "try0": ["crit0", "both_t0"],
                "try1": ["crit1", "both_t1"],
                "both_t0": ["crit0_try1"],
                "both_t1": ["crit1_try0"],
                "crit0": ["idle", "crit0_try1"],
                "crit1": ["idle", "crit1_try0"],
                "crit0_try1": ["try1"],
                "crit1_try0": ["try0"],
            },
            "labels": {
                "idle": ["safe"],
                "try0": ["try0", "safe"],
                "try1": ["try1", "safe"],
                "both_t0": ["try0", "try1", "safe"],
                "both_t1": ["try0", "try1", "safe"],
                "crit0": ["crit0", "safe"],
                "crit1": ["crit1", "safe"],
                "crit0_try1": ["crit0", "try1", "safe"],
                "crit1_try0": ["crit1", "try0", "safe"],
            },
            "formulas": [
                "AG !(crit0 & crit1)",
                "AG (try0 -> AF crit0)",
                "AG (try1 -> AF crit1)",
                "EF crit1",
                "E[!crit1 U crit0]",
            ],
        },
    )

    # 2. Petri Net Reachability: 3 Dining Philosophers (discovers exact deadlock + P/T-invariants!)
    pn_places: list[str] = []
    pn_trans: list[dict[str, Any]] = []
    pn_m0: dict[str, int] = {}
    for i in range(3):
        j = (i + 1) % 3
        pn_places.extend([f"think_{i}", f"has_left_{i}", f"eat_{i}", f"fork_{i}"])
        pn_m0[f"think_{i}"] = 1
        pn_m0[f"fork_{i}"] = 1
        pn_trans.append({"name": f"pick_left_{i}", "pre": {f"think_{i}": 1, f"fork_{i}": 1}, "post": {f"has_left_{i}": 1}})
        pn_trans.append({"name": f"pick_right_{i}", "pre": {f"has_left_{i}": 1, f"fork_{j}": 1}, "post": {f"eat_{i}": 1}})
        pn_trans.append({"name": f"put_down_{i}", "pre": {f"eat_{i}": 1}, "post": {f"think_{i}": 1, f"fork_{i}": 1, f"fork_{j}": 1}})

    pn_res = tool_temporal_logic_and_crdt_oracle(
        "petri_net_reachability_audit",
        {
            "places": pn_places,
            "transitions": pn_trans,
            "initial_marking": pn_m0,
            "mutex_groups": [["eat_0", "eat_1"], ["eat_1", "eat_2"], ["eat_2", "eat_0"]],
            "k_bound": 1,
        },
    )

    # 3. TLA+ Safety + Inductive Invariant + Stuttering Refinement (2-step buffered queue -> 1-step abstract)
    tla_res = tool_temporal_logic_and_crdt_oracle(
        "tla_refinement_and_invariant",
        {
            "low_machine": {
                "states": ["empty", "prep_put", "full", "prep_get", "unreachable_bad"],
                "initial": ["empty"],
                "transitions": {
                    "empty": ["prep_put"],
                    "prep_put": ["full"],
                    "full": ["prep_get"],
                    "prep_get": ["empty"],
                    "unreachable_bad": ["unreachable_bad"],
                },
            },
            "high_machine": {
                "states": ["H_empty", "H_full"],
                "initial": ["H_empty"],
                "transitions": {"H_empty": ["H_full"], "H_full": ["H_empty"]},
            },
            "refinement_map": {
                "empty": "H_empty",
                "prep_put": "H_empty",
                "full": "H_full",
                "prep_get": "H_full",
                "unreachable_bad": "H_empty",
            },
            "invariant_states": ["empty", "prep_put", "full", "prep_get"],
            "allow_stuttering": True,
        },
    )

    # 4. CRDT Semilattice & SEC Convergence (OR-Set canonical vs broken_remove_only_if_present)
    crdt_ok = tool_temporal_logic_and_crdt_oracle(
        "crdt_semilattice_law_audit",
        {"crdt_type": "or_set", "merge_variant": "canonical", "num_replicas": 5, "num_trials": 6, "seed": 42},
    )
    crdt_bad = tool_temporal_logic_and_crdt_oracle(
        "crdt_semilattice_law_audit",
        {"crdt_type": "2p_set", "merge_variant": "broken_remove_only_if_present", "run_sec_simulation": False},
    )

    # 5. Category / Functor / Monad Audit (Kleisli Maybe valid + buggy Writer caught)
    monad_ok = tool_temporal_logic_and_crdt_oracle(
        "monad_functor_category_audit",
        {"kleisli_monad": "maybe", "domain": [0, 1, 2, 3]},
    )
    monad_bad = tool_temporal_logic_and_crdt_oracle(
        "monad_functor_category_audit",
        {"kleisli_monad": "buggy_writer_sub_log", "domain": [0, 1, 2]},
    )

    # 6. Chordal SSA Register Allocation (two K4 cliques sharing {b, c} with k=3 -> exact 1 spill!)
    ssa_res = tool_temporal_logic_and_crdt_oracle(
        "chordal_ssa_register_alloc",
        {
            "edges": [
                ["a", "b"], ["a", "c"], ["a", "d"], ["b", "c"], ["b", "d"], ["c", "d"],
                ["b", "e"], ["b", "f"], ["c", "e"], ["c", "f"], ["e", "f"],
            ],
            "num_registers": 3,
        },
    )

    checks = {
        "ctl_mutex_and_liveness_verified": bool(ctl_res.get("ok") and ctl_res.get("all_formulas_hold") and ctl_res.get("verified")),
        "petri_net_dining_philosophers_deadlock_and_invariants": bool(
            pn_res.get("ok")
            and pn_res.get("exploration_complete")
            and (not pn_res.get("deadlock_free"))
            and pn_res.get("deadlock_count") == 1
            and pn_res.get("is_1_safe")
            and pn_res.get("mutex_safe")
            and pn_res.get("structurally_bounded_by_p_invariants")
        ),
        "tla_inductive_invariant_and_stuttering_refinement": bool(
            tla_res.get("ok")
            and tla_res.get("safety_invariant_holds")
            and tla_res.get("inductive_invariant_holds")
            and tla_res.get("refinement_holds")
            and tla_res.get("refinement_audit", {}).get("stutter_step_count") == 2
        ),
        "crdt_or_set_semilattice_and_100pct_sec": bool(
            crdt_ok.get("ok")
            and crdt_ok.get("verified")
            and crdt_ok.get("sec_simulation", {}).get("sec_100pct_converged")
        ),
        "crdt_broken_2p_set_associativity_caught": bool(
            crdt_bad.get("ok")
            and (not crdt_bad.get("semilattice_axioms", {}).get("associativity_holds"))
        ),
        "monad_maybe_verified_and_buggy_writer_caught": bool(
            monad_ok.get("ok")
            and monad_ok.get("verified")
            and monad_bad.get("ok")
            and (not monad_bad.get("verified"))
            and (not monad_bad.get("kleisli_monad_audit", {}).get("associativity_holds"))
        ),
        "chordal_ssa_chi_eq_omega_and_exact_min_spill": bool(
            ssa_res.get("ok")
            and ssa_res.get("verified")
            and ssa_res.get("is_chordal")
            and ssa_res.get("chi_equals_omega")
            and ssa_res.get("chromatic_number_chi") == 4
            and ssa_res.get("spill_analysis", {}).get("min_spills") == 1
            and ssa_res.get("spill_analysis", {}).get("post_spill_coloring_valid")
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "temporal_logic_and_crdt_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "ctl_formulas_passed": sum(1 for r in ctl_res.get("results", []) if r.get("initial_verdict")),
                "petri_net_markings": pn_res.get("reachable_marking_count"),
                "petri_net_deadlocks": pn_res.get("deadlock_count"),
                "petri_net_p_semiflows": len(pn_res.get("p_invariants", {}).get("minimal_semiflows", [])),
                "tla_stutter_steps": tla_res.get("refinement_audit", {}).get("stutter_step_count"),
                "crdt_sec_rate": crdt_ok.get("sec_simulation", {}).get("convergence_rate"),
                "ssa_chi": ssa_res.get("chromatic_number_chi"),
                "ssa_min_spills_k3": ssa_res.get("spill_analysis", {}).get("min_spills"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="temporal_logic_and_crdt_oracle",
        description=(
            "Wave 22B Tool #73: Deterministic Temporal Logic Model Checking, Formal Methods & "
            "Distributed CRDT Verification Oracle"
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
                f"[Wave 22B Tool #73 Temporal Logic & CRDT Oracle DEMO] "
                f"CTL_passed={s['ctl_formulas_passed']}/5 | "
                f"Petri_markings={s['petri_net_markings']}/deadlocks={s['petri_net_deadlocks']}/P_sf={s['petri_net_p_semiflows']} | "
                f"TLA_stutters={s['tla_stutter_steps']} | "
                f"CRDT_SEC={s['crdt_sec_rate']:.2f} | "
                f"SSA_chi={s['ssa_chi']}/min_spills={s['ssa_min_spills_k3']} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = dispatch_temporal_logic_and_crdt_oracle({"action": args.action, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
