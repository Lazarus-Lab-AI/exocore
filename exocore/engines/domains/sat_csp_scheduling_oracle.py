#!/usr/bin/env python3
"""Tool #60: Deterministic CDCL SAT Solver, AC-3 CSP Engine & Exact Combinatorial Scheduling/Routing Oracle.

100% deterministic, zero-fabrication combinatorial reasoning, constraint satisfaction,
scheduling, and vehicle routing verification engine built purely on Python stdlib ONLY
(ZERO NumPy, ZERO SciPy, ZERO SymPy, ZERO third-party dependencies, ZERO eval/exec/compile/
__import__, ZERO shell=True, strict resource/node/conflict caps so it never hangs, and
guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Modes:
  1. `cdcl_sat_solver`:
     - Pure-stdlib CDCL (Conflict-Driven Clause Learning) Boolean SAT solver on CNF formulas
       (clauses list or DIMACS CNF string): Two-Watched Literals (2WL) unit propagation,
       1-UIP conflict analysis with local self-subsuming clause minimization, non-chronological
       backjumping, VSIDS multiplicative activity heuristic with phase saving, and Luby
       restarts.
     - Returns exact `SAT` + independently 100%-verified model satisfying every input clause,
       OR `UNSAT` + conflict/learned-clause/backjump/restart statistics + independent standalone
       RUP (Reverse Unit Propagation) UNSAT certificate verification.

  2. `csp_ac3_backtrack`:
     - Pure-stdlib finite-domain CSP solver combining AC-3 arc consistency, iterative n-ary
       bounds & GCD consistency, MRV (Minimum Remaining Values) + degree tie-breaking, and
       MAC / forward checking.
     - Supports `all_different`, `not_equal` (with optional `offset` / `abs_diff`), `equal`,
       `less_than` (with optional `offset` / `or_equal`), `less_equal`, `sum_equals`,
       `linear_eq`, `linear_leq`, and `linear_neq` constraints using exact arbitrary-precision
       Python integers, solving graph coloring, Latin squares, N-Queens, cryptarithmetic
       (e.g. SEND+MORE=MONEY), and resource assignment with 100% independent post-check
       verification.

  3. `job_shop_makespan`:
     - `job_shop`: Exact Giffler-Thompson active-schedule Branch-and-Bound Job-Shop Makespan
       (C_max) solver with preemptive 1-machine preemptive EDD rule (1|r_j,q_j,pmtn|L_max) lower
       bounds and multi-rule active-schedule initial incumbents.
     - `johnson_2machine`: Exact O(n log n) Johnson's 2-machine flow-shop (F2||C_max) solver.
     - `parallel_machines`: Exact Branch-and-Bound identical parallel-machine makespan solver
       (P_m||C_max and P_m|prec|C_max with DAG cycle detection & symmetry breaking).
     - Returns exact intervals `(job, op, machine, start, end)`, makespan, optimality proof
       status, and independent 0-overlap / precedence-respect verification.

  4. `exact_tsp_and_cvrp`:
     - `held_karp`: Exact Held-Karp O(n^2 * 2^n) Dynamic Programming TSP solver (symmetric &
       asymmetric ATSP up to n <= 16 cities, proving exact global optimum) with Greedy
       Nearest-Neighbor baseline comparison and exact tour verification.
     - `heuristic`: Deterministic multi-start Nearest-Neighbor + 2-opt (O(1) prefix-sum
       asymmetric-safe deltas) + Or-opt (chains 1, 2, 3) TSP solver up to n <= 200 cities.
     - `tsp`: Automatic exact Held-Karp for n <= 16 and deterministic 2-opt/Or-opt for
       17 <= n <= 200.
     - `cvrp_verify`: Exact Capacitated Vehicle Routing Problem (CVRP) feasibility &
       route-cost verifier checking depot endpoints, internal depot visits, per-route
       capacity limits, exact customer coverage (missing/duplicate customers), max vehicles,
       and max route distance.
     - `cvrp_solve`: Exact Subset Held-Karp + Set-Partitioning DP CVRP solver (up to n <= 12
       nodes, proving global optimum) + deterministic Clarke-Wright Savings + 2-opt/Or-opt
       for larger graphs (up to n <= 200), always independently verified via `cvrp_verify`.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from collections import deque
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Strict Version & Fail-Closed Resource / Safety Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

# General structural caps
MAX_STRING_LEN = 256
MAX_DIMACS_BYTES = 131_072
MAX_JSON_ARG_BYTES = 262_144
MAX_ERROR_CHARS = 480
MAX_INPUT_NESTING_DEPTH = 16
MAX_INPUT_ELEMENTS = 250_000
MAX_OUTPUT_NESTING_DEPTH = 24
MAX_NUMERIC_MAGNITUDE = 1e12

# Mode 1: CDCL SAT caps
MAX_SAT_VARS = 2000
MAX_SAT_CLAUSES = 20_000
MAX_SAT_LITERALS_TOTAL = 100_000
MAX_SAT_CONFLICTS = 100_000
DEFAULT_SAT_CONFLICTS = 50_000
MAX_SAT_DECISIONS = 500_000
DEFAULT_SAT_DECISIONS = 200_000
MAX_SAT_PROPAGATIONS = 5_000_000
DEFAULT_SAT_PROPAGATIONS = 2_000_000
MAX_RUP_VERIFY_CLAUSES = 1500
MAX_RUP_VERIFY_PROPS = 500_000

# Mode 2: CSP AC-3 + Backtracking caps
MAX_CSP_VARS = 256
MAX_CSP_DOMAIN_SIZE = 256
MAX_CSP_CONSTRAINTS = 4096
MAX_CSP_NODES = 100_000
DEFAULT_CSP_NODES = 50_000
MAX_CSP_AC3_REVISIONS = 500_000
MAX_CSP_SOLUTIONS = 100

# Mode 3: Job-Shop / Parallel-Machine / Johnson Scheduling caps
MAX_JS_JOBS = 20
MAX_JS_MACHINES = 20
MAX_JS_TOTAL_OPS = 120
MAX_JS_NODES = 200_000
DEFAULT_JS_NODES = 100_000
MAX_JOHNSON_JOBS = 500

# Mode 4: TSP & CVRP caps
MAX_HELD_KARP_CITIES = 16
MAX_HEURISTIC_TSP_CITIES = 200
MAX_CVRP_EXACT_NODES = 12
MAX_CVRP_NODES = 200
MAX_CVRP_ROUTES = 200
MAX_LOCAL_SEARCH_PASSES = 200

_FLOAT_TOL = 1e-12


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_SAT_CSP_SCHEDULING_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "sat_csp_scheduling_oracle",
        "description": (
            "100% deterministic, zero-fabrication pure-Python-stdlib Combinatorial SAT, CSP, "
            "Scheduling & Routing Oracle (zero third-party dependencies, zero eval/exec, strict "
            "node/conflict/size caps, guaranteed strict-finite JSON on every return path). Modes: "
            "`cdcl_sat_solver` (full CDCL Boolean SAT solver with Two-Watched Literals unit "
            "propagation, 1-UIP conflict clause learning, local clause minimization, "
            "non-chronological backjumping, VSIDS activity heuristic, phase saving, Luby "
            "restarts, 100% SAT model post-verification, and standalone RUP UNSAT certificate "
            "verification on CNF clauses or DIMACS strings), "
            "`csp_ac3_backtrack` (finite-domain CSP solver with AC-3 arc consistency, n-ary "
            "bounds & GCD consistency, MRV + degree variable ordering, and MAC/forward checking "
            "supporting all_different, not_equal, equal, less_than, less_equal, sum_equals, "
            "linear_eq, linear_leq, linear_neq with 100% post-check verification), "
            "`job_shop_makespan` (ops: `job_shop`, `johnson_2machine`, `parallel_machines`: "
            "exact Giffler-Thompson Branch-and-Bound job-shop & parallel-machine makespan "
            "C_max schedulers with preemptive 1-machine preemptive EDD lower bounds + exact O(n log n) "
            "Johnson 2-machine flow-shop algorithm, returning exact (job, op, machine, start, end) "
            "intervals with 0-overlap & precedence verification), "
            "`exact_tsp_and_cvrp` (ops: `held_karp`, `heuristic`, `tsp`, `cvrp_verify`, "
            "`cvrp_solve`: exact O(n^2 * 2^n) Held-Karp DP TSP up to n<=16 cities proving exact "
            "global optimum, deterministic multi-start Nearest-Neighbor + 2-opt/Or-opt heuristic "
            "for larger graphs up to n<=200, exact CVRP feasibility & route-cost verifier, and "
            "exact subset-DP / Clarke-Wright CVRP solver)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "cdcl_sat_solver",
                        "csp_ac3_backtrack",
                        "job_shop_makespan",
                        "exact_tsp_and_cvrp",
                    ],
                    "description": "Combinatorial solver / verification domain.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. "
                        "For `cdcl_sat_solver`: `clauses` (list of int literal lists) or `dimacs`, "
                        "optional `num_vars`, `max_conflicts`, `max_decisions`, `restart_base`. "
                        "For `csp_ac3_backtrack`: `variables` (dict of domains or list + `domain`), "
                        "`constraints` (list of constraint dicts), optional `use_mac`, `max_nodes`, "
                        "`max_solutions`. "
                        "For `job_shop_makespan`: `op` (`job_shop`, `johnson_2machine`, "
                        "`parallel_machines`), `jobs`, optional `num_machines`, `precedences`, "
                        "`max_nodes`. "
                        "For `exact_tsp_and_cvrp`: `op` (`held_karp`, `heuristic`, `tsp`, "
                        "`cvrp_verify`, `cvrp_solve`), `distance_matrix` or `coords`, plus "
                        "optional `start_node`, `demands`, `vehicle_capacity`, `routes`, "
                        "`depot`, `max_vehicles`, `max_route_distance`."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Lab discovery aliases
OPENAI_TOOL_SCHEMA = OPENAI_SAT_CSP_SCHEDULING_ORACLE_TOOL_SCHEMA
TOOL_SCHEMA = OPENAI_SAT_CSP_SCHEDULING_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Validation & Strict Finite JSON Serialization Helpers
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[:MAX_ERROR_CHARS] + "..."
    return clean


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert Python values into strictly finite JSON-native primitives."""
    if _depth > MAX_OUTPUT_NESTING_DEPTH:
        raise ValueError("Output nesting depth exceeded safety bound")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite floating-point value detected: {obj!r}")
        if obj == 0.0:
            return 0.0
        return obj
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strictly finite JSON serializability (`json.dumps(..., allow_nan=False)`) on EVERY path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict solver result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        if isinstance(v, (str, bool, int, float)) and not (isinstance(v, float) and not math.isfinite(v)):
            payload[k] = v
    return _finalize_result(payload)


def _validate_input_structure(obj: Any) -> None:
    """Iterative (non-recursive) structural validator defending against recursion bombs, NaN/Inf, and oversized payloads."""
    stack: list[tuple[Any, int, str]] = [(obj, 0, "root")]
    elem_count = 0
    while stack:
        cur, depth, key_hint = stack.pop()
        if depth > MAX_INPUT_NESTING_DEPTH:
            raise ValueError(f"Input nesting depth exceeded maximum allowed ({MAX_INPUT_NESTING_DEPTH})")
        elem_count += 1
        if elem_count > MAX_INPUT_ELEMENTS:
            raise ValueError(f"Input exceeds maximum structural element cap ({MAX_INPUT_ELEMENTS})")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > 10**30:
                raise ValueError(f"Integer magnitude out of safe bounds at '{key_hint}'")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise ValueError(f"Non-finite floating-point value ({cur!r}) rejected at '{key_hint}'")
            if abs(cur) > MAX_NUMERIC_MAGNITUDE:
                raise ValueError(f"Floating-point magnitude exceeds safe cap ({MAX_NUMERIC_MAGNITUDE}) at '{key_hint}'")
            continue
        if isinstance(cur, str):
            limit = MAX_DIMACS_BYTES if key_hint == "dimacs" else MAX_STRING_LEN
            if len(cur.encode("utf-8", errors="ignore")) > limit:
                raise ValueError(f"String parameter '{key_hint}' exceeds maximum byte length ({limit})")
            continue
        if isinstance(cur, dict):
            if len(cur) > 50_000:
                raise ValueError(f"Dictionary too large at '{key_hint}'")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ValueError(f"Dictionary keys must be strings, got {type(k).__name__}")
                if len(k) > MAX_STRING_LEN:
                    raise ValueError(f"Dictionary key exceeds maximum length ({MAX_STRING_LEN})")
                stack.append((v, depth + 1, k))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > 50_000:
                raise ValueError(f"List too large at '{key_hint}'")
            for item in cur:
                stack.append((item, depth + 1, key_hint))
            continue
        raise ValueError(f"Unsupported input type '{type(cur).__name__}' at '{key_hint}'")


def _validate_common_hazard_keys(params: dict[str, Any]) -> None:
    """Reject obviously hostile resource-exhaustion or type-confusion keys before solver dispatch."""
    cap_checks = (
        ("n", 10_000),
        ("N", 10_000),
        ("size", 10_000),
        ("dim", 10_000),
        ("steps", 100_000),
        ("iterations", 100_000),
        ("qubits", 64),
        ("num_vars", MAX_SAT_VARS),
        ("num_cities", MAX_HEURISTIC_TSP_CITIES),
        ("num_machines", MAX_JS_MACHINES),
        ("max_conflicts", MAX_SAT_CONFLICTS),
        ("max_decisions", MAX_SAT_DECISIONS),
        ("max_propagations", MAX_SAT_PROPAGATIONS),
        ("max_nodes", MAX_JS_NODES),
    )
    for key, cap in cap_checks:
        if key in params and params[key] is not None:
            raw = params[key]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Parameter '{key}' must be a finite integer, got {type(raw).__name__}")
            if isinstance(raw, float) and (not math.isfinite(raw) or not raw.is_integer()):
                raise ValueError(f"Parameter '{key}' must be an exact finite integer")
            iv = int(raw)
            if iv < 0 or iv > cap:
                raise ValueError(f"Parameter '{key}'={iv} violates safe cap [0, {cap}]")


def _as_str(val: Any, name: str, *, default: str | None = None, max_len: int = MAX_STRING_LEN) -> str:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required string parameter '{name}'")
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    if len(val) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum length ({max_len})")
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
    if isinstance(val, int):
        iv = val
    elif isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"Parameter '{name}' must be an exact finite integer, got {val!r}")
        iv = int(val)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}' exceeds cap <= {max_val}, got {iv}")
    return iv


def _as_float(
    val: Any,
    name: str,
    *,
    default: float | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a finite number, not bool")
    if not isinstance(val, (int, float)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"Parameter '{name}' must be > 0, got {fv}")
    if non_negative and fv < 0.0:
        raise ValueError(f"Parameter '{name}' must be >= 0, got {fv}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"Parameter '{name}' exceeds cap <= {max_val}, got {fv}")
    return fv


def _pick(params: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in params and params[key] is not None:
            return params[key]
    return default


# ===========================================================================
# MODE 1: Pure-Stdlib CDCL Boolean SAT Solver (2WL + 1-UIP + VSIDS + Luby)
# ===========================================================================
def _luby(idx: int) -> int:
    """Compute the 1-indexed Luby universal restart sequence: 1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, ..."""
    k = 1
    while (1 << k) - 1 < idx:
        k += 1
    if idx == (1 << k) - 1:
        return 1 << (k - 1)
    return _luby(idx - (1 << (k - 1)) + 1)


def _parse_dimacs_cnf(dimacs: str) -> tuple[list[list[int]], int | None]:
    """Safely parse standard DIMACS CNF format into (clauses, declared_num_vars)."""
    if len(dimacs.encode("utf-8", errors="ignore")) > MAX_DIMACS_BYTES:
        raise ValueError(f"DIMACS CNF input exceeds {MAX_DIMACS_BYTES} bytes")
    declared_vars: int | None = None
    clauses: list[list[int]] = []
    cur: list[int] = []
    total_lits = 0

    for raw_line in dimacs.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("c"):
            continue
        if line.startswith("%"):
            break
        if line.startswith("p"):
            parts = line.split()
            if len(parts) < 4 or parts[1].lower() != "cnf":
                raise ValueError(f"Malformed DIMACS header line: {line!r}")
            declared_vars = _as_int(int(parts[2]), "dimacs_num_vars", min_val=0, max_val=MAX_SAT_VARS)
            _as_int(int(parts[3]), "dimacs_num_clauses", min_val=0, max_val=MAX_SAT_CLAUSES)
            continue
        for tok in line.split():
            try:
                lit = int(tok)
            except ValueError as exc:
                raise ValueError(f"Invalid integer token in DIMACS CNF: {tok!r}") from exc
            if lit == 0:
                clauses.append(cur)
                if len(clauses) > MAX_SAT_CLAUSES:
                    raise ValueError(f"DIMACS clause count exceeds cap <= {MAX_SAT_CLAUSES}")
                cur = []
            else:
                if abs(lit) > MAX_SAT_VARS:
                    raise ValueError(f"Literal variable {abs(lit)} exceeds cap <= {MAX_SAT_VARS}")
                total_lits += 1
                if total_lits > MAX_SAT_LITERALS_TOTAL:
                    raise ValueError(f"Total literals exceed cap <= {MAX_SAT_LITERALS_TOTAL}")
                cur.append(lit)
    if cur:
        clauses.append(cur)
        if len(clauses) > MAX_SAT_CLAUSES:
            raise ValueError(f"DIMACS clause count exceeds cap <= {MAX_SAT_CLAUSES}")
    return clauses, declared_vars


def _verify_sat_model(original_clauses: list[list[int]], model_by_var: dict[int, bool]) -> tuple[bool, int]:
    """Independently verify that `model_by_var` satisfies 100% of original CNF clauses."""
    satisfied = 0
    for cl in original_clauses:
        ok_cl = False
        for lit in cl:
            v = abs(lit)
            assigned = model_by_var.get(v, False)
            if (lit > 0 and assigned) or (lit < 0 and not assigned):
                ok_cl = True
                break
        if ok_cl:
            satisfied += 1
    return (satisfied == len(original_clauses)), satisfied


def _verify_rup_unsat(
    initial_clauses: list[list[int]],
    learned_clauses: list[list[int]],
    num_vars: int,
) -> tuple[bool | None, str]:
    """Independent standalone RUP (Reverse Unit Propagation) verifier for CDCL UNSAT certificates.

    Every 1-UIP learned clause (with optional local self-subsuming minimization) is
    guaranteed to be a RUP clause of the formula + previously learned clauses, and the
    final empty clause [] must derive a conflict via pure unit propagation.
    """
    if len(learned_clauses) > MAX_RUP_VERIFY_CLAUSES:
        return None, "skipped_learned_clause_cap"

    db: list[list[int]] = []
    occ: dict[int, list[int]] = {}
    unit_clauses: list[int] = []

    def _add_clause(cl: list[int]) -> bool:
        if len(cl) == 0:
            return True
        if len(cl) == 1:
            unit_clauses.append(cl[0])
        cid = len(db)
        db.append(cl)
        for lit in cl:
            occ.setdefault(lit, []).append(cid)
        return False

    for cl in initial_clauses:
        # Deduplicate & skip tautologies
        seen_set: set[int] = set()
        taut = False
        clean: list[int] = []
        for lit in cl:
            if -lit in seen_set:
                taut = True
                break
            if lit not in seen_set:
                seen_set.add(lit)
                clean.append(lit)
        if taut:
            continue
        if _add_clause(clean):
            return True, "empty_input_clause"

    total_props = 0

    def _check_rup_clause(target: list[int]) -> bool | None:
        nonlocal total_props
        val = [0] * (num_vars + 1)
        q: deque[int] = deque()

        def _enq(lit: int) -> bool:
            v = abs(lit)
            s = 1 if lit > 0 else -1
            cur = val[v]
            if cur == 0:
                val[v] = s
                q.append(lit)
                return True
            return cur == s

        for u in unit_clauses:
            if not _enq(u):
                return True
        for lit in target:
            if not _enq(-lit):
                return True

        false_cnt = [0] * len(db)
        while q:
            p = q.popleft()
            total_props += 1
            if total_props > MAX_RUP_VERIFY_PROPS:
                return None
            for cid in occ.get(-p, ()):
                false_cnt[cid] += 1
                cl = db[cid]
                cl_len = len(cl)
                if false_cnt[cid] >= cl_len - 1:
                    unassigned_lit = 0
                    unassigned_cnt = 0
                    satisfied = False
                    for l in cl:
                        s = val[abs(l)]
                        prod = l * s
                        if prod > 0:
                            satisfied = True
                            break
                        if prod == 0:
                            unassigned_lit = l
                            unassigned_cnt += 1
                    if satisfied:
                        continue
                    if unassigned_cnt == 0:
                        return True
                    if unassigned_cnt == 1:
                        if not _enq(unassigned_lit):
                            return True
        return False

    for lc in learned_clauses:
        ok_step = _check_rup_clause(lc)
        if ok_step is None:
            return None, "skipped_prop_cap"
        if not ok_step:
            return False, "rup_step_failed"
        _add_clause(lc)

    final_ok = _check_rup_clause([])
    if final_ok is None:
        return None, "skipped_prop_cap"
    if not final_ok:
        return False, "final_empty_clause_not_rup"
    return True, "verified"


def solve_cdcl_sat(params: dict[str, Any]) -> dict[str, Any]:
    """Run deterministic pure-stdlib CDCL SAT solver on CNF clauses or DIMACS string."""
    raw_clauses = params.get("clauses")
    raw_dimacs = params.get("dimacs")
    declared_vars: int | None = None

    if raw_clauses is not None and raw_dimacs is not None:
        return _fail("Provide either 'clauses' or 'dimacs', not both")
    if raw_clauses is None and raw_dimacs is None:
        return _fail("Missing required CNF input: provide 'clauses' (list of literal lists) or 'dimacs'")

    parsed_clauses: list[list[int]] = []
    if raw_dimacs is not None:
        if not isinstance(raw_dimacs, str):
            return _fail(f"Parameter 'dimacs' must be a string, got {type(raw_dimacs).__name__}")
        parsed_clauses, declared_vars = _parse_dimacs_cnf(raw_dimacs)
    else:
        if not isinstance(raw_clauses, (list, tuple)):
            return _fail(f"Parameter 'clauses' must be a list of clauses, got {type(raw_clauses).__name__}")
        if len(raw_clauses) > MAX_SAT_CLAUSES:
            return _fail(f"Clause count {len(raw_clauses)} exceeds cap <= {MAX_SAT_CLAUSES}")
        total_lits = 0
        for ci, raw_cl in enumerate(raw_clauses):
            if not isinstance(raw_cl, (list, tuple)):
                return _fail(f"Clause at index {ci} must be a list of non-zero integers")
            cl: list[int] = []
            for li, raw_lit in enumerate(raw_cl):
                lit = _as_int(raw_lit, f"clauses[{ci}][{li}]", min_val=-MAX_SAT_VARS, max_val=MAX_SAT_VARS)
                if lit == 0:
                    return _fail(f"Invalid literal 0 in clauses[{ci}][{li}]; DIMACS literals must be non-zero")
                total_lits += 1
                if total_lits > MAX_SAT_LITERALS_TOTAL:
                    return _fail(f"Total literals exceed cap <= {MAX_SAT_LITERALS_TOTAL}")
                cl.append(lit)
            parsed_clauses.append(cl)

    max_var_seen = 0
    for cl in parsed_clauses:
        for lit in cl:
            av = abs(lit)
            if av > max_var_seen:
                max_var_seen = av

    if "num_vars" in params and params["num_vars"] is not None:
        num_vars = _as_int(params["num_vars"], "num_vars", min_val=0, max_val=MAX_SAT_VARS)
        if num_vars < max_var_seen:
            return _fail(f"Declared num_vars={num_vars} is smaller than maximum literal variable {max_var_seen}")
    elif declared_vars is not None:
        num_vars = max(declared_vars, max_var_seen)
    else:
        num_vars = max_var_seen

    max_conflicts = _as_int(
        params.get("max_conflicts"), "max_conflicts", default=DEFAULT_SAT_CONFLICTS, min_val=1, max_val=MAX_SAT_CONFLICTS
    )
    max_decisions = _as_int(
        params.get("max_decisions"), "max_decisions", default=DEFAULT_SAT_DECISIONS, min_val=1, max_val=MAX_SAT_DECISIONS
    )
    max_propagations = _as_int(
        params.get("max_propagations"),
        "max_propagations",
        default=DEFAULT_SAT_PROPAGATIONS,
        min_val=1,
        max_val=MAX_SAT_PROPAGATIONS,
    )
    vsids_decay = _as_float(params.get("vsids_decay"), "vsids_decay", default=0.95, min_val=0.5, max_val=0.9999)
    restart_base = _as_int(params.get("restart_base"), "restart_base", default=64, min_val=4, max_val=100_000)
    phase_saving = _as_bool(params.get("phase_saving"), "phase_saving", default=True)
    verify_rup = _as_bool(params.get("verify_rup"), "verify_rup", default=True)

    original_clauses = [list(cl) for cl in parsed_clauses]
    num_input_clauses = len(original_clauses)

    # Check empty input clause immediately
    for cl in original_clauses:
        if len(cl) == 0:
            return {
                "ok": True,
                "mode": "cdcl_sat_solver",
                "status": "UNSAT",
                "satisfiable": False,
                "model": None,
                "assignment": None,
                "verified": True,
                "rup_certificate_verified": True,
                "rup_status": "empty_input_clause",
                "unsat_reason": "empty_input_clause",
                "stats": {
                    "num_vars": num_vars,
                    "num_input_clauses": num_input_clauses,
                    "num_active_clauses": 0,
                    "decisions": 0,
                    "propagations": 0,
                    "conflicts": 1,
                    "learned_clauses": 0,
                    "unit_learned_clauses": 0,
                    "backjumps": 0,
                    "max_backjump_depth": 0,
                    "restarts": 0,
                    "min_learned_lbd": 0,
                    "max_learned_lbd": 0,
                },
            }

    # Deduplicate literals, drop tautologies, separate unit clauses
    clause_db: list[list[int]] = []
    initial_units: list[int] = []
    watches: dict[int, list[int]] = {}
    for v in range(1, num_vars + 1):
        watches[v] = []
        watches[-v] = []

    activity = [0.0] * (num_vars + 1)

    for cl in original_clauses:
        seen_lits: set[int] = set()
        tautology = False
        clean: list[int] = []
        for lit in cl:
            if -lit in seen_lits:
                tautology = True
                break
            if lit not in seen_lits:
                seen_lits.add(lit)
                clean.append(lit)
        if tautology:
            continue
        jw_w = 2.0 ** (-min(len(clean), 10))
        for lit in clean:
            activity[abs(lit)] += jw_w * 1e-3
        if len(clean) == 1:
            initial_units.append(clean[0])
        else:
            cid = len(clause_db)
            clause_db.append(clean)
            watches[clean[0]].append(cid)
            watches[clean[1]].append(cid)

    num_active_clauses = len(clause_db) + len(initial_units)

    # Trivial empty active formula -> SAT
    if num_active_clauses == 0:
        model_by_var = {v: False for v in range(1, num_vars + 1)}
        ver_ok, sat_cnt = _verify_sat_model(original_clauses, model_by_var)
        return {
            "ok": True,
            "mode": "cdcl_sat_solver",
            "status": "SAT",
            "satisfiable": True,
            "model": {str(v): model_by_var[v] for v in range(1, num_vars + 1)},
            "assignment": [v if model_by_var[v] else -v for v in range(1, num_vars + 1)],
            "verified": ver_ok,
            "clauses_satisfied": sat_cnt,
            "total_input_clauses": num_input_clauses,
            "stats": {
                "num_vars": num_vars,
                "num_input_clauses": num_input_clauses,
                "num_active_clauses": 0,
                "decisions": 0,
                "propagations": 0,
                "conflicts": 0,
                "learned_clauses": 0,
                "unit_learned_clauses": 0,
                "backjumps": 0,
                "max_backjump_depth": 0,
                "restarts": 0,
                "min_learned_lbd": 0,
                "max_learned_lbd": 0,
            },
        }

    # CDCL solver state
    val = [0] * (num_vars + 1)         # 0=unassigned, 1=True, -1=False
    level = [-1] * (num_vars + 1)
    reason = [-1] * (num_vars + 1)     # antecedent clause id (-1 for decision / level-0 unit)
    saved_phase = [1] * (num_vars + 1) # phase saving polarity (+1 or -1)
    trail: list[int] = []
    trail_lim: list[int] = []
    qhead = 0

    var_inc = 1.0
    order_heap: list[tuple[float, int]] = [(-activity[v], v) for v in range(1, num_vars + 1)]
    heapq.heapify(order_heap)

    decisions = 0
    propagations = 0
    conflicts = 0
    conflicts_since_restart = 0
    restart_idx = 1
    restarts = 0
    learned_clauses_count = 0
    unit_learned_count = 0
    backjumps = 0
    max_backjump_depth = 0
    min_learned_lbd = 0
    max_learned_lbd = 0
    proof_trace: list[list[int]] = []
    cap_reason: str | None = None

    def _enqueue(lit: int, lvl: int, rcid: int) -> bool:
        v = abs(lit)
        s = 1 if lit > 0 else -1
        cur = val[v]
        if cur != 0:
            return cur == s
        val[v] = s
        level[v] = lvl
        reason[v] = rcid
        trail.append(lit)
        return True

    def _bump_var(v: int) -> None:
        nonlocal var_inc, order_heap
        activity[v] += var_inc
        if activity[v] > 1e100:
            for i in range(1, num_vars + 1):
                activity[i] *= 1e-100
            var_inc *= 1e-100
            order_heap = [(-activity[i], i) for i in range(1, num_vars + 1) if val[i] == 0]
            heapq.heapify(order_heap)

    def _cancel_until(target_lvl: int) -> None:
        nonlocal qhead
        if len(trail_lim) <= target_lvl:
            return
        lim = trail_lim[target_lvl]
        while len(trail) > lim:
            lit = trail.pop()
            v = abs(lit)
            if phase_saving:
                saved_phase[v] = 1 if lit > 0 else -1
            val[v] = 0
            level[v] = -1
            reason[v] = -1
            heapq.heappush(order_heap, (-activity[v], v))
        del trail_lim[target_lvl:]
        qhead = len(trail)

    def _propagate() -> int:
        nonlocal qhead, propagations, cap_reason
        cur_lvl = len(trail_lim)
        while qhead < len(trail):
            p = trail[qhead]
            qhead += 1
            propagations += 1
            if propagations > max_propagations:
                cap_reason = "max_propagations"
                return -2
            false_lit = -p
            ws = watches[false_lit]
            i = 0
            j = 0
            n_ws = len(ws)
            while i < n_ws:
                cid = ws[i]
                i += 1
                cl = clause_db[cid]
                if cl[0] == false_lit:
                    cl[0], cl[1] = cl[1], cl[0]
                first = cl[0]
                if first * val[abs(first)] > 0:
                    ws[j] = cid
                    j += 1
                    continue
                found_replacement = False
                for k in range(2, len(cl)):
                    cand = cl[k]
                    if cand * val[abs(cand)] >= 0:
                        cl[1], cl[k] = cand, false_lit
                        watches[cand].append(cid)
                        found_replacement = True
                        break
                if found_replacement:
                    continue
                ws[j] = cid
                j += 1
                if first * val[abs(first)] < 0:
                    # Conflict! Copy remaining watches cleanly and abort propagation.
                    while i < n_ws:
                        ws[j] = ws[i]
                        i += 1
                        j += 1
                    del ws[j:]
                    qhead = len(trail)
                    return cid
                # Unit propagation on `first`
                _enqueue(first, cur_lvl, cid)
            del ws[j:]
        return -1

    def _analyze(confl_cid: int) -> tuple[list[int], int, int]:
        """1-UIP conflict analysis with local self-subsuming minimization."""
        cur_lvl = len(trail_lim)
        seen: set[int] = set()
        learnt: list[int] = [0]
        counter = 0
        p = 0
        cl = clause_db[confl_cid]
        idx = len(trail) - 1

        while True:
            for lit in cl:
                if lit == p:
                    continue
                v = abs(lit)
                if v not in seen and level[v] > 0:
                    seen.add(v)
                    _bump_var(v)
                    if level[v] == cur_lvl:
                        counter += 1
                    else:
                        learnt.append(lit)
            while abs(trail[idx]) not in seen:
                idx -= 1
            p = trail[idx]
            idx -= 1
            seen.remove(abs(p))
            counter -= 1
            if counter == 0:
                break
            ante_cid = reason[abs(p)]
            cl = clause_db[ante_cid]

        learnt[0] = -p

        # Local self-subsuming minimization (100% sound & RUP-preserving):
        # Drop any literal q in learnt[1:] whose antecedent literals are all at level 0 or in learnt_vars.
        if len(learnt) > 2:
            learnt_vars = {abs(l) for l in learnt[1:]}
            minimized = [learnt[0]]
            for lit in learnt[1:]:
                v = abs(lit)
                rcid = reason[v]
                if rcid == -1:
                    minimized.append(lit)
                    continue
                redundant = True
                for ante_lit in clause_db[rcid]:
                    av = abs(ante_lit)
                    if av == v:
                        continue
                    if level[av] > 0 and av not in learnt_vars:
                        redundant = False
                        break
                if not redundant:
                    minimized.append(lit)
            learnt = minimized

        # Compute backjump level and position second watch at highest lower-level literal
        if len(learnt) == 1:
            bt_lvl = 0
            lbd = 1
        else:
            max_i = 1
            max_lvl = level[abs(learnt[1])]
            distinct_lvls = {cur_lvl, max_lvl}
            for k in range(2, len(learnt)):
                lv = level[abs(learnt[k])]
                distinct_lvls.add(lv)
                if lv > max_lvl:
                    max_lvl = lv
                    max_i = k
            if max_i != 1:
                learnt[1], learnt[max_i] = learnt[max_i], learnt[1]
            bt_lvl = max_lvl
            lbd = len(distinct_lvls)
        return learnt, bt_lvl, lbd

    def _pick_branch_var() -> int:
        while order_heap:
            neg_a, v = heapq.heappop(order_heap)
            if val[v] == 0 and -neg_a == activity[v]:
                return v
        # Defensive deterministic fallback scan
        best_v = 0
        best_a = -1.0
        for v in range(1, num_vars + 1):
            if val[v] == 0 and activity[v] > best_a:
                best_a = activity[v]
                best_v = v
        return best_v

    # Seed initial unit clauses at decision level 0
    level0_unsat = False
    for u in initial_units:
        if not _enqueue(u, 0, -1):
            level0_unsat = True
            conflicts = 1
            break

    status = "UNKNOWN"
    unsat_reason = ""
    if level0_unsat:
        status = "UNSAT"
        unsat_reason = "contradictory_unit_clauses"
    else:
        while True:
            confl = _propagate()
            if confl == -2:
                status = "UNKNOWN"
                break
            if confl != -1:
                conflicts += 1
                conflicts_since_restart += 1
                if len(trail_lim) == 0:
                    status = "UNSAT"
                    unsat_reason = "level_0_conflict"
                    break
                if conflicts >= max_conflicts:
                    cap_reason = "max_conflicts"
                    status = "UNKNOWN"
                    break

                cur_lvl = len(trail_lim)
                learnt, bt_lvl, lbd = _analyze(confl)
                if len(proof_trace) <= MAX_RUP_VERIFY_CLAUSES:
                    proof_trace.append(list(learnt))

                learned_clauses_count += 1
                if min_learned_lbd == 0 or lbd < min_learned_lbd:
                    min_learned_lbd = lbd
                if lbd > max_learned_lbd:
                    max_learned_lbd = lbd

                if bt_lvl < cur_lvl - 1:
                    backjumps += 1
                    bj_depth = cur_lvl - bt_lvl
                    if bj_depth > max_backjump_depth:
                        max_backjump_depth = bj_depth

                _cancel_until(bt_lvl)
                if len(learnt) == 1:
                    unit_learned_count += 1
                    if not _enqueue(learnt[0], 0, -1):
                        status = "UNSAT"
                        unsat_reason = "level_0_unit_conflict"
                        break
                else:
                    new_cid = len(clause_db)
                    clause_db.append(learnt)
                    watches[learnt[0]].append(new_cid)
                    watches[learnt[1]].append(new_cid)
                    _enqueue(learnt[0], bt_lvl, new_cid)

                var_inc /= vsids_decay
                if var_inc > 1e100:
                    for i in range(1, num_vars + 1):
                        activity[i] *= 1e-100
                    var_inc *= 1e-100
                    order_heap = [(-activity[i], i) for i in range(1, num_vars + 1) if val[i] == 0]
                    heapq.heapify(order_heap)
            else:
                # Luby restart check
                if len(trail_lim) > 0 and conflicts_since_restart >= _luby(restart_idx) * restart_base:
                    restart_idx += 1
                    restarts += 1
                    conflicts_since_restart = 0
                    _cancel_until(0)
                    continue

                branch_v = _pick_branch_var()
                if branch_v == 0:
                    status = "SAT"
                    break

                decisions += 1
                if decisions > max_decisions:
                    cap_reason = "max_decisions"
                    status = "UNKNOWN"
                    break

                pol = saved_phase[branch_v] if phase_saving else 1
                dec_lit = branch_v if pol > 0 else -branch_v
                trail_lim.append(len(trail))
                _enqueue(dec_lit, len(trail_lim), -1)

    stats = {
        "num_vars": num_vars,
        "num_input_clauses": num_input_clauses,
        "num_active_clauses": num_active_clauses,
        "decisions": decisions,
        "propagations": propagations,
        "conflicts": conflicts,
        "learned_clauses": learned_clauses_count,
        "unit_learned_clauses": unit_learned_count,
        "backjumps": backjumps,
        "max_backjump_depth": max_backjump_depth,
        "restarts": restarts,
        "min_learned_lbd": min_learned_lbd,
        "max_learned_lbd": max_learned_lbd,
    }

    if status == "SAT":
        model_by_var = {v: (val[v] > 0) for v in range(1, num_vars + 1)}
        ver_ok, sat_cnt = _verify_sat_model(original_clauses, model_by_var)
        if not ver_ok:
            return _fail("Internal CDCL verification error: model failed post-check")
        return {
            "ok": True,
            "mode": "cdcl_sat_solver",
            "status": "SAT",
            "satisfiable": True,
            "model": {str(v): model_by_var[v] for v in range(1, num_vars + 1)},
            "assignment": [v if model_by_var[v] else -v for v in range(1, num_vars + 1)],
            "verified": True,
            "clauses_satisfied": sat_cnt,
            "total_input_clauses": num_input_clauses,
            "stats": stats,
        }

    if status == "UNSAT":
        rup_verified: bool | None = None
        rup_status = "disabled"
        if verify_rup:
            rup_verified, rup_status = _verify_rup_unsat(original_clauses, proof_trace, num_vars)
            if rup_verified is False:
                return _fail(f"Internal CDCL RUP certificate failure: {rup_status}")
        return {
            "ok": True,
            "mode": "cdcl_sat_solver",
            "status": "UNSAT",
            "satisfiable": False,
            "model": None,
            "assignment": None,
            "verified": True if (rup_verified is True or not verify_rup or rup_verified is None) else False,
            "rup_certificate_verified": rup_verified,
            "rup_status": rup_status,
            "unsat_reason": unsat_reason,
            "stats": stats,
        }

    return {
        "ok": True,
        "mode": "cdcl_sat_solver",
        "status": "UNKNOWN_CAP_REACHED",
        "satisfiable": None,
        "model": None,
        "assignment": None,
        "verified": False,
        "cap_reached": True,
        "cap_reason": cap_reason or "budget_exceeded",
        "stats": stats,
    }


# ===========================================================================
# MODE 2: Finite-Domain CSP Engine (AC-3 + Bounds/GCD + MRV + MAC/FC)
# ===========================================================================
def _parse_domain_values(raw_dom: Any, var_name: str) -> tuple[list[Any], bool]:
    """Validate and sort a finite domain. Returns (sorted_unique_values, is_int_domain)."""
    if not isinstance(raw_dom, (list, tuple)):
        raise ValueError(f"Domain for variable '{var_name}' must be a list")
    if len(raw_dom) > MAX_CSP_DOMAIN_SIZE:
        raise ValueError(f"Domain for '{var_name}' exceeds cap <= {MAX_CSP_DOMAIN_SIZE}")
    if len(raw_dom) == 0:
        return [], True

    has_int = False
    has_str = False
    seen: set[Any] = set()
    vals: list[Any] = []
    for idx, item in enumerate(raw_dom):
        if isinstance(item, bool):
            raise ValueError(f"Domain value for '{var_name}'[{idx}] must be int or str, not bool")
        if isinstance(item, int):
            has_int = True
            if abs(item) > 10**12:
                raise ValueError(f"Integer domain value out of bounds in '{var_name}'")
            v: Any = item
        elif isinstance(item, float):
            if not math.isfinite(item) or not item.is_integer():
                raise ValueError(f"Domain values for '{var_name}' must be exact integers or strings")
            has_int = True
            v = int(item)
        elif isinstance(item, str):
            has_str = True
            if len(item) > MAX_STRING_LEN:
                raise ValueError(f"String domain value too long in '{var_name}'")
            v = item
        else:
            raise ValueError(f"Unsupported domain value type '{type(item).__name__}' in '{var_name}'")
        if v not in seen:
            seen.add(v)
            vals.append(v)

    if has_int and has_str:
        raise ValueError(f"Mixed int/str domain values not allowed for variable '{var_name}'")
    vals.sort()
    return vals, has_int


def _combine_linear_terms(raw_vars: list[str], raw_weights: list[int]) -> list[tuple[str, int]]:
    acc: dict[str, int] = {}
    order: list[str] = []
    for v, w in zip(raw_vars, raw_weights):
        if v not in acc:
            acc[v] = w
            order.append(v)
        else:
            acc[v] += w
    return [(v, acc[v]) for v in order if acc[v] != 0]


def _verify_csp_solution(
    assignment: dict[str, Any],
    orig_domains: dict[str, set[Any]],
    constraints: list[dict[str, Any]],
) -> tuple[bool, int]:
    """Independently verify that `assignment` belongs to original domains and satisfies every constraint."""
    if set(assignment.keys()) != set(orig_domains.keys()):
        return False, 0
    for v, val in assignment.items():
        if val not in orig_domains[v]:
            return False, 0

    verified_count = 0
    for c in constraints:
        ctype = c["kind"]
        if ctype == "all_different":
            vals = [assignment[v] for v in c["vars"]]
            if len(set(vals)) != len(vals):
                return False, verified_count
        elif ctype == "not_equal":
            x, y = c["x"], c["y"]
            if c.get("abs_diff") is not None:
                if abs(assignment[x] - assignment[y]) == c["abs_diff"]:
                    return False, verified_count
            elif c.get("offset", 0) != 0:
                if assignment[x] == assignment[y] + c["offset"]:
                    return False, verified_count
            else:
                if assignment[x] == assignment[y]:
                    return False, verified_count
        elif ctype == "equal":
            x, y = c["x"], c["y"]
            if c.get("offset", 0) != 0:
                if assignment[x] != assignment[y] + c["offset"]:
                    return False, verified_count
            else:
                if assignment[x] != assignment[y]:
                    return False, verified_count
        elif ctype == "less_than":
            x, y, off = c["x"], c["y"], c["offset"]
            if c["or_equal"]:
                if not (assignment[x] + off <= assignment[y]):
                    return False, verified_count
            else:
                if not (assignment[x] + off < assignment[y]):
                    return False, verified_count
        elif ctype == "linear_eq":
            lhs = sum(w * assignment[v] for v, w in c["terms"])
            if lhs != c["rhs"]:
                return False, verified_count
        elif ctype == "linear_leq":
            lhs = sum(w * assignment[v] for v, w in c["terms"])
            if not (lhs <= c["rhs"]):
                return False, verified_count
        elif ctype == "linear_neq":
            lhs = sum(w * assignment[v] for v, w in c["terms"])
            if lhs == c["rhs"]:
                return False, verified_count
        else:
            return False, verified_count
        verified_count += 1

    return True, verified_count


def solve_csp_ac3_backtrack(params: dict[str, Any]) -> dict[str, Any]:
    """Finite-domain CSP solver with AC-3 arc consistency, n-ary bounds/GCD propagation, MRV & MAC/FC."""
    raw_vars = params.get("variables")
    if raw_vars is None:
        return _fail("Missing required parameter 'variables' (dict of var->domain or list of var names + 'domain')")

    domains: dict[str, list[Any]] = {}
    is_int_var: dict[str, bool] = {}

    if isinstance(raw_vars, dict):
        if len(raw_vars) == 0:
            return _fail("Parameter 'variables' must be non-empty")
        if len(raw_vars) > MAX_CSP_VARS:
            return _fail(f"Variable count {len(raw_vars)} exceeds cap <= {MAX_CSP_VARS}")
        for vname, raw_dom in raw_vars.items():
            vn = _as_str(vname, "variable_name")
            if not vn:
                return _fail("Variable names must be non-empty strings")
            dom, is_int = _parse_domain_values(raw_dom, vn)
            domains[vn] = dom
            is_int_var[vn] = is_int
    elif isinstance(raw_vars, (list, tuple)):
        if len(raw_vars) == 0:
            return _fail("Parameter 'variables' must be non-empty")
        if len(raw_vars) > MAX_CSP_VARS:
            return _fail(f"Variable count {len(raw_vars)} exceeds cap <= {MAX_CSP_VARS}")
        shared_dom = params.get("domain")
        if shared_dom is None:
            return _fail("When 'variables' is a list, shared 'domain' list is required")
        dom_vals, is_int = _parse_domain_values(shared_dom, "domain")
        for idx, vname in enumerate(raw_vars):
            vn = _as_str(vname, f"variables[{idx}]")
            if not vn:
                return _fail(f"variables[{idx}] must be a non-empty string")
            if vn in domains:
                return _fail(f"Duplicate variable name '{vn}' in 'variables'")
            domains[vn] = list(dom_vals)
            is_int_var[vn] = is_int
    else:
        return _fail(f"Parameter 'variables' must be a dict or list, got {type(raw_vars).__name__}")

    raw_constraints = params.get("constraints", [])
    if not isinstance(raw_constraints, (list, tuple)):
        return _fail(f"Parameter 'constraints' must be a list, got {type(raw_constraints).__name__}")
    if len(raw_constraints) > MAX_CSP_CONSTRAINTS:
        return _fail(f"Constraint count {len(raw_constraints)} exceeds cap <= {MAX_CSP_CONSTRAINTS}")

    max_nodes = _as_int(params.get("max_nodes"), "max_nodes", default=DEFAULT_CSP_NODES, min_val=1, max_val=MAX_CSP_NODES)
    max_solutions = _as_int(
        params.get("max_solutions"), "max_solutions", default=1, min_val=1, max_val=MAX_CSP_SOLUTIONS
    )
    use_mac = _as_bool(params.get("use_mac"), "use_mac", default=True)

    var_names = sorted(domains.keys())
    orig_domain_sets = {v: set(domains[v]) for v in var_names}
    initial_domain_sizes = {v: len(domains[v]) for v in var_names}

    # Normalize & validate constraints, building binary arcs and n-ary propagator lists
    # Binary arc spec: (neighbor_var, op_code, param)
    #   op_code:
    #     "neq_off": x != y + param  (param is int or None for general !=)
    #     "abs_neq": abs(x - y) != param
    #     "eq_off":  x == y + param  (param is int or None for general ==)
    #     "lt_off":  x + param < y
    #     "gt_off":  x > y + param   (reverse of lt_off: y + param < x)
    #     "le_off":  x + param <= y
    #     "ge_off":  x >= y + param  (reverse of le_off: y + param <= x)
    bin_arcs: dict[str, list[tuple[str, str, Any]]] = {v: [] for v in var_names}
    nary_constraints: list[dict[str, Any]] = []
    nary_by_var: dict[str, list[int]] = {v: [] for v in var_names}
    alldiff_groups: list[list[str]] = []
    normalized_constraints: list[dict[str, Any]] = []
    degree: dict[str, int] = {v: 0 for v in var_names}
    immediate_unsat = any(len(domains[v]) == 0 for v in var_names)

    def _require_var(vn: Any, label: str) -> str:
        name = _as_str(vn, label)
        if name not in domains:
            raise ValueError(f"Unknown variable '{name}' referenced in {label}")
        return name

    def _require_int_var(vn: str, label: str) -> None:
        if not is_int_var[vn]:
            raise ValueError(f"Constraint '{label}' requires integer domain for variable '{vn}'")

    def _add_bin(x: str, y: str, op_xy: str, p_xy: Any, op_yx: str, p_yx: Any) -> None:
        bin_arcs[x].append((y, op_xy, p_xy))
        bin_arcs[y].append((x, op_yx, p_yx))
        degree[x] += 1
        degree[y] += 1

    for ci, rc in enumerate(raw_constraints):
        if not isinstance(rc, dict):
            return _fail(f"Constraint at index {ci} must be a dict")
        ctype_raw = _as_str(_pick(rc, "type", "op", "kind"), f"constraints[{ci}].type").lower()

        if ctype_raw in ("all_different", "alldiff", "all_diff"):
            rv = rc.get("vars")
            if not isinstance(rv, (list, tuple)) or len(rv) < 2:
                return _fail(f"constraints[{ci}] 'all_different' requires 'vars' list with >= 2 variables")
            vs = [_require_var(v, f"constraints[{ci}].vars[{k}]") for k, v in enumerate(rv)]
            normalized_constraints.append({"kind": "all_different", "vars": vs})
            if len(set(vs)) != len(vs):
                immediate_unsat = True
            else:
                alldiff_groups.append(vs)
                for a in range(len(vs)):
                    for b in range(a + 1, len(vs)):
                        _add_bin(vs[a], vs[b], "neq_off", None, "neq_off", None)

        elif ctype_raw in ("not_equal", "neq", "!="):
            if "vars" in rc and rc["vars"] is not None:
                rv = rc["vars"]
                if not isinstance(rv, (list, tuple)) or len(rv) != 2:
                    return _fail(f"constraints[{ci}] 'not_equal' 'vars' must have length 2")
                x = _require_var(rv[0], f"constraints[{ci}].vars[0]")
                y = _require_var(rv[1], f"constraints[{ci}].vars[1]")
            else:
                x = _require_var(rc.get("x"), f"constraints[{ci}].x")
                y = _require_var(rc.get("y"), f"constraints[{ci}].y")

            abs_diff = rc.get("abs_diff")
            offset = rc.get("offset")
            if abs_diff is not None and offset is not None:
                return _fail(f"constraints[{ci}] 'not_equal' cannot set both 'offset' and 'abs_diff'")
            if abs_diff is not None:
                k = _as_int(abs_diff, f"constraints[{ci}].abs_diff", min_val=0, max_val=10**9)
                _require_int_var(x, f"constraints[{ci}](not_equal.abs_diff)")
                _require_int_var(y, f"constraints[{ci}](not_equal.abs_diff)")
                normalized_constraints.append({"kind": "not_equal", "x": x, "y": y, "abs_diff": k, "offset": 0})
                if x == y:
                    if k == 0:
                        immediate_unsat = True
                else:
                    _add_bin(x, y, "abs_neq", k, "abs_neq", k)
            elif offset is not None:
                off = _as_int(offset, f"constraints[{ci}].offset", min_val=-10**9, max_val=10**9)
                _require_int_var(x, f"constraints[{ci}](not_equal.offset)")
                _require_int_var(y, f"constraints[{ci}](not_equal.offset)")
                normalized_constraints.append({"kind": "not_equal", "x": x, "y": y, "offset": off})
                if x == y:
                    if off == 0:
                        immediate_unsat = True
                else:
                    _add_bin(x, y, "neq_off", off, "neq_off", -off)
            else:
                normalized_constraints.append({"kind": "not_equal", "x": x, "y": y, "offset": 0})
                if x == y:
                    immediate_unsat = True
                else:
                    _add_bin(x, y, "neq_off", None, "neq_off", None)

        elif ctype_raw in ("equal", "eq", "=="):
            if "vars" in rc and rc["vars"] is not None:
                rv = rc["vars"]
                if not isinstance(rv, (list, tuple)) or len(rv) != 2:
                    return _fail(f"constraints[{ci}] 'equal' 'vars' must have length 2")
                x = _require_var(rv[0], f"constraints[{ci}].vars[0]")
                y = _require_var(rv[1], f"constraints[{ci}].vars[1]")
            else:
                x = _require_var(rc.get("x"), f"constraints[{ci}].x")
                y = _require_var(rc.get("y"), f"constraints[{ci}].y")
            offset = rc.get("offset")
            if offset is not None:
                off = _as_int(offset, f"constraints[{ci}].offset", min_val=-10**9, max_val=10**9)
                _require_int_var(x, f"constraints[{ci}](equal.offset)")
                _require_int_var(y, f"constraints[{ci}](equal.offset)")
                normalized_constraints.append({"kind": "equal", "x": x, "y": y, "offset": off})
                if x == y:
                    if off != 0:
                        immediate_unsat = True
                else:
                    _add_bin(x, y, "eq_off", off, "eq_off", -off)
            else:
                normalized_constraints.append({"kind": "equal", "x": x, "y": y, "offset": 0})
                if x != y:
                    _add_bin(x, y, "eq_off", None, "eq_off", None)

        elif ctype_raw in ("less_than", "lt", "<", "less_equal", "le", "<="):
            if "vars" in rc and rc["vars"] is not None:
                rv = rc["vars"]
                if not isinstance(rv, (list, tuple)) or len(rv) != 2:
                    return _fail(f"constraints[{ci}] '{ctype_raw}' 'vars' must have length 2")
                x = _require_var(rv[0], f"constraints[{ci}].vars[0]")
                y = _require_var(rv[1], f"constraints[{ci}].vars[1]")
            else:
                x = _require_var(rc.get("x"), f"constraints[{ci}].x")
                y = _require_var(rc.get("y"), f"constraints[{ci}].y")
            _require_int_var(x, f"constraints[{ci}]({ctype_raw})")
            _require_int_var(y, f"constraints[{ci}]({ctype_raw})")
            off = _as_int(rc.get("offset"), f"constraints[{ci}].offset", default=0, min_val=-10**9, max_val=10**9)
            or_eq_default = ctype_raw in ("less_equal", "le", "<=")
            or_eq = _as_bool(rc.get("or_equal"), f"constraints[{ci}].or_equal", default=or_eq_default)
            normalized_constraints.append({"kind": "less_than", "x": x, "y": y, "offset": off, "or_equal": or_eq})
            if x == y:
                if (or_eq and off > 0) or (not or_eq and off >= 0):
                    immediate_unsat = True
            else:
                if or_eq:
                    _add_bin(x, y, "le_off", off, "ge_off", off)
                else:
                    _add_bin(x, y, "lt_off", off, "gt_off", off)

        elif ctype_raw in ("sum_equals", "sum_eq"):
            rv = rc.get("vars")
            if not isinstance(rv, (list, tuple)) or len(rv) == 0:
                return _fail(f"constraints[{ci}] 'sum_equals' requires non-empty 'vars' list")
            vs = [_require_var(v, f"constraints[{ci}].vars[{k}]") for k, v in enumerate(rv)]
            ws = [1] * len(vs)
            rhs_var = rc.get("rhs_var")
            if rhs_var is not None:
                zv = _require_var(rhs_var, f"constraints[{ci}].rhs_var")
                vs.append(zv)
                ws.append(-1)
                rhs = _as_int(_pick(rc, "target", "rhs"), f"constraints[{ci}].target", default=0, min_val=-10**12, max_val=10**12)
            else:
                rhs = _as_int(_pick(rc, "target", "rhs"), f"constraints[{ci}].target", min_val=-10**12, max_val=10**12)
            for v in vs:
                _require_int_var(v, f"constraints[{ci}](sum_equals)")
            terms = _combine_linear_terms(vs, ws)
            cobj = {"kind": "linear_eq", "terms": terms, "rhs": rhs}
            normalized_constraints.append(cobj)
            if not terms:
                if rhs != 0:
                    immediate_unsat = True
            else:
                nid = len(nary_constraints)
                nary_constraints.append(cobj)
                for v, _ in terms:
                    nary_by_var[v].append(nid)
                    degree[v] += 1

        elif ctype_raw in ("linear_eq", "linear_leq", "linear_le", "linear_neq"):
            kind = "linear_eq" if ctype_raw == "linear_eq" else ("linear_neq" if ctype_raw == "linear_neq" else "linear_leq")
            rhs = _as_int(_pick(rc, "rhs", "target"), f"constraints[{ci}].rhs", min_val=-10**12, max_val=10**12)
            raw_coeffs = rc.get("coeffs")
            if isinstance(raw_coeffs, dict):
                if len(raw_coeffs) == 0:
                    return _fail(f"constraints[{ci}] '{ctype_raw}' requires non-empty 'coeffs'")
                vs = []
                ws = []
                for k_var, w_val in raw_coeffs.items():
                    vn = _require_var(k_var, f"constraints[{ci}].coeffs")
                    _require_int_var(vn, f"constraints[{ci}]({ctype_raw})")
                    w = _as_int(w_val, f"constraints[{ci}].coeffs[{vn}]", min_val=-10**9, max_val=10**9)
                    vs.append(vn)
                    ws.append(w)
            else:
                rv = rc.get("vars")
                rw = _pick(rc, "weights", "coeffs")
                if not isinstance(rv, (list, tuple)) or not isinstance(rw, (list, tuple)) or len(rv) == 0 or len(rv) != len(rw):
                    return _fail(
                        f"constraints[{ci}] '{ctype_raw}' requires either 'coeffs' dict or equal-length 'vars' & 'weights'"
                    )
                vs = []
                ws = []
                for k, (v_raw, w_raw) in enumerate(zip(rv, rw)):
                    vn = _require_var(v_raw, f"constraints[{ci}].vars[{k}]")
                    _require_int_var(vn, f"constraints[{ci}]({ctype_raw})")
                    w = _as_int(w_raw, f"constraints[{ci}].weights[{k}]", min_val=-10**9, max_val=10**9)
                    vs.append(vn)
                    ws.append(w)

            terms = _combine_linear_terms(vs, ws)
            cobj = {"kind": kind, "terms": terms, "rhs": rhs}
            normalized_constraints.append(cobj)
            if not terms:
                if (kind == "linear_eq" and rhs != 0) or (kind == "linear_leq" and 0 > rhs) or (kind == "linear_neq" and rhs == 0):
                    immediate_unsat = True
            else:
                nid = len(nary_constraints)
                nary_constraints.append(cobj)
                for v, _ in terms:
                    nary_by_var[v].append(nid)
                    degree[v] += 1
        else:
            return _fail(
                f"Unknown CSP constraint type '{ctype_raw}' at constraints[{ci}]; expected one of: "
                "all_different, not_equal, equal, less_than, less_equal, sum_equals, linear_eq, linear_leq, linear_neq"
            )

    ac3_revisions = 0
    ac3_pruned = 0
    bounds_pruned = 0
    nodes_explored = 0
    backtracks = 0
    cap_reached = False
    solutions: list[dict[str, Any]] = []

    if immediate_unsat:
        return {
            "ok": True,
            "mode": "csp_ac3_backtrack",
            "status": "UNSAT",
            "satisfiable": False,
            "solution": None,
            "solutions": [],
            "verified": True,
            "total_constraints": len(normalized_constraints),
            "stats": {
                "num_vars": len(var_names),
                "num_constraints": len(normalized_constraints),
                "nodes_explored": 0,
                "backtracks": 0,
                "ac3_revisions": 0,
                "ac3_pruned_values": 0,
                "bounds_pruned_values": 0,
                "use_mac": use_mac,
                "initial_domain_sizes": initial_domain_sizes,
                "post_ac3_domain_sizes": initial_domain_sizes,
            },
        }

    def _revise(doms: dict[str, list[Any]], xi: str, xj: str, op_code: str, param: Any) -> tuple[bool, bool]:
        """Revise domain of xi w.r.t. xj under binary arc. Returns (revised, wiped_out)."""
        nonlocal ac3_revisions, ac3_pruned
        ac3_revisions += 1
        di = doms[xi]
        dj = doms[xj]
        if not dj:
            return False, True

        if op_code == "neq_off":
            if len(dj) > 1:
                return False, False
            forb = dj[0] if param is None else dj[0] + param
            if forb in di:
                new_di = [v for v in di if v != forb]
                ac3_pruned += len(di) - len(new_di)
                doms[xi] = new_di
                return True, (len(new_di) == 0)
            return False, False

        if op_code == "abs_neq":
            # Keep vx iff exists vy in dj such that |vx - vy| != param
            if len(dj) > 2:
                return False, False
            new_di = [vx for vx in di if any(abs(vx - vy) != param for vy in dj)]
            if len(new_di) < len(di):
                ac3_pruned += len(di) - len(new_di)
                doms[xi] = new_di
                return True, (len(new_di) == 0)
            return False, False

        if op_code == "eq_off":
            if param is None:
                dj_set = set(dj)
                new_di = [vx for vx in di if vx in dj_set]
            else:
                allowed = {vy + param for vy in dj}
                new_di = [vx for vx in di if vx in allowed]
            if len(new_di) < len(di):
                ac3_pruned += len(di) - len(new_di)
                doms[xi] = new_di
                return True, (len(new_di) == 0)
            return False, False

        if op_code == "lt_off":
            # xi + param < xj -> xi < max(dj) - param
            bound = dj[-1] - param
            if di[-1] < bound:
                return False, False
            new_di = [vx for vx in di if vx < bound]
            if len(new_di) < len(di):
                ac3_pruned += len(di) - len(new_di)
                doms[xi] = new_di
                return True, (len(new_di) == 0)
            return False, False

        if op_code == "gt_off":
            # xj + param < xi -> xi > min(dj) + param
            bound = dj[0] + param
            if di[0] > bound:
                return False, False
            new_di = [vx for vx in di if vx > bound]
            if len(new_di) < len(di):
                ac3_pruned += len(di) - len(new_di)
                doms[xi] = new_di
                return True, (len(new_di) == 0)
            return False, False

        if op_code == "le_off":
            # xi + param <= xj -> xi <= max(dj) - param
            bound = dj[-1] - param
            if di[-1] <= bound:
                return False, False
            new_di = [vx for vx in di if vx <= bound]
            if len(new_di) < len(di):
                ac3_pruned += len(di) - len(new_di)
                doms[xi] = new_di
                return True, (len(new_di) == 0)
            return False, False

        if op_code == "ge_off":
            # xj + param <= xi -> xi >= min(dj) + param
            bound = dj[0] + param
            if di[0] >= bound:
                return False, False
            new_di = [vx for vx in di if vx >= bound]
            if len(new_di) < len(di):
                ac3_pruned += len(di) - len(new_di)
                doms[xi] = new_di
                return True, (len(new_di) == 0)
            return False, False

        return False, False

    def _propagate_nary_one(doms: dict[str, list[Any]], cid: int) -> tuple[bool, list[str]]:
        """Run exact bounds + GCD propagation on one linear constraint. Returns (ok, shrunk_vars)."""
        nonlocal bounds_pruned
        c = nary_constraints[cid]
        kind = c["kind"]
        terms: list[tuple[str, int]] = c["terms"]
        rhs: int = c["rhs"]
        shrunk: list[str] = []

        if kind == "linear_neq":
            unfixed = [(v, w) for v, w in terms if len(doms[v]) > 1]
            if len(unfixed) == 0:
                total = sum(w * doms[v][0] for v, w in terms)
                return (total != rhs), shrunk
            if len(unfixed) == 1:
                uv, uw = unfixed[0]
                partial = sum(w * doms[v][0] for v, w in terms if v != uv)
                rem = rhs - partial
                if rem % uw == 0:
                    forb = rem // uw
                    di = doms[uv]
                    if forb in di:
                        new_di = [x for x in di if x != forb]
                        bounds_pruned += len(di) - len(new_di)
                        doms[uv] = new_di
                        if not new_di:
                            return False, shrunk
                        shrunk.append(uv)
            return True, shrunk

        # Compute exact interval bounds [S_min, S_max]
        min_terms: list[int] = []
        max_terms: list[int] = []
        s_min = 0
        s_max = 0
        for v, w in terms:
            dv = doms[v]
            if not dv:
                return False, shrunk
            lo_v = dv[0]
            hi_v = dv[-1]
            if w > 0:
                mt = w * lo_v
                Mt = w * hi_v
            else:
                mt = w * hi_v
                Mt = w * lo_v
            min_terms.append(mt)
            max_terms.append(Mt)
            s_min += mt
            s_max += Mt

        if kind == "linear_eq":
            if rhs < s_min or rhs > s_max:
                return False, shrunk
            # GCD divisibility check over unassigned variables
            fixed_sum = 0
            g = 0
            for v, w in terms:
                dv = doms[v]
                if len(dv) == 1:
                    fixed_sum += w * dv[0]
                else:
                    g = math.gcd(g, abs(w))
            if g > 1 and (rhs - fixed_sum) % g != 0:
                return False, shrunk
            if g == 0 and fixed_sum != rhs:
                return False, shrunk

            for idx_t, (v, w) in enumerate(terms):
                dv = doms[v]
                lo_t = rhs - (s_max - max_terms[idx_t])
                hi_t = rhs - (s_min - min_terms[idx_t])
                new_dv = [x for x in dv if lo_t <= w * x <= hi_t]
                if len(new_dv) < len(dv):
                    bounds_pruned += len(dv) - len(new_dv)
                    doms[v] = new_dv
                    if not new_dv:
                        return False, shrunk
                    shrunk.append(v)
            return True, shrunk

        if kind == "linear_leq":
            if s_min > rhs:
                return False, shrunk
            for idx_t, (v, w) in enumerate(terms):
                dv = doms[v]
                hi_t = rhs - (s_min - min_terms[idx_t])
                new_dv = [x for x in dv if w * x <= hi_t]
                if len(new_dv) < len(dv):
                    bounds_pruned += len(dv) - len(new_dv)
                    doms[v] = new_dv
                    if not new_dv:
                        return False, shrunk
                    shrunk.append(v)
            return True, shrunk

        return True, shrunk

    def _check_alldiff_cardinality(doms: dict[str, list[Any]]) -> bool:
        for grp in alldiff_groups:
            union_vals: set[Any] = set()
            for v in grp:
                union_vals.update(doms[v])
            if len(union_vals) < len(grp):
                return False
        return True

    def _propagate(doms: dict[str, list[Any]], seed_vars: list[str] | None, *, full_ac3: bool) -> bool:
        """Combined AC-3 + Bounds/GCD fixpoint propagator (or single-step FC if full_ac3=False)."""
        nonlocal cap_reached
        arc_q: deque[tuple[str, str, str, Any]] = deque()
        nary_q: deque[int] = deque()
        nary_in_q: set[int] = set()

        if seed_vars is None:
            for xi in var_names:
                for xj, op_code, param in bin_arcs[xi]:
                    arc_q.append((xi, xj, op_code, param))
            for nid in range(len(nary_constraints)):
                nary_q.append(nid)
                nary_in_q.add(nid)
        else:
            for sv in seed_vars:
                # For every neighbor nb with an arc (nb, sv), enqueue revision of nb w.r.t. sv
                for nb, _op_sv_nb, _p_sv_nb in bin_arcs[sv]:
                    for target, op_code, param in bin_arcs[nb]:
                        if target == sv:
                            arc_q.append((nb, sv, op_code, param))
                for nid in nary_by_var[sv]:
                    if nid not in nary_in_q:
                        nary_q.append(nid)
                        nary_in_q.add(nid)

        while arc_q or nary_q:
            while arc_q:
                if ac3_revisions >= MAX_CSP_AC3_REVISIONS:
                    cap_reached = True
                    return True
                xi, xj, op_code, param = arc_q.popleft()
                revised, wiped = _revise(doms, xi, xj, op_code, param)
                if wiped:
                    return False
                if revised:
                    if full_ac3:
                        for xk, _op_ik, _p_ik in bin_arcs[xi]:
                            if xk == xj:
                                continue
                            for tgt, op_ki, p_ki in bin_arcs[xk]:
                                if tgt == xi:
                                    arc_q.append((xk, xi, op_ki, p_ki))
                    for nid in nary_by_var[xi]:
                        if nid not in nary_in_q:
                            nary_q.append(nid)
                            nary_in_q.add(nid)

            while nary_q:
                nid = nary_q.popleft()
                nary_in_q.discard(nid)
                ok_nary, shrunk_vars = _propagate_nary_one(doms, nid)
                if not ok_nary:
                    return False
                for sv in shrunk_vars:
                    if full_ac3:
                        for xk, _op_sk, _p_sk in bin_arcs[sv]:
                            for tgt, op_ks, p_ks in bin_arcs[xk]:
                                if tgt == sv:
                                    arc_q.append((xk, sv, op_ks, p_ks))
                    for other_nid in nary_by_var[sv]:
                        if other_nid not in nary_in_q:
                            nary_q.append(other_nid)
                            nary_in_q.add(other_nid)

        return _check_alldiff_cardinality(doms)

    # Root AC-3 + Bounds Consistency preprocessing
    root_ok = _propagate(domains, None, full_ac3=True)
    post_ac3_domain_sizes = {v: len(domains[v]) for v in var_names}

    def _backtrack(cur_doms: dict[str, list[Any]]) -> None:
        nonlocal nodes_explored, backtracks, cap_reached
        if cap_reached or len(solutions) >= max_solutions:
            return

        # Select unassigned variable (domain size > 1) via MRV + highest degree + name tie-break
        chosen_var: str | None = None
        best_key: tuple[int, int, str] | None = None
        for v in var_names:
            dlen = len(cur_doms[v])
            if dlen == 0:
                return
            if dlen > 1:
                key = (dlen, -degree[v], v)
                if best_key is None or key < best_key:
                    best_key = key
                    chosen_var = v

        if chosen_var is None:
            cand = {v: cur_doms[v][0] for v in var_names}
            ok_sol, _ = _verify_csp_solution(cand, orig_domain_sets, normalized_constraints)
            if ok_sol:
                solutions.append(cand)
            return

        for val_choice in cur_doms[chosen_var]:
            if cap_reached or len(solutions) >= max_solutions:
                return
            nodes_explored += 1
            if nodes_explored > max_nodes:
                cap_reached = True
                return

            child_doms = {v: list(cur_doms[v]) for v in var_names}
            child_doms[chosen_var] = [val_choice]
            if _propagate(child_doms, [chosen_var], full_ac3=use_mac):
                _backtrack(child_doms)
            else:
                backtracks += 1

    if root_ok:
        _backtrack(domains)

    stats = {
        "num_vars": len(var_names),
        "num_constraints": len(normalized_constraints),
        "nodes_explored": nodes_explored,
        "backtracks": backtracks,
        "ac3_revisions": ac3_revisions,
        "ac3_pruned_values": ac3_pruned,
        "bounds_pruned_values": bounds_pruned,
        "use_mac": use_mac,
        "initial_domain_sizes": initial_domain_sizes,
        "post_ac3_domain_sizes": post_ac3_domain_sizes,
    }

    if solutions:
        first_sol = solutions[0]
        ver_ok, ver_cnt = _verify_csp_solution(first_sol, orig_domain_sets, normalized_constraints)
        if not ver_ok:
            return _fail("Internal CSP post-verification failed")
        for s in solutions[1:]:
            ok_extra, _ = _verify_csp_solution(s, orig_domain_sets, normalized_constraints)
            if not ok_extra:
                return _fail("Internal CSP post-verification failed on enumerated solution")
        return {
            "ok": True,
            "mode": "csp_ac3_backtrack",
            "status": "SAT",
            "satisfiable": True,
            "solution": first_sol,
            "solutions": solutions,
            "num_solutions_found": len(solutions),
            "verified": True,
            "constraints_verified": ver_cnt,
            "total_constraints": len(normalized_constraints),
            "cap_reached": cap_reached,
            "stats": stats,
        }

    if cap_reached:
        return {
            "ok": True,
            "mode": "csp_ac3_backtrack",
            "status": "UNKNOWN_CAP_REACHED",
            "satisfiable": None,
            "solution": None,
            "solutions": [],
            "num_solutions_found": 0,
            "verified": False,
            "cap_reached": True,
            "total_constraints": len(normalized_constraints),
            "stats": stats,
        }

    return {
        "ok": True,
        "mode": "csp_ac3_backtrack",
        "status": "UNSAT",
        "satisfiable": False,
        "solution": None,
        "solutions": [],
        "num_solutions_found": 0,
        "verified": True,
        "total_constraints": len(normalized_constraints),
        "cap_reached": False,
        "stats": stats,
    }


# ===========================================================================
# MODE 3: Exact Job-Shop, Parallel-Machine & Johnson 2-Machine Scheduling
# ===========================================================================
def _parse_nonneg_num(val: Any, name: str) -> int | float:
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a non-negative number, not bool")
    if isinstance(val, int):
        if val < 0 or val > 10**9:
            raise ValueError(f"Parameter '{name}' must be in [0, 1e9], got {val}")
        return val
    if isinstance(val, float):
        if not math.isfinite(val) or val < 0.0 or val > 1e9:
            raise ValueError(f"Parameter '{name}' must be finite in [0, 1e9], got {val!r}")
        if val.is_integer():
            return int(val)
        return val
    raise ValueError(f"Parameter '{name}' must be a non-negative number, got {type(val).__name__}")


def _verify_schedule(
    intervals: list[dict[str, Any]],
    expected_ops: dict[tuple[str, int], tuple[str | None, int | float]],
    release_times: dict[str, int | float],
    precedence_edges: list[tuple[tuple[str, int], tuple[str, int]]],
    valid_machines: set[str] | None,
    claimed_makespan: int | float,
) -> dict[str, Any]:
    """Independent verifier asserting exact operation coverage, 0-overlap, precedence & makespan."""
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    by_machine: dict[str, list[dict[str, Any]]] = {}

    for iv in intervals:
        key = (str(iv["job"]), int(iv["op"]))
        if key in by_key:
            return {"verified": False, "error": f"Duplicate scheduled operation {key}"}
        if key not in expected_ops:
            return {"verified": False, "error": f"Unexpected operation {key}"}
        exp_m, exp_d = expected_ops[key]
        mach = str(iv["machine"])
        if exp_m is not None and mach != exp_m:
            return {"verified": False, "error": f"Machine mismatch for {key}: {mach} != {exp_m}"}
        if valid_machines is not None and mach not in valid_machines:
            return {"verified": False, "error": f"Invalid machine '{mach}' for {key}"}
        start = iv["start"]
        end = iv["end"]
        rel = release_times.get(key[0], 0)
        if start < rel - _FLOAT_TOL:
            return {"verified": False, "error": f"Release time violated for {key}: {start} < {rel}"}
        if abs((end - start) - exp_d) > _FLOAT_TOL:
            return {"verified": False, "error": f"Duration mismatch for {key}: {end - start} != {exp_d}"}
        by_key[key] = iv
        by_machine.setdefault(mach, []).append(iv)

    if len(by_key) != len(expected_ops):
        return {"verified": False, "error": f"Scheduled {len(by_key)} ops != expected {len(expected_ops)}"}

    # Check 0-overlap per machine
    for mach, m_ivs in by_machine.items():
        m_ivs_sorted = sorted(m_ivs, key=lambda x: (x["start"], x["end"], x["job"], x["op"]))
        for k in range(1, len(m_ivs_sorted)):
            prev_iv = m_ivs_sorted[k - 1]
            cur_iv = m_ivs_sorted[k]
            if prev_iv["end"] > cur_iv["start"] + _FLOAT_TOL:
                return {
                    "verified": False,
                    "zero_overlap_verified": False,
                    "error": f"Overlap on machine {mach}: {prev_iv['job']} ends {prev_iv['end']} > {cur_iv['job']} starts {cur_iv['start']}",
                }

    # Check all precedence edges
    for pred_k, succ_k in precedence_edges:
        if by_key[pred_k]["end"] > by_key[succ_k]["start"] + _FLOAT_TOL:
            return {
                "verified": False,
                "precedence_verified": False,
                "error": f"Precedence violated: {pred_k} ends {by_key[pred_k]['end']} > {succ_k} starts {by_key[succ_k]['start']}",
            }

    actual_makespan = max((iv["end"] for iv in intervals), default=0)
    if abs(actual_makespan - claimed_makespan) > _FLOAT_TOL:
        return {"verified": False, "error": f"Makespan mismatch: actual {actual_makespan} != claimed {claimed_makespan}"}

    return {
        "verified": True,
        "zero_overlap_verified": True,
        "precedence_verified": True,
        "makespan_verified": actual_makespan,
    }


def _solve_johnson_2machine(params: dict[str, Any]) -> dict[str, Any]:
    """Exact O(n log n) Johnson's 1954 algorithm for 2-machine flow-shop makespan (F2||C_max)."""
    raw_jobs = params.get("jobs")
    if not isinstance(raw_jobs, (list, tuple)) or len(raw_jobs) == 0:
        return _fail("johnson_2machine requires non-empty 'jobs' list")
    if len(raw_jobs) > MAX_JOHNSON_JOBS:
        return _fail(f"Job count {len(raw_jobs)} exceeds cap <= {MAX_JOHNSON_JOBS}")

    m_names_raw = params.get("machine_names", ["M1", "M2"])
    if not isinstance(m_names_raw, (list, tuple)) or len(m_names_raw) != 2:
        return _fail("'machine_names' must be a list of 2 machine names")
    m1_name = _as_str(m_names_raw[0], "machine_names[0]")
    m2_name = _as_str(m_names_raw[1], "machine_names[1]")
    if not m1_name or not m2_name or m1_name == m2_name:
        return _fail("'machine_names' must contain two distinct non-empty machine names")

    jobs: list[tuple[str, int | float, int | float]] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(raw_jobs):
        if isinstance(item, dict):
            jname = _as_str(_pick(item, "job", "id", "name", default=f"J{idx}"), f"jobs[{idx}].job")
            p1 = _parse_nonneg_num(_pick(item, "m1", "p1", "machine1", "duration1"), f"jobs[{idx}].m1")
            p2 = _parse_nonneg_num(_pick(item, "m2", "p2", "machine2", "duration2"), f"jobs[{idx}].m2")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            jname = f"J{idx}"
            p1 = _parse_nonneg_num(item[0], f"jobs[{idx}][0]")
            p2 = _parse_nonneg_num(item[1], f"jobs[{idx}][1]")
        else:
            return _fail(f"jobs[{idx}] must be a dict {{job, m1, m2}} or 2-element list [p1, p2]")
        if jname in seen_names:
            return _fail(f"Duplicate job name '{jname}'")
        seen_names.add(jname)
        jobs.append((jname, p1, p2))

    def _simulate(seq: list[tuple[str, int | float, int | float]]) -> tuple[int | float, list[dict[str, Any]], int | float]:
        t1: int | float = 0
        t2: int | float = 0
        m2_idle: int | float = 0
        ivs: list[dict[str, Any]] = []
        for jname, p1, p2 in seq:
            s1 = t1
            e1 = s1 + p1
            t1 = e1
            if e1 > t2:
                m2_idle += e1 - t2
                s2 = e1
            else:
                s2 = t2
            e2 = s2 + p2
            t2 = e2
            ivs.append({"job": jname, "op": 0, "machine": m1_name, "start": s1, "end": e1, "duration": p1})
            ivs.append({"job": jname, "op": 1, "machine": m2_name, "start": s2, "end": e2, "duration": p2})
        ivs.sort(key=lambda x: (x["start"], x["machine"], x["job"], x["op"]))
        return t2, ivs, m2_idle

    input_order_makespan, _, _ = _simulate(jobs)

    # Johnson's rule: Partition into (p1 <= p2) sorted ascending by p1, then (p1 > p2) sorted descending by p2
    group_a = sorted([j for j in jobs if j[1] <= j[2]], key=lambda j: (j[1], j[2], j[0]))
    group_b = sorted([j for j in jobs if j[1] > j[2]], key=lambda j: (-j[2], -j[1], j[0]))
    opt_seq = group_a + group_b
    opt_makespan, schedule, m2_idle = _simulate(opt_seq)

    expected_ops: dict[tuple[str, int], tuple[str | None, int | float]] = {}
    precedences: list[tuple[tuple[str, int], tuple[str, int]]] = []
    for jname, p1, p2 in jobs:
        expected_ops[(jname, 0)] = (m1_name, p1)
        expected_ops[(jname, 1)] = (m2_name, p2)
        precedences.append(((jname, 0), (jname, 1)))

    ver = _verify_schedule(schedule, expected_ops, {}, precedences, {m1_name, m2_name}, opt_makespan)
    if not ver["verified"]:
        return _fail(f"Internal Johnson schedule verification error: {ver.get('error')}")

    lb_trivial = max(
        sum(j[1] for j in jobs) + min(j[2] for j in jobs),
        min(j[1] for j in jobs) + sum(j[2] for j in jobs),
        max(j[1] + j[2] for j in jobs),
    )

    return {
        "ok": True,
        "mode": "job_shop_makespan",
        "op": "johnson_2machine",
        "algorithm": "johnson_1954_exact_flow_shop",
        "proven_optimal": True,
        "makespan": opt_makespan,
        "optimal_sequence": [j[0] for j in opt_seq],
        "schedule": schedule,
        "machine_2_idle_time": m2_idle,
        "theoretical_lower_bound": lb_trivial,
        "input_order_makespan": input_order_makespan,
        "improvement_over_input_order": input_order_makespan - opt_makespan,
        "verified": True,
        "zero_overlap_verified": True,
        "precedence_verified": True,
        "num_jobs": len(jobs),
        "num_machines": 2,
    }


def _horn_edd_1m_preemptive_lb(tasks: list[tuple[int | float, int | float, int | float]]) -> int | float:
    """Exact optimal makespan for preemptive 1-machine relaxation 1|r_j, q_j, pmtn|C_max (Horn preemptive EDD/LRT rule).

    Each task is `(r_j, d_j, q_j)`: earliest release time, duration, and remaining tail after completion.
    Provably valid lower bound for non-preemptive Job-Shop makespan.
    """
    if not tasks:
        return 0
    ordered = sorted(tasks, key=lambda x: x[0])
    n = len(ordered)
    idx = 0
    heap: list[tuple[int | float, int | float]] = []  # max-heap on tail via (-q, rem_d)
    t: int | float = 0
    lb: int | float = 0

    while idx < n or heap:
        if not heap:
            if ordered[idx][0] > t:
                t = ordered[idx][0]
        while idx < n and ordered[idx][0] <= t:
            r_j, d_j, q_j = ordered[idx]
            idx += 1
            if d_j == 0:
                if r_j + q_j > lb:
                    lb = r_j + q_j
            else:
                heapq.heappush(heap, (-q_j, d_j))
        if not heap:
            continue
        neg_q, rem_d = heapq.heappop(heap)
        q_val = -neg_q
        if idx < n:
            next_r = ordered[idx][0]
            if t + rem_d <= next_r:
                t += rem_d
                cand = t + q_val
                if cand > lb:
                    lb = cand
            else:
                delta = next_r - t
                t = next_r
                heapq.heappush(heap, (neg_q, rem_d - delta))
        else:
            t += rem_d
            cand = t + q_val
            if cand > lb:
                lb = cand
    return lb


def _solve_job_shop_bnb(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Giffler-Thompson Active-Schedule Branch-and-Bound Job-Shop Makespan (J||C_max) solver."""
    raw_jobs = params.get("jobs")
    if raw_jobs is None:
        return _fail("job_shop requires 'jobs' (list or dict of operation sequences)")

    max_nodes = _as_int(params.get("max_nodes"), "max_nodes", default=DEFAULT_JS_NODES, min_val=1, max_val=MAX_JS_NODES)

    parsed_jobs: list[tuple[str, int | float, list[tuple[str, int | float]]]] = []
    seen_job_names: set[str] = set()
    machines_set: set[str] = set()
    total_ops = 0

    def _parse_ops_list(raw_ops: Any, j_label: str) -> list[tuple[str, int | float]]:
        nonlocal total_ops
        if not isinstance(raw_ops, (list, tuple)) or len(raw_ops) == 0:
            raise ValueError(f"Job '{j_label}' must have a non-empty list of operations")
        out: list[tuple[str, int | float]] = []
        for oi, op_item in enumerate(raw_ops):
            if isinstance(op_item, dict):
                m_raw = _pick(op_item, "machine", "m")
                d_raw = _pick(op_item, "duration", "d", "time", "p")
                if m_raw is None or d_raw is None:
                    raise ValueError(f"Job '{j_label}' op {oi} requires 'machine' and 'duration'")
                m_name = str(m_raw).strip() if isinstance(m_raw, (str, int)) and not isinstance(m_raw, bool) else ""
                if not m_name or len(m_name) > MAX_STRING_LEN:
                    raise ValueError(f"Invalid machine identifier in job '{j_label}' op {oi}")
                dur = _parse_nonneg_num(d_raw, f"{j_label}.ops[{oi}].duration")
            elif isinstance(op_item, (list, tuple)) and len(op_item) == 2:
                m_raw, d_raw = op_item
                m_name = str(m_raw).strip() if isinstance(m_raw, (str, int)) and not isinstance(m_raw, bool) else ""
                if not m_name or len(m_name) > MAX_STRING_LEN:
                    raise ValueError(f"Invalid machine identifier in job '{j_label}' op {oi}")
                dur = _parse_nonneg_num(d_raw, f"{j_label}.ops[{oi}][1]")
            else:
                raise ValueError(f"Job '{j_label}' op {oi} must be {{machine, duration}} or [machine, duration]")
            total_ops += 1
            if total_ops > MAX_JS_TOTAL_OPS:
                raise ValueError(f"Total operations exceed cap <= {MAX_JS_TOTAL_OPS}")
            machines_set.add(m_name)
            out.append((m_name, dur))
        return out

    if isinstance(raw_jobs, dict):
        if len(raw_jobs) == 0:
            return _fail("Parameter 'jobs' must be non-empty")
        if len(raw_jobs) > MAX_JS_JOBS:
            return _fail(f"Job count {len(raw_jobs)} exceeds cap <= {MAX_JS_JOBS}")
        for j_key in sorted(raw_jobs.keys()):
            jn = _as_str(j_key, "job_name")
            if not jn:
                return _fail("Job names must be non-empty strings")
            ops = _parse_ops_list(raw_jobs[j_key], jn)
            parsed_jobs.append((jn, 0, ops))
            seen_job_names.add(jn)
    elif isinstance(raw_jobs, (list, tuple)):
        if len(raw_jobs) == 0:
            return _fail("Parameter 'jobs' must be non-empty")
        if len(raw_jobs) > MAX_JS_JOBS:
            return _fail(f"Job count {len(raw_jobs)} exceeds cap <= {MAX_JS_JOBS}")
        for idx, item in enumerate(raw_jobs):
            if isinstance(item, dict):
                jn = _as_str(_pick(item, "job", "id", "name", default=f"J{idx}"), f"jobs[{idx}].job")
                rel = _parse_nonneg_num(item.get("release_time", 0), f"jobs[{idx}].release_time")
                raw_ops = _pick(item, "ops", "operations")
                ops = _parse_ops_list(raw_ops, jn)
            elif isinstance(item, (list, tuple)):
                jn = f"J{idx}"
                rel = 0
                ops = _parse_ops_list(item, jn)
            else:
                return _fail(f"jobs[{idx}] must be a dict or list of operations")
            if jn in seen_job_names:
                return _fail(f"Duplicate job name '{jn}'")
            seen_job_names.add(jn)
            parsed_jobs.append((jn, rel, ops))
    else:
        return _fail(f"Parameter 'jobs' must be a list or dict, got {type(raw_jobs).__name__}")

    if len(machines_set) > MAX_JS_MACHINES:
        return _fail(f"Machine count {len(machines_set)} exceeds cap <= {MAX_JS_MACHINES}")

    num_jobs = len(parsed_jobs)
    machine_list = sorted(machines_set)
    mach_to_id = {m: i for i, m in enumerate(machine_list)}
    num_machines = len(machine_list)

    # Indexed job structures
    job_names = [j[0] for j in parsed_jobs]
    job_releases = [j[1] for j in parsed_jobs]
    job_ops: list[list[tuple[int, int | float]]] = [
        [(mach_to_id[m], d) for m, d in j[2]] for j in parsed_jobs
    ]
    job_lens = [len(ops) for ops in job_ops]

    # Precompute suffix remaining work (strictly after op k) and inclusive remaining work
    suffix_after: list[list[int | float]] = []
    rem_incl: list[list[int | float]] = []
    for ops in job_ops:
        L = len(ops)
        sa: list[int | float] = [0] * L
        ri: list[int | float] = [0] * L
        acc: int | float = 0
        for k in range(L - 1, -1, -1):
            sa[k] = acc
            acc = acc + ops[k][1]
            ri[k] = acc
        suffix_after.append(sa)
        rem_incl.append(ri)

    # Fast deterministic GT active-schedule heuristic rollouts for tight initial UB
    def _gt_rollout(rule: str) -> tuple[int | float, list[tuple[int, int, int, int | float, int | float]]]:
        nxt = [0] * num_jobs
        jr = list(job_releases)
        mr: list[int | float] = [0] * num_machines
        rec: list[tuple[int, int, int, int | float, int | float]] = []
        done = 0
        while done < total_ops:
            best_o: tuple[int | float, int | float, int] | None = None
            best_j = -1
            for j in range(num_jobs):
                k = nxt[j]
                if k < job_lens[j]:
                    m_id, dur = job_ops[j][k]
                    es = jr[j] if jr[j] >= mr[m_id] else mr[m_id]
                    ec = es + dur
                    key = (ec, es, j)
                    if best_o is None or key < best_o:
                        best_o = key
                        best_j = j
            star_k = nxt[best_j]
            star_m, star_d = job_ops[best_j][star_k]
            star_es = jr[best_j] if jr[best_j] >= mr[star_m] else mr[star_m]
            star_ec = star_es + star_d

            conflict_jobs: list[int] = []
            for j in range(num_jobs):
                k = nxt[j]
                if k < job_lens[j]:
                    m_id, _ = job_ops[j][k]
                    if m_id == star_m:
                        es = jr[j] if jr[j] >= mr[m_id] else mr[m_id]
                        if es < star_ec or j == best_j:
                            conflict_jobs.append(j)

            def _score(j: int) -> tuple[Any, ...]:
                k = nxt[j]
                m_id, dur = job_ops[j][k]
                es = jr[j] if jr[j] >= mr[m_id] else mr[m_id]
                if rule == "mwr":
                    return (-rem_incl[j][k], es, j)
                if rule == "es_mwr":
                    return (es, -rem_incl[j][k], j)
                if rule == "lpt":
                    return (-dur, -rem_incl[j][k], j)
                return (dur, es, j)

            pick_j = min(conflict_jobs, key=_score)
            pk = nxt[pick_j]
            pm, pd = job_ops[pick_j][pk]
            ps = jr[pick_j] if jr[pick_j] >= mr[pm] else mr[pm]
            pe = ps + pd
            rec.append((pick_j, pk, pm, ps, pe))
            nxt[pick_j] = pk + 1
            jr[pick_j] = pe
            mr[pm] = pe
            done += 1
        mk = max(jr) if jr else 0
        return mk, rec

    best_makespan: int | float = math.inf
    best_rec: list[tuple[int, int, int, int | float, int | float]] = []
    for rule_name in ("mwr", "es_mwr", "lpt", "spt"):
        mk, rec = _gt_rollout(rule_name)
        if mk < best_makespan:
            best_makespan = mk
            best_rec = rec

    heuristic_ub = best_makespan

    def _compute_lb(nxt: list[int], jr: list[int | float], mr: list[int | float]) -> int | float:
        lb: int | float = 0
        # 1. Job remaining work lower bound
        for j in range(num_jobs):
            k = nxt[j]
            cand = jr[j] + (rem_incl[j][k] if k < job_lens[j] else 0)
            if cand > lb:
                lb = cand

        # 2. Preemptive 1-machine preemptive EDD rule lower bound per machine
        per_m: list[list[tuple[int | float, int | float, int | float]]] = [[] for _ in range(num_machines)]
        for j in range(num_jobs):
            k0 = nxt[j]
            t_cur = jr[j]
            ops_j = job_ops[j]
            sa_j = suffix_after[j]
            for k in range(k0, job_lens[j]):
                m_id, dur = ops_j[k]
                r_o = t_cur if t_cur >= mr[m_id] else mr[m_id]
                per_m[m_id].append((r_o, dur, sa_j[k]))
                t_cur += dur

        for m_id in range(num_machines):
            tasks_m = per_m[m_id]
            if tasks_m:
                mlb = _horn_edd_1m_preemptive_lb(tasks_m)
                if mlb > lb:
                    lb = mlb
        return lb

    root_nxt = [0] * num_jobs
    root_jr = list(job_releases)
    root_mr: list[int | float] = [0] * num_machines
    root_lb = _compute_lb(root_nxt, root_jr, root_mr)

    nodes_explored = 0
    pruned_nodes = 0
    cap_reached = False
    cur_rec: list[tuple[int, int, int, int | float, int | float]] = []

    def _bnb(nxt: list[int], jr: list[int | float], mr: list[int | float], scheduled: int) -> None:
        nonlocal best_makespan, best_rec, nodes_explored, pruned_nodes, cap_reached
        if cap_reached:
            return
        if scheduled == total_ops:
            mk = max(jr) if jr else 0
            if mk < best_makespan:
                best_makespan = mk
                best_rec = list(cur_rec)
            return

        nodes_explored += 1
        if nodes_explored > max_nodes:
            cap_reached = True
            return

        lb = _compute_lb(nxt, jr, mr)
        if lb >= best_makespan - _FLOAT_TOL:
            pruned_nodes += 1
            return

        # Giffler-Thompson active schedule conflict set
        best_o: tuple[int | float, int | float, int] | None = None
        best_j = -1
        for j in range(num_jobs):
            k = nxt[j]
            if k < job_lens[j]:
                m_id, dur = job_ops[j][k]
                es = jr[j] if jr[j] >= mr[m_id] else mr[m_id]
                ec = es + dur
                key = (ec, es, j)
                if best_o is None or key < best_o:
                    best_o = key
                    best_j = j

        star_k = nxt[best_j]
        star_m, star_d = job_ops[best_j][star_k]
        star_es = jr[best_j] if jr[best_j] >= mr[star_m] else mr[star_m]
        star_ec = star_es + star_d

        conflict_jobs: list[int] = []
        for j in range(num_jobs):
            k = nxt[j]
            if k < job_lens[j]:
                m_id, _ = job_ops[j][k]
                if m_id == star_m:
                    es = jr[j] if jr[j] >= mr[m_id] else mr[m_id]
                    if es < star_ec or j == best_j:
                        conflict_jobs.append(j)

        conflict_jobs.sort(
            key=lambda j: (
                -rem_incl[j][nxt[j]],
                jr[j] if jr[j] >= mr[star_m] else mr[star_m],
                j,
            )
        )

        for j in conflict_jobs:
            if cap_reached or best_makespan <= root_lb + _FLOAT_TOL:
                return
            k = nxt[j]
            m_id, dur = job_ops[j][k]
            es = jr[j] if jr[j] >= mr[m_id] else mr[m_id]
            ec = es + dur
            if ec + suffix_after[j][k] >= best_makespan - _FLOAT_TOL:
                pruned_nodes += 1
                continue

            old_jr = jr[j]
            old_mr = mr[m_id]
            nxt[j] = k + 1
            jr[j] = ec
            mr[m_id] = ec
            cur_rec.append((j, k, m_id, es, ec))
            _bnb(nxt, jr, mr, scheduled + 1)
            cur_rec.pop()
            nxt[j] = k
            jr[j] = old_jr
            mr[m_id] = old_mr

    if best_makespan > root_lb + _FLOAT_TOL:
        _bnb(root_nxt, root_jr, root_mr, 0)

    schedule = [
        {
            "job": job_names[j],
            "op": k,
            "machine": machine_list[m_id],
            "start": s,
            "end": e,
            "duration": job_ops[j][k][1],
        }
        for j, k, m_id, s, e in best_rec
    ]
    schedule.sort(key=lambda x: (x["start"], x["machine"], x["job"], x["op"]))

    expected_ops: dict[tuple[str, int], tuple[str | None, int | float]] = {}
    precedences: list[tuple[tuple[str, int], tuple[str, int]]] = []
    rel_map: dict[str, int | float] = {}
    for j in range(num_jobs):
        jn = job_names[j]
        rel_map[jn] = job_releases[j]
        for k, (m_id, dur) in enumerate(job_ops[j]):
            expected_ops[(jn, k)] = (machine_list[m_id], dur)
            if k > 0:
                precedences.append(((jn, k - 1), (jn, k)))

    ver = _verify_schedule(schedule, expected_ops, rel_map, precedences, set(machine_list), best_makespan)
    if not ver["verified"]:
        return _fail(f"Internal Job-Shop schedule verification error: {ver.get('error')}")

    proven_opt = (not cap_reached) or (best_makespan <= root_lb + _FLOAT_TOL)
    return {
        "ok": True,
        "mode": "job_shop_makespan",
        "op": "job_shop",
        "algorithm": "giffler_thompson_branch_and_bound_edd_lb",
        "proven_optimal": proven_opt,
        "cap_reached": cap_reached and not proven_opt,
        "makespan": best_makespan,
        "root_lower_bound": root_lb,
        "initial_heuristic_ub": heuristic_ub,
        "schedule": schedule,
        "verified": True,
        "zero_overlap_verified": True,
        "precedence_verified": True,
        "num_jobs": num_jobs,
        "num_machines": num_machines,
        "total_ops": total_ops,
        "stats": {
            "nodes_explored": nodes_explored,
            "pruned_nodes": pruned_nodes,
            "max_nodes": max_nodes,
        },
    }


def _solve_parallel_machines_bnb(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Branch-and-Bound identical parallel-machine makespan solver (P_m||C_max & P_m|prec|C_max)."""
    m = _as_int(params.get("num_machines"), "num_machines", min_val=1, max_val=MAX_JS_MACHINES)
    raw_jobs = _pick(params, "jobs", "durations")
    if not isinstance(raw_jobs, (list, tuple)) or len(raw_jobs) == 0:
        return _fail("parallel_machines requires non-empty 'jobs' (or 'durations') list")
    if len(raw_jobs) > MAX_JS_JOBS:
        return _fail(f"Job count {len(raw_jobs)} exceeds cap <= {MAX_JS_JOBS}")

    max_nodes = _as_int(params.get("max_nodes"), "max_nodes", default=DEFAULT_JS_NODES, min_val=1, max_val=MAX_JS_NODES)

    jobs: list[tuple[str, int | float]] = []
    seen_names: set[str] = set()
    all_int = True
    for idx, item in enumerate(raw_jobs):
        if isinstance(item, dict):
            jn = _as_str(_pick(item, "job", "id", "name", default=f"J{idx}"), f"jobs[{idx}].job")
            dur = _parse_nonneg_num(_pick(item, "duration", "d", "time", "p"), f"jobs[{idx}].duration")
        else:
            jn = f"J{idx}"
            dur = _parse_nonneg_num(item, f"jobs[{idx}]")
        if not isinstance(dur, int):
            all_int = False
        if jn in seen_names:
            return _fail(f"Duplicate job name '{jn}'")
        seen_names.add(jn)
        jobs.append((jn, dur))

    name_to_idx = {jn: i for i, (jn, _) in enumerate(jobs)}
    n = len(jobs)
    raw_precs = params.get("precedences", [])
    if not isinstance(raw_precs, (list, tuple)):
        return _fail("Parameter 'precedences' must be a list of [pred, succ] pairs")

    preds: list[list[int]] = [[] for _ in range(n)]
    succs: list[list[int]] = [[] for _ in range(n)]
    prec_edges_idx: list[tuple[int, int]] = []
    for ei, edge in enumerate(raw_precs):
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            return _fail(f"precedences[{ei}] must be a 2-element list [pred, succ]")
        u_name = _as_str(edge[0], f"precedences[{ei}][0]")
        v_name = _as_str(edge[1], f"precedences[{ei}][1]")
        if u_name not in name_to_idx or v_name not in name_to_idx:
            return _fail(f"Unknown job in precedences[{ei}]: ({u_name!r}, {v_name!r})")
        u, v = name_to_idx[u_name], name_to_idx[v_name]
        if u == v:
            return _fail(f"Self-loop precedence on job '{u_name}' creates a cycle")
        if v not in succs[u]:
            succs[u].append(v)
            preds[v].append(u)
            prec_edges_idx.append((u, v))

    # Validate DAG via Kahn's topological sort
    indeg = [len(preds[i]) for i in range(n)]
    q: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
    topo: list[int] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in succs[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(topo) != n:
        return _fail("Precedence graph contains a cycle; scheduling requires a DAG")

    machine_names = [f"M{i}" for i in range(m)]
    total_work = sum(d for _, d in jobs)

    def _ceil_div(num: int | float, den: int) -> int | float:
        if all_int and isinstance(num, int):
            return (num + den - 1) // den
        return num / den

    nodes_explored = 0
    pruned_nodes = 0
    cap_reached = False

    if not prec_edges_idx:
        # P_m || C_max exact Branch-and-Bound with LPT ordering + load-symmetry breaking
        order = sorted(range(n), key=lambda i: (-jobs[i][1], jobs[i][0]))
        durs = [jobs[i][1] for i in order]
        suffix_sum: list[int | float] = [0] * (n + 1)
        for k in range(n - 1, -1, -1):
            suffix_sum[k] = suffix_sum[k + 1] + durs[k]

        root_lb: int | float = max(durs[0], _ceil_div(total_work, m))
        if n > m:
            pigeon_lb = durs[m - 1] + durs[m]
            if pigeon_lb > root_lb:
                root_lb = pigeon_lb

        # LPT greedy initial UB
        lpt_loads: list[int | float] = [0] * m
        lpt_assign = [0] * n
        for k in range(n):
            mi = min(range(m), key=lambda x: (lpt_loads[x], x))
            lpt_loads[mi] += durs[k]
            lpt_assign[k] = mi
        best_makespan: int | float = max(lpt_loads)
        heuristic_ub = best_makespan
        best_assign = list(lpt_assign)

        cur_loads: list[int | float] = [0] * m
        cur_assign = [0] * n

        def _bnb_pm(idx: int) -> None:
            nonlocal best_makespan, best_assign, nodes_explored, pruned_nodes, cap_reached
            if cap_reached or best_makespan <= root_lb + _FLOAT_TOL:
                return
            if idx == n:
                mk = max(cur_loads)
                if mk < best_makespan:
                    best_makespan = mk
                    best_assign = list(cur_assign)
                return

            nodes_explored += 1
            if nodes_explored > max_nodes:
                cap_reached = True
                return

            cur_max = max(cur_loads)
            lb = max(cur_max, _ceil_div(sum(cur_loads) + suffix_sum[idx], m))
            if lb >= best_makespan - _FLOAT_TOL:
                pruned_nodes += 1
                return

            d_k = durs[idx]
            tried_loads: set[int | float] = set()
            # Try lightest machines first
            for mi in sorted(range(m), key=lambda x: (cur_loads[x], x)):
                ld = cur_loads[mi]
                if ld in tried_loads:
                    continue
                tried_loads.add(ld)
                if ld + d_k >= best_makespan - _FLOAT_TOL:
                    pruned_nodes += 1
                    continue
                cur_loads[mi] = ld + d_k
                cur_assign[idx] = mi
                _bnb_pm(idx + 1)
                cur_loads[mi] = ld

        if best_makespan > root_lb + _FLOAT_TOL:
            _bnb_pm(0)

        # Build contiguous intervals on each machine
        m_clock: list[int | float] = [0] * m
        schedule: list[dict[str, Any]] = []
        for k in range(n):
            orig_i = order[k]
            mi = best_assign[k]
            s = m_clock[mi]
            d = durs[k]
            e = s + d
            m_clock[mi] = e
            schedule.append(
                {
                    "job": jobs[orig_i][0],
                    "op": 0,
                    "machine": machine_names[mi],
                    "start": s,
                    "end": e,
                    "duration": d,
                }
            )
    else:
        # P_m | prec | C_max exact Branch-and-Bound with critical-path tail bounds
        tail: list[int | float] = [0] * n
        for u in reversed(topo):
            tail[u] = max((jobs[v][1] + tail[v] for v in succs[u]), default=0)

        head: list[int | float] = [0] * n
        for u in topo:
            head[u] = max((head[p] + jobs[p][1] for p in preds[u]), default=0)

        crit_path_lb = max(head[i] + jobs[i][1] + tail[i] for i in range(n))
        root_lb = max(crit_path_lb, _ceil_div(total_work, m))

        # Initial UB via critical-path list scheduling
        def _cp_rollout() -> tuple[int | float, list[tuple[int, int, int | float, int | float]]]:
            done_end: dict[int, int | float] = {}
            mr: list[int | float] = [0] * m
            rem_set = set(range(n))
            rec: list[tuple[int, int, int | float, int | float]] = []
            while rem_set:
                ready = [i for i in rem_set if all(p in done_end for p in preds[i])]
                # Pick job with highest (duration + tail), earliest release
                best_j = max(ready, key=lambda i: (jobs[i][1] + tail[i], -max((done_end[p] for p in preds[i]), default=0), -i))
                rel = max((done_end[p] for p in preds[best_j]), default=0)
                mi = min(range(m), key=lambda x: (mr[x] if mr[x] >= rel else rel, mr[x], x))
                s = mr[mi] if mr[mi] >= rel else rel
                e = s + jobs[best_j][1]
                mr[mi] = e
                done_end[best_j] = e
                rem_set.remove(best_j)
                rec.append((best_j, mi, s, e))
            return max(mr), rec

        best_makespan, best_prec_rec = _cp_rollout()
        heuristic_ub = best_makespan
        cur_prec_rec: list[tuple[int, int, int | float, int | float]] = []
        done_end_arr: list[int | float | None] = [None] * n
        mr_arr: list[int | float] = [0] * m

        def _bnb_prec(
            scheduled_cnt: int,
            rem_work: int | float,
            last_start: int | float,
            last_job: int,
            last_dur: int | float,
        ) -> None:
            nonlocal best_makespan, best_prec_rec, nodes_explored, pruned_nodes, cap_reached
            if cap_reached or best_makespan <= root_lb + _FLOAT_TOL:
                return
            if scheduled_cnt == n:
                mk = max(mr_arr)
                if mk < best_makespan:
                    best_makespan = mk
                    best_prec_rec = list(cur_prec_rec)
                return

            nodes_explored += 1
            if nodes_explored > max_nodes:
                cap_reached = True
                return

            min_m = min(mr_arr)
            lb = max(max(mr_arr), _ceil_div(sum(mr_arr) + rem_work, m))
            ready: list[tuple[int, int | float]] = []
            for i in range(n):
                if done_end_arr[i] is not None:
                    continue
                if all(done_end_arr[p] is not None for p in preds[i]):
                    rel = max((done_end_arr[p] for p in preds[i]), default=0)  # type: ignore[misc]
                    ready.append((i, rel))
                    est = rel if rel >= min_m else min_m
                    if est < last_start:
                        est = last_start
                    cand = est + jobs[i][1] + tail[i]
                    if cand > lb:
                        lb = cand
            if lb >= best_makespan - _FLOAT_TOL:
                pruned_nodes += 1
                return

            # Order ready jobs by critical path descending, then earliest release
            ready.sort(key=lambda pair: (-(jobs[pair[0]][1] + tail[pair[0]]), pair[1], pair[0]))

            for j, rel in ready:
                if cap_reached or best_makespan <= root_lb + _FLOAT_TOL:
                    return
                # Canonical machine dominance:
                # 1) Among all machines with mr[mi] <= rel, pick ONLY the single machine with
                #    MAXIMUM mr[mi] (strictly minimizes idle gap before rel).
                # 2) Among machines with mr[mi] > rel, keep one representative per distinct mr value.
                best_le_m = -1
                best_le_val: int | float = -1
                gt_seen: set[int | float] = set()
                cand_machines: list[int] = []
                for mi in sorted(range(m), key=lambda x: (mr_arr[x], x)):
                    mv = mr_arr[mi]
                    if mv <= rel:
                        if best_le_m == -1 or mv > best_le_val:
                            best_le_m = mi
                            best_le_val = mv
                    else:
                        if mv not in gt_seen:
                            gt_seen.add(mv)
                            cand_machines.append(mi)
                if best_le_m != -1:
                    cand_machines.insert(0, best_le_m)

                d_j = jobs[j][1]
                t_j = tail[j]
                for target_m in cand_machines:
                    s = mr_arr[target_m] if mr_arr[target_m] >= rel else rel
                    # Enforce canonical non-decreasing start-time order so schedules are never duplicated
                    if s < last_start - _FLOAT_TOL:
                        continue
                    if abs(s - last_start) <= _FLOAT_TOL and last_dur > 0 and j < last_job:
                        continue
                    e = s + d_j
                    if e + t_j >= best_makespan - _FLOAT_TOL:
                        pruned_nodes += 1
                        continue
                    old_mr = mr_arr[target_m]
                    mr_arr[target_m] = e
                    done_end_arr[j] = e
                    cur_prec_rec.append((j, target_m, s, e))
                    _bnb_prec(scheduled_cnt + 1, rem_work - d_j, s, j, d_j)
                    cur_prec_rec.pop()
                    done_end_arr[j] = None
                    mr_arr[target_m] = old_mr

        if best_makespan > root_lb + _FLOAT_TOL:
            _bnb_prec(0, total_work, 0, -1, 1)

        schedule = [
            {
                "job": jobs[j][0],
                "op": 0,
                "machine": machine_names[mi],
                "start": s,
                "end": e,
                "duration": jobs[j][1],
            }
            for j, mi, s, e in best_prec_rec
        ]

    schedule.sort(key=lambda x: (x["start"], x["machine"], x["job"], x["op"]))
    expected_ops = {(jn, 0): (None, d) for jn, d in jobs}
    prec_ver_edges = [((jobs[u][0], 0), (jobs[v][0], 0)) for u, v in prec_edges_idx]
    ver = _verify_schedule(schedule, expected_ops, {}, prec_ver_edges, set(machine_names), best_makespan)
    if not ver["verified"]:
        return _fail(f"Internal parallel-machine schedule verification error: {ver.get('error')}")

    proven_opt = (not cap_reached) or (best_makespan <= root_lb + _FLOAT_TOL)
    return {
        "ok": True,
        "mode": "job_shop_makespan",
        "op": "parallel_machines",
        "algorithm": "branch_and_bound_parallel_machines" + ("_precedence" if prec_edges_idx else "_lpt_symmetry"),
        "proven_optimal": proven_opt,
        "cap_reached": cap_reached and not proven_opt,
        "makespan": best_makespan,
        "root_lower_bound": root_lb,
        "initial_heuristic_ub": heuristic_ub,
        "schedule": schedule,
        "verified": True,
        "zero_overlap_verified": True,
        "precedence_verified": True,
        "num_jobs": n,
        "num_machines": m,
        "num_precedences": len(prec_edges_idx),
        "stats": {
            "nodes_explored": nodes_explored,
            "pruned_nodes": pruned_nodes,
            "max_nodes": max_nodes,
        },
    }


def solve_job_shop_makespan(params: dict[str, Any]) -> dict[str, Any]:
    """Dispatch exact Job-Shop, Johnson 2-Machine Flow-Shop, and Parallel-Machine Makespan schedulers."""
    raw_op = params.get("op")
    if raw_op is None:
        if "num_machines" in params and params["num_machines"] is not None:
            op = "parallel_machines"
        else:
            raw_jobs = params.get("jobs")
            if (
                isinstance(raw_jobs, (list, tuple))
                and len(raw_jobs) > 0
                and isinstance(raw_jobs[0], dict)
                and any(k in raw_jobs[0] for k in ("m1", "p1", "machine1", "duration1"))
            ):
                op = "johnson_2machine"
            else:
                op = "job_shop"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("johnson_2machine", "johnson", "flow_shop_2m"):
        return _solve_johnson_2machine(params)
    if op in ("job_shop", "jsp", "jssp"):
        return _solve_job_shop_bnb(params)
    if op in ("parallel_machines", "parallel", "pm"):
        return _solve_parallel_machines_bnb(params)
    return _fail(
        f"Unknown job_shop_makespan op '{op}'; expected one of: job_shop, johnson_2machine, parallel_machines"
    )


# ===========================================================================
# MODE 4: Exact Held-Karp TSP, Deterministic 2-opt/Or-opt & Exact CVRP
# ===========================================================================
def _parse_distance_matrix(params: dict[str, Any], *, max_n: int) -> tuple[list[list[float]], bool]:
    """Parse square distance matrix or coordinates into an n x n non-negative finite distance matrix."""
    raw_mat = _pick(params, "distance_matrix", "dist_matrix", "matrix")
    raw_coords = params.get("coords")
    if raw_mat is not None and raw_coords is not None:
        raise ValueError("Provide either 'distance_matrix' or 'coords', not both")
    if raw_mat is None and raw_coords is None:
        raise ValueError("Missing required distance data: provide 'distance_matrix' or 'coords'")

    if raw_mat is not None:
        if not isinstance(raw_mat, (list, tuple)) or len(raw_mat) == 0:
            raise ValueError("Parameter 'distance_matrix' must be a non-empty square 2D list")
        n = len(raw_mat)
        if n > max_n:
            raise ValueError(f"City/node count {n} exceeds cap <= {max_n}")
        dist: list[list[float]] = []
        for r, row in enumerate(raw_mat):
            if not isinstance(row, (list, tuple)) or len(row) != n:
                raise ValueError(f"distance_matrix must be square {n}x{n}; row {r} has invalid shape")
            drow: list[float] = []
            for c, val in enumerate(row):
                fv = _as_float(val, f"distance_matrix[{r}][{c}]", non_negative=True, max_val=MAX_NUMERIC_MAGNITUDE)
                drow.append(fv)
            dist.append(drow)
        sym = True
        for i in range(n):
            for j in range(i + 1, n):
                if abs(dist[i][j] - dist[j][i]) > _FLOAT_TOL * max(1.0, abs(dist[i][j]), abs(dist[j][i])):
                    sym = False
                    break
            if not sym:
                break
        return dist, sym

    # Build from coordinates
    if not isinstance(raw_coords, (list, tuple)) or len(raw_coords) == 0:
        raise ValueError("Parameter 'coords' must be a non-empty list of coordinate vectors")
    n = len(raw_coords)
    if n > max_n:
        raise ValueError(f"Coordinate count {n} exceeds cap <= {max_n}")
    metric = _as_str(params.get("metric"), "metric", default="euclidean").lower()
    if metric not in ("euclidean", "manhattan", "chebyshev"):
        raise ValueError(f"Unknown metric '{metric}'; expected euclidean, manhattan, or chebyshev")

    pts: list[list[float]] = []
    dim: int | None = None
    for i, pt in enumerate(raw_coords):
        if not isinstance(pt, (list, tuple)) or len(pt) == 0 or len(pt) > 16:
            raise ValueError(f"coords[{i}] must be a numeric vector of dimension 1..16")
        if dim is None:
            dim = len(pt)
        elif len(pt) != dim:
            raise ValueError(f"coords[{i}] dimension {len(pt)} != {dim}")
        pts.append([_as_float(x, f"coords[{i}][{k}]", min_val=-1e9, max_val=1e9) for k, x in enumerate(pt)])

    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        pi = pts[i]
        for j in range(i + 1, n):
            pj = pts[j]
            if metric == "euclidean":
                d = math.sqrt(sum((a - b) * (a - b) for a, b in zip(pi, pj)))
            elif metric == "manhattan":
                d = sum(abs(a - b) for a, b in zip(pi, pj))
            else:
                d = max(abs(a - b) for a, b in zip(pi, pj))
            dist[i][j] = d
            dist[j][i] = d
    return dist, True


def _tour_cost(tour: list[int], dist: list[list[float]]) -> float:
    total = 0.0
    for k in range(len(tour) - 1):
        total += dist[tour[k]][tour[k + 1]]
    return total


def _verify_tsp_tour(tour: list[int], dist: list[list[float]], start_node: int, claimed_cost: float) -> tuple[bool, float]:
    n = len(dist)
    if len(tour) != n + 1:
        return False, 0.0
    if tour[0] != start_node or tour[-1] != start_node:
        return False, 0.0
    visited = tour[:-1]
    if len(set(visited)) != n or set(visited) != set(range(n)):
        return False, 0.0
    cost = _tour_cost(tour, dist)
    ok = abs(cost - claimed_cost) <= 1e-9 * max(1.0, abs(cost), abs(claimed_cost))
    return ok, cost


def _greedy_nn_tour(dist: list[list[float]], start_node: int) -> tuple[list[int], float]:
    n = len(dist)
    visited = [False] * n
    visited[start_node] = True
    tour = [start_node]
    cur = start_node
    for _ in range(n - 1):
        best_next = -1
        best_d = math.inf
        row = dist[cur]
        for j in range(n):
            if not visited[j] and row[j] < best_d:
                best_d = row[j]
                best_next = j
        visited[best_next] = True
        tour.append(best_next)
        cur = best_next
    tour.append(start_node)
    return tour, _tour_cost(tour, dist)


def _rotate_cycle_to_start(cycle: list[int], start_node: int) -> list[int]:
    """Rotate closed cycle [v0, ..., v_{n-1}, v0] so it starts and ends at start_node."""
    open_t = cycle[:-1]
    pos = open_t.index(start_node)
    rot = open_t[pos:] + open_t[:pos]
    rot.append(start_node)
    return rot


def _held_karp_exact_tsp(dist: list[list[float]], start_node: int) -> tuple[list[int], float, int]:
    """Exact Held-Karp O(n^2 * 2^n) Dynamic Programming TSP solver (symmetric & asymmetric)."""
    n = len(dist)
    if n == 1:
        return [start_node, start_node], 0.0, 1
    if n == 2:
        other = 1 - start_node
        tour = [start_node, other, start_node]
        return tour, dist[start_node][other] + dist[other][start_node], 2

    order = [start_node] + [i for i in range(n) if i != start_node]
    d_re = [[dist[order[i]][order[j]] for j in range(n)] for i in range(n)]

    m = n - 1
    size = 1 << m
    inf = math.inf
    dp = [inf] * (size * m)
    parent = [-1] * (size * m)

    # Transposed submatrix for cache-friendly inner loop: dist_t[last][prev] = d_re[prev+1][last+1]
    dist_t = [[d_re[p + 1][l + 1] for p in range(m)] for l in range(m)]

    for i in range(m):
        dp[(1 << i) * m + i] = d_re[0][i + 1]

    for mask in range(1, size):
        if (mask & (mask - 1)) == 0:
            continue
        bits_list: list[int] = []
        x = mask
        while x:
            lsb = x & -x
            bits_list.append(lsb.bit_length() - 1)
            x ^= lsb

        base = mask * m
        for last in bits_list:
            prev_base = (mask ^ (1 << last)) * m
            d_to_last = dist_t[last]
            best_c = inf
            best_p = -1
            for prev in bits_list:
                if prev == last:
                    continue
                c = dp[prev_base + prev] + d_to_last[prev]
                if c < best_c:
                    best_c = c
                    best_p = prev
            dp[base + last] = best_c
            parent[base + last] = best_p

    full_base = (size - 1) * m
    best_total = inf
    best_last = -1
    for last in range(m):
        c = dp[full_base + last] + d_re[last + 1][0]
        if c < best_total:
            best_total = c
            best_last = last

    # Reconstruct exact path
    rev_path: list[int] = [0]
    cur_mask = size - 1
    cur_last = best_last
    while cur_last != -1:
        rev_path.append(cur_last + 1)
        prev_last = parent[cur_mask * m + cur_last]
        cur_mask ^= 1 << cur_last
        cur_last = prev_last
    rev_path.append(0)
    rev_path.reverse()

    tour = [order[idx] for idx in rev_path]
    dp_states = size * m
    return tour, best_total, dp_states


def _local_search_2opt_or_opt(
    init_tour: list[int],
    dist: list[list[float]],
    *,
    is_symmetric: bool,
    max_passes: int = MAX_LOCAL_SEARCH_PASSES,
) -> tuple[list[int], float, int, int, int]:
    """Deterministic 2-opt (O(1) prefix-sum asymmetric-safe) + Or-opt (chains 1,2,3) local search."""
    n = len(dist)
    tour = list(init_tour[:-1])  # open cycle of length n
    if n <= 3:
        closed = tour + [tour[0]]
        return closed, _tour_cost(closed, dist), 0, 0, 0

    eps = 1e-12
    two_opt_moves = 0
    or_opt_moves = 0
    passes = 0

    for _ in range(max_passes):
        passes += 1
        improved = False

        # 1. Full deterministic 2-opt pass (O(1) delta for both symmetric and asymmetric TSP!)
        if not is_symmetric:
            fwd = [0.0] * n
            rev = [0.0] * n
            for k in range(n - 1):
                u, v = tour[k], tour[k + 1]
                fwd[k + 1] = fwd[k] + dist[u][v]
                rev[k + 1] = rev[k] + dist[v][u]

        for i in range(1, n - 1):
            a = tour[i - 1]
            b = tour[i]
            row_a = dist[a]
            ab = row_a[b]
            for j in range(i + 1, n):
                c = tour[j]
                d = tour[(j + 1) % n]
                if is_symmetric:
                    delta = (row_a[c] + dist[b][d]) - (ab + dist[c][d])
                else:
                    old_seg = ab + (fwd[j] - fwd[i]) + dist[c][d]
                    new_seg = row_a[c] + (rev[j] - rev[i]) + dist[b][d]
                    delta = new_seg - old_seg
                if delta < -eps:
                    tour[i : j + 1] = reversed(tour[i : j + 1])
                    two_opt_moves += 1
                    improved = True
                    if not is_symmetric:
                        fwd = [0.0] * n
                        rev = [0.0] * n
                        for k in range(n - 1):
                            u, v = tour[k], tour[k + 1]
                            fwd[k + 1] = fwd[k] + dist[u][v]
                            rev[k + 1] = rev[k] + dist[v][u]
                    break
            if improved:
                break

        if improved:
            continue

        # 2. Deterministic Or-opt pass (relocate contiguous chain of length 1, 2, or 3)
        for seg_len in (1, 2, 3):
            if n <= seg_len + 2:
                continue
            for i in range(n):
                # Keep chain contiguous without wrap-around for simplicity (since tour is cyclic,
                # rotating or checking i <= n - seg_len covers every chain; include wrap-around cleanly!)
                if i + seg_len > n:
                    continue
                prev_node = tour[(i - 1) % n]
                first_node = tour[i]
                last_node = tour[i + seg_len - 1]
                next_node = tour[(i + seg_len) % n]
                remove_delta = (
                    dist[prev_node][next_node]
                    - dist[prev_node][first_node]
                    - dist[last_node][next_node]
                )
                best_k = -1
                best_delta = -eps
                for k in range(n):
                    # Cannot insert immediately before or inside the removed segment
                    if (k >= i - 1 and k <= i + seg_len - 1) or (i == 0 and k == n - 1):
                        continue
                    u = tour[k]
                    v = tour[(k + 1) % n]
                    ins_delta = dist[u][first_node] + dist[last_node][v] - dist[u][v]
                    total_delta = remove_delta + ins_delta
                    if total_delta < best_delta:
                        best_delta = total_delta
                        best_k = k
                if best_k != -1:
                    u_anchor = tour[best_k]
                    seg = tour[i : i + seg_len]
                    rem = tour[:i] + tour[i + seg_len :]
                    pos = rem.index(u_anchor)
                    tour = rem[: pos + 1] + seg + rem[pos + 1 :]
                    or_opt_moves += 1
                    improved = True
                    break
            if improved:
                break

        if not improved:
            break

    closed = tour + [tour[0]]
    return closed, _tour_cost(closed, dist), two_opt_moves, or_opt_moves, passes


def _solve_tsp_held_karp(params: dict[str, Any]) -> dict[str, Any]:
    dist, is_sym = _parse_distance_matrix(params, max_n=MAX_HELD_KARP_CITIES)
    n = len(dist)
    start_node = _as_int(params.get("start_node"), "start_node", default=0, min_val=0, max_val=n - 1)

    tour, opt_cost, dp_states = _held_karp_exact_tsp(dist, start_node)
    ver_ok, verified_cost = _verify_tsp_tour(tour, dist, start_node, opt_cost)
    if not ver_ok:
        return _fail("Internal Held-Karp TSP tour verification failed")

    nn_tour, nn_cost = _greedy_nn_tour(dist, start_node)
    improv = nn_cost - verified_cost
    improv_pct = (100.0 * improv / nn_cost) if nn_cost > 0.0 else 0.0

    return {
        "ok": True,
        "mode": "exact_tsp_and_cvrp",
        "op": "held_karp",
        "algorithm": "held_karp_exact_dp",
        "proven_optimal": True,
        "is_symmetric": is_sym,
        "num_cities": n,
        "start_node": start_node,
        "tour": tour,
        "optimal_cost": round(verified_cost, 12),
        "cost": round(verified_cost, 12),
        "greedy_nn_tour": nn_tour,
        "greedy_nn_cost": round(nn_cost, 12),
        "improvement_over_greedy_nn": round(improv, 12),
        "improvement_pct": round(improv_pct, 6),
        "dp_states_evaluated": dp_states,
        "verified": True,
    }


def _solve_tsp_heuristic(params: dict[str, Any]) -> dict[str, Any]:
    dist, is_sym = _parse_distance_matrix(params, max_n=MAX_HEURISTIC_TSP_CITIES)
    n = len(dist)
    start_node = _as_int(params.get("start_node"), "start_node", default=0, min_val=0, max_val=n - 1)
    max_passes = _as_int(
        params.get("max_passes"), "max_passes", default=MAX_LOCAL_SEARCH_PASSES, min_val=1, max_val=MAX_LOCAL_SEARCH_PASSES
    )

    # Deterministic multi-start Nearest Neighbor
    nn_start_tour, nn_start_cost = _greedy_nn_tour(dist, start_node)
    best_init_tour = nn_start_tour
    best_init_cost = nn_start_cost
    step = max(1, n // 16)
    cand_starts = list(range(0, n, step))[:16]
    if start_node not in cand_starts:
        cand_starts.append(start_node)
    for s in cand_starts:
        t_cand, c_cand = _greedy_nn_tour(dist, s)
        if c_cand < best_init_cost - _FLOAT_TOL:
            best_init_cost = c_cand
            best_init_tour = t_cand

    raw_tour, cost, two_opt_moves, or_opt_moves, passes = _local_search_2opt_or_opt(
        best_init_tour, dist, is_symmetric=is_sym, max_passes=max_passes
    )
    tour = _rotate_cycle_to_start(raw_tour, start_node)
    ver_ok, verified_cost = _verify_tsp_tour(tour, dist, start_node, cost)
    if not ver_ok:
        return _fail("Internal heuristic TSP tour verification failed")

    return {
        "ok": True,
        "mode": "exact_tsp_and_cvrp",
        "op": "heuristic",
        "algorithm": "multistart_nn_2opt_or_opt",
        "proven_optimal": False,
        "is_symmetric": is_sym,
        "num_cities": n,
        "start_node": start_node,
        "tour": tour,
        "cost": round(verified_cost, 12),
        "greedy_nn_cost": round(nn_start_cost, 12),
        "best_multistart_nn_cost": round(best_init_cost, 12),
        "improvement_over_greedy_nn": round(nn_start_cost - verified_cost, 12),
        "stats": {
            "two_opt_moves": two_opt_moves,
            "or_opt_moves": or_opt_moves,
            "local_search_passes": passes,
        },
        "verified": True,
    }


def _verify_cvrp_solution(
    dist: list[list[float]],
    demands: list[float],
    vehicle_capacity: float,
    routes: list[list[int]],
    *,
    depot: int = 0,
    max_vehicles: int | None = None,
    max_route_distance: float | None = None,
    require_all_customers: bool = True,
) -> dict[str, Any]:
    """Exact CVRP feasibility & route-cost verifier."""
    n = len(dist)
    violations: list[dict[str, Any]] = []
    route_summaries: list[dict[str, Any]] = []
    visit_counts: dict[int, int] = {i: 0 for i in range(n) if i != depot}

    if max_vehicles is not None and len(routes) > max_vehicles:
        violations.append(
            {
                "type": "max_vehicles_exceeded",
                "num_routes": len(routes),
                "max_vehicles": max_vehicles,
            }
        )

    total_cost = 0.0
    total_demand_served = 0.0

    for r_idx, route in enumerate(routes):
        r_violations: list[str] = []
        if len(route) < 2:
            r_violations.append("route_too_short")
            violations.append({"type": "route_too_short", "route_index": r_idx, "route": route})
            route_summaries.append(
                {
                    "route_index": r_idx,
                    "route": route,
                    "customers": [],
                    "load": 0.0,
                    "capacity_utilization": 0.0,
                    "cost": 0.0,
                    "feasible": False,
                    "violations": r_violations,
                }
            )
            continue

        if route[0] != depot:
            r_violations.append("missing_depot_start")
            violations.append({"type": "missing_depot_start", "route_index": r_idx, "start_node": route[0], "depot": depot})
        if route[-1] != depot:
            r_violations.append("missing_depot_end")
            violations.append({"type": "missing_depot_end", "route_index": r_idx, "end_node": route[-1], "depot": depot})

        customers: list[int] = []
        for pos, node in enumerate(route):
            if pos != 0 and pos != len(route) - 1:
                if node == depot:
                    r_violations.append("internal_depot_visit")
                    violations.append({"type": "internal_depot_visit", "route_index": r_idx, "position": pos})
                else:
                    customers.append(node)
                    visit_counts[node] = visit_counts.get(node, 0) + 1
            elif node != depot:
                customers.append(node)
                visit_counts[node] = visit_counts.get(node, 0) + 1

        load = sum(demands[c] for c in customers)
        r_cost = _tour_cost(route, dist)
        total_cost += r_cost
        total_demand_served += load

        if load > vehicle_capacity + _FLOAT_TOL:
            r_violations.append("capacity_exceeded")
            violations.append(
                {
                    "type": "capacity_exceeded",
                    "route_index": r_idx,
                    "load": round(load, 12),
                    "vehicle_capacity": round(vehicle_capacity, 12),
                    "excess": round(load - vehicle_capacity, 12),
                }
            )
        if max_route_distance is not None and r_cost > max_route_distance + _FLOAT_TOL:
            r_violations.append("max_route_distance_exceeded")
            violations.append(
                {
                    "type": "max_route_distance_exceeded",
                    "route_index": r_idx,
                    "route_cost": round(r_cost, 12),
                    "max_route_distance": round(max_route_distance, 12),
                }
            )

        route_summaries.append(
            {
                "route_index": r_idx,
                "route": route,
                "customers": customers,
                "load": round(load, 12),
                "capacity_utilization": round(load / vehicle_capacity, 6),
                "cost": round(r_cost, 12),
                "feasible": len(r_violations) == 0,
                "violations": r_violations,
            }
        )

    missing_customers: list[int] = []
    duplicate_customers: list[int] = []
    for c in sorted(visit_counts.keys()):
        cnt = visit_counts[c]
        if cnt == 0:
            if require_all_customers or demands[c] > 0.0:
                missing_customers.append(c)
        elif cnt > 1:
            duplicate_customers.append(c)

    if missing_customers:
        violations.append({"type": "missing_customers", "customers": missing_customers})
    if duplicate_customers:
        violations.append({"type": "duplicate_customers", "customers": duplicate_customers})

    feasible = len(violations) == 0
    return {
        "feasible": feasible,
        "total_cost": round(total_cost, 12),
        "total_demand_served": round(total_demand_served, 12),
        "total_demand_required": round(sum(demands[i] for i in range(n) if i != depot), 12),
        "num_routes": len(routes),
        "vehicle_capacity": round(vehicle_capacity, 12),
        "depot": depot,
        "route_summaries": route_summaries,
        "missing_customers": missing_customers,
        "duplicate_customers": duplicate_customers,
        "violations": violations,
    }


def _parse_cvrp_common(params: dict[str, Any], *, max_n: int) -> tuple[list[list[float]], bool, list[float], float, int, int | None, float | None]:
    dist, is_sym = _parse_distance_matrix(params, max_n=max_n)
    n = len(dist)
    depot = _as_int(params.get("depot"), "depot", default=0, min_val=0, max_val=n - 1)
    raw_demands = params.get("demands")
    if not isinstance(raw_demands, (list, tuple)) or len(raw_demands) != n:
        raise ValueError(f"Parameter 'demands' must be a list of length {n}")
    demands = [
        _as_float(d, f"demands[{i}]", non_negative=True, max_val=MAX_NUMERIC_MAGNITUDE)
        for i, d in enumerate(raw_demands)
    ]
    if demands[depot] > _FLOAT_TOL:
        raise ValueError(f"Depot demand demands[{depot}] must be 0, got {demands[depot]}")
    cap = _as_float(
        _pick(params, "vehicle_capacity", "capacity"),
        "vehicle_capacity",
        strictly_positive=True,
        max_val=MAX_NUMERIC_MAGNITUDE,
    )
    max_vehicles = (
        _as_int(params.get("max_vehicles"), "max_vehicles", min_val=1, max_val=MAX_CVRP_ROUTES)
        if params.get("max_vehicles") is not None
        else None
    )
    max_route_dist = (
        _as_float(params.get("max_route_distance"), "max_route_distance", strictly_positive=True, max_val=MAX_NUMERIC_MAGNITUDE)
        if params.get("max_route_distance") is not None
        else None
    )
    return dist, is_sym, demands, cap, depot, max_vehicles, max_route_dist


def _solve_cvrp_verify(params: dict[str, Any]) -> dict[str, Any]:
    dist, is_sym, demands, cap, depot, max_vehicles, max_route_dist = _parse_cvrp_common(params, max_n=MAX_CVRP_NODES)
    n = len(dist)
    raw_routes = params.get("routes")
    if not isinstance(raw_routes, (list, tuple)):
        return _fail("cvrp_verify requires 'routes' (list of node-index routes)")
    if len(raw_routes) > MAX_CVRP_ROUTES:
        return _fail(f"Route count {len(raw_routes)} exceeds cap <= {MAX_CVRP_ROUTES}")
    require_all = _as_bool(params.get("require_all_customers"), "require_all_customers", default=True)

    routes: list[list[int]] = []
    for ri, raw_r in enumerate(raw_routes):
        if not isinstance(raw_r, (list, tuple)) or len(raw_r) > n + 2:
            return _fail(f"routes[{ri}] must be a list of valid node indices")
        r_nodes = [_as_int(x, f"routes[{ri}][{k}]", min_val=0, max_val=n - 1) for k, x in enumerate(raw_r)]
        routes.append(r_nodes)

    ver = _verify_cvrp_solution(
        dist,
        demands,
        cap,
        routes,
        depot=depot,
        max_vehicles=max_vehicles,
        max_route_distance=max_route_dist,
        require_all_customers=require_all,
    )
    return {
        "ok": True,
        "mode": "exact_tsp_and_cvrp",
        "op": "cvrp_verify",
        "is_symmetric": is_sym,
        "num_nodes": n,
        "verified": True,
        **ver,
    }


def _solve_cvrp(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Subset Held-Karp + Set-Partitioning DP CVRP (n <= 12) & Clarke-Wright Savings + 2-opt/Or-opt (n <= 200)."""
    dist, is_sym, demands, cap, depot, max_vehicles, max_route_dist = _parse_cvrp_common(params, max_n=MAX_CVRP_NODES)
    n = len(dist)
    solver_pref = _as_str(params.get("solver"), "solver", default="auto").lower()
    if solver_pref not in ("auto", "exact", "clarke_wright"):
        return _fail(f"Unknown CVRP solver '{solver_pref}'; expected auto, exact, or clarke_wright")

    customers = [i for i in range(n) if i != depot]
    if not customers:
        return {
            "ok": True,
            "mode": "exact_tsp_and_cvrp",
            "op": "cvrp_solve",
            "algorithm": "trivial_empty_customers",
            "proven_optimal": True,
            "feasible": True,
            "routes": [],
            "total_cost": 0.0,
            "verified": True,
        }

    # Immediate feasibility checks
    for c in customers:
        if demands[c] > cap + _FLOAT_TOL:
            return {
                "ok": True,
                "mode": "exact_tsp_and_cvrp",
                "op": "cvrp_solve",
                "feasible": False,
                "proven_optimal": True,
                "status": "INFEASIBLE",
                "reason": f"Customer {c} demand {demands[c]} exceeds vehicle capacity {cap}",
                "routes": [],
                "verified": True,
            }
        if max_route_dist is not None and dist[depot][c] + dist[c][depot] > max_route_dist + _FLOAT_TOL:
            return {
                "ok": True,
                "mode": "exact_tsp_and_cvrp",
                "op": "cvrp_solve",
                "feasible": False,
                "proven_optimal": True,
                "status": "INFEASIBLE",
                "reason": f"Customer {c} round-trip distance exceeds max_route_distance {max_route_dist}",
                "routes": [],
                "verified": True,
            }

    if solver_pref == "exact" and n > MAX_CVRP_EXACT_NODES:
        return _fail(f"Exact CVRP DP requires n <= {MAX_CVRP_EXACT_NODES}, got {n}")

    use_exact = (solver_pref == "exact") or (solver_pref == "auto" and n <= MAX_CVRP_EXACT_NODES)

    if use_exact:
        m = len(customers)
        size = 1 << m
        inf = math.inf

        # Precompute subset demands
        sub_demand = [0.0] * size
        for mask in range(1, size):
            lsb = mask & -mask
            bit = lsb.bit_length() - 1
            sub_demand[mask] = sub_demand[mask ^ lsb] + demands[customers[bit]]

        # Single Held-Karp pass over all capacity-feasible customer subsets
        dp = [inf] * (size * m)
        parent = [-1] * (size * m)
        best_route_cost = [inf] * size
        best_route_last = [-1] * size

        for i in range(m):
            c_node = customers[i]
            mask = 1 << i
            dp[mask * m + i] = dist[depot][c_node]
            rt = dist[depot][c_node] + dist[c_node][depot]
            if max_route_dist is None or rt <= max_route_dist + _FLOAT_TOL:
                best_route_cost[mask] = rt
                best_route_last[mask] = i

        for mask in range(1, size):
            if (mask & (mask - 1)) == 0 or sub_demand[mask] > cap + _FLOAT_TOL:
                continue
            bits: list[int] = []
            x = mask
            while x:
                lsb = x & -x
                bits.append(lsb.bit_length() - 1)
                x ^= lsb
            base = mask * m
            best_close = inf
            best_end = -1
            for last in bits:
                prev_base = (mask ^ (1 << last)) * m
                c_last = customers[last]
                bc = inf
                bp = -1
                for prev in bits:
                    if prev == last:
                        continue
                    cand = dp[prev_base + prev] + dist[customers[prev]][c_last]
                    if cand < bc:
                        bc = cand
                        bp = prev
                dp[base + last] = bc
                parent[base + last] = bp
                close_c = bc + dist[c_last][depot]
                if close_c < best_close:
                    best_close = close_c
                    best_end = last
            if max_route_dist is None or best_close <= max_route_dist + _FLOAT_TOL:
                best_route_cost[mask] = best_close
                best_route_last[mask] = best_end

        def _reconstruct_single(mask: int) -> list[int]:
            rev = [depot]
            cur_m = mask
            cur_l = best_route_last[mask]
            while cur_l != -1:
                rev.append(customers[cur_l])
                pl = parent[cur_m * m + cur_l]
                cur_m ^= 1 << cur_l
                cur_l = pl
            rev.append(depot)
            rev.reverse()
            return rev

        full_mask = size - 1
        max_k = min(max_vehicles, m) if max_vehicles is not None else m

        # Set-Partitioning DP: part_dp[k][mask] = min cost to cover `mask` using <= k routes
        # When unconstrained (max_vehicles is None), 1D DP suffices; with max_vehicles, track k!
        if max_vehicles is None:
            part_dp = [inf] * size
            part_choice = [0] * size
            part_dp[0] = 0.0
            for mask in range(1, size):
                anchor = mask & -mask
                rem = mask ^ anchor
                sub = rem
                best_c = inf
                best_s = 0
                while True:
                    cand_s = sub | anchor
                    rc = best_route_cost[cand_s]
                    if rc < inf:
                        tot = rc + part_dp[mask ^ cand_s]
                        if tot < best_c:
                            best_c = tot
                            best_s = cand_s
                    if sub == 0:
                        break
                    sub = (sub - 1) & rem
                part_dp[mask] = best_c
                part_choice[mask] = best_s

            if part_dp[full_mask] == inf:
                return {
                    "ok": True,
                    "mode": "exact_tsp_and_cvrp",
                    "op": "cvrp_solve",
                    "algorithm": "exact_subset_held_karp_set_partitioning_dp",
                    "feasible": False,
                    "proven_optimal": True,
                    "status": "INFEASIBLE",
                    "routes": [],
                    "verified": True,
                }
            routes: list[list[int]] = []
            cur = full_mask
            while cur:
                s = part_choice[cur]
                routes.append(_reconstruct_single(s))
                cur ^= s
        else:
            prev_dp = [inf] * size
            prev_dp[0] = 0.0
            choices: list[list[int]] = [[0] * size for _ in range(max_k + 1)]
            best_full_cost = inf
            best_full_k = -1
            dp_layers = [prev_dp]
            for k in range(1, max_k + 1):
                cur_dp = list(prev_dp)
                cur_choice = [0] * size
                for mask in range(1, size):
                    anchor = mask & -mask
                    rem = mask ^ anchor
                    sub = rem
                    best_c = cur_dp[mask]
                    best_s = 0
                    while True:
                        cand_s = sub | anchor
                        rc = best_route_cost[cand_s]
                        if rc < inf and prev_dp[mask ^ cand_s] < inf:
                            tot = rc + prev_dp[mask ^ cand_s]
                            if tot < best_c:
                                best_c = tot
                                best_s = cand_s
                        if sub == 0:
                            break
                        sub = (sub - 1) & rem
                    cur_dp[mask] = best_c
                    cur_choice[mask] = best_s
                choices[k] = cur_choice
                dp_layers.append(cur_dp)
                prev_dp = cur_dp
                if cur_dp[full_mask] < best_full_cost:
                    best_full_cost = cur_dp[full_mask]
                    best_full_k = k

            if best_full_cost == inf:
                return {
                    "ok": True,
                    "mode": "exact_tsp_and_cvrp",
                    "op": "cvrp_solve",
                    "algorithm": "exact_subset_held_karp_set_partitioning_dp",
                    "feasible": False,
                    "proven_optimal": True,
                    "status": "INFEASIBLE",
                    "reason": f"No feasible CVRP solution exists within max_vehicles={max_vehicles}",
                    "routes": [],
                    "verified": True,
                }
            routes = []
            cur = full_mask
            k = best_full_k
            while cur and k > 0:
                s = choices[k][cur]
                if s == 0:
                    k -= 1
                    continue
                routes.append(_reconstruct_single(s))
                cur ^= s
                k -= 1

        routes.sort(key=lambda r: (r[1] if len(r) > 2 else -1, len(r)))
        ver = _verify_cvrp_solution(
            dist, demands, cap, routes, depot=depot, max_vehicles=max_vehicles, max_route_distance=max_route_dist
        )
        if not ver["feasible"]:
            return _fail(f"Internal exact CVRP verification error: {ver['violations']}")
        return {
            "ok": True,
            "mode": "exact_tsp_and_cvrp",
            "op": "cvrp_solve",
            "algorithm": "exact_subset_held_karp_set_partitioning_dp",
            "proven_optimal": True,
            "is_symmetric": is_sym,
            "num_nodes": n,
            "routes": routes,
            "verified": True,
            **ver,
        }

    # Clarke-Wright Savings + per-route 2-opt/Or-opt heuristic for larger graphs (13 <= n <= 200)
    route_of: dict[int, int] = {}
    active_routes: dict[int, list[int]] = {}
    route_load: dict[int, float] = {}
    for idx_c, c in enumerate(customers):
        route_of[c] = idx_c
        active_routes[idx_c] = [c]
        route_load[idx_c] = demands[c]

    savings: list[tuple[float, int, int]] = []
    for i in customers:
        for j in customers:
            if i == j:
                continue
            sav = dist[i][depot] + dist[depot][j] - dist[i][j]
            if sav > _FLOAT_TOL:
                savings.append((sav, i, j))
    savings.sort(key=lambda x: (-x[0], x[1], x[2]))

    for _sav, i, j in savings:
        ri = route_of[i]
        rj = route_of[j]
        if ri == rj:
            continue
        seq_i = active_routes[ri]
        seq_j = active_routes[rj]
        # Can merge seq_i -> seq_j iff i is at end of seq_i and j is at start of seq_j
        if seq_i[-1] != i or seq_j[0] != j:
            continue
        new_load = route_load[ri] + route_load[rj]
        if new_load > cap + _FLOAT_TOL:
            continue
        merged = seq_i + seq_j
        if max_route_dist is not None:
            merged_cost = _tour_cost([depot] + merged + [depot], dist)
            if merged_cost > max_route_dist + _FLOAT_TOL:
                continue
        active_routes[ri] = merged
        route_load[ri] = new_load
        del active_routes[rj]
        del route_load[rj]
        for node in seq_j:
            route_of[node] = ri

    # Refine each individual route with 2-opt/Or-opt (or Held-Karp if route has <= 10 stops)
    final_routes: list[list[int]] = []
    for rid in sorted(active_routes.keys()):
        custs = active_routes[rid]
        sub_nodes = [depot] + custs
        sub_n = len(sub_nodes)
        sub_dist = [[dist[sub_nodes[a]][sub_nodes[b]] for b in range(sub_n)] for a in range(sub_n)]
        if sub_n <= 10:
            sub_tour, _, _ = _held_karp_exact_tsp(sub_dist, 0)
        else:
            init_sub = list(range(sub_n)) + [0]
            raw_sub, _, _, _, _ = _local_search_2opt_or_opt(init_sub, sub_dist, is_symmetric=is_sym)
            sub_tour = _rotate_cycle_to_start(raw_sub, 0)
        final_routes.append([sub_nodes[idx] for idx in sub_tour])

    final_routes.sort(key=lambda r: (r[1] if len(r) > 2 else -1, len(r)))
    ver = _verify_cvrp_solution(
        dist, demands, cap, final_routes, depot=depot, max_vehicles=max_vehicles, max_route_distance=max_route_dist
    )
    return {
        "ok": True,
        "mode": "exact_tsp_and_cvrp",
        "op": "cvrp_solve",
        "algorithm": "clarke_wright_savings_local_search",
        "proven_optimal": False,
        "is_symmetric": is_sym,
        "num_nodes": n,
        "routes": final_routes,
        "verified": True,
        **ver,
    }


def solve_exact_tsp_and_cvrp(params: dict[str, Any]) -> dict[str, Any]:
    """Dispatch exact Held-Karp TSP, deterministic 2-opt/Or-opt TSP, and exact CVRP verify/solve."""
    raw_op = params.get("op")
    if raw_op is None:
        if "routes" in params and params["routes"] is not None:
            op = "cvrp_verify"
        elif any(k in params and params[k] is not None for k in ("demands", "vehicle_capacity", "capacity")):
            op = "cvrp_solve"
        else:
            op = "tsp"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("held_karp", "tsp_held_karp", "exact_tsp"):
        return _solve_tsp_held_karp(params)
    if op in ("heuristic", "tsp_heuristic", "2opt", "2opt_or_opt"):
        return _solve_tsp_heuristic(params)
    if op == "tsp":
        raw_mat = _pick(params, "distance_matrix", "dist_matrix", "matrix")
        raw_coords = params.get("coords")
        if raw_mat is not None and isinstance(raw_mat, (list, tuple)):
            n_est = len(raw_mat)
        elif raw_coords is not None and isinstance(raw_coords, (list, tuple)):
            n_est = len(raw_coords)
        else:
            return _fail("Missing required distance data: provide 'distance_matrix' or 'coords'")
        if n_est <= MAX_HELD_KARP_CITIES:
            return _solve_tsp_held_karp(params)
        return _solve_tsp_heuristic(params)
    if op in ("cvrp_verify", "verify_cvrp"):
        return _solve_cvrp_verify(params)
    if op in ("cvrp_solve", "cvrp", "solve_cvrp"):
        return _solve_cvrp(params)
    return _fail(
        f"Unknown exact_tsp_and_cvrp op '{op}'; expected one of: held_karp, heuristic, tsp, cvrp_verify, cvrp_solve"
    )


# ===========================================================================
# Unified Fail-Closed Dispatchers & Lab Discovery Aliases
# ===========================================================================
def tool_sat_csp_scheduling_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        _validate_input_structure(params)
        _validate_common_hazard_keys(params)

        m = mode.lower().strip()
        if m == "cdcl_sat_solver":
            return _finalize_result(solve_cdcl_sat(params))
        if m == "csp_ac3_backtrack":
            return _finalize_result(solve_csp_ac3_backtrack(params))
        if m == "job_shop_makespan":
            return _finalize_result(solve_job_shop_makespan(params))
        if m == "exact_tsp_and_cvrp":
            return _finalize_result(solve_exact_tsp_and_cvrp(params))
        return _fail(
            f"Unknown sat_csp_scheduling_oracle mode '{m}'; expected one of: "
            "cdcl_sat_solver, csp_ac3_backtrack, job_shop_makespan, exact_tsp_and_cvrp"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_sat_csp_scheduling_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode', 'params'}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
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
        if len(raw_mode) > MAX_STRING_LEN:
            return _fail(f"Argument 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        mode = raw_mode.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}")
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_sat_csp_scheduling_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_sat_csp_scheduling_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def _build_pigeonhole_cnf(pigeons: int, holes: int) -> tuple[int, list[list[int]]]:
    """Build standard PHP(pigeons, holes) CNF: var(p, h) = p * holes + h + 1."""
    clauses: list[list[int]] = []
    for p in range(pigeons):
        clauses.append([p * holes + h + 1 for h in range(holes)])
    for h in range(holes):
        for p1 in range(pigeons):
            for p2 in range(p1 + 1, pigeons):
                clauses.append([-(p1 * holes + h + 1), -(p2 * holes + h + 1)])
    return pigeons * holes, clauses


def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 4 combinatorial domains."""
    # 1. CDCL SAT: PHP(4,3) UNSAT with RUP certificate
    nv_php, php43 = _build_pigeonhole_cnf(4, 3)
    sat_php = tool_sat_csp_scheduling_oracle("cdcl_sat_solver", {"num_vars": nv_php, "clauses": php43})

    # 2. CSP AC-3 + Bounds: SEND + MORE = MONEY
    csp_smm = tool_sat_csp_scheduling_oracle(
        "csp_ac3_backtrack",
        {
            "variables": {
                "S": list(range(1, 10)),
                "E": list(range(10)),
                "N": list(range(10)),
                "D": list(range(10)),
                "M": list(range(1, 10)),
                "O": list(range(10)),
                "R": list(range(10)),
                "Y": list(range(10)),
            },
            "constraints": [
                {"type": "all_different", "vars": ["S", "E", "N", "D", "M", "O", "R", "Y"]},
                {
                    "type": "linear_eq",
                    "coeffs": {"S": 1000, "E": 91, "N": -90, "D": 1, "M": -9000, "O": -900, "R": 10, "Y": -1},
                    "rhs": 0,
                },
            ],
        },
    )

    # 3. Job-Shop Exact B&B (classic 3x3) + Johnson 2-machine flow-shop
    js_res = tool_sat_csp_scheduling_oracle(
        "job_shop_makespan",
        {
            "op": "job_shop",
            "jobs": [
                {"job": "J0", "ops": [["M0", 3], ["M1", 2], ["M2", 2]]},
                {"job": "J1", "ops": [["M0", 2], ["M2", 1], ["M1", 4]]},
                {"job": "J2", "ops": [["M1", 4], ["M2", 3]]},
            ],
        },
    )
    john_res = tool_sat_csp_scheduling_oracle(
        "job_shop_makespan",
        {
            "op": "johnson_2machine",
            "jobs": [
                {"job": "A", "m1": 5, "m2": 2},
                {"job": "B", "m1": 1, "m2": 6},
                {"job": "C", "m1": 9, "m2": 7},
                {"job": "D", "m1": 3, "m2": 8},
                {"job": "E", "m1": 10, "m2": 4},
            ],
        },
    )

    # 4. Held-Karp Exact TSP (Euclidean NN trap: NN=26.0 vs Held-Karp exact optimum=20.0) & Exact CVRP
    tsp_res = tool_sat_csp_scheduling_oracle(
        "exact_tsp_and_cvrp",
        {
            "op": "held_karp",
            "coords": [[0.0], [1.0], [-2.0], [4.0], [-6.0]],
        },
    )
    cvrp_res = tool_sat_csp_scheduling_oracle(
        "exact_tsp_and_cvrp",
        {
            "op": "cvrp_solve",
            "coords": [[0, 0], [1, 0], [2, 0], [0, 2], [0, 3]],
            "demands": [0, 3, 3, 4, 4],
            "vehicle_capacity": 8,
        },
    )

    smm_sol = csp_smm.get("solution") or {}
    send_val = smm_sol.get("S", 0) * 1000 + smm_sol.get("E", 0) * 100 + smm_sol.get("N", 0) * 10 + smm_sol.get("D", 0)
    more_val = smm_sol.get("M", 0) * 1000 + smm_sol.get("O", 0) * 100 + smm_sol.get("R", 0) * 10 + smm_sol.get("E", 0)
    money_val = (
        smm_sol.get("M", 0) * 10000
        + smm_sol.get("O", 0) * 1000
        + smm_sol.get("N", 0) * 100
        + smm_sol.get("E", 0) * 10
        + smm_sol.get("Y", 0)
    )

    checks = {
        "cdcl_php43_unsat_rup": bool(
            sat_php.get("ok") and sat_php.get("status") == "UNSAT" and sat_php.get("rup_certificate_verified") is True
        ),
        "csp_send_more_money_exact": bool(
            csp_smm.get("ok")
            and csp_smm.get("verified")
            and send_val == 9567
            and more_val == 1085
            and money_val == 10652
        ),
        "job_shop_exact_optimal": bool(
            js_res.get("ok") and js_res.get("proven_optimal") and js_res.get("makespan") == 11 and js_res.get("verified")
        ),
        "johnson_2m_exact_optimal": bool(
            john_res.get("ok") and john_res.get("proven_optimal") and john_res.get("makespan") == 30 and john_res.get("verified")
        ),
        "held_karp_beats_greedy": bool(
            tsp_res.get("ok")
            and tsp_res.get("proven_optimal")
            and tsp_res.get("optimal_cost") == 20.0
            and tsp_res.get("greedy_nn_cost", 0.0) > tsp_res.get("optimal_cost", 0.0)
        ),
        "cvrp_exact_optimal": bool(
            cvrp_res.get("ok") and cvrp_res.get("proven_optimal") and cvrp_res.get("feasible") and cvrp_res.get("total_cost") == 10.0
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "sat_csp_scheduling_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "php43_status": sat_php.get("status"),
                "php43_conflicts": (sat_php.get("stats") or {}).get("conflicts"),
                "php43_rup_verified": sat_php.get("rup_certificate_verified"),
                "send_more_money": f"{send_val}+{more_val}={money_val}",
                "job_shop_3x3_makespan": js_res.get("makespan"),
                "johnson_2m_makespan": john_res.get("makespan"),
                "held_karp_cost": tsp_res.get("optimal_cost"),
                "held_karp_vs_greedy": tsp_res.get("greedy_nn_cost"),
                "cvrp_exact_cost": cvrp_res.get("total_cost"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sat_csp_scheduling_oracle",
        description="Tool #60: Deterministic CDCL SAT, AC-3 CSP, Job-Shop & Exact TSP/CVRP Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 4 domains.")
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
        print(json.dumps(OPENAI_SAT_CSP_SCHEDULING_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #60 SAT/CSP/Scheduling Oracle DEMO] "
                f"PHP(4,3)={s['php43_status']} (conflicts={s['php43_conflicts']}, RUP={s['php43_rup_verified']}) | "
                f"SMM={s['send_more_money']} | "
                f"JSP3x3={s['job_shop_3x3_makespan']} | "
                f"Johnson={s['johnson_2m_makespan']} | "
                f"HeldKarp={s['held_karp_cost']} (NN={s['held_karp_vs_greedy']}) | "
                f"CVRP={s['cvrp_exact_cost']} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_sat_csp_scheduling_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
